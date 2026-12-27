// =============================================================================
// pretrain_dataset.cpp
// =============================================================================

#include "pretrain_dataset.h"
#include <algorithm>
#include <cstring>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_set>


namespace fs = std::filesystem;

// =============================================================================
// PretrainDataset
// =============================================================================

PretrainDataset::PretrainDataset(const PretrainDatasetConfig& cfg)
    : cfg_(cfg), rng_(cfg.seed), mix_rng_(cfg.seed ^ 0x9E3779B97F4A7C15ULL)
{
    if (cfg_.curriculum.empty())
        throw std::invalid_argument("PretrainDataset: curriculum is empty");
    // cfg.seq_len is authoritative. Overwriting it with curriculum[0].seq_len
    // (256) silently broke every run that passed --max_seq != 256: the training
    // loop sizes its batch buffer as B*max_seq while next_batch() strides by
    // cfg_.seq_len, so the last (max_seq - 256) tokens of every sequence stayed
    // at their zero-initialised value and the model trained on runs of token 0.
    if (cfg_.seq_len == 0) cfg_.seq_len = cfg_.curriculum[0].seq_len;
    seq_len_atomic_.store(cfg_.seq_len, std::memory_order_relaxed);
    for (uint32_t i = 0; i < cfg_.curriculum.size(); ++i) {
        if (cfg_.curriculum[i].seq_len == cfg_.seq_len) { stage_idx_ = i; break; }
    }
}

PretrainDataset::~PretrainDataset() {
    stop_flag_.store(true);
    ring_cv_not_full_.notify_all();
    ring_cv_not_empty_.notify_all();
    if (prefetch_thread_.joinable())
        prefetch_thread_.join();
}

bool PretrainDataset::init() {
    discover_files();
    if (files_.empty()) {
        std::cerr << "[Dataset] No corpus files found in: " << cfg_.corpus_root << "\n";
        return false;
    }
    rebuild_distribution();

    // Start prefetch background thread
    prefetch_thread_ = std::thread([this]{ prefetch_loop(); });
    return true;
}

bool PretrainDataset::advance_curriculum() {
    if (stage_idx_ + 1 >= cfg_.curriculum.size()) return false;
    ++stage_idx_;
    uint32_t new_seq = cfg_.curriculum[stage_idx_].seq_len;
    cfg_.seq_len = new_seq;
    seq_len_atomic_.store(new_seq, std::memory_order_release);
    std::cout << "[Dataset] Curriculum advanced to stage " << stage_idx_
              << " (" << cfg_.curriculum[stage_idx_].name << ")"
              << " seq_len=" << new_seq << "\n";
    // Drop shards produced with the previous seq_len (they have a different
    // sample stride and must not be mixed into the new stage).
    active_shards_.clear();
    // Restart the staggered-admission fan-out for the new seq_len, otherwise
    // the next fill admits every shard with steady-state jitter and can land
    // them back in lockstep.
    initial_fill_done_ = false;
    admitted_count_    = 0;
    leftover_shard_.reset();
    leftover_pos_ = 0;
    // Refresh language sampling weights for the new phase & wake prefetch thread
    update_lang_weights();
    rebuild_distribution();
    flush_ready_shards();
    return true;
}

bool PretrainDataset::next_batch(uint32_t* tokens_out, uint32_t n_samples) {
    // Cross-language mixing: keep up to kMixShards shards active at once and
    // round-robin one sample from each, so a single batch contains a MIX of
    // languages/domains. This removes the single-language-per-batch behaviour
    // that made the loss oscillate on shard boundaries.
    //
    // STAGGERED RETIREMENT: admitting every shard at pos=0 means they all
    // drain at the same rate and therefore all expire in the same window, so
    // the batch composition flips wholesale every shard-lifetime (measured:
    // a periodic 0.5-nat EMA step every 683 steps at batch=24/seq=256). To
    // break that synchronisation each shard is admitted at a non-zero start
    // offset — evenly spread across the first fill, then randomly jittered
    // afterwards — so shards retire a few at a time instead of together.
    //
    // Skipping those leading samples is harmless: load_shard() already seeks
    // to a random byte offset in a random file and shuffles within the shard,
    // so no sample is privileged. The tokens_consumed_ counter only advances
    // for samples actually emitted, so the token budget stays exact.
    const uint32_t cur_seq_len = seq_len_atomic_.load(std::memory_order_acquire);
    uint32_t filled = 0;

    auto refill_active = [&]() {
        // Try to top up active_shards_ to kMixShards from the ready queue.
        while (active_shards_.size() < kMixShards) {
            std::shared_ptr<Shard> shard;
            {
                std::unique_lock<std::mutex> lock(ring_mtx_);
                if (ready_shards_.empty()) {
                    // If we already have at least one active shard, don't block.
                    if (!active_shards_.empty()) break;
                    // Otherwise wait for at least one shard.
                    ring_cv_not_empty_.wait(lock, [this]{
                        return !ready_shards_.empty() || stop_flag_.load();
                    });
                    if (ready_shards_.empty()) return;  // stopping
                }
                shard = ready_shards_.front();
                ready_shards_.pop_front();
                ring_cv_not_full_.notify_one();
            }
            if (shard && shard->n_samples > 0 && shard->seq_len == cur_seq_len) {
                uint32_t start_pos = 0;
                if (!initial_fill_done_) {
                    // First fill: fan the shards out evenly over their lifetime
                    // so the very first retirement wave is already staggered.
                    // Shard i starts (i / kMixShards) of the way through.
                    start_pos = (uint32_t)(((uint64_t)shard->n_samples *
                                            admitted_count_) / kMixShards);
                } else {
                    // Steady state: jitter within the first 25% so repeated
                    // replacements never drift back into lockstep.
                    uint32_t span = shard->n_samples / 4;
                    if (span > 0) start_pos = (uint32_t)(mix_rng_() % span);
                }
                // Never consume the whole shard as offset.
                if (start_pos >= shard->n_samples) start_pos = shard->n_samples - 1;

                active_shards_.push_back({shard, start_pos});
                if (++admitted_count_ >= kMixShards) initial_fill_done_ = true;
            }
            // else: stale shard (old seq_len) — discard silently
        }
    };

    refill_active();
    if (active_shards_.empty()) return false;

    uint32_t rr = 0;  // round-robin index across active shards
    while (filled < n_samples) {
        if (active_shards_.empty()) {
            refill_active();
            if (active_shards_.empty()) break;  // end of corpus / stopping
        }
        if (rr >= active_shards_.size()) rr = 0;

        ActiveShard& as = active_shards_[rr];
        const uint32_t* src = as.shard->tokens.data() + (size_t)as.pos * cur_seq_len;
        uint32_t* dst = tokens_out + (size_t)filled * cur_seq_len;
        memcpy(dst, src, cur_seq_len * sizeof(uint32_t));
        ++as.pos;
        ++filled;
        last_batch_lang_ = as.shard->lang;
        delivered_[(size_t)last_batch_lang_] += cur_seq_len;
        tokens_consumed_.fetch_add(cur_seq_len, std::memory_order_relaxed);

        if (as.pos >= as.shard->n_samples) {
            // Shard exhausted: drop it. Do not advance rr (next shard shifts
            // into this index). Try to pull a replacement.
            active_shards_.erase(active_shards_.begin() + rr);
            refill_active();
            if (!active_shards_.empty() && rr >= active_shards_.size()) rr = 0;
        } else {
            ++rr;
        }
    }
    return filled == n_samples;
}

// ---------------------------------------------------------------------------
// Does this corpus file use a document-separator line? Probing the head is
// enough: the writer emits one separator per document, so a corpus that uses
// them always has one within the first few documents.
static bool file_uses_separator(const std::string& path,
                                const std::string& sep,
                                size_t probe_bytes = 1u << 20) {
    if (sep.empty()) return false;
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    size_t read = 0;
    while (read < probe_bytes && std::getline(f, line)) {
        read += line.size() + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == sep) return true;
    }
    return false;
}

// Empirical UTF-8 bytes per vocab_10 (98,304) token for probing untagged files
static double vocab10_bpt(Language l) {
    switch (l) {
        case Language::English:    return 3.643;
        case Language::Japanese:   return 3.752;
        case Language::Indonesian: return 4.168;
        case Language::Korean:     return 3.426;
        case Language::Chinese:    return 2.849;
        case Language::Arabic:     return 3.244;
        case Language::Code:
        case Language::CodeTS:
        case Language::CodeGo:
        case Language::CodePy:     return 3.040;
        case Language::Math:       return 3.562;
        default:                   return 3.500;
    }
}

static const char* ctx_tier_name(CtxTier t) {
    switch (t) {
        case CtxTier::T4K:   return "4K";
        case CtxTier::T8K:   return "8K";
        case CtxTier::T16K:  return "16K";
        case CtxTier::T32K:  return "32K";
        case CtxTier::T64K:  return "64K";
        case CtxTier::T128K: return "128K";
        default:             return "?";
    }
}

static CtxTier detect_ctx_tier(const std::string& path, Language lang,
                               bool doc_mode, const std::string& sep) {
    std::string low = path;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c){ return (char)std::tolower(c); });

    // 1. Explicit filename / directory tier tags (highest priority)
    if (low.find("_ctx128k") != std::string::npos ||
        low.find("_128k") != std::string::npos ||
        low.find("128k_natural") != std::string::npos ||
        low.find("longctx") != std::string::npos ||
        low.find("repos_topo") != std::string::npos) {
        return CtxTier::T128K;
    }
    if (low.find("_ctx64k") != std::string::npos || low.find("_64k.") != std::string::npos) {
        return CtxTier::T64K;
    }
    if (low.find("_ctx32k") != std::string::npos || low.find("_32k.") != std::string::npos) {
        return CtxTier::T32K;
    }
    if (low.find("_ctx16k") != std::string::npos || low.find("_16k.") != std::string::npos) {
        return CtxTier::T16K;
    }
    if (low.find("_ctx8k") != std::string::npos || low.find("_8k.") != std::string::npos) {
        return CtxTier::T8K;
    }
    if (low.find("_ctx4k") != std::string::npos || low.find("_4k.") != std::string::npos) {
        return CtxTier::T4K;
    }

    // 2. Empirical probe over first 4 MiB: estimate average document length in vocab_10 tokens
    if (!doc_mode || sep.empty()) return CtxTier::T4K;
    std::ifstream f(path);
    if (!f) return CtxTier::T4K;
    std::string line;
    size_t bytes = 0, seps = 0;
    while (bytes < (4u << 20) && std::getline(f, line)) {
        bytes += line.size() + 1;
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line == sep) ++seps;
    }
    if (bytes < 4096) return CtxTier::T4K;
    double avg_bytes = (seps == 0) ? (double)bytes : ((double)bytes / (double)seps);
    double avg_toks  = avg_bytes / vocab10_bpt(lang);
    if (avg_toks <= 4096.0)  return CtxTier::T4K;
    if (avg_toks <= 8192.0)  return CtxTier::T8K;
    if (avg_toks <= 16384.0) return CtxTier::T16K;
    if (avg_toks <= 32768.0) return CtxTier::T32K;
    if (avg_toks <= 65536.0) return CtxTier::T64K;
    return CtxTier::T128K;
}

// Industry-scale 6-phase x 6-tier progressive anti-forgetting curriculum weights
// (Llama 3 / Qwen 2.5 / DeepSeek-V3 / Fu et al. ICML 2024):
//   - Majority (50-65%) of tokens come from documents matching or exceeding the
//     active context window (vital with intra-document causal masking doc_ids).
//   - 35-50% multi-scale replay across shorter context tiers prevents catastrophic
//     forgetting of short-context reasoning, coding, math, and crisp QA.
//   - 5% look-ahead to the next tier pre-warms upcoming RoPE theta transitions.
// Overridable via comma-separated env var TW_TIER_MIX_<4K|8K|16K|32K|64K|128K>
// (e.g. TW_TIER_MIX_128K="0.10,0.05,0.10,0.10,0.15,0.50").
static void target_ctx_tier_weights(uint32_t seq_len, float out[6]) {
    const char* env_key = nullptr;
    if (seq_len <= 4096) {
        // Phase 1 (4K): 90% T4K + 10% T8K pre-warm
        const float def[6] = {0.90f, 0.10f, 0.00f, 0.00f, 0.00f, 0.00f};
        std::memcpy(out, def, sizeof(def));
        env_key = "TW_TIER_MIX_4K";
    } else if (seq_len <= 8192) {
        // Phase 2 (8K): 60% T8K + 5% T16K + 35% T4K anti-forgetting replay
        const float def[6] = {0.35f, 0.60f, 0.05f, 0.00f, 0.00f, 0.00f};
        std::memcpy(out, def, sizeof(def));
        env_key = "TW_TIER_MIX_8K";
    } else if (seq_len <= 16384) {
        // Phase 3 (16K): 50% T16K + 5% T32K + 25% T8K + 20% T4K replay
        const float def[6] = {0.20f, 0.25f, 0.50f, 0.05f, 0.00f, 0.00f};
        std::memcpy(out, def, sizeof(def));
        env_key = "TW_TIER_MIX_16K";
    } else if (seq_len <= 32768) {
        // Phase 4 (32K): 45% T32K + 5% T64K + 20% T16K + 15% T8K + 15% T4K replay
        const float def[6] = {0.15f, 0.15f, 0.20f, 0.45f, 0.05f, 0.00f};
        std::memcpy(out, def, sizeof(def));
        env_key = "TW_TIER_MIX_32K";
    } else if (seq_len <= 65536) {
        // Phase 5 (64K): 45% T64K + 5% T128K + 15% T32K + 15% T16K + 10% T8K + 10% T4K replay
        const float def[6] = {0.10f, 0.10f, 0.15f, 0.15f, 0.45f, 0.05f};
        std::memcpy(out, def, sizeof(def));
        env_key = "TW_TIER_MIX_64K";
    } else {
        // Phase 6 (128K): 50% T128K + 15% T64K (65% >=64K) + 10% T32K + 10% T16K + 5% T8K + 10% T4K replay
        const float def[6] = {0.10f, 0.05f, 0.10f, 0.10f, 0.15f, 0.50f};
        std::memcpy(out, def, sizeof(def));
        env_key = "TW_TIER_MIX_128K";
    }

    if (env_key) {
        const char* v = std::getenv(env_key);
        if (v && *v) {
            float parsed[6] = {0};
            std::stringstream ss(v);
            std::string tok;
            int idx = 0;
            float sum = 0.0f;
            while (idx < 6 && std::getline(ss, tok, ',')) {
                parsed[idx] = std::max(0.0f, (float)std::atof(tok.c_str()));
                sum += parsed[idx];
                ++idx;
            }
            if (idx == 6 && sum > 0.0f) {
                for (int i = 0; i < 6; ++i) out[i] = parsed[i] / sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
void PretrainDataset::discover_files() {
    files_.clear();
    std::unordered_set<std::string> seen_targets;
    std::vector<std::string> broken_links;
    size_t skipped_aliases = 0;

    std::vector<std::string> lang_dirs = {
        "indonesian", "english", "japanese", "korean", "chinese", "arabic",
        "mixed", "code", "math", "code_ts", "code_go", "code_py"
    };

    // Mode detection:
    //  - 9-bucket 6-language Tier A (code/ + math/ + id/ + ko/ + zh/ + ar/):
    //    EN 0.19 / JA 0.14 / ID 0.13 / KO 0.13 / ZH 0.11 / AR 0.10 / Code 0.08 / Math 0.06 / Mixed 0.06
    //  - 7-bucket quadrilingual (code/ + math/ + id/ + ko/):
    //    EN 0.24 / JA 0.18 / ID 0.16 / KO 0.16 / Code 0.10 / Math 0.08 / Mixed 0.08
    //  - 6-bucket trilingual (code/ + math/ + id/):
    //    EN 0.35 / JA 0.25 / ID 0.20 / Code 0.09 / Math 0.03 / Mixed 0.08
    //  - prose-only (bilingual / trilingual / quadrilingual / 6-language)
    auto has_bucket = [&](const char* name) -> bool {
        fs::path dir = fs::path(cfg_.corpus_root) / name;
        if (!fs::exists(dir)) return false;
        for (const auto& entry : fs::directory_iterator(dir)) {
            if (!entry.is_regular_file()) continue;
            std::string ext = entry.path().extension().string();
            if (ext == ".txt" || ext == ".jsonl" || ext == ".tsv") return true;
        }
        return false;
    };
    bool has_indonesian = has_bucket("indonesian");
    bool has_korean     = has_bucket("korean");
    bool has_chinese    = has_bucket("chinese");
    bool has_arabic     = has_bucket("arabic");
    bool has_code       = has_bucket("code");
    bool has_math       = has_bucket("math");
    const bool has_code_math = has_code && has_math;
    if (has_code_math && has_indonesian && has_korean && has_chinese && has_arabic) {
        std::cout << "[Dataset] Code+Math+6-Language (EN/JA/ID/KO/ZH/AR) corpora detected — nine-bucket Tier A 1.37B weights\n";
    } else if (has_code_math && has_indonesian && has_korean) {
        std::cout << "[Dataset] Code+Math+ID+KO corpora detected — seven-bucket quadrilingual 1B weights\n";
    } else if (has_code_math && !has_indonesian && !has_korean) {
        std::cout << "[Dataset] EN/JA/Code/Math corpus detected — quad weights\n";
    } else if (has_code_math) {
        std::cout << "[Dataset] Code+Math corpora detected — multi-bucket 1B weights\n";
    } else if (has_indonesian && has_korean && has_chinese && has_arabic) {
        std::cout << "[Dataset] 6-Language corpora detected — prose weights\n";
    } else if (has_indonesian && has_korean) {
        std::cout << "[Dataset] Indonesian+Korean corpora detected — quadrilingual weights "
                     "(EN 0.28 / JA 0.24 / ID 0.24 / KO 0.24)\n";
    } else if (has_indonesian) {
        std::cout << "[Dataset] Indonesian corpus detected — trilingual weights "
                     "(EN 0.30 / JA 0.25 / ID 0.45)\n";
    } else if (has_korean) {
        std::cout << "[Dataset] Korean corpus detected — trilingual EN/JA/KO weights "
                     "(EN 0.40 / JA 0.30 / KO 0.30)\n";
    }
    if (!has_code_math) {
        for (const char* v : {"TW_W_EN", "TW_W_JA", "TW_W_ID", "TW_W_KO", "TW_W_ZH", "TW_W_AR",
                              "TW_W_CODE", "TW_W_MATH", "TW_W_MIXED"}) {
            if (std::getenv(v)) {
                std::cout << "[Dataset] !! " << v << " is set but code/ or math/ "
                             "is empty — ALL TW_W_* overrides are being IGNORED\n";
                break;
            }
        }
    }
    if (has_code_math) {
        std::cout << "[Dataset] weights:";
        for (auto [name, l] : {std::pair{"en", Language::English},
                               {"ja", Language::Japanese},
                               {"id", Language::Indonesian},
                               {"ko", Language::Korean},
                               {"zh", Language::Chinese},
                               {"ar", Language::Arabic},
                               {"code", Language::Code},
                               {"math", Language::Math},
                               {"mixed", Language::Mixed}, {"ts", Language::CodeTS},
                               {"go", Language::CodeGo}, {"py", Language::CodePy}}) {
            float w = lang_sample_weight(l, stage_idx_, has_indonesian, true,
                                         has_korean, has_chinese, has_arabic);
            if (w > 0.0f) std::cout << " " << name << "=" << w;
        }
        std::cout << "\n";
    }

    for (const auto& dir_name : lang_dirs) {
        fs::path dir = fs::path(cfg_.corpus_root) / dir_name;
        if (!fs::exists(dir)) {
            std::cout << "[Dataset] Skipping missing dir: " << dir << "\n";
            continue;
        }
        Language lang = lang_from_dirname(dir_name);
        float weight  = lang_sample_weight(lang, stage_idx_, has_indonesian,
                                           has_code_math, has_korean,
                                           has_chinese, has_arabic);

        for (const auto& entry : fs::directory_iterator(dir)) {
            std::string ext = entry.path().extension().string();
            if (ext != ".txt" && ext != ".jsonl" && ext != ".tsv") continue;
            if (!entry.is_regular_file()) {
                // is_regular_file() is false for a dangling symlink, which is
                // how a whole bucket can vanish without a single message.
                broken_links.push_back(entry.path().string());
                continue;
            }

            std::error_code ec;
            fs::path resolved = fs::weakly_canonical(entry.path(), ec);
            if (ec || resolved.empty()) {
                ec.clear();
                resolved = fs::absolute(entry.path(), ec);
            }
            if (ec || resolved.empty()) {
                resolved = entry.path();
            }

            std::string resolved_str = resolved.string();
            if (!seen_targets.insert(resolved_str).second) {
                ++skipped_aliases;
                continue;
            }

            ec.clear();
            uint64_t byte_size = fs::file_size(resolved, ec);
            if (ec) {
                ec.clear();
                byte_size = fs::file_size(entry.path(), ec);
                if (ec) {
                    broken_links.push_back(entry.path().string());
                    continue;
                }
            }

            CorpusFile cf;
            cf.path       = resolved_str;
            cf.lang       = lang;
            cf.weight     = weight;
            cf.byte_size  = byte_size;
            cf.doc_mode   = file_uses_separator(resolved_str, cfg_.doc_separator);
            cf.ctx_tier   = detect_ctx_tier(resolved_str, lang, cf.doc_mode, cfg_.doc_separator);
            cf.is_longctx = ((uint8_t)cf.ctx_tier >= (uint8_t)CtxTier::T16K);
            files_.push_back(std::move(cf));
        }
    }

    // Sort by path for determinism
    std::sort(files_.begin(), files_.end(),
              [](const CorpusFile& a, const CorpusFile& b){ return a.path < b.path; });

    std::cout << "[Dataset] Found " << files_.size() << " unique corpus files";
    if (skipped_aliases > 0) {
        std::cout << " (skipped " << skipped_aliases << " symlink/alias duplicates)";
    }
    std::cout << "\n";
    for (const auto& f : files_) {
        std::cout << "  " << f.path << "  (" << f.byte_size/1024/1024 << " MB, "
                  << (f.doc_mode ? "doc-mode" : "line-mode")
                  << ", tier=" << ctx_tier_name(f.ctx_tier) << ")\n";
    }
    if (!broken_links.empty()) {
        std::cerr << "[Dataset] WARNING: " << broken_links.size()
                  << " unreadable entries (dangling symlink / permission):\n";
        for (const auto& b : broken_links) std::cerr << "    " << b << "\n";
    }
    // A bucket directory that exists but contributes no bytes silently changes
    // the sampling mode (this is how the math bucket disappeared: its only file
    // was a dangling symlink, so has_math stayed false and the six-bucket
    // weights never activated).
    for (const auto& dir_name : lang_dirs) {
        fs::path dir = fs::path(cfg_.corpus_root) / dir_name;
        if (!fs::exists(dir)) continue;
        Language l = lang_from_dirname(dir_name);
        uint64_t bytes = 0;
        for (const auto& f : files_) if (f.lang == l) bytes += f.byte_size;
        if (bytes == 0)
            std::cerr << "[Dataset] WARNING: bucket '" << dir_name
                      << "' exists but has 0 usable bytes — it will never be sampled\n";
    }
}

void PretrainDataset::rebuild_distribution() {
    // Sampling weight per file.
    //
    // The language weights from lang_sample_weight() (EN 0.55 / JA 0.45) must
    // control the LANGUAGE ratio. Multiplying them by the raw file size — as
    // this did previously — lets corpus size override that intent: with
    // EN=4071MB vs JA=2043MB the actual token exposure came out 70.9/29.1
    // instead of 55/45, starving JA by 35% of its budget.
    //
    // Every shard yields the same token count (target_samples =
    // shard_tokens / seq_len in load_shard), so the file-selection ratio IS
    // the trained-token ratio.
    //
    // Fix: normalise each file's size by the TOTAL size of its own language.
    // The language weight then becomes absolute, while files within a language
    // still stay proportional to their size.
    //     w = lang_weight * (file_size / total_size_of_that_language)
    constexpr size_t kNumLangs = static_cast<size_t>(Language::Count);
    constexpr size_t kNumTiers = static_cast<size_t>(CtxTier::Count);
    double lang_total[kNumLangs] = {0};
    double tier_bytes[kNumLangs][kNumTiers] = {{0}};
    for (const auto& f : files_) {
        size_t li = (size_t)f.lang;
        size_t ti = (size_t)f.ctx_tier;
        if (li < kNumLangs && ti < kNumTiers) {
            lang_total[li]     += (double)f.byte_size;
            tier_bytes[li][ti] += (double)f.byte_size;
        }
    }

    // 6-tier progressive anti-forgetting curriculum mix for current seq_len
    const uint32_t cur_seq = seq_len_atomic_.load(std::memory_order_acquire);
    float target_tw[kNumTiers] = {0};
    target_ctx_tier_weights(cur_seq, target_tw);

    // Per-language effective tier shares: if a language bucket has 0 bytes in
    // tier `t`, redistribute target_tw[t] to the nearest populated tier (preferring
    // longer tier first so long-context attention budget never collapses downward).
    float eff_tw[kNumLangs][kNumTiers] = {{0}};
    for (size_t li = 0; li < kNumLangs; ++li) {
        if (lang_total[li] <= 0.0) continue;
        for (size_t t = 0; t < kNumTiers; ++t) {
            if (target_tw[t] <= 0.0f) continue;
            if (tier_bytes[li][t] > 0.0) {
                eff_tw[li][t] += target_tw[t];
            } else {
                // Find nearest populated tier (prefer higher/longer on tie)
                int best = -1;
                for (int dist = 1; dist < (int)kNumTiers && best < 0; ++dist) {
                    if ((int)t + dist < (int)kNumTiers && tier_bytes[li][t + dist] > 0.0) {
                        best = (int)t + dist;
                    } else if ((int)t - dist >= 0 && tier_bytes[li][t - dist] > 0.0) {
                        best = (int)t - dist;
                    }
                }
                if (best >= 0) eff_tw[li][best] += target_tw[t];
            }
        }
        float sum = 0.0f;
        for (size_t t = 0; t < kNumTiers; ++t) sum += eff_tw[li][t];
        if (sum > 0.0f) {
            for (size_t t = 0; t < kNumTiers; ++t) eff_tw[li][t] /= sum;
        }
    }

    std::cout << "[Dataset] Context-tier mix at seq_len=" << cur_seq << " ("
              << "4K=" << (int)(target_tw[0]*100+0.5f) << "% "
              << "8K=" << (int)(target_tw[1]*100+0.5f) << "% "
              << "16K=" << (int)(target_tw[2]*100+0.5f) << "% "
              << "32K=" << (int)(target_tw[3]*100+0.5f) << "% "
              << "64K=" << (int)(target_tw[4]*100+0.5f) << "% "
              << "128K=" << (int)(target_tw[5]*100+0.5f) << "%)\n";

    std::vector<float> weights;
    weights.reserve(files_.size());
    for (const auto& f : files_) {
        size_t li = (size_t)f.lang;
        size_t ti = (size_t)f.ctx_tier;
        double t_tot = (li < kNumLangs && ti < kNumTiers) ? tier_bytes[li][ti] : 0.0;
        float w = 0.0f;
        if (f.byte_size > 0 && t_tot > 0.0 && li < kNumLangs && ti < kNumTiers) {
            w = f.weight * eff_tw[li][ti] * (float)((double)f.byte_size / t_tot);
        }
        weights.push_back(w);
    }
    {
        std::lock_guard<std::mutex> lock(dist_mtx_);
        file_weights_ = std::move(weights);
        file_dist_ = std::discrete_distribution<size_t>(
            file_weights_.begin(), file_weights_.end()
        );
    }
}

void PretrainDataset::update_lang_weights() {
    bool has_indonesian = false, has_korean = false, has_chinese = false, has_arabic = false;
    bool has_code = false, has_math = false;
    for (const auto& f : files_) {
        if (f.lang == Language::Indonesian) has_indonesian = true;
        if (f.lang == Language::Korean)     has_korean = true;
        if (f.lang == Language::Chinese)    has_chinese = true;
        if (f.lang == Language::Arabic)     has_arabic = true;
        if (f.lang == Language::Code)       has_code = true;
        if (f.lang == Language::Math)       has_math = true;
    }
    const bool has_code_math = has_code && has_math;
    for (auto& f : files_) {
        f.weight = lang_sample_weight(f.lang, (int)stage_idx_, has_indonesian,
                                      has_code_math, has_korean,
                                      has_chinese, has_arabic);
    }
}

void PretrainDataset::prefetch_loop() {
    uint64_t empty_count = 0;
    while (!stop_flag_.load()) {
        auto shard = load_shard();
        if (!shard || shard->n_samples == 0) {
            if (++empty_count % 100 == 0)
                std::cout << "[prefetch] " << empty_count << " empty shards\n" << std::flush;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            continue;
        }
        empty_count = 0;

        std::unique_lock<std::mutex> lock(ring_mtx_);
        ring_cv_not_full_.wait(lock, [this]{
            return ready_shards_.size() < cfg_.prefetch_shards || stop_flag_.load();
        });
        if (stop_flag_.load()) break;
        ready_shards_.push_back(shard);
        ring_cv_not_empty_.notify_one();
    }
}

std::shared_ptr<Shard> PretrainDataset::load_shard() {
    if (files_.empty()) return nullptr;

    // Read seq_len atomically to avoid data race with set_seq_len() / advance_curriculum()
    uint32_t seq_len = seq_len_atomic_.load(std::memory_order_acquire);

    // Pick a file with weighted sampling (protected against rebuild race)
    size_t file_idx;
    {
        std::lock_guard<std::mutex> lock(dist_mtx_);
        file_idx = file_dist_(rng_);
    }
    const CorpusFile& cf = files_[file_idx];

    auto shard = std::make_shared<Shard>();
    shard->seq_len = seq_len;
    shard->lang = cf.lang;

    std::ifstream f(cf.path);
    if (!f) {
        std::cerr << "[Dataset] Cannot open: " << cf.path << "\n";
        return shard;
    }

    // Seek to random offset to avoid always reading from the top, while still
    // sampling byte 0 directly ~6% of the time so leading documents are reached
    // cleanly without needing wrap-around.
    uint64_t file_size = cf.byte_size;
    uint64_t start_offset = 0;
    if (file_size > 1024) {
        uint64_t max_offset = file_size - 512;
        start_offset = ((rng_() & 15ULL) == 0ULL) ? 0ULL : (rng_() % max_offset);
        if (start_offset > 0) {
            f.seekg(static_cast<std::streamoff>(start_offset));
            std::string discard;
            std::getline(f, discard); // skip partial line
        }
    }

    TokenPacker packer(seq_len, cfg_.bos_id);
    std::vector<uint32_t> ids;
    std::string line;
    // Scale effective shard token capacity at long context (64K/128K) so every
    // shard holds >= 2 * kMixShards samples and staggered admission never discards
    // ~45% of long-context samples (nor yields 0 samples if shard_tokens < seq_len).
    const uint64_t eff_shard_tokens = std::max<uint64_t>(
        (uint64_t)cfg_.shard_tokens,
        (uint64_t)kMixShards * (uint64_t)seq_len * 2ULL);
    uint32_t target_samples = (uint32_t)std::max<uint64_t>(1ULL, eff_shard_tokens / (uint64_t)seq_len);

    // Pre-allocate shard token storage
    shard->tokens.reserve((size_t)target_samples * seq_len);
    std::vector<uint32_t> seq(seq_len);

    uint64_t n_lines = 0;
    uint64_t n_docs  = 0;

    // Tokenize one document (or continuation segment of a giant book > max_doc*8)
    // without artificially slicing genuine 64K-128K documents or dropping blank lines.
    // Strips internal EOS/BOS markers between continuation chunks so intra-document
    // masking (doc_ids) preserves the FULL unbroken 64K-128K attention span!
    const size_t max_doc = std::max<size_t>(std::max<size_t>(256, cfg_.max_doc_bytes),
                                            (size_t)seq_len * 5);
    auto emit_doc = [&](std::string& doc, bool doc_already_started = false, bool doc_continues = false) {
        if (doc.empty()) return;
        size_t pos = 0;
        bool is_first_chunk = !doc_already_started;
        while (pos < doc.size() && shard->n_samples < target_samples) {
            size_t take = std::min(max_doc, doc.size() - pos);
            if (pos + take < doc.size()) {
                // Prefer to break right AFTER the last newline inside the window so a
                // source file is never split mid-statement AND blank lines are kept verbatim.
                size_t nl = doc.rfind('\n', pos + take - 1);
                if (nl != std::string::npos && nl > pos + max_doc / 2) {
                    take = (nl - pos) + 1;
                } else {
                    // Otherwise back up to a UTF-8 lead byte so no codepoint is
                    // cut in half.
                    while (take > 1 &&
                           (static_cast<unsigned char>(doc[pos + take]) & 0xC0) == 0x80)
                        --take;
                }
            }
            std::string chunk = doc.substr(pos, take);
            pos += take;
            const bool is_last_chunk = (!doc_continues && pos >= doc.size());
            tokenize_line(chunk, ids);
            if (ids.empty()) continue;
            // Preserve ONE BOS at start of doc and ONE EOS at end of doc
            // across continuation chunks so intra-doc masking never breaks a
            // continuous 64K-128K book or repository!
            if (!is_first_chunk && !ids.empty() && ids.front() == cfg_.bos_id) {
                ids.erase(ids.begin());
            }
            if (!is_last_chunk && !ids.empty() && ids.back() == cfg_.eos_id) {
                ids.pop_back();
            }
            is_first_chunk = false;
            if (ids.empty()) continue;
            packer.feed(ids);
            ++n_docs;
            while (packer.has_sequence() && shard->n_samples < target_samples) {
                packer.pop_sequence(seq.data());
                shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                ++shard->n_samples;
            }
        }
        doc.clear();
    };

    if (cf.doc_mode) {
        // Documents span multiple lines and end at a separator line. Blank
        // lines are content here (indentation/structure in code and math), so
        // they are kept verbatim.
        std::string doc;
        doc.reserve(max_doc + 1024);
        // The random seek above lands mid-document unless start_offset == 0;
        // skip to the next separator so we never train on a half document.
        // If EOF is reached before filling target_samples (common in 64K/128K
        // multi-doc files), wrap ONCE to byte 0 so shards are never empty.
        bool synced  = (start_offset == 0);
        bool wrapped = false;
        bool doc_started = false;
        while (shard->n_samples < target_samples) {
            if (!std::getline(f, line)) {
                if (synced && !doc.empty()) {
                    emit_doc(doc, doc_started, /*doc_continues=*/false);
                    doc_started = false;
                }
                if (!wrapped && start_offset > 0 && shard->n_samples < target_samples) {
                    wrapped = true;
                    f.clear();
                    f.seekg(0);
                    synced = true;
                    doc.clear();
                    doc_started = false;
                    continue;
                }
                break;
            }
            ++n_lines;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == cfg_.doc_separator) {
                if (!synced) { synced = true; doc.clear(); doc_started = false; continue; }
                emit_doc(doc, doc_started, /*doc_continues=*/false);
                doc_started = false;
                if (wrapped) {
                    std::streampos p = f.tellg();
                    if (p != std::streampos(-1) && (uint64_t)p >= start_offset) break;
                }
                continue;
            }
            if (!synced) continue;
            if (doc.size() + line.size() + 1 > (size_t)max_doc * 8) {
                doc += '\n';
                emit_doc(doc, doc_started, /*doc_continues=*/true);
                doc_started = true;
            }
            if (!doc.empty()) doc += '\n';
            doc += line;
        }
        emit_doc(doc, doc_started, /*doc_continues=*/false);
    } else {
        // Legacy layout: one document per line (also wraps once if needed).
        bool wrapped = false;
        while (shard->n_samples < target_samples) {
            if (!std::getline(f, line)) {
                if (!wrapped && start_offset > 0 && shard->n_samples < target_samples) {
                    wrapped = true;
                    f.clear();
                    f.seekg(0);
                    continue;
                }
                break;
            }
            if (line.empty()) continue;
            if (!line.empty() && line.back() == '\r') line.pop_back();
            ++n_lines;
            emit_doc(line);
            if (wrapped) {
                std::streampos p = f.tellg();
                if (p != std::streampos(-1) && (uint64_t)p >= start_offset) break;
            }
        }
    }

    // Debug: one-time print showing prefetch is working
    static bool showed_nlines = false;
    if (n_lines > 0 && !showed_nlines) {
        showed_nlines = true;
        auto slash = cf.path.find_last_of("/\\");
        std::string fname = (slash == std::string::npos) ? cf.path : cf.path.substr(slash + 1);
        std::cout << "[prefetch] file=" << fname
                  << (cf.doc_mode ? " (doc-mode)" : " (line-mode)")
                  << " lines=" << n_lines
                  << " docs=" << n_docs
                  << " samples=" << shard->n_samples
                  << "\n" << std::flush;
    }

    // Shuffle sequences within shard
    if (shard->n_samples > 1) {
        std::vector<uint32_t> indices(shard->n_samples);
        std::iota(indices.begin(), indices.end(), 0);
        std::shuffle(indices.begin(), indices.end(), rng_);
        std::vector<uint32_t> shuffled;
        shuffled.reserve(shard->tokens.size());
        for (uint32_t idx : indices) {
            auto it = shard->tokens.begin() + (size_t)idx * seq_len;
            shuffled.insert(shuffled.end(), it, it + seq_len);
        }
        shard->tokens = std::move(shuffled);
    }

    return shard;
}

void PretrainDataset::tokenize_line(const std::string& text, std::vector<uint32_t>& ids) {
    ids.clear();
    if (tokenize_fn_) {
        tokenize_fn_(text, ids);
    } else {
        // Fallback: character-level UTF-8 byte tokenization (placeholder)
        // In production, always set tokenize_fn_ before calling init().
        ids.reserve(text.size());
        for (unsigned char c : text) ids.push_back((uint32_t)c);
    }
}

void PretrainDataset::print_info(std::ostream& os) const {
    os << "=== PretrainDataset ===\n";
    os << "  Corpus root  : " << cfg_.corpus_root << "\n";
    os << "  Files        : " << files_.size() << "\n";
    os << "  Seq len      : " << current_seq_len() << "\n";
    os << "  Stage        : " << stage_idx_ << " / " << cfg_.curriculum.size() << "\n";
    os << "  Tokens used  : " << tokens_consumed_.load() << "\n";

    uint64_t total_bytes = 0;
    for (const auto& f : files_) total_bytes += f.byte_size;
    os << "  Total data   : " << total_bytes/1024/1024/1024 << " GB\n";
}

// =============================================================================
// TokenPacker
// =============================================================================

void TokenPacker::feed(const std::vector<uint32_t>& ids) {
    // NOTE: `ids` already carries its own BOS/END markers — it comes from
    // tok.encode(text, /*add_bos=*/true, /*add_eos=*/true) in train_cuda.cu,
    // so every document is already wrapped as [BOS(0) ... END(4)]. This
    // function used to additionally push_back(eos_id_) here, where
    // eos_id_ was passed in as 0 (actually the model's BOS/<|endoftext|>
    // id, not the true EOS id 4). That duplicated a BOS-like token at
    // every document boundary, producing "...END(4), 0, 0, NEXT_DOC..."
    // instead of the intended "...END(4), 0, NEXT_DOC...". The natural
    // END->BOS transition already IS the document boundary marker, so no
    // extra token is needed — just append the document's own ids.
    for (uint32_t id : ids) buffer_.push_back(id);
}

bool TokenPacker::pop_sequence(uint32_t* dst) {
    if (buffer_.size() < seq_len_) return false;
    for (uint32_t i = 0; i < seq_len_; ++i) {
        dst[i] = buffer_.front();
        buffer_.pop_front();
    }
    ++n_seqs_;
    return true;
}
