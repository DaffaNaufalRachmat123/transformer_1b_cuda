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
    : cfg_(cfg), fact_rng_(cfg.seed ^ 0xFACC7777ULL), rng_(cfg.seed), mix_rng_(cfg.seed ^ 0x9E3779B97F4A7C15ULL)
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
    if (!cfg_.manifest_path.empty()) {
        if (!load_clkt_manifest_indexes()) {
            std::cerr << "[Dataset][CLKT] Failed validating CLKT manifest indexes: "
                      << cfg_.manifest_path << "\n";
            return false;
        }
    }
    if (files_.empty()) {
        std::cerr << "[Dataset] No corpus files found in: " << cfg_.corpus_root << "\n";
        return false;
    }
    // BUG-15: Refresh CLKT/language weights AFTER loading manifest indexes and BEFORE
    // building file_dist_ so Mixed/indexed/fact shards are active from batch 0 even on
    // 6-language prose corpora (without code/ or math/) and without forcing transition_phase().
    update_lang_weights();
    rebuild_distribution();

    // Start prefetch background thread
    prefetch_thread_ = std::thread([this]{ prefetch_loop(); });
    return true;
}

// Minimal JSON string/uint64 extractors for companion .idx.jsonl (zero external deps)
static bool clkt_json_get_str(const std::string& line, const std::string& key, std::string& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size() || line[p] != '"') return false;
    ++p;
    out.clear();
    while (p < line.size()) {
        if (line[p] == '\\' && p + 1 < line.size()) {
            out.push_back(line[p + 1]);
            p += 2;
            continue;
        }
        if (line[p] == '"') return true;
        out.push_back(line[p++]);
    }
    return false;
}

static bool clkt_json_get_u64(const std::string& line, const std::string& key, uint64_t& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) ++p;
    if (p >= line.size() || (line[p] < '0' || line[p] > '9')) return false;
    uint64_t v = 0;
    while (p < line.size() && line[p] >= '0' && line[p] <= '9') {
        v = v * 10ULL + (uint64_t)(line[p++] - '0');
    }
    out = v;
    return true;
}

// Portable zero-dependency FIPS 180-4 SHA-256 for BUG-05 / BUG-10 verification
static std::string clkt_sha256_hex(const uint8_t* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = ((uint32_t)blk[i*4] << 24) | ((uint32_t)blk[i*4+1] << 16)
                 | ((uint32_t)blk[i*4+2] << 8) | (uint32_t)blk[i*4+3];
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i-15], 7) ^ rotr(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = rotr(w[i-2], 17) ^ rotr(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    };

    size_t pos = 0;
    while (pos + 64 <= len) { compress(data + pos); pos += 64; }
    uint8_t tail[128] = {0};
    size_t rem = len - pos;
    if (rem > 0) std::memcpy(tail, data + pos, rem);
    tail[rem] = 0x80u;
    size_t total_tail = (rem < 56) ? 64 : 128;
    uint64_t bit_len = (uint64_t)len * 8ULL;
    for (int i = 0; i < 8; ++i) tail[total_tail - 1 - i] = (uint8_t)((bit_len >> (i * 8)) & 0xFFu);
    compress(tail);
    if (total_tail == 128) compress(tail + 64);

    static const char* kHex = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
        for (int s = 28; s >= 0; s -= 4) out.push_back(kHex[(h[i] >> s) & 0xFu]);
    }
    return out;
}

static std::string clkt_sha256_str(const std::string& s) {
    return clkt_sha256_hex(reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

static bool clkt_json_get_bool(const std::string& text, const std::string& key, bool& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
    if (text.compare(p, 4, "true") == 0)  { out = true;  return true; }
    if (text.compare(p, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool clkt_json_get_double(const std::string& text, const std::string& key, double& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t')) ++p;
    if (p >= text.size()) return false;
    const char* start = text.c_str() + p;
    char* end = nullptr;
    double v = std::strtod(start, &end);
    if (end == start) return false;
    out = v;
    return true;
}

static bool clkt_json_extract_delimited(const std::string& text, const std::string& key,
                                        char open_c, char close_c, std::string& out) {
    std::string pat = "\"" + key + "\":";
    size_t p = text.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\r' || text[p] == '\n')) ++p;
    if (p >= text.size() || text[p] != open_c) return false;
    int depth = 0;
    bool in_str = false;
    for (size_t i = p; i < text.size(); ++i) {
        char c = text[i];
        if (in_str) {
            if (c == '\\' && i + 1 < text.size()) { ++i; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open_c) ++depth;
        else if (c == close_c) {
            if (--depth == 0) {
                out = text.substr(p, i - p + 1);
                return true;
            }
        }
    }
    return false;
}

static void clkt_json_parse_u64_map(const std::string& obj, std::unordered_map<std::string, uint64_t>& out) {
    size_t p = 0;
    while (p < obj.size()) {
        size_t q1 = obj.find('"', p);
        if (q1 == std::string::npos) break;
        size_t q2 = obj.find('"', q1 + 1);
        if (q2 == std::string::npos) break;
        std::string k = obj.substr(q1 + 1, q2 - q1 - 1);
        size_t col = obj.find(':', q2 + 1);
        if (col == std::string::npos) break;
        size_t vp = col + 1;
        while (vp < obj.size() && (obj[vp] == ' ' || obj[vp] == '\t' || obj[vp] == '\r' || obj[vp] == '\n')) ++vp;
        if (vp < obj.size() && obj[vp] >= '0' && obj[vp] <= '9') {
            uint64_t v = 0;
            while (vp < obj.size() && obj[vp] >= '0' && obj[vp] <= '9') {
                v = v * 10ULL + (uint64_t)(obj[vp++] - '0');
            }
            out[k] = v;
        }
        p = vp;
    }
}

static Language lang_from_iso(const std::string& iso) {
    if (iso == "en") return Language::English;
    if (iso == "ja") return Language::Japanese;
    if (iso == "id") return Language::Indonesian;
    if (iso == "ko") return Language::Korean;
    if (iso == "zh") return Language::Chinese;
    if (iso == "ar") return Language::Arabic;
    return Language::Mixed;
}

static std::string classify_file_budget_group(const CorpusFile& cf, bool has_indexed, float align_w) {
    if (cf.is_fact_shard) return "facts";
    if (cf.is_indexed_pair) return "alignment";
    if (cf.lang == Language::Mixed) {
        return (!has_indexed && align_w > 0.0f) ? "alignment" : "general";
    }
    if (cf.lang == Language::Code || cf.lang == Language::CodeTS ||
        cf.lang == Language::CodeGo || cf.lang == Language::CodePy) {
        return "code";
    }
    if (cf.lang == Language::Math) return "knowledge";
    std::string low = cf.path;
    std::transform(low.begin(), low.end(), low.begin(),
                   [](unsigned char c){ return (char)std::tolower(c); });
    if (low.find("wiki") != std::string::npos || low.find("science") != std::string::npos ||
        low.find("stem") != std::string::npos || low.find("knowledge") != std::string::npos ||
        low.find("paper") != std::string::npos || low.find("textbook") != std::string::npos) {
        return "knowledge";
    }
    return "general";
}

bool PretrainDataset::parse_clkt_shard_array(const std::string& content, const std::string& array_key,
                                             bool is_fact_stream, size_t& shards_loaded) {
    shards_loaded = 0;
    std::string arr;
    if (!clkt_json_extract_delimited(content, array_key, '[', ']', arr)) return true;

    size_t pos = 0;
    while ((pos = arr.find("\"text_path\"", pos)) != std::string::npos) {
        size_t obj_start = std::string::npos;
        {
            int bdepth = 0;
            for (size_t i = pos; i > 0; --i) {
                char c = arr[i - 1];
                if (c == '}') ++bdepth;
                else if (c == '{') {
                    if (bdepth == 0) { obj_start = i - 1; break; }
                    --bdepth;
                }
            }
        }
        if (obj_start == std::string::npos) break;
        // Find matching closing '}' for this shard object (may contain nested by_direction/by_task objects!)
        int depth = 0;
        bool in_str = false;
        size_t obj_end = std::string::npos;
        for (size_t i = obj_start; i < arr.size(); ++i) {
            char c = arr[i];
            if (in_str) {
                if (c == '\\' && i + 1 < arr.size()) { ++i; continue; }
                if (c == '"') in_str = false;
                continue;
            }
            if (c == '"') { in_str = true; continue; }
            if (c == '{') ++depth;
            else if (c == '}') {
                if (--depth == 0) { obj_end = i; break; }
            }
        }
        if (obj_end == std::string::npos) break;
        std::string obj = arr.substr(obj_start, obj_end - obj_start + 1);
        pos = std::max(pos + 11, obj_end + 1);

        std::string tpath, ipath;
        if (!clkt_json_get_str(obj, "text_path", tpath) || !clkt_json_get_str(obj, "index_path", ipath))
            continue;

        std::error_code ec;
        if (!fs::is_regular_file(tpath, ec) || !fs::is_regular_file(ipath, ec)) {
            std::cerr << "[Dataset][CLKT] Missing " << array_key << " shard or companion index: "
                      << tpath << " / " << ipath << "\n";
            return false;
        }
        uint64_t fsize = fs::file_size(tpath, ec);
        if (ec || fsize == 0) {
            std::cerr << "[Dataset][CLKT] Empty/unreadable shard: " << tpath << "\n";
            return false;
        }

        std::ifstream idx_f(ipath);
        std::ifstream txt_f(tpath, std::ios::binary);
        if (!idx_f || !txt_f) return false;
        std::vector<IndexedRecordEntry> entries;
        std::string ln;
        while (std::getline(idx_f, ln)) {
            if (ln.empty()) continue;
            IndexedRecordEntry e;
            clkt_json_get_str(ln, "record_id", e.record_id);
            clkt_json_get_str(ln, "group_id",  e.group_id);
            clkt_json_get_str(ln, "fact_id",   e.fact_id);
            clkt_json_get_str(ln, "domain",    e.domain);
            clkt_json_get_str(ln, "task",      e.task);
            clkt_json_get_str(ln, "src_lang",  e.src_lang);
            clkt_json_get_str(ln, "tgt_lang",  e.tgt_lang);
            clkt_json_get_str(ln, "checksum",  e.checksum);
            uint64_t tc = 0;
            bool ok_off = clkt_json_get_u64(ln, "byte_offset", e.byte_offset);
            bool ok_len = clkt_json_get_u64(ln, "byte_length", e.byte_length);
            clkt_json_get_u64(ln, "target_byte_offset", e.target_byte_offset);
            clkt_json_get_u64(ln, "token_count", tc);
            e.token_count = (uint32_t)tc;
            if (!ok_off || !ok_len || e.byte_length == 0 || e.byte_offset + e.byte_length > fsize) {
                std::cerr << "[Dataset][CLKT] Out-of-bounds index record in " << ipath
                          << " (record_id=" << e.record_id << " offset=" << e.byte_offset
                          << " len=" << e.byte_length << " file_size=" << fsize << ")\n";
                return false;
            }
            if (!is_fact_stream && e.target_byte_offset >= e.byte_length) {
                std::cerr << "[Dataset][CLKT] Invalid target_byte_offset in " << ipath
                          << " (record_id=" << e.record_id << ")\n";
                return false;
            }
            // BUG-05: Strict SHA-256 byte-slice verification before ANY batch can be emitted!
            if (e.checksum.size() != 64) {
                std::cerr << "[Dataset][CLKT] Missing/invalid 64-hex SHA-256 checksum in " << ipath
                          << " (record_id=" << e.record_id << ")\n";
                clkt_checksum_failures_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            std::string slice(e.byte_length, '\0');
            txt_f.seekg(static_cast<std::streamoff>(e.byte_offset));
            txt_f.read(&slice[0], static_cast<std::streamsize>(e.byte_length));
            if ((uint64_t)txt_f.gcount() != e.byte_length) {
                std::cerr << "[Dataset][CLKT] Short read verifying " << tpath
                          << " record_id=" << e.record_id << "\n";
                clkt_checksum_failures_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }
            std::string actual_sha = clkt_sha256_str(slice);
            if (actual_sha != e.checksum) {
                std::cerr << "[Dataset][CLKT] CHECKSUM MISMATCH in " << tpath
                          << " record_id=" << e.record_id
                          << " expected=" << e.checksum << " actual=" << actual_sha << "\n";
                clkt_checksum_failures_.fetch_add(1, std::memory_order_relaxed);
                return false;
            }

            if (!is_fact_stream) {
                std::string ckey = e.task + "|" + e.src_lang + "|" + e.tgt_lang;
                auto& cell = clkt_cell_quotas_[ckey];
                cell.task = e.task;
                cell.src_lang = e.src_lang;
                cell.tgt_lang = e.tgt_lang;
            }
            entries.push_back(std::move(e));
        }
        if (entries.empty()) {
            std::cerr << "[Dataset][CLKT] Index contains zero valid records: " << ipath << "\n";
            return false;
        }

        Language shard_lang = is_fact_stream ? lang_from_iso(entries.front().src_lang) : Language::Mixed;
        bool attached = false;
        fs::path norm_t = fs::weakly_canonical(tpath, ec);
        for (auto& cf : files_) {
            if (fs::weakly_canonical(cf.path, ec) == norm_t) {
                cf.index_path = ipath;
                cf.is_indexed_pair = !is_fact_stream;
                cf.is_fact_shard   = is_fact_stream;
                cf.budget_group    = is_fact_stream ? "facts" : "alignment";
                cf.index_entries   = std::move(entries);
                cf.doc_mode        = true;
                attached = true;
                break;
            }
        }
        if (!attached) {
            CorpusFile cf;
            cf.path            = tpath;
            cf.lang            = shard_lang;
            cf.weight          = is_fact_stream ? clkt_fact_weight_override_
                                                : ((clkt_alignment_weight_override_ > 0.0f) ? clkt_alignment_weight_override_ : 0.10f);
            cf.byte_size       = fsize;
            cf.doc_mode        = true;
            cf.ctx_tier        = CtxTier::T4K;
            cf.index_path      = ipath;
            cf.is_indexed_pair = !is_fact_stream;
            cf.is_fact_shard   = is_fact_stream;
            cf.budget_group    = is_fact_stream ? "facts" : "alignment";
            cf.index_entries   = std::move(entries);
            files_.push_back(std::move(cf));
        }
        shards_loaded++;
    }
    return true;
}

void PretrainDataset::apply_phase_clkt_targets(uint32_t phase_idx) {
    std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
    clkt_bucket_progress_.clear();
    if (!clkt_phases_.empty()) {
        uint32_t pi = std::min<uint32_t>(phase_idx, (uint32_t)clkt_phases_.size() - 1);
        const auto& pt = clkt_phases_[pi];
        for (const auto& kv : pt.group_targets) {
            clkt_bucket_progress_[kv.first].target_tokens = kv.second;
        }
        if (!pt.subquota_targets.empty()) {
            clkt_subquota_targets_ = pt.subquota_targets;
        }
        // Update alignment weight override for the active phase if alignment target specified
        auto ait = pt.group_targets.find("alignment");
        if (ait != pt.group_targets.end() && pt.phase_tokens > 0) {
            clkt_alignment_weight_override_ = (float)((double)ait->second / (double)pt.phase_tokens);
        }
    } else if (clkt_total_budget_tokens_ > 0) {
        double aw = (clkt_alignment_weight_override_ >= 0.0f) ? (double)clkt_alignment_weight_override_ : 0.0;
        double fw = (double)clkt_fact_weight_override_;
        uint64_t a_tok = (uint64_t)((double)clkt_total_budget_tokens_ * aw);
        uint64_t f_tok = (uint64_t)((double)clkt_total_budget_tokens_ * fw);
        uint64_t g_tok = (clkt_total_budget_tokens_ > a_tok + f_tok) ? (clkt_total_budget_tokens_ - a_tok - f_tok) : 1ULL;
        clkt_bucket_progress_["alignment"].target_tokens = a_tok;
        clkt_bucket_progress_["general"].target_tokens   = g_tok;
        if (f_tok > 0) clkt_bucket_progress_["facts"].target_tokens = f_tok;
    }

    // Distribute per-task alignment subquota targets across populated cells of each task (BUG-22)
    if (!clkt_cell_quotas_.empty()) {
        std::unordered_map<std::string, size_t> cells_per_task;
        for (const auto& kv : clkt_cell_quotas_) cells_per_task[kv.second.task]++;
        uint64_t align_budget = 0;
        auto abit = clkt_bucket_progress_.find("alignment");
        if (abit != clkt_bucket_progress_.end() && abit->second.target_tokens > 0) {
            align_budget = abit->second.target_tokens;
        } else {
            align_budget = (clkt_total_budget_tokens_ > 0 && clkt_alignment_weight_override_ > 0.0f)
                ? (uint64_t)((double)clkt_total_budget_tokens_ * (double)clkt_alignment_weight_override_)
                : 1'000'000ULL;
        }
        for (auto& kv : clkt_cell_quotas_) {
            const std::string& tk = kv.second.task;
            size_t cnt = std::max<size_t>(1, cells_per_task[tk]);
            auto sit = clkt_subquota_targets_.find(tk);
            if (sit != clkt_subquota_targets_.end() && sit->second > 0) {
                kv.second.target_tokens = std::max<uint64_t>(1ULL, sit->second / (uint64_t)cnt);
            } else {
                kv.second.target_tokens = std::max<uint64_t>(1ULL, align_budget / (uint64_t)clkt_cell_quotas_.size());
            }
        }
    }
}

bool PretrainDataset::load_clkt_manifest_indexes() {
    std::ifstream mf(cfg_.manifest_path, std::ios::binary);
    if (!mf) {
        std::cerr << "[Dataset][CLKT] Cannot open manifest: " << cfg_.manifest_path << "\n";
        return false;
    }
    std::string content((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
    clkt_manifest_sha256_ = clkt_sha256_str(content);

    // BUG-16: Distinguish explicit "pilot" mode from strict "full" production mode!
    std::string mode_str;
    clkt_is_pilot_mode_ = (clkt_json_get_str(content, "mode", mode_str) && mode_str == "pilot");

    // BUG-04 / BUG-08 / BUG-19: Parse paired_required, alignment_pct, fact_budget_pct, fact_max_repeats, max_group_repeats, total_tokens
    bool paired_req = true;
    (void)clkt_json_get_bool(content, "paired_required", paired_req);
    clkt_paired_required_ = paired_req;

    uint64_t align_pct = 0;
    if (clkt_json_get_u64(content, "alignment_pct", align_pct) && align_pct <= 50) {
        clkt_alignment_weight_override_ = (float)align_pct / 100.0f;
    }
    double fact_pct = 0.0;
    if (clkt_json_get_double(content, "fact_budget_pct", fact_pct) && fact_pct > 0.0 && fact_pct < 50.0) {
        clkt_fact_weight_override_ = (float)(fact_pct / 100.0);
        // Prime fact_credit_ so locked source facts begin appearing on shard 1 (not after 20 shards)
        fact_credit_ = 1.0 - (double)clkt_fact_weight_override_;
    }
    uint64_t fact_max_rep = 0;
    if (clkt_json_get_u64(content, "fact_max_repeats", fact_max_rep)) {
        clkt_fact_max_repeats_ = (uint32_t)fact_max_rep;
    }
    uint64_t max_rep = 0;
    if (clkt_json_get_u64(content, "max_group_repeats", max_rep) && max_rep > 0) {
        cfg_.clkt_max_group_repeats = (uint32_t)max_rep;
    }
    (void)clkt_json_get_u64(content, "total_tokens", clkt_total_budget_tokens_);

    // BUG-22: Parse top-level alignment_subquotas_total and per-phase budget_tokens / alignment_subquotas
    std::string subq_obj;
    if (clkt_json_extract_delimited(content, "alignment_subquotas_total", '{', '}', subq_obj)) {
        clkt_json_parse_u64_map(subq_obj, clkt_subquota_targets_);
    }
    clkt_phases_.clear();
    std::string phases_arr;
    if (clkt_json_extract_delimited(content, "phases", '[', ']', phases_arr)) {
        size_t pos = 0;
        while ((pos = phases_arr.find("\"phase_tokens\"", pos)) != std::string::npos) {
            // Walk backward tracking brace depth to find the enclosing phase '{' (not a sibling nested '{')
            size_t os = std::string::npos;
            {
                int bdepth = 0;
                for (size_t i = pos; i > 0; --i) {
                    char c = phases_arr[i - 1];
                    if (c == '}') ++bdepth;
                    else if (c == '{') {
                        if (bdepth == 0) { os = i - 1; break; }
                        --bdepth;
                    }
                }
            }
            if (os == std::string::npos) break;
            int depth = 0; bool in_str = false; size_t oe = std::string::npos;
            for (size_t i = os; i < phases_arr.size(); ++i) {
                char c = phases_arr[i];
                if (in_str) { if (c == '\\' && i + 1 < phases_arr.size()) { ++i; continue; } if (c == '"') in_str = false; continue; }
                if (c == '"') { in_str = true; continue; }
                if (c == '{') ++depth;
                else if (c == '}') { if (--depth == 0) { oe = i; break; } }
            }
            if (oe == std::string::npos) break;
            std::string pobj = phases_arr.substr(os, oe - os + 1);
            pos = std::max(pos + 14, oe + 1);
            ClktPhaseTargets pt;
            uint64_t sl = 0;
            if (clkt_json_get_u64(pobj, "seq_len", sl)) pt.seq_len = (uint32_t)sl;
            (void)clkt_json_get_u64(pobj, "phase_tokens", pt.phase_tokens);
            std::string bt_obj, sq_obj;
            if (clkt_json_extract_delimited(pobj, "budget_tokens", '{', '}', bt_obj)) {
                clkt_json_parse_u64_map(bt_obj, pt.group_targets);
            }
            if (clkt_json_extract_delimited(pobj, "alignment_subquotas", '{', '}', sq_obj)) {
                clkt_json_parse_u64_map(sq_obj, pt.subquota_targets);
            }
            if (pt.phase_tokens > 0) clkt_phases_.push_back(std::move(pt));
        }
    }

    size_t align_shards_loaded = 0, fact_shards_loaded = 0;
    if (!parse_clkt_shard_array(content, "indexed_shards", false, align_shards_loaded)) return false;
    if (!parse_clkt_shard_array(content, "fact_shards",    true,  fact_shards_loaded))  return false;

    // BUG-04: Reject paired manifest with zero indexed shards!
    if (clkt_paired_required_ && align_shards_loaded == 0) {
        std::cerr << "[Dataset][CLKT] Manifest requires paired indexed_shards (paired_required=true) "
                  << "but zero valid indexed shards were declared in: " << cfg_.manifest_path << "\n";
        return false;
    }

    // Apply phase targets before validating capacity (BUG-16 / BUG-22)
    apply_phase_clkt_targets(stage_idx_);

    // BUG-16 / BUG-22: Strict pre-launch capacity & task-coverage validation in production ("full") mode!
    if (clkt_paired_required_ && align_shards_loaded > 0) {
        uint64_t total_avail_tokens = 0;
        std::unordered_map<std::string, uint64_t> avail_by_task;
        for (const auto& cf : files_) {
            if (!cf.is_indexed_pair) continue;
            for (const auto& e : cf.index_entries) {
                uint64_t t = (e.token_count > 0) ? (uint64_t)e.token_count : std::max<uint64_t>(1ULL, (uint64_t)((double)e.byte_length / 3.5));
                total_avail_tokens += t;
                avail_by_task[e.task] += t;
            }
        }
        uint64_t req_align = 0;
        {
            std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
            auto it = clkt_bucket_progress_.find("alignment");
            if (it != clkt_bucket_progress_.end()) req_align = it->second.target_tokens;
        }
        uint64_t max_cap = (cfg_.clkt_max_group_repeats > 0)
            ? (total_avail_tokens * (uint64_t)cfg_.clkt_max_group_repeats)
            : UINT64_MAX;
        if (!clkt_is_pilot_mode_) {
            if (req_align > 0 && max_cap < req_align) {
                std::cerr << "[Dataset][CLKT] PRODUCTION CAPACITY DEFICIT (BUG-16): required alignment tokens="
                          << req_align << " > max_capacity=" << max_cap
                          << " (unique_tokens=" << total_avail_tokens
                          << " x max_group_repeats=" << cfg_.clkt_max_group_repeats
                          << "). Refusing to inherit pilot epoch repetition into production.\n";
                return false;
            }
            // BUG-22: In production mode, reject empty tasks declared in alignment_subquotas!
            for (const auto& kv : clkt_subquota_targets_) {
                if (kv.second == 0) continue;
                uint64_t task_avail = avail_by_task[kv.first];
                if (task_avail == 0) {
                    std::cerr << "[Dataset][CLKT] PRODUCTION TASK DEFICIT (BUG-22): task='" << kv.first
                              << "' requires " << kv.second << " tokens but 0 indexed records exist.\n";
                    return false;
                }
                uint64_t task_cap = (cfg_.clkt_max_group_repeats > 0)
                    ? (task_avail * (uint64_t)cfg_.clkt_max_group_repeats)
                    : UINT64_MAX;
                if (task_cap < kv.second) {
                    std::cerr << "[Dataset][CLKT] PRODUCTION TASK CAPACITY DEFICIT (BUG-22): task='" << kv.first
                              << "' requires " << kv.second << " tokens > max_cap=" << task_cap << ".\n";
                    return false;
                }
            }
        } else {
            std::cout << "[Dataset][CLKT-PILOT] pilot_mode=true unique_align_tokens=" << total_avail_tokens
                      << " max_group_repeats=" << cfg_.clkt_max_group_repeats
                      << " fact_shards=" << fact_shards_loaded
                      << " fact_budget_pct=" << (clkt_fact_weight_override_ * 100.0f) << "%\n";
        }
    }
    return true;
}

uint64_t PretrainDataset::clkt_committed_fact_exposures(const std::string& fact_id) const {
    std::lock_guard<std::mutex> lock(clkt_quota_mtx_);
    auto it = clkt_fact_exposures_.find(fact_id);
    return (it != clkt_fact_exposures_.end()) ? it->second : 0ULL;
}

uint64_t PretrainDataset::clkt_committed_total_fact_exposures() const {
    std::lock_guard<std::mutex> lock(clkt_quota_mtx_);
    uint64_t sum = 0;
    for (const auto& kv : clkt_fact_exposures_) sum += kv.second;
    return sum;
}

uint64_t PretrainDataset::clkt_committed_bucket_tokens(const std::string& group) const {
    std::lock_guard<std::mutex> lock(clkt_quota_mtx_);
    auto it = clkt_bucket_progress_.find(group);
    return (it != clkt_bucket_progress_.end()) ? it->second.committed_tokens : 0ULL;
}

void PretrainDataset::reconcile_committed_batch(const ClktBatchMeta& meta, uint64_t non_pad_tokens) {
    clkt_committed_total_tokens_.fetch_add(non_pad_tokens, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(clkt_quota_mtx_);
    // BUG-22: Reconcile per-sample non-PAD tokens into their exact budget_group ONLY on committed optimizer steps!
    for (size_t i = 0; i < meta.sample_budget_groups.size(); ++i) {
        const std::string& bg = meta.sample_budget_groups[i];
        uint64_t np = (i < meta.sample_non_pad_tokens.size()) ? (uint64_t)meta.sample_non_pad_tokens[i] : 0ULL;
        if (!bg.empty() && np > 0) {
            clkt_bucket_progress_[bg].committed_tokens += np;
        }
    }
    for (const auto& spans : meta.sample_spans) {
        for (const auto& sp : spans) {
            uint64_t span_toks = (sp.end > sp.begin) ? (uint64_t)(sp.end - sp.begin) : 0ULL;
            if (!sp.fact_id.empty()) {
                // BUG-19: Track committed per-fact exposures separately from alignment spans!
                clkt_fact_exposures_[sp.fact_id]++;
                continue;
            }
            clkt_committed_align_tokens_.fetch_add(span_toks, std::memory_order_relaxed);
            std::string ckey = sp.task + "|" + sp.src_lang + "|" + sp.tgt_lang;
            auto it = clkt_cell_quotas_.find(ckey);
            if (it != clkt_cell_quotas_.end()) {
                it->second.committed_tokens += span_toks;
            }
        }
    }
}

void PretrainDataset::report_clkt_quotas(std::ostream& os) const {
    std::lock_guard<std::mutex> lock(clkt_quota_mtx_);
    uint64_t tot = clkt_committed_total_tokens_.load(std::memory_order_relaxed);
    uint64_t aln = clkt_committed_align_tokens_.load(std::memory_order_relaxed);
    os << "[CLKT-QUOTA] phase=" << stage_idx_
       << " seq=" << seq_len_atomic_.load(std::memory_order_relaxed)
       << " mode=" << (clkt_is_pilot_mode_ ? "pilot" : "full")
       << " pilot_epoch=" << clkt_pilot_epoch_.load(std::memory_order_relaxed)
       << " total_committed_nonpad=" << tot
       << " alignment_committed=" << aln
       << " share=" << (tot > 0 ? (100.0 * (double)aln / (double)tot) : 0.0) << "%"
       << " target_align_weight=" << (clkt_alignment_weight_override_ * 100.0f) << "%"
       << " populated_cells=" << clkt_cell_quotas_.size() << "\n";
    // BUG-22: Bucket deviation report
    for (const auto& kv : clkt_bucket_progress_) {
        double dev_pct = (kv.second.target_tokens > 0)
            ? (100.0 * ((double)kv.second.committed_tokens - (double)kv.second.target_tokens) / (double)kv.second.target_tokens)
            : 0.0;
        os << "  bucket=" << kv.first
           << " target=" << kv.second.target_tokens
           << " delivered=" << kv.second.delivered_tokens
           << " committed=" << kv.second.committed_tokens
           << " dev_pct=" << dev_pct << "%\n";
    }
    // BUG-22: Per-task & per-direction cell report
    std::unordered_map<std::string, uint64_t> task_committed;
    for (const auto& kv : clkt_cell_quotas_) {
        task_committed[kv.second.task] += kv.second.committed_tokens;
        os << "  cell=" << kv.first
           << " target=" << kv.second.target_tokens
           << " delivered=" << kv.second.delivered_tokens
           << " committed=" << kv.second.committed_tokens
           << " records=" << kv.second.records_served << "\n";
    }
    for (const auto& kv : clkt_subquota_targets_) {
        uint64_t c = task_committed[kv.first];
        double dev_pct = (kv.second > 0) ? (100.0 * ((double)c - (double)kv.second) / (double)kv.second) : 0.0;
        os << "  task=" << kv.first << " target=" << kv.second << " committed=" << c << " dev_pct=" << dev_pct << "%\n";
    }
    // BUG-19: Committed per-fact exposure parity summary
    if (!clkt_fact_exposures_.empty()) {
        uint64_t fmin = UINT64_MAX, fmax = 0, fsum = 0;
        for (const auto& kv : clkt_fact_exposures_) {
            fmin = std::min(fmin, kv.second);
            fmax = std::max(fmax, kv.second);
            fsum += kv.second;
        }
        os << "  facts_committed_total=" << fsum
           << " unique_facts=" << clkt_fact_exposures_.size()
           << " min=" << fmin << " max=" << fmax
           << " mean=" << ((double)fsum / (double)clkt_fact_exposures_.size()) << "\n";
    }
}

void PretrainDataset::transition_phase(uint32_t new_stage, uint32_t new_seq) {
    // P4.05 / BUG-22: Synchronize phase transition even when seq_len does NOT change (same seq, new quotas).
    pause_prefetch_.store(true, std::memory_order_release);
    ring_cv_not_full_.notify_all();
    for (int spin = 0; spin < 200 && !prefetch_is_paused_.load(std::memory_order_acquire) && prefetch_thread_.joinable(); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    if (new_stage < cfg_.curriculum.size()) stage_idx_ = new_stage;
    if (new_seq > 0) {
        cfg_.seq_len = new_seq;
        seq_len_atomic_.store(new_seq, std::memory_order_release);
    }
    generation_.fetch_add(1, std::memory_order_acq_rel);
    apply_phase_clkt_targets(stage_idx_);
    update_lang_weights();
    rebuild_distribution();
    active_shards_.clear();
    initial_fill_done_ = false;
    admitted_count_    = 0;
    leftover_shard_.reset();
    leftover_pos_ = 0;
    flush_ready_shards();
    pause_prefetch_.store(false, std::memory_order_release);
    ring_cv_not_full_.notify_all();
}

bool PretrainDataset::save_sampler_state(const std::string& path, int step, int world_size, uint64_t ckpt_gen) {
    // P4.08 / BUG-10: Freeze producer while snapshotting RNG + stage + generation + quotas + cursors atomically.
    pause_prefetch_.store(true, std::memory_order_release);
    ring_cv_not_full_.notify_all();
    for (int spin = 0; spin < 200 && !prefetch_is_paused_.load(std::memory_order_acquire) && prefetch_thread_.joinable(); ++spin) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::string tmp = path + ".tmp";
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    bool ok = false;
    if (out) {
        std::lock_guard<std::mutex> lock(dist_mtx_);
        std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
        out << "CLKT_SAMPLER_V2\n";
        out << "step=" << step << "\n";
        out << "ckpt_gen=" << ckpt_gen << "\n";
        out << "world_size=" << world_size << "\n";
        out << "manifest_sha256=" << clkt_manifest_sha256_ << "\n";
        out << "stage_idx=" << stage_idx_ << "\n";
        out << "seq_len=" << seq_len_atomic_.load() << "\n";
        out << "generation=" << generation_.load() << "\n";
        out << "indexed_cursor=" << indexed_cursor_ << "\n";
        out << "fact_cursor=" << fact_cursor_ << "\n";
        out << "fact_credit=" << std::setprecision(17) << fact_credit_ << "\n";
        out << "pilot_epoch=" << clkt_pilot_epoch_.load() << "\n";
        out << "tokens_consumed=" << tokens_consumed_.load() << "\n";
        out << "clkt_consumed=" << clkt_consumed_.load() << "\n";
        out << "clkt_skipped=" << clkt_skipped_.load() << "\n";
        out << "clkt_too_long=" << clkt_too_long_.load() << "\n";
        out << "clkt_committed_align=" << clkt_committed_align_tokens_.load() << "\n";
        out << "clkt_committed_total=" << clkt_committed_total_tokens_.load() << "\n";
        out << "initial_fill_done=" << (initial_fill_done_ ? 1 : 0) << "\n";
        out << "admitted_count=" << admitted_count_ << "\n";
        std::ostringstream s1, s2, s3;
        s1 << rng_;
        s2 << mix_rng_;
        s3 << fact_rng_;
        out << "rng=" << s1.str() << "\n";
        out << "mix_rng=" << s2.str() << "\n";
        out << "fact_rng=" << s3.str() << "\n";
        for (const auto& kv : clkt_group_exposures_) {
            out << "grp=" << kv.first << "\t" << kv.second << "\n";
        }
        for (const auto& kv : clkt_cell_quotas_) {
            out << "cell=" << kv.first << "\t" << kv.second.target_tokens
                << "\t" << kv.second.delivered_tokens << "\t" << kv.second.committed_tokens
                << "\t" << kv.second.records_served << "\n";
        }
        for (const auto& kv : clkt_bucket_progress_) {
            out << "bkt=" << kv.first << "\t" << kv.second.target_tokens
                << "\t" << kv.second.delivered_tokens << "\t" << kv.second.committed_tokens << "\n";
        }
        for (const auto& kv : clkt_fact_exposures_) {
            out << "fexp=" << kv.first << "\t" << kv.second << "\n";
        }
        for (const auto& kv : clkt_fact_delivered_) {
            out << "fdel=" << kv.first << "\t" << kv.second << "\n";
        }
        out.flush();
        ok = out.good();
    }
    out.close();
    if (ok) {
        std::error_code ec;
        fs::rename(tmp, path, ec);
        ok = !ec;
    }
    pause_prefetch_.store(false, std::memory_order_release);
    ring_cv_not_full_.notify_all();
    return ok;
}

bool PretrainDataset::load_sampler_state(const std::string& path, int expected_world_size, int expected_step) {
    // P4.08 / BUG-10: Restore before prefetch, matching step, world_size, AND manifest content SHA-256!
    std::ifstream in(path);
    if (!in) return false;
    std::string hdr;
    if (!std::getline(in, hdr) || (hdr != "CLKT_SAMPLER_V2" && hdr != "CLKT_SAMPLER_V1")) return false;
    if (!clkt_manifest_sha256_.empty() && hdr != "CLKT_SAMPLER_V2") {
        std::cerr << "[Dataset][CLKT] Rejecting legacy sampler state without manifest_sha256\n";
        return false;
    }
    std::string ln;
    bool seen_hash = false;
    std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
    clkt_group_exposures_.clear();
    while (std::getline(in, ln)) {
        size_t eq = ln.find('=');
        if (eq == std::string::npos) continue;
        std::string k = ln.substr(0, eq);
        std::string v = ln.substr(eq + 1);
        if (k == "world_size" && expected_world_size > 0 && std::stoi(v) != expected_world_size) {
            std::cerr << "[Dataset][CLKT] Sampler resume world_size mismatch: saved=" << v
                      << " current=" << expected_world_size << "\n";
            return false;
        }
        if (k == "step" && expected_step >= 0 && std::stoi(v) != expected_step) {
            std::cerr << "[Dataset][CLKT] Sampler resume step mismatch: saved=" << v
                      << " model_step=" << expected_step << "\n";
            return false;
        }
        if (k == "manifest_sha256") {
            seen_hash = true;
            if (!clkt_manifest_sha256_.empty() && v != clkt_manifest_sha256_) {
                std::cerr << "[Dataset][CLKT] Sampler resume manifest_sha256 mismatch: saved=" << v
                          << " current=" << clkt_manifest_sha256_ << "\n";
                return false;
            }
        }
        else if (k == "stage_idx") stage_idx_ = (uint32_t)std::stoul(v);
        else if (k == "seq_len") { cfg_.seq_len = (uint32_t)std::stoul(v); seq_len_atomic_.store(cfg_.seq_len); }
        else if (k == "generation") generation_.store(std::stoull(v));
        else if (k == "indexed_cursor") indexed_cursor_ = std::stoull(v);
        else if (k == "fact_cursor") fact_cursor_ = std::stoull(v);
        else if (k == "fact_credit") fact_credit_ = std::stod(v);
        else if (k == "pilot_epoch") clkt_pilot_epoch_.store(std::stoull(v));
        else if (k == "tokens_consumed") tokens_consumed_.store(std::stoull(v));
        else if (k == "clkt_consumed") clkt_consumed_.store(std::stoull(v));
        else if (k == "clkt_skipped") clkt_skipped_.store(std::stoull(v));
        else if (k == "clkt_too_long") clkt_too_long_.store(std::stoull(v));
        else if (k == "clkt_committed_align") clkt_committed_align_tokens_.store(std::stoull(v));
        else if (k == "clkt_committed_total") clkt_committed_total_tokens_.store(std::stoull(v));
        else if (k == "initial_fill_done") initial_fill_done_ = (std::stoi(v) != 0);
        else if (k == "admitted_count") admitted_count_ = (uint32_t)std::stoul(v);
        else if (k == "rng") { std::istringstream ss(v); ss >> rng_; }
        else if (k == "mix_rng") { std::istringstream ss(v); ss >> mix_rng_; }
        else if (k == "fact_rng") { std::istringstream ss(v); ss >> fact_rng_; }
        else if (k == "grp") {
            size_t t = v.find('\t');
            if (t != std::string::npos) clkt_group_exposures_[v.substr(0, t)] = (uint32_t)std::stoul(v.substr(t + 1));
        }
        else if (k == "cell") {
            std::istringstream cs(v);
            std::string ckey;
            uint64_t tgt=0, del=0, com=0, nrec=0;
            if (std::getline(cs, ckey, '\t') && (cs >> tgt >> del >> com >> nrec)) {
                auto& cq = clkt_cell_quotas_[ckey];
                cq.target_tokens = tgt; cq.delivered_tokens = del;
                cq.committed_tokens = com; cq.records_served = nrec;
            }
        }
        else if (k == "bkt") {
            std::istringstream bs(v);
            std::string bkey;
            uint64_t tgt=0, del=0, com=0;
            if (std::getline(bs, bkey, '\t') && (bs >> tgt >> del >> com)) {
                auto& bp = clkt_bucket_progress_[bkey];
                bp.target_tokens = tgt; bp.delivered_tokens = del; bp.committed_tokens = com;
            }
        }
        else if (k == "fexp") {
            size_t t = v.find('\t');
            if (t != std::string::npos) clkt_fact_exposures_[v.substr(0, t)] = std::stoull(v.substr(t + 1));
        }
        else if (k == "fdel") {
            size_t t = v.find('\t');
            if (t != std::string::npos) clkt_fact_delivered_[v.substr(0, t)] = (uint32_t)std::stoul(v.substr(t + 1));
        }
    }
    if (!clkt_manifest_sha256_.empty() && !seen_hash) return false;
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

bool PretrainDataset::next_batch(uint32_t* tokens_out, uint32_t n_samples, ClktBatchMeta* meta_out) {
    if (meta_out) {
        meta_out->sample_spans.clear();
        meta_out->sample_spans.reserve(n_samples);
        meta_out->sample_budget_groups.clear();
        meta_out->sample_budget_groups.reserve(n_samples);
        meta_out->sample_non_pad_tokens.clear();
        meta_out->sample_non_pad_tokens.reserve(n_samples);
        meta_out->pairs_complete = 0;
        meta_out->pairs_skipped  = 0;
        meta_out->pairs_too_long = 0;
        meta_out->facts_emitted  = 0;
    }
    const uint32_t cur_seq_len = seq_len_atomic_.load(std::memory_order_acquire);
    const uint64_t cur_gen     = generation_.load(std::memory_order_acquire);
    uint32_t filled = 0;

    auto refill_active = [&]() {
        // Try to top up active_shards_ to kMixShards from the ready queue.
        while (active_shards_.size() < kMixShards) {
            std::shared_ptr<Shard> shard;
            {
                std::unique_lock<std::mutex> lock(ring_mtx_);
                if (ready_shards_.empty()) {
                    if (!active_shards_.empty()) break;
                    ring_cv_not_empty_.wait(lock, [this]{
                        return !ready_shards_.empty() || stop_flag_.load();
                    });
                    if (ready_shards_.empty()) return;
                }
                shard = ready_shards_.front();
                ready_shards_.pop_front();
                ring_cv_not_full_.notify_one();
            }
            if (shard && shard->n_samples > 0 && shard->seq_len == cur_seq_len && shard->generation == cur_gen) {
                uint32_t start_pos = 0;
                // BUG-19: Never skip leading samples on locked fact shards, pilot-mode shards, or tiny shards!
                if (!clkt_is_pilot_mode_ && shard->budget_group != "facts" && shard->n_samples > 4) {
                    if (!initial_fill_done_) {
                        start_pos = (uint32_t)(((uint64_t)shard->n_samples *
                                                admitted_count_) / kMixShards);
                    } else {
                        uint32_t span = shard->n_samples / 4;
                        if (span > 0) start_pos = (uint32_t)(mix_rng_() % span);
                    }
                }
                if (start_pos >= shard->n_samples) start_pos = shard->n_samples - 1;
                // P3.05: Distinguish skipped leading pairs from actually consumed pairs
                if (start_pos > 0 && !shard->sample_spans.empty()) {
                    uint64_t skipped = 0;
                    for (uint32_t si = 0; si < start_pos && si < shard->sample_spans.size(); ++si) {
                        skipped += shard->sample_spans[si].size();
                    }
                    clkt_skipped_.fetch_add(skipped, std::memory_order_relaxed);
                    if (meta_out) meta_out->pairs_skipped += skipped;
                }
                active_shards_.push_back({shard, start_pos});
                if (++admitted_count_ >= kMixShards) initial_fill_done_ = true;
            }
            // else: stale shard (old seq_len or old generation) — discard silently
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
        // P3.05 / BUG-19 / BUG-22: Copy sample span metadata & exact non-PAD token count BEFORE advancing as.pos
        if (meta_out) {
            uint32_t np = 0;
            for (uint32_t t = 0; t < cur_seq_len; ++t) {
                if (dst[t] != cfg_.pad_id) ++np;
            }
            meta_out->sample_budget_groups.push_back(as.shard->budget_group);
            meta_out->sample_non_pad_tokens.push_back(np);
            if (as.pos < as.shard->sample_spans.size()) {
                const auto& sp = as.shard->sample_spans[as.pos];
                meta_out->sample_spans.push_back(sp);
                for (const auto& s_item : sp) {
                    if (!s_item.fact_id.empty()) {
                        meta_out->facts_emitted++;
                    } else {
                        meta_out->pairs_complete++;
                        clkt_consumed_.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            } else {
                meta_out->sample_spans.emplace_back();
            }
        }
        ++as.pos;
        ++filled;
        last_batch_lang_ = as.shard->lang;
        delivered_[(size_t)last_batch_lang_] += cur_seq_len;
        tokens_consumed_.fetch_add(cur_seq_len, std::memory_order_relaxed);

        if (as.pos >= as.shard->n_samples) {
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
        const bool is_6lang_prose = (has_indonesian && has_korean && has_chinese && has_arabic);
        if (is_6lang_prose) {
            float mw = lang_sample_weight(Language::Mixed, stage_idx_, has_indonesian, false,
                                          has_korean, has_chinese, has_arabic);
            if (mw > 0.0f) {
                std::cout << "[Dataset] 6-Language prose TW_W_MIXED=" << mw << " active\n";
            }
        }
        for (const char* v : {"TW_W_EN", "TW_W_JA", "TW_W_ID", "TW_W_KO", "TW_W_ZH", "TW_W_AR",
                              "TW_W_CODE", "TW_W_MATH", "TW_W_MIXED"}) {
            if (is_6lang_prose && std::strcmp(v, "TW_W_MIXED") == 0) continue;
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
        // BUG-15 / BUG-19: Keep indexed pair & locked fact shards out of prose byte-normalization
        // so tiny fact files (200B) are NEVER diluted by large general_filler files (10MB)!
        if (f.is_fact_shard || f.is_indexed_pair) continue;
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
        if (f.is_fact_shard || f.is_indexed_pair) {
            weights.push_back(f.byte_size > 0 ? std::max(0.0f, f.weight) : 0.0f);
            continue;
        }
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
    bool has_indexed = false, has_fact_shards = false;
    size_t n_idx_files = 0, n_fact_files = 0, n_unpaired_mixed = 0;
    for (const auto& f : files_) {
        if (f.is_fact_shard)   { has_fact_shards = true; n_fact_files++; continue; }
        if (f.is_indexed_pair) { has_indexed = true; n_idx_files++; continue; }
        if (f.lang == Language::Indonesian) has_indonesian = true;
        if (f.lang == Language::Korean)     has_korean = true;
        if (f.lang == Language::Chinese)    has_chinese = true;
        if (f.lang == Language::Arabic)     has_arabic = true;
        if (f.lang == Language::Code)       has_code = true;
        if (f.lang == Language::Math)       has_math = true;
        if (f.lang == Language::Mixed)      n_unpaired_mixed++;
    }
    // BUG-08 / BUG-15 / BUG-19: Decouple 3 streams cleanly even on 6-language prose corpora (no code/math):
    //   1) Locked `fact_shards` at exact `eff_fact_w` (invariant across Arms A, B, C, D!)
    //   2) Alignment stream (`is_indexed_pair` for B/C/D, or unpaired `Mixed` for Arm A) at exact `eff_align_w`
    //   3) Remaining general/knowledge/code filler scaled to (1.0 - eff_fact_w - eff_align_w)
    const bool has_code_math = has_code && has_math;
    const float clkt_w = clkt_alignment_weight_override_;
    const float eff_fact_w = (has_fact_shards && clkt_fact_weight_override_ > 0.0f && clkt_fact_weight_override_ < 0.5f)
        ? clkt_fact_weight_override_ : 0.0f;
    const bool use_unpaired_mixed = (!has_indexed && n_unpaired_mixed > 0 && clkt_w > 0.0f && clkt_w < 1.0f);
    const float eff_align_w = ((has_indexed || use_unpaired_mixed) && clkt_w > 0.0f && clkt_w + eff_fact_w < 1.0f)
        ? clkt_w : 0.0f;

    float filler_sum = 0.0f;
    for (auto& f : files_) {
        f.budget_group = classify_file_budget_group(f, has_indexed, clkt_w);
        if (f.is_fact_shard || f.is_indexed_pair) continue;
        if (f.lang == Language::Mixed) {
            if (has_indexed) {
                // In CLKT paired mode, ordinary non-indexed mixed/ files must NOT be counted as alignment!
                f.weight = 0.0f;
                continue;
            }
            if (use_unpaired_mixed) continue; // gets exact eff_align_w below
        }
        f.weight = lang_sample_weight(f.lang, (int)stage_idx_, has_indonesian,
                                      has_code_math, has_korean,
                                      has_chinese, has_arabic);
        filler_sum += f.weight;
    }

    const float rem_w = std::max(0.0f, 1.0f - eff_fact_w - eff_align_w);
    const float scale_filler = (filler_sum > 0.0f && (eff_fact_w > 0.0f || eff_align_w > 0.0f))
        ? (rem_w / filler_sum) : 1.0f;
    const float per_fact_w = (n_fact_files > 0) ? (eff_fact_w / (float)n_fact_files) : 0.0f;
    const float per_idx_w  = (n_idx_files > 0)  ? (eff_align_w / (float)n_idx_files) : 0.0f;
    const float per_unp_w  = (n_unpaired_mixed > 0) ? (eff_align_w / (float)n_unpaired_mixed) : 0.0f;

    for (auto& f : files_) {
        if (f.is_fact_shard) {
            f.weight = per_fact_w;
        } else if (f.is_indexed_pair) {
            f.weight = per_idx_w;
        } else if (use_unpaired_mixed && f.lang == Language::Mixed) {
            f.weight = per_unp_w;
        } else {
            f.weight *= scale_filler;
        }
    }
}

void PretrainDataset::prefetch_loop() {
    static constexpr uint64_t kMaxConsecutiveEmptyShards = 50;
    uint64_t empty_count = 0;
    while (!stop_flag_.load()) {
        if (pause_prefetch_.load(std::memory_order_acquire)) {
            prefetch_is_paused_.store(true, std::memory_order_release);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            continue;
        }
        prefetch_is_paused_.store(false, std::memory_order_release);

        auto shard = load_shard();
        if (!shard || shard->n_samples == 0) {
            if (++empty_count >= kMaxConsecutiveEmptyShards) {
                // BUG-14: Stop cleanly with finite fatal error instead of spinning forever on unplayable input!
                std::cerr << "[Dataset] FATAL: " << empty_count
                          << " consecutive empty shards (unplayable corpus or exhausted non-pilot capacity) — stopping prefetch\n"
                          << std::flush;
                fatal_error_.store(true, std::memory_order_release);
                stop_flag_.store(true, std::memory_order_release);
                ring_cv_not_empty_.notify_all();
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            continue;
        }
        empty_count = 0;

        std::unique_lock<std::mutex> lock(ring_mtx_);
        ring_cv_not_full_.wait(lock, [this]{
            return ready_shards_.size() < cfg_.prefetch_shards || stop_flag_.load() || pause_prefetch_.load();
        });
        if (stop_flag_.load()) break;
        if (pause_prefetch_.load()) continue;
        if (shard->generation != generation_.load(std::memory_order_acquire)) continue;
        ready_shards_.push_back(shard);
        ring_cv_not_empty_.notify_one();
    }
}

size_t PretrainDataset::select_clkt_file_by_deficit() {
    // Snapshot file weights without holding dist_mtx_ across clkt_quota_mtx_ (deadlock-free lock order!)
    std::vector<float> fw;
    size_t fallback_idx = 0;
    {
        std::lock_guard<std::mutex> lock(dist_mtx_);
        fw = file_weights_;
        fallback_idx = file_dist_(rng_);
    }
    if (cfg_.manifest_path.empty() || fw.size() != files_.size()) return fallback_idx;

    // 1) BUG-19 / CLKT-v2: Locked deterministic fact-shard cadence independent of rng_ and alignment_pct!
    // Track deliveries per `record_id` (so all multi-paraphrase variants of each fact receive equal exposure)
    // and pick the least-delivered language fact shard (compensating for cross-script BPE fertility!).
    std::vector<size_t> fact_indices;
    for (size_t i = 0; i < files_.size(); ++i) {
        if (files_[i].is_fact_shard && !files_[i].index_entries.empty()) fact_indices.push_back(i);
    }
    if (!fact_indices.empty() && clkt_fact_weight_override_ > 0.0f) {
        std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
        std::vector<size_t> eligible_facts;
        std::vector<double> shard_avg_del;
        for (size_t fi : fact_indices) {
            bool any_elig = false;
            double sum_del = 0.0;
            for (const auto& e : files_[fi].index_entries) {
                const std::string& rk = !e.record_id.empty() ? e.record_id : e.fact_id;
                uint32_t d = clkt_fact_delivered_[rk];
                sum_del += (double)d;
                if (clkt_fact_max_repeats_ == 0 || d < clkt_fact_max_repeats_) {
                    any_elig = true;
                }
            }
            if (any_elig) {
                eligible_facts.push_back(fi);
                shard_avg_del.push_back(sum_del / (double)std::max<size_t>(1, files_[fi].index_entries.size()));
            }
        }
        if (!eligible_facts.empty()) {
            fact_credit_ += (double)clkt_fact_weight_override_;
            if (fact_credit_ >= 1.0) {
                fact_credit_ -= 1.0;
                double min_avg = shard_avg_del[0];
                for (double v : shard_avg_del) if (v < min_avg) min_avg = v;
                std::vector<size_t> best_cands;
                for (size_t k = 0; k < eligible_facts.size(); ++k) {
                    if (shard_avg_del[k] <= min_avg + 1e-6) best_cands.push_back(eligible_facts[k]);
                }
                size_t pick = (size_t)(fact_rng_() % best_cands.size());
                return best_cands[pick];
            }
        }
    }

    // 2) BUG-22: Global cross-shard deficit selection across budget groups BEFORE opening any file!
    std::unordered_map<std::string, std::vector<size_t>> group_files;
    for (size_t i = 0; i < files_.size(); ++i) {
        if (files_[i].is_fact_shard) continue;
        if (fw[i] <= 0.0f) continue;
        const std::string& bg = files_[i].budget_group.empty() ? std::string("general") : files_[i].budget_group;
        group_files[bg].push_back(i);
    }
    if (group_files.empty()) return fallback_idx;

    std::string best_group;
    double best_deficit = -1e30;
    size_t best_align_file = files_.size();
    {
        std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
        for (const auto& kv : group_files) {
            const std::string& bg = kv.first;
            auto bit = clkt_bucket_progress_.find(bg);
            if (bit == clkt_bucket_progress_.end() || bit->second.target_tokens == 0) continue;
            // Reconcile against committed tokens with mild pending-delivery damping (0.25x in-flight)
            double eff_done = (double)bit->second.committed_tokens;
            if (bit->second.delivered_tokens > bit->second.committed_tokens) {
                eff_done += 0.25 * (double)(bit->second.delivered_tokens - bit->second.committed_tokens);
            }
            double deficit = ((double)bit->second.target_tokens - eff_done)
                           / (double)std::max<uint64_t>(1ULL, bit->second.target_tokens);
            if (deficit > best_deficit) {
                best_deficit = deficit;
                best_group = bg;
            }
        }
        // If winning group is "alignment", pick the indexed shard containing the globally most-underfilled cell!
        if (best_group == "alignment") {
            double best_cell_def = -1e30;
            for (size_t fi : group_files["alignment"]) {
                if (!files_[fi].is_indexed_pair) continue;
                for (const auto& e : files_[fi].index_entries) {
                    std::string ckey = e.task + "|" + e.src_lang + "|" + e.tgt_lang;
                    auto cit = clkt_cell_quotas_.find(ckey);
                    if (cit == clkt_cell_quotas_.end() || cit->second.target_tokens == 0) continue;
                    double cdone = (double)cit->second.committed_tokens;
                    if (cit->second.delivered_tokens > cit->second.committed_tokens) {
                        cdone += 0.25 * (double)(cit->second.delivered_tokens - cit->second.committed_tokens);
                    }
                    double cdef = ((double)cit->second.target_tokens - cdone)
                                / (double)std::max<uint64_t>(1ULL, cit->second.target_tokens);
                    if (cdef > best_cell_def) {
                        best_cell_def = cdef;
                        best_align_file = fi;
                    }
                }
            }
        }
    }
    if (best_align_file < files_.size()) return best_align_file;
    if (!best_group.empty() && group_files.count(best_group)) {
        const auto& cands = group_files[best_group];
        double wsum = 0.0;
        for (size_t idx : cands) wsum += (double)fw[idx];
        if (wsum > 0.0) {
            std::uniform_real_distribution<double> u(0.0, wsum);
            double r = u(rng_), acc = 0.0;
            for (size_t idx : cands) {
                acc += (double)fw[idx];
                if (r <= acc) return idx;
            }
            return cands.back();
        }
        return cands[rng_() % cands.size()];
    }
    return fallback_idx;
}

std::shared_ptr<Shard> PretrainDataset::load_shard() {
    if (files_.empty()) return nullptr;

    // Read seq_len & generation atomically to avoid races with transition_phase()
    uint32_t seq_len = seq_len_atomic_.load(std::memory_order_acquire);
    uint64_t gen     = generation_.load(std::memory_order_acquire);

    // BUG-19 / BUG-22: Use locked fact cadence + global cross-shard deficit selection when CLKT active
    size_t file_idx = !cfg_.manifest_path.empty() ? select_clkt_file_by_deficit() : 0;
    if (cfg_.manifest_path.empty()) {
        std::lock_guard<std::mutex> lock(dist_mtx_);
        file_idx = file_dist_(rng_);
    }
    const CorpusFile& cf = files_[file_idx];

    auto shard = std::make_shared<Shard>();
    shard->seq_len      = seq_len;
    shard->generation   = gen;
    shard->lang         = cf.lang;
    shard->budget_group = cf.budget_group.empty() ? std::string("general") : cf.budget_group;

    // BUG-19 / BUG-22: Use 1-sequence shards in explicit pilot mode so 5% vs 10% alignment and
    // 5% locked fact cadence track cleanly even on 1M-token (244-seq) pilots without 20x shard overshoot!
    const uint32_t target_samples_common = clkt_is_pilot_mode_
        ? 1U
        : (uint32_t)std::max<uint64_t>(
              1ULL,
              std::max<uint64_t>((uint64_t)cfg_.shard_tokens,
                                 (uint64_t)kMixShards * (uint64_t)seq_len * 2ULL) / (uint64_t)seq_len);

    // BUG-19: Dedicated locked source-fact shard branch (decoupled from alignment & general filler!)
    if (cf.is_fact_shard && !cf.index_entries.empty()) {
        std::ifstream bf(cf.path, std::ios::binary);
        if (!bf) {
            std::cerr << "[Dataset][CLKT] Cannot open fact shard: " << cf.path << "\n";
            return shard;
        }
        uint32_t target_samples = target_samples_common;
        shard->tokens.reserve((size_t)target_samples * seq_len);
        shard->sample_spans.reserve(target_samples);

        TokenPacker packer(seq_len, cfg_.bos_id);
        std::vector<uint32_t> ids;
        std::vector<uint32_t> seq(seq_len);
        std::vector<PairSpan> spans;
        // BUG-19 / BUG-21: Emit AT MOST ONE bounded pass over this language's fact shard per shard load
        // so small fact fixtures are NEVER over-memorized thousands of times inside a single shard!
        const size_t n_entries = cf.index_entries.size();
        const size_t max_pass = n_entries;
        for (size_t step_i = 0; step_i < max_pass && shard->n_samples < target_samples; ++step_i) {
            size_t chosen_idx = n_entries;
            {
                std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
                uint32_t min_del = UINT32_MAX;
                for (size_t probe = 0; probe < n_entries; ++probe) {
                    size_t cand_i = (size_t)((fact_cursor_ + probe) % n_entries);
                    const auto& cand = cf.index_entries[cand_i];
                    const std::string& rk = !cand.record_id.empty() ? cand.record_id : cand.fact_id;
                    uint32_t d = clkt_fact_delivered_[rk];
                    if (clkt_fact_max_repeats_ > 0 && d >= clkt_fact_max_repeats_) continue;
                    if (d < min_del) { min_del = d; chosen_idx = cand_i; if (d == 0) break; }
                }
                if (chosen_idx == n_entries) break;
                fact_cursor_ = (chosen_idx + 1) % n_entries;
            }
            const IndexedRecordEntry& e = cf.index_entries[chosen_idx];
            if (e.byte_length == 0 || e.byte_offset + e.byte_length > cf.byte_size) continue;
            std::string doc(e.byte_length, '\0');
            bf.seekg(static_cast<std::streamoff>(e.byte_offset));
            bf.read(&doc[0], static_cast<std::streamsize>(e.byte_length));
            if ((uint64_t)bf.gcount() != e.byte_length) continue;
            if (e.checksum.size() == 64 && clkt_sha256_str(doc) != e.checksum) {
                clkt_checksum_failures_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            tokenize_line(doc, ids);
            if (ids.empty() || ids.size() > seq_len) continue;

            PairSpan span_tpl;
            span_tpl.record_id    = e.record_id;
            span_tpl.group_id     = e.group_id;
            span_tpl.fact_id      = !e.fact_id.empty() ? e.fact_id : e.record_id;
            span_tpl.domain       = e.domain;
            span_tpl.task         = "source_only";
            span_tpl.src_lang     = e.src_lang;
            span_tpl.tgt_lang     = "";
            span_tpl.target_begin = 1;

            PairFit fit = packer.try_feed_pair(ids, span_tpl);
            if (fit == PairFit::NeedFiller) {
                uint32_t rem = (uint32_t)(seq_len - packer.buffered());
                if (rem > 0) packer.feed_filler_pad(rem, cfg_.pad_id);
                if (packer.pop_sequence(seq.data(), &spans)) {
                    shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                    shard->sample_spans.push_back(std::move(spans));
                    ++shard->n_samples;
                }
                if (shard->n_samples < target_samples) fit = packer.try_feed_pair(ids, span_tpl);
            }
            if (fit == PairFit::Added) {
                std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
                const std::string& rk = !span_tpl.record_id.empty() ? span_tpl.record_id : span_tpl.fact_id;
                clkt_fact_delivered_[rk]++;
                clkt_bucket_progress_["facts"].delivered_tokens += ids.size();
            }
            while (packer.has_sequence() && shard->n_samples < target_samples) {
                packer.pop_sequence(seq.data(), &spans);
                shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                shard->sample_spans.push_back(std::move(spans));
                ++shard->n_samples;
            }
        }
        if (packer.buffered() > 0 && shard->n_samples < target_samples) {
            uint32_t rem = (uint32_t)(seq_len - packer.buffered());
            if (rem > 0) packer.feed_filler_pad(rem, cfg_.pad_id);
            if (packer.pop_sequence(seq.data(), &spans)) {
                shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                shard->sample_spans.push_back(std::move(spans));
                ++shard->n_samples;
            }
        }
        return shard;
    }

    // P3.02 / P3.03: Indexed CLKT pair path branches BEFORE random byte seek & max_doc_bytes split!
    if (cf.is_indexed_pair && !cf.index_entries.empty()) {
        std::ifstream bf(cf.path, std::ios::binary);
        if (!bf) {
            std::cerr << "[Dataset][CLKT] Cannot open indexed shard: " << cf.path << "\n";
            return shard;
        }
        uint32_t target_samples = target_samples_common;
        shard->tokens.reserve((size_t)target_samples * seq_len);
        shard->sample_spans.reserve(target_samples);

        TokenPacker packer(seq_len, cfg_.bos_id);
        std::vector<uint32_t> ids, prefix_ids;
        std::vector<uint32_t> seq(seq_len);
        std::vector<PairSpan> spans;

        const size_t n_entries = cf.index_entries.size();
        size_t attempts = 0;
        const size_t max_attempts = std::max<size_t>(n_entries * 2, (size_t)target_samples * 8);

        while (shard->n_samples < target_samples && attempts < max_attempts) {
            // BUG-08 / BUG-16 / BUG-22: Quota-aware cell selection (committed deficit + group repeat cap!)
            size_t chosen_idx = n_entries;
            {
                std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
                double best_ratio = 1e30;
                for (size_t probe = 0; probe < n_entries; ++probe) {
                    size_t cand_i = (size_t)((indexed_cursor_ + probe) % n_entries);
                    const auto& cand = cf.index_entries[cand_i];
                    if (cfg_.clkt_max_group_repeats > 0 && !cand.group_id.empty()) {
                        auto git = clkt_group_exposures_.find(cand.group_id);
                        if (git != clkt_group_exposures_.end() && git->second >= cfg_.clkt_max_group_repeats)
                            continue;
                    }
                    std::string ckey = cand.task + "|" + cand.src_lang + "|" + cand.tgt_lang;
                    auto cit = clkt_cell_quotas_.find(ckey);
                    double ratio = 0.0;
                    if (cit != clkt_cell_quotas_.end() && cit->second.target_tokens > 0) {
                        double eff_done = (double)cit->second.committed_tokens
                            + 0.25 * (double)(cit->second.delivered_tokens > cit->second.committed_tokens
                                              ? (cit->second.delivered_tokens - cit->second.committed_tokens) : 0ULL);
                        ratio = eff_done / (double)cit->second.target_tokens;
                    }
                    if (ratio < best_ratio) {
                        best_ratio = ratio;
                        chosen_idx = cand_i;
                        if (ratio == 0.0) break;
                    }
                }
                if (chosen_idx == n_entries) {
                    // BUG-16: ONLY explicit pilot mode may reset per-epoch group repeat counters!
                    // Production ("full") mode NEVER inherits pilot epoch repetition.
                    if (clkt_is_pilot_mode_ && cfg_.clkt_max_group_repeats > 0) {
                        uint64_t ep = clkt_pilot_epoch_.fetch_add(1, std::memory_order_relaxed) + 1;
                        clkt_group_exposures_.clear();
                        std::cout << "[Dataset][CLKT-PILOT] Advanced to alignment epoch " << ep << "\n";
                        chosen_idx = (size_t)(indexed_cursor_ % n_entries);
                    } else {
                        break;
                    }
                }
                indexed_cursor_ = (chosen_idx + 1) % n_entries;
            }
            const IndexedRecordEntry& e = cf.index_entries[chosen_idx];
            attempts++;
            if (e.byte_length == 0 || e.byte_offset + e.byte_length > cf.byte_size) continue;

            std::string doc(e.byte_length, '\0');
            bf.seekg(static_cast<std::streamoff>(e.byte_offset));
            bf.read(&doc[0], static_cast<std::streamsize>(e.byte_length));
            if ((uint64_t)bf.gcount() != e.byte_length) continue;

            // BUG-05: Runtime SHA-256 verification before tokenization
            if (e.checksum.size() == 64 && clkt_sha256_str(doc) != e.checksum) {
                clkt_checksum_failures_.fetch_add(1, std::memory_order_relaxed);
                std::cerr << "[Dataset][CLKT] Runtime checksum mismatch for record_id=" << e.record_id << "\n";
                continue;
            }

            // Encode intact A->B pair ONCE via callback (no max_doc_bytes split, single BOS/END)
            tokenize_line(doc, ids);
            if (ids.empty()) continue;

            // Reject accidental internal BOS/END tokens inside pair payload (P3.03)
            bool internal_boundary = false;
            for (size_t ti = 1; ti + 1 < ids.size(); ++ti) {
                if (ids[ti] == cfg_.bos_id || ids[ti] == cfg_.eos_id) {
                    internal_boundary = true;
                    break;
                }
            }
            if (internal_boundary) continue;

            // Compute exact target_begin from tokenized source prefix (not raw byte count!)
            uint32_t rel_tgt_begin = 1;
            if (e.target_byte_offset > 0 && e.target_byte_offset < doc.size()) {
                std::string src_prefix = doc.substr(0, e.target_byte_offset);
                tokenize_line(src_prefix, prefix_ids);
                size_t pref_len = prefix_ids.size();
                if (pref_len > 0 && prefix_ids.back() == cfg_.eos_id) --pref_len;
                if (pref_len > 0 && pref_len < ids.size()) {
                    rel_tgt_begin = (uint32_t)pref_len;
                }
            }
            if (rel_tgt_begin >= ids.size()) continue; // empty target rejected

            PairSpan span_tpl;
            span_tpl.record_id    = e.record_id;
            span_tpl.group_id     = e.group_id;
            span_tpl.domain       = e.domain;
            span_tpl.task         = e.task;
            span_tpl.src_lang     = e.src_lang;
            span_tpl.tgt_lang     = e.tgt_lang;
            span_tpl.target_begin = rel_tgt_begin;

            PairFit fit = packer.try_feed_pair(ids, span_tpl);
            if (fit == PairFit::TooLong) {
                shard->too_long_rejections++;
                clkt_too_long_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (fit == PairFit::NeedFiller) {
                uint32_t rem = (uint32_t)(seq_len - packer.buffered());
                if (rem > 0) packer.feed_filler_pad(rem, cfg_.pad_id);
                if (packer.pop_sequence(seq.data(), &spans)) {
                    shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                    shard->sample_spans.push_back(std::move(spans));
                    ++shard->n_samples;
                }
                if (shard->n_samples < target_samples) {
                    fit = packer.try_feed_pair(ids, span_tpl);
                    if (fit == PairFit::TooLong) {
                        shard->too_long_rejections++;
                        clkt_too_long_.fetch_add(1, std::memory_order_relaxed);
                        continue;
                    }
                }
            }
            if (fit == PairFit::Added) {
                std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
                if (!e.group_id.empty()) clkt_group_exposures_[e.group_id]++;
                std::string ckey = e.task + "|" + e.src_lang + "|" + e.tgt_lang;
                auto& cq = clkt_cell_quotas_[ckey];
                cq.delivered_tokens += ids.size();
                cq.records_served++;
                clkt_bucket_progress_["alignment"].delivered_tokens += ids.size();
            }
            while (packer.has_sequence() && shard->n_samples < target_samples) {
                packer.pop_sequence(seq.data(), &spans);
                shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                shard->sample_spans.push_back(std::move(spans));
                ++shard->n_samples;
            }
        }
        // Flush partial tail sequence with masked PAD if shard still needs samples
        if (packer.buffered() > 0 && shard->n_samples < target_samples) {
            uint32_t rem = (uint32_t)(seq_len - packer.buffered());
            if (rem > 0) packer.feed_filler_pad(rem, cfg_.pad_id);
            if (packer.pop_sequence(seq.data(), &spans)) {
                shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
                shard->sample_spans.push_back(std::move(spans));
                ++shard->n_samples;
            }
        }
        // P3.05: Shuffle tokens AND sample_spans with the exact same permutation!
        if (shard->n_samples > 1) {
            std::vector<uint32_t> indices(shard->n_samples);
            std::iota(indices.begin(), indices.end(), 0);
            std::shuffle(indices.begin(), indices.end(), rng_);
            std::vector<uint32_t> shuffled;
            shuffled.reserve(shard->tokens.size());
            std::vector<std::vector<PairSpan>> shuffled_spans;
            shuffled_spans.reserve(shard->n_samples);
            for (uint32_t idx : indices) {
                auto it = shard->tokens.begin() + (size_t)idx * seq_len;
                shuffled.insert(shuffled.end(), it, it + seq_len);
                shuffled_spans.push_back(std::move(shard->sample_spans[idx]));
            }
            shard->tokens = std::move(shuffled);
            shard->sample_spans = std::move(shuffled_spans);
        }
        return shard;
    }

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
    uint32_t target_samples = target_samples_common;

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

    // BUG-14: Flush partial tail tokens from short files with masked PAD_ID so no short
    // document is dropped and short files never produce 0-sample shards in an infinite loop.
    if (shard->n_samples == 0 && packer.buffered() > 0) {
        uint32_t rem = (uint32_t)(seq_len - packer.buffered());
        if (rem > 0) packer.feed_filler_pad(rem, cfg_.pad_id);
        if (packer.pop_sequence(seq.data())) {
            shard->tokens.insert(shard->tokens.end(), seq.begin(), seq.end());
            ++shard->n_samples;
        }
    }

    // BUG-22: Track delivered non-PAD tokens for global cross-shard bucket deficit damping
    if (!cfg_.manifest_path.empty() && shard->n_samples > 0) {
        uint64_t np_del = 0;
        for (uint32_t t : shard->tokens) if (t != cfg_.pad_id) ++np_del;
        std::lock_guard<std::mutex> qlock(clkt_quota_mtx_);
        clkt_bucket_progress_[shard->budget_group].delivered_tokens += np_del;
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
    for (uint32_t id : ids) buffer_.push_back(id);
}

PairFit TokenPacker::try_feed_pair(const std::vector<uint32_t>& ids, const PairSpan& span_template) {
    if (ids.empty() || ids.size() > seq_len_) return PairFit::TooLong;
    if (buffer_.size() + ids.size() > seq_len_) return PairFit::NeedFiller;
    PairSpan sp = span_template;
    sp.begin        = (uint32_t)buffer_.size();
    sp.target_begin = (uint32_t)(buffer_.size() + span_template.target_begin);
    sp.end          = (uint32_t)(buffer_.size() + ids.size());
    feed(ids);
    pending_spans_.push_back(std::move(sp));
    return PairFit::Added;
}

void TokenPacker::feed_filler_pad(uint32_t count, uint32_t pad_id) {
    for (uint32_t i = 0; i < count; ++i) buffer_.push_back(pad_id);
}

bool TokenPacker::pop_sequence(uint32_t* dst, std::vector<PairSpan>* spans_out) {
    if (buffer_.size() < seq_len_) return false;
    for (uint32_t i = 0; i < seq_len_; ++i) {
        dst[i] = buffer_.front();
        buffer_.pop_front();
    }
    if (spans_out) spans_out->clear();
    std::vector<PairSpan> remaining;
    for (auto& sp : pending_spans_) {
        if (sp.end <= seq_len_) {
            if (spans_out) spans_out->push_back(std::move(sp));
        } else if (sp.begin >= seq_len_) {
            sp.begin        -= seq_len_;
            sp.target_begin  = (sp.target_begin >= seq_len_) ? (sp.target_begin - seq_len_) : 0;
            sp.end          -= seq_len_;
            remaining.push_back(std::move(sp));
        }
    }
    pending_spans_ = std::move(remaining);
    ++n_seqs_;
    return true;
}
