#pragma once
// =============================================================================
// Pretraining Dataset — Streaming Corpus Loader
// Handles multi-language corpus loading for Stage 1 pretraining.
//
// Design goals:
//   - Stream from disk; do NOT load entire corpus into RAM
//   - Shuffle at file level + within-shard level (bounded memory)
//   - Support curriculum: sequence lengths 256 → 512 → 2048
//   - Thread-safe: one prefetch thread fills a ring buffer
// =============================================================================

#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <deque>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// Language tag — used to sample proportions correctly
// ---------------------------------------------------------------------------
enum class Language : uint8_t {
    Indonesian = 0,
    English,
    Japanese,
    Mixed,
    Unknown,
    Code,      // curated code corpus — 1B/1.4B build
    Math, CodeTS, CodeGo, CodePy, Korean, Chinese, Arabic, Count
};

inline Language lang_from_dirname(const std::string& name) {
    if (name == "indonesian") return Language::Indonesian;
    if (name == "english")    return Language::English;
    if (name == "japanese")   return Language::Japanese;
    if (name == "korean")     return Language::Korean;
    if (name == "chinese")    return Language::Chinese;
    if (name == "arabic")     return Language::Arabic;
    if (name == "mixed")      return Language::Mixed;
    if (name == "code")       return Language::Code;
    if (name == "math")       return Language::Math;
    if (name == "code_ts")    return Language::CodeTS;
    if (name == "code_go")    return Language::CodeGo;
    if (name == "code_py")    return Language::CodePy;
    return Language::Unknown;
}

// Per-phase language sampling weights.
// Supported corpus layouts:
//   - Bilingual (EN+JA only):               EN 0.55 / JA 0.45.
//   - Trilingual (indonesian/ present):     EN 0.30 / JA 0.25 / ID 0.45.
//   - Quadrilingual (indonesian/ + korean/): EN 0.28 / JA 0.24 / ID 0.24 / KO 0.24.
//   - Six-bucket 1B build (code/ + math/ + indonesian/):
//     EN 0.35 / JA 0.25 / ID 0.20 / Code 0.09 / Math 0.03 / Mixed 0.08.
//   - Seven-bucket quadrilingual 1B build (code/ + math/ + indonesian/ + korean/):
//     EN 0.24 / JA 0.18 / ID 0.16 / KO 0.16 / Code 0.10 / Math 0.08 / Mixed 0.08.
//   - Nine-bucket 6-language Tier A 1.37B build (EN/JA/ID/KO/ZH/AR + Code/Math/Mixed)
//     with vocab_10 (V=98,304) fertility-adjusted language balance:
//     Empirical 1-to-1 semantic token expansion vs EN=1.000x:
//       ID=1.015x, ZH=1.176x, JA=1.267x, KO=1.327x, AR=1.737x.
//     Token shares (AR > KO > JA > ZH > ID > EN) so all 6 languages receive
//     equal semantic capacity (~10.5 semantic units each + EN share in Code/Math/Mixed):
//     EN 0.090 / ID 0.105 / ZH 0.125 / JA 0.135 / KO 0.140 / AR 0.185 / Code 0.090 / Math 0.070 / Mixed 0.060.
// Weights are overridable via environment variables:
//   TW_W_EN, TW_W_JA, TW_W_ID, TW_W_KO, TW_W_ZH, TW_W_AR, TW_W_CODE, TW_W_MATH, TW_W_MIXED
inline float lang_sample_weight(Language l, int phase = 0,
                                bool has_indonesian = false,
                                bool has_code_math = false,
                                bool has_korean = false,
                                bool has_chinese = false,
                                bool has_arabic = false) {
    // Allow explicit per-language code overrides regardless of whether code/+math/ are populated
    auto env_or = [](const char* key, float def) -> float {
        const char* v = std::getenv(key);
        return (v && *v) ? (float)std::atof(v) : def;
    };
    if (l == Language::CodeTS) return env_or("TW_W_TS", 0.0f);
    if (l == Language::CodeGo) return env_or("TW_W_GO", 0.0f);
    if (l == Language::CodePy) return env_or("TW_W_PY", 0.0f);
    if (has_code_math) {
        struct BucketWeights {
            float en, ja, id, ko, zh, ar, code, math, mixed;
            static float env_or(const char* key, float def) {
                const char* v = std::getenv(key);
                return (v && *v) ? (float)std::atof(v) : def;
            }
            BucketWeights(int phase_idx, bool with_id, bool with_ko, bool with_zh, bool with_ar) {
                if (with_id && with_ko && with_zh && with_ar) {
                    // Plan v3.5 (260b_128k): 3-stage Domain & Language Shifting + Front-Loaded CLKT (5-Domain Patch)
                    //   Stage 0 (p0 base_4k, 0-152B):       Foundation (eff EN ~24.2%, Code 11.3%, Math 7.5%, Mixed 4.8% front-load!)
                    //   Stage 1 (p1..p5 8K-128K, 152-235B): Mid-Train  (eff EN ~21.6%, Code 14.9%, Math 11.1%, Mixed 4.1%)
                    //   Stage 2 (p6..p7 anneal, 235-260B):  WSD Decay  (eff EN ~19.2%, Code 20.0%, Math 14.4%, Mixed 4.0%)
                    const int st = (phase_idx <= 0) ? 0 : (phase_idx <= 5 ? 1 : 2);
                    const float def_en[3]    = {0.150f, 0.095f, 0.036f};
                    const float def_id[3]    = {0.095f, 0.093f, 0.090f};
                    const float def_zh[3]    = {0.109f, 0.107f, 0.105f};
                    const float def_ja[3]    = {0.117f, 0.116f, 0.113f};
                    const float def_ko[3]    = {0.123f, 0.121f, 0.118f};
                    const float def_ar[3]    = {0.170f, 0.167f, 0.154f};
                    const float def_code[3]  = {0.113f, 0.149f, 0.200f};
                    const float def_math[3]  = {0.075f, 0.111f, 0.144f};
                    const float def_mixed[3] = {0.048f, 0.041f, 0.040f};
                    en    = env_or("TW_W_EN",    def_en[st]);
                    id    = env_or("TW_W_ID",    def_id[st]);
                    zh    = env_or("TW_W_ZH",    def_zh[st]);
                    ja    = env_or("TW_W_JA",    def_ja[st]);
                    ko    = env_or("TW_W_KO",    def_ko[st]);
                    ar    = env_or("TW_W_AR",    def_ar[st]);
                    code  = env_or("TW_W_CODE",  def_code[st]);
                    math  = env_or("TW_W_MATH",  def_math[st]);
                    mixed = env_or("TW_W_MIXED", def_mixed[st]);
                } else {
                    en    = env_or("TW_W_EN",    (with_id && with_ko) ? 0.24f : (with_id ? 0.35f : (with_ko ? 0.25f : 0.27f)));
                    ja    = env_or("TW_W_JA",    (with_id && with_ko) ? 0.18f : (with_id ? 0.25f : (with_ko ? 0.23f : 0.30f)));
                    id    = env_or("TW_W_ID",    (with_id && with_ko) ? 0.16f : (with_id ? 0.20f : 0.00f));
                    ko    = env_or("TW_W_KO",    (with_id && with_ko) ? 0.16f : (with_ko ? 0.20f : 0.00f));
                    zh    = env_or("TW_W_ZH",    with_zh ? 0.12f : 0.00f);
                    ar    = env_or("TW_W_AR",    with_ar ? 0.10f : 0.00f);
                    code  = env_or("TW_W_CODE",  (with_id && with_ko) ? 0.10f : (with_id ? 0.09f : (with_ko ? 0.14f : 0.19f)));
                    math  = env_or("TW_W_MATH",  (with_id && with_ko) ? 0.08f : (with_id ? 0.03f : (with_ko ? 0.10f : 0.15f)));
                    mixed = env_or("TW_W_MIXED", (with_id && with_ko) ? 0.08f : (with_id ? 0.08f : (with_ko ? 0.08f : 0.09f)));
                }
            }
        };
        const BucketWeights W(phase, has_indonesian, has_korean, has_chinese, has_arabic);
        switch (l) {
            case Language::English:    return W.en;
            case Language::Japanese:   return W.ja;
            case Language::Indonesian: return W.id;
            case Language::Korean:     return W.ko;
            case Language::Chinese:    return W.zh;
            case Language::Arabic:     return W.ar;
            case Language::Code:       return W.code;
            case Language::Math:       return W.math;
            case Language::Mixed:      return W.mixed;
            default:                   return 0.00f;
        }
    }
    if (has_indonesian && has_korean && has_chinese && has_arabic) {
        // Equal-semantic-capacity 6-language prose weights (proportional to vocab_10 fertility).
        // Mixed defaults to 0.0 (preserving legacy 6-lang prose runs) unless TW_W_MIXED is explicitly set.
        switch (l) {
            case Language::English:    return 0.133f;
            case Language::Indonesian: return 0.135f;
            case Language::Chinese:    return 0.156f;
            case Language::Japanese:   return 0.168f;
            case Language::Korean:     return 0.176f;
            case Language::Arabic:     return 0.232f;
            case Language::Mixed:      return env_or("TW_W_MIXED", 0.000f);
            default:                   return 0.000f;
        }
    }
    if (has_indonesian && has_korean) {
        switch (l) {
            case Language::English:    return 0.28f;
            case Language::Japanese:   return 0.24f;
            case Language::Indonesian: return 0.24f;
            case Language::Korean:     return 0.24f;
            default:                   return 0.00f;
        }
    }
    if (has_indonesian) {
        switch (l) {
            case Language::English:    return 0.30f;
            case Language::Japanese:   return 0.25f;
            case Language::Indonesian: return 0.45f;
            default:                   return 0.00f;
        }
    }
    if (has_korean) {
        switch (l) {
            case Language::English:    return 0.40f;
            case Language::Japanese:   return 0.30f;
            case Language::Korean:     return 0.30f;
            default:                   return 0.00f;
        }
    }
    switch (l) {
        case Language::English:    return 0.55f;
        case Language::Japanese:   return 0.45f;
        default:                   return 0.00f;
    }
}

// ---------------------------------------------------------------------------
// Context-Size Curriculum Tier (4K -> 8K -> 16K -> 32K -> 64K -> 128K+)
// Matches each file's document length to the progressive pretraining phases
// with industry-scale anti-forgetting replay across all 6 tiers.
// ---------------------------------------------------------------------------
enum class CtxTier : uint8_t {
    T4K   = 0,  // <= 4,096 vocab_10 tokens
    T8K   = 1,  // 4,097 .. 8,192 tokens
    T16K  = 2,  // 8,193 .. 16,384 tokens
    T32K  = 3,  // 16,385 .. 32,768 tokens
    T64K  = 4,  // 32,769 .. 65,536 tokens
    T128K = 5,  // > 65,536 tokens (64K-128K+ uncut)
    Count = 6
};

// ---------------------------------------------------------------------------
// CLKT Pair-Preserving Metadata & Index Types (P3.01 / P3.04 / P4.04)
// ---------------------------------------------------------------------------
enum class PairFit { Added, NeedFiller, TooLong };

struct PairSpan {
    std::string record_id;
    std::string group_id;
    std::string fact_id;        // BUG-19: non-empty for locked source_only fact shards
    std::string domain;
    std::string task;
    std::string src_lang;
    std::string tgt_lang;
    uint64_t reservation_id = 0; // monotonic per-occurrence reservation ownership (fact spans)
    uint32_t begin        = 0;  // inclusive [begin, end)
    uint32_t target_begin = 0;  // first target token index in sequence
    uint32_t end          = 0;  // exclusive
};

struct IndexedRecordEntry {
    std::string record_id;
    std::string group_id;
    std::string fact_id;
    std::string domain;
    std::string task;
    std::string src_lang;
    std::string tgt_lang;
    uint64_t    byte_offset        = 0;
    uint64_t    byte_length        = 0;
    uint64_t    target_byte_offset = 0;
    uint32_t    token_count        = 0;
    std::string checksum;
};

struct ClktBatchMeta {
    std::vector<std::vector<PairSpan>> sample_spans;
    std::vector<std::string>           sample_budget_groups;
    std::vector<uint32_t>              sample_non_pad_tokens;
    uint64_t pairs_complete = 0;
    uint64_t pairs_skipped  = 0;
    uint64_t pairs_too_long = 0;
    uint64_t facts_emitted  = 0;
};

// BUG-08 / BUG-22: Per-cell 5D quota tracking (phase, domain, task, src_lang, tgt_lang)
struct ClktCellQuota {
    std::string task;
    std::string src_lang;
    std::string tgt_lang;
    uint64_t    target_tokens    = 0;
    uint64_t    delivered_tokens = 0;
    uint64_t    committed_tokens = 0;
    uint64_t    records_served   = 0;
};

// BUG-22: Per-phase 4-bucket & 6-subquota target contract from compiled manifest
struct ClktPhaseTargets {
    uint32_t seq_len      = 0;
    uint64_t phase_tokens = 0;
    std::unordered_map<std::string, uint64_t> group_targets;
    std::unordered_map<std::string, uint64_t> subquota_targets;
};

// BUG-22: Global cross-shard bucket progress reconciled on committed optimizer steps
struct ClktBucketProgress {
    uint64_t target_tokens    = 0;
    uint64_t delivered_tokens = 0;
    uint64_t committed_tokens = 0;
};

// ---------------------------------------------------------------------------
// CorpusFile descriptor
// ---------------------------------------------------------------------------
struct CorpusFile {
    std::string path;
    Language    lang;
    float       weight;
    uint64_t    byte_size;
    // True when the file uses a document-separator line (see
    // PretrainDatasetConfig::doc_separator). Detected once in discover_files().
    // False means "one document per line" (legacy corpora).
    bool        doc_mode    = false;
    // True when the file is in tier T16K..T128K (convenience flag).
    bool        is_longctx  = false;
    // Exact context-size tier detected from filename tag (_ctx4k.._ctx128k)
    // or probed average document token length on vocab_10.
    CtxTier     ctx_tier    = CtxTier::T4K;
    // P3.01/P3.02/BUG-19/BUG-22: CLKT indexed pair / locked fact shard metadata
    std::string index_path;
    std::string budget_group;          // "general", "knowledge", "code", "alignment", or "facts"
    bool        is_indexed_pair = false;
    bool        is_fact_shard   = false;
    std::vector<IndexedRecordEntry> index_entries;
};

// ---------------------------------------------------------------------------
// Curriculum stage
// ---------------------------------------------------------------------------
struct CurriculumStage {
    uint32_t seq_len;          // tokens per sample
    uint64_t target_tokens;    // tokens to train on at this stage
    std::string name;
};

// ---------------------------------------------------------------------------
// PretrainDatasetConfig
// ---------------------------------------------------------------------------
struct PretrainDatasetConfig {
    std::string corpus_root;                  // e.g. "./datasets"
    uint32_t    seq_len         = 256;        // current stage seq length
    uint32_t    batch_size      = 1;
    // Ring buffer depth. Must comfortably exceed kMixShards (12) or
    // next_batch() can never reach a full mix: refill_active() drains
    // whatever is ready and returns, so a shallow ring keeps the active set
    // permanently under-filled and re-introduces the low-diversity batches
    // this design is meant to avoid.
    // Cost: 16 x 1M tokens x 4B = 64 MB host RAM.
    uint32_t    prefetch_shards = 16;         // shards in ring buffer
    uint32_t    shard_tokens    = 1 << 20;    // 1M tokens per shard
    uint64_t    seed            = 42;
    bool        weighted_sampling = true;     // follow lang proportions

    // Special token IDs emitted by tokenize_fn_ at document boundaries
    // (stripped between continuation chunks of long 64K-128K documents).
    uint32_t    bos_id          = 0;          // <|endoftext|>
    uint32_t    eos_id          = 4;          // <|end|>
    uint32_t    pad_id          = 15;         // <|pad|>

    // P3.01/P4.04: Optional CLKT manifest JSON path. Empty = legacy behavior unchanged.
    std::string manifest_path;
    uint32_t    clkt_max_group_repeats = 4;   // hard epoch cap per group_id in CLKT mode

    // A line equal to this marks the end of a document. Corpora written by
    // scripts/build_pretrain_corpus.py use it so that multi-line documents
    // (source files, proofs, articles) are tokenized as ONE document with
    // their newlines intact. Files that never contain this line fall back to
    // one-document-per-line, which is what every legacy corpus assumes.
    std::string doc_separator  = "<|endoftext|>";

    // Documents longer than this are split into chunks at a line/UTF-8
    // boundary. They are NOT truncated: the old code cut every line at 1024
    // bytes and threw the tail away, which discarded ~72% of fineweb_edu_extra
    // and ~81% of culturax_ja. Chunking keeps the text and still bounds the
    // per-call cost of the BPE encoder.
    uint32_t    max_doc_bytes  = 8192;

    // Curriculum schedule — 2B plan (800M + 600M + 300M + 300M)
    // Balanced for 100M model on T4 x2 Kaggle budget
    std::vector<CurriculumStage> curriculum = {
        {256,   800'000'000ULL, "Phase1_basic"},
        {512,   600'000'000ULL, "Phase2_medium"},
        {1024,  300'000'000ULL, "Phase25_transition"},
        {2048,  300'000'000ULL, "Phase3_long"},
    };
    std::optional<uint32_t> initial_stage;
    bool defer_prefetch = false;

    // PLAN_05 Package B: opt-in producer-local bounded token cache (default OFF).
    // Caches the exact string passed to tokenize_fn_ (not packed samples) and is
    // cleared automatically on tokenizer change. Leaves sampler RNG, source order,
    // pair admission, positions, and quotas completely outside the cache.
    bool   enable_token_cache         = false;
    size_t token_cache_max_entries    = 1024;
    size_t token_cache_max_text_bytes = 8192;
};

// ---------------------------------------------------------------------------
// Shard: a fixed-size vector of token sequences ready for training
// ---------------------------------------------------------------------------
struct Shard {
    // tokens[i * seq_len .. (i+1)*seq_len - 1] is one training sequence
    std::vector<uint32_t> tokens;
    std::vector<std::vector<PairSpan>> sample_spans;
    uint32_t seq_len    = 0;
    uint32_t n_samples  = 0;
    uint64_t generation = 0;
    Language lang       = Language::Unknown;
    std::string budget_group;
    uint64_t too_long_rejections = 0;
};

// ---------------------------------------------------------------------------
// PretrainDataset
// ---------------------------------------------------------------------------
class PretrainDataset {
public:
    explicit PretrainDataset(const PretrainDatasetConfig& cfg);
    ~PretrainDataset();

    // Must be called after construction. Discovers corpus files.
    bool init();

    // Advance curriculum to next stage (call when stage token budget exhausted)
    bool advance_curriculum();

    // Get current curriculum stage
    const CurriculumStage& current_stage() const { return cfg_.curriculum[stage_idx_]; }
    uint32_t stage_index() const noexcept { return stage_idx_; }
    uint32_t current_seq_len() const { return seq_len_atomic_.load(std::memory_order_acquire); }
    void start_prefetch();

    // Statistics
    uint64_t tokens_consumed() const { return tokens_consumed_.load(); }
    size_t   num_corpus_files() const { return files_.size(); }

    // Language of the last sampled batch
    Language current_lang() const { return last_batch_lang_; }
    uint64_t delivered(Language l) const { return delivered_[(size_t)l]; }
    // Normalized effective sampling probability assigned to language `l` in file_dist_
    double   effective_lang_weight(Language l) const;

    // Blocking: fill batch with the next n_samples sequences.
    // tokens_out must have space for n_samples * seq_len tokens.
    // Returns false at end-of-corpus OR if interrupt() was called.
    bool next_batch(uint32_t* tokens_out, uint32_t n_samples, ClktBatchMeta* meta_out);
    bool next_batch(uint32_t* tokens_out, uint32_t n_samples) {
        return next_batch(tokens_out, n_samples, nullptr);
    }

    // P4.05: Synchronize phase/quota transition (works even if new_seq == old_seq!)
    void transition_phase(uint32_t new_stage, uint32_t new_seq);

    // P3.07 / P4.04 / BUG-05 / BUG-08 / BUG-14 / BUG-16 / BUG-19 / BUG-22: CLKT counters & reconciliation
    bool     has_fatal_error()          const { return fatal_error_.load(std::memory_order_acquire); }
    bool     clkt_is_pilot_mode()       const { return clkt_is_pilot_mode_; }
    uint64_t clkt_pilot_epoch()         const { return clkt_pilot_epoch_.load(std::memory_order_relaxed); }
    uint64_t clkt_pairs_too_long()      const { return clkt_too_long_.load(std::memory_order_relaxed); }
    uint64_t clkt_pairs_skipped()       const { return clkt_skipped_.load(std::memory_order_relaxed); }
    uint64_t clkt_pairs_consumed()      const { return clkt_consumed_.load(std::memory_order_relaxed); }
    uint64_t clkt_checksum_failures()   const { return clkt_checksum_failures_.load(std::memory_order_relaxed); }
    uint64_t clkt_committed_align_tok() const { return clkt_committed_align_tokens_.load(std::memory_order_relaxed); }
    uint64_t clkt_committed_total_tok() const { return clkt_committed_total_tokens_.load(std::memory_order_relaxed); }
    uint64_t clkt_committed_fact_exposures(const std::string& fact_id) const;
    uint64_t clkt_committed_total_fact_exposures() const;
    uint64_t clkt_committed_bucket_tokens(const std::string& group) const;
    uint64_t clkt_committed_record_count(const std::string& record_id) const;
    uint64_t clkt_reserved_record_count(const std::string& record_id) const;
    uint64_t clkt_outstanding_reservations() const;
    uint64_t clkt_next_reservation_id() const;
    std::unordered_map<std::string, uint64_t> clkt_group_targets() const;
    std::unordered_map<std::string, uint64_t> clkt_group_committed_nonpad() const;
    std::unordered_map<std::string, uint64_t> clkt_fact_committed_counts() const;
    bool clkt_quota_gap_ok(const std::unordered_map<std::string, uint64_t>& committed_by_group,
                           uint64_t tolerance_tokens, std::string* err = nullptr) const;
    uint32_t clkt_fact_max_repeats() const { return clkt_fact_max_repeats_; }
    bool     clkt_paired_required()     const { return clkt_paired_required_; }
    const std::string& clkt_manifest_sha256() const { return clkt_manifest_sha256_; }
    float    clkt_alignment_weight()    const { return clkt_alignment_weight_override_; }
    float    clkt_fact_weight()         const { return clkt_fact_weight_override_; }

    void     set_clkt_phase_alignment_weight(float w) {
        ProducerPause guard(*this);
        {
            std::lock_guard<std::mutex> lock(dist_mtx_);
            clkt_alignment_weight_override_ = w;
        }
        update_lang_weights();
        rebuild_distribution();
    }

    // BUG-08: Reconcile actual committed non-PAD tokens & pair spans ONLY after unanimous optimizer commit
    void reconcile_committed_batch(const ClktBatchMeta& meta, uint64_t non_pad_tokens);
    // Release outstanding fact reservations for an abandoned/skipped/interrupted microbatch step.
    void discard_batch(const ClktBatchMeta& meta);
    void report_clkt_quotas(
        std::ostream& os = std::cout,
        const std::unordered_map<std::string, uint64_t>* committed_override = nullptr) const;

    // P4.08 / BUG-10: Per-rank deterministic sampler state snapshot / restore (bound to step + ckpt_gen + manifest SHA-256 + schedule)
    bool save_sampler_state(const std::string& path, int step, int world_size, uint64_t ckpt_gen = 0, int rank = 0);
    bool load_sampler_state(const std::string& path, int expected_world_size, int expected_step = -1,
                            int expected_rank = -1, uint64_t expected_ckpt_gen = 0);
    std::string schedule_identity() const;
    uint64_t current_generation() const { return generation_.load(std::memory_order_acquire); }

    // Unblock any pending next_batch() / prefetch_loop() call immediately
    // (call from control thread; not async-signal-safe).
    void interrupt() {
        {
            std::lock_guard<std::mutex> lock(ring_mtx_);
            stop_flag_.store(true, std::memory_order_release);
        }
        ring_cv_not_empty_.notify_all();
        ring_cv_not_full_.notify_all();
    }

    // Set stage index directly (delegates to atomic transition_phase)
    void set_stage_idx(uint32_t stage) {
        transition_phase(stage, cfg_.curriculum.at(stage).seq_len);
    }

    // Set seq_len directly (requires a unique matching row in curriculum)
    void set_seq_len(uint32_t new_seq) {
        if (new_seq == 0) throw std::invalid_argument("set_seq_len: seq_len must be > 0");
        uint32_t match = 0;
        size_t matches = 0;
        for (uint32_t i = 0; i < cfg_.curriculum.size(); ++i) {
            if (cfg_.curriculum[i].seq_len == new_seq) {
                match = i;
                ++matches;
            }
        }
        if (matches != 1) {
            throw std::invalid_argument("set_seq_len: seq_len does not uniquely identify a curriculum stage");
        }
        transition_phase(match, new_seq);
    }

    // Legacy single-stage arbitrary length setter: replaces the single curriculum row under ProducerPause
    void set_single_stage_seq_len(uint32_t new_seq);

    // Print corpus summary
    void print_info(std::ostream& os = std::cout) const;

    // Set external tokenizer callback (call this before init; clears token cache on change)
    // signature: void(const std::string& text, std::vector<uint32_t>& out_ids)
    using TokenizeFn = std::function<void(const std::string&, std::vector<uint32_t>&)>;
    void set_tokenize_fn(TokenizeFn fn) {
        if (prefetch_thread_.joinable()) {
            ProducerPause guard(*this);
            tokenize_fn_ = std::move(fn);
            token_cache_.clear();
            token_cache_entries_.store(0, std::memory_order_relaxed);
            generation_.fetch_add(1, std::memory_order_acq_rel);
            discard_all_queued();
            initial_fill_done_ = false;
            admitted_count_    = 0;
        } else {
            tokenize_fn_ = std::move(fn);
            token_cache_.clear();
            token_cache_entries_.store(0, std::memory_order_relaxed);
        }
    }

    // PLAN_05 Package B: producer-local token cache stats & manual invalidation
    uint64_t token_cache_hits() const { return token_cache_hits_.load(std::memory_order_relaxed); }
    uint64_t token_cache_misses() const { return token_cache_misses_.load(std::memory_order_relaxed); }
    uint64_t token_cache_bypassed() const { return token_cache_bypassed_.load(std::memory_order_relaxed); }
    size_t   token_cache_size() const {
        return token_cache_entries_.load(std::memory_order_relaxed);
    }
    void     clear_token_cache() {
        if (prefetch_thread_.joinable()) {
            ProducerPause guard(*this);
            token_cache_.clear();
            token_cache_entries_.store(0, std::memory_order_relaxed);
        } else {
            token_cache_.clear();
            token_cache_entries_.store(0, std::memory_order_relaxed);
        }
    }

private:
    struct ProducerPause {
        PretrainDataset& d;
        std::unique_lock<std::mutex> control, producer;
        explicit ProducerPause(PretrainDataset& x)
          : d(x), control(x.control_mtx_), producer(x.producer_mtx_, std::defer_lock) {
            { std::lock_guard<std::mutex> lock(d.ring_mtx_); d.pause_prefetch_.store(true, std::memory_order_release); }
            d.ring_cv_not_full_.notify_all();
            producer.lock();
        }
        ~ProducerPause() {
            { std::lock_guard<std::mutex> lock(d.ring_mtx_); d.pause_prefetch_.store(false, std::memory_order_release); }
            d.ring_cv_not_full_.notify_all();
        }
    };

    void discard_spans(const std::vector<PairSpan>& spans);
    void discard_shard_from(const std::shared_ptr<Shard>& shard, uint32_t from_pos);
    void discard_all_queued();
    bool eligible_locked(const std::string& id) const;
    void register_reservation_locked(const PairSpan& sp, uint32_t tokens);
    void settle_locked(const PairSpan& sp, bool accepted);

    // P3.02 / BUG-16 / BUG-19 / BUG-22: Load & validate CLKT indexed/fact shards & phase targets
    bool load_clkt_manifest_indexes();
    bool parse_clkt_shard_array(const std::string& content, const std::string& array_key,
                                bool is_fact_stream, size_t& shards_loaded,
                                std::unordered_set<std::string>& seen_record_ids);
    void apply_phase_clkt_targets(uint32_t phase_idx);
    size_t select_clkt_file_by_deficit();

    PretrainDatasetConfig cfg_;
    std::atomic<uint32_t> seq_len_atomic_{256};
    std::atomic<uint64_t> generation_{1};
    std::atomic<bool>     pause_prefetch_{false};
    std::mutex            producer_mtx_;
    std::mutex            control_mtx_;
    std::atomic<bool>     fatal_error_{false};
    std::atomic<uint64_t> clkt_too_long_{0};
    std::atomic<uint64_t> clkt_skipped_{0};
    std::atomic<uint64_t> clkt_consumed_{0};
    std::atomic<uint64_t> clkt_checksum_failures_{0};
    std::atomic<uint64_t> clkt_committed_align_tokens_{0};
    std::atomic<uint64_t> clkt_committed_total_tokens_{0};
    std::atomic<uint64_t> clkt_pilot_epoch_{0};
    float                 clkt_alignment_weight_override_ = -1.0f;
    float                 clkt_fact_weight_override_      = 0.0f;
    uint32_t              clkt_fact_max_repeats_          = 0;
    bool                  clkt_paired_required_           = false;
    bool                  clkt_is_pilot_mode_             = false;
    std::string           clkt_manifest_sha256_;
    uint64_t              clkt_total_budget_tokens_       = 0;
    uint64_t              indexed_cursor_                 = 0;
    uint64_t              fact_cursor_                    = 0;
    double                fact_credit_                    = 0.0;
    std::mt19937_64       fact_rng_;
    mutable std::mutex    clkt_quota_mtx_;
    std::unordered_map<std::string, uint32_t>           clkt_group_exposures_;
    std::unordered_map<std::string, ClktCellQuota>      clkt_cell_quotas_;
    std::unordered_map<std::string, ClktBucketProgress> clkt_bucket_progress_;
    std::unordered_map<std::string, uint64_t>           clkt_fact_exposures_;
    std::unordered_map<std::string, uint32_t>           clkt_fact_delivered_;
    std::unordered_map<std::string, uint64_t>           reserved_;
    std::unordered_map<std::string, uint64_t>           reserved_tokens_;
    std::unordered_map<std::string, uint64_t>           committed_records_;
    struct ReservationInfo { std::string record_id; uint32_t tokens = 0; };
    std::unordered_map<uint64_t, ReservationInfo>       reservations_;
    uint64_t                                            next_reservation_id_ = 1;
    std::unordered_map<std::string, uint64_t>           clkt_subquota_targets_;
    std::vector<ClktPhaseTargets>                       clkt_phases_;
    std::vector<CorpusFile> files_;
    uint32_t stage_idx_ = 0;

    // Weighted random file sampler
    std::mt19937_64 rng_;
    std::vector<float> file_weights_;
    std::discrete_distribution<size_t> file_dist_;

    // Prefetch ring buffer
    std::deque<std::shared_ptr<Shard>> ready_shards_;
    std::mutex ring_mtx_;
    std::condition_variable ring_cv_not_empty_;
    std::condition_variable ring_cv_not_full_;
    std::atomic<bool> stop_flag_{false};
    std::thread prefetch_thread_;

    // Leftover shard from previous next_batch() call to avoid waste
    std::shared_ptr<Shard> leftover_shard_;
    uint32_t leftover_pos_ = 0;

    // Active shards for cross-language batch mixing. next_batch() round-robins
    // one sample from each active shard so every batch contains a MIX of
    // languages/domains (prevents single-language batches that cause loss to
    // oscillate on shard boundaries).
    //
    // kMixShards=4 was too small. With shard_tokens=1M and seq_len=256 each
    // shard holds 4096 samples; at batch=24 round-robined over 4 shards each
    // shard is drained in 4096/(24/4) = 682.67 steps. All four then expire in
    // the same window and get replaced by four fresh (file, offset) draws, so
    // the entire batch composition flips at once. Measured effect: the EMA
    // loss stepped between ~3.25 and ~3.75 (1.65x perplexity) at gaps of
    // exactly 680 / 2050 / 2730 steps = 1 / 3 / 4 shard-cycles, with gnorm
    // completely flat (1.9-2.4) — i.e. a data-composition artefact, not
    // optimizer divergence.
    //
    // 12 shards gives each batch a much broader sample of the corpus, so one
    // noisy file (mc4_ja) can no longer dominate a whole batch. Combined with
    // the staggered-retirement logic in next_batch(), shards now expire a few
    // at a time instead of all together, removing the periodic cliff.
    //
    // Memory cost is bounded and small: 12 shards x 1M tokens x 4B = 48 MB
    // host RAM (was 16 MB). Observed process RSS is 0.4 GB, so this is noise.
    struct ActiveShard {
        std::shared_ptr<Shard> shard;
        uint32_t pos = 0;
    };
    std::vector<ActiveShard> active_shards_;
    static constexpr uint32_t kMixShards = 12;  // files mixed per batch

    // Staggered-retirement state (see next_batch() in the .cpp).
    //
    // Every active shard is drained at the same rate, so if they all enter at
    // pos=0 they also all expire together and the whole batch composition
    // flips at once. We therefore admit shards with a non-zero starting
    // offset: an even spread on the initial fill, then a small random jitter
    // on each later admission so the retirement times never re-synchronise.
    //
    // mix_rng_ is deliberately SEPARATE from rng_: rng_ is owned by the
    // prefetch thread (load_shard picks file + byte offset with it, partly
    // outside dist_mtx_), and next_batch() runs on the training thread.
    // Sharing one generator across the two would be a data race.
    std::mt19937_64 mix_rng_;
    bool     initial_fill_done_ = false;
    uint32_t admitted_count_    = 0;

    std::atomic<uint64_t> tokens_consumed_{0};

    Language last_batch_lang_ = Language::Unknown;
    uint64_t delivered_[(size_t)Language::Count] = {};  // consumer thread only, per rank/session

    TokenizeFn tokenize_fn_;

    // Producer-local bounded token cache (only touched under producer thread or ProducerPause)
    std::unordered_map<std::string, std::vector<uint32_t>> token_cache_;
    std::atomic<size_t>   token_cache_entries_{0};
    std::atomic<uint64_t> token_cache_hits_{0};
    std::atomic<uint64_t> token_cache_misses_{0};
    std::atomic<uint64_t> token_cache_bypassed_{0};

    // Internal: discover and register corpus files
    void discover_files();

    // Internal: prefetch loop (runs on background thread)
    void prefetch_loop();

    // Internal: load one shard from a randomly selected file
    std::shared_ptr<Shard> load_shard();

    // Internal: tokenize a line of text
    void tokenize_line(const std::string& text, std::vector<uint32_t>& ids);

    // Mutex protecting distribution and weight state (read by prefetch thread)
    mutable std::mutex dist_mtx_;

    // Rebuild discrete_distribution from file weights
    void rebuild_distribution();

    // Refresh per-file language weights for current stage_idx_
    void update_lang_weights();
};

// ---------------------------------------------------------------------------
// Token stream packer: packs variable-length sequences into fixed-length
// training blocks with BOS/EOS boundaries respected.
// ---------------------------------------------------------------------------
class TokenPacker {
public:
    explicit TokenPacker(uint32_t seq_len, uint32_t eos_id = 0)
        : seq_len_(seq_len) { (void)eos_id; }

    // Feed token ids from one document.
    void feed(const std::vector<uint32_t>& ids);

    // P3.04: Feed an intact A->B pair without ever splitting across sequences.
    // Rejects empty ids or ids.size() > seq_len_ with TooLong without mutating buffer_.
    // If buffer_.size() + ids.size() > seq_len_, returns NeedFiller without mutating buffer_.
    PairFit try_feed_pair(const std::vector<uint32_t>& ids, const PairSpan& span_template = {});

    // Append `count` masked PAD tokens (used when filler queue is exhausted before pop).
    void feed_filler_pad(uint32_t count, uint32_t pad_id = 15);

    // Returns true if a complete packed sequence is available.
    bool has_sequence() const { return buffer_.size() >= seq_len_; }

    // Pop one packed sequence into dst[0..seq_len-1] and optionally extract intact PairSpans.
    bool pop_sequence(uint32_t* dst, std::vector<PairSpan>* spans_out = nullptr);

    void reset() { buffer_.clear(); pending_spans_.clear(); }

    size_t   buffered() const { return buffer_.size(); }
    uint32_t seq_len()  const { return seq_len_; }
    uint64_t sequences_produced() const { return n_seqs_; }
    const std::vector<PairSpan>& pending_spans() const { return pending_spans_; }

private:
    uint32_t seq_len_;
    std::deque<uint32_t> buffer_;
    std::vector<PairSpan> pending_spans_;
    uint64_t n_seqs_ = 0;
};
