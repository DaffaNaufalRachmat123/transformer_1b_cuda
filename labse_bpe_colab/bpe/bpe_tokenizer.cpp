// =============================================================================
// BPE Tokenizer Implementation — OPTIMIZED v2
//
// Key improvements over v1:
//
//  BOTTLENECK 1 — find_best_pair was O(N*W) per merge:
//    FIX: PairTracker with lazy-invalidation priority queue.
//         First build is O(N*W), but every subsequent update is O(|affected|).
//         ~100-500× faster for large vocabularies.
//
//  BOTTLENECK 2 — apply_merge spawned threads every iteration:
//    FIX: ThreadPool — threads are created once and reused across all merges.
//         Eliminates ~0.5-2ms thread spawn overhead × 65K iterations.
//
//  BOTTLENECK 3 — apply_merge iterates ALL words, even unaffected ones:
//    FIX: word_index_ — inverted index from token ID to words containing it.
//         apply_merge only touches words that actually contain the merged pair.
//
//  BOTTLENECK 4 — load_corpus is single-threaded:
//    FIX: Parallel line tokenization with per-thread local word_freq maps,
//         merged at end. Multi-file parallel loading with work-stealing.
//
//  BOTTLENECK 5 — pretokenize uses std::regex every call:
//    FIX: Hand-written whitespace splitter — 4-8× faster than regex.
//
//  BOTTLENECK 6 — no pause/resume support:
//    FIX: Pause flag + condition_variable. Checkpoint serialization every
//         CHECKPOINT_INTERVAL merges (saves word_tokens_, tracker_, vocab).
//
//  BOTTLENECK 7 — progress only every 1000 merges:
//    FIX: Real-time progress bar with ETA, merge/s, freq every 50 merges.
// =============================================================================

#include "bpe_tokenizer.h"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Byte-level character encoding table (GPT-2 compatible, bytes_to_unicode())
// 256 entries: index i = byte value i
// - bytes 0x00..0x20, 0x7F..0xA0, 0xAD → Latin Extended-A (U+0100..U+0143)
// - bytes 0x21..0x7E (printable ASCII)  → themselves
// - bytes 0xA1..0xAC, 0xAE..0xFF        → themselves (Latin-1 Supplement)
// ---------------------------------------------------------------------------
static const char* BYTE_ENCODER[] = {
    "Ā","ā","Ă","ă","Ą","ą","Ć","ć","Ĉ","ĉ","Ċ","ċ","Č","č","Ď","ď", // 0x00..0x0F
    "Đ","đ","Ē","ē","Ĕ","ĕ","Ė","ė","Ę","ę","Ě","ě","Ĝ","ĝ","Ğ","ğ", // 0x10..0x1F
    "Ġ","!","\"","#","$","%","&","'","(",")",  "*","+",",","-",".","/", // 0x20..0x2F
    "0","1","2","3","4","5","6","7","8","9",":",";","<","=",">","?",    // 0x30..0x3F
    "@","A","B","C","D","E","F","G","H","I","J","K","L","M","N","O",   // 0x40..0x4F
    "P","Q","R","S","T","U","V","W","X","Y","Z","[","\\","]","^","_",  // 0x50..0x5F
    "`","a","b","c","d","e","f","g","h","i","j","k","l","m","n","o",   // 0x60..0x6F
    "p","q","r","s","t","u","v","w","x","y","z","{","|","}","~","ġ",   // 0x70..0x7F
    "Ģ","ģ","Ĥ","ĥ","Ħ","ħ","Ĩ","ĩ","Ī","ī","Ĭ","ĭ","Į","į","İ","ı", // 0x80..0x8F
    "Ĳ","ĳ","Ĵ","ĵ","Ķ","ķ","ĸ","Ĺ","ĺ","Ļ","ļ","Ľ","ľ","Ŀ","ŀ","Ł", // 0x90..0x9F
    "ł","¡","¢","£","¤","¥","¦","§","¨","©","ª","«","¬","Ń","®","¯",  // 0xA0..0xAF
    "°","±","²","³","´","µ","¶","·","¸","¹","º","»","¼","½","¾","¿",  // 0xB0..0xBF
    "À","Á","Â","Ã","Ä","Å","Æ","Ç","È","É","Ê","Ë","Ì","Í","Î","Ï", // 0xC0..0xCF
    "Ð","Ñ","Ò","Ó","Ô","Õ","Ö","×","Ø","Ù","Ú","Û","Ü","Ý","Þ","ß", // 0xD0..0xDF
    "à","á","â","ã","ä","å","æ","ç","è","é","ê","ë","ì","í","î","ï",  // 0xE0..0xEF
    "ð","ñ","ò","ó","ô","õ","ö","÷","ø","ù","ú","û","ü","ý","þ","ÿ",  // 0xF0..0xFF
};

static std::unordered_map<std::string, uint8_t> build_byte_decoder() {
    std::unordered_map<std::string, uint8_t> m;
    int n = (int)(sizeof(BYTE_ENCODER) / sizeof(BYTE_ENCODER[0]));
    for (int i = 0; i < n; ++i) m[BYTE_ENCODER[i]] = (uint8_t)i;
    return m;
}

// Shared whitespace-only pre-tokenizer used at runtime by BOTH BPEEncoder and
// BPETrainer::encode() so runtime encoding is 100% identical across C++/Python/Mobile.
// (BPETrainer::pretokenize() additionally splits CJK/Hangul/Arabic scripts & digits
// during corpus frequency collection in load_corpus().)
static std::vector<std::string> pretokenize_whitespace(std::string_view text) {
    std::vector<std::string> tokens;
    const char* p = text.data();
    const char* end = p + text.size();
    while (p < end) {
        const char* ws_start = p;
        while (p < end && (uint8_t)*p <= 0x20) ++p;
        const char* ws_end = p;

        const char* word_start = p;
        while (p < end && (uint8_t)*p > 0x20) ++p;
        const char* word_end = p;

        if (ws_start == ws_end && word_start == word_end) break;

        const char* ws_tail = ws_end;
        if (word_start != word_end && ws_end > ws_start && *(ws_end - 1) == ' ')
            ws_tail = ws_end - 1;

        if (ws_tail > ws_start) {
            std::string ws;
            ws.reserve((size_t)(ws_tail - ws_start) * 2);
            for (const char* c = ws_start; c < ws_tail; ++c)
                ws += BYTE_ENCODER[(uint8_t)*c];
            tokens.push_back(std::move(ws));
        }

        std::string encoded;
        encoded.reserve((size_t)(word_end - ws_tail) * 2);
        for (const char* c = ws_tail; c < ws_end; ++c)
            encoded += BYTE_ENCODER[(uint8_t)*c];
        for (const char* c = word_start; c < word_end; ++c)
            encoded += BYTE_ENCODER[(uint8_t)*c];
        if (!encoded.empty()) tokens.push_back(std::move(encoded));
    }
    return tokens;
}

static constexpr size_t kNumSpecialTokens = 16;

// Corpora written by scripts/build_pretrain_corpus.py end each document with a
// line holding exactly this. It is a special token, never a merge candidate.
static const std::string kDocSeparator = "<|endoftext|>";

// =============================================================================
// BPEThreadPool
// =============================================================================

BPEThreadPool::BPEThreadPool(uint32_t n) {
    if (n == 0) n = 1;
    for (uint32_t i = 0; i < n; ++i) {
        workers_.emplace_back([this] {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    cv_.wait(lk, [this]{ return stop_ || !tasks_.empty(); });
                    if (stop_ && tasks_.empty()) return;
                    task = std::move(tasks_.front());
                    tasks_.pop();
                    ++active_;
                }
                task();
                {
                    std::unique_lock<std::mutex> lk(mtx_);
                    --active_;
                }
                done_cv_.notify_all();
            }
        });
    }
}

BPEThreadPool::~BPEThreadPool() {
    { std::unique_lock<std::mutex> lk(mtx_); stop_ = true; }
    cv_.notify_all();
    for (auto& w : workers_) w.join();
}

void BPEThreadPool::submit(std::function<void()> task) {
    { std::unique_lock<std::mutex> lk(mtx_); tasks_.push(std::move(task)); }
    cv_.notify_one();
}

void BPEThreadPool::wait_all() {
    std::unique_lock<std::mutex> lk(mtx_);
    done_cv_.wait(lk, [this]{ return tasks_.empty() && active_ == 0; });
}

// =============================================================================
// PairTracker serialization
// =============================================================================
void PairTracker::save(std::ostream& os) const {
    uint64_t sz = counts_.size();
    os.write((const char*)&sz, sizeof(sz));
    for (auto& [p, c] : counts_) {
        os.write((const char*)&p.first,  sizeof(p.first));
        os.write((const char*)&p.second, sizeof(p.second));
        os.write((const char*)&c,        sizeof(c));
    }
}

void PairTracker::load(std::istream& is) {
    counts_.clear();
    heap_ = {};
    uint64_t sz = 0;
    if (!is.read((char*)&sz, sizeof(sz))) return;
    if (sz > (1ULL << 28)) throw std::runtime_error("[BPE] PairTracker::load invalid count");
    counts_.reserve((size_t)sz * 2 + 16);
    for (uint64_t i = 0; i < sz; ++i) {
        SymbolPair p{0, 0};
        int64_t    c = 0;
        if (!is.read((char*)&p.first,  sizeof(p.first)) ||
            !is.read((char*)&p.second, sizeof(p.second)) ||
            !is.read((char*)&c,        sizeof(c))) {
            throw std::runtime_error("[BPE] PairTracker::load truncated stream");
        }
        if (c > 0) {
            counts_[p] = c;
            heap_.push({(uint64_t)c, p});
        }
    }
}

// =============================================================================
// BPETrainer
// =============================================================================

BPETrainer::BPETrainer(uint32_t target_vocab, uint32_t min_freq, uint32_t num_threads)
    : target_vocab_(target_vocab),
      min_frequency_(min_freq),
      num_threads_(num_threads == 0 ? 1u : num_threads),
      pool_(std::make_unique<BPEThreadPool>(num_threads == 0 ? 1u : num_threads)) {}

// Decode the first meaningful raw byte of a byte-encoded token (skipping a single
// leading GPT-2 space glyph 'Ġ' if followed by another glyph so "Ġhello" classifies
// as Latin rather than CJK).
static bool decode_first_meaningful_byte(const std::string& tok, uint8_t& out_byte) {
    static const auto byte_decoder = build_byte_decoder();
    size_t pos = 0;
    bool skipped_space = false;
    while (pos < tok.size()) {
        bool found = false;
        for (int len = std::min((int)(tok.size() - pos), 4); len >= 1; --len) {
            auto it = byte_decoder.find(tok.substr(pos, len));
            if (it != byte_decoder.end()) {
                uint8_t b = it->second;
                pos += len;
                found = true;
                if (b == 0x20 && !skipped_space && pos < tok.size()) {
                    skipped_space = true;
                    break;
                }
                out_byte = b;
                return true;
            }
        }
        if (!found) return false;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Adaptive Min Frequency — classify pair by language family
// CJK/Hangul/Arabic multi-byte chars need lower threshold; Latin higher.
// ---------------------------------------------------------------------------
uint32_t BPETrainer::pair_min_freq(TokenID a, TokenID /*b*/) const {
    if (a < kNumSpecialTokens) return min_frequency_;

    uint8_t ba = 0;
    bool have_byte = false;
    if (a <= 271) {
        ba = (uint8_t)(a - kNumSpecialTokens);
        have_byte = true;
    } else if (a < id_to_token_.size() && !id_to_token_[a].empty()) {
        have_byte = decode_first_meaningful_byte(id_to_token_[a], ba);
    }

    if (have_byte) {
        // UTF-8 3-byte starters (0xE0-0xEF): CJK/Japanese/Chinese/Korean
        // UTF-8 2-byte Arabic starters (0xD8-0xDB) & continuation bytes (0x80-0xBF)
        if ((ba >= 0xE0 && ba <= 0xEF) || (ba >= 0xD8 && ba <= 0xDB) ||
            (ba >= 0x80 && ba <= 0xBF)) {
            return MIN_FREQUENCY_CJK;
        }
        // ASCII digits
        if (ba >= 0x30 && ba <= 0x39) return MIN_FREQUENCY_CODE;
        // ASCII letters
        if ((ba >= 0x41 && ba <= 0x5A) || (ba >= 0x61 && ba <= 0x7A)) return MIN_FREQUENCY_LATIN;
        // Code-specific punctuation
        switch (ba) {
            case 0x21: case 0x23: case 0x25: case 0x26: case 0x28: case 0x29:
            case 0x2A: case 0x2B: case 0x2C: case 0x2D: case 0x2E: case 0x2F:
            case 0x3A: case 0x3B: case 0x3C: case 0x3D: case 0x3E: case 0x3F:
            case 0x40: case 0x5B: case 0x5C: case 0x5D: case 0x5E: case 0x60:
            case 0x7B: case 0x7C: case 0x7D: case 0x7E:
                return MIN_FREQUENCY_CODE;
        }
    }
    return min_frequency_;
}

// ---------------------------------------------------------------------------
// Base vocab
// ---------------------------------------------------------------------------
void BPETrainer::init_base_vocab() {
    id_to_token_.clear();
    token_to_id_.clear();

    // Reserve space to prevent reallocation (string_view keys depend on stable addresses)
    id_to_token_.reserve(272);  // special tokens (16) + 256 byte tokens

    for (const auto& s : SpecialTokens::all()) {
        id_to_token_.push_back(s);
    }

    for (int i = 0; i < 256; ++i) {
        id_to_token_.push_back(BYTE_ENCODER[i]);
    }

    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        token_to_id_[id_to_token_[i]] = (TokenID)i;
    }

    std::cout << "[BPE] Base vocab: " << id_to_token_.size() << " tokens\n";
}

// ---------------------------------------------------------------------------
// Script classes used to break space-free CJK/Hangul/Arabic text into units.
// ---------------------------------------------------------------------------
enum : int {
    kScriptOther = 0, kScriptLatin, kScriptDigit,
    kScriptHiragana, kScriptKatakana, kScriptHan, kScriptCjkPunct,
    kScriptHangul, kScriptArabic
};

static inline int utf8_seq_len(uint8_t b) {
    if (b < 0x80) return 1;
    if ((b & 0xE0) == 0xC0) return 2;
    if ((b & 0xF0) == 0xE0) return 3;
    if ((b & 0xF8) == 0xF0) return 4;
    return 1;   // continuation or invalid: advance one byte so we cannot stall
}

static inline int cjk_script_class(const char* p, const char* end) {
    uint8_t b = (uint8_t)*p;
    if (b < 0x80) {
        if (b >= '0' && b <= '9') return kScriptDigit;
        if ((b | 32) >= 'a' && (b | 32) <= 'z') return kScriptLatin;
        return kScriptOther;
    }
    int n = utf8_seq_len(b);
    if (p + n > end) return kScriptOther;
    uint32_t cp = 0;
    if (n == 2)      cp = ((b & 0x1F) << 6)  |  ((uint8_t)p[1] & 0x3F);
    else if (n == 3) cp = ((b & 0x0F) << 12) | (((uint8_t)p[1] & 0x3F) << 6)
                                             |  ((uint8_t)p[2] & 0x3F);
    else if (n == 4) cp = ((b & 0x07) << 18) | (((uint8_t)p[1] & 0x3F) << 12)
                                             | (((uint8_t)p[2] & 0x3F) << 6)
                                             |  ((uint8_t)p[3] & 0x3F);
    else return kScriptOther;
    if (cp >= 0x3040 && cp <= 0x309F) return kScriptHiragana;
    if ((cp >= 0x30A0 && cp <= 0x30FF) || (cp >= 0x31F0 && cp <= 0x31FF))
        return kScriptKatakana;
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3400 && cp <= 0x4DBF))
        return kScriptHan;
    if ((cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x1100 && cp <= 0x11FF) ||
        (cp >= 0x3130 && cp <= 0x318F))
        return kScriptHangul;
    if ((cp >= 0x0600 && cp <= 0x06FF) || (cp >= 0x0750 && cp <= 0x077F) ||
        (cp >= 0x08A0 && cp <= 0x08FF) || (cp >= 0xFB50 && cp <= 0xFDFF) ||
        (cp >= 0xFE70 && cp <= 0xFEFF))
        return kScriptArabic;
    if ((cp >= 0x3000 && cp <= 0x303F) || (cp >= 0xFF01 && cp <= 0xFF65))
        return kScriptCjkPunct;
    return kScriptOther;
}

// ---------------------------------------------------------------------------
// Pretokenize — hand-written whitespace splitter (BOTTLENECK FIX #5)
// No std::regex — ~4-8× faster on large corpora
// ---------------------------------------------------------------------------
std::vector<std::string> BPETrainer::pretokenize(const std::string& text) const {
    std::vector<std::string> tokens;
    tokens.reserve(text.size() / 5);  // heuristic

    const char* p   = text.data();
    const char* end = p + text.size();

    while (p < end) {
        // Whitespace is kept verbatim rather than collapsed to one space:
        // collapsing turns valid multi-line Python into a single line, so
        // generated code can never parse and the RL verifier can never award
        // reward. Byte-encoding maps '\n' -> 'Ċ' and indent -> 'ĠĠĠĠ'.
        const char* ws_start = p;
        while (p < end && (uint8_t)*p <= 0x20) ++p;
        const char* ws_end = p;

        const char* word_start = p;
        while (p < end && (uint8_t)*p > 0x20) ++p;
        const char* word_end = p;

        if (ws_start == ws_end && word_start == word_end) break;

        // GPT-2 convention: at most ONE space fuses to the following word and
        // the rest of the run becomes its own token. Fusing the whole run made
        // "\n    def" and "\n        def" separate entries, multiplying every
        // word by its indentation depth (29.5M unique words -> OOM).
        const char* ws_tail = ws_end;
        if (word_start != word_end && ws_end > ws_start && *(ws_end - 1) == ' ')
            ws_tail = ws_end - 1;

        if (ws_tail > ws_start) {
            std::string ws;
            ws.reserve((size_t)(ws_tail - ws_start) * 2);
            for (const char* c = ws_start; c < ws_tail; ++c)
                ws += BYTE_ENCODER[(uint8_t)*c];
            tokens.push_back(std::move(ws));
        }

        std::string encoded;
        encoded.reserve((size_t)(word_end - ws_tail) * 2);
        for (const char* c = ws_tail; c < ws_end; ++c)
            encoded += BYTE_ENCODER[(uint8_t)*c];

        // Japanese has no spaces, so a whitespace-only splitter turns a whole
        // sentence into one "word": measured 80 B/word against English's 5.
        // Each long word is then nearly unique (2.3 repeats on average), its
        // pairs never accumulate enough count to win a greedy merge, and the
        // vocabulary goes to English and code instead — vocab_8 came out with
        // 1,058 CJK tokens against vocab_7's 8,433. Splitting at script
        // transitions gives back the units Japanese actually reuses: kana runs
        // (particles, inflections), katakana runs (loanwords), kanji compounds.
        const char* c = word_start;
        while (c < word_end) {
            const char* piece = c;
            int cls = cjk_script_class(c, word_end);
            while (c < word_end) {
                const char* nxt = c;
                int k = cjk_script_class(nxt, word_end);
                if (k != cls) break;
                c += utf8_seq_len((uint8_t)*c);
                if (c > word_end) c = word_end;
                // CJK punctuation stands alone, and a run is capped so the
                // pathological tail (p99 = 720 B) cannot come back.
                // Digits stand alone too: left to frequency, BPE cut "1899"
                // into "189"+"9" and "2024" into "202"+"4", so the same value
                // got different pieces in different contexts and neither exact
                // recall nor digit-wise arithmetic could generalise.
                if (cls == kScriptCjkPunct || cls == kScriptDigit ||
                    (size_t)(c - piece) >= 48) break;
            }
            if (c == piece) c += utf8_seq_len((uint8_t)*piece);
            for (const char* q = piece; q < c && q < word_end; ++q)
                encoded += BYTE_ENCODER[(uint8_t)*q];
            if (!encoded.empty()) {
                tokens.push_back(encoded);
                encoded.clear();
            }
        }
        if (!encoded.empty()) tokens.push_back(std::move(encoded));
    }
    return tokens;
}

// ---------------------------------------------------------------------------
// Load corpus — parallel file tokenization (BOTTLENECK FIX #4)
// ---------------------------------------------------------------------------
void BPETrainer::load_corpus(const std::vector<std::string>& file_paths,
                              uint64_t max_bytes_per_file) {
    auto t0 = std::chrono::steady_clock::now();
    auto t_progress = t0;
    uint64_t total_bytes = 0;
    size_t total_files = file_paths.size();
    const int LINE_WIDTH = 60;

    const size_t BATCH_LINES = 500000;

    auto tokenize_batch = [&](std::vector<std::string>& batch,
                              uint64_t batch_bytes, size_t fi, size_t fn) {
        if (batch.empty()) return;
        uint32_t T = std::min((uint32_t)batch.size(), num_threads_);
        if (T == 0) T = 1;
        size_t shard = (batch.size() + T - 1) / T;

        std::vector<std::unordered_map<std::string, uint64_t>> local_freqs(T);

        for (uint32_t t = 0; t < T; ++t) {
            size_t s = t * shard;
            size_t e = std::min(s + shard, batch.size());
            pool_->submit([&, t, s, e]() {
                auto& lf = local_freqs[t];
                for (size_t i = s; i < e; ++i) {
                    auto words = pretokenize(batch[i]);
                    for (auto& w : words) lf[w]++;
                }
            });
        }
        pool_->wait_all();

        for (auto& lf : local_freqs) {
            for (auto& [w, c] : lf) {
                word_freq_[w] += c;
                total_words_  += c;
            }
        }

        std::cout << "\r" << std::string(100, ' ') << "\r" << std::flush;
        std::cout << "[LOAD] File " << (fi+1) << "/" << fn
                  << " — " << batch_bytes/(1024*1024) << "MB, "
                  << word_freq_.size() << " unique words\n" << std::flush;
    };

    for (size_t fi = 0; fi < total_files; ++fi) {
        const auto& path = file_paths[fi];
        std::ifstream f(path, std::ios::binary);
        if (!f.is_open()) {
            std::cerr << "[WARN] Cannot open: " << path << "\n";
            continue;
        }

        // Get actual file size for pre-flight validation
        f.seekg(0, std::ios::end);
        std::streampos file_size_on_disk = f.tellg();
        f.seekg(0, std::ios::beg);

        std::vector<std::string> lines;
        lines.reserve(BATCH_LINES);
        uint64_t file_bytes = 0;
        uint64_t batch_base = 0;
        bool unlimited = (max_bytes_per_file == 0);

        // Pre-tokenization has to run over whole documents, not single lines.
        // pretokenize() only sees what it is handed, so feeding it one line at
        // a time makes "\n\n" and "\n    " impossible to observe and the
        // trainer can never learn a blank-line or newline+indent merge — which
        // is why vocab_7 has exactly one token containing a newline. Documents
        // end at kDocSeparator, or at kMaxDocBytes for corpora that predate it.
        constexpr size_t kMaxDocBytes = 8192;
        std::string doc;
        doc.reserve(kMaxDocBytes + 1024);

        auto push_doc = [&]() {
            if (doc.empty()) return;
            lines.push_back(std::move(doc));
            doc.clear();
            doc.reserve(kMaxDocBytes + 1024);
        };

        auto flush_batch = [&]() {
            if (lines.empty()) return;
            std::cout << "[LOAD] [" << std::string(LINE_WIDTH, '~') << "] "
                      << "??%  " << file_bytes/(1024*1024) << "MB  "
                      << "(" << (fi+1) << "/" << total_files << ")"
                      << "  tokenizing..." << std::flush;
            uint64_t batch_bytes = file_bytes - batch_base;
            tokenize_batch(lines, batch_bytes, fi, total_files);
            lines.clear();
            lines.reserve(BATCH_LINES);
            batch_base = file_bytes;
        };

        // Null-byte-safe chunked reader — handles files with embedded \0 bytes
        // that would cause std::getline to stop prematurely.
        constexpr size_t READ_CHUNK_SIZE = 4 * 1024 * 1024; // 4 MB chunks
        std::string carry; // leftover bytes from previous chunk
        std::vector<char> chunk(READ_CHUNK_SIZE);
        bool stop_reading = false;

        while (!stop_reading) {
            f.read(chunk.data(), READ_CHUNK_SIZE);
            std::streamsize nread = f.gcount();

            if (nread == 0 && carry.empty()) break;

            std::string data = carry + std::string(chunk.data(), nread);
            carry.clear();

            size_t pos = 0;
            while (true) {
                size_t nl = data.find('\n', pos);
                if (nl == std::string::npos) {
                    carry = data.substr(pos);
                    break;
                }

                std::string line(data, pos, nl - pos);
                pos = nl + 1;

                if (!unlimited && file_bytes > max_bytes_per_file) {
                    stop_reading = true;
                    break;
                }
                file_bytes += line.size() + 1;

                // Strip trailing '\r' for CRLF separator detection.
                std::string_view line_trimmed = line;
                if (!line_trimmed.empty() && line_trimmed.back() == '\r')
                    line_trimmed.remove_suffix(1);

                if (line_trimmed == kDocSeparator) {
                    push_doc();          // separator itself is never a merge
                } else {
                    doc.append(line_trimmed.data(), line_trimmed.size());
                    doc += '\n';
                    if (doc.size() >= kMaxDocBytes) push_doc();
                }

                if (lines.size() >= BATCH_LINES)
                    flush_batch();

                auto now = std::chrono::steady_clock::now();
                if (std::chrono::duration<double>(now - t_progress).count() >= 0.2) {
                    t_progress = now;
                    if (!unlimited) {
                        double pct = (double)file_bytes / (double)max_bytes_per_file * 100.0;
                        if (pct > 100.0) pct = 100.0;
                        int filled = (int)(pct / 100.0 * LINE_WIDTH);
                        std::cout << "\r[LOAD] [" << std::string(filled, '=') << std::string(LINE_WIDTH - filled, ' ') << "] "
                                  << std::fixed << std::setprecision(1) << pct << "%  "
                                  << file_bytes/(1024*1024) << "MB  "
                                  << "(" << (fi+1) << "/" << total_files << ")"
                                  << std::flush;
                    } else {
                        std::cout << "\r[LOAD] [" << std::string(LINE_WIDTH, '~') << "] "
                                  << "??%  " << file_bytes/(1024*1024) << "MB  "
                                  << "(" << (fi+1) << "/" << total_files << ")"
                                  << std::flush;
                    }
                }
            }

            if (nread < (std::streamsize)READ_CHUNK_SIZE && !stop_reading) {
                // Last line of the file, which has no trailing newline.
                if (!carry.empty()) {
                    file_bytes += carry.size();
                    std::string_view ct = carry;
                    if (!ct.empty() && ct.back() == '\r') ct.remove_suffix(1);
                    if (ct != kDocSeparator) doc.append(ct.data(), ct.size());
                    carry.clear();
                }
                break;
            }
        }

        // Process final batch
        if (!carry.empty()) {
            file_bytes += carry.size();
            std::string_view ct = carry;
            if (!ct.empty() && ct.back() == '\r') ct.remove_suffix(1);
            if (ct != kDocSeparator) doc.append(ct.data(), ct.size());
            carry.clear();
        }
        push_doc();
        flush_batch();
        total_bytes += file_bytes;

        // Pre-flight validation: warn if significant mismatch between loaded and file size
        if (file_size_on_disk > 0) {
            double load_pct = (double)file_bytes / (double)file_size_on_disk * 100.0;
            if (load_pct < 90.0) {
                std::cout << "\r" << std::string(100, ' ') << "\r" << std::flush;
                std::cout << "[WARN] File " << (fi+1) << "/" << total_files
                          << " only " << std::fixed << std::setprecision(1) << load_pct << "% loaded"
                          << " (" << file_bytes/(1024*1024) << "/" << file_size_on_disk/(1024*1024) << " MB)"
                          << " — may contain null bytes or corrupt data\n" << std::flush;
            }
        }

        std::cout << "\r" << std::string(100, ' ') << "\r" << std::flush;
        std::cout << "[LOAD] File " << (fi+1) << "/" << total_files
                  << " done — " << file_bytes/(1024*1024) << "MB, "
                  << word_freq_.size() << " unique words\n" << std::flush;
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "[BPE] Corpus loaded: " << total_bytes/(1024*1024) << " MB, "
              << total_words_ << " tokens, "
              << word_freq_.size() << " unique words, "
              << std::fixed << std::setprecision(1) << secs << "s\n";
}

// ---------------------------------------------------------------------------
// Build initial pair counts — parallel, fills tracker_ (BOTTLENECK FIX #1)
// Called once before the merge loop. Subsequent updates use apply_merge_and_update.
// ---------------------------------------------------------------------------
void BPETrainer::build_pair_counts_parallel() {
    size_t n = word_tokens_.size();
    if (n == 0) {
        std::cout << "[BPE] Pair tracker built: 0 unique pairs (empty corpus)\n";
        return;
    }
    uint32_t T     = std::max(1u, std::min((uint32_t)n, num_threads_));
    size_t   shard = (n + T - 1) / T;

    std::vector<std::unordered_map<SymbolPair, int64_t, PairHash>> local(T);

    for (uint32_t t = 0; t < T; ++t) {
        size_t s = t * shard;
        size_t e = std::min(s + shard, n);
        pool_->submit([&, t, s, e]() {
            auto& lc = local[t];
            for (size_t i = s; i < e; ++i) {
                const auto& seq  = word_tokens_[i];
                int64_t     freq = (int64_t)word_freqs_[i];
                for (size_t j = 0; j + 1 < seq.size(); ++j)
                    lc[{seq[j], seq[j+1]}] += freq;
            }
        });
    }
    pool_->wait_all();

    // Merge into tracker_
    std::unordered_map<SymbolPair, int64_t, PairHash> merged;
    merged.reserve(1 << 22);
    for (auto& lc : local)
        for (auto& [p, c] : lc)
            merged[p] += c;

    for (auto& [p, c] : merged) {
        uint32_t thresh = pair_min_freq(p.first, p.second);
        if (c >= (int64_t)thresh)
            tracker_.insert_or_add(p, c);
    }

    std::cout << "[BPE] Pair tracker built: " << tracker_.size() << " unique pairs\n";
}

// ---------------------------------------------------------------------------
// Build inverted index: token_id -> unique list of word indices containing it.
// ---------------------------------------------------------------------------
void BPETrainer::build_word_index() {
    word_index_.clear();
    word_index_.resize(std::max<size_t>(target_vocab_, id_to_token_.size()));
    std::vector<TokenID> uniq;
    for (size_t wi = 0; wi < word_tokens_.size(); ++wi) {
        const auto& seq = word_tokens_[wi];
        if (seq.empty()) continue;
        uniq.assign(seq.begin(), seq.end());
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        for (TokenID tid : uniq) {
            if (tid >= word_index_.size()) word_index_.resize((size_t)tid + 1);
            word_index_[tid].push_back(wi);
        }
    }
}

// ---------------------------------------------------------------------------
// Exact atomic merge + pair-count delta update using word_index_ inverted index.
// - Touches ONLY words indexed under pair.first (no full-corpus scan)
// - Subtracts ALL old adjacent pairs and adds ALL new adjacent pairs per
//   affected word BEFORE committing seq (zero ghost pairs, exact overlap math)
// - Aggregates all thread-local deltas BEFORE threshold comparison (deterministic)
// ---------------------------------------------------------------------------
void BPETrainer::apply_merge_and_update(const SymbolPair& pair, TokenID new_id) {
    if (new_id >= word_index_.size()) word_index_.resize((size_t)new_id + 1);
    if (pair.first >= word_index_.size()) {
        tracker_.pop_pair(pair);
        return;
    }

    const auto& candidates = word_index_[pair.first];
    if (candidates.empty()) {
        tracker_.pop_pair(pair);
        return;
    }

    size_t n = candidates.size();
    uint32_t T = std::max(1u, std::min((uint32_t)n, num_threads_));
    size_t shard = (n + T - 1) / T;

    std::vector<std::unordered_map<SymbolPair, int64_t, PairHash>> local_delta(T);
    std::vector<std::vector<size_t>> local_new_postings(T);

    for (uint32_t t = 0; t < T; ++t) {
        size_t s = t * shard;
        size_t e = std::min(s + shard, n);
        pool_->submit([&, t, s, e]() {
            auto& ld = local_delta[t];
            auto& lp = local_new_postings[t];
            std::vector<TokenID> new_seq;
            for (size_t ci = s; ci < e; ++ci) {
                size_t wi = candidates[ci];
                auto& seq = word_tokens_[wi];
                if (seq.size() < 2) continue;

                // Quick scan: skip words that don't actually contain (pair.first, pair.second)
                bool has_pair = false;
                for (size_t j = 0; j + 1 < seq.size(); ++j) {
                    if (seq[j] == pair.first && seq[j + 1] == pair.second) {
                        has_pair = true;
                        break;
                    }
                }
                if (!has_pair) continue;

                int64_t freq = (int64_t)word_freqs_[wi];
                for (size_t j = 0; j + 1 < seq.size(); ++j) {
                    ld[{seq[j], seq[j + 1]}] -= freq;
                }

                new_seq.clear();
                new_seq.reserve(seq.size());
                for (size_t j = 0; j < seq.size(); ) {
                    if (j + 1 < seq.size() &&
                        seq[j] == pair.first && seq[j + 1] == pair.second) {
                        new_seq.push_back(new_id);
                        j += 2;
                    } else {
                        new_seq.push_back(seq[j]);
                        ++j;
                    }
                }

                for (size_t j = 0; j + 1 < new_seq.size(); ++j) {
                    ld[{new_seq[j], new_seq[j + 1]}] += freq;
                }
                seq.swap(new_seq);
                lp.push_back(wi);
            }
        });
    }
    pool_->wait_all();

    // Update inverted index for new_id (every wi in candidates is unique)
    auto& new_post = word_index_[new_id];
    for (auto& lp : local_new_postings)
        new_post.insert(new_post.end(), lp.begin(), lp.end());

    // Aggregate ALL thread-local deltas first for determinism across --threads
    std::unordered_map<SymbolPair, int64_t, PairHash> merged_delta;
    for (auto& ld : local_delta)
        for (auto& [p, d] : ld)
            merged_delta[p] += d;

    tracker_.pop_pair(pair);
    for (auto& [p, delta] : merged_delta) {
        if (delta == 0 || p == pair) continue;
        int64_t current   = (int64_t)tracker_.count(p);
        int64_t new_count = current + delta;
        uint32_t thresh   = pair_min_freq(p.first, p.second);
        if (new_count >= (int64_t)thresh) {
            tracker_.insert_or_add(p, new_count - current);
        } else if (current > 0) {
            tracker_.insert_or_add(p, -current);
        }
    }
}

// Legacy helpers kept for API compatibility (delegated safely).
std::vector<size_t> BPETrainer::apply_merge(const SymbolPair& pair, TokenID new_id) {
    std::vector<size_t> affected;
    size_t n = word_tokens_.size();
    if (n == 0) return affected;
    uint32_t T = std::max(1u, std::min((uint32_t)n, num_threads_));
    size_t shard = (n + T - 1) / T;
    std::vector<std::vector<size_t>> local_affected(T);
    for (uint32_t t = 0; t < T; ++t) {
        size_t s = t * shard;
        size_t e = std::min(s + shard, n);
        pool_->submit([&, t, s, e]() {
            auto& la = local_affected[t];
            for (size_t i = s; i < e; ++i) {
                auto& seq = word_tokens_[i];
                bool changed = false;
                std::vector<TokenID> new_seq;
                new_seq.reserve(seq.size());
                for (size_t j = 0; j < seq.size(); ) {
                    if (j + 1 < seq.size() &&
                        seq[j]   == pair.first &&
                        seq[j+1] == pair.second) {
                        new_seq.push_back(new_id);
                        j += 2;
                        changed = true;
                    } else {
                        new_seq.push_back(seq[j]);
                        ++j;
                    }
                }
                if (changed) {
                    seq = std::move(new_seq);
                    la.push_back(i);
                }
            }
        });
    }
    pool_->wait_all();
    for (auto& la : local_affected)
        affected.insert(affected.end(), la.begin(), la.end());
    return affected;
}

void BPETrainer::update_pair_counts(const SymbolPair& merged_pair,
                                    TokenID            new_id,
                                    const std::vector<size_t>& affected_words)
{
    uint32_t T = std::min((uint32_t)affected_words.size(), num_threads_);
    if (T == 0) return;
    size_t shard = (affected_words.size() + T - 1) / T;

    std::vector<std::unordered_map<SymbolPair, int64_t, PairHash>> local_delta(T);

    for (uint32_t t = 0; t < T; ++t) {
        size_t s = t * shard;
        size_t e = std::min(s + shard, affected_words.size());
        pool_->submit([&, t, s, e]() {
            auto& ld = local_delta[t];
            for (size_t ai = s; ai < e; ++ai) {
                size_t  wi   = affected_words[ai];
                int64_t freq = (int64_t)word_freqs_[wi];
                const auto& seq = word_tokens_[wi];
                for (size_t j = 0; j + 1 < seq.size(); ++j) {
                    SymbolPair p{seq[j], seq[j+1]};
                    if (p.first == new_id || p.second == new_id)
                        ld[p] += freq;
                }
            }
        });
    }
    pool_->wait_all();

    tracker_.pop_pair(merged_pair);
    std::unordered_map<SymbolPair, int64_t, PairHash> merged_delta;
    for (auto& ld : local_delta)
        for (auto& [p, d] : ld)
            merged_delta[p] += d;

    for (auto& [p, delta] : merged_delta) {
        int64_t current = (int64_t)tracker_.count(p);
        int64_t new_count = current + delta;
        uint32_t thresh = pair_min_freq(p.first, p.second);
        if (new_count >= (int64_t)thresh) {
            tracker_.insert_or_add(p, delta);
        } else if (current > 0) {
            tracker_.insert_or_add(p, -current);
        }
    }
}

// ---------------------------------------------------------------------------
// Progress bar renderer
// ---------------------------------------------------------------------------
void BPETrainer::render_progress(size_t step, size_t total, uint64_t freq,
                                  const std::string& left, const std::string& right,
                                  double merges_per_sec) const
{
    const int BAR_WIDTH = 40;
    float pct = (total > 0) ? (float)step / (float)total : 0.0f;
    int filled = (int)(pct * BAR_WIDTH);

    double remaining_secs = (merges_per_sec > 0) ?
        (double)(total - step) / merges_per_sec : 0.0;

    // \r to overwrite same line
    std::cout << "\r[BPE] [";
    for (int i = 0; i < BAR_WIDTH; ++i)
        std::cout << (i < filled ? '=' : '.');
    std::cout << "] ";
    std::cout << step << "/" << total;
    std::cout << " (" << std::fixed << std::setprecision(1) << (pct * 100.0f) << "%)";
    std::cout << "  freq=" << freq;
    std::cout << "  " << std::setprecision(0) << merges_per_sec << "m/s";

    int eta_m = (int)(remaining_secs / 60);
    int eta_s = (int)remaining_secs % 60;
    std::cout << "  ETA " << eta_m << "m" << eta_s << "s";
    std::cout << "  '" << left << "'+'" << right << "'";
    std::cout << "        ";  // clear tail of previous longer line
    std::cout << std::flush;
}

// ---------------------------------------------------------------------------
// Train — main merge loop with pause/resume and checkpoint
// ---------------------------------------------------------------------------
void BPETrainer::train() {
    const bool resumed = (!word_tokens_.empty() && merge_step_ > 0 &&
                          word_tokens_.size() == word_freqs_.size());

    if (resumed) {
        std::cout << "[BPE] Resuming from checkpoint ("
                  << word_tokens_.size() << " words, vocab=" << id_to_token_.size()
                  << ", merge_step=" << merge_step_ << ")\n";
        word_freq_.clear();
    } else {
        // Convert word_freq_ to parallel arrays
        words_.clear();
        word_freqs_.clear();
        words_.reserve(word_freq_.size());
        word_freqs_.reserve(word_freq_.size());

        for (auto& [w, f] : word_freq_) {
            if (f < min_frequency_) continue;
            words_.push_back(w);
            word_freqs_.push_back(f);
        }
        word_freq_.clear();

        std::cout << "[BPE] Unique words (>= " << min_frequency_ << "): "
                  << words_.size() << "\n";

        word_tokens_.clear();
        word_tokens_.resize(words_.size());
        for (size_t i = 0; i < words_.size(); ++i) {
            const std::string& w = words_[i];
            auto& seq = word_tokens_[i];
            size_t pos = 0;
            while (pos < w.size()) {
                bool found = false;
                for (int len = std::min((int)(w.size() - pos), 4); len >= 1; --len) {
                    auto it = token_to_id_.find(std::string_view(w).substr(pos, len));
                    if (it != token_to_id_.end()) {
                        seq.push_back(it->second);
                        pos += len;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    seq.push_back(token_to_id_.at(std::string_view(BYTE_ENCODER[(uint8_t)w[pos]])));
                    ++pos;
                }
            }
        }
    }

    if (id_to_token_.size() >= target_vocab_) {
        std::cout << "[BPE] Already at target vocab (" << id_to_token_.size()
                  << " >= " << target_vocab_ << "); nothing to do.\n";
        return;
    }

    size_t remaining_needed = target_vocab_ - id_to_token_.size();
    std::cout << "[BPE] Need " << remaining_needed << " more merges | "
              << "words=" << word_tokens_.size() << "\n";

    // Pre-allocate to prevent reallocation (string_view keys depend on stable addresses)
    id_to_token_.reserve(target_vocab_);

    // Rebuild token_to_id_ after reserve — reserve may have reallocated id_to_token_,
    // invalidating all string_view pointers stored as keys in the map.
    token_to_id_.clear();
    for (size_t i = 0; i < id_to_token_.size(); ++i) {
        token_to_id_[id_to_token_[i]] = (TokenID)i;
    }

    // Build inverted index (always needed for fast O(|candidates|) merges)
    std::cout << "[BPE] Building inverted word index...\n" << std::flush;
    build_word_index();

    // Build initial pair counts ONLY on fresh start (or if resumed tracker is empty)
    if (!resumed || tracker_.empty()) {
        std::cout << "[BPE] Building initial pair counts (parallel)...\n" << std::flush;
        build_pair_counts_parallel();
    } else {
        std::cout << "[BPE] Using restored pair tracker (" << tracker_.size() << " pairs)\n" << std::flush;
    }

    // ── Apply seed merges first (forced, regardless of frequency) ──────────
    if (!seed_merges_.empty() && !resumed) {
        std::cout << "[BPE] Applying " << seed_merges_.size() << " seed merges...\n" << std::flush;
        size_t applied = 0;
        size_t skipped = 0;
        for (const auto& [left_str, right_str] : seed_merges_) {
            auto it_l = token_to_id_.find(left_str);
            auto it_r = token_to_id_.find(right_str);
            if (it_l == token_to_id_.end() || it_r == token_to_id_.end()) {
                ++skipped;
                continue;
            }
            TokenID left_id  = it_l->second;
            TokenID right_id = it_r->second;
            SymbolPair pair{left_id, right_id};

            if (merge_lookup_.count(pair)) {
                ++skipped;
                continue;
            }

            std::string merged = left_str + right_str;
            if (token_to_id_.find(merged) != token_to_id_.end()) {
                ++skipped;
                continue;
            }

            TokenID new_id = (TokenID)id_to_token_.size();
            if (new_id >= target_vocab_) {
                std::cout << "[BPE] Seed merge budget exhausted at " << applied << " merges.\n";
                break;
            }
            id_to_token_.push_back(merged);
            token_to_id_[id_to_token_.back()] = new_id;
            merge_lookup_[pair] = new_id;
            merges_.push_back({pair, new_id, 0}); // freq=0 means forced

            apply_merge_and_update(pair, new_id);

            ++applied;
            merge_step_++;

            if (applied % 500 == 0) {
                std::cout << "  [SEED] " << applied << "/" << seed_merges_.size()
                          << " applied (" << skipped << " skipped)\n" << std::flush;
            }
        }
        std::cout << "[BPE] Seed merges done: " << applied << " applied, "
                  << skipped << " skipped. Vocab now: " << id_to_token_.size() << "\n";
    }
    // ── End seed merges ────────────────────────────────────────────────────

    size_t total_target_merges = (target_vocab_ > 272) ? (size_t)(target_vocab_ - 272) : 0;
    size_t remaining_merges = (target_vocab_ > id_to_token_.size()) ? (target_vocab_ - id_to_token_.size()) : 0;
    std::cout << "[BPE] Remaining frequency-based merges: " << remaining_merges << "\n";

    auto t0 = std::chrono::steady_clock::now();
    size_t merges_this_run = 0;

    std::cout << "[BPE] Starting merge loop...\n" << std::flush;

    while (id_to_token_.size() < target_vocab_ && !stopped_.load()) {
        // --- Pause check ---
        {
            std::unique_lock<std::mutex> lk(pause_mtx_);
            if (paused_.load()) {
                std::cout << "\n[BPE] ⏸  PAUSED at merge " << merge_step_
                          << " — call resume() to continue.\n" << std::flush;
                pause_cv_.wait(lk, [this]{ return !paused_.load() || stopped_.load(); });
                if (stopped_.load()) break;
                std::cout << "[BPE] ▶  RESUMED\n" << std::flush;
                t0 = std::chrono::steady_clock::now();
                merges_this_run = 0;
            }
        }

        // --- Find best pair (O(log P) with PairTracker) ---
        auto [best_pair, best_freq] = tracker_.peek_best();
        if (best_freq == 0) {
            std::cout << "\n[BPE] Stopping: pair tracker exhausted\n";
            break;
        }
        {
            uint32_t stop_thresh = pair_min_freq(best_pair.first, best_pair.second);
            if (best_freq < stop_thresh) {
                std::cout << "\n[BPE] Stopping: best freq=" << best_freq
                          << " < threshold=" << stop_thresh << "\n";
                break;
            }
        }

        // --- Guard against invalid / duplicate merged tokens ---
        if (best_pair.first >= id_to_token_.size() || best_pair.second >= id_to_token_.size()) {
            tracker_.pop_best();
            continue;
        }
        const std::string& left  = id_to_token_[best_pair.first];
        const std::string& right = id_to_token_[best_pair.second];
        std::string merged = left + right;
        if (merge_lookup_.count(best_pair) || token_to_id_.find(merged) != token_to_id_.end()) {
            tracker_.pop_best();
            continue;
        }

        TokenID new_id = (TokenID)id_to_token_.size();
        id_to_token_.push_back(std::move(merged));
        token_to_id_[id_to_token_.back()] = new_id;
        merge_lookup_[best_pair] = new_id;
        merges_.push_back({best_pair, new_id, best_freq});

        // --- Apply merge + exact delta update via inverted index ---
        apply_merge_and_update(best_pair, new_id);

        merge_step_++;
        merges_this_run++;

        // --- Progress bar (every PROGRESS_INTERVAL) ---
        if (merge_step_ % PROGRESS_INTERVAL == 0 || merges_this_run == 1) {
            auto now  = std::chrono::steady_clock::now();
            double elapsed = std::chrono::duration<double>(now - t0).count();
            double rate    = (elapsed > 0) ? (double)merges_this_run / elapsed : 0;
            render_progress(merge_step_, total_target_merges, best_freq,
                            id_to_token_[best_pair.first], id_to_token_[best_pair.second], rate);
        }

        // --- Checkpoint ---
        if (merge_step_ % CHECKPOINT_INTERVAL == 0) {
            std::cout << "\n[BPE] Auto-checkpoint at merge " << merge_step_ << "...\n";
            save_checkpoint(ckpt_path_);
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    double secs = std::chrono::duration<double>(t1 - t0).count();
    std::cout << "\n[BPE] Training complete: " << merges_.size() << " merges, "
              << id_to_token_.size() << " vocab, "
              << std::fixed << std::setprecision(1) << secs << "s\n";
}

// ---------------------------------------------------------------------------
// Load seed merges — forced merges applied at the start of training
// ---------------------------------------------------------------------------
bool BPETrainer::load_seed_merges(const std::string& path) {
    std::ifstream f(path);
    if (!f.is_open()) {
        std::cerr << "[SEED] Cannot open: " << path << "\n";
        return false;
    }

    seed_merges_.clear();
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        // Only the "#version:" header is a comment; '#' is a real BPE token.
        if (line.empty() || line.rfind("#version:", 0) == 0) continue;
        // Parse "left right" format
        auto sp = line.find(' ');
        if (sp == std::string::npos) continue;
        std::string left  = line.substr(0, sp);
        std::string right = line.substr(sp + 1);
        if (left.empty() || right.empty()) continue;
        seed_merges_.emplace_back(left, right);
    }

    std::cout << "[SEED] Loaded " << seed_merges_.size() << " forced merges from " << path << "\n";
    return !seed_merges_.empty();
}

// ---------------------------------------------------------------------------
// Pause / Resume
// ---------------------------------------------------------------------------
void BPETrainer::pause() {
    paused_.store(true);
}

void BPETrainer::resume() {
    {
        std::unique_lock<std::mutex> lk(pause_mtx_);
        paused_.store(false);
    }
    pause_cv_.notify_all();
}

// ---------------------------------------------------------------------------
// Checkpoint save/load
// ---------------------------------------------------------------------------
void BPETrainer::save_checkpoint(const std::string& path) const {
    // train() auto-checkpoints every 500 merges; without this the whole run
    // aborts there if the parent directory does not already exist.
    std::error_code ec;
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::ofstream os(path, std::ios::binary);
    if (!os) throw std::runtime_error("[BPE] Cannot write checkpoint: " + path);

    // Magic
    const uint32_t MAGIC = 0xDEC0DE11;
    os.write((const char*)&MAGIC, sizeof(MAGIC));

    // merge_step
    uint64_t step = merge_step_;
    os.write((const char*)&step, sizeof(step));

    // vocab size
    uint64_t vsz = id_to_token_.size();
    os.write((const char*)&vsz, sizeof(vsz));
    for (const auto& tok : id_to_token_) {
        uint32_t len = (uint32_t)tok.size();
        os.write((const char*)&len, sizeof(len));
        os.write(tok.data(), len);
    }

    // merges
    uint64_t msz = merges_.size();
    os.write((const char*)&msz, sizeof(msz));
    for (const auto& m : merges_) {
        os.write((const char*)&m.pair.first,  sizeof(m.pair.first));
        os.write((const char*)&m.pair.second, sizeof(m.pair.second));
        os.write((const char*)&m.result,      sizeof(m.result));
        os.write((const char*)&m.frequency,   sizeof(m.frequency));
    }

    // word_tokens_
    uint64_t wsz = word_tokens_.size();
    os.write((const char*)&wsz, sizeof(wsz));
    for (const auto& seq : word_tokens_) {
        uint32_t seqsz = (uint32_t)seq.size();
        os.write((const char*)&seqsz, sizeof(seqsz));
        os.write((const char*)seq.data(), seqsz * sizeof(TokenID));
    }

    // word_freqs_
    os.write((const char*)word_freqs_.data(), word_freqs_.size() * sizeof(uint64_t));

    // pair tracker
    tracker_.save(os);

    std::cout << "[BPE] Checkpoint saved: " << path
              << " (merge=" << step << ")\n";
}

bool BPETrainer::load_checkpoint(const std::string& path) {
    std::ifstream is(path, std::ios::binary);
    if (!is) return false;

    uint32_t magic = 0;
    if (!is.read((char*)&magic, sizeof(magic)) || magic != 0xDEC0DE11) {
        std::cerr << "[BPE] Invalid checkpoint magic\n";
        return false;
    }

    uint64_t step = 0, vsz = 0;
    if (!is.read((char*)&step, sizeof(step)) || !is.read((char*)&vsz, sizeof(vsz)) ||
        vsz > 10000000ULL) {
        std::cerr << "[BPE] Corrupted checkpoint header\n";
        return false;
    }
    merge_step_ = (size_t)step;

    id_to_token_.clear();
    id_to_token_.reserve(std::max<size_t>((size_t)vsz, target_vocab_));
    id_to_token_.resize((size_t)vsz);
    token_to_id_.clear();
    for (uint64_t i = 0; i < vsz; ++i) {
        uint32_t len = 0;
        if (!is.read((char*)&len, sizeof(len)) || len > 1000000u) return false;
        id_to_token_[i].resize(len);
        if (len > 0 && !is.read(id_to_token_[i].data(), len)) return false;
        token_to_id_[id_to_token_[i]] = (TokenID)i;
    }

    uint64_t msz = 0;
    if (!is.read((char*)&msz, sizeof(msz)) || msz > 10000000ULL) return false;
    merges_.resize((size_t)msz);
    merge_lookup_.clear();
    for (auto& m : merges_) {
        if (!is.read((char*)&m.pair.first,  sizeof(m.pair.first)) ||
            !is.read((char*)&m.pair.second, sizeof(m.pair.second)) ||
            !is.read((char*)&m.result,      sizeof(m.result)) ||
            !is.read((char*)&m.frequency,   sizeof(m.frequency))) return false;
        merge_lookup_[m.pair] = m.result;
    }

    uint64_t wsz = 0;
    if (!is.read((char*)&wsz, sizeof(wsz)) || wsz > 500000000ULL) return false;
    word_tokens_.resize((size_t)wsz);
    for (auto& seq : word_tokens_) {
        uint32_t seqsz = 0;
        if (!is.read((char*)&seqsz, sizeof(seqsz)) || seqsz > 1000000u) return false;
        seq.resize(seqsz);
        if (seqsz > 0 && !is.read((char*)seq.data(), seqsz * sizeof(TokenID))) return false;
    }

    word_freqs_.resize((size_t)wsz);
    if (wsz > 0 && !is.read((char*)word_freqs_.data(), wsz * sizeof(uint64_t))) return false;

    tracker_.load(is);

    std::cout << "[BPE] Checkpoint loaded: " << path
              << " (merge=" << merge_step_ << "/"
              << (target_vocab_ > 272 ? (target_vocab_ - 272) : 0) << ")\n";
    return true;
}

// ---------------------------------------------------------------------------
// Save vocab + merges
// ---------------------------------------------------------------------------
void BPETrainer::save(const std::string& vocab_path,
                       const std::string& merges_path) const {
    {
        std::ofstream f(vocab_path);
        if (!f) throw std::runtime_error("Cannot write: " + vocab_path);
        for (const auto& tok : id_to_token_) f << tok << "\n";
        std::cout << "[BPE] Vocab saved: " << vocab_path
                  << " (" << id_to_token_.size() << " tokens)\n";
    }
    {
        std::ofstream f(merges_path);
        if (!f) throw std::runtime_error("Cannot write: " + merges_path);
        f << "#version: 0.4 6lang-optimized\n";
        for (const auto& rule : merges_)
            f << id_to_token_[rule.pair.first] << " "
              << id_to_token_[rule.pair.second] << "\n";
        std::cout << "[BPE] Merges saved: " << merges_path
                  << " (" << merges_.size() << " rules)\n";
    }
}

// ---------------------------------------------------------------------------
// Load
// ---------------------------------------------------------------------------
void BPETrainer::load(const std::string& vocab_path,
                       const std::string& merges_path) {
    {
        std::ifstream f(vocab_path);
        if (!f) throw std::runtime_error("[BPE] Cannot open vocab: " + vocab_path);
        token_to_id_.clear(); id_to_token_.clear();
        std::string line;
        id_to_token_.reserve(100000);  // prevent reallocation (string_view key stability)
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            id_to_token_.push_back(std::move(line));
        }
        for (size_t i = 0; i < id_to_token_.size(); ++i) {
            token_to_id_[id_to_token_[i]] = (TokenID)i;
        }
        std::cout << "[BPE] Vocab loaded: " << id_to_token_.size() << " tokens\n";
    }
    {
        std::ifstream f(merges_path);
        if (!f) throw std::runtime_error("[BPE] Cannot open merges: " + merges_path);
        merges_.clear(); merge_lookup_.clear();
        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            // Only the "#version:" header is a comment. '#' is a real token:
            // vocab_7 carries 27 merges that start with it ("#!", "#!/usr/bin/",
            // "##" through "################################", and several CJK
            // comment markers). Skipping every '#' line drops them all.
            if (line.empty() || line.rfind("#version:", 0) == 0) continue;
            auto sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string left = line.substr(0, sp), right = line.substr(sp + 1);
            std::string merged = left + right;
            auto il = token_to_id_.find(left),  ir = token_to_id_.find(right);
            auto im = token_to_id_.find(merged);
            if (il == token_to_id_.end() || ir == token_to_id_.end() ||
                im == token_to_id_.end()) continue;
            SymbolPair p{il->second, ir->second};
            merges_.push_back({p, im->second, 0});
            merge_lookup_[p] = im->second;
        }
        std::cout << "[BPE] Merges loaded: " << merges_.size() << " rules\n";
    }
}

// ---------------------------------------------------------------------------
// Binary save/load (BP2\0 format — MLX compatible, matches bpe_tokenizer_v2)
// Format: magic[4] | vocab_size(i32) | for each: len(i32)+data | merges_count(i32) | for each: left(i32)+right(i32)
// ---------------------------------------------------------------------------
static void write_i32(std::ostream& os, int32_t v) {
    os.write(reinterpret_cast<const char*>(&v), sizeof(v));
}
static bool read_i32_checked(std::istream& is, int32_t& v) {
    v = 0;
    return static_cast<bool>(is.read(reinterpret_cast<char*>(&v), sizeof(v)));
}

void BPETrainer::save_binary(const std::string& path) const {
    std::error_code ec;
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[BPE] Cannot write binary: " + path);

    // Magic: "BP2\0"
    f.write("BP2\0", 4);

    // Vocab size
    int32_t vs = (int32_t)id_to_token_.size();
    write_i32(f, vs);
    for (const auto& tok : id_to_token_) {
        int32_t len = (int32_t)tok.size();
        write_i32(f, len);
        f.write(tok.data(), len);
    }

    // Merges (ordered pairs, result/freq reconstructed on load)
    int32_t nm = (int32_t)merges_.size();
    write_i32(f, nm);
    for (const auto& m : merges_) {
        write_i32(f, (int32_t)m.pair.first);
        write_i32(f, (int32_t)m.pair.second);
    }

    std::cout << "[BPE] Binary saved: " << path
              << " (vocab=" << vs << " merges=" << nm << ")\n";
}

void BPETrainer::load_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[BPE] Cannot open binary: " + path);

    char magic[4] = {};
    if (!f.read(magic, 4) || std::string(magic, 3) != "BP2") {
        throw std::runtime_error("[BPE] Bad binary magic in " + path);
    }

    id_to_token_.clear(); token_to_id_.clear();
    merges_.clear(); merge_lookup_.clear();

    int32_t vs = 0;
    if (!read_i32_checked(f, vs) || vs < 0 || vs > 10000000) {
        throw std::runtime_error("[BPE] Invalid vocab_size in " + path);
    }
    id_to_token_.reserve((size_t)vs);
    token_to_id_.reserve((size_t)vs * 2 + 16);
    for (int32_t i = 0; i < vs; ++i) {
        int32_t len = 0;
        if (!read_i32_checked(f, len) || len < 0 || len > 1000000) {
            throw std::runtime_error("[BPE] Invalid token length in " + path);
        }
        std::string tok((size_t)len, '\0');
        if (len > 0 && !f.read(tok.data(), len)) {
            throw std::runtime_error("[BPE] Truncated token data in " + path);
        }
        id_to_token_.push_back(std::move(tok));
        token_to_id_[id_to_token_.back()] = (TokenID)i;
    }

    int32_t nm = 0;
    if (!read_i32_checked(f, nm) || nm < 0 || nm > 10000000) {
        throw std::runtime_error("[BPE] Invalid merge_count in " + path);
    }
    merges_.reserve((size_t)nm);
    merge_lookup_.reserve((size_t)nm * 2 + 16);
    for (int32_t i = 0; i < nm; ++i) {
        int32_t a = 0, b = 0;
        if (!read_i32_checked(f, a) || !read_i32_checked(f, b)) {
            throw std::runtime_error("[BPE] Truncated merge entry in " + path);
        }
        if (a < 0 || a >= vs || b < 0 || b >= vs) {
            throw std::runtime_error("[BPE] Out-of-range merge token ID in " + path);
        }
        SymbolPair p{(TokenID)a, (TokenID)b};
        std::string merged = id_to_token_[a] + id_to_token_[b];
        auto it = token_to_id_.find(merged);
        if (it != token_to_id_.end()) {
            merges_.push_back({p, it->second, 0});
            merge_lookup_[p] = it->second;
        }
    }

    std::cout << "[BPE] Binary loaded: " << path
              << " (vocab=" << vs << " merges=" << merges_.size() << ")\n";
}

// ---------------------------------------------------------------------------
// Shared chunk/word/segment encoder used by BOTH BPETrainer::encode and
// BPEEncoder::encode to guarantee 100% parity across training/eval/inference.
// ---------------------------------------------------------------------------
static constexpr size_t kMaxWordBytes = 512;

static std::vector<TokenID> encode_chunk_common(
    std::string_view word,
    const std::unordered_map<std::string_view, TokenID>& token_to_id,
    const std::unordered_map<SymbolPair, TokenID, PairHash>& merge_lookup)
{
    std::vector<TokenID> seq;
    size_t pos = 0;
    while (pos < word.size()) {
        bool found = false;
        for (int len = std::min((int)(word.size() - pos), 8); len >= 1; --len) {
            auto it = token_to_id.find(word.substr(pos, len));
            if (it != token_to_id.end()) {
                seq.push_back(it->second);
                pos += len;
                found = true;
                break;
            }
        }
        if (!found) ++pos;
    }
    bool changed = true;
    while (changed && seq.size() > 1) {
        changed = false;
        std::vector<TokenID> ns;
        for (size_t i = 0; i < seq.size(); ) {
            if (i + 1 < seq.size()) {
                auto it = merge_lookup.find({seq[i], seq[i + 1]});
                if (it != merge_lookup.end()) {
                    ns.push_back(it->second);
                    i += 2;
                    changed = true;
                    continue;
                }
            }
            ns.push_back(seq[i++]);
        }
        seq = std::move(ns);
    }
    return seq;
}

static std::vector<TokenID> encode_word_common(
    const std::string& word_in,
    const std::unordered_map<std::string_view, TokenID>& token_to_id,
    const std::unordered_map<SymbolPair, TokenID, PairHash>& merge_lookup)
{
    std::string_view word(word_in);
    if (word.size() <= kMaxWordBytes) {
        return encode_chunk_common(word, token_to_id, merge_lookup);
    }
    std::vector<TokenID> out;
    size_t pos = 0;
    while (pos < word.size()) {
        size_t take = std::min(kMaxWordBytes, word.size() - pos);
        if (pos + take < word.size()) {
            while (take > 1 &&
                   (static_cast<unsigned char>(word[pos + take]) & 0xC0) == 0x80)
                --take;
        }
        auto part = encode_chunk_common(word.substr(pos, take), token_to_id, merge_lookup);
        out.insert(out.end(), part.begin(), part.end());
        pos += take;
    }
    return out;
}

static std::vector<TokenID> encode_text_common(
    const std::string& text,
    bool add_bos,
    bool add_eos,
    const std::unordered_map<std::string_view, TokenID>& token_to_id,
    const std::unordered_map<SymbolPair, TokenID, PairHash>& merge_lookup)
{
    std::vector<TokenID> result;
    if (add_bos) {
        auto it = token_to_id.find(SpecialTokens::ENDOFTEXT);
        if (it != token_to_id.end()) result.push_back(it->second);
    }

    const char* p   = text.data();
    const char* end = p + text.size();

    while (p < end) {
        if (end - p >= 3 && p[0] == '<' && p[1] == '|') {
            const char* sp_end = nullptr;
            const char* scan_end = (end - p < 128) ? end : p + 128;
            for (const char* q = p + 2; q + 1 < scan_end; ++q) {
                if (q[0] == '|' && q[1] == '>') { sp_end = q + 2; break; }
            }
            if (sp_end) {
                std::string_view special(p, (size_t)(sp_end - p));
                auto it = token_to_id.find(special);
                if (it != token_to_id.end()) {
                    result.push_back(it->second);
                    p = sp_end;
                    continue;
                }
            }
        }

        const char* seg_start = p;
        if (end - p >= 2 && p[0] == '<' && p[1] == '|') p += 2;
        while (p < end) {
            if (end - p >= 2 && p[0] == '<' && p[1] == '|') break;
            ++p;
        }
        std::string_view segment(seg_start, (size_t)(p - seg_start));
        for (const auto& word : pretokenize_whitespace(segment)) {
            auto toks = encode_word_common(word, token_to_id, merge_lookup);
            result.insert(result.end(), toks.begin(), toks.end());
        }
    }

    if (add_eos) {
        auto it = token_to_id.find(SpecialTokens::END);
        if (it != token_to_id.end()) result.push_back(it->second);
    }
    return result;
}

// ---------------------------------------------------------------------------
// Encode (parity-locked with BPEEncoder::encode)
// ---------------------------------------------------------------------------
std::vector<TokenID> BPETrainer::encode(const std::string& text, bool add_special) const {
    return encode_text_common(text, add_special, false, token_to_id_, merge_lookup_);
}

// ---------------------------------------------------------------------------
// Decode
// ---------------------------------------------------------------------------
std::string BPETrainer::decode(const std::vector<TokenID>& ids) const {
    static auto byte_decoder = build_byte_decoder();
    std::string encoded;
    for (TokenID id : ids) {
        if (id >= id_to_token_.size()) continue;
        if (id < kNumSpecialTokens) continue;
        encoded += id_to_token_[id];
    }
    std::string result;
    size_t pos = 0;
    while (pos < encoded.size()) {
        bool found = false;
        for (int len = std::min((int)(encoded.size()-pos), 4); len >= 1; --len) {
            auto it = byte_decoder.find(encoded.substr(pos, len));
            if (it != byte_decoder.end()) {
                result += (char)it->second; pos += len; found = true; break;
            }
        }
        if (!found) { result += '?'; ++pos; }
    }
    return result;
}

// ---------------------------------------------------------------------------
// Validate
// ---------------------------------------------------------------------------
void BPETrainer::validate(const std::unordered_map<std::string, std::string>& tests) const {
    std::cout << "\n[BPE] Tokenization Validation:\n" << std::string(60, '-') << "\n";
    for (const auto& [lang, sentence] : tests) {
        auto tokens = encode(sentence);
        std::cout << "[" << lang << "] " << tokens.size() << " tokens | " << sentence << "\n";
        if (lang == "ko" && tokens.size() > 20)
            std::cout << "  ⚠ Korean token count > 20 — may be under-represented!\n";
        if (lang == "ja" && tokens.size() > 25)
            std::cout << "  ⚠ Japanese token count > 25 — check CJK coverage!\n";
    }
    std::cout << std::string(60, '-') << "\n";
}

uint32_t BPETrainer::token_to_id(const std::string& s) const {
    auto it = token_to_id_.find(s);
    return (it == token_to_id_.end()) ? UINT32_MAX : it->second;
}

// =============================================================================
// BPEEncoder (inference-only)
// =============================================================================

BPEEncoder::BPEEncoder(const std::string& vocab_path, const std::string& merges_path) {
    load_text(vocab_path, merges_path);
}

void BPEEncoder::load_text(const std::string& vocab_path, const std::string& merges_path) {
    id_to_token_.clear();
    token_to_id_.clear();
    merge_lookup_.clear();
    merges_ordered_.clear();

    {
        std::ifstream f(vocab_path);
        if (!f) throw std::runtime_error("Cannot open vocab: " + vocab_path);
        std::string line;
        id_to_token_.reserve(100000);
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            id_to_token_.push_back(std::move(line));
        }
        token_to_id_.reserve(id_to_token_.size() * 2 + 16);
        for (size_t i = 0; i < id_to_token_.size(); ++i) {
            token_to_id_[id_to_token_[i]] = (TokenID)i;
        }
    }
    {
        std::ifstream f(merges_path);
        if (!f) throw std::runtime_error("Cannot open merges: " + merges_path);
        std::string line;
        // Only the "#version:" banner is a comment. Treating every '#' line as a
        // comment silently drops real '#' merges ('#!', '##', etc.).
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            if (line.rfind("#version:", 0) == 0) continue;
            auto sp = line.find(' ');
            if (sp == std::string::npos) continue;
            std::string left = line.substr(0, sp), right = line.substr(sp + 1);
            auto il = token_to_id_.find(left), ir = token_to_id_.find(right);
            auto im = token_to_id_.find(left + right);
            if (il == token_to_id_.end() || ir == token_to_id_.end() ||
                im == token_to_id_.end()) continue;
            SymbolPair p{il->second, ir->second};
            merge_lookup_[p] = im->second;
            merges_ordered_.push_back({p, im->second});
        }
    }
    // stderr, not stdout: infer streams generated text on stdout and
    // run_eval() parses that stream.
    std::cerr << "[BPEEncoder] Loaded: " << id_to_token_.size() << " tokens, "
              << merges_ordered_.size() << " merges\n";
}

void BPEEncoder::save_binary(const std::string& path) const {
    std::error_code ec;
    auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent, ec);

    std::ofstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("[BPEEncoder] Cannot write binary: " + path);
    f.write("BP2\0", 4);
    int32_t vs = (int32_t)id_to_token_.size();
    write_i32(f, vs);
    for (const auto& tok : id_to_token_) {
        int32_t len = (int32_t)tok.size();
        write_i32(f, len);
        f.write(tok.data(), len);
    }
    int32_t nm = (int32_t)merges_ordered_.size();
    write_i32(f, nm);
    for (const auto& m : merges_ordered_) {
        write_i32(f, (int32_t)m.first.first);
        write_i32(f, (int32_t)m.first.second);
    }
    std::cout << "[BPEEncoder] Binary saved: " << path
              << " (vocab=" << vs << " merges=" << nm << ")\n";
}

bool BPEEncoder::load_binary(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    char magic[4] = {};
    if (!f.read(magic, 4) || std::string(magic, 3) != "BP2") return false;

    id_to_token_.clear(); token_to_id_.clear();
    merge_lookup_.clear(); merges_ordered_.clear();

    int32_t vs = 0;
    if (!read_i32_checked(f, vs) || vs < 0 || vs > 10000000) return false;
    id_to_token_.reserve((size_t)vs);
    token_to_id_.reserve((size_t)vs * 2 + 16);
    for (int32_t i = 0; i < vs; ++i) {
        int32_t len = 0;
        if (!read_i32_checked(f, len) || len < 0 || len > 1000000) return false;
        std::string tok((size_t)len, '\0');
        if (len > 0 && !f.read(tok.data(), len)) return false;
        id_to_token_.push_back(std::move(tok));
        token_to_id_[id_to_token_.back()] = (TokenID)i;
    }

    int32_t nm = 0;
    if (!read_i32_checked(f, nm) || nm < 0 || nm > 10000000) return false;
    merges_ordered_.reserve((size_t)nm);
    merge_lookup_.reserve((size_t)nm * 2 + 16);
    for (int32_t i = 0; i < nm; ++i) {
        int32_t a = 0, b = 0;
        if (!read_i32_checked(f, a) || !read_i32_checked(f, b)) return false;
        if (a < 0 || a >= vs || b < 0 || b >= vs) return false;
        SymbolPair p{(TokenID)a, (TokenID)b};
        std::string merged = id_to_token_[a] + id_to_token_[b];
        auto it = token_to_id_.find(merged);
        if (it != token_to_id_.end()) {
            merge_lookup_[p] = it->second;
            merges_ordered_.push_back({p, it->second});
        }
    }

    std::cerr << "[BPEEncoder] Binary loaded: " << path
              << " (vocab=" << vs << " merges=" << merges_ordered_.size() << ")\n";
    return true;
}

std::vector<std::string> BPEEncoder::pretokenize(const std::string& text) const {
    return pretokenize_whitespace(text);
}

std::vector<TokenID> BPEEncoder::encode_chunk(std::string_view word) const {
    return encode_chunk_common(word, token_to_id_, merge_lookup_);
}

std::vector<TokenID> BPEEncoder::encode_word(const std::string& word_in) const {
    return encode_word_common(word_in, token_to_id_, merge_lookup_);
}

std::vector<TokenID> BPEEncoder::encode(const std::string& text,
                                         bool add_bos, bool add_eos) const {
    return encode_text_common(text, add_bos, add_eos, token_to_id_, merge_lookup_);
}

std::string BPEEncoder::decode(const std::vector<TokenID>& ids, bool skip_special) const {
    static auto byte_decoder = build_byte_decoder();
    std::string encoded;
    for (TokenID id : ids) {
        if (id >= id_to_token_.size()) continue;
        if (skip_special && id < kNumSpecialTokens) continue;
        encoded += id_to_token_[id];
    }
    std::string result;
    size_t pos = 0;
    while (pos < encoded.size()) {
        bool found = false;
        for (int len = std::min((int)(encoded.size()-pos), 4); len >= 1; --len) {
            auto it = byte_decoder.find(encoded.substr(pos, len));
            if (it != byte_decoder.end()) {
                result += (char)it->second; pos += len; found = true; break;
            }
        }
        if (!found) ++pos;
    }
    return result;
}

TokenID BPEEncoder::special_id(const std::string& token) const {
    auto it = token_to_id_.find(token);
    return (it == token_to_id_.end()) ? UINT32_MAX : it->second;
}