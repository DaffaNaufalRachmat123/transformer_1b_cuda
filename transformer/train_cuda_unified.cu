// =============================================================================
// train_cuda_unified.cu — Unified Post-Training Engine: SFT / DPO / Phone / RL
//
// Single binary, stage selected via --stage flag:
//   --stage 2  = SFT   (Supervised Fine-Tuning)
//   --stage 3  = DPO   (Direct Preference Optimization — chosen + rejected)
//   --stage 4  = Phone (Phone Adapter)
//   --stage 5  = RL    (GRPO-lite with rule-based verifier)
//
// Architecture: runtime-selected via --arch_config (default Tier A 1.37B 6-lang:
// D=2048, L=26, QH=32, KVH=8, DH=64, FFN=5632, vocab 98304, SWA 3:1, QK-Norm)
// Precision: native BF16 (sm_80+) or FP16 (sm_75) via `act_t` / `cuda::kActDType`
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <csignal>
#include <random>

#include "cuda/cuda_tensor.h"
#include "cuda/cuda_context.h"
#include "cuda/cuda_ops.h"
#include "cuda/cuda_kernels.cuh"
#include "cuda/cuda_monitor.h"
#include "bpe/bpe_tokenizer.h"
#include "transformer/model_config.h"
#include "transformer/arch_runtime.h"
#include "transformer/safetensors.h"
#include "transformer/train_step.cuh"
#include "transformer/adamw_cuda.cuh"
#include "cuda/ce_embed_kernels.cuh"

#ifdef USE_DDP
#include "cuda/cuda_ddp.h"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

// ─── Architecture (runtime-configurable via --arch_config) ────────────────
// Defaults = Tier A 1.37B 6-lang (model_config.h). Must match --base_model.
static ModelConfig g_arch;
static std::string g_arch_config = "";  // empty = keep Tier A 1.37B defaults

static int   D_MODEL     = 2048;
static int   N_LAYERS    = 26;
static int   N_Q_HEADS   = 32;
static int   N_KV_HEADS  = 8;
static int   D_HEAD      = 64;
static int   FFN_DIM     = 5632;
static int   MODEL_VOCAB = 98304;
static int   MAX_SEQ_LEN       = 32768;
static float ROPE_THETA        = 500000.0f;
static float ROPE_THETA_GLOBAL = 500000.0f;
static float ROPE_THETA_LOCAL  = 10000.0f;
static int   SWA_WINDOW        = 2048;
static int   GLOBAL_ATTN_EVERY = 4;
static bool  QK_NORM           = true;

static void sync_arch() {
    D_MODEL           = (int)g_arch.d_model;
    N_LAYERS          = (int)g_arch.n_layers;
    N_Q_HEADS         = (int)g_arch.n_q_heads;
    N_KV_HEADS        = (int)g_arch.n_kv_heads;
    D_HEAD            = (int)g_arch.d_head;
    FFN_DIM           = (int)g_arch.ffn_dim;
    MODEL_VOCAB       = (int)g_arch.vocab_size;
    MAX_SEQ_LEN       = (int)g_arch.max_seq_len;
    ROPE_THETA_GLOBAL = g_arch.rope_theta_global;
    ROPE_THETA        = ROPE_THETA_GLOBAL;
    ROPE_THETA_LOCAL  = g_arch.rope_theta_local;
    SWA_WINDOW        = (int)g_arch.swa_window;
    GLOBAL_ATTN_EVERY = (int)g_arch.global_attn_every;
    QK_NORM           = g_arch.qk_norm;
}

// ─── CLI config ────────────────────────────────────────────────────────────
static int g_stage                     = 2;
static std::string g_sft_dir          = "sft_data/sft_mixed_enja";
static std::string g_dpo_dir          = "sft_data/dpo_ceiling_enja";
static std::string g_phone_dir        = "sft_data/phone";
static std::string g_checkpoint_dir   = "checkpoints";
static std::string g_base_model       = "checkpoints/ckpt_pretrain_final.safetensors";
static std::string g_ref_model        = "";
static std::string g_bpe_path         = "";
static std::string g_vocab_dir        = "vocab_10";
static int    g_max_steps             = -1;
static int    g_max_seq               = 1024;
static int    g_batch_size            = 4;
static int    g_epochs                = 2;
static float  g_lr                    = 2e-5f;
static float  g_dpo_beta             = 0.1f;
static float  g_dpo_max_margin       = 4.0f;
static int    g_log_every             = 10;
static int    g_save_every            = 200;
static int    g_warmup                = 100;
static float  g_grad_clip             = 1.0f;
static bool   g_use_ddp               = false;
static int    g_num_gpus              = 2;
static bool   g_resume                = false;
static bool   g_init_chat_tokens      = false;  // opt-in: copy BOS/EOS into untrained chat special tokens
static int    g_upload_every          = 0;      // 0 = disabled (fallback for all stages)
static int    g_sft_upload_every      = -1;     // -1 = use g_upload_every; >=0 overrides for SFT
static int    g_dpo_upload_every      = -1;     // -1 = use g_upload_every; >=0 overrides for DPO
static std::string g_upload_script    = "";     // path to upload_gdrive.py
static int    g_sft_ce_chunk          = 0;      // PLAN_05 Package C: SFT chunked CE rows (0=unchunked)
static bool   g_ddp_event_handoff     = false;  // PLAN_05 Package D: event-ordered compute<->NCCL handoff
static bool   g_dpo_ref_cache         = false;  // PLAN_05 Package F: bounded frozen DPO ref score cache (cap 128)
static bool   g_rl_gather_hidden      = false;  // PLAN_05 Package F: gather RL hidden rows before LM-head project

// ─── Shell quoting & hard-link snapshot helpers ────────────────────────────
static std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

static std::string make_stage_upload_snapshot(const std::string& ckpt_dir,
                                              const char* stage, int step) {
    std::string snap_dir = ckpt_dir + "/upload_snap_" + stage + "_s" + std::to_string(step);
    std::error_code ec;
    fs::remove_all(snap_dir, ec);
    ec.clear();
    fs::create_directories(snap_dir, ec);
    if (ec) return ckpt_dir;

    std::string ckpt_f  = std::string("ckpt_") + stage + ".safetensors";
    std::string final_f = std::string("ckpt_") + stage + "_final.safetensors";
    std::string opt_f   = std::string("ckpt_") + stage + "_optim.safetensors";
    std::string state_f = std::string("train_state_") + stage + ".txt";
    bool linked_any = false;
    for (const auto& fn : {ckpt_f, final_f, opt_f, state_f}) {
        fs::path src = fs::path(ckpt_dir) / fn;
        fs::path dst = fs::path(snap_dir) / fn;
        ec.clear();
        if (!fs::exists(src, ec) || ec) continue;
        fs::create_hard_link(src, dst, ec);
        if (ec) {
            ec.clear();
            fs::copy_file(src, dst, fs::copy_options::overwrite_existing, ec);
        }
        if (!ec) linked_any = true;
    }
    return linked_any ? snap_dir : ckpt_dir;
}

static volatile bool g_stop = false;
void sig_handler(int) { g_stop = true; }

// ─── RL (Stage 5) config ───────────────────────────────────────────────────
static std::string g_rl_dir        = "rl_data/ceiling_enja";
static int    g_rl_n_samples       = 6;      // N completions sampled per prompt
static int    g_rl_max_new         = 384;    // max new tokens per completion (covers p95 <|think|> + code/math)
static float  g_rl_beta            = 0.1f;   // KL penalty coefficient
static float  g_rl_temp            = 0.8f;   // sampling temperature
static int    g_rl_top_k           = 50;     // top-k sampling
static std::string g_verifier_cmd  = "python3 scripts/rl_verifier.py";
static std::string g_rl_workdir    = "rl_work";

// ─── Token IDs ─────────────────────────────────────────────────────────────
static int TOK_BOS = -1, TOK_EOS = -1, TOK_PAD = -1;
static int TOK_SYSTEM = -1, TOK_USER = -1, TOK_ASSISTANT = -1, TOK_END = -1;

// ─── Load model from safetensors (with strict shape/numel validation) ──────
std::vector<cuda::CudaTensor> load_model(const std::string& path) {
    std::vector<cuda::CudaTensor> params;
    SafeTensorsLoader loader(path);

    // Embedding
    cuda::CudaTensor embed({MODEL_VOCAB, D_MODEL}, cuda::kActDType);
    std::vector<act_t> buf((size_t)MODEL_VOCAB * (size_t)D_MODEL);
    loader.read_into_act("embed.weight", buf.data(), embed.numel());
    cudaMemcpy(embed.data, buf.data(), embed.nbytes, cudaMemcpyHostToDevice);
    params.push_back(std::move(embed));

    // Layers
    const char* names[ts::kLayerParams] = {
        "wq","wk","wv","wo","w1","w2","w3","rms_attn","rms_ffn","q_norm","k_norm"
    };
    for (int l = 0; l < N_LAYERS; l++) {
        std::string prefix = "layer." + std::to_string(l) + ".";
        int64_t shapes[][2] = {
            {D_MODEL, D_MODEL},              // wq
            {D_MODEL, N_KV_HEADS * D_HEAD},  // wk
            {D_MODEL, N_KV_HEADS * D_HEAD},  // wv
            {D_MODEL, D_MODEL},              // wo
            {D_MODEL, FFN_DIM},              // w1 (linear)
            {FFN_DIM, D_MODEL},              // w2 (down)
            {D_MODEL, FFN_DIM},              // w3 (SiLU)
            {D_MODEL, 0},                    // rms_attn (1D)
            {D_MODEL, 0},                    // rms_ffn (1D)
            {D_HEAD,  0},                    // q_norm (1D)
            {D_HEAD,  0},                    // k_norm (1D)
        };

        for (int n = 0; n < ts::kLayerParams; n++) {
            std::string tname = prefix + names[n] + ".weight";
            cuda::CudaTensor t;
            if (n >= 7) {  // RMS norms are 1D
                t = cuda::CudaTensor({shapes[n][0]}, cuda::kActDType);
            } else {
                t = cuda::CudaTensor({shapes[n][0], shapes[n][1]}, cuda::kActDType);
            }
            std::vector<act_t> pbuf(t.numel());
            if (n >= 9 && !loader.has_tensor(tname)) {
                for (auto& v : pbuf) v = float2act(1.0f);
            } else {
                loader.read_into_act(tname, pbuf.data(), t.numel());
            }
            cudaMemcpy(t.data, pbuf.data(), t.nbytes, cudaMemcpyHostToDevice);
            params.push_back(std::move(t));
        }
    }

    // Final RMS
    cuda::CudaTensor frms({(int64_t)D_MODEL}, cuda::kActDType);
    std::vector<act_t> frms_buf(D_MODEL);
    loader.read_into_act("final_rms.weight", frms_buf.data(), frms.numel());
    cudaMemcpy(frms.data, frms_buf.data(), frms.nbytes, cudaMemcpyHostToDevice);
    params.push_back(std::move(frms));

    printf("[MODEL] Loaded %zu params (%s) from %s\n",
           params.size(), ACT_DTYPE_NAME, path.c_str());
    return params;
}

// ─── RFC-8259 top-level JSON string-field parser (\uXXXX + UTF-16 surrogates) ─
static void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out += static_cast<char>(cp);
    } else if (cp <= 0x7FFu) {
        out += static_cast<char>(0xC0u | (cp >> 6));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0xFFFFu) {
        out += static_cast<char>(0xE0u | (cp >> 12));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    } else if (cp <= 0x10FFFFu) {
        out += static_cast<char>(0xF0u | (cp >> 18));
        out += static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu));
        out += static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu));
        out += static_cast<char>(0x80u | (cp & 0x3Fu));
    }
}

static int parse_hex4(const char* p, const char* end) {
    if (end - p < 4) return -1;
    int v = 0;
    for (int i = 0; i < 4; i++) {
        char c = p[i];
        int d = -1;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10 + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10 + (c - 'A');
        else return -1;
        v = (v << 4) | d;
    }
    return v;
}

static bool json_parse_string_at(const char*& p, const char* end, std::string& out) {
    if (p >= end || *p != '"') return false;
    ++p;
    out.clear();
    while (p < end && *p != '"') {
        if (*p == '\\') {
            ++p;
            if (p >= end) return false;
            char esc = *p++;
            switch (esc) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'b':  out += '\b'; break;
                case 'f':  out += '\f'; break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                case 'u': {
                    int u1 = parse_hex4(p, end);
                    if (u1 < 0) return false;
                    p += 4;
                    uint32_t cp = (uint32_t)u1;
                    // Decode UTF-16 surrogate pair (\uD800..\uDBFF followed by \uDC00..\uDFFF)
                    if (cp >= 0xD800u && cp <= 0xDBFFu &&
                        (end - p) >= 6 && p[0] == '\\' && p[1] == 'u') {
                        int u2 = parse_hex4(p + 2, end);
                        if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                            p += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | ((uint32_t)u2 - 0xDC00u));
                        }
                    }
                    append_utf8_codepoint(out, cp);
                    break;
                }
                default:
                    out += '\\';
                    out += esc;
                    break;
            }
        } else {
            out += *p++;
        }
    }
    if (p >= end || *p != '"') return false;
    ++p;
    return true;
}

static void json_skip_ws(const char*& p, const char* end) {
    while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
}

static bool json_skip_value(const char*& p, const char* end, int depth = 0) {
    if (depth > 32) return false;
    json_skip_ws(p, end);
    if (p >= end) return false;
    if (*p == '"') {
        std::string dummy;
        return json_parse_string_at(p, end, dummy);
    }
    if (*p == '{') {
        ++p;
        json_skip_ws(p, end);
        if (p < end && *p == '}') { ++p; return true; }
        while (p < end) {
            std::string dummy;
            json_skip_ws(p, end);
            if (!json_parse_string_at(p, end, dummy)) return false;
            json_skip_ws(p, end);
            if (p >= end || *p != ':') return false;
            ++p;
            if (!json_skip_value(p, end, depth + 1)) return false;
            json_skip_ws(p, end);
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == '}') { ++p; return true; }
            return false;
        }
        return false;
    }
    if (*p == '[') {
        ++p;
        json_skip_ws(p, end);
        if (p < end && *p == ']') { ++p; return true; }
        while (p < end) {
            if (!json_skip_value(p, end, depth + 1)) return false;
            json_skip_ws(p, end);
            if (p < end && *p == ',') { ++p; continue; }
            if (p < end && *p == ']') { ++p; return true; }
            return false;
        }
        return false;
    }
    // Primitive (number, true, false, null)
    const char* start = p;
    while (p < end && *p != ',' && *p != '}' && *p != ']' &&
           *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') ++p;
    return p > start;
}

static std::unordered_map<std::string, std::string> parse_json_top_level_strings(const std::string& line) {
    std::unordered_map<std::string, std::string> fields;
    const char* p = line.data();
    const char* end = p + line.size();
    json_skip_ws(p, end);
    if (p >= end || *p != '{') return fields;
    ++p;
    while (p < end) {
        json_skip_ws(p, end);
        if (p < end && *p == '}') break;
        std::string key;
        if (!json_parse_string_at(p, end, key)) break;
        json_skip_ws(p, end);
        if (p >= end || *p != ':') break;
        ++p;
        json_skip_ws(p, end);
        if (p < end && *p == '"') {
            std::string val;
            if (!json_parse_string_at(p, end, val)) break;
            fields[std::move(key)] = std::move(val);
        } else {
            if (!json_skip_value(p, end, 0)) break;
        }
        json_skip_ws(p, end);
        if (p < end && *p == ',') { ++p; continue; }
        if (p < end && *p == '}') break;
        break;
    }
    return fields;
}

static std::string get_field_str(const std::unordered_map<std::string, std::string>& m, const char* k) {
    auto it = m.find(k);
    return (it == m.end()) ? std::string() : it->second;
}

// ─── Loss mask for chat samples ─────────────────────────────────────────────
// mask[i] weights the loss of predicting tokens[i+1] from tokens[i] (the
// targets are the inputs shifted left by one, see the batch builders below).
//   * mask must be 1 at the <|assistant|> position itself: its target is the
//     FIRST response token. Leaving it at 0 means the first token of every
//     answer is never trained, and for translation that token decides the
//     whole sentence.
//   * "when to stop" is learned at the token BEFORE <|end|> (its target is
//     <|end|>), which the in_assistant branch already covers. The <|end|>
//     position itself has nothing meaningful to predict, so it stays 0.
static std::vector<float> build_assistant_mask(const std::vector<int>& tokens) {
    std::vector<float> mask(tokens.size(), 0.0f);
    bool in_assistant = false;
    for (size_t i = 0; i < tokens.size(); i++) {
        if (tokens[i] == TOK_ASSISTANT) {
            in_assistant = true;
            mask[i] = 1.0f;
        } else if (tokens[i] == TOK_END || tokens[i] == TOK_USER || tokens[i] == TOK_SYSTEM) {
            in_assistant = false;
        } else if (in_assistant) {
            mask[i] = 1.0f;
        }
    }
    return mask;
}

// ─── SFT Data Loading (JSONL chat format) ──────────────────────────────────
struct SFTSample {
    std::vector<int> tokens;
    std::vector<float> loss_mask;  // 1.0 for assistant tokens, 0.0 otherwise
};

std::vector<SFTSample> load_sft_data(const std::string& dir, BPEEncoder& tok, int max_seq) {
    std::vector<SFTSample> samples;
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        fprintf(stderr, "[ERR][SFT] Data directory not found: %s\n", dir.c_str());
        return samples;
    }
    std::vector<fs::path> jsonl_files;
    for (auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() != ".jsonl") continue;
        std::string fname = entry.path().filename().string();
        if (fname.find("eval") != std::string::npos ||
            fname.find("test") != std::string::npos ||
            fname.find("holdout") != std::string::npos) {
            printf("[SFT] Skipping held-out split file: %s\n", fname.c_str());
            continue;
        }
        jsonl_files.push_back(entry.path());
    }
    std::sort(jsonl_files.begin(), jsonl_files.end());

    size_t skipped_long = 0, skipped_mask = 0;
    for (const auto& fpath : jsonl_files) {
        std::ifstream f(fpath);
        std::string line;
        while (std::getline(f, line)) {
            auto fields = parse_json_top_level_strings(line);
            std::string text = get_field_str(fields, "text");
            if (text.empty()) continue;

            // Trim trailing whitespace before checking whether text already ends with <|end|>
            size_t trimmed_len = text.size();
            while (trimmed_len > 0 &&
                   (text[trimmed_len - 1] == '\n' || text[trimmed_len - 1] == '\r' ||
                    text[trimmed_len - 1] == ' '  || text[trimmed_len - 1] == '\t')) {
                trimmed_len--;
            }
            const size_t end_len = std::strlen(SpecialTokens::END);
            const bool has_end = trimmed_len >= end_len &&
                text.compare(trimmed_len - end_len, end_len, SpecialTokens::END) == 0;
            if (has_end && trimmed_len < text.size()) text.resize(trimmed_len);

            auto ids = tok.encode(text, true, !has_end);
            if ((int)ids.size() > max_seq) {
                // Drop over-length rows instead of slicing off <|end|> mid-answer.
                skipped_long++;
                continue;
            }

            SFTSample s;
            s.tokens = std::vector<int>(ids.begin(), ids.end());
            s.loss_mask = build_assistant_mask(s.tokens);
            bool any_mask = false, any_end = false;
            for (size_t k = 0; k < s.tokens.size(); k++) {
                if (s.loss_mask[k] > 0.0f) any_mask = true;
                if (s.tokens[k] == TOK_END) any_end = true;
            }
            if (!any_mask || !any_end) {
                skipped_mask++;
                continue;
            }
            samples.push_back(std::move(s));
        }
    }
    printf("[SFT] Loaded %zu samples from %s (skipped %zu > max_seq=%d, %zu malformed/empty-mask)\n",
           samples.size(), dir.c_str(), skipped_long, max_seq, skipped_mask);
    return samples;
}

// ─── DPO Data Loading (JSONL preference format) ────────────────────────────
struct DPOSample {
    std::vector<int> chosen_tokens;
    std::vector<int> rejected_tokens;
    std::vector<float> chosen_mask;
    std::vector<float> rejected_mask;
};

std::vector<DPOSample> load_dpo_data(const std::string& dir, BPEEncoder& tok, int max_seq) {
    std::vector<DPOSample> samples;
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        fprintf(stderr, "[ERR][DPO] Data directory not found: %s\n", dir.c_str());
        return samples;
    }
    std::vector<fs::path> files;
    for (auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() != ".jsonl") continue;
        std::string stem = entry.path().stem().string();
        std::string lower = stem;
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        if (lower.find("eval") != std::string::npos ||
            lower.find("test") != std::string::npos ||
            lower.find("holdout") != std::string::npos) {
            printf("[DPO] Skipping evaluation/holdout file: %s\n", entry.path().filename().c_str());
            continue;
        }
        files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    size_t skipped_long = 0, skipped_mask = 0;
    for (const auto& path : files) {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            auto fields = parse_json_top_level_strings(line);
            std::string system_txt   = get_field_str(fields, "system");
            std::string prompt_txt   = get_field_str(fields, "prompt");
            std::string chosen_txt   = get_field_str(fields, "chosen");
            std::string rejected_txt = get_field_str(fields, "rejected");

            if (prompt_txt.empty() || chosen_txt.empty() || rejected_txt.empty()) continue;

            std::string prefix = "<|system|>" + system_txt + "<|user|>" + prompt_txt + "<|assistant|>";
            std::string chosen_full = prefix + chosen_txt + "<|end|>";
            std::string rejected_full = prefix + rejected_txt + "<|end|>";

            auto chosen_ids = tok.encode(chosen_full, true, false);
            auto rejected_ids = tok.encode(rejected_full, true, false);
            if ((int)chosen_ids.size() > max_seq || (int)rejected_ids.size() > max_seq) {
                skipped_long++;
                continue;
            }

            DPOSample s;
            s.chosen_tokens = std::vector<int>(chosen_ids.begin(), chosen_ids.end());
            s.rejected_tokens = std::vector<int>(rejected_ids.begin(), rejected_ids.end());
            s.chosen_mask = build_assistant_mask(s.chosen_tokens);
            s.rejected_mask = build_assistant_mask(s.rejected_tokens);

            bool ok_c = false, ok_r = false;
            for (float m : s.chosen_mask) if (m > 0.0f) { ok_c = true; break; }
            for (float m : s.rejected_mask) if (m > 0.0f) { ok_r = true; break; }
            if (!ok_c || !ok_r) {
                skipped_mask++;
                continue;
            }
            samples.push_back(std::move(s));
        }
    }
    printf("[DPO] Loaded %zu preference pairs from %s (skipped %zu > max_seq=%d, %zu empty-mask)\n",
           samples.size(), dir.c_str(), skipped_long, max_seq, skipped_mask);
    return samples;
}

// ─── RL Data Loading (JSONL, verifiable coding & math tasks) ───────────────
struct RLSample {
    std::string lang;                 // "en" | "ja" | "id" | "ko" | "zh" | "ar"
    std::string task;                 // optional explicit task/kind tag for verifier routing
    std::string prompt_text;          // human-readable instruction
    std::vector<int> prompt_tokens;   // encoded <|system|>..<|user|>..<|assistant|> prefix
    std::string mock_input;           // stdin content for the verifier
    std::string expected_output;      // expected stdout / math anchor
    std::string tests;                // MBPP/HumanEval assert block (optional)
    std::string setup;                // optional preamble before code/tests
};

std::vector<RLSample> load_rl_data(const std::string& dir, BPEEncoder& tok, int max_seq) {
    std::vector<RLSample> samples;
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        fprintf(stderr, "[ERR][RL] Data directory not found: %s\n", dir.c_str());
        return samples;
    }
    std::vector<fs::path> files;
    for (auto& entry : fs::directory_iterator(dir)) {
        if (entry.path().extension() != ".jsonl") continue;
        std::string lower = entry.path().stem().string();
        std::transform(lower.begin(), lower.end(), lower.begin(), ::tolower);
        if (lower.find("eval") != std::string::npos ||
            lower.find("test") != std::string::npos ||
            lower.find("holdout") != std::string::npos) continue;
        files.push_back(entry.path());
    }
    std::sort(files.begin(), files.end());

    size_t skipped_long = 0;
    const int min_gen_room = std::min(std::max(64, g_rl_max_new), max_seq / 2);
    const int max_prompt_len = std::max(16, max_seq - min_gen_room);
    for (const auto& path : files) {
        std::ifstream f(path);
        std::string line;
        while (std::getline(f, line)) {
            auto fields = parse_json_top_level_strings(line);
            std::string lang       = get_field_str(fields, "lang");
            std::string task       = get_field_str(fields, "task");
            std::string prompt_txt = get_field_str(fields, "prompt");
            std::string mock_input = get_field_str(fields, "mock_input");
            std::string expected   = get_field_str(fields, "expected_output");
            std::string tests      = get_field_str(fields, "tests");
            std::string setup      = get_field_str(fields, "setup");
            std::string system     = get_field_str(fields, "system");
            if (prompt_txt.empty() || (expected.empty() && tests.empty())) continue;

            if (system.empty())
                system = "You are a coding assistant.";
            std::string prefix = "<|system|>" + system + "<|user|>"
                               + prompt_txt + "<|assistant|>";
            // add_bos=true, add_eos=false (never append <|end|> before generation!)
            auto ids = tok.encode(prefix, true, false);
            if ((int)ids.size() > max_prompt_len) {
                skipped_long++;
                continue;
            }

            RLSample s;
            s.lang = lang;
            s.task = task;
            s.prompt_text = prompt_txt;
            s.prompt_tokens = std::vector<int>(ids.begin(), ids.end());
            s.mock_input = mock_input;
            s.expected_output = expected;
            s.tests = tests;
            s.setup = setup;
            samples.push_back(std::move(s));
        }
    }
    printf("[RL] Loaded %zu verifiable tasks from %s (skipped %zu > max_prompt=%d for max_seq=%d)\n",
           samples.size(), dir.c_str(), skipped_long, max_prompt_len, max_seq);
    return samples;
}

// ─── CUDA kernels for RL sampling (128-bit uint4 vectorized, BF16/FP16 safe) ─
// Gather logits rows (one per sequence) from a [M, V] tensor into a [G, V]
// buffer, so only the positions we sample from are copied to host.
__global__ void gather_logits_rows_kernel(
    const act_t* __restrict__ logits, const int* __restrict__ rows,
    act_t* __restrict__ out, int V)
{
    const int g = blockIdx.x;
    const act_t* src_row = logits + (size_t)rows[g] * V;
    act_t*       dst_row = out    + (size_t)g * V;
    const int tid = threadIdx.x;

    if ((((((uintptr_t)src_row) | ((uintptr_t)dst_row)) & 15u) == 0u) && V >= 8) {
        const int vec_V = V >> 3;
        const uint4* s8 = reinterpret_cast<const uint4*>(src_row);
        uint4*       d8 = reinterpret_cast<uint4*>(dst_row);
        for (int idx = tid; idx < vec_V; idx += blockDim.x)
            d8[idx] = __ldg(&s8[idx]);
        for (int v = (vec_V << 3) + tid; v < V; v += blockDim.x)
            dst_row[v] = __ldg(&src_row[v]);
    } else {
        for (int v = tid; v < V; v += blockDim.x)
            dst_row[v] = __ldg(&src_row[v]);
    }
}

static inline void launch_gather_logits_rows(
    const act_t* logits, const int* rows, act_t* out, int G, int V,
    cudaStream_t stream)
{
    if (G <= 0 || V <= 0) return;
    gather_logits_rows_kernel<<<G, 256, 0, stream>>>(logits, rows, out, V);
}

// ─── Host-side top-k + temperature sampling over a [G, V] logits buffer ───
// Reuses scratch buffers across all G sequences (zero per-sequence heap churn)
// and guards against NaN/Inf logit rows (falls back to TOK_EOS with warning).
static void sample_top_k_host(
    const std::vector<act_t>& logits,    // [G, V], logits for current position
    const std::vector<int>& alive,       // alive[g] != 0
    std::vector<int>& next_tok,          // out
    int G, int V, float temp, int top_k,
    std::mt19937& rng)
{
    std::vector<float> probs(V);
    std::vector<int>   idx;
    std::vector<float> topk_vals;
    if (top_k > 0 && top_k < V) {
        idx.resize(V);
        topk_vals.resize(top_k);
    }
    static bool warned_nan_logits = false;

    for (int g = 0; g < G; g++) {
        if (!alive[g]) { next_tok[g] = -1; continue; }
        const act_t* row = &logits[(size_t)g * V];
        if (temp <= 0.0f) {
            int best = -1; float bestv = -1e30f;
            for (int v = 0; v < V; v++) {
                float f = act2float(row[v]);
                if (std::isfinite(f) && (best < 0 || f > bestv)) { bestv = f; best = v; }
            }
            next_tok[g] = (best >= 0) ? best : TOK_EOS;
            continue;
        }
        // Temperature softmax (skip non-finite entries; detect all-NaN collapse)
        float max_l = -1e30f;
        bool any_finite = false;
        for (int v = 0; v < V; v++) {
            float f = act2float(row[v]);
            if (std::isfinite(f)) {
                if (!any_finite || f > max_l) max_l = f;
                any_finite = true;
            }
        }
        if (!any_finite) {
            if (!warned_nan_logits) {
                fprintf(stderr, "[WARN][RL] Non-finite logits during sampling — emitting EOS\n");
                warned_nan_logits = true;
            }
            next_tok[g] = TOK_EOS;
            continue;
        }
        float sum = 0.0f;
        for (int v = 0; v < V; v++) {
            float f = act2float(row[v]);
            float p = std::isfinite(f) ? expf((f - max_l) / temp) : 0.0f;
            if (!std::isfinite(p)) p = 0.0f;
            probs[v] = p;
            sum += p;
        }
        if (!std::isfinite(sum) || sum <= 1e-8f) {
            next_tok[g] = TOK_EOS;
            continue;
        }
        const float inv_sum = 1.0f / sum;
        for (int v = 0; v < V; v++) probs[v] *= inv_sum;

        // Top-K filter
        if (top_k > 0 && top_k < V) {
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(),
                              [&](int a, int b){ return probs[a] > probs[b]; });
            float s_topk = 0.0f;
            for (int i = 0; i < top_k; i++) {
                topk_vals[i] = probs[idx[i]];
                s_topk += topk_vals[i];
            }
            std::fill(probs.begin(), probs.end(), 0.0f);
            if (std::isfinite(s_topk) && s_topk > 1e-8f) {
                const float inv_topk = 1.0f / s_topk;
                for (int i = 0; i < top_k; i++) probs[idx[i]] = topk_vals[i] * inv_topk;
            }
        }

        // Multinomial sample
        float total = 0.0f;
        for (float p : probs) total += p;
        if (!std::isfinite(total) || total <= 1e-8f) {
            next_tok[g] = TOK_EOS;
            continue;
        }
        std::uniform_real_distribution<float> u(0.0f, 1.0f);
        float r = u(rng) * total, cum = 0.0f;
        int tok = TOK_EOS;
        for (int v = 0; v < V; v++) {
            cum += probs[v];
            if (r <= cum) { tok = v; break; }
        }
        next_tok[g] = tok;
    }
}

// ─── Shared training-state (params, master, optimizer, grads, dims) ─────────
struct TrainState {
    ts::ModelDims dims;
    ts::Grads grads;
    std::vector<cuda::CudaTensor>* params = nullptr;
    std::vector<cuda::CudaTensor>* master = nullptr;
    std::vector<cuda::CudaTensor>* opt_m = nullptr;
    std::vector<cuda::CudaTensor>* opt_v = nullptr;
    float* rope_cos  = nullptr;
    float* rope_sin  = nullptr;
    std::vector<cuda::CudaTensor*> opt_grad_ptrs;
    std::vector<float>             opt_wd_mults;
    cuda::MultiTensorAdamW         mt_opt;
};

// ─── Initialize arena memory pool AFTER all persistent tensors are allocated ─
static void init_posttrain_arena() {
    float frac = (cuda::ctx.total_memory >= (22ULL << 30)) ? 0.86f : 0.82f;
    if (const char* env_f = std::getenv("TW_ARENA_FRAC"); env_f && *env_f) {
        float v = std::strtof(env_f, nullptr);
        if (v >= 0.20f && v <= 0.96f) frac = v;
    }
    if (!cuda::arena.init_auto(frac)) {
        cuda::arena.init_auto(0.70f);
    }
}

// ─── Allocate persistent gradient buffers (once, active build precision) ────
static void alloc_grads(ts::Grads& grads, const std::vector<cuda::CudaTensor>& params) {
    grads.d_embed     = cuda::CudaTensor({MODEL_VOCAB, D_MODEL}, cuda::kActDType);
    grads.embed_accum = cuda::CudaTensor({MODEL_VOCAB, D_MODEL}, cuda::DType::F32);
    grads.d_final_rms = cuda::CudaTensor({D_MODEL}, cuda::kActDType);
    grads.layers.resize(N_LAYERS);
    for (int l = 0; l < N_LAYERS; l++) {
        int base = ts::layer_base(l);
        auto& lg = grads.layers[l];
        lg.dwq = cuda::CudaTensor(params[base+0].shape_vec(), cuda::kActDType);
        lg.dwk = cuda::CudaTensor(params[base+1].shape_vec(), cuda::kActDType);
        lg.dwv = cuda::CudaTensor(params[base+2].shape_vec(), cuda::kActDType);
        lg.dwo = cuda::CudaTensor(params[base+3].shape_vec(), cuda::kActDType);
        lg.dw1 = cuda::CudaTensor(params[base+4].shape_vec(), cuda::kActDType);
        lg.dw2 = cuda::CudaTensor(params[base+5].shape_vec(), cuda::kActDType);
        lg.dw3 = cuda::CudaTensor(params[base+6].shape_vec(), cuda::kActDType);
        lg.drms_attn = cuda::CudaTensor(params[base+7].shape_vec(), cuda::kActDType);
        lg.drms_ffn  = cuda::CudaTensor(params[base+8].shape_vec(), cuda::kActDType);
        lg.dq_norm   = cuda::CudaTensor(params[base+9].shape_vec(), cuda::kActDType);
        lg.dk_norm   = cuda::CudaTensor(params[base+10].shape_vec(), cuda::kActDType);
    }
}

// ─── Gather all gradient tensors into a flat pointer list ───────────────────
static std::vector<cuda::CudaTensor*> gather_grads(ts::Grads& grads) {
    std::vector<cuda::CudaTensor*> all;
    all.push_back(&grads.d_embed);
    all.push_back(&grads.d_final_rms);
    for (auto& lg : grads.layers) {
        all.push_back(&lg.dwq); all.push_back(&lg.dwk); all.push_back(&lg.dwv);
        all.push_back(&lg.dwo); all.push_back(&lg.dw1); all.push_back(&lg.dw2);
        all.push_back(&lg.dw3); all.push_back(&lg.drms_attn); all.push_back(&lg.drms_ffn);
        all.push_back(&lg.dq_norm); all.push_back(&lg.dk_norm);
    }
    return all;
}

// ─── Multi-Tensor Fused GradNorm + NaN/Inf Guard + Clip + AdamW (2 launches, 0 sync) ─
static void optimizer_step_fused(TrainState& st, float lr, float wd, int step) {
    st.mt_opt.sync_pointers_if_needed(*st.params, *st.master, *st.opt_m, *st.opt_v, st.opt_grad_ptrs);
    st.mt_opt.step_async(lr, 0.9f, 0.95f, 1e-8f, wd, step + 1,
                         g_grad_clip, /*loss_scale=*/1.0f, cuda::ctx.compute_stream);
}

#ifdef USE_DDP
static void ddp_allreduce(ts::Grads& grads) {
    if (!g_use_ddp) return;
    auto all = gather_grads(grads);
    if (g_ddp_event_handoff) {
        cuda::ddp::reduce_then_wait(all);
    } else {
        cuda::sync_compute(); // ensure compute_stream finishes writing grads before nccl_stream reads
        cuda::ddp::allreduce_grads(all);
        cuda::ddp::sync();
    }
    for (auto* g : all)
        if (g && g->data && g->numel() > 0) cuda::ddp::average_grad(*g);
}
#endif

// ─── One masked-CE training step (SFT / Phone) ──────────────────────────────
// Returns the mean loss over non-masked tokens. Runs forward → (chunked) CE →
// backward → (DDP allreduce) → fused clip+AdamW. Weight-tying handled correctly.
// Skips optimizer advance unanimously when supervised labels are globally empty.
static float train_step_ce(TrainState& st,
                           const std::vector<int>& tokens_cpu,
                           const std::vector<int>& targets_cpu,
                           const std::vector<float>& mask_cpu,
                           int B, int S, float lr, float wd, int step,
                           bool* step_applied = nullptr) {
    int BS = B * S;
    int tok_count = 0;
    for (int i = 0; i < BS; i++) {
        if (mask_cpu[i] > 0.0f) tok_count++;
    }
    uint64_t global_tok_count = (uint64_t)tok_count;
#ifdef USE_DDP
    if (g_use_ddp) {
        global_tok_count = cuda::ddp::allreduce_u64_sum((uint64_t)tok_count);
    }
#endif
    if (global_tok_count == 0ULL) {
        // PLAN_05 §4: Require no optimizer advance on globally empty supervised data
        if (step_applied) *step_applied = false;
        return 0.0f;
    }

    cuda::arena.reset();
    auto& params = *st.params;
    st.dims.B = B; st.dims.S = S;

    cuda::CudaTensor d_tokens  = cuda::CudaTensor::from_host(tokens_cpu.data(), {B, S});
    cuda::CudaTensor d_targets = cuda::CudaTensor::from_host(targets_cpu.data(), {B, S});
    cuda::CudaTensor d_mask    = cuda::CudaTensor::from_host(mask_cpu.data(), {B, S});

    // Forward
    ts::FwdCache cache;
    cuda::CudaTensor x_final = ts::forward(params, d_tokens, st.dims,
                                           st.rope_cos, st.rope_sin, cache);

    // Logits (weight-tied) + fused online-softmax CE with direct 1/tok_count scaling
    // SFT is one micro per call; if accumulation is ever added, only the first chunk of
    // the first micro uses embed_accum beta=0.0f. Pretraining z-loss stays disabled in SFT.
    const float ce_grad_scale = (tok_count > 0) ? (1.0f / (float)tok_count) : 0.0f;

    cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
    d_loss_sum.fill_zero(cuda::ctx.compute_stream);
    const int C = g_sft_ce_chunk > 0 ? std::min(BS, g_sft_ce_chunk) : BS;
    cuda::CudaTensor dx_final({(int64_t)BS, (int64_t)D_MODEL}, cuda::kActDType);
    {
        cuda::ArenaScope scope;
        cuda::CudaTensor z({(int64_t)C, (int64_t)MODEL_VOCAB}, cuda::kActDType);
        cuda::CudaTensor dz({(int64_t)C, (int64_t)MODEL_VOCAB}, cuda::kActDType);
        for (int off = 0; off < BS; off += C) {
            int n = std::min(C, BS - off);
            auto x  = cuda::slice_rows_2d(x_final, off, n);
            auto dx = cuda::slice_rows_2d(dx_final, off, n);
            auto a  = cuda::slice_rows_2d(z, 0, n);
            auto da = cuda::slice_rows_2d(dz, 0, n);
            cuda::matmul_into(a, x, params[0], false, true, 0.0f);
            launch_ce_fwd_bwd_scaled((const act_t*)a.data, (const int*)d_targets.data + off,
                                     (const float*)d_mask.data + off, ce_grad_scale, nullptr, nullptr,
                                     (float*)d_loss_sum.data, (act_t*)da.data,
                                     n, MODEL_VOCAB, cuda::ctx.compute_stream);
            cuda::matmul_into(dx, da, params[0], false, false, 0.0f);
            cuda::matmul_into(st.grads.embed_accum, da, x, true, false, off ? 1.0f : 0.0f);
        }
    }

    float* staged_loss = cuda::ctx.stage_loss_d2h_async(
        (const float*)d_loss_sum.data, 1);

    // Backward (enqueued immediately without draining compute_stream!)
    ts::backward(params, d_tokens, x_final, dx_final, st.dims,
                 st.rope_cos, st.rope_sin, cache, st.grads);

    double loss_sum = 0.0;
    if (staged_loss) {
        cuda::ctx.wait_loss_ready();
        loss_sum = (double)staged_loss[0];
    } else {
        float h_loss_sum = 0.0f;
        cudaMemcpy(&h_loss_sum, d_loss_sum.data, sizeof(float), cudaMemcpyDeviceToHost);
        loss_sum = (double)h_loss_sum;
    }
    float loss_val = tok_count > 0 ? (float)(loss_sum / tok_count) : 0.0f;

#ifdef USE_DDP
    ddp_allreduce(st.grads);
#endif
    optimizer_step_fused(st, lr, wd, step);
    if (step_applied) *step_applied = true;
    return loss_val;
}

// ─── LR schedule (warmup + cosine) ──────────────────────────────────────────
// ─── DDP topology helpers ──────────────────────────────────────────────────
// Single source of truth for world size / rank, valid in both DDP and
// single-GPU builds. Stages 2-4 use these to shard data and to size the LR
// schedule, so that a run produces the same optimization trajectory whether
// it is launched on 1 GPU or N.
static inline int ddp_world() {
#ifdef USE_DDP
    if (g_use_ddp) return std::max(1, cuda::ddp::world_size());
#endif
    return 1;
}

static inline int ddp_rank() {
#ifdef USE_DDP
    if (g_use_ddp) return cuda::ddp::rank();
#endif
    return 0;
}

static float sched_lr(int step, int total_steps) {
    float lr = g_lr * std::min(1.0f, (float)(step + 1) / (float)std::max(1, g_warmup));
    if (step >= g_warmup && total_steps > g_warmup) {
        float progress = (float)(step - g_warmup) / (float)(total_steps - g_warmup);
        // Clamp: cos() is periodic, so progress > 1 (reachable when a resumed
        // run overshoots the recomputed total, or --max_steps is lowered)
        // would ramp the LR back UP toward peak instead of holding at the
        // floor. Same failure mode that was fixed in the pretrain schedule.
        if (progress < 0.0f) progress = 0.0f;
        if (progress > 1.0f) progress = 1.0f;
        lr = g_lr * 0.5f * (1.0f + cosf(3.14159265f * progress));
        lr = std::max(lr, g_lr * 0.1f);
    }
    return lr;
}

// ─── Main ──────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    signal(SIGTERM, sig_handler);
    signal(SIGINT, sig_handler);

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--stage" && i+1 < argc)          g_stage = std::stoi(argv[++i]);
        else if (arg == "--sft_dir" && i+1 < argc)   g_sft_dir = argv[++i];
        else if (arg == "--dpo_dir" && i+1 < argc)   g_dpo_dir = argv[++i];
        else if (arg == "--phone_dir" && i+1 < argc) g_phone_dir = argv[++i];
        else if (arg == "--checkpoint_dir" && i+1 < argc) g_checkpoint_dir = argv[++i];
        else if (arg == "--arch_config" && i+1 < argc) g_arch_config = argv[++i];
        else if (arg == "--base_model" && i+1 < argc) g_base_model = argv[++i];
        else if (arg == "--ref_model" && i+1 < argc) g_ref_model = argv[++i];
        else if (arg == "--vocab_dir" && i+1 < argc) g_vocab_dir = argv[++i];
        else if (arg == "--bpe" && i+1 < argc)       g_bpe_path = argv[++i];
        else if (arg == "--max_steps" && i+1 < argc) g_max_steps = std::stoi(argv[++i]);
        else if ((arg == "--max_seq" || arg == "--seq") && i+1 < argc) g_max_seq = std::stoi(argv[++i]);
        else if (arg == "--batch_size" && i+1 < argc) g_batch_size = std::stoi(argv[++i]);
        else if (arg == "--epochs" && i+1 < argc)    g_epochs = std::stoi(argv[++i]);
        else if (arg == "--lr" && i+1 < argc)        g_lr = std::stof(argv[++i]);
        else if (arg == "--dpo_beta" && i+1 < argc)  g_dpo_beta = std::stof(argv[++i]);
        else if (arg == "--dpo_max_margin" && i+1 < argc) g_dpo_max_margin = std::stof(argv[++i]);
        else if (arg == "--dpo_ref_cache")           g_dpo_ref_cache = true;
        else if (arg == "--rl_gather_hidden")        g_rl_gather_hidden = true;
        else if (arg == "--grad_clip" && i+1 < argc) g_grad_clip = std::stof(argv[++i]);
        else if (arg == "--log_every" && i+1 < argc) g_log_every = std::stoi(argv[++i]);
        else if (arg == "--save_every" && i+1 < argc) g_save_every = std::stoi(argv[++i]);
        else if (arg == "--upload_every" && i+1 < argc) g_upload_every = std::stoi(argv[++i]);
        else if (arg == "--sft_upload_every" && i+1 < argc) g_sft_upload_every = std::stoi(argv[++i]);
        else if (arg == "--dpo_upload_every" && i+1 < argc) g_dpo_upload_every = std::stoi(argv[++i]);
        else if (arg == "--upload_script" && i+1 < argc) g_upload_script = argv[++i];
        else if (arg == "--sft_ce_chunk" && i+1 < argc) g_sft_ce_chunk = std::stoi(argv[++i]);
        else if (arg == "--warmup" && i+1 < argc)    g_warmup = std::stoi(argv[++i]);
        else if (arg == "--ddp")                     g_use_ddp = true;
        else if (arg == "--ddp_event_handoff")       g_ddp_event_handoff = true;
        else if (arg == "--num_gpus" && i+1 < argc)  g_num_gpus = std::stoi(argv[++i]);
        else if (arg == "--resume")                  g_resume = true;
        else if (arg == "--init_chat_tokens")        g_init_chat_tokens = true;
        else if (arg == "--rl_dir" && i+1 < argc)    g_rl_dir = argv[++i];
        else if (arg == "--n_samples" && i+1 < argc) g_rl_n_samples = std::stoi(argv[++i]);
        else if (arg == "--rl_max_new" && i+1 < argc) g_rl_max_new = std::stoi(argv[++i]);
        else if (arg == "--rl_beta" && i+1 < argc)   g_rl_beta = std::stof(argv[++i]);
        else if (arg == "--rl_temp" && i+1 < argc)   g_rl_temp = std::stof(argv[++i]);
        else if (arg == "--rl_top_k" && i+1 < argc)  g_rl_top_k = std::stoi(argv[++i]);
        else if (arg == "--verifier_cmd" && i+1 < argc) g_verifier_cmd = argv[++i];
        else if (arg == "--rl_workdir" && i+1 < argc) g_rl_workdir = argv[++i];
        else if (arg == "--help") {
            printf("Usage: train_sft_cuda --stage <2|3|4|5> [options]\n");
            printf("  --stage 2            SFT (Supervised Fine-Tuning)\n");
            printf("  --stage 3            DPO (Direct Preference Optimization)\n");
            printf("  --stage 4            Phone Adapter\n");
            printf("  --stage 5            RL (GRPO-lite, rule-based verifier)\n");
            printf("  --arch_config <path> Architecture JSON [built-in Tier A 1.37B]\n");
            printf("  --base_model <path>  Pretrained/base checkpoint [checkpoints/ckpt_pretrain_final.safetensors]\n");
            printf("  --ref_model <path>   Frozen reference model for DPO/RL [defaults to --base_model]\n");
            printf("  --vocab_dir <path>   Vocab directory [vocab_10]\n");
            printf("  --bpe <path>         BPE binary model path (optional)\n");
            printf("  --checkpoint_dir <p> Checkpoint output dir [checkpoints]\n");
            printf("  --sft_dir <path>     SFT data directory [sft_data/sft_mixed_enja]\n");
            printf("  --dpo_dir <path>     DPO data directory [sft_data/dpo_ceiling_enja]\n");
            printf("  --phone_dir <path>   Phone adapter data directory [sft_data/phone]\n");
            printf("  --rl_dir <path>      RL data directory [rl_data/ceiling_enja]\n");
            printf("  --dpo_beta <float>   DPO beta [0.1]\n");
            printf("  --dpo_max_margin <f> DPO reward margin clip [4.0]\n");
            printf("  --dpo_ref_cache      Opt-in: bounded in-process cache for frozen DPO ref scores [off]\n");
            printf("  --n_samples <N>      RL completions sampled per prompt [6]\n");
            printf("  --rl_max_new <N>     RL max new tokens per completion [384]\n");
            printf("  --rl_beta <float>    RL KL penalty coefficient [0.1]\n");
            printf("  --rl_temp <float>    RL sampling temperature [0.8]\n");
            printf("  --rl_top_k <N>       RL top-k sampling [50]\n");
            printf("  --rl_gather_hidden   Opt-in: gather RL hidden rows before LM-head projection [off]\n");
            printf("  --verifier_cmd <cmd> Verifier command [python3 scripts/rl_verifier.py]\n");
            printf("  --rl_workdir <path>  RL scratch dir for verifier I/O [rl_work]\n");
            printf("  --batch_size <N>     Batch size per GPU [4]\n");
            printf("  --epochs <N>         Number of epochs [2]\n");
            printf("  --max_steps <N>      Max optimizer steps (-1=all) [-1]\n");
            printf("  --lr <float>         Learning rate [2e-5]\n");
            printf("  --warmup <N>         LR warmup steps [100]\n");
            printf("  --max_seq <N>        Max sequence length [1024]\n");
            printf("  --grad_clip <float>  Global grad-norm clip [1.0]\n");
            printf("  --log_every <N>      Log every N steps [10]\n");
            printf("  --save_every <N>     Save checkpoint every N steps [200]\n");
            printf("  --upload_every <N>   Upload checkpoint every N steps [0=off]\n");
            printf("  --sft_upload_every N Override upload interval for SFT\n");
            printf("  --sft_ce_chunk <N>   Opt-in: chunked LM-head/CE rows for SFT/Phone (0=unchunked) [0]\n");
            printf("  --dpo_upload_every N Override upload interval for DPO\n");
            printf("  --upload_script <p>  Path to upload_gdrive.py (empty=disabled unless interval>0)\n");
            printf("  --init_chat_tokens   Opt-in: warm-start SYSTEM/USER/ASSISTANT/PAD from BOS/EOS (Stage 2)\n");
            printf("  --ddp                Enable multi-GPU DDP (NCCL)\n");
            printf("  --ddp_event_handoff  Opt-in: event-ordered compute<->NCCL handoff [off]\n");
            printf("  --num_gpus <N>       Number of GPUs for DDP [2]\n");
            printf("  --resume             Resume from checkpoint (weights + optim + FP32 master + step)\n");
            return 0;
        }
        else {
            fprintf(stderr, "[ERR] Unknown or incomplete CLI argument: '%s' (run with --help)\n", arg.c_str());
            return 1;
        }
    }

    // Validate CLI parameters before touching GPU or indexing stage tables
    if (g_stage < 2 || g_stage > 5) {
        fprintf(stderr, "[ERR] --stage must be 2 (SFT), 3 (DPO), 4 (Phone), or 5 (RL); got %d\n", g_stage);
        return 1;
    }
    if (g_batch_size <= 0 || g_max_seq <= 1 || g_epochs <= 0 ||
        g_log_every <= 0 || g_save_every <= 0 || g_sft_ce_chunk < 0 ||
        g_rl_n_samples <= 0 || g_rl_max_new <= 0 ||
        !std::isfinite(g_lr) || g_lr <= 0.0f ||
        !std::isfinite(g_grad_clip) || g_grad_clip < 0.0f) {
        fprintf(stderr, "[ERR] Invalid CLI parameters: batch_size=%d max_seq=%d epochs=%d "
                        "log_every=%d save_every=%d sft_ce_chunk=%d "
                        "lr=%g grad_clip=%g n_samples=%d rl_max_new=%d\n",
                g_batch_size, g_max_seq, g_epochs, g_log_every, g_save_every, g_sft_ce_chunk,
                g_lr, g_grad_clip, g_rl_n_samples, g_rl_max_new);
        return 1;
    }

    // ─── Init CUDA (DDP: fork BEFORE any CUDA call) ─────────────────────────
    // Architecture must be resolved before any tensor is sized.
    if (!g_arch_config.empty() && !arch::load(g_arch_config, g_arch)) return 1;
    sync_arch();

    // RoPE tables are cut to MAX_SEQ_LEN; a longer --max_seq would index past them.
    if (g_max_seq > MAX_SEQ_LEN) {
        fprintf(stderr, "[ERR] --max_seq %d exceeds max_seq_len %d in the arch config\n",
                g_max_seq, MAX_SEQ_LEN);
        return 1;
    }

#ifdef USE_DDP
    int ddp_device = 0;
    if (g_use_ddp) {
        if (g_num_gpus < 2) {
            fprintf(stderr, "[ERR] --ddp requires --num_gpus >= 2 (got %d)\n", g_num_gpus);
            return 1;
        }
        if (!cuda::ddp::init(g_num_gpus)) {   // fork only, no CUDA yet
            fprintf(stderr, "[ERR] DDP fork failed\n");
            return 1;
        }
        ddp_device = cuda::ddp::device_for_rank();
    }
    cuda::ctx.init(ddp_device);
    cuda::nvml_init();
    if (g_use_ddp) {
        if (!cuda::ddp::init_nccl()) {         // NCCL comm after CUDA init
            fprintf(stderr, "[ERR] NCCL init failed\n");
            return 1;
        }
    }
#else
    if (g_use_ddp) {
        fprintf(stderr, "[ERR] --ddp requested, but binary was built without USE_DDP (NCCL). Rebuild with -DUSE_DDP=ON.\n");
        return 1;
    }
    cuda::ctx.init(0);
    cuda::nvml_init();
#endif

    const char* stage_names[] = {"", "", "SFT", "DPO", "Phone", "RL"};
    printf("\n[Stage %d: %s] %.1fM model | %s | batch=%d | seq=%d | lr=%.1e",
           g_stage, stage_names[g_stage], g_arch.param_count() / 1e6,
           ACT_DTYPE_NAME, g_batch_size, g_max_seq, g_lr);
    if (g_use_ddp) printf(" | DDP x%d", ddp_world());
    printf("\n");

    // Load tokenizer
    BPEEncoder tok;
    try {
        if (!g_bpe_path.empty()) {
            if (tok.load(g_bpe_path)) {
                fprintf(stderr, "[TOK] Loaded BPE binary: %s\n", g_bpe_path.c_str());
            } else if (!g_vocab_dir.empty()) {
                fprintf(stderr,
                        "[TOK] Failed to load BPE binary: %s; falling back to vocab dir: %s\n",
                        g_bpe_path.c_str(), g_vocab_dir.c_str());
                tok.load_vocab(g_vocab_dir);
            } else {
                fprintf(stderr, "[ERR] Failed to load BPE binary: %s\n", g_bpe_path.c_str());
                return 1;
            }
        } else if (!g_vocab_dir.empty()) {
            tok.load_vocab(g_vocab_dir);
            fprintf(stderr, "[TOK] Loaded vocab dir: %s\n", g_vocab_dir.c_str());
        } else {
            fprintf(stderr, "[ERR] No tokenizer source provided. Pass --bpe or --vocab_dir.\n");
            return 1;
        }
    } catch (const std::exception& e) {
        fprintf(stderr, "[ERR] Tokenizer load failed: %s\n", e.what());
        return 1;
    }
    if (tok.vocab_size() == 0) {
        fprintf(stderr, "[ERR] Tokenizer loaded zero tokens.\n");
        return 1;
    }
    if ((int)tok.vocab_size() != MODEL_VOCAB) {
        fprintf(stderr, "[ERR] Tokenizer vocab_size (%zu) != model vocab_size (%d) — "
                        "point --vocab_dir/--bpe and --arch_config at the matching build.\n",
                tok.vocab_size(), MODEL_VOCAB);
        return 1;
    }
    printf("[TOK] Loaded: vocab_size=%zu\n", tok.vocab_size());

    // Same probe as train_cuda.cu. vocab_7 and vocab_8 are both 49152 tokens,
    // so nothing else here can tell them apart, and SFT-ing a pretrained
    // checkpoint under the wrong tokenizer silently destroys it.
    {
        static const char* kProbe =
            "The capital of Japan is Tokyo.\n日本語のテキストです。コンピュータ\n"
            "def f(x):\n    return x + 1\n\\frac{1}{2} + \\sqrt{3} = 0";
        auto ids = tok.encode(std::string(kProbe), false, false);
        uint64_t h = 1469598103934665603ULL;
        for (auto id : ids) {
            uint64_t v = (uint64_t)id;
            for (int b = 0; b < 4; b++) { h ^= (v >> (8 * b)) & 0xFF; h *= 1099511628211ULL; }
        }
        printf("[TOK] fingerprint=%016llx (%zu probe tokens)\n",
               (unsigned long long)h, ids.size());
        std::ifstream sf(g_checkpoint_dir + "/train_state.txt");
        std::string line;
        while (sf && std::getline(sf, line)) {
            if (line.rfind("tok_fingerprint=", 0) != 0) continue;
            uint64_t saved = strtoull(line.substr(16).c_str(), nullptr, 10);
            if (saved != 0 && saved != h) {
                fprintf(stderr,
                    "\n[ERR] Tokenizer mismatch against the pretrained checkpoint.\n"
                    "      checkpoint fingerprint %016llx, this run %016llx\n"
                    "      Point --vocab_dir/--bpe at the tokenizer pretraining used.\n",
                    (unsigned long long)saved, (unsigned long long)h);
                return 1;
            }
            break;
        }
    }

    TOK_BOS = tok.bos_id(); TOK_EOS = tok.eos_id(); TOK_PAD = tok.pad_id();
    if (TOK_PAD < 0) TOK_PAD = TOK_BOS;
    TOK_SYSTEM = (int)tok.special_id(SpecialTokens::SYSTEM);
    TOK_USER = (int)tok.special_id(SpecialTokens::USER);
    TOK_ASSISTANT = (int)tok.special_id(SpecialTokens::ASSISTANT);
    TOK_END = (int)tok.special_id(SpecialTokens::END);
    auto bad_tok = [](int tok_id) { return tok_id < 0 || tok_id >= MODEL_VOCAB; };
    if (bad_tok(TOK_BOS) || bad_tok(TOK_EOS) || bad_tok(TOK_PAD) ||
        bad_tok(TOK_SYSTEM) || bad_tok(TOK_USER) ||
        bad_tok(TOK_ASSISTANT) || bad_tok(TOK_END)) {
        fprintf(stderr,
                "[ERR] Tokenizer special IDs invalid: bos=%d eos=%d pad=%d system=%d user=%d assistant=%d end=%d\n",
                TOK_BOS, TOK_EOS, TOK_PAD, TOK_SYSTEM, TOK_USER, TOK_ASSISTANT, TOK_END);
        fprintf(stderr,
                "[ERR] Ensure the runtime can load the matching bpe_v10.bin or vocab_10 files before Stage %d.\n",
                g_stage);
        return 1;
    }
    printf("[TOK] Special ids: bos=%d eos=%d pad=%d system=%d user=%d assistant=%d end=%d\n",
           TOK_BOS, TOK_EOS, TOK_PAD, TOK_SYSTEM, TOK_USER, TOK_ASSISTANT, TOK_END);

    // ─── Resolve resume metadata BEFORE loading model weights ──────────────
    // Avoids loading --base_model twice and allows resuming even if --base_model was moved.
    const char* stage_tag = (g_stage == 2) ? "sft" : (g_stage == 3) ? "dpo" : (g_stage == 4) ? "phone" : "rl";
    int    start_step       = 0;
    int    start_epoch      = 0;
    size_t start_sample_idx = 0;
    std::string resume_weights_path;
    bool   resumed_from_stage = false;

    if (g_resume) {
        std::string sp = g_checkpoint_dir + "/train_state_" + stage_tag + ".txt";
        if (fs::exists(sp)) {
            std::string last_ckpt;
            std::ifstream sf(sp);
            std::string line;
            while (std::getline(sf, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                if      (line.rfind("step=", 0)       == 0) start_step       = std::stoi(line.substr(5));
                else if (line.rfind("epoch=", 0)      == 0) start_epoch      = std::stoi(line.substr(6));
                else if (line.rfind("sample_idx=", 0) == 0) start_sample_idx = std::stoull(line.substr(11));
                else if (line.rfind("last_ckpt=", 0)  == 0) last_ckpt        = line.substr(10);
            }
            if (!last_ckpt.empty()) {
                std::string candidate = g_checkpoint_dir + "/" + last_ckpt;
                if (fs::exists(candidate)) {
                    resume_weights_path = candidate;
                    resumed_from_stage  = true;
                }
            }
        } else {
            printf("[RESUME] No train_state found for stage '%s' — starting fresh from --base_model\n",
                   stage_tag);
        }
    }

    // Load initial weights (from resumed stage checkpoint if present, else --base_model)
    const std::string init_weights_path = resumed_from_stage ? resume_weights_path : g_base_model;
    std::vector<cuda::CudaTensor> params;
    try {
        params = load_model(init_weights_path);
    } catch (const std::exception& e) {
        fprintf(stderr, "[ERR] Failed to load model weights from %s: %s\n",
                init_weights_path.c_str(), e.what());
        return 1;
    }

    std::vector<cuda::CudaTensor> master_params, opt_m, opt_v;
    for (auto& p : params) {
        master_params.push_back(cuda::astype(p, cuda::DType::F32));
        opt_m.push_back(cuda::zeros_like(cuda::CudaTensor(p.shape_vec(), cuda::DType::F32)));
        opt_v.push_back(cuda::zeros_like(cuda::CudaTensor(p.shape_vec(), cuda::DType::F32)));
    }

    // ─── Optional warm-start of untrained chat special-token embeddings ────
    // Opt-in via --init_chat_tokens so trained chat embeddings are never overwritten by surprise.
    if (g_stage == 2 && g_init_chat_tokens && !resumed_from_stage) {
        auto copy_embed_row = [&](int dst_id, int src_id, const char* dst_name, const char* src_name) {
            if (bad_tok(dst_id) || bad_tok(src_id)) {
                fprintf(stderr, "[ERR] Cannot initialize %s from %s: dst=%d src=%d\n",
                        dst_name, src_name, dst_id, src_id);
                return false;
            }
            if (dst_id == src_id) return true;
            size_t row_bytes = (size_t)D_MODEL * sizeof(act_t);
            cudaError_t err = cudaMemcpy((act_t*)params[0].data + (size_t)dst_id * D_MODEL,
                                         (const act_t*)params[0].data + (size_t)src_id * D_MODEL,
                                         row_bytes, cudaMemcpyDeviceToDevice);
            if (err != cudaSuccess) {
                fprintf(stderr, "[ERR] Failed to copy %s embedding from %s: %s\n",
                        dst_name, src_name, cudaGetErrorString(err));
                return false;
            }
            size_t f32_row_bytes = (size_t)D_MODEL * sizeof(float);
            err = cudaMemcpy((float*)master_params[0].data + (size_t)dst_id * D_MODEL,
                             (const float*)master_params[0].data + (size_t)src_id * D_MODEL,
                             f32_row_bytes, cudaMemcpyDeviceToDevice);
            if (err != cudaSuccess) {
                fprintf(stderr, "[ERR] Failed to copy master %s embedding from %s: %s\n",
                        dst_name, src_name, cudaGetErrorString(err));
                return false;
            }
            return true;
        };
        if (!copy_embed_row(TOK_SYSTEM, TOK_BOS, "SYSTEM", "BOS") ||
            !copy_embed_row(TOK_USER, TOK_BOS, "USER", "BOS") ||
            !copy_embed_row(TOK_ASSISTANT, TOK_BOS, "ASSISTANT", "BOS") ||
            (TOK_PAD != TOK_BOS && !copy_embed_row(TOK_PAD, TOK_EOS, "PAD", "EOS"))) {
            return 1;
        }
        printf("[INIT] Warm-started chat special tokens from BOS(%d)/EOS(%d)\n", TOK_BOS, TOK_EOS);
    } else {
        printf("[INIT] Preserving trained special-token embeddings from %s (stage=%d, resume=%d)\n",
               init_weights_path.c_str(), g_stage, (int)resumed_from_stage);
    }

    // Dual RoPE tables (global full-attn & local SWA) computed in FP64 for 128K accuracy
    float *rope_cos = nullptr, *rope_sin = nullptr;
    float *rope_cos_local = nullptr, *rope_sin_local = nullptr;
    {
        auto build_rope_dev = [&](float theta, float*& d_cos, float*& d_sin) {
            int half_dim = D_HEAD / 2;
            std::vector<float> cos_h((size_t)MAX_SEQ_LEN * half_dim),
                               sin_h((size_t)MAX_SEQ_LEN * half_dim);
            const double d_theta = (double)theta;
            const double d_dh    = (double)D_HEAD;
            for (int pos = 0; pos < MAX_SEQ_LEN; pos++) {
                for (int j = 0; j < half_dim; j++) {
                    double freq = (double)pos / std::pow(d_theta, (2.0 * (double)j) / d_dh);
                    cos_h[(size_t)pos * half_dim + j] = (float)std::cos(freq);
                    sin_h[(size_t)pos * half_dim + j] = (float)std::sin(freq);
                }
            }
            const size_t nbytes = cos_h.size() * sizeof(float);
            cudaError_t e1 = cudaMalloc(&d_cos, nbytes);
            cudaError_t e2 = cudaMalloc(&d_sin, nbytes);
            if (e1 != cudaSuccess || e2 != cudaSuccess || !d_cos || !d_sin) {
                fprintf(stderr, "[FATAL][RoPE] cudaMalloc failed (%zu bytes): %s / %s\n",
                        nbytes, cudaGetErrorString(e1), cudaGetErrorString(e2));
                std::abort();
            }
            cudaError_t c1 = cudaMemcpy(d_cos, cos_h.data(), nbytes, cudaMemcpyHostToDevice);
            cudaError_t c2 = cudaMemcpy(d_sin, sin_h.data(), nbytes, cudaMemcpyHostToDevice);
            if (c1 != cudaSuccess || c2 != cudaSuccess) {
                fprintf(stderr, "[FATAL][RoPE] cudaMemcpy failed: %s / %s\n",
                        cudaGetErrorString(c1), cudaGetErrorString(c2));
                std::abort();
            }
        };
        build_rope_dev(ROPE_THETA_GLOBAL, rope_cos, rope_sin);
        build_rope_dev(ROPE_THETA_LOCAL,  rope_cos_local, rope_sin_local);
    }

    if (g_stage == 4) g_lr *= 0.3f;  // Conservative for phone adapter

    // Shared training state
    TrainState st;
    st.params = &params; st.master = &master_params;
    st.opt_m = &opt_m; st.opt_v = &opt_v;
    st.rope_cos = rope_cos; st.rope_sin = rope_sin;
    st.dims.D = D_MODEL; st.dims.L = N_LAYERS;
    st.dims.HQ = N_Q_HEADS; st.dims.HKV = N_KV_HEADS; st.dims.DH = D_HEAD;
    st.dims.FFN = FFN_DIM; st.dims.V = MODEL_VOCAB; st.dims.rope_theta = ROPE_THETA_GLOBAL;
    st.dims.qk_norm = QK_NORM;
    st.dims.swa_window = SWA_WINDOW;
    st.dims.global_attn_every = GLOBAL_ATTN_EVERY;
    st.dims.rope_cos_local = rope_cos_local;
    st.dims.rope_sin_local = rope_sin_local;
    st.dims.rope_max_pos   = MAX_SEQ_LEN;
    alloc_grads(st.grads, params);
    cuda::sync_compute();

    // ─── Restore optimizer states + FP32 master weights on --resume ────────
    if (resumed_from_stage) {
        std::string opath = g_checkpoint_dir + "/ckpt_" + stage_tag + "_optim.safetensors";
        if (fs::exists(opath)) {
            printf("[RESUME] Loading optimizer+master: %s\n", opath.c_str());
            try {
                SafeTensorsLoader ol(opath);
                const char* layer_names[ts::kLayerParams] = {
                    "wq","wk","wv","wo","w1","w2","w3","rms_attn","rms_ffn","q_norm","k_norm"
                };
                size_t restored_opt = 0, restored_master = 0;
                auto load_f32 = [&](cuda::CudaTensor& t, const std::string& name, size_t& cnt) {
                    if (!ol.has_tensor(name)) return;
                    std::vector<float> hbuf(t.numel());
                    ol.read_into_f32(name, hbuf.data(), t.numel());
                    cudaMemcpy(t.data, hbuf.data(), t.numel() * sizeof(float), cudaMemcpyHostToDevice);
                    cnt++;
                };
                load_f32(opt_m[0], "m.embed", restored_opt);
                load_f32(opt_v[0], "v.embed", restored_opt);
                load_f32(master_params[0], "master.embed", restored_master);
                for (int l = 0; l < N_LAYERS; l++) {
                    int base = ts::layer_base(l);
                    for (int i = 0; i < ts::kLayerParams; i++) {
                        std::string pfx = "layer." + std::to_string(l) + "." + layer_names[i];
                        load_f32(opt_m[base + i], "m." + pfx, restored_opt);
                        load_f32(opt_v[base + i], "v." + pfx, restored_opt);
                        load_f32(master_params[base + i], "master." + pfx, restored_master);
                    }
                }
                int frms_idx = ts::final_rms_index(N_LAYERS);
                load_f32(opt_m[frms_idx], "m.final_rms", restored_opt);
                load_f32(opt_v[frms_idx], "v.final_rms", restored_opt);
                load_f32(master_params[frms_idx], "master.final_rms", restored_master);
                printf("[RESUME] Restored %zu optimizer tensors + %zu FP32 master tensors%s\n",
                       restored_opt, restored_master,
                       restored_master == 0 ? " (legacy ckpt: master rebuilt from weights)" : "");
            } catch (const std::exception& e) {
                fprintf(stderr, "[ERR][RESUME] Failed to load optimizer state (%s): %s\n",
                        opath.c_str(), e.what());
                return 1;
            }
        } else {
            printf("[RESUME] No optimizer file — cold optimizer (m=0, v=0)\n");
        }
        printf("[RESUME] Restored at step=%d, epoch=%d, sample_idx=%zu\n",
               start_step, start_epoch, start_sample_idx);
    }

    // Build persistent Multi-Tensor Fused Optimizer table (BEFORE arena init!)
    ts::build_param_grad_table(N_LAYERS, st.grads, st.opt_grad_ptrs, st.opt_wd_mults);
    st.mt_opt.init(params, master_params, opt_m, opt_v, st.opt_grad_ptrs, st.opt_wd_mults);

    // ─── Save checkpoint utility (weights + FP32 optimizer/master + atomic train_state) ─
    auto save_stage_checkpoint = [&](const std::string& suffix,
                                     int cur_step = -1, int cur_epoch = -1,
                                     size_t cur_sample_idx = 0) {
#ifdef USE_DDP
        if (g_use_ddp && !cuda::ddp::is_main()) return;
#endif
        fs::create_directories(g_checkpoint_dir);
        std::string path = g_checkpoint_dir + "/ckpt" + suffix + ".safetensors";
        SafeTensorsWriter w;

        // Keep all host buffers alive until finalize() (writer stores pointers).
        std::vector<std::vector<act_t>> host_bufs;
        host_bufs.reserve(1 + N_LAYERS * ts::kLayerParams + 1);

        {
            host_bufs.emplace_back(params[0].numel());
            auto& host = host_bufs.back();
            cudaMemcpy(host.data(), params[0].data, params[0].nbytes, cudaMemcpyDeviceToHost);
            w.add_tensor("embed.weight", kActSTDtype,
                         {(uint32_t)params[0].shape[0], (uint32_t)params[0].shape[1]}, host.data());
        }
        const char* layer_names[ts::kLayerParams] = {
            "wq","wk","wv","wo","w1","w2","w3","rms_attn","rms_ffn","q_norm","k_norm"
        };
        for (int l = 0; l < N_LAYERS; l++) {
            int base = ts::layer_base(l);
            for (int i = 0; i < ts::kLayerParams; i++) {
                auto& p = params[base + i];
                host_bufs.emplace_back(p.numel());
                auto& host = host_bufs.back();
                cudaMemcpy(host.data(), p.data, p.nbytes, cudaMemcpyDeviceToHost);
                std::string tname = "layer." + std::to_string(l) + "." + layer_names[i] + ".weight";
                if (p.ndim == 1)
                    w.add_tensor(tname, kActSTDtype, {(uint32_t)p.numel()}, host.data());
                else
                    w.add_tensor(tname, kActSTDtype,
                                 {(uint32_t)p.shape[0], (uint32_t)p.shape[1]}, host.data());
            }
        }
        {
            auto& frms = params[ts::final_rms_index(N_LAYERS)];
            host_bufs.emplace_back(frms.numel());
            auto& host = host_bufs.back();
            cudaMemcpy(host.data(), frms.data, frms.nbytes, cudaMemcpyDeviceToHost);
            w.add_tensor("final_rms.weight", kActSTDtype, {(uint32_t)frms.numel()}, host.data());
        }
        w.finalize(path);
        printf("[CKPT] Saved %s: %s (%.1f MB)\n",
               ACT_DTYPE_NAME, path.c_str(), (float)fs::file_size(path) / 1e6f);

        // ── Save optimizer state (m, v, AND FP32 master weights) — atomic overwrite ──
        {
            std::string opt_path = g_checkpoint_dir + "/ckpt_" + stage_tag + "_optim.safetensors";
            SafeTensorsWriter ow;
            std::vector<std::vector<float>> obufs;
            obufs.reserve(params.size() * 3);
            auto save_f32 = [&](const cuda::CudaTensor& t, const std::string& name) {
                obufs.emplace_back(t.numel());
                auto& hbuf = obufs.back();
                cudaMemcpy(hbuf.data(), t.data, t.numel() * sizeof(float), cudaMemcpyDeviceToHost);
                if (t.ndim == 1)
                    ow.add_tensor(name, STDtype::F32, {(uint32_t)t.numel()}, hbuf.data());
                else
                    ow.add_tensor(name, STDtype::F32,
                                  {(uint32_t)t.shape[0], (uint32_t)t.shape[1]}, hbuf.data());
            };
            save_f32(opt_m[0], "m.embed");
            save_f32(opt_v[0], "v.embed");
            save_f32(master_params[0], "master.embed");
            for (int l = 0; l < N_LAYERS; l++) {
                int base = ts::layer_base(l);
                for (int i = 0; i < ts::kLayerParams; i++) {
                    std::string pfx = "layer." + std::to_string(l) + "." + layer_names[i];
                    save_f32(opt_m[base + i], "m." + pfx);
                    save_f32(opt_v[base + i], "v." + pfx);
                    save_f32(master_params[base + i], "master." + pfx);
                }
            }
            int frms_idx = ts::final_rms_index(N_LAYERS);
            save_f32(opt_m[frms_idx], "m.final_rms");
            save_f32(opt_v[frms_idx], "v.final_rms");
            save_f32(master_params[frms_idx], "master.final_rms");
            ow.finalize(opt_path);
            printf("[CKPT] Optimizer+Master(FP32): %s (%.1f MB)\n", opt_path.c_str(),
                   (float)fs::file_size(opt_path) / 1e6f);
        }

        // ── Save train_state atomically (.tmp -> rename) ──
        if (cur_step >= 0) {
            std::string sp = g_checkpoint_dir + "/train_state_" + stage_tag + ".txt";
            std::string tmp = sp + ".tmp";
            std::ostringstream ss;
            ss << "step=" << cur_step << "\n";
            ss << "epoch=" << cur_epoch << "\n";
            ss << "sample_idx=" << cur_sample_idx << "\n";
            ss << "last_ckpt=ckpt" << suffix << ".safetensors\n";
            {
                std::ofstream sf(tmp, std::ios::binary | std::ios::trunc);
                sf << ss.str();
                sf.flush();
            }
            std::error_code rec;
            fs::rename(tmp, sp, rec);
            if (rec) {
                std::ofstream sf(sp, std::ios::binary | std::ios::trunc);
                sf << ss.str();
            }
        }
    };

    // ─── Upload to Google Drive (gated; snapshot for async, sync for final) ──
    int sft_upload_interval = (g_sft_upload_every >= 0) ? g_sft_upload_every : g_upload_every;
    int dpo_upload_interval = (g_dpo_upload_every >= 0) ? g_dpo_upload_every : g_upload_every;
    int rl_upload_interval  = g_upload_every;

    auto trigger_upload = [&](int cur_step, const char* stage, bool async_mode) {
#ifdef USE_DDP
        if (g_use_ddp && !cuda::ddp::is_main()) return;
#endif
        std::string script = g_upload_script.empty()
            ? "python3 scripts/upload_gdrive.py"
            : g_upload_script;
        if (async_mode) {
            std::string snap_dir = make_stage_upload_snapshot(g_checkpoint_dir, stage, cur_step);
            std::string up = script
                + " --ckpt_dir " + shell_quote(snap_dir)
                + " --step " + std::to_string(cur_step)
                + " --stage " + shell_quote(stage)
                + " --zip";
            std::string cmd = (snap_dir != g_checkpoint_dir)
                ? ("(" + up + "; rm -rf " + shell_quote(snap_dir) + ") &")
                : (up + " &");
            printf("[UPLOAD] Triggering async upload from %s (step=%d, stage=%s)...\n",
                   snap_dir.c_str(), cur_step, stage);
            (void)system(cmd.c_str());
        } else {
            std::string cmd = script
                + " --ckpt_dir " + shell_quote(g_checkpoint_dir)
                + " --step " + std::to_string(cur_step)
                + " --stage " + shell_quote(stage)
                + " --zip";
            printf("[UPLOAD] Running final upload (step=%d, stage=%s)...\n", cur_step, stage);
            (void)system(cmd.c_str());
        }
    };

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 2 (SFT) and Stage 4 (Phone) — masked next-token CE
    // ═══════════════════════════════════════════════════════════════════════
    if (g_stage == 2 || g_stage == 4) {
        const std::string& data_dir = (g_stage == 2) ? g_sft_dir : g_phone_dir;
        const char* tag = (g_stage == 2) ? "SFT" : "Phone";
        auto samples = load_sft_data(data_dir, tok, g_max_seq);
        if (samples.empty()) {
            fprintf(stderr, "[ERR] No %s data found in %s\n", tag, data_dir.c_str());
            return 1;
        }

        // All persistent allocations (params, master, opt_m/v, st.grads) are complete.
        init_posttrain_arena();

        // ─── DDP data sharding ─────────────────────────────────────────────
        // Every rank runs this same loop, so without an explicit stride all
        // GPUs would load the IDENTICAL batch, allreduce identical gradients
        // and produce exactly the single-GPU result at N times the cost (and
        // an N-times-too-short schedule, since `step` advances once per rank
        // per global batch). Give each rank its own slice: rank r takes the
        // batch starting at (bi + r*B), and the loop strides by world*B.
        const int   ddp_w      = ddp_world();
        const int   ddp_r      = ddp_rank();
        const size_t global_bs = (size_t)g_batch_size * (size_t)ddp_w;
        if (samples.size() < global_bs) {
            fprintf(stderr, "[ERR][%s] Dataset has only %zu samples (< global_bs=%zu); cannot run 1 step.\n",
                    tag, samples.size(), global_bs);
            return 1;
        }

        // total_steps counts GLOBAL batches: one optimizer step consumes
        // global_bs samples, so the cosine schedule spans the real number of
        // updates and has the same shape on 1 GPU or N.
        int total_steps = (int)((size_t)g_epochs * samples.size() / global_bs);
        if (total_steps < 1) total_steps = 1;
        if (g_max_steps > 0) total_steps = std::min(total_steps, g_max_steps);

        auto t_last_log = Clock::now();
        int step = start_step;
        float running_loss = 0.0f;
        int   steps_since_log = 0;
        uint64_t toks_since_log = 0;

        for (int epoch = start_epoch; epoch < g_epochs && !g_stop; epoch++) {
            // Same seed on every rank => same permutation => the disjoint
            // rank slices below together cover the epoch exactly once.
            std::mt19937 rng(42 + epoch);
            std::shuffle(samples.begin(), samples.end(), rng);

            // On the first (resumed) epoch, skip already-processed samples.
            size_t bi_start = (epoch == start_epoch) ? start_sample_idx : 0;
            // Align the resume point to a global-batch boundary so the rank
            // slices stay disjoint after a restart.
            bi_start = (bi_start / global_bs) * global_bs;

            for (size_t bi = bi_start; bi + global_bs <= samples.size() && !g_stop;
                 bi += global_bs) {
                if (g_max_steps > 0 && step >= g_max_steps) break;

                // This rank's slice of the global batch.
                const size_t base = bi + (size_t)ddp_r * (size_t)g_batch_size;

                // Dynamic per-batch S (computed over full global_bs so all DDP ranks match):
                // eliminates ~80% pad waste while keeping gradients mathematically identical!
                int max_b_len = 64;
                for (size_t k = 0; k < global_bs; k++)
                    max_b_len = std::max(max_b_len, (int)samples[bi + k].tokens.size() + 1);
                int S = std::min(g_max_seq, ((max_b_len + 31) / 32) * 32);
                int B = g_batch_size;
                std::vector<int> batch_tokens(B * S, TOK_PAD);
                std::vector<int> batch_targets(B * S, TOK_PAD);
                std::vector<float> batch_mask(B * S, 0.0f);

                for (int b = 0; b < B; b++) {
                    auto& sample = samples[base + b];
                    int len = std::min((int)sample.tokens.size(), S - 1);
                    for (int t = 0; t < len; t++) {
                        batch_tokens[b * S + t] = sample.tokens[t];
                        batch_targets[b * S + t] = (t + 1 < (int)sample.tokens.size())
                                                    ? sample.tokens[t + 1] : TOK_EOS;
                        batch_mask[b * S + t] = (t < (int)sample.loss_mask.size())
                                                 ? sample.loss_mask[t] : 0.0f;
                    }
                }

                float lr = sched_lr(step, total_steps);
                bool step_applied = false;
                float loss_val = train_step_ce(st, batch_tokens, batch_targets, batch_mask,
                                                B, S, lr, 0.01f, step, &step_applied);
                if (!step_applied) continue;
                running_loss += loss_val;
                steps_since_log++;
                toks_since_log += (uint64_t)global_bs * (uint64_t)S;
                step++;

                if (step % g_log_every == 0) {
#ifdef USE_DDP
                    if (!g_use_ddp || cuda::ddp::is_main())
#endif
                    {
                        auto now = Clock::now();
                        double dt = std::chrono::duration<double>(now - t_last_log).count();
                        printf("[%s] ep=%d step=%d/%d loss=%.4f lr=%.2e %.1f tok/s\n",
                               tag, epoch + 1, step, total_steps,
                               running_loss / (float)std::max(1, steps_since_log), lr,
                               dt > 0.0 ? (double)toks_since_log / dt : 0.0);
                        t_last_log = now;
                    }
                    running_loss = 0.0f;
                    steps_since_log = 0;
                    toks_since_log = 0;
                }
                if (step % g_save_every == 0)
                    save_stage_checkpoint(std::string("_") + (g_stage == 2 ? "sft" : "phone"),
                                          step, epoch, bi + global_bs);
                if (sft_upload_interval > 0 && step % sft_upload_interval == 0)
                    trigger_upload(step, (g_stage == 2) ? "sft" : "phone", /*async_mode=*/true);
            }
        }
        save_stage_checkpoint(std::string("_") + (g_stage == 2 ? "sft" : "phone") + "_final",
                              step, g_epochs, 0);
        printf("\n[DONE] %s complete. %d steps.\n", tag, step);
        cuda::arena.print_stats();
        if (sft_upload_interval > 0 || !g_upload_script.empty())
            trigger_upload(step, (g_stage == 2) ? "sft" : "phone", /*async_mode=*/false);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 3: DPO Training Loop (full chosen + rejected backprop via accum_grads)
    //
    // DPO loss = -log(sigmoid(beta * ((lp_c - ref_lp_c) - (lp_r - ref_lp_r))))
    // Both CHOSEN (+beta*sig_neg/(B*Tc)) and REJECTED (-beta*sig_neg/(B*Tr))
    // branches accumulate directly into `st.grads` (FP32 `embed_accum`, zero
    // duplicate `r_grads` VRAM!).
    // ═══════════════════════════════════════════════════════════════════════
    else if (g_stage == 3) {
        auto dpo_samples = load_dpo_data(g_dpo_dir, tok, g_max_seq);
        if (dpo_samples.empty()) {
            fprintf(stderr, "[ERR] No DPO data found in %s\n", g_dpo_dir.c_str());
            return 1;
        }

        // Reference model (frozen copy of base)
        std::string ref_path = g_ref_model.empty() ? g_base_model : g_ref_model;
        std::vector<cuda::CudaTensor> ref_params;
        try {
            ref_params = load_model(ref_path);
        } catch (const std::exception& e) {
            fprintf(stderr, "[ERR][DPO] Failed to load reference model %s: %s\n",
                    ref_path.c_str(), e.what());
            return 1;
        }
        printf("[DPO] Reference model loaded from: %s\n", ref_path.c_str());

        cuda::sync_compute();
        init_posttrain_arena();

        // ─── DDP data sharding (see the SFT loop for the rationale) ────────
        const int    ddp_w      = ddp_world();
        const int    ddp_r      = ddp_rank();
        const size_t global_bs  = (size_t)g_batch_size * (size_t)ddp_w;
        if (dpo_samples.size() < global_bs) {
            fprintf(stderr, "[ERR][DPO] Dataset has only %zu pairs (< global_bs=%zu); cannot run 1 step.\n",
                    dpo_samples.size(), global_bs);
            return 1;
        }

        int total_steps = (int)((size_t)g_epochs * dpo_samples.size() / global_bs);
        if (total_steps < 1) total_steps = 1;
        if (g_max_steps > 0) total_steps = std::min(total_steps, g_max_steps);

        auto t_last_log = Clock::now();
        int step = start_step;
        float running_loss = 0.0f, running_margin = 0.0f;
        int   steps_since_log = 0;
        uint64_t toks_since_log = 0;

        // PLAN_05 Package F: bounded in-process cache scoped to this frozen reference & config.
        // Never caches trainable policy scores across optimizer updates.
        std::unordered_map<std::string, std::pair<std::vector<float>, std::vector<float>>> ref_cache;
        uint64_t ref_cache_hits = 0, ref_cache_misses = 0;

        auto checked_dpo_d2h = [](float* dst, const void* src, size_t count, const char* label) {
            cudaError_t err = cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToHost);
            if (err != cudaSuccess) {
                fprintf(stderr, "[FATAL][DPO] cudaMemcpy D2H (%s) failed: %s\n",
                        label, cudaGetErrorString(err));
                std::abort();
            }
        };

        // Helper: forward + logits only (no grad) for reference/log-prob use.
        // Caller wraps each call in cuda::ArenaScope after consuming logits on compute_stream.
        auto forward_logits = [&](std::vector<cuda::CudaTensor>& p,
                                  const cuda::CudaTensor& d_tok, int B, int S) {
            ts::FwdCache cache;
            st.dims.B = B; st.dims.S = S;
            cuda::CudaTensor x = ts::forward(p, d_tok, st.dims, rope_cos, rope_sin, cache);
            cuda::CudaTensor logits = cuda::matmul_transb(x, p[0]);  // [B*S, V]
            return logits;
        };

        for (int epoch = start_epoch; epoch < g_epochs && !g_stop; epoch++) {
            // Same seed on every rank => same permutation => disjoint slices.
            std::mt19937 rng(42 + epoch);
            std::shuffle(dpo_samples.begin(), dpo_samples.end(), rng);

            size_t bi_start = (epoch == start_epoch) ? start_sample_idx : 0;
            bi_start = (bi_start / global_bs) * global_bs;

            for (size_t bi = bi_start; bi + global_bs <= dpo_samples.size() && !g_stop;
                 bi += global_bs) {
                if (g_max_steps > 0 && step >= g_max_steps) break;
                cuda::arena.reset();
                int max_d_len = 64;
                for (size_t k = 0; k < global_bs; k++) {
                    max_d_len = std::max(max_d_len, (int)dpo_samples[bi + k].chosen_tokens.size() + 1);
                    max_d_len = std::max(max_d_len, (int)dpo_samples[bi + k].rejected_tokens.size() + 1);
                }
                int S = std::min(g_max_seq, ((max_d_len + 31) / 32) * 32);
                int B = g_batch_size;

                // This rank's slice of the global batch.
                const size_t base = bi + (size_t)ddp_r * (size_t)g_batch_size;

                std::vector<int> chosen_tok(B * S, TOK_PAD), rejected_tok(B * S, TOK_PAD);
                std::vector<int> chosen_tgt(B * S, TOK_PAD), rejected_tgt(B * S, TOK_PAD);
                std::vector<float> chosen_mask(B * S, 0.0f), rejected_mask(B * S, 0.0f);

                for (int b = 0; b < B; b++) {
                    auto& sample = dpo_samples[base + b];
                    int clen = std::min((int)sample.chosen_tokens.size(), S - 1);
                    for (int t = 0; t < clen; t++) {
                        chosen_tok[b * S + t] = sample.chosen_tokens[t];
                        chosen_tgt[b * S + t] = (t + 1 < (int)sample.chosen_tokens.size())
                                                 ? sample.chosen_tokens[t + 1] : TOK_EOS;
                        chosen_mask[b * S + t] = (t < (int)sample.chosen_mask.size())
                                                  ? sample.chosen_mask[t] : 0.0f;
                    }
                    int rlen = std::min((int)sample.rejected_tokens.size(), S - 1);
                    for (int t = 0; t < rlen; t++) {
                        rejected_tok[b * S + t] = sample.rejected_tokens[t];
                        rejected_tgt[b * S + t] = (t + 1 < (int)sample.rejected_tokens.size())
                                                   ? sample.rejected_tokens[t + 1] : TOK_EOS;
                        rejected_mask[b * S + t] = (t < (int)sample.rejected_mask.size())
                                                    ? sample.rejected_mask[t] : 0.0f;
                    }
                }

                auto d_chosen_tok   = cuda::CudaTensor::from_host(chosen_tok.data(), {B, S});
                auto d_rejected_tok = cuda::CudaTensor::from_host(rejected_tok.data(), {B, S});
                auto d_chosen_tgt   = cuda::CudaTensor::from_host(chosen_tgt.data(), {B, S});
                auto d_rejected_tgt = cuda::CudaTensor::from_host(rejected_tgt.data(), {B, S});
                auto d_chosen_mask  = cuda::CudaTensor::from_host(chosen_mask.data(), {B, S});
                auto d_rejected_mask= cuda::CudaTensor::from_host(rejected_mask.data(), {B, S});

                // Reference (frozen) and policy log-probs for the DPO logit.
                // Pre-allocate the 4 tiny [B] outputs below the sub-pass ArenaScopes so each
                // 3+ GB forward pass rewinds its arena slice immediately after enqueueing.
                cuda::CudaTensor d_lp_c({(int64_t)B}, cuda::DType::F32);
                cuda::CudaTensor d_lp_r({(int64_t)B}, cuda::DType::F32);
                cuda::CudaTensor d_rlp_c({(int64_t)B}, cuda::DType::F32);
                cuda::CudaTensor d_rlp_r({(int64_t)B}, cuda::DType::F32);

                std::string ref_key;
                auto ref_hit_it = ref_cache.end();
                if (g_dpo_ref_cache) {
                    ref_key = std::to_string(B) + ":" + std::to_string(S) + ":";
                    auto append_bytes = [&](const auto& v) {
                        ref_key.append(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(v[0]));
                    };
                    append_bytes(chosen_tok);   append_bytes(chosen_tgt);   append_bytes(chosen_mask);
                    append_bytes(rejected_tok); append_bytes(rejected_tgt); append_bytes(rejected_mask);
                    ref_hit_it = ref_cache.find(ref_key);
                }
                const bool ref_hit = (g_dpo_ref_cache && ref_hit_it != ref_cache.end());

                if (!ref_hit) {
                    {
                        cuda::ArenaScope scope;
                        auto ref_lc = forward_logits(ref_params, d_chosen_tok, B, S);
                        cuda::masked_log_probs_batch_into(ref_lc, d_chosen_tgt, d_chosen_mask, B, S, d_rlp_c);
                    }
                    {
                        cuda::ArenaScope scope;
                        auto ref_lr = forward_logits(ref_params, d_rejected_tok, B, S);
                        cuda::masked_log_probs_batch_into(ref_lr, d_rejected_tgt, d_rejected_mask, B, S, d_rlp_r);
                    }
                }
                {
                    cuda::ArenaScope scope;
                    auto pol_lc = forward_logits(params, d_chosen_tok, B, S);
                    cuda::masked_log_probs_batch_into(pol_lc, d_chosen_tgt, d_chosen_mask, B, S, d_lp_c);
                }
                {
                    cuda::ArenaScope scope;
                    auto pol_lr = forward_logits(params, d_rejected_tok, B, S);
                    cuda::masked_log_probs_batch_into(pol_lr, d_rejected_tgt, d_rejected_mask, B, S, d_lp_r);
                }

                std::vector<float> h_lp_c(B), h_lp_r(B), h_rlp_c(B), h_rlp_r(B);
                checked_dpo_d2h(h_lp_c.data(), d_lp_c.data, (size_t)B, "pol_c");
                checked_dpo_d2h(h_lp_r.data(), d_lp_r.data, (size_t)B, "pol_r");
                if (ref_hit) {
                    h_rlp_c = ref_hit_it->second.first;
                    h_rlp_r = ref_hit_it->second.second;
                    ref_cache_hits++;
                } else {
                    checked_dpo_d2h(h_rlp_c.data(), d_rlp_c.data, (size_t)B, "ref_c");
                    checked_dpo_d2h(h_rlp_r.data(), d_rlp_r.data, (size_t)B, "ref_r");
                    if (g_dpo_ref_cache) {
                        ref_cache_misses++;
                        if (ref_cache.size() >= 128) ref_cache.clear();
                        ref_cache.emplace(std::move(ref_key), std::make_pair(h_rlp_c, h_rlp_r));
                    }
                }

                int BS = B * S;
                std::vector<float> scale_c(BS, 0.0f), scale_r(BS, 0.0f);
                float batch_loss = 0.0f, batch_margin = 0.0f;

                for (int b = 0; b < B; b++) {
                    float raw_m = (h_lp_c[b] - h_rlp_c[b]) - (h_lp_r[b] - h_rlp_r[b]);
                    float clamped_m = fmaxf(fminf(raw_m, g_dpo_max_margin), -g_dpo_max_margin);
                    float logit_val = g_dpo_beta * clamped_m;
                    float loss_b = (logit_val >= 0.0f)
                        ? logf(1.0f + expf(-logit_val))
                        : (-logit_val + logf(1.0f + expf(logit_val)));
                    batch_loss   += loss_b / (float)B;
                    batch_margin += clamped_m / (float)B;

                    // True clipped-DPO derivative: stop pushing already-won pairs past +g_dpo_max_margin
                    float sig_neg = 0.0f;
                    if (raw_m < g_dpo_max_margin) {
                        sig_neg = (logit_val >= 0.0f)
                            ? expf(-logit_val) / (1.0f + expf(-logit_val))
                            : 1.0f / (1.0f + expf(logit_val));
                    }

                    int tok_c_b = 0, tok_r_b = 0;
                    for (int t = 0; t < S; t++) {
                        if (chosen_mask[b * S + t] > 0.0f) tok_c_b++;
                        if (rejected_mask[b * S + t] > 0.0f) tok_r_b++;
                    }
                    float wc = (tok_c_b > 0) ? ((+g_dpo_beta * sig_neg) / ((float)B * (float)tok_c_b)) : 0.0f;
                    float wr = (tok_r_b > 0) ? ((-g_dpo_beta * sig_neg) / ((float)B * (float)tok_r_b)) : 0.0f;
                    for (int t = 0; t < S; t++) {
                        if (chosen_mask[b * S + t] > 0.0f)   scale_c[b * S + t] = wc;
                        if (rejected_mask[b * S + t] > 0.0f) scale_r[b * S + t] = wr;
                    }
                }
                running_loss   += batch_loss;
                running_margin += batch_margin;

                auto d_scale_c = cuda::CudaTensor::from_host(scale_c.data(), {BS});
                auto d_scale_r = cuda::CudaTensor::from_host(scale_r.data(), {BS});

                // ── Backward through the CHOSEN branch (accum_grads=false, keep FP32 embed_accum open) ──
                st.dims.B = B; st.dims.S = S;
                {
                    cuda::ArenaScope scope;
                    ts::FwdCache cache_c;
                    cuda::CudaTensor x_final_c = ts::forward(params, d_chosen_tok, st.dims,
                                                             rope_cos, rope_sin, cache_c);
                    cuda::CudaTensor d_logits_c({(int64_t)BS, (int64_t)MODEL_VOCAB}, cuda::kActDType);
                    {
                        cuda::ArenaScope logits_scope;
                        auto logits_c = cuda::matmul_transb(x_final_c, params[0]);
                        launch_ce_fwd_bwd_scaled((const act_t*)logits_c.data, (const int*)d_chosen_tgt.data,
                                                 (const float*)d_chosen_mask.data,
                                                 1.0f, (const float*)d_scale_c.data,
                                                 nullptr, nullptr, (act_t*)d_logits_c.data,
                                                 BS, MODEL_VOCAB, cuda::ctx.compute_stream);
                    }

                    auto dx_final_c = cuda::matmul(d_logits_c, params[0]);
                    cuda::matmul_into(st.grads.embed_accum, d_logits_c, x_final_c, true, false, 0.0f);
                    ts::backward(params, d_chosen_tok, x_final_c, dx_final_c, st.dims,
                                 rope_cos, rope_sin, cache_c, st.grads,
                                 /*accum_grads=*/false, /*finalize_embed=*/false);
                }

                // ── Backward through the REJECTED branch (accumulates directly into st.grads & FP32 embed_accum!) ──
                {
                    cuda::ArenaScope scope;
                    ts::FwdCache cache_r;
                    cuda::CudaTensor x_final_r = ts::forward(params, d_rejected_tok, st.dims,
                                                             rope_cos, rope_sin, cache_r);
                    cuda::CudaTensor d_logits_r({(int64_t)BS, (int64_t)MODEL_VOCAB}, cuda::kActDType);
                    {
                        cuda::ArenaScope logits_scope;
                        auto logits_r = cuda::matmul_transb(x_final_r, params[0]);
                        launch_ce_fwd_bwd_scaled((const act_t*)logits_r.data, (const int*)d_rejected_tgt.data,
                                                 (const float*)d_rejected_mask.data,
                                                 1.0f, (const float*)d_scale_r.data,
                                                 nullptr, nullptr, (act_t*)d_logits_r.data,
                                                 BS, MODEL_VOCAB, cuda::ctx.compute_stream);
                    }

                    auto dx_final_r = cuda::matmul(d_logits_r, params[0]);
                    cuda::matmul_into(st.grads.embed_accum, d_logits_r, x_final_r, true, false, 1.0f);
                    ts::backward(params, d_rejected_tok, x_final_r, dx_final_r, st.dims,
                                 rope_cos, rope_sin, cache_r, st.grads,
                                 /*accum_grads=*/true, /*finalize_embed=*/true);
                }

#ifdef USE_DDP
                ddp_allreduce(st.grads);
#endif
                float lr = sched_lr(step, total_steps);
                optimizer_step_fused(st, lr, 0.005f, step);

                step++;
                steps_since_log++;
                toks_since_log += (uint64_t)global_bs * (uint64_t)S * 2ULL;
                if (step % g_log_every == 0) {
#ifdef USE_DDP
                    if (!g_use_ddp || cuda::ddp::is_main())
#endif
                    {
                        auto now = Clock::now();
                        double dt = std::chrono::duration<double>(now - t_last_log).count();
                        printf("[DPO] ep=%d step=%d/%d loss=%.4f margin=%.3f lr=%.2e %.1f tok/s\n",
                               epoch + 1, step, total_steps,
                               running_loss / (float)std::max(1, steps_since_log),
                               running_margin / (float)std::max(1, steps_since_log),
                               lr, dt > 0.0 ? (double)toks_since_log / dt : 0.0);
                        t_last_log = now;
                    }
                    running_loss = 0.0f; running_margin = 0.0f;
                    steps_since_log = 0; toks_since_log = 0;
                }
                if (step % g_save_every == 0)
                    save_stage_checkpoint("_dpo",
                                          step, epoch, bi + global_bs);
                if (dpo_upload_interval > 0 && step % dpo_upload_interval == 0)
                    trigger_upload(step, "dpo", /*async_mode=*/true);
            }
        }
        save_stage_checkpoint("_dpo_final", step, g_epochs, 0);
        printf("\n[DONE] DPO complete. %d steps.\n", step);
        if (g_dpo_ref_cache) {
            printf("[DPO][REF-CACHE] hits=%llu misses=%llu entries=%zu (cap=128)\n",
                   (unsigned long long)ref_cache_hits,
                   (unsigned long long)ref_cache_misses,
                   ref_cache.size());
        }
        cuda::arena.print_stats();
        if (dpo_upload_interval > 0 || !g_upload_script.empty())
            trigger_upload(step, "dpo", /*async_mode=*/false);
    }

    // ═══════════════════════════════════════════════════════════════════════
    // Stage 5: RL — GRPO-lite with rule-based verifier (coding & math)
    //
    // Per training step:
    //   1. Sample N completions per prompt from the policy (top-k + temp).
    //   2. Decode code, run rule-based verifier (sandboxed subprocess + nonce).
    //   3. Group-normalised advantage A[g] = (r - mean)/(std+eps) per prompt.
    //   4. Per-token KL penalty vs reference: r_t = clamp(loss_pol - loss_ref, -20, 20).
    //   5. Backprop CE gradient scaled by (A[g] - beta*(1 - exp(r_t))) / (G * Nt[g]).
    // ═══════════════════════════════════════════════════════════════════════
    else if (g_stage == 5) {
        auto rl_samples = load_rl_data(g_rl_dir, tok, g_max_seq);
        if (rl_samples.empty()) {
            fprintf(stderr, "[ERR] No RL data found in %s\n", g_rl_dir.c_str());
            return 1;
        }

        // Reference model (frozen) for the KL penalty.
        std::string ref_path = g_ref_model.empty() ? g_base_model : g_ref_model;
        std::vector<cuda::CudaTensor> ref_params;
        try {
            ref_params = load_model(ref_path);
        } catch (const std::exception& e) {
            fprintf(stderr, "[ERR][RL] Failed to load reference model %s: %s\n",
                    ref_path.c_str(), e.what());
            return 1;
        }
        printf("[RL] Reference model: %s\n", ref_path.c_str());

        cuda::sync_compute();
        init_posttrain_arena();

        const int ddp_w = ddp_world();
        const int ddp_r = ddp_rank();
        const size_t global_bs = (size_t)g_batch_size * (size_t)ddp_w;
        if (rl_samples.size() < global_bs) {
            fprintf(stderr, "[ERR][RL] Dataset has only %zu tasks (< global_bs=%zu); cannot run 1 step.\n",
                    rl_samples.size(), global_bs);
            return 1;
        }

        int total_steps = (int)((size_t)g_epochs * rl_samples.size() / global_bs);
        if (total_steps < 1) total_steps = 1;
        if (g_max_steps > 0) total_steps = std::min(total_steps, g_max_steps);

        if (ddp_w > 1) g_rl_workdir += "/rank-" + std::to_string(ddp_r);
        fs::create_directories(g_rl_workdir);

        auto t_last_log = Clock::now();
        int step = start_step;
        float running_loss = 0.0f, running_rew = 0.0f;
        int   steps_since_log = 0;
        uint64_t toks_since_log = 0;

        // PLAN_05 Package F: hidden-only forward returning an owning [B*S, D] tensor
        // allocated outside any rewound sub-scope (safe under both arena and cudaMalloc fallback).
        auto forward_hidden = [&](std::vector<cuda::CudaTensor>& p,
                                  const cuda::CudaTensor& d_tok_in, int B, int S) {
            ts::FwdCache cache;
            st.dims.B = B; st.dims.S = S;
            (void)ts::forward(p, d_tok_in, st.dims, rope_cos, rope_sin, cache);
            cuda::CudaTensor hidden = std::move(cache.x_final);
            hidden.ndim = 2;
            hidden.shape[0] = (int64_t)B * (int64_t)S;
            hidden.shape[1] = (int64_t)D_MODEL;
            hidden.shape[2] = 1;
            hidden.shape[3] = 1;
            hidden.init_contiguous_strides();
            return hidden;
        };

        // Forward + logits (no grad) for reference log-prob & baseline rollout sampling.
        auto forward_logits = [&](std::vector<cuda::CudaTensor>& p,
                                  const cuda::CudaTensor& d_tok_in, int B, int S) {
            ts::FwdCache cache;
            st.dims.B = B; st.dims.S = S;
            cuda::CudaTensor x = ts::forward(p, d_tok_in, st.dims,
                                             rope_cos, rope_sin, cache);
            cuda::CudaTensor logits = cuda::matmul_transb(x, p[0]);
            return logits;
        };

        for (int epoch = start_epoch; epoch < g_epochs && !g_stop; epoch++) {
            // Same seed on every rank => same shuffle => disjoint slices.
            std::mt19937 rng(42 + epoch);
            std::shuffle(rl_samples.begin(), rl_samples.end(), rng);

            size_t bi_start = (epoch == start_epoch) ? start_sample_idx : 0;
            bi_start = (bi_start / global_bs) * global_bs;

            for (size_t bi = bi_start; bi + global_bs <= rl_samples.size() && !g_stop;
                 bi += global_bs) {
                if (g_max_steps > 0 && step >= g_max_steps) break;
                cuda::arena.reset();

                const size_t base = bi + (size_t)ddp_r * (size_t)g_batch_size;
                const int P = g_batch_size;      // prompts in this batch
                const int N = g_rl_n_samples;    // samples per prompt
                const int G = P * N;             // total sequences

                // ── 1. Sample N completions per prompt ──────────────────────
                std::vector<std::vector<int>> seq_tokens(G);
                std::vector<int> plen(G), gen_len(G, 0);
                int max_prompt = 0;
                for (int p = 0; p < P; p++) {
                    auto& s = rl_samples[base + p];
                    int m = std::min((int)s.prompt_tokens.size(), g_max_seq - 1);
                    max_prompt = std::max(max_prompt, m);
                    for (int n = 0; n < N; n++) {
                        int g = p * N + n;
                        seq_tokens[g].assign(s.prompt_tokens.begin(),
                                             s.prompt_tokens.begin() + m);
                        plen[g] = (int)seq_tokens[g].size();
                    }
                }
                const int seq_cap = std::min(g_max_seq, MAX_SEQ_LEN);
                int gen_steps = std::max(1, std::min(g_rl_max_new, seq_cap - max_prompt));
                int Lmax = max_prompt + gen_steps;
                std::vector<int> tok_buf((size_t)G * Lmax, TOK_PAD);
                for (int g = 0; g < G; g++)
                    for (int i = 0; i < plen[g]; i++)
                        tok_buf[(size_t)g * Lmax + i] = seq_tokens[g][i];

                std::vector<int> alive(G, 1);
                std::vector<int> next_tok(G);
                std::vector<act_t> gathered_logits((size_t)G * MODEL_VOCAB);
                std::mt19937 sampler_rng(1234 + step + ddp_r);

                // Allocate [G, V] gathered-logits buffer ONCE below the rollout ArenaScope
                // so all `gen_steps` token iterations reuse the exact same arena memory!
                cuda::CudaTensor d_rows({(int64_t)G, (int64_t)MODEL_VOCAB}, cuda::kActDType);
                for (int t = 0; t < gen_steps; t++) {
                    int L = max_prompt + t;
                    // Cap rollout sub-batch tokens <= 4096 so L -> 2048 stays <=16.5 GB on 24 GB GPUs
                    // while producing bit-identical sampled tokens.
                    const int gen_mg_cap = std::max(1, 4096 / std::max(1, L));
                    for (int g0 = 0; g0 < G; g0 += gen_mg_cap) {
                        cuda::ArenaScope scope;
                        int mg = std::min(gen_mg_cap, G - g0);
                        std::vector<int> tok_slice((size_t)mg * L);
                        std::vector<int> sub_row_idx(mg);
                        for (int j = 0; j < mg; j++) {
                            int g = g0 + j;
                            for (int i = 0; i < L; i++)
                                tok_slice[(size_t)j * L + i] = tok_buf[(size_t)g * Lmax + i];
                            sub_row_idx[j] = (j * L) + plen[g] + t - 1;
                        }
                        auto d_tok_rs  = cuda::CudaTensor::from_host(tok_slice.data(), {mg, L});
                        if (g_rl_gather_hidden) {
                            // PLAN_05 §7: gather selected hidden states [mg, D] BEFORE LM-head projection
                            auto hidden  = forward_hidden(params, d_tok_rs, mg, L);
                            auto indices = cuda::CudaTensor::from_host(sub_row_idx.data(), {mg});
                            cuda::CudaTensor picked({(int64_t)mg, (int64_t)D_MODEL}, cuda::kActDType);
                            launch_gather_logits_rows((const act_t*)hidden.data,
                                                      (const int*)indices.data,
                                                      (act_t*)picked.data,
                                                      mg, D_MODEL,
                                                      cuda::ctx.compute_stream);
                            auto out = cuda::slice_rows_2d(d_rows, g0, mg);
                            cuda::matmul_into(out, picked, params[0], false, true, 0.0f);
                        } else {
                            auto logits    = forward_logits(params, d_tok_rs, mg, L);
                            auto d_row_idx = cuda::CudaTensor::from_host(sub_row_idx.data(), {mg});
                            launch_gather_logits_rows((const act_t*)logits.data,
                                                      (const int*)d_row_idx.data,
                                                      ((act_t*)d_rows.data) + (size_t)g0 * MODEL_VOCAB,
                                                      mg, MODEL_VOCAB,
                                                      cuda::ctx.compute_stream);
                        }
                    }
                    d_rows.copy_to_host(gathered_logits);

                    sample_top_k_host(gathered_logits, alive, next_tok,
                                      G, MODEL_VOCAB, g_rl_temp, g_rl_top_k,
                                      sampler_rng);

                    bool any_alive = false;
                    for (int g = 0; g < G; g++) {
                        if (!alive[g]) continue;
                        int gidx = plen[g] + t;
                        if (gidx < Lmax) tok_buf[(size_t)g * Lmax + gidx] = next_tok[g];
                        gen_len[g]++;
                        if (next_tok[g] == TOK_EOS || next_tok[g] == TOK_END || next_tok[g] == TOK_BOS)
                            alive[g] = 0;
                        else
                            any_alive = true;
                    }
                    if (!any_alive) break;
                }
                // Finalise sequences (prompt + completion).
                for (int g = 0; g < G; g++) {
                    seq_tokens[g].resize(plen[g] + gen_len[g]);
                    for (int i = 0; i < gen_len[g]; i++)
                        seq_tokens[g][plen[g] + i] = tok_buf[(size_t)g * Lmax + plen[g] + i];
                }

                // ── 2. Decode + run rule-based verifier ─────────────────────
                std::string req_path = g_rl_workdir + "/req.jsonl";
                std::string rew_path = g_rl_workdir + "/reward.jsonl";
                {
                    std::ofstream rf(req_path);
                    auto esc = [](const std::string& x) {
                        std::string o;
                        o.reserve(x.size() + 16);
                        for (unsigned char c : x) {
                            if (c == '"' || c == '\\') { o += '\\'; o += (char)c; }
                            else if (c == '\n') o += "\\n";
                            else if (c == '\r') o += "\\r";
                            else if (c == '\t') o += "\\t";
                            else if (c == '\b') o += "\\b";
                            else if (c == '\f') o += "\\f";
                            else if (c < 0x20u) {
                                char ubuf[8];
                                snprintf(ubuf, sizeof(ubuf), "\\u%04x", (unsigned)c);
                                o += ubuf;
                            } else {
                                o += (char)c;
                            }
                        }
                        return o;
                    };
                    for (int g = 0; g < G; g++) {
                        int p = g / N;
                        auto& s = rl_samples[base + p];
                        std::vector<TokenID> comp;
                        for (size_t k = (size_t)plen[g]; k < seq_tokens[g].size(); k++) {
                            int tid = seq_tokens[g][k];
                            if (tid == TOK_EOS || tid == TOK_END || tid == TOK_BOS || tid == TOK_PAD)
                                break;
                            comp.push_back((TokenID)tid);
                        }
                        // Preserve <|think|>...<|/think|> so rl_verifier.py strip_think() cleanly removes CoT!
                        std::string code = tok.decode(comp, false);
                        std::string lang_out = s.lang.empty() ? "en" : s.lang;
                        rf << "{\"id\":" << g
                           << ",\"lang\":\"" << esc(lang_out) << "\""
                           << ",\"task\":\"" << esc(s.task) << "\""
                           << ",\"code\":\"" << esc(code) << "\""
                           << ",\"input\":\"" << esc(s.mock_input) << "\""
                           << ",\"expected\":\"" << esc(s.expected_output) << "\""
                           << ",\"tests\":\"" << esc(s.tests) << "\""
                           << ",\"setup\":\"" << esc(s.setup) << "\"}\n";
                    }
                    rf.close();
                }
                std::string cmd = g_verifier_cmd + " " + shell_quote(req_path) + " " + shell_quote(rew_path);
                std::remove(rew_path.c_str()); // do not reuse rewards from a prior batch
                int rc = system(cmd.c_str());
                bool ver_failed = (rc != 0);
#ifdef USE_DDP
                if (g_use_ddp) {
                    ver_failed = cuda::ddp::allreduce_scalar_max(ver_failed ? 1.0f : 0.0f) > 0.5f;
                }
#endif
                if (ver_failed) {
                    fprintf(stderr, "[RL][ERROR] verifier failed (local rc=%d); stopping cleanly across all ranks\n", rc);
                    g_stop = true;
                    break;
                }

                std::vector<float> rewards(G, 0.0f);
                {
                    std::ifstream wf(rew_path);
                    std::string line;
                    while (std::getline(wf, line)) {
                        auto idp = line.find("\"id\":");
                        auto rp = line.find("\"reward\":");
                        if (idp == std::string::npos || rp == std::string::npos) continue;
                        long id = std::strtol(line.c_str() + idp + 5, nullptr, 10);
                        float r = (float)std::strtod(line.c_str() + rp + 9, nullptr);
                        if (id >= 0 && id < G) rewards[id] = r;
                    }
                }

                // ── 3. Group-normalised advantage ───────────────────────────
                std::vector<float> adv(G, 0.0f);
                for (int p = 0; p < P; p++) {
                    float mean = 0.0f;
                    for (int n = 0; n < N; n++) mean += rewards[p * N + n];
                    mean /= (float)N;
                    float var = 0.0f;
                    for (int n = 0; n < N; n++) {
                        float d = rewards[p * N + n] - mean;
                        var += d * d;
                    }
                    var /= (float)N;
                    float stdv = sqrtf(var) + 1e-8f;
                    for (int n = 0; n < N; n++)
                        adv[p * N + n] = (rewards[p * N + n] - mean) / stdv;
                }

                // ── 4+5. Token matrix, per-token KL, scaled backprop ────────
                int S = 0;
                for (int g = 0; g < G; g++)
                    S = std::max(S, plen[g] + gen_len[g]);
                if (S < 1) S = 1;
                if (S > g_max_seq) S = g_max_seq;

                std::vector<int> tok_mat((size_t)G * S, TOK_PAD);
                std::vector<int> tgt_mat((size_t)G * S, TOK_PAD);
                std::vector<float> mask((size_t)G * S, 0.0f);
                std::vector<int> Nt(G, 0);
                for (int g = 0; g < G; g++) {
                    int real_end = std::min(plen[g] + gen_len[g], S);
                    for (int i = 0; i < real_end; i++)
                        tok_mat[(size_t)g * S + i] = seq_tokens[g][i];
                    // Loss at positions [plen-1, real_end-2] predicts the
                    // completion tokens (the last one is EOS if the model
                    // stopped). This is exactly the sampled-token log-prob.
                    int start_pred = plen[g] - 1;
                    int end_pred = real_end - 2;
                    for (int i = 0; i < real_end; i++) {
                        tgt_mat[(size_t)g * S + i] = (i + 1 < real_end)
                            ? seq_tokens[g][i + 1] : TOK_EOS;
                        if (i >= start_pred && i <= end_pred) {
                            mask[(size_t)g * S + i] = 1.0f;
                            Nt[g]++;
                        }
                    }
                }

                // Micro-batch across G so mg * S <= 2048 tokens per forward/backward pass:
                //   - S <= 512:  rl_mg_cap >= 4 (all G=4 rollouts run in 1 pass, zero overhead)
                //   - S == 2048: rl_mg_cap == 1 (peak VRAM ~15.6 GB instead of ~27.1 GB OOM on 24 GB GPUs!)
                const int BS = G * S;
                const int rl_mg_cap = std::max(1, 2048 / std::max(1, S));

                // 4a. Reference per-token loss for the KL term (freed before policy FwdCache).
                std::vector<float> h_ref((size_t)BS, 0.0f);
                for (int g0 = 0; g0 < G; g0 += rl_mg_cap) {
                    cuda::ArenaScope scope;
                    int mg = std::min(rl_mg_cap, G - g0);
                    int mBS = mg * S;
                    auto d_sub_tok  = cuda::CudaTensor::from_host(tok_mat.data() + (size_t)g0 * S, {mg, S});
                    auto d_sub_tgt  = cuda::CudaTensor::from_host(tgt_mat.data() + (size_t)g0 * S, {mg, S});
                    auto d_sub_mask = cuda::CudaTensor::from_host(mask.data()    + (size_t)g0 * S, {mg, S});
                    auto ref_logits = forward_logits(ref_params, d_sub_tok, mg, S);
                    cuda::CudaTensor ref_loss({(int64_t)mBS}, cuda::DType::F32);
                    launch_ce_fwd_only((const act_t*)ref_logits.data, (const int*)d_sub_tgt.data,
                                       (const float*)d_sub_mask.data,
                                       (float*)ref_loss.data, nullptr,
                                       mBS, MODEL_VOCAB, cuda::ctx.compute_stream);
                    float* staged_ref = cuda::ctx.stage_loss_d2h_async((const float*)ref_loss.data, (size_t)mBS);
                    if (staged_ref) {
                        cuda::ctx.wait_loss_ready();
                        std::memcpy(h_ref.data() + (size_t)g0 * S, staged_ref, (size_t)mBS * sizeof(float));
                    } else {
                        cudaMemcpy(h_ref.data() + (size_t)g0 * S, ref_loss.data,
                                   (size_t)mBS * sizeof(float), cudaMemcpyDeviceToHost);
                    }
                }

                // 4b+5. Policy forward + fused CE + KL-scaled backward (accumulated across chunks).
                //   r_t     = logp_ref - logp_pol = loss_pol - loss_ref
                //   scale_t = (A[g] - beta*(1 - exp(r_t))) / Nt[g]
                double loss_sum = 0.0;
                int mask_count = 0;

                for (int g0 = 0; g0 < G; g0 += rl_mg_cap) {
                    cuda::ArenaScope scope;
                    int mg = std::min(rl_mg_cap, G - g0);
                    int mBS = mg * S;
                    auto d_sub_tok  = cuda::CudaTensor::from_host(tok_mat.data() + (size_t)g0 * S, {mg, S});
                    auto d_sub_tgt  = cuda::CudaTensor::from_host(tgt_mat.data() + (size_t)g0 * S, {mg, S});
                    auto d_sub_mask = cuda::CudaTensor::from_host(mask.data()    + (size_t)g0 * S, {mg, S});

                    ts::FwdCache cache;
                    st.dims.B = mg; st.dims.S = S;
                    cuda::CudaTensor x_final = ts::forward(params, d_sub_tok, st.dims,
                                                           rope_cos, rope_sin, cache);
                    cuda::CudaTensor d_logits({(int64_t)mBS, (int64_t)MODEL_VOCAB}, cuda::kActDType);
                    {
                        cuda::ArenaScope logits_scope;
                        auto pol_logits = cuda::matmul_transb(x_final, params[0]);
                        cuda::CudaTensor pol_loss({(int64_t)mBS}, cuda::DType::F32);
                        launch_ce_fwd_only((const act_t*)pol_logits.data, (const int*)d_sub_tgt.data,
                                           (const float*)d_sub_mask.data,
                                           (float*)pol_loss.data, nullptr,
                                           mBS, MODEL_VOCAB, cuda::ctx.compute_stream);

                        std::vector<float> h_pol(mBS);
                        float* staged_pol = cuda::ctx.stage_loss_d2h_async((const float*)pol_loss.data, (size_t)mBS);
                        if (staged_pol) {
                            cuda::ctx.wait_loss_ready();
                            std::memcpy(h_pol.data(), staged_pol, (size_t)mBS * sizeof(float));
                        } else {
                            cudaMemcpy(h_pol.data(), pol_loss.data,
                                       (size_t)mBS * sizeof(float), cudaMemcpyDeviceToHost);
                        }

                        std::vector<float> sub_scale(mBS, 0.0f);
                        for (int j = 0; j < mg; j++) {
                            int g = g0 + j;
                            int nt = Nt[g];
                            if (nt <= 0) continue;
                            const float inv_g_nt = 1.0f / ((float)G * (float)nt);
                            for (int i = 0; i < S; i++) {
                                int sub_idx = j * S + i;
                                int glb_idx = g * S + i;
                                if (mask[glb_idx] <= 0.0f) continue;
                                float r_t = h_pol[sub_idx] - h_ref[glb_idx];
                                float r_t_clamped = fmaxf(-20.0f, fminf(20.0f, r_t));
                                sub_scale[sub_idx] = (adv[g] - g_rl_beta * (1.0f - expf(r_t_clamped))) * inv_g_nt;
                                loss_sum += h_pol[sub_idx];
                                mask_count++;
                            }
                        }

                        auto d_scale = cuda::CudaTensor::from_host(sub_scale.data(), {mBS});
                        launch_ce_fwd_bwd_scaled((const act_t*)pol_logits.data, (const int*)d_sub_tgt.data,
                                                 (const float*)d_sub_mask.data,
                                                 1.0f, (const float*)d_scale.data,
                                                 nullptr, nullptr, (act_t*)d_logits.data,
                                                 mBS, MODEL_VOCAB, cuda::ctx.compute_stream);
                    }

                    // Accumulate directly into st.grads & FP32 embed_accum across chunks (zero duplicate chunk_grads VRAM!)
                    const bool is_first_chunk = (g0 == 0);
                    const bool is_last_chunk  = (g0 + mg >= G);
                    auto dx_final = cuda::matmul(d_logits, params[0]);
                    cuda::matmul_into(st.grads.embed_accum, d_logits, x_final, true, false,
                                      is_first_chunk ? 0.0f : 1.0f);
                    ts::backward(params, d_sub_tok, x_final, dx_final, st.dims,
                                 rope_cos, rope_sin, cache, st.grads,
                                 /*accum_grads=*/!is_first_chunk,
                                 /*finalize_embed=*/is_last_chunk);
                }
                float loss_val = mask_count > 0 ? (float)(loss_sum / mask_count) : 0.0f;

#ifdef USE_DDP
                ddp_allreduce(st.grads);
#endif
                float lr = sched_lr(step, total_steps);
                optimizer_step_fused(st, lr, 0.005f, step);

                step++;
                float mean_rew = 0.0f;
                for (float r : rewards) mean_rew += r;
                mean_rew /= (float)G;
                running_loss += loss_val;
                running_rew += mean_rew;
                steps_since_log++;
                toks_since_log += (uint64_t)G * (uint64_t)S * (uint64_t)ddp_w;

                if (step % g_log_every == 0) {
#ifdef USE_DDP
                    if (!g_use_ddp || cuda::ddp::is_main())
#endif
                    {
                        auto now = Clock::now();
                        double dt = std::chrono::duration<double>(now - t_last_log).count();
                        printf("[RL] ep=%d step=%d/%d loss=%.4f reward=%.3f lr=%.2e %.1f tok/s\n",
                               epoch + 1, step, total_steps,
                               running_loss / (float)std::max(1, steps_since_log),
                               running_rew  / (float)std::max(1, steps_since_log),
                               lr, dt > 0.0 ? (double)toks_since_log / dt : 0.0);
                        t_last_log = now;
                    }
                    running_loss = 0.0f; running_rew = 0.0f;
                    steps_since_log = 0; toks_since_log = 0;
                }
                if (step % g_save_every == 0)
                    save_stage_checkpoint("_rl", step, epoch, bi + global_bs);
                if (rl_upload_interval > 0 && step % rl_upload_interval == 0)
                    trigger_upload(step, "rl", /*async_mode=*/true);
            }
        }
        save_stage_checkpoint("_rl_final", step, g_epochs, 0);
        printf("\n[DONE] RL complete. %d steps.\n", step);
        cuda::arena.print_stats();
        if (rl_upload_interval > 0 || !g_upload_script.empty())
            trigger_upload(step, "rl", /*async_mode=*/false);
    }

    // Explicit deterministic GPU teardown before static destructor phase.
    // Sync all GPU streams first (essential for non-main DDP ranks under --ddp_event_handoff).
    cuda::sync();
    st.mt_opt.destroy();
    st.grads = ts::Grads{};
    opt_v.clear();
    opt_m.clear();
    master_params.clear();
    params.clear();
    cudaFree(rope_cos);
    cudaFree(rope_sin);
    cudaFree(rope_cos_local);
    cudaFree(rope_sin_local);
    cuda::arena.destroy();
#ifdef USE_DDP
    if (g_use_ddp) cuda::ddp::shutdown();
#endif
    cuda::nvml_shutdown();
    cuda::ctx.destroy();
    return 0;
}
