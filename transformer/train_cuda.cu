// =============================================================================
// train_cuda.cu — Tier A 1.37B 6-Language Transformer Pretraining (CUDA GPU)
//
// Architecture: GQA + Hybrid SWA 3:1 + Dual-RoPE + QK-Norm + RMSNorm + SwiGLU
//   Default: D=2048, L=26, NQH=32, NKV=8, DH=64, FFN=5632, V=98304 (6-lang)
//   Runtime-configurable via --arch_config (config_1b.json / config_1b_128k.json)
//
// Key features:
//   - Native BF16 (sm_80+) / FP16 (sm_75) + optional FP8 cuBLASLt GEMMs (sm_89+)
//   - Tiled WMMA FlashAttention-2 with intra-document masking & SWA 3:1
//   - Per-layer activation checkpointing + chunked LM-head CE + Z-loss
//   - Hybrid Muon (2D) + Multi-Tensor AdamW (1D/embed) & WSD/Cosine schedules
//   - Multi-GPU DDP via NCCL (--ddp flag)
// =============================================================================

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <ctime>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <csignal>
#ifndef _WIN32
#include <sys/wait.h>
#endif
#include <random>
#include <algorithm>

#include "cuda/cuda_tensor.h"
#include "cuda/cuda_context.h"
#include "cuda/cuda_ops.h"
#include "cuda/cuda_kernels.cuh"
#include "cuda/cuda_monitor.h"
#include "bpe/bpe_tokenizer.h"
#include "transformer/model_config.h"
#include "transformer/arch_runtime.h"
#include "transformer/pretrain_dataset.h"
#include "transformer/safetensors.h"
#include "transformer/train_step.cuh"
#include "transformer/adamw_cuda.cuh"
#include "transformer/muon_cuda.cuh"
#include "cuda/ce_embed_kernels.cuh"

#ifdef USE_DDP
#include "cuda/cuda_ddp.h"
#endif

namespace fs = std::filesystem;
using Clock = std::chrono::high_resolution_clock;

// ─── Architecture (runtime-configurable via --arch_config) ────────────────
// Defaults = Tier A 1.37B 6-lang (D=2048, L=26, GQA 32Q:8KV, FFN=5632, V=98304).
// The literals below are placeholders; sync_arch() always overwrites them from
// g_arch, whose single source of truth lives in transformer/model_config.h.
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
static std::string g_data_dir       = "data/corpus_180b_6lang";
static std::string g_checkpoint_dir = "checkpoints";
static std::string g_vocab_dir      = "vocab_10";
static std::string g_bpe_path       = "";  // empty = use vocab_dir text format
static std::string g_optimizer      = "adamw"; // "adamw" or "muon" (Muon 2D + AdamW 1D/embed)
static float g_muon_beta            = 0.95f;   // Muon Nesterov momentum beta
static float g_muon_lr_mult         = 1.0f;    // Muon LR multiplier vs --lr (Moonlight scaling aligns at 1.0)
static int   g_muon_ns_steps        = 5;       // Quintic Newton-Schulz iterations
static std::string g_lr_schedule    = "cosine";// "cosine" or "wsd" (Warmup-Stable-Decay)
static std::string g_wsd_decay_shape = "sqrt"; // "sqrt" (1-sqrt(p)), "cosine", or "linear"
static uint64_t g_wsd_warmup_tokens = 0;       // 0 = auto (min(2%, 1.5B) for WSD; min(1%, 20M) for cosine)
static uint64_t g_wsd_decay_tokens  = 0;       // 0 = auto (10% of total for WSD)
static float g_min_lr_override      = -1.0f;   // <0 = auto (0.0 for WSD, 0.1*g_lr for cosine)
static std::string g_curriculum_spec = "";     // "" = legacy single/2-phase; "100b" preset; or "seq:toks[@theta],..."
static uint64_t g_max_tokens        = 2'000'000'000ULL;
static bool g_max_tokens_explicit   = false;
// Preserve the old cosine phase when extending the 10B run. Persist the
// first extension point so subsequent resumes follow the same curve.
static uint64_t g_extension_anchor = 0;
static int g_batch_size             = 8;   // T4 16GB fits 8 easily for 100M
static int g_max_seq                = 2048;  // constant 2048 (no curriculum)
static int g_grad_accum             = 1;     // micro-batches per optimizer step (overridden if g_global_batch_tokens > 0)
static uint64_t g_global_batch_tokens = 0;   // 0 = use --grad_accum; >0 = auto-compute grad_accum to hold global batch constant
static int g_ce_chunk_size          = 2048;  // chunk size for LM-head + fused CE (0 = unchunked)
static float g_z_loss_coeff         = 1e-4f; // PaLM/Gemma Z-loss coeff (0.0f = disabled)
static bool g_doc_mask              = true;  // intra-document attention mask + RoPE position reset at doc boundaries
static std::string g_clkt_manifest  = "";    // P3/P4: optional CLKT 5D manifest JSON path
static bool g_clkt_debug_mask       = false; // P3.06: verify doc_id/pos_id/mask invariants per PairSpan
static std::string g_clkt_eval_probes = "";  // P5.01: dev probes JSONL for phase-end CLKT eval gate
static std::string g_clkt_eval_unseen = "";  // P5.01: unseen control JSONL for phase-end CLKT eval gate
static std::string g_clkt_eval_out    = "";  // P5.01: output directory for CLKT phase eval reports
static bool        g_eval_6lang_suite = false; // Stage 6: run unified 6-pillar eval_6lang_suite.py at end of training
static std::string g_eval_retention_baseline = ""; // Stage 6: optional Before-DAPT ckpt for eval_dapt_retention
static std::string g_eval_6lang_out   = "";  // Stage 6: output directory for unified 6-pillar suite report

static inline bool infer_bin_is_python(const std::string& p) {
    return p.size() >= 3 && p.compare(p.size() - 3, 3, ".py") == 0;
}
static uint64_t g_clkt_tokens_read      = 0; // P3.07: total slot tokens read (incl. skipped/PAD)
static uint64_t g_clkt_tokens_exposed   = 0; // P3.07/P4.07: non-PAD input tokens committed (5D budget unit)
static uint64_t g_clkt_tokens_loss      = 0; // P3.07: valid next-token loss targets committed
static uint64_t g_clkt_pairs_complete   = 0; // P3.07: intact pairs consumed from dataset
static uint64_t g_clkt_pairs_committed  = 0; // P3.07: intact pairs participating in committed optimizer steps
static uint64_t g_seed                  = 42; // BUG-09: end-to-end base seed for weights, data, shuffle
static uint64_t g_ckpt_generation       = 0;  // BUG-10: unified atomic checkpoint generation counter
static std::string g_pending_gate_tag   = ""; // BUG-26: persisted phase/final gate obligation across crashes
static uint64_t    g_pending_gate_gen   = 0;
static int         g_pending_gate_seq   = 0;
static int         g_pending_gate_step  = 0;
static std::string g_pending_gate_model = "";

static inline uint64_t clkt_mix64(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
static bool g_use_fp8               = false; // enable FP8 cuBLASLt GEMM on the 7 hidden linear projections/layer (sm_89+)
static bool g_fp8_fast_accum        = false; // optional CUBLASLT_MATMUL_DESC_FAST_ACCUM (false = full FP32 accum)
enum class GradCkptMode { Off, On, Auto };
static GradCkptMode g_grad_ckpt     = GradCkptMode::Auto;
static const char* grad_ckpt_mode_name(GradCkptMode m) {
    if (m == GradCkptMode::On)  return "on";
    if (m == GradCkptMode::Off) return "off";
    return "auto";
}
static bool g_resume                = false;
static bool g_use_ddp               = false;
static int  g_num_gpus              = 0;    // 0 = auto-detect

// ─── AdamW hyperparams ─────────────────────────────────────────────────────
// LR lowered from 3e-4 -> 2e-4 -> 1.5e-4: at seq_len=512+ the model showed
// sustained slow-creep drift (EMA rising monotonically once LR hits its
// cosine-scheduled plateau) across 2 independent resume sessions from
// tokens ~724M. The cumulative nature of the drift (many small steps in a
// consistent wrong direction, detectable only over 30+ steps) indicates
// the LR is simply too high for this region of the data at this context
// length, not a single-batch spike event. The auto-decay mechanism below
// (Fix 3) provides an additional safety net for any remaining drift.
// ─── Safety mode ───────────────────────────────────────────────────────────
enum class SafetyMode { Legacy, Light, Adaptive };
static SafetyMode g_safety = SafetyMode::Light;
static const char* safety_mode_name(SafetyMode m) {
    if (m == SafetyMode::Legacy) return "legacy";
    if (m == SafetyMode::Adaptive) return "adaptive";
    return "light";
}

// ─── Learning rate ─────────────────────────────────────────────────────────
// Light mode default: 3e-4 (same as the 731M-token run that produced good
// results). Legacy mode: 1.5e-4 (was tightened after observing drift in the
// 256→512 phase transition with the old codebase).
// NOTE: both can be overridden with --lr.
static float g_lr          = 3e-4f;
static float g_beta1       = 0.9f;
static float g_beta2       = 0.95f;
static float g_eps         = 1e-8f;
static float g_wd          = 0.1f;
// Tightened from 1.0 -> 0.5: FP16 gradients clip too loosely at 1.0,
// letting occasional bad batches (e.g. corrupted-tokenization tails from
// long JA/KO lines) push large updates through before being caught.
static float g_grad_clip   = 0.5f;
// FP16 loss scaling. d_logits is scaled by (g_loss_scale / tok_count) and
// stored as FP16, so the effective survival threshold for a softmax entry is
//     p > 5.96e-8 * tok_count / g_loss_scale      (5.96e-8 = min FP16 subnormal)
// With the old default of 1.0 and B=35,S=256 (tok_count=8960) that threshold is
// p > 5.3e-4, while the median softmax probability for a 65536-vocab model is
// ~4.5e-6 — i.e. ~99.6% of the gradient silently flushes to zero. Default is
// therefore 4096, which puts the threshold at ~1.3e-7 and preserves the signal.
// Do not lower this without re-deriving the bound above.
#ifdef USE_BF16
static float g_loss_scale  = 1.0f;    // BF16 has full FP32 exponent range -> loss scaling unnecessary
#else
static float g_loss_scale  = 4096.0f; // FP16 dynamic loss scaling (keeps softmax grads > subnormal floor)
#endif
// Identifies which tokenizer produced the ids a checkpoint was trained on.
static uint64_t g_tok_fingerprint = 0;

// ─── Checkpoint config ─────────────────────────────────────────────────────
static int g_save_every    = 500;
static int g_log_every     = 10;
static int g_upload_every  = 0;      // 0 = disabled; N = upload ckpt to GDrive every N steps
static std::string g_upload_script = ""; // path to upload script
static bool g_upload_on_phase_end  = true; // save & synchronously upload ckpt when a context phase finishes
static bool g_vram_probe_on_switch = true; // probe GPU VRAM before escalating seq_len; stop cleanly if OOM
static int g_debug_steps   = 0;      // 0 = disabled; N = forward NaN debug steps (ts::g_debug_fwd_count)

// ─── Eval-during-training config ────────────────────────────────────────────
static uint64_t g_eval_every_tokens = 0;       // 0=disabled; run inference every N tokens
static std::string g_eval_infer_bin = "./build_infer/infer";  // path to infer binary
static uint64_t g_next_eval_tokens  = 0;       // next milestone for eval

// ─── Global state ──────────────────────────────────────────────────────────
static volatile bool g_stop_requested = false;
static uint64_t g_tokens_processed = 0;
static int g_current_phase = 0;
static float gnorm_ema           = 0.0f;
static float lr_adaptive_factor  = 1.0f;

void signal_handler(int) { g_stop_requested = true; }

// ─── Helpers ───────────────────────────────────────────────────────────────
static std::string shell_quote(const std::string& s) {
    std::string out = "'";
    for (char c : s) {
        if (c == '\'') out += "'\\''";
        else out += c;
    }
    out += "'";
    return out;
}

// BUG-06 / P4.07: Placed AFTER g_tokens_processed, g_eval_infer_bin, and shell_quote() declarations.
static inline uint64_t budget_progress() {
    return !g_clkt_manifest.empty() ? g_clkt_tokens_exposed : g_tokens_processed;
}

// BUG-26: Atomic persistence for pending phase/final evaluation obligations across crashes.
static bool write_pending_gate_file(const std::string& ckpt_dir,
                                    const std::string& tag,
                                    uint64_t ckpt_gen,
                                    int seq, int step, uint64_t tokens,
                                    const std::string& model_path) {
    if (tag.empty()) return true;
    const std::string ppath = ckpt_dir + "/clkt_pending_gate.txt";
    const std::string ptmp  = ppath + ".tmp";
    std::ofstream pf(ptmp, std::ios::binary | std::ios::trunc);
    if (!pf) return false;
    pf << "pending_gate_tag=" << tag << "\n"
       << "pending_gate_gen=" << ckpt_gen << "\n"
       << "pending_gate_seq=" << seq << "\n"
       << "pending_gate_step=" << step << "\n"
       << "pending_gate_tokens=" << tokens << "\n"
       << "pending_gate_model=" << model_path << "\n";
    pf.flush();
    bool ok = pf.good();
    pf.close();
    if (!ok) return false;
    std::error_code ec;
    fs::rename(ptmp, ppath, ec);
    return !ec;
}

static void clear_pending_gate_file(const std::string& ckpt_dir) {
    g_pending_gate_tag.clear();
    g_pending_gate_gen   = 0;
    g_pending_gate_seq   = 0;
    g_pending_gate_step  = 0;
    g_pending_gate_model.clear();
    std::error_code ec;
    fs::remove(ckpt_dir + "/clkt_pending_gate.txt", ec);
}

static bool gate_file_passed_for_gen(const std::string& gate_path, uint64_t expected_gen) {
    if (!fs::exists(gate_path)) return false;
    std::ifstream gf(gate_path);
    if (!gf) return false;
    std::string line, status;
    uint64_t file_gen = 0;
    bool has_gen = false;
    while (std::getline(gf, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.rfind("status=", 0) == 0) status = line.substr(7);
        else if (line.rfind("ckpt_gen=", 0) == 0) {
            try { file_gen = std::stoull(line.substr(9)); has_gen = true; } catch (...) { return false; }
        }
    }
    if (status != "passed") return false;
    if (expected_gen > 0 && (!has_gen || file_gen != expected_gen)) return false;
    return true;
}

// BUG-06 / BUG-02 / BUG-20 / BUG-26 / P5.01-P5.02: Phase-end & final CLKT dev evaluation gate with atomic status file.
// Returns 0 = passed, 1 = failed, 2 = incomplete, 3 = inconclusive, 4 = failed_threshold.
static int run_clkt_eval(const std::string& ckpt_dir,
                         const std::string& model_path,
                         const std::string& cfg_path,
                         int phase_seq, int step, uint64_t progress_tokens,
                         const std::string& phase_tag,
                         uint64_t ckpt_gen = 0,
                         bool gpu_vram_free = false) {
    if (g_clkt_eval_probes.empty()) return 0;
    const std::string gate_path = ckpt_dir + "/clkt_gate_" + phase_tag + ".txt";
    const std::string gate_tmp  = gate_path + ".tmp";
    auto write_gate = [&](const std::string& status, int rc) {
        std::ofstream gf(gate_tmp, std::ios::binary | std::ios::trunc);
        if (gf) {
            gf << "status=" << status << "\n"
               << "phase_tag=" << phase_tag << "\n"
               << "ckpt_gen=" << ckpt_gen << "\n"
               << "phase_seq=" << phase_seq << "\n"
               << "step=" << step << "\n"
               << "tokens=" << progress_tokens << "\n"
               << "model=" << model_path << "\n"
               << "rc=" << rc << "\n";
            gf.flush();
            gf.close();
            std::error_code ec;
            fs::rename(gate_tmp, gate_path, ec);
        }
    };
    write_gate("pending", -1);
    std::string out_dir = g_clkt_eval_out.empty()
        ? (ckpt_dir + "/clkt_eval_" + phase_tag)
        : (g_clkt_eval_out + "/" + phase_tag);
    if (!fs::exists(g_eval_infer_bin)) {
        fprintf(stderr, "[CLKT-GATE] INCOMPLETE: infer binary missing: %s\n", g_eval_infer_bin.c_str());
        write_gate("incomplete", 127);
        return 2;
    }
    // If training VRAM is still allocated and --eval_infer_bin is a Python GPU engine, hide CUDA
    // during mid-phase/resume eval so the child process never collides with live trainer VRAM!
    std::string env_prefix = (!gpu_vram_free && infer_bin_is_python(g_eval_infer_bin))
        ? "CUDA_VISIBLE_DEVICES='' "
        : "";
    std::string cmd = env_prefix + "python3 scripts/eval_crosslingual_transfer.py"
        " --checkpoint " + shell_quote(model_path)
        + " --probes " + shell_quote(g_clkt_eval_probes)
        + (g_clkt_eval_unseen.empty() ? "" : (" --unseen " + shell_quote(g_clkt_eval_unseen)))
        + " --out " + shell_quote(out_dir)
        + " --infer_bin " + shell_quote(g_eval_infer_bin)
        + " --config " + shell_quote(cfg_path)
        + " --vocab " + shell_quote(g_vocab_dir)
        + " --persistent_infer --score_mc --infer_ctx 256"
        + " --strict_gate";
    printf("[CLKT-GATE] Running CLKT dev eval for %s (seq=%d, step=%d)...\n",
           phase_tag.c_str(), phase_seq, step);
    fflush(stdout);
    int raw_rc = system(cmd.c_str());
    int rc = raw_rc;
#ifndef _WIN32
    if (raw_rc != -1 && WIFEXITED(raw_rc)) rc = WEXITSTATUS(raw_rc);
#endif
    // BUG-02: Verify summary.json explicitly certifies gate_status == "passed" (never trust rc==0 blindly)
    std::string sum_path = out_dir + "/summary.json";
    bool summary_passed = false;
    if (rc == 0 && fs::exists(sum_path)) {
        std::ifstream sf(sum_path);
        std::string sraw((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
        if (sraw.find("\"gate_status\":\"passed\"") != std::string::npos ||
            sraw.find("\"gate_status\": \"passed\"") != std::string::npos) {
            summary_passed = true;
        }
    }
    if (rc == 0 && summary_passed) {
        write_gate("passed", 0);
        printf("[CLKT-GATE] PASSED (%s)\n", phase_tag.c_str());
        fflush(stdout);
        return 0;
    }
    if (rc == 2 || (rc == 0 && !summary_passed)) {
        write_gate("incomplete", rc == 0 ? 2 : rc);
        fprintf(stderr, "[CLKT-GATE] INCOMPLETE (%s, rc=%d) — blocking promotion\n",
                phase_tag.c_str(), rc);
        fflush(stderr);
        return 2;
    }
    if (rc == 3) {
        write_gate("inconclusive", 3);
        fprintf(stderr, "[CLKT-GATE] INCONCLUSIVE (%s, rc=3) — insufficient coverage/denominators\n",
                phase_tag.c_str());
        fflush(stderr);
        return 3;
    }
    if (rc == 4) {
        write_gate("failed_threshold", 4);
        fprintf(stderr, "[CLKT-GATE] FAILED_THRESHOLD (%s, rc=4) — transfer or source acc below promotion threshold\n",
                phase_tag.c_str());
        fflush(stderr);
        return 4;
    }
    write_gate("failed", rc);
    fprintf(stderr, "[CLKT-GATE] FAILED (%s, rc=%d) — blocking promotion to next phase\n",
            phase_tag.c_str(), rc);
    fflush(stderr);
    return 1;
}

// Pure-OS GPU count detection SAFE to call BEFORE fork() (never touches CUDA runtime!).
static int detect_num_gpus_pre_fork() {
    if (const char* cvd = std::getenv("CUDA_VISIBLE_DEVICES"); cvd && *cvd) {
        std::string s(cvd);
        if (s == "none" || s == "-1" || s == "NoDevFiles") return 0;
        int cnt = 0;
        size_t start = 0;
        while (start < s.size()) {
            size_t comma = s.find(',', start);
            std::string tok = (comma == std::string::npos)
                            ? s.substr(start)
                            : s.substr(start, comma - start);
            while (!tok.empty() && (tok.front() == ' ' || tok.front() == '\t')) tok.erase(0, 1);
            while (!tok.empty() && (tok.back()  == ' ' || tok.back()  == '\t')) tok.pop_back();
            if (!tok.empty()) cnt++;
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
        if (cnt > 0) return cnt;
    }
    std::error_code ec;
    int dev_cnt = 0;
    if (fs::exists("/dev", ec)) {
        for (const auto& entry : fs::directory_iterator("/dev", ec)) {
            std::string name = entry.path().filename().string();
            if (name.rfind("nvidia", 0) == 0 && name.size() > 6) {
                bool all_digits = true;
                for (size_t i = 6; i < name.size(); i++) {
                    if (name[i] < '0' || name[i] > '9') { all_digits = false; break; }
                }
                if (all_digits) dev_cnt++;
            }
        }
    }
    return dev_cnt > 0 ? dev_cnt : 1;
}

// Hard-link checkpoint files into an immutable snapshot subdir before spawning
// an async upload, so a subsequent save_checkpoint() (atomic tmp->rename) can
// replace the live paths without racing against the background zip/upload.
static std::string make_upload_snapshot(const std::string& ckpt_dir, int step) {
    std::string snap_dir = ckpt_dir + "/upload_snap_s" + std::to_string(step);
    std::error_code ec;
    fs::remove_all(snap_dir, ec);
    ec.clear();
    fs::create_directories(snap_dir, ec);
    if (ec) return ckpt_dir;
    const char* files[] = {"ckpt_pretrain.safetensors", "ckpt_optim.safetensors", "train_state.txt"};
    bool linked_any = false;
    for (const char* fn : files) {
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

static float get_rss_mb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.find("VmRSS:") == 0) {
            try {
                long kb = std::stol(line.substr(6));
                return kb / 1024.0f;
            } catch (...) {
                return 0.0f;
            }
        }
    }
    return 0.0f;
}

std::string fmt_tok(uint64_t n) {
    char buf[32];
    if (n >= 1'000'000'000) snprintf(buf, sizeof(buf), "%.2fB", n / 1e9);
    else if (n >= 1'000'000) snprintf(buf, sizeof(buf), "%.1fM", n / 1e6);
    else snprintf(buf, sizeof(buf), "%.0fK", n / 1e3);
    return buf;
}

// Token count for progress display "x/y": processed count keeps 5 decimals
// so small increments remain visible (e.g. 8.82233B/11.5B).
static std::string fmt_tok2(uint64_t n) {
    char buf[32];
    if (n >= 1'000'000'000ULL) snprintf(buf, sizeof(buf), "%.5fB", (double)n / 1e9);
    else                        snprintf(buf, sizeof(buf), "%.5fM", (double)n / 1e6);
    return buf;
}

// Compact token budget display for the denominator (e.g. 11.5B, 9B).
static std::string fmt_tok_short(uint64_t n) {
    char buf[32];
    if (n >= 1'000'000'000ULL) snprintf(buf, sizeof(buf), "%.6gB", (double)n / 1e9);
    else if (n >= 1'000'000ULL) snprintf(buf, sizeof(buf), "%.6gM", (double)n / 1e6);
    else                        snprintf(buf, sizeof(buf), "%.6gK", (double)n / 1e3);
    return buf;
}

// Human duration: 1d13h06m44s / 34m19s / 12s
static std::string fmt_dur(double seconds) {
    if (seconds < 0 || !std::isfinite(seconds)) return "--";
    uint64_t s = (uint64_t)(seconds + 0.5);
    uint64_t d = s / 86400; s %= 86400;
    uint64_t h = s / 3600;  s %= 3600;
    uint64_t m = s / 60;    s %= 60;
    char buf[48];
    if (d > 0)      snprintf(buf, sizeof(buf), "%llud%lluh%02llum%02llus",
                             (unsigned long long)d,(unsigned long long)h,(unsigned long long)m,(unsigned long long)s);
    else if (h > 0) snprintf(buf, sizeof(buf), "%lluh%02llum%02llus",
                             (unsigned long long)h,(unsigned long long)m,(unsigned long long)s);
    else if (m > 0) snprintf(buf, sizeof(buf), "%llum%02llus",
                             (unsigned long long)m,(unsigned long long)s);
    else            snprintf(buf, sizeof(buf), "%llus",(unsigned long long)s);
    return buf;
}

// ASCII progress bar: [>...] width chars, filled by fraction
static std::string fmt_bar(double frac, int width = 20) {
    if (!std::isfinite(frac)) frac = 0.0;
    if (frac < 0) frac = 0; if (frac > 1) frac = 1;
    int filled = (int)std::lround(frac * width);
    if (filled > width) filled = width;
    std::string b = "[";
    for (int i = 0; i < width; i++) {
        if (filled >= width) b += '=';
        else if (i < filled - 1) b += '=';
        else if (i == filled - 1) b += '>';
        else b += '.';
    }
    b += "]";
    return b;
}

// ─── Parse human-readable token counts (e.g. 100B, 1.5B, 250M, 500K) ───────
static uint64_t parse_token_count(const std::string& raw) {
    if (raw.empty()) return 0;
    std::string s = raw;
    double mult = 1.0;
    char last = s.back();
    if (last == 'k' || last == 'K')      { mult = 1e3;  s.pop_back(); }
    else if (last == 'm' || last == 'M') { mult = 1e6;  s.pop_back(); }
    else if (last == 'b' || last == 'B') { mult = 1e9;  s.pop_back(); }
    else if (last == 't' || last == 'T') { mult = 1e12; s.pop_back(); }
    double val = std::stod(s);
    if (val <= 0.0) return 0;
    return (uint64_t)(val * mult + 0.5);
}

// ─── Phase configuration (curriculum learning) ─────────────────────────────
struct PhaseConfig {
    int seq_len;
    uint64_t tokens;
    float rope_theta_global = 0.0f; // 0 = keep current ROPE_THETA_GLOBAL
    std::string label;
};

static std::vector<PhaseConfig> compute_phases(uint64_t total_tokens) {
    if (!g_curriculum_spec.empty()) {
        std::vector<PhaseConfig> out;
        if (g_curriculum_spec == "100b" || g_curriculum_spec == "100B") {
            // Approved 100B Muon+WSD curriculum (quality equiv ~150B AdamW):
            //   72B@4K -> 10B@8K -> 6B@16K -> 4B@32K (theta->1M) -> 6B@4K anneal -> 2B@32K anneal
            out = {
                { 4096, 72'000'000'000ULL,  500000.0f, "base_4k"   },
                { 8192, 10'000'000'000ULL,  500000.0f, "mid_8k"    },
                {16384,  6'000'000'000ULL,  750000.0f, "long_16k"  },
                {32768,  4'000'000'000ULL, 1000000.0f, "long_32k"  },
                { 4096,  6'000'000'000ULL, 1000000.0f, "anneal_4k" },
                {32768,  2'000'000'000ULL, 1000000.0f, "anneal_32k"},
            };
        } else if (g_curriculum_spec == "180b_128k" || g_curriculum_spec == "180B_128K") {
            // Tier A 1.37B 6-language 180B progressive curriculum up to 128K context.
            // At each context escalation (4K->8K->16K->32K->64K->128K), the trainer
            // saves & synchronously uploads a checkpoint, then probes GPU VRAM for the
            // next context size — continuing if it fits, or stopping cleanly if OOM.
            out = {
                {  4096, 120'000'000'000ULL,  500000.0f, "base_4k"   },
                {  8192,  20'000'000'000ULL,  500000.0f, "mid_8k"    },
                { 16384,  12'000'000'000ULL,  750000.0f, "long_16k"  },
                { 32768,  10'000'000'000ULL, 1000000.0f, "long_32k"  },
                { 65536,   9'000'000'000ULL, 2500000.0f, "long_64k"  },
                {131072,   9'000'000'000ULL, 5000000.0f, "long_128k" },
            };
        } else if (g_curriculum_spec == "220b_128k" || g_curriculum_spec == "220B_128K") {
            // Tier A 1.37B 6-language Plan v3.1 8-phase progressive curriculum (4K->128K + WSD Annealing).
            // Places full 128K native RoPE (theta=5.0M) adaptation at FULL peak LR (p5: 188B->200B)
            // BEFORE the 20B WSD decay annealing (p6: 12B@16K + p7: 8B@128K, keeping theta=5.0M constant),
            // paired with 3-stage Domain & Language Shifting inside PretrainDataset (p0 -> p1..p5 -> p6..p7).
            out = {
                {  4096, 130'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  22'000'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  14'000'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  12'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  10'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  12'000'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'000'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (g_curriculum_spec == "225b_128k" || g_curriculum_spec == "225B_128K") {
            // Tier A 1.37B 6-language Plan v3.2 8-phase progressive curriculum (225B exact):
            // Keeps ALL 12 industry domains 100% untouched (215.60B) + adds Domain #13 unknown (9.40B)
            // on top (S0: 133.0B, S1: 71.5B, S2 WSD Annealing: 20.5B @ theta=5.0M constant).
            out = {
                {  4096, 133'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  23'000'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  14'500'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  12'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  10'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  12'500'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'000'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (g_curriculum_spec == "235b_128k" || g_curriculum_spec == "235B_128K") {
            // Tier A 1.37B 6-language Plan v3.3 8-phase progressive curriculum (235B exact):
            // Keeps all 11 other industry domains 100% untouched (212.30B) + boosts cybersec_standards
            // (3.30B -> 8.50B, 3.62%) + unknown (9.40B -> 14.20B, 6.04%) = 235.00B exact
            // (S0: 139.0B, S1: 74.5B w/ 128K@Peak LR, S2 WSD Annealing: 21.5B @ theta=5.0M constant).
            out = {
                {  4096, 139'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  24'000'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  15'000'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  13'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  10'500'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  13'000'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'500'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (g_curriculum_spec == "240b_128k" || g_curriculum_spec == "240B_128K") {
            // Tier A 1.37B 6-language Plan v3.4 8-phase progressive curriculum (240B exact):
            // Keeps all 11 other industry domains 100% untouched (212.30B) + unknown (14.20B, 5.92%)
            // + flagship specialty cybersec_standards (8.50B -> 13.50B, 5.62% / 6.36% in Stage 2)
            // = 240.00B exact (S0: 142.0B, S1: 76.0B w/ 128K@Peak LR, S2 WSD Annealing: 22.0B @ theta=5.0M constant).
            out = {
                {  4096, 142'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  24'500'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  15'500'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  13'000'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  11'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  12'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  13'500'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   8'500'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else if (g_curriculum_spec == "260b_128k" || g_curriculum_spec == "260B_128K") {
            // Tier A 1.37B 6-language Plan v3.5 8-phase progressive curriculum (260B exact):
            // 5-Domain Precision Patch (0 tokens reduced from any other domain):
            //   code_docs 34.50B (S2 20.0%), math_reasoning 24.20B (S2 14.4%),
            //   parallel_bridges 11.70B (4.50%, front-loaded S0 4.80% CrossIC-PT + Anchors),
            //   books_literature 16.15B (64K-128K non-EN Wikisource + DOAB),
            //   natural_sciences 15.05B / medicine 12.00B / law 11.70B, cybersec 13.50B, unknown 14.20B.
            //   (S0: 152.0B, S1: 83.0B w/ 13B@128K Peak LR, S2 WSD Annealing: 25.0B @ theta=5.0M constant).
            out = {
                {  4096, 152'000'000'000ULL,  500000.0f, "base_4k"     },
                {  8192,  26'500'000'000ULL,  500000.0f, "mid_8k"      },
                { 16384,  17'000'000'000ULL,  750000.0f, "long_16k"    },
                { 32768,  14'500'000'000ULL, 1000000.0f, "long_32k"    },
                { 65536,  12'000'000'000ULL, 2500000.0f, "long_64k"    },
                {131072,  13'000'000'000ULL, 5000000.0f, "long_128k"   },
                { 16384,  15'500'000'000ULL, 5000000.0f, "anneal_16k"  },
                {131072,   9'500'000'000ULL, 5000000.0f, "anneal_128k" },
            };
        } else {
            // Parse comma-separated "seq:tokens[@theta]" entries
            size_t start = 0;
            int idx = 0;
            while (start < g_curriculum_spec.size()) {
                size_t comma = g_curriculum_spec.find(',', start);
                std::string tok = (comma == std::string::npos)
                                ? g_curriculum_spec.substr(start)
                                : g_curriculum_spec.substr(start, comma - start);
                start = (comma == std::string::npos) ? g_curriculum_spec.size() : (comma + 1);
                if (tok.empty()) continue;
                size_t colon = tok.find(':');
                if (colon == std::string::npos) {
                    fprintf(stderr, "[ERR] Invalid --curriculum entry '%s' (expected seq:tokens[@theta])\n",
                            tok.c_str());
                    std::exit(1);
                }
                int seq_val = std::stoi(tok.substr(0, colon));
                std::string rest = tok.substr(colon + 1);
                float theta_val = 0.0f;
                size_t at_pos = rest.find('@');
                if (at_pos != std::string::npos) {
                    theta_val = std::stof(rest.substr(at_pos + 1));
                    rest = rest.substr(0, at_pos);
                }
                uint64_t tok_val = parse_token_count(rest);
                if (seq_val <= 0 || tok_val == 0) {
                    fprintf(stderr, "[ERR] Invalid --curriculum values in '%s'\n", tok.c_str());
                    std::exit(1);
                }
                out.push_back({seq_val, tok_val, theta_val, "p" + std::to_string(++idx)});
            }
        }
        for (auto& p : out) {
            if (p.seq_len > MAX_SEQ_LEN) {
                fprintf(stderr, "[ERR] Curriculum seq_len=%d exceeds max_seq_len=%d in arch config\n",
                        p.seq_len, MAX_SEQ_LEN);
                std::exit(1);
            }
        }
        if (!out.empty()) return out;
    }

    // Automatic long-context extension trigger (legacy fallback when --curriculum is not set):
    uint64_t switch_tokens = 9'000'000'000ULL;
    if (const char* env_tok = std::getenv("TW_SEQ_SWITCH_TOKENS"); env_tok && *env_tok) {
        switch_tokens = std::strtoull(env_tok, nullptr, 10);
    }
    int switch_seq = 2048;
    if (const char* env_seq = std::getenv("TW_SEQ_SWITCH_LEN"); env_seq && *env_seq) {
        switch_seq = std::atoi(env_seq);
    }
    if (switch_seq > MAX_SEQ_LEN) switch_seq = MAX_SEQ_LEN;

    if (switch_tokens > 0 && total_tokens > switch_tokens && g_max_seq < switch_seq) {
        return {
            {g_max_seq, switch_tokens, 0.0f, "p1"},
            {switch_seq, total_tokens - switch_tokens, 0.0f, "p2"}
        };
    }
    return {{g_max_seq, total_tokens, 0.0f, "p1"}};
}

const PhaseConfig& get_phase_for_tokens(uint64_t processed, const std::vector<PhaseConfig>& phases) {
    uint64_t cum = 0;
    for (const auto& p : phases) {
        cum += p.tokens;
        if (processed < cum) return p;
    }
    return phases.back();
}

uint64_t get_seq_len_for_tokens(uint64_t processed, const std::vector<PhaseConfig>& phases) {
    if (phases.empty()) return 256;
    return (uint64_t)get_phase_for_tokens(processed, phases).seq_len;
}

size_t get_phase_idx_for_tokens(uint64_t processed, const std::vector<PhaseConfig>& phases) {
    if (phases.empty()) return 0;
    uint64_t cum = 0;
    for (size_t i = 0; i < phases.size(); i++) {
        cum += phases[i].tokens;
        if (processed < cum) return i;
    }
    return phases.size() - 1;
}

// ─── WSD (Warmup-Stable-Decay) LR schedule (TOKEN-based, hardware-invariant) ─
//   [0, W)         : linear warmup 0 -> max_lr
//   [W, T - D)     : constant plateau at max_lr (branch/eval/anneal at any milestone!)
//   [T - D, T]     : rapid decay max_lr -> min_lr (1 - sqrt(p), cosine, or linear)
static float wsd_lr_tokens(uint64_t tokens_done, uint64_t warmup_tokens,
                           uint64_t decay_tokens, float max_lr, float min_lr,
                           uint64_t total_tokens, const std::string& decay_shape)
{
    if (warmup_tokens > 0 && tokens_done < warmup_tokens)
        return max_lr * (float)tokens_done / (float)warmup_tokens;
    if (total_tokens <= warmup_tokens) return min_lr;
    uint64_t decay_start = (decay_tokens < total_tokens) ? (total_tokens - decay_tokens) : warmup_tokens;
    if (decay_start < warmup_tokens) decay_start = warmup_tokens;
    if (tokens_done < decay_start) return max_lr;
    if (decay_tokens == 0 || tokens_done >= total_tokens) return min_lr;

    float p = (float)(tokens_done - decay_start) / (float)(total_tokens - decay_start);
    if (p < 0.0f) p = 0.0f;
    if (p > 1.0f) p = 1.0f;

    float factor = 0.0f;
    if (decay_shape == "cosine")      factor = 0.5f * (1.0f + cosf((float)M_PI * p));
    else if (decay_shape == "linear") factor = 1.0f - p;
    else                              factor = 1.0f - sqrtf(p); // default: 1 - sqrt(p)
    return min_lr + (max_lr - min_lr) * factor;
}

// ─── Cosine LR schedule with warmup (TOKEN-based) ─────────────────────────
// Progress is measured in TOKENS CONSUMED, not optimizer steps.
//
// The previous step-based version made the schedule shape depend on the
// hardware, because total_steps was derived as
//     max_tokens / (batch * seq * world)
// so halving the GPU count (or the batch size) doubled total_steps and
// stretched the cosine curve to twice its length. Concretely, at 763M/2B
// tokens the 2xT4 run had already decayed to lr=9.4e-05 (22.5% along its
// curve) while the 1xT4 run was still pinned near peak at 1.35e-04 (13.8%
// along its curve) — a 43% higher LR at the same point in the data, on top
// of the 2x smaller batch. That combination is what drove the instability.
//
// Token-based progress is invariant to world size, batch size and the
// curriculum's mid-run VRAM auto-scaling: 763M/2B tokens is 38.15% of the
// run on any configuration, so a checkpoint resumes onto exactly the same
// LR regardless of the machine it moves to.
//
// `progress` MUST be clamped to [0,1]. cos() is periodic, so an unclamped
// progress > 1 makes the LR climb back up instead of staying at min_lr:
//   progress=1.0 -> min_lr   progress=1.5 -> ~55% of peak   progress=2.0 -> peak
// That is reachable whenever --max_tokens is lowered on resume.
static float cosine_lr_tokens(uint64_t tokens_done, uint64_t warmup_tokens,
                              float max_lr, float min_lr, uint64_t total_tokens) {
    if (warmup_tokens > 0 && tokens_done < warmup_tokens)
        return max_lr * (float)tokens_done / (float)warmup_tokens;
    if (total_tokens <= warmup_tokens) return min_lr;   // degenerate schedule
    float progress = (float)(tokens_done - warmup_tokens) /
                     (float)(total_tokens - warmup_tokens);
    if (progress < 0.0f) progress = 0.0f;
    if (progress > 1.0f) progress = 1.0f;   // hold at min_lr past the schedule
    return min_lr + 0.5f * (max_lr - min_lr) * (1.0f + cosf(M_PI * progress));
}

// ─── Forward declarations ──────────────────────────────────────────────────
bool save_checkpoint(const std::string& dir,
                     const std::vector<cuda::CudaTensor>& params,
                     const std::vector<cuda::CudaTensor>& master_params,
                     const std::vector<cuda::CudaTensor>& optimizer_m,
                     const std::vector<cuda::CudaTensor>& optimizer_v,
                     uint64_t tokens_done, int step,
                     float ema_loss_val, float ema_local_min_val, float lr_decay_val,
                     const std::string& suffix = "",
                     bool save_optim = true);

// ─── Eval-during-training: save weights to temp dir, run infer, print output ─
void run_eval(const std::string& ckpt_dir,
              const std::vector<cuda::CudaTensor>& params,
              const std::vector<cuda::CudaTensor>& master_params,
              const std::vector<cuda::CudaTensor>& optimizer_m,
              const std::vector<cuda::CudaTensor>& optimizer_v,
              uint64_t tokens_done, int step,
              float ema_loss_val, float ema_local_min_val, float lr_decay_val,
              float loss_val, float lr_val, float gnorm_val,
              int seq_len, int phase) {
    // Check if infer binary exists
    if (!fs::exists(g_eval_infer_bin)) {
        printf("\n");
        printf("╔══════════════════════════════════════════════════════════════════╗\n");
        printf("║  [EVAL] @ %s tokens | step=%d | phase=%d | seq=%d              ║\n",
               fmt_tok(tokens_done).c_str(), step, phase + 1, seq_len);
        printf("║  loss=%.4f  ema=%.4f  gnorm=%.2f  lr=%.2e  decay=%.2f       ║\n",
               loss_val, ema_loss_val, gnorm_val, lr_val, lr_decay_val);
        printf("║  [SKIP] infer binary not found: %s                             ║\n",
               g_eval_infer_bin.c_str());
        printf("╚══════════════════════════════════════════════════════════════════╝\n\n");
        return;
    }

    // Save to a TEMP directory so the main checkpoint dir is untouched
    std::string tmp_dir = ckpt_dir + "/eval_tmp";
    fs::create_directories(tmp_dir);

    // Save model weights ONLY (save_optim = false -> skips multi-GB optimizer write!)
    save_checkpoint(tmp_dir, params, master_params, optimizer_m, optimizer_v,
                    tokens_done, step, ema_loss_val, ema_local_min_val, lr_decay_val,
                    "", /*save_optim=*/false);

    // Write a temp config.json for the infer binary (includes SWA, dual-RoPE, QK-Norm)
    std::string cfg_path = tmp_dir + "/config_eval.json";
    g_arch.save(cfg_path);

    std::string model_path = tmp_dir + "/ckpt_pretrain.safetensors";
    std::string vocab_path = g_vocab_dir;

    // 6-language factual NTP prompts (EN, JA, ID, KO, ZH, AR — 2 each)
    const char* prompts[] = {
        "The capital of Japan is",
        "The chemical formula of water is",
        "日本の首都は",
        "水の化学式は",
        "Ibu kota Indonesia adalah",
        "Rumus kimia air adalah",
        "대한민국의 수도는",
        "물의 화학식은",
        "中国的首都是",
        "水的化学式是",
        "عاصمة اليابان هي",
        "الصيغة الكيميائية للماء هي",
    };
    const char* labels[] = {"EN","EN","JA","JA","ID","ID","KO","KO","ZH","ZH","AR","AR"};
    constexpr int kNumEvalPrompts = (int)(sizeof(prompts) / sizeof(prompts[0]));

    // Everything below is accumulated into `out` so the exact same text can be
    // (a) printed to stdout as before and (b) appended to eval_log.txt, without
    // duplicating every printf. Formatting is done with snprintf into a scratch
    // buffer to keep the printf-style format strings intact.
    std::ostringstream out;
    char lb[2048];
    #define EMIT(...) do { snprintf(lb, sizeof(lb), __VA_ARGS__); out << lb; } while (0)

    {
        std::time_t now = std::time(nullptr);
        char ts[64];
        std::strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
        EMIT("\n");
        EMIT("╔══════════════════════════════════════════════════════════════════╗\n");
        EMIT("║  [EVAL] @ %s tokens | step=%d | phase=%d | seq=%d              ║\n",
             fmt_tok(tokens_done).c_str(), step, phase + 1, seq_len);
        EMIT("║  %s\n", ts);
        EMIT("║  loss=%.4f  ema=%.4f  gnorm=%.2f  lr=%.2e  decay=%.2f       ║\n",
             loss_val, ema_loss_val, gnorm_val, lr_val, lr_decay_val);
        EMIT("║  perplexity = e^%.4f = %.1f                                     ║\n",
             loss_val, expf(loss_val));
        EMIT("╠══════════════════════════════════════════════════════════════════╣\n");
    }

    for (int i = 0; i < kNumEvalPrompts; i++) {
        // When --eval_infer_bin points to a Python script (e.g. scripts/infer_gpu.py),
        // launch via python3 on CPU during mid-training so we never collide with live trainer VRAM.
        std::string infer_prefix = infer_bin_is_python(g_eval_infer_bin)
            ? ("python3 " + shell_quote(g_eval_infer_bin) + " --device cpu")
            : shell_quote(g_eval_infer_bin);
        std::string cmd = infer_prefix
            + " --model " + shell_quote(model_path)
            + " --config " + shell_quote(cfg_path)
            + " --vocab " + shell_quote(vocab_path)
            + " --prompt " + shell_quote(prompts[i])
            + " --max_tokens 8 --temperature 0.8 --top_p 0.9 --rep_penalty 1.3"
            + " --show_probs --show_probs_topk 3"
            + " 2>&1";

        FILE* pipe = popen(cmd.c_str(), "r");
        std::string generated;
        std::vector<std::string> prob_lines;
        if (pipe) {
            char buf[1024];
            while (fgets(buf, sizeof(buf), pipe)) {
                std::string line(buf);
                // Probability lines from --show_probs (stderr, captured via 2>&1).
                // This MUST be checked BEFORE the metadata filter below: that
                // filter drops any line starting with two spaces, which would
                // otherwise swallow every "    [" probability line.
                if (line.rfind("    [", 0) == 0) {
                    prob_lines.push_back(line);
                    continue;
                }
                // Skip metadata/log lines
                if (line.empty() || line[0] == '[' ||
                    (line.size() >= 2 && line[0] == ' ' && line[1] == ' ') ||
                    line.rfind("SafeTensors:", 0) == 0 ||
                    line.rfind("TOTAL:", 0) == 0)
                    continue;
                generated += line;
            }
            (void)pclose(pipe);
        }
        // Trim whitespace
        while (!generated.empty() && (generated[0] == '\n' || generated[0] == '\r'))
            generated.erase(0, 1);
        while (!generated.empty() && (generated.back() == '\n' || generated.back() == '\r'))
            generated.pop_back();

        EMIT("║  [%s] %s\n", labels[i], prompts[i]);
        EMIT("║  → %s\n", generated.empty() ? "(no output)" : generated.c_str());
        if (!prob_lines.empty()) {
            EMIT("║  Top tokens:\n");
            for (size_t p = 0; p < prob_lines.size() && p < 4; p++) {
                // Strip leading spaces and newline
                std::string pl = prob_lines[p];
                while (!pl.empty() && (pl[0] == ' ' || pl[0] == '\n' || pl[0] == '\r'))
                    pl.erase(0, 1);
                while (!pl.empty() && (pl.back() == '\n' || pl.back() == '\r'))
                    pl.pop_back();
                EMIT("║    %s\n", pl.c_str());
            }
            if (prob_lines.size() > 4)
                EMIT("║    ... (%zu more steps)\n", prob_lines.size() - 4);
        }
        EMIT("║\n");
    }

    EMIT("╚══════════════════════════════════════════════════════════════════╝\n\n");
    #undef EMIT

    // ─── Print to stdout (unchanged behaviour) ─────────────────────────────
    const std::string report = out.str();
    fputs(report.c_str(), stdout);
    fflush(stdout);

    // ─── Persist to eval_log.txt, then upload ──────────────────────────────
    // Written to checkpoint_dir (NOT tmp_dir — that gets deleted below).
    // Appended so one file accumulates the full history across milestones.
    //
    // Every step here is best-effort: eval logging must NEVER interrupt
    // training. Any failure is reported and swallowed.
    try {
        std::string log_path = ckpt_dir + "/eval_log.txt";
        {
            std::ofstream lf(log_path, std::ios::app);
            if (lf) {
                lf << report;
                lf.flush();
            } else {
                printf("[EVAL] WARN: cannot open %s for append — skipping upload\n",
                       log_path.c_str());
                log_path.clear();
            }
        }

        if (!log_path.empty()) {
            std::string script = g_upload_script.empty()
                ? "python3 scripts/upload_gdrive.py"
                : g_upload_script;
            // Synchronous: the file is only a few KB, so this finishes in well
            // under a second. Running it async would race with the next eval's
            // append. Exit status is deliberately ignored.
            std::string cmd = script
                + " --eval_log " + shell_quote(log_path)
                + " --step " + std::to_string(step)
                + " --tokens " + std::to_string(tokens_done);
            int rc = system(cmd.c_str());
            if (rc != 0)
                printf("[EVAL] WARN: eval_log upload failed (rc=%d) — training continues\n", rc);
        }
    } catch (const std::exception& e) {
        printf("[EVAL] WARN: eval_log write/upload error: %s — training continues\n", e.what());
    } catch (...) {
        printf("[EVAL] WARN: eval_log write/upload failed — training continues\n");
    }
    fflush(stdout);

    // Clean up temp directory
    try { fs::remove_all(tmp_dir); }
    catch (...) { /* best effort */ }
}

// ─── Checkpoint save (overwrite mode, returns false on I/O failure for BUG-27) ──
bool save_checkpoint(const std::string& dir,
                     const std::vector<cuda::CudaTensor>& params,
                     const std::vector<cuda::CudaTensor>& master_params,
                     const std::vector<cuda::CudaTensor>& optimizer_m,
                     const std::vector<cuda::CudaTensor>& optimizer_v,
                     uint64_t tokens_done, int step,
                     float ema_loss_val, float ema_local_min_val, float lr_decay_val,
                     const std::string& suffix,
                     bool save_optim) {
  try {
    fs::create_directories(dir);

    std::string model_path = dir + "/ckpt_pretrain" + suffix + ".safetensors";
    std::string optim_path = dir + "/ckpt_optim"  + suffix + ".safetensors";
    std::string state_path = dir + "/train_state.txt";
    SafeTensorsWriter w;

    // IMPORTANT: SafeTensorsWriter stores only POINTERS to the tensor data and
    // writes them lazily in finalize(). So every host buffer must stay alive
    // until finalize() is called. We keep them all in this persistent vector.
    std::vector<std::vector<act_t>> host_bufs;
    host_bufs.reserve(1 + N_LAYERS * ts::kLayerParams + 1);

    // Embedding [V, D]
    {
        host_bufs.emplace_back(params[0].numel());
        auto& host = host_bufs.back();
        cudaMemcpy(host.data(), params[0].data, params[0].nbytes, cudaMemcpyDeviceToHost);
        w.add_tensor("embed.weight", kActSTDtype,
                     {(uint32_t)params[0].shape[0], (uint32_t)params[0].shape[1]}, host.data());
    }

    // Layers
    const char* layer_param_names[ts::kLayerParams] = {
        "wq","wk","wv","wo","w1","w2","w3","rms_attn","rms_ffn","q_norm","k_norm"
    };
    for (int l = 0; l < N_LAYERS; l++) {
        int base = ts::layer_base(l);
        for (int i = 0; i < ts::kLayerParams; i++) {
            auto& p = params[base + i];
            host_bufs.emplace_back(p.numel());
            auto& host = host_bufs.back();
            cudaMemcpy(host.data(), p.data, p.nbytes, cudaMemcpyDeviceToHost);
            std::string tname = "layer." + std::to_string(l) + "." + layer_param_names[i] + ".weight";
            if (p.ndim == 1)
                w.add_tensor(tname, kActSTDtype, {(uint32_t)p.numel()}, host.data());
            else
                w.add_tensor(tname, kActSTDtype,
                             {(uint32_t)p.shape[0], (uint32_t)p.shape[1]}, host.data());
        }
    }

    // Final RMS
    {
        auto& p = params[ts::final_rms_index(N_LAYERS)];
        host_bufs.emplace_back(p.numel());
        auto& host = host_bufs.back();
        cudaMemcpy(host.data(), p.data, p.nbytes, cudaMemcpyDeviceToHost);
        w.add_tensor("final_rms.weight", kActSTDtype, {(uint32_t)p.numel()}, host.data());
    }
    w.finalize(model_path);

    if (!save_optim) {
        printf("[CKPT] Saved weights-only: %s (%.1f MB)\n",
               model_path.c_str(), fs::file_size(model_path) / 1e6);
        return fs::exists(model_path) && fs::file_size(model_path) > 0;
    }

    // ─── Save optimizer states (FP32: m, v, AND FP32 master weights) ───────
    {
        SafeTensorsWriter ow;
        std::vector<std::vector<float>> optim_bufs;
        optim_bufs.reserve(params.size() * 3);

        auto save_f32_tensor = [&](const cuda::CudaTensor& t, const std::string& name) {
            if (!t.data || t.numel() == 0) return; // Muon 2D params have no `v` buffer
            optim_bufs.emplace_back(t.numel());
            auto& hbuf = optim_bufs.back();
            cudaMemcpy(hbuf.data(), t.data, t.numel() * sizeof(float), cudaMemcpyDeviceToHost);
            if (t.ndim == 1)
                ow.add_tensor(name, STDtype::F32, {(uint32_t)t.numel()}, hbuf.data());
            else
                ow.add_tensor(name, STDtype::F32,
                             {(uint32_t)t.shape[0], (uint32_t)t.shape[1]}, hbuf.data());
        };

        // Embedding optimizer states + FP32 master
        save_f32_tensor(optimizer_m[0], "m.embed");
        save_f32_tensor(optimizer_v[0], "v.embed");
        if (master_params.size() == params.size())
            save_f32_tensor(master_params[0], "master.embed");

        // Layer optimizer states + FP32 master
        for (int l = 0; l < N_LAYERS; l++) {
            int base = ts::layer_base(l);
            for (int i = 0; i < ts::kLayerParams; i++) {
                std::string prefix = "layer." + std::to_string(l) + "." + layer_param_names[i];
                save_f32_tensor(optimizer_m[base + i], "m." + prefix);
                save_f32_tensor(optimizer_v[base + i], "v." + prefix);
                if (master_params.size() == params.size())
                    save_f32_tensor(master_params[base + i], "master." + prefix);
            }
        }

        // Final RMS optimizer states + FP32 master
        int frms_idx = ts::final_rms_index(N_LAYERS);
        save_f32_tensor(optimizer_m[frms_idx], "m.final_rms");
        save_f32_tensor(optimizer_v[frms_idx], "v.final_rms");
        if (master_params.size() == params.size())
            save_f32_tensor(master_params[frms_idx], "master.final_rms");

        ow.finalize(optim_path);
        printf("[CKPT] Optimizer+Master(FP32): %s (%.1f MB)\n",
               optim_path.c_str(), fs::file_size(optim_path) / 1e6);
    }

    // Written LAST so it acts as the commit marker: both safetensors files are
    // already renamed into place by this point, so a kill anywhere earlier
    // leaves train_state.txt pointing at the previous consistent step rather
    // than at a step whose optimizer moments were never written.
    {
        // Susun dulu di memori, lalu commit atomik (tmp + rename): instance
        // interruptible (Vast bid) dihentikan dengan SIGKILL — tulis langsung
        // ke state_path bisa meninggalkan file kosong/terpotong kalau kill
        // jatuh di tengah jendela tulis, dan resume akan rusak karena file inilah
        // penanda komit. rename() POSIX atomik, sama seperti safetensors di atas.
        std::ostringstream ss;
        ss << "tokens_processed=" << tokens_done << "\n";
        ss << "extension_anchor=" << g_extension_anchor << "\n";
        ss << "step=" << step << "\n";
        ss << "phase=" << g_current_phase << "\n";
        ss << "ema_loss=" << ema_loss_val << "\n";
        ss << "ema_local_min=" << ema_local_min_val << "\n";
        ss << "lr_decay_factor=" << lr_decay_val << "\n";
        ss << "safety_mode=" << safety_mode_name(g_safety) << "\n";
        ss << "lr=" << g_lr << "\n";
        ss << "grad_clip=" << g_grad_clip << "\n";
        ss << "gnorm_ema=" << gnorm_ema << "\n";
        ss << "lr_adaptive_factor=" << lr_adaptive_factor << "\n";
        // The scaler adjusts this at runtime, so the CLI value is only a seed.
        ss << "loss_scale=" << g_loss_scale << "\n";
        ss << "tok_fingerprint=" << g_tok_fingerprint << "\n";
        ss << "optimizer=" << g_optimizer << "\n";
        ss << "rope_theta_global=" << ROPE_THETA_GLOBAL << "\n";
        ss << "clkt_tokens_read=" << g_clkt_tokens_read << "\n";
        ss << "clkt_tokens_exposed=" << g_clkt_tokens_exposed << "\n";
        ss << "clkt_tokens_loss=" << g_clkt_tokens_loss << "\n";
        ss << "clkt_pairs_complete=" << g_clkt_pairs_complete << "\n";
        ss << "clkt_pairs_committed=" << g_clkt_pairs_committed << "\n";
        ss << "seed=" << g_seed << "\n";
        ss << "ckpt_gen=" << g_ckpt_generation << "\n";
        if (!g_clkt_manifest.empty()) ss << "clkt_manifest=" << g_clkt_manifest << "\n";
        if (!g_pending_gate_tag.empty()) {
            ss << "pending_gate_tag=" << g_pending_gate_tag << "\n";
            ss << "pending_gate_gen=" << g_pending_gate_gen << "\n";
            ss << "pending_gate_seq=" << g_pending_gate_seq << "\n";
            ss << "pending_gate_step=" << g_pending_gate_step << "\n";
            ss << "pending_gate_model=" << g_pending_gate_model << "\n";
        }

        const std::string state_tmp = state_path + ".tmp";
        bool committed = false;
        {
            std::ofstream sf(state_tmp, std::ios::binary | std::ios::trunc);
            if (sf) {
                sf << ss.str();
                sf.flush();
                bool ok_w = sf.good();
                sf.close();
                if (ok_w) {
                    std::error_code rec;
                    fs::rename(state_tmp, state_path, rec);
                    committed = !rec;
                }
            }
        }
        if (!committed) {
            fprintf(stderr, "[ERR][CKPT] Failed atomic commit of %s\n", state_path.c_str());
            return false;
        }
    }

    printf("[CKPT] Saved: %s (%.1f MB) | %s tokens\n",
           model_path.c_str(), fs::file_size(model_path) / 1e6,
           fmt_tok(tokens_done).c_str());
    return fs::exists(model_path) && fs::file_size(model_path) > 0
        && fs::exists(optim_path) && fs::file_size(optim_path) > 0;
  } catch (const std::exception& e) {
    fprintf(stderr, "[ERR][CKPT] save_checkpoint failed: %s\n", e.what());
    return false;
  }
}

// ─── RoPE table pre-computation (FP64 phase math for 128K accuracy) ────────
struct RoPETables {
    std::vector<float> cos_host, sin_host;
    float *cos_dev = nullptr, *sin_dev = nullptr;
    int max_seq = 0, half_dim = 0;

    void destroy() {
        const bool unloading = (cudaPeekAtLastError() == cudaErrorCudartUnloading);
        if (!unloading) {
            if (cos_dev) cudaFree(cos_dev);
            if (sin_dev) cudaFree(sin_dev);
        }
        cos_dev = nullptr;
        sin_dev = nullptr;
    }

    void init(int max_seq_len, int d_head, float theta) {
        destroy();
        max_seq = max_seq_len;
        half_dim = d_head / 2;
        cos_host.resize((size_t)max_seq * half_dim);
        sin_host.resize((size_t)max_seq * half_dim);

        const double d_theta = (double)theta;
        const double d_dh    = (double)d_head;
        for (int pos = 0; pos < max_seq; pos++) {
            for (int j = 0; j < half_dim; j++) {
                double freq = (double)pos / std::pow(d_theta, (2.0 * (double)j) / d_dh);
                cos_host[(size_t)pos * half_dim + j] = (float)std::cos(freq);
                sin_host[(size_t)pos * half_dim + j] = (float)std::sin(freq);
            }
        }

        const size_t nbytes = cos_host.size() * sizeof(float);
        cudaError_t e1 = cudaMalloc(&cos_dev, nbytes);
        cudaError_t e2 = cudaMalloc(&sin_dev, nbytes);
        if (e1 != cudaSuccess || e2 != cudaSuccess || !cos_dev || !sin_dev) {
            fprintf(stderr, "[FATAL][RoPE] cudaMalloc failed (%zu bytes): %s / %s\n",
                    nbytes, cudaGetErrorString(e1), cudaGetErrorString(e2));
            std::abort();
        }
        cudaError_t c1 = cudaMemcpy(cos_dev, cos_host.data(), nbytes, cudaMemcpyHostToDevice);
        cudaError_t c2 = cudaMemcpy(sin_dev, sin_host.data(), nbytes, cudaMemcpyHostToDevice);
        if (c1 != cudaSuccess || c2 != cudaSuccess) {
            fprintf(stderr, "[FATAL][RoPE] cudaMemcpy H2D failed: %s / %s\n",
                    cudaGetErrorString(c1), cudaGetErrorString(c2));
            std::abort();
        }
    }

    ~RoPETables() { destroy(); }
};

// ─── Init model parameters (Xavier/He init, BUG-09 deterministic weight_seed) ──
std::vector<cuda::CudaTensor> init_params(uint32_t weight_seed = 42u) {
    std::vector<cuda::CudaTensor> p;
    std::mt19937 rng(weight_seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    auto make_weight = [&](int64_t rows, int64_t cols, float stddev) {
        size_t n = (size_t)(rows * cols);
        std::vector<act_t> host_fp16(n);
        for (size_t i = 0; i < n; i++)
            host_fp16[i] = float2act(norm(rng) * stddev);

        cuda::CudaTensor t({rows, cols}, cuda::kActDType);
        cudaMemcpy(t.data, host_fp16.data(), n * sizeof(act_t), cudaMemcpyHostToDevice);
        return t;
    };

    auto make_ones = [](int64_t d) {
        std::vector<act_t> host(d);
        for (int64_t i = 0; i < d; i++) host[i] = float2act(1.0f);
        cuda::CudaTensor t({d}, cuda::kActDType);
        cudaMemcpy(t.data, host.data(), d * sizeof(act_t), cudaMemcpyHostToDevice);
        return t;
    };

    // Embedding [V, D]
    p.push_back(make_weight(MODEL_VOCAB, D_MODEL, 0.02f));

    // L layers × 11 params each (wq,wk,wv,wo,w1,w2,w3,rms_attn,rms_ffn,q_norm,k_norm)
    // Apply GPT-2/Llama residual branch scaling 1/sqrt(2*N_LAYERS) to Wo and W2
    // so initial residual variance stays O(1) across 26+ layers.
    const float res_scale = 1.0f / sqrtf(2.0f * (float)std::max(1, N_LAYERS));
    for (int l = 0; l < N_LAYERS; l++) {
        float s  = 1.0f / sqrtf((float)D_MODEL);
        float sf = 1.0f / sqrtf((float)FFN_DIM);
        p.push_back(make_weight(D_MODEL, D_MODEL, s));               // Wq [D, D]
        p.push_back(make_weight(D_MODEL, N_KV_HEADS * D_HEAD, s));   // Wk [D, KVD]
        p.push_back(make_weight(D_MODEL, N_KV_HEADS * D_HEAD, s));   // Wv [D, KVD]
        p.push_back(make_weight(D_MODEL, D_MODEL, s * res_scale));   // Wo [D, D]
        p.push_back(make_weight(D_MODEL, FFN_DIM, s));               // W1 linear [D, FFN]
        p.push_back(make_weight(FFN_DIM, D_MODEL, sf * res_scale));  // W2 down [FFN, D]
        p.push_back(make_weight(D_MODEL, FFN_DIM, s));               // W3 SiLU [D, FFN]
        p.push_back(make_ones(D_MODEL));                             // rms_attn [D]
        p.push_back(make_ones(D_MODEL));                             // rms_ffn [D]
        p.push_back(make_ones(D_HEAD));                              // q_norm [DH]
        p.push_back(make_ones(D_HEAD));                              // k_norm [DH]
    }

    // Final RMSNorm gamma [D]
    p.push_back(make_ones(D_MODEL));

    size_t total_params = 0;
    for (auto& t : p) total_params += t.numel();
    printf("[INIT] %zu tensors | %.1fM parameters (%s)\n",
           p.size(), total_params / 1e6, ACT_DTYPE_NAME);
    return p;
}

// ─── Checkpoint frequency ──────────────────────────────────────────────────
bool should_checkpoint(int step) {
    return (step % g_save_every == 0) && step > 0;
}

// ─── Main ──────────────────────────────────────────────────────────────────
int main(int argc, char** argv) {
    signal(SIGTERM, signal_handler);
    signal(SIGINT, signal_handler);

    // ─── Parse CLI ─────────────────────────────────────────────────────────
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--data_dir" && i+1 < argc)       g_data_dir = argv[++i];
        else if (arg == "--checkpoint_dir" && i+1 < argc) g_checkpoint_dir = argv[++i];
        else if (arg == "--arch_config" && i+1 < argc) g_arch_config = argv[++i];
        else if (arg == "--vocab_dir" && i+1 < argc)  g_vocab_dir = argv[++i];
        else if (arg == "--bpe" && i+1 < argc)        g_bpe_path = argv[++i];
        else if (arg == "--max_tokens" && i+1 < argc) {
            g_max_tokens = parse_token_count(argv[++i]);
            g_max_tokens_explicit = true;
        }
        else if (arg == "--optimizer" && i+1 < argc) {
            g_optimizer = argv[++i];
            if (g_optimizer != "adamw" && g_optimizer != "muon") {
                fprintf(stderr, "[ERR] --optimizer must be 'adamw' or 'muon'\n");
                return 1;
            }
        }
        else if (arg == "--muon_beta" && i+1 < argc)     g_muon_beta = std::stof(argv[++i]);
        else if (arg == "--muon_lr_mult" && i+1 < argc)  g_muon_lr_mult = std::stof(argv[++i]);
        else if (arg == "--muon_ns_steps" && i+1 < argc) g_muon_ns_steps = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--lr_schedule" && i+1 < argc) {
            g_lr_schedule = argv[++i];
            if (g_lr_schedule != "cosine" && g_lr_schedule != "wsd") {
                fprintf(stderr, "[ERR] --lr_schedule must be 'cosine' or 'wsd'\n");
                return 1;
            }
        }
        else if (arg == "--wsd_warmup_tokens" && i+1 < argc) g_wsd_warmup_tokens = parse_token_count(argv[++i]);
        else if (arg == "--wsd_decay_tokens" && i+1 < argc)  g_wsd_decay_tokens  = parse_token_count(argv[++i]);
        else if (arg == "--wsd_decay_shape" && i+1 < argc) {
            g_wsd_decay_shape = argv[++i];
            if (g_wsd_decay_shape != "sqrt" && g_wsd_decay_shape != "cosine" && g_wsd_decay_shape != "linear") {
                fprintf(stderr, "[ERR] --wsd_decay_shape must be 'sqrt', 'cosine', or 'linear'\n");
                return 1;
            }
        }
        else if (arg == "--min_lr" && i+1 < argc)        g_min_lr_override = std::max(0.0f, std::stof(argv[++i]));
        else if (arg == "--curriculum" && i+1 < argc)    g_curriculum_spec = argv[++i];
        else if (arg == "--batch_size" && i+1 < argc) g_batch_size = std::stoi(argv[++i]);
        else if ((arg == "--seq" || arg == "--max_seq") && i+1 < argc) g_max_seq = std::stoi(argv[++i]);
        else if (arg == "--grad_accum" && i+1 < argc) g_grad_accum = std::max(1, std::stoi(argv[++i]));
        else if (arg == "--global_batch_tokens" && i+1 < argc) g_global_batch_tokens = std::stoull(argv[++i]);
        else if (arg == "--ce_chunk_size" && i+1 < argc) g_ce_chunk_size = std::max(0, std::stoi(argv[++i]));
        else if (arg == "--z_loss" && i+1 < argc)     g_z_loss_coeff = std::max(0.0f, std::stof(argv[++i]));
        else if (arg == "--no_doc_mask")              g_doc_mask = false;
        else if (arg == "--doc_mask")                 g_doc_mask = true;
        else if (arg == "--fp8")                      g_use_fp8 = true;
        else if (arg == "--no_fp8")                   g_use_fp8 = false;
        else if (arg == "--fp8_fast_accum")           g_fp8_fast_accum = true;
        else if (arg == "--grad_ckpt" && i+1 < argc) {
            std::string cm = argv[++i];
            if (cm == "off")       g_grad_ckpt = GradCkptMode::Off;
            else if (cm == "on")   g_grad_ckpt = GradCkptMode::On;
            else if (cm == "auto") g_grad_ckpt = GradCkptMode::Auto;
            else { fprintf(stderr, "[ERR] --grad_ckpt must be 'off', 'on', or 'auto'\n"); return 1; }
        }
        else if (arg == "--lr" && i+1 < argc)         g_lr = std::stof(argv[++i]);
        else if (arg == "--grad_clip" && i+1 < argc) g_grad_clip = std::stof(argv[++i]);
        else if (arg == "--safety" && i+1 < argc) {
            std::string sm = argv[++i];
            if (sm == "legacy")      g_safety = SafetyMode::Legacy;
            else if (sm == "light")  g_safety = SafetyMode::Light;
            else if (sm == "adaptive") g_safety = SafetyMode::Adaptive;
            else { fprintf(stderr, "[ERR] --safety must be 'legacy', 'light', or 'adaptive'\n"); return 1; }
        }
        else if (arg == "--save_every" && i+1 < argc) g_save_every = std::stoi(argv[++i]);
        else if (arg == "--log_every" && i+1 < argc)  g_log_every = std::stoi(argv[++i]);
        else if (arg == "--loss_scale" && i+1 < argc) g_loss_scale = std::stof(argv[++i]);
        else if (arg == "--upload_every" && i+1 < argc) g_upload_every = std::stoi(argv[++i]);
        else if (arg == "--upload_prep_ahead" && i+1 < argc) {
            ++i;
            fprintf(stderr, "[WARN] --upload_prep_ahead is deprecated and ignored (uploads use instant hard-link snapshots)\n");
        }
        else if (arg == "--upload_script" && i+1 < argc) g_upload_script = argv[++i];
        else if (arg == "--upload_on_phase_end")         g_upload_on_phase_end = true;
        else if (arg == "--no_upload_on_phase_end")      g_upload_on_phase_end = false;
        else if (arg == "--vram_probe_on_switch")        g_vram_probe_on_switch = true;
        else if (arg == "--no_vram_probe_on_switch")     g_vram_probe_on_switch = false;
        else if (arg == "--debug_steps" && i+1 < argc)   g_debug_steps = std::max(0, std::stoi(argv[++i]));
        else if (arg == "--eval_every_tokens" && i+1 < argc) g_eval_every_tokens = std::stoull(argv[++i]);
        else if (arg == "--eval_infer_bin" && i+1 < argc)   g_eval_infer_bin = argv[++i];
        else if (arg == "--clkt_manifest" && i+1 < argc)    g_clkt_manifest = argv[++i];
        else if (arg == "--clkt_debug_mask")                g_clkt_debug_mask = true;
        else if (arg == "--clkt_eval_probes" && i+1 < argc) g_clkt_eval_probes = argv[++i];
        else if (arg == "--clkt_eval_unseen" && i+1 < argc) g_clkt_eval_unseen = argv[++i];
        else if (arg == "--clkt_eval_out" && i+1 < argc)    g_clkt_eval_out = argv[++i];
        else if (arg == "--eval_6lang_suite")               g_eval_6lang_suite = true;
        else if (arg == "--eval_retention_baseline" && i+1 < argc) g_eval_retention_baseline = argv[++i];
        else if (arg == "--eval_6lang_out" && i+1 < argc)   g_eval_6lang_out = argv[++i];
        else if (arg == "--seed" && i+1 < argc)             g_seed = std::stoull(argv[++i]);
        else if (arg == "--resume")                   g_resume = true;
        else if (arg == "--ddp")                      g_use_ddp = true;
        else if (arg == "--num_gpus" && i+1 < argc)   g_num_gpus = std::stoi(argv[++i]);
        else if (arg == "--help") {
            printf("Usage: train_pretrain_cuda [options]\n");
            printf("  --data_dir <path>         Corpus directory [data/corpus_180b_6lang]\n");
            printf("  --checkpoint_dir <path>   Checkpoint output [checkpoints]\n");
            printf("  --arch_config <path>      Architecture JSON [built-in Tier A 1.37B]\n");
            printf("  --vocab_dir <path>        Vocab directory [vocab_10]\n");
            printf("  --bpe <path>              BPE binary model path (optional)\n");
            printf("  --max_tokens <N>          Token budget (supports K/M/B, e.g. 180B) [2B]\n");
            printf("  --optimizer <name>        Optimizer: 'adamw' or 'muon' (Muon 2D + AdamW 1D/embed) [adamw]\n");
            printf("  --muon_beta <float>       Muon Nesterov momentum beta [0.95]\n");
            printf("  --muon_lr_mult <float>    Muon LR multiplier vs --lr [1.0]\n");
            printf("  --muon_ns_steps <N>       Muon Newton-Schulz iterations [5]\n");
            printf("  --lr_schedule <name>      LR schedule: 'cosine' or 'wsd' (Warmup-Stable-Decay) [cosine]\n");
            printf("  --wsd_warmup_tokens <N>   WSD warmup tokens (supports K/M/B) [auto: min(2%%, 1.5B)]\n");
            printf("  --wsd_decay_tokens <N>    WSD decay/anneal tokens (supports K/M/B) [auto: 10%%]\n");
            printf("  --wsd_decay_shape <name>  WSD decay curve: 'sqrt', 'cosine', or 'linear' [sqrt]\n");
            printf("  --min_lr <float>          Floor LR [auto: 0.0 for WSD, 0.1*lr for cosine]\n");
            printf("  --curriculum <spec>       Context curriculum: '100b', '180b_128k', '220b_128k', '225b_128k', '235b_128k', '240b_128k', '260b_128k', or 'seq:toks[@theta],...'\n");
            printf("  --clkt_manifest <path>    CLKT 5D manifest JSON (enables pair-preserving packer & non-PAD budget)\n");
            printf("  --clkt_debug_mask         Verify doc_id/pos_id/mask invariants for every CLKT PairSpan\n");
            printf("  --clkt_eval_probes <path> CLKT dev probes JSONL for phase-end evaluation gate\n");
            printf("  --clkt_eval_unseen <path> CLKT unseen control JSONL for phase-end evaluation gate\n");
            printf("  --clkt_eval_out <dir>     Output root for CLKT phase-end evaluation reports\n");
            printf("  --eval_6lang_suite        Run unified 6-pillar eval_6lang_suite.py at end of training\n");
            printf("  --eval_retention_baseline <ckpt> Before-DAPT .safetensors for anti-forgetting PPL check\n");
            printf("  --eval_6lang_out <dir>    Output directory for unified 6-pillar eval suite\n");
            printf("  --seed <N>                Base RNG seed controlling weights, data & shuffle [42]\n");
            printf("  --upload_on_phase_end     Save & synchronously upload ckpt at each context phase end [default: on]\n");
            printf("  --no_upload_on_phase_end  Disable automatic upload at context phase boundaries\n");
            printf("  --vram_probe_on_switch    Probe GPU VRAM before escalating context; stop cleanly if OOM [default: on]\n");
            printf("  --no_vram_probe_on_switch Disable GPU VRAM probe on context switch\n");
            printf("  --batch_size <N>          Batch size per GPU [8]\n");
            printf("  --seq <N>                 Sequence length (single-phase) [2048]\n");
            printf("  --grad_accum <N>          Gradient accumulation micro-steps [1]\n");
            printf("  --global_batch_tokens <N> Target tokens/global step (auto-sets grad_accum) [0=off]\n");
            printf("  --grad_ckpt <mode>        Activation checkpointing: 'auto', 'on', 'off' [auto]\n");
            printf("  --ce_chunk_size <N>       Chunked LM-head/CE token block size (0=unchunked) [2048]\n");
            printf("  --z_loss <float>          Fused Z-loss coefficient (0=off) [1e-4]\n");
            printf("  --no_doc_mask             Disable intra-document attention mask & RoPE pos reset\n");
            printf("  --fp8                     Enable FP8 cuBLASLt GEMMs on hidden linear layers (sm_89+)\n");
            printf("  --fp8_fast_accum          Use FP8 fast_accum mode (faster, slightly lower accum precision)\n");
            printf("  --lr <float>              Peak learning rate [3e-4 light / 1.5e-4 legacy]\n");
            printf("  --grad_clip <float>       Gradient clipping threshold [0.5]\n");
            printf("  --loss_scale <float>      FP16 loss scale [4096] (1.0 for BF16)\n");
            printf("  --safety <mode>           Safety: 'light', 'legacy', or 'adaptive' [light]\n");
            printf("    light  — no auto-decay, soft phase cooldown, resume-safe\n");
            printf("    legacy — full auto-decay + aggressive cooldown (original)\n");
            printf("  --save_every <N>          Checkpoint every N steps [500]\n");
            printf("  --debug_steps <N>         Check forward NaN/Inf for first N steps [0=off]\n");
            printf("  --eval_every_tokens <N>   Run inference eval every N tokens [0=off]\n");
            printf("  --eval_infer_bin <PATH>   Path to infer binary [./build_infer/infer]\n");
            printf("  --log_every <N>           Log every N steps [10]\n");
            printf("  --resume                  Resume from checkpoint\n");
            printf("  --ddp                     Enable multi-GPU DDP (NCCL)\n");
            printf("  --num_gpus <N>            Number of GPUs for DDP [0=auto]\n");
            return 0;
        }
        else {
            fprintf(stderr, "[ERR] Unknown or incomplete CLI argument: '%s' (run with --help)\n", arg.c_str());
            return 1;
        }
    }

    // Validate positive CLI numeric parameters before any GPU initialization
    if (g_batch_size <= 0 || g_max_seq <= 1 || g_grad_accum <= 0 ||
        g_save_every <= 0 || g_log_every <= 0 || g_max_tokens == 0 ||
        !std::isfinite(g_lr) || g_lr <= 0.0f ||
        !std::isfinite(g_loss_scale) || g_loss_scale < 1.0f ||
        !std::isfinite(g_grad_clip) || g_grad_clip < 0.0f) {
        fprintf(stderr, "[ERR] Invalid CLI parameters: batch_size=%d seq=%d grad_accum=%d "
                        "save_every=%d log_every=%d max_tokens=%llu lr=%g loss_scale=%g grad_clip=%g\n",
                g_batch_size, g_max_seq, g_grad_accum, g_save_every, g_log_every,
                (unsigned long long)g_max_tokens, g_lr, g_loss_scale, g_grad_clip);
        return 1;
    }
    if (g_debug_steps > 0) ts::g_debug_fwd_count = g_debug_steps;

    // ─── Init CUDA ─────────────────────────────────────────────────────────
    // Architecture must be resolved before any tensor is sized.
    if (!g_arch_config.empty() && !arch::load(g_arch_config, g_arch)) return 1;
    sync_arch();

    // RoPE tables are cut to MAX_SEQ_LEN; a longer --seq would index past them.
    if (g_max_seq > MAX_SEQ_LEN) {
        fprintf(stderr, "[ERR] --seq %d exceeds max_seq_len %d in the arch config\n",
                g_max_seq, MAX_SEQ_LEN);
        return 1;
    }

    // Auto-detect GPU count WITHOUT calling CUDA runtime (fork() after CUDA init is UB!)
    if (g_use_ddp) {
#ifndef USE_DDP
        fprintf(stderr, "[ERR] --ddp requested, but binary was built without USE_DDP (NCCL). Rebuild with -DUSE_DDP=ON.\n");
        return 1;
#else
        if (g_num_gpus <= 0) {
            g_num_gpus = detect_num_gpus_pre_fork();
            if (g_num_gpus < 2) {
                printf("[DDP] Only %d GPU detected (pre-fork) — disabling DDP, running single GPU\n", g_num_gpus);
                g_use_ddp = false;
                g_num_gpus = 1;
            } else {
                printf("[DDP] Auto-detected %d GPUs (pre-fork, CUDA runtime untouched)\n", g_num_gpus);
            }
        }
#endif
    }
    if (!g_use_ddp) g_num_gpus = 1;

    // For DDP we MUST fork BEFORE any CUDA call (CUDA context does not survive
    // fork). So: fork first -> ctx.init(local device) -> create NCCL comm.
#ifdef USE_DDP
    int ddp_device = 0;
    if (g_use_ddp) {
        if (!cuda::ddp::init(g_num_gpus)) {
            fprintf(stderr, "[ERR] DDP fork failed\n");
            return 1;
        }
        ddp_device = cuda::ddp::device_for_rank();
    }
    cuda::ctx.init(ddp_device);
    cuda::nvml_init();
    if (g_use_ddp) {
        if (!cuda::ddp::init_nccl()) {
            fprintf(stderr, "[ERR] NCCL init failed\n");
            return 1;
        }
    }
#else
    cuda::ctx.init(0);
    cuda::nvml_init();
#endif

    // Validate FP8 request against build flags and detected GPU compute capability
    if (g_use_fp8) {
#ifndef USE_FP8
        printf("[FP8] WARN: --fp8 requested, but binary was built without USE_FP8 "
               "(requires sm_89+ / CUDA 11.8+). Falling back to %s.\n", ACT_DTYPE_NAME);
        g_use_fp8 = false;
#else
        if (!cuda::ctx.supports_fp8 || !cuda::ctx.cublaslt_handle || !cuda::ctx.fp8_scratch_dev) {
            printf("[FP8] WARN: --fp8 requested, but GPU sm_%d%d does not support FP8 Tensor Cores "
                   "(requires sm_89+). Falling back to %s.\n",
                   cuda::ctx.compute_cap_major, cuda::ctx.compute_cap_minor, ACT_DTYPE_NAME);
            g_use_fp8 = false;
        }
#endif
    }

    printf("\n╔══════════════════════════════════════════════════════════╗\n");
    printf("║  Transformer — CUDA Pre-training (sm_%d%d)                 ║\n",
           cuda::ctx.compute_cap_major, cuda::ctx.compute_cap_minor);
    printf("║  D=%d L=%d QH=%d KVH=%d DH=%d FFN=%d V=%d        ║\n",
           D_MODEL, N_LAYERS, N_Q_HEADS, N_KV_HEADS, D_HEAD, FFN_DIM, MODEL_VOCAB);
    printf("║  Params: %.1fM                                           ║\n",
           g_arch.param_count() / 1e6);
    printf("║  Precision: %s%s | Optimizer: %-5s | DDP: %s         ║\n",
           ACT_DTYPE_NAME, g_use_fp8 ? "+FP8" : "",
           g_optimizer.c_str(), g_use_ddp ? "ON " : "OFF");
    printf("║  Tokens: %-10s | Batch: %-3d | Seq: %-4d            ║\n",
           fmt_tok(g_max_tokens).c_str(), g_batch_size, g_max_seq);
    printf("║  Safety: %-7s | LR: %-8.1e                             ║\n",
           safety_mode_name(g_safety), g_lr);
    printf("║  Grad clip: %-5.1f                                       ║\n",
           g_grad_clip);
    if (g_eval_every_tokens > 0)
        printf("║  Eval: every %s tokens                                  ║\n",
               fmt_tok(g_eval_every_tokens).c_str());
    printf("╚══════════════════════════════════════════════════════════╝\n\n");

    // ─── Load tokenizer ────────────────────────────────────────────────────
    BPEEncoder tok;
    bool tok_loaded = false;
    if (!g_bpe_path.empty()) {
        tok_loaded = tok.load(g_bpe_path);
        if (!tok_loaded)
            fprintf(stderr, "[WARN] BPE binary unusable (%s) — falling back to %s\n",
                    g_bpe_path.c_str(), g_vocab_dir.c_str());
    }
    if (!tok_loaded) {
        try {
            tok.load_vocab(g_vocab_dir);
            tok_loaded = tok.vocab_size() > 0;
        } catch (const std::exception& e) {
            fprintf(stderr, "[ERR] %s\n", e.what());
            return 1;
        }
    }
    printf("[TOK] Loaded: vocab_size=%zu\n", tok.vocab_size());

    int tok_bos = tok.bos_id(), tok_eos = tok.eos_id(), tok_pad = tok.pad_id();
    // An empty/partial tokenizer yields special_id() == UINT32_MAX, which
    // becomes -1 here and then indexes the embedding table out of bounds
    // ("[CUDA-ERR] embed_fwd: invalid argument"). Fail loudly instead.
    if (!tok_loaded || tok.vocab_size() == 0 ||
        tok_bos < 0 || tok_eos < 0 ||
        tok_bos >= MODEL_VOCAB || tok_eos >= MODEL_VOCAB) {
        fprintf(stderr, "[ERR] Tokenizer invalid: vocab=%zu bos=%d eos=%d pad=%d "
                        "(model vocab=%d)\n",
                tok.vocab_size(), tok_bos, tok_eos, tok_pad, MODEL_VOCAB);
        return 1;
    }
    if ((int)tok.vocab_size() != MODEL_VOCAB) {
        fprintf(stderr, "[ERR] Tokenizer vocab %zu != model vocab %d — "
                        "embedding rows and token ids would not line up\n",
                tok.vocab_size(), MODEL_VOCAB);
        return 1;
    }
    if (tok_pad < 0) tok_pad = tok_bos;

    // Vocab size cannot tell vocab_7 from vocab_8 — both are 49152 — so a
    // resume or an SFT stage pointed at the wrong tokenizer would train
    // happily against ids that mean something else. Fingerprint the actual
    // encoding behaviour, which also captures the merge table.
    {
        static const char* kProbe =
            "The capital of Japan is Tokyo.\n日本語のテキストです。コンピュータ\n"
            "def f(x):\n    return x + 1\n\\frac{1}{2} + \\sqrt{3} = 0";
        auto ids = tok.encode(std::string(kProbe), false, false);
        uint64_t h = 1469598103934665603ULL;      // FNV-1a
        for (auto id : ids) {
            uint64_t v = (uint64_t)id;
            for (int b = 0; b < 4; b++) { h ^= (v >> (8 * b)) & 0xFF; h *= 1099511628211ULL; }
        }
        g_tok_fingerprint = h;
        printf("[TOK] fingerprint=%016llx (%zu probe tokens)\n",
               (unsigned long long)h, ids.size());
    }

    // ─── Init model (BUG-09: separated weight RNG stream identical across arms A-D) ─
    const uint32_t weight_seed = (g_seed == 42ULL)
        ? 42u
        : (uint32_t)(clkt_mix64(g_seed ^ 0x1111111111111111ULL) & 0xFFFFFFFFULL);
    printf("[SEED] base=%llu weight_seed=%u\n", (unsigned long long)g_seed, weight_seed);
    auto params = init_params(weight_seed);

    // Master weights (FP32 for optimizer precision)
    std::vector<cuda::CudaTensor> master_params;
    for (auto& p : params) {
        master_params.push_back(cuda::astype(p, cuda::DType::F32));
    }

    // Allocate optimizer states (FP32):
    //   - AdamW: FP32 m + FP32 v for every parameter tensor
    //   - Muon : FP32 m for all tensors; FP32 v ONLY for AdamW-group (1D/embed) -> saves 3.31 GiB VRAM!
    const bool use_muon = (g_optimizer == "muon");
    std::vector<cuda::CudaTensor> adamw_m, adamw_v;
    adamw_m.reserve(params.size());
    adamw_v.reserve(params.size());
    for (size_t i = 0; i < params.size(); i++) {
        auto& p = params[i];
        adamw_m.push_back(cuda::zeros_like(cuda::CudaTensor(p.shape_vec(), cuda::DType::F32)));
        if (use_muon && cuda::MultiTensorMuonAdamW::is_muon_param(i, p, N_LAYERS)) {
            adamw_v.emplace_back(); // empty tensor: Muon 2D weights need no second-moment buffer!
        } else {
            adamw_v.push_back(cuda::zeros_like(cuda::CudaTensor(p.shape_vec(), cuda::DType::F32)));
        }
    }

    // ─── Spike-detection / auto-decay / cooldown state ─────────────────────
    // Declared before the resume block because train_state.txt parsing
    // (inside the resume block below) needs read/write access to these.
    float ema_loss = logf((float)MODEL_VOCAB);  // uniform-prediction loss at init
    bool  ema_initialized = false;
    static constexpr float kEmaBeta = 0.95f;
    float last_grad_norm = 0.0f;

    // ─── Cross-platform resume: detect LR/clip changes, trigger warmup ────
    float saved_lr = g_lr;           // default: same as current
    uint64_t saved_tok_fingerprint = 0;
    float saved_grad_clip = g_grad_clip;
    bool lr_changed = false;
    bool clip_changed = false;

    float ema_local_min = 11.1f;    // running local minimum of EMA
    float lr_decay_factor = 1.0f;   // LR multiplier (1.0 = no decay)
    int steps_since_last_decay_trigger = 0;
    bool last_decay_was_recovery = false;

    // ─── GLALR: gnorm-loss adaptive LR (adaptive mode only) ─────────────────
    static constexpr float kGnormEmaBeta       = 0.95f;
    static constexpr float kGnormEmaThreshold  = 5.0f;
    static constexpr int   kGnormHighSteps     = 10;
    static constexpr int   kGnormRecoverySteps = 50;
    static constexpr float kLrAdaptiveDecay    = 0.5f;
    static constexpr float kLrAdaptiveFloor    = 0.2f;
    // gnorm_ema & lr_adaptive_factor are file-scope (persist across ckpt)
    int   gnorm_high_cnt     = 0;
    int   gnorm_stable_cnt   = 0;
    std::vector<float> loss_history;
    int   loss_history_idx = 0;

    // ─── Phase cooldown config (mode-dependent) ──────────────────────────────
    // Light mode: softer cooldown, shorter ramp — designed for frequent resume
    // Legacy mode: aggressive cooldown — original behaviour
    const int   kPhaseWarmupSteps   = (g_safety == SafetyMode::Legacy) ? 200 : 100;
    const float kPhaseCooldownFloor = (g_safety == SafetyMode::Legacy) ? 0.3f : 0.5f;
    // Auto-decay constants (used only in legacy mode)
    static constexpr float kAutoDecayThreshold  = 0.08f;
    static constexpr float kAutoDecayFactor     = 0.7f;
    static constexpr float kMinLrDecayFactor    = 0.2f;
    static constexpr int   kAutoDecayCheckEvery  = 20;
    static constexpr float kRecoveryTolerance   = 0.02f;
    static constexpr int   kRecoveryStableSteps  = 100;
    int phase_switch_step = 0;    // set after resume block

    // ─── Resume checkpoint ─────────────────────────────────────────────────
    int start_step = 0;
    if (g_resume) {
        std::string ckpt_path = g_checkpoint_dir + "/ckpt_pretrain.safetensors";
        std::string state_path = g_checkpoint_dir + "/train_state.txt";
        if (fs::exists(ckpt_path)) {
            printf("[RESUME] Loading: %s\n", ckpt_path.c_str());
            try {
                SafeTensorsLoader loader(ckpt_path);

                auto verify_and_load_param = [&](cuda::CudaTensor& t, const std::string& name) {
                    const TensorDesc& td = loader.tensor(name);
                    if (td.numel() != t.numel()) {
                        throw std::runtime_error("Shape/numel mismatch on '" + name +
                                                 "': ckpt=" + std::to_string(td.numel()) +
                                                 " vs model=" + std::to_string(t.numel()));
                    }
                    std::vector<act_t> pbuf(t.numel());
                    loader.read_into_act(name, pbuf.data(), t.numel());
                    cudaMemcpy(t.data, pbuf.data(), t.nbytes, cudaMemcpyHostToDevice);
                };

                // Load embedding
                verify_and_load_param(params[0], "embed.weight");

                // Load layers
                const char* layer_names[ts::kLayerParams] = {
                    "wq","wk","wv","wo","w1","w2","w3","rms_attn","rms_ffn","q_norm","k_norm"
                };
                for (int l = 0; l < N_LAYERS; l++) {
                    int base = ts::layer_base(l);
                    for (int n = 0; n < ts::kLayerParams; n++) {
                        std::string tname = "layer." + std::to_string(l) + "." + layer_names[n] + ".weight";
                        if (n >= 9 && !loader.has_tensor(tname)) {
                            // Backward-compatible with pre-QK-Norm checkpoints: keep ones init
                            continue;
                        }
                        verify_and_load_param(params[base + n], tname);
                    }
                }

                // Load final RMS
                verify_and_load_param(params[ts::final_rms_index(N_LAYERS)], "final_rms.weight");

                // Default FP32 master weights from loaded BF16/FP16 params (overridden below
                // if ckpt_optim.safetensors contains full-precision FP32 master.* tensors)
                for (size_t i = 0; i < params.size(); i++) {
                    master_params[i] = cuda::astype(params[i], cuda::DType::F32);
                }

                // ─── Load optimizer states + FP32 master weights if available ───
                std::string optim_path = g_checkpoint_dir + "/ckpt_optim.safetensors";
                if (fs::exists(optim_path)) {
                    printf("[RESUME] Loading optimizer: %s\n", optim_path.c_str());
                    SafeTensorsLoader opt_loader(optim_path);
                    size_t restored_opt = 0, restored_master = 0;

                    auto load_f32_tensor = [&](cuda::CudaTensor& t, const std::string& name, size_t& counter) {
                        if (!t.data || t.numel() == 0 || !opt_loader.has_tensor(name)) return;
                        std::vector<float> hbuf(t.numel());
                        opt_loader.read_into_f32(name, hbuf.data(), t.numel());
                        cudaMemcpy(t.data, hbuf.data(), t.numel() * sizeof(float), cudaMemcpyHostToDevice);
                        counter++;
                    };

                    // Embedding
                    load_f32_tensor(adamw_m[0], "m.embed", restored_opt);
                    load_f32_tensor(adamw_v[0], "v.embed", restored_opt);
                    load_f32_tensor(master_params[0], "master.embed", restored_master);

                    // Layers
                    for (int l = 0; l < N_LAYERS; l++) {
                        int base = ts::layer_base(l);
                        for (int i = 0; i < ts::kLayerParams; i++) {
                            std::string prefix = "layer." + std::to_string(l) + "." + layer_names[i];
                            load_f32_tensor(adamw_m[base + i], "m." + prefix, restored_opt);
                            load_f32_tensor(adamw_v[base + i], "v." + prefix, restored_opt);
                            load_f32_tensor(master_params[base + i], "master." + prefix, restored_master);
                        }
                    }

                    // Final RMS
                    int frms_idx = ts::final_rms_index(N_LAYERS);
                    load_f32_tensor(adamw_m[frms_idx], "m.final_rms", restored_opt);
                    load_f32_tensor(adamw_v[frms_idx], "v.final_rms", restored_opt);
                    load_f32_tensor(master_params[frms_idx], "master.final_rms", restored_master);

                    printf("[RESUME] Restored %zu optimizer tensors + %zu FP32 master tensors%s\n",
                           restored_opt, restored_master,
                           restored_master == 0 ? " (legacy ckpt: master rebuilt from weights)" : "");
                } else {
                    printf("[RESUME] No optimizer checkpoint — cold start (m=0, v=0)\n");
                }
            } catch (const std::exception& e) {
                fprintf(stderr, "[ERR][RESUME] Failed to load checkpoint (%s): %s\n",
                        ckpt_path.c_str(), e.what());
                return 1;
            }

            // Restore training state
            if (fs::exists(state_path)) {
                std::ifstream sf(state_path);
                std::string line;
                while (std::getline(sf, line)) {
                    auto parse_ull = [&](const char* field, size_t off) {
                        try { return std::stoull(line.substr(off)); }
                        catch (const std::exception& e) {
                            printf("[RESUME-ERR] stoull('%s') failed: %s — line='%s'\n",
                                   line.substr(off).c_str(), e.what(), line.c_str());
                            throw;
                        }
                    };
                    auto parse_int = [&](const char* field, size_t off) {
                        try { return std::stoi(line.substr(off)); }
                        catch (const std::exception& e) {
                            printf("[RESUME-ERR] stoi('%s') failed: %s — line='%s'\n",
                                   line.substr(off).c_str(), e.what(), line.c_str());
                            throw;
                        }
                    };
                    auto parse_flt = [&](const char* field, size_t off) {
                        try { return std::stof(line.substr(off)); }
                        catch (const std::exception& e) {
                            printf("[RESUME-ERR] stof('%s') failed: %s — line='%s'\n",
                                   line.substr(off).c_str(), e.what(), line.c_str());
                            throw;
                        }
                    };
                    if (line.find("tokens_processed=") == 0)
                        g_tokens_processed = parse_ull("tokens_processed", 17);
                    else if (line.find("clkt_tokens_read=") == 0)
                        g_clkt_tokens_read = parse_ull("clkt_tokens_read", 17);
                    else if (line.find("clkt_tokens_exposed=") == 0)
                        g_clkt_tokens_exposed = parse_ull("clkt_tokens_exposed", 20);
                    else if (line.find("clkt_tokens_loss=") == 0)
                        g_clkt_tokens_loss = parse_ull("clkt_tokens_loss", 17);
                    else if (line.find("clkt_pairs_complete=") == 0)
                        g_clkt_pairs_complete = parse_ull("clkt_pairs_complete", 20);
                    else if (line.find("clkt_pairs_committed=") == 0)
                        g_clkt_pairs_committed = parse_ull("clkt_pairs_committed", 21);
                    else if (line.find("ckpt_gen=") == 0)
                        g_ckpt_generation = parse_ull("ckpt_gen", 9);
                    else if (line.find("pending_gate_tag=") == 0) {
                        g_pending_gate_tag = line.substr(17);
                        while (!g_pending_gate_tag.empty() && (g_pending_gate_tag.back() == '\r' || g_pending_gate_tag.back() == '\n'))
                            g_pending_gate_tag.pop_back();
                    }
                    else if (line.find("pending_gate_gen=") == 0)
                        g_pending_gate_gen = parse_ull("pending_gate_gen", 17);
                    else if (line.find("pending_gate_seq=") == 0)
                        g_pending_gate_seq = parse_int("pending_gate_seq", 17);
                    else if (line.find("pending_gate_step=") == 0)
                        g_pending_gate_step = parse_int("pending_gate_step", 18);
                    else if (line.find("pending_gate_model=") == 0) {
                        g_pending_gate_model = line.substr(19);
                        while (!g_pending_gate_model.empty() && (g_pending_gate_model.back() == '\r' || g_pending_gate_model.back() == '\n'))
                            g_pending_gate_model.pop_back();
                    }
                    else if (line.find("extension_anchor=") == 0)
                        g_extension_anchor = parse_ull("extension_anchor", 17);
                    else if (line.find("step=") == 0)
                        start_step = parse_int("step", 5);
                    else if (line.find("phase=") == 0)
                        g_current_phase = parse_int("phase", 6);
                    else if (line.find("lr_decay_factor=") == 0) {
                        lr_decay_factor = parse_flt("lr_decay_factor", 16);
                        if (!std::isfinite(lr_decay_factor))
                            lr_decay_factor = 1.0f;
                        if (g_safety == SafetyMode::Light)
                            lr_decay_factor = 1.0f;
                    }
                    else if (line.find("ema_local_min=") == 0) {
                        ema_local_min = parse_flt("ema_local_min", 14);
                        if (std::isnan(ema_local_min) || std::isinf(ema_local_min))
                            ema_local_min = 11.1f;
                    }
                    else if (line.find("ema_loss=") == 0) {
                        ema_loss = parse_flt("ema_loss", 9);
                        ema_initialized = !std::isnan(ema_loss) && !std::isinf(ema_loss);
                        if (!ema_initialized)
                            printf("[RESUME] EMA was NaN/Inf — reinitializing\n");
                    }
                    else if (line.find("lr=") == 0) {
                        saved_lr = parse_flt("lr", 3);
                        if (!std::isfinite(saved_lr)) saved_lr = g_lr;
                    }
                    else if (line.find("grad_clip=") == 0) {
                        saved_grad_clip = parse_flt("grad_clip", 10);
                        if (!std::isfinite(saved_grad_clip)) saved_grad_clip = g_grad_clip;
                    }
                    else if (line.find("gnorm_ema=") == 0) {
                        gnorm_ema = parse_flt("gnorm_ema", 10);
                        if (!std::isfinite(gnorm_ema)) gnorm_ema = 0.0f;
                    }
                    else if (line.find("lr_adaptive_factor=") == 0) {
                        lr_adaptive_factor = parse_flt("lr_adaptive_factor", 19);
                        if (!std::isfinite(lr_adaptive_factor)) lr_adaptive_factor = 1.0f;
                    }
                    else if (line.find("loss_scale=") == 0) {
#ifndef USE_BF16
                        float ls = parse_flt("loss_scale", 11);
                        if (std::isfinite(ls) && ls >= 1.0f) g_loss_scale = ls;
#endif
                    }
                    else if (line.find("tok_fingerprint=") == 0) {
                        saved_tok_fingerprint =
                            strtoull(line.substr(16).c_str(), nullptr, 10);
                    }
                    else if (line.find("optimizer=") == 0) {
                        std::string saved_opt = line.substr(10);
                        while (!saved_opt.empty() && (saved_opt.back() == '\r' || saved_opt.back() == '\n' || saved_opt.back() == ' '))
                            saved_opt.pop_back();
                        if (!saved_opt.empty() && saved_opt != g_optimizer) {
                            printf("[RESUME] WARN: checkpoint optimizer was '%s' but running with '%s'\n",
                                   saved_opt.c_str(), g_optimizer.c_str());
                        }
                    }
                    else if (line.find("rope_theta_global=") == 0) {
                        float rt = parse_flt("rope_theta_global", 18);
                        if (std::isfinite(rt) && rt > 100.0f) {
                            ROPE_THETA_GLOBAL = rt;
                            ROPE_THETA = rt;
                            g_arch.rope_theta_global = rt;
                            g_arch.rope_theta = rt;
                        }
                    }
                }
            }
            if (saved_tok_fingerprint != 0 &&
                saved_tok_fingerprint != g_tok_fingerprint) {
                fprintf(stderr,
                    "\n[ERR] Tokenizer mismatch on resume.\n"
                    "      checkpoint was trained with fingerprint %016llx\n"
                    "      but --vocab_dir/--bpe give                %016llx\n"
                    "      Both vocabularies are %d tokens, so this is otherwise\n"
                    "      undetectable: every learned embedding row would be\n"
                    "      paired with a different piece of text. Point at the\n"
                    "      original tokenizer, or start a fresh run.\n",
                    (unsigned long long)saved_tok_fingerprint,
                    (unsigned long long)g_tok_fingerprint, MODEL_VOCAB);
                return 1;
            }
            // Force one warmup ramp at resume: the cooldown ramp scales LR
            // down to ~30% and linearly climbs back over kPhaseWarmupSteps
            // steps. This is deliberate — the model may have drifted since
            // the checkpoint was saved (e.g. if the optimizer state is from
            // a slightly different data pipeline), and easing back in is
            // safer than a cold jump to the full cosine-scheduled LR.
            // NOTE: Legacy mode only. Light mode skips this because it
            // assumes the user knows what they're doing with frequent resumes.
            if (g_safety == SafetyMode::Legacy)
                phase_switch_step = start_step;
            else
                phase_switch_step = start_step - 1'000'000;  // sentinel, no trigger

            // ─── Cross-platform resume: detect LR/clip changes ────────────
            lr_changed = (std::abs(g_lr - saved_lr) / std::max(saved_lr, 1e-8f) > 0.01f);
            clip_changed = (std::abs(g_grad_clip - saved_grad_clip) > 0.01f);
            if (lr_changed || clip_changed) {
                phase_switch_step = start_step;  // enable warmup ramp
                printf("[RESUME] Platform change detected:\n");
                if (lr_changed)
                    printf("  LR: %.1e → %.1e (%.1f%% change)\n",
                           saved_lr, g_lr, 100.0f * (g_lr - saved_lr) / saved_lr);
                if (clip_changed)
                    printf("  Grad clip: %.1f → %.1f\n", saved_grad_clip, g_grad_clip);
                printf("  Warmup enabled for %d steps to adapt optimizer state.\n",
                       kPhaseWarmupSteps);
                if (lr_changed && g_lr > saved_lr * 1.5f)
                    printf("  [WARN] LR increased >50%% — monitor gnorm for spikes.\n");
            }
            printf("[RESUME] Restored at step=%d, tokens=%s\n",
                   start_step, fmt_tok(g_tokens_processed).c_str());
        } else {
            printf("[RESUME] No checkpoint found — starting fresh\n");
        }
    }
    // For fresh start: sentinel far in the past so the cooldown ramp never
    // spuriously triggers early in phase 1. For resume it's already set
    // inside the if (g_resume) block above.
    if (!g_resume) phase_switch_step = start_step - 1'000'000;

    // P4.03: Validate --clkt_manifest before dataset.init() (reject missing file or curriculum conflict)
    if (!g_clkt_manifest.empty()) {
        if (!fs::exists(g_clkt_manifest)) {
            fprintf(stderr, "[ERR][CLKT] --clkt_manifest not found: %s\n", g_clkt_manifest.c_str());
            return 1;
        }
        if (!g_doc_mask) {
            fprintf(stderr, "[ERR][CLKT] --no_doc_mask is forbidden in CLKT mode (breaks document isolation)\n");
            return 1;
        }
        std::ifstream mf(g_clkt_manifest);
        std::string mraw((std::istreambuf_iterator<char>(mf)), std::istreambuf_iterator<char>());
        size_t tp = mraw.find("\"total_tokens\"");
        if (tp != std::string::npos) {
            size_t col = mraw.find(':', tp);
            if (col != std::string::npos) {
                while (col + 1 < mraw.size() && (mraw[col + 1] == ' ' || mraw[col + 1] == '\t')) ++col;
                uint64_t m_tot = std::strtoull(mraw.c_str() + col + 1, nullptr, 10);
                if (m_tot > 0 && g_max_tokens_explicit && g_max_tokens != m_tot) {
                    fprintf(stderr, "[ERR][CLKT] --max_tokens (%llu) != manifest total_tokens (%llu)\n",
                            (unsigned long long)g_max_tokens, (unsigned long long)m_tot);
                    return 1;
                }
            }
        }
    }

    // Init eval milestone AFTER --resume restores counters (avoids spurious step-1 eval!)
    if (g_eval_every_tokens > 0) {
        g_next_eval_tokens = ((budget_progress() / g_eval_every_tokens) + 1) * g_eval_every_tokens;
        printf("[EVAL] Next eval milestone at %s tokens\n", fmt_tok(g_next_eval_tokens).c_str());
    }

    // Sync curriculum phases & initial seq_len/RoPE-theta BEFORE building RoPE tables and PretrainDataset!
    if (!g_curriculum_spec.empty()) {
        auto tmp_phases = compute_phases(g_max_tokens);
        uint64_t sum_tok = 0;
        for (const auto& p : tmp_phases) sum_tok += p.tokens;
        if (!g_max_tokens_explicit && sum_tok > 0) {
            g_max_tokens = sum_tok;
        } else if (g_max_tokens_explicit && sum_tok > 0 && g_max_tokens < sum_tok) {
            printf("[WARN][CURRICULUM] --max_tokens (%s) < sum of curriculum phases (%s); later phases will be truncated!\n",
                   fmt_tok(g_max_tokens).c_str(), fmt_tok(sum_tok).c_str());
        }
    }
    auto phases = compute_phases(g_max_tokens);
    {
        const auto& init_phase = get_phase_for_tokens(budget_progress(), phases);
        if (!g_curriculum_spec.empty()) {
            g_max_seq = init_phase.seq_len;
            g_current_phase = (int)get_phase_idx_for_tokens(budget_progress(), phases);
        }
        if (init_phase.rope_theta_global > 0.0f) {
            ROPE_THETA_GLOBAL = init_phase.rope_theta_global;
            ROPE_THETA = ROPE_THETA_GLOBAL;
            g_arch.rope_theta_global = ROPE_THETA_GLOBAL;
            g_arch.rope_theta = ROPE_THETA_GLOBAL;
        }
    }
    if (phases.size() > 1 || !g_curriculum_spec.empty()) {
        printf("[CURRICULUM] %zu phases (total=%s tokens):\n", phases.size(), fmt_tok(g_max_tokens).c_str());
        for (size_t pi = 0; pi < phases.size(); pi++) {
            printf("  Phase %zu (%-10s): seq=%-5d tokens=%-8s rope_theta_global=%.0f\n",
                   pi + 1, phases[pi].label.c_str(), phases[pi].seq_len,
                   fmt_tok(phases[pi].tokens).c_str(),
                   phases[pi].rope_theta_global > 0.0f ? phases[pi].rope_theta_global : ROPE_THETA_GLOBAL);
        }
    }

    // ─── Pre-compute Dual RoPE tables (global full-attn & local SWA) ───────
    RoPETables rope;
    RoPETables rope_local;
    rope.init(MAX_SEQ_LEN, D_HEAD, ROPE_THETA_GLOBAL);
    rope_local.init(MAX_SEQ_LEN, D_HEAD, ROPE_THETA_LOCAL);
    printf("[RoPE] Dual tables pre-computed (max_seq=%d, d_head=%d, local=%.0f, global=%.0f) | "
           "SWA=%d global_every=%d doc_mask=%s\n",
           MAX_SEQ_LEN, D_HEAD, ROPE_THETA_LOCAL, ROPE_THETA_GLOBAL,
           SWA_WINDOW, GLOBAL_ATTN_EVERY, g_doc_mask ? "on" : "off");

    // ─── Init dataset ──────────────────────────────────────────────────────
    PretrainDatasetConfig ds_cfg;
    ds_cfg.corpus_root = g_data_dir;
    ds_cfg.manifest_path = g_clkt_manifest;
    ds_cfg.seq_len = g_max_seq;
    ds_cfg.batch_size = g_batch_size;
    ds_cfg.bos_id = (uint32_t)tok_bos;
    ds_cfg.eos_id = (uint32_t)tok_eos;
    ds_cfg.pad_id = (uint32_t)tok_pad;
    // BUG-09: Separated deterministic data stream seed (different from weight_seed, per rank)
    const uint64_t data_base_seed = (g_seed == 42ULL)
        ? 42ULL
        : clkt_mix64(g_seed ^ 0xA5A5A5A55A5A5A5AULL);
    ds_cfg.seed = data_base_seed + (budget_progress() / 1000000ULL) * 100003ULL
                + (uint64_t)start_step * 997ULL;
#ifdef USE_DDP
    if (g_use_ddp) ds_cfg.seed ^= clkt_mix64((uint64_t)(cuda::ddp::rank() + 1) * 0x9E3779B97F4A7C15ULL);
#endif
    ds_cfg.weighted_sampling = true;

    printf("[DATA] dataset seed=%llu (base_seed=%llu, from tokens=%s)\n",
           (unsigned long long)ds_cfg.seed, (unsigned long long)g_seed, fmt_tok(budget_progress()).c_str());

    PretrainDataset dataset(ds_cfg);
    dataset.set_tokenize_fn([&tok](const std::string& text, std::vector<uint32_t>& out) {
        auto ids = tok.encode(text, true, true);
        out.assign(ids.begin(), ids.end());
    });
    if (!dataset.init()) {
        fprintf(stderr, "[ERR] Failed to init dataset from %s\n", g_data_dir.c_str());
        return 1;
    }
    // P4.08 / BUG-10: Restore per-rank CLKT sampler state matching start_step, world_size AND manifest SHA-256!
    if (g_resume && !g_clkt_manifest.empty()) {
        int my_rank = 0, my_world = 1;
#ifdef USE_DDP
        if (g_use_ddp) { my_rank = cuda::ddp::rank(); my_world = g_num_gpus; }
#endif
        std::string commit_marker = g_checkpoint_dir + "/sampler_commit.txt";
        std::string rank_state = g_checkpoint_dir + "/sampler_rank" + std::to_string(my_rank) + ".state";
        if (fs::exists(commit_marker) && fs::exists(rank_state)) {
            std::ifstream cmf(commit_marker);
            std::string cln, cm_hash;
            int cm_step = -1, cm_world = -1;
            while (std::getline(cmf, cln)) {
                if (cln.rfind("step=", 0) == 0) cm_step = std::stoi(cln.substr(5));
                else if (cln.rfind("world_size=", 0) == 0) cm_world = std::stoi(cln.substr(11));
                else if (cln.rfind("manifest_sha256=", 0) == 0) cm_hash = cln.substr(16);
            }
            if (cm_step != start_step || cm_world != my_world ||
                (!dataset.clkt_manifest_sha256().empty() && cm_hash != dataset.clkt_manifest_sha256())) {
                fprintf(stderr, "[ERR][CLKT] sampler_commit.txt mismatch (commit step=%d/world=%d vs model step=%d/world=%d or hash mismatch)\n",
                        cm_step, cm_world, start_step, my_world);
                return 1;
            }
            if (!dataset.load_sampler_state(rank_state, my_world, start_step)) {
                fprintf(stderr, "[ERR][CLKT] Failed restoring sampler state %s\n", rank_state.c_str());
                return 1;
            }
            // Re-sync distribution & flush any prefetched shards generated before load_sampler_state
            dataset.transition_phase((uint32_t)g_current_phase, (uint32_t)g_max_seq);
            printf("[RESUME][CLKT] Restored rank %d sampler state at step=%d (hash=%.12s)\n",
                   my_rank, start_step, dataset.clkt_manifest_sha256().c_str());
        }
    }
    // P5.02 / BUG-26: On resume, verify BOTH persisted pending gate obligations (even when crash
    // occurred right after save_checkpoint and before NTP/CLKT created clkt_gate_<tag>.txt!) AND
    // every existing clkt_gate_*.txt file matches ckpt_gen and status=passed before advancing!
    if (g_resume && !g_clkt_eval_probes.empty()) {
        // Also inspect atomic clkt_pending_gate.txt in case crash occurred after writing it
        std::string pfile = g_checkpoint_dir + "/clkt_pending_gate.txt";
        if (fs::exists(pfile)) {
            std::ifstream pf(pfile);
            std::string pl;
            while (std::getline(pf, pl)) {
                while (!pl.empty() && (pl.back() == '\r' || pl.back() == '\n')) pl.pop_back();
                if (pl.rfind("pending_gate_tag=", 0) == 0 && g_pending_gate_tag.empty()) g_pending_gate_tag = pl.substr(17);
                else if (pl.rfind("pending_gate_gen=", 0) == 0 && g_pending_gate_gen == 0) g_pending_gate_gen = std::stoull(pl.substr(17));
                else if (pl.rfind("pending_gate_seq=", 0) == 0 && g_pending_gate_seq == 0) g_pending_gate_seq = std::stoi(pl.substr(17));
                else if (pl.rfind("pending_gate_step=", 0) == 0 && g_pending_gate_step == 0) g_pending_gate_step = std::stoi(pl.substr(18));
                else if (pl.rfind("pending_gate_model=", 0) == 0 && g_pending_gate_model.empty()) g_pending_gate_model = pl.substr(19);
            }
        }
        if (!g_pending_gate_tag.empty()) {
            const std::string gpath = g_checkpoint_dir + "/clkt_gate_" + g_pending_gate_tag + ".txt";
            if (!gate_file_passed_for_gen(gpath, g_pending_gate_gen)) {
                int grc = 0;
#ifdef USE_DDP
                if (!g_use_ddp || cuda::ddp::is_main())
#endif
                {
                    std::string model_p = g_pending_gate_model.empty()
                        ? (g_checkpoint_dir + "/ckpt_pretrain_" + g_pending_gate_tag + ".safetensors")
                        : g_pending_gate_model;
                    if (!fs::exists(model_p)) model_p = g_checkpoint_dir + "/ckpt_pretrain.safetensors";
                    std::string cfg_p = g_checkpoint_dir + "/config_phase_" + g_pending_gate_tag + ".json";
                    if (!fs::exists(cfg_p)) g_arch.save(cfg_p);
                    int pseq = g_pending_gate_seq > 0 ? g_pending_gate_seq : g_max_seq;
                    int pstep = g_pending_gate_step > 0 ? g_pending_gate_step : start_step;
                    printf("[CLKT-GATE] Resume detected unfulfilled gate obligation '%s' (gen=%llu) — re-evaluating...\n",
                           g_pending_gate_tag.c_str(), (unsigned long long)g_pending_gate_gen);
                    fflush(stdout);
                    grc = run_clkt_eval(g_checkpoint_dir, model_p, cfg_p, pseq, pstep,
                                        budget_progress(), g_pending_gate_tag, g_pending_gate_gen);
                }
#ifdef USE_DDP
                if (g_use_ddp) grc = (int)cuda::ddp::allreduce_scalar_max((float)grc);
#endif
                if (grc != 0) {
                    fprintf(stderr, "[CLKT-GATE] Resume blocked: pending gate '%s' (gen=%llu) failed (rc=%d).\n",
                            g_pending_gate_tag.c_str(), (unsigned long long)g_pending_gate_gen, grc);
                    return 1;
                }
#ifdef USE_DDP
                if (!g_use_ddp || cuda::ddp::is_main())
#endif
                clear_pending_gate_file(g_checkpoint_dir);
            } else {
#ifdef USE_DDP
                if (!g_use_ddp || cuda::ddp::is_main())
#endif
                clear_pending_gate_file(g_checkpoint_dir);
            }
        }
        for (const auto& entry : fs::directory_iterator(g_checkpoint_dir)) {
            std::string fn = entry.path().filename().string();
            if (fn.rfind("clkt_gate_", 0) == 0 && fn.size() > 14 && fn.substr(fn.size() - 4) == ".txt") {
                std::string ptag_from_fn = fn.substr(10, fn.size() - 14);
                std::ifstream gf(entry.path());
                std::string line, status, model_p, ptag = ptag_from_fn;
                int pseq = g_max_seq, pstep = start_step;
                uint64_t ptok = budget_progress(), pgen = 0;
                while (std::getline(gf, line)) {
                    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
                    if (line.rfind("status=", 0) == 0) status = line.substr(7);
                    else if (line.rfind("model=", 0) == 0) model_p = line.substr(6);
                    else if (line.rfind("phase_tag=", 0) == 0 && !line.substr(10).empty()) ptag = line.substr(10);
                    else if (line.rfind("phase_seq=", 0) == 0) { try { pseq = std::stoi(line.substr(10)); } catch (...) {} }
                    else if (line.rfind("step=", 0) == 0) { try { pstep = std::stoi(line.substr(5)); } catch (...) {} }
                    else if (line.rfind("tokens=", 0) == 0) { try { ptok = std::stoull(line.substr(7)); } catch (...) {} }
                    else if (line.rfind("ckpt_gen=", 0) == 0) { try { pgen = std::stoull(line.substr(9)); } catch (...) {} }
                }
                if (status != "passed") {
                    int grc = 0;
#ifdef USE_DDP
                    if (!g_use_ddp || cuda::ddp::is_main())
#endif
                    {
                        if (model_p.empty() || !fs::exists(model_p)) {
                            std::string cand = g_checkpoint_dir + "/ckpt_pretrain_" + ptag + ".safetensors";
                            model_p = fs::exists(cand) ? cand : (g_checkpoint_dir + "/ckpt_pretrain.safetensors");
                        }
                        std::string cfg_p = g_checkpoint_dir + "/config_phase_" + ptag + ".json";
                        if (!fs::exists(cfg_p)) g_arch.save(cfg_p);
                        grc = run_clkt_eval(g_checkpoint_dir, model_p, cfg_p, pseq, pstep, ptok, ptag, pgen);
                    }
#ifdef USE_DDP
                    if (g_use_ddp) grc = (int)cuda::ddp::allreduce_scalar_max((float)grc);
#endif
                    if (grc != 0) {
                        fprintf(stderr, "[CLKT-GATE] Resume blocked: corrupted/failed gate '%s' still failing (rc=%d).\n",
                                ptag.c_str(), grc);
                        return 1;
                    }
                }
            }
        }
    }
    // next_batch() strides by the dataset's own seq_len while the batch buffer
    // below is sized B*g_max_seq. If they ever diverge the tail of every
    // sequence stays zero-filled and the model trains on runs of token 0.
    if ((int)dataset.current_seq_len() != g_max_seq) {
        fprintf(stderr, "[ERR] dataset seq_len=%u != --seq %d\n",
                dataset.current_seq_len(), g_max_seq);
        return 1;
    }
    dataset.print_info();
    printf("[DATA] Streaming loader ready: %s\n", g_data_dir.c_str());

    // ─── LR schedule (token-based, hardware-invariant) ─────────────────────
    const int cli_batch_size = g_batch_size;  // remember original for VRAM auto-scaling
    const int cli_seq        = g_max_seq;     // remember original seq_len for proportional batch scaling
    // Progress is measured in tokens, so world size / batch size / the
    // curriculum's VRAM auto-scaler cannot reshape the curve. A run is 38%
    // done at 763M/2B tokens on 1 GPU or 8, which means a checkpoint moved
    // between machines resumes onto exactly the same LR.
    //
    // Warmup is 1% of the budget (20M tokens at 2B), capped so tiny debug
    // runs still get a warmup that is short relative to the run.
    const bool use_wsd = (g_lr_schedule == "wsd");
    const uint64_t warmup_tokens = (g_wsd_warmup_tokens > 0)
        ? g_wsd_warmup_tokens
        : (use_wsd
            ? std::min<uint64_t>(g_max_tokens / 50, 1'500'000'000ULL)
            : std::min<uint64_t>(g_max_tokens / 100, 20'000'000ULL));
    const uint64_t wsd_decay_tokens = (g_wsd_decay_tokens > 0)
        ? g_wsd_decay_tokens
        : (g_max_tokens / 10);
    float min_lr = (g_min_lr_override >= 0.0f)
        ? g_min_lr_override
        : (use_wsd ? 0.0f : g_lr * 0.1f);
    constexpr uint64_t previous_budget = 10'000'000'000ULL;
    if (!use_wsd && g_max_tokens == 11'500'000'000ULL && !g_extension_anchor &&
        std::getenv("TW_EXTEND_10B") && std::string(std::getenv("TW_EXTEND_10B")) == "1" &&
        g_tokens_processed > warmup_tokens && g_tokens_processed < previous_budget)
        g_extension_anchor = g_tokens_processed;
    if (g_extension_anchor) printf("[LR] 10B extension anchor: %llu tokens\n", (unsigned long long)g_extension_anchor);
    const int lr_world = (g_use_ddp && g_num_gpus > 1) ? g_num_gpus : 1;
    const uint64_t init_micro_toks = (uint64_t)g_batch_size * (uint64_t)g_max_seq * (uint64_t)lr_world;
    const int init_accum = (g_global_batch_tokens > 0)
        ? (int)std::max<uint64_t>(1, (g_global_batch_tokens + init_micro_toks / 2) / init_micro_toks)
        : g_grad_accum;
    int est_total_steps = (int)std::max<uint64_t>(1,
        g_max_tokens / (init_micro_toks * (uint64_t)init_accum));
    if (use_wsd) {
        printf("[LR] schedule: WSD (%s) | warmup=%s stable=%s decay=%s / %s tokens | "
               "peak=%.2e min=%.2e (opt=%s world=%d grad_accum=%d)\n",
               g_wsd_decay_shape.c_str(),
               fmt_tok(warmup_tokens).c_str(),
               fmt_tok(g_max_tokens > (warmup_tokens + wsd_decay_tokens)
                       ? (g_max_tokens - warmup_tokens - wsd_decay_tokens) : 0ULL).c_str(),
               fmt_tok(wsd_decay_tokens).c_str(),
               fmt_tok(g_max_tokens).c_str(),
               g_lr, min_lr, g_optimizer.c_str(), lr_world, init_accum);
    } else {
        printf("[LR] schedule: cosine (token-based) | warmup=%s / %s tokens "
               "peak=%.2e min=%.2e (opt=%s est_steps=%d world=%d grad_accum=%d)\n",
               fmt_tok(warmup_tokens).c_str(), fmt_tok(g_max_tokens).c_str(),
               g_lr, min_lr, g_optimizer.c_str(), est_total_steps, lr_world, init_accum);
    }
    printf("[PRECISION] dtype=%s | fp8=%s%s | loss_scale=%.0f (%s)\n",
           ACT_DTYPE_NAME,
           g_use_fp8 ? "on" : "off",
           g_use_fp8 ? (g_fp8_fast_accum ? " (fast_accum)" : " (fp32_accum)") : "",
           g_loss_scale,
           ACT_IS_BF16 ? "native BF16, no loss scaling" : "FP16 dynamic loss scaling");
    printf("[MEM] grad_ckpt=%s | ce_chunk_size=%d | z_loss=%.1e | global_batch_tokens=%llu\n",
           grad_ckpt_mode_name(g_grad_ckpt), g_ce_chunk_size, g_z_loss_coeff,
           (unsigned long long)(g_global_batch_tokens > 0
                                ? g_global_batch_tokens
                                : init_micro_toks * (uint64_t)init_accum));

    // ─── Training loop ──────────────────────────────────────────────────────
    auto t_start = Clock::now();
    auto last_periodic_upload = t_start;
    int upload_interval_sec = 0;
    if (const char* value = std::getenv("TW_UPLOAD_INTERVAL_SEC"))
        upload_interval_sec = std::max(0, std::atoi(value));
    const char* train_stop_file = std::getenv("TW_TRAIN_STOP_FILE");
    const auto guard_stopping = [train_stop_file]() {
        return train_stop_file && *train_stop_file && fs::exists(train_stop_file);
    };
    auto t_last_log = t_start;
    uint64_t tokens_at_last_log = g_tokens_processed;
    int step = start_step;
    int step_at_last_log = step;
    float running_loss = 0.0f;
    int running_count = 0;

    // ─── Persistent gradient buffers (allocated once, reused every step) ────
    ts::ModelDims dims;
    dims.B = g_batch_size; dims.S = g_max_seq; dims.D = D_MODEL; dims.L = N_LAYERS;
    dims.HQ = N_Q_HEADS; dims.HKV = N_KV_HEADS; dims.DH = D_HEAD;
    dims.FFN = FFN_DIM; dims.V = MODEL_VOCAB; dims.rope_theta = ROPE_THETA_GLOBAL;
    dims.qk_norm = QK_NORM;
    dims.swa_window = SWA_WINDOW;
    dims.global_attn_every = GLOBAL_ATTN_EVERY;
    dims.rope_cos_local = rope_local.cos_dev;
    dims.rope_sin_local = rope_local.sin_dev;
    dims.rope_max_pos   = MAX_SEQ_LEN;
    dims.use_fp8        = g_use_fp8;
    dims.fp8_fast_accum = g_fp8_fast_accum;

    ts::Grads grads;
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
    std::vector<cuda::CudaTensor*> opt_grad_ptrs;
    std::vector<float>             opt_wd_mults;
    ts::build_param_grad_table(N_LAYERS, grads, opt_grad_ptrs, opt_wd_mults);
    cuda::MultiTensorAdamW     mt_opt;
    cuda::MultiTensorMuonAdamW muon_opt;
    if (use_muon) {
        muon_opt.init(params, master_params, adamw_m, adamw_v, opt_grad_ptrs, opt_wd_mults, N_LAYERS);
    } else {
        mt_opt.init(params, master_params, adamw_m, adamw_v, opt_grad_ptrs, opt_wd_mults);
    }
    cuda::sync_compute();

    // ─── Init CUDA memory pool (arena allocator) ────────────────────────────
    // All persistent allocations (params, optimizer, grads) are done above.
    // The arena handles all transient allocations in forward/backward (O(1) each).
    // At batch 8 × 512 the RTX 4090 benefits from a larger arena: tensors
    // that do not fit fall back to cudaMalloc. Leave headroom for cuBLAS
    // and keep the conservative default on other GPUs.
    cudaDeviceProp arena_device{};
    const bool is_rtx_4090 =
        cudaGetDeviceProperties(&arena_device, cuda::ctx.device_id) == cudaSuccess &&
        std::string(arena_device.name) == "NVIDIA GeForce RTX 4090";
    float custom_arena_frac = -1.0f;
    if (const char* env_f = std::getenv("TW_ARENA_FRAC"); env_f && *env_f) {
        float v = std::strtof(env_f, nullptr);
        if (v >= 0.20f && v <= 0.96f) custom_arena_frac = v;
    }
    if (custom_arena_frac > 0.0f) {
        if (!cuda::arena.init_auto(custom_arena_frac))
            cuda::arena.init_auto(0.75f);
    } else if (is_rtx_4090) {
        if (!cuda::arena.init_auto(0.95f) && !cuda::arena.init_auto(0.90f))
            cuda::arena.init_auto(0.75f);
    } else if (cuda::ctx.total_memory >= (22ULL << 30)) {
        if (!cuda::arena.init_auto(0.92f) && !cuda::arena.init_auto(0.85f))
            cuda::arena.init_auto(0.75f);
    } else {
        cuda::arena.init_auto(0.75f);
    }

    int clean_steps = 0;

    auto decide_grad_ckpt = [&](int B_cur, int S_cur) -> bool {
        if (g_grad_ckpt == GradCkptMode::Off) return false;
        if (g_grad_ckpt == GradCkptMode::On)  return true;
        if (S_cur >= 8192) return true;
        // Estimate full-cache activation footprint per token per layer (FP16/FP32)
        const size_t kv = (size_t)N_KV_HEADS * (size_t)D_HEAD;
        const size_t per_tok_layer = (size_t)12 * (size_t)D_MODEL + 6 * kv + 8 * (size_t)FFN_DIM
                                   + 8 * (size_t)N_Q_HEADS + 4 * (size_t)N_KV_HEADS + 8;
        const size_t est_act_bytes = (size_t)B_cur * (size_t)S_cur * (size_t)N_LAYERS * per_tok_layer;
        return (cuda::arena.capacity_ > 0 && est_act_bytes > (cuda::arena.capacity_ * 55ULL) / 100ULL);
    };

    // Live GPU VRAM feasibility probe before escalating to a longer context size
    // (e.g., 32K -> 64K or 64K -> 128K). Combines exact analytical activation +
    // backward scratch + workspace budgeting with a real cudaMalloc overflow probe
    // so OOM triggers a clean graceful stop AFTER the previous phase checkpoint is uploaded.
    auto probe_vram_for_context = [&](int next_B, int next_S, bool next_grad_ckpt) -> bool {
        cuda::arena.reset();
        cuda::sync_compute();

        size_t free_bytes = 0, total_bytes = 0;
        cudaError_t mem_err = cudaMemGetInfo(&free_bytes, &total_bytes);
        if (mem_err != cudaSuccess) {
            cudaGetLastError();
            fprintf(stderr, "[VRAM-PROBE] WARN: cudaMemGetInfo failed (%s) — treating as OOM\n",
                    cudaGetErrorString(mem_err));
            return false;
        }

        const size_t kv_dim = (size_t)N_KV_HEADS * (size_t)D_HEAD;
        const size_t bs = (size_t)next_B * (size_t)next_S;
        const size_t ce_chunk = (g_ce_chunk_size > 0)
            ? std::min<size_t>(bs, (size_t)g_ce_chunk_size)
            : bs;
        // Chunked LM-head logits + d_logits + dx_final + token/target/mask/doc/pos buffers
        const size_t ce_bytes = 2ULL * ce_chunk * (size_t)MODEL_VOCAB * sizeof(act_t)
                              + bs * (size_t)D_MODEL * sizeof(act_t)
                              + bs * 5ULL * sizeof(int);
        // One layer forward activations + LSE (FP32) + FlashAttn bwd d_D (FP32) + FP32 rsqrt stats
        const size_t one_layer_bytes = bs * (
            (12ULL * (size_t)D_MODEL + 6ULL * kv_dim + 8ULL * (size_t)FFN_DIM) * sizeof(act_t)
            + (2ULL * (size_t)N_Q_HEADS + (size_t)N_KV_HEADS + 4ULL) * sizeof(float)
        );
        // Reusable per-layer backward scratch (d_ff, d_gate, d_up, dn_buf, dQ/dK/dV, dQ_pre/dK_pre, dx)
        const size_t bwd_scratch_bytes = bs * (
            3ULL * (size_t)FFN_DIM + 2ULL * (size_t)D_MODEL
            + 2ULL * (size_t)D_MODEL + 3ULL * kv_dim
        ) * sizeof(act_t);
        const size_t ckpt_saved_bytes = next_grad_ckpt
            ? ((size_t)N_LAYERS * bs * (size_t)D_MODEL * sizeof(act_t))
            : ((size_t)N_LAYERS * one_layer_bytes);
        const size_t workspace_margin = 512ULL << 20; // 512 MiB cuBLAS/FlashAttn/arena-alignment margin
        const size_t est_needed = ckpt_saved_bytes + bwd_scratch_bytes
                                + std::max(one_layer_bytes, ce_bytes) + workspace_margin;
        const size_t arena_cap  = cuda::arena.capacity_;
        const size_t avail_bytes = arena_cap + free_bytes;

        const double gib = 1024.0 * 1024.0 * 1024.0;
        printf("[VRAM-PROBE] Checking seq=%d batch=%d grad_ckpt=%s | est_needed=%.2f GiB | "
               "avail=%.2f GiB (arena=%.2f + free=%.2f / total=%.2f GiB)\n",
               next_S, next_B, next_grad_ckpt ? "on" : "off",
               (double)est_needed / gib, (double)avail_bytes / gib,
               (double)arena_cap / gib, (double)free_bytes / gib, (double)total_bytes / gib);
        fflush(stdout);

        if (est_needed > avail_bytes) {
            printf("[VRAM-PROBE] FAIL (analytical): est_needed (%.2f GiB) exceeds available VRAM (%.2f GiB)\n",
                   (double)est_needed / gib, (double)avail_bytes / gib);
            fflush(stdout);
            return false;
        }

        if (est_needed <= arena_cap) {
            printf("[VRAM-PROBE] PASS: fits entirely inside pre-allocated CUDA arena (%.2f / %.2f GiB)\n",
                   (double)est_needed / gib, (double)arena_cap / gib);
            fflush(stdout);
            return true;
        }

        // Needs memory beyond pre-allocated arena — perform a real live cudaMalloc probe
        // for the overflow + safety margin to verify the GPU will not OOM mid-step.
        const size_t probe_bytes = est_needed - arena_cap;
        void* probe_ptr = nullptr;
        cudaError_t alloc_err = cudaMalloc(&probe_ptr, probe_bytes);
        if (alloc_err != cudaSuccess || !probe_ptr) {
            cudaGetLastError(); // clear sticky OOM error cleanly
            printf("[VRAM-PROBE] FAIL (live cudaMalloc %.2f GiB overflow): %s\n",
                   (double)probe_bytes / gib, cudaGetErrorString(alloc_err));
            fflush(stdout);
            return false;
        }
        cudaFree(probe_ptr);
        cuda::sync_compute();
        printf("[VRAM-PROBE] PASS (live cudaMalloc %.2f GiB overflow succeeded)\n",
               (double)probe_bytes / gib);
        fflush(stdout);
        return true;
    };

    bool uploaded_at_phase_stop = false;

    while (true) {
        // BUG-27: Synchronize loop stop/budget/signal decision unanimously across ALL DDP ranks
        // BEFORE branching into phase gates, collectives, or exiting the loop!
        {
            const bool local_done = (budget_progress() >= g_max_tokens) || g_stop_requested || guard_stopping();
            bool any_done = local_done;
#ifdef USE_DDP
            if (g_use_ddp) {
                any_done = (cuda::ddp::allreduce_scalar_max(local_done ? 1.0f : 0.0f) > 0.5f);
            }
#endif
            if (any_done) {
                if (g_stop_requested || guard_stopping()) g_stop_requested = true;
                break;
            }
        }

        // Update seq_len & global RoPE theta based on multi-stage curriculum phase
        const size_t new_phase_idx = get_phase_idx_for_tokens(budget_progress(), phases);
        const auto&  cur_phase_cfg = phases[new_phase_idx];
        const int    cur_seq       = cur_phase_cfg.seq_len;
        const bool   theta_changed = (cur_phase_cfg.rope_theta_global > 0.0f &&
                                      std::fabs(cur_phase_cfg.rope_theta_global - ROPE_THETA_GLOBAL) > 1.0f);
        if (cur_seq != g_max_seq || (int)new_phase_idx != g_current_phase || theta_changed) {
            const int  prev_seq    = g_max_seq;
            const int  prev_phase  = g_current_phase;
            const bool seq_changed = (cur_seq != prev_seq);
            const bool phase_changed = ((int)new_phase_idx != prev_phase);
            // BUG-26: Gate BOTH escalating seq_len transitions AND consecutive phases with identical seq_len!
            const bool phase_boundary = (step > start_step && (phase_changed || (seq_changed && cur_seq > prev_seq)));

            if (phase_boundary) {
                cuda::sync_compute();
                const std::string ptag = "p" + std::to_string(prev_phase) + "_seq" + std::to_string(prev_seq);
                const std::string tag  = "_" + ptag;
                printf("\n[PHASE-GATE] Completed phase %d (%s) at %s tokens (step=%d). "
                       "Preparing transition -> phase %zu seq=%d (%s)...\n",
                       prev_phase, ptag.c_str(), fmt_tok(g_tokens_processed).c_str(), step,
                       new_phase_idx, cur_seq, cur_phase_cfg.label.c_str());
                fflush(stdout);

                g_ckpt_generation++;
                const std::string phase_model = g_checkpoint_dir + "/ckpt_pretrain" + tag + ".safetensors";
                const std::string phase_cfg   = g_checkpoint_dir + "/config_phase_" + ptag + ".json";
                bool local_phase_ok = true;
#ifdef USE_DDP
                if (!g_use_ddp || cuda::ddp::is_main()) {
#endif
                    // BUG-26: Record pending evaluation obligation BEFORE saving checkpoint so ANY crash
                    // after checkpoint commit (before NTP, during NTP, or during CLKT) blocks promotion on resume!
                    if (!g_clkt_eval_probes.empty()) {
                        g_pending_gate_tag   = ptag;
                        g_pending_gate_gen   = g_ckpt_generation;
                        g_pending_gate_seq   = prev_seq;
                        g_pending_gate_step  = step;
                        g_pending_gate_model = phase_model;
                        local_phase_ok = write_pending_gate_file(
                            g_checkpoint_dir, ptag, g_ckpt_generation, prev_seq, step, budget_progress(), phase_model);
                    }
                    if (local_phase_ok) {
                        local_phase_ok = save_checkpoint(g_checkpoint_dir, params, master_params, adamw_m, adamw_v,
                                                         g_tokens_processed, step,
                                                         ema_loss, ema_local_min, lr_decay_factor, tag);
                    }
                    if (local_phase_ok) {
                        local_phase_ok = save_checkpoint(g_checkpoint_dir, params, master_params, adamw_m, adamw_v,
                                                         g_tokens_processed, step,
                                                         ema_loss, ema_local_min, lr_decay_factor);
                    }
                    int clkt_gate_rc = local_phase_ok ? 0 : 1;
                    if (local_phase_ok) {
                        // Run 6-language x multi-domain NTP phase benchmark & upload result!
                        g_arch.save(phase_cfg);
                        std::string ntp_env = infer_bin_is_python(g_eval_infer_bin) ? "CUDA_VISIBLE_DEVICES='' " : "";
                        std::string ntp_cmd = ntp_env + "python3 scripts/eval_ntp_phase.py"
                            " --model " + shell_quote(phase_model)
                            + " --config " + shell_quote(phase_cfg)
                            + " --vocab " + shell_quote(g_vocab_dir)
                            + " --infer_bin " + shell_quote(g_eval_infer_bin)
                            + " --seq " + std::to_string(prev_seq)
                            + " --step " + std::to_string(step)
                            + " --tokens " + std::to_string(g_tokens_processed)
                            + " --ckpt_dir " + shell_quote(g_checkpoint_dir)
                            + (g_upload_on_phase_end ? " --upload" : "");
                        printf("[PHASE-GATE] Running 6-lang x multi-domain NTP benchmark for %s...\n", ptag.c_str());
                        fflush(stdout);
                        int nrc = system(ntp_cmd.c_str());
                        printf("[PHASE-GATE] NTP benchmark finished (rc=%d).\n", nrc);
                        fflush(stdout);

                        // P5.01 / BUG-26: Run CLKT closed-book dev gate alongside NTP with matching ckpt_gen
                        if (!g_clkt_eval_probes.empty()) {
                            clkt_gate_rc = run_clkt_eval(g_checkpoint_dir, phase_model, phase_cfg,
                                                         prev_seq, step, budget_progress(),
                                                         ptag, g_ckpt_generation);
                            if (clkt_gate_rc == 0) clear_pending_gate_file(g_checkpoint_dir);
                        }

                        if (g_upload_on_phase_end && !guard_stopping()) {
                            std::string script = g_upload_script.empty()
                                ? "python3 scripts/upload_gdrive.py"
                                : g_upload_script;
                            std::string cmd = script
                                + " --ckpt_dir " + shell_quote(g_checkpoint_dir)
                                + " --step " + std::to_string(step)
                                + " --tokens " + std::to_string(g_tokens_processed)
                                + " --stage pretrain_" + ptag
                                + " --zip";
                            printf("[PHASE-GATE] Uploading completed %s checkpoint (waiting until done)...\n", ptag.c_str());
                            fflush(stdout);
                            int rc = system(cmd.c_str());
                            printf("[PHASE-GATE] Upload finished (rc=%d).\n", rc);
                            fflush(stdout);
                        }
                    }
                    if (!local_phase_ok || clkt_gate_rc != 0) g_stop_requested = true;
#ifdef USE_DDP
                }
                if (g_use_ddp) {
                    // BUG-27: Propagate save/gate failure unanimously across all DDP ranks before promoting phase!
                    float stop_any = cuda::ddp::allreduce_scalar_max(g_stop_requested ? 1.0f : 0.0f);
                    if (stop_any > 0.5f) g_stop_requested = true;
                }
#endif
                if (g_stop_requested) {
                    uploaded_at_phase_stop = g_upload_on_phase_end;
                    break;
                }

                if (g_vram_probe_on_switch && seq_changed && cur_seq > prev_seq) {
                    int next_batch = g_batch_size;
                    if (const char* env_bs = std::getenv("TW_SEQ_SWITCH_BATCH"); env_bs && *env_bs) {
                        next_batch = std::max(1, std::atoi(env_bs));
                    } else {
                        next_batch = std::max(1, (cli_batch_size * cli_seq) / cur_seq);
                    }
                    const bool next_gc = decide_grad_ckpt(next_batch, cur_seq);
                    bool local_ok = probe_vram_for_context(next_batch, cur_seq, next_gc);
                    bool all_ok = local_ok;
#ifdef USE_DDP
                    if (g_use_ddp) {
                        float oom_any = cuda::ddp::allreduce_scalar_max(local_ok ? 0.0f : 1.0f);
                        all_ok = (oom_any < 0.5f);
                    }
#endif
                    if (!all_ok) {
                        printf("\n[PHASE-GATE] STOP: GPU cannot fit next context seq=%d (batch=%d). "
                               "Completed %s checkpoint is already saved%s. Ending training cleanly.\n",
                               cur_seq, next_batch, ptag.c_str(),
                               g_upload_on_phase_end ? " and uploaded" : "");
                        fflush(stdout);
                        uploaded_at_phase_stop = g_upload_on_phase_end;
                        g_stop_requested = true;
                        break;
                    }
                    printf("[PHASE-GATE] VRAM OK — advancing to context seq=%d (batch=%d).\n\n",
                           cur_seq, next_batch);
                    fflush(stdout);
                }
            }

            g_max_seq = cur_seq;
            g_current_phase = (int)new_phase_idx;

            if (theta_changed) {
                ROPE_THETA_GLOBAL = cur_phase_cfg.rope_theta_global;
                ROPE_THETA = ROPE_THETA_GLOBAL;
                g_arch.rope_theta_global = ROPE_THETA_GLOBAL;
                g_arch.rope_theta = ROPE_THETA_GLOBAL;
                dims.rope_theta = ROPE_THETA_GLOBAL;
                cuda::sync_compute();
                rope.init(MAX_SEQ_LEN, D_HEAD, ROPE_THETA_GLOBAL);
                printf("[RoPE] Re-computed global RoPE table -> theta=%.0f (local unchanged at %.0f)\n",
                       ROPE_THETA_GLOBAL, ROPE_THETA_LOCAL);
            }

            if (seq_changed) {
                if (const char* env_bs = std::getenv("TW_SEQ_SWITCH_BATCH"); env_bs && *env_bs) {
                    g_batch_size = std::max(1, std::atoi(env_bs));
                } else {
                    g_batch_size = std::max(1, (cli_batch_size * cli_seq) / g_max_seq);
                }
                dims.B = g_batch_size;
                dims.S = g_max_seq;
                dataset.transition_phase((uint32_t)new_phase_idx, (uint32_t)g_max_seq);
            } else if (phase_changed) {
                // P4.05 / BUG-22 / BUG-26: Synchronize phase/quota change even when seq_len stays identical!
                dataset.transition_phase((uint32_t)new_phase_idx, (uint32_t)g_max_seq);
            }

            if (step > start_step && (seq_changed || theta_changed))
                phase_switch_step = step;

            printf("[PHASE] Phase %d (%s): seq_len=%d batch=%d grad_ckpt=%s rope_theta_global=%.0f at %s tokens\n",
                   g_current_phase + 1, cur_phase_cfg.label.c_str(),
                   g_max_seq, g_batch_size,
                   decide_grad_ckpt(g_batch_size, g_max_seq) ? "on" : "off",
                   ROPE_THETA_GLOBAL, fmt_tok(g_tokens_processed).c_str());
        }

        const int B = g_batch_size, S = g_max_seq, BS = B * S;
        int effective_world = 1;
#ifdef USE_DDP
        if (g_use_ddp) effective_world = g_num_gpus;
#endif
        int accum_steps = g_grad_accum;
        if (g_global_batch_tokens > 0) {
            uint64_t micro_toks = (uint64_t)B * (uint64_t)S * (uint64_t)effective_world;
            accum_steps = (int)std::max<uint64_t>(1, (g_global_batch_tokens + micro_toks / 2) / micro_toks);
        }
        const bool use_grad_ckpt = decide_grad_ckpt(B, S);

        // ─── LR schedule (evaluated once per global optimizer step) ────────
        float lr = 0.0f;
        const uint64_t prog_toks = budget_progress();
        if (use_wsd) {
            lr = wsd_lr_tokens(prog_toks, warmup_tokens, wsd_decay_tokens,
                               g_lr, min_lr, g_max_tokens, g_wsd_decay_shape);
        } else {
            uint64_t schedule_token = prog_toks, schedule_budget = g_max_tokens;
            if (g_extension_anchor && g_extension_anchor < previous_budget && g_max_tokens > previous_budget && prog_toks >= g_extension_anchor) {
                schedule_budget = previous_budget;
                schedule_token = g_extension_anchor + (uint64_t)((double)(prog_toks-g_extension_anchor) *
                                 (previous_budget-g_extension_anchor) / (g_max_tokens-g_extension_anchor));
            }
            lr = cosine_lr_tokens(schedule_token, warmup_tokens, g_lr, min_lr, schedule_budget);
        }
        {
            int steps_since_switch = step - phase_switch_step;
            if (steps_since_switch >= 0 && steps_since_switch < kPhaseWarmupSteps) {
                float ramp = kPhaseCooldownFloor +
                             (1.0f - kPhaseCooldownFloor) *
                             ((float)steps_since_switch / (float)kPhaseWarmupSteps);
                lr *= ramp;
            }
        }
        lr *= lr_decay_factor;
        if (g_safety == SafetyMode::Adaptive)
            lr *= lr_adaptive_factor;

        // ─── MICRO-BATCH GRADIENT ACCUMULATION LOOP ────────────────────────
        // Every active token across all micro-batches receives identical weight `micro_ce_scale`.
        // Dividing by sqrt(accum_steps) protects BOTH the FP16 subnormal floor on d_logits
        // and the FP16 ceiling (65504) on summed weight gradients. Unscaling by
        // `effective_loss_scale = micro_ce_scale * global_tok_count` yields the EXACT
        // token-weighted mean gradient over the full global batch!
#ifdef USE_BF16
        const float micro_ce_scale = 1.0f / (float)BS;
#else
        const float micro_ce_scale = g_loss_scale / ((float)BS * std::sqrt((float)accum_steps));
#endif
        double global_loss_sum = 0.0;
        uint64_t global_tok_count = 0;
        uint64_t step_clkt_read = 0;
        uint64_t step_clkt_exposed = 0;
        uint64_t step_clkt_loss = 0;
        uint64_t step_clkt_pairs = 0;
        ClktBatchMeta step_clkt_meta;
        int actual_micros = 0;
        bool dataset_eof = false;

        for (int micro = 0; micro < accum_steps; micro++) {
            // Reclaim all transient memory from previous micro-batch (persistent params/grads/opt live outside arena)
            cuda::arena.reset();

            // Fetch micro-batch from streaming dataset
            std::vector<uint32_t> batch_raw(BS);
            ClktBatchMeta clkt_meta;
            const bool want_clkt_meta = (!g_clkt_manifest.empty() || g_clkt_debug_mask);
            if (!dataset.next_batch(batch_raw.data(), B, want_clkt_meta ? &clkt_meta : nullptr)) {
                dataset_eof = true;
                break;
            }
            step_clkt_read  += (uint64_t)BS;
            step_clkt_pairs += clkt_meta.pairs_complete;
            if (want_clkt_meta) {
                for (const auto& spv : clkt_meta.sample_spans) step_clkt_meta.sample_spans.push_back(spv);
                for (const auto& bg  : clkt_meta.sample_budget_groups) step_clkt_meta.sample_budget_groups.push_back(bg);
                for (uint32_t np     : clkt_meta.sample_non_pad_tokens) step_clkt_meta.sample_non_pad_tokens.push_back(np);
                step_clkt_meta.pairs_complete += clkt_meta.pairs_complete;
                step_clkt_meta.facts_emitted  += clkt_meta.facts_emitted;
            }

            // Build targets (shift left by 1), intra-document IDs/positions, and mask
            std::vector<int> tokens_cpu(BS), targets_cpu(BS);
            std::vector<int> doc_ids_cpu, pos_ids_cpu;
            if (g_doc_mask) {
                doc_ids_cpu.resize(BS);
                pos_ids_cpu.resize(BS);
            }
            std::vector<float> mask_cpu(BS, 0.0f);
            for (int i = 0; i < BS; i++) {
                tokens_cpu[i] = (int)batch_raw[i];
                if (batch_raw[i] != (uint32_t)tok_pad) step_clkt_exposed++;
            }
            int micro_tok_count = 0;
            for (int b = 0; b < B; b++) {
                if (g_doc_mask) {
                    int cur_doc = 0, cur_pos = 0;
                    for (int s = 0; s < S; s++) {
                        const int tok_cur = tokens_cpu[b * S + s];
                        if (s > 0) {
                            const int tok_prev = tokens_cpu[b * S + s - 1];
                            const bool new_doc = (tok_bos != tok_eos)
                                ? (tok_cur == tok_bos || (tok_prev == tok_eos && tok_cur != tok_eos))
                                : (tok_prev == tok_eos);
                            if (new_doc) {
                                cur_doc++;
                                cur_pos = 0;
                            } else {
                                cur_pos++;
                            }
                        }
                        doc_ids_cpu[b * S + s] = cur_doc;
                        pos_ids_cpu[b * S + s] = cur_pos;
                    }
                }
                for (int s = 0; s < S - 1; s++) {
                    targets_cpu[b * S + s] = (int)batch_raw[b * S + s + 1];
                    const bool same_doc = !g_doc_mask || (doc_ids_cpu[b * S + s] == doc_ids_cpu[b * S + s + 1]);
                    if (same_doc &&
                        batch_raw[b * S + s] != (uint32_t)tok_pad &&
                        batch_raw[b * S + s + 1] != (uint32_t)tok_pad) {
                        mask_cpu[b * S + s] = 1.0f;
                        micro_tok_count++;
                    }
                }
                targets_cpu[b * S + S - 1] = tok_eos;
                // P3.06: Verify PairSpan doc_id continuity, monotonic pos_id, and active shifted target mask
                if (g_clkt_debug_mask && g_doc_mask && b < (int)clkt_meta.sample_spans.size()) {
                    for (const auto& sp : clkt_meta.sample_spans[b]) {
                        if (sp.begin >= sp.end || sp.end > (uint32_t)S) {
                            fprintf(stderr, "[FATAL][CLKT-MASK] Span OOB [%u,%u) for S=%d\n", sp.begin, sp.end, S);
                            std::abort();
                        }
                        if (doc_ids_cpu[b * S + sp.begin] != doc_ids_cpu[b * S + sp.end - 1]) {
                            fprintf(stderr, "[FATAL][CLKT-MASK] Pair %s split across doc_id (%d != %d)\n",
                                    sp.record_id.c_str(), doc_ids_cpu[b * S + sp.begin], doc_ids_cpu[b * S + sp.end - 1]);
                            std::abort();
                        }
                        for (uint32_t p = sp.begin + 1; p < sp.end; ++p) {
                            if (pos_ids_cpu[b * S + p] != pos_ids_cpu[b * S + p - 1] + 1) {
                                fprintf(stderr, "[FATAL][CLKT-MASK] Position reset inside pair %s at %u\n",
                                        sp.record_id.c_str(), p);
                                std::abort();
                            }
                        }
                        if (sp.target_begin > sp.begin && sp.target_begin < sp.end &&
                            mask_cpu[b * S + sp.target_begin - 1] < 0.5f) {
                            fprintf(stderr, "[FATAL][CLKT-MASK] Shifted target mask inactive for pair %s at %u\n",
                                    sp.record_id.c_str(), sp.target_begin - 1);
                            std::abort();
                        }
                    }
                }
            }
            global_tok_count += (uint64_t)micro_tok_count;
            step_clkt_loss   += (uint64_t)micro_tok_count;

            // Upload to GPU
            cuda::CudaTensor d_tokens  = cuda::CudaTensor::from_host(tokens_cpu.data(), {B, S});
            cuda::CudaTensor d_targets = cuda::CudaTensor::from_host(targets_cpu.data(), {B, S});
            cuda::CudaTensor d_mask    = cuda::CudaTensor::from_host(mask_cpu.data(), {B, S});
            cuda::CudaTensor d_doc_ids, d_pos_ids;
            if (g_doc_mask) {
                d_doc_ids = cuda::CudaTensor::from_host(doc_ids_cpu.data(), {B, S});
                d_pos_ids = cuda::CudaTensor::from_host(pos_ids_cpu.data(), {B, S});
                dims.doc_ids = (const int*)d_doc_ids.data;
                dims.pos_ids = (const int*)d_pos_ids.data;
            } else {
                dims.doc_ids = nullptr;
                dims.pos_ids = nullptr;
            }

            // ─── FORWARD PASS (GQA + QK-Norm + optional per-layer activation checkpointing) ─
            dims.B = B; dims.S = S;
            ts::FwdCache cache;
            cuda::CudaTensor x_final = ts::forward(params, d_tokens, dims,
                                                   rope.cos_dev, rope.sin_dev, cache,
                                                   use_grad_ckpt);

            // ─── OOM CHECK: detect CUDA out-of-memory before it corrupts state ─
            {
                cudaError_t err = cudaGetLastError();
                if (err != cudaSuccess) {
                    printf("\n[OOM] CUDA error at step=%d micro=%d/%d seq=%d batch=%d ckpt=%d: %s\n",
                           step, micro, accum_steps, S, B, use_grad_ckpt ? 1 : 0,
                           cudaGetErrorString(err));
                    printf("[OOM] Skipping checkpoint save to protect existing checkpoint.\n");
                    printf("[OOM] Uploading last good checkpoint to Google Drive...\n");
                    std::string script = g_upload_script.empty()
                        ? "python3 scripts/upload_gdrive.py"
                        : g_upload_script;
                    std::string cmd = script
                        + " --ckpt_dir " + shell_quote(g_checkpoint_dir)
                        + " --step " + std::to_string(step)
                        + " --tokens " + std::to_string(g_tokens_processed)
                        + " --zip";
                    printf("[OOM] Running: %s\n", cmd.c_str());
                    (void)system(cmd.c_str());
                    printf("[OOM] Exiting to prevent further damage.\n");
#ifdef USE_DDP
                    if (g_use_ddp) cuda::ddp::shutdown();
#endif
                    cuda::nvml_shutdown();
                    return 2;
                }
            }

            // ─── CHUNKED LM-HEAD + FUSED SCALED ONLINE-SOFTMAX CE + Z-LOSS ───
            // Caps peak LM-head VRAM at 2 * chunk_sz * V * 2B (512 MiB @ chunk=2048, V=65536)
            // instead of 8.0 GiB unchunked at S=32768, with 0% extra FLOPs and exact gradients.
            cuda::CudaTensor d_loss_sum({1}, cuda::DType::F32);
            d_loss_sum.fill_zero(cuda::ctx.compute_stream);
            cuda::CudaTensor dx_final({(int64_t)BS, (int64_t)D_MODEL}, cuda::kActDType);

            const int chunk_sz = (g_ce_chunk_size > 0 && g_ce_chunk_size < BS) ? g_ce_chunk_size : BS;
            {
                cuda::ArenaScope lm_scope;
                cuda::CudaTensor logits_buf({(int64_t)chunk_sz, (int64_t)MODEL_VOCAB}, cuda::kActDType);
                cuda::CudaTensor d_logits_buf({(int64_t)chunk_sz, (int64_t)MODEL_VOCAB}, cuda::kActDType);

                for (int off = 0; off < BS; off += chunk_sz) {
                    const int cur_c = std::min(chunk_sz, BS - off);
                    auto x_c        = cuda::slice_rows_2d(x_final,      off, cur_c);
                    auto dx_c       = cuda::slice_rows_2d(dx_final,     off, cur_c);
                    auto logits_c   = cuda::slice_rows_2d(logits_buf,   0,   cur_c);
                    auto d_logits_c = cuda::slice_rows_2d(d_logits_buf, 0,   cur_c);

                    cuda::matmul_into(logits_c, x_c, params[0], false, true, 0.0f);
                    launch_ce_fwd_bwd_scaled(
                        (const act_t*)logits_c.data,
                        (const int*)d_targets.data + off,
                        (const float*)d_mask.data + off,
                        micro_ce_scale, nullptr,
                        nullptr, (float*)d_loss_sum.data, (act_t*)d_logits_c.data,
                        cur_c, MODEL_VOCAB, cuda::ctx.compute_stream,
                        g_z_loss_coeff, nullptr);
                    cuda::matmul_into(dx_c, d_logits_c, params[0], false, false, 0.0f);
                    const float embed_beta = (micro == 0 && off == 0) ? 0.0f : 1.0f;
                    cuda::matmul_into(grads.embed_accum, d_logits_c, x_c, true, false, embed_beta);
                }
            } // lm_scope reclaims logits_buf & d_logits_buf BEFORE ts::backward!

            // Enqueue async 4-byte scalar loss D2H so backward overlaps with loss readback
            float* staged_loss = cuda::ctx.stage_loss_d2h_async(
                (const float*)d_loss_sum.data, 1);

            // ─── BACKWARD PASS (accumulates into persistent `grads` across micro-steps) ─
            ts::backward(params, d_tokens, x_final, dx_final, dims,
                         rope.cos_dev, rope.sin_dev, cache, grads,
                         /*accum_grads=*/(micro > 0),
                         /*finalize_embed=*/false);

            // Resolve async scalar loss readback for this micro-batch
            if (staged_loss) {
                cuda::ctx.wait_loss_ready();
                global_loss_sum += (double)staged_loss[0];
            } else {
                float h_loss_sum = 0.0f;
                cudaMemcpy(&h_loss_sum, d_loss_sum.data, sizeof(float), cudaMemcpyDeviceToHost);
                global_loss_sum += (double)h_loss_sum;
            }
            actual_micros++;
        } // end micro-batch accumulation loop

        // Synchronize EOF / zero-micros across DDP ranks so no rank breaks early
        // while another enters an NCCL collective (prevents permanent NCCL deadlock).
        bool any_zero_micros = (actual_micros == 0);
        bool any_eof         = dataset_eof || any_zero_micros;
#ifdef USE_DDP
        if (g_use_ddp) {
            any_zero_micros = cuda::ddp::allreduce_scalar_max(any_zero_micros ? 1.0f : 0.0f) > 0.5f;
            any_eof         = cuda::ddp::allreduce_scalar_max(any_eof         ? 1.0f : 0.0f) > 0.5f;
        }
#endif
        if (any_zero_micros) break;

        // Convert accumulated FP32 weight-tied embedding gradients -> FP16 once per global step
        launch_f32_to_f16((float*)grads.embed_accum.data, (act_t*)grads.d_embed.data,
                          (size_t)MODEL_VOCAB * (size_t)D_MODEL, cuda::ctx.compute_stream);

        float loss_val = (global_tok_count > 0) ? (float)(global_loss_sum / (double)global_tok_count) : 0.0f;
        running_loss += loss_val;
        running_count++;

        // ─── SPIKE DETECTION: skip optimizer on catastrophic loss ───────────
        // Compare against a slow-moving EMA baseline instead of the raw
        // previous step's loss. The old check (loss > prev*1.5 && loss > 8.0)
        // almost never fired in practice for this model: normal loss sits in
        // the 3.5-4.7 range, so an 8.0 absolute floor meant real divergence
        // (e.g. 3.85 -> 4.6, a +19% sustained regression) went completely
        // undetected. Thresholds below are tuned to this model's loss scale.
        bool skip_this_step = false;
        if (!ema_initialized) {
            ema_loss = loss_val;
            ema_initialized = true;
        } else if (step > 10 && loss_val > ema_loss * 1.4f && loss_val > 5.5f) {
            printf("[SKIP] step=%d loss=%.4f (ema=%.4f, ratio=%.2f) — skipping optimizer\n",
                   step, loss_val, ema_loss, loss_val / ema_loss);
            skip_this_step = true;
        }
        // NaN/Inf loss or zero active tokens: skip entire step
        if (global_tok_count == 0 || std::isnan(loss_val) || std::isinf(loss_val)) {
            printf("[NAN/INF] loss=%.4f toks=%llu at step %d — skipping optimizer\n",
                   loss_val, (unsigned long long)global_tok_count, step);
            skip_this_step = true;
        }
#ifdef USE_DDP
        // Every rank must reach the same verdict. Ranks read different data
        // (ds_cfg.seed is offset by rank), so loss_val differs, and the
        // AllReduce below sits inside `if (!skip_this_step)`. A split decision
        // leaves one rank inside a collective the other never enters, and this
        // NCCL setup has no watchdog or timeout — both processes spin at 100%
        // until killed, with no checkpoint past that point.
        if (g_use_ddp)
            skip_this_step =
                cuda::ddp::allreduce_scalar_max(skip_this_step ? 1.0f : 0.0f) > 0.5f;
#endif
        // Fold the loss into the EMA baseline. Normal steps use the fast
        // beta so the baseline tracks real progress. Detected spikes use a
        // much slower beta (trickle) so a single bad batch doesn't drag the
        // baseline up, but a *sustained* regime shift (e.g. genuinely harder
        // data at a new curriculum phase) still eventually gets absorbed
        // instead of skipping every step forever.
        if (!skip_this_step)
            ema_loss = kEmaBeta * ema_loss + (1.0f - kEmaBeta) * loss_val;
        else if (!std::isnan(loss_val) && !std::isinf(loss_val))
            ema_loss = 0.999f * ema_loss + 0.001f * loss_val;
        // NaN/Inf loss: leave EMA unchanged to avoid permanent NaN corruption

        // ─── AUTO-DECAY/RECOVERY: drift-based LR gating (LEGACY ONLY) ─────────
        if (g_safety == SafetyMode::Legacy) {
            ema_local_min = std::min(ema_local_min, ema_loss);
            if (!skip_this_step)
                steps_since_last_decay_trigger++;

            if (step % kAutoDecayCheckEvery == 0) {
                if (ema_loss > ema_local_min * (1.0f + kAutoDecayThreshold)) {
                    lr_decay_factor = std::max(kMinLrDecayFactor,
                                               lr_decay_factor * kAutoDecayFactor);
                    printf("[AUTO-DECAY] EMA drift +%.1f%% | local-min=%.4f ema=%.4f "
                           "-> lr_decay_factor=%.2f\n",
                           100.0f * (ema_loss / ema_local_min - 1.0f),
                           ema_local_min, ema_loss, lr_decay_factor);
                    ema_local_min = ema_loss;
                    steps_since_last_decay_trigger = 0;
                    last_decay_was_recovery = false;
                } else if (lr_decay_factor < 1.0f &&
                           steps_since_last_decay_trigger >= kRecoveryStableSteps &&
                           ema_loss <= ema_local_min * (1.0f + kRecoveryTolerance)) {
                    lr_decay_factor = std::min(1.0f,
                                               lr_decay_factor / kAutoDecayFactor);
                    printf("[AUTO-RECOVER] EMA stable for %d steps (%.4f <= %.4f) "
                           "-> lr_decay_factor=%.2f\n",
                           steps_since_last_decay_trigger, ema_loss,
                           ema_local_min * (1.0f + kRecoveryTolerance),
                           lr_decay_factor);
                    steps_since_last_decay_trigger = 0;
                    last_decay_was_recovery = true;
                }
            }
        }

        if (!skip_this_step) {

        // ─── DDP: AllReduce gradients across GPUs ──────────────────────────
#ifdef USE_DDP
        if (g_use_ddp) {
            std::vector<cuda::CudaTensor*> all_grads;
            all_grads.push_back(&grads.d_embed);
            all_grads.push_back(&grads.d_final_rms);
            for (auto& lg : grads.layers) {
                all_grads.push_back(&lg.dwq); all_grads.push_back(&lg.dwk);
                all_grads.push_back(&lg.dwv); all_grads.push_back(&lg.dwo);
                all_grads.push_back(&lg.dw1); all_grads.push_back(&lg.dw2);
                all_grads.push_back(&lg.dw3);
                all_grads.push_back(&lg.drms_attn); all_grads.push_back(&lg.drms_ffn);
                all_grads.push_back(&lg.dq_norm);   all_grads.push_back(&lg.dk_norm);
            }
            cuda::sync_compute();   // NCCL runs on its own stream; without this
                                    // it reads gradient buffers that the backward
                                    // kernels are still writing. d_embed is the
                                    // worst case: 62.9M elements, and the final
                                    // f32->f16 pass over it takes far longer than
                                    // the NCCL launch it races against.
            cuda::ddp::allreduce_grads(all_grads);
            cuda::ddp::sync();
            for (auto* gp : all_grads)
                if (gp && gp->data && gp->numel() > 0) cuda::ddp::average_grad(*gp);
        }
#endif

        // Compute exact effective loss scale across accumulated micro-batches (and DDP ranks)
        // so that unscaling by `1 / effective_loss_scale` yields the exact token-weighted mean grad.
        float avg_global_tok_count = (float)global_tok_count;
#ifdef USE_DDP
        if (g_use_ddp) {
            avg_global_tok_count =
                cuda::ddp::allreduce_scalar_sum((float)global_tok_count) / (float)effective_world;
        }
#endif
        const float effective_loss_scale =
            (avg_global_tok_count > 0.0f) ? (micro_ce_scale * avg_global_tok_count) : g_loss_scale;

        // ─── FUSED MULTI-TENSOR OVERFLOW CHECK + UNSCALE + GRAD CLIP + OPT ──
        // Supports both MultiTensorAdamW (all tensors) and MultiTensorMuonAdamW
        // (Muon 5-step Newton-Schulz on 2D hidden weights + AdamW on 1D/embed).
        if (!skip_this_step) {
            auto opt_sync_ptrs = [&]() {
                if (use_muon) muon_opt.sync_pointers_if_needed(params, master_params, adamw_m, adamw_v, opt_grad_ptrs);
                else          mt_opt.sync_pointers_if_needed(params, master_params, adamw_m, adamw_v, opt_grad_ptrs);
            };
            auto opt_grad_norm = [&](float ls, bool stage_d2h) {
                if (use_muon) muon_opt.launch_grad_norm_and_check(ls, stage_d2h);
                else          mt_opt.launch_grad_norm_and_check(ls, stage_d2h);
            };
            auto opt_wait_stats = [&](float& gn, unsigned int& nan_c, unsigned int& inf_c) {
                if (use_muon) muon_opt.wait_and_read_stats(gn, nan_c, inf_c);
                else          mt_opt.wait_and_read_stats(gn, nan_c, inf_c);
            };
            auto opt_update = [&](float ls) {
                if (use_muon) {
                    muon_opt.launch_step(lr, lr * g_muon_lr_mult,
                                         g_beta1, g_beta2, g_eps, g_wd,
                                         g_muon_beta, g_muon_ns_steps,
                                         step + 1, ls, g_grad_clip);
                } else {
                    mt_opt.launch_adamw(lr, g_beta1, g_beta2, g_eps, g_wd,
                                        step + 1, ls, g_grad_clip);
                }
            };

            opt_sync_ptrs();

            const bool fast_single_gpu = (!g_use_ddp && g_safety != SafetyMode::Adaptive);
            if (fast_single_gpu) {
                // Zero-bubble pipeline: Kernel 1 computes norm_sq & nan/inf counts and stages
                // 12-byte async D2H; Optimizer step launches immediately behind it on compute_stream
                // and self-skips on GPU if d_nan_inf > 0 or !isfinite(d_norm_sq)!
                opt_grad_norm(effective_loss_scale, /*stage_stats_d2h=*/true);
                opt_update(effective_loss_scale);

                float global_norm = 0.0f;
                unsigned int h_nan = 0, h_inf = 0;
                opt_wait_stats(global_norm, h_nan, h_inf);
                if (h_nan > 0u || h_inf > 0u) {
                    float old_scale = g_loss_scale;
#ifndef USE_BF16
                    if (g_loss_scale > 1.0f)
                        g_loss_scale = std::max(1.0f, g_loss_scale * 0.5f);
#endif
                    printf("[OVERFLOW] step=%d nan=%u inf=%u — skipping step, "
                           "loss_scale %.0f -> %.0f\n",
                           step, h_nan, h_inf, old_scale, g_loss_scale);
                    clean_steps = 0;
                    skip_this_step = true;
                } else {
                    last_grad_norm = global_norm;
                    if (!std::isfinite(global_norm)) {
                        printf("[NAN/INF] gnorm=%.2f at step %d — skipping clipping+optimizer\n",
                               global_norm, step);
                        skip_this_step = true;
                    } else if (!ACT_IS_BF16 && ++clean_steps >= 2000 && g_loss_scale < 65536.0f) {
                        g_loss_scale *= 2.0f;
                        clean_steps = 0;
                        printf("[LOSS_SCALE] 2000 clean steps — raising to %.0f\n",
                               g_loss_scale);
                    }
                }
            } else {
                // DDP or Adaptive (GLALR) path: sync 12-byte stats after Kernel 1 so all DDP
                // ranks reach unanimous overflow verdict before launching optimizer update.
                opt_grad_norm(effective_loss_scale, /*stage_stats_d2h=*/true);
                float global_norm = 0.0f;
                unsigned int h_nan = 0, h_inf = 0;
                opt_wait_stats(global_norm, h_nan, h_inf);

                bool overflow = (h_nan > 0u || h_inf > 0u || !std::isfinite(global_norm));
#ifdef USE_DDP
                if (g_use_ddp)
                    overflow = cuda::ddp::allreduce_scalar_max(overflow ? 1.0f : 0.0f) > 0.5f;
#endif
                if (overflow) {
                    float old_scale = g_loss_scale;
#ifndef USE_BF16
                    if (g_loss_scale > 1.0f)
                        g_loss_scale = std::max(1.0f, g_loss_scale * 0.5f);
#endif
                    printf("[OVERFLOW] step=%d nan=%u inf=%u — skipping step, "
                           "loss_scale %.0f -> %.0f\n",
                           step, h_nan, h_inf, old_scale, g_loss_scale);
                    clean_steps = 0;
                    skip_this_step = true;
                } else {
                    if (!ACT_IS_BF16 && ++clean_steps >= 2000 && g_loss_scale < 65536.0f) {
                        g_loss_scale *= 2.0f;
                        clean_steps = 0;
                        printf("[LOSS_SCALE] 2000 clean steps — raising to %.0f\n",
                               g_loss_scale);
                    }
                    last_grad_norm = global_norm;

                    if (g_safety == SafetyMode::Adaptive) {
                        if (gnorm_ema == 0.0f) gnorm_ema = global_norm;
                        else gnorm_ema = kGnormEmaBeta * gnorm_ema
                                       + (1.0f - kGnormEmaBeta) * global_norm;

                        if ((int)loss_history.size() < kGnormRecoverySteps)
                            loss_history.resize(kGnormRecoverySteps);
                        loss_history[loss_history_idx % kGnormRecoverySteps] = ema_loss;
                        loss_history_idx++;

                        if (gnorm_ema > kGnormEmaThreshold) {
                            gnorm_high_cnt++;
                            gnorm_stable_cnt = 0;
                        } else {
                            gnorm_high_cnt = 0;
                            gnorm_stable_cnt++;
                        }

                        if (gnorm_high_cnt >= kGnormHighSteps
                            && loss_history_idx >= kGnormHighSteps) {
                            int prev_idx = (loss_history_idx - kGnormHighSteps)
                                           % kGnormRecoverySteps;
                            if (ema_loss > loss_history[prev_idx] * 1.02f) {
                                float old_factor = lr_adaptive_factor;
                                lr_adaptive_factor = std::max(kLrAdaptiveFloor,
                                    lr_adaptive_factor * kLrAdaptiveDecay);
                                printf("[GLALR] REDUCE: gnorm_ema=%.1f > %.1f for %d steps, "
                                       "loss ↑ %.1f%% → lr_adaptive %.2f→%.2f\n",
                                       gnorm_ema, kGnormEmaThreshold, kGnormHighSteps,
                                       100.0f*(ema_loss/loss_history[prev_idx] - 1.0f),
                                       old_factor, lr_adaptive_factor);
                                gnorm_high_cnt = 0;
                            }
                        }

                        if (gnorm_stable_cnt >= kGnormRecoverySteps
                            && lr_adaptive_factor < 1.0f
                            && loss_history_idx >= kGnormRecoverySteps) {
                            int prev_idx = (loss_history_idx - kGnormRecoverySteps)
                                           % kGnormRecoverySteps;
                            if (ema_loss <= loss_history[prev_idx]) {
                                float old_factor = lr_adaptive_factor;
                                lr_adaptive_factor = std::min(1.0f,
                                    lr_adaptive_factor / kLrAdaptiveDecay);
                                printf("[GLALR] RESTORE: gnorm stable for %d steps, loss ↓ "
                                       "→ lr_adaptive %.2f→%.2f\n",
                                       kGnormRecoverySteps, old_factor, lr_adaptive_factor);
                                gnorm_stable_cnt = 0;
                            }
                        }
                    }

                    if (!std::isfinite(global_norm)) {
                        printf("[NAN/INF] gnorm=%.2f at step %d — skipping clipping+optimizer\n",
                               global_norm, step);
                        skip_this_step = true;
                    }
                    if (!skip_this_step) {
                        opt_update(effective_loss_scale);
                    }
                }
            }
        } // end if (!skip_this_step) optimizer guard

        } // end if (!skip_this_step)

        // ─── UPDATE COUNTERS ──────────────────────────────────────────────
        // P3.07 / P4.06: Exact 64-bit DDP reduction for CLKT read/exposed/loss/pair counters.
        // Exposed/loss/committed counters advance ONLY when optimizer step actually succeeded!
        {
            uint64_t d_read  = step_clkt_read;
            uint64_t d_pairs = step_clkt_pairs;
            uint64_t d_exp   = skip_this_step ? 0ULL : step_clkt_exposed;
            uint64_t d_loss  = skip_this_step ? 0ULL : step_clkt_loss;
            uint64_t d_comm  = skip_this_step ? 0ULL : step_clkt_pairs;
#ifdef USE_DDP
            if (g_use_ddp) {
                d_read  = cuda::ddp::allreduce_u64_sum(d_read);
                d_pairs = cuda::ddp::allreduce_u64_sum(d_pairs);
                d_exp   = cuda::ddp::allreduce_u64_sum(d_exp);
                d_loss  = cuda::ddp::allreduce_u64_sum(d_loss);
                d_comm  = cuda::ddp::allreduce_u64_sum(d_comm);
            }
#endif
            g_clkt_tokens_read     += d_read;
            g_clkt_pairs_complete  += d_pairs;
            g_clkt_tokens_exposed  += d_exp;
            g_clkt_tokens_loss     += d_loss;
            g_clkt_pairs_committed += d_comm;
            // BUG-08: Reconcile committed 5D per-cell quotas ONLY after unanimous optimizer commit
            if (!g_clkt_manifest.empty() && !skip_this_step) {
                dataset.reconcile_committed_batch(step_clkt_meta, step_clkt_exposed);
            }
        }
        // Legacy slot counter preserved for throughput compatibility
        g_tokens_processed += (uint64_t)actual_micros * (uint64_t)B * (uint64_t)S * (uint64_t)effective_world;
        step++;
        if (any_eof) break;

        // ─── EVAL MILESTONE CHECK ──────────────────────────────────────────
        if (g_eval_every_tokens > 0 && budget_progress() >= g_next_eval_tokens) {
#ifdef USE_DDP
            if (!g_use_ddp || cuda::ddp::is_main())
#endif
            {
                run_eval(g_checkpoint_dir, params, master_params, adamw_m, adamw_v,
                         budget_progress(), step,
                         ema_loss, ema_local_min, lr_decay_factor,
                         running_loss / std::max(running_count, 1),
                         lr, last_grad_norm, S, g_current_phase);
            }
            g_next_eval_tokens = ((budget_progress() / g_eval_every_tokens) + 1)
                                 * g_eval_every_tokens;
        }

        // ─── LOGGING ─────────────────────────────────────────────────────
        if (step % g_log_every == 0) {
#ifdef USE_DDP
            if (!g_use_ddp || cuda::ddp::is_main()) {
#endif
            auto t_now = Clock::now();
            if (g_extension_anchor && step % (100 * g_log_every) == 0)
                printf("[mix] tokens delivered this rank/session: ts=%llu go=%llu py=%llu\n",
                       (unsigned long long)dataset.delivered(Language::CodeTS),
                       (unsigned long long)dataset.delivered(Language::CodeGo),
                       (unsigned long long)dataset.delivered(Language::CodePy));
            double elapsed = std::chrono::duration<double>(t_now - t_start).count();
            double interval = std::chrono::duration<double>(t_now - t_last_log).count();
            int steps_done = step - step_at_last_log;
            uint64_t toks_done = g_tokens_processed - tokens_at_last_log;

            float avg_loss = running_loss / std::max(running_count, 1);
            // instantaneous throughput over the last logging interval
            double inst_tok_s = interval > 0 ? toks_done / interval : 0.0;
            double s_per_step = steps_done > 0 ? interval / steps_done : 0.0;

            double frac = (double)budget_progress() / (double)g_max_tokens;
            double eta = inst_tok_s > 0
                       ? (double)(g_max_tokens - std::min(budget_progress(), g_max_tokens)) / inst_tok_s
                       : -1.0;

            auto stats = cuda::get_gpu_stats(0);
            float ram_gb  = get_rss_mb() / 1024.0f;
            float vram_gb = stats.mem_used_bytes / (1024.0 * 1024.0 * 1024.0);

            // throughput as K/M tok/s
            char tps[24];
            if (inst_tok_s >= 1e6) snprintf(tps, sizeof(tps), "%.2fM", inst_tok_s / 1e6);
            else                   snprintf(tps, sizeof(tps), "%.1fK", inst_tok_s / 1e3);

            printf("[S%d] step=%-7d seq=%d ga=%d ckpt=%d %s %.2f%% | tok=%s/%s | "
                   "loss=%.4f ema=%.4f gnorm=%.2f decay=%.2f lr=%.2e %s tok/s %.1fs/step elapsed=%s ETA %s | "
                   "RAM %.1fGB VRAM %.1fGB GPU %d%%\n",
                   g_current_phase + 1, step, S, actual_micros, use_grad_ckpt ? 1 : 0,
                   fmt_bar(frac).c_str(), frac * 100.0,
                   fmt_tok2(g_tokens_processed).c_str(), fmt_tok_short(g_max_tokens).c_str(),
                   avg_loss, ema_loss, last_grad_norm, lr_decay_factor, lr, tps, s_per_step,
                   fmt_dur(elapsed).c_str(), fmt_dur(eta).c_str(),
                   ram_gb, vram_gb, stats.gpu_util_pct);

            running_loss = 0.0f;
            running_count = 0;
            t_last_log = t_now;
            tokens_at_last_log = g_tokens_processed;
            step_at_last_log = step;
#ifdef USE_DDP
            }
#endif
        }

        // ─── CHECKPOINT (BUG-27: Unanimous DDP consensus before branching!) ──
        const bool local_timed_upload = upload_interval_sec > 0 &&
            Clock::now() - last_periodic_upload >= std::chrono::seconds(upload_interval_sec);
        const bool local_do_save = should_checkpoint(step) || local_timed_upload;
        bool do_save = local_do_save;
        bool do_timed_upload = local_timed_upload;
#ifdef USE_DDP
        if (g_use_ddp) {
            do_save         = (cuda::ddp::allreduce_scalar_max(local_do_save ? 1.0f : 0.0f) > 0.5f);
            do_timed_upload = (cuda::ddp::allreduce_scalar_max(local_timed_upload ? 1.0f : 0.0f) > 0.5f);
        }
#endif
        if (do_save) {
            // BUG-10 / BUG-27: Unified atomic checkpoint generation across all ranks:
            //   1) Save model + optimizer + train_state.txt on rank 0 & verify success across ALL ranks
            //   2) Save per-rank sampler state (with matching step, ckpt_gen, world_size, manifest_sha256)
            //   3) Barrier across all ranks -> publish sampler_commit.txt LAST on rank 0 ONLY if ALL succeeded!
            g_ckpt_generation++;
            bool local_model_saved = true;
#ifdef USE_DDP
            if (!g_use_ddp || cuda::ddp::is_main())
#endif
            local_model_saved = save_checkpoint(g_checkpoint_dir, params, master_params, adamw_m, adamw_v,
                                                g_tokens_processed, step,
                                                ema_loss, ema_local_min, lr_decay_factor);
            bool all_model_saved = local_model_saved;
#ifdef USE_DDP
            if (g_use_ddp) {
                all_model_saved = (cuda::ddp::allreduce_scalar_max(local_model_saved ? 0.0f : 1.0f) < 0.5f);
            }
#endif
            if (!all_model_saved) {
                fprintf(stderr, "[ERR][CKPT] Model/optimizer checkpoint write failed at step=%d — "
                                "skipping sampler_commit.txt and stopping all ranks unanimously.\n", step);
                g_stop_requested = true;
                break;
            }
            if (!g_clkt_manifest.empty()) {
                int my_rank = 0;
#ifdef USE_DDP
                if (g_use_ddp) my_rank = cuda::ddp::rank();
#endif
                std::string rank_state = g_checkpoint_dir + "/sampler_rank" + std::to_string(my_rank) + ".state";
                bool local_saved = dataset.save_sampler_state(rank_state, step, effective_world, g_ckpt_generation);
                bool all_saved = local_saved;
#ifdef USE_DDP
                if (g_use_ddp)
                    all_saved = (cuda::ddp::allreduce_scalar_max(local_saved ? 0.0f : 1.0f) < 0.5f);
#endif
                if (!all_saved) {
                    fprintf(stderr, "[ERR][CKPT] Sampler state write failed at step=%d — "
                                    "withholding sampler_commit.txt and stopping all ranks unanimously.\n", step);
                    g_stop_requested = true;
                    break;
                }
                if (my_rank == 0) {
                    std::string tmp_m = g_checkpoint_dir + "/sampler_commit.txt.tmp";
                    std::ofstream mf(tmp_m, std::ios::binary | std::ios::trunc);
                    bool ok_m = false;
                    if (mf) {
                        mf << "step=" << step << "\nckpt_gen=" << g_ckpt_generation
                           << "\nworld_size=" << effective_world
                           << "\nmanifest_sha256=" << dataset.clkt_manifest_sha256()
                           << "\nexposed_tokens=" << g_clkt_tokens_exposed << "\n";
                        mf.flush();
                        ok_m = mf.good();
                        mf.close();
                        if (ok_m) {
                            std::error_code ec;
                            fs::rename(tmp_m, g_checkpoint_dir + "/sampler_commit.txt", ec);
                            ok_m = !ec;
                        }
                    }
                    if (!ok_m) {
                        fprintf(stderr, "[ERR][CKPT] Failed publishing sampler_commit.txt at step=%d\n", step);
                        g_stop_requested = true;
                    }
                }
#ifdef USE_DDP
                if (g_use_ddp && cuda::ddp::allreduce_scalar_max(g_stop_requested ? 1.0f : 0.0f) > 0.5f) {
                    g_stop_requested = true;
                    break;
                }
#endif
            }

            // ─── UPLOAD TO GOOGLE DRIVE (hard-link snapshot prevents overwrite race) ──
            if (!g_stop_requested && !guard_stopping() &&
                (do_timed_upload || (upload_interval_sec == 0 && g_upload_every > 0 && step % g_upload_every == 0))) {
                last_periodic_upload = Clock::now();
#ifdef USE_DDP
                if (!g_use_ddp || cuda::ddp::is_main()) {
#endif
                std::string snap_dir = make_upload_snapshot(g_checkpoint_dir, step);
                std::string script = g_upload_script.empty()
                    ? "python3 scripts/upload_gdrive.py"
                    : g_upload_script;
                std::string upload_cmd = script
                    + " --ckpt_dir " + shell_quote(snap_dir)
                    + " --step " + std::to_string(step)
                    + " --tokens " + std::to_string(g_tokens_processed)
                    + " --zip";
                std::string cmd = (snap_dir != g_checkpoint_dir)
                    ? ("(" + upload_cmd + "; rm -rf " + shell_quote(snap_dir) + ") &")
                    : (upload_cmd + " &");
                printf("[UPLOAD] Triggering upload from snapshot %s (step=%d)...\n",
                       snap_dir.c_str(), step);
                (void)system(cmd.c_str());
#ifdef USE_DDP
                }
#endif
            }
        }
    }

    // ─── Final checkpoint + BUG-22 quota report + BUG-26 final gate obligation ───
    g_ckpt_generation++;
    const std::string final_model_path = g_checkpoint_dir + "/ckpt_pretrain_final.safetensors";
    bool local_final_saved = true;
#ifdef USE_DDP
    if (!g_use_ddp || cuda::ddp::is_main()) {
#endif
    if (!g_clkt_eval_probes.empty() && !guard_stopping() && !uploaded_at_phase_stop) {
        g_pending_gate_tag   = "final";
        g_pending_gate_gen   = g_ckpt_generation;
        g_pending_gate_seq   = g_max_seq;
        g_pending_gate_step  = step;
        g_pending_gate_model = final_model_path;
        (void)write_pending_gate_file(g_checkpoint_dir, "final", g_ckpt_generation,
                                      g_max_seq, step, budget_progress(), final_model_path);
    }
    local_final_saved = save_checkpoint(g_checkpoint_dir, params, master_params, adamw_m, adamw_v,
                                        g_tokens_processed, step,
                                        ema_loss, ema_local_min, lr_decay_factor, "_final");
    if (!g_clkt_manifest.empty()) {
        dataset.report_clkt_quotas(std::cout);
    }
#ifdef USE_DDP
    }
    if (g_use_ddp) {
        local_final_saved = (cuda::ddp::allreduce_scalar_max(local_final_saved ? 0.0f : 1.0f) < 0.5f);
    }
#endif
    printf("\n[DONE] Training complete. %s tokens in %d steps.\n",
           fmt_tok(g_tokens_processed).c_str(), step);
    cuda::arena.print_stats();

    // Free multi-GB training weights, optimizer states & arena BEFORE final eval so GPU inference
    // (e.g. --eval_infer_bin scripts/infer_gpu.py) gets full VRAM without OOM!
    // (DDP scalar collectives use their own dedicated NCCL buffer and remain active until shutdown.)
    cuda::sync();
    mt_opt.destroy();
    muon_opt.destroy();
    grads = ts::Grads{};
    adamw_v.clear();
    adamw_m.clear();
    master_params.clear();
    params.clear();
    rope_local.destroy();
    rope.destroy();
    cuda::arena.destroy();

    const bool final_upload_enabled =
        g_upload_on_phase_end || g_upload_every > 0 || upload_interval_sec > 0 || !g_upload_script.empty();

    // ─── Final 6-lang x multi-domain NTP phase benchmark (e.g. 128K) ──────
    // BUG-27: Synchronize do_final_eval unanimously across all DDP ranks before collective!
    bool do_final_eval = local_final_saved && !guard_stopping() && !uploaded_at_phase_stop;
#ifdef USE_DDP
    if (g_use_ddp) {
        do_final_eval = (cuda::ddp::allreduce_scalar_max(do_final_eval ? 0.0f : 1.0f) < 0.5f);
    }
#endif
    int final_clkt_rc = local_final_saved ? 0 : 1;
    if (do_final_eval) {
#ifdef USE_DDP
        if (!g_use_ddp || cuda::ddp::is_main()) {
#endif
        std::string final_cfg = g_checkpoint_dir + "/config_phase_final.json";
        g_arch.save(final_cfg);
        std::string final_model = final_model_path;
        std::string ntp_cmd = "python3 scripts/eval_ntp_phase.py"
            " --model " + shell_quote(final_model)
            + " --config " + shell_quote(final_cfg)
            + " --vocab " + shell_quote(g_vocab_dir)
            + " --infer_bin " + shell_quote(g_eval_infer_bin)
            + " --seq " + std::to_string(g_max_seq)
            + " --step " + std::to_string(step)
            + " --tokens " + std::to_string(g_tokens_processed)
            + " --ckpt_dir " + shell_quote(g_checkpoint_dir)
            + (final_upload_enabled ? " --upload" : "");
        printf("[FINAL-EVAL] Running 6-lang x multi-domain NTP benchmark (seq=%d)...\n", g_max_seq);
        fflush(stdout);
        (void)system(ntp_cmd.c_str());
        if (!g_clkt_eval_probes.empty()) {
            final_clkt_rc = run_clkt_eval(g_checkpoint_dir, final_model, final_cfg,
                                          g_max_seq, step, budget_progress(), "final", g_ckpt_generation,
                                          /*gpu_vram_free=*/true);
            if (final_clkt_rc == 0) clear_pending_gate_file(g_checkpoint_dir);
        }
        if ((g_eval_6lang_suite || !g_eval_retention_baseline.empty()) && fs::exists(g_eval_infer_bin)) {
            std::string suite_out = g_eval_6lang_out.empty()
                ? (g_checkpoint_dir + "/eval_6lang_suite_final")
                : g_eval_6lang_out;
            std::string stages = g_eval_6lang_suite
                ? (g_clkt_eval_probes.empty() ? "domain,reasoning,retention" : "domain,reasoning,retention,generalization")
                : "retention";
            std::string suite_cmd = "python3 scripts/eval_6lang_suite.py"
                " --model " + shell_quote(final_model)
                + (g_eval_retention_baseline.empty() ? "" : (" --baseline_model " + shell_quote(g_eval_retention_baseline)))
                + " --config " + shell_quote(final_cfg)
                + " --vocab " + shell_quote(g_vocab_dir)
                + " --infer_bin " + shell_quote(g_eval_infer_bin)
                + (g_clkt_eval_probes.empty() ? "" : (" --clkt_probes " + shell_quote(g_clkt_eval_probes)))
                + (g_clkt_eval_unseen.empty() ? "" : (" --clkt_unseen " + shell_quote(g_clkt_eval_unseen)))
                + " --stages " + shell_quote(stages)
                + " --out " + shell_quote(suite_out);
            printf("[FINAL-EVAL] Running Stage-6 unified 6-language suite (stages=%s)...\n", stages.c_str());
            fflush(stdout);
            (void)system(suite_cmd.c_str());
        }
#ifdef USE_DDP
        }
        if (g_use_ddp) {
            final_clkt_rc = (int)cuda::ddp::allreduce_scalar_max((float)final_clkt_rc);
        }
#endif
    }

    // ─── Final upload to Google Drive ─────────────────────────────────────
    if (final_upload_enabled && !guard_stopping() && !uploaded_at_phase_stop) {
#ifdef USE_DDP
        if (!g_use_ddp || cuda::ddp::is_main()) {
#endif
        std::string script = g_upload_script.empty()
            ? "python3 scripts/upload_gdrive.py"
            : g_upload_script;
        std::string cmd = script
            + " --ckpt_dir " + shell_quote(g_checkpoint_dir)
            + " --step " + std::to_string(step)
            + " --tokens " + std::to_string(g_tokens_processed)
            + " --stage pretrain --zip";
        printf("[UPLOAD] Final upload...\n");
        (void)system(cmd.c_str());
#ifdef USE_DDP
        }
#endif
    }

    // Explicit deterministic GPU/DDP runtime teardown before static destructor phase
    // (training tensors & arena were already released above before final eval)
#ifdef USE_DDP
    if (g_use_ddp) cuda::ddp::shutdown();
#endif
    cuda::nvml_shutdown();
    cuda::ctx.destroy();
    return (final_clkt_rc == 0) ? 0 : final_clkt_rc;
}
