#pragma once
// =============================================================================
// Tier A 1.37B 6-Language Transformer — Model Configuration
// Architecture: GQA + Hybrid SWA 3:1 + Dual-RoPE + RMSNorm + QK-Norm + SwiGLU
// Target: CUDA BF16/FP8 training, INT4/GGUF deployment
// =============================================================================

#include <cstdint>
#include <string>
#include <vector>

struct ModelConfig {
    // -------------------------------------------------------------------------
    // Architecture — Tier A 1.37B 6-Language (EN/JA/ID/KO/ZH/AR). Override at runtime with --arch_config.
    // D=2048, L=26, GQA 32Q:8KV (d_head 64), FFN=5632, V=98304, ctx 32768, QK-Norm.
    // -------------------------------------------------------------------------
    uint32_t vocab_size    = 98304;  // 6-Language BPE (EN/JA/ID/KO/ZH/AR + code/math/STEM)
    uint32_t d_model       = 2048;   // embedding dimension (32 * 64, uint4 RMSNorm fast path)
    uint32_t n_layers      = 26;     // transformer layers
    uint32_t n_q_heads     = 32;     // query heads
    uint32_t n_kv_heads    = 8;      // GQA: key/value heads (4x KV-cache saving)
    uint32_t d_head        = 64;     // d_model / n_q_heads = 2048/32 (FlashAttn-2 WMMA fast path)
    uint32_t ffn_dim       = 5632;   // SwiGLU hidden dim ~= 2.75 * d_model (multiple of 256)
    uint32_t max_seq_len   = 32768;  // max context window (supports 4K -> 8K -> 16K -> 32K curriculum)

    // -------------------------------------------------------------------------
    // Derived dimensions (auto-computed)
    // -------------------------------------------------------------------------
    uint32_t kv_dim() const { return n_kv_heads * d_head; }   // 8*64 = 512
    uint32_t q_dim()  const { return n_q_heads  * d_head; }   // 32*64 = 2048

    // -------------------------------------------------------------------------
    // RoPE, Hybrid Sliding Window Attention (SWA) & Stabilization
    // -------------------------------------------------------------------------
    float    rope_theta        = 500000.0f;  // legacy alias for rope_theta_global
    float    rope_theta_global = 500000.0f;  // RoPE theta for global full-attention layers
    float    rope_theta_local  = 10000.0f;   // RoPE theta for local SWA layers (Gemma 3 style)
    uint32_t swa_window        = 2048;       // Local sliding-window size (0 = all full causal attention)
    uint32_t global_attn_every = 4;          // Hybrid 3:1 (global every 4th + last layer; 0/1 = all global)
    bool     rope_scale        = false;
    bool     qk_norm           = true;       // per-head RMSNorm on Q & K before RoPE
    float    rms_norm_eps      = 1e-6f;      // RMSNorm epsilon (matches train_cuda.cu)

    bool is_global_layer(uint32_t layer_idx) const {
        if (swa_window == 0 || global_attn_every <= 1) return true;
        return ((layer_idx + 1) % global_attn_every == 0) || (layer_idx + 1 == n_layers);
    }

    uint32_t layer_window_size(uint32_t layer_idx) const {
        return is_global_layer(layer_idx) ? 0u : swa_window;
    }

    // -------------------------------------------------------------------------
    // Training hyperparameters
    // -------------------------------------------------------------------------
    float weight_decay     = 0.1f;
    float grad_clip        = 1.0f;
    bool  weight_tying     = true;  // share input/output embedding

    // -------------------------------------------------------------------------
    // Special token IDs (must match BPE vocab) & language metadata
    // -------------------------------------------------------------------------
    uint32_t pad_token_id  = 15;    // <|pad|>
    uint32_t eos_token_id  = 4;     // <|end|>
    uint32_t bos_token_id  = 0;     // <|endoftext|>
    std::vector<std::string> languages = {"en", "ja", "id", "ko", "zh", "ar"};

    // -------------------------------------------------------------------------
    // Serialization
    // -------------------------------------------------------------------------
    void print() const;
    void save(const std::string& path) const;
    static ModelConfig load(const std::string& path);
    static ModelConfig default_1b();
    static ModelConfig default_100m(); // legacy alias for default_1b()

    // -------------------------------------------------------------------------
    // Parameter count estimation
    // -------------------------------------------------------------------------
    uint64_t param_count() const {
        uint64_t embed     = (uint64_t)vocab_size * d_model;
        uint64_t lm_head   = weight_tying ? 0ULL : embed;
        uint64_t wq        = (uint64_t)d_model * q_dim();
        uint64_t wk        = (uint64_t)d_model * kv_dim();
        uint64_t wv        = (uint64_t)d_model * kv_dim();
        uint64_t wo        = (uint64_t)q_dim()  * d_model;
        uint64_t w1        = (uint64_t)d_model  * ffn_dim;  // linear gate
        uint64_t w2        = (uint64_t)ffn_dim  * d_model;  // down
        uint64_t w3        = (uint64_t)d_model  * ffn_dim;  // SiLU up
        uint64_t rms       = d_model * 2ULL + (qk_norm ? (uint64_t)d_head * 2ULL : 0ULL);
        uint64_t per_layer = wq + wk + wv + wo + w1 + w2 + w3 + rms;
        uint64_t total     = embed + lm_head + per_layer * n_layers + d_model;
        return total;
    }
};
