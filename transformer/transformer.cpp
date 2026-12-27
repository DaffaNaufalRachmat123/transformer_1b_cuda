#include "transformer.h"
#include "safetensors.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

// =============================================================================
// Transformer constructor
// =============================================================================

Transformer::Transformer(const ModelConfig& cfg, uint32_t max_ctx_override)
    : cfg_(cfg)
{
    max_ctx_ = cfg_.max_seq_len;
    if (max_ctx_override > 0 && max_ctx_override < max_ctx_) {
        max_ctx_ = max_ctx_override;
    }
    if (max_ctx_ == 0) {
        throw std::invalid_argument("Transformer: max_seq_len must be > 0");
    }
}

// =============================================================================
// MatVec  y = x @ W   x:[D_in]  W:[D_in, D_out] row-major  y:[D_out]
// =============================================================================

void Transformer::matmul_vec(const float* x, const float* W,
                              float* out, int D_in, int D_out) {
#ifdef _OPENMP
    if (D_out >= 1024) {
        #pragma omp parallel for schedule(static)
        for (int j = 0; j < D_out; ++j) {
            float acc = 0.0f;
            for (int i = 0; i < D_in; ++i)
                acc += x[i] * W[(size_t)i * D_out + j];
            out[j] = acc;
        }
        return;
    }
#endif
    std::memset(out, 0, (size_t)D_out * sizeof(float));
    for (int i = 0; i < D_in; ++i) {
        float xi = x[i];
        if (xi == 0.0f) continue;
        const float* row = W + (size_t)i * D_out;
        for (int j = 0; j < D_out; ++j)
            out[j] += xi * row[j];
    }
}

// =============================================================================
// RMSNorm  y = x * (1 / sqrt(mean(x²) + eps)) * gamma  (single row)
// =============================================================================

void Transformer::rms_norm(const float* x, const float* gamma,
                            float* out, int D, float eps) {
    float sum_sq = 0.0f;
    for (int i = 0; i < D; ++i) sum_sq += x[i] * x[i];
    float rscale = 1.0f / std::sqrt(sum_sq / (float)D + eps);
    for (int i = 0; i < D; ++i)
        out[i] = x[i] * rscale * gamma[i];
}

// =============================================================================
// RoPE precompute (FP64 precision, matching train_cuda.cu RoPETables::init)
// =============================================================================

void Transformer::precompute_rope() {
    int max_seq = (int)max_ctx_;
    int d_head  = (int)cfg_.d_head;
    int half    = d_head / 2;
    size_t size = (size_t)max_seq * half;

    auto build_table = [&](float theta, std::vector<float>& cos_tbl, std::vector<float>& sin_tbl) {
        cos_tbl.resize(size);
        sin_tbl.resize(size);
        std::vector<double> inv_freq(half);
        for (int j = 0; j < half; ++j) {
            inv_freq[j] = 1.0 / std::pow((double)theta, 2.0 * (double)j / (double)d_head);
        }
        for (int pos = 0; pos < max_seq; ++pos) {
            for (int j = 0; j < half; ++j) {
                double angle = (double)pos * inv_freq[j];
                cos_tbl[(size_t)pos * half + j] = (float)std::cos(angle);
                sin_tbl[(size_t)pos * half + j] = (float)std::sin(angle);
            }
        }
    };

    build_table(cfg_.rope_theta_global, rope_cos_global_, rope_sin_global_);
    build_table(cfg_.rope_theta_local,  rope_cos_local_,  rope_sin_local_);
}

// =============================================================================
// Apply RoPE in-place (interleaved pairs, matching rope_forward_kernel)
// =============================================================================

void Transformer::apply_rope(float* vec, int n_heads, int d_head, int pos, bool is_global) const {
    int half = d_head / 2;
    const auto& cos_tbl = is_global ? rope_cos_global_ : rope_cos_local_;
    const auto& sin_tbl = is_global ? rope_sin_global_ : rope_sin_local_;
    const float* cos_row = cos_tbl.data() + (size_t)pos * half;
    const float* sin_row = sin_tbl.data() + (size_t)pos * half;

    for (int h = 0; h < n_heads; ++h) {
        float* head = vec + (size_t)h * d_head;
        for (int j = 0; j < half; ++j) {
            float c = cos_row[j];
            float s = sin_row[j];
            float x0 = head[j * 2];
            float x1 = head[j * 2 + 1];
            head[j * 2]     = x0 * c - x1 * s;
            head[j * 2 + 1] = x0 * s + x1 * c;
        }
    }
}

// =============================================================================
// SwiGLU  out = gate * silu(up)   (single row, FFN dim)
// =============================================================================

void Transformer::swiglu(const float* gate, const float* up,
                          float* out, int N) {
    for (int i = 0; i < N; ++i) {
        float u = up[i];
        // silu(u) = u * sigmoid(u) = u / (1 + exp(-u))
        float silu_val = u / (1.0f + std::exp(-u));
        out[i] = gate[i] * silu_val;
    }
}

// =============================================================================
// Load safetensors checkpoint
// =============================================================================

void Transformer::load_safetensors(const std::string& path) {
    SafeTensorsLoader loader(path);

    std::cerr << "[Transformer] Loading " << path << "\n";
    // print_info() defaults to std::cout, which is the same stream the
    // generated text is written to. Route it to stderr so stdout carries
    // ONLY model output — run_eval() in train_cuda.cu parses stdout.
    loader.print_info(std::cerr);

    uint32_t V   = cfg_.vocab_size;
    uint32_t D   = cfg_.d_model;
    uint32_t L   = cfg_.n_layers;
    uint32_t KVD = cfg_.kv_dim();
    uint32_t FFN = cfg_.ffn_dim;

    // Embedding
    embed_.resize((size_t)V * D);
    loader.read_into_f32("embed.weight", embed_.data(), embed_.size());

    // Layers
    uint32_t missing_qknorm_layers = 0;
    layers_.resize(L);
    for (uint32_t l = 0; l < L; ++l) {
        std::string prefix = "layer." + std::to_string(l) + ".";
        auto& lw = layers_[l];

        // Q, K, V, O projections
        lw.wq.resize((size_t)D * D);         loader.read_into_f32(prefix + "wq.weight", lw.wq.data(), lw.wq.size());
        lw.wk.resize((size_t)D * KVD);       loader.read_into_f32(prefix + "wk.weight", lw.wk.data(), lw.wk.size());
        lw.wv.resize((size_t)D * KVD);       loader.read_into_f32(prefix + "wv.weight", lw.wv.data(), lw.wv.size());
        lw.wo.resize((size_t)D * D);         loader.read_into_f32(prefix + "wo.weight", lw.wo.data(), lw.wo.size());

        // SwiGLU: w1 = linear branch (ffn_up), w2 = down, w3 = SiLU branch (ffn_gate)
        lw.w1.resize((size_t)D * FFN);       loader.read_into_f32(prefix + "w1.weight", lw.w1.data(), lw.w1.size());
        lw.w2.resize((size_t)FFN * D);       loader.read_into_f32(prefix + "w2.weight", lw.w2.data(), lw.w2.size());
        lw.w3.resize((size_t)D * FFN);       loader.read_into_f32(prefix + "w3.weight", lw.w3.data(), lw.w3.size());

        // RMSNorm gains
        lw.rms_attn.resize(D);               loader.read_into_f32(prefix + "rms_attn.weight", lw.rms_attn.data(), lw.rms_attn.size());
        lw.rms_ffn.resize(D);                loader.read_into_f32(prefix + "rms_ffn.weight",  lw.rms_ffn.data(),  lw.rms_ffn.size());

        // QK-Norm gains (per-head RMSNorm over d_head before RoPE)
        uint32_t DH = cfg_.d_head;
        lw.q_norm.assign(DH, 1.0f);
        lw.k_norm.assign(DH, 1.0f);
        bool has_q = loader.has_tensor(prefix + "q_norm.weight");
        bool has_k = loader.has_tensor(prefix + "k_norm.weight");
        if (has_q) loader.read_into_f32(prefix + "q_norm.weight", lw.q_norm.data(), lw.q_norm.size());
        if (has_k) loader.read_into_f32(prefix + "k_norm.weight", lw.k_norm.data(), lw.k_norm.size());
        if (cfg_.qk_norm && (!has_q || !has_k)) ++missing_qknorm_layers;
    }

    if (missing_qknorm_layers > 0) {
        std::cerr << "[Transformer] WARNING: cfg.qk_norm=true but " << missing_qknorm_layers
                  << "/" << L << " layers are missing q_norm/k_norm weights in " << path
                  << " (defaulting to 1.0 — verify config matches checkpoint!)\n";
    }

    // Final RMSNorm
    final_rms_.resize(D);
    loader.read_into_f32("final_rms.weight", final_rms_.data(), final_rms_.size());

    std::cerr << "[Transformer] Loaded " << (1 + L * (cfg_.qk_norm ? 11 : 9) + 1) << " tensors (qk_norm="
              << (cfg_.qk_norm ? "on" : "off") << ")\n";

    // Precompute RoPE tables (up to max_ctx_)
    precompute_rope();

    // Allocate hybrid KV-cache (capped to max_ctx_ for global layers, ring-buffer W for SWA layers)
    uint32_t max_seq = max_ctx_;
    kv_cache_.resize(L);
    size_t total_kv_slots = 0;
    uint32_t n_global = 0;
    for (uint32_t l = 0; l < L; ++l) {
        auto& c = kv_cache_[l];
        uint32_t win = cfg_.layer_window_size(l);
        uint32_t cap = (win > 0 && win < max_seq) ? win : max_seq;
        c.window   = win;
        c.capacity = cap;
        c.k.resize((size_t)cap * KVD, 0.0f);
        c.v.resize((size_t)cap * KVD, 0.0f);
        total_kv_slots += cap;
        if (win == 0) ++n_global;
    }

    // Allocate scratch buffers
    scratch_.x.resize(D);
    scratch_.n1.resize(D);
    scratch_.q.resize(D);
    scratch_.k.resize(KVD);
    scratch_.v.resize(KVD);
    scratch_.scores.resize(max_seq, 0.0f);
    scratch_.attn.resize(D);
    scratch_.o.resize(D);
    scratch_.x_mid.resize(D);
    scratch_.n2.resize(D);
    scratch_.gate.resize(FFN);
    scratch_.up.resize(FFN);
    scratch_.ff.resize(FFN);
    scratch_.down.resize(D);
    x_final_.resize(D);

    std::cerr << "[Transformer] KV-cache: " << L << " layers (" << n_global << " global@"
              << max_seq << ", " << (L - n_global) << " SWA@" << cfg_.swa_window
              << ") x " << KVD << " dim (K+V) = "
              << (total_kv_slots * KVD * 2ULL * sizeof(float) / (1024ULL * 1024ULL)) << " MB\n";
}

// =============================================================================
// Reset KV cache
// =============================================================================

void Transformer::reset_kv_cache() {
    for (auto& c : kv_cache_) {
        std::memset(c.k.data(), 0, c.k.size() * sizeof(float));
        std::memset(c.v.data(), 0, c.v.size() * sizeof(float));
    }
    std::memset(scratch_.scores.data(), 0, scratch_.scores.size() * sizeof(float));
}

// =============================================================================
// Forward one token  (incremental decode with causal GQA + KV-cache)
// =============================================================================

void Transformer::forward_one_token(std::vector<float>& logits, int token_id, int pos) {
    uint32_t V   = cfg_.vocab_size;
    uint32_t D   = cfg_.d_model;
    uint32_t L   = cfg_.n_layers;
    uint32_t HQ  = cfg_.n_q_heads;
    uint32_t HKV = cfg_.n_kv_heads;
    uint32_t DH  = cfg_.d_head;
    uint32_t KVD = cfg_.kv_dim();
    uint32_t FFN = cfg_.ffn_dim;

    if (token_id < 0 || (uint32_t)token_id >= V) {
        throw std::out_of_range("Transformer::forward_one_token: token_id " +
                                std::to_string(token_id) + " out of range [0, " + std::to_string(V) + ")");
    }
    if (pos < 0 || (uint32_t)pos >= max_ctx_) {
        throw std::out_of_range("Transformer::forward_one_token: pos " +
                                std::to_string(pos) + " out of range [0, " + std::to_string(max_ctx_) + ")");
    }

    const float eps = (cfg_.rms_norm_eps > 0.0f) ? cfg_.rms_norm_eps : 1e-6f;
    const float attn_scale = 1.0f / std::sqrt((float)DH);

    // 1. Embedding lookup  x = embed[token_id]
    const float* embed_row = embed_.data() + (size_t)token_id * D;
    float* x = scratch_.x.data();
    std::memcpy(x, embed_row, D * sizeof(float));

    // 2. For each layer
    for (uint32_t l = 0; l < L; ++l) {
        auto& lw = layers_[l];
        auto& kcache = kv_cache_[l];

        // (a) RMSNorm → n1
        rms_norm(x, lw.rms_attn.data(), scratch_.n1.data(), D, eps);

        // (b) Q, K, V projections
        float* q = scratch_.q.data();
        float* k = scratch_.k.data();
        float* v = scratch_.v.data();
        matmul_vec(scratch_.n1.data(), lw.wq.data(), q, D, D);     // [D]  = HQ*DH
        matmul_vec(scratch_.n1.data(), lw.wk.data(), k, D, KVD);   // [KVD]
        matmul_vec(scratch_.n1.data(), lw.wv.data(), v, D, KVD);   // [KVD]

        // (b2) Per-head QK-Norm before RoPE (if enabled)
        if (cfg_.qk_norm) {
            for (uint32_t h = 0; h < HQ; ++h) {
                float* qh = q + (size_t)h * DH;
                rms_norm(qh, lw.q_norm.data(), qh, (int)DH, eps);
            }
            for (uint32_t h = 0; h < HKV; ++h) {
                float* kh = k + (size_t)h * DH;
                rms_norm(kh, lw.k_norm.data(), kh, (int)DH, eps);
            }
        }

        // (c) Dual RoPE in-place (local theta for SWA layers, global theta for full layers)
        const bool is_global = (kcache.window == 0);
        apply_rope(q, (int)HQ,  (int)DH, pos, is_global);
        apply_rope(k, (int)HKV, (int)DH, pos, is_global);

        // (d) Save K, V into cache (ring-buffer slot for SWA layers, linear slot for global)
        const size_t write_slot = (kcache.window > 0)
                                ? ((size_t)pos % (size_t)kcache.capacity)
                                : (size_t)pos;
        size_t kvo_base = write_slot * KVD;
        std::memcpy(kcache.k.data() + kvo_base, k, KVD * sizeof(float));
        std::memcpy(kcache.v.data() + kvo_base, v, KVD * sizeof(float));

        // (e) GQA causal attention (full 0..pos for global layers, [pos-W+1..pos] for SWA layers)
        const size_t p_start = (kcache.window > 0 && (size_t)pos >= (size_t)kcache.window)
                             ? ((size_t)pos - (size_t)kcache.window + 1)
                             : 0;
        const size_t n_tokens = (size_t)pos - p_start + 1;
        float* attn = scratch_.attn.data();
        for (uint32_t hq = 0; hq < HQ; ++hq) {
            uint32_t hkv = hq / (HQ / HKV);         // 0→0 1→0 2→0  3→1 ...
            float* q_head  = q  + (size_t)hq  * DH; // [DH]
            float* a_head  = attn + (size_t)hq * DH;

            // Compute scores over valid causal / sliding-window range
            float max_score = -1e30f;
            for (size_t idx = 0; idx < n_tokens; ++idx) {
                const size_t p = p_start + idx;
                const size_t j = (kcache.window > 0) ? (p % (size_t)kcache.capacity) : p;
                const float* k_head = kcache.k.data() + j * KVD + (size_t)hkv * DH;
                float dot = 0.0f;
                for (uint32_t d = 0; d < DH; ++d)
                    dot += q_head[d] * k_head[d];
                float s = dot * attn_scale;
                scratch_.scores[idx] = s;
                if (s > max_score) max_score = s;
            }

            // Softmax (numerically stable)
            float sum_exp = 0.0f;
            for (size_t idx = 0; idx < n_tokens; ++idx) {
                float e = std::exp(scratch_.scores[idx] - max_score);
                scratch_.scores[idx] = e;
                sum_exp += e;
            }
            float inv_sum = (sum_exp > 0.0f && std::isfinite(sum_exp)) ? (1.0f / sum_exp) : 0.0f;

            // Weighted sum of values
            std::memset(a_head, 0, DH * sizeof(float));
            for (size_t idx = 0; idx < n_tokens; ++idx) {
                const size_t p = p_start + idx;
                const size_t j = (kcache.window > 0) ? (p % (size_t)kcache.capacity) : p;
                const float* v_head = kcache.v.data() + j * KVD + (size_t)hkv * DH;
                float w = scratch_.scores[idx] * inv_sum;
                for (uint32_t d = 0; d < DH; ++d)
                    a_head[d] += w * v_head[d];
            }
        }

        // (f) Output projection  o = attn @ Wo
        matmul_vec(attn, lw.wo.data(), scratch_.o.data(), D, D);

        // x_mid = x + o  (residual)
        float* x_mid = scratch_.x_mid.data();
        for (uint32_t d = 0; d < D; ++d)
            x_mid[d] = x[d] + scratch_.o.data()[d];

        // (g) RMSNorm → n2
        rms_norm(x_mid, lw.rms_ffn.data(), scratch_.n2.data(), D, eps);

        // (h) SwiGLU FFN
        float* gate = scratch_.gate.data();
        float* up   = scratch_.up.data();
        float* ff   = scratch_.ff.data();
        float* down = scratch_.down.data();

        matmul_vec(scratch_.n2.data(), lw.w1.data(), gate, D, FFN);  // gate
        matmul_vec(scratch_.n2.data(), lw.w3.data(), up,   D, FFN);  // up
        swiglu(gate, up, ff, (int)FFN);                                // ff = gate * silu(up)
        matmul_vec(ff, lw.w2.data(), down, (int)FFN, D);             // down

        // (i) x = x_mid + down  (residual)
        for (uint32_t d = 0; d < D; ++d)
            x[d] = x_mid[d] + down[d];
    }

    // 3. Final RMSNorm
    rms_norm(x, final_rms_.data(), x_final_.data(), D, eps);

    // 4. Logits via weight-tied output projection  logits = x_final @ embedᵗ
    logits.resize(V);
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t v = 0; v < (int64_t)V; ++v) {
        const float* row = embed_.data() + (size_t)v * D;
        float dot = 0.0f;
        for (uint32_t d = 0; d < D; ++d)
            dot += x_final_[d] * row[d];
        logits[(size_t)v] = dot;
    }
}
