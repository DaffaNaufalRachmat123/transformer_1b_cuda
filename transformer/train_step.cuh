#pragma once
// =============================================================================
// train_step.cuh — Self-contained forward + backward for the GQA + QK-Norm
// transformer with optional per-layer activation checkpointing (`grad_ckpt`)
// and gradient accumulation (`accum_grads`). All math on GPU.
// =============================================================================
#include "cuda/cuda_tensor.h"
#include "cuda/cuda_context.h"
#include "cuda/cuda_ops.h"
#include "cuda/cuda_kernels.cuh"
#include "cuda/attn_kernels.cuh"
#include "cuda/ce_embed_kernels.cuh"
#include <vector>

namespace ts {

using cuda::CudaTensor;
using cuda::DType;

// ─── CUDA error check macro ────────────────────────────────────────────────
#define CUDA_CHK(msg) do { \
    cudaError_t _e = cudaGetLastError(); \
    if (_e != cudaSuccess) \
        printf("[CUDA-ERR] %s: %s\n", msg, cudaGetErrorString(_e)); \
} while(0)

// ─── Forward NaN debug (opt-in via -DDEBUG_FWD_NAN or runtime g_debug_fwd_count > 0) ──
#ifdef DEBUG_FWD_NAN
inline int g_debug_fwd_count = 3;
#else
inline int g_debug_fwd_count = 0;
#endif
static inline bool check_fwd_nan(const CudaTensor& t, const char* label,
                                  int layer, const char* loc) {
    if (g_debug_fwd_count <= 0) return false;
    size_t n = t.numel();
    if (n == 0 || !t.data) return false;
    unsigned int *d_nan = nullptr, *d_inf = nullptr;
    if (cudaMalloc(&d_nan, sizeof(unsigned int)) != cudaSuccess ||
        cudaMalloc(&d_inf, sizeof(unsigned int)) != cudaSuccess) {
        if (d_nan) cudaFree(d_nan);
        if (d_inf) cudaFree(d_inf);
        return false;
    }
    launch_count_nan_inf((const act_t*)t.data, d_nan, d_inf, n,
                         cuda::ctx.compute_stream);
    cuda::sync_compute();
    unsigned int h_nan = 0, h_inf = 0;
    cudaMemcpy(&h_nan, d_nan, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_inf, d_inf, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_nan); cudaFree(d_inf);
    if (h_nan > 0 || h_inf > 0) {
        printf("[FWD-NAN] L%d %s (%s): NaN=%u Inf=%u\n", layer, label, loc, h_nan, h_inf);
        g_debug_fwd_count = 0;
        return true;
    }
    // Decrement once per full forward pass (at final_rms marker layer == -2)
    if (layer == -2) g_debug_fwd_count--;
    return false;
}

struct ModelDims {
    int B, S, D, L, HQ, HKV, DH, FFN, V;
    float rope_theta        = 500000.0f;
    bool  qk_norm           = true;
    int   swa_window        = 0;        // 0 = all full causal attention (backward compat)
    int   global_attn_every = 1;        // Hybrid N:1 pattern; last layer always global
    const float* rope_cos_local = nullptr; // optional local SWA RoPE cos table (falls back to rope_cos)
    const float* rope_sin_local = nullptr; // optional local SWA RoPE sin table (falls back to rope_sin)
    const int*   doc_ids        = nullptr; // optional [B, S] int32 document IDs for intra-doc masking
    bool         doc_ids_monotonic = false; // true ONLY when every batch row of doc_ids is non-decreasing (no -1 tail)
    const int*   pos_ids        = nullptr; // optional [B, S] int32 per-token RoPE positions (reset at doc boundaries)
    int          rope_max_pos   = 0;       // optional (>0) RoPE table capacity for OOB position clamping
    bool         use_fp8        = false;   // enable FP8 cuBLASLt GEMM on the 7 hidden linear projections/layer (sm_89+)
    bool         fp8_fast_accum = false;   // CUBLASLT_MATMUL_DESC_FAST_ACCUM (false = full FP32 accum for training)

    bool is_global_layer(int l) const {
        if (swa_window <= 0 || global_attn_every <= 1) return true;
        return ((l + 1) % global_attn_every == 0) || (l + 1 == L);
    }

    int layer_window(int l) const {
        return is_global_layer(l) ? 0 : swa_window;
    }
};

// Number of tensors per layer:
//   wq, wk, wv, wo, w1, w2, w3, rms_attn, rms_ffn, q_norm, k_norm
constexpr int kLayerParams = 11;
static inline int layer_base(int l) { return 1 + l * kLayerParams; }
static inline int final_rms_index(int L) { return 1 + L * kLayerParams; }

// Per-layer saved activations for backward
struct LayerCache {
    CudaTensor rsqrt_a, normed_a;
    CudaTensor n1;          // rmsnorm output (attn)           [B,S,D]
    CudaTensor rsqrt_q, normed_q; // QK-Norm saved stats for Q [B*S,HQ] / [B,S,HQ,DH]
    CudaTensor rsqrt_k, normed_k; // QK-Norm saved stats for K [B*S,HKV] / [B,S,HKV,DH]
    CudaTensor Q, K, V;     // post-qknorm+rope Q,K, and V     [B,S,H*,DH]
    CudaTensor attn;        // attention output flat           [B*S,D]
    CudaTensor LSE;         // [B,HQ,S]
    CudaTensor rsqrt_f, normed_f;
    CudaTensor n2;          // rmsnorm output (ffn)            [B,S,D]
    CudaTensor gate, up;    // [B,S,FFN]
    CudaTensor silu;        // saved silu                      [B,S,FFN]
    CudaTensor ff;          // swiglu output                   [B,S,FFN]
};

struct FwdCache {
    bool grad_ckpt = false;
    std::vector<uint8_t>    layer_ckpt;   // optional [L]: 1=checkpointed, 0=cached (empty -> uniform `grad_ckpt`)
    std::vector<LayerCache> layers;       // populated for layers where layer_ckpt[l] == 0 (or grad_ckpt == false)
    std::vector<CudaTensor> layer_inputs; // populated for layers where layer_ckpt[l] == 1 (or grad_ckpt == true)
    CudaTensor rsqrt_final, normed_final;
    CudaTensor x_final;     // final normed hidden             [B,S,D]
};

// ─── helper: make a non-owning view with an explicit shape ──────────────────
static inline CudaTensor view_as(const CudaTensor& src, std::vector<int64_t> shape) {
    CudaTensor v;
    v.data = src.data; v.owns = false; v.dtype = src.dtype; v.nbytes = src.nbytes;
    v.ndim = (int)shape.size();
    for (int i = 0; i < 4; i++) v.shape[i] = (i < v.ndim) ? shape[i] : 1;
    return v;
}

// ─── Linear projection matmul dispatch (BF16/FP16 cuBLAS or FP8 cuBLASLt) ──
// Used ONLY for the 7 hidden linear projections per layer (wq, wk, wv, wo, w1, w2, w3).
// LM-Head, Attention, Norms, SwiGLU, CE+Z-Loss, and Optimizers stay in BF16/FP32.
static inline void linear_matmul_into(
    CudaTensor& C, const CudaTensor& A, const CudaTensor& B,
    const ModelDims& m,
    bool trans_a = false, bool trans_b = false, float beta = 0.0f,
    bool a_is_grad = false, bool b_is_grad = false)
{
    if (m.use_fp8) {
        cuda::matmul_fp8_into(C, A, B, trans_a, trans_b, beta,
                              a_is_grad, b_is_grad, m.fp8_fast_accum);
    } else {
        cuda::matmul_into(C, A, B, trans_a, trans_b, beta);
    }
}

static inline void linear_matmul_pair_into(
    CudaTensor& C0, CudaTensor& C1,
    const CudaTensor& A0, const CudaTensor& A1,
    const CudaTensor& B0, const CudaTensor& B1,
    const ModelDims& m,
    bool trans_a = false, bool trans_b = false, float beta = 0.0f,
    bool a_is_grad = false, bool b_is_grad = false)
{
    if (m.use_fp8) {
        cuda::matmul_fp8_into(C0, A0, B0, trans_a, trans_b, beta,
                              a_is_grad, b_is_grad, m.fp8_fast_accum);
        cuda::matmul_fp8_into(C1, A1, B1, trans_a, trans_b, beta,
                              a_is_grad, b_is_grad, m.fp8_fast_accum);
    } else {
        cuda::matmul_pair_into(C0, C1, A0, A1, B0, B1, trans_a, trans_b, beta);
    }
}

static inline void linear_matmul_triple_into(
    CudaTensor& C0, CudaTensor& C1, CudaTensor& C2,
    const CudaTensor& A0, const CudaTensor& A1, const CudaTensor& A2,
    const CudaTensor& B0, const CudaTensor& B1, const CudaTensor& B2,
    const ModelDims& m,
    bool trans_a = false, bool trans_b = false, float beta = 0.0f,
    bool a_is_grad = false, bool b_is_grad = false)
{
    if (m.use_fp8) {
        cuda::matmul_fp8_into(C0, A0, B0, trans_a, trans_b, beta,
                              a_is_grad, b_is_grad, m.fp8_fast_accum);
        cuda::matmul_fp8_into(C1, A1, B1, trans_a, trans_b, beta,
                              a_is_grad, b_is_grad, m.fp8_fast_accum);
        cuda::matmul_fp8_into(C2, A2, B2, trans_a, trans_b, beta,
                              a_is_grad, b_is_grad, m.fp8_fast_accum);
    } else {
        cuda::matmul_triple_into(C0, C1, C2, A0, A1, A2, B0, B1, B2, trans_a, trans_b, beta);
    }
}

// ─── Single-layer forward body (shared by checkpointed forward & backward recompute) ─
// Takes `x_inout` ([B,S,D] FP16) as the residual stream entering layer `l`.
// Populates `lc` with all activations required by `run_layer_backward`.
// When `compute_down_and_residual == true`, finishes the layer by updating
// `x_inout += ff @ W2` in-place (used during forward). When `false` (used during
// backward recompute), skips the W2 GEMM entirely (~25% less FFN recompute FLOPs!).
static inline void run_layer_body_forward(
    const std::vector<CudaTensor>& params,
    int l,
    CudaTensor& x_inout,
    const ModelDims& m,
    const float* rope_cos, const float* rope_sin,
    LayerCache& lc,
    CudaTensor& proj_tmp,
    bool compute_down_and_residual)
{
    const int B=m.B, S=m.S, D=m.D, HQ=m.HQ, HKV=m.HKV, DH=m.DH, FFN=m.FFN;
    const float attn_scale = 1.0f / sqrtf((float)DH);
    const int base = layer_base(l);

    lc.n1 = cuda::rms_norm(x_inout, params[base + 7], 1e-6f, lc.rsqrt_a, lc.normed_a);
    check_fwd_nan(lc.n1, "rms_attn", l, "n1");

    CudaTensor n1_2d = view_as(lc.n1, {(int64_t)B*S, D});
    CudaTensor Qf, Kf, Vf;
    if (HQ == HKV) {
        linear_matmul_triple_into(Qf, Kf, Vf,
                                  n1_2d, n1_2d, n1_2d,
                                  params[base+0], params[base+1], params[base+2], m);
    } else {
        linear_matmul_into(Qf, n1_2d, params[base+0], m);
        linear_matmul_pair_into(Kf, Vf, n1_2d, n1_2d, params[base+1], params[base+2], m);
    }

    if (m.qk_norm) {
        CudaTensor Q_raw = view_as(Qf, {B, S, HQ, DH});
        CudaTensor K_raw = view_as(Kf, {B, S, HKV, DH});
        lc.Q = cuda::rms_norm(Q_raw, params[base+9],  1e-6f, lc.rsqrt_q, lc.normed_q);
        lc.K = cuda::rms_norm(K_raw, params[base+10], 1e-6f, lc.rsqrt_k, lc.normed_k);
        check_fwd_nan(lc.Q, "q_norm", l, "Q");
        check_fwd_nan(lc.K, "k_norm", l, "K");
    } else {
        lc.Q = std::move(Qf); lc.Q.ndim=4; lc.Q.shape[0]=B; lc.Q.shape[1]=S; lc.Q.shape[2]=HQ; lc.Q.shape[3]=DH;
        lc.K = std::move(Kf); lc.K.ndim=4; lc.K.shape[0]=B; lc.K.shape[1]=S; lc.K.shape[2]=HKV; lc.K.shape[3]=DH;
    }
    lc.V = std::move(Vf); lc.V.ndim=4; lc.V.shape[0]=B; lc.V.shape[1]=S; lc.V.shape[2]=HKV; lc.V.shape[3]=DH;

    const bool   is_global = m.is_global_layer(l);
    const int    win_sz    = m.layer_window(l);
    const float* l_cos     = (!is_global && m.rope_cos_local) ? m.rope_cos_local : rope_cos;
    const float* l_sin     = (!is_global && m.rope_sin_local) ? m.rope_sin_local : rope_sin;

    cuda::rope_inplace(lc.Q, HQ, DH, 0, l_cos, l_sin, m.pos_ids, m.rope_max_pos);
    cuda::rope_inplace(lc.K, HKV, DH, 0, l_cos, l_sin, m.pos_ids, m.rope_max_pos);

    CudaTensor attn4({B, S, HQ, DH}, cuda::kActDType);
    lc.LSE = CudaTensor({B, HQ, S}, DType::F32);
    launch_gqa_attn_fwd((const act_t*)lc.Q.data, (const act_t*)lc.K.data, (const act_t*)lc.V.data,
                        (act_t*)attn4.data, (float*)lc.LSE.data,
                        B, S, HQ, HKV, DH, attn_scale, cuda::ctx.compute_stream,
                        win_sz, m.doc_ids, false, m.doc_ids_monotonic);
    if (l == 0) CUDA_CHK("attn_fwd");
    lc.attn = std::move(attn4);
    lc.attn.ndim=2; lc.attn.shape[0]=(int64_t)B*S; lc.attn.shape[1]=D; lc.attn.shape[2]=1; lc.attn.shape[3]=1;

    linear_matmul_into(proj_tmp, lc.attn, params[base+3], m, false, false, 0.0f);
    check_fwd_nan(proj_tmp, "attn_out", l, "o");

    // Fused Residual 1 + FFN RMSNorm: x_inout = x_inout + o; lc.n2 = rms_norm(x_inout, rms_ffn)
    CudaTensor o_3d = view_as(proj_tmp, {B, S, D});
    lc.n2 = cuda::fused_add_rms_norm(x_inout, o_3d, params[base+8], 1e-6f, lc.rsqrt_f, lc.normed_f);
    check_fwd_nan(lc.n2, "rms_ffn", l, "n2");

    // SwiGLU FFN gate + up + activation
    // CONVENTION (must stay in sync with transformer.cpp & convert_to_gguf.py):
    //   gate = n2 @ W1 (linear branch -> GGUF ffn_up)
    //   up   = n2 @ W3 (SiLU branch   -> GGUF ffn_gate)
    //   ff   = gate * silu(up)
    CudaTensor n2_2d = view_as(lc.n2, {(int64_t)B*S, D});
    CudaTensor gate, up;
    linear_matmul_pair_into(gate, up, n2_2d, n2_2d, params[base+4], params[base+6], m);
    lc.gate = std::move(gate); lc.gate.ndim=3; lc.gate.shape[0]=B; lc.gate.shape[1]=S; lc.gate.shape[2]=FFN;
    lc.up   = std::move(up);   lc.up.ndim=3;   lc.up.shape[0]=B;   lc.up.shape[1]=S;   lc.up.shape[2]=FFN;

    lc.ff = cuda::swiglu(lc.gate, lc.up, lc.silu);
    check_fwd_nan(lc.ff, "swiglu", l, "ff");

    if (compute_down_and_residual) {
        CudaTensor ff_2d = view_as(lc.ff, {(int64_t)B*S, FFN});
        linear_matmul_into(proj_tmp, ff_2d, params[base+5], m, false, false, 0.0f);
        elementwise_add_fp16((const act_t*)x_inout.data, (const act_t*)proj_tmp.data,
                             (act_t*)x_inout.data, x_inout.numel(), cuda::ctx.compute_stream);
    }
}

// ─── Forward ────────────────────────────────────────────────────────────────
// params order per layer (base=1+l*11):
//   0:wq, 1:wk, 2:wv, 3:wo, 4:w1, 5:w2, 6:w3, 7:rms_attn, 8:rms_ffn, 9:q_norm, 10:k_norm
// params[0] = embed [V,D]; params[1+L*11] = final_rms [D]
// When `grad_ckpt == true`, only the residual input [B,S,D] to each layer is saved
// in `cache.layer_inputs`; all per-layer intermediate activations are reclaimed via
// `ArenaScope` immediately after each layer and recomputed during `backward()`.
static inline CudaTensor forward(
    const std::vector<CudaTensor>& params,
    const CudaTensor& d_tokens,
    const ModelDims& m,
    const float* rope_cos, const float* rope_sin,
    FwdCache& cache,
    bool grad_ckpt = false,
    const std::vector<uint8_t>* layer_ckpt_mask = nullptr)
{
    int B=m.B,S=m.S,D=m.D,HQ=m.HQ,HKV=m.HKV,DH=m.DH,FFN=m.FFN;
    float attn_scale = 1.0f / sqrtf((float)DH);

    // Running residual stream directly from embedding gather (zero D2D copy)
    CudaTensor x = cuda::embedding_forward(params[0], d_tokens); // [B,S,D]
    CUDA_CHK("embed_fwd");
    check_fwd_nan(x, "embed", -1, "embed_out");

    // Normalize optional per-layer checkpoint mask: all-0 -> fused un-checkpointed path,
    // all-1 -> full-checkpointed path, mixed -> selective per-layer path.
    bool use_mixed_ckpt = false;
    if (layer_ckpt_mask && (int)layer_ckpt_mask->size() == m.L && m.L > 0) {
        int n_ckpt = 0;
        for (int l = 0; l < m.L; l++) if ((*layer_ckpt_mask)[(size_t)l] != 0) n_ckpt++;
        if (n_ckpt == 0) {
            grad_ckpt = false;
        } else if (n_ckpt == m.L) {
            grad_ckpt = true;
        } else {
            grad_ckpt = true;
            use_mixed_ckpt = true;
        }
    }

    cache.grad_ckpt = grad_ckpt;
    cache.layer_ckpt.clear();

    if (use_mixed_ckpt) {
        cache.layer_ckpt = *layer_ckpt_mask;
        cache.layers.clear();
        cache.layers.resize(m.L);
        cache.layer_inputs.clear();
        cache.layer_inputs.resize(m.L);
        CudaTensor proj_tmp({(int64_t)B*S, D}, cuda::kActDType);
        for (int l = 0; l < m.L; l++) {
            if (cache.layer_ckpt[(size_t)l] != 0) {
                // Checkpointed layer: persist ONLY layer input residual outside ArenaScope
                cache.layer_inputs[l] = CudaTensor({B, S, D}, cuda::kActDType);
                cudaMemcpyAsync(cache.layer_inputs[l].data, x.data, x.nbytes,
                                cudaMemcpyDeviceToDevice, cuda::ctx.compute_stream);
                {
                    cuda::ArenaScope layer_scope;
                    LayerCache lc_tmp;
                    run_layer_body_forward(params, l, x, m, rope_cos, rope_sin,
                                           lc_tmp, proj_tmp, /*compute_down_and_residual=*/true);
                }
            } else {
                // Cached layer: retain activations in cache.layers[l] (zero recompute in backward!)
                run_layer_body_forward(params, l, x, m, rope_cos, rope_sin,
                                       cache.layers[l], proj_tmp, /*compute_down_and_residual=*/true);
            }
        }
        cache.x_final = cuda::rms_norm(x, params[final_rms_index(m.L)], 1e-6f,
                                       cache.rsqrt_final, cache.normed_final);
        check_fwd_nan(cache.x_final, "final_rms", -2, "x_final");
        return view_as(cache.x_final, {(int64_t)B*S, D});
    }

    if (grad_ckpt) {
        cache.layers.clear();
        cache.layer_inputs.resize(m.L);
        CudaTensor proj_tmp;
        if (m.L > 0) {
            proj_tmp = CudaTensor({(int64_t)B*S, D}, cuda::kActDType);
        }
        for (int l = 0; l < m.L; l++) {
            // Persist ONLY the layer input residual stream outside the per-layer ArenaScope
            cache.layer_inputs[l] = CudaTensor({B, S, D}, cuda::kActDType);
            cudaMemcpyAsync(cache.layer_inputs[l].data, x.data, x.nbytes,
                            cudaMemcpyDeviceToDevice, cuda::ctx.compute_stream);
            {
                cuda::ArenaScope layer_scope;
                LayerCache lc_tmp;
                run_layer_body_forward(params, l, x, m, rope_cos, rope_sin,
                                       lc_tmp, proj_tmp, /*compute_down_and_residual=*/true);
            }
        }
        cache.x_final = cuda::rms_norm(x, params[final_rms_index(m.L)], 1e-6f,
                                       cache.rsqrt_final, cache.normed_final);
        check_fwd_nan(cache.x_final, "final_rms", -2, "x_final");
        return view_as(cache.x_final, {(int64_t)B*S, D});
    }

    cache.layer_inputs.clear();
    cache.layers.resize(m.L);
    CudaTensor proj_tmp; // Reusable [B*S, D] scratch for per-layer `o` and `down` projections
    if (m.L > 0) {
        proj_tmp = CudaTensor({(int64_t)B*S, D}, cuda::kActDType);
        cache.layers[0].n1 = cuda::rms_norm(x, params[layer_base(0) + 7], 1e-6f,
                                            cache.layers[0].rsqrt_a, cache.layers[0].normed_a);
        check_fwd_nan(cache.layers[0].n1, "rms_attn", 0, "n1");
    }

    for (int l = 0; l < m.L; l++) {
        int base = layer_base(l);
        LayerCache& lc = cache.layers[l];

        // --- attention (lc.n1 was computed above for l==0 or fused at end of l-1) ---
        CudaTensor n1_2d = view_as(lc.n1, {(int64_t)B*S, D});
        CudaTensor Qf, Kf, Vf;
        if (HQ == HKV) {
            linear_matmul_triple_into(Qf, Kf, Vf,
                                      n1_2d, n1_2d, n1_2d,
                                      params[base+0], params[base+1], params[base+2], m);
        } else {
            linear_matmul_into(Qf, n1_2d, params[base+0], m);                                    // [B*S, D]
            linear_matmul_pair_into(Kf, Vf, n1_2d, n1_2d, params[base+1], params[base+2], m);    // 2x [B*S, HKV*DH]
        }

        // Apply per-head QK-Norm (RMSNorm over DH with shared [DH] gain) before RoPE
        if (m.qk_norm) {
            CudaTensor Q_raw = view_as(Qf, {B, S, HQ, DH});
            CudaTensor K_raw = view_as(Kf, {B, S, HKV, DH});
            lc.Q = cuda::rms_norm(Q_raw, params[base+9],  1e-6f, lc.rsqrt_q, lc.normed_q);
            lc.K = cuda::rms_norm(K_raw, params[base+10], 1e-6f, lc.rsqrt_k, lc.normed_k);
            check_fwd_nan(lc.Q, "q_norm", l, "Q");
            check_fwd_nan(lc.K, "k_norm", l, "K");
        } else {
            lc.Q = std::move(Qf); lc.Q.ndim=4; lc.Q.shape[0]=B; lc.Q.shape[1]=S; lc.Q.shape[2]=HQ; lc.Q.shape[3]=DH;
            lc.K = std::move(Kf); lc.K.ndim=4; lc.K.shape[0]=B; lc.K.shape[1]=S; lc.K.shape[2]=HKV; lc.K.shape[3]=DH;
        }
        lc.V = std::move(Vf); lc.V.ndim=4; lc.V.shape[0]=B; lc.V.shape[1]=S; lc.V.shape[2]=HKV; lc.V.shape[3]=DH;

        const bool   is_global = m.is_global_layer(l);
        const int    win_sz    = m.layer_window(l);
        const float* l_cos     = (!is_global && m.rope_cos_local) ? m.rope_cos_local : rope_cos;
        const float* l_sin     = (!is_global && m.rope_sin_local) ? m.rope_sin_local : rope_sin;

        cuda::rope_inplace(lc.Q, HQ, DH, 0, l_cos, l_sin, m.pos_ids, m.rope_max_pos);
        cuda::rope_inplace(lc.K, HKV, DH, 0, l_cos, l_sin, m.pos_ids, m.rope_max_pos);

        // attention forward (global full causal or local SWA + optional intra-doc mask)
        CudaTensor attn4({B,S,HQ,DH}, cuda::kActDType);
        lc.LSE = CudaTensor({B,HQ,S}, DType::F32);
        launch_gqa_attn_fwd((const act_t*)lc.Q.data,(const act_t*)lc.K.data,(const act_t*)lc.V.data,
                            (act_t*)attn4.data,(float*)lc.LSE.data,
                            B,S,HQ,HKV,DH,attn_scale,cuda::ctx.compute_stream,
                            win_sz, m.doc_ids, false, m.doc_ids_monotonic);
        if (l == 0) CUDA_CHK("attn_fwd");
        lc.attn = std::move(attn4); lc.attn.ndim=2; lc.attn.shape[0]=B*S; lc.attn.shape[1]=D; lc.attn.shape[2]=1; lc.attn.shape[3]=1;

        linear_matmul_into(proj_tmp, lc.attn, params[base+3], m, false, false, 0.0f); // o: [B*S, D]
        check_fwd_nan(proj_tmp, "attn_out", l, "o");

        // Fused Residual 1 + FFN RMSNorm: x = x + o; lc.n2 = rms_norm(x, rms_ffn)
        CudaTensor o_3d = view_as(proj_tmp, {B, S, D});
        lc.n2 = cuda::fused_add_rms_norm(x, o_3d, params[base+8], 1e-6f, lc.rsqrt_f, lc.normed_f);
        check_fwd_nan(lc.n2, "rms_ffn", l, "n2");

        // --- ffn ---
        // SwiGLU convention: gate = n2 @ W1 (linear -> GGUF ffn_up), up = n2 @ W3 (SiLU -> GGUF ffn_gate)
        CudaTensor n2_2d = view_as(lc.n2, {(int64_t)B*S, D});
        CudaTensor gate, up;
        linear_matmul_pair_into(gate, up, n2_2d, n2_2d, params[base+4], params[base+6], m); // 2x [B*S, FFN]
        lc.gate = std::move(gate); lc.gate.ndim=3; lc.gate.shape[0]=B; lc.gate.shape[1]=S; lc.gate.shape[2]=FFN;
        lc.up   = std::move(up);   lc.up.ndim=3;   lc.up.shape[0]=B;   lc.up.shape[1]=S;   lc.up.shape[2]=FFN;

        lc.ff = cuda::swiglu(lc.gate, lc.up, lc.silu);        // [B,S,FFN]
        check_fwd_nan(lc.ff, "swiglu", l, "ff");
        CudaTensor ff_2d = view_as(lc.ff, {(int64_t)B*S, FFN});
        linear_matmul_into(proj_tmp, ff_2d, params[base+5], m, false, false, 0.0f);   // down: [B*S, D]

        // Fused Residual 2 + Next Layer Attention RMSNorm (or Final RMSNorm on last layer)
        CudaTensor down_3d = view_as(proj_tmp, {B, S, D});
        if (l + 1 < m.L) {
            int next_base = layer_base(l + 1);
            LayerCache& next_lc = cache.layers[l + 1];
            next_lc.n1 = cuda::fused_add_rms_norm(x, down_3d, params[next_base + 7], 1e-6f,
                                                  next_lc.rsqrt_a, next_lc.normed_a);
            check_fwd_nan(next_lc.n1, "rms_attn", l + 1, "n1");
        } else {
            cache.x_final = cuda::fused_add_rms_norm(x, down_3d, params[final_rms_index(m.L)], 1e-6f,
                                                     cache.rsqrt_final, cache.normed_final);
            check_fwd_nan(cache.x_final, "final_rms", -2, "x_final");
        }
    }

    if (m.L == 0) {
        cache.x_final = cuda::rms_norm(x, params[1], 1e-6f, cache.rsqrt_final, cache.normed_final);
        check_fwd_nan(cache.x_final, "final_rms", -2, "x_final");
    }
    // return a non-owning view; cache retains ownership (needed for weight-tie grad)
    return view_as(cache.x_final, {(int64_t)B*S, D});
}

// ─── Backward ───────────────────────────────────────────────────────────────
// grads layout mirrors params. dx_final = gradient wrt final normed hidden.
struct Grads {
    CudaTensor d_embed;      // [V,D] FP16
    CudaTensor d_final_rms;  // [D] FP16
    struct LG { CudaTensor dwq,dwk,dwv,dwo,dw1,dw2,dw3,drms_attn,drms_ffn,dq_norm,dk_norm; };
    std::vector<LG> layers;
    CudaTensor embed_accum;  // [V,D] FP32 scratch
};

// Build flat 1-to-1 gradient pointer & weight-decay multiplier arrays matching `params` order:
//   [0]=embed(1), [1+l*11 + 0..6]=wq..w3(1), [1+l*11 + 7..10]=rms_attn/ffn/q_norm/k_norm(0), [1+L*11]=final_rms(0)
static inline void build_param_grad_table(
    int n_layers, Grads& g,
    std::vector<CudaTensor*>& out_grads,
    std::vector<float>&       out_wd_mults)
{
    const size_t total = 1 + (size_t)n_layers * kLayerParams + 1;
    out_grads.clear();    out_grads.reserve(total);
    out_wd_mults.clear(); out_wd_mults.reserve(total);

    out_grads.push_back(&g.d_embed);
    out_wd_mults.push_back(1.0f);

    for (int l = 0; l < n_layers; l++) {
        auto& lg = g.layers[l];
        out_grads.push_back(&lg.dwq);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.dwk);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.dwv);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.dwo);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.dw1);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.dw2);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.dw3);       out_wd_mults.push_back(1.0f);
        out_grads.push_back(&lg.drms_attn); out_wd_mults.push_back(0.0f);
        out_grads.push_back(&lg.drms_ffn);  out_wd_mults.push_back(0.0f);
        out_grads.push_back(&lg.dq_norm);   out_wd_mults.push_back(0.0f);
        out_grads.push_back(&lg.dk_norm);   out_wd_mults.push_back(0.0f);
    }

    out_grads.push_back(&g.d_final_rms);
    out_wd_mults.push_back(0.0f);
}

static inline void run_layer_backward(
    const std::vector<CudaTensor>& params,
    int l,
    LayerCache& lc,
    Grads::LG& lg,
    CudaTensor& dx,
    CudaTensor& d_ff,
    CudaTensor& d_gate,
    CudaTensor& d_up,
    CudaTensor& dn_buf,
    CudaTensor& dQ,
    CudaTensor& dK,
    CudaTensor& dV,
    CudaTensor& dQ_pre,
    CudaTensor& dK_pre,
    const ModelDims& m,
    float attn_scale,
    const float* rope_cos, const float* rope_sin,
    float grad_beta,
    bool accum_grads)
{
    const int B=m.B, S=m.S, D=m.D, HQ=m.HQ, HKV=m.HKV, DH=m.DH, FFN=m.FFN;
    const int base = layer_base(l);

    // dx currently = grad wrt output of layer l (== x_mid + down) -> d_xmid = dx, d_down = dx
    // down = ff @ W2  → dW2 = ff^T @ dx ; d_ff = dx @ W2^T (dx is read-only here!)
    CudaTensor ff_2d = view_as(lc.ff, {(int64_t)B*S, FFN});
    linear_matmul_into(lg.dw2, ff_2d, dx, m, true, false, grad_beta, false, true);     // [FFN, D] E4M3 x E5M2
    linear_matmul_into(d_ff,   dx, params[base+5], m, false, true, 0.0f, true, false); // [B*S, FFN] E5M2 x E4M3

    // swiglu backward
    CudaTensor d_ff3 = view_as(d_ff, {B, S, FFN});
    cuda::swiglu_backward(d_ff3, lc.gate, lc.up, lc.silu, d_gate, d_up);

    // gate = n2 @ W1 ; up = n2 @ W3
    // Fused (dw1, dw3) + beta=1.0f TensorOp accumulate for dn2 = d_gate @ W1^T + d_up @ W3^T
    CudaTensor n2_2d    = view_as(lc.n2,  {(int64_t)B*S, D});
    CudaTensor dgate_2d = view_as(d_gate, {(int64_t)B*S, FFN});
    CudaTensor dup_2d   = view_as(d_up,   {(int64_t)B*S, FFN});
    linear_matmul_pair_into(lg.dw1, lg.dw3, n2_2d, n2_2d, dgate_2d, dup_2d, m, true, false, grad_beta, false, true);
    linear_matmul_into(dn_buf, dgate_2d, params[base+4], m, false, true, 0.0f, true, false); // dn2 = d_gate @ W1^T
    linear_matmul_into(dn_buf, dup_2d,   params[base+6], m, false, true, 1.0f, true, false); // dn2 += d_up @ W3^T

    // Fused rmsnorm(ffn) backward + residual accumulation directly into dx (dx += d_xmid_from_norm)
    CudaTensor dn2_3 = view_as(dn_buf, {B, S, D});
    CudaTensor dx3_f = view_as(dx,     {B, S, D});
    cuda::rms_norm_backward_add(dn2_3, params[base+8], lc.rsqrt_f, lc.normed_f,
                                dx3_f, lg.drms_ffn, 1e-6f, accum_grads);

    // now dx is grad wrt x_mid (== x_in + o) -> d_x_in = dx, d_o = dx (read-only in Wo GEMMs)
    linear_matmul_into(lg.dwo, lc.attn, dx, m, true, false, grad_beta, false, true);         // [D, D] E4M3 x E5M2
    linear_matmul_into(dn_buf, dx, params[base+3], m, false, true, 0.0f, true, false);       // d_attn: [B*S, D] E5M2 x E4M3
    CudaTensor d_attn4 = view_as(dn_buf, {B, S, HQ, DH});

    // Tiled Tensor-Core FlashAttention-2 GQA backward directly into FP16 (dQ, dK, dV)
    const bool   is_global = m.is_global_layer(l);
    const int    win_sz    = m.layer_window(l);
    const float* l_cos     = (!is_global && m.rope_cos_local) ? m.rope_cos_local : rope_cos;
    const float* l_sin     = (!is_global && m.rope_sin_local) ? m.rope_sin_local : rope_sin;
    launch_gqa_attn_bwd_fp16(
        (const act_t*)lc.Q.data, (const act_t*)lc.K.data, (const act_t*)lc.V.data,
        (const act_t*)lc.attn.data, (const act_t*)d_attn4.data, (const float*)lc.LSE.data,
        (act_t*)dQ.data, (act_t*)dK.data, (act_t*)dV.data,
        B, S, HQ, HKV, DH, attn_scale, cuda::ctx.compute_stream,
        win_sz, m.doc_ids, false, m.doc_ids_monotonic);

    // rope backward on dQ,dK (rotation applied to gradient, with layer theta + optional pos_ids)
    cuda::rope_backward_inplace(dQ, HQ, DH, 0, l_cos, l_sin, m.pos_ids, m.rope_max_pos);
    cuda::rope_backward_inplace(dK, HKV, DH, 0, l_cos, l_sin, m.pos_ids, m.rope_max_pos);

    // QK-Norm backward (if enabled) before Wq/Wk projections
    CudaTensor dQ_2d, dK_2d;
    if (m.qk_norm) {
        cuda::rms_norm_backward(dQ, params[base+9],  lc.rsqrt_q, lc.normed_q,
                                dQ_pre, lg.dq_norm, 1e-6f, accum_grads);
        cuda::rms_norm_backward(dK, params[base+10], lc.rsqrt_k, lc.normed_k,
                                dK_pre, lg.dk_norm, 1e-6f, accum_grads);
        dQ_2d = view_as(dQ_pre, {(int64_t)B*S, HQ*DH});
        dK_2d = view_as(dK_pre, {(int64_t)B*S, HKV*DH});
    } else {
        if (!accum_grads) {
            lg.dq_norm.fill_zero(cuda::ctx.compute_stream);
            lg.dk_norm.fill_zero(cuda::ctx.compute_stream);
        }
        dQ_2d = view_as(dQ, {(int64_t)B*S, HQ*DH});
        dK_2d = view_as(dK, {(int64_t)B*S, HKV*DH});
    }

    // Q = n1 @ Wq etc → dWq = n1^T @ dQ ; dn1 = dQ @ Wq^T + dK @ Wk^T + dV @ Wv^T
    CudaTensor n1_2d = view_as(lc.n1, {(int64_t)B*S, D});
    CudaTensor dV_2d = view_as(dV,    {(int64_t)B*S, HKV*DH});
    if (HQ == HKV) {
        linear_matmul_triple_into(lg.dwq, lg.dwk, lg.dwv,
                                  n1_2d, n1_2d, n1_2d,
                                  dQ_2d, dK_2d, dV_2d, m, true, false, grad_beta, false, true);
    } else {
        linear_matmul_into(lg.dwq, n1_2d, dQ_2d, m, true, false, grad_beta, false, true);
        linear_matmul_pair_into(lg.dwk, lg.dwv, n1_2d, n1_2d, dK_2d, dV_2d, m, true, false, grad_beta, false, true);
    }
    linear_matmul_into(dn_buf, dQ_2d, params[base+0], m, false, true, 0.0f, true, false); // dn1 = dQ @ Wq^T
    linear_matmul_into(dn_buf, dK_2d, params[base+1], m, false, true, 1.0f, true, false); // dn1 += dK @ Wk^T
    linear_matmul_into(dn_buf, dV_2d, params[base+2], m, false, true, 1.0f, true, false); // dn1 += dV @ Wv^T

    // Fused rmsnorm(attn) backward + residual accumulation directly into dx (dx += d_x_from_norm)
    CudaTensor dn1_3 = view_as(dn_buf, {B, S, D});
    CudaTensor dx3_a = view_as(dx,     {B, S, D});
    cuda::rms_norm_backward_add(dn1_3, params[base+7], lc.rsqrt_a, lc.normed_a,
                                dx3_a, lg.drms_attn, 1e-6f, accum_grads);
}

static inline void backward(
    const std::vector<CudaTensor>& params,
    const CudaTensor& d_tokens,
    const CudaTensor& x_final_hidden, // hidden going into final rmsnorm (== residual stream after last layer)
    const CudaTensor& dx_final,       // grad wrt final rmsnorm output [B*S,D]
    const ModelDims& m,
    const float* rope_cos, const float* rope_sin,
    FwdCache& cache,
    Grads& g,
    bool accum_grads = false,
    bool finalize_embed = true)
{
    (void)x_final_hidden;
    int B=m.B,S=m.S,D=m.D,HQ=m.HQ,HKV=m.HKV,DH=m.DH,FFN=m.FFN,V=m.V;
    float attn_scale = 1.0f / sqrtf((float)DH);
    const float grad_beta = accum_grads ? 1.0f : 0.0f;

    // final rmsnorm backward
    CudaTensor dx({(int64_t)B*S, D}, cuda::kActDType);
    {
        CudaTensor dxf3 = view_as(dx_final, {B,S,D});
        CudaTensor dx3  = view_as(dx, {B,S,D});
        cuda::rms_norm_backward(dxf3, params[final_rms_index(m.L)],
                                cache.rsqrt_final, cache.normed_final,
                                dx3, g.d_final_rms, 1e-6f, accum_grads);
    }

    // Pre-allocate reusable per-layer backward scratch buffers once across all L layers
    if (m.L > 0) {
        CudaTensor d_ff({(int64_t)B*S, FFN}, cuda::kActDType);
        CudaTensor d_gate({B, S, FFN}, cuda::kActDType);
        CudaTensor d_up({B, S, FFN}, cuda::kActDType);
        CudaTensor dn_buf({(int64_t)B*S, D}, cuda::kActDType); // reused for proj_tmp (recompute), dn2, d_attn, and dn1
        CudaTensor dQ({B, S, HQ, DH}, cuda::kActDType);
        CudaTensor dK({B, S, HKV, DH}, cuda::kActDType);
        CudaTensor dV({B, S, HKV, DH}, cuda::kActDType);
        CudaTensor dQ_pre, dK_pre;
        if (m.qk_norm) {
            dQ_pre = CudaTensor({B, S, HQ, DH}, cuda::kActDType);
            dK_pre = CudaTensor({B, S, HKV, DH}, cuda::kActDType);
        }

        // iterate layers in reverse
        for (int l = m.L-1; l >= 0; l--) {
            Grads::LG& lg = g.layers[l];
            const bool is_ckpt = (l < (int)cache.layer_ckpt.size())
                               ? (cache.layer_ckpt[(size_t)l] != 0)
                               : cache.grad_ckpt;
            if (is_ckpt) {
                cuda::ArenaScope recompute_scope;
                CudaTensor x_recomp({B, S, D}, cuda::kActDType);
                cudaMemcpyAsync(x_recomp.data, cache.layer_inputs[l].data, x_recomp.nbytes,
                                cudaMemcpyDeviceToDevice, cuda::ctx.compute_stream);
                LayerCache lc_recomp;
                run_layer_body_forward(params, l, x_recomp, m, rope_cos, rope_sin,
                                       lc_recomp, dn_buf, /*compute_down_and_residual=*/false);
                run_layer_backward(params, l, lc_recomp, lg, dx, d_ff, d_gate, d_up,
                                   dn_buf, dQ, dK, dV, dQ_pre, dK_pre, m, attn_scale,
                                   rope_cos, rope_sin, grad_beta, accum_grads);
            } else {
                run_layer_backward(params, l, cache.layers[l], lg, dx, d_ff, d_gate, d_up,
                                   dn_buf, dQ, dK, dV, dQ_pre, dK_pre, m, attn_scale,
                                   rope_cos, rope_sin, grad_beta, accum_grads);
            }
        }
    }

    // embedding backward: dx (== grad wrt embed_out) scatter-add into accum.
    // NOTE: caller must have already seeded/accumulated g.embed_accum with the
    // weight-tied output-projection gradient (d_logits^T @ x_final) BEFORE calling backward().
    launch_embed_scatter_add((const act_t*)dx.data,(const int*)d_tokens.data,
                             (float*)g.embed_accum.data, B*S, D, V, cuda::ctx.compute_stream);
    if (finalize_embed) {
        launch_f32_to_f16((float*)g.embed_accum.data,(act_t*)g.d_embed.data,
                          (size_t)V*D, cuda::ctx.compute_stream);
    }
}

} // namespace ts
