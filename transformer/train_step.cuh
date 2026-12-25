#pragma once
// =============================================================================
// train_step.cuh — Correct, self-contained forward + backward for the 100M
// GQA transformer. Stores all activations (no recompute). All math on GPU.
//
// This replaces the broken cuda_autograd stubs (flash_attention / training_backward).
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

// ─── Forward NaN debug (active for first N steps) ───────────────────────────
static int g_debug_fwd_count = 3;
static inline bool check_fwd_nan(const CudaTensor& t, const char* label,
                                  int layer, const char* loc) {
    if (g_debug_fwd_count <= 0) return false;
    size_t n = t.numel();
    if (n == 0) return false;
    unsigned int *d_nan = nullptr, *d_inf = nullptr;
    cudaMalloc(&d_nan, sizeof(unsigned int));
    cudaMalloc(&d_inf, sizeof(unsigned int));
    launch_count_nan_inf((const __half*)t.data, d_nan, d_inf, n,
                         cuda::ctx.compute_stream);
    cuda::sync_compute();
    unsigned int h_nan, h_inf;
    cudaMemcpy(&h_nan, d_nan, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_inf, d_inf, sizeof(unsigned int), cudaMemcpyDeviceToHost);
    cudaFree(d_nan); cudaFree(d_inf);
    if (h_nan > 0 || h_inf > 0) {
        printf("[FWD-NAN] L%d %s: NaN=%u Inf=%u\n", layer, loc, h_nan, h_inf);
        g_debug_fwd_count = 0;
        return true;
    }
    if (layer < 0) g_debug_fwd_count--;
    return false;
}

struct ModelDims {
    int B, S, D, L, HQ, HKV, DH, FFN, V;
    float rope_theta;
    bool qk_norm = true;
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
    std::vector<LayerCache> layers;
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

// ─── Forward ────────────────────────────────────────────────────────────────
// params order per layer (base=1+l*11):
//   0:wq, 1:wk, 2:wv, 3:wo, 4:w1, 5:w2, 6:w3, 7:rms_attn, 8:rms_ffn, 9:q_norm, 10:k_norm
// params[0] = embed [V,D]; params[1+L*11] = final_rms [D]
static inline CudaTensor forward(
    const std::vector<CudaTensor>& params,
    const CudaTensor& d_tokens,
    const ModelDims& m,
    const float* rope_cos, const float* rope_sin,
    FwdCache& cache)
{
    int B=m.B,S=m.S,D=m.D,HQ=m.HQ,HKV=m.HKV,DH=m.DH,FFN=m.FFN;
    float attn_scale = 1.0f / sqrtf((float)DH);

    // Running residual stream directly from embedding gather (zero D2D copy)
    CudaTensor x = cuda::embedding_forward(params[0], d_tokens); // [B,S,D]
    CUDA_CHK("embed_fwd");
    check_fwd_nan(x, "embed", -1, "embed_out");

    cache.layers.resize(m.L);
    CudaTensor proj_tmp; // Reusable [B*S, D] scratch for per-layer `o` and `down` projections
    if (m.L > 0) {
        proj_tmp = CudaTensor({(int64_t)B*S, D}, DType::FP16);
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
            cuda::matmul_triple_into(Qf, Kf, Vf,
                                     n1_2d, n1_2d, n1_2d,
                                     params[base+0], params[base+1], params[base+2]);
        } else {
            cuda::matmul_into(Qf, n1_2d, params[base+0]);                                    // [B*S, D]
            cuda::matmul_pair_into(Kf, Vf, n1_2d, n1_2d, params[base+1], params[base+2]);    // 2x [B*S, HKV*DH]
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

        cuda::rope_inplace(lc.Q, HQ, DH, 0, rope_cos, rope_sin);
        cuda::rope_inplace(lc.K, HKV, DH, 0, rope_cos, rope_sin);

        // attention forward
        CudaTensor attn4({B,S,HQ,DH}, DType::FP16);
        lc.LSE = CudaTensor({B,HQ,S}, DType::F32);
        launch_gqa_attn_fwd((const __half*)lc.Q.data,(const __half*)lc.K.data,(const __half*)lc.V.data,
                            (__half*)attn4.data,(float*)lc.LSE.data,
                            B,S,HQ,HKV,DH,attn_scale,cuda::ctx.compute_stream);
        if (l == 0) CUDA_CHK("attn_fwd");
        lc.attn = std::move(attn4); lc.attn.ndim=2; lc.attn.shape[0]=B*S; lc.attn.shape[1]=D; lc.attn.shape[2]=1; lc.attn.shape[3]=1;

        cuda::matmul_into(proj_tmp, lc.attn, params[base+3], false, false, 0.0f); // o: [B*S, D]
        check_fwd_nan(proj_tmp, "attn_out", l, "o");

        // Fused Residual 1 + FFN RMSNorm: x = x + o; lc.n2 = rms_norm(x, rms_ffn)
        CudaTensor o_3d = view_as(proj_tmp, {B, S, D});
        lc.n2 = cuda::fused_add_rms_norm(x, o_3d, params[base+8], 1e-6f, lc.rsqrt_f, lc.normed_f);
        check_fwd_nan(lc.n2, "rms_ffn", l, "n2");

        // --- ffn ---
        CudaTensor n2_2d = view_as(lc.n2, {(int64_t)B*S, D});
        CudaTensor gate, up;
        cuda::matmul_pair_into(gate, up, n2_2d, n2_2d, params[base+4], params[base+6]); // 2x [B*S, FFN]
        lc.gate = std::move(gate); lc.gate.ndim=3; lc.gate.shape[0]=B; lc.gate.shape[1]=S; lc.gate.shape[2]=FFN;
        lc.up   = std::move(up);   lc.up.ndim=3;   lc.up.shape[0]=B;   lc.up.shape[1]=S;   lc.up.shape[2]=FFN;

        lc.ff = cuda::swiglu(lc.gate, lc.up, lc.silu);        // [B,S,FFN]
        check_fwd_nan(lc.ff, "swiglu", l, "ff");
        CudaTensor ff_2d = view_as(lc.ff, {(int64_t)B*S, FFN});
        cuda::matmul_into(proj_tmp, ff_2d, params[base+5], false, false, 0.0f);   // down: [B*S, D]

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

static inline void backward(
    const std::vector<CudaTensor>& params,
    const CudaTensor& d_tokens,
    const CudaTensor& x_final_hidden, // hidden going into final rmsnorm (== residual stream after last layer)
    const CudaTensor& dx_final,       // grad wrt final rmsnorm output [B*S,D]
    const ModelDims& m,
    const float* rope_cos, const float* rope_sin,
    FwdCache& cache,
    Grads& g)
{
    (void)x_final_hidden;
    int B=m.B,S=m.S,D=m.D,HQ=m.HQ,HKV=m.HKV,DH=m.DH,FFN=m.FFN,V=m.V;
    float attn_scale = 1.0f / sqrtf((float)DH);

    // final rmsnorm backward
    CudaTensor dx({(int64_t)B*S, D}, DType::FP16);
    {
        CudaTensor dxf3 = view_as(dx_final, {B,S,D});
        CudaTensor dx3  = view_as(dx, {B,S,D});
        cuda::rms_norm_backward(dxf3, params[final_rms_index(m.L)],
                                cache.rsqrt_final, cache.normed_final,
                                dx3, g.d_final_rms, 1e-6f);
    }

    // Pre-allocate reusable per-layer backward scratch buffers once across all L layers
    if (m.L > 0) {
        CudaTensor d_ff({(int64_t)B*S, FFN}, DType::FP16);
        CudaTensor d_gate({B, S, FFN}, DType::FP16);
        CudaTensor d_up({B, S, FFN}, DType::FP16);
        CudaTensor dn_buf({(int64_t)B*S, D}, DType::FP16); // reused for dn2, d_attn, and dn1
        CudaTensor dQ({B, S, HQ, DH}, DType::FP16);
        CudaTensor dK({B, S, HKV, DH}, DType::FP16);
        CudaTensor dV({B, S, HKV, DH}, DType::FP16);
        CudaTensor dQ_pre, dK_pre;
        if (m.qk_norm) {
            dQ_pre = CudaTensor({B, S, HQ, DH}, DType::FP16);
            dK_pre = CudaTensor({B, S, HKV, DH}, DType::FP16);
        }

        // iterate layers in reverse
        for (int l = m.L-1; l >= 0; l--) {
            int base = layer_base(l);
            LayerCache& lc = cache.layers[l];
            Grads::LG& lg = g.layers[l];

            // dx currently = grad wrt output of layer l (== x_mid + down) -> d_xmid = dx, d_down = dx
            // down = ff @ W2  → dW2 = ff^T @ dx ; d_ff = dx @ W2^T (dx is read-only here!)
            CudaTensor ff_2d = view_as(lc.ff, {(int64_t)B*S, FFN});
            cuda::matmul_into(lg.dw2, ff_2d, dx, true, false, 0.0f);         // [FFN, D] into persistent grad
            cuda::matmul_into(d_ff,   dx, params[base+5], false, true, 0.0f); // [B*S, FFN]

            // swiglu backward
            CudaTensor d_ff3 = view_as(d_ff, {B, S, FFN});
            cuda::swiglu_backward(d_ff3, lc.gate, lc.up, lc.silu, d_gate, d_up);

            // gate = n2 @ W1 ; up = n2 @ W3
            // Fused (dw1, dw3) + beta=1.0f TensorOp accumulate for dn2 = d_gate @ W1^T + d_up @ W3^T
            CudaTensor n2_2d    = view_as(lc.n2,  {(int64_t)B*S, D});
            CudaTensor dgate_2d = view_as(d_gate, {(int64_t)B*S, FFN});
            CudaTensor dup_2d   = view_as(d_up,   {(int64_t)B*S, FFN});
            cuda::matmul_pair_into(lg.dw1, lg.dw3, n2_2d, n2_2d, dgate_2d, dup_2d, true, false, 0.0f);
            cuda::matmul_into(dn_buf, dgate_2d, params[base+4], false, true, 0.0f); // dn2 = d_gate @ W1^T
            cuda::matmul_into(dn_buf, dup_2d,   params[base+6], false, true, 1.0f); // dn2 += d_up @ W3^T

            // Fused rmsnorm(ffn) backward + residual accumulation directly into dx (dx += d_xmid_from_norm)
            CudaTensor dn2_3 = view_as(dn_buf, {B, S, D});
            CudaTensor dx3_f = view_as(dx,     {B, S, D});
            cuda::rms_norm_backward_add(dn2_3, params[base+8], lc.rsqrt_f, lc.normed_f,
                                        dx3_f, lg.drms_ffn, 1e-6f);

            // now dx is grad wrt x_mid (== x_in + o) -> d_x_in = dx, d_o = dx (read-only in Wo GEMMs)
            cuda::matmul_into(lg.dwo, lc.attn, dx, true, false, 0.0f);              // [D, D] into persistent grad
            cuda::matmul_into(dn_buf, dx, params[base+3], false, true, 0.0f);       // d_attn: [B*S, D]
            CudaTensor d_attn4 = view_as(dn_buf, {B, S, HQ, DH});

            // Tiled Tensor-Core FlashAttention-2 GQA backward directly into FP16 (dQ, dK, dV)
            launch_gqa_attn_bwd_fp16(
                (const __half*)lc.Q.data, (const __half*)lc.K.data, (const __half*)lc.V.data,
                (const __half*)lc.attn.data, (const __half*)d_attn4.data, (const float*)lc.LSE.data,
                (__half*)dQ.data, (__half*)dK.data, (__half*)dV.data,
                B, S, HQ, HKV, DH, attn_scale, cuda::ctx.compute_stream);

            // rope backward on dQ,dK (rotation applied to gradient)
            cuda::rope_backward_inplace(dQ, HQ, DH, 0, rope_cos, rope_sin);
            cuda::rope_backward_inplace(dK, HKV, DH, 0, rope_cos, rope_sin);

            // QK-Norm backward (if enabled) before Wq/Wk projections
            CudaTensor dQ_2d, dK_2d;
            if (m.qk_norm) {
                cuda::rms_norm_backward(dQ, params[base+9],  lc.rsqrt_q, lc.normed_q,
                                        dQ_pre, lg.dq_norm, 1e-6f);
                cuda::rms_norm_backward(dK, params[base+10], lc.rsqrt_k, lc.normed_k,
                                        dK_pre, lg.dk_norm, 1e-6f);
                dQ_2d = view_as(dQ_pre, {(int64_t)B*S, HQ*DH});
                dK_2d = view_as(dK_pre, {(int64_t)B*S, HKV*DH});
            } else {
                lg.dq_norm.fill_zero(cuda::ctx.compute_stream);
                lg.dk_norm.fill_zero(cuda::ctx.compute_stream);
                dQ_2d = view_as(dQ, {(int64_t)B*S, HQ*DH});
                dK_2d = view_as(dK, {(int64_t)B*S, HKV*DH});
            }

            // Q = n1 @ Wq etc → dWq = n1^T @ dQ ; dn1 = dQ @ Wq^T + dK @ Wk^T + dV @ Wv^T
            CudaTensor n1_2d = view_as(lc.n1, {(int64_t)B*S, D});
            CudaTensor dV_2d = view_as(dV,    {(int64_t)B*S, HKV*DH});
            if (HQ == HKV) {
                cuda::matmul_triple_into(lg.dwq, lg.dwk, lg.dwv,
                                         n1_2d, n1_2d, n1_2d,
                                         dQ_2d, dK_2d, dV_2d, true, false, 0.0f);
            } else {
                cuda::matmul_into(lg.dwq, n1_2d, dQ_2d, true, false, 0.0f);
                cuda::matmul_pair_into(lg.dwk, lg.dwv, n1_2d, n1_2d, dK_2d, dV_2d, true, false, 0.0f);
            }
            cuda::matmul_into(dn_buf, dQ_2d, params[base+0], false, true, 0.0f); // dn1 = dQ @ Wq^T
            cuda::matmul_into(dn_buf, dK_2d, params[base+1], false, true, 1.0f); // dn1 += dK @ Wk^T
            cuda::matmul_into(dn_buf, dV_2d, params[base+2], false, true, 1.0f); // dn1 += dV @ Wv^T

            // Fused rmsnorm(attn) backward + residual accumulation directly into dx (dx += d_x_from_norm)
            CudaTensor dn1_3 = view_as(dn_buf, {B, S, D});
            CudaTensor dx3_a = view_as(dx,     {B, S, D});
            cuda::rms_norm_backward_add(dn1_3, params[base+7], lc.rsqrt_a, lc.normed_a,
                                        dx3_a, lg.drms_attn, 1e-6f);
        }
    }

    // embedding backward: dx (== grad wrt embed_out) scatter-add into accum.
    // NOTE: caller must have already seeded g.embed_accum with the weight-tied
    // output-projection gradient (d_logits^T @ x_final) BEFORE calling backward().
    launch_embed_scatter_add((const __half*)dx.data,(const int*)d_tokens.data,
                             (float*)g.embed_accum.data, B*S, D, V, cuda::ctx.compute_stream);
    launch_f32_to_f16((float*)g.embed_accum.data,(__half*)g.d_embed.data, (size_t)V*D, cuda::ctx.compute_stream);
}

} // namespace ts
