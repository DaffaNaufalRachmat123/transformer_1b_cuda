#pragma once
// =============================================================================
// cuda_kernels.cuh — Fused & Vectorized CUDA kernel declarations
//
// All kernels are designed to minimize launch overhead and maximize HBM
// bandwidth via 128-bit (uint4 / float4) & half2 vectorization.
// =============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuda_dtype.h"
#include <cstddef>
#include <cstdint>

// ─── RMSNorm & Fused Residual + RMSNorm (forward + backward) ───────────────
// Forward:  y[i] = x[i] * rsqrt(mean(x²) + eps) * gamma[col]
void rms_norm_fused_kernel_forward(
    const act_t* x, const act_t* gamma,
    act_t* y, act_t* saved_rsqrt, act_t* saved_normed,
    int B, int S, int D, float eps,
    cudaStream_t stream);

// Fused Add + RMSNorm Forward:
//   x_inout[i] = x_inout[i] + residual_add[i]   (in-place FP16 residual update)
//   y[i]       = rms_norm(x_inout)[i] * gamma[col]
void fused_add_rms_norm_kernel_forward(
    act_t* x_inout, const act_t* residual_add, const act_t* gamma,
    act_t* y, act_t* saved_rsqrt, act_t* saved_normed,
    int B, int S, int D, float eps,
    cudaStream_t stream);

void rms_norm_fused_kernel_backward(
    const act_t* dy, const act_t* gamma,
    const act_t* saved_rsqrt, const act_t* saved_normed,
    act_t* dx, act_t* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream,
    bool accum_dgamma = false);

// Fused RMSNorm Backward + Residual Gradient Accumulation:
//   dx_inout[i] += d_rmsnorm_dx[i]
//   dgamma[col]  = sum_rows(dy * saved_normed)  (or += when accum_dgamma=true)
void rms_norm_fused_kernel_backward_add(
    const act_t* dy, const act_t* gamma,
    const act_t* saved_rsqrt, const act_t* saved_normed,
    act_t* dx_inout, act_t* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream,
    bool accum_dgamma = false);

// ─── RoPE fused (in-place Q and K rotation, vectorized uint4 + __ldg) ──────
// Optional `pos_ids` ([B, S] int32): when non-null, uses pos_ids[b*S + s] for
// packed multi-document position reset instead of linear (s + offset).
void rope_fused_forward(
    act_t* x, const float* cos_table, const float* sin_table,
    int B, int S, int num_heads, int d_head, int offset,
    cudaStream_t stream,
    const int* pos_ids = nullptr);

void rope_fused_backward(
    act_t* dx, const float* cos_table, const float* sin_table,
    int B, int S, int num_heads, int d_head, int offset,
    cudaStream_t stream,
    const int* pos_ids = nullptr);

// ─── Vectorized Transpose [B, S, H, DH] <-> [B, H, S, DH] (0, 2, 1, 3) ─────
void transpose_0213_fp16(
    const act_t* src, act_t* dst,
    int d0, int d1, int d2, int d3,
    cudaStream_t stream);

// ─── SwiGLU fused (gate * silu(up), vectorized uint4) ──────────────────────
void swiglu_fused_forward(
    const act_t* gate, const act_t* up,
    act_t* y, act_t* saved_silu,
    int B, int S, int FD,
    cudaStream_t stream);

void swiglu_fused_backward(
    const act_t* dy, const act_t* gate, const act_t* up,
    const act_t* saved_silu,
    act_t* dgate, act_t* dup,
    int B, int S, int FD,
    cudaStream_t stream);

// ─── Cross-entropy fused (log_softmax + NLL + mask + mean) ─────────────────
void cross_entropy_fused_forward(
    const act_t* logits, const int* targets, const float* mask,
    float* loss_out, int B, int S, int V,
    cudaStream_t stream);

void cross_entropy_fused_backward(
    const act_t* logits, const int* targets, const float* mask,
    act_t* d_logits, int B, int S, int V,
    cudaStream_t stream);

// ─── AdamW fused update (host-precomputed bias correction, 0 GPU powf) ─────
void adamw_fused_update(
    act_t* param, float* master_param,
    float* m, float* v,
    const act_t* grad,
    size_t numel, float lr, float beta1, float beta2,
    float eps, float wd, int step,
    cudaStream_t stream);

// ─── Multi-Tensor Fused GradNorm + Inf/NaN Check + Unscale + Clip + AdamW ──
struct MultiTensorParamMeta {
    act_t*       param;
    float*        master_param;
    float*        m;
    float*        v;
    const act_t* grad;
    size_t        numel;
    float         wd_mult; // 1.0f for decayed weights, 0.0f for RMSNorm gains
    float         pad_;
};

struct MultiTensorChunk {
    uint32_t tensor_idx;
    uint32_t elem_offset; // multiple of 8 when aligned
    uint32_t elem_count;  // <= 65536
    uint32_t pad_;
};

// Kernel 1: single-launch global unscaled L2 norm^2 + NaN/Inf counter across all tensors
void multi_tensor_grad_norm_nan_launch(
    const MultiTensorParamMeta* d_metas,
    const MultiTensorChunk*     d_chunks,
    int                         num_chunks,
    float                       inv_loss_scale,
    float*                      d_norm_sq,
    unsigned int*               d_nan_inf, // [2]: [0]=nan_cnt, [1]=inf_cnt
    cudaStream_t                stream);

// Kernel 2: single-launch GPU-gated Inf/NaN skip + unscale + global clip + AdamW
void multi_tensor_adamw_launch(
    const MultiTensorParamMeta* d_metas,
    const MultiTensorChunk*     d_chunks,
    int                         num_chunks,
    float                       lr,
    float                       beta1,
    float                       beta2,
    float                       eps,
    float                       wd,
    int                         step,
    float                       inv_loss_scale,
    float                       max_grad_norm, // <= 0 disables clipping
    const float*                d_norm_sq,
    const unsigned int*         d_nan_inf,     // [2]: non-zero -> no-op skip on GPU
    cudaStream_t                stream);

// ─── Adafactor fused update ────────────────────────────────────────────────
void adafactor_fused_update_2d(
    act_t* param, float* master_param,
    float* Vr, float* Vc,
    const act_t* grad,
    int rows, int cols, float lr, float beta2, float eps1,
    float rms_scale, int step,
    cudaStream_t stream);

// ─── Embedding gather (warp-per-token vectorized uint4) ────────────────────
void embedding_gather_forward(
    const act_t* embed, const int* token_ids,
    act_t* out, int B, int S, int D, int V,
    cudaStream_t stream);

// ─── Type conversion (vectorized) ──────────────────────────────────────────
void fp16_to_fp32_kernel(
    const act_t* in, float* out, size_t n, cudaStream_t stream);
void fp32_to_fp16_kernel(
    const float* in, act_t* out, size_t n, cudaStream_t stream);

// ─── Element-wise helpers (vectorized) ─────────────────────────────────────
void elementwise_add_fp16(
    const act_t* a, const act_t* b, act_t* out,
    size_t n, cudaStream_t stream);
void elementwise_mul_fp16(
    const act_t* a, const act_t* b, act_t* out,
    size_t n, cudaStream_t stream);
void elementwise_sqrt_fp16(
    const act_t* in, act_t* out, size_t n, cudaStream_t stream);

// ─── Reduction ─────────────────────────────────────────────────────────────
void sum_all_fp16(const act_t* in, float* out, size_t n, cudaStream_t stream);
void row_sum_fp16(const act_t* in, float* out, int rows, int cols, cudaStream_t stream);
