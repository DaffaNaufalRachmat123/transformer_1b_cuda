#pragma once
// =============================================================================
// cuda_kernels.cuh — Fused & Vectorized CUDA kernel declarations
//
// All kernels are designed to minimize launch overhead and maximize HBM
// bandwidth via 128-bit (uint4 / float4) & half2 vectorization.
// =============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>
#include <cstdint>

// ─── RMSNorm & Fused Residual + RMSNorm (forward + backward) ───────────────
// Forward:  y[i] = x[i] * rsqrt(mean(x²) + eps) * gamma[col]
void rms_norm_fused_kernel_forward(
    const __half* x, const __half* gamma,
    __half* y, __half* saved_rsqrt, __half* saved_normed,
    int B, int S, int D, float eps,
    cudaStream_t stream);

// Fused Add + RMSNorm Forward:
//   x_inout[i] = x_inout[i] + residual_add[i]   (in-place FP16 residual update)
//   y[i]       = rms_norm(x_inout)[i] * gamma[col]
void fused_add_rms_norm_kernel_forward(
    __half* x_inout, const __half* residual_add, const __half* gamma,
    __half* y, __half* saved_rsqrt, __half* saved_normed,
    int B, int S, int D, float eps,
    cudaStream_t stream);

void rms_norm_fused_kernel_backward(
    const __half* dy, const __half* gamma,
    const __half* saved_rsqrt, const __half* saved_normed,
    __half* dx, __half* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream);

// Fused RMSNorm Backward + Residual Gradient Accumulation:
//   dx_inout[i] += d_rmsnorm_dx[i]
//   dgamma[col]  = sum_rows(dy * saved_normed)
void rms_norm_fused_kernel_backward_add(
    const __half* dy, const __half* gamma,
    const __half* saved_rsqrt, const __half* saved_normed,
    __half* dx_inout, __half* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream);

// ─── RoPE fused (in-place Q and K rotation, vectorized uint4 + __ldg) ──────
void rope_fused_forward(
    __half* x, const float* cos_table, const float* sin_table,
    int B, int S, int num_heads, int d_head, int offset,
    cudaStream_t stream);

void rope_fused_backward(
    __half* dx, const float* cos_table, const float* sin_table,
    int B, int S, int num_heads, int d_head, int offset,
    cudaStream_t stream);

// ─── Vectorized Transpose [B, S, H, DH] <-> [B, H, S, DH] (0, 2, 1, 3) ─────
void transpose_0213_fp16(
    const __half* src, __half* dst,
    int d0, int d1, int d2, int d3,
    cudaStream_t stream);

// ─── SwiGLU fused (gate * silu(up), vectorized uint4) ──────────────────────
void swiglu_fused_forward(
    const __half* gate, const __half* up,
    __half* y, __half* saved_silu,
    int B, int S, int FD,
    cudaStream_t stream);

void swiglu_fused_backward(
    const __half* dy, const __half* gate, const __half* up,
    const __half* saved_silu,
    __half* dgate, __half* dup,
    int B, int S, int FD,
    cudaStream_t stream);

// ─── Cross-entropy fused (log_softmax + NLL + mask + mean) ─────────────────
void cross_entropy_fused_forward(
    const __half* logits, const int* targets, const float* mask,
    float* loss_out, int B, int S, int V,
    cudaStream_t stream);

void cross_entropy_fused_backward(
    const __half* logits, const int* targets, const float* mask,
    __half* d_logits, int B, int S, int V,
    cudaStream_t stream);

// ─── AdamW fused update (host-precomputed bias correction, 0 GPU powf) ─────
void adamw_fused_update(
    __half* param, float* master_param,
    float* m, float* v,
    const __half* grad,
    size_t numel, float lr, float beta1, float beta2,
    float eps, float wd, int step,
    cudaStream_t stream);

// ─── Multi-Tensor Fused GradNorm + Inf/NaN Check + Unscale + Clip + AdamW ──
struct MultiTensorParamMeta {
    __half*       param;
    float*        master_param;
    float*        m;
    float*        v;
    const __half* grad;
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
    __half* param, float* master_param,
    float* Vr, float* Vc,
    const __half* grad,
    int rows, int cols, float lr, float beta2, float eps1,
    float rms_scale, int step,
    cudaStream_t stream);

// ─── Embedding gather (warp-per-token vectorized uint4) ────────────────────
void embedding_gather_forward(
    const __half* embed, const int* token_ids,
    __half* out, int B, int S, int D, int V,
    cudaStream_t stream);

// ─── Type conversion (vectorized) ──────────────────────────────────────────
void fp16_to_fp32_kernel(
    const __half* in, float* out, size_t n, cudaStream_t stream);
void fp32_to_fp16_kernel(
    const float* in, __half* out, size_t n, cudaStream_t stream);

// ─── Element-wise helpers (vectorized) ─────────────────────────────────────
void elementwise_add_fp16(
    const __half* a, const __half* b, __half* out,
    size_t n, cudaStream_t stream);
void elementwise_mul_fp16(
    const __half* a, const __half* b, __half* out,
    size_t n, cudaStream_t stream);
void elementwise_sqrt_fp16(
    const __half* in, __half* out, size_t n, cudaStream_t stream);

// ─── Reduction ─────────────────────────────────────────────────────────────
void sum_all_fp16(const __half* in, float* out, size_t n, cudaStream_t stream);
void row_sum_fp16(const __half* in, float* out, int rows, int cols, cudaStream_t stream);
