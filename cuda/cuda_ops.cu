// =============================================================================
// cuda_ops.cu — High-level CUDA operation implementations
// =============================================================================
#include "cuda_ops.h"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <atomic>
#include <cstdio>
#include <cmath>

// ─── Helper kernels (must be free functions, not lambdas) ──────────────────
__global__ void fill_fp16_kernel(act_t* d, act_t v, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}

__global__ void fill_f32_kernel(float* d, float v, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}

__global__ void fill_i32_kernel(int32_t* d, int32_t v, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = v;
}

__global__ void arange_i32_kernel(int32_t* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = i;
}

__global__ void arange_f32_kernel(float* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = (float)i;
}

__global__ void arange_act_kernel(act_t* d, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) d[i] = float2act((float)i);
}

namespace cuda {

// Forward declarations (defined later in this file)
void sum_all_fp16_impl(const act_t* in, float* out, size_t n, cudaStream_t stream);
void sum_all_f32_impl(const float* in, float* out, size_t n, cudaStream_t stream);

// ─── Helpers ───────────────────────────────────────────────────────────────
inline cudaDataType_t cu_dtype(DType dt) {
    switch (dt) {
        case DType::F32:  return CUDA_R_32F;
        case DType::FP16: return CUDA_R_16F;
        case DType::BF16: return CUDA_R_16BF;
        default:          return CUDA_R_32F;
    }
}

inline cublasComputeType_t cu_compute(DType dt) {
    (void)dt;
    return CUBLAS_COMPUTE_32F;
}

CudaTensor zeros_like(const CudaTensor& t) {
    CudaTensor out(t.shape_vec(), t.dtype);
    out.fill_zero(ctx.compute_stream);
    return out;
}

static inline void fill_ones_impl(CudaTensor& t) {
    const size_t n = t.numel();
    if (n == 0 || !t.data) return;
    const int block = 256;
    const int grid = (int)((n + (size_t)block - 1) / (size_t)block);
    if (t.dtype == kActDType) {
        fill_fp16_kernel<<<grid, block, 0, ctx.compute_stream>>>(
            (act_t*)t.data, float2act(1.0f), n);
    } else if (t.dtype == DType::F32) {
        fill_f32_kernel<<<grid, block, 0, ctx.compute_stream>>>(
            (float*)t.data, 1.0f, n);
    } else if (t.dtype == DType::I32 || t.dtype == DType::U32) {
        fill_i32_kernel<<<grid, block, 0, ctx.compute_stream>>>(
            (int32_t*)t.data, 1, n);
    } else {
        fprintf(stderr, "[FATAL] cuda::ones unsupported dtype %s\n", dtype_name(t.dtype));
        std::abort();
    }
}

CudaTensor ones_like(const CudaTensor& t) {
    CudaTensor out(t.shape_vec(), t.dtype);
    fill_ones_impl(out);
    return out;
}

CudaTensor ones(const std::vector<int64_t>& shape, DType dtype) {
    CudaTensor t(shape, dtype);
    fill_ones_impl(t);
    return t;
}

CudaTensor zeros(const std::vector<int64_t>& shape, DType dtype) {
    CudaTensor t(shape, dtype);
    t.fill_zero(ctx.compute_stream);
    return t;
}

CudaTensor arange(int n, DType dtype) {
    if (n <= 0) return CudaTensor({0}, dtype);
    CudaTensor t({(int64_t)n}, dtype);
    const int block = 256;
    const int grid = (n + block - 1) / block;
    if (dtype == DType::I32 || dtype == DType::U32) {
        arange_i32_kernel<<<grid, block, 0, ctx.compute_stream>>>((int32_t*)t.data, n);
    } else if (dtype == DType::F32) {
        arange_f32_kernel<<<grid, block, 0, ctx.compute_stream>>>((float*)t.data, n);
    } else if (dtype == kActDType) {
        arange_act_kernel<<<grid, block, 0, ctx.compute_stream>>>((act_t*)t.data, n);
    } else {
        fprintf(stderr, "[FATAL] cuda::arange unsupported dtype %s\n", dtype_name(dtype));
        std::abort();
    }
    return t;
}

// ─── Type conversion ───────────────────────────────────────────────────────
CudaTensor astype(const CudaTensor& src, DType target_dtype) {
    CudaTensor out(src.shape_vec(), target_dtype);
    if (src.numel() == 0 || !src.data) return out;

    if (src.dtype == target_dtype) {
        cudaMemcpyAsync(out.data, src.data, src.nbytes,
                        cudaMemcpyDeviceToDevice, ctx.compute_stream);
        return out;
    }

    if (src.dtype == kActDType && target_dtype == DType::F32) {
        fp16_to_fp32_kernel((const act_t*)src.data, (float*)out.data,
                            src.numel(), ctx.compute_stream);
    } else if (src.dtype == DType::F32 && target_dtype == kActDType) {
        fp32_to_fp16_kernel((const float*)src.data, (act_t*)out.data,
                            src.numel(), ctx.compute_stream);
    } else {
        fprintf(stderr, "[FATAL] cuda::astype unsupported conversion %s -> %s\n",
                dtype_name(src.dtype), dtype_name(target_dtype));
        std::abort();
    }
    return out;
}

// ─── Matmul (cuBLAS TensorOp with persistent workspace & batched projections) ─
static inline void ensure_gemm_output(
    CudaTensor& C, int m, int n, DType default_dt, DType a_dt, DType b_dt, float& beta)
{
    const bool valid_f32_accum =
        (C.dtype == DType::F32) &&
        ((a_dt == DType::FP16 && b_dt == DType::FP16) ||
         (a_dt == DType::BF16 && b_dt == DType::BF16));
    const bool valid_dt = (C.dtype == default_dt) || valid_f32_accum;

    if (!C.data || !valid_dt || C.ndim != 2 ||
        C.shape[0] != m || C.shape[1] != n) {
        C = CudaTensor({m, n}, default_dt);
        beta = 0.0f;
    }
}

void matmul_into(CudaTensor& C, const CudaTensor& A, const CudaTensor& B,
                 bool trans_a, bool trans_b, float beta) {
    if (A.ndim != 2 || B.ndim != 2) {
        fprintf(stderr, "[FATAL] matmul_into requires 2D tensors (got A.ndim=%d, B.ndim=%d)\n",
                A.ndim, B.ndim);
        std::abort();
    }
    if (A.dtype != B.dtype) {
        fprintf(stderr, "[FATAL] matmul_into dtype mismatch: A=%s B=%s\n",
                dtype_name(A.dtype), dtype_name(B.dtype));
        std::abort();
    }
    int m   = trans_a ? (int)A.shape[1] : (int)A.shape[0];
    int n   = trans_b ? (int)B.shape[0] : (int)B.shape[1];
    int k   = trans_a ? (int)A.shape[0] : (int)A.shape[1];
    int k_b = trans_b ? (int)B.shape[1] : (int)B.shape[0];
    if (k != k_b) {
        fprintf(stderr, "[FATAL] matmul_into inner dim mismatch: A_k=%d vs B_k=%d (m=%d n=%d)\n",
                k, k_b, m, n);
        std::abort();
    }
    DType out_dt = A.dtype;

    ensure_gemm_output(C, m, n, out_dt, A.dtype, B.dtype, beta);
    if (m == 0 || n == 0 || k == 0) return;

    float alpha = 1.0f;
    cublasStatus_t st = cublasGemmEx(
        ctx.cublas_handle,
        trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
        trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
        n, m, k,
        &alpha,
        B.data, cu_dtype(B.dtype), trans_b ? (int)B.shape[1] : n,
        A.data, cu_dtype(A.dtype), trans_a ? (int)A.shape[1] : k,
        &beta,
        C.data, cu_dtype(C.dtype), n,
        cu_compute(A.dtype),
        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "[FATAL] cublasGemmEx failed (status=%d) m=%d n=%d k=%d A=%s B=%s C=%s\n",
                (int)st, m, n, k, dtype_name(A.dtype), dtype_name(B.dtype), dtype_name(C.dtype));
        std::abort();
    }
}

void matmul_pair_into(CudaTensor& C0, CudaTensor& C1,
                      const CudaTensor& A0, const CudaTensor& A1,
                      const CudaTensor& B0, const CudaTensor& B1,
                      bool trans_a, bool trans_b, float beta) {
    const bool same_ab =
        (A0.dtype == A1.dtype) && (B0.dtype == B1.dtype) && (A0.dtype == B0.dtype) &&
        (A0.ndim == 2) && (A1.ndim == 2) && (B0.ndim == 2) && (B1.ndim == 2) &&
        (A0.shape[0] == A1.shape[0]) && (A0.shape[1] == A1.shape[1]) &&
        (B0.shape[0] == B1.shape[0]) && (B0.shape[1] == B1.shape[1]);
    if (!same_ab) {
        matmul_into(C0, A0, B0, trans_a, trans_b, beta);
        matmul_into(C1, A1, B1, trans_a, trans_b, beta);
        return;
    }

    int m   = trans_a ? (int)A0.shape[1] : (int)A0.shape[0];
    int n   = trans_b ? (int)B0.shape[0] : (int)B0.shape[1];
    int k   = trans_a ? (int)A0.shape[0] : (int)A0.shape[1];
    int k_b = trans_b ? (int)B0.shape[1] : (int)B0.shape[0];
    if (k != k_b) {
        fprintf(stderr, "[FATAL] matmul_pair_into inner dim mismatch: A_k=%d vs B_k=%d\n", k, k_b);
        std::abort();
    }
    DType out_dt = A0.dtype;

    float beta0 = beta, beta1 = beta;
    ensure_gemm_output(C0, m, n, out_dt, A0.dtype, B0.dtype, beta0);
    ensure_gemm_output(C1, m, n, out_dt, A1.dtype, B1.dtype, beta1);

    const int tiles       = ((m + 127) / 128) * ((n + 127) / 128);
    const int wave_thresh = (ctx.sm_count > 0) ? (2 * ctx.sm_count) : 160;

    if (ctx.pinned_gemm_ptrs_dev != nullptr &&
        C0.dtype == C1.dtype && beta0 == beta1 && tiles < wave_thresh &&
        m > 0 && n > 0 && k > 0) {
        size_t slot = ctx.acquire_gemm_ptr_slot();
        size_t base = slot * (size_t)CudaContext::kGemmSlotPtrs;
        void** h_ptrs = ctx.pinned_gemm_ptrs_host + base;
        void** d_ptrs = ctx.pinned_gemm_ptrs_dev  + base;
        h_ptrs[0] = B0.data; h_ptrs[1] = B1.data;
        h_ptrs[2] = A0.data; h_ptrs[3] = A1.data;
        h_ptrs[4] = C0.data; h_ptrs[5] = C1.data;
        std::atomic_thread_fence(std::memory_order_release);

        float alpha = 1.0f;
        cublasStatus_t st = cublasGemmBatchedEx(
            ctx.cublas_handle,
            trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
            trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
            n, m, k,
            &alpha,
            (const void* const*)(d_ptrs + 0), cu_dtype(B0.dtype), trans_b ? (int)B0.shape[1] : n,
            (const void* const*)(d_ptrs + 2), cu_dtype(A0.dtype), trans_a ? (int)A0.shape[1] : k,
            &beta0,
            (void* const*)(d_ptrs + 4),       cu_dtype(C0.dtype), n,
            2,
            cu_compute(A0.dtype),
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        ctx.release_gemm_ptr_slot(slot);
        if (st == CUBLAS_STATUS_SUCCESS) return;
    }

    matmul_into(C0, A0, B0, trans_a, trans_b, beta0);
    matmul_into(C1, A1, B1, trans_a, trans_b, beta1);
}

void matmul_triple_into(CudaTensor& C0, CudaTensor& C1, CudaTensor& C2,
                        const CudaTensor& A0, const CudaTensor& A1, const CudaTensor& A2,
                        const CudaTensor& B0, const CudaTensor& B1, const CudaTensor& B2,
                        bool trans_a, bool trans_b, float beta) {
    const bool same_ab =
        (A0.dtype == A1.dtype) && (A0.dtype == A2.dtype) &&
        (B0.dtype == B1.dtype) && (B0.dtype == B2.dtype) && (A0.dtype == B0.dtype) &&
        (A0.ndim == 2) && (A1.ndim == 2) && (A2.ndim == 2) &&
        (B0.ndim == 2) && (B1.ndim == 2) && (B2.ndim == 2) &&
        (A0.shape[0] == A1.shape[0]) && (A0.shape[0] == A2.shape[0]) &&
        (A0.shape[1] == A1.shape[1]) && (A0.shape[1] == A2.shape[1]) &&
        (B0.shape[0] == B1.shape[0]) && (B0.shape[0] == B2.shape[0]) &&
        (B0.shape[1] == B1.shape[1]) && (B0.shape[1] == B2.shape[1]);
    if (!same_ab) {
        matmul_into(C0, A0, B0, trans_a, trans_b, beta);
        matmul_into(C1, A1, B1, trans_a, trans_b, beta);
        matmul_into(C2, A2, B2, trans_a, trans_b, beta);
        return;
    }

    int m   = trans_a ? (int)A0.shape[1] : (int)A0.shape[0];
    int n   = trans_b ? (int)B0.shape[0] : (int)B0.shape[1];
    int k   = trans_a ? (int)A0.shape[0] : (int)A0.shape[1];
    int k_b = trans_b ? (int)B0.shape[1] : (int)B0.shape[0];
    if (k != k_b) {
        fprintf(stderr, "[FATAL] matmul_triple_into inner dim mismatch: A_k=%d vs B_k=%d\n", k, k_b);
        std::abort();
    }
    DType out_dt = A0.dtype;

    float beta0 = beta, beta1 = beta, beta2 = beta;
    ensure_gemm_output(C0, m, n, out_dt, A0.dtype, B0.dtype, beta0);
    ensure_gemm_output(C1, m, n, out_dt, A1.dtype, B1.dtype, beta1);
    ensure_gemm_output(C2, m, n, out_dt, A2.dtype, B2.dtype, beta2);

    const int tiles       = ((m + 127) / 128) * ((n + 127) / 128);
    const int wave_thresh = (ctx.sm_count > 0) ? (2 * ctx.sm_count) : 160;

    if (ctx.pinned_gemm_ptrs_dev != nullptr &&
        C0.dtype == C1.dtype && C0.dtype == C2.dtype &&
        beta0 == beta1 && beta0 == beta2 && tiles < wave_thresh &&
        m > 0 && n > 0 && k > 0) {
        size_t slot = ctx.acquire_gemm_ptr_slot();
        size_t base = slot * (size_t)CudaContext::kGemmSlotPtrs;
        void** h_ptrs = ctx.pinned_gemm_ptrs_host + base;
        void** d_ptrs = ctx.pinned_gemm_ptrs_dev  + base;
        h_ptrs[0] = B0.data; h_ptrs[1] = B1.data; h_ptrs[2] = B2.data;
        h_ptrs[3] = A0.data; h_ptrs[4] = A1.data; h_ptrs[5] = A2.data;
        h_ptrs[6] = C0.data; h_ptrs[7] = C1.data; h_ptrs[8] = C2.data;
        std::atomic_thread_fence(std::memory_order_release);

        float alpha = 1.0f;
        cublasStatus_t st = cublasGemmBatchedEx(
            ctx.cublas_handle,
            trans_b ? CUBLAS_OP_T : CUBLAS_OP_N,
            trans_a ? CUBLAS_OP_T : CUBLAS_OP_N,
            n, m, k,
            &alpha,
            (const void* const*)(d_ptrs + 0), cu_dtype(B0.dtype), trans_b ? (int)B0.shape[1] : n,
            (const void* const*)(d_ptrs + 3), cu_dtype(A0.dtype), trans_a ? (int)A0.shape[1] : k,
            &beta0,
            (void* const*)(d_ptrs + 6),       cu_dtype(C0.dtype), n,
            3,
            cu_compute(A0.dtype),
            CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        ctx.release_gemm_ptr_slot(slot);
        if (st == CUBLAS_STATUS_SUCCESS) return;
    }

    matmul_into(C0, A0, B0, trans_a, trans_b, beta0);
    matmul_into(C1, A1, B1, trans_a, trans_b, beta1);
    matmul_into(C2, A2, B2, trans_a, trans_b, beta2);
}

CudaTensor matmul(const CudaTensor& A, const CudaTensor& B,
                  bool trans_a, bool trans_b) {
    int m = trans_a ? (int)A.shape[1] : (int)A.shape[0];
    int n = trans_b ? (int)B.shape[0] : (int)B.shape[1];
    DType out_dt = A.dtype;
    CudaTensor C({m, n}, out_dt);
    matmul_into(C, A, B, trans_a, trans_b, 0.0f);
    return C;
}

CudaTensor matmul_transb(const CudaTensor& A, const CudaTensor& B) {
    return matmul(A, B, false, true);
}

// ─── RMSNorm ───────────────────────────────────────────────────────────────
static inline void unpack_rmsnorm_dims(const CudaTensor& t, int& B, int& S, int& D) {
    if (t.ndim >= 4) {
        B = (int)t.shape[0] * (int)t.shape[1];
        S = (int)t.shape[2];
        D = (int)t.shape[3];
    } else if (t.ndim == 3) {
        B = (int)t.shape[0];
        S = (int)t.shape[1];
        D = (int)t.shape[2];
    } else if (t.ndim == 2) {
        B = (int)t.shape[0];
        S = 1;
        D = (int)t.shape[1];
    } else {
        B = 1;
        S = 1;
        D = (int)t.shape[0];
    }
}

CudaTensor rms_norm(const CudaTensor& x, const CudaTensor& gamma, float eps,
                    CudaTensor& saved_rsqrt, CudaTensor& saved_normed) {
    int B = 1, S = 1, D = 1;
    unpack_rmsnorm_dims(x, B, S, D);

    saved_rsqrt = CudaTensor({B, S}, DType::F32);
    saved_normed = CudaTensor(x.shape_vec(), kActDType);
    CudaTensor y(x.shape_vec(), kActDType);

    rms_norm_fused_kernel_forward(
        (const act_t*)x.data, (const act_t*)gamma.data,
        (act_t*)y.data, (float*)saved_rsqrt.data, (act_t*)saved_normed.data,
        B, S, D, eps, ctx.compute_stream);
    return y;
}

CudaTensor fused_add_rms_norm(CudaTensor& x_inout, const CudaTensor& residual_add,
                              const CudaTensor& gamma, float eps,
                              CudaTensor& saved_rsqrt, CudaTensor& saved_normed) {
    int B = 1, S = 1, D = 1;
    unpack_rmsnorm_dims(x_inout, B, S, D);

    saved_rsqrt  = CudaTensor({B, S}, DType::F32);
    saved_normed = CudaTensor(x_inout.shape_vec(), kActDType);
    CudaTensor y(x_inout.shape_vec(), kActDType);

    fused_add_rms_norm_kernel_forward(
        (act_t*)x_inout.data, (const act_t*)residual_add.data, (const act_t*)gamma.data,
        (act_t*)y.data, (float*)saved_rsqrt.data, (act_t*)saved_normed.data,
        B, S, D, eps, ctx.compute_stream);
    return y;
}

void rms_norm_backward(const CudaTensor& dy, const CudaTensor& gamma,
                       const CudaTensor& saved_rsqrt, const CudaTensor& saved_normed,
                       CudaTensor& dx, CudaTensor& dgamma, float eps,
                       bool accum_dgamma) {
    if (saved_rsqrt.dtype != DType::F32) {
        fprintf(stderr, "[FATAL] rms_norm_backward: saved_rsqrt must be DType::F32\n");
        std::abort();
    }
    int B = 1, S = 1, D = 1;
    unpack_rmsnorm_dims(dy, B, S, D);

    // Zero-fill removed: rms_norm_fused_kernel_backward deterministically
    // overwrites (or accumulates when accum_dgamma=true) dgamma [D] without atomicAdd.
    rms_norm_fused_kernel_backward(
        (const act_t*)dy.data, (const act_t*)gamma.data,
        (const float*)saved_rsqrt.data, (const act_t*)saved_normed.data,
        (act_t*)dx.data, (act_t*)dgamma.data,
        B, S, D, eps, ctx.compute_stream, accum_dgamma);
}

void rms_norm_backward_add(const CudaTensor& dy, const CudaTensor& gamma,
                           const CudaTensor& saved_rsqrt, const CudaTensor& saved_normed,
                           CudaTensor& dx_inout, CudaTensor& dgamma, float eps,
                           bool accum_dgamma) {
    if (saved_rsqrt.dtype != DType::F32) {
        fprintf(stderr, "[FATAL] rms_norm_backward_add: saved_rsqrt must be DType::F32\n");
        std::abort();
    }
    int B = 1, S = 1, D = 1;
    unpack_rmsnorm_dims(dy, B, S, D);

    rms_norm_fused_kernel_backward_add(
        (const act_t*)dy.data, (const act_t*)gamma.data,
        (const float*)saved_rsqrt.data, (const act_t*)saved_normed.data,
        (act_t*)dx_inout.data, (act_t*)dgamma.data,
        B, S, D, eps, ctx.compute_stream, accum_dgamma);
}

// ─── RoPE ──────────────────────────────────────────────────────────────────
void rope_inplace(CudaTensor& x, int num_heads, int d_head, int offset,
                  const float* cos_table, const float* sin_table,
                  const int* pos_ids, int max_pos) {
    int B = (int)x.shape[0];
    int S = (int)x.shape[1];
    rope_fused_forward((act_t*)x.data, cos_table, sin_table,
                       B, S, num_heads, d_head, offset, ctx.compute_stream, pos_ids, max_pos);
}

void rope_backward_inplace(CudaTensor& dx, int num_heads, int d_head, int offset,
                           const float* cos_table, const float* sin_table,
                           const int* pos_ids, int max_pos) {
    int B = (int)dx.shape[0];
    int S = (int)dx.shape[1];
    rope_fused_backward((act_t*)dx.data, cos_table, sin_table,
                        B, S, num_heads, d_head, offset, ctx.compute_stream, pos_ids, max_pos);
}

// ─── SwiGLU ────────────────────────────────────────────────────────────────
CudaTensor swiglu(const CudaTensor& gate, const CudaTensor& up,
                  CudaTensor& saved_silu) {
    int B = (int)gate.shape[0], S = (int)gate.shape[1], FD = (int)gate.shape[2];
    CudaTensor y({B, S, FD}, kActDType);
    saved_silu = CudaTensor({B, S, FD}, kActDType);

    swiglu_fused_forward(
        (const act_t*)gate.data, (const act_t*)up.data,
        (act_t*)y.data, (act_t*)saved_silu.data,
        B, S, FD, ctx.compute_stream);
    return y;
}

void swiglu_backward(const CudaTensor& dy, const CudaTensor& gate,
                     const CudaTensor& up, const CudaTensor& saved_silu,
                     CudaTensor& dgate, CudaTensor& dup) {
    int B = (int)dy.shape[0], S = (int)dy.shape[1], FD = (int)dy.shape[2];
    swiglu_fused_backward(
        (const act_t*)dy.data, (const act_t*)gate.data,
        (const act_t*)up.data, (const act_t*)saved_silu.data,
        (act_t*)dgate.data, (act_t*)dup.data,
        B, S, FD, ctx.compute_stream);
}

// ─── Online-Softmax Device Helpers (internal linkage for cuda_backend) ─────
static __device__ __forceinline__ void ops_online_softmax_combine(
    float& m_a, float& d_a, float m_b, float d_b)
{
    if (d_b == 0.0f) return;
    if (d_a == 0.0f) {
        m_a = m_b;
        d_a = d_b;
        return;
    }
    if (m_a >= m_b) {
        d_a += d_b * expf(m_b - m_a);
    } else if (m_b > m_a) {
        d_a = d_a * expf(m_a - m_b) + d_b;
        m_a = m_b;
    } else {
        m_a = m_a + m_b;
        d_a = d_a + d_b;
    }
}

static __device__ __forceinline__ void ops_online_softmax_update(
    float& m, float& d, float x)
{
    if (d == 0.0f) {
        m = x;
        d = 1.0f;
    } else if (x > m) {
        d = d * expf(m - x) + 1.0f;
        m = x;
    } else if (m >= x) {
        d += expf(x - m);
    } else {
        m = m + x;
        d = d + x;
    }
}

static __device__ __forceinline__ void ops_row_online_softmax_fp16(
    const act_t* __restrict__ row, int V, int tid, int block_threads,
    float& out_max, float& out_sum)
{
    float m_local = -1e30f;
    float d_local = 0.0f;
    const bool aligned = ((((uintptr_t)row) & 15u) == 0u);

    if (aligned && V >= 8) {
        const int vec_V = V >> 3;
        const uint4* row_v8 = reinterpret_cast<const uint4*>(row);
        for (int idx = tid; idx < vec_V; idx += block_threads) {
            uint4 pack = __ldg(&row_v8[idx]);
            const act_t* h = reinterpret_cast<const act_t*>(&pack);
            float v0 = act2float(h[0]);
            float v1 = act2float(h[1]);
            float v2 = act2float(h[2]);
            float v3 = act2float(h[3]);
            float v4 = act2float(h[4]);
            float v5 = act2float(h[5]);
            float v6 = act2float(h[6]);
            float v7 = act2float(h[7]);
            float tmax = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                               fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
            float tsum = expf(v0 - tmax) + expf(v1 - tmax) + expf(v2 - tmax) + expf(v3 - tmax)
                       + expf(v4 - tmax) + expf(v5 - tmax) + expf(v6 - tmax) + expf(v7 - tmax);
            ops_online_softmax_combine(m_local, d_local, tmax, tsum);
        }
        for (int j = (vec_V << 3) + tid; j < V; j += block_threads) {
            ops_online_softmax_update(m_local, d_local, act2float(__ldg(&row[j])));
        }
    } else {
        for (int j = tid; j < V; j += block_threads) {
            ops_online_softmax_update(m_local, d_local, act2float(__ldg(&row[j])));
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_other = __shfl_down_sync(0xffffffffu, m_local, offset);
        float d_other = __shfl_down_sync(0xffffffffu, d_local, offset);
        ops_online_softmax_combine(m_local, d_local, m_other, d_other);
    }

    __shared__ float sm_m[32];
    __shared__ float sm_d[32];
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int num_warps = block_threads >> 5;
    if (lane == 0) {
        sm_m[warp_id] = m_local;
        sm_d[warp_id] = d_local;
    }
    __syncthreads();

    if (warp_id == 0) {
        float wm = (lane < num_warps) ? sm_m[lane] : -1e30f;
        float wd = (lane < num_warps) ? sm_d[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float m_other = __shfl_down_sync(0xffffffffu, wm, offset);
            float d_other = __shfl_down_sync(0xffffffffu, wd, offset);
            ops_online_softmax_combine(wm, wd, m_other, d_other);
        }
        if (lane == 0) {
            sm_m[0] = wm;
            sm_d[0] = wd;
        }
    }
    __syncthreads();
    out_max = sm_m[0];
    out_sum = sm_d[0];
}

static __global__ void ops_ce_loss_sum_online_kernel(
    const act_t* __restrict__ logits,
    const int*    __restrict__ targets,
    const float*  __restrict__ mask,
    float*        __restrict__ loss_sum_out,
    int BS, int V)
{
    const int pos = blockIdx.x;
    if (pos >= BS) return;

    const float m   = mask ? mask[pos] : 1.0f;
    const int   tgt = targets[pos];
    if (m <= 0.0f || tgt < 0 || tgt >= V) return;

    const act_t* row = logits + (size_t)pos * V;
    float max_val = -1e30f, sum_exp = 0.0f;
    ops_row_online_softmax_fp16(row, V, threadIdx.x, blockDim.x, max_val, sum_exp);

    if (threadIdx.x == 0) {
        float tok_loss = -(act2float(__ldg(&row[tgt])) - max_val - logf(sum_exp)) * m;
        atomicAdd(loss_sum_out, tok_loss);
    }
}

static __global__ void ops_ce_bwd_online_kernel(
    const act_t* __restrict__ logits,
    const int*    __restrict__ targets,
    const float*  __restrict__ mask,
    act_t*       __restrict__ d_logits,
    int BS, int V)
{
    const int pos = blockIdx.x;
    if (pos >= BS) return;

    const int   tid       = threadIdx.x;
    const int   tgt       = targets[pos];
    const float m         = mask ? mask[pos] : 1.0f;
    const bool  valid_tgt = (tgt >= 0 && tgt < V);
    act_t*     drow      = d_logits + (size_t)pos * V;

    if (m <= 0.0f || !valid_tgt) {
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        if (((((uintptr_t)drow) & 15u) == 0u) && V >= 8) {
            const int vec_V = V >> 3;
            uint4* drow_v8 = reinterpret_cast<uint4*>(drow);
            for (int idx = tid; idx < vec_V; idx += blockDim.x) drow_v8[idx] = z;
            for (int j = (vec_V << 3) + tid; j < V; j += blockDim.x) drow[j] = float2act(0.0f);
        } else {
            for (int j = tid; j < V; j += blockDim.x) drow[j] = float2act(0.0f);
        }
        return;
    }

    const act_t* row = logits + (size_t)pos * V;
    float max_val = -1e30f, sum_exp = 0.0f;
    ops_row_online_softmax_fp16(row, V, tid, blockDim.x, max_val, sum_exp);

    const float inv_sum = 1.0f / sum_exp;
    const bool  aligned = (((((uintptr_t)row) | ((uintptr_t)drow)) & 15u) == 0u);
    if (aligned && V >= 8) {
        const int vec_V    = V >> 3;
        const int tgt_vec  = tgt >> 3;
        const int tgt_lane = tgt & 7;
        const uint4* row_v8 = reinterpret_cast<const uint4*>(row);
        uint4* drow_v8      = reinterpret_cast<uint4*>(drow);
        for (int idx = tid; idx < vec_V; idx += blockDim.x) {
            uint4 in_pack = __ldg(&row_v8[idx]);
            const act_t* h_in = reinterpret_cast<const act_t*>(&in_pack);
            uint4 out_pack;
            act_t* h_out = reinterpret_cast<act_t*>(&out_pack);
            if (idx != tgt_vec) {
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    float g  = (expf(act2float(h_in[k]) - max_val) * inv_sum) * m;
                    h_out[k] = float2act(g);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    float prob = expf(act2float(h_in[k]) - max_val) * inv_sum;
                    float g    = (prob - ((k == tgt_lane) ? 1.0f : 0.0f)) * m;
                    h_out[k]   = float2act(g);
                }
            }
            drow_v8[idx] = out_pack;
        }
        for (int j = (vec_V << 3) + tid; j < V; j += blockDim.x) {
            float prob = expf(act2float(__ldg(&row[j])) - max_val) * inv_sum;
            float g    = (prob - ((j == tgt) ? 1.0f : 0.0f)) * m;
            drow[j]    = float2act(g);
        }
    } else {
        for (int j = tid; j < V; j += blockDim.x) {
            float prob = expf(act2float(__ldg(&row[j])) - max_val) * inv_sum;
            float g    = (prob - ((j == tgt) ? 1.0f : 0.0f)) * m;
            drow[j]    = float2act(g);
        }
    }
}

// ─── Cross-Entropy (1-pass online-softmax forward, 2-pass backward) ────────
CudaTensor cross_entropy_loss(const CudaTensor& logits,
                              const CudaTensor& targets,
                              const CudaTensor& mask) {
    int V  = (int)logits.shape[logits.ndim - 1];
    int BS = (V > 0) ? (int)(logits.numel() / (size_t)V) : 0;
    CudaTensor loss({1}, DType::F32);
    loss.fill_zero(ctx.compute_stream);
    if (BS > 0 && V > 0) {
        ops_ce_loss_sum_online_kernel<<<BS, 256, 0, ctx.compute_stream>>>(
            (const act_t*)logits.data, (const int*)targets.data,
            (const float*)mask.data, (float*)loss.data, BS, V);
    }
    return loss;
}

void cross_entropy_backward(const CudaTensor& logits, const CudaTensor& targets,
                            const CudaTensor& mask, CudaTensor& d_logits) {
    int V  = (int)logits.shape[logits.ndim - 1];
    int BS = (V > 0) ? (int)(logits.numel() / (size_t)V) : 0;
    if (BS > 0 && V > 0) {
        ops_ce_bwd_online_kernel<<<BS, 256, 0, ctx.compute_stream>>>(
            (const act_t*)logits.data, (const int*)targets.data,
            (const float*)mask.data, (act_t*)d_logits.data, BS, V);
    }
}

// ─── Embedding ─────────────────────────────────────────────────────────────
CudaTensor embedding_forward(const CudaTensor& embed, const CudaTensor& token_ids) {
    int B = 1, S = (int)token_ids.numel(), D = (int)embed.shape[1], V = (int)embed.shape[0];
    if (token_ids.ndim >= 2) { B = (int)token_ids.shape[0]; S = (int)token_ids.shape[1]; }

    CudaTensor out({B, S, D}, kActDType);
    embedding_gather_forward(
        (const act_t*)embed.data, (const int*)token_ids.data,
        (act_t*)out.data, B, S, D, V, ctx.compute_stream);
    return out;
}

// ─── Sum ───────────────────────────────────────────────────────────────────
CudaTensor sum_all(const CudaTensor& t) {
    CudaTensor out({1}, DType::F32);
    if (t.numel() == 0 || !t.data) {
        out.fill_zero(ctx.compute_stream);
        cuda::sync_compute();
        return out;
    }
    if (t.dtype == kActDType) {
        sum_all_fp16_impl((const act_t*)t.data, (float*)out.data, t.numel(),
                          ctx.compute_stream);
    } else if (t.dtype == DType::F32) {
        sum_all_f32_impl((const float*)t.data, (float*)out.data, t.numel(),
                         ctx.compute_stream);
    } else {
        fprintf(stderr, "[FATAL] cuda::sum_all unsupported dtype %s\n", dtype_name(t.dtype));
        std::abort();
    }
    cuda::sync_compute();
    return out;
}

// ─── AdamW ─────────────────────────────────────────────────────────────────
void adamw_step(CudaTensor& param, CudaTensor& master_param,
                CudaTensor& m, CudaTensor& v,
                const CudaTensor& grad,
                float lr, float beta1, float beta2,
                float eps, float wd, int step) {
    adamw_fused_update(
        (act_t*)param.data, (float*)master_param.data,
        (float*)m.data, (float*)v.data,
        (const act_t*)grad.data,
        param.numel(), lr, beta1, beta2, eps, wd, step,
        ctx.compute_stream);
}

// ─── Reduction kernels ─────────────────────────────────────────────────────
__global__ void sum_reduce_fp16(const act_t* in, float* out, size_t n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (size_t i = tid; i < n; i += blockDim.x)
        sum += act2float(in[i]);
    s[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[0] = s[0];
}

__global__ void sum_reduce_f32(const float* in, float* out, size_t n) {
    extern __shared__ float s[];
    int tid = threadIdx.x;
    float sum = 0.0f;
    for (size_t i = tid; i < n; i += blockDim.x)
        sum += in[i];
    s[tid] = sum;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[0] = s[0];
}

void sum_all_fp16_impl(const act_t* in, float* out, size_t n, cudaStream_t stream) {
    int block = 256;
    sum_reduce_fp16<<<1, block, block * sizeof(float), stream>>>(in, out, n);
}

void sum_all_f32_impl(const float* in, float* out, size_t n, cudaStream_t stream) {
    int block = 256;
    sum_reduce_f32<<<1, block, block * sizeof(float), stream>>>(in, out, n);
}

// ─── DPO / RL: 1-Pass Vectorized Online-Softmax Log-Probs ─────────────────
// Computes per-token log_softmax(logits)[target] on active (mask > 0) tokens
// in a single coalesced 128-bit uint4 pass over V, skipping masked rows entirely.
static __global__ void per_token_masked_lp_online_kernel(
    const act_t* __restrict__ logits,
    const int*    __restrict__ targets,
    const float*  __restrict__ mask,
    float*        __restrict__ tok_lp,
    int BS, int V)
{
    const int pos = blockIdx.x;
    if (pos >= BS) return;
    const int tid = threadIdx.x;

    if (mask[pos] <= 0.0f) {
        if (tid == 0) tok_lp[pos] = 0.0f;
        return;
    }
    const int target = targets[pos];
    if (target < 0 || target >= V) {
        if (tid == 0) tok_lp[pos] = 0.0f;
        return;
    }

    const act_t* row = logits + (size_t)pos * V;
    float max_val = -1e30f, sum_exp = 0.0f;
    ops_row_online_softmax_fp16(row, V, tid, blockDim.x, max_val, sum_exp);

    if (tid == 0) {
        tok_lp[pos] = act2float(__ldg(&row[target])) - max_val - logf(sum_exp);
    }
}

static __global__ void reduce_seq_mean_lp_kernel(
    const float* __restrict__ tok_lp,
    const int*   __restrict__ targets,
    const float* __restrict__ mask,
    float*       __restrict__ out,
    int B, int S, int V)
{
    const int b = blockIdx.x;
    if (b >= B) return;
    const int tid = threadIdx.x;

    float lsum = 0.0f, lcnt = 0.0f;
    const int base = b * S;
    for (int t = tid; t < S; t += blockDim.x) {
        const float w = mask[base + t];
        const int tgt = targets[base + t];
        if (w > 0.0f && tgt >= 0 && tgt < V) {
            lsum += tok_lp[base + t] * w;
            lcnt += w;
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        lsum += __shfl_down_sync(0xffffffffu, lsum, offset);
        lcnt += __shfl_down_sync(0xffffffffu, lcnt, offset);
    }

    __shared__ float sm_sum[32];
    __shared__ float sm_cnt[32];
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int num_warps = blockDim.x >> 5;
    if (lane == 0) {
        sm_sum[warp_id] = lsum;
        sm_cnt[warp_id] = lcnt;
    }
    __syncthreads();

    if (warp_id == 0) {
        float ws = (lane < num_warps) ? sm_sum[lane] : 0.0f;
        float wc = (lane < num_warps) ? sm_cnt[lane] : 0.0f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            ws += __shfl_down_sync(0xffffffffu, ws, offset);
            wc += __shfl_down_sync(0xffffffffu, wc, offset);
        }
        if (lane == 0) {
            out[b] = (wc > 0.0f) ? (ws / wc) : 0.0f;
        }
    }
}

CudaTensor masked_log_probs(const CudaTensor& logits, const CudaTensor& targets,
                            const CudaTensor& mask) {
    // logits: [B, S, V] or [B*S, V], targets: [B, S] or [B*S], mask: [B, S] or [B*S]
    int BS = (int)targets.numel();
    int V  = (logits.ndim == 3) ? (int)logits.shape[2] : (int)logits.shape[logits.ndim - 1];

    // Allocate output BEFORE ArenaScope so temporary tok_lp is cleanly rewound
    CudaTensor out({1}, DType::F32);
    if (BS <= 0 || V <= 0) {
        out.fill_zero(ctx.compute_stream);
        return out;
    }
    ArenaScope tmp_scope;
    CudaTensor tok_lp({(int64_t)BS}, DType::F32);
    const int block = 256;
    per_token_masked_lp_online_kernel<<<BS, block, 0, ctx.compute_stream>>>(
        (const act_t*)logits.data, (const int*)targets.data,
        (const float*)mask.data, (float*)tok_lp.data, BS, V);
    reduce_seq_mean_lp_kernel<<<1, block, 0, ctx.compute_stream>>>(
        (const float*)tok_lp.data, (const int*)targets.data, (const float*)mask.data,
        (float*)out.data, 1, BS, V);
    return out;
}

void masked_log_probs_batch_into(const CudaTensor& logits, const CudaTensor& targets,
                                 const CudaTensor& mask, int B, int S, CudaTensor& out) {
    int BS = B * S;
    int V  = (logits.ndim == 3) ? (int)logits.shape[2] : (int)logits.shape[logits.ndim - 1];
    if (!out.data || out.dtype != DType::F32 || out.numel() != (size_t)B) {
        out = CudaTensor({(int64_t)B}, DType::F32);
    }
    if (BS <= 0 || V <= 0) {
        out.fill_zero(ctx.compute_stream);
        return;
    }
    ArenaScope tmp_scope;
    CudaTensor tok_lp({(int64_t)BS}, DType::F32);
    const int block = 256;
    per_token_masked_lp_online_kernel<<<BS, block, 0, ctx.compute_stream>>>(
        (const act_t*)logits.data, (const int*)targets.data,
        (const float*)mask.data, (float*)tok_lp.data, BS, V);
    reduce_seq_mean_lp_kernel<<<B, block, 0, ctx.compute_stream>>>(
        (const float*)tok_lp.data, (const int*)targets.data, (const float*)mask.data,
        (float*)out.data, B, S, V);
}

CudaTensor masked_log_probs_batch(const CudaTensor& logits, const CudaTensor& targets,
                                  const CudaTensor& mask, int B, int S) {
    CudaTensor out({(int64_t)B}, DType::F32);
    masked_log_probs_batch_into(logits, targets, mask, B, S, out);
    return out;
}

// ─── DPO / DDP: vectorized uint4 scale_fp16 (asynchronous on compute_stream) ─
static __global__ void scale_fp16_vec8_kernel(act_t* __restrict__ data, float scale, size_t n) {
    const size_t vec_n = n >> 3;
    const size_t idx   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint4 pack = reinterpret_cast<const uint4*>(data)[idx];
        act_t* h  = reinterpret_cast<act_t*>(&pack);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            h[k] = float2act(act2float(h[k]) * scale);
        }
        reinterpret_cast<uint4*>(data)[idx] = pack;
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        size_t tail = (vec_n << 3) + threadIdx.x;
        if (tail < n) {
            data[tail] = float2act(act2float(data[tail]) * scale);
        }
    }
}

__global__ void scale_fp16_kernel(const act_t* in, act_t* out, float scale, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = float2act(act2float(in[idx]) * scale);
    }
}

static __global__ void scale_f32_inplace_kernel(float* __restrict__ data, float scale, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        data[idx] *= scale;
    }
}

void scale_fp16(CudaTensor& t, float scale) {
    size_t n = t.numel();
    if (n == 0 || !t.data) return;
    if (t.dtype != kActDType) {
        fprintf(stderr, "[FATAL] scale_fp16 called on dtype %s (expected %s)\n",
                dtype_name(t.dtype), dtype_name(kActDType));
        std::abort();
    }
    int block = 256;
    if (((((uintptr_t)t.data) & 15u) == 0u) && n >= 8) {
        size_t vec_n = n >> 3;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        scale_fp16_vec8_kernel<<<grid, block, 0, ctx.compute_stream>>>(
            (act_t*)t.data, scale, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        scale_fp16_kernel<<<grid, block, 0, ctx.compute_stream>>>(
            (const act_t*)t.data, (act_t*)t.data, scale, n);
    }
}

void scale_f32(CudaTensor& t, float scale) {
    size_t n = t.numel();
    if (n == 0 || !t.data) return;
    if (t.dtype != DType::F32) {
        fprintf(stderr, "[FATAL] scale_f32 called on dtype %s (expected F32)\n",
                dtype_name(t.dtype));
        std::abort();
    }
    int block = 256;
    int grid = (int)((n + (size_t)block - 1) / (size_t)block);
    scale_f32_inplace_kernel<<<grid, block, 0, ctx.compute_stream>>>(
        (float*)t.data, scale, n);
}

} // namespace cuda

// ─── Free-function wrappers (declared in cuda_kernels.cuh, no namespace) ──
void sum_all_fp16(const act_t* in, float* out, size_t n, cudaStream_t stream) {
    cuda::sum_all_fp16_impl(in, out, n, stream);
}
