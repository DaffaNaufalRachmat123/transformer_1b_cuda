#pragma once
// =============================================================================
// muon_cuda.cuh — Hybrid Muon (2D Hidden Weights) + AdamW (1D / Embedding)
//
// Design (Moonshot AI "Moonlight" & Kimi K2 scaling recipe):
//   - 2D hidden linear weights (wq, wk, wv, wo, w1, w2, w3): Muon optimizer
//       * Only ONE FP32 momentum buffer `m` (eliminates `v` -> saves 3.31 GiB
//         VRAM & checkpoint size on a 1B model!).
//       * Nesterov EMA momentum -> Frobenius normalization -> 5-step quintic
//         Newton-Schulz orthogonalization (a=3.4445, b=-4.7750, c=2.0315) via
//         cuBLAS TensorOp GEMM (FP16 inputs, FP32 accumulation), automatically
//         transposing tall matrices (R > C) so the Gram matrix A = X @ X^T is
//         always min(R,C) x min(R,C) (16x-20x fewer NS FLOPs on wk/wv/w2!).
//       * Moonlight RMS update scaling: 0.2 * sqrt(max(R, C)), aligning Muon's
//         update RMS with AdamW so a single LR schedule transfers cleanly.
//       * Decoupled weight decay on FP32 master weights + cast back to FP16.
//   - 1D params (RMSNorm / QK-Norm gains) & tied Embeddings: MultiTensorAdamW
//       * Reuses the existing single-launch `multi_tensor_adamw_launch`.
//   - Global L2 gradient norm, clipping, and NaN/Inf skip run across ALL
//     parameters (Muon + AdamW combined) with GPU-gated zero-bubble skip.
// =============================================================================

#include "cuda/cuda_tensor.h"
#include "cuda/cuda_context.h"
#include "cuda/cuda_kernels.cuh"
#include "transformer/train_step.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cuda {

#define MUON_CUDA_CHECK(call) do {                                            \
    cudaError_t _err = (call);                                                \
    if (_err != cudaSuccess) {                                                \
        fprintf(stderr, "[FATAL][MUON] CUDA error %s (%d) at %s:%d in %s\n",  \
                cudaGetErrorString(_err), (int)_err, __FILE__, __LINE__, #call); \
        std::abort();                                                         \
    }                                                                         \
} while (0)

#define MUON_CUBLAS_CHECK(call) do {                                          \
    cublasStatus_t _st = (call);                                              \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                       \
        fprintf(stderr, "[FATAL][MUON] cuBLAS error (%d) at %s:%d in %s\n",   \
                (int)_st, __FILE__, __LINE__, #call);                         \
        std::abort();                                                         \
    }                                                                         \
} while (0)

// Newton-Schulz working precision:
//   - USE_BF16 (sm_80+): BF16 Tensor Core GEMMs (8-bit exponent prevents underflow)
//   - !USE_BF16 (FP16 builds like T4/V100): FP32 GEMMs (prevents FP16 subnormal
//     flushing of A = X@X^T and A@A for large hidden matrices).
#ifdef USE_BF16
using muon_ns_t = act_t;
static constexpr cudaDataType_t kMuonNsCublasDType = CUDA_R_16BF;
static constexpr cublasGemmAlgo_t kMuonNsGemmAlgo  = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
__device__ __forceinline__ muon_ns_t f32_to_muon_ns(float v) { return float2act(v); }
__device__ __forceinline__ float     muon_ns_to_f32(muon_ns_t v) { return act2float(v); }
#else
using muon_ns_t = float;
static constexpr cudaDataType_t kMuonNsCublasDType = CUDA_R_32F;
static constexpr cublasGemmAlgo_t kMuonNsGemmAlgo  = CUBLAS_GEMM_DEFAULT;
__device__ __forceinline__ muon_ns_t f32_to_muon_ns(float v) { return v; }
__device__ __forceinline__ float     muon_ns_to_f32(muon_ns_t v) { return v; }
#endif

// ─── Device helpers (self-contained warp/block sum for Muon Frobenius norm) ─
__device__ __forceinline__ float muon_block_reduce_sum(float val, float* shared, int tid) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, off);
    if (lane == 0) shared[warp] = val;
    __syncthreads();
    const int num_warps = blockDim.x >> 5;
    val = (tid < num_warps) ? shared[tid] : 0.0f;
    if (warp == 0) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            val += __shfl_down_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ bool muon_compute_grad_scale(
    const float* d_norm_sq, const unsigned int* d_nan_inf,
    float inv_loss_scale, float max_grad_norm, float& out_scale)
{
    if (d_nan_inf && (d_nan_inf[0] > 0u || d_nan_inf[1] > 0u)) return false;
    float norm_sq = d_norm_sq ? d_norm_sq[0] : 0.0f;
    if (!isfinite(norm_sq)) return false;
    float global_norm = sqrtf(norm_sq);
    float clip_coef = (max_grad_norm > 0.0f && global_norm > max_grad_norm)
                    ? (max_grad_norm / (global_norm + 1e-6f))
                    : 1.0f;
    out_scale = inv_loss_scale * clip_coef;
    return true;
}

// ─── Kernel 1: GPU-gated Nesterov lookahead + Frobenius norm^2 ─────────────
// Reads `m_buf` read-only here; `m_buf` is committed in Kernel 2 ONLY after
// `d_frob_sq` is verified finite, preventing momentum pollution on overflow.
__global__ void muon_nesterov_norm_kernel(
    const act_t* __restrict__ grad,
    const float* __restrict__ m_buf,
    float*       __restrict__ u_out,
    float*       __restrict__ d_frob_sq,
    size_t                    numel,
    float                     beta,
    float                     inv_loss_scale,
    float                     max_grad_norm,
    const float* __restrict__ d_norm_sq,
    const unsigned int* __restrict__ d_nan_inf)
{
    __shared__ int   s_ok;
    __shared__ float s_gscale;
    __shared__ float s_red[32];
    const int tid = threadIdx.x;
    if (tid == 0) {
        float gs = 0.0f;
        s_ok     = muon_compute_grad_scale(d_norm_sq, d_nan_inf, inv_loss_scale, max_grad_norm, gs) ? 1 : 0;
        s_gscale = gs;
    }
    __syncthreads();
    if (!s_ok) return;

    const float gscale = s_gscale;
    const float one_minus_beta = 1.0f - beta;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    float local_sq = 0.0f;

    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < numel; i += stride) {
        float g  = act2float(grad[i]) * gscale;
        float mv = beta * m_buf[i] + one_minus_beta * g;
        // Nesterov lookahead direction (identical to `g + beta*(beta*m + g)` up to
        // positive constant (1 - beta), which cancels identically after Frobenius norm)
        float u  = one_minus_beta * g + beta * mv;
        u_out[i] = u;
        local_sq += u * u;
    }

    float block_sq = muon_block_reduce_sum(local_sq, s_red, tid);
    if (tid == 0 && (block_sq > 0.0f || !isfinite(block_sq))) {
        atomicAdd(d_frob_sq, block_sq);
    }
}

// ─── Kernel 2: Commit m_buf (if finite) + Normalize U -> X_0 (muon_ns_t) ───
__global__ void muon_norm_cast_kernel(
    const act_t*  __restrict__ grad,
    float*        __restrict__ m_buf,
    const float*  __restrict__ u_in,
    muon_ns_t*    __restrict__ x_out,
    const float*  __restrict__ d_frob_sq,
    int                        R,
    int                        C,
    bool                       transposed,
    float                      beta,
    float                      inv_loss_scale,
    float                      max_grad_norm,
    const float*  __restrict__ d_norm_sq,
    const unsigned int* __restrict__ d_nan_inf)
{
    __shared__ int   s_commit_m;
    __shared__ int   s_has_norm;
    __shared__ float s_gscale;
    __shared__ float s_inv_frob;
    if (threadIdx.x == 0) {
        float gs = 0.0f;
        bool ok_global = muon_compute_grad_scale(d_norm_sq, d_nan_inf, inv_loss_scale, max_grad_norm, gs);
        float fsq = d_frob_sq ? d_frob_sq[0] : 0.0f;
        bool finite_frob = isfinite(fsq);
        s_commit_m = (ok_global && finite_frob) ? 1 : 0;
        s_has_norm = (ok_global && finite_frob && fsq > 0.0f) ? 1 : 0;
        s_gscale   = gs;
        s_inv_frob = s_has_norm ? rsqrtf(fsq + 1e-14f) : 0.0f;
    }
    __syncthreads();

    const size_t numel  = (size_t)R * (size_t)C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const float  one_minus_beta = 1.0f - beta;

    if (s_commit_m) {
        const float gscale = s_gscale;
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            float g = act2float(grad[i]) * gscale;
            m_buf[i] = beta * m_buf[i] + one_minus_beta * g;
        }
    }

    if (!s_has_norm) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride)
            x_out[i] = f32_to_muon_ns(0.0f);
        return;
    }

    const float inv_frob = s_inv_frob;
    if (!transposed) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride)
            x_out[i] = f32_to_muon_ns(u_in[i] * inv_frob);
    } else {
        // u_in is [R, C], x_out is [C, R] (M=C <= N=R)
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            int r = (int)(i / (size_t)C);
            int c = (int)(i - (size_t)r * (size_t)C);
            x_out[(size_t)c * (size_t)R + (size_t)r] = f32_to_muon_ns(u_in[i] * inv_frob);
        }
    }
}

// ─── Kernel 2b: Prepare B_init = A + (a/b)*I for fused quintic NS ─────────
// Keeps every off-diagonal element of A bit-identical while folding the `a * X`
// term into B = c * (A @ A) + b * (A + (a/b) * I) = a*I + b*A + c*A^2 inside
// FP32 cuBLAS accumulation. Eliminates 100% of `cur_X -> next_X` D2D copies and
// allows `X_next = B @ X` to run with `beta = 0.0f`.
__global__ void muon_prep_B_with_diag_kernel(
    const muon_ns_t* __restrict__ A,
    muon_ns_t*       __restrict__ B,
    int                           M,
    int                           batch_cnt,
    float                         diag_shift)
{
    const size_t mm     = (size_t)M * (size_t)M;
    const size_t total  = (size_t)batch_cnt * mm;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const size_t rem = idx % mm;
        const int r = (int)(rem / (size_t)M);
        const int c = (int)(rem - (size_t)r * (size_t)M);
        if (r == c) {
            B[idx] = f32_to_muon_ns(muon_ns_to_f32(A[idx]) + diag_shift);
        } else {
            B[idx] = A[idx];
        }
    }
}

// ─── Kernel 3: Moonlight RMS-scaled weight decay + master/param update ─────
// Applies decoupled weight decay even when `d_frob_sq == 0.0f` (valid zero grad),
// while skipping entirely on NaN/Inf in global grad norm or Frobenius norm.
__global__ void muon_apply_update_kernel(
    act_t*           __restrict__ param,
    float*           __restrict__ master_param,
    const muon_ns_t* __restrict__ x_ortho,
    const float*     __restrict__ d_frob_sq,
    int                           R,
    int                           C,
    bool                          transposed,
    float                         lr_muon,
    float                         wd_eff,
    float                         rms_scale,
    const float*     __restrict__ d_norm_sq,
    const unsigned int* __restrict__ d_nan_inf)
{
    __shared__ int s_ok;
    __shared__ int s_has_ortho;
    if (threadIdx.x == 0) {
        bool bad = (d_nan_inf && (d_nan_inf[0] > 0u || d_nan_inf[1] > 0u))
                || (d_norm_sq && !isfinite(d_norm_sq[0]));
        float fsq = d_frob_sq ? d_frob_sq[0] : 0.0f;
        bool finite_fsq = isfinite(fsq);
        s_ok        = (!bad && finite_fsq) ? 1 : 0;
        s_has_ortho = (!bad && finite_fsq && fsq > 0.0f) ? 1 : 0;
    }
    __syncthreads();
    if (!s_ok) return;

    const size_t numel  = (size_t)R * (size_t)C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const float  decay  = 1.0f - lr_muon * wd_eff;
    const float  step_s = lr_muon * rms_scale;

    if (!s_has_ortho) {
        if (wd_eff != 0.0f) {
            for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
                float mp = master_param[i] * decay;
                master_param[i] = mp;
                param[i]        = float2act(mp);
            }
        }
        return;
    }

    if (!transposed) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            float xv = muon_ns_to_f32(x_ortho[i]);
            float mp = master_param[i] * decay - step_s * xv;
            master_param[i] = mp;
            param[i]        = float2act(mp);
        }
    } else {
        // x_ortho is [C, R], param/master_param is [R, C]
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            int r = (int)(i / (size_t)C);
            int c = (int)(i - (size_t)r * (size_t)C);
            float xv = muon_ns_to_f32(x_ortho[(size_t)c * (size_t)R + (size_t)r]);
            float mp = master_param[i] * decay - step_s * xv;
            master_param[i] = mp;
            param[i]        = float2act(mp);
        }
    }
}

// =============================================================================
// MultiTensorMuonAdamW — Unified Hybrid Optimizer
// =============================================================================
class MultiTensorMuonAdamW {
public:
    static constexpr uint32_t kChunkElems = 65536u;
    static constexpr int      kMaxNsBatch = 32;

    struct MuonEntry {
        size_t tensor_idx;
        int    R;
        int    C;
        float  wd_mult;
    };

    std::vector<MultiTensorParamMeta> h_metas;
    std::vector<MultiTensorChunk>     h_all_chunks;
    std::vector<MultiTensorChunk>     h_adamw_chunks;
    std::vector<MuonEntry>            muon_entries;
    std::vector<size_t>               muon_exec_order_; // indices into muon_entries grouped by (M, N)

    MultiTensorParamMeta* d_metas        = nullptr;
    MultiTensorChunk*     d_all_chunks   = nullptr;
    MultiTensorChunk*     d_adamw_chunks = nullptr;
    float*                d_norm_sq      = nullptr; // [1] FP32 global unscaled L2 norm^2
    unsigned int*         d_nan_inf      = nullptr; // [2] uint32: [0]=nan_cnt, [1]=inf_cnt
    cudaEvent_t           stats_event    = nullptr;

    // Reusable Newton-Schulz scratch (sized to single largest 2D matrix; smaller
    // identical-(M, N) matrices pack K-wide inside the same buffer with 0 extra VRAM!)
    float*     d_U        = nullptr; // [max_numel] FP32
    muon_ns_t* d_X        = nullptr; // [max_numel] BF16 (sm_80+) or FP32 (FP16 builds)
    muon_ns_t* d_X_next   = nullptr; // [max_numel] BF16 or FP32
    muon_ns_t* d_A        = nullptr; // [max_M * max_M] BF16 or FP32
    muon_ns_t* d_B        = nullptr; // [max_M * max_M] BF16 or FP32
    float*     d_frob_sq  = nullptr; // [kMaxNsBatch] FP32
    size_t     max_numel_ = 0;
    int        max_M_     = 0;

    bool         stats_staged_      = false;
    bool         last_stats_read_   = false;
    bool         last_stats_bad_    = false;
    cudaStream_t last_stats_stream_ = nullptr;

    // Canonical partition rule: internal 2D hidden weights (wq..w3) use Muon;
    // embeddings (idx == 0) and all 1D norm gains use AdamW.
    static inline bool is_muon_param(size_t idx, const CudaTensor& p, int n_layers) {
        if (idx == 0) return false;
        const size_t body_end = 1 + (size_t)n_layers * (size_t)ts::kLayerParams;
        if (idx >= body_end) return false;
        const size_t local_idx = (idx - 1) % (size_t)ts::kLayerParams;
        // 0:wq, 1:wk, 2:wv, 3:wo, 4:w1, 5:w2, 6:w3
        return (local_idx < 7) && (p.ndim == 2) && (p.shape[0] > 1) && (p.shape[1] > 1);
    }

    void destroy() {
        const bool unloading = (cudaPeekAtLastError() == cudaErrorCudartUnloading);
        if (!unloading) {
            if (d_metas)        cudaFree(d_metas);
            if (d_all_chunks)   cudaFree(d_all_chunks);
            if (d_adamw_chunks) cudaFree(d_adamw_chunks);
            if (d_norm_sq)      cudaFree(d_norm_sq);
            if (d_nan_inf)      cudaFree(d_nan_inf);
            if (stats_event)    cudaEventDestroy(stats_event);
            if (d_U)            cudaFree(d_U);
            if (d_X)            cudaFree(d_X);
            if (d_X_next)       cudaFree(d_X_next);
            if (d_A)            cudaFree(d_A);
            if (d_B)            cudaFree(d_B);
            if (d_frob_sq)      cudaFree(d_frob_sq);
        }
        d_metas        = nullptr;
        d_all_chunks   = nullptr;
        d_adamw_chunks = nullptr;
        d_norm_sq      = nullptr;
        d_nan_inf      = nullptr;
        stats_event    = nullptr;
        d_U            = nullptr;
        d_X            = nullptr;
        d_X_next       = nullptr;
        d_A            = nullptr;
        d_B            = nullptr;
        d_frob_sq      = nullptr;
        h_metas.clear();
        h_all_chunks.clear();
        h_adamw_chunks.clear();
        muon_entries.clear();
        muon_exec_order_.clear();
        max_numel_ = 0;
        max_M_ = 0;
        stats_staged_ = false;
        last_stats_read_ = false;
        last_stats_bad_ = false;
        last_stats_stream_ = nullptr;
    }

    ~MultiTensorMuonAdamW() { destroy(); }

    void init(std::vector<CudaTensor>&        params,
              std::vector<CudaTensor>&        master,
              std::vector<CudaTensor>&        opt_m,
              std::vector<CudaTensor>&        opt_v,
              const std::vector<CudaTensor*>& grad_ptrs,
              const std::vector<float>&       wd_mults,
              int                             n_layers)
    {
        destroy();
        const size_t nt = params.size();
        h_metas.resize(nt);
        h_all_chunks.reserve(8192);
        h_adamw_chunks.reserve(2048);
        muon_entries.reserve((size_t)n_layers * 7);

        uint64_t muon_params_cnt  = 0;
        uint64_t adamw_params_cnt = 0;

        for (size_t i = 0; i < nt; i++) {
            const bool use_muon = is_muon_param(i, params[i], n_layers);

            MultiTensorParamMeta m{};
            m.param        = (act_t*)params[i].data;
            m.master_param = (float*)master[i].data;
            m.m            = (float*)opt_m[i].data;
            m.v            = (opt_v[i].data) ? (float*)opt_v[i].data : nullptr;
            m.grad         = (const act_t*)grad_ptrs[i]->data;
            m.numel        = params[i].numel();
            m.wd_mult      = wd_mults[i];
            m.pad_         = 0.0f;
            h_metas[i]     = m;

            size_t total = m.numel;
            size_t off   = 0;
            while (off < total) {
                uint32_t cnt = (total - off > (size_t)kChunkElems)
                             ? kChunkElems
                             : (uint32_t)(total - off);
                MultiTensorChunk ch{};
                ch.tensor_idx  = (uint32_t)i;
                ch.elem_offset = (uint32_t)off;
                ch.elem_count  = cnt;
                ch.pad_        = 0u;
                h_all_chunks.push_back(ch);
                if (!use_muon) h_adamw_chunks.push_back(ch);
                off += cnt;
            }

            if (use_muon) {
                int R = (int)params[i].shape[0];
                int C = (int)params[i].shape[1];
                muon_entries.push_back({i, R, C, wd_mults[i]});
                max_numel_ = std::max(max_numel_, total);
                max_M_     = std::max(max_M_, std::min(R, C));
                muon_params_cnt += total;
            } else {
                adamw_params_cnt += total;
            }
        }

        if (!h_metas.empty())
            MUON_CUDA_CHECK(cudaMalloc(&d_metas, h_metas.size() * sizeof(MultiTensorParamMeta)));
        if (!h_all_chunks.empty())
            MUON_CUDA_CHECK(cudaMalloc(&d_all_chunks, h_all_chunks.size() * sizeof(MultiTensorChunk)));
        if (!h_adamw_chunks.empty())
            MUON_CUDA_CHECK(cudaMalloc(&d_adamw_chunks, h_adamw_chunks.size() * sizeof(MultiTensorChunk)));
        MUON_CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
        MUON_CUDA_CHECK(cudaMalloc(&d_nan_inf, 2 * sizeof(unsigned int)));
        MUON_CUDA_CHECK(cudaEventCreateWithFlags(&stats_event, cudaEventDisableTiming));

        if (!h_metas.empty())
            MUON_CUDA_CHECK(cudaMemcpy(d_metas, h_metas.data(), h_metas.size() * sizeof(MultiTensorParamMeta), cudaMemcpyHostToDevice));
        if (!h_all_chunks.empty())
            MUON_CUDA_CHECK(cudaMemcpy(d_all_chunks, h_all_chunks.data(), h_all_chunks.size() * sizeof(MultiTensorChunk), cudaMemcpyHostToDevice));
        if (!h_adamw_chunks.empty())
            MUON_CUDA_CHECK(cudaMemcpy(d_adamw_chunks, h_adamw_chunks.data(), h_adamw_chunks.size() * sizeof(MultiTensorChunk), cudaMemcpyHostToDevice));

        // Group Muon execution order by (M=min(R,C), N=max(R,C)) so identical-shape
        // matrices can run via cublasGemmStridedBatchedEx inside the existing workspace.
        muon_exec_order_.resize(muon_entries.size());
        for (size_t i = 0; i < muon_entries.size(); i++) muon_exec_order_[i] = i;
        std::sort(muon_exec_order_.begin(), muon_exec_order_.end(), [&](size_t ia, size_t ib) {
            const auto& a = muon_entries[ia];
            const auto& b = muon_entries[ib];
            const int ma = std::min(a.R, a.C), na = std::max(a.R, a.C);
            const int mb = std::min(b.R, b.C), nb = std::max(b.R, b.C);
            if (ma != mb) return ma < mb;
            if (na != nb) return na < nb;
            return a.tensor_idx < b.tensor_idx;
        });

        // Allocate single reusable Newton-Schulz workspace
        if (max_numel_ > 0 && max_M_ > 0) {
            MUON_CUDA_CHECK(cudaMalloc(&d_U,       max_numel_ * sizeof(float)));
            MUON_CUDA_CHECK(cudaMalloc(&d_X,       max_numel_ * sizeof(muon_ns_t)));
            MUON_CUDA_CHECK(cudaMalloc(&d_X_next,  max_numel_ * sizeof(muon_ns_t)));
            MUON_CUDA_CHECK(cudaMalloc(&d_A,       (size_t)max_M_ * (size_t)max_M_ * sizeof(muon_ns_t)));
            MUON_CUDA_CHECK(cudaMalloc(&d_B,       (size_t)max_M_ * (size_t)max_M_ * sizeof(muon_ns_t)));
            MUON_CUDA_CHECK(cudaMalloc(&d_frob_sq, (size_t)kMaxNsBatch * sizeof(float)));
        }

        const double ws_mb = (max_numel_ * (sizeof(float) + 2 * sizeof(muon_ns_t))
                            + 2ULL * (size_t)max_M_ * (size_t)max_M_ * sizeof(muon_ns_t)) / (1024.0 * 1024.0);
        printf("[MUON] Hybrid optimizer ready: Muon=%zu tensors (%.2fM params) | "
               "AdamW=%zu tensors (%.2fM params) | NS workspace=%.1f MiB (%s)\n",
               muon_entries.size(), muon_params_cnt / 1e6,
               nt - muon_entries.size(), adamw_params_cnt / 1e6, ws_mb,
#ifdef USE_BF16
               "BF16"
#else
               "FP32"
#endif
        );
    }

    void sync_pointers_if_needed(std::vector<CudaTensor>&        params,
                                 std::vector<CudaTensor>&        master,
                                 std::vector<CudaTensor>&        opt_m,
                                 std::vector<CudaTensor>&        opt_v,
                                 const std::vector<CudaTensor*>& grad_ptrs)
    {
        bool dirty = false;
        const size_t nt = h_metas.size();
        for (size_t i = 0; i < nt; i++) {
            act_t*       p  = (act_t*)params[i].data;
            float*        mp = (float*)master[i].data;
            float*        m  = (float*)opt_m[i].data;
            float*        v  = (opt_v[i].data) ? (float*)opt_v[i].data : nullptr;
            const act_t* g  = (const act_t*)grad_ptrs[i]->data;
            if (h_metas[i].param != p || h_metas[i].master_param != mp ||
                h_metas[i].m != m     || h_metas[i].v != v             ||
                h_metas[i].grad != g) {
                h_metas[i].param        = p;
                h_metas[i].master_param = mp;
                h_metas[i].m            = m;
                h_metas[i].v            = v;
                h_metas[i].grad         = g;
                dirty = true;
            }
        }
        if (dirty && d_metas) {
            ctx.copy_h2d_async(d_metas, h_metas.data(),
                               h_metas.size() * sizeof(MultiTensorParamMeta));
        }
    }

    void launch_grad_norm_and_check(float loss_scale, bool stage_stats_d2h,
                                    cudaStream_t stream = ctx.compute_stream)
    {
        float inv_scale = (loss_scale != 0.0f) ? (1.0f / loss_scale) : 1.0f;
        multi_tensor_grad_norm_nan_launch(
            d_metas, d_all_chunks, (int)h_all_chunks.size(),
            inv_scale, d_norm_sq, d_nan_inf, stream);

        last_stats_stream_ = stream;
        last_stats_read_   = false;
        last_stats_bad_    = false;
        stats_staged_      = false;

        if (stage_stats_d2h && ctx.pinned_scalars && ctx.pinned_counters && stats_event) {
            MUON_CUDA_CHECK(cudaMemcpyAsync(&ctx.pinned_scalars[0], d_norm_sq, sizeof(float),
                                            cudaMemcpyDeviceToHost, stream));
            MUON_CUDA_CHECK(cudaMemcpyAsync(&ctx.pinned_counters[0], d_nan_inf, 2 * sizeof(unsigned int),
                                            cudaMemcpyDeviceToHost, stream));
            MUON_CUDA_CHECK(cudaEventRecord(stats_event, stream));
            stats_staged_ = true;
        }
    }

    void wait_and_read_stats(float& out_global_norm, unsigned int& out_nan, unsigned int& out_inf) {
        if (stats_staged_ && ctx.pinned_scalars && ctx.pinned_counters && stats_event) {
            MUON_CUDA_CHECK(cudaEventSynchronize(stats_event));
            out_global_norm = std::sqrt(ctx.pinned_scalars[0]);
            out_nan         = ctx.pinned_counters[0];
            out_inf         = ctx.pinned_counters[1];
        } else {
            if (last_stats_stream_) MUON_CUDA_CHECK(cudaStreamSynchronize(last_stats_stream_));
            float h_sq = 0.0f;
            unsigned int h_ni[2] = {0u, 0u};
            MUON_CUDA_CHECK(cudaMemcpy(&h_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
            MUON_CUDA_CHECK(cudaMemcpy(h_ni,  d_nan_inf, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
            out_global_norm = std::sqrt(h_sq);
            out_nan         = h_ni[0];
            out_inf         = h_ni[1];
        }
        last_stats_read_ = true;
        last_stats_bad_  = (out_nan > 0u || out_inf > 0u || !std::isfinite(out_global_norm));
    }

    // Launch hybrid step:
    //   1. Multi-tensor AdamW on all 1D/embedding tensors (1 kernel launch)
    //   2. Muon (Nesterov + 5-step quintic Newton-Schulz + Moonlight RMS scale) on all 2D hidden weights
    void launch_step(float lr_adamw, float lr_muon,
                     float beta1, float beta2, float eps, float wd,
                     float muon_beta, int muon_ns_steps,
                     int step, float loss_scale, float max_grad_norm,
                     cudaStream_t stream = ctx.compute_stream)
    {
        // Fast host-side skip when wait_and_read_stats() already observed NaN/Inf,
        // avoiding ~2,700+ wasted Newton-Schulz cuBLAS GEMMs and D2D copies.
        if (last_stats_read_ && last_stats_bad_) {
            return;
        }

        const float inv_scale = (loss_scale != 0.0f) ? (1.0f / loss_scale) : 1.0f;

        // 1. AdamW group (embeddings + all RMSNorm / QK-Norm gains)
        if (!h_adamw_chunks.empty()) {
            multi_tensor_adamw_launch(
                d_metas, d_adamw_chunks, (int)h_adamw_chunks.size(),
                lr_adamw, beta1, beta2, eps, wd, step,
                inv_scale, max_grad_norm, d_norm_sq, d_nan_inf, stream);
        }

        if (muon_entries.empty()) return;

        // Bind cuBLAS handle to `stream` so NS GEMMs never race with kernel launches
        cudaStream_t prev_cublas_stream = nullptr;
        MUON_CUBLAS_CHECK(cublasGetStream(ctx.cublas_handle, &prev_cublas_stream));
        if (prev_cublas_stream != stream) {
            MUON_CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle, stream));
        }

        // 2. Muon group (all internal 2D hidden matrices, grouped by (M, N))
        // Quintic Newton-Schulz coefficients (Keller Jordan / Moonlight)
        constexpr float kNS_a =  3.4445f;
        constexpr float kNS_b = -4.7750f;
        constexpr float kNS_c =  2.0315f;
        constexpr float kNS_diag_shift = kNS_a / kNS_b; // -0.72136126f: b*(A + (a/b)*I) + c*A^2 = a*I + b*A + c*A^2
        const float one  = 1.0f;
        const float zero = 0.0f;
        const int   ns_iters = (muon_ns_steps > 0) ? muon_ns_steps : 5;
        const int   sm       = (ctx.sm_count > 0) ? ctx.sm_count : 80;
        const int   max_grid = std::min(1024, std::max(256, sm * 4));
        const size_t cap_A_elems = (size_t)max_M_ * (size_t)max_M_;

        const size_t n_entries = muon_exec_order_.size();
        size_t pos = 0;
        while (pos < n_entries) {
            const auto& first_e = muon_entries[muon_exec_order_[pos]];
            const int M = std::min(first_e.R, first_e.C); // always M <= N
            const int N = std::max(first_e.R, first_e.C);
            const size_t mn = (size_t)M * (size_t)N;
            const size_t mm = (size_t)M * (size_t)M;

            // Find contiguous run sharing identical (M, N)
            size_t run_end = pos + 1;
            while (run_end < n_entries) {
                const auto& ne = muon_entries[muon_exec_order_[run_end]];
                if (std::min(ne.R, ne.C) != M || std::max(ne.R, ne.C) != N) break;
                run_end++;
            }

            // Pack up to `max_b` matrices simultaneously inside the already-allocated workspace (0 extra VRAM)
            const size_t cap_x = (mn > 0) ? (max_numel_ / mn) : 1;
            const size_t cap_a = (mm > 0) ? (cap_A_elems / mm) : 1;
            const int    max_b = (int)std::max<size_t>(
                1, std::min<size_t>((size_t)kMaxNsBatch, std::min(cap_x, cap_a)));
            const int    grid  = (int)std::min<size_t>((size_t)max_grid, (mn + 255) / 256);

            for (size_t chunk_beg = pos; chunk_beg < run_end; chunk_beg += (size_t)max_b) {
                const int K = (int)std::min<size_t>((size_t)max_b, run_end - chunk_beg);

                // (a) Nesterov lookahead + Frobenius norm^2 for all K matrices in this batch
                MUON_CUDA_CHECK(cudaMemsetAsync(d_frob_sq, 0, (size_t)K * sizeof(float), stream));
                for (int k = 0; k < K; k++) {
                    const auto& e    = muon_entries[muon_exec_order_[chunk_beg + (size_t)k]];
                    const auto& meta = h_metas[e.tensor_idx];
                    muon_nesterov_norm_kernel<<<grid, 256, 0, stream>>>(
                        meta.grad, meta.m, d_U + (size_t)k * mn, d_frob_sq + k, mn,
                        muon_beta, inv_scale, max_grad_norm, d_norm_sq, d_nan_inf);
                }

                // (b) Commit m_buf (if finite) + Normalize U -> X_0 [M, N] (fused transpose if R > C)
                muon_ns_t* cur_X  = d_X;
                muon_ns_t* next_X = d_X_next;
                for (int k = 0; k < K; k++) {
                    const auto& e    = muon_entries[muon_exec_order_[chunk_beg + (size_t)k]];
                    const auto& meta = h_metas[e.tensor_idx];
                    const bool transposed = (e.R > e.C);
                    muon_norm_cast_kernel<<<grid, 256, 0, stream>>>(
                        meta.grad, meta.m, d_U + (size_t)k * mn, cur_X + (size_t)k * mn,
                        d_frob_sq + k, e.R, e.C, transposed,
                        muon_beta, inv_scale, max_grad_norm, d_norm_sq, d_nan_inf);
                }

                // (c) 5-step quintic Newton-Schulz via cuBLAS (fused a*I + b*A + c*A^2, zero next_X D2D copy):
                //       A      = X @ X^T                        [M, M]
                //       B_init = A + (a/b) * I                  [M, M]
                //       B      = c * (A @ A) + b * B_init       [M, M]  (== a*I + b*A + c*A^2)
                //       X_next = B @ X                          [M, N]  (beta = 0.0f!)
                const size_t total_mm = (size_t)K * mm;
                const int    b_grid   = (int)std::min<size_t>((size_t)max_grid, (total_mm + 255) / 256);
                for (int it = 0; it < ns_iters; it++) {
                    if (K == 1) {
                        MUON_CUBLAS_CHECK(cublasGemmEx(
                            ctx.cublas_handle,
                            CUBLAS_OP_T, CUBLAS_OP_N,
                            M, M, N,
                            &one,
                            cur_X, kMuonNsCublasDType, N,
                            cur_X, kMuonNsCublasDType, N,
                            &zero,
                            d_A, kMuonNsCublasDType, M,
                            CUBLAS_COMPUTE_32F, kMuonNsGemmAlgo));

                        muon_prep_B_with_diag_kernel<<<b_grid, 256, 0, stream>>>(
                            d_A, d_B, M, 1, kNS_diag_shift);

                        MUON_CUBLAS_CHECK(cublasGemmEx(
                            ctx.cublas_handle,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            M, M, M,
                            &kNS_c,
                            d_A, kMuonNsCublasDType, M,
                            d_A, kMuonNsCublasDType, M,
                            &kNS_b,
                            d_B, kMuonNsCublasDType, M,
                            CUBLAS_COMPUTE_32F, kMuonNsGemmAlgo));

                        MUON_CUBLAS_CHECK(cublasGemmEx(
                            ctx.cublas_handle,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            N, M, M,
                            &one,
                            cur_X,  kMuonNsCublasDType, N,
                            d_B,    kMuonNsCublasDType, M,
                            &zero,
                            next_X, kMuonNsCublasDType, N,
                            CUBLAS_COMPUTE_32F, kMuonNsGemmAlgo));
                    } else {
                        MUON_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            ctx.cublas_handle,
                            CUBLAS_OP_T, CUBLAS_OP_N,
                            M, M, N,
                            &one,
                            cur_X, kMuonNsCublasDType, N, (long long)mn,
                            cur_X, kMuonNsCublasDType, N, (long long)mn,
                            &zero,
                            d_A, kMuonNsCublasDType, M, (long long)mm,
                            K, CUBLAS_COMPUTE_32F, kMuonNsGemmAlgo));

                        muon_prep_B_with_diag_kernel<<<b_grid, 256, 0, stream>>>(
                            d_A, d_B, M, K, kNS_diag_shift);

                        MUON_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            ctx.cublas_handle,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            M, M, M,
                            &kNS_c,
                            d_A, kMuonNsCublasDType, M, (long long)mm,
                            d_A, kMuonNsCublasDType, M, (long long)mm,
                            &kNS_b,
                            d_B, kMuonNsCublasDType, M, (long long)mm,
                            K, CUBLAS_COMPUTE_32F, kMuonNsGemmAlgo));

                        MUON_CUBLAS_CHECK(cublasGemmStridedBatchedEx(
                            ctx.cublas_handle,
                            CUBLAS_OP_N, CUBLAS_OP_N,
                            N, M, M,
                            &one,
                            cur_X,  kMuonNsCublasDType, N, (long long)mn,
                            d_B,    kMuonNsCublasDType, M, (long long)mm,
                            &zero,
                            next_X, kMuonNsCublasDType, N, (long long)mn,
                            K, CUBLAS_COMPUTE_32F, kMuonNsGemmAlgo));
                    }

                    std::swap(cur_X, next_X);
                }

                // (d) Moonlight RMS scaling (0.2 * sqrt(max(R, C))) + decoupled weight decay update
                const float rms_scale = 0.2f * std::sqrt((float)N);
                for (int k = 0; k < K; k++) {
                    const auto& e    = muon_entries[muon_exec_order_[chunk_beg + (size_t)k]];
                    const auto& meta = h_metas[e.tensor_idx];
                    const bool transposed = (e.R > e.C);
                    muon_apply_update_kernel<<<grid, 256, 0, stream>>>(
                        meta.param, meta.master_param, cur_X + (size_t)k * mn, d_frob_sq + k,
                        e.R, e.C, transposed, lr_muon, wd * e.wd_mult, rms_scale,
                        d_norm_sq, d_nan_inf);
                }
            }

            pos = run_end;
        }

        if (prev_cublas_stream != stream) {
            MUON_CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle, prev_cublas_stream));
        }
    }
};

} // namespace cuda
