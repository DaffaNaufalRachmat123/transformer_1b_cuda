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
#include <vector>

namespace cuda {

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
    if (d_nan_inf && (d_nan_inf[0] + d_nan_inf[1]) > 0u) return false;
    float norm_sq = d_norm_sq ? d_norm_sq[0] : 0.0f;
    if (!isfinite(norm_sq)) return false;
    float global_norm = sqrtf(norm_sq);
    float clip_coef = (max_grad_norm > 0.0f && global_norm > max_grad_norm)
                    ? (max_grad_norm / (global_norm + 1e-6f))
                    : 1.0f;
    out_scale = inv_loss_scale * clip_coef;
    return true;
}

// ─── Kernel 1: GPU-gated Nesterov momentum update + Frobenius norm^2 ───────
__global__ void muon_nesterov_norm_kernel(
    const act_t* __restrict__ grad,
    float*        __restrict__ m_buf,
    float*        __restrict__ u_out,
    float*        __restrict__ d_frob_sq,
    size_t                     numel,
    float                      beta,
    float                      inv_loss_scale,
    float                      max_grad_norm,
    const float*  __restrict__ d_norm_sq,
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
        m_buf[i] = mv;
        // Nesterov lookahead direction (identical to `g + beta*(beta*m + g)` up to
        // positive constant (1 - beta), which cancels identically after Frobenius norm)
        float u  = one_minus_beta * g + beta * mv;
        u_out[i] = u;
        local_sq += u * u;
    }

    float block_sq = muon_block_reduce_sum(local_sq, s_red, tid);
    if (tid == 0 && block_sq > 0.0f) {
        atomicAdd(d_frob_sq, block_sq);
    }
}

// ─── Kernel 2: Normalize U -> X_0 (FP16) with fused transpose when R > C ───
__global__ void muon_norm_cast_kernel(
    const float* __restrict__ u_in,
    act_t*      __restrict__ x_out,
    const float* __restrict__ d_frob_sq,
    int                       R,
    int                       C,
    bool                      transposed,
    const float* __restrict__ d_norm_sq,
    const unsigned int* __restrict__ d_nan_inf)
{
    __shared__ int   s_valid;
    __shared__ float s_inv_frob;
    if (threadIdx.x == 0) {
        bool bad = (d_nan_inf && (d_nan_inf[0] + d_nan_inf[1]) > 0u)
                || (d_norm_sq && !isfinite(d_norm_sq[0]));
        float fsq = d_frob_sq ? d_frob_sq[0] : 0.0f;
        if (bad || !isfinite(fsq) || fsq <= 0.0f) {
            s_valid    = 0;
            s_inv_frob = 0.0f;
        } else {
            s_valid    = 1;
            s_inv_frob = rsqrtf(fsq + 1e-14f);
        }
    }
    __syncthreads();

    const size_t numel  = (size_t)R * (size_t)C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if (!s_valid) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride)
            x_out[i] = float2act(0.0f);
        return;
    }

    const float inv_frob = s_inv_frob;
    if (!transposed) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride)
            x_out[i] = float2act(u_in[i] * inv_frob);
    } else {
        // u_in is [R, C], x_out is [C, R] (M=C <= N=R)
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            int r = (int)(i / (size_t)C);
            int c = (int)(i - (size_t)r * (size_t)C);
            x_out[(size_t)c * (size_t)R + (size_t)r] = float2act(u_in[i] * inv_frob);
        }
    }
}

// ─── Kernel 3: Moonlight RMS-scaled weight decay + master/param update ─────
__global__ void muon_apply_update_kernel(
    act_t*       __restrict__ param,
    float*        __restrict__ master_param,
    const act_t* __restrict__ x_ortho,
    const float*  __restrict__ d_frob_sq,
    int                        R,
    int                        C,
    bool                       transposed,
    float                      lr_muon,
    float                      wd_eff,
    float                      rms_scale,
    const float*  __restrict__ d_norm_sq,
    const unsigned int* __restrict__ d_nan_inf)
{
    __shared__ int s_ok;
    if (threadIdx.x == 0) {
        bool bad = (d_nan_inf && (d_nan_inf[0] + d_nan_inf[1]) > 0u)
                || (d_norm_sq && !isfinite(d_norm_sq[0]));
        float fsq = d_frob_sq ? d_frob_sq[0] : 0.0f;
        s_ok = (!bad && isfinite(fsq) && fsq > 0.0f) ? 1 : 0;
    }
    __syncthreads();
    if (!s_ok) return;

    const size_t numel  = (size_t)R * (size_t)C;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const float  decay  = 1.0f - lr_muon * wd_eff;
    const float  step_s = lr_muon * rms_scale;

    if (!transposed) {
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            float xv = act2float(x_ortho[i]);
            float mp = master_param[i] * decay - step_s * xv;
            master_param[i] = mp;
            param[i]        = float2act(mp);
        }
    } else {
        // x_ortho is [C, R], param/master_param is [R, C]
        for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
            int r = (int)(i / (size_t)C);
            int c = (int)(i - (size_t)r * (size_t)C);
            float xv = act2float(x_ortho[(size_t)c * (size_t)R + (size_t)r]);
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

    MultiTensorParamMeta* d_metas        = nullptr;
    MultiTensorChunk*     d_all_chunks   = nullptr;
    MultiTensorChunk*     d_adamw_chunks = nullptr;
    float*                d_norm_sq      = nullptr; // [1] FP32 global unscaled L2 norm^2
    unsigned int*         d_nan_inf      = nullptr; // [2] uint32: [0]=nan_cnt, [1]=inf_cnt
    cudaEvent_t           stats_event    = nullptr;

    // Reusable Newton-Schulz scratch (sized to single largest 2D matrix, ~79 MiB for 1B)
    float*  d_U        = nullptr; // [max_numel] FP32
    act_t* d_X        = nullptr; // [max_numel] FP16
    act_t* d_X_next   = nullptr; // [max_numel] FP16
    act_t* d_A        = nullptr; // [max_M * max_M] FP16
    act_t* d_B        = nullptr; // [max_M * max_M] FP16
    float*  d_frob_sq  = nullptr; // [1] FP32
    size_t  max_numel_ = 0;
    int     max_M_     = 0;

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
        if (d_metas)        { cudaFree(d_metas);        d_metas        = nullptr; }
        if (d_all_chunks)   { cudaFree(d_all_chunks);   d_all_chunks   = nullptr; }
        if (d_adamw_chunks) { cudaFree(d_adamw_chunks); d_adamw_chunks = nullptr; }
        if (d_norm_sq)      { cudaFree(d_norm_sq);      d_norm_sq      = nullptr; }
        if (d_nan_inf)      { cudaFree(d_nan_inf);      d_nan_inf      = nullptr; }
        if (stats_event)    { cudaEventDestroy(stats_event); stats_event = nullptr; }
        if (d_U)            { cudaFree(d_U);            d_U            = nullptr; }
        if (d_X)            { cudaFree(d_X);            d_X            = nullptr; }
        if (d_X_next)       { cudaFree(d_X_next);       d_X_next       = nullptr; }
        if (d_A)            { cudaFree(d_A);            d_A            = nullptr; }
        if (d_B)            { cudaFree(d_B);            d_B            = nullptr; }
        if (d_frob_sq)      { cudaFree(d_frob_sq);      d_frob_sq      = nullptr; }
        h_metas.clear();
        h_all_chunks.clear();
        h_adamw_chunks.clear();
        muon_entries.clear();
        max_numel_ = 0;
        max_M_ = 0;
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

        cudaMalloc(&d_metas,      h_metas.size()      * sizeof(MultiTensorParamMeta));
        cudaMalloc(&d_all_chunks, h_all_chunks.size() * sizeof(MultiTensorChunk));
        if (!h_adamw_chunks.empty())
            cudaMalloc(&d_adamw_chunks, h_adamw_chunks.size() * sizeof(MultiTensorChunk));
        cudaMalloc(&d_norm_sq, sizeof(float));
        cudaMalloc(&d_nan_inf, 2 * sizeof(unsigned int));
        cudaEventCreateWithFlags(&stats_event, cudaEventDisableTiming);

        cudaMemcpy(d_metas, h_metas.data(), h_metas.size() * sizeof(MultiTensorParamMeta), cudaMemcpyHostToDevice);
        cudaMemcpy(d_all_chunks, h_all_chunks.data(), h_all_chunks.size() * sizeof(MultiTensorChunk), cudaMemcpyHostToDevice);
        if (!h_adamw_chunks.empty())
            cudaMemcpy(d_adamw_chunks, h_adamw_chunks.data(), h_adamw_chunks.size() * sizeof(MultiTensorChunk), cudaMemcpyHostToDevice);

        // Allocate single reusable Newton-Schulz workspace
        if (max_numel_ > 0 && max_M_ > 0) {
            cudaMalloc(&d_U,       max_numel_ * sizeof(float));
            cudaMalloc(&d_X,       max_numel_ * sizeof(act_t));
            cudaMalloc(&d_X_next,  max_numel_ * sizeof(act_t));
            cudaMalloc(&d_A,       (size_t)max_M_ * (size_t)max_M_ * sizeof(act_t));
            cudaMalloc(&d_B,       (size_t)max_M_ * (size_t)max_M_ * sizeof(act_t));
            cudaMalloc(&d_frob_sq, sizeof(float));
        }

        const double ws_mb = (max_numel_ * (sizeof(float) + 2 * sizeof(act_t))
                            + 2ULL * (size_t)max_M_ * (size_t)max_M_ * sizeof(act_t)) / (1024.0 * 1024.0);
        printf("[MUON] Hybrid optimizer ready: Muon=%zu tensors (%.2fM params) | "
               "AdamW=%zu tensors (%.2fM params) | NS workspace=%.1f MiB\n",
               muon_entries.size(), muon_params_cnt / 1e6,
               nt - muon_entries.size(), adamw_params_cnt / 1e6, ws_mb);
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

        if (stage_stats_d2h && ctx.pinned_scalars && ctx.pinned_counters) {
            cudaMemcpyAsync(&ctx.pinned_scalars[0], d_norm_sq, sizeof(float),
                            cudaMemcpyDeviceToHost, stream);
            cudaMemcpyAsync(&ctx.pinned_counters[0], d_nan_inf, 2 * sizeof(unsigned int),
                            cudaMemcpyDeviceToHost, stream);
            cudaEventRecord(stats_event, stream);
        }
    }

    void wait_and_read_stats(float& out_global_norm, unsigned int& out_nan, unsigned int& out_inf) {
        if (ctx.pinned_scalars && ctx.pinned_counters && stats_event) {
            cudaEventSynchronize(stats_event);
            out_global_norm = std::sqrt(ctx.pinned_scalars[0]);
            out_nan         = ctx.pinned_counters[0];
            out_inf         = ctx.pinned_counters[1];
        } else {
            float h_sq = 0.0f;
            unsigned int h_ni[2] = {0u, 0u};
            cudaMemcpy(&h_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_ni,  d_nan_inf, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost);
            out_global_norm = std::sqrt(h_sq);
            out_nan         = h_ni[0];
            out_inf         = h_ni[1];
        }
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
        const float inv_scale = (loss_scale != 0.0f) ? (1.0f / loss_scale) : 1.0f;

        // 1. AdamW group (embeddings + all RMSNorm / QK-Norm gains)
        if (!h_adamw_chunks.empty()) {
            multi_tensor_adamw_launch(
                d_metas, d_adamw_chunks, (int)h_adamw_chunks.size(),
                lr_adamw, beta1, beta2, eps, wd, step,
                inv_scale, max_grad_norm, d_norm_sq, d_nan_inf, stream);
        }

        // 2. Muon group (all internal 2D hidden matrices)
        // Quintic Newton-Schulz coefficients (Keller Jordan / Moonlight)
        constexpr float kNS_a =  3.4445f;
        constexpr float kNS_b = -4.7750f;
        constexpr float kNS_c =  2.0315f;
        const float one  = 1.0f;
        const float zero = 0.0f;
        const int   ns_iters = (muon_ns_steps > 0) ? muon_ns_steps : 5;
        const int   sm       = (ctx.sm_count > 0) ? ctx.sm_count : 80;
        const int   max_grid = std::min(1024, std::max(256, sm * 4));

        for (const auto& e : muon_entries) {
            const auto& meta = h_metas[e.tensor_idx];
            const int   R    = e.R;
            const int   C    = e.C;
            const size_t numel = (size_t)R * (size_t)C;
            const bool  transposed = (R > C);
            const int   M    = transposed ? C : R; // always M <= N
            const int   N    = transposed ? R : C;
            const int   grid = (int)std::min<size_t>((size_t)max_grid, (numel + 255) / 256);

            // (a) Nesterov momentum update + Frobenius norm^2
            cudaMemsetAsync(d_frob_sq, 0, sizeof(float), stream);
            muon_nesterov_norm_kernel<<<grid, 256, 0, stream>>>(
                meta.grad, meta.m, d_U, d_frob_sq, numel,
                muon_beta, inv_scale, max_grad_norm, d_norm_sq, d_nan_inf);

            // (b) Normalize U -> X_0 [M, N] (FP16), fused transpose if R > C
            act_t* cur_X  = d_X;
            act_t* next_X = d_X_next;
            muon_norm_cast_kernel<<<grid, 256, 0, stream>>>(
                d_U, cur_X, d_frob_sq, R, C, transposed, d_norm_sq, d_nan_inf);

            // (c) 5-step quintic Newton-Schulz via cuBLAS TensorOp (FP16 inputs, FP32 accum):
            //       A      = X @ X^T                   [M, M]
            //       B      = b * A + c * (A @ A)       [M, M]
            //       X_next = a * X + B @ X             [M, N]
            const size_t mm_bytes = (size_t)M * (size_t)M * sizeof(act_t);
            const size_t mn_bytes = numel * sizeof(act_t);
            for (int it = 0; it < ns_iters; it++) {
                // A = X @ X^T  (row-major [M,N] @ [N,M] -> [M,M])
                cublasGemmEx(ctx.cublas_handle,
                             CUBLAS_OP_T, CUBLAS_OP_N,
                             M, M, N,
                             &one,
                             cur_X, ACT_CUBLAS_DTYPE, N,
                             cur_X, ACT_CUBLAS_DTYPE, N,
                             &zero,
                             d_A, ACT_CUBLAS_DTYPE, M,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                // B = c * (A @ A) + b * A
                cudaMemcpyAsync(d_B, d_A, mm_bytes, cudaMemcpyDeviceToDevice, stream);
                cublasGemmEx(ctx.cublas_handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             M, M, M,
                             &kNS_c,
                             d_A, ACT_CUBLAS_DTYPE, M,
                             d_A, ACT_CUBLAS_DTYPE, M,
                             &kNS_b,
                             d_B, ACT_CUBLAS_DTYPE, M,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                // X_next = 1.0 * (B @ X) + a * X
                cudaMemcpyAsync(next_X, cur_X, mn_bytes, cudaMemcpyDeviceToDevice, stream);
                cublasGemmEx(ctx.cublas_handle,
                             CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, M,
                             &one,
                             cur_X,  ACT_CUBLAS_DTYPE, N,
                             d_B,    ACT_CUBLAS_DTYPE, M,
                             &kNS_a,
                             next_X, ACT_CUBLAS_DTYPE, N,
                             CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

                std::swap(cur_X, next_X);
            }

            // (d) Moonlight RMS scaling (0.2 * sqrt(max(R, C))) + decoupled weight decay update
            const float rms_scale = 0.2f * std::sqrt((float)std::max(R, C));
            muon_apply_update_kernel<<<grid, 256, 0, stream>>>(
                meta.param, meta.master_param, cur_X, d_frob_sq,
                R, C, transposed, lr_muon, wd * e.wd_mult, rms_scale,
                d_norm_sq, d_nan_inf);
        }
    }
};

} // namespace cuda
