#pragma once
// =============================================================================
// adamw_cuda.cuh — Single-tensor & Multi-Tensor Fused AdamW Optimizer for CUDA
//
// Phase 2 Multi-Tensor Fused Optimizer:
//   - Collapses ~1,090 per-step kernel launches across 218 parameter tensors
//     (overflow check + unscale + L2 norm + clip + AdamW) into 2 kernel launches!
//   - Pre-computes bias corrections (1 - beta1^t), (1 - beta2^t) once on host CPU
//     (eliminating ~984M GPU powf() calls per step).
//   - Unscales & clips gradients directly in FP32 registers without intermediate
//     FP16 subnormal flushing or extra HBM round-trips.
// =============================================================================
#include "cuda/cuda_tensor.h"
#include "cuda/cuda_context.h"
#include "cuda/cuda_kernels.cuh"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace cuda {

#define ADAMW_CUDA_CHECK(call) do {                                            \
    cudaError_t _err = (call);                                                 \
    if (_err != cudaSuccess) {                                                 \
        fprintf(stderr, "[FATAL][ADAMW] CUDA error %s (%d) at %s:%d in %s\n",  \
                cudaGetErrorString(_err), (int)_err, __FILE__, __LINE__, #call); \
        std::abort();                                                          \
    }                                                                          \
} while (0)

struct AdamWState {
    CudaTensor m;  // First moment (FP32)
    CudaTensor v;  // Second moment (FP32)

    void init(const CudaTensor& param) {
        m = zeros(param.shape_vec(), DType::F32);
        v = zeros(param.shape_vec(), DType::F32);
    }

    void update(CudaTensor& param, CudaTensor& master_param,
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
};

// =============================================================================
// MultiTensorAdamW — Persistent GPU metadata table + 2-launch fused optimizer
// =============================================================================
class MultiTensorAdamW {
public:
    static constexpr uint32_t kChunkElems = 65536u;

    std::vector<MultiTensorParamMeta> h_metas;
    std::vector<MultiTensorChunk>     h_chunks;

    MultiTensorParamMeta* d_metas     = nullptr;
    MultiTensorChunk*     d_chunks    = nullptr;
    float*                d_norm_sq   = nullptr; // [1] FP32 global unscaled L2 norm^2
    unsigned int*         d_nan_inf   = nullptr; // [2] uint32: [0]=nan_cnt, [1]=inf_cnt
    cudaEvent_t           stats_event = nullptr;
    bool                  stats_staged_      = false;
    cudaStream_t          last_stats_stream_ = nullptr;

    void destroy() {
        const bool unloading = (cudaPeekAtLastError() == cudaErrorCudartUnloading);
        if (!unloading) {
            if (d_metas)     cudaFree(d_metas);
            if (d_chunks)    cudaFree(d_chunks);
            if (d_norm_sq)   cudaFree(d_norm_sq);
            if (d_nan_inf)   cudaFree(d_nan_inf);
            if (stats_event) cudaEventDestroy(stats_event);
        }
        d_metas            = nullptr;
        d_chunks           = nullptr;
        d_norm_sq          = nullptr;
        d_nan_inf          = nullptr;
        stats_event        = nullptr;
        stats_staged_      = false;
        last_stats_stream_ = nullptr;
        h_metas.clear();
        h_chunks.clear();
    }

    ~MultiTensorAdamW() { destroy(); }

    // Build persistent GPU descriptor tables for all model tensors.
    // `params`, `master`, `opt_m`, `opt_v`, `grad_ptrs`, and `wd_mults` must have identical length.
    void init(std::vector<CudaTensor>&       params,
              std::vector<CudaTensor>&       master,
              std::vector<CudaTensor>&       opt_m,
              std::vector<CudaTensor>&       opt_v,
              const std::vector<CudaTensor*>& grad_ptrs,
              const std::vector<float>&      wd_mults)
    {
        destroy();
        const size_t nt = params.size();
        h_metas.resize(nt);
        h_chunks.clear();
        h_chunks.reserve(8192);

        for (size_t i = 0; i < nt; i++) {
            MultiTensorParamMeta m{};
            m.param        = (act_t*)params[i].data;
            m.master_param = (float*)master[i].data;
            m.m            = (float*)opt_m[i].data;
            m.v            = (float*)opt_v[i].data;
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
                h_chunks.push_back(ch);
                off += cnt;
            }
        }

        if (!h_metas.empty())
            ADAMW_CUDA_CHECK(cudaMalloc(&d_metas, h_metas.size() * sizeof(MultiTensorParamMeta)));
        if (!h_chunks.empty())
            ADAMW_CUDA_CHECK(cudaMalloc(&d_chunks, h_chunks.size() * sizeof(MultiTensorChunk)));
        ADAMW_CUDA_CHECK(cudaMalloc(&d_norm_sq, sizeof(float)));
        ADAMW_CUDA_CHECK(cudaMalloc(&d_nan_inf, 2 * sizeof(unsigned int)));
        ADAMW_CUDA_CHECK(cudaEventCreateWithFlags(&stats_event, cudaEventDisableTiming));

        if (!h_metas.empty())
            ADAMW_CUDA_CHECK(cudaMemcpy(d_metas, h_metas.data(), h_metas.size() * sizeof(MultiTensorParamMeta), cudaMemcpyHostToDevice));
        if (!h_chunks.empty())
            ADAMW_CUDA_CHECK(cudaMemcpy(d_chunks, h_chunks.data(), h_chunks.size() * sizeof(MultiTensorChunk), cudaMemcpyHostToDevice));
    }

    // Fast O(N_tensors) safety check: refreshes d_metas if any pointer was ever reallocated
    // (e.g. after --resume refreshes master_params). Costs < 0.2 microseconds when unchanged.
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
            float*        v  = (float*)opt_v[i].data;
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

    // Launch Kernel 1: global unscaled L2 norm^2 + NaN/Inf detection, plus optional
    // async D2H staging of (norm_sq, nan_cnt, inf_cnt) into CudaContext pinned buffers.
    void launch_grad_norm_and_check(float loss_scale, bool stage_stats_d2h,
                                    cudaStream_t stream = ctx.compute_stream)
    {
        float inv_scale = (loss_scale != 0.0f) ? (1.0f / loss_scale) : 1.0f;
        multi_tensor_grad_norm_nan_launch(
            d_metas, d_chunks, (int)h_chunks.size(),
            inv_scale, d_norm_sq, d_nan_inf, stream);

        last_stats_stream_ = stream;
        stats_staged_      = false;

        if (stage_stats_d2h && ctx.pinned_scalars && ctx.pinned_counters && stats_event) {
            ADAMW_CUDA_CHECK(cudaMemcpyAsync(&ctx.pinned_scalars[0], d_norm_sq, sizeof(float),
                                             cudaMemcpyDeviceToHost, stream));
            ADAMW_CUDA_CHECK(cudaMemcpyAsync(&ctx.pinned_counters[0], d_nan_inf, 2 * sizeof(unsigned int),
                                             cudaMemcpyDeviceToHost, stream));
            ADAMW_CUDA_CHECK(cudaEventRecord(stats_event, stream));
            stats_staged_ = true;
        }
    }

    // Wait only for Kernel 1's 12-byte D2H stats event (can run while Kernel 2 executes!)
    // Falls back to synchronous read from device buffers if stage_stats_d2h was false.
    void wait_and_read_stats(float& out_global_norm, unsigned int& out_nan, unsigned int& out_inf) {
        if (stats_staged_ && ctx.pinned_scalars && ctx.pinned_counters && stats_event) {
            ADAMW_CUDA_CHECK(cudaEventSynchronize(stats_event));
            out_global_norm = std::sqrt(ctx.pinned_scalars[0]);
            out_nan         = ctx.pinned_counters[0];
            out_inf         = ctx.pinned_counters[1];
        } else {
            if (last_stats_stream_) ADAMW_CUDA_CHECK(cudaStreamSynchronize(last_stats_stream_));
            float h_sq = 0.0f;
            unsigned int h_ni[2] = {0u, 0u};
            ADAMW_CUDA_CHECK(cudaMemcpy(&h_sq, d_norm_sq, sizeof(float), cudaMemcpyDeviceToHost));
            ADAMW_CUDA_CHECK(cudaMemcpy(h_ni,  d_nan_inf, 2 * sizeof(unsigned int), cudaMemcpyDeviceToHost));
            out_global_norm = std::sqrt(h_sq);
            out_nan         = h_ni[0];
            out_inf         = h_ni[1];
        }
    }

    // Launch Kernel 2: GPU-gated Inf/NaN skip + unscale + global clip + AdamW
    void launch_adamw(float lr, float beta1, float beta2, float eps, float wd,
                      int step, float loss_scale, float max_grad_norm,
                      cudaStream_t stream = ctx.compute_stream)
    {
        float inv_scale = (loss_scale != 0.0f) ? (1.0f / loss_scale) : 1.0f;
        multi_tensor_adamw_launch(
            d_metas, d_chunks, (int)h_chunks.size(),
            lr, beta1, beta2, eps, wd, step,
            inv_scale, max_grad_norm, d_norm_sq, d_nan_inf, stream);
    }

    // Zero-sync 2-launch step (used in SFT / DPO / Phone / RL where loss_scale == 1.0)
    void step_async(float lr, float beta1, float beta2, float eps, float wd,
                    int step, float max_grad_norm, float loss_scale = 1.0f,
                    cudaStream_t stream = ctx.compute_stream)
    {
        launch_grad_norm_and_check(loss_scale, false, stream);
        launch_adamw(lr, beta1, beta2, eps, wd, step, loss_scale, max_grad_norm, stream);
    }
};

// Initialize optimizer states for all parameters
inline std::vector<AdamWState> init_adamw_states(const std::vector<CudaTensor>& params) {
    std::vector<AdamWState> states(params.size());
    for (size_t i = 0; i < params.size(); i++) {
        states[i].init(params[i]);
    }
    return states;
}

} // namespace cuda
