#pragma once
// =============================================================================
// ce_embed_kernels.cuh — Correct cross-entropy (no buffer overflow) +
//                        GPU embedding backward (scatter-add).
// =============================================================================
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuda_dtype.h"
#include <cmath>

// ─── Online-Softmax Device Primitives (Warp-Shuffle + 8-Way Register Tile) ─
__device__ __forceinline__ void ce_online_softmax_combine(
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
        // Propagate NaN cleanly if either lane encountered NaN
        m_a = m_a + m_b;
        d_a = d_a + d_b;
    }
}

__device__ __forceinline__ void ce_online_softmax_update(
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

__device__ __forceinline__ void ce_zero_row_fp16(
    act_t* __restrict__ drow, int V, int tid, int block_threads)
{
    const uint4 zero_pack = make_uint4(0u, 0u, 0u, 0u);
    if (((((uintptr_t)drow) & 15u) == 0u) && V >= 8) {
        const int vec_V = V >> 3;
        uint4* drow_v8 = reinterpret_cast<uint4*>(drow);
        for (int idx = tid; idx < vec_V; idx += block_threads) {
            drow_v8[idx] = zero_pack;
        }
        for (int j = (vec_V << 3) + tid; j < V; j += block_threads) {
            drow[j] = float2act(0.0f);
        }
    } else {
        for (int j = tid; j < V; j += block_threads) {
            drow[j] = float2act(0.0f);
        }
    }
}

// ─── Vectorized Online-Softmax Cross-Entropy Forward + Scaled Backward ──────
//   logits     : [BS, V] FP16 (read-only)
//   targets    : [BS] int32
//   mask       : [BS] float32 (0 = masked out, >0 = active weight)
//   grad_scale : uniform scalar multiplier fused into d_logits (e.g. loss_scale / tok_count)
//   row_scales : optional [BS] float32 per-row multiplier (e.g. DPO/RL), nullptr if unused
//   losses     : optional [BS] float32 per-token unscaled loss (nullptr to skip)
//   d_loss_sum   : optional [1] float32 GPU scalar pure-CE loss sum accumulator (nullptr to skip; caller zeroes)
//   d_logits     : optional [BS, V] FP16 scaled gradient output (nullptr for 1-pass forward-only CE)
//   z_loss_coeff : optional PaLM/Gemma Z-loss coefficient (e.g. 1e-4f); 0.0f disables Z-loss.
//                  Adds lambda * (log Z)^2 penalty to gradient (always positive penalty even if row_scales < 0).
//   d_z_loss_sum : optional [1] float32 GPU scalar accumulating sum(z_loss_coeff * log_z^2 * mask) (nullptr to skip; caller zeroes)
//
// Pass count over [BS, V]:
//   - Masked / zero-scale rows : 0 reads of logits (coalesced uint4 zero-fill if d_logits != nullptr)
//   - Forward-only (d_logits == nullptr) : 1 vectorized uint4 read pass
//   - Fused Forward + Scaled Backward    : 2 vectorized uint4 read passes + 1 uint4 write pass
//     (replaces 3 scalar passes + separate launch_scale_fp16 / launch_scale_rows_fp16 pass!)
__global__ void ce_fwd_bwd_kernel(
    const act_t* __restrict__ logits,
    const int*    __restrict__ targets,
    const float*  __restrict__ mask,
    float                      grad_scale,
    const float*  __restrict__ row_scales,
    float*        __restrict__ losses,
    float*        __restrict__ d_loss_sum,
    act_t*       __restrict__ d_logits,
    int BS, int V,
    float                      z_loss_coeff = 0.0f,
    float*        __restrict__ d_z_loss_sum = nullptr)
{
    const int pos = blockIdx.x;
    if (pos >= BS) return;

    const int   tid       = threadIdx.x;
    const int   tgt       = targets[pos];
    const float m         = mask ? mask[pos] : 1.0f;
    const float rscale    = row_scales ? row_scales[pos] : 1.0f;
    const float eff_scale = m * rscale * grad_scale;
    const bool  valid_tgt = (tgt >= 0 && tgt < V);
    const bool  need_loss = (losses != nullptr || d_loss_sum != nullptr || d_z_loss_sum != nullptr) && (m > 0.0f) && valid_tgt;
    const bool  need_grad = (d_logits != nullptr) && (eff_scale != 0.0f) && valid_tgt;

    act_t* drow = d_logits ? (d_logits + (size_t)pos * V) : nullptr;

    // Fast path: masked padding/prompt token or zero-weighted DPO/RL token -> skip logits read!
    if (!need_loss && !need_grad) {
        if (losses != nullptr && tid == 0) losses[pos] = 0.0f;
        if (drow != nullptr) ce_zero_row_fp16(drow, V, tid, blockDim.x);
        return;
    }

    const act_t* row = logits + (size_t)pos * V;
    const bool row_aligned = ((((uintptr_t)row) & 15u) == 0u);

    // ── Pass 1: 128-bit vectorized online-softmax (max + rescaled sum_exp) ──
    float m_local = -1e30f;
    float d_local = 0.0f;

    if (row_aligned && V >= 8) {
        const int vec_V = V >> 3;
        const uint4* row_v8 = reinterpret_cast<const uint4*>(row);
        for (int idx = tid; idx < vec_V; idx += blockDim.x) {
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
            ce_online_softmax_combine(m_local, d_local, tmax, tsum);
        }
        for (int j = (vec_V << 3) + tid; j < V; j += blockDim.x) {
            ce_online_softmax_update(m_local, d_local, act2float(__ldg(&row[j])));
        }
    } else {
        for (int j = tid; j < V; j += blockDim.x) {
            ce_online_softmax_update(m_local, d_local, act2float(__ldg(&row[j])));
        }
    }

    // Warp-level online-softmax combine
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float m_other = __shfl_down_sync(0xffffffffu, m_local, offset);
        float d_other = __shfl_down_sync(0xffffffffu, d_local, offset);
        ce_online_softmax_combine(m_local, d_local, m_other, d_other);
    }

    // Cross-warp combine (only 2 __syncthreads() in entire kernel!)
    __shared__ float sm_m[32];
    __shared__ float sm_d[32];
    const int warp_id   = tid >> 5;
    const int lane      = tid & 31;
    const int num_warps = blockDim.x >> 5;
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
            ce_online_softmax_combine(wm, wd, m_other, d_other);
        }
        if (lane == 0) {
            sm_m[0] = wm;
            sm_d[0] = wd;
        }
    }
    __syncthreads();

    const float max_val = sm_m[0];
    const float sum_exp = sm_d[0];
    const float log_z   = max_val + logf(sum_exp);

    // Write per-token loss and/or accumulate into GPU scalar d_loss_sum / d_z_loss_sum
    if (tid == 0) {
        float tok_loss = 0.0f;
        if (m > 0.0f && valid_tgt) {
            tok_loss = -(act2float(__ldg(&row[tgt])) - log_z) * m;
            if (d_loss_sum != nullptr) atomicAdd(d_loss_sum, tok_loss);
            if (d_z_loss_sum != nullptr && z_loss_coeff > 0.0f) {
                atomicAdd(d_z_loss_sum, z_loss_coeff * log_z * log_z * m);
            }
        }
        if (losses != nullptr) losses[pos] = tok_loss;
    }

    if (drow == nullptr) return;
    if (!need_grad) {
        ce_zero_row_fp16(drow, V, tid, blockDim.x);
        return;
    }

    // ── Pass 2: 128-bit vectorized scaled gradient writeback ────────────────
    // Z-loss term uses fabsf(eff_scale) so negative DPO/RL row_scales never flip Z-loss into a Z-reward.
    const float inv_sum_exp = 1.0f / sum_exp;
    const float z_grad_mult = (z_loss_coeff > 0.0f)
                            ? (2.0f * z_loss_coeff * log_z * fabsf(eff_scale))
                            : 0.0f;
    const bool  d_aligned   = row_aligned && ((((uintptr_t)drow) & 15u) == 0u);

    if (d_aligned && V >= 8) {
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
                    float prob = expf(act2float(h_in[k]) - max_val) * inv_sum_exp;
                    float g    = prob * (eff_scale + z_grad_mult);
                    h_out[k]   = float2act(g);
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    float prob = expf(act2float(h_in[k]) - max_val) * inv_sum_exp;
                    float g    = (prob - ((k == tgt_lane) ? 1.0f : 0.0f)) * eff_scale + prob * z_grad_mult;
                    h_out[k]   = float2act(g);
                }
            }
            drow_v8[idx] = out_pack;
        }
        for (int j = (vec_V << 3) + tid; j < V; j += blockDim.x) {
            float prob = expf(act2float(__ldg(&row[j])) - max_val) * inv_sum_exp;
            float g    = (prob - ((j == tgt) ? 1.0f : 0.0f)) * eff_scale + prob * z_grad_mult;
            drow[j]    = float2act(g);
        }
    } else {
        for (int j = tid; j < V; j += blockDim.x) {
            float prob = expf(act2float(__ldg(&row[j])) - max_val) * inv_sum_exp;
            float g    = (prob - ((j == tgt) ? 1.0f : 0.0f)) * eff_scale + prob * z_grad_mult;
            drow[j]    = float2act(g);
        }
    }
}

static inline void launch_ce_fwd_bwd_scaled(
    const act_t* logits, const int* targets, const float* mask,
    float grad_scale, const float* row_scales,
    float* losses, float* d_loss_sum, act_t* d_logits,
    int BS, int V, cudaStream_t stream,
    float z_loss_coeff = 0.0f, float* d_z_loss_sum = nullptr)
{
    if (BS <= 0 || V <= 0) return;
    const int block = 256;
    ce_fwd_bwd_kernel<<<BS, block, 0, stream>>>(
        logits, targets, mask, grad_scale, row_scales,
        losses, d_loss_sum, d_logits, BS, V, z_loss_coeff, d_z_loss_sum);
}

static inline void launch_ce_fwd_only(
    const act_t* logits, const int* targets, const float* mask,
    float* losses, float* d_loss_sum,
    int BS, int V, cudaStream_t stream)
{
    launch_ce_fwd_bwd_scaled(
        logits, targets, mask, 0.0f, nullptr,
        losses, d_loss_sum, nullptr, BS, V, stream);
}

static inline void launch_ce_fwd_bwd(
    const act_t* logits, const int* targets, const float* mask,
    float* losses, act_t* d_logits, int BS, int V, cudaStream_t stream)
{
    launch_ce_fwd_bwd_scaled(
        logits, targets, mask, 1.0f, nullptr,
        losses, nullptr, d_logits, BS, V, stream);
}

// ─── Scale act_t buffer in place by scalar (vectorized uint4 + tail) ───────
__global__ void scale_inplace_fp16_vec8_kernel(act_t* __restrict__ d, float s, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint4 pack = reinterpret_cast<const uint4*>(d)[idx];
        act_t* h = reinterpret_cast<act_t*>(&pack);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            h[k] = float2act(act2float(h[k]) * s);
        }
        reinterpret_cast<uint4*>(d)[idx] = pack;
    }
    // Tail elements handled by block 0 threads 0..7
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        size_t tail = (vec_n << 3) + threadIdx.x;
        if (tail < n) {
            d[tail] = float2act(act2float(d[tail]) * s);
        }
    }
}

__global__ void scale_inplace_fp16_kernel(act_t* d, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d[i] = float2act(act2float(d[i]) * s);
    }
}

static inline void launch_scale_fp16(act_t* d, float s, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if ((((uintptr_t)d & 15) == 0) && n >= 8) {
        size_t vec_n = n >> 3;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        scale_inplace_fp16_vec8_kernel<<<grid, block, 0, stream>>>(d, s, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        scale_inplace_fp16_kernel<<<grid, block, 0, stream>>>(d, s, n);
    }
}

// ─── Scale f32 buffer in place by scalar ────────────────────────────────────
__global__ void scale_inplace_f32_kernel(float* d, float s, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        d[i] = d[i] * s;
    }
}

static inline void launch_scale_f32(float* d, float s, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    int grid = (int)((n + (size_t)block - 1) / (size_t)block);
    scale_inplace_f32_kernel<<<grid, block, 0, stream>>>(d, s, n);
}

// ─── Clamp act_t buffer in place to [-max_val, +max_val] ────────────────────
// Available as utility; not used in default forward pass.
__global__ void clamp_inplace_fp16_kernel(act_t* d, float max_val, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = act2float(d[i]);
        v = fminf(fmaxf(v, -max_val), max_val);
        d[i] = float2act(v);
    }
}

static inline void launch_clamp_fp16(act_t* d, float max_val, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    int grid = (int)((n + (size_t)block - 1) / (size_t)block);
    clamp_inplace_fp16_kernel<<<grid, block, 0, stream>>>(d, max_val, n);
}

// ─── Embedding backward (warp-per-token vectorized uint4 scatter-add) ───────
// d_x   : [BS, D] FP16 gradient w.r.t. embedded output
// ids   : [BS] int token ids
// accum : [V, D] FP32 gradient accumulator
// 1 warp (32 lanes) per token row (4 warps = 128 threads/block):
//   - Zero integer division/modulo (idx / D, idx % D eliminated)
//   - 128-bit coalesced uint4 loads (8x __half per lane) when D % 8 == 0
__global__ void embed_scatter_add_vec8_kernel(
    const act_t* __restrict__ d_x,
    const int*    __restrict__ ids,
    float*        __restrict__ accum,
    int BS, int D, int V)
{
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane        = threadIdx.x & 31;
    if (global_warp >= BS) return;

    const int tid = __ldg(&ids[global_warp]);
    if (tid < 0 || tid >= V) return;

    const uint4* dx_row_v8 = reinterpret_cast<const uint4*>(d_x + (size_t)global_warp * D);
    float*       acc_row   = accum + (size_t)tid * D;
    const int    vec_D     = D >> 3;

    for (int v = lane; v < vec_D; v += 32) {
        uint4 pack = __ldg(&dx_row_v8[v]);
        const act_t* h = reinterpret_cast<const act_t*>(&pack);
        const int base_d = v << 3;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            atomicAdd(&acc_row[base_d + k], act2float(h[k]));
        }
    }
}

__global__ void embed_scatter_add_warp_scalar_kernel(
    const act_t* __restrict__ d_x,
    const int*    __restrict__ ids,
    float*        __restrict__ accum,
    int BS, int D, int V)
{
    const int global_warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane        = threadIdx.x & 31;
    if (global_warp >= BS) return;

    const int tid = __ldg(&ids[global_warp]);
    if (tid < 0 || tid >= V) return;

    const act_t* dx_row  = d_x   + (size_t)global_warp * D;
    float*        acc_row = accum + (size_t)tid * D;
    for (int d = lane; d < D; d += 32) {
        atomicAdd(&acc_row[d], act2float(dx_row[d]));
    }
}

static inline void launch_embed_scatter_add(
    const act_t* d_x, const int* ids, float* accum,
    int BS, int D, int V, cudaStream_t stream)
{
    if (BS <= 0 || D <= 0) return;
    const int warps_per_block = 4;
    const int block = warps_per_block * 32; // 128 threads
    const int grid  = (BS + warps_per_block - 1) / warps_per_block;
    if ((D % 8 == 0) && (((uintptr_t)d_x & 15) == 0)) {
        embed_scatter_add_vec8_kernel<<<grid, block, 0, stream>>>(d_x, ids, accum, BS, D, V);
    } else {
        embed_scatter_add_warp_scalar_kernel<<<grid, block, 0, stream>>>(d_x, ids, accum, BS, D, V);
    }
}

// ─── FP32 accumulator -> FP16 (vectorized float4 -> uint2 + tail) ───────────
__global__ void f32_to_f16_vec4_kernel(
    const float* __restrict__ src, act_t* __restrict__ dst, size_t n)
{
    size_t vec_n = n >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        float4 f = __ldg(&reinterpret_cast<const float4*>(src)[idx]);
        uint2 out_pack;
        act_t* h = reinterpret_cast<act_t*>(&out_pack);
        h[0] = float2act(f.x);
        h[1] = float2act(f.y);
        h[2] = float2act(f.z);
        h[3] = float2act(f.w);
        reinterpret_cast<uint2*>(dst)[idx] = out_pack;
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        size_t tail = (vec_n << 2) + threadIdx.x;
        if (tail < n) dst[tail] = float2act(src[tail]);
    }
}

__global__ void f32_to_f16_add_kernel(
    const float* __restrict__ src, act_t* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = float2act(src[i]);
}

static inline void launch_f32_to_f16(const float* src, act_t* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if ((((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 7) == 0) && n >= 4) {
        size_t vec_n = n >> 2;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        f32_to_f16_vec4_kernel<<<grid, block, 0, stream>>>(src, dst, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        f32_to_f16_add_kernel<<<grid, block, 0, stream>>>(src, dst, n);
    }
}

// ─── Cast FP32 scratch -> FP16 out (for dQ/dK/dV) ───────────────────────────
static inline void launch_cast_f32_f16(const float* src, act_t* dst, size_t n, cudaStream_t stream) {
    launch_f32_to_f16(src, dst, n, stream);
}

// ─── Seed FP32 accumulator from FP16 source (vectorized uint2 -> float4) ────
__global__ void f16_to_f32_seed_vec4_kernel(
    const act_t* __restrict__ src, float* __restrict__ accum, size_t n)
{
    size_t vec_n = n >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint2 in_pack = __ldg(&reinterpret_cast<const uint2*>(src)[idx]);
        const act_t* h = reinterpret_cast<const act_t*>(&in_pack);
        float4 f;
        f.x = act2float(h[0]);
        f.y = act2float(h[1]);
        f.z = act2float(h[2]);
        f.w = act2float(h[3]);
        reinterpret_cast<float4*>(accum)[idx] = f;
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        size_t tail = (vec_n << 2) + threadIdx.x;
        if (tail < n) accum[tail] = act2float(src[tail]);
    }
}

__global__ void f16_to_f32_seed_kernel(const act_t* __restrict__ src,
                                       float* __restrict__ accum, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) accum[i] = act2float(src[i]);
}

static inline void launch_f16_to_f32_seed(const act_t* src, float* accum, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if ((((uintptr_t)src & 7) == 0) && (((uintptr_t)accum & 15) == 0) && n >= 4) {
        size_t vec_n = n >> 2;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        f16_to_f32_seed_vec4_kernel<<<grid, block, 0, stream>>>(src, accum, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        f16_to_f32_seed_kernel<<<grid, block, 0, stream>>>(src, accum, n);
    }
}

// ─── Element-wise add for FP32 buffers: dst[i] += src[i] (float4) ───────────
__global__ void f32_add_vec4_kernel(const float* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t vec_n = n >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        float4 s = __ldg(&reinterpret_cast<const float4*>(src)[idx]);
        float4 d = reinterpret_cast<const float4*>(dst)[idx];
        d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
        reinterpret_cast<float4*>(dst)[idx] = d;
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        size_t tail = (vec_n << 2) + threadIdx.x;
        if (tail < n) dst[tail] += src[tail];
    }
}

__global__ void f32_add_kernel(const float* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

static inline void launch_f32_add(const float* src, float* dst, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if ((((uintptr_t)src & 15) == 0) && (((uintptr_t)dst & 15) == 0) && n >= 4) {
        size_t vec_n = n >> 2;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        f32_add_vec4_kernel<<<grid, block, 0, stream>>>(src, dst, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        f32_add_kernel<<<grid, block, 0, stream>>>(src, dst, n);
    }
}

// ─── L2 norm squared of FP16 buffer (for gradient clipping) ─────────────────
// Accumulates sum-of-squares into *out (must be zeroed before first call).
// Multiple calls accumulate into the same output for global norm computation.
__global__ void l2_norm_sq_fp16_kernel(const act_t* __restrict__ d, float* out, size_t n) {
    extern __shared__ float shmem[];
    float val = 0.0f;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n;
         idx += (size_t)gridDim.x * blockDim.x) {
        float v = act2float(d[idx]);
        val += v * v;
    }
    shmem[threadIdx.x] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) shmem[threadIdx.x] += shmem[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(out, shmem[0]);
}

static inline void launch_l2_norm_sq(const act_t* d, float* out_sq, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    int grid = (int)(((n + block - 1) / block) < 1024 ? (n + block - 1) / block : 1024);
    l2_norm_sq_fp16_kernel<<<grid, block, block * sizeof(float), stream>>>(d, out_sq, n);
}

// ─── NaN/Inf detection kernels (grid-stride + shared-mem block reduction) ───
__global__ void count_nan_inf_kernel(const act_t* __restrict__ d,
                                      unsigned int* __restrict__ nan_cnt,
                                      unsigned int* __restrict__ inf_cnt,
                                      size_t n) {
    __shared__ unsigned int sm_buf[256];
    const int tid = threadIdx.x;
    unsigned int local_nan = 0u;
    unsigned int local_inf = 0u;

    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float v = act2float(d[i]);
        if (isnan(v))      local_nan++;
        else if (isinf(v)) local_inf++;
    }

    if (__syncthreads_or(local_nan != 0u)) {
        sm_buf[tid] = local_nan;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) sm_buf[tid] += sm_buf[tid + s];
            __syncthreads();
        }
        if (tid == 0 && sm_buf[0] > 0u) atomicAdd(nan_cnt, sm_buf[0]);
    }
    if (__syncthreads_or(local_inf != 0u)) {
        sm_buf[tid] = local_inf;
        __syncthreads();
        for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
            if (tid < s) sm_buf[tid] += sm_buf[tid + s];
            __syncthreads();
        }
        if (tid == 0 && sm_buf[0] > 0u) atomicAdd(inf_cnt, sm_buf[0]);
    }
}

static inline void launch_count_nan_inf(const act_t* d, unsigned int* nan_out,
                                         unsigned int* inf_out, size_t n,
                                         cudaStream_t stream) {
    cudaMemsetAsync(nan_out, 0, sizeof(unsigned int), stream);
    cudaMemsetAsync(inf_out, 0, sizeof(unsigned int), stream);
    if (n == 0) return;
    const int block = 256;
    size_t blocks = (n + (size_t)block - 1) / (size_t)block;
    int grid = (int)(blocks < 1024 ? blocks : 1024);
    count_nan_inf_kernel<<<grid, block, 0, stream>>>(d, nan_out, inf_out, n);
}

// Same, but without zeroing the counters, so one pair of counters can span all
// gradient tensors in a step. Caller memsets once up front.
static inline void launch_count_nan_inf_accum(const act_t* d, unsigned int* nan_out,
                                              unsigned int* inf_out, size_t n,
                                              cudaStream_t stream) {
    if (n == 0) return;
    const int block = 256;
    size_t blocks = (n + (size_t)block - 1) / (size_t)block;
    int grid = (int)(blocks < 1024 ? blocks : 1024);
    count_nan_inf_kernel<<<grid, block, 0, stream>>>(d, nan_out, inf_out, n);
}

// FP32 atomicMin/atomicMax (not natively supported on sm_75; must be defined
// before min_max_fp16_kernel which calls them).
__device__ inline void atomicMin_f32(float* addr, float val) {
    int* iaddr = (int*)addr;
    int old = *iaddr, assumed;
    do {
        assumed = old;
        float f_old = __int_as_float(assumed);
        float f_new = fminf(f_old, val);
        old = atomicCAS(iaddr, assumed, __float_as_int(f_new));
    } while (old != assumed);
}
__device__ inline void atomicMax_f32(float* addr, float val) {
    int* iaddr = (int*)addr;
    int old = *iaddr, assumed;
    do {
        assumed = old;
        float f_old = __int_as_float(assumed);
        float f_new = fmaxf(f_old, val);
        old = atomicCAS(iaddr, assumed, __float_as_int(f_new));
    } while (old != assumed);
}

__global__ void min_max_init_kernel(float* min_out, float* max_out) {
    *min_out = 1e30f;
    *max_out = -1e30f;
}

__global__ void min_max_fp16_kernel(const act_t* __restrict__ d,
                                     float* __restrict__ min_out,
                                     float* __restrict__ max_out,
                                     size_t n) {
    extern __shared__ float sm[];
    float* sm_min = sm;
    float* sm_max = sm + blockDim.x;
    const int tid = threadIdx.x;
    float local_min = 1e30f, local_max = -1e30f;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + tid; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        float v = act2float(d[i]);
        // Explicit IEEE-754 finite bit check (immune to -use_fast_math) so NaN/Inf do not pollute finite min/max
        if ((__float_as_uint(v) & 0x7f800000u) != 0x7f800000u) {
            if (v < local_min) local_min = v;
            if (v > local_max) local_max = v;
        }
    }
    sm_min[tid] = local_min; sm_max[tid] = local_max;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            if (sm_min[tid + s] < sm_min[tid]) sm_min[tid] = sm_min[tid + s];
            if (sm_max[tid + s] > sm_max[tid]) sm_max[tid] = sm_max[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicMin_f32(min_out, sm_min[0]);
        atomicMax_f32(max_out, sm_max[0]);
    }
}

static inline void launch_min_max_fp16(const act_t* d, float* min_out,
                                        float* max_out, size_t n,
                                        cudaStream_t stream) {
    if (n == 0) return;
    min_max_init_kernel<<<1, 1, 0, stream>>>(min_out, max_out);
    const int block = 256;
    size_t blocks = (n + (size_t)block - 1) / (size_t)block;
    int grid = (int)(blocks < 1024 ? blocks : 1024);
    if (grid < 1) grid = 1;
    min_max_fp16_kernel<<<grid, block, block * 2 * sizeof(float), stream>>>(
        d, min_out, max_out, n);
}
