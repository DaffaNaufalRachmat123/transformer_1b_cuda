#pragma once
// =============================================================================
// attn_kernels.cuh — Tiled Tensor-Core FlashAttention-2 GQA (Forward + Backward)
//
// Layout (contiguous):
//   Q, O, dO, dQ : [B, S, HQ,  DH]  (act_t: BF16 on sm_80+, FP16 on sm_75)
//   K, V, dK, dV : [B, S, HKV, DH]  (act_t: BF16 on sm_80+, FP16 on sm_75)
//   LSE          : [B, HQ, S]       (FP32, natural log: m + log(sum_exp))
//   GQA mapping  : hkv = hq / (HQ / HKV)
//
// Fast path (DH == 64, HQ % HKV == 0):
//   - Uses portable nvcuda::wmma m16n16k16 (act_t inputs, FP32 accumulate),
//     supported identically across Volta (sm_70), Turing (sm_75), Ampere
//     (sm_80/86), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_120).
//   - Never indexes internal wmma::fragment::x[] lanes by matrix row (which
//     differs between sm_70 and sm_80+); all row-wise rescaling goes through
//     conflict-padded shared memory (~43.4 KiB static shared memory per CTA).
//   - Forward: Br=64, Bc=32, 4 warps (128 threads), causal tile pruning.
//   - Backward:
//       1) O(N) preprocess: D_i = dot(dO_i, O_i)
//       2) dKV kernel (1 CTA per KV tile & HKV head, loops over G=HQ/HKV and
//          causal Q tiles) — ZERO global atomicAdd!
//       3) dQ  kernel (1 CTA per Q tile & HQ head, loops over causal KV tiles)
//     Both dKV and dQ normalize per-tile dS by max(|dS|) before FP16 WMMA and
//     unscale in FP32, preventing FP16 underflow under small loss/RL scales.
//
// Reference / arbitrary-DH fallback (DH != 64):
//   - Warp-per-query online-softmax kernels (`gqa_attn_fwd_ref_kernel` and
//     `gqa_attn_bwd_ref_kernel`), also exposed for direct parity testing.
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include "cuda_dtype.h"
#include <mma.h>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "cuda_allocator.h"

#ifndef WARP_FULL_MASK
#define WARP_FULL_MASK 0xffffffffu
#endif

__device__ __forceinline__ float attn_warp_sum(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_down_sync(WARP_FULL_MASK, v, o);
    return __shfl_sync(WARP_FULL_MASK, v, 0);
}

__device__ __forceinline__ float attn_warp_max(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_down_sync(WARP_FULL_MASK, v, o));
    return __shfl_sync(WARP_FULL_MASK, v, 0);
}

__device__ __forceinline__ int attn_warp_min_i32(int v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = min(v, __shfl_xor_sync(WARP_FULL_MASK, v, o));
    return v;
}

__device__ __forceinline__ int attn_warp_max_i32(int v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = max(v, __shfl_xor_sync(WARP_FULL_MASK, v, o));
    return v;
}

// First index in [lo, hi] where doc_b[idx] >= target (requires doc_b non-decreasing on [0, S))
__device__ __forceinline__ int attn_doc_lower_bound(
    const int* __restrict__ doc_b, int lo, int hi, int target)
{
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (__ldg(&doc_b[mid]) < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// First index in [lo, hi] where doc_b[idx] > target (requires doc_b non-decreasing on [0, S))
__device__ __forceinline__ int attn_doc_upper_bound(
    const int* __restrict__ doc_b, int lo, int hi, int target)
{
    while (lo < hi) {
        int mid = lo + ((hi - lo) >> 1);
        if (__ldg(&doc_b[mid]) <= target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// =============================================================================
// Reference / Fallback Kernels (arbitrary DH, 1 warp per query)
// =============================================================================
__global__ void gqa_attn_fwd_ref_kernel(
    const act_t* __restrict__ Q,
    const act_t* __restrict__ K,
    const act_t* __restrict__ V,
    act_t* __restrict__ O,
    float* __restrict__ LSE,
    int B, int S, int HQ, int HKV, int DH, float scale,
    int window_size = 0,
    const int* __restrict__ doc_ids = nullptr)
{
    int blk = blockIdx.x;
    int i   = blk % S;
    int hq  = (blk / S) % HQ;
    int b   = blk / (S * HQ);
    if (b >= B) return;

    int hkv  = hq / (HQ / HKV);
    int lane = threadIdx.x;
    const int* doc_b = doc_ids ? (doc_ids + (size_t)b * S) : nullptr;
    const int  doc_i = doc_b ? doc_b[i] : 0;
    const int  j_start = (window_size > 0 && i >= window_size) ? (i - window_size + 1) : 0;

    float m = -1e30f;
    float l = 0.0f;

    const act_t* q_ptr = Q + (((size_t)b * S + i) * HQ + hq) * DH;
    act_t*       o_ptr = O + (((size_t)b * S + i) * HQ + hq) * DH;

    if (DH <= 64) {
        int half_dh = 32;
        float q0 = (lane < DH) ? act2float(q_ptr[lane]) : 0.0f;
        float q1 = (lane + half_dh < DH) ? act2float(q_ptr[lane + half_dh]) : 0.0f;
        float a0 = 0.0f, a1 = 0.0f;

        for (int j = j_start; j <= i; j++) {
            if (doc_b && doc_b[j] != doc_i) continue;
            const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
            float k0 = (lane < DH) ? act2float(k_ptr[lane]) : 0.0f;
            float k1 = (lane + half_dh < DH) ? act2float(k_ptr[lane + half_dh]) : 0.0f;
            float score = attn_warp_sum(q0 * k0 + q1 * k1) * scale;

            float m_new = fmaxf(m, score);
            float corr  = __expf(m - m_new);
            float p     = __expf(score - m_new);
            l = l * corr + p;

            const act_t* v_ptr = V + (((size_t)b * S + j) * HKV + hkv) * DH;
            float v0 = (lane < DH) ? act2float(v_ptr[lane]) : 0.0f;
            float v1 = (lane + half_dh < DH) ? act2float(v_ptr[lane + half_dh]) : 0.0f;
            a0 = a0 * corr + p * v0;
            a1 = a1 * corr + p * v1;
            m = m_new;
        }

        float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        if (lane < DH)           o_ptr[lane]           = float2act(a0 * inv_l);
        if (lane + half_dh < DH) o_ptr[lane + half_dh] = float2act(a1 * inv_l);
    } else {
        // Arbitrary DH > 64: O(S * DH) 2-pass online softmax + chunked FP32 accumulation
        bool any_nan = false;
        for (int j = j_start; j <= i; j++) {
            if (doc_b && doc_b[j] != doc_i) continue;
            const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
            float dot = 0.0f;
            for (int d = lane; d < DH; d += 32)
                dot += act2float(q_ptr[d]) * act2float(k_ptr[d]);
            float score = attn_warp_sum(dot) * scale;
            if (isnan(score)) { any_nan = true; break; }
            float m_new = fmaxf(m, score);
            l = l * __expf(m - m_new) + __expf(score - m_new);
            m = m_new;
        }
        float lse_val = any_nan ? NAN : (m + __logf(l > 0.0f ? l : 1.0f));
        if (any_nan) {
            for (int d = lane; d < DH; d += 32) o_ptr[d] = float2act(NAN);
            if (lane == 0) LSE[((size_t)b * HQ + hq) * S + i] = NAN;
            return;
        }
        // Process up to 256 dims per pass (8 regs/lane) -> O(S * DH) work!
        for (int d_base = 0; d_base < DH; d_base += 256) {
            float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            for (int j = j_start; j <= i; j++) {
                if (doc_b && doc_b[j] != doc_i) continue;
                const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
                const act_t* v_ptr = V + (((size_t)b * S + j) * HKV + hkv) * DH;
                float dot = 0.0f;
                for (int d = lane; d < DH; d += 32)
                    dot += act2float(q_ptr[d]) * act2float(k_ptr[d]);
                float p = __expf(attn_warp_sum(dot) * scale - lse_val);
                #pragma unroll
                for (int c = 0; c < 8; c++) {
                    int d = d_base + c * 32 + lane;
                    if (d < DH) acc[c] += p * act2float(v_ptr[d]);
                }
            }
            #pragma unroll
            for (int c = 0; c < 8; c++) {
                int d = d_base + c * 32 + lane;
                if (d < DH) o_ptr[d] = float2act(acc[c]);
            }
        }
    }

    if (lane == 0)
        LSE[((size_t)b * HQ + hq) * S + i] = m + __logf(l > 0.0f ? l : 1.0f);
}

__global__ void gqa_attn_bwd_ref_kernel(
    const act_t* __restrict__ Q,
    const act_t* __restrict__ K,
    const act_t* __restrict__ V,
    const act_t* __restrict__ dO,
    const float*  __restrict__ LSE,
    float* __restrict__ dQ,
    float* __restrict__ dK,
    float* __restrict__ dV,
    int B, int S, int HQ, int HKV, int DH, float scale,
    int window_size = 0,
    const int* __restrict__ doc_ids = nullptr)
{
    int blk = blockIdx.x;
    int i   = blk % S;
    int hq  = (blk / S) % HQ;
    int b   = blk / (S * HQ);
    if (b >= B) return;

    int hkv     = hq / (HQ / HKV);
    int lane    = threadIdx.x;
    const int* doc_b = doc_ids ? (doc_ids + (size_t)b * S) : nullptr;
    const int  doc_i = doc_b ? doc_b[i] : 0;
    const int  j_start = (window_size > 0 && i >= window_size) ? (i - window_size + 1) : 0;

    const act_t* q_ptr  = Q  + (((size_t)b * S + i) * HQ + hq) * DH;
    const act_t* dO_ptr = dO + (((size_t)b * S + i) * HQ + hq) * DH;
    float lse = LSE[((size_t)b * HQ + hq) * S + i];
    size_t q_base = (((size_t)b * S + i) * HQ + hq) * DH;

    if (DH <= 64) {
        int half_dh = 32;
        float q0 = (lane < DH) ? act2float(q_ptr[lane]) : 0.0f;
        float q1 = (lane + half_dh < DH) ? act2float(q_ptr[lane + half_dh]) : 0.0f;
        float d0 = (lane < DH) ? act2float(dO_ptr[lane]) : 0.0f;
        float d1 = (lane + half_dh < DH) ? act2float(dO_ptr[lane + half_dh]) : 0.0f;

        float Dacc = 0.0f;
        for (int j = j_start; j <= i; j++) {
            if (doc_b && doc_b[j] != doc_i) continue;
            const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
            const act_t* v_ptr = V + (((size_t)b * S + j) * HKV + hkv) * DH;
            float k0 = (lane < DH) ? act2float(k_ptr[lane]) : 0.0f;
            float k1 = (lane + half_dh < DH) ? act2float(k_ptr[lane + half_dh]) : 0.0f;
            float p  = __expf(attn_warp_sum(q0 * k0 + q1 * k1) * scale - lse);
            float v0 = (lane < DH) ? act2float(v_ptr[lane]) : 0.0f;
            float v1 = (lane + half_dh < DH) ? act2float(v_ptr[lane + half_dh]) : 0.0f;
            float dp = attn_warp_sum(d0 * v0 + d1 * v1);
            Dacc += p * dp;
        }

        float dq0 = 0.0f, dq1 = 0.0f;
        for (int j = j_start; j <= i; j++) {
            if (doc_b && doc_b[j] != doc_i) continue;
            const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
            const act_t* v_ptr = V + (((size_t)b * S + j) * HKV + hkv) * DH;
            float k0 = (lane < DH) ? act2float(k_ptr[lane]) : 0.0f;
            float k1 = (lane + half_dh < DH) ? act2float(k_ptr[lane + half_dh]) : 0.0f;
            float p  = __expf(attn_warp_sum(q0 * k0 + q1 * k1) * scale - lse);
            float v0 = (lane < DH) ? act2float(v_ptr[lane]) : 0.0f;
            float v1 = (lane + half_dh < DH) ? act2float(v_ptr[lane + half_dh]) : 0.0f;
            float dp = attn_warp_sum(d0 * v0 + d1 * v1);
            float dscore = p * (dp - Dacc) * scale;

            size_t kv_base = (((size_t)b * S + j) * HKV + hkv) * DH;
            if (lane < DH)           atomicAdd(&dV[kv_base + lane],           p * d0);
            if (lane + half_dh < DH) atomicAdd(&dV[kv_base + lane + half_dh], p * d1);
            if (lane < DH)           atomicAdd(&dK[kv_base + lane],           dscore * q0);
            if (lane + half_dh < DH) atomicAdd(&dK[kv_base + lane + half_dh], dscore * q1);

            dq0 += dscore * k0;
            dq1 += dscore * k1;
        }

        if (lane < DH)           dQ[q_base + lane]           = dq0;
        if (lane + half_dh < DH) dQ[q_base + lane + half_dh] = dq1;
    } else {
        // General arbitrary-DH > 64 backward path (covers DH=128, 256, etc.)
        float Dacc = 0.0f;
        for (int j = j_start; j <= i; j++) {
            if (doc_b && doc_b[j] != doc_i) continue;
            const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
            const act_t* v_ptr = V + (((size_t)b * S + j) * HKV + hkv) * DH;
            float dot_qk = 0.0f, dot_dov = 0.0f;
            for (int d = lane; d < DH; d += 32) {
                dot_qk  += act2float(q_ptr[d])  * act2float(k_ptr[d]);
                dot_dov += act2float(dO_ptr[d]) * act2float(v_ptr[d]);
            }
            float p  = __expf(attn_warp_sum(dot_qk) * scale - lse);
            float dp = attn_warp_sum(dot_dov);
            Dacc += p * dp;
        }

        for (int d = lane; d < DH; d += 32) {
            dQ[q_base + d] = 0.0f;
        }

        for (int j = j_start; j <= i; j++) {
            if (doc_b && doc_b[j] != doc_i) continue;
            const act_t* k_ptr = K + (((size_t)b * S + j) * HKV + hkv) * DH;
            const act_t* v_ptr = V + (((size_t)b * S + j) * HKV + hkv) * DH;
            float dot_qk = 0.0f, dot_dov = 0.0f;
            for (int d = lane; d < DH; d += 32) {
                dot_qk  += act2float(q_ptr[d])  * act2float(k_ptr[d]);
                dot_dov += act2float(dO_ptr[d]) * act2float(v_ptr[d]);
            }
            float p      = __expf(attn_warp_sum(dot_qk) * scale - lse);
            float dp     = attn_warp_sum(dot_dov);
            float dscore = p * (dp - Dacc) * scale;

            size_t kv_base = (((size_t)b * S + j) * HKV + hkv) * DH;
            for (int d = lane; d < DH; d += 32) {
                float qv  = act2float(q_ptr[d]);
                float kv  = act2float(k_ptr[d]);
                float dov = act2float(dO_ptr[d]);
                atomicAdd(&dV[kv_base + d], p * dov);
                atomicAdd(&dK[kv_base + d], dscore * qv);
                dQ[q_base + d] += dscore * kv;
            }
        }
    }
}

static inline void launch_gqa_attn_fwd_ref(
    const act_t* Q, const act_t* K, const act_t* V,
    act_t* O, float* LSE,
    int B, int S, int HQ, int HKV, int DH, float scale, cudaStream_t stream,
    int window_size = 0, const int* doc_ids = nullptr)
{
    if (B <= 0 || S <= 0 || HQ <= 0) return;
    gqa_attn_fwd_ref_kernel<<<B * HQ * S, 32, 0, stream>>>(
        Q, K, V, O, LSE, B, S, HQ, HKV, DH, scale, window_size, doc_ids);
}

static inline void launch_gqa_attn_bwd_ref(
    const act_t* Q, const act_t* K, const act_t* V, const act_t* dO,
    const float* LSE, float* dQ, float* dK, float* dV,
    int B, int S, int HQ, int HKV, int DH, float scale, cudaStream_t stream,
    int window_size = 0, const int* doc_ids = nullptr)
{
    if (B <= 0 || S <= 0 || HQ <= 0) return;
    gqa_attn_bwd_ref_kernel<<<B * HQ * S, 32, 0, stream>>>(
        Q, K, V, dO, LSE, dQ, dK, dV, B, S, HQ, HKV, DH, scale, window_size, doc_ids);
}

// =============================================================================
// Tiled Tensor-Core FlashAttention-2 Forward (DH == 64, Br = 64, Bc = 32)
// Static shared memory: ~43.4 KiB (fits default 48 KiB everywhere)
// =============================================================================
namespace attn_tc {

constexpr int kFwdBr          = 64;
constexpr int kFwdBc          = 32;
constexpr int kBwdTile        = 32;
constexpr int kBwdScoreStride = 40; // 32 + 8 -> 16-byte aligned & reduces transpose bank conflicts
constexpr int kDH             = 64;
constexpr int kPadStride      = 72; // 64 + 8 -> 16-byte aligned for uint4 & bank-conflict-free

// Vectorized cooperative load of [Rows, 64] FP16 tile with zero-fill beyond `max_seq`
template <int Rows>
__device__ __forceinline__ void load_tile_dh64_vec8(
    act_t dst[Rows][kPadStride],
    const act_t* __restrict__ base_ptr, // points to [b, 0, head, 0]
    int row_start, int max_seq, int num_heads, int tid)
{
    // 64 FP16 = 8 uint4 per row -> Rows * 8 uint4 total
    for (int idx = tid; idx < Rows * 8; idx += 128) {
        int r   = idx >> 3;
        int col = (idx & 7) << 3;
        int seq = row_start + r;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (seq < max_seq) {
            const act_t* src = base_ptr + ((size_t)seq * num_heads) * kDH + col;
            v = __ldg(reinterpret_cast<const uint4*>(src));
        }
        *reinterpret_cast<uint4*>(&dst[r][col]) = v;
    }
}

} // namespace attn_tc

__global__ __launch_bounds__(128)
void gqa_wmma_fwd_dh64_kernel(
    const act_t* __restrict__ Q,
    const act_t* __restrict__ K,
    const act_t* __restrict__ V,
    act_t* __restrict__ O,
    float* __restrict__ LSE,
    int B, int S, int HQ, int HKV, float scale,
    int window_size = 0,
    const int* __restrict__ doc_ids = nullptr,
    bool doc_ids_monotonic = false)
{
    using namespace nvcuda;
    using namespace attn_tc;

    const int q_block = blockIdx.x;
    const int q_start = q_block * kFwdBr;
    if (q_start >= S) return;

    const int bh  = blockIdx.y;
    const int hq  = bh % HQ;
    const int b   = bh / HQ;
    const int hkv = hq / (HQ / HKV);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> each warp owns 16 Q rows
    const int lane = tid & 31;

    alignas(16) __shared__ act_t sQ[kFwdBr][kPadStride];   //  9,216 B
    alignas(16) __shared__ act_t sKV[kFwdBc][kPadStride];  //  4,608 B
    alignas(16) __shared__ float  sS[kFwdBr][kFwdBc];       //  8,192 B
    alignas(16) __shared__ act_t sP[kFwdBr][kFwdBc];       //  4,096 B
    alignas(16) __shared__ float  sO[kFwdBr][kDH];          // 16,384 B
    alignas(16) __shared__ float  sRowM[kFwdBr];            //    256 B
    alignas(16) __shared__ float  sRowL[kFwdBr];            //    256 B
    alignas(16) __shared__ int    sQDoc[kFwdBr];            //    256 B
    alignas(16) __shared__ int    sKVDoc[kFwdBc];           //    128 B
    __shared__ int sDocRange[4]; // [0]=q_min, [1]=q_max, [2]=kv_min, [3]=kv_max

    const act_t* Q_bh  = Q + ((size_t)b * S * HQ  + hq)  * kDH;
    const act_t* K_bh  = K + ((size_t)b * S * HKV + hkv) * kDH;
    const act_t* V_bh  = V + ((size_t)b * S * HKV + hkv) * kDH;
    act_t*       O_bh  = O + ((size_t)b * S * HQ  + hq)  * kDH;
    const int*    doc_b = doc_ids ? (doc_ids + (size_t)b * S) : nullptr;

    load_tile_dh64_vec8<kFwdBr>(sQ, Q_bh, q_start, S, HQ, tid);
    for (int idx = tid; idx < kFwdBr * kDH; idx += 128)
        (&sO[0][0])[idx] = 0.0f;
    if (tid < kFwdBr) {
        sRowM[tid] = -1e30f;
        sRowL[tid] = 0.0f;
        int qp = q_start + tid;
        int qd = (doc_b && qp < S) ? __ldg(&doc_b[qp]) : 0;
        sQDoc[tid] = qd;
        if (doc_b && !doc_ids_monotonic) {
            int wmin = attn_warp_min_i32((qp < S) ? qd : INT_MAX);
            int wmax = attn_warp_max_i32((qp < S) ? qd : INT_MIN);
            if (lane == 0) {
                sDocRange[warp * 2 + 0] = wmin;
                sDocRange[warp * 2 + 1] = wmax;
            }
        }
    }
    __syncthreads();

    // Exact Q-tile [min, max] doc_id (O(1) endpoints if monotonic, warp-shuffle merge otherwise)
    const int q_doc_min = !doc_b ? 0
        : (doc_ids_monotonic ? __ldg(&doc_b[q_start])
                             : min(sDocRange[0], sDocRange[2]));
    const int q_doc_max = !doc_b ? 0
        : (doc_ids_monotonic ? __ldg(&doc_b[min(S - 1, q_start + kFwdBr - 1)])
                             : max(sDocRange[1], sDocRange[3]));

    // Preload this warp's 16x64 Q slice into registers (4 k-chunks of 16x16)
    const int w_row = warp * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> q_frag[4];
    #pragma unroll
    for (int kd = 0; kd < 4; kd++) {
        wmma::load_matrix_sync(q_frag[kd], &sQ[w_row][kd * 16], kPadStride);
    }

    const int min_kv = (window_size > 0 && q_start >= window_size)
                     ? (((q_start - window_size + 1) / kFwdBc) * kFwdBc)
                     : 0;
    const int max_kv = min(S, q_start + kFwdBr);
    int kv_loop_start = min_kv;
    if (doc_b && doc_ids_monotonic && kv_loop_start < max_kv) {
        // Uniform register binary search: jump directly to first KV tile overlapping q_doc_min
        int lo = attn_doc_lower_bound(doc_b, min_kv, max_kv, q_doc_min);
        kv_loop_start = min_kv + ((lo - min_kv) / kFwdBc) * kFwdBc;
    }
    for (int kv_start = kv_loop_start; kv_start < max_kv; kv_start += kFwdBc) {
        if (doc_b) {
            if (doc_ids_monotonic) {
                if (tid < kFwdBc) {
                    int kp = kv_start + tid;
                    sKVDoc[tid] = (kp < S) ? __ldg(&doc_b[kp]) : -1;
                }
                // Synchronized with all warps by the existing __syncthreads() after load K below
            } else {
                __syncthreads();
                if (tid < kFwdBc) {
                    int kp = kv_start + tid;
                    int kd = (kp < S) ? __ldg(&doc_b[kp]) : -1;
                    sKVDoc[tid] = kd;
                    int kmin = attn_warp_min_i32((kp < S) ? kd : INT_MAX);
                    int kmax = attn_warp_max_i32((kp < S) ? kd : INT_MIN);
                    if (tid == 0) {
                        sDocRange[2] = kmin;
                        sDocRange[3] = kmax;
                    }
                }
                __syncthreads();
                if (sDocRange[3] < q_doc_min || sDocRange[2] > q_doc_max) continue;
            }
        }
        // 1. Load K tile [32, 64]
        load_tile_dh64_vec8<kFwdBc>(sKV, K_bh, kv_start, S, HKV, tid);
        __syncthreads();

        // 2. S_tile [16, 32] = Q_warp [16, 64] @ K_tile^T [64, 32] via Tensor Cores
        #pragma unroll
        for (int nb = 0; nb < 2; nb++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            #pragma unroll
            for (int kd = 0; kd < 4; kd++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::col_major> k_frag;
                wmma::load_matrix_sync(k_frag, &sKV[nb * 16][kd * 16], kPadStride);
                wmma::mma_sync(acc_s, q_frag[kd], k_frag, acc_s);
            }
            wmma::store_matrix_sync(&sS[w_row][nb * 16], acc_s, kFwdBc, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Online softmax + causal + SWA + intra-doc mask + rescale sO
        //    Each warp processes its 16 rows; 32 lanes cover all 32 KV columns in lockstep.
        //    Propagates NaN explicitly via __any_sync so divergences are never zeroed out.
        for (int r = 0; r < 16; r++) {
            int row   = w_row + r;
            int q_pos = q_start + row;
            int k_pos = kv_start + lane;

            bool  valid   = (q_pos < S && k_pos < S && k_pos <= q_pos)
                         && (window_size <= 0 || (q_pos - k_pos) < window_size)
                         && (!doc_b || sQDoc[row] == sKVDoc[lane]);
            float score   = valid ? (sS[row][lane] * scale) : -1e30f;
            bool  any_nan = __any_sync(WARP_FULL_MASK, valid && isnan(score));
            float m_old   = sRowM[row];

            if (any_nan || isnan(m_old)) {
                sO[row][lane]      = NAN;
                sO[row][lane + 32] = NAN;
                sP[row][lane]      = float2act(0.0f);
                __syncwarp(WARP_FULL_MASK);
                if (lane == 0) {
                    sRowM[row] = NAN;
                    sRowL[row] = NAN;
                }
            } else {
                float tile_m = attn_warp_max(score);
                if (tile_m > -1e29f) {
                    float m_new = fmaxf(m_old, tile_m);
                    float corr  = (m_old > -1e29f) ? __expf(m_old - m_new) : 0.0f;
                    float p     = valid ? __expf(score - m_new) : 0.0f;
                    float p_sum = attn_warp_sum(p);

                    // Rescale existing 64 output columns in sO[row] (2 cols per lane)
                    sO[row][lane]      *= corr;
                    sO[row][lane + 32] *= corr;
                    sP[row][lane]       = float2act(p);

                    __syncwarp(WARP_FULL_MASK);
                    if (lane == 0) {
                        sRowM[row] = m_new;
                        sRowL[row] = sRowL[row] * corr + p_sum;
                    }
                } else {
                    sP[row][lane] = float2act(0.0f);
                }
            }
        }
        __syncthreads();

        // 4. Load V tile [32, 64] into sKV
        load_tile_dh64_vec8<kFwdBc>(sKV, V_bh, kv_start, S, HKV, tid);
        __syncthreads();

        // 5. sO_warp [16, 64] += sP_warp [16, 32] @ V_tile [32, 64] via Tensor Cores
        wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> p_frag[2];
        wmma::load_matrix_sync(p_frag[0], &sP[w_row][0],  kFwdBc);
        wmma::load_matrix_sync(p_frag[1], &sP[w_row][16], kFwdBc);

        #pragma unroll
        for (int db = 0; db < 4; db++) {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::load_matrix_sync(acc_o, &sO[w_row][db * 16], kDH, wmma::mem_row_major);
            #pragma unroll
            for (int kb = 0; kb < 2; kb++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::row_major> v_frag;
                wmma::load_matrix_sync(v_frag, &sKV[kb * 16][db * 16], kPadStride);
                wmma::mma_sync(acc_o, p_frag[kb], v_frag, acc_o);
            }
            wmma::store_matrix_sync(&sO[w_row][db * 16], acc_o, kDH, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // 6. Normalize by 1/l and write O [B, S, HQ, 64] + LSE [B, HQ, S]
    for (int r = 0; r < 16; r++) {
        int row   = w_row + r;
        int q_pos = q_start + row;
        if (q_pos >= S) continue;

        float l     = sRowL[row];
        float inv_l = isnan(l) ? NAN : ((l > 0.0f) ? (1.0f / l) : 0.0f);
        act_t* o_row = O_bh + ((size_t)q_pos * HQ) * kDH;
        o_row[lane]      = float2act(sO[row][lane]      * inv_l);
        o_row[lane + 32] = float2act(sO[row][lane + 32] * inv_l);

        if (lane == 0) {
            LSE[((size_t)b * HQ + hq) * S + q_pos] =
                isnan(l) ? NAN : (sRowM[row] + __logf(l > 0.0f ? l : 1.0f));
        }
    }
}

// =============================================================================
// Tiled Tensor-Core FlashAttention-2 Backward (DH == 64, Tile = 32x32)
// =============================================================================

// Step 0: D[(b * HQ + hq) * S + i] = dot(dO[b, i, hq, :], O[b, i, hq, :])
__global__ void gqa_bwd_preprocess_dh64_kernel(
    const act_t* __restrict__ dO,
    const act_t* __restrict__ O,
    float* __restrict__ D_buf,
    int B, int S, int HQ)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = B * HQ * S;
    if (idx >= total) return;

    const int i  = idx % S;
    const int hq = (idx / S) % HQ;
    const int b  = idx / (S * HQ);

    const size_t off = (((size_t)b * S + i) * HQ + hq) * 64;
    const uint4* do_v8 = reinterpret_cast<const uint4*>(dO + off);
    const uint4* o_v8  = reinterpret_cast<const uint4*>(O  + off);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        uint4 du = __ldg(&do_v8[k]);
        uint4 ou = __ldg(&o_v8[k]);
        const act_t* dh = reinterpret_cast<const act_t*>(&du);
        const act_t* oh = reinterpret_cast<const act_t*>(&ou);
        #pragma unroll
        for (int e = 0; e < 8; e++)
            sum += act2float(dh[e]) * act2float(oh[e]);
    }
    D_buf[idx] = sum;
}

// Step 1: dKV Kernel — 1 CTA (4 warps) per (kv_tile, b * HKV). Zero atomicAdd!
__global__ __launch_bounds__(128)
void gqa_wmma_bwd_dkv_dh64_kernel(
    const act_t* __restrict__ Q,
    const act_t* __restrict__ K,
    const act_t* __restrict__ V,
    const act_t* __restrict__ dO,
    const float*  __restrict__ LSE,
    const float*  __restrict__ D_buf,
    act_t* __restrict__ dK_out,
    act_t* __restrict__ dV_out,
    int B, int S, int HQ, int HKV, float scale,
    int window_size = 0,
    const int* __restrict__ doc_ids = nullptr,
    bool doc_ids_monotonic = false)
{
    using namespace nvcuda;
    using namespace attn_tc;

    const int kv_block = blockIdx.x;
    const int kv_start = kv_block * kBwdTile;
    if (kv_start >= S) return;

    const int bhkv  = blockIdx.y;
    const int hkv   = bhkv % HKV;
    const int b     = bhkv / HKV;
    const int group = HQ / HKV;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;          // 0..3 -> 2x2 grid over [32, 32] or [32, 64]
    const int lane = tid & 31;
    const int wm   = (warp >> 1) * 16;  // 0 or 16
    const int wn   = (warp &  1) * 16;  // 0 or 16

    alignas(16) __shared__ act_t sK[kBwdTile][kPadStride];          // 4,608 B
    alignas(16) __shared__ act_t sV[kBwdTile][kPadStride];          // 4,608 B
    alignas(16) __shared__ act_t sQdO[kBwdTile][kPadStride];        // 4,608 B (reused for Q and dO)
    alignas(16) __shared__ float  sS[kBwdTile][kBwdTile];            // 4,096 B
    alignas(16) __shared__ float  sdP[kBwdTile][kBwdTile];           // 4,096 B
    alignas(16) __shared__ act_t sPt[kBwdTile][kBwdScoreStride];    // 2,560 B (P^T:  [kv, q])
    alignas(16) __shared__ act_t sdSt[kBwdTile][kBwdScoreStride];   // 2,560 B (dS^T: [kv, q], normalized)
    alignas(16) __shared__ float  sdK[kBwdTile][kDH];                // 8,192 B (FP32 dK accumulator)
    alignas(16) __shared__ float  sTmp[kBwdTile][kDH];               // 8,192 B (WMMA staging)
    alignas(16) __shared__ float  sMaxWarp[4];                       //    16 B
    alignas(16) __shared__ int    sNanWarp[4];                       //    16 B
    alignas(16) __shared__ int    sKVDoc[kBwdTile];                  //   128 B
    alignas(16) __shared__ int    sQDoc[kBwdTile];                   //   128 B
    __shared__ int sDocRange[4]; // [0]=kv_min, [1]=kv_max, [2]=q_min, [3]=q_max

    const act_t* K_bh = K + ((size_t)b * S * HKV + hkv) * kDH;
    const act_t* V_bh = V + ((size_t)b * S * HKV + hkv) * kDH;
    const int*    doc_b = doc_ids ? (doc_ids + (size_t)b * S) : nullptr;

    load_tile_dh64_vec8<kBwdTile>(sK, K_bh, kv_start, S, HKV, tid);
    load_tile_dh64_vec8<kBwdTile>(sV, V_bh, kv_start, S, HKV, tid);
    for (int idx = tid; idx < kBwdTile * kDH; idx += 128)
        (&sdK[0][0])[idx] = 0.0f;
    if (tid < kBwdTile) {
        int kp = kv_start + tid;
        int kd = (doc_b && kp < S) ? __ldg(&doc_b[kp]) : 0;
        sKVDoc[tid] = kd;
        if (doc_b && !doc_ids_monotonic) {
            int kmin = attn_warp_min_i32((kp < S) ? kd : INT_MAX);
            int kmax = attn_warp_max_i32((kp < S) ? kd : INT_MIN);
            if (tid == 0) {
                sDocRange[0] = kmin;
                sDocRange[1] = kmax;
            }
        }
    }

    // dV needs no dynamic rescaling (P in [0, 1]), so keep it directly in WMMA accumulators!
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dv[2];
    wmma::fill_fragment(acc_dv[0], 0.0f);
    wmma::fill_fragment(acc_dv[1], 0.0f);
    __syncthreads();

    const int kv_doc_min = !doc_b ? 0
        : (doc_ids_monotonic ? __ldg(&doc_b[kv_start]) : sDocRange[0]);
    const int kv_doc_max = !doc_b ? 0
        : (doc_ids_monotonic ? __ldg(&doc_b[min(S - 1, kv_start + kBwdTile - 1)]) : sDocRange[1]);
    const int max_q = (window_size > 0) ? min(S, kv_start + kBwdTile + window_size - 1) : S;
    // Uniform register binary search once outside the G-head loop: stop at first token with doc > kv_doc_max
    const int eff_max_q = (doc_b && doc_ids_monotonic && kv_start < max_q)
        ? attn_doc_upper_bound(doc_b, kv_start, max_q, kv_doc_max)
        : max_q;

    for (int g = 0; g < group; g++) {
        const int hq = hkv * group + g;
        const act_t* Q_bh  = Q  + ((size_t)b * S * HQ + hq) * kDH;
        const act_t* dO_bh = dO + ((size_t)b * S * HQ + hq) * kDH;
        const float*  lse_h = LSE   + ((size_t)b * HQ + hq) * S;
        const float*  d_h   = D_buf + ((size_t)b * HQ + hq) * S;

        for (int q_start = kv_start; q_start < eff_max_q; q_start += kBwdTile) {
            if (doc_b) {
                if (doc_ids_monotonic) {
                    if (tid < kBwdTile) {
                        int qp = q_start + tid;
                        sQDoc[tid] = (qp < S) ? __ldg(&doc_b[qp]) : -1;
                    }
                    // Synchronized with all warps by the existing __syncthreads() after load Q below
                } else {
                    __syncthreads();
                    if (tid < kBwdTile) {
                        int qp = q_start + tid;
                        int qd = (qp < S) ? __ldg(&doc_b[qp]) : -1;
                        sQDoc[tid] = qd;
                        int qmin = attn_warp_min_i32((qp < S) ? qd : INT_MAX);
                        int qmax = attn_warp_max_i32((qp < S) ? qd : INT_MIN);
                        if (tid == 0) {
                            sDocRange[2] = qmin;
                            sDocRange[3] = qmax;
                        }
                    }
                    __syncthreads();
                    if (sDocRange[2] > kv_doc_max || sDocRange[3] < kv_doc_min) continue;
                }
            }
            // 1. Load Q [32, 64] -> compute S = Q @ K^T [32, 32] (warp handles 16x16 quadrant [wm, wn])
            load_tile_dh64_vec8<kBwdTile>(sQdO, Q_bh, q_start, S, HQ, tid);
            __syncthreads();

            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
                wmma::fill_fragment(acc_s, 0.0f);
                #pragma unroll
                for (int kd = 0; kd < 4; kd++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> qa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::col_major> kb;
                    wmma::load_matrix_sync(qa, &sQdO[wm][kd * 16], kPadStride);
                    wmma::load_matrix_sync(kb, &sK[wn][kd * 16],   kPadStride);
                    wmma::mma_sync(acc_s, qa, kb, acc_s);
                }
                wmma::store_matrix_sync(&sS[wm][wn], acc_s, kBwdTile, wmma::mem_row_major);
            }
            __syncthreads();

            // 2. Load dO [32, 64] -> compute dP = dO @ V^T [32, 32]
            load_tile_dh64_vec8<kBwdTile>(sQdO, dO_bh, q_start, S, HQ, tid);
            __syncthreads();

            {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dp;
                wmma::fill_fragment(acc_dp, 0.0f);
                #pragma unroll
                for (int kd = 0; kd < 4; kd++) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> doa;
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::col_major> vb;
                    wmma::load_matrix_sync(doa, &sQdO[wm][kd * 16], kPadStride);
                    wmma::load_matrix_sync(vb,  &sV[wn][kd * 16],   kPadStride);
                    wmma::mma_sync(acc_dp, doa, vb, acc_dp);
                }
                wmma::store_matrix_sync(&sdP[wm][wn], acc_dp, kBwdTile, wmma::mem_row_major);
            }
            __syncthreads();

            // 3. Elementwise P and dS on [32, 32] + find tile max(|dS|) with explicit NaN/Inf propagation
            float local_max = 0.0f;
            bool  local_bad = false;
            #pragma unroll
            for (int idx = tid; idx < kBwdTile * kBwdTile; idx += 128) {
                int r     = idx >> 5;
                int c     = idx & 31;
                int q_pos = q_start  + r;
                int k_pos = kv_start + c;
                float p  = 0.0f;
                float ds = 0.0f;
                const bool valid = (q_pos < S && k_pos < S && k_pos <= q_pos)
                                && (window_size <= 0 || (q_pos - k_pos) < window_size)
                                && (!doc_b || sQDoc[r] == sKVDoc[c]);
                if (valid) {
                    p  = __expf(sS[r][c] * scale - lse_h[q_pos]);
                    ds = p * (sdP[r][c] - d_h[q_pos]) * scale;
                    if (!isfinite(ds) || !isfinite(p)) local_bad = true;
                }
                sPt[c][r] = float2act(p);
                sS[r][c]  = ds; // stash exact FP32 dS in sS
                local_max = fmaxf(local_max, fabsf(ds));
            }
            float wmax = attn_warp_max(local_max);
            int   wbad = __any_sync(WARP_FULL_MASK, local_bad) ? 1 : 0;
            if (lane == 0) {
                sMaxWarp[warp] = wmax;
                sNanWarp[warp] = wbad;
            }
            __syncthreads();

            const bool tile_bad = ((sNanWarp[0] | sNanWarp[1] | sNanWarp[2] | sNanWarp[3]) != 0);
            float ds_max = fmaxf(fmaxf(sMaxWarp[0], sMaxWarp[1]),
                                 fmaxf(sMaxWarp[2], sMaxWarp[3]));
            float inv_ds = (!tile_bad && ds_max > 0.0f) ? (1.0f / ds_max) : 0.0f;

            #pragma unroll
            for (int idx = tid; idx < kBwdTile * kBwdTile; idx += 128) {
                int r = idx >> 5;
                int c = idx & 31;
                sdSt[c][r] = float2act(sS[r][c] * inv_ds);
            }
            __syncthreads();

            // 4. dV [32, 64] += P^T [32, 32] @ dO [32, 64] (sQdO currently holds dO!)
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> pt_frag[2];
                wmma::load_matrix_sync(pt_frag[0], &sPt[wm][0],  kBwdScoreStride);
                wmma::load_matrix_sync(pt_frag[1], &sPt[wm][16], kBwdScoreStride);
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int col = wn * 2 + sub * 16; // wn in {0,16} -> wn*2 in {0,32}
                    #pragma unroll
                    for (int kb = 0; kb < 2; kb++) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::row_major> do_frag;
                        wmma::load_matrix_sync(do_frag, &sQdO[kb * 16][col], kPadStride);
                        wmma::mma_sync(acc_dv[sub], pt_frag[kb], do_frag, acc_dv[sub]);
                    }
                }
            }
            __syncthreads();

            // 5. Reload Q [32, 64] and accumulate dK += ds_max * (dS_norm^T [32, 32] @ Q [32, 64])
            if (tile_bad) {
                for (int idx = tid; idx < kBwdTile * kDH; idx += 128)
                    (&sdK[0][0])[idx] = NAN;
                __syncthreads();
            } else if (ds_max > 0.0f) {
                load_tile_dh64_vec8<kBwdTile>(sQdO, Q_bh, q_start, S, HQ, tid);
                __syncthreads();

                wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> dst_frag[2];
                wmma::load_matrix_sync(dst_frag[0], &sdSt[wm][0],  kBwdScoreStride);
                wmma::load_matrix_sync(dst_frag[1], &sdSt[wm][16], kBwdScoreStride);
                #pragma unroll
                for (int sub = 0; sub < 2; sub++) {
                    int col = wn * 2 + sub * 16;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dk;
                    wmma::fill_fragment(acc_dk, 0.0f);
                    #pragma unroll
                    for (int kb = 0; kb < 2; kb++) {
                        wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::row_major> q_frag;
                        wmma::load_matrix_sync(q_frag, &sQdO[kb * 16][col], kPadStride);
                        wmma::mma_sync(acc_dk, dst_frag[kb], q_frag, acc_dk);
                    }
                    wmma::store_matrix_sync(&sTmp[wm][col], acc_dk, kDH, wmma::mem_row_major);
                }
                __syncthreads();

                for (int idx = tid; idx < kBwdTile * kDH; idx += 128)
                    (&sdK[0][0])[idx] += (&sTmp[0][0])[idx] * ds_max;
                __syncthreads();
            }
        }
    }

    // Store acc_dv into sTmp and write both dK_out and dV_out in FP16
    wmma::store_matrix_sync(&sTmp[wm][wn * 2],      acc_dv[0], kDH, wmma::mem_row_major);
    wmma::store_matrix_sync(&sTmp[wm][wn * 2 + 16], acc_dv[1], kDH, wmma::mem_row_major);
    __syncthreads();

    act_t* dK_bh = dK_out + ((size_t)b * S * HKV + hkv) * kDH;
    act_t* dV_bh = dV_out + ((size_t)b * S * HKV + hkv) * kDH;
    for (int idx = tid; idx < kBwdTile * kDH; idx += 128) {
        int r     = idx >> 6;
        int c     = idx & 63;
        int k_pos = kv_start + r;
        if (k_pos < S) {
            size_t off = ((size_t)k_pos * HKV) * kDH + c;
            dK_bh[off] = float2act(sdK[r][c]);
            dV_bh[off] = float2act(sTmp[r][c]);
        }
    }
}

// Step 2: dQ Kernel — 1 CTA (4 warps) per (q_tile, b * HQ). Zero atomicAdd!
__global__ __launch_bounds__(128)
void gqa_wmma_bwd_dq_dh64_kernel(
    const act_t* __restrict__ Q,
    const act_t* __restrict__ K,
    const act_t* __restrict__ V,
    const act_t* __restrict__ dO,
    const float*  __restrict__ LSE,
    const float*  __restrict__ D_buf,
    act_t* __restrict__ dQ_out,
    int B, int S, int HQ, int HKV, float scale,
    int window_size = 0,
    const int* __restrict__ doc_ids = nullptr,
    bool doc_ids_monotonic = false)
{
    using namespace nvcuda;
    using namespace attn_tc;

    const int q_block = blockIdx.x;
    const int q_start = q_block * kBwdTile;
    if (q_start >= S) return;

    const int bh  = blockIdx.y;
    const int hq  = bh % HQ;
    const int b   = bh / HQ;
    const int hkv = hq / (HQ / HKV);

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (warp >> 1) * 16;
    const int wn   = (warp &  1) * 16;

    alignas(16) __shared__ act_t sQ[kBwdTile][kPadStride];   // 4,608 B
    alignas(16) __shared__ act_t sdO[kBwdTile][kPadStride];  // 4,608 B
    alignas(16) __shared__ act_t sKV[kBwdTile][kPadStride];  // 4,608 B (reused for K and V)
    alignas(16) __shared__ float  sS[kBwdTile][kBwdTile];     // 4,096 B
    alignas(16) __shared__ float  sdP[kBwdTile][kBwdTile];    // 4,096 B
    alignas(16) __shared__ act_t sdS[kBwdTile][kBwdTile];    // 2,048 B (normalized dS [q, kv])
    alignas(16) __shared__ float  sdQ[kBwdTile][kDH];         // 8,192 B (FP32 dQ accumulator)
    alignas(16) __shared__ float  sTmp[kBwdTile][kDH];        // 8,192 B (WMMA staging)
    alignas(16) __shared__ float  sLSE[kBwdTile];             //   128 B
    alignas(16) __shared__ float  sDi[kBwdTile];              //   128 B
    alignas(16) __shared__ float  sMaxWarp[4];                //    16 B
    alignas(16) __shared__ int    sNanWarp[4];                //    16 B
    alignas(16) __shared__ int    sQDoc[kBwdTile];            //   128 B
    alignas(16) __shared__ int    sKVDoc[kBwdTile];           //   128 B
    __shared__ int sDocRange[4]; // [0]=q_min, [1]=q_max, [2]=kv_min, [3]=kv_max

    const act_t* Q_bh  = Q  + ((size_t)b * S * HQ  + hq)  * kDH;
    const act_t* dO_bh = dO + ((size_t)b * S * HQ  + hq)  * kDH;
    const act_t* K_bh  = K  + ((size_t)b * S * HKV + hkv) * kDH;
    const act_t* V_bh  = V  + ((size_t)b * S * HKV + hkv) * kDH;
    const int*    doc_b = doc_ids ? (doc_ids + (size_t)b * S) : nullptr;

    load_tile_dh64_vec8<kBwdTile>(sQ,  Q_bh,  q_start, S, HQ, tid);
    load_tile_dh64_vec8<kBwdTile>(sdO, dO_bh, q_start, S, HQ, tid);
    for (int idx = tid; idx < kBwdTile * kDH; idx += 128)
        (&sdQ[0][0])[idx] = 0.0f;
    if (tid < kBwdTile) {
        int q_pos = q_start + tid;
        size_t l_idx = ((size_t)b * HQ + hq) * S + q_pos;
        sLSE[tid]  = (q_pos < S) ? LSE[l_idx]   : 0.0f;
        sDi[tid]   = (q_pos < S) ? D_buf[l_idx] : 0.0f;
        int qd     = (doc_b && q_pos < S) ? __ldg(&doc_b[q_pos]) : 0;
        sQDoc[tid] = qd;
        if (doc_b && !doc_ids_monotonic) {
            int qmin = attn_warp_min_i32((q_pos < S) ? qd : INT_MAX);
            int qmax = attn_warp_max_i32((q_pos < S) ? qd : INT_MIN);
            if (tid == 0) {
                sDocRange[0] = qmin;
                sDocRange[1] = qmax;
            }
        }
    }
    __syncthreads();

    const int q_doc_min = !doc_b ? 0
        : (doc_ids_monotonic ? __ldg(&doc_b[q_start]) : sDocRange[0]);
    const int q_doc_max = !doc_b ? 0
        : (doc_ids_monotonic ? __ldg(&doc_b[min(S - 1, q_start + kBwdTile - 1)]) : sDocRange[1]);

    wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> q_frag[4];
    wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> do_frag[4];
    #pragma unroll
    for (int kd = 0; kd < 4; kd++) {
        wmma::load_matrix_sync(q_frag[kd],  &sQ[wm][kd * 16],  kPadStride);
        wmma::load_matrix_sync(do_frag[kd], &sdO[wm][kd * 16], kPadStride);
    }

    const int min_kv = (window_size > 0 && q_start >= window_size)
                     ? (((q_start - window_size + 1) / kBwdTile) * kBwdTile)
                     : 0;
    const int max_kv = min(S, q_start + kBwdTile);
    int kv_loop_start = min_kv;
    if (doc_b && doc_ids_monotonic && kv_loop_start < max_kv) {
        int lo = attn_doc_lower_bound(doc_b, min_kv, max_kv, q_doc_min);
        kv_loop_start = min_kv + ((lo - min_kv) / kBwdTile) * kBwdTile;
    }
    for (int kv_start = kv_loop_start; kv_start < max_kv; kv_start += kBwdTile) {
        if (doc_b) {
            if (doc_ids_monotonic) {
                if (tid < kBwdTile) {
                    int kp = kv_start + tid;
                    sKVDoc[tid] = (kp < S) ? __ldg(&doc_b[kp]) : -1;
                }
                // Synchronized with all warps by the existing __syncthreads() after load V below
            } else {
                __syncthreads();
                if (tid < kBwdTile) {
                    int kp = kv_start + tid;
                    int kd = (kp < S) ? __ldg(&doc_b[kp]) : -1;
                    sKVDoc[tid] = kd;
                    int kmin = attn_warp_min_i32((kp < S) ? kd : INT_MAX);
                    int kmax = attn_warp_max_i32((kp < S) ? kd : INT_MIN);
                    if (tid == 0) {
                        sDocRange[2] = kmin;
                        sDocRange[3] = kmax;
                    }
                }
                __syncthreads();
                if (sDocRange[3] < q_doc_min || sDocRange[2] > q_doc_max) continue;
            }
        }
        // 1. Load V [32, 64] -> dP = dO @ V^T [32, 32]
        load_tile_dh64_vec8<kBwdTile>(sKV, V_bh, kv_start, S, HKV, tid);
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dp;
            wmma::fill_fragment(acc_dp, 0.0f);
            #pragma unroll
            for (int kd = 0; kd < 4; kd++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::col_major> vb;
                wmma::load_matrix_sync(vb, &sKV[wn][kd * 16], kPadStride);
                wmma::mma_sync(acc_dp, do_frag[kd], vb, acc_dp);
            }
            wmma::store_matrix_sync(&sdP[wm][wn], acc_dp, kBwdTile, wmma::mem_row_major);
        }
        __syncthreads();

        // 2. Load K [32, 64] -> S = Q @ K^T [32, 32] (keep K in sKV for dQ = dS @ K!)
        load_tile_dh64_vec8<kBwdTile>(sKV, K_bh, kv_start, S, HKV, tid);
        __syncthreads();

        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s;
            wmma::fill_fragment(acc_s, 0.0f);
            #pragma unroll
            for (int kd = 0; kd < 4; kd++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::col_major> kb;
                wmma::load_matrix_sync(kb, &sKV[wn][kd * 16], kPadStride);
                wmma::mma_sync(acc_s, q_frag[kd], kb, acc_s);
            }
            wmma::store_matrix_sync(&sS[wm][wn], acc_s, kBwdTile, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. Compute dS + safe per-tile max(|dS|) normalization with explicit NaN/Inf propagation
        float local_max = 0.0f;
        bool  local_bad = false;
        #pragma unroll
        for (int idx = tid; idx < kBwdTile * kBwdTile; idx += 128) {
            int r     = idx >> 5;
            int c     = idx & 31;
            int q_pos = q_start  + r;
            int k_pos = kv_start + c;
            float ds = 0.0f;
            const bool valid = (q_pos < S && k_pos < S && k_pos <= q_pos)
                            && (window_size <= 0 || (q_pos - k_pos) < window_size)
                            && (!doc_b || sQDoc[r] == sKVDoc[c]);
            if (valid) {
                float p = __expf(sS[r][c] * scale - sLSE[r]);
                ds = p * (sdP[r][c] - sDi[r]) * scale;
                if (!isfinite(ds) || !isfinite(p)) local_bad = true;
            }
            sS[r][c]  = ds;
            local_max = fmaxf(local_max, fabsf(ds));
        }
        float wmax = attn_warp_max(local_max);
        int   wbad = __any_sync(WARP_FULL_MASK, local_bad) ? 1 : 0;
        if (lane == 0) {
            sMaxWarp[warp] = wmax;
            sNanWarp[warp] = wbad;
        }
        __syncthreads();

        const bool tile_bad = ((sNanWarp[0] | sNanWarp[1] | sNanWarp[2] | sNanWarp[3]) != 0);
        float ds_max = fmaxf(fmaxf(sMaxWarp[0], sMaxWarp[1]),
                             fmaxf(sMaxWarp[2], sMaxWarp[3]));
        if (tile_bad) {
            for (int idx = tid; idx < kBwdTile * kDH; idx += 128)
                (&sdQ[0][0])[idx] = NAN;
            __syncthreads();
        } else if (ds_max > 0.0f) {
            float inv_ds = 1.0f / ds_max;
            #pragma unroll
            for (int idx = tid; idx < kBwdTile * kBwdTile; idx += 128) {
                int r = idx >> 5;
                int c = idx & 31;
                sdS[r][c] = float2act(sS[r][c] * inv_ds);
            }
            __syncthreads();

            // 4. dQ += ds_max * (dS_norm [32, 32] @ K [32, 64]) (sKV still holds K!)
            wmma::fragment<wmma::matrix_a, 16, 16, 16, act_t, wmma::row_major> ds_frag[2];
            wmma::load_matrix_sync(ds_frag[0], &sdS[wm][0],  kBwdTile);
            wmma::load_matrix_sync(ds_frag[1], &sdS[wm][16], kBwdTile);
            #pragma unroll
            for (int sub = 0; sub < 2; sub++) {
                int col = wn * 2 + sub * 16;
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_dq;
                wmma::fill_fragment(acc_dq, 0.0f);
                #pragma unroll
                for (int kb = 0; kb < 2; kb++) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, act_t, wmma::row_major> k_frag;
                    wmma::load_matrix_sync(k_frag, &sKV[kb * 16][col], kPadStride);
                    wmma::mma_sync(acc_dq, ds_frag[kb], k_frag, acc_dq);
                }
                wmma::store_matrix_sync(&sTmp[wm][col], acc_dq, kDH, wmma::mem_row_major);
            }
            __syncthreads();

            for (int idx = tid; idx < kBwdTile * kDH; idx += 128)
                (&sdQ[0][0])[idx] += (&sTmp[0][0])[idx] * ds_max;
            __syncthreads();
        }
    }

    act_t* dQ_bh = dQ_out + ((size_t)b * S * HQ + hq) * kDH;
    for (int idx = tid; idx < kBwdTile * kDH; idx += 128) {
        int r     = idx >> 6;
        int c     = idx & 63;
        int q_pos = q_start + r;
        if (q_pos < S)
            dQ_bh[((size_t)q_pos * HQ) * kDH + c] = float2act(sdQ[r][c]);
    }
}

// =============================================================================
// PLAN_05 Package E: Attention Dispatch Instrumentation (fast vs reference)
// =============================================================================
struct AttnDispatchStats {
    std::atomic<uint64_t> fwd_wmma_hits{0};
    std::atomic<uint64_t> fwd_ref_hits{0};
    std::atomic<uint64_t> bwd_wmma_hits{0};
    std::atomic<uint64_t> bwd_ref_hits{0};
    std::atomic<uint64_t> bwd_d_fallback_allocs{0};
    std::atomic<uint64_t> bwd_ref_fallback_allocs{0};
};

inline AttnDispatchStats& attn_dispatch_stats() {
    static AttnDispatchStats s;
    return s;
}

inline void reset_attn_dispatch_stats() {
    auto& s = attn_dispatch_stats();
    s.fwd_wmma_hits.store(0, std::memory_order_relaxed);
    s.fwd_ref_hits.store(0, std::memory_order_relaxed);
    s.bwd_wmma_hits.store(0, std::memory_order_relaxed);
    s.bwd_ref_hits.store(0, std::memory_order_relaxed);
    s.bwd_d_fallback_allocs.store(0, std::memory_order_relaxed);
    s.bwd_ref_fallback_allocs.store(0, std::memory_order_relaxed);
}

// =============================================================================
// Public Host Launchers
// =============================================================================

static inline void launch_gqa_attn_fwd(
    const act_t* Q, const act_t* K, const act_t* V,
    act_t* O, float* LSE,
    int B, int S, int HQ, int HKV, int DH, float scale, cudaStream_t stream,
    int window_size = 0, const int* doc_ids = nullptr,
    bool force_reference = false,
    bool doc_ids_monotonic = false)
{
    if (B <= 0 || S <= 0 || HQ <= 0) return;
    if (!force_reference && DH == 64 && HKV > 0 && (HQ % HKV) == 0 &&
        ((((uintptr_t)Q | (uintptr_t)K | (uintptr_t)V) & 15u) == 0u)) {
        attn_dispatch_stats().fwd_wmma_hits.fetch_add(1, std::memory_order_relaxed);
        dim3 grid((S + attn_tc::kFwdBr - 1) / attn_tc::kFwdBr, B * HQ);
        gqa_wmma_fwd_dh64_kernel<<<grid, 128, 0, stream>>>(
            Q, K, V, O, LSE, B, S, HQ, HKV, scale, window_size, doc_ids, doc_ids_monotonic);
    } else {
        attn_dispatch_stats().fwd_ref_hits.fetch_add(1, std::memory_order_relaxed);
        launch_gqa_attn_fwd_ref(Q, K, V, O, LSE, B, S, HQ, HKV, DH, scale, stream, window_size, doc_ids);
    }
}

__global__ void attn_cast_f32_f16_kernel(
    const float* __restrict__ src, act_t* __restrict__ dst, size_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = float2act(src[i]);
}

// Direct FP16-grad backward launcher (used by ts::backward: eliminates 3 FP32
// scratch tensors, 3 fill_zero calls, and 3 FP32->FP16 cast launches per layer!)
static inline void launch_gqa_attn_bwd_fp16(
    const act_t* Q, const act_t* K, const act_t* V,
    const act_t* O, const act_t* dO, const float* LSE,
    act_t* dQ, act_t* dK, act_t* dV,
    int B, int S, int HQ, int HKV, int DH, float scale, cudaStream_t stream,
    int window_size = 0, const int* doc_ids = nullptr,
    bool force_reference = false,
    bool doc_ids_monotonic = false)
{
    if (B <= 0 || S <= 0 || HQ <= 0) return;
    if (!force_reference && DH == 64 && HKV > 0 && (HQ % HKV) == 0 &&
        ((((uintptr_t)Q | (uintptr_t)K | (uintptr_t)V | (uintptr_t)O | (uintptr_t)dO) & 15u) == 0u)) {
        attn_dispatch_stats().bwd_wmma_hits.fetch_add(1, std::memory_order_relaxed);
        const size_t n_rows = (size_t)B * HQ * S;
        cuda::ArenaScope d_scope;
        float* d_D = (float*)cuda::arena.alloc(n_rows * sizeof(float));
        bool from_arena = (d_D != nullptr);
        if (!d_D) {
            attn_dispatch_stats().bwd_d_fallback_allocs.fetch_add(1, std::memory_order_relaxed);
            cudaError_t err = cudaMallocAsync(&d_D, n_rows * sizeof(float), stream);
            if (err != cudaSuccess || !d_D) {
                fprintf(stderr, "[FATAL] launch_gqa_attn_bwd_fp16 cudaMallocAsync(d_D, %zu B) failed: %s\n",
                        n_rows * sizeof(float), cudaGetErrorString(err));
                std::abort();
            }
        }

        int pre_blocks = (int)((n_rows + 255) / 256);
        gqa_bwd_preprocess_dh64_kernel<<<pre_blocks, 256, 0, stream>>>(dO, O, d_D, B, S, HQ);

        int n_tiles = (S + attn_tc::kBwdTile - 1) / attn_tc::kBwdTile;
        gqa_wmma_bwd_dkv_dh64_kernel<<<dim3(n_tiles, B * HKV), 128, 0, stream>>>(
            Q, K, V, dO, LSE, d_D, dK, dV, B, S, HQ, HKV, scale, window_size, doc_ids, doc_ids_monotonic);
        gqa_wmma_bwd_dq_dh64_kernel<<<dim3(n_tiles, B * HQ), 128, 0, stream>>>(
            Q, K, V, dO, LSE, d_D, dQ, B, S, HQ, HKV, scale, window_size, doc_ids, doc_ids_monotonic);

        if (!from_arena) cudaFreeAsync(d_D, stream);
    } else {
        attn_dispatch_stats().bwd_ref_hits.fetch_add(1, std::memory_order_relaxed);
        // Arbitrary-DH fallback via temporary FP32 accumulators
        cuda::ArenaScope fb_scope;
        const size_t n_q  = (size_t)B * S * HQ  * DH;
        const size_t n_kv = (size_t)B * S * HKV * DH;
        float* dQf = (float*)cuda::arena.alloc(n_q  * sizeof(float));
        float* dKf = (float*)cuda::arena.alloc(n_kv * sizeof(float));
        float* dVf = (float*)cuda::arena.alloc(n_kv * sizeof(float));
        bool from_arena = (dQf && dKf && dVf);
        if (!from_arena) {
            attn_dispatch_stats().bwd_ref_fallback_allocs.fetch_add(1, std::memory_order_relaxed);
            dQf = nullptr; dKf = nullptr; dVf = nullptr;
            cudaError_t e1 = cudaMallocAsync(&dQf, n_q  * sizeof(float), stream);
            cudaError_t e2 = cudaMallocAsync(&dKf, n_kv * sizeof(float), stream);
            cudaError_t e3 = cudaMallocAsync(&dVf, n_kv * sizeof(float), stream);
            if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess || !dQf || !dKf || !dVf) {
                fprintf(stderr, "[FATAL] launch_gqa_attn_bwd_fp16 fallback cudaMallocAsync failed: %s / %s / %s\n",
                        cudaGetErrorString(e1), cudaGetErrorString(e2), cudaGetErrorString(e3));
                std::abort();
            }
        }
        cudaMemsetAsync(dQf, 0, n_q  * sizeof(float), stream);
        cudaMemsetAsync(dKf, 0, n_kv * sizeof(float), stream);
        cudaMemsetAsync(dVf, 0, n_kv * sizeof(float), stream);

        launch_gqa_attn_bwd_ref(Q, K, V, dO, LSE, dQf, dKf, dVf, B, S, HQ, HKV, DH, scale, stream, window_size, doc_ids);
        attn_cast_f32_f16_kernel<<<(unsigned)((n_q  + 255) / 256), 256, 0, stream>>>(dQf, dQ, n_q);
        attn_cast_f32_f16_kernel<<<(unsigned)((n_kv + 255) / 256), 256, 0, stream>>>(dKf, dK, n_kv);
        attn_cast_f32_f16_kernel<<<(unsigned)((n_kv + 255) / 256), 256, 0, stream>>>(dVf, dV, n_kv);

        if (!from_arena) {
            cudaFreeAsync(dQf, stream);
            cudaFreeAsync(dKf, stream);
            cudaFreeAsync(dVf, stream);
        }
    }
}

// Legacy FP32-grad signature kept for full backward compatibility
static inline void launch_gqa_attn_bwd(
    const act_t* Q, const act_t* K, const act_t* V, const act_t* dO,
    const float* LSE, float* dQ, float* dK, float* dV,
    int B, int S, int HQ, int HKV, int DH, float scale, cudaStream_t stream,
    int window_size = 0, const int* doc_ids = nullptr)
{
    launch_gqa_attn_bwd_ref(Q, K, V, dO, LSE, dQ, dK, dV, B, S, HQ, HKV, DH, scale, stream, window_size, doc_ids);
}
