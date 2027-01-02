// =============================================================================
// cuda_kernels.cu — Fused & Vectorized CUDA kernel implementations (Phase 1 + 2)
// =============================================================================
#include "cuda_kernels.cuh"
#include "cuda_context.h"
#include <cuda_fp16.h>
#include "cuda_dtype.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>

// ─── Kernel utilities ──────────────────────────────────────────────────────
__device__ inline float warp_reduce_sum(float val) {
    for (int offset = 16; offset > 0; offset >>= 1)
        val += __shfl_down_sync(0xffffffffu, val, offset);
    return val;
}

// Block-wide sum reduction.
// REQUIRES blockDim.x to be a power of two and >= 64 (all callers use 256).
// The tree loop must run down to s == 32 *inclusive* so that exactly 32 live
// partials remain for the warp-shuffle stage to fold.
__device__ inline float block_reduce_sum(float val, float* shared, int tid) {
    shared[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s >= 32; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    if (tid < 32) {
        float w = shared[tid];
        w += __shfl_down_sync(0xffffffffu, w, 16);
        w += __shfl_down_sync(0xffffffffu, w, 8);
        w += __shfl_down_sync(0xffffffffu, w, 4);
        w += __shfl_down_sync(0xffffffffu, w, 2);
        w += __shfl_down_sync(0xffffffffu, w, 1);
        if (tid == 0) shared[0] = w;
    }
    __syncthreads();
    float res = shared[0];
    __syncthreads(); // prevent next-iteration shared[0] write from racing with warp read of shared[0]
    return res;
}

__device__ inline unsigned int block_reduce_sum_u32(unsigned int val, unsigned int* shared, int tid) {
    shared[tid] = val;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) shared[tid] += shared[tid + s];
        __syncthreads();
    }
    unsigned int res = shared[0];
    __syncthreads();
    return res;
}

// =============================================================================
// RMSNorm Fused — Forward (Warp-packed D=64 QK-Norm + Vectorized uint4 + scalar)
// =============================================================================
// Fast path for QK-Norm (D == 64): 8 threads/row = 4 rows/warp = 32 rows/block.
// 100% warp occupancy, zero __syncthreads(), zero dynamic shared memory.
__global__ void rms_norm_forward_d64_kernel(
    const act_t* __restrict__ x,
    const act_t* __restrict__ gamma,
    act_t* __restrict__ y,
    float* __restrict__ saved_rsqrt,
    act_t* __restrict__ saved_normed,
    int N_rows, float eps)
{
    const int tid   = threadIdx.x;
    const int lane8 = tid & 7;
    const int row   = blockIdx.x * 32 + (tid >> 3);

    float x_reg[8];
    float sum_sq = 0.0f;
    if (row < N_rows) {
        const uint4* x_row_v8 = reinterpret_cast<const uint4*>(x + (size_t)row * 64);
        uint4 pack = __ldg(&x_row_v8[lane8]);
        const act_t* h = reinterpret_cast<const act_t*>(&pack);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float v = act2float(h[k]);
            x_reg[k] = v;
            sum_sq += v * v;
        }
    }

    // All 32 lanes participate; XOR with 4, 2, 1 stays strictly inside each 8-lane sub-warp.
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 4);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 2);
    sum_sq += __shfl_xor_sync(0xffffffffu, sum_sq, 1);

    if (row >= N_rows) return;

    float rsqrt = rsqrtf(sum_sq * (1.0f / 64.0f) + eps);
    if (lane8 == 0) saved_rsqrt[row] = rsqrt;

    const uint4* g_v8 = reinterpret_cast<const uint4*>(gamma);
    uint4 g_pack = __ldg(&g_v8[lane8]);
    const act_t* gh = reinterpret_cast<const act_t*>(&g_pack);

    uint4 y_pack, n_pack;
    act_t* yh = reinterpret_cast<act_t*>(&y_pack);
    act_t* nh = reinterpret_cast<act_t*>(&n_pack);
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        float normed = x_reg[k] * rsqrt;
        yh[k] = float2act(normed * act2float(gh[k]));
        nh[k] = float2act(normed);
    }
    reinterpret_cast<uint4*>(y + (size_t)row * 64)[lane8]            = y_pack;
    reinterpret_cast<uint4*>(saved_normed + (size_t)row * 64)[lane8] = n_pack;
}

template<int MAX_VEC>
__global__ void rms_norm_forward_vec8_kernel(
    const act_t* __restrict__ x,
    const act_t* __restrict__ gamma,
    act_t* __restrict__ y,
    float* __restrict__ saved_rsqrt,
    act_t* __restrict__ saved_normed,
    int N_rows, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= N_rows) return;

    extern __shared__ float smean[];
    const int tid   = threadIdx.x;
    const int vec_D = D >> 3;

    const uint4* x_row_v8 = reinterpret_cast<const uint4*>(x + (size_t)row * D);
    const uint4* g_v8     = reinterpret_cast<const uint4*>(gamma);
    uint4*       y_row_v8 = reinterpret_cast<uint4*>(y + (size_t)row * D);
    uint4*       n_row_v8 = reinterpret_cast<uint4*>(saved_normed + (size_t)row * D);

    float x_reg[MAX_VEC][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int m = 0; m < MAX_VEC; m++) {
        int vid = tid + m * 256;
        if (vid < vec_D) {
            uint4 pack = __ldg(&x_row_v8[vid]);
            const act_t* h = reinterpret_cast<const act_t*>(&pack);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float v = act2float(h[k]);
                x_reg[m][k] = v;
                sum_sq += v * v;
            }
        }
    }

    float total_sq = block_reduce_sum(sum_sq, smean, tid);
    float rsqrt    = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) saved_rsqrt[row] = rsqrt;

    #pragma unroll
    for (int m = 0; m < MAX_VEC; m++) {
        int vid = tid + m * 256;
        if (vid < vec_D) {
            uint4 g_pack = __ldg(&g_v8[vid]);
            const act_t* gh = reinterpret_cast<const act_t*>(&g_pack);
            uint4 y_pack, n_pack;
            act_t* yh = reinterpret_cast<act_t*>(&y_pack);
            act_t* nh = reinterpret_cast<act_t*>(&n_pack);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float normed = x_reg[m][k] * rsqrt;
                yh[k] = float2act(normed * act2float(gh[k]));
                nh[k] = float2act(normed);
            }
            y_row_v8[vid] = y_pack;
            n_row_v8[vid] = n_pack;
        }
    }
}

__global__ void rms_norm_forward_kernel(
    const act_t* __restrict__ x,
    const act_t* __restrict__ gamma,
    act_t* __restrict__ y,
    float* __restrict__ saved_rsqrt,
    act_t* __restrict__ saved_normed,
    int B, int S, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= B * S) return;

    extern __shared__ float sdata[];
    float* smean = sdata;
    int tid = threadIdx.x;

    const act_t* x_row = x + (size_t)row * D;
    act_t* y_row = y + (size_t)row * D;
    act_t* n_row = saved_normed + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = act2float(x_row[i]);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smean, tid);
    float rsqrt = rsqrtf(total_sq / (float)D + eps);

    if (tid == 0) saved_rsqrt[row] = rsqrt;

    for (int i = tid; i < D; i += blockDim.x) {
        float v = act2float(x_row[i]);
        float g = act2float(__ldg(&gamma[i]));
        float normed = v * rsqrt;
        y_row[i] = float2act(normed * g);
        n_row[i] = float2act(normed);
    }
}

void rms_norm_fused_kernel_forward(
    const act_t* x, const act_t* gamma,
    act_t* y, float* saved_rsqrt, act_t* saved_normed,
    int B, int S, int D, float eps,
    cudaStream_t stream)
{
    const int N_rows = B * S;
    if (N_rows <= 0 || D <= 0) return;
    const size_t shared_bytes = 256 * sizeof(float);
    const bool aligned16 = ((D % 8) == 0) &&
        ((((uintptr_t)x | (uintptr_t)gamma | (uintptr_t)y | (uintptr_t)saved_normed) & 15) == 0);

    if (aligned16 && D == 64) {
        const int grid = (N_rows + 31) / 32;
        rms_norm_forward_d64_kernel<<<grid, 256, 0, stream>>>(
            x, gamma, y, saved_rsqrt, saved_normed, N_rows, eps);
    } else if (aligned16 && D <= 2048) {
        rms_norm_forward_vec8_kernel<1><<<N_rows, 256, shared_bytes, stream>>>(
            x, gamma, y, saved_rsqrt, saved_normed, N_rows, D, eps);
    } else if (aligned16 && D <= 4096) {
        rms_norm_forward_vec8_kernel<2><<<N_rows, 256, shared_bytes, stream>>>(
            x, gamma, y, saved_rsqrt, saved_normed, N_rows, D, eps);
    } else {
        rms_norm_forward_kernel<<<N_rows, 256, shared_bytes, stream>>>(
            x, gamma, y, saved_rsqrt, saved_normed, B, S, D, eps);
    }
}

// =============================================================================
// Fused Residual Add + RMSNorm — Forward
//   x_inout[i] = act_add(x_inout[i], residual_add[i])
//   y[i]       = rms_norm(x_inout)[i] * gamma[col]
// Bit-identical to elementwise_add_fp16 + rms_norm_fused_kernel_forward, while
// saving 1 kernel launch and 2 full HBM passes over [B*S, D] per sublayer!
// =============================================================================
template<int MAX_VEC>
__global__ void fused_add_rms_norm_forward_vec8_kernel(
    act_t* __restrict__ x_inout,
    const act_t* __restrict__ residual_add,
    const act_t* __restrict__ gamma,
    act_t* __restrict__ y,
    float* __restrict__ saved_rsqrt,
    act_t* __restrict__ saved_normed,
    int N_rows, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= N_rows) return;

    extern __shared__ float smean[];
    const int tid   = threadIdx.x;
    const int vec_D = D >> 3;

    uint4*       x_row_v8   = reinterpret_cast<uint4*>(x_inout + (size_t)row * D);
    const uint4* add_row_v8 = reinterpret_cast<const uint4*>(residual_add + (size_t)row * D);
    const uint4* g_v8       = reinterpret_cast<const uint4*>(gamma);
    uint4*       y_row_v8   = reinterpret_cast<uint4*>(y + (size_t)row * D);
    uint4*       n_row_v8   = reinterpret_cast<uint4*>(saved_normed + (size_t)row * D);

    float x_reg[MAX_VEC][8];
    float sum_sq = 0.0f;

    #pragma unroll
    for (int m = 0; m < MAX_VEC; m++) {
        int vid = tid + m * 256;
        if (vid < vec_D) {
            uint4 x_pack = x_row_v8[vid];
            uint4 a_pack = __ldg(&add_row_v8[vid]);
            act_t*       xh = reinterpret_cast<act_t*>(&x_pack);
            const act_t* ah = reinterpret_cast<const act_t*>(&a_pack);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                act_t hsum = act_add(xh[k], ah[k]);
                xh[k] = hsum;
                float v = act2float(hsum);
                x_reg[m][k] = v;
                sum_sq += v * v;
            }
            x_row_v8[vid] = x_pack;
        }
    }

    float total_sq = block_reduce_sum(sum_sq, smean, tid);
    float rsqrt    = rsqrtf(total_sq / (float)D + eps);
    if (tid == 0) saved_rsqrt[row] = rsqrt;

    #pragma unroll
    for (int m = 0; m < MAX_VEC; m++) {
        int vid = tid + m * 256;
        if (vid < vec_D) {
            uint4 g_pack = __ldg(&g_v8[vid]);
            const act_t* gh = reinterpret_cast<const act_t*>(&g_pack);
            uint4 y_pack, n_pack;
            act_t* yh = reinterpret_cast<act_t*>(&y_pack);
            act_t* nh = reinterpret_cast<act_t*>(&n_pack);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float normed = x_reg[m][k] * rsqrt;
                yh[k] = float2act(normed * act2float(gh[k]));
                nh[k] = float2act(normed);
            }
            y_row_v8[vid] = y_pack;
            n_row_v8[vid] = n_pack;
        }
    }
}

__global__ void fused_add_rms_norm_forward_scalar_kernel(
    act_t* __restrict__ x_inout,
    const act_t* __restrict__ residual_add,
    const act_t* __restrict__ gamma,
    act_t* __restrict__ y,
    float* __restrict__ saved_rsqrt,
    act_t* __restrict__ saved_normed,
    int N_rows, int D, float eps)
{
    int row = blockIdx.x;
    if (row >= N_rows) return;

    extern __shared__ float smean[];
    int tid = threadIdx.x;

    act_t*       x_row   = x_inout + (size_t)row * D;
    const act_t* add_row = residual_add + (size_t)row * D;
    act_t*       y_row   = y + (size_t)row * D;
    act_t*       n_row   = saved_normed + (size_t)row * D;

    float sum_sq = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        act_t hsum = act_add(x_row[i], add_row[i]);
        x_row[i] = hsum;
        float v = act2float(hsum);
        sum_sq += v * v;
    }
    float total_sq = block_reduce_sum(sum_sq, smean, tid);
    float rsqrt    = rsqrtf(total_sq / (float)D + eps);

    if (tid == 0) saved_rsqrt[row] = rsqrt;

    for (int i = tid; i < D; i += blockDim.x) {
        float v = act2float(x_row[i]);
        float g = act2float(__ldg(&gamma[i]));
        float normed = v * rsqrt;
        y_row[i] = float2act(normed * g);
        n_row[i] = float2act(normed);
    }
}

void fused_add_rms_norm_kernel_forward(
    act_t* x_inout, const act_t* residual_add, const act_t* gamma,
    act_t* y, float* saved_rsqrt, act_t* saved_normed,
    int B, int S, int D, float eps,
    cudaStream_t stream)
{
    const int N_rows = B * S;
    if (N_rows <= 0 || D <= 0) return;
    const size_t shared_bytes = 256 * sizeof(float);
    const bool aligned16 = ((D % 8) == 0) &&
        ((((uintptr_t)x_inout | (uintptr_t)residual_add | (uintptr_t)gamma |
           (uintptr_t)y | (uintptr_t)saved_normed) & 15) == 0);

    if (aligned16 && D <= 2048) {
        fused_add_rms_norm_forward_vec8_kernel<1><<<N_rows, 256, shared_bytes, stream>>>(
            x_inout, residual_add, gamma, y, saved_rsqrt, saved_normed, N_rows, D, eps);
    } else if (aligned16 && D <= 4096) {
        fused_add_rms_norm_forward_vec8_kernel<2><<<N_rows, 256, shared_bytes, stream>>>(
            x_inout, residual_add, gamma, y, saved_rsqrt, saved_normed, N_rows, D, eps);
    } else {
        fused_add_rms_norm_forward_scalar_kernel<<<N_rows, 256, shared_bytes, stream>>>(
            x_inout, residual_add, gamma, y, saved_rsqrt, saved_normed, N_rows, D, eps);
    }
}

// =============================================================================
// RMSNorm Fused — Backward (Zero-Allocation Deterministic 2-Stage Reduction,
//                           with Warp-Packed D=64 Fast Path & Fused Residual Add)
// =============================================================================
template<bool ADD_RESIDUAL, bool ACCUM_DGAMMA>
__global__ void rms_norm_backward_single_row_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gamma,
    const float* __restrict__ saved_rsqrt,
    const act_t* __restrict__ saved_normed,
    act_t* __restrict__ dx,
    act_t* __restrict__ dgamma,
    int D)
{
    extern __shared__ float shared[];
    const int tid = threadIdx.x;

    float sum_dyn = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        sum_dyn += act2float(dy[i]) * act2float(gamma[i])
                 * act2float(saved_normed[i]);
    }
    float mean_dyn = block_reduce_sum(sum_dyn, shared, tid) / (float)D;
    float rsqrt    = saved_rsqrt[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float dy_v = act2float(dy[i]);
        float g_v  = act2float(gamma[i]);
        float n_v  = act2float(saved_normed[i]);
        act_t dxh = float2act((dy_v * g_v - n_v * mean_dyn) * rsqrt);
        dx[i]      = ADD_RESIDUAL ? act_add(dx[i], dxh) : dxh;
        float dg_v = dy_v * n_v;
        dgamma[i]  = ACCUM_DGAMMA ? float2act(act2float(dgamma[i]) + dg_v)
                                  : float2act(dg_v);
    }
}

// Warp-packed 128-bit uint4 Stage 1 for QK-Norm (D == 64): 8 threads/row = 32 rows/block.
// Zero __syncthreads() in row loop; 1 deterministic shared-memory fold for partial_dgamma.
template<bool ADD_RESIDUAL>
__global__ void rms_norm_backward_stage1_d64_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gamma,
    const float* __restrict__ saved_rsqrt,
    const act_t* __restrict__ saved_normed,
    act_t* __restrict__ dx,
    float* __restrict__ partial_dgamma,
    int N_rows)
{
    const int tid   = threadIdx.x;
    const int bid   = blockIdx.x;
    const int lane8 = tid & 7;
    const int grp   = tid >> 3; // 0..31 row-groups per 256-thread block

    float g_reg[8];
    float dg_acc[8];
    {
        uint4 gp = __ldg(&reinterpret_cast<const uint4*>(gamma)[lane8]);
        const act_t* gh = reinterpret_cast<const act_t*>(&gp);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            g_reg[k]  = act2float(gh[k]);
            dg_acc[k] = 0.0f;
        }
    }

    const int stride = gridDim.x * 32;
    for (int base_row = bid * 32; base_row < N_rows; base_row += stride) {
        const int row = base_row + grp;
        float dy_reg[8];
        float n_reg[8];
        float sum_dyn = 0.0f;

        if (row < N_rows) {
            const uint4* dy_v8 = reinterpret_cast<const uint4*>(dy + (size_t)row * 64);
            const uint4* n_v8  = reinterpret_cast<const uint4*>(saved_normed + (size_t)row * 64);
            uint4 dyp = __ldg(&dy_v8[lane8]);
            uint4 np  = __ldg(&n_v8[lane8]);
            const act_t* dyh = reinterpret_cast<const act_t*>(&dyp);
            const act_t* nh  = reinterpret_cast<const act_t*>(&np);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float dy_v = act2float(dyh[k]);
                float n_v  = act2float(nh[k]);
                dy_reg[k]  = dy_v;
                n_reg[k]   = n_v;
                sum_dyn   += dy_v * g_reg[k] * n_v;
                dg_acc[k] += dy_v * n_v;
            }
        }

        // All 32 lanes in each warp participate unconditionally
        sum_dyn += __shfl_xor_sync(0xffffffffu, sum_dyn, 4);
        sum_dyn += __shfl_xor_sync(0xffffffffu, sum_dyn, 2);
        sum_dyn += __shfl_xor_sync(0xffffffffu, sum_dyn, 1);

        if (row < N_rows) {
            float mean_dyn = sum_dyn * (1.0f / 64.0f);
            float rsqrt    = saved_rsqrt[row];
            uint4* dx_v8   = reinterpret_cast<uint4*>(dx + (size_t)row * 64);
            uint4 out_p;
            if (ADD_RESIDUAL) out_p = dx_v8[lane8];
            act_t* out_h = reinterpret_cast<act_t*>(&out_p);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                act_t dxh = float2act((dy_reg[k] * g_reg[k] - n_reg[k] * mean_dyn) * rsqrt);
                out_h[k] = ADD_RESIDUAL ? act_add(out_h[k], dxh) : dxh;
            }
            dx_v8[lane8] = out_p;
        }
    }

    // Deterministic fold of 32 row-groups' dg_acc into partial_dgamma[bid, 0..63]
    __shared__ float sm_dg[32][65];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        sm_dg[grp][(lane8 << 3) + k] = dg_acc[k];
    }
    __syncthreads();

    if (tid < 64) {
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 32; r++) acc += sm_dg[r][tid];
        partial_dgamma[(size_t)bid * 64 + tid] = acc;
    }
}

// Vectorized 128-bit uint4 Stage 1 for D <= 2048 & D % 8 == 0 (covers D=2048 with 1 uint4/thread!)
template<bool ADD_RESIDUAL>
__global__ void rms_norm_backward_stage1_vec8_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gamma,
    const float* __restrict__ saved_rsqrt,
    const act_t* __restrict__ saved_normed,
    act_t* __restrict__ dx,
    float* __restrict__ partial_dgamma,
    int N_rows, int D)
{
    extern __shared__ float shared[];
    const int tid   = threadIdx.x;
    const int bid   = blockIdx.x;
    const int vec_D = D >> 3; // <= 256 when D <= 2048

    float g_reg[8];
    float dg_acc[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) { g_reg[k] = 0.0f; dg_acc[k] = 0.0f; }

    if (tid < vec_D) {
        uint4 gp = __ldg(&reinterpret_cast<const uint4*>(gamma)[tid]);
        const act_t* gh = reinterpret_cast<const act_t*>(&gp);
        #pragma unroll
        for (int k = 0; k < 8; k++) g_reg[k] = act2float(gh[k]);
    }

    for (int row = bid; row < N_rows; row += gridDim.x) {
        const uint4* dy_v8 = reinterpret_cast<const uint4*>(dy + (size_t)row * D);
        const uint4* n_v8  = reinterpret_cast<const uint4*>(saved_normed + (size_t)row * D);
        uint4*       dx_v8 = reinterpret_cast<uint4*>(dx + (size_t)row * D);

        float dy_reg[8];
        float n_reg[8];
        float sum_dyn = 0.0f;

        if (tid < vec_D) {
            uint4 dyp = __ldg(&dy_v8[tid]);
            uint4 np  = __ldg(&n_v8[tid]);
            const act_t* dyh = reinterpret_cast<const act_t*>(&dyp);
            const act_t* nh  = reinterpret_cast<const act_t*>(&np);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                float dy_v = act2float(dyh[k]);
                float n_v  = act2float(nh[k]);
                dy_reg[k]  = dy_v;
                n_reg[k]   = n_v;
                sum_dyn   += dy_v * g_reg[k] * n_v;
                dg_acc[k] += dy_v * n_v;
            }
        }

        float mean_dyn = block_reduce_sum(sum_dyn, shared, tid) / (float)D;
        float rsqrt    = saved_rsqrt[row];

        if (tid < vec_D) {
            uint4 out_p;
            if (ADD_RESIDUAL) out_p = dx_v8[tid];
            act_t* out_h = reinterpret_cast<act_t*>(&out_p);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                act_t dxh = float2act((dy_reg[k] * g_reg[k] - n_reg[k] * mean_dyn) * rsqrt);
                out_h[k] = ADD_RESIDUAL ? act_add(out_h[k], dxh) : dxh;
            }
            dx_v8[tid] = out_p;
        }
    }

    if (tid < vec_D) {
        float* out_row = partial_dgamma + (size_t)bid * D + (tid << 3);
        #pragma unroll
        for (int k = 0; k < 8; k++) out_row[k] = dg_acc[k];
    }
}

template<int MAX_COLS, bool ADD_RESIDUAL>
__global__ void rms_norm_backward_stage1_reg_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gamma,
    const float* __restrict__ saved_rsqrt,
    const act_t* __restrict__ saved_normed,
    act_t* __restrict__ dx,
    float* __restrict__ partial_dgamma,
    int N_rows, int D)
{
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;

    float g_reg[MAX_COLS];
    float dg_acc[MAX_COLS];
    #pragma unroll
    for (int k = 0; k < MAX_COLS; k++) {
        int col = tid + k * 256;
        g_reg[k]  = (col < D) ? act2float(gamma[col]) : 0.0f;
        dg_acc[k] = 0.0f;
    }

    for (int row = bid; row < N_rows; row += gridDim.x) {
        const act_t* dy_row = dy + (size_t)row * D;
        const act_t* n_row  = saved_normed + (size_t)row * D;
        act_t* dx_row       = dx + (size_t)row * D;

        float dy_reg[MAX_COLS];
        float n_reg[MAX_COLS];
        float sum_dyn = 0.0f;

        #pragma unroll
        for (int k = 0; k < MAX_COLS; k++) {
            int col = tid + k * 256;
            if (col < D) {
                float dy_v = act2float(dy_row[col]);
                float n_v  = act2float(n_row[col]);
                dy_reg[k]  = dy_v;
                n_reg[k]   = n_v;
                sum_dyn   += dy_v * g_reg[k] * n_v;
                dg_acc[k] += dy_v * n_v;
            }
        }

        float mean_dyn = block_reduce_sum(sum_dyn, shared, tid) / (float)D;
        float rsqrt    = saved_rsqrt[row];

        #pragma unroll
        for (int k = 0; k < MAX_COLS; k++) {
            int col = tid + k * 256;
            if (col < D) {
                act_t dxh = float2act((dy_reg[k] * g_reg[k] - n_reg[k] * mean_dyn) * rsqrt);
                dx_row[col] = ADD_RESIDUAL ? act_add(dx_row[col], dxh) : dxh;
            }
        }
    }

    float* out_row = partial_dgamma + (size_t)bid * D;
    #pragma unroll
    for (int k = 0; k < MAX_COLS; k++) {
        int col = tid + k * 256;
        if (col < D) {
            out_row[col] = dg_acc[k];
        }
    }
}

template<bool ADD_RESIDUAL>
__global__ void rms_norm_backward_stage1_large_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gamma,
    const float* __restrict__ saved_rsqrt,
    const act_t* __restrict__ saved_normed,
    act_t* __restrict__ dx,
    float* __restrict__ partial_dgamma,
    int N_rows, int D)
{
    extern __shared__ float shared[];
    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    float* out_row = partial_dgamma + (size_t)bid * D;

    for (int col = tid; col < D; col += blockDim.x) {
        out_row[col] = 0.0f;
    }

    for (int row = bid; row < N_rows; row += gridDim.x) {
        const act_t* dy_row = dy + (size_t)row * D;
        const act_t* n_row  = saved_normed + (size_t)row * D;
        act_t* dx_row       = dx + (size_t)row * D;

        float sum_dyn = 0.0f;
        for (int col = tid; col < D; col += blockDim.x) {
            float dy_v = act2float(dy_row[col]);
            float g_v  = act2float(gamma[col]);
            float n_v  = act2float(n_row[col]);
            sum_dyn      += dy_v * g_v * n_v;
            out_row[col] += dy_v * n_v;
        }
        float mean_dyn = block_reduce_sum(sum_dyn, shared, tid) / (float)D;
        float rsqrt    = saved_rsqrt[row];

        for (int col = tid; col < D; col += blockDim.x) {
            float dyg  = act2float(dy_row[col]) * act2float(gamma[col]);
            act_t dxh = float2act((dyg - act2float(n_row[col]) * mean_dyn) * rsqrt);
            dx_row[col] = ADD_RESIDUAL ? act_add(dx_row[col], dxh) : dxh;
        }
    }
}

template<bool ACCUM_DGAMMA>
__global__ void rms_norm_backward_stage2_kernel(
    const float* __restrict__ partial_dgamma,
    act_t* __restrict__ dgamma,
    int num_row_blocks, int D)
{
    __shared__ float smem[8][33];
    const int tx  = threadIdx.x;
    const int ty  = threadIdx.y;
    const int col = blockIdx.x * 32 + tx;

    float acc = 0.0f;
    if (col < D) {
        for (int r = ty; r < num_row_blocks; r += 8) {
            acc += partial_dgamma[(size_t)r * D + col];
        }
    }
    smem[ty][tx] = acc;
    __syncthreads();

    if (ty == 0 && col < D) {
        float total = smem[0][tx] + smem[1][tx] + smem[2][tx] + smem[3][tx]
                    + smem[4][tx] + smem[5][tx] + smem[6][tx] + smem[7][tx];
        dgamma[col] = ACCUM_DGAMMA ? float2act(act2float(dgamma[col]) + total)
                                   : float2act(total);
    }
}

template<bool ADD_RESIDUAL>
static inline void launch_rms_norm_backward_impl(
    const act_t* dy, const act_t* gamma,
    const float* saved_rsqrt, const act_t* saved_normed,
    act_t* dx, act_t* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream,
    bool accum_dgamma)
{
    (void)eps;
    if (D <= 0) return;
    const int N_rows = B * S;
    if (N_rows <= 0) {
        if (!accum_dgamma)
            cudaMemsetAsync(dgamma, 0, (size_t)D * sizeof(act_t), stream);
        return;
    }

    const size_t shared_bytes = 256 * sizeof(float);
    if (N_rows == 1) {
        if (accum_dgamma) {
            rms_norm_backward_single_row_kernel<ADD_RESIDUAL, true><<<1, 256, shared_bytes, stream>>>(
                dy, gamma, saved_rsqrt, saved_normed, dx, dgamma, D);
        } else {
            rms_norm_backward_single_row_kernel<ADD_RESIDUAL, false><<<1, 256, shared_bytes, stream>>>(
                dy, gamma, saved_rsqrt, saved_normed, dx, dgamma, D);
        }
        return;
    }

    const bool aligned16 = ((D % 8) == 0) &&
        ((((uintptr_t)dy | (uintptr_t)gamma | (uintptr_t)saved_normed | (uintptr_t)dx) & 15) == 0);

    int sm = cuda::ctx.sm_count > 0 ? cuda::ctx.sm_count : 80;
    int target_blocks = sm * 2;
    if (target_blocks < 32)  target_blocks = 32;
    if (target_blocks > 256) target_blocks = 256;

    int num_row_blocks = 0;
    if (aligned16 && D == 64) {
        const int max_d64_blocks = (N_rows + 31) / 32;
        num_row_blocks = (max_d64_blocks < target_blocks) ? max_d64_blocks : target_blocks;
        if (num_row_blocks < 1) num_row_blocks = 1;
        float* partial_dgamma = cuda::ctx.get_rmsnorm_bwd_scratch(
            (size_t)num_row_blocks * (size_t)D);
        rms_norm_backward_stage1_d64_kernel<ADD_RESIDUAL><<<num_row_blocks, 256, 0, stream>>>(
            dy, gamma, saved_rsqrt, saved_normed, dx, partial_dgamma, N_rows);

        const int reduce_grid = (D + 31) / 32;
        const dim3 reduce_block(32, 8);
        if (accum_dgamma) {
            rms_norm_backward_stage2_kernel<true><<<reduce_grid, reduce_block, 0, stream>>>(
                partial_dgamma, dgamma, num_row_blocks, D);
        } else {
            rms_norm_backward_stage2_kernel<false><<<reduce_grid, reduce_block, 0, stream>>>(
                partial_dgamma, dgamma, num_row_blocks, D);
        }
        return;
    }

    num_row_blocks = (N_rows < target_blocks) ? N_rows : target_blocks;
    float* partial_dgamma = cuda::ctx.get_rmsnorm_bwd_scratch(
        (size_t)num_row_blocks * (size_t)D);

    if (aligned16 && D <= 2048) {
        rms_norm_backward_stage1_vec8_kernel<ADD_RESIDUAL><<<num_row_blocks, 256, shared_bytes, stream>>>(
            dy, gamma, saved_rsqrt, saved_normed, dx, partial_dgamma, N_rows, D);
    } else if (D <= 2048) {
        rms_norm_backward_stage1_reg_kernel<8, ADD_RESIDUAL><<<num_row_blocks, 256, shared_bytes, stream>>>(
            dy, gamma, saved_rsqrt, saved_normed, dx, partial_dgamma, N_rows, D);
    } else if (D <= 4096) {
        rms_norm_backward_stage1_reg_kernel<16, ADD_RESIDUAL><<<num_row_blocks, 256, shared_bytes, stream>>>(
            dy, gamma, saved_rsqrt, saved_normed, dx, partial_dgamma, N_rows, D);
    } else {
        rms_norm_backward_stage1_large_kernel<ADD_RESIDUAL><<<num_row_blocks, 256, shared_bytes, stream>>>(
            dy, gamma, saved_rsqrt, saved_normed, dx, partial_dgamma, N_rows, D);
    }

    const int reduce_grid = (D + 31) / 32;
    const dim3 reduce_block(32, 8);
    if (accum_dgamma) {
        rms_norm_backward_stage2_kernel<true><<<reduce_grid, reduce_block, 0, stream>>>(
            partial_dgamma, dgamma, num_row_blocks, D);
    } else {
        rms_norm_backward_stage2_kernel<false><<<reduce_grid, reduce_block, 0, stream>>>(
            partial_dgamma, dgamma, num_row_blocks, D);
    }
}

void rms_norm_fused_kernel_backward(
    const act_t* dy, const act_t* gamma,
    const float* saved_rsqrt, const act_t* saved_normed,
    act_t* dx, act_t* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream,
    bool accum_dgamma)
{
    launch_rms_norm_backward_impl<false>(
        dy, gamma, saved_rsqrt, saved_normed, dx, dgamma, B, S, D, eps, stream, accum_dgamma);
}

void rms_norm_fused_kernel_backward_add(
    const act_t* dy, const act_t* gamma,
    const float* saved_rsqrt, const act_t* saved_normed,
    act_t* dx_inout, act_t* dgamma,
    int B, int S, int D, float eps,
    cudaStream_t stream,
    bool accum_dgamma)
{
    launch_rms_norm_backward_impl<true>(
        dy, gamma, saved_rsqrt, saved_normed, dx_inout, dgamma, B, S, D, eps, stream, accum_dgamma);
}

// =============================================================================
// RoPE Fused — Forward & Backward (in-place, vectorized uint4 + float4 __ldg)
// 64-bit indexing prevents int32 overflow at 128K context; pos is clamped to
// [0, max_pos - 1] when max_pos > 0 (and always >= 0) to avoid OOB table reads.
// =============================================================================
template<bool BACKWARD>
__global__ void rope_vec8_kernel(
    act_t* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int*   __restrict__ pos_ids,
    size_t total_vec8, int S, int num_heads, int vec8_per_head,
    int half_dim, int offset, int max_pos)
{
    size_t vid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_vec8) return;

    // vid indexes 8-act (4-pair) chunks across [B, S, num_heads, vec8_per_head]
    int    pair4 = (int)(vid % (size_t)vec8_per_head);
    size_t tmp   = vid / (size_t)vec8_per_head;
    size_t bs    = tmp / (size_t)num_heads;
    int    s     = (int)(bs % (size_t)S);
    int    pos   = pos_ids ? __ldg(&pos_ids[bs]) : (s + offset);
    if (pos < 0) pos = 0;
    if (max_pos > 0 && pos >= max_pos) pos = max_pos - 1;

    const size_t table_idx4 = (((size_t)pos * (size_t)half_dim) >> 2) + (size_t)pair4;
    float4 c4 = __ldg(&reinterpret_cast<const float4*>(cos_table)[table_idx4]);
    float4 s4 = __ldg(&reinterpret_cast<const float4*>(sin_table)[table_idx4]);
    if (BACKWARD) {
        s4.x = -s4.x; s4.y = -s4.y; s4.z = -s4.z; s4.w = -s4.w;
    }

    uint4 pack = reinterpret_cast<const uint4*>(x)[vid];
    act_t* h  = reinterpret_cast<act_t*>(&pack);

    const float c_arr[4] = {c4.x, c4.y, c4.z, c4.w};
    const float s_arr[4] = {s4.x, s4.y, s4.z, s4.w};
    #pragma unroll
    for (int p = 0; p < 4; p++) {
        float x0 = act2float(h[p * 2]);
        float x1 = act2float(h[p * 2 + 1]);
        h[p * 2]     = float2act(x0 * c_arr[p] - x1 * s_arr[p]);
        h[p * 2 + 1] = float2act(x0 * s_arr[p] + x1 * c_arr[p]);
    }
    reinterpret_cast<uint4*>(x)[vid] = pack;
}

template<bool BACKWARD>
__global__ void rope_scalar_kernel(
    act_t* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int*   __restrict__ pos_ids,
    size_t total, int S, int num_heads, int d_head, int offset, int max_pos)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int    half_dim = d_head / 2;
    int    j        = (int)(idx % (size_t)half_dim);
    size_t tmp      = idx / (size_t)half_dim;
    int    h        = (int)(tmp % (size_t)num_heads);
    size_t bs       = tmp / (size_t)num_heads;
    int    s        = (int)(bs % (size_t)S);

    int pos = pos_ids ? __ldg(&pos_ids[bs]) : (s + offset);
    if (pos < 0) pos = 0;
    if (max_pos > 0 && pos >= max_pos) pos = max_pos - 1;

    const size_t table_idx = (size_t)pos * (size_t)half_dim + (size_t)j;
    float cos_val = __ldg(&cos_table[table_idx]);
    float sin_val = __ldg(&sin_table[table_idx]);
    if (BACKWARD) sin_val = -sin_val;

    size_t base = (bs * (size_t)num_heads + (size_t)h) * (size_t)d_head;
    float x0 = act2float(x[base + (size_t)j * 2]);
    float x1 = act2float(x[base + (size_t)j * 2 + 1]);

    x[base + (size_t)j * 2]     = float2act(x0 * cos_val - x1 * sin_val);
    x[base + (size_t)j * 2 + 1] = float2act(x0 * sin_val + x1 * cos_val);
}

void rope_fused_forward(
    act_t* x, const float* cos_table, const float* sin_table,
    int B, int S, int num_heads, int d_head, int offset,
    cudaStream_t stream,
    const int* pos_ids,
    int max_pos)
{
    if (B <= 0 || S <= 0 || num_heads <= 0 || d_head <= 0) return;
    int half_dim = d_head / 2;
    int block = 256;
    if ((d_head % 8 == 0) &&
        ((((uintptr_t)x | (uintptr_t)cos_table | (uintptr_t)sin_table) & 15) == 0)) {
        int    vec8_per_head = d_head >> 3;
        size_t total_vec8    = (size_t)B * (size_t)S * (size_t)num_heads * (size_t)vec8_per_head;
        int    grid          = (int)((total_vec8 + block - 1) / block);
        rope_vec8_kernel<false><<<grid, block, 0, stream>>>(
            x, cos_table, sin_table, pos_ids, total_vec8, S, num_heads,
            vec8_per_head, half_dim, offset, max_pos);
    } else {
        size_t total = (size_t)B * (size_t)S * (size_t)num_heads * (size_t)half_dim;
        int    grid  = (int)((total + block - 1) / block);
        rope_scalar_kernel<false><<<grid, block, 0, stream>>>(
            x, cos_table, sin_table, pos_ids, total, S, num_heads, d_head, offset, max_pos);
    }
}

void rope_fused_backward(
    act_t* dx, const float* cos_table, const float* sin_table,
    int B, int S, int num_heads, int d_head, int offset,
    cudaStream_t stream,
    const int* pos_ids,
    int max_pos)
{
    if (B <= 0 || S <= 0 || num_heads <= 0 || d_head <= 0) return;
    int half_dim = d_head / 2;
    int block = 256;
    if ((d_head % 8 == 0) &&
        ((((uintptr_t)dx | (uintptr_t)cos_table | (uintptr_t)sin_table) & 15) == 0)) {
        int    vec8_per_head = d_head >> 3;
        size_t total_vec8    = (size_t)B * (size_t)S * (size_t)num_heads * (size_t)vec8_per_head;
        int    grid          = (int)((total_vec8 + block - 1) / block);
        rope_vec8_kernel<true><<<grid, block, 0, stream>>>(
            dx, cos_table, sin_table, pos_ids, total_vec8, S, num_heads,
            vec8_per_head, half_dim, offset, max_pos);
    } else {
        size_t total = (size_t)B * (size_t)S * (size_t)num_heads * (size_t)half_dim;
        int    grid  = (int)((total + block - 1) / block);
        rope_scalar_kernel<true><<<grid, block, 0, stream>>>(
            dx, cos_table, sin_table, pos_ids, total, S, num_heads, d_head, offset, max_pos);
    }
}

// =============================================================================
// Vectorized Transpose 0213: [d0, d1, d2, d3] -> [d0, d2, d1, d3]
//   e.g. [B, S, H, DH] <-> [B, H, S, DH] (self-inverse permutation!)
// =============================================================================
__global__ void transpose_0213_vec8_kernel(
    const uint4* __restrict__ src_v8,
    uint4*       __restrict__ dst_v8,
    size_t total_v8, int d1, int d2, int v8_d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v8) return;

    int    c3  = (int)(idx % (size_t)v8_d3);
    size_t tmp = idx / (size_t)v8_d3;
    int    i2  = (int)(tmp % (size_t)d2);
    size_t t2  = tmp / (size_t)d2;
    int    i1  = (int)(t2 % (size_t)d1);
    int    i0  = (int)(t2 / (size_t)d1);

    size_t dst_idx = (((size_t)i0 * d2 + i2) * d1 + i1) * v8_d3 + c3;
    dst_v8[dst_idx] = __ldg(&src_v8[idx]);
}

__global__ void transpose_0213_scalar_kernel(
    const act_t* __restrict__ src,
    act_t*       __restrict__ dst,
    size_t total, int d1, int d2, int d3)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int i3     = (int)(idx % (size_t)d3);
    size_t tmp = idx / (size_t)d3;
    int i2     = (int)(tmp % (size_t)d2);
    size_t t2  = tmp / (size_t)d2;
    int i1     = (int)(t2 % (size_t)d1);
    int i0     = (int)(t2 / (size_t)d1);

    size_t dst_idx = (((size_t)i0 * d2 + i2) * d1 + i1) * d3 + i3;
    dst[dst_idx] = __ldg(&src[idx]);
}

void transpose_0213_fp16(
    const act_t* src, act_t* dst,
    int d0, int d1, int d2, int d3,
    cudaStream_t stream)
{
    size_t total = (size_t)d0 * d1 * d2 * d3;
    if (total == 0) return;
    int block = 256;
    if ((d3 % 8 == 0) && ((((uintptr_t)src | (uintptr_t)dst) & 15) == 0)) {
        int    v8_d3    = d3 >> 3;
        size_t total_v8 = (size_t)d0 * (size_t)d1 * (size_t)d2 * (size_t)v8_d3;
        int    grid     = (int)((total_v8 + block - 1) / block);
        transpose_0213_vec8_kernel<<<grid, block, 0, stream>>>(
            reinterpret_cast<const uint4*>(src),
            reinterpret_cast<uint4*>(dst),
            total_v8, d1, d2, v8_d3);
    } else {
        int grid = (int)((total + block - 1) / block);
        transpose_0213_scalar_kernel<<<grid, block, 0, stream>>>(
            src, dst, total, d1, d2, d3);
    }
}

// =============================================================================
// SwiGLU Fused — Forward & Backward (Vectorized uint4 + tail)
// =============================================================================
__device__ inline float silu(float x) {
    return x / (1.0f + expf(-x));
}

__global__ void swiglu_forward_vec8_kernel(
    const act_t* __restrict__ gate,
    const act_t* __restrict__ up,
    act_t* __restrict__ y,
    act_t* __restrict__ saved_silu,
    size_t N)
{
    size_t vec_N = N >> 3;
    size_t vid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid < vec_N) {
        uint4 gp = __ldg(&reinterpret_cast<const uint4*>(gate)[vid]);
        uint4 up_p = __ldg(&reinterpret_cast<const uint4*>(up)[vid]);
        const act_t* gh = reinterpret_cast<const act_t*>(&gp);
        const act_t* uh = reinterpret_cast<const act_t*>(&up_p);

        uint4 yp, sp;
        act_t* yh = reinterpret_cast<act_t*>(&yp);
        act_t* sh = reinterpret_cast<act_t*>(&sp);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float gv = act2float(gh[k]);
            float uv = act2float(uh[k]);
            float su = silu(uv);
            yh[k] = float2act(gv * su);
            sh[k] = float2act(su);
        }
        reinterpret_cast<uint4*>(y)[vid]          = yp;
        reinterpret_cast<uint4*>(saved_silu)[vid] = sp;
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        size_t tail = (vec_N << 3) + threadIdx.x;
        if (tail < N) {
            float gv = act2float(gate[tail]);
            float uv = act2float(up[tail]);
            float su = silu(uv);
            y[tail]          = float2act(gv * su);
            saved_silu[tail] = float2act(su);
        }
    }
}

__global__ void swiglu_forward_kernel(
    const act_t* __restrict__ gate,
    const act_t* __restrict__ up,
    act_t* __restrict__ y,
    act_t* __restrict__ saved_silu,
    size_t N)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float gv = act2float(gate[idx]);
    float uv = act2float(up[idx]);
    float su = silu(uv);

    y[idx] = float2act(gv * su);
    saved_silu[idx] = float2act(su);
}

void swiglu_fused_forward(
    const act_t* gate, const act_t* up,
    act_t* y, act_t* saved_silu,
    int B, int S, int FD,
    cudaStream_t stream)
{
    size_t N = (size_t)B * S * FD;
    if (N == 0) return;
    int block = 256;
    if (((((uintptr_t)gate | (uintptr_t)up | (uintptr_t)y | (uintptr_t)saved_silu) & 15) == 0) && N >= 8) {
        size_t vec_N = N >> 3;
        int grid = (int)((vec_N + block - 1) / block);
        if (grid < 1) grid = 1;
        swiglu_forward_vec8_kernel<<<grid, block, 0, stream>>>(gate, up, y, saved_silu, N);
    } else {
        int grid = (int)((N + block - 1) / block);
        swiglu_forward_kernel<<<grid, block, 0, stream>>>(gate, up, y, saved_silu, N);
    }
}

__global__ void swiglu_backward_vec8_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gate,
    const act_t* __restrict__ up,
    const act_t* __restrict__ saved_silu,
    act_t* __restrict__ dgate,
    act_t* __restrict__ dup,
    size_t N)
{
    size_t vec_N = N >> 3;
    size_t vid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid < vec_N) {
        uint4 dyp = __ldg(&reinterpret_cast<const uint4*>(dy)[vid]);
        uint4 gp  = __ldg(&reinterpret_cast<const uint4*>(gate)[vid]);
        uint4 upp = __ldg(&reinterpret_cast<const uint4*>(up)[vid]);
        uint4 sp  = __ldg(&reinterpret_cast<const uint4*>(saved_silu)[vid]);

        const act_t* dyh = reinterpret_cast<const act_t*>(&dyp);
        const act_t* gh  = reinterpret_cast<const act_t*>(&gp);
        const act_t* uh  = reinterpret_cast<const act_t*>(&upp);
        const act_t* sh  = reinterpret_cast<const act_t*>(&sp);

        uint4 dgp, dup_p;
        act_t* dgh  = reinterpret_cast<act_t*>(&dgp);
        act_t* duph = reinterpret_cast<act_t*>(&dup_p);
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            float dy_v = act2float(dyh[k]);
            float gv   = act2float(gh[k]);
            float uv   = act2float(uh[k]);
            float su   = act2float(sh[k]);

            dgh[k] = float2act(dy_v * su);
            float sig    = 1.0f / (1.0f + expf(-uv));
            float d_silu = su + sig * (1.0f - su);
            duph[k] = float2act(dy_v * gv * d_silu);
        }
        reinterpret_cast<uint4*>(dgate)[vid] = dgp;
        reinterpret_cast<uint4*>(dup)[vid]   = dup_p;
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        size_t tail = (vec_N << 3) + threadIdx.x;
        if (tail < N) {
            float dy_v   = act2float(dy[tail]);
            float gv     = act2float(gate[tail]);
            float uv     = act2float(up[tail]);
            float su     = act2float(saved_silu[tail]);
            dgate[tail]  = float2act(dy_v * su);
            float sig    = 1.0f / (1.0f + expf(-uv));
            float d_silu = su + sig * (1.0f - su);
            dup[tail]    = float2act(dy_v * gv * d_silu);
        }
    }
}

__global__ void swiglu_backward_kernel(
    const act_t* __restrict__ dy,
    const act_t* __restrict__ gate,
    const act_t* __restrict__ up,
    const act_t* __restrict__ saved_silu,
    act_t* __restrict__ dgate,
    act_t* __restrict__ dup,
    size_t N)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    float dy_v = act2float(dy[idx]);
    float gv = act2float(gate[idx]);
    float uv = act2float(up[idx]);
    float su = act2float(saved_silu[idx]);

    dgate[idx] = float2act(dy_v * su);
    float sig = 1.0f / (1.0f + expf(-uv));
    float d_silu = su + sig * (1.0f - su);
    dup[idx] = float2act(dy_v * gv * d_silu);
}

void swiglu_fused_backward(
    const act_t* dy, const act_t* gate, const act_t* up,
    const act_t* saved_silu,
    act_t* dgate, act_t* dup,
    int B, int S, int FD,
    cudaStream_t stream)
{
    size_t N = (size_t)B * S * FD;
    if (N == 0) return;
    int block = 256;
    if (((((uintptr_t)dy | (uintptr_t)gate | (uintptr_t)up |
           (uintptr_t)saved_silu | (uintptr_t)dgate | (uintptr_t)dup) & 15) == 0) && N >= 8) {
        size_t vec_N = N >> 3;
        int grid = (int)((vec_N + block - 1) / block);
        if (grid < 1) grid = 1;
        swiglu_backward_vec8_kernel<<<grid, block, 0, stream>>>(
            dy, gate, up, saved_silu, dgate, dup, N);
    } else {
        int grid = (int)((N + block - 1) / block);
        swiglu_backward_kernel<<<grid, block, 0, stream>>>(
            dy, gate, up, saved_silu, dgate, dup, N);
    }
}

// =============================================================================
// AdamW Fused Update (Host-precomputed FP64 bias correction -> 0 GPU powf calls,
//                     Vectorized float4 + uint2)
// Note: Production training uses multi_tensor_adamw_launch which performs an
// atomic all-tensor GPU skip on any NaN/Inf. Standalone adamw_fused_update
// skips non-finite elements individually as a defensive guard.
// =============================================================================
static inline float compute_inv_bias_corr(float beta, int eff_step) {
    double b = (double)beta;
    if (b <= 0.0 || b >= 1.0) return 1.0f;
    double denom = 1.0 - std::pow(b, (double)eff_step);
    return (denom > 1e-12) ? (float)(1.0 / denom) : 1.0f;
}
__global__ void adamw_fused_vec4_kernel(
    act_t* __restrict__ param,
    float*  __restrict__ master_param,
    float*  __restrict__ m,
    float*  __restrict__ v,
    const act_t* __restrict__ grad,
    size_t n, float lr, float beta1, float beta2,
    float inv_bc1, float inv_bc2, float eps, float wd_decay)
{
    size_t vec_n = n >> 2;
    size_t vid   = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    if (vid < vec_n) {
        uint2  g_pack  = __ldg(&reinterpret_cast<const uint2*>(grad)[vid]);
        uint2  p_pack  = reinterpret_cast<const uint2*>(param)[vid];
        float4 mp_pack = reinterpret_cast<const float4*>(master_param)[vid];
        float4 m_pack  = reinterpret_cast<const float4*>(m)[vid];
        float4 v_pack  = reinterpret_cast<const float4*>(v)[vid];

        const act_t* gh = reinterpret_cast<const act_t*>(&g_pack);
        act_t*       ph = reinterpret_cast<act_t*>(&p_pack);
        float* mp_a = reinterpret_cast<float*>(&mp_pack);
        float* m_a  = reinterpret_cast<float*>(&m_pack);
        float* v_a  = reinterpret_cast<float*>(&v_pack);

        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float g = act2float(gh[k]);
            if (isfinite(g)) {
                float mv = m_a[k] * beta1 + g * one_minus_b1;
                float vv = v_a[k] * beta2 + g * g * one_minus_b2;
                m_a[k] = mv;
                v_a[k] = vv;
                float m_hat = mv * inv_bc1;
                float v_hat = vv * inv_bc2;
                float mp    = mp_a[k];
                mp = mp - lr * m_hat / (sqrtf(v_hat) + eps) - wd_decay * mp;
                mp_a[k] = mp;
                ph[k]   = float2act(mp);
            }
        }
        reinterpret_cast<float4*>(m)[vid]            = m_pack;
        reinterpret_cast<float4*>(v)[vid]            = v_pack;
        reinterpret_cast<float4*>(master_param)[vid] = mp_pack;
        reinterpret_cast<uint2*>(param)[vid]         = p_pack;
    }

    if (blockIdx.x == 0 && threadIdx.x < 4) {
        size_t tail = (vec_n << 2) + threadIdx.x;
        if (tail < n) {
            float g = act2float(grad[tail]);
            if (isfinite(g)) {
                float mv = m[tail] * beta1 + g * one_minus_b1;
                float vv = v[tail] * beta2 + g * g * one_minus_b2;
                m[tail] = mv;
                v[tail] = vv;
                float m_hat = mv * inv_bc1;
                float v_hat = vv * inv_bc2;
                float mp    = master_param[tail];
                mp = mp - lr * m_hat / (sqrtf(v_hat) + eps) - wd_decay * mp;
                master_param[tail] = mp;
                param[tail]        = float2act(mp);
            }
        }
    }
}

__global__ void adamw_fused_scalar_kernel(
    act_t* __restrict__ param,
    float* __restrict__ master_param,
    float* __restrict__ m,
    float* __restrict__ v,
    const act_t* __restrict__ grad,
    size_t n, float lr, float beta1, float beta2,
    float inv_bc1, float inv_bc2, float eps, float wd_decay)
{
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;

    float g = act2float(grad[idx]);
    if (!isfinite(g)) return;
    float m_val = m[idx] * beta1 + g * (1.0f - beta1);
    float v_val = v[idx] * beta2 + g * g * (1.0f - beta2);

    m[idx] = m_val;
    v[idx] = v_val;

    float m_hat = m_val * inv_bc1;
    float v_hat = v_val * inv_bc2;

    float mp = master_param[idx];
    mp = mp - lr * m_hat / (sqrtf(v_hat) + eps) - wd_decay * mp;

    master_param[idx] = mp;
    param[idx] = float2act(mp);
}

void adamw_fused_update(
    act_t* param, float* master_param,
    float* m, float* v,
    const act_t* grad,
    size_t numel, float lr, float beta1, float beta2,
    float eps, float wd, int step,
    cudaStream_t stream)
{
    if (numel == 0) return;
    int eff_step  = step > 0 ? step : 1;
    float inv_bc1 = compute_inv_bias_corr(beta1, eff_step);
    float inv_bc2 = compute_inv_bias_corr(beta2, eff_step);
    float wd_decay = lr * wd;

    int block = 256;
    const bool aligned = ((((uintptr_t)master_param | (uintptr_t)m | (uintptr_t)v) & 15) == 0) &&
                         ((((uintptr_t)param | (uintptr_t)grad) & 7) == 0);
    if (aligned && numel >= 4) {
        size_t vec_n = numel >> 2;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        adamw_fused_vec4_kernel<<<grid, block, 0, stream>>>(
            param, master_param, m, v, grad,
            numel, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd_decay);
    } else {
        int grid = (int)((numel + block - 1) / block);
        adamw_fused_scalar_kernel<<<grid, block, 0, stream>>>(
            param, master_param, m, v, grad,
            numel, lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd_decay);
    }
}

// =============================================================================
// Multi-Tensor Fused GradNorm + Inf/NaN Check + Unscale + Clip + AdamW
// Collapses ~1,090 per-step kernel launches across 218 tensors into 2 launches!
// =============================================================================
__global__ void multi_tensor_grad_norm_nan_kernel(
    const MultiTensorParamMeta* __restrict__ metas,
    const MultiTensorChunk*     __restrict__ chunks,
    int                         num_chunks,
    float                       inv_loss_scale,
    float*                      __restrict__ d_norm_sq,
    unsigned int*               __restrict__ d_nan_inf)
{
    extern __shared__ float sh_f32[];
    unsigned int* sh_u32 = reinterpret_cast<unsigned int*>(sh_f32);
    const int tid = threadIdx.x;

    float        local_sq  = 0.0f;
    unsigned int local_nan = 0u;
    unsigned int local_inf = 0u;

    for (int cid = blockIdx.x; cid < num_chunks; cid += gridDim.x) {
        MultiTensorChunk ch = chunks[cid];
        const act_t* g_base = metas[ch.tensor_idx].grad + ch.elem_offset;
        const uint32_t count = ch.elem_count;

        if ((((uintptr_t)g_base & 15) == 0) && count >= 8) {
            const uint32_t vec_cnt = count >> 3;
            const uint4* g_v8 = reinterpret_cast<const uint4*>(g_base);
            for (uint32_t i = tid; i < vec_cnt; i += blockDim.x) {
                uint4 pack = __ldg(&g_v8[i]);
                const act_t* h = reinterpret_cast<const act_t*>(&pack);
                #pragma unroll
                for (int k = 0; k < 8; k++) {
                    float v = act2float(h[k]);
                    if (isnan(v))      local_nan++;
                    else if (isinf(v)) local_inf++;
                    else {
                        float gs = v * inv_loss_scale;
                        local_sq += gs * gs;
                    }
                }
            }
            uint32_t tail = (vec_cnt << 3) + tid;
            if (tail < count) {
                float v = act2float(g_base[tail]);
                if (isnan(v))      local_nan++;
                else if (isinf(v)) local_inf++;
                else {
                    float gs = v * inv_loss_scale;
                    local_sq += gs * gs;
                }
            }
        } else {
            for (uint32_t i = tid; i < count; i += blockDim.x) {
                float v = act2float(g_base[i]);
                if (isnan(v))      local_nan++;
                else if (isinf(v)) local_inf++;
                else {
                    float gs = v * inv_loss_scale;
                    local_sq += gs * gs;
                }
            }
        }
    }

    float block_sq = block_reduce_sum(local_sq, sh_f32, tid);
    if (tid == 0 && block_sq > 0.0f) {
        atomicAdd(d_norm_sq, block_sq);
    }

    if (__syncthreads_or(local_nan != 0u)) {
        unsigned int b_nan = block_reduce_sum_u32(local_nan, sh_u32, tid);
        if (tid == 0 && b_nan > 0u) atomicAdd(&d_nan_inf[0], b_nan);
    }
    if (__syncthreads_or(local_inf != 0u)) {
        unsigned int b_inf = block_reduce_sum_u32(local_inf, sh_u32, tid);
        if (tid == 0 && b_inf > 0u) atomicAdd(&d_nan_inf[1], b_inf);
    }
}

void multi_tensor_grad_norm_nan_launch(
    const MultiTensorParamMeta* d_metas,
    const MultiTensorChunk*     d_chunks,
    int                         num_chunks,
    float                       inv_loss_scale,
    float*                      d_norm_sq,
    unsigned int*               d_nan_inf,
    cudaStream_t                stream)
{
    cudaMemsetAsync(d_norm_sq, 0, sizeof(float), stream);
    cudaMemsetAsync(d_nan_inf, 0, 2 * sizeof(unsigned int), stream);
    if (num_chunks <= 0) return;

    int sm = cuda::ctx.sm_count > 0 ? cuda::ctx.sm_count : 80;
    int max_grid = sm * 8;
    if (max_grid < 256)  max_grid = 256;
    if (max_grid > 1024) max_grid = 1024;
    int grid = (num_chunks < max_grid) ? num_chunks : max_grid;

    multi_tensor_grad_norm_nan_kernel<<<grid, 256, 256 * sizeof(float), stream>>>(
        d_metas, d_chunks, num_chunks, inv_loss_scale, d_norm_sq, d_nan_inf);
}

__global__ void multi_tensor_adamw_kernel(
    const MultiTensorParamMeta* __restrict__ metas,
    const MultiTensorChunk*     __restrict__ chunks,
    int                         num_chunks,
    float                       lr,
    float                       beta1,
    float                       beta2,
    float                       inv_bc1,
    float                       inv_bc2,
    float                       eps,
    float                       wd,
    float                       inv_loss_scale,
    float                       max_grad_norm,
    const float*                __restrict__ d_norm_sq,
    const unsigned int*         __restrict__ d_nan_inf)
{
    int cid = blockIdx.x;
    if (cid >= num_chunks) return;

    __shared__ int   s_skip;
    __shared__ float s_grad_scale;
    if (threadIdx.x == 0) {
        bool bad = false;
        if (d_nan_inf && (d_nan_inf[0] > 0u || d_nan_inf[1] > 0u)) bad = true;
        float norm_sq = d_norm_sq ? d_norm_sq[0] : 0.0f;
        if (!isfinite(norm_sq)) bad = true;
        if (bad) {
            s_skip       = 1;
            s_grad_scale = 0.0f;
        } else {
            s_skip = 0;
            float global_norm = sqrtf(norm_sq);
            float clip_coef = (max_grad_norm > 0.0f && global_norm > max_grad_norm)
                            ? (max_grad_norm / (global_norm + 1e-6f))
                            : 1.0f;
            s_grad_scale = inv_loss_scale * clip_coef;
        }
    }
    __syncthreads();
    if (s_skip) return;

    const float grad_scale   = s_grad_scale;
    const float one_minus_b1 = 1.0f - beta1;
    const float one_minus_b2 = 1.0f - beta2;

    MultiTensorChunk     ch   = chunks[cid];
    MultiTensorParamMeta meta = metas[ch.tensor_idx];
    const float wd_decay      = lr * wd * meta.wd_mult;

    act_t*       p_base  = meta.param        + ch.elem_offset;
    float*        mp_base = meta.master_param + ch.elem_offset;
    float*        m_base  = meta.m            + ch.elem_offset;
    float*        v_base  = meta.v            + ch.elem_offset;
    const act_t* g_base  = meta.grad         + ch.elem_offset;
    const uint32_t count  = ch.elem_count;

    const bool aligned =
        ((((uintptr_t)mp_base | (uintptr_t)m_base | (uintptr_t)v_base) & 15) == 0) &&
        ((((uintptr_t)p_base  | (uintptr_t)g_base) & 7) == 0);

    if (aligned && count >= 4) {
        const uint32_t vec_cnt = count >> 2;
        for (uint32_t i = threadIdx.x; i < vec_cnt; i += blockDim.x) {
            uint2  g_pack  = __ldg(&reinterpret_cast<const uint2*>(g_base)[i]);
            float4 mp_pack = reinterpret_cast<const float4*>(mp_base)[i];
            float4 m_pack  = reinterpret_cast<const float4*>(m_base)[i];
            float4 v_pack  = reinterpret_cast<const float4*>(v_base)[i];
            uint2  p_pack;

            const act_t* gh = reinterpret_cast<const act_t*>(&g_pack);
            act_t*       ph = reinterpret_cast<act_t*>(&p_pack);
            float* mp_a = reinterpret_cast<float*>(&mp_pack);
            float* m_a  = reinterpret_cast<float*>(&m_pack);
            float* v_a  = reinterpret_cast<float*>(&v_pack);

            #pragma unroll
            for (int k = 0; k < 4; k++) {
                float g = act2float(gh[k]) * grad_scale;
                float mv = m_a[k] * beta1 + g * one_minus_b1;
                float vv = v_a[k] * beta2 + (g * g) * one_minus_b2;
                m_a[k] = mv;
                v_a[k] = vv;
                float m_hat = mv * inv_bc1;
                float v_hat = vv * inv_bc2;
                float mp    = mp_a[k];
                mp = mp - lr * m_hat / (sqrtf(v_hat) + eps) - wd_decay * mp;
                mp_a[k] = mp;
                ph[k]   = float2act(mp);
            }
            reinterpret_cast<float4*>(m_base)[i]  = m_pack;
            reinterpret_cast<float4*>(v_base)[i]  = v_pack;
            reinterpret_cast<float4*>(mp_base)[i] = mp_pack;
            reinterpret_cast<uint2*>(p_base)[i]   = p_pack;
        }
        uint32_t tail = (vec_cnt << 2) + threadIdx.x;
        if (tail < count) {
            float g  = act2float(g_base[tail]) * grad_scale;
            float mv = m_base[tail] * beta1 + g * one_minus_b1;
            float vv = v_base[tail] * beta2 + (g * g) * one_minus_b2;
            m_base[tail] = mv;
            v_base[tail] = vv;
            float m_hat = mv * inv_bc1;
            float v_hat = vv * inv_bc2;
            float mp    = mp_base[tail];
            mp = mp - lr * m_hat / (sqrtf(v_hat) + eps) - wd_decay * mp;
            mp_base[tail] = mp;
            p_base[tail]  = float2act(mp);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < count; i += blockDim.x) {
            float g  = act2float(g_base[i]) * grad_scale;
            float mv = m_base[i] * beta1 + g * one_minus_b1;
            float vv = v_base[i] * beta2 + (g * g) * one_minus_b2;
            m_base[i] = mv;
            v_base[i] = vv;
            float m_hat = mv * inv_bc1;
            float v_hat = vv * inv_bc2;
            float mp    = mp_base[i];
            mp = mp - lr * m_hat / (sqrtf(v_hat) + eps) - wd_decay * mp;
            mp_base[i] = mp;
            p_base[i]  = float2act(mp);
        }
    }
}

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
    float                       max_grad_norm,
    const float*                d_norm_sq,
    const unsigned int*         d_nan_inf,
    cudaStream_t                stream)
{
    if (num_chunks <= 0) return;
    int eff_step  = step > 0 ? step : 1;
    float inv_bc1 = compute_inv_bias_corr(beta1, eff_step);
    float inv_bc2 = compute_inv_bias_corr(beta2, eff_step);

    multi_tensor_adamw_kernel<<<num_chunks, 256, 0, stream>>>(
        d_metas, d_chunks, num_chunks,
        lr, beta1, beta2, inv_bc1, inv_bc2, eps, wd,
        inv_loss_scale, max_grad_norm, d_norm_sq, d_nan_inf);
}

// =============================================================================
// Type Conversion Kernels (Vectorized uint2 <-> float4 + tail)
// =============================================================================
__global__ void fp16_to_fp32_vec4_kernel(const act_t* __restrict__ in, float* __restrict__ out, size_t n) {
    size_t vec_n = n >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint2 p = __ldg(&reinterpret_cast<const uint2*>(in)[idx]);
        const act_t* h = reinterpret_cast<const act_t*>(&p);
        float4 f = {act2float(h[0]), act2float(h[1]), act2float(h[2]), act2float(h[3])};
        reinterpret_cast<float4*>(out)[idx] = f;
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        size_t tail = (vec_n << 2) + threadIdx.x;
        if (tail < n) out[tail] = act2float(in[tail]);
    }
}

__global__ void fp16_to_fp32(const act_t* in, float* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = act2float(in[i]);
}

void fp16_to_fp32_kernel(const act_t* in, float* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if ((((uintptr_t)in & 7) == 0) && (((uintptr_t)out & 15) == 0) && n >= 4) {
        size_t vec_n = n >> 2;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        fp16_to_fp32_vec4_kernel<<<grid, block, 0, stream>>>(in, out, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        fp16_to_fp32<<<grid, block, 0, stream>>>(in, out, n);
    }
}

__global__ void fp32_to_fp16_vec4_kernel(const float* __restrict__ in, act_t* __restrict__ out, size_t n) {
    size_t vec_n = n >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        float4 f = __ldg(&reinterpret_cast<const float4*>(in)[idx]);
        uint2 p;
        act_t* h = reinterpret_cast<act_t*>(&p);
        h[0] = float2act(f.x);
        h[1] = float2act(f.y);
        h[2] = float2act(f.z);
        h[3] = float2act(f.w);
        reinterpret_cast<uint2*>(out)[idx] = p;
    }
    if (blockIdx.x == 0 && threadIdx.x < 4) {
        size_t tail = (vec_n << 2) + threadIdx.x;
        if (tail < n) out[tail] = float2act(in[tail]);
    }
}

__global__ void fp32_to_fp16(const float* in, act_t* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = float2act(in[i]);
}

void fp32_to_fp16_kernel(const float* in, act_t* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if ((((uintptr_t)in & 15) == 0) && (((uintptr_t)out & 7) == 0) && n >= 4) {
        size_t vec_n = n >> 2;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        fp32_to_fp16_vec4_kernel<<<grid, block, 0, stream>>>(in, out, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        fp32_to_fp16<<<grid, block, 0, stream>>>(in, out, n);
    }
}

// =============================================================================
// Element-wise kernels (Vectorized uint4 + tail)
// =============================================================================
__global__ void add_fp16_vec8_kernel(const act_t* __restrict__ a, const act_t* __restrict__ b,
                                     act_t* __restrict__ out, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint4 ap = __ldg(&reinterpret_cast<const uint4*>(a)[idx]);
        uint4 bp = __ldg(&reinterpret_cast<const uint4*>(b)[idx]);
        uint4 op;
        const act_t* ah = reinterpret_cast<const act_t*>(&ap);
        const act_t* bh = reinterpret_cast<const act_t*>(&bp);
        act_t*       oh = reinterpret_cast<act_t*>(&op);
        #pragma unroll
        for (int k = 0; k < 8; k++) oh[k] = act_add(ah[k], bh[k]);
        reinterpret_cast<uint4*>(out)[idx] = op;
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        size_t tail = (vec_n << 3) + threadIdx.x;
        if (tail < n) out[tail] = act_add(a[tail], b[tail]);
    }
}

__global__ void add_fp16(const act_t* a, const act_t* b, act_t* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = act_add(a[i], b[i]);
}

void elementwise_add_fp16(const act_t* a, const act_t* b, act_t* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if (((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15) == 0) && n >= 8) {
        size_t vec_n = n >> 3;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        add_fp16_vec8_kernel<<<grid, block, 0, stream>>>(a, b, out, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        add_fp16<<<grid, block, 0, stream>>>(a, b, out, n);
    }
}

__global__ void mul_fp16_vec8_kernel(const act_t* __restrict__ a, const act_t* __restrict__ b,
                                     act_t* __restrict__ out, size_t n) {
    size_t vec_n = n >> 3;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vec_n) {
        uint4 ap = __ldg(&reinterpret_cast<const uint4*>(a)[idx]);
        uint4 bp = __ldg(&reinterpret_cast<const uint4*>(b)[idx]);
        uint4 op;
        const act_t* ah = reinterpret_cast<const act_t*>(&ap);
        const act_t* bh = reinterpret_cast<const act_t*>(&bp);
        act_t*       oh = reinterpret_cast<act_t*>(&op);
        #pragma unroll
        for (int k = 0; k < 8; k++) oh[k] = act_mul(ah[k], bh[k]);
        reinterpret_cast<uint4*>(out)[idx] = op;
    }
    if (blockIdx.x == 0 && threadIdx.x < 8) {
        size_t tail = (vec_n << 3) + threadIdx.x;
        if (tail < n) out[tail] = act_mul(a[tail], b[tail]);
    }
}

__global__ void mul_fp16(const act_t* a, const act_t* b, act_t* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = act_mul(a[i], b[i]);
}

void elementwise_mul_fp16(const act_t* a, const act_t* b, act_t* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    if (((((uintptr_t)a | (uintptr_t)b | (uintptr_t)out) & 15) == 0) && n >= 8) {
        size_t vec_n = n >> 3;
        int grid = (int)((vec_n + block - 1) / block);
        if (grid < 1) grid = 1;
        mul_fp16_vec8_kernel<<<grid, block, 0, stream>>>(a, b, out, n);
    } else {
        int grid = (int)((n + block - 1) / block);
        mul_fp16<<<grid, block, 0, stream>>>(a, b, out, n);
    }
}

__global__ void sqrt_fp16(const act_t* in, act_t* out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = act_sqrt(in[i]);
}

void elementwise_sqrt_fp16(const act_t* in, act_t* out, size_t n, cudaStream_t stream) {
    if (n == 0) return;
    int block = 256;
    int grid = (int)((n + block - 1) / block);
    sqrt_fp16<<<grid, block, 0, stream>>>(in, out, n);
}

// =============================================================================
// Embedding gather (Warp-per-token vectorized uint4 coalesced loads/stores)
// Out-of-bounds token IDs (< 0 or >= V) zero-fill the output row (matching
// embed_scatter_add skipping OOB grads) and emit a one-time diagnostic warning.
// =============================================================================
static __device__ unsigned int g_embed_oob_warned = 0u;

__global__ void embedding_gather_vec8_kernel(
    const act_t* __restrict__ embed,
    const int*    __restrict__ ids,
    act_t*       __restrict__ out,
    int N, int D, int V)
{
    const int tok_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (tok_idx >= N) return;

    int token_id = __ldg(&ids[tok_idx]);
    uint4*    dst_v8 = reinterpret_cast<uint4*>(out + (size_t)tok_idx * D);
    const int vec_D  = D >> 3;

    if (token_id < 0 || token_id >= V) {
        if (lane == 0 && atomicCAS(&g_embed_oob_warned, 0u, 1u) == 0u) {
            printf("[WARN] embedding_gather OOB token_id=%d (vocab V=%d) — zero-filling row (logged once)\n",
                   token_id, V);
        }
        const uint4 z = make_uint4(0u, 0u, 0u, 0u);
        for (int v = lane; v < vec_D; v += 32) {
            dst_v8[v] = z;
        }
        return;
    }

    const uint4* src_v8 = reinterpret_cast<const uint4*>(embed + (size_t)token_id * D);
    for (int v = lane; v < vec_D; v += 32) {
        dst_v8[v] = __ldg(&src_v8[v]);
    }
}

__global__ void embedding_gather_warp_scalar_kernel(
    const act_t* __restrict__ embed,
    const int*    __restrict__ ids,
    act_t*       __restrict__ out,
    int N, int D, int V)
{
    const int tok_idx = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane    = threadIdx.x & 31;
    if (tok_idx >= N) return;

    int token_id = __ldg(&ids[tok_idx]);
    act_t* out_row = out + (size_t)tok_idx * D;

    if (token_id < 0 || token_id >= V) {
        if (lane == 0 && atomicCAS(&g_embed_oob_warned, 0u, 1u) == 0u) {
            printf("[WARN] embedding_gather OOB token_id=%d (vocab V=%d) — zero-filling row (logged once)\n",
                   token_id, V);
        }
        const act_t z = float2act(0.0f);
        for (int d = lane; d < D; d += 32) {
            out_row[d] = z;
        }
        return;
    }

    const act_t* row = embed + (size_t)token_id * D;
    for (int d = lane; d < D; d += 32) {
        out_row[d] = __ldg(&row[d]);
    }
}

void embedding_gather_forward(
    const act_t* embed, const int* token_ids,
    act_t* out, int B, int S, int D, int V,
    cudaStream_t stream)
{
    int N = B * S;
    if (N <= 0 || D <= 0) return;
    const int warps_per_block = 4;
    const int block = warps_per_block * 32; // 128 threads = 4 tokens/block
    const int grid  = (N + warps_per_block - 1) / warps_per_block;

    if ((D % 8 == 0) && ((((uintptr_t)embed | (uintptr_t)out) & 15) == 0)) {
        embedding_gather_vec8_kernel<<<grid, block, 0, stream>>>(embed, token_ids, out, N, D, V);
    } else {
        embedding_gather_warp_scalar_kernel<<<grid, block, 0, stream>>>(embed, token_ids, out, N, D, V);
    }
}
