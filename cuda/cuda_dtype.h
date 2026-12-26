#pragma once
// =============================================================================
// cuda_dtype.h — Compile-time activation/weight precision abstraction
//
//   - USE_BF16 defined (sm_80+ Ampere / Ada / Hopper / Blackwell):
//       act_t = __nv_bfloat16, cuBLAS CUDA_R_16BF, NCCL ncclBfloat16
//       Full FP32 exponent range -> no FP16 loss scaling required!
//   - USE_BF16 undefined (sm_75 Kaggle T4 / sm_70 V100 fallback):
//       act_t = __half, cuBLAS CUDA_R_16F, NCCL ncclFloat16
//
// Host conversions use portable bit-exact memcpy so host code compiles cleanly
// across all CUDA toolkits (11.8 / 12.x / 13.x) and host compilers.
// =============================================================================

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#ifdef USE_BF16
#include <cuda_bf16.h>
#endif
#include <cstdint>
#include <cstring>

#ifdef USE_BF16
using act_t = __nv_bfloat16;
#define ACT_CUBLAS_DTYPE CUDA_R_16BF
#define ACT_NCCL_DTYPE   ncclBfloat16
#define ACT_DTYPE_NAME   "BF16"
#define ACT_IS_BF16      1
#else
using act_t = __half;
#define ACT_CUBLAS_DTYPE CUDA_R_16F
#define ACT_NCCL_DTYPE   ncclFloat16
#define ACT_DTYPE_NAME   "FP16"
#define ACT_IS_BF16      0
#endif

static_assert(sizeof(act_t) == 2, "act_t must be 2 bytes for uint2/uint4 vectorized kernels");

// ─── Unified Host + Device Conversion Helpers ──────────────────────────────
__host__ __device__ __forceinline__ float act2float(act_t v) {
#ifdef USE_BF16
#ifdef __CUDA_ARCH__
    return __bfloat162float(v);
#else
    uint16_t raw = 0;
    std::memcpy(&raw, &v, sizeof(raw));
    uint32_t u = (uint32_t)raw << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
#endif
#else
    return __half2float(v);
#endif
}

__host__ __device__ __forceinline__ act_t float2act(float f) {
#ifdef USE_BF16
#ifdef __CUDA_ARCH__
    return __float2bfloat16(f);
#else
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint16_t raw = 0;
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        // Preserve NaN as quiet BF16 NaN (avoid rounding signaling NaN into Inf)
        raw = (uint16_t)((u >> 16) | 0x0040u);
    } else {
        // Round-to-nearest-even (matches hardware __float2bfloat16)
        uint32_t bias = 0x7fffu + ((u >> 16) & 1u);
        raw = (uint16_t)((u + bias) >> 16);
    }
    act_t out;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
#endif
#else
    return __float2half(f);
#endif
}

// ─── Device Arithmetic Helpers (compatible across sm_70..sm_120) ───────────
__device__ __forceinline__ act_t act_add(act_t a, act_t b) {
#ifdef USE_BF16
    return __float2bfloat16(__bfloat162float(a) + __bfloat162float(b));
#else
    return __hadd(a, b);
#endif
}

__device__ __forceinline__ act_t act_mul(act_t a, act_t b) {
#ifdef USE_BF16
    return __float2bfloat16(__bfloat162float(a) * __bfloat162float(b));
#else
    return __hmul(a, b);
#endif
}

__device__ __forceinline__ act_t act_sqrt(act_t a) {
#ifdef USE_BF16
    return __float2bfloat16(sqrtf(__bfloat162float(a)));
#else
    return hsqrt(a);
#endif
}
