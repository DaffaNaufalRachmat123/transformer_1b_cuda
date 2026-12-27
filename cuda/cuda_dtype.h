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

// ─── Portable Host IEEE-754 FP16 Helpers (bit-exact RNE + subnormal + qNaN) ─
namespace detail {
inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x03ffu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            int e = 0;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            mant &= 0x03ffu;
            u = sign | ((uint32_t)(127 - 14 + e) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        if (mant == 0) {
            u = sign | 0x7f800000u;
        } else {
            u = sign | 0x7fc00000u | (mant << 13);
        }
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline uint16_t f32_to_f16_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    uint32_t exp  = (u >> 23) & 0xffu;
    uint32_t mant = u & 0x007fffffu;
    if (exp == 255u) {
        if (mant == 0u) return (uint16_t)(sign | 0x7c00u);
        return (uint16_t)(sign | 0x7e00u | (uint16_t)(mant >> 13));
    }
    int new_exp = (int)exp - 127 + 15;
    if (new_exp >= 31) return (uint16_t)(sign | 0x7c00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return sign;
        uint32_t m = mant | 0x00800000u;
        int shift = 14 - new_exp;
        uint32_t half = 1u << (shift - 1);
        uint32_t rem  = m & ((1u << shift) - 1u);
        uint32_t q    = m >> shift;
        if (rem > half || (rem == half && (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    uint32_t round_bias = 0x00000fffu + ((mant >> 13) & 1u);
    uint32_t rounded = mant + round_bias;
    if (rounded & 0x00800000u) {
        rounded = 0u;
        ++new_exp;
        if (new_exp >= 31) return (uint16_t)(sign | 0x7c00u);
    }
    return (uint16_t)(sign | ((uint32_t)new_exp << 10) | (rounded >> 13));
}
} // namespace detail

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
#ifdef __CUDA_ARCH__
    return __half2float(v);
#else
    uint16_t raw = 0;
    std::memcpy(&raw, &v, sizeof(raw));
    return detail::f16_bits_to_f32(raw);
#endif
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
#ifdef __CUDA_ARCH__
    return __float2half(f);
#else
    uint16_t raw = detail::f32_to_f16_bits(f);
    act_t out;
    std::memcpy(&out, &raw, sizeof(out));
    return out;
#endif
#endif
}

// ─── Device Arithmetic Helpers (uniform FP32 accumulation across BF16/FP16) ─
__device__ __forceinline__ act_t act_add(act_t a, act_t b) {
    return float2act(act2float(a) + act2float(b));
}

__device__ __forceinline__ act_t act_mul(act_t a, act_t b) {
    return float2act(act2float(a) * act2float(b));
}

__device__ __forceinline__ act_t act_sqrt(act_t a) {
    return float2act(sqrtf(act2float(a)));
}
