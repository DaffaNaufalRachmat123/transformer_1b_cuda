// =============================================================================
// cuda_fp8.cu — FP8 Linear GEMM Acceleration via cuBLASLt (Ada sm_89 / Hopper sm_90+)
//
// Implements dynamic per-tensor absmax scaling with NVIDIA's recommended hybrid
// FP8 training format:
//   - E4M3 (max 448.0)   for activations & weights (forward + backward)
//   - E5M2 (max 57344.0) for backward gradients (dY)
//   - FP32 Tensor Core accumulation (CUBLAS_COMPUTE_32F), BF16/FP16/F32 output
//
// Strict cuBLASLt FP8 TN layout mapping from row-major C[m,n] = op(A) @ op(B) + beta*C:
//   - In col-major, D_cm[n,m] = (A_lt)^T @ B_lt + beta * C_cm[n,m]
//   - A_lt col-major [k,n] (ld=k) == row-major [n,k] == op(B)^T
//       * trans_b == false (B is [k,n]): fused quantize + transpose B -> [n,k]
//       * trans_b == true  (B is [n,k]): direct quantize B            -> [n,k]
//   - B_lt col-major [k,m] (ld=k) == row-major [m,k] == op(A)
//       * trans_a == false (A is [m,k]): direct quantize A            -> [m,k]
//       * trans_a == true  (A is [k,m]): fused quantize + transpose A -> [m,k]
//   - Notice backward dX (trans_a=false, trans_b=true) needs ZERO transposes!
//
// Transparently falls back to cuda::matmul_into() on builds without USE_FP8,
// pre-Ada GPUs (< sm_89), unaligned dimensions (not multiples of 16), or any
// unsupported cuBLASLt heuristic/status.
// =============================================================================

#include "cuda_ops.h"
#include "cuda_allocator.h"
#include <cstdio>
#include <cstdint>
#include <cmath>

#ifdef USE_FP8
#include <cuda_fp8.h>
#include <cublasLt.h>
#include <unordered_map>
#include <unordered_set>
#endif

namespace cuda {

#ifndef USE_FP8

void clear_fp8_algo_cache() {}

void matmul_fp8_into(CudaTensor& C, const CudaTensor& A, const CudaTensor& B,
                     bool trans_a, bool trans_b, float beta,
                     bool a_is_grad, bool b_is_grad, bool fast_accum) {
    (void)a_is_grad;
    (void)b_is_grad;
    (void)fast_accum;
    matmul_into(C, A, B, trans_a, trans_b, beta);
}

#else // USE_FP8

namespace {

struct __align__(16) Act8 {
    act_t v[8];
};

struct __align__(8) U8x8 {
    uint8_t v[8];
};

__device__ __forceinline__ float safe_abs_finite(act_t x) {
    float f = fabsf(act2float(x));
    unsigned int bits = __float_as_uint(f);
    // Guard against NaN/Inf via IEEE-754 exponent bits (immune to -use_fast_math)
    return ((bits & 0x7f800000u) != 0x7f800000u) ? f : 0.0f;
}

template <bool IS_E5M2>
__device__ __forceinline__ void compute_fp8_scales(
    float amax, float& dequant_scale, float& inv_scale)
{
    constexpr float kMaxFp8 = IS_E5M2 ? 57344.0f : 448.0f;
    unsigned int bits = __float_as_uint(amax);
    const bool finite_pos = ((bits & 0x7f800000u) != 0x7f800000u) && (amax > 1e-12f);
    if (finite_pos) {
        dequant_scale = amax / kMaxFp8;
        inv_scale     = kMaxFp8 / amax;
    } else {
        dequant_scale = 1.0f;
        inv_scale     = 1.0f;
    }
}

// ─── Dynamic Per-Tensor Absmax Reduction Kernel ─────────────────────────────
__global__ void fp8_absmax_kernel(const act_t* __restrict__ src,
                                  size_t n,
                                  float* __restrict__ d_amax) {
    float local_max = 0.0f;
    const size_t tid    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    if ((((uintptr_t)src & 15u) == 0u) && ((n & 7u) == 0u)) {
        const Act8* vsrc = reinterpret_cast<const Act8*>(src);
        const size_t n8  = n >> 3;
        for (size_t i = tid; i < n8; i += stride) {
            Act8 p = vsrc[i];
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                local_max = fmaxf(local_max, safe_abs_finite(p.v[j]));
            }
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            local_max = fmaxf(local_max, safe_abs_finite(src[i]));
        }
    }

    // Warp reduction
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
    }

    __shared__ float s_warp[8]; // blockDim.x == 256 -> 8 warps
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_warp[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0 && v > 0.0f) {
            // Non-negative finite IEEE-754 floats preserve order as signed int32
            atomicMax((int*)d_amax, __float_as_int(v));
        }
    }
}

constexpr int kFp8AbsmaxBlock = 256;
static_assert(kFp8AbsmaxBlock % 32 == 0 && (kFp8AbsmaxBlock / 32) == 8,
              "fp8_absmax_kernel assumes 8 warps (256 threads)");

template <bool IS_E5M2>
__device__ __forceinline__ uint8_t fp8_quantize_scalar(act_t val, float inv_scale) {
    const float x = act2float(val);
    const unsigned int bits = __float_as_uint(x);
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        // Propagate +/-Inf and NaN instead of silently saturating +/-Inf to finite max.
        if constexpr (IS_E5M2) {
            return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_NOSAT, __NV_E5M2);
        } else {
            // E4M3 has no Inf representation; emit canonical quiet NaN (0x7f) so overflow is detected.
            return 0x7fu;
        }
    }
    constexpr __nv_fp8_interpretation_t kFmt = IS_E5M2 ? __NV_E5M2 : __NV_E4M3;
    return (uint8_t)__nv_cvt_float_to_fp8(x * inv_scale, __NV_SATFINITE, kFmt);
}

// ─── Direct Quantization Kernel (act_t -> FP8 E4M3/E5M2) ────────────────────
template <bool IS_E5M2>
__global__ void fp8_quantize_kernel(const act_t* __restrict__ src,
                                    uint8_t* __restrict__ dst,
                                    size_t n,
                                    const float* __restrict__ d_amax,
                                    float* __restrict__ d_dequant_scale) {
    float dequant_scale = 1.0f, inv_scale = 1.0f;
    compute_fp8_scales<IS_E5M2>(*d_amax, dequant_scale, inv_scale);
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        *d_dequant_scale = dequant_scale;
    }

    const size_t tid    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    if ((((uintptr_t)src & 15u) == 0u) && (((uintptr_t)dst & 7u) == 0u) && ((n & 7u) == 0u)) {
        const Act8* vsrc = reinterpret_cast<const Act8*>(src);
        U8x8*       vdst = reinterpret_cast<U8x8*>(dst);
        const size_t n8  = n >> 3;
        for (size_t i = tid; i < n8; i += stride) {
            Act8 in = vsrc[i];
            U8x8 out;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                out.v[j] = fp8_quantize_scalar<IS_E5M2>(in.v[j], inv_scale);
            }
            vdst[i] = out;
        }
    } else {
        for (size_t i = tid; i < n; i += stride) {
            dst[i] = fp8_quantize_scalar<IS_E5M2>(src[i], inv_scale);
        }
    }
}

// ─── Fused Tiled 32x32 Quantize + Transpose Kernel ([rows, cols] -> [cols, rows]) ─
template <bool IS_E5M2>
__global__ void fp8_quantize_transpose_kernel(const act_t* __restrict__ src,
                                              uint8_t* __restrict__ dst,
                                              int rows, int cols,
                                              const float* __restrict__ d_amax,
                                              float* __restrict__ d_dequant_scale) {
    float dequant_scale = 1.0f, inv_scale = 1.0f;
    compute_fp8_scales<IS_E5M2>(*d_amax, dequant_scale, inv_scale);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0 && threadIdx.y == 0) {
        *d_dequant_scale = dequant_scale;
    }

    __shared__ uint8_t s_tile[32][33]; // +1 padding eliminates shared-memory bank conflicts

    const int in_x = blockIdx.x * 32 + threadIdx.x; // col in [0, cols)
    const int in_y = blockIdx.y * 32 + threadIdx.y; // row in [0, rows)
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int r = in_y + j;
        if (r < rows && in_x < cols) {
            s_tile[threadIdx.y + j][threadIdx.x] =
                fp8_quantize_scalar<IS_E5M2>(src[(size_t)r * (size_t)cols + (size_t)in_x], inv_scale);
        }
    }
    __syncthreads();

    const int out_x = blockIdx.y * 32 + threadIdx.x; // col in dst [0, rows)
    const int out_y = blockIdx.x * 32 + threadIdx.y; // row in dst [0, cols)
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        const int r = out_y + j;
        if (r < cols && out_x < rows) {
            dst[(size_t)r * (size_t)rows + (size_t)out_x] = s_tile[threadIdx.x][threadIdx.y + j];
        }
    }
}

static inline void launch_fp8_absmax(const act_t* src, size_t n,
                                     float* d_amax, cudaStream_t stream) {
    const size_t work = ((((uintptr_t)src & 15u) == 0u) && ((n & 7u) == 0u)) ? (n >> 3) : n;
    int grid = (int)((work + kFp8AbsmaxBlock - 1) / kFp8AbsmaxBlock);
    if (grid < 1) grid = 1;
    if (grid > 1024) grid = 1024;
    fp8_absmax_kernel<<<grid, kFp8AbsmaxBlock, 0, stream>>>(src, n, d_amax);
}

static inline void launch_fp8_quantize(const act_t* src, uint8_t* dst,
                                       int rows, int cols,
                                       bool transpose, bool is_e5m2,
                                       const float* d_amax, float* d_dequant_scale,
                                       cudaStream_t stream) {
    if (transpose) {
        dim3 block(32, 8);
        dim3 grid((cols + 31) / 32, (rows + 31) / 32);
        if (is_e5m2) {
            fp8_quantize_transpose_kernel<true><<<grid, block, 0, stream>>>(
                src, dst, rows, cols, d_amax, d_dequant_scale);
        } else {
            fp8_quantize_transpose_kernel<false><<<grid, block, 0, stream>>>(
                src, dst, rows, cols, d_amax, d_dequant_scale);
        }
    } else {
        const size_t n = (size_t)rows * (size_t)cols;
        const size_t work = ((((uintptr_t)src & 15u) == 0u) &&
                             (((uintptr_t)dst & 7u) == 0u) && ((n & 7u) == 0u)) ? (n >> 3) : n;
        int grid = (int)((work + 255) / 256);
        if (grid < 1) grid = 1;
        if (grid > 65535) grid = 65535;
        if (is_e5m2) {
            fp8_quantize_kernel<true><<<grid, 256, 0, stream>>>(
                src, dst, n, d_amax, d_dequant_scale);
        } else {
            fp8_quantize_kernel<false><<<grid, 256, 0, stream>>>(
                src, dst, n, d_amax, d_dequant_scale);
        }
    }
}

// ─── RAII temporary FP8 buffer (arena-first, stream-ordered cudaMallocAsync fallback) ─
struct Fp8TempBuf {
    uint8_t*     ptr        = nullptr;
    bool         from_arena = false;
    cudaStream_t stream     = nullptr;

    bool alloc(size_t bytes, cudaStream_t s) {
        stream = s;
        if (bytes == 0) return false;
        if (arena.active_) {
            ptr = (uint8_t*)arena.alloc(bytes);
            if (ptr) {
                from_arena = true;
                return true;
            }
        }
        if (cudaMallocAsync((void**)&ptr, bytes, stream) == cudaSuccess && ptr) {
            from_arena = false;
            return true;
        }
        cudaGetLastError();
        ptr = nullptr;
        return false;
    }

    ~Fp8TempBuf() {
        if (ptr && !from_arena) {
            cudaFreeAsync(ptr, stream);
        }
    }
    Fp8TempBuf() = default;
    Fp8TempBuf(const Fp8TempBuf&) = delete;
    Fp8TempBuf& operator=(const Fp8TempBuf&) = delete;
};

// ─── Cached cuBLASLt heuristic algo lookup (POD value, zero GPU resource leaks) ─
struct Fp8AlgoKey {
    int    device_id;
    int    m, n, k;
    int    a_type;
    int    b_type;
    int    c_type;
    int    fast_accum;
    int    beta_nonzero;
    size_t workspace_bytes;

    bool operator==(const Fp8AlgoKey& o) const {
        return device_id == o.device_id &&
               m == o.m && n == o.n && k == o.k &&
               a_type == o.a_type && b_type == o.b_type && c_type == o.c_type &&
               fast_accum == o.fast_accum && beta_nonzero == o.beta_nonzero &&
               workspace_bytes == o.workspace_bytes;
    }
};

struct Fp8AlgoKeyHash {
    size_t operator()(const Fp8AlgoKey& k) const {
        size_t h = (size_t)k.device_id * 0x9e3779b97f4a7c15ULL;
        auto mix = [&](size_t v) {
            h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        };
        mix((size_t)k.m);
        mix((size_t)k.n);
        mix((size_t)k.k);
        mix((size_t)k.a_type);
        mix((size_t)k.b_type);
        mix((size_t)k.c_type);
        mix((size_t)k.fast_accum);
        mix((size_t)k.beta_nonzero);
        mix(k.workspace_bytes);
        return h;
    }
};

struct Fp8CachedAlgo {
    bool                 valid = false;
    cublasLtMatmulAlgo_t algo{};
};

static std::unordered_map<Fp8AlgoKey, Fp8CachedAlgo, Fp8AlgoKeyHash> g_fp8_algo_cache;
static std::unordered_set<Fp8AlgoKey, Fp8AlgoKeyHash> g_fp8_fallback_warned_keys;

static inline cudaDataType_t fp8_out_cu_dtype(DType dt) {
    switch (dt) {
        case DType::BF16: return CUDA_R_16BF;
        case DType::FP16: return CUDA_R_16F;
        case DType::F32:  return CUDA_R_32F;
        default:          return CUDA_R_32F;
    }
}

static inline void ensure_fp8_gemm_output(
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

} // anonymous namespace

void clear_fp8_algo_cache() {
    g_fp8_algo_cache.clear();
    g_fp8_fallback_warned_keys.clear();
}

void matmul_fp8_into(CudaTensor& C, const CudaTensor& A, const CudaTensor& B,
                     bool trans_a, bool trans_b, float beta,
                     bool a_is_grad, bool b_is_grad, bool fast_accum) {
    const int m = trans_a ? (int)A.shape[1] : (int)A.shape[0];
    const int n = trans_b ? (int)B.shape[0] : (int)B.shape[1];
    const int k = trans_a ? (int)A.shape[0] : (int)A.shape[1];

    // Check hardware, handle, dtype, and cuBLASLt 16-element alignment constraints
    if (!ctx.supports_fp8 || !ctx.cublaslt_handle || !ctx.fp8_scratch_dev ||
        A.dtype != kActDType || B.dtype != kActDType ||
        m <= 0 || n <= 0 || k <= 0 ||
        (m & 15) != 0 || (n & 15) != 0 || (k & 15) != 0) {
        matmul_into(C, A, B, trans_a, trans_b, beta);
        return;
    }

    // Allocate/verify output C BEFORE entering ArenaScope so C is never rewound!
    ensure_fp8_gemm_output(C, m, n, A.dtype, A.dtype, B.dtype, beta);

    // cuBLASLt FP8 kernels require 16-byte aligned pointers for A, B, C, D
    if ((C.dtype != DType::BF16 && C.dtype != DType::FP16 && C.dtype != DType::F32) ||
        (((uintptr_t)A.data & 15u) != 0u) ||
        (((uintptr_t)B.data & 15u) != 0u) ||
        (((uintptr_t)C.data & 15u) != 0u)) {
        matmul_into(C, A, B, trans_a, trans_b, beta);
        return;
    }

    // Row-major C[m,n] = op(A) @ op(B) maps to col-major D[n,m] = (A_lt)^T @ B_lt:
    //   A_lt <- op(B)^T (row-major [n, k], col-major [k, n])
    //   B_lt <- op(A)   (row-major [m, k], col-major [k, m])
    // Note: cuBLASLt does NOT support E5M2 x E5M2; if both flagged, keep A_lt as E4M3.
    bool a_lt_is_e5m2 = b_is_grad;
    bool b_lt_is_e5m2 = a_is_grad;
    if (a_lt_is_e5m2 && b_lt_is_e5m2) a_lt_is_e5m2 = false;

    const cudaDataType_t a_lt_type = a_lt_is_e5m2 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3;
    const cudaDataType_t b_lt_type = b_lt_is_e5m2 ? CUDA_R_8F_E5M2 : CUDA_R_8F_E4M3;
    const cudaDataType_t c_type    = fp8_out_cu_dtype(C.dtype);

    const cudaStream_t stream = ctx.compute_stream;
    float* const d_amax_a_lt  = ctx.fp8_scratch_dev + 0;
    float* const d_amax_b_lt  = ctx.fp8_scratch_dev + 1;
    float* const d_scale_a_lt = ctx.fp8_scratch_dev + 2;
    float* const d_scale_b_lt = ctx.fp8_scratch_dev + 3;

    bool fp8_ok = false;
    {
        ArenaScope fp8_scope;
        Fp8TempBuf a_lt_buf, b_lt_buf;
        const size_t a_lt_bytes = (size_t)n * (size_t)k;
        const size_t b_lt_bytes = (size_t)m * (size_t)k;

        if (a_lt_buf.alloc(a_lt_bytes, stream) && b_lt_buf.alloc(b_lt_bytes, stream)) {
            // 1. Build cuBLASLt descriptors & check/populate heuristic cache first
            cublasLtMatmulDesc_t   matmul_desc = nullptr;
            cublasLtMatrixLayout_t a_desc      = nullptr;
            cublasLtMatrixLayout_t b_desc      = nullptr;
            cublasLtMatrixLayout_t c_desc      = nullptr;
            cublasLtMatmulPreference_t pref    = nullptr;

            cublasOperation_t op_a = CUBLAS_OP_T;
            cublasOperation_t op_b = CUBLAS_OP_N;
            const float* scale_a_ptr = d_scale_a_lt;
            const float* scale_b_ptr = d_scale_b_lt;

            bool desc_ok =
                (cublasLtMatmulDescCreate(&matmul_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &scale_a_ptr, sizeof(scale_a_ptr)) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatmulDescSetAttribute(matmul_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &scale_b_ptr, sizeof(scale_b_ptr)) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatrixLayoutCreate(&a_desc, a_lt_type, (uint64_t)k, (uint64_t)n, (int64_t)k) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatrixLayoutCreate(&b_desc, b_lt_type, (uint64_t)k, (uint64_t)m, (int64_t)k) == CUBLAS_STATUS_SUCCESS) &&
                (cublasLtMatrixLayoutCreate(&c_desc, c_type,    (uint64_t)n, (uint64_t)m, (int64_t)n) == CUBLAS_STATUS_SUCCESS);
            if (desc_ok && fast_accum) {
                int8_t fast_acc_val = 1;
                (void)cublasLtMatmulDescSetAttribute(
                    matmul_desc, CUBLASLT_MATMUL_DESC_FAST_ACCUM, &fast_acc_val, sizeof(fast_acc_val));
            }

            const Fp8AlgoKey key{
                ctx.device_id, m, n, k,
                (int)a_lt_type, (int)b_lt_type, (int)c_type,
                fast_accum ? 1 : 0, (beta != 0.0f) ? 1 : 0,
                ctx.cublas_workspace_bytes
            };

            if (desc_ok) {
                auto it = g_fp8_algo_cache.find(key);
                Fp8CachedAlgo cached;
                if (it != g_fp8_algo_cache.end()) {
                    cached = it->second;
                } else {
                    if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                        size_t ws_bytes = ctx.cublas_workspace_bytes;
                        cublasLtMatmulPreferenceSetAttribute(
                            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                            &ws_bytes, sizeof(ws_bytes));
                        cublasLtMatmulHeuristicResult_t heur{};
                        int returned = 0;
                        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
                            ctx.cublaslt_handle, matmul_desc,
                            a_desc, b_desc, c_desc, c_desc,
                            pref, 1, &heur, &returned);
                        if (hst == CUBLAS_STATUS_SUCCESS && returned > 0 &&
                            heur.state == CUBLAS_STATUS_SUCCESS) {
                            cached.valid = true;
                            cached.algo  = heur.algo;
                        }
                    }
                    g_fp8_algo_cache.emplace(key, cached);
                }

                if (cached.valid) {
                    // 2. Dynamic per-tensor absmax + quantize(+transpose) into TN FP8 layout
                    cudaMemsetAsync(ctx.fp8_scratch_dev, 0, 2 * sizeof(float), stream);

                    // B -> A_lt (row-major [n, k])
                    launch_fp8_absmax((const act_t*)B.data, (size_t)B.shape[0] * (size_t)B.shape[1],
                                      d_amax_a_lt, stream);
                    // A -> B_lt (row-major [m, k])
                    launch_fp8_absmax((const act_t*)A.data, (size_t)A.shape[0] * (size_t)A.shape[1],
                                      d_amax_b_lt, stream);

                    // B: if !trans_b, B is [k,n] -> transpose to [n,k]; if trans_b, B is [n,k] -> direct
                    launch_fp8_quantize((const act_t*)B.data, a_lt_buf.ptr,
                                        (int)B.shape[0], (int)B.shape[1],
                                        /*transpose=*/!trans_b, a_lt_is_e5m2,
                                        d_amax_a_lt, d_scale_a_lt, stream);

                    // A: if !trans_a, A is [m,k] -> direct; if trans_a, A is [k,m] -> transpose to [m,k]
                    launch_fp8_quantize((const act_t*)A.data, b_lt_buf.ptr,
                                        (int)A.shape[0], (int)A.shape[1],
                                        /*transpose=*/trans_a, b_lt_is_e5m2,
                                        d_amax_b_lt, d_scale_b_lt, stream);

                    // 3. Execute FP8 Tensor Core GEMM
                    const float alpha = 1.0f;
                    cublasStatus_t st = cublasLtMatmul(
                        ctx.cublaslt_handle,
                        matmul_desc,
                        &alpha,
                        a_lt_buf.ptr, a_desc,
                        b_lt_buf.ptr, b_desc,
                        &beta,
                        C.data, c_desc,
                        C.data, c_desc,
                        &cached.algo,
                        ctx.cublas_workspace,
                        ctx.cublas_workspace_bytes,
                        stream);
                    fp8_ok = (st == CUBLAS_STATUS_SUCCESS);
                }
            }

            if (pref)        cublasLtMatmulPreferenceDestroy(pref);
            if (c_desc)      cublasLtMatrixLayoutDestroy(c_desc);
            if (b_desc)      cublasLtMatrixLayoutDestroy(b_desc);
            if (a_desc)      cublasLtMatrixLayoutDestroy(a_desc);
            if (matmul_desc) cublasLtMatmulDescDestroy(matmul_desc);
        }
    } // Reclaims temporary FP8 arena buffers before any fallback matmul_into

    if (!fp8_ok) {
        const Fp8AlgoKey warn_key{
            ctx.device_id, m, n, k,
            (int)a_lt_type, (int)b_lt_type, (int)c_type,
            fast_accum ? 1 : 0, (beta != 0.0f) ? 1 : 0,
            ctx.cublas_workspace_bytes
        };
        if (g_fp8_fallback_warned_keys.insert(warn_key).second) {
            printf("[FP8] WARN: cuBLASLt FP8 matmul fallback to %s for shape (%d,%d,%d) "
                   "(out_dt=%s, beta=%.1f) — continuing safely\n",
                   ACT_DTYPE_NAME, m, n, k, dtype_name(C.dtype), beta);
        }
        matmul_into(C, A, B, trans_a, trans_b, beta);
    }
}

#endif // USE_FP8

} // namespace cuda
