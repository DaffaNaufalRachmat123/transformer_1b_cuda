#pragma once
// =============================================================================
// cuda_tensor.h — Minimal GPU tensor replacing mx::array
//
// Design: thin wrapper around device memory pointer + metadata.
// No expression templates, no lazy evaluation. All ops are explicit
// free functions in cuda_ops.h, mirroring MLX's functional API style.
//
// Memory model: RAII — owns its device allocation unless moved.
// Allocations use CudaArena pool when active (O(1), no driver call).
// Fallback to cudaMalloc when pool is full or not initialized.
// Copy is disabled (use cuda::copy() explicitly).
// =============================================================================

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <initializer_list>
#include <type_traits>
#include <utility>
#include "cuda_allocator.h"
#include "cuda_context.h"
#include "cuda_dtype.h"

namespace cuda {

enum class DType : uint8_t {
    F32  = 0,
    FP16 = 1,
    BF16 = 2,
    I32  = 3,
    U32  = 4,
};

#ifdef USE_BF16
inline constexpr DType kActDType = DType::BF16;
#else
inline constexpr DType kActDType = DType::FP16;
#endif

inline constexpr size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32:  return 4;
        case DType::FP16: return 2;
        case DType::BF16: return 2;
        case DType::I32:  return 4;
        case DType::U32:  return 4;
    }
    return 4;
}

inline const char* dtype_name(DType dt) {
    switch (dt) {
        case DType::F32:  return "F32";
        case DType::FP16: return "FP16";
        case DType::BF16: return "BF16";
        case DType::I32:  return "I32";
        case DType::U32:  return "U32";
    }
    return "?";
}

// =============================================================================
// CudaTensor — lightweight GPU array
// =============================================================================
class CudaTensor {
public:
    void*   data  = nullptr;
    int     ndim  = 0;
    int64_t shape[4] = {0, 0, 0, 0};
    int64_t stride[4] = {0, 0, 0, 0};
    size_t  nbytes = 0;
    DType   dtype = DType::F32;
    bool    owns  = true;
    bool    from_pool = false;  // true = arena alloc, don't cudaFree

    // ─── Internal alloc & stride helpers ──────────────────────────────────
    void init_contiguous_strides() {
        for (int i = 0; i < 4; i++) stride[i] = 1;
        if (ndim > 0) {
            stride[ndim - 1] = 1;
            for (int i = ndim - 2; i >= 0; --i) {
                stride[i] = stride[i + 1] * shape[i + 1];
            }
        }
    }

    void alloc_data(size_t bytes) {
        nbytes = bytes;
        if (bytes == 0) {
            data = nullptr;
            from_pool = false;
            return;
        }
        // Try arena first (O(1), no driver call)
        if (arena.active_) {
            void* p = arena.alloc(bytes);
            if (p) { data = p; from_pool = true; return; }
        }
        // Fallback to cudaMalloc
        cudaError_t err = cudaMalloc(&data, bytes);
        if (err != cudaSuccess) {
            // Returning a null tensor here is worse than dying. Kernels then
            // launch against nullptr and raise cudaErrorIllegalAddress, which
            // is sticky and is NOT one of the codes the OOM handler in
            // train_cuda.cu tests for — so the loop continues and the next
            // checkpoint save overwrites a good checkpoint with zeros.
            fprintf(stderr, "[FATAL] cudaMalloc(%zu bytes) failed: %s\n",
                    bytes, cudaGetErrorString(err));
            std::abort();
        }
        from_pool = false;
    }

    // ─── Constructors ──────────────────────────────────────────────────────
    CudaTensor() = default;

    explicit CudaTensor(float scalar) {
        alloc_data(sizeof(float));
        float h = scalar;
        ctx.copy_h2d_async(data, &h, sizeof(float));
        ndim = 0;
        shape[0] = shape[1] = shape[2] = shape[3] = 1;
        stride[0] = stride[1] = stride[2] = stride[3] = 1;
        dtype = DType::F32;
        owns = true;
    }

    explicit CudaTensor(int scalar) {
        alloc_data(sizeof(int));
        int h = scalar;
        ctx.copy_h2d_async(data, &h, sizeof(int));
        ndim = 0;
        shape[0] = shape[1] = shape[2] = shape[3] = 1;
        stride[0] = stride[1] = stride[2] = stride[3] = 1;
        dtype = DType::I32;
        owns = true;
    }

    CudaTensor(std::initializer_list<int64_t> dims, DType dt)
        : ndim((int)dims.size()), dtype(dt), owns(true)
    {
        if (dims.size() > 4) {
            fprintf(stderr, "[FATAL] CudaTensor rank %zu exceeds max 4\n", dims.size());
            std::abort();
        }
        size_t total = 1;
        int i = 0;
        for (auto d : dims) {
            if (d < 0) {
                fprintf(stderr, "[FATAL] CudaTensor negative dim %lld\n", (long long)d);
                std::abort();
            }
            shape[i++] = d;
            total *= (size_t)d;
        }
        for (; i < 4; i++) shape[i] = 1;
        init_contiguous_strides();
        alloc_data(total * dtype_size(dt));
    }

    CudaTensor(const std::vector<int64_t>& dims, DType dt)
        : ndim((int)dims.size()), dtype(dt), owns(true)
    {
        if (dims.size() > 4) {
            fprintf(stderr, "[FATAL] CudaTensor rank %zu exceeds max 4\n", dims.size());
            std::abort();
        }
        size_t total = 1;
        for (int i = 0; i < ndim; i++) {
            if (dims[i] < 0) {
                fprintf(stderr, "[FATAL] CudaTensor negative dim %lld\n", (long long)dims[i]);
                std::abort();
            }
            shape[i] = dims[i];
            total *= (size_t)dims[i];
        }
        for (int i = ndim; i < 4; i++) shape[i] = 1;
        init_contiguous_strides();
        alloc_data(total * dtype_size(dt));
    }

    template<typename T>
    static CudaTensor from_host(const T* host_ptr, const std::vector<int64_t>& dims) {
        CudaTensor t(dims, dtype_of<T>());
        ctx.copy_h2d_async(t.data, host_ptr, t.nbytes);
        return t;
    }

    // ─── Move semantics ────────────────────────────────────────────────────
    CudaTensor(CudaTensor&& other) noexcept
        : data(other.data), ndim(other.ndim), nbytes(other.nbytes),
          dtype(other.dtype), owns(other.owns), from_pool(other.from_pool)
    {
        for (int i = 0; i < 4; i++) { shape[i] = other.shape[i]; stride[i] = other.stride[i]; }
        other.data = nullptr; other.owns = false; other.nbytes = 0; other.from_pool = false;
    }

    CudaTensor& operator=(CudaTensor&& other) noexcept {
        if (this != &other) {
            if (owns && data && !from_pool &&
                cudaPeekAtLastError() != cudaErrorCudartUnloading) {
                cudaFree(data);
            }
            data = other.data; ndim = other.ndim; nbytes = other.nbytes;
            dtype = other.dtype; owns = other.owns; from_pool = other.from_pool;
            for (int i = 0; i < 4; i++) { shape[i] = other.shape[i]; stride[i] = other.stride[i]; }
            other.data = nullptr; other.owns = false; other.nbytes = 0; other.from_pool = false;
        }
        return *this;
    }

    CudaTensor(const CudaTensor&) = delete;
    CudaTensor& operator=(const CudaTensor&) = delete;

    ~CudaTensor() {
        if (owns && data && !from_pool &&
            cudaPeekAtLastError() != cudaErrorCudartUnloading) {
            cudaFree(data);
        }
    }

    // ─── Metadata helpers ─────────────────────────────────────────────────
    size_t numel() const {
        if (!data && nbytes == 0) return 0;
        size_t n = 1;
        for (int i = 0; i < ndim && i < 4; i++) n *= (size_t)shape[i];
        return n;
    }

    std::vector<int64_t> shape_vec() const {
        std::vector<int64_t> v;
        for (int i = 0; i < ndim && i < 4; i++) v.push_back(shape[i]);
        return v;
    }

    // ─── Host ↔ Device ────────────────────────────────────────────────────
    float item_f32() const {
        if (!data || nbytes == 0) {
            fprintf(stderr, "[FATAL] CudaTensor::item_f32() called on empty tensor\n");
            std::abort();
        }
        if (dtype == DType::F32) {
            float h = 0.0f;
            cudaMemcpy(&h, data, sizeof(float), cudaMemcpyDeviceToHost);
            return h;
        }
        if (dtype == kActDType) {
            act_t h{};
            cudaMemcpy(&h, data, sizeof(act_t), cudaMemcpyDeviceToHost);
            return act2float(h);
        }
        fprintf(stderr, "[FATAL] CudaTensor::item_f32() invalid dtype %s\n", dtype_name(dtype));
        std::abort();
    }

    int item_i32() const {
        if (!data || nbytes == 0) {
            fprintf(stderr, "[FATAL] CudaTensor::item_i32() called on empty tensor\n");
            std::abort();
        }
        if (dtype != DType::I32 && dtype != DType::U32) {
            fprintf(stderr, "[FATAL] CudaTensor::item_i32() invalid dtype %s\n", dtype_name(dtype));
            std::abort();
        }
        int h = 0;
        cudaMemcpy(&h, data, sizeof(int), cudaMemcpyDeviceToHost);
        return h;
    }

    template<typename T>
    void copy_to_host(std::vector<T>& out) const {
        size_t n = numel();
        out.resize(n);
        if (n == 0 || !data) return;
        cudaMemcpy(out.data(), data, n * sizeof(T), cudaMemcpyDeviceToHost);
    }

    template<typename T>
    void copy_from_host(const T* host, cudaStream_t stream = nullptr) {
        if (nbytes == 0 || !data) return;
        cudaStream_t s = stream ? stream : ctx.compute_stream;
        cudaMemcpyAsync(data, host, nbytes, cudaMemcpyHostToDevice, s);
    }

    // ─── Fill helpers ─────────────────────────────────────────────────────
    void fill_zero(cudaStream_t stream = nullptr);

    void release() {
        if (owns && data && !from_pool) {
            if (cudaPeekAtLastError() != cudaErrorCudartUnloading) {
                cudaFree(data);
            }
        }
        data = nullptr;
        ndim = 0;
        for (int i = 0; i < 4; i++) { shape[i] = 0; stride[i] = 0; }
        owns = false;
        nbytes = 0;
        from_pool = false;
    }

    // ─── Type deduction ────────────────────────────────────────────────────
    template<typename> struct dependent_false : std::false_type {};

    template<typename T> static constexpr DType dtype_of() {
        if constexpr (std::is_same_v<T, float>)          return DType::F32;
        else if constexpr (std::is_same_v<T, int32_t>)   return DType::I32;
        else if constexpr (std::is_same_v<T, uint32_t>)  return DType::U32;
        else if constexpr (std::is_same_v<T, __half>)    return DType::FP16;
#ifdef USE_BF16
        else if constexpr (std::is_same_v<T, __nv_bfloat16>) return DType::BF16;
#endif
        else {
            static_assert(dependent_false<T>::value, "Unsupported type for CudaTensor::dtype_of<T>()");
            return DType::F32;
        }
    }
};

// =============================================================================
// View / reshape helpers (zero-copy)
// =============================================================================
inline CudaTensor view(CudaTensor& src, const std::vector<int64_t>& new_shape) {
    if (new_shape.size() > 4) {
        fprintf(stderr, "[FATAL] cuda::view rank %zu exceeds max 4\n", new_shape.size());
        std::abort();
    }
    size_t new_numel = 1;
    for (int64_t d : new_shape) {
        if (d < 0) {
            fprintf(stderr, "[FATAL] cuda::view negative dim %lld\n", (long long)d);
            std::abort();
        }
        new_numel *= (size_t)d;
    }
    if (new_numel != src.numel()) {
        fprintf(stderr, "[FATAL] cuda::view numel mismatch: src=%zu vs new=%zu\n",
                src.numel(), new_numel);
        std::abort();
    }
    CudaTensor v;
    v.data   = src.data;
    v.ndim   = (int)new_shape.size();
    v.nbytes = src.nbytes;
    v.dtype  = src.dtype;
    v.owns   = false;
    v.from_pool = false;
    for (int i = 0; i < v.ndim; i++) v.shape[i] = new_shape[i];
    for (int i = v.ndim; i < 4; i++) v.shape[i] = 1;
    v.init_contiguous_strides();
    return v;
}

inline CudaTensor reshape(CudaTensor& src, const std::vector<int64_t>& new_shape) {
    return view(src, new_shape);
}

// Zero-copy contiguous 2D row slice [row_off .. row_off + num_rows, cols]
inline CudaTensor slice_rows_2d(const CudaTensor& src, int64_t row_off, int64_t num_rows) {
    if (src.ndim != 2 || row_off < 0 || num_rows < 0 || row_off + num_rows > src.shape[0]) {
        fprintf(stderr, "[FATAL] slice_rows_2d out of bounds: ndim=%d rows=%lld off=%lld count=%lld\n",
                src.ndim, (long long)src.shape[0], (long long)row_off, (long long)num_rows);
        std::abort();
    }
    CudaTensor v;
    const int64_t cols = src.shape[1];
    const size_t elem_sz = dtype_size(src.dtype);
    v.data      = (num_rows > 0 && cols > 0)
                    ? (static_cast<char*>(src.data) + (size_t)row_off * (size_t)cols * elem_sz)
                    : nullptr;
    v.ndim      = 2;
    v.shape[0]  = num_rows;
    v.shape[1]  = cols;
    v.shape[2]  = 1;
    v.shape[3]  = 1;
    v.stride[0] = cols;
    v.stride[1] = 1;
    v.stride[2] = 1;
    v.stride[3] = 1;
    v.nbytes    = (size_t)num_rows * (size_t)cols * elem_sz;
    v.dtype     = src.dtype;
    v.owns      = false;
    v.from_pool = false;
    return v;
}

// =============================================================================
// Allocation helpers
// =============================================================================
CudaTensor zeros(const std::vector<int64_t>& shape, DType dtype);
CudaTensor ones(const std::vector<int64_t>& shape, DType dtype);
CudaTensor arange(int n, DType dtype);

// =============================================================================
// Inline fill implementations
// =============================================================================
inline void CudaTensor::fill_zero(cudaStream_t stream) {
    if (nbytes == 0 || !data) return;
    cudaStream_t s = stream ? stream : ctx.compute_stream;
    cudaMemsetAsync(data, 0, nbytes, s);
}

} // namespace cuda
