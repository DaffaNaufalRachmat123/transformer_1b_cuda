#include "cuda_context.h"
#include "cuda_allocator.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cuda {

CudaContext ctx;
CudaArena arena;

#define CTX_CUDA_CHECK(call) do {                                                \
    cudaError_t _err = (call);                                                   \
    if (_err != cudaSuccess) {                                                   \
        fprintf(stderr, "[FATAL] %s failed: %s\n", #call, cudaGetErrorString(_err)); \
        std::abort();                                                            \
    }                                                                            \
} while (0)

#define CTX_CUBLAS_CHECK(call) do {                                              \
    cublasStatus_t _st = (call);                                                 \
    if (_st != CUBLAS_STATUS_SUCCESS) {                                          \
        fprintf(stderr, "[FATAL] %s failed (cublasStatus=%d)\n", #call, (int)_st); \
        std::abort();                                                            \
    }                                                                            \
} while (0)

void CudaContext::init(int device) {
    if (initialized) return;

    device_id = device;
    CTX_CUDA_CHECK(cudaSetDevice(device_id));

    cudaDeviceProp prop{};
    CTX_CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
    total_memory               = prop.totalGlobalMem;
    compute_cap_major          = prop.major;
    compute_cap_minor          = prop.minor;
    sm_count                   = prop.multiProcessorCount;
    shared_mem_per_sm          = prop.sharedMemPerMultiprocessor;
    shared_mem_per_block_optin = prop.sharedMemPerBlockOptin;
    l2_cache_bytes             = (size_t)prop.l2CacheSize;
    supports_bf16              = (prop.major >= 8);
    supports_fp8               = (prop.major > 8 || (prop.major == 8 && prop.minor >= 9));
    supports_cp_async          = (prop.major >= 8);
    std::snprintf(device_name, sizeof(device_name), "%s", prop.name);

    printf("[CUDA] Device %d: %s\n", device_id, device_name);
    printf("[CUDA] Compute: sm_%d%d | SMs: %d | Shared/SM: %zu KB | BF16: %s | FP8: %s | VRAM: %.1f GB\n",
           compute_cap_major, compute_cap_minor,
           sm_count, shared_mem_per_sm / 1024,
           supports_bf16 ? "yes" : "no",
           supports_fp8 ? "yes" : "no",
           total_memory / (1024.0 * 1024.0 * 1024.0));

    CTX_CUDA_CHECK(cudaStreamCreate(&compute_stream));

    CTX_CUBLAS_CHECK(cublasCreate(&cublas_handle));
    CTX_CUBLAS_CHECK(cublasSetStream(cublas_handle, compute_stream));
    CTX_CUBLAS_CHECK(cublasSetMathMode(cublas_handle, CUBLAS_TENSOR_OP_MATH));

    // Persistent cuBLAS workspace (64 MiB on >=20 GiB GPUs, 32 MiB on 16 GiB GPUs)
    // Allocated BEFORE cuda::arena.init_auto() so the arena budget automatically
    // respects this workspace and cuBLASLt never falls back to slow workspace-free kernels.
    const size_t preferred_ws = (total_memory >= (20ULL << 30))
                              ? (64ULL * 1024 * 1024)
                              : (32ULL * 1024 * 1024);
    const size_t candidates[] = { preferred_ws, 32ULL * 1024 * 1024, 16ULL * 1024 * 1024, 8ULL * 1024 * 1024 };
    for (size_t ws : candidates) {
        if (cublas_workspace) break;
        if (cudaMalloc(&cublas_workspace, ws) == cudaSuccess && cublas_workspace) {
            if (cublasSetWorkspace(cublas_handle, cublas_workspace, ws) == CUBLAS_STATUS_SUCCESS) {
                cublas_workspace_bytes = ws;
            } else {
                cudaFree(cublas_workspace);
                cublas_workspace = nullptr;
            }
        } else {
            cudaGetLastError(); // clear non-fatal probe error
            cublas_workspace = nullptr;
        }
    }
    printf("[CUDA] cuBLAS TensorOp enabled | workspace: %.0f MB\n",
           cublas_workspace_bytes / (1024.0 * 1024.0));

#ifdef USE_FP8
    if (supports_fp8) {
        if (cublasLtCreate(&cublaslt_handle) != CUBLAS_STATUS_SUCCESS) {
            cublaslt_handle = nullptr;
            printf("[CUDA] WARN: cublasLtCreate failed — FP8 GEMMs disabled\n");
        }
        if (cublaslt_handle) {
            if (cudaMalloc(&fp8_scratch_dev, 4 * sizeof(float)) != cudaSuccess) {
                cudaGetLastError();
                fp8_scratch_dev = nullptr;
                cublasLtDestroy(cublaslt_handle);
                cublaslt_handle = nullptr;
                printf("[CUDA] WARN: fp8_scratch_dev alloc failed — FP8 GEMMs disabled\n");
            } else {
                CTX_CUDA_CHECK(cudaMemset(fp8_scratch_dev, 0, 4 * sizeof(float)));
                printf("[CUDA] cuBLASLt FP8 ready (sm_%d%d, shared %.0f MB workspace)\n",
                       compute_cap_major, compute_cap_minor,
                       cublas_workspace_bytes / (1024.0 * 1024.0));
            }
        }
    }
#endif

    // Pre-allocate deterministic RMSNorm backward partial buffer: 256 blocks * 4096 floats (4 MiB)
    (void)get_rmsnorm_bwd_scratch(256ULL * 4096ULL);

    // Allocate pinned H2D ring buffer + per-slot completion events
    if (h2d_num_slots < 1) h2d_num_slots = kH2DSlots;
    if (h2d_num_slots > kMaxH2DSlots) h2d_num_slots = kMaxH2DSlots;
    if (h2d_slot_bytes == 0) h2d_slot_bytes = kH2DSlotBytes;
    if (!h2d_disable_pinned) {
        if (cudaHostAlloc(&pinned_h2d_ring, (size_t)h2d_num_slots * h2d_slot_bytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            pinned_h2d_ring = nullptr;
        }
    } else {
        pinned_h2d_ring = nullptr;
    }
    for (int i = 0; i < kMaxH2DSlots; i++) {
        h2d_events[i] = nullptr;
        h2d_inflight[i] = false;
    }
    for (int i = 0; i < h2d_num_slots; i++) {
        CTX_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_events[i], cudaEventDisableTiming));
        h2d_inflight[i] = false;
    }
    h2d_cursor = 0;
    reset_h2d_stats();

    // Allocate zero-copy mapped pointer ring for batched projection GEMMs (256 KiB)
    const size_t gemm_ring_bytes = (size_t)kGemmBatchSlots * kGemmSlotPtrs * sizeof(void*);
    if (cudaHostAlloc((void**)&pinned_gemm_ptrs_host, gemm_ring_bytes, cudaHostAllocMapped) == cudaSuccess &&
        pinned_gemm_ptrs_host != nullptr) {
        if (cudaHostGetDevicePointer((void**)&pinned_gemm_ptrs_dev, pinned_gemm_ptrs_host, 0) != cudaSuccess) {
            cudaGetLastError();
            cudaFreeHost(pinned_gemm_ptrs_host);
            pinned_gemm_ptrs_host = nullptr;
            pinned_gemm_ptrs_dev  = nullptr;
        }
    } else {
        cudaGetLastError();
        pinned_gemm_ptrs_host = nullptr;
        pinned_gemm_ptrs_dev  = nullptr;
    }
    for (int c = 0; c < kGemmRingChunks; c++) {
        CTX_CUDA_CHECK(cudaEventCreateWithFlags(&gemm_chunk_events[c], cudaEventDisableTiming));
        gemm_chunk_inflight[c] = false;
    }
    gemm_ptr_cursor = 0;

    // Allocate pinned D2H staging buffers for async per-token loss, grad norm, and NaN/Inf counters
    pinned_loss_cap = 65536; // covers up to B*S = 65536 tokens (256 KiB); grows on demand if needed
    if (cudaHostAlloc((void**)&pinned_loss_buf, pinned_loss_cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_loss_buf = nullptr;
        pinned_loss_cap = 0;
    }
    loss_inflight = false;
    if (cudaHostAlloc((void**)&pinned_scalars, 16 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_scalars = nullptr;
    }
    if (cudaHostAlloc((void**)&pinned_counters, 16 * sizeof(unsigned int), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_counters = nullptr;
    }
    CTX_CUDA_CHECK(cudaEventCreateWithFlags(&loss_ready_event,   cudaEventDisableTiming));
    CTX_CUDA_CHECK(cudaEventCreateWithFlags(&compute_done_event, cudaEventDisableTiming));

    get_memory_info();
    initialized = true;
}

float* CudaContext::get_rmsnorm_bwd_scratch(size_t needed_floats) {
    if (needed_floats == 0) needed_floats = 1;
    int cur_dev = device_id;
    cudaGetDevice(&cur_dev);
    if (rmsnorm_bwd_scratch &&
        rmsnorm_bwd_scratch_device == cur_dev &&
        rmsnorm_bwd_scratch_floats >= needed_floats) {
        return rmsnorm_bwd_scratch;
    }
    if (rmsnorm_bwd_scratch) {
        if (rmsnorm_bwd_scratch_device >= 0 && rmsnorm_bwd_scratch_device != cur_dev) {
            cudaSetDevice(rmsnorm_bwd_scratch_device);
            cudaDeviceSynchronize();
            cudaFree(rmsnorm_bwd_scratch);
            cudaSetDevice(cur_dev);
        } else {
            if (compute_stream) cudaStreamSynchronize(compute_stream);
            else cudaDeviceSynchronize();
            cudaFree(rmsnorm_bwd_scratch);
        }
        rmsnorm_bwd_scratch = nullptr;
        rmsnorm_bwd_scratch_floats = 0;
        rmsnorm_bwd_scratch_device = -1;
    }
    // Round up to at least 256 * 2048 floats (2 MiB) so repeated calls never reallocate
    size_t alloc_floats = needed_floats < (256ULL * 2048ULL) ? (256ULL * 2048ULL) : needed_floats;
    cudaError_t err = cudaMalloc((void**)&rmsnorm_bwd_scratch, alloc_floats * sizeof(float));
    if (err != cudaSuccess) {
        fprintf(stderr, "[FATAL] cudaMalloc RMSNorm backward workspace (%zu floats) failed: %s\n",
                alloc_floats, cudaGetErrorString(err));
        std::abort();
    }
    rmsnorm_bwd_scratch_floats = alloc_floats;
    rmsnorm_bwd_scratch_device = cur_dev;
    return rmsnorm_bwd_scratch;
}

void CudaContext::reset_h2d_stats() {
    h2d_calls          = 0;
    h2d_bytes          = 0;
    h2d_oversize_calls = 0;
    h2d_sync_fallbacks = 0;
    h2d_split_chunks   = 0;
    h2d_slot_waits     = 0;
}

void CudaContext::print_h2d_stats() const {
    printf("[H2D-STATS] calls=%llu bytes=%.2f MiB oversize=%llu sync_fallback=%llu "
           "split_chunks=%llu slot_waits=%llu (split=%s slot_kb=%zu slots=%d pinned=%s)\n",
           (unsigned long long)h2d_calls,
           (double)h2d_bytes / (1024.0 * 1024.0),
           (unsigned long long)h2d_oversize_calls,
           (unsigned long long)h2d_sync_fallbacks,
           (unsigned long long)h2d_split_chunks,
           (unsigned long long)h2d_slot_waits,
           h2d_split_oversize ? "on" : "off",
           h2d_slot_bytes / 1024,
           h2d_num_slots,
           pinned_h2d_ring ? "on" : "off");
}

void CudaContext::configure_h2d(bool split_oversize, size_t slot_bytes, int num_slots, bool disable_pinned) {
    if (num_slots < 1) num_slots = kH2DSlots;
    if (num_slots > kMaxH2DSlots) num_slots = kMaxH2DSlots;
    if (slot_bytes == 0) slot_bytes = kH2DSlotBytes;

    if (!initialized) {
        h2d_split_oversize = split_oversize;
        h2d_slot_bytes     = slot_bytes;
        h2d_num_slots      = num_slots;
        h2d_disable_pinned = disable_pinned;
        return;
    }

    // Drain compute_stream before releasing or resizing the pinned staging ring
    if (compute_stream) CTX_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
    for (int i = 0; i < kMaxH2DSlots; i++) {
        if (h2d_events[i]) {
            CTX_CUDA_CHECK(cudaEventDestroy(h2d_events[i]));
            h2d_events[i] = nullptr;
        }
        h2d_inflight[i] = false;
    }
    if (pinned_h2d_ring) {
        CTX_CUDA_CHECK(cudaFreeHost(pinned_h2d_ring));
        pinned_h2d_ring = nullptr;
    }

    h2d_split_oversize = split_oversize;
    h2d_slot_bytes     = slot_bytes;
    h2d_num_slots      = num_slots;
    h2d_disable_pinned = disable_pinned;

    if (!h2d_disable_pinned) {
        if (cudaHostAlloc(&pinned_h2d_ring, (size_t)h2d_num_slots * h2d_slot_bytes, cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            pinned_h2d_ring = nullptr;
        }
    }
    for (int i = 0; i < h2d_num_slots; i++) {
        CTX_CUDA_CHECK(cudaEventCreateWithFlags(&h2d_events[i], cudaEventDisableTiming));
        h2d_inflight[i] = false;
    }
    h2d_cursor = 0;
}

void CudaContext::copy_h2d_async_slot(void* dst_dev, const void* src_host, size_t nbytes) {
    int slot = (int)(h2d_cursor++ % (uint64_t)h2d_num_slots);
    if (h2d_inflight[slot]) {
        cudaError_t q = cudaEventQuery(h2d_events[slot]);
        if (q == cudaErrorNotReady) {
            h2d_slot_waits++;
            CTX_CUDA_CHECK(cudaEventSynchronize(h2d_events[slot]));
        } else if (q != cudaSuccess) {
            CTX_CUDA_CHECK(q);
        }
        h2d_inflight[slot] = false;
    }
    void* stage_ptr = (char*)pinned_h2d_ring + (size_t)slot * h2d_slot_bytes;
    std::memcpy(stage_ptr, src_host, nbytes);
    CTX_CUDA_CHECK(cudaMemcpyAsync(dst_dev, stage_ptr, nbytes, cudaMemcpyHostToDevice, compute_stream));
    CTX_CUDA_CHECK(cudaEventRecord(h2d_events[slot], compute_stream));
    h2d_inflight[slot] = true;
}

void CudaContext::copy_h2d_async(void* dst_dev, const void* src_host, size_t nbytes) {
    if (nbytes == 0) return;
    h2d_calls++;
    h2d_bytes += nbytes;
    const bool is_oversize = (nbytes > h2d_slot_bytes);
    if (is_oversize) h2d_oversize_calls++;

    // PLAN_05 Package B (Experiment B1, opt-in): split oversize copies across the pinned ring
    // on the existing compute_stream while preserving allocation-failure fallback and source lifetime.
    if (h2d_split_oversize && initialized && compute_stream && pinned_h2d_ring && is_oversize) {
        auto* dst = static_cast<unsigned char*>(dst_dev);
        const auto* src = static_cast<const unsigned char*>(src_host);
        for (size_t off = 0; off < nbytes; ) {
            const size_t n = std::min(h2d_slot_bytes, nbytes - off);
            h2d_split_chunks++;
            copy_h2d_async_slot(dst + off, src + off, n);
            off += n;
        }
        return;
    }

    if (!initialized || !compute_stream || !pinned_h2d_ring || is_oversize) {
        h2d_sync_fallbacks++;
        if (initialized && compute_stream) {
            CTX_CUDA_CHECK(cudaMemcpyAsync(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice, compute_stream));
            CTX_CUDA_CHECK(cudaStreamSynchronize(compute_stream));
        } else {
            CTX_CUDA_CHECK(cudaMemcpy(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice));
        }
        return;
    }
    copy_h2d_async_slot(dst_dev, src_host, nbytes);
}

size_t CudaContext::acquire_gemm_ptr_slot() {
    size_t slot  = (size_t)(gemm_ptr_cursor++ % (uint64_t)kGemmBatchSlots);
    size_t chunk = slot / (size_t)kGemmChunkSlots;
    size_t pos   = slot % (size_t)kGemmChunkSlots;
    if (pos == 0 && gemm_chunk_inflight[chunk]) {
        if (gemm_chunk_events[chunk]) {
            cudaEventSynchronize(gemm_chunk_events[chunk]);
        } else if (compute_stream) {
            cudaStreamSynchronize(compute_stream);
        }
        gemm_chunk_inflight[chunk] = false;
    }
    return slot;
}

void CudaContext::release_gemm_ptr_slot(size_t slot) {
    size_t chunk = slot / (size_t)kGemmChunkSlots;
    size_t pos   = slot % (size_t)kGemmChunkSlots;
    if (pos == (size_t)kGemmChunkSlots - 1 && compute_stream && gemm_chunk_events[chunk]) {
        cudaEventRecord(gemm_chunk_events[chunk], compute_stream);
        gemm_chunk_inflight[chunk] = true;
    }
}

float* CudaContext::stage_loss_d2h_async(const float* d_loss, size_t count) {
    if (count == 0) return pinned_loss_buf;
    if (!initialized || !compute_stream) return nullptr;
    if (loss_inflight) {
        wait_loss_ready();
    }
    if (!pinned_loss_buf || count > pinned_loss_cap) {
        if (pinned_loss_buf) {
            cudaStreamSynchronize(compute_stream);
            cudaFreeHost(pinned_loss_buf);
            pinned_loss_buf = nullptr;
        }
        size_t new_cap = count < 65536 ? 65536 : count;
        if (cudaHostAlloc((void**)&pinned_loss_buf, new_cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
            cudaGetLastError();
            pinned_loss_buf = nullptr;
            pinned_loss_cap = 0;
            return nullptr;
        }
        pinned_loss_cap = new_cap;
    }
    cudaMemcpyAsync(pinned_loss_buf, d_loss, count * sizeof(float),
                    cudaMemcpyDeviceToHost, compute_stream);
    cudaEventRecord(loss_ready_event, compute_stream);
    loss_inflight = true;
    return pinned_loss_buf;
}

void CudaContext::wait_loss_ready() {
    if (loss_ready_event) {
        cudaEventSynchronize(loss_ready_event);
    } else if (compute_stream) {
        cudaStreamSynchronize(compute_stream);
    }
    loss_inflight = false;
}

void CudaContext::sync() {
    cudaDeviceSynchronize();
}

void CudaContext::sync_compute() {
    cudaStreamSynchronize(compute_stream);
}

void CudaContext::get_memory_info() {
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        free_memory = free_bytes;
        total_memory = total_bytes;
    }
}

void CudaContext::free_unused() {
    cudaDeviceSynchronize();
    cudaMemPool_t pool = nullptr;
    if (cudaDeviceGetMemPool(&pool, device_id) == cudaSuccess && pool) {
        (void)cudaMemPoolTrimTo(pool, 0);
    }
}

void CudaContext::destroy() {
    if (!initialized && !compute_stream && !cublas_handle && !rmsnorm_bwd_scratch &&
        !pinned_h2d_ring && !pinned_gemm_ptrs_host && !pinned_loss_buf &&
        !pinned_scalars && !pinned_counters && !cublas_workspace) {
        return;
    }
    clear_fp8_algo_cache();

    const bool driver_ok = (cudaPeekAtLastError() != cudaErrorCudartUnloading);

    for (int i = 0; i < kMaxH2DSlots; i++) {
        if (h2d_events[i]) {
            if (driver_ok) cudaEventDestroy(h2d_events[i]);
            h2d_events[i] = nullptr;
        }
        h2d_inflight[i] = false;
    }
    for (int c = 0; c < kGemmRingChunks; c++) {
        if (gemm_chunk_events[c]) {
            if (driver_ok) cudaEventDestroy(gemm_chunk_events[c]);
            gemm_chunk_events[c] = nullptr;
        }
        gemm_chunk_inflight[c] = false;
    }
    if (loss_ready_event) {
        if (driver_ok) cudaEventDestroy(loss_ready_event);
        loss_ready_event = nullptr;
    }
    if (compute_done_event) {
        if (driver_ok) cudaEventDestroy(compute_done_event);
        compute_done_event = nullptr;
    }
    loss_inflight = false;

    if (pinned_h2d_ring) {
        if (driver_ok) cudaFreeHost(pinned_h2d_ring);
        pinned_h2d_ring = nullptr;
    }
    if (pinned_gemm_ptrs_host) {
        if (driver_ok) cudaFreeHost(pinned_gemm_ptrs_host);
        pinned_gemm_ptrs_host = nullptr;
        pinned_gemm_ptrs_dev  = nullptr;
    }
    if (pinned_loss_buf) {
        if (driver_ok) cudaFreeHost(pinned_loss_buf);
        pinned_loss_buf = nullptr;
        pinned_loss_cap = 0;
    }
    if (pinned_scalars) {
        if (driver_ok) cudaFreeHost(pinned_scalars);
        pinned_scalars = nullptr;
    }
    if (pinned_counters) {
        if (driver_ok) cudaFreeHost(pinned_counters);
        pinned_counters = nullptr;
    }

    if (rmsnorm_bwd_scratch) {
        if (driver_ok) cudaFree(rmsnorm_bwd_scratch);
        rmsnorm_bwd_scratch = nullptr;
        rmsnorm_bwd_scratch_floats = 0;
        rmsnorm_bwd_scratch_device = -1;
    }

    if (cublas_handle) {
        if (driver_ok) {
            if (cublas_workspace) cublasSetWorkspace(cublas_handle, nullptr, 0);
            cublasDestroy(cublas_handle);
        }
        cublas_handle = nullptr;
    }
#ifdef USE_FP8
    if (cublaslt_handle) {
        if (driver_ok) cublasLtDestroy(cublaslt_handle);
        cublaslt_handle = nullptr;
    }
    if (fp8_scratch_dev) {
        if (driver_ok) cudaFree(fp8_scratch_dev);
        fp8_scratch_dev = nullptr;
    }
#endif
    if (cublas_workspace) {
        if (driver_ok) cudaFree(cublas_workspace);
        cublas_workspace = nullptr;
        cublas_workspace_bytes = 0;
    }
    if (compute_stream) {
        if (driver_ok) cudaStreamDestroy(compute_stream);
        compute_stream = nullptr;
    }
    initialized = false;
}

CudaContext::~CudaContext() {
    destroy();
}

} // namespace cuda
