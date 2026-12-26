#include "cuda_context.h"
#include "cuda_allocator.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace cuda {

CudaContext ctx;
CudaArena arena;

void CudaContext::init(int device) {
    if (initialized) return;

    device_id = device;
    cudaSetDevice(device_id);

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, device_id);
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

    cudaStreamCreate(&compute_stream);
    cudaStreamCreate(&copy_stream);
    cudaStreamCreate(&loss_stream);

    cublasCreate(&cublas_handle);
    cublasSetStream(cublas_handle, compute_stream);
    cublasSetMathMode(cublas_handle, CUBLAS_TENSOR_OP_MATH);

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
                cudaMemset(fp8_scratch_dev, 0, 4 * sizeof(float));
                printf("[CUDA] cuBLASLt FP8 ready (sm_%d%d, shared %.0f MB workspace)\n",
                       compute_cap_major, compute_cap_minor,
                       cublas_workspace_bytes / (1024.0 * 1024.0));
            }
        }
    }
#endif

    cudnnCreate(&cudnn_handle);
    cudnnSetStream(cudnn_handle, compute_stream);

    // Pre-allocate deterministic RMSNorm backward partial buffer: 256 blocks * 4096 floats (4 MiB)
    (void)get_rmsnorm_bwd_scratch(256ULL * 4096ULL);

    // Allocate 8-slot pinned H2D ring buffer + per-slot completion events
    if (cudaHostAlloc(&pinned_h2d_ring, kH2DSlots * kH2DSlotBytes, cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_h2d_ring = nullptr;
    }
    for (int i = 0; i < kH2DSlots; i++) {
        cudaEventCreateWithFlags(&h2d_events[i], cudaEventDisableTiming);
        h2d_inflight[i] = false;
    }
    h2d_cursor = 0;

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
    gemm_ptr_cursor = 0;

    // Allocate pinned D2H staging buffers for async per-token loss, grad norm, and NaN/Inf counters
    pinned_loss_cap = 65536; // covers up to B*S = 65536 tokens (256 KiB); grows on demand if needed
    if (cudaHostAlloc((void**)&pinned_loss_buf, pinned_loss_cap * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_loss_buf = nullptr;
        pinned_loss_cap = 0;
    }
    if (cudaHostAlloc((void**)&pinned_scalars, 16 * sizeof(float), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_scalars = nullptr;
    }
    if (cudaHostAlloc((void**)&pinned_counters, 16 * sizeof(unsigned int), cudaHostAllocDefault) != cudaSuccess) {
        cudaGetLastError();
        pinned_counters = nullptr;
    }
    cudaEventCreateWithFlags(&loss_ready_event,   cudaEventDisableTiming);
    cudaEventCreateWithFlags(&compute_done_event, cudaEventDisableTiming);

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
        cudaFree(rmsnorm_bwd_scratch);
        rmsnorm_bwd_scratch = nullptr;
        rmsnorm_bwd_scratch_floats = 0;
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

void CudaContext::copy_h2d_async(void* dst_dev, const void* src_host, size_t nbytes) {
    if (nbytes == 0) return;
    if (!initialized || !compute_stream || !pinned_h2d_ring || nbytes > kH2DSlotBytes) {
        cudaMemcpy(dst_dev, src_host, nbytes, cudaMemcpyHostToDevice);
        return;
    }
    int slot = (int)(h2d_cursor++ % (uint64_t)kH2DSlots);
    if (h2d_inflight[slot]) {
        cudaEventSynchronize(h2d_events[slot]);
        h2d_inflight[slot] = false;
    }
    void* stage_ptr = (char*)pinned_h2d_ring + (size_t)slot * kH2DSlotBytes;
    std::memcpy(stage_ptr, src_host, nbytes);
    cudaMemcpyAsync(dst_dev, stage_ptr, nbytes, cudaMemcpyHostToDevice, compute_stream);
    cudaEventRecord(h2d_events[slot], compute_stream);
    h2d_inflight[slot] = true;
}

float* CudaContext::stage_loss_d2h_async(const float* d_loss, size_t count) {
    if (count == 0) return pinned_loss_buf;
    if (!initialized || !compute_stream) return nullptr;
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
    return pinned_loss_buf;
}

void CudaContext::wait_loss_ready() {
    if (loss_ready_event) {
        cudaEventSynchronize(loss_ready_event);
    } else if (compute_stream) {
        cudaStreamSynchronize(compute_stream);
    }
}

void CudaContext::sync() {
    cudaDeviceSynchronize();
}

void CudaContext::sync_compute() {
    cudaStreamSynchronize(compute_stream);
}

void CudaContext::sync_copy() {
    cudaStreamSynchronize(copy_stream);
}

void CudaContext::get_memory_info() {
    size_t free_bytes = 0, total_bytes = 0;
    cudaMemGetInfo(&free_bytes, &total_bytes);
    free_memory = free_bytes;
    total_memory = total_bytes;
}

void CudaContext::free_unused() {
    cudaDeviceSynchronize();
    cudaMemPool_t pool;
    cudaDeviceGetMemPool(&pool, device_id);
    cudaMemPoolTrimTo(pool, 0);
}

void CudaContext::destroy() {
    for (int i = 0; i < kH2DSlots; i++) {
        if (h2d_events[i]) { cudaEventDestroy(h2d_events[i]); h2d_events[i] = nullptr; }
        h2d_inflight[i] = false;
    }
    if (loss_ready_event)   { cudaEventDestroy(loss_ready_event);   loss_ready_event = nullptr; }
    if (compute_done_event) { cudaEventDestroy(compute_done_event); compute_done_event = nullptr; }

    if (pinned_h2d_ring) { cudaFreeHost(pinned_h2d_ring); pinned_h2d_ring = nullptr; }
    if (pinned_gemm_ptrs_host) {
        cudaFreeHost(pinned_gemm_ptrs_host);
        pinned_gemm_ptrs_host = nullptr;
        pinned_gemm_ptrs_dev  = nullptr;
    }
    if (pinned_loss_buf) { cudaFreeHost(pinned_loss_buf); pinned_loss_buf = nullptr; pinned_loss_cap = 0; }
    if (pinned_scalars)  { cudaFreeHost(pinned_scalars);  pinned_scalars = nullptr; }
    if (pinned_counters) { cudaFreeHost(pinned_counters); pinned_counters = nullptr; }

    if (rmsnorm_bwd_scratch) {
        cudaFree(rmsnorm_bwd_scratch);
        rmsnorm_bwd_scratch = nullptr;
        rmsnorm_bwd_scratch_floats = 0;
        rmsnorm_bwd_scratch_device = -1;
    }

    if (cublas_handle) {
        if (cublas_workspace) cublasSetWorkspace(cublas_handle, nullptr, 0);
        cublasDestroy(cublas_handle);
        cublas_handle = nullptr;
    }
#ifdef USE_FP8
    if (cublaslt_handle) {
        cublasLtDestroy(cublaslt_handle);
        cublaslt_handle = nullptr;
    }
    if (fp8_scratch_dev) {
        cudaFree(fp8_scratch_dev);
        fp8_scratch_dev = nullptr;
    }
#endif
    if (cublas_workspace) {
        cudaFree(cublas_workspace);
        cublas_workspace = nullptr;
        cublas_workspace_bytes = 0;
    }
    if (cudnn_handle)   { cudnnDestroy(cudnn_handle);       cudnn_handle = nullptr; }
    if (compute_stream) { cudaStreamDestroy(compute_stream); compute_stream = nullptr; }
    if (copy_stream)    { cudaStreamDestroy(copy_stream);    copy_stream = nullptr; }
    if (loss_stream)    { cudaStreamDestroy(loss_stream);    loss_stream = nullptr; }
    initialized = false;
}

CudaContext::~CudaContext() {
    destroy();
}

} // namespace cuda
