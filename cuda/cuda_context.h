#pragma once
// =============================================================================
// cuda_context.h — CUDA device initialization, streams, handles, workspaces,
//                  and pinned async H2D/D2H staging buffers
// =============================================================================

#include <cuda_runtime.h>
#include <cublas_v2.h>
#ifdef USE_FP8
#include <cublasLt.h>
#endif
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace cuda {

// Clears cached cuBLASLt FP8 heuristic entries (defined in cuda_fp8.cu)
void clear_fp8_algo_cache();

struct CudaContext {
    static constexpr int    kH2DSlots       = 8;
    static constexpr int    kMaxH2DSlots    = 32;
    static constexpr size_t kH2DSlotBytes   = 256 * 1024; // 256 KiB/slot (2 MiB ring)
    static constexpr int    kGemmBatchSlots = 2048;       // 2048 slots * 16 void* = 256 KiB
    static constexpr int    kGemmSlotPtrs   = 16;
    static constexpr int    kGemmRingChunks = 16;         // 16 chunks * 128 slots = 2048
    static constexpr int    kGemmChunkSlots = kGemmBatchSlots / kGemmRingChunks;

    int              device_id       = 0;
    cudaStream_t     compute_stream  = nullptr;
    cublasHandle_t   cublas_handle   = nullptr;
#ifdef USE_FP8
    cublasLtHandle_t cublaslt_handle = nullptr;
    // Persistent 4-float device scratch for FP8 dynamic absmax/dequant scales:
    //   [0]=amax_a_lt, [1]=amax_b_lt, [2]=dequant_scale_a_lt, [3]=dequant_scale_b_lt
    float*           fp8_scratch_dev = nullptr;
#endif

    // Hardware topology & capability flags (populated in init())
    size_t total_memory               = 0;
    size_t free_memory                = 0;
    int    compute_cap_major          = 0;
    int    compute_cap_minor          = 0;
    int    sm_count                   = 0;
    size_t shared_mem_per_sm          = 0;
    size_t shared_mem_per_block_optin = 0;
    size_t l2_cache_bytes             = 0;
    bool   supports_bf16              = false;
    bool   supports_fp8               = false;
    bool   supports_cp_async          = false;
    char   device_name[256]           = {0};

    // Persistent cuBLAS workspace (32–64 MiB for split-K / persistent TensorOp)
    void*  cublas_workspace       = nullptr;
    size_t cublas_workspace_bytes = 0;

    // Persistent FP32 partial-reduction workspace for deterministic 2-stage RMSNorm bwd
    float* rmsnorm_bwd_scratch        = nullptr;
    size_t rmsnorm_bwd_scratch_floats = 0;
    int    rmsnorm_bwd_scratch_device = -1;

    // Pinned host staging ring for non-blocking H2D batch uploads on compute_stream
    void*       pinned_h2d_ring            = nullptr;
    cudaEvent_t h2d_events[kMaxH2DSlots]   = {};
    bool        h2d_inflight[kMaxH2DSlots] = {};
    uint64_t    h2d_cursor                 = 0;

    // PLAN_05 Package B: separately switchable H2D staging configuration (all default to baseline)
    bool        h2d_split_oversize         = false;
    size_t      h2d_slot_bytes             = kH2DSlotBytes;
    int         h2d_num_slots              = kH2DSlots;
    bool        h2d_disable_pinned         = false;

    // PLAN_05 Package B: H2D diagnostic counters (confirm oversize fallback & wrap waits)
    uint64_t    h2d_calls                  = 0;
    uint64_t    h2d_bytes                  = 0;
    uint64_t    h2d_oversize_calls         = 0;
    uint64_t    h2d_sync_fallbacks         = 0;
    uint64_t    h2d_split_chunks           = 0;
    uint64_t    h2d_slot_waits             = 0;

    // Zero-copy mapped pointer ring for cublasGemmBatchedEx with wraparound chunk fences
    void**      pinned_gemm_ptrs_host             = nullptr;
    void**      pinned_gemm_ptrs_dev              = nullptr;
    cudaEvent_t gemm_chunk_events[kGemmRingChunks]   = {};
    bool        gemm_chunk_inflight[kGemmRingChunks] = {};
    uint64_t    gemm_ptr_cursor                   = 0;

    // Pinned host staging + events for async D2H loss/norm/overflow readback
    float*        pinned_loss_buf     = nullptr;
    size_t        pinned_loss_cap     = 0;
    bool          loss_inflight       = false;
    float*        pinned_scalars      = nullptr; // [16] floats (e.g. grad norm^2)
    unsigned int* pinned_counters     = nullptr; // [16] uints  (e.g. nan/inf counts)
    cudaEvent_t   loss_ready_event    = nullptr;
    cudaEvent_t   compute_done_event  = nullptr;

    bool initialized = false;

    void   init(int device = 0);
    void   destroy();
    void   sync();
    void   sync_compute();
    void   get_memory_info();
    void   free_unused();

    // Returns persistent device FP32 scratch of at least `needed_floats` elements.
    // Works both after init() and in standalone unit tests (e.g. grad_check).
    float* get_rmsnorm_bwd_scratch(size_t needed_floats);

    // Enqueues a race-free async H2D copy via the pinned ring onto compute_stream.
    void   copy_h2d_async(void* dst_dev, const void* src_host, size_t nbytes);

    // Configure (or reconfigure after draining compute_stream) H2D staging ring behavior.
    void   configure_h2d(bool split_oversize, size_t slot_bytes = kH2DSlotBytes,
                         int num_slots = kH2DSlots, bool disable_pinned = false);
    void   reset_h2d_stats();
    void   print_h2d_stats() const;

    // Acquires/releases a zero-copy batched GEMM pointer slot with wraparound GPU sync.
    size_t acquire_gemm_ptr_slot();
    void   release_gemm_ptr_slot(size_t slot);

    // Enqueues async D2H copy of per-token losses onto compute_stream & records loss_ready_event.
    float* stage_loss_d2h_async(const float* d_loss, size_t count);
    void   wait_loss_ready();

    ~CudaContext();

private:
    void   copy_h2d_async_slot(void* dst_dev, const void* src_host, size_t nbytes);
};

extern CudaContext ctx;

inline void sync()              { ctx.sync(); }
inline void sync_compute()      { cudaStreamSynchronize(ctx.compute_stream); }
inline size_t memory_free()     { ctx.get_memory_info(); return ctx.free_memory; }
inline size_t memory_total()    { return ctx.total_memory; }
inline size_t memory_used()     { ctx.get_memory_info(); return ctx.total_memory - ctx.free_memory; }

} // namespace cuda
