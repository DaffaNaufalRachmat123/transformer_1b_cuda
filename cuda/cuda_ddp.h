#pragma once
// =============================================================================
// cuda_ddp.h — NCCL-based Data-Parallel (multi-process, one GPU per process)
//
// Supports two launch modes:
//   1. Multi-process: each process owns one GPU (env RANK/WORLD_SIZE/LOCAL_RANK)
//      Launch via: scripts/launch_ddp.sh
//   2. Single-process fallback: forks internally (simpler for Kaggle notebooks)
//
// After init(), each rank:
//   - Computes forward/backward on its batch slice
//   - AllReduces gradients via NCCL
//   - Runs optimizer locally (weights stay in sync)
//   - Only rank 0 saves checkpoints
// =============================================================================

#ifdef USE_DDP

#include <nccl.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <unistd.h>
#include <sys/wait.h>
#include "cuda_tensor.h"
#include "cuda_ops.h"

namespace cuda {
namespace ddp {

#define DDP_NCCL_CHECK(call) do {                                                \
    ncclResult_t _r = (call);                                                    \
    if (_r != ncclSuccess) {                                                     \
        fprintf(stderr, "[FATAL][DDP] %s failed (rank=%d): %s\n",                \
                #call, ::cuda::ddp::state().rank, ncclGetErrorString(_r));       \
        std::abort();                                                            \
    }                                                                            \
} while (0)

#define DDP_CUDA_CHECK(call) do {                                                \
    cudaError_t _e = (call);                                                     \
    if (_e != cudaSuccess) {                                                     \
        fprintf(stderr, "[FATAL][DDP] %s failed (rank=%d): %s\n",                \
                #call, ::cuda::ddp::state().rank, cudaGetErrorString(_e));       \
        std::abort();                                                            \
    }                                                                            \
} while (0)

// ─── Global DDP state ──────────────────────────────────────────────────────
struct DDPState {
    int world_size = 1;
    int rank = 0;
    int local_rank = 0;
    ncclComm_t comm = nullptr;
    cudaStream_t nccl_stream = nullptr;
    cudaEvent_t compute_to_nccl_event = nullptr;
    cudaEvent_t reduced = nullptr;
    float* scalar_dbuf = nullptr;
    float* scalar_hbuf = nullptr;
    uint64_t* u64_dbuf = nullptr;
    uint64_t* u64_hbuf = nullptr;
    bool initialized = false;
    bool is_forked = false;              // true if we forked internally
    pid_t root_pid = -1;                 // parent PID captured before fork()
    std::vector<pid_t> child_pids;       // all forked children (rank 1..world_size-1)
    std::string id_file_path;
};

inline DDPState& state() {
    static DDPState s;
    return s;
}

inline int rank() { return state().rank; }
inline int world_size() { return state().world_size; }
inline bool is_main() { return state().rank == 0; }

// ─── Resolve unique per-session NCCL uniqueId exchange path ────────────────
inline std::string resolve_nccl_id_file() {
    auto& s = state();
    if (!s.id_file_path.empty()) return s.id_file_path;
    if (const char* env_file = getenv("NCCL_ID_FILE"); env_file && env_file[0] != '\0') {
        s.id_file_path = env_file;
    } else if (const char* port = getenv("MASTER_PORT"); port && port[0] != '\0') {
        s.id_file_path = std::string("/tmp/nccl_id_t1b_port_") + port;
    } else {
        pid_t anchor = (s.root_pid > 0) ? s.root_pid : getpid();
        s.id_file_path = "/tmp/nccl_id_t1b_pid_" + std::to_string((long long)anchor);
    }
    return s.id_file_path;
}

// ─── Wait for compute_stream before launching collectives on nccl_stream ───
inline void wait_compute_on_nccl_stream() {
    auto& s = state();
    if (s.compute_to_nccl_event && ::cuda::ctx.compute_stream && s.nccl_stream) {
        DDP_CUDA_CHECK(cudaEventRecord(s.compute_to_nccl_event, ::cuda::ctx.compute_stream));
        DDP_CUDA_CHECK(cudaStreamWaitEvent(s.nccl_stream, s.compute_to_nccl_event, 0));
    }
}

// ─── Initialize from environment (multi-process mode) ──────────────────────
// Expects: RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT
// Set by launch_ddp.sh or mpirun
inline bool init_from_env() {
    auto& s = state();
    const char* rank_str = getenv("RANK");
    const char* world_str = getenv("WORLD_SIZE");
    const char* local_str = getenv("LOCAL_RANK");

    if (!rank_str || !world_str) return false;

    s.rank = atoi(rank_str);
    s.world_size = atoi(world_str);
    s.local_rank = local_str ? atoi(local_str) : s.rank;
    if (s.world_size < 1 || s.rank < 0 || s.rank >= s.world_size || s.local_rank < 0) {
        fprintf(stderr, "[DDP] Invalid env RANK=%d WORLD_SIZE=%d LOCAL_RANK=%d\n",
                s.rank, s.world_size, s.local_rank);
        std::abort();
    }
    return true;
}

// ─── Initialize DDP rank/world (MUST be called BEFORE any CUDA call) ───────
inline bool init(int num_gpus) {
    auto& s = state();
    if (s.initialized) return true;

    s.root_pid = getpid();

    // ── STEP 1: establish rank/world WITHOUT touching CUDA ──────────────────
    // CUDA does NOT survive fork(), so the fork must happen before any CUDA
    // call. This function must be invoked BEFORE cuda::ctx.init().
    if (!init_from_env()) {
        if (num_gpus >= 2) {
            s.world_size = num_gpus;
            s.is_forked = true;
            s.child_pids.clear();
            for (int r = 1; r < num_gpus; ++r) {
                pid_t pid = fork();
                if (pid < 0) {
                    fprintf(stderr, "[DDP] fork() failed for rank %d/%d\n", r, num_gpus);
                    for (pid_t c : s.child_pids) {
                        int st = 0;
                        waitpid(c, &st, 0);
                    }
                    s.child_pids.clear();
                    return false;
                }
                if (pid == 0) {
                    s.rank = r;
                    s.local_rank = r;
                    s.child_pids.clear();
                    return true;
                }
                s.child_pids.push_back(pid);
            }
            s.rank = 0;
            s.local_rank = 0;
        } else {
            s.rank = 0;
            s.local_rank = 0;
            s.world_size = 1;
        }
    }
    return true;  // NCCL comm is created later in init_nccl()
}

// ─── local device id for this rank (call before ctx.init) ──────────────────
inline int device_for_rank() {
    auto& s = state();
    int device_count = 0;
    cudaError_t err = cudaGetDeviceCount(&device_count);
    if (err != cudaSuccess || device_count <= 0) {
        fprintf(stderr, "[FATAL][DDP] cudaGetDeviceCount failed (count=%d): %s\n",
                device_count, cudaGetErrorString(err));
        std::abort();
    }
    // If CUDA_VISIBLE_DEVICES pins a single GPU per process, device 0 is correct.
    if (device_count == 1) return 0;
    if (s.local_rank < 0 || s.local_rank >= device_count) {
        fprintf(stderr, "[FATAL][DDP] local_rank=%d out of range for %d visible GPU(s)\n",
                s.local_rank, device_count);
        std::abort();
    }
    return s.local_rank;
}

// ─── STEP 2: create the NCCL communicator (call AFTER cuda::ctx.init) ───────
inline bool init_nccl() {
    auto& s = state();
    if (s.initialized) return true;

    // ── Atomic exchange of ncclUniqueId via per-session file in every mode ──
    const std::string id_file = resolve_nccl_id_file();
    ncclUniqueId nccl_id;
    memset(&nccl_id, 0, sizeof(nccl_id));
    if (s.world_size > 1) {
        if (s.rank == 0) {
            ncclResult_t ures = ncclGetUniqueId(&nccl_id);
            if (ures != ncclSuccess) {
                fprintf(stderr, "[DDP] ncclGetUniqueId failed: %s\n", ncclGetErrorString(ures));
                return false;
            }
            const std::string tmp_file = id_file + ".tmp." + std::to_string((long long)getpid());
            FILE* f = fopen(tmp_file.c_str(), "wb");
            if (!f) {
                fprintf(stderr, "[DDP] rank 0: cannot write %s\n", tmp_file.c_str());
                return false;
            }
            bool wrote = (fwrite(&nccl_id, sizeof(nccl_id), 1, f) == 1) && (fflush(f) == 0);
            fclose(f);
            if (!wrote || rename(tmp_file.c_str(), id_file.c_str()) != 0) {
                unlink(tmp_file.c_str());
                fprintf(stderr, "[DDP] rank 0: atomic publish %s failed\n", id_file.c_str());
                return false;
            }
        } else {
            bool got = false;
            for (int spin = 0; spin < 2000 && !got; ++spin) {  // ~20 s max
                FILE* f = fopen(id_file.c_str(), "rb");
                if (f) {
                    got = (fread(&nccl_id, sizeof(nccl_id), 1, f) == 1);
                    fclose(f);
                }
                if (!got) usleep(10000);
            }
            if (!got) {
                fprintf(stderr, "[DDP] rank %d: NCCL id file %s never appeared "
                                "(rank 0 mati?)\n", s.rank, id_file.c_str());
                return false;
            }
        }
    } else if (s.rank == 0) {
        ncclResult_t ures = ncclGetUniqueId(&nccl_id);
        if (ures != ncclSuccess) {
            fprintf(stderr, "[DDP] ncclGetUniqueId failed: %s\n", ncclGetErrorString(ures));
            return false;
        }
    }

    ncclResult_t res = ncclCommInitRank(&s.comm, s.world_size, nccl_id, s.rank);
    if (res != ncclSuccess) {
        fprintf(stderr, "[DDP] ncclCommInitRank failed (rank=%d): %s\n",
                s.rank, ncclGetErrorString(res));
        if (s.rank == 0 && s.world_size > 1) unlink(id_file.c_str());
        return false;
    }

    // ncclCommInitRank is collective across all ranks: once it succeeds on rank 0,
    // all ranks have already read id_file, so unlink immediately to prevent stale files.
    if (s.rank == 0 && s.world_size > 1) {
        unlink(id_file.c_str());
    }

    DDP_CUDA_CHECK(cudaStreamCreate(&s.nccl_stream));
    DDP_CUDA_CHECK(cudaEventCreateWithFlags(&s.compute_to_nccl_event, cudaEventDisableTiming));
    DDP_CUDA_CHECK(cudaEventCreateWithFlags(&s.reduced, cudaEventDisableTiming));
    DDP_CUDA_CHECK(cudaMalloc((void**)&s.scalar_dbuf, sizeof(float)));
    DDP_CUDA_CHECK(cudaMallocHost((void**)&s.scalar_hbuf, sizeof(float)));
    DDP_CUDA_CHECK(cudaMalloc((void**)&s.u64_dbuf, sizeof(uint64_t)));
    DDP_CUDA_CHECK(cudaMallocHost((void**)&s.u64_hbuf, sizeof(uint64_t)));

    s.initialized = true;
    printf("[DDP] Rank %d/%d on GPU %d — NCCL ready\n", s.rank, s.world_size, s.local_rank);
    return true;
}

// ─── Shutdown ──────────────────────────────────────────────────────────────
inline void shutdown() {
    auto& s = state();
    if (!s.initialized) return;

    const bool driver_ok = (cudaPeekAtLastError() != cudaErrorCudartUnloading);
    if (s.comm) {
        if (driver_ok) ncclCommDestroy(s.comm);
        s.comm = nullptr;
    }
    if (s.compute_to_nccl_event) {
        if (driver_ok) cudaEventDestroy(s.compute_to_nccl_event);
        s.compute_to_nccl_event = nullptr;
    }
    if (s.reduced) {
        if (driver_ok) cudaEventDestroy(s.reduced);
        s.reduced = nullptr;
    }
    if (s.scalar_dbuf) {
        if (driver_ok) cudaFree(s.scalar_dbuf);
        s.scalar_dbuf = nullptr;
    }
    if (s.scalar_hbuf) {
        if (driver_ok) cudaFreeHost(s.scalar_hbuf);
        s.scalar_hbuf = nullptr;
    }
    if (s.u64_dbuf) {
        if (driver_ok) cudaFree(s.u64_dbuf);
        s.u64_dbuf = nullptr;
    }
    if (s.u64_hbuf) {
        if (driver_ok) cudaFreeHost(s.u64_hbuf);
        s.u64_hbuf = nullptr;
    }
    if (s.nccl_stream) {
        if (driver_ok) cudaStreamDestroy(s.nccl_stream);
        s.nccl_stream = nullptr;
    }

    // Clean up exchange file in ALL modes (forked or multi-process) on rank 0
    if (s.rank == 0 && !s.id_file_path.empty()) {
        unlink(s.id_file_path.c_str());
    }

    // If we forked, parent waits for ALL children
    if (s.is_forked && s.rank == 0) {
        for (pid_t c : s.child_pids) {
            if (c > 0) {
                int wstatus = 0;
                waitpid(c, &wstatus, 0);
            }
        }
        s.child_pids.clear();
    }

    // Child exits after shutdown
    if (s.is_forked && s.rank != 0) {
        _exit(0);
    }

    s.initialized = false;
}

// ─── AllReduce active precision (BF16 or FP16, in-place SUM) on NCCL stream ─
inline void allreduce_act(void* data, size_t count) {
    auto& s = state();
    wait_compute_on_nccl_stream();
    DDP_NCCL_CHECK(ncclAllReduce(data, data, count, ACT_NCCL_DTYPE, ncclSum,
                                 s.comm, s.nccl_stream));
}

// Legacy alias kept for call-site compatibility (uses ACT_NCCL_DTYPE: BF16 or FP16)
inline void allreduce_fp16(void* data, size_t count) {
    allreduce_act(data, count);
}

// ─── AllReduce FP32 (in-place, SUM) ───────────────────────────────────────
inline void allreduce_fp32(void* data, size_t count) {
    auto& s = state();
    wait_compute_on_nccl_stream();
    DDP_NCCL_CHECK(ncclAllReduce(data, data, count, ncclFloat, ncclSum,
                                 s.comm, s.nccl_stream));
}

// ─── AllReduce all gradients (grouped for bandwidth) ───────────────────────
inline void allreduce_grads(std::vector<CudaTensor*>& grad_tensors) {
    auto& s = state();
    wait_compute_on_nccl_stream();
    DDP_NCCL_CHECK(ncclGroupStart());
    for (auto* g : grad_tensors) {
        if (!g || !g->data || g->numel() == 0) continue;
        ncclDataType_t dtype = (g->dtype == DType::BF16) ? ncclBfloat16
                             : (g->dtype == DType::FP16) ? ncclFloat16
                             : ncclFloat;
        DDP_NCCL_CHECK(ncclAllReduce(g->data, g->data, g->numel(), dtype, ncclSum,
                                     s.comm, s.nccl_stream));
    }
    DDP_NCCL_CHECK(ncclGroupEnd());
}

// ─── Synchronize NCCL stream ──────────────────────────────────────────────
inline void sync() {
    DDP_CUDA_CHECK(cudaStreamSynchronize(state().nccl_stream));
}

// ─── PLAN_05 Package D: Event-ordered compute -> NCCL -> compute handoff ──
// Replaces host-wide sync_compute() + ddp::sync() ONLY when all events and
// streams are initialized; falls back to the synchronized path otherwise.
// All subsequent consumers (average_grad, grad_norm, optimizer) MUST run on
// cuda::ctx.compute_stream.
inline void reduce_then_wait(std::vector<CudaTensor*>& grads) {
    auto& s = state();
    if (!s.initialized || !s.comm || !s.nccl_stream) {
        if (s.world_size > 1) {
            fprintf(stderr, "[ERR][DDP] reduce_then_wait called with uninitialized NCCL comm/stream\n");
            std::abort();
        }
        return;
    }
    if (!s.compute_to_nccl_event || !s.reduced || !::cuda::ctx.compute_stream) {
        ::cuda::sync_compute();
        allreduce_grads(grads);
        sync();
        return;
    }
    allreduce_grads(grads);
    DDP_CUDA_CHECK(cudaEventRecord(s.reduced, s.nccl_stream));
    DDP_CUDA_CHECK(cudaStreamWaitEvent(::cuda::ctx.compute_stream, s.reduced, 0));
}

// ─── AllReduce one scalar with MAX, for decisions that must match on every rank ─
inline float allreduce_scalar_max(float v) {
    auto& s = state();
    *s.scalar_hbuf = v;
    DDP_CUDA_CHECK(cudaMemcpyAsync(s.scalar_dbuf, s.scalar_hbuf, sizeof(float),
                                   cudaMemcpyHostToDevice, s.nccl_stream));
    DDP_NCCL_CHECK(ncclAllReduce(s.scalar_dbuf, s.scalar_dbuf, 1, ncclFloat, ncclMax,
                                 s.comm, s.nccl_stream));
    DDP_CUDA_CHECK(cudaMemcpyAsync(s.scalar_hbuf, s.scalar_dbuf, sizeof(float),
                                   cudaMemcpyDeviceToHost, s.nccl_stream));
    DDP_CUDA_CHECK(cudaStreamSynchronize(s.nccl_stream));
    return *s.scalar_hbuf;
}

// ─── AllReduce one uint64_t scalar with SUM (exact 64-bit CLKT counters > 2^24) ─
inline uint64_t allreduce_u64_sum(uint64_t v) {
    auto& s = state();
    if (!s.initialized || s.world_size <= 1) return v;
    *s.u64_hbuf = v;
    DDP_CUDA_CHECK(cudaMemcpyAsync(s.u64_dbuf, s.u64_hbuf, sizeof(uint64_t),
                                   cudaMemcpyHostToDevice, s.nccl_stream));
    DDP_NCCL_CHECK(ncclAllReduce(s.u64_dbuf, s.u64_dbuf, 1, ncclUint64, ncclSum,
                                 s.comm, s.nccl_stream));
    DDP_CUDA_CHECK(cudaMemcpyAsync(s.u64_hbuf, s.u64_dbuf, sizeof(uint64_t),
                                   cudaMemcpyDeviceToHost, s.nccl_stream));
    DDP_CUDA_CHECK(cudaStreamSynchronize(s.nccl_stream));
    return *s.u64_hbuf;
}

// ─── AllReduce one scalar with SUM (e.g. exact active token counts across ranks) ─
inline float allreduce_scalar_sum(float v) {
    auto& s = state();
    *s.scalar_hbuf = v;
    DDP_CUDA_CHECK(cudaMemcpyAsync(s.scalar_dbuf, s.scalar_hbuf, sizeof(float),
                                   cudaMemcpyHostToDevice, s.nccl_stream));
    DDP_NCCL_CHECK(ncclAllReduce(s.scalar_dbuf, s.scalar_dbuf, 1, ncclFloat, ncclSum,
                                 s.comm, s.nccl_stream));
    DDP_CUDA_CHECK(cudaMemcpyAsync(s.scalar_hbuf, s.scalar_dbuf, sizeof(float),
                                   cudaMemcpyDeviceToHost, s.nccl_stream));
    DDP_CUDA_CHECK(cudaStreamSynchronize(s.nccl_stream));
    return *s.scalar_hbuf;
}

// ─── Scale gradient buffer by 1/world_size (average after SUM) ────────────
inline void average_grad(CudaTensor& grad) {
    if (grad.numel() == 0 || !grad.data) return;
    float scale = 1.0f / (float)state().world_size;
    if (grad.dtype == DType::F32) {
        ::cuda::scale_f32(grad, scale);
    } else if (grad.dtype == ::cuda::kActDType) {
        ::cuda::scale_fp16(grad, scale);
    } else {
        fprintf(stderr, "[FATAL][DDP] average_grad unsupported dtype %s\n",
                dtype_name(grad.dtype));
        std::abort();
    }
}

// ─── Broadcast tensor from rank 0 ─────────────────────────────────────────
inline void broadcast(void* data, size_t count, ncclDataType_t dtype) {
    auto& s = state();
    wait_compute_on_nccl_stream();
    DDP_NCCL_CHECK(ncclBroadcast(data, data, count, dtype, 0, s.comm, s.nccl_stream));
}

} // namespace ddp
} // namespace cuda

#endif // USE_DDP
