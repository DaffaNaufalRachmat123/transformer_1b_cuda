#include "cuda_monitor.h"
#include <atomic>
#include <chrono>
#include <cstdio>

// NVML is optional: if USE_NVML is not defined (library not found at configure
// time), we compile fallback implementations using cudaMemGetInfo + cached nvidia-smi.
#ifdef USE_NVML
#include <nvml.h>
#else
#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>
#endif

namespace cuda {

namespace {
constexpr int kMaxMonitoredDevices = 16;
std::atomic<size_t> g_peak_mem[kMaxMonitoredDevices];

size_t update_peak_mem(int device, size_t used) {
    if (device < 0 || device >= kMaxMonitoredDevices) return used;
    size_t cur = g_peak_mem[device].load(std::memory_order_relaxed);
    while (used > cur &&
           !g_peak_mem[device].compare_exchange_weak(cur, used, std::memory_order_relaxed)) {
    }
    return (used > cur) ? used : cur;
}
} // anonymous namespace

#ifdef USE_NVML

static bool nvml_ok = false;

void nvml_init() {
    nvmlReturn_t r = nvmlInit();
    if (r != NVML_SUCCESS) {
        printf("[NVML] Failed to init (code %d) — GPU monitoring unavailable\n", r);
        nvml_ok = false;
        return;
    }
    nvml_ok = true;

    unsigned int count = 0;
    nvmlDeviceGetCount(&count);
    printf("[NVML] %u GPU(s) detected\n", count);
}

void nvml_shutdown() {
    if (nvml_ok) {
        nvmlShutdown();
        nvml_ok = false;
    }
}

GpuStats get_gpu_stats(int device) {
    GpuStats s = {};
    if (!nvml_ok) return s;

    nvmlDevice_t dev;
    if (nvmlDeviceGetHandleByIndex(device, &dev) != NVML_SUCCESS) return s;

    nvmlUtilization_t util;
    if (nvmlDeviceGetUtilizationRates(dev, &util) == NVML_SUCCESS) {
        s.gpu_util_pct = util.gpu;
        s.mem_util_pct = util.memory;
    }

    nvmlMemory_t mem{};
    if (nvmlDeviceGetMemoryInfo(dev, &mem) == NVML_SUCCESS) {
        s.mem_used_bytes  = mem.used;
        s.mem_total_bytes = mem.total;
        s.mem_peak_bytes  = update_peak_mem(device, mem.used);
    }

    unsigned int temp = 0, power = 0;
    if (nvmlDeviceGetTemperature(dev, NVML_TEMPERATURE_GPU, &temp) == NVML_SUCCESS) {
        s.temperature_c = (int)temp;
    }
    if (nvmlDeviceGetPowerUsage(dev, &power) == NVML_SUCCESS) {
        s.power_w = (int)(power / 1000);
    }

    return s;
}

size_t get_active_memory(int device) {
    if (!nvml_ok) return 0;
    nvmlDevice_t dev;
    if (nvmlDeviceGetHandleByIndex(device, &dev) != NVML_SUCCESS) return 0;
    nvmlMemory_t mem{};
    if (nvmlDeviceGetMemoryInfo(dev, &mem) != NVML_SUCCESS) return 0;
    (void)update_peak_mem(device, mem.used);
    return mem.used;
}

size_t get_peak_memory(int device) {
    size_t cur = get_active_memory(device);
    return update_peak_mem(device, cur);
}

float get_gpu_utilization(int device) {
    GpuStats s = get_gpu_stats(device);
    return (float)s.gpu_util_pct;
}

#else // !USE_NVML — fallbacks using cudaMemGetInfo + TTL-cached nvidia-smi

static void query_cuda_mem_info(int device, size_t& used, size_t& total) {
    used = 0;
    total = 0;
    int prev_dev = 0;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) return;
    if (device != prev_dev && cudaSetDevice(device) != cudaSuccess) return;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        total = total_b;
        used  = (total_b > free_b) ? (total_b - free_b) : 0;
    }
    if (device != prev_dev) cudaSetDevice(prev_dev);
}

static int query_nvidia_smi_util(int device) {
    struct UtilCache {
        int val = 0;
        bool valid = false;
        std::chrono::steady_clock::time_point ts{};
    };
    static UtilCache cache[kMaxMonitoredDevices];

    auto now = std::chrono::steady_clock::now();
    if (device >= 0 && device < kMaxMonitoredDevices && cache[device].valid) {
        auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - cache[device].ts).count();
        if (age_ms < 1500) {
            return cache[device].val;
        }
    }

    char cmd[128];
    snprintf(cmd, sizeof(cmd),
        "nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i %d 2>/dev/null",
        device);
    int util = 0;
#ifdef _WIN32
    FILE* p = _popen(cmd, "r");
#else
    FILE* p = popen(cmd, "r");
#endif
    if (p) {
        char buf[32] = {0};
        if (fgets(buf, sizeof(buf), p)) {
            util = atoi(buf);
        }
#ifdef _WIN32
        _pclose(p);
#else
        pclose(p);
#endif
    }
    if (device >= 0 && device < kMaxMonitoredDevices) {
        cache[device].val   = util;
        cache[device].valid = true;
        cache[device].ts    = now;
    }
    return util;
}

void nvml_init() {
    printf("[NVML] disabled — using cudaMemGetInfo + nvidia-smi fallback\n");
}
void nvml_shutdown() {}

GpuStats get_gpu_stats(int device) {
    GpuStats s = {};
    size_t used_b = 0, total_b = 0;
    query_cuda_mem_info(device, used_b, total_b);
    s.mem_total_bytes = total_b;
    s.mem_used_bytes  = used_b;
    s.mem_peak_bytes  = update_peak_mem(device, used_b);
    s.mem_util_pct    = total_b > 0 ? (int)(100 * used_b / total_b) : 0;
    s.gpu_util_pct    = query_nvidia_smi_util(device);
    return s;
}

size_t get_active_memory(int device) {
    size_t used_b = 0, total_b = 0;
    query_cuda_mem_info(device, used_b, total_b);
    (void)update_peak_mem(device, used_b);
    return used_b;
}

size_t get_peak_memory(int device) {
    size_t cur = get_active_memory(device);
    return update_peak_mem(device, cur);
}

float get_gpu_utilization(int device) { return (float)get_gpu_stats(device).gpu_util_pct; }

#endif

void timer_begin(int) {}
void timer_end(int) {}

} // namespace cuda
