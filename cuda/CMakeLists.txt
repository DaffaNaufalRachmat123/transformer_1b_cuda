cmake_minimum_required(VERSION 3.20)
project(cuda_backend CUDA CXX)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Supports sm_70..sm_120 (Volta -> Blackwell); defaults to sm_75 if unspecified
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

if(NOT CMAKE_CUDA_FLAGS MATCHES "use_fast_math")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math --expt-relaxed-constexpr")
endif()

# Find CUDA toolkit
find_package(CUDAToolkit REQUIRED)

# NVML (optional; aligned search paths with root CMakeLists.txt)
find_library(NVML_LIB nvidia-ml
    HINTS ${CUDAToolkit_LIBRARY_DIR}
          /usr/lib/x86_64-linux-gnu
          /usr/lib/aarch64-linux-gnu
          /usr/lib64
          /usr/local/cuda/lib64
          /usr/local/cuda/targets/x86_64-linux/lib/stubs)

# ─── Library ────────────────────────────────────────────────────────────────
add_library(cuda_backend STATIC
    cuda_context.cu
    cuda_kernels.cu
    cuda_ops.cu
    cuda_fp8.cu
    cuda_monitor.cu
)

target_include_directories(cuda_backend PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(cuda_backend PUBLIC
    CUDA::cudart
    CUDA::cublas
)

if(TARGET CUDA::cublasLt)
    target_link_libraries(cuda_backend PUBLIC CUDA::cublasLt)
else()
    find_library(CUBLASLT_LIB cublasLt HINTS ${CUDAToolkit_LIBRARY_DIR})
    if(CUBLASLT_LIB)
        target_link_libraries(cuda_backend PUBLIC ${CUBLASLT_LIB})
    elseif(_ENABLE_FP8)
        message(FATAL_ERROR "[FP8] USE_FP8 is enabled but cuBLASLt library was not found")
    endif()
endif()

if(NVML_LIB)
    target_link_libraries(cuda_backend PUBLIC ${NVML_LIB})
    target_compile_definitions(cuda_backend PUBLIC USE_NVML)
endif()

install(TARGETS cuda_backend DESTINATION lib)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/
    DESTINATION include/cuda
    FILES_MATCHING PATTERN "*.h" PATTERN "*.cuh")
