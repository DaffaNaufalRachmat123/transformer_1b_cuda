cmake_minimum_required(VERSION 3.20)
project(transformer_1b_cuda CUDA CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# ─── Target GPU (supports sm_70..sm_120; defaults to sm_75 if unspecified) ──
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

# ─── Build type ─────────────────────────────────────────────────────────────
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS_RELEASE "-O3 -ffast-math -march=native")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -use_fast_math --expt-relaxed-constexpr")

# ─── Options ────────────────────────────────────────────────────────────────
option(USE_DDP "Enable NCCL multi-GPU DDP" OFF)
set(USE_BF16 "AUTO" CACHE STRING "Activation/weight precision: AUTO (BF16 on sm_80+, FP16 on sm_75), ON, or OFF")
set(USE_FP8  "AUTO" CACHE STRING "FP8 cuBLASLt GEMM support: AUTO (ON on sm_89+), ON, or OFF")

# Compute minimum target SM once for AUTO precision flags
set(_MIN_SM 999)
foreach(_arch IN LISTS CMAKE_CUDA_ARCHITECTURES)
    string(REGEX REPLACE "[^0-9]" "" _arch_num "${_arch}")
    if(_arch_num AND _arch_num LESS _MIN_SM)
        set(_MIN_SM ${_arch_num})
    endif()
endforeach()

# Resolve BF16 setting based on target CUDA architecture (Ampere sm_80+ supports native BF16 WMMA/cuBLAS)
set(_ENABLE_BF16 OFF)
if(USE_BF16 STREQUAL "ON" OR USE_BF16 STREQUAL "1" OR USE_BF16 STREQUAL "TRUE")
    set(_ENABLE_BF16 ON)
elseif(USE_BF16 STREQUAL "AUTO")
    if(_MIN_SM GREATER_EQUAL 80 AND _MIN_SM LESS 999)
        set(_ENABLE_BF16 ON)
    endif()
endif()
if(_ENABLE_BF16)
    message(STATUS "[PRECISION] Native BF16 enabled (USE_BF16=ON, sm_${CMAKE_CUDA_ARCHITECTURES})")
    add_compile_definitions(USE_BF16)
else()
    message(STATUS "[PRECISION] FP16 fallback mode (USE_BF16=OFF, sm_${CMAKE_CUDA_ARCHITECTURES})")
endif()

# Resolve FP8 cuBLASLt setting (Ada sm_89 / Hopper sm_90+ support native FP8 Tensor Cores)
set(_ENABLE_FP8 OFF)
if(USE_FP8 STREQUAL "ON" OR USE_FP8 STREQUAL "1" OR USE_FP8 STREQUAL "TRUE")
    set(_ENABLE_FP8 ON)
elseif(USE_FP8 STREQUAL "AUTO")
    if(_MIN_SM GREATER_EQUAL 89 AND _MIN_SM LESS 999)
        set(_ENABLE_FP8 ON)
    endif()
endif()
if(_ENABLE_FP8)
    message(STATUS "[PRECISION] FP8 cuBLASLt linear GEMM support enabled (USE_FP8=ON, sm_${CMAKE_CUDA_ARCHITECTURES})")
    add_compile_definitions(USE_FP8)
else()
    message(STATUS "[PRECISION] FP8 cuBLASLt disabled (USE_FP8=OFF, sm_${CMAKE_CUDA_ARCHITECTURES})")
endif()

# ─── Find packages ─────────────────────────────────────────────────────────
find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

# ─── CUDA backend library ──────────────────────────────────────────────────
add_subdirectory(cuda)

# ─── BPE tokenizer library ─────────────────────────────────────────────────
add_library(bpe_tokenizer STATIC
    bpe/bpe_tokenizer.cpp
)
target_include_directories(bpe_tokenizer PUBLIC
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/bpe
)
target_link_libraries(bpe_tokenizer PUBLIC Threads::Threads)

# ─── Transformer core library (portable C++) ───────────────────────────────
add_library(transformer_core STATIC
    transformer/model_config.cpp
    transformer/pretrain_dataset.cpp
)
target_include_directories(transformer_core PUBLIC
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/transformer
)
target_link_libraries(transformer_core PUBLIC
    Threads::Threads
    bpe_tokenizer
)
# Preserve IEEE-754 std::isfinite / std::isnan guards in Release builds (-ffast-math)
target_compile_options(transformer_core PUBLIC
    $<$<COMPILE_LANGUAGE:CXX>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-finite-math-only>
)

# ─── Pretrain binary (CUDA) ────────────────────────────────────────────────
add_executable(train_pretrain_cuda
    transformer/train_cuda.cu
)
target_include_directories(train_pretrain_cuda PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(train_pretrain_cuda PRIVATE
    cuda_backend
    transformer_core
    bpe_tokenizer
    CUDA::cudart
    stdc++fs
)
target_compile_options(train_pretrain_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-finite-math-only>
)

# ─── SFT/DPO/Phone binary (CUDA) ──────────────────────────────────────────
add_executable(train_sft_cuda
    transformer/train_cuda_unified.cu
)
target_include_directories(train_sft_cuda PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(train_sft_cuda PRIVATE
    cuda_backend
    transformer_core
    bpe_tokenizer
    CUDA::cudart
    stdc++fs
)
target_compile_options(train_sft_cuda PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-finite-math-only>
)

# ─── Gradient/kernel correctness harness (opt-in, NOT built by default) ────
#   cmake --build build --target grad_check && ./build/grad_check
add_executable(grad_check EXCLUDE_FROM_ALL
    ${CMAKE_SOURCE_DIR}/cuda/grad_check.cu
)
target_include_directories(grad_check PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/cuda
    ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(grad_check PRIVATE
    cuda_backend
    CUDA::cudart
)
# Preserve IEEE-754 std::isfinite / std::isnan checks in Release builds (-ffast-math)
target_compile_options(grad_check PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-fno-finite-math-only>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-fno-finite-math-only>
)

# ─── Data-path harness (opt-in, no CUDA) ───────────────────────────────────
#   cmake --build build --target dataset_check
#   ./build/dataset_check data/corpus_pretrain_v8 vocab_7 512 4
add_executable(dataset_check EXCLUDE_FROM_ALL
    ${CMAKE_SOURCE_DIR}/tools/dataset_check.cpp
)
target_link_libraries(dataset_check PRIVATE
    transformer_core
    bpe_tokenizer
)

# ─── CLKT pair-preserving packer harness (opt-in, no CUDA, P3.08) ──────────
#   cmake --build build --target dataset_check test_clkt_packer test_curriculum
#   ./build/test_clkt_packer
add_executable(test_clkt_packer EXCLUDE_FROM_ALL
    ${CMAKE_SOURCE_DIR}/tools/test_clkt_packer.cpp
)
target_link_libraries(test_clkt_packer PRIVATE
    transformer_core
    bpe_tokenizer
)

# ─── Unified curriculum, restore & producer barrier tests (opt-in, no CUDA) ─
add_executable(test_curriculum EXCLUDE_FROM_ALL
    ${CMAKE_SOURCE_DIR}/tools/test_curriculum.cpp
)
target_link_libraries(test_curriculum PRIVATE
    transformer_core
    bpe_tokenizer
)

# ─── PLAN_05 host token-cache & DPO key contract tests (opt-in, no CUDA) ──
add_executable(test_throughput_host EXCLUDE_FROM_ALL
    ${CMAKE_SOURCE_DIR}/tools/test_throughput_host.cpp
)
target_link_libraries(test_throughput_host PRIVATE
    transformer_core
    bpe_tokenizer
)

# ─── NCCL for DDP ──────────────────────────────────────────────────────────
if(USE_DDP)
    find_library(NCCL_LIB nccl
        HINTS ${CUDAToolkit_LIBRARY_DIR} /usr/lib/x86_64-linux-gnu)
    if(NCCL_LIB)
        target_compile_definitions(train_pretrain_cuda PRIVATE USE_DDP)
        target_link_libraries(train_pretrain_cuda PRIVATE ${NCCL_LIB})
        target_compile_definitions(train_sft_cuda PRIVATE USE_DDP)
        target_link_libraries(train_sft_cuda PRIVATE ${NCCL_LIB})
        message(STATUS "[DDP] NCCL found: ${NCCL_LIB}")
    else()
        message(WARNING "[DDP] NCCL not found — DDP disabled")
    endif()
endif()

# ─── NVML explicit link (some distros need it on the exe, not just the lib) ──
find_library(NVML_LIB_EXE nvidia-ml
    HINTS ${CUDAToolkit_LIBRARY_DIR}
          /usr/lib/x86_64-linux-gnu
          /usr/lib64
          /usr/local/cuda/lib64
          /usr/local/cuda/targets/x86_64-linux/lib/stubs)
if(NVML_LIB_EXE)
    target_link_libraries(train_pretrain_cuda PRIVATE ${NVML_LIB_EXE})
    target_link_libraries(train_sft_cuda PRIVATE ${NVML_LIB_EXE})
    message(STATUS "[NVML] linked: ${NVML_LIB_EXE}")
else()
    # NVML not available: cuda_monitor.cu compiles stubs (see #ifdef USE_NVML).
    # Nothing to link. GPU utilization/temp reporting will show zeros.
    message(STATUS "[NVML] libnvidia-ml not found — building with monitor stubs")
endif()

# ─── Install ───────────────────────────────────────────────────────────────
install(TARGETS train_pretrain_cuda train_sft_cuda DESTINATION bin)
install(TARGETS cuda_backend transformer_core bpe_tokenizer DESTINATION lib)
