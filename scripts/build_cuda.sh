#!/bin/bash
# =============================================================================
# build_cuda.sh — Build transformer_1b_cuda (Tier A 1.37B) for any CUDA GPU
#
# Arch is auto-detected from nvidia-smi compute capability; override with:
#   CUDA_ARCH=75      bash scripts/build_cuda.sh       (T4)
#   CUDA_ARCH=80      bash scripts/build_cuda.sh       (A100)
#   CUDA_ARCH=86      bash scripts/build_cuda.sh       (RTX 3090 / A10)
#   CUDA_ARCH=89      bash scripts/build_cuda.sh       (RTX 4090 / L40S)
#   CUDA_ARCH=90      bash scripts/build_cuda.sh       (H100)
#   CUDA_ARCH=120     bash scripts/build_cuda.sh       (RTX 5090)
#   CUDA_ARCH="80;89" bash scripts/build_cuda.sh       (Multi-arch)
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

# ── GPU architecture detection (no `| head -1` to avoid SIGPIPE under pipefail) ──
ARCH="${CUDA_ARCH:-}"
if [ -z "$ARCH" ]; then
    ARCH=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk 'NR==1{gsub(/[ .]/,""); print}' || true)
fi
if [ -z "$ARCH" ]; then
    echo "[WARN] cannot detect compute capability — defaulting to 80 (A100)"
    ARCH=80
fi
if ! [[ "$ARCH" =~ ^[0-9]+(;[0-9]+)*$ ]]; then
    echo "[ERROR] Invalid CUDA_ARCH='$ARCH' (expected digits or semicolon-separated digits, e.g. 89 or '80;89')"
    exit 1
fi

echo "═══════════════════════════════════════════════════════"
echo " Building transformer_1b_cuda (Tier A 1.37B, sm_${ARCH})"
echo "═══════════════════════════════════════════════════════"

cd "$PROJECT_DIR"
mkdir -p build && cd build

# Explicitly pass -DUSE_DDP=ON or OFF so stale CMakeCache.txt never leaks across builds.
DDP_FLAG="-DUSE_DDP=OFF"
GPU_COUNT=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ' || echo 0)
case "${USE_DDP:-auto}" in
    auto|AUTO)
        if [ "${GPU_COUNT:-0}" -ge 2 ] 2>/dev/null; then
            DDP_FLAG="-DUSE_DDP=ON"
            echo "[DDP] Multi-GPU detected ($GPU_COUNT GPUs) — DDP enabled"
        else
            echo "[GPU] Single GPU detected — DDP disabled"
        fi
        ;;
    1|ON|on|true|TRUE)
        DDP_FLAG="-DUSE_DDP=ON"
        echo "[DDP] Multi-GPU enabled (forced)"
        ;;
    0|OFF|off|false|FALSE)
        DDP_FLAG="-DUSE_DDP=OFF"
        echo "[GPU] DDP disabled (forced)"
        ;;
    *)
        echo "[ERROR] Invalid USE_DDP='${USE_DDP}' (use auto|1|ON|0|OFF)"
        exit 1
        ;;
esac

# Precision selection: AUTO uses native BF16 on sm_80+ and FP16 on sm_75
BF16_FLAG="-DUSE_BF16=AUTO"
case "${USE_BF16:-auto}" in
    1|ON|on|true|TRUE)   BF16_FLAG="-DUSE_BF16=ON" ;;
    0|OFF|off|false|FALSE) BF16_FLAG="-DUSE_BF16=OFF" ;;
esac

# FP8 selection: AUTO enables FP8 cuBLASLt support on sm_89+
FP8_FLAG="-DUSE_FP8=AUTO"
case "${USE_FP8:-auto}" in
    1|ON|on|true|TRUE)   FP8_FLAG="-DUSE_FP8=ON" ;;
    0|OFF|off|false|FALSE) FP8_FLAG="-DUSE_FP8=OFF" ;;
esac

# Cap default build jobs at 8 to prevent nvcc host-RAM OOM on high-vCPU cloud boxes
if [ -z "${BUILD_JOBS:-}" ]; then
    NCPU=$(nproc 2>/dev/null || echo 4)
    BUILD_JOBS=$(( NCPU > 8 ? 8 : NCPU ))
fi

cmake .. \
    -DCMAKE_BUILD_TYPE=Release \
    "-DCMAKE_CUDA_ARCHITECTURES=${ARCH}" \
    "${BF16_FLAG}" \
    "${FP8_FLAG}" \
    "${DDP_FLAG}"

make -j"${BUILD_JOBS}"

if [ "${RUN_GRADCHECK:-0}" = "1" ]; then
    make -j"${BUILD_JOBS}" grad_check
    ./grad_check
fi

echo ""
echo "✓ Build complete. Binaries:"
echo "  build/train_pretrain_cuda  — Stage 1: Pretraining"
echo "  build/train_sft_cuda       — Stage 2-5: SFT/DPO/Phone/RL"
echo ""
