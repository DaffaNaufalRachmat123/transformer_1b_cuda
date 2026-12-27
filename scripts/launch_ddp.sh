#!/bin/bash
# =============================================================================
# launch_ddp.sh — Launch multi-GPU DDP training (N processes, 1 GPU each)
#
# Usage:
#   ./scripts/launch_ddp.sh ./build/train_pretrain_cuda [args...]
#   NUM_GPUS=4 ./scripts/launch_ddp.sh ./build/train_sft_cuda --stage 2 [args...]
#
# Each process gets RANK, WORLD_SIZE, LOCAL_RANK environment variables.
# NOTE: Do NOT override CUDA_VISIBLE_DEVICES per rank when setting LOCAL_RANK=$r,
#       otherwise CUDA sees only device 0 and cudaSetDevice($r) fails with
#       cudaErrorInvalidDevice!
# =============================================================================
set -uo pipefail

if [ "$#" -lt 1 ]; then
    echo "[ERROR] Missing binary path"
    echo "Usage: $0 <binary> [training args...]"
    exit 1
fi

BINARY="$1"
shift

if [ ! -f "$BINARY" ]; then
    echo "[ERROR] Binary not found: $BINARY"
    echo "Usage: $0 <binary> [training args...]"
    exit 1
fi

if [ -z "${NUM_GPUS:-}" ] || [ "${NUM_GPUS:-0}" -le 0 ] 2>/dev/null; then
    NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ')
    [ -z "$NUM_GPUS" ] && NUM_GPUS=2
fi
if [ "$NUM_GPUS" -lt 2 ]; then
    echo "[ERROR] DDP requires NUM_GPUS >= 2 (detected: $NUM_GPUS)"
    exit 1
fi

echo "═══════════════════════════════════════════════════════"
echo " DDP Launch: $NUM_GPUS GPUs"
echo " Binary: $BINARY"
echo " Args: $*"
echo "═══════════════════════════════════════════════════════"

# NCCL defaults for single-node PCIe/NVLink (respect user overrides if already exported)
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export NCCL_P2P_DISABLE="${NCCL_P2P_DISABLE:-0}"
export NCCL_SHM_DISABLE="${NCCL_SHM_DISABLE:-0}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-lo}"

# Clean any stale NCCL unique-ID rendezvous files before launching
export NCCL_ID_FILE="${NCCL_ID_FILE:-/tmp/nccl_id_transformer_1b_$$}"
rm -f "$NCCL_ID_FILE" /tmp/nccl_id_transformer /tmp/nccl_id_transformer_100m

EXTRA_DDP_ARGS=()
if [[ " $* " != *" --ddp "* ]]; then
    EXTRA_DDP_ARGS+=(--ddp)
fi
if [[ " $* " != *" --num_gpus "* ]]; then
    EXTRA_DDP_ARGS+=(--num_gpus "$NUM_GPUS")
fi

PIDS=()
cleanup() {
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    sleep 1
    for pid in "${PIDS[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -KILL "$pid" 2>/dev/null || true
        fi
    done
    rm -f "$NCCL_ID_FILE"
}
trap cleanup INT TERM

# Launch worker ranks 1..NUM_GPUS-1 in background
for (( r=1; r<NUM_GPUS; r++ )); do
    RANK=$r WORLD_SIZE=$NUM_GPUS LOCAL_RANK=$r \
        "$BINARY" "$@" "${EXTRA_DDP_ARGS[@]}" &
    PIDS+=($!)
done

# Brief delay to let workers start before rank 0 writes rendezvous
sleep 0.5

# Launch rank 0 in foreground
EXIT_CODE=0
RANK=0 WORLD_SIZE=$NUM_GPUS LOCAL_RANK=0 \
    "$BINARY" "$@" "${EXTRA_DDP_ARGS[@]}" || EXIT_CODE=$?

# Wait for worker ranks (or terminate them cleanly if rank 0 failed)
if [ "$EXIT_CODE" -ne 0 ]; then
    cleanup
else
    for pid in "${PIDS[@]}"; do
        w_rc=0
        wait "$pid" || w_rc=$?
        if [ "$w_rc" -ne 0 ] && [ "$EXIT_CODE" -eq 0 ]; then
            EXIT_CODE=$w_rc
        fi
    done
    rm -f "$NCCL_ID_FILE"
fi

echo ""
echo "═══════════════════════════════════════════════════════"
echo " DDP Training complete (exit code: $EXIT_CODE)"
echo "═══════════════════════════════════════════════════════"
exit "$EXIT_CODE"
