#!/bin/bash
# =============================================================================
# run_rl.sh — Launch Stage 5 (RL / GRPO-lite) on the Tier A 1.37B 6-Lang model.
#
# Auto-adapts batch_size x n_samples to GPU VRAM:
#   - < 20 GB VRAM (e.g. T4 15 GB): batch_size=1, n_samples=4, max_seq=512
#   - >= 20 GB VRAM (RTX 4090 / 5090 / A100 / H100): batch_size=1, n_samples=4, max_seq=2048
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_DIR"

CKPT_DIR="${CKPT_DIR:-$PROJECT_DIR/checkpoints}"
if [ -n "${RL_BASE_MODEL:-}" ]; then
    BASE="$RL_BASE_MODEL"
elif [ -f "$CKPT_DIR/ckpt_dpo_final.safetensors" ]; then
    BASE="$CKPT_DIR/ckpt_dpo_final.safetensors"
else
    BASE="$CKPT_DIR/ckpt_sft_final.safetensors"
fi

RL_DIR="${RL_DIR:-$PROJECT_DIR/rl_data}"
if [ -z "${CODE11_HARNESS:-}" ]; then
    if [ -d "$RL_DIR/harness" ]; then
        export CODE11_HARNESS="$RL_DIR/harness"
    elif [ -d "$PROJECT_DIR/rl_train_data/harness" ]; then
        export CODE11_HARNESS="$PROJECT_DIR/rl_train_data/harness"
    fi
fi
VERIFIER="${RL_VERIFIER:-python3 \"$PROJECT_DIR/scripts/rl_verifier.py\"}"
ARCH_CFG="${ARCH_CFG:-$PROJECT_DIR/config_1b.json}"
VOCAB_DIR="${VOCAB_DIR:-$PROJECT_DIR/vocab_10}"
BPE_BIN="${BPE_BIN:-$PROJECT_DIR/bpe_v10.bin}"

VRAM_MIB=$(nvidia-smi -i 0 --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | awk 'NR==1{gsub(/ /,""); print}' || echo 24576)
[ -z "$VRAM_MIB" ] && VRAM_MIB=24576
if [ "$VRAM_MIB" -lt 20000 ] 2>/dev/null; then
    DEF_BS=1
    DEF_NS=4
    DEF_SEQ=512
    DEF_MAX_NEW=160
else
    DEF_BS=1
    DEF_NS=4
    DEF_SEQ=2048
    DEF_MAX_NEW=512
fi

mkdir -p "$CKPT_DIR" "$PROJECT_DIR/rl_work"

BPE_ARGS=()
if [ -f "$BPE_BIN" ]; then
    BPE_ARGS=(--bpe "$BPE_BIN")
fi

ARGS=(
  --stage 5
  --arch_config "$ARCH_CFG"
  --vocab_dir "$VOCAB_DIR"
  "${BPE_ARGS[@]}"
  --checkpoint_dir "$CKPT_DIR"
  --base_model "$BASE"
  --ref_model "$BASE"
  --rl_dir "$RL_DIR"
  --verifier_cmd "$VERIFIER"
  --rl_workdir "$PROJECT_DIR/rl_work"
  --batch_size "${RL_BATCH_SIZE:-$DEF_BS}"
  --n_samples "${RL_N_SAMPLES:-$DEF_NS}"
  --rl_max_new "${RL_MAX_NEW:-$DEF_MAX_NEW}"
  --rl_beta "${RL_BETA:-0.12}"
  --rl_temp 0.75
  --rl_top_k 40
  --max_seq "${RL_MAX_SEQ:-$DEF_SEQ}"
  --epochs 1
  --lr 5e-6
  --grad_clip 1.0
  --save_every "${RL_SAVE_EVERY:-50}"
  --upload_every "${RL_UPLOAD_EVERY:-300}"
  --log_every 5
  --resume
  "$@"
)

echo "═══════════════════════════════════════════════════════"
echo " Stage 5: RL (GRPO-lite) — Tier A 1.37B"
echo " Policy : $BASE"
echo " Data   : $RL_DIR | Ckpt: $CKPT_DIR | Vocab: $VOCAB_DIR"
echo " VRAM   : ${VRAM_MIB}MiB -> B=${RL_BATCH_SIZE:-$DEF_BS} x N=${RL_N_SAMPLES:-$DEF_NS} seq=${RL_MAX_SEQ:-$DEF_SEQ}"
echo "═══════════════════════════════════════════════════════"

BINARY="$PROJECT_DIR/build/train_sft_cuda"
if [ ! -f "$BINARY" ]; then
    echo "[ERROR] Build first: bash scripts/build_cuda.sh"
    exit 1
fi
if [ ! -d "$RL_DIR" ]; then
    echo "[ERROR] RL data directory not found: $RL_DIR (set RL_DIR=...)"
    exit 1
fi

if [[ " $* " == *" --ddp "* ]]; then
    "$PROJECT_DIR/scripts/launch_ddp.sh" "$BINARY" "${ARGS[@]}"
else
    "$BINARY" "${ARGS[@]}"
fi
