#!/usr/bin/env bash
# =============================================================================
# run_1b_opt.sh — Build, verify, smoke-test, ablate, and launch the Tier A 1.37B
#                 6-Language Transformer (Hybrid SWA 3:1 + Dual RoPE + QK-Norm
#                 + Muon + WSD + Native BF16 + Optional FP8 on Ada/Hopper)
#
# Subcommands:
#   bash scripts/run_1b_opt.sh verify            # Build + run all 23 grad_check suites (Gate G1)
#   bash scripts/run_1b_opt.sh smoke             # 4K->8K->16K->32K short curriculum smoke test (Gate G3/G4)
#   bash scripts/run_1b_opt.sh ablation          # 2B-token Muon vs AdamW comparison (Gate G2)
#   bash scripts/run_1b_opt.sh pretrain100b      # Full 100B-token production curriculum launch
#   bash scripts/run_1b_opt.sh pretrain180b_128k # Tier A 1.37B 180B 4K->128K curriculum w/ phase upload + VRAM OOM gate
#   bash scripts/run_1b_opt.sh pretrain260b_128k # Tier A 1.37B 260B Plan v3.5 (5-Domain Patch: Code 34.5B, Math 24.2B, CLKT 11.7B, Cyber 13.5B, recommended)
#   bash scripts/run_1b_opt.sh pretrain240b_128k # Tier A 1.37B 240B Plan v3.4
#   bash scripts/run_1b_opt.sh pretrain235b_128k # Tier A 1.37B 235B Plan v3.3
#   bash scripts/run_1b_opt.sh pretrain225b_128k # Tier A 1.37B 225B Plan v3.2
#   bash scripts/run_1b_opt.sh pretrain220b_128k # Tier A 1.37B 220B legacy alias
#
# Optional env overrides:
#   DATA_DIR=data/corpus_180b_6lang
#   VOCAB_DIR=vocab_10
#   ARCH_CFG=config_1b.json
#   CKPT_DIR=checkpoints/1b_opt
#   BATCH_SIZE=4          # per-GPU micro-batch at seq=4096 (auto-scales on seq switches)
#   NUM_GPUS=0            # 0 = auto-detect; >=2 automatically passes --ddp --num_gpus $NUM_GPUS
#   ENABLE_FP8=auto       # auto (enables --fp8 on sm_89+), 1, or 0
#   LR=6e-4               # peak LR (Muon+WSD default 6e-4; AdamW baseline 3e-4)
#   DISABLE_UPLOAD=0      # set to 1 to disable --upload_on_phase_end in pretrain180b_128k
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

MODE="${1:-help}"
if [ -z "${DATA_DIR:-}" ]; then
    if [ -d "data/corpus_180b_6lang" ]; then
        DATA_DIR="data/corpus_180b_6lang"
    else
        DATA_DIR="data/corpus_1b"
    fi
fi
VOCAB_DIR="${VOCAB_DIR:-vocab_10}"
ARCH_CFG="${ARCH_CFG:-config_1b.json}"
CKPT_DIR="${CKPT_DIR:-checkpoints/1b_opt}"
BATCH_SIZE="${BATCH_SIZE:-4}"
NUM_GPUS="${NUM_GPUS:-0}"
ENABLE_FP8="${ENABLE_FP8:-auto}"
LR="${LR:-6e-4}"

detect_gpus() {
    if [ "$NUM_GPUS" -le 0 ] 2>/dev/null; then
        NUM_GPUS=$(nvidia-smi -L 2>/dev/null | wc -l | tr -d ' ' || echo 1)
        if [ -z "$NUM_GPUS" ] || [ "$NUM_GPUS" -le 0 ] 2>/dev/null; then
            NUM_GPUS=1
        fi
    fi
    DDP_ARGS=""
    if [ "$NUM_GPUS" -ge 2 ]; then
        DDP_ARGS="--ddp --num_gpus ${NUM_GPUS}"
    fi
}

detect_fp8() {
    FP8_ARGS=""
    if [ "$ENABLE_FP8" = "1" ] || [ "$ENABLE_FP8" = "on" ] || [ "$ENABLE_FP8" = "ON" ]; then
        FP8_ARGS="--fp8"
    elif [ "$ENABLE_FP8" = "auto" ]; then
        # Avoid `| head -1` which triggers SIGPIPE (141) under `set -o pipefail` on multi-GPU nodes.
        CC=$(nvidia-smi -i 0 --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | awk 'NR==1{gsub(/[ .]/,""); print}' || true)
        if [ -n "$CC" ] && [ "$CC" -ge 89 ] 2>/dev/null; then
            FP8_ARGS="--fp8"
        fi
    fi
}

case "$MODE" in
    verify)
        echo "=== [Gate G1] Building CUDA binaries + running grad_check (23 suites) ==="
        python3 scripts/check_arch.py "$ARCH_CFG" --seq 4096 --vram 24
        python3 scripts/check_arch.py "$ARCH_CFG" --seq 32768 --vram 24
        RUN_GRADCHECK=1 bash scripts/build_cuda.sh
        echo "=== [Gate G1] COMPLETE ==="
        ;;

    smoke)
        detect_gpus
        detect_fp8
        echo "=== [Gate G3/G4] 4K->8K->16K->32K Short Curriculum Smoke Test ==="
        echo "  GPUs=${NUM_GPUS} | FP8='${FP8_ARGS:-off}' | Arch=${ARCH_CFG}"
        mkdir -p "${CKPT_DIR}_smoke"
        ./build/train_pretrain_cuda \
            --arch_config "$ARCH_CFG" \
            --data_dir "$DATA_DIR" \
            --vocab_dir "$VOCAB_DIR" \
            --checkpoint_dir "${CKPT_DIR}_smoke" \
            --optimizer muon \
            --lr_schedule wsd --wsd_warmup_tokens 4M --wsd_decay_tokens 4M --wsd_decay_shape sqrt \
            --curriculum "4096:8M,8192:8M,16384:8M@750000,32768:8M@1000000" \
            --batch_size "$BATCH_SIZE" \
            --global_batch_tokens 65536 \
            --grad_ckpt auto \
            --ce_chunk_size 2048 \
            --z_loss 1e-4 \
            --lr "$LR" \
            --log_every 5 \
            --save_every 100 \
            $FP8_ARGS $DDP_ARGS
        ;;

    ablation)
        detect_gpus
        detect_fp8
        echo "=== [Gate G2] 2B-Token Ablation: Muon vs AdamW (seq=4096) ==="
        mkdir -p "${CKPT_DIR}_abl_adamw" "${CKPT_DIR}_abl_muon"
        echo "--- [1/2] AdamW baseline (2B tokens, lr=3e-4) ---"
        ./build/train_pretrain_cuda \
            --arch_config "$ARCH_CFG" \
            --data_dir "$DATA_DIR" \
            --vocab_dir "$VOCAB_DIR" \
            --checkpoint_dir "${CKPT_DIR}_abl_adamw" \
            --optimizer adamw \
            --lr_schedule wsd --wsd_warmup_tokens 100M --wsd_decay_tokens 200M --wsd_decay_shape sqrt \
            --max_tokens 2B \
            --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 262144 \
            --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
            --lr 3e-4 --log_every 20 --save_every 1000 \
            $FP8_ARGS $DDP_ARGS

        echo "--- [2/2] Muon hybrid (2B tokens, lr=${LR}) ---"
        ./build/train_pretrain_cuda \
            --arch_config "$ARCH_CFG" \
            --data_dir "$DATA_DIR" \
            --vocab_dir "$VOCAB_DIR" \
            --checkpoint_dir "${CKPT_DIR}_abl_muon" \
            --optimizer muon \
            --lr_schedule wsd --wsd_warmup_tokens 100M --wsd_decay_tokens 200M --wsd_decay_shape sqrt \
            --max_tokens 2B \
            --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 262144 \
            --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
            --lr "$LR" --log_every 20 --save_every 1000 \
            $FP8_ARGS $DDP_ARGS
        ;;

    pretrain100b)
        detect_gpus
        detect_fp8
        echo "=== [Production Tier A 1.37B] 100B-Token Muon + WSD + Hybrid SWA 3:1 Curriculum ==="
        echo "  GPUs=${NUM_GPUS} | FP8='${FP8_ARGS:-off}' | Arch=${ARCH_CFG} | Ckpt=${CKPT_DIR}"
        mkdir -p "$CKPT_DIR"
        ./build/train_pretrain_cuda \
            --arch_config "$ARCH_CFG" \
            --data_dir "$DATA_DIR" \
            --vocab_dir "$VOCAB_DIR" \
            --checkpoint_dir "$CKPT_DIR" \
            --optimizer muon \
            --muon_beta 0.95 --muon_lr_mult 1.0 --muon_ns_steps 5 \
            --lr_schedule wsd --wsd_warmup_tokens 1.5B --wsd_decay_tokens 8B --wsd_decay_shape sqrt \
            --curriculum 100b \
            --batch_size "$BATCH_SIZE" \
            --global_batch_tokens 262144 \
            --grad_ckpt auto \
            --ce_chunk_size 2048 \
            --z_loss 1e-4 \
            --lr "$LR" \
            --grad_clip 0.5 \
            --safety light \
            --log_every 10 \
            --save_every 500 \
            --resume \
            $FP8_ARGS $DDP_ARGS
        ;;

    pretrain180b_128k)
        detect_gpus
        detect_fp8
        ARCH_128K="${ARCH_CFG_128K:-config_1b_128k.json}"
        UPLOAD_ARGS="--upload_on_phase_end"
        if [ "${DISABLE_UPLOAD:-0}" = "1" ]; then
            UPLOAD_ARGS=""
        elif [ -z "${GDRIVE_TOKEN:-}" ] && [ ! -f "gdrive_token.json" ] && [ ! -f "scripts/gdrive_token.json" ]; then
            echo "[WARN] --upload_on_phase_end enabled, but no local gdrive_token.json / GDRIVE_TOKEN detected."
            echo "       Set GDRIVE_TOKEN or DISABLE_UPLOAD=1 if running offline."
        fi
        echo "=== [Production Tier A 1.37B] 180B-Token Progressive 4K->8K->16K->32K->64K->128K ==="
        echo "  GPUs=${NUM_GPUS} | FP8='${FP8_ARGS:-off}' | Arch=${ARCH_128K} | Vocab=${VOCAB_DIR} | Ckpt=${CKPT_DIR}"
        echo "  Phase-End Sync Upload: ${UPLOAD_ARGS:-OFF} | Auto VRAM OOM Gate: ON"
        mkdir -p "$CKPT_DIR"
        ./build/train_pretrain_cuda \
            --arch_config "$ARCH_128K" \
            --data_dir "$DATA_DIR" \
            --vocab_dir "$VOCAB_DIR" \
            --checkpoint_dir "$CKPT_DIR" \
            --optimizer muon \
            --muon_beta 0.95 --muon_lr_mult 1.0 --muon_ns_steps 5 \
            --lr_schedule wsd --wsd_warmup_tokens 2B --wsd_decay_tokens 14B --wsd_decay_shape sqrt \
            --curriculum 180b_128k \
            $UPLOAD_ARGS \
            --vram_probe_on_switch \
            --batch_size "$BATCH_SIZE" \
            --global_batch_tokens 262144 \
            --grad_ckpt auto \
            --ce_chunk_size 2048 \
            --z_loss 1e-4 \
            --lr "$LR" \
            --grad_clip 0.5 \
            --safety light \
            --log_every 10 \
            --save_every 500 \
            --resume \
            $FP8_ARGS $DDP_ARGS
        ;;

    pretrain260b_128k|pretrain240b_128k|pretrain235b_128k|pretrain225b_128k|pretrain220b_128k)
        detect_gpus
        detect_fp8
        ARCH_128K="${ARCH_CFG_128K:-config_1b_128k.json}"
        CURR_NAME="${1#pretrain}"
        DECAY_TOKS="25B"
        if [ "$CURR_NAME" = "240b_128k" ]; then DECAY_TOKS="22B"; fi
        if [ "$CURR_NAME" = "235b_128k" ]; then DECAY_TOKS="21.5B"; fi
        if [ "$CURR_NAME" = "225b_128k" ]; then DECAY_TOKS="20.5B"; fi
        if [ "$CURR_NAME" = "220b_128k" ]; then DECAY_TOKS="20B"; fi
        echo "=== [Production Tier A 1.37B] ${CURR_NAME} Plan v3.5 8-Phase 4K->128K + 3-Stage Shifting + Front-Loaded CLKT ==="
        echo "  GPUs=${NUM_GPUS} | FP8='${FP8_ARGS:-off}' | Arch=${ARCH_128K} | Vocab=${VOCAB_DIR} | Ckpt=${CKPT_DIR}"
        echo "  128K Peak LR before WSD Decay (${DECAY_TOKS} @ theta=5M) | Code 34.5B + Math 24.2B + CLKT 11.7B + Cyber 13.5B | Auto VRAM OOM Gate: ON"
        mkdir -p "$CKPT_DIR"
        ./build/train_pretrain_cuda \
            --arch_config "$ARCH_128K" \
            --data_dir "$DATA_DIR" \
            --vocab_dir "$VOCAB_DIR" \
            --checkpoint_dir "$CKPT_DIR" \
            --optimizer muon \
            --muon_beta 0.95 --muon_lr_mult 1.0 --muon_ns_steps 5 \
            --lr_schedule wsd --wsd_warmup_tokens 2B --wsd_decay_tokens "$DECAY_TOKS" --wsd_decay_shape sqrt \
            --curriculum "$CURR_NAME" \
            --upload_on_phase_end \
            --vram_probe_on_switch \
            --batch_size "$BATCH_SIZE" \
            --global_batch_tokens 262144 \
            --grad_ckpt auto \
            --ce_chunk_size 2048 \
            --z_loss 1e-4 \
            --lr "$LR" \
            --grad_clip 0.5 \
            --safety light \
            --log_every 10 \
            --save_every 500 \
            --resume \
            $FP8_ARGS $DDP_ARGS
        ;;

    pretrain_clkt)
        # P4.02: Dedicated CLKT 5D mode reading budget & curriculum from compiled manifest JSON.
        # Usage: CLKT_MANIFEST=results/clkt/plan_180b.json [DRY_RUN=1] bash scripts/run_1b_opt.sh pretrain_clkt
        if [ -z "${CLKT_MANIFEST:-}" ] || [ ! -f "${CLKT_MANIFEST}" ]; then
            echo "[CLKT] ERROR: set CLKT_MANIFEST=<path/to/compiled_manifest.json> first."
            exit 1
        fi
        detect_gpus
        detect_fp8
        ARCH_128K="${ARCH_CFG_128K:-config_1b_128k.json}"
        CLKT_TOKENS=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['total_tokens'])" "$CLKT_MANIFEST")
        CLKT_CURRIC=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['curriculum'])" "$CLKT_MANIFEST")
        CLKT_MANIFEST_SEED=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('seed', 42))" "$CLKT_MANIFEST")
        CLKT_SEED="${SEED:-$CLKT_MANIFEST_SEED}"
        if [ "$CLKT_SEED" != "$CLKT_MANIFEST_SEED" ]; then
            echo "[CLKT] ERROR: SEED (${CLKT_SEED}) conflicts with manifest seed (${CLKT_MANIFEST_SEED})."
            exit 1
        fi
        CLKT_CKPT_DIR="${CLKT_CKPT_DIR:-${CKPT_DIR}_clkt}"
        echo "=== [CLKT 5D] Manifest=${CLKT_MANIFEST} | Tokens=${CLKT_TOKENS} | Seed=${CLKT_SEED} | Ckpt=${CLKT_CKPT_DIR} ==="
        mkdir -p "$CLKT_CKPT_DIR"
        CMD=(python3 scripts/train_pipeline.py
            --stages pretrain
            --arch_config "$ARCH_128K"
            --data_dir "$DATA_DIR"
            --vocab_dir "$VOCAB_DIR"
            --checkpoint_dir "$CLKT_CKPT_DIR"
            --clkt_manifest "$CLKT_MANIFEST"
            --max_tokens "$CLKT_TOKENS"
            --curriculum "$CLKT_CURRIC"
            --optimizer muon
            --lr_schedule wsd
            --seed "$CLKT_SEED"
            --batch_size "$BATCH_SIZE"
            --global_batch_tokens 262144
            --grad_ckpt auto
            --ce_chunk_size 2048
            --z_loss 1e-4
            --lr "$LR"
            --grad_clip 0.5
            --safety light
            --log_every 10
            --save_every 500
            --vram_probe_on_switch
        )
        [ -n "${FP8_ARGS:-}" ] && CMD+=(--fp8)
        [ "${NUM_GPUS:-1}" -gt 1 ] && CMD+=(--ddp --num_gpus "$NUM_GPUS")
        [ "${DRY_RUN:-0}" = "1" ] && CMD+=(--dry_run)
        if [ "${DIAGNOSTIC_NO_EVAL:-0}" = "1" ]; then
            CMD+=(--diagnostic_no_eval)
        elif [ -n "${CLKT_EVAL_PROBES:-}" ]; then
            CMD+=(--clkt_eval_probes "$CLKT_EVAL_PROBES")
            [ -n "${CLKT_EVAL_UNSEEN:-}" ] && CMD+=(--clkt_eval_unseen "$CLKT_EVAL_UNSEEN")
            CMD+=(--clkt_eval_out "${CLKT_EVAL_OUT:-${CLKT_CKPT_DIR}/clkt_eval}")
        fi
        "${CMD[@]}"
        ;;

    *)
        echo "Usage: bash scripts/run_1b_opt.sh {verify|smoke|ablation|pretrain100b|pretrain180b_128k|pretrain220b_128k|pretrain225b_128k|pretrain235b_128k|pretrain240b_128k|pretrain260b_128k|pretrain_clkt}"
        exit 1
        ;;
esac
