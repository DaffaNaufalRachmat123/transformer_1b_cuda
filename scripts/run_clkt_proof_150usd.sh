#!/usr/bin/env bash
# =============================================================================
# run_clkt_proof_150usd.sh — End-to-End $1.50 Cross-Lingual Pre-Training Proof
#
# Runs on a single rented GPU (RTX 3090 / RTX 4090, 24GB) with strict budget guard:
#   Stage 0: Install deps + Build CUDA binaries + OpenMP build_infer/infer + test_clkt_packer
#   Stage 1: Download real 6-lang Wikipedia + FLORES/Wiki 30-dir bridges + 360+60 facts + audit
#   Stage 2: 1x Shared Warm-Start on proxy 116M (auto-sized from live tok/s & remaining budget)
#   Stage 3: Fork Arm A (unpaired) vs Arm C (paired rotated 30-dir 5%) from IDENTICAL warm-start ckpt
#   Stage 4: Closed-book completion eval (Arm A, Arm C vs A shared-known) + Evidence-QA (4K, A & C)
#   Stage 5: Pack proof_bundle.tar.gz with all JSON/CSV/MD evidence for local download
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

HOURLY="${HOURLY:-0.35}"
BUDGET_USD="${BUDGET_USD:-1.35}"
ARCH_CFG="${ARCH_CFG:-config_proxy_120m.json}"
VOCAB_DIR="${VOCAB_DIR:-vocab_10}"
WORK_DATA="${WORK_DATA:-data/clkt_proof_150}"
OUT_DIR="${OUT_DIR:-results/clkt_proof_150usd}"
BATCH_SIZE="${BATCH_SIZE:-8}"
LR="${LR:-6e-4}"
WARM_TOKENS="${WARM_TOKENS:-120000000}"
ARM_TOKENS="${ARM_TOKENS:-45000000}"
MB_PER_LANG="${MB_PER_LANG:-20}"
N_EXPOSED="${N_EXPOSED:-360}"
N_UNSEEN="${N_UNSEEN:-60}"
FACT_BUDGET_PCT="${FACT_BUDGET_PCT:-0.8}"
FACT_MAX_REPEATS="${FACT_MAX_REPEATS:-48}"
EVAL_WORKERS="${EVAL_WORKERS:-4}"

mkdir -p "$OUT_DIR" logs
T0=$(date +%s)
SPENT_USD="0.0"

log_budget() {
    local stage="$1"
    local now
    now=$(date +%s)
    SPENT_USD=$(python3 -c "print(round(($now - $T0) / 3600.0 * float('$HOURLY'), 4))")
    echo "[BUDGET] stage=${stage} elapsed=$((now - T0))s est_spent=\$${SPENT_USD} / \$${BUDGET_USD}" | tee -a "$OUT_DIR/budget.log"
}

budget_remaining_sec() {
    local now
    now=$(date +%s)
    python3 -c "
rem_usd = max(0.0, float('$BUDGET_USD') - ($now - $T0) / 3600.0 * float('$HOURLY'))
print(int(rem_usd / max(0.05, float('$HOURLY')) * 3600))
"
}

echo "=== [STAGE 0] System Deps, GPU Info, CUDA/C++ Build + Packer Regression ==="
export DEBIAN_FRONTEND=noninteractive
if ! command -v cmake >/dev/null 2>&1 || ! command -v python3 >/dev/null 2>&1 || ! command -v g++ >/dev/null 2>&1; then
    apt-get update -qq
    apt-get install -y -qq cmake git python3 python3-pip build-essential tmux
fi

nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv | tee "$OUT_DIR/gpu_info.txt"
python3 scripts/check_arch.py "$ARCH_CFG" --seq 4096 --vram 24 | tee "$OUT_DIR/arch_check.txt"

bash scripts/build_cuda.sh
cmake --build build --target dataset_check test_clkt_packer train_pretrain_cuda -j"$(nproc)"

mkdir -p build_infer
c++ -O3 -ffast-math -march=native -fopenmp -std=c++17 \
    -I. -Itransformer -Ibpe \
    tools/infer.cpp transformer/transformer.cpp transformer/model_config.cpp bpe/bpe_tokenizer.cpp \
    -o build_infer/infer -lpthread

./build/test_clkt_packer | tee "$OUT_DIR/test_clkt_packer.log"
python3 -m unittest discover -s scripts -p "test_clkt_*.py" | tee "$OUT_DIR/test_clkt_python.log"
log_budget "stage0_build"

echo "=== [STAGE 1] Prepare/Verify 6-Lang Prose, 30-Dir Bridges & Holdout Facts ==="
if [ -f "$WORK_DATA/arm_A_seed42/manifest.json" ] && [ -f "$WORK_DATA/arm_C_seed42/manifest.json" ]; then
    echo "[DATA] Using pre-built & pre-audited local Disk D: bundle in $WORK_DATA (0 HF streaming!)"
    for arm in arm_A_seed42 arm_C_seed42; do
        for b in english japanese indonesian korean chinese arabic; do
            mkdir -p "$WORK_DATA/$arm/corpus/$b"
            ln -sf "$(pwd)/$WORK_DATA/warmstart_corpus/$b/local_prose.txt" "$WORK_DATA/$arm/corpus/$b/local_prose.txt"
        done
    done
else
    python3 -m pip install -q --no-input datasets 2>/dev/null || python3 -m pip install -q --no-input --break-system-packages datasets 2>/dev/null || true
    python3 scripts/prepare_clkt_proof_data.py \
        --work_root "$WORK_DATA" \
        --mb_per_lang "$MB_PER_LANG" \
        --n_exposed "$N_EXPOSED" \
        --n_unseen "$N_UNSEEN" \
        --fact_budget_pct "$FACT_BUDGET_PCT" \
        --fact_max_repeats "$FACT_MAX_REPEATS" \
        --arm_tokens "$ARM_TOKENS" \
        --seeds 42,43 \
        --arch_config "$ARCH_CFG" | tee "$OUT_DIR/data_prep.log"
fi
log_budget "stage1_data"

echo "=== [STAGE 2] Shared Warm-Start (1x Base Model on 6-Lang General Prose) ==="
WARM_CKPT="$OUT_DIR/ckpt_warmstart"
mkdir -p "$WARM_CKPT"
./build/train_pretrain_cuda \
    --arch_config "$ARCH_CFG" \
    --data_dir "$WORK_DATA/warmstart_corpus" \
    --vocab_dir "$VOCAB_DIR" \
    --checkpoint_dir "$WARM_CKPT" \
    --optimizer muon --lr_schedule wsd \
    --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 65536 \
    --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
    --lr "$LR" --grad_clip 0.5 --safety light \
    --max_tokens 2000000 --seed 42 --log_every 5 --save_every 500 \
    --eval_every_tokens 0 | tee "$OUT_DIR/warmstart_probe.log"

MEASURED_TPS=$(python3 -c "
import re, pathlib
txt = pathlib.Path('$OUT_DIR/warmstart_probe.log').read_text(errors='ignore')
vals = []
for m in re.finditer(r'([0-9.]+)([KM])\s+tok/s', txt):
    v = float(m.group(1)) * (1e6 if m.group(2)=='M' else 1e3)
    if v > 500: vals.append(v)
print(int(vals[-1]) if vals else 25000)
")
echo "[THROUGHPUT] Measured proxy 116M tok/s = ${MEASURED_TPS}" | tee -a "$OUT_DIR/budget.log"

REM_SEC=$(budget_remaining_sec)
# Reserve 15 min (900s) for persistent-worker eval + packaging + download
TRAIN_SEC=$(( REM_SEC > 1200 ? REM_SEC - 900 : 300 ))
AUTO_WARM=$(python3 -c "print(min(int('$WARM_TOKENS'), max(12000000, int($TRAIN_SEC * 0.48 * $MEASURED_TPS))))")
AUTO_ARM=$(python3 -c "print(min(int('$ARM_TOKENS'), max(6000000, int($TRAIN_SEC * 0.24 * $MEASURED_TPS))))")
echo "[AUTO-SIZE] rem_sec=${REM_SEC}s -> warm_tokens=${AUTO_WARM}, arm_tokens=${AUTO_ARM}" | tee -a "$OUT_DIR/budget.log"

if [ "$AUTO_ARM" != "$ARM_TOKENS" ] && [ ! -f "$WORK_DATA/warmstart_corpus/english/local_prose.txt" ]; then
    python3 scripts/prepare_clkt_proof_data.py \
        --work_root "$WORK_DATA" \
        --mb_per_lang "$MB_PER_LANG" \
        --n_exposed "$N_EXPOSED" \
        --n_unseen "$N_UNSEEN" \
        --fact_budget_pct "$FACT_BUDGET_PCT" \
        --fact_max_repeats "$FACT_MAX_REPEATS" \
        --arm_tokens "$AUTO_ARM" \
        --seeds 42,43 \
        --arch_config "$ARCH_CFG" | tee -a "$OUT_DIR/data_prep.log"
fi

./build/train_pretrain_cuda \
    --arch_config "$ARCH_CFG" \
    --data_dir "$WORK_DATA/warmstart_corpus" \
    --vocab_dir "$VOCAB_DIR" \
    --checkpoint_dir "$WARM_CKPT" \
    --optimizer muon --lr_schedule wsd \
    --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 65536 \
    --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
    --lr "$LR" --grad_clip 0.5 --safety light \
    --max_tokens "$AUTO_WARM" --seed 42 --resume --log_every 20 --save_every 500 \
    --eval_every_tokens 0 | tee "$OUT_DIR/warmstart_train.log"
log_budget "stage2_warmstart"

run_fork_arm() {
    local code="$1"
    local seed="$2"
    local arm_dir="$WORK_DATA/arm_${code}_seed${seed}"
    local ckpt_dir="$OUT_DIR/ckpt_arm_${code}_seed${seed}"
    rm -rf "$ckpt_dir"
    mkdir -p "$ckpt_dir"
    # Fork IDENTICAL weights from shared warm-start via --init_from (cold optimizer, step=0, fresh sampler)
    local mpath="$arm_dir/manifest.json"
    local arm_toks
    arm_toks=$(python3 -c "import json; print(json.load(open('$mpath'))['total_tokens'])")
    local arm_cur
    arm_cur=$(python3 -c "import json; print(json.load(open('$mpath'))['curriculum'])")

    echo "=== [STAGE 3] Training Fork Arm ${code} (seed=${seed}, tokens=${arm_toks}) ==="
    ./build/train_pretrain_cuda \
        --arch_config "$ARCH_CFG" \
        --data_dir "$arm_dir/corpus" \
        --vocab_dir "$VOCAB_DIR" \
        --checkpoint_dir "$ckpt_dir" \
        --init_from "$WARM_CKPT/ckpt_pretrain_final.safetensors" \
        --clkt_manifest "$mpath" \
        --optimizer muon --lr_schedule wsd \
        --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 65536 \
        --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
        --lr 3e-4 --grad_clip 0.5 --safety light \
        --max_tokens "$arm_toks" --curriculum "$arm_cur" \
        --seed "$seed" --log_every 20 --save_every 500 \
        --eval_every_tokens 0 | tee "$OUT_DIR/train_arm_${code}_seed${seed}.log"
    log_budget "stage3_arm_${code}_seed${seed}"
}

run_fork_arm "A" 42
run_fork_arm "C" 42

echo "=== [STAGE 4] Closed-Book Completion Eval (Arm A vs Arm C) & Evidence-QA ==="
failed=0
run_required() {
    local log=$1
    shift
    local -a rc
    if "$@" 2>&1 | tee "$log"; then
        return 0
    else
        rc=("${PIPESTATUS[@]}")
    fi
    printf 'evaluation rc=%s, log rc=%s (%s)\n' "${rc[0]}" "${rc[1]}" "$log" >&2
    failed=1
}

require_nonempty_file() {
    local path=$1
    if [[ ! -s "$path" ]]; then
        printf 'missing or empty required artifact: %s\n' "$path" >&2
        failed=1
    fi
}

require_nonempty_glob() {
    local dir=$1
    local pattern=$2
    local found=0
    local f
    shopt -s nullglob
    for f in "$dir"/$pattern; do
        if [[ -s "$f" ]]; then
            found=1
            break
        fi
    done
    shopt -u nullglob
    if (( found == 0 )); then
        printf 'missing or empty required artifact matching: %s/%s\n' "$dir" "$pattern" >&2
        failed=1
    fi
}

run_required "$OUT_DIR/eval_A.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_A_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_600/dev_probes.jsonl" \
        --unseen "$WORK_DATA/eval_600/unseen.jsonl" \
        --prompt_mode completion \
        --max_tokens 24 \
        --persistent_infer --workers "$EVAL_WORKERS" --infer_ctx 512 \
        --out "$OUT_DIR/eval_arm_A_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

cmp_args_C=()
[[ -s "$OUT_DIR/eval_arm_A_seed42/predictions.jsonl" ]] && cmp_args_C+=(--compare_predictions "$OUT_DIR/eval_arm_A_seed42/predictions.jsonl")

run_required "$OUT_DIR/eval_C.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_600/dev_probes.jsonl" \
        --unseen "$WORK_DATA/eval_600/unseen.jsonl" \
        ${cmp_args_C[@]+"${cmp_args_C[@]}"} \
        --prompt_mode completion \
        --max_tokens 24 \
        --persistent_infer --workers "$EVAL_WORKERS" --infer_ctx 512 \
        --out "$OUT_DIR/eval_arm_C_vs_A_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

run_required "$OUT_DIR/eval_evidence_A.log" \
    python3 scripts/eval_ntp_phase.py \
        --mode clkt_evidence \
        --suite eval_data/clkt/evidence_qa_6lang.jsonl \
        --model "$OUT_DIR/ckpt_arm_A_seed42/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --infer_bin ./build_infer/infer --seq 4096 --max_tokens 24 \
        --ckpt_dir "$OUT_DIR/ckpt_arm_A_seed42"

run_required "$OUT_DIR/eval_evidence_C.log" \
    python3 scripts/eval_ntp_phase.py \
        --mode clkt_evidence \
        --suite eval_data/clkt/evidence_qa_6lang.jsonl \
        --model "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --infer_bin ./build_infer/infer --seq 4096 --max_tokens 24 \
        --ckpt_dir "$OUT_DIR/ckpt_arm_C_seed42"

log_budget "stage4_eval_seed42"

echo "=== [STAGE 4b] Auditing Required Artifacts ==="
for req in \
    "$OUT_DIR/eval_arm_A_seed42/summary.json" \
    "$OUT_DIR/eval_arm_A_seed42/predictions.jsonl" \
    "$OUT_DIR/eval_arm_A_seed42/unseen_predictions.jsonl" \
    "$OUT_DIR/eval_arm_A_seed42/matrix.csv" \
    "$OUT_DIR/eval_arm_C_vs_A_seed42/summary.json" \
    "$OUT_DIR/eval_arm_C_vs_A_seed42/predictions.jsonl" \
    "$OUT_DIR/eval_arm_C_vs_A_seed42/unseen_predictions.jsonl" \
    "$OUT_DIR/eval_arm_C_vs_A_seed42/matrix.csv" \
    "$WORK_DATA/arm_A_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_C_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_A_seed42/manifest.json" \
    "$WORK_DATA/arm_C_seed42/manifest.json"; do
    require_nonempty_file "$req"
done
require_nonempty_glob "$OUT_DIR/ckpt_arm_A_seed42/eval_reports/clkt_evidence" "clkt_evidence_*.json"
require_nonempty_glob "$OUT_DIR/ckpt_arm_C_seed42/eval_reports/clkt_evidence" "clkt_evidence_*.json"

(( failed == 0 )) || exit 1

echo "=== [STAGE 5] Packaging Proof Bundle ==="
tar -czf "$OUT_DIR/proof_bundle.tar.gz" \
    "$OUT_DIR"/*.log "$OUT_DIR"/*.txt \
    "$OUT_DIR/eval_arm_A_seed42" "$OUT_DIR/eval_arm_C_vs_A_seed42" \
    "$OUT_DIR/ckpt_arm_A_seed42/eval_reports" \
    "$OUT_DIR/ckpt_arm_C_seed42/eval_reports" \
    "$WORK_DATA/arm_A_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_C_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_A_seed42/manifest.json" \
    "$WORK_DATA/arm_C_seed42/manifest.json"
log_budget "stage5_done"
echo "=== CLKT \$1.50 PROOF PIPELINE COMPLETE: $OUT_DIR/proof_bundle.tar.gz ==="
