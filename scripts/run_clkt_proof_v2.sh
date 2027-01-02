#!/usr/bin/env bash
# =============================================================================
# run_clkt_proof_v2.sh — End-to-End CLKT v2 Causal Proof (160.8M Proxy, <=$1.45)
#
# Uses pre-built & pre-audited local Disk D: bundle (`data/clkt_proof_v2`):
#   - Shared Warm-Start (180M tok): 12MB/lang 6-lang prose + pure Track-2 entity aliases (0 fact values!)
#   - Fork Arm A (90M tok): unpaired control + locked 6-paraphrase fact shards (Track 1 + Track 2)
#   - Fork Arm C (90M tok): paired 30-dir + relation/code-switch 10% + identical locked fact shards
#   - Dual-Metric Eval: Continuous NLL + 10-way MC (--score_stdin) + Greedy Exact Match + Evidence-QA (4K/8K) + NTP
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1
HOURLY="${HOURLY:-0.215}"
BUDGET_USD="${BUDGET_USD:-1.32}"
ARCH_CFG="${ARCH_CFG:-config_proxy_160m.json}"
VOCAB_DIR="${VOCAB_DIR:-vocab_10}"
WORK_DATA="${WORK_DATA:-data/clkt_proof_v2}"
OUT_DIR="${OUT_DIR:-results/clkt_proof_v2}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WARM_TOKENS="${WARM_TOKENS:-180000000}"
WARM_ALIAS_MIX_W="${WARM_ALIAS_MIX_W:-0.025}"
EVAL_WORKERS="${EVAL_WORKERS:-16}"
# Cap EVAL_WORKERS safely by CPU cores and available RAM (~0.75 GB per 160M FP32 worker)
AVAIL_CORES=$(nproc 2>/dev/null || echo 8)
FREE_GB=$(awk '/MemAvailable/ {printf "%d", $2/1048576}' /proc/meminfo 2>/dev/null || echo 16)
MAX_RAM_WORKERS=$(( FREE_GB > 3 ? (FREE_GB - 2) : 2 ))
if [ "$EVAL_WORKERS" -gt "$AVAIL_CORES" ]; then EVAL_WORKERS="$AVAIL_CORES"; fi
if [ "$EVAL_WORKERS" -gt "$MAX_RAM_WORKERS" ]; then EVAL_WORKERS="$MAX_RAM_WORKERS"; fi
if [ "$EVAL_WORKERS" -lt 2 ]; then EVAL_WORKERS=2; fi
NTP_OMP_THREADS=$(( AVAIL_CORES < 16 ? AVAIL_CORES : 16 ))
echo "[CONFIG-V2] EVAL_WORKERS=${EVAL_WORKERS} NTP_OMP_THREADS=${NTP_OMP_THREADS} WARM_ALIAS_MIX_W=${WARM_ALIAS_MIX_W} BUDGET_USD=${BUDGET_USD} HOURLY=${HOURLY}"

mkdir -p "$OUT_DIR" logs
T0=$(date +%s)

log_budget() {
    local stage="$1"
    local now
    now=$(date +%s)
    local spent
    spent=$(python3 -c "print(round(($now - $T0) / 3600.0 * float('$HOURLY'), 4))")
    echo "[BUDGET-V2] stage=${stage} elapsed=$((now - T0))s est_spent=\$${spent} / \$${BUDGET_USD}" | tee -a "$OUT_DIR/budget.log"
}

echo "=== [V2 STAGE 0] Verify Build, Packer Regression & --score_stdin ==="
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv | tee "$OUT_DIR/gpu_info.txt"
python3 scripts/check_arch.py "$ARCH_CFG" --seq 4096 --vram 24 | tee "$OUT_DIR/arch_check.txt"
bash scripts/build_cuda.sh
cmake --build build --target dataset_check test_clkt_packer train_pretrain_cuda -j8
mkdir -p build_infer
c++ -O3 -ffast-math -march=native -fopenmp -std=c++17 \
    -I. -Itransformer -Ibpe \
    tools/infer.cpp transformer/transformer.cpp transformer/model_config.cpp bpe/bpe_tokenizer.cpp \
    -o build_infer/infer -lpthread
./build/test_clkt_packer | tee "$OUT_DIR/test_clkt_packer.log"
log_budget "stage0_build"

echo "=== [V2 STAGE 1] Recreate Prose Symlinks for Pre-Audited Bundle ==="
for arm in arm_A_seed42 arm_C_seed42; do
    for b in english japanese indonesian korean chinese arabic; do
        mkdir -p "$WORK_DATA/$arm/corpus/$b"
        ln -sf "$(pwd)/$WORK_DATA/warmstart_corpus/$b/local_prose.txt" "$WORK_DATA/$arm/corpus/$b/local_prose.txt"
    done
done
log_budget "stage1_data"

echo "=== [V2 STAGE 2] Shared Warm-Start 160.8M (Prose + Pure Track-2 Entity Aliases @ TW_W_MIXED=${WARM_ALIAS_MIX_W}) ==="
WARM_CKPT="$OUT_DIR/ckpt_warmstart"
mkdir -p "$WARM_CKPT"
# 2M-token throughput probe first (with TW_W_MIXED active so entity_aliases_only.txt is sampled!)
TW_W_MIXED="$WARM_ALIAS_MIX_W" ./build/train_pretrain_cuda \
    --arch_config "$ARCH_CFG" \
    --data_dir "$WORK_DATA/warmstart_corpus" \
    --vocab_dir "$VOCAB_DIR" \
    --checkpoint_dir "$WARM_CKPT" \
    --optimizer muon --lr_schedule wsd \
    --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 65536 \
    --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
    --lr 5e-4 --grad_clip 0.5 --safety light \
    --max_tokens 2000000 --seed 42 --log_every 5 --save_every 500 \
    --no_upload_on_phase_end --eval_every_tokens 0 --eval_infer_bin /nonexistent | tee "$OUT_DIR/warmstart_probe.log"

# Immediate 2-second live sanity test of --score_stdin on probe checkpoint (fail-fast BEFORE full run!)
echo "=== [V2 STAGE 2b] Live --score_stdin Sanity Check ==="
printf "The observatory of KEVOR-100 opened in\t 2310\t 2410\t 2510\n" | \
    OMP_NUM_THREADS=4 ./build_infer/infer \
        --model "$WARM_CKPT/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --score_stdin --eot_marker --ctx 128 | tee "$OUT_DIR/score_stdin_smoke.txt"
grep -q "<<<EOT>>>" "$OUT_DIR/score_stdin_smoke.txt"

MEASURED_TPS=$(python3 -c "
import re, pathlib
txt = pathlib.Path('$OUT_DIR/warmstart_probe.log').read_text(errors='ignore')
vals = []
for m in re.finditer(r'([0-9.]+)([KM])\s+tok/s', txt):
    v = float(m.group(1)) * (1e6 if m.group(2)=='M' else 1e3)
    if v > 500: vals.append(v)
print(int(vals[-1]) if vals else 22000)
")
echo "[THROUGHPUT-V2] Measured 160.8M tok/s = ${MEASURED_TPS}" | tee -a "$OUT_DIR/budget.log"

# Auto-cap WARM_TOKENS so total (warm + 90M A + 90M C + 18m eval) stays strictly inside BUDGET_USD!
AUTO_WARM=$(python3 -c "
tps = max(5000, int('$MEASURED_TPS'))
total_sec = float('$BUDGET_USD') / max(0.05, float('$HOURLY')) * 3600.0
arms_sec = (180_000_000.0 / tps) + 1080.0
warm_sec = max(600.0, total_sec - arms_sec)
print(min(int('$WARM_TOKENS'), max(60_000_000, int(warm_sec * tps))))
")
echo "[AUTO-SIZE-V2] warm_tokens=${AUTO_WARM} (arms fixed at 90M each from pre-audited manifests)" | tee -a "$OUT_DIR/budget.log"

cp -f "$WARM_CKPT/ckpt_pretrain_final.safetensors" "$WARM_CKPT/ckpt_pretrain.safetensors"
cp -f "$WARM_CKPT/ckpt_optim_final.safetensors" "$WARM_CKPT/ckpt_optim.safetensors"
TW_W_MIXED="$WARM_ALIAS_MIX_W" ./build/train_pretrain_cuda \
    --arch_config "$ARCH_CFG" \
    --data_dir "$WORK_DATA/warmstart_corpus" \
    --vocab_dir "$VOCAB_DIR" \
    --checkpoint_dir "$WARM_CKPT" \
    --optimizer muon --lr_schedule wsd \
    --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 65536 \
    --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
    --lr 5e-4 --grad_clip 0.5 --safety light \
    --max_tokens "$AUTO_WARM" --seed 42 --resume --log_every 20 --save_every 500 \
    --no_upload_on_phase_end --eval_every_tokens 0 --eval_infer_bin /nonexistent | tee "$OUT_DIR/warmstart_train.log"
unset TW_W_MIXED
log_budget "stage2_warmstart"

run_fork_arm() {
    local code="$1"
    local seed="$2"
    local arm_dir="$WORK_DATA/arm_${code}_seed${seed}"
    local ckpt_dir="$OUT_DIR/ckpt_arm_${code}_seed${seed}"
    rm -rf "$ckpt_dir"
    mkdir -p "$ckpt_dir"
    local mpath="$arm_dir/manifest.json"
    local arm_toks
    arm_toks=$(python3 -c "import json; print(json.load(open('$mpath'))['total_tokens'])")
    local arm_cur
    arm_cur=$(python3 -c "import json; print(json.load(open('$mpath'))['curriculum'])")

    echo "=== [V2 STAGE 3] Training Fork Arm ${code} (seed=${seed}, tokens=${arm_toks}) ==="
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
        --lr 2.5e-4 --grad_clip 0.5 --safety light \
        --max_tokens "$arm_toks" --curriculum "$arm_cur" \
        --seed "$seed" --log_every 20 --save_every 500 \
        --no_upload_on_phase_end --eval_every_tokens 0 --eval_infer_bin /nonexistent | tee "$OUT_DIR/train_arm_${code}_seed${seed}.log"
    log_budget "stage3_arm_${code}_seed${seed}"
}

run_fork_arm "A" 42
run_fork_arm "C" 42

echo "=== [V2 STAGE 4] Dual-Metric Eval (MC10 + NLL + Greedy EM Matched & Paraphrased + Evidence-QA + NTP) ==="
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
        --probes "$WORK_DATA/eval_v2/dev_probes.jsonl" \
        --unseen "$WORK_DATA/eval_v2/unseen.jsonl" \
        --prompt_mode completion \
        --max_tokens 16 \
        --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
        --out "$OUT_DIR/eval_arm_A_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

cmp_args_C=()
[[ -s "$OUT_DIR/eval_arm_A_seed42/predictions.jsonl" ]] && cmp_args_C+=(--compare_predictions "$OUT_DIR/eval_arm_A_seed42/predictions.jsonl")
[[ -s "$OUT_DIR/eval_arm_A_seed42/mc_scores.jsonl" ]] && cmp_args_C+=(--compare_mc_scores "$OUT_DIR/eval_arm_A_seed42/mc_scores.jsonl")

run_required "$OUT_DIR/eval_C.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_v2/dev_probes.jsonl" \
        --unseen "$WORK_DATA/eval_v2/unseen.jsonl" \
        ${cmp_args_C[@]+"${cmp_args_C[@]}"} \
        --prompt_mode completion \
        --max_tokens 16 \
        --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
        --out "$OUT_DIR/eval_arm_C_vs_A_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

# Paraphrased prompt evaluation (Allen-Zhu & Li extraction test!)
run_required "$OUT_DIR/eval_A_para.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_A_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_v2/dev_probes.jsonl" \
        --unseen "$WORK_DATA/eval_v2/unseen.jsonl" \
        --prompt_mode completion_paraphrased \
        --max_tokens 16 \
        --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
        --out "$OUT_DIR/eval_arm_A_para_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

cmp_args_C_para=()
[[ -s "$OUT_DIR/eval_arm_A_para_seed42/predictions.jsonl" ]] && cmp_args_C_para+=(--compare_predictions "$OUT_DIR/eval_arm_A_para_seed42/predictions.jsonl")
[[ -s "$OUT_DIR/eval_arm_A_para_seed42/mc_scores.jsonl" ]] && cmp_args_C_para+=(--compare_mc_scores "$OUT_DIR/eval_arm_A_para_seed42/mc_scores.jsonl")

run_required "$OUT_DIR/eval_C_para.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_v2/dev_probes.jsonl" \
        --unseen "$WORK_DATA/eval_v2/unseen.jsonl" \
        ${cmp_args_C_para[@]+"${cmp_args_C_para[@]}"} \
        --prompt_mode completion_paraphrased \
        --max_tokens 16 \
        --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
        --out "$OUT_DIR/eval_arm_C_para_vs_A_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

# Held-out test_probes.jsonl (180 independent facts: matched MC10 + Greedy EM confirmation!)
run_required "$OUT_DIR/eval_A_test.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_A_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_v2/test_probes.jsonl" \
        --prompt_mode completion \
        --max_tokens 16 \
        --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
        --out "$OUT_DIR/eval_arm_A_test_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

cmp_args_C_test=()
[[ -s "$OUT_DIR/eval_arm_A_test_seed42/predictions.jsonl" ]] && cmp_args_C_test+=(--compare_predictions "$OUT_DIR/eval_arm_A_test_seed42/predictions.jsonl")
[[ -s "$OUT_DIR/eval_arm_A_test_seed42/mc_scores.jsonl" ]] && cmp_args_C_test+=(--compare_mc_scores "$OUT_DIR/eval_arm_A_test_seed42/mc_scores.jsonl")

run_required "$OUT_DIR/eval_C_test.log" \
    python3 scripts/eval_crosslingual_transfer.py \
        --strict_gate \
        --checkpoint "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --probes "$WORK_DATA/eval_v2/test_probes.jsonl" \
        ${cmp_args_C_test[@]+"${cmp_args_C_test[@]}"} \
        --prompt_mode completion \
        --max_tokens 16 \
        --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
        --out "$OUT_DIR/eval_arm_C_test_vs_A_seed42" \
        --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR"

# Evidence-QA 4K on Arm A & Arm C + NTP 6-lang on Arm C (use multi-threaded OpenMP for single-process 4K prefill!)
run_required "$OUT_DIR/eval_evidence_A_4k.log" \
    env OMP_NUM_THREADS="$NTP_OMP_THREADS" python3 scripts/eval_ntp_phase.py \
        --mode clkt_evidence --suite eval_data/clkt/evidence_qa_6lang.jsonl \
        --model "$OUT_DIR/ckpt_arm_A_seed42/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --infer_bin ./build_infer/infer --seq 4096 --max_tokens 20 \
        --ckpt_dir "$OUT_DIR/ckpt_arm_A_seed42"

run_required "$OUT_DIR/eval_evidence_C_4k.log" \
    env OMP_NUM_THREADS="$NTP_OMP_THREADS" python3 scripts/eval_ntp_phase.py \
        --mode clkt_evidence --suite eval_data/clkt/evidence_qa_6lang.jsonl \
        --model "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --infer_bin ./build_infer/infer --seq 4096 --max_tokens 20 \
        --ckpt_dir "$OUT_DIR/ckpt_arm_C_seed42"

run_required "$OUT_DIR/eval_ntp_C_4k.log" \
    env OMP_NUM_THREADS="$NTP_OMP_THREADS" python3 scripts/eval_ntp_phase.py \
        --mode ntp --suite eval_data/ntp_6lang_domains.jsonl \
        --model "$OUT_DIR/ckpt_arm_C_seed42/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --infer_bin ./build_infer/infer --seq 4096 --max_tokens 16 \
        --ckpt_dir "$OUT_DIR/ckpt_arm_C_seed42"

log_budget "stage4_eval_done"

echo "=== [V2 STAGE 4b] Auditing Required Artifacts ==="
for ed in \
    "$OUT_DIR/eval_arm_A_seed42" \
    "$OUT_DIR/eval_arm_C_vs_A_seed42" \
    "$OUT_DIR/eval_arm_A_para_seed42" \
    "$OUT_DIR/eval_arm_C_para_vs_A_seed42" \
    "$OUT_DIR/eval_arm_A_test_seed42" \
    "$OUT_DIR/eval_arm_C_test_vs_A_seed42"; do
    require_nonempty_file "$ed/summary.json"
    require_nonempty_file "$ed/predictions.jsonl"
    require_nonempty_file "$ed/mc_scores.jsonl"
    require_nonempty_file "$ed/mc_summary.json"
    require_nonempty_file "$ed/matrix.csv"
done
for ed in \
    "$OUT_DIR/eval_arm_A_seed42" \
    "$OUT_DIR/eval_arm_C_vs_A_seed42" \
    "$OUT_DIR/eval_arm_A_para_seed42" \
    "$OUT_DIR/eval_arm_C_para_vs_A_seed42"; do
    require_nonempty_file "$ed/unseen_predictions.jsonl"
done
for req in \
    "$WORK_DATA/warmstart_leakage_audit.json" \
    "$WORK_DATA/arm_A_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_C_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_A_seed42/manifest.json" \
    "$WORK_DATA/arm_C_seed42/manifest.json"; do
    require_nonempty_file "$req"
done
require_nonempty_glob "$OUT_DIR/ckpt_arm_A_seed42/eval_reports/clkt_evidence" "clkt_evidence_*.json"
require_nonempty_glob "$OUT_DIR/ckpt_arm_C_seed42/eval_reports/clkt_evidence" "clkt_evidence_*.json"
require_nonempty_glob "$OUT_DIR/ckpt_arm_C_seed42/eval_reports" "ntp_phase_*.json"

(( failed == 0 )) || exit 1

echo "=== [V2 STAGE 5] Packaging Proof Bundle v2 ==="
tar -czf "$OUT_DIR/proof_bundle_v2.tar.gz" \
    "$OUT_DIR"/*.log "$OUT_DIR"/*.txt \
    "$OUT_DIR/eval_arm_A_seed42" "$OUT_DIR/eval_arm_C_vs_A_seed42" \
    "$OUT_DIR/eval_arm_A_para_seed42" "$OUT_DIR/eval_arm_C_para_vs_A_seed42" \
    "$OUT_DIR/eval_arm_A_test_seed42" "$OUT_DIR/eval_arm_C_test_vs_A_seed42" \
    "$OUT_DIR/ckpt_arm_A_seed42/eval_reports" \
    "$OUT_DIR/ckpt_arm_C_seed42/eval_reports" \
    "$WORK_DATA/warmstart_leakage_audit.json" \
    "$WORK_DATA/arm_A_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_C_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_A_seed42/manifest.json" \
    "$WORK_DATA/arm_C_seed42/manifest.json"
log_budget "stage5_done"
echo "=== CLKT_V2_PROOF_COMPLETE ==="
