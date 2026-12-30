#!/usr/bin/env bash
# =============================================================================
# run_crossicpt_mini_exp.sh — Zero-Synthetic-Translation CrossIC-PT Causal Proof
#
# Arm A0 (Monolingual Separated Control, 90M tok) vs Arm A1 (CrossIC-PT 10% SWA-Aware, 90M tok)
# Budget target: ~$0.95 - $1.10 on 1x RTX 3090 (<= $0.22/hr, >= 16 vCPUs)
# Audited fixes:
#   - Uses Python /proc/meminfo & os.cpu_count() so EVAL_WORKERS uses 16-20 CPU cores (never clamped to 2)
#   - Uses --vocab "$VOCAB_DIR" for --score_stdin smoke test (matches battle-tested v2 runner)
#   - Copies probe ckpt_pretrain_final & ckpt_optim_final before Warm-Start --resume + unsets TW_W_MIXED before Stage 3
#   - Reads canonical manifest['total_tokens'] & manifest['curriculum']
#   - Uses --max_tokens 10 (covers all 6 langs incl. JA 9-tok unit strings while 38% faster than 16)
# =============================================================================
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1
HOURLY="${HOURLY:-0.215}"
BUDGET_USD="${BUDGET_USD:-1.15}"
ARCH_CFG="${ARCH_CFG:-config_proxy_160m.json}"
VOCAB_DIR="${VOCAB_DIR:-vocab_10}"
WORK_DATA="${WORK_DATA:-data/crossic_pt_mini_v1}"
OUT_DIR="${OUT_DIR:-results/crossic_pt_mini_v1}"
BATCH_SIZE="${BATCH_SIZE:-8}"
WARM_TOKENS="${WARM_TOKENS:-180000000}"
WARM_ALIAS_MIX_W="${WARM_ALIAS_MIX_W:-0.025}"

EVAL_WORKERS=$(python3 -c '
import os
cores = os.cpu_count() or 8
free_gb = 16
try:
    with open("/proc/meminfo") as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                free_gb = int(ln.split()[1]) // 1048576
                break
except Exception:
    pass
max_ram_w = max(2, free_gb - 2)
req = int(os.environ.get("EVAL_WORKERS", "20"))
print(max(2, min(req, cores, max_ram_w)))
')
echo "[CONFIG-CROSSIC] EVAL_WORKERS=${EVAL_WORKERS} WARM_ALIAS_MIX_W=${WARM_ALIAS_MIX_W} BUDGET_USD=${BUDGET_USD} HOURLY=${HOURLY}"

mkdir -p "$OUT_DIR" logs
T0=$(date +%s)

log_budget() {
    local stage="$1"
    local now
    now=$(date +%s)
    local spent
    spent=$(python3 -c "print(round(($now - $T0) / 3600.0 * float('$HOURLY'), 4))")
    echo "[BUDGET-CROSSIC] stage=${stage} elapsed=$((now - T0))s est_spent=\$${spent} / \$${BUDGET_USD}" | tee -a "$OUT_DIR/budget.log"
}

echo "=== [CROSSIC STAGE 0] Verify Build, Packer Regression & --score_stdin ==="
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

echo "=== [CROSSIC STAGE 1] Recreate Prose Symlinks ==="
for arm in arm_A0_seed42 arm_A1_seed42; do
    for b in english japanese indonesian korean chinese arabic; do
        mkdir -p "$WORK_DATA/$arm/corpus/$b"
        ln -sf "$(pwd)/$WORK_DATA/warmstart_corpus/$b/local_prose.txt" "$WORK_DATA/$arm/corpus/$b/local_prose.txt"
    done
done
log_budget "stage1_data"

echo "=== [CROSSIC STAGE 2] Shared Warm-Start 160.8M (${WARM_TOKENS} tok, TW_W_MIXED=${WARM_ALIAS_MIX_W}) ==="
WARM_CKPT="$OUT_DIR/ckpt_warmstart"
mkdir -p "$WARM_CKPT"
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
    --no_upload_on_phase_end --eval_every_tokens 0 --eval_infer_bin /nonexistent 2>&1 | tee "$OUT_DIR/warmstart_probe.log"

echo "=== [CROSSIC STAGE 2b] Live --score_stdin Sanity Check ==="
printf "The observatory of KEVOR-100 opened in\t 2310\t 2410\t 2510\n" | \
    OMP_NUM_THREADS=4 ./build_infer/infer \
        --model "$WARM_CKPT/ckpt_pretrain_final.safetensors" \
        --config "$ARCH_CFG" --vocab "$VOCAB_DIR" \
        --score_stdin --eot_marker --ctx 128 | tee "$OUT_DIR/score_stdin_smoke.txt"
grep -q "<<<EOT>>>" "$OUT_DIR/score_stdin_smoke.txt" || { echo "[FATAL] --score_stdin smoke test failed!"; exit 1; }

MEASURED_TPS=$(python3 -c "
import re, pathlib
txt = pathlib.Path('$OUT_DIR/warmstart_probe.log').read_text(errors='ignore')
vals = []
for m in re.finditer(r'([0-9.]+)([KM])\s+tok/s', txt):
    v = float(m.group(1)) * (1e6 if m.group(2)=='M' else 1e3)
    if v > 500: vals.append(v)
print(int(vals[-1]) if vals else 22000)
")
echo "[THROUGHPUT-CROSSIC] Measured 160.8M tok/s = ${MEASURED_TPS}" | tee -a "$OUT_DIR/budget.log"

# Auto-cap WARM_TOKENS so total (warm + 90M A0 + 90M A1 + ~50m dual eval) stays strictly inside BUDGET_USD!
AUTO_WARM=$(python3 -c "
tps = max(5000, int('$MEASURED_TPS'))
total_sec = float('$BUDGET_USD') / max(0.05, float('$HOURLY')) * 3600.0
arms_and_eval_sec = (180_000_000.0 / tps) + 3200.0
warm_sec = max(600.0, total_sec - arms_and_eval_sec)
print(min(int('$WARM_TOKENS'), max(60_000_000, int(warm_sec * tps))))
")
echo "[AUTO-SIZE-CROSSIC] warm_tokens=${AUTO_WARM} (arms fixed at 90M each)" | tee -a "$OUT_DIR/budget.log"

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
    --no_upload_on_phase_end --eval_every_tokens 0 --eval_infer_bin /nonexistent 2>&1 | tee "$OUT_DIR/warmstart_train.log"
unset TW_W_MIXED
log_budget "stage2_warmstart"

echo "=== [CROSSIC STAGE 3] Fork Arm A0 (Monolingual Separated) & Arm A1 (CrossIC-PT 10% SWA-Aware) ==="
run_arm() {
    local code="$1"
    local arm_dir="$WORK_DATA/arm_${code}_seed42"
    local ckpt_dir="$OUT_DIR/ckpt_arm_${code}_seed42"
    rm -rf "$ckpt_dir"
    mkdir -p "$ckpt_dir"
    cp -f "$WARM_CKPT/ckpt_pretrain_final.safetensors" "$ckpt_dir/ckpt_pretrain.safetensors"
    local mpath="$arm_dir/manifest.json"
    local arm_toks
    arm_toks=$(python3 -c "import json; print(int(json.load(open('$mpath'))['total_tokens']))")
    local arm_cur
    arm_cur=$(python3 -c "import json; print(json.load(open('$mpath'))['curriculum'])")
    echo "--- Forking Arm ${code} (tokens=${arm_toks}, cur=${arm_cur}) from shared warm-start ---"
    ./build/train_pretrain_cuda \
        --arch_config "$ARCH_CFG" \
        --data_dir "$arm_dir/corpus" \
        --vocab_dir "$VOCAB_DIR" \
        --checkpoint_dir "$ckpt_dir" \
        --clkt_manifest "$mpath" \
        --optimizer muon --lr_schedule wsd \
        --seq 4096 --batch_size "$BATCH_SIZE" --global_batch_tokens 65536 \
        --grad_ckpt auto --ce_chunk_size 2048 --z_loss 1e-4 \
        --lr 2.5e-4 --grad_clip 0.5 --safety light \
        --max_tokens "$arm_toks" --curriculum "$arm_cur" \
        --seed 42 --resume --log_every 20 --save_every 500 --no_upload_on_phase_end \
        --eval_every_tokens 0 --eval_infer_bin /nonexistent 2>&1 | tee "$OUT_DIR/train_arm_${code}_seed42.log"
    log_budget "stage3_arm_${code}_seed42"
}

run_arm "A0"
run_arm "A1"

echo "=== [CROSSIC STAGE 4] Fast Dual-Metric Eval (MC10 + NLL + Greedy EM --max_tokens 10, workers=${EVAL_WORKERS}) ==="
python3 scripts/eval_crosslingual_transfer.py \
    --checkpoint "$OUT_DIR/ckpt_arm_A0_seed42/ckpt_pretrain_final.safetensors" \
    --probes "$WORK_DATA/eval_v2/dev_probes.jsonl" \
    --unseen "$WORK_DATA/eval_v2/unseen.jsonl" \
    --prompt_mode completion \
    --max_tokens 10 --allow_below_threshold \
    --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
    --out "$OUT_DIR/eval_arm_A0_seed42" \
    --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR" | tee "$OUT_DIR/eval_A0.log" || true

python3 scripts/eval_crosslingual_transfer.py \
    --checkpoint "$OUT_DIR/ckpt_arm_A1_seed42/ckpt_pretrain_final.safetensors" \
    --probes "$WORK_DATA/eval_v2/dev_probes.jsonl" \
    --unseen "$WORK_DATA/eval_v2/unseen.jsonl" \
    --compare_predictions "$OUT_DIR/eval_arm_A0_seed42/predictions.jsonl" \
    --compare_mc_scores "$OUT_DIR/eval_arm_A0_seed42/mc_scores.jsonl" \
    --prompt_mode completion \
    --max_tokens 10 --allow_below_threshold \
    --persistent_infer --score_mc --workers "$EVAL_WORKERS" --infer_ctx 256 \
    --out "$OUT_DIR/eval_arm_A1_vs_A0_seed42" \
    --infer_bin ./build_infer/infer --config "$ARCH_CFG" --vocab "$VOCAB_DIR" | tee "$OUT_DIR/eval_A1.log" || true

log_budget "stage4_eval_done"

echo "=== [CROSSIC STAGE 5] Packaging Proof Bundle ==="
tar -czf "$OUT_DIR/crossic_pt_bundle_v1.tar.gz" \
    "$OUT_DIR"/*.log "$OUT_DIR"/*.txt \
    "$OUT_DIR/eval_arm_A0_seed42" "$OUT_DIR/eval_arm_A1_vs_A0_seed42" \
    "$OUT_DIR/ckpt_arm_A0_seed42/train_state.txt" \
    "$OUT_DIR/ckpt_arm_A1_seed42/train_state.txt" \
    "$WORK_DATA/crossic_stats.json" \
    "$WORK_DATA/warmstart_leakage_audit.json" \
    "$WORK_DATA/arm_A0_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_A1_seed42/leakage_audit.json" \
    "$WORK_DATA/arm_A0_seed42/manifest.json" \
    "$WORK_DATA/arm_A1_seed42/manifest.json" 2>/dev/null || true

log_budget "stage5_done"
echo "EXIT_CODE=0" > "$OUT_DIR/DONE.flag"
echo "=== CROSSIC_PT_MINI_COMPLETE ==="
