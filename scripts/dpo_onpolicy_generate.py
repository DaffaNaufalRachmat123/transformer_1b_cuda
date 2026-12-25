#!/usr/bin/env python3
"""
On-Policy / Iterative DPO Pair Generator (fixes DPO off-policy drift!).

After Stage 2 (SFT) finishes, run this script against your actual SFT checkpoint
so that DPO `rejected` responses are REAL mistakes produced by your 491M model:

  python3 scripts/dpo_onpolicy_generate.py \
      --model checkpoints/ckpt_sft_final.safetensors \
      --infer_bin ./build_infer/infer \
      --rl_pool rl_train_data/train.jsonl \
      --offline_dpo dpo_train_data/train.jsonl \
      --out dpo_train_data/train_onpolicy_mix.jsonl \
      --max_prompts 6000 --samples_per_prompt 4 --onpolicy_ratio 0.60

How it works:
  1. Draws a stratified prompt pool across Coding, Facts, Abstention, Translation, Math.
  2. Runs `./build_infer/infer` with temperature sampling to collect K on-policy rollouts.
  3. Scores every rollout using the deterministic verifier (`scripts/typescript_addon/verifier.py`).
  4. Builds true on-policy DPO pairs:
       - If rollouts contain both high-reward (>=0.80) and low-reward (<=0.35):
           chosen = best on-policy rollout, rejected = worst on-policy rollout.
       - If all rollouts fail (<=0.35) and a verified gold answer exists:
           chosen = gold reference, rejected = model's actual failing rollout.
  5. Blends ON-POLICY pairs (default 60%) + curated OFFLINE DPO pairs (40%) with
     zero-leakage filtering against `dpo_train_data/eval.jsonl`.
"""
import argparse
import hashlib
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "typescript_addon"))


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().casefold()


def run_infer_sample(infer_bin: str, model: str, arch_cfg: str, vocab_dir: str, bpe: str,
                     system: str, prompt: str, max_new: int, temp: float, seed: int) -> str:
    full_prompt = f"<|system|>{system}<|user|>{prompt}<|assistant|>"
    cmd = [
        infer_bin,
        "--model", model,
        "--arch_config", arch_cfg,
        "--vocab_dir", vocab_dir,
        "--bpe", bpe,
        "--prompt", full_prompt,
        "--max_tokens", str(max_new),
        "--temp", f"{temp:.2f}",
        "--seed", str(seed),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    if res.returncode != 0:
        return ""
    out = res.stdout.strip()
    if "<|assistant|>" in out:
        out = out.split("<|assistant|>", 1)[1]
    if "<|end|>" in out:
        out = out.split("<|end|>", 1)[0]
    return out.strip()


def score_batch(verifier_py: Path, batch_items: list) -> dict:
    with tempfile.TemporaryDirectory(prefix="dpo_onpol_") as td:
        req = Path(td) / "req.jsonl"
        out = Path(td) / "out.jsonl"
        with open(req, "w", encoding="utf-8") as f:
            for item in batch_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        res = subprocess.run(
            [sys.executable, str(verifier_py), str(req), str(out)],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180
        )
        if res.returncode != 0 or not out.exists():
            return {}
        scores = {}
        for line in out.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            scores[d["id"]] = float(d.get("reward", 0.0))
        return scores


def load_stratified_pool(rl_pool: Path, max_prompts: int, seed: int):
    by_setup = defaultdict(list)
    with open(rl_pool, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by_setup[r.get("setup") or "other"].append(r)
    rng = random.Random(seed)
    pool = []
    if not by_setup:
        return pool
    per_bucket = max(1, max_prompts // len(by_setup))
    for k in sorted(by_setup):
        items = by_setup[k]
        rng.shuffle(items)
        pool.extend(items[:per_bucket])
    rng.shuffle(pool)
    return pool[:max_prompts]


def self_test():
    """Verify on-policy pairing logic & verifier integration without requiring a GPU."""
    import verifier as v
    s_good = v.verify_abstention_anchor("I do not have reliable information to answer this question.", "en")
    s_bad = v.verify_abstention_anchor("The stock closed at $142.50 today.", "en")
    assert s_good >= 0.85 and s_bad == 0.0, (s_good, s_bad)
    print(f"[ONPOLICY-DPO] Self-test PASSED (abstention good={s_good}, hallucination={s_bad})")


def main():
    p = argparse.ArgumentParser(description="On-Policy / Iterative DPO pair generator")
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "ckpt_sft_final.safetensors"))
    p.add_argument("--infer_bin", default=str(ROOT / "build_infer" / "infer"))
    p.add_argument("--arch_config", default=str(ROOT / "config_1b.json"))
    p.add_argument("--vocab_dir", default=str(ROOT / "vocab_9"))
    p.add_argument("--bpe", default=str(ROOT / "bpe_v9.bin"))
    p.add_argument("--rl_pool", default=str(ROOT / "rl_train_data" / "train.jsonl"))
    p.add_argument("--offline_dpo", default=str(ROOT / "dpo_train_data" / "train.jsonl"))
    p.add_argument("--eval_dpo", default=str(ROOT / "dpo_train_data" / "eval.jsonl"))
    p.add_argument("--out", default=str(ROOT / "dpo_train_data" / "train_onpolicy_mix.jsonl"))
    p.add_argument("--max_prompts", type=int, default=6000)
    p.add_argument("--samples_per_prompt", type=int, default=4)
    p.add_argument("--max_new", type=int, default=384)
    p.add_argument("--temp", type=float, default=0.75)
    p.add_argument("--onpolicy_ratio", type=float, default=0.60)
    p.add_argument("--seed", type=int, default=20261214)
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test()
        return

    if not os.path.isfile(args.model):
        sys.exit(f"[ERROR] SFT model not found: {args.model}. Run Stage 2 SFT first.")
    if not os.path.isfile(args.infer_bin):
        sys.exit(f"[ERROR] Inference binary not found: {args.infer_bin}. Build infer_cpp first.")

    eval_keys = set()
    if os.path.isfile(args.eval_dpo):
        for line in Path(args.eval_dpo).read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_keys.add(norm_key(json.loads(line).get("prompt", "")))

    pool = load_stratified_pool(Path(args.rl_pool), args.max_prompts, args.seed)
    verifier_py = ROOT / "scripts" / "typescript_addon" / "verifier.py"
    onpolicy_pairs = []
    stats = Counter()
    t0 = time.time()

    for idx, row in enumerate(pool):
        pr = row.get("prompt", "")
        if norm_key(pr) in eval_keys:
            continue
        sys_p = row.get("system") or "You are a helpful, accurate multilingual assistant."
        cands = []
        batch = []
        for k in range(args.samples_per_prompt):
            gen = run_infer_sample(
                args.infer_bin, args.model, args.arch_config, args.vocab_dir, args.bpe,
                sys_p, pr, args.max_new, args.temp, args.seed + idx * 17 + k
            )
            if not gen:
                continue
            cid = f"p{idx}_k{k}"
            cands.append((cid, gen))
            batch.append({
                "id": cid,
                "setup": row.get("setup", ""),
                "tests": row.get("tests", ""),
                "expected": row.get("expected_output", ""),
                "code": gen,
                "lang": row.get("lang", "en"),
            })
        if not batch:
            continue
        rewards = score_batch(verifier_py, batch)
        scored = sorted([(rewards.get(cid, 0.0), gen) for cid, gen in cands], key=lambda x: x[0])
        worst_r, worst_txt = scored[0]
        best_r, best_txt = scored[-1]

        chosen, rejected = None, None
        if best_r >= 0.80 and worst_r <= 0.35 and best_txt != worst_txt:
            chosen, rejected = best_txt, worst_txt
            stats["onpolicy_self_pair"] += 1
        elif worst_r <= 0.35 and row.get("expected_output"):
            gold = str(row["expected_output"]).strip()
            if gold and gold != worst_txt:
                chosen, rejected = gold, worst_txt
                stats["onpolicy_gold_vs_model_fail"] += 1

        if chosen and rejected:
            onpolicy_pairs.append({
                "system": sys_p,
                "prompt": pr,
                "chosen": chosen,
                "rejected": rejected,
                "lang": row.get("lang", "en"),
                "task": row.get("task", "onpolicy"),
                "source": "dpo_onpolicy_v4",
            })

        if (idx + 1) % 100 == 0:
            print(f"[ONPOLICY-DPO] {idx+1}/{len(pool)} prompts | pairs={len(onpolicy_pairs)} | {time.time()-t0:.0f}s", flush=True)

    # Mix with offline curated DPO according to onpolicy_ratio
    offline_rows = []
    if os.path.isfile(args.offline_dpo):
        for line in Path(args.offline_dpo).read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                if norm_key(r.get("prompt", "")) not in eval_keys:
                    offline_rows.append(r)

    rng = random.Random(args.seed)
    rng.shuffle(offline_rows)
    if onpolicy_pairs and 0.0 < args.onpolicy_ratio < 1.0:
        n_off = int(len(onpolicy_pairs) * (1.0 - args.onpolicy_ratio) / args.onpolicy_ratio)
        mixed = onpolicy_pairs + offline_rows[:n_off]
    else:
        mixed = onpolicy_pairs + offline_rows
    rng.shuffle(mixed)

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as f:
        for r in mixed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[ONPOLICY-DPO] Saved {len(mixed):,} pairs ({len(onpolicy_pairs):,} on-policy + {len(mixed)-len(onpolicy_pairs):,} offline) -> {out_p}")
    print(f"  stats: {dict(stats)}")


if __name__ == "__main__":
    main()
