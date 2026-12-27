#!/usr/bin/env python3
"""
On-Policy / Iterative DPO Pair Generator (fixes DPO off-policy drift!).

After Stage 2 (SFT) finishes, run this script against your actual SFT checkpoint
so that DPO `rejected` responses are REAL mistakes produced by your Tier A 1.37B model:

  python3 scripts/dpo_onpolicy_generate.py \
      --model checkpoints/ckpt_sft_final.safetensors \
      --infer_bin ./build_infer/infer \
      --arch_config config_1b.json \
      --vocab_dir vocab_10 \
      --rl_pool rl_train_data/train.jsonl \
      --offline_dpo dpo_train_data/train.jsonl \
      --out dpo_train_data/train_onpolicy_mix.jsonl \
      --max_prompts 6000 --samples_per_prompt 4 --onpolicy_ratio 0.60

How it works:
  1. Draws a stratified prompt pool across Coding, Facts, Abstention, Translation, Math
     (redistributing leftover quota when small buckets exhaust early).
  2. Runs `./build_infer/infer` using exact supported flags (`--model`, `--config`,
     `--vocab`, `--max_tokens`, `--temperature`), keeping a persistent `--stdin
     --eot_marker` worker alive for single-line prompts (avoiding thousands of 2.7 GB
     checkpoint reloads) and falling back to single-shot `--prompt` for multi-line prompts.
  3. Scores every rollout using the deterministic verifier (`scripts/typescript_addon/verifier.py`).
  4. Builds true on-policy DPO pairs:
       - If rollouts contain both high-reward (>=0.80) and low-reward (<=0.35):
           chosen = best on-policy rollout, rejected = worst on-policy rollout.
       - If all rollouts fail (<=0.35) AND a verified full assistant gold response
         exists (`gold_response` or `chosen` field — NEVER raw stdout `expected_output`):
           chosen = gold_response, rejected = model's actual failing rollout.
  5. Persists on-policy pairs incrementally (`--resume` safe) and blends ON-POLICY pairs
     (default 60%) + curated OFFLINE DPO pairs (40%) with zero-leakage filtering against
     `dpo_train_data/eval.jsonl`.
"""
import argparse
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

EOT_SENTINEL = "<|EOT|>"


def norm_key(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().casefold()


def clean_generation(raw: str) -> str:
    out = (raw or "").strip()
    if "<|assistant|>" in out:
        # Use rsplit so a prompt mentioning "<|assistant|>" does not truncate output
        out = out.rsplit("<|assistant|>", 1)[1]
    if "<|end|>" in out:
        out = out.split("<|end|>", 1)[0]
    if EOT_SENTINEL in out:
        out = out.split(EOT_SENTINEL, 1)[0]
    return out.strip()


class InferRunner:
    """Drives `tools/infer` with exact valid CLI flags and optional persistent --stdin worker."""

    def __init__(self, infer_bin: str, model: str, arch_cfg: str, vocab_dir: str,
                 max_new: int, temp: float, timeout: float = 120.0):
        self.infer_bin = infer_bin
        self.model = model
        self.arch_cfg = arch_cfg
        self.vocab_dir = vocab_dir
        self.max_new = max_new
        self.temp = temp
        self.timeout = timeout
        self.proc = None
        self.consecutive_failures = 0

    def _base_cmd(self):
        return [
            self.infer_bin,
            "--model", self.model,
            "--config", self.arch_cfg,
            "--vocab", self.vocab_dir,
            "--max_tokens", str(self.max_new),
            "--temperature", f"{self.temp:.4f}",
        ]

    def _ensure_worker(self):
        if self.proc is not None and self.proc.poll() is None:
            return True
        self.close()
        cmd = self._base_cmd() + ["--stdin", "--eot_marker"]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        return self.proc.poll() is None

    def close(self):
        if self.proc is not None:
            try:
                if self.proc.stdin:
                    self.proc.stdin.close()
                self.proc.terminate()
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None

    def sample(self, system: str, prompt: str) -> str:
        full_prompt = f"<|system|>{system}<|user|>{prompt}<|assistant|>"
        # Use persistent --stdin worker when prompt has no embedded newlines
        if "\n" not in full_prompt and "\r" not in full_prompt:
            if self._ensure_worker():
                try:
                    assert self.proc is not None and self.proc.stdin and self.proc.stdout
                    self.proc.stdin.write(full_prompt + "\n")
                    self.proc.stdin.flush()
                    chunks = []
                    t_start = time.monotonic()
                    while True:
                        line = self.proc.stdout.readline()
                        if not line:
                            rc = self.proc.poll()
                            err = self.proc.stderr.read() if self.proc.stderr else ""
                            self.close()
                            raise RuntimeError(f"infer --stdin exited unexpectedly (rc={rc}): {err.strip()}")
                        if EOT_SENTINEL in line:
                            chunks.append(line.split(EOT_SENTINEL, 1)[0])
                            break
                        chunks.append(line)
                        if time.monotonic() - t_start > self.timeout:
                            self.close()
                            print("[ONPOLICY-DPO][WARN] infer --stdin timed out; restarted worker",
                                  file=sys.stderr, flush=True)
                            return ""
                    self.consecutive_failures = 0
                    return clean_generation("".join(chunks))
                except RuntimeError as e:
                    self.consecutive_failures += 1
                    print(f"[ONPOLICY-DPO][ERROR] {e}", file=sys.stderr, flush=True)
                    if self.consecutive_failures >= 3:
                        raise
                    return ""

        # Fallback: single-shot --prompt (handles multi-line prompts cleanly)
        cmd = self._base_cmd() + ["--prompt", full_prompt]
        try:
            res = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            print("[ONPOLICY-DPO][WARN] infer single-shot timed out — skipping sample",
                  file=sys.stderr, flush=True)
            return ""

        if res.returncode != 0:
            self.consecutive_failures += 1
            err_msg = (res.stderr or "").strip().splitlines()[-3:]
            print(f"[ONPOLICY-DPO][ERROR] infer failed (rc={res.returncode}): {' | '.join(err_msg)}",
                  file=sys.stderr, flush=True)
            if self.consecutive_failures >= 3:
                raise RuntimeError(
                    f"infer failed {self.consecutive_failures} consecutive times "
                    f"(last rc={res.returncode}): {' | '.join(err_msg)}"
                )
            return ""

        self.consecutive_failures = 0
        return clean_generation(res.stdout)


def score_batch(verifier_py: Path, batch_items: list) -> dict:
    with tempfile.TemporaryDirectory(prefix="dpo_onpol_") as td:
        req = Path(td) / "req.jsonl"
        out = Path(td) / "out.jsonl"
        with open(req, "w", encoding="utf-8") as f:
            for item in batch_items:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        try:
            res = subprocess.run(
                [sys.executable, str(verifier_py), str(req), str(out)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", errors="replace", timeout=180
            )
        except subprocess.TimeoutExpired:
            print("[ONPOLICY-DPO][WARN] verifier timed out on batch — skipping",
                  file=sys.stderr, flush=True)
            return {}
        if res.returncode != 0 or not out.exists():
            print(f"[ONPOLICY-DPO][WARN] verifier failed (rc={res.returncode}): "
                  f"{(res.stderr or '').strip()[:200]}", file=sys.stderr, flush=True)
            return {}
        scores = {}
        for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                scores[d["id"]] = float(d.get("reward", 0.0))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        return scores


def load_stratified_pool(rl_pool: Path, max_prompts: int, seed: int):
    """Stratified draw with automatic quota redistribution when small buckets run out."""
    by_setup = defaultdict(list)
    with open(rl_pool, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_setup[r.get("setup") or "other"].append(r)
    rng = random.Random(seed)
    if not by_setup:
        return []

    buckets = {}
    for k in sorted(by_setup):
        items = list(by_setup[k])
        rng.shuffle(items)
        buckets[k] = items

    pool = []
    remaining = max_prompts
    active_keys = list(buckets.keys())
    offsets = {k: 0 for k in active_keys}

    while remaining > 0 and active_keys:
        quota = max(1, remaining // len(active_keys))
        next_active = []
        for k in active_keys:
            if remaining <= 0:
                break
            avail = len(buckets[k]) - offsets[k]
            take = min(quota, avail, remaining)
            if take > 0:
                pool.extend(buckets[k][offsets[k]:offsets[k] + take])
                offsets[k] += take
                remaining -= take
            if offsets[k] < len(buckets[k]):
                next_active.append(k)
        active_keys = next_active

    rng.shuffle(pool)
    return pool[:max_prompts]


def self_test():
    """Verify on-policy pairing logic & verifier integration without requiring a GPU."""
    import verifier as v
    s_good = v.verify_abstention_anchor("I do not have reliable information to answer this question.", "en")
    s_bad = v.verify_abstention_anchor("The stock closed at $142.50 today.", "en")
    assert s_good >= 0.85 and s_bad == 0.0, (s_good, s_bad)
    assert clean_generation("<|assistant|>prompt mentions <|assistant|>real answer<|end|>") == "real answer"
    print(f"[ONPOLICY-DPO] Self-test PASSED (abstention good={s_good}, hallucination={s_bad})")


def main():
    p = argparse.ArgumentParser(description="On-Policy / Iterative DPO pair generator")
    p.add_argument("--model", default=str(ROOT / "checkpoints" / "ckpt_sft_final.safetensors"))
    p.add_argument("--infer_bin", default=str(ROOT / "build_infer" / "infer"))
    p.add_argument("--arch_config", default=str(ROOT / "config_1b.json"))
    p.add_argument("--vocab_dir", default=str(ROOT / "vocab_10"))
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
    p.add_argument("--resume", action="store_true",
                   help="Resume from incremental <out>.onpolicy.jsonl progress file")
    p.add_argument("--self_test", action="store_true")
    args = p.parse_args()

    if args.self_test:
        self_test()
        return

    if not os.path.isfile(args.model):
        sys.exit(f"[ERROR] SFT model not found: {args.model}. Run Stage 2 SFT first.")
    if not os.path.isfile(args.infer_bin):
        sys.exit(f"[ERROR] Inference binary not found: {args.infer_bin}. Build infer_cpp first.")
    if not os.path.isfile(args.arch_config):
        sys.exit(f"[ERROR] Arch config not found: {args.arch_config}.")
    if not os.path.isdir(args.vocab_dir):
        sys.exit(f"[ERROR] Vocab dir not found: {args.vocab_dir}.")

    eval_keys = set()
    if os.path.isfile(args.eval_dpo):
        for line in Path(args.eval_dpo).read_text(encoding="utf-8").splitlines():
            if line.strip():
                eval_keys.add(norm_key(json.loads(line).get("prompt", "")))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    inc_path = out_p.with_suffix(".onpolicy.jsonl")

    onpolicy_pairs = []
    done_prompts = set()
    if args.resume and inc_path.exists():
        for line in inc_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                onpolicy_pairs.append(rec)
                done_prompts.add(norm_key(rec.get("prompt", "")))
            except json.JSONDecodeError:
                continue
        print(f"[ONPOLICY-DPO] Resumed {len(onpolicy_pairs):,} pairs from {inc_path}", flush=True)
    elif inc_path.exists():
        inc_path.unlink()

    pool = load_stratified_pool(Path(args.rl_pool), args.max_prompts, args.seed)
    verifier_py = ROOT / "scripts" / "typescript_addon" / "verifier.py"
    stats = Counter()
    t0 = time.time()

    runner = InferRunner(
        args.infer_bin, args.model, args.arch_config, args.vocab_dir,
        args.max_new, args.temp
    )
    try:
        with open(inc_path, "a", encoding="utf-8") as inc_f:
            for idx, row in enumerate(pool):
                pr = row.get("prompt", "")
                nk = norm_key(pr)
                if nk in eval_keys or nk in done_prompts:
                    continue
                sys_p = row.get("system") or "You are a helpful, accurate multilingual assistant."
                cands = []
                batch = []
                for k in range(args.samples_per_prompt):
                    gen = runner.sample(sys_p, pr)
                    if not gen:
                        continue
                    cid = f"p{idx}_k{k}"
                    cands.append((cid, gen))
                    batch.append({
                        "id": cid,
                        "setup": row.get("setup", ""),
                        "tests": row.get("tests", ""),
                        "input": row.get("mock_input", ""),
                        "expected": row.get("expected_output", ""),
                        "code": gen,
                        "lang": row.get("lang", "en"),
                        "task": row.get("task", ""),
                    })
                if not batch:
                    continue
                rewards = score_batch(verifier_py, batch)
                if not rewards:
                    continue
                scored = sorted([(rewards.get(cid, 0.0), gen) for cid, gen in cands], key=lambda x: x[0])
                worst_r, worst_txt = scored[0]
                best_r, best_txt = scored[-1]

                chosen, rejected = None, None
                if best_r >= 0.80 and worst_r <= 0.35 and best_txt != worst_txt:
                    chosen, rejected = best_txt, worst_txt
                    stats["onpolicy_self_pair"] += 1
                elif worst_r <= 0.35:
                    # ONLY fall back to an explicit verified full assistant response (`gold_response`
                    # or `chosen`), NEVER raw stdout `expected_output` (which corrupts coding/CoT DPO).
                    gold = str(row.get("gold_response") or row.get("chosen") or "").strip()
                    if gold and gold != worst_txt:
                        chosen, rejected = gold, worst_txt
                        stats["onpolicy_gold_vs_model_fail"] += 1

                if chosen and rejected:
                    pair = {
                        "system": sys_p,
                        "prompt": pr,
                        "chosen": chosen,
                        "rejected": rejected,
                        "lang": row.get("lang", "en"),
                        "task": row.get("task", "onpolicy"),
                        "source": "dpo_onpolicy_v5",
                    }
                    onpolicy_pairs.append(pair)
                    done_prompts.add(nk)
                    inc_f.write(json.dumps(pair, ensure_ascii=False) + "\n")
                    inc_f.flush()

                if (idx + 1) % 100 == 0:
                    print(f"[ONPOLICY-DPO] {idx+1}/{len(pool)} prompts | pairs={len(onpolicy_pairs)} | {time.time()-t0:.0f}s", flush=True)
    finally:
        runner.close()

    if pool and not onpolicy_pairs:
        sys.exit("[ERROR][ONPOLICY-DPO] Generated 0 on-policy pairs! Check infer binary, model, and verifier output.")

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

    with open(out_p, "w", encoding="utf-8") as f:
        for r in mixed:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"[ONPOLICY-DPO] Saved {len(mixed):,} pairs ({len(onpolicy_pairs):,} on-policy + {len(mixed)-len(onpolicy_pairs):,} offline) -> {out_p}")
    print(f"  stats: {dict(stats)}")


if __name__ == "__main__":
    main()
