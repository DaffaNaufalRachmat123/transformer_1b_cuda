"""Unify all Fase 1-3 eval holdouts, 3-layer compacted agentic datasets, Python/TSX
gap-fills, XML->JSON tool migration, and RL rebalancing directly into:
  - sft_train_data/  (token_limit=1024, Kaggle T4 safe)
  - dpo_train_data/  (token_limit=1024, Kaggle T4 safe)
  - rl_train_data/   (token_limit=752 / prompt<=383, Kaggle T4 safe; ~50% coding/agentic, ~25% assert/stdin, ~25% math)

Enforces strict invariants:
  1. Eval ALWAYS wins over train across all 3 stages (qhash(prompt) + task ID + eval_repo).
  2. Zero OpenHands XML (`<function=`) rows remain in SFT.
  3. Zero overlap between RL train repos/tasks and `rl_train_data/benchmark/paired_eval.jsonl`.
  4. Key ordering safe for `transformer/train_cuda_unified.cu`'s naive JSON field finder.
  5. Atomic replacement of train.jsonl, eval.jsonl, manifest.json, and SHA256SUMS.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from corpus import eval_repo, native
from merge_posttrain import fields, h, prompt as extract_prompt, qhash, texts, valid

SRC = ROOT / "data/code11_post"


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stable_rank(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def order_row(stage: str, r: dict) -> dict:
    """Place C++ parser keys first and strip stray carriage returns."""
    if stage == "sft":
        lead = ["text", "family", "lang", "code_lang", "objective"]
    elif stage == "dpo":
        lead = ["system", "prompt", "chosen", "rejected", "lang", "code_lang", "objective"]
    else:
        lead = ["system", "prompt", "setup", "tests", "expected_output", "mock_input", "kind", "lang", "code_lang", "objective"]
    out = {}
    for k in lead:
        if k in r:
            v = r[k]
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    for k, v in r.items():
        if k not in out:
            out[k] = v.replace("\r\n", "\n").replace("\r", "\n") if isinstance(v, str) else v
    return out


def collect_global_eval_blocks(extra_eval_files: dict[str, list[Path]]):
    """Build global blocked prompt hashes and task IDs from ALL eval splits & benchmarks."""
    blocked_q = set()
    blocked_tasks = set()
    paired_repos = set()

    for stage in ("sft", "dpo", "rl"):
        files = [ROOT / f"{stage}_train_data/eval.jsonl"] + extra_eval_files[stage]
        for p in files:
            if not p.exists():
                continue
            for line in p.open():
                r = json.loads(line)
                blocked_q.add(qhash(extract_prompt(r)))
                if r.get("repo") and r.get("task"):
                    blocked_tasks.add(r["task"])

    paired = ROOT / "rl_train_data/benchmark/paired_eval.jsonl"
    if paired.exists():
        for line in paired.open():
            r = json.loads(line)
            blocked_tasks.add(r["task"])
            paired_repos.add(r["repo"].lower())

    for f in [
        *(ROOT / "eval_data").glob("*.jsonl"),
        *(ROOT / "data/eval").glob("*.jsonl"),
        ROOT / "data/gsm8k/test.jsonl",
    ]:
        if not f.exists():
            continue
        for line in f.open():
            row = json.loads(line)
            if "text" in row and "<|user|>" in row["text"]:
                blocked_q.add(qhash(extract_prompt(row)))
            for k in ("question", "prompt", "source_text"):
                if isinstance(row.get(k), str):
                    blocked_q.add(qhash(row[k]))

    return blocked_q, blocked_tasks, paired_repos


def unify_sft(tok_len, blocked_q, blocked_tasks):
    root = ROOT / "sft_train_data"
    manifest = json.loads((root / "manifest.json").read_text())

    extra_evals = [
        SRC / "eval/sft_tsx_go_eval.jsonl",
        SRC / "eval/sft_compacted_eval.jsonl",
    ]
    extra_trains = [
        SRC / "sft/compacted_steps_train.jsonl",
        SRC / "sft/trajectory_json_train.jsonl",
        SRC / "sft/plans_python_train.jsonl",
    ]

    seen = set()
    eval_rows = []
    ts_counts = Counter()
    stats = Counter()

    # 1) Unified eval (existing + new TSX/Go/compacted holdouts)
    for src in [root / "eval.jsonl"] + extra_evals:
        if not src.exists():
            continue
        s_cnt = Counter()
        for line in src.open():
            s_cnt["input"] += 1
            r = order_row("sft", json.loads(line))
            k = h(*fields("sft", r))
            if k in seen:
                s_cnt["duplicate"] += 1
                continue
            if not valid("sft", r):
                s_cnt["malformed"] += 1
                continue
            if tok_len(r["text"].encode()) > 1024:
                s_cnt["over_length"] += 1
                continue
            seen.add(k)
            eval_rows.append(r)
            s_cnt["kept"] += 1
            if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
                ts_counts["eval"] += 1
        if src != root / "eval.jsonl":
            manifest["sources"][str(src.relative_to(ROOT))] = dict(s_cnt)

    # 2) Unified train (existing minus XML trajectories & any holdout collisions + new compacted JSON rows)
    train_rows = []
    xml_removed = 0
    holdout_removed = 0

    for line in (root / "train.jsonl").open():
        r = json.loads(line)
        # Drop legacy OpenHands XML trajectory rows (replaced by unified JSON)
        if r.get("objective") == "observed_trajectory_step" or "<function=" in r.get("text", ""):
            xml_removed += 1
            continue
        if qhash(extract_prompt(r)) in blocked_q:
            holdout_removed += 1
            continue
        if r.get("repo") and eval_repo(r["repo"]):
            holdout_removed += 1
            continue
        k = h(*fields("sft", r))
        if k in seen:
            continue
        seen.add(k)
        r = order_row("sft", r)
        train_rows.append(r)
        if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
            ts_counts["train"] += 1

    # Remove replaced XML source record from manifest
    manifest["sources"].pop("data/code11_post/sft/trajectory_train.jsonl", None)
    manifest["xml_trajectories_replaced"] = xml_removed

    for src in extra_trains:
        if not src.exists():
            continue
        s_cnt = Counter()
        for line in src.open():
            s_cnt["input"] += 1
            r = order_row("sft", json.loads(line))
            if "<function=" in r["text"]:
                s_cnt["malformed"] += 1
                continue
            if qhash(extract_prompt(r)) in blocked_q or (r.get("repo") and eval_repo(r["repo"])):
                s_cnt["holdout"] += 1
                continue
            if r.get("repo") and r.get("task") in blocked_tasks:
                s_cnt["holdout"] += 1
                continue
            k = h(*fields("sft", r))
            if k in seen:
                s_cnt["duplicate"] += 1
                continue
            if not valid("sft", r):
                s_cnt["malformed"] += 1
                continue
            if tok_len(r["text"].encode()) > 1024:
                s_cnt["over_length"] += 1
                continue
            seen.add(k)
            train_rows.append(r)
            s_cnt["kept"] += 1
            if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
                ts_counts["train"] += 1
        manifest["sources"][str(src.relative_to(ROOT))] = dict(s_cnt)

    manifest["rows"] = {"eval": len(eval_rows), "train": len(train_rows)}
    manifest["explicit_ts"] = {"eval": ts_counts["eval"], "train": ts_counts["train"]}
    manifest["token_limits"] = 1024
    manifest["compaction_schema"] = "unified_json_v1"

    _atomic_publish(root, train_rows, eval_rows, manifest)
    stats.update(
        train=len(train_rows),
        eval=len(eval_rows),
        xml_removed=xml_removed,
        holdout_removed=holdout_removed,
        explicit_ts_eval=ts_counts["eval"],
    )
    return dict(stats)


def unify_dpo(tok_len, blocked_q, blocked_tasks):
    root = ROOT / "dpo_train_data"
    manifest = json.loads((root / "manifest.json").read_text())

    extra_evals = [SRC / "eval/dpo_balanced_eval.jsonl"]
    extra_trains = [
        SRC / "dpo/compacted_tool_train.jsonl",
        SRC / "dpo/plans_python_train.jsonl",
        SRC / "dpo/review_python_train.jsonl",
        SRC / "dpo/facts_anchor_train.jsonl",
        SRC / "dpo/trans_anchor_train.jsonl",
    ]

    seen = set()
    eval_rows = []
    ts_counts = Counter()

    for src in [root / "eval.jsonl"] + extra_evals:
        if not src.exists():
            continue
        s_cnt = Counter()
        for line in src.open():
            s_cnt["input"] += 1
            r = order_row("dpo", json.loads(line))
            k = h(*fields("dpo", r))
            if k in seen:
                s_cnt["duplicate"] += 1
                continue
            if not valid("dpo", r):
                s_cnt["malformed"] += 1
                continue
            if any(tok_len(t.encode()) > 1024 for t in texts("dpo", r)):
                s_cnt["over_length"] += 1
                continue
            seen.add(k)
            eval_rows.append(r)
            s_cnt["kept"] += 1
            if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
                ts_counts["eval"] += 1
        if src != root / "eval.jsonl":
            manifest["sources"][str(src.relative_to(ROOT))] = dict(s_cnt)

    train_rows = []
    holdout_removed = 0
    for line in (root / "train.jsonl").open():
        r = json.loads(line)
        if qhash(extract_prompt(r)) in blocked_q:
            holdout_removed += 1
            continue
        if r.get("repo") and eval_repo(r["repo"]):
            holdout_removed += 1
            continue
        k = h(*fields("dpo", r))
        if k in seen:
            continue
        seen.add(k)
        r = order_row("dpo", r)
        train_rows.append(r)
        if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
            ts_counts["train"] += 1

    for src in extra_trains:
        if not src.exists():
            continue
        s_cnt = Counter()
        for line in src.open():
            s_cnt["input"] += 1
            r = order_row("dpo", json.loads(line))
            if qhash(extract_prompt(r)) in blocked_q or (r.get("repo") and eval_repo(r["repo"])):
                s_cnt["holdout"] += 1
                continue
            if r.get("repo") and r.get("task") in blocked_tasks:
                s_cnt["holdout"] += 1
                continue
            k = h(*fields("dpo", r))
            if k in seen:
                s_cnt["duplicate"] += 1
                continue
            if not valid("dpo", r):
                s_cnt["malformed"] += 1
                continue
            if any(tok_len(t.encode()) > 1024 for t in texts("dpo", r)):
                s_cnt["over_length"] += 1
                continue
            seen.add(k)
            train_rows.append(r)
            s_cnt["kept"] += 1
            if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
                ts_counts["train"] += 1
        manifest["sources"][str(src.relative_to(ROOT))] = dict(s_cnt)

    manifest["rows"] = {"eval": len(eval_rows), "train": len(train_rows)}
    manifest["explicit_ts"] = {"eval": ts_counts["eval"], "train": ts_counts["train"]}
    manifest["token_limits"] = 1024
    manifest["compaction_schema"] = "unified_json_v1"

    _atomic_publish(root, train_rows, eval_rows, manifest)
    return dict(train=len(train_rows), eval=len(eval_rows), holdout_removed=holdout_removed)


def unify_rl(tok_len, blocked_q, blocked_tasks, paired_repos):
    root = ROOT / "rl_train_data"
    manifest = json.loads((root / "manifest.json").read_text())

    extra_evals = [
        SRC / "eval/rl_balanced_eval.jsonl",
        SRC / "eval/rl_tool_eval.jsonl",
        SRC / "eval/rl_facts_trans_eval.jsonl",
    ]
    extra_trains = [
        SRC / "rl/localize_py_tsx_train.jsonl",
        SRC / "rl/tool_train.jsonl",
        SRC / "rl/facts_trans_anchor_train.jsonl",
    ]

    seen = set()
    eval_rows = []
    ts_counts = Counter()

    for src in [root / "eval.jsonl"] + extra_evals:
        if not src.exists():
            continue
        s_cnt = Counter()
        for line in src.open():
            s_cnt["input"] += 1
            r = order_row("rl", json.loads(line))
            k = h(*fields("rl", r))
            if k in seen:
                s_cnt["duplicate"] += 1
                continue
            if not valid("rl", r):
                s_cnt["malformed"] += 1
                continue
            if any(tok_len(t.encode()) > 752 for t in texts("rl", r)):
                s_cnt["over_length"] += 1
                continue
            seen.add(k)
            eval_rows.append(r)
            s_cnt["kept"] += 1
            if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
                ts_counts["eval"] += 1
        if src != root / "eval.jsonl":
            manifest["sources"][str(src.relative_to(ROOT))] = dict(s_cnt)

    # Split existing RL train into: (a) code11/TS (keep 100%), (b) fact/trans anchors, (c) math_anchor, (d) assert, (e) code_stdin
    kept_agentic = []
    kept_anchors = []
    math_en, math_ja = [], []
    assert_en, assert_ja = [], []
    stdin_rows = []
    code11_tasks_used = set()
    holdout_removed = 0

    for line in (root / "train.jsonl").open():
        r = order_row("rl", json.loads(line))
        if qhash(extract_prompt(r)) in blocked_q:
            holdout_removed += 1
            continue
        setup = r.get("setup", "")
        if setup.startswith("code11-"):
            if eval_repo(r.get("repo", "")) or r.get("repo", "").lower() in paired_repos or r.get("task") in blocked_tasks:
                holdout_removed += 1
                continue
            if r.get("task") in code11_tasks_used:
                continue
            code11_tasks_used.add(r["task"])
        k = h(*fields("rl", r))
        if k in seen:
            continue
        seen.add(k)

        kind = r.get("kind", "")
        if setup in ("fact-anchor-v1", "trans-anchor-v1"):
            kept_anchors.append(r)
        elif setup:
            kept_agentic.append(r)
        elif kind == "math_anchor":
            (math_ja if r.get("lang") == "ja" else math_en).append((stable_rank(r["prompt"]), r))
        elif kind == "assert":
            (assert_ja if r.get("lang") == "ja" else assert_en).append((stable_rank(r["prompt"]), r))
        elif kind == "code_stdin":
            stdin_rows.append((stable_rank(r["prompt"]), r))
        else:
            kept_agentic.append(r)

    # Add new Python/TSX localization, 4-lang compacted tool-call, and verifiable fact/trans anchors
    for src in extra_trains:
        if not src.exists():
            continue
        s_cnt = Counter()
        for line in src.open():
            s_cnt["input"] += 1
            r = order_row("rl", json.loads(line))
            setup = r.get("setup", "")
            repo = r.get("repo", "")
            task_id = r.get("task", "")
            is_repo_task = setup.startswith("code11-")
            if qhash(extract_prompt(r)) in blocked_q:
                s_cnt["holdout"] += 1
                continue
            if is_repo_task and (
                not repo
                or eval_repo(repo)
                or repo.lower() in paired_repos
                or task_id in blocked_tasks
                or task_id in code11_tasks_used
            ):
                s_cnt["holdout"] += 1
                continue
            k = h(*fields("rl", r))
            if k in seen:
                s_cnt["duplicate"] += 1
                continue
            if not valid("rl", r):
                s_cnt["malformed"] += 1
                continue
            # Strictly <= 383 prompt tokens so prompt + rl_max_new(384) <= 767 on Kaggle T4
            if any(tok_len(t.encode()) > 383 for t in texts("rl", r)):
                s_cnt["over_length"] += 1
                continue
            seen.add(k)
            if is_repo_task:
                code11_tasks_used.add(task_id)
                kept_agentic.append(r)
            elif setup in ("fact-anchor-v1", "trans-anchor-v1"):
                kept_anchors.append(r)
            else:
                kept_agentic.append(r)
            s_cnt["kept"] += 1
        manifest["sources"][str(src.relative_to(ROOT))] = dict(s_cnt)

    # Rebalance RL target: preserve 100% agentic/repo/TS + verifiable fact/trans anchors + balanced math & assert/stdin
    n_agentic = len(kept_agentic)
    math_cap = int(round(n_agentic * 0.50))
    code_cap = int(round(n_agentic * 0.50))

    math_en.sort(key=lambda x: x[0])
    math_ja.sort(key=lambda x: x[0])
    half_m = math_cap // 2
    sel_math = [r for _, r in math_en[:half_m]] + [r for _, r in math_ja[: math_cap - min(half_m, len(math_en))]]
    if len(sel_math) < math_cap:
        rem = math_cap - len(sel_math)
        sel_math.extend(r for _, r in math_en[half_m : half_m + rem])

    stdin_rows.sort(key=lambda x: x[0])
    assert_en.sort(key=lambda x: x[0])
    assert_ja.sort(key=lambda x: x[0])
    sel_stdin = [r for _, r in stdin_rows[: min(len(stdin_rows), code_cap // 3)]]
    rem_assert = max(0, code_cap - len(sel_stdin))
    half_a = rem_assert // 2
    sel_assert = [r for _, r in assert_en[:half_a]] + [r for _, r in assert_ja[: rem_assert - min(half_a, len(assert_en))]]
    if len(sel_assert) < rem_assert:
        extra = rem_assert - len(sel_assert)
        sel_assert.extend(r for _, r in assert_en[half_a : half_a + extra])

    train_rows = kept_agentic + kept_anchors + sel_assert + sel_stdin + sel_math
    for r in train_rows:
        if str(r.get("code_lang", "")).lower() in ("typescript", "tsx", "ts"):
            ts_counts["train"] += 1

    # Write separate bucketed eval files under rl_train_data/eval_buckets/ for isolated metric tracking
    bdir = root / "eval_buckets"
    bdir.mkdir(exist_ok=True)
    buckets = {
        "math": [],
        "assert_stdin": [],
        "tool_call": [],
        "repo_and_ts": [],
        "fact_anchor": [],
        "trans_anchor": [],
    }
    for r in eval_rows:
        kind = r.get("kind", "")
        setup = r.get("setup", "")
        if kind == "math_anchor":
            buckets["math"].append(r)
        elif kind in ("assert", "code_stdin"):
            buckets["assert_stdin"].append(r)
        elif setup == "code11-tool-v1":
            buckets["tool_call"].append(r)
        elif setup == "fact-anchor-v1":
            buckets["fact_anchor"].append(r)
        elif setup == "trans-anchor-v1":
            buckets["trans_anchor"].append(r)
        else:
            buckets["repo_and_ts"].append(r)
    for bname, brows in buckets.items():
        with (bdir / f"eval_{bname}.jsonl").open("w", encoding="utf-8") as f:
            for r in brows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n_fact_a = sum(1 for r in kept_anchors if r.get("setup") == "fact-anchor-v1")
    n_trans_a = sum(1 for r in kept_anchors if r.get("setup") == "trans-anchor-v1")
    manifest["rows"] = {"eval": len(eval_rows), "train": len(train_rows)}
    manifest["explicit_ts"] = {"eval": ts_counts["eval"], "train": ts_counts["train"]}
    manifest["token_limits"] = 752
    manifest["rl_rebalance"] = {
        "agentic_repo_ts": len(kept_agentic),
        "assert_stdin": len(sel_assert) + len(sel_stdin),
        "math_anchor": len(sel_math),
        "fact_anchor": n_fact_a,
        "trans_anchor": n_trans_a,
        "eval_buckets": {k: len(v) for k, v in buckets.items()},
    }
    manifest["compaction_schema"] = "unified_json_v1"

    _atomic_publish(root, train_rows, eval_rows, manifest)
    return dict(
        train=len(train_rows),
        eval=len(eval_rows),
        holdout_removed=holdout_removed,
        mix=manifest["rl_rebalance"],
    )


def _atomic_publish(root: Path, train_rows: list[dict], eval_rows: list[dict], manifest: dict):
    with tempfile.TemporaryDirectory(dir=root, prefix=".unify-") as tmp:
        t = Path(tmp)
        for name, rows in (("train.jsonl", train_rows), ("eval.jsonl", eval_rows)):
            with (t / name).open("w", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        (t / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        sums = "".join(f"{sha256_file(t / name)}  {name}\n" for name in ("train.jsonl", "eval.jsonl"))
        (t / "SHA256SUMS").write_text(sums, encoding="utf-8")
        for fname in ("train.jsonl", "eval.jsonl", "manifest.json", "SHA256SUMS"):
            os.replace(t / fname, root / fname)


def main():
    tok_len = native()
    dpo_rl_only = "--dpo-rl-only" in sys.argv
    extra_eval_files = {
        "sft": [SRC / "eval/sft_tsx_go_eval.jsonl", SRC / "eval/sft_compacted_eval.jsonl"],
        "dpo": [SRC / "eval/dpo_balanced_eval.jsonl"],
        "rl": [SRC / "eval/rl_balanced_eval.jsonl", SRC / "eval/rl_tool_eval.jsonl", SRC / "eval/rl_facts_trans_eval.jsonl"],
    }
    blocked_q, blocked_tasks, paired_repos = collect_global_eval_blocks(extra_eval_files)
    report = {}
    if not dpo_rl_only:
        report["sft"] = unify_sft(tok_len, blocked_q, blocked_tasks)
    report["dpo"] = unify_dpo(tok_len, blocked_q, blocked_tasks)
    report["rl"] = unify_rl(tok_len, blocked_q, blocked_tasks, paired_repos)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
