#!/usr/bin/env python3
"""Tahap 4.3 (v7.1): Atomic Additive Merge & Zero-Defect Seal (`7.1_code_bugfix_sealed`).

Preserves 100% of sealed v7.0 (`7.0_css_ts_ecosystem_and_honorific_sealed`) train/eval rows
and additively merges all audited Tahap 1–4 v7.1 bug-fixing datasets into:
  - Mode A: `sft_train_data/`, `dpo_train_data/`, `rl_train_data/` (+ harness tasks & benchmarks)
  - Mode B: `posttrain_mode_b/{sft_long_2048, dpo_long_2048, rl_long_2048}/`
  - Manifests (`version = "7.1_code_bugfix_sealed"`) & `SHA256SUMS` for every directory.

Refuses to run if v7.0 `SHA256SUMS` fail or if datasets are already sealed at `7.1_code_bugfix_sealed`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from agent_compaction import parse_tool_call
from corpus import eval_repo
from merge_posttrain import fields as stage_fields, h as blake_h, prompt as extract_prompt, qhash, valid
from verifier import verify_tool_call

OUT = ROOT / "data/code11_post"
SFT_DIR = ROOT / "sft_train_data"
DPO_DIR = ROOT / "dpo_train_data"
RL_DIR = ROOT / "rl_train_data"
MODE_B_DIR = ROOT / "posttrain_mode_b"

VERSION = "7.1_code_bugfix_sealed"
EXPECTED_PREV = "7.0_css_ts_ecosystem_and_honorific_sealed"


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_sha256sums(folder: Path) -> None:
    sums = folder / "SHA256SUMS"
    assert sums.exists(), f"Missing {sums}"
    for line in sums.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dig, fn = line.split("  ", 1)
        got = sha256_file(folder / fn)
        assert got == dig, f"SHA256 mismatch in {folder / fn}: expected {dig}, got {got}"


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                rows.append(json.loads(ln))
    return rows


def write_jsonl_atomic(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        Path(tmp_name).replace(path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def write_text_atomic(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        Path(tmp_name).replace(path)
    except Exception:
        Path(tmp_name).unlink(missing_ok=True)
        raise


def tier_sft_dpo(tb: int) -> str:
    return "512" if tb <= 512 else ("1024" if tb <= 1024 else "2048")


def tier_rl(tb: int) -> str:
    return "512" if tb <= 352 else ("1024" if tb <= 896 else "2048")


def main() -> None:
    t0 = time.time()
    rng = random.Random(71042)

    print("[Step 1] Verifying v7.0 sealed manifests & SHA256SUMS...")
    for d in (SFT_DIR, DPO_DIR, RL_DIR):
        verify_sha256sums(d)
        m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
        cur_v = m.get("v5_multiscale", {}).get("version")
        if cur_v == VERSION:
            raise RuntimeError(f"{d} is already sealed at {VERSION}; refusing to double-merge.")
        assert cur_v == EXPECTED_PREV, f"Unexpected version in {d}: {cur_v} (expected {EXPECTED_PREV})"
    print("  [OK] All v7.0 Mode A directories verified intact.")

    print("[Step 2] Loading v7.0 datasets and v7.1 staged files...")
    base_sft_train = read_jsonl(SFT_DIR / "train.jsonl")
    base_sft_eval = read_jsonl(SFT_DIR / "eval.jsonl")
    base_dpo_train = read_jsonl(DPO_DIR / "train.jsonl")
    base_dpo_eval = read_jsonl(DPO_DIR / "eval.jsonl")
    base_rl_train = read_jsonl(RL_DIR / "train.jsonl")
    base_rl_eval = read_jsonl(RL_DIR / "eval.jsonl")

    sft_staged_files = [
        OUT / "sft/v71_ticket_edit_train.jsonl",
        OUT / "sft/v71_compacted_steps_train.jsonl",
        OUT / "sft/v71_recovery_loops_train.jsonl",
        OUT / "sft/v71_file_disambig_train.jsonl",
    ]
    dpo_staged_files = [
        OUT / "dpo/v71_patch_pref_train.jsonl",
        OUT / "dpo/v71_compacted_tool_pref_train.jsonl",
    ]
    rl_staged_files = [
        OUT / "rl/v71_tool_rl_train.jsonl",
        OUT / "rl/v71_localize_rl_train.jsonl",
        OUT / "rl/v71_repo_rl_train.jsonl",
    ]

    new_sft_train = [r for p in sft_staged_files for r in read_jsonl(p)]
    new_sft_eval = read_jsonl(OUT / "eval/v71_sft_eval.jsonl")
    new_dpo_train = [r for p in dpo_staged_files for r in read_jsonl(p)]
    new_dpo_eval = read_jsonl(OUT / "eval/v71_dpo_eval.jsonl")
    new_rl_train = [r for p in rl_staged_files for r in read_jsonl(p)]
    new_rl_eval = read_jsonl(OUT / "eval/v71_rl_eval.jsonl")

    print(
        f"  v7.0 base: SFT={len(base_sft_train):,}/{len(base_sft_eval):,}, "
        f"DPO={len(base_dpo_train):,}/{len(base_dpo_eval):,}, "
        f"RL={len(base_rl_train):,}/{len(base_rl_eval):,}"
    )
    print(
        f"  v7.1 add : SFT=+{len(new_sft_train):,}/+{len(new_sft_eval):,}, "
        f"DPO=+{len(new_dpo_train):,}/+{len(new_dpo_eval):,}, "
        f"RL=+{len(new_rl_train):,}/+{len(new_rl_eval):,}"
    )

    print("[Step 3] Running strict global zero-leak, zero-dupe, schema & harness gate in memory...")
    res = json.loads((OUT / "v71_eval_repos.json").read_text(encoding="utf-8"))
    blocked_repos = set(res["existing_paired_repos"]) | set(res["v71_tsx_eval_repos"])

    # Global eval prompt hashes across ALL v7.0 + v7.1 eval sets
    global_eval_q = set()
    for rlist in (base_sft_eval, new_sft_eval, base_dpo_eval, new_dpo_eval, base_rl_eval, new_rl_eval):
        for r in rlist:
            global_eval_q.add(qhash(extract_prompt(r)))
    for extra_ef in [
        RL_DIR / "benchmark/paired_eval.jsonl",
        OUT / "eval/v71_tsx_paired_eval.jsonl",
        OUT / "eval/v71_tsx_ui_rules_eval.jsonl",
        *(ROOT / "eval_data").glob("*.jsonl"),
        *(ROOT / "data/eval").glob("*.jsonl"),
    ]:
        if not extra_ef.exists():
            continue
        for r in read_jsonl(extra_ef):
            if "text" in r and "<|user|>" in r["text"]:
                global_eval_q.add(qhash(extract_prompt(r)))
            for k in ("prompt", "question", "source_text"):
                if isinstance(r.get(k), str) and r[k].strip():
                    global_eval_q.add(qhash(r[k]))

    # Validate & deduplicate SFT additions
    sft_seen = {blake_h(*stage_fields("sft", r)) for r in base_sft_train}
    sft_clean_add = []
    for r in new_sft_train:
        assert valid("sft", r), "Invalid SFT row"
        tb = int(r["tok_bpe"])
        assert 16 <= tb <= 2048 and r["len_tier"] == tier_sft_dpo(tb), f"SFT tier mismatch: {tb} vs {r['len_tier']}"
        repo = (r.get("repo") or "").lower()
        assert not eval_repo(repo) and repo not in blocked_repos and not repo.startswith("eval-ui-rules/"), f"SFT repo leak: {repo}"
        assert qhash(extract_prompt(r)) not in global_eval_q, "SFT eval qhash leak!"
        k = blake_h(*stage_fields("sft", r))
        assert k not in sft_seen, "SFT duplicate detected!"
        sft_seen.add(k)
        sft_clean_add.append(r)

    # Validate & deduplicate DPO additions
    dpo_seen = {blake_h(*stage_fields("dpo", r)) for r in base_dpo_train}
    dpo_clean_add = []
    for r in new_dpo_train:
        assert valid("dpo", r), "Invalid DPO row"
        assert list(r.keys())[:4] == ["system", "prompt", "chosen", "rejected"]
        tb = int(r["tok_bpe"])
        assert 32 <= tb <= 2048 and r["len_tier"] == tier_sft_dpo(tb), f"DPO tier mismatch: {tb} vs {r['len_tier']}"
        repo = (r.get("repo") or "").lower()
        assert not eval_repo(repo) and repo not in blocked_repos and not repo.startswith("eval-ui-rules/"), f"DPO repo leak: {repo}"
        assert qhash(r["prompt"]) not in global_eval_q, "DPO eval qhash leak!"
        k = blake_h(*stage_fields("dpo", r))
        assert k not in dpo_seen, "DPO duplicate detected!"
        dpo_seen.add(k)
        dpo_clean_add.append(r)

    # Validate & deduplicate RL additions + verify harness tasks
    rl_seen = {blake_h(*stage_fields("rl", r)) for r in base_rl_train}
    staged_tasks_dir = OUT / "harness_v71/tasks"
    existing_tasks_dir = RL_DIR / "harness/tasks"
    rl_clean_add = []
    for r in new_rl_train:
        assert valid("rl", r), "Invalid RL row"
        assert list(r.keys())[:4] == ["system", "prompt", "setup", "tests"]
        tb = int(r["tok_bpe"])
        assert 16 <= tb <= 1536 and r["len_tier"] == tier_rl(tb), f"RL tier mismatch: {tb} vs {r['len_tier']}"
        repo = (r.get("repo") or "").lower()
        assert not eval_repo(repo) and repo not in blocked_repos and not repo.startswith("eval-ui-rules/"), f"RL repo leak: {repo}"
        assert qhash(r["prompt"]) not in global_eval_q, "RL eval qhash leak!"
        if r["setup"] == "code11-tool-v1":
            assert parse_tool_call(r["expected_output"]) is not None
            assert verify_tool_call(r["expected_output"], r["expected_output"]) == 1
        elif r["setup"] == "code11-repo-v1":
            tid = r["tests"]
            assert (staged_tasks_dir / f"{tid}.json").exists(), f"Missing staged harness task {tid}"
            assert not (existing_tasks_dir / f"{tid}.json").exists(), f"Task collision with v7.0 harness: {tid}"
        k = blake_h(*stage_fields("rl", r))
        assert k not in rl_seen, "RL duplicate detected!"
        rl_seen.add(k)
        rl_clean_add.append(r)

    # Verify all new RL eval Docker tasks also exist in staged_tasks_dir
    for r in new_rl_eval:
        assert valid("rl", r)
        if r["setup"] == "code11-repo-v1":
            tid = r["tests"]
            assert (staged_tasks_dir / f"{tid}.json").exists(), f"Missing eval harness task {tid}"
            assert not (existing_tasks_dir / f"{tid}.json").exists(), f"Eval task collision: {tid}"
        elif r["setup"] == "code11-tool-v1":
            assert verify_tool_call(r["expected_output"], r["expected_output"]) == 1

    print("  [OK] Pre-write gate PASSED: 0 leaks, 0 dupes, 100% schema/tier/tool/harness verified!")

    print("[Step 4] Copying new immutable harness tasks, graders, and v7.1 benchmark holdouts...")
    copied_tasks = 0
    for tf in sorted(staged_tasks_dir.glob("*.json")):
        dst = existing_tasks_dir / tf.name
        assert not dst.exists(), f"Refusing to overwrite existing harness task: {dst}"
        shutil.copy2(tf, dst)
        copied_tasks += 1

    copied_graders = 0
    staged_graders_dir = OUT / "harness_v71/graders"
    if staged_graders_dir.exists():
        for gf in sorted(staged_graders_dir.glob("*.py")):
            dst = RL_DIR / "harness/graders" / gf.name
            if not dst.exists():
                shutil.copy2(gf, dst)
                copied_graders += 1

    # Copy v7.1 benchmark holdouts alongside existing paired_eval.jsonl (without modifying paired_eval.jsonl!)
    bench_dir = RL_DIR / "benchmark"
    shutil.copy2(OUT / "eval/v71_tsx_paired_eval.jsonl", bench_dir / "v71_tsx_paired_eval.jsonl")
    shutil.copy2(OUT / "eval/v71_tsx_ui_rules_eval.jsonl", bench_dir / "v71_tsx_ui_rules_eval.jsonl")
    for hsub in ("v71_tsx_harness", "v71_ui_rules_harness"):
        src_h = OUT / "eval" / hsub
        dst_h = bench_dir / hsub
        if dst_h.exists():
            shutil.rmtree(dst_h)
        shutil.copytree(src_h, dst_h)
    print(f"  [OK] Copied {copied_tasks} harness tasks, {copied_graders} new graders, and 2 v7.1 TSX benchmark suites.")

    print("[Step 5] Merging, shuffling, and writing Mode A (SFT, DPO, RL) + manifests + SHA256SUMS...")
    final_sft_eval = base_sft_eval + new_sft_eval
    final_dpo_eval = base_dpo_eval + new_dpo_eval
    final_rl_eval = base_rl_eval + new_rl_eval

    final_sft_train = base_sft_train + sft_clean_add
    final_dpo_train = base_dpo_train + dpo_clean_add
    final_rl_train = base_rl_train + rl_clean_add

    rng.shuffle(final_sft_train)
    rng.shuffle(final_dpo_train)
    rng.shuffle(final_rl_train)

    # Write SFT
    write_jsonl_atomic(SFT_DIR / "eval.jsonl", final_sft_eval)
    write_jsonl_atomic(SFT_DIR / "train.jsonl", final_sft_train)
    sm = json.loads((SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    sm["rows"] = {"eval": len(final_sft_eval), "train": len(final_sft_train)}
    sm["v5_multiscale"]["version"] = VERSION
    sm["v5_multiscale"]["total_bpe_tokens_1ep"] = sum(int(r["tok_bpe"]) for r in final_sft_train)
    sm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_sft_train))
    sm["v5_multiscale"]["families"] = dict(Counter(str(r.get("family") or "general") for r in final_sft_train))
    sm["v71_code_bugfix_addon"] = {
        "added_train": len(sft_clean_add),
        "added_eval": len(new_sft_eval),
        "by_code_lang": dict(Counter(r["code_lang"] for r in sft_clean_add)),
        "by_objective": dict(Counter(r["objective"] for r in sft_clean_add)),
        "by_len_tier": dict(Counter(r["len_tier"] for r in sft_clean_add)),
    }
    write_text_atomic(SFT_DIR / "manifest.json", json.dumps(sm, indent=2, ensure_ascii=False) + "\n")
    write_text_atomic(
        SFT_DIR / "SHA256SUMS",
        f"{sha256_file(SFT_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(SFT_DIR / 'eval.jsonl')}  eval.jsonl\n",
    )

    # Write DPO
    write_jsonl_atomic(DPO_DIR / "eval.jsonl", final_dpo_eval)
    write_jsonl_atomic(DPO_DIR / "train.jsonl", final_dpo_train)
    dm = json.loads((DPO_DIR / "manifest.json").read_text(encoding="utf-8"))
    dm["rows"] = {"eval": len(final_dpo_eval), "train": len(final_dpo_train)}
    dm["v5_multiscale"]["version"] = VERSION
    dm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_dpo_train))
    dm["v71_code_bugfix_addon"] = {
        "added_train": len(dpo_clean_add),
        "added_eval": len(new_dpo_eval),
        "by_code_lang": dict(Counter(r["code_lang"] for r in dpo_clean_add)),
        "by_objective": dict(Counter(r["objective"] for r in dpo_clean_add)),
        "by_len_tier": dict(Counter(r["len_tier"] for r in dpo_clean_add)),
    }
    write_text_atomic(DPO_DIR / "manifest.json", json.dumps(dm, indent=2, ensure_ascii=False) + "\n")
    write_text_atomic(
        DPO_DIR / "SHA256SUMS",
        f"{sha256_file(DPO_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(DPO_DIR / 'eval.jsonl')}  eval.jsonl\n",
    )

    # Write RL + eval bucket
    write_jsonl_atomic(RL_DIR / "eval.jsonl", final_rl_eval)
    write_jsonl_atomic(RL_DIR / "eval_buckets/eval_v71_bugfix.jsonl", new_rl_eval)
    write_jsonl_atomic(RL_DIR / "train.jsonl", final_rl_train)
    rm = json.loads((RL_DIR / "manifest.json").read_text(encoding="utf-8"))
    rm["rows"] = {"eval": len(final_rl_eval), "train": len(final_rl_train)}
    rm["v5_multiscale"]["version"] = VERSION
    rm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_rl_train))
    rm["v71_code_bugfix_addon"] = {
        "added_train": len(rl_clean_add),
        "added_eval": len(new_rl_eval),
        "harness_tasks_added": copied_tasks,
        "by_setup": dict(Counter(r["setup"] for r in rl_clean_add)),
        "by_code_lang": dict(Counter(r["code_lang"] for r in rl_clean_add)),
        "by_objective": dict(Counter(r["objective"] for r in rl_clean_add)),
        "by_len_tier": dict(Counter(r["len_tier"] for r in rl_clean_add)),
        "eval_bucket": "eval_buckets/eval_v71_bugfix.jsonl",
        "benchmarks_added": [
            "benchmark/v71_tsx_paired_eval.jsonl",
            "benchmark/v71_tsx_ui_rules_eval.jsonl",
        ],
    }
    write_text_atomic(RL_DIR / "manifest.json", json.dumps(rm, indent=2, ensure_ascii=False) + "\n")
    write_text_atomic(
        RL_DIR / "SHA256SUMS",
        f"{sha256_file(RL_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(RL_DIR / 'eval.jsonl')}  eval.jsonl\n",
    )

    print("[Step 6] Refreshing Mode B (`posttrain_mode_b/`) atomically...")
    sft_long = [r for r in final_sft_train if r["len_tier"] in ("1024", "2048")]
    sft_short_fam = defaultdict(list)
    for r in final_sft_train:
        if r["len_tier"] == "512":
            sft_short_fam[str(r.get("family") or "general")].append(r)
    rep_target = int(round(len(sft_long) * 0.43))
    tot_sh = sum(len(v) for v in sft_short_fam.values())
    sft_rep = []
    for fk, lst in sft_short_fam.items():
        rng.shuffle(lst)
        sft_rep.extend(lst[: max(50, int(round(rep_target * (len(lst) / max(1, tot_sh)))))])
    mb_sft = sft_long + sft_rep
    rng.shuffle(mb_sft)

    dpo_long = [r for r in final_dpo_train if r["len_tier"] in ("1024", "2048")]
    dpo_short = [r for r in final_dpo_train if r["len_tier"] == "512"]
    rng.shuffle(dpo_short)
    mb_dpo = dpo_long + dpo_short[: int(round(len(dpo_long) * 0.43))]
    rng.shuffle(mb_dpo)

    rl_long = [r for r in final_rl_train if r["len_tier"] in ("1024", "2048")]
    rl_short = [r for r in final_rl_train if r["len_tier"] == "512"]
    rng.shuffle(rl_short)
    mb_rl = rl_long + rl_short[:3800]
    rng.shuffle(mb_rl)

    for sub, rows_mb, eval_mb, mkey in (
        ("sft_long_2048", mb_sft, final_sft_eval, "max_tok_bpe"),
        ("dpo_long_2048", mb_dpo, final_dpo_eval, "max_tok_bpe"),
        ("rl_long_2048", mb_rl, final_rl_eval, "max_prompt_tok_bpe"),
    ):
        mdir = MODE_B_DIR / sub
        tp, ep = mdir / "train.jsonl", mdir / "eval.jsonl"
        write_jsonl_atomic(tp, rows_mb)
        write_jsonl_atomic(ep, eval_mb)
        write_text_atomic(
            mdir / "manifest.json",
            json.dumps(
                {
                    "version": VERSION,
                    "mode": "Mode B Phase 2 (seq=2048 Long-Context + Balanced Short Replay + v7.1 Code Bugfix)",
                    "rows": {"train": len(rows_mb), "eval": len(eval_mb)},
                    "exact_bpe_tiers": dict(Counter(r["len_tier"] for r in rows_mb)),
                    mkey: max(int(r["tok_bpe"]) for r in rows_mb),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
        )
        write_text_atomic(
            mdir / "SHA256SUMS",
            f"{sha256_file(tp)}  train.jsonl\n{sha256_file(ep)}  eval.jsonl\n",
        )

    print(
        f"\n[V7.1 SEAL COMPLETE in {time.time()-t0:.1f}s]\n"
        f"  Mode A:\n"
        f"    SFT : {len(final_sft_train):,} train (eval={len(final_sft_eval):,}) | 1ep_tokens={sm['v5_multiscale']['total_bpe_tokens_1ep']:,}\n"
        f"    DPO : {len(final_dpo_train):,} train (eval={len(final_dpo_eval):,})\n"
        f"    RL  : {len(final_rl_train):,} train (eval={len(final_rl_eval):,}) | harness_tasks={len(list(existing_tasks_dir.glob('*.json'))):,}\n"
        f"  Mode B:\n"
        f"    sft_long_2048 : {len(mb_sft):,} train (eval={len(final_sft_eval):,})\n"
        f"    dpo_long_2048 : {len(mb_dpo):,} train (eval={len(final_dpo_eval):,})\n"
        f"    rl_long_2048  : {len(mb_rl):,} train (eval={len(final_rl_eval):,})"
    )


if __name__ == "__main__":
    main()
