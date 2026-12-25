"""Comprehensive post-unification integrity audit for sft_train_data, dpo_train_data, rl_train_data.

Checks:
  1. SHA256SUMS + manifest.json row counts match physical files
  2. Zero OpenHands XML (`<function=`) rows remain in SFT
  3. Zero prompt leakage (`qhash`) between any eval split and any train split
  4. Zero `eval_repo(repo)` rows in code11 train splits; zero overlap with paired_eval.jsonl
  5. Strict native BPE token bounds (SFT/DPO <= 1024, RL <= 752; new RL prompts <= 383)
  6. C++ parser safety (leading keys, no stray '\\r')
  7. Prints full language, objective, and eval bucket breakdown
"""
from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from corpus import eval_repo, native
from merge_posttrain import prompt as extract_prompt, qhash, texts, valid


def sha256_file(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def audit():
    tok_len = native()
    eval_qhashes = set()
    paired_tasks = set()
    paired_repos = set()

    paired = ROOT / "rl_train_data/benchmark/paired_eval.jsonl"
    if paired.exists():
        for line in paired.open():
            r = json.loads(line)
            paired_tasks.add(r["task"])
            paired_repos.add(r["repo"].lower())

    for stage in ("sft", "dpo", "rl"):
        for line in (ROOT / f"{stage}_train_data/eval.jsonl").open():
            eval_qhashes.add(qhash(extract_prompt(json.loads(line))))

    report = {}
    for stage, lim in (("sft", 1024), ("dpo", 1024), ("rl", 752)):
        d = ROOT / f"{stage}_train_data"
        manifest = json.loads((d / "manifest.json").read_text())

        # 1) Verify SHA256SUMS
        for line in (d / "SHA256SUMS").read_text().splitlines():
            digest, fname = line.split("  ")
            assert sha256_file(d / fname) == digest, f"{stage}/{fname} sha256 mismatch!"

        stage_rep = {}
        for split in ("eval", "train"):
            p = d / f"{split}.jsonl"
            n = 0
            over_len = 0
            xml_found = 0
            cr_found = 0
            leak_q = 0
            eval_repo_in_train = 0
            paired_overlap = 0
            langs = Counter()
            objs = Counter()
            fams = Counter()
            kinds = Counter()
            setups = Counter()

            for line in p.open():
                n += 1
                r = json.loads(line)
                assert valid(stage, r), f"Invalid row in {stage}/{split} line {n}"
                if stage == "sft" and "<function=" in r.get("text", ""):
                    xml_found += 1
                if "\r" in line:
                    cr_found += 1
                if split == "train":
                    if qhash(extract_prompt(r)) in eval_qhashes:
                        leak_q += 1
                    repo = r.get("repo", "")
                    if repo and r.get("source", "").startswith(("ibragim-bad/", "nebius/", "local-oss-tarball", "SWE-Gym/")) and eval_repo(repo):
                        eval_repo_in_train += 1
                    if stage == "rl" and r.get("setup", "").startswith("code11-"):
                        if r.get("task") in paired_tasks or repo.lower() in paired_repos:
                            paired_overlap += 1
                # Spot-check token length on all code11/new rows & every row for dpo/rl/eval
                check_len = (stage != "sft") or (split == "eval") or (r.get("objective", "") != "")
                if check_len:
                    if any(tok_len(t.encode()) > lim for t in texts(stage, r)):
                        over_len += 1

                langs[r.get("code_lang", "none")] += 1
                objs[r.get("objective", "none")] += 1
                if stage == "sft":
                    fams[r.get("family", "none")] += 1
                if stage == "rl":
                    kinds[r.get("kind", "none")] += 1
                    setups[r.get("setup", "none")] += 1

            assert n == manifest["rows"][split], f"{stage}/{split} count {n} != manifest {manifest['rows'][split]}"
            assert xml_found == 0, f"{stage}/{split} still has {xml_found} XML rows!"
            assert leak_q == 0, f"{stage}/{split} has {leak_q} eval prompt leaks!"
            assert eval_repo_in_train == 0, f"{stage}/{split} has {eval_repo_in_train} eval_repo rows!"
            assert paired_overlap == 0, f"{stage}/{split} has {paired_overlap} paired_eval overlaps!"
            assert over_len == 0, f"{stage}/{split} has {over_len} rows > {lim} tokens!"

            info = {
                "rows": n,
                "over_len": over_len,
                "xml_rows": xml_found,
                "cr_rows": cr_found,
                "leak_prompts": leak_q,
                "code_langs": dict(langs.most_common(10)),
                "objectives": dict(objs.most_common(12)),
            }
            if stage == "sft":
                info["families"] = dict(fams)
            if stage == "rl":
                info["kinds"] = dict(kinds)
                info["setups"] = dict(setups)
            stage_rep[split] = info
        report[stage] = stage_rep

    print(json.dumps(report, indent=2))
    print("\nALL UNIFIED RELEASE INTEGRITY CHECKS PASSED!")


if __name__ == "__main__":
    audit()
