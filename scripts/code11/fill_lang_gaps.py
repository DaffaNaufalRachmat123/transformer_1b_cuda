"""Fase 3: Close per-language gaps identified in the code11 dataset audit.

Specifically fills:
  1. Python `evidence_grounded_plan` (SFT + DPO): was 0 -> +1,000 rows
  2. Python `review_edit_vs_unchanged` (DPO):     was 0 -> +1,500 pairs
  3. Python & TSX `localize_from_failure` (RL):   Python was 0 -> +900; TSX was 42 -> +250

All train rows strictly satisfy eval_repo(repo) == False, zero overlap with
paired_eval.jsonl and existing RL task IDs, and native BPE token bounds
(<=1024 SFT/DPO, <=383 prompt RL for Kaggle T4 max_seq=768).
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from corpus import CACHE, SKIP, eval_repo, native
from merge_posttrain import valid
from tickets import OUT, PRREV, REV, SOURCE, V21, safe, sections

PY_TEST_RE = re.compile(r"(?i)(?:^|/)(?:__tests__|tests?|specs?)/|(?:test_[^/]+\.py|_test\.py)$")
TSX_TEST_RE = re.compile(r"(?i)(?:^|/)(?:__tests__|tests?|specs?)/|\.(?:test|spec)\.tsx?$")


def clean(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def build_python_plans(tok_len, quota: int = 1000):
    sft_rows, dpo_rows = [], []
    seen = set()
    sys_msg = "Give a concise investigation and verification plan for the failing behavior."

    parquets = [(p, V21, REV, True) for p in sorted(CACHE.glob("v21-*.parquet"))] + [
        (p, SOURCE, PRREV, False) for p in sorted(CACHE.glob("prs-*.parquet"))
    ]
    for pfile, src, rev, has_qf in parquets:
        if len(sft_rows) >= quota:
            break
        cols = [
            "instance_id", "repo", "license", "base_commit", "problem_statement",
            "patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS",
        ] + (["quality_flags"] if has_qf else [])
        for batch in pq.ParquetFile(pfile).iter_batches(batch_size=64, columns=cols):
            if len(sft_rows) >= quota:
                break
            for r in batch.to_pylist():
                iid, repo = r["instance_id"], r["repo"]
                if iid in seen or not repo or eval_repo(repo):
                    continue
                if has_qf and r.get("quality_flags"):
                    continue
                raw_patch = r["patch"] or ""
                if ".py" not in raw_patch or len(raw_patch) >= 120000 or not safe(r):
                    continue
                files = [
                    (p, body)
                    for p, body in sections(clean(raw_patch))
                    if p.endswith(".py") and not SKIP.search(p) and not PY_TEST_RE.search(p)
                ]
                if not 1 <= len(files) <= 3:
                    continue
                path, body = files[0]
                test = clean(r["FAIL_TO_PASS"][0])
                reg = clean(r["PASS_TO_PASS"][0])
                if not test or not reg or test == reg or max(len(test), len(reg)) > 210:
                    continue
                heads = re.findall(r"^@@ [^\n]*? @@\s*([^\n]+)", body, re.M)
                sym = next((h.strip()[:96] for h in heads if len(h.strip()) > 5), "")
                issue = clean(r["problem_statement"]).strip()[:820]
                q = f"{repo}: {issue}\nReported failing test: {test}"
                anchor = f" near `{sym}`" if sym else ""
                chosen = (
                    f"Reproduce `{test}` on the unchanged checkout. Inspect `{path}`{anchor} and trace the behavior reported in the ticket. "
                    f"Make the smallest source change that addresses it. Rerun `{test}` and the regression test `{reg}`."
                )
                rejected = (
                    f"Reproduce `{test}` on the unchanged checkout. Inspect `{path}`{anchor} and update the failing assertion to accept the current result. "
                    f"Leave the implementation unchanged. Rerun only the regression test `{reg}`."
                )
                prefix = f"<|system|>{sys_msg}<|user|>{q}<|assistant|>"
                text = prefix + chosen + "<|end|>"
                if max(tok_len(text.encode()), tok_len((prefix + rejected + "<|end|>").encode())) > 1024:
                    continue
                meta = dict(
                    task=iid,
                    repo=repo,
                    lang="en",
                    code_lang="python",
                    source=src,
                    revision=rev,
                    commit=r["base_commit"],
                    license=r["license"],
                    objective="evidence_grounded_plan",
                )
                s_row = dict(text=text, family="coding", **meta)
                d_row = dict(system=sys_msg, prompt=q, chosen=chosen, rejected=rejected, **meta)
                if valid("sft", s_row) and valid("dpo", d_row):
                    seen.add(iid)
                    sft_rows.append(s_row)
                    dpo_rows.append(d_row)
                    if len(sft_rows) >= quota:
                        break
    return sft_rows, dpo_rows


def build_python_review_dpo(tok_len, quota: int = 1500):
    rows = []
    claimed = set()
    # Avoid duplicating existing DPO (task, chosen) pairs
    dpo_existing = ROOT / "dpo_train_data/train.jsonl"
    if dpo_existing.exists():
        for line in dpo_existing.open():
            r = json.loads(line)
            if r.get("code_lang") == "python":
                claimed.add((r.get("task", ""), r.get("chosen", "")))

    sft_sources = sorted((OUT / "sft").glob("*train.jsonl"))
    for src in sft_sources:
        if len(rows) >= quota:
            break
        for line in src.open():
            r = json.loads(line)
            if r.get("code_lang") != "python" or r.get("objective") != "ticket_edit":
                continue
            repo = r.get("repo", "")
            if not repo or eval_repo(repo):
                continue
            q, _, a = r["text"].partition("<|user|>")[2].partition("<|assistant|>")
            a = clean(a.removesuffix("<|end|>"))
            issue, sep, old = clean(q).rpartition("\nBefore:\n")
            key = (r.get("task", ""), a)
            if not sep or key in claimed or not old or old.split() == a.split():
                continue
            system = "Revise the shown excerpt to address the ticket. Return source only."
            prompt = issue + "\nCurrent excerpt:\n" + old
            prefix = f"<|system|>{system}<|user|>{prompt}<|assistant|>"
            if max(tok_len((prefix + x + "<|end|>").encode()) for x in (a, old)) > 1024:
                continue
            drow = dict(
                system=system,
                prompt=prompt,
                chosen=a,
                rejected=old,
                objective="review_edit_vs_unchanged",
                label_evidence="Historical author edit; no isolated test claim",
            )
            for k, v in r.items():
                if k not in ("text", "family", "objective") and k not in drow:
                    drow[k] = v
            if valid("dpo", drow):
                claimed.add(key)
                rows.append(drow)
                if len(rows) >= quota:
                    break
    return rows


def build_rl_localize_py_tsx(tok_len, quota_py: int = 900, quota_tsx: int = 250):
    used_tasks = set()
    seen_prompts = set()
    # Exclude ALL existing RL tasks, eval tasks, and paired benchmark tasks
    for folder in (OUT / "rl", OUT / "eval"):
        if folder.exists():
            for f in folder.glob("*.jsonl"):
                for line in f.open():
                    r = json.loads(line)
                    if r.get("task"):
                        used_tasks.add(r["task"])
                    if r.get("prompt"):
                        seen_prompts.add(r["prompt"])
    paired = ROOT / "rl_train_data/benchmark/paired_eval.jsonl"
    if paired.exists():
        for line in paired.open():
            used_tasks.add(json.loads(line)["task"])

    quota = {"python": quota_py, "tsx": quota_tsx}
    counts = Counter()
    repos = Counter()
    rows = []
    sys_msg = "Identify the implementation file most likely to need the fix. Return one repository-relative path and no prose."

    parquets = [(p, SOURCE, PRREV) for p in sorted(CACHE.glob("prs-*.parquet"))] + [
        (p, V21, REV) for p in sorted(CACHE.glob("v21-*.parquet"))
    ]
    for pfile, src, rev in parquets:
        if all(counts[k] >= v for k, v in quota.items()):
            break
        cols = [
            "repo", "instance_id", "base_commit", "license",
            "patch", "test_patch", "problem_statement", "FAIL_TO_PASS", "PASS_TO_PASS",
        ]
        for batch in pq.ParquetFile(pfile).iter_batches(batch_size=64, columns=cols):
            if all(counts[k] >= v for k, v in quota.items()):
                break
            for r in batch.to_pylist():
                repo, iid = r["repo"], r["instance_id"]
                if not repo or iid in used_tasks or eval_repo(repo) or repos[repo] >= 35:
                    continue
                raw_patch = r["patch"] or ""
                need_py = counts["python"] < quota["python"]
                need_tsx = counts["tsx"] < quota["tsx"]
                if len(raw_patch) >= 120000 or not ((need_py and ".py" in raw_patch) or (need_tsx and ".tsx" in raw_patch)):
                    continue
                if not safe(r):
                    continue
                files = sections(clean(raw_patch))
                paths = [p for p, _ in files if p.endswith((".py", ".tsx"))]
                if len(files) != 1 or len(paths) != 1:
                    continue
                path = paths[0]
                lang = "python" if path.endswith(".py") else "tsx"
                if counts[lang] >= quota[lang] or SKIP.search(path):
                    continue
                if (lang == "python" and PY_TEST_RE.search(path)) or (lang == "tsx" and TSX_TEST_RE.search(path)):
                    continue
                issue = clean(r["problem_statement"]).strip()
                f2p = clean(r["FAIL_TO_PASS"][0])
                q = f"Repo: {repo}\nIssue: {issue[:820]}\nFailing check: {f2p}"
                if q in seen_prompts or path.lower() in q.lower():
                    continue
                if tok_len(f"<|system|>{sys_msg}<|user|>{q}<|assistant|>".encode()) > 383:
                    continue
                row = dict(
                    system=sys_msg,
                    prompt=q,
                    expected_output=path,
                    mock_input="",
                    setup="code11-path-v1",
                    tests="",
                    kind="repo_path",
                    objective="localize_from_failure",
                    task=iid,
                    lang="en",
                    code_lang=lang,
                    source=src,
                    revision=rev,
                    repo=repo,
                    commit=r["base_commit"],
                    license=r["license"],
                )
                if valid("rl", row):
                    rows.append(row)
                    used_tasks.add(iid)
                    seen_prompts.add(q)
                    counts[lang] += 1
                    repos[repo] += 1
    return rows, counts


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    tok_len = native()
    py_plan_sft, py_plan_dpo = build_python_plans(tok_len, quota=1000)
    py_rev_dpo = build_python_review_dpo(tok_len, quota=1500)
    rl_loc_rows, rl_loc_cnt = build_rl_localize_py_tsx(tok_len, quota_py=900, quota_tsx=250)

    write_jsonl(OUT / "sft/plans_python_train.jsonl", py_plan_sft)
    write_jsonl(OUT / "dpo/plans_python_train.jsonl", py_plan_dpo)
    write_jsonl(OUT / "dpo/review_python_train.jsonl", py_rev_dpo)
    write_jsonl(OUT / "rl/localize_py_tsx_train.jsonl", rl_loc_rows)

    print(json.dumps({
        "sft_plans_python": len(py_plan_sft),
        "dpo_plans_python": len(py_plan_dpo),
        "dpo_review_python": len(py_rev_dpo),
        "rl_localize_py_tsx": dict(rl_loc_cnt),
    }, indent=2))


if __name__ == "__main__":
    main()
