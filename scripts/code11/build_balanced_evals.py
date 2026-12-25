"""Fase 1: Build balanced, zero-leakage holdout evaluation splits for SFT, DPO, and RL.

Outputs under data/code11_post/eval/:
  - sft_tsx_go_eval.jsonl    : 200 TSX + 200 Go SFT holdouts (strictly eval_repo == True)
  - dpo_balanced_eval.jsonl  : 50 TSX + 50 Go + 50 Python (eval_repo == True) +
                               50 EN<->JA + 50 Math/Facts/Science holdouts
  - rl_balanced_eval.jsonl   : 60 math_anchor + 45 assert + 15 code_stdin +
                               40 code11-path-v1 (10 TS, 10 TSX, 10 Go, 10 Python)

All repo-derived rows come strictly from eval_repo(repo) == True and exclude
paired_eval.jsonl benchmark tasks. All carved non-repo rows are deterministically
hashed so the unified post-train publisher excludes them from train splits.
"""
from __future__ import annotations

import hashlib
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
from merge_posttrain import prompt as extract_prompt, qhash, valid
from tickets import LANG, OUT, PRREV, REV, SOURCE, V21, compact, safe, sections

TEST_PATH_RE = re.compile(
    r"(?i)(?:^|/)(?:__tests__|tests?|specs?)/|(?:_test\.go|\.(?:test|spec)\.tsx?|test_[^/]+\.py|_test\.py)$"
)


def clean_str(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n")


def stable_key(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def load_blocked_context():
    """Collect existing eval prompts and offline benchmark task IDs to avoid duplicates."""
    existing_eval_q = set()
    paired_tasks = set()
    for p in [
        ROOT / "sft_train_data/eval.jsonl",
        ROOT / "dpo_train_data/eval.jsonl",
        ROOT / "rl_train_data/eval.jsonl",
    ]:
        if p.exists():
            for line in p.open():
                existing_eval_q.add(qhash(extract_prompt(json.loads(line))))
    paired = ROOT / "rl_train_data/benchmark/paired_eval.jsonl"
    if paired.exists():
        for line in paired.open():
            paired_tasks.add(json.loads(line)["task"])
    return existing_eval_q, paired_tasks


def build_repo_evals(tok_len, existing_eval_q, paired_tasks):
    """Mine strictly eval_repo(repo) == True rows for SFT (TSX/Go), DPO (TSX/Go/Py), RL path (4 langs)."""
    sft_quota = {"tsx": 200, "go": 200}
    dpo_quota = {"tsx": 50, "go": 50, "python": 50}
    rl_path_quota = {"typescript": 10, "tsx": 10, "go": 10, "python": 10}

    sft_rows = []
    dpo_rows = []
    rl_path_rows = []

    sft_cnt = Counter()
    dpo_cnt = Counter()
    rl_cnt = Counter()
    repo_sft_cap = Counter()
    repo_dpo_cap = Counter()
    repo_rl_cap = Counter()
    seen_sft_q = set(existing_eval_q)
    seen_dpo_q = set(existing_eval_q)
    seen_rl_q = set(existing_eval_q)
    seen_rl_tasks = set(paired_tasks)
    seen_tickets = set()

    def sft_done():
        return all(sft_cnt[k] >= v for k, v in sft_quota.items())

    def dpo_done():
        return all(dpo_cnt[k] >= v for k, v in dpo_quota.items())

    def rl_done():
        return all(rl_cnt[k] >= v for k, v in rl_path_quota.items())

    parquet_sources = [
        (p, V21, REV, True) for p in sorted(CACHE.glob("v21-*.parquet"))
    ] + [
        (p, SOURCE, PRREV, False) for p in sorted(CACHE.glob("prs-*.parquet"))
    ]

    for pfile, src_name, rev, has_qf in parquet_sources:
        if sft_done() and dpo_done() and rl_done():
            break
        cols = [
            "instance_id",
            "repo",
            "base_commit",
            "patch",
            "test_patch",
            "problem_statement",
            "license",
            "FAIL_TO_PASS",
            "PASS_TO_PASS",
        ] + (["quality_flags"] if has_qf else [])
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=64, columns=cols):
            if sft_done() and dpo_done() and rl_done():
                break
            for r in batch.to_pylist():
                repo = r["repo"]
                iid = r["instance_id"]
                if not repo or not eval_repo(repo) or iid in seen_tickets:
                    continue
                if has_qf and r.get("quality_flags"):
                    continue
                if not safe(r):
                    continue
                seen_tickets.add(iid)

                patch = clean_str(r["patch"] or "")
                files = sections(patch)
                if not files:
                    continue
                impl_files = [
                    (p, b)
                    for p, b in files
                    if LANG.get(p.split(".")[-1])
                    and not SKIP.search(p)
                    and not TEST_PATH_RE.search(p)
                    and "file mode" not in b[:100]
                ]
                if not impl_files:
                    continue
                issue = clean_str(compact(r["problem_statement"]))
                f2p = list(r["FAIL_TO_PASS"] or [])
                p2p = list(r["PASS_TO_PASS"] or [])
                base_meta = dict(
                    task=iid,
                    lang="en",
                    source=src_name,
                    revision=rev,
                    repo=repo,
                    commit=r["base_commit"],
                    license=r["license"],
                )

                # --- 1) RL code11-path-v1 holdout (TS, TSX, Go, Python) ---
                if (
                    len(files) == 1
                    and len(impl_files) == 1
                    and iid not in seen_rl_tasks
                    and f2p
                ):
                    path, _ = impl_files[0]
                    lang = LANG[path.split(".")[-1]]
                    if (
                        lang in rl_path_quota
                        and rl_cnt[lang] < rl_path_quota[lang]
                        and repo_rl_cap[(lang, repo)] < 3
                        and path.lower() not in issue.lower()
                    ):
                        sys_msg = "Identify the implementation file most likely to need the fix. Return one repository-relative path and no prose."
                        q = clean_str(f"Repo: {repo}\nIssue: {issue[:820]}\nFailing check: {f2p[0]}")
                        qh = qhash(q)
                        prefix = f"<|system|>{sys_msg}<|user|>{q}<|assistant|>"
                        if qh not in seen_rl_q and tok_len(prefix.encode()) <= 383:
                            row = dict(
                                system=sys_msg,
                                prompt=q,
                                expected_output=path,
                                mock_input="",
                                setup="code11-path-v1",
                                tests="",
                                kind="repo_path",
                                objective="localize_from_failure",
                                code_lang=lang,
                                **base_meta,
                            )
                            if valid("rl", row):
                                rl_path_rows.append(row)
                                rl_cnt[lang] += 1
                                repo_rl_cap[(lang, repo)] += 1
                                seen_rl_q.add(qh)
                                seen_rl_tasks.add(iid)

                # --- 2) SFT TSX/Go & DPO TSX/Go/Python ---
                for path, body in impl_files[:2]:
                    lang = LANG[path.split(".")[-1]]
                    # 2a. Evidence-grounded plan (adds diversity to SFT & DPO)
                    if f2p and p2p and f2p[0] != p2p[0] and max(len(f2p[0]), len(p2p[0])) <= 210:
                        heads = re.findall(r"^@@ [^\n]*? @@\s*([^\n]+)", body, re.M)
                        sym = next((h.strip()[:96] for h in heads if len(h.strip()) > 5), "")
                        anchor = f" near `{sym}`" if sym else ""
                        sys_p = "Give a concise investigation and verification plan for the failing behavior."
                        q_p = clean_str(f"{repo}: {issue[:820]}\nReported failing test: {f2p[0]}")
                        a_p = clean_str(
                            f"Reproduce `{f2p[0]}` on the unchanged checkout. Inspect `{path}`{anchor} and trace the behavior reported in the ticket. Make the smallest source change that addresses it. Rerun `{f2p[0]}` and the regression test `{p2p[0]}`."
                        )
                        alt_p = clean_str(
                            f"Reproduce `{f2p[0]}` on the unchanged checkout. Inspect `{path}`{anchor} and update the failing assertion to accept the current result. Leave the implementation unchanged. Rerun only the regression test `{p2p[0]}`."
                        )
                        prefix_p = f"<|system|>{sys_p}<|user|>{q_p}<|assistant|>"
                        text_p = prefix_p + a_p + "<|end|>"
                        qh_p = qhash(q_p)

                        if (
                            lang in sft_quota
                            and sft_cnt[lang] < sft_quota[lang]
                            and sft_cnt[(lang, "plan")] < 40
                            and repo_sft_cap[(lang, repo)] < 15
                            and qh_p not in seen_sft_q
                            and tok_len(text_p.encode()) <= 1024
                        ):
                            row = dict(
                                text=text_p,
                                family="coding",
                                code_lang=lang,
                                objective="evidence_grounded_plan",
                                **base_meta,
                            )
                            if valid("sft", row):
                                sft_rows.append(row)
                                sft_cnt[lang] += 1
                                sft_cnt[(lang, "plan")] += 1
                                repo_sft_cap[(lang, repo)] += 1
                                seen_sft_q.add(qh_p)

                        if (
                            lang in dpo_quota
                            and dpo_cnt[lang] < dpo_quota[lang]
                            and dpo_cnt[(lang, "plan")] < 12
                            and repo_dpo_cap[(lang, repo)] < 8
                            and qh_p not in seen_dpo_q
                            and max(tok_len((prefix_p + x + "<|end|>").encode()) for x in (a_p, alt_p)) <= 1024
                        ):
                            row = dict(
                                system=sys_p,
                                prompt=q_p,
                                chosen=a_p,
                                rejected=alt_p,
                                code_lang=lang,
                                objective="evidence_grounded_plan",
                                **base_meta,
                            )
                            if valid("dpo", row):
                                dpo_rows.append(row)
                                dpo_cnt[lang] += 1
                                dpo_cnt[(lang, "plan")] += 1
                                repo_dpo_cap[(lang, repo)] += 1
                                seen_dpo_q.add(qh_p)

                    # 2b. Localize (SFT) & impl_vs_test (DPO)
                    if len(impl_files) == 1 and f2p:
                        coverage = f2p[:3]
                        sys_l = "Which source path should be inspected first? Return a single path."
                        q_l = clean_str(f"{issue}\nFailing tests: " + ", ".join(coverage))
                        prefix_l = f"<|system|>{sys_l}<|user|>{q_l}<|assistant|>"
                        text_l = prefix_l + path + "<|end|>"
                        qh_l = qhash(q_l)

                        if (
                            lang in sft_quota
                            and sft_cnt[lang] < sft_quota[lang]
                            and sft_cnt[(lang, "loc")] < 40
                            and repo_sft_cap[(lang, repo)] < 15
                            and qh_l not in seen_sft_q
                            and tok_len(text_l.encode()) <= 1024
                        ):
                            row = dict(
                                text=text_l,
                                family="coding",
                                code_lang=lang,
                                objective="localize_from_failure",
                                **base_meta,
                            )
                            if valid("sft", row):
                                sft_rows.append(row)
                                sft_cnt[lang] += 1
                                sft_cnt[(lang, "loc")] += 1
                                repo_sft_cap[(lang, repo)] += 1
                                seen_sft_q.add(qh_l)

                        test_paths = [x for x, _ in sections(clean_str(r["test_patch"] or "")) if x != path]
                        if (
                            test_paths
                            and lang in dpo_quota
                            and dpo_cnt[lang] < dpo_quota[lang]
                            and dpo_cnt[(lang, "impl_vs_test")] < 15
                            and repo_dpo_cap[(lang, repo)] < 8
                            and qh_l not in seen_dpo_q
                            and max(tok_len((prefix_l + x + "<|end|>").encode()) for x in (path, test_paths[0])) <= 1024
                        ):
                            row = dict(
                                system=sys_l,
                                prompt=q_l,
                                chosen=path,
                                rejected=test_paths[0],
                                code_lang=lang,
                                objective="implementation_vs_test_path",
                                **base_meta,
                            )
                            if valid("dpo", row):
                                dpo_rows.append(row)
                                dpo_cnt[lang] += 1
                                dpo_cnt[(lang, "impl_vs_test")] += 1
                                repo_dpo_cap[(lang, repo)] += 1
                                seen_dpo_q.add(qh_l)

                    # 2c. Ticket edit (SFT) & review/patch vs unchanged (DPO)
                    for part in re.split(r"^@@ [^\n]* @@[^\n]*\n", body, flags=re.M)[1:][:2]:
                        lines = [ln for ln in part.splitlines() if ln and ln[0] in " +-"]
                        before = "\n".join(ln[1:] for ln in lines if ln[0] != "+")
                        after = "\n".join(ln[1:] for ln in lines if ln[0] != "-")
                        if not 28 < min(len(before), len(after)) or max(len(before), len(after)) > 2400:
                            continue
                        if before.split() == after.split():
                            continue
                        sys_e = "Return the revised source excerpt only."
                        q_e = clean_str(f"{issue}\nFile: {path}\nBefore:\n{before}")
                        prefix_e = f"<|system|>{sys_e}<|user|>{q_e}<|assistant|>"
                        text_e = prefix_e + after + "<|end|>"
                        qh_e = qhash(q_e)

                        if (
                            lang in sft_quota
                            and sft_cnt[lang] < sft_quota[lang]
                            and repo_sft_cap[(lang, repo)] < 15
                            and qh_e not in seen_sft_q
                            and tok_len(text_e.encode()) <= 1024
                        ):
                            row = dict(
                                text=text_e,
                                family="coding",
                                code_lang=lang,
                                objective="ticket_edit",
                                **base_meta,
                            )
                            if valid("sft", row):
                                sft_rows.append(row)
                                sft_cnt[lang] += 1
                                sft_cnt[(lang, "edit")] += 1
                                repo_sft_cap[(lang, repo)] += 1
                                seen_sft_q.add(qh_e)

                        if (
                            lang in dpo_quota
                            and dpo_cnt[lang] < dpo_quota[lang]
                            and repo_dpo_cap[(lang, repo)] < 8
                            and qh_e not in seen_dpo_q
                            and max(tok_len((prefix_e + x + "<|end|>").encode()) for x in (after, before)) <= 1024
                        ):
                            obj_name = (
                                "patch_vs_failing_base"
                                if len(files) == 1 and len(re.findall(r"^@@ ", body, re.M)) == 1
                                else "review_edit_vs_unchanged"
                            )
                            row = dict(
                                system=sys_e,
                                prompt=q_e,
                                chosen=after,
                                rejected=before,
                                code_lang=lang,
                                objective=obj_name,
                                **base_meta,
                            )
                            if valid("dpo", row):
                                dpo_rows.append(row)
                                dpo_cnt[lang] += 1
                                dpo_cnt[(lang, obj_name)] += 1
                                repo_dpo_cap[(lang, repo)] += 1
                                seen_dpo_q.add(qh_e)
                        break  # 1 hunk per file to maximize repo diversity

    return sft_rows, dpo_rows, rl_path_rows, sft_cnt, dpo_cnt, rl_cnt


def carve_non_repo_dpo_eval(tok_len, existing_eval_q):
    """Deterministically carve balanced EN<->JA, Math, Facts, Science DPO eval pairs."""
    buckets = {
        "trans_enja": 25,
        "trans_jaen": 25,
        "math_en": 13,
        "math_ja": 12,
        "facts_en": 8,
        "facts_ja": 7,
        "science": 10,
    }
    candidates = {k: [] for k in buckets}

    sources = [
        ROOT / "sft_data/dpo_ceiling_enja/train.jsonl",
        ROOT / "sft_data/dpo_v9_50b/v9_dpo_hard_train.jsonl",
    ]
    for src in sources:
        if not src.exists():
            continue
        for line in src.open():
            r = json.loads(line)
            if not valid("dpo", r):
                continue
            qh = qhash(r["prompt"])
            if qh in existing_eval_q:
                continue
            prefix = f"<|system|>{r.get('system', '')}<|user|>{r['prompt']}<|assistant|>"
            if max(tok_len((prefix + r[k] + "<|end|>").encode()) for k in ("chosen", "rejected")) > 1024:
                continue
            task = str(r.get("task", "")).lower()
            lang = str(r.get("lang", "")).lower()
            b = None
            if "trans" in task:
                if lang == "en-ja" or "en_ja" in task or "enja" in task:
                    b = "trans_enja"
                elif lang == "ja-en" or "ja_en" in task or "jaen" in task:
                    b = "trans_jaen"
            elif "math" in task:
                b = "math_ja" if lang == "ja" else "math_en"
            elif "fact" in task:
                b = "facts_ja" if lang == "ja" else "facts_en"
            elif "science" in task or "sci" in task:
                b = "science"
            if b:
                key = stable_key(r["prompt"])
                # Re-order keys cleanly so system/prompt/chosen/rejected come first for C++ parser
                clean_row = dict(
                    system=clean_str(r.get("system", "")),
                    prompt=clean_str(r["prompt"]),
                    chosen=clean_str(r["chosen"]),
                    rejected=clean_str(r["rejected"]),
                    eval_bucket=b,
                )
                for k, v in r.items():
                    if k not in clean_row:
                        clean_row[k] = v
                candidates[b].append((key, clean_row))

    chosen = []
    seen_q = set(existing_eval_q)
    counts = Counter()
    for b, quota in buckets.items():
        candidates[b].sort(key=lambda x: x[0])
        for _, row in candidates[b]:
            qh = qhash(row["prompt"])
            if qh in seen_q:
                continue
            seen_q.add(qh)
            chosen.append(row)
            counts[b] += 1
            if counts[b] >= quota:
                break
    return chosen, counts


def carve_non_repo_rl_eval(tok_len, existing_eval_q):
    """Deterministically carve balanced math_anchor, assert, and code_stdin RL eval rows."""
    buckets = {
        "math_en": 30,
        "math_ja": 30,
        "assert_en": 25,
        "assert_ja": 20,
        "code_stdin": 15,
    }
    candidates = {k: [] for k in buckets}
    for line in (ROOT / "rl_train_data/train.jsonl").open():
        r = json.loads(line)
        kind = r.get("kind", "")
        if r.get("setup", ""):
            continue
        if kind not in ("math_anchor", "assert", "code_stdin"):
            continue
        qh = qhash(r["prompt"])
        if qh in existing_eval_q:
            continue
        sys_msg = r.get("system") or "You are a coding assistant."
        prefix = f"<|system|>{sys_msg}<|user|>{r['prompt']}<|assistant|>"
        if tok_len(prefix.encode()) > 383:
            continue
        lang = r.get("lang", "en")
        if kind == "math_anchor":
            b = "math_ja" if lang == "ja" else "math_en"
        elif kind == "assert":
            b = "assert_ja" if lang == "ja" else "assert_en"
        else:
            b = "code_stdin"
        clean_row = dict(
            system=clean_str(r.get("system", "")),
            prompt=clean_str(r["prompt"]),
            setup=r.get("setup", ""),
            tests=clean_str(r.get("tests", "")),
            expected_output=clean_str(r.get("expected_output", "")),
            mock_input=clean_str(r.get("mock_input", "")),
            eval_bucket=b,
        )
        for k, v in r.items():
            if k not in clean_row:
                clean_row[k] = v
        candidates[b].append((stable_key(r["prompt"]), clean_row))

    chosen = []
    seen_q = set(existing_eval_q)
    counts = Counter()
    for b, quota in buckets.items():
        candidates[b].sort(key=lambda x: x[0])
        for _, row in candidates[b]:
            qh = qhash(row["prompt"])
            if qh in seen_q:
                continue
            seen_q.add(qh)
            chosen.append(row)
            counts[b] += 1
            if counts[b] >= quota:
                break
    return chosen, counts


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    tok_len = native()
    existing_eval_q, paired_tasks = load_blocked_context()

    sft_rows, dpo_repo_rows, rl_path_rows, sft_cnt, dpo_repo_cnt, rl_path_cnt = build_repo_evals(
        tok_len, existing_eval_q, paired_tasks
    )
    dpo_nonrepo_rows, dpo_nonrepo_cnt = carve_non_repo_dpo_eval(tok_len, existing_eval_q)
    rl_nonrepo_rows, rl_nonrepo_cnt = carve_non_repo_rl_eval(tok_len, existing_eval_q)

    dpo_all = dpo_repo_rows + dpo_nonrepo_rows
    rl_all = rl_nonrepo_rows + rl_path_rows

    ev_dir = OUT / "eval"
    write_jsonl(ev_dir / "sft_tsx_go_eval.jsonl", sft_rows)
    write_jsonl(ev_dir / "dpo_balanced_eval.jsonl", dpo_all)
    write_jsonl(ev_dir / "rl_balanced_eval.jsonl", rl_all)

    summary = {
        "sft_tsx_go_eval": {"total": len(sft_rows), "breakdown": {str(k): v for k, v in sft_cnt.items()}},
        "dpo_balanced_eval": {
            "total": len(dpo_all),
            "repo": {str(k): v for k, v in dpo_repo_cnt.items()},
            "non_repo": dict(dpo_nonrepo_cnt),
        },
        "rl_balanced_eval": {
            "total": len(rl_all),
            "path": dict(rl_path_cnt),
            "non_repo": dict(rl_nonrepo_cnt),
        },
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
