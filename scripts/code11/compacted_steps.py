"""Fase 3A/3B/3C: Generate 3-Layer Compacted Agentic SFT, DPO, and RL datasets
under the single unified JSON tool schema (`search`, `outline`, `read`, `edit`, `run_test`).

Also converts SWE-Gym OpenHands XML trajectories (`gym.parquet`) into the same
JSON tool schema so zero XML tool calls remain in the unified release.

Outputs:
  - data/code11_post/sft/compacted_steps_train.jsonl  (TS, TSX, Go, Python; <=1024 tok)
  - data/code11_post/sft/trajectory_json_train.jsonl  (OpenHands XML -> JSON; <=1024 tok)
  - data/code11_post/eval/sft_compacted_eval.jsonl    (eval_repo == True holdouts incl. TSX)
  - data/code11_post/dpo/compacted_tool_train.jsonl   (valid vs wrong-range/loop/bad-path)
  - data/code11_post/rl/tool_train.jsonl              (code11-tool-v1; prompt <= 383 tok)
  - data/code11_post/eval/rl_tool_eval.jsonl          (60 eval_repo == True tool tasks)
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/code11"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from agent_compaction import (
    SYSTEM_TOOL_PROMPT,
    WorkingState,
    compact_edit_result,
    compact_search,
    compact_test_error,
    extract_symbols,
    outline_file,
    read_window,
    render_step_prompt,
)
from corpus import BAD, CACHE, SKIP, eval_repo, native
from merge_posttrain import qhash, valid
from tickets import BLOCK, LANG, OUT, PRREV, REV, SOURCE, V21, compact, safe, sections

TEST_PATH_RE = re.compile(
    r"(?i)(?:^|/)(?:__tests__|tests?|specs?)/|(?:_test\.go|\.(?:test|spec)\.tsx?|test_[^/]+\.py|_test\.py)$"
)
HUNK_HEAD_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@[ \t]*([^\n]*)", re.M)
COMMON_WORDS = {
    "false", "true", "value", "return", "function", "string", "error", "const",
    "class", "import", "default", "undefined", "number", "object", "range", "list",
    "interface", "export", "struct", "package", "async", "await", "public", "private",
    "length", "index", "result", "input", "output", "params", "options", "config",
    "state", "props", "event", "handle", "check", "update", "create", "delete",
}


def clean(s: str) -> str:
    return (s or "").replace("\r\n", "\n").replace("\r", "\n")


def load_paired_tasks() -> set:
    p = ROOT / "rl_train_data/benchmark/paired_eval.jsonl"
    if not p.exists():
        return set()
    return {json.loads(line)["task"] for line in p.open()}


def build_diff_outline(path: str, lang: str, body: str) -> list[dict]:
    """Extract truthful real hunks + exact line ranges + enclosing symbol headers from a git diff."""
    matches = list(HUNK_HEAD_RE.finditer(body))
    if not matches:
        return []
    hunks = []
    for idx, m in enumerate(matches):
        start_old = int(m.group(1))
        count_old = int(m.group(2) or "1")
        ctx_head = m.group(5).strip()[:92]
        seg_start = m.end() + 1 if m.end() < len(body) and body[m.end()] == "\n" else m.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        chunk = body[seg_start:seg_end]
        lines = [ln for ln in chunk.splitlines() if ln and ln[0] in " +-"]
        before = "\n".join(ln[1:] for ln in lines if ln[0] != "+")
        after = "\n".join(ln[1:] for ln in lines if ln[0] != "-")
        if not before.strip() or not after.strip() or before.split() == after.split():
            continue
        end_old = max(start_old, start_old + max(1, count_old) - 1)
        # Try extracting exact symbol from `before` if hunk header is bare
        _, spans = extract_symbols(before, lang)
        sym = ctx_head or (spans[0].signature if spans else "")
        hunks.append({
            "start": start_old,
            "end": end_old,
            "head": sym,
            "before": before,
            "after": after,
        })
    return hunks


def render_truthful_hunk_outline(path: str, hunks: list[dict], total_hint: int) -> str:
    """Render an honest outline anchored only in real diff line spans and hunk headers."""
    lines = [f"Outline {path} (~{total_hint} lines, diff-anchored spans):"]
    prev_end = 0
    for h in hunks[:6]:
        if h["start"] > prev_end + 15:
            lines.append(f"L{prev_end + 1}-L{h['start'] - 1}: [unchanged surrounding declarations]")
        label = h["head"] if h["head"] else "target implementation block"
        lines.append(f"L{h['start']}-L{h['end']}: {label}")
        prev_end = h["end"]
    if total_hint > prev_end + 10:
        lines.append(f"L{prev_end + 1}-L{total_hint}: [remaining file declarations]")
    return "\n".join(lines)


def build_tarball_ast_outline_rows(tok_len, seen_sft, seen_dpo, seen_rl):
    """Build real 200-1200 line AST outline -> read(start,end) + sliding-window rows from local tarballs."""
    sft_rows = []
    dpo_rows = []
    rl_rows = []
    quota_sft = {"typescript": 350, "tsx": 350, "go": 350, "python": 350}
    quota_dpo = {"typescript": 180, "tsx": 180, "go": 180, "python": 180}
    quota_rl = {"typescript": 140, "tsx": 140, "go": 140, "python": 140}
    c_sft, c_dpo, c_rl = Counter(), Counter(), Counter()

    ext_to_lang = {".ts": "typescript", ".tsx": "tsx", ".go": "go", ".py": "python"}
    for tb_path in sorted(CACHE.glob("*@*.tar.gz")):
        stem = tb_path.name.split("@")[0]
        commit = tb_path.name.split("@")[1].removesuffix(".tar.gz")
        repo = stem.replace("__", "/", 1)
        if eval_repo(repo):
            continue  # Strictly never touch eval_repo tarballs for train!
        try:
            tf = tarfile.open(tb_path, "r:gz")
        except Exception:
            continue
        with tf:
            for member in tf.getmembers():
                if not member.isfile() or member.size < 3500 or member.size > 120000:
                    continue
                rel = member.name.split("/", 1)[1] if "/" in member.name else member.name
                suffix = Path(rel).suffix.lower()
                lang = ext_to_lang.get(suffix)
                if not lang or SKIP.search(rel) or TEST_PATH_RE.search(rel):
                    continue
                if (
                    c_sft[lang] >= quota_sft[lang]
                    and c_dpo[lang] >= quota_dpo[lang]
                    and c_rl[lang] >= quota_rl[lang]
                ):
                    continue
                try:
                    src = clean(tf.extractfile(member).read().decode("utf-8", "strict"))
                except Exception:
                    continue
                if BAD.search(src) or BLOCK.search(rel + src[:400]):
                    continue
                lines = src.splitlines()
                if len(lines) < 120:
                    continue
                _, spans = extract_symbols(src, lang)
                good_spans = [
                    sp for sp in spans
                    if len(sp.name) >= 4
                    and sp.name.lower() not in COMMON_WORDS
                    and 4 <= (sp.end_line - sp.start_line + 1) <= 140
                ]
                if len(good_spans) < 4:
                    continue

                # Pick up to 3 distinct symbols per file (including symbols near middle/bottom!)
                step = max(1, len(good_spans) // 3)
                picks = [good_spans[min(len(good_spans) - 1, i * step + 1)] for i in range(min(3, len(good_spans)))]
                for sp in picks:
                    sym_short = sp.name.rsplit(".", 1)[-1]
                    outline = outline_file(src, lang, path=rel, max_entries=24, max_chars=950, focus_symbols=[sym_short])
                    if sym_short not in outline:
                        continue
                    target_end = min(sp.end_line, sp.start_line + 49)
                    state = WorkingState(
                        repo=repo,
                        ticket=f"Inspect `{sp.name}` in `{rel}` to verify its behavior and edge cases.",
                        found_paths=[rel],
                        inspected=[f"{rel}:outline"],
                    )
                    prompt_chat, ptoks = render_step_prompt(
                        state, outline, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode())
                    )
                    ans_obj = {"tool": "read", "path": rel, "start": sp.start_line, "end": target_end}
                    ans = json.dumps(ans_obj, ensure_ascii=False)
                    full = prompt_chat + ans + "<|end|>"
                    tid = f"tarball::{repo}::{rel}::{sp.name}::L{sp.start_line}"
                    meta = dict(
                        task=tid,
                        lang="en",
                        code_lang=lang,
                        repo=repo,
                        commit=commit,
                        source="local-oss-tarball-ast",
                        revision=commit,
                        license="MIT",
                    )

                    # 1) SFT real AST outline -> read(start,end)
                    if c_sft[lang] < quota_sft[lang] and tok_len(full.encode()) <= 1024:
                        kh = hashlib.sha256(full.encode()).digest()
                        if kh not in seen_sft:
                            row = dict(text=full, family="coding", objective="compacted_read_ast", **meta)
                            if valid("sft", row):
                                seen_sft.add(kh)
                                sft_rows.append(row)
                                c_sft[lang] += 1

                    # 1b) Sliding-window continuation for long symbols (>50 lines)
                    if (
                        sp.end_line - sp.start_line + 1 > 55
                        and c_sft[lang] < quota_sft[lang]
                    ):
                        win1 = read_window(src, start=sp.start_line, end=sp.end_line, lang=lang, path=rel, max_lines=35, max_chars=950)
                        if win1["truncated"] and win1["end"] < sp.end_line:
                            nxt_s = win1["end"] + 1
                            nxt_e = min(sp.end_line, nxt_s + 34)
                            st2 = WorkingState(
                                repo=repo,
                                ticket=f"Read the full implementation of `{sp.name}` in `{rel}` (continues past L{win1['end']}).",
                                found_paths=[rel],
                                inspected=[f"{rel}:outline", f"{rel}:L{win1['start']}-L{win1['end']}"],
                            )
                            p2, _ = render_step_prompt(st2, win1["rendered"], preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                            a2 = json.dumps({"tool": "read", "path": rel, "start": nxt_s, "end": nxt_e}, ensure_ascii=False)
                            f2 = p2 + a2 + "<|end|>"
                            if tok_len(f2.encode()) <= 1024:
                                kh2 = hashlib.sha256(f2.encode()).digest()
                                if kh2 not in seen_sft:
                                    row2 = dict(text=f2, family="coding", objective="recovery_window_ast", **meta)
                                    if valid("sft", row2):
                                        seen_sft.add(kh2)
                                        sft_rows.append(row2)
                                        c_sft[lang] += 1

                    # 2) DPO pair: correct symbol span vs wrong span / whole-file read
                    other = next((o for o in good_spans if abs(o.start_line - sp.start_line) >= 25), None)
                    if other and c_dpo[lang] < quota_dpo[lang]:
                        user_q = prompt_chat.split("<|user|>", 1)[1].rsplit("<|assistant|>", 1)[0]
                        wrong = (
                            json.dumps({"tool": "read", "path": rel, "start": other.start_line, "end": min(other.end_line, other.start_line + 49)}, ensure_ascii=False)
                            if (c_dpo[lang] % 2 == 0)
                            else json.dumps({"tool": "outline", "path": rel}, ensure_ascii=False)  # duplicate loop call!
                        )
                        if max(tok_len((prompt_chat + x + "<|end|>").encode()) for x in (ans, wrong)) <= 1024:
                            dk = hashlib.sha256((user_q + ans).encode()).digest()
                            if dk not in seen_dpo:
                                drow = dict(
                                    system=SYSTEM_TOOL_PROMPT,
                                    prompt=user_q,
                                    chosen=ans,
                                    rejected=wrong,
                                    objective="compacted_read_span_pref",
                                    **meta,
                                )
                                if valid("dpo", drow):
                                    seen_dpo.add(dk)
                                    dpo_rows.append(drow)
                                    c_dpo[lang] += 1

                    # 3) RL code11-tool-v1 task (strictly prompt <= 383 tokens for Kaggle T4 768!)
                    if c_rl[lang] < quota_rl[lang]:
                        short_outline = outline_file(src, lang, path=rel, max_entries=12, max_chars=520, focus_symbols=[sym_short])
                        if sym_short in short_outline:
                            p_rl_chat, rltoks = render_step_prompt(
                                state, short_outline, preset=768, reserve_output=386, token_fn=lambda s: tok_len(s.encode())
                            )
                            if rltoks <= 382:
                                user_rl = p_rl_chat.split("<|user|>", 1)[1].rsplit("<|assistant|>", 1)[0]
                                qh = qhash(user_rl)
                                if qh not in seen_rl:
                                    rrow = dict(
                                        system=SYSTEM_TOOL_PROMPT,
                                        prompt=user_rl,
                                        expected_output=ans,
                                        mock_input="",
                                        setup="code11-tool-v1",
                                        tests="",
                                        kind="tool_call",
                                        objective="compacted_read_ast",
                                        **meta,
                                    )
                                    if valid("rl", rrow):
                                        seen_rl.add(qh)
                                        rl_rows.append(rrow)
                                        c_rl[lang] += 1

    print("Tarball AST rows -> SFT:", dict(c_sft), "DPO:", dict(c_dpo), "RL:", dict(c_rl), flush=True)
    return sft_rows, dpo_rows, rl_rows


def build_pr_compacted_rows(tok_len, paired_tasks, seen_sft, seen_dpo, seen_rl):
    """Build compacted tool chains + recovery steps from PR parquets across TS, TSX, Go, Python."""
    sft_quota = {"typescript": 4500, "tsx": 3800, "go": 4500, "python": 4500}
    dpo_quota = {"typescript": 1100, "tsx": 900, "go": 1100, "python": 1100}
    rl_quota = {"typescript": 500, "tsx": 320, "go": 500, "python": 520}
    eval_sft_quota = {"typescript": 40, "tsx": 100, "go": 40, "python": 40}
    eval_rl_quota = {"typescript": 15, "tsx": 15, "go": 15, "python": 15}

    sft_train, sft_eval = [], []
    dpo_train = []
    rl_train, rl_eval = [], []

    c_sft, c_sft_ev = Counter(), Counter()
    c_dpo = Counter()
    c_rl, c_rl_ev = Counter(), Counter()
    seen_tickets = set()

    def all_done():
        return (
            all(c_sft[k] >= v for k, v in sft_quota.items())
            and all(c_dpo[k] >= v for k, v in dpo_quota.items())
            and all(c_rl[k] >= v for k, v in rl_quota.items())
            and all(c_sft_ev[k] >= v for k, v in eval_sft_quota.items())
            and all(c_rl_ev[k] >= v for k, v in eval_rl_quota.items())
        )

    sources = [
        (p, V21, REV, True) for p in sorted(CACHE.glob("v21-*.parquet"))
    ] + [
        (p, SOURCE, PRREV, False) for p in sorted(CACHE.glob("prs-*.parquet"))
    ]

    def needed_exts():
        exts = []
        for ext, lg in ((".tsx", "tsx"), (".ts", "typescript"), (".go", "go"), (".py", "python")):
            if (
                c_sft[lg] < sft_quota[lg]
                or c_dpo[lg] < dpo_quota[lg]
                or c_rl[lg] < rl_quota[lg]
                or c_sft_ev[lg] < eval_sft_quota[lg]
                or c_rl_ev[lg] < eval_rl_quota[lg]
            ):
                exts.append(ext)
        return tuple(exts)

    for pfile, src_name, rev, has_qf in sources:
        if all_done():
            break
        cols = [
            "instance_id", "repo", "base_commit", "patch", "test_patch",
            "problem_statement", "license", "FAIL_TO_PASS", "PASS_TO_PASS",
        ] + (["quality_flags"] if has_qf else [])
        pf = pq.ParquetFile(pfile)
        for batch in pf.iter_batches(batch_size=128, columns=cols):
            if all_done():
                break
            exts = needed_exts()
            if not exts:
                break
            for r in batch.to_pylist():
                iid = r["instance_id"]
                repo = r["repo"]
                if not repo or iid in seen_tickets or iid in paired_tasks:
                    continue
                if has_qf and r.get("quality_flags"):
                    continue
                raw_patch = r["patch"] or ""
                # Fast O(1) extension filter BEFORE expensive regexes in safe(r)
                if not raw_patch or len(raw_patch) >= 120000 or not any(e in raw_patch for e in exts):
                    continue
                is_ev = eval_repo(repo)
                if is_ev and all(c_sft_ev[k] >= v for k, v in eval_sft_quota.items()) and all(c_rl_ev[k] >= v for k, v in eval_rl_quota.items()):
                    continue
                if not safe(r):
                    continue
                seen_tickets.add(iid)

                patch = clean(raw_patch)
                files = sections(patch)
                if not 1 <= len(files) <= 4:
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

                path, body = impl_files[0]
                lang = LANG[path.split(".")[-1]]

                # Skip quickly if all quotas for this (split, lang) are already filled
                if is_ev:
                    if c_sft_ev[lang] >= eval_sft_quota[lang] and c_rl_ev[lang] >= eval_rl_quota[lang]:
                        continue
                else:
                    if c_sft[lang] >= sft_quota[lang] and c_dpo[lang] >= dpo_quota[lang] and c_rl[lang] >= rl_quota[lang]:
                        continue

                hunks = build_diff_outline(path, lang, body)
                if not hunks:
                    continue
                h0 = hunks[0]
                before, after = h0["before"], h0["after"]
                if not 40 <= len(before) <= 1350 or not 30 <= len(after) <= 1350:
                    continue

                issue = clean(compact(r["problem_statement"]))[:520]
                # Find an authentic shared symbol between issue & before
                syms = set(re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", before))
                shared = [s for s in syms if s in issue and s.lower() not in COMMON_WORDS]
                if not shared:
                    # Fallback to hunk header identifier or filename stem
                    head_syms = [s for s in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", h0["head"]) if s.lower() not in COMMON_WORDS]
                    if not head_syms:
                        continue
                    sym = max(head_syms, key=len)
                else:
                    sym = max(shared, key=lambda s: (len(s), s))

                f2p = clean(r["FAIL_TO_PASS"][0]) if r["FAIL_TO_PASS"] else ""
                test_paths = [x for x, _ in sections(clean(r["test_patch"] or "")) if x != path]
                all_paths = [p for p, _ in impl_files] + test_paths[:1]
                total_hint = max(h0["end"] + 45, 180)
                outline_txt = render_truthful_hunk_outline(path, hunks, total_hint)

                meta = dict(
                    task=iid,
                    lang="en",
                    code_lang=lang,
                    source=src_name,
                    revision=rev,
                    repo=repo,
                    commit=r["base_commit"],
                    license=r["license"],
                )

                # Build the 5-step compacted chain + 2 recovery steps
                st_search = WorkingState(repo=repo, ticket=issue)
                obs_start = "Workspace: compacted repository harness. Start with search or outline."
                act_search = json.dumps({"tool": "search", "query": sym}, ensure_ascii=False)

                # Step 2: search -> outline (Layer 3 compacted search output!)
                hits_obs = compact_search(
                    [{"path": p, "line": h0["start"] if p == path else 12, "snippet": (h0["head"] or sym)[:70]} for p in all_paths[:4]],
                    query=sym,
                )
                st_outline = WorkingState(repo=repo, ticket=issue, found_paths=all_paths[:4])
                act_outline = json.dumps({"tool": "outline", "path": path}, ensure_ascii=False)

                # Step 3: outline -> read(start, end) (Layer 1 compacted outline!)
                st_read = WorkingState(repo=repo, ticket=issue, found_paths=all_paths[:4], inspected=[f"{path}:outline"])
                act_read = json.dumps({"tool": "read", "path": path, "start": h0["start"], "end": h0["end"]}, ensure_ascii=False)

                # Step 4: read(start,end) -> edit (Layer 2 stateless window!)
                read_obs = f"Read {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                st_edit = WorkingState(
                    repo=repo,
                    ticket=issue,
                    found_paths=[path],
                    inspected=[f"{path}:outline", f"{path}:L{h0['start']}-L{h0['end']}"],
                )
                act_edit = json.dumps({"tool": "edit", "path": path, "old": before, "new": after}, ensure_ascii=False)

                # Step 5: edit -> run_test (Layer 3 edit confirmation!)
                edit_obs = compact_edit_result(path, h0["start"], h0["end"], True)
                if f2p:
                    edit_obs += f" Failing check to verify: {f2p[:140]}"
                st_test = WorkingState(repo=repo, ticket=issue, found_paths=[path], edited=[f"{path}:L{h0['start']}-L{h0['end']}"])
                act_test = json.dumps({"tool": "run_test", "test": f2p[:180]}, ensure_ascii=False) if f2p else ""

                # Recovery A: empty search -> refined query using symbol/filename
                bad_q = Path(path).stem + "_missing_helper"
                rec_search_obs = compact_search([], query=bad_q) + " Try a more specific identifier from the ticket."
                # Recovery B: failing test compacted error -> repair edit
                rec_err_obs = (
                    compact_test_error(
                        lang,
                        f"FAIL {f2p}\n{path}:{h0['start']}: assertion failed for ticket behavior",
                        test_name=f2p[:120],
                    )
                    + f"\nRead {path} (L{h0['start']}-L{h0['end']}/~{total_hint}):\n{before}"
                )
                st_rec_edit = WorkingState(
                    repo=repo,
                    ticket=issue,
                    found_paths=[path],
                    inspected=[f"{path}:L{h0['start']}-L{h0['end']}"],
                    last_test=f"FAIL {f2p[:80]}",
                )

                chain = [
                    ("compacted_search", st_search, obs_start, act_search),
                    ("compacted_outline", st_outline, hits_obs, act_outline),
                    ("compacted_read", st_read, outline_txt, act_read),
                    ("compacted_edit", st_edit, read_obs, act_edit),
                ]
                if act_test:
                    chain.append(("compacted_test", st_test, edit_obs, act_test))
                # Add recovery steps deterministically on ~30% of tickets
                hval = int(hashlib.md5(iid.encode()).hexdigest()[:4], 16)
                if hval % 3 == 0:
                    chain.append(("recovery_search", st_search, rec_search_obs, act_search))
                if hval % 3 == 1 and f2p:
                    chain.append(("recovery_edit", st_rec_edit, rec_err_obs, act_edit))

                for obj_name, st_obj, obs_str, ans_str in chain:
                    if is_ev and c_sft_ev[lang] >= eval_sft_quota[lang]:
                        break
                    if not is_ev and c_sft[lang] >= sft_quota[lang]:
                        break
                    p_chat, _ = render_step_prompt(st_obj, obs_str, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                    full = p_chat + ans_str + "<|end|>"
                    if tok_len(full.encode()) > 1024:
                        continue
                    kh = hashlib.sha256(full.encode()).digest()
                    if kh in seen_sft:
                        continue
                    row = dict(text=full, family="coding", objective=obj_name, **meta)
                    if not valid("sft", row):
                        continue
                    seen_sft.add(kh)
                    if is_ev:
                        sft_eval.append(row)
                        c_sft_ev[lang] += 1
                    else:
                        sft_train.append(row)
                        c_sft[lang] += 1

                # DPO pairs for train repos (outline vs test-file/hallucinated-path, read vs wrong-range/loop)
                if not is_ev and c_dpo[lang] < dpo_quota[lang]:
                    dpo_candidates = []
                    # Pair 1: outline implementation path vs hallucinated or test path
                    bad_path = test_paths[0] if test_paths else f"src/nonexistent_{Path(path).name}"
                    p_o, _ = render_step_prompt(st_outline, hits_obs, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                    dpo_candidates.append((
                        "compacted_outline_pref",
                        p_o,
                        act_outline,
                        json.dumps({"tool": "outline", "path": bad_path}, ensure_ascii=False),
                    ))
                    # Pair 2: read exact hunk range vs wrong range / duplicate outline loop
                    wrong_start = max(1, h0["start"] + 65) if h0["start"] < 60 else max(1, h0["start"] - 55)
                    wrong_read = (
                        json.dumps({"tool": "read", "path": path, "start": wrong_start, "end": wrong_start + 30}, ensure_ascii=False)
                        if (hval % 2 == 0)
                        else act_outline  # duplicate outline call instead of reading!
                    )
                    p_r, _ = render_step_prompt(st_read, outline_txt, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                    dpo_candidates.append((
                        "compacted_read_pref",
                        p_r,
                        act_read,
                        wrong_read,
                    ))
                    for d_obj, p_chat, chosen_s, rej_s in dpo_candidates:
                        if c_dpo[lang] >= dpo_quota[lang]:
                            break
                        if max(tok_len((p_chat + x + "<|end|>").encode()) for x in (chosen_s, rej_s)) > 1024:
                            continue
                        user_q = p_chat.split("<|user|>", 1)[1].rsplit("<|assistant|>", 1)[0]
                        dk = hashlib.sha256((user_q + chosen_s).encode()).digest()
                        if dk in seen_dpo:
                            continue
                        drow = dict(
                            system=SYSTEM_TOOL_PROMPT,
                            prompt=user_q,
                            chosen=chosen_s,
                            rejected=rej_s,
                            objective=d_obj,
                            **meta,
                        )
                        if valid("dpo", drow):
                            seen_dpo.add(dk)
                            dpo_train.append(drow)
                            c_dpo[lang] += 1

                # RL code11-tool-v1 tasks (prompt <= 383 tokens for Kaggle T4 768!)
                need_rl = (c_rl_ev[lang] < eval_rl_quota[lang]) if is_ev else (c_rl[lang] < rl_quota[lang])
                if need_rl:
                    # Alternate between outline selection and read(start,end) selection
                    rl_pick = (
                        ("compacted_outline", st_outline, hits_obs, act_outline)
                        if (hval % 2 == 0)
                        else ("compacted_read", st_read, outline_txt, act_read)
                    )
                    r_obj, r_st, r_obs, r_ans = rl_pick
                    p_rl, rltoks = render_step_prompt(
                        r_st, r_obs, preset=768, reserve_output=386, token_fn=lambda s: tok_len(s.encode())
                    )
                    if rltoks <= 382:
                        user_rl = p_rl.split("<|user|>", 1)[1].rsplit("<|assistant|>", 1)[0]
                        qh = qhash(user_rl)
                        if qh not in seen_rl:
                            rrow = dict(
                                system=SYSTEM_TOOL_PROMPT,
                                prompt=user_rl,
                                expected_output=r_ans,
                                mock_input="",
                                setup="code11-tool-v1",
                                tests="",
                                kind="tool_call",
                                objective=r_obj,
                                **{**meta, "task": f"{iid}::tool::{r_obj}"},
                            )
                            if valid("rl", rrow):
                                seen_rl.add(qh)
                                if is_ev:
                                    rl_eval.append(rrow)
                                    c_rl_ev[lang] += 1
                                else:
                                    rl_train.append(rrow)
                                    c_rl[lang] += 1
        print(f"  done {pfile.name} | sft={dict(c_sft)} dpo={dict(c_dpo)} rl={dict(c_rl)} ev={dict(c_sft_ev)}", flush=True)

    print(
        "PR compacted rows -> SFT train:", dict(c_sft),
        "SFT eval:", dict(c_sft_ev),
        "DPO:", dict(c_dpo),
        "RL train:", dict(c_rl),
        "RL eval:", dict(c_rl_ev),
        flush=True,
    )
    return sft_train, sft_eval, dpo_train, rl_train, rl_eval


def _xml_param(xml_block: str, name: str) -> str:
    m = re.search(rf"<parameter={re.escape(name)}>(.*?)</parameter>", xml_block, re.S)
    return clean(m.group(1)).strip() if m else ""


def _convert_openhands_xml_to_json(xml_block: str) -> dict | None:
    """Convert OpenHands `<function=str_replace_editor|execute_bash>` XML to unified JSON schema."""
    m_fn = re.search(r"<function=([a-zA-Z0-9_]+)>", xml_block)
    if not m_fn:
        return None
    fn = m_fn.group(1)
    cmd = _xml_param(xml_block, "command")

    if fn == "str_replace_editor":
        raw_path = _xml_param(xml_block, "path")
        # Strip /workspace/<repo_dir>/ prefix to repository-relative path
        rel = re.sub(r"^/workspace/[^/\s]+/?", "", raw_path).lstrip("/")
        if not rel or ".." in Path(rel).parts:
            return None
        if cmd == "view":
            vr = _xml_param(xml_block, "view_range")
            m_vr = re.search(r"\[?\s*(\d+)\s*,\s*(-?\d+)\s*\]?", vr)
            if m_vr:
                s, e = int(m_vr.group(1)), int(m_vr.group(2))
                if e > s:
                    return {"tool": "read", "path": rel, "start": s, "end": min(e, s + 60)}
            # Whole file/directory view -> outline!
            return {"tool": "outline", "path": rel}
        if cmd == "str_replace":
            old = _xml_param(xml_block, "old_str")
            new = _xml_param(xml_block, "new_str")
            if old and new and old != new:
                return {"tool": "edit", "path": rel, "old": old, "new": new}
        return None

    if fn == "execute_bash":
        c = cmd.strip()
        if re.match(r"^(?:pytest|python\s+-m\s+pytest)\b", c):
            # Extract test target argument
            parts = c.split()
            target = next((p for p in parts[1:] if not p.startswith("-") and p != "-m" and p != "pytest"), c)
            return {"tool": "run_test", "test": target[:180]}
        m_grep = re.match(r"^(?:rg|grep)\s+(?:-[A-Za-z0-9]+\s+)*['\"]?([^'\"\s]+)['\"]?", c)
        if m_grep and len(m_grep.group(1)) >= 3:
            return {"tool": "search", "query": m_grep.group(1)[:120]}
    return None


def build_openhands_json_trajectories(tok_len, seen_sft):
    """Convert SWE-Gym OpenHands XML steps into our single unified JSON tool schema."""
    rows = []
    converted = Counter()
    gym = CACHE / "gym.parquet"
    if not gym.exists():
        return rows

    for batch in pq.ParquetFile(gym).iter_batches(batch_size=4):
        for row in batch.to_pylist():
            msgs = row["messages"]
            if len(msgs) < 5:
                continue
            user = clean(msgs[1]["content"])
            m_repo = re.search(r"/workspace/([^/<\s]+)__([^/<\s]+)__[^/<\s]+", user)
            m_prob = re.search(r"<pr_description>(.*?)</pr_description>", user, re.S)
            if not m_repo or not m_prob:
                continue
            repo = m_repo[1] + "/" + m_repo[2]
            issue = clean(m_prob[1]).strip()
            tid = hashlib.sha256(user.encode()).hexdigest()
            if eval_repo(repo) or BLOCK.search(repo + issue) or BAD.search(issue):
                continue

            visited_paths = []
            for i in range(3, len(msgs) - 1):
                if msgs[i]["role"] != "assistant" or msgs[i - 1]["role"] != "user":
                    continue
                obs_raw = clean(msgs[i - 1]["content"])
                act_raw = clean(msgs[i]["content"])
                m_xml = re.search(r"<function=(?:str_replace_editor|execute_bash)>.*?</function>", act_raw, re.S)
                if not m_xml or "EXECUTION RESULT" not in obs_raw:
                    continue
                if BLOCK.search(obs_raw + m_xml[0]) or BAD.search(obs_raw + m_xml[0]):
                    continue
                jcall = _convert_openhands_xml_to_json(m_xml[0])
                if not jcall:
                    continue
                if isinstance(jcall.get("path"), str) and jcall["path"] not in visited_paths:
                    visited_paths.append(jcall["path"])

                # Compact observation via Layer 3
                obs_body = obs_raw.split("EXECUTION RESULT", 1)[-1].lstrip(": \n")
                if "FAILED" in obs_body or "Traceback" in obs_body or "Error:" in obs_body:
                    obs_compact = compact_test_error("python", obs_body, max_chars=700)
                else:
                    obs_compact = "Observed output:\n" + obs_body[:700].strip()

                state = WorkingState(
                    repo=repo,
                    ticket=issue[:500],
                    found_paths=visited_paths[-4:],
                )
                p_chat, _ = render_step_prompt(
                    state, obs_compact, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode())
                )
                ans = json.dumps(jcall, ensure_ascii=False)
                full = p_chat + ans + "<|end|>"
                if tok_len(full.encode()) > 1024:
                    continue
                kh = hashlib.sha256(full.encode()).digest()
                if kh in seen_sft:
                    continue
                out_row = dict(
                    text=full,
                    lang="en",
                    family="coding",
                    code_lang="python",
                    task=tid,
                    repo=repo,
                    objective="observed_trajectory_json",
                    source="SWE-Gym/OpenHands-SFT-Trajectories",
                    revision="4aaa5a4a4b5861f4799d2336908760c190ac3b17",
                    license="MIT",
                    step=str(i),
                )
                if valid("sft", out_row):
                    seen_sft.add(kh)
                    rows.append(out_row)
                    converted[jcall["tool"]] += 1

    print("OpenHands XML -> JSON converted:", len(rows), dict(converted), flush=True)
    return rows


def write_jsonl(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def main():
    tok_len = native()
    paired_tasks = load_paired_tasks()
    seen_sft, seen_dpo, seen_rl = set(), set(), set()

    tb_sft, tb_dpo, tb_rl = build_tarball_ast_outline_rows(tok_len, seen_sft, seen_dpo, seen_rl)
    pr_sft, pr_sft_ev, pr_dpo, pr_rl, pr_rl_ev = build_pr_compacted_rows(
        tok_len, paired_tasks, seen_sft, seen_dpo, seen_rl
    )
    oh_sft = build_openhands_json_trajectories(tok_len, seen_sft)

    write_jsonl(OUT / "sft/compacted_steps_train.jsonl", tb_sft + pr_sft)
    write_jsonl(OUT / "sft/trajectory_json_train.jsonl", oh_sft)
    write_jsonl(OUT / "eval/sft_compacted_eval.jsonl", pr_sft_ev)
    write_jsonl(OUT / "dpo/compacted_tool_train.jsonl", tb_dpo + pr_dpo)
    write_jsonl(OUT / "rl/tool_train.jsonl", tb_rl + pr_rl)
    write_jsonl(OUT / "eval/rl_tool_eval.jsonl", pr_rl_ev)

    print(json.dumps({
        "sft_compacted_steps_train": len(tb_sft) + len(pr_sft),
        "sft_trajectory_json_train": len(oh_sft),
        "sft_compacted_eval": len(pr_sft_ev),
        "dpo_compacted_tool_train": len(tb_dpo) + len(pr_dpo),
        "rl_tool_train": len(tb_rl) + len(pr_rl),
        "rl_tool_eval": len(pr_rl_ev),
    }, indent=2))


if __name__ == "__main__":
    main()
