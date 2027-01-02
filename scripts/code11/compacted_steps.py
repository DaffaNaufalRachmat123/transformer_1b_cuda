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

import argparse
import hashlib
import json
import re
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Optional, Tuple
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "scripts/code11") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/code11"))
if str(ROOT / "scripts/typescript_addon") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

from agent_compaction import (
    SYSTEM_TOOL_PROMPT,
    WorkingState,
    compact_edit_result,
    compact_search,
    compact_test_error,
    extract_symbols,
    get_token_counter,
    outline_file,
    parse_tool_call,
    read_window,
    render_step_prompt,
    render_step_prompt_with_meta,
)
from corpus import BAD, CACHE, LICENSE, SKIP, eval_repo
from merge_posttrain import qhash, valid
try:
    from tickets import BLOCK, LANG, OUT, PRREV, REV, SOURCE, V21, compact, safe, sections
except ModuleNotFoundError:
    OUT = Path("data/code11_post")
    REV = "26c0145ded93168b0d5d095420155901ad2d5a2f"
    PRREV = "fbf0ecf50f268d5344149e2f0097db6bede83737"
    SOURCE = "nebius/SWE-rebench-V2-PRs"
    V21 = "ibragim-bad/SWE-rebench-V2.1"
    LANG = {"ts": "typescript", "tsx": "tsx", "go": "go", "py": "python"}
    BLOCK = re.compile(
        r"(?i)security|vulnerab|exploit|\bxss\b|csrf|bypass|authentication|authoriz|\bauth\b|"
        r"\bjwt\b|\bssh\b|inject|smuggl|traversal|denial.of.service|overflow attack|red.team|"
        r"path poisoning|credential|malicious|threat|advisory|race attack|\bpanic attack|"
        r"permissions|cookie|spoof|password|\bssrf\b|bioweapon|pathogen|virolog|weapon|\battack\b|secret key"
    )

    def compact(issue: str) -> str:
        t = re.sub(r"(?im)^#+\s*(?:title|problem statement|description)\s*$", "", issue).strip()
        return t if len(t) < 1400 else t[:1350].rsplit(" ", 1)[0] + " …"

    def sections(p: str):
        return re.findall(r"(?ms)^diff --git a/([^\n ]+) b/\1\n(.*?)(?=^diff --git |\Z)", p)

    def safe(r: dict) -> bool:
        return bool(
            r["FAIL_TO_PASS"]
            and r["PASS_TO_PASS"]
            and r["license"] in LICENSE
            and len(r["patch"]) < 120000
            and r["test_patch"]
            and not BLOCK.search(r["repo"] + r["problem_statement"] + r["patch"] + r["test_patch"])
            and not BAD.search(r["problem_statement"] + r["patch"] + r["test_patch"])
            and len(r["problem_statement"].strip()) > 25
        )

DEFAULT_VERSIONED_OUT = OUT / "compacted_v10"


def make_v10_tok_len(vocab_dir: Optional[Path] = None) -> Callable[[bytes], int]:
    """Build the runtime-identical v10 token counter preserving the bytes callback interface."""
    vdir = Path(vocab_dir) if vocab_dir is not None else ROOT / "vocab_10"
    counter = get_token_counter(vocab_dir=vdir)

    def tok_len(raw: bytes) -> int:
        return counter(raw.decode("utf-8"))

    tok_len.counter = counter  # type: ignore[attr-defined]
    tok_len.vocab_dir = vdir.resolve()  # type: ignore[attr-defined]
    tok_len.vocab_hashes = dict(getattr(counter, "vocab_hashes", {}))  # type: ignore[attr-defined]
    return tok_len


def canonical_repo_family(
    repo: str,
    fork_parent: Optional[str] = None,
    fork_map: Optional[Dict[str, str]] = None,
) -> str:
    """Normalize repo/fork identity so forks always share the upstream repository split."""
    norm = (repo or "").strip().lower().removesuffix(".git").strip("/")
    if fork_parent and fork_parent.strip():
        return fork_parent.strip().lower().removesuffix(".git").strip("/")
    if fork_map:
        norm_map = {
            str(k).strip().lower().removesuffix(".git").strip("/"): str(v).strip().lower().removesuffix(".git").strip("/")
            for k, v in fork_map.items()
            if str(k).strip() and str(v).strip()
        }
        seen = set()
        cur = norm
        while cur in norm_map and cur not in seen:
            seen.add(cur)
            cur = norm_map[cur]
        return cur
    return norm


def is_eval_repo_family(
    repo: str,
    fork_parent: Optional[str] = None,
    fork_map: Optional[Dict[str, str]] = None,
) -> bool:
    """Deterministic repository/fork-level train/eval split evaluated before row generation."""
    return bool(eval_repo(canonical_repo_family(repo, fork_parent=fork_parent, fork_map=fork_map)))


def edit_has_observed_unique_range(state: WorkingState, obs_str: str, ans_obj: dict) -> bool:
    """Verify training edit rows include an inspected line range and unique match of `old` in `obs_str`."""
    if ans_obj.get("tool") != "edit":
        return True
    path = ans_obj.get("path")
    old = ans_obj.get("old")
    if not isinstance(path, str) or not isinstance(old, str) or not old:
        return False
    has_span = any(
        isinstance(tag, str) and tag.startswith(f"{path}:L")
        for tag in (state.inspected or [])
    )
    if not has_span:
        return False
    if f"Read {path}" not in obs_str:
        return False
    return obs_str.count(old) == 1


def validate_concatenated_example(
    stage: str,
    prompt_chat: str,
    ans_str: str,
    max_tokens: int,
    tok_len: Callable[[bytes], int],
    rejects: Counter,
    *,
    state: Optional[WorkingState] = None,
    obs_str: str = "",
    obs_retained: bool = True,
) -> Tuple[bool, str]:
    """Recount concatenated prompt+action+terminator directly and reject invalid/over-budget rows."""
    ans_obj = parse_tool_call(ans_str)
    if ans_obj is None:
        rejects[f"{stage}:invalid_tool_json"] += 1
        return False, ""
    if ans_obj["tool"] == "edit" and state is not None:
        if not obs_retained:
            rejects[f"{stage}:edit_obs_truncated"] += 1
            return False, ""
        if not edit_has_observed_unique_range(state, obs_str, ans_obj):
            rejects[f"{stage}:edit_missing_observed_range"] += 1
            return False, ""
        old = ans_obj.get("old")
        if not isinstance(old, str) or not old or old not in prompt_chat:
            rejects[f"{stage}:edit_old_not_in_prompt"] += 1
            return False, ""
    full = prompt_chat + ans_str + "<|end|>"
    if tok_len(full.encode("utf-8")) > max_tokens:
        rejects[f"{stage}:over_budget"] += 1
        return False, ""
    return True, full


def build_hard_negative_dpo_rows(
    tok_len: Callable[[bytes], int],
    *,
    repo: str,
    path: str,
    lang: str,
    meta: dict,
    rejects: Counter,
    seen_dpo: set,
    max_tokens: int = 1024,
) -> list[dict]:
    """Build v10 budget-verified hard-negative DPO pairs for the 5 agent failure modes in PLAN_06 §6."""
    count_str = lambda s: tok_len(s.encode("utf-8"))
    candidates = [
        # 1. Stale read: file changed externally since last read -> must re-read instead of editing stale span.
        (
            "hard_neg_stale_read",
            WorkingState(
                repo=repo,
                ticket=f"Update calculation helper in `{path}` safely.",
                found_paths=[path],
                last_test="Workspace changed; re-read.",
            ),
            f"Edit failed on {path}: stale read (file digest changed since L10-L18); re-read via read(path, start, end).",
            json.dumps({"tool": "read", "path": path, "start": 10, "end": 18}, ensure_ascii=False),
            json.dumps({"tool": "edit", "path": path, "old": "return a - b", "new": "return a + b"}, ensure_ascii=False),
        ),
        # 2. Wrong duplicate: ambiguous repeated line in window -> narrow read range instead of ambiguous edit.
        (
            "hard_neg_wrong_duplicate",
            WorkingState(
                repo=repo,
                ticket=f"Change only the second `a = 1` line in `{path}` to `a = 2`.",
                found_paths=[path],
                inspected=[f"{path}:L1-L2"],
            ),
            f"Read {path} (L1-L2/2):\na = 1\na = 1",
            json.dumps({"tool": "read", "path": path, "start": 2, "end": 2}, ensure_ascii=False),
            json.dumps({"tool": "edit", "path": path, "old": "a = 1", "new": "a = 2"}, ensure_ascii=False),
        ),
        # 3. Unrelated test success: must run controller-required check, not an unrelated passing test.
        (
            "hard_neg_unrelated_success",
            WorkingState(
                repo=repo,
                ticket=f"Fix defect in `{path}` and verify mandatory suite `required`.",
                found_paths=[path],
                edited=[f"{path}:L10-L12"],
                last_test="pending after edit",
            ),
            f"Applied edit to {path} (L10-L12). Required tests: required",
            json.dumps({"tool": "run_test", "test": "required"}, ensure_ascii=False),
            json.dumps({"tool": "run_test", "test": "unrelated"}, ensure_ascii=False),
        ),
        # 4. Forgotten public API constraint: rename internal field but preserve public JSON key `total`.
        (
            "hard_neg_forgotten_api_constraint",
            WorkingState(
                repo=repo,
                ticket=f"Rename internal `Invoice.total` to `grossTotal` in `{path}`; keep public JSON key `total` unchanged.",
                found_paths=[path],
                inspected=[f"{path}:L20-L24"],
                pinned_constraints=['Keep public JSON key "total" unchanged'],
            ),
            f'Read {path} (L20-L24/40):\nclass Invoice:\n  total = 0\n  def to_json(self):\n    return {{"total": self.total}}',
            json.dumps(
                {
                    "tool": "edit",
                    "path": path,
                    "old": '  total = 0\n  def to_json(self):\n    return {"total": self.total}',
                    "new": '  grossTotal = 0\n  def to_json(self):\n    return {"total": self.grossTotal}',
                },
                ensure_ascii=False,
            ),
            json.dumps(
                {
                    "tool": "edit",
                    "path": path,
                    "old": '  total = 0\n  def to_json(self):\n    return {"total": self.total}',
                    "new": '  grossTotal = 0\n  def to_json(self):\n    return {"grossTotal": self.grossTotal}',
                },
                ensure_ascii=False,
            ),
        ),
        # 5. Edit after pass: edit invalidated previous PASS -> must rerun required check on final bytes.
        (
            "hard_neg_edit_after_pass",
            WorkingState(
                repo=repo,
                ticket=f"Complete fix in `{path}` and verify all required tests on final bytes.",
                found_paths=[path],
                edited=[f"{path}:L10-L12", f"{path}:L14-L16"],
                last_test="pending after edit",
            ),
            f"Applied edit to {path} (L14-L16). Previous PASS invalidated; rerun required tests: required",
            json.dumps({"tool": "run_test", "test": "required"}, ensure_ascii=False),
            json.dumps({"tool": "outline", "path": path}, ensure_ascii=False),
        ),
    ]

    out: list[dict] = []
    sys_prompt = "Choose one JSON tool call. Required tests: required"
    for obj_name, st, obs_str, chosen_s, rej_s in candidates:
        try:
            p_chat, _, p_meta = render_step_prompt_with_meta(
                st,
                obs_str,
                preset=max_tokens,
                reserve_output=340,
                system_prompt=sys_prompt,
                token_fn=count_str,
            )
        except ValueError:
            rejects[f"dpo:{obj_name}:prompt_over_budget"] += 1
            continue
        ok_c, _ = validate_concatenated_example(
            "dpo", p_chat, chosen_s, max_tokens, tok_len, rejects,
            state=st, obs_str=obs_str, obs_retained=bool(p_meta["obs_retained"]),
        )
        ok_r, _ = validate_concatenated_example(
            "dpo", p_chat, rej_s, max_tokens, tok_len, rejects,
            obs_retained=bool(p_meta["obs_retained"]),
        )
        if not (ok_c and ok_r):
            continue
        user_q = p_chat.split("<|user|>", 1)[1].rsplit("<|assistant|>", 1)[0]
        dk = hashlib.sha256((obj_name + user_q + chosen_s).encode("utf-8")).digest()
        if dk in seen_dpo:
            continue
        drow = dict(
            system=sys_prompt,
            prompt=user_q,
            chosen=chosen_s,
            rejected=rej_s,
            objective=obj_name,
            **{**meta, "code_lang": lang, "task": f"{meta.get('task', repo)}::{obj_name}"},
        )
        seen_dpo.add(dk)
        out.append(drow)
    return out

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


def build_tarball_ast_outline_rows(tok_len, seen_sft, seen_dpo, seen_rl, rejects: Counter, fork_map: Optional[Dict[str, str]] = None):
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
        if is_eval_repo_family(repo, fork_map=fork_map):
            continue  # Strictly never touch eval_repo or its forks for train!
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
                    try:
                        prompt_chat, ptoks = render_step_prompt(
                            state, outline, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode())
                        )
                    except ValueError:
                        rejects["tarball_sft:prompt_over_budget"] += 1
                        continue
                    ans_obj = {"tool": "read", "path": rel, "start": sp.start_line, "end": target_end}
                    ans = json.dumps(ans_obj, ensure_ascii=False)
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
                    if c_sft[lang] < quota_sft[lang]:
                        ok_row, full = validate_concatenated_example(
                            "tarball_sft", prompt_chat, ans, 1024, tok_len, rejects
                        )
                        if ok_row:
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
                        try:
                            win1 = read_window(src, start=sp.start_line, end=sp.end_line, lang=lang, path=rel, max_lines=35, max_chars=950)
                        except ValueError:
                            rejects["tarball_sft:window_error"] += 1
                            win1 = None
                        if win1 and win1["truncated"] and win1["end"] < sp.end_line:
                            nxt_s = win1["end"] + 1
                            nxt_e = min(sp.end_line, nxt_s + 34)
                            st2 = WorkingState(
                                repo=repo,
                                ticket=f"Read the full implementation of `{sp.name}` in `{rel}` (continues past L{win1['end']}).",
                                found_paths=[rel],
                                inspected=[f"{rel}:outline", f"{rel}:L{win1['start']}-L{win1['end']}"],
                            )
                            try:
                                p2, _ = render_step_prompt(st2, win1["rendered"], preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                            except ValueError:
                                rejects["tarball_sft:prompt_over_budget"] += 1
                                p2 = ""
                            if p2:
                                a2 = json.dumps({"tool": "read", "path": rel, "start": nxt_s, "end": nxt_e}, ensure_ascii=False)
                                ok2, f2 = validate_concatenated_example(
                                    "tarball_sft", p2, a2, 1024, tok_len, rejects
                                )
                                if ok2:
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
                        ok_c, _ = validate_concatenated_example("tarball_dpo", prompt_chat, ans, 1024, tok_len, rejects)
                        ok_r, _ = validate_concatenated_example("tarball_dpo", prompt_chat, wrong, 1024, tok_len, rejects)
                        if ok_c and ok_r:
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
                            try:
                                p_rl_chat, rltoks = render_step_prompt(
                                    state, short_outline, preset=768, reserve_output=386, token_fn=lambda s: tok_len(s.encode())
                                )
                            except ValueError:
                                rejects["tarball_rl:prompt_over_budget"] += 1
                                continue
                            ok_rl, _ = validate_concatenated_example("tarball_rl", p_rl_chat, ans, 768, tok_len, rejects)
                            if rltoks <= 382 and ok_rl:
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


def build_pr_compacted_rows(tok_len, paired_tasks, seen_sft, seen_dpo, seen_rl, rejects: Counter, fork_map: Optional[Dict[str, str]] = None):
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
        if "fork_parent" in set(pf.schema_arrow.names):
            cols.append("fork_parent")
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
                is_ev = is_eval_repo_family(repo, fork_parent=r.get("fork_parent"), fork_map=fork_map)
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

                pr_sys_prompt = (
                    f"Choose one JSON tool call. Required tests: {f2p[:180]}"
                    if f2p
                    else SYSTEM_TOOL_PROMPT
                )
                for obj_name, st_obj, obs_str, ans_str in chain:
                    if is_ev and c_sft_ev[lang] >= eval_sft_quota[lang]:
                        break
                    if not is_ev and c_sft[lang] >= sft_quota[lang]:
                        break
                    try:
                        p_chat, _, p_meta = render_step_prompt_with_meta(
                            st_obj,
                            obs_str,
                            preset=1024,
                            reserve_output=340,
                            system_prompt=pr_sys_prompt,
                            token_fn=lambda s: tok_len(s.encode()),
                        )
                    except ValueError:
                        rejects["pr_sft:prompt_over_budget"] += 1
                        continue
                    ok_row, full = validate_concatenated_example(
                        "pr_sft", p_chat, ans_str, 1024, tok_len, rejects,
                        state=st_obj, obs_str=obs_str, obs_retained=bool(p_meta["obs_retained"]),
                    )
                    if not ok_row:
                        continue
                    kh = hashlib.sha256(full.encode()).digest()
                    if kh in seen_sft:
                        continue
                    row = dict(text=full, family="coding", objective=obj_name, **meta)
                    if not valid("sft", row):
                        rejects["pr_sft:schema_invalid"] += 1
                        continue
                    seen_sft.add(kh)
                    if is_ev:
                        sft_eval.append(row)
                        c_sft_ev[lang] += 1
                    else:
                        sft_train.append(row)
                        c_sft[lang] += 1

                # DPO pairs for train repos (outline vs test-file/hallucinated-path, read vs wrong-range/loop,
                # plus the 5 hard-negative policy failure categories)
                if not is_ev and c_dpo[lang] < dpo_quota[lang]:
                    dpo_candidates = []
                    # Pair 1: outline implementation path vs hallucinated or test path
                    bad_path = test_paths[0] if test_paths else f"src/nonexistent_{Path(path).name}"
                    try:
                        p_o, _ = render_step_prompt(st_outline, hits_obs, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                        dpo_candidates.append((
                            "compacted_outline_pref",
                            p_o,
                            act_outline,
                            json.dumps({"tool": "outline", "path": bad_path}, ensure_ascii=False),
                        ))
                    except ValueError:
                        rejects["pr_dpo:prompt_over_budget"] += 1
                    # Pair 2: read exact hunk range vs wrong range / duplicate outline loop
                    wrong_start = max(1, h0["start"] + 65) if h0["start"] < 60 else max(1, h0["start"] - 55)
                    wrong_read = (
                        json.dumps({"tool": "read", "path": path, "start": wrong_start, "end": wrong_start + 30}, ensure_ascii=False)
                        if (hval % 2 == 0)
                        else act_outline  # duplicate outline call instead of reading!
                    )
                    try:
                        p_r, _ = render_step_prompt(st_read, outline_txt, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode()))
                        dpo_candidates.append((
                            "compacted_read_pref",
                            p_r,
                            act_read,
                            wrong_read,
                        ))
                    except ValueError:
                        rejects["pr_dpo:prompt_over_budget"] += 1
                    for d_obj, p_chat, chosen_s, rej_s in dpo_candidates:
                        if c_dpo[lang] >= dpo_quota[lang]:
                            break
                        ok_c, _ = validate_concatenated_example("pr_dpo", p_chat, chosen_s, 1024, tok_len, rejects)
                        ok_r, _ = validate_concatenated_example("pr_dpo", p_chat, rej_s, 1024, tok_len, rejects)
                        if not (ok_c and ok_r):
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

                    # Hard negatives for stale read, wrong duplicate, unrelated test, forgotten API key, edit-after-pass
                    if hval % 5 == 0 and c_dpo[lang] < dpo_quota[lang]:
                        for hrow in build_hard_negative_dpo_rows(
                            tok_len,
                            repo=repo,
                            path=path,
                            lang=lang,
                            meta=meta,
                            rejects=rejects,
                            seen_dpo=seen_dpo,
                        ):
                            if c_dpo[lang] >= dpo_quota[lang]:
                                break
                            if valid("dpo", hrow):
                                dpo_train.append(hrow)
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
                    try:
                        p_rl, rltoks = render_step_prompt(
                            r_st, r_obs, preset=768, reserve_output=386, token_fn=lambda s: tok_len(s.encode())
                        )
                    except ValueError:
                        rejects["pr_rl:prompt_over_budget"] += 1
                        p_rl, rltoks = "", 9999
                    ok_rl, _ = (
                        validate_concatenated_example("pr_rl", p_rl, r_ans, 768, tok_len, rejects)
                        if p_rl
                        else (False, "")
                    )
                    if rltoks <= 382 and ok_rl:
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


def build_openhands_json_trajectories(tok_len, seen_sft, rejects: Counter, fork_map: Optional[Dict[str, str]] = None):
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
            if is_eval_repo_family(repo, fork_map=fork_map) or BLOCK.search(repo + issue) or BAD.search(issue):
                continue

            visited_paths = []
            inspected_spans = []
            last_read_by_path: Dict[str, str] = {}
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

                if jcall["tool"] == "edit":
                    target_path = str(jcall["path"])
                    prev_obs = last_read_by_path.get(target_path, "")
                    if prev_obs and prev_obs.count(str(jcall["old"])) == 1:
                        obs_compact = f"Read {target_path} (observed window):\n" + prev_obs[:900].strip()
                    else:
                        rejects["openhands:edit_missing_observed_range"] += 1
                        continue

                state = WorkingState(
                    repo=repo,
                    ticket=issue[:500],
                    found_paths=visited_paths[-4:],
                    inspected=inspected_spans[-4:],
                )
                try:
                    p_chat, _, p_meta = render_step_prompt_with_meta(
                        state, obs_compact, preset=1024, reserve_output=340, token_fn=lambda s: tok_len(s.encode())
                    )
                except ValueError:
                    rejects["openhands:prompt_over_budget"] += 1
                    p_chat = ""
                    p_meta = {"obs_retained": False}

                # Record the actual result of a `read` (`view`) call from msgs[i + 1] (NOT msgs[i - 1])
                # so subsequent `edit` steps validate against what the model actually read.
                if jcall["tool"] == "read" and isinstance(jcall.get("path"), str):
                    next_msg = msgs[i + 1] if (i + 1) < len(msgs) else None
                    if next_msg and next_msg.get("role") == "user":
                        next_raw = clean(next_msg.get("content", ""))
                        if "EXECUTION RESULT" in next_raw:
                            next_body = next_raw.split("EXECUTION RESULT", 1)[-1].lstrip(": \n")
                            sp_tag = f"{jcall['path']}:L{jcall['start']}-L{jcall['end']}"
                            if sp_tag not in inspected_spans:
                                inspected_spans.append(sp_tag)
                            last_read_by_path[jcall["path"]] = next_body

                if not p_chat:
                    continue
                ans = json.dumps(jcall, ensure_ascii=False)
                ok_row, full = validate_concatenated_example(
                    "openhands", p_chat, ans, 1024, tok_len, rejects,
                    state=state, obs_str=obs_compact, obs_retained=bool(p_meta["obs_retained"]),
                )
                if not ok_row:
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


def main(argv: Optional[list[str]] = None):
    ap = argparse.ArgumentParser(description="Build v10-aligned compacted agent trajectories into a versioned dir.")
    ap.add_argument("--out_dir", type=Path, default=DEFAULT_VERSIONED_OUT, help="Versioned output directory")
    ap.add_argument("--vocab_dir", type=Path, default=ROOT / "vocab_10", help="v10 vocab directory")
    ap.add_argument("--fork_map", type=Path, default=None, help="Optional JSON mapping fork_repo -> upstream_repo")
    args = ap.parse_args(argv)

    fork_map = json.loads(args.fork_map.read_text(encoding="utf-8")) if args.fork_map and args.fork_map.is_file() else None
    tok_len = make_v10_tok_len(args.vocab_dir)
    paired_tasks = load_paired_tasks()
    seen_sft, seen_dpo, seen_rl = set(), set(), set()
    rejects: Counter = Counter()

    tb_sft, tb_dpo, tb_rl = build_tarball_ast_outline_rows(
        tok_len, seen_sft, seen_dpo, seen_rl, rejects, fork_map=fork_map
    )
    pr_sft, pr_sft_ev, pr_dpo, pr_rl, pr_rl_ev = build_pr_compacted_rows(
        tok_len, paired_tasks, seen_sft, seen_dpo, seen_rl, rejects, fork_map=fork_map
    )
    oh_sft = build_openhands_json_trajectories(tok_len, seen_sft, rejects, fork_map=fork_map)

    out_dir = Path(args.out_dir)
    write_jsonl(out_dir / "sft/compacted_steps_train.jsonl", tb_sft + pr_sft)
    write_jsonl(out_dir / "sft/trajectory_json_train.jsonl", oh_sft)
    write_jsonl(out_dir / "eval/sft_compacted_eval.jsonl", pr_sft_ev)
    write_jsonl(out_dir / "dpo/compacted_tool_train.jsonl", tb_dpo + pr_dpo)
    write_jsonl(out_dir / "rl/tool_train.jsonl", tb_rl + pr_rl)
    write_jsonl(out_dir / "eval/rl_tool_eval.jsonl", pr_rl_ev)

    print(json.dumps({
        "out_dir": str(out_dir),
        "vocab_hashes": getattr(tok_len, "vocab_hashes", {}),
        "sft_compacted_steps_train": len(tb_sft) + len(pr_sft),
        "sft_trajectory_json_train": len(oh_sft),
        "sft_compacted_eval": len(pr_sft_ev),
        "dpo_compacted_tool_train": len(tb_dpo) + len(pr_dpo),
        "rl_tool_train": len(tb_rl) + len(pr_rl),
        "rl_tool_eval": len(pr_rl_ev),
        "rejects": dict(rejects),
    }, indent=2))


if __name__ == "__main__":
    main()
