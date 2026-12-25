"""Lightweight Runtime Agent Harness using the 3-Layer Compaction Engine.

Executes single-step JSON tool calls (`search`, `outline`, `read`, `edit`, `run_test`)
against a local repository checkout with deterministic guardrails tailored for a
500M SLM at max_seq=1024 (or 2048):
  - Path traversal guard (must stay inside repo root)
  - Auto-compaction to `outline` when `read` targets a >80-line file without range/symbol
  - Duplicate tool-call loop detection with explicit recovery feedback
  - Layer 3 error compaction for `tsc`/`vitest`/`jest`/`go test`/`pytest`
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from .ast_outline import outline_file, read_window
from .obs_compactor import compact_edit_result, compact_search, compact_test_error
from .state_renderer import (
    BUDGET_1024,
    BUDGET_2048,
    WorkingState,
    extract_requirements,
    parse_tool_call,
    render_step_prompt,
)

EXT_LANG = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "typescript",
    ".jsx": "tsx",
    ".go": "go",
    ".py": "python",
}


@dataclass
class StepTrace:
    step: int
    prompt_tokens: int
    raw_output: str
    tool_call: Optional[Dict[str, object]]
    observation: str


@dataclass
class RunResult:
    success: bool
    steps: List[StepTrace] = field(default_factory=list)
    edited_files: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)
    final_observation: str = ""
    final_report: str = ""


def collect_changed_files(repo_root: Path, edited_tags: List[str]) -> List[str]:
    """Return authoritative changed file paths via git diff, falling back to recorded edit tags."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--is-inside-work-tree"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if proc.returncode == 0 and proc.stdout.strip() == "true":
            diff_p = subprocess.run(
                ["git", "diff", "--name-only"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=5,
            )
            untracked_p = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard"],
                cwd=repo_root,
                capture_output=True,
                text=True,
                timeout=5,
            )
            files: List[str] = []
            for block in (diff_p.stdout, untracked_p.stdout):
                for ln in block.splitlines():
                    fp = ln.strip()
                    if fp and fp not in files:
                        files.append(fp)
            if files:
                return files
    except (FileNotFoundError, subprocess.SubprocessError):
        pass

    fallback: List[str] = []
    for tag in edited_tags:
        fp = tag.split(":L", 1)[0].strip()
        if fp and fp not in fallback:
            fallback.append(fp)
    return fallback


def format_final_report(
    success: bool,
    changed_files: List[str],
    edited_tags: List[str],
    last_test: str,
    lang: str = "en",
) -> str:
    """Deterministic EN/JA summary of test outcome and exact changed files (zero hallucination)."""
    is_ja = str(lang or "en").lower().startswith("ja")
    if is_ja:
        status = "テストに合格しました。" if success else "すべてのテストには合格していません。"
        test_line = f"最終テスト結果: {last_test or '未実行'}"
        if changed_files:
            files_block = "\n".join(f"- {fp}" for fp in changed_files)
            body = f"{status}\n{test_line}\n変更されたファイル:\n{files_block}"
        else:
            body = f"{status}\n{test_line}\n変更されたファイル: なし"
        if edited_tags:
            body += "\n編集箇所: " + ", ".join(edited_tags)
        return body

    status = "All verification tests passed." if success else "Verification tests did not pass within the step budget."
    test_line = f"Last test: {last_test or 'not run'}"
    if changed_files:
        files_block = "\n".join(f"- {fp}" for fp in changed_files)
        body = f"{status}\n{test_line}\nChanged files:\n{files_block}"
    else:
        body = f"{status}\n{test_line}\nChanged files: none"
    if edited_tags:
        body += "\nEdited spans: " + ", ".join(edited_tags)
    return body


class CompactedRepoHarness:
    def __init__(
        self,
        repo_root: Path,
        repo_name: str,
        lang: str = "typescript",
        preset: int = 1024,
        test_runner: Optional[Callable[[str], Tuple[bool, str]]] = None,
        auto_outline_threshold: int = 80,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.repo_name = repo_name
        self.lang = lang
        self.preset = preset
        self.cfg = BUDGET_2048 if preset >= 2048 else BUDGET_1024
        self.test_runner = test_runner
        self.auto_outline_threshold = auto_outline_threshold

    def _safe_path(self, rel_path: str) -> Optional[Path]:
        if not rel_path or rel_path.startswith("/") or ".." in Path(rel_path).parts:
            return None
        full = (self.repo_root / rel_path).resolve()
        try:
            full.relative_to(self.repo_root)
        except ValueError:
            return None
        return full

    def _lang_for(self, path: Path) -> str:
        return EXT_LANG.get(path.suffix.lower(), self.lang)

    @staticmethod
    def _focus_symbols(ticket: str) -> List[str]:
        syms = re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,})`", ticket)
        syms += [w for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", ticket) if any(c.isupper() or c == "_" for c in w[1:])]
        return list(dict.fromkeys(syms))[:10]

    def execute_tool(self, call: Dict[str, object], state: WorkingState) -> Tuple[str, bool]:
        """Execute a validated JSON tool call. Returns (compacted_observation, tests_passed)."""
        tool = call.get("tool")

        if tool == "search":
            query = str(call.get("query", "")).strip()
            if not query:
                return "Search failed: empty query.", False
            cmd = ["rg", "-n", "--fixed-strings", "--max-count", "3", "--", query, "."]
            try:
                proc = subprocess.run(cmd, cwd=self.repo_root, capture_output=True, text=True, timeout=10)
                raw = proc.stdout
            except FileNotFoundError:
                proc = subprocess.run(
                    ["grep", "-rnF", "--", query, "."],
                    cwd=self.repo_root,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                raw = proc.stdout
            obs = compact_search(raw, query=query, max_hits=8)
            for line in obs.splitlines()[1:]:
                m = re.match(r"^([^:\s][^:]*):", line)
                if m and m.group(1) not in state.found_paths:
                    state.found_paths.append(m.group(1))
            return obs, False

        if tool == "outline":
            rel = str(call.get("path", "")).strip()
            p = self._safe_path(rel)
            if not p or not p.is_file():
                return f"Outline failed: `{rel}` not found. Use search to verify the path.", False
            src = p.read_text(encoding="utf-8", errors="replace")
            if rel not in state.found_paths:
                state.found_paths.append(rel)
            state.inspected.append(f"{rel}:outline")
            return outline_file(
                src,
                self._lang_for(p),
                path=rel,
                max_chars=min(1200, self.cfg["max_obs_chars"]),
                focus_symbols=self._focus_symbols(state.ticket),
            ), False

        if tool == "read":
            rel = str(call.get("path", "")).strip()
            p = self._safe_path(rel)
            if not p or not p.is_file():
                return f"Read failed: `{rel}` not found. Use search to verify the path.", False
            src = p.read_text(encoding="utf-8", errors="replace")
            total = len(src.splitlines())
            start = call.get("start")
            end = call.get("end")
            symbol = call.get("symbol")
            # Guardrail: auto-compact to outline if model requests whole long file
            if start is None and end is None and not symbol and total > self.auto_outline_threshold:
                state.inspected.append(f"{rel}:outline")
                return (
                    outline_file(
                        src,
                        self._lang_for(p),
                        path=rel,
                        max_chars=min(1200, self.cfg["max_obs_chars"]),
                        focus_symbols=self._focus_symbols(state.ticket),
                    )
                    + "\nNote: file exceeds 80 lines; call read(path, start, end) or read(path, symbol) for target lines."
                ), False
            win = read_window(
                src,
                start=int(start) if start is not None else 1,
                end=int(end) if end is not None else None,
                symbol=str(symbol) if symbol else None,
                lang=self._lang_for(p),
                path=rel,
                max_lines=self.cfg["max_read_lines"],
                max_chars=self.cfg["max_obs_chars"],
            )
            state.inspected.append(f"{rel}:L{win['start']}-L{win['end']}")
            return win["rendered"], False

        if tool == "edit":
            rel = str(call.get("path", "")).strip()
            old = str(call.get("old", ""))
            new = str(call.get("new", ""))
            p = self._safe_path(rel)
            if not p or not p.is_file():
                return compact_edit_result(rel, 0, 0, False, "file does not exist"), False
            if not old or old == new:
                return compact_edit_result(rel, 0, 0, False, "empty or no-op edit"), False
            src = p.read_text(encoding="utf-8", errors="replace")
            idx = src.find(old)
            if idx < 0:
                return compact_edit_result(rel, 0, 0, False, "exact `old` snippet not found; call read(path, start, end)"), False
            start_line = src[:idx].count("\n") + 1
            end_line = start_line + new.count("\n")
            p.write_text(src.replace(old, new, 1), encoding="utf-8")
            tag = f"{rel}:L{start_line}-L{end_line}"
            if tag not in state.edited:
                state.edited.append(tag)
            return compact_edit_result(rel, start_line, end_line, True), False

        if tool == "run_test":
            test_name = str(call.get("test", "")).strip()
            if self.test_runner is None:
                return f"Test runner not configured for `{test_name}`.", False
            ok, raw_out = self.test_runner(test_name)
            if ok:
                state.last_test = f"PASS {test_name}"
                return f"Test passed (`{test_name}`).", True
            state.last_test = f"FAIL {test_name}"
            return compact_test_error(self.lang, raw_out, test_name=test_name), False

        return f"Unsupported tool `{tool}`.", False

    def run(
        self,
        ticket: str,
        model_fn: Callable[[str], str],
        max_steps: int = 12,
        auto_checklist: bool = True,
        report_lang: str = "en",
    ) -> RunResult:
        reqs = extract_requirements(ticket) if auto_checklist else []
        state = WorkingState(repo=self.repo_name, ticket=ticket, requirements=reqs)
        obs = "Workspace: compacted repository harness. Start with search or outline."
        traces: List[StepTrace] = []
        recent_calls: List[str] = []

        for step in range(1, max_steps + 1):
            prompt, ptoks = render_step_prompt(state, obs, preset=self.preset)
            raw = model_fn(prompt)
            call = parse_tool_call(raw)
            if call is None:
                obs = "Invalid JSON tool call. Return exactly one JSON object with tool in {search, outline, read, edit, run_test}."
                traces.append(StepTrace(step, ptoks, raw, None, obs))
                continue

            sig = json.dumps(call, sort_keys=True, ensure_ascii=False)
            if recent_calls and sig == recent_calls[-1]:
                obs = "Duplicate tool call blocked: choose a different query, line range, or action."
                traces.append(StepTrace(step, ptoks, raw, call, obs))
                continue
            recent_calls.append(sig)

            obs, passed = self.execute_tool(call, state)
            traces.append(StepTrace(step, ptoks, raw, call, obs))
            if passed:
                changed = collect_changed_files(self.repo_root, list(state.edited))
                report = format_final_report(True, changed, list(state.edited), state.last_test, lang=report_lang)
                return RunResult(True, traces, list(state.edited), changed, obs, report)

        changed = collect_changed_files(self.repo_root, list(state.edited))
        report = format_final_report(False, changed, list(state.edited), state.last_test, lang=report_lang)
        return RunResult(False, traces, list(state.edited), changed, obs, report)
