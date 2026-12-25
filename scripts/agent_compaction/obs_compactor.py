"""Layer 3: Deterministic Observation Compaction for tool outputs.

Shrinks raw ripgrep results, tsc/vitest/jest/go test/pytest logs, and edit
confirmations down to <= ~150-200 tokens while preserving exact file:line anchors
and assertion diffs.
"""
from __future__ import annotations

import re
from typing import Dict, List, Union

ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def _strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text or "").replace("\r\n", "\n").replace("\r", "\n")


def compact_search(
    matches: Union[str, List[Dict[str, object]]],
    query: str = "",
    max_hits: int = 8,
    max_chars: int = 650,
) -> str:
    """Compact ripgrep/search output into `path:line (symbol): snippet` lines."""
    rows: List[str] = []
    seen = set()

    if isinstance(matches, str):
        clean = _strip_ansi(matches)
        for line in clean.splitlines():
            s = line.strip()
            if not s:
                continue
            # Support `path:line:code` or `path`
            m = re.match(r"^([^:\s][^:]*):(\d+):(.*)$", s)
            if m:
                path, lno, snippet = m.group(1).removeprefix("./"), m.group(2), m.group(3).strip()
                key = (path, lno)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(f"{path}:{lno}: {snippet[:85]}")
            else:
                path = s.removeprefix("./")
                if path in seen:
                    continue
                seen.add(path)
                rows.append(path)
    else:
        for item in matches:
            path = str(item.get("path", "")).removeprefix("./")
            lno = item.get("line")
            sym = str(item.get("symbol", "")).strip()
            snippet = str(item.get("snippet", "")).strip()
            key = (path, lno)
            if not path or key in seen:
                continue
            seen.add(key)
            loc = f"{path}:{lno}" if lno else path
            sym_s = f" ({sym})" if sym else ""
            snip_s = f": {snippet[:80]}" if snippet else ""
            rows.append(f"{loc}{sym_s}{snip_s}")

    header = f"Search `{query}` returned {len(rows)} match(es):" if query else f"Search returned {len(rows)} match(es):"
    if not rows:
        return f"Search `{query}` returned 0 matches." if query else "Search returned 0 matches."

    out = [header]
    used = len(header) + 1
    shown = 0
    for r in rows[:max_hits]:
        if used + len(r) + 1 > max_chars and shown >= 1:
            break
        out.append(r)
        used += len(r) + 1
        shown += 1
    if len(rows) > shown:
        out.append(f"... (+{len(rows) - shown} more)")
    return "\n".join(out)


def compact_test_error(lang: str, output: str, test_name: str = "", max_chars: int = 650) -> str:
    """Extract only failing test name, first local file:line error, and assertion diff."""
    text = _strip_ansi(output)
    lines = [ln.rstrip() for ln in text.splitlines()]
    l = (lang or "").strip().lower()

    picked: List[str] = []
    if l in ("typescript", "ts", "tsx", "jsx"):
        picked = _extract_ts_errors(lines)
    elif l in ("go", "golang"):
        picked = _extract_go_errors(lines)
    elif l in ("python", "py"):
        picked = _extract_py_errors(lines)

    if not picked:
        # Generic fallback: error/fail lines + tail
        err_lines = [
            ln.strip()
            for ln in lines
            if re.search(r"(?i)\b(error|fail|failed|panic|assert|expected|received|exception|traceback)\b", ln)
            and "node_modules/" not in ln
            and "site-packages/" not in ln
        ]
        picked = err_lines[:8] if err_lines else [ln.strip() for ln in lines if ln.strip()][-8:]

    # Deduplicate adjacent identical lines and fit max_chars
    dedup: List[str] = []
    for ln in picked:
        if ln and (not dedup or dedup[-1] != ln):
            dedup.append(ln[:160])

    head = f"Test failed (`{test_name}`):" if test_name else "Test/check failed:"
    out = [head]
    used = len(head) + 1
    for ln in dedup:
        if used + len(ln) + 1 > max_chars:
            if len(out) == 1:
                out.append(ln[: max(40, max_chars - used - 4)] + "...")
            break
        out.append(ln)
        used += len(ln) + 1
    return "\n".join(out)


def _extract_ts_errors(lines: List[str]) -> List[str]:
    out: List[str] = []
    # 1) TypeScript compiler diagnostics: src/a.ts(42,10): error TS2345: ...
    tsc_re = re.compile(r"^\s*([^\s(]+?\.(?:ts|tsx))[:(](\d+)[,:](\d+)\)?\s*[-:]\s*error\s+(TS\d+:\s*.+)$")
    for ln in lines:
        m = tsc_re.match(ln)
        if m and "node_modules/" not in m.group(1):
            out.append(f"{m.group(1)}:{m.group(2)}:{m.group(3)} {m.group(4).strip()}")
            if len(out) >= 5:
                return out

    # 2) Vitest / Jest failures
    for i, ln in enumerate(lines):
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^(?:FAIL|×|✕|●)\s+", s):
            out.append(s)
        elif re.match(r"^(?:AssertionError|TypeError|ReferenceError|Error|Expected|Received|\-\s+Expected|\+\s+Received)", s):
            out.append(s)
        elif re.search(r"\b(?:at\s+.*|❯\s+)([^\s()]+\.(?:ts|tsx|js|jsx):\d+:\d+)", s) and "node_modules/" not in s:
            out.append(s)
        if len(out) >= 9:
            break
    return out


def _extract_go_errors(lines: List[str]) -> List[str]:
    out: List[str] = []
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("--- FAIL:") or s.startswith("FAIL\t") or s.startswith("panic:"):
            out.append(s)
        elif re.match(r"^[^\s]+\.go:\d+(?::\d+)?:", s):
            out.append(s)
        elif re.match(r"^(?:Error Trace:|Error:|Messages:|expected|actual|got\b|want\b)", s, re.I):
            out.append(s)
        if len(out) >= 9:
            break
    return out


def _extract_py_errors(lines: List[str]) -> List[str]:
    out: List[str] = []
    last_local_frame = None
    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith("FAILED ") or s.startswith("ERROR "):
            out.append(s)
        elif s.startswith("E   "):
            out.append(s)
        elif re.match(r'^File "([^"]+\.py)", line (\d+)', s) and "site-packages/" not in s:
            last_local_frame = s
        elif re.match(r"^[^\s:]+\.py:\d+:", s) and "site-packages/" not in s:
            last_local_frame = s
        elif re.match(r"^(?:AssertionError|TypeError|ValueError|AttributeError|KeyError|IndexError|RuntimeError|ImportError):", s):
            out.append(s)
    if last_local_frame and last_local_frame not in out:
        out.insert(0, last_local_frame)
    return out[:9]


def compact_edit_result(path: str, start: int, end: int, ok: bool, detail: str = "") -> str:
    """Layer 3 compaction for edit confirmations."""
    if ok:
        suffix = f" ({detail[:120]})" if detail else ""
        return f"Applied edit to {path} (L{start}-L{end}).{suffix}"
    return f"Edit failed on {path}: {detail[:180] or 'target snippet not found; re-read the exact lines.'}"
