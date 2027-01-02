"""Layer 3: Deterministic Observation Compaction for tool outputs.

Shrinks raw search results, tsc/vitest/jest/go test/pytest/unittest logs, and edit
confirmations down to compact observations while preserving exact file:line diagnostic
anchors, spaces in file paths, first actionable errors, and external observation IDs.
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
    *,
    obs_id: str = "",
) -> str:
    """Compact ripgrep/git-grep/grep output into `path:line: snippet` lines preserving path spaces."""
    rows: List[str] = []
    seen = set()

    if isinstance(matches, str):
        clean = _strip_ansi(matches)
        for line in clean.splitlines():
            raw_line = line.rstrip("\r\n")
            if not raw_line.strip():
                continue
            # Support `path with spaces:line:code` or bare `path`
            m = re.match(r"^([^:]+):(\d+):(.*)$", raw_line)
            if m:
                path = m.group(1).removeprefix("./")
                lno = m.group(2)
                snippet = m.group(3).strip()
                key = (path, lno)
                if key in seen:
                    continue
                seen.add(key)
                rows.append(f"{path}:{lno}: {snippet[:85]}")
            else:
                path = raw_line.strip().removeprefix("./")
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

    id_tag = f" [obs:{obs_id}]" if obs_id else ""
    if not rows:
        base = f"Search `{query}` returned 0 matches." if query else "Search returned 0 matches."
        return f"{base}{id_tag}"

    header = (
        f"Search `{query}` returned {len(rows)} match(es){id_tag}:"
        if query
        else f"Search returned {len(rows)} match(es){id_tag}:"
    )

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


def compact_test_error(
    lang: str,
    output: str,
    test_name: str = "",
    max_chars: int = 650,
    *,
    obs_id: str = "",
) -> str:
    """Extract failing test name, exact local file:line reference, first actionable error, and obs_id."""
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
        err_lines = [
            ln.strip()
            for ln in lines
            if re.search(r"(?i)\b(error|fail|failed|panic|assert|expected|received|exception|traceback)\b", ln)
            and "node_modules/" not in ln
            and "site-packages/" not in ln
        ]
        picked = err_lines[:8] if err_lines else [ln.strip() for ln in lines if ln.strip()][-8:]

    # Deduplicate preserving order; keep full diagnostic path:line references intact (up to 240 chars).
    dedup: List[str] = []
    for ln in picked:
        s = ln.strip()
        if not s:
            continue
        clipped = s if len(s) <= 240 else s[:237] + "..."
        if not dedup or dedup[-1] != clipped:
            dedup.append(clipped)

    id_tag = f" [obs:{obs_id}]" if obs_id else ""
    head = f"Test failed (`{test_name}`){id_tag}:" if test_name else f"Test/check failed{id_tag}:"
    out = [head]
    used = len(head) + 1
    for ln in dedup:
        if used + len(ln) + 1 > max_chars:
            if len(out) == 1:
                out.append(ln[: max(60, max_chars - used - 4)] + "...")
            break
        out.append(ln)
        used += len(ln) + 1
    return "\n".join(out)


def _extract_ts_errors(lines: List[str]) -> List[str]:
    out: List[str] = []
    # 1) TypeScript compiler diagnostics: src/a.ts(42,10): error TS2345: ...
    tsc_re = re.compile(r"^\s*([^(:\n]+?\.(?:ts|tsx))[:(](\d+)[,:](\d+)\)?\s*[-:]\s*error\s+(TS\d+:\s*.+)$")
    for ln in lines:
        m = tsc_re.match(ln)
        if m and "node_modules/" not in m.group(1):
            out.append(f"{m.group(1).strip()}:{m.group(2)}:{m.group(3)} {m.group(4).strip()}")
            if len(out) >= 5:
                return out

    # 2) Vitest / Jest / Playwright failures
    for ln in lines:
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
        elif re.match(r"^[^:\n]+\.go:\d+(?::\d+)?:", s):
            out.append(s)
        elif re.match(r"^(?:Error Trace:|Error:|Messages:|expected|actual|got\b|want\b)", s, re.I):
            out.append(s)
        if len(out) >= 9:
            break
    return out


def _extract_py_errors(lines: List[str]) -> List[str]:
    headers: List[str] = []
    local_frames: List[str] = []
    errors: List[str] = []

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if s.startswith(("FAILED ", "ERROR ", "FAIL:", "ERROR:")):
            headers.append(s)
        elif s.startswith("E   "):
            errors.append(s)
        elif (
            re.match(r'^File "([^"]+\.py)", line (\d+)', s)
            and "site-packages/" not in s
            and "/lib/python" not in s
        ):
            if s not in local_frames:
                local_frames.append(s)
        elif re.match(r"^[^:\n]+\.py:\d+:", s) and "site-packages/" not in s:
            if s not in local_frames:
                local_frames.append(s)
        elif re.match(
            r"^[A-Za-z_][\w.]*(?:Error|Exception|Warning):",
            s,
        ):
            errors.append(s)

    # Order: exact local path:line references first, then first actionable error, then failure headers.
    out: List[str] = []
    for item in local_frames[-3:] + errors[:4] + headers[:3]:
        if item not in out:
            out.append(item)
    return out[:9]


def compact_edit_result(
    path: str,
    start: int,
    end: int,
    ok: bool,
    detail: str = "",
    *,
    obs_id: str = "",
) -> str:
    """Layer 3 compaction for edit confirmations."""
    id_tag = f" [obs:{obs_id}]" if obs_id else ""
    if ok:
        suffix = f" ({detail[:120]})" if detail else ""
        return f"Applied edit to {path} (L{start}-L{end}).{suffix}{id_tag}"
    return (
        f"Edit failed on {path}{id_tag}: "
        f"{detail[:180] or 'target snippet not found; re-read the exact lines.'}"
    )
