"""Layer 1: Structural / AST Code Compaction for TS/TSX, Go, and Python.

Zero external dependencies:
  - Python: stdlib `ast` with regex fallback on syntax errors.
  - Go: comment/string/raw-backtick-aware brace scanner.
  - TypeScript / TSX: comment/string/template-literal-aware brace scanner.

Produces compact file skeletons with exact L<start>-L<end> spans and supports
bounded windowed reads by line range or symbol name (with sliding-window hints
for long "god functions").
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class SymbolSpan:
    name: str
    kind: str  # function, method, class, interface, type, struct, component, const
    signature: str
    start_line: int  # 1-based inclusive
    end_line: int    # 1-based inclusive
    exported: bool = True
    parent: str = ""


def _norm_lang(lang: str) -> str:
    l = (lang or "").strip().lower()
    if l in ("py", "python"):
        return "python"
    if l in ("go", "golang"):
        return "go"
    if l in ("tsx", "jsx"):
        return "tsx"
    return "typescript"


def _compute_brace_depths(lines: List[str], lang: str) -> Tuple[List[int], List[int]]:
    """Return (depth_before_line, depth_after_line) ignoring comments & string literals."""
    n = len(lines)
    before = [0] * n
    after = [0] * n
    depth = 0
    in_block_comment = False
    in_raw_backtick = False  # Go raw string literal

    for idx, line in enumerate(lines):
        before[idx] = depth
        i = 0
        L = len(line)
        in_sq = False
        in_dq = False
        in_tpl = False
        while i < L:
            ch = line[i]
            nxt = line[i + 1] if i + 1 < L else ""

            if in_block_comment:
                if ch == "*" and nxt == "/":
                    in_block_comment = False
                    i += 2
                    continue
                i += 1
                continue

            if in_raw_backtick:
                if ch == "`":
                    in_raw_backtick = False
                i += 1
                continue

            if in_sq:
                if ch == "\\" and i + 1 < L:
                    i += 2
                    continue
                if ch == "'":
                    in_sq = False
                i += 1
                continue

            if in_dq:
                if ch == "\\" and i + 1 < L:
                    i += 2
                    continue
                if ch == '"':
                    in_dq = False
                i += 1
                continue

            if in_tpl:
                if ch == "\\" and i + 1 < L:
                    i += 2
                    continue
                if ch == "`":
                    in_tpl = False
                i += 1
                continue

            # Outside strings/comments
            if ch == "/" and nxt == "/":
                break
            if ch == "/" and nxt == "*":
                in_block_comment = True
                i += 2
                continue
            if ch == "'":
                in_sq = True
                i += 1
                continue
            if ch == '"':
                in_dq = True
                i += 1
                continue
            if ch == "`":
                if lang == "go":
                    in_raw_backtick = True
                else:
                    in_tpl = True
                i += 1
                continue

            if ch == "{":
                depth += 1
            elif ch == "}":
                depth = max(0, depth - 1)
            i += 1
        after[idx] = depth
    return before, after


def _find_block_end(start_idx: int, before: List[int], after: List[int], base_depth: int, lines: List[str]) -> int:
    """Find 1-based closing line of a brace-delimited block starting at 0-based start_idx."""
    n = len(lines)
    opened = False
    for j in range(start_idx, n):
        if after[j] > base_depth or ("{" in lines[j] and before[j] <= base_depth):
            opened = True
        if opened and after[j] <= base_depth:
            return j + 1
        if not opened and j > start_idx + 4:
            # Declaration without braces (e.g. single-line type alias or arrow expression)
            return start_idx + 1
    return n


def _extract_python_symbols(source: str) -> Tuple[List[str], List[SymbolSpan]]:
    lines = source.splitlines()
    imports: List[str] = []
    spans: List[SymbolSpan] = []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return _extract_python_regex_fallback(lines)

    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.append(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names = [a.name for a in node.names[:3]]
            imports.append(f"{mod}({','.join(names)})" if mod else ",".join(names))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            sig = _format_py_func(node)
            spans.append(
                SymbolSpan(
                    name=node.name,
                    kind="function",
                    signature=sig,
                    start_line=node.lineno,
                    end_line=getattr(node, "end_lineno", node.lineno),
                    exported=not node.name.startswith("_"),
                )
            )
        elif isinstance(node, ast.ClassDef):
            bases = [_safe_unparse(b) for b in node.bases[:3]]
            base_s = f"({', '.join(bases)})" if bases else ""
            spans.append(
                SymbolSpan(
                    name=node.name,
                    kind="class",
                    signature=f"class {node.name}{base_s}",
                    start_line=node.lineno,
                    end_line=getattr(node, "end_lineno", node.lineno),
                    exported=not node.name.startswith("_"),
                )
            )
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    sig = _format_py_func(item, indent="  ")
                    spans.append(
                        SymbolSpan(
                            name=f"{node.name}.{item.name}",
                            kind="method",
                            signature=sig,
                            start_line=item.lineno,
                            end_line=getattr(item, "end_lineno", item.lineno),
                            exported=not item.name.startswith("_") or item.name == "__init__",
                            parent=node.name,
                        )
                    )
    return imports, spans


def _safe_unparse(node: ast.AST) -> str:
    try:
        s = ast.unparse(node)
        return s if len(s) <= 40 else s[:37] + "..."
    except Exception:
        return "..."


def _format_py_func(node: ast.AST, indent: str = "") -> str:
    assert isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    prefix = "async def " if isinstance(node, ast.AsyncFunctionDef) else "def "
    args = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
    if node.args.vararg:
        args.append("*" + node.args.vararg.arg)
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append("**" + node.args.kwarg.arg)
    arg_s = ", ".join(args[:6]) + (", ..." if len(args) > 6 else "")
    ret = f" -> {_safe_unparse(node.returns)}" if node.returns else ""
    return f"{indent}{prefix}{node.name}({arg_s}){ret}"


def _extract_python_regex_fallback(lines: List[str]) -> Tuple[List[str], List[SymbolSpan]]:
    imports: List[str] = []
    spans: List[SymbolSpan] = []
    n = len(lines)
    for idx, ln in enumerate(lines):
        m_imp = re.match(r"^(?:from\s+([\w.]+)\s+import|import\s+([\w.]+))", ln)
        if m_imp:
            imports.append(m_imp.group(1) or m_imp.group(2))
            continue
        m_def = re.match(r"^(\s*)(async\s+def|def|class)\s+([A-Za-z_]\w*)", ln)
        if m_def:
            indent = len(m_def.group(1))
            kind = "class" if m_def.group(2) == "class" else ("method" if indent > 0 else "function")
            name = m_def.group(3)
            end = idx + 1
            for j in range(idx + 1, n):
                s = lines[j]
                if s.strip() and not s.lstrip().startswith("#") and (len(s) - len(s.lstrip())) <= indent:
                    break
                end = j + 1
            spans.append(
                SymbolSpan(
                    name=name,
                    kind=kind,
                    signature=ln.strip()[:90],
                    start_line=idx + 1,
                    end_line=end,
                    exported=not name.startswith("_"),
                )
            )
    return imports, spans


def _extract_go_symbols(source: str) -> Tuple[List[str], List[SymbolSpan]]:
    lines = source.splitlines()
    before, after = _compute_brace_depths(lines, "go")
    imports: List[str] = []
    spans: List[SymbolSpan] = []
    in_import_block = False

    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("//"):
            continue
        if before[idx] == 0:
            if stripped.startswith("import ("):
                in_import_block = True
                continue
            if in_import_block:
                if stripped.startswith(")"):
                    in_import_block = False
                else:
                    m_q = re.search(r'"([^"]+)"', stripped)
                    if m_q:
                        imports.append(m_q.group(1).rsplit("/", 1)[-1])
                continue
            if stripped.startswith("import "):
                m_q = re.search(r'"([^"]+)"', stripped)
                if m_q:
                    imports.append(m_q.group(1).rsplit("/", 1)[-1])
                continue

            m_func = re.match(r"^func\s*(?:\(([^)]*)\)\s*)?([A-Za-z_]\w*)\s*(\[[^\]]*\])?\s*\(", stripped)
            if m_func:
                recv = (m_func.group(1) or "").strip()
                fname = m_func.group(2)
                recv_type = recv.split()[-1].lstrip("*") if recv else ""
                full_name = f"{recv_type}.{fname}" if recv_type else fname
                sig = stripped.split("{", 1)[0].strip()[:100]
                end = _find_block_end(idx, before, after, 0, lines)
                spans.append(
                    SymbolSpan(
                        name=full_name,
                        kind="method" if recv_type else "function",
                        signature=sig,
                        start_line=idx + 1,
                        end_line=end,
                        exported=fname[0].isupper(),
                        parent=recv_type,
                    )
                )
                continue

            m_type = re.match(r"^type\s+([A-Za-z_]\w*)\s+(struct|interface|[\w\[\]\*\.]+)", stripped)
            if m_type:
                tname, tkind = m_type.group(1), m_type.group(2)
                end = _find_block_end(idx, before, after, 0, lines) if "{" in stripped else idx + 1
                sig = stripped.split("{", 1)[0].strip()[:90]
                spans.append(
                    SymbolSpan(
                        name=tname,
                        kind=tkind if tkind in ("struct", "interface") else "type",
                        signature=sig,
                        start_line=idx + 1,
                        end_line=end,
                        exported=tname[0].isupper(),
                    )
                )
    return imports, spans


TS_FUNC_RE = re.compile(
    r"^(?:(export)\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)"
)
TS_CLASS_RE = re.compile(
    r"^(?:(export)\s+)?(?:default\s+)?(?:declare\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)"
)
TS_TYPE_RE = re.compile(
    r"^(?:(export)\s+)?(?:declare\s+)?(interface|type|enum)\s+([A-Za-z_$][\w$]*)"
)
TS_CONST_FN_RE = re.compile(
    r"^(?:(export)\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\(|[A-Za-z_$][\w$]*\s*=>|React\.(?:forwardRef|memo)|forwardRef|memo|function\b)"
)
TS_METHOD_RE = re.compile(
    r"^(?:(?:public|private|protected|readonly|static|override|async|get|set)\s+)*([A-Za-z_$][\w$]*)\s*(?:<[^>]*>)?\s*\([^)]*\)"
)
TS_SKIP_KW = {"if", "for", "while", "switch", "catch", "return", "super", "new", "typeof", "await"}


def _extract_ts_symbols(source: str, lang: str) -> Tuple[List[str], List[SymbolSpan]]:
    lines = source.splitlines()
    before, after = _compute_brace_depths(lines, lang)
    imports: List[str] = []
    spans: List[SymbolSpan] = []
    current_class: Optional[Tuple[str, int]] = None  # (name, end_line)

    for idx, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("*"):
            continue

        if current_class and (idx + 1) > current_class[1]:
            current_class = None

        if before[idx] == 0:
            if stripped.startswith("import "):
                m_from = re.search(r"""from\s+['"]([^'"]+)['"]""", stripped)
                if m_from:
                    imports.append(m_from.group(1))
                continue

            m = TS_FUNC_RE.match(stripped)
            if m:
                exported, name = bool(m.group(1)), m.group(2)
                end = _find_block_end(idx, before, after, 0, lines)
                kind = "component" if (lang == "tsx" and name[0].isupper()) else "function"
                spans.append(
                    SymbolSpan(
                        name=name,
                        kind=kind,
                        signature=stripped.split("{", 1)[0].strip()[:100],
                        start_line=idx + 1,
                        end_line=end,
                        exported=exported,
                    )
                )
                continue

            m = TS_CLASS_RE.match(stripped)
            if m:
                exported, name = bool(m.group(1)), m.group(2)
                end = _find_block_end(idx, before, after, 0, lines)
                current_class = (name, end)
                spans.append(
                    SymbolSpan(
                        name=name,
                        kind="class",
                        signature=stripped.split("{", 1)[0].strip()[:100],
                        start_line=idx + 1,
                        end_line=end,
                        exported=exported,
                    )
                )
                continue

            m = TS_TYPE_RE.match(stripped)
            if m:
                exported, tkind, name = bool(m.group(1)), m.group(2), m.group(3)
                if "{" in stripped:
                    end = _find_block_end(idx, before, after, 0, lines)
                else:
                    end = idx + 1
                    while end < len(lines) and not lines[end - 1].rstrip().endswith(";") and end - idx < 12:
                        if lines[end].strip() == "" or before[end] == 0 and re.match(r"^(?:export|import|function|class|interface|type|const)\b", lines[end].strip()):
                            break
                        end += 1
                spans.append(
                    SymbolSpan(
                        name=name,
                        kind=tkind,
                        signature=stripped.split("{", 1)[0].strip()[:95],
                        start_line=idx + 1,
                        end_line=end,
                        exported=exported,
                    )
                )
                continue

            m = TS_CONST_FN_RE.match(stripped)
            if m:
                exported, name = bool(m.group(1)), m.group(2)
                end = _find_block_end(idx, before, after, 0, lines)
                if end == idx + 1 and "(" in stripped and not stripped.rstrip().endswith(";"):
                    # TSX arrow returning JSX (...) without outer braces
                    p_depth = stripped.count("(") - stripped.count(")")
                    j = idx
                    while p_depth > 0 and j + 1 < len(lines):
                        j += 1
                        p_depth += lines[j].count("(") - lines[j].count(")")
                    end = j + 1
                kind = "component" if (lang == "tsx" and name[0].isupper()) else "function"
                sig = stripped.split("{", 1)[0].strip()[:100]
                spans.append(
                    SymbolSpan(
                        name=name,
                        kind=kind,
                        signature=sig,
                        start_line=idx + 1,
                        end_line=end,
                        exported=exported,
                    )
                )
                continue

        elif before[idx] == 1 and current_class:
            m = TS_METHOD_RE.match(stripped)
            if m and m.group(1) not in TS_SKIP_KW and ("{" in stripped or (idx + 1 < len(lines) and "{" in lines[idx + 1])):
                mname = m.group(1)
                end = _find_block_end(idx, before, after, 1, lines)
                spans.append(
                    SymbolSpan(
                        name=f"{current_class[0]}.{mname}",
                        kind="method",
                        signature="  " + stripped.split("{", 1)[0].strip()[:92],
                        start_line=idx + 1,
                        end_line=end,
                        exported=not mname.startswith("_") and not stripped.startswith("private "),
                        parent=current_class[0],
                    )
                )

    return imports, spans


def extract_symbols(source: str, lang: str) -> Tuple[List[str], List[SymbolSpan]]:
    """Extract (imports, symbols) with 1-based inclusive line ranges."""
    nlang = _norm_lang(lang)
    if nlang == "python":
        return _extract_python_symbols(source)
    if nlang == "go":
        return _extract_go_symbols(source)
    return _extract_ts_symbols(source, nlang)


def outline_file(
    source: str,
    lang: str,
    path: str = "",
    max_entries: int = 32,
    max_chars: int = 1200,
    focus_symbols: Optional[List[str]] = None,
) -> str:
    """Layer 1 compaction: render a file skeleton with exact L<start>-L<end> spans."""
    lines = source.splitlines()
    total = len(lines)
    imports, spans = extract_symbols(source, lang)
    header = f"Outline {path} ({total} lines):" if path else f"Outline ({total} lines):"
    out_lines = [header]

    if imports:
        dedup_imp = list(dict.fromkeys(imports))
        imp_preview = ", ".join(dedup_imp[:6])
        if len(dedup_imp) > 6:
            imp_preview += f", +{len(dedup_imp) - 6} more"
        out_lines.append(f"imports: {imp_preview}")

    if not spans:
        # Fallback: evenly spaced anchors for non-symbol files (config/script)
        step = max(25, total // 6) if total > 0 else 25
        for s in range(1, total + 1, step):
            e = min(total, s + step - 1)
            preview = next((ln.strip()[:70] for ln in lines[s - 1 : e] if ln.strip()), "")
            out_lines.append(f"L{s}-L{e}: {preview}")
        return "\n".join(out_lines)[:max_chars]

    focus_set = {f.lower() for f in (focus_symbols or []) if f}

    def is_focus(sp: SymbolSpan) -> bool:
        return bool(focus_set and any(f in sp.name.lower() for f in focus_set))

    # Score every symbol so focus_symbols are ALWAYS included even under tight max_chars
    scored = []
    for i, sp in enumerate(spans):
        prio = (4 if is_focus(sp) else 0) + (2 if sp.exported else 0) + (1 if not sp.parent else 0)
        scored.append((prio, i, sp))

    base_chars = sum(len(x) + 1 for x in out_lines) + 56  # reserve room for omitted trailer
    chosen_idx = set()
    used_chars = base_chars
    for _prio, i, sp in sorted(scored, key=lambda x: (-x[0], x[1])):
        if len(chosen_idx) >= max_entries:
            break
        entry_len = len(f"L{sp.start_line}-L{sp.end_line}: {sp.signature}") + 1
        if used_chars + entry_len > max_chars and chosen_idx and not is_focus(sp):
            continue
        chosen_idx.add(i)
        used_chars += entry_len

    for i, sp in enumerate(spans):
        if i in chosen_idx:
            out_lines.append(f"L{sp.start_line}-L{sp.end_line}: {sp.signature}")

    omitted = len(spans) - len(chosen_idx)
    if omitted > 0:
        out_lines.append(f"... ({omitted} more symbols; use read(start,end) to inspect)")
    return "\n".join(out_lines)


def read_window(
    source: str,
    start: int = 1,
    end: Optional[int] = None,
    symbol: Optional[str] = None,
    lang: str = "typescript",
    path: str = "",
    max_lines: int = 60,
    max_chars: int = 1600,
    *,
    col_start: Optional[int] = None,
    col_end: Optional[int] = None,
) -> dict:
    """Read a bounded slice of a file by line range or exact symbol name (clean un-prefixed code)."""
    lines = source.splitlines()
    total = len(lines)
    if total == 0:
        if symbol:
            raise ValueError("symbol missing or ambiguous; specify lines")
        if type(start) is not int or start < 1:
            raise ValueError("start line must be a positive integer")
        if start > 1:
            raise ValueError(f"start line {start} beyond EOF (0 lines)")
        return {
            "path": path,
            "start": 1,
            "end": 0,
            "requested_start": 1,
            "requested_end": 0,
            "total_lines": 0,
            "truncated": False,
            "complete_lines": False,
            "symbol": None,
            "header": f"Read {path} (empty file):",
            "content": "",
            "rendered": f"Read {path} (empty file):",
        }

    resolved_symbol = None
    if symbol:
        _, spans = extract_symbols(source, lang)
        sym_l = symbol.lower()
        exact = [
            sp
            for sp in spans
            if sp.name.lower() == sym_l or sp.name.lower().endswith("." + sym_l)
        ]
        if len(exact) != 1:
            raise ValueError("symbol missing or ambiguous; specify lines")
        match = exact[0]
        start = match.start_line
        end = match.end_line
        resolved_symbol = match.name

    if type(start) is not int or start < 1:
        raise ValueError("start line must be a positive integer")
    if start > total:
        raise ValueError(f"start line {start} beyond EOF ({total} lines)")
    if end is not None and (type(end) is not int or end < start):
        raise ValueError(f"invalid line range: start={start}, end={end}")

    s = start
    e = total if end is None else min(total, end)
    requested_end = e
    truncated = False

    if e - s + 1 > max_lines:
        e = s + max_lines - 1
        truncated = True

    tag = f" {resolved_symbol}" if resolved_symbol else ""
    picked: List[str] = []
    chars = 0
    actual_end = s - 1
    for ln_no in range(s, e + 1):
        line_text = lines[ln_no - 1]
        if not picked and len(line_text) + 1 > max_chars:
            if col_start is not None or col_end is not None:
                cs = 1 if col_start is None else int(col_start)
                ce = len(line_text) if col_end is None else min(len(line_text), int(col_end))
                if cs < 1 or ce < cs or cs > len(line_text):
                    raise ValueError(
                        f"invalid column window C{cs}-C{ce} for line {ln_no} (length {len(line_text)})"
                    )
                take = min(ce - cs + 1, max(1, max_chars - 1))
                col_slice = line_text[cs - 1 : cs - 1 + take]
                actual_ce = cs - 1 + len(col_slice)
                header = (
                    f"Read {path}{tag} (L{ln_no} C{cs}-C{actual_ce}/{len(line_text)}, partial line):"
                    if path
                    else f"Read{tag} (L{ln_no} C{cs}-C{actual_ce}/{len(line_text)}, partial line):"
                )
                hint = (
                    f"\n... [partial line L{ln_no} C{cs}-C{actual_ce}/{len(line_text)}; "
                    f"not authorized for full-line edit]"
                )
                return {
                    "path": path,
                    "start": ln_no,
                    "end": ln_no,
                    "requested_start": s,
                    "requested_end": requested_end,
                    "total_lines": total,
                    "truncated": True,
                    "complete_lines": False,
                    "col_start": cs,
                    "col_end": actual_ce,
                    "symbol": resolved_symbol,
                    "header": header,
                    "content": col_slice,
                    "rendered": f"{header}\n{col_slice}{hint}",
                }
            raise ValueError(
                f"line {ln_no} ({len(line_text)} chars) exceeds max_chars ({max_chars}); "
                f"increase context or inspect via search/outline"
            )
        if picked and chars + len(line_text) + 1 > max_chars:
            truncated = True
            break
        picked.append(line_text)
        chars += len(line_text) + 1
        actual_end = ln_no

    if actual_end < requested_end:
        truncated = True

    header = f"Read {path}{tag} (L{s}-L{actual_end}/{total}):" if path else f"Read{tag} (L{s}-L{actual_end}/{total}):"
    body = "\n".join(picked)
    hint = ""
    if truncated and actual_end < total:
        next_end = min(total, actual_end + max_lines)
        hint = f"\n... [truncated at L{actual_end}/{total}; call read(path, start={actual_end + 1}, end={next_end}) for next lines]"
    rendered = f"{header}\n{body}{hint}"

    return {
        "path": path,
        "start": s,
        "end": actual_end,
        "requested_start": s,
        "requested_end": requested_end,
        "total_lines": total,
        "truncated": truncated,
        "complete_lines": True,
        "symbol": resolved_symbol,
        "header": header,
        "content": body,
        "rendered": rendered,
    }
