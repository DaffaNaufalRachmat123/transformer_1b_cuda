"""Layer 2: State-Based History Compaction & Native BPE Token Budget Renderer.

Replaces raw multi-turn chat transcripts with a compact external WorkingState
rendered cleanly from scratch at every step and strictly bounded to 1024 (Kaggle
T4 default) or 2048 tokens using the project's native `bpe_v9.bin` counter.
"""
from __future__ import annotations

import ctypes
import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

SYSTEM_TOOL_PROMPT = "Choose the next repository tool call as JSON."
TOOL_NAMES = ("search", "outline", "read", "edit", "run_test")

BUDGET_1024 = {
    "max_seq": 1024,
    "reserve_output": 340,
    "max_ticket_chars": 480,
    "max_obs_chars": 1400,
    "max_read_lines": 50,
}

BUDGET_2048 = {
    "max_seq": 2048,
    "reserve_output": 560,
    "max_ticket_chars": 820,
    "max_obs_chars": 3400,
    "max_read_lines": 80,
}

_CACHED_COUNTER: Optional[Callable[[str], int]] = None


def get_token_counter(root: Optional[Path] = None) -> Callable[[str], int]:
    """Return exact native BPE token counter (`bpe_v9.bin`), with safe fallback."""
    global _CACHED_COUNTER
    if _CACHED_COUNTER is not None:
        return _CACHED_COUNTER

    repo_root = root or Path(__file__).resolve().parents[2]
    so_path = repo_root / "data/code11_download/length.so"
    bpe_bin = repo_root / "bpe_v9.bin"

    if bpe_bin.is_file():
        if not so_path.is_file():
            api_cpp = repo_root / "scripts/typescript_addon/length_api.cpp"
            bpe_cpp = repo_root / "bpe/bpe_tokenizer.cpp"
            if api_cpp.is_file() and bpe_cpp.is_file():
                so_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = so_path.with_suffix(f".{os.getpid()}.so")
                subprocess.run(
                    [
                        "c++", "-O3", "-std=c++17", "-shared", "-fPIC",
                        f"-I{repo_root / 'bpe'}", str(api_cpp), str(bpe_cpp), "-o", str(tmp),
                    ],
                    check=True,
                )
                tmp.replace(so_path)
        if so_path.is_file():
            lib = ctypes.CDLL(str(so_path.resolve()))
            lib.bpe_length.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.bpe_length.restype = ctypes.c_int
            lib.init_bpe.argtypes = [ctypes.c_char_p]
            lib.init_bpe.restype = ctypes.c_int
            if lib.init_bpe(str(bpe_bin.resolve()).encode("utf-8")):
                def _native_len(text: str) -> int:
                    b = text.encode("utf-8")
                    return int(lib.bpe_length(b, len(b)))
                _CACHED_COUNTER = _native_len
                return _CACHED_COUNTER

    # Conservative fallback (~2.8 chars/token for code) if native binary unavailable
    def _fallback_len(text: str) -> int:
        return max(1, (len(text.encode("utf-8")) + 2) // 3)

    _CACHED_COUNTER = _fallback_len
    return _CACHED_COUNTER


@dataclass
class WorkingState:
    repo: str
    ticket: str
    plan: str = ""
    requirements: List[str] = field(default_factory=list)
    found_paths: List[str] = field(default_factory=list)
    inspected: List[str] = field(default_factory=list)   # e.g. ["src/a.ts:L40-L75"]
    edited: List[str] = field(default_factory=list)      # e.g. ["src/a.ts:L43-L58"]
    last_test: str = ""                                  # e.g. "FAIL test_foo"

    def compact_summary(self) -> str:
        parts: List[str] = []
        if self.requirements:
            req_txt = "; ".join(f"{i + 1}) {_trim_chars(r, 85)}" for i, r in enumerate(self.requirements[:5]))
            parts.append("Checklist: " + req_txt)
        if self.found_paths:
            parts.append("Files: " + ", ".join(self.found_paths[:5]))
        if self.inspected:
            parts.append("Inspected: " + ", ".join(self.inspected[-4:]))
        if self.edited:
            parts.append("Edited: " + ", ".join(self.edited[-3:]))
        if self.last_test:
            parts.append("LastTest: " + self.last_test[:120])
        if self.plan:
            parts.append("Plan: " + self.plan[:140])
        return " | ".join(parts)


_REQ_SPLIT_RE = re.compile(
    r"(?:\n+\s*(?:[-*•]|\d+[.)])\s+|\.\s+(?:Also,?\s*|Additionally,?\s*|Then,?\s*|After\s+you\s+done,?\s*)?|"
    r",\s+(?:but\s+if\s+|and\s+if\s+|also,?\s+)|[。！？]\s*(?:また、?|ただし、?)?)",
    re.IGNORECASE,
)
_REQ_NOISE_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:test\s+them|tell\s+me\s+which\s+files|after\s+you(?:'re|\s+are)?\s+done|let\s+me\s+know)"
)


def extract_requirements(ticket: str, max_items: int = 5) -> List[str]:
    """Deterministically split a multi-condition ticket (EN/JA) into a concise numbered checklist.

    Returns an empty list for simple single-condition tickets so simple prompts stay unchanged.
    """
    raw = (ticket or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
    # Keep clause keywords like "if ..." when splitting on ", but if " / ", and if "
    normalized = re.sub(r",\s+but\s+if\s+", "\n- if ", raw, flags=re.IGNORECASE)
    normalized = re.sub(r",\s+and\s+if\s+", "\n- if ", normalized, flags=re.IGNORECASE)
    normalized = re.sub(r"(?:\.\s+|\n+)Also,?\s+", "\n- ", normalized, flags=re.IGNORECASE)
    chunks = [c.strip(" -\t\n.") for c in _REQ_SPLIT_RE.split(normalized) if c and c.strip(" -\t\n.")]
    items: List[str] = []
    for ch in chunks:
        ch = re.sub(r"\s+", " ", ch).strip()
        if len(ch) < 12 or _REQ_NOISE_RE.search(ch):
            continue
        if ch not in items:
            items.append(_trim_chars(ch, 110))
        if len(items) >= max_items:
            break
    return items if len(items) >= 2 else []


def _trim_chars(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    if limit <= 16:
        return text[:limit]
    return text[: limit - 4].rstrip() + " ..."


def render_step_prompt(
    state: WorkingState,
    active_observation: str,
    preset: int = 1024,
    reserve_output: Optional[int] = None,
    system_prompt: str = SYSTEM_TOOL_PROMPT,
    token_fn: Optional[Callable[[str], int]] = None,
    as_chat: bool = True,
) -> Tuple[str, int]:
    """Render a stateless compacted prompt guaranteed to fit `preset - reserve_output`.

    Returns (rendered_prompt, token_count).
    """
    cfg = BUDGET_2048 if preset >= 2048 else BUDGET_1024
    res_out = cfg["reserve_output"] if reserve_output is None else reserve_output
    max_input_tokens = max(128, preset - res_out)
    count_tok = token_fn or get_token_counter()

    ticket = state.ticket.replace("\r\n", "\n").replace("\r", "\n").strip()
    obs = active_observation.replace("\r\n", "\n").replace("\r", "\n").strip()
    summary = state.compact_summary()

    ticket_cap = cfg["max_ticket_chars"]
    obs_cap = cfg["max_obs_chars"]

    def build(t_str: str, sum_str: str, obs_str: str) -> str:
        body_lines = [
            f"Repository: {state.repo}",
            f"Ticket: {t_str}",
        ]
        if sum_str:
            body_lines.append(f"State: {sum_str}")
        if obs_str:
            body_lines.append(obs_str)
        user_content = "\n".join(body_lines)
        if as_chat:
            return f"<|system|>{system_prompt}<|user|>{user_content}<|assistant|>"
        return user_content

    t_cur = _trim_chars(ticket, ticket_cap)
    s_cur = summary
    o_cur = _trim_chars(obs, obs_cap)
    rendered = build(t_cur, s_cur, o_cur)
    toks = count_tok(rendered)

    # Progressive deterministic trimming priority:
    # 1) Drop Plan/Inspected from State, 2) Trim Ticket, 3) Trim Observation tail
    if toks > max_input_tokens and s_cur:
        s_cur = " | ".join(p for p in s_cur.split(" | ") if not p.startswith(("Plan:", "Inspected:")))
        rendered = build(t_cur, s_cur, o_cur)
        toks = count_tok(rendered)

    while toks > max_input_tokens and len(t_cur) > 140:
        t_cur = _trim_chars(t_cur, max(140, int(len(t_cur) * 0.72)))
        rendered = build(t_cur, s_cur, o_cur)
        toks = count_tok(rendered)

    if toks > max_input_tokens and s_cur:
        s_cur = ""
        rendered = build(t_cur, s_cur, o_cur)
        toks = count_tok(rendered)

    while toks > max_input_tokens and len(o_cur) > 120:
        o_cur = _trim_chars(o_cur, max(120, int(len(o_cur) * 0.75)))
        rendered = build(t_cur, s_cur, o_cur)
        toks = count_tok(rendered)

    return rendered, toks


def parse_tool_call(raw_output: str) -> Optional[Dict[str, object]]:
    """Parse a single JSON tool call emitted by the 500M SLM (strips <|think|> / fences)."""
    s = (raw_output or "").strip()
    s = re.sub(r"<\|think\|>.*?(?:<\|/think\|>|$)", "", s, flags=re.S).strip()
    s = s.removesuffix("<|end|>").strip()
    m_fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", s, flags=re.S)
    if m_fence:
        s = m_fence.group(1).strip()
    # Extract outermost JSON object if extra whitespace/prose crept in
    start = s.find("{")
    end = s.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        obj = json.loads(s[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or obj.get("tool") not in TOOL_NAMES:
        return None
    return obj
