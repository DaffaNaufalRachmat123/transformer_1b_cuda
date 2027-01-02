"""Layer 2: State-Based History Compaction & Exact v10 BPE Token Budget Renderer.

Replaces raw multi-turn chat transcripts with a compact external WorkingState
rendered cleanly from scratch at every step and strictly bounded to `preset - reserve_output`
using the exact v10 `BPEReference` tokenizer matching `tools/infer.cpp` (BOS included,
no automatic EOS on prompt).
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from scripts.bpe_reference import BPEReference
except ModuleNotFoundError:
    from bpe_reference import BPEReference

SYSTEM_TOOL_PROMPT = "Choose the next repository tool call as JSON."
TOOL_NAMES = ("search", "outline", "read", "edit", "run_test")

V10_VOCAB_SIZE = 98304
V10_BOS_ID = 0
V10_EOS_ID = 4
V10_PAD_ID = 15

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

# Verified-content cache keyed strictly by (vocab.txt SHA-256, merges.txt SHA-256).
_VERIFIED_ENCODERS: Dict[Tuple[str, str], BPEReference] = {}


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def compute_vocab_hashes(vocab_dir: Path) -> Dict[str, str]:
    """Compute SHA-256 digests of vocab.txt and merges.txt in `vocab_dir`."""
    vdir = Path(vocab_dir)
    vocab_file = vdir / "vocab.txt"
    merges_file = vdir / "merges.txt"
    if not vocab_file.is_file() or not merges_file.is_file():
        raise FileNotFoundError(
            f"missing v10 tokenizer assets in {vdir} (expected vocab.txt and merges.txt)"
        )
    v_sha = _file_sha256(vocab_file)
    m_sha = _file_sha256(merges_file)
    combined = hashlib.sha256(f"{v_sha}:{m_sha}".encode("ascii")).hexdigest()
    return {
        "vocab_txt_sha256": v_sha,
        "merges_txt_sha256": m_sha,
        "tokenizer_sha256": combined,
    }


def get_token_counter(
    root: Optional[Path] = None,
    *,
    vocab_dir: Optional[Path] = None,
    expected_hashes: Optional[Dict[str, str]] = None,
) -> Callable[[str], int]:
    """Return exact v10 prompt token counter matching `tools/infer.cpp:595-605`.

    `root` refers to the model project root (NOT the target repository checkout).
    Rejects missing assets, wrong vocab size/special IDs, or mismatched expected hashes.
    """
    base = Path(root) if root is not None else Path(__file__).resolve().parents[2]
    vdir = (Path(vocab_dir) if vocab_dir is not None else base / "vocab_10").resolve()
    hashes = compute_vocab_hashes(vdir)

    if expected_hashes:
        key_map = (
            ("vocab_txt_sha256", "vocab_txt_sha256"),
            ("vocab_sha256", "vocab_txt_sha256"),
            ("merges_txt_sha256", "merges_txt_sha256"),
            ("merges_sha256", "merges_txt_sha256"),
            ("tokenizer_sha256", "tokenizer_sha256"),
        )
        for ext_key, local_key in key_map:
            exp = expected_hashes.get(ext_key)
            if exp and exp.strip().lower() != hashes[local_key].lower():
                raise ValueError(
                    f"tokenizer hash mismatch for {ext_key}: "
                    f"expected {exp.strip()}, got {hashes[local_key]}"
                )

    cache_key = (hashes["vocab_txt_sha256"], hashes["merges_txt_sha256"])
    enc = _VERIFIED_ENCODERS.get(cache_key)
    if enc is None:
        enc = BPEReference(vdir)
        if (
            len(enc.tokens) != V10_VOCAB_SIZE
            or enc.tok2id.get("<|endoftext|>") != V10_BOS_ID
            or enc.tok2id.get("<|end|>") != V10_EOS_ID
            or enc.tok2id.get("<|pad|>") != V10_PAD_ID
        ):
            raise ValueError("wrong tokenizer")
        _VERIFIED_ENCODERS[cache_key] = enc

    def count(text: str) -> int:
        ids = enc.encode(text, False, False)
        return len(ids) + int(not ids or ids[0] != enc.bos)

    # Expose verified provenance metadata for launcher & session store.
    count.vocab_dir = vdir  # type: ignore[attr-defined]
    count.vocab_hashes = dict(hashes)  # type: ignore[attr-defined]
    count.encoder = enc  # type: ignore[attr-defined]
    return count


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
    pinned_constraints: List[str] = field(default_factory=list)
    pending_manual_checks: List[str] = field(default_factory=list)

    def pinned_summary(self) -> str:
        """Return untruncated pinned requirements, constraints, manual checks, and last test."""
        parts: List[str] = []
        if self.requirements:
            parts.append("Checklist: " + "; ".join(self.requirements))
        if self.pinned_constraints:
            parts.append("Exceptions: " + "; ".join(self.pinned_constraints))
        if self.pending_manual_checks:
            parts.append("PendingManual: " + "; ".join(self.pending_manual_checks))
        if self.last_test:
            parts.append("LastTest: " + self.last_test)
        return " | ".join(parts)

    def optional_parts(self) -> List[str]:
        """Return optional history summary segments directly from fields (immune to ' | ' in pinned text)."""
        parts: List[str] = []
        if self.found_paths:
            parts.append("Files: " + ", ".join(self.found_paths[:5]))
        if self.inspected:
            parts.append("Inspected: " + ", ".join(self.inspected[-4:]))
        if self.edited:
            parts.append("Edited: " + ", ".join(self.edited[-3:]))
        if self.plan:
            parts.append("Plan: " + self.plan[:140])
        return parts

    def compact_summary(self) -> str:
        parts: List[str] = []
        if self.requirements:
            req_txt = "; ".join(f"{i + 1}) {_trim_chars(r, 85)}" for i, r in enumerate(self.requirements[:5]))
            parts.append("Checklist: " + req_txt)
        if self.pinned_constraints:
            parts.append("Exceptions: " + "; ".join(self.pinned_constraints))
        if self.pending_manual_checks:
            parts.append("PendingManual: " + "; ".join(self.pending_manual_checks))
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
_PINNED_PREFIXES = ("Checklist:", "Exceptions:", "PendingManual:", "LastTest:")


def extract_requirements(ticket: str, max_items: int = 5) -> List[str]:
    """Deterministically split a multi-condition ticket (EN/JA) into a concise numbered checklist.

    Returns an empty list for simple single-condition tickets so simple prompts stay unchanged.
    """
    raw = (ticket or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not raw:
        return []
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


def render_step_prompt_with_meta(
    state: WorkingState,
    active_observation: str,
    preset: int = 1024,
    reserve_output: Optional[int] = None,
    system_prompt: str = SYSTEM_TOOL_PROMPT,
    token_fn: Optional[Callable[[str], int]] = None,
    as_chat: bool = True,
    *,
    obs_id: Optional[str] = None,
) -> Tuple[str, int, Dict[str, Any]]:
    """Render a stateless prompt strictly fitting `preset - reserve_output` and return provenance metadata.

    Preserves the full original ticket, pinned checklist/constraints/manual checks, and last test.
    Never silently applies a 128-token minimum floor or trims pinned content.
    Returns `(rendered_prompt, token_count, meta)` where `meta["obs_retained"]` indicates whether
    the complete active observation was preserved verbatim in the rendered prompt.
    """
    cfg = BUDGET_2048 if preset >= 2048 else BUDGET_1024
    res_out = cfg["reserve_output"] if reserve_output is None else int(reserve_output)
    if not 0 < res_out < preset:
        raise ValueError("invalid output reservation")
    max_input_tokens = preset - res_out
    count_tok = token_fn or get_token_counter()

    ticket = state.ticket.replace("\r\n", "\n").replace("\r", "\n").strip()
    obs = (active_observation or "").replace("\r\n", "\n").replace("\r", "\n").strip()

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

    def verify_budget(candidate: str, reported: int) -> None:
        rechecked = count_tok(candidate)
        if rechecked != reported or rechecked + res_out > preset:
            raise ValueError(
                f"prompt accounting mismatch: reported={reported}, rechecked={rechecked}, "
                f"reserve={res_out}, preset={preset}"
            )

    pinned = state.pinned_summary()
    optional_parts = state.optional_parts()

    if count_tok(build(ticket, pinned, "")) > max_input_tokens:
        raise ValueError("pinned state exceeds context; split the task or increase preset")

    # Progressive optional-history reduction without touching ticket, pinned state, or observation.
    optional_candidates: List[Tuple[str, bool]] = []
    if optional_parts:
        full_opt = " | ".join(optional_parts)
        optional_candidates.append((" | ".join(x for x in (pinned, full_opt) if x), False))
        trimmed_opt = " | ".join(
            p for p in optional_parts if not p.startswith(("Plan:", "Inspected:"))
        )
        if trimmed_opt and trimmed_opt != full_opt:
            optional_candidates.append((" | ".join(x for x in (pinned, trimmed_opt) if x), True))
    optional_candidates.append((pinned, bool(optional_parts)))

    for summary_str, opt_dropped in optional_candidates:
        candidate = build(ticket, summary_str.strip(), obs)
        n = count_tok(candidate)
        if n <= max_input_tokens:
            verify_budget(candidate, n)
            return candidate, n, {
                "obs_retained": True,
                "obs_truncated": False,
                "obs_id": obs_id,
                "optional_dropped": opt_dropped,
            }

    # Observation does not fit verbatim; shrink only the active observation and mark as partial.
    if not obs:
        raise ValueError("no space for observation and recovery hint")

    id_tag = f" id={obs_id}" if obs_id else ""
    hint = f"\n[partial observation{id_tag}: re-read via read(path,start,end) before editing]"

    # Confirm at least 1 character + hint fits before binary searching.
    min_candidate = build(ticket, pinned, obs[:1] + hint)
    if count_tok(min_candidate) > max_input_tokens:
        raise ValueError("no space for observation and recovery hint; split the task or increase preset")

    lo, hi = 1, len(obs) - 1
    best_keep = 0
    best_candidate = ""
    best_n = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        short = obs[:mid] + hint
        candidate = build(ticket, pinned, short)
        n = count_tok(candidate)
        if n <= max_input_tokens:
            best_keep = mid
            best_candidate = candidate
            best_n = n
            lo = mid + 1
        else:
            hi = mid - 1

    if best_keep < 1:
        raise ValueError("no space for observation and recovery hint; split the task or increase preset")

    # If the observation is a source file read window, ensure at least one source line fits.
    if obs.startswith("Read ") and "\n" in obs:
        kept_prefix = obs[:best_keep]
        header_end = obs.find("\n")
        if best_keep <= header_end + 1 or not kept_prefix[header_end + 1 :].strip():
            raise ValueError("no source line fits in context; split the task or increase preset")

    verify_budget(best_candidate, best_n)
    return best_candidate, best_n, {
        "obs_retained": False,
        "obs_truncated": True,
        "obs_id": obs_id,
        "optional_dropped": bool(optional_parts),
    }


def render_step_prompt(
    state: WorkingState,
    active_observation: str,
    preset: int = 1024,
    reserve_output: Optional[int] = None,
    system_prompt: str = SYSTEM_TOOL_PROMPT,
    token_fn: Optional[Callable[[str], int]] = None,
    as_chat: bool = True,
    *,
    obs_id: Optional[str] = None,
    return_meta: bool = False,
) -> Any:
    """Render a stateless compacted prompt strictly guaranteed to fit `preset - reserve_output`.

    Returns `(rendered_prompt, token_count)` by default, or
    `(rendered_prompt, token_count, meta)` when `return_meta=True`.
    """
    prompt, n, meta = render_step_prompt_with_meta(
        state=state,
        active_observation=active_observation,
        preset=preset,
        reserve_output=reserve_output,
        system_prompt=system_prompt,
        token_fn=token_fn,
        as_chat=as_chat,
        obs_id=obs_id,
    )
    if return_meta:
        return prompt, n, meta
    return prompt, n


class _DuplicateKeyError(ValueError):
    pass


def _reject_duplicate_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise _DuplicateKeyError(f"duplicate key: {k}")
        out[k] = v
    return out


def _reject_constant(val: str) -> Any:
    raise ValueError(f"invalid JSON constant: {val}")


def parse_tool_call(raw_output: str) -> Optional[Dict[str, object]]:
    """Parse and strictly validate a single JSON tool call (strips optional <|think|> and exact fence)."""
    if not isinstance(raw_output, str):
        return None
    s = raw_output.strip()
    if not s:
        return None
    # Strip leading <|think|>...</|think|> blocks only so literal "<|think|>" inside JSON edits stays intact.
    s = re.sub(r"^(?:<\|think\|>.*?(?:<\|/think\|>|$)\s*)+", "", s, flags=re.S).strip()
    s = s.removesuffix("<|end|>").strip()
    if not s:
        return None
    m_fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", s, flags=re.S)
    if m_fence:
        s = m_fence.group(1).strip()
    if not s.startswith("{") or not s.endswith("}"):
        return None
    try:
        obj = json.loads(
            s,
            object_pairs_hook=_reject_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return None

    required = {
        "search": ("query",),
        "outline": ("path",),
        "read": ("path",),
        "edit": ("path", "old", "new"),
        "run_test": ("test",),
    }
    if not isinstance(obj, dict) or not isinstance(obj.get("tool"), str):
        return None
    tool = obj["tool"]
    if tool not in required:
        return None
    fields = required[tool]
    if any(not isinstance(obj.get(k), str) or (k != "new" and not obj[k].strip()) for k in fields):
        return None
    allowed = {"tool", *fields} | ({"start", "end", "symbol"} if tool == "read" else set())
    if set(obj) - allowed:
        return None
    for k in ("start", "end"):
        if k in obj and (type(obj[k]) is not int or obj[k] < 1):
            return None
    if "symbol" in obj and (not isinstance(obj["symbol"], str) or not obj["symbol"].strip()):
        return None
    if obj.get("end", obj.get("start", 1)) < obj.get("start", 1):
        return None
    return obj
