#!/usr/bin/env python3
"""crosslingual.py — Directed 6-language alignment mixer & indexed shard writer (P2.04 / P2.07).

Provides:
  - `valid_edges(texts, task, validated_pairs)`
  - `choose_edge(texts, valid_edges_list, target, delivered, rng, ...)`
  - `rotate_interleaved_order(langs_available, rng)`
  - `render_pair(src_lang, tgt_lang, src_text, tgt_text, task, marked=True)`
  - `check_numbers_preserved(src_text, tgt_text)`
  - `write_indexed_shard(records, out_text_path, out_index_path, tokenizer=None)`
  - `read_indexed_record(text_path, entry)`
"""

from __future__ import annotations

import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Optional

from llm_data_pipeline.common.clkt_schema import (
    ALL_30_DIRECTIONS,
    CANONICAL_LANG_TAGS,
    DOC_SEP,
    LANG_SET,
    LANGS,
    SCHEMA_VERSION,
    TRANSLATE_TAG,
    normalize_lang,
    normalize_text_nfc,
    stable_sha256,
)

_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def extract_canonical_numbers(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKC", text or "").translate(_AR_DIGITS)
    norm = re.sub(r"(\d),(\d{3})\b", r"\1\2", norm)
    return _NUM_RE.findall(norm)


def check_numbers_preserved(src_text: str, tgt_text: str) -> bool:
    """Return True if all numeric tokens in src and tgt match as multisets (P2.03)."""
    a = sorted(extract_canonical_numbers(src_text))
    b = sorted(extract_canonical_numbers(tgt_text))
    return a == b


def valid_edges(
    texts: dict[str, str],
    task: str,
    validated_pairs: Optional[Iterable[tuple[str, str]]] = None,
) -> list[tuple[str, str]]:
    """Return directed (src, tgt) edges permitted for `task` given available `texts`.

    Critical invariant (P2.04):
      For `task == 'parallel'`, ONLY explicitly validated edges are allowed. Never infer
      a transitive parallel edge (e.g. JA->AR because both align to EN).
    """
    avail = {
        normalize_lang(k): v for k, v in (texts or {}).items()
        if normalize_lang(k) in LANG_SET and str(v or "").strip()
    }
    t = (task or "").strip().lower()
    if t == "parallel":
        if validated_pairs is None:
            return []
        edges = []
        for a, b in validated_pairs:
            na, nb = normalize_lang(a), normalize_lang(b)
            if na != nb and na in avail and nb in avail:
                edges.append((na, nb))
        return sorted(set(edges))

    # Comparable, anchor, qa: any distinct pair present in `texts` (optionally restricted by validated_pairs)
    if validated_pairs is not None:
        return sorted({
            (normalize_lang(a), normalize_lang(b))
            for a, b in validated_pairs
            if normalize_lang(a) != normalize_lang(b)
            and normalize_lang(a) in avail
            and normalize_lang(b) in avail
        })
    return sorted((a, b) for a in avail for b in avail if a != b)


def choose_edge(
    texts: dict[str, str],
    valid_edges_list: Iterable[tuple[str, str]],
    target: dict[tuple[str, str], int],
    delivered: dict[tuple[str, str], int],
    rng: random.Random,
    group_id: Optional[str] = None,
    group_counts: Optional[dict[str, int]] = None,
    max_group_repeats: Optional[int] = None,
) -> Optional[tuple[str, str]]:
    """Select one directed edge (src, tgt) minimizing quota fill ratio delivered/target.

    Returns None when no valid edge has remaining quota or when group_id reached repeat cap.
    """
    if group_id is not None and group_counts is not None and max_group_repeats is not None:
        if group_counts.get(group_id, 0) >= max_group_repeats:
            return None

    edges = sorted(
        (a, b)
        for a, b in set(valid_edges_list)
        if a != b
        and texts.get(a)
        and texts.get(b)
        and target.get((a, b), 0) > delivered.get((a, b), 0)
    )
    if not edges:
        return None
    rng.shuffle(edges)
    return min(edges, key=lambda e: delivered.get(e, 0) / target[e])


def rotate_interleaved_order(
    langs_available: Iterable[str],
    rng: random.Random,
    opening_counts: Optional[dict[str, int]] = None,
) -> list[str]:
    """Deterministically rotate opening language (least-used first) and shuffle remaining languages."""
    avail = sorted({normalize_lang(lg) for lg in langs_available if normalize_lang(lg) in LANG_SET})
    if len(avail) <= 1:
        return avail
    if opening_counts is not None:
        min_c = min(opening_counts.get(lg, 0) for lg in avail)
        cands = [lg for lg in avail if opening_counts.get(lg, 0) == min_c]
        rng.shuffle(cands)
        first = cands[0]
        opening_counts[first] = opening_counts.get(first, 0) + 1
    else:
        rng.shuffle(avail)
        first = avail[0]
    rest = [lg for lg in avail if lg != first]
    rng.shuffle(rest)
    return [first] + rest


def render_pair(
    src_lang: str,
    tgt_lang: str,
    src_text: str,
    tgt_text: str,
    task: str = "parallel",
    marked: bool = True,
) -> tuple[str, int]:
    """Render one directed source->target document using canonical 6-language tags.

    Returns `(rendered_text, target_byte_offset_utf8)`.
    Never emits `<|translate|>` on `comparable` or `anchor` tasks!
    """
    sl = normalize_lang(src_lang)
    tl = normalize_lang(tgt_lang)
    if sl not in LANG_SET or tl not in LANG_SET or sl == tl:
        raise ValueError(f"invalid directed pair: {src_lang} -> {tgt_lang}")

    s_tag = CANONICAL_LANG_TAGS[sl]
    t_tag = CANONICAL_LANG_TAGS[tl]
    s_body = str(src_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    t_body = str(tgt_text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not s_body or not t_body:
        raise ValueError("empty source or target text")

    t = (task or "parallel").strip().lower()
    if t == "parallel":
        if marked:
            prefix = f"{s_tag}\n{s_body}\n{TRANSLATE_TAG}{t_tag}\n"
            text = prefix + t_body
        else:
            prefix = f"{s_tag} {s_body}\n{t_tag} "
            text = prefix + t_body
    elif t == "comparable":
        # Strictly NO <|translate|> tag for comparable (non-translation) topic-linked documents
        prefix = f"{s_tag} [COMPARABLE]\n{s_body}\n{t_tag} [COMPARABLE]\n"
        text = prefix + t_body
    elif t == "anchor":
        prefix = f"{s_tag} {s_body} = {t_tag} "
        text = prefix + t_body
    elif t == "qa":
        prefix = f"{s_tag}\n{s_body}\n{t_tag}\n"
        text = prefix + t_body
    else:
        prefix = f"{s_tag}\n{s_body}\n{t_tag}\n"
        text = prefix + t_body

    target_byte_offset = len(prefix.encode("utf-8"))
    return text, target_byte_offset


def render_interleaved(
    texts: dict[str, str],
    lang_order: list[str],
    task: str = "interleaved",
) -> str:
    """Render multi-language interleaved block without false <|translate|> tags."""
    parts = []
    for lg in lang_order:
        body = str(texts.get(lg, "")).replace("\r\n", "\n").replace("\r", "\n").strip()
        if not body:
            continue
        parts.append(f"{CANONICAL_LANG_TAGS[lg]}\n{body}")
    return "\n\n".join(parts)


def check_split_integrity(records: Iterable[dict[str, Any]]) -> list[str]:
    """Detect reversed-direction or same-group leakage across splits (e.g. train vs test)."""
    group_splits: dict[str, set[str]] = {}
    errors: list[str] = []
    for rec in records:
        gid = str(rec.get("group_id", "")).strip()
        sp = str(rec.get("split", "train")).strip().lower()
        if not gid:
            errors.append(f"missing_group_id:{rec.get('record_id', '')}")
            continue
        s = group_splits.setdefault(gid, set())
        s.add(sp)
    for gid, sps in sorted(group_splits.items()):
        if len(sps) > 1:
            errors.append(f"cross_split_group_leak:{gid}:{sorted(sps)}")
    return errors


def write_indexed_shard(
    records: Iterable[dict[str, Any]],
    out_text_path: Path,
    out_index_path: Path,
    tokenizer=None,
) -> dict[str, Any]:
    """Write normalized UTF-8 shard (.txt) and companion index (.idx.jsonl) outside corpus_root (P2.07).

    Each index row records exact UTF-8 byte_offset, byte_length, target_byte_offset, checksum,
    direction, task, domain, group_id, record_id, split, and token_count.
    """
    out_text_path.parent.mkdir(parents=True, exist_ok=True)
    out_index_path.parent.mkdir(parents=True, exist_ok=True)

    # Reject writing index inside same directory as corpus text when caller didn't separate them?
    # Note: callers place index in e.g. data/clkt/indexes/...; we record relative/abs text path.
    sep_bytes = (f"\n{DOC_SEP}\n").encode("utf-8")
    written = 0
    total_bytes = 0
    total_tokens = 0
    by_dir: dict[str, int] = {}

    with out_text_path.open("wb") as tfh, out_index_path.open("w", encoding="utf-8") as ifh:
        offset = 0
        for rec in records:
            raw_text = str(rec.get("text", ""))
            norm_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not norm_text:
                continue
            # Ensure DOC_SEP never appears inside a single record payload
            if DOC_SEP in norm_text:
                norm_text = norm_text.replace(DOC_SEP, "")
            rec_bytes = norm_text.encode("utf-8")
            rec_len = len(rec_bytes)
            checksum = stable_sha256(rec_bytes)

            if tokenizer is not None:
                tok_count = len(tokenizer.encode(norm_text, add_bos=True, add_eos=True))
                tok_mode = "tokenizer"
            else:
                tok_count = int(rec.get("token_count") or max(1, round(rec_len / 3.5)))
                tok_mode = "provided_or_est"

            tgt_off = int(rec.get("target_byte_offset", 0))
            if tgt_off < 0 or tgt_off > rec_len:
                tgt_off = 0

            tfh.write(rec_bytes)
            tfh.write(sep_bytes)

            src_lang = normalize_lang(rec.get("src_lang"))
            tgt_raw = rec.get("tgt_lang")
            tgt_lang = normalize_lang(tgt_raw) if tgt_raw else None
            idx_row = {
                "schema_version": SCHEMA_VERSION,
                "record_id": str(rec.get("record_id") or f"rec:{checksum[:16]}"),
                "group_id": str(rec.get("group_id") or f"grp:{checksum[:16]}"),
                "source_id": str(rec.get("source_id") or "unknown"),
                "domain": str(rec.get("domain") or "alignment"),
                "task": str(rec.get("task") or "parallel"),
                "split": str(rec.get("split") or "train"),
                "fact_id": str(rec.get("fact_id") or ""),
                "src_lang": src_lang,
                "tgt_lang": tgt_lang,
                "byte_offset": offset,
                "byte_length": rec_len,
                "target_byte_offset": tgt_off,
                "token_count": tok_count,
                "token_mode": tok_mode,
                "checksum": checksum,
            }
            ifh.write(json.dumps(idx_row, ensure_ascii=False, sort_keys=True) + "\n")
            offset += rec_len + len(sep_bytes)
            written += 1
            total_bytes = offset
            total_tokens += tok_count
            dkey = f"{src_lang}->{tgt_lang}" if tgt_lang else f"{src_lang}->mono"
            by_dir[dkey] = by_dir.get(dkey, 0) + 1

    return {
        "text_path": str(out_text_path),
        "index_path": str(out_index_path),
        "records": written,
        "bytes": total_bytes,
        "tokens": total_tokens,
        "by_direction": by_dir,
    }


def read_indexed_record(text_path: Path, entry: dict[str, Any]) -> str:
    """Seek exact UTF-8 slice from shard and verify SHA-256 checksum (P2.07)."""
    off = int(entry["byte_offset"])
    length = int(entry["byte_length"])
    if off < 0 or length <= 0:
        raise ValueError(f"invalid byte range offset={off} length={length}")
    fsize = text_path.stat().st_size
    if off + length > fsize:
        raise ValueError(f"out-of-bounds offset={off} length={length} file_size={fsize}")
    with text_path.open("rb") as fh:
        fh.seek(off)
        data = fh.read(length)
    if len(data) != length:
        raise ValueError(f"truncated read: got {len(data)}/{length} bytes")
    got_hash = stable_sha256(data)
    if entry.get("checksum") and got_hash != entry["checksum"]:
        raise ValueError(f"checksum mismatch for {entry.get('record_id')}: {got_hash} != {entry['checksum']}")
    return data.decode("utf-8")


def compute_direction_deficits(
    target: dict[tuple[str, str], int],
    delivered: dict[tuple[str, str], int],
) -> dict[str, dict[str, int]]:
    out = {}
    for a, b in ALL_30_DIRECTIONS:
        t = int(target.get((a, b), 0))
        d = int(delivered.get((a, b), 0))
        out[f"{a}->{b}"] = {"target": t, "delivered": d, "deficit": max(0, t - d)}
    return out
