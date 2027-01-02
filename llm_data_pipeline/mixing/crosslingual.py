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
            # Stop prefix before the leading space of target so BPE 'Ġ'+target stays token-stable
            prefix = f"{s_tag} {s_body}\n{t_tag}"
            text = f"{prefix} {t_body}"
    elif t == "comparable":
        # Strictly NO <|translate|> tag for comparable (non-translation) topic-linked documents
        prefix = f"{s_tag} [COMPARABLE]\n{s_body}\n{t_tag} [COMPARABLE]\n"
        text = prefix + t_body
    elif t == "anchor":
        # Stop prefix before the leading space of target so BPE 'Ġ'+target stays token-stable
        prefix = f"{s_tag} {s_body} = {t_tag}"
        text = f"{prefix} {t_body}"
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


# Empirically calibrated UTF-8 bytes per vocab_10 token (matches build_128k_longctx_corpus.py)
_VOCAB10_BPT: dict[str, float] = {
    "en": 3.50,
    "id": 4.19,
    "ja": 3.73,
    "ko": 3.41,
    "zh": 2.88,
    "ar": 3.25,
}
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?。！？؟])\s+|(?<=[。！？])")


def _count_tokens(text: str, lang: str, tokenizer=None) -> int:
    if not text:
        return 0
    if tokenizer is not None:
        return len(tokenizer.encode(text, add_bos=False, add_eos=False))
    bpt = _VOCAB10_BPT.get(normalize_lang(lang), 3.40)
    return max(1, int(round(len(text.encode("utf-8")) / bpt)))


def crossic_pt_phase_spec(seq_len: int, swa_window: int = 2048) -> dict[str, int]:
    """Return SWA-aware CrossIC-PT interleaving parameters for each 4K..128K phase.

    Guarantees `chunk_tokens <= swa_window // 2` so every adjacent cross-lingual pair
    fits cleanly inside all Sliding Window Attention layers (3 of 4 layers in config_1b_128k.json).
    """
    half_swa = max(128, swa_window // 2)
    if seq_len <= 4096:
        chunk = min(320, half_swa)
        return {"seq_len": seq_len, "max_langs": 2, "chunk_tokens": chunk, "max_total_tokens": min(3600, seq_len - 256)}
    if seq_len <= 8192:
        chunk = min(384, half_swa)
        return {"seq_len": seq_len, "max_langs": 3, "chunk_tokens": chunk, "max_total_tokens": min(7400, seq_len - 256)}
    if seq_len <= 16384:
        chunk = min(448, half_swa)
        return {"seq_len": seq_len, "max_langs": 6, "chunk_tokens": chunk, "max_total_tokens": min(15000, seq_len - 512)}
    if seq_len <= 32768:
        chunk = min(512, half_swa)
        return {"seq_len": seq_len, "max_langs": 6, "chunk_tokens": chunk, "max_total_tokens": min(30000, seq_len - 1024)}
    if seq_len <= 65536:
        chunk = min(768, half_swa)
        return {"seq_len": seq_len, "max_langs": 6, "chunk_tokens": chunk, "max_total_tokens": min(60000, seq_len - 2048)}
    chunk = min(1024, half_swa)
    return {"seq_len": seq_len, "max_langs": 6, "chunk_tokens": chunk, "max_total_tokens": min(120000, seq_len - 4096)}


def split_text_semantic_chunks(
    text: str,
    lang: str,
    chunk_tokens: int = 320,
    tokenizer=None,
) -> list[str]:
    """Split a document into semantic chunks <= `chunk_tokens` on paragraph/sentence boundaries.

    Never splits mid-word or mid-UTF8 codepoint; strips any accidental `<|translate|>` / `<|endoftext|>`.
    """
    clean = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    clean = clean.replace(TRANSLATE_TAG, " ").replace(DOC_SEP, "\n\n").strip()
    if not clean:
        return []
    if _count_tokens(clean, lang, tokenizer) <= chunk_tokens:
        return [clean]

    # Break into paragraphs first, then sentences if any paragraph exceeds chunk_tokens
    units: list[str] = []
    for para in [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]:
        if _count_tokens(para, lang, tokenizer) <= chunk_tokens:
            units.append(para)
        else:
            sents = [s.strip() for s in _SENT_SPLIT_RE.split(para) if s.strip()]
            for sent in sents:
                if _count_tokens(sent, lang, tokenizer) <= chunk_tokens:
                    units.append(sent)
                else:
                    # Graceful word/character fallback for extremely long single sentences (e.g. CJK without spaces or long URLs)
                    def _slice_oversize_token(tok_str: str) -> list[str]:
                        out_pieces: list[str] = []
                        step_chars = max(32, int(chunk_tokens * _VOCAB10_BPT.get(normalize_lang(lang), 3.0) * 0.55))
                        pos = 0
                        slen = len(tok_str)
                        while pos < slen:
                            end = min(slen, pos + step_chars)
                            piece = tok_str[pos:end].strip()
                            while len(piece) > 16 and _count_tokens(piece, lang, tokenizer) > chunk_tokens:
                                end = pos + max(16, (end - pos) * 2 // 3)
                                piece = tok_str[pos:end].strip()
                            if piece:
                                out_pieces.append(piece)
                            pos = max(pos + 1, end)
                        return out_pieces

                    words = sent.split(" ")
                    if len(words) > 1:
                        buf: list[str] = []
                        for w in words:
                            if _count_tokens(w, lang, tokenizer) > chunk_tokens:
                                if buf:
                                    units.append(" ".join(buf))
                                    buf = []
                                units.extend(_slice_oversize_token(w))
                                continue
                            cand = (" ".join(buf + [w])).strip()
                            if buf and _count_tokens(cand, lang, tokenizer) > chunk_tokens:
                                units.append(" ".join(buf))
                                buf = [w]
                            else:
                                buf.append(w)
                        if buf:
                            units.append(" ".join(buf))
                    else:
                        units.extend(_slice_oversize_token(sent))

    chunks: list[str] = []
    cur: list[str] = []
    for u in units:
        cand = ("\n\n".join(cur + [u])).strip()
        if cur and _count_tokens(cand, lang, tokenizer) > chunk_tokens:
            chunks.append("\n\n".join(cur))
            cur = [u]
        else:
            cur.append(u)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def render_crossic_pt_chunks(
    texts: dict[str, str],
    lang_order: list[str],
    chunk_tokens: int = 320,
    max_total_tokens: int = 3600,
    tokenizer=None,
    swa_window: int = 2048,
) -> tuple[str, dict[str, Any]]:
    """Render SWA-aware CrossIC-PT interleaved comparable chunks (0% <|translate|>).

    Round-robin interleaves semantic chunks of length <= `chunk_tokens` across `lang_order`:
      `<|lang_A|>\nA_chunk_0\n\n<|lang_B|>\nB_chunk_0\n\n<|lang_A|>\nA_chunk_1\n\n<|lang_B|>\nB_chunk_1...`

    Guarantees when a tokenizer is supplied:
      - Zero `<|translate|>` tags anywhere in the output.
      - Every adjacent cross-lingual tagged block pair, including separators, is measured
        with the real tokenizer and kept within `swa_window` (default 2,048 tokens).
      - The complete rendered document (including BOS/EOS framing) fits `max_total_tokens`.
      - Trailing content is never silently dropped: if the full chunk stream cannot fit,
        ValueError is raised instead of returning a partial record.
    """
    ordered_langs: list[str] = []
    for lg in lang_order:
        nlg = normalize_lang(lg)
        if nlg in LANG_SET and nlg not in ordered_langs and str(texts.get(nlg, "")).strip():
            ordered_langs.append(nlg)
    if len(ordered_langs) < 2:
        raise ValueError(f"CrossIC-PT requires >= 2 populated languages, got: {ordered_langs}")

    swa_limit = int(swa_window)
    cur_chunk = max(32, int(chunk_tokens))
    final = None
    for _attempt in range(32):
        chunks_by_lang: dict[str, list[str]] = {
            lg: split_text_semantic_chunks(texts[lg], lg, chunk_tokens=cur_chunk, tokenizer=tokenizer)
            for lg in ordered_langs
        }
        active_langs = [lg for lg in ordered_langs if chunks_by_lang.get(lg)]
        if len(active_langs) < 2:
            raise ValueError("CrossIC-PT requires >= 2 non-empty languages after chunking")

        max_rounds = max(len(chunks_by_lang[lg]) for lg in active_langs)
        emitted: list[tuple[str, str, int]] = []  # (lang, block_text, tok_count)
        for ridx in range(max_rounds):
            for lg in active_langs:
                if ridx >= len(chunks_by_lang[lg]):
                    continue
                block = f"{CANONICAL_LANG_TAGS[lg]}\n{chunks_by_lang[lg][ridx]}"
                emitted.append((lg, block, 0))

        rendered = "\n\n".join(b for _, b, _ in emitted)
        if tokenizer is not None:
            counts = [len(tokenizer.encode(b, add_bos=False, add_eos=False)) for _, b, _ in emitted]
            emitted = [(lg, b, c) for (lg, b, _), c in zip(emitted, counts)]
            total_toks = len(tokenizer.encode(rendered, add_bos=True, add_eos=True))
            max_adj_gap = 0
            for i in range(1, len(emitted)):
                if emitted[i][0] != emitted[i - 1][0]:
                    pair_text = emitted[i - 1][1] + "\n\n" + emitted[i][1]
                    span = len(tokenizer.encode(pair_text, add_bos=True, add_eos=True))
                    max_adj_gap = max(max_adj_gap, span)
        else:
            emitted = [
                (lg, b, _count_tokens(b, lg, tokenizer) + 2)
                for lg, b, _ in emitted
            ]
            total_toks = _count_tokens(rendered, emitted[0][0], tokenizer)
            max_adj_gap = 0
            for i in range(1, len(emitted)):
                if emitted[i][0] != emitted[i - 1][0]:
                    max_adj_gap = max(max_adj_gap, emitted[i - 1][2] + emitted[i][2])

        if max_adj_gap > swa_limit:
            nxt = max(32, int(cur_chunk * 0.8))
            if nxt >= cur_chunk:
                raise ValueError(
                    f"CrossIC-PT adjacent span {max_adj_gap} exceeds declared {swa_limit}-token limit"
                )
            cur_chunk = nxt
            continue
        if total_toks > max_total_tokens:
            raise ValueError(
                f"CrossIC-PT rendered document ({total_toks} tokens) exceeds max_total_tokens="
                f"{max_total_tokens}; refusing to drop trailing chunks"
            )
        final = (active_langs, emitted, rendered, total_toks, max_adj_gap)
        break

    if final is None:
        raise ValueError("CrossIC-PT could not fit adjacent span within declared SWA limit")
    active_langs, emitted, rendered, total_toks, max_adj_gap = final
    assert TRANSLATE_TAG not in rendered, "CrossIC-PT must never emit <|translate|>"

    # Compute target_byte_offset = start of the first non-opening language block
    first_lang = emitted[0][0]
    target_byte_offset = 0
    prefix_parts: list[str] = []
    for lg, b, _ in emitted:
        if lg != first_lang:
            target_byte_offset = len(("\n\n".join(prefix_parts) + "\n\n").encode("utf-8"))
            break
        prefix_parts.append(b)
    if target_byte_offset <= 0 or target_byte_offset >= len(rendered.encode("utf-8")):
        raise ValueError("CrossIC-PT failed to establish a valid target_byte_offset")
    try:
        prefix_text = rendered.encode("utf-8")[:target_byte_offset].decode("utf-8")
        target_text = rendered.encode("utf-8")[target_byte_offset:].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"CrossIC-PT target_byte_offset is not a UTF-8 boundary: {exc}") from exc
    if not target_text.strip():
        raise ValueError("CrossIC-PT target region is empty")
    if tokenizer is not None:
        full_ids = tokenizer.encode(rendered, add_bos=True, add_eos=True)
        split_ids = (
            tokenizer.encode(prefix_text, add_bos=True, add_eos=False)
            + tokenizer.encode(target_text, add_bos=False, add_eos=True)
        )
        if split_ids != full_ids:
            raise ValueError("CrossIC-PT target_byte_offset is not a token-stable boundary")

    max_chunk_tok = max(t for _, _, t in emitted)
    emitted_counts: dict[str, int] = {}
    emitted_blocks: list[tuple[str, str]] = []
    for lg, block, _ in emitted:
        emitted_counts[lg] = emitted_counts.get(lg, 0) + 1
        tag_prefix = CANONICAL_LANG_TAGS[lg] + "\n"
        body = block[len(tag_prefix):] if block.startswith(tag_prefix) else block
        emitted_blocks.append((lg, body))

    meta = {
        "lang_order": active_langs,
        "emitted_langs": list(dict.fromkeys(lg for lg, _, _ in emitted)),
        "emitted_blocks": emitted_blocks,
        "n_chunks": len(emitted),
        "chunks_by_lang": emitted_counts,
        "total_tokens": total_toks,
        "max_chunk_tokens": max_chunk_tok,
        "max_adjacent_cross_lang_span_tokens": max_adj_gap,
        "target_byte_offset": target_byte_offset,
        "has_translate_tag": False,
        "span_measurement": "tokenizer" if tokenizer is not None else "estimate",
        "effective_chunk_tokens": cur_chunk,
    }
    return rendered, meta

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

    with out_text_path.open("wb") as tfh, out_index_path.open("w", encoding="utf-8", newline="\n") as ifh:
        offset = 0
        seen_record_ids: set[str] = set()
        for rec in records:
            raw_text = str(rec.get("text", ""))
            norm_text = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
            if not norm_text:
                continue
            # Reject embedded document separators rather than silently altering the payload
            if DOC_SEP in norm_text:
                raise ValueError(f"embedded document separator in record {rec.get('record_id')}")
            rec_bytes = norm_text.encode("utf-8")
            rec_len = len(rec_bytes)
            checksum = stable_sha256(rec_bytes)
            rid = str(rec.get("record_id") or f"rec:{checksum[:16]}").strip()
            if not rid or rid in seen_record_ids:
                raise ValueError(f"missing or duplicate record_id '{rid}' in write_indexed_shard")
            seen_record_ids.add(rid)

            src_lang = normalize_lang(rec.get("src_lang"))
            tgt_raw = rec.get("tgt_lang")
            tgt_raw_str = str(tgt_raw).strip() if tgt_raw is not None else ""
            tgt_lang = normalize_lang(tgt_raw_str) if tgt_raw_str else None

            if rec.get("target_byte_offset") is None:
                tgt_off = 0
            else:
                try:
                    tgt_off = int(rec.get("target_byte_offset"))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"invalid target_byte_offset for {rec.get('record_id')}: {rec.get('target_byte_offset')!r}") from exc
            if tgt_lang is not None:
                # P3-M2: Reject non-canonical raw_text != norm_text when caller supplied target_byte_offset > 0
                # (otherwise stripping CR or leading whitespace shifts target_byte_offset silently!).
                if tgt_off > 0 and raw_text != norm_text:
                    raise ValueError(
                        f"non-canonical text (leading/trailing whitespace or CR) incompatible with "
                        f"caller target_byte_offset={tgt_off} for {rec.get('record_id')}"
                    )
                if tgt_off <= 0 or tgt_off >= rec_len:
                    raise ValueError(
                        f"invalid target_byte_offset={tgt_off} for paired record {rec.get('record_id')} "
                        f"(byte_length={rec_len})"
                    )
                try:
                    prefix_text = rec_bytes[:tgt_off].decode("utf-8")
                    target_text = rec_bytes[tgt_off:].decode("utf-8")
                except UnicodeDecodeError as exc:
                    raise ValueError(
                        f"target_byte_offset={tgt_off} is not a UTF-8 boundary for {rec.get('record_id')}"
                    ) from exc
                if not target_text.strip():
                    raise ValueError(f"empty target text for paired record {rec.get('record_id')}")
            else:
                if tgt_off < 0 or tgt_off > rec_len:
                    raise ValueError(
                        f"invalid target_byte_offset={tgt_off} for record {rec.get('record_id')} "
                        f"(byte_length={rec_len})"
                    )

            if tokenizer is not None:
                full_ids = tokenizer.encode(norm_text, add_bos=True, add_eos=True)
                if tgt_lang is not None:
                    split_ids = (
                        tokenizer.encode(prefix_text, add_bos=True, add_eos=False)
                        + tokenizer.encode(target_text, add_bos=False, add_eos=True)
                    )
                    if split_ids != full_ids:
                        raise ValueError(
                            f"target_byte_offset={tgt_off} is not a token-stable boundary for {rec.get('record_id')}"
                        )
                tok_count = len(full_ids)
                tok_mode = "tokenizer"
            else:
                tok_count = int(rec.get("token_count") or max(1, round(rec_len / 3.5)))
                tok_mode = "provided_or_est"

            tfh.write(rec_bytes)
            tfh.write(sep_bytes)
            idx_row = {
                "schema_version": SCHEMA_VERSION,
                "record_id": rid,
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
