#!/usr/bin/env python3
"""inspect_clkt.py — Deterministic 5D CLKT corpus inventory (P0.02).

Streaming pipeline:
    iter_records() -> classify_relation() -> aggregate()

Features:
  - Streams .txt (<|endoftext|>-delimited or line-delimited), .jsonl, and .tsv files while
    preserving exact UTF-8 byte offsets.
  - Detects duplicate record_id, duplicate content_hash, and tracks group_id counts.
  - Strictly distinguishes explicit labels vs inferred predictions vs unknown; NEVER guesses
    source->target direction from the folder name 'mixed'.
  - Distinguishes unknown from zero in inventory outputs.
  - Writes deterministic:
      - inventory.json
      - directions.csv (all 30 directed pairs + unknown row)
      - quarantine.jsonl
    with invariant: accepted + quarantined == total_input.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    CANONICAL_LANG_TAGS,
    CONTEXT_BUCKETS,
    DOC_SEP,
    LANG_SET,
    LANGS,
    LEGACY_TAG_ALIASES,
    SCHEMA_VERSION,
    TAG_TO_LANG,
    TRANSLATE_TAG,
    length_bucket,
    make_record_id,
    map_domain_to_budget,
    normalize_lang,
    normalize_text_nfc,
    stable_sha256,
)

# Exact tag regex matching canonical tags + legacy forms
_ALL_TAGS = sorted(set(TAG_TO_LANG.keys()) | set(LEGACY_TAG_ALIASES.keys()), key=len, reverse=True)
_TAG_RE = re.compile("|".join(re.escape(t) for t in _ALL_TAGS))

# Approximate bytes/token when running without BPE tokenizer (always flagged explicitly)
_BPT_EST = {
    "en": 3.643, "id": 4.168, "zh": 2.849, "ja": 3.752,
    "ko": 3.426, "ar": 3.244, "code": 3.040, "multi": 3.500, "unknown": 3.500,
}

_EN_STOPS = frozenset(("the", "and", "of", "to", "in", "is", "for", "that", "with", "this", "from"))
_ID_STOPS = frozenset(("yang", "dan", "di", "dari", "untuk", "dengan", "pada", "adalah", "ini", "tidak"))
_WORD_RE = re.compile(r"[a-z]{2,12}")


def _tag_to_lang(tag: str) -> str:
    if tag in TAG_TO_LANG:
        return TAG_TO_LANG[tag]
    return LEGACY_TAG_ALIASES.get(tag, "unknown")


def _infer_lang_from_text(text: str) -> str:
    sample = text[:2000]
    ja = ko = han = ar = lat = 0
    for ch in sample:
        o = ord(ch)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1
        elif 0x3040 <= o <= 0x30FF:
            ja += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1
    tot = ja + ko + han + ar + lat
    if tot < 6:
        return "unknown"
    if (ja + han) * 4 >= tot and ja * 12 >= tot:
        return "ja"
    if ko * 4 >= tot:
        return "ko"
    if han * 3 >= tot and ja * 20 < tot:
        return "zh"
    if ar * 3 >= tot:
        return "ar"
    if lat * 2 >= tot:
        words = _WORD_RE.findall(sample.lower())
        en_h = sum(1 for w in words if w in _EN_STOPS)
        id_h = sum(1 for w in words if w in _ID_STOPS)
        if id_h >= 2 and id_h > en_h:
            return "id"
        if en_h >= 2:
            return "en"
        if id_h == 1 and en_h == 0:
            return "id"
        if en_h == 1 and id_h == 0:
            return "en"
    return "unknown"


def _infer_domain(text: str, rel_path: str) -> tuple[str, str]:
    """Return (domain, label_origin)."""
    lp = rel_path.replace("\\", "/").lower()
    parts = [p for p in lp.split("/") if p]
    if "code" in parts or "code_" in lp:
        return "code", "inferred"
    if "math" in parts or "math_" in lp:
        return "math", "inferred"
    if "science" in parts or "science_" in lp:
        return "science", "inferred"
    if "cybersec" in lp or "security" in lp:
        return "cybersec", "inferred"
    if "wiki" in lp:
        return "wiki", "inferred"
    if "books" in lp:
        return "books", "inferred"
    if "mixed" in parts or "bridges" in lp or "parallel" in lp:
        return "alignment", "inferred"
    return "general", "inferred"


def _iter_txt_file(fp: Path, rel_path: str) -> Iterator[dict[str, Any]]:
    raw = fp.read_bytes()
    sep_bytes = DOC_SEP.encode("utf-8")
    if sep_bytes in raw:
        pos = 0
        idx = 0
        n = len(raw)
        while pos <= n:
            nxt = raw.find(sep_bytes, pos)
            end = n if nxt < 0 else nxt
            chunk = raw[pos:end]
            text = chunk.decode("utf-8", errors="replace").strip()
            if text:
                yield {
                    "format": "txt_doc",
                    "file": rel_path,
                    "index": idx,
                    "byte_offset": pos,
                    "byte_length": end - pos,
                    "text": text,
                    "explicit": {},
                }
                idx += 1
            if nxt < 0:
                break
            pos = nxt + len(sep_bytes)
    else:
        offset = 0
        idx = 0
        for line_bytes in raw.splitlines(keepends=True):
            text = line_bytes.decode("utf-8", errors="replace").strip()
            if text:
                yield {
                    "format": "txt_line",
                    "file": rel_path,
                    "index": idx,
                    "byte_offset": offset,
                    "byte_length": len(line_bytes),
                    "text": text,
                    "explicit": {},
                }
                idx += 1
            offset += len(line_bytes)


def _iter_jsonl_file(fp: Path, rel_path: str) -> Iterator[dict[str, Any]]:
    offset = 0
    idx = 0
    with fp.open("rb") as fh:
        for line_bytes in fh:
            stripped = line_bytes.strip()
            if not stripped:
                offset += len(line_bytes)
                continue
            try:
                obj = json.loads(stripped.decode("utf-8"))
                if not isinstance(obj, dict):
                    raise ValueError("json_row_not_object")
                text = str(obj.get("text", "") or obj.get("statement", ""))
                if not text and isinstance(obj.get("texts"), dict):
                    text = " ".join(str(v) for v in obj["texts"].values() if v)
                yield {
                    "format": "jsonl",
                    "file": rel_path,
                    "index": idx,
                    "byte_offset": offset,
                    "byte_length": len(line_bytes),
                    "text": text,
                    "explicit": obj,
                }
            except Exception as e:
                yield {
                    "format": "jsonl_invalid",
                    "file": rel_path,
                    "index": idx,
                    "byte_offset": offset,
                    "byte_length": len(line_bytes),
                    "text": "",
                    "explicit": {},
                    "parse_error": str(e),
                }
            idx += 1
            offset += len(line_bytes)


def iter_records(corpus_root: Path) -> Iterator[dict[str, Any]]:
    """Stream all supported corpus files deterministically in sorted path order."""
    if corpus_root.is_file():
        files = [corpus_root]
        base = corpus_root.parent
    else:
        files = sorted(
            p for p in corpus_root.rglob("*")
            if p.is_file() and p.suffix.lower() in (".txt", ".jsonl")
        )
        base = corpus_root

    for fp in files:
        rel = str(fp.relative_to(base)).replace("\\", "/")
        if fp.suffix.lower() == ".jsonl":
            yield from _iter_jsonl_file(fp, rel)
        else:
            yield from _iter_txt_file(fp, rel)


def classify_relation(raw_rec: dict[str, Any], tokenizer=None) -> dict[str, Any]:
    """Classify one streamed record, preserving explicit vs inferred provenance."""
    rel_path = raw_rec["file"]
    text = raw_rec.get("text", "")
    explicit = raw_rec.get("explicit") or {}

    if raw_rec.get("parse_error"):
        return {
            "status": "quarantine",
            "reason": f"parse_error:{raw_rec['parse_error']}",
            "file": rel_path,
            "byte_offset": raw_rec["byte_offset"],
            "byte_length": raw_rec["byte_length"],
            "record_id": "",
        }

    if not text.strip():
        return {
            "status": "quarantine",
            "reason": "empty_text",
            "file": rel_path,
            "byte_offset": raw_rec["byte_offset"],
            "byte_length": raw_rec["byte_length"],
            "record_id": str(explicit.get("record_id", "")),
        }

    content_hash = stable_sha256(normalize_text_nfc(text))
    label_origin = "unknown"
    src_lang = "unknown"
    tgt_lang: Optional[str] = None
    task = "unknown"
    domain = "unknown"
    source_id = str(explicit.get("source_id", "")).strip()
    group_id = str(explicit.get("group_id", "")).strip()

    # 1) Explicit metadata from JSONL takes strict precedence
    if explicit:
        if explicit.get("src_lang"):
            src_lang = normalize_lang(explicit.get("src_lang"))
            label_origin = "explicit"
        if explicit.get("tgt_lang"):
            tgt_lang = normalize_lang(explicit.get("tgt_lang"))
            label_origin = "explicit"
        if explicit.get("task"):
            task = str(explicit.get("task")).strip().lower()
            label_origin = "explicit"
        if explicit.get("domain"):
            domain = str(explicit.get("domain")).strip().lower()

    # 2) Explicit in-text alignment markers (<|translate|> + language tags)
    if src_lang == "unknown" or (task == "unknown" and TRANSLATE_TAG in text):
        if TRANSLATE_TAG in text:
            left, right = text.split(TRANSLATE_TAG, 1)
            l_tags = _TAG_RE.findall(left)
            r_tags = _TAG_RE.findall(right)
            l_lang = _tag_to_lang(l_tags[0]) if l_tags else _infer_lang_from_text(left)
            r_lang = _tag_to_lang(r_tags[0]) if r_tags else _infer_lang_from_text(right)
            src_lang = l_lang
            tgt_lang = r_lang if r_lang != "unknown" else None
            task = "parallel" if (l_tags and r_tags) else "comparable"
            label_origin = "explicit" if (l_tags and r_tags) else "inferred"
        else:
            tags = _TAG_RE.findall(text)
            uniq_langs = []
            for t in tags:
                lg = _tag_to_lang(t)
                if lg in LANG_SET and lg not in uniq_langs:
                    uniq_langs.append(lg)
            if len(uniq_langs) >= 2:
                src_lang = uniq_langs[0]
                tgt_lang = uniq_langs[1]
                task = "interleaved" if len(uniq_langs) > 2 else "comparable"
                label_origin = "explicit"
            elif len(uniq_langs) == 1:
                src_lang = uniq_langs[0]
                task = "monolingual"
                label_origin = "explicit"

    # 3) Fallback inference (never guess direction from 'mixed' folder name!)
    folder_parts = [p.lower() for p in rel_path.replace("\\", "/").split("/")[:-1]]
    in_mixed_folder = "mixed" in folder_parts
    if src_lang == "unknown":
        if in_mixed_folder:
            # Explicitly keep direction unknown instead of guessing from folder name
            inferred = _infer_lang_from_text(text)
            src_lang = inferred
            tgt_lang = None
            task = "unknown"
            label_origin = "unknown"
        else:
            inferred = _infer_lang_from_text(text)
            if inferred != "unknown":
                src_lang = inferred
                task = "monolingual" if task == "unknown" else task
                label_origin = "inferred"
            else:
                # Check explicit monolingual folder name (never mixed)
                for fp_part in folder_parts:
                    cand = normalize_lang(fp_part)
                    if cand in LANG_SET or cand == "code":
                        src_lang = cand
                        task = "monolingual" if task == "unknown" else task
                        label_origin = "inferred"
                        break

    if domain == "unknown":
        domain, _ = _infer_domain(text, rel_path)
    if task == "unknown" and not in_mixed_folder and src_lang != "unknown":
        task = "monolingual"

    if not group_id:
        group_id = f"doc:{content_hash[:16]}"
    record_id = str(explicit.get("record_id", "")).strip() or make_record_id(
        group_id=group_id,
        task=task,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
        content_hash=content_hash,
        variant=f"{rel_path}:{raw_rec['byte_offset']}",
    )

    if tokenizer is not None:
        token_count = len(tokenizer.encode(text, add_bos=False, add_eos=False))
        token_mode = "tokenizer"
    else:
        bpt = _BPT_EST.get(src_lang, 3.5)
        token_count = max(1, int(round(len(text.encode("utf-8")) / bpt)))
        token_mode = "byte_estimate"

    # Quarantine unidentifiable records if strictly required? No: if src_lang == unknown
    # AND in_mixed_folder without explicit source/target, record in quarantine when strict_source
    return {
        "status": "accepted",
        "record_id": record_id,
        "group_id": group_id,
        "source_id": source_id or "unknown",
        "file": rel_path,
        "byte_offset": raw_rec["byte_offset"],
        "byte_length": raw_rec["byte_length"],
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "domain": domain,
        "budget_group": map_domain_to_budget(domain),
        "task": task,
        "label_origin": label_origin,
        "token_count": token_count,
        "token_mode": token_mode,
        "length_bucket": length_bucket(token_count),
        "content_hash": content_hash,
    }


def aggregate(
    corpus_root: Path,
    out_dir: Path,
    vocab_dir: Optional[Path] = None,
    strict_unknown_quarantine: bool = False,
) -> dict[str, Any]:
    """Run full streaming pipeline and emit inventory.json, directions.csv, quarantine.jsonl."""
    tokenizer = None
    token_mode = "byte_estimate"
    if vocab_dir is not None and (vocab_dir / "vocab.txt").is_file():
        from bpe_reference import BPEReference
        tokenizer = BPEReference(vocab_dir)
        token_mode = "tokenizer"

    out_dir.mkdir(parents=True, exist_ok=True)
    quarantine_path = out_dir / "quarantine.jsonl"

    total_input = 0
    accepted = 0
    quarantined = 0
    dup_record_ids = 0
    dup_content_hashes = 0
    unidentified_source_records = 0

    seen_record_ids: set[str] = set()
    seen_hashes: set[str] = set()
    group_counts: Counter[str] = Counter()

    by_lang: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "unique_tokens": 0, "exposed_tokens": 0})
    by_domain: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "unique_tokens": 0, "exposed_tokens": 0})
    by_budget_group: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "unique_tokens": 0, "exposed_tokens": 0})
    by_task: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "unique_tokens": 0, "exposed_tokens": 0})
    by_bucket: dict[str, dict[str, int]] = defaultdict(lambda: {"records": 0, "unique_tokens": 0, "exposed_tokens": 0})
    by_origin: Counter[str] = Counter()

    # Initialize all 30 directed pairs + unknown row explicitly
    dir_stats: dict[tuple[str, str], dict[str, int]] = {
        pair: {
            "records": 0, "unique_records": 0, "unique_tokens": 0,
            "exposed_tokens": 0, "explicit_records": 0, "inferred_records": 0,
        }
        for pair in ALL_30_DIRECTIONS
    }
    unknown_dir = {
        "records": 0, "unique_records": 0, "unique_tokens": 0,
        "exposed_tokens": 0, "explicit_records": 0, "inferred_records": 0,
    }

    total_exposed_tokens = 0
    total_unique_tokens = 0

    with quarantine_path.open("w", encoding="utf-8") as qfh:
        for raw_rec in iter_records(corpus_root):
            total_input += 1
            rec = classify_relation(raw_rec, tokenizer=tokenizer)

            if rec["status"] != "accepted":
                quarantined += 1
                qfh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                continue

            if rec["record_id"] in seen_record_ids:
                dup_record_ids += 1
                quarantined += 1
                q_row = {
                    "status": "quarantine",
                    "reason": "duplicate_record_id",
                    "record_id": rec["record_id"],
                    "file": rec["file"],
                    "byte_offset": rec["byte_offset"],
                    "byte_length": rec["byte_length"],
                }
                qfh.write(json.dumps(q_row, ensure_ascii=False, sort_keys=True) + "\n")
                continue

            if strict_unknown_quarantine and rec["src_lang"] == "unknown":
                quarantined += 1
                q_row = {
                    "status": "quarantine",
                    "reason": "unknown_src_lang",
                    "record_id": rec["record_id"],
                    "file": rec["file"],
                    "byte_offset": rec["byte_offset"],
                    "byte_length": rec["byte_length"],
                }
                qfh.write(json.dumps(q_row, ensure_ascii=False, sort_keys=True) + "\n")
                continue

            seen_record_ids.add(rec["record_id"])
            is_unique_content = rec["content_hash"] not in seen_hashes
            if is_unique_content:
                seen_hashes.add(rec["content_hash"])
            else:
                dup_content_hashes += 1

            accepted += 1
            group_counts[rec["group_id"]] += 1
            if rec["source_id"] == "unknown":
                unidentified_source_records += 1

            toks = rec["token_count"]
            uniq_toks = toks if is_unique_content else 0
            total_exposed_tokens += toks
            total_unique_tokens += uniq_toks

            for tbl, key in (
                (by_lang, rec["src_lang"]),
                (by_domain, rec["domain"]),
                (by_budget_group, rec["budget_group"]),
                (by_task, rec["task"]),
                (by_bucket, rec["length_bucket"]),
            ):
                tbl[key]["records"] += 1
                tbl[key]["exposed_tokens"] += toks
                tbl[key]["unique_tokens"] += uniq_toks

            by_origin[rec["label_origin"]] += 1

            # Directed pairs (only when explicit or inferred pair src -> tgt with src != tgt)
            src, tgt = rec["src_lang"], rec["tgt_lang"]
            if tgt is not None:
                pair = (src, tgt)
                target_bucket = dir_stats.get(pair, unknown_dir)
                target_bucket["records"] += 1
                if is_unique_content:
                    target_bucket["unique_records"] += 1
                target_bucket["unique_tokens"] += uniq_toks
                target_bucket["exposed_tokens"] += toks
                if rec["label_origin"] == "explicit":
                    target_bucket["explicit_records"] += 1
                elif rec["label_origin"] == "inferred":
                    target_bucket["inferred_records"] += 1
            elif rec["task"] in ("unknown", "parallel", "comparable", "anchor", "interleaved", "qa"):
                unknown_dir["records"] += 1
                if is_unique_content:
                    unknown_dir["unique_records"] += 1
                unknown_dir["unique_tokens"] += uniq_toks
                unknown_dir["exposed_tokens"] += toks

    assert accepted + quarantined == total_input, (
        f"accounting mismatch: {accepted} + {quarantined} != {total_input}"
    )

    # Write directions.csv
    directions_path = out_dir / "directions.csv"
    with directions_path.open("w", encoding="utf-8", newline="") as cfh:
        w = csv.writer(cfh)
        w.writerow([
            "src_lang", "tgt_lang", "records", "unique_records",
            "unique_tokens", "exposed_tokens", "explicit_records", "inferred_records",
        ])
        for a, b in ALL_30_DIRECTIONS:
            st = dir_stats[(a, b)]
            w.writerow([
                a, b, st["records"], st["unique_records"],
                st["unique_tokens"], st["exposed_tokens"],
                st["explicit_records"], st["inferred_records"],
            ])
        w.writerow([
            "unknown", "unknown", unknown_dir["records"], unknown_dir["unique_records"],
            unknown_dir["unique_tokens"], unknown_dir["exposed_tokens"],
            unknown_dir["explicit_records"], unknown_dir["inferred_records"],
        ])

    # Build deterministic inventory.json (keep unknown explicitly separate from zero)
    inventory = {
        "schema_version": SCHEMA_VERSION,
        "corpus_root": str(corpus_root),
        "token_mode": token_mode,
        "counts": {
            "total_input": total_input,
            "accepted": accepted,
            "quarantined": quarantined,
            "accounting_ok": (accepted + quarantined == total_input),
            "unique_groups": len(group_counts),
            "repeated_groups": sum(1 for c in group_counts.values() if c > 1),
            "duplicate_record_ids": dup_record_ids,
            "duplicate_content_hashes": dup_content_hashes,
            "unidentified_source_records": unidentified_source_records,
        },
        "tokens": {
            "unique_tokens": total_unique_tokens,
            "exposed_tokens": total_exposed_tokens,
            "unknown_lang_tokens": by_lang.get("unknown", {}).get("exposed_tokens", 0),
        },
        "label_origins": {k: by_origin.get(k, 0) for k in ("explicit", "inferred", "unknown")},
        "by_lang": {k: dict(by_lang[k]) for k in sorted(by_lang)},
        "by_domain": {k: dict(by_domain[k]) for k in sorted(by_domain)},
        "by_budget_group": {k: dict(by_budget_group[k]) for k in sorted(by_budget_group)},
        "by_task": {k: dict(by_task[k]) for k in sorted(by_task)},
        "by_length_bucket": {
            k: dict(by_bucket.get(k, {"records": 0, "unique_tokens": 0, "exposed_tokens": 0}))
            for k in ([b[0] for b in CONTEXT_BUCKETS] + [">128k", "unknown"])
        },
        "directions_summary": {
            "covered_of_30": sum(1 for p in ALL_30_DIRECTIONS if dir_stats[p]["records"] > 0),
            "empty_directions": [f"{a}->{b}" for a, b in ALL_30_DIRECTIONS if dir_stats[(a, b)]["records"] == 0],
            "unknown_direction_records": unknown_dir["records"],
        },
    }
    inv_path = out_dir / "inventory.json"
    inv_path.write_text(json.dumps(inventory, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return inventory


def main() -> int:
    ap = argparse.ArgumentParser(description="CLKT 5D corpus inventory & direction inspector (P0.02)")
    ap.add_argument("--corpus", required=True, help="Corpus directory or file (.txt / .jsonl)")
    ap.add_argument("--out", required=True, help="Output directory for inventory.json, directions.csv, quarantine.jsonl")
    ap.add_argument("--vocab_dir", default="", help="Optional vocab_dir (e.g. vocab_10) for exact BPE token counting")
    ap.add_argument("--strict_unknown_quarantine", action="store_true",
                    help="Quarantine records whose src_lang remains unknown")
    args = ap.parse_args()

    corpus_path = Path(args.corpus)
    if not corpus_path.is_absolute():
        corpus_path = ROOT / corpus_path
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    vocab_dir = None
    if args.vocab_dir:
        vd = Path(args.vocab_dir)
        vocab_dir = vd if vd.is_absolute() else (ROOT / vd)

    inv = aggregate(
        corpus_root=corpus_path,
        out_dir=out_dir,
        vocab_dir=vocab_dir,
        strict_unknown_quarantine=args.strict_unknown_quarantine,
    )
    c = inv["counts"]
    d = inv["directions_summary"]
    print(
        f"[inspect_clkt] input={c['total_input']} accepted={c['accepted']} "
        f"quarantined={c['quarantined']} unique_toks={inv['tokens']['unique_tokens']} "
        f"exposed_toks={inv['tokens']['exposed_tokens']} ({inv['token_mode']}) "
        f"directions={d['covered_of_30']}/30 unknown_dir={d['unknown_direction_records']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
