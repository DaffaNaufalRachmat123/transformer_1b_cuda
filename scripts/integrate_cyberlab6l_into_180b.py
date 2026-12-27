#!/usr/bin/env python3
r"""
integrate_cyberlab6l_into_180b.py — Convert CyberLab-6L (8 coding cases x 6 langs)
and Corpus6 Defensive JSONL (`train.jsonl` ONLY; `validation.jsonl` & `test.jsonl`
strictly held out into eval_data/cyberlab_6l_holdout/) into spotless V3-clean
PretrainDataset `.txt` shards across all 9 buckets for the Tier A 1.37B 180B budget.

Zero eval leakage · Zero NSFW/topic censorship · Zero stray tags · V3 whitespace hygiene!
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import clean_dedup_corpus_180b as c180

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

LANG_TO_BUCKET = {
    "en": ("english", "<|lang_en|>"),
    "ja": ("japanese", "<|lang_ja|>"),
    "id": ("indonesian", "<|lang_id|>"),
    "ko": ("korean", "<|lang_ko|>"),
    "ar": ("arabic", "<|lang_ar|>" if False else "[AR]"),
    "zh-Hans": ("chinese", "[ZH]"),
}


def clean_str(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n").replace("<|endoftext|>", "").replace("<|end|>", "")
    s = c180.RE_CTRL.sub("", s)
    lines = [ln.rstrip() for ln in s.splitlines()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def integrate_cyberlab_src(lab_dir: Path, out_root: Path) -> tuple[int, int]:
    """Convert CyberLab-6L 8 defensive programming cases (C/C++/Go/Rust/Python/YARA/Sigma) + 6-lang bridges."""
    sys.path.insert(0, str(lab_dir))
    import cases6

    rows = list(cases6.rows())
    by_item: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_item[r["item_id"]].append(r)

    # 1. Native C/C++/Go/Rust bounds-checking + YARA/Sigma lab code into code/
    code_p = out_root / "code" / "cyberlab6l_code_examples.txt"
    code_p.parent.mkdir(parents=True, exist_ok=True)
    code_docs: list[str] = []
    for rel in ("native/bounds.c", "native/bounds.cpp", "native/bounds.go", "native/bounds.rs", "demo.yar", "demo.yml"):
        fp = lab_dir / rel
        if fp.exists():
            body = clean_str(fp.read_text(encoding="utf-8", errors="replace"))
            code_docs.append(f"# [cyberlab_6l/defensive_lab] {rel}\n{body}")

    # Also emit each unique code case with its English defensive analysis
    for item_id, grp in sorted(by_item.items()):
        en_row = next((r for r in grp if r["language"] == "en"), grp[0])
        code = clean_str(en_row.get("code", ""))
        lang_p = en_row.get("code_language", "text")
        q = clean_str(en_row.get("question", ""))
        a = clean_str(en_row.get("answer", ""))
        if code:
            code_docs.append(
                f"# [cyberlab_6l/{en_row.get('task', 'security_lab')}] {item_id} ({lang_p})\n"
                f"```{lang_p}\n{code}\n```\n\nQ: {q}\nA: {a}"
            )

    code_txt = DOC_SEP.join(code_docs) + DOC_SEP
    code_p.write_text(code_txt, encoding="utf-8")

    # 2. 6-language aligned CyberLab-6L bridge into mixed/
    mix_p = out_root / "mixed" / "cyberlab6l_parallel_6lang.txt"
    mix_p.parent.mkdir(parents=True, exist_ok=True)
    mix_docs: list[str] = []
    for item_id, grp in sorted(by_item.items()):
        by_lg = {r["language"]: r for r in grp}
        en = by_lg.get("en")
        if not en:
            continue
        code = clean_str(en.get("code", ""))
        lang_p = en.get("code_language", "text")
        parts = [
            f"<|lang_en|>\n# [CyberLab-6L] {item_id}\n```{lang_p}\n{code}\n```\n"
            f"Q: {clean_str(en['question'])}\nA: {clean_str(en['answer'])}"
        ]
        for lg in ("ja", "id", "ko", "zh-Hans", "ar"):
            r = by_lg.get(lg)
            if r:
                _, tag = LANG_TO_BUCKET[lg]
                parts.append(f"<|translate|>{tag}\nQ: {clean_str(r['question'])}\nA: {clean_str(r['answer'])}")
        mix_docs.append("\n".join(parts))

    mix_txt = DOC_SEP.join(mix_docs) + DOC_SEP
    mix_p.write_text(mix_txt, encoding="utf-8")
    tot_b = len(code_txt.encode("utf-8")) + len(mix_txt.encode("utf-8"))
    print(f"  [CyberLab-6L] code={len(code_docs)} docs, mixed_6lang={len(mix_docs)} docs ({tot_b/1024:.1f} KiB)", flush=True)
    return tot_b, len(code_docs) + len(mix_docs)


def integrate_corpus6(corpus6_dir: Path, out_root: Path, holdout_dir: Path) -> tuple[int, int]:
    """
    Convert Corpus6 train.jsonl into clean per-language structured reference blocks
    + 6-language aligned OWASP ASVS 5.0.0 parallel bridges.
    Strictly isolate validation.jsonl & test.jsonl into holdout_dir (ZERO eval leakage!).
    """
    train_p = corpus6_dir / "train.jsonl"
    if not train_p.exists():
        raise FileNotFoundError(f"Missing {train_p}")

    # Copy holdout splits strictly to eval_data/cyberlab_6l_holdout/ (never mixed into train!)
    holdout_dir.mkdir(parents=True, exist_ok=True)
    for split in ("validation.jsonl", "test.jsonl", "report.json"):
        sp = corpus6_dir / split
        if sp.exists():
            shutil.copy2(sp, holdout_dir / split)
    print(f"  [HOLDOUT] Isolated validation.jsonl & test.jsonl -> {holdout_dir}", flush=True)

    # Stream train.jsonl into (bucket, source) blocks (~3,200 chars/doc) + collect ASVS 5.0 6-lang parallel items
    buckets_buf: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    buckets_len: dict[tuple[str, str], int] = collections.Counter()
    fhs: dict[str, object] = {}
    stats_docs = collections.Counter()
    stats_bytes = collections.Counter()
    asvs_items: dict[str, dict[str, tuple[str, str]]] = collections.defaultdict(dict)

    for lg, (bucket, _) in LANG_TO_BUCKET.items():
        p = out_root / bucket / f"corpus6_defensive_{lg.replace('-', '_').lower()}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        fhs[bucket] = p.open("w", encoding="utf-8", buffering=4 * MB)

    def flush_block(bucket: str, source: str):
        entries = buckets_buf[(bucket, source)]
        if not entries:
            return
        header = f"# [Defensive Security Reference | {source.upper()} | {bucket.upper()}]\n\n"
        doc = header + "\n\n".join(entries)
        rec = doc + DOC_SEP
        fhs[bucket].write(rec)
        stats_docs[bucket] += 1
        stats_bytes[bucket] += len(rec.encode("utf-8"))
        buckets_buf[(bucket, source)] = []
        buckets_len[(bucket, source)] = 0

    rows_read = 0
    seen_entry_h: set[bytes] = set()
    try:
        with train_p.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                rows_read += 1
                lg = obj.get("language", "en")
                if lg not in LANG_TO_BUCKET:
                    continue
                bucket, _ = LANG_TO_BUCKET[lg]
                src = obj.get("source", "sec")
                msgs = obj.get("messages") or []
                if len(msgs) < 2:
                    continue
                q = clean_str(msgs[0].get("content", ""))
                a = clean_str(msgs[1].get("content", ""))
                if not q or not a or "\ufffd" in q or "\ufffd" in a:
                    continue

                if src == "asvs":
                    asvs_items[obj["item_id"]][lg] = (q, a)

                entry = f"Q: {q}\nA: {a}"
                eh = hashlib.md5(f"{lg}:{entry.lower()}".encode("utf-8", errors="ignore")).digest()[:12]
                if eh in seen_entry_h:
                    continue
                seen_entry_h.add(eh)

                buckets_buf[(bucket, src)].append(entry)
                buckets_len[(bucket, src)] += len(entry) + 2
                if buckets_len[(bucket, src)] >= 3400:
                    flush_block(bucket, src)

        for (bucket, src) in list(buckets_buf.keys()):
            flush_block(bucket, src)
    finally:
        for fh in fhs.values():
            fh.close()

    # Emit 6-language aligned OWASP ASVS 5.0.0 parallel bridge!
    asvs_p = out_root / "mixed" / "asvs5_parallel_6lang.txt"
    asvs_p.parent.mkdir(parents=True, exist_ok=True)
    asvs_docs = 0
    asvs_bytes = 0
    with asvs_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
        for item_id in sorted(asvs_items.keys()):
            m = asvs_items[item_id]
            if "en" not in m or len(m) < 4:
                continue
            q_en, a_en = m["en"]
            parts = [f"<|lang_en|>\nQ: {q_en}\nA: {a_en}"]
            for lg in ("ja", "id", "ko", "zh-Hans", "ar"):
                if lg in m:
                    _, tag = LANG_TO_BUCKET[lg]
                    q_t, a_t = m[lg]
                    parts.append(f"<|translate|>{tag}\nQ: {q_t}\nA: {a_t}")
            rec = "\n".join(parts) + DOC_SEP
            fh.write(rec)
            asvs_docs += 1
            asvs_bytes += len(rec.encode("utf-8"))

    stats_docs["mixed"] += asvs_docs
    stats_bytes["mixed"] += asvs_bytes
    print(f"  [Corpus6] Read {rows_read:,} train JSONL rows -> emitted {sum(stats_docs.values()):,} structured docs ({sum(stats_bytes.values())/MB:.2f} MiB):", flush=True)
    for b in sorted(stats_docs.keys()):
        print(f"    - {b:12s}: {stats_docs[b]:6,d} docs | {stats_bytes[b]/MB:6.2f} MiB", flush=True)
    return sum(stats_bytes.values()), sum(stats_docs.values())


def main() -> int:
    t0 = time.time()
    lab_dir = Path(r"D:\transformer_175b_data\cyberlab_6l\lab_src")
    corpus6_dir = Path(r"D:\transformer_175b_data\cyberlab_6l\corpus6_out")
    out_root = Path(r"D:\transformer_175b_data\fresh_2026_corpus\cybersec_defensive_2026")
    holdout_dir = Path(r"D:\transformer_175b_data\cyberlab_6l\holdout_eval")

    print("=== INTEGRATING CYBERLAB-6L + CORPUS6 INTO 180B 9-BUCKET CORPUS ===", flush=True)
    b1, d1 = integrate_cyberlab_src(lab_dir, out_root)
    b2, d2 = integrate_corpus6(corpus6_dir, out_root, holdout_dir)
    print(f"\n=== INTEGRATION COMPLETE in {time.time() - t0:.1f}s: {(b1+b2)/MB:.2f} MiB ({d1+d2:,} docs) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
