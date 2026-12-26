#!/usr/bin/env python3
r"""
fetch_natural_128k_books.py — Fetch UNCUT Natural 64K-128K+ Single-Document Books,
Academic Monographs & Full Treatises across ALL 6 Languages (EN, JA, ID, KO, ZH, AR)
with NO 400KB truncation cap (100% Open / Zero Distillation / Zero NSFW Filter).

Verified Natural Long-Document Sources on HuggingFace:
  1. wikimedia/wikisource               : Full Wikisource books & treatises in EN, JA, ID, KO, ZH, AR
                                          (automatically stitches multi-chapter pages sharing the same book root title!)
  2. globis-university/aozorabunko-clean: Clean unabridged Japanese books (Aozora Bunko)
  3. common-pile/doab_filtered          : Peer-reviewed open-access academic books (64K-250K+ tok uncut!)
  4. common-pile/project_gutenberg      : Unabridged full-length books (64K-250K+ tok uncut!)
  5. emozilla/pg19                      : Classic full-length PG-19 long-context books

Uses huggingface_hub + pyarrow directly (streaming shard-by-shard, immediate temp cleanup).
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024


def load_hf_token() -> str | None:
    tok = os.environ.get("HF_TOKEN")
    if tok:
        return tok.strip()
    p = Path(r"D:\transformer_175b_data\.hf_cache\token")
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    return None


def iter_hf_records(repo_id: str, prefix: str, max_files: int, token: str | None, tmp_dir: Path):
    api = HfApi(token=token)
    try:
        files = api.list_repo_files(repo_id, repo_type="dataset")
    except Exception as e:
        print(f"  [WARN] list_repo_files({repo_id}): {e}", flush=True)
        return
    exts = (".parquet", ".jsonl.gz", ".json.gz", ".jsonl")
    matched = [f for f in files if f.startswith(prefix) and f.endswith(exts)][:max_files]
    if not matched:
        # Fallback: match substring anywhere in path
        matched = [f for f in files if prefix in f and f.endswith(exts)][:max_files]
    for fn in matched:
        dl_dir = tmp_dir / hashlib.md5(f"{repo_id}/{fn}".encode()).hexdigest()[:10]
        dl_dir.mkdir(parents=True, exist_ok=True)
        try:
            local_p = Path(hf_hub_download(repo_id, fn, repo_type="dataset", local_dir=str(dl_dir), token=token))
            if fn.endswith(".parquet"):
                pf = pq.ParquetFile(local_p)
                cols = set(pf.schema.names)
                text_col = next((c for c in ("text", "content", "body") if c in cols), None)
                title_col = next((c for c in ("title", "name", "short_title", "book_title") if c in cols), None)
                if not text_col:
                    continue
                read_cols = [text_col] + ([title_col] if title_col else [])
                for rg in range(pf.num_row_groups):
                    tbl = pf.read_row_group(rg, columns=read_cols)
                    texts = tbl.column(text_col).to_pylist()
                    titles = tbl.column(title_col).to_pylist() if title_col else [None] * len(texts)
                    for title, txt in zip(titles, texts):
                        if isinstance(txt, bytes):
                            txt = txt.decode("utf-8", errors="replace")
                        if isinstance(txt, str):
                            yield (str(title or ""), txt)
                del pf
            else:
                opener = gzip.open if fn.endswith(".gz") else open
                with opener(local_p, "rt", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        txt = row.get("text") or row.get("content") or ""
                        title = row.get("title") or row.get("name") or ""
                        if isinstance(txt, str):
                            yield (str(title), txt)
        except Exception as e:
            print(f"  [WARN] {repo_id}/{fn}: {e}", flush=True)
        finally:
            shutil.rmtree(dl_dir, ignore_errors=True)


def fetch_uncut_single_books(
    out_path: Path,
    repo_id: str,
    prefix: str,
    min_chars: int,
    budget_mb: int,
    max_files: int,
    token: str | None,
    tmp_dir: Path,
    stitch_chapters: bool = False,
) -> tuple[int, int]:
    """
    Fetch genuinely long natural uncut books (NO 400KB cap!).
    When stitch_chapters=True (e.g., Wikisource), pages sharing the same book root title
    ("BookTitle/Chapter 1", "BookTitle/Chapter 2") are stitched in order into one uncut book!
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    budget = budget_mb * MB
    written = 0
    books = 0
    seen: set[str] = set()
    stitched: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)

    with out_path.open("w", encoding="utf-8", buffering=4 * MB) as fh:
        for title, txt in iter_hf_records(repo_id, prefix, max_files, token, tmp_dir):
            if written >= budget:
                break
            txt = txt.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()
            if "\ufffd" in txt or "<unk>" in txt or len(txt) < 1000:
                continue

            if len(txt) >= min_chars:
                h = hashlib.sha256(txt[:4096].encode("utf-8", errors="ignore")).hexdigest()[:16]
                if h in seen:
                    continue
                seen.add(h)
                hdr = f"# {title}\n\n" if title else ""
                rec = f"{hdr}{txt}{DOC_SEP}"
                fh.write(rec)
                written += len(rec.encode("utf-8"))
                books += 1
            elif stitch_chapters and "/" in title:
                root_title = title.split("/", 1)[0].strip()
                if root_title:
                    stitched[root_title].append((title, txt))

        if stitch_chapters and written < budget:
            for root_title, chapters in stitched.items():
                if written >= budget:
                    break
                chapters.sort(key=lambda x: x[0])
                combined = f"# {root_title}\n\n" + "\n\n".join(f"## {t}\n{c}" for t, c in chapters)
                if len(combined) >= min_chars:
                    h = hashlib.sha256(combined[:4096].encode("utf-8", errors="ignore")).hexdigest()[:16]
                    if h in seen:
                        continue
                    seen.add(h)
                    rec = combined + DOC_SEP
                    fh.write(rec)
                    written += len(rec.encode("utf-8"))
                    books += 1

    print(f"  -> {out_path.relative_to(out_path.parent.parent)}: {written/MB:6.2f} MiB | {books:4d} uncut natural books (min_chars={min_chars:,})", flush=True)
    return written, books


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch natural uncut 64K-128K+ single-document books across 6 languages.")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_128k_natural"))
    ap.add_argument("--budget_mb_per_source", type=int, default=80, help="MB per source in pilot/default run")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    # Verified uncut long-document sources across all 6 languages:
    # ~180K chars EN/ID (~50K-180K tok), ~80K chars JA/KO/ZH/AR (~50K-150K tok)
    sources = [
        ("english",    "doab_academic_books_128k.txt",  "common-pile/doab_filtered",             "",       180_000, 3, False),
        ("english",    "gutenberg_uncut_128k.txt",      "common-pile/project_gutenberg",         "",       180_000, 2, False),
        ("english",    "wikisource_en_uncut_128k.txt",  "wikimedia/wikisource",                  "20231201.en", 150_000, 3, True),
        ("japanese",   "aozora_uncut_books_128k.txt",   "globis-university/aozorabunko-clean",   "",        60_000, 4, False),
        ("japanese",   "wikisource_ja_uncut_128k.txt",  "wikimedia/wikisource",                  "20231201.ja",  60_000, 4, True),
        ("indonesian", "wikisource_id_uncut_128k.txt",  "wikimedia/wikisource",                  "20231201.id",  60_000, 4, True),
        ("korean",     "wikisource_ko_uncut_128k.txt",  "wikimedia/wikisource",                  "20231201.ko",  60_000, 4, True),
        ("chinese",    "wikisource_zh_uncut_128k.txt",  "wikimedia/wikisource",                  "20231201.zh",  60_000, 4, True),
        ("arabic",     "wikisource_ar_uncut_128k.txt",  "wikimedia/wikisource",                  "20231201.ar",  60_000, 4, True),
    ]

    if args.dry_run:
        print(f"=== DRY RUN: Natural 64K-128K+ Book Fetcher -> {args.out_dir} ({args.budget_mb_per_source} MB/src) ===")
        for bucket, fname, repo, pref, mc, mf, st in sources:
            print(f"  - {bucket:10s}/{fname:30s} <- {repo} ({pref or 'all'}, min_chars={mc:,}, stitch={st})")
        return 0

    t0 = time.time()
    token = load_hf_token()
    tmp_dir = Path(tempfile.mkdtemp(prefix="nat128k_", dir=r"D:\transformer_175b_data\.tmp"))
    tot_b = tot_books = 0
    try:
        print(f"=== Fetching Natural Uncut 64K-128K+ Books (All 6 Languages) -> {args.out_dir} ===", flush=True)
        for bucket, fname, repo, pref, mc, mf, st in sources:
            b, n = fetch_uncut_single_books(
                args.out_dir / bucket / fname, repo, pref, mc,
                args.budget_mb_per_source, mf, token, tmp_dir, stitch_chapters=st,
            )
            tot_b += b
            tot_books += n
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\n=== NATURAL 64K-128K FETCH COMPLETE in {time.time() - t0:.1f}s: {tot_b/MB:.2f} MiB ({tot_books:,} uncut books) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
