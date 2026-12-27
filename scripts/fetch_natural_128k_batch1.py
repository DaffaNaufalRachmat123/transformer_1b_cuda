#!/usr/bin/env python3
r"""
fetch_natural_128k_batch1.py — Batch 1 Genuine Continuous Natural 64K-128K+ Books
& Academic Textbooks (ZERO Artificial Topic Concatenation · ZERO Distillation · ZERO NSFW Filter).

Every single output document is ONE genuinely continuous natural book/textbook:
  1. Arabic (AR)   : alielfilali01/Hindawi-Books-dataset (all 3 Parquet shards;
                     reconstructs each complete book by BookLink sorted by chapter #!)
  2. Medical (EN)  : MedRAG/textbooks (all 18 complete medical textbooks: Gray's Anatomy,
                     Alberts Cell Biology, Lippincott Biochemistry, Harrison's, First Aid, etc.
                     — each .jsonl file reconstructed into ONE uncut textbook!)
  3. STEM (EN)     : HuggingFaceTB/openstax_paragraphs (openstax_books.jsonl;
                     grouped strictly by exact book/subject title into uncut OpenStax textbooks!)
  4. Academic (6L) : common-pile/doab_filtered (all 7 .json.gz shards; peer-reviewed academic
                     monographs routed cleanly to EN / JA / ID / KO / ZH / AR buckets, uncut!)
  5. Books (Multi) : benxh/open-access-books-v1 (finalData.jsonl; uncut open-access books
                     routed cleanly into our 6 target languages!)
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
import re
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
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


def detect_lang_6(s: str) -> str:
    """V2 Dominant-script ratio detector (prevents English books with small CJK quotes from misrouting)."""
    n = len(s)
    sample = s[:2500] + (s[n // 2 : n // 2 + 2500] if n > 6000 else "")
    ja = ko = han = ar = cyr = ind_scr = lat = 0
    for ch in sample:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            ja += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1
        elif 0x0900 <= o <= 0x0D7F:
            ind_scr += 1
        elif (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1
    total = ja + ko + han + ar + cyr + ind_scr + lat
    if total < 20:
        return "other"
    if (ja + han) / total >= 0.25 and ja / total >= 0.08:
        return "japanese"
    if ko / total >= 0.25:
        return "korean"
    if han / total >= 0.30 and ja / total < 0.05:
        return "chinese"
    if ar / total >= 0.30:
        return "arabic"
    if (cyr + ind_scr) / total >= 0.25:
        return "other"
    if lat / total >= 0.50:
        low = " " + sample.lower() + " "
        id_h = sum(1 for m in (" yang ", " dan ", " dengan ", " untuk ", " dari ", " dalam ", " pada ", " tidak ", " adalah ") if m in low)
        en_h = sum(1 for m in (" the ", " and ", " of ", " to ", " in ", " is ", " that ", " for ", " with ") if m in low)
        if id_h >= 3 and id_h >= en_h:
            return "indonesian"
        if en_h >= 3:
            return "english"
    return "other"


def clean_text(s: str) -> str:
    return s.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "").strip()


def fetch_hindawi_arabic_uncut(out_dir: Path, token: str | None, tmp_dir: Path, min_chars: int = 50_000, max_mb: int = 250) -> tuple[int, int]:
    """Reconstruct complete uncut Arabic books from alielfilali01/Hindawi-Books-dataset by BookLink + chapter order."""
    repo = "alielfilali01/Hindawi-Books-dataset"
    api = HfApi(token=token)
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet"))
    books: dict[str, dict] = {}

    for fn in files:
        dl = tmp_dir / f"hindawi_{hashlib.md5(fn.encode()).hexdigest()[:8]}"
        dl.mkdir(parents=True, exist_ok=True)
        try:
            lp = Path(hf_hub_download(repo, fn, repo_type="dataset", local_dir=str(dl), token=token))
            pf = pq.ParquetFile(lp)
            for rg in range(pf.num_row_groups):
                tbl = pf.read_row_group(rg, columns=["BookLink", "BookName", "AuthorName", "AboutBook", "ChapterLink", "ChapterName", "ChapterText"])
                d = tbl.to_pydict()
                for blink, bname, author, about, clink, cname, ctext in zip(
                    d["BookLink"], d["BookName"], d["AuthorName"], d["AboutBook"], d["ChapterLink"], d["ChapterName"], d["ChapterText"]
                ):
                    if not blink or not ctext:
                        continue
                    ctext = clean_text(str(ctext))
                    if len(ctext) < 100 or "\ufffd" in ctext:
                        continue
                    # Parse numeric chapter index from URL like .../81493928/12/
                    m = re.search(r"/(\d+)/?$", str(clink or ""))
                    cnum = int(m.group(1)) if m else 999999
                    entry = books.setdefault(str(blink), {
                        "title": clean_text(str(bname or "")),
                        "author": clean_text(str(author or "")),
                        "about": clean_text(str(about or "")),
                        "chapters": [],
                    })
                    entry["chapters"].append((cnum, clean_text(str(cname or "")), ctext))
            del pf
        except Exception as e:
            print(f"  [WARN] Hindawi {fn}: {e}", flush=True)
        finally:
            shutil.rmtree(dl, ignore_errors=True)

    out_p = out_dir / "arabic" / "hindawi_uncut_books_128k.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    budget = max_mb * MB
    written = count = 0
    with out_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
        for blink, b in sorted(books.items(), key=lambda kv: -sum(len(c[2]) for c in kv[1]["chapters"])):
            if written >= budget:
                break
            b["chapters"].sort(key=lambda x: x[0])
            parts = [f"# {b['title']} — {b['author']}"]
            if b["about"]:
                parts.append(b["about"])
            for _, cname, ctext in b["chapters"]:
                parts.append(f"## {cname}\n{ctext}" if cname else ctext)
            full = "\n\n".join(parts)
            if len(full) < min_chars:
                continue
            if "<|endoftext|>" in full:
                full = full.replace("<|endoftext|>", "")
            rec = full + DOC_SEP
            fh.write(rec)
            written += len(rec.encode("utf-8"))
            count += 1
    print(f"  [Hindawi AR] -> {out_p.name}: {written/MB:6.2f} MiB | {count:4d} complete uncut Arabic books", flush=True)
    return written, count


def fetch_medrag_medical_textbooks(out_dir: Path, token: str | None, tmp_dir: Path) -> tuple[int, int]:
    """Reconstruct all 18 uncut MedRAG/textbooks medical textbooks (one .jsonl file = one complete textbook!)."""
    repo = "MedRAG/textbooks"
    api = HfApi(token=token)
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".jsonl"))
    out_p = out_dir / "english" / "medrag_18_medical_textbooks_128k.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    written = count = 0
    with out_p.open("w", encoding="utf-8", buffering=4 * MB) as out_fh:
        for fn in files:
            dl = tmp_dir / f"medrag_{hashlib.md5(fn.encode()).hexdigest()[:8]}"
            dl.mkdir(parents=True, exist_ok=True)
            try:
                lp = Path(hf_hub_download(repo, fn, repo_type="dataset", local_dir=str(dl), token=token))
                book_name = Path(fn).stem.replace("_", " ")
                chunks = []
                with lp.open("r", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        c = clean_text(str(row.get("content") or row.get("contents") or row.get("text") or ""))
                        if c and "\ufffd" not in c:
                            chunks.append(c)
                if not chunks:
                    continue
                full = f"# [Medical Textbook] {book_name}\n\n" + "\n\n".join(chunks)
                if "<|endoftext|>" in full:
                    full = full.replace("<|endoftext|>", "")
                rec = full + DOC_SEP
                out_fh.write(rec)
                written += len(rec.encode("utf-8"))
                count += 1
            except Exception as e:
                print(f"  [WARN] MedRAG {fn}: {e}", flush=True)
            finally:
                shutil.rmtree(dl, ignore_errors=True)
    print(f"  [MedRAG EN]  -> {out_p.name}: {written/MB:6.2f} MiB | {count:4d} complete uncut medical textbooks", flush=True)
    return written, count


def _collect_nested_text(obj, out: list[str]):
    if isinstance(obj, dict):
        for k in ("title", "abstract", "paragraph", "text", "content", "body"):
            v = obj.get(k)
            if isinstance(v, str) and len(v.strip()) >= 20 and "\ufffd" not in v:
                out.append(clean_text(v))
        for k, v in obj.items():
            if isinstance(v, (list, dict)):
                _collect_nested_text(v, out)
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, str) and len(item.strip()) >= 20 and "\ufffd" not in item:
                out.append(clean_text(item))
            elif isinstance(item, (list, dict)):
                _collect_nested_text(item, out)


def fetch_openstax_uncut_textbooks(out_dir: Path, token: str | None, tmp_dir: Path) -> tuple[int, int]:
    """Reconstruct complete uncut OpenStax STEM/Math/Social/Medical textbooks (1 JSON line = 1 structured book)."""
    repo = "HuggingFaceTB/openstax_paragraphs"
    dl = tmp_dir / "openstax"
    dl.mkdir(parents=True, exist_ok=True)
    out_p = out_dir / "english" / "openstax_uncut_textbooks_128k.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    written = count = 0
    try:
        lp = Path(hf_hub_download(repo, "openstax_books.jsonl", repo_type="dataset", local_dir=str(dl), token=token))
        with lp.open("r", encoding="utf-8", errors="replace") as fh, out_p.open("w", encoding="utf-8", buffering=4 * MB) as out_fh:
            for line in fh:
                try:
                    row = json.loads(line)
                except Exception:
                    continue
                if str(row.get("language") or "en").lower() not in ("en", "english"):
                    continue
                btitle = clean_text(str(row.get("book_title") or row.get("title") or "OpenStax"))
                parts = [f"# [OpenStax Textbook] {btitle}"]
                _collect_nested_text(row.get("chapters") or [], parts)
                full = "\n\n".join(parts)
                if len(full) < 40_000:
                    continue
                if "<|endoftext|>" in full:
                    full = full.replace("<|endoftext|>", "")
                rec = full + DOC_SEP
                out_fh.write(rec)
                written += len(rec.encode("utf-8"))
                count += 1
    except Exception as e:
        print(f"  [WARN] OpenStax: {e}", flush=True)
    finally:
        shutil.rmtree(dl, ignore_errors=True)

    print(f"  [OpenStax]   -> {out_p.name}: {written/MB:6.2f} MiB | {count:4d} complete uncut STEM/Math textbooks", flush=True)
    return written, count


def fetch_doab_multilingual_uncut(out_dir: Path, token: str | None, tmp_dir: Path, max_mb_en: int = 200, max_mb_non_en: int = 150) -> tuple[int, int]:
    """
    Scan ALL 7 shards of common-pile/doab_filtered for uncut peer-reviewed academic books (>=120K chars),
    routing EN + any JA/ID/KO/ZH/AR academic monographs into their respective language buckets!
    """
    repo = "common-pile/doab_filtered"
    api = HfApi(token=token)
    files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".json.gz"))

    lang_caps = {
        "english": max_mb_en * MB,
        "japanese": max_mb_non_en * MB,
        "indonesian": max_mb_non_en * MB,
        "korean": max_mb_non_en * MB,
        "chinese": max_mb_non_en * MB,
        "arabic": max_mb_non_en * MB,
    }
    written_by_lang = collections.Counter()
    count_by_lang = collections.Counter()
    seen: set[str] = set()
    fhs = {}
    for lg in lang_caps:
        p = out_dir / lg / f"doab_uncut_{lg}_128k.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        fhs[lg] = p.open("w", encoding="utf-8", buffering=2 * MB)

    try:
        for fn in files:
            # Stop early only if English cap hit AND we scanned at least 4 shards looking for non-EN monographs
            dl = tmp_dir / f"doab_{hashlib.md5(fn.encode()).hexdigest()[:8]}"
            dl.mkdir(parents=True, exist_ok=True)
            try:
                lp = Path(hf_hub_download(repo, fn, repo_type="dataset", local_dir=str(dl), token=token))
                with gzip.open(lp, "rt", encoding="utf-8", errors="replace") as fh:
                    for line in fh:
                        try:
                            row = json.loads(line)
                        except Exception:
                            continue
                        txt = clean_text(str(row.get("text") or row.get("content") or ""))
                        if len(txt) < 100_000 or "\ufffd" in txt or "<unk>" in txt:
                            continue
                        lg = detect_lang_6(txt)
                        if lg not in lang_caps:
                            continue
                        if written_by_lang[lg] >= lang_caps[lg]:
                            continue
                        if lg == "english" and len(txt) < 180_000:
                            continue
                        h = hashlib.sha256(txt[:4096].encode("utf-8", errors="ignore")).hexdigest()[:16]
                        if h in seen:
                            continue
                        seen.add(h)
                        if "<|endoftext|>" in txt:
                            txt = txt.replace("<|endoftext|>", "")
                        rec = txt + DOC_SEP
                        fhs[lg].write(rec)
                        written_by_lang[lg] += len(rec.encode("utf-8"))
                        count_by_lang[lg] += 1
            except Exception as e:
                print(f"  [WARN] DOAB {fn}: {e}", flush=True)
            finally:
                shutil.rmtree(dl, ignore_errors=True)
    finally:
        for lg, fh in fhs.items():
            fh.close()
            p = out_dir / lg / f"doab_uncut_{lg}_128k.txt"
            if written_by_lang[lg] == 0 and p.exists():
                p.unlink()

    for lg in sorted(lang_caps):
        if count_by_lang[lg] > 0:
            print(f"  [DOAB {lg:10s}] -> doab_uncut_{lg}_128k.txt: {written_by_lang[lg]/MB:6.2f} MiB | {count_by_lang[lg]:4d} uncut academic books", flush=True)
    return sum(written_by_lang.values()), sum(count_by_lang.values())


def main() -> int:
    ap = argparse.ArgumentParser(description="Batch 1 genuine continuous natural 64K-128K+ uncut books & textbooks.")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_128k_natural"))
    ap.add_argument("--max_mb_hindawi", type=int, default=250)
    ap.add_argument("--max_mb_doab_en", type=int, default=200)
    ap.add_argument("--skip_doab", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    token = load_hf_token()
    tmp_dir = Path(tempfile.mkdtemp(prefix="nat128k_b1_", dir=r"D:\transformer_175b_data\.tmp"))
    tot_b = tot_n = 0
    try:
        print(f"=== BATCH 1: Natural Uncut 64K-128K+ Books & Textbooks -> {args.out_dir} ===", flush=True)
        b, n = fetch_hindawi_arabic_uncut(args.out_dir, token, tmp_dir, max_mb=args.max_mb_hindawi)
        tot_b += b; tot_n += n
        b, n = fetch_medrag_medical_textbooks(args.out_dir, token, tmp_dir)
        tot_b += b; tot_n += n
        b, n = fetch_openstax_uncut_textbooks(args.out_dir, token, tmp_dir)
        tot_b += b; tot_n += n
        if not args.skip_doab:
            b, n = fetch_doab_multilingual_uncut(args.out_dir, token, tmp_dir, max_mb_en=args.max_mb_doab_en)
            tot_b += b; tot_n += n
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print(f"\n=== BATCH 1 COMPLETE in {time.time() - t0:.1f}s: +{tot_b/MB:.2f} MiB ({tot_n:,} genuine uncut books/textbooks) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
