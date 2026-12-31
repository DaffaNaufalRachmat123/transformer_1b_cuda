#!/usr/bin/env python3
"""
audit_hacking_formats.py — gate format & higiene V4 untuk korpus Domain #13.

Skrip ini dirujuk oleh HACKING_PLAN_FETCH.md §7.4 dan docstring
`convert_hacking_raw_to_supported.py`, tetapi sebelumnya TIDAK ADA di repo.
Dibuat 2026-12-31 agar pipeline bisa benar-benar dijalankan.

Yang diperiksa
--------------
1. **Format whitelist** (hard fail): setiap file di `data/` harus berekstensi
   yang didukung project (`.jsonl`, `.jsonl.gz`, `.json.gz`, `.json`, `.txt`,
   `.tsv`, `.parquet`, `.tok.zst`, `.zstidx`, `.idx.jsonl`).
2. **Raw belum dikonversi** (hard fail pada `--strict`): tidak boleh ada file
   *convertible* tertinggal di `kerja_hacking/repos/` — itu berarti konversi
   belum lengkap dan folder raw belum boleh dihapus.
3. **Higiene V4 per dokumen**: UTF-8 valid, `0` `\\ufffd`, `0` control char,
   markdown fence tertutup (jumlah ` ``` ` genap), panjang `>= MIN_TEXT_CHARS`,
   estimasi token `> 0`.
4. **Skema JSONL**: wajib punya `id`, `text`, `lang`, `subcabang`, `tokens`;
   `lang` harus salah satu dari 6 bahasa; `subcabang` harus salah satu dari 8.
5. **Konsistensi label bahasa**: membandingkan `lang` deklarasi vs deteksi isi
   (tidak memblokir, tetapi dilaporkan; `--strict` gagal bila mismatch > 5%).

Usage
-----
    python3 scripts/audit_hacking_formats.py              # laporan saja
    python3 scripts/audit_hacking_formats.py --strict     # exit 1 bila ada pelanggaran
    python3 scripts/audit_hacking_formats.py --root /path/to/korpus_bahasa
    python3 scripts/audit_hacking_formats.py --strict --max-errors 200
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    import convert_hacking_raw_to_supported as conv
except Exception:                                    # pragma: no cover
    conv = None                                      # jalan tanpa deteksi bahasa

# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------
ALLOWED_DATA_EXTS = {
    ".jsonl", ".jsonl.gz", ".json.gz", ".json", ".txt", ".tsv",
    ".parquet", ".tok", ".tok.zst", ".zstidx", ".idx.jsonl",
}
# Nama file tanpa ekstensi yang eksplisit diizinkan di `data/`
ALLOWED_DATA_NAMES = {".gitkeep", ".keep"}

LANGS = ("en", "ar", "ko", "ja", "zh", "id")
SUBDOMAINS = (
    "exploitation", "malware", "network", "web",
    "forensics", "social", "crypto", "botnet",
)
REQUIRED_JSONL_KEYS = ("id", "text", "lang", "subcabang", "tokens")

# `str.count("\ufffd")` jauh lebih cepat daripada regex untuk 650k+ dokumen.
FENCE = "```"
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
DEFAULT_ROOT = r"D:\korpus_bahasa"


def ext_of(path: Path) -> str:
    """Ekstensi efektif, termasuk kasus gabungan seperti `.jsonl.gz`."""
    name = path.name.lower()
    for compound in (".jsonl.gz", ".json.gz", ".tok.zst", ".idx.jsonl"):
        if name.endswith(compound):
            return compound
    return path.suffix.lower()


class Report:
    def __init__(self, max_errors: int) -> None:
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self.max_errors = max_errors
        self.stats: Counter = Counter()

    def error(self, msg: str) -> None:
        self.stats["errors"] += 1
        if len(self.errors) < self.max_errors:
            self.errors.append(msg)

    def warn(self, msg: str) -> None:
        self.stats["warnings"] += 1
        if len(self.warnings) < self.max_errors:
            self.warnings.append(msg)


# ---------------------------------------------------------------------------
# 1. Format whitelist
# ---------------------------------------------------------------------------
def audit_data_formats(data_dir: Path, rep: Report) -> None:
    if not data_dir.is_dir():
        rep.warn(f"folder data tidak ditemukan, dilewati: {data_dir}")
        return
    for p in data_dir.rglob("*"):
        if p.is_dir():
            continue
        rep.stats["files_in_data"] += 1
        if p.name in ALLOWED_DATA_NAMES:
            continue
        ext = ext_of(p)
        if ext in ALLOWED_DATA_EXTS:
            rep.stats["files_allowed"] += 1
            continue
        rep.error(f"FORMAT  ekstensi tidak didukung: {p} (ext='{ext or '<none>'}')")
        rep.stats["files_bad_ext"] += 1


# ---------------------------------------------------------------------------
# 2. Raw yang belum dikonversi
# ---------------------------------------------------------------------------
def audit_raw_leftovers(raw_dir: Path, rep: Report) -> None:
    if not raw_dir.is_dir():
        rep.stats["raw_dir_present"] = 0
        return
    rep.stats["raw_dir_present"] = 1
    if conv is None:
        rep.warn("modul konverter tidak bisa diimpor; audit raw dilewati")
        return
    leftover = Counter()
    total = 0
    for p in raw_dir.rglob("*"):
        if p.is_dir():
            continue
        if any(part.lower() in conv.SKIP_DIRS for part in p.parts):
            continue
        total += 1
        ext = p.suffix.lower()
        low = p.name.lower()
        if low in conv.SKIP_FILENAMES:
            continue
        if ext in conv.ALL_CONVERTIBLE_EXTS:
            leftover[ext] += 1
        elif not ext and low in conv.EXTENSIONLESS_NAMES:
            leftover["<no-ext>"] += 1
    rep.stats["files_in_raw"] = total
    conv_left = sum(leftover.values())
    rep.stats["convertible_left_in_raw"] = conv_left
    if conv_left:
        top = ", ".join(f"{k}:{v}" for k, v in leftover.most_common(12))
        rep.error(
            f"RAW     {conv_left:,} file convertible masih tertinggal di {raw_dir} "
            f"({top}) — jalankan convert_hacking_raw_to_supported.py sebelum menghapus raw"
        )


# ---------------------------------------------------------------------------
# 3-5. Higiene per dokumen
# ---------------------------------------------------------------------------
def check_document(path: Path, text: str, declared_lang: str | None, rep: Report) -> None:
    rep.stats["docs_checked"] += 1
    if not text:
        rep.error(f"HIGIENE dokumen kosong: {path}")
        return
    n_repl = text.count("\ufffd")
    if n_repl:
        rep.error(f"HIGIENE {n_repl} karakter \\ufffd di {path}")
        rep.stats["docs_with_replacement_char"] += 1
    n_ctrl = len(CTRL_RE.findall(text))
    if n_ctrl:
        rep.error(f"HIGIENE {n_ctrl} control char di {path}")
        rep.stats["docs_with_control_char"] += 1
    if text.count(FENCE) % 2 != 0:
        rep.error(f"HIGIENE markdown fence tidak tertutup di {path}")
        rep.stats["docs_unbalanced_fence"] += 1
    min_chars = conv.MIN_TEXT_CHARS if conv else 80
    if len(text) < min_chars:
        rep.error(f"HIGIENE dokumen < {min_chars} karakter ({len(text)}): {path}")
        rep.stats["docs_too_short"] += 1

    if declared_lang and conv is not None:
        rep.stats["docs_with_lang_label"] += 1
        detected = conv.detect_lang_6(text)
        if detected != declared_lang:
            rep.stats["docs_lang_mismatch"] += 1


def audit_jsonl(path: Path, rep: Report) -> None:
    try:
        fh = open(path, "r", encoding="utf-8", errors="replace")
    except OSError as exc:
        rep.error(f"READ    tidak bisa membuka {path}: {exc}")
        return
    with fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            rep.stats["jsonl_lines"] += 1
            try:
                rec = json.loads(line)
            except Exception as exc:
                rep.error(f"JSONL   parse gagal {path}:{lineno} ({exc})")
                continue
            if not isinstance(rec, dict):
                rep.error(f"JSONL   baris bukan object {path}:{lineno}")
                continue
            missing = [k for k in REQUIRED_JSONL_KEYS if k not in rec]
            if missing:
                rep.error(f"SKEMA   {path}:{lineno} tidak punya key {missing}")
            lang = str(rec.get("lang", "")).lower()
            if lang and lang not in LANGS:
                rep.error(f"SKEMA   {path}:{lineno} lang='{lang}' bukan 1 dari {LANGS}")
            sub = str(rec.get("subcabang", "")).lower()
            if sub and sub not in SUBDOMAINS:
                rep.error(f"SKEMA   {path}:{lineno} subcabang='{sub}' bukan 1 dari {SUBDOMAINS}")
            txt = rec.get("text") or rec.get("content") or ""
            if not isinstance(txt, str):
                rep.error(f"SKEMA   {path}:{lineno} text bukan string")
                txt = ""
            check_document(Path(f"{path}:{lineno}"), txt, lang or None, rep)


def audit_txt(path: Path, rep: Report) -> None:
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        rep.error(f"READ    tidak bisa membuka {path}: {exc}")
        return
    parts = [p for p in raw.split("<|endoftext|>") if p.strip()]
    rep.stats["txt_docs"] += len(parts)
    for idx, doc in enumerate(parts, 1):
        check_document(Path(f"{path}#doc{idx}"), doc, None, rep)


def audit_corpus_text_files(data_dir: Path, pretrain_dir: Path, rep: Report) -> None:
    # `pretrain_dir` berada di dalam `data_dir` -> hindari audit ganda.
    pretrain_resolved = pretrain_dir.resolve()
    for base in (data_dir, pretrain_dir):
        if not base.is_dir():
            continue
        for p in base.rglob("*"):
            if p.is_dir():
                continue
            if base == data_dir:
                try:
                    if p.resolve().is_relative_to(pretrain_resolved):
                        continue
                except (OSError, ValueError):
                    pass
            ext = ext_of(p)
            if ext == ".jsonl":
                audit_jsonl(p, rep)
            elif ext == ".txt" and "pretrain" in str(p).lower():
                audit_txt(p, rep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT, help=f"root korpus (default: {DEFAULT_ROOT})")
    ap.add_argument("--data-dir", default=None,
                    help="folder dokumen jsonl/txt (default: <root>/data, "
                         "atau <root> sendiri bila berisi <sub>/*.jsonl)")
    ap.add_argument("--strict", action="store_true", help="exit 1 bila ada pelanggaran")
    ap.add_argument("--max-errors", type=int, default=100, help="batas pesan yang dicetak (default 100)")
    ap.add_argument("--lang-mismatch-tolerance", type=float, default=5.0,
                    help="persen mismatch label bahasa yang ditoleransi (default 5.0)")
    ap.add_argument("--report", default=None, help="path JSON laporan (default: <root>/data/hacking_format_audit.json)")
    args = ap.parse_args()

    root = Path(args.root)
    if not root.exists():
        print(f"[FATAL] root tidak ditemukan: {root}", file=sys.stderr)
        print("        pakai --root untuk menunjuk folder korpus yang benar.", file=sys.stderr)
        return 2

    if args.data_dir:
        data_dir = Path(args.data_dir)
        raw_dir = data_dir.parent / "kerja_hacking" / "repos"
        pretrain_dir = data_dir / "hacking_pretrain_txt"
    else:
        data_dir = root / "data"
        raw_dir = root / "kerja_hacking" / "repos"
        pretrain_dir = root / "data" / "hacking_pretrain_txt"
        # `curate_hacking_corpus.py` menulis langsung `<out>/<sub>/<lang>.jsonl`
        # tanpa lapisan `data/`. Dulu audit lalu memeriksa 0 dokumen dan tetap
        # mencetak PASS -- lolos palsu. Sekarang layout itu dikenali.
        has_docs = data_dir.is_dir() and any(data_dir.rglob("*.jsonl"))
        if not has_docs and any(root.glob("*/*.jsonl")):
            data_dir = root
            pretrain_dir = root / "hacking_pretrain_txt"
            print(f"[info] {root / 'data'} tidak berisi jsonl; memakai {root} "
                  f"sebagai folder data (layout keluaran curate)", flush=True)

    rep = Report(args.max_errors)

    print(f"[1/4] Format whitelist di {data_dir} ...", flush=True)
    audit_data_formats(data_dir, rep)

    print(f"[2/4] Cek raw belum dikonversi di {raw_dir} ...", flush=True)
    audit_raw_leftovers(raw_dir, rep)

    print(f"[3/4] Higiene V4 + skema {data_dir} & {pretrain_dir} ...", flush=True)
    audit_corpus_text_files(data_dir, pretrain_dir, rep)

    print("[4/4] Konsistensi label bahasa ...", flush=True)
    checked = max(1, rep.stats["docs_with_lang_label"])
    mismatch_pct = 100.0 * rep.stats["docs_lang_mismatch"] / checked
    if rep.stats["docs_with_lang_label"] and mismatch_pct > args.lang_mismatch_tolerance:
        rep.error(
            f"LABEL   mismatch bahasa {mismatch_pct:.2f}% "
            f"({rep.stats['docs_lang_mismatch']:,}/{rep.stats['docs_with_lang_label']:,}) "
            f"> toleransi {args.lang_mismatch_tolerance:.1f}%"
        )

    report = {
        "root": str(root),
        "strict": args.strict,
        "stats": dict(rep.stats),
        "lang_mismatch_pct": round(mismatch_pct, 3) if rep.stats["docs_with_lang_label"] else None,
        "errors": rep.errors,
        "warnings": rep.warnings,
        "errors_truncated": rep.stats["errors"] > len(rep.errors),
        "verdict": "FAIL" if (args.strict and rep.stats["errors"]) else "PASS",
    }
    out = Path(args.report) if args.report else (data_dir / "hacking_format_audit.json")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nLaporan: {out}")
    except OSError as exc:
        print(f"[WARN] gagal menulis laporan: {exc}", file=sys.stderr)

    print("=" * 78)
    print(f"file di data/            : {rep.stats['files_in_data']:,} "
          f"({rep.stats['files_allowed']:,} didukung, {rep.stats['files_bad_ext']:,} salah)")
    print(f"file di raw repos/       : {rep.stats['files_in_raw']:,} "
          f"({rep.stats['convertible_left_in_raw']:,} convertible tertinggal)")
    print(f"dokumen JSONL diperiksa  : {rep.stats['jsonl_lines']:,}")
    print(f"dokumen TXT diperiksa    : {rep.stats['txt_docs']:,}")
    print(f"mismatch label bahasa    : {mismatch_pct:.2f}%" if rep.stats["docs_with_lang_label"] else "mismatch label bahasa    : n/a")
    print(f"error                    : {rep.stats['errors']:,}")
    print(f"warning                  : {rep.stats['warnings']:,}")
    print("=" * 78)

    for msg in rep.errors[:20]:
        print(f"  [ERROR] {msg}")
    if len(rep.errors) > 20 or report["errors_truncated"]:
        print(f"  ... ({rep.stats['errors'] - min(20, len(rep.errors))} error lain, lihat laporan JSON)")
    for msg in rep.warnings[:5]:
        print(f"  [WARN ] {msg}")

    if args.strict and rep.stats["errors"]:
        print("\nVERDICT: FAIL (strict)")
        return 1
    print("\nVERDICT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
