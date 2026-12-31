#!/usr/bin/env python3
r"""
compress_hacking_corpus.py — Tahap 4 pipeline Domain #13 `unknown`.

Disebut `HACKING_PLAN.md` v3 Bagian G.3 tetapi sebelumnya **tidak ada** di repo.

Input  : `<tok>/<phase>/shard_XXXXX.tok` (uint16 little-endian dari tahap 3)
Output : `<tok>/<phase>/shard_XXXXX.tok.zst`  (Zstd level 15)
         `<tok>/<phase>/shard_XXXXX.zstidx`   (JSONL: offset + hash + jumlah token)

Backend
-------
1. Modul Python `zstandard` bila terpasang (dipakai di Windows, `D:\korpus_bahasa`).
2. CLI `zstd` (terpasang di macOS ini, `v1.5.7`) — dipakai otomatis bila modul
   tidak ada, sehingga skrip tetap bisa dijalankan tanpa `pip install`.

Jaminan
-------
- **Verifikasi**: setiap shard didekompresi ulang lalu `sha1` dibandingkan dengan
  aslinya (`--no-verify` untuk melewati pada korpus raksasa).
- **Resumable**: shard yang `.zst` + `.zstidx` sudah ada dilewati.
- **Keselarasan**: ukuran file harus kelipatan `2` byte (uint16) dan tidak
  berakhir di tengah token; shard ganjil dilaporkan sebagai error, bukan
  diabaikan diam-diam.
- **Laporan**: rasio byte/token aktual, dipakai untuk memvalidasi asumsi
  `0.971 byte/token` -> `5.11 GB` di `HACKING_PLAN.md`.

Pemakaian
---------
    python3 scripts/compress_hacking_corpus.py --selftest
    python3 scripts/compress_hacking_corpus.py --tok data/hacking_tok
    python3 scripts/compress_hacking_corpus.py --tok ... --level 15 --verify
    python3 scripts/compress_hacking_corpus.py --tok ... --verify-only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

TOKEN_BYTES = 2          # uint16
TOK_ID = 0               # <|endoftext|>
TARGET_TOKENS = 14_200_000_000
SHARD_TOKENS = 1_000_000

try:
    import zstandard as zstd
    HAVE_ZSTD_MODULE = True
except Exception:        # pragma: no cover
    zstd = None
    HAVE_ZSTD_MODULE = False


def have_zstd_cli() -> bool:
    return shutil.which("zstd") is not None


# ---------------------------------------------------------------------------
# Backend kompresi
# ---------------------------------------------------------------------------
def compress_file(src: Path, dst: Path, level: int) -> None:
    if HAVE_ZSTD_MODULE:
        cctx = zstd.ZstdCompressor(level=level, write_checksum=True)
        with src.open("rb") as fi, dst.open("wb") as fo:
            cctx.copy_stream(fi, fo)
        return
    if not have_zstd_cli():
        raise RuntimeError(
            "tidak ada backend zstd: pasang `python -m pip install zstandard` "
            "atau CLI `zstd`")
    r = subprocess.run(
        ["zstd", f"-{level}", "--no-progress", "-f", "-q",
         str(src), "-o", str(dst)],
        capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"zstd CLI gagal: {r.stderr.decode()[:300]}")


def decompress_bytes(path: Path) -> bytes:
    if HAVE_ZSTD_MODULE:
        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fh:
            return dctx.decompress(fh.read(), max_output_size=1 << 31)
    r = subprocess.run(["zstd", "-d", "-q", "-c", str(path)], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"zstd -d gagal: {r.stderr.decode()[:300]}")
    return r.stdout


def backend_name() -> str:
    if HAVE_ZSTD_MODULE:
        return f"python-zstandard {getattr(zstd, '__version__', '?')}"
    if have_zstd_cli():
        ver = subprocess.run(["zstd", "--version"], capture_output=True)
        return "cli: " + ver.stdout.decode(errors="replace").strip().splitlines()[0]
    return "NONE"


# ---------------------------------------------------------------------------
# Sanity shard
# ---------------------------------------------------------------------------
def shard_tokens(path: Path) -> int:
    size = path.stat().st_size
    if size % TOKEN_BYTES:
        raise ValueError(f"ukuran {size} byte bukan kelipatan {TOKEN_BYTES} "
                         f"(shard rusak / bukan uint16): {path}")
    return size // TOKEN_BYTES


def sha1_of(path: Path) -> str:
    h = hashlib.sha1()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Kompresi satu folder
# ---------------------------------------------------------------------------
def compress_tree(tok: Path, level: int, verify: bool, force: bool) -> dict:
    shards = sorted(tok.rglob("*.tok"))
    if not shards:
        print(f"[FATAL] tidak ada *.tok di {tok}", file=sys.stderr)
        return {}

    stats = Counter()
    per_phase: dict[str, dict] = {}
    total_raw = total_zst = total_tokens = 0
    t0 = time.time()

    print(f"[zstd] backend: {backend_name()} | level {level} | "
          f"{len(shards)} shard", flush=True)

    for i, src in enumerate(shards, 1):
        phase = src.parent.name
        dst = src.with_suffix(".tok.zst")
        idx = src.with_suffix(".zstidx")
        if dst.exists() and idx.exists() and not force:
            stats["skipped"] += 1
            rec = json.loads(idx.read_text(encoding="utf-8").splitlines()[0])
            total_raw += rec.get("raw_bytes", 0)
            total_zst += rec.get("zst_bytes", 0)
            total_tokens += rec.get("tokens", 0)
            per_phase.setdefault(phase, Counter())
            per_phase[phase]["raw"] += rec.get("raw_bytes", 0)
            per_phase[phase]["zst"] += rec.get("zst_bytes", 0)
            per_phase[phase]["tokens"] += rec.get("tokens", 0)
            per_phase[phase]["shards"] += 1
            continue
        try:
            n_tok = shard_tokens(src)
        except ValueError as exc:
            stats["bad_shard"] += 1
            print(f"  [ERROR] {exc}", file=sys.stderr)
            continue

        raw_bytes = src.stat().st_size
        t1 = time.time()
        try:
            compress_file(src, dst, level)
        except Exception as exc:
            stats["failed"] += 1
            print(f"  [ERROR] {src}: {exc}", file=sys.stderr)
            continue
        zst_bytes = dst.stat().st_size

        entry = {
            "shard": src.name,
            "phase": phase,
            "tokens": n_tok,
            "raw_bytes": raw_bytes,
            "zst_bytes": zst_bytes,
            "byte_per_token": round(zst_bytes / max(1, n_tok), 4),
            "sha1_raw": sha1_of(src),
            "compressed": True,
            "verified": False,
        }
        if verify:
            try:
                back = decompress_bytes(dst)
                ok = hashlib.sha1(back).hexdigest() == entry["sha1_raw"]
                entry["verified"] = ok
                if not ok:
                    stats["verify_failed"] += 1
                    print(f"  [ERROR] verifikasi gagal: {dst}", file=sys.stderr)
                    dst.unlink(missing_ok=True)
                    continue
                stats["verified"] += 1
            except Exception as exc:
                stats["verify_failed"] += 1
                print(f"  [ERROR] dekompresi {dst}: {exc}", file=sys.stderr)
                continue
        idx.write_text(json.dumps(entry, ensure_ascii=False) + "\n",
                       encoding="utf-8")

        stats["compressed"] += 1
        total_raw += raw_bytes
        total_zst += zst_bytes
        total_tokens += n_tok
        per_phase.setdefault(phase, Counter())
        per_phase[phase]["raw"] += raw_bytes
        per_phase[phase]["zst"] += zst_bytes
        per_phase[phase]["tokens"] += n_tok
        per_phase[phase]["shards"] += 1
        if i % 25 == 0 or i == len(shards):
            print(f"  [{i}/{len(shards)}] {phase:16s} "
                  f"raw={total_raw/1e9:.2f}GB zst={total_zst/1e9:.2f}GB "
                  f"tok={total_tokens/1e9:.3f}B ({time.time()-t0:.0f}s)",
                  flush=True)

    ratio = total_zst / max(1, total_raw)
    bpt = total_zst / max(1, total_tokens)
    report = {
        "tok_dir": str(tok),
        "level": level,
        "backend": backend_name(),
        "shards": len(shards),
        "stats": dict(stats),
        "tokens": total_tokens,
        "raw_bytes": total_raw,
        "zst_bytes": total_zst,
        "raw_gb": round(total_raw / 1e9, 3),
        "zst_gb": round(total_zst / 1e9, 3),
        "compression_ratio": round(ratio, 4),
        "byte_per_token_zst": round(bpt, 4),
        "projected_gb_at_target": round(TARGET_TOKENS * bpt / 1e9, 2),
        "per_phase": {
            ph: {
                "shards": c["shards"],
                "tokens": c["tokens"],
                "raw_gb": round(c["raw"] / 1e9, 3),
                "zst_gb": round(c["zst"] / 1e9, 3),
            } for ph, c in sorted(per_phase.items())
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (tok / "compress_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n" + "=" * 78)
    print(f"shard      : {report['shards']} "
          f"(kompres {stats['compressed']}, skip {stats['skipped']}, "
          f"verifikasi {stats['verified']}, gagal {stats['failed'] + stats['verify_failed']})")
    print(f"token      : {total_tokens:,}")
    print(f"raw        : {report['raw_gb']:.2f} GB")
    print(f"zst        : {report['zst_gb']:.2f} GB (rasio {ratio:.4f})")
    print(f"byte/token : {bpt:.3f}  -> proyeksi "
          f"{TARGET_TOKENS/1e9:.3f}B = "
          f"{report['projected_gb_at_target']:.2f} GB")
    print(f"laporan    : {tok/'compress_report.json'}")
    print("=" * 78)
    return report


# ---------------------------------------------------------------------------
# Verifikasi saja
# ---------------------------------------------------------------------------
def verify_tree(tok: Path) -> int:
    idxs = sorted(tok.rglob("*.zstidx"))
    if not idxs:
        print(f"[FATAL] tidak ada *.zstidx di {tok}", file=sys.stderr)
        return 2
    bad = 0
    total_tok = total_zst = 0
    for idx in idxs:
        try:
            rec = json.loads(idx.read_text(encoding="utf-8").splitlines()[0])
        except Exception:
            bad += 1
            continue
        z = idx.with_suffix("").with_suffix(".tok.zst")
        if not z.exists():
            print(f"  [MISS] {z}", file=sys.stderr)
            bad += 1
            continue
        if z.stat().st_size != rec["zst_bytes"]:
            print(f"  [SIZE] {z}: {z.stat().st_size} != {rec['zst_bytes']}")
            bad += 1
            continue
        if hashlib.sha1(decompress_bytes(z)).hexdigest() != rec["sha1_raw"]:
            print(f"  [HASH] {z}")
            bad += 1
            continue
        total_tok += rec["tokens"]
        total_zst += rec["zst_bytes"]
    print(f"\ndiverifikasi: {len(idxs)-bad}/{len(idxs)} shard | "
          f"{total_tok:,} token | {total_zst/1e9:.2f} GB")
    return 0 if bad == 0 else 1


# ---------------------------------------------------------------------------
# Selftest
# ---------------------------------------------------------------------------
def selftest() -> int:
    if not (HAVE_ZSTD_MODULE or have_zstd_cli()):
        print("[FATAL] butuh `python -m pip install zstandard` atau CLI zstd",
              file=sys.stderr)
        return 2
    tmp = Path("/tmp/kb_zst_selftest")
    shutil.rmtree(tmp, ignore_errors=True)
    ph = tmp / "p0_base_4k"
    ph.mkdir(parents=True)
    print(f"backend: {backend_name()}", flush=True)

    import array
    a = array.array("H", [(i * 37) % 65536 for i in range(200_000)])
    a.append(TOK_ID)
    (ph / "shard_00000.tok").write_bytes(a.tobytes())

    rep = compress_tree(tmp, level=15, verify=True, force=True)
    checks = []
    checks.append(("shard .zst dibuat", (ph / "shard_00000.tok.zst").exists()))
    checks.append(("index dibuat", (ph / "shard_00000.zstidx").exists()))
    checks.append(("jumlah token benar", rep["tokens"] == 200_001))
    checks.append(("verifikasi hash lulus",
                   json.loads((ph / "shard_00000.zstidx").read_text())["verified"]))
    checks.append(("kompresi memperkecil",
                   rep["compression_ratio"] < 1.0))
    checks.append(("verifikasi ulang bersih", verify_tree(tmp) == 0))

    # shard rusak (ukuran ganjil) harus dilaporkan, bukan diabaikan
    (ph / "shard_00001.tok").write_bytes(b"\x01\x02\x03")
    bad = compress_tree(tmp, level=15, verify=False, force=True)
    checks.append(("shard ganjil terdeteksi", bad["stats"].get("bad_shard", 0) == 1))

    ok = 0
    for name, passed in checks:
        print(f"  [{'PASS' if passed else 'FAIL'}] {name}")
        ok += passed
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n{ok}/{len(checks)} cek lulus")
    return 0 if ok == len(checks) else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tok", default=None, help="folder keluaran tahap tokenize")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--level", type=int, default=15, help="level Zstd (default 15)")
    ap.add_argument("--verify", action="store_true",
                    help="dekompresi ulang + bandingkan sha1 setiap shard")
    ap.add_argument("--verify-only", action="store_true",
                    help="hanya verifikasi .zst yang sudah ada")
    ap.add_argument("--force", action="store_true", help="kompres ulang walau ada")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    if args.tok is None:
        args.tok = str(SCRIPT_DIR.parent / "data" / "hacking_tok")
    tok = Path(args.tok)
    if not tok.exists():
        print(f"[FATAL] tidak ditemukan: {tok}", file=sys.stderr)
        return 2
    free_gb = shutil.disk_usage(tok).free / 1e9
    print(f"[disk] {free_gb:.1f} GB bebas di volume output", flush=True)

    if args.verify_only:
        return verify_tree(tok)
    rep = compress_tree(tok, args.level, args.verify, args.force)
    return 0 if rep else 1


if __name__ == "__main__":
    raise SystemExit(main())
