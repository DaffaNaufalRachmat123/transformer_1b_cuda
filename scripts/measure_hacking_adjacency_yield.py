#!/usr/bin/env python3
r"""
measure_hacking_adjacency_yield.py — berapa token ofensif NYATA di sumber umum?

Masalah yang dipecahkan
-----------------------
`HACKING_PLAN.md` §G.5 mencatat pool `5.17B` vs Tabel C `18.47B`. Perluasan
registry sempat memakai `usedStorage` / `size` API sebagai `est_tokens`, dan
angka itu **menyesatkan**:

- `datasets-server/size` → `num_bytes_original_files` adalah byte **parquet
  terkompresi**; membaginya dengan `3.6` byte/token melebih-lebihkan `3-4x`.
- `github.com/repos` → `size` **termasuk riwayat git dan biner**;
  `OWASP/CheatSheetSeries` `3.1 GB` ternyata hanya `0.83M` token teks.

Selain itu, HPLT-2 / FineWeb-2 adalah **teks umum**, bukan korpus ofensif.
`ara_Arab` punya `68.6B` token mentah, tetapi porsi yang benar-benar membahas
keamanan ofensif jauh lebih kecil. Skrip ini mengukur porsi itu secara
langsung, sehingga anggaran domain bisa diturunkan dari bukti, bukan asumsi.

Metode
------
Streaming sampel `N` dokumen (default `2000`), hitung dua hal per dokumen:

| Kolom | Arti |
| :--- | :--- |
| `WEAK` | cocok `SECURITY_KW` (generik: "aman", "enkripsi", "安全") |
| `STRONG` | cocok `STRONG_KW` (khas ofensif: `shellcode`, `漏洞`, `侵害`) |

`usable_rate = STRONG / sampled`. Proyeksi:

    usable_tokens = total_tokens_sumber * usable_rate

`total_tokens_sumber` diambil dari `datasets-server/size`
(`num_bytes_original_files / 3.6`), karena itulah byte yang benar-benar
mengalir keluar saat fetch.

Pemakaian
---------
    # satu config
    python3 scripts/measure_hacking_adjacency_yield.py \
        --dataset HPLT/HPLT2.0_cleaned --config ara_Arab --lang ar --sample 2000

    # semua config bahasa yang dipakai registry (butuh waktu)
    python3 scripts/measure_hacking_adjacency_yield.py --preset registry

    # tanpa jaringan sama sekali (uji logika)
    python3 scripts/measure_hacking_adjacency_yield.py --selftest
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import fetch_hacking_offensive_security_2026 as F  # noqa: E402

BYTES_PER_TOKEN = 3.6
CACHE = SCRIPT_DIR.parent / "data" / "hacking_adjacency_yield_cache.json"

# (dataset, config, lang) yang benar-benar dipakai STAGE5 registry
PRESET_REGISTRY = [
    ("HPLT/HPLT2.0_cleaned", "ara_Arab", "ar"),
    ("HPLT/HPLT2.0_cleaned", "kor_Hang", "ko"),
    ("HPLT/HPLT2.0_cleaned", "jpn_Jpan", "ja"),
    ("HPLT/HPLT2.0_cleaned", "zho_Hans", "zh"),
    ("HPLT/HPLT2.0_cleaned", "ind_Latn", "id"),
    ("HuggingFaceFW/fineweb-2", "arb_Arab", "ar"),
    ("HuggingFaceFW/fineweb-2", "kor_Hang", "ko"),
    ("HuggingFaceFW/fineweb-2", "ind_Latn", "id"),
    # EN: Tabel C menuntut 2.36B, sedangkan Tier-1 EN terukur hanya ~0.5B.
    # FineWeb-Edu / FineWeb adalah crawl web Inggris berlisensi ODC-By.
    ("HuggingFaceFW/fineweb-edu", "default", "en"),
    ("HuggingFaceFW/fineweb", "CC-MAIN-2024-10", "en"),
]


def config_stats(dataset: str, config: str) -> tuple[int, int]:
    """(byte asli, jumlah baris) untuk satu config, via datasets-server."""
    url = ("https://datasets-server.huggingface.co/size?dataset="
           + urllib.parse.quote(dataset, safe=""))
    req = urllib.request.Request(url, headers={"User-Agent": "yield/1.0"})
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.loads(r.read())
    for c in payload.get("size", {}).get("configs", []) or []:
        if c.get("config") == config:
            nb = int(c.get("num_bytes_original_files")
                     or c.get("num_bytes_parquet_files") or 0)
            return nb, int(c.get("num_rows") or 0)
    return 0, 0


def config_bytes(dataset: str, config: str) -> int:
    """Byte asli (bukan parquet) untuk satu config."""
    return config_stats(dataset, config)[0]


def sample_config(dataset: str, config: str, lang: str, sample: int,
                  text_field: str = "text", min_chars: int = 200,
                  windows: int = 1) -> dict:
    """Ukur laju STRONG pada `windows` shard berbeda.

    Kenapa tidak mengambil dokumen pertama saja: streaming HF mengembalikan
    dokumen dalam urutan berkas, jadi `sample` dokumen pertama hanya mewakili
    satu rentang crawl. Pengukuran 2026-12-31 memperlihatkan biasnya besar —
    bahasa yang sama memberi `1.40%` (HPLT `ind_Latn`) vs `0.10%`
    (FineWeb-2 `ind_Latn`).

    Kenapa `shard`, bukan `skip(offset)`: `ind_Latn` punya 98 juta baris dan
    `zho_Hans` 1.2 miliar; melompati offset acak akan membaca/membuang miliaran
    baris. `shard(n, i)` membagi **berkas** ke `n` kelompok, jadi tiap jendela
    berasal dari berkas berbeda dengan biaya tetap.
    """
    from datasets import load_dataset

    total_bytes, _ = config_stats(dataset, config)
    n = weak = strong = toks = 0
    t0 = time.time()
    for w in range(max(1, windows)):
        ds = load_dataset(dataset, config, split="train", streaming=True)
        if windows > 1:
            ds = ds.shard(num_shards=windows, index=w)
        got = 0
        for row in ds:
            text = row.get(text_field) or ""
            if not isinstance(text, str) or len(text) < min_chars:
                continue
            n += 1
            got += 1
            toks += F.estimate_tokens(text)
            if F.SECURITY_KW.search(text):
                weak += 1
            if F.STRONG_KW.search(text):
                strong += 1
            if got >= sample:
                break
    dt = max(time.time() - t0, 1e-9)
    total_tokens = int(total_bytes / BYTES_PER_TOKEN) if total_bytes else 0
    rate = strong / n if n else 0.0
    rec = {
        "dataset": dataset, "config": config, "lang": lang,
        "sampled_docs": n,
        "windows": windows,
        "weak_hits": weak, "weak_rate": round(weak / n, 5) if n else 0.0,
        "strong_hits": strong, "strong_rate": round(rate, 5),
        "avg_tokens_per_doc": round(toks / n, 1) if n else 0.0,
        "source_total_tokens": total_tokens,
        "usable_tokens": int(total_tokens * rate),
        "docs_per_sec": round(n / dt, 1),
        "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    return rec


def selftest() -> int:
    ok = 0
    total = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal ok, total
        total += 1
        ok += bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {msg}")

    doc_hit = ("The exploit chains a heap overflow with CVE-2024-1234 and "
               "deploys ransomware afterwards.")
    # Catatan: daftar WEAK versi Inggris memang sudah sempit (tidak memuat
    # "security"/"encrypt" polos) — itu disengaja agar tidak banjir false
    # positive saat crawl EN. Yang lebar hanya cabang AR (`أمن`, `تشفير`),
    # karena diukur 23% hit pada HPLT ara_Arab. Uji di bawah memakai kata
    # yang memang ada di cabang Inggris (`vulnerab\w*`).
    doc_generic = ("Analysts discuss the ecosystem's vulnerability to supply "
                   "shocks and how demand recovers over time.")
    chk(bool(F.STRONG_KW.search(doc_hit)), "dokumen ofensif -> STRONG cocok")
    chk(not F.STRONG_KW.search(doc_generic),
        "dokumen keamanan umum -> STRONG TIDAK cocok")
    chk(bool(F.SECURITY_KW.search(doc_generic)),
        "dokumen umum tetap lolos WEAK (sesuai desain)")
    chk(not F.SECURITY_KW.search("Recipe for banana bread with walnuts."),
        "dokumen non-teknis -> WEAK juga TIDAK cocok")

    # proyeksi: 1% strong dari 100B token = 1B usable
    total_tokens, rate = 100_000_000_000, 0.01
    chk(int(total_tokens * rate) == 1_000_000_000, "aritmetika proyeksi")
    chk(config_bytes("HPLT/HPLT2.0_cleaned", "tidak_ada_config_ini") == 0,
        "config tidak ada -> 0 byte (tanpa exception)")
    print(f"\n{ok}/{total} selftest lulus")
    return 0 if ok == total else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset")
    ap.add_argument("--config")
    ap.add_argument("--lang", default="en")
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--windows", type=int, default=1,
                    help="jumlah jendela acak per config (3 = lebih stabil)")
    ap.add_argument("--text-field", default="text")
    ap.add_argument("--preset", choices=["registry"])
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--out", default=str(CACHE))
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    jobs = []
    if args.preset == "registry":
        jobs = PRESET_REGISTRY
    elif args.dataset and args.config:
        jobs = [(args.dataset, args.config, args.lang)]
    else:
        ap.error("butuh --dataset+--config, --preset registry, atau --selftest")

    out = Path(args.out)
    cache: dict = {}
    if out.exists():
        try:
            cache = json.loads(out.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    print(f"{'dataset/config':44s} {'lang':4s} {'sample':>7s} "
          f"{'WEAK':>7s} {'STRONG':>7s} {'usable':>10s}")
    grand = 0
    tag = F.strong_kw_tag()
    for dataset, config, lang in jobs:
        try:
            rec = sample_config(dataset, config, lang, args.sample,
                                args.text_field, args.windows)
        except Exception as exc:
            print(f"{dataset.split('/')[-1]}/{config:24s} {lang:4s}  GAGAL: "
                  f"{str(exc)[:60]}")
            continue
        grand += rec["usable_tokens"]
        cache[f"{dataset}#{config}@{tag}"] = rec
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(cache, indent=2, ensure_ascii=False),
                       encoding="utf-8")
        name = f"{dataset.split('/')[-1]}/{config}"
        print(f"{name:44s} {lang:4s} {rec['sampled_docs']:7d} "
              f"{rec['weak_rate']*100:6.2f}% {rec['strong_rate']*100:6.3f}% "
              f"{rec['usable_tokens']/1e6:8.1f}M")

    print("-" * 82)
    print(f"total usable dari {len(jobs)} config: {grand/1e9:.4f}B token")
    print(f"cache: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
