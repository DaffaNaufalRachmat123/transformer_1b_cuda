#!/usr/bin/env python3
r"""
measure_hacking_scan_rate.py — Ukur laju filter domain & byte/token per config.

Latar belakang
--------------
`HACKING_PLAN.md` §G.13.5 menyatakan `SCAN_RATE` di Tabel G berasal dari sampel
**1.500 baris** per config, sehingga `ZH 0,133%` = `2/1500` dan `JA 0,200%` =
`3/1500`. Dua atau tiga kejadian tidak cukup untuk apa pun: selang kepercayaan
95% Wilson untuk `3/1500` adalah `0,07%–0,58%` — rentang `8×`. Padahal seluruh
peta jalan `10,15B` bergantung pada angka itu.

Skrip ini menggantinya dengan pengukuran yang bisa dipertanggungjawabkan:

1. `/info` memberi `num_examples` dan `num_bytes` sebenarnya per config;
2. `/rows` memberi baris pada `offset` yang **disebar merata**, bukan berurutan
   (baris berurutan berasal dari satu WARC yang sama, jadi bias);
3. setiap baris dihitung: byte UTF-8, token BPE asli (`vocab_10`), dan apakah
   lolos `STRONG_KW` (gate yang sama dengan `hf_filter`);
4. `SCAN_RATE` = proporsi baris lolos, dengan selang Wilson 95%;
5. pasokan mentah = `num_bytes / (byte/token)`, pasokan keamanan =
   `SCAN_RATE × pasokan mentah`.

Keluaran
--------
    data/hacking_scan_rate_v33.json      angka mentah + selang
    stdout                               tabel siap tempel ke `HACKING_PLAN.md`

Pemakaian
---------
    python3 scripts/measure_hacking_scan_rate.py --selftest
    python3 scripts/measure_hacking_scan_rate.py --pages 20          # 2.000 baris/config
    python3 scripts/measure_hacking_scan_rate.py --pages 200 --configs ko,zh
    python3 scripts/measure_hacking_scan_rate.py --from-json          # cetak ulang

Catatan sopan-santun: `datasets-server` membalas `503` bila dipanggil terlalu
cepat, dan setelah banyak permintaan pernah membalas `None` untuk SEMUA kueri
(§G.13.7). Karena itu ada `--sleep` dan backoff, dan skrip ini resumable lewat
`--from-json`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

BASE = "https://datasets-server.huggingface.co"
UA = {"User-Agent": "hacking-corpus-audit/1.0"}
OUT_JSON = ROOT / "data" / "hacking_scan_rate_v33.json"

# Config yang diukur. `en` sengaja memakai FineWeb karena `HPLT2.0_cleaned`
# tidak punya `eng_Latn` (§G.13.1) — itu lubang yang harus terlihat di tabel.
#
# Kolom `label` memisahkan korpus. Satu bahasa boleh punya beberapa korpus, dan
# laporan menjumlahkan pasokannya: pertanyaan yang harus dijawab `P2.3` bukan
# "apakah HPLT cukup" tetapi "apakah SEMUA korpus sah cukup".
CORPORA = (
    #  kode  lang  label        dataset                      config
    ("ko", "ko", "hplt2", "HPLT/HPLT2.0_cleaned", "kor_Hang"),
    ("id", "id", "hplt2", "HPLT/HPLT2.0_cleaned", "ind_Latn"),
    ("ja", "ja", "hplt2", "HPLT/HPLT2.0_cleaned", "jpn_Jpan"),
    ("zh", "zh", "hplt2", "HPLT/HPLT2.0_cleaned", "zho_Hans"),
    ("ar", "ar", "hplt2", "HPLT/HPLT2.0_cleaned", "ara_Arab"),
    ("en", "en", "fineweb", "HuggingFaceFW/fineweb", "CC-MAIN-2024-10"),
    # korpus kedua — untuk bahasa yang margin korpus pertamanya < 1,0x
    ("ar", "ar", "fineweb2", "HuggingFaceFW/fineweb-2", "arb_Arab"),
    ("ko", "ko", "fineweb2", "HuggingFaceFW/fineweb-2", "kor_Hang"),
    ("ja", "ja", "fineweb2", "HuggingFaceFW/fineweb-2", "jpn_Jpan"),
    ("id", "id", "fineweb2", "HuggingFaceFW/fineweb-2", "ind_Latn"),
    ("en", "en", "fineweb2", "HuggingFaceFW/fineweb", "CC-MAIN-2023-50"),
    # `zho_Hans` tidak ada di fineweb-2 (hanya `arb_Arab` yang berakhiran Arab),
    # dan margin `zh` dari HPLT sudah 3,1x, jadi tidak perlu korpus kedua.
)

TEXT_FIELD = "text"
ROWS_PER_PAGE = 100
MIN_TEXT_CHARS = 200          # sama dengan `MIN_TEXT_CHARS` di fetcher


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def _get(path: str, **params) -> dict | None:
    url = f"{BASE}/{path}?" + urllib.parse.urlencode(params)
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, headers=UA)
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 500, 502, 503):
                time.sleep(4 * (attempt + 1))
                continue
            return None
        except Exception as exc:                       # koneksi / timeout
            last = exc
            time.sleep(4 * (attempt + 1))
    print(f"    gagal: {type(last).__name__}", file=sys.stderr, flush=True)
    return None


def corpus_info(dataset: str, config: str) -> tuple[int, int] | None:
    d = _get("info", dataset=dataset, config=config)
    if not d:
        return None
    di = d.get("dataset_info") or {}
    if isinstance(di, dict) and "dataset_info" in di:
        di = di["dataset_info"]
    tr = ((di.get("splits") or {}) if isinstance(di, dict) else {}).get("train") or {}
    n, b = tr.get("num_examples"), tr.get("num_bytes")
    if not n or not b:
        return None
    return int(n), int(b)


# ---------------------------------------------------------------------------
# Statistik
# ---------------------------------------------------------------------------
def wilson(hits: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Selang kepercayaan Wilson 95% untuk proporsi (lebih baik dari normal)."""
    if n == 0:
        return (0.0, 1.0)
    p = hits / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    m = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (max(0.0, (c - m) / d), min(1.0, (c + m) / d))


def needs(n_rows: int, p: float, target_rel: float = 0.25) -> int:
    """Berapa baris agar setengah-lebar selang <= `target_rel` × p."""
    if p <= 0:
        return 0
    return int(math.ceil(1.96 ** 2 * (1 - p) / (p * target_rel ** 2)))


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def sample_offsets(n_rows: int, pages: int, seed: int) -> list[int]:
    """Offset acak deterministik, disebar merata ke seluruh rentang config."""
    rnd = random.Random(seed)
    lo = 0
    hi = max(0, n_rows - ROWS_PER_PAGE)
    if pages * ROWS_PER_PAGE >= n_rows:
        return list(range(0, hi + 1, ROWS_PER_PAGE))
    step = hi / pages
    out = []
    for i in range(pages):
        a = int(i * step)
        b = int(min(hi, (i + 1) * step))
        out.append(rnd.randint(a, max(a, b)))
    return sorted(set(out))


class Meter:
    """Hitung token/byte/kelolosan dengan tokenizer asli."""

    def __init__(self, vocab_dir: Path | None = None) -> None:
        from bpe_reference import BPEReference
        self.bpe = BPEReference(vocab_dir or ROOT / "vocab_10")

    def measure(self, texts: list[str]) -> tuple[int, int]:
        toks = raw = 0
        for t in texts:
            raw += len(t.encode("utf-8"))
            toks += len(self.bpe.encode(t))
        return toks, raw


def measure_config(meter: Meter, code: str, lang: str, label: str, dataset: str,
                   config: str, pages: int, sleep: float,
                   seed: int) -> dict | None:
    inf = corpus_info(dataset, config)
    if not inf:
        print(f"  [{code}] info gagal", flush=True)
        return None
    n_rows, n_bytes = inf
    offsets = sample_offsets(n_rows, pages, seed)
    from fetch_hacking_offensive_security_2026 import STRONG_KW

    texts: list[str] = []
    hits = rows = dropped_short = 0
    per_page = []
    for off in offsets:
        d = _get("rows", dataset=dataset, config=config, split="train",
                 offset=off, length=ROWS_PER_PAGE)
        time.sleep(sleep)
        if not d:
            continue
        got = 0
        for item in d.get("rows", []):
            r = item.get("row", item)
            t = r.get(TEXT_FIELD) or ""
            if not isinstance(t, str) or len(t) < MIN_TEXT_CHARS:
                dropped_short += 1
                continue
            rows += 1
            got += 1
            texts.append(t)
            if STRONG_KW.search(t):
                hits += 1
        per_page.append(got)

    if rows == 0:
        print(f"  [{code}] 0 baris terkumpul", flush=True)
        return None

    toks, raw = meter.measure(texts)
    bpt = raw / toks if toks else 0.0
    tok_per_row = toks / rows
    bytes_per_row = raw / rows
    lo, hi = wilson(hits, rows)
    rate = hits / rows
    # Dua jalur estimasi pasokan, sengaja dipertahankan keduanya:
    #  * `num_bytes / bpt` memakai metadata config (bisa berisi byte Arrow,
    #    bukan byte teks — jadi ambigu);
    #  * `bytes_per_row * num_rows` hanya memakai yang benar-benar terukur
    #    pada baris sampel. Kalau keduanya jauh berbeda, metadata-nya yang
    #    tidak bisa dipercaya, dan kolom ini yang membuktikannya.
    raw_supply = n_bytes / bpt if bpt else 0.0
    raw_supply_rows = bytes_per_row * n_rows / bpt if bpt else 0.0
    rec = {
        "lang": lang, "code": code, "label": label,
        "dataset": dataset, "config": config,
        "num_rows_total": n_rows, "num_bytes": n_bytes,
        "sampled_pages": len(per_page), "sampled_rows": rows,
        "dropped_short": dropped_short,
        "hits": hits, "scan_rate": rate,
        "rate_lo": lo, "rate_hi": hi,
        "bytes_per_token": bpt, "tokens_per_row": tok_per_row,
        "bytes_per_row": bytes_per_row,
        "raw_supply_tokens": raw_supply,
        "raw_supply_tokens_rows": raw_supply_rows,
        "security_supply_tokens": rate * raw_supply_rows,
        "security_supply_lo": lo * raw_supply_rows,
        "security_supply_hi": hi * raw_supply_rows,
        "rows_needed_for_±25%": needs(n_rows, rate),
    }
    print(f"  [{code}] {rows:,} baris, {hits} cocok = {rate*100:.3f}% "
          f"[{lo*100:.3f}–{hi*100:.3f}%] | {bpt:.2f} B/tok, "
          f"{tok_per_row:,.0f} tok/baris | mentah "
          f"{raw_supply_rows/1e9:,.1f}B (meta {raw_supply/1e9:,.1f}B) | "
          f"pasokan keamanan {rate*raw_supply_rows/1e9:.2f}B", flush=True)
    return rec


# ---------------------------------------------------------------------------
# Laporan
# ---------------------------------------------------------------------------
def _live_gaps() -> dict[str, int]:
    """Kekurangan per bahasa, diambil dari `rebalance_hacking_budget` (Tabel G).

    Sengaja TIDAK disalin sebagai konstanta: pool bergerak setiap kali registry
    atau cache hasil berubah (`measure_pool()` memakai `usable_tokens`), dan
    salinan statis pernah membuat laporan memakai angka basi. Nilai cadangan di
    bawah hanya dipakai bila modul itu gagal diimpor.
    """
    try:
        import rebalance_hacking_budget as rb
        return {l: int(v) for l, v in rb.build(demand=True)["supply_gap"].items()}
    except Exception:
        return {"en": 1158, "ar": 2251, "ko": 2227,
                "ja": 2278, "zh": 1192, "id": 1199}


GAP_M = _live_gaps()


def emit(recs: list[dict]) -> str:
    by_lang: dict[str, list[dict]] = {}
    for r in recs:
        by_lang.setdefault(r["lang"], []).append(r)

    out = ["**Per korpus (detail)**", "",
           "| Bahasa | Korpus | Baris | Lolos | Laju | Selang 95% | "
           "B/tok | Mentah | Keamanan |",
           "| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |"]
    for lang in ["en", "ar", "ko", "ja", "zh", "id"]:
        for r in by_lang.get(lang, []):
            out.append(
                f"| `{lang}` | `{r['label']}` | `{r['sampled_rows']:,}` | "
                f"`{r['hits']}` | `{r['scan_rate']*100:.3f}%` | "
                f"`{r['rate_lo']*100:.3f}–{r['rate_hi']*100:.3f}%` | "
                f"`{r['bytes_per_token']:.2f}` | "
                f"`{r['raw_supply_tokens_rows']/1e9:,.1f}B` | "
                f"`{r['security_supply_tokens']/1e9:.2f}B` |")

    out += ["", "**Per bahasa (jumlah semua korpus `P2`)**", "",
            "| Bahasa | Korpus | Mentah | Keamanan (titik) | Keamanan (bawah) | "
            "Kekurangan | Margin | Cukup? |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |"]
    total_need = total_sec = total_lo = 0.0
    for lang in ["en", "ar", "ko", "ja", "zh", "id"]:
        rs = by_lang.get(lang, [])
        # `GAP_M` SUDAH merupakan kekurangan menuju pool `1,30 x target`
        # (Tabel G kolom "Kurang"), jadi TIDAK boleh dikali `1,30` lagi.
        need = GAP_M[lang] / 1000.0                   # kekurangan, miliar token
        if not rs:
            out.append(f"| `{lang}` | — | — | — | — | `{need:,.2f}B` | — | "
                       f"**belum diukur** |")
            continue
        raw = sum(r["raw_supply_tokens_rows"] for r in rs) / 1e9
        sec = sum(r["security_supply_tokens"] for r in rs) / 1e9
        sec_lo = sum(r["security_supply_lo"] for r in rs) / 1e9
        total_need += need
        total_sec += sec
        total_lo += sec_lo
        margin = sec / need
        verdict = ("✅" if sec_lo >= need else
                   "⚠️" if sec >= need else "❌")
        out.append(
            f"| `{lang}` | `{len(rs)}` | `{raw:,.1f}B` | `{sec:,.2f}B` | "
            f"`{sec_lo:,.2f}B` | `{need:,.2f}B` | `{margin:.2f}×` | {verdict} |")
    out.append(
        f"| **TOTAL** | `{len(recs)}` | — | **`{total_sec:,.2f}B`** | "
        f"**`{total_lo:,.2f}B`** | **`{total_need:,.2f}B`** | "
        f"**`{total_sec/total_need:.2f}×`** | "
        f"{'✅' if total_lo >= total_need else '⚠️' if total_sec >= total_need else '❌'} |")
    return "\n".join(out)


def selftest() -> int:
    ok = total = 0

    def chk(c: bool, m: str) -> None:
        nonlocal ok, total
        total += 1
        print(f"  {'PASS' if c else 'FAIL'}  {m}")
        if c:
            ok += 1

    chk(wilson(3, 1500)[0] < 0.001 and wilson(3, 1500)[1] > 0.005,
        "wilson 3/1500 lebar: selang mencakup >=8x rentang")
    lo, hi = wilson(0, 100)
    chk(lo == 0.0 and 0 < hi < 0.05, "wilson 0/100: batas bawah 0, atas kecil")
    lo, hi = wilson(50, 100)
    chk(abs((lo + hi) / 2 - 0.5) < 1e-9, "wilson 50/100 simetris di 0,5")
    chk(wilson(5, 0) == (0.0, 1.0), "wilson n=0 aman")
    chk(needs(0, 0.0) == 0, "needs p=0 tidak membagi nol")
    chk(needs(0, 0.02) > 1000, "laju 2% butuh >1000 baris untuk ±25%")

    offs = sample_offsets(10_000_000, 20, seed=7)
    chk(len(offs) == 20 and offs == sorted(offs), "offset unik & terurut")
    chk(offs[0] < 2_000_000 and offs[-1] > 8_000_000,
        "offset tersebar merata, bukan menumpuk di awal")
    chk(sample_offsets(10_000_000, 20, seed=7) == offs,
        "offset deterministik untuk seed sama")
    chk(sample_offsets(10_000_000, 20, seed=8) != offs,
        "seed berbeda -> sampel berbeda")
    chk(all(0 <= o <= 10_000_000 - ROWS_PER_PAGE for o in offs),
        "offset tidak melewati batas")
    small = sample_offsets(500, 20, seed=1)
    chk(len(small) == len(set(small)) and small[-1] <= 400,
        "config kecil ditangani tanpa offset ganda")

    try:
        m = Meter()
        toks, raw = m.measure(["ransomware attack on hospital", "恶意软件"])
        chk(toks > 0 and raw > 0, "tokenizer referensi menghitung token & byte")
        chk(Meter() is not None, "tokenizer bisa dibuat dua kali (idempoten)")
    except Exception as exc:
        chk(False, f"tokenizer referensi: {type(exc).__name__}: {exc}")

    from fetch_hacking_offensive_security_2026 import STRONG_KW
    chk(bool(STRONG_KW.search("a ransomware incident")), "STRONG_KW cocok EN")
    chk(bool(STRONG_KW.search("악성코드 분석")), "STRONG_KW cocok KO")
    chk(not STRONG_KW.search("레위기 6장 제사장"), "STRONG_KW menolak teks agama KO")

    chk({c[0] for c in CORPORA} == set(GAP_M),
        "keenam bahasa punya config ukur")
    chk(len({c[2] for c in CORPORA}) >= 2,
        "ada >=2 korpus (korpus kedua wajib untuk bahasa bermargin <1,0x)")
    from fetch_hacking_offensive_security_2026 import REGISTRY
    have = {(s.url, s.options.get("config")) for s in REGISTRY}
    unmapped = [(d, cfg) for _k, _l, _lab, d, cfg in CORPORA
                if (d, cfg) not in have
                and d != "HuggingFaceFW/fineweb"
                and not (d == "HuggingFaceFW/fineweb-2")]
    chk(not unmapped,
        f"semua dataset/config terdaftar di registry ({unmapped[:2]})")
    chk(len({(d, cfg) for _k, _l, _lab, d, cfg in CORPORA}) == len(CORPORA),
        "tidak ada config ganda di tabel CORPORA")

    # `GAP_M` harus berasal dari Tabel G, bukan salinan statis.
    import rebalance_hacking_budget as rb
    B = rb.build(demand=True)
    chk(GAP_M == {l: int(v) for l, v in B["supply_gap"].items()},
        "GAP_M mengikuti rebalance hidup (Tabel G kolom Kurang)")
    chk(set(GAP_M) == set(rb.LANGS), "GAP_M mencakup keenam bahasa")
    chk(all(v > 0 for v in GAP_M.values()),
        "semua bahasa masih kekurangan (kalau tidak, Tabel G usang)")

    print(f"\n{ok}/{total} selftest lulus")
    return 0 if ok == total else 1


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(
        description="Ukur laju filter domain & byte/token per config multi-bahasa.")
    ap.add_argument("--pages", type=int, default=20,
                    help="halaman 100 baris per config (default 20 = 2.000 baris)")
    ap.add_argument("--configs", default=",".join(sorted({c[0] for c in CORPORA})),
                    help="kode bahasa dipisah koma (default semua)")
    ap.add_argument("--corpora", default=",".join(sorted({c[2] for c in CORPORA})),
                    help="label korpus dipisah koma (default semua)")
    ap.add_argument("--sleep", type=float, default=0.7,
                    help="jeda antar permintaan, detik (default 0,7)")
    ap.add_argument("--seed", type=int, default=20270101)
    ap.add_argument("--out", default=str(OUT_JSON))
    ap.add_argument("--resume", action="store_true",
                    help="pakai record yang sudah ada di --out, ukur hanya yang belum")
    ap.add_argument("--from-json", action="store_true",
                    help="cetak ulang tabel dari JSON yang sudah ada")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    out_p = Path(args.out)

    def load_existing() -> list[dict]:
        if not out_p.exists():
            return []
        try:
            recs = json.loads(out_p.read_text(encoding="utf-8"))["records"]
        except Exception:
            return []
        for r in recs:
            r.setdefault("label", "hplt2" if r["config"] != "CC-MAIN-2024-10"
                         else "fineweb")
        return recs

    if args.from_json:
        recs = load_existing()
        if not recs:
            print(f"tidak ada {out_p}", file=sys.stderr)
            return 1
        print(emit(recs))
        return 0

    wanted = {c.strip() for c in args.configs.split(",") if c.strip()}
    labels = {c.strip() for c in args.corpora.split(",") if c.strip()}
    done = {(r["dataset"], r["config"]): r for r in load_existing()} \
        if args.resume else {}
    recs: list[dict] = list(done.values())
    meter = Meter()
    t0 = time.time()
    for code, lang, label, dataset, config in CORPORA:
        if code not in wanted or label not in labels:
            continue
        if (dataset, config) in done:
            print(f"\n=== {code}/{label} — sudah ada, dilewati", flush=True)
            continue
        print(f"\n=== {code}/{label} — {dataset} / {config}", flush=True)
        r = measure_config(meter, code, lang, label, dataset, config,
                           args.pages, args.sleep, args.seed)
        if r:
            recs.append(r)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(
                {"measured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                 "pages": args.pages, "sleep": args.sleep, "seed": args.seed,
                 "records": recs}, indent=2, ensure_ascii=False), encoding="utf-8")

    if not recs:
        print("tidak ada hasil", file=sys.stderr)
        return 1
    print(f"\n{len(recs)} record dalam {time.time()-t0:.0f}s -> {out_p}\n")
    print(emit(recs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
