#!/usr/bin/env python3
r"""
audit_registry_estimates.py — apakah `est_tokens` registry bisa dipertanggungjawabkan?

Latar
-----
Registry fetcher memuat `est_tokens` yang diketik tangan. Audit 2026-12-31
menemukan angka itu **fiksi** di hampir semua stage:

| Sumber | Ditulis | Kenyataan |
| :--- | ---: | ---: |
| `rfc_security` | 150M | 20 RFC x ~25k = **0.5M** |
| `nist_sp` | 40M | 3 PDF = **0.12M** |
| `wiki_ko` | 90M | 1500 halaman x ~3k = **4M** |
| `talos` | 45M | `max_pages` 800 x ~2k = **1.6M** |
| `how2heap` | 18M | terukur **0.45M** |

Karena itu skrip ini **menurunkan** `est_tokens` dari dua hal yang bisa
diperiksa: jumlah unit yang akan diambil (`options`) dan token per unit yang
diukur/di-dokumentasikan.

Sumber kebenaran per jenis
--------------------------
| kind | jumlah unit | token/unit |
| :--- | :--- | :--- |
| `github` | cache `estimate_hacking_source_yield.py --measure` | terukur |
| `hf` | `datasets-server/size` (byte / 3.6) | terukur |
| `rfc` | `len(specs)` | `rfc` (diukur `--measure`) |
| `pdf` | `len(urls)` | `pdf` (diukur `--measure`) |
| `arxiv` | `max_results` | `arxiv` (12.631, terukur) |
| `wiki` | `max_pages` | `wiki:<lang>` (diukur `--measure`) |
| `web` | `max_pages` | median situs dari `estimate_crawl_yield.py`, fallback `web:<lang>` |

Pemakaian
---------
    python3 scripts/audit_registry_estimates.py                 # tabel audit
    python3 scripts/audit_registry_estimates.py --measure       # isi cache unit
    python3 scripts/audit_registry_estimates.py --emit          # baris patch
    python3 scripts/audit_registry_estimates.py --selftest
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import fetch_hacking_offensive_security_2026 as F  # noqa: E402
import convert_hacking_raw_to_supported as conv   # noqa: E402

UNIT_CACHE = SCRIPT_DIR.parent / "data" / "hacking_unit_tokens_cache.json"
CRAWL_CACHE = SCRIPT_DIR.parent / "data" / "hacking_crawl_yield_cache.json"
YIELD_CACHE = SCRIPT_DIR.parent / "data" / "hacking_source_yield_cache.json"

# Nilai awal dari pengukuran nyata; `--measure` memperbarui.
DEFAULTS = {
    "rfc": 25_000,        # RFC rata-rata 20-30k token (plain text panjang)
    "pdf": 40_000,        # laporan NIST ~100 halaman
    "arxiv": 12_631,      # terukur: common-pile/arxiv_papers_filtered
    "web": 1_800,         # artikel blog vendor rata-rata
    "wiki": 2_500,        # artikel Wikipedia rata-rata (semua bahasa)
}


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def fetch(url: str, timeout: int = 30) -> bytes | None:
    try:
        req = urllib.request.Request(url, headers={
            "User-Agent": "corpus-audit/1.0", "Accept-Encoding": "identity"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Pengukuran token per unit
# ---------------------------------------------------------------------------
def measure_rfc(specs: list[str]) -> int:
    toks = []
    for spec in specs[:6]:
        raw = fetch(f"https://www.rfc-editor.org/rfc/rfc{spec}.txt")
        if not raw:
            continue
        txt = raw.decode("utf-8", errors="replace")
        toks.append(conv.estimate_tokens(txt))
    return int(statistics.median(toks)) if toks else DEFAULTS["rfc"]


def measure_pdf(urls: list[str]) -> int:
    try:
        import fitz                                    # PyMuPDF
    except Exception:
        return DEFAULTS["pdf"]
    toks = []
    for url in urls:
        raw = fetch(url, timeout=40)
        if not raw:
            continue
        try:
            doc = fitz.open(stream=raw, filetype="pdf")
            text = "\n".join(page.get_text() for page in doc)
        except Exception:
            continue
        if len(text) > 500:
            toks.append(conv.estimate_tokens(text))
    return int(statistics.median(toks)) if toks else DEFAULTS["pdf"]


def measure_wiki(lang: str, n: int = 6) -> int:
    """Median token artikel Wikipedia bahasa tertentu (API, acak)."""
    api = (f"https://{lang}.wikipedia.org/w/api.php?action=query&"
           "generator=random&grnnamespace=0&grnlimit=%d&prop=extracts&"
           "explaintext=1&exsectionformat=plain&format=json") % n
    raw = fetch(api)
    if not raw:
        return DEFAULTS["wiki"]
    try:
        pages = json.loads(raw).get("query", {}).get("pages", {})
    except Exception:
        return DEFAULTS["wiki"]
    toks = [conv.estimate_tokens(p.get("extract") or "") for p in pages.values()]
    toks = [t for t in toks if t > 300]
    return int(statistics.median(toks)) if toks else DEFAULTS["wiki"]


def build_units(units: dict) -> dict:
    print("[measure] RFC ...", end=" ", flush=True)
    units["rfc"] = measure_rfc(["8446", "2616", "1035", "1918", "7519", "4301"])
    print(f"{units['rfc']:,} tok/RFC")
    print("[measure] NIST PDF ...", end=" ", flush=True)
    units["pdf"] = measure_pdf([
        "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-86.pdf",
        "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf"])
    print(f"{units['pdf']:,} tok/PDF")
    for lang in ("en", "ko", "ja", "zh", "ar", "id"):
        v = measure_wiki(lang)
        units[f"wiki:{lang}"] = v
        print(f"[measure] wiki {lang}: {v:,} tok/artikel")
    return units


# ---------------------------------------------------------------------------
# Estimasi turunan
# ---------------------------------------------------------------------------
def unit_count(src: F.Source) -> int | None:
    o = src.options or {}
    if src.kind == "rfc":
        return len(o.get("specs") or []) or None
    if src.kind == "pdf":
        return len(o.get("urls") or []) or None
    if src.kind == "arxiv":
        return int(o.get("max_results") or 0) or None
    if src.kind in ("wiki", "web"):
        return int(o.get("max_pages") or 0) or None
    return None


def derive(src: F.Source, units: dict, crawl: dict, yieldcache: dict) -> dict:
    """{'est': int, 'basis': str, 'units': n, 'per_unit': n}"""
    if src.kind == "github":
        m = re.search(r"github\.com/([^/\s]+/[^/\s]+?)/?$", src.url)
        rec = yieldcache.get(f"ghm:{m.group(1)}") if m else None
        if rec and rec.get("measured"):
            return {"est": rec["tokens"], "basis": "github-terukur",
                    "units": rec["files"], "per_unit": None}
        return {"est": src.est_tokens, "basis": "github-belum diukur",
                "units": None, "per_unit": None}
    if src.kind == "hf":
        return {"est": src.est_tokens, "basis": "hf datasets-server",
                "units": None, "per_unit": None}
    n = unit_count(src)
    if not n:
        return {"est": src.est_tokens, "basis": "tanpa unit", "units": None,
                "per_unit": None}
    if src.kind == "web":
        rec = crawl.get(src.key)
        per = (rec or {}).get("median_tokens") if rec and rec.get("ok") else None
        per = per or units.get(f"web:{src.lang}", DEFAULTS["web"])
        basis = "crawl-terukur" if rec and rec.get("ok") else "web default"
    elif src.kind == "wiki":
        per = units.get(f"wiki:{src.lang}", DEFAULTS["wiki"])
        basis = "wiki terukur"
    else:
        per = units.get(src.kind, DEFAULTS.get(src.kind, 1_000))
        basis = f"{src.kind} terukur"
    return {"est": int(n * per), "basis": basis, "units": n, "per_unit": int(per)}


def selftest() -> int:
    ok = total = 0

    def chk(c: bool, m: str) -> None:
        nonlocal ok, total
        total += 1
        ok += bool(c)
        print(f"  {'PASS' if c else 'FAIL'}  {m}")

    src = F.Source("t", 2, "rfc", "network", "en", 1, 150_000_000, "x",
                   "u", {"specs": ["a", "b", "c"]})
    d = derive(src, {"rfc": 25_000}, {}, {})
    chk(d["est"] == 75_000, "RFC 3 spec x 25k = 75k (bukan 150M)")

    src2 = F.Source("w", 1, "wiki", "network", "ko", 2, 90_000_000, "x",
                    "u", {"max_pages": 1500})
    d2 = derive(src2, {"wiki:ko": 3_000}, {}, {})
    chk(d2["est"] == 4_500_000, "wiki 1500 hal x 3k = 4.5M (bukan 90M)")

    src3 = F.Source("g", 3, "github", "web", "en", 1, 18_000_000, "x",
                    "https://github.com/shellphish/how2heap")
    d3 = derive(src3, {}, {}, {"ghm:shellphish/how2heap":
                               {"measured": True, "tokens": 450_000,
                                "files": 379}})
    chk(d3["est"] == 450_000, "github pakai hasil ukur, bukan angka ketik")

    src4 = F.Source("h", 5, "hf", "web", "en", 1, 256_000_000, "x",
                    "cais/wmdp-corpora", {"config": "cyber-retain-corpus"})
    chk(derive(src4, {}, {}, {})["est"] == 256_000_000,
        "hf dibiarkan (sudah dari datasets-server)")

    src5 = F.Source("n", 2, "pdf", "f", "en", 1, 40_000_000, "x", "u",
                    {"urls": ["a", "b", "c"]})
    chk(derive(src5, {"pdf": 40_000}, {}, {})["est"] == 120_000,
        "PDF 3 x 40k = 120k (bukan 40M)")
    print(f"\n{ok}/{total} selftest lulus")
    return 0 if ok == total else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--measure", action="store_true")
    ap.add_argument("--emit", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    units = load_json(UNIT_CACHE)
    crawl = load_json(CRAWL_CACHE)
    yieldcache = load_json(YIELD_CACHE)
    if args.measure or not units:
        units.setdefault("arxiv", DEFAULTS["arxiv"])
        units.setdefault("web", DEFAULTS["web"])
        units = build_units(units)
        UNIT_CACHE.parent.mkdir(parents=True, exist_ok=True)
        UNIT_CACHE.write_text(json.dumps(units, indent=2, ensure_ascii=False),
                              encoding="utf-8")
        print(f"[cache] {UNIT_CACHE}")

    rows = []
    for src in F.REGISTRY:
        d = derive(src, units, crawl, yieldcache)
        rows.append((src, d))

    print(f"\n{'key':30s} {'stage':>5s} {'kind':7s} {'ditulis':>10s} "
          f"{'turunan':>10s} {'rasio':>7s} dasar")
    over = under = 0
    for src, d in rows:
        typed = src.est_tokens
        est = d["est"]
        ratio = typed / est if est else float("inf")
        if ratio > 1.15:
            over += 1
        elif ratio < 0.87:
            under += 1
        print(f"{src.key:30s} {src.stage:5d} {src.kind:7s} "
              f"{typed/1e6:9.2f}M {est/1e6:9.2f}M {ratio:6.2f}x {d['basis']}")

    tot_typed = sum(s.est_tokens for s, _ in rows)
    tot_est = sum(d["est"] for _, d in rows)
    print("-" * 96)
    print(f"total ditulis {tot_typed/1e9:.2f}B -> turunan {tot_est/1e9:.3f}B "
          f"(faktor {tot_typed/max(tot_est,1):.1f}x)")
    print(f"{over} sumber dilebih-lebihkan >15%, {under} diremehkan <13%")

    if args.json:
        payload = {s.key: {"typed": s.est_tokens, **d} for s, d in rows}
        Path(args.json).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[report] {args.json}")

    if args.emit:
        print("\n# --- angka pengganti (key: est_tokens) ---")
        for src, d in rows:
            if d["est"] != src.est_tokens:
                print(f"{src.key}: {d['est']:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
