#!/usr/bin/env python3
r"""
estimate_crawl_yield.py — berapa token NYATA dari situs yang akan di-crawl?

Masalah yang dipecahkan
-----------------------
Stage 4 registry berisi 21 situs dengan `est_tokens` ketik tangan
(`talos 45M`, `unit42 40M`, `securelist 40M`, ...). Angka itu tidak punya
dasar: tidak ada yang menghitung jumlah artikel maupun token per artikel.
Skrip ini menurunkannya dari dua hal yang bisa diukur:

1. **Jumlah artikel** — dari `sitemap.xml` (indeks -> sub-sitemap -> `<loc>`).
2. **Token per artikel** — dari sampel artikel nyata, teks diekstrak dengan
   pembuangan navigasi/script (`<p>`, `<li>`, `<pre>` saja).

Proyeksi: `artikel x token/artikel`.

Batas kejujuran
---------------
- Sitemap tidak selalu memuat semua arsip; angka ini **batas bawah**.
- Ekstraksi tanpa `trafilatura` lebih kasar (bisa menyertakan teks non-artikel).
- Sampel kecil: dipakai median, bukan rata-rata, agar satu halaman raksasa
  tidak menyeret estimasi.

Pemakaian
---------
    python3 scripts/estimate_crawl_yield.py --sitemap https://securelist.com/sitemap.xml
    python3 scripts/estimate_crawl_yield.py --preset registry
    python3 scripts/estimate_crawl_yield.py --selftest
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import convert_hacking_raw_to_supported as conv  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (compatible; corpus-research/1.0)"}
OUT_CACHE = SCRIPT_DIR.parent / "data" / "hacking_crawl_yield_cache.json"

PRESET = {
    "talos": "https://blog.talosintelligence.com/sitemap.xml",
    "unit42": "https://unit42.paloaltonetworks.com/sitemap.xml",
    "securelist": "https://securelist.com/sitemap.xml",
    "welivesecurity": "https://www.welivesecurity.com/sitemap.xml",
    "checkpoint_research": "https://research.checkpoint.com/sitemap.xml",
    "sans_isc": "https://isc.sans.edu/rssfeed.xml",
    "anquanke_zh": "https://www.anquanke.com/sitemap.xml",
    "xz_aliyun_zh": "https://xz.aliyun.com/sitemap.xml",
    "jpcert_ja": "https://www.jpcert.or.jp/sitemap.xml",
}

LOC_RE = re.compile(r"<loc>\s*([^<\s]+)\s*</loc>", re.I)


def fetch(url: str, timeout: int = 25) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers=UA),
                                    timeout=timeout) as r:
            raw = r.read()
            if r.headers.get("Content-Encoding") == "gzip":
                raw = gzip.decompress(raw)
            return r.status, raw.decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except Exception:
        return 0, ""


def collect_articles(index_url: str, max_submaps: int = 40) -> list[str]:
    """Indeks sitemap -> daftar URL artikel (satu level ekspansi)."""
    status, body = fetch(index_url)
    if status != 200:
        return []
    locs = LOC_RE.findall(body)
    subs = [u for u in locs if u.endswith((".xml", ".xml.gz"))]
    if not subs:
        return locs                      # sudah sitemap datar
    articles: list[str] = []
    for sub in subs[:max_submaps]:
        st, b = fetch(sub, timeout=40)
        if st != 200:
            continue
        articles.extend(LOC_RE.findall(b))
        time.sleep(0.2)
    return articles


def extract_text(html: str) -> str:
    """Ambil teks isi saja: <p>, <li>, <pre>. Buang nav/footer/script."""
    try:
        from bs4 import BeautifulSoup
    except Exception:
        return ""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside",
                     "form", "noscript", "svg"]):
        tag.decompose()
    chunks = []
    for el in soup.find_all(["p", "li", "pre", "h2", "h3"]):
        t = el.get_text(" ", strip=True)
        if len(t) >= 40:
            chunks.append(t)
    return "\n".join(chunks)


def measure_site(name: str, sitemap: str, sample: int, seed: int = 0) -> dict:
    articles = collect_articles(sitemap)
    if not articles:
        return {"name": name, "ok": False, "error": "sitemap kosong/tidak ada"}
    rng = random.Random(seed)
    pick = rng.sample(articles, min(sample, len(articles)))
    toks = []
    for url in pick:
        st, html = fetch(url, timeout=30)
        if st != 200 or not html:
            continue
        text = extract_text(html)
        if len(text) < 400:
            continue
        toks.append(conv.estimate_tokens(conv.sanitize_v4(text)))
        time.sleep(0.3)
    if not toks:
        return {"name": name, "ok": False, "error": "sampel gagal diekstrak",
                "articles": len(articles)}
    med = int(statistics.median(toks))
    return {"name": name, "ok": True, "sitemap": sitemap,
            "articles": len(articles), "sampled": len(toks),
            "median_tokens": med,
            "p90_tokens": int(sorted(toks)[int(0.9 * (len(toks) - 1))]),
            "projected_tokens": len(articles) * med,
            "measured_at": time.strftime("%Y-%m-%dT%H:%M:%S")}


def selftest() -> int:
    ok = total = 0

    def chk(cond: bool, msg: str) -> None:
        nonlocal ok, total
        total += 1
        ok += bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {msg}")

    idx = ("<?xml version='1.0'?><sitemapindex><sitemap><loc>"
           "https://x/a.xml</loc></sitemap></sitemapindex>")
    chk(len(LOC_RE.findall(idx)) == 1, "parse sitemapindex")
    flat = "<urlset><url><loc>https://x/post-1</loc></url></urlset>"
    chk(LOC_RE.findall(flat) == ["https://x/post-1"], "parse sitemap datar")

    html = ("<html><body><nav>menu</nav><p>" + "kata " * 100 + "</p>"
            "<script>x</script><li>" + "hal " * 60 + "</li></body></html>")
    txt = extract_text(html)
    chk("menu" not in txt and "x" != txt, "nav/script dibuang")
    chk(len(txt) > 200, "teks isi terambil")

    toks = [100, 120, 5000]
    chk(statistics.median(toks) == 120, "median tahan outlier")
    print(f"\n{ok}/{total} selftest lulus")
    return 0 if ok == total else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sitemap")
    ap.add_argument("--name", default=None)
    ap.add_argument("--preset", choices=["registry"])
    ap.add_argument("--sample", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest()

    jobs: list[tuple[str, str]] = []
    if args.preset == "registry":
        jobs = list(PRESET.items())
    elif args.sitemap:
        jobs = [(args.name or args.sitemap.split("/")[2], args.sitemap)]
    else:
        ap.error("butuh --sitemap atau --preset registry atau --selftest")

    cache: dict = {}
    if OUT_CACHE.exists():
        try:
            cache = json.loads(OUT_CACHE.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    print(f"{'site':24s} {'artikel':>8s} {'sampel':>7s} {'med tkn':>8s} "
          f"{'proyeksi':>10s}")
    grand = 0
    for name, url in jobs:
        rec = measure_site(name, url, args.sample, args.seed)
        if not rec.get("ok"):
            print(f"{name:24s} {'-':>8s} {'-':>7s} {'-':>8s} GAGAL: "
                  f"{rec.get('error', '?')}")
            cache[name] = rec
            continue
        grand += rec["projected_tokens"]
        cache[name] = rec
        print(f"{name:24s} {rec['articles']:8d} {rec['sampled']:7d} "
              f"{rec['median_tokens']:8d} {rec['projected_tokens']/1e6:8.1f}M")
    OUT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    OUT_CACHE.write_text(json.dumps(cache, indent=2, ensure_ascii=False),
                         encoding="utf-8")
    print("-" * 66)
    print(f"total proyeksi {len(jobs)} situs: {grand/1e6:.1f}M token "
          f"({grand/1e9:.3f}B)")
    print(f"cache: {OUT_CACHE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
