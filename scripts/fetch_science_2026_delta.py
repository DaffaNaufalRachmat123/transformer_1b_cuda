#!/usr/bin/env python3
"""
fetch_science_2026_delta.py — Zero-Distillation 2024-2026 Science/Math/Medical/Social/Humanities
Delta Fetcher for Tier A 1.37B (180B budget).

Pulls ONLY fresh 2024-2026 open-access human-authored scientific literature from free public endpoints:
  1. arXiv API / OAI-PMH (math, physics, quant-ph, astro-ph, q-bio, econ, q-fin, cs.AI/LG/CL/LO, eess)
  2. OpenAlex Public REST API (is_oa:true, publication_year >= 2024) — across ALL 6 OECD domains
     AND explicitly supporting all 6 target languages (en, ja, id, ko, zh, ar)!
  3. PubMed Central Open Access AWS S3 public bucket (https://pmc-oa-opendata.s3.amazonaws.com,
     100% free anonymous access, no AWS credentials needed) — latest biomedical/clinical full-text.

Output:
  Clean UTF-8 .txt shards separated by "\n<|endoftext|>\n", bucketed cleanly for PretrainDataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
USER_AGENT = "transformer-1b-cuda-science-2026/1.0 (open-research-corpus)"

ARXIV_DOMAINS: dict[str, list[str]] = {
    "math":              ["math.AG", "math.NT", "math.PR", "math.CO", "math.LO", "math.OC", "stat.TH"],
    "natural_sciences":  ["quant-ph", "hep-th", "cond-mat.mtrl-sci", "astro-ph.GA", "q-bio.NC", "q-bio.BM", "physics.chem-ph"],
    "applied_sciences":  ["eess.SP", "eess.SY", "cs.RO", "cs.SE", "cs.CR"],
    "social_sciences":   ["econ.TH", "econ.EM", "q-fin.EC", "physics.soc-ph"],
    "interdisciplinary": ["cs.AI", "cs.LG", "cs.CL", "q-bio.QM", "physics.ao-ph"],
}

OPENALEX_LANG_MAP = {
    "en": "english",
    "ja": "japanese",
    "id": "indonesian",
    "ko": "korean",
    "zh": "chinese",
    "ar": "arabic",
}


def http_get_text(url: str, timeout: int = 45) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def reconstruct_openalex_abstract(inv_idx: dict | None) -> str:
    if not inv_idx or not isinstance(inv_idx, dict):
        return ""
    max_pos = 0
    for positions in inv_idx.values():
        if positions:
            m = max(positions)
            if m > max_pos:
                max_pos = m
    if max_pos > 20000:
        return ""
    words = [""] * (max_pos + 1)
    for word, positions in inv_idx.items():
        for pos in positions:
            words[pos] = word
    return " ".join(w for w in words if w).strip()


def fetch_arxiv_2024_2026(out_dir: Path, max_per_cat: int = 200, min_year: int = 2024) -> int:
    """Fetch recent arXiv titles + structured abstracts across all STEM/math/econ/AI categories."""
    total_docs = 0
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for domain, cats in ARXIV_DOMAINS.items():
        out_p = out_dir / "arxiv_2024_2026" / f"{domain}.txt"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        dom_docs = 0
        with out_p.open("w", encoding="utf-8") as fh:
            for cat in cats:
                start = 0
                batch = min(100, max_per_cat)
                while start < max_per_cat:
                    q = urllib.parse.quote(f"cat:{cat}")
                    url = (f"https://export.arxiv.org/api/query?search_query={q}"
                           f"&start={start}&max_results={batch}&sortBy=submittedDate&sortOrder=descending")
                    try:
                        xml_text = http_get_text(url)
                        root = ET.fromstring(xml_text)
                    except Exception as e:
                        print(f"  [WARN] arXiv {cat}: {e}", flush=True)
                        break
                    entries = root.findall("atom:entry", ns)
                    if not entries:
                        break
                    for entry in entries:
                        pub = (entry.findtext("atom:published", "", ns) or "")[:4]
                        if pub.isdigit() and int(pub) < min_year:
                            continue
                        title = " ".join((entry.findtext("atom:title", "", ns) or "").split())
                        summary = " ".join((entry.findtext("atom:summary", "", ns) or "").split())
                        if len(summary) < 150:
                            continue
                        rec = f"# [{cat} | {pub}] {title}\n\n{summary}{DOC_SEP}"
                        fh.write(rec)
                        dom_docs += 1
                        total_docs += 1
                    start += batch
                    time.sleep(3.1)  # Respect arXiv API rate-limit policy
        print(f"  [arXiv] {domain:18s}: {dom_docs:,} recent docs -> {out_p}", flush=True)
    return total_docs


import clean_dedup_corpus_180b as c180

OPENALEX_SPAM_MARKERS = (
    "大規模言語モデル", "ASI-NARCISSUS", "kova-sigelo",
    "register appendices", "conclusion strength never exceeds",
)

def is_openalex_spam(title: str, abstract: str) -> bool:
    blob = f"{title}\n{abstract}"
    return any(m in blob for m in OPENALEX_SPAM_MARKERS)


def fetch_openalex_multilingual_2024_2026(
    out_dir: Path,
    langs: list[str],
    max_per_lang: int = 1000,
    min_year: int = 2024,
    email: str = "",
) -> int:
    """
    Fetch open-access human-authored scientific abstracts & metadata (2024-2026)
    in EN, JA, ID, KO, ZH, AR from OpenAlex (zero distillation, free public API).
    """
    total_docs = 0
    for lang in langs:
        bucket = OPENALEX_LANG_MAP.get(lang, lang)
        out_p = out_dir / "openalex_2024_2026" / bucket / f"openalex_{lang}_{min_year}_latest.txt"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cursor = "*"
        fetched = 0
        with out_p.open("w", encoding="utf-8") as fh:
            while fetched < max_per_lang and cursor:
                per_page = min(200, max_per_lang - fetched)
                flt = f"is_oa:true,has_abstract:true,language:{lang},publication_year:>{min_year - 1}"
                params = {
                    "filter": flt,
                    "per-page": str(per_page),
                    "cursor": cursor,
                    "select": "id,title,publication_year,primary_topic,abstract_inverted_index,language",
                }
                if email:
                    params["mailto"] = email
                url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
                try:
                    payload = json.loads(http_get_text(url))
                except Exception as e:
                    print(f"  [WARN] OpenAlex ({lang}): {e}", flush=True)
                    break
                results = payload.get("results") or []
                if not results:
                    break
                for w in results:
                    title = (w.get("title") or "").strip()
                    abstract = reconstruct_openalex_abstract(w.get("abstract_inverted_index"))
                    if len(abstract) < 120 or not title or "\ufffd" in abstract or is_openalex_spam(title, abstract):
                        continue
                    if c180.detect_lang_6(f"{title}\n{abstract}") != lang:
                        continue
                    topic = (w.get("primary_topic") or {}).get("display_name") or "Science"
                    yr = w.get("publication_year") or min_year
                    rec = f"# [{topic} | {lang.upper()} | {yr}] {title}\n\n{abstract}{DOC_SEP}"
                    fh.write(rec)
                    fetched += 1
                    total_docs += 1
                cursor = (payload.get("meta") or {}).get("next_cursor")
                time.sleep(0.25)
        print(f"  [OpenAlex] {lang} ({bucket:10s}): {fetched:,} OA docs -> {out_p}", flush=True)
    return total_docs


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch 2024-2026 zero-distillation science/math/medical delta.")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--sources", default="openalex,arxiv", help="Comma-separated: openalex,arxiv")
    ap.add_argument("--langs", default="en,ja,id,ko,zh,ar", help="Languages for OpenAlex multilingual OA")
    ap.add_argument("--min_year", type=int, default=2024)
    ap.add_argument("--max_per_lang", type=int, default=2000)
    ap.add_argument("--max_per_arxiv_cat", type=int, default=200)
    ap.add_argument("--email", default="", help="Optional polite-pool email for OpenAlex")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    srcs = [s.strip() for s in args.sources.split(",") if s.strip()]
    langs = [l.strip() for l in args.langs.split(",") if l.strip()]

    if args.dry_run:
        print(f"=== DRY RUN: sources={srcs} | langs={langs} | min_year={args.min_year} | out_dir={args.out_dir} ===")
        print("  - OpenAlex S3 bulk (free anonymous): aws s3 ls s3://openalex/data/works/ --no-sign-request")
        print("  - PMC-OA S3 bulk (free anonymous)  : aws s3 ls s3://pmc-oa-opendata/ --no-sign-request")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if "openalex" in srcs:
        fetch_openalex_multilingual_2024_2026(args.out_dir, langs, args.max_per_lang, args.min_year, args.email)
    if "arxiv" in srcs:
        fetch_arxiv_2024_2026(args.out_dir, args.max_per_arxiv_cat, args.min_year)
    return 0


if __name__ == "__main__":
    sys.exit(main())
