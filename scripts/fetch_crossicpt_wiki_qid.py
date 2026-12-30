#!/usr/bin/env python3
"""fetch_crossicpt_wiki_qid.py — Fetch 100% human-authored 6-language comparable Wikipedia articles by Wikidata QID.

Zero synthetic translation / zero LLM distillation:
  - Collects curated domain-tagged topics from Wikipedia Vital Articles Level 4 across 6 domains:
      science, technology, math, history, geography, humanities
  - Resolves official Wikidata QIDs (`Q[0-9]+`) and official Wikimedia `langlinks` across
    EN, JA, ID, KO, ZH, AR.
  - Batch-fetches human-authored plain-text extracts (`--mode intro_batch` for fast, clean
    multi-paragraph lead sections ideal for 4K-16K SWA-aware CrossIC-PT, or `--mode full_article`
    for 32K-128K long-context full articles).
  - Enforces HOLDOUT_BENCHMARK_DENYLIST and QID deduplication.
  - Writes canonical JSONL to `data/crossic_pt_corpus/wiki_qid_6lang_comparable.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import LANGS  # noqa: E402
from build_crosslingual_bridges_6lang import is_denied_suite_or_title  # noqa: E402

USER_AGENT = "transformer-1b-cuda-crossicpt/1.0 (https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda)"
TARGET_LANGS = ("ja", "id", "ko", "zh", "ar")

VITAL_L4_PAGES: list[tuple[str, str]] = [
    ("science", "Wikipedia:Vital articles/Level/4/Physical sciences"),
    ("science", "Wikipedia:Vital articles/Level/4/Biological and health sciences"),
    ("medicine", "Wikipedia:Vital articles/Level/5/Biological and health sciences/Health"),
    ("medicine", "Outline of medicine"),
    ("technology", "Wikipedia:Vital articles/Level/4/Technology"),
    ("cybersec", "Outline of computer security"),
    ("cybersec", "Outline of cryptography"),
    ("math", "Wikipedia:Vital articles/Level/4/Mathematics"),
    ("history", "Wikipedia:Vital articles/Level/4/History"),
    ("geography", "Wikipedia:Vital articles/Level/4/Geography"),
    ("humanities", "Wikipedia:Vital articles/Level/4/Philosophy and religion"),
    ("humanities", "Wikipedia:Vital articles/Level/4/Society and social sciences"),
    ("humanities", "Wikipedia:Vital articles/Level/4/Arts"),
]

# Guaranteed high-coverage 6-language seed titles for specialized Stage-3/4 domains
# (ensures medicine & cybersec always yield rich multilingual QIDs alongside Vital/Outline crawls).
CURATED_DOMAIN_SEEDS: dict[str, list[str]] = {
    "medicine": [
        "Antibiotic", "Vaccine", "Insulin", "Hypertension", "Diabetes", "Asthma",
        "Tuberculosis", "Malaria", "Influenza", "Pneumonia", "Myocardial infarction",
        "Stroke", "Cancer", "Immune system", "Hemoglobin", "DNA", "RNA", "Virus",
        "Bacteria", "Pathogen", "Pharmacology", "Surgery", "Anesthesia", "Electrocardiography",
        "Magnetic resonance imaging", "Chemotherapy", "Kidney", "Liver", "Heart", "Lung",
        "Brain", "Neuron", "Red blood cell", "White blood cell", "Platelet", "Inflammation",
        "Allergy", "Anemia", "Hepatitis", "Dengue fever", "Cholera", "Sepsis",
    ],
    "cybersec": [
        "Computer security", "Cryptography", "Public-key cryptography", "Transport Layer Security",
        "Advanced Encryption Standard", "RSA (cryptosystem)", "SHA-2", "Digital signature",
        "Firewall (computing)", "SQL injection", "Cross-site scripting", "Buffer overflow",
        "Phishing", "Malware", "Ransomware", "Trojan horse (computing)", "Computer worm",
        "Denial-of-service attack", "Man-in-the-middle attack", "Zero-day (computing)",
        "Virtual private network", "Multi-factor authentication", "OAuth", "Kerberos (protocol)",
        "Domain Name System Security Extensions", "Intrusion detection system",
        "Penetration test", "Vulnerability (computing)", "Access control", "HTTPS",
        "Secure Shell", "Hash function", "Elliptic-curve cryptography", "Side-channel attack",
    ],
}

ALL_DOMAINS: tuple[str, ...] = (
    "science", "medicine", "technology", "cybersec", "math", "history", "geography", "humanities",
)


def http_get_json(url: str, timeout: int = 25, retries: int = 3) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8", errors="replace"))
        except Exception as e:
            last_err = e
            time.sleep(0.6 * (attempt + 1))
    raise RuntimeError(f"HTTP failed after {retries} attempts: {url} ({last_err})")


def fetch_vital_links(page_title: str, limit: int = 500) -> list[str]:
    titles: list[str] = []
    cont: dict[str, str] = {}
    while len(titles) < limit:
        params = {
            "action": "query",
            "titles": page_title,
            "redirects": "1",
            "prop": "links",
            "plnamespace": "0",
            "pllimit": str(min(500, limit - len(titles))),
            "format": "json",
        }
        params.update(cont)
        url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
        data = http_get_json(url)
        pages = (data.get("query") or {}).get("pages") or {}
        for p in pages.values():
            for lk in p.get("links") or []:
                t = str(lk.get("title") or "").strip()
                if t and not is_denied_suite_or_title(t):
                    titles.append(t)
        if "continue" in data and "plcontinue" in data["continue"]:
            cont = {"plcontinue": data["continue"]["plcontinue"]}
        else:
            break
    return titles[:limit]


def resolve_qids_and_langlinks(en_titles: list[str]) -> list[dict[str, Any]]:
    """Batch-query English Wikipedia for Wikidata QID + official langlinks in JA/ID/KO/ZH/AR."""
    resolved: list[dict[str, Any]] = []
    # 20 titles per batch keeps langlinks pagination tiny
    for i in range(0, len(en_titles), 20):
        batch = en_titles[i : i + 20]
        # Accumulate pages across langlinks continuations
        acc_pages: dict[str, dict[str, Any]] = {}
        norm_map: dict[str, str] = {}
        redir_map: dict[str, str] = {}
        cont: dict[str, str] = {}
        while True:
            params = {
                "action": "query",
                "titles": "|".join(batch),
                "redirects": "1",
                "prop": "pageprops|langlinks",
                "ppprop": "wikibase_item",
                "lllimit": "500",
                "format": "json",
            }
            params.update(cont)
            url = "https://en.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
            try:
                data = http_get_json(url)
            except Exception as e:
                print(f"  [WARN] resolve batch {i}: {e}", flush=True)
                break
            q = data.get("query") or {}
            for n in q.get("normalized") or []:
                norm_map[n["from"]] = n["to"]
            for r in q.get("redirects") or []:
                redir_map[r["from"]] = r["to"]
            pages = q.get("pages") or {}
            for pid, p in pages.items():
                if int(pid) < 0:
                    continue
                cur = acc_pages.setdefault(
                    pid,
                    {
                        "title": p.get("title", ""),
                        "qid": (p.get("pageprops") or {}).get("wikibase_item", ""),
                        "langlinks": {},
                    },
                )
                if not cur["qid"]:
                    cur["qid"] = (p.get("pageprops") or {}).get("wikibase_item", "")
                for ll in p.get("langlinks") or []:
                    lg = ll.get("lang")
                    if lg in TARGET_LANGS and ll.get("*"):
                        cur["langlinks"][lg] = ll["*"]
            if "continue" in data and "llcontinue" in data["continue"]:
                cont = {"llcontinue": data["continue"]["llcontinue"]}
            else:
                break
        # Map canonical title back to all requested source titles (handles redirects cleanly)
        rev_aliases: dict[str, list[str]] = {}
        for orig in batch:
            cur_t = norm_map.get(orig, orig)
            cur_t = redir_map.get(cur_t, cur_t)
            rev_aliases.setdefault(cur_t, []).append(orig)
        for p in acc_pages.values():
            qid = str(p.get("qid") or "").strip()
            if not (qid.startswith("Q") and qid[1:].isdigit()):
                continue
            titles_map = {"en": p["title"]}
            titles_map.update(p["langlinks"])
            resolved.append({
                "qid": qid,
                "titles": titles_map,
                "aliases": rev_aliases.get(p["title"], []),
            })
        time.sleep(0.08)
    return resolved


def fetch_intro_batch(lang: str, titles: list[str]) -> dict[str, str]:
    """Fetch up to 20 human-authored plain-text lead extracts in one API request."""
    out: dict[str, str] = {}
    if not titles:
        return out
    params = {
        "action": "query",
        "titles": "|".join(titles),
        "redirects": "1",
        "prop": "extracts",
        "exintro": "1",
        "explaintext": "1",
        "exlimit": "20",
        "format": "json",
    }
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    data = http_get_json(url)
    # Map normalized/redirected titles back to requested titles
    q = data.get("query") or {}
    norm_map = {n["from"]: n["to"] for n in (q.get("normalized") or [])}
    redir_map = {r["from"]: r["to"] for r in (q.get("redirects") or [])}
    by_final: dict[str, str] = {}
    for p in (q.get("pages") or {}).values():
        t = p.get("title", "")
        ext = (p.get("extract") or "").strip()
        if t and len(ext) >= 140:
            by_final[t] = ext
    for orig in titles:
        cur = norm_map.get(orig, orig)
        cur = redir_map.get(cur, cur)
        if cur in by_final:
            out[orig] = by_final[cur]
    return out


def fetch_full_article_one(lang: str, title: str, max_chars: int = 18000) -> str:
    params = {
        "action": "query",
        "titles": title,
        "redirects": "1",
        "prop": "extracts",
        "explaintext": "1",
        "format": "json",
    }
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    data = http_get_json(url)
    for p in ((data.get("query") or {}).get("pages") or {}).values():
        ext = (p.get("extract") or "").strip()
        # Strip trailing References/External links/See also sections cleanly
        for marker in ("\n== See also ==", "\n== References ==", "\n== External links ==", "\n== Notes =="):
            pos = ext.find(marker)
            if pos > 400:
                ext = ext[:pos].strip()
        if len(ext) >= 200:
            return ext[:max_chars].strip()
    return ""


def main() -> int:
    ap = argparse.ArgumentParser(description="Fetch 6-language human-authored Wikipedia QID comparable corpus.")
    ap.add_argument("--out", type=Path, default=Path("data/crossic_pt_corpus/wiki_qid_6lang_comparable.jsonl"))
    ap.add_argument("--mode", choices=["intro_batch", "full_article"], default="intro_batch")
    ap.add_argument("--per_domain_candidates", type=int, default=320)
    ap.add_argument("--max_topics", type=int, default=1200)
    ap.add_argument("--min_langs", type=int, default=5, help="Minimum languages per QID (5 or 6)")
    ap.add_argument("--min_chars", type=int, default=160)
    ap.add_argument(
        "--domains",
        default="",
        help="Optional comma-separated subset of domains (e.g. 'medicine,cybersec'; default = all 8 domains)",
    )
    args = ap.parse_args()

    allowed_domains = (
        [d.strip().lower() for d in args.domains.split(",") if d.strip()]
        if args.domains.strip()
        else list(ALL_DOMAINS)
    )
    bad_doms = [d for d in allowed_domains if d not in ALL_DOMAINS]
    if bad_doms:
        raise SystemExit(f"Unknown --domains: {bad_doms} (valid: {list(ALL_DOMAINS)})")

    out_path = args.out if args.out.is_absolute() else (ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    existing_qids: set[str] = set()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    existing_qids.add(json.loads(ln)["qid"])
                except Exception:
                    pass
    print(f"[CROSSIC-WIKI] Existing QIDs in {out_path}: {len(existing_qids)} | target domains={allowed_domains}", flush=True)

    # 1. Gather balanced candidate titles across all selected domains (curated seeds first, then Vital/Outline links)
    domain_titles: dict[str, list[str]] = {}
    seen_titles: set[str] = set()
    for dom in allowed_domains:
        bucket = domain_titles.setdefault(dom, [])
        for seed_t in CURATED_DOMAIN_SEEDS.get(dom, []):
            if seed_t not in seen_titles and not is_denied_suite_or_title(seed_t):
                seen_titles.add(seed_t)
                bucket.append(seed_t)
    for dom, vpage in VITAL_L4_PAGES:
        if dom not in allowed_domains:
            continue
        print(f"[CROSSIC-WIKI] Listing Vital/Outline ({dom}): {vpage}", flush=True)
        try:
            links = fetch_vital_links(vpage, limit=args.per_domain_candidates)
        except Exception as e:
            print(f"  [WARN] failed listing {vpage}: {e}", flush=True)
            links = []
        bucket = domain_titles.setdefault(dom, [])
        for t in links:
            if t not in seen_titles and not is_denied_suite_or_title(t):
                seen_titles.add(t)
                bucket.append(t)
    # Round-robin across selected domains so all domains are evenly represented
    interleaved_cands: list[tuple[str, str]] = []
    dom_order = allowed_domains
    max_len = max((len(domain_titles.get(d, [])) for d in dom_order), default=0)
    for idx in range(max_len):
        for d in dom_order:
            lst = domain_titles.get(d, [])
            if idx < len(lst):
                interleaved_cands.append((d, lst[idx]))

    print(f"[CROSSIC-WIKI] Total unique candidate titles across {len(dom_order)} domains: {len(interleaved_cands)}", flush=True)

    # 2. Resolve QIDs + langlinks in chunks until we have enough >= min_langs topics
    selected: list[dict[str, Any]] = []
    seen_qids = set(existing_qids)
    # Process in slices of 120 titles to stop early once max_topics is reached
    for start in range(0, len(interleaved_cands), 120):
        if len(existing_qids) + len(selected) >= args.max_topics:
            break
        chunk = interleaved_cands[start : start + 120]
        title_to_dom = {t: d for d, t in chunk}
        res = resolve_qids_and_langlinks([t for _, t in chunk])
        for item in res:
            qid = item["qid"]
            if qid in seen_qids:
                continue
            if len(item["titles"]) < args.min_langs:
                continue
            seen_qids.add(qid)
            dom_found = title_to_dom.get(item["titles"].get("en", ""))
            if not dom_found:
                for al in item.get("aliases") or []:
                    if al in title_to_dom:
                        dom_found = title_to_dom[al]
                        break
            item["domain"] = dom_found or allowed_domains[0]
            selected.append(item)
            if len(existing_qids) + len(selected) >= args.max_topics:
                break
        print(
            f"  [RESOLVE] scanned={min(start + 120, len(interleaved_cands))}/{len(interleaved_cands)} "
            f"qualified(>= {args.min_langs} langs)={len(selected)}",
            flush=True,
        )

    print(f"[CROSSIC-WIKI] Fetching human-authored texts ({args.mode}) for {len(selected)} QIDs...", flush=True)
    written = 0
    by_dom: dict[str, int] = {}
    by_nlangs: dict[int, int] = {}

    with out_path.open("a", encoding="utf-8", newline="\n") as fh:
        if args.mode == "intro_batch":
            for bstart in range(0, len(selected), 20):
                batch = selected[bstart : bstart + 20]
                lang_results: dict[str, dict[str, str]] = {}
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {}
                    for lg in LANGS:
                        lg_titles = [item["titles"][lg] for item in batch if lg in item["titles"]]
                        if lg_titles:
                            futs[ex.submit(fetch_intro_batch, lg, lg_titles)] = lg
                    for fut in as_completed(futs):
                        lg = futs[fut]
                        try:
                            lang_results[lg] = fut.result()
                        except Exception as e:
                            print(f"  [WARN] intro_batch {lg}@{bstart}: {e}", flush=True)
                            lang_results[lg] = {}

                for item in batch:
                    texts: dict[str, str] = {}
                    for lg in LANGS:
                        t = item["titles"].get(lg)
                        if not t:
                            continue
                        ext = lang_results.get(lg, {}).get(t, "").strip()
                        if len(ext) >= args.min_chars and "<|translate|>" not in ext:
                            texts[lg] = f"# {t}\n{ext}"
                    if len(texts) < args.min_langs:
                        continue
                    rec = {
                        "qid": item["qid"],
                        "domain": item["domain"],
                        "mode": args.mode,
                        "source": "wikimedia_human_wikipedia",
                        "titles": {lg: item["titles"][lg] for lg in texts},
                        "texts": texts,
                        "char_lens": {lg: len(v) for lg, v in texts.items()},
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                    by_dom[item["domain"]] = by_dom.get(item["domain"], 0) + 1
                    by_nlangs[len(texts)] = by_nlangs.get(len(texts), 0) + 1
                fh.flush()
                if (bstart // 20) % 5 == 0:
                    print(f"  [FETCH] batch={bstart + len(batch)}/{len(selected)} written={written} by_dom={by_dom}", flush=True)
                time.sleep(0.12)
        else:
            for idx, item in enumerate(selected):
                texts = {}
                with ThreadPoolExecutor(max_workers=6) as ex:
                    futs = {
                        ex.submit(fetch_full_article_one, lg, item["titles"][lg]): lg
                        for lg in LANGS if lg in item["titles"]
                    }
                    for fut in as_completed(futs):
                        lg = futs[fut]
                        try:
                            ext = fut.result()
                            if len(ext) >= args.min_chars and "<|translate|>" not in ext:
                                texts[lg] = f"# {item['titles'][lg]}\n{ext}"
                        except Exception:
                            pass
                if len(texts) >= args.min_langs:
                    rec = {
                        "qid": item["qid"],
                        "domain": item["domain"],
                        "mode": args.mode,
                        "source": "wikimedia_human_wikipedia",
                        "titles": {lg: item["titles"][lg] for lg in texts},
                        "texts": texts,
                        "char_lens": {lg: len(v) for lg, v in texts.items()},
                    }
                    fh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                    written += 1
                    by_dom[item["domain"]] = by_dom.get(item["domain"], 0) + 1
                    by_nlangs[len(texts)] = by_nlangs.get(len(texts), 0) + 1
                if (idx + 1) % 25 == 0:
                    fh.flush()
                    print(f"  [FETCH-FULL] {idx + 1}/{len(selected)} written={written}", flush=True)
                time.sleep(0.1)

    print(
        f"[CROSSIC-WIKI] DONE: newly_written={written} total_qids={len(existing_qids) + written} "
        f"by_domain={by_dom} by_nlangs={by_nlangs} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
