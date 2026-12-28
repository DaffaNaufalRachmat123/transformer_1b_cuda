#!/usr/bin/env python3
"""
build_crosslingual_bridges_6lang.py — Zero-Distillation 6-Language Cross-Lingual
Transfer Bridge Builder for Tier A 1.37B (EN, JA, ID, KO, ZH, AR · V=98,304).

Implements the human-authored cross-lingual pillars WITHOUT any teacher LLM:
  1. --mode mdn_parallel      : 1-to-1 slug-aligned web/code documentation from
                                github.com/mdn/content (EN) <-> mdn/translated-content (JA, KO, ZH-CN).
  2. --mode wiki_qid_api      : Inter-language comparable Wikipedia STEM/science/history/medicine
                                articles paired by identical Wikidata QID across EN/JA/ID/KO/ZH/AR
                                (fetches live latest Wikimedia REST/API or local dump JSONL).
  3. --mode wikidata_anchors  : Concept & terminology anchoring blocks (6-language labels +
                                descriptions from Wikidata entities across all 6 OECD domains).

Anti-Contamination Guard:
  Explicitly blocks benchmark eval suites (Global-MMLU, KMMLU, C-Eval, JMedBench, INCLUDE)
  from ever being ingested into training bridges.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    CANONICAL_LANG_TAGS,
    LANGS,
    RecordMeta,
    make_record_id,
    normalize_lang,
    stable_sha256,
    validate_record,
)
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    choose_edge,
    render_interleaved,
    render_pair,
    rotate_interleaved_order,
    valid_edges,
)

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
USER_AGENT = "transformer-1b-cuda-crosslingual/1.0 (https://github.com/DaffaNaufalRachmat123/transformer_1b_cuda)"

LANG_TAGS = dict(CANONICAL_LANG_TAGS)

HOLDOUT_BENCHMARK_DENYLIST = {
    "global-mmlu", "kmmlu", "c-eval", "ceval", "jmedbench", "include-base-44", "include-lite-44",
    "mmlu", "gsm8k", "humaneval", "mbpp", "mgsm", "kftt",
}


def is_denied_suite_or_title(name: str) -> bool:
    low = (name or "").strip().casefold()
    return any(d in low for d in HOLDOUT_BENCHMARK_DENYLIST)


def _append_staging_record(staging_path: Path | None, rec: dict) -> None:
    if staging_path is None:
        return
    staging_path.parent.mkdir(parents=True, exist_ok=True)
    with staging_path.open("a", encoding="utf-8") as sfh:
        sfh.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")

# Seed high-value STEM/Medical/Math/CS/Humanities Wikipedia categories for QID bridging
DEFAULT_SEED_TOPICS = [
    "Photosynthesis", "Mitochondrion", "DNA", "CRISPR", "Quantum mechanics",
    "General relativity", "Thermodynamics", "Electromagnetism", "Organic chemistry",
    "Calculus", "Linear algebra", "Number theory", "Probability theory", "Graph theory",
    "Algorithm", "Compiler", "Operating system", "Cryptography", "TCP/IP",
    "Immune system", "Antibiotic", "Cardiology", "Neuroscience", "Epidemiology",
    "Macroeconomics", "Game theory", "Constitutional law", "Philosophy of science",
    "Linguistics", "Climate change", "Bioinformatics", "Nanotechnology",
]


def http_get_json(url: str, timeout: int = 30) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def build_mdn_parallel(out_dir: Path, max_mb: int = 120) -> int:
    """
    Shallow-clone mdn/content (EN) & mdn/translated-content (ja, ko, zh-cn)
    and pair identical HTML/CSS/JS/Web API documentation pages 1-to-1.
    """
    tmp_root = Path(tempfile.mkdtemp(prefix="mdn_bridge_"))
    en_dir = tmp_root / "content"
    tr_dir = tmp_root / "translated-content"
    out_p = out_dir / "mixed" / "mdn_parallel_en_ja_ko_zh.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    pairs = 0
    budget = max_mb * MB
    try:
        print("[MDN] Shallow-cloning mdn/content (EN Web docs)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/mdn/content.git", str(en_dir)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        subprocess.run(
            ["git", "-C", str(en_dir), "sparse-checkout", "set",
             "files/en-us/web/html", "files/en-us/web/css", "files/en-us/web/javascript", "files/en-us/web/api"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        print("[MDN] Shallow-cloning mdn/translated-content (JA, KO, ZH-CN)...", flush=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
             "https://github.com/mdn/translated-content.git", str(tr_dir)],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        subprocess.run(
            ["git", "-C", str(tr_dir), "sparse-checkout", "set",
             "files/ja/web", "files/ko/web", "files/zh-cn/web"],
            check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

        en_web = en_dir / "files" / "en-us" / "web"
        locale_map = [("ja", "ja"), ("ko", "ko"), ("zh-cn", "zh")]

        with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
            for en_md in sorted(en_web.rglob("index.md")):
                if written >= budget:
                    break
                rel = en_md.relative_to(en_web)
                slug = str(rel).replace("\\", "/")
                if is_denied_suite_or_title(slug):
                    continue
                en_txt = en_md.read_text(encoding="utf-8", errors="ignore").strip()
                if len(en_txt) < 200 or len(en_txt) > 35_000:
                    continue
                texts_by_lang = {"en": en_txt}
                validated = []
                for mdn_loc, lang_code in locale_map:
                    tr_md = tr_dir / "files" / mdn_loc / "web" / rel
                    if not tr_md.exists():
                        continue
                    tr_txt = tr_md.read_text(encoding="utf-8", errors="ignore").strip()
                    if len(tr_txt) < 200 or len(tr_txt) > 35_000:
                        continue
                    texts_by_lang[lang_code] = tr_txt
                    validated.append(("en", lang_code))
                    validated.append((lang_code, "en"))
                if len(texts_by_lang) >= 2:
                    # Emit one directed pair with rotated direction (not EN-only)
                    edges = valid_edges(texts_by_lang, "parallel", validated_pairs=validated)
                    rng = random.Random(stable_sha256(slug))
                    src_l, tgt_l = rng.choice(edges)
                    rendered, _ = render_pair(src_l, tgt_l, texts_by_lang[src_l], texts_by_lang[tgt_l], task="parallel")
                    meta = RecordMeta(
                        record_id=make_record_id(f"mdn:{slug}", "parallel", src_l, tgt_l, stable_sha256(rendered)),
                        group_id=f"mdn:{slug}", source_id=f"mdn:{slug}", license="cc-by-sa-2.5",
                        domain="code", task="parallel", split="train",
                        src_lang=src_l, tgt_lang=tgt_l, quality=1.0,
                        token_count=max(1, len(rendered.encode("utf-8")) // 3),
                        content_hash=stable_sha256(rendered), tokenizer_version="vocab_10",
                    )
                    ok_v, _ = validate_record(meta)
                    if not ok_v:
                        continue
                    rec = rendered + DOC_SEP
                    fh.write(rec)
                    written += len(rec.encode("utf-8"))
                    pairs += 1
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[MDN] Paired {pairs:,} EN<->(JA/KO/ZH) docs ({written/MB:.2f} MiB) -> {out_p}", flush=True)
    return pairs


def fetch_wiki_extract(lang: str, title: str) -> str:
    params = urllib.parse.urlencode({
        "action": "query",
        "prop": "extracts",
        "explaintext": "1",
        "exchars": "6000",
        "titles": title,
        "format": "json",
    })
    data = http_get_json(f"https://{lang}.wikipedia.org/w/api.php?{params}")
    pages = (data.get("query") or {}).get("pages") or {}
    for p in pages.values():
        ext = (p.get("extract") or "").strip()
        if len(ext) >= 120:
            return ext
    return ""


def build_wiki_qid_bridges(out_dir: Path, topics: list[str]) -> int:
    """
    Build inter-language comparable Wikipedia documents across EN/JA/ID/KO/ZH/AR
    linked via official Wikimedia langlinks (100% human-authored, latest 2026 revisions).
    """
    out_p = out_dir / "mixed" / "wiki_qid_comparable_6lang.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    target_langs = ["ja", "id", "ko", "zh", "ar"]
    docs = 0
    with out_p.open("w", encoding="utf-8") as fh:
        for title in topics:
            try:
                params = urllib.parse.urlencode({
                    "action": "query",
                    "prop": "langlinks|extracts",
                    "lllimit": "500",
                    "explaintext": "1",
                    "exchars": "6000",
                    "titles": title,
                    "format": "json",
                })
                data = http_get_json(f"https://en.wikipedia.org/w/api.php?{params}")
                pages = (data.get("query") or {}).get("pages") or {}
                page = next(iter(pages.values()), {})
                en_ext = (page.get("extract") or "").strip()
                if len(en_ext) < 200:
                    continue
                ll_map = {ll["lang"]: ll["*"] for ll in page.get("langlinks", []) if ll.get("lang") in target_langs}
                if is_denied_suite_or_title(title):
                    continue
                texts_by_lang = {"en": f"# {title}\n{en_ext}"}
                for lg in target_langs:
                    if lg in ll_map:
                        tr_ext = fetch_wiki_extract(lg, ll_map[lg])
                        if tr_ext:
                            texts_by_lang[lg] = f"# {ll_map[lg]}\n{tr_ext}"
                        time.sleep(0.15)
                if len(texts_by_lang) >= 2:
                    # P2.02: Wikipedia langlinks are COMPARABLE (topic-linked), NOT <|translate|>!
                    rng = random.Random(stable_sha256(title))
                    order = rotate_interleaved_order(texts_by_lang.keys(), rng)
                    rendered = render_interleaved(texts_by_lang, order, task="comparable")
                    fh.write(rendered + DOC_SEP)
                    docs += 1
                time.sleep(0.2)
            except Exception as e:
                print(f"  [WARN] wiki bridge '{title}': {e}", flush=True)
    print(f"[WIKI-QID] Built {docs:,} 6-language comparable science docs -> {out_p}", flush=True)
    return docs


def build_wikidata_anchors(
    out_dir: Path,
    dump_path: Path,
    staging_out: Path | None = None,
    seed: int = 42,
    split_by_qid: dict[str, str] | None = None,
) -> dict:
    """P2.01 / P2.02: Build verified multilingual concept/entity anchor blocks from local Wikidata JSONL.

    Strict rules:
      - Every record MUST have a valid QID (`^Q[0-9]+$`). Identical aliases without valid QID are
        NEVER auto-merged and are rejected/quarantined.
      - Never emits `<|translate|>` on anchor records (uses `task='anchor'`).
      - Enforces HOLDOUT_BENCHMARK_DENYLIST and `validate_record()` on real write path.
    """
    if not dump_path or not dump_path.is_file():
        raise FileNotFoundError(
            f"[WIKIDATA-ANCHORS] Required local Wikidata JSONL dump not found: {dump_path}. "
            "Pass --wikidata_dump <path/to/entities.jsonl>."
        )

    out_p = out_dir / "mixed" / "wikidata_anchors_6lang.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    stats = {"input": 0, "accepted": 0, "rejected": 0, "quarantined": 0, "by_dir": {}}
    seen_qids: set[str] = set()
    opening_counts: dict[str, int] = {}

    with dump_path.open("r", encoding="utf-8") as fin, out_p.open("w", encoding="utf-8") as fh:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            stats["input"] += 1
            try:
                ent = json.loads(line)
            except Exception:
                stats["rejected"] += 1
                continue
            qid = str(ent.get("qid") or ent.get("id") or "").strip()
            if not (qid.startswith("Q") and qid[1:].isdigit()):
                stats["quarantined"] += 1
                continue
            if qid in seen_qids:
                stats["rejected"] += 1
                continue
            seen_qids.add(qid)

            labels_raw = ent.get("labels") or ent.get("texts") or {}
            texts = {}
            for k, v in labels_raw.items():
                lg = normalize_lang(k)
                val = v.get("value", "") if isinstance(v, dict) else str(v or "")
                val = val.strip()
                if lg in LANGS and val:
                    texts[lg] = val

            domain = str(ent.get("domain") or "science").strip().lower()
            if is_denied_suite_or_title(str(ent.get("suite", ""))) or any(is_denied_suite_or_title(v) for v in texts.values()):
                stats["rejected"] += 1
                continue
            if len(texts) < 2:
                stats["rejected"] += 1
                continue

            split = (split_by_qid or {}).get(qid, str(ent.get("split", "train")).strip().lower())
            edges = valid_edges(texts, task="anchor")
            target = {e: 10**9 for e in edges}
            delivered = {e: stats["by_dir"].get(f"{e[0]}->{e[1]}", 0) for e in edges}
            edge = choose_edge(texts, edges, target, delivered, rng)
            if edge is None:
                stats["rejected"] += 1
                continue
            src_l, tgt_l = edge
            rendered, _ = render_pair(src_l, tgt_l, texts[src_l], texts[tgt_l], task="anchor")
            chash = stable_sha256(rendered)
            rec_id = make_record_id(f"wd:{qid}", "anchor", src_l, tgt_l, chash)
            meta = RecordMeta(
                record_id=rec_id,
                group_id=f"wd:{qid}",
                source_id=f"wikidata:{qid}",
                license=str(ent.get("license") or "cc0"),
                domain=domain,
                task="anchor",
                split=split,
                src_lang=src_l,
                tgt_lang=tgt_l,
                quality=float(ent.get("quality", 1.0)),
                token_count=max(1, len(rendered.encode("utf-8")) // 3),
                content_hash=chash,
                tokenizer_version="vocab_10",
            )
            ok_v, _ = validate_record(meta)
            if not ok_v:
                stats["rejected"] += 1
                continue

            fh.write(rendered + DOC_SEP)
            stats["accepted"] += 1
            dkey = f"{src_l}->{tgt_l}"
            stats["by_dir"][dkey] = stats["by_dir"].get(dkey, 0) + 1
            opening_counts[src_l] = opening_counts.get(src_l, 0) + 1

            _append_staging_record(staging_out, {
                "group_id": f"wd:{qid}",
                "source_id": f"wikidata:{qid}",
                "task": "anchor",
                "domain": domain,
                "texts": texts,
                "quality": meta.quality,
                "split": split,
                "selected_edge": [src_l, tgt_l],
                "record_id": rec_id,
            })

    print(
        f"[WIKIDATA-ANCHORS] in={stats['input']} accepted={stats['accepted']} "
        f"rejected={stats['rejected']} quarantined={stats['quarantined']} -> {out_p}",
        flush=True,
    )
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-distillation 6-language cross-lingual bridges.")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["mdn_parallel", "wiki_qid_api", "wikidata_anchors", "all"], default="all")
    ap.add_argument("--wikidata_dump", type=Path, default=None,
                    help="Local Wikidata entities JSONL dump for --mode wikidata_anchors")
    ap.add_argument("--staging_out", type=Path, default=None,
                    help="Optional staging JSONL path (e.g. data/clkt/staging/bridges.jsonl)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max_mdn_mb", type=int, default=120)
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    if args.dry_run:
        print(f"=== DRY RUN: mode={args.mode} | out_dir={args.out_dir} | holdout_guard={sorted(HOLDOUT_BENCHMARK_DENYLIST)} ===")
        print("  Bulk full-scale Wikimedia dumps: https://dumps.wikimedia.org/{en,ja,id,ko,zh,ar}wiki/latest/")
        print("  Bulk Wikibooks/Wikiversity     : https://dumps.wikimedia.org/{en,ja,id,ko,zh,ar}wikibooks/latest/")
        print("  Bulk Wikidata anchors          : https://dumps.wikimedia.org/wikidatawiki/entities/latest-all.json.bz2")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.mode in ("mdn_parallel", "all"):
        build_mdn_parallel(args.out_dir, args.max_mdn_mb)
    if args.mode in ("wiki_qid_api", "all"):
        build_wiki_qid_bridges(args.out_dir, DEFAULT_SEED_TOPICS)
    if args.mode in ("wikidata_anchors", "all"):
        if args.wikidata_dump is None:
            print("[ERR] --wikidata_dump is required for mode 'wikidata_anchors' / 'all'", file=sys.stderr)
            return 1
        try:
            build_wikidata_anchors(args.out_dir, args.wikidata_dump, staging_out=args.staging_out, seed=args.seed)
        except FileNotFoundError as e:
            print(str(e), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
