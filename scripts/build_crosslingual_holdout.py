#!/usr/bin/env python3
"""build_crosslingual_holdout.py — Single-source-language fact isolation & holdout splits (P1.01).

Pipeline:
    load_input_facts() -> group_facts() -> assign_source() -> write_splits()

Guarantees:
  - Order-invariant deterministic splitting & source-language assignment (sorted by canonical fact_id).
  - Groups facts by entity/group_id BEFORE splitting so aliases/paraphrases never straddle splits.
  - Locks exactly ONE source exposure language (`src_lang`) per exposed probe fact before rendering.
  - Emits:
      - `<train_out>/<lang>/source.txt`         (ONLY `source_only` statements in assigned `src_lang`)
      - `<out>/probes.jsonl`                    (dev + test probes with 6 questions & 6 answer lists)
      - `<out>/dev_probes.jsonl`
      - `<out>/test_probes.jsonl`
      - `<out>/unseen.jsonl`                    (negative controls NEVER written to `<train_out>`)
      - `<manifest_out>/exposures.jsonl`        (outside `corpus_root`, for leakage audit)
  - Never overwrites legacy QID/property holdout files from `build_facts_holdout.py`.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    DOC_SEP,
    LANGS,
    SCHEMA_VERSION,
    FactKey,
    make_group_id,
    normalize_text_nfc,
    stable_sha256,
)

LANG_TO_BUCKET_DIR = {
    "en": "english",
    "ja": "japanese",
    "id": "indonesian",
    "ko": "korean",
    "zh": "chinese",
    "ar": "arabic",
}


def load_jsonl_facts(path: Path) -> list[dict[str, Any]]:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        # Validate 6-language completeness for probes
        stmts = obj.get("statements") or {}
        qs = obj.get("questions") or {}
        ans = obj.get("answers") or {}
        missing = [lg for lg in LANGS if not stmts.get(lg) or not qs.get(lg) or not ans.get(lg)]
        if missing:
            raise ValueError(f"fact {obj.get('fact_id')} missing languages {missing}")
        if not obj.get("fact_id"):
            fk = FactKey(
                entity=obj.get("entity", ""),
                prop=obj.get("category", "attr"),
                value=str(ans["en"][0]),
                qualifier=str(obj.get("qualifier", "")),
            )
            obj["fact_id"] = fk.fact_id()
        if not obj.get("group_id"):
            obj["group_id"] = make_group_id("entity", obj.get("entity", obj["fact_id"]))
        rows.append(obj)
    return rows


def group_facts(facts: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group facts by canonical group_id; sort deterministically so input order never affects splits."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in facts:
        groups[str(f["group_id"])].append(f)
    ordered: dict[str, list[dict[str, Any]]] = {}
    for gid in sorted(groups.keys()):
        ordered[gid] = sorted(groups[gid], key=lambda x: str(x["fact_id"]))
    return ordered


def assign_source(
    groups: dict[str, list[dict[str, Any]]],
    seed: int = 42,
    unseen_frac: float = 0.2,
    dev_frac: float = 0.5,
    exposures_per_fact: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split groups into dev / test / unseen and lock ONE src_lang per fact."""
    rng = random.Random(seed)
    gids = sorted(groups.keys())
    # Stratify by primary domain of each group
    by_dom: dict[str, list[str]] = defaultdict(list)
    for gid in gids:
        dom = str(groups[gid][0].get("domain", "general")).lower()
        by_dom[dom].append(gid)

    dev_gids, test_gids, unseen_gids = [], [], []
    for dom in sorted(by_dom.keys()):
        dom_gids = list(by_dom[dom])
        rng.shuffle(dom_gids)
        n = len(dom_gids)
        n_unseen = max(1, int(round(n * unseen_frac))) if n >= 3 and unseen_frac > 0 else (1 if n >= 2 and unseen_frac >= 0.4 else 0)
        rem = dom_gids[n_unseen:]
        unseen_gids.extend(dom_gids[:n_unseen])
        n_dev = max(1, int(round(len(rem) * dev_frac))) if len(rem) >= 2 else len(rem)
        dev_gids.extend(rem[:n_dev])
        test_gids.extend(rem[n_dev:])

    # Guarantee at least 1 unseen control if total groups >= 3 and unseen_frac > 0
    if not unseen_gids and len(gids) >= 3 and unseen_frac > 0:
        if test_gids:
            unseen_gids.append(test_gids.pop())
        elif len(dev_gids) > 1:
            unseen_gids.append(dev_gids.pop())

    # Balanced round-robin src_lang assignment across all 6 languages (shuffled deterministically)
    lang_order = list(LANGS)
    rng.shuffle(lang_order)
    cursor = 0

    def _materialize(target_gids: list[str], split_name: str) -> list[dict[str, Any]]:
        nonlocal cursor
        out = []
        for gid in sorted(target_gids):
            for fact in groups[gid]:
                rec = dict(fact)
                rec["split"] = split_name
                if split_name == "unseen":
                    rec["src_lang"] = None
                    rec["exposure_count"] = 0
                else:
                    src = rec.get("forced_src_lang") or lang_order[cursor % len(lang_order)]
                    cursor += 1
                    rec["src_lang"] = src
                    rec["exposure_count"] = max(1, int(exposures_per_fact))
                out.append(rec)
        return out

    dev_rows = _materialize(dev_gids, "dev")
    test_rows = _materialize(test_gids, "test")
    unseen_rows = _materialize(unseen_gids, "unseen")
    return dev_rows, test_rows, unseen_rows


def write_splits(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
    eval_out: Path,
    train_out: Path,
    manifest_out: Path,
    seed: int,
    use_bucket_names: bool = False,
) -> dict[str, Any]:
    eval_out.mkdir(parents=True, exist_ok=True)
    train_out.mkdir(parents=True, exist_ok=True)
    manifest_out.mkdir(parents=True, exist_ok=True)

    probes = dev_rows + test_rows

    def _probe_view(r: dict[str, Any]) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "fact_id": r["fact_id"],
            "group_id": r["group_id"],
            "domain": r.get("domain", "general"),
            "category": r.get("category", "fact"),
            "entity": r.get("entity", ""),
            "aliases": r.get("aliases", {}),
            "src_lang": r["src_lang"],
            "split": r["split"],
            "questions": r["questions"],
            "completions": r.get("completions", {}),
            "answers": r["answers"],
            "seed": seed,
        }

    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")

    _write_jsonl(eval_out / "probes.jsonl", [_probe_view(r) for r in probes])
    _write_jsonl(eval_out / "dev_probes.jsonl", [_probe_view(r) for r in dev_rows])
    _write_jsonl(eval_out / "test_probes.jsonl", [_probe_view(r) for r in test_rows])
    _write_jsonl(eval_out / "unseen.jsonl", [_probe_view(r) for r in unseen_rows])

    # Write ONLY source_only statements into train_out/<lang>/source.txt (NEVER unseen, NEVER questions)
    by_lang_docs: dict[str, list[str]] = defaultdict(list)
    exposure_rows: list[dict[str, Any]] = []
    for r in probes:
        src = r["src_lang"]
        stmt = normalize_text_nfc(r["statements"][src])
        exp_n = int(r.get("exposure_count", 1))
        for _ in range(exp_n):
            by_lang_docs[src].append(stmt)
        exposure_rows.append({
            "schema_version": SCHEMA_VERSION,
            "fact_id": r["fact_id"],
            "group_id": r["group_id"],
            "source_id": f"clkt_holdout:{r['fact_id']}",
            "domain": r.get("domain", "general"),
            "src_lang": src,
            "languages": [src],
            "task": "source_only",
            "split": r["split"],
            "exposure_count": exp_n,
            "statement": stmt,
            "checksum": stable_sha256(stmt),
            "seed": seed,
        })

    for lg in LANGS:
        subdir = LANG_TO_BUCKET_DIR[lg] if use_bucket_names else lg
        ldir = train_out / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        out_txt = ldir / "source.txt"
        docs = by_lang_docs.get(lg, [])
        with out_txt.open("w", encoding="utf-8") as fh:
            for d in docs:
                fh.write(d + "\n" + DOC_SEP + "\n")

    _write_jsonl(manifest_out / "exposures.jsonl", exposure_rows)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "dev_facts": len(dev_rows),
        "test_facts": len(test_rows),
        "unseen_facts": len(unseen_rows),
        "total_exposed_facts": len(probes),
        "by_src_lang": {lg: len(by_lang_docs.get(lg, [])) for lg in LANGS},
        "probes_path": str(eval_out / "probes.jsonl"),
        "unseen_path": str(eval_out / "unseen.jsonl"),
        "exposures_path": str(manifest_out / "exposures.jsonl"),
        "train_out": str(train_out),
    }
    (manifest_out / "holdout_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build single-source-language CLKT holdout splits (P1.01)")
    ap.add_argument("--input", default="eval_data/clkt/fixtures/manual_fictional_facts.jsonl",
                    help="Input 6-language fact JSONL")
    ap.add_argument("--out", default="eval_data/clkt",
                    help="Evaluation probe output directory (outside corpus_root)")
    ap.add_argument("--train-out", dest="train_out", default="data/clkt/train",
                    help="Training source_only statements output directory")
    ap.add_argument("--manifest-out", dest="manifest_out", default="data/clkt/manifests",
                    help="Exposures manifest output directory (outside corpus_root)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unseen-frac", dest="unseen_frac", type=float, default=0.20)
    ap.add_argument("--dev-frac", dest="dev_frac", type=float, default=0.50)
    ap.add_argument("--exposures", type=int, default=1)
    ap.add_argument("--bucket-dirs", dest="bucket_dirs", action="store_true",
                    help="Write train_out/<english|japanese|...> instead of <en|ja|...>")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    facts = load_jsonl_facts(_r(args.input))
    groups = group_facts(facts)
    dev_rows, test_rows, unseen_rows = assign_source(
        groups,
        seed=args.seed,
        unseen_frac=args.unseen_frac,
        dev_frac=args.dev_frac,
        exposures_per_fact=args.exposures,
    )
    summary = write_splits(
        dev_rows, test_rows, unseen_rows,
        eval_out=_r(args.out),
        train_out=_r(args.train_out),
        manifest_out=_r(args.manifest_out),
        seed=args.seed,
        use_bucket_names=args.bucket_dirs,
    )
    print(
        f"[clkt_holdout] dev={summary['dev_facts']} test={summary['test_facts']} "
        f"unseen={summary['unseen_facts']} by_src={summary['by_src_lang']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
