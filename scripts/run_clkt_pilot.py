#!/usr/bin/env python3
"""run_clkt_pilot.py — Materialized 4K causal pilot orchestrator for Runs A, B, C, D (P4.09 / BUG-04 / BUG-07 / BUG-09).

Materializes genuinely distinct corpora & indexed shards for every arm:
  A: Unpaired same text — every pair split into TWO independent monolingual documents
     (`paired_required=False`, `indexed_shards=[]`), with ACTUAL BOS/END marker compensation.
  B: Intact pairs, conventional order (EN-first when EN participates), 5% alignment,
     materialized via `write_indexed_shard()` (`paired_required=True`).
  C: Intact pairs, rotated directions across all 30 pairs via `choose_edge()`, 5% alignment,
     materialized via `write_indexed_shard()` (`paired_required=True`). Distinct fingerprint vs B!
  D: Intact pairs, rotated 30 directions, 10% alignment replacing 5 points of general.

Modes:
  - `--mode generate` (default): materialize arms, run leakage audit per arm, emit portable manifests
    and commands (clearly marked `executed: false`).
  - `--mode execute`: generate and actually execute each arm command, recording exit codes.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    CANONICAL_LANG_TAGS,
    DOC_SEP,
    LANGS,
    SCHEMA_VERSION,
    make_record_id,
    stable_sha256,
)
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    choose_edge,
    render_pair,
    valid_edges,
    write_indexed_shard,
)
from compile_clkt_plan import _portable_path, compile_plan  # noqa: E402
from audit_crosslingual_leakage import run_full_audit  # noqa: E402
from eval_crosslingual_transfer import compare_on_shared_known, collapse_predictions_to_fact_rows  # noqa: E402

PILOT_RUN_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "unpaired_control_5pct",
        "paired": False,
        "rotate_directions": False,
        "alignment_pct": 5,
    },
    "B": {
        "label": "paired_conventional_5pct",
        "paired": True,
        "rotate_directions": False,
        "alignment_pct": 5,
    },
    "C": {
        "label": "paired_rotated_5pct",
        "paired": True,
        "rotate_directions": True,
        "alignment_pct": 5,
    },
    "D": {
        "label": "paired_rotated_10pct",
        "paired": True,
        "rotate_directions": True,
        "alignment_pct": 10,
    },
}

LANG_BUCKET_DIR = {
    "en": "english", "ja": "japanese", "id": "indonesian",
    "ko": "korean", "zh": "chinese", "ar": "arabic",
}


def _select_arm_edges(
    groups: list[dict[str, Any]],
    rotate: bool,
    seed: int,
    exposures_per_group: int = 3,
) -> list[tuple[dict[str, Any], str, str]]:
    """Select directed (group, src_lang, tgt_lang) exposures for conventional (B) vs rotated (C/D)."""
    rng = random.Random(seed)
    out: list[tuple[dict[str, Any], str, str]] = []
    if not rotate:
        # Conventional EN-first order (mirrors legacy builders before P2)
        target_langs = ["ja", "id", "ko", "zh", "ar"]
        for idx, grp in enumerate(groups):
            texts = grp["texts"]
            for rep in range(exposures_per_group):
                tgt = target_langs[(idx + rep) % len(target_langs)]
                if "en" in texts and tgt in texts:
                    out.append((grp, "en", tgt))
                else:
                    avail = sorted(texts.keys())
                    if len(avail) >= 2:
                        out.append((grp, avail[0], avail[1]))
        return out

    # Rotated 30-direction balanced selection across ALL 30 pairs (including 20 non-EN!)
    target = {e: max(1, len(groups) * exposures_per_group // 30 + 2) for e in ALL_30_DIRECTIONS}
    delivered: dict[tuple[str, str], int] = {}
    g_counts: dict[str, int] = {}
    for _ in range(exposures_per_group):
        order = list(groups)
        rng.shuffle(order)
        for grp in order:
            texts = grp["texts"]
            task = grp.get("task", "parallel")
            all_edges = [(a, b) for a in texts for b in texts if a != b]
            ve = valid_edges(texts, task, validated_pairs=all_edges if task == "parallel" else None)
            edge = choose_edge(
                texts, ve, target, delivered, rng,
                group_id=grp["group_id"], group_counts=g_counts, max_group_repeats=exposures_per_group,
            )
            if edge is not None:
                delivered[edge] = delivered.get(edge, 0) + 1
                g_counts[grp["group_id"]] = g_counts.get(grp["group_id"], 0) + 1
                out.append((grp, edge[0], edge[1]))
    return out


def _materialize_arm_corpus(
    code: str,
    spec: dict[str, Any],
    run_dir: Path,
    groups: list[dict[str, Any]],
    seed: int,
    holdout_train_dir: Optional[Path] = None,
    tokenizer=None,
) -> dict[str, Any]:
    """Materialize isolated corpus + indexed shards for Arm A, B, C, or D (BUG-04 / BUG-07)."""
    arm_corpus = run_dir / "corpus"
    arm_indexes = run_dir / "indexes"
    if arm_corpus.exists():
        shutil.rmtree(arm_corpus)
    if arm_indexes.exists():
        shutil.rmtree(arm_indexes)
    arm_corpus.mkdir(parents=True, exist_ok=True)
    arm_indexes.mkdir(parents=True, exist_ok=True)

    # Copy identical source_only holdout statements into EVERY arm (ensures equal source-fact exposure!)
    if holdout_train_dir and holdout_train_dir.is_dir():
        for lg in LANGS:
            src_f = holdout_train_dir / lg / "source.txt"
            if src_f.is_file():
                dst_dir = arm_corpus / LANG_BUCKET_DIR[lg]
                dst_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src_f, dst_dir / "source.txt")

    selected = _select_arm_edges(groups, rotate=spec["rotate_directions"], seed=seed)

    if not spec["paired"]:
        # Arm A: split every pair into TWO independent documents (zero cross-doc attention!)
        unpaired_docs: list[str] = []
        extra_boundary_tokens = 0
        directions_emitted: dict[str, int] = {}
        for grp, sl, tl in selected:
            s_txt = f"{CANONICAL_LANG_TAGS[sl]}\n{grp['texts'][sl]}"
            t_txt = f"{CANONICAL_LANG_TAGS[tl]}\n{grp['texts'][tl]}"
            unpaired_docs.append(s_txt)
            unpaired_docs.append(t_txt)
            # Measure actual BOS/END boundary overhead vs single paired document:
            # 2 independent docs add 1 extra BOS + 1 extra END = +2 tokens per pair!
            if tokenizer is not None:
                paired_txt, _ = render_pair(sl, tl, grp["texts"][sl], grp["texts"][tl], task=grp.get("task", "parallel"))
                n_unp = len(tokenizer.encode(s_txt, True, True)) + len(tokenizer.encode(t_txt, True, True))
                n_par = len(tokenizer.encode(paired_txt, True, True))
                extra_boundary_tokens += max(0, n_unp - n_par)
            else:
                extra_boundary_tokens += 2
            dkey = f"{sl}->mono+{tl}->mono"
            directions_emitted[dkey] = directions_emitted.get(dkey, 0) + 1

        out_txt = arm_corpus / "mixed" / "arm_A_unpaired_docs.txt"
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        with out_txt.open("w", encoding="utf-8") as fh:
            for d in unpaired_docs:
                fh.write(d + f"\n{DOC_SEP}\n")
        return {
            "corpus_dir": arm_corpus,
            "indexed_shards": [],
            "paired_required": False,
            "n_pairs": len(selected),
            "n_docs": len(unpaired_docs),
            "bos_eos_compensation_tokens": extra_boundary_tokens,
            "directions_covered": 0,
            "directions_summary": directions_emitted,
        }

    # Arms B, C, D: intact pairs written via write_indexed_shard() (index OUTSIDE corpus_dir!)
    recs = []
    for idx, (grp, sl, tl) in enumerate(selected):
        task = grp.get("task", "parallel")
        rendered, tgt_off = render_pair(sl, tl, grp["texts"][sl], grp["texts"][tl], task=task)
        chash = stable_sha256(rendered)
        recs.append({
            "record_id": make_record_id(grp["group_id"], task, sl, tl, chash, variant=f"{code}:{idx}"),
            "group_id": grp["group_id"],
            "source_id": f"pilot:{grp['group_id']}",
            "domain": grp.get("domain", "science"),
            "task": task,
            "split": "train",
            "src_lang": sl,
            "tgt_lang": tl,
            "target_byte_offset": tgt_off,
            "text": rendered,
        })

    shard_txt = arm_corpus / "mixed" / f"arm_{code}_pairs.txt"
    shard_idx = arm_indexes / f"arm_{code}_pairs.idx.jsonl"
    info = write_indexed_shard(recs, shard_txt, shard_idx, tokenizer=tokenizer)
    return {
        "corpus_dir": arm_corpus,
        "indexed_shards": [{"text_path": _portable_path(shard_txt), "index_path": _portable_path(shard_idx)}],
        "paired_required": True,
        "n_pairs": info["records"],
        "n_docs": info["records"],
        "bos_eos_compensation_tokens": 0,
        "directions_covered": len(info["by_direction"]),
        "directions_summary": info["by_direction"],
    }


def build_pilot_suite(
    base_config_path: Path,
    out_root: Path,
    data_dir: str = "",
    pilot_tokens: int = 100_000_000,
    seeds: list[int] | None = None,
    leakage_audit_report: Optional[str] = None,
    pairs_fixture_path: Optional[Path] = None,
    holdout_train_dir: Optional[Path] = None,
    probes_path: Optional[Path] = None,
    unseen_path: Optional[Path] = None,
    exposures_path: Optional[Path] = None,
    arch_config: str = "config_1b_128k.json",
    vocab_dir: str = "vocab_10",
    execute: bool = False,
) -> dict[str, Any]:
    """Generate (and optionally execute) genuinely distinct A–D pilot arms with portable paths."""
    seeds = seeds or [42, 43, 44]
    base_cfg = json.loads(base_config_path.read_text(encoding="utf-8"))
    out_root.mkdir(parents=True, exist_ok=True)

    pfix = pairs_fixture_path or (ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl")
    groups = [json.loads(ln) for ln in pfix.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # Optional tokenizer for exact BOS/END compensation measurement
    tok = None
    vdir = ROOT / vocab_dir
    if (vdir / "vocab.txt").is_file():
        try:
            from bpe_reference import BPEReference
            tok = BPEReference(vdir)
        except Exception:
            tok = None

    runs = []
    for seed in seeds:
        for code in ("A", "B", "C", "D"):
            spec = PILOT_RUN_SPECS[code]
            run_id = f"pilot_{code}_seed{seed}"
            run_dir = out_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            mat = _materialize_arm_corpus(
                code=code, spec=spec, run_dir=run_dir, groups=groups, seed=seed,
                holdout_train_dir=holdout_train_dir, tokenizer=tok,
            )

            # Run real per-arm leakage audit when holdout probes/unseen/exposures are available
            arm_audit_path: Optional[str] = leakage_audit_report
            if probes_path and unseen_path and exposures_path and probes_path.is_file() and unseen_path.is_file() and exposures_path.is_file():
                ap = run_dir / "leakage_audit.json"
                rep = run_full_audit(
                    corpus_root=mat["corpus_dir"],
                    probes_path=probes_path,
                    unseen_path=unseen_path,
                    exposures_path=exposures_path,
                    out_report=ap,
                    require_exposures_present=True,
                )
                if not rep["passed"] or not rep["eligible_for_training"]:
                    raise RuntimeError(f"Arm {run_id} failed leakage audit: {rep['failure_reasons']}")
                arm_audit_path = _portable_path(ap)

            bos_eos_offset = int(mat["bos_eos_compensation_tokens"])
            eff_tokens = int(pilot_tokens) + bos_eos_offset
            pilot_meta = {
                "code": code,
                "label": spec["label"],
                "paired": spec["paired"],
                "rotate_directions": spec["rotate_directions"],
                "directions_covered": mat["directions_covered"],
                "n_pairs": mat["n_pairs"],
                "n_docs": mat["n_docs"],
                "nominal_content_tokens": int(pilot_tokens),
                "bos_eos_compensation_tokens": bos_eos_offset,
                "effective_total_tokens": eff_tokens,
            }

            # BUG-07: Pass pilot_run, paired_required & indexed_shards INTO compile_plan BEFORE hashing!
            manifest = compile_plan(
                base_cfg,
                alignment_pct=spec["alignment_pct"],
                pilot_tokens=eff_tokens,
                pilot_seq=4096,
                indexed_shards=mat["indexed_shards"],
                leakage_audit_report=arm_audit_path,
                seed=seed,
                paired_required=mat["paired_required"],
                pilot_run=pilot_meta,
            )
            mpath = run_dir / "manifest.json"
            mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

            arm_data_dir = _portable_path(mat["corpus_dir"])
            cmd = [
                "python3", "scripts/train_pipeline.py",
                "--stages", "pretrain",
                "--data_dir", arm_data_dir,
                "--checkpoint_dir", _portable_path(run_dir / "checkpoints"),
                "--arch_config", arch_config,
                "--vocab_dir", vocab_dir,
                "--clkt_manifest", _portable_path(mpath),
                "--max_tokens", str(eff_tokens),
                "--curriculum", manifest["curriculum"],
                "--lr_schedule", "wsd",
                "--seed", str(seed),
                "--run_json", _portable_path(run_dir / "run.json"),
            ]
            exec_rc = None
            if execute:
                exec_cmd = [sys.executable] + cmd[1:]
                r = subprocess.run(exec_cmd, cwd=str(ROOT))
                exec_rc = r.returncode

            runs.append({
                "run_id": run_id,
                "code": code,
                "seed": seed,
                "label": spec["label"],
                "paired": spec["paired"],
                "rotate_directions": spec["rotate_directions"],
                "directions_covered": mat["directions_covered"],
                "run_dir": _portable_path(run_dir),
                "corpus_dir": arm_data_dir,
                "manifest_path": _portable_path(mpath),
                "indexed_shards": manifest["indexed_shards"],
                "plan_fingerprint": manifest["plan_fingerprint"],
                "effective_total_tokens": eff_tokens,
                "executed": execute,
                "exit_code": exec_rc,
                "cmd": cmd,
            })

    suite = {
        "schema_version": SCHEMA_VERSION,
        "mode": "execute" if execute else "generate_only",
        "executed": execute,
        "pilot_tokens": int(pilot_tokens),
        "seeds": seeds,
        "comparisons": [
            {"name": "B_minus_A", "desc": "benefit of intact pairs vs unpaired control", "cand": "B", "base": "A"},
            {"name": "C_minus_B", "desc": "benefit of rotated 30-dir vs conventional order", "cand": "C", "base": "B"},
            {"name": "D_minus_C", "desc": "trade-off of 10% vs 5% alignment replacing general", "cand": "D", "base": "C"},
        ],
        "runs": runs,
    }
    (out_root / "pilot_suite.json").write_text(
        json.dumps(suite, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return suite


def compute_pilot_deltas(preds_by_code: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """Compute paired intersection deltas B-A, C-B, D-C from loaded predictions lists."""
    rows_by_code = {k: collapse_predictions_to_fact_rows(v) for k, v in preds_by_code.items()}
    deltas = {}
    for name, base_k, cand_k in (("B_minus_A", "A", "B"), ("C_minus_B", "B", "C"), ("D_minus_C", "C", "D")):
        if base_k in rows_by_code and cand_k in rows_by_code:
            deltas[name] = compare_on_shared_known(rows_by_code[base_k], rows_by_code[cand_k])
    return deltas


def main() -> int:
    ap = argparse.ArgumentParser(description="Materialize & orchestrate controlled 4K CLKT pilot runs A-D (P4.09 / BUG-07)")
    ap.add_argument("--config", default="llm_data_pipeline/configs/clkt_180b.json")
    ap.add_argument("--out", default="results/clkt/pilot_4k")
    ap.add_argument("--pairs_fixture", default="eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl")
    ap.add_argument("--holdout_train", default="data/clkt/train")
    ap.add_argument("--probes", default="eval_data/clkt/probes.jsonl")
    ap.add_argument("--unseen", default="eval_data/clkt/unseen.jsonl")
    ap.add_argument("--exposures", default="data/clkt/manifests/exposures.jsonl")
    ap.add_argument("--pilot_tokens", type=int, default=100_000_000)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--mode", choices=("generate", "execute"), default="generate")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    ht = _r(args.holdout_train)
    suite = build_pilot_suite(
        base_config_path=_r(args.config),
        out_root=_r(args.out),
        pilot_tokens=args.pilot_tokens,
        seeds=seeds,
        pairs_fixture_path=_r(args.pairs_fixture),
        holdout_train_dir=ht if ht.is_dir() else None,
        probes_path=_r(args.probes),
        unseen_path=_r(args.unseen),
        exposures_path=_r(args.exposures),
        execute=(args.mode == "execute"),
    )
    print(f"[CLKT-PILOT] mode={suite['mode']} runs={len(suite['runs'])} -> {_portable_path(_r(args.out) / 'pilot_suite.json')}")
    for r in suite["runs"][:4]:
        print(f"  [{r['run_id']}] paired={r['paired']} rot={r['rotate_directions']} dirs={r['directions_covered']} tokens={r['effective_total_tokens']:,} fp={r['plan_fingerprint']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
