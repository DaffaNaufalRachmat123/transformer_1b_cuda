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
import math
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
from build_crosslingual_holdout import generate_general_filler_corpus  # noqa: E402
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
    pilot_tokens: int = 1_000_000,
    holdout_train_dir: Optional[Path] = None,
    exposures_path: Optional[Path] = None,
    filler_docs_per_lang: int = 40,
    tokenizer=None,
) -> dict[str, Any]:
    """Materialize isolated 3-stream corpus for Arm A, B, C, or D (BUG-04/07/19/21).

    Three strictly decoupled streams so alignment 5% <-> 10% NEVER displaces source facts:
      1) Locked `fact_shards` under `corpus/facts/<bucket>/source.txt` + `indexes/fact_shard_<lang>.idx.jsonl`
         (identical across A, B, C, D; audited for exact disk materialization count!).
      2) Independent benign `general_filler` under `corpus/<bucket>/general_filler.txt`
         (absorbs the 5% <-> 10% alignment swap and prevents 2,000x fact memorization!).
      3) Alignment stream under `corpus/mixed/` (`indexed_shards` for B/C/D; unpaired docs for A).
    """
    if tokenizer is None:
        raise ValueError("exact BPE tokenizer required for pilot materialization")
    arm_corpus = run_dir / "corpus"
    arm_indexes = run_dir / "indexes"
    if arm_corpus.exists():
        shutil.rmtree(arm_corpus)
    if arm_indexes.exists():
        shutil.rmtree(arm_indexes)
    arm_corpus.mkdir(parents=True, exist_ok=True)
    arm_indexes.mkdir(parents=True, exist_ok=True)

    # Stream 2: Independent benign general multilingual prose filler (identical for same seed across A-D!)
    filler_info = generate_general_filler_corpus(
        arm_corpus, seed=seed, docs_per_lang=filler_docs_per_lang, use_bucket_names=True,
    )

    # Stream 1: Locked indexed source-fact shards (identical across A, B, C, D!)
    # Explicit fact_budget_pct=0 passes exposures_path=None and suppresses materialization.
    fact_shards: list[dict[str, Any]] = []
    if exposures_path is not None:
        if not exposures_path.is_file() or exposures_path.stat().st_size == 0:
            raise ValueError(f"missing required CLKT input: {exposures_path}")
        exp_by_lang: dict[str, list[dict[str, Any]]] = {lg: [] for lg in LANGS}
        for ln in exposures_path.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            sl = str(row.get("src_lang", "")).lower()
            if sl in exp_by_lang:
                exp_by_lang[sl].append(row)
        for lg in LANGS:
            rows_lg = exp_by_lang[lg]
            if not rows_lg:
                continue
            frecs = []
            for e in rows_lg:
                raw_stmts = e.get("statements")
                if isinstance(raw_stmts, list) and any(str(s).strip() for s in raw_stmts):
                    stmts = [str(s) for s in raw_stmts if str(s).strip()]
                else:
                    stmts = [str(e["statement"])]
                exp_n = max(len(stmts), int(e.get("exposure_count", len(stmts))))
                for rep_i in range(exp_n):
                    stmt = stmts[rep_i % len(stmts)]
                    chash = stable_sha256(stmt)
                    frecs.append({
                        "record_id": make_record_id(e["group_id"], "source_only", lg, None, chash, variant=f"fact:{rep_i}"),
                        "group_id": e["group_id"],
                        "fact_id": e["fact_id"],
                        "source_id": e.get("source_id", f"clkt_holdout:{e['fact_id']}"),
                        "domain": e.get("domain", "general"),
                        "task": "source_only",
                        "split": "train",
                        "src_lang": lg,
                        "tgt_lang": "",
                        "target_byte_offset": 0,
                        "text": stmt,
                    })
            ftxt = arm_corpus / "facts" / LANG_BUCKET_DIR[lg] / "source.txt"
            fidx = arm_indexes / f"fact_shard_{lg}.idx.jsonl"
            write_indexed_shard(frecs, ftxt, fidx, tokenizer=tokenizer)
            fact_shards.append({"text_path": _portable_path(ftxt), "index_path": _portable_path(fidx)})

    selected = _select_arm_edges(groups, rotate=spec["rotate_directions"], seed=seed)

    if not spec["paired"]:
        # Arm A: split every pair into TWO independent documents (zero cross-doc attention!)
        unpaired_docs: list[str] = []
        per_pass_paired_tokens = 0
        per_pass_unpaired_tokens = 0
        per_pass_overhead = 0
        directions_emitted: dict[str, int] = {}
        for grp, sl, tl in selected:
            s_txt = f"{CANONICAL_LANG_TAGS[sl]}\n{grp['texts'][sl]}"
            t_txt = f"{CANONICAL_LANG_TAGS[tl]}\n{grp['texts'][tl]}"
            unpaired_docs.append(s_txt)
            unpaired_docs.append(t_txt)
            # BUG-19: Measure ACTUAL paired vs unpaired token counts per pass, then scale proportionally
            # over the alignment budget (instead of adding a single-pass +37 token offset!).
            paired_txt, _ = render_pair(sl, tl, grp["texts"][sl], grp["texts"][tl], task=grp.get("task", "parallel"))
            n_unp = len(tokenizer.encode(s_txt, True, True)) + len(tokenizer.encode(t_txt, True, True))
            n_par = len(tokenizer.encode(paired_txt, True, True))
            per_pass_paired_tokens += n_par
            per_pass_unpaired_tokens += n_unp
            per_pass_overhead += max(0, n_unp - n_par)
            dkey = f"{sl}->mono+{tl}->mono"
            directions_emitted[dkey] = directions_emitted.get(dkey, 0) + 1

        align_budget_tokens = int(round(int(pilot_tokens) * float(spec["alignment_pct"]) / 100.0))
        overhead_ratio = float(per_pass_overhead) / float(max(1, per_pass_paired_tokens))
        scaled_boundary_tokens = max(per_pass_overhead, int(round(align_budget_tokens * overhead_ratio)))

        out_txt = arm_corpus / "mixed" / "arm_A_unpaired_docs.txt"
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        with out_txt.open("w", encoding="utf-8", newline="\n") as fh:
            for d in unpaired_docs:
                fh.write(d + f"\n{DOC_SEP}\n")
        return {
            "corpus_dir": arm_corpus,
            "indexed_shards": [],
            "fact_shards": fact_shards,
            "filler_docs": filler_info["total_docs"],
            "paired_required": False,
            "n_pairs": len(selected),
            "n_docs": len(unpaired_docs),
            "per_pass_bos_eos_overhead_tokens": per_pass_overhead,
            "bos_eos_compensation_tokens": scaled_boundary_tokens,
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
        "fact_shards": fact_shards,
        "filler_docs": filler_info["total_docs"],
        "paired_required": True,
        "n_pairs": info["records"],
        "n_docs": info["records"],
        "per_pass_bos_eos_overhead_tokens": 0,
        "bos_eos_compensation_tokens": 0,
        "directions_covered": len(info["by_direction"]),
        "directions_summary": info["by_direction"],
    }


def build_pilot_suite(
    base_config_path: Path,
    out_root: Path,
    data_dir: str = "",
    pilot_tokens: int = 1_000_000,
    seeds: list[int] | None = None,
    arms: list[str] | None = None,
    max_total_suite_tokens: int = 12_500_000,
    last_batch_reserve_tokens: int = 4096,
    leakage_audit_report: Optional[str] = None,
    pairs_fixture_path: Optional[Path] = None,
    holdout_train_dir: Optional[Path] = None,
    probes_path: Optional[Path] = None,
    eval_probes_path: Optional[Path] = None,
    unseen_path: Optional[Path] = None,
    exposures_path: Optional[Path] = None,
    arch_config: str = "config_1b_128k.json",
    vocab_dir: str = "vocab_10",
    fact_budget_pct: float = 5.0,
    fact_max_repeats: int = 16,
    filler_docs_per_lang: int = 40,
    execute: bool = False,
    runner_fn=None,
) -> dict[str, Any]:
    """Generate (and optionally execute) genuinely distinct A–D pilot arms with portable paths (BUG-18/29)."""
    seeds = seeds or [42, 43, 44]
    arm_codes = [a.strip().upper() for a in (arms or ["A", "B", "C", "D"]) if a.strip()]
    for ac in arm_codes:
        if ac not in PILOT_RUN_SPECS:
            raise ValueError(f"unknown pilot arm '{ac}' (expected subset of A,B,C,D)")
    if not arm_codes:
        raise ValueError("arms must not be empty")
    if pilot_tokens <= 0:
        raise ValueError(f"pilot_tokens must be > 0, got {pilot_tokens}")
    if isinstance(fact_budget_pct, bool):
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}")
    try:
        eff_fact_pct = float(fact_budget_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}") from exc
    if not math.isfinite(eff_fact_pct) or eff_fact_pct < 0 or eff_fact_pct >= 100:
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}")
    if type(fact_max_repeats) is not int or fact_max_repeats < 0:
        raise ValueError(f"invalid fact_max_repeats={fact_max_repeats!r}")
    if eff_fact_pct > 0:
        for path in (exposures_path, probes_path, unseen_path):
            if path is None or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"missing required CLKT input: {path}")
    else:
        exposures_path = None
    if probes_path is None or not probes_path.is_file() or probes_path.stat().st_size == 0:
        raise ValueError(f"missing required CLKT input: {probes_path}")

    # BUG-18: Enforce combined suite token budget BEFORE materializing or launching ANY arm!
    # Reserve last_batch_reserve_tokens per arm so overshoot on the final microbatch never breaks the cap.
    n_planned = len(seeds) * len(arm_codes)
    planned_with_reserve = n_planned * (int(pilot_tokens) + int(max(0, last_batch_reserve_tokens)))
    if max_total_suite_tokens > 0 and planned_with_reserve > int(max_total_suite_tokens):
        raise ValueError(
            f"planned pilot suite tokens ({planned_with_reserve:,} across {n_planned} runs including "
            f"{last_batch_reserve_tokens:,}/run last-batch reserve) exceeds --max_total_suite_tokens "
            f"({max_total_suite_tokens:,}). Reduce --pilot_tokens, --seeds, or --arms, or explicitly raise the cap."
        )

    base_cfg = json.loads(base_config_path.read_text(encoding="utf-8"))
    out_root.mkdir(parents=True, exist_ok=True)

    pfix = pairs_fixture_path or (ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl")
    groups = [json.loads(ln) for ln in pfix.read_text(encoding="utf-8").splitlines() if ln.strip()]

    # BUG-18 / BUG-29: Mandatory dev probes & unseen paths forwarded to every arm command
    dev_probes_p = eval_probes_path or (ROOT / "eval_data/clkt/dev_probes.jsonl")
    eff_unseen_p = unseen_path or (ROOT / "eval_data/clkt/unseen.jsonl")
    if not dev_probes_p.is_file() or dev_probes_p.stat().st_size == 0:
        raise FileNotFoundError(f"missing dev probes for pilot eval contract: {dev_probes_p}")
    if not eff_unseen_p.is_file() or eff_unseen_p.stat().st_size == 0:
        raise FileNotFoundError(f"missing unseen control for pilot eval contract: {eff_unseen_p}")
    # Verify dev_probes_p contains ONLY split=='dev' (never leak test split into training gate!)
    for ln in dev_probes_p.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            row = json.loads(ln)
            if str(row.get("split", "")).lower() != "dev":
                raise ValueError(f"eval_probes_path must contain only split=='dev' rows, got split={row.get('split')!r}")

    # Exact tokenizer is mandatory in proof mode; no byte-estimate fallback.
    from bpe_reference import BPEReference
    vdir_p = Path(vocab_dir)
    tok = BPEReference(vdir_p if vdir_p.is_absolute() else (ROOT / vdir_p))

    runs = []
    aborted_on_run_id: Optional[str] = None
    failed_exit_code: int = 0
    total_effective_tokens = 0
    for seed in seeds:
        for code in arm_codes:
            spec = PILOT_RUN_SPECS[code]
            run_id = f"pilot_{code}_seed{seed}"
            run_dir = out_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            mat = _materialize_arm_corpus(
                code=code, spec=spec, run_dir=run_dir, groups=groups, seed=seed,
                pilot_tokens=pilot_tokens,
                holdout_train_dir=holdout_train_dir,
                exposures_path=exposures_path,
                filler_docs_per_lang=filler_docs_per_lang,
                tokenizer=tok,
            )

            # Run real per-arm leakage audit before any command is emitted/launched
            ap = run_dir / "leakage_audit.json"
            rep = run_full_audit(
                corpus_root=mat["corpus_dir"],
                probes_path=probes_path,
                unseen_path=eff_unseen_p,
                exposures_path=(exposures_path if eff_fact_pct > 0 else None),
                out_report=ap,
                require_exposures_present=(eff_fact_pct > 0),
                allow_fact_free_training=(eff_fact_pct == 0),
            )
            if not rep["passed"]:
                raise RuntimeError(f"Arm {run_id} failed leakage audit: {rep['failure_reasons']}")
            if not rep["eligible_for_training"]:
                raise RuntimeError(f"Arm {run_id} failed leakage audit eligibility: {rep['failure_reasons']}")
            arm_audit_path: Optional[str] = _portable_path(ap)

            bos_eos_offset = int(mat["bos_eos_compensation_tokens"])
            eff_tokens = int(pilot_tokens) + bos_eos_offset
            total_effective_tokens += eff_tokens + int(max(0, last_batch_reserve_tokens))
            if max_total_suite_tokens > 0 and total_effective_tokens > int(max_total_suite_tokens):
                raise ValueError(
                    f"cumulative effective suite tokens ({total_effective_tokens:,}, including Arm A boundary "
                    f"compensation and last-batch reserve) exceeds --max_total_suite_tokens ({max_total_suite_tokens:,})."
                )
            pilot_meta = {
                "code": code,
                "label": spec["label"],
                "paired": spec["paired"],
                "rotate_directions": spec["rotate_directions"],
                "directions_covered": mat["directions_covered"],
                "n_pairs": mat["n_pairs"],
                "n_docs": mat["n_docs"],
                "filler_docs": mat["filler_docs"],
                "fact_budget_pct": eff_fact_pct,
                "fact_max_repeats": int(fact_max_repeats),
                "nominal_content_tokens": int(pilot_tokens),
                "per_pass_bos_eos_overhead_tokens": int(mat["per_pass_bos_eos_overhead_tokens"]),
                "bos_eos_compensation_tokens": bos_eos_offset,
                "effective_total_tokens": eff_tokens,
            }

            # BUG-07 / BUG-19: Pass pilot_run, fact_shards, fact_budget_pct & indexed_shards INTO compile_plan BEFORE hashing!
            manifest = compile_plan(
                base_cfg,
                alignment_pct=spec["alignment_pct"],
                pilot_tokens=eff_tokens,
                pilot_seq=4096,
                indexed_shards=mat["indexed_shards"],
                fact_shards=mat["fact_shards"],
                fact_budget_pct=eff_fact_pct,
                fact_max_repeats=int(fact_max_repeats),
                leakage_audit_report=arm_audit_path,
                seed=seed,
                paired_required=mat["paired_required"],
                pilot_run=pilot_meta,
            )
            mpath = run_dir / "manifest.json"
            with mpath.open("w", encoding="utf-8", newline="\n") as mfh:
                mfh.write(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

            arm_data_dir = _portable_path(mat["corpus_dir"])
            arm_eval_out = _portable_path(run_dir / "clkt_eval")
            cmd = [
                "python3", "scripts/train_pipeline.py",
                "--stages", "pretrain",
                "--data_dir", arm_data_dir,
                "--checkpoint_dir", _portable_path(run_dir / "checkpoints"),
                "--arch_config", arch_config,
                "--vocab_dir", vocab_dir,
                "--clkt_manifest", _portable_path(mpath),
                "--clkt_eval_probes", _portable_path(dev_probes_p),
                "--clkt_eval_unseen", _portable_path(eff_unseen_p),
                "--clkt_eval_out", arm_eval_out,
                "--max_tokens", str(eff_tokens),
                "--curriculum", manifest["curriculum"],
                "--lr_schedule", "wsd",
                "--seed", str(seed),
                "--run_json", _portable_path(run_dir / "run.json"),
            ]
            exec_rc = None
            if execute:
                exec_cmd = [sys.executable] + cmd[1:]
                if runner_fn is not None:
                    exec_rc = int(runner_fn(exec_cmd, run_id))
                else:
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
                "eval_out_dir": arm_eval_out,
                "manifest_path": _portable_path(mpath),
                "indexed_shards": manifest["indexed_shards"],
                "fact_shards": manifest["fact_shards"],
                "pilot_stream_shares_pct": manifest["pilot_stream_shares_pct"],
                "plan_fingerprint": manifest["plan_fingerprint"],
                "effective_total_tokens": eff_tokens,
                "executed": execute,
                "exit_code": exec_rc,
                "cmd": cmd,
            })
            # BUG-18: Fail-fast on first failing arm in --mode execute!
            if execute and exec_rc != 0:
                aborted_on_run_id = run_id
                failed_exit_code = int(exec_rc)
                break
        if aborted_on_run_id is not None:
            break

    suite = {
        "schema_version": SCHEMA_VERSION,
        "mode": "execute" if execute else "generate_only",
        "executed": execute,
        "pilot_tokens": int(pilot_tokens),
        "max_total_suite_tokens": int(max_total_suite_tokens),
        "last_batch_reserve_tokens": int(last_batch_reserve_tokens),
        "total_planned_tokens_with_reserve": total_effective_tokens,
        "seeds": seeds,
        "arms": arm_codes,
        "aborted_on_run_id": aborted_on_run_id,
        "failed_exit_code": failed_exit_code,
        "comparisons": [
            {"name": "B_minus_A", "desc": "benefit of intact pairs vs unpaired control", "cand": "B", "base": "A"},
            {"name": "C_minus_B", "desc": "benefit of rotated 30-dir vs conventional order", "cand": "C", "base": "B"},
            {"name": "D_minus_C", "desc": "trade-off of 10% vs 5% alignment replacing general", "cand": "D", "base": "C"},
        ],
        "runs": runs,
    }
    with (out_root / "pilot_suite.json").open("w", encoding="utf-8", newline="\n") as sfh:
        sfh.write(json.dumps(suite, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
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
    ap.add_argument("--probes", default="eval_data/clkt/probes.jsonl",
                    help="Full probes JSONL for leakage audit coverage")
    ap.add_argument("--eval_probes", default="eval_data/clkt/dev_probes.jsonl",
                    help="Dev-only probes JSONL forwarded to --clkt_eval_probes (BUG-18/29)")
    ap.add_argument("--unseen", default="eval_data/clkt/unseen.jsonl")
    ap.add_argument("--exposures", default="data/clkt/manifests/exposures.jsonl")
    ap.add_argument("--pilot_tokens", type=int, default=1_000_000,
                    help="Nominal content tokens per arm (safe default: 1,000,000)")
    ap.add_argument("--max_total_suite_tokens", type=int, default=12_500_000,
                    help="Hard cap on total suite tokens including last-batch reserve (BUG-18)")
    ap.add_argument("--last_batch_reserve_tokens", type=int, default=4096)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--arms", default="A,B,C,D", help="Subset of arms to generate/run (e.g. A,B)")
    ap.add_argument("--fact_budget_pct", type=float, default=5.0,
                    help="Source-only fact budget share %% (0 disables fact stream explicitly)")
    ap.add_argument("--fact_max_repeats", type=int, default=16,
                    help="Per-record repeat cap across the run (0 = unlimited, not zero budget)")
    ap.add_argument("--mode", choices=("generate", "execute"), default="generate")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    arms = [x.strip().upper() for x in args.arms.split(",") if x.strip()]
    ht = _r(args.holdout_train)
    try:
        suite = build_pilot_suite(
            base_config_path=_r(args.config),
            out_root=_r(args.out),
            pilot_tokens=args.pilot_tokens,
            seeds=seeds,
            arms=arms,
            max_total_suite_tokens=args.max_total_suite_tokens,
            last_batch_reserve_tokens=args.last_batch_reserve_tokens,
            pairs_fixture_path=_r(args.pairs_fixture),
            holdout_train_dir=ht if ht.is_dir() else None,
            probes_path=_r(args.probes),
            eval_probes_path=_r(args.eval_probes),
            unseen_path=_r(args.unseen),
            exposures_path=(_r(args.exposures) if args.fact_budget_pct > 0 else None),
            fact_budget_pct=args.fact_budget_pct,
            fact_max_repeats=args.fact_max_repeats,
            execute=(args.mode == "execute"),
        )
    except (ValueError, FileNotFoundError, RuntimeError) as e:
        print(f"[CLKT-PILOT ERROR] {e}", file=sys.stderr)
        return 1

    print(f"[CLKT-PILOT] mode={suite['mode']} runs={len(suite['runs'])} -> {_portable_path(_r(args.out) / 'pilot_suite.json')}")
    for r in suite["runs"][:4]:
        print(f"  [{r['run_id']}] paired={r['paired']} rot={r['rotate_directions']} dirs={r['directions_covered']} tokens={r['effective_total_tokens']:,} fp={r['plan_fingerprint']}")
    if suite.get("aborted_on_run_id"):
        print(
            f"[CLKT-PILOT ABORT] stopped at {suite['aborted_on_run_id']} with exit_code={suite['failed_exit_code']}",
            file=sys.stderr,
        )
        return int(suite["failed_exit_code"] or 1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
