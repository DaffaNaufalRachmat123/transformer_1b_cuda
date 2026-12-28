#!/usr/bin/env python3
"""report_clkt.py — Scale/pilot aggregator and GO / HOLD / INCONCLUSIVE decision engine (P5.06 / P5.07).

Joins baseline vs candidate runs by `(run_id, checkpoint, probe_version, fact_id)`:
  - Halts immediately if probe versions differ between compared runs.
  - Separates base vs SFT, closed-book vs evidence-QA, dev vs test.
  - Computes paired intersection deltas, 95% cluster bootstrap CI, min known facts per source
    language, macro non-EN, weakest direction, monolingual regression, GPU-hours, and cost per +1 pt.
  - Emits `report.json` and `decision.md` (`GO`, `HOLD`, or `INCONCLUSIVE`).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import LANGS, SCHEMA_VERSION  # noqa: E402
from eval_crosslingual_transfer import (  # noqa: E402
    collapse_predictions_to_fact_rows,
    summarize_matrix,
    transfer_matrix,
)


def _paired_bootstrap_delta(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster-bootstrap paired delta (candidate - baseline) by group_id/fact_id."""
    map_b = {r["fact_id"]: r for r in base_rows}
    map_c = {r["fact_id"]: r for r in cand_rows}
    common_ids = sorted(set(map_b) & set(map_c))
    if not common_ids:
        return {"shared_facts": 0, "delta_combined_ci95": None, "delta_transfer_ci95": None}

    by_grp: dict[str, list[str]] = defaultdict(list)
    for fid in common_ids:
        gid = str(map_b[fid].get("group_id") or fid)
        by_grp[gid].append(fid)
    gkeys = sorted(by_grp.keys())
    rng = random.Random(seed)
    d_comb, d_trans = [], []
    for _ in range(n_boot):
        sb, sc = [], []
        for _ in range(len(gkeys)):
            for fid in by_grp[rng.choice(gkeys)]:
                sb.append(map_b[fid])
                sc.append(map_c[fid])
        mb = summarize_matrix(transfer_matrix(sb))
        mc = summarize_matrix(transfer_matrix(sc))
        if mb["macro_combined_transfer_30"] is not None and mc["macro_combined_transfer_30"] is not None:
            d_comb.append(mc["macro_combined_transfer_30"] - mb["macro_combined_transfer_30"])
        if mb["macro_transfer_30"] is not None and mc["macro_transfer_30"] is not None:
            d_trans.append(mc["macro_transfer_30"] - mb["macro_transfer_30"])

    def _ci(arr: list[float]):
        if not arr:
            return None
        arr.sort()
        return [round(arr[int(0.025 * (len(arr) - 1))], 4), round(arr[int(0.975 * (len(arr) - 1))], 4)]

    return {
        "shared_facts": len(common_ids),
        "delta_combined_ci95": _ci(d_comb),
        "delta_transfer_ci95": _ci(d_trans),
    }


def decide_scale_gate(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    min_known_per_src: int = 100,
    max_regression_pp: float = 1.0,
    max_unseen_guess_rate: float = 0.05,
    n_boot: int = 500,
) -> dict[str, Any]:
    """Evaluate exact P5 decision rules -> GO / HOLD / INCONCLUSIVE.

    Both `baseline` and `candidate` dicts contain:
      - `run_id`, `label`, `checkpoint`, `checkpoint_hash`, `probe_version`, `split` (dev/test),
        `stage_type` (base/sft), `eval_type` (closed_book/evidence_qa),
      - `fact_rows` (list of collapsed fact rows),
      - `unseen_leaked` (bool) or `unseen_guess_rate` (float),
      - `leakage_audit_passed` (bool, default True),
      - `gpu_hours` (float), `cost_usd` (float), `data_deficits` (dict),
      - optional `control_beats_unpaired` (bool, default True).
    """
    # Halt if comparing mismatched probe versions, splits, or eval types!
    for field in ("probe_version", "split", "eval_type", "stage_type"):
        if baseline.get(field) != candidate.get(field):
            raise ValueError(
                f"Cannot compare runs with mismatched {field}: "
                f"baseline={baseline.get(field)} vs candidate={candidate.get(field)}"
            )

    b_rows = baseline["fact_rows"]
    c_rows = candidate["fact_rows"]
    b_mat = transfer_matrix(b_rows)
    c_mat = transfer_matrix(c_rows)
    b_sum = summarize_matrix(b_mat)
    c_sum = summarize_matrix(c_mat)
    boot = _paired_bootstrap_delta(b_rows, c_rows, n_boot=n_boot)

    # Known facts per source language
    known_by_src_cand = {
        lg: sum(1 for r in c_rows if r.get("src_lang") == lg and r["correct"].get(lg))
        for lg in LANGS
    }
    min_known = min(known_by_src_cand.values()) if known_by_src_cand else 0

    delta_transfer = (
        (c_sum["macro_transfer_30"] - b_sum["macro_transfer_30"])
        if (c_sum["macro_transfer_30"] is not None and b_sum["macro_transfer_30"] is not None)
        else None
    )
    delta_combined = (
        (c_sum["macro_combined_transfer_30"] - b_sum["macro_combined_transfer_30"])
        if (c_sum["macro_combined_transfer_30"] is not None and b_sum["macro_combined_transfer_30"] is not None)
        else None
    )
    delta_non_en = (
        (c_sum["macro_transfer_non_en_20"] - b_sum["macro_transfer_non_en_20"])
        if (c_sum["macro_transfer_non_en_20"] is not None and b_sum["macro_transfer_non_en_20"] is not None)
        else None
    )
    delta_src_acc = (
        (c_sum["macro_acc_src"] - b_sum["macro_acc_src"])
        if (c_sum["macro_acc_src"] is not None and b_sum["macro_acc_src"] is not None)
        else None
    )

    mono_reg_pp = (-100.0 * delta_src_acc) if (delta_src_acc is not None and delta_src_acc < 0) else 0.0
    non_en_reg_pp = (-100.0 * delta_non_en) if (delta_non_en is not None and delta_non_en < 0) else 0.0

    ci_comb = boot.get("delta_combined_ci95")
    ci_low_positive = (ci_comb is not None and ci_comb[0] > 0.0)

    extra_cost = max(0.0, float(candidate.get("cost_usd", 0.0)) - float(baseline.get("cost_usd", 0.0)))
    gain_pts = (100.0 * delta_combined) if (delta_combined is not None and delta_combined > 0) else 0.0
    cost_per_pt = round(extra_cost / gain_pts, 4) if gain_pts > 0 else None

    # Decision tree (P5.07 strict order!)
    unseen_leaked = (
        bool(candidate.get("unseen_leaked", False))
        or bool(baseline.get("unseen_leaked", False))
        or (candidate.get("unseen_guess_rate") is not None and float(candidate["unseen_guess_rate"]) > max_unseen_guess_rate)
        or (baseline.get("unseen_guess_rate") is not None and float(baseline["unseen_guess_rate"]) > max_unseen_guess_rate)
    )
    audit_failed = (not candidate.get("leakage_audit_passed", True)) or (not baseline.get("leakage_audit_passed", True))
    control_ok = bool(baseline.get("control_beats_unpaired", True))

    reasons: list[str] = []
    return_phase = None

    if unseen_leaked or audit_failed:
        decision = "HOLD"
        selected = "none"
        return_phase = "P1"
        if unseen_leaked:
            reasons.append("Negative control (unseen facts) shows leakage above threshold — blocks promotion even if scores rise.")
        if audit_failed:
            reasons.append("Leakage audit failed.")
    elif min_known < min_known_per_src:
        decision = "INCONCLUSIVE"
        selected = "none"
        return_phase = "P1/P4"
        reasons.append(
            f"Minimum known source facts per language is {min_known} (< required {min_known_per_src}); "
            "increase source fact coverage before deciding."
        )
    elif not control_ok:
        decision = "HOLD"
        selected = "none"
        return_phase = "P1-P3"
        reasons.append("Paired control did not outperform unpaired baseline; inspect P1-P3 before scaling.")
    elif ci_low_positive and (delta_transfer is not None and delta_transfer > 0) and mono_reg_pp <= max_regression_pp and non_en_reg_pp <= max_regression_pp:
        decision = "GO"
        selected = candidate.get("label") or candidate.get("run_id") or "candidate_10pct"
        reasons.append(
            f"Candidate beats control with 95% CI lower bound {ci_comb[0]:+.4f} > 0, "
            f"transfer delta {100*delta_transfer:+.2f}pp, mono reg {mono_reg_pp:.2f}pp <= {max_regression_pp}pp."
        )
    else:
        # Candidate 10% did not beat control 5% -> select 5% control ONLY if control quality checks pass
        decision = "GO"
        selected = baseline.get("label") or baseline.get("run_id") or "control_5pct"
        reasons.append(
            "Candidate did not statistically outperform control without exceeding regression tolerance; "
            f"retaining control '{selected}' (control quality checks passed)."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "decision": decision,
        "selected_candidate": selected,
        "return_phase": return_phase,
        "reasons": reasons,
        "probe_version": candidate.get("probe_version"),
        "split": candidate.get("split"),
        "stage_type": candidate.get("stage_type"),
        "eval_type": candidate.get("eval_type"),
        "baseline": {
            "run_id": baseline.get("run_id"),
            "checkpoint": baseline.get("checkpoint"),
            "checkpoint_hash": baseline.get("checkpoint_hash"),
            "gpu_hours": baseline.get("gpu_hours", 0.0),
            "cost_usd": baseline.get("cost_usd", 0.0),
            "summary": b_sum,
        },
        "candidate": {
            "run_id": candidate.get("run_id"),
            "checkpoint": candidate.get("checkpoint"),
            "checkpoint_hash": candidate.get("checkpoint_hash"),
            "gpu_hours": candidate.get("gpu_hours", 0.0),
            "cost_usd": candidate.get("cost_usd", 0.0),
            "summary": c_sum,
        },
        "paired_deltas": {
            "delta_macro_transfer_30": delta_transfer,
            "delta_macro_combined_30": delta_combined,
            "delta_macro_non_en_20": delta_non_en,
            "delta_macro_acc_src": delta_src_acc,
            "mono_regression_pp": round(mono_reg_pp, 3),
            "non_en_regression_pp": round(non_en_reg_pp, 3),
            "bootstrap": boot,
            "known_by_src_candidate": known_by_src_cand,
            "min_known_per_src": min_known,
            "cost_usd_per_point_gain": cost_per_pt,
        },
        "data_deficits": candidate.get("data_deficits") or {},
    }


def write_decision_markdown(out_dir: Path, result: dict[str, Any]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    pd = result["paired_deltas"]
    fmt = lambda v: "N/A" if v is None else f"{100.0 * v:+.2f} pp"
    lines = [
        f"# CLKT Scale Decision — **{result['decision']}**",
        "",
        f"- **Selected Candidate:** `{result['selected_candidate']}`",
        f"- **Probe Version / Split / Eval:** `{result['probe_version']}` / `{result['split']}` / `{result['stage_type']}` / `{result['eval_type']}`",
        f"- **Baseline Checkpoint:** `{result['baseline']['checkpoint']}` (hash: `{result['baseline']['checkpoint_hash']}`)",
        f"- **Candidate Checkpoint:** `{result['candidate']['checkpoint']}` (hash: `{result['candidate']['checkpoint_hash']}`)",
        f"- **Return Phase (if HOLD/INCONCLUSIVE):** `{result['return_phase'] or 'none'}`",
        "",
        "## Reasons",
        "",
    ]
    for r in result["reasons"]:
        lines.append(f"- {r}")
    lines += [
        "",
        "## Key Metrics (Candidate − Baseline)",
        "",
        f"- **Delta Macro Transfer (30-dir):** {fmt(pd['delta_macro_transfer_30'])}",
        f"- **Delta Macro Combined (correct && lang_ok):** {fmt(pd['delta_macro_combined_30'])} (95% CI: `{pd['bootstrap']['delta_combined_ci95']}`)",
        f"- **Delta Macro Non-EN (20-dir):** {fmt(pd['delta_macro_non_en_20'])}",
        f"- **Monolingual Regression:** {pd['mono_regression_pp']:.2f} pp | **Non-EN Regression:** {pd['non_en_regression_pp']:.2f} pp",
        f"- **Min Known Source Facts / Lang:** `{pd['min_known_per_src']}` (`{pd['known_by_src_candidate']}`)",
        f"- **Weakest Direction (Candidate):** `{result['candidate']['summary']['weakest_direction']}`",
        f"- **GPU-Hours (Base / Cand):** `{result['baseline']['gpu_hours']}` / `{result['candidate']['gpu_hours']}`",
        f"- **Cost per +1 pt Gain (USD):** `{pd['cost_usd_per_point_gain']}`",
        f"- **Data Deficits:** `{result['data_deficits']}`",
        "",
    ]
    dec_path = out_dir / "decision.md"
    dec_path.write_text("\n".join(lines), encoding="utf-8")
    return dec_path


def main() -> int:
    ap = argparse.ArgumentParser(description="Aggregate CLKT runs and emit decision.md (P5.06 / P5.07)")
    ap.add_argument("--baseline_json", required=True, help="JSON describing baseline run & predictions_path")
    ap.add_argument("--candidate_json", required=True, help="JSON describing candidate run & predictions_path")
    ap.add_argument("--out", required=True, help="Output directory for report.json and decision.md")
    ap.add_argument("--min_known", type=int, default=100)
    ap.add_argument("--n_boot", type=int, default=500)
    args = ap.parse_args()

    def _load_run(p: Path) -> dict[str, Any]:
        obj = json.loads(p.read_text(encoding="utf-8"))
        if "fact_rows" not in obj and obj.get("predictions_path"):
            preds = [json.loads(ln) for ln in Path(obj["predictions_path"]).read_text(encoding="utf-8").splitlines() if ln.strip()]
            obj["fact_rows"] = collapse_predictions_to_fact_rows(preds)
        return obj

    b = _load_run(Path(args.baseline_json))
    c = _load_run(Path(args.candidate_json))
    res = decide_scale_gate(b, c, min_known_per_src=args.min_known, n_boot=args.n_boot)
    dec_p = write_decision_markdown(Path(args.out), res)
    print(f"[CLKT-DECISION] {res['decision']} (selected={res['selected_candidate']}) -> {dec_p}")
    return 0 if res["decision"] == "GO" else 1


if __name__ == "__main__":
    sys.exit(main())
