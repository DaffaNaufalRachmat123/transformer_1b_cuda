#!/usr/bin/env python3
"""run_clkt_pilot.py — Controlled 4K causal pilot orchestrator for Runs A, B, C, D (P4.09).

Runs:
  A: Unpaired same text (source & target separated into independent documents; control for exposure
     without cross-document attention; adjusts for BOS/END boundary token count difference vs B!)
  B: Intact pairs, conventional order (EN-first where available), 5% alignment
  C: Intact pairs, rotated directions across all 30 pairs, 5% alignment
  D: Intact pairs, rotated directions, 10% alignment replacing 5 points of general

All 4 runs share identical tokenizer, seed(s), pilot token budget, 4K context, and source-fact
exposures, written to isolated run directories with reproducible manifests and fingerprints.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import SCHEMA_VERSION, stable_sha256  # noqa: E402
from compile_clkt_plan import compile_plan  # noqa: E402
from eval_crosslingual_transfer import compare_on_shared_known, collapse_predictions_to_fact_rows  # noqa: E402

PILOT_RUN_SPECS: dict[str, dict[str, Any]] = {
    "A": {
        "label": "unpaired_control_5pct",
        "paired": False,
        "rotate_directions": False,
        "alignment_pct": 5,
        "extra_bos_eos_per_pair": 2,  # A splits 1 pair into 2 docs -> +2 boundary tokens (1 extra BOS + 1 extra END)
    },
    "B": {
        "label": "paired_conventional_5pct",
        "paired": True,
        "rotate_directions": False,
        "alignment_pct": 5,
        "extra_bos_eos_per_pair": 0,
    },
    "C": {
        "label": "paired_rotated_5pct",
        "paired": True,
        "rotate_directions": True,
        "alignment_pct": 5,
        "extra_bos_eos_per_pair": 0,
    },
    "D": {
        "label": "paired_rotated_10pct",
        "paired": True,
        "rotate_directions": True,
        "alignment_pct": 10,
        "extra_bos_eos_per_pair": 0,
    },
}


def build_pilot_suite(
    base_config_path: Path,
    out_root: Path,
    data_dir: str,
    pilot_tokens: int = 100_000_000,
    seeds: list[int] | None = None,
    leakage_audit_report: Optional[str] = None,
    estimated_pairs_in_pilot: int = 100_000,
    arch_config: str = "config_1b_128k.json",
    vocab_dir: str = "vocab_10",
) -> dict[str, Any]:
    """Generate isolated A–D pilot manifests, commands, and BOS/END-compensated token budgets."""
    seeds = seeds or [42, 43, 44]
    base_cfg = json.loads(base_config_path.read_text(encoding="utf-8"))
    out_root.mkdir(parents=True, exist_ok=True)

    runs = []
    for seed in seeds:
        for code in ("A", "B", "C", "D"):
            spec = PILOT_RUN_SPECS[code]
            run_id = f"pilot_{code}_seed{seed}"
            run_dir = out_root / run_id
            run_dir.mkdir(parents=True, exist_ok=True)

            # Compensate A's extra BOS+END tokens so content token exposure matches B exactly!
            bos_eos_offset = int(spec["extra_bos_eos_per_pair"]) * int(estimated_pairs_in_pilot)
            eff_tokens = int(pilot_tokens) + bos_eos_offset

            manifest = compile_plan(
                base_cfg,
                alignment_pct=spec["alignment_pct"],
                pilot_tokens=eff_tokens,
                pilot_seq=4096,
                leakage_audit_report=leakage_audit_report,
                seed=seed,
            )
            manifest["pilot_run"] = {
                "code": code,
                "label": spec["label"],
                "paired": spec["paired"],
                "rotate_directions": spec["rotate_directions"],
                "nominal_content_tokens": int(pilot_tokens),
                "bos_eos_compensation_tokens": bos_eos_offset,
                "effective_total_tokens": eff_tokens,
            }
            mpath = run_dir / "manifest.json"
            mpath.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

            cmd = [
                sys.executable, "scripts/train_pipeline.py",
                "--stages", "pretrain",
                "--data_dir", data_dir,
                "--checkpoint_dir", str(run_dir / "checkpoints"),
                "--arch_config", arch_config,
                "--vocab_dir", vocab_dir,
                "--clkt_manifest", str(mpath),
                "--max_tokens", str(eff_tokens),
                "--curriculum", manifest["curriculum"],
                "--lr_schedule", "wsd",
                "--seed", str(seed),
                "--run_json", str(run_dir / "run.json"),
            ]
            runs.append({
                "run_id": run_id,
                "code": code,
                "seed": seed,
                "label": spec["label"],
                "run_dir": str(run_dir),
                "manifest_path": str(mpath),
                "plan_fingerprint": manifest["plan_fingerprint"],
                "effective_total_tokens": eff_tokens,
                "cmd": cmd,
            })

    suite = {
        "schema_version": SCHEMA_VERSION,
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
    ap = argparse.ArgumentParser(description="Build & orchestrate controlled 4K CLKT pilot runs A-D (P4.09)")
    ap.add_argument("--config", default="llm_data_pipeline/configs/clkt_180b.json")
    ap.add_argument("--out", default="results/clkt/pilot_4k")
    ap.add_argument("--data_dir", default="sample_data_10mb")
    ap.add_argument("--pilot_tokens", type=int, default=100_000_000)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--leakage_audit_report", default="")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    suite = build_pilot_suite(
        base_config_path=_r(args.config),
        out_root=_r(args.out),
        data_dir=args.data_dir,
        pilot_tokens=args.pilot_tokens,
        seeds=seeds,
        leakage_audit_report=(args.leakage_audit_report or None),
    )
    print(f"[CLKT-PILOT] Generated {len(suite['runs'])} isolated pilot manifests -> {_r(args.out) / 'pilot_suite.json'}")
    if args.dry_run:
        for r in suite["runs"][:4]:
            print(f"  [{r['run_id']}] tokens={r['effective_total_tokens']:,} fp={r['plan_fingerprint']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
