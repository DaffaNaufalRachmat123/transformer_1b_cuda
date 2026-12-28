#!/usr/bin/env python3
"""compile_clkt_plan.py — Single-source integer 5D budget & curriculum compiler (P4.01).

Functions:
  - validate_plan(cfg)
  - allocate_integer_tokens(total, weights)
  - emit_curriculum(phases)
  - compile_plan(cfg, alignment_pct=None, pilot_tokens=None, pilot_seq=4096, ...)

Guarantees exact integer sums across phases, budget groups, and alignment sub-quotas via
deterministic largest-remainder distribution.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    BUDGET_GROUPS,
    LANGS,
    MASTERPLAN_TO_BUDGET_GROUP,
    SCHEMA_VERSION,
    stable_sha256,
)

DEFAULT_ROPE_THETAS = [500000, 500000, 750000, 1000000, 2500000, 5000000]


def validate_plan(cfg: dict[str, Any]) -> None:
    total = int(cfg.get("total_tokens", 0))
    if total <= 0:
        raise ValueError(f"total_tokens must be > 0, got {total}")
    phase_pct = cfg.get("phase_pct") or []
    context = cfg.get("context") or []
    if not phase_pct or len(phase_pct) != len(context):
        raise ValueError("phase_pct and context must have equal non-zero lengths")
    if sum(phase_pct) != 100:
        raise ValueError(f"phase_pct must sum to 100, got {sum(phase_pct)}")
    if any(int(c) <= 0 for c in context):
        raise ValueError(f"invalid context sizes: {context}")
    apct = int(cfg.get("alignment_pct", 10))
    if not (0 <= apct <= 50):
        raise ValueError(f"alignment_pct out of range [0, 50]: {apct}")


def allocate_integer_tokens(total: int, weights: dict[str, int | float]) -> dict[str, int]:
    """Deterministic largest-remainder integer allocation summing EXACTLY to `total`."""
    if total < 0:
        raise ValueError("total must be >= 0")
    keys = list(weights.keys())
    wsum = sum(float(weights[k]) for k in keys)
    if wsum <= 0:
        raise ValueError("weights sum must be > 0")
    exact = {k: (total * float(weights[k])) / wsum for k in keys}
    floors = {k: int(exact[k]) for k in keys}
    rem = total - sum(floors.values())
    # Deterministic tie-break: largest fractional remainder, then original key order
    order = sorted(range(len(keys)), key=lambda i: (-(exact[keys[i]] - floors[keys[i]]), i))
    for idx in order[:rem]:
        floors[keys[idx]] += 1
    assert sum(floors.values()) == total
    return floors


def emit_curriculum(phases: list[dict[str, Any]]) -> str:
    """Emit explicit `seq:tokens@theta,...` string consumable by train_cuda.cu --curriculum."""
    parts = []
    for p in phases:
        seq = int(p["seq_len"])
        toks = int(p["phase_tokens"])
        theta = int(p.get("rope_theta_global", 500000))
        parts.append(f"{seq}:{toks}@{theta}")
    return ",".join(parts)


def compile_plan(
    cfg: dict[str, Any],
    alignment_pct: Optional[int] = None,
    pilot_tokens: Optional[int] = None,
    pilot_seq: int = 4096,
    indexed_shards: Optional[list[dict[str, str]]] = None,
    leakage_audit_report: Optional[str] = None,
    seed: Optional[int] = None,
) -> dict[str, Any]:
    validate_plan(cfg)
    apct = int(cfg["alignment_pct"] if alignment_pct is None else alignment_pct)
    eff_seed = int(cfg.get("seed", 42) if seed is None else seed)

    # Swap general <-> alignment cleanly (control 5% vs candidate 10% keeps knowledge=45%, code=20%)
    shares = {
        "knowledge": 45,
        "code": 20,
        "alignment": apct,
        "general": 100 - 45 - 20 - apct,
    }
    if shares["general"] < 0:
        raise ValueError(f"alignment_pct={apct} leaves negative general share")

    sub_ratio = cfg.get("alignment_subquotas_ratio") or {
        "parallel": 6, "wiki_comparable": 4, "interleaved": 3,
        "anchor": 2, "qa": 2, "code_switch": 1,
    }

    if pilot_tokens is not None and pilot_tokens > 0:
        total = int(pilot_tokens)
        phase_list = [{
            "phase_idx": 0,
            "label": f"pilot_{pilot_seq}",
            "seq_len": int(pilot_seq),
            "phase_pct": 100,
            "rope_theta_global": 500000,
            "phase_tokens": total,
        }]
    else:
        total = int(cfg["total_tokens"])
        phase_pct = list(cfg["phase_pct"])
        contexts = list(cfg["context"])
        thetas = list(cfg.get("rope_theta_global") or DEFAULT_ROPE_THETAS)
        labels = list(cfg.get("phase_labels") or [f"p{i+1}" for i in range(len(contexts))])
        phase_alloc = allocate_integer_tokens(total, {str(i): phase_pct[i] for i in range(len(phase_pct))})
        phase_list = []
        for i in range(len(contexts)):
            phase_list.append({
                "phase_idx": i,
                "label": labels[i],
                "seq_len": int(contexts[i]),
                "phase_pct": int(phase_pct[i]),
                "rope_theta_global": int(thetas[i]),
                "phase_tokens": phase_alloc[str(i)],
            })

    # Per-phase 4-bucket & alignment sub-quota integer allocations
    totals_by_group = {g: 0 for g in BUDGET_GROUPS}
    totals_by_align_sub = {k: 0 for k in sub_ratio}
    for p in phase_list:
        p_alloc = allocate_integer_tokens(p["phase_tokens"], shares)
        p["budget_tokens"] = p_alloc
        p["alignment_tokens"] = p_alloc["alignment"]
        p["alignment_subquotas"] = allocate_integer_tokens(p_alloc["alignment"], sub_ratio)
        for g in BUDGET_GROUPS:
            totals_by_group[g] += p_alloc[g]
        for k, v in p["alignment_subquotas"].items():
            totals_by_align_sub[k] += v

    curriculum_str = emit_curriculum(phase_list)
    compiled = {
        "schema_version": SCHEMA_VERSION,
        "plan_name": cfg.get("plan_name", "clkt_plan"),
        "mode": "pilot" if (pilot_tokens is not None and pilot_tokens > 0) else "full",
        "total_tokens": total,
        "alignment_pct": apct,
        "budget_unit": "exposure_tokens",
        "seed": eff_seed,
        "arch_config": cfg.get("arch_config", "config_1b_128k.json"),
        "vocab_dir": cfg.get("vocab_dir", "vocab_10"),
        "lr_schedule": cfg.get("lr_schedule", "wsd"),
        "max_group_repeats": int(cfg.get("max_group_repeats", 4)),
        "curriculum": curriculum_str,
        "budget_shares_pct": shares,
        "budget_totals": totals_by_group,
        "alignment_subquotas_total": totals_by_align_sub,
        "masterplan_domain_mapping": dict(MASTERPLAN_TO_BUDGET_GROUP),
        "languages": list(cfg.get("languages") or LANGS),
        "n_directions": len(ALL_30_DIRECTIONS),
        "phases": phase_list,
        "indexed_shards": indexed_shards or [],
        "leakage_audit_report": leakage_audit_report,
    }
    compiled["plan_fingerprint"] = stable_sha256(compiled)[:24]
    return compiled


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile CLKT 5D budget JSON into integer manifest & --curriculum (P4.01)")
    ap.add_argument("--config", required=True, help="e.g. llm_data_pipeline/configs/clkt_180b.json")
    ap.add_argument("--out", required=True, help="Output compiled manifest JSON path")
    ap.add_argument("--alignment_pct", type=int, default=None, help="Override alignment % (e.g. 5 for control, 10 for candidate)")
    ap.add_argument("--pilot_tokens", type=int, default=0, help="If >0, compile single-phase 4K pilot plan with N tokens")
    ap.add_argument("--pilot_seq", type=int, default=4096)
    ap.add_argument("--leakage_audit_report", default="", help="Optional path to verified leakage audit JSON")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    cfg = json.loads(_r(args.config).read_text(encoding="utf-8"))
    compiled = compile_plan(
        cfg,
        alignment_pct=args.alignment_pct,
        pilot_tokens=(args.pilot_tokens if args.pilot_tokens > 0 else None),
        pilot_seq=args.pilot_seq,
        leakage_audit_report=(args.leakage_audit_report or None),
        seed=args.seed,
    )
    out_p = _r(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(compiled, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"[compile_clkt_plan] {compiled['plan_name']} total={compiled['total_tokens']:,} "
        f"align={compiled['alignment_pct']}% ({compiled['budget_totals']['alignment']:,}) "
        f"fp={compiled['plan_fingerprint']} -> {out_p}"
    )
    print(f"  --curriculum {compiled['curriculum']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
