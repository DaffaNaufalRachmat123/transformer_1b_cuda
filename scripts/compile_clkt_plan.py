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
    file_sha256,
    stable_sha256,
)


def _portable_path(p: Path | str) -> str:
    pp = Path(p)
    try:
        rel = pp.resolve().relative_to(ROOT.resolve())
        return str(rel).replace("\\", "/")
    except Exception:
        return str(pp).replace("\\", "/")


def validate_indexed_shards(
    shards: list[dict[str, Any]],
    base_dir: Optional[Path] = None,
    allow_mono: bool = False,
) -> list[dict[str, Any]]:
    """BUG-04 / BUG-19: Validate indexed shard specs (alignment or locked fact shards) and attach file hashes."""
    validated = []
    bdir = base_dir or ROOT
    for item in shards:
        t_raw = str(item.get("text_path", "")).strip()
        i_raw = str(item.get("index_path", "")).strip()
        if not t_raw or not i_raw:
            raise ValueError(f"indexed_shard missing text_path or index_path: {item}")
        tp = Path(t_raw) if Path(t_raw).is_absolute() else (bdir / t_raw)
        ip = Path(i_raw) if Path(i_raw).is_absolute() else (bdir / i_raw)
        if not tp.is_file():
            raise FileNotFoundError(f"indexed shard text_path missing: {tp}")
        if not ip.is_file():
            raise FileNotFoundError(f"indexed shard index_path missing: {ip}")
        fsize = tp.stat().st_size
        if fsize <= 0:
            raise ValueError(f"indexed shard text_path is empty: {tp}")

        n_recs = 0
        dirs: dict[str, int] = {}
        tasks: dict[str, int] = {}
        for ln in ip.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            off = int(row["byte_offset"])
            blen = int(row["byte_length"])
            toff = int(row.get("target_byte_offset", 0))
            if off < 0 or blen <= 0 or off + blen > fsize:
                raise ValueError(f"out-of-bounds offset in {ip}: {off}+{blen} > {fsize}")
            if not allow_mono and (toff < 0 or toff >= blen):
                raise ValueError(f"invalid target_byte_offset={toff} for byte_length={blen} in {ip}")
            if not row.get("record_id") or not row.get("checksum"):
                raise ValueError(f"missing record_id or checksum in {ip}")
            n_recs += 1
            dk = f"{row.get('src_lang','unknown')}->{row.get('tgt_lang','unknown')}"
            dirs[dk] = dirs.get(dk, 0) + 1
            tk = str(row.get("task", "parallel"))
            tasks[tk] = tasks.get(tk, 0) + 1
        if n_recs == 0:
            raise ValueError(f"indexed shard index has zero records: {ip}")

        validated.append({
            "text_path": _portable_path(tp),
            "index_path": _portable_path(ip),
            "text_sha256": file_sha256(tp),
            "index_sha256": file_sha256(ip),
            "records": n_recs,
            "by_direction": dict(sorted(dirs.items())),
            "by_task": dict(sorted(tasks.items())),
        })
    return validated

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
    indexed_shards: Optional[list[dict[str, Any]]] = None,
    fact_shards: Optional[list[dict[str, Any]]] = None,
    fact_budget_pct: float = 0.0,
    fact_max_repeats: int = 0,
    leakage_audit_report: Optional[str] = None,
    seed: Optional[int] = None,
    paired_required: Optional[bool] = None,
    pilot_run: Optional[dict[str, Any]] = None,
    validate_shards: bool = True,
) -> dict[str, Any]:
    validate_plan(cfg)
    apct = int(cfg["alignment_pct"] if alignment_pct is None else alignment_pct)
    eff_seed = int(cfg.get("seed", 42) if seed is None else seed)
    eff_paired_req = (apct > 0) if paired_required is None else bool(paired_required)

    shards_final = list(indexed_shards or [])
    if shards_final and validate_shards:
        shards_final = validate_indexed_shards(shards_final, allow_mono=False)
    if eff_paired_req and validate_shards and indexed_shards is not None and len(shards_final) == 0:
        raise ValueError("paired_required=True but indexed_shards is empty")

    fact_shards_final = list(fact_shards or [])
    if fact_shards_final and validate_shards:
        fact_shards_final = validate_indexed_shards(fact_shards_final, allow_mono=True)
    eff_fact_pct = float(fact_budget_pct) if fact_shards_final else 0.0
    if eff_fact_pct < 0.0 or eff_fact_pct + apct >= 100.0:
        raise ValueError(f"invalid fact_budget_pct={eff_fact_pct} with alignment_pct={apct}")

    # Swap general <-> alignment cleanly:
    #   - Full 180B/220B mode: knowledge=45%, code=20%, alignment=apct%, general=(35-apct)%
    #   - 3-stream pilot mode (fact_budget_pct > 0): locked facts=fact_budget_pct%,
    #     alignment=apct%, general=(100 - fact_budget_pct - apct)%, knowledge=0, code=0
    #     so general_filler absorbs 100% of the 5% <-> 10% alignment swap without distorting ratios!
    if eff_fact_pct > 0.0:
        shares = {
            "facts": eff_fact_pct,
            "alignment": float(apct),
            "general": round(100.0 - eff_fact_pct - float(apct), 4),
            "knowledge": 0,
            "code": 0,
        }
    else:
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

    # Per-phase bucket & alignment sub-quota integer allocations
    active_groups = tuple(shares.keys())
    totals_by_group = {g: 0 for g in active_groups}
    totals_by_align_sub = {k: 0 for k in sub_ratio}
    for p in phase_list:
        p_alloc = allocate_integer_tokens(p["phase_tokens"], shares)
        p["budget_tokens"] = p_alloc
        p["alignment_tokens"] = p_alloc["alignment"]
        p["alignment_subquotas"] = allocate_integer_tokens(p_alloc["alignment"], sub_ratio)
        for g in active_groups:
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
        "paired_required": eff_paired_req,
        "indexed_shards": shards_final,
        "fact_shards": fact_shards_final,
        "fact_budget_pct": eff_fact_pct,
        "fact_max_repeats": int(fact_max_repeats),
        "pilot_stream_shares_pct": (
            {
                "facts": eff_fact_pct,
                "alignment": float(apct),
                "general_filler": round(100.0 - eff_fact_pct - float(apct), 4),
            }
            if eff_fact_pct > 0.0 else None
        ),
        "leakage_audit_report": (_portable_path(leakage_audit_report) if leakage_audit_report else None),
        "pilot_run": pilot_run,
    }
    # BUG-07: Compute plan_fingerprint AFTER pilot_run, paired_required, indexed_shards & audit report!
    compiled["plan_fingerprint"] = stable_sha256(compiled)[:24]
    return compiled


def main() -> int:
    ap = argparse.ArgumentParser(description="Compile CLKT 5D budget JSON into integer manifest & --curriculum (P4.01)")
    ap.add_argument("--config", required=True, help="e.g. llm_data_pipeline/configs/clkt_180b.json")
    ap.add_argument("--out", required=True, help="Output compiled manifest JSON path")
    ap.add_argument("--alignment_pct", type=int, default=None, help="Override alignment % (e.g. 5 for control, 10 for candidate)")
    ap.add_argument("--pilot_tokens", type=int, default=0, help="If >0, compile single-phase 4K pilot plan with N tokens")
    ap.add_argument("--pilot_seq", type=int, default=4096)
    ap.add_argument("--indexed_shard", action="append", default=[],
                    help="Repeatable TEXT_PATH:INDEX_PATH pair for CLKT indexed shards (BUG-04)")
    ap.add_argument("--indexed_shards_json", default="",
                    help="Optional JSON file containing list of {text_path, index_path} entries (BUG-04)")
    ap.add_argument("--unpaired_control", action="store_true",
                    help="Explicitly mark manifest as unpaired control (paired_required=false)")
    ap.add_argument("--leakage_audit_report", default="", help="Optional path to verified leakage audit JSON")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    shards_in: list[dict[str, Any]] = []
    if args.indexed_shards_json:
        raw_s = json.loads(_r(args.indexed_shards_json).read_text(encoding="utf-8"))
        shards_in.extend(raw_s if isinstance(raw_s, list) else raw_s.get("indexed_shards", []))
    for spec in args.indexed_shard:
        # Support Windows drive letters by splitting on last ':' unless two paths separated by '|'
        if "|" in spec:
            tp_s, ip_s = spec.split("|", 1)
        else:
            # Find separator ':' that is NOT a Windows drive letter (index 1)
            sep_idx = spec.find(":", 2)
            if sep_idx < 0:
                raise ValueError(f"invalid --indexed_shard '{spec}' (expected TEXT_PATH:INDEX_PATH or TEXT_PATH|INDEX_PATH)")
            tp_s, ip_s = spec[:sep_idx], spec[sep_idx + 1:]
        shards_in.append({"text_path": tp_s.strip(), "index_path": ip_s.strip()})

    cfg = json.loads(_r(args.config).read_text(encoding="utf-8"))
    compiled = compile_plan(
        cfg,
        alignment_pct=args.alignment_pct,
        pilot_tokens=(args.pilot_tokens if args.pilot_tokens > 0 else None),
        pilot_seq=args.pilot_seq,
        indexed_shards=shards_in if shards_in else None,
        leakage_audit_report=(args.leakage_audit_report or None),
        seed=args.seed,
        paired_required=(False if args.unpaired_control else None),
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
