#!/usr/bin/env python3
"""bench_committed.py — Committed-token throughput & paired A/B promotion evaluator.

Implements PLAN_05_THROUGHPUT.md §2 and §8:
  - Per-rank attempt aggregation (`summarize(ranks, hourly_usd)`) enforcing unanimous
    step decisions across all ranks, >= 100 accepted updates (configurable), excluding
    failed/skipped tokens while keeping their elapsed wall time, and computing
    committed/s, labels/s, and USD per committed billion tokens for the whole allocation.
  - JSONL loader for per-rank logs emitted by `train_pretrain_cuda --bench_jsonl`.
  - Replay-signature comparator verifying exact input/mask/position/order/decision parity.
  - Strict global-batch divisibility validator (`budget % (world * B * S) == 0`).
  - Paired A/B promotion gate (median >= +5% above noise, consistent direction in all
    repeats, p95 regression <= 5%, no cost/billion increase unless memory-accepted).
  - Normalized L2 numerical parity check with preregistered FP16 (0.002) / BF16 (0.01) ceilings.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


def _percentile(values: Sequence[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(float(v) for v in values)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100.0) * (len(s) - 1)
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return s[lo]
    frac = rank - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def validate_global_batch_shape(
    global_batch_tokens: int,
    world_size: int,
    batch_size: int,
    seq_len: int,
) -> int:
    """Enforce exact divisibility `global_batch_tokens % (world * B * S) == 0`.

    Returns exact gradient-accumulation micro-steps; raises ValueError on rounding
    or non-positive dimensions (PLAN_05 §8).
    """
    if global_batch_tokens <= 0 or world_size <= 0 or batch_size <= 0 or seq_len <= 0:
        raise ValueError(
            f"non-positive batch geometry: budget={global_batch_tokens} "
            f"world={world_size} B={batch_size} S={seq_len}"
        )
    micro_tokens = world_size * batch_size * seq_len
    if global_batch_tokens % micro_tokens != 0:
        raise ValueError(
            f"global_batch_tokens ({global_batch_tokens}) is not divisible by "
            f"world*B*S ({world_size}*{batch_size}*{seq_len}={micro_tokens}); "
            "rounding is rejected"
        )
    return global_batch_tokens // micro_tokens


def summarize(
    ranks: Sequence[dict[str, Any]],
    hourly_usd: float,
    *,
    min_accepted: int = 100,
) -> dict[str, Any]:
    """Aggregate synchronized per-rank benchmark windows into committed throughput.

    Each element of `ranks` is a dict:
      {
        "elapsed_s": float,          # synchronized wall time for the measured window (> 0)
        "attempts": [                # ordered list of attempts in the measured window
          {
            "step": int,
            "accepted": bool,
            "nonpad_local": int,     # rank-local non-PAD tokens (before any DDP reduction)
            "labels_local": int,     # rank-local active labels (before any DDP reduction)
            ... optional stage timings & memory metrics ...
          },
          ...
        ],
        ... optional peak_alloc_bytes, peak_reserved_bytes ...
      }
    """
    if not ranks:
        raise ValueError("invalid window")
    for r in ranks:
        e = float(r.get("elapsed_s", 0.0))
        if not math.isfinite(e) or e <= 0.0:
            raise ValueError("invalid window")
    if not math.isfinite(float(hourly_usd)) or float(hourly_usd) < 0.0:
        raise ValueError("invalid hourly_usd")

    has_rank = any("rank" in r for r in ranks)
    has_ws = any("world_size" in r for r in ranks)
    if has_rank or has_ws:
        if not all("rank" in r for r in ranks):
            raise ValueError("inconsistent rank metadata across windows")
        rank_ids: list[int] = []
        for r in ranks:
            rid = r["rank"]
            if type(rid) is not int or rid < 0:
                raise ValueError(f"invalid rank id: {rid!r}")
            rank_ids.append(rid)
        if len(set(rank_ids)) != len(rank_ids):
            raise ValueError(f"duplicate rank ids in window: {rank_ids}")
        if has_ws:
            ws_vals: list[int] = []
            for r in ranks:
                ws = r.get("world_size")
                if type(ws) is not int or ws <= 0:
                    raise ValueError(f"invalid world_size: {ws!r}")
                ws_vals.append(ws)
            if len(set(ws_vals)) != 1:
                raise ValueError(f"mismatched world_size across ranks: {ws_vals}")
            expected_ws = ws_vals[0]
            if len(ranks) != expected_ws or set(rank_ids) != set(range(expected_ws)):
                raise ValueError(
                    f"incomplete rank set {sorted(rank_ids)} for world_size={expected_ws}"
                )
        elif set(rank_ids) != set(range(len(ranks))):
            raise ValueError(
                f"non-contiguous rank set {sorted(rank_ids)} for {len(ranks)} windows"
            )

    decisions: list[list[tuple[int, bool]]] = []
    for r in ranks:
        attempts = r.get("attempts")
        if not isinstance(attempts, list) or not attempts:
            raise ValueError("missing attempts")
        dec = []
        for s in attempts:
            nonpad = int(s["nonpad_local"])
            labels = int(s["labels_local"])
            if nonpad < 0 or labels < 0:
                raise ValueError("negative token count")
            dec.append((int(s["step"]), bool(s["accepted"])))
        decisions.append(dec)

    if any(x != decisions[0] for x in decisions):
        raise ValueError("rank decisions diverged")

    accepted_updates = sum(1 for _, ok in decisions[0] if ok)
    if accepted_updates < int(min_accepted):
        raise ValueError("too few accepted updates")

    elapsed = max(float(r["elapsed_s"]) for r in ranks)
    good = [s for r in ranks for s in r["attempts"] if bool(s["accepted"])]
    total_committed = sum(int(s["nonpad_local"]) for s in good)
    total_labels = sum(int(s["labels_local"]) for s in good)
    rate = total_committed / elapsed
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError("no committed tokens")

    labels_rate = total_labels / elapsed
    usd_per_billion = float(hourly_usd) * 1e9 / (3600.0 * rate)

    # Aggregate step latency percentiles (per-step max across ranks when present)
    n_attempts = len(decisions[0])
    step_ms_series: list[float] = []
    for i in range(n_attempts):
        vals = [
            float(r["attempts"][i]["step_ms"])
            for r in ranks
            if "step_ms" in r["attempts"][i] and r["attempts"][i]["step_ms"] is not None
        ]
        if vals:
            step_ms_series.append(max(vals))

    # Optional stage breakdown means (overlapping intervals do not sum to wall time)
    stage_fields = (
        "wait_ms",
        "h2d_ms",
        "fwd_ms",
        "ce_ms",
        "bwd_ms",
        "opt_ms",
        "comm_ms",
        "save_eval_ms",
    )
    stage_means_ms: dict[str, float] = {}
    for fld in stage_fields:
        vals = [
            float(s[fld])
            for r in ranks
            for s in r["attempts"]
            if fld in s and s[fld] is not None and math.isfinite(float(s[fld]))
        ]
        if vals:
            stage_means_ms[fld] = sum(vals) / len(vals)

    peak_alloc = max(
        (int(r.get("peak_alloc_bytes", 0)) for r in ranks),
        default=0,
    )
    peak_reserved = max(
        (int(r.get("peak_reserved_bytes", 0)) for r in ranks),
        default=0,
    )
    for r in ranks:
        for s in r["attempts"]:
            peak_alloc = max(peak_alloc, int(s.get("peak_alloc_bytes", 0)))
            peak_reserved = max(peak_reserved, int(s.get("peak_reserved_bytes", 0)))

    return {
        "committed_s": rate,
        "labels_s": labels_rate,
        "usd_per_billion": usd_per_billion,
        "elapsed_s": elapsed,
        "world_size": len(ranks),
        "total_attempts": n_attempts,
        "accepted_updates": accepted_updates,
        "failed_attempts": n_attempts - accepted_updates,
        "total_committed_tokens": total_committed,
        "total_active_labels": total_labels,
        "step_p50_ms": _percentile(step_ms_series, 50.0),
        "step_p95_ms": _percentile(step_ms_series, 95.0),
        "stage_means_ms": stage_means_ms,
        "peak_alloc_bytes": peak_alloc,
        "peak_reserved_bytes": peak_reserved,
    }


def load_rank_jsonl(path: str | Path) -> dict[str, Any]:
    """Load one rank's JSONL log emitted by `train_pretrain_cuda --bench_jsonl`.

    Expected lines:
      - Attempt objects (`"type": "attempt"` or no `"type"` key with `"step"` and `"accepted"`).
      - One window summary object (`"type": "window_summary"`, `"elapsed_s": ...`).
    """
    p = Path(path)
    attempts: list[dict[str, Any]] = []
    summary_obj: dict[str, Any] | None = None
    with p.open("r", encoding="utf-8") as fh:
        for lineno, raw in enumerate(fh, 1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            rec_type = obj.get("type", "attempt")
            if rec_type == "window_summary":
                if summary_obj is not None:
                    raise ValueError(f"{p}:{lineno}: duplicate window_summary record")
                summary_obj = obj
            elif rec_type == "attempt":
                if bool(obj.get("warmup", False)):
                    continue
                attempts.append(obj)
            elif rec_type == "metadata":
                continue
            else:
                raise ValueError(f"{p}:{lineno}: unknown record type {rec_type!r}")
    if summary_obj is None:
        raise ValueError(f"{p}: missing window_summary record")
    out: dict[str, Any] = {
        "rank": int(summary_obj.get("rank", 0)),
        "elapsed_s": float(summary_obj["elapsed_s"]),
        "attempts": attempts,
    }
    for k in ("peak_alloc_bytes", "peak_reserved_bytes", "world_size", "failed_attempts"):
        if k in summary_obj:
            out[k] = summary_obj[k]
    return out


def load_replay_signatures(path: str | Path) -> list[dict[str, Any]]:
    """Load a replay signature JSONL file (IDs, masks, positions, order, accepted step)."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def verify_replay_signatures(
    baseline_sigs: Sequence[dict[str, Any]],
    candidate_sigs: Sequence[dict[str, Any]],
) -> tuple[bool, list[str]]:
    """Verify exact equality of IDs, masks, positions, order, and accepted steps."""
    errors: list[str] = []
    if len(baseline_sigs) != len(candidate_sigs):
        errors.append(
            f"replay length mismatch: baseline={len(baseline_sigs)} vs candidate={len(candidate_sigs)}"
        )
    keys = (
        "step",
        "accepted",
        "B",
        "S",
        "actual_micros",
        "ids_fnv64",
        "targets_fnv64",
        "mask_fnv64",
        "doc_fnv64",
        "pos_fnv64",
    )
    for idx, (a, b) in enumerate(zip(baseline_sigs, candidate_sigs)):
        for k in keys:
            if a.get(k) != b.get(k):
                errors.append(
                    f"row {idx} key={k!r} mismatch: baseline={a.get(k)!r} vs candidate={b.get(k)!r}"
                )
                if len(errors) >= 20:
                    return False, errors
    return len(errors) == 0, errors


def check_numeric_parity(
    got: Sequence[float],
    ref: Sequence[float],
    dtype: str = "fp16",
    *,
    zero_row_mask: Sequence[bool] | None = None,
    zero_abs_tol: float = 0.0,
) -> dict[str, Any]:
    """Check preregistered normalized L2 & finite parity (PLAN_05 §8).

    Suggested initial ceilings: 0.002 for FP16, 0.01 for BF16.
    """
    dt = dtype.lower()
    if dt == "fp16":
        ceiling = 0.002
    elif dt == "bf16":
        ceiling = 0.01
    elif dt == "fp32":
        ceiling = 1e-4
    else:
        raise ValueError(f"unsupported dtype {dtype!r}")

    if len(got) != len(ref):
        raise ValueError(f"length mismatch: got={len(got)} vs ref={len(ref)}")
    if not got:
        raise ValueError("empty tensor comparison")

    diff_sq = 0.0
    ref_sq = 0.0
    max_abs = 0.0
    zero_abs_max = 0.0
    for i, (g, r) in enumerate(zip(got, ref)):
        gf = float(g)
        rf = float(r)
        if not (math.isfinite(gf) and math.isfinite(rf)):
            return {
                "passed": False,
                "reason": f"non-finite value at index {i} (got={gf}, ref={rf})",
                "norm_l2": float("inf"),
                "ceiling": ceiling,
                "max_abs": float("inf"),
            }
        d = abs(gf - rf)
        if d > max_abs:
            max_abs = d
        diff_sq += (gf - rf) * (gf - rf)
        ref_sq += rf * rf
        if zero_row_mask is not None and zero_row_mask[i]:
            if abs(gf) > zero_abs_max:
                zero_abs_max = abs(gf)

    norm_l2 = math.sqrt(diff_sq) / math.sqrt(ref_sq) if ref_sq > 0.0 else math.sqrt(diff_sq)
    zero_ok = (zero_row_mask is None) or (zero_abs_max <= zero_abs_tol)
    passed = (norm_l2 <= ceiling) and zero_ok
    return {
        "passed": passed,
        "norm_l2": norm_l2,
        "ceiling": ceiling,
        "max_abs": max_abs,
        "zero_abs_max": zero_abs_max,
        "zero_ok": zero_ok,
    }


def evaluate_paired_promotion(
    baseline_runs: Sequence[dict[str, Any]],
    candidate_runs: Sequence[dict[str, Any]],
    *,
    min_median_gain_pct: float = 5.0,
    max_p95_regression_pct: float = 5.0,
    min_repeats: int = 3,
    allow_cost_increase_for_memory: bool = False,
    correctness_ok: bool = True,
) -> dict[str, Any]:
    """Evaluate paired alternating A/B repeats against PLAN_05 §8 acceptance criteria."""
    if not baseline_runs or len(baseline_runs) != len(candidate_runs):
        raise ValueError("paired runs must be non-empty and have equal length")

    gains_pct: list[float] = []
    cost_deltas_pct: list[float] = []
    p95_deltas_pct: list[float] = []

    for b, c in zip(baseline_runs, candidate_runs):
        b_rate = float(b["committed_s"])
        c_rate = float(c["committed_s"])
        if b_rate <= 0.0 or c_rate <= 0.0:
            raise ValueError("invalid committed_s in paired run")
        gains_pct.append(100.0 * (c_rate - b_rate) / b_rate)

        b_cost = float(b["usd_per_billion"])
        c_cost = float(c["usd_per_billion"])
        if b_cost > 0.0:
            cost_deltas_pct.append(100.0 * (c_cost - b_cost) / b_cost)
        else:
            cost_deltas_pct.append(0.0)

        b_p95 = b.get("step_p95_ms")
        c_p95 = c.get("step_p95_ms")
        if b_p95 is not None and c_p95 is not None and float(b_p95) > 0.0:
            p95_deltas_pct.append(100.0 * (float(c_p95) - float(b_p95)) / float(b_p95))

    median_gain_pct = statistics.median(gains_pct)
    consistent_positive = all(g > 0.0 for g in gains_pct)
    median_cost_delta_pct = statistics.median(cost_deltas_pct)
    worst_p95_delta_pct = max(p95_deltas_pct) if p95_deltas_pct else 0.0

    # Estimate baseline repeat-to-repeat spread (noise floor) when >= 2 repeats exist
    b_rates = [float(b["committed_s"]) for b in baseline_runs]
    b_med = statistics.median(b_rates)
    baseline_noise_pct = (
        100.0 * (max(b_rates) - min(b_rates)) / b_med if len(b_rates) >= 2 and b_med > 0.0 else 0.0
    )

    reasons: list[str] = []
    if not correctness_ok:
        reasons.append("correctness_failed")
    if len(gains_pct) < int(min_repeats):
        reasons.append(f"too_few_repeats ({len(gains_pct)} < {int(min_repeats)})")
    required_gain_pct = float(min_median_gain_pct) + baseline_noise_pct
    if median_gain_pct < required_gain_pct:
        reasons.append(
            f"median_gain_below_threshold ({median_gain_pct:.2f}% < "
            f"{min_median_gain_pct:.1f}% + noise {baseline_noise_pct:.2f}% = {required_gain_pct:.2f}%)"
        )
    if not consistent_positive:
        reasons.append("inconsistent_direction_across_repeats")
    if worst_p95_delta_pct > max_p95_regression_pct:
        reasons.append(
            f"p95_regressed_beyond_{max_p95_regression_pct:.1f}pct ({worst_p95_delta_pct:.2f}%)"
        )
    if not allow_cost_increase_for_memory and median_cost_delta_pct > 1e-9:
        reasons.append(f"cost_per_billion_increased ({median_cost_delta_pct:.2f}%)")

    return {
        "promote": len(reasons) == 0,
        "reasons": reasons,
        "repeats": len(gains_pct),
        "per_repeat_gain_pct": gains_pct,
        "median_gain_pct": median_gain_pct,
        "baseline_noise_pct": baseline_noise_pct,
        "required_gain_pct": required_gain_pct,
        "consistent_positive": consistent_positive,
        "worst_p95_delta_pct": worst_p95_delta_pct,
        "median_cost_delta_pct": median_cost_delta_pct,
    }


def _cmd_summarize(args: argparse.Namespace) -> int:
    ranks = [load_rank_jsonl(p) for p in args.rank_jsonl]
    result = summarize(ranks, args.hourly_usd, min_accepted=args.min_accepted)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    def _load_group(spec_list: Iterable[str]) -> list[dict[str, Any]]:
        out = []
        for item in spec_list:
            # Each repeat can be a single file or comma-separated per-rank files
            rank_files = [s.strip() for s in item.split(",") if s.strip()]
            ranks = [load_rank_jsonl(rf) for rf in rank_files]
            out.append(summarize(ranks, args.hourly_usd, min_accepted=args.min_accepted))
        return out

    base_runs = _load_group(args.baseline)
    cand_runs = _load_group(args.candidate)

    sig_ok = True
    sig_errors: list[str] = []
    b_sigs = list(args.baseline_sig or [])
    c_sigs = list(args.candidate_sig or [])
    if b_sigs or c_sigs:
        if len(b_sigs) != len(c_sigs):
            sig_ok = False
            sig_errors.append(
                f"mismatched signature file counts: baseline={len(b_sigs)} vs candidate={len(c_sigs)}"
            )
        else:
            for pair_i, (bs_spec, cs_spec) in enumerate(zip(b_sigs, c_sigs)):
                b_paths = [p.strip() for p in bs_spec.split(",") if p.strip()]
                c_paths = [p.strip() for p in cs_spec.split(",") if p.strip()]
                if len(b_paths) != len(c_paths):
                    sig_ok = False
                    sig_errors.append(
                        f"[pair {pair_i}] mismatched rank signature counts: baseline={len(b_paths)} vs candidate={len(c_paths)}"
                    )
                    continue
                for rank_i, (bs_path, cs_path) in enumerate(zip(b_paths, c_paths)):
                    b_sig = load_replay_signatures(bs_path)
                    c_sig = load_replay_signatures(cs_path)
                    ok_i, errs_i = verify_replay_signatures(b_sig, c_sig)
                    if not ok_i:
                        sig_ok = False
                        sig_errors.extend(f"[pair {pair_i} rank {rank_i}] {e}" for e in errs_i)

    verdict = evaluate_paired_promotion(
        base_runs,
        cand_runs,
        min_median_gain_pct=args.min_gain_pct,
        max_p95_regression_pct=args.max_p95_regression_pct,
        min_repeats=args.min_repeats,
        allow_cost_increase_for_memory=args.allow_cost_increase_for_memory,
        correctness_ok=sig_ok,
    )
    payload = {
        "baseline": base_runs,
        "candidate": cand_runs,
        "replay_signature_ok": sig_ok,
        "replay_signature_errors": sig_errors,
        "verdict": verdict,
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0 if verdict["promote"] else 1


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Committed-token throughput aggregator & paired A/B evaluator (PLAN_05)"
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_sum = sub.add_parser("summarize", help="Summarize one or more per-rank JSONL windows")
    p_sum.add_argument("rank_jsonl", nargs="+", help="Per-rank JSONL file(s) for one run")
    p_sum.add_argument("--hourly_usd", type=float, required=True, help="Whole-allocation hourly USD")
    p_sum.add_argument("--min_accepted", type=int, default=100, help="Minimum accepted updates [100]")
    p_sum.set_defaults(func=_cmd_summarize)

    p_cmp = sub.add_parser("compare", help="Evaluate paired baseline vs candidate runs")
    p_cmp.add_argument(
        "--baseline", action="append", required=True,
        help="Baseline repeat (comma-separated rank JSONL paths); pass once per repeat",
    )
    p_cmp.add_argument(
        "--candidate", action="append", required=True,
        help="Candidate repeat (comma-separated rank JSONL paths); pass once per repeat",
    )
    p_cmp.add_argument("--hourly_usd", type=float, required=True, help="Whole-allocation hourly USD")
    p_cmp.add_argument("--min_accepted", type=int, default=100)
    p_cmp.add_argument("--min_gain_pct", type=float, default=5.0)
    p_cmp.add_argument("--max_p95_regression_pct", type=float, default=5.0)
    p_cmp.add_argument("--min_repeats", type=int, default=3)
    p_cmp.add_argument("--allow_cost_increase_for_memory", action="store_true")
    p_cmp.add_argument("--baseline_sig", action="append", default=[])
    p_cmp.add_argument("--candidate_sig", action="append", default=[])
    p_cmp.set_defaults(func=_cmd_compare)

    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
