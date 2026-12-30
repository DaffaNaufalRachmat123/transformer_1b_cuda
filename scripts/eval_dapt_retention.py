#!/usr/bin/env python3
"""eval_dapt_retention.py — Before-vs-After DAPT Knowledge Retention & Catastrophic Forgetting Gate.

Measures exact token-normalized NLL & Perplexity (PPL) across all 6 languages
(EN, ID, JA, KO, ZH, AR) x 6 domains (science, math, code, cybersec, medicine, general)
on held-out passages (`eval_data/retention_6lang_heldout.jsonl`).

Supports both:
  - Single-checkpoint snapshot (records baseline held-out NLL/PPL per language & domain)
  - Paired Before-vs-After DAPT comparison (`--baseline_model` vs `--model`), flagging
    catastrophic forgetting on any language or domain where `delta_nll > --max_delta_nll`
    or `ppl_ratio > --max_ppl_ratio`.
  - Works seamlessly with GPU (`scripts/infer_gpu.py`) or CPU (`./build_infer/infer`).

Usage:
  python3 scripts/eval_dapt_retention.py \
      --baseline_model ckpt_before_dapt.safetensors \
      --model ckpt_after_dapt.safetensors \
      --config config_1b_128k.json --vocab vocab_10 \
      --infer_bin scripts/infer_gpu.py --out results/dapt_retention
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bpe_reference import BPEReference  # noqa: E402
from eval_crosslingual_transfer import _run_persistent_score_batch  # noqa: E402

LANGS = ("en", "id", "ja", "ko", "zh", "ar")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _continuation_token_count(enc: BPEReference, prefix: str, continuation: str) -> int:
    """Exact token count scored by `--score_stdin` (matches common-prefix logic in infer.cpp/infer_gpu.py)."""
    p_ids = enc.encode(prefix, add_bos=True, add_eos=False)
    f_ids = enc.encode(prefix + continuation, add_bos=True, add_eos=False)
    cp = 0
    lim = min(len(p_ids), len(f_ids))
    while cp < lim and p_ids[cp] == f_ids[cp]:
        cp += 1
    return max(1, len(f_ids) - cp)


def evaluate_retention_checkpoint(
    passages: list[dict[str, Any]],
    model_path: str,
    config_path: str,
    vocab_dir: str,
    infer_bin: str = "scripts/infer_gpu.py",
    workers: int = 1,
    infer_ctx: int = 512,
    timeout: int = 120,
    score_fn: Optional[Callable[[str, str, dict[str, Any]], tuple[float, str]]] = None,
) -> dict[str, Any]:
    """Compute token-weighted NLL & Perplexity per language, per domain, and overall."""
    vdir = Path(vocab_dir)
    if not vdir.is_dir() and (ROOT / vdir).is_dir():
        vdir = ROOT / vdir
    enc = BPEReference(vdir)

    items: list[tuple[int, str, list[str]]] = []
    tok_counts: list[int] = []
    for idx, row in enumerate(passages):
        pref = str(row["prefix"]).replace("\t", " ").replace("\n", " ").replace("\r", " ")
        cont = str(row["continuation"]).replace("\t", " ").replace("\n", " ").replace("\r", " ")
        items.append((idx, pref, [cont]))
        tok_counts.append(_continuation_token_count(enc, pref, cont))

    batch_res: dict[int, tuple[list[float], float, str]] = {}
    if score_fn is None and items:
        batch_res = _run_persistent_score_batch(
            items=items,
            infer_bin=infer_bin,
            model_path=model_path,
            config_path=config_path,
            vocab_dir=str(vdir),
            timeout=timeout,
            workers=workers,
            infer_ctx=infer_ctx,
        )

    per_item: list[dict[str, Any]] = []
    for idx, row in enumerate(passages):
        ntok = tok_counts[idx]
        if score_fn is not None:
            lp, st = score_fn(items[idx][1], items[idx][2][0], row)
        else:
            vals, _lat, st = batch_res.get(idx, ([], 0.0, "error"))
            lp = vals[0] if (st == "ok" and vals) else float("nan")
        ok = (st == "ok") and math.isfinite(lp) and (lp > -1e8)
        nll_sum = (-lp) if ok else float("nan")
        nll_tok = (nll_sum / ntok) if ok else float("nan")
        ppl = math.exp(min(30.0, nll_tok)) if ok else float("nan")
        per_item.append({
            "id": row["id"],
            "domain": row["domain"],
            "lang": row["lang"],
            "n_tokens": ntok,
            "status": "ok" if ok else st,
            "nll_sum": round(nll_sum, 6) if ok else None,
            "nll_per_token": round(nll_tok, 6) if ok else None,
            "ppl": round(ppl, 4) if ok else None,
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        valid = [r for r in sub if r["status"] == "ok" and r["nll_sum"] is not None]
        if not valid:
            return {"n_passages": len(sub), "n_ok": 0, "n_tokens": 0, "mean_nll": None, "ppl": None}
        tot_tok = sum(r["n_tokens"] for r in valid)
        tot_nll = sum(r["nll_sum"] for r in valid)
        mean_nll = tot_nll / max(1, tot_tok)
        return {
            "n_passages": len(sub),
            "n_ok": len(valid),
            "n_tokens": tot_tok,
            "mean_nll": round(mean_nll, 6),
            "ppl": round(math.exp(min(30.0, mean_nll)), 4),
        }

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_item:
        by_lang[r["lang"]].append(r)
        by_dom[r["domain"]].append(r)

    return {
        "model": model_path,
        "overall": _agg(per_item),
        "by_language": {lg: _agg(by_lang[lg]) for lg in sorted(by_lang)},
        "by_domain": {d: _agg(by_dom[d]) for d in sorted(by_dom)},
        "items": per_item,
    }


def compare_retention(
    before: dict[str, Any],
    after: dict[str, Any],
    max_delta_nll: float = 0.08,
    max_ppl_ratio: float = 1.08,
    ignore_domains: Optional[set[str]] = None,
) -> dict[str, Any]:
    """Compare Before-DAPT vs After-DAPT retention and flag catastrophic forgetting."""
    ignore = {d.lower() for d in (ignore_domains or set())}

    def _diff_block(b: dict[str, Any], a: dict[str, Any]) -> dict[str, Any]:
        bn, an = b.get("mean_nll"), a.get("mean_nll")
        bp, ap = b.get("ppl"), a.get("ppl")
        if bn is None or an is None or bp is None or ap is None or bp <= 0:
            return {"before_nll": bn, "after_nll": an, "delta_nll": None, "before_ppl": bp, "after_ppl": ap, "ppl_ratio": None, "forgetting": True}
        dn = round(an - bn, 6)
        pr = round(ap / bp, 4)
        forgetting = (dn > max_delta_nll) or (pr > max_ppl_ratio)
        return {
            "before_nll": bn,
            "after_nll": an,
            "delta_nll": dn,
            "before_ppl": bp,
            "after_ppl": ap,
            "ppl_ratio": pr,
            "forgetting": forgetting,
        }

    overall = _diff_block(before["overall"], after["overall"])
    lang_diffs = {}
    for lg in sorted(set(before["by_language"]) | set(after["by_language"])):
        lang_diffs[lg] = _diff_block(before["by_language"].get(lg, {}), after["by_language"].get(lg, {}))

    dom_diffs = {}
    for dom in sorted(set(before["by_domain"]) | set(after["by_domain"])):
        dblock = _diff_block(before["by_domain"].get(dom, {}), after["by_domain"].get(dom, {}))
        if dom.lower() in ignore:
            dblock["ignored"] = True
        dom_diffs[dom] = dblock

    flagged_langs = [lg for lg, v in lang_diffs.items() if v["forgetting"]]
    flagged_doms = [d for d, v in dom_diffs.items() if v["forgetting"] and not v.get("ignored")]
    passed = (not overall["forgetting"]) and (not flagged_langs) and (not flagged_doms)

    return {
        "status": "PASS_NO_FORGETTING" if passed else "FAIL_FORGETTING_DETECTED",
        "passed": passed,
        "thresholds": {"max_delta_nll": max_delta_nll, "max_ppl_ratio": max_ppl_ratio},
        "overall": overall,
        "by_language": lang_diffs,
        "by_domain": dom_diffs,
        "flagged_languages": flagged_langs,
        "flagged_domains": flagged_doms,
    }


def format_retention_markdown(after: dict[str, Any], comparison: Optional[dict[str, Any]] = None) -> str:
    lines = ["# DAPT Knowledge Retention & Anti-Forgetting Report", ""]
    if comparison is None:
        ov = after["overall"]
        lines += [
            f"- **Model:** `{after['model']}`",
            f"- **Overall Held-Out NLL / PPL:** `{ov['mean_nll']}` / `{ov['ppl']}` (`{ov['n_ok']}/{ov['n_passages']}` passages, `{ov['n_tokens']}` tokens)",
            "",
            "## By Language",
            "| Lang | NLL/tok | PPL | Passages |",
            "|---|---:|---:|---:|",
        ]
        for lg, v in after["by_language"].items():
            lines.append(f"| `{lg}` | {v['mean_nll']} | {v['ppl']} | {v['n_ok']}/{v['n_passages']} |")
        lines += ["", "## By Domain", "| Domain | NLL/tok | PPL | Passages |", "|---|---:|---:|---:|"]
        for d, v in after["by_domain"].items():
            lines.append(f"| `{d}` | {v['mean_nll']} | {v['ppl']} | {v['n_ok']}/{v['n_passages']} |")
        return "\n".join(lines) + "\n"

    def _fd(val: Optional[float]) -> str:
        return f"{val:+.4f}" if val is not None else "N/A"

    ov = comparison["overall"]
    lines += [
        f"- **Verdict:** **{comparison['status']}**",
        f"- **Overall:** Before PPL `{ov['before_ppl']}` → After PPL `{ov['after_ppl']}` (`ratio={ov['ppl_ratio']}x`, `delta_nll={_fd(ov['delta_nll'])}`)",
        f"- **Flagged Languages:** `{comparison['flagged_languages']}` | **Flagged Domains:** `{comparison['flagged_domains']}`",
        "",
        "## Retention by Language (Before vs After DAPT)",
        "| Lang | Before PPL | After PPL | Ratio | Delta NLL | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for lg, v in comparison["by_language"].items():
        st = "FORGETTING" if v["forgetting"] else "OK"
        lines.append(f"| `{lg}` | {v['before_ppl']} | {v['after_ppl']} | {v['ppl_ratio']}x | {_fd(v['delta_nll'])} | {st} |")
    lines += [
        "",
        "## Retention by Domain (Before vs After DAPT)",
        "| Domain | Before PPL | After PPL | Ratio | Delta NLL | Status |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for d, v in comparison["by_domain"].items():
        st = "FORGETTING" if v["forgetting"] else "OK"
        lines.append(f"| `{d}` | {v['before_ppl']} | {v['after_ppl']} | {v['ppl_ratio']}x | {_fd(v['delta_nll'])} | {st} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description="Before-vs-After DAPT 6-Language Knowledge Retention Evaluator")
    ap.add_argument("--model", required=True, help="Candidate / After-DAPT .safetensors checkpoint")
    ap.add_argument("--baseline_model", default="", help="Optional Before-DAPT .safetensors checkpoint for forgetting comparison")
    ap.add_argument("--config", default="config_1b_128k.json")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--passages", default="eval_data/retention_6lang_heldout.jsonl")
    ap.add_argument("--infer_bin", default="scripts/infer_gpu.py")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--infer_ctx", type=int, default=512)
    ap.add_argument("--max_delta_nll", type=float, default=0.08)
    ap.add_argument("--max_ppl_ratio", type=float, default=1.08)
    ap.add_argument("--out", required=True, help="Output directory for retention_report.json & .md")
    args = ap.parse_args()

    p_path = Path(args.passages)
    if not p_path.is_file() and (ROOT / p_path).is_file():
        p_path = ROOT / p_path
    passages = _load_jsonl(p_path)

    after_res = evaluate_retention_checkpoint(
        passages=passages, model_path=args.model, config_path=args.config,
        vocab_dir=args.vocab, infer_bin=args.infer_bin, workers=args.workers, infer_ctx=args.infer_ctx,
    )
    comparison = None
    before_res = None
    if args.baseline_model:
        before_res = evaluate_retention_checkpoint(
            passages=passages, model_path=args.baseline_model, config_path=args.config,
            vocab_dir=args.vocab, infer_bin=args.infer_bin, workers=args.workers, infer_ctx=args.infer_ctx,
        )
        comparison = compare_retention(
            before_res, after_res,
            max_delta_nll=args.max_delta_nll, max_ppl_ratio=args.max_ppl_ratio,
        )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"after": after_res, "before": before_res, "comparison": comparison}
    (out_dir / "retention_report.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = format_retention_markdown(after_res, comparison)
    (out_dir / "retention_report.md").write_text(md, encoding="utf-8")
    print(md)
    if comparison is not None and not comparison["passed"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
