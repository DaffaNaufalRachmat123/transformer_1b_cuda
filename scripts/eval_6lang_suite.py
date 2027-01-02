#!/usr/bin/env python3
"""eval_6lang_suite.py — Unified 6-Pillar Stage-6 Evaluation Suite (EN/ID/JA/KO/ZH/AR).

Evaluates a single checkpoint across ALL 6 pillars of Stage 6 Evaluation:
  1. Cross-lingual Knowledge Transfer (CLKT 30-dir MC10 + NLL + Greedy via eval_crosslingual_transfer.py)
  2. Domain-specific Knowledge        (eval_data/domain_6lang_eval.jsonl: 6 domains x 10 x 6 langs = 360 probes)
  3. Multilingual Reasoning           (eval_data/multilingual_reasoning_6lang.jsonl: 15 problems x 6 langs = 90 probes)
  4. Language Consistency             (strict 6-lang `check_language_compliance()` aggregated across all generations)
  5. Knowledge Retention              (Before-vs-After DAPT PPL/NLL via eval_dapt_retention.py + CLKT src_acc)
  6. Cross-lingual Generalization     (CLKT unseen + Track 2 cross-script + completion_paraphrased + evidence_qa_6lang)

Works with BOTH universal GPU (`scripts/infer_gpu.py` on Mac MPS / NVIDIA CUDA) and CPU (`./build_infer/infer`).

Usage:
  python3 scripts/eval_6lang_suite.py \
      --model downloaded_models/arm_A1_final.safetensors \
      --config config_proxy_160m.json --vocab vocab_10 \
      --infer_bin scripts/infer_gpu.py \
      --stages domain,reasoning,retention,clkt,generalization \
      --out results/eval_6lang_suite
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_crosslingual_transfer import (  # noqa: E402
    _candidate_prefix_for_lang,
    _run_persistent_infer_batch,
    _run_persistent_score_batch,
    check_language_compliance,
)
from eval_dapt_retention import compare_retention, evaluate_retention_checkpoint  # noqa: E402
from eval_multiskill import extract_prompt_and_gold, score as multiskill_score  # noqa: E402

LANGS = ("en", "id", "ja", "ko", "zh", "ar")


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def evaluate_mc_and_greedy_suite(
    rows: list[dict[str, Any]],
    model_path: str,
    config_path: str,
    vocab_dir: str,
    infer_bin: str = "scripts/infer_gpu.py",
    prompt_mode: str = "completion",
    max_tokens: int = 24,
    workers: int = 1,
    infer_ctx: int = 512,
    timeout: int = 120,
    score_fn: Optional[Callable[[str, list[str], str, dict[str, Any]], tuple[list[float], str]]] = None,
    gen_fn: Optional[Callable[[str, str, dict[str, Any]], tuple[str, str]]] = None,
) -> dict[str, Any]:
    """Evaluate a 6-language benchmark JSONL on BOTH MC4 (log-prob) and Greedy + Language Consistency."""
    mc_items: list[tuple[int, str, list[str]]] = []
    gen_items: list[tuple[int, str]] = []
    prompts: list[str] = []
    golds: list[str] = []

    for idx, rec in enumerate(rows):
        pr, gd = extract_prompt_and_gold(rec, prompt_mode=prompt_mode)
        pr_s = (pr or "").replace("\t", " ").replace("\n", " ").replace("\r", " ")
        prompts.append(pr_s)
        golds.append(gd or str(rec.get("canonical_value", "")))
        gen_items.append((idx, pr_s))

        cands = list(rec.get("mc_candidates") or [])
        lg = str(rec.get("lang", "en")).lower()
        if prompt_mode == "completion":
            if not pr_s or pr_s[-1].isspace() or pr_s[-1] in ("(", "/") or lg in ("ja", "zh"):
                pref = ""
            else:
                pref = _candidate_prefix_for_lang(lg)
        else:
            pref = "" if (not pr_s or pr_s[-1].isspace()) else " "
        mc_items.append((idx, pr_s, [pref + str(c) for c in cands]))

    mc_batch: dict[int, tuple[list[float], float, str]] = {}
    gen_batch: dict[int, tuple[str, float, str]] = {}
    if score_fn is None and mc_items:
        mc_batch = _run_persistent_score_batch(
            items=mc_items, infer_bin=infer_bin, model_path=model_path,
            config_path=config_path, vocab_dir=vocab_dir,
            timeout=timeout, workers=workers, infer_ctx=infer_ctx,
        )
    if gen_fn is None and gen_items:
        gen_batch = _run_persistent_infer_batch(
            items=gen_items, infer_bin=infer_bin, model_path=model_path,
            config_path=config_path, vocab_dir=vocab_dir,
            max_tokens=max_tokens, timeout=timeout, workers=workers, infer_ctx=infer_ctx,
        )

    per_item: list[dict[str, Any]] = []
    for idx, rec in enumerate(rows):
        lg = str(rec.get("lang", "en")).lower()
        dom = str(rec.get("domain") or rec.get("family") or "unknown").lower()
        cands = [str(c) for c in (rec.get("mc_candidates") or [])]
        canon = str(rec.get("canonical_value", golds[idx]))

        # 1) MC4 scoring
        if score_fn is not None:
            lps, mc_st = score_fn(prompts[idx], cands, lg, rec)
        else:
            lps, _lat, mc_st = mc_batch.get(idx, ([], 0.0, "error"))

        mc_ok = None
        true_nll = None
        if mc_st == "ok" and len(lps) == len(cands) and canon in cands and all(math.isfinite(x) for x in lps):
            t_idx = cands.index(canon)
            best_idx = max(range(len(lps)), key=lambda j: lps[j])
            mc_ok = (best_idx == t_idx)
            true_nll = round(-lps[t_idx], 6)

        # 2) Greedy generation + 6-lang compliance
        if gen_fn is not None:
            pred, gen_st = gen_fn(prompts[idx], lg, rec)
        else:
            pred, _lat, gen_st = gen_batch.get(idx, ("", 0.0, "error"))

        sc = multiskill_score(rec, pred, golds[idx])
        hit_key = "answer_hit" if dom in ("math", "reasoning") else "value_hit"
        greedy_ok = bool(sc.get(hit_key, 0.0) >= 0.5) if gen_st == "ok" else False
        lang_ok = check_language_compliance(pred, lg) if gen_st == "ok" else False

        per_item.append({
            "id": rec.get("id", f"row_{idx}"),
            "domain": dom,
            "lang": lg,
            "mc_ok": mc_ok,
            "true_nll": true_nll,
            "greedy_ok": greedy_ok,
            "lang_ok": lang_ok,
            "pred": pred[:160],
            "gold": canon,
        })

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        mc_valid = [r for r in sub if r["mc_ok"] is not None]
        nll_valid = [r["true_nll"] for r in sub if r["true_nll"] is not None]
        lang_assessed = [r for r in sub if r["lang_ok"] is not None]
        return {
            "n": len(sub),
            "mc_acc": round(sum(1 for r in mc_valid if r["mc_ok"]) / len(mc_valid), 4) if mc_valid else None,
            "mean_nll": round(sum(nll_valid) / len(nll_valid), 4) if nll_valid else None,
            "greedy_acc": round(sum(1 for r in sub if r["greedy_ok"]) / max(1, len(sub)), 4),
            "lang_ok_rate": round(sum(1 for r in lang_assessed if r["lang_ok"]) / len(lang_assessed), 4) if lang_assessed else None,
            "lang_assessed": len(lang_assessed),
        }

    by_lang: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_item:
        by_lang[r["lang"]].append(r)
        by_dom[r["domain"]].append(r)

    return {
        "overall": _agg(per_item),
        "by_language": {lg: _agg(by_lang[lg]) for lg in sorted(by_lang)},
        "by_domain": {d: _agg(by_dom[d]) for d in sorted(by_dom)},
        "items": per_item,
    }


def aggregate_language_consistency(suite_results: list[dict[str, Any]]) -> dict[str, Any]:
    """Pillar 4: Aggregate strict 6-language consistency across all generative evaluation suites."""
    by_lang_ok: dict[str, int] = defaultdict(int)
    by_lang_tot: dict[str, int] = defaultdict(int)
    by_lang_all: dict[str, int] = defaultdict(int)

    for res in suite_results:
        for item in res.get("items") or []:
            lg = str(item.get("lang", "en")).lower()
            by_lang_all[lg] += 1
            lok = item.get("lang_ok")
            if lok is not None:
                by_lang_tot[lg] += 1
                if lok is True:
                    by_lang_ok[lg] += 1

    per_lang: dict[str, Any] = {}
    tot_ok = tot_ass = tot_all = 0
    for lg in sorted(by_lang_all):
        ok = by_lang_ok[lg]
        ass = by_lang_tot[lg]
        n = by_lang_all[lg]
        tot_ok += ok
        tot_ass += ass
        tot_all += n
        per_lang[lg] = {
            "n_total": n,
            "n_assessed": ass,
            "lang_ok_rate": round(ok / ass, 4) if ass else None,
        }
    return {
        "overall_lang_ok_rate": round(tot_ok / tot_ass, 4) if tot_ass else None,
        "overall_assessed": tot_ass,
        "overall_total": tot_all,
        "by_language": per_lang,
    }


def format_suite_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage-6 Unified 6-Language Evaluation Report",
        "",
        f"- **Model:** `{summary['model']}`",
        f"- **Config:** `{summary['config']}` | **Backend:** `{summary['infer_bin']}` | **Prompt Mode:** `{summary['prompt_mode']}`",
        "",
        "## 6-Pillar Scorecard",
        "| # | Pillar | Key Metrics |",
        "|---|---|---|",
    ]
    p1 = summary.get("pillar1_clkt")
    if p1:
        lines.append(f"| 1 | **Cross-lingual Knowledge Transfer** | MC10=`{p1.get('tgt30_mc')}`, NLL=`{p1.get('tgt30_nll')}`, Greedy30=`{p1.get('macro_transfer_30')}` |")
    p2 = summary.get("pillar2_domain")
    if p2:
        ov = p2["overall"]
        lines.append(f"| 2 | **Domain-specific Knowledge (360)** | MC4=`{ov['mc_acc']}`, Greedy=`{ov['greedy_acc']}`, NLL=`{ov['mean_nll']}` |")
    p3 = summary.get("pillar3_reasoning")
    if p3:
        ov = p3["overall"]
        lines.append(f"| 3 | **Multilingual Reasoning (90)** | MC4=`{ov['mc_acc']}`, Greedy=`{ov['greedy_acc']}`, NLL=`{ov['mean_nll']}` |")
    p4 = summary.get("pillar4_consistency")
    if p4:
        lines.append(f"| 4 | **Language Consistency (6 Langs)** | `lang_ok={p4['overall_lang_ok_rate']}` (`{p4['overall_assessed']}/{p4['overall_total']}` assessed) |")
    p5 = summary.get("pillar5_retention")
    if p5:
        comp = p5.get("comparison")
        if comp:
            lines.append(f"| 5 | **Knowledge Retention (DAPT)** | `{comp['status']}` (`PPL {comp['overall']['before_ppl']} -> {comp['overall']['after_ppl']}`) |")
        else:
            ov = p5["after"]["overall"]
            lines.append(f"| 5 | **Knowledge Retention (Snapshot)** | Held-out PPL=`{ov['ppl']}`, NLL=`{ov['mean_nll']}` |")
    p6 = summary.get("pillar6_generalization")
    if p6:
        lines.append(f"| 6 | **Cross-lingual Generalization** | Paraphrased MC10=`{p6.get('paraphrased_tgt30_mc')}`, Unseen MC10=`{p6.get('unseen_mc')}`, Evidence-QA=`{p6.get('evidence_qa_status')}` |")

    if p2:
        lines += ["", "### Pillar 2 — Domain Breakdown (6 Langs Combined)", "| Domain | N | MC4 Acc | Greedy Acc | Mean NLL |", "|---|---:|---:|---:|---:|"]
        for d, v in p2["by_domain"].items():
            lines.append(f"| `{d}` | {v['n']} | {v['mc_acc']} | {v['greedy_acc']} | {v['mean_nll']} |")
    if p3:
        lines += ["", "### Pillar 3 — Multilingual Reasoning by Language", "| Lang | N | MC4 Acc | Greedy Acc | Lang Consistency |", "|---|---:|---:|---:|---:|"]
        for lg, v in p3["by_language"].items():
            lines.append(f"| `{lg}` | {v['n']} | {v['mc_acc']} | {v['greedy_acc']} | {v['lang_ok_rate']} |")
    return "\n".join(lines) + "\n"


def _run_subprocess(cmd: list[str]) -> int:
    print("[SUITE-CMD]", " ".join(cmd), flush=True)
    return subprocess.run(cmd).returncode


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified 6-Pillar Stage-6 6-Language Evaluation Suite")
    ap.add_argument("--model", required=True, help="Target .safetensors checkpoint")
    ap.add_argument("--baseline_model", default="", help="Optional Before-DAPT checkpoint for Pillar 5 forgetting comparison")
    ap.add_argument("--config", default="config_1b_128k.json")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--infer_bin", default="scripts/infer_gpu.py")
    ap.add_argument("--prompt_mode", choices=("completion", "instruct"), default="completion")
    ap.add_argument("--stages", default="domain,reasoning,retention,clkt,generalization",
                    help="Comma-separated stages to run")
    ap.add_argument("--clkt_probes", default="data/crossic_pt_mini_v1/eval_v2/dev_probes.jsonl")
    ap.add_argument("--clkt_unseen", default="data/crossic_pt_mini_v1/eval_v2/unseen.jsonl")
    ap.add_argument("--domain_suite", default="eval_data/domain_6lang_eval.jsonl")
    ap.add_argument("--reasoning_suite", default="eval_data/multilingual_reasoning_6lang.jsonl")
    ap.add_argument("--retention_suite", default="eval_data/retention_6lang_heldout.jsonl")
    ap.add_argument("--evidence_suite", default="eval_data/clkt/evidence_qa_6lang.jsonl")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--infer_ctx", type=int, default=512)
    ap.add_argument("--out", required=True, help="Output directory")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = {s.strip().lower() for s in args.stages.split(",") if s.strip()}

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.exists() else (ROOT / pp)

    summary: dict[str, Any] = {
        "model": args.model,
        "config": args.config,
        "vocab": args.vocab,
        "infer_bin": args.infer_bin,
        "prompt_mode": args.prompt_mode,
        "stages_run": sorted(stages),
    }
    gen_suites_for_consistency: list[dict[str, Any]] = []

    # Pillar 2: Domain-specific Knowledge (360 probes)
    if "domain" in stages and _r(args.domain_suite).is_file():
        dom_rows = _load_jsonl(_r(args.domain_suite))
        dom_res = evaluate_mc_and_greedy_suite(
            rows=dom_rows, model_path=args.model, config_path=args.config, vocab_dir=args.vocab,
            infer_bin=args.infer_bin, prompt_mode=args.prompt_mode, max_tokens=20,
            workers=args.workers, infer_ctx=args.infer_ctx,
        )
        (out_dir / "pillar2_domain.json").write_text(json.dumps(dom_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary["pillar2_domain"] = {k: v for k, v in dom_res.items() if k != "items"}
        gen_suites_for_consistency.append(dom_res)

    # Pillar 3: Multilingual Reasoning (90 probes)
    if "reasoning" in stages and _r(args.reasoning_suite).is_file():
        reas_rows = _load_jsonl(_r(args.reasoning_suite))
        reas_res = evaluate_mc_and_greedy_suite(
            rows=reas_rows, model_path=args.model, config_path=args.config, vocab_dir=args.vocab,
            infer_bin=args.infer_bin, prompt_mode=args.prompt_mode, max_tokens=32,
            workers=args.workers, infer_ctx=args.infer_ctx,
        )
        (out_dir / "pillar3_reasoning.json").write_text(json.dumps(reas_res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        summary["pillar3_reasoning"] = {k: v for k, v in reas_res.items() if k != "items"}
        gen_suites_for_consistency.append(reas_res)

    # Pillar 4: Language Consistency (aggregated across generative suites)
    if gen_suites_for_consistency:
        summary["pillar4_consistency"] = aggregate_language_consistency(gen_suites_for_consistency)

    # Pillar 5: Knowledge Retention (Before-vs-After DAPT NLL/PPL)
    if "retention" in stages and _r(args.retention_suite).is_file():
        ret_rows = _load_jsonl(_r(args.retention_suite))
        after_ret = evaluate_retention_checkpoint(
            passages=ret_rows, model_path=args.model, config_path=args.config, vocab_dir=args.vocab,
            infer_bin=args.infer_bin, workers=args.workers, infer_ctx=args.infer_ctx,
        )
        before_ret = None
        comp = None
        if args.baseline_model:
            before_ret = evaluate_retention_checkpoint(
                passages=ret_rows, model_path=args.baseline_model, config_path=args.config, vocab_dir=args.vocab,
                infer_bin=args.infer_bin, workers=args.workers, infer_ctx=args.infer_ctx,
            )
            comp = compare_retention(before_ret, after_ret)
        (out_dir / "pillar5_retention.json").write_text(
            json.dumps({"after": after_ret, "before": before_ret, "comparison": comp}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        summary["pillar5_retention"] = {
            "after": {k: v for k, v in after_ret.items() if k != "items"},
            "comparison": comp,
        }

    # Pillar 1: Cross-lingual Knowledge Transfer (30 directions)
    suite_failed = False
    if "clkt" in stages and _r(args.clkt_probes).is_file():
        clkt_out = out_dir / "pillar1_clkt"
        cmd = [
            sys.executable, str(ROOT / "scripts/eval_crosslingual_transfer.py"),
            "--checkpoint", args.model, "--probes", str(_r(args.clkt_probes)),
            "--prompt_mode", args.prompt_mode, "--max_tokens", "10", "--strict_gate",
            "--persistent_infer", "--score_mc", "--workers", str(args.workers),
            "--infer_ctx", str(args.infer_ctx), "--out", str(clkt_out),
            "--infer_bin", args.infer_bin, "--config", args.config, "--vocab", args.vocab,
        ]
        if _r(args.clkt_unseen).is_file():
            cmd += ["--unseen", str(_r(args.clkt_unseen))]
        p1_rc = _run_subprocess(cmd)
        if p1_rc != 0:
            suite_failed = True
        p1_info: dict[str, Any] = {"exit_code": p1_rc}
        if (clkt_out / "mc_summary.json").is_file():
            ms = json.loads((clkt_out / "mc_summary.json").read_text(encoding="utf-8"))
            p1_info["tgt30_mc"] = (ms.get("tgt_all_30") or {}).get("mc_acc")
            p1_info["tgt30_nll"] = (ms.get("tgt_all_30") or {}).get("mean_nll")
            p1_info["unseen_mc"] = (ms.get("unseen") or {}).get("mc_acc")
            p1_info["src_mc"] = (ms.get("src") or {}).get("mc_acc")
        if (clkt_out / "summary.json").is_file():
            ss = json.loads((clkt_out / "summary.json").read_text(encoding="utf-8"))
            p1_info["macro_transfer_30"] = (ss.get("overall") or {}).get("macro_transfer_30")
            p1_info["gate_status"] = ss.get("gate_status")
        summary["pillar1_clkt"] = p1_info

    # Pillar 6: Cross-lingual Generalization (Paraphrased CLKT + Unseen + Evidence-QA)
    if "generalization" in stages and _r(args.clkt_probes).is_file():
        para_out = out_dir / "pillar6_paraphrased"
        cmd_p = [
            sys.executable, str(ROOT / "scripts/eval_crosslingual_transfer.py"),
            "--checkpoint", args.model, "--probes", str(_r(args.clkt_probes)),
            "--prompt_mode", "completion_paraphrased", "--max_tokens", "10", "--strict_gate",
            "--persistent_infer", "--score_mc", "--workers", str(args.workers),
            "--infer_ctx", str(args.infer_ctx), "--out", str(para_out),
            "--infer_bin", args.infer_bin, "--config", args.config, "--vocab", args.vocab,
        ]
        if _r(args.clkt_unseen).is_file():
            cmd_p += ["--unseen", str(_r(args.clkt_unseen))]
        p6_rc = _run_subprocess(cmd_p)
        if p6_rc != 0:
            suite_failed = True
        p6_info: dict[str, Any] = {"exit_code": p6_rc}
        if (para_out / "mc_summary.json").is_file():
            ms = json.loads((para_out / "mc_summary.json").read_text(encoding="utf-8"))
            p6_info["paraphrased_tgt30_mc"] = (ms.get("tgt_all_30") or {}).get("mc_acc")
            p6_info["paraphrased_tgt30_nll"] = (ms.get("tgt_all_30") or {}).get("mean_nll")
            p6_info["unseen_mc"] = (ms.get("unseen") or {}).get("mc_acc")
        if _r(args.evidence_suite).is_file():
            ev_out = out_dir / "pillar6_evidence_qa"
            ev_rc = _run_subprocess([
                sys.executable, str(ROOT / "scripts/eval_ntp_phase.py"),
                "--mode", "clkt_evidence", "--model", args.model,
                "--config", args.config, "--vocab", args.vocab,
                "--infer_bin", args.infer_bin, "--suite", str(_r(args.evidence_suite)),
                "--seq", str(max(4096, args.infer_ctx)), "--ckpt_dir", str(ev_out),
            ])
            if ev_rc != 0:
                suite_failed = True
            p6_info["evidence_qa_status"] = "ok" if ev_rc == 0 else f"rc={ev_rc}"
        summary["pillar6_generalization"] = p6_info

    (out_dir / "suite_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md = format_suite_markdown(summary)
    (out_dir / "suite_report.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    return 1 if suite_failed else 0


if __name__ == "__main__":
    sys.exit(main())
