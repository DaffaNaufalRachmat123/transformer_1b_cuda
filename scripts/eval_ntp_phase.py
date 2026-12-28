#!/usr/bin/env python3
r"""
eval_ntp_phase.py — Phase-Aware Multi-Domain x 6-Language Next-Token Prediction (NTP)
Benchmark Runner & Google Drive Auto-Uploader for Tier A 1.37B (4K -> 128K).

Invoked automatically by train_cuda.cu at EVERY context phase boundary
(seq=4096, 8192, 16384, 32768, 65536, 131072) or standalone:
  python3 scripts/eval_ntp_phase.py \
      --model checkpoints/1b_opt/ckpt_pretrain_seq4096.safetensors \
      --config config_1b_128k.json \
      --vocab vocab_10 \
      --infer_bin ./build_infer/infer \
      --seq 4096 --step 120000 --tokens 120000000000 \
      --ckpt_dir checkpoints/1b_opt --upload

Evaluates:
  - 36 core NTP probes: 6 Languages (EN, JA, ID, KO, ZH, AR) x 6 Domains
    (Science, Math, Code, CyberSec, General, Cross-Lingual Translation)
  - 6 phase-scaled Long-Context NTP Recall probes (for seq >= 8192) placing a
    language-matched fact near the start of a filler context scaled to ~40% of seq_len
    to verify true long-range attention across all 6 languages!
  - Saves both structured JSON and readable Markdown reports into <ckpt_dir>/eval_reports/
    and uploads them cleanly to Google Drive via upload_gdrive.py!
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

FILLER_BY_LANG = {
    "en": "Atmospheric sensors measure temperature, pressure, and humidity across distributed research stations to maintain calibrated longitudinal baselines. ",
    "ja": "各地の観測施設では気温・気圧・湿度などの環境データを継続的に計測し、長期的な基準値の較正に役立てています。",
    "id": "Sensor atmosfer di berbagai stasiun penelitian mencatat suhu, tekanan udara, dan kelembapan secara berkala untuk menjaga kalibrasi data jangka panjang. ",
    "ko": "각 지역의 관측소에서는 기온, 기압, 습도 등 환경 지표를 지속적으로 측정하여 장기 기준선을 교정하고 있습니다. ",
    "zh": "各地研究观测站持续记录气温、气压与湿度等环境参数，以维持长期气候基线数据的校准精度。",
    "ar": "تقيس أجهزة الاستشعار الجوية درجة الحرارة والضغط والرطوبة في محطات البحث الموزعة للحفاظ على معايرة البيانات طويلة الأمد. ",
}


def build_longctx_prompt(item: dict, seq_len: int) -> str:
    """Construct a phase-scaled long-context NTP prompt (~25-35% of seq_len, capped safely for CLI infer)."""
    lg = item["lang"]
    filler = FILLER_BY_LANG.get(lg, FILLER_BY_LANG["en"])
    # Target chars roughly ~1.0x seq_len (approx ~30% of seq_len tokens, bounded at 64KB for fast phase-gate eval)
    target_chars = min(64_000, max(1200, int(seq_len * 0.9)))
    reps = max(4, target_chars // max(1, len(filler)))
    mid = filler * reps
    return f"{item['needle']}\n\n{mid}\n\n{item['question']}"


def build_clkt_evidence_prompt(
    evidence_text: str,
    question_text: str,
    evidence_lang: str,
    question_lang: str,
    seq_len: int,
    tokenizer,
    position_frac: float = 0.5,
    mode: str = "original",
    swapped_evidence: str = "",
    reserve_gen_tokens: int = 64,
) -> dict:
    """P5.04: Build token-accurate long-context evidence-QA prompt at 10%/50%/90% depth.

    Uses actual runtime tokenizer counts (not character estimates), reserves room for
    generation tokens, and supports `original`, `removed`, and `swapped` evidence controls.
    """
    if mode == "removed":
        ev_block = ""
    elif mode == "swapped":
        ev_block = swapped_evidence.strip()
    else:
        ev_block = evidence_text.strip()

    filler_unit = FILLER_BY_LANG.get(evidence_lang, FILLER_BY_LANG["en"])
    filler_unit_toks = max(1, len(tokenizer.encode(filler_unit, add_bos=False, add_eos=False)))
    ev_toks = len(tokenizer.encode(ev_block, add_bos=False, add_eos=False)) if ev_block else 0
    q_toks = len(tokenizer.encode(question_text, add_bos=False, add_eos=False))

    # Reserve BOS/EOS + generation room + formatting overhead (16 tokens)
    max_prompt_budget = max(32, int(seq_len) - int(reserve_gen_tokens) - 16)
    avail_for_filler = max(0, max_prompt_budget - ev_toks - q_toks)
    total_filler_reps = avail_for_filler // filler_unit_toks

    pos = max(0.0, min(1.0, float(position_frac)))
    pre_reps = int(round(total_filler_reps * pos))
    post_reps = max(0, total_filler_reps - pre_reps)

    pre_txt = (filler_unit * pre_reps).strip()
    post_txt = (filler_unit * post_reps).strip()
    parts = [p for p in (pre_txt, ev_block, post_txt, question_text.strip()) if p]
    prompt = "\n\n".join(parts)

    prompt_ids = tokenizer.encode(prompt, add_bos=True, add_eos=False)
    pre_ids = tokenizer.encode(pre_txt, add_bos=True, add_eos=False) if pre_txt else [0]
    ev_start_tok = len(pre_ids) if ev_block else -1
    ev_dist_tok = (len(prompt_ids) - ev_start_tok) if ev_start_tok >= 0 else -1
    truncated = (len(prompt_ids) + int(reserve_gen_tokens)) > int(seq_len)

    return {
        "prompt": prompt,
        "mode": mode,
        "position_frac": pos,
        "seq_len": int(seq_len),
        "evidence_lang": evidence_lang,
        "question_lang": question_lang,
        "actual_prompt_tokens": len(prompt_ids),
        "reserve_gen_tokens": int(reserve_gen_tokens),
        "evidence_start_token": ev_start_tok,
        "evidence_distance_tokens": ev_dist_tok,
        "truncated": truncated,
    }


def run_infer_one(
    infer_bin: str,
    model_path: str,
    config_path: str,
    vocab_dir: str,
    prompt: str,
    max_tokens: int = 16,
    timeout: int = 180,
    use_prompt_file: bool = False,
    strict_context: bool = False,
) -> tuple[str, list[str], float]:
    """Run ./build_infer/infer greedily (--temperature 0.0) and capture continuation + top-k token probs."""
    t0 = time.time()
    tmp_prompt_file = None
    cmd = [
        infer_bin,
        "--model", model_path,
        "--config", config_path,
        "--vocab", vocab_dir,
        "--max_tokens", str(max_tokens),
        "--temperature", "0.0",
        "--top_p", "1.0",
        "--rep_penalty", "1.1",
        "--show_probs",
        "--show_probs_topk", "5",
    ]
    if strict_context:
        cmd.append("--strict_context")
    if use_prompt_file or len(prompt) > 4096 or "\n" in prompt:
        tf = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False)
        tf.write(prompt)
        tf.close()
        tmp_prompt_file = Path(tf.name)
        cmd += ["--prompt_file", str(tmp_prompt_file)]
    else:
        cmd += ["--prompt", prompt]
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        raw = (res.stdout or "") + "\n" + (res.stderr or "")
        if strict_context and res.returncode != 0:
            return f"(infer_error: strict_context rc={res.returncode} {res.stderr.strip()})", [], round(time.time() - t0, 2)
    except Exception as e:
        return f"(infer_error: {e})", [], round(time.time() - t0, 2)
    finally:
        if tmp_prompt_file is not None:
            try:
                tmp_prompt_file.unlink()
            except OSError:
                pass

    gen_lines: list[str] = []
    prob_lines: list[str] = []
    for line in raw.splitlines():
        if line.startswith("    ["):
            prob_lines.append(line.strip())
            continue
        if (
            not line
            or line.startswith("[")
            or line.startswith("  ")
            or line.startswith("SafeTensors:")
            or line.startswith("TOTAL:")
        ):
            continue
        gen_lines.append(line)
    generated = "\n".join(gen_lines).strip()
    return generated, prob_lines, round(time.time() - t0, 2)


def check_hit(generated: str, prob_lines: list[str], expected_any: list[str]) -> tuple[bool, bool]:
    """Return (gen_hit, top5_first_step_hit)."""
    gen_low = generated.lower()
    gen_hit = any(exp.lower() in gen_low for exp in expected_any)
    top5_hit = False
    if prob_lines:
        first_step = prob_lines[0].lower()
        top5_hit = any(exp.lower()[:4] in first_step for exp in expected_any)
    return gen_hit, top5_hit


def format_markdown_report(report: dict) -> str:
    lines = [
        f"# NTP Phase Benchmark Report — `seq={report['seq']}` | step `{report['step']}` | `{report['tokens']:,}` tokens",
        "",
        f"- **Timestamp:** `{report['timestamp']}`",
        f"- **Model:** `{report['model']}`",
        f"- **Overall Hit Rate:** **{report['overall_gen_hits']}/{report['total_probes']}** ({report['overall_gen_pct']:.1f}%) | Top-5 1st-token hits: **{report['overall_top5_hits']}/{report['total_probes']}**",
        "",
        "## Matrix: Domain × 6 Languages (Hit / Total)",
        "",
        "| Domain | EN | JA | ID | KO | ZH | AR | Total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    langs = ("en", "ja", "id", "ko", "zh", "ar")
    mat = report["matrix"]
    for dom in sorted(mat.keys()):
        row_cells = []
        dh = dt = 0
        for lg in langs:
            h, t = mat[dom].get(lg, [0, 0])
            dh += h
            dt += t
            row_cells.append(f"{h}/{t}" if t else "-")
        lines.append(f"| **{dom}** | " + " | ".join(row_cells) + f" | **{dh}/{dt}** |")

    lines += [
        "",
        "## Detailed Next-Token Predictions",
        "",
    ]
    for r in report["results"]:
        mark = "PASS" if r["gen_hit"] else "MISS"
        prompt_disp = r["prompt_preview"].replace("\n", " ⏎ ")
        gen_disp = r["generated"].replace("\n", " ⏎ ")[:180]
        top1 = r["prob_lines"][0] if r["prob_lines"] else "-"
        lines.append(f"- **[{mark}] `{r['id']}` ({r['domain']}/{r['lang'].upper()})**")
        lines.append(f"  - Prompt: `{prompt_disp}`")
        lines.append(f"  - Output: `{gen_disp}` *(expected: `{', '.join(r['expected_any'])}`)*")
        lines.append(f"  - Step-0 Top-5: `{top1}`")
    lines.append("")
    return "\n".join(lines)


def upload_report_file(upload_script: str, filepath: Path, remote_name: str, step: int, tokens: int) -> None:
    cmd = [
        sys.executable,
        upload_script,
        "--eval_log", str(filepath),
        "--eval_name", remote_name,
        "--step", str(step),
        "--tokens", str(tokens),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if res.stdout:
            print(res.stdout.strip(), flush=True)
        if res.returncode != 0 and res.stderr:
            print(f"[NTP-UPLOAD WARN] {res.stderr.strip()}", flush=True)
    except Exception as e:
        print(f"[NTP-UPLOAD WARN] Failed uploading {remote_name}: {e}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase-aware 6-language x multi-domain NTP benchmark + Drive uploader")
    ap.add_argument("--model", required=True, help="Path to .safetensors checkpoint")
    ap.add_argument("--config", required=True, help="Path to model config JSON")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--infer_bin", default="./build_infer/infer")
    ap.add_argument("--suite", default="eval_data/ntp_6lang_domains.jsonl")
    ap.add_argument("--seq", type=int, default=4096)
    ap.add_argument("--step", type=int, default=0)
    ap.add_argument("--tokens", type=int, default=0)
    ap.add_argument("--ckpt_dir", default="checkpoints/1b_opt")
    ap.add_argument("--max_tokens", type=int, default=16)
    ap.add_argument("--upload", action="store_true", help="Upload NTP JSON & Markdown reports to Google Drive")
    ap.add_argument("--upload_script", default="scripts/upload_gdrive.py")
    args = ap.parse_args()

    suite_p = Path(args.suite)
    if not suite_p.exists():
        print(f"[NTP-EVAL] Suite not found: {suite_p}", file=sys.stderr)
        return 1

    items = [json.loads(ln) for ln in suite_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    active = [it for it in items if int(it.get("min_seq", 4096)) <= args.seq]

    out_dir = Path(args.ckpt_dir) / "eval_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n=== [NTP-PHASE-EVAL] seq={args.seq} | step={args.step} | tokens={args.tokens:,} | probes={len(active)} ===", flush=True)
    infer_exists = Path(args.infer_bin).exists()
    if not infer_exists:
        print(f"  [WARN] infer binary not found at {args.infer_bin} — emitting dry-run metadata report only", flush=True)

    results = []
    matrix: dict[str, dict[str, list[int]]] = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    gen_hits = 0
    top5_hits = 0

    for it in active:
        if "needle" in it:
            prompt = build_longctx_prompt(it, args.seq)
            preview = f"[LONGCTX {len(prompt)} chars] {it['needle'][:70]} ... {it['question']}"
        else:
            prompt = it["prompt"]
            preview = prompt[:160]

        if infer_exists:
            gen, probs, dt = run_infer_one(
                args.infer_bin, args.model, args.config, args.vocab, prompt, max_tokens=args.max_tokens
            )
            gh, th = check_hit(gen, probs, it["expected_any"])
        else:
            gen, probs, dt, gh, th = "(infer_bin_missing)", [], 0.0, False, False

        if gh:
            gen_hits += 1
        if th:
            top5_hits += 1
        cell = matrix[it["domain"]][it["lang"]]
        cell[0] += 1 if gh else 0
        cell[1] += 1

        results.append({
            "id": it["id"],
            "domain": it["domain"],
            "lang": it["lang"],
            "prompt_preview": preview,
            "expected_any": it["expected_any"],
            "generated": gen,
            "prob_lines": probs[:5],
            "gen_hit": gh,
            "top5_hit": th,
            "sec": dt,
        })
        print(
            f"  [{'PASS' if gh else 'MISS'}] {it['id']:15s} ({it['domain']:14s}/{it['lang']}) -> {gen.replace(chr(10), ' ')[:70]}",
            flush=True,
        )

    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seq": args.seq,
        "step": args.step,
        "tokens": args.tokens,
        "model": args.model,
        "config": args.config,
        "total_probes": len(active),
        "overall_gen_hits": gen_hits,
        "overall_gen_pct": round(100.0 * gen_hits / max(1, len(active)), 2),
        "overall_top5_hits": top5_hits,
        "matrix": {d: dict(v) for d, v in matrix.items()},
        "results": results,
    }

    stem = f"ntp_phase_seq{args.seq}_step{args.step}"
    json_p = out_dir / f"{stem}.json"
    md_p = out_dir / f"{stem}.md"
    hist_p = Path(args.ckpt_dir) / "ntp_phase_history.md"

    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md_text = format_markdown_report(report)
    md_p.write_text(md_text, encoding="utf-8")
    with hist_p.open("a", encoding="utf-8") as hfh:
        hfh.write(md_text + "\n---\n\n")

    print(
        f"=== [NTP-PHASE-EVAL] seq={args.seq} DONE: {gen_hits}/{len(active)} ({report['overall_gen_pct']:.1f}%) "
        f"| saved {md_p} & {json_p} ===",
        flush=True,
    )

    if args.upload:
        upload_report_file(args.upload_script, md_p, f"ntp_phase_seq{args.seq}.md", args.step, args.tokens)
        upload_report_file(args.upload_script, json_p, f"ntp_phase_seq{args.seq}.json", args.step, args.tokens)
        upload_report_file(args.upload_script, hist_p, "ntp_phase_history.md", args.step, args.tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
