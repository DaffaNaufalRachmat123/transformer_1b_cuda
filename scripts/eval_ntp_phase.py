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

    def _assemble(n_pre: int, n_post: int) -> tuple[str, str, list[int]]:
        pre_s = (filler_unit * n_pre).strip()
        post_s = (filler_unit * n_post).strip()
        parts_s = [p for p in (pre_s, ev_block, post_s, question_text.strip()) if p]
        pr_s = "\n\n".join(parts_s)
        return pre_s, pr_s, tokenizer.encode(pr_s, add_bos=True, add_eos=False)

    pre_txt, prompt, prompt_ids = _assemble(pre_reps, post_reps)
    # Trim filler reps if BPE boundary merges/splits caused prompt_ids to exceed seq_len - reserve_gen_tokens
    max_allowed_ids = int(seq_len) - int(reserve_gen_tokens)
    while len(prompt_ids) > max_allowed_ids and (pre_reps > 0 or post_reps > 0):
        excess_toks = len(prompt_ids) - max_allowed_ids
        drop = max(1, (excess_toks + filler_unit_toks - 1) // filler_unit_toks)
        drop_pre = min(pre_reps, int(round(drop * pos)))
        drop_post = min(post_reps, drop - drop_pre)
        if drop_pre + drop_post < drop:
            rem = drop - (drop_pre + drop_post)
            if pre_reps - drop_pre >= rem:
                drop_pre += rem
            else:
                drop_post = min(post_reps, drop_post + rem)
        pre_reps = max(0, pre_reps - drop_pre)
        post_reps = max(0, post_reps - drop_post)
        pre_txt, prompt, prompt_ids = _assemble(pre_reps, post_reps)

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
    is_py_infer = str(infer_bin).endswith(".py")
    cmd = ([sys.executable, infer_bin] if is_py_infer else [infer_bin]) + [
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
        # BUG-02: ALWAYS propagate nonzero exit codes from infer binary (not only under strict_context!)
        if res.returncode != 0:
            tag = "strict_context" if strict_context else "exit_nonzero"
            return f"(infer_error: {tag} rc={res.returncode} {(res.stderr or '').strip()})", [], round(time.time() - t0, 2)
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


def run_clkt_evidence_eval(
    items: list[dict],
    seq_len: int,
    vocab_dir: str,
    out_dir: Path,
    model_path: str,
    config_path: str,
    infer_bin: str = "./build_infer/infer",
    max_tokens: int = 32,
    step: int = 0,
    tokens: int = 0,
    positions: tuple[float, ...] = (0.10, 0.50, 0.90),
    infer_fn=None,
) -> tuple[dict, int]:
    """BUG-12: Production cross-lingual long-context evidence-QA mode.

    Evaluates 10%/50%/90% depth + removed + swapped controls using runtime BPE tokens,
    --prompt_file, and --strict_context. Reports are stored completely separate from
    NTP and closed-book transfer metrics. Truncated prompts never count as full-length passes.
    """
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root / "scripts") not in sys.path:
        sys.path.insert(0, str(repo_root / "scripts"))
    from bpe_reference import BPEReference

    vpath = Path(vocab_dir)
    if not vpath.is_absolute():
        vpath = repo_root / vpath
    enc = BPEReference(vpath)

    ev_out_dir = out_dir / "clkt_evidence"
    ev_out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    error_count = 0
    empty_output_count = 0
    truncated_count = 0
    full_length_valid = 0
    full_length_hits = 0

    for idx, it in enumerate(items):
        ev_text = it.get("evidence") or it.get("statement") or ""
        q_text = it.get("question") or ""
        ev_lang = it.get("evidence_lang") or it.get("src_lang") or "en"
        q_lang = it.get("question_lang") or it.get("tgt_lang") or "ja"
        expected_any = it.get("expected_any") or it.get("answers") or []
        swapped = it.get("swapped_evidence") or "Unrelated archival record 9901 recorded in 1800."

        cases = [("original", p) for p in positions] + [("removed", 0.50), ("swapped", 0.50)]
        for mode, pos in cases:
            built = build_clkt_evidence_prompt(
                evidence_text=ev_text,
                question_text=q_text,
                evidence_lang=ev_lang,
                question_lang=q_lang,
                seq_len=seq_len,
                tokenizer=enc,
                position_frac=pos,
                mode=mode,
                swapped_evidence=swapped,
                reserve_gen_tokens=max_tokens,
            )
            prompt = built["prompt"]
            status = "ok"
            if built["truncated"]:
                truncated_count += 1
                gen, probs, dt, gh, th = "(truncated_pre_infer)", [], 0.0, False, False
                status = "truncated"
            elif infer_fn is not None:
                try:
                    gen, probs, dt = infer_fn(prompt, built)
                    if str(gen).startswith("(infer_error:"):
                        status = "error"
                        error_count += 1
                        gh, th = False, False
                    elif not str(gen or "").strip():
                        # BUG-30: Empty/whitespace output is incomplete, NEVER a valid full-length test!
                        status = "incomplete"
                        empty_output_count += 1
                        error_count += 1
                        gh, th = False, False
                    else:
                        gh, th = check_hit(gen, probs, expected_any)
                except Exception as e:
                    gen, probs, dt, gh, th = f"(infer_error: {e})", [], 0.0, False, False
                    status = "error"
                    error_count += 1
            else:
                gen, probs, dt = run_infer_one(
                    infer_bin=infer_bin,
                    model_path=model_path,
                    config_path=config_path,
                    vocab_dir=vocab_dir,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    use_prompt_file=True,
                    strict_context=True,
                )
                if gen.startswith("(infer_error:"):
                    status = "truncated" if "strict_context" in gen else "error"
                    if status == "truncated":
                        truncated_count += 1
                    else:
                        error_count += 1
                    gh, th = False, False
                elif not str(gen or "").strip():
                    status = "incomplete"
                    empty_output_count += 1
                    error_count += 1
                    gh, th = False, False
                else:
                    gh, th = check_hit(gen, probs, expected_any)

            # BUG-30: Truncated, empty, or errored prompts NEVER count as valid full-length tests
            counts_full_length = (
                mode == "original"
                and status == "ok"
                and not built["truncated"]
                and bool(str(gen or "").strip())
            )
            if counts_full_length:
                full_length_valid += 1
                if gh:
                    full_length_hits += 1

            rows.append({
                "id": it.get("id", f"ev-{idx:03d}"),
                "direction": f"{ev_lang}->{q_lang}",
                "evidence_lang": ev_lang,
                "question_lang": q_lang,
                "mode": mode,
                "position_frac": pos,
                "seq_len": seq_len,
                "actual_prompt_tokens": built["actual_prompt_tokens"],
                "reserve_gen_tokens": built["reserve_gen_tokens"],
                "evidence_start_token": built["evidence_start_token"],
                "evidence_distance_tokens": built["evidence_distance_tokens"],
                "truncated": built["truncated"] or (status == "truncated"),
                "counts_as_full_length": counts_full_length,
                "status": status,
                "gen_hit": gh,
                "top5_hit": th,
                "generated": gen,
                "sec": dt,
            })

    report = {
        "eval_type": "evidence_qa_longctx",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "seq": seq_len,
        "step": step,
        "tokens": tokens,
        "model": model_path,
        "config": config_path,
        "total_cases": len(rows),
        "full_length_valid": full_length_valid,
        "full_length_hits": full_length_hits,
        "full_length_hit_pct": round(100.0 * full_length_hits / max(1, full_length_valid), 2) if full_length_valid else None,
        "truncated_cases": truncated_count,
        "empty_output_cases": empty_output_count,
        "error_cases": error_count,
        "status": "incomplete" if (error_count > 0 or empty_output_count > 0) else "complete",
        "results": rows,
    }
    stem = f"clkt_evidence_seq{seq_len}_step{step}"
    json_p = ev_out_dir / f"{stem}.json"
    md_p = ev_out_dir / f"{stem}.md"
    json_p.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")

    md = [
        f"# CLKT Long-Context Evidence-QA Report (Diagnostic — Separate from Closed-Book & NTP)",
        "",
        f"- **Seq / Step / Tokens:** `{seq_len}` / `{step}` / `{tokens:,}`",
        f"- **Full-Length Valid Hits:** `{full_length_hits}/{full_length_valid}` ({report['full_length_hit_pct']}%)",
        f"- **Truncated Cases (excluded from full-length):** `{truncated_count}` | **Errors:** `{error_count}`",
        "",
        "| ID | Dir | Mode | Pos | Prompt Toks | Gen Room | Ev Start | Ev Dist | Trunc | Status | Hit |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| `{r['id']}` | `{r['direction']}` | `{r['mode']}` | {r['position_frac']:.2f} | "
            f"{r['actual_prompt_tokens']} | {r['reserve_gen_tokens']} | {r['evidence_start_token']} | "
            f"{r['evidence_distance_tokens']} | {r['truncated']} | `{r['status']}` | {r['gen_hit']} |"
        )
    md_p.write_text("\n".join(md) + "\n", encoding="utf-8")
    rc = 2 if error_count > 0 else 0
    return report, rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Phase-aware 6-language x multi-domain NTP & CLKT Evidence-QA benchmark")
    ap.add_argument("--mode", choices=("ntp", "clkt_evidence"), default="ntp",
                    help="'ntp' = legacy NTP benchmark; 'clkt_evidence' = BUG-12 token-accurate 10/50/90%% evidence QA")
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
    out_dir = Path(args.ckpt_dir) / "eval_reports"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "clkt_evidence":
        rep, rc = run_clkt_evidence_eval(
            items=items,
            seq_len=args.seq,
            vocab_dir=args.vocab,
            out_dir=out_dir,
            model_path=args.model,
            config_path=args.config,
            infer_bin=args.infer_bin,
            max_tokens=max(16, args.max_tokens),
            step=args.step,
            tokens=args.tokens,
        )
        print(
            f"=== [CLKT-EVIDENCE] seq={args.seq} hits={rep['full_length_hits']}/{rep['full_length_valid']} "
            f"truncated={rep['truncated_cases']} errors={rep['error_cases']} rc={rc} ===",
            flush=True,
        )
        return rc

    active = [it for it in items if int(it.get("min_seq", 4096)) <= args.seq]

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
