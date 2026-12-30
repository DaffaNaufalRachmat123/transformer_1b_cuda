#!/usr/bin/env python3
"""eval_multiskill.py — 6-Language Multi-Skill & Anti-Forgetting Gate (EN/ID/JA/KO/ZH/AR).

Verifies that ONE checkpoint holds every skill across all 6 target languages without
catastrophic forgetting or language-consistency collapse:
  - Families : facts, translation, math, reasoning, coding, science, cybersec, medicine, general
  - Languages: EN, ID, JA, KO, ZH, AR (uses strict 6-lang `check_language_compliance()`
               from `eval_crosslingual_transfer.py` — no more legacy 2-lang JA/Latin hack!)
  - Backends : Works seamlessly with BOTH CPU C++ (`./build_infer/infer`) AND universal GPU
               (`scripts/infer_gpu.py` on Mac Apple Silicon MPS / NVIDIA CUDA).
  - Backwards compatible with legacy `sft_data/sft_mixed_enja/eval.jsonl` rows.

Usage:
  python3 scripts/eval_multiskill.py \
      --model checkpoints/1b_opt/ckpt_sft_final.safetensors \
      --config config_1b_128k.json --vocab vocab_10 \
      --infer_bin scripts/infer_gpu.py \
      --eval_file eval_data/domain_6lang_eval.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_crosslingual_transfer import check_language_compliance  # noqa: E402
from eval_facts import normalize_text, _AR_DIGITS_MAP  # noqa: E402
from run_demo_eval import chrf, run_infer, value_hit as legacy_value_hit  # noqa: E402

LANGS_6 = ("en", "id", "ja", "ko", "zh", "ar")

# Below these a family is considered collapsed / overwritten by another skill.
THRESHOLDS: dict[str, tuple[str, float]] = {
    "facts": ("value_hit", 0.60),
    "translation": ("chrf", 0.45),
    "math": ("answer_hit", 0.30),
    "reasoning": ("answer_hit", 0.35),
    "coding": ("chrf", 0.30),
    "code": ("value_hit", 0.40),
    "science": ("value_hit", 0.50),
    "cybersec": ("value_hit", 0.50),
    "medicine": ("value_hit", 0.50),
    "general": ("value_hit", 0.50),
}


def split_turn(text: str) -> tuple[Optional[str], Optional[str]]:
    """Return (prompt_including_assistant_tag, gold_answer) for SFT-formatted rows."""
    tag = "<|assistant|>"
    i = text.find(tag)
    if i < 0:
        return None, None
    gold = text[i + len(tag) :]
    for stop in ("<|end|>", "<|endoftext|>"):
        j = gold.find(stop)
        if j >= 0:
            gold = gold[:j]
    return text[: i + len(tag)], gold.strip()


def extract_prompt_and_gold(rec: dict[str, Any], prompt_mode: str = "auto") -> tuple[Optional[str], Optional[str]]:
    """Support both legacy SFT `text` rows and structured 6-lang `domain/reasoning` probe rows."""
    if "text" in rec and "<|assistant|>" in str(rec.get("text", "")):
        return split_turn(str(rec["text"]))

    if prompt_mode == "completion" or (prompt_mode == "auto" and "completion_prompt" in rec and "instruct_prompt" not in rec):
        prompt = rec.get("completion_prompt") or rec.get("prompt")
    elif prompt_mode == "instruct":
        prompt = rec.get("instruct_prompt") or rec.get("prompt") or rec.get("completion_prompt")
    else:
        prompt = rec.get("instruct_prompt") or rec.get("completion_prompt") or rec.get("prompt")

    gold_list = rec.get("gold_answers") or rec.get("answers")
    if isinstance(gold_list, list) and gold_list:
        gold = str(gold_list[0])
    else:
        gold = str(rec.get("gold") or rec.get("expected_output") or "").strip()

    if not prompt or not gold:
        return None, None
    return str(prompt), gold


def _normalize_digits(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").translate(_AR_DIGITS_MAP)
    s = s.replace(",", "")
    return s


def _extract_last_number(s: str) -> str:
    nums = re.findall(r"-?\d+(?:\.\d+)?", _normalize_digits(s))
    return nums[-1] if nums else ""


def _canonical_num(s: str) -> str:
    try:
        v = float(s)
        if abs(v - round(v)) < 1e-9:
            return str(int(round(v)))
        return f"{v:.6f}".rstrip("0").rstrip(".")
    except ValueError:
        return s.strip()


def match_any_gold(pred: str, golds: list[str], lang: str) -> bool:
    """6-language normalized match supporting Latin, Japanese, Korean, Chinese, and Arabic."""
    p_norm = normalize_text(pred, lang)
    p_compact = p_norm.replace(" ", "")
    p_nums = {_canonical_num(x) for x in re.findall(r"-?\d+(?:\.\d+)?", _normalize_digits(pred))}
    for g in golds:
        gs = str(g or "").strip()
        if not gs:
            continue
        g_norm = normalize_text(gs, lang)
        g_compact = g_norm.replace(" ", "")
        if g_norm and g_norm in p_norm:
            return True
        if g_compact and len(g_compact) >= 2 and g_compact in p_compact:
            return True
        g_num = _extract_last_number(gs)
        if g_num and g_norm == _normalize_digits(gs).strip().lower():
            if _canonical_num(g_num) in p_nums:
                return True
        if lang in ("en", "ja") and legacy_value_hit(gs, pred, lang):
            return True
    return False


def _resolve_target_lang(rec: dict[str, Any]) -> str:
    raw = str(rec.get("tgt_lang") or rec.get("lang") or "en").lower().strip()
    if "-" in raw:
        raw = raw.partition("-")[2] or raw
    if "->" in raw:
        raw = raw.partition("->")[2] or raw
    return raw if raw in LANGS_6 else "en"


def score(rec: dict[str, Any], pred: str, gold: str) -> dict[str, Any]:
    """Score one prediction across 6 languages with strict language-consistency tracking."""
    fam = str(rec.get("family") or rec.get("domain") or "?").lower()
    tgt_lang = _resolve_target_lang(rec)
    out: dict[str, Any] = {}

    # Strict 6-language compliance: True / False / None (bare numbers or bare proper names)
    lang_check = check_language_compliance(pred, tgt_lang)
    if lang_check is not None:
        out["lang_ok"] = float(lang_check)
        out["lang_assessed"] = 1.0
    else:
        out["lang_assessed"] = 0.0

    golds = list(rec.get("gold_answers") or [])
    if not golds:
        for k in (f"value_{tgt_lang}", "value_en", "value_ja", "expected_output"):
            if rec.get(k):
                golds.append(str(rec[k]))
    if gold and gold not in golds:
        golds.append(gold)

    if fam == "translation":
        out["chrf"] = chrf(gold, pred)

    elif fam in ("math", "reasoning"):
        exp = str(rec.get("expected_output") or gold).strip()
        exp_num = _extract_last_number(exp)
        pred_nums = {_canonical_num(x) for x in re.findall(r"-?\d+(?:\.\d+)?", _normalize_digits(pred))}
        if exp_num:
            out["answer_hit"] = float(_canonical_num(exp_num) in pred_nums)
        else:
            out["answer_hit"] = float(match_any_gold(pred, golds, tgt_lang))
        out["chrf"] = chrf(gold, pred)

    elif fam == "coding":
        out["chrf"] = chrf(gold, pred)
        out["has_code"] = float(bool(re.search(r"(def |return |print\(|input\(|function |for |while |=)", pred)))

    else:
        # facts, science, cybersec, medicine, code, general
        out["value_hit"] = float(match_any_gold(pred, golds, tgt_lang))

    out["empty"] = float(not (pred or "").strip())
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="6-Language Multi-Skill & Anti-Forgetting Evaluator")
    ap.add_argument("--model", required=True)
    ap.add_argument("--config", default="config_1b_128k.json")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--infer_bin", default="build_infer/infer", help="Path to ./build_infer/infer or scripts/infer_gpu.py")
    ap.add_argument("--mix_dir", default="sft_data/sft_mixed_enja", help="Legacy dir containing eval.jsonl")
    ap.add_argument("--eval_file", default="", help="Optional direct JSONL file (overrides --mix_dir/eval.jsonl)")
    ap.add_argument("--prompt_mode", choices=("auto", "completion", "instruct"), default="auto")
    ap.add_argument("--per_family", type=int, default=120)
    ap.add_argument("--max_tokens", type=int, default=192)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    eval_path = Path(a.eval_file) if a.eval_file else (Path(a.mix_dir) / "eval.jsonl")
    if not eval_path.is_file() and (ROOT / eval_path).is_file():
        eval_path = ROOT / eval_path
    if not eval_path.is_file():
        sys.exit(f"[ERR] eval file not found: {eval_path}")

    rng = random.Random(a.seed)
    by_fam: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with eval_path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            prompt, gold = extract_prompt_and_gold(rec, prompt_mode=a.prompt_mode)
            if prompt and gold:
                rec["_prompt"], rec["_gold"] = prompt, gold
                fam = str(rec.get("family") or rec.get("domain") or "?").lower()
                rec["_family"] = fam
                rec["_tgt_lang"] = _resolve_target_lang(rec)
                by_fam[fam].append(rec)

    picked: list[dict[str, Any]] = []
    for fam in sorted(by_fam):
        rows = by_fam[fam]
        rng.shuffle(rows)
        picked.extend(rows[: a.per_family])
    if not picked:
        sys.exit(f"[ERR] no usable eval rows in {eval_path}")

    # Single-line prompts only: --stdin splits input on newlines.
    for r in picked:
        r["_prompt"] = r["_prompt"].replace("\n", " ").replace("\r", " ")

    print(f"[EVAL-6LANG] {len(picked)} prompts across {len(by_fam)} families -> {a.model} (infer={a.infer_bin})")
    preds = run_infer(
        Path(a.infer_bin), Path(a.model), Path(a.config),
        Path(a.vocab), [r["_prompt"] for r in picked], a.max_tokens,
    )

    agg: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    by_lang: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec, pred in zip(picked, preds):
        fam = rec["_family"]
        lg = rec["_tgt_lang"]
        s = score(rec, pred, rec["_gold"])
        for k, v in s.items():
            agg[fam][k].append(float(v))
            by_lang[lg][k].append(float(v))
        if len(samples[fam]) < 3:
            samples[fam].append({
                "lang": lg,
                "gold": rec["_gold"][:120],
                "pred": pred[:120],
            })

    print(f"\n{'family':<13}{'n':>5}  metrics")
    print("-" * 76)
    report: dict[str, Any] = {}
    verdict: dict[str, Any] = {}
    for fam in sorted(agg):
        m = {k: sum(v) / len(v) for k, v in agg[fam].items() if v}
        n = len(agg[fam]["empty"])
        report[fam] = {"n": n, **{k: round(v, 4) for k, v in m.items()}}
        cells = "  ".join(f"{k}={v:.3f}" for k, v in sorted(m.items()))
        print(f"{fam:<13}{n:>5}  {cells}")

        key, thr = THRESHOLDS.get(fam, (None, 0.0))
        if key and key in m:
            ok = m[key] >= thr
            verdict[fam] = {"metric": key, "value": round(m[key], 4), "threshold": thr, "pass": ok}

    print(f"\n{'lang':<13}{'n':>5}  6-language consistency & accuracy")
    print("-" * 76)
    lang_report: dict[str, Any] = {}
    for lg in sorted(by_lang):
        m = {k: sum(v) / len(v) for k, v in by_lang[lg].items() if v}
        n = len(by_lang[lg]["empty"])
        lang_report[lg] = {"n": n, **{k: round(v, 4) for k, v in m.items()}}
        cells = "  ".join(f"{k}={v:.3f}" for k, v in sorted(m.items()))
        print(f"{lg:<13}{n:>5}  {cells}")

    print(f"\n{'family':<13}{'metric':<12}{'value':>8}{'thr':>8}   result")
    print("-" * 76)
    for fam, v in sorted(verdict.items()):
        print(f"{fam:<13}{v['metric']:<12}{v['value']:>8.3f}{v['threshold']:>8.2f}   {'PASS' if v['pass'] else 'FAIL'}")

    n_pass = sum(v["pass"] for v in verdict.values())
    all_pass = (n_pass == len(verdict)) if verdict else True
    print(
        f"\n[VERDICT] {n_pass}/{len(verdict)} families pass on one checkpoint — "
        f"{'NO catastrophic forgetting' if all_pass else 'STILL FORGETTING'}"
    )

    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(
            json.dumps(
                {
                    "model": a.model,
                    "eval_file": str(eval_path),
                    "per_family": report,
                    "per_language": lang_report,
                    "verdict": verdict,
                    "all_pass": all_pass,
                    "samples": dict(samples),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"\n[EVAL-6LANG] wrote {a.out}")

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
