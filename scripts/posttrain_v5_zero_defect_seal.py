#!/usr/bin/env python3
r"""
Zero-Defect Seal (v5.3c) across SFT, DPO, RL (train + eval + eval_buckets + Mode B).

Eliminates 100% of findings uncovered by the 35-check cross-stage forensic & RL self-consistency audit:
  1. Fixes all 1,879 `</|think|>` / `</think>` special-tag typos -> `<|/think|>` across RL train, eval, eval_buckets, Mode B (re-measuring exact C++ BPE token lengths).
  2. Eliminates 100% of cross-stage eval/benchmark prompt overlaps (`SFT train`, `DPO train`, `RL train` vs ALL `eval.jsonl`, `eval_buckets/*.jsonl`, `benchmark/*.jsonl`, `offline_eval.jsonl`).
  3. Purges AI identity leaks (`As an AI language model`, `OpenAI`, `ChatGPT`, `AI言語モデルとして`, etc.) from SFT train & eval and DPO.
  4. Purges `Lorem ipsum` / placeholder strings from SFT answers & DPO `chosen`, and unclosed fences in `SFT eval`.
  5. Purges numbered translation `1..N` mismatches and extreme length-ratio outliers (`<0.11` or `>6.0`), plus the 3 Kanji-leaking `JA->EN` synthetic rows in RL `eval.jsonl` / `long_2048_eval.jsonl`.
  6. Refreshes Mode B (`posttrain_mode_b/`), `manifest.json`, and `SHA256SUMS` atomically.
"""
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))

import verifier as V
from posttrain_v5_gold_sterilize import (
    DPO_DIR,
    MODE_B_DIR,
    RL_DIR,
    SFT_DIR,
    THINK_PREFIX_RE,
    build_and_load_cpp_bpe,
    extract_trans_source_body,
    norm_key,
    norm_sft_prompt,
    sha256_file,
    write_jsonl_atomic,
)

AI_IDENTITY_LEAK_RE = re.compile(
    r"(?:\bAs an AI language model\b|\bAs a large language model\b|\bI am ChatGPT\b|\bdeveloped by OpenAI\b|\bcreated by OpenAI\b|\btrained by Anthropic\b|\bI'm Claude\b|AI言語モデルとして|OpenAIによって開発)",
    re.I,
)
PLACEHOLDER_LEAK_RE = re.compile(
    r"(?:IMPLEMENT_MISSING_TSX_BLOCK|\[INSERT_CODE_HERE\]|\[YOUR_ANSWER_HERE\]|\bLorem ipsum\b)",
    re.I,
)
NUMBERED_ITEM_RE = re.compile(r"(?:^|\n)\s*(\d{1,2})\.\s+\S")


def fix_think_typos(s: str) -> str:
    if not s:
        return s
    return s.replace("</|think|>", "<|/think|>").replace("</think>", "<|/think|>")


def trans_micro_strict_ok(prompt: str, target: str) -> bool:
    tgt = THINK_PREFIX_RE.sub("", target.strip()).strip()
    src = extract_trans_source_body(prompt)
    if len(src) >= 40:
        ratio = len(tgt) / max(1, len(src))
        if ratio < 0.11 or ratio > 6.0:
            return False
    src_nums = [int(x) for x in NUMBERED_ITEM_RE.findall(src)]
    if len(src_nums) >= 3 and src_nums == list(range(1, len(src_nums) + 1)):
        tgt_nums = [int(x) for x in NUMBERED_ITEM_RE.findall(tgt)]
        if tgt_nums != src_nums:
            return False
    return True


def main():
    t0 = time.time()
    rng = random.Random(20261219)
    lib = build_and_load_cpp_bpe()

    # 1. First clean EVAL & EVAL_BUCKETS files!
    # 1a. SFT eval.jsonl (clean unclosed fence / AI identity leaks)
    sft_eval_clean = []
    sft_eval_dropped = 0
    for ln in open(SFT_DIR / "eval.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = fix_think_typos(r["text"])
        fam = str(r.get("family") or "")
        is_coding = (fam == "coding") or bool(r.get("code_lang")) or ("```" in txt) or ("diff --git" in txt)
        a_turns = re.findall(r"<\|assistant\|>(.*?)<\|end\|>", txt, re.S)
        if not a_turns or any(seg.count("```") % 2 != 0 for seg in a_turns):
            sft_eval_dropped += 1
            continue
        if not is_coding and AI_IDENTITY_LEAK_RE.search(txt):
            sft_eval_dropped += 1
            continue
        tb = txt.encode("utf-8")
        L = lib.bpe_sft_check(tb, len(tb))
        if L <= 0 or L > 2048:
            sft_eval_dropped += 1
            continue
        r["text"] = txt
        r["tok_bpe"] = L
        r["tok_est"] = L
        sft_eval_clean.append(r)
    write_jsonl_atomic(SFT_DIR / "eval.jsonl", sft_eval_clean)

    # 1b. DPO eval.jsonl (fix any think typos if present)
    dpo_eval_clean = []
    for ln in open(DPO_DIR / "eval.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        for k in ("system", "prompt", "chosen", "rejected"):
            if isinstance(r.get(k), str):
                r[k] = fix_think_typos(r[k])
        dpo_eval_clean.append(r)
    write_jsonl_atomic(DPO_DIR / "eval.jsonl", dpo_eval_clean)

    # 1c. RL eval.jsonl & eval_buckets/*.jsonl (fix `</|think|>` -> `<|/think|>` & drop 3 Kanji-leaking v5 ja-en eval rows)
    def clean_rl_eval_list(fpath: Path):
        out = []
        dropped = 0
        fixed_typos = 0
        for ln in open(fpath, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("system", "prompt", "expected_output"):
                if isinstance(r.get(k), str):
                    nv = fix_think_typos(r[k])
                    if nv != r[k]:
                        fixed_typos += 1
                        r[k] = nv
            if r.get("setup") == "trans-anchor-v1":
                if V.verify_trans_anchor(r.get("expected_output", ""), r.get("expected_output", ""), r.get("tests", "")) < 0.95:
                    dropped += 1
                    continue
            sb = r.get("system", "").encode("utf-8")
            pb = r.get("prompt", "").encode("utf-8")
            Lp = lib.bpe_rl_prompt_len(sb, len(sb), pb, len(pb))
            r["tok_bpe"] = Lp
            r["tok_est"] = Lp
            out.append(r)
        write_jsonl_atomic(fpath, out)
        return out, dropped, fixed_typos

    rl_eval_clean, rl_ev_drop, rl_ev_fix = clean_rl_eval_list(RL_DIR / "eval.jsonl")
    for bp in sorted((RL_DIR / "eval_buckets").glob("*.jsonl")):
        clean_rl_eval_list(bp)
    print(f"[EVAL-CLEAN] sft_eval_dropped={sft_eval_dropped}, rl_eval_dropped={rl_ev_drop}, rl_eval_think_fixed={rl_ev_fix}")

    # 2. Build GLOBAL cross-stage protected eval + benchmark prompt union!
    global_eval_keys = set()
    for r in sft_eval_clean:
        global_eval_keys.add(norm_sft_prompt(r["text"]))
    for r in dpo_eval_clean:
        global_eval_keys.add(norm_key(r["prompt"]))
    for r in rl_eval_clean:
        global_eval_keys.add(norm_key(r["prompt"]))
    for bp in sorted((RL_DIR / "eval_buckets").glob("*.jsonl")):
        for ln in open(bp, encoding="utf-8"):
            if ln.strip():
                global_eval_keys.add(norm_key(json.loads(ln)["prompt"]))
    for bp in sorted((RL_DIR / "benchmark").glob("*.jsonl")):
        for ln in open(bp, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                global_eval_keys.add(norm_key(r.get("prompt", "") or r.get("problem_statement", "")))
    off_ev = ROOT / "data/code11_post/offline_eval.jsonl"
    if off_ev.is_file():
        for ln in open(off_ev, encoding="utf-8"):
            if ln.strip():
                global_eval_keys.add(norm_key(json.loads(ln).get("prompt", "")))
    global_eval_keys.discard("")
    print(f"[GLOBAL-EVAL-GUARD] Total protected prompts across ALL stages & benchmarks: {len(global_eval_keys):,}")

    # 3. Seal SFT train.jsonl
    sft_stats = Counter()
    sft_clean = []
    sft_seen = set(global_eval_keys)
    for ln in open(SFT_DIR / "train.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = fix_think_typos(r["text"])
        fam = str(r.get("family") or "")
        src = str(r.get("source") or "")
        is_coding = (fam == "coding") or bool(r.get("code_lang")) or ("```" in txt) or ("diff --git" in txt)
        is_trans = (fam == "translation") or ("trans" in src) or ("<|translate|>" in txt)

        pk = norm_sft_prompt(txt)
        if pk in sft_seen:
            sft_stats["cross_eval_or_dup"] += 1
            continue
        if not is_coding and AI_IDENTITY_LEAK_RE.search(txt):
            sft_stats["ai_identity"] += 1
            continue
        u_turns = re.findall(r"<\|user\|>(.*?)<\|assistant\|>", txt, re.S)
        a_turns = re.findall(r"<\|assistant\|>(.*?)<\|end\|>", txt, re.S)
        if any(PLACEHOLDER_LEAK_RE.search(seg) for seg in a_turns):
            sft_stats["placeholder"] += 1
            continue
        if is_coding and any(re.search(r"^diff --git a/\S+ b/\S+", seg, re.M) and "@@ " not in seg for seg in a_turns):
            sft_stats["bad_diff"] += 1
            continue
        if is_trans and not trans_micro_strict_ok(u_turns[0], a_turns[0]):
            sft_stats["trans_num_or_ratio"] += 1
            continue

        if txt != r["text"]:
            tb = txt.encode("utf-8")
            L = lib.bpe_sft_check(tb, len(tb))
            if L <= 0 or L > 2048:
                continue
            r["text"] = txt
            r["tok_bpe"] = L
            r["tok_est"] = L
            r["len_tier"] = "512" if L <= 512 else ("1024" if L <= 1024 else "2048")

        sft_seen.add(pk)
        sft_clean.append(r)

    # 4. Seal DPO train.jsonl
    dpo_stats = Counter()
    dpo_clean = []
    dpo_seen_pairs = set()
    for ln in open(DPO_DIR / "train.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        for k in ("system", "prompt", "chosen", "rejected"):
            if isinstance(r.get(k), str):
                r[k] = fix_think_typos(r[k])
        sys_t, pr, ch, rj = r.get("system", ""), r.get("prompt", ""), r.get("chosen", ""), r.get("rejected", "")
        src = str(r.get("source") or r.get("task") or "")
        is_coding = any(k in sys_t.lower() for k in ("software engineer", "typescript engineer", "coding")) or bool(r.get("code_lang")) or ("```" in pr + ch) or ("diff --git" in pr + ch)
        non_trans_tag = any(k in src.lower() for k in ("abst", "fact", "math", "encyc", "science", "code", "tsx"))
        is_trans = not is_coding and not non_trans_tag and (
            ("trans" in src.lower())
            or pr.lstrip().lower().startswith(("translate", "provide faithful", "render every"))
            or pr.lstrip().startswith(("以下の番号付き", "次の英文", "次の日本文", "以下の英文", "以下の日本語"))
        )

        pk = norm_key(pr)
        if pk in global_eval_keys:
            dpo_stats["cross_eval"] += 1
            continue
        if PLACEHOLDER_LEAK_RE.search(ch):
            dpo_stats["placeholder"] += 1
            continue
        if not is_coding and AI_IDENTITY_LEAK_RE.search(ch):
            dpo_stats["ai_identity"] += 1
            continue
        if is_coding and re.search(r"^diff --git a/\S+ b/\S+", ch, re.M) and "@@ " not in ch:
            dpo_stats["bad_diff"] += 1
            continue
        if is_trans and not trans_micro_strict_ok(pr, ch):
            dpo_stats["trans_num_or_ratio"] += 1
            continue
        pair_k = (pk, norm_key(ch), norm_key(rj))
        if pair_k in dpo_seen_pairs:
            continue
        dpo_seen_pairs.add(pair_k)
        dpo_clean.append(r)

    # 5. Seal RL train.jsonl
    rl_stats = Counter()
    rl_clean = []
    rl_seen = set(global_eval_keys)
    for ln in open(RL_DIR / "train.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        changed = False
        for k in ("system", "prompt", "expected_output"):
            if isinstance(r.get(k), str):
                nv = fix_think_typos(r[k])
                if nv != r[k]:
                    r[k] = nv
                    changed = True
        if changed:
            rl_stats["fixed_think_typo"] += 1

        pr, exp = r.get("prompt", ""), r.get("expected_output", "")
        setup = str(r.get("setup") or "")
        kind = str(r.get("kind") or "")
        is_trans = (setup == "trans-anchor-v1") or ("trans" in kind.lower())

        pk = norm_key(pr)
        if pk in rl_seen:
            rl_stats["cross_eval_or_dup"] += 1
            continue
        if is_trans:
            if not trans_micro_strict_ok(pr, exp):
                rl_stats["trans_num_or_ratio"] += 1
                continue
            if setup == "trans-anchor-v1" and V.verify_trans_anchor(exp, exp, r.get("tests", "")) < 0.95:
                rl_stats["trans_unachievable"] += 1
                continue

        if changed:
            sb = r.get("system", "").encode("utf-8")
            pb = pr.encode("utf-8")
            Lp = lib.bpe_rl_prompt_len(sb, len(sb), pb, len(pb))
            if Lp <= 0 or Lp > 1536:
                continue
            r["tok_bpe"] = Lp
            r["tok_est"] = Lp
            r["len_tier"] = "512" if Lp <= 352 else ("1024" if Lp <= 896 else "2048")

        rl_seen.add(pk)
        rl_clean.append(r)

    print(f"[SEAL-STATS] SFT={dict(sft_stats)} | DPO={dict(dpo_stats)} | RL={dict(rl_stats)}")

    # 6. Write Mode A + update manifests & SHA256SUMS
    write_jsonl_atomic(SFT_DIR / "train.jsonl", sft_clean)
    sm = json.loads((SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    sm["rows"] = {"eval": len(sft_eval_clean), "train": len(sft_clean)}
    sm["v5_multiscale"]["version"] = "5.3c_zero_defect_sealed"
    sm["v5_multiscale"]["total_bpe_tokens_1ep"] = sum(int(r["tok_bpe"]) for r in sft_clean)
    sm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in sft_clean))
    sm["v5_multiscale"]["families"] = dict(Counter(str(r.get("family") or "general") for r in sft_clean))
    (SFT_DIR / "manifest.json").write_text(json.dumps(sm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (SFT_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(SFT_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(SFT_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(DPO_DIR / "train.jsonl", dpo_clean)
    dm = json.loads((DPO_DIR / "manifest.json").read_text(encoding="utf-8"))
    dm["rows"] = {"eval": len(dpo_eval_clean), "train": len(dpo_clean)}
    dm["v5_multiscale"]["version"] = "5.3c_zero_defect_sealed"
    dm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in dpo_clean))
    (DPO_DIR / "manifest.json").write_text(json.dumps(dm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DPO_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(DPO_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(DPO_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(RL_DIR / "train.jsonl", rl_clean)
    rm = json.loads((RL_DIR / "manifest.json").read_text(encoding="utf-8"))
    rm["rows"] = {"eval": len(rl_eval_clean), "train": len(rl_clean)}
    rm["v5_multiscale"]["version"] = "5.3c_zero_defect_sealed"
    rm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in rl_clean))
    rm["v5_multiscale"]["tsx_tasks"] = sum(1 for r in rl_clean if str(r.get("code_lang") or "").lower() == "tsx")
    (RL_DIR / "manifest.json").write_text(json.dumps(rm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (RL_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(RL_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(RL_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    # 7. Refresh Mode B (`posttrain_mode_b/`) + manifests & SHA256SUMS
    sft_long = [r for r in sft_clean if r["len_tier"] in ("1024", "2048")]
    sft_short_fam = defaultdict(list)
    for r in sft_clean:
        if r["len_tier"] == "512":
            sft_short_fam[str(r.get("family") or "general")].append(r)
    rep_target = int(round(len(sft_long) * 0.43))
    tot_sh = sum(len(v) for v in sft_short_fam.values())
    sft_rep = []
    for fk, lst in sft_short_fam.items():
        rng.shuffle(lst)
        sft_rep.extend(lst[: max(50, int(round(rep_target * (len(lst) / max(1, tot_sh)))))])
    mb_sft = sft_long + sft_rep
    rng.shuffle(mb_sft)

    dpo_long = [r for r in dpo_clean if r["len_tier"] in ("1024", "2048")]
    dpo_short = [r for r in dpo_clean if r["len_tier"] == "512"]
    rng.shuffle(dpo_short)
    mb_dpo = dpo_long + dpo_short[: int(round(len(dpo_long) * 0.43))]
    rng.shuffle(mb_dpo)

    rl_long = [r for r in rl_clean if r["len_tier"] in ("1024", "2048")]
    rl_short = [r for r in rl_clean if r["len_tier"] == "512"]
    rng.shuffle(rl_short)
    mb_rl = rl_long + rl_short[:3500]
    rng.shuffle(mb_rl)

    for sub, rows_mb, eval_mb, mkey in (
        ("sft_long_2048", mb_sft, sft_eval_clean, "max_tok_bpe"),
        ("dpo_long_2048", mb_dpo, dpo_eval_clean, "max_tok_bpe"),
        ("rl_long_2048",  mb_rl,  rl_eval_clean,  "max_prompt_tok_bpe"),
    ):
        mdir = MODE_B_DIR / sub
        tp, ep = mdir / "train.jsonl", mdir / "eval.jsonl"
        write_jsonl_atomic(tp, rows_mb)
        write_jsonl_atomic(ep, eval_mb)
        (mdir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "5.3c_zero_defect_sealed",
                    "mode": "Mode B Phase 2 (seq=2048 Long-Context + Balanced Short Replay)",
                    "rows": {"train": len(rows_mb), "eval": len(eval_mb)},
                    "exact_bpe_tiers": dict(Counter(r["len_tier"] for r in rows_mb)),
                    mkey: max(int(r["tok_bpe"]) for r in rows_mb),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        (mdir / "SHA256SUMS").write_text(
            f"{sha256_file(tp)}  train.jsonl\n{sha256_file(ep)}  eval.jsonl\n",
            encoding="utf-8",
        )

    print(
        f"[SEAL-DONE] {time.time()-t0:.1f}s | Mode A: SFT={len(sft_clean):,}, DPO={len(dpo_clean):,}, RL={len(rl_clean):,} "
        f"| Eval: SFT={len(sft_eval_clean):,}, DPO={len(dpo_eval_clean):,}, RL={len(rl_eval_clean):,}"
    )


if __name__ == "__main__":
    main()
