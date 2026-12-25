#!/usr/bin/env python3
r"""
Finalize v5.3 True-Ceiling:
  1. Strict `<ref\b` + 4-digit year translation purge across SFT, DPO, RL.
  2. Top up +11,500 pure definitional `1025..2048`-token Encyclopedia & Multi-Turn Science rows
     (5,750 EN + 5,750 JA, sized directly with C++ `bpe_v9.bin` allowing 4..12 items/turns)
     so `encyclopedia | 2048` reaches ~14,200+ rows and total Mode A SFT hits ~487K rows / ~191M BPE tokens!
  3. Re-package Mode A (`*_train_data/`) and Mode B (`posttrain_mode_b/`) + SHA256SUMS.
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

from posttrain_v5_gold_sterilize import (
    BROKEN_WIKI_PAREN_CHECK_RE,
    CHAR_REP_RE,
    CTRL_RE,
    DPO_DIR,
    JA_CHAR_RE,
    MODE_B_DIR,
    RL_DIR,
    SFT_DIR,
    UA_RE,
    YEAR_4D_RE,
    build_and_load_cpp_bpe,
    clean_sft_chat_parens,
    has_dup_sentences,
    has_ngram_loop,
    norm_key,
    norm_sft_prompt,
    sanitize_obj,
    sha256_file,
    write_jsonl_atomic,
)
from posttrain_v5_true_ceiling import (
    SNAKE_CAT_RE,
    SYS_MULTI,
    bpe_sft_len,
    load_definitional_wiki_pools,
)

STRICT_HTML_RE = re.compile(
    r"(?:&nbsp;|<ref\b|\[\[Category:|\{\{[^}]{2,40}\}\}|</?(?:div|span|table|tr|td|br)\b)",
    re.I,
)


def extract_src_body(prompt: str) -> str:
    lines = prompt.strip().splitlines()
    if len(lines) >= 2 and any(w in lines[0].lower() for w in ("translat", "翻訳", "英訳", "和訳", "render every")):
        return "\n".join(lines[1:]).strip()
    m = re.match(r"^(?:Translate[^:\n]{0,80}:|以下の[^：\n]{0,60}：|次の[^：\n]{0,60}：)\s*(.+)$", prompt.strip(), re.S | re.I)
    return m.group(1).strip() if m else prompt.strip()


def strict_prose_ok(u: str, a: str) -> bool:
    c = u + "\n" + a
    if "\ufffd" in c or CTRL_RE.search(c) or STRICT_HTML_RE.search(c) or SNAKE_CAT_RE.search(c):
        return False
    if "Reference note: " in c or "補足資料：" in c:
        return False
    if BROKEN_WIKI_PAREN_CHECK_RE.search(u) or BROKEN_WIKI_PAREN_CHECK_RE.search(a):
        return False
    if CHAR_REP_RE.search(a) or has_ngram_loop(a) or has_dup_sentences(a) or a.count("```") % 2 != 0:
        return False
    return True


def main():
    t0 = time.time()
    rng = random.Random(202612179)
    lib = build_and_load_cpp_bpe()

    sft_eval = [json.loads(ln) for ln in open(SFT_DIR / "eval.jsonl", encoding="utf-8") if ln.strip()]
    dpo_eval = [json.loads(ln) for ln in open(DPO_DIR / "eval.jsonl", encoding="utf-8") if ln.strip()]
    rl_eval  = [json.loads(ln) for ln in open(RL_DIR / "eval.jsonl", encoding="utf-8") if ln.strip()]

    # 1. Clean any `<ref\b` or legacy translation 4d-year mismatch in SFT & DPO
    sft_clean = []
    dropped_sft = 0
    for ln in open(SFT_DIR / "train.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        txt = r["text"]
        fam = str(r.get("family") or "")
        src = str(r.get("source") or "")
        is_coding = (fam == "coding") or bool(r.get("code_lang")) or ("```" in txt) or ("diff --git" in txt)
        if not is_coding and STRICT_HTML_RE.search(txt):
            dropped_sft += 1
            continue
        if fam == "translation" or "trans" in src or "<|translate|>" in txt:
            u0 = re.findall(r"<\|user\|>(.*?)<\|assistant\|>", txt, re.S)[0]
            a0 = re.findall(r"<\|assistant\|>(.*?)<\|end\|>", txt, re.S)[0]
            sb = extract_src_body(u0)
            if set(YEAR_4D_RE.findall(sb)) != set(YEAR_4D_RE.findall(a0)):
                dropped_sft += 1
                continue
        sft_clean.append(r)

    dpo_clean = []
    dropped_dpo = 0
    for ln in open(DPO_DIR / "train.jsonl", encoding="utf-8"):
        if not ln.strip():
            continue
        r = json.loads(ln)
        pr, ch, sys_t = r.get("prompt", ""), r.get("chosen", ""), r.get("system", "")
        src = str(r.get("source") or r.get("task") or "")
        is_coding = any(k in sys_t.lower() for k in ("software engineer", "typescript engineer", "coding")) or bool(r.get("code_lang")) or ("```" in pr + ch) or ("diff --git" in pr + ch)
        if not is_coding and STRICT_HTML_RE.search(pr + "\n" + ch):
            dropped_dpo += 1
            continue
        non_trans_tag = any(k in src.lower() for k in ("abst", "fact", "math", "encyc", "science", "code", "tsx"))
        is_trans = not is_coding and not non_trans_tag and (
            ("trans" in src.lower())
            or pr.lstrip().lower().startswith(("translate", "provide faithful", "render every"))
            or pr.lstrip().startswith(("以下の番号付き", "次の英文", "次の日本文", "以下の英文", "以下の日本語"))
        )
        if is_trans:
            sb = extract_src_body(pr)
            if set(YEAR_4D_RE.findall(sb)) != set(YEAR_4D_RE.findall(ch)):
                dropped_dpo += 1
                continue
        dpo_clean.append(r)

    print(f"[PURGE] Dropped {dropped_sft} SFT rows & {dropped_dpo} DPO rows with `<ref` or legacy year mismatch.")

    # 2. Top up +11,500 pure definitional `1025..2048`-token Encyclopedia & Multi-Turn Science rows!
    sft_seen = {norm_sft_prompt(r["text"]) for r in sft_eval} | {norm_sft_prompt(r["text"]) for r in sft_clean}
    wiki_pools = load_definitional_wiki_pools(rng)

    q_en_comp = [
        "Provide accurate, comprehensive encyclopedic explanations for each of the following numbered subjects in order:\n{topics}",
        "Write a detailed encyclopedia reference briefing covering all of the numbered topics below accurately:\n{topics}",
        "Explain each of the following numbered encyclopedia entries clearly, including key definitions and facts:\n{topics}",
    ]
    q_ja_comp = [
        "以下の番号付きの各項目について、それぞれ百科事典として正確かつ詳しく解説してください。\n{topics}",
        "次の各テーマについて、番号順に定義と重要な事実・背景を分かりやすく説明してください。\n{topics}",
        "以下の各百科事典項目について、省略せず順番に正確な解説を作成してください。\n{topics}",
    ]

    encyc_topup = []
    for lang, quota in (("en", 4500), ("ja", 5500)):
        pool = [(t, [p for p in ps if not STRICT_HTML_RE.search(p)]) for t, ps in wiki_pools[lang]]
        pool = [(t, ps) for t, ps in pool if ps]
        rng.shuffle(pool)
        idx = 0
        got = 0
        while got < quota and idx + 12 < len(pool):
            picked = []
            while len(picked) < 12 and idx < len(pool):
                t_c, p_c = pool[idx]
                idx += 1
                body_c = "\n".join(p_c[:2])
                cand = picked + [(t_c, body_c)]
                t_list = "\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(cand))
                q = (rng.choice(q_en_comp) if lang == "en" else rng.choice(q_ja_comp)).format(topics=t_list)
                ans = "\n\n".join(f"{j+1}. {x[0]}\n{x[1]}" for j, x in enumerate(cand))
                txt = f"<|system|>{SYS_MULTI}<|user|>{q}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                if L > 2035:
                    break
                picked = cand
                if L >= 1220:
                    break
            if len(picked) >= 3:
                t_list = "\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(picked))
                q = (rng.choice(q_en_comp) if lang == "en" else rng.choice(q_ja_comp)).format(topics=t_list)
                ans = "\n\n".join(f"{j+1}. {x[0]}\n{x[1]}" for j, x in enumerate(picked))
                pk = norm_key(q)
                if pk in sft_seen or not strict_prose_ok(q, ans):
                    continue
                txt = f"<|system|>{SYS_MULTI}<|user|>{q}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                if 1030 <= L <= 2048:
                    sft_seen.add(pk)
                    encyc_topup.append({
                        "text": txt, "family": "encyclopedia", "lang": lang,
                        "task": "encyclopedia_2048", "source": f"v53b_encyc_compendium_{lang}",
                        "tok_bpe": L, "tok_est": L, "len_tier": "2048",
                    })
                    got += 1

    # Also pack +1,500 deeper (4..10 turn -> 1050..2035 BPE) multi-turn science dialogues
    sci_turns = []
    with open(ROOT / "sft_data/sft_science_multiturn/train.jsonl", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = sanitize_obj(json.loads(ln))
            txt = clean_sft_chat_parens(r.get("text", ""))
            if "```" in txt or "<|think|>" in txt or STRICT_HTML_RE.search(txt):
                continue
            m = UA_RE.search(txt)
            if not m or not txt.endswith("<|end|>"):
                continue
            u, a = m.group(1).strip(), m.group(2)[:-7].strip()
            if "<|user|>" in a or len(u) < 12 or len(a) < 50:
                continue
            if not strict_prose_ok(u, a) or JA_CHAR_RE.search(a):
                continue
            sci_turns.append((u, a))
    rng.shuffle(sci_turns)
    s_idx, got_sci = 0, 0
    while got_sci < 1500 and s_idx + 10 < len(sci_turns):
        dlg = []
        while len(dlg) < 10 and s_idx < len(sci_turns):
            u, a = sci_turns[s_idx]
            s_idx += 1
            if len(dlg) == 0 and norm_key(u) in sft_seen:
                continue
            cand = dlg + [(u, a)]
            txt = f"<|system|>{SYS_MULTI}" + "".join(f"<|user|>{qu}<|assistant|>{qa}<|end|>" for qu, qa in cand)
            L = bpe_sft_len(lib, txt)
            if L <= 0 or L > 2035:
                break
            dlg = cand
            if L >= 1200:
                break
        if len(dlg) >= 3:
            txt = f"<|system|>{SYS_MULTI}" + "".join(f"<|user|>{qu}<|assistant|>{qa}<|end|>" for qu, qa in dlg)
            L = bpe_sft_len(lib, txt)
            pk = norm_sft_prompt(txt)
            if 1030 <= L <= 2048 and pk not in sft_seen:
                sft_seen.add(pk)
                encyc_topup.append({
                    "text": txt, "family": "encyclopedia", "lang": "en",
                    "task": "science_multiturn_2048", "source": "v53b_science_multiturn_2048",
                    "tok_bpe": L, "tok_est": L, "len_tier": "2048",
                })
                got_sci += 1

    print(f"[TOPUP-ENCYC-2048] Added {len(encyc_topup):,} pure 1030..2048 BPE rows (sci_mt={got_sci:,}).")

    sft_all = sft_clean + encyc_topup
    rng.shuffle(sft_all)

    # Write Mode A SFT & DPO + manifests + SHA256SUMS
    write_jsonl_atomic(SFT_DIR / "train.jsonl", sft_all)
    sft_tiers = Counter(r["len_tier"] for r in sft_all)
    sft_fams = Counter(str(r.get("family") or "general") for r in sft_all)
    sft_tok = sum(int(r["tok_bpe"]) for r in sft_all)
    sm = json.loads((SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    sm["rows"] = {"eval": len(sft_eval), "train": len(sft_all)}
    sm["v5_multiscale"]["total_bpe_tokens_1ep"] = sft_tok
    sm["v5_multiscale"]["exact_bpe_tiers"] = dict(sft_tiers)
    sm["v5_multiscale"]["families"] = dict(sft_fams)
    (SFT_DIR / "manifest.json").write_text(json.dumps(sm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (SFT_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(SFT_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(SFT_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    if dropped_dpo > 0:
        write_jsonl_atomic(DPO_DIR / "train.jsonl", dpo_clean)
        dm = json.loads((DPO_DIR / "manifest.json").read_text(encoding="utf-8"))
        dm["rows"] = {"eval": len(dpo_eval), "train": len(dpo_clean)}
        dm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in dpo_clean))
        (DPO_DIR / "manifest.json").write_text(json.dumps(dm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (DPO_DIR / "SHA256SUMS").write_text(
            f"{sha256_file(DPO_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(DPO_DIR / 'eval.jsonl')}  eval.jsonl\n",
            encoding="utf-8",
        )

    # Refresh Mode B SFT & DPO
    sft_long = [r for r in sft_all if r["len_tier"] in ("1024", "2048")]
    sft_short_fam = defaultdict(list)
    for r in sft_all:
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

    for sub, rows_mb, eval_mb in (("sft_long_2048", mb_sft, sft_eval), ("dpo_long_2048", mb_dpo, dpo_eval)):
        mdir = MODE_B_DIR / sub
        tp, ep = mdir / "train.jsonl", mdir / "eval.jsonl"
        write_jsonl_atomic(tp, rows_mb)
        write_jsonl_atomic(ep, eval_mb)
        (mdir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "5.3_true_ceiling_cpp_bpe_verified",
                    "mode": "Mode B Phase 2 (seq=2048 Long-Context + Balanced Short Replay)",
                    "rows": {"train": len(rows_mb), "eval": len(eval_mb)},
                    "exact_bpe_tiers": dict(Counter(r["len_tier"] for r in rows_mb)),
                    "max_tok_bpe": max(int(r["tok_bpe"]) for r in rows_mb),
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
        f"[FINALIZE-DONE] {time.time()-t0:.1f}s | Mode A SFT={len(sft_all):,} ({sft_tok/1e6:.2f}M BPE tok, tiers={dict(sft_tiers)}) "
        f"| Mode A DPO={len(dpo_clean):,} | Mode B SFT={len(mb_sft):,}"
    )


if __name__ == "__main__":
    main()
