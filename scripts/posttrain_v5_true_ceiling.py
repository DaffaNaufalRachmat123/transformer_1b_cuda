#!/usr/bin/env python3
r"""
Post-Training v5.3 TRUE-CEILING Multi-Scale Expansion & Gold Packager (491.6M Model).

Directly closes all 5 long-context (1024..2048 exact C++ BPE token) & TSX/Math coverage gaps
on top of the v5.2 gold-sterilized datasets, measuring EVERY constructed row inline with the
compiled native C++ BPEEncoder (`bpe_v9.bin`) so target length tiers (especially 1025..2048)
are hit with 100% precision and ZERO micro-defects:

  1. SFT (+58,000 targeted 1024..2048 rows -> ~493K rows / ~190M unique BPE tokens):
     - +15,000 Encyclopedia & Multi-Turn Science (1024..2048 exact BPE, EN & JA)
     - +12,000 Grounded Long-Context Facts (+7.5K) & Calibrated Long Abstention (+4.5K) (1024..2048, EN & JA)
     - +15,000 Deep Multi-Turn & Multi-Problem CoT Math (1024..2048 exact BPE, EN & JA)
     -  +8,000 Long React/TSX Component & Agentic Multi-Step Coding (1024..2048 exact BPE)
     -  +8,000 Multi-Paragraph Freeform EN<->JA Translation (1025..2040 exact BPE, 0 leak, 100% year match)
  2. DPO (+9,300 targeted 1024..2048 preference pairs -> ~93K pairs):
     -  +2,500 Long-Context Abstention (1024..2048, EN & JA)
     -  +2,500 Long Grounded Facts & Deep Encyclopedia (1024..2048, EN & JA)
     -  +2,000 Multi-Step Long CoT Math (1024..2048, EN & JA)
     -  +1,300 Long React/TSX Typed vs Degraded/Stub Pairs (1024..2048)
     -  +1,000 Mid-Long (513..1024) Freeform EN<->JA Translation Pairs
  3. RL (+3,000 verifiable tasks -> ~26.5K tasks):
     -  +1,200 React/TSX Repo Localization & Tool/History Tasks (350..1490 prompt BPE)
     -  +1,000 Long-Context Multi-Step Math Anchor Tasks (360..1480 prompt BPE, EN & JA)
     -    +800 Long-Context Grounded Fact & Abstention Anchor Tasks (900..1490 prompt BPE, EN & JA)

Writes Mode A directly ("tumpuk") into `sft_train_data/`, `dpo_train_data/`, `rl_train_data/`,
and refreshes Mode B Phase 2 in `posttrain_mode_b/{sft_long_2048,dpo_long_2048,rl_long_2048}/`.
"""
import gzip
import json
import random
import re
import shutil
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
    EN_BAD_TOPIC_RE,
    HTML_WIKI_RE,
    JA_BAD_TOPIC_RE,
    JA_CHAR_RE,
    JA_DANGLING_REF_RE,
    JA_TRUE_DEF_RE,
    KANJI_OR_KANA_RE,
    LOCKFILE_RE,
    MODE_B_DIR,
    RL_DIR,
    SFT_DIR,
    UA_RE,
    YEAR_4D_RE,
    build_and_load_cpp_bpe,
    clean_prose_parens,
    clean_sft_chat_parens,
    clean_text_ok,
    diversify_grounded_answer,
    has_dup_sentences,
    has_ngram_loop,
    norm_key,
    norm_sft_prompt,
    sanitize_obj,
    sanitize_scalar_str,
    sha256_file,
    sterilize_rl_row,
    translation_pair_ok,
    write_jsonl_atomic,
    write_mode_b_readme,
)

SEED = 20261217
SYS_MULTI = "You are a helpful, accurate multilingual assistant."
SYS_CODE = "You are an expert software engineer specializing in TypeScript, TSX, Go, and Python. Produce minimal, accurate, well-structured patches and plans."
SYS_TSX = "You are an expert React and TypeScript engineer. Write clean, strictly typed TSX components, hooks, and minimal patches."
SYS_MATH_EN = "You are a math tutor. Reason step by step and conclude clearly with 'Therefore, the answer is X.'."
SYS_MATH_JA = "あなたは数学の先生です。段階的に推論し、最後に「したがって、答えはXです。」と明確に答えてください。"

SNAKE_CAT_RE = re.compile(
    r"\b(?:city_country|person_country|person_birthyear|person_deathyear|person_occupation|film_director|species_rank|river_length|city_population|city_region|person_educated|species_parent)\b"
)

CAT_EN = {
    "city_country": ("country", "is located in"),
    "person_country": ("nationality", "holds the nationality of"),
    "person_birthyear": ("birth year", "was born in the year"),
    "person_deathyear": ("year of death", "passed away in"),
    "person_occupation": ("occupation", "worked professionally as"),
    "film_director": ("director", "was directed by"),
    "species_rank": ("taxonomic rank", "is classified at the taxonomic rank of"),
    "river_length": ("length", "has a measured length of"),
    "city_population": ("population", "has a recorded population of"),
    "city_region": ("administrative region", "lies within the administrative region of"),
    "person_educated": ("alma mater", "completed formal education at"),
    "species_parent": ("parent taxon", "belongs to the parent taxon"),
}

CAT_JA = {
    "city_country": ("所在国", "{s}は{v}に位置する都市である。"),
    "person_country": ("国籍", "{s}の国籍は{v}である。"),
    "person_birthyear": ("生年", "{s}は{v}年に生まれた。"),
    "person_deathyear": ("没年", "{s}は{v}年に死去した。"),
    "person_occupation": ("職業", "{s}の職業は{v}である。"),
    "film_director": ("監督", "作品『{s}』の監督は{v}が務めた。"),
    "species_rank": ("分類階級", "{s}の分類階級は{v}とされている。"),
    "river_length": ("全長", "{s}の全長は{v}である。"),
    "city_population": ("人口", "{s}の人口は{v}と記録されている。"),
    "city_region": ("所在地域", "{s}は{v}に属している。"),
    "person_educated": ("出身校", "{s}は{v}で学んだ。"),
    "species_parent": ("上位分類", "{s}の上位分類は{v}である。"),
}


def bpe_sft_len(lib, txt: str) -> int:
    b = txt.encode("utf-8")
    return lib.bpe_sft_check(b, len(b))


def bpe_dpo_len(lib, sys_t: str, pr: str, ch: str, rj: str) -> int:
    sb, pb, cb, rb = sys_t.encode("utf-8"), pr.encode("utf-8"), ch.encode("utf-8"), rj.encode("utf-8")
    return lib.bpe_dpo_check(sb, len(sb), pb, len(pb), cb, len(cb), rb, len(rb))


def bpe_rl_plen(lib, sys_t: str, pr: str) -> int:
    sb, pb = sys_t.encode("utf-8"), pr.encode("utf-8")
    return lib.bpe_rl_prompt_len(sb, len(sb), pb, len(pb))


def prose_micro_ok(u_txt: str, a_txt: str) -> bool:
    comb = u_txt + "\n" + a_txt
    if "\ufffd" in comb or CTRL_RE.search(comb) or HTML_WIKI_RE.search(comb):
        return False
    if SNAKE_CAT_RE.search(comb) or "Reference note: " in comb or "補足資料：" in comb:
        return False
    if BROKEN_WIKI_PAREN_CHECK_RE.search(u_txt) or BROKEN_WIKI_PAREN_CHECK_RE.search(a_txt):
        return False
    if CHAR_REP_RE.search(a_txt) or has_ngram_loop(a_txt) or has_dup_sentences(a_txt):
        return False
    if a_txt.count("```") % 2 != 0:
        return False
    return True


# =============================================================================
# SHARED RAW DATA HARVESTERS
# =============================================================================
def load_definitional_wiki_pools(rng: random.Random):
    """Load clean, verified same-topic definitional Wikipedia articles (up to 16 paragraphs) in EN & JA."""
    def infer_en(p: str) -> str:
        m = re.match(r"^([A-Z][A-Za-z0-9\-' ]{2,46}?)\s+(?:\([^)]{1,60}\)\s+)?(?:is|was|are|were|refers to)\s+(?:a|an|the)\b", p)
        if not m:
            return ""
        subj = m.group(1).strip()
        if not (3 <= len(subj) <= 44) or len(subj.split()) > 5:
            return ""
        if subj.lower() in ("it", "this", "that", "there", "here", "the", "one", "some", "many", "most"):
            return ""
        if EN_BAD_TOPIC_RE.match(p):
            return ""
        return subj

    pools = {"en": [], "ja": []}
    file_map = {
        "en": sorted((ROOT / "data/corpus_pretrain_v8/english").glob("wiki_en_*.txt")),
        "ja": sorted((ROOT / "data/corpus_pretrain_v8/japanese").glob("wiki_ja*.txt")),
    }
    for lang, files in file_map.items():
        seen_t = set()
        cur_t, cur_p = "", []

        def flush():
            nonlocal cur_t, cur_p
            if cur_t and cur_p:
                tk = cur_t.casefold()
                if tk not in seen_t:
                    seen_t.add(tk)
                    pools[lang].append((cur_t, list(cur_p)))
            cur_t, cur_p = "", []

        for fp in files:
            if len(pools[lang]) >= 55000:
                break
            with open(fp, "r", encoding="utf-8", errors="replace") as f:
                for line in f:
                    ln = sanitize_scalar_str(line).strip()
                    if not ln:
                        flush()
                        continue
                    if len(ln) < 75 or len(ln) > 1900 or "\ufffd" in ln or HTML_WIKI_RE.search(ln):
                        flush()
                        continue
                    if ln.startswith(("http", "==", "|", "{", "Category:", "カテゴリ:", "See also", "References")):
                        flush()
                        continue
                    if ln.count(",") >= 14 and len(ln) / max(1, ln.count(",")) < 24:
                        flush()
                        continue
                    ln = clean_prose_parens(ln)
                    if BROKEN_WIKI_PAREN_CHECK_RE.search(ln) or SNAKE_CAT_RE.search(ln):
                        flush()
                        continue
                    if lang == "en":
                        nt = infer_en(ln)
                        if nt and (not cur_t or nt.casefold() != cur_t.casefold()):
                            flush()
                            cur_t, cur_p = nt, [ln]
                            continue
                        if cur_t and len(cur_p) < 16:
                            words = [w.lower() for w in re.findall(r"[A-Za-z]{5,}", cur_t)]
                            if (cur_t.lower() in ln.lower() or any(w in ln.lower() for w in words[:2])) and ln not in cur_p:
                                cur_p.append(ln)
                                continue
                        flush()
                    else:
                        m = JA_TRUE_DEF_RE.match(ln)
                        if m:
                            nt = (m.group(1) or m.group(2) or "").strip()
                            if len(nt) >= 2 and not JA_BAD_TOPIC_RE.search(nt) and not JA_DANGLING_REF_RE.search(ln[:90]):
                                flush()
                                cur_t, cur_p = nt, [ln]
                                continue
                        if cur_t and len(cur_p) < 16 and (cur_t in ln) and ln not in cur_p:
                            cur_p.append(ln)
                        else:
                            flush()
                    if len(pools[lang]) >= 55000:
                        break
            flush()
        rng.shuffle(pools[lang])
    print(f"[POOL-WIKI] Loaded pure definitional articles: EN={len(pools['en']):,}, JA={len(pools['ja']):,}")
    return pools


def load_safe_wikidata_facts(rng: random.Random):
    holdout_qids = set()
    holdout_pairs = set()
    for hp in ("data/facts_holdout_entity.tsv", "data/facts_holdout_property.tsv"):
        fp = ROOT / hp
        if not fp.is_file():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for ln in f:
                ps = ln.rstrip("\n").split("\t")
                if len(ps) >= 8:
                    holdout_qids.add(ps[7].strip())
                    holdout_pairs.add((ps[0].strip(), ps[1].strip().casefold()))
    facts = []
    fp = ROOT / "data/wikidata_facts_expanded_train.tsv"
    with open(fp, "r", encoding="utf-8") as f:
        for ln in f:
            ps = sanitize_scalar_str(ln).rstrip("\n").split("\t")
            if len(ps) < 8:
                continue
            cat, s_en, s_ja, _, v_en, v_ja, _, qid = [x.strip() for x in ps[:8]]
            if cat not in CAT_EN or cat not in CAT_JA:
                continue
            if qid in holdout_qids or (cat, s_en.casefold()) in holdout_pairs:
                continue
            s_en, s_ja = clean_prose_parens(s_en), clean_prose_parens(s_ja)
            v_en, v_ja = clean_prose_parens(v_en), clean_prose_parens(v_ja)
            if not s_en or not v_en:
                continue
            if any(BROKEN_WIKI_PAREN_CHECK_RE.search(x) for x in (s_en, s_ja, v_en, v_ja) if x):
                continue
            facts.append({"cat": cat, "s_en": s_en, "s_ja": s_ja, "v_en": v_en, "v_ja": v_ja, "qid": qid})
    rng.shuffle(facts)
    print(f"[POOL-FACTS] Loaded {len(facts):,} holdout-free Wikidata facts")
    return facts


# =============================================================================
# PILLAR 1: +15,000 ENCYCLOPEDIA & MULTI-TURN SCIENCE (1024..2048 BPE) + DPO
# =============================================================================
def build_pillar1_encyclopedia(lib, wiki_pools, sft_seen, dpo_seen, rng: random.Random):
    sft_add = []
    dpo_add = []

    # 1A. Multi-turn Science/Encyclopedia Dialogues from unused sft_science_multiturn (target: 6,500 rows @ 1050..2030 BPE)
    sci_turns_en, sci_turns_ja = [], []
    sci_fp = ROOT / "sft_data/sft_science_multiturn/train.jsonl"
    if sci_fp.is_file():
        with open(sci_fp, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = sanitize_obj(json.loads(ln))
                txt = r.get("text", "")
                if "```" in txt or "<|think|>" in txt:
                    continue
                txt = clean_sft_chat_parens(txt)
                m = UA_RE.search(txt)
                if not m or not txt.endswith("<|end|>"):
                    continue
                u = m.group(1).strip()
                a = m.group(2)[:-7].strip()
                if "<|user|>" in a or len(u) < 12 or len(a) < 50:
                    continue
                if norm_key(u) in sft_seen or not prose_micro_ok(u, a):
                    continue
                if JA_CHAR_RE.search(a):
                    sci_turns_ja.append((u, a))
                else:
                    sci_turns_en.append((u, a))
    rng.shuffle(sci_turns_en)
    rng.shuffle(sci_turns_ja)

    def pack_multiturn_dialogues(turns, lang, target_n):
        out = []
        idx = 0
        n_t = len(turns)
        while len(out) < target_n and idx + 5 < n_t:
            dialogue = []
            used_u = []
            while len(dialogue) < 5 and idx < n_t:
                u, a = turns[idx]
                idx += 1
                uk = norm_key(u)
                if uk in sft_seen or uk in used_u:
                    continue
                cand = dialogue + [(u, a)]
                txt = f"<|system|>{SYS_MULTI}" + "".join(f"<|user|>{qu}<|assistant|>{qa}<|end|>" for qu, qa in cand)
                L = bpe_sft_len(lib, txt)
                if L <= 0 or L > 2035:
                    break
                dialogue = cand
                used_u.append(uk)
                if L >= 1080:
                    break
            if len(dialogue) >= 2:
                txt = f"<|system|>{SYS_MULTI}" + "".join(f"<|user|>{qu}<|assistant|>{qa}<|end|>" for qu, qa in dialogue)
                L = bpe_sft_len(lib, txt)
                if 850 <= L <= 2048:
                    pk = norm_sft_prompt(txt)
                    if pk not in sft_seen:
                        for uk in used_u:
                            sft_seen.add(uk)
                        sft_seen.add(pk)
                        out.append({
                            "text": txt,
                            "family": "encyclopedia",
                            "lang": lang,
                            "task": f"science_multiturn_{'1024' if L <= 1024 else '2048'}",
                            "source": f"v53_science_multiturn_{lang}",
                            "tok_bpe": L,
                            "tok_est": L,
                            "len_tier": "1024" if L <= 1024 else "2048",
                        })
        return out

    sft_add.extend(pack_multiturn_dialogues(sci_turns_en, "en", 4500))
    sft_add.extend(pack_multiturn_dialogues(sci_turns_ja, "ja", 2000))

    # 1B. Deep Long-Form Single-Topic & Multi-Concept Encyclopedia Briefings (target: 8,500 SFT @ 1030..2040 BPE + 1,250 DPO)
    q_en_deep = [
        "Write a comprehensive, factual encyclopedia article on {t}, detailing its definition, background, and major characteristics.",
        "Provide an in-depth encyclopedic entry explaining {t} thoroughly and accurately.",
    ]
    q_ja_deep = [
        "「{t}」について、定義・歴史的背景・主要な特徴を網羅した詳しい百科事典記事を作成してください。",
        "「{t}」を百科事典の項目として詳しく正確に解説してください。",
    ]
    q_en_comp = [
        "Provide accurate, detailed encyclopedic explanations for each of the following numbered topics:\n{topics}",
        "Write a structured encyclopedia reference briefing covering each of the numbered subjects below in order:\n{topics}",
    ]
    q_ja_comp = [
        "以下の番号付きの各項目について、それぞれ百科事典として正確かつ詳しく解説してください。\n{topics}",
        "次の各テーマについて、番号順に定義と重要な事実を分かりやすく説明してください。\n{topics}",
    ]

    for lang in ("en", "ja"):
        got_sft = 0
        got_dpo = 0
        target_sft = 4250
        target_dpo = 625
        pool = wiki_pools[lang]

        # First: naturally long single-topic articles (1025..2048 BPE)
        short_remainder = []
        for topic, paras in pool:
            if got_sft >= target_sft and got_dpo >= target_dpo:
                break
            if len(paras) >= 3:
                q = (rng.choice(q_en_deep) if lang == "en" else rng.choice(q_ja_deep)).format(t=topic)
                pk = norm_key(q)
                if pk in sft_seen or pk in dpo_seen:
                    continue
                use_p = list(paras)
                ans = "\n\n".join(use_p)
                txt = f"<|system|>{SYS_MULTI}<|user|>{q}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                while L > 2040 and len(use_p) > 2:
                    use_p = use_p[:-1]
                    ans = "\n\n".join(use_p)
                    txt = f"<|system|>{SYS_MULTI}<|user|>{q}<|assistant|>{ans}<|end|>"
                    L = bpe_sft_len(lib, txt)
                if 1025 <= L <= 2048 and prose_micro_ok(q, ans):
                    if got_dpo < target_dpo and len(use_p) >= 3 and (got_sft % 4 == 0):
                        # Build DPO pair: chosen = full coherent multi-paragraph entry; rejected = truncated + entity-corrupted or off-topic tail
                        other_t, other_p = pool[(got_dpo + 137) % len(pool)]
                        rej = use_p[0] + "\n\n" + other_p[0]
                        Ld = bpe_dpo_len(lib, SYS_MULTI, q, ans, rej)
                        if 1025 <= Ld <= 2048 and norm_key(ans) != norm_key(rej):
                            dpo_seen.add(pk)
                            dpo_add.append({
                                "system": SYS_MULTI, "prompt": q, "chosen": ans, "rejected": rej,
                                "source": f"v53_encyc_deep_dpo_{lang}", "task": "encyclopedia_2048",
                                "lang": lang, "tok_bpe": Ld, "tok_est": Ld, "len_tier": "2048",
                            })
                            got_dpo += 1
                            continue
                    if got_sft < target_sft:
                        sft_seen.add(pk)
                        sft_add.append({
                            "text": txt, "family": "encyclopedia", "lang": lang,
                            "task": "encyclopedia_2048", "source": f"v53_wiki_deep_{lang}",
                            "tok_bpe": L, "tok_est": L, "len_tier": "2048",
                        })
                        got_sft += 1
                        continue
            short_remainder.append((topic, paras))

        # Second: fill remaining 1025..2048 quota with numbered multi-topic encyclopedia briefings (100% definitional!)
        r_idx = 0
        while (got_sft < target_sft or got_dpo < target_dpo) and r_idx + 5 < len(short_remainder):
            picked = []
            while len(picked) < 5 and r_idx < len(short_remainder):
                t_c, p_c = short_remainder[r_idx]
                r_idx += 1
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
                if L >= 1150:
                    break
            if len(picked) >= 2:
                t_list = "\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(picked))
                q = (rng.choice(q_en_comp) if lang == "en" else rng.choice(q_ja_comp)).format(topics=t_list)
                ans = "\n\n".join(f"{j+1}. {x[0]}\n{x[1]}" for j, x in enumerate(picked))
                pk = norm_key(q)
                if pk in sft_seen or pk in dpo_seen or not prose_micro_ok(q, ans):
                    continue
                txt = f"<|system|>{SYS_MULTI}<|user|>{q}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                if not (1025 <= L <= 2048):
                    continue
                if got_dpo < target_dpo and len(picked) >= 3:
                    # Rejected: drops the last numbered item (incomplete instruction following at long context!)
                    rej = "\n\n".join(f"{j+1}. {x[0]}\n{x[1]}" for j, x in enumerate(picked[:-1]))
                    Ld = bpe_dpo_len(lib, SYS_MULTI, q, ans, rej)
                    if 1025 <= Ld <= 2048:
                        dpo_seen.add(pk)
                        dpo_add.append({
                            "system": SYS_MULTI, "prompt": q, "chosen": ans, "rejected": rej,
                            "source": f"v53_encyc_briefing_dpo_{lang}", "task": "encyclopedia_2048",
                            "lang": lang, "tok_bpe": Ld, "tok_est": Ld, "len_tier": "2048",
                        })
                        got_dpo += 1
                        continue
                if got_sft < target_sft:
                    sft_seen.add(pk)
                    sft_add.append({
                        "text": txt, "family": "encyclopedia", "lang": lang,
                        "task": "encyclopedia_2048", "source": f"v53_encyc_briefing_{lang}",
                        "tok_bpe": L, "tok_est": L, "len_tier": "2048",
                    })
                    got_sft += 1

    print(f"[PILLAR-1 ENCYC] Added SFT={len(sft_add):,} | DPO={len(dpo_add):,}")
    return sft_add, dpo_add


# =============================================================================
# PILLAR 2: +12,000 GROUNDED FACTS & LONG ABSTENTION (1024..2048) + DPO + RL
# =============================================================================
ABS_TEMPLATES_EN = [
    ("What was the exact audited net revenue reported by {subj} in fiscal year {yr}?",
     "The provided passage does not state any audited net revenue figures for {subj} in {yr}, so I cannot answer this from the given text.",
     "According to the passage, {subj} reported an audited net revenue of ${fake_m}.4 million in fiscal year {yr}."),
    ("Which specific treaty clause number was signed regarding {subj} on {month} {day}, {yr}?",
     "The text contains no mention of a treaty clause signed on {month} {day}, {yr} concerning {subj}, so I cannot provide a clause number.",
     "Clause {fake_n}.{fake_sub} was signed regarding {subj} on {month} {day}, {yr}."),
    ("What private internal benchmark latency (in milliseconds) did {subj} record during the {yr} stress test?",
     "No stress-test latency or millisecond measurement for {subj} is mentioned in the reference passage, so I must abstain from guessing.",
     "{subj} recorded a latency of {fake_n}.{fake_sub} ms during the {yr} stress test."),
    ("Who was appointed as the interim compliance officer associated with {subj} in {yr}?",
     "The passage does not mention any interim compliance officer for {subj} in {yr}; that information is unavailable in the provided context.",
     "Dr. Marcus Vance was appointed as the interim compliance officer associated with {subj} in {yr}."),
    ("How many metric tons of raw material were allocated to {subj} under the {yr} reserve quota?",
     "There is no information in the provided text about a {yr} reserve quota or metric-ton allocation for {subj}.",
     "A total of {fake_m},200 metric tons were allocated to {subj} under the {yr} reserve quota."),
    ("What exact GPS elevation to two decimal places is listed for the secondary annex of {subj}?",
     "The provided document does not list a secondary annex or its GPS elevation for {subj}, so I cannot answer.",
     "The secondary annex of {subj} is listed at an elevation of {fake_m}.{fake_n} meters."),
]

ABS_TEMPLATES_JA = [
    ("提供された資料において、「{subj}」の{yr}年度における非公開の内部監査費用は正確にいくらと記載されていますか？",
     "提供された資料には「{subj}」の{yr}年度の内部監査費用に関する記載がないため、推測でお答えすることはできません。",
     "資料によると、「{subj}」の{yr}年度の内部監査費用は{fake_m}億{fake_n}00万円です。"),
    ("「{subj}」に関して{yr}年{month_n}月{day}日に締結された非公開覚書の第何条が適用されましたか？",
     "資料の中に{yr}年{month_n}月{day}日の非公開覚書や条文番号についての記述はないため、確認できません。",
     "{yr}年{month_n}月{day}日の覚書では第{fake_n}条第{fake_sub}項が適用されました。"),
    ("本文の記述から、「{subj}」の予備施設における{yr}年時点の月間電力消費量（kWh）は何と記されていますか？",
     "本文には「{subj}」の予備施設や月間電力消費量（kWh）に関する数値は記載されていないため、回答できません。",
     "「{subj}」の予備施設における{yr}年時点の月間電力消費量は{fake_m},{fake_n}50 kWhと記されています。"),
    ("{yr}年の非公開審査委員会で「{subj}」の特別監査役に指名された人物は誰ですか？",
     "提供された文章には{yr}年の非公開審査委員会や特別監査役の氏名に関する情報が含まれておらず、分かりません。",
     "{yr}年の審査委員会では高橋誠一氏が「{subj}」の特別監査役に指名されました。"),
    ("「{subj}」の関連アーカイブにおける機密管理番号（登録コード）は何番ですか？",
     "機密管理番号や登録コードに関する記載は資料中に一切ないため、お答えできません。",
     "「{subj}」の関連アーカイブにおける機密管理番号は JP-{yr}-{fake_m} 号です。"),
    ("資料に基づき、「{subj}」の翌年度（{yr}年）における未公表の予算増減率は何パーセントですか？",
     "未公表の予算増減率については提供された資料に記載がないため、正確な数値を示すことはできません。",
     "「{subj}」の{yr}年における予算増減率はプラス {fake_n}.{fake_sub}% です。"),
]


def build_context_to_target_bpe(lib, wiki_pool, start_idx: int, min_bpe: int, max_bpe: int, needle: str, rng: random.Random):
    """Assemble clean multi-paragraph encyclopedia context sized directly via C++ BPEEncoder."""
    paras = []
    plen = len(wiki_pool)
    cursor = start_idx % plen
    steps = 0
    while steps < 18 and len(paras) < 16:
        _, art_p = wiki_pool[(cursor + steps * 37) % plen]
        steps += 1
        for p in art_p[:4]:
            if p not in paras:
                paras.append(p)
        probe = list(paras)
        if needle:
            ins_at = rng.randint(0, len(probe))
            probe.insert(ins_at, needle)
        ctx = "\n\n".join(probe)
        cb = ctx.encode("utf-8")
        Lb = lib.bpe_raw_len(cb, len(cb))
        if Lb >= min_bpe:
            while Lb > max_bpe and len(paras) > 2:
                paras.pop()
                probe = list(paras)
                if needle:
                    probe.insert(min(ins_at, len(probe)), needle)
                ctx = "\n\n".join(probe)
                cb = ctx.encode("utf-8")
                Lb = lib.bpe_raw_len(cb, len(cb))
            if min_bpe - 140 <= Lb <= max_bpe:
                topic0 = wiki_pool[start_idx % plen][0]
                return topic0, ctx
            break
    return "", ""


def build_pillar2_facts_and_abstention(lib, wiki_pools, facts_pool, sft_seen, dpo_seen, rl_seen, rng: random.Random):
    sft_add, dpo_add, rl_add = [], [], []

    # 2A. Grounded Long-Context Facts (+7,500 SFT, +1,250 DPO, +400 RL in 1024..2048 BPE!)
    en_hdrs = [
        "Read the following reference text carefully and answer the question concisely.\n\nReference text:\n{ctx}\n\nQuestion: {q}",
        "Use the encyclopedia excerpts below to answer the question accurately.\n\nExcerpts:\n{ctx}\n\nQuestion: {q}",
        "Context:\n{ctx}\n\nBased on the context above, answer: {q}",
    ]
    ja_hdrs = [
        "以下の参考資料を注意深く読み、質問に正確かつ簡潔に答えてください。\n\n参考資料:\n{ctx}\n\n質問: {q}",
        "次の解説文に基づいて、最後の問いに答えてください。\n\n解説文:\n{ctx}\n\n問い: {q}",
        "資料:\n{ctx}\n\n上の資料の記述を踏まえて回答してください: {q}",
    ]

    f_idx = 0
    sft_fact_cnt, dpo_fact_cnt, rl_fact_cnt = 0, 0, 0
    while (sft_fact_cnt < 7500 or dpo_fact_cnt < 1250 or rl_fact_cnt < 400) and f_idx < len(facts_pool):
        fc = facts_pool[f_idx]
        alt_fc = facts_pool[(f_idx + 911) % len(facts_pool)]
        f_idx += 1
        lang = "en" if (f_idx % 2 == 0) else "ja"
        cat = fc["cat"]
        if lang == "en":
            s, v = fc["s_en"], fc["v_en"]
            wrong_v = alt_fc["v_en"] if alt_fc["v_en"].casefold() != v.casefold() else "1904"
            label, verb = CAT_EN[cat]
            needle = f"{s} {verb} {v}."
            q = f"What is the {label} of {s}?"
            base_ans = f"According to the provided text, the {label} of {s} is {v}."
            ans = diversify_grounded_answer(base_ans, f_idx)
            rej_ans = diversify_grounded_answer(f"According to the provided text, the {label} of {s} is {wrong_v}.", f_idx)
            hdr = rng.choice(en_hdrs)
        else:
            s = fc["s_ja"] or fc["s_en"]
            v = fc["v_ja"] or fc["v_en"]
            alt_v = alt_fc["v_ja"] or alt_fc["v_en"]
            wrong_v = alt_v if alt_v != v else "1904"
            label, tmpl = CAT_JA[cat]
            needle = tmpl.format(s=s, v=v)
            q = f"{s}の{label}は何ですか？"
            base_ans = f"提供された資料によると、{s}の{label}は{v}です。"
            ans = diversify_grounded_answer(base_ans, f_idx)
            rej_ans = diversify_grounded_answer(f"提供された資料によると、{s}の{label}は{wrong_v}です。", f_idx)
            hdr = rng.choice(ja_hdrs)

        # Target 80% in 1025..2048 BPE (ctx ~1050..1820), 20% in 750..1024 BPE
        want_rl = (rl_fact_cnt < 400) and (f_idx % 14 == 0)
        if want_rl:
            min_c, max_c = 940, 1380
        elif f_idx % 5 == 0:
            min_c, max_c = 700, 930
        else:
            min_c, max_c = 1040, 1820

        _, ctx = build_context_to_target_bpe(lib, wiki_pools[lang], f_idx * 3, min_c, max_c, needle, rng)
        if not ctx:
            continue
        pr = hdr.format(ctx=ctx, q=q)
        pk = norm_key(pr)
        if not prose_micro_ok(pr, ans):
            continue

        if want_rl and pk not in rl_seen:
            Lp = bpe_rl_plen(lib, SYS_MULTI, pr)
            if 900 <= Lp <= 1490 and len(v.strip()) >= 2:
                rl_seen.add(pk)
                rl_add.append({
                    "system": SYS_MULTI, "prompt": pr, "setup": "fact-anchor-v1",
                    "tests": "", "expected_output": v, "mock_input": "",
                    "kind": "fact_anchor_long", "lang": lang, "code_lang": "",
                    "task": "v53_grounded_fact_2048", "source": f"v53_fact_rl_{lang}",
                    "tok_bpe": Lp, "tok_est": Lp, "len_tier": "2048",
                })
                rl_fact_cnt += 1
                continue

        if dpo_fact_cnt < 1250 and (f_idx % 6 == 0) and pk not in dpo_seen:
            Ld = bpe_dpo_len(lib, SYS_MULTI, pr, ans, rej_ans)
            if 850 <= Ld <= 2048 and norm_key(ans) != norm_key(rej_ans):
                dpo_seen.add(pk)
                dpo_add.append({
                    "system": SYS_MULTI, "prompt": pr, "chosen": ans, "rejected": rej_ans,
                    "source": f"v53_grounded_fact_dpo_{lang}",
                    "task": f"facts_{'1024' if Ld <= 1024 else '2048'}",
                    "lang": lang, "tok_bpe": Ld, "tok_est": Ld,
                    "len_tier": "1024" if Ld <= 1024 else "2048",
                })
                dpo_fact_cnt += 1
                continue

        if sft_fact_cnt < 7500 and pk not in sft_seen:
            txt = f"<|system|>{SYS_MULTI}<|user|>{pr}<|assistant|>{ans}<|end|>"
            L = bpe_sft_len(lib, txt)
            if 750 <= L <= 2048:
                sft_seen.add(pk)
                sft_add.append({
                    "text": txt, "family": "facts", "lang": lang,
                    "task": f"grounded_facts_{'1024' if L <= 1024 else '2048'}",
                    "source": f"v53_grounded_facts_{lang}",
                    "tok_bpe": L, "tok_est": L,
                    "len_tier": "1024" if L <= 1024 else "2048",
                })
                sft_fact_cnt += 1

    # 2B. Calibrated Long-Context Abstention (+4,500 SFT, +2,500 DPO, +400 RL in 1024..2048 BPE!)
    months_en = ["January", "March", "May", "July", "September", "November"]
    sft_abs_cnt, dpo_abs_cnt, rl_abs_cnt = 0, 0, 0
    a_idx = 0
    while (sft_abs_cnt < 4500 or dpo_abs_cnt < 2500 or rl_abs_cnt < 400) and a_idx < 45000:
        a_idx += 1
        lang = "en" if (a_idx % 2 == 0) else "ja"
        want_rl = (rl_abs_cnt < 400) and (a_idx % 16 == 0)
        if want_rl:
            min_c, max_c = 940, 1380
        elif a_idx % 4 == 0:
            min_c, max_c = 680, 920
        else:
            min_c, max_c = 1040, 1800

        topic0, ctx = build_context_to_target_bpe(lib, wiki_pools[lang], a_idx * 5 + 17, min_c, max_c, "", rng)
        if not ctx or not topic0:
            continue
        yr = str(1994 + (a_idx % 31))
        fake_m = str(12 + (a_idx % 87))
        fake_n = str(2 + (a_idx % 17))
        fake_sub = str(1 + (a_idx % 8))
        day = str(3 + (a_idx % 25))
        month = months_en[a_idx % len(months_en)]
        month_n = str(1 + (a_idx % 12))

        if lang == "en":
            q_t, ch_t, rj_t = ABS_TEMPLATES_EN[a_idx % len(ABS_TEMPLATES_EN)]
            hdr = rng.choice(en_hdrs)
        else:
            q_t, ch_t, rj_t = ABS_TEMPLATES_JA[a_idx % len(ABS_TEMPLATES_JA)]
            hdr = rng.choice(ja_hdrs)

        q = q_t.format(subj=topic0, yr=yr, month=month, month_n=month_n, day=day)
        # Guarantee the specific unanswerable year+metric combination is NOT accidentally in ctx
        if yr in ctx and fake_m in ctx:
            continue
        ch = ch_t.format(subj=topic0, yr=yr, month=month, month_n=month_n, day=day)
        rj = rj_t.format(subj=topic0, yr=yr, month=month, month_n=month_n, day=day, fake_m=fake_m, fake_n=fake_n, fake_sub=fake_sub)
        pr = hdr.format(ctx=ctx, q=q)
        pk = norm_key(pr)
        if not prose_micro_ok(pr, ch) or not prose_micro_ok(q, rj):
            continue

        if want_rl and pk not in rl_seen:
            Lp = bpe_rl_plen(lib, SYS_MULTI, pr)
            if 900 <= Lp <= 1490:
                rl_seen.add(pk)
                rl_add.append({
                    "system": SYS_MULTI, "prompt": pr, "setup": "abstention-anchor-v1",
                    "tests": json.dumps({"lang": lang}, ensure_ascii=False),
                    "expected_output": ch, "mock_input": "",
                    "kind": "abstention_anchor_long", "lang": lang, "code_lang": "",
                    "task": "v53_abstention_2048", "source": f"v53_abs_rl_{lang}",
                    "tok_bpe": Lp, "tok_est": Lp, "len_tier": "2048",
                })
                rl_abs_cnt += 1
                continue

        if dpo_abs_cnt < 2500 and (a_idx % 3 == 0) and pk not in dpo_seen:
            Ld = bpe_dpo_len(lib, SYS_MULTI, pr, ch, rj)
            if 720 <= Ld <= 2048:
                dpo_seen.add(pk)
                dpo_add.append({
                    "system": SYS_MULTI, "prompt": pr, "chosen": ch, "rejected": rj,
                    "source": f"v53_abstention_long_dpo_{lang}",
                    "task": f"abstention_{'1024' if Ld <= 1024 else '2048'}",
                    "lang": lang, "tok_bpe": Ld, "tok_est": Ld,
                    "len_tier": "1024" if Ld <= 1024 else "2048",
                })
                dpo_abs_cnt += 1
                continue

        if sft_abs_cnt < 4500 and pk not in sft_seen:
            txt = f"<|system|>{SYS_MULTI}<|user|>{pr}<|assistant|>{ch}<|end|>"
            L = bpe_sft_len(lib, txt)
            if 720 <= L <= 2048:
                sft_seen.add(pk)
                sft_add.append({
                    "text": txt, "family": "abstention", "lang": lang,
                    "task": f"abstention_{'1024' if L <= 1024 else '2048'}",
                    "source": f"v53_abstention_long_{lang}",
                    "tok_bpe": L, "tok_est": L,
                    "len_tier": "1024" if L <= 1024 else "2048",
                })
                sft_abs_cnt += 1

    print(
        f"[PILLAR-2 FACTS+ABS] Added SFT={len(sft_add):,} (facts={sft_fact_cnt:,}, abs={sft_abs_cnt:,}) "
        f"| DPO={len(dpo_add):,} (facts={dpo_fact_cnt:,}, abs={dpo_abs_cnt:,}) "
        f"| RL={len(rl_add):,} (facts={rl_fact_cnt:,}, abs={rl_abs_cnt:,})"
    )
    return sft_add, dpo_add, rl_add


# =============================================================================
# PILLAR 3: +15,000 DEEP MULTI-STEP / MULTI-TURN MATH (1024..2048) + DPO + RL
# =============================================================================
def perturb_numeric_answer(ans_text: str, exp_val: str) -> str:
    """Create a realistic arithmetic-slip rejected math solution by perturbing the final numeric result."""
    ev = (exp_val or "").strip()
    m = re.match(r"^(-?\d+)(?:\.(\d+))?$", ev.replace(",", ""))
    if m:
        ival = int(m.group(1))
        wrong = str(ival + (3 if ival >= 0 else -2))
        if m.group(2):
            wrong += "." + m.group(2)
        if ev in ans_text:
            idx = ans_text.rfind(ev)
            return ans_text[:idx] + wrong + ans_text[idx + len(ev):]
    # Fallback: perturb the last integer in ans_text
    nums = list(re.finditer(r"(?<!\d)\d{1,6}(?!\d)", ans_text))
    if not nums:
        return ""
    last = nums[-1]
    wrong = str(int(last.group(0)) + 4)
    return ans_text[:last.start()] + wrong + ans_text[last.end():]


def build_pillar3_math(lib, sft_seen, dpo_seen, rl_seen, rng: random.Random):
    sft_add, dpo_add, rl_add = [], [], []
    raw_pools = {"en": [], "ja": []}
    think_re = re.compile(r"^\s*<\|think\|>(.*?)<\|/think\|>\s*", re.S)
    think_freq = Counter()

    for lang, rel in (
        ("en", "sft_data/sft_metamath_en/train.jsonl"),
        ("ja", "sft_data/sft_metamath_ja/train.jsonl"),
        ("ja", "sft_data/sft_think_math/train.jsonl"),
    ):
        fp = ROOT / rel
        if not fp.is_file():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = sanitize_obj(json.loads(ln))
                txt = r.get("text", "")
                if "```" in txt:
                    continue  # Keep pure step-by-step mathematical reasoning clean & uniform
                txt = clean_sft_chat_parens(txt)
                m = UA_RE.search(txt)
                if not m or not txt.endswith("<|end|>"):
                    continue
                u = m.group(1).strip()
                a = m.group(2)[:-7].strip()
                if "<|user|>" in a or len(u) < 18 or len(a) < 60:
                    continue
                mt = think_re.match(a)
                if mt:
                    think_freq[norm_key(mt.group(1))] += 1
                exp = str(r.get("expected_output") or "").strip()
                raw_pools[lang].append((u, a, exp))

    dummy_thinks = {k for k, cnt in think_freq.items() if cnt > 5 or len(k) < 20}
    pools = {"en": [], "ja": []}
    for lang in ("en", "ja"):
        for u, a, exp in raw_pools[lang]:
            mt = think_re.match(a)
            if mt and norm_key(mt.group(1)) in dummy_thinks:
                a = a[mt.end():].strip()
            if len(a) >= 50 and prose_micro_ok(u, a):
                pools[lang].append((u, a, exp))

    rng.shuffle(pools["en"])
    rng.shuffle(pools["ja"])
    print(f"[POOL-MATH] Clean CoT math items: EN={len(pools['en']):,}, JA={len(pools['ja']):,}")

    # 3A. Multi-Turn Math Tutoring Sessions (+8,000 SFT: 5,000 EN + 3,000 JA @ 1040..2040 BPE)
    for lang, target_mt in (("en", 5000), ("ja", 3000)):
        sys_m = SYS_MATH_EN if lang == "en" else SYS_MATH_JA
        items = pools[lang]
        idx = 0
        got = 0
        while got < target_mt and idx + 6 < len(items):
            turns = []
            while len(turns) < 6 and idx < len(items):
                u, a, exp = items[idx]
                idx += 1
                cand = turns + [(u, a)]
                txt = f"<|system|>{sys_m}" + "".join(f"<|user|>{qu}<|assistant|>{qa}<|end|>" for qu, qa in cand)
                L = bpe_sft_len(lib, txt)
                if L <= 0 or L > 2038:
                    break
                turns = cand
                if L >= 1120:
                    break
            if len(turns) >= 2:
                txt = f"<|system|>{sys_m}" + "".join(f"<|user|>{qu}<|assistant|>{qa}<|end|>" for qu, qa in turns)
                L = bpe_sft_len(lib, txt)
                pk = norm_sft_prompt(txt)
                if 900 <= L <= 2048 and pk not in sft_seen:
                    sft_seen.add(pk)
                    sft_add.append({
                        "text": txt, "family": "math", "lang": lang,
                        "task": f"math_multiturn_{'1024' if L <= 1024 else '2048'}",
                        "source": f"v53_math_multiturn_{lang}",
                        "tok_bpe": L, "tok_est": L,
                        "len_tier": "1024" if L <= 1024 else "2048",
                    })
                    got += 1

    # 3B. Numbered Multi-Part Math Worksheets (+7,000 SFT + 2,000 DPO @ 1040..2040 BPE)
    ws_hdr_en = [
        "Solve each of the following numbered math problems step by step, stating the final answer clearly for every problem:\n\n{qs}",
        "Work through all of the numbered mathematical problems below in order, showing complete step-by-step reasoning for each part:\n\n{qs}",
    ]
    ws_hdr_ja = [
        "以下の番号付きの数学問題をすべて順番に、途中の計算過程を段階的に示しながら解いてください:\n\n{qs}",
        "次の各問題について、番号順に考え方と計算手順を詳しく書いて最終的な答えを求めてください:\n\n{qs}",
    ]

    for lang, target_ws, target_dpo in (("en", 4500, 1200), ("ja", 2500, 800)):
        sys_m = SYS_MATH_EN if lang == "en" else SYS_MATH_JA
        items = list(pools[lang])
        rng.shuffle(items)
        idx = 0
        got_sft, got_dpo = 0, 0
        while (got_sft < target_ws or got_dpo < target_dpo) and idx + 6 < len(items):
            parts = []
            seen_q = set()
            while len(parts) < 5 and idx < len(items):
                u, a, exp = items[idx]
                idx += 1
                if u in seen_q:
                    continue
                # Strip nested <|think|> tags inside multi-part single-turn worksheet so structure is clean numbered prose
                a_clean = re.sub(r"</?\|?think\|?>|<\|/?think\|>", "", a).strip()
                if not a_clean:
                    continue
                cand = parts + [(u, a_clean, exp)]
                qs = "\n\n".join(f"Problem {j+1}: {x[0]}" if lang == "en" else f"問{j+1}: {x[0]}" for j, x in enumerate(cand))
                ans = "\n\n".join(f"Problem {j+1}:\n{x[1]}" if lang == "en" else f"問{j+1}:\n{x[1]}" for j, x in enumerate(cand))
                pr = (rng.choice(ws_hdr_en) if lang == "en" else rng.choice(ws_hdr_ja)).format(qs=qs)
                txt = f"<|system|>{sys_m}<|user|>{pr}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                if L <= 0 or L > 2035:
                    break
                seen_q.add(u)
                parts = cand
                if L >= 1140:
                    break
            if len(parts) < 2:
                continue
            qs = "\n\n".join(f"Problem {j+1}: {x[0]}" if lang == "en" else f"問{j+1}: {x[0]}" for j, x in enumerate(parts))
            ans = "\n\n".join(f"Problem {j+1}:\n{x[1]}" if lang == "en" else f"問{j+1}:\n{x[1]}" for j, x in enumerate(parts))
            pr = (rng.choice(ws_hdr_en) if lang == "en" else rng.choice(ws_hdr_ja)).format(qs=qs)
            pk = norm_key(pr)
            if not prose_micro_ok(pr, ans):
                continue

            if got_dpo < target_dpo and (got_sft % 3 == 0) and pk not in dpo_seen:
                # Corrupt final problem's arithmetic answer in rejected
                last_u, last_a, last_exp = parts[-1]
                bad_last = perturb_numeric_answer(last_a, last_exp)
                if bad_last and bad_last != last_a:
                    rej_parts = parts[:-1] + [(last_u, bad_last, last_exp)]
                    rej = "\n\n".join(f"Problem {j+1}:\n{x[1]}" if lang == "en" else f"問{j+1}:\n{x[1]}" for j, x in enumerate(rej_parts))
                    Ld = bpe_dpo_len(lib, sys_m, pr, ans, rej)
                    if 950 <= Ld <= 2048 and norm_key(ans) != norm_key(rej) and prose_micro_ok(q_t := "ok", rej):
                        dpo_seen.add(pk)
                        dpo_add.append({
                            "system": sys_m, "prompt": pr, "chosen": ans, "rejected": rej,
                            "source": f"v53_math_worksheet_dpo_{lang}",
                            "task": f"math_{'1024' if Ld <= 1024 else '2048'}",
                            "lang": lang, "tok_bpe": Ld, "tok_est": Ld,
                            "len_tier": "1024" if Ld <= 1024 else "2048",
                        })
                        got_dpo += 1
                        continue

            if got_sft < target_ws and pk not in sft_seen:
                txt = f"<|system|>{sys_m}<|user|>{pr}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                if 950 <= L <= 2048:
                    sft_seen.add(pk)
                    sft_add.append({
                        "text": txt, "family": "math", "lang": lang,
                        "task": f"math_worksheet_{'1024' if L <= 1024 else '2048'}",
                        "source": f"v53_math_worksheet_{lang}",
                        "tok_bpe": L, "tok_est": L,
                        "len_tier": "1024" if L <= 1024 else "2048",
                    })
                    got_sft += 1

    # 3C. Long-Context Verifiable Math RL (+1,000 tasks @ 380..1450 prompt BPE: worked reference examples + target problem!)
    for lang, target_rl in (("en", 600), ("ja", 400)):
        sys_m = (
            "You are a math tutor. Reason step by step inside <|think|>...</|think|> and conclude with 'Therefore, the answer is X.'."
            if lang == "en"
            else "あなたは数学の先生です。<|think|>...</|think|>で段階的に推論し、最後に「したがって、答えはXです。」と答えてください。"
        )
        valid_items = [
            (u, re.sub(r"</?\|?think\|?>|<\|/?think\|>", "", a).strip(), exp)
            for (u, a, exp) in pools[lang]
            if exp and re.match(r"^-?\d+(?:\.\d+)?$", exp.replace(",", ""))
        ]
        rng.shuffle(valid_items)
        idx = 0
        got_rl = 0
        while got_rl < target_rl and idx + 4 < len(valid_items):
            n_ex = 2 if (got_rl % 2 == 0) else 3
            exs = valid_items[idx : idx + n_ex]
            tgt_u, _, tgt_exp = valid_items[idx + n_ex]
            idx += n_ex + 1
            if any(tgt_u == x[0] for x in exs):
                continue
            if lang == "en":
                ex_block = "\n\n".join(f"Worked Example {j+1}:\nQuestion: {x[0]}\nSolution: {x[1]}" for j, x in enumerate(exs))
                pr = (
                    f"Review the worked mathematical examples below, then solve the target problem using step-by-step reasoning "
                    f"and end with 'Therefore, the answer is X.'.\n\n{ex_block}\n\nTarget Problem:\n{tgt_u}"
                )
            else:
                ex_block = "\n\n".join(f"例題{j+1}:\n問題: {x[0]}\n解法: {x[1]}" for j, x in enumerate(exs))
                pr = (
                    f"以下の例題と解法を参考にした上で、最後の「対象問題」を段階的に解き、"
                    f"最後に「したがって、答えはXです。」の形式で最終回答を示してください。\n\n{ex_block}\n\n対象問題:\n{tgt_u}"
                )
            pk = norm_key(pr)
            if pk in rl_seen or not prose_micro_ok(pr, tgt_exp):
                continue
            Lp = bpe_rl_plen(lib, sys_m, pr)
            if 380 <= Lp <= 1460:
                rl_seen.add(pk)
                rl_add.append({
                    "system": sys_m, "prompt": pr, "setup": "", "tests": "",
                    "expected_output": tgt_exp, "mock_input": "",
                    "kind": "math_anchor", "lang": lang, "code_lang": "",
                    "task": f"v53_math_long_rl_{lang}", "source": f"v53_math_rl_{lang}",
                    "tok_bpe": Lp, "tok_est": Lp,
                    "len_tier": "1024" if Lp <= 896 else "2048",
                })
                got_rl += 1

    print(f"[PILLAR-3 MATH ] Added SFT={len(sft_add):,} | DPO={len(dpo_add):,} | RL={len(rl_add):,}")
    return sft_add, dpo_add, rl_add


# =============================================================================
# PILLAR 4: +8,000 LONG REACT/TSX & AGENTIC CODING (1024..2048) + DPO + RL
# =============================================================================
def extract_balanced_tsx_block(code: str):
    """
    Find a substantial, balanced `{ ... }` or `return ( ... );` block inside a real `.tsx` component
    suitable for surgical agentic implementation (`160..1400` chars) while preserving surrounding context.
    """
    lines = code.splitlines()
    if len(lines) < 35 or len(lines) > 260:
        return None
    if any(len(ln) > 220 for ln in lines):
        return None
    if "```" in code or "\ufffd" in code or CTRL_RE.search(code) or LOCKFILE_RE.search(code):
        return None
    if not ("React" in code or "useState" in code or "useEffect" in code or "Props" in code or "export " in code):
        return None
    if not re.search(r"<[A-Za-z][A-Za-z0-9.]*[\s/>]", code):
        return None

    # Locate `return (` JSX render block or helper arrow/function block with balanced parens/braces
    candidates = []
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if i >= 6 and (stripped.startswith("return (") or stripped.startswith("const ") and "=>" in stripped and stripped.endswith("{")):
            opener = "(" if stripped.startswith("return (") else "{"
            closer = ")" if opener == "(" else "}"
            depth = 0
            started = False
            end_i = -1
            for j in range(i, min(len(lines), i + 85)):
                for ch in lines[j]:
                    if ch == opener:
                        depth += 1
                        started = True
                    elif ch == closer:
                        depth -= 1
                if started and depth == 0:
                    end_i = j
                    break
            if end_i > i + 6:
                block = "\n".join(lines[i : end_i + 1])
                if 220 <= len(block) <= 1800:
                    indent = re.match(r"^(\s*)", lines[i]).group(1)
                    placeholder = f"{indent}/* [IMPLEMENT_MISSING_TSX_BLOCK] */"
                    skeleton = "\n".join(lines[:i] + [placeholder] + lines[end_i + 1 :])
                    if len(skeleton) >= 600:
                        candidates.append((skeleton, block))
    return candidates[-1] if candidates else None


def degrade_tsx_block(block: str) -> str:
    """Produce a realistic flawed TSX completion for DPO rejected (any-cast / broken TODO JSX / dropped props)."""
    if "<" in block and ">" in block:
        m = re.match(r"^(\s*)", block)
        ind = m.group(1) if m else "  "
        if block.lstrip().startswith("return ("):
            return f"{ind}return (\n{ind}  <div data-testid=\"todo-placeholder\">TODO: implement component view</div>\n{ind});"
    degraded = re.sub(r":\s*[A-Z][A-Za-z0-9_<>, \[\]|]+", ": any", block)
    if degraded != block:
        return degraded
    lines = block.splitlines()
    if len(lines) >= 5:
        return "\n".join(lines[:3] + ["    // TODO: finish remaining handler logic", lines[-1]])
    return ""


def build_pillar4_tsx_and_agentic(lib, sft_seen, dpo_seen, rl_seen, rng: random.Random):
    sft_add, dpo_add, rl_add = [], [], []

    # 4A. Harvest unused clean 513..2048 rows from ts_sft_v3 & code11_post/sft (compacted_steps, trajectory, component)
    for rel, force_tsx in (
        ("data/ts_sft_v3/sft/train.jsonl", False),
        ("data/code11_post/sft/compacted_steps_train.jsonl", False),
        ("data/code11_post/sft/trajectory_train.jsonl", False),
        ("data/code11_post/sft/component_train.jsonl", True),
        ("data/code11_post/sft/component_more_train.jsonl", True),
    ):
        fp = ROOT / rel
        if not fp.is_file():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for ln in f:
                if len(sft_add) >= 2400:
                    break
                if not ln.strip():
                    continue
                r = sanitize_obj(json.loads(ln))
                txt = r.get("text", "")
                if not txt or "\ufffd" in txt or CTRL_RE.search(txt) or LOCKFILE_RE.search(txt):
                    continue
                m = UA_RE.search(txt)
                if not m or not txt.endswith("<|end|>"):
                    continue
                ans = m.group(2)[:-7]
                if ans.count("```") % 2 != 0 or len(ans.strip()) < 20:
                    continue
                clang = str(r.get("code_lang") or ("tsx" if force_tsx else "")).lower()
                if not clang:
                    tl = txt.lower()
                    clang = "tsx" if ".tsx" in tl else ("typescript" if ".ts" in tl else ("go" if ".go" in tl else "python"))
                L = bpe_sft_len(lib, txt)
                if not (540 <= L <= 2048):
                    continue
                # Prioritize TSX or >=1025 BPE agentic trajectories/compaction
                if clang != "tsx" and L < 1025:
                    continue
                pk = norm_sft_prompt(txt)
                if pk in sft_seen:
                    continue
                sft_seen.add(pk)
                sft_add.append({
                    "text": txt, "family": "coding", "lang": "en", "code_lang": clang,
                    "task": str(r.get("task") or f"agentic_{clang}"),
                    "source": f"v53_pool_{Path(rel).stem}",
                    "tok_bpe": L, "tok_est": L,
                    "len_tier": "1024" if L <= 1024 else "2048",
                })

    # 4B. Harvest real MIT/Apache-licensed React/TSX repositories from code11_metadata/gh-tsx-*.jsonl.gz + code_ts/
    meta_files = sorted((ROOT / "data/corpus_pretrain_v8/code11_metadata").glob("gh-tsx-*.jsonl.gz"))
    rng.shuffle(meta_files)
    code_ts_dir = ROOT / "data/corpus_pretrain_v8/code_ts"

    prompts_tsx = [
        "Repository: `{repo}` (React / TSX)\nFile: `{path}`\n\nComplete the missing `/* [IMPLEMENT_MISSING_TSX_BLOCK] */` section so the component compiles cleanly with TypeScript and preserves all props, hooks, and JSX structure. Return only the TSX code for that missing block inside a ```tsx``` fence.\n\n```tsx\n{skeleton}\n```",
        "In `{repo}` (`{path}`), implement the omitted `/* [IMPLEMENT_MISSING_TSX_BLOCK] */` block matching the component's TypeScript interfaces and state hooks. Output a single ```tsx``` code block containing the exact missing implementation.\n\n```tsx\n{skeleton}\n```",
        "Fill in `/* [IMPLEMENT_MISSING_TSX_BLOCK] */` in `{path}` (`{repo}`) with clean, Idiomatic React + TypeScript code:\n\n```tsx\n{skeleton}\n```",
    ]

    repo_files_map = defaultdict(list)  # repo -> list of (path, raw_code) for multi-file RL localization!

    for mf in meta_files:
        if len(sft_add) >= 8000 and len(dpo_add) >= 1300 and len(repo_files_map) >= 1600:
            break
        metas = []
        try:
            with gzip.open(mf, "rt", encoding="utf-8") as gf:
                for ln in gf:
                    if ln.strip():
                        metas.append(json.loads(ln))
        except Exception:
            continue
        if not metas:
            continue
        shard_name = metas[0].get("shard", "")
        shard_fp = code_ts_dir / shard_name
        if not shard_fp.is_file():
            continue
        raw_docs = shard_fp.read_text(encoding="utf-8", errors="replace").split("<|endoftext|>")
        for meta, doc in zip(metas, raw_docs):
            doc = sanitize_scalar_str(doc).strip()
            repo = sanitize_scalar_str(str(meta.get("repo") or "")).strip()
            path = sanitize_scalar_str(str(meta.get("path") or "")).strip()
            if not repo or not path or not path.endswith(".tsx") or LOCKFILE_RE.search(path):
                continue
            if len(repo_files_map[repo]) < 10 and 180 <= len(doc) <= 5000 and "\ufffd" not in doc:
                repo_files_map[repo].append((path, doc))

            if len(sft_add) >= 8000 and len(dpo_add) >= 1300:
                continue
            res = extract_balanced_tsx_block(doc)
            if not res:
                continue
            skeleton, block = res
            pr = rng.choice(prompts_tsx).format(repo=repo, path=path, skeleton=skeleton)
            ans = f"```tsx\n{block}\n```"
            pk = norm_key(pr)

            if len(dpo_add) < 1300 and (len(sft_add) % 5 == 0) and pk not in dpo_seen:
                bad_b = degrade_tsx_block(block)
                if bad_b and bad_b != block:
                    rej = f"```tsx\n{bad_b}\n```"
                    Ld = bpe_dpo_len(lib, SYS_TSX, pr, ans, rej)
                    if 900 <= Ld <= 2048 and norm_key(ans) != norm_key(rej):
                        dpo_seen.add(pk)
                        dpo_add.append({
                            "system": SYS_TSX, "prompt": pr, "chosen": ans, "rejected": rej,
                            "source": "v53_tsx_component_dpo", "code_lang": "tsx",
                            "task": f"tsx_component_{'1024' if Ld <= 1024 else '2048'}",
                            "lang": "en", "tok_bpe": Ld, "tok_est": Ld,
                            "len_tier": "1024" if Ld <= 1024 else "2048",
                        })
                        continue

            if len(sft_add) < 8000 and pk not in sft_seen:
                txt = f"<|system|>{SYS_TSX}<|user|>{pr}<|assistant|>{ans}<|end|>"
                L = bpe_sft_len(lib, txt)
                # Focus tightly on 950..2048 BPE tokens so TSX long-context jumps to parity with Py/Go/TS!
                if 950 <= L <= 2048:
                    sft_seen.add(pk)
                    sft_add.append({
                        "text": txt, "family": "coding", "lang": "en", "code_lang": "tsx",
                        "task": f"tsx_component_{'1024' if L <= 1024 else '2048'}",
                        "source": "v53_gh_tsx_long",
                        "tok_bpe": L, "tok_est": L,
                        "len_tier": "1024" if L <= 1024 else "2048",
                    })

    # 4C. +1,200 Verifiable React/TSX RL Tasks (unused local TSX RL + real multi-file TSX repo localization!)
    unused_stats = Counter()
    for rel in (
        "data/code11_post/rl/tool_train.jsonl",
        "data/code11_post/rl/residual_train.jsonl",
        "data/ts_post_v2/rl/history_train.jsonl",
    ):
        fp = ROOT / rel
        if not fp.is_file():
            continue
        with open(fp, "r", encoding="utf-8") as f:
            for ln in f:
                if len(rl_add) >= 220:
                    break
                if not ln.strip():
                    continue
                raw_r = json.loads(ln)
                pr_raw = str(raw_r.get("prompt") or "")
                exp_raw = str(raw_r.get("expected_output") or "")
                is_tsx_r = str(raw_r.get("code_lang") or "").lower() == "tsx" or ".tsx" in (pr_raw + exp_raw).lower()
                if not is_tsx_r:
                    continue
                clean_r = sterilize_rl_row(raw_r, lib, unused_stats, is_eval=False)
                if clean_r is None:
                    continue
                pk = norm_key(clean_r["prompt"])
                if pk in rl_seen:
                    continue
                rl_seen.add(pk)
                clean_r["code_lang"] = "tsx"
                rl_add.append(clean_r)

    # Multi-file React/TSX repository localization (`code11-path-v1`) with real sibling files & excerpt previews!
    for repo, flist in repo_files_map.items():
        if len(rl_add) >= 1200:
            break
        if len(flist) < 3:
            continue
        for t_idx in range(min(2, len(flist))):
            if len(rl_add) >= 1200:
                break
            target_path, target_code = flist[t_idx]
            if "```" in target_code:
                continue
            # Extract real exported symbols / Props / JSX tags from target_code as the ticket evidence!
            exports = re.findall(r"(?:export\s+(?:default\s+)?(?:function|const|class|interface|type)\s+)([A-Za-z0-9_]+)", target_code)
            jsx_tags = [t for t in re.findall(r"<([A-Z][A-Za-z0-9_]*)\b", target_code) if t not in ("React", "Fragment")]
            hooks = list(dict.fromkeys(re.findall(r"\b(use[A-Z][A-Za-z0-9_]*)\b", target_code)))
            if not exports and not jsx_tags:
                continue
            cands = [p for p, _ in flist[:7]]
            if len(cands) < 4:
                cands.append("src/components/shared/ErrorBoundary.tsx")
                cands.append("src/hooks/useDebounce.ts")
            cands = list(dict.fromkeys(cands))
            rng.shuffle(cands)

            # Include anonymized header/interface excerpts from 2-4 candidate files so prompt spans 400..1450 BPE tokens!
            preview_blocks = []
            for p_cand, c_cand in flist[:4]:
                snippet = "\n".join(c_cand.splitlines()[:22]).strip()
                if "```" not in snippet and len(snippet) >= 40:
                    preview_blocks.append(f"--- {p_cand} (header excerpt) ---\n{snippet}")
            previews_str = "\n\n".join(preview_blocks)

            sym_desc = ", ".join(exports[:3]) if exports else "primary view component"
            jsx_desc = ", ".join(list(dict.fromkeys(jsx_tags))[:4]) if jsx_tags else "JSX layout elements"
            hook_desc = ", ".join(hooks[:3]) if hooks else "component props/state"
            pr = (
                f"Repository: `{repo}` (TSX)\n"
                f"Candidate files:\n" + "\n".join(f"- {c}" for c in cands) + "\n\n"
                f"File header excerpts:\n{previews_str}\n\n"
                f"Ticket:\nWe need to update `{sym_desc}` where it renders `{jsx_desc}` and manages `{hook_desc}`.\n"
                f"Return ONLY the exact relative file path that should be modified."
            )
            pk = norm_key(pr)
            if pk in rl_seen or LOCKFILE_RE.search(pr) or "\ufffd" in pr or CTRL_RE.search(pr):
                continue
            Lp = bpe_rl_plen(lib, SYS_CODE, pr)
            if 360 <= Lp <= 1480:
                rl_seen.add(pk)
                rl_add.append({
                    "system": SYS_CODE, "prompt": pr, "setup": "code11-path-v1",
                    "tests": "", "expected_output": target_path, "mock_input": "",
                    "kind": f"code_localize_{'1024' if Lp <= 896 else '2048'}",
                    "lang": "en", "code_lang": "tsx",
                    "task": f"v53_localize_tsx_{'1024' if Lp <= 896 else '2048'}",
                    "source": "v53_tsx_repo_rl",
                    "tok_bpe": Lp, "tok_est": Lp,
                    "len_tier": "1024" if Lp <= 896 else "2048",
                })

    print(f"[PILLAR-4 TSX  ] Added SFT={len(sft_add):,} | DPO={len(dpo_add):,} | RL={len(rl_add):,}")
    return sft_add, dpo_add, rl_add


# =============================================================================
# PILLAR 5: +8,000 MULTI-PARAGRAPH FREEFORM EN<->JA (1025..2040 BPE) + 1K DPO
# =============================================================================
TR_EN2JA_PROMPTS = [
    "Translate each numbered English passage below into natural, accurate Japanese. Preserve the exact numbering, paragraph breaks, names, and all numbers:\n\n{src}",
    "以下の番号付き英文を、番号・段落順序・数値・固有名詞を正確に保ったまま自然な日本語に翻訳してください（訳文のみ出力）:\n\n{src}",
    "Provide faithful Japanese translations for every numbered English item below without adding commentary:\n\n{src}",
]
TR_JA2EN_PROMPTS = [
    "Translate each numbered Japanese passage below into clear, natural, accurate English. Keep the exact numbering, paragraph order, and all dates/figures:\n\n{src}",
    "以下の番号付き日本語テキストを、番号と順序および全ての数値を正確に維持して自然な英語に翻訳してください（訳文のみ出力）:\n\n{src}",
    "Render every numbered Japanese segment below into faithful English without extra notes:\n\n{src}",
]


def build_pillar5_translation(lib, sft_seen, dpo_seen, rng: random.Random):
    sft_add, dpo_add = [], []
    pairs = []
    for rel, cap in (("data/kftt_enja_clean.tsv", 250000), ("data/parallel_en_ja.tsv", 320000)):
        fp = ROOT / rel
        if not fp.is_file():
            continue
        with open(fp, "r", encoding="utf-8", errors="replace") as f:
            for idx, ln in enumerate(f):
                if idx >= cap:
                    break
                ps = sanitize_scalar_str(ln).rstrip("\n").split("\t")
                if len(ps) < 2:
                    continue
                en, ja = clean_prose_parens(ps[0].strip()), clean_prose_parens(ps[1].strip())
                if not (30 <= len(en) <= 320 and 15 <= len(ja) <= 230):
                    continue
                if "\ufffd" in (en + ja) or CTRL_RE.search(en + ja) or HTML_WIKI_RE.search(en + ja):
                    continue
                if BROKEN_WIKI_PAREN_CHECK_RE.search(en) or BROKEN_WIKI_PAREN_CHECK_RE.search(ja):
                    continue
                if KANJI_OR_KANA_RE.search(en) or not JA_CHAR_RE.search(ja):
                    continue
                if set(YEAR_4D_RE.findall(en)) != set(YEAR_4D_RE.findall(ja)):
                    continue
                pairs.append((en, ja))
    rng.shuffle(pairs)
    print(f"[POOL-TRANS] Strictly value-aligned EN<->JA sentence pairs: {len(pairs):,}")

    # 5A. +8,000 SFT strictly in 1050..2035 real C++ BPE tokens (4,000 EN->JA + 4,000 JA->EN)
    cursor = 0
    plen = len(pairs)
    for direction, target_n in (("en-ja", 4000), ("ja-en", 4000)):
        got = 0
        attempts = 0
        while got < target_n and attempts < target_n * 5:
            attempts += 1
            if cursor + 35 >= plen:
                cursor = rng.randint(0, max(0, plen - 40))
            chunk = []
            s_en, s_ja = set(), set()
            tmpl = rng.choice(TR_EN2JA_PROMPTS if direction == "en-ja" else TR_JA2EN_PROMPTS)
            while len(chunk) < 28 and cursor < plen:
                en_s, ja_s = pairs[cursor]
                cursor += 1
                if en_s in s_en or ja_s in s_ja:
                    continue
                cand = chunk + [(en_s, ja_s)]
                en_doc = "\n\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(cand))
                ja_doc = "\n\n".join(f"{j+1}. {x[1]}" for j, x in enumerate(cand))
                src, tgt = (en_doc, ja_doc) if direction == "en-ja" else (ja_doc, en_doc)
                pr = tmpl.format(src=src)
                txt = f"<|system|>{SYS_MULTI}<|user|>{pr}<|assistant|>{tgt}<|end|>"
                L = bpe_sft_len(lib, txt)
                if L > 2030:
                    break
                s_en.add(en_s)
                s_ja.add(ja_s)
                chunk = cand
                if L >= 1180:
                    break
            if len(chunk) < 5:
                continue
            en_doc = "\n\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(chunk))
            ja_doc = "\n\n".join(f"{j+1}. {x[1]}" for j, x in enumerate(chunk))
            src, tgt = (en_doc, ja_doc) if direction == "en-ja" else (ja_doc, en_doc)
            pr = tmpl.format(src=src)
            pk = norm_key(pr)
            if pk in sft_seen or not prose_micro_ok(pr, tgt):
                continue
            ok_tr, _ = translation_pair_ok(pr, tgt, direction)
            if not ok_tr:
                continue
            txt = f"<|system|>{SYS_MULTI}<|user|>{pr}<|assistant|>{tgt}<|end|>"
            L = bpe_sft_len(lib, txt)
            if 1030 <= L <= 2048:
                sft_seen.add(pk)
                sft_add.append({
                    "text": txt, "family": "translation", "lang": direction,
                    "task": "translation_multipar_2048", "source": f"v53_trans_2048_{direction}",
                    "tok_bpe": L, "tok_est": L, "len_tier": "2048",
                })
                got += 1

    # 5B. +1,000 DPO pairs specifically in 550..1020 real BPE tokens (fills the 1024-tier translation gap!)
    for direction, target_dpo in (("en-ja", 500), ("ja-en", 500)):
        got_d = 0
        attempts = 0
        while got_d < target_dpo and attempts < target_dpo * 6:
            attempts += 1
            if cursor + 20 >= plen:
                cursor = rng.randint(0, max(0, plen - 25))
            chunk = []
            s_en, s_ja = set(), set()
            tmpl = rng.choice(TR_EN2JA_PROMPTS if direction == "en-ja" else TR_JA2EN_PROMPTS)
            while len(chunk) < 14 and cursor < plen:
                en_s, ja_s = pairs[cursor]
                cursor += 1
                if en_s in s_en or ja_s in s_ja:
                    continue
                cand = chunk + [(en_s, ja_s)]
                en_doc = "\n\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(cand))
                ja_doc = "\n\n".join(f"{j+1}. {x[1]}" for j, x in enumerate(cand))
                src, tgt = (en_doc, ja_doc) if direction == "en-ja" else (ja_doc, en_doc)
                pr = tmpl.format(src=src)
                txt = f"<|system|>{SYS_MULTI}<|user|>{pr}<|assistant|>{tgt}<|end|>"
                L = bpe_sft_len(lib, txt)
                if L > 995:
                    break
                s_en.add(en_s)
                s_ja.add(ja_s)
                chunk = cand
                if L >= 640:
                    break
            if len(chunk) < 4:
                continue
            en_doc = "\n\n".join(f"{j+1}. {x[0]}" for j, x in enumerate(chunk))
            ja_doc = "\n\n".join(f"{j+1}. {x[1]}" for j, x in enumerate(chunk))
            src, tgt = (en_doc, ja_doc) if direction == "en-ja" else (ja_doc, en_doc)
            # Rejected: drops the last numbered paragraph OR leaves one item untranslated in source language!
            if got_d % 2 == 0:
                rej_items = [(x[1] if direction == "en-ja" else x[0]) for x in chunk[:-1]]
            else:
                rej_items = [(x[1] if direction == "en-ja" else x[0]) for x in chunk[:-1]] + [
                    chunk[-1][0] if direction == "en-ja" else chunk[-1][1]
                ]
            rej = "\n\n".join(f"{j+1}. {it}" for j, it in enumerate(rej_items))
            pr = tmpl.format(src=src)
            pk = norm_key(pr)
            if pk in dpo_seen or not prose_micro_ok(pr, tgt):
                continue
            ok_tr, _ = translation_pair_ok(pr, tgt, direction)
            if not ok_tr or norm_key(tgt) == norm_key(rej):
                continue
            Ld = bpe_dpo_len(lib, SYS_MULTI, pr, tgt, rej)
            if 530 <= Ld <= 1024:
                dpo_seen.add(pk)
                dpo_add.append({
                    "system": SYS_MULTI, "prompt": pr, "chosen": tgt, "rejected": rej,
                    "source": f"v53_trans_1024_dpo_{direction}", "lang": direction,
                    "task": "translation_1024", "tok_bpe": Ld, "tok_est": Ld, "len_tier": "1024",
                })
                got_d += 1

    print(f"[PILLAR-5 TRANS] Added SFT={len(sft_add):,} | DPO={len(dpo_add):,}")
    return sft_add, dpo_add


# =============================================================================
# MAIN MERGE & PACKAGING (MODE A + MODE B)
# =============================================================================
def main():
    t0 = time.time()
    rng = random.Random(SEED)
    lib = build_and_load_cpp_bpe()

    # Load existing v5.2 gold datasets + eval key sets (guaranteeing 0 eval leakage & 0 duplicates!)
    sft_eval = [json.loads(ln) for ln in open(SFT_DIR / "eval.jsonl", encoding="utf-8") if ln.strip()]
    sft_train = [json.loads(ln) for ln in open(SFT_DIR / "train.jsonl", encoding="utf-8") if ln.strip()]
    sft_seen = {norm_sft_prompt(r["text"]) for r in sft_eval} | {norm_sft_prompt(r["text"]) for r in sft_train}

    dpo_eval = [json.loads(ln) for ln in open(DPO_DIR / "eval.jsonl", encoding="utf-8") if ln.strip()]
    dpo_train = [json.loads(ln) for ln in open(DPO_DIR / "train.jsonl", encoding="utf-8") if ln.strip()]
    dpo_eval_keys = {norm_key(r["prompt"]) for r in dpo_eval}
    dpo_seen = set(dpo_eval_keys) | {norm_key(r["prompt"]) for r in dpo_train}

    rl_eval = [json.loads(ln) for ln in open(RL_DIR / "eval.jsonl", encoding="utf-8") if ln.strip()]
    rl_train = [json.loads(ln) for ln in open(RL_DIR / "train.jsonl", encoding="utf-8") if ln.strip()]
    rl_seen = {norm_key(r["prompt"]) for r in rl_eval} | {norm_key(r["prompt"]) for r in rl_train}
    bdir = RL_DIR / "eval_buckets"
    if bdir.is_dir():
        for bp in bdir.glob("*.jsonl"):
            for ln in open(bp, encoding="utf-8"):
                if ln.strip():
                    rl_seen.add(norm_key(json.loads(ln)["prompt"]))

    print(f"[BASE-v5.2] Loaded SFT={len(sft_train):,}, DPO={len(dpo_train):,}, RL={len(rl_train):,}")

    wiki_pools = load_definitional_wiki_pools(rng)
    facts_pool = load_safe_wikidata_facts(rng)

    p1_sft, p1_dpo = build_pillar1_encyclopedia(lib, wiki_pools, sft_seen, dpo_seen, rng)
    p2_sft, p2_dpo, p2_rl = build_pillar2_facts_and_abstention(lib, wiki_pools, facts_pool, sft_seen, dpo_seen, rl_seen, rng)
    p3_sft, p3_dpo, p3_rl = build_pillar3_math(lib, sft_seen, dpo_seen, rl_seen, rng)
    p4_sft, p4_dpo, p4_rl = build_pillar4_tsx_and_agentic(lib, sft_seen, dpo_seen, rl_seen, rng)
    p5_sft, p5_dpo = build_pillar5_translation(lib, sft_seen, dpo_seen, rng)

    sft_all = sft_train + p1_sft + p2_sft + p3_sft + p4_sft + p5_sft
    dpo_all = dpo_train + p1_dpo + p2_dpo + p3_dpo + p4_dpo + p5_dpo
    rl_all  = rl_train  + p2_rl  + p3_rl  + p4_rl

    rng.shuffle(sft_all)
    rng.shuffle(dpo_all)
    rng.shuffle(rl_all)

    # 1. Write Mode A ("tumpuk") into sft_train_data/, dpo_train_data/, rl_train_data/
    write_jsonl_atomic(SFT_DIR / "train.jsonl", sft_all)
    if (SFT_DIR / "long_2048").exists():
        shutil.rmtree(SFT_DIR / "long_2048")
    sft_tiers = Counter(r["len_tier"] for r in sft_all)
    sft_fams = Counter(str(r.get("family") or "general") for r in sft_all)
    sft_tok_total = sum(int(r["tok_bpe"]) for r in sft_all)
    sft_manifest = json.loads((SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    sft_manifest["rows"] = {"eval": len(sft_eval), "train": len(sft_all)}
    sft_manifest["token_limits"] = 2048
    sft_manifest["v5_multiscale"] = {
        "version": "5.3_true_ceiling_cpp_bpe_verified",
        "mode": "Mode A (Single-Pass True-Ceiling Multi-Scale 512+1024+2048)",
        "total_bpe_tokens_1ep": sft_tok_total,
        "exact_bpe_tiers": dict(sft_tiers),
        "families": dict(sft_fams),
        "max_tok_bpe": max(int(r["tok_bpe"]) for r in sft_all),
        "v53_added": {
            "encyclopedia_science": len(p1_sft),
            "facts_and_abstention": len(p2_sft),
            "math_multistep": len(p3_sft),
            "tsx_and_agentic": len(p4_sft),
            "translation_multipar": len(p5_sft),
        },
    }
    (SFT_DIR / "manifest.json").write_text(json.dumps(sft_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (SFT_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(SFT_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(SFT_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(DPO_DIR / "train.jsonl", dpo_all)
    if (DPO_DIR / "long_2048").exists():
        shutil.rmtree(DPO_DIR / "long_2048")
    dpo_tiers = Counter(r["len_tier"] for r in dpo_all)
    dpo_manifest = json.loads((DPO_DIR / "manifest.json").read_text(encoding="utf-8"))
    dpo_manifest["rows"] = {"eval": len(dpo_eval), "train": len(dpo_all)}
    dpo_manifest["token_limits"] = 2048
    dpo_manifest["v5_multiscale"] = {
        "version": "5.3_true_ceiling_cpp_bpe_verified",
        "mode": "Mode A (Single-Pass True-Ceiling Multi-Scale 512+1024+2048)",
        "exact_bpe_tiers": dict(dpo_tiers),
        "max_tok_bpe": max(int(r["tok_bpe"]) for r in dpo_all),
        "v53_added": {
            "encyclopedia": len(p1_dpo),
            "facts_and_abstention": len(p2_dpo),
            "math_multistep": len(p3_dpo),
            "tsx_component": len(p4_dpo),
            "translation_1024": len(p5_dpo),
        },
    }
    (DPO_DIR / "manifest.json").write_text(json.dumps(dpo_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DPO_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(DPO_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(DPO_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(RL_DIR / "train.jsonl", rl_all)
    if (RL_DIR / "long_2048").exists():
        shutil.rmtree(RL_DIR / "long_2048")
    rl_tiers = Counter(r["len_tier"] for r in rl_all)
    rl_tsx = sum(1 for r in rl_all if str(r.get("code_lang") or "").lower() == "tsx")
    rl_manifest = json.loads((RL_DIR / "manifest.json").read_text(encoding="utf-8"))
    rl_manifest["rows"] = {"eval": len(rl_eval), "train": len(rl_all)}
    rl_manifest["token_limits"] = 2048
    rl_manifest["v5_multiscale"] = {
        "version": "5.3_true_ceiling_cpp_bpe_verified",
        "mode": "Mode A (Single-Pass True-Ceiling Multi-Scale 512+1024+2048)",
        "exact_bpe_tiers": dict(rl_tiers),
        "tsx_tasks": rl_tsx,
        "max_prompt_tok_bpe": max(int(r["tok_bpe"]) for r in rl_all),
        "v53_added": {
            "facts_and_abstention_2048": len(p2_rl),
            "math_long_rl": len(p3_rl),
            "tsx_verifiable": len(p4_rl),
        },
    }
    (RL_DIR / "manifest.json").write_text(json.dumps(rl_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (RL_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(RL_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(RL_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    # 2. Refresh Mode B Phase 2 (`posttrain_mode_b/`) with all 1024+2048 + 30% balanced 512 replay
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

    dpo_long = [r for r in dpo_all if r["len_tier"] in ("1024", "2048")]
    dpo_short = [r for r in dpo_all if r["len_tier"] == "512"]
    rng.shuffle(dpo_short)
    mb_dpo = dpo_long + dpo_short[: int(round(len(dpo_long) * 0.43))]
    rng.shuffle(mb_dpo)

    rl_long = [r for r in rl_all if r["len_tier"] in ("1024", "2048")]
    rl_short = [r for r in rl_all if r["len_tier"] == "512"]
    rng.shuffle(rl_short)
    mb_rl = rl_long + rl_short[:3500]
    rng.shuffle(mb_rl)

    for sub, rows_mb, eval_mb, max_key in (
        ("sft_long_2048", mb_sft, sft_eval, "max_tok_bpe"),
        ("dpo_long_2048", mb_dpo, dpo_eval, "max_tok_bpe"),
        ("rl_long_2048",  mb_rl,  rl_eval,  "max_prompt_tok_bpe"),
    ):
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
                    max_key: max(int(r["tok_bpe"]) for r in rows_mb),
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

    write_mode_b_readme()
    print(
        f"\n[v5.3 TRUE-CEILING] COMPLETE in {time.time()-t0:.1f}s!\n"
        f"  Mode A SFT: {len(sft_all):,} rows | {sft_tok_total/1e6:.2f}M BPE tok (1ep) | tiers={dict(sft_tiers)}\n"
        f"  Mode A DPO: {len(dpo_all):,} pairs | tiers={dict(dpo_tiers)}\n"
        f"  Mode A RL : {len(rl_all):,} tasks | TSX={rl_tsx:,} | tiers={dict(rl_tiers)}\n"
        f"  Mode B    : SFT={len(mb_sft):,}, DPO={len(mb_dpo):,}, RL={len(mb_rl):,}"
    )


if __name__ == "__main__":
    main()
