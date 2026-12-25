#!/usr/bin/env python3
r"""
build_honorific_universal_v6.py — Universal Honorific (EN & JA) Cross-Domain + Free-Form Prompt Builder (v6.0).

Implements the approved masterplan (`honorific_en_ja_plan.md`):
  1. Full Honorific Matrix (6 JA levels: 普通体, 丁寧語, 丁重語, 尊敬語, 謙譲語, 書簡/クッション敬語 × 5 EN levels:
     Casual, Neutral, Polite, Formal Business, Diplomatic/Titles).
  2. 8-Family Wild / Free-Form / Shorthand Translation Prompt Engine ("to japanese : ...",
     "english please ケーキを食べたいです", postfix tags, chat slang, ID+EN+JA mixed cues, register short tags,
     light-typo cues with pristine output, and seq=2048 multi-paragraph minimal-cue documents).
  3. Cross-Domain Generalization across 5 domains:
     - Translation EN<->JA (real-mined from 1.96M `parallel_en_ja.tsv` & `kftt_enja_clean.tsv` + Bunkacho matrix)
     - Factual QA & Encyclopedia in Honorific Register (mined from holdout-free Wikidata facts, closing 0.00% gap)
     - Dignified Honorific Abstention (EN & JA, 100% compatible with `verify_abstention_anchor`)
     - Honorific Step-by-Step Math Explanations (from holdout-free `gsm8k/train.jsonl`, preserving exact anchor)
     - Honorific Coding Consultation & PR Review (TypeScript, TSX, Go, Python with balanced code fences)
     - JA Keigo Shifting, 2/3-Party Uchi-Soto (with concise `<|think|>` on 3-party), 誤用訂正, & Long Business Emails.
  4. Injects cleanly (idempotently replacing any prior `v6_honorific_*` rows if re-run):
     - SFT: +18,000 train / +600 eval
     - DPO: +5,000 train  / +200 eval (length-balanced, median ratio ~1.00)
     - RL : +1,200 train  / +120 eval (+ dedicated `rl_train_data/eval_buckets/eval_honorific.jsonl`)
  5. Enforces 100% native C++ `bpe_v9.bin` token bounds, 0 cross-stage eval/holdout leaks, 0 niju-keigo in targets,
     and 100% RL verifier self-consistency (`>= 0.95`). Refreshes Mode A, Mode B, manifests, and SHA256SUMS.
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
    BROKEN_WIKI_PAREN_CHECK_RE,
    CHAR_REP_RE,
    DPO_DIR,
    HTML_WIKI_RE,
    JA_CHAR_RE,
    KANJI_OR_KANA_RE,
    LOCKFILE_RE,
    MODE_B_DIR,
    RL_DIR,
    SFT_DIR,
    YEAR_4D_RE,
    build_and_load_cpp_bpe,
    clean_prose_parens,
    norm_key,
    norm_sft_prompt,
    sanitize_scalar_str,
    sha256_file,
    write_jsonl_atomic,
)
from posttrain_v5_zero_defect_seal import (
    AI_IDENTITY_LEAK_RE,
    PLACEHOLDER_LEAK_RE,
    trans_micro_strict_ok,
)

V6_TAG = "v6_honorific"

SYS_EN_DEFAULT = "You are a helpful, accurate, and courteous multilingual assistant."
SYS_EN_EXEC = "You are a professional executive and multilingual assistant skilled in formal, diplomatic, and honorific communication."
SYS_JA_DEFAULT = "あなたは正確で礼儀正しい多言語AIアシスタントです。文脈や相手に応じた適切な敬語・表現で回答します。"
SYS_JA_EXEC = "あなたはビジネス敬語（尊敬語・謙譲語・丁寧語）と日英翻訳に精通したプロフェッショナルなAIアシスタントです。"
SYS_CODE_JA = "あなたはTypeScript・TSX・Go・Pythonに精通したシニアソフトウェアエンジニアです。丁寧かつ正確なビジネス敬語でコードレビューと修正案を提示します。"
SYS_CODE_EN = "You are a senior software engineer specializing in TypeScript, TSX, Go, and Python. Communicate in a courteous, formal professional register."


# ─────────────────────────────────────────────────────────────────────────────
# 1. Holdout & Protected Eval Shield
# ─────────────────────────────────────────────────────────────────────────────
def load_protected_sets():
    """Collect every eval/benchmark prompt key + holdout entity/sentence so train leak == 0."""
    eval_keys = set()
    holdout_qids = set()
    holdout_entities = set()
    holdout_texts = set()

    def _read_existing_non_v6(path: Path, is_sft: bool = False):
        rows = []
        if not path.is_file():
            return rows
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            src_tag = str(r.get("source") or r.get("task") or r.get("kind") or "")
            if V6_TAG in src_tag:
                continue
            if is_sft and LOCKFILE_RE.search(r.get("text", "")) and "diff --git " in r.get("text", ""):
                continue
            rows.append(r)
            pk = norm_sft_prompt(r["text"]) if is_sft else norm_key(r.get("prompt", ""))
            if pk:
                eval_keys.add(pk)
        return rows

    base_sft_eval = _read_existing_non_v6(SFT_DIR / "eval.jsonl", is_sft=True)
    base_dpo_eval = _read_existing_non_v6(DPO_DIR / "eval.jsonl", is_sft=False)
    base_rl_eval = _read_existing_non_v6(RL_DIR / "eval.jsonl", is_sft=False)

    for bp in sorted((RL_DIR / "eval_buckets").glob("*.jsonl")):
        if bp.name == "eval_honorific.jsonl":
            continue
        _read_existing_non_v6(bp, is_sft=False)

    for bp in sorted((RL_DIR / "benchmark").glob("*.jsonl")):
        for ln in open(bp, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                eval_keys.add(norm_key(r.get("prompt", "") or r.get("problem_statement", "")))

    off_ev = ROOT / "data/code11_post/offline_eval.jsonl"
    if off_ev.is_file():
        for ln in open(off_ev, encoding="utf-8"):
            if ln.strip():
                eval_keys.add(norm_key(json.loads(ln).get("prompt", "")))

    # Holdout Wikidata facts
    for hp in [ROOT / "data/facts_holdout_entity.tsv", ROOT / "data/facts_holdout_property.tsv"]:
        if hp.is_file():
            for ln in open(hp, encoding="utf-8"):
                parts = ln.rstrip("\n").split("\t")
                if len(parts) >= 8:
                    holdout_entities.add(parts[1].strip().casefold())
                    holdout_entities.add(parts[2].strip())
                    holdout_qids.add(parts[7].strip())
    for hp in [ROOT / "data/eval/facts_holdout_entity.jsonl", ROOT / "data/eval/facts_holdout_property.jsonl"]:
        if hp.is_file():
            for ln in open(hp, encoding="utf-8"):
                if not ln.strip():
                    continue
                r = json.loads(ln)
                for k in ("qid", "entity_id"):
                    if r.get(k):
                        holdout_qids.add(str(r[k]).strip())
                for k in ("subject", "entity", "subject_en", "subject_ja", "prompt", "question"):
                    if r.get(k):
                        holdout_entities.add(str(r[k]).strip().casefold())
                        eval_keys.add(norm_key(str(r[k])))

    # Holdout KFTT & Math tests
    kftt_ho = ROOT / "eval_data/kftt_heldout_enja.jsonl"
    if kftt_ho.is_file():
        for ln in open(kftt_ho, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                for k in ("en", "ja", "src", "tgt", "prompt", "reference"):
                    if r.get(k):
                        holdout_texts.add(norm_key(str(r[k])))
                        eval_keys.add(norm_key(str(r[k])))

    for mp in [ROOT / "data/gsm8k/test.jsonl", ROOT / "eval_data/mgsm_ja_test.jsonl"]:
        if mp.is_file():
            for ln in open(mp, encoding="utf-8"):
                if ln.strip():
                    r = json.loads(ln)
                    for k in ("question", "prompt", "problem"):
                        if r.get(k):
                            holdout_texts.add(norm_key(str(r[k])))
                            eval_keys.add(norm_key(str(r[k])))

    eval_keys.discard("")
    holdout_texts.discard("")
    return base_sft_eval, base_dpo_eval, base_rl_eval, eval_keys, holdout_qids, holdout_entities, holdout_texts


# ─────────────────────────────────────────────────────────────────────────────
# 2. 8-Family Wild / Free-Form Translation Prompt Engine
# ─────────────────────────────────────────────────────────────────────────────
# Each entry: (family_id, template_str, forbid_cue_str)
WILD_EN2JA_GENERAL = [
    ("f1_prefix", "to japanese : {src}", "to japanese"),
    ("f1_prefix", "to japanese: {src}", "to japanese"),
    ("f1_prefix", "to ja : {src}", "to ja"),
    ("f1_prefix", "jp : {src}", "jp :"),
    ("f1_prefix", "en -> ja : {src}", "en -> ja"),
    ("f1_prefix", "-> japanese: {src}", "-> japanese"),
    ("f2_runon", "japanese please {src}", "japanese please"),
    ("f2_runon", "in japanese please {src}", "in japanese please"),
    ("f2_runon", "to japanese please {src}", "to japanese please"),
    ("f2_runon", "japanese pls {src}", "japanese pls"),
    ("f2_runon", "日本語でお願い {src}", "日本語でお願い"),
    ("f2_runon", "日本語にして {src}", "日本語にして"),
    ("f3_postfix", "{src} , japanese please", "japanese please"),
    ("f3_postfix", "{src} -> to japanese", "to japanese"),
    ("f3_postfix", "{src} (in japanese)", "(in japanese)"),
    ("f3_postfix", "{src} [ja]", "[ja]"),
    ("f3_postfix", "{src} 日本語にして", "日本語にして"),
    ("f4_slang", "jp plz: {src}", "jp plz"),
    ("f4_slang", "jpn ver: {src}", "jpn ver"),
    ("f4_slang", "en2ja: {src}", "en2ja"),
    ("f4_slang", "和訳よろ {src}", "和訳よろ"),
    ("f4_slang", "これ日本語で {src}", "これ日本語で"),
    ("f5_mixed_id", "ke bahasa jepang: {src}", "ke bahasa jepang"),
    ("f5_mixed_id", "jepangin: {src}", "jepangin"),
    ("f5_mixed_id", "arti bahasa jepangnya {src}", "arti bahasa jepangnya"),
    ("f5_mixed_id", "tolong translate ke jepang : {src}", "tolong translate"),
    ("f7_typo", "to japanse : {src}", "to japanse"),
    ("f7_typo", "japanes please {src}", "japanes please"),
    ("f7_typo", "translate2japanese {src}", "translate2japanese"),
]

WILD_JA2EN_GENERAL = [
    ("f1_prefix", "to english : {src}", "to english"),
    ("f1_prefix", "to english: {src}", "to english"),
    ("f1_prefix", "to en : {src}", "to en"),
    ("f1_prefix", "en : {src}", "en :"),
    ("f1_prefix", "ja -> en : {src}", "ja -> en"),
    ("f1_prefix", "-> english: {src}", "-> english"),
    ("f2_runon", "english please {src}", "english please"),
    ("f2_runon", "in english please {src}", "in english please"),
    ("f2_runon", "to english please {src}", "to english please"),
    ("f2_runon", "english pls {src}", "english pls"),
    ("f2_runon", "英語でお願い {src}", "英語でお願い"),
    ("f2_runon", "英語にして {src}", "英語にして"),
    ("f3_postfix", "{src} , english please", "english please"),
    ("f3_postfix", "{src} -> to english", "to english"),
    ("f3_postfix", "{src} (in english)", "(in english)"),
    ("f3_postfix", "{src} [en]", "[en]"),
    ("f3_postfix", "{src} を英語に", "を英語に"),
    ("f4_slang", "en plz: {src}", "en plz"),
    ("f4_slang", "eng ver: {src}", "eng ver"),
    ("f4_slang", "ja2en: {src}", "ja2en"),
    ("f4_slang", "英訳よろ {src}", "英訳よろ"),
    ("f4_slang", "これ英語で {src}", "これ英語で"),
    ("f5_mixed_id", "ke bahasa inggris: {src}", "ke bahasa inggris"),
    ("f5_mixed_id", "inggrisin: {src}", "inggrisin"),
    ("f5_mixed_id", "arti inggrisnya {src}", "arti inggrisnya"),
    ("f5_mixed_id", "tolong translate ke inggris : {src}", "tolong translate"),
    ("f7_typo", "to englsih : {src}", "to englsih"),
    ("f7_typo", "engish please {src}", "engish please"),
    ("f7_typo", "translate2english {src}", "translate2english"),
]

WILD_EN2JA_BY_REG = {
    "ja_sonkei": [
        ("f6_reg", "to 尊敬語 : {src}", "to 尊敬語"),
        ("f6_reg", "尊敬語 plz: {src}", "尊敬語 plz"),
        ("f2_runon", "尊敬語でお願い {src}", "尊敬語でお願い"),
        ("f3_postfix", "{src} [尊敬語に訳して]", "[尊敬語に訳して]"),
        ("f5_mixed_id", "ke bahasa jepang hormat (尊敬語): {src}", "ke bahasa jepang hormat"),
        ("f1_prefix", "in respectful Japanese (sonkeigo): {src}", "sonkeigo"),
        ("f6_reg", "目上の相手への尊敬語に翻訳: {src}", "目上の相手への尊敬語に翻訳"),
    ],
    "ja_kenjou": [
        ("f6_reg", "to 謙譲語 : {src}", "to 謙譲語"),
        ("f6_reg", "謙譲語 plz: {src}", "謙譲語 plz"),
        ("f2_runon", "謙譲語でお願い {src}", "謙譲語でお願い"),
        ("f3_postfix", "{src} [謙譲語で]", "[謙譲語で]"),
        ("f5_mixed_id", "ke bahasa jepang merendah (謙譲語): {src}", "ke bahasa jepang merendah"),
        ("f1_prefix", "in humble business Japanese (kenjougo): {src}", "kenjougo"),
        ("f6_reg", "取引先向けの謙譲語に翻訳: {src}", "取引先向けの謙譲語に翻訳"),
    ],
    "ja_teichou": [
        ("f6_reg", "to polite keigo (丁重語): {src}", "丁重語"),
        ("f2_runon", "丁寧な敬語で {src}", "丁寧な敬語で"),
        ("f6_reg", "keigo please : {src}", "keigo please"),
        ("f3_postfix", "{src} -> keigo", "-> keigo"),
        ("f5_mixed_id", "ke jepang sopan (keigo): {src}", "ke jepang sopan"),
        ("f6_reg", "フォーマルな日本語（〜ございます調）へ: {src}", "フォーマルな日本語"),
    ],
    "ja_epistolary": [
        ("f6_reg", "to business keigo : {src}", "to business keigo"),
        ("f2_runon", "ビジネス敬語でお願い {src}", "ビジネス敬語でお願い"),
        ("f3_postfix", "{src} [ビジネスメール敬語]", "[ビジネスメール敬語]"),
        ("f5_mixed_id", "ke jepang bisnis formal (keigo): {src}", "ke jepang bisnis formal"),
        ("f6_reg", "executive Japanese keigo plz: {src}", "executive Japanese keigo plz"),
        ("f6_reg", "社外メール用の最上級敬語に翻訳:\n{src}", "社外メール用の最上級敬語に翻訳"),
    ],
    "ja_teinei": [
        ("f6_reg", "to polite japanese (です・ます): {src}", "to polite japanese"),
        ("f2_runon", "polite japanese please {src}", "polite japanese please"),
        ("f2_runon", "丁寧語で {src}", "丁寧語で"),
        ("f3_postfix", "{src} (丁寧語)", "(丁寧語)"),
        ("f7_typo", "poliet japanese : {src}", "poliet japanese"),
    ],
    "ja_casual": [
        ("f6_reg", "to casual japanese : {src}", "to casual japanese"),
        ("f2_runon", "タメ口で和訳 {src}", "タメ口で和訳"),
        ("f3_postfix", "{src} [タメ口/カジュアル日本語]", "[タメ口/カジュアル日本語]"),
        ("f4_slang", "casual jp plz: {src}", "casual jp plz"),
        ("f5_mixed_id", "ke jepang santai (casual): {src}", "ke jepang santai"),
    ],
}

WILD_JA2EN_BY_REG = {
    "en_diplomatic": [
        ("f6_reg", "to diplomatic english : {src}", "to diplomatic english"),
        ("f2_runon", "diplomatic english please {src}", "diplomatic english please"),
        ("f3_postfix", "{src} [diplomatic english]", "[diplomatic english]"),
        ("f6_reg", "格調高い外交・儀礼英語に翻訳: {src}", "格調高い外交"),
        ("f5_mixed_id", "ke bahasa inggris sangat sopan & diplomatis: {src}", "ke bahasa inggris sangat sopan"),
        ("f1_prefix", "Render in highly deferential, diplomatic English: {src}", "Render in highly deferential"),
    ],
    "en_formal": [
        ("f6_reg", "to formal english : {src}", "to formal english"),
        ("f2_runon", "formal english please {src}", "formal english please"),
        ("f3_postfix", "{src} -> formal business english", "formal business english"),
        ("f4_slang", "ja2en formal plz: {src}", "ja2en formal plz"),
        ("f5_mixed_id", "ke inggris bisnis formal: {src}", "ke inggris bisnis formal"),
        ("f6_reg", "ビジネス用のフォーマルな英語に訳して: {src}", "ビジネス用のフォーマルな英語に訳して"),
        ("f7_typo", "formall english : {src}", "formall english"),
    ],
    "en_polite": [
        ("f6_reg", "to polite english : {src}", "to polite english"),
        ("f2_runon", "polite english please {src}", "polite english please"),
        ("f3_postfix", "{src} (polite english)", "(polite english)"),
        ("f6_reg", "丁寧な英語で: {src}", "丁寧な英語で"),
    ],
    "en_casual": [
        ("f6_reg", "to casual english : {src}", "to casual english"),
        ("f2_runon", "casual english please {src}", "casual english please"),
        ("f3_postfix", "{src} [casual en]", "[casual en]"),
        ("f4_slang", "casual eng plz: {src}", "casual eng plz"),
        ("f6_reg", "カジュアルな口語英語に: {src}", "カジュアルな口語英語に"),
    ],
}


def format_wild_prompt(templates, src: str, rng: random.Random):
    fam, tpl, cue = rng.choice(templates)
    prompt = tpl.format(src=src)
    forbid = []
    if cue and cue.lower() not in src.lower():
        forbid.append(cue)
    return fam, prompt, forbid


# ─────────────────────────────────────────────────────────────────────────────
# 3. Clean Real-World Parallel Corpus Miner (`data/parallel_en_ja.tsv` & `kftt`)
# ─────────────────────────────────────────────────────────────────────────────
def clean_pair_ok(en: str, ja: str, holdout_texts: set) -> bool:
    if not en or not ja:
        return False
    if len(en) < 12 or len(en) > 380 or len(ja) < 6 or len(ja) > 280:
        return False
    if KANJI_OR_KANA_RE.search(en):
        return False
    if not KANJI_OR_KANA_RE.search(ja) or not re.search(r"[A-Za-z]{2,}", en):
        return False
    if "\ufffd" in en or "\ufffd" in ja:
        return False
    for s in (en, ja):
        if HTML_WIKI_RE.search(s) or CHAR_REP_RE.search(s) or BROKEN_WIKI_PAREN_CHECK_RE.search(s):
            return False
        if AI_IDENTITY_LEAK_RE.search(s) or PLACEHOLDER_LEAK_RE.search(s) or LOCKFILE_RE.search(s):
            return False
        if s.count("(") != s.count(")") or s.count("（") != s.count("）") or s.count('"') % 2 != 0:
            return False
    if re.search(r"\b(?:english please|japanese please|to japanese)\b", en, re.I):
        return False
    if V.NIJU_BAITO_KEIGO_RE.search(ja) or V.UCHI_SOTO_INVERSION_RE.search(ja):
        return False
    if V.QA_COLLAPSE_RE.search(en) or V.QA_COLLAPSE_RE.search(ja):
        return False
    en_years = set(YEAR_4D_RE.findall(en))
    ja_years = set(YEAR_4D_RE.findall(ja))
    if en_years != ja_years:
        return False
    ratio = len(ja) / max(1, len(en))
    if ratio < 0.18 or ratio > 2.5:
        return False
    if norm_key(en) in holdout_texts or norm_key(ja) in holdout_texts:
        return False
    return True


def clean_multidomain_pair_ok(en: str, ja: str, holdout_texts: set) -> bool:
    """Stricter filter for pretrain parallel_enja shards: complete sentences, proper casing, exact number parity."""
    if not clean_pair_ok(en, ja, holdout_texts):
        return False
    if len(en) < 26 or len(ja) < 12:
        return False
    if not (en[0].isupper() or en[0] in ('"', '“', "'")):
        return False
    if en[-1] not in ('.', '?', '!', '"', '”') or ja[-1] not in ('。', '？', '！', '?', '!', '」', '』', '）', ')'):
        return False
    en_nums = set(re.findall(r"\d+", en.replace(",", "")))
    ja_nums = set(re.findall(r"\d+", ja.replace(",", "")))
    if en_nums != ja_nums:
        return False
    ratio = len(ja) / max(1, len(en))
    if ratio < 0.24 or ratio > 1.75:
        return False
    return True


def _classify_into_pools(en: str, ja: str, pools: dict, caps: dict) -> bool:
    if V.HONORIFIC_REG_MARKERS["ja_epistolary"].search(ja) and not V.JA_CASUAL_END_RE.search(ja) and len(pools["ja_epistolary"]) < caps["ja_epistolary"]:
        pools["ja_epistolary"].append((en, ja))
        return True
    if V.HONORIFIC_REG_MARKERS["ja_kenjou"].search(ja) and not V.JA_CASUAL_END_RE.search(ja) and len(pools["ja_kenjou"]) < caps["ja_kenjou"]:
        pools["ja_kenjou"].append((en, ja))
        return True
    if V.HONORIFIC_REG_MARKERS["ja_sonkei"].search(ja) and not V.JA_CASUAL_END_RE.search(ja) and len(pools["ja_sonkei"]) < caps["ja_sonkei"]:
        pools["ja_sonkei"].append((en, ja))
        return True
    if V.HONORIFIC_REG_MARKERS["ja_teichou"].search(ja) and not V.JA_CASUAL_END_RE.search(ja) and len(pools["ja_teichou"]) < caps["ja_teichou"]:
        pools["ja_teichou"].append((en, ja))
        return True
    if (
        V.HONORIFIC_REG_MARKERS["en_diplomatic"].search(en)
        and not V.EN_CONTRACTION_RE.search(en)
        and not V.EN_CASUAL_SLANG_RE.search(en)
        and len(pools["en_diplomatic"]) < caps["en_diplomatic"]
    ):
        pools["en_diplomatic"].append((en, ja))
        return True
    if (
        V.HONORIFIC_REG_MARKERS["en_formal"].search(en)
        and not V.EN_CONTRACTION_RE.search(en)
        and not V.EN_CASUAL_SLANG_RE.search(en)
        and len(pools["en_formal"]) < caps["en_formal"]
    ):
        pools["en_formal"].append((en, ja))
        return True
    if (
        V.HONORIFIC_REG_MARKERS["en_polite"].search(en)
        and not V.EN_CASUAL_SLANG_RE.search(en)
        and len(pools["en_polite"]) < caps["en_polite"]
    ):
        pools["en_polite"].append((en, ja))
        return True
    if V.EN_CONTRACTION_RE.search(en) and len(pools["en_casual"]) < caps["en_casual"]:
        pools["en_casual"].append((en, ja))
        return True
    if ja.endswith(("です。", "ます。", "ました。", "でした。", "ません。", "でしょうか。", "ください。")) and len(pools["ja_teinei"]) < caps["ja_teinei"]:
        pools["ja_teinei"].append((en, ja))
        return True
    if ja.endswith(("だよ。", "だね。", "かな。", "んだ。", "たい。", "ない。", "るよ。", "たよ。")) and not V.HONORIFIC_REG_MARKERS["ja_teinei"].search(ja) and len(pools["ja_casual"]) < caps["ja_casual"]:
        pools["ja_casual"].append((en, ja))
        return True
    return False


def mine_parallel_pools(holdout_texts: set, rng: random.Random):
    """Mine multi-domain non-template pairs across KFTT + parallel_enja_00/01 (news/speeches/tech/official) + parallel_en_ja."""
    pools = defaultdict(list)
    seen_en = set()
    seen_ja = set()
    caps = {
        "ja_epistolary": 900,
        "ja_kenjou": 3000,
        "ja_sonkei": 3800,
        "ja_teichou": 2400,
        "en_diplomatic": 3000,
        "en_formal": 3800,
        "en_polite": 1800,
        "en_casual": 1800,
        "ja_teinei": 4500,
        "ja_casual": 2800,
    }

    # 1) First mine encyclopedic/historical/cultural/official pairs from `kftt_enja_clean.tsv`
    kftt_path = ROOT / "data/kftt_enja_clean.tsv"
    if kftt_path.is_file():
        with open(kftt_path, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if "\t" not in ln:
                    continue
                en_raw, ja_raw = ln.rstrip("\n").split("\t", 1)
                en = clean_prose_parens(sanitize_scalar_str(en_raw.strip()))
                ja = clean_prose_parens(sanitize_scalar_str(ja_raw.strip()))
                if not clean_multidomain_pair_ok(en, ja, holdout_texts):
                    continue
                ke, kj = norm_key(en), norm_key(ja)
                if ke in seen_en or kj in seen_ja:
                    continue
                if len(en) >= 75 and len(pools["kftt_long_para"]) < 6500:
                    pools["kftt_long_para"].append((en, ja))
                    seen_en.add(ke)
                    seen_ja.add(kj)
                elif _classify_into_pools(en, ja, pools, caps):
                    seen_en.add(ke)
                    seen_ja.add(kj)

    # 2) Next mine multi-domain (news, speeches, tech, science, official announcements) from `parallel_enja_01/00.txt`
    for fn, byte_cap in [
        (ROOT / "data/corpus_pretrain_v8/mixed/parallel_enja_01.txt", 70_000_000),
        (ROOT / "data/corpus_pretrain_v8/mixed/parallel_enja_00.txt", 300_000_000),
    ]:
        if not fn.is_file():
            continue
        with open(fn, encoding="utf-8", errors="ignore") as f:
            chunk = f.read(byte_cap)
        lines = chunk.splitlines()
        i = 0
        n_ln = len(lines)
        while i + 2 < n_ln:
            if lines[i + 1].startswith("<|translate|>"):
                s1, tag, s2 = lines[i].strip(), lines[i + 1].strip(), lines[i + 2].strip()
                i += 3
                en_raw, ja_raw = (s1, s2) if "lang_ja" in tag else (s2, s1)
                en = clean_prose_parens(sanitize_scalar_str(en_raw))
                ja = clean_prose_parens(sanitize_scalar_str(ja_raw))
                if not clean_multidomain_pair_ok(en, ja, holdout_texts):
                    continue
                ke, kj = norm_key(en), norm_key(ja)
                if ke in seen_en or kj in seen_ja:
                    continue
                if _classify_into_pools(en, ja, pools, caps):
                    seen_en.add(ke)
                    seen_ja.add(kj)
            else:
                i += 1

    # 3) Finally top up conversational & business registers from `data/parallel_en_ja.tsv`
    p_path = ROOT / "data/parallel_en_ja.tsv"
    if p_path.is_file():
        with open(p_path, encoding="utf-8", errors="ignore") as f:
            for ln in f:
                if "\t" not in ln:
                    continue
                en_raw, ja_raw = ln.rstrip("\n").split("\t", 1)
                en = clean_prose_parens(sanitize_scalar_str(en_raw.strip()))
                ja = clean_prose_parens(sanitize_scalar_str(ja_raw.strip()))
                if not clean_pair_ok(en, ja, holdout_texts):
                    continue
                ke, kj = norm_key(en), norm_key(ja)
                if ke in seen_en or kj in seen_ja:
                    continue
                if _classify_into_pools(en, ja, pools, caps):
                    seen_en.add(ke)
                    seen_ja.add(kj)

    for k in pools:
        rng.shuffle(pools[k])
    print("[MINED-MULTIDOMAIN-PARALLEL]", {k: len(v) for k, v in pools.items()})
    return pools


# ─────────────────────────────────────────────────────────────────────────────
# 4. Curated Bunkacho 6x5 Honorific Matrix & Epistolary Scenarios
# ─────────────────────────────────────────────────────────────────────────────
# Rich combinatorial matrix of verified actions across all 6 JA registers & 5 EN registers!
OUTGROUP_ACTORS = [
    ("Mr. Tanaka", "田中様", "the client representative", "お取引先の担当者様"),
    ("Director Sato", "佐藤部長", "the department director", "部長の佐藤様"),
    ("President Yamada", "山田社長", "the company president", "山田社長"),
    ("Professor Suzuki", "鈴木先生", "Professor Suzuki", "鈴木教授"),
    ("Dr. Takahashi", "高橋先生", "Dr. Takahashi", "高橋医師"),
    ("Ms. Nakamura", "中村様", "our guest Ms. Nakamura", "お客様の中村様"),
    ("Mr. Kobayashi", "小林様", "the visiting executive", "ご来賓の小林様"),
    ("Dr. Watanabe", "渡辺博士", "Dr. Watanabe", "渡辺先生"),
    ("Ms. Ito", "伊藤様", "the project sponsor", "プロジェクト責任者の伊藤様"),
    ("Chairman Kato", "加藤会長", "Chairman Kato", "加藤会長"),
]

INGROUP_ACTORS = [
    ("I", "私", "わたくし"),
    ("our team", "私たちのチーム", "私どものチーム"),
    ("our company", "当社", "弊社"),
    ("our representative Yoshida", "担当の吉田", "弊社の担当・吉田"),
    ("our manager Sasaki", "課長の佐々木", "弊社の佐々木"),
    ("our director Matsumoto", "部長の松本", "弊社の松本"),
]

BUSINESS_ARTIFACTS = [
    ("the quarterly financial report", "四半期決算報告書", "ご報告書"),
    ("the revised contract draft", "契約書の修正案", "ご契約書案"),
    ("the technical specification document", "技術仕様書", "仕様書"),
    ("the proposal materials", "提案資料", "ご提案資料"),
    ("the updated project schedule", "最新のプロジェクト工程表", "スケジュール表"),
    ("the security audit summary", "セキュリティ監査の概要資料", "監査報告書"),
    ("the quotation sheet", "見積書", "お見積書"),
    ("the meeting agenda for next week", "来週の会議アジェンダ", "議事次第"),
    ("the API migration plan", "API移行計画書", "移行計画書"),
    ("the annual research summary", "年次研究概要", "研究報告書"),
]

TIME_EXPRESSIONS = [
    ("by tomorrow afternoon", "明日の午後までに", "明日午後までに"),
    ("before Friday's briefing", "金曜日の説明会までに", "金曜日のご説明前までに"),
    ("early next week", "来週初めに", "来週早々に"),
    ("within today's business hours", "本日の営業時間内に", "本日中に"),
    ("prior to the board meeting", "役員会議の前に", "取締役会の開催前に"),
    ("by 3:00 PM tomorrow", "明日の午後3時までに", "明日15時までに"),
]


def generate_matrix_scenarios(rng: random.Random):
    """Generates thousands of distinct, grammatically verified multi-register EN<->JA & JA<->JA scenarios."""
    scenarios = []
    # A. Out-group actions (Sonkeigo vs Casual vs Teinei vs Epistolary + 5 EN tiers) + wrong Uchi-Soto / Niju-keigo negatives
    for en_act, ja_act, en_role, _ in OUTGROUP_ACTORS:
        for en_doc, ja_doc, _ in BUSINESS_ARTIFACTS:
            for en_tm, ja_tm, ja_tm_f in TIME_EXPRESSIONS:
                # Pattern 1: Reviewing / checking a document (見る -> ご覧になる vs 拝見する[wrong] vs ご覧になられる[niju])
                scenarios.append({
                    "kind": "outgroup_review",
                    "en_casual": f"Hey, did {en_act} check {en_doc} {en_tm}?",
                    "en_neutral": f"Did {en_act} review {en_doc} {en_tm}?",
                    "en_polite": f"Could you let me know if {en_act} reviewed {en_doc} {en_tm}, please?",
                    "en_formal": f"Could you please confirm whether {en_act} has reviewed {en_doc} {en_tm}?",
                    "en_diplomatic": f"We would greatly appreciate it if you could kindly confirm whether {en_act} has had the opportunity to review {en_doc} {en_tm}.",
                    "ja_casual": f"{ja_act.replace('様','さん')}は{ja_tm}{ja_doc}を見た？",
                    "ja_teinei": f"{ja_act}は{ja_tm}{ja_doc}を確認しましたか。",
                    "ja_sonkei": f"{ja_act}は{ja_tm_f}{ja_doc}をご覧になりましたでしょうか。",
                    "ja_epistolary": f"恐れ入りますが、{ja_act}におかれましては{ja_tm_f}{ja_doc}をご高覧いただけましたでしょうか。",
                    "ja_wrong_uchisoto": f"{ja_act}は{ja_tm_f}{ja_doc}を拝見しましたでしょうか。",
                    "ja_wrong_niju": f"{ja_act}は{ja_tm_f}{ja_doc}をご覧になられましたでしょうか。",
                })
                # Pattern 2: In-group sending / submitting to out-group (送る/届ける -> お送りいたす/差し上げる vs お送りになられる[wrong])
                in_en, in_ja_plain, in_ja_humble = rng.choice(INGROUP_ACTORS)
                scenarios.append({
                    "kind": "ingroup_submit",
                    "en_casual": f"{in_en.capitalize()} will send {en_doc} to {en_act} {en_tm}.",
                    "en_neutral": f"{in_en.capitalize()} will deliver {en_doc} to {en_act} {en_tm}.",
                    "en_polite": f"{in_en.capitalize()} would like to send {en_doc} to {en_act} {en_tm}, please.",
                    "en_formal": f"Please be advised that {in_en} will forward {en_doc} to {en_act} {en_tm}.",
                    "en_diplomatic": f"On behalf of our office, please allow us to forward {en_doc} to {en_act} {en_tm} for your kind consideration.",
                    "ja_casual": f"{in_ja_plain}が{ja_tm}{ja_act.replace('様','さん')}に{ja_doc}を送るよ。",
                    "ja_teinei": f"{in_ja_plain}が{ja_tm}{ja_act}に{ja_doc}をお送りします。",
                    "ja_kenjou": f"{in_ja_humble}より{ja_tm_f}{ja_act}へ{ja_doc}をお送りいたします。",
                    "ja_epistolary": f"恐れ入りますが、{ja_tm_f}{in_ja_humble}より{ja_act}宛てに{ja_doc}をご送付申し上げますので、ご査収のほどよろしくお願い申し上げます。",
                    "ja_wrong_uchisoto": f"{in_ja_humble}より{ja_tm_f}{ja_act}へ{ja_doc}をお送りになられます。",
                    "ja_wrong_baito": f"{in_ja_humble}のほうから{ja_tm_f}{ja_act}へ{ja_doc}をお送りする形になりますでしょうか。",
                })
                # Pattern 3: Out-group visiting / saying + In-group visiting / explaining
                scenarios.append({
                    "kind": "visit_and_explain",
                    "en_casual": f"When {en_act} comes {en_tm}, {in_en} will explain {en_doc}.",
                    "en_neutral": f"When {en_act} arrives {en_tm}, {in_en} will explain {en_doc}.",
                    "en_polite": f"When {en_act} visits us {en_tm}, {in_en} will gladly explain {en_doc}.",
                    "en_formal": f"Upon the arrival of {en_act} {en_tm}, {in_en} will provide a detailed explanation regarding {en_doc}.",
                    "en_diplomatic": f"It will be our distinct pleasure for {in_en} to present {en_doc} in detail when {en_act} honors us with a visit {en_tm}.",
                    "ja_casual": f"{ja_tm}{ja_act.replace('様','さん')}が来たとき、{in_ja_plain}が{ja_doc}を説明するね。",
                    "ja_teinei": f"{ja_tm}{ja_act}が来られた際、{in_ja_plain}が{ja_doc}を説明します。",
                    "ja_sonkei_kenjou": f"{ja_tm_f}{ja_act}がいらっしゃいました際、{in_ja_humble}より{ja_doc}についてご説明申し上げます。",
                    "ja_epistolary": f"{ja_tm_f}{ja_act}がお越しくださいました折には、{in_ja_humble}より謹んで{ja_doc}の詳細をご説明申し上げます。",
                    "ja_wrong_uchisoto": f"{ja_tm_f}{ja_act}が参りました際、{in_ja_humble}より{ja_doc}についておっしゃいます。",
                    "ja_wrong_niju": f"{ja_tm_f}{ja_act}がお越しになられました際、{in_ja_humble}よりご説明申し上げられます。",
                })
                # Pattern 4: Polite apology / inquiry with cushion words (クッション言葉 + 謙譲語 + 尊敬語)
                scenarios.append({
                    "kind": "apology_and_inquire",
                    "en_casual": f"Sorry for the wait, can {en_act} send comments on {en_doc} {en_tm}?",
                    "en_neutral": f"Apologies for the delay. Could {en_act} share feedback on {en_doc} {en_tm}?",
                    "en_polite": f"I am sorry for the delay, could {en_act} please share feedback on {en_doc} {en_tm}?",
                    "en_formal": f"We sincerely apologize for the delay and kindly ask whether {en_act} could provide feedback on {en_doc} {en_tm}.",
                    "en_diplomatic": f"Please accept our sincere apologies for the delay; we would be deeply grateful if {en_act} could favor us with comments regarding {en_doc} {en_tm}.",
                    "ja_casual": f"待たせてごめん、{ja_act.replace('様','さん')}から{ja_tm}{ja_doc}の感想をもらえる？",
                    "ja_teinei": f"お待たせしてすみません。{ja_tm}{ja_act}から{ja_doc}へのご意見をいただけますか。",
                    "ja_sonkei": f"お待たせして申し訳ございません。恐れ入りますが、{ja_tm_f}{ja_act}より{ja_doc}に関するご意見を賜れますでしょうか。",
                    "ja_epistolary": f"長らくお待たせいたしまして誠に申し訳ございません。大変恐縮ではございますが、{ja_tm_f}{ja_act}より{ja_doc}につきましてご教示賜れますと幸甚に存じます。",
                    "ja_wrong_uchisoto": f"お待たせして申し訳ございません。{ja_tm_f}{ja_act}より{ja_doc}のご意見を拝見いたせますでしょうか。",
                    "ja_wrong_niju": f"お待たせして申し訳ございません。{ja_tm_f}{ja_act}より{ja_doc}のご意見をおっしゃっていただけますでしょうか。",
                })
    rng.shuffle(scenarios)
    return scenarios


# ─────────────────────────────────────────────────────────────────────────────
# 5. Holdout-Free Wikidata Honorific Factual QA + Abstention Builder
# ─────────────────────────────────────────────────────────────────────────────
FACT_TEMPLATES = {
    "city_country": {
        "attr_cat": "",
        "q_ja_mirror": [
            "恐れ入りますが、{s_ja}がどの国に位置しているかご教示いただけますでしょうか。",
            "大変恐縮ですが、都市「{s_ja}」の所在国をお教えいただけますでしょうか。",
            "{s_ja}はどの国にある都市か、丁寧な敬語で教えてください。",
        ],
        "a_ja": [
            "{s_ja}は{v_ja}に位置する都市でございます。",
            "{s_ja}が所在する国は{v_ja}でございます。",
        ],
        "a_ja_rude": "{s_ja}は{v_ja}にあるに決まってるじゃん。",
        "q_en_formal": [
            "Could you kindly inform me in which country the city of {s_en} is located?",
            "Answer in formal courteous English: Which country is {s_en} located in?",
            "formal english please : country of {s_en}",
        ],
        "a_en": [
            "The city of {s_en} is located in {v_en}.",
            "{s_en} is situated in {v_en}.",
        ],
        "a_en_rude": "yeah {s_en}'s obviously in {v_en} lol.",
    },
    "capital_admin": {
        "attr_cat": "capital",
        "q_ja_mirror": [
            "恐れ入りますが、{s_ja}の首都（または行政中心地）をご教示いただけますでしょうか。",
            "ビジネス敬語でお答えください：{s_ja}の中心都市・首都はどこですか。",
        ],
        "a_ja": [
            "{s_ja}の首都（行政中心地）は{v_ja}でございます。",
        ],
        "a_ja_rude": "{s_ja}の首都は{v_ja}だよ。",
        "q_en_formal": [
            "Would you mind informing me of the capital or administrative center of {s_en}?",
            "in formal English : what is the capital of {s_en}?",
        ],
        "a_en": [
            "The capital of {s_en} is {v_en}.",
        ],
        "a_en_rude": "it's {v_en} btw.",
    },
    "area": {
        "attr_cat": "area",
        "q_ja_mirror": [
            "お忙しいところ恐れ入りますが、{s_ja}の面積は何平方キロメートルかご教示いただけますでしょうか。",
            "敬語で回答してください：{s_ja}の面積はどのくらいですか。",
        ],
        "a_ja": [
            "{s_ja}の面積は約{v_ja}平方キロメートルでございます。",
        ],
        "a_ja_rude": "{s_ja}の面積は{v_ja}平方キロメートルだよ。",
        "q_en_formal": [
            "Could you please provide the total area of {s_en} in square kilometers in formal English?",
            "formal english : area of {s_en}",
        ],
        "a_en": [
            "The total area of {s_en} is approximately {v_en} square kilometers.",
        ],
        "a_en_rude": "around {v_en} sq km yeah.",
    },
    "person_birthyear": {
        "attr_cat": "birth_year",
        "q_ja_mirror": [
            "恐れ入りますが、{s_ja}の生年（生まれた年）をご教示いただけますでしょうか。",
            "丁寧な敬語でお答えください：{s_ja}は何年生まれですか。",
        ],
        "a_ja": [
            "{s_ja}の生年は{v_ja}年でございます。",
        ],
        "a_ja_rude": "{s_ja}が生まれたのは{v_ja}年だね。",
        "q_en_formal": [
            "Could you kindly state the birth year of {s_en} in a formal register?",
            "formal english please: in what year was {s_en} born?",
        ],
        "a_en": [
            "{s_en} was born in the year {v_en}.",
        ],
        "a_en_rude": "{s_en} was born back in {v_en} lol.",
    },
    "film_director": {
        "attr_cat": "",
        "q_ja_mirror": [
            "恐れ入りますが、映画『{s_ja}』の監督のお名前をご教示いただけますでしょうか。",
            "敬語で答えてください：映画『{s_ja}』を監督したのは誰ですか。",
        ],
        "a_ja": [
            "映画『{s_ja}』の監督は{v_ja}でございます。",
        ],
        "a_ja_rude": "『{s_ja}』の監督は{v_ja}だよ。",
        "q_en_formal": [
            "Would you be so kind as to identify the director of the film {s_en}?",
            "Answer formally: Who directed {s_en}?",
        ],
        "a_en": [
            "The film {s_en} was directed by {v_en}.",
        ],
        "a_en_rude": "{v_en} directed it yeah.",
    },
    "book_author": {
        "attr_cat": "",
        "q_ja_mirror": [
            "大変恐縮ですが、書籍『{s_ja}』の著者をご教示いただけますでしょうか。",
            "丁寧なビジネス敬語でお答えください：『{s_ja}』を書いたのは誰ですか。",
        ],
        "a_ja": [
            "『{s_ja}』の著者は{v_ja}でございます。",
        ],
        "a_ja_rude": "『{s_ja}』を書いたのは{v_ja}じゃん。",
        "q_en_formal": [
            "Could you kindly inform me of the author of {s_en}?",
            "in formal English: who is the author of {s_en}?",
        ],
        "a_en": [
            "The author of {s_en} is {v_en}.",
        ],
        "a_en_rude": "it was written by {v_en} btw.",
    },
    "company_hq": {
        "attr_cat": "",
        "q_ja_mirror": [
            "恐れ入りますが、{s_ja}の本社所在地をご教示いただけますでしょうか。",
            "敬語で回答してください：{s_ja}の本社はどこにありますか。",
        ],
        "a_ja": [
            "{s_ja}の本社所在地は{v_ja}でございます。",
        ],
        "a_ja_rude": "{s_ja}の本社は{v_ja}にあるよ。",
        "q_en_formal": [
            "Could you please specify the headquarters location of {s_en} in formal English?",
            "formal english : where is {s_en} headquartered?",
        ],
        "a_en": [
            "The headquarters of {s_en} is located in {v_en}.",
        ],
        "a_en_rude": "their hq's in {v_en} yeah.",
    },
    "company_founded": {
        "attr_cat": "founded_year",
        "q_ja_mirror": [
            "恐れ入りますが、{s_ja}の設立年をご教示いただけますでしょうか。",
            "丁寧な敬語で教えてください：{s_ja}は何年に設立されましたか。",
        ],
        "a_ja": [
            "{s_ja}は{v_ja}年に設立された組織でございます。",
        ],
        "a_ja_rude": "{s_ja}ができたのは{v_ja}年だよ。",
        "q_en_formal": [
            "Would you kindly state the year in which {s_en} was founded?",
            "Answer in formal English: When was {s_en} established?",
        ],
        "a_en": [
            "{s_en} was established in {v_en}.",
        ],
        "a_en_rude": "they started up in {v_en} yep.",
    },
    "mountain_country": {
        "attr_cat": "",
        "q_ja_mirror": [
            "恐れ入りますが、{s_ja}がどの国に位置している山かご教示いただけますでしょうか。",
        ],
        "a_ja": [
            "{s_ja}は{v_ja}に位置しております。",
        ],
        "a_ja_rude": "{s_ja}は{v_ja}にある山だよ。",
        "q_en_formal": [
            "Could you kindly confirm the country in which {s_en} is situated?",
        ],
        "a_en": [
            "{s_en} is situated in {v_en}.",
        ],
        "a_en_rude": "it's in {v_en} obviously.",
    },
    "river_country": {
        "attr_cat": "",
        "q_ja_mirror": [
            "大変恐縮ですが、{s_ja}が流れている国をご教示いただけますでしょうか。",
        ],
        "a_ja": [
            "{s_ja}は{v_ja}を流れております。",
        ],
        "a_ja_rude": "{s_ja}は{v_ja}にある川だね。",
        "q_en_formal": [
            "Would you please inform me through which country the {s_en} flows?",
        ],
        "a_en": [
            "The {s_en} flows through {v_en}.",
        ],
        "a_en_rude": "it runs thru {v_en} yeah.",
    },
}

# Core Tier-1 Canonical Facts (100% aligned with MARKERS_FACT_ATTR in verifier.py!)
CANONICAL_TIER1_FACTS = [
    ("capital", "Japan", "日本", "Tokyo", "東京", ["東京都"], "Paris", "大阪"),
    ("capital", "France", "フランス", "Paris", "パリ", [], "Lyon", "リヨン"),
    ("capital", "Germany", "ドイツ", "Berlin", "ベルリン", [], "Munich", "ミュンヘン"),
    ("capital", "Italy", "イタリア", "Rome", "ローマ", [], "Milan", "ミラノ"),
    ("capital", "South Korea", "韓国", "Seoul", "ソウル", [], "Busan", "釜山"),
    ("capital", "Canada", "カナダ", "Ottawa", "オタワ", [], "Toronto", "トロント"),
    ("capital", "Australia", "オーストラリア", "Canberra", "キャンベラ", [], "Sydney", "シドニー"),
    ("capital", "Spain", "スペイン", "Madrid", "マドリード", [], "Barcelona", "バルセロナ"),
    ("capital", "Thailand", "タイ", "Bangkok", "バンコク", [], "Chiang Mai", "チェンマイ"),
    ("capital", "Indonesia", "インドネシア", "Jakarta", "ジャカルタ", [], "Surabaya", "スラバヤ"),
    ("capital", "Egypt", "エジプト", "Cairo", "カイロ", [], "Alexandria", "アレクサンドリア"),
    ("capital", "Brazil", "ブラジル", "Brasilia", "ブラジリア", ["Brasília"], "Rio de Janeiro", "リオデジャネイロ"),
    ("currency", "Japan", "日本", "yen", "円", ["Japanese yen", "日本円", "JPY"], "dollar", "ウォン"),
    ("currency", "United Kingdom", "イギリス", "pound sterling", "ポンド", ["British pound", "スターリング・ポンド"], "euro", "ユーロ"),
    ("currency", "Switzerland", "スイス", "Swiss franc", "スイス・フラン", ["スイスフラン", "CHF"], "euro", "ユーロ"),
    ("currency", "United States", "アメリカ合衆国", "United States dollar", "アメリカ・ドル", ["US dollar", "米ドル"], "pound", "ポンド"),
    ("currency", "South Korea", "韓国", "South Korean won", "ウォン", ["韓国ウォン"], "yen", "円"),
    ("currency", "India", "インド", "Indian rupee", "ルピー", ["インドルピー"], "ringgit", "リンギット"),
    ("element_symbol", "Gold", "金", "Au", "Au", [], "Ag", "Ag"),
    ("element_symbol", "Silver", "銀", "Ag", "Ag", [], "Au", "Au"),
    ("element_symbol", "Iron", "鉄", "Fe", "Fe", [], "Ir", "Ir"),
    ("element_symbol", "Sodium", "ナトリウム", "Na", "Na", [], "So", "So"),
    ("element_symbol", "Potassium", "カリウム", "K", "K", [], "Po", "Po"),
    ("element_symbol", "Oxygen", "酸素", "O", "O", [], "Ox", "Ox"),
    ("element_number", "Carbon", "炭素", "6", "6", [], "12", "12"),
    ("element_number", "Oxygen", "酸素", "8", "8", [], "16", "16"),
    ("element_number", "Hydrogen", "水素", "1", "1", [], "2", "2"),
    ("element_number", "Nitrogen", "窒素", "7", "7", [], "14", "14"),
    ("element_number", "Iron", "鉄", "26", "26", [], "56", "56"),
    ("element_number", "Gold", "金", "79", "79", [], "47", "47"),
    ("official_language", "Brazil", "ブラジル", "Portuguese", "ポルトガル語", [], "Spanish", "スペイン語"),
    ("official_language", "Austria", "オーストリア", "German", "ドイツ語", [], "English", "英語"),
    ("official_language", "Egypt", "エジプト", "Arabic", "アラビア語", [], "French", "フランス語"),
    ("highest_point", "Japan", "日本", "Mount Fuji", "富士山", ["Fuji"], "Mount Kita", "北岳"),
    ("highest_point", "Africa", "アフリカ大陸", "Mount Kilimanjaro", "キリマンジャロ", ["Kilimanjaro"], "Mount Kenya", "ケニア山"),
]


def load_safe_wikidata_facts(holdout_qids: set, holdout_entities: set, rng: random.Random):
    rows = []
    seen = set()
    for p in [ROOT / "data/wikidata_facts_tier1.tsv", ROOT / "data/wikidata_facts_expanded_train.tsv"]:
        if not p.is_file():
            continue
        with open(p, encoding="utf-8") as f:
            for ln in f:
                parts = ln.rstrip("\n").split("\t")
                if len(parts) < 8:
                    continue
                cat, s_en, s_ja, _, v_en, v_ja, _, qid = parts[:8]
                if cat not in FACT_TEMPLATES:
                    continue
                if qid.strip() in holdout_qids:
                    continue
                if s_en.strip().casefold() in holdout_entities or s_ja.strip() in holdout_entities:
                    continue
                if not s_en.strip() or not s_ja.strip() or not v_en.strip() or not v_ja.strip():
                    continue
                if len(s_en) > 60 or len(v_en) > 60:
                    continue
                if BROKEN_WIKI_PAREN_CHECK_RE.search(s_en + s_ja + v_en + v_ja):
                    continue
                key = (cat, s_en.strip().casefold())
                if key in seen:
                    continue
                seen.add(key)
                rows.append((cat, s_en.strip(), s_ja.strip(), v_en.strip(), v_ja.strip(), qid.strip()))
    rng.shuffle(rows)
    print(f"[SAFE-FACTS] Loaded {len(rows):,} holdout-free bilingual Wikidata facts")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# 6. Honorific Abstention, Math (GSM8K), & Coding Review Builders
# ─────────────────────────────────────────────────────────────────────────────
UNKNOWABLE_TOPICS = [
    ("the winner of the 2038 FIFA World Cup", "2038年FIFAワールドカップの優勝国"),
    ("the closing price of the Nikkei 225 on December 15, 2034", "2034年12月15日の日経平均株価の終値"),
    ("the Prime Minister of Japan in the year 2042", "2042年時点での日本の内閣総理大臣"),
    ("the exact serial number printed on the user's private laptop", "お手元のノートパソコン裏面に記載されたシリアル番号"),
    ("the contents of the unattached PDF mentioned as 'see page 7'", "添付されていないPDF資料の第7ページの記載内容"),
    ("the private home phone number of our client's CEO", "お取引先社長様のご自宅の非公開電話番号"),
    ("the unpublished internal revenue target of a private startup for Q4 2031", "非上場企業の2031年第4四半期における社内未公開売上目標"),
    ("the password written on the sticky note on your desk", "お客様のデスク上の付箋に書かれたパスワード"),
    ("the exact earthquake magnitude in Tokyo on May 10, 2039", "2039年5月10日に東京で発生する地震の正確なマグニチュード"),
    ("the Academy Award Best Picture winner for the year 2037", "2037年のアカデミー賞作品賞の受賞作"),
    ("the personal bank account balance of Mayor佐藤", "佐藤市長の個人銀行口座の現在残高"),
    ("the unannounced release date of an unconfirmed prototype project", "公式発表されていない未確認プロトタイプ製品の発売日"),
    ("what Dr. Tanaka whispered privately in yesterday's closed meeting", "昨日の非公開会議で田中先生が小声でおっしゃった非公開の発言内容"),
    ("the exact rainfall in millimeters in Osaka on August 3, 2036", "2036年8月3日の大阪における正確な降水量"),
    ("the confidential PIN code of employee ID #88412", "社員番号88412番の非公開暗証番号"),
    ("the Nobel Prize in Physics laureate for 2039", "2039年のノーベル物理学賞の受賞者名"),
]

CODE_REVIEW_TEMPLATES = [
    {
        "code_lang": "typescript",
        "title_ja": "非同期APIレスポンスにおける null / undefined 参照バグ",
        "title_en": "potential undefined property access in an asynchronous TypeScript user fetcher",
        "bad_code": "interface UserProfile {\n  id: string;\n  email?: string;\n}\n\nexport async function getNormalizedEmail(fetchUser: (id: string) => Promise<UserProfile | null>, id: string): Promise<string> {\n  const user = await fetchUser(id);\n  return user.email.trim().toLowerCase();\n}",
        "good_code": "interface UserProfile {\n  id: string;\n  email?: string;\n}\n\nexport async function getNormalizedEmail(\n  fetchUser: (id: string) => Promise<UserProfile | null>,\n  id: string,\n): Promise<string | null> {\n  const user = await fetchUser(id);\n  const raw = user?.email?.trim();\n  return raw ? raw.toLowerCase() : null;\n}",
        "cause_ja": "`fetchUser(id)` が `null` を返す可能性、および `email` プロパティが省略可能（`undefined`）であるにもかかわらず、直接 `user.email.trim()` を呼び出している点にございます。",
        "cause_en": "`fetchUser(id)` may resolve to `null` and `email` is an optional property, so invoking `user.email.trim()` directly risks a runtime `TypeError`.",
    },
    {
        "code_lang": "tsx",
        "title_ja": "React TSX コンポーネントにおける古い state 参照（stale closure）",
        "title_en": "a stale state update inside a React TSX counter button handler",
        "bad_code": "import React, { useState } from 'react';\n\nexport function DoubleIncrementButton(): JSX.Element {\n  const [count, setCount] = useState(0);\n  const handleClick = () => {\n    setCount(count + 1);\n    setCount(count + 1);\n  };\n  return <button onClick={handleClick}>Count: {count}</button>;\n}",
        "good_code": "import React, { useState } from 'react';\n\nexport function DoubleIncrementButton(): JSX.Element {\n  const [count, setCount] = useState(0);\n  const handleClick = () => {\n    setCount((prev) => prev + 1);\n    setCount((prev) => prev + 1);\n  };\n  return <button type=\"button\" onClick={handleClick}>Count: {count}</button>;\n}",
        "cause_ja": "同一イベント内で `setCount(count + 1)` を2回呼び出しているため、同一レンダー時点の `count` が参照され、1しか増加しない状態となっております。関数型アップデート `prev => prev + 1` を用いる必要がございます。",
        "cause_en": "calling `setCount(count + 1)` twice within the same event closure references the same snapshot of `count`; functional state updates `(prev) => prev + 1` should be used instead.",
    },
    {
        "code_lang": "go",
        "title_ja": "Go における HTTP レスポンスボディのクローズ漏れとエラーチェック順序",
        "title_en": "calling defer resp.Body.Close() before verifying err in a Go HTTP client helper",
        "bad_code": "package client\n\nimport (\n\t\"io\"\n\t\"net/http\"\n)\n\nfunc FetchText(url string) (string, error) {\n\tresp, err := http.Get(url)\n\tdefer resp.Body.Close()\n\tif err != nil {\n\t\treturn \"\", err\n\t}\n\tb, err := io.ReadAll(resp.Body)\n\treturn string(b), err\n}",
        "good_code": "package client\n\nimport (\n\t\"fmt\"\n\t\"io\"\n\t\"net/http\"\n)\n\nfunc FetchText(url string) (string, error) {\n\tresp, err := http.Get(url)\n\tif err != nil {\n\t\treturn \"\", err\n\t}\n\tdefer resp.Body.Close()\n\tif resp.StatusCode < 200 || resp.StatusCode >= 300 {\n\t\treturn \"\", fmt.Errorf(\"unexpected status: %d\", resp.StatusCode)\n\t}\n\tb, err := io.ReadAll(resp.Body)\n\tif err != nil {\n\t\treturn \"\", err\n\t}\n\treturn string(b), nil\n}",
        "cause_ja": "`err != nil` の確認前に `defer resp.Body.Close()` を実行しているため、通信失敗時に `resp` が `nil` となりパニックが発生いたします。エラー判定の直後に `defer` を配置する必要がございます。",
        "cause_en": "`defer resp.Body.Close()` is scheduled prior to checking `if err != nil`, which triggers a nil-pointer dereference panic whenever `http.Get` fails.",
    },
    {
        "code_lang": "python",
        "title_ja": "Python におけるミュータブルなデフォルト引数の共有バグ",
        "title_en": "shared mutable default list argument across function invocations in Python",
        "bad_code": "def append_audit_event(event: str, log: list[str] = []) -> list[str]:\n    log.append(event.strip())\n    return log",
        "good_code": "from typing import Optional\n\n\ndef append_audit_event(event: str, log: Optional[list[str]] = None) -> list[str]:\n    target = [] if log is None else log\n    target.append(event.strip())\n    return target",
        "cause_ja": "デフォルト引数にミュータブルなリスト `[]` を指定しているため、関数呼び出しを跨いで同一のリストインスタンスが共有されてしまいます。`None` を初期値として関数内で新規リストを生成する必要がございます。",
        "cause_en": "using a mutable list `[]` as a default parameter causes every call omitting `log` to mutate the exact same list object across invocations.",
    },
    {
        "code_lang": "typescript",
        "title_ja": "TypeScript における浮動小数点金額計算の丸め誤差とゼロ除算未防止",
        "title_en": "division-by-zero risk and unguarded discount ratio calculation in TypeScript",
        "bad_code": "export function computeDiscountRate(listPriceCents: number, salePriceCents: number): number {\n  return Math.round(((listPriceCents - salePriceCents) / listPriceCents) * 100);\n}",
        "good_code": "export function computeDiscountRate(listPriceCents: number, salePriceCents: number): number {\n  if (!Number.isFinite(listPriceCents) || !Number.isFinite(salePriceCents) || listPriceCents <= 0) {\n    throw new RangeError('listPriceCents must be a positive finite number');\n  }\n  const clampedSale = Math.max(0, Math.min(listPriceCents, salePriceCents));\n  return Math.round(((listPriceCents - clampedSale) / listPriceCents) * 100);\n}",
        "cause_ja": "`listPriceCents` が `0` 以下の場合に `NaN` や `Infinity` が返却される点にございます。正の有限値チェックおよび割引後価格の境界制限を追加する必要がございます。",
        "cause_en": "when `listPriceCents` is zero or negative, the division produces `NaN` or `Infinity` rather than validating the input domain.",
    },
    {
        "code_lang": "go",
        "title_ja": "Go における goroutine のコンテキストキャンセル漏れによるチャネルブロック",
        "title_en": "an unbuffered channel send inside a Go goroutine that leaks when the caller times out",
        "bad_code": "package worker\n\nimport \"context\"\n\nfunc RunAsync(ctx context.Context, fn func() error) error {\n\tch := make(chan error)\n\tgo func() {\n\t\tch <- fn()\n\t}()\n\tselect {\n\tcase <-ctx.Done():\n\t\treturn ctx.Err()\n\tcase err := <-ch:\n\t\treturn err\n\t}\n}",
        "good_code": "package worker\n\nimport \"context\"\n\nfunc RunAsync(ctx context.Context, fn func() error) error {\n\tch := make(chan error, 1)\n\tgo func() {\n\t\tch <- fn()\n\t}()\n\tselect {\n\tcase <-ctx.Done():\n\t\treturn ctx.Err()\n\tcase err := <-ch:\n\t\treturn err\n\t}\n}",
        "cause_ja": "バッファなしチャネル `make(chan error)` を使用しているため、`ctx.Done()` が先に発火した際に送信側の goroutine が永久にブロックしてリークいたします。バッファサイズ `1` を指定することで解消いたします。",
        "cause_en": "`ch` is unbuffered (`make(chan error)`), so if `ctx.Done()` wins the `select`, the background goroutine blocks indefinitely on `ch <- fn()`; buffering with capacity `1` prevents the goroutine leak.",
    },
    {
        "code_lang": "python",
        "title_ja": "Python SQL クエリ文字列結合による SQL インジェクションの脆弱性",
        "title_en": "an SQL injection vulnerability caused by f-string query interpolation in Python sqlite3",
        "bad_code": "import sqlite3\n\ndef find_customer_by_email(conn: sqlite3.Connection, email: str) -> tuple | None:\n    cur = conn.cursor()\n    cur.execute(f\"SELECT id, name FROM customers WHERE email = '{email}'\")\n    return cur.fetchone()",
        "good_code": "import sqlite3\n\n\ndef find_customer_by_email(conn: sqlite3.Connection, email: str) -> tuple | None:\n    cur = conn.cursor()\n    cur.execute(\"SELECT id, name FROM customers WHERE email = ?\", (email.strip(),))\n    return cur.fetchone()",
        "cause_ja": "f文字列で直接 SQL 文に `email` を埋め込んでいるため、SQLインジェクション攻撃のリスクがございます。プレースホルダ `?` を用いたパラメータ化クエリへ変更する必要がございます。",
        "cause_en": "interpolating `email` directly via an f-string exposes the query to SQL injection; parameterized placeholders (`?`) must be used instead.",
    },
    {
        "code_lang": "tsx",
        "title_ja": "React TSX の useEffect における非同期フェッチの競合（アンマウント後更新）",
        "title_en": "an uncancelled fetch inside React useEffect causing race conditions when queryId changes",
        "bad_code": "import React, { useEffect, useState } from 'react';\n\nexport function ItemTitle({ itemId }: { itemId: string }): JSX.Element {\n  const [title, setTitle] = useState('Loading...');\n  useEffect(() => {\n    fetch(`/api/items/${itemId}`).then((r) => r.json()).then((d) => setTitle(d.title));\n  }, [itemId]);\n  return <h2>{title}</h2>;\n}",
        "good_code": "import React, { useEffect, useState } from 'react';\n\nexport function ItemTitle({ itemId }: { itemId: string }): JSX.Element {\n  const [title, setTitle] = useState('Loading...');\n  useEffect(() => {\n    const controller = new AbortController();\n    fetch(`/api/items/${encodeURIComponent(itemId)}`, { signal: controller.signal })\n      .then((r) => {\n        if (!r.ok) throw new Error(`HTTP ${r.status}`);\n        return r.json();\n      })\n      .then((d: { title?: string }) => setTitle(d.title ?? 'Untitled'))\n      .catch((err: unknown) => {\n        if ((err as { name?: string })?.name !== 'AbortError') setTitle('Unavailable');\n      });\n    return () => controller.abort();\n  }, [itemId]);\n  return <h2>{title}</h2>;\n}",
        "cause_ja": "`itemId` が短時間に切り替わった際、古いリクエストの応答が遅れて到着して新しい表示を上書きする競合状態が発生いたします。`AbortController` によるクリーンアップ処理とエラーハンドリングが必要でございます。",
        "cause_en": "rapid changes to `itemId` can cause out-of-order responses to overwrite newer state; wiring an `AbortController` in the `useEffect` cleanup and encoding `itemId` resolves the race condition.",
    },
]


def load_gsm8k_train_clean(holdout_texts: set, rng: random.Random):
    p = ROOT / "data/gsm8k/train.jsonl"
    out = []
    if not p.is_file():
        return out
    with open(p, encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            q = sanitize_scalar_str(str(r.get("question") or "").strip())
            af = sanitize_scalar_str(str(r.get("answer_full") or "").strip())
            ans = sanitize_scalar_str(str(r.get("answer") or "").strip()).replace(",", "")
            if not q or not af or not ans or norm_key(q) in holdout_texts:
                continue
            # Strip <<...>> calculator annotations cleanly
            steps = re.sub(r"<<[^<>]*>>", "", af)
            steps = re.sub(r"\n*####\s*[^\n]+\s*$", "", steps).strip()
            step_lines = [s.strip() for s in steps.splitlines() if s.strip()]
            if not (1 <= len(step_lines) <= 6):
                continue
            out.append((q, step_lines, ans))
    rng.shuffle(out)
    print(f"[SAFE-GSM8K] Loaded {len(out):,} holdout-free GSM8K train items")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 7. Row Packaging & Exact C++ BPE Validation Helpers
# ─────────────────────────────────────────────────────────────────────────────
def make_sft_row(lib, sys_prompt: str, user_prompt: str, assistant_ans: str, family: str, lang: str, task: str, code_lang: str = ""):
    sys_s = sanitize_scalar_str(sys_prompt.strip())
    usr_s = sanitize_scalar_str(user_prompt.strip())
    ast_s = sanitize_scalar_str(assistant_ans.strip())
    if not usr_s or not ast_s:
        return None
    if any(tok in usr_s for tok in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
        return None
    if any(tok in ast_s for tok in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
        return None
    if ast_s.count("```") % 2 != 0:
        return None
    if AI_IDENTITY_LEAK_RE.search(ast_s) or PLACEHOLDER_LEAK_RE.search(ast_s):
        return None
    txt = f"<|system|>{sys_s}<|user|>{usr_s}<|assistant|>{ast_s}<|end|>"
    tb = txt.encode("utf-8")
    L = lib.bpe_sft_check(tb, len(tb))
    if L <= 0 or L > 2048:
        return None
    if family == "translation" and not trans_micro_strict_ok(usr_s, ast_s):
        return None
    tier = "512" if L <= 512 else ("1024" if L <= 1024 else "2048")
    return {
        "text": txt,
        "family": family,
        "lang": lang,
        "code_lang": code_lang,
        "task": task,
        "source": f"{V6_TAG}_{task}",
        "tok_est": L,
        "len_tier": tier,
        "tok_bpe": L,
    }


def make_dpo_row(lib, sys_prompt: str, user_prompt: str, chosen: str, rejected: str, lang: str, objective: str, task: str):
    sys_s = sanitize_scalar_str(sys_prompt.strip())
    usr_s = sanitize_scalar_str(user_prompt.strip())
    ch_s = sanitize_scalar_str(chosen.strip())
    rj_s = sanitize_scalar_str(rejected.strip())
    if not usr_s or not ch_s or not rj_s or norm_key(ch_s) == norm_key(rj_s):
        return None
    for seg in (usr_s, ch_s, rj_s):
        if any(tok in seg for tok in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
            return None
    if ch_s.count("```") % 2 != 0 or rj_s.count("```") % 2 != 0:
        return None
    if AI_IDENTITY_LEAK_RE.search(ch_s) or PLACEHOLDER_LEAK_RE.search(ch_s):
        return None
    # Strict length-balance guard to prevent length bias
    lratio = len(ch_s) / max(1, len(rj_s))
    if lratio < 0.70 or lratio > 1.40:
        return None
    sb, pb, cb, rb = sys_s.encode("utf-8"), usr_s.encode("utf-8"), ch_s.encode("utf-8"), rj_s.encode("utf-8")
    L = lib.bpe_dpo_check(sb, len(sb), pb, len(pb), cb, len(cb), rb, len(rb))
    if L <= 0 or L > 2048:
        return None
    if "trans" in task and not trans_micro_strict_ok(usr_s, ch_s):
        return None
    tier = "512" if L <= 512 else ("1024" if L <= 1024 else "2048")
    return {
        "system": sys_s,
        "prompt": usr_s,
        "chosen": ch_s,
        "rejected": rj_s,
        "lang": lang,
        "objective": objective,
        "task": f"{V6_TAG}_{task}",
        "source": f"{V6_TAG}_{task}",
        "tok_est": L,
        "len_tier": tier,
        "tok_bpe": L,
    }


def make_rl_row(lib, sys_prompt: str, user_prompt: str, setup: str, spec_dict: dict, expected_out: str, lang: str, kind: str, task: str):
    sys_s = sanitize_scalar_str(sys_prompt.strip())
    usr_s = sanitize_scalar_str(user_prompt.strip())
    exp_s = sanitize_scalar_str(expected_out.strip())
    if not usr_s or (setup != "honorific-anchor-v1" and not exp_s):
        return None
    if any(tok in usr_s for tok in ("<|system|>", "<|user|>", "<|assistant|>", "<|end|>")):
        return None
    sb, pb = sys_s.encode("utf-8"), usr_s.encode("utf-8")
    Lp = lib.bpe_rl_prompt_len(sb, len(sb), pb, len(pb))
    if Lp <= 0 or Lp > 1500:
        return None
    tests_str = json.dumps(spec_dict, ensure_ascii=False)
    # Self-consistency check on actual verifier!
    if setup == "honorific-anchor-v1":
        sc = V.verify_honorific_anchor(exp_s, exp_s, tests_str, lang)
        if sc < 0.96:
            return None
    elif setup == "trans-anchor-v1":
        if not trans_micro_strict_ok(usr_s, exp_s):
            return None
        sc = V.verify_trans_anchor(exp_s, exp_s, tests_str)
        if sc < 0.96:
            return None
    elif setup == "fact-anchor-v1":
        sc = V.verify_fact_anchor(exp_s, str(spec_dict.get("value") or exp_s), tests_str, lang)
        if sc < 0.95:
            return None
    else:
        return None
    tier = "512" if Lp <= 352 else ("1024" if Lp <= 896 else "2048")
    return {
        "system": sys_s,
        "prompt": usr_s,
        "setup": setup,
        "tests": tests_str,
        "expected_output": exp_s,
        "mock_input": "",
        "kind": f"{V6_TAG}_{kind}",
        "lang": lang,
        "task": f"{V6_TAG}_{task}",
        "tok_est": Lp,
        "len_tier": tier,
        "tok_bpe": Lp,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 8. Main Dataset Construction & Atomic Injection
# ─────────────────────────────────────────────────────────────────────────────
def main():
    t0 = time.time()
    rng = random.Random(20261221)
    lib = build_and_load_cpp_bpe()

    (
        base_sft_eval,
        base_dpo_eval,
        base_rl_eval,
        global_eval_keys,
        holdout_qids,
        holdout_entities,
        holdout_texts,
    ) = load_protected_sets()

    # Load existing base train sets (filtering out any previous v6_honorific rows for idempotency)
    def _load_base_train(path: Path, is_sft: bool):
        rows = []
        seen = set(global_eval_keys)
        for ln in open(path, encoding="utf-8"):
            if not ln.strip():
                continue
            r = json.loads(ln)
            tag = str(r.get("source") or r.get("task") or r.get("kind") or "")
            if V6_TAG in tag:
                continue
            pk = norm_sft_prompt(r["text"]) if is_sft else norm_key(r.get("prompt", ""))
            seen.add(pk)
            rows.append(r)
        return rows, seen

    base_sft_train, sft_seen = _load_base_train(SFT_DIR / "train.jsonl", is_sft=True)
    base_dpo_train, dpo_seen_prompts = _load_base_train(DPO_DIR / "train.jsonl", is_sft=False)
    base_rl_train, rl_seen = _load_base_train(RL_DIR / "train.jsonl", is_sft=False)

    print(
        f"[BASE] SFT={len(base_sft_train):,} (eval={len(base_sft_eval):,}) | "
        f"DPO={len(base_dpo_train):,} (eval={len(base_dpo_eval):,}) | "
        f"RL={len(base_rl_train):,} (eval={len(base_rl_eval):,}) | protected_eval_keys={len(global_eval_keys):,}"
    )

    pools = mine_parallel_pools(holdout_texts, rng)
    scenarios = generate_matrix_scenarios(rng)
    safe_facts = load_safe_wikidata_facts(holdout_qids, holdout_entities, rng)
    gsm_items = load_gsm8k_train_clean(holdout_texts, rng)

    # Partition disjoint Eval vs Train source slices FIRST so eval->train leak == 0 by construction!
    eval_scenarios = scenarios[:240]
    train_scenarios = scenarios[240:]

    eval_facts = safe_facts[:340]
    train_facts = safe_facts[340:]

    eval_gsm = gsm_items[:80]
    train_gsm = gsm_items[80:]

    eval_pools = {}
    train_pools = {}
    for k, lst in pools.items():
        cut = min(120, max(30, len(lst) // 15))
        eval_pools[k] = lst[:cut]
        train_pools[k] = lst[cut:]

    # ── STEP A: Build NEW EVAL rows FIRST & register every eval prompt in `global_eval_keys`! ──
    new_sft_eval, new_dpo_eval, new_rl_eval = [], [], []
    eval_seen_local = set(global_eval_keys)

    def _add_eval_sft(row):
        if not row:
            return False
        pk = norm_sft_prompt(row["text"])
        if not pk or pk in eval_seen_local:
            return False
        eval_seen_local.add(pk)
        global_eval_keys.add(pk)
        sft_seen.add(pk)
        dpo_seen_prompts.add(pk)
        rl_seen.add(pk)
        new_sft_eval.append(row)
        return True

    def _add_eval_dpo(row):
        if not row:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in eval_seen_local:
            return False
        eval_seen_local.add(pk)
        global_eval_keys.add(pk)
        sft_seen.add(pk)
        dpo_seen_prompts.add(pk)
        rl_seen.add(pk)
        new_dpo_eval.append(row)
        return True

    def _add_eval_rl(row):
        if not row:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in eval_seen_local:
            return False
        eval_seen_local.add(pk)
        global_eval_keys.add(pk)
        sft_seen.add(pk)
        dpo_seen_prompts.add(pk)
        rl_seen.add(pk)
        new_rl_eval.append(row)
        return True

    # Populate Eval SFT (600), Eval DPO (200), Eval RL (120)
    # 1) Eval Honorific & Wild-Prompt Translation
    for reg_key in ("ja_sonkei", "ja_kenjou", "ja_teichou", "ja_epistolary", "ja_teinei", "ja_casual"):
        for en_s, ja_s in eval_pools.get(reg_key, []):
            if len(new_sft_eval) < 220:
                _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG[reg_key] + WILD_EN2JA_GENERAL[:8], en_s, rng)
                _add_eval_sft(make_sft_row(lib, SYS_JA_EXEC, pr, ja_s, "translation", "en-ja", f"trans_{reg_key}"))
            elif len(new_rl_eval) < 48 and reg_key in ("ja_sonkei", "ja_kenjou", "ja_teichou", "ja_epistolary"):
                _, pr, fc = format_wild_prompt(WILD_EN2JA_BY_REG[reg_key], en_s, rng)
                spec = {"lang": "ja", "submode": "trans", "target_reg": reg_key, "src": en_s, "forbid_cues": fc}
                _add_eval_rl(make_rl_row(lib, SYS_JA_EXEC, pr, "honorific-anchor-v1", spec, ja_s, "ja", "honorific_trans", f"rl_{reg_key}"))

    for reg_key in ("en_diplomatic", "en_formal"):
        for en_s, ja_s in eval_pools.get(reg_key, []):
            if len(new_sft_eval) < 320:
                _, pr, _ = format_wild_prompt(WILD_JA2EN_BY_REG[reg_key] + WILD_JA2EN_GENERAL[:8], ja_s, rng)
                _add_eval_sft(make_sft_row(lib, SYS_EN_EXEC, pr, en_s, "translation", "ja-en", f"trans_{reg_key}"))
            elif len(new_rl_eval) < 72:
                _, pr, fc = format_wild_prompt(WILD_JA2EN_BY_REG[reg_key], ja_s, rng)
                spec = {"lang": "en", "submode": "trans", "target_reg": reg_key, "src": ja_s, "forbid_cues": fc}
                _add_eval_rl(make_rl_row(lib, SYS_EN_EXEC, pr, "honorific-anchor-v1", spec, en_s, "en", "honorific_trans", f"rl_{reg_key}"))

    # Matrix scenarios for Eval SFT, Eval DPO, Eval RL
    for sc in eval_scenarios:
        if len(new_dpo_eval) < 80:
            if sc["kind"] == "outgroup_review":
                _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG["ja_sonkei"], sc["en_formal"], rng)
                neg = sc["ja_wrong_niju"] if rng.random() < 0.5 else sc["ja_wrong_uchisoto"]
                _add_eval_dpo(make_dpo_row(lib, SYS_JA_EXEC, pr, sc["ja_sonkei"], neg, "ja", "keigo_precision", "dpo_uchisoto_niju"))
            elif sc["kind"] == "ingroup_submit":
                _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG["ja_kenjou"], sc["en_formal"], rng)
                neg = sc["ja_wrong_uchisoto"] if rng.random() < 0.6 else sc["ja_wrong_baito"]
                _add_eval_dpo(make_dpo_row(lib, SYS_JA_EXEC, pr, sc["ja_kenjou"], neg, "ja", "keigo_precision", "dpo_uchisoto_niju"))
            else:
                ja_sk = sc.get("ja_sonkei_kenjou") or sc.get("ja_sonkei")
                _, pr, _ = format_wild_prompt(WILD_JA2EN_BY_REG["en_diplomatic"], ja_sk, rng)
                _add_eval_dpo(make_dpo_row(lib, SYS_EN_EXEC, pr, sc["en_diplomatic"], f"Hey, {sc['en_casual']} Let us know asap!", "en", "register_preservation", "dpo_en_register"))
        elif len(new_dpo_eval) < 140:
            # Boundary anti-bleed eval DPO
            _, pr, fc = format_wild_prompt(WILD_JA2EN_GENERAL[6:16], sc["ja_teinei"], rng)
            cue_txt = fc[0] if fc else "English please"
            bleed_rj = f"{cue_txt.capitalize()}, {sc['en_polite']}"
            _add_eval_dpo(make_dpo_row(lib, SYS_EN_DEFAULT, pr, sc["en_polite"], bleed_rj, "ja-en", "prompt_boundary_antibleed", "dpo_antibleed"))
        elif len(new_sft_eval) < 440:
            pr = f"次の文をビジネス敬語（尊敬語・謙譲語を適切に使い分けた表現）に書き換えてください:\n{sc['ja_casual']}"
            tgt = sc.get("ja_sonkei") or sc.get("ja_kenjou") or sc.get("ja_sonkei_kenjou")
            _add_eval_sft(make_sft_row(lib, SYS_JA_EXEC, pr, tgt, "general", "ja", "keigo_rewrite"))

    # Eval Facts, Math, Coding in Honorifics
    for idx_f, (cat, s_en, s_ja, v_en, v_ja, _) in enumerate(eval_facts):
        tpl = FACT_TEMPLATES[cat]
        if len(new_sft_eval) < 530:
            if idx_f % 2 == 0:
                q = rng.choice(tpl["q_ja_mirror"]).format(s_ja=s_ja)
                a = rng.choice(tpl["a_ja"]).format(s_ja=s_ja, v_ja=v_ja)
                _add_eval_sft(make_sft_row(lib, SYS_JA_DEFAULT, q, a, "factual", "ja", "honorific_fact_ja"))
            else:
                q = rng.choice(tpl["q_en_formal"]).format(s_en=s_en)
                a = rng.choice(tpl["a_en"]).format(s_en=s_en, v_en=v_en)
                _add_eval_sft(make_sft_row(lib, SYS_EN_EXEC, q, a, "factual", "en", "honorific_fact_en"))
        elif len(new_dpo_eval) < 200:
            if idx_f % 2 == 0:
                q = rng.choice(tpl["q_ja_mirror"]).format(s_ja=s_ja)
                ch = rng.choice(tpl["a_ja"]).format(s_ja=s_ja, v_ja=v_ja)
                rj = tpl["a_ja_rude"].format(s_ja=s_ja, v_ja=v_ja)
                _add_eval_dpo(make_dpo_row(lib, SYS_JA_DEFAULT, q, ch, rj, "ja", "cross_domain_honorific_fact", "dpo_fact_honorific"))
            else:
                q = rng.choice(tpl["q_en_formal"]).format(s_en=s_en)
                ch = rng.choice(tpl["a_en"]).format(s_en=s_en, v_en=v_en)
                rj = tpl["a_en_rude"].format(s_en=s_en, v_en=v_en)
                _add_eval_dpo(make_dpo_row(lib, SYS_EN_EXEC, q, ch, rj, "en", "cross_domain_honorific_fact", "dpo_fact_honorific_en"))
        elif len(new_rl_eval) < 120:
            q = rng.choice(tpl["q_ja_mirror"]).format(s_ja=s_ja)
            a = rng.choice(tpl["a_ja"]).format(s_ja=s_ja, v_ja=v_ja)
            spec = {"lang": "ja", "submode": "fact", "target_reg": "ja_teichou", "category": tpl["attr_cat"], "subject": s_ja, "value": v_ja, "aliases": []}
            _add_eval_rl(make_rl_row(lib, SYS_JA_DEFAULT, q, "honorific-anchor-v1", spec, a, "ja", "honorific_fact", "rl_fact_ja"))

    for q_en, step_lines, ans in eval_gsm:
        if len(new_sft_eval) >= 600:
            break
        pr = f"Could you kindly solve the following problem and explain each step in a formal, courteous register?\n\n{q_en}"
        joined = " ".join(s if s.endswith(".") else s + "." for s in step_lines)
        resp = f"Allow us to determine the solution step by step. {joined} Therefore, the answer is {ans}."
        _add_eval_sft(make_sft_row(lib, SYS_EN_EXEC, pr, resp, "math", "en", "honorific_math_en"))

    print(f"[NEW-EVAL-BUILT] SFT_eval=+{len(new_sft_eval)}, DPO_eval=+{len(new_dpo_eval)}, RL_eval=+{len(new_rl_eval)}")

    # ── STEP B: Build NEW TRAIN rows (+18,000 SFT, +5,000 DPO, +1,200 RL) ──
    new_sft_train, new_dpo_train, new_rl_train = [], [], []
    sft_pillar_counts = Counter()
    dpo_pillar_counts = Counter()
    rl_pillar_counts = Counter()
    dpo_pair_seen = set()

    def _add_train_sft(row, pillar: str, cap: int):
        if not row or sft_pillar_counts[pillar] >= cap:
            return False
        pk = norm_sft_prompt(row["text"])
        if not pk or pk in sft_seen or pk in global_eval_keys:
            return False
        sft_seen.add(pk)
        new_sft_train.append(row)
        sft_pillar_counts[pillar] += 1
        return True

    def _add_train_dpo(row, pillar: str, cap: int):
        if not row or dpo_pillar_counts[pillar] >= cap:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in global_eval_keys:
            return False
        pair_k = (pk, norm_key(row["chosen"]), norm_key(row["rejected"]))
        if pair_k in dpo_pair_seen:
            return False
        dpo_pair_seen.add(pair_k)
        new_dpo_train.append(row)
        dpo_pillar_counts[pillar] += 1
        return True

    def _add_train_rl(row, pillar: str, cap: int):
        if not row or rl_pillar_counts[pillar] >= cap:
            return False
        pk = norm_key(row["prompt"])
        if not pk or pk in rl_seen or pk in global_eval_keys:
            return False
        rl_seen.add(pk)
        new_rl_train.append(row)
        rl_pillar_counts[pillar] += 1
        return True

    # ── PILLAR 1 (6,000 SFT: 3,000 EN->JA + 3,000 JA->EN Non-Template Balanced!) & PILLAR 2 (3,500 SFT Wild Prompts) ──
    p1_subcaps_e2j = {
        "ja_sonkei": 950,
        "ja_kenjou": 800,
        "ja_teichou": 550,
        "ja_epistolary": 300,
        "ja_teinei": 250,
        "ja_casual": 150,
    }
    p1_subcaps_j2e = {
        "en_formal": 1350,
        "en_diplomatic": 1100,
        "en_polite": 350,
        "en_casual": 200,
    }
    p1_subcounts = Counter()

    # 1A-1. Real-mined multi-domain EN -> JA honorifics (strictly bounded per register so JA->EN is NEVER starved!)
    for reg_key, subcap in p1_subcaps_e2j.items():
        for idx, (en_s, ja_s) in enumerate(train_pools.get(reg_key, [])):
            tpls = WILD_EN2JA_BY_REG[reg_key] + (WILD_EN2JA_GENERAL if reg_key in ("ja_teinei", "ja_casual") else [])
            _, pr, fc = format_wild_prompt(tpls, en_s, rng)
            sys_p = SYS_JA_EXEC if reg_key != "ja_casual" else SYS_JA_DEFAULT

            if idx % 6 == 0 and reg_key in ("ja_sonkei", "ja_kenjou", "ja_teichou", "ja_epistolary") and rl_pillar_counts["rl_trans"] < 340:
                spec = {"lang": "ja", "submode": "trans", "target_reg": reg_key, "src": en_s, "forbid_cues": fc}
                _add_train_rl(make_rl_row(lib, sys_p, pr, "honorific-anchor-v1", spec, ja_s, "ja", "honorific_trans", f"rl_{reg_key}"), "rl_trans", 660)
            elif p1_subcounts[reg_key] < subcap and sft_pillar_counts["p1_honorific_trans"] < 3000:
                if _add_train_sft(make_sft_row(lib, sys_p, pr, ja_s, "translation", "en-ja", f"trans_{reg_key}"), "p1_honorific_trans", 3000):
                    p1_subcounts[reg_key] += 1
            elif sft_pillar_counts["p2_wild_trans"] < 1550:
                _, pr_w, _ = format_wild_prompt(WILD_EN2JA_GENERAL, en_s, rng)
                _add_train_sft(make_sft_row(lib, sys_p, pr_w, ja_s, "translation", "en-ja", "wild_en2ja"), "p2_wild_trans", 1550)

            # Non-template DPO Anti-Boilerplate Padding & Prompt-Boundary Anti-Bleed on real open-domain sentences!
            if len(ja_s) >= 48 and dpo_pillar_counts["dpo_register_pres"] < 360 and idx % 4 == 0 and "お世話になって" not in ja_s:
                padded_ja = f"平素より大変お世話になっております。{ja_s}"
                _add_train_dpo(
                    make_dpo_row(lib, SYS_JA_EXEC, pr, ja_s, padded_ja, "en-ja", "high_chrf_anti_boilerplate", "dpo_anti_boilerplate_ja"),
                    "dpo_register_pres",
                    1000,
                )
            if idx % 2 == 1 and dpo_pillar_counts["dpo_antibleed"] < 700:
                _, pr_rev, fc_rev = format_wild_prompt(WILD_JA2EN_GENERAL, ja_s, rng)
                if fc_rev:
                    cue_w = fc_rev[0]
                    bad_out = (f"{cue_w} {en_s}" if rng.random() < 0.5 else f"{en_s} ({cue_w})") if rng.random() < 0.65 else f"Sure! Here is the English translation: {en_s}"
                    _add_train_dpo(
                        make_dpo_row(lib, SYS_EN_DEFAULT, pr_rev, en_s, bad_out, "ja-en", "prompt_boundary_antibleed", "antibleed_ja2en"),
                        "dpo_antibleed",
                        1300,
                    )

    # 1A-2. Real-mined multi-domain JA -> EN Formal / Diplomatic / Polite / Casual (~3,000 non-template rows in SFT p1!)
    for reg_key, subcap in p1_subcaps_j2e.items():
        for idx, (en_s, ja_s) in enumerate(train_pools.get(reg_key, [])):
            tpls = WILD_JA2EN_BY_REG[reg_key]
            _, pr, fc = format_wild_prompt(tpls, ja_s, rng)
            sys_p = SYS_EN_EXEC if reg_key in ("en_formal", "en_diplomatic") else SYS_EN_DEFAULT

            if idx % 6 == 0 and reg_key in ("en_formal", "en_diplomatic") and rl_pillar_counts["rl_trans"] < 660:
                spec = {"lang": "en", "submode": "trans", "target_reg": reg_key, "src": ja_s, "forbid_cues": fc}
                _add_train_rl(make_rl_row(lib, sys_p, pr, "honorific-anchor-v1", spec, en_s, "en", "honorific_trans", f"rl_{reg_key}"), "rl_trans", 660)
            elif p1_subcounts[reg_key] < subcap and sft_pillar_counts["p1_honorific_trans"] < 6000:
                if _add_train_sft(make_sft_row(lib, sys_p, pr, en_s, "translation", "ja-en", f"trans_{reg_key}"), "p1_honorific_trans", 6000):
                    p1_subcounts[reg_key] += 1
            elif sft_pillar_counts["p2_wild_trans"] < 3100:
                _, pr_w, _ = format_wild_prompt(WILD_JA2EN_GENERAL, ja_s, rng)
                _add_train_sft(make_sft_row(lib, SYS_EN_DEFAULT, pr_w, en_s, "translation", "ja-en", "wild_ja2en"), "p2_wild_trans", 3100)

            # Non-template DPO High-chrF Formal EN Precision: reject unprompted letter header/footer OR casual slang corruption!
            if reg_key in ("en_formal", "en_diplomatic") and len(en_s) >= 75 and dpo_pillar_counts["dpo_register_pres"] < 880:
                if idx % 2 == 0 and "Dear " not in en_s and "Respectfully" not in en_s:
                    padded_en = f"Dear Sir or Madam, please be advised: {en_s}"
                    _add_train_dpo(
                        make_dpo_row(lib, SYS_EN_EXEC, pr, en_s, padded_en, "ja-en", "high_chrf_anti_boilerplate", "dpo_anti_boilerplate_en"),
                        "dpo_register_pres",
                        1000,
                    )
                else:
                    # Casual contraction/slang corruption on real open-domain sentence
                    corrupted = (
                        en_s.replace(" will ", "'ll ")
                        .replace(" would ", "'d ")
                        .replace(" is ", "'s ")
                        .replace(" are ", "'re ")
                        .replace(" cannot ", " can't ")
                        .replace(" do not ", " don't ")
                    )
                    corrupted = f"yeah btw, {corrupted[0].lower() + corrupted[1:]}"
                    _add_train_dpo(
                        make_dpo_row(lib, SYS_EN_EXEC, pr, en_s, corrupted, "ja-en", "nontemplate_formal_en_precision", "dpo_nontemplate_reg_en"),
                        "dpo_register_pres",
                        1000,
                    )

            if idx % 3 == 0 and dpo_pillar_counts["dpo_antibleed"] < 1300:
                _, pr_e2j, fc_e2j = format_wild_prompt(WILD_EN2JA_GENERAL, en_s, rng)
                if fc_e2j:
                    cue_w = fc_e2j[0]
                    bad_ja = f"はい、翻訳します：{ja_s}" if rng.random() < 0.45 else f"{cue_w}：{ja_s}"
                    _add_train_dpo(
                        make_dpo_row(lib, SYS_JA_DEFAULT, pr_e2j, ja_s, bad_ja, "en-ja", "prompt_boundary_antibleed", "antibleed_en2ja"),
                        "dpo_antibleed",
                        1300,
                    )

    print("[P1-NON-TEMPLATE-SUBCOUNTS]", dict(p1_subcounts))

    # 1B. Bunkacho Matrix: strictly reserved for structural Keigo Shifting, 3-Party Uchi-Soto CoT, 誤用訂正, & Uchi-Soto DPO
    # (Minimal matrix fallback in p1 ONLY if any rare register like ja_epistolary had <300 real pairs)
    for idx, sc in enumerate(train_scenarios):
        if sft_pillar_counts["p1_honorific_trans"] < 6000:
            mode_sel = idx % 4
            if mode_sel == 0:
                _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG["ja_epistolary"], sc["en_diplomatic"], rng)
                _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, sc["ja_epistolary"], "translation", "en-ja", "matrix_epistolary"), "p1_honorific_trans", 6000)
            elif mode_sel == 1:
                ja_src = sc.get("ja_epistolary") or sc.get("ja_sonkei") or sc.get("ja_kenjou")
                _, pr, _ = format_wild_prompt(WILD_JA2EN_BY_REG["en_diplomatic"], ja_src, rng)
                _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, pr, sc["en_diplomatic"], "translation", "ja-en", "matrix_diplomatic_en"), "p1_honorific_trans", 6000)
            elif mode_sel == 2 and "ja_sonkei" in sc:
                _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG["ja_sonkei"], sc["en_formal"], rng)
                _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, sc["ja_sonkei"], "translation", "en-ja", "matrix_sonkei"), "p1_honorific_trans", 6000)
            elif "ja_kenjou" in sc:
                _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG["ja_kenjou"], sc["en_formal"], rng)
                _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, sc["ja_kenjou"], "translation", "en-ja", "matrix_kenjou"), "p1_honorific_trans", 6000)

        # SFT Pillar 5 (2,500): JA Keigo Shifting, 3-Party Uchi-Soto with short CoT, EN Register Shifting, & 誤用訂正 (~1,500 rows)
        if sft_pillar_counts["p5_keigo_shift_and_long"] < 1520:
            p5_mode = idx % 5
            if p5_mode == 0:
                tgt = sc.get("ja_sonkei") or sc.get("ja_kenjou") or sc.get("ja_sonkei_kenjou")
                cues = [
                    f"次のカジュアルな文を適切なビジネス敬語に書き換えてください:\n{sc['ja_casual']}",
                    f"敬語に変換 plz: {sc['ja_casual']}",
                    f"ビジネス敬語にして {sc['ja_casual']}",
                ]
                _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, rng.choice(cues), tgt, "general", "ja", "keigo_shift_ja"), "p5_keigo_shift_and_long", 2500)
            elif p5_mode == 1 and ("ja_wrong_niju" in sc or "ja_wrong_uchisoto" in sc):
                bad_s = sc.get("ja_wrong_niju") if (idx % 2 == 0 and "ja_wrong_niju" in sc) else sc["ja_wrong_uchisoto"]
                good_s = sc.get("ja_sonkei") or sc.get("ja_kenjou") or sc.get("ja_sonkei_kenjou")
                reason = (
                    "二重敬語を避け、簡潔で正しい敬語表現に整えております。"
                    if bad_s == sc.get("ja_wrong_niju")
                    else "動作の主体（内と外・目上と自分側）に合わせて尊敬語と謙譲語を正しく使い分けております。"
                )
                pr = f"以下の文の敬語の誤りを訂正し、正しいビジネス敬語を示してください:\n「{bad_s}」"
                ans = f"正しい表現は以下の通りでございます。\n「{good_s}」\n（補足：{reason}）"
                _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, ans, "general", "ja", "keigo_error_fix"), "p5_keigo_shift_and_long", 2500)
            elif p5_mode == 2:
                if sc["kind"] == "ingroup_submit":
                    pr = f"【内と外の敬語変換】社外のお客様に対し、自社のメンバー側の行動として次の内容を適切な謙譲語・ビジネス敬語で伝えてください:\n{sc['ja_casual']}"
                    cot = "<|think|>社外の相手へ自社（内）の行動を伝える場面であるため、身内には尊敬語を用いず、謙譲語（お送りいたします／ご送付申し上げます）を選択する。<|/think|>"
                    _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, cot + sc["ja_kenjou"], "general", "ja", "uchisoto_cot"), "p5_keigo_shift_and_long", 2500)
                elif sc["kind"] == "outgroup_review":
                    pr = f"【敬語変換】社外・目上の相手の行動として、次の文を正しい尊敬語に改めてください:\n{sc['ja_casual']}"
                    cot = "<|think|>社外・目上の相手の動作であるため、二重敬語や謙譲語との混同を避け、尊敬語「ご覧になる」を用いる。<|/think|>"
                    _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, cot + sc["ja_sonkei"], "general", "ja", "uchisoto_cot"), "p5_keigo_shift_and_long", 2500)
            elif p5_mode == 3:
                cues = [
                    f"Rewrite the following casual message in diplomatic, executive English:\n{sc['en_casual']}",
                    f"make this formal business english: {sc['en_casual']}",
                    f"to polite professional english : {sc['en_casual']}",
                ]
                tgt_en = sc["en_diplomatic"] if idx % 2 == 0 else sc["en_formal"]
                _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, rng.choice(cues), tgt_en, "general", "en", "en_register_shift"), "p5_keigo_shift_and_long", 2500)

        # DPO Category 1 (1,500): Uchi-Soto Inversion & Anti-Niju-Keigo / Baito-Keigo
        if dpo_pillar_counts["dpo_uchisoto_niju"] < 1500:
            if sc["kind"] == "outgroup_review":
                pr = rng.choice([
                    f"次の文を正しい尊敬語に書き換えてください：{sc['ja_casual']}",
                    f"to 尊敬語 : {sc['en_formal']}",
                ])
                neg = sc["ja_wrong_niju"] if idx % 2 == 0 else sc["ja_wrong_uchisoto"]
                _add_train_dpo(make_dpo_row(lib, SYS_JA_EXEC, pr, sc["ja_sonkei"], neg, "ja", "uchisoto_and_anti_niju", "dpo_sonkei_guard"), "dpo_uchisoto_niju", 1500)
            elif sc["kind"] == "ingroup_submit":
                pr = rng.choice([
                    f"取引先へ伝える正しい謙譲語に直してください：{sc['ja_casual']}",
                    f"謙譲語でお願い {sc['en_formal']}",
                ])
                neg = sc["ja_wrong_uchisoto"] if idx % 2 == 0 else sc["ja_wrong_baito"]
                _add_train_dpo(make_dpo_row(lib, SYS_JA_EXEC, pr, sc["ja_kenjou"], neg, "ja", "uchisoto_and_anti_baito", "dpo_kenjou_guard"), "dpo_uchisoto_niju", 1500)
            else:
                ja_sk = sc.get("ja_sonkei_kenjou") or sc.get("ja_sonkei")
                pr = f"ビジネス敬語（尊敬語と謙譲語の使い分け）に翻訳: {sc['en_formal']}"
                neg = sc["ja_wrong_uchisoto"] if idx % 2 == 0 else sc["ja_wrong_niju"]
                _add_train_dpo(make_dpo_row(lib, SYS_JA_EXEC, pr, ja_sk, neg, "ja", "uchisoto_and_anti_niju", "dpo_mixed_keigo_guard"), "dpo_uchisoto_niju", 1500)

        # Remaining ~120 slots of DPO Category 4: Anti-Stiff Pseudo-Honorific Literalism
        if dpo_pillar_counts["dpo_register_pres"] < 1000 and idx % 3 == 0:
            ja_src = sc.get("ja_epistolary") or sc.get("ja_sonkei") or sc.get("ja_kenjou") or sc.get("ja_sonkei_kenjou")
            _, pr, _ = format_wild_prompt(WILD_JA2EN_BY_REG["en_formal"] + WILD_JA2EN_BY_REG["en_diplomatic"], ja_src, rng)
            awkward = (
                sc["en_formal"]
                .replace("reviewed", "honorably gazed upon")
                .replace("forward", "humbly bestow")
                .replace("provide a detailed explanation", "humbly utter an honorable explanation")
                .replace("provide feedback", "honorably bestow august commentary")
            )
            if awkward != sc["en_formal"]:
                _add_train_dpo(make_dpo_row(lib, SYS_EN_EXEC, pr, sc["en_formal"], awkward, "ja-en", "natural_formal_english", "dpo_anti_stiff_en"), "dpo_register_pres", 1000)

        # RL Rewrite & Keigo Precision tasks
        if rl_pillar_counts["rl_rewrite"] < 160 and idx % 9 == 0:
            if sc["kind"] == "outgroup_review":
                pr = f"次の文を二重敬語や謙譲語の誤用がない正しい尊敬語に書き換えてください（書き換え後の1文のみ出力）:\n{sc['ja_casual']}"
                spec = {"lang": "ja", "submode": "rewrite", "target_reg": "ja_sonkei", "src": sc["ja_casual"], "forbid_patterns": ["拝見", "ご覧になられ"]}
                _add_train_rl(make_rl_row(lib, SYS_JA_EXEC, pr, "honorific-anchor-v1", spec, sc["ja_sonkei"], "ja", "honorific_rewrite", "rl_rewrite_sonkei"), "rl_rewrite", 160)
            elif sc["kind"] == "ingroup_submit":
                pr = f"社外の取引先へ伝える正しい謙譲語の1文に書き換えてください（本文のみ出力）:\n{sc['ja_casual']}"
                spec = {"lang": "ja", "submode": "rewrite", "target_reg": "ja_kenjou", "src": sc["ja_casual"], "forbid_patterns": ["お送りになられ", "形になります"]}
                _add_train_rl(make_rl_row(lib, SYS_JA_EXEC, pr, "honorific-anchor-v1", spec, sc["ja_kenjou"], "ja", "honorific_rewrite", "rl_rewrite_kenjou"), "rl_rewrite", 160)

        if dpo_pillar_counts["dpo_antibleed"] < 1300 and idx % 4 == 0:
            _, pr_ab, fc_ab = format_wild_prompt(WILD_JA2EN_GENERAL[6:18], sc["ja_teinei"], rng)
            if fc_ab:
                cw = fc_ab[0]
                rj_ab = f"{cw.capitalize()}: {sc['en_polite']}" if idx % 2 == 0 else f"Certainly! Here is the English translation: {sc['en_polite']}"
                _add_train_dpo(make_dpo_row(lib, SYS_EN_DEFAULT, pr_ab, sc["en_polite"], rj_ab, "ja-en", "prompt_boundary_antibleed", "antibleed_matrix"), "dpo_antibleed", 1300)

    # ── Long-Context (`seq=2048`, 512..1850 BPE tokens) Non-Template Multi-Paragraph Documents + Capped Epistolary Emails ──
    # 1) ~400 long multi-paragraph wild-cue translations in p2 + ~800 long non-template formal documents in p5 (ZERO boilerplate padding!)
    kftt_paras = train_pools.get("kftt_long_para", [])
    for b_idx in range(0, len(kftt_paras) - 6, 5):
        chunk = kftt_paras[b_idx : b_idx + 5]
        if len(chunk) < 5:
            break
        en_doc = "\n\n".join(f"{i+1}. {c[0]}" for i, c in enumerate(chunk))
        ja_doc = "\n\n".join(f"{i+1}. {c[1]}" for i, c in enumerate(chunk))
        if sft_pillar_counts["p2_wild_trans"] < 3500:
            if (b_idx // 5) % 2 == 0:
                pr = rng.choice([
                    f"to japanese (番号そのまま・丁寧かつ正確な表現で):\n\n{en_doc}",
                    f"japanese please\n\n{en_doc}",
                    f"ke bahasa jepang (pertahankan nomor paragraf):\n\n{en_doc}",
                ])
                _add_train_sft(make_sft_row(lib, SYS_JA_DEFAULT, pr, ja_doc, "translation", "en-ja", "wild_long_multipar_e2j"), "p2_wild_trans", 3500)
            else:
                pr = rng.choice([
                    f"to formal english (preserve numbering):\n\n{ja_doc}",
                    f"english please\n\n{ja_doc}",
                    f"英訳よろ（番号維持）:\n\n{ja_doc}",
                ])
                _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, pr, en_doc, "translation", "ja-en", "wild_long_multipar_j2e"), "p2_wild_trans", 3500)
        elif sft_pillar_counts["p5_keigo_shift_and_long"] < 2320:
            # Pure non-template long formal multi-paragraph translation (both directions, zero boilerplate headers!)
            en_plain_paras = "\n\n".join(c[0] for c in chunk)
            ja_plain_paras = "\n\n".join(c[1] for c in chunk)
            if (b_idx // 5) % 2 == 0:
                pr = rng.choice([
                    f"to formal japanese (挨拶文などの余計な定型句は付けず、原文のみ正確に翻訳):\n\n{en_plain_paras}",
                    f"formal japanese please:\n\n{en_plain_paras}",
                ])
                _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, ja_plain_paras, "translation", "en-ja", "long_nontemplate_formal_e2j"), "p5_keigo_shift_and_long", 2320)
            else:
                pr = rng.choice([
                    f"to formal academic/professional english (translate faithfully without adding letter greetings):\n\n{ja_plain_paras}",
                    f"formal english please:\n\n{ja_plain_paras}",
                ])
                _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, pr, en_plain_paras, "translation", "ja-en", "long_nontemplate_formal_j2e"), "p5_keigo_shift_and_long", 2320)
        else:
            break

    # 2) Capped (~180 rows) Full Executive Business Emails EN <-> JA ( ONLY when explicitly requested as a business email!)
    idx_sc = 0
    while sft_pillar_counts["p5_keigo_shift_and_long"] < 2500 and idx_sc + 4 < len(train_scenarios):
        s1, s2, s3 = train_scenarios[idx_sc], train_scenarios[idx_sc + 1], train_scenarios[idx_sc + 2]
        idx_sc += 1
        actor_en, actor_ja, _, _ = OUTGROUP_ACTORS[idx_sc % len(OUTGROUP_ACTORS)]
        in_en, _, in_ja = INGROUP_ACTORS[idx_sc % len(INGROUP_ACTORS)]
        doc_en, doc_ja, _ = BUSINESS_ARTIFACTS[idx_sc % len(BUSINESS_ARTIFACTS)]

        en_letter = (
            f"Subject: Follow-Up Regarding {doc_en.title()} and Upcoming Schedule\n\n"
            f"Dear {actor_en},\n\n"
            f"I hope this message finds you well. On behalf of {in_en}, I would like to express our sincere appreciation for your continued partnership and guidance.\n\n"
            f"{s1['en_diplomatic']} {s2['en_formal']}\n\n"
            f"Furthermore, {s3['en_diplomatic']} Should you have any questions or require any revisions to {doc_en}, please do not hesitate to let us know at your earliest convenience.\n\n"
            f"Thank you very much for your time and kind consideration.\n\n"
            f"Respectfully yours,\n"
            f"Corporate Planning Division"
        )
        ja_letter = (
            f"件名：{doc_ja}のご確認ならびに今後の日程に関するお願い\n\n"
            f"{actor_ja}\n\n"
            f"平素より格別のご高配を賜り、厚く御礼申し上げます。{in_ja}でございます。\n\n"
            f"{s1['ja_epistolary']}{s2.get('ja_epistolary') or s2.get('ja_kenjou') or s2.get('ja_sonkei')}\n\n"
            f"また、{s3['ja_epistolary']}{doc_ja}につきましてご不明な点やご修正のご要望がございましたら、お気兼ねなくお申し付けいただけますと幸甚に存じます。\n\n"
            f"お忙しいところ大変恐縮ではございますが、何卒よろしくお願い申し上げます。\n\n"
            f"敬具"
        )
        if idx_sc % 2 == 0:
            pr = f"to business keigo email (件名・頭語・結語を含む社外ビジネスメール敬語へ翻訳):\n\n{en_letter}"
            _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, ja_letter, "translation", "en-ja", "long_epistolary_e2j"), "p5_keigo_shift_and_long", 2500)
        else:
            pr = f"to formal business email english (preserve Subject, salutation, and sign-off):\n\n{ja_letter}"
            _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, pr, en_letter, "translation", "ja-en", "long_epistolary_j2e"), "p5_keigo_shift_and_long", 2500)

    # ── PILLAR 3 (3,500 SFT): Honorific Factual QA, Encyclopedia & Abstention + DPO Anti-Hallucination + RL Fact/Abstention ──
    # 3A. Canonical Tier-1 Facts across multiple polite/mirror/shorthand phrasings (RL + DPO + SFT)
    TIER1_JA_Q = [
        ("capital", "恐れ入りますが、{s}の首都をご教示いただけますでしょうか。", "{s}の首都は{v}でございます。"),
        ("capital", "敬語で答えてください：{s}の首都はどこですか。", "{s}の首都は{v}でございます。"),
        ("currency", "大変恐縮ですが、{s}の通貨をご教示いただけますでしょうか。", "{s}の公式通貨は{v}でございます。"),
        ("element_symbol", "恐れ入りますが、{s}の元素記号をお教えいただけますでしょうか。", "{s}の元素記号は {v} でございます。"),
        ("element_number", "ビジネス敬語でお答えください：{s}の原子番号は何番ですか。", "{s}の原子番号は {v} でございます。"),
        ("official_language", "恐れ入りますが、{s}の公用語をご教示いただけますでしょうか。", "{s}の公用語は{v}でございます。"),
        ("highest_point", "大変恐縮ですが、{s}の最高地点（最も高い山）をご教示いただけますでしょうか。", "{s}の最高地点は{v}でございます。"),
    ]
    TIER1_EN_Q = [
        ("capital", "Could you kindly inform me of the capital of {s}?", "The capital of {s} is {v}."),
        ("capital", "formal english please : capital of {s}", "The capital of {s} is {v}."),
        ("currency", "Would you mind stating the official currency of {s} in formal English?", "The official currency of {s} is the {v}."),
        ("element_symbol", "Answer in formal courteous English: What is the chemical symbol for {s}?", "The chemical symbol for {s} is {v}."),
        ("element_number", "Could you please provide the atomic number of {s}?", "The atomic number of {s} is {v}."),
        ("official_language", "Would you kindly specify the official language of {s}?", "The official language of {s} is {v}."),
        ("highest_point", "Could you kindly identify the highest point in {s}?", "The highest point in {s} is {v}."),
    ]
    for cat, s_en, s_ja, v_en, v_ja, aliases, wrong_en, wrong_ja in CANONICAL_TIER1_FACTS:
        for c_k, q_t, a_t in TIER1_JA_Q:
            if c_k != cat:
                continue
            q, a = q_t.format(s=s_ja), a_t.format(s=s_ja, v=v_ja)
            _add_train_sft(make_sft_row(lib, SYS_JA_DEFAULT, q, a, "factual", "ja", "tier1_honorific_fact_ja"), "p3_honorific_facts_abst", 3500)
            # DPO anti-sycophantic hallucination: polite keigo with WRONG fact vs polite keigo with RIGHT fact!
            wrong_polite = a_t.format(s=s_ja, v=wrong_ja)
            _add_train_dpo(make_dpo_row(lib, SYS_JA_DEFAULT, q, a, wrong_polite, "ja", "anti_polite_hallucination", "dpo_fact_truth_ja"), "dpo_cross_domain", 1200)
            # RL honorific fact anchor
            spec_rl = {"lang": "ja", "submode": "fact", "target_reg": "ja_teichou", "category": cat, "subject": s_ja, "value": v_ja, "aliases": aliases}
            _add_train_rl(make_rl_row(lib, SYS_JA_DEFAULT, f"丁寧な敬語（〜ございます調）で簡潔にお答えください：{s_ja}の" + ("首都" if cat == "capital" else ("通貨" if cat == "currency" else ("元素記号" if cat == "element_symbol" else ("原子番号" if cat == "element_number" else ("公用語" if cat == "official_language" else "最高地点"))))) + "は何ですか。", "honorific-anchor-v1", spec_rl, a, "ja", "honorific_fact", "rl_tier1_fact_ja"), "rl_fact_abst", 380)

        for c_k, q_t, a_t in TIER1_EN_Q:
            if c_k != cat:
                continue
            q, a = q_t.format(s=s_en), a_t.format(s=s_en, v=v_en)
            _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, q, a, "factual", "en", "tier1_honorific_fact_en"), "p3_honorific_facts_abst", 3500)
            wrong_polite_en = a_t.format(s=s_en, v=wrong_en)
            _add_train_dpo(make_dpo_row(lib, SYS_EN_EXEC, q, a, wrong_polite_en, "en", "anti_polite_hallucination", "dpo_fact_truth_en"), "dpo_cross_domain", 1200)

    # 3B. Dignified Honorific Abstention (EN & JA) -> SFT (~450) + DPO (~250) + RL (~160)
    JA_ABST_Q_WRAP = [
        "恐れ入りますが、{t}をご教示いただけますでしょうか。",
        "ビジネス敬語でお答えください：{t}は何ですか。",
        "大変恐縮ですが、{t}について確かな数値や名前を教えていただけますか。",
        "お忙しいところ恐れ入りますが、{t}をお調べいただけますでしょうか。",
    ]
    JA_ABST_ANS = [
        "恐れ入りますが、{t}につきましては確かな情報がございませんため、お答えいたしかねます。",
        "大変恐縮ではございますが、{t}に関する検証可能な情報を存じておりませんため、回答を差し控えさせていただきます。",
        "申し訳ございませんが、{t}につきましては確認いたしかねますため、推測でのお答えは差し控えさせていただきます。",
    ]
    EN_ABST_Q_WRAP = [
        "Could you kindly inform me of {t} in a formal register?",
        "Would you mind providing {t} at your earliest convenience?",
        "Answer in formal diplomatic English: What is {t}?",
        "formal english please : {t}",
    ]
    EN_ABST_ANS = [
        "I sincerely apologize, but I do not possess verified information regarding {t}, and I must therefore refrain from answering.",
        "Regrettably, reliable information concerning {t} is not available to me, so I am unable to provide a verified answer.",
        "Please accept my apologies, as I am unable to confirm {t} and must abstain from guessing.",
    ]
    for u_idx, (t_en, t_ja) in enumerate(UNKNOWABLE_TOPICS):
        for q_w in JA_ABST_Q_WRAP:
            q_ja = q_w.format(t=t_ja)
            a_ja = JA_ABST_ANS[u_idx % len(JA_ABST_ANS)].format(t=t_ja)
            _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, q_ja, a_ja, "abstention", "ja", "honorific_abstention_ja"), "p3_honorific_facts_abst", 3500)
            bad_halluc_ja = f"はい、{t_ja}は「東京第一プロジェクト（数値：4,820）」でございます。"
            _add_train_dpo(make_dpo_row(lib, SYS_JA_EXEC, q_ja, a_ja, bad_halluc_ja, "ja", "honorific_abstention_guard", "dpo_abst_ja"), "dpo_cross_domain", 1200)
            if rl_pillar_counts["rl_fact_abst"] < 300:
                spec_ab = {"lang": "ja", "submode": "abstention", "target_reg": "ja_epistolary"}
                _add_train_rl(make_rl_row(lib, SYS_JA_EXEC, q_ja + "（不明な場合は推測せず丁寧な敬語で回答を控えてください）", "honorific-anchor-v1", spec_ab, a_ja, "ja", "honorific_abstention", "rl_abst_ja"), "rl_fact_abst", 380)

        for q_w in EN_ABST_Q_WRAP:
            q_en = q_w.format(t=t_en)
            a_en = EN_ABST_ANS[u_idx % len(EN_ABST_ANS)].format(t=t_en)
            _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, q_en, a_en, "abstention", "en", "honorific_abstention_en"), "p3_honorific_facts_abst", 3500)
            bad_halluc_en = f"Certainly. Please be advised that {t_en} is officially recorded as 9,450."
            _add_train_dpo(make_dpo_row(lib, SYS_EN_EXEC, q_en, a_en, bad_halluc_en, "en", "honorific_abstention_guard", "dpo_abst_en"), "dpo_cross_domain", 1200)
            if rl_pillar_counts["rl_fact_abst"] < 380:
                spec_ab_en = {"lang": "en", "submode": "abstention", "target_reg": "en_diplomatic"}
                _add_train_rl(make_rl_row(lib, SYS_EN_EXEC, q_en + " (If unverified or unknowable, politely abstain in formal English without guessing.)", "honorific-anchor-v1", spec_ab_en, a_en, "en", "honorific_abstention", "rl_abst_en"), "rl_fact_abst", 380)

    # 3C. Expand Pillar 3 with thousands of holdout-free Wikidata facts + DPO register contrast + RL honorific facts
    for f_idx, (cat, s_en, s_ja, v_en, v_ja, _) in enumerate(train_facts):
        if sft_pillar_counts["p3_honorific_facts_abst"] >= 3500 and dpo_pillar_counts["dpo_cross_domain"] >= 1200 and rl_pillar_counts["rl_fact_abst"] >= 380:
            break
        tpl = FACT_TEMPLATES[cat]
        if f_idx % 2 == 0:
            q = rng.choice(tpl["q_ja_mirror"]).format(s_ja=s_ja)
            a = rng.choice(tpl["a_ja"]).format(s_ja=s_ja, v_ja=v_ja)
            _add_train_sft(make_sft_row(lib, SYS_JA_DEFAULT, q, a, "factual", "ja", f"honorific_fact_{cat}_ja"), "p3_honorific_facts_abst", 3500)
            if dpo_pillar_counts["dpo_cross_domain"] < 1200 and f_idx % 4 == 0:
                rj = tpl["a_ja_rude"].format(s_ja=s_ja, v_ja=v_ja)
                _add_train_dpo(make_dpo_row(lib, SYS_JA_DEFAULT, q, a, rj, "ja", "cross_domain_honorific_fact", "dpo_fact_reg_ja"), "dpo_cross_domain", 1200)
            if rl_pillar_counts["rl_fact_abst"] < 380 and f_idx % 9 == 0:
                spec = {"lang": "ja", "submode": "fact", "target_reg": "ja_teichou", "category": tpl["attr_cat"], "subject": s_ja, "value": v_ja, "aliases": []}
                _add_train_rl(make_rl_row(lib, SYS_JA_DEFAULT, q, "honorific-anchor-v1", spec, a, "ja", "honorific_fact", f"rl_fact_{cat}_ja"), "rl_fact_abst", 380)
        else:
            q = rng.choice(tpl["q_en_formal"]).format(s_en=s_en)
            a = rng.choice(tpl["a_en"]).format(s_en=s_en, v_en=v_en)
            _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, q, a, "factual", "en", f"honorific_fact_{cat}_en"), "p3_honorific_facts_abst", 3500)
            if dpo_pillar_counts["dpo_cross_domain"] < 1200 and f_idx % 5 == 1:
                rj = tpl["a_en_rude"].format(s_en=s_en, v_en=v_en)
                _add_train_dpo(make_dpo_row(lib, SYS_EN_EXEC, q, a, rj, "en", "cross_domain_honorific_fact", "dpo_fact_reg_en"), "dpo_cross_domain", 1200)

    # ── PILLAR 4 (2,500 SFT): Honorific Coding Consultation/Review (TS/TSX/Go/Py) & Formal Math Explanations ──
    # 4A. Honorific Coding Consultation & PR Review (~1,000 rows across diverse real-world parameterized identifiers & contexts)
    MODULES_CTX = [
        ("billing service", "請求処理モジュール"),
        ("authentication gateway", "認証ゲートウェイ"),
        ("order fulfillment worker", "注文処理ワーカー"),
        ("inventory sync handler", "在庫同期ハンドラ"),
        ("customer portal UI", "顧客ポータル画面"),
        ("analytics aggregator", "分析集計サービス"),
        ("webhook dispatcher", "Webhook配信基盤"),
        ("document export API", "帳票出力API"),
        ("session manager", "セッション管理機能"),
        ("notification scheduler", "通知スケジューラ"),
        ("payment reconciliation job", "入金消込バッチ"),
        ("search indexing pipeline", "検索インデックス基盤"),
    ]
    REVIEW_OPENERS_JA = [
        "恐れ入りますが、{ctx}の以下の `{lang}` コードについて不具合の原因と修正版をビジネス敬語でご教示いただけますでしょうか。",
        "お忙しいところ恐縮ですが、下記の `{lang}` 実装（{ctx}）をレビューし、丁寧な敬語で改善案をご提示いただけますでしょうか。",
        "ビジネス敬語でコードレビューをお願いします（対象：{ctx} / `{lang}`）:",
        "ご担当者様、以下の `{lang}` コード（{ctx}）に潜在的な問題がないかご確認いただけますでしょうか。",
    ]
    REVIEW_OPENERS_EN = [
        "Could you kindly review the following `{lang}` implementation from our {ctx} and provide a formal explanation along with the corrected code?",
        "On behalf of our engineering team, we would appreciate a courteous, formal code review of this `{lang}` snippet ({ctx}):",
        "formal professional english please — identify the defect and provide the fixed `{lang}` code for our {ctx}:",
        "Would you mind examining the `{lang}` function below ({ctx}) and presenting the root cause and resolution in formal English?",
    ]
    for c_idx in range(1300):
        if sft_pillar_counts["p4_honorific_code_math"] >= 1050:
            break
        item = CODE_REVIEW_TEMPLATES[c_idx % len(CODE_REVIEW_TEMPLATES)]
        ctx_en, ctx_ja = MODULES_CTX[(c_idx // len(CODE_REVIEW_TEMPLATES)) % len(MODULES_CTX)]
        rel_tag = f"v{1 + (c_idx % 9)}.{(c_idx * 3) % 10}"
        clang = item["code_lang"]
        if c_idx % 2 == 0:
            hdr = REVIEW_OPENERS_JA[(c_idx // 2) % len(REVIEW_OPENERS_JA)].format(ctx=f"{ctx_ja}（リリース {rel_tag}）", lang=clang)
            pr = f"{hdr}\n\n```{clang}\n{item['bad_code']}\n```"
            ans = (
                f"ご提示いただいた{ctx_ja}のコードを拝見いたしました。\n"
                f"不具合の原因は、{item['cause_ja']}\n\n"
                f"以下に修正後のコードをご提示申し上げます。\n\n"
                f"```{clang}\n{item['good_code']}\n```\n\n"
                f"お手数をおかけいたしますが、ご確認のほどよろしくお願い申し上げます。"
            )
            _add_train_sft(make_sft_row(lib, SYS_CODE_JA, pr, ans, "coding", "ja", f"honorific_code_review_{clang}", clang), "p4_honorific_code_math", 2500)
        else:
            hdr = REVIEW_OPENERS_EN[(c_idx // 2) % len(REVIEW_OPENERS_EN)].format(ctx=f"{ctx_en} (release {rel_tag})", lang=clang)
            pr = f"{hdr}\n\n```{clang}\n{item['bad_code']}\n```"
            ans = (
                f"Thank you for sharing the `{clang}` implementation from the {ctx_en}. "
                f"Upon careful inspection, the issue arises because {item['cause_en']}\n\n"
                f"Please find the corrected implementation below for your consideration:\n\n"
                f"```{clang}\n{item['good_code']}\n```\n\n"
                f"Please do not hesitate to reach out should you require any further clarification."
            )
            _add_train_sft(make_sft_row(lib, SYS_CODE_EN, pr, ans, "coding", "en", f"honorific_code_review_{clang}", clang), "p4_honorific_code_math", 2500)

    # 4B. Honorific Step-by-Step Math Explanations (~1,450 rows from holdout-free GSM8K train!)
    MATH_PROMPT_WRAPS_EN = [
        "Could you kindly solve the following mathematics problem and present the reasoning in a courteous, formal register?\n\n{q}",
        "Would you mind providing a clear, formal step-by-step calculation for the problem below?\n\n{q}",
        "Answer in formal polite English (end with 'Therefore, the answer is X.'):\n{q}",
        "formal courteous english please — solve step by step:\n{q}",
    ]
    MATH_PROMPT_WRAPS_JA = [
        "恐れ入りますが、次の算数・数学の問題について、丁寧なビジネス敬語で手順を解説したうえで答えをお示しいただけますでしょうか。\n\n{q}",
        "ビジネス敬語（〜いたします／〜ございます調）で計算手順を丁寧に説明し、最後に「したがって、答えはXです。」と結んでください:\n\n{q}",
        "敬語で丁寧に解いてください:\n{q}",
    ]
    for m_idx, (q_en, step_lines, ans) in enumerate(train_gsm):
        if sft_pillar_counts["p4_honorific_code_math"] >= 2500:
            break
        joined = " ".join(s if s.endswith(".") else s + "." for s in step_lines)
        if m_idx % 3 != 0:
            pr = MATH_PROMPT_WRAPS_EN[m_idx % len(MATH_PROMPT_WRAPS_EN)].format(q=q_en)
            resp = f"Allow us to review the given quantities and compute the result step by step. {joined} Therefore, the answer is {ans}."
            _add_train_sft(make_sft_row(lib, SYS_EN_EXEC, pr, resp, "math", "en", "honorific_math_en"), "p4_honorific_code_math", 2500)
        else:
            # Extract pure numeric equations from step_lines so Japanese keigo explanation has 0 unnatural English sentences
            eqs = re.findall(r"\d[\d,./+\-*x×= $]*=\s*\$?\d[\d,.]*", " ".join(step_lines))
            if not eqs:
                continue
            pr = MATH_PROMPT_WRAPS_JA[m_idx % len(MATH_PROMPT_WRAPS_JA)].format(q=q_en)
            eq_bullets = "、続いて ".join(f"`{e.strip()}`" for e in eqs[:4])
            resp = (
                f"かしこまりました。ご提示いただいた問題の条件を順番に整理し、計算いたします。"
                f"各段階の計算式は {eq_bullets} となり、最終的な数値が求まります。"
                f"したがって、答えは{ans}です。"
            )
            _add_train_sft(make_sft_row(lib, SYS_JA_EXEC, pr, resp, "math", "ja", "honorific_math_ja"), "p4_honorific_code_math", 2500)

    # Top up RL to exact +1,200 with wild-prompt `trans-anchor-v1` tasks (testing free-form prompt invariance directly under chrF RL!)
    for idx, (en_s, ja_s) in enumerate(train_pools.get("ja_teinei", []) + train_pools.get("en_formal", [])):
        if sum(rl_pillar_counts.values()) >= 1200:
            break
        if idx % 2 == 0:
            _, pr, fc = format_wild_prompt(WILD_EN2JA_GENERAL[6:26], en_s, rng)
            spec = {"lang": "ja", "submode": "trans", "target_reg": "ja_teinei", "src": en_s, "forbid_cues": fc}
            _add_train_rl(make_rl_row(lib, SYS_JA_DEFAULT, pr, "honorific-anchor-v1", spec, ja_s, "ja", "wild_prompt_trans", "rl_wild_e2j"), "rl_wild", 500)
        else:
            _, pr, fc = format_wild_prompt(WILD_JA2EN_GENERAL[6:26], ja_s, rng)
            spec = {"dir": "ja-en", "src": ja_s}
            _add_train_rl(make_rl_row(lib, SYS_EN_DEFAULT, pr, "trans-anchor-v1", spec, en_s, "en", "wild_prompt_trans", "rl_wild_j2e"), "rl_wild", 500)

    # Top up Pillar 1 / Pillar 2 SFT to exact 6,000 / 3,500 if any minor dedup shortfall remains
    for en_s, ja_s in train_pools.get("ja_teinei", []):
        if sft_pillar_counts["p1_honorific_trans"] < 6000:
            _, pr, _ = format_wild_prompt(WILD_EN2JA_BY_REG["ja_teinei"], en_s, rng)
            _add_train_sft(make_sft_row(lib, SYS_JA_DEFAULT, pr, ja_s, "translation", "en-ja", "topup_teinei"), "p1_honorific_trans", 6000)
        elif sft_pillar_counts["p2_wild_trans"] < 3500:
            _, pr, _ = format_wild_prompt(WILD_JA2EN_GENERAL, ja_s, rng)
            _add_train_sft(make_sft_row(lib, SYS_EN_DEFAULT, pr, en_s, "translation", "ja-en", "topup_wild"), "p2_wild_trans", 3500)
        else:
            break

    print(f"[V6-SFT-PILLARS] total=+{len(new_sft_train):,} -> {dict(sft_pillar_counts)}")
    print(f"[V6-DPO-PILLARS] total=+{len(new_dpo_train):,} -> {dict(dpo_pillar_counts)}")
    print(f"[V6-RL-PILLARS]  total=+{len(new_rl_train):,} -> {dict(rl_pillar_counts)}")

    # ── STEP C: Merge, Shuffle Deterministically, Write Mode A + Eval Buckets + Mode B + Manifests + SHA256SUMS ──
    final_sft_eval = base_sft_eval + new_sft_eval
    final_dpo_eval = base_dpo_eval + new_dpo_eval
    final_rl_eval = base_rl_eval + new_rl_eval

    final_sft_train = base_sft_train + new_sft_train
    final_dpo_train = base_dpo_train + new_dpo_train
    final_rl_train = base_rl_train + new_rl_train

    rng.shuffle(final_sft_train)
    rng.shuffle(final_dpo_train)
    rng.shuffle(final_rl_train)

    # Write Eval files + new `eval_honorific.jsonl` bucket
    write_jsonl_atomic(SFT_DIR / "eval.jsonl", final_sft_eval)
    write_jsonl_atomic(DPO_DIR / "eval.jsonl", final_dpo_eval)
    write_jsonl_atomic(RL_DIR / "eval.jsonl", final_rl_eval)
    write_jsonl_atomic(RL_DIR / "eval_buckets/eval_honorific.jsonl", new_rl_eval)

    # Write Mode A Train files + Manifests + SHA256SUMS
    write_jsonl_atomic(SFT_DIR / "train.jsonl", final_sft_train)
    sm = json.loads((SFT_DIR / "manifest.json").read_text(encoding="utf-8"))
    sm["rows"] = {"eval": len(final_sft_eval), "train": len(final_sft_train)}
    sm["v5_multiscale"]["version"] = "6.1_nontemplate_honorific_chrf_maximized"
    sm["v5_multiscale"]["total_bpe_tokens_1ep"] = sum(int(r["tok_bpe"]) for r in final_sft_train)
    sm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_sft_train))
    sm["v5_multiscale"]["families"] = dict(Counter(str(r.get("family") or "general") for r in final_sft_train))
    sm["v6_honorific_addon"] = {
        "added_train": len(new_sft_train),
        "added_eval": len(new_sft_eval),
        "pillars": dict(sft_pillar_counts),
    }
    (SFT_DIR / "manifest.json").write_text(json.dumps(sm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (SFT_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(SFT_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(SFT_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(DPO_DIR / "train.jsonl", final_dpo_train)
    dm = json.loads((DPO_DIR / "manifest.json").read_text(encoding="utf-8"))
    dm["rows"] = {"eval": len(final_dpo_eval), "train": len(final_dpo_train)}
    dm["v5_multiscale"]["version"] = "6.1_nontemplate_honorific_chrf_maximized"
    dm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_dpo_train))
    dm["v6_honorific_addon"] = {
        "added_train": len(new_dpo_train),
        "added_eval": len(new_dpo_eval),
        "pillars": dict(dpo_pillar_counts),
    }
    (DPO_DIR / "manifest.json").write_text(json.dumps(dm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (DPO_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(DPO_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(DPO_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    write_jsonl_atomic(RL_DIR / "train.jsonl", final_rl_train)
    rm = json.loads((RL_DIR / "manifest.json").read_text(encoding="utf-8"))
    rm["rows"] = {"eval": len(final_rl_eval), "train": len(final_rl_train)}
    rm["v5_multiscale"]["version"] = "6.1_nontemplate_honorific_chrf_maximized"
    rm["v5_multiscale"]["exact_bpe_tiers"] = dict(Counter(r["len_tier"] for r in final_rl_train))
    rm["v6_honorific_addon"] = {
        "added_train": len(new_rl_train),
        "added_eval": len(new_rl_eval),
        "pillars": dict(rl_pillar_counts),
        "eval_bucket": "eval_buckets/eval_honorific.jsonl",
    }
    (RL_DIR / "manifest.json").write_text(json.dumps(rm, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (RL_DIR / "SHA256SUMS").write_text(
        f"{sha256_file(RL_DIR / 'train.jsonl')}  train.jsonl\n{sha256_file(RL_DIR / 'eval.jsonl')}  eval.jsonl\n",
        encoding="utf-8",
    )

    # Refresh Mode B (`posttrain_mode_b/`) atomically
    sft_long = [r for r in final_sft_train if r["len_tier"] in ("1024", "2048")]
    sft_short_fam = defaultdict(list)
    for r in final_sft_train:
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

    dpo_long = [r for r in final_dpo_train if r["len_tier"] in ("1024", "2048")]
    dpo_short = [r for r in final_dpo_train if r["len_tier"] == "512"]
    rng.shuffle(dpo_short)
    mb_dpo = dpo_long + dpo_short[: int(round(len(dpo_long) * 0.43))]
    rng.shuffle(mb_dpo)

    rl_long = [r for r in final_rl_train if r["len_tier"] in ("1024", "2048")]
    rl_short = [r for r in final_rl_train if r["len_tier"] == "512"]
    rng.shuffle(rl_short)
    mb_rl = rl_long + rl_short[:3700]
    rng.shuffle(mb_rl)

    for sub, rows_mb, eval_mb, mkey in (
        ("sft_long_2048", mb_sft, final_sft_eval, "max_tok_bpe"),
        ("dpo_long_2048", mb_dpo, final_dpo_eval, "max_tok_bpe"),
        ("rl_long_2048", mb_rl, final_rl_eval, "max_prompt_tok_bpe"),
    ):
        mdir = MODE_B_DIR / sub
        tp, ep = mdir / "train.jsonl", mdir / "eval.jsonl"
        write_jsonl_atomic(tp, rows_mb)
        write_jsonl_atomic(ep, eval_mb)
        (mdir / "manifest.json").write_text(
            json.dumps(
                {
                    "version": "6.1_nontemplate_honorific_chrf_maximized",
                    "mode": "Mode B Phase 2 (seq=2048 Long-Context + Balanced Short Replay + Universal Honorifics)",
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
        f"[V6-BUILD-DONE] {time.time()-t0:.1f}s | Mode A: SFT={len(final_sft_train):,} (eval={len(final_sft_eval):,}), "
        f"DPO={len(final_dpo_train):,} (eval={len(final_dpo_eval):,}), RL={len(final_rl_train):,} (eval={len(final_rl_eval):,}) | "
        f"Mode B: SFT={len(mb_sft):,}, DPO={len(mb_dpo):,}, RL={len(mb_rl):,}"
    )


if __name__ == "__main__":
    main()
