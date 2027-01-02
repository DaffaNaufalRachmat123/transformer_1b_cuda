#!/usr/bin/env python3
"""eval_crosslingual_transfer.py — Closed-book 30-direction CLKT evaluator (P1.05 / P1.07).

Features:
  - Evaluates each fact ONCE per language (6 single-shot calls, not 30 redundant calls), resetting
    KV/session per query with NO retrieval, evidence, prior answers, or source translations.
  - Supports both base-model `completion` prompts and SFT `instruct` prompts.
  - Resumable predictions.jsonl: retries timed-out/errored rows without duplicating successful rows;
    never silently drops failed inferences.
  - Separates `correct` (factual semantic match + entity binding), `lang_ok` (target language
    compliance; bare numbers return None, never auto-True), and `combined_ok` (`correct && lang_ok`).
  - Computes exact 30-direction `transfer_matrix()`, 20 non-EN macro, weakest direction, cluster
    bootstrap 95% CIs by fact_id, paired model intersection comparison, and separate unseen control
    / evidence-QA diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    LANGS,
    NON_EN_20_DIRECTIONS,
    SCHEMA_VERSION,
    file_sha256,
    stable_sha256,
)
from audit_crosslingual_leakage import normalize_for_audit  # noqa: E402
import eval_facts  # noqa: E402
import eval_ntp_phase  # noqa: E402


GRADER_VERSION = "clkt_grader.v3"
CANDIDATE_CONSTRUCTION_VERSION = "lang_prefix_v1"


def compute_eval_cache_key(
    checkpoint: str,
    probes: list[dict[str, Any]],
    vocab_dir: str,
    config_path: str,
    prompt_mode: str,
    prompt_version: str,
    max_tokens: int,
    decoding: Optional[dict[str, Any]] = None,
    checkpoint_hash_override: Optional[str] = None,
    grader_version: str = GRADER_VERSION,
    infer_bin: str = "",
    candidate_construction: str = CANDIDATE_CONSTRUCTION_VERSION,
) -> str:
    """BUG-03 / PLAN_03: Full content-bound cache key preventing stale score reuse."""
    def _hash_or_label(p_str: str) -> str:
        if not p_str:
            return "none"
        pp = Path(p_str)
        if not pp.is_absolute():
            cand = ROOT / pp
            if cand.exists():
                pp = cand
        if pp.is_file():
            return f"sha256:{file_sha256(pp)}"
        return f"path:{p_str}"

    vdir = Path(vocab_dir)
    if not vdir.is_absolute() and (ROOT / vdir).exists():
        vdir = ROOT / vdir
    bpe_bin = ROOT / "bpe_v10.bin"
    payload = {
        "schema_version": SCHEMA_VERSION,
        "grader_version": str(grader_version),
        "checkpoint": (f"sha256:{checkpoint_hash_override}" if checkpoint_hash_override else _hash_or_label(checkpoint)),
        "probes_sha256": stable_sha256(probes),
        "vocab_sha256": file_sha256(vdir / "vocab.txt") if (vdir / "vocab.txt").is_file() else f"path:{vocab_dir}",
        "merges_sha256": file_sha256(vdir / "merges.txt") if (vdir / "merges.txt").is_file() else None,
        "bpe_bin_sha256": (
            file_sha256(bpe_bin) if (bpe_bin.is_file() and vdir.name == "vocab_10") else None
        ),
        "config_sha256": _hash_or_label(config_path),
        "infer_bin_sha256": _hash_or_label(infer_bin),
        "candidate_construction": str(candidate_construction),
        "prompt_mode": prompt_mode,
        "prompt_version": prompt_version,
        "max_tokens": int(max_tokens),
        "decoding": decoding or {"temperature": 0.0, "top_p": 1.0, "rep_penalty": 1.1},
    }
    return stable_sha256(payload)[:32]

_EN_STOP = frozenset((
    "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "in", "of", "by", "at", "to", "for", "from", "with", "that", "this", "which", "who",
    "a", "an", "and", "or", "not", "it", "its", "their", "year", "length", "city",
    "opened", "founded", "designed", "signed", "rises", "mined", "inhibited", "called",
    "established", "completed", "primary", "largest", "total", "elevation", "meters",
))
_ID_STOP = frozenset((
    "yang", "di", "pada", "tahun", "adalah", "oleh", "dari", "dengan", "untuk", "ini",
    "itu", "dan", "atau", "tidak", "ke", "sebagai", "kota", "panjang", "dibuka", "didirikan",
    "dirancang", "ditandatangani", "memiliki", "terbesar", "bernama", "selesai", "dibangun",
    "utama", "ditambang", "dihambat", "ketinggian", "mengorbit", "merupakan", "terletak",
))


def check_language_compliance(pred: str, expected_lang: str) -> Optional[bool]:
    """BUG-23: Check whether `pred` is a genuine sentence with positive linguistic evidence in `expected_lang`.

    Bare numbers, single words, or bare proper names (e.g. 'Nadia Darwish') without positive
    grammatical/language evidence return None (unassessable, NEVER auto-True).
    """
    text = (pred or "").strip()
    if not text:
        return False

    ja_hira = ja_kata = ko = han = ar = lat = 0
    for ch in text:
        o = ord(ch)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1
        elif 0x3040 <= o <= 0x309F:
            ja_hira += 1
        elif 0x30A0 <= o <= 0x30FF:
            ja_kata += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1

    ja_kana = ja_hira + ja_kata
    script_total = ja_kana + ko + han + ar + lat
    # Bare number or single symbol (e.g. "2143") cannot prove language compliance
    if script_total < 4:
        return None

    # Bare Latin proper name (e.g. "Nadia Darwish", "Velorium") with zero EN/ID linguistic markers
    # is unassessable across ALL 6 languages (distinguished from full wrong-language sentences!).
    if lat == script_total:
        lat_words = re.findall(r"[a-z]{2,}", text.lower())
        en_hits_all = sum(1 for w in lat_words if w in _EN_STOP)
        id_hits_all = sum(1 for w in lat_words if w in _ID_STOP)
        if en_hits_all == 0 and id_hits_all == 0 and len(lat_words) <= 3:
            return None

    if expected_lang == "ja":
        if (ja_kana + han) * 2 < script_total:
            return False
        # Pure Katakana proper name (e.g. "ブラヴォス") without Hiragana grammar particles -> unassessable
        if ja_hira == 0:
            return None
        return True
    if expected_lang == "ko":
        if ko * 2 < script_total:
            return False
        ko_words = re.findall(r"[\uAC00-\uD7AF]+", text)
        if ko < 5 or (len(ko_words) < 2 and ko < 8):
            return None
        return True
    if expected_lang == "zh":
        if ja_kana > 0 or han * 2 < script_total:
            return False
        if han < 5:
            return None
        return True
    if expected_lang == "ar":
        if ar * 2 < script_total:
            return False
        ar_words = re.findall(r"[\u0600-\u06FF]+", text)
        if ar < 6 or len(ar_words) < 2:
            return None
        return True
    if expected_lang in ("en", "id"):
        if lat * 2 < script_total:
            return False
        words = re.findall(r"[a-z]{2,}", text.lower())
        if len(words) < 2:
            return None
        en_hits = sum(1 for w in words if w in _EN_STOP)
        id_hits = sum(1 for w in words if w in _ID_STOP)
        # BUG-23: Require POSITIVE evidence (names like "Nadia Darwish" have 0/0 hits -> None!)
        if en_hits == 0 and id_hits == 0:
            return None
        if en_hits == id_hits:
            return None
        if expected_lang == "en":
            return en_hits > id_hits
        return id_hits > en_hits
    return None


_NEGATION_RE = re.compile(
    r"(?:\b(?:not|never|no|wasn't|weren't|didn't|doesn't|isn't|aren't|cannot|can't|"
    r"tidak|bukan|belum)\b|"
    r"ない|ません|ではない|じゃない|"
    r"않[았었습는으]|아니[라다며]|없[다습]|"
    r"不是|没有|并未|并非|未曾|"
    r"(?:^|\s)(?:لم|لا|لن|ليس|ليست|غير)(?:\s|$))",
    re.IGNORECASE,
)
_DISJUNCTION_RE = re.compile(
    r"(?:\b(?:or|either|neither|atau)\b|または|あるいは|또는|或者|还是|(?:^|\s)أو(?:\s|$))",
    re.IGNORECASE,
)


def canonical_digits(text: str) -> str:
    """Normalize NFKC and convert all Unicode decimal digits (e.g. Arabic-Indic ١٦٤٢) to ASCII."""
    return "".join(
        str(unicodedata.decimal(c)) if c.isdecimal() else c
        for c in unicodedata.normalize("NFKC", str(text or ""))
    ).strip()


def _probe_aliases(probe: dict[str, Any], lang: str) -> list[str]:
    aliases = [str(a) for a in ((probe.get("aliases") or {}).get(lang) or []) if str(a).strip()]
    ent = str(probe.get("entity") or "").strip()
    if lang == "en" and ent and ent not in aliases:
        aliases.append(ent)
    return aliases


def _extract_completion_first_clause(pred: str) -> tuple[str, str]:
    """Return `(first_sentence, first_clause)` for completion-mode outputs without splitting numbers."""
    text = canonical_digits(pred).strip()
    if not text:
        return "", ""
    # First line / sentence (stop at newline or sentence-ending punctuation not between digits)
    first_line = text.splitlines()[0].strip()
    m_sent = re.split(r"(?:[。!！?？]|(?<!\d)\.(?!\d))", first_line, maxsplit=1)
    first_sent = m_sent[0].strip()
    # First clause (also allow comma/Arabic comma when not between digits like 5,120)
    m_clause = re.split(r"(?:[，、؛;]|(?<!\d),(?!\d))", first_sent, maxsplit=1)
    first_clause = m_clause[0].strip()
    return first_sent, first_clause


def _founding_year_templates(name: str, y: str, lang: str) -> list[str]:
    if lang == "en":
        return [
            f"The {name} was founded in {y}",
            f"{name} was founded in {y}",
            f"The {name} was established in {y}",
            f"{name} was established in {y}",
            f"The archive of {name} opened in {y}",
            f"The observatory of {name} opened in {y}",
            f"{name} was completed in {y}",
            f"{name} was first completed in {y}",
            f"In {y}, the observatory of {name} was officially established",
            f"Historical records state that the opening year of the {name} observatory is {y}",
            f"Founded in {y}, the {name} observatory serves regional astronomers",
            f"The founding year of the observatory of {name} was {y}",
            f"The founding year of the {name} observatory is {y}",
            f"Archives list {y} as the year the {name} observatory first opened",
        ]
    if lang == "id":
        return [
            f"{name} didirikan pada tahun {y}",
            f"Arsip {name} dibuka pada tahun {y}",
            f"Observatorium {name} dibuka pada tahun {y}",
            f"{name} selesai dibangun pada tahun {y}",
            f"{name} pertama kali selesai pada tahun {y}",
            f"Pada tahun {y}, Observatorium {name} secara resmi didirikan",
            f"Catatan sejarah mencatat tahun pembukaan Observatorium {name} adalah {y}",
            f"Didirikan pada {y}, Observatorium {name} melayani pengamatan astronomi regional",
            f"Tahun berdirinya Observatorium {name} tercatat pada {y}",
            f"Tahun pembukaan Observatorium {name} adalah {y}",
            f"Arsip resmi mencantumkan {y} sebagai tahun dibukanya Observatorium {name}",
        ]
    if lang == "ja":
        return [
            f"{name}は{y}年に設立されました",
            f"{name}の資料館は{y}年に開館しました",
            f"{name}の観測館は{y}年に開館しました",
            f"{name}は{y}年に完成しました",
            f"{name}は{y}年に初めて完成しました",
            f"{y}年、{name}の観測館が正式に開設されました",
            f"公式記録によれば、{name}の観測館の開館年は{y}年です",
            f"{name}の観測館の開館年は{y}年です",
            f"{name}観測館は{y}年に設立され、地域の天文学研究に活用されています",
            f"{name}の観測館が開館した年は{y}年と記録されています",
            f"歴史資料では{name}の観測館の開館は{y}年とされています",
        ]
    if lang == "ko":
        return [
            f"{name}는 {y}년에 설립되었습니다",
            f"{name}은 {y}년에 설립되었습니다",
            f"{name} 기록관은 {y}년에 개관했습니다",
            f"{name} 관측관은 {y}년에 개관했습니다",
            f"{name}은 {y}년에 완공되었습니다",
            f"{name}는 {y}년에 처음 완공되었습니다",
            f"{y}년에 {name} 관측관이 공식적으로 설립되었습니다",
            f"공식 기록에 따르면 {name} 관측관의 개관 연도는 {y}년입니다",
            f"{name} 관측관의 개관 연도는 {y}년입니다",
            f"{y}년에 세워진 {name} 관측관은 지역 천문 관측에 기여합니다",
            f"{name} 관측관이 문을 연 해는 {y}년으로 알려져 있습니다",
            f"역사 자료는 {name} 관측관의 개관 시기를 {y}년으로 기록합니다",
        ]
    if lang == "zh":
        return [
            f"{name}成立于{y}年",
            f"{name}档案馆于{y}年开馆",
            f"{name}观测馆于{y}年开馆",
            f"{name}于{y}年竣工",
            f"{name}于{y}年首次竣工",
            f"{y}年，{name}观测馆正式建成开放",
            f"官方档案记载，{name}观测馆的开馆年份是{y}年",
            f"{name}观测馆的开馆年份是{y}年",
            f"始建于{y}年的{name}观测馆服务于区域天文研究",
            f"{name}观测馆开馆的时间为{y}年",
            f"历史文献将{name}观测馆的开馆年份记录为{y}年",
        ]
    if lang == "ar":
        return [
            f"تأسست {name} عام {y}",
            f"تأسست {name} في عام {y}",
            f"تأسس {name} عام {y}",
            f"تأسس {name} في عام {y}",
            f"افتُتح أرشيف {name} في عام {y}",
            f"افتتح أرشيف {name} في عام {y}",
            f"افتُتح مرصد {name} في عام {y}",
            f"افتتح مرصد {name} في عام {y}",
            f"في عام {y}، تأسس مرصد {name} رسمياً للرصد الفلكي",
            f"تذكر السجلات التاريخية أن عام افتتاح مرصد {name} هو {y}",
            f"عام افتتاح مرصد {name} هو {y}",
            f"أُنشئ مرصد {name} سنة {y} لخدمة علماء الفلك في المنطقة",
            f"انشئ مرصد {name} سنة {y} لخدمة علماء الفلك في المنطقة",
            f"سُجّل عام {y} تاريخاً لافتتاح مرصد {name}",
            f"سجل عام {y} تاريخاً لافتتاح مرصد {name}",
            f"توثّق الأرشيفات الرسمية افتتاح مرصد {name} في سنة {y}",
            f"توثق الأرشيفات الرسمية افتتاح مرصد {name} في سنة {y}",
            f"اكتمل بناء {name} في عام {y}",
            f"اكتمل بناء {name} لأول مرة في عام {y}",
        ]
    return []


def founding_year_ok(
    probe: dict[str, Any], lang: str, pred: str, *, prompt_mode: str = "instruct"
) -> bool:
    """PLAN_03 §4 strict founding-year allowlist (rejects negation, contradictions, and extra digits)."""
    text = canonical_digits(pred).rstrip(".。!！").strip()
    if not text:
        return False
    gold = {
        n for a in ((probe.get("answers") or {}).get(lang) or [])
        for n in re.findall(r"\d+", canonical_digits(str(a)))
    }
    if not gold:
        return False
    numbers = re.findall(r"\d+", text)
    if len(numbers) == 1 and numbers[0] in gold:
        y = numbers[0]
        if text in {y, y + "年", y + "년"}:
            return True
    text_cf = text.casefold()
    for y in gold:
        for name in _probe_aliases(probe, lang):
            for fmt in _founding_year_templates(name, y, lang):
                if text_cf == canonical_digits(fmt).casefold():
                    return True
    if prompt_mode in ("completion", "completion_paraphrased"):
        first_sent, first_clause = _extract_completion_first_clause(pred)
        if first_sent and not _NEGATION_RE.search(first_sent) and not _DISJUNCTION_RE.search(first_sent):
            sent_nums = re.findall(r"\d+", first_sent)
            if len(sent_nums) == 1 and sent_nums[0] in gold:
                y = sent_nums[0]
                if re.fullmatch(
                    re.escape(y)
                    + r"(?:\s*(?:年(?:です|である|だ|と記録されています|とされています)?|"
                    r"년(?:입니다|이다|으로\s*알려져\s*있습니다|으로\s*기록합니다)?))?",
                    first_clause,
                ):
                    return True
                for name in _probe_aliases(probe, lang):
                    for fmt in _founding_year_templates(name, y, lang):
                        if first_sent.casefold() == canonical_digits(fmt).casefold():
                            return True
    return False


def _category_positive_templates(category: str, name: str, val: str, lang: str) -> list[str]:
    """Approved relation-specific positive prose templates for non-founding-year categories."""
    if category == "architect":
        return {
            "en": [f"The {name} was designed by architect {val}", f"The {name} was designed by {val}",
                   f"{name} was designed by architect {val}", f"{name} was designed by {val}"],
            "id": [f"{name} dirancang oleh arsitek {val}", f"{name} dirancang oleh {val}"],
            "ja": [f"{name}は建築家{val}によって設計されました", f"{name}は{val}によって設計されました"],
            "ko": [f"{name}은 건축가 {val}가 설계했습니다", f"{name}은 건축가 {val}이 설계했습니다",
                   f"{name}은 {val}가 설계했습니다", f"{name}은 {val}이 설계했습니다",
                   f"{name}는 건축가 {val}가 설계했습니다", f"{name}는 {val}가 설계했습니다"],
            "zh": [f"{name}由建筑师{val}设计", f"{name}由{val}设计"],
            "ar": [f"صمّمت المهندسة المعمارية {val} {name}", f"صممت المهندسة المعمارية {val} {name}",
                   f"صمّمت {val} {name}", f"صممت {val} {name}"],
        }.get(lang, [])
    if category == "creator":
        return {
            "en": [f"The {name} scheduler was designed by {val}", f"The {name} compiler was designed by {val}",
                   f"The {name} was designed by {val}", f"{name} was designed by {val}"],
            "id": [f"Penjadwal {name} dirancang oleh {val}", f"Kompilator {name} dirancang oleh {val}",
                   f"{name} dirancang oleh {val}"],
            "ja": [f"{name}のスケジューラは{val}によって設計されました", f"{name}のコンパイラは{val}によって設計されました",
                   f"{name}は{val}によって設計されました"],
            "ko": [f"{name} 스케줄러는 {val}가 설계했습니다", f"{name} 컴파일러는 {val}가 설계했습니다",
                   f"{name} 스케줄러는 {val}이 설계했습니다", f"{name} 컴파일러는 {val}이 설계했습니다"],
            "zh": [f"{name}调度器由{val}设计", f"{name}编译器由{val}设计", f"{name}由{val}设计"],
            "ar": [f"صمّم {val} مجدول {name}", f"صمم {val} مجدول {name}",
                   f"صمّم {val} مترجم {name}", f"صمم {val} مترجم {name}"],
        }.get(lang, [])
    if category == "founder":
        return {
            "en": [f"{name} was founded by {val}", f"The {name} was founded by {val}"],
            "id": [f"{name} didirikan oleh {val}"],
            "ja": [f"{name}は{val}によって建設されました", f"{name}は{val}船長によって建設されました"],
            "ko": [f"{name}는 {val}에 의해 건설되었습니다", f"{name}은 {val}에 의해 건설되었습니다",
                   f"{name}는 {val} 선장에 의해 건설되었습니다"],
            "zh": [f"{name}由{val}建立", f"{name}由{val}船长建立"],
            "ar": [f"تأسس {name} على يد {val}", f"تأسست {name} على يد {val}"],
        }.get(lang, [])
    if category == "mineral_city":
        return {
            "en": [f"The primary mineral mined at {name} is {val}"],
            "id": [f"Mineral utama yang ditambang di {name} adalah {val}"],
            "ja": [f"{name}で主に採掘される鉱物は{val}です"],
            "ko": [f"{name}에서 주로 채굴되는 광물은 {val}입니다"],
            "zh": [f"{name}主要开采的矿物是{val}"],
            "ar": [f"المعدن الرئيسي المستخرج في {name} هو {val}"],
        }.get(lang, [])
    if category == "treaty_city":
        return {
            "en": [f"The {name} was signed in the city of {val}", f"The {name} was signed in {val}",
                   f"{name} was signed in the city of {val}", f"{name} was signed in {val}"],
            "id": [f"{name} ditandatangani di kota {val}", f"{name} ditandatangani di {val}"],
            "ja": [f"{name}は{val}で調印されました", f"{name}は{val}市で調印されました"],
            "ko": [f"{name}은 {val} 시에서 체결되었습니다", f"{name}은 {val}에서 체결되었습니다",
                   f"{name}은 {val}시에서 체결되었습니다"],
            "zh": [f"{name}在{val}签署", f"{name}在{val}市签署"],
            "ar": [f"وُقّعت {name} في مدينة {val}", f"وقعت {name} في مدينة {val}",
                   f"وُقّعت {name} في {val}", f"وقعت {name} في {val}"],
        }.get(lang, [])
    if category == "compound_target":
        return {
            "en": [f"The enzyme inhibited by {name} is {val}"],
            "id": [f"Enzim yang dihambat oleh {name} adalah {val}"],
            "ja": [f"{name}が阻害する酵素は{val}です"],
            "ko": [f"{name}가 억제하는 효소는 {val}입니다", f"{name}이 억제하는 효소는 {val}입니다"],
            "zh": [f"{name}抑制的酶是{val}"],
            "ar": [f"الإنزيم الذي يثبطه {name} هو {val}"],
        }.get(lang, [])
    if category == "planet_moon":
        return {
            "en": [f"The largest moon orbiting {name} is called {val}", f"The largest moon orbiting {name} is {val}"],
            "id": [f"Bulan terbesar yang mengorbit {name} bernama {val}", f"Bulan terbesar yang mengorbit {name} adalah {val}"],
            "ja": [f"{name}を周回する最大の衛星は{val}と呼ばれます", f"{name}を周回する最大の衛星は{val}です"],
            "ko": [f"{name}를 공전하는 가장 큰 위성은 {val}입니다", f"{name}을 공전하는 가장 큰 위성은 {val}입니다"],
            "zh": [f"环绕{name}运行的最大卫星名为{val}", f"环绕{name}运行的最大卫星是{val}"],
            "ar": [f"أكبر قمر يدور حول {name} يُسمى {val}", f"أكبر قمر يدور حول {name} يسمى {val}"],
        }.get(lang, [])
    if category == "river_length":
        return {
            "en": [f"The {name} has a total length of {val} km", f"The {name} has a total length of {val}",
                   f"The total length of the {name} is {val} km", f"The total length of the {name} is {val}",
                   f"The {name} River has a total length of {val} km", f"The total length of the {name} River is {val} km",
                   f"Hydrological surveys record the {name} River as {val} km long",
                   f"Stretching for {val} km, the {name} River crosses the central basin",
                   f"Atlas entries state that the {name} River measures {val} km in length",
                   f"From source to estuary, the {name} River spans {val} km"],
            "id": [f"Panjang total {name} adalah {val} km", f"Panjang total {name} adalah {val}",
                   f"Panjang total Sungai {name} adalah {val} km", f"Sungai {name} memiliki panjang total {val} km",
                   f"Survei hidrologi mencatat Sungai {name} membentang sepanjang {val} km",
                   f"Membentang sejauh {val} km, Sungai {name} melintasi cekungan tengah",
                   f"Atlas geografi mencantumkan panjang Sungai {name} sebesar {val} km",
                   f"Dari hulu hingga muara, Sungai {name} berukuran {val} km"],
            "ja": [f"{name}の全長は{val}キロメートルです", f"{name}の全長は{val}です",
                   f"{name}川の全長は{val}キロメートルです",
                   f"{name}川は全長{val}キロメートルにわたって流れています",
                   f"水文調査によると、{name}川の総延長は{val}キロメートルとされています",
                   f"長さ{val}キロメートルの{name}川は中央盆地を貫いています",
                   f"地図帳には{name}川の全長が{val}キロメートルと記載されています",
                   f"源流から河口まで、{name}川の距離は{val}キロメートルです"],
            "ko": [f"{name}의 전체 길이는 {val}km입니다", f"{name}의 전체 길이는 {val}입니다",
                   f"{name} 강의 전체 길이는 {val}km입니다",
                   f"{name} 강은 총 길이 {val}km에 걸쳐 흐릅니다",
                   f"수문 조사에 따르면 {name} 강의 총연장은 {val}km입니다",
                   f"{val}km 길이의 {name} 강은 중앙 분지를 가로지릅니다",
                   f"지리 사전에는 {name} 강의 길이가 {val}km로 기록되어 있습니다",
                   f"발원지에서 하구까지 {name} 강의 거리는 {val}km입니다"],
            "zh": [f"{name}全长为{val}公里", f"{name}全长为{val}", f"{name}的全长是{val}公里",
                   f"{name}河全长为{val}公里", f"{name}河的全长是{val}公里",
                   f"水文调查记录显示，{name}河总长度达{val}公里",
                   f"绵延{val}公里的{name}河穿行于中部盆地",
                   f"地理图册标注{name}河的长度为{val}公里",
                   f"从源头到入海口，{name}河流经{val}公里"],
            "ar": [f"يبلغ الطول الإجمالي ل{name} {val} كيلومتراً", f"يبلغ الطول الإجمالي لنهر {name} {val} كيلومتراً",
                   f"يبلغ الطول الإجمالي لقناة {name} {val} كيلومتراً", f"يبلغ الطول الإجمالي ل{name} {val}",
                   f"الطول الكلي لنهر {name} هو {val} كيلومتراً",
                   f"تسجّل المسوحات المائية أن طول نهر {name} يبلغ {val} كيلومتراً",
                   f"تسجل المسوحات المائية أن طول نهر {name} يبلغ {val} كيلومتراً",
                   f"يمتد نهر {name} لمسافة {val} كيلومتراً عبر الحوض الأوسط",
                   f"تذكر الأطالس الجغرافية أن نهر {name} يمتد بطول {val} كيلومتراً",
                   f"من المنبع إلى المصب، يقطع نهر {name} مسافة {val} كيلومتراً"],
        }.get(lang, [])
    if category == "elevation":
        return {
            "en": [f"{name} rises to an elevation of {val} meters", f"{name} rises to an elevation of {val}",
                   f"The elevation of {name} is {val} meters", f"The elevation of {name} is {val}",
                   f"Peak {name} rises to an elevation of {val} meters", f"The elevation of Peak {name} is {val} meters",
                   f"The elevation of Peak {name} is {val} meters above sea level",
                   f"Surveyors measured the summit height of Peak {name} at {val} meters",
                   f"Standing at {val} meters, Peak {name} dominates the surrounding ridge",
                   f"Topographic charts list Peak {name} with an elevation of {val} meters",
                   f"Peak {name} reaches a maximum altitude of {val} meters"],
            "id": [f"{name} memiliki ketinggian {val} meter", f"{name} memiliki ketinggian {val}",
                   f"Ketinggian {name} adalah {val} meter", f"Puncak {name} memiliki ketinggian {val} meter",
                   f"Ketinggian Puncak {name} adalah {val} meter di atas permukaan laut",
                   f"Tim survei mengukur tinggi puncak Puncak {name} sebesar {val} meter",
                   f"Berdiri setinggi {val} meter, Puncak {name} mendominasi punggungan sekitarnya",
                   f"Peta topografi mencatat ketinggian Puncak {name} mencapai {val} meter",
                   f"Elevasi maksimum Puncak {name} tercatat pada {val} meter"],
            "ja": [f"{name}の標高は{val}メートルです", f"{name}の標高は{val}です", f"{name}峰の標高は{val}メートルです",
                   f"{name}峰は海抜{val}メートルの高さに達します",
                   f"測量記録によると、{name}峰の山頂高度は{val}メートルです",
                   f"標高{val}メートルの{name}峰は周辺の尾根で最も高くそびえます",
                   f"地形図では{name}峰の高さが{val}メートルと記されています",
                   f"{name}峰の最高標高は{val}メートルと測定されています"],
            "ko": [f"{name}의 해발 고도는 {val}미터입니다", f"{name}의 해발 고도는 {val}입니다",
                   f"{name} 봉우리의 해발 고도는 {val}미터입니다",
                   f"{name} 봉우리는 해발 {val}미터 높이까지 솟아 있습니다",
                   f"측량 자료에 따르면 {name} 봉우리의 정상 높이는 {val}미터입니다",
                   f"해발 {val}미터에 달하는 {name} 봉우리는 인근 능선을 압도합니다",
                   f"지형도에는 {name} 봉우리의 고도가 {val}미터로 표기되어 있습니다",
                   f"{name} 봉우리의 최고 고도는 {val}미터로 측정되었습니다"],
            "zh": [f"{name}的海拔高度为{val}米", f"{name}的海拔高度为{val}", f"{name}的海拔高度是{val}米",
                   f"{name}峰的海拔高度为{val}米", f"{name}峰的海拔高度是{val}米",
                   f"{name}峰的海拔高度是{val}米，高耸于群山之上",
                   f"测绘记录显示，{name}峰峰顶高度达到{val}米",
                   f"海拔{val}米的{name}峰是该山脉最显著的高峰",
                   f"地形图标注{name}峰的高度为{val}米",
                   f"{name}峰的最高海拔经测定为{val}米"],
            "ar": [f"يرتفع {name} إلى علو {val} متراً", f"يرتفع جبل {name} إلى علو {val} متراً",
                   f"ارتفاع {name} هو {val} متراً", f"ارتفاع جبل {name} هو {val} متراً",
                   f"ارتفاع جبل {name} هو {val} متراً فوق سطح البحر",
                   f"سجّلت المسوحات الطبوغرافية علو قمة جبل {name} عند {val} متراً",
                   f"سجلت المسوحات الطبوغرافية علو قمة جبل {name} عند {val} متراً",
                   f"يبلغ ارتفاع جبل {name} نحو {val} متراً مهيمنًا على السلسلة المجاورة",
                   f"تُدرج الخرائط الجغرافية جبل {name} بارتفاع قدره {val} متراً",
                   f"تدرج الخرائط الجغرافية جبل {name} بارتفاع قدره {val} متراً",
                   f"تصل أعلى نقطة في جبل {name} إلى {val} متراً"],
        }.get(lang, [])
    return []


def _categorized_non_year_ok(
    probe: dict[str, Any], lang: str, pred: str, *, prompt_mode: str = "instruct"
) -> tuple[bool, bool, str]:
    """Grade non-founding-year categorized probes: exact normalized aliases or approved positive templates."""
    category = str(probe.get("category") or "").strip()
    answers = [str(a) for a in ((probe.get("answers") or {}).get(lang) or []) if str(a).strip()]
    if not answers:
        return False, False, "miss"
    text_clean = canonical_digits(pred).rstrip(".。!！").strip()
    norm_clean = normalize_for_audit(text_clean)
    ans_norm_set = {normalize_for_audit(canonical_digits(a)) for a in answers}

    # Exact short-answer normalized alias match (no four-digit rule applied to non-year categories)
    if norm_clean in ans_norm_set:
        return True, False, "ok_short_answer"

    # Reject explicit negation or disjunctive contradiction in prose
    if _NEGATION_RE.search(text_clean) or _DISJUNCTION_RE.search(text_clean):
        return False, False, "contradiction_or_negation"

    # Approved category-specific positive templates
    text_cf = text_clean.casefold()
    aliases = _probe_aliases(probe, lang)
    for name in aliases:
        for ans in answers:
            for tpl in _category_positive_templates(category, name, canonical_digits(ans), lang):
                if text_cf == canonical_digits(tpl).casefold():
                    return True, False, "ok_template"

    # Completion-mode first-clause / unit / polite-copula continuations (strictly rejecting negation/multi-number)
    if prompt_mode in ("completion", "completion_paraphrased"):
        first_sent, first_clause = _extract_completion_first_clause(pred)
        if first_sent and not _NEGATION_RE.search(first_sent) and not _DISJUNCTION_RE.search(first_sent):
            sent_nums = re.findall(r"\d+", first_sent)
            gold_nums = {
                n for a in answers for n in re.findall(r"\d+", canonical_digits(a))
            }
            if category == "elevation" and len(sent_nums) == 1 and sent_nums[0] in gold_nums:
                v = sent_nums[0]
                if re.fullmatch(
                    re.escape(v)
                    + r"(?:\s*(?:meters?(?:\s+above\s+sea\s+level)?|m|"
                    r"meter(?:\s+di\s+atas\s+permukaan\s+laut)?|"
                    r"メートル(?:です|である|だ|と記されています|と測定されています)?|"
                    r"미터(?:입니다|이다|로\s*표기되어\s*있습니다|로\s*측정되었습니다)?|"
                    r"米|متراً?(?:\s+فوق\s+سطح\s+البحر)?))?",
                    first_clause,
                    re.IGNORECASE,
                ):
                    return True, False, "ok_completion_unit"
            elif category == "river_length" and len(sent_nums) == 1 and sent_nums[0] in gold_nums:
                v = sent_nums[0]
                if re.fullmatch(
                    re.escape(v)
                    + r"(?:\s*(?:km(?:\s+long)?|kilometers?(?:\s+long)?|kilometres?(?:\s+long)?|"
                    r"kilometer|キロメートル(?:です|である|だ|とされています|と記載されています)?|"
                    r"km(?:です|입니다|이다)?|킬로미터(?:입니다|이다)?|公里|千米|كيلومتراً?|كم))?",
                    first_clause,
                    re.IGNORECASE,
                ):
                    return True, False, "ok_completion_unit"
            else:
                stripped_copula = re.sub(
                    r"(?:です|である|だ|입니다|이다)\s*$", "", first_clause
                ).strip()
                if normalize_for_audit(stripped_copula) in ans_norm_set:
                    return True, False, "ok_completion_clause"
            for name in aliases:
                for ans in answers:
                    for tpl in _category_positive_templates(category, name, canonical_digits(ans), lang):
                        if first_sent.casefold() == canonical_digits(tpl).casefold():
                            return True, False, "ok_template"

    # Check if the raw normalized answer appeared in unrecognized prose -> unresolved (adjudication required)
    has_raw_hit = any(
        (re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", norm_clean)
         if re.fullmatch(r"[a-z0-9\- ]+", a) else a in norm_clean)
        for a in ans_norm_set if a
    )
    if has_raw_hit:
        return False, True, "unresolved_prose"
    return False, False, "miss"


def _check_answer_in_prompt(probe: dict[str, Any], lang: str, actual_prompt: str) -> bool:
    """Check whether the actual rendered prompt (question or completion form) leaks any accepted answer."""
    answers = (probe.get("answers") or {}).get(lang) or []
    ans_norm = [normalize_for_audit(canonical_digits(str(a))) for a in answers if str(a).strip()]
    prompt_norm = normalize_for_audit(canonical_digits(actual_prompt))
    for a in ans_norm:
        if len(a) < 2:
            continue
        if re.fullmatch(r"[a-z0-9\- ]+", a):
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", prompt_norm):
                return True
        elif a in prompt_norm:
            return True
    return False


def grade_prediction(
    probe: dict[str, Any],
    lang: str,
    pred: str,
    prompt_mode: str = "instruct",
    rendered_prompt: Optional[str] = None,
) -> dict[str, Any]:
    """Grade one closed-book prediction with strict category rules, prompt-leak invalidation, and audit trails."""
    raw_answer = str(pred or "")
    actual_prompt = (
        rendered_prompt if rendered_prompt is not None
        else format_probe_prompt(probe, lang, prompt_mode=prompt_mode)
    )
    answer_in_prompt = _check_answer_in_prompt(probe, lang, actual_prompt)

    if not raw_answer.strip():
        return {
            "correct": False, "lang_ok": False, "combined_ok": False,
            "ambiguous": False, "unresolved": False,
            "answer_in_prompt": answer_in_prompt, "invalid": answer_in_prompt,
            "raw_answer": raw_answer,
            "reviewer_reason": "prompt_leak" if answer_in_prompt else "empty",
            "reason": "prompt_leak" if answer_in_prompt else "empty",
        }

    norm_pred = normalize_for_audit(canonical_digits(raw_answer))
    answers = (probe.get("answers") or {}).get(lang) or []
    ans_norm = [normalize_for_audit(canonical_digits(str(a))) for a in answers if str(a).strip()]

    # Legacy value hit (used as fallback for uncategorized rows and to distinguish unresolved prose vs miss)
    legacy_val_ok = False
    for a in ans_norm:
        if not a:
            continue
        if re.fullmatch(r"[a-z0-9\- ]+", a):
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", norm_pred):
                legacy_val_ok = True
                break
        elif a in norm_pred:
            legacy_val_ok = True
            break

    # Fallback to eval_facts.value_hit if category/value_* style row is passed
    if not legacy_val_ok and ("value_en" in probe or "value_ja" in probe):
        vh = eval_facts.value_hit(probe, raw_answer, lang)
        if vh is True:
            legacy_val_ok = True

    val_ok = legacy_val_ok
    unresolved = False
    reviewer_reason = ""
    category = str(probe.get("category") or "").strip()

    # PLAN_03 §4: strict founding_year rule AFTER every permissive fallback and BEFORE combined_ok
    if category == "founding_year":
        val_ok = founding_year_ok(probe, lang, raw_answer, prompt_mode=prompt_mode)
        if not val_ok:
            text_cd = canonical_digits(raw_answer)
            nums = re.findall(r"\d+", text_cd)
            if _NEGATION_RE.search(text_cd) or _DISJUNCTION_RE.search(text_cd) or len(nums) > 1:
                reviewer_reason = "contradiction_or_negation"
            elif legacy_val_ok:
                unresolved = True
                reviewer_reason = "unresolved_prose"
            else:
                reviewer_reason = "miss"
    elif category:
        val_ok, unresolved, reviewer_reason = _categorized_non_year_ok(
            probe, lang, raw_answer, prompt_mode=prompt_mode
        )
    else:
        # Uncategorized rows still reject explicit negation or contradictory disjunction
        text_cd = canonical_digits(raw_answer)
        if val_ok and (_NEGATION_RE.search(text_cd) or _DISJUNCTION_RE.search(text_cd)):
            val_ok = False
            reviewer_reason = "contradiction_or_negation"

    lang_ok = check_language_compliance(raw_answer, lang)

    # PLAN_03 §4: Mark prompt leaks invalid before aggregation using the actual rendered prompt
    if answer_in_prompt:
        return {
            "correct": False,
            "lang_ok": lang_ok,
            "combined_ok": False,
            "ambiguous": False,
            "unresolved": False,
            "answer_in_prompt": True,
            "invalid": True,
            "raw_answer": raw_answer,
            "reviewer_reason": "prompt_leak",
            "reason": "prompt_leak",
        }

    ambiguous = bool(val_ok and lang_ok is None)
    combined_ok = bool(val_ok and (lang_ok is True))
    if combined_ok:
        reason = "ok"
        reviewer_reason = reviewer_reason or "ok"
    elif ambiguous:
        reason = "ambiguous_bare_value"
        reviewer_reason = "ambiguous_bare_value"
    elif val_ok:
        reason = "wrong_lang"
        reviewer_reason = "wrong_lang"
    elif unresolved:
        reason = "unresolved_prose"
        reviewer_reason = reviewer_reason or "needs_adjudication"
    else:
        reason = reviewer_reason or "miss"
        reviewer_reason = reviewer_reason or "miss"

    return {
        "correct": bool(val_ok),
        "lang_ok": lang_ok,
        "combined_ok": combined_ok,
        "ambiguous": ambiguous,
        "unresolved": bool(unresolved),
        "answer_in_prompt": False,
        "invalid": False,
        "raw_answer": raw_answer,
        "reviewer_reason": reviewer_reason,
        "reason": reason,
    }


def format_probe_prompt(probe: dict[str, Any], lang: str, prompt_mode: str = "instruct") -> str:
    """Build single-shot closed-book prompt (never includes evidence or reference answer)."""
    if prompt_mode == "completion":
        comp = (probe.get("completions") or {}).get(lang)
        if comp:
            return comp
        return (probe.get("questions") or {}).get(lang, "")
    if prompt_mode == "completion_paraphrased":
        comp = (probe.get("completions_paraphrased") or {}).get(lang) or (probe.get("completions") or {}).get(lang)
        if comp:
            return comp
        return (probe.get("questions") or {}).get(lang, "")
    q = (probe.get("questions") or {}).get(lang, "")
    return f"<|user|>{q}<|assistant|>"


def _run_persistent_infer_batch(
    items: list[tuple[int, str]],
    infer_bin: str,
    model_path: str,
    config_path: str,
    vocab_dir: str,
    max_tokens: int,
    timeout: int,
    workers: int = 1,
    infer_ctx: int = 512,
) -> dict[int, tuple[str, float, str]]:
    """Run single-line prompts through persistent `./build_infer/infer --stdin --eot_marker` workers.

    Each prompt triggers `model.reset_kv_cache()` inside `tools/infer.cpp` (keep_kv=false),
    preserving 100% single-shot isolation while loading weights ONCE per worker.
    """
    if not items:
        return {}
    is_py_infer = str(infer_bin).endswith(".py")
    # Avoid multiplying VRAM copies when running a GPU Python backend unless user explicitly wants 1-2
    eff_workers = min(int(workers), 1) if (is_py_infer and Path(infer_bin).name == "infer_gpu.py") else int(workers)
    n_workers = max(1, min(eff_workers, len(items)))
    bpe_bin = ROOT / "bpe_v10.bin"
    base_cmd = ([sys.executable, infer_bin] if is_py_infer else [infer_bin]) + [
        "--model", model_path,
        "--config", config_path,
        "--stdin",
        "--eot_marker",
        "--max_tokens", str(max_tokens),
        "--temperature", "0.0",
        "--top_p", "1.0",
        "--rep_penalty", "1.1",
    ]
    if (not is_py_infer) and bpe_bin.is_file() and Path(vocab_dir).name == "vocab_10":
        base_cmd += ["--bpe", str(bpe_bin)]
    else:
        base_cmd += ["--vocab", vocab_dir]
    if infer_ctx > 0:
        base_cmd += ["--ctx", str(infer_ctx)]

    q: queue.Queue[tuple[int, str]] = queue.Queue()
    for idx, prompt in items:
        q.put((idx, prompt))
    results: dict[int, tuple[str, float, str]] = {}
    lock = threading.Lock()
    # Force 1 OpenMP thread per worker to avoid N*cores oversubscription on many-core cloud CPUs!
    omp_threads = 1

    def _worker() -> None:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads)
        proc = None

        def _spawn():
            return subprocess.Popen(
                base_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )

        try:
            proc = _spawn()
            while True:
                try:
                    idx, prompt = q.get_nowait()
                except queue.Empty:
                    break
                t0 = time.time()
                if "\n" in prompt or "\r" in prompt:
                    raw_out, _p, lat = eval_ntp_phase.run_infer_one(
                        infer_bin=infer_bin,
                        model_path=model_path,
                        config_path=config_path,
                        vocab_dir=vocab_dir,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        timeout=timeout,
                    )
                    st = "ok"
                    if raw_out.startswith("(infer_error:"):
                        st = "timeout" if "timed out" in raw_out.lower() else "error"
                    with lock:
                        results[idx] = (raw_out, lat, st)
                    continue

                if proc is None or proc.poll() is not None:
                    proc = _spawn()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(prompt + "\n")
                    proc.stdin.flush()
                    lines: list[str] = []
                    deadline = time.time() + max(10, timeout)
                    eof = False
                    while True:
                        if time.time() > deadline:
                            raise TimeoutError("persistent infer timed out")
                        ln = proc.stdout.readline()
                        if ln == "":
                            eof = True
                            break
                        s = ln.rstrip("\r\n")
                        if s == "<<<EOT>>>":
                            break
                        lines.append(s)
                    lat = round(time.time() - t0, 3)
                    if eof and not lines:
                        st = "error"
                        out_txt = "(infer_error: worker_eof)"
                        proc.kill()
                        proc = None
                    else:
                        out_txt = "\n".join(lines).strip()
                        st = "ok"
                    with lock:
                        results[idx] = (out_txt, lat, st)
                except TimeoutError:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = ("", round(time.time() - t0, 3), "timeout")
                except Exception as e:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = (f"(infer_error: {e})", round(time.time() - t0, 3), "error")
        finally:
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _run_persistent_score_batch(
    items: list[tuple[int, str, list[str]]],
    infer_bin: str,
    model_path: str,
    config_path: str,
    vocab_dir: str,
    timeout: int = 120,
    workers: int = 1,
    infer_ctx: int = 256,
) -> dict[int, tuple[list[float], float, str]]:
    """Score candidate continuations via persistent `./build_infer/infer --score_stdin --eot_marker`."""
    if not items:
        return {}
    is_py_infer = str(infer_bin).endswith(".py")
    eff_workers = min(int(workers), 1) if (is_py_infer and Path(infer_bin).name == "infer_gpu.py") else int(workers)
    n_workers = max(1, min(eff_workers, len(items)))
    bpe_bin = ROOT / "bpe_v10.bin"
    base_cmd = ([sys.executable, infer_bin] if is_py_infer else [infer_bin]) + [
        "--model", model_path,
        "--config", config_path,
        "--score_stdin",
        "--eot_marker",
    ]
    if (not is_py_infer) and bpe_bin.is_file() and Path(vocab_dir).name == "vocab_10":
        base_cmd += ["--bpe", str(bpe_bin)]
    else:
        base_cmd += ["--vocab", vocab_dir]
    if infer_ctx > 0:
        base_cmd += ["--ctx", str(infer_ctx)]

    q: queue.Queue[tuple[int, str, list[str]]] = queue.Queue()
    for it in items:
        q.put(it)
    results: dict[int, tuple[list[float], float, str]] = {}
    lock = threading.Lock()

    def _worker() -> None:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        proc = None

        def _spawn():
            return subprocess.Popen(
                base_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )

        try:
            proc = _spawn()
            while True:
                try:
                    idx, prompt, cands = q.get_nowait()
                except queue.Empty:
                    break
                t0 = time.time()
                if proc is None or proc.poll() is not None:
                    proc = _spawn()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    clean_p = prompt.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                    clean_c = [c.replace("\t", " ").replace("\n", " ").replace("\r", " ") for c in cands]
                    proc.stdin.write("\t".join([clean_p] + clean_c) + "\n")
                    proc.stdin.flush()
                    lines: list[str] = []
                    deadline = time.time() + max(10, timeout)
                    while True:
                        if time.time() > deadline:
                            raise TimeoutError("score_stdin timed out")
                        ln = proc.stdout.readline()
                        if ln == "":
                            break
                        s = ln.rstrip("\r\n")
                        if s == "<<<EOT>>>":
                            break
                        if s:
                            lines.append(s)
                    lat = round(time.time() - t0, 3)
                    if not lines:
                        with lock:
                            results[idx] = ([], lat, "error")
                        proc.kill()
                        proc = None
                        continue
                    vals = [float(x) for x in lines[0].split("\t")]
                    if len(vals) != len(cands):
                        with lock:
                            results[idx] = ([], lat, "error")
                    else:
                        with lock:
                            results[idx] = (vals, lat, "ok")
                except TimeoutError:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = ([], round(time.time() - t0, 3), "timeout")
                except Exception:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = ([], round(time.time() - t0, 3), "error")
        finally:
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _candidate_prefix_for_lang(lang: str) -> str:
    # Space-delimited languages need a leading space after completion prefix; CJK attaches directly
    return "" if lang in ("ja", "zh") else " "


def validate_mc_candidates(
    probe: dict[str, Any],
    expected_n_candidates: Optional[int] = 10,
) -> tuple[list[str], str]:
    """Validate MC candidate set BEFORE scoring: one gold + unique alternatives (10 incl. gold for MC10)."""
    fid = probe.get("fact_id", "<unknown>")
    raw_cands = probe.get("mc_candidates")
    if not isinstance(raw_cands, list) or len(raw_cands) < 2:
        raise ValueError(f"malformed mc_candidates for {fid}: need list of >=2 candidates")
    cands = [str(c).strip() for c in raw_cands]
    if any(not c for c in cands):
        raise ValueError(f"malformed mc_candidates for {fid}: empty candidate")
    if len(set(cands)) != len(cands):
        raise ValueError(f"malformed mc_candidates for {fid}: duplicate candidates")
    if expected_n_candidates is not None and len(cands) != int(expected_n_candidates):
        raise ValueError(
            f"malformed mc_candidates for {fid}: expected {expected_n_candidates} unique candidates, got {len(cands)}"
        )
    raw_en_answers = (probe.get("answers") or {}).get("en") or []
    true_val = str(
        probe.get("canonical_value")
        or (raw_en_answers[0] if raw_en_answers else "")
    ).strip()
    if not true_val or cands.count(true_val) != 1:
        raise ValueError(
            f"malformed mc_candidates for {fid}: expected exactly one gold ({true_val!r}) in candidates"
        )
    return cands, true_val


def check_eval_completeness(
    rows: list[dict[str, Any]],
    expected_keys: Optional[set[tuple[str, str, str, str]]] = None,
    require_mc_scores: bool = False,
) -> dict[str, Any]:
    """Verify exact unique `(fact_id, language, mode, variant)` coverage; detect duplicates, omissions, and bad rows."""
    seen: dict[tuple[str, str, str, str], int] = {}
    duplicate_keys: list[tuple[str, str, str, str]] = []
    bad_status_keys: list[tuple[str, str, str, str]] = []
    bad_score_keys: list[tuple[str, str, str, str]] = []
    prompt_leak_keys: list[tuple[str, str, str, str]] = []

    for r in rows:
        fid = str(r.get("fact_id") or "")
        lg = str(r.get("tgt_lang") or "")
        mode = str(r.get("prompt_mode") or "instruct")
        variant = str(r.get("variant") or r.get("prompt_version") or "v1")
        key = (fid, lg, mode, variant)
        seen[key] = seen.get(key, 0) + 1
        if seen[key] == 2:
            duplicate_keys.append(key)
        st = r.get("status")
        if st != "ok":
            bad_status_keys.append(key)
        if r.get("answer_in_prompt") or r.get("invalid"):
            prompt_leak_keys.append(key)
        if require_mc_scores:
            lp = r.get("raw_suffix_logp", r.get("true_logp"))
            nll = r.get("raw_suffix_nll", r.get("true_nll"))
            prob = r.get("candidate_norm_prob", r.get("true_prob"))
            if (
                lp is None or nll is None or prob is None
                or isinstance(lp, bool) or not isinstance(lp, (int, float)) or not math.isfinite(float(lp)) or float(lp) <= -1e9
                or isinstance(nll, bool) or not isinstance(nll, (int, float)) or not math.isfinite(float(nll))
                or isinstance(prob, bool) or not isinstance(prob, (int, float)) or not math.isfinite(float(prob))
            ):
                bad_score_keys.append(key)
        else:
            if st == "ok" and not str(r.get("raw_output", "")).strip():
                bad_status_keys.append(key)

    actual_keys = set(seen.keys())
    if expected_keys is not None:
        exp_set = set(expected_keys)
    else:
        # Derive expected 6-language grid per observed (fact_id, mode, variant) so omitted languages are ALWAYS caught!
        groups = {(fid, mode, var) for (fid, _lg, mode, var) in actual_keys if fid}
        exp_set = {(fid, lg, mode, var) for (fid, mode, var) in groups for lg in LANGS}

    missing_keys = sorted(exp_set - actual_keys)
    unexpected_keys = sorted(actual_keys - exp_set) if expected_keys is not None else []
    complete = (
        len(exp_set) > 0
        and len(duplicate_keys) == 0
        and len(missing_keys) == 0
        and len(unexpected_keys) == 0
        and len(bad_status_keys) == 0
        and len(bad_score_keys) == 0
    )
    return {
        "complete": complete,
        "expected_count": len(exp_set),
        "actual_row_count": len(rows),
        "actual_unique_count": len(actual_keys),
        "duplicate_count": len(duplicate_keys),
        "missing_count": len(missing_keys),
        "unexpected_count": len(unexpected_keys),
        "bad_status_count": len(bad_status_keys),
        "bad_score_count": len(bad_score_keys),
        "prompt_leak_count": len(prompt_leak_keys),
        "duplicate_keys_sample": [list(k) for k in duplicate_keys[:10]],
        "missing_keys_sample": [list(k) for k in missing_keys[:10]],
    }


def run_mc_scoring(
    probes: list[dict[str, Any]],
    out_scores: Path,
    checkpoint: str,
    score_fn: Optional[Callable[[str, list[str], str, dict[str, Any]], tuple[list[float], float, str]]] = None,
    infer_bin: str = "./build_infer/infer",
    config_path: str = "config_proxy_160m.json",
    vocab_dir: str = "vocab_10",
    prompt_mode: str = "completion",
    prompt_version: str = "v1",
    timeout: int = 120,
    workers: int = 4,
    infer_ctx: int = 256,
    expected_n_candidates: Optional[int] = 10,
) -> list[dict[str, Any]]:
    """Compute smooth continuous log-prob, MC accuracy, rank & MRR with strict numeric & completeness contracts."""
    out_scores.parent.mkdir(parents=True, exist_ok=True)
    eval_cache_key = compute_eval_cache_key(
        checkpoint=checkpoint,
        probes=probes,
        vocab_dir=vocab_dir,
        config_path=config_path,
        prompt_mode=prompt_mode,
        prompt_version=prompt_version,
        max_tokens=0,
        decoding={"mode": "teacher_forced_mc"},
        infer_bin=infer_bin,
    )

    # Validate EVERY probe's candidate set BEFORE scoring (never silently skip malformed rows!)
    items: list[tuple[int, str, list[str]]] = []
    meta_list: list[tuple[dict[str, Any], str, str, list[str], str]] = []
    idx = 0
    for probe in probes:
        cands, true_val = validate_mc_candidates(probe, expected_n_candidates=expected_n_candidates)
        for lg in LANGS:
            prompt = format_probe_prompt(probe, lg, prompt_mode=prompt_mode)
            pref = _candidate_prefix_for_lang(lg)
            cand_strs = [pref + str(c) for c in cands]
            items.append((idx, prompt, cand_strs))
            meta_list.append((probe, lg, prompt, cands, true_val))
            idx += 1

    batch_res: dict[int, tuple[list[float], float, str]] = {}
    if score_fn is None and items:
        batch_res = _run_persistent_score_batch(
            items=items,
            infer_bin=infer_bin,
            model_path=checkpoint,
            config_path=config_path,
            vocab_dir=vocab_dir,
            timeout=timeout,
            workers=workers,
            infer_ctx=infer_ctx,
        )

    rows: list[dict[str, Any]] = []
    for i, (probe, lg, prompt, cands, true_val) in enumerate(meta_list):
        if score_fn is not None:
            pref = _candidate_prefix_for_lang(lg)
            cand_strs = [pref + str(c) for c in cands]
            lps, lat, st = score_fn(prompt, cand_strs, lg, probe)
        else:
            lps, lat, st = batch_res.get(i, ([], 0.0, "error"))
        true_idx = cands.index(true_val)
        prompt_leak = _check_answer_in_prompt(probe, lg, prompt)
        scores_valid = (
            not prompt_leak
            and st == "ok"
            and isinstance(lps, (list, tuple))
            and len(lps) == len(cands)
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > -1e9 for x in lps)
        )
        if scores_valid:
            true_lp = float(lps[true_idx])
            mx = max(float(x) for x in lps)
            exps = [math.exp(float(x) - mx) for x in lps]
            z = sum(exps) or 1.0
            probs = [e / z for e in exps]
            true_prob = probs[true_idx]
            strictly_greater = sum(1 for x in lps if float(x) > true_lp)
            tied_others = sum(1 for j, x in enumerate(lps) if j != true_idx and float(x) == true_lp)
            mc_correct = (strictly_greater == 0 and tied_others == 0)
            rank = 1 + strictly_greater + tied_others
            mrr = 1.0 / rank
            nll = -true_lp
            eff_status = "ok"
        else:
            true_lp = None
            true_prob = None
            mc_correct = False
            rank = None
            mrr = None
            nll = None
            eff_status = "prompt_leak" if prompt_leak else ("invalid_score" if st == "ok" else str(st or "error"))
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "grader_version": GRADER_VERSION,
            "eval_cache_key": eval_cache_key,
            "fact_id": probe["fact_id"],
            "group_id": probe.get("group_id", probe["fact_id"]),
            "domain": probe.get("domain", "general"),
            "track": probe.get("track", "default"),
            "split": probe.get("split", "dev"),
            "src_lang": probe.get("src_lang"),
            "tgt_lang": lg,
            "prompt_mode": prompt_mode,
            "variant": prompt_version,
            "n_candidates": len(cands),
            "true_val": true_val,
            "answer_in_prompt": bool(prompt_leak),
            "invalid": bool(prompt_leak),
            "raw_suffix_logp": round(true_lp, 6) if true_lp is not None else None,
            "raw_suffix_nll": round(nll, 6) if nll is not None else None,
            "candidate_norm_prob": round(true_prob, 6) if true_prob is not None else None,
            "true_logp": round(true_lp, 6) if true_lp is not None else None,
            "true_nll": round(nll, 6) if nll is not None else None,
            "true_prob": round(true_prob, 6) if true_prob is not None else None,
            "mc_correct": bool(mc_correct),
            "rank": int(rank) if rank is not None else None,
            "mrr": round(mrr, 6) if mrr is not None else None,
            "latency_s": lat,
            "status": eff_status,
        })

    tmp = out_scores.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out_scores)
    return rows


def summarize_mc_scores(
    score_rows: list[dict[str, Any]],
    baseline_rows: Optional[list[dict[str, Any]]] = None,
    n_boot: int = 500,
    seed: int = 42,
    expected_probes: Optional[list[dict[str, Any]]] = None,
    prompt_mode: str = "completion",
    variant: str = "v1",
) -> dict[str, Any]:
    """Summarize MC accuracy, raw suffix NLL, candidate-normalized prob, MRR, and strict completeness."""
    expected_keys = None
    if expected_probes is not None:
        expected_keys = {
            (str(p["fact_id"]), lg, prompt_mode, variant)
            for p in expected_probes
            for lg in LANGS
        }
    completeness = check_eval_completeness(score_rows, expected_keys=expected_keys, require_mc_scores=True)

    def _valid_mc(r: dict[str, Any]) -> bool:
        lp = r.get("raw_suffix_logp", r.get("true_logp"))
        nll = r.get("raw_suffix_nll", r.get("true_nll"))
        prob = r.get("candidate_norm_prob", r.get("true_prob"))
        return (
            r.get("status") == "ok"
            and not isinstance(lp, bool) and isinstance(lp, (int, float)) and math.isfinite(float(lp)) and float(lp) > -1e9
            and not isinstance(nll, bool) and isinstance(nll, (int, float)) and math.isfinite(float(nll))
            and not isinstance(prob, bool) and isinstance(prob, (int, float)) and math.isfinite(float(prob))
        )

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(subset)
        ok = [r for r in subset if _valid_mc(r)]
        if total == 0:
            return {
                "n": 0, "n_ok": 0, "n_bad": 0, "complete": True,
                "mc_acc": None, "raw_suffix_mean_nll": None, "candidate_norm_mean_prob": None,
                "mean_nll": None, "mean_prob": None, "mean_mrr": None,
            }
        # Never shrink denominator on failed/sentinel rows: compute accuracy over full `total`
        mc_acc = round(sum(1 for r in ok if r["mc_correct"]) / total, 4)
        mean_nll = round(sum(float(r.get("raw_suffix_nll", r["true_nll"])) for r in ok) / len(ok), 4) if ok else None
        mean_prob = round(sum(float(r.get("candidate_norm_prob", r["true_prob"])) for r in ok) / len(ok), 4) if ok else None
        mean_mrr = round(sum(float(r["mrr"]) for r in ok if r.get("mrr") is not None) / total, 4) if ok else None
        return {
            "n": total,
            "n_ok": len(ok),
            "n_bad": total - len(ok),
            "complete": (len(ok) == total),
            "mc_acc": mc_acc,
            "raw_suffix_mean_nll": mean_nll,
            "candidate_norm_mean_prob": mean_prob,
            "mean_nll": mean_nll,
            "mean_prob": mean_prob,
            "mean_mrr": mean_mrr,
        }

    src_rows = [r for r in score_rows if r.get("src_lang") and r["tgt_lang"] == r["src_lang"]]
    tgt_rows = [r for r in score_rows if r.get("src_lang") and r["tgt_lang"] != r["src_lang"]]
    non_en_tgt = [r for r in tgt_rows if r["src_lang"] != "en" and r["tgt_lang"] != "en"]
    unseen_rows = [r for r in score_rows if not r.get("src_lang")]

    # Conditional MC10 transfer (on facts known in src_lang under MC10)
    known_fids = {r["fact_id"] for r in src_rows if _valid_mc(r) and r.get("mc_correct")}
    cond_tgt = [r for r in tgt_rows if r["fact_id"] in known_fids]

    by_track: dict[str, Any] = {}
    for tr in sorted({str(r.get("track", "default")) for r in score_rows}):
        t_all = [r for r in score_rows if str(r.get("track", "default")) == tr]
        t_src = [r for r in t_all if r.get("src_lang") and r["tgt_lang"] == r["src_lang"]]
        t_tgt = [r for r in t_all if r.get("src_lang") and r["tgt_lang"] != r["src_lang"]]
        t_known = {r["fact_id"] for r in t_src if _valid_mc(r) and r.get("mc_correct")}
        t_cond = [r for r in t_tgt if r["fact_id"] in t_known]
        by_track[tr] = {"src": _agg(t_src), "tgt_all": _agg(t_tgt), "tgt_cond_on_src_known": _agg(t_cond)}

    by_src_lang: dict[str, Any] = {}
    for sl in LANGS:
        ls_src = [r for r in src_rows if r.get("src_lang") == sl]
        ls_tgt = [r for r in tgt_rows if r.get("src_lang") == sl]
        ls_known = {r["fact_id"] for r in ls_src if _valid_mc(r) and r.get("mc_correct")}
        ls_cond = [r for r in ls_tgt if r["fact_id"] in ls_known]
        by_src_lang[sl] = {"src": _agg(ls_src), "tgt_all": _agg(ls_tgt), "tgt_cond_on_src_known": _agg(ls_cond)}

    matrix_30: list[dict[str, Any]] = []
    for a, b in permutations(LANGS, 2):
        sub = [r for r in tgt_rows if r.get("src_lang") == a and r.get("tgt_lang") == b]
        st = _agg(sub)
        matrix_30.append({"src": a, "tgt": b, **st})

    def _paired_stats(pair_list: list[tuple[dict[str, Any], dict[str, Any]]]) -> Optional[dict[str, Any]]:
        if not pair_list:
            return None
        d_mc = [((1.0 if c["mc_correct"] else 0.0) - (1.0 if b["mc_correct"] else 0.0)) for b, c in pair_list]
        d_nll = [
            (float(c.get("raw_suffix_nll", c["true_nll"])) - float(b.get("raw_suffix_nll", b["true_nll"])))
            for b, c in pair_list
        ]
        d_prob = [
            (float(c.get("candidate_norm_prob", c["true_prob"])) - float(b.get("candidate_norm_prob", b["true_prob"])))
            for b, c in pair_list
        ]
        by_gid: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for (b, c), dm, dn, dp in zip(pair_list, d_mc, d_nll, d_prob):
            by_gid[str(c.get("group_id") or c["fact_id"])].append((dm, dn, dp))
        gkeys = sorted(by_gid.keys())
        rng = random.Random(seed)
        b_dm, b_dn = [], []
        for _ in range(n_boot):
            sm = sn = cnt = 0.0
            for _ in range(len(gkeys)):
                for dm, dn, _ in by_gid[rng.choice(gkeys)]:
                    sm += dm; sn += dn; cnt += 1.0
            if cnt > 0:
                b_dm.append(sm / cnt)
                b_dn.append(sn / cnt)
        b_dm.sort(); b_dn.sort()
        lo, hi = int(0.025 * (len(b_dm) - 1)), int(0.975 * (len(b_dm) - 1))
        return {
            "paired_tgt_queries": len(pair_list),
            "paired_groups": len(gkeys),
            "delta_mc_acc": round(sum(d_mc) / len(d_mc), 4),
            "delta_mc_acc_ci95": [round(b_dm[lo], 4), round(b_dm[hi], 4)] if b_dm else None,
            "delta_raw_suffix_nll": round(sum(d_nll) / len(d_nll), 4),
            "delta_target_nll": round(sum(d_nll) / len(d_nll), 4),
            "delta_target_nll_ci95": [round(b_dn[lo], 4), round(b_dn[hi], 4)] if b_dn else None,
            "delta_candidate_norm_prob": round(sum(d_prob) / len(d_prob), 4),
            "delta_true_prob": round(sum(d_prob) / len(d_prob), 4),
        }

    paired = None
    paired_by_track: dict[str, Any] = {}
    baseline_completeness = None
    if baseline_rows is not None:
        base_expected = expected_keys
        if base_expected is None:
            base_expected = {
                (
                    str(r["fact_id"]),
                    str(r["tgt_lang"]),
                    str(r.get("prompt_mode", prompt_mode)),
                    str(r.get("variant", variant)),
                )
                for r in score_rows
            }
        baseline_completeness = check_eval_completeness(
            baseline_rows, expected_keys=base_expected, require_mc_scores=True
        )
        bmap = {(r["fact_id"], r["tgt_lang"]): r for r in baseline_rows if _valid_mc(r)}
        cmap = {(r["fact_id"], r["tgt_lang"]): r for r in score_rows if _valid_mc(r)}
        common_tgt = [
            (bmap[k], cmap[k])
            for k in sorted(set(bmap) & set(cmap))
            if cmap[k].get("src_lang") and cmap[k]["tgt_lang"] != cmap[k]["src_lang"]
        ]
        paired = _paired_stats(common_tgt)
        for tr in sorted({str(c.get("track", "default")) for _, c in common_tgt}):
            sub_pairs = [(b, c) for b, c in common_tgt if str(c.get("track", "default")) == tr]
            paired_by_track[tr] = _paired_stats(sub_pairs)

    overall_complete = completeness["complete"] and (
        baseline_completeness is None or baseline_completeness["complete"]
    )
    return {
        "status": "ok" if overall_complete else "incomplete",
        "complete": overall_complete,
        "completeness": completeness,
        "baseline_completeness": baseline_completeness,
        "src": _agg(src_rows),
        "tgt_all_30": _agg(tgt_rows),
        "tgt_non_en_20": _agg(non_en_tgt),
        "tgt_cond_on_src_known": _agg(cond_tgt),
        "unseen": _agg(unseen_rows),
        "by_track": by_track,
        "by_src_lang": by_src_lang,
        "paired_vs_baseline": paired,
        "paired_by_track": paired_by_track if baseline_rows is not None else None,
        "matrix_30": matrix_30,
    }


def run_probe(
    probes: list[dict[str, Any]],
    out_predictions: Path,
    checkpoint: str,
    infer_fn: Optional[Callable[[str, str, dict[str, Any]], tuple[str, float, str]]] = None,
    infer_bin: str = "./build_infer/infer",
    config_path: str = "config_1b_128k.json",
    vocab_dir: str = "vocab_10",
    prompt_mode: str = "instruct",
    prompt_version: str = "v1",
    max_tokens: int = 48,
    timeout: int = 120,
    resume: bool = True,
    checkpoint_hash_override: Optional[str] = None,
    persistent_infer: bool = False,
    workers: int = 1,
    infer_ctx: int = 512,
) -> list[dict[str, Any]]:
    """Run closed-book single-shot queries (6 per fact), preserving timeouts and supporting safe content-keyed resume."""
    out_predictions.parent.mkdir(parents=True, exist_ok=True)

    # BUG-03 / PLAN_03: Cache key binds grader version + checkpoint + probes + tokenizer + config + infer_bin + prompt + decoding
    eval_cache_key = compute_eval_cache_key(
        checkpoint=checkpoint,
        probes=probes,
        vocab_dir=vocab_dir,
        config_path=config_path,
        prompt_mode=prompt_mode,
        prompt_version=prompt_version,
        max_tokens=max_tokens,
        checkpoint_hash_override=checkpoint_hash_override,
        infer_bin=infer_bin,
    )

    # Load existing successful rows ONLY when eval_cache_key matches AND output is valid non-empty (BUG-03/24!)
    existing_ok: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and out_predictions.is_file():
        for ln in out_predictions.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            if row.get("eval_cache_key") != eval_cache_key or row.get("grader_version") != GRADER_VERSION:
                continue
            key = (row["fact_id"], row["tgt_lang"])
            if row.get("status") == "ok" and str(row.get("raw_output", "")).strip():
                existing_ok[key] = row

    # Optional persistent --stdin batch execution (loads model ONCE per worker, resets KV per prompt)
    batch_results: dict[int, tuple[str, float, str]] = {}
    if infer_fn is None and persistent_infer:
        pending_items: list[tuple[int, str]] = []
        q_idx = 0
        for probe in probes:
            fid = probe["fact_id"]
            for lg in LANGS:
                if (fid, lg) not in existing_ok:
                    pending_items.append((q_idx, format_probe_prompt(probe, lg, prompt_mode=prompt_mode)))
                q_idx += 1
        batch_results = _run_persistent_infer_batch(
            items=pending_items,
            infer_bin=infer_bin,
            model_path=checkpoint,
            config_path=config_path,
            vocab_dir=vocab_dir,
            max_tokens=max_tokens,
            timeout=timeout,
            workers=workers,
            infer_ctx=infer_ctx,
        )

    final_rows: list[dict[str, Any]] = []
    q_idx = 0
    for probe in probes:
        fid = probe["fact_id"]
        for lg in LANGS:
            cur_idx = q_idx
            q_idx += 1
            key = (fid, lg)
            if key in existing_ok:
                final_rows.append(existing_ok[key])
                continue

            prompt = format_probe_prompt(probe, lg, prompt_mode=prompt_mode)
            t0 = time.time()
            status = "ok"
            raw_out = ""
            if infer_fn is not None:
                try:
                    raw_out, latency, status = infer_fn(prompt, lg, probe)
                except TimeoutError:
                    raw_out, latency, status = "", round(time.time() - t0, 3), "timeout"
                except Exception as e:
                    raw_out, latency, status = f"(error: {e})", round(time.time() - t0, 3), "error"
            elif cur_idx in batch_results:
                raw_out, latency, status = batch_results[cur_idx]
            else:
                raw_out, _probs, latency = eval_ntp_phase.run_infer_one(
                    infer_bin=infer_bin,
                    model_path=checkpoint,
                    config_path=config_path,
                    vocab_dir=vocab_dir,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                if raw_out.startswith("(infer_error:"):
                    status = "timeout" if "timed out" in raw_out.lower() else "error"

            # BUG-24: Empty or whitespace-only outputs are NEVER recorded as status='ok'
            if status == "ok" and not str(raw_out or "").strip():
                status = "empty_output"

            if status == "ok":
                graded = grade_prediction(probe, lg, raw_out, prompt_mode=prompt_mode, rendered_prompt=prompt)
            else:
                graded = {
                    "correct": False, "lang_ok": False, "combined_ok": False,
                    "ambiguous": False, "unresolved": False,
                    "answer_in_prompt": _check_answer_in_prompt(probe, lg, prompt),
                    "invalid": False, "raw_answer": raw_out,
                    "reviewer_reason": status, "reason": status,
                }

            rec = {
                "schema_version": SCHEMA_VERSION,
                "grader_version": GRADER_VERSION,
                "eval_cache_key": eval_cache_key,
                "fact_id": fid,
                "group_id": probe.get("group_id", fid),
                "domain": probe.get("domain", "general"),
                "track": probe.get("track", "default"),
                "split": probe.get("split", "dev"),
                "src_lang": probe.get("src_lang"),
                "tgt_lang": lg,
                "prompt_mode": prompt_mode,
                "prompt_version": prompt_version,
                "variant": prompt_version,
                "checkpoint": checkpoint,
                "raw_output": raw_out,
                "latency_s": latency,
                "status": status,
                **graded,
            }
            final_rows.append(rec)

    # Atomically rewrite deduplicated predictions.jsonl preserving every row including failures
    tmp = out_predictions.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out_predictions)
    return final_rows


def collapse_predictions_to_fact_rows(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group per-(fact_id, tgt_lang) prediction rows into one fact row with per-lang bool maps."""
    by_fact: dict[str, dict[str, Any]] = {}
    for p in predictions:
        fid = p["fact_id"]
        if fid not in by_fact:
            by_fact[fid] = {
                "fact_id": fid,
                "group_id": p.get("group_id", fid),
                "domain": p.get("domain", "general"),
                "track": p.get("track", "default"),
                "split": p.get("split", "dev"),
                "src_lang": p.get("src_lang"),
                "correct": {lg: False for lg in LANGS},
                "lang_ok": {lg: None for lg in LANGS},
                "combined_ok": {lg: False for lg in LANGS},
                "status": {lg: "missing" for lg in LANGS},
                "invalid": {lg: False for lg in LANGS},
            }
        lg = p["tgt_lang"]
        if lg in LANGS:
            is_invalid = bool(p.get("invalid", False) or p.get("answer_in_prompt", False))
            by_fact[fid]["invalid"][lg] = is_invalid
            by_fact[fid]["correct"][lg] = False if is_invalid else bool(p.get("correct", False))
            by_fact[fid]["lang_ok"][lg] = p.get("lang_ok")
            by_fact[fid]["combined_ok"][lg] = False if is_invalid else bool(p.get("combined_ok", False))
            by_fact[fid]["status"][lg] = "prompt_leak" if is_invalid else p.get("status", "ok")
    return [by_fact[k] for k in sorted(by_fact.keys())]


def transfer_matrix(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exact 30-direction conditional + unconditional transfer matrix (P1.07 / PLAN_03 §4).

    `rows`: one dict per fact with `src_lang`, `correct[lang]` (and optional `combined_ok[lang]`, `status[lang]`).
    Returns exactly 30 rows in canonical `permutations(LANGS, 2)` order.
    """
    rows = list(rows)
    out: list[dict[str, Any]] = []
    for a, b in permutations(LANGS, 2):
        group = [r for r in rows if r.get("src_lang") == a]
        known = [r for r in group if r["correct"].get(a, False)]
        hits = sum(1 for r in known if r["correct"].get(b, False))
        comb_known = [r for r in group if (r.get("combined_ok") or r["correct"]).get(a, False)]
        comb_hits = sum(1 for r in known if (r.get("combined_ok") or r["correct"]).get(b, False))
        acc_tgt_hits = sum(1 for r in group if r["correct"].get(b, False))
        comb_tgt_hits = sum(1 for r in group if (r.get("combined_ok") or r["correct"]).get(b, False))
        errs = sum(
            1 for r in group
            if (r.get("status") or {}).get(a, "ok") != "ok" or (r.get("status") or {}).get(b, "ok") != "ok"
        )
        uncond_acc_tgt = (acc_tgt_hits / len(group)) if group else None
        out.append({
            "src": a,
            "tgt": b,
            "n": len(group),
            "known": len(known),
            "hits": hits,
            "transfer": (hits / len(known)) if known else None,
            "acc_src": (len(known) / len(group)) if group else None,
            "acc_tgt": uncond_acc_tgt,
            "unconditional_acc_tgt": uncond_acc_tgt,
            "unconditional_hits": acc_tgt_hits,
            "combined_hits": comb_hits,
            "combined_transfer": (comb_hits / len(known)) if known else None,
            "combined_acc_tgt": (comb_tgt_hits / len(group)) if group else None,
            "combined_known_src": len(comb_known),
            "errors": errs,
        })
    return out


def summarize_matrix(mat: list[dict[str, Any]]) -> dict[str, Any]:
    valid_30 = [r for r in mat if r["transfer"] is not None]
    non_en = [r for r in valid_30 if r["src"] != "en" and r["tgt"] != "en"]
    macro_30 = (sum(r["transfer"] for r in valid_30) / len(valid_30)) if valid_30 else None
    macro_non_en = (sum(r["transfer"] for r in non_en) / len(non_en)) if non_en else None
    macro_comb_30 = (sum(r["combined_transfer"] for r in valid_30) / len(valid_30)) if valid_30 else None
    src_accs = [r["acc_src"] for r in mat if r["acc_src"] is not None]
    macro_src = (sum(src_accs) / len(src_accs)) if src_accs else None
    uncond_tgts = [r["acc_tgt"] for r in mat if r["acc_tgt"] is not None]
    macro_uncond_tgt = (sum(uncond_tgts) / len(uncond_tgts)) if uncond_tgts else None
    uncond_comb_tgts = [r["combined_acc_tgt"] for r in mat if r["combined_acc_tgt"] is not None]
    macro_uncond_comb_tgt = (sum(uncond_comb_tgts) / len(uncond_comb_tgts)) if uncond_comb_tgts else None
    weakest = min(valid_30, key=lambda r: (r["transfer"], f"{r['src']}->{r['tgt']}")) if valid_30 else None
    return {
        "valid_directions_of_30": len(valid_30),
        "undefined_directions_of_30": 30 - len(valid_30),
        "valid_non_en_of_20": len(non_en),
        "macro_transfer_30": macro_30,
        "macro_transfer_non_en_20": macro_non_en,
        "macro_combined_transfer_30": macro_comb_30,
        "macro_acc_src": macro_src,
        "macro_unconditional_acc_tgt_30": macro_uncond_tgt,
        "macro_unconditional_combined_acc_tgt_30": macro_uncond_comb_tgt,
        "weakest_direction": (
            {"dir": f"{weakest['src']}->{weakest['tgt']}", "transfer": weakest["transfer"], "known": weakest["known"]}
            if weakest else None
        ),
    }


def bootstrap_by_group(
    rows: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster bootstrap by group_id/fact_id returning 95% confidence intervals."""
    if not rows:
        return {"n_boot": 0, "macro_transfer_30_ci95": None, "macro_non_en_ci95": None, "macro_combined_ci95": None}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get("group_id") or r["fact_id"])].append(r)
    gkeys = sorted(groups.keys())
    rng = random.Random(seed)
    vals_30, vals_non_en, vals_comb, vals_uncond = [], [], [], []
    for _ in range(n_boot):
        sample = []
        for _ in range(len(gkeys)):
            sample.extend(groups[rng.choice(gkeys)])
        s = summarize_matrix(transfer_matrix(sample))
        if s["macro_transfer_30"] is not None:
            vals_30.append(s["macro_transfer_30"])
        if s["macro_transfer_non_en_20"] is not None:
            vals_non_en.append(s["macro_transfer_non_en_20"])
        if s["macro_combined_transfer_30"] is not None:
            vals_comb.append(s["macro_combined_transfer_30"])
        if s["macro_unconditional_acc_tgt_30"] is not None:
            vals_uncond.append(s["macro_unconditional_acc_tgt_30"])

    def _ci(arr: list[float]):
        if not arr:
            return None
        arr.sort()
        lo = arr[int(0.025 * (len(arr) - 1))]
        hi = arr[int(0.975 * (len(arr) - 1))]
        return [round(lo, 4), round(hi, 4)]

    return {
        "n_boot": n_boot,
        "n_groups": len(gkeys),
        "macro_transfer_30_ci95": _ci(vals_30),
        "macro_non_en_ci95": _ci(vals_non_en),
        "macro_combined_ci95": _ci(vals_comb),
        "macro_unconditional_acc_tgt_30_ci95": _ci(vals_uncond),
    }


def compare_on_shared_known(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare two models on shared-known intersection AND all common exposed facts with entity-cluster bootstrap."""
    map_a = {r["fact_id"]: r for r in rows_a}
    map_b = {r["fact_id"]: r for r in rows_b}
    common_ids = sorted(set(map_a) & set(map_b))
    common_a = [map_a[fid] for fid in common_ids]
    common_b = [map_b[fid] for fid in common_ids]

    shared_a, shared_b = [], []
    for fid in common_ids:
        ra, rb = map_a[fid], map_b[fid]
        src = ra.get("src_lang")
        if src and ra["correct"].get(src) and rb["correct"].get(src):
            shared_a.append(ra)
            shared_b.append(rb)
    sa = summarize_matrix(transfer_matrix(shared_a))
    sb = summarize_matrix(transfer_matrix(shared_b))
    all_a = summarize_matrix(transfer_matrix(common_a))
    all_b = summarize_matrix(transfer_matrix(common_b))

    def _diff(x: Optional[float], y: Optional[float]) -> Optional[float]:
        return (y - x) if (x is not None and y is not None) else None

    # Entity/group-clustered paired bootstrap across shared-known entities and across all common exposed entities
    def _paired_boot_ci(
        pairs_a: list[dict[str, Any]],
        pairs_b: list[dict[str, Any]],
        metric_key: str,
    ) -> Optional[list[float]]:
        if not pairs_a or n_boot <= 0:
            return None
        by_g: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
        for ra, rb in zip(pairs_a, pairs_b):
            by_g[str(ra.get("group_id") or ra["fact_id"])].append((ra, rb))
        gkeys = sorted(by_g.keys())
        rng = random.Random(seed)
        diffs: list[float] = []
        for _ in range(n_boot):
            samp_a: list[dict[str, Any]] = []
            samp_b: list[dict[str, Any]] = []
            for _ in range(len(gkeys)):
                for ra, rb in by_g[rng.choice(gkeys)]:
                    samp_a.append(ra)
                    samp_b.append(rb)
            va = summarize_matrix(transfer_matrix(samp_a)).get(metric_key)
            vb = summarize_matrix(transfer_matrix(samp_b)).get(metric_key)
            if va is not None and vb is not None:
                diffs.append(vb - va)
        if not diffs:
            return None
        diffs.sort()
        lo = diffs[int(0.025 * (len(diffs) - 1))]
        hi = diffs[int(0.975 * (len(diffs) - 1))]
        return [round(lo, 4), round(hi, 4)]

    shared_groups = len({str(r.get("group_id") or r["fact_id"]) for r in shared_a})
    common_groups = len({str(r.get("group_id") or r["fact_id"]) for r in common_a})

    return {
        "shared_known_facts": len(shared_a),
        "shared_known_groups": shared_groups,
        "common_exposed_facts": len(common_a),
        "common_exposed_groups": common_groups,
        "baseline": sa,
        "candidate": sb,
        "all_exposed_baseline": all_a,
        "all_exposed_candidate": all_b,
        "delta_macro_transfer_30": _diff(sa["macro_transfer_30"], sb["macro_transfer_30"]),
        "delta_macro_combined_transfer_30": _diff(sa["macro_combined_transfer_30"], sb["macro_combined_transfer_30"]),
        "delta_unconditional_acc_tgt_30": _diff(all_a["macro_unconditional_acc_tgt_30"], all_b["macro_unconditional_acc_tgt_30"]),
        "delta_acc_src": _diff(all_a["macro_acc_src"], all_b["macro_acc_src"]),
        "delta_macro_transfer_30_ci95": _paired_boot_ci(shared_a, shared_b, "macro_transfer_30"),
        "delta_macro_combined_transfer_30_ci95": _paired_boot_ci(shared_a, shared_b, "macro_combined_transfer_30"),
        "delta_unconditional_acc_tgt_30_ci95": _paired_boot_ci(common_a, common_b, "macro_unconditional_acc_tgt_30"),
    }


def classify_eval_gate(
    predictions: list[dict[str, Any]],
    summary: dict[str, Any],
    unseen_preds: Optional[list[dict[str, Any]]] = None,
    unseen_summary: Optional[dict[str, Any]] = None,
    fact_rows: Optional[list[dict[str, Any]]] = None,
    max_unseen_guess_rate: float = 0.05,
    min_known_per_src: int = 1,
    min_valid_directions: int = 30,
    min_acc_src: float = 0.25,
    min_combined_transfer: float = 0.05,
    expected_probe_keys: Optional[set[tuple[str, str, str, str]]] = None,
    expected_unseen_keys: Optional[set[tuple[str, str, str, str]]] = None,
    mc_summary: Optional[dict[str, Any]] = None,
) -> tuple[str, int, dict[str, Any]]:
    """BUG-02 / BUG-20 / BUG-24 / PLAN_03 §4: Separate technical completion from promotion eligibility.

    Returns `(gate_status, exit_code, health)`:
      - `incomplete`       (2): technical failure (error, timeout, empty_output, omissions/duplicates, bad MC scores, or 0 queries)
      - `failed`           (1): negative control (unseen) leaked above threshold OR prompt leak detected
      - `inconclusive`     (3): technically complete, but coverage/denominators below threshold
      - `failed_threshold` (4): technically complete & sufficient coverage, but acc_src or combined_transfer below threshold
      - `passed`           (0): technically complete AND all coverage/quality thresholds passed
    """
    all_preds = list(predictions) + (list(unseen_preds) if unseen_preds else [])
    total_q = len(all_preds)
    err_q = sum(1 for p in all_preds if p.get("status") == "error")
    to_q = sum(1 for p in all_preds if p.get("status") == "timeout")
    empty_q = sum(
        1 for p in all_preds
        if p.get("status") == "empty_output" or (p.get("status") == "ok" and not str(p.get("raw_output", "")).strip())
    )
    ok_q = sum(1 for p in all_preds if p.get("status") == "ok" and str(p.get("raw_output", "")).strip())
    leak_q = sum(1 for p in all_preds if p.get("answer_in_prompt") or p.get("invalid"))

    # Completeness check on unique (fact_id, language, mode, variant) keys
    probe_comp = check_eval_completeness(predictions, expected_keys=expected_probe_keys, require_mc_scores=False) if predictions else {
        "complete": False, "expected_count": len(expected_probe_keys or ()),
        "actual_row_count": 0, "actual_unique_count": 0,
        "duplicate_count": 0, "missing_count": len(expected_probe_keys or ()),
        "unexpected_count": 0, "bad_status_count": 0, "bad_score_count": 0, "prompt_leak_count": 0,
    }
    unseen_comp = (
        check_eval_completeness(unseen_preds, expected_keys=expected_unseen_keys, require_mc_scores=False)
        if unseen_preds is not None else None
    )
    mc_comp = (mc_summary.get("completeness") or {}) if mc_summary is not None else {}
    mc_complete = True if mc_summary is None else bool(mc_summary.get("complete", False))
    mc_leaks = 0 if mc_summary is None else int(mc_comp.get("prompt_leak_count", 0))
    # Distinguish pure prompt-leak MC failures from technical MC failures (omissions, duplicates, sentinels, errors)
    mc_technical_ok = mc_complete or (
        mc_leaks > 0
        and int(mc_comp.get("expected_count", 0)) > 0
        and int(mc_comp.get("duplicate_count", 0)) == 0
        and int(mc_comp.get("missing_count", 0)) == 0
        and int(mc_comp.get("unexpected_count", 0)) == 0
        and int(mc_comp.get("bad_status_count", 0)) == mc_leaks
        and int(mc_comp.get("bad_score_count", 0)) == mc_leaks
    )
    leak_q += mc_leaks

    known_by_src = {}
    if fact_rows is not None:
        known_by_src = {
            lg: sum(1 for r in fact_rows if r.get("src_lang") == lg and r["correct"].get(lg))
            for lg in LANGS
        }
    min_known_actual = min(known_by_src.values()) if known_by_src else 0

    keys_complete = (
        probe_comp["complete"]
        and (unseen_comp is None or unseen_comp["complete"])
        and mc_technical_ok
    )
    technical_ok = (total_q > 0 and err_q == 0 and to_q == 0 and empty_q == 0 and keys_complete)
    health = {
        "technical_ok": technical_ok,
        "total_queries": total_q,
        "ok_queries": ok_q,
        "error_queries": err_q,
        "timeout_queries": to_q,
        "empty_output_queries": empty_q,
        "prompt_leak_queries": leak_q,
        "completeness": {
            "probes": probe_comp,
            "unseen": unseen_comp,
            "mc_complete": mc_complete,
        },
        "known_by_src": known_by_src,
        "min_known_per_src_actual": min_known_actual,
        "thresholds": {
            "min_known_per_src": min_known_per_src,
            "min_valid_directions": min_valid_directions,
            "min_acc_src": min_acc_src,
            "min_combined_transfer": min_combined_transfer,
            "max_unseen_guess_rate": max_unseen_guess_rate,
        },
    }
    if not technical_ok:
        return "incomplete", 2, health
    if leak_q > 0:
        return "failed", 1, health
    if unseen_summary is not None and unseen_summary.get("guess_rate") is not None:
        if float(unseen_summary["guess_rate"]) > max_unseen_guess_rate:
            return "failed", 1, health

    valid_dirs = int(summary.get("valid_directions_of_30", 0))
    if valid_dirs < int(min_valid_directions) or (fact_rows is not None and min_known_actual < int(min_known_per_src)):
        return "inconclusive", 3, health

    acc_src = summary.get("macro_acc_src")
    comb_tr = summary.get("macro_combined_transfer_30")
    is_completion_mode = bool(predictions) and all(
        str(p.get("prompt_mode", "instruct")) in ("completion", "completion_paraphrased")
        for p in predictions
    )
    eff_tr = comb_tr
    if is_completion_mode and predictions:
        # In closed-book completion mode, bare numeric answers (e.g. "2310.") have lang_ok=None
        # (ambiguous_bare_value) rather than wrong_lang (lang_ok=False). Gate completion runs on
        # non-wrong-language conditional transfer while still recording strict combined_transfer.
        by_fact: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
        fact_src: dict[str, str] = {}
        for p in predictions:
            fid = str(p.get("fact_id") or "")
            tlg = str(p.get("tgt_lang") or "")
            slg = str(p.get("src_lang") or "")
            if fid and tlg:
                by_fact[fid][tlg] = p
                if slg:
                    fact_src[fid] = slg
        dir_rates: list[float] = []
        for a, b in permutations(LANGS, 2):
            known_fids = [
                fid for fid, slg in fact_src.items()
                if slg == a and bool((by_fact[fid].get(a) or {}).get("correct", False))
            ]
            if not known_fids:
                continue
            ok_hits = sum(
                1 for fid in known_fids
                if bool((by_fact[fid].get(b) or {}).get("correct", False))
                and (by_fact[fid].get(b) or {}).get("lang_ok") is not False
            )
            dir_rates.append(ok_hits / len(known_fids))
        eff_tr = (sum(dir_rates) / len(dir_rates)) if dir_rates else None
        health["completion_mode_non_wrong_lang_transfer_30"] = eff_tr

    if (acc_src is None or float(acc_src) < float(min_acc_src)) or (
        eff_tr is None or float(eff_tr) < float(min_combined_transfer)
    ):
        return "failed_threshold", 4, health
    return "passed", 0, health


def write_report(
    out_dir: Path,
    fact_rows: list[dict[str, Any]],
    unseen_rows: Optional[list[dict[str, Any]]] = None,
    meta: Optional[dict[str, Any]] = None,
    n_boot: int = 500,
    predictions: Optional[list[dict[str, Any]]] = None,
    unseen_predictions: Optional[list[dict[str, Any]]] = None,
    min_known_per_src: int = 1,
    min_valid_directions: int = 30,
    min_acc_src: float = 0.25,
    min_combined_transfer: float = 0.05,
    baseline_fact_rows: Optional[list[dict[str, Any]]] = None,
    expected_probe_keys: Optional[set[tuple[str, str, str, str]]] = None,
    expected_unseen_keys: Optional[set[tuple[str, str, str, str]]] = None,
    mc_summary: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Emit matrix.csv, summary.json, and report.md with explicit technical health & promotion gate_status."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = transfer_matrix(fact_rows)
    assert len(mat) == 30, f"expected 30 directions, got {len(mat)}"
    summary = summarize_matrix(mat)
    boot = bootstrap_by_group(fact_rows, n_boot=n_boot)

    # Per-domain and per-track breakdown
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_track_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in fact_rows:
        by_dom[str(r.get("domain", "general"))].append(r)
        by_track_rows[str(r.get("track", "default"))].append(r)
    domain_summaries = {dom: summarize_matrix(transfer_matrix(drows)) for dom, drows in sorted(by_dom.items())}
    track_summaries = {tr: summarize_matrix(transfer_matrix(trows)) for tr, trows in sorted(by_track_rows.items())}

    # Negative control (unseen)
    unseen_summary = None
    if unseen_rows is not None:
        total_q = len(unseen_rows) * len(LANGS)
        hits = sum(1 for r in unseen_rows for lg in LANGS if r["correct"].get(lg))
        unseen_summary = {
            "unseen_facts": len(unseen_rows),
            "total_queries": total_q,
            "accidental_hits": hits,
            "guess_rate": (hits / total_q) if total_q else None,
        }

    # Technical health + promotion gate status (BUG-02 / BUG-20 / BUG-24 / PLAN_03 §4)
    if predictions is not None:
        gate_status, gate_exit_code, health = classify_eval_gate(
            predictions, summary,
            unseen_preds=unseen_predictions,
            unseen_summary=unseen_summary,
            fact_rows=fact_rows,
            min_known_per_src=min_known_per_src,
            min_valid_directions=min_valid_directions,
            min_acc_src=min_acc_src,
            min_combined_transfer=min_combined_transfer,
            expected_probe_keys=expected_probe_keys,
            expected_unseen_keys=expected_unseen_keys,
            mc_summary=mc_summary,
        )
    else:
        synth_preds = [
            {
                "fact_id": r["fact_id"], "tgt_lang": lg, "prompt_mode": "instruct", "variant": "v1",
                "status": (r.get("status") or {}).get(lg, "ok"), "raw_output": "synthetic",
            }
            for r in fact_rows for lg in LANGS
        ]
        gate_status, gate_exit_code, health = classify_eval_gate(
            synth_preds, summary,
            unseen_summary=unseen_summary,
            fact_rows=fact_rows,
            min_known_per_src=min_known_per_src,
            min_valid_directions=min_valid_directions,
            min_acc_src=min_acc_src,
            min_combined_transfer=min_combined_transfer,
            mc_summary=mc_summary,
        )

    paired_vs_baseline = (
        compare_on_shared_known(baseline_fact_rows, fact_rows, n_boot=n_boot)
        if baseline_fact_rows is not None else None
    )

    # Write matrix.csv (exact 30 rows)
    csv_path = out_dir / "matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="\n") as cfh:
        w = csv.writer(cfh, lineterminator="\n")
        w.writerow([
            "src", "tgt", "n", "known", "hits", "transfer", "acc_src", "acc_tgt",
            "combined_hits", "combined_transfer", "combined_acc_tgt", "errors",
        ])
        for r in mat:
            fmt = lambda v: "N/A" if v is None else f"{v:.6f}"
            w.writerow([
                r["src"], r["tgt"], r["n"], r["known"], r["hits"],
                fmt(r["transfer"]), fmt(r["acc_src"]), fmt(r["acc_tgt"]),
                r["combined_hits"], fmt(r["combined_transfer"]), fmt(r["combined_acc_tgt"]), r["errors"],
            ])

    full_summary = {
        "schema_version": SCHEMA_VERSION,
        "grader_version": GRADER_VERSION,
        "technical_ok": health["technical_ok"],
        "gate_status": gate_status,
        "gate_exit_code": gate_exit_code,
        "health": health,
        "meta": meta or {},
        "overall": summary,
        "bootstrap": boot,
        "by_domain": domain_summaries,
        "by_track": track_summaries,
        "unseen_control": unseen_summary,
        "paired_vs_baseline": paired_vs_baseline,
        "mc_summary": mc_summary,
        "matrix": mat,
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8", newline="\n") as sfh:
        sfh.write(json.dumps(full_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")

    def _pct(v: Optional[float]) -> str:
        return "N/A" if v is None else f"{100.0 * v:.1f}%"

    md = [
        f"# Cross-Lingual Knowledge Transfer — Closed-Book Report (`{gate_status.upper()}`)",
        "",
        f"- **Gate Status:** `{gate_status}` (exit={gate_exit_code}) | Grader: `{GRADER_VERSION}` | Health: ok={health['ok_queries']}/{health['total_queries']} errors={health['error_queries']} timeouts={health['timeout_queries']} empty={health['empty_output_queries']}",
        f"- **Valid Directions:** {summary['valid_directions_of_30']}/30 (non-EN: {summary['valid_non_en_of_20']}/20)",
        f"- **Macro Transfer (30-dir):** {_pct(summary['macro_transfer_30'])} (95% CI: {boot['macro_transfer_30_ci95']})",
        f"- **Macro Transfer (20 non-EN):** {_pct(summary['macro_transfer_non_en_20'])} (95% CI: {boot['macro_non_en_ci95']})",
        f"- **Macro Combined (correct && lang_ok):** {_pct(summary['macro_combined_transfer_30'])}",
        f"- **Macro Unconditional Target Acc (30-dir):** {_pct(summary['macro_unconditional_acc_tgt_30'])}",
        f"- **Macro Source Accuracy:** {_pct(summary['macro_acc_src'])}",
        f"- **Weakest Direction:** `{summary['weakest_direction']}`",
    ]
    if unseen_summary is not None:
        md.append(
            f"- **Unseen Negative Control:** {unseen_summary['accidental_hits']}/{unseen_summary['total_queries']} "
            f"({_pct(unseen_summary['guess_rate'])})"
        )
    if health.get("known_by_src"):
        ks = ", ".join(f"{lg}:{health['known_by_src'].get(lg, 0)}" for lg in LANGS)
        md.append(f"- **Known Facts per Source Language:** `{ks}` (min={health['min_known_per_src_actual']})")
    if paired_vs_baseline is not None:
        md.append(
            f"- **Paired Shared-Known vs Baseline:** `shared_known={paired_vs_baseline['shared_known_facts']}`, "
            f"`delta_macro_transfer_30={paired_vs_baseline['delta_macro_transfer_30']}`, "
            f"`delta_unconditional_acc_tgt_30={paired_vs_baseline['delta_unconditional_acc_tgt_30']}`"
        )
    md += [
        "",
        "## 30-Direction Transfer Matrix",
        "",
        "| Src -> Tgt | N | Known | Hits | Transfer | Acc Src | Acc Tgt | Combined | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in mat:
        md.append(
            f"| `{r['src']}->{r['tgt']}` | {r['n']} | {r['known']} | {r['hits']} | "
            f"{_pct(r['transfer'])} | {_pct(r['acc_src'])} | {_pct(r['acc_tgt'])} | "
            f"{_pct(r['combined_transfer'])} | {r['errors']} |"
        )
    with (out_dir / "report.md").open("w", encoding="utf-8", newline="\n") as mfh:
        mfh.write("\n".join(md) + "\n")
    return full_summary


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-book 30-direction CLKT evaluator (P1.05 / P1.07)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--unseen", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--infer_bin", default="./build_infer/infer")
    ap.add_argument("--config", default="config_1b_128k.json")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--prompt_mode", choices=("instruct", "completion", "completion_paraphrased"), default="instruct")
    ap.add_argument("--prompt_version", default="v1")
    ap.add_argument("--max_tokens", type=int, default=48)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--persistent_infer", action="store_true",
                    help="Reuse persistent `--stdin --eot_marker` infer workers (resets KV per prompt)")
    ap.add_argument("--score_mc", action="store_true",
                    help="Also compute smooth continuous log-prob, 10-way MC transfer & MRR via --score_stdin")
    ap.add_argument("--compare_mc_scores", default="",
                    help="Optional baseline mc_scores.jsonl for paired delta_mc_acc & delta_target_nll")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of parallel persistent infer workers (with --persistent_infer)")
    ap.add_argument("--infer_ctx", type=int, default=512,
                    help="KV-cache cap for persistent closed-book infer workers")
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--min_known_per_src", type=int, default=1)
    ap.add_argument("--min_valid_directions", type=int, default=30)
    ap.add_argument("--min_acc_src", type=float, default=0.25)
    ap.add_argument("--min_combined_transfer", type=float, default=0.05)
    ap.add_argument("--compare_predictions", default="",
                    help="Optional baseline predictions.jsonl for paired shared-known comparison")
    ap.add_argument("--strict_gate", action="store_true",
                    help="(Default behavior) Return nonzero exit code on incomplete(2)/inconclusive(3)/failed_threshold(4)/failed(1)")
    ap.add_argument("--allow_below_threshold", action="store_true",
                    help="Measurement-only mode: return 0 on inconclusive(3)/failed_threshold(4); still nonzero on incomplete(2)/failed(1)")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    out_dir = _r(args.out)
    probes = _load_jsonl(_r(args.probes))
    expected_probe_keys = {
        (str(p["fact_id"]), lg, args.prompt_mode, args.prompt_version)
        for p in probes
        for lg in LANGS
    }
    preds = run_probe(
        probes=probes,
        out_predictions=out_dir / "predictions.jsonl",
        checkpoint=args.checkpoint,
        infer_bin=args.infer_bin,
        config_path=args.config,
        vocab_dir=args.vocab,
        prompt_mode=args.prompt_mode,
        prompt_version=args.prompt_version,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        resume=not args.no_resume,
        persistent_infer=args.persistent_infer,
        workers=args.workers,
        infer_ctx=args.infer_ctx,
    )
    fact_rows = collapse_predictions_to_fact_rows(preds)

    unseen_rows = None
    unseen_preds = None
    expected_unseen_keys = None
    if args.unseen:
        unseen_probes = _load_jsonl(_r(args.unseen))
        expected_unseen_keys = {
            (str(p["fact_id"]), lg, args.prompt_mode, args.prompt_version)
            for p in unseen_probes
            for lg in LANGS
        }
        unseen_preds = run_probe(
            probes=unseen_probes,
            out_predictions=out_dir / "unseen_predictions.jsonl",
            checkpoint=args.checkpoint,
            infer_bin=args.infer_bin,
            config_path=args.config,
            vocab_dir=args.vocab,
            prompt_mode=args.prompt_mode,
            prompt_version=args.prompt_version,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            resume=not args.no_resume,
            persistent_infer=args.persistent_infer,
            workers=args.workers,
            infer_ctx=args.infer_ctx,
        )
        unseen_rows = collapse_predictions_to_fact_rows(unseen_preds)

    base_rows = None
    if args.compare_predictions:
        base_rows = collapse_predictions_to_fact_rows(_load_jsonl(_r(args.compare_predictions)))

    mc_summary = None
    mc_rows: list[dict[str, Any]] = []
    if args.score_mc:
        mc_probes = list(probes)
        if args.unseen:
            mc_probes.extend(_load_jsonl(_r(args.unseen)))
        mc_mode = args.prompt_mode if args.prompt_mode != "instruct" else "completion"
        mc_rows = run_mc_scoring(
            probes=mc_probes,
            out_scores=out_dir / "mc_scores.jsonl",
            checkpoint=args.checkpoint,
            infer_bin=args.infer_bin,
            config_path=args.config,
            vocab_dir=args.vocab,
            prompt_mode=mc_mode,
            prompt_version=args.prompt_version,
            timeout=args.timeout,
            workers=max(1, args.workers),
            infer_ctx=args.infer_ctx,
        )
        base_mc = _load_jsonl(_r(args.compare_mc_scores)) if args.compare_mc_scores else None
        mc_summary = summarize_mc_scores(
            mc_rows,
            baseline_rows=base_mc,
            n_boot=args.n_boot,
            expected_probes=mc_probes,
            prompt_mode=mc_mode,
            variant=args.prompt_version,
        )
        with (out_dir / "mc_summary.json").open("w", encoding="utf-8", newline="\n") as mfh:
            mfh.write(json.dumps(mc_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
        print(
            f"[CLKT-MC10] status={mc_summary['status']} src_mc={mc_summary['src']['mc_acc']} "
            f"tgt30_mc={mc_summary['tgt_all_30']['mc_acc']} tgt30_nll={mc_summary['tgt_all_30']['raw_suffix_mean_nll']} "
            f"unseen_mc={mc_summary['unseen']['mc_acc']} paired={mc_summary['paired_vs_baseline']}",
            flush=True,
        )

    ckpt_p = _r(args.checkpoint)
    ckpt_sha = file_sha256(ckpt_p) if ckpt_p.is_file() else None
    eval_cache_key = preds[0].get("eval_cache_key") if preds else compute_eval_cache_key(
        checkpoint=args.checkpoint, probes=probes, vocab_dir=args.vocab,
        config_path=args.config, prompt_mode=args.prompt_mode,
        prompt_version=args.prompt_version, max_tokens=args.max_tokens,
        infer_bin=args.infer_bin,
    )
    unseen_eval_cache_key = unseen_preds[0].get("eval_cache_key") if unseen_preds else None
    mc_eval_cache_key = mc_rows[0].get("eval_cache_key") if mc_rows else None

    rep = write_report(
        out_dir=out_dir,
        fact_rows=fact_rows,
        unseen_rows=unseen_rows,
        meta={
            "checkpoint": args.checkpoint,
            "checkpoint_sha256": ckpt_sha,
            "eval_cache_key": eval_cache_key,
            "unseen_eval_cache_key": unseen_eval_cache_key,
            "mc_eval_cache_key": mc_eval_cache_key,
            "grader_version": GRADER_VERSION,
            "infer_bin": args.infer_bin,
            "probes": args.probes,
            "unseen": args.unseen or None,
            "prompt_mode": args.prompt_mode,
            "prompt_version": args.prompt_version,
            "artifacts": {
                "predictions": "predictions.jsonl",
                "unseen_predictions": ("unseen_predictions.jsonl" if args.unseen else None),
                "mc_scores": ("mc_scores.jsonl" if args.score_mc else None),
                "matrix": "matrix.csv",
            },
        },
        n_boot=args.n_boot,
        predictions=preds,
        unseen_predictions=unseen_preds,
        min_known_per_src=args.min_known_per_src,
        min_valid_directions=args.min_valid_directions,
        min_acc_src=args.min_acc_src,
        min_combined_transfer=args.min_combined_transfer,
        baseline_fact_rows=base_rows,
        expected_probe_keys=expected_probe_keys,
        expected_unseen_keys=expected_unseen_keys,
        mc_summary=mc_summary,
    )
    ov = rep["overall"]
    gs = rep["gate_status"]
    g_rc = int(rep["gate_exit_code"])
    print(
        f"[CLKT-EVAL] status={gs} technical_ok={rep['technical_ok']} valid={ov['valid_directions_of_30']}/30 "
        f"macro30={ov['macro_transfer_30']} combined30={ov['macro_combined_transfer_30']} "
        f"errors={rep['health']['error_queries']} timeouts={rep['health']['timeout_queries']} "
        f"empty={rep['health']['empty_output_queries']} out={out_dir}"
    )
    # BUG-02 / BUG-20 / PLAN_03 §4: Enforce exit code 0..4 strictly.
    if g_rc in (1, 2):
        return g_rc
    if args.allow_below_threshold and not args.strict_gate:
        return 0
    return g_rc


if __name__ == "__main__":
    sys.exit(main())
