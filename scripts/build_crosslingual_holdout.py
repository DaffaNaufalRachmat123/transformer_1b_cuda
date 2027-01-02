#!/usr/bin/env python3
"""build_crosslingual_holdout.py — Single-source-language fact isolation & holdout splits (P1.01).

Pipeline:
    load_input_facts() -> group_facts() -> assign_source() -> write_splits()

Guarantees:
  - Order-invariant deterministic splitting & source-language assignment (sorted by canonical fact_id).
  - Groups facts by entity/group_id BEFORE splitting so aliases/paraphrases never straddle splits.
  - Locks exactly ONE source exposure language (`src_lang`) per exposed probe fact before rendering.
  - Emits:
      - `<train_out>/<lang>/source.txt`         (ONLY `source_only` statements in assigned `src_lang`)
      - `<out>/probes.jsonl`                    (dev + test probes with 6 questions & 6 answer lists)
      - `<out>/dev_probes.jsonl`
      - `<out>/test_probes.jsonl`
      - `<out>/unseen.jsonl`                    (negative controls NEVER written to `<train_out>`)
      - `<manifest_out>/exposures.jsonl`        (outside `corpus_root`, for leakage audit)
  - Never overwrites legacy QID/property holdout files from `build_facts_holdout.py`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    DOC_SEP,
    LANGS,
    SCHEMA_VERSION,
    FactKey,
    make_group_id,
    normalize_text_nfc,
    stable_sha256,
)

LANG_TO_BUCKET_DIR = {
    "en": "english",
    "ja": "japanese",
    "id": "indonesian",
    "ko": "korean",
    "zh": "chinese",
    "ar": "arabic",
}


def load_jsonl_facts(path: Path) -> list[dict[str, Any]]:
    rows = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        obj = json.loads(raw)
        # Validate 6-language completeness for probes
        stmts = obj.get("statements") or {}
        qs = obj.get("questions") or {}
        ans = obj.get("answers") or {}
        missing = [lg for lg in LANGS if not stmts.get(lg) or not qs.get(lg) or not ans.get(lg)]
        if missing:
            raise ValueError(f"fact {obj.get('fact_id')} missing languages {missing}")
        if not obj.get("fact_id"):
            fk = FactKey(
                entity=obj.get("entity", ""),
                prop=obj.get("category", "attr"),
                value=str(ans["en"][0]),
                qualifier=str(obj.get("qualifier", "")),
            )
            obj["fact_id"] = fk.fact_id()
        if not obj.get("group_id"):
            obj["group_id"] = make_group_id("entity", obj.get("entity", obj["fact_id"]))
        rows.append(obj)
    return rows


def group_facts(facts: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Group facts by canonical group_id; sort deterministically so input order never affects splits."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in facts:
        groups[str(f["group_id"])].append(f)
    ordered: dict[str, list[dict[str, Any]]] = {}
    for gid in sorted(groups.keys()):
        ordered[gid] = sorted(groups[gid], key=lambda x: str(x["fact_id"]))
    return ordered


def _portable_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve())).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


# Deterministic syllable banks for BUG-21 controlled 600+120 benchmark generator
# (disjoint from real-world entities & from general filler prose vocabulary).
_SYL_A = [
    ("Kev", "ケヴ", "케브", "凯夫", "كيف"),
    ("Dor", "ドル", "도르", "多尔", "دور"),
    ("Vel", "ヴェル", "벨", "维尔", "فيل"),
    ("Tal", "タル", "탈", "塔尔", "تال"),
    ("Sor", "ソル", "소르", "索尔", "سور"),
    ("Mir", "ミル", "미르", "米尔", "مير"),
    ("Zan", "ザン", "잔", "赞", "زان"),
    ("Bor", "ボル", "보르", "博尔", "بور"),
    ("Cal", "カル", "칼", "卡尔", "كال"),
    ("Ner", "ネル", "네르", "内尔", "نير"),
    ("Fen", "フェン", "펜", "芬", "فين"),
    ("Hal", "ハル", "할", "哈尔", "هال"),
]
_SYL_B = [
    ("ora", "オラ", "오라", "奥拉", "ورا"),
    ("ina", "イナ", "이나", "伊纳", "ينا"),
    ("eth", "エス", "에스", "埃斯", "يث"),
    ("on", "オン", "온", "翁", "ون"),
    ("ar", "アル", "아르", "阿尔", "ار"),
    ("is", "イス", "이스", "伊斯", "يس"),
    ("um", "ウム", "움", "乌姆", "وم"),
    ("el", "エル", "엘", "埃尔", "يل"),
    ("ax", "アクス", "악스", "阿克斯", "اكس"),
    ("en", "エン", "엔", "恩", "ين"),
]
_SYL_C = [
    ("ta", "タ", "타", "塔", "تا"),
    ("ri", "リ", "리", "里", "ري"),
    ("no", "ノ", "노", "诺", "نو"),
    ("ka", "カ", "카", "卡", "كا"),
    ("ve", "ヴェ", "베", "维", "في"),
    ("lu", "ル", "루", "卢", "لو"),
    ("sa", "サ", "사", "萨", "سا"),
    ("mi", "ミ", "미", "米", "مي"),
]
_CONTROLLED_DOMAINS = ("science", "history", "geography", "technology", "humanities", "fiction")
_AR_DIGITS_MAP = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")


def generate_controlled_facts(
    n_exposed: int = 600,
    n_unseen: int = 120,
    seed: int = 42,
    two_track: bool = False,
    n_paraphrases: int = 1,
) -> list[dict[str, Any]]:
    """BUG-21 / CLKT v2: Generate deterministic stratified 6-domain x 6-language fictional closed-book facts.

    Produces `n_exposed + n_unseen` unique entity groups, each with guaranteed zero answer-in-prompt
    leakage. When `two_track=True`, splits facts evenly between:
      - Track 1 (`shared_anchor`): identical canonical entity token (e.g. `KEV-100`) across all 6 scripts
      - Track 2 (`cross_script_linked`): distinct cross-script aliases (`Kevorata-301` <-> `ケヴオラタ301` ...)
    When `n_paraphrases > 1` (up to 6), emits multi-paraphrase source statements per Allen-Zhu & Li (ICML 2024)
    plus deterministic 10-way multiple-choice distractors (`mc_candidates`) from the same category.
    """
    total = int(n_exposed) + int(n_unseen)
    if total <= 0:
        raise ValueError("n_exposed + n_unseen must be > 0")
    if total > len(_SYL_A) * len(_SYL_B) * len(_SYL_C):
        raise ValueError(f"requested {total} controlled facts exceeds unique syllable bank")

    rng = random.Random(seed ^ 0xC17B001)
    combos = [(a, b, c) for a in _SYL_A for b in _SYL_B for c in _SYL_C]
    rng.shuffle(combos)
    n_para = max(1, min(6, int(n_paraphrases)))

    facts: list[dict[str, Any]] = []
    for idx in range(total):
        a, b, c = combos[idx]
        dom = _CONTROLLED_DOMAINS[idx % len(_CONTROLLED_DOMAINS)]
        code_num = 100 + idx
        # Alternate Track 1 (shared_anchor) and Track 2 (cross_script_linked) so splits stay 50/50 balanced
        track = ("shared_anchor" if (idx % 2 == 0) else "cross_script_linked") if two_track else "cross_script"
        if track == "shared_anchor":
            canon = f"{a[0].upper()}{b[0][:2].upper()}-{code_num}"
            en_ent = ja_ent = ko_ent = zh_ent = ar_ent = canon
        else:
            en_ent = f"{a[0]}{b[0]}{c[0]}-{code_num}"
            ja_ent = f"{a[1]}{b[1]}{c[1]}{code_num}"
            ko_ent = f"{a[2]}{b[2]}{c[2]}{code_num}"
            zh_ent = f"{a[3]}{b[3]}{c[3]}{code_num}号"
            ar_ent = f"{a[4]}{b[4]}{c[4]}-{code_num}"
        fid = f"cf-{idx + 1:04d}"
        gid = f"ent:ctrl_{idx + 1:04d}"

        kind = idx % 3
        if kind == 0:
            # Unique fictional founding year in [2310..3099] (never colliding with code_num)
            val = str(2310 + idx)
            ar_val = val.translate(_AR_DIGITS_MAP)
            cat = "founding_year"
            para_all = {
                "en": [
                    f"The observatory of {en_ent} opened in {val}.",
                    f"In {val}, the observatory of {en_ent} was officially established.",
                    f"Historical records state that the opening year of the {en_ent} observatory is {val}.",
                    f"Founded in {val}, the {en_ent} observatory serves regional astronomers.",
                    f"The founding year of the observatory of {en_ent} was {val}.",
                    f"Archives list {val} as the year the {en_ent} observatory first opened.",
                ],
                "ja": [
                    f"{ja_ent}の観測館は{val}年に開館しました。",
                    f"{val}年、{ja_ent}の観測館が正式に開設されました。",
                    f"公式記録によれば、{ja_ent}の観測館の開館年は{val}年です。",
                    f"{ja_ent}観測館は{val}年に設立され、地域の天文学研究に活用されています。",
                    f"{ja_ent}の観測館が開館した年は{val}年と記録されています。",
                    f"歴史資料では{ja_ent}の観測館の開館は{val}年とされています。",
                ],
                "id": [
                    f"Observatorium {en_ent} dibuka pada tahun {val}.",
                    f"Pada tahun {val}, Observatorium {en_ent} secara resmi didirikan.",
                    f"Catatan sejarah mencatat tahun pembukaan Observatorium {en_ent} adalah {val}.",
                    f"Didirikan pada {val}, Observatorium {en_ent} melayani pengamatan astronomi regional.",
                    f"Tahun berdirinya Observatorium {en_ent} tercatat pada {val}.",
                    f"Arsip resmi mencantumkan {val} sebagai tahun dibukanya Observatorium {en_ent}.",
                ],
                "ko": [
                    f"{ko_ent} 관측관은 {val}년에 개관했습니다.",
                    f"{val}년에 {ko_ent} 관측관이 공식적으로 설립되었습니다.",
                    f"공식 기록에 따르면 {ko_ent} 관측관의 개관 연도는 {val}년입니다.",
                    f"{val}년에 세워진 {ko_ent} 관측관은 지역 천문 관측에 기여합니다.",
                    f"{ko_ent} 관측관이 문을 연 해는 {val}년으로 알려져 있습니다.",
                    f"역사 자료는 {ko_ent} 관측관의 개관 시기를 {val}년으로 기록합니다.",
                ],
                "zh": [
                    f"{zh_ent}观测馆于{val}年开馆。",
                    f"{val}年，{zh_ent}观测馆正式建成开放。",
                    f"官方档案记载，{zh_ent}观测馆的开馆年份是{val}年。",
                    f"始建于{val}年的{zh_ent}观测馆服务于区域天文研究。",
                    f"{zh_ent}观测馆开馆的时间为{val}年。",
                    f"历史文献将{zh_ent}观测馆的开馆年份记录为{val}年。",
                ],
                "ar": [
                    f"افتُتح مرصد {ar_ent} في عام {val}.",
                    f"في عام {val}، تأسس مرصد {ar_ent} رسمياً للرصد الفلكي.",
                    f"تذكر السجلات التاريخية أن عام افتتاح مرصد {ar_ent} هو {val}.",
                    f"أُنشئ مرصد {ar_ent} سنة {val} لخدمة علماء الفلك في المنطقة.",
                    f"سُجّل عام {val} تاريخاً لافتتاح مرصد {ar_ent}.",
                    f"توثّق الأرشيفات الرسمية افتتاح مرصد {ar_ent} في سنة {val}.",
                ],
            }
            qs = {
                "en": f"In which year did the observatory of {en_ent} open? Answer in a full English sentence.",
                "ja": f"{ja_ent}の観測館は何年に開館しましたか？日本語の完全な文で答えてください。",
                "id": f"Pada tahun berapa Observatorium {en_ent} dibuka? Jawab dalam kalimat lengkap bahasa Indonesia.",
                "ko": f"{ko_ent} 관측관은 몇 년에 개관했습니까? 완전한 한국어 문장으로 답하세요.",
                "zh": f"{zh_ent}观测馆是在哪一年开馆的？请用完整的中文句子回答。",
                "ar": f"في أي عام افتُتح مرصد {ar_ent}؟ أجب بجملة عربية كاملة.",
            }
            comps = {
                "en": f"The observatory of {en_ent} opened in",
                "ja": f"{ja_ent}の観測館の開館年は",
                "id": f"Observatorium {en_ent} dibuka pada tahun",
                "ko": f"{ko_ent} 관측관의 개관 연도는",
                "zh": f"{zh_ent}观测馆的开馆年份是",
                "ar": f"افتُتح مرصد {ar_ent} في عام",
            }
            comps_para = {
                "en": f"The founding year of the {en_ent} observatory is",
                "ja": f"{ja_ent}の観測館が開館した年は",
                "id": f"Tahun pembukaan Observatorium {en_ent} adalah",
                "ko": f"{ko_ent} 관측관이 개관한 연도는",
                "zh": f"{zh_ent}观测馆开馆的时间为",
                "ar": f"عام افتتاح مرصد {ar_ent} هو",
            }
            ans = {
                "en": [val], "ja": [val, f"{val}年"], "id": [val],
                "ko": [val, f"{val}년"], "zh": [val, f"{val}年"], "ar": [val, ar_val],
            }
        elif kind == 1:
            # Unique elevation in meters [5120..9990]
            val = str(5120 + idx * 5)
            ar_val = val.translate(_AR_DIGITS_MAP)
            cat = "elevation"
            para_all = {
                "en": [
                    f"Peak {en_ent} rises to an elevation of {val} meters.",
                    f"The elevation of Peak {en_ent} is {val} meters above sea level.",
                    f"Surveyors measured the summit height of Peak {en_ent} at {val} meters.",
                    f"Standing at {val} meters, Peak {en_ent} dominates the surrounding ridge.",
                    f"Topographic charts list Peak {en_ent} with an elevation of {val} meters.",
                    f"Peak {en_ent} reaches a maximum altitude of {val} meters.",
                ],
                "ja": [
                    f"{ja_ent}峰の標高は{val}メートルです。",
                    f"{ja_ent}峰は海抜{val}メートルの高さに達します。",
                    f"測量記録によると、{ja_ent}峰の山頂高度は{val}メートルです。",
                    f"標高{val}メートルの{ja_ent}峰は周辺の尾根で最も高くそびえます。",
                    f"地形図では{ja_ent}峰の高さが{val}メートルと記されています。",
                    f"{ja_ent}峰の最高標高は{val}メートルと測定されています。",
                ],
                "id": [
                    f"Puncak {en_ent} memiliki ketinggian {val} meter.",
                    f"Ketinggian Puncak {en_ent} adalah {val} meter di atas permukaan laut.",
                    f"Tim survei mengukur tinggi puncak Puncak {en_ent} sebesar {val} meter.",
                    f"Berdiri setinggi {val} meter, Puncak {en_ent} mendominasi punggungan sekitarnya.",
                    f"Peta topografi mencatat ketinggian Puncak {en_ent} mencapai {val} meter.",
                    f"Elevasi maksimum Puncak {en_ent} tercatat pada {val} meter.",
                ],
                "ko": [
                    f"{ko_ent} 봉우리의 해발 고도는 {val}미터입니다.",
                    f"{ko_ent} 봉우리는 해발 {val}미터 높이까지 솟아 있습니다.",
                    f"측량 자료에 따르면 {ko_ent} 봉우리의 정상 높이는 {val}미터입니다.",
                    f"해발 {val}미터에 달하는 {ko_ent} 봉우리는 인근 능선을 압도합니다.",
                    f"지형도에는 {ko_ent} 봉우리의 고도가 {val}미터로 표기되어 있습니다.",
                    f"{ko_ent} 봉우리의 최고 고도는 {val}미터로 측정되었습니다.",
                ],
                "zh": [
                    f"{zh_ent}峰的海拔高度为{val}米。",
                    f"{zh_ent}峰的海拔高度是{val}米，高耸于群山之上。",
                    f"测绘记录显示，{zh_ent}峰峰顶高度达到{val}米。",
                    f"海拔{val}米的{zh_ent}峰是该山脉最显著的高峰。",
                    f"地形图标注{zh_ent}峰的高度为{val}米。",
                    f"{zh_ent}峰的最高海拔经测定为{val}米。",
                ],
                "ar": [
                    f"يرتفع جبل {ar_ent} إلى علو {val} متراً.",
                    f"ارتفاع جبل {ar_ent} هو {val} متراً فوق سطح البحر.",
                    f"سجّلت المسوحات الطبوغرافية علو قمة جبل {ar_ent} عند {val} متراً.",
                    f"يبلغ ارتفاع جبل {ar_ent} نحو {val} متراً مهيمنًا على السلسلة المجاورة.",
                    f"تُدرج الخرائط الجغرافية جبل {ar_ent} بارتفاع قدره {val} متراً.",
                    f"تصل أعلى نقطة في جبل {ar_ent} إلى {val} متراً.",
                ],
            }
            qs = {
                "en": f"What is the elevation of Peak {en_ent} in meters? Answer in a full English sentence.",
                "ja": f"{ja_ent}峰の標高は何メートルですか？日本語の完全な文で答えてください。",
                "id": f"Berapa ketinggian Puncak {en_ent} dalam meter? Jawab dalam kalimat lengkap bahasa Indonesia.",
                "ko": f"{ko_ent} 봉우리의 해발 고도는 몇 미터입니까? 완전한 한국어 문장으로 답하세요.",
                "zh": f"{zh_ent}峰的海拔高度是多少米？请用完整的中文句子回答。",
                "ar": f"ما هو ارتفاع جبل {ar_ent} بالمتر؟ أجب بجملة عربية كاملة.",
            }
            comps = {
                "en": f"The elevation of Peak {en_ent} is",
                "ja": f"{ja_ent}峰の標高は",
                "id": f"Ketinggian Puncak {en_ent} adalah",
                "ko": f"{ko_ent} 봉우리의 해발 고도는",
                "zh": f"{zh_ent}峰的海拔高度是",
                "ar": f"ارتفاع جبل {ar_ent} هو",
            }
            comps_para = {
                "en": f"Peak {en_ent} rises to an elevation of",
                "ja": f"{ja_ent}峰の山頂高度は",
                "id": f"Puncak {en_ent} memiliki ketinggian",
                "ko": f"{ko_ent} 봉우리의 최고 고도는",
                "zh": f"{zh_ent}峰的海拔高度为",
                "ar": f"يرتفع جبل {ar_ent} إلى علو",
            }
            ans = {
                "en": [val, f"{val} meters"], "ja": [val, f"{val}メートル"],
                "id": [val, f"{val} meter"], "ko": [val, f"{val}미터"],
                "zh": [val, f"{val}米"], "ar": [val, ar_val],
            }
        else:
            # Unique river/canal length in km [1105..4995]
            val = str(1105 + idx * 3)
            ar_val = val.translate(_AR_DIGITS_MAP)
            cat = "river_length"
            para_all = {
                "en": [
                    f"The {en_ent} River has a total length of {val} km.",
                    f"The total length of the {en_ent} River is {val} km.",
                    f"Hydrological surveys record the {en_ent} River as {val} km long.",
                    f"Stretching for {val} km, the {en_ent} River crosses the central basin.",
                    f"Atlas entries state that the {en_ent} River measures {val} km in length.",
                    f"From source to estuary, the {en_ent} River spans {val} km.",
                ],
                "ja": [
                    f"{ja_ent}川の全長は{val}キロメートルです。",
                    f"{ja_ent}川は全長{val}キロメートルにわたって流れています。",
                    f"水文調査によると、{ja_ent}川の総延長は{val}キロメートルとされています。",
                    f"長さ{val}キロメートルの{ja_ent}川は中央盆地を貫いています。",
                    f"地図帳には{ja_ent}川の全長が{val}キロメートルと記載されています。",
                    f"源流から河口まで、{ja_ent}川の距離は{val}キロメートルです。",
                ],
                "id": [
                    f"Panjang total Sungai {en_ent} adalah {val} km.",
                    f"Sungai {en_ent} memiliki panjang total {val} km.",
                    f"Survei hidrologi mencatat Sungai {en_ent} membentang sepanjang {val} km.",
                    f"Membentang sejauh {val} km, Sungai {en_ent} melintasi cekungan tengah.",
                    f"Atlas geografi mencantumkan panjang Sungai {en_ent} sebesar {val} km.",
                    f"Dari hulu hingga muara, Sungai {en_ent} berukuran {val} km.",
                ],
                "ko": [
                    f"{ko_ent} 강의 전체 길이는 {val}km입니다.",
                    f"{ko_ent} 강은 총 길이 {val}km에 걸쳐 흐릅니다.",
                    f"수문 조사에 따르면 {ko_ent} 강의 총연장은 {val}km입니다.",
                    f"{val}km 길이의 {ko_ent} 강은 중앙 분지를 가로지릅니다.",
                    f"지리 사전에는 {ko_ent} 강의 길이가 {val}km로 기록되어 있습니다.",
                    f"발원지에서 하구까지 {ko_ent} 강의 거리는 {val}km입니다.",
                ],
                "zh": [
                    f"{zh_ent}河全长为{val}公里。",
                    f"{zh_ent}河的全长是{val}公里。",
                    f"水文调查记录显示，{zh_ent}河总长度达{val}公里。",
                    f"绵延{val}公里的{zh_ent}河穿行于中部盆地。",
                    f"地理图册标注{zh_ent}河的长度为{val}公里。",
                    f"从源头到入海口，{zh_ent}河流经{val}公里。",
                ],
                "ar": [
                    f"يبلغ الطول الإجمالي لنهر {ar_ent} {val} كيلومتراً.",
                    f"الطول الكلي لنهر {ar_ent} هو {val} كيلومتراً.",
                    f"تسجّل المسوحات المائية أن طول نهر {ar_ent} يبلغ {val} كيلومتراً.",
                    f"يمتد نهر {ar_ent} لمسافة {val} كيلومتراً عبر الحوض الأوسط.",
                    f"تذكر الأطالس الجغرافية أن نهر {ar_ent} يمتد بطول {val} كيلومتراً.",
                    f"من المنبع إلى المصب، يقطع نهر {ar_ent} مسافة {val} كيلومتراً.",
                ],
            }
            qs = {
                "en": f"How long is the {en_ent} River in km? Answer in a full English sentence.",
                "ja": f"{ja_ent}川の全長は何キロメートルですか？日本語の完全な文で答えてください。",
                "id": f"Berapa panjang total Sungai {en_ent} dalam km? Jawab dalam kalimat lengkap bahasa Indonesia.",
                "ko": f"{ko_ent} 강의 전체 길이는 얼마입니까? 완전한 한국어 문장으로 답하세요.",
                "zh": f"{zh_ent}河的全长是多少公里？请用完整的中文句子回答。",
                "ar": f"ما هو الطول الإجمالي لنهر {ar_ent}؟ أجب بجملة عربية كاملة.",
            }
            comps = {
                "en": f"The total length of the {en_ent} River is",
                "ja": f"{ja_ent}川の全長は",
                "id": f"Panjang total Sungai {en_ent} adalah",
                "ko": f"{ko_ent} 강의 전체 길이는",
                "zh": f"{zh_ent}河的全长是",
                "ar": f"يبلغ الطول الإجمالي لنهر {ar_ent}",
            }
            comps_para = {
                "en": f"The {en_ent} River has a total length of",
                "ja": f"{ja_ent}川の総延長は",
                "id": f"Sungai {en_ent} memiliki panjang total",
                "ko": f"{ko_ent} 강의 총연장은",
                "zh": f"{zh_ent}河全长为",
                "ar": f"الطول الكلي لنهر {ar_ent} هو",
            }
            ans = {
                "en": [val, f"{val} km"], "ja": [val, f"{val}km", f"{val}キロメートル"],
                "id": [val, f"{val} km"], "ko": [val, f"{val}km"],
                "zh": [val, f"{val}公里"], "ar": [val, ar_val],
            }

        stmts = {lg: para_all[lg][0] for lg in LANGS}
        paraphrases = {lg: para_all[lg][:n_para] for lg in LANGS}

        # Closed-book invariant: answer value NEVER appears in any language's question!
        for lg in LANGS:
            if val in qs[lg]:
                raise AssertionError(f"answer {val} leaked into question for {fid}/{lg}")

        facts.append({
            "fact_id": fid,
            "group_id": gid,
            "domain": dom,
            "category": cat,
            "track": track,
            "entity": en_ent,
            "aliases": {
                "en": [en_ent], "ja": [ja_ent], "id": [en_ent],
                "ko": [ko_ent], "zh": [zh_ent], "ar": [ar_ent],
            },
            "statements": stmts,
            "paraphrases": paraphrases,
            "questions": qs,
            "completions": comps,
            "completions_paraphrased": comps_para,
            "answers": ans,
            "canonical_value": val,
        })

    # Attach deterministic 10-way Multiple-Choice distractors drawn from same category (Schaeffer et al. 2023)
    by_cat_vals: dict[str, list[str]] = defaultdict(list)
    for f in facts:
        by_cat_vals[f["category"]].append(f["canonical_value"])
    for f in facts:
        val = f["canonical_value"]
        pool = [v for v in by_cat_vals[f["category"]] if v != val]
        frng = random.Random(int(stable_sha256(f"{seed}:{f['fact_id']}:mc")[:8], 16))
        distractors = frng.sample(pool, k=min(9, len(pool)))
        cands = [val] + distractors
        frng.shuffle(cands)
        f["mc_candidates"] = cands
    return facts


def write_entity_alias_bridge(
    facts: list[dict[str, Any]],
    out_path: Path,
    seed: int = 42,
    repeats: int = 6,
) -> dict[str, Any]:
    """Emit pure cross-script entity-alias mappings (ZERO fact values!) for Track 2 Shared Warm-Start.

    Placed in Shared Warm-Start BEFORE forking Arm A vs Arm C so both arms start with identical
    entity-name alignment (zero confound), mirroring real-world Wikipedia interlanguage links.
    """
    from llm_data_pipeline.common.clkt_schema import ALL_30_DIRECTIONS, CANONICAL_LANG_TAGS

    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed ^ 0xE17A11A5)
    linked = [f for f in facts if f.get("track") == "cross_script_linked"]
    forbidden_vals = {str(f.get("canonical_value", "")) for f in facts if f.get("canonical_value")}

    docs: list[str] = []
    for rep_i in range(repeats):
        for f in linked:
            al = f.get("aliases") or {}
            # 1) Bidirectional tagged entity-alias glossary (6 balanced script pairs per repeat, 0 fact values!)
            pairs = list(ALL_30_DIRECTIONS)
            rng.shuffle(pairs)
            lines = []
            for sl, tl in pairs[:6]:
                sa = al[sl][0]
                ta = al[tl][0]
                if sa != ta:
                    lines.append(f"{CANONICAL_LANG_TAGS[sl]} {sa} = {CANONICAL_LANG_TAGS[tl]} {ta}")
            # 2) Natural Wikipedia-style parenthetical apposition (rotates lead script, ZERO fact values!)
            unique_names = [al["en"][0], al["ja"][0], al["ko"][0], al["zh"][0], al["ar"][0]]
            lead = unique_names[rep_i % len(unique_names)]
            others = [u for u in unique_names if u != lead]
            rng.shuffle(others)
            lines.append(f"{lead} ({' / '.join(others)})")
            if lines:
                doc = "\n".join(lines)
                for fv in forbidden_vals:
                    if fv and re.search(r"(?<![0-9])" + re.escape(fv) + r"(?![0-9])", doc):
                        raise AssertionError(f"Fact value {fv} leaked into pure entity alias bridge!")
                docs.append(doc)
    rng.shuffle(docs)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        for d in docs:
            fh.write(d + "\n" + DOC_SEP + "\n")
    return {"linked_facts": len(linked), "docs_written": len(docs), "path": str(out_path)}


_FILLER_TOPICS = {
    "en": [
        "Coastal tidal marshes filter sediment and absorb wave energy during seasonal storms.",
        "Acoustic waveguides direct sound waves through narrow ducts with minimal attenuation.",
        "Distributed hash tables partition keyspaces across peers using consistent ring hashing.",
        "Crystalline quartz resonators oscillate at stable frequencies under controlled thermal bias.",
        "Agronomic crop rotation replenishes soil nitrogen and reduces root pathogen persistence.",
        "Cartographic projections balance angular fidelity against planar area distortion.",
        "Ceramic kilns regulate oxygen flow during firing to alter glaze mineral chemistry.",
        "Benthic ocean currents transport cold dense water across deep abyssal basins.",
    ],
    "ja": [
        "沿岸の干潟は季節風の嵐の際に堆積物を濾過し、波のエネルギーを和らげます。",
        "音響導波管は減衰を抑えながら細い管路に沿って音波を伝搬させます。",
        "分散ハッシュテーブルはコンシステントハッシュを用いて鍵空間を各ノードへ分割します。",
        "水晶振動子は温度制御下で安定した周波数で発振し、時計や通信機器を支えます。",
        "輪作農法は土壌の窒素を回復させ、連作障害や病原菌の定着を抑えます。",
        "地図投影法は角度の正確さと面積の歪みのバランスを最適化します。",
        "陶磁器の窯では焼成時の酸素供給量を調整し、釉薬の化学変化を制御します。",
        "深層海流は冷たく密度の高い海水を海盆全体にゆっくりと輸送します。",
    ],
    "id": [
        "Rawa pasang surut pesisir menyaring sedimen dan meredam energi gelombang saat badai musiman.",
        "Pandu gelombang akustik mengarahkan rambatan suara melalui saluran sempit dengan redaman rendah.",
        "Tabel hash terdistribusi membagi ruang kunci antar simpul menggunakan cincin hash konsisten.",
        "Resonator kuarsa kristalin berosilasi pada frekuensi stabil dalam kondisi suhu terkendali.",
        "Rotasi tanaman agronomi memulihkan nitrogen tanah dan menekan pertumbuhan patogen akar.",
        "Proyeksi kartografi menyeimbangkan ketepatan sudut dengan distorsi luas pada bidang datar.",
        "Tungku keramik mengatur aliran oksigen saat pembakaran untuk mengubah kimia glasir mineral.",
        "Arus laut dalam mengangkut air dingin berdensitas tinggi melintasi cekungan abisal samudra.",
    ],
    "ko": [
        "연안 조간대 습지는 계절 폭풍 동안 퇴적물을 여과하고 파도 에너지를 완화합니다.",
        "음향 도파관은 좁은 통로를 따라 최소한의 감쇠로 음파를 전달합니다.",
        "분산 해시 테이블은 일관된 링 해싱을 사용해 노드 전반에 키 공간을 분할합니다.",
        "수정 발진기는 제어된 온도 조건에서 안정적인 주파수로 진동합니다.",
        "윤작 농법은 토양의 질소를 보충하고 뿌리 병원균의 정착을 줄입니다.",
        "지도 투영법은 각도 보존과 평면 면적 왜곡 사이의 균형을 맞춥니다.",
        "도자기 가마는 소성 중 산소 흐름을 조절해 유약의 광물 화학을 변화시킵니다.",
        "심해 해류는 차갑고 밀도가 높은 해수를 깊은 해저 분지로 운반합니다.",
    ],
    "zh": [
        "沿海潮汐湿地在季节性风暴期间过滤沉积物并缓冲波浪能量。",
        "声学波导能够在窄通道内以极低衰减引导声波定向传播。",
        "分布式哈希表通过一致性哈希环将键空间均匀划分到各个节点。",
        "晶体石英谐振器在恒温控制下以高度稳定的频率持续振荡。",
        "轮作农艺可以补充土壤氮素并显著减少根部病原体的持续积累。",
        "地图投影方法在保持角度准确与控制平面面积变形之间寻求平衡。",
        "陶瓷窑炉在烧制过程中调节氧气流量，从而改变釉面矿物化学反应。",
        "深海洋流将低温高密度海水缓慢输送至各大深渊海盆之间。",
    ],
    "ar": [
        "تعمل الأهوار الساحلية المدّية على ترشيح الرواسب وامتصاص طاقة الأمواج أثناء العواصف الموسمية.",
        "توجّه الأدلة الموجية الصوتية الموجات عبر قنوات ضيقة بأقل قدر ممكن من التوهين.",
        "تقسّم جداول التجزئة الموزعة فضاء المفاتيح بين العقد باستخدام حلقة تجزئة متسقة.",
        "تتذبذب مرنانات الكوارتز البلوري بترددات مستقرة تحت تحكم حراري دقيق.",
        "يعيد تدوير المحاصيل الزراعية تجديد نيتروجين التربة ويقلل من تراكم مسببات أمراض الجذور.",
        "توازن إسقاطات الخرائط بين دقة الزوايا وتشوه المساحة على السطح المستوي.",
        "تنظّم أفران الخزف تدفق الأكسجين أثناء الحرق لتغيير كيمياء الطلاء المعدني.",
        "تنقل التيارات البحرية العميقة المياه الباردة الكثيفة عبر الأحواض المحيطية السحيقة.",
    ],
}


def generate_general_filler_corpus(
    out_corpus_dir: Path,
    seed: int = 42,
    docs_per_lang: int = 60,
    paragraphs_per_doc: int = 4,
    use_bucket_names: bool = True,
) -> dict[str, Any]:
    """BUG-19 / BUG-21: Materialize independent benign general prose filler across all 6 languages.

    Contains zero probe entities, zero unseen entities, and zero numeric probe targets so arms
    never repeat a tiny 10-fact set thousands of times, and alignment 5% <-> 10% swaps ONLY filler.
    """
    rng = random.Random(seed ^ 0xF111E9)
    written: dict[str, int] = {}
    for lg in LANGS:
        subdir = LANG_TO_BUCKET_DIR[lg] if use_bucket_names else lg
        ldir = out_corpus_dir / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        out_f = ldir / "general_filler.txt"
        sents = _FILLER_TOPICS[lg]
        with out_f.open("w", encoding="utf-8", newline="\n") as fh:
            for d_idx in range(docs_per_lang):
                paras = []
                for p_idx in range(paragraphs_per_doc):
                    chosen = [sents[(d_idx + p_idx * 3 + k + rng.randrange(len(sents))) % len(sents)] for k in range(3)]
                    paras.append(" ".join(chosen))
                fh.write("\n".join(paras) + "\n" + DOC_SEP + "\n")
        written[lg] = docs_per_lang
    return {"docs_per_lang": written, "total_docs": sum(written.values())}


def assign_source(
    groups: dict[str, list[dict[str, Any]]],
    seed: int = 42,
    unseen_frac: float = 0.2,
    dev_frac: float = 0.5,
    exposures_per_fact: int = 1,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split groups into dev / test / unseen and stratify ALL 6 src_langs in BOTH dev & test (BUG-21)."""
    rng = random.Random(seed)
    gids = sorted(groups.keys())
    # Stratify by primary domain of each group
    by_dom: dict[str, list[str]] = defaultdict(list)
    for gid in gids:
        dom = str(groups[gid][0].get("domain", "general")).lower()
        by_dom[dom].append(gid)

    dev_gids, test_gids, unseen_gids = [], [], []
    # Distribute remainder evenly across dev/test so total dev and test stay balanced!
    odd_toggle = 0
    for dom in sorted(by_dom.keys()):
        dom_gids = list(by_dom[dom])
        rng.shuffle(dom_gids)
        n = len(dom_gids)
        n_unseen = max(1, int(round(n * unseen_frac))) if n >= 3 and unseen_frac > 0 else (1 if n >= 2 and unseen_frac >= 0.4 else 0)
        rem = dom_gids[n_unseen:]
        unseen_gids.extend(dom_gids[:n_unseen])
        if len(rem) >= 2:
            exact_dev = len(rem) * dev_frac
            n_dev = int(exact_dev)
            frac = exact_dev - n_dev
            if frac > 0.5 or (abs(frac - 0.5) < 1e-9 and (odd_toggle % 2 == 0)):
                n_dev += 1
            if abs(frac - 0.5) < 1e-9:
                odd_toggle += 1
            n_dev = max(1, min(len(rem) - 1, n_dev))
        else:
            n_dev = len(rem)
        dev_gids.extend(rem[:n_dev])
        test_gids.extend(rem[n_dev:])

    # Guarantee at least 1 unseen control if total groups >= 3 and unseen_frac > 0
    if not unseen_gids and len(gids) >= 3 and unseen_frac > 0:
        if test_gids:
            unseen_gids.append(test_gids.pop())
        elif len(dev_gids) > 1:
            unseen_gids.append(dev_gids.pop())

    # BUG-21: Stratify ALL 6 source languages INDEPENDENTLY inside dev AND inside test!
    lang_order = list(LANGS)
    rng.shuffle(lang_order)

    def _materialize(target_gids: list[str], split_name: str, lang_offset: int = 0) -> list[dict[str, Any]]:
        out = []
        cursor = lang_offset
        for gid in sorted(target_gids):
            for fact in groups[gid]:
                rec = dict(fact)
                rec["split"] = split_name
                if split_name == "unseen":
                    rec["src_lang"] = None
                    rec["exposure_count"] = 0
                else:
                    src = rec.get("forced_src_lang") or lang_order[cursor % len(lang_order)]
                    cursor += 1
                    rec["src_lang"] = src
                    rec["exposure_count"] = max(1, int(exposures_per_fact))
                out.append(rec)
        return out

    dev_rows = _materialize(dev_gids, "dev", lang_offset=0)
    test_rows = _materialize(test_gids, "test", lang_offset=0)
    unseen_rows = _materialize(unseen_gids, "unseen", lang_offset=0)
    return dev_rows, test_rows, unseen_rows


def write_splits(
    dev_rows: list[dict[str, Any]],
    test_rows: list[dict[str, Any]],
    unseen_rows: list[dict[str, Any]],
    eval_out: Path,
    train_out: Path,
    manifest_out: Path,
    seed: int,
    use_bucket_names: bool = False,
) -> dict[str, Any]:
    eval_out.mkdir(parents=True, exist_ok=True)
    train_out.mkdir(parents=True, exist_ok=True)
    manifest_out.mkdir(parents=True, exist_ok=True)

    probes = dev_rows + test_rows

    def _probe_view(r: dict[str, Any]) -> dict[str, Any]:
        view = {
            "schema_version": SCHEMA_VERSION,
            "fact_id": r["fact_id"],
            "group_id": r["group_id"],
            "domain": r.get("domain", "general"),
            "category": r.get("category", "fact"),
            "entity": r.get("entity", ""),
            "aliases": r.get("aliases", {}),
            "src_lang": r["src_lang"],
            "split": r["split"],
            "questions": r["questions"],
            "completions": r.get("completions", {}),
            "answers": r["answers"],
            "seed": seed,
        }
        if r.get("track"):
            view["track"] = r["track"]
        if r.get("completions_paraphrased"):
            view["completions_paraphrased"] = r["completions_paraphrased"]
        if r.get("mc_candidates"):
            view["mc_candidates"] = r["mc_candidates"]
        if r.get("canonical_value"):
            view["canonical_value"] = r["canonical_value"]
        return view

    def _write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as fh:
            for item in items:
                fh.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")

    _write_jsonl(eval_out / "probes.jsonl", [_probe_view(r) for r in probes])
    _write_jsonl(eval_out / "dev_probes.jsonl", [_probe_view(r) for r in dev_rows])
    _write_jsonl(eval_out / "test_probes.jsonl", [_probe_view(r) for r in test_rows])
    _write_jsonl(eval_out / "unseen.jsonl", [_probe_view(r) for r in unseen_rows])

    # Write ONLY source_only statements (single or multi-paraphrase) into train_out/<lang>/source.txt
    by_lang_docs: dict[str, list[str]] = defaultdict(list)
    exposure_rows: list[dict[str, Any]] = []
    for r in probes:
        src = r["src_lang"]
        para_list = (r.get("paraphrases") or {}).get(src)
        src_stmts = [normalize_text_nfc(s) for s in para_list] if para_list else [normalize_text_nfc(r["statements"][src])]
        exp_n = int(r.get("exposure_count", 1))
        for _ in range(exp_n):
            for s in src_stmts:
                by_lang_docs[src].append(s)
        row_exp = {
            "schema_version": SCHEMA_VERSION,
            "fact_id": r["fact_id"],
            "group_id": r["group_id"],
            "source_id": f"clkt_holdout:{r['fact_id']}",
            "domain": r.get("domain", "general"),
            "src_lang": src,
            "languages": [src],
            "task": "source_only",
            "split": r["split"],
            "exposure_count": exp_n * len(src_stmts),
            "statement": src_stmts[0],
            "statements": src_stmts,
            "checksum": stable_sha256("\n".join(src_stmts)),
            "seed": seed,
        }
        if r.get("track"):
            row_exp["track"] = r["track"]
        exposure_rows.append(row_exp)

    for lg in LANGS:
        subdir = LANG_TO_BUCKET_DIR[lg] if use_bucket_names else lg
        ldir = train_out / subdir
        ldir.mkdir(parents=True, exist_ok=True)
        out_txt = ldir / "source.txt"
        docs = by_lang_docs.get(lg, [])
        with out_txt.open("w", encoding="utf-8", newline="\n") as fh:
            for d in docs:
                fh.write(d + "\n" + DOC_SEP + "\n")

    _write_jsonl(manifest_out / "exposures.jsonl", exposure_rows)

    dev_by_src = {lg: sum(1 for r in dev_rows if r["src_lang"] == lg) for lg in LANGS}
    test_by_src = {lg: sum(1 for r in test_rows if r["src_lang"] == lg) for lg in LANGS}
    dev_dirs_possible = sum(5 for lg in LANGS if dev_by_src[lg] > 0)
    test_dirs_possible = sum(5 for lg in LANGS if test_by_src[lg] > 0)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "seed": seed,
        "dev_facts": len(dev_rows),
        "test_facts": len(test_rows),
        "unseen_facts": len(unseen_rows),
        "total_exposed_facts": len(probes),
        "by_src_lang": {lg: len(by_lang_docs.get(lg, [])) for lg in LANGS},
        "by_split_and_src_lang": {"dev": dev_by_src, "test": test_by_src},
        "directions_possible_by_split": {"dev": dev_dirs_possible, "test": test_dirs_possible},
        "unseen_queries": len(unseen_rows) * len(LANGS),
        "probes_path": _portable_rel(eval_out / "probes.jsonl"),
        "dev_probes_path": _portable_rel(eval_out / "dev_probes.jsonl"),
        "test_probes_path": _portable_rel(eval_out / "test_probes.jsonl"),
        "unseen_path": _portable_rel(eval_out / "unseen.jsonl"),
        "exposures_path": _portable_rel(manifest_out / "exposures.jsonl"),
        "train_out": _portable_rel(train_out),
    }
    with (manifest_out / "holdout_manifest.json").open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return summary


def main() -> int:
    ap = argparse.ArgumentParser(description="Build single-source-language CLKT holdout splits (P1.01 / BUG-21)")
    ap.add_argument("--input", default="eval_data/clkt/fixtures/manual_fictional_facts.jsonl",
                    help="Input 6-language fact JSONL (ignored if --generate_controlled_n > 0)")
    ap.add_argument("--generate_controlled_n", type=int, default=0,
                    help="BUG-21: Generate N controlled unique exposed facts (e.g. 600 -> 300 dev + 300 test)")
    ap.add_argument("--generate_unseen_n", type=int, default=120,
                    help="BUG-21: Unseen negative control count when --generate_controlled_n > 0 (default: 120)")
    ap.add_argument("--out", default="eval_data/clkt",
                    help="Evaluation probe output directory (outside corpus_root)")
    ap.add_argument("--train-out", dest="train_out", default="data/clkt/train",
                    help="Training source_only statements output directory")
    ap.add_argument("--manifest-out", dest="manifest_out", default="data/clkt/manifests",
                    help="Exposures manifest output directory (outside corpus_root)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--unseen-frac", dest="unseen_frac", type=float, default=0.20)
    ap.add_argument("--dev-frac", dest="dev_frac", type=float, default=0.50)
    ap.add_argument("--exposures", type=int, default=1)
    ap.add_argument("--bucket-dirs", dest="bucket_dirs", action="store_true",
                    help="Write train_out/<english|japanese|...> instead of <en|ja|...>")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    if args.generate_controlled_n > 0:
        facts = generate_controlled_facts(
            n_exposed=args.generate_controlled_n,
            n_unseen=args.generate_unseen_n,
            seed=args.seed,
        )
        eff_unseen_frac = args.generate_unseen_n / max(1, args.generate_controlled_n + args.generate_unseen_n)
    else:
        facts = load_jsonl_facts(_r(args.input))
        eff_unseen_frac = args.unseen_frac

    groups = group_facts(facts)
    dev_rows, test_rows, unseen_rows = assign_source(
        groups,
        seed=args.seed,
        unseen_frac=eff_unseen_frac,
        dev_frac=args.dev_frac,
        exposures_per_fact=args.exposures,
    )
    summary = write_splits(
        dev_rows, test_rows, unseen_rows,
        eval_out=_r(args.out),
        train_out=_r(args.train_out),
        manifest_out=_r(args.manifest_out),
        seed=args.seed,
        use_bucket_names=args.bucket_dirs,
    )
    print(
        f"[clkt_holdout] dev={summary['dev_facts']} ({summary['directions_possible_by_split']['dev']}/30 dirs) "
        f"test={summary['test_facts']} ({summary['directions_possible_by_split']['test']}/30 dirs) "
        f"unseen={summary['unseen_facts']} ({summary['unseen_queries']} queries) "
        f"by_src={summary['by_src_lang']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
