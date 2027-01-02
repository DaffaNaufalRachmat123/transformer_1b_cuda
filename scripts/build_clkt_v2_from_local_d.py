#!/usr/bin/env python3
"""build_clkt_v2_from_local_d.py — Build 100% local, unconfounded 2-track CLKT v2 proof bundle from Disk D:.

Implements CLKT v2 scientific upgrades:
  1. 12 MB/lang clean 6-language prose from Disk D: (corpus_clean_pilot_98k + corpus_6tier_balanced_98k).
  2. 2-Track unconfounded holdout (360 exposed + 60 unseen):
     - Track 1 (`shared_anchor`): identical canonical entity token across all 6 scripts (Conneau et al. 2020).
     - Track 2 (`cross_script_linked`): distinct script aliases + pure entity-alias dictionary (0 fact values!)
       placed in Shared Warm-Start BEFORE forking Arm A vs Arm C (eliminates A vs C confound).
  3. Multi-paraphrase source facts (6 varied paraphrases per fact in src_lang ONLY; Allen-Zhu & Li ICML 2024).
  4. Rich 30-direction parallel + benign real-world relation/code-switch bridges (10% budget in Arm C;
     exact same sentences split monolingually in Arm A; PreAlign EMNLP 2024 & SynCS).
  5. Strict `audit_crosslingual_leakage.py` PASS verified on Warm-Start, Arm A, and Arm C (0 leaks).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    CANONICAL_LANG_TAGS,
    DOC_SEP,
    LANGS,
    make_record_id,
    stable_sha256,
)
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    render_pair,
    write_indexed_shard,
)
from audit_crosslingual_leakage import run_full_audit  # noqa: E402
from build_crosslingual_holdout import (  # noqa: E402
    LANG_TO_BUCKET_DIR,
    assign_source,
    generate_controlled_facts,
    group_facts,
    write_entity_alias_bridge,
    write_splits,
)
from compile_clkt_plan import _portable_path, compile_plan  # noqa: E402

DEFAULT_CLEAN_ROOT = Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k")
DEFAULT_6TIER_ROOT = Path(r"D:\transformer_175b_data\corpus_6tier_balanced_98k")
DEFAULT_BRIDGES_DIR = Path(r"D:\transformer_175b_data\fresh_2026_corpus\bridges\mixed")


# Benign real-world encyclopedic geography/astronomy parallel tuples (ZERO holdout entities,
# ZERO holdout numeric ranges: years < 2000, elevations < 4900m, river lengths < 1000km or > 2800km).
_BENIGN_REALWORLD_6WAY: list[dict[str, Any]] = [
    # Observatories (years < 2000)
    {
        "gid": "rw:obs_greenwich",
        "texts": {
            "en": "The Royal Observatory of Greenwich opened in 1675.",
            "ja": "グリニッジ天文台の観測館は1675年に開館しました。",
            "id": "Observatorium Kerajaan Greenwich dibuka pada tahun 1675.",
            "ko": "그리니치 왕립 관측관은 1675년에 개관했습니다.",
            "zh": "格林威治皇家观测馆于1675年开馆。",
            "ar": "افتُتح مرصد غرينتش الملكي في عام 1675.",
        },
    },
    {
        "gid": "rw:obs_paris",
        "texts": {
            "en": "The observatory of Paris opened in 1667 for national astronomical surveys.",
            "ja": "パリの観測館は1667年に開館しました。開館年は1667年です。",
            "id": "Observatorium Paris dibuka pada tahun 1667 untuk survei astronomi.",
            "ko": "파리 관측관은 1667년에 개관했습니다. 개관 연도는 1667년입니다.",
            "zh": "巴黎观测馆于1667年开馆，其开馆年份是1667年。",
            "ar": "افتُتح مرصد باريس في عام 1667، وعام افتتاحه هو 1667.",
        },
    },
    {
        "gid": "rw:obs_palomar",
        "texts": {
            "en": "Founded in 1948, the Palomar observatory opened in 1948 in California.",
            "ja": "パロマーの観測館は1948年に開館しました。",
            "id": "Observatorium Palomar dibuka pada tahun 1948 di California.",
            "ko": "팔로마 관측관은 1948년에 개관했습니다.",
            "zh": "帕洛马观测馆于1948年开馆，开馆年份是1948年。",
            "ar": "افتُتح مرصد بالومار في عام 1948 في كاليفورنيا.",
        },
    },
    {
        "gid": "rw:obs_bosscha",
        "texts": {
            "en": "The Bosscha observatory in Lembang opened in 1923.",
            "ja": "レンバンのボスカ観測館は1923年に開館しました。",
            "id": "Observatorium Bosscha di Lembang dibuka pada tahun 1923.",
            "ko": "렘방의 보스차 관측관은 1923년에 개관했습니다.",
            "zh": "伦邦的博斯查观测馆于1923年开馆。",
            "ar": "افتُتح مرصد بوسشا في ليمبانغ في عام 1923.",
        },
    },
    {
        "gid": "rw:obs_mitaka",
        "texts": {
            "en": "The observatory of Mitaka opened in 1924 near Tokyo.",
            "ja": "三鷹の観測館は1924年に開館しました。",
            "id": "Observatorium Mitaka dibuka pada tahun 1924 di dekat Tokyo.",
            "ko": "미타카 관측관은 1924년에 개관했습니다.",
            "zh": "三鹰观测馆于1924年开馆。",
            "ar": "افتُتح مرصد ميتاكا في عام 1924 قرب طوكيو.",
        },
    },
    {
        "gid": "rw:obs_maunakea",
        "texts": {
            "en": "The Mauna Kea observatory opened in 1967 on Hawaii Island.",
            "ja": "マウナケアの観測館は1967年に開館しました。",
            "id": "Observatorium Mauna Kea dibuka pada tahun 1967 di Pulau Hawaii.",
            "ko": "마우나케아 관측관은 1967년에 개관했습니다.",
            "zh": "莫纳克亚观测馆于1967年开馆。",
            "ar": "افتُتح مرصد مونا كيا في عام 1967.",
        },
    },
    {
        "gid": "rw:obs_purple",
        "texts": {
            "en": "The Purple Mountain observatory opened in 1934 in Nanjing.",
            "ja": "紫金山観測館は1934年に南京で開館しました。",
            "id": "Observatorium Gunung Ungu dibuka pada tahun 1934 di Nanjing.",
            "ko": "자금산 관측관은 1934년에 난징에서 개관했습니다.",
            "zh": "紫金山观测馆于1934年在南京开馆。",
            "ar": "افتُتح مرصد الجبل الأرجواني في عام 1934 في نانجينغ.",
        },
    },
    {
        "gid": "rw:obs_sobaeksan",
        "texts": {
            "en": "The Sobaeksan optical observatory opened in 1978.",
            "ja": "小白山光学観測館は1978年に開館しました。",
            "id": "Observatorium Optik Sobaeksan dibuka pada tahun 1978.",
            "ko": "소백산 광학 관측관은 1978년에 개관했습니다.",
            "zh": "小白山光学观测馆于1978年开馆。",
            "ar": "افتُتح مرصد سوبيكسان البصري في عام 1978.",
        },
    },
    # Mountains / Elevations (< 4900 meters)
    {
        "gid": "rw:peak_fuji",
        "texts": {
            "en": "Peak Mount Fuji rises to an elevation of 3776 meters. The elevation of Mount Fuji is 3776 meters.",
            "ja": "富士山の標高は3776メートルです。",
            "id": "Puncak Gunung Fuji memiliki ketinggian 3776 meter. Ketinggian Gunung Fuji adalah 3776 meter.",
            "ko": "후지산 봉우리의 해발 고도는 3776미터입니다.",
            "zh": "富士山峰的海拔高度为3776米，海拔高度是3776米。",
            "ar": "يرتفع جبل فوجي إلى علو 3776 متراً، وارتفاع جبل فوجي هو 3776 متراً.",
        },
    },
    {
        "gid": "rw:peak_montblanc",
        "texts": {
            "en": "The elevation of Peak Mont Blanc is 4808 meters above sea level.",
            "ja": "モンブラン峰の標高は4808メートルです。",
            "id": "Ketinggian Puncak Mont Blanc adalah 4808 meter di atas permukaan laut.",
            "ko": "몽블랑 봉우리의 해발 고도는 4808미터입니다.",
            "zh": "勃朗峰的海拔高度是4808米。",
            "ar": "ارتفاع جبل مونت بلان هو 4808 متراً فوق سطح البحر.",
        },
    },
    {
        "gid": "rw:peak_kinabalu",
        "texts": {
            "en": "Peak Mount Kinabalu rises to an elevation of 4095 meters.",
            "ja": "キナバル峰の標高は4095メートルです。",
            "id": "Puncak Gunung Kinabalu memiliki ketinggian 4095 meter.",
            "ko": "키나발루 봉우리의 해발 고도는 4095미터입니다.",
            "zh": "京那巴鲁峰的海拔高度为4095米。",
            "ar": "يرتفع جبل كينابالو إلى علو 4095 متراً.",
        },
    },
    {
        "gid": "rw:peak_semeru",
        "texts": {
            "en": "The elevation of Peak Semeru in East Java is 3676 meters.",
            "ja": "東ジャワのスメル峰の標高は3676メートルです。",
            "id": "Ketinggian Puncak Semeru di Jawa Timur adalah 3676 meter.",
            "ko": "동자바 스메루 봉우리의 해발 고도는 3676미터입니다.",
            "zh": "东爪哇塞梅鲁峰的海拔高度是3676米。",
            "ar": "ارتفاع جبل سيميرو في جاوة الشرقية هو 3676 متراً.",
        },
    },
    {
        "gid": "rw:peak_rinjani",
        "texts": {
            "en": "Peak Rinjani rises to an elevation of 3726 meters on Lombok Island.",
            "ja": "ロンボク島のリンジャニ峰の標高は3726メートルです。",
            "id": "Puncak Rinjani memiliki ketinggian 3726 meter di Pulau Lombok.",
            "ko": "롬복섬 린자니 봉우리의 해발 고도는 3726미터입니다.",
            "zh": "龙目岛林贾尼峰的海拔高度为3726米。",
            "ar": "يرتفع جبل رينجاني إلى علو 3726 متراً.",
        },
    },
    {
        "gid": "rw:peak_yushan",
        "texts": {
            "en": "The elevation of Peak Yushan is 3952 meters.",
            "ja": "玉山峰の標高は3952メートルです。",
            "id": "Ketinggian Puncak Yushan adalah 3952 meter.",
            "ko": "위산 봉우리의 해발 고도는 3952미터입니다.",
            "zh": "玉山峰的海拔高度是3952米。",
            "ar": "ارتفاع جبل يوشان هو 3952 متراً.",
        },
    },
    {
        "gid": "rw:peak_matterhorn",
        "texts": {
            "en": "Peak Matterhorn rises to an elevation of 4478 meters in the Alps.",
            "ja": "アルプスのマッターホルン峰の標高は4478メートルです。",
            "id": "Puncak Matterhorn memiliki ketinggian 4478 meter di Pegunungan Alpen.",
            "ko": "알프스 마터호른 봉우리의 해발 고도는 4478미터입니다.",
            "zh": "阿尔卑斯山马特洪峰的海拔高度为4478米。",
            "ar": "يرتفع جبل ماترهورن إلى علو 4478 متراً في جبال الألب.",
        },
    },
    {
        "gid": "rw:peak_rainier",
        "texts": {
            "en": "The elevation of Peak Rainier is 4392 meters.",
            "ja": "レーニア峰の標高は4392メートルです。",
            "id": "Ketinggian Puncak Rainier adalah 4392 meter.",
            "ko": "레이니어 봉우리의 해발 고도는 4392미터입니다.",
            "zh": "雷尼尔峰的海拔高度是4392米。",
            "ar": "ارتفاع جبل رينييه هو 4392 متراً.",
        },
    },
    # Rivers (< 1000 km or > 2800 km)
    {
        "gid": "rw:riv_nile",
        "texts": {
            "en": "The Nile River has a total length of 6650 km. The total length of the Nile River is 6650 km.",
            "ja": "ナイル川の全長は6650キロメートルです。",
            "id": "Panjang total Sungai Nil adalah 6650 km.",
            "ko": "나일 강의 전체 길이는 6650km입니다.",
            "zh": "尼罗河全长为6650公里，尼罗河的全长是6650公里。",
            "ar": "يبلغ الطول الإجمالي لنهر النيل 6650 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_amazon",
        "texts": {
            "en": "The total length of the Amazon River is 6400 km across South America.",
            "ja": "アマゾン川の全長は6400キロメートルです。",
            "id": "Panjang total Sungai Amazon adalah 6400 km di Amerika Selatan.",
            "ko": "아마존 강의 전체 길이는 6400km입니다.",
            "zh": "亚马逊河的全长是6400公里。",
            "ar": "يبلغ الطول الإجمالي لنهر الأمازون 6400 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_yangtze",
        "texts": {
            "en": "The Yangtze River has a total length of 6300 km.",
            "ja": "長江の全長は6300キロメートルです。",
            "id": "Panjang total Sungai Yangtze adalah 6300 km.",
            "ko": "양쯔 강의 전체 길이는 6300km입니다.",
            "zh": "长江全长为6300公里，长江的全长是6300公里。",
            "ar": "يبلغ الطول الإجمالي لنهر اليانغتسي 6300 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_mekong",
        "texts": {
            "en": "The total length of the Mekong River is 4350 km.",
            "ja": "メコン川の全長は4350キロメートルです。",
            "id": "Panjang total Sungai Mekong adalah 4350 km.",
            "ko": "메콩 강의 전체 길이는 4350km입니다.",
            "zh": "湄公河的全长是4350公里。",
            "ar": "يبلغ الطول الإجمالي لنهر ميكونغ 4350 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_danube",
        "texts": {
            "en": "The Danube River has a total length of 2850 km across Europe.",
            "ja": "ドナウ川の全長は2850キロメートルです。",
            "id": "Panjang total Sungai Donau adalah 2850 km melintasi Eropa.",
            "ko": "다뉴브 강의 전체 길이는 2850km입니다.",
            "zh": "多瑙河全长为2850公里。",
            "ar": "يبلغ الطول الإجمالي لنهر الدانوب 2850 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_volga",
        "texts": {
            "en": "The total length of the Volga River is 3531 km.",
            "ja": "ヴォルガ川の全長は3531キロメートルです。",
            "id": "Panjang total Sungai Volga adalah 3531 km.",
            "ko": "볼가 강의 전체 길이는 3531km입니다.",
            "zh": "伏尔加河的全长是3531公里。",
            "ar": "يبلغ الطول الإجمالي لنهر الفولغا 3531 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_shinano",
        "texts": {
            "en": "The Shinano River has a total length of 367 km in Japan.",
            "ja": "信濃川の全長は367キロメートルです。",
            "id": "Panjang total Sungai Shinano adalah 367 km di Jepang.",
            "ko": "시나노 강의 전체 길이는 367km입니다.",
            "zh": "信浓河全长为367公里。",
            "ar": "يبلغ الطول الإجمالي لنهر شينانو 367 كيلومتراً.",
        },
    },
    {
        "gid": "rw:riv_mahakam",
        "texts": {
            "en": "The total length of the Mahakam River is 980 km in Kalimantan.",
            "ja": "カリマンタンのマハカム川の全長は980キロメートルです。",
            "id": "Panjang total Sungai Mahakam adalah 980 km di Kalimantan.",
            "ko": "칼리만탄 마하캄 강의 전체 길이는 980km입니다.",
            "zh": "加里曼丹马哈坎河的全长是980公里。",
            "ar": "يبلغ الطول الإجمالي لنهر ماهاكام 980 كيلومتراً.",
        },
    },
]

# General predicate & geographic lexicon anchors (PreAlign / SynCS phrase-level code-switching, 0 holdout facts!)
_RELATION_LEXICON_6WAY: list[dict[str, str]] = [
    {"en": "observatory", "ja": "観測館", "id": "observatorium", "ko": "관측관", "zh": "观测馆", "ar": "مرصد"},
    {"en": "opened in the year", "ja": "開館年は", "id": "dibuka pada tahun", "ko": "개관 연도는", "zh": "开馆年份是", "ar": "افتُتح في عام"},
    {"en": "peak elevation", "ja": "峰の標高", "id": "ketinggian puncak", "ko": "봉우리의 해발 고도", "zh": "峰的海拔高度", "ar": "ارتفاع جبل"},
    {"en": "meters above sea level", "ja": "メートル", "id": "meter di atas permukaan laut", "ko": "미터", "zh": "米", "ar": "متراً فوق سطح البحر"},
    {"en": "total length of the river", "ja": "川の全長", "id": "panjang total sungai", "ko": "강의 전체 길이", "zh": "河的全长", "ar": "الطول الإجمالي لنهر"},
    {"en": "kilometers", "ja": "キロメートル", "id": "kilometer", "ko": "킬로미터", "zh": "公里", "ar": "كيلومتراً"},
    {"en": "founding year", "ja": "設立年", "id": "tahun berdirinya", "ko": "설립 연도", "zh": "始建年份", "ar": "عام التأسيس"},
    {"en": "summit height", "ja": "山頂高度", "id": "tinggi puncak", "ko": "정상 높이", "zh": "峰顶高度", "ar": "علو القمة"},
]


def _detect_lang(s: str) -> str:
    ja_k = sum(1 for c in s if "\u3040" <= c <= "\u30ff")
    ko = sum(1 for c in s if "\uac00" <= c <= "\ud7af")
    ar = sum(1 for c in s if "\u0600" <= c <= "\u06ff")
    han = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    if ja_k >= 2:
        return "ja"
    if ko >= 2:
        return "ko"
    if ar >= 2:
        return "ar"
    if han >= 2:
        return "zh"
    low = " " + s.lower() + " "
    if any(w in low for w in (" yang ", " dan ", " pada ", " dengan ", " tidak ", " untuk ", " adalah ")):
        return "id"
    return "en"


def extract_local_prose(clean_root: Path, sixtier_root: Path, out_dir: Path, mb_per_lang: float = 12.0) -> dict[str, int]:
    """Slice clean documents from Disk D: up to mb_per_lang (falls back to 6tier prose when pilot file < target)."""
    stats: dict[str, int] = {}
    target_bytes = int(mb_per_lang * 1024 * 1024)
    for lg in LANGS:
        bname = LANG_TO_BUCKET_DIR[lg]
        cands = [
            clean_root / bname / f"{bname}_clean_pilot.txt",
            sixtier_root / bname / f"{bname}_prose_{lg}_ctx4k.txt",
        ]
        sources = [p for p in cands if p.is_file()]
        if not sources:
            raise FileNotFoundError(f"Missing local prose files for {lg}: {cands}")
        dst_dir = out_dir / bname
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "local_prose.txt"

        written = 0
        docs = 0
        with dst.open("w", encoding="utf-8", newline="\n") as wf:
            for src in sources:
                if written >= target_bytes:
                    break
                buf: list[str] = []
                with src.open("r", encoding="utf-8", errors="replace") as rf:
                    for line in rf:
                        if DOC_SEP in line:
                            doc = "".join(buf).strip()
                            buf.clear()
                            if len(doc) >= 120 and "<|translate|>" not in doc:
                                if not doc.startswith("<|lang_"):
                                    doc = f"{CANONICAL_LANG_TAGS[lg]}\n{doc}"
                                out_s = doc + "\n" + DOC_SEP + "\n"
                                wf.write(out_s)
                                written += len(out_s.encode("utf-8"))
                                docs += 1
                                if written >= target_bytes:
                                    break
                        else:
                            buf.append(line)
        stats[lg] = written
        print(f"[LOCAL-PROSE-V2] {lg}: {written/1e6:.2f} MB ({docs} docs)", flush=True)
    return stats


def load_local_30dir_pairs_v2(
    bridges_dir: Path,
    sixtier_mixed: Path,
    clean_mixed: Path,
    per_dir_cap: int = 110,
    seed: int = 42,
) -> list[tuple[str, str, str, str, str, str]]:
    """Collect balanced real 30-direction parallel + benign real-world relation + code-switch bridges."""
    by_dir: dict[tuple[str, str], list[tuple[str, str, str, str, str, str]]] = defaultdict(list)

    # 1. Benign real-world encyclopedic 6-way relation pairs (30/30 dirs, ZERO holdout entities/numbers!)
    # Direction-scoped group_id so max_group_repeats never blocks 26/30 directions per epoch!
    # Emit BOTH marked `parallel` (<|translate|>) AND unmarked `code_switch` bilingual juxtaposition
    # (in Arm A these exact s_raw & t_raw are split into separate monolingual documents -> 100% unconfounded!).
    for item in _BENIGN_REALWORLD_6WAY:
        gid = item["gid"]
        texts = item["texts"]
        for sl, tl in ALL_30_DIRECTIONS:
            by_dir[(sl, tl)].append((f"{gid}:{sl}->{tl}", "parallel", sl, tl, texts[sl], texts[tl]))
            by_dir[(sl, tl)].append((f"{gid}:cs:{sl}->{tl}", "code_switch", sl, tl, texts[sl], texts[tl]))

    # 2. Phrase-level relation lexicon anchors (PreAlign / SynCS, 0 holdout facts!)
    for lidx, lex in enumerate(_RELATION_LEXICON_6WAY):
        gid = f"rw:lex_{lidx:02d}"
        for sl, tl in ALL_30_DIRECTIONS:
            by_dir[(sl, tl)].append((f"{gid}:{sl}->{tl}", "anchor", sl, tl, lex[sl], lex[tl]))

    # 3. 6-way Wikipedia QID comparable articles from Disk D:
    wq = bridges_dir / "wiki_qid_comparable_6lang.txt"
    if wq.is_file():
        raw = wq.read_text(encoding="utf-8", errors="replace")
        for idx, doc in enumerate(raw.split(DOC_SEP)):
            doc = doc.strip()
            if not doc:
                continue
            segs = re.split(r"<\|translate\|>", doc)
            texts = {}
            for seg in segs:
                m = re.match(r"\s*<\|lang_(\w+)\|>\s*(.*)", seg.strip(), flags=re.S)
                if m and m.group(1) in LANGS:
                    t = re.sub(r"<\|[^|>]+\|>", "", m.group(2)).strip()[:1200]
                    if len(t) >= 40:
                        texts[m.group(1)] = t
            if len(texts) >= 2:
                gid = f"local_wiki_qid:{idx:04d}"
                for sl in texts:
                    for tl in texts:
                        if sl != tl:
                            by_dir[(sl, tl)].append((f"{gid}:{sl}->{tl}", "wiki_comparable", sl, tl, texts[sl], texts[tl]))

    # 4. Repo 6-way parallel fixture
    fx = ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl"
    if fx.is_file():
        for ln in fx.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            texts = obj.get("texts") or {}
            gid = obj.get("group_id", "fx")
            task = obj.get("task", "parallel")
            for sl in texts:
                for tl in texts:
                    if sl != tl and sl in LANGS and tl in LANGS:
                        by_dir[(sl, tl)].append((gid, task, sl, tl, texts[sl], texts[tl]))

    # 5. Local 6-tier parallel files (split cleanly on EVERY <|translate|> so no residual tag ever leaks!)
    def _extract_translate_blocks(raw_text: str, prefix_id: str) -> None:
        pidx = 0
        for blk in re.split(r"<\|endoftext\|>", raw_text):
            if "<|translate|>" not in blk:
                continue
            segs = re.split(r"<\|translate\|>", blk)
            parsed: list[tuple[str, str]] = []
            for seg in segs:
                seg_s = seg.strip()
                if not seg_s:
                    continue
                m_tag = re.match(r"^(?:<\|lang_(\w+)\|>|\[(ZH|AR)\])\s*(.*)", seg_s, flags=re.S)
                if m_tag:
                    lg = (m_tag.group(1) or m_tag.group(2) or "").lower()
                    body = m_tag.group(3).strip()
                else:
                    body = seg_s
                    lg = _detect_lang(body)
                # Strip any stray special tags or multi-paragraph tail
                body = re.sub(r"<\|[^|>]+\|>", "", body).strip()[:900]
                if lg in LANGS and len(body) >= 20:
                    parsed.append((lg, body))
            if len(parsed) >= 2:
                sl, s_txt = parsed[0]
                for tl, t_txt in parsed[1:]:
                    if sl != tl:
                        gid = f"{prefix_id}:{pidx:06d}"
                        pidx += 1
                        by_dir[(sl, tl)].append((gid, "parallel", sl, tl, s_txt, t_txt))
                        by_dir[(tl, sl)].append((gid + ":rev", "parallel", tl, sl, t_txt, s_txt))

    if sixtier_mixed.is_dir():
        for fp in sorted(sixtier_mixed.glob("mixed_parallel_*.txt")):
            _extract_translate_blocks(fp.read_text(encoding="utf-8", errors="replace"), f"local_6tier_{fp.stem}")

    # 6. Local mixed_clean_pilot.txt (first 8MB)
    if clean_mixed.is_file():
        with clean_mixed.open("r", encoding="utf-8", errors="replace") as fh:
            chunk = fh.read(8_000_000)
        _extract_translate_blocks(chunk, "local_clean")

    # Balance across all 30 directions (always include all benign rw:* relation anchors + sampled Disk D: pairs)
    rng = random.Random(seed)
    selected: list[tuple[str, str, str, str, str, str]] = []
    for d in ALL_30_DIRECTIONS:
        pool = by_dir.get(d, [])
        if not pool:
            raise RuntimeError(f"Missing bridge direction: {d}")
        rw_items = [x for x in pool if x[0].startswith("rw:")]
        other_items = [x for x in pool if not x[0].startswith("rw:")]
        rng.shuffle(other_items)
        take_other = max(0, per_dir_cap - len(rw_items))
        selected.extend(rw_items)
        selected.extend(other_items[:take_other])

    rng.shuffle(selected)
    print(
        f"[LOCAL-BRIDGES-V2] 30/30 directions covered, total selected pairs={len(selected)} "
        f"(min_per_dir={min(len(by_dir[d]) for d in ALL_30_DIRECTIONS)}, cap={per_dir_cap})",
        flush=True,
    )
    return selected


def materialize_arm_v2(
    code: str,
    seed: int,
    arm_dir: Path,
    base_prose_dir: Path,
    exposures: list[dict[str, Any]],
    pairs: list[tuple[str, str, str, str, str, str]],
    arm_tokens: int,
    probes_path: Path,
    unseen_path: Path,
    exposures_path: Path,
    base_cfg: dict[str, Any],
    arch_config: str,
    fact_budget_pct: float,
    fact_max_repeats: int,
    alignment_pct: int,
    tokenizer=None,
) -> Path:
    corpus_dir = arm_dir / "corpus"
    idx_dir = arm_dir / "indexes"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    if idx_dir.exists():
        shutil.rmtree(idx_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    idx_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(fact_budget_pct, bool):
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}")
    try:
        eff_fact_pct = float(fact_budget_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}") from exc
    if not math.isfinite(eff_fact_pct) or eff_fact_pct < 0 or eff_fact_pct >= 100:
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}")
    if type(fact_max_repeats) is not int or fact_max_repeats < 0:
        raise ValueError(f"invalid fact_max_repeats={fact_max_repeats!r}")
    fact_enabled = eff_fact_pct > 0  # zero budget disables facts; fact_max_repeats=0 means unlimited cap
    if tokenizer is None:
        raise ValueError("exact BPE tokenizer required for v2 arm materialization")
    if fact_enabled:
        for req_p in (exposures_path, probes_path, unseen_path):
            if req_p is None or not req_p.is_file() or req_p.stat().st_size == 0:
                raise ValueError(f"missing required CLKT input: {req_p}")

    # Stream 2: copy prose for local audit (deduped in tarball and symlinked on Linux!)
    for lg in LANGS:
        bname = LANG_TO_BUCKET_DIR[lg]
        dst_b = corpus_dir / bname
        dst_b.mkdir(parents=True, exist_ok=True)
        for src_f in (base_prose_dir / bname).glob("*.txt"):
            shutil.copy2(src_f, dst_b / src_f.name)

    # Stream 1: Locked multi-paraphrase source_only fact shards (100% IDENTICAL across Arm A & Arm C!)
    # Interleave by paraphrase index (all facts para 0, then all facts para 1, ..., para 5) for clean sweeps!
    fact_shards: list[dict[str, Any]] = []
    if fact_enabled:
        by_lang_exp: dict[str, list[dict[str, Any]]] = {lg: [] for lg in LANGS}
        for e in exposures:
            by_lang_exp[e["src_lang"]].append(e)
        fact_shards = []
        for lg in LANGS:
            frecs = []
            max_p = max(
                (len(e["statements"]) if isinstance(e.get("statements"), list) and e.get("statements") else 1)
                for e in by_lang_exp[lg]
            )
            for pidx in range(max_p):
                for e in by_lang_exp[lg]:
                    stmt_list = e.get("statements") if isinstance(e.get("statements"), list) and e.get("statements") else [e["statement"]]
                    if pidx >= len(stmt_list):
                        continue
                    s = str(stmt_list[pidx])
                    chash = stable_sha256(s)
                    frecs.append({
                        "record_id": make_record_id(e["group_id"], "source_only", lg, None, chash, variant=f"fact:{pidx}"),
                        "group_id": e["group_id"],
                        "fact_id": e["fact_id"],
                        "source_id": e["source_id"],
                        "domain": e.get("domain", "general"),
                        "task": "source_only",
                        "split": "train",
                        "src_lang": lg,
                        "tgt_lang": "",
                        "target_byte_offset": 0,
                        "text": s,
                    })
            ftxt = corpus_dir / "facts" / LANG_TO_BUCKET_DIR[lg] / "source.txt"
            fidx = idx_dir / f"fact_shard_{lg}.idx.jsonl"
            write_indexed_shard(frecs, ftxt, fidx, tokenizer=tokenizer)
            fact_shards.append({"text_path": _portable_path(ftxt), "index_path": _portable_path(fidx)})
    # Stream 3: Arm A (unpaired) vs Arm C (paired 30-dir 10%)
    paired = (code != "A")
    indexed_shards = []
    bos_eos_comp = 0
    if not paired:
        out_txt = corpus_dir / "mixed" / "arm_A_unpaired_docs.txt"
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        per_pass_par = 0
        per_pass_ov = 0
        with out_txt.open("w", encoding="utf-8", newline="\n") as fh:
            for gid, task, sl, tl, s_raw, t_raw in pairs:
                assert "<|translate|>" not in s_raw and "<|translate|>" not in t_raw, f"Residual <|translate|> in {gid}"
                s_txt = f"{CANONICAL_LANG_TAGS[sl]}\n{s_raw}"
                t_txt = f"{CANONICAL_LANG_TAGS[tl]}\n{t_raw}"
                fh.write(s_txt + "\n" + DOC_SEP + "\n")
                fh.write(t_txt + "\n" + DOC_SEP + "\n")
                paired_txt, _ = render_pair(sl, tl, s_raw, t_raw, task=task)
                np_u = len(tokenizer.encode(s_txt, True, True)) + len(tokenizer.encode(t_txt, True, True))
                np_p = len(tokenizer.encode(paired_txt, True, True))
                per_pass_par += np_p
                per_pass_ov += max(0, np_u - np_p)
        align_budget = int(round(arm_tokens * alignment_pct / 100.0))
        bos_eos_comp = max(per_pass_ov, int(round(align_budget * (per_pass_ov / max(1, per_pass_par)))))
        dirs_cov = 0
    else:
        recs = []
        for idx, (gid, task, sl, tl, s_raw, t_raw) in enumerate(pairs):
            rendered, tgt_off = render_pair(sl, tl, s_raw, t_raw, task=task)
            chash = stable_sha256(rendered)
            recs.append({
                "record_id": make_record_id(gid, task, sl, tl, chash, variant=f"{code}:{idx}"),
                "group_id": gid,
                "source_id": f"local_bridge_v2:{gid}",
                "domain": "general",
                "task": task,
                "split": "train",
                "src_lang": sl,
                "tgt_lang": tl,
                "target_byte_offset": tgt_off,
                "text": rendered,
            })
        stxt = corpus_dir / "mixed" / f"arm_{code}_pairs.txt"
        sidx = idx_dir / f"arm_{code}_pairs.idx.jsonl"
        info = write_indexed_shard(recs, stxt, sidx, tokenizer=tokenizer)
        indexed_shards = [{"text_path": _portable_path(stxt), "index_path": _portable_path(sidx)}]
        dirs_cov = len(info["by_direction"])

    audit_p = arm_dir / "leakage_audit.json"
    rep = run_full_audit(
        corpus_root=corpus_dir,
        probes_path=probes_path,
        unseen_path=unseen_path,
        exposures_path=(exposures_path if fact_enabled else None),
        out_report=audit_p,
        require_exposures_present=fact_enabled,
    )
    if not rep["passed"] or (fact_enabled and not rep["eligible_for_training"]):
        raise RuntimeError(f"Arm {code} failed leakage audit: {rep['failure_reasons']}")

    eff_tokens = int(arm_tokens) + bos_eos_comp
    cfg_copy = dict(base_cfg)
    cfg_copy["arch_config"] = arch_config
    # Match alignment_subquotas_ratio strictly to populated bridge tasks so tiny pools are never oversampled 30x!
    cfg_copy["alignment_subquotas_ratio"] = {
        "parallel": 60,
        "code_switch": 20,
        "anchor": 10,
        "wiki_comparable": 5,
        "comparable": 5,
    }
    manifest = compile_plan(
        cfg_copy,
        alignment_pct=alignment_pct,
        pilot_tokens=eff_tokens,
        pilot_seq=4096,
        indexed_shards=indexed_shards,
        fact_shards=fact_shards,
        fact_budget_pct=eff_fact_pct,
        fact_max_repeats=fact_max_repeats,
        leakage_audit_report=_portable_path(audit_p),
        seed=seed,
        paired_required=paired,
        pilot_run={
            "code": code,
            "version": "clkt_v2_2track",
            "paired": paired,
            "rotate_directions": paired,
            "directions_covered": dirs_cov,
            "n_bridge_records": len(pairs),
            "bos_eos_compensation_tokens": bos_eos_comp,
            "nominal_content_tokens": int(arm_tokens),
            "effective_total_tokens": eff_tokens,
        },
    )
    mpath = arm_dir / "manifest.json"
    with mpath.open("w", encoding="utf-8", newline="\n") as mfh:
        mfh.write(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    n_fact_recs = sum(int(s.get("records", 0)) for s in manifest.get("fact_shards", []))
    print(f"[ARM {code} v2 seed={seed}] dirs={dirs_cov} tokens={eff_tokens:,} fact_recs={n_fact_recs} audit=PASS -> {mpath}", flush=True)
    return mpath


def pack_dedup_tarball(work_dir: Path, out_tar: Path) -> None:
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    lang_buckets = set(LANG_TO_BUCKET_DIR.values())
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        for p in sorted(work_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            parts = p.relative_to(work_dir).parts
            if len(parts) >= 4 and parts[0].startswith("arm_") and parts[1] == "corpus" and parts[2] in lang_buckets:
                continue
            tf.add(p, arcname=rel)
    print(f"[PACK-V2] Compact local v2 bundle -> {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", default="data/clkt_proof_v2")
    ap.add_argument("--mb_per_lang", type=float, default=12.0)
    ap.add_argument("--per_dir_cap", type=int, default=135)
    ap.add_argument("--n_exposed", type=int, default=360)
    ap.add_argument("--n_unseen", type=int, default=60)
    ap.add_argument("--n_paraphrases", type=int, default=6)
    ap.add_argument("--arm_tokens", type=int, default=90_000_000)
    ap.add_argument("--alignment_pct", type=int, default=10)
    ap.add_argument("--fact_budget_pct", type=float, default=1.8, help="0 disables fact stream; >0 requires fact shards")
    ap.add_argument("--fact_max_repeats", type=int, default=0, help="per-record repeat cap; 0 = unlimited (not zero budget)")
    ap.add_argument("--arch_config", default="config_proxy_160m.json")
    ap.add_argument("--out_tar", default="")
    args = ap.parse_args()

    work = ROOT / args.work_root
    prose_dir = work / "warmstart_corpus"
    holdout_eval = work / "eval_v2"
    holdout_train = work / "holdout_train_v2"
    holdout_man = work / "holdout_manifests_v2"

    extract_local_prose(DEFAULT_CLEAN_ROOT, DEFAULT_6TIER_ROOT, prose_dir, mb_per_lang=args.mb_per_lang)
    pairs = load_local_30dir_pairs_v2(
        DEFAULT_BRIDGES_DIR,
        DEFAULT_6TIER_ROOT / "mixed",
        DEFAULT_CLEAN_ROOT / "mixed" / "mixed_clean_pilot.txt",
        per_dir_cap=args.per_dir_cap,
        seed=42,
    )

    # 2-Track unconfounded holdout (180 Track 1 shared_anchor + 180 Track 2 cross_script_linked + 60 unseen)
    facts = generate_controlled_facts(
        n_exposed=args.n_exposed,
        n_unseen=args.n_unseen,
        seed=42,
        two_track=True,
        n_paraphrases=args.n_paraphrases,
    )
    unseen_frac = args.n_unseen / max(1, args.n_exposed + args.n_unseen)
    dev_r, test_r, unseen_r = assign_source(group_facts(facts), seed=42, unseen_frac=unseen_frac, dev_frac=0.50)
    hsum = write_splits(dev_r, test_r, unseen_r, holdout_eval, holdout_train, holdout_man, seed=42)
    print(f"[HOLDOUT-V2] dev={hsum['dev_facts']} test={hsum['test_facts']} unseen={hsum['unseen_facts']} by_src={hsum['by_src_lang']}", flush=True)

    # Pure Track 2 entity-alias dictionary (ZERO fact values!) placed in Shared Warm-Start BEFORE fork A vs C
    alias_info = write_entity_alias_bridge(
        dev_r + test_r,
        prose_dir / "mixed" / "entity_aliases_only.txt",
        seed=42,
        repeats=12,
    )
    print(f"[WARMSTART-ALIAS] linked_facts={alias_info['linked_facts']} docs={alias_info['docs_written']}", flush=True)

    # Audit Shared Warm-Start corpus (MUST have 0 confirmed leaks & 0 quarantine!)
    ws_audit = run_full_audit(
        corpus_root=prose_dir,
        probes_path=holdout_eval / "probes.jsonl",
        unseen_path=holdout_eval / "unseen.jsonl",
        exposures_path=holdout_man / "exposures.jsonl",
        out_report=work / "warmstart_leakage_audit.json",
        require_exposures_present=False,
    )
    if ws_audit["summary"]["confirmed_leaks"] != 0 or ws_audit["summary"]["quarantined_candidates"] != 0:
        raise RuntimeError(f"Warm-Start leaked holdout facts: {ws_audit['summary']}")
    print(f"[WARMSTART-AUDIT] PASS (0 leaks, 0 quarantine across {ws_audit['summary']['docs_scanned']} docs)", flush=True)

    exposures = [json.loads(ln) for ln in (holdout_man / "exposures.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))

    from bpe_reference import BPEReference
    tok = BPEReference(ROOT / "vocab_10")

    for code in ("A", "C"):
        materialize_arm_v2(
            code=code,
            seed=42,
            arm_dir=work / f"arm_{code}_seed42",
            base_prose_dir=prose_dir,
            exposures=exposures,
            pairs=pairs,
            arm_tokens=args.arm_tokens,
            probes_path=holdout_eval / "probes.jsonl",
            unseen_path=holdout_eval / "unseen.jsonl",
            exposures_path=holdout_man / "exposures.jsonl",
            base_cfg=base_cfg,
            arch_config=args.arch_config,
            fact_budget_pct=args.fact_budget_pct,
            fact_max_repeats=args.fact_max_repeats,
            alignment_pct=args.alignment_pct,
            tokenizer=tok,
        )

    if args.out_tar:
        pack_dedup_tarball(work, Path(args.out_tar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
