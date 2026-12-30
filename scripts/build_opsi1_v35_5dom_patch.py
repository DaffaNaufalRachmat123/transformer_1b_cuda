#!/usr/bin/env python3
r"""
build_opsi1_v35_5dom_patch.py — Plan v3.5 (260b_128k, 2x Audited)
Wave 7 & Wave 8 Precision Patch for the 5 Lacking Domains (+10.50B tok98 / ~10.95B raw65 -> ~9.78 GiB Zstd-15):
  - Wave 7A (`04l_math_6lang_hq`):       +3.50B tok98 (3.62B raw65) — EN FineMath-4plus + OpenWebMath + arXiv math
                                         + 5 Non-EN Math via Single-Pass Router (AR/KO/JA/ZH/ID)
  - Wave 7B (`04m_code_6lang_hq`):       +4.00B tok98 (4.10B raw65) — StackV2-Edu (Repo-Level Multi-File Packer 32K-128K!)
                                         + GitHub Archive + 5 Non-EN Code Docs via Single-Pass Router
  - Wave 8  (`04n_books_stem_6lang_hq`): +3.00B tok98 (3.15B raw65) — Wikisource 5L Volume Chapter-Aggregator (64K-128K+ uncut!)
                                         + DOAB academic books + PubMed + peS2o + LibreTexts + CaseLaw + Regulations
                                         + Wikipedia 5L STEM/Medicine/Law + OPUS-100 ar-zh non-EN parallel

Guarantees:
  - 0% Distillation / 0% Machine Translation (100% live-verified UNGATED human pretraining corpora)
  - 0% NSFW / topic censorship (strictly V4 structural hygiene)
  - Strict 6-language script/purity gate (EN/AR/KO/JA/ZH/ID)
  - Shared 1.2 GB Bloom deduplicator (`bloom_opsi1_103b.bin`) for zero duplication across Waves 1-8
  - Hard 12.0 GiB Disk D: free-space safety guard + zero C: temp leaks (gen.close + gc.collect + safe_unlink)
  - Crash-safe resumable per-branch, per-language quota, & per-file checkpoint (`state_v35_patch.json`)
"""

from __future__ import annotations

import argparse
import collections
import gc
import gzip
import json
import re
import shutil
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = Path(r"C:\Users\naufa\.gemini\antigravity\scratch\transformer_100m\scripts")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ENGINE_DIR))

import tok_zst_engine as tze
import build_opsi1_103b_13domains as b103

# CRITICAL POLICY: ZERO NSFW / topic filtering!
tze.BAD_URL_SPAM_RE = re.compile(r"http[s]?://\S{240,}", re.I)

GB = 1024 * 1024 * 1024
B = 1_000_000_000

# ---------------------------------------------------------------------------
# High-Precision 6-Language Domain Filters (Math, Code, STEM/Med/Law)
# ---------------------------------------------------------------------------
MATH_T1_KW = (
    "\\frac{", "\\begin{align", "\\begin{equation", "\\begin{proof", "\\sum_{", "\\int_{",
    "\\sqrt{", "\\mathbb{", "\\forall", "\\exists", "eigenvalue", "differential equation",
    "probability distribution", "combinatorics", "polynomial", "theorem", "corollary", "lemma",
    "مبرهنة", "معادلة تفاضلية", "التكامل", "المصفوفات", "نظرية الأعداد", "الاحتمالات", "المشتقة",
    "微积分", "线性代数", "概率论", "微分方程", "数学证明", "不等式", "特征值", "多项式",
    "미적분", "선형대수", "확률론", "미분방정식", "수학적 증명", "다항식", "고유값",
    "微分積分", "線形代数", "確率論", "微分方程式", "数学的帰納法", "多項式", "固有値",
    "persamaan diferensial", "aljabar linear", "teori bilangan", "pembuktian matematika", "kalkulus", "polinomial",
)
MATH_T2_KW = (
    "$$", "equation", "proof", "matrix", "vector", "integral", "derivative", "algebra",
    "geometry", "trigonometry", "logarithm", "prime number", "function f(", "solve for",
    "رياضيات", "معادلة", "هندسة", "جبر", "دالة", "تكامل", "مصفوفة",
    "数学", "方程", "函数", "几何", "代数", "矩阵", "定理", "证明",
    "수학", "방정식", "함수", "기하", "대수", "행렬", "정리", "증명",
    "数学", "方程式", "関数", "幾何", "代数", "行列", "定理", "証明",
    "matematika", "persamaan", "fungsi", "geometri", "aljabar", "matriks", "integral", "turunan", "probabilitas",
)

CODE_SYNTAX_KW = (
    "def ", "class ", "function ", "return ", "#include", "import ", "struct ", "interface ",
    "package ", "public static", "const ", "async ", "await ", "pub fn", "impl ", "=>", "};",
    "printf(", "console.log", "select ", "create table", "dockerfile", "kubectl", "cmake",
    "pip install", "npm install", "git commit", "```",
)
CODE_LANG_KW = (
    "برمجة", "خوارزمية", "كود برمجي", "لغة البرمجة", "مترجم", "هيكل البيانات",
    "编程语言", "算法实现", "代码示例", "数据结构", "源代码", "编译器",
    "프로그래밍", "알고리즘", "소스 코드", "자료구조", "컴파일러", "개발자",
    "プログラミング", "アルゴリズム", "ソースコード", "データ構造", "コンパイラ",
    "pemrograman", "algoritma", "kode sumber", "struktur data", "kompilator", "bahasa pemrograman",
)

STEM_MED_LAW_T1 = (
    # Natural sciences
    "quantum mechanics", "thermodynamics", "electromagnetism", "molecular biology", "photosynthesis",
    "genomics", "astrophysics", "organic chemistry", "relativity", "فيزياء", "كيمياء", "علم الأحياء",
    "جزيء", "الوراثة", "فلك", "物理学", "化学", "生物学", "分子", "量子力学", "基因组",
    "물리학", "화학", "생물학", "양자역학", "유전체", "分子生物学", "量子力学", "遺伝子",
    "fisika", "kimia", "biologi", "mekanika kuantum", "biologi molekuler", "genetika",
    # Medicine
    "clinical trial", "pathology", "pharmacology", "epidemiology", "cardiology", "oncology",
    "diagnosis", "طب ", "مرض", "علاج", "تشخيص", "جراحة", "مستشفى", "صيدلة",
    "医学", "临床", "病理", "药理", "诊断", "治疗", "外科", "医院",
    "의학", "임상", "병리", "약리", "진단", "치료", "수술", "병원",
    "医学", "臨床", "病理", "薬理", "診断", "治療", "外科", "病院",
    "kedokteran", "penyakit", "diagnosis", "pengobatan", "farmakologi", "klinis", "bedah", "patologi",
    # Social, Law & Finance
    "constitution", "supreme court", "legislation", "jurisprudence", "macroeconomics", "monetary policy",
    "قانون", "دستور", "محكمة", "تشريع", "اقتصاد", "سياسة نقدية", "قضاء",
    "法律", "宪法", "最高法院", "立法", "经济学", "货币政策", "司法",
    "법률", "헌법", "대법원", "입법", "경제학", "통화정책", "사법",
    "法律", "憲法", "最高裁判所", "立法", "経済学", "金融政策", "司法",
    "hukum", "konstitusi", "undang-undang", "pengadilan", "ekonomi makro", "kebijakan moneter", "yurisprudensi",
)


def is_math_doc(txt: str) -> bool:
    low = txt[:6000].lower()
    for kw in MATH_T1_KW:
        if kw in low:
            return True
    hits = 0
    for kw in MATH_T2_KW:
        if kw in low:
            hits += 1
            if hits >= 2:
                return True
    return False


def is_code_doc(txt: str) -> bool:
    low = txt[:6000].lower()
    sh = sum(1 for kw in CODE_SYNTAX_KW if kw in low)
    if sh >= 3:
        return True
    lh = sum(1 for kw in CODE_LANG_KW if kw in low)
    return (sh >= 2 and lh >= 1) or (lh >= 2 and sh >= 1)


def is_stem_med_law_doc(txt: str) -> bool:
    low = txt[:5000].lower()
    hits = 0
    for kw in STEM_MED_LAW_T1:
        if kw in low:
            hits += 1
            if hits >= 2:
                return True
    return False


def classify_wave8_dom(txt: str, default_dom: str) -> str:
    low = txt[:4000].lower()
    med_hits = sum(1 for k in ("clinical", "pathology", "diagnosis", "patient", "treatment", "طب ", "علاج", "تشخيص", "医学", "治疗", "诊断", "의학", "치료", "진단", "医療", "治療", "kedokteran", "penyakit", "klinis") if k in low)
    law_hits = sum(1 for k in ("constitution", "statute", "court", "legislation", "economics", "قانون", "دستور", "محكمة", "اقتصاد", "法律", "宪法", "法院", "经济", "법률", "헌법", "경제", "法律", "憲法", "経済", "hukum", "undang-undang", "pengadilan", "ekonomi") if k in low)
    sci_hits = sum(1 for k in ("quantum", "molecule", "physics", "chemistry", "biology", "genome", "فيزياء", "كيمياء", "أحياء", "物理", "化学", "生物", "물리학", "화학", "생물학", "fisika", "kimia", "biologi") if k in low)
    if med_hits >= 2 and med_hits >= law_hits and med_hits >= sci_hits:
        return "medicine_applied"
    if law_hits >= 2 and law_hits >= sci_hits:
        return "social_law_finance"
    if sci_hits >= 2:
        return "natural_sciences"
    return default_dom


# ---------------------------------------------------------------------------
# Specialized Long-Context Iterators (Multi-File Repo Packer & Wikisource Volumes)
# ---------------------------------------------------------------------------
def iter_stackv2_multifile_repos(gz_path: Path, target_repo_bytes: int = 220_000, max_repo_bytes: int = 520_000):
    """
    Streams `common-pile/stackv2_edu_filtered` (.json.gz) while packing files from the same
    repository into genuine 32K-128K multi-file repository documents (~45% packed repos,
    ~55% clean individual files) so 64K-128K code attention is natively trained!
    """
    repo_buf: dict[str, list[str]] = collections.defaultdict(list)
    repo_sz: dict[str, int] = collections.Counter()
    batch: list[str] = []
    idx = 0

    def _emit_doc(doc_txt: str):
        nonlocal batch
        if not doc_txt or "\ufffd" in doc_txt or b103.c180.RE_DISTILL_OR_FOREIGN_TAG.search(doc_txt):
            return
        cl = doc_txt.replace("\r\n", "\n").replace("\r", "\n")
        cl = cl.replace("<|endoftext|>", "").replace("<|end|>", "")
        cl = b103.c180.RE_CTRL.sub("", cl)
        cl = b103.c180.RE_PUA.sub("", cl).strip()
        if len(cl) >= 200:
            batch.append(cl)

    with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except Exception:
                continue
            raw = obj.get("text") or obj.get("content") or ""
            if not isinstance(raw, str) or len(raw) < 200 or "\ufffd" in raw:
                continue
            meta = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else (obj.get("meta") if isinstance(obj.get("meta"), dict) else {})
            repo = str(meta.get("repo_name") or meta.get("repository") or meta.get("language") or "misc_code").strip()
            fpath = str(meta.get("path") or meta.get("filename") or f"file_{idx}.src").strip()
            idx += 1

            # ~50% keep clean standalone files (4K-16K), ~50% pack by repository (32K-128K!)
            if (idx % 2 == 0) and len(raw) <= 60_000:
                piece = f"# Repo: {repo} | File: {fpath}\n{raw.strip()}\n"
                if repo_sz[repo] + len(piece) > max_repo_bytes and repo_buf[repo]:
                    _emit_doc("\n".join(repo_buf.pop(repo)))
                    repo_sz.pop(repo, None)
                repo_buf[repo].append(piece)
                repo_sz[repo] += len(piece)
                if repo_sz[repo] >= target_repo_bytes:
                    _emit_doc("\n".join(repo_buf.pop(repo)))
                    repo_sz.pop(repo, None)
                # Bound memory if too many small repos accumulate
                if len(repo_buf) > 512:
                    oldest_k = max(repo_sz, key=repo_sz.get)
                    _emit_doc("\n".join(repo_buf.pop(oldest_k)))
                    repo_sz.pop(oldest_k, None)
            else:
                _emit_doc(f"# File: {fpath}\n{raw.strip()}")

            if len(batch) >= 64:
                yield batch
                batch = []

    # Flush remaining multi-file buffers
    for rk in list(repo_buf.keys()):
        if repo_buf[rk]:
            _emit_doc("\n".join(repo_buf.pop(rk)))
            if len(batch) >= 64:
                yield batch
                batch = []
    if batch:
        yield batch


def iter_wikisource_volumes(pq_path: Path, lang: str, max_vol_bytes: int = 480_000):
    """
    Aggregates chapter pages (`title.split('/')[0]`) from `wikimedia/wikisource` into full
    uncut 64K-128K+ multi-chapter books! Directly patches Non-EN 64K-128K book scarcity.
    """
    pf = pq.ParquetFile(pq_path)
    vol_pages: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    try:
        cols = [c for c in ("title", "text") if c in pf.schema.names]
        if "text" not in cols:
            return
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            texts = tbl.column("text").to_pylist()
            titles = tbl.column("title").to_pylist() if "title" in cols else [f"doc_{rg}_{i}" for i in range(len(texts))]
            for title, raw in zip(titles, texts):
                if not isinstance(raw, str) or len(raw) < 220:
                    continue
                t = str(title or "").strip()
                base = t.split("/")[0].strip() if "/" in t else t
                vol_pages[base or "untitled"].append((t, raw))
    finally:
        pf.close()

    batch: list[str] = []
    for base, chapters in vol_pages.items():
        chapters.sort(key=lambda x: x[0])
        cur_parts: list[str] = []
        cur_b = 0
        for ch_title, raw in chapters:
            sec = f"## {ch_title}\n\n{raw.strip()}\n\n"
            sb = len(sec.encode("utf-8", errors="ignore"))
            if cur_parts and cur_b + sb > max_vol_bytes:
                joined = f"# {base}\n\n" + "".join(cur_parts)
                cl = b103.fast_v4_clean(joined, lang)
                if cl:
                    batch.append(cl)
                cur_parts = [sec]
                cur_b = sb
            else:
                cur_parts.append(sec)
                cur_b += sb
            if len(batch) >= 32:
                yield batch
                batch = []
        if cur_parts:
            joined = f"# {base}\n\n" + "".join(cur_parts)
            cl = b103.fast_v4_clean(joined, lang)
            if cl:
                batch.append(cl)
            if len(batch) >= 32:
                yield batch
                batch = []
    if batch:
        yield batch


def iter_opus_ar_zh(pq_path: Path):
    """Streams `Helsinki-NLP/opus-100/ar-zh` rotating direction 50/50 ([AR]->[ZH] & [ZH]->[AR])."""
    pf = pq.ParquetFile(pq_path)
    try:
        if "translation" not in pf.schema_arrow.names:
            return
        buf_pairs: list[str] = []
        batch: list[str] = []
        flip = 0
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=["translation"])
            for row in tbl.column("translation").to_pylist():
                if not isinstance(row, dict):
                    continue
                ar = (row.get("ar") or "").strip()
                zh = (row.get("zh") or "").strip()
                if len(ar) < 15 or len(zh) < 10 or "\ufffd" in ar or "\ufffd" in zh:
                    continue
                if flip % 2 == 0:
                    buf_pairs.append(f"[AR] {ar}\n[ZH] {zh}")
                else:
                    buf_pairs.append(f"[ZH] {zh}\n[AR] {ar}")
                flip += 1
                if len(buf_pairs) >= 40:
                    batch.append("\n\n".join(buf_pairs))
                    buf_pairs = []
                    if len(batch) >= 32:
                        yield batch
                        batch = []
        if buf_pairs:
            batch.append("\n\n".join(buf_pairs))
        if batch:
            yield batch
    finally:
        pf.close()


def iter_filtered_docs(
    local_p: Path,
    kind: str,
    lang: str,
    min_chars: int = 240,
    filter_fn=None,
):
    """Generic streaming iterator for Parquet / JSONL.GZ / Dolma .json.gz with optional domain filter."""
    if kind == "stackv2_multifile":
        yield from iter_stackv2_multifile_repos(local_p)
        return
    if kind == "wikisource_vol":
        yield from iter_wikisource_volumes(local_p, lang)
        return
    if kind == "opus_ar_zh":
        yield from iter_opus_ar_zh(local_p)
        return
    if kind == "jsonl_gz":
        batch: list[str] = []
        with gzip.open(local_p, "rt", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                try:
                    obj = json.loads(s)
                except Exception:
                    continue
                raw = obj.get("text") or obj.get("content") or ""
                if not isinstance(raw, str) or len(raw) < min_chars:
                    continue
                if filter_fn is not None and not filter_fn(raw):
                    continue
                cl = b103.fast_v4_clean(raw, lang)
                if cl:
                    batch.append(cl)
                    if len(batch) >= 64:
                        yield batch
                        batch = []
        if batch:
            yield batch
        return

    # Default: Parquet
    pf = pq.ParquetFile(local_p)
    try:
        tcol = next((c for c in ("text", "content", "body", "article", "document") if c in pf.schema.names), None)
        if not tcol:
            return
        batch = []
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[tcol])
            for raw in tbl.column(tcol).to_pylist():
                if not isinstance(raw, str) or len(raw) < min_chars:
                    continue
                if filter_fn is not None and not filter_fn(raw):
                    continue
                cl = b103.fast_v4_clean(raw, lang)
                if cl:
                    batch.append(cl)
                    if len(batch) >= 256:
                        yield batch
                        batch = []
        if batch:
            yield batch
    finally:
        pf.close()


# ---------------------------------------------------------------------------
# Wave 7 & Wave 8 Exact Specifications (Live-Verified UNGATED Human Corpora!)
# ---------------------------------------------------------------------------
def build_v35_specs() -> dict:
    """
    Exact Plan v3.5 (+10.50B tok98 / 10.87B raw65 -> ~9.78 GiB Zstd-15):
      - 04l_math_6lang_hq (3.62B raw65 = +3.50B tok98):
          EN 1.30B (FineMath-4plus 0.70B + OpenWebMath 0.30B + arXiv math 0.30B)
          Non-EN 2.32B raw65 (AR 0.51B, KO 0.46B, JA 0.47B, ZH 0.50B, ID 0.38B) via Single-Pass Router!
      - 04m_code_6lang_hq (4.10B raw65 = +4.00B tok98):
          EN/Code 2.40B (StackV2-Edu multi-file 32K-128K 1.80B + GitHub Archive 0.60B)
          Non-EN 1.70B raw65 (AR 0.37B, KO 0.34B, JA 0.35B, ZH 0.36B, ID 0.28B) via Single-Pass Router!
      - 04n_books_stem_6lang_hq (3.15B raw65 = +3.00B tok98):
          Books 64K-128K (1.58B raw65): Wikisource 5L non-EN + DOAB + long-doc HPLT2.0
          STEM/Med/Law   (1.57B raw65): PubMed + peS2o + LibreTexts + CaseLaw + Regulations + Wikipedia 5L + OPUS ar-zh
    """
    return {
        "wave7_en_math": [
            {"repo": "HuggingFaceTB/finemath", "subdir": "finemath-4plus", "lang": "en", "dom": "math_reasoning", "cum_cap": int(0.70 * B), "min_chars": 240},
            {"repo": "open-web-math/open-web-math", "subdir": "data", "lang": "en", "dom": "math_reasoning", "cum_cap": int(1.00 * B), "min_chars": 240},
            {"repo": "common-pile/arxiv_papers_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "math_reasoning", "filter": "math", "cum_cap": int(1.30 * B), "min_chars": 300},
        ],
        "wave7_en_code": [
            {"repo": "common-pile/stackv2_edu_filtered", "subdir": "", "ext": ".json.gz", "kind": "stackv2_multifile", "lang": "en", "dom": "code_docs", "cum_cap": int(1.80 * B), "min_chars": 200},
            {"repo": "common-pile/github_archive_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "code_docs", "cum_cap": int(2.40 * B), "min_chars": 220},
        ],
        # Single-Pass Non-EN Math + Code Router (1x download feeds BOTH 04l_math & 04m_code!)
        "wave7_non_en_single_pass": [
            {
                "lang": "ar", "math_quota": int(0.51 * B), "code_quota": int(0.37 * B),
                "sources": [
                    {"repo": "wikimedia/wikipedia", "subdir": "20231101.ar"},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_5", "offset": 60},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_4", "offset": 100},
                    {"repo": "ClusterlabAi/101_billion_arabic_words_dataset", "subdir": "data", "offset": 380},
                ],
            },
            {
                "lang": "ko", "math_quota": int(0.46 * B), "code_quota": int(0.34 * B),
                "sources": [
                    {"repo": "wikimedia/wikipedia", "subdir": "20231101.ko"},
                    {"repo": "minpeter/fineweb-2-edu-korean-score-2", "subdir": "data", "offset": 85},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "kor_Hang", "offset": 260},
                ],
            },
            {
                "lang": "ja", "math_quota": int(0.47 * B), "code_quota": int(0.35 * B),
                "sources": [
                    {"repo": "wikimedia/wikipedia", "subdir": "20231101.ja"},
                    {"repo": "hotchpotch/fineweb-2-edu-japanese", "subdir": "data", "offset": 160},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "jpn_Jpan_5"},
                ],
            },
            {
                "lang": "zh", "math_quota": int(0.50 * B), "code_quota": int(0.36 * B),
                "sources": [
                    {"repo": "opencsg/Fineweb-Edu-Chinese-V2.1", "subdir": "4_5", "offset": 300},
                    {"repo": "wikimedia/wikipedia", "subdir": "20231101.zh"},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "zho_Hans_5"},
                ],
            },
            {
                "lang": "id", "math_quota": int(0.38 * B), "code_quota": int(0.28 * B),
                "sources": [
                    {"repo": "wikimedia/wikipedia", "subdir": "20231101.id"},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_4", "offset": 120},
                    {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_3", "offset": 120},
                    {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/ind_Latn/train", "offset": 27},
                ],
            },
        ],
        # Wave 8: Books 64K-128K Non-EN (Wikisource + DOAB) + Peer-Reviewed Sci/Med/Law + Wiki 5L + OPUS ar-zh
        "wave8_books_stem": [
            # 8A: Full uncut Books 64K-128K+ (~1.58B raw65)
            {"repo": "wikimedia/wikisource", "subdir": "20231201.zh", "kind": "wikisource_vol", "lang": "zh", "dom": "books_literature", "src_quota": int(0.44 * B)},
            {"repo": "wikimedia/wikisource", "subdir": "20231201.ar", "kind": "wikisource_vol", "lang": "ar", "dom": "books_literature", "src_quota": int(0.36 * B)},
            {"repo": "wikimedia/wikisource", "subdir": "20231201.ko", "kind": "wikisource_vol", "lang": "ko", "dom": "books_literature", "src_quota": int(0.26 * B)},
            {"repo": "wikimedia/wikisource", "subdir": "20231201.ja", "kind": "wikisource_vol", "lang": "ja", "dom": "books_literature", "src_quota": int(0.11 * B)},
            {"repo": "wikimedia/wikisource", "subdir": "20231201.id", "kind": "wikisource_vol", "lang": "id", "dom": "books_literature", "src_quota": int(0.03 * B)},
            {"repo": "common-pile/doab_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "books_literature", "src_quota": int(0.25 * B), "min_chars": 500},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_4", "offset": 150, "lang": "id", "dom": "books_literature", "src_quota": int(0.07 * B), "min_chars": 16000},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_5", "offset": 130, "lang": "ar", "dom": "books_literature", "src_quota": int(0.06 * B), "min_chars": 16000},
            # 8B: Peer-Reviewed EN Sci/Med/Law (~0.75B raw65)
            {"repo": "common-pile/pubmed_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "medicine_applied", "src_quota": int(0.25 * B), "min_chars": 400},
            {"repo": "common-pile/peS2o_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "natural_sciences", "src_quota": int(0.20 * B), "min_chars": 400},
            {"repo": "common-pile/libretexts_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "natural_sciences", "src_quota": int(0.08 * B), "min_chars": 300},
            {"repo": "common-pile/caselaw_access_project_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "dom": "social_law_finance", "src_quota": int(0.12 * B), "min_chars": 400},
            {"repo": "common-pile/regulations", "subdir": "v0", "ext": ".jsonl.gz", "kind": "jsonl_gz", "lang": "en", "dom": "social_law_finance", "src_quota": int(0.10 * B), "min_chars": 300},
            # 8C: Non-EN Encyclopedic STEM/Med/Law (Wikipedia 5L ~0.78B raw65) + OPUS ar-zh (~0.04B)
            {"repo": "wikimedia/wikipedia", "subdir": "20231101.ar", "lang": "ar", "dom": "natural_sciences", "filter": "stem_med_law", "src_quota": int(0.16 * B), "min_chars": 300},
            {"repo": "wikimedia/wikipedia", "subdir": "20231101.ko", "lang": "ko", "dom": "natural_sciences", "filter": "stem_med_law", "src_quota": int(0.16 * B), "min_chars": 300},
            {"repo": "wikimedia/wikipedia", "subdir": "20231101.ja", "lang": "ja", "dom": "natural_sciences", "filter": "stem_med_law", "src_quota": int(0.16 * B), "min_chars": 300},
            {"repo": "wikimedia/wikipedia", "subdir": "20231101.zh", "lang": "zh", "dom": "natural_sciences", "filter": "stem_med_law", "src_quota": int(0.16 * B), "min_chars": 300},
            {"repo": "wikimedia/wikipedia", "subdir": "20231101.id", "lang": "id", "dom": "natural_sciences", "filter": "stem_med_law", "src_quota": int(0.14 * B), "min_chars": 300},
            {"repo": "Helsinki-NLP/opus-100", "subdir": "ar-zh", "kind": "opus_ar_zh", "lang": "ar", "dom": "unknown_other", "src_quota": int(0.04 * B)},
        ],
    }


def _save_state(state_path: Path, state: dict) -> None:
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_single_writer_sources(
    branch_name: str,
    writer: tze.TokZstShardWriter,
    prefix: str,
    sources: list[dict],
    out_root: Path,
    tmp_dir: Path,
    cache_dir: Path,
    enc: tze.FastBpeEncoder,
    stager: b103.Staging13DExporter,
    state: dict,
    state_path: Path,
) -> None:
    done_files: set[str] = set(state.setdefault("completed_files", {}).get(branch_name, []))
    src_toks: dict[str, int] = dict(state.setdefault("src_tokens", {}).get(branch_name, {}))

    for idx, src in enumerate(sources):
        if writer.disk_floor_hit:
            break
        repo = src["repo"]
        subdir = src.get("subdir", "")
        ext = src.get("ext", ".parquet")
        kind = src.get("kind", "parquet")
        lang = src["lang"]
        dom = src["dom"]
        flt_name = src.get("filter")
        flt_fn = is_math_doc if flt_name == "math" else (is_code_doc if flt_name == "code" else (is_stem_med_law_doc if flt_name == "stem_med_law" else None))
        skey = f"{idx:02d}:{repo}/{subdir}"
        src_quota = int(src.get("src_quota", 0))
        cum_cap = int(src.get("cum_cap", 0))

        cur_tot = writer.total_tokens + len(writer.buf_u16) // 2
        if cum_cap > 0 and cur_tot >= cum_cap:
            print(f"  [SKIP] {skey} reached cum_cap={cum_cap/1e9:.2f}B", flush=True)
            continue
        if src_quota > 0 and src_toks.get(skey, 0) >= src_quota:
            print(f"  [SKIP] {skey} reached src_quota={src_quota/1e9:.2f}B", flush=True)
            continue

        matched = b103.list_hf_subdir_cached(repo, subdir, cache_dir, ext=ext)
        if src.get("offset"):
            matched = matched[src["offset"]:]
        pending = [f for f in matched if f"{skey}::{f}" not in done_files]
        if not pending:
            print(f"  [SKIP] {skey} no pending files ({len(matched)} total)", flush=True)
            continue

        need_b = (cum_cap - cur_tot) if cum_cap > 0 else (src_quota - src_toks.get(skey, 0))
        print(f"  [SRC] {skey} ({lang}/{dom}) | pending={len(pending)}/{len(matched)} | need={need_b/1e9:.2f}B raw65", flush=True)

        def stop_fn() -> bool:
            if writer.disk_floor_hit:
                return True
            ct = writer.total_tokens + len(writer.buf_u16) // 2
            if cum_cap > 0 and ct >= cum_cap:
                return True
            if src_quota > 0 and src_toks.get(skey, 0) >= src_quota:
                return True
            return False

        for fn, local_p, cleanup_p in tze.iter_prefetched_hf_files(repo, pending, tmp_dir, prefix, stop_fn):
            if stop_fn():
                tze.safe_unlink(cleanup_p)
                break
            before_f = writer.total_tokens + len(writer.buf_u16) // 2
            gen = None
            try:
                gen = iter_filtered_docs(local_p, kind=kind, lang=lang, min_chars=src.get("min_chars", 240), filter_fn=flt_fn)
                for batch in gen:
                    if stop_fn():
                        break
                    for d in batch:
                        st_dom = classify_wave8_dom(d, dom) if flt_name == "stem_med_law" else dom
                        stager.maybe_save(d, lang, st_dom)
                    raw_u16, _, kept, dups, _ = enc.encode_docs(batch, min_bytes=160, max_bytes=600_000)
                    if raw_u16:
                        before_b = writer.total_tokens + len(writer.buf_u16) // 2
                        eff_cap = None
                        if cum_cap > 0:
                            eff_cap = cum_cap
                        if src_quota > 0:
                            rem = max(0, src_quota - src_toks.get(skey, 0))
                            eff_cap = min(eff_cap, before_b + rem) if eff_cap is not None else (before_b + rem)
                        _, ok = writer.append_u16_bytes(raw_u16, max_tokens_cap=eff_cap)
                        after_b = writer.total_tokens + len(writer.buf_u16) // 2
                        src_toks[skey] = src_toks.get(skey, 0) + max(0, after_b - before_b)
                        writer.docs_written += kept
                        writer.dups_skipped += dups
                        if not ok:
                            break
            except Exception as e:
                print(f"  [WARN] {repo}/{fn}: {type(e).__name__}: {e}", flush=True)
            finally:
                if gen is not None:
                    try:
                        gen.close()
                    except Exception:
                        pass
                gc.collect()
                tze.safe_unlink(cleanup_p)

            after_f = writer.total_tokens + len(writer.buf_u16) // 2
            if not stop_fn():
                done_files.add(f"{skey}::{fn}")
                state["completed_files"][branch_name] = sorted(done_files)
            state["src_tokens"][branch_name] = src_toks
            _save_state(state_path, state)
            print(
                f"    +{(after_f-before_f)/1e6:6.1f}M | {branch_name}: {after_f/1e9:6.3f}B | "
                f"free_D={shutil.disk_usage(out_root).free/GB:5.2f} GiB | {Path(fn).name}",
                flush=True,
            )


def run_single_pass_non_en_math_code(
    lang_specs: list[dict],
    writer_math: tze.TokZstShardWriter,
    writer_code: tze.TokZstShardWriter,
    out_root: Path,
    tmp_dir: Path,
    cache_dir: Path,
    enc: tze.FastBpeEncoder,
    stager: b103.Staging13DExporter,
    state: dict,
    state_path: Path,
) -> None:
    """Single-Pass Multi-Branch Router: downloads each non-EN Parquet ONCE and feeds BOTH Math & Code!"""
    sp_state = state.setdefault("single_pass_tokens", {})
    sp_done = state.setdefault("single_pass_done_files", {})

    for lspec in lang_specs:
        if writer_math.disk_floor_hit or writer_code.disk_floor_hit:
            break
        lang = lspec["lang"]
        m_quota = int(lspec["math_quota"])
        c_quota = int(lspec["code_quota"])
        lt = sp_state.setdefault(lang, {"math": 0, "code": 0})
        done_set = set(sp_done.get(lang, []))

        print(
            f"\n=== SINGLE-PASS NON-EN ({lang.upper()}) | math={lt['math']/1e9:.3f}/{m_quota/1e9:.2f}B | "
            f"code={lt['code']/1e9:.3f}/{c_quota/1e9:.2f}B | free_D={shutil.disk_usage(out_root).free/GB:.2f} GiB ===",
            flush=True,
        )
        if lt["math"] >= m_quota and lt["code"] >= c_quota:
            print(f"  [SKIP] {lang.upper()} already satisfied both math & code quotas!", flush=True)
            continue

        for src in lspec["sources"]:
            if (lt["math"] >= m_quota and lt["code"] >= c_quota) or writer_math.disk_floor_hit or writer_code.disk_floor_hit:
                break
            repo = src["repo"]
            subdir = src.get("subdir", "")
            matched = b103.list_hf_subdir_cached(repo, subdir, cache_dir, ext=".parquet")
            if src.get("offset"):
                matched = matched[src["offset"]:]
            pending = [f for f in matched if f"{repo}::{f}" not in done_set]
            if not pending:
                continue

            print(f"  [SP-SRC] {repo}/{subdir} ({lang}) | pending={len(pending)}/{len(matched)}", flush=True)

            def stop_fn() -> bool:
                return (
                    writer_math.disk_floor_hit
                    or writer_code.disk_floor_hit
                    or (lt["math"] >= m_quota and lt["code"] >= c_quota)
                )

            for fn, local_p, cleanup_p in tze.iter_prefetched_hf_files(repo, pending, tmp_dir, f"sp_{lang}", stop_fn):
                if stop_fn():
                    tze.safe_unlink(cleanup_p)
                    break
                m0, c0 = lt["math"], lt["code"]
                pf = None
                try:
                    pf = pq.ParquetFile(local_p)
                    tcol = next((c for c in ("text", "content", "body", "article") if c in pf.schema.names), None)
                    if tcol:
                        m_batch: list[str] = []
                        c_batch: list[str] = []

                        def _flush_pair():
                            nonlocal m_batch, c_batch
                            if m_batch and lt["math"] < m_quota and not writer_math.disk_floor_hit:
                                for d in m_batch:
                                    stager.maybe_save(d, lang, "math_reasoning")
                                raw_u16, _, kept, dups, _ = enc.encode_docs(m_batch, min_bytes=160, max_bytes=600_000)
                                if raw_u16:
                                    b0 = writer_math.total_tokens + len(writer_math.buf_u16) // 2
                                    cap = b0 + max(0, m_quota - lt["math"])
                                    writer_math.append_u16_bytes(raw_u16, max_tokens_cap=cap)
                                    b1 = writer_math.total_tokens + len(writer_math.buf_u16) // 2
                                    lt["math"] += max(0, b1 - b0)
                                    writer_math.docs_written += kept
                                    writer_math.dups_skipped += dups
                            m_batch = []
                            if c_batch and lt["code"] < c_quota and not writer_code.disk_floor_hit:
                                for d in c_batch:
                                    stager.maybe_save(d, lang, "code_docs")
                                raw_u16, _, kept, dups, _ = enc.encode_docs(c_batch, min_bytes=160, max_bytes=600_000)
                                if raw_u16:
                                    b0 = writer_code.total_tokens + len(writer_code.buf_u16) // 2
                                    cap = b0 + max(0, c_quota - lt["code"])
                                    writer_code.append_u16_bytes(raw_u16, max_tokens_cap=cap)
                                    b1 = writer_code.total_tokens + len(writer_code.buf_u16) // 2
                                    lt["code"] += max(0, b1 - b0)
                                    writer_code.docs_written += kept
                                    writer_code.dups_skipped += dups
                            c_batch = []

                        for rg in range(pf.num_row_groups):
                            if stop_fn():
                                break
                            tbl = pf.read_row_group(rg, columns=[tcol])
                            for raw in tbl.column(tcol).to_pylist():
                                if not isinstance(raw, str) or len(raw) < 220:
                                    continue
                                want_m = lt["math"] < m_quota and is_math_doc(raw)
                                want_c = (not want_m) and lt["code"] < c_quota and is_code_doc(raw)
                                if not want_m and not want_c:
                                    continue
                                cl = b103.fast_v4_clean(raw, lang)
                                if not cl:
                                    continue
                                if want_m:
                                    m_batch.append(cl)
                                else:
                                    c_batch.append(cl)
                                if len(m_batch) >= 128 or len(c_batch) >= 128:
                                    _flush_pair()
                        _flush_pair()
                except Exception as e:
                    print(f"  [WARN] SP {repo}/{fn}: {type(e).__name__}: {e}", flush=True)
                finally:
                    if pf is not None:
                        try:
                            pf.close()
                        except Exception:
                            pass
                    gc.collect()
                    tze.safe_unlink(cleanup_p)

                if not stop_fn():
                    done_set.add(f"{repo}::{fn}")
                    sp_done[lang] = sorted(done_set)
                _save_state(state_path, state)
                print(
                    f"    +{((lt['math']-m0)/1e6):5.1f}M math, +{((lt['code']-c0)/1e6):5.1f}M code | "
                    f"{lang}: M={lt['math']/1e9:.3f}/{m_quota/1e9:.2f}B C={lt['code']/1e9:.3f}/{c_quota/1e9:.2f}B | "
                    f"free_D={shutil.disk_usage(out_root).free/GB:5.2f} GiB | {Path(fn).name}",
                    flush=True,
                )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", type=str, default="7,8", help="Comma-separated waves to run (7,8)")
    ap.add_argument("--out_root", type=Path, default=Path(r"D:\transformer_175b_data\corpus_opsi1_103b"))
    ap.add_argument("--tmp_dir", type=Path, default=Path(r"C:\Users\naufa\.gemini\antigravity\brain\8b379c01-9a4b-4f73-b9c1-4eb4099c4134\scratch\dl_tmp_opsi1"))
    ap.add_argument("--stage_dir", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\opsi1_staging_13d"))
    ap.add_argument("--min_free_gb", type=float, default=12.0, help="Hard Disk D: safety floor (GiB)")
    args = ap.parse_args()

    wanted = {int(x.strip()) for x in args.waves.split(",") if x.strip()}
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_root / ".tree_cache"
    state_path = args.out_root / "state_v35_patch.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}

    print(
        f"=== BUILD PLAN v3.5 5-DOMAIN PATCH (WAVES {sorted(wanted)}) | "
        f"free_D={shutil.disk_usage(args.out_root).free/GB:.2f} GiB | guard={args.min_free_gb:.1f} GiB ===",
        flush=True,
    )

    dll_path = Path(r"D:\transformer_175b_data\bin\fast_bpe_zst.dll")
    vocab_dir = Path(r"D:\transformer_175b_data\tokenizer_v10_65k")
    vocab_bin = vocab_dir / "bpe_v10_65k.bin"
    bloom_path = args.tmp_dir / "bloom_opsi1_103b.bin"
    holdout_probes = tze.collect_holdout_probes(Path(r"C:\Users\naufa\Documents\transformer_1b_cuda"))

    enc = tze.FastBpeEncoder(
        dll_path=dll_path,
        bpe_bin_path=vocab_bin,
        vocab_dir=vocab_dir,
        bloom_path=bloom_path,
        bloom_bytes=1_200_000_000,
        num_threads=4,
        holdout_probes=holdout_probes,
    )
    stager = b103.Staging13DExporter(args.stage_dir)
    min_free_bytes = int(args.min_free_gb * GB)
    specs = build_v35_specs()
    t0 = time.time()

    summary = {}
    try:
        if 7 in wanted:
            w_math = tze.TokZstShardWriter(args.out_root / "04l_math_6lang_hq", "04l", enc.vocab_size, args.out_root, min_free_bytes, zstd_level=15, zstd_threads=2)
            w_code = tze.TokZstShardWriter(args.out_root / "04m_code_6lang_hq", "04m", enc.vocab_size, args.out_root, min_free_bytes, zstd_level=15, zstd_threads=2)
            try:
                print("\n=== WAVE 7A-EN: 04l_math_6lang_hq (FineMath-4plus + OpenWebMath + arXiv math) ===", flush=True)
                run_single_writer_sources("04l_math_6lang_hq", w_math, "04l", specs["wave7_en_math"], args.out_root, args.tmp_dir, cache_dir, enc, stager, state, state_path)
                print("\n=== WAVE 7B-EN: 04m_code_6lang_hq (StackV2-Edu Multi-File 32K-128K + GitHub Archive) ===", flush=True)
                run_single_writer_sources("04m_code_6lang_hq", w_code, "04m", specs["wave7_en_code"], args.out_root, args.tmp_dir, cache_dir, enc, stager, state, state_path)
                print("\n=== WAVE 7-NON-EN: SINGLE-PASS ROUTER (AR/KO/JA/ZH/ID -> 04l_math + 04m_code) ===", flush=True)
                run_single_pass_non_en_math_code(specs["wave7_non_en_single_pass"], w_math, w_code, args.out_root, args.tmp_dir, cache_dir, enc, stager, state, state_path)
            finally:
                w_math.flush_tail_and_close()
                w_code.flush_tail_and_close()
                enc.flush()
            summary["04l_math_6lang_hq"] = {"tokens": w_math.total_tokens, "gb": round(w_math.total_comp_bytes / GB, 3), "floor_hit": w_math.disk_floor_hit}
            summary["04m_code_6lang_hq"] = {"tokens": w_code.total_tokens, "gb": round(w_code.total_comp_bytes / GB, 3), "floor_hit": w_code.disk_floor_hit}

        if 8 in wanted:
            w_bs = tze.TokZstShardWriter(args.out_root / "04n_books_stem_6lang_hq", "04n", enc.vocab_size, args.out_root, min_free_bytes, zstd_level=15, zstd_threads=2)
            try:
                print("\n=== WAVE 8: 04n_books_stem_6lang_hq (Wikisource 5L 64K-128K + DOAB + PubMed/peS2o/CaseLaw + Wiki 5L) ===", flush=True)
                run_single_writer_sources("04n_books_stem_6lang_hq", w_bs, "04n", specs["wave8_books_stem"], args.out_root, args.tmp_dir, cache_dir, enc, stager, state, state_path)
            finally:
                w_bs.flush_tail_and_close()
                enc.flush()
            summary["04n_books_stem_6lang_hq"] = {"tokens": w_bs.total_tokens, "gb": round(w_bs.total_comp_bytes / GB, 3), "floor_hit": w_bs.disk_floor_hit}
    finally:
        stager.close()
        enc.close()
        for pat in ("*.parquet*", "*.jsonl.gz*", "*.json.gz*"):
            for f in args.tmp_dir.glob(pat):
                tze.safe_unlink(f)

    manifest = {
        "plan_version": "v3.5_260b_128k",
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t0, 1),
        "waves": sorted(wanted),
        "d_free_gib": round(shutil.disk_usage(args.out_root).free / GB, 2),
        "branches": summary,
    }
    (args.out_root / "manifest_v35_patch.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== PLAN v3.5 WAVE 7-8 PATCH COMPLETE | free_D={manifest['d_free_gib']:.2f} GiB | {(time.time()-t0)/3600:.2f}h ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
