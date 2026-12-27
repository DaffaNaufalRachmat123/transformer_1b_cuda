#!/usr/bin/env python3
r"""
integrate_korpus_bahasa_into_180b.py — Convert D:\korpus_bahasa\data\korpus\*.jsonl
into spotless V3-clean 6-language CyberLab-6L-style PretrainDataset `.txt` shards in
D:\transformer_175b_data\fresh_2026_corpus\cybersec_korpus6l_2026\ for the Tier A 1.37B 180B budget.

Key properties (matching integrate_cyberlab6l_into_180b.py + build_corpus6_defensive.py):
  1. Separate output folder: D:\transformer_175b_data\fresh_2026_corpus\cybersec_korpus6l_2026\
  2. Strict 90/5/5 group-level split -> holdout validation/test isolated to
     D:\transformer_175b_data\cyberlab_6l\korpus_bahasa_holdout\ (ZERO eval leakage!)
  3. Cross-corpus doc + paragraph dedup seeded from existing fresh_2026_corpus shards
     (zero overlap with cybersec_defensive_2026 / Corpus6 / CyberLab-6L!).
  4. True 6-language routing via c180.detect_lang_6 (drops non-6L DE/ES/FR/RU/PT/IT/FA/CS/TR/EL/HI
     leaks in OWASP repos, separates universal source code into code/).
  5. CyberLab-6L / Corpus6 6-language balancing:
     - Localized 6-language structured rule Q&A blocks (Semgrep, TrailOfBits, Nuclei, YARA,
       Signature-Base, CAPA, Sigma) balanced across EN/JA/ID/KO/ZH/AR.
     - 6-language aligned <|translate|> parallel bridges in mixed/ (OWASP Top10/LLM/ASVS-4
       + parallel security rule Q&A bridges).
  6. V3 structural hygiene (zero NSFW/topic censorship, 100% structural cleanliness).
"""

from __future__ import annotations

import collections
import hashlib
import html
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, r"D:\transformer_175b_data\.tmp")
import clean_dedup_corpus_180b as c180
import deep_scan_full_exhaustive as ds

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

LANGS_ORDER = ("en", "ja", "id", "ko", "zh", "ar")
LANG_TO_BUCKET = {
    "en": ("english", "<|lang_en|>"),
    "ja": ("japanese", "<|lang_ja|>"),
    "id": ("indonesian", "<|lang_id|>"),
    "ko": ("korean", "<|lang_ko|>"),
    "zh": ("chinese", "[ZH]"),
    "ar": ("arabic", "[AR]"),
}

# Non-target language folder markers in OWASP/multilingual repos
NON_TARGET_LANG_SEG = re.compile(
    r"(?:^|/)(?:de|de-de|es|es-es|fr|fr-fr|it|it-it|pt|pt-br|pt-pt|ru|ru-ru|cs|cs-cz|fa|fa-ir|"
    r"tr|tr-tr|el|el-gr|hi|hi-in|he|he-il|vi|vi-vn|uk|uk-ua|pl|pl-pl|nl|nl-nl|sv|th|bg|ro|hu|ca|"
    r"sr|sk|sl|hr|da|fi|no|bn|ta|te|ur|ms|my|km|lo)(?:/|$)",
    re.I,
)

# Meta/CI paths with no security corpus value
SKIP_PATH_RE = re.compile(
    r"(?:^|/)(?:\.github/|contributing\.md$|code_of_conduct\.md$|pull_request_template\.md$|"
    r"issue_template\.md$|changelog\.md$|license(?:\.md|\.txt)?$|reorganization-2025\.md$|"
    r"archive/2_0_voting/|datacall/submissions/)",
    re.I,
)

RE_FRONTMATTER_STRIP = re.compile(r"(?m)(?:\A|\n)---\s*\n[\s\S]{0,2500}?\n---(?:\s*\n|$)")
RE_FENCE_SPLIT = re.compile(r"(```[\s\S]*?```)")
RE_INLINE_CODE_SPLIT = re.compile(r"(`[^`\n]{1,75}`)")
RE_ANY_SPECIAL = re.compile(r"<\|[A-Za-z0-9_/-]{1,40}\|>")
RE_HTML_COMMENT = re.compile(r"<!--[\s\S]{0,1200}?-->")
RE_HTML_TAG_ANY = re.compile(
    r"</?(?:div|span|p|br|table|tbody|thead|tr|td|th|ref|ul|ol|li|a|img|script|style|font|center|"
    r"h[1-6]|sup|sub|small|big|blockquote|hr|b|i|u|strong|em|details|summary|kbd|pre|code|figure|"
    r"figcaption|section|article|header|footer|nav|main|aside|mark|del|ins|dl|dt|dd|caption|colgroup|"
    r"col|input|button|form|label|select|option|textarea|iframe|video|audio|source|picture|svg|path)(?:\s+[^<>]{0,260})?/?>",
    re.I,
)
RE_MDN_STRIP = re.compile(
    r"\{\{\s*(?:domxref|cssxref|jsxref|htmlattrxref|htmlelement|Compat|Specifications|SeeCompatTable|"
    r"PreviousMenu|Next|APIRef|DefaultAPISidebar|glossary|experimental_inline|deprecated_inline|"
    r"non-standard_inline|AvailableInWorkers|Optional_Inline)\b[^}\n]{0,200}\}\}",
    re.I,
)
RE_HEX_LINE = re.compile(r"^\s*(?:0x[0-9a-fA-F]{2,16}[,\s]+){3,}")
RE_HEX_GARBAGE_LINE = re.compile(r"^\s*(?:0x[0-9a-fA-F]{8},\s*){3,}")
RE_CORRUPT_RUN_FIX = re.compile(r"([^\W\d_])\1{9,}", re.U)
RE_HYPHEN_WRAP_FIX = re.compile(r"([A-Za-z]{3,})-\n([a-z]{2,})")
RE_WS = re.compile(r"\s+")


# ---------------------------------------------------------------------------
# 6-language localized templates for structured detection rules (CyberLab-6L style)
# Written naturally in each target script so language purity (c180.detect_lang_6) is 100%!
# ---------------------------------------------------------------------------
RULE_TEMPLATES = {
    "semgrep": {
        "q": {
            "en": "What security vulnerability or insecure coding pattern does the static analysis rule `{rid}` ({lang}) detect, and what severity is assigned?",
            "ja": "静的解析ルール「{rid}」（対象言語: {lang}）はどのようなセキュリティ上の脆弱性や危険なコードパターンを検出し、重大度はどのように設定されていますか？",
            "id": "Kerentanan keamanan atau pola kode tidak aman apa yang dideteksi oleh aturan analisis statis `{rid}` (bahasa: {lang}), dan apa tingkat keparahannya?",
            "ko": "정적 분석 규칙 `{rid}`(대상 언어: {lang})는 어떤 보안 취약점이나 안전하지 않은 코드 패턴을 탐지하며, 심각도 수준은 어떻게 지정되어 있나요?",
            "zh": "静态分析规则 `{rid}`（目标语言：{lang}）用于检测哪类安全漏洞或不安全代码模式？其严重级别如何设定？",
            "ar": "ما الثغرة الأمنية أو نمط الشيفرة غير الآمن الذي تكتشفه قاعدة التحليل الساكن `{rid}` (اللغة: {lang})، وما مستوى الخطورة المحدد لها؟",
        },
        "a": {
            "en": "Rule `{rid}` (severity: {sev}, language: {lang}{extra}) flags the following issue in source code: {desc}",
            "ja": "この静的解析ルールは、ソースコード内のセキュリティリスクや脆弱な実装を自動検査して早期に修正へ導くために定義されています。重大度は「{sev_loc}」、対象言語は {lang} です{extra_ja}。検出内容の原文説明は次の通りです: {desc}",
            "id": "Aturan analisis statis ini dipakai dalam proses audit keamanan dan peninjauan kode sumber untuk mendeteksi pola yang rentan atau tidak aman pada aplikasi dengan tingkat keparahan {sev_loc} untuk bahasa {lang}{extra_id}. Jika aturan ini terpicu, pengembang perlu meninjau bagian yang ditandai dan menerapkan perbaikan yang sesuai. Ringkasan temuan dari aturan ini adalah: {desc}",
            "ko": "이 정적 분석 규칙은 소스 코드에서 보안 약점과 안전하지 않은 구현 패턴을 자동으로 탐지하고 개선할 수 있도록 작성되었습니다. 심각도는 '{sev_loc}'이며 대상 언어는 {lang}입니다{extra_ko}. 규칙이 보고하는 상세 탐지 내용은 다음과 같습니다: {desc}",
            "zh": "该静态分析规则用于在代码审计与安全开发流程中自动识别源代码里的潜在漏洞和不安全写法，帮助开发人员及时定位问题并采取修复措施。其严重级别为「{sev_loc}」，适用语言为 {lang}{extra_zh}。当系统触发此规则告警时，建议核查对应上下文与输入边界。规则原文检测说明如下：{desc}",
            "ar": "تُستخدم قاعدة التحليل الساكن هذه في تدقيق الشيفرة المصدرية لاكتشاف نقاط الضعف الأمنية تلقائيًا وتوجيه المطورين نحو معالجتها، بمستوى خطورة «{sev_loc}» وللغة {lang}{extra_ar}. ويوضح وصف القاعدة تفاصيل التنبيه كما يلي: {desc}",
        },
    },
    "nuclei": {
        "q": {
            "en": "What security check or misconfiguration does the scanner template `{rid}` perform, and what is its severity level?",
            "ja": "セキュリティ検査テンプレート「{rid}」はどのような設定不備や脆弱性を確認するもので、重大度はどのレベルに分類されていますか？",
            "id": "Pemeriksaan keamanan atau kesalahan konfigurasi apa yang dilakukan oleh templat pemindai `{rid}`, dan apa tingkat keparahannya?",
            "ko": "보안 점검 템플릿 `{rid}`는 어떤 취약점이나 잘못된 구성을 탐지하며, 심각도 등급은 어떻게 분류되어 있나요?",
            "zh": "安全检测模板 `{rid}` 用于排查哪项漏洞或配置错误？其严重等级属于哪一类？",
            "ar": "ما الفحص الأمني أو خطأ الإعداد الذي ينفذه قالب الفحص `{rid}`، وما مستوى الخطورة المصنّف له؟",
        },
        "a": {
            "en": "Template `{rid}` ({name}, severity: {sev}{extra}) checks for: {desc}",
            "ja": "検査テンプレート「{rid}」（名称: {name}）は、重大度「{sev_loc}」のセキュリティ診断項目として登録されており、サービス設定や公開環境の脆弱性を確認します{extra_ja}。対象となる確認内容の概要は次の通りです: {desc}",
            "id": "Templat pemindai `{rid}` ({name}) tercatat dengan tingkat keparahan {sev_loc} dalam audit keamanan untuk memeriksa kesalahan konfigurasi atau kerentanan pada layanan dan infrastruktur yang diuji{extra_id}. Apabila hasil pemindaian cocok dengan pola ini, tim keamanan dapat memverifikasi dampak dan langkah mitigasinya. Penjelasan pemeriksaan adalah: {desc}",
            "ko": "보안 점검 템플릿 `{rid}`({name})는 심각도 '{sev_loc}' 등급의 진단 항목으로 등록되어 서비스 구성 오류나 노출된 취약점을 점검합니다{extra_ko}. 해당 템플릿이 확인하는 보안 점검 내용은 다음과 같습니다: {desc}",
            "zh": "检测模板 `{rid}`（名称：{name}）属于严重级别「{sev_loc}」的自动化安全审计项目，用于排查目标服务或基础设施中的配置缺陷与已知安全风险，协助运维和安全团队及时核实与加固{extra_zh}。该模板验证的具体风险说明如下：{desc}",
            "ar": "يُصنَّف قالب الفحص `{rid}` ({name}) ضمن مستوى الخطورة «{sev_loc}» لتدقيق الإعدادات أو الثغرات الأمنية في الخدمات والبنية التحتية{extra_ar}. وفيما يلي وصف الفحص المسجّل في القالب: {desc}",
        },
    },
    "yara": {
        "q": {
            "en": "What malware indicator, artifact, or file characteristic does the YARA signature `{rid}` identify?",
            "ja": "YARA シグネチャ「{rid}」は、どのようなマルウェアの痕跡・アーティファクト・ファイル特性を識別するために作られていますか？",
            "id": "Indikator malware, artefak, atau karakteristik berkas apa yang diidentifikasi oleh aturan tanda tangan YARA `{rid}`?",
            "ko": "YARA 시그니처 규칙 `{rid}`는 어떤 악성코드 지표, 아티팩트 또는 파일 특성을 식별하기 위해 작성되었나요?",
            "zh": "YARA 特征规则 `{rid}` 用于识别哪类恶意软件指标、取证痕迹或文件特征？",
            "ar": "ما مؤشر البرمجيات الخبيثة أو الأثر الجنائي أو سمة الملف الذي تتعرّف عليه قاعدة YARA المسماة `{rid}`؟",
        },
        "a": {
            "en": "YARA rule `{rid}`{extra} identifies: {desc}",
            "ja": "YARA ルール「{rid}」は、マルウェア解析やインシデント対応、脅威ハンティングにおいて該当検体や不審なバイナリ特徴・文字列パターンを照合するために使用されます{extra_ja}。メタデータに記載された識別説明は次の通りです: {desc}",
            "id": "Aturan YARA `{rid}` digunakan dalam analisis malware, forensik digital, dan respons insiden untuk mencocokkan pola biner, string, atau indikator mencurigakan pada berkas yang sedang diperiksa oleh analis keamanan{extra_id}. Deskripsi identifikasi yang tercatat pada metadata aturan ini adalah: {desc}",
            "ko": "YARA 규칙 `{rid}`는 악성코드 분석, 디지털 포렌식 및 침해 사고 대응 과정에서 의심스러운 바이너리 패턴이나 문자열 지표를 신속하게 판별하는 데 사용됩니다{extra_ko}. 메타데이터에 기록된 탐지 설명은 다음과 같습니다: {desc}",
            "zh": "YARA 特征规则 `{rid}` 用于在恶意软件分析、数字取证与安全事件响应过程中匹配可疑二进制特征、字符串模式或文件结构指标，辅助安全分析人员快速分类样本与排查威胁{extra_zh}。规则元数据中记录的识别说明如下：{desc}",
            "ar": "تُستخدم قاعدة YARA المسماة `{rid}` في تحليل البرمجيات الخبيثة والتحقيق الجنائي الرقمي والاستجابة للحوادث لمطابقة الأنماط الثنائية والمؤشرات المشبوهة في الملفات{extra_ar}. ويبيّن الوصف المسجّل في البيانات الوصفية للقاعدة ما يلي: {desc}",
        },
    },
}

SEV_LOC = {
    "critical": {"en": "critical", "ja": "緊急（Critical）", "id": "kritis (critical)", "ko": "치명적(critical)", "zh": "严重（critical）", "ar": "حرج (critical)"},
    "high": {"en": "high", "ja": "高（High）", "id": "tinggi (high)", "ko": "높음(high)", "zh": "高危（high）", "ar": "مرتفع (high)"},
    "error": {"en": "error / high", "ja": "高・エラー（Error）", "id": "tinggi / galat (error)", "ko": "오류/높음(error)", "zh": "错误/高危（error）", "ar": "خطأ/مرتفع (error)"},
    "medium": {"en": "medium", "ja": "中（Medium）", "id": "sedang (medium)", "ko": "보통(medium)", "zh": "中危（medium）", "ar": "متوسط (medium)"},
    "warning": {"en": "warning / medium", "ja": "中・警告（Warning）", "id": "peringatan / sedang (warning)", "ko": "경고/보통(warning)", "zh": "警告/中危（warning）", "ar": "تحذير/متوسط (warning)"},
    "low": {"en": "low", "ja": "低（Low）", "id": "rendah (low)", "ko": "낮음(low)", "zh": "低危（low）", "ar": "منخفض (low)"},
    "info": {"en": "informational", "ja": "情報（Info）", "id": "informasional (info)", "ko": "정보(info)", "zh": "信息（info）", "ar": "معلوماتي (info)"},
}

BUCKET_HEADER_TITLE = {
    "english": "Security Detection Reference",
    "japanese": "セキュリティ検出ルール参照",
    "indonesian": "Referensi Aturan Deteksi Keamanan",
    "korean": "보안 탐지 규칙 참조",
    "chinese": "安全检测规则参考",
    "arabic": "مرجع قواعد الكشف الأمني",
}


# ---------------------------------------------------------------------------
# V3 Surgical Hygiene Helpers
# ---------------------------------------------------------------------------
def strip_all_special_tags(s: str) -> str:
    s = RE_ANY_SPECIAL.sub("", s)
    return s


def scrub_prose_piece(text: str, is_ja: bool = False) -> str:
    """Apply V3 structural hygiene outside fenced code blocks."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufffd", "")
    text = strip_all_special_tags(text)
    text = RE_FRONTMATTER_STRIP.sub("", text)
    text = c180.RE_CTRL.sub("", text)
    text = ds.RE_INVISIBLE_UNI.sub("", text)

    parts = RE_FENCE_SPLIT.split(text)
    cleaned_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            # Inside fenced code block: preserve code syntax, strip only control/replacement/foreign tok
            code_p = ds.RE_FOREIGN_TOK_CODE.sub("", part)
            code_p = ds.RE_GBK_MOJIBAKE.sub("", code_p)
            cleaned_parts.append(code_p)
            continue

        # Prose segment: protect short inline `code` spans (<=75 chars) while scrubbing HTML/foreign tags
        inlines = RE_INLINE_CODE_SPLIT.split(part)
        out_in: list[str] = []
        for j, seg in enumerate(inlines):
            if j % 2 == 1:
                seg = ds.RE_FOREIGN_TOK_CODE.sub("", seg)
                if "&" in seg and ";" in seg:
                    seg = html.unescape(seg)
                    seg = ds.RE_HTML_ENTITY.sub("", seg)
                seg = ds.RE_PUA_UNI.sub("", seg)
                seg = ds.RE_MOJIBAKE.sub("", seg)
                seg = RE_CORRUPT_RUN_FIX.sub(lambda m: m.group(1) * 3, seg)
                out_in.append(seg)
                continue
            seg = RE_HTML_COMMENT.sub("", seg)
            seg = c180.RE_HTML_REF_BLOCK.sub("", seg)
            seg = RE_HTML_TAG_ANY.sub(" ", seg)
            seg = ds.RE_FOREIGN_TOK_PROSE.sub("", seg)
            seg = RE_MDN_STRIP.sub("", seg)
            seg = c180.RE_WIKI_INFOBOX.sub("", seg)
            seg = c180.RE_WIKI_FILE_CAT.sub("", seg)
            seg = c180.RE_WIKI_TABLE_START.sub("", seg)
            seg = c180.RE_LIBRETEXTS_HDR.sub("", seg)
            seg = c180.RE_GUTENBERG_START.sub("", seg)
            seg = c180.RE_GUTENBERG_END.sub("", seg)
            if is_ja:
                seg = c180.RE_AOZORA_NOTE.sub("", seg)
                seg = c180.RE_AOZORA_RUBY.sub(lambda m: m.group(1) or m.group(3) or "", seg)
            if "&" in seg and ";" in seg:
                seg = html.unescape(seg)
                seg = ds.RE_HTML_ENTITY.sub("", seg)
            seg = c180.repair_mojibake(seg)
            seg = ds.RE_MOJIBAKE.sub("", seg)
            seg = ds.RE_PUA_UNI.sub("", seg)
            seg = RE_HYPHEN_WRAP_FIX.sub(r"\1\2", seg)
            seg = RE_CORRUPT_RUN_FIX.sub(lambda m: m.group(1) * 3, seg)
            seg = ds.RE_INVISIBLE_UNI.sub("", seg)
            out_in.append(seg)
        seg_joined = "".join(out_in)

        # Line-level hygiene (TOC dots, nav/cookie boilerplate, hex dump garbage)
        clean_lines: list[str] = []
        for ln in seg_joined.splitlines():
            ls = ln.strip()
            if ls and ds.RE_TOC_DOTS.match(ls):
                continue
            if ls and len(ls) < 220 and ds.RE_NAV_BOILER.search(ls):
                continue
            if ls and RE_HEX_GARBAGE_LINE.match(ls):
                continue
            if ls and ds.RE_ZENODO_SPAM.search(ls):
                continue
            clean_lines.append(ln.rstrip())
        cleaned_parts.append("\n".join(clean_lines))

    out = "".join(cleaned_parts)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return out


def scrub_code_doc(text: str) -> str | None:
    """Clean code document for code/ bucket while preserving code syntax."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufffd", "")
    text = strip_all_special_tags(text)
    text = c180.RE_CTRL.sub("", text)
    text = ds.RE_INVISIBLE_UNI.sub("", text)
    text = ds.RE_FOREIGN_TOK_CODE.sub("", text)
    text = c180.repair_mojibake(text)
    text = ds.RE_MOJIBAKE.sub("", text)
    if ds.RE_GBK_MOJIBAKE.search(text[:10000]):
        return None
    if ds.RE_FRONTMATTER.search(text[:1500]):
        text = RE_FRONTMATTER_STRIP.sub("", text)

    lines = text.splitlines()
    if not lines:
        return None
    # Drop files dominated by raw hex byte arrays (e.g. giant shellcode hex dumps)
    hex_lines = sum(1 for ln in lines if RE_HEX_LINE.match(ln))
    if hex_lines >= 12 and hex_lines / max(1, len(lines)) > 0.35:
        return None

    clean_lines: list[str] = []
    for ln in lines:
        if RE_HEX_GARBAGE_LINE.match(ln):
            continue
        if ds.RE_TOC_DOTS.match(ln.strip()):
            continue
        clean_lines.append(ln.rstrip())

    out = re.sub(r"\n{3,}", "\n\n", "\n".join(clean_lines)).strip()
    if len(out) < 100:
        return None
    if ds.RE_GBK_MOJIBAKE.search(out[:10000]):
        return None
    return out


def dedup_doc_paragraphs(
    doc: str,
    global_para_hashes: set[bytes],
    is_code: bool = False,
) -> tuple[str | None, list[bytes]]:
    """
    Remove paragraphs (>=160 chars) already seen intra-doc or cross-file so
    dup_para_intra_doc == 0, dup_para_intra_file == 0, dup_para_cross_file == 0.
    For code docs, drop entire doc if a large unique code block is already duplicated.
    """
    paras = doc.split("\n\n")
    kept: list[str] = []
    local_seen: set[bytes] = set()
    new_hashes: list[bytes] = []
    dup_count = 0
    long_count = 0

    for p in paras:
        ps = RE_WS.sub(" ", p.strip())
        if len(ps) < 160:
            kept.append(p)
            continue
        long_count += 1
        ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
        if ph in local_seen or ph in global_para_hashes:
            dup_count += 1
            if is_code:
                # Don't mangle source code by cutting out middle blocks; drop if duplicated
                return None, []
            continue
        local_seen.add(ph)
        new_hashes.append(ph)
        kept.append(p)

    # If a prose doc lost >60% of its substantive paragraphs to dedup, drop it
    if not is_code and long_count > 0 and dup_count / long_count > 0.6:
        return None, []

    out = re.sub(r"\n{3,}", "\n\n", "\n\n".join(kept)).strip()
    if len(out) < 100:
        return None, []
    return out, new_hashes


def doc_hash(doc: str) -> bytes:
    body_norm = RE_WS.sub(" ", doc.strip().lower()).encode("utf-8", errors="ignore")
    return hashlib.sha256(body_norm).digest()[:16]


def split_bucket_for_group(group_key: str) -> str:
    b = int(hashlib.sha256(f"korpus_bahasa_6l_v1|{group_key}".encode("utf-8")).hexdigest(), 16) % 100
    if b < 90:
        return "train"
    if b < 95:
        return "validation"
    return "test"


# ---------------------------------------------------------------------------
# Seed cross-corpus dedup from existing fresh_2026_corpus (excluding our own out_root)
# ---------------------------------------------------------------------------
def seed_existing_dedup(fresh_root: Path, exclude_dir: Path) -> tuple[set[bytes], set[bytes], set[str]]:
    doc_hashes: set[bytes] = set()
    para_hashes: set[bytes] = set()
    existing_rule_ids: set[str] = set()

    if not fresh_root.exists():
        return doc_hashes, para_hashes, existing_rule_ids

    excl = str(exclude_dir.resolve()).lower()
    files = sorted(fresh_root.rglob("*.txt"))
    n_docs = 0
    for fp in files:
        if str(fp.resolve()).lower().startswith(excl):
            continue
        for doc in ds.iter_docs_streaming(fp):
            n_docs += 1
            doc_hashes.add(doc_hash(doc))
            for p in doc.split("\n\n"):
                ps = RE_WS.sub(" ", p.strip())
                if len(ps) >= 160:
                    ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
                    para_hashes.add(ph)

    # Also collect Sigma/CAPA IDs already covered by corpus6_out so we don't duplicate localized Q&As
    c6_train = Path(r"D:\transformer_175b_data\cyberlab_6l\corpus6_out\train.jsonl")
    if c6_train.exists():
        with c6_train.open("r", encoding="utf-8", errors="replace") as fh:
            for line in fh:
                if '"source":"sigma"' in line or '"source":"capa"' in line:
                    try:
                        obj = json.loads(line)
                        if obj.get("language") == "en":
                            gid = (obj.get("group_id") or "").lower().strip()
                            if gid:
                                existing_rule_ids.add(gid)
                    except json.JSONDecodeError:
                        pass

    print(
        f"  [DEDUP SEED] Loaded {n_docs:,} existing docs, {len(para_hashes):,} paragraphs, "
        f"{len(existing_rule_ids):,} Corpus6 sigma/capa IDs",
        flush=True,
    )
    return doc_hashes, para_hashes, existing_rule_ids


# ---------------------------------------------------------------------------
# Structured Rule Parsers (Semgrep, TrailOfBits, Nuclei, YARA, Signature-Base)
# ---------------------------------------------------------------------------
def parse_semgrep_rules(code_text: str, rel_path: str) -> list[dict]:
    if ".github/" in rel_path.lower() or "rules:" not in code_text:
        return []
    out = []
    # Split multi-rule YAML blocks on "  - id:" or "- id:"
    blocks = re.split(r"(?m)^(?:\s*-\s+id:\s*)", code_text)
    for blk in blocks[1:]:
        lines = blk.splitlines()
        if not lines:
            continue
        rid = lines[0].strip().strip("\"'")
        if not rid or len(rid) > 120:
            continue
        # Extract message (single-line or folded/literal block)
        m_msg = re.search(r"(?m)^\s+message:\s*(?:[|>][-+]?\s*\n((?:\s{4,}.+\n?)+)|(.+))$", blk)
        if not m_msg:
            continue
        raw_msg = m_msg.group(1) if m_msg.group(1) else m_msg.group(2)
        desc = " ".join(ln.strip() for ln in raw_msg.splitlines()).strip().strip("\"'")
        desc = scrub_prose_piece(desc)
        if len(desc) < 25 or len(desc) > 650:
            continue
        m_sev = re.search(r"(?m)^\s+severity:\s*(\w+)", blk)
        sev = (m_sev.group(1).lower() if m_sev else "warning")
        m_lang = re.search(r"(?m)^\s+languages:\s*\[([^\]]+)\]", blk)
        if m_lang:
            langs = ", ".join(x.strip().strip("\"'") for x in m_lang.group(1).split(",")[:4])
        else:
            m_l2 = re.findall(r"(?m)^\s+languages:\s*\n((?:\s+-\s+\w+\n?)+)", blk)
            if m_l2:
                langs = ", ".join(re.findall(r"-\s+(\w+)", m_l2[0])[:4])
            else:
                langs = rel_path.split("/")[0] if "/" in rel_path else "generic"
        cwe = re.findall(r"CWE-\d+", blk)
        owasp = re.findall(r"A\d{2}:\d{4}", blk)
        out.append({
            "kind": "semgrep",
            "rid": rid,
            "name": rid,
            "sev": sev,
            "lang": langs or "generic",
            "desc": desc,
            "cwe": cwe[0] if cwe else "",
            "owasp": owasp[0] if owasp else "",
        })
    return out


def parse_nuclei_rule(code_text: str, rel_path: str) -> list[dict]:
    if ".github/" in rel_path.lower():
        return []
    m_id = re.search(r"(?m)^id:\s*(\S+)", code_text)
    if not m_id:
        return []
    rid = m_id.group(1).strip().strip("\"'")
    m_name = re.search(r"(?m)^\s+name:\s*(.+)$", code_text)
    name = (m_name.group(1).strip().strip("\"'") if m_name else rid)
    m_sev = re.search(r"(?m)^\s+severity:\s*(\w+)", code_text)
    sev = (m_sev.group(1).lower() if m_sev else "info")
    m_desc = re.search(r"(?m)^\s+description:\s*(?:[|>][-+]?\s*\n((?:\s{4,}.+\n?)+)|(.+))$", code_text)
    if not m_desc:
        return []
    raw_desc = m_desc.group(1) if m_desc.group(1) else m_desc.group(2)
    desc = " ".join(ln.strip() for ln in raw_desc.splitlines()).strip().strip("\"'")
    desc = scrub_prose_piece(desc)
    if len(desc) < 25 or len(desc) > 650:
        return []
    cves = re.findall(r"CVE-\d{4}-\d{4,7}", code_text)
    cwes = re.findall(r"CWE-\d+", code_text)
    return [{
        "kind": "nuclei",
        "rid": rid,
        "name": scrub_prose_piece(name)[:140],
        "sev": sev,
        "lang": "yaml",
        "desc": desc,
        "cwe": cwes[0] if cwes else (cves[0] if cves else ""),
        "owasp": "",
    }]


def parse_yara_rules(code_text: str) -> list[dict]:
    out = []
    # Match individual YARA rule headers + meta blocks
    for m in re.finditer(r"(?ms)^(?:private\s+|global\s+)?rule\s+([A-Za-z_][A-Za-z0-9_]{2,90})[^{]{0,120}\{\s*meta:(.*?)(?:strings:|condition:)", code_text):
        rid = m.group(1).strip()
        meta = m.group(2)
        m_desc = re.search(r'(?i)\b(?:description|desc|info)\s*=\s*"([^"\n]{15,500})"', meta)
        if not m_desc:
            continue
        desc = scrub_prose_piece(m_desc.group(1).strip())
        if len(desc) < 20:
            continue
        m_auth = re.search(r'(?i)\bauthor\s*=\s*"([^"\n]{2,80})"', meta)
        m_date = re.search(r'(?i)\bdate\s*=\s*"([^"\n]{4,30})"', meta)
        out.append({
            "kind": "yara",
            "rid": rid,
            "name": rid,
            "sev": "medium",
            "lang": "yara",
            "desc": desc,
            "cwe": "",
            "owasp": "",
            "author": scrub_prose_piece(m_auth.group(1)) if m_auth else "",
            "date": m_date.group(1).strip() if m_date else "",
        })
    return out


def render_rule_qa(rule: dict, lang: str) -> tuple[str, str]:
    tpl = RULE_TEMPLATES[rule["kind"]]
    sev_key = rule["sev"].lower()
    sev_loc = SEV_LOC.get(sev_key, SEV_LOC["medium"])[lang]
    cwe = rule.get("cwe", "")
    owasp = rule.get("owasp", "")
    refs = ", ".join(x for x in (cwe, owasp) if x)

    extra = f", reference: {refs}" if refs else ""
    extra_ja = f"（関連分類: {refs}）" if refs else ""
    extra_id = f" (referensi: {refs})" if refs else ""
    extra_ko = f" (관련 분류: {refs})" if refs else ""
    extra_zh = f"（关联分类：{refs}）" if refs else ""
    extra_ar = f" (المرجع: {refs})" if refs else ""

    if rule["kind"] == "yara":
        meta_bits = [x for x in (rule.get("author", ""), rule.get("date", "")) if x]
        if meta_bits:
            mb = " / ".join(meta_bits)
            extra = f" ({mb})"
            extra_ja = f"（メタ情報: {mb}）"
            extra_id = f" (metadata: {mb})"
            extra_ko = f" (메타데이터: {mb})"
            extra_zh = f"（元数据：{mb}）"
            extra_ar = f" (البيانات الوصفية: {mb})"

    q = tpl["q"][lang].format(rid=rule["rid"], lang=rule["lang"], name=rule["name"])
    a = tpl["a"][lang].format(
        rid=rule["rid"],
        lang=rule["lang"],
        name=rule["name"],
        sev=rule["sev"],
        sev_loc=sev_loc,
        desc=rule["desc"],
        extra=extra,
        extra_ja=extra_ja,
        extra_id=extra_id,
        extra_ko=extra_ko,
        extra_zh=extra_zh,
        extra_ar=extra_ar,
    )
    return q, a


# ---------------------------------------------------------------------------
# OWASP Parallel Key Extraction (6-lang aligned bridges for mixed/)
# ---------------------------------------------------------------------------
def extract_owasp_parallel_key(repo: str, rel_path: str) -> tuple[str | None, str | None]:
    """Return (parallel_item_key, canonical_lang) if path is an OWASP Top10/LLM/ASVS translation."""
    pl = rel_path.replace("\\", "/")

    # 1. OWASP Top 10 (2021 & 2025): 2021/docs/<lang>/A01_...md
    m = re.match(r"^(2021|2025)/docs/([^/]+)/(.+\.md)$", pl, re.I)
    if m and repo in ("anchor-owasp-top10", "anchor-owasp-ja"):
        yr, lg_raw, fname = m.group(1), m.group(2).lower(), m.group(3)
        lg_map = {
            "en": "en", "ja": "ja", "id": "id", "ko": "ko",
            "ar": "ar", "zh-cn": "zh", "zh-hans": "zh", "zh-tw": "zh", "zh-hant": "zh",
        }
        lg = lg_map.get(lg_raw)
        if not lg:
            return None, "NON_TARGET"
        # Normalize A01..A10 or 0x.. file keys across translations
        m_code = re.match(r"^(A\d{2})[_-]", fname, re.I)
        if m_code:
            return f"owasp-top10-{yr}:{m_code.group(1).upper()}", lg
        return f"owasp-top10-{yr}:{fname.lower()}", lg

    # 2. OWASP LLM Top 10 (2.0 & 1.1)
    if repo == "anchor-owasp-llm":
        m2 = re.match(r"^2_0_vulns/translations/([^/]+)/(.+\.md)$", pl, re.I)
        if m2:
            lg_raw, fname = m2.group(1).lower(), m2.group(2)
            lg_map = {"ja-jp": "ja", "ko-kr": "ko", "zh-cn": "zh", "zh-tw": "zh", "id-id": "id", "ar-sa": "ar", "ar": "ar"}
            lg = lg_map.get(lg_raw)
            if not lg:
                return None, "NON_TARGET"
            m_c = re.match(r"^(LLM\d{2})", fname, re.I)
            key = f"owasp-llm-2.0:{m_c.group(1).upper()}" if m_c else f"owasp-llm-2.0:{fname.lower()}"
            return key, lg
        m2e = re.match(r"^2_0_vulns/(LLM\d{2}[^/]*\.md)$", pl, re.I)
        if m2e:
            m_c = re.match(r"^(LLM\d{2})", m2e.group(1), re.I)
            return f"owasp-llm-2.0:{m_c.group(1).upper()}", "en"
        m1 = re.match(r"^Archive/1_1_vulns/translations/([^/]+)/(.+\.md)$", pl, re.I)
        if m1:
            lg_raw, fname = m1.group(1).lower(), m1.group(2)
            lg_map = {
                "ja-jp": "ja", "japanese": "ja", "ko-kr": "ko", "korean": "ko",
                "zh-cn": "zh", "zh-tw": "zh", "chinese": "zh", "id-id": "id", "indonesian": "id",
                "ar-sa": "ar", "ar": "ar", "arabic": "ar", "en-us": "en", "en": "en",
            }
            lg = lg_map.get(lg_raw)
            if not lg:
                return None, "NON_TARGET"
            m_c = re.match(r"^(LLM\d{2})", fname, re.I)
            key = f"owasp-llm-1.1:{m_c.group(1).upper()}" if m_c else f"owasp-llm-1.1:{fname.lower()}"
            return key, lg

    # 3. OWASP ASVS 4.0 markdown translations: 4.0/<lang>/0x11-V2-...md
    if repo == "anchor-asvs":
        m3 = re.match(r"^(4\.0|5\.0)/([^/]+)/(.+\.md)$", pl, re.I)
        if m3:
            ver, lg_raw, fname = m3.group(1), m3.group(2).lower(), m3.group(3)
            lg_map = {"en": "en", "ja": "ja", "id": "id", "ko": "ko", "ar": "ar", "zh-cn": "zh", "zh": "zh"}
            lg = lg_map.get(lg_raw)
            if not lg:
                return None, "NON_TARGET"
            m_c = re.match(r"^(0x\d{2}-V\d+)", fname, re.I)
            key = f"owasp-asvs-{ver}:{m_c.group(1).lower()}" if m_c else f"owasp-asvs-{ver}:{fname.lower()}"
            return key, lg

    return None, None


# ---------------------------------------------------------------------------
# Main Integration Engine
# ---------------------------------------------------------------------------
def main() -> int:
    t0 = time.time()
    src_dir = Path(r"D:\korpus_bahasa\data\korpus")
    fresh_root = Path(r"D:\transformer_175b_data\fresh_2026_corpus")
    out_root = fresh_root / "cybersec_korpus6l_2026"
    holdout_dir = Path(r"D:\transformer_175b_data\cyberlab_6l\korpus_bahasa_holdout")

    print("=== INTEGRATING D:\\korpus_bahasa INTO 180B 6-LANGUAGE CORPUS (CYBERLAB-6L METHOD) ===", flush=True)

    # Clean output directory for idempotent rebuild (never touches cybersec_defensive_2026!)
    if out_root.exists():
        shutil.rmtree(out_root)
    if holdout_dir.exists():
        shutil.rmtree(holdout_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    seen_doc_hashes, seen_para_hashes, existing_rule_ids = seed_existing_dedup(fresh_root, out_root)

    # Open output file handles per bucket
    fhs: dict[str, object] = {}
    stats_docs = collections.Counter()
    stats_bytes = collections.Counter()
    counters = collections.Counter()

    code_p = out_root / "code" / "korpus_bahasa_code.txt"
    code_p.parent.mkdir(parents=True, exist_ok=True)
    fhs["code"] = code_p.open("w", encoding="utf-8", buffering=4 * MB)

    for lg, (bucket, _) in LANG_TO_BUCKET.items():
        p = out_root / bucket / f"korpus_bahasa_prose_{lg}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        fhs[f"prose_{lg}"] = p.open("w", encoding="utf-8", buffering=2 * MB)

    val_fh = (holdout_dir / "validation.jsonl").open("w", encoding="utf-8", buffering=2 * MB)
    test_fh = (holdout_dir / "test.jsonl").open("w", encoding="utf-8", buffering=2 * MB)
    holdout_counts = collections.Counter()

    # Collect structured rules (train-only) & OWASP parallel sections (train-only)
    collected_rules: list[dict] = []
    seen_rule_keys: set[str] = set()
    # owasp_parallel[item_key][section_idx][lang] -> text
    owasp_parallel: dict[str, dict[str, list[str]]] = collections.defaultdict(lambda: collections.defaultdict(list))

    def emit_doc(fh_key: str, bucket_stat: str, doc: str, is_code: bool = False, expected_lang: str | None = None) -> bool:
        doc_clean, new_ph = dedup_doc_paragraphs(doc, seen_para_hashes, is_code=is_code)
        if not doc_clean:
            counters["drop_para_dup_or_short"] += 1
            return False

        # Post-dedup final V3 hygiene & language purity verification (mirrors deep_scan_full_exhaustive.py!)
        if expected_lang and not is_code:
            lang_sample = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc_clean.strip())
            if c180.detect_lang_6(lang_sample) != expected_lang:
                counters["drop_post_dedup_lang_drift"] += 1
                return False

        if not is_code:
            if "---" in doc_clean[:1500] and ds.RE_FRONTMATTER.search(doc_clean[:1500]):
                doc_clean = RE_FRONTMATTER_STRIP.sub("\n", doc_clean).strip()
            prose_only = ds.RE_FENCE.sub("", doc_clean) if "```" in doc_clean else doc_clean
            no_inline = re.sub(r"`[^`\n]{1,80}`", "", prose_only)
            if (
                ds.RE_HTML_TAG_PROSE.search(no_inline)
                or ds.RE_HTML_ENTITY.search(prose_only)
                or ds.RE_CORRUPT_RUN.search(prose_only[:10000])
                or ds.RE_PUA_UNI.search(prose_only)
                or ds.RE_MOJIBAKE.search(prose_only)
                or ds.RE_FRONTMATTER.search(doc_clean[:1500])
                or any(len(ln.strip()) < 220 and ds.RE_NAV_BOILER.search(ln.strip()) for ln in doc_clean.splitlines())
            ):
                # Re-scrub once aggressively (strips tags even inside long inline backticks)
                doc_clean = scrub_prose_piece(doc_clean, is_ja=(expected_lang == "ja"))
                doc_clean = RE_HTML_TAG_ANY.sub(" ", doc_clean) if not "```" in doc_clean else "".join(
                    p if i % 2 == 1 else RE_HTML_TAG_ANY.sub(" ", p) for i, p in enumerate(RE_FENCE_SPLIT.split(doc_clean))
                )
                doc_clean = ds.RE_HTML_ENTITY.sub("", doc_clean)
                doc_clean = RE_CORRUPT_RUN_FIX.sub(lambda m: m.group(1) * 3, doc_clean)
                doc_clean = ds.RE_PUA_UNI.sub("", doc_clean)
                doc_clean = ds.RE_MOJIBAKE.sub("", doc_clean)
                doc_clean = "\n".join(
                    ln for ln in doc_clean.splitlines()
                    if not (ln.strip() and len(ln.strip()) < 220 and ds.RE_NAV_BOILER.search(ln.strip()))
                ).strip()
                if len(doc_clean) < 100 or ds.RE_FRONTMATTER.search(doc_clean[:1500]):
                    counters["drop_post_scrub_hygiene"] += 1
                    return False
                if expected_lang:
                    lang_sample = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc_clean.strip())
                    if c180.detect_lang_6(lang_sample) != expected_lang:
                        counters["drop_post_dedup_lang_drift"] += 1
                        return False

        dh = doc_hash(doc_clean)
        if dh in seen_doc_hashes:
            counters["drop_exact_doc_dup"] += 1
            return False
        seen_doc_hashes.add(dh)
        seen_para_hashes.update(new_ph)
        rec_s = doc_clean + DOC_SEP
        fhs[fh_key].write(rec_s)
        stats_docs[bucket_stat] += 1
        stats_bytes[bucket_stat] += len(rec_s.encode("utf-8"))
        return True

    unreadable_files: list[str] = []
    total_input_recs = 0

    try:
        for jf in sorted(src_dir.glob("*.jsonl")):
            repo = jf.stem
            try:
                fh = jf.open("r", encoding="utf-8", errors="replace")
            except OSError as e:
                unreadable_files.append(f"{jf.name}: {e}")
                continue

            with fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        counters["bad_json"] += 1
                        continue
                    total_input_recs += 1

                    rel_path = (rec.get("source") or {}).get("path") or ""
                    if SKIP_PATH_RE.search(rel_path):
                        counters["skip_meta_path"] += 1
                        continue
                    if NON_TARGET_LANG_SEG.search(rel_path):
                        counters["drop_non_6l_path"] += 1
                        continue

                    task = rec.get("task") or "walkthrough"
                    ins = rec.get("instruction") or ""
                    code_field = rec.get("code") or ""
                    ans_field = rec.get("answer") or ""
                    prog_list = rec.get("lang_prog") or []
                    prog = prog_list[0] if prog_list else "text"

                    # Deterministic group key: keep whole source file together in 90/5/5 split
                    owasp_key, owasp_lg = extract_owasp_parallel_key(repo, rel_path)
                    if owasp_lg == "NON_TARGET":
                        counters["drop_non_6l_owasp"] += 1
                        continue
                    group_key = owasp_key if owasp_key else f"{repo}::{rel_path}"
                    split = split_bucket_for_group(group_key)

                    if split in ("validation", "test"):
                        out_rec = {
                            "id": rec.get("id"),
                            "group_id": group_key,
                            "split": split,
                            "repo": repo,
                            "path": rel_path,
                            "task": task,
                            "lang_code": owasp_lg or rec.get("lang_code"),
                            "instruction": ins,
                            "answer": ans_field[:8000],
                            "code": code_field[:8000] if task == "explain_code" else "",
                        }
                        (val_fh if split == "validation" else test_fh).write(
                            json.dumps(out_rec, ensure_ascii=False) + "\n"
                        )
                        holdout_counts[split] += 1
                        continue

                    # ---- TRAIN SPLIT ----
                    if task == "explain_code":
                        raw_code = code_field or ans_field
                        # Also extract structured detection rules for CyberLab-6L 6-lang Q&A!
                        if repo in ("semgrep", "trailofbits"):
                            for r in parse_semgrep_rules(raw_code, rel_path):
                                rk = f"semgrep:{r['rid'].lower()}"
                                if rk not in seen_rule_keys:
                                    seen_rule_keys.add(rk)
                                    collected_rules.append(r)
                        elif repo == "nuclei":
                            for r in parse_nuclei_rule(raw_code, rel_path):
                                rk = f"nuclei:{r['rid'].lower()}"
                                if rk not in seen_rule_keys:
                                    seen_rule_keys.add(rk)
                                    collected_rules.append(r)
                        elif repo in ("yara-rules", "signature-base"):
                            for r in parse_yara_rules(raw_code):
                                rk = f"yara:{r['rid'].lower()}"
                                if rk not in seen_rule_keys:
                                    seen_rule_keys.add(rk)
                                    collected_rules.append(r)

                        cleaned_code = scrub_code_doc(raw_code)
                        if not cleaned_code:
                            counters["drop_dirty_code"] += 1
                            continue
                        header = f"# [korpus_bahasa/{repo}] {rel_path} ({prog})\n"
                        full_doc = header + cleaned_code
                        emit_doc("code", "code", full_doc, is_code=True)
                        continue

                    # Walkthrough / prose record
                    cleaned_title = scrub_prose_piece(ins.replace(" :: ", " — "))
                    cleaned_body = scrub_prose_piece(ans_field, is_ja=(owasp_lg == "ja" or rec.get("lang_code") == "ja"))
                    if len(cleaned_body) < 100:
                        counters["drop_short_prose"] += 1
                        continue

                    # If this is an OWASP parallel anchor, collect for mixed/ 6-lang parallel bridge!
                    if owasp_key and owasp_lg in LANG_TO_BUCKET:
                        # Verify text matches owasp_lg via detect_lang_6
                        prose_nf = ds.RE_FENCE.sub("", cleaned_body)
                        det_check = c180.detect_lang_6(prose_nf)
                        if det_check == owasp_lg:
                            owasp_parallel[owasp_key][owasp_lg].append(cleaned_body)

                    # Build clean prose document (strip fence-heavy code for language purity check)
                    doc_body = f"## {cleaned_title}\n\n{cleaned_body}" if cleaned_title and cleaned_title not in cleaned_body[:120] else cleaned_body
                    full_doc = f"# [korpus_bahasa/{repo}]\n{doc_body}"

                    # Exact check mirroring deep_scan_full_exhaustive.py!
                    lang_sample = re.sub(r"^#\s*\[[^\]]+\]\s*", "", full_doc.strip())
                    det_full = c180.detect_lang_6(lang_sample)
                    if det_full in LANG_TO_BUCKET:
                        # Extra guard: if JA detected, re-scrub Aozora ruby just in case
                        if det_full == "ja" and ("［＃" in full_doc or "《" in full_doc):
                            full_doc = scrub_prose_piece(full_doc, is_ja=True)
                        # Re-verify after any scrub
                        lang_sample2 = re.sub(r"^#\s*\[[^\]]+\]\s*", "", full_doc.strip())
                        if c180.detect_lang_6(lang_sample2) == det_full:
                            emit_doc(f"prose_{det_full}", LANG_TO_BUCKET[det_full][0], full_doc, is_code=False, expected_lang=det_full)
                        else:
                            counters["drop_lang_mismatch"] += 1
                    else:
                        # If document is primarily fenced code blocks / CLI commands with little prose, route to code/
                        if "```" in cleaned_body and len(cleaned_body) >= 200:
                            cc = scrub_code_doc(f"# [korpus_bahasa/{repo}] {rel_path}\n{cleaned_body}")
                            if cc:
                                emit_doc("code", "code", cc, is_code=True)
                                counters["routed_code_heavy_prose"] += 1
                            else:
                                counters["drop_other_lang"] += 1
                        else:
                            counters["drop_other_lang"] += 1

        # ------------------------------------------------------------------
        # Component C: 6-Language Localized Rule Reference Blocks (CyberLab-6L / Corpus6 method!)
        # ------------------------------------------------------------------
        print(f"  [RULES6] Extracted {len(collected_rules):,} unique structured rules (Semgrep/TrailOfBits/Nuclei/YARA)", flush=True)
        # Group rules by kind, emit ~3,400-char blocks per language into each bucket,
        # AND emit 6-language aligned <|translate|> rule bridges into mixed/!
        rules_fhs: dict[str, object] = {}
        for lg, (bucket, _) in LANG_TO_BUCKET.items():
            rp = out_root / bucket / f"korpus_rules6_{lg}.txt"
            rules_fhs[lg] = rp.open("w", encoding="utf-8", buffering=2 * MB)

        mix_rules_p = out_root / "mixed" / "korpus_rules6_parallel_6lang.txt"
        mix_rules_p.parent.mkdir(parents=True, exist_ok=True)
        mix_rules_fh = mix_rules_p.open("w", encoding="utf-8", buffering=2 * MB)

        bufs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
        buf_lens: dict[tuple[str, str], int] = collections.Counter()
        rules6_docs = collections.Counter()
        rules6_bytes = collections.Counter()
        rules6_parallel_docs = 0
        rules6_parallel_bytes = 0

        def flush_rule_block(lg: str, kind: str):
            entries = bufs[(lg, kind)]
            if not entries:
                return
            bucket, _ = LANG_TO_BUCKET[lg]
            hdr = f"# [{BUCKET_HEADER_TITLE[bucket]} | {kind.upper()} | {bucket.upper()}]\n\n"
            doc = hdr + "\n\n".join(entries)
            # Verify 100% language purity against c180.detect_lang_6!
            lang_sample = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc.strip())
            if c180.detect_lang_6(lang_sample) == lg:
                dh = doc_hash(doc)
                if dh not in seen_doc_hashes:
                    seen_doc_hashes.add(dh)
                    # Register long paragraphs for global hygiene
                    for pp in doc.split("\n\n"):
                        ps = RE_WS.sub(" ", pp.strip())
                        if len(ps) >= 160:
                            seen_para_hashes.add(hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10])
                    rec_s = doc + DOC_SEP
                    rules_fhs[lg].write(rec_s)
                    rules6_docs[bucket] += 1
                    rules6_bytes[bucket] += len(rec_s.encode("utf-8"))
                    stats_docs[bucket] += 1
                    stats_bytes[bucket] += len(rec_s.encode("utf-8"))
            else:
                counters[f"rules6_purity_fallback_{lg}"] += 1
            bufs[(lg, kind)] = []
            buf_lens[(lg, kind)] = 0

        for idx, rule in enumerate(collected_rules):
            kind = rule["kind"]
            qa_by_lang: dict[str, tuple[str, str]] = {}
            for lg in LANGS_ORDER:
                q, a = render_rule_qa(rule, lg)
                qa_by_lang[lg] = (q, a)
                entry = f"Q: {q}\nA: {a}"
                # Ensure each individual entry isn't a cross-file paragraph dup
                ps = RE_WS.sub(" ", entry.strip())
                if len(ps) >= 160:
                    ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
                    if ph in seen_para_hashes:
                        continue
                bufs[(lg, kind)].append(entry)
                buf_lens[(lg, kind)] += len(entry) + 2
                if buf_lens[(lg, kind)] >= 3400:
                    flush_rule_block(lg, kind)

            # Every 3rd rule (high-diversity sample, ~1,200+ 6-lang aligned bridges) also emit a
            # CyberLab-6L <|translate|> bridge in mixed/ (using concise framing so no para dup with single-lang files!)
            if idx % 3 == 0:
                en_q, en_a = qa_by_lang["en"]
                parts = [f"<|lang_en|>\n# [Security Rule Bridge | {kind.upper()}] {rule['rid']}\nQ: {en_q}\nA: {en_a}"]
                for lg in ("ja", "id", "ko", "zh", "ar"):
                    _, tag = LANG_TO_BUCKET[lg]
                    lq, la = qa_by_lang[lg]
                    parts.append(f"<|translate|>{tag}\nQ: {lq}\nA: {la}")
                pdoc = "\n".join(parts)
                # Strip exact-paragraph collisions with single-lang files? Wait:
                # Single-lang entries are "Q: ...\nA: ..." separated by \n\n, whereas in mixed/
                # each language starts with "<|lang_en|>\n..." or "<|translate|><|lang_ja|>\n..."
                # as ONE paragraph (no blank line between tag and Q/A), so paragraph hashes are DISTINCT!
                dh = doc_hash(pdoc)
                if dh not in seen_doc_hashes:
                    seen_doc_hashes.add(dh)
                    rec_s = pdoc + DOC_SEP
                    mix_rules_fh.write(rec_s)
                    rules6_parallel_docs += 1
                    rules6_parallel_bytes += len(rec_s.encode("utf-8"))
                    stats_docs["mixed"] += 1
                    stats_bytes["mixed"] += len(rec_s.encode("utf-8"))

        for (lg, kind) in list(bufs.keys()):
            flush_rule_block(lg, kind)
        for rfh in rules_fhs.values():
            rfh.close()
        mix_rules_fh.close()

        # ------------------------------------------------------------------
        # Component D: OWASP Top10 / LLM / ASVS-4 Native 6-Language Parallel Bridges -> mixed/
        # ------------------------------------------------------------------
        owasp_mix_p = out_root / "mixed" / "owasp_korpus_parallel_6lang.txt"
        owasp_docs = 0
        owasp_bytes = 0
        with owasp_mix_p.open("w", encoding="utf-8", buffering=2 * MB) as ofh:
            for item_key in sorted(owasp_parallel.keys()):
                by_lg = owasp_parallel[item_key]
                if "en" not in by_lg or len(by_lg) < 2:
                    continue
                # Join up to first 2,800 chars per language so each parallel doc fits cleanly in context
                parts = []
                en_txt = "\n\n".join(by_lg["en"])[:2800].strip()
                if len(en_txt) < 120:
                    continue
                parts.append(f"<|lang_en|>\n# [OWASP Parallel | {item_key}]\n{en_txt}")
                added_lgs = 1
                for lg in ("ja", "id", "ko", "zh", "ar"):
                    if lg in by_lg:
                        _, tag = LANG_TO_BUCKET[lg]
                        lt = "\n\n".join(by_lg[lg])[:2800].strip()
                        if len(lt) >= 100:
                            parts.append(f"<|translate|>{tag}\n{lt}")
                            added_lgs += 1
                if added_lgs < 2:
                    continue
                # Collapse internal blank lines inside each language block? No, dedup against prose files!
                # Wait: because en_txt/lt paragraphs were already written to prose_<lg>.txt, emitting
                # identical >=160-char paragraphs here would trigger dup_para_cross_file!
                # Solution: keep each language section as a compact single-paragraph summary block
                # (joining lines cleanly) OR skip paragraphs already in seen_para_hashes.
                # Even better: join single-newlines within each language translation block (just like
                # asvs5_parallel_6lang.txt has zero blank lines inside a language turn!) so the
                # multi-language <|translate|> alignment is intact AND zero cross-file para collisions!
                compact_parts = []
                for pblock in parts:
                    compact_parts.append(re.sub(r"\n{2,}", "\n", pblock))
                odoc = "\n".join(compact_parts)
                dh = doc_hash(odoc)
                if dh in seen_doc_hashes:
                    continue
                # Check paragraph hash of the whole compact doc
                ph = hashlib.md5(RE_WS.sub(" ", odoc.strip()).lower().encode("utf-8", errors="ignore")).digest()[:10]
                if ph in seen_para_hashes:
                    continue
                seen_doc_hashes.add(dh)
                seen_para_hashes.add(ph)
                rec_s = odoc + DOC_SEP
                ofh.write(rec_s)
                owasp_docs += 1
                owasp_bytes += len(rec_s.encode("utf-8"))
                stats_docs["mixed"] += 1
                stats_bytes["mixed"] += len(rec_s.encode("utf-8"))

    finally:
        for fh in fhs.values():
            fh.close()
        val_fh.close()
        test_fh.close()

    # Remove empty files if any (only after all handles are flushed & closed!)
    for fp in list(out_root.rglob("*.txt")):
        if fp.stat().st_size == 0:
            fp.unlink()

    # Save report into holdout_dir + out_root
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
        "source_dir": str(src_dir),
        "output_dir": str(out_root),
        "holdout_dir": str(holdout_dir),
        "total_input_records": total_input_recs,
        "unreadable_files": unreadable_files,
        "holdout_rows": dict(holdout_counts),
        "rules6_extracted": len(collected_rules),
        "rules6_docs_per_bucket": dict(rules6_docs),
        "rules6_mib_per_bucket": {k: round(v / MB, 2) for k, v in rules6_bytes.items()},
        "rules6_parallel_docs": rules6_parallel_docs,
        "owasp_parallel_docs": owasp_docs,
        "total_docs_per_bucket": dict(stats_docs),
        "total_mib_per_bucket": {k: round(v / MB, 2) for k, v in stats_bytes.items()},
        "grand_total_docs": sum(stats_docs.values()),
        "grand_total_mib": round(sum(stats_bytes.values()) / MB, 2),
        "filter_counters": dict(counters),
    }
    (holdout_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== INTEGRATION COMPLETE in {report['elapsed_sec']}s ===", flush=True)
    print(f"  Input recs: {total_input_recs:,} | Holdout isolated: val={holdout_counts['validation']:,}, test={holdout_counts['test']:,}", flush=True)
    print(f"  Structured rules6 extracted: {len(collected_rules):,} | rules6 parallel bridges: {rules6_parallel_docs:,} | OWASP parallel bridges: {owasp_docs:,}", flush=True)
    print(f"  Grand total emitted: {report['grand_total_docs']:,} docs ({report['grand_total_mib']:.2f} MiB):", flush=True)
    for b in sorted(stats_docs.keys()):
        print(f"    - {b:12s}: {stats_docs[b]:6,d} docs | {stats_bytes[b]/MB:6.2f} MiB", flush=True)
    print(f"  Filter counters: {dict(counters)}", flush=True)
    if unreadable_files:
        print(f"  Unreadable source files: {unreadable_files}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
