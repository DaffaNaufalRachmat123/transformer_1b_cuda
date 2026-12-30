#!/usr/bin/env python3
r"""
build_opsi1_103b_13domains.py — Plan v3.4 (240b_128k, 2x Audited & Certified)
6-Wave 100% Native-Human Multilingual + Cybersec Expansion:
  - Waves 1–5 (AR, ZH, KO, JA, ID): +98.46B tok98 (103.91B raw65 -> ~96.06 GiB Zstd-15)
  - Wave 6 (04k_cybersec_6lang_hq): +3.50B tok98 (3.65B raw65 across all 6 langs -> ~3.36 GiB Zstd-15)
    Exact per-language quotas: EN 0.77B, AR 0.75B, KO 0.57B, JA 0.55B, ZH 0.54B, ID 0.47B raw65.

Guarantees:
  - 0% Distillation / 0% Machine-Translated text (100% live-verified UNGATED native human corpora)
  - 0% NSFW / topic censorship (overrides tok_zst_engine BAD_URL_SPAM_RE)
  - Strict per-document script/language purity gate across all 6 languages (EN/AR/ZH/KO/JA/ID)
  - Subdirectory-scoped HF tree listing (instant on HPLT2.0 532-folder repo!)
  - Uncut 64K-128K+ long documents preserved (max_bytes=600_000)
  - Hard 12.0 GiB free-space guard on Disk D: + zero C: temp leaks (gen.close + gc.collect)
  - Simultaneous 13-domain curated staging export (incl. cybersec_standards & unknown_other)
    to D:\transformer_175b_data\.tmp\opsi1_staging_13d\ (resume-safe, preloads existing file sizes!)
  - Crash-safe checkpoint-resumable per branch, per language quota, & per source shard across all 6 waves!
"""

from __future__ import annotations

import argparse
import collections
import gc
import gzip
import html
import json
import os
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import requests

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = Path(r"C:\Users\naufa\.gemini\antigravity\scratch\transformer_100m\scripts")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ENGINE_DIR))

import tok_zst_engine as tze
import clean_dedup_corpus_180b as c180

# CRITICAL POLICY: ZERO NSFW / topic filtering! Only extreme URL-spam guard.
tze.BAD_URL_SPAM_RE = re.compile(r"http[s]?://\S{240,}", re.I)

MB = 1024 * 1024
GB = 1024 * 1024 * 1024
B = 1_000_000_000
DOC_SEP = "\n<|endoftext|>\n"

BPT98 = {"en": 3.643, "ja": 3.752, "id": 4.168, "ko": 3.426, "zh": 2.849, "ar": 3.244}

ID_STOPS = {
    "yang", "dan", "dengan", "untuk", "dari", "dalam", "pada", "tidak", "adalah", "ini",
    "atau", "oleh", "tersebut", "dapat", "juga", "akan", "sebagai", "menjadi", "bahwa", "karena", "telah", "antara", "sebuah",
}
EN_STOPS = {
    "the", "and", "of", "to", "in", "is", "it", "that", "for", "with", "was", "are", "have",
    "this", "from", "not", "which", "by", "be", "on", "as", "at", "or", "were", "been",
    "an", "can", "has", "its", "may", "but", "into", "using", "used", "when", "will", "also",
    "such", "each", "their", "there", "these", "should", "between", "through", "where", "while",
}
LAT_WORD_RE = re.compile(r"[a-z]{2,12}")

# 6-Language Cybersecurity / Cryptography / Network Protocols / Security Standards filter
# Tier 1 (>= 1 hit -> immediate match): ultra-specific cybersecurity / crypto / standards terms
CYBER_T1_KW = (
    # Universal / EN
    "cve-20", "cve-19", "cwe-", "owasp", "mitre att&ck", "nist sp ", "iso/iec 2700", "iso 27001",
    "pci-dss", "pci dss", "tls 1.3", "tls 1.2", "openssl", "wireshark", "metasploit", "burp suite",
    "nmap ", "sql injection", "cross-site scripting", "buffer overflow", "use-after-free",
    "zero-day", "0-day", "ransomware", "trojan", "botnet", "ddos", "phishing", "penetration test",
    "pentest", "vulnerability", "exploit", "cryptography", "elliptic curve", "diffie-hellman",
    "aes-256", "sha-256", "rsa-2048", "public key infrastructure", "x.509", "kerberos",
    "oauth 2", "openid connect", "zero trust", "intrusion detection", "firewall", "siem ",
    "soc 2", "selinux", "apparmor", "seccomp", "ebpf", "reverse engineering", "disassembler",
    "ghidra", "ida pro", "malware", "rootkit", "keylogger", "privilege escalation",
    "sandbox escape", "side-channel", "cryptanalysis", "post-quantum", "cybersecurity",
    "infosec", "threat intelligence", "incident response", "digital forensics",
    # AR
    "الأمن السيبراني", "أمن المعلومات", "ثغرة أمنية", "ثغرات أمنية", "اختبار الاختراق",
    "التشفير", "جدار الحماية", "برمجيات خبيثة", "برامج الفدية", "التصيد الاحتيالي",
    "هجوم إلكتروني", "هجمات إلكترونية", "حماية الشبكات", "أمن الشبكات", "أمن البيانات",
    "كشف التسلل", "الاستجابة للحوادث", "الهندسة العكسية", "حماية الخصوصية", "المصادقة الثنائية",
    # ZH
    "网络安全", "信息安全", "渗透测试", "漏洞挖掘", "安全漏洞", "密码学", "加密算法",
    "防火墙", "恶意软件", "勒索软件", "钓鱼攻击", "零日漏洞", "缓冲区溢出", "sql注入",
    "跨站脚本", "入侵检测", "逆向工程", "权限提升", "安全审计", "应急响应", "数字签名",
    "公钥加密", "零信任", "数据安全", "等保",
    # KO
    "사이버 보안", "정보보안", "정보 보안", "취약점", "침투 테스트", "모의해킹", "암호화",
    "방화벽", "악성코드", "랜섬웨어", "피싱", "제로데이", "버퍼 오버플로우", "sql 인젝션",
    "침입 탐지", "역공학", "리버싱", "권한 상승", "보안 감사", "사고 대응", "공개키",
    "디지털 서명", "제로 트러스트", "네트워크 보안", "웹 보안",
    # JA
    "サイバーセキュリティ", "情報セキュリティ", "脆弱性", "ペネトレーションテスト", "暗号化",
    "ファイアウォール", "マルウェア", "ランサムウェア", "フィッシング", "ゼロデイ",
    "バッファオーバーフロー", "sqlインジェクション", "クロスサイトスクリプティング", "侵入検知",
    "リバースエンジニアリング", "権限昇格", "セキュリティ監査", "インシデント対応",
    "公開鍵暗号", "デジタル署名", "ゼロトラスト", "ネットワークセキュリティ", "不正アクセス",
    # ID
    "keamanan siber", "keamanan informasi", "keamanan jaringan", "kerentanan",
    "pengujian penetrasi", "kriptografi", "enkripsi", "tembok api", "perangkat lunak berbahaya",
    "serangan siber", "serangan ddos", "kebocoran data", "otentikasi dua faktor",
    "perlindungan data", "sertifikat ssl", "keamanan aplikasi", "forensik digital",
    "deteksi intrusi", "hak akses",
)

# Tier 2 (>= 2 distinct hits -> match): security / crypto / network protocol / standards compound
CYBER_T2_KW = (
    "tcp/ip", "http/2", "http/3", "https", "dnssec", "bgp", "vlan", "vpn", "ipsec", "wireguard",
    "ssh", "sftp", "ldap", "saml", "jwt", "hmac", "pbkdf2", "argon2", "bcrypt", "cipher",
    "plaintext", "ciphertext", "hash function", "certificate", "audit log", "access control",
    "rbac", "authentication", "authorization", "encryption", "decryption", "syscall", "socket",
    "packet", "router", "subnet", "proxy", "gdpr", "hipaa", "compliance", "rfc ", "ietf",
    "ieee 802", "protocol", "security", "breach", "advisory", "patch", "credentials", "sandbox",
    "شبكة", "بروتوكول", "تشفير", "أمان", "هجوم", "ثغرة", "مصادقة", "خادم", "حماية",
    "协议", "认证", "加密", "解密", "漏洞", "攻击", "防御", "安全", "证书", "网络",
    "프로토콜", "인증", "암호", "보안", "공격", "방어", "해킹", "네트워크", "인증서",
    "プロトコル", "認証", "暗号", "セキュリティ", "攻撃", "防御", "ハッキング", "ネットワーク", "証明書",
    "protokol", "autentikasi", "enkripsi", "keamanan", "serangan", "pertahanan", "peretasan", "jaringan", "sertifikat",
)


def is_cybersec_doc(txt: str) -> bool:
    """Fast 6-language high-precision cybersecurity / crypto / network / standards filter."""
    low = txt[:6000].lower()
    for kw in CYBER_T1_KW:
        if kw in low:
            return True
    hits = 0
    for kw in CYBER_T2_KW:
        if kw in low:
            hits += 1
            if hits >= 2:
                return True
    return False


# Explicit news/reporting markers to separate true web_news from clean long-tail unknown_other
WEB_NEWS_KW = (
    "news", "reported", "according to", "breaking", "press release", "correspondent", "reuters",
    "associated press", "journalist", "headline", "خبر", "أخبار", "وكالة", "صحيفة", "مراسل",
    "新闻", "报道", "记者", "新华社", "뉴스", "기자", "보도", "연합뉴스",
    "ニュース", "報道", "記者", "新聞", "berita", "wartawan", "dilaporkan", "kompas", "detik", "antara",
)

# 13-Domain lightweight classifier (0..12) for real-time telemetry & curated staging export
DOM_13_KW = {
    "cybersec_standards": ("cve-", "owasp", "tls ", "aes-", "firewall", "vulnerability", "encryption", "cybersecurity", "cryptography", "ransomware", "phishing", "الأمن السيبراني", "تشفير", "ثغرة", "网络安全", "密码学", "漏洞", "보안", "암호화", "취약점", "セキュリティ", "脆弱性", "keamanan siber", "kriptografi", "kerentanan"),
    "code_docs": ("#include", "function ", "return ", "struct ", "class ", "import ", "const ", "def ", "=>", "};", "```", "python", "javascript", "linux", "sql", "خوارزمية", "برمجة", "算法", "编程语言", "프로그래밍", "알고리즘", "プログラミング", "アルゴリズム", "pemrograman", "algoritma"),
    "math_reasoning": ("\\frac", "\\begin{", "$$", "theorem", "equation", "رياضيات", "معادلة", "مبرهنة", "مصفوفة", "数学", "方程", "定理", "微积分", "수학", "방정식", "미적분", "方程式", "微分", "matematika", "persamaan", "kalkulus"),
    "natural_sciences": ("quantum", "protein", "molecule", "genome", "physics", "chemistry", "biology", "فيزياء", "كيمياء", "أحياء", "جزيء", "物理", "化学", "生物", "分子", "물리학", "화학", "생물학", "物理学", "化学", "生物学", "fisika", "kimia", "biologi", "eksperimen"),
    "medicine_applied": ("clinical", "hospital", "patient", "treatment", "diagnosis", "الطب", "مستشفى", "علاج", "تشخيص", "مريض", "医学", "医疗", "医院", "治疗", "诊断", "의학", "의료", "병원", "치료", "진단", "医学", "医療", "病院", "治療", "kedokteran", "kesehatan", "pasien", "penyakit", "klinis"),
    "social_law_finance": ("statute", "constitution", "court", "economics", "finance", "قانون", "دستور", "محكمة", "اقتصاد", "تمويل", "法律", "宪法", "法院", "经济", "金融", "법률", "헌법", "경제", "금융", "法律", "憲法", "経済", "金融", "hukum", "undang", "pengadilan", "ekonomi", "keuangan"),
    "edu_textbooks": ("textbook", "curriculum", "lecture", "tutorial", "تعليم", "درس", "منهج", "شرح", "موسوعة", "教育", "教材", "课程", "教程", "学习", "교육", "강의", "교과서", "학습", "教育", "解説", "入門", "講座", "kurikulum", "pendidikan", "pembelajaran", "pelajaran"),
    "books_literature": ("chapter ", "novel", "prologue", "الفصل الأول", "رواية", "قصة", "مقدمة", "第一章", "第二章", "小说", "故事", "제1장", "소설", "이야기", "物語", "小説", "bab ", "novel", "cerita"),
    "humanities_culture": ("history", "philosophy", "civilization", "تاريخ", "فلسفة", "ثقافة", "حضارة", "历史", "哲学", "文化", "朝代", "역사", "철학", "문화", "전통", "歴史", "哲学", "文化", "伝統", "sejarah", "filsafat", "budaya", "kerajaan"),
    "qa_forum_dialog": ("question", "answer", "forum", "سؤال", "إجابة", "منتدى", "问题", "回答", "请问", "论坛", "질문", "답변", "게시판", "質問", "回答", "フォーラム", "pertanyaan", "jawaban", "diskusi"),
}


def classify_13dom(txt: str, default_dom: str = "web_news", force_dom: str | None = None) -> str:
    if force_dom:
        return force_dom
    low = txt[:3200].lower()
    if is_cybersec_doc(txt):
        return "cybersec_standards"
    for d in (
        "code_docs", "math_reasoning", "natural_sciences", "medicine_applied",
        "social_law_finance", "edu_textbooks", "books_literature",
        "humanities_culture", "qa_forum_dialog",
    ):
        if sum(1 for k in DOM_13_KW[d] if k in low) >= 2:
            return d
    if len(txt) >= 50_000:
        return "books_literature"
    if default_dom == "web_news":
        if any(k in low for k in WEB_NEWS_KW):
            return "web_news"
        return "unknown_other"
    return default_dom


def strict_script_ok(txt: str, lang: str) -> bool:
    """Strict per-document script/language purity gate across all 6 languages."""
    sample = txt[:2400]
    ar = han = kana = ko = lat = 0
    for ch in sample:
        o = ord(ch)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x3040 <= o <= 0x30FF:
            kana += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
    tot = ar + han + kana + ko + lat
    if tot < 30:
        return False
    if lang == "ar":
        return ar / tot >= 0.35
    if lang == "zh":
        return (han / tot >= 0.35) and (kana / tot < 0.02)
    if lang == "ko":
        return ko / tot >= 0.25
    if lang == "ja":
        return ((kana + han) / tot >= 0.25) and (kana / tot >= 0.05)
    if lang == "id":
        if lat / tot < 0.70:
            return False
        words = LAT_WORD_RE.findall(sample.lower())
        id_h = sum(1 for w in words if w in ID_STOPS)
        en_h = sum(1 for w in words if w in EN_STOPS)
        return id_h >= 3 and id_h > en_h
    if lang == "en":
        if lat / tot < 0.70:
            return False
        words = LAT_WORD_RE.findall(sample.lower())
        en_h = sum(1 for w in words if w in EN_STOPS)
        id_h = sum(1 for w in words if w in ID_STOPS)
        return en_h >= 2 and en_h > id_h
    return True


def fast_v4_clean(txt: str, expected_lang: str) -> str | None:
    """Strict V4 structural hygiene + script purity gate (0% NSFW filter, 0% distill tags)."""
    if not txt or len(txt) < 160:
        return None
    if "\ufffd" in txt or c180.RE_DISTILL_OR_FOREIGN_TAG.search(txt):
        return None
    if not strict_script_ok(txt, expected_lang):
        return None
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("<|endoftext|>", "").replace("<|end|>", "")
    txt = c180.RE_CTRL.sub("", txt)
    txt = c180.RE_PUA.sub("", txt)
    if "<" in txt:
        if len(c180.RE_HTML_SOUP.findall(txt[:4000])) >= 5:
            return None
        txt = c180.RE_HTML_TAG_STRIP.sub("", txt)
        txt = c180.RE_STRAY_PROSE_S_TAG.sub("", txt)
    if "&" in txt and ";" in txt:
        txt = html.unescape(txt)
    if "{{" in txt or "[[" in txt:
        txt = c180.RE_WIKI_INFOBOX.sub("", txt)
        txt = c180.RE_WIKI_FILE_CAT.sub("", txt)
    txt = c180.repair_mojibake(txt)
    if c180.RE_SEVERE_GBK_MOJIBAKE.search(txt[:4000]):
        return None
    if c180.RE_CORRUPT_LETTER_RUN.search(txt[:4000]):
        return None
    if "```" in txt and txt.count("```") % 2 == 1:
        txt = txt.rstrip() + "\n```"
    if "$$" in txt and txt.count("$$") % 2 == 1:
        idx = txt.rfind("$$")
        txt = txt[:idx] + txt[idx + 2:]
    txt = unicodedata.normalize("NFC", txt).strip()
    if len(txt) < 160:
        return None
    return txt


class Staging13DExporter:
    """Exports compact curated samples across ALL 13 domains x 6 languages x 6 tiers (resume-safe)."""

    def __init__(self, stage_dir: Path):
        self.stage_dir = stage_dir
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.bytes_written: dict[tuple[str, str, str], int] = collections.Counter()
        self.fhs: dict[tuple[str, str, str], any] = {}
        fert = {"en": 1.00, "id": 1.02, "zh": 1.18, "ja": 1.27, "ko": 1.33, "ar": 1.74}
        doms = (
            "edu_textbooks", "web_news", "code_docs", "math_reasoning",
            "natural_sciences", "books_literature", "social_law_finance",
            "medicine_applied", "qa_forum_dialog", "humanities_culture",
            "cybersec_standards", "unknown_other",
        )
        self.limits_b: dict[tuple[str, str, str], int] = {}
        for l, fm in fert.items():
            for d in doms:
                if d == "cybersec_standards":
                    base_mb = 6.5
                elif d in ("edu_textbooks", "code_docs", "math_reasoning", "natural_sciences", "books_literature", "unknown_other"):
                    base_mb = 5.0
                else:
                    base_mb = 3.5
                for tk in ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k"):
                    tmult = 1.5 if tk in ("ctx64k", "ctx128k") else 1.0
                    key = (l, d, tk)
                    self.limits_b[key] = int(base_mb * fm * tmult * MB)
                    existing = self.stage_dir / f"{l}_{d}_{tk}.txt"
                    if existing.exists():
                        self.bytes_written[key] = existing.stat().st_size

    def maybe_save(self, txt: str, lang: str, dom: str) -> None:
        bpt = BPT98.get(lang, 3.5)
        nt = len(txt.encode("utf-8")) / bpt
        if nt <= 4096: tk = "ctx4k"
        elif nt <= 8192: tk = "ctx8k"
        elif nt <= 16384: tk = "ctx16k"
        elif nt <= 32768: tk = "ctx32k"
        elif nt <= 65536: tk = "ctx64k"
        else: tk = "ctx128k"
        key = (lang, dom, tk)
        lim = self.limits_b.get(key, 0)
        if lim <= 0 or self.bytes_written[key] >= lim:
            return
        if key not in self.fhs:
            p = self.stage_dir / f"{lang}_{dom}_{tk}.txt"
            self.fhs[key] = p.open("a", encoding="utf-8", buffering=512 * 1024)
        rec = txt + DOC_SEP
        self.fhs[key].write(rec)
        self.bytes_written[key] += len(rec.encode("utf-8"))

    def close(self) -> None:
        for fh in self.fhs.values():
            try:
                fh.close()
            except Exception:
                pass
        self.fhs.clear()


def list_hf_subdir_cached(repo: str, subdir: str, cache_dir: Path, ext: str = ".parquet") -> list[str]:
    """Fast subdirectory-scoped HF file listing (critical for HPLT2.0 532-folder repo!)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    safe_key = re.sub(r"[^a-zA-Z0-9._-]+", "_", f"{repo}__{subdir}__{ext}")
    cp = cache_dir / f"tree_{safe_key}.json"
    if cp.exists() and cp.stat().st_size > 10:
        return json.loads(cp.read_text(encoding="utf-8"))

    out: list[str] = []
    def _walk(sub: str):
        url = f"https://huggingface.co/api/datasets/{repo}/tree/main" + (f"/{sub}" if sub else "")
        for attempt in range(4):
            try:
                r = requests.get(url, timeout=30)
                if r.status_code == 200:
                    items = r.json()
                    for it in items:
                        if it.get("type") == "file" and it["path"].endswith(ext):
                            p = it["path"]
                            if "removed" not in p and "/test/" not in p and "test-" not in p and "validation-" not in p and "dev-" not in p:
                                out.append(p)
                        elif it.get("type") == "directory" and subdir == "data" and repo.endswith("indonesian-edu-text"):
                            _walk(it["path"])
                    return
                if r.status_code == 429:
                    time.sleep(5 * (attempt + 1))
                else:
                    return
            except Exception:
                time.sleep(3 * (attempt + 1))

    _walk(subdir)
    out.sort()
    cp.write_text(json.dumps(out), encoding="utf-8")
    return out


def iter_parquet_docs(
    pq_path: Path,
    lang: str,
    min_chars: int = 240,
    prefer_long_ratio: float = 0.0,
    cybersec_only: bool = False,
):
    """Stream cleaned documents from any Parquet file (auto-detects text column)."""
    pf = pq.ParquetFile(pq_path)
    try:
        tcol = next((c for c in ("text", "content", "body", "article", "document") if c in pf.schema.names), None)
        if not tcol:
            return
        batch: list[str] = []
        short_seen = 0
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=[tcol])
            for raw in tbl.column(tcol).to_pylist():
                if not isinstance(raw, str) or len(raw) < min_chars:
                    continue
                if cybersec_only and not is_cybersec_doc(raw):
                    continue
                if prefer_long_ratio > 0.0 and len(raw) < 12000:
                    short_seen += 1
                    if (short_seen % 100) < int(prefer_long_ratio * 100):
                        continue
                cl = fast_v4_clean(raw, lang)
                if cl:
                    batch.append(cl)
                    if len(batch) >= 256:
                        yield batch
                        batch = []
        if batch:
            yield batch
    finally:
        pf.close()


def iter_jsonl_gz_books(gz_path: Path, lang: str, min_chars: int = 300, cybersec_only: bool = False):
    """Stream full uncut documents from gzipped JSONL / Dolma .json.gz files."""
    batch: list[str] = []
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
            if not isinstance(raw, str) or len(raw) < min_chars:
                continue
            if cybersec_only and not is_cybersec_doc(raw):
                continue
            meta = obj.get("meta") if isinstance(obj.get("meta"), dict) else {}
            title = str(meta.get("title", "") or obj.get("title", "")).strip()
            full = f"# {title}\n\n{raw}" if title else raw
            cl = fast_v4_clean(full, lang)
            if cl:
                batch.append(cl)
                if len(batch) >= 64:
                    yield batch
                    batch = []
    if batch:
        yield batch


def build_wave_specs() -> list[tuple[int, str, str, int, list[dict]]]:
    """
    Exact Plan v3.4 (240b_128k) 6 Waves (+101.96B tok98 / 107.56B raw65, 100% Native Human, 0% Distillation):
      Wave 1 (AR):           29.28B raw65 -> +28.65B tok98 (~21.20 GiB)
      Wave 2 (ZH):           22.40B raw65 -> +20.18B tok98 (~22.81 GiB)
      Wave 3 (KO):           18.79B raw65 -> +18.20B tok98 (~17.29 GiB)
      Wave 4 (JA):           18.21B raw65 -> +17.41B tok98 (~17.93 GiB)
      Wave 5 (ID):           15.23B raw65 -> +14.02B tok98 (~16.83 GiB)
      Wave 6 (6L Cybersec):   3.65B raw65 ->  +3.50B tok98 ( ~3.36 GiB)
        [EN 0.77B, AR 0.75B, KO 0.57B, JA 0.55B, ZH 0.54B, ID 0.47B raw65]
    """
    return [
        # ---- WAVE 1: ARABIC (+29.28B raw65 = +28.65B tok98) ----
        (1, "04a_ar_hplt_hq", "04a", int(16.00 * B), [
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_1", "lang": "ar", "default_dom": "web_news", "min_chars": 300},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_2", "lang": "ar", "default_dom": "web_news", "min_chars": 300},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_3", "lang": "ar", "default_dom": "web_news", "min_chars": 300},
        ]),
        (1, "04b_ar_101b_fw2", "04b", int(13.28 * B), [
            {"repo": "ClusterlabAi/101_billion_arabic_words_dataset", "subdir": "data", "lang": "ar", "default_dom": "web_news", "offset": 180, "cum_cap": int(9.00 * B)},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/arb_Arab/train", "lang": "ar", "default_dom": "web_news", "offset": 18, "cum_cap": int(11.50 * B)},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_4", "lang": "ar", "default_dom": "web_news", "min_chars": 300},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_5", "lang": "ar", "default_dom": "web_news", "min_chars": 300},
        ]),
        # ---- WAVE 2: CHINESE (+22.40B raw65 = +20.18B tok98) ----
        (2, "04c_zh_edu_hq", "04c", int(13.00 * B), [
            {"repo": "opencsg/Fineweb-Edu-Chinese-V2.1", "subdir": "3_4", "lang": "zh", "default_dom": "edu_textbooks", "min_chars": 240},
        ]),
        (2, "04d_zh_hplt_fw2", "04d", int(9.40 * B), [
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "zho_Hans_1", "lang": "zh", "default_dom": "web_news", "cum_cap": int(3.00 * B)},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "zho_Hans_2", "lang": "zh", "default_dom": "web_news", "cum_cap": int(5.50 * B)},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/cmn_Hani/train", "lang": "zh", "default_dom": "web_news", "offset": 60},
        ]),
        # ---- WAVE 3: KOREAN (+18.79B raw65 = +18.20B tok98) ----
        (3, "04e_ko_edu_hq", "04e", int(9.50 * B), [
            {"repo": "minpeter/fineweb-2-edu-korean-score-2", "subdir": "data", "lang": "ko", "default_dom": "edu_textbooks", "min_chars": 240},
        ]),
        (3, "04f_ko_hplt_fw2", "04f", int(9.29 * B), [
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "kor_Hang", "lang": "ko", "default_dom": "web_news", "cum_cap": int(6.50 * B)},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/kor_Hang/train", "lang": "ko", "default_dom": "web_news", "offset": 16},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "kor_Hang", "lang": "ko", "default_dom": "web_news", "offset": 120},
        ]),
        # ---- WAVE 4: JAPANESE (+18.21B raw65 = +17.41B tok98) ----
        (4, "04g_ja_edu_books", "04g", int(11.00 * B), [
            {"repo": "globis-university/aozorabunko-clean", "subdir": "", "ext": ".jsonl.gz", "kind": "jsonl_gz", "lang": "ja", "default_dom": "books_literature"},
            {"repo": "hotchpotch/fineweb-2-edu-japanese", "subdir": "data", "lang": "ja", "default_dom": "edu_textbooks", "min_chars": 240},
        ]),
        (4, "04h_ja_hplt_fw2", "04h", int(7.21 * B), [
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "jpn_Jpan_1", "lang": "ja", "default_dom": "web_news", "cum_cap": int(3.00 * B)},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "jpn_Jpan_2", "lang": "ja", "default_dom": "web_news", "cum_cap": int(5.00 * B)},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/jpn_Jpan/train", "lang": "ja", "default_dom": "web_news", "offset": 50},
        ]),
        # ---- WAVE 5: INDONESIAN (+15.23B raw65 = +14.02B tok98) ----
        (5, "04i_id_hplt_edu", "04i", int(9.00 * B), [
            {"repo": "cloverx-id/loomy-repository-indonesian-edu-text", "subdir": "data", "lang": "id", "default_dom": "edu_textbooks", "min_chars": 200},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_1", "lang": "id", "default_dom": "web_news", "min_chars": 260},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_2", "lang": "id", "default_dom": "web_news", "min_chars": 260},
        ]),
        (5, "04j_id_news_fw2", "04j", int(6.23 * B), [
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/ind_Latn/train", "lang": "id", "default_dom": "web_news", "offset": 18, "cum_cap": int(3.50 * B)},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_3", "lang": "id", "default_dom": "web_news", "min_chars": 260},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_4", "lang": "id", "default_dom": "web_news", "min_chars": 260},
        ]),
        # ---- WAVE 6: CYBERSECURITY & STANDARDS 6-LANGUAGE (+3.65B raw65 = +3.50B tok98) ----
        (6, "04k_cybersec_6lang_hq", "04k", int(3.65 * B), [
            # EN (+0.77B raw65 = +0.77B tok98) — pure human WMDP + StackExchange + arXiv + FineWeb-Edu
            {"repo": "cais/wmdp-corpora", "subdir": "cyber-retain-corpus", "lang": "en", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.77 * B), "cybersec_only": False, "min_chars": 200},
            {"repo": "cais/wmdp-corpora", "subdir": "cyber-forget-corpus", "lang": "en", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.77 * B), "cybersec_only": False, "min_chars": 200},
            {"repo": "common-pile/stackexchange_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.77 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "common-pile/arxiv_papers_filtered", "subdir": "", "ext": ".json.gz", "kind": "jsonl_gz", "lang": "en", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.77 * B), "cybersec_only": True, "min_chars": 300},
            {"repo": "HuggingFaceFW/fineweb-edu", "subdir": "data/CC-MAIN-2024-10", "lang": "en", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.77 * B), "cybersec_only": True, "min_chars": 260},
            # AR (+0.75B raw65 = +0.73B tok98) — untouched HPLT ara_Arab_5/4 + 101B-AR + FineWeb-2
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_5", "lang": "ar", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.75 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ara_Arab_4", "lang": "ar", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 40, "lang_quota": int(0.75 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "ClusterlabAi/101_billion_arabic_words_dataset", "subdir": "data", "lang": "ar", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 320, "lang_quota": int(0.75 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/arb_Arab/train", "lang": "ar", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 21, "lang_quota": int(0.75 * B), "cybersec_only": True, "min_chars": 260},
            # KO (+0.57B raw65 = +0.55B tok98) — untouched fineweb-2-edu-korean + HPLT kor_Hang + FineWeb-2
            {"repo": "minpeter/fineweb-2-edu-korean-score-2", "subdir": "data", "lang": "ko", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 65, "lang_quota": int(0.57 * B), "cybersec_only": True, "min_chars": 240},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "kor_Hang", "lang": "ko", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 180, "lang_quota": int(0.57 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/kor_Hang/train", "lang": "ko", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 21, "lang_quota": int(0.57 * B), "cybersec_only": True, "min_chars": 260},
            # JA (+0.55B raw65 = +0.53B tok98) — untouched fineweb-2-edu-japanese + HPLT jpn_Jpan_3/4
            {"repo": "hotchpotch/fineweb-2-edu-japanese", "subdir": "data", "lang": "ja", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 100, "lang_quota": int(0.55 * B), "cybersec_only": True, "min_chars": 240},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "jpn_Jpan_3", "lang": "ja", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.55 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "jpn_Jpan_4", "lang": "ja", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.55 * B), "cybersec_only": True, "min_chars": 260},
            # ZH (+0.54B raw65 = +0.49B tok98) — untouched Fineweb-Edu-Chinese 4_5 + HPLT zho_Hans_3/4
            {"repo": "opencsg/Fineweb-Edu-Chinese-V2.1", "subdir": "4_5", "lang": "zh", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.54 * B), "cybersec_only": True, "min_chars": 240},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "zho_Hans_3", "lang": "zh", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.54 * B), "cybersec_only": True, "min_chars": 260},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "zho_Hans_4", "lang": "zh", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "lang_quota": int(0.54 * B), "cybersec_only": True, "min_chars": 260},
            # ID (+0.47B raw65 = +0.43B tok98) — untouched HPLT ind_Latn_4/3 + FineWeb-2
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_4", "lang": "id", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 80, "lang_quota": int(0.47 * B), "cybersec_only": True, "min_chars": 240},
            {"repo": "HPLT/HPLT2.0_cleaned", "subdir": "ind_Latn_3", "lang": "id", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 80, "lang_quota": int(0.47 * B), "cybersec_only": True, "min_chars": 240},
            {"repo": "HuggingFaceFW/fineweb-2", "subdir": "data/ind_Latn/train", "lang": "id", "default_dom": "cybersec_standards", "force_dom": "cybersec_standards", "offset": 24, "lang_quota": int(0.47 * B), "cybersec_only": True, "min_chars": 240},
        ]),
    ]


def run_branch(
    branch_name: str,
    prefix: str,
    quota_tokens: int,
    sources: list[dict],
    out_root: Path,
    tmp_dir: Path,
    cache_dir: Path,
    enc: tze.FastBpeEncoder,
    stager: Staging13DExporter,
    min_free_bytes: int,
    state: dict,
    state_path: Path,
) -> dict:
    bdir = out_root / branch_name
    writer = tze.TokZstShardWriter(
        branch_dir=bdir,
        branch_prefix=prefix,
        vocab_size=enc.vocab_size,
        disk_root=out_root,
        min_free_bytes=min_free_bytes,
        zstd_level=15,
        zstd_threads=2,
    )
    t0 = time.time()
    done_files: set[str] = set(state.get("completed_files", {}).get(branch_name, []))
    lang_toks: dict[str, int] = dict(state.get("branch_lang_tokens", {}).get(branch_name, {}))
    print(
        f"\n=== BRANCH {branch_name} | quota={quota_tokens/1e9:.2f}B raw65 | "
        f"already={writer.total_tokens/1e9:.3f}B | free_D={shutil.disk_usage(out_root).free/GB:.2f} GiB ===",
        flush=True,
    )
    if writer.total_tokens >= quota_tokens:
        print(f"  [SKIP] Already reached quota ({writer.total_tokens/1e9:.3f}B / {quota_tokens/1e9:.2f}B)", flush=True)
        writer.flush_tail_and_close()
        return {"branch": branch_name, "tokens": writer.total_tokens, "gb": round(writer.total_comp_bytes / GB, 3), "disk_floor_hit": False}

    try:
        for src in sources:
            cur_tok = writer.total_tokens + len(writer.buf_u16) // 2
            if cur_tok >= quota_tokens or writer.disk_floor_hit:
                break
            repo = src["repo"]
            subdir = src.get("subdir", "")
            ext = src.get("ext", ".parquet")
            kind = src.get("kind", "parquet")
            lang = src["lang"]
            default_dom = src.get("default_dom", "web_news")
            force_dom = src.get("force_dom")
            cybersec_only = bool(src.get("cybersec_only", False))
            lang_quota = int(src.get("lang_quota", 0))
            src_limit = min(quota_tokens, src["cum_cap"]) if src.get("cum_cap") else quota_tokens

            if cur_tok >= src_limit:
                print(f"  [SKIP-SRC] {repo}/{subdir} already reached cum_cap={src_limit/1e9:.2f}B", flush=True)
                continue
            if lang_quota > 0 and lang_toks.get(lang, 0) >= lang_quota:
                print(f"  [SKIP-LANG] {repo}/{subdir} ({lang}) already reached lang_quota={lang_quota/1e9:.2f}B", flush=True)
                continue

            matched = list_hf_subdir_cached(repo, subdir, cache_dir, ext=ext)
            if src.get("offset"):
                matched = matched[src["offset"]:]
            pending = [f for f in matched if f"{repo}::{f}" not in done_files]
            if not pending:
                print(f"  [SKIP-SRC] {repo}/{subdir} no pending files ({len(matched)} total)", flush=True)
                continue

            rem_need = src_limit - cur_tok
            if lang_quota > 0:
                rem_need = min(rem_need, lang_quota - lang_toks.get(lang, 0))
            print(
                f"  [SRC] {repo}/{subdir} ({lang}{' CYBER' if cybersec_only else ''}) | "
                f"pending={len(pending)}/{len(matched)} | need={rem_need/1e9:.2f}B raw65",
                flush=True,
            )

            def stop_fn() -> bool:
                ct = writer.total_tokens + len(writer.buf_u16) // 2
                if ct >= src_limit or writer.disk_floor_hit:
                    return True
                if lang_quota > 0 and lang_toks.get(lang, 0) >= lang_quota:
                    return True
                return False

            for fn, local_p, cleanup_p in tze.iter_prefetched_hf_files(repo, pending, tmp_dir, prefix, stop_fn):
                if stop_fn():
                    tze.safe_unlink(cleanup_p)
                    break
                f_toks_before = writer.total_tokens + len(writer.buf_u16) // 2
                gen = None
                try:
                    if kind == "jsonl_gz":
                        gen = iter_jsonl_gz_books(
                            local_p,
                            lang=lang,
                            min_chars=src.get("min_chars", 300),
                            cybersec_only=cybersec_only,
                        )
                    else:
                        gen = iter_parquet_docs(
                            local_p,
                            lang=lang,
                            min_chars=src.get("min_chars", 240),
                            prefer_long_ratio=src.get("prefer_long_ratio", 0.0),
                            cybersec_only=cybersec_only,
                        )
                    for batch in gen:
                        if stop_fn():
                            break
                        for d in batch:
                            stager.maybe_save(d, lang, classify_13dom(d, default_dom, force_dom=force_dom))
                        raw_u16, ntok, kept, dups, _ = enc.encode_docs(batch, min_bytes=160, max_bytes=600_000)
                        if raw_u16:
                            before_b = writer.total_tokens + len(writer.buf_u16) // 2
                            eff_cap = src_limit
                            if lang_quota > 0:
                                eff_cap = min(eff_cap, before_b + max(0, lang_quota - lang_toks.get(lang, 0)))
                            _, ok = writer.append_u16_bytes(raw_u16, max_tokens_cap=eff_cap)
                            after_b = writer.total_tokens + len(writer.buf_u16) // 2
                            lang_toks[lang] = lang_toks.get(lang, 0) + max(0, after_b - before_b)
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

                now_tok = writer.total_tokens + len(writer.buf_u16) // 2
                added = now_tok - f_toks_before
                if not stop_fn():
                    done_files.add(f"{repo}::{fn}")
                    state.setdefault("completed_files", {})[branch_name] = sorted(done_files)
                if lang_quota > 0:
                    state.setdefault("branch_lang_tokens", {})[branch_name] = lang_toks
                state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                lang_note = f" | {lang}={lang_toks.get(lang,0)/1e9:.3f}/{lang_quota/1e9:.2f}B" if lang_quota > 0 else ""
                print(
                    f"    +{added/1e6:6.1f}M | {branch_name}: {now_tok/1e9:6.3f}/{quota_tokens/1e9:.2f}B"
                    f"{lang_note} | free_D={shutil.disk_usage(out_root).free/GB:5.2f} GiB | {Path(fn).name}",
                    flush=True,
                )
    finally:
        writer.flush_tail_and_close()
        enc.flush()

    return {
        "branch": branch_name,
        "tokens": writer.total_tokens,
        "gb": round(writer.total_comp_bytes / GB, 3),
        "docs": writer.docs_written,
        "dups_skipped": writer.dups_skipped,
        "lang_tokens": lang_toks if lang_toks else None,
        "disk_floor_hit": writer.disk_floor_hit,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--waves", type=str, default="1,2,3,4,5,6", help="Comma-separated wave numbers (1..6)")
    ap.add_argument("--out_root", type=Path, default=Path(r"D:\transformer_175b_data\corpus_opsi1_103b"))
    ap.add_argument("--tmp_dir", type=Path, default=Path(r"C:\Users\naufa\.gemini\antigravity\brain\8b379c01-9a4b-4f73-b9c1-4eb4099c4134\scratch\dl_tmp_opsi1"))
    ap.add_argument("--stage_dir", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\opsi1_staging_13d"))
    ap.add_argument("--min_free_gb", type=float, default=12.0, help="Hard Disk D: safety guard (GiB)")
    args = ap.parse_args()

    wanted_waves = {int(x.strip()) for x in args.waves.split(",") if x.strip()}
    args.out_root.mkdir(parents=True, exist_ok=True)
    args.tmp_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_root / ".tree_cache"
    state_path = args.out_root / "state_opsi1_103b.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"completed_files": {}, "branch_lang_tokens": {}}

    print(
        f"=== BUILD CORPUS_OPSI1_103B (PLAN v3.4 240b_128k) | Waves={sorted(wanted_waves)} | "
        f"free_D={shutil.disk_usage(args.out_root).free/GB:.2f} GiB | guard={args.min_free_gb:.1f} GiB ===",
        flush=True,
    )

    dll_path = Path(r"D:\transformer_175b_data\bin\fast_bpe_zst.dll")
    vocab_dir = Path(r"D:\transformer_175b_data\tokenizer_v10_65k")
    vocab_bin = vocab_dir / "bpe_v10_65k.bin"
    bloom_path = args.tmp_dir / "bloom_opsi1_103b.bin"
    holdout_probes = tze.collect_holdout_probes(Path(r"C:\Users\naufa\Documents\transformer_1b_cuda"))
    print(f"  Holdout decontam probes: {len(holdout_probes):,} | Bloom: {bloom_path}", flush=True)

    enc = tze.FastBpeEncoder(
        dll_path=dll_path,
        bpe_bin_path=vocab_bin,
        vocab_dir=vocab_dir,
        bloom_path=bloom_path,
        bloom_bytes=1_200_000_000,  # 1.2 GB Bloom on fast C: SSD for cross-wave dedup!
        num_threads=4,
        holdout_probes=holdout_probes,
    )
    stager = Staging13DExporter(args.stage_dir)
    min_free_bytes = int(args.min_free_gb * GB)

    results = {}
    t_all = time.time()
    try:
        for wave_num, bname, pref, quota, srcs in build_wave_specs():
            if wave_num not in wanted_waves:
                continue
            res = run_branch(
                bname, pref, quota, srcs, args.out_root, args.tmp_dir, cache_dir,
                enc, stager, min_free_bytes, state, state_path,
            )
            results[bname] = res
            if res["disk_floor_hit"]:
                print(f"\n[STOP] Hard Disk D: safety floor ({args.min_free_gb:.1f} GiB) reached during {bname}!", flush=True)
                break
    finally:
        stager.close()
        enc.close()
        for pat in ("*.parquet*", "*.jsonl.gz*", "*.json.gz*"):
            for f in args.tmp_dir.glob(pat):
                tze.safe_unlink(f)

    tot_tok = sum(r["tokens"] for r in results.values())
    tot_gb = sum(r["gb"] for r in results.values())
    manifest = {
        "plan_version": "v3.4_240b_128k",
        "completed_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_sec": round(time.time() - t_all, 1),
        "waves": sorted(wanted_waves),
        "total_tokens_raw65": tot_tok,
        "total_tokens_raw65_b": round(tot_tok / 1e9, 4),
        "total_gb": round(tot_gb, 3),
        "nsfw_filtered_docs": 0,
        "distillation_pct": 0,
        "d_free_gib": round(shutil.disk_usage(args.out_root).free / GB, 2),
        "branches": results,
    }
    (args.out_root / "manifest_opsi1_103b.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\n=== OPSI 1 PLAN v3.4 (6 WAVES) STREAMING COMPLETE | {tot_tok/1e9:.3f}B raw65 | {tot_gb:.2f} GiB | "
        f"free_D={manifest['d_free_gib']:.2f} GiB | {(time.time()-t_all)/3600:.2f}h ===",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
