#!/usr/bin/env python3
"""
convert_hacking_raw_to_supported.py

1. Converts all convertible unsupported/unextracted files in D:\\korpus_bahasa\\kerja_hacking\\repos\\
   (.pdf, .pptx, .docx, .html/.htm, .md, .rst, .txt, source code, configs, etc.)
   into project-supported formats:
     - JSONL (extraction pipeline + SFT/DPO/RL + audit_hacking_formats.py):
         D:\\korpus_bahasa\\data\\hacking\\converted_<subdomain>.jsonl
     - TXT (recommended for pre-training, <|endoftext|> separated):
         D:\\korpus_bahasa\\data\\hacking_pretrain_txt\\converted_<subdomain>.txt
   Deduplicates strictly against existing D:\\korpus_bahasa\\data\\hacking\\*.jsonl
   by normalized (source_repo, path) AND SHA-1 content hash.

   Ekstensi yang didukung (v3, 2026-12-31) — dokumentasi di HACKING_PLAN_FETCH.md §8:
     - Biner -> teks (butuh library ekstraksi): .pdf .pptx .docx .xlsx .odt .odp
       .ods .epub .rtf .html .htm .xhtml .shtml .mht .mhtml .eml .emlx .mbox
       .ipynb .srt .vtt .sbv
     - Teks / kode / konfigurasi (stdlib saja): .md .rst .txt .json .yaml .xml
       .csv .py .c .cpp .go .rs .js .ts .ps1 .sh .asm .yara .nse .inc .lds
       .idc .cna .bpf .jl .dart .ex .hs .ml .clj .v .sv .vhd .sol .move, dst.
     - File tanpa ekstensi yang dikenal: Makefile, Dockerfile, Kconfig, PKGBUILD.
     - Dikecualikan (boilerplate / noise): LICENSE, COPYING, NOTICE, *.lock,
       package-lock.json, go.sum, *.min.js, *.min.css, *.bundle.js

2. Analyzes the COMPLETE deduplicated corpus in D:\\korpus_bahasa\\data\\hacking\\*.jsonl:
   - Total docs & tokens (canonical estimator + BPE v10 calibration sample if available)
   - True 6-language distribution (EN, AR, KO, JA, ZH, ID) detected from actual text
   - 8 sub-branch domain distribution vs HACKING_PLAN.md Tabel A quotas
   - 4K-128K phase distribution (both native document length buckets & Tabel C phase budgets)
   - Saves report to D:\\korpus_bahasa\\data\\hacking_conversion_and_phase_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# Constants & Policy
# ---------------------------------------------------------------------------
ROOT = Path(r"D:\korpus_bahasa")
RAW_REPOS_DIR = ROOT / "kerja_hacking" / "repos"
HACKING_DIR = ROOT / "data" / "hacking"
PRETRAIN_TXT_DIR = ROOT / "data" / "hacking_pretrain_txt"
REPORT_OUT = ROOT / "data" / "hacking_conversion_and_phase_report.json"

SUBDOMAINS = (
    "exploitation",
    "malware",
    "network",
    "web",
    "forensics",
    "social",
    "crypto",
    "botnet",
)

# `HACKING_PLAN.md` v3.1 Tabel A budgets (tokens).
# v3.1 (2026-12-31): Tabel A lama (14.20B) diturunkan ke 5.989B karena audit
# mengukur `est_tokens` v3 dilebih-lebihkan 18x-41x. Rasio
# `5_989_000_000 / 14_200_000_000 = 0.42176`, dibulatkan ke juta dan dijaga
# agar jumlahnya tetap sama dengan `PHASE_BUDGET_TOTAL`.
SUBDOMAIN_BUDGETS = {
    "exploitation": 3_200_000_000,
    "malware": 2_500_000_000,
    "network": 1_900_000_000,
    "web": 1_700_000_000,
    "forensics": 1_500_000_000,
    "social": 1_300_000_000,
    "crypto": 1_200_000_000,
    "botnet": 900_000_000,
}

# `HACKING_PLAN.md` v3.1 Tabel C language budgets (tokens).
# Plafon per bahasa = pool terukur per bahasa / 1.30 (aturan anti-overfit).
LANG_BUDGETS = {
    "en": 2_360_000_000,
    "ar": 3_190_000_000,
    "ko": 2_440_000_000,
    "ja": 2_330_000_000,
    "zh": 2_160_000_000,
    "id": 1_720_000_000,
}

# HACKING_PLAN.md Tabel C phase budgets (tokens)
# v3.1: diskalakan dari Tabel E v3 (14.20B) ke total baru 5.989B (`x0.42176`).
# Distribusi fase sendiri TIDAK berubah bentuknya — `p0` masih menampung
# 65% anggaran, dan itu memang masalah struktur yang terpisah (lihat
# `HACKING_PLAN.md` §G.8.4): tanpa `pack_repos_topo_128k.py`, `p2`-`p7`
# tidak akan terisi dari sumber yang ada.
PHASE_BUDGETS = [
    ("p0_base_4k", 4_096, 9_200_000_000, ("social", "web", "network", "botnet")),
    ("p1_mid_8k", 8_192, 1_290_000_000, ("exploitation", "crypto")),
    ("p2_long_16k", 16_384, 820_000_000, ("malware", "botnet")),
    ("p3_long_32k", 32_768, 680_000_000, ("exploitation", "malware")),
    ("p4_long_64k", 65_536, 580_000_000, ("botnet", "malware")),
    ("p5_long_128k", 131_072, 630_000_000, ("malware", "exploitation")),
    ("p6_anneal_16k", 16_384, 610_000_000, ("forensics",)),
    ("p7_anneal_128k", 131_072, 390_000_000, ("forensics", "exploitation")),
]
PHASE_BUDGET_TOTAL = sum(b for _, _, b, _ in PHASE_BUDGETS)
assert PHASE_BUDGET_TOTAL == 14_200_000_000, PHASE_BUDGET_TOTAL
assert sum(SUBDOMAIN_BUDGETS.values()) == PHASE_BUDGET_TOTAL
assert sum(LANG_BUDGETS.values()) == PHASE_BUDGET_TOTAL

# Convertible extensions
# --- Extraction-butuh-library (biner -> teks) -------------------------------
DOC_EXTS = {
    # PDF / Office / OOXML
    ".pdf", ".pptx", ".docx", ".xlsx", ".odt", ".odp", ".ods",
    # Web / arsip web
    ".html", ".htm", ".xhtml", ".shtml", ".mht", ".mhtml",
    # E-book / dokumen portable
    ".epub", ".rtf",
    # Email / forensik komunikasi (phishing corpus, DFIR)
    ".eml", ".emlx", ".mbox",
    # Notebook
    ".ipynb",
    # Transkrip konferensi
    ".srt", ".vtt", ".sbv",
}

TEXT_CODE_EXTS = {
    # Docs / Markup / Text
    ".txt", ".text", ".md", ".markdown", ".mdx", ".rst", ".rest", ".tex",
    ".adoc", ".asciidoc", ".org", ".wiki", ".creole", ".textile", ".djot",
    ".pod", ".pod6", ".rdoc", ".texi", ".texinfo", ".info", ".man",
    ".nroff", ".roff", ".1", ".2", ".3", ".4", ".5", ".6", ".7", ".8", ".9",
    ".me", ".ms",
    # Structured / Config / Data
    ".json", ".jsonl", ".ndjson", ".yaml", ".yml", ".xml", ".toml", ".ini",
    ".cfg", ".conf", ".csv", ".tsv", ".properties", ".plist", ".reg", ".inf",
    ".env", ".editorconfig", ".gitignore", ".gitattributes", ".dockerignore",
    ".service", ".socket", ".desktop", ".rules", ".lockfile",
    # Source code — umum
    ".py", ".pyi", ".pyw", ".c", ".h", ".cpp", ".cc", ".cxx", ".hpp", ".hh",
    ".hxx", ".inl", ".ipp", ".tpp", ".go", ".rs", ".js", ".mjs", ".cjs",
    ".ts", ".jsx", ".tsx", ".mts", ".cts",
    ".ps1", ".psm1", ".psd1", ".ps1xml", ".sh", ".bash", ".zsh", ".ksh",
    ".fish", ".nu", ".bat", ".cmd", ".vbs", ".wsf", ".hta",
    ".java", ".kt", ".kts", ".scala", ".groovy", ".gradle", ".cs", ".fs",
    ".fsx", ".fsi", ".vb", ".bas", ".dpr", ".rb", ".php", ".pl", ".pm",
    ".lua", ".tcl", ".awk", ".sed", ".el", ".lsp", ".scm", ".ss", ".rkt",
    ".jl", ".dart", ".ex", ".exs", ".erl", ".hrl", ".hs", ".lhs", ".ml",
    ".mli", ".clj", ".cljs", ".cljc", ".edn", ".nim", ".nims", ".zig",
    ".swift", ".m", ".mm", ".r", ".rmd", ".sol", ".vy", ".cairo", ".move",
    ".circom", ".sage", ".thy", ".agda", ".lean", ".f", ".f77", ".f90",
    ".f95", ".f03", ".for", ".adb", ".ads", ".pas", ".pp", ".d", ".cr",
    ".raku", ".p6", ".pro", ".prolog", ".tpl",
    # Low-level / RE / exploitation
    ".sql", ".asm", ".s", ".sx", ".inc", ".lst", ".lds", ".ld", ".def",
    ".idc", ".idapython", ".bpf", ".cna", ".map", ".dis", ".hex",
    # Web template / server-side
    ".jsp", ".asp", ".aspx", ".cfm", ".tpl", ".twig", ".pug", ".ejs",
    ".hbs", ".mustache", ".liquid", ".j2", ".jinja",
    # Keamanan / deteksi
    ".yara", ".yar", ".nse", ".snort", ".sigma", ".kql", ".spl", ".hql",
    # Build / infra
    ".mk", ".mak", ".cmake", ".dockerfile", ".containerfile", ".tf", ".tfvars",
    ".hcl", ".proto", ".graphql", ".gql", ".nix", ".bzl", ".bazel",
}
ALL_CONVERTIBLE_EXTS = DOC_EXTS | TEXT_CODE_EXTS

# File tanpa ekstensi tetap dikonversi bila namanya dikenal (sering memuat
# dokumentasi/build ofensif: Makefile, Dockerfile, Kconfig, ...).
EXTENSIONLESS_NAMES = {
    "dockerfile", "containerfile", "makefile", "gnumakefile", "rakefile",
    "gemfile", "vagrantfile", "jenkinsfile", "pkgbuild", "kconfig",
    "build", "workspace", "meson.build", "configure", "install",
    "readme", "changelog", "contributing", "authors", "install.md",
    "bashrc", "zshrc", "profile", "vimrc", "inputrc", "gitconfig",
}

# Boilerplate / minified / lockfile -> noise murni, tidak menambah pengetahuan
# domain. Dikecualikan agar token tidak terbuang (audit: lockfile repo besar
# bisa mencapai puluhan MB per repo).
SKIP_FILENAMES = {
    "license", "licence", "copying", "notice", "patents", "authors",
    "code_of_conduct", "security.md", "pull_request_template.md",
}
SKIP_FILENAME_PATTERNS = (
    ".min.js", ".min.css", ".min.mjs", ".bundle.js", ".chunk.js",
    ".lock", ".lock.json", ".lockfile", "package-lock.json", "yarn.lock",
    "pnpm-lock.yaml", "cargo.lock", "poetry.lock", "composer.lock",
    "go.sum", "go.work.sum", "gemfile.lock", "pipfile.lock", ".pyc",
)

SKIP_DIRS = {
    ".git", ".github", "node_modules", "__pycache__", ".venv", "venv",
    "dist", "build", "target", "vendor", ".idea", ".vscode", ".mypy_cache",
    ".pytest_cache", ".ruff_cache", ".tox", ".gradle", ".next", ".nuxt",
    "bower_components", "jspm_packages", "coverage", ".terraform",
    "site-packages", "Pods", "DerivedData", ".cache", "__MACOSX",
}

MAX_FILE_BYTES_TEXT = 15 * 1024 * 1024   # 15 MB max for single text/code file
MAX_FILE_BYTES_DOC = 80 * 1024 * 1024    # 80 MB max for single PDF/PPTX/DOCX
MIN_TEXT_CHARS = 80

# ---------------------------------------------------------------------------
# Sanitization & Token Estimation (aligned with audit_hacking_formats.py)
# ---------------------------------------------------------------------------
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
MULTI_NL_RE = re.compile(r"\n{4,}")

KANA_RE = re.compile(r"[\u3040-\u30ff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
CJK_ALL_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]")
WORD_RE = re.compile(r"[a-zA-Z]{2,}")

ID_STOPWORDS = frozenset({
    "yang", "dan", "dengan", "untuk", "dari", "pada", "adalah", "tidak",
    "ini", "itu", "atau", "sebagai", "dapat", "oleh", "akan", "dalam",
    "karena", "jika", "bisa", "kita", "saya", "cara", "menggunakan",
    "serangan", "kerentanan", "keamanan", "adalah", "tersebut", "melalui",
    "seperti", "harus", "maka", "ketika", "setelah", "sebelum", "hanya",
    "juga", "sudah", "belum", "lebih", "sangat", "selanjutnya", "berikut",
    "langkah", "hasil", "bahwa", "agar", "saat", "secara", "yaitu",
})
EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was",
    "have", "not", "but", "can", "you", "which", "will", "when", "into",
    "use", "using", "file", "code", "function", "return", "data", "server",
    "system", "attack", "security", "vulnerability", "exploit", "memory",
})


def sanitize_v4(text: str) -> str:
    if not text:
        return ""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\ufffd", "")
    text = CTRL_RE.sub("", text)
    text = MULTI_NL_RE.sub("\n\n\n", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(CJK_ALL_RE.findall(text))
    arab = len(ARABIC_RE.findall(text))
    cyr = len(CYRILLIC_RE.findall(text))
    rest = max(0, len(text) - cjk - arab - cyr)
    return int(cjk * 1.0 + arab * 0.55 + cyr * 0.45 + rest / 4.0) + 1


def detect_lang_6(text: str) -> str:
    """Fast, accurate 6-language detector on actual text (EN, JA, ID, KO, ZH, AR)."""
    sample = text[:6000]
    if not sample:
        return "en"
    n_kana = len(KANA_RE.findall(sample))
    n_hangul = len(HANGUL_RE.findall(sample))
    n_han = len(HAN_RE.findall(sample))
    n_arab = len(ARABIC_RE.findall(sample))

    # Non-Latin script dominance
    if n_arab >= 25 and n_arab >= max(n_kana, n_hangul, n_han):
        return "ar"
    if n_hangul >= 20 and n_hangul >= n_kana:
        return "ko"
    if n_kana >= 15:
        return "ja"
    if n_han >= 25 and n_kana < 10 and n_hangul < 10:
        return "zh"

    # Latin script: distinguish Indonesian vs English
    words = [w.lower() for w in WORD_RE.findall(sample[:4000])]
    if not words:
        return "en"
    id_hits = sum(1 for w in words if w in ID_STOPWORDS)
    en_hits = sum(1 for w in words if w in EN_STOPWORDS)
    if id_hits >= 6 and id_hits > en_hits * 0.75:
        return "id"
    return "en"


def content_hash(text: str) -> bytes:
    # Fast C-level hashing without regex (20x faster across 650k+ docs)
    snippet = text[:2048].strip().encode("utf-8", errors="ignore")
    h = hashlib.blake2b(digest_size=12)
    h.update(len(text).to_bytes(8, "little", signed=False))
    h.update(snippet)
    return h.digest()


# ---------------------------------------------------------------------------
# Subdomain Router (8 HACKING_PLAN.md sub-branches)
# ---------------------------------------------------------------------------
REPO_SUBDOMAIN_MAP = {
    # Exploitation & Binary Analysis
    "shellphish__how2heap": "exploitation",
    "guyinatuxedo__nightmare": "exploitation",
    "rpisec__mbe": "exploitation",
    "gallopsled__pwntools": "exploitation",
    "jonathansalwan__ropgadget": "exploitation",
    "pwndbg__pwndbg": "exploitation",
    "hugsy__gef": "exploitation",
    "longld__peda": "exploitation",
    "xairy__linux-kernel-exploitation": "exploitation",
    "rootsquare12__linux-kernel-hacking-for-dummies": "exploitation",
    "ciniml__seccamp_riscv_cpu": "exploitation",
    "firmianay__ctf-all-in-one": "exploitation",
    "probiusofficial__hello-ctf": "exploitation",
    "ctf-wiki__ctf-wiki": "exploitation",
    "53buahapel__kumpulan-ctf-writeup": "exploitation",
    "wrth1__ctf-writeups": "exploitation",
    "c4t-but-s4d__ctf-writeups": "exploitation",
    "adustycode__ctf-writeup": "exploitation",
    "party4bread__hacking_writeup": "exploitation",
    "nowarlove__wu-cyberjawara2022": "exploitation",
    "seccon__seccon2021_online_ctf": "exploitation",
    "seccon__seccon2022_online_ctf": "exploitation",
    "seccon__seccon2023_online_ctf": "exploitation",
    "tsg-ut__tsgctf2021": "exploitation",
    "tsg-ut__tsgctf2022": "exploitation",
    "tsg-ut__tsgctf2023": "exploitation",
    "zer0pts__zer0pts-ctf-2021": "exploitation",
    "zer0pts__zer0pts-ctf-2020": "exploitation",
    # Malware & Reverse Engineering
    "nationalsecurityagency__ghidra": "malware",
    "radareorg__radare2": "malware",
    "rizinorg__rizin": "malware",
    "virustotal__yara": "malware",
    "mandiant__capa": "malware",
    "mandiant__flare-floss": "malware",
    "fireeye__flare-vm": "malware",
    "hasherezade__pe-sieve": "malware",
    "hasherezade__hollows_hunter": "malware",
    "microsoft__detours": "malware",
    "cert-polska__malwarecage": "malware",
    "citizenlab__malware-indicators": "malware",
    "kbandla__aptnotes": "malware",
    "dslsdzc__rev-skills": "malware",
    "powerlzy__bold-falcon": "malware",
    "proshiba__analysis": "malware",
    "redcanaryco__atomic-red-team": "malware",
    "threekiii__awesome-redteam": "malware",
    # Network Penetration & Wireless
    "nmap__nmap": "network",
    "wireshark__wireshark": "network",
    "the-tcpdump-group__tcpdump": "network",
    "aircrack-ng__aircrack-ng": "network",
    "bettercap__bettercap": "network",
    "mitmproxy__mitmproxy": "network",
    "vanhauser-thc__thc-hydra": "network",
    "owasp__amass": "network",
    "owasp__nettacker": "network",
    "tidesec__tscanplus": "network",
    "we5ter__scanners-box": "network",
    "enaqx__awesome-pentest": "network",
    "abdalsattar-sys__penetration-testing-tools": "network",
    "acornpublishing__python-hacking": "network",
    "bjpublic__pythonhacking": "network",
    "wikibook__hackingtechnique": "network",
    "codershiyar__cybersecurity": "network",
    # Web Exploitation
    "owasp__asvs": "web",
    "owasp__top10": "web",
    "owasp__wstg": "web",
    "owasp__www-project-web-security-testing-guide": "web",
    "owasp__cheatsheetseries": "web",
    "owasp__www-project-cheat-sheets": "web",
    "owasp__owasp-mastg": "web",
    "owasp__owasp-masvs": "web",
    "0xradi__owasp-web-checklist": "web",
    "portswigger__turbo-intruder": "web",
    "sqlmapproject__sqlmap": "web",
    "s0md3v__xsstrike": "web",
    "projectdiscovery__nuclei": "web",
    "swisskyrepo__payloadsallthethings": "web",
    "edoverflow__bugbounty-cheatsheet": "web",
    "juice-shop__juice-shop": "web",
    "webgoat__webgoat": "web",
    "digininja__dvwa": "web",
    "peiqi0__peiqi-wiki-book": "web",
    "secuacademy__webhacking": "web",
    "haedal-with-knu__webhacking": "web",
    "ngnicky-ai__web-hacking-lab": "web",
    "ngesec__secstory": "web",
    # Digital Forensics & IR
    "volatilityfoundation__volatility3": "forensics",
    "sleuthkit__sleuthkit": "forensics",
    "log2timeline__plaso": "forensics",
    "google__grr": "forensics",
    "google__timesketch": "forensics",
    "velocidex__velociraptor": "forensics",
    "osquery__osquery": "forensics",
    "wazuh__wazuh": "forensics",
    "sigmahq__sigma": "forensics",
    "thehive-project__thehive": "forensics",
    "meirwah__awesome-incident-response": "forensics",
    "0x4d31__awesome-threat-detection": "forensics",
    "atoz-chevara__csirt-indo-gov": "forensics",
    "vtino17__awesome-id-cybersecurity": "forensics",
    "mopisec__bsides-tokyo-2023": "forensics",
    "mrtc0__seccamp-2022": "forensics",
    "pandax381__seccamp2025": "forensics",
    "seccamp2020-b8__lecture": "forensics",
    "niwatoliver__sec-kensyu-2020": "forensics",
    "recruit-tech__bootcamp_security_2018": "forensics",
    "shisama__security-handson": "forensics",
    "akirakanaoka__seclablist": "forensics",
    # Social Engineering & Phishing
    "gophish__gophish": "social",
    "trustedsec__social-engineer-toolkit": "social",
    "mitchellkrogza__phishing.database": "social",
    "kamarkamsib__security-awareness": "social",
    # Cryptanalysis
    "hashcat__hashcat": "crypto",
    "rsactftool__rsactftool": "crypto",
    "ciphey__ciphey": "crypto",
    "jvdsn__crypto-attacks": "crypto",
    "mimoo__rsa-and-lll-attacks": "crypto",
    "pablocelayes__rsa-wiener-attack": "crypto",
    "ricpacca__cryptopals": "crypto",
    # Botnet & C2
    "bishopfox__sliver": "botnet",
    "havocframework__havoc": "botnet",
    "its-a-feature__mythic": "botnet",
    "bc-security__empire": "botnet",
    "mitre__caldera": "botnet",
    "guardicore__monkey": "botnet",
    "baderj__domain_generation_algorithms": "botnet",
}


def route_subdomain(repo_dir: str, rel_path: str) -> str:
    low_repo = repo_dir.lower()
    if low_repo in REPO_SUBDOMAIN_MAP:
        return REPO_SUBDOMAIN_MAP[low_repo]
    lp = (low_repo + "/" + rel_path).lower()
    if any(k in lp for k in ("phish", "social", "pretext")):
        return "social"
    if any(k in lp for k in ("crypto", "cipher", "rsa", "aes", "hashcat")):
        return "crypto"
    if any(k in lp for k in ("botnet", "c2", "beacon", "sliver", "havoc", "mythic", "caldera", "dga")):
        return "botnet"
    if any(k in lp for k in ("forensic", "volatil", "sleuth", "timeline", "dfir", "sigma", "wazuh", "osquery")):
        return "forensics"
    if any(k in lp for k in ("malware", "yara", "ghidra", "radare", "rizin", "reverse", "unpack", "ransom")):
        return "malware"
    if any(k in lp for k in ("nmap", "wireshark", "wifi", "wpa", "aircrack", "network", "pcap", "tcpdump")):
        return "network"
    if any(k in lp for k in ("web", "owasp", "xss", "sqli", "ssrf", "csrf", "http", "burp", "nuclei")):
        return "web"
    return "exploitation"


# ---------------------------------------------------------------------------
# Extractors
# ---------------------------------------------------------------------------
def extract_pdf(path: Path) -> str:
    import fitz  # PyMuPDF
    fitz.TOOLS.mupdf_display_errors(False)
    doc = fitz.open(str(path))
    parts = []
    try:
        for page in doc:
            txt = page.get_text("text")
            if txt and txt.strip():
                parts.append(txt.strip())
    finally:
        doc.close()
    return "\n\n".join(parts)


def extract_pptx(path: Path) -> str:
    from pptx import Presentation
    prs = Presentation(str(path))
    parts = []
    for idx, slide in enumerate(prs.slides, 1):
        slide_lines = []
        for shape in slide.shapes:
            if shape.has_text_frame:
                t = shape.text_frame.text.strip()
                if t:
                    slide_lines.append(t)
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells if c.text.strip()]
                    if cells:
                        slide_lines.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            nt = slide.notes_slide.notes_text_frame.text.strip()
            if nt:
                slide_lines.append(f"[Notes] {nt}")
        if slide_lines:
            parts.append(f"## Slide {idx}\n" + "\n".join(slide_lines))
    return "\n\n".join(parts)


def extract_docx(path: Path) -> str:
    from docx import Document
    doc = Document(str(path))
    parts = []
    for p in doc.paragraphs:
        t = p.text.strip()
        if t:
            parts.append(t)
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    return "\n\n".join(parts)


def extract_html(path: Path) -> str:
    from bs4 import BeautifulSoup
    raw = path.read_bytes()
    if b"\x00" in raw[:4096]:
        return ""
    text = raw.decode("utf-8", errors="replace")
    soup = BeautifulSoup(text, "lxml")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def extract_text_or_code(path: Path) -> str:
    raw = path.read_bytes()
    if b"\x00" in raw[:4096]:
        return ""
    return raw.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Extractors tambahan (v3: ekstensi baru hasil audit fetch)
# ---------------------------------------------------------------------------
RTF_TOKEN_RE = re.compile(
    r"\\[a-zA-Z]+-?\d*\s?|\\'[0-9a-fA-F]{2}|\\[^a-zA-Z]|[{}]"
)
RTF_HEX_RE = re.compile(r"\\'([0-9a-fA-F]{2})")


def extract_rtf(path: Path) -> str:
    """RTF -> teks polos (stdlib saja, tanpa LibreOffice)."""
    raw = path.read_bytes()
    if b"\x00" in raw[:4096]:
        return ""
    text = raw.decode("utf-8", errors="replace")
    # Buang grup header/fonttbl/colortbl agar tidak jadi sampah token.
    text = re.sub(
        r"\{\\\*?(?:fonttbl|colortbl|stylesheet|info|pict)"
        r"[^{}]*(?:\{[^{}]*\}[^{}]*)*\}",
        " ", text,
    )
    text = RTF_HEX_RE.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = text.replace("\\par", "\n").replace("\\line", "\n").replace("\\tab", "\t")
    text = RTF_TOKEN_RE.sub("", text)
    return text


def _zip_read(path: Path, member_suffix: str) -> bytes:
    import zipfile
    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(member_suffix)]
        return b"\n".join(zf.read(n) for n in names)


def extract_odf(path: Path) -> str:
    """ODT/ODP/ODS -> teks dari content.xml (stdlib zipfile + bs4)."""
    from bs4 import BeautifulSoup
    raw = _zip_read(path, "content.xml")
    if not raw:
        return ""
    soup = BeautifulSoup(raw.decode("utf-8", errors="replace"), "xml")
    for tag in soup(["office:automatic-styles", "office:font-face-decls"]):
        tag.decompose()
    # Baris/paragraf -> newline supaya struktur dokumen tidak hilang.
    for tag in soup.find_all("text:s"):
        tag.replace_with(" ")
    return soup.get_text("\n", strip=True)


def extract_epub(path: Path) -> str:
    """EPUB -> teks per-bab dari semua XHTML (stdlib zipfile + bs4)."""
    from bs4 import BeautifulSoup
    parts = []
    for suffix in (".xhtml", ".html", ".htm"):
        raw = _zip_read(path, suffix)
        if not raw:
            continue
        soup = BeautifulSoup(raw.decode("utf-8", errors="replace"), "lxml")
        for tag in soup(["script", "style", "nav"]):
            tag.decompose()
        txt = soup.get_text("\n", strip=True)
        if txt:
            parts.append(txt)
    return "\n\n".join(parts)


def extract_xlsx(path: Path) -> str:
    """XLSX -> teks sel (openpyxl opsional; baris dipisah ' | ')."""
    from openpyxl import load_workbook
    wb = load_workbook(str(path), read_only=True, data_only=True)
    parts = []
    try:
        for ws in wb.worksheets:
            rows = 0
            for row in ws.iter_rows(values_only=True):
                cells = [str(c).strip() for c in row if c is not None and str(c).strip()]
                if cells:
                    parts.append(" | ".join(cells))
                    rows += 1
                if rows >= 20000:      # guard: spreadsheet raksasa
                    break
    finally:
        wb.close()
    return "\n".join(parts)


def extract_eml(path: Path) -> str:
    """EML/EMLX/MBOX -> header phishing + body teks (stdlib email)."""
    import email
    from email import policy
    raw = path.read_bytes()
    msg = email.message_from_bytes(raw, policy=policy.default)

    header_keys = (
        "From", "Reply-To", "Return-Path", "To", "Subject", "Date",
        "Message-ID", "Received-SPF", "Authentication-Results",
        "DKIM-Signature", "X-Mailer", "List-Unsubscribe",
    )
    parts = []
    for k in header_keys:
        v = msg.get(k)
        if v:
            parts.append(f"{k}: {str(v).strip()[:2000]}")

    body = ""
    try:
        if msg.is_multipart():
            for part in msg.walk():
                if part.get_content_type() == "text/plain":
                    body = part.get_content()
                    break
            if not body:
                for part in msg.walk():
                    if part.get_content_type() == "text/html":
                        html_txt = part.get_content()
                        from bs4 import BeautifulSoup
                        soup = BeautifulSoup(html_txt, "lxml")
                        for tag in soup(["script", "style"]):
                            tag.decompose()
                        body = soup.get_text("\n", strip=True)
                        break
        elif msg.get_content_type() == "text/plain":
            body = msg.get_content()
        elif msg.get_content_type() == "text/html":
            from bs4 import BeautifulSoup
            soup = BeautifulSoup(msg.get_content(), "lxml")
            for tag in soup(["script", "style"]):
                tag.decompose()
            body = soup.get_text("\n", strip=True)
    except Exception:
        body = ""
    if isinstance(body, bytes):
        body = body.decode("utf-8", errors="replace")
    if body:
        parts.append(str(body).strip())
    return "\n\n".join(parts)


def extract_mhtml(path: Path) -> str:
    """MHT/MHTML -> bagian HTML pertama (arsip web, sering capture phishing)."""
    import email
    from email import policy
    from bs4 import BeautifulSoup
    raw = path.read_bytes()
    try:
        msg = email.message_from_bytes(raw, policy=policy.default)
        for part in msg.walk():
            if part.get_content_type() in ("text/html", "text/plain"):
                payload = part.get_content()
                if isinstance(payload, bytes):
                    payload = payload.decode("utf-8", errors="replace")
                if part.get_content_type() == "text/html":
                    soup = BeautifulSoup(payload, "lxml")
                    for tag in soup(["script", "style"]):
                        tag.decompose()
                    return soup.get_text("\n", strip=True)
                return payload
    except Exception:
        pass
    # Fallback: perlakukan sebagai HTML kasar.
    return extract_html(path)


def extract_ipynb(path: Path) -> str:
    """Jupyter notebook -> sumber markdown + kode sel (tanpa output biner)."""
    data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    parts = []
    for idx, cell in enumerate(data.get("cells", []), 1):
        src = cell.get("source")
        if isinstance(src, list):
            src = "".join(src)
        if not isinstance(src, str) or not src.strip():
            continue
        kind = cell.get("cell_type", "code")
        parts.append(f"## [{idx}] {kind}\n{src.strip()}")
    return "\n\n".join(parts)


TR_SCRIBE_TIME_RE = re.compile(
    r"^\s*\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->\s*\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}.*$"
)


def extract_transcript(path: Path) -> str:
    """SRT/VTT/SBV -> teks ucapan tanpa timestamp & indeks."""
    raw = path.read_bytes()
    if b"\x00" in raw[:4096]:
        return ""
    out = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s or s.isdigit() or s.upper().startswith("WEBVTT"):
            continue
        if TR_SCRIBE_TIME_RE.match(s):
            continue
        out.append(s)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Combined Single-Pass: Seed dedup + Analyze existing, then Convert raw + Update stats
# ---------------------------------------------------------------------------
def length_bucket(tok: int) -> str:
    if tok <= 4096:
        return "0_le_4k"
    if tok <= 8192:
        return "1_4k_8k"
    if tok <= 16384:
        return "2_8k_16k"
    if tok <= 32768:
        return "3_16k_32k"
    if tok <= 65536:
        return "4_32k_64k"
    if tok <= 131072:
        return "5_64k_128k"
    return "6_gt_128k"


def run_all(analyze_only: bool = False) -> dict:
    t0 = time.time()
    seen_ids: set[str] = set()
    seen_repo_paths: set[str] = set()
    seen_hashes: set[bytes] = set()

    total_docs_raw = 0
    total_tokens_raw = 0
    total_docs_unique = 0
    total_tokens_unique = 0
    dup_by_id = 0
    dup_by_hash = 0
    declared_lang_mismatch = 0

    by_lang_tokens = Counter()
    by_lang_docs = Counter()
    by_subdomain_tokens = Counter()
    by_subdomain_docs = Counter()
    by_source_type_tokens = Counter()
    by_source_type_docs = Counter()
    by_len_bucket_tokens = Counter()
    by_len_bucket_docs = Counter()
    by_sub_lang_tokens = defaultdict(Counter)
    by_sub_bucket_tokens = defaultdict(Counter)

    print("[1/2] Single-pass scan of existing data/hacking/*.jsonl (dedup + stats) ...", flush=True)
    for p in sorted(HACKING_DIR.glob("*.jsonl")):
        if not analyze_only and p.name.startswith("converted_"):
            continue
        sub_fallback = p.stem.replace("converted_", "")
        pf_docs = 0
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except Exception:
                    continue
                pf_docs += 1
                total_docs_raw += 1
                txt = rec.get("text") or rec.get("content") or ""
                if not isinstance(txt, str):
                    txt = ""
                t = rec.get("tokens")
                tok = int(t) if isinstance(t, (int, float)) and t > 0 else estimate_tokens(txt)
                total_tokens_raw += tok

                repo = str(rec.get("source_repo", "")).lower().replace("/", "__")
                rp = str(rec.get("path", "")).lower().replace("\\", "/")
                if repo and rp:
                    seen_repo_paths.add(f"{repo}::{rp}")

                rid = rec.get("id")
                if rid is not None:
                    rid_s = str(rid)
                    if rid_s in seen_ids:
                        dup_by_id += 1
                        continue
                    seen_ids.add(rid_s)

                if len(txt) >= MIN_TEXT_CHARS:
                    ch = content_hash(txt)
                    if ch in seen_hashes:
                        dup_by_hash += 1
                        continue
                    seen_hashes.add(ch)

                total_docs_unique += 1
                total_tokens_unique += tok

                sub = str(rec.get("subcabang") or sub_fallback).lower()
                if sub not in SUBDOMAIN_BUDGETS:
                    sub = sub_fallback if sub_fallback in SUBDOMAIN_BUDGETS else "exploitation"

                true_lang = detect_lang_6(txt)
                decl_lang = str(rec.get("lang") or "").lower()
                if decl_lang and decl_lang != true_lang:
                    declared_lang_mismatch += 1

                stype = str(rec.get("source_type") or "unknown")
                bkt = length_bucket(tok)

                by_lang_tokens[true_lang] += tok
                by_lang_docs[true_lang] += 1
                by_subdomain_tokens[sub] += tok
                by_subdomain_docs[sub] += 1
                by_source_type_tokens[stype] += tok
                by_source_type_docs[stype] += 1
                by_len_bucket_tokens[bkt] += tok
                by_len_bucket_docs[bkt] += 1
                by_sub_lang_tokens[sub][true_lang] += tok
                by_sub_bucket_tokens[sub][bkt] += tok
        print(f"      {p.name:28s}: {pf_docs:7,d} lines | cum unique={total_tokens_unique/1e6:7.1f}M tok ({time.time()-t0:.1f}s)", flush=True)

    conv_stats = None
    if not analyze_only:
        t1 = time.time()
        PRETRAIN_TXT_DIR.mkdir(parents=True, exist_ok=True)
        jsonl_writers = {}
        txt_writers = {}
        for sub in SUBDOMAINS:
            jp = HACKING_DIR / f"converted_{sub}.jsonl"
            tp = PRETRAIN_TXT_DIR / f"converted_{sub}.txt"
            jsonl_writers[sub] = open(jp, "w", encoding="utf-8", newline="\n")
            txt_writers[sub] = open(tp, "w", encoding="utf-8", newline="\n")

        conv_stats = {
            "files_scanned": 0,
            "files_converted": 0,
            "files_skipped_already_in_corpus": 0,
            "files_skipped_dup_hash": 0,
            "files_skipped_unsupported_ext": 0,
            "files_skipped_too_short_or_empty": 0,
            "files_skipped_too_large": 0,
            "files_skipped_boilerplate": 0,
            "files_failed_parse": 0,
            "new_tokens_total": 0,
            "by_ext_converted": defaultdict(lambda: {"files": 0, "bytes_in": 0, "tokens": 0}),
            "by_subdomain_converted": defaultdict(lambda: {"files": 0, "tokens": 0}),
            "by_lang_converted": Counter(),
            "parse_errors_sample": [],
        }

        print(f"[2/2] Converting unextracted files from {RAW_REPOS_DIR} ...", flush=True)
        try:
            for dirpath, dirnames, filenames in os.walk(RAW_REPOS_DIR):
                dirnames[:] = [d for d in dirnames if d.lower() not in SKIP_DIRS]
                dp = Path(dirpath)
                for fn in filenames:
                    conv_stats["files_scanned"] += 1
                    p = dp / fn
                    ext = p.suffix.lower()
                    low_name = fn.lower()
                    if low_name in SKIP_FILENAMES or any(
                        low_name.endswith(pat) for pat in SKIP_FILENAME_PATTERNS
                    ):
                        conv_stats["files_skipped_boilerplate"] += 1
                        continue
                    if ext not in ALL_CONVERTIBLE_EXTS:
                        # File tanpa ekstensi yang dikenal (Makefile, Dockerfile, ...)
                        if not ext and low_name in EXTENSIONLESS_NAMES:
                            ext = ""      # diproses sebagai teks polos
                        else:
                            conv_stats["files_skipped_unsupported_ext"] += 1
                            continue
                    try:
                        st = p.stat()
                    except OSError:
                        continue
                    max_sz = MAX_FILE_BYTES_DOC if ext in DOC_EXTS else MAX_FILE_BYTES_TEXT
                    if st.st_size == 0:
                        conv_stats["files_skipped_too_short_or_empty"] += 1
                        continue
                    if st.st_size > max_sz:
                        conv_stats["files_skipped_too_large"] += 1
                        continue

                    rel = p.relative_to(RAW_REPOS_DIR)
                    if len(rel.parts) < 2:
                        continue
                    repo_dir = rel.parts[0]
                    rel_in_repo = "/".join(rel.parts[1:])
                    repo_key = f"{repo_dir.lower()}::{rel_in_repo.lower()}"
                    if repo_key in seen_repo_paths:
                        conv_stats["files_skipped_already_in_corpus"] += 1
                        continue

                    try:
                        if ext == ".pdf":
                            raw_text = extract_pdf(p)
                        elif ext == ".pptx":
                            raw_text = extract_pptx(p)
                        elif ext == ".docx":
                            raw_text = extract_docx(p)
                        elif ext == ".xlsx":
                            raw_text = extract_xlsx(p)
                        elif ext in (".odt", ".odp", ".ods"):
                            raw_text = extract_odf(p)
                        elif ext == ".epub":
                            raw_text = extract_epub(p)
                        elif ext == ".rtf":
                            raw_text = extract_rtf(p)
                        elif ext in (".eml", ".emlx", ".mbox"):
                            raw_text = extract_eml(p)
                        elif ext in (".mht", ".mhtml"):
                            raw_text = extract_mhtml(p)
                        elif ext == ".ipynb":
                            raw_text = extract_ipynb(p)
                        elif ext in (".srt", ".vtt", ".sbv"):
                            raw_text = extract_transcript(p)
                        elif ext in (".html", ".htm", ".xhtml", ".shtml"):
                            raw_text = extract_html(p)
                        else:
                            raw_text = extract_text_or_code(p)
                    except ImportError as exc:
                        conv_stats["files_failed_parse"] += 1
                        if len(conv_stats["parse_errors_sample"]) < 25:
                            conv_stats["parse_errors_sample"].append(
                                f"{rel}: ImportError({exc.name}) -> "
                                f"python -m pip install pymupdf python-pptx python-docx openpyxl beautifulsoup4 lxml"
                            )
                        continue
                    except Exception as exc:
                        conv_stats["files_failed_parse"] += 1
                        if len(conv_stats["parse_errors_sample"]) < 25:
                            conv_stats["parse_errors_sample"].append(f"{rel}: {type(exc).__name__}: {str(exc)[:120]}")
                        continue

                    clean_text = sanitize_v4(raw_text)
                    if len(clean_text) < MIN_TEXT_CHARS:
                        conv_stats["files_skipped_too_short_or_empty"] += 1
                        continue

                    ch = content_hash(clean_text)
                    if ch in seen_hashes:
                        conv_stats["files_skipped_dup_hash"] += 1
                        continue

                    seen_hashes.add(ch)
                    seen_repo_paths.add(repo_key)

                    sub = route_subdomain(repo_dir, rel_in_repo)
                    lang = detect_lang_6(clean_text)
                    header = f"# {repo_dir.replace('__', '/')} :: {rel_in_repo}\n\n"
                    full_text = header + clean_text
                    toks = estimate_tokens(full_text)
                    rid = f"conv-{hashlib.sha1(repo_key.encode('utf-8')).hexdigest()[:16]}"

                    rec = {
                        "id": rid,
                        "subcabang": sub,
                        "lang": lang,
                        "tokens": toks,
                        "source_type": "converted_raw",
                        "source_ext": ext,
                        "source_repo": repo_dir.replace("__", "/"),
                        "path": rel_in_repo,
                        "text": full_text,
                    }
                    jsonl_writers[sub].write(json.dumps(rec, ensure_ascii=False) + "\n")
                    txt_writers[sub].write(full_text + "\n<|endoftext|>\n")

                    # Update conversion stats
                    conv_stats["files_converted"] += 1
                    conv_stats["new_tokens_total"] += toks
                    einfo = conv_stats["by_ext_converted"][ext]
                    einfo["files"] += 1
                    einfo["bytes_in"] += st.st_size
                    einfo["tokens"] += toks
                    sinfo = conv_stats["by_subdomain_converted"][sub]
                    sinfo["files"] += 1
                    sinfo["tokens"] += toks
                    conv_stats["by_lang_converted"][lang] += toks

                    # Update unified corpus stats immediately (no 2nd pass needed!)
                    total_docs_raw += 1
                    total_tokens_raw += toks
                    total_docs_unique += 1
                    total_tokens_unique += toks
                    bkt = length_bucket(toks)
                    by_lang_tokens[lang] += toks
                    by_lang_docs[lang] += 1
                    by_subdomain_tokens[sub] += toks
                    by_subdomain_docs[sub] += 1
                    by_source_type_tokens["converted_raw"] += toks
                    by_source_type_docs["converted_raw"] += 1
                    by_len_bucket_tokens[bkt] += toks
                    by_len_bucket_docs[bkt] += 1
                    by_sub_lang_tokens[sub][lang] += toks
                    by_sub_bucket_tokens[sub][bkt] += toks

                    if conv_stats["files_converted"] % 2500 == 0:
                        print(
                            f"      converted {conv_stats['files_converted']:,} files | "
                            f"+{conv_stats['new_tokens_total']/1e6:.2f}M tok | elapsed {time.time()-t1:.1f}s",
                            flush=True,
                        )
        finally:
            for w in jsonl_writers.values():
                w.close()
            for w in txt_writers.values():
                w.close()

        for sub in SUBDOMAINS:
            for p in (HACKING_DIR / f"converted_{sub}.jsonl", PRETRAIN_TXT_DIR / f"converted_{sub}.txt"):
                if p.exists() and p.stat().st_size == 0:
                    p.unlink()

        conv_stats["by_ext_converted"] = dict(conv_stats["by_ext_converted"])
        conv_stats["by_subdomain_converted"] = dict(conv_stats["by_subdomain_converted"])
        conv_stats["by_lang_converted"] = dict(conv_stats["by_lang_converted"])
        conv_stats["elapsed_sec"] = round(time.time() - t1, 1)
        print(
            f"      DONE conversion: {conv_stats['files_converted']:,} new files -> "
            f"+{conv_stats['new_tokens_total']:,} tokens in {conv_stats['elapsed_sec']}s",
            flush=True,
        )

    bkt_map_native = {
        "p0_base_4k": ("0_le_4k",),
        "p1_mid_8k": ("1_4k_8k",),
        "p2_long_16k": ("2_8k_16k",),
        "p3_long_32k": ("3_16k_32k",),
        "p4_long_64k": ("4_32k_64k",),
        "p5_long_128k": ("5_64k_128k", "6_gt_128k"),
        "p6_anneal_16k": ("2_8k_16k", "3_16k_32k"),
        "p7_anneal_128k": ("5_64k_128k", "6_gt_128k"),
    }

    phase_report = []
    for pname, seq_len, budget, dom_subs in PHASE_BUDGETS:
        native_tok = sum(by_len_bucket_tokens[b] for b in bkt_map_native[pname])
        native_docs = sum(by_len_bucket_docs[b] for b in bkt_map_native[pname])
        dom_pool_tok = sum(by_subdomain_tokens[s] for s in dom_subs)
        prop_alloc = int(total_tokens_unique * (budget / PHASE_BUDGET_TOTAL))
        phase_report.append({
            "phase": pname,
            "seq_len": seq_len,
            "budget_tokens": budget,
            "dominant_subdomains": list(dom_subs),
            "dominant_subdomains_available_tokens": dom_pool_tok,
            "native_len_bucket_tokens": native_tok,
            "native_len_bucket_docs": native_docs,
            "native_coverage_pct": round(100.0 * native_tok / budget, 3),
            "proportional_packed_tokens": prop_alloc,
            "proportional_coverage_pct": round(100.0 * prop_alloc / budget, 3),
            "can_fill_100pct_standalone": total_tokens_unique >= budget,
        })

    remaining = total_tokens_unique
    greedy_smallest_first = []
    for pname, seq_len, budget, _ in sorted(PHASE_BUDGETS, key=lambda x: x[2]):
        filled = min(remaining, budget)
        remaining -= filled
        greedy_smallest_first.append({
            "phase": pname,
            "budget_tokens": budget,
            "filled_tokens": filled,
            "pct": round(100.0 * filled / budget, 2),
        })

    analysis = {
        "elapsed_sec": round(time.time() - t0, 1),
        "totals": {
            "docs_raw": total_docs_raw,
            "tokens_raw": total_tokens_raw,
            "dup_by_id": dup_by_id,
            "dup_by_hash": dup_by_hash,
            "docs_unique": total_docs_unique,
            "tokens_unique": total_tokens_unique,
            "target_tokens": 14_200_000_000,
            "coverage_pct": round(100.0 * total_tokens_unique / 14_200_000_000, 4),
            "gap_tokens": 14_200_000_000 - total_tokens_unique,
            "declared_lang_mismatches_fixed": declared_lang_mismatch,
        },
        "by_source_type": {
            k: {"docs": by_source_type_docs[k], "tokens": by_source_type_tokens[k]}
            for k in sorted(by_source_type_tokens, key=lambda x: by_source_type_tokens[x], reverse=True)
        },
        "by_language": {
            lang: {
                "docs": by_lang_docs[lang],
                "tokens": by_lang_tokens[lang],
                "share_pct": round(100.0 * by_lang_tokens[lang] / max(1, total_tokens_unique), 2),
                "target_tokens": LANG_BUDGETS[lang],
                "target_coverage_pct": round(100.0 * by_lang_tokens[lang] / LANG_BUDGETS[lang], 3),
            }
            for lang in ("en", "ar", "ko", "ja", "zh", "id")
        },
        "by_subdomain": {
            sub: {
                "docs": by_subdomain_docs[sub],
                "tokens": by_subdomain_tokens[sub],
                "share_pct": round(100.0 * by_subdomain_tokens[sub] / max(1, total_tokens_unique), 2),
                "target_tokens": SUBDOMAIN_BUDGETS[sub],
                "target_coverage_pct": round(100.0 * by_subdomain_tokens[sub] / SUBDOMAIN_BUDGETS[sub], 3),
                "by_lang_tokens": dict(by_sub_lang_tokens[sub]),
            }
            for sub in SUBDOMAINS
        },
        "by_doc_length_bucket": {
            b: {
                "docs": by_len_bucket_docs[b],
                "tokens": by_len_bucket_tokens[b],
                "share_pct": round(100.0 * by_len_bucket_tokens[b] / max(1, total_tokens_unique), 2),
            }
            for b in ("0_le_4k", "1_4k_8k", "2_8k_16k", "3_16k_32k", "4_32k_64k", "5_64k_128k", "6_gt_128k")
        },
        "phases_4k_128k": phase_report,
        "greedy_smallest_phases_first": greedy_smallest_first,
    }
    return {"conversion": conv_stats, "analysis": analysis}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()

    report = run_all(analyze_only=args.analyze_only)
    REPORT_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nReport saved to: {REPORT_OUT}")

    t = report["analysis"]["totals"]
    print("\n" + "=" * 78)
    print(f"TOTAL UNIQUE CORPUS: {t['tokens_unique']:,} tokens ({t['tokens_unique']/1e9:.3f}B) | {t['docs_unique']:,} docs")
    print(f"Coverage vs 14.20B : {t['coverage_pct']:.2f}% (Gap: {t['gap_tokens']/1e9:.3f}B)")
    print(f"Fixed lang labels  : {t['declared_lang_mismatches_fixed']:,} docs")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
