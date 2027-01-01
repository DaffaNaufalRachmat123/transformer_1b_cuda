#!/usr/bin/env python3
r"""
fetch_hacking_offensive_security_2026.py — Fetcher Domain #13 `unknown`
(`14.20B`, target v3.2 — lihat `HACKING_PLAN.md` §G.11).

Implementasi **streaming** dari source registry `HACKING_PLAN.md` v3 Tabel D.
Zero distillation, zero machine translation: hanya sumber tulisan manusia
berlisensi terbuka. Tidak menyimpan raw lebih lama dari yang diperlukan.

Pemakaian
---------
    python3 scripts/fetch_hacking_offensive_security_2026.py --list
    python3 scripts/fetch_hacking_offensive_security_2026.py --plan
    python3 scripts/fetch_hacking_offensive_security_2026.py --selftest
    python3 scripts/fetch_hacking_offensive_security_2026.py --stage 1
    python3 scripts/fetch_hacking_offensive_security_2026.py --stage 1 --langs ko,id
    python3 scripts/fetch_hacking_offensive_security_2026.py --stage 2 --sources rfc_security,nist_sp
    python3 scripts/fetch_hacking_offensive_security_2026.py --stage all --max-disk-gb 18

Model sumber
------------
Setiap sumber punya jenis adapter:
    github   shallow clone -> ekstraksi file teks/kode -> hapus clone
    hf       HuggingFace `datasets` streaming (tanpa unduh penuh)
    web      crawl terbatas (index/sitemap) + ekstraksi teks artikel
    wiki     MediaWiki API (kategori -> extract)
    arxiv    arXiv API + PDF (PyMuPDF)
    rfc      RFC plain-text dari rfc-editor.org
    pdf      daftar URL PDF langsung (NIST dsb.)

Jaminan
-------
- **Disk guard**: sebelum setiap batch tulis, `shutil.disk_usage` diperiksa.
  Bila sisa < `--reserve-gb`, fetch berhenti bersih (bukan disk penuh).
- **Resumable**: `state.json` per sumber (status, docs, tokens, cursor).
- **Dedup**: `blake2b` 12-byte (panjang + 2KB awal) lintas sumber.
- **Gate bahasa**: `ar>=35% Arab`, `zh>=35% Han & <2% Kana`, `ko>=25% Hangul`,
  `ja>=25% Kana+Han & >=5% Kana`, `id` stopword id > en.
- **Cap**: `--max-tokens-per-source` (default = `est_tokens` sumber).

Output: `<root>/<subdomain>/<lang>.jsonl` + `state.json` + `fetch_report.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

USER_AGENT = "transformer-1b-cuda-offensive-sec-fetch/3.0 (open-research corpus)"

# Target Domain #13. v3.1 (2026-12-31): `14.20B` -> `5.99B` setelah audit
# mengukur `est_tokens` v3 dilebih-lebihkan `18x`-`41x`
# (`scripts/audit_registry_estimates.py`). Angka ini harus sama dengan
# `curate_hacking_corpus.TARGET_TOTAL_M` dan `convert_hacking_raw_to_supported.
# PHASE_BUDGET_TOTAL`.
TARGET_TOKENS = 14_200_000_000

LANGS = ("en", "ar", "ko", "ja", "zh", "id")
SUBDOMAINS = (
    "exploitation", "malware", "network", "web",
    "forensics", "social", "crypto", "botnet",
)

# --- detektor & sanitizer: satu sumber kebenaran = skrip konverter ----------
try:
    import convert_hacking_raw_to_supported as conv
except Exception:                                       # pragma: no cover
    conv = None

ARABIC_RE = re.compile(r"[\u0600-\u06ff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af]")
HAN_RE = re.compile(r"[\u4e00-\u9fff]")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
WORD_RE = re.compile(r"[a-zA-Z]{2,}")
CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

ID_STOPWORDS = frozenset({
    "yang", "dan", "dengan", "untuk", "dari", "pada", "adalah", "tidak", "ini",
    "itu", "atau", "sebagai", "dapat", "oleh", "akan", "dalam", "karena",
    "jika", "bisa", "kita", "saya", "cara", "menggunakan", "serangan",
    "kerentanan", "keamanan", "tersebut", "melalui", "seperti", "harus",
    "maka", "ketika", "setelah", "sebelum", "hanya", "juga", "sudah", "belum",
    "lebih", "sangat", "selanjutnya", "berikut", "langkah", "hasil", "bahwa",
    "agar", "saat", "secara", "yaitu", "data", "sistem", "pengguna",
})
EN_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "have",
    "not", "but", "can", "you", "which", "will", "when", "into", "use",
    "using", "file", "code", "function", "return", "data", "server", "system",
    "attack", "security", "vulnerability", "exploit", "memory",
})

MIN_TEXT_CHARS = 200


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------
@dataclass
class Source:
    key: str
    stage: int
    kind: str
    subdomain: str
    lang: str                       # bahasa utama sumber ({} = multi)
    tier: int                       # 1 = core in-domain, 2 = adjacency
    est_tokens: int                 # perkiraan yield unik (M token x1e6)
    license: str
    url: str = ""
    options: dict = field(default_factory=dict)
    note: str = ""


def S(*a, **kw) -> Source:
    return Source(*a, **kw)


# Stage 1 — KO & ID rescue (F1, 4.16B gabungan; prioritas tertinggi)
STAGE1 = [
    S("boannews_ko", 1, "web", "forensics", "ko", 2, 2_160_000, "proprietary-news",
      "https://www.boannews.com", {"same_host": True, "max_pages": 1200,
                                   "link_kw": ("media", "view")},
      "berita keamanan KR; crawl terbatas untuk riset"),
    S("dailysecu_ko", 1, "web", "web", "ko", 2, 1_800_000, "proprietary-news",
      "https://dailysecu.com", {"same_host": True, "max_pages": 1000,
                                "link_kw": ("news", "article")}),
    S("kisa_boho_ko", 1, "web", "network", "ko", 2, 1_440_000, "public-gov",
      "https://boho.or.kr", {"same_host": True, "max_pages": 800,
                             "link_kw": ("bbs", "view", "report")},
      "KISA 보호나라 — laporan & panduan"),
    S("ahnlab_asec_ko", 1, "web", "malware", "ko", 2, 1_620_000, "public-report",
      "https://asec.ahnlab.com", {"same_host": True, "max_pages": 900,
                                  "link_kw": ("ko", "post")},
      "ASEC — laporan malware KR"),
    S("krcert_ko", 1, "web", "forensics", "ko", 2, 1_080_000, "public-gov",
      "https://www.krcert.or.kr", {"same_host": True, "max_pages": 600,
                                   "link_kw": ("bbs", "view")}),
    S("itworld_ko", 1, "web", "web", "ko", 2, 2_160_000, "proprietary-news",
      "https://itworld.co.kr", {"same_host": True, "max_pages": 1200,
                                "link_kw": ("news", "article", "tip")}),
    S("byline_ko", 1, "web", "social", "ko", 2, 1_080_000, "proprietary-news",
      "https://byline.network", {"same_host": True, "max_pages": 600}),
    S("estsecurity_ko", 1, "web", "malware", "ko", 2, 900_000, "public-report",
      "https://www.estsecurity.com", {"same_host": True, "max_pages": 500}),
    S("kakao_tech_ko", 1, "web", "web", "ko", 2, 1_440_000, "proprietary-blog",
      "https://tech.kakao.com", {"same_host": True, "max_pages": 800}),
    S("naver_d2_ko", 1, "web", "network", "ko", 2, 1_440_000, "proprietary-blog",
      "https://d2.naver.com", {"same_host": True, "max_pages": 800}),
    S("wiki_ko", 1, "wiki", "network", "ko", 2, 3_750_000, "CC-BY-SA",
      "https://ko.wikipedia.org", {"categories": [
          "컴퓨터_보안", "컴퓨터_네트워크", "암호", "운영_체제", "파일_시스템",
          "악성코드", "전자_포렌식"], "max_pages": 1500}),
    S("bssn_id", 1, "web", "forensics", "id", 2, 1_260_000, "public-gov",
      "https://www.bssn.go.id", {"same_host": True, "max_pages": 700,
                                 "link_kw": ("berita", "publikasi", "download")},
      "BSSN — buletin & panduan ID"),
    S("cissrec_id", 1, "web", "social", "id", 2, 900_000, "NGO-report",
      "https://cissrec.org", {"same_host": True, "max_pages": 500}),
    S("xynexis_id", 1, "web", "web", "id", 2, 720_000, "proprietary-blog",
      "https://www.xynexis.com", {"same_host": True, "max_pages": 400}),
    S("detik_tekno_id", 1, "web", "web", "id", 2, 1_800_000, "proprietary-news",
      "https://www.detik.com", {"same_host": True, "max_pages": 1000,
                                "link_kw": ("inet", "tekno")}),
    S("antaranews_tekno_id", 1, "web", "network", "id", 2, 1_440_000, "proprietary-news",
      "https://www.antaranews.com", {"same_host": True, "max_pages": 800,
                                     "link_kw": ("tekno", "berita")}),
    S("wiki_id", 1, "wiki", "network", "id", 2, 426_000, "CC-BY-SA",
      "https://id.wikipedia.org", {"categories": [
          "Keamanan_komputer", "Keamanan_informasi", "Jaringan_komputer",
          "Kriptografi", "Sistem_operasi", "Perangkat_lunak_berbahaya",
          "Forensik_komputer"], "max_pages": 1200}),
]

# Stage 2 — long-context native (F2, 3.71B untuk p2-p7)
STAGE2 = [
    S("rfc_security", 2, "rfc", "network", "en", 1, 961_680,
      "IETF-Trust/Public", "https://www.rfc-editor.org",
      {"specs": ["8446", "5246", "5321", "5322", "1035", "1918", "2131",
                 "2616", "7230", "7541", "9114", "7519", "6749", "6376",
                 "7208", "7489", "3227", "4301", "4303", "791"]},
      "RFC: TLS/DNS/SMTP/DKIM/SPF/IPsec/DHCP"),
    S("nist_sp", 2, "pdf", "forensics", "en", 1, 187_371, "US-Government-PD",
      "https://nvlpubs.nist.gov", {"urls": [
          "https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-86.pdf",
          "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-61r3.pdf",
          "https://nvlpubs.nist.gov/nistpubs/SpecialPublications/NIST.SP.800-83r1.pdf"]},
      "NIST SP 800-86 / 61r3 / 83r1"),
    # DFIR full-text. Dinamai terpisah dari `arxiv_cscr` karena `subdomain`
    # ditentukan per-sumber, bukan per-dokumen: tanpa sumber ini paper forensik
    # tetap masuk `p2` (karena `exploitation`), sehingga `p6` tidak pernah terisi.
    # Paper ~9K-16K token otomatis dirutekan ke `p6_anneal_16k`.
    S("arxiv_forensics", 2, "arxiv", "forensics", "en", 1, 18_000_000,
      "arXiv-per-paper", "https://export.arxiv.org",
      {"max_results": 1200, "with_pdf": True,
       "queries": ["all:malware AND all:forensics",
                   "all:forensics AND all:artifacts",
                   "all:forensics AND all:windows",
                   "all:ransomware AND all:detection",
                   "all:forensics AND all:linux"]},
      "arXiv DFIR: memory/disk forensics, artefak, ransomware triage"),
    S("arxiv_cscr", 2, "arxiv", "exploitation", "en", 1, 44_208_500,
      "arXiv-per-paper", "https://export.arxiv.org",
      {"catalogs": ["cs.CR", "cs.NI", "cs.SE"], "max_results": 3500,
       "with_pdf": True},
      "full-text 2010-2026 (lisensi per-dokumen wajib dicek)"),
    S("iacr_eprint", 2, "web", "crypto", "en", 1, 3_600_000, "IACR-OA",
      "https://eprint.iacr.org", {"same_host": True, "max_pages": 2000,
                                  "link_kw": ("/20", ".pdf")},
      "20k+ paper kriptologi full-text"),
    S("jstage_security_ja", 2, "web", "crypto", "ja", 1, 1_080_000, "J-STAGE-OA",
      "https://www.jstage.jst.go.jp", {"same_host": True, "max_pages": 600,
                                       "link_kw": ("article", "_pdf")}),
    S("wiki_ja", 2, "wiki", "exploitation", "ja", 2, 552_000, "CC-BY-SA",
      "https://ja.wikipedia.org", {"categories": [
          "コンピュータセキュリティ", "計算機科学", "オペレーティングシステム",
          "暗号理論", "コンピュータネットワーク", "マルウェア",
          "デジタル・フォレンジック"], "max_pages": 1500}),
    S("wiki_zh", 2, "wiki", "exploitation", "zh", 2, 3_750_000, "CC-BY-SA",
      "https://zh.wikipedia.org", {"categories": [
          "資訊安全", "計算機科學", "操作系统", "密码学", "计算机网络",
          "恶意软件", "计算机取证"], "max_pages": 1500}),
    S("wiki_ar", 2, "wiki", "social", "ar", 2, 3_120_000, "CC-BY-SA",
      "https://ar.wikipedia.org", {"categories": [
          "أمن_المعلومات", "أمن_الحاسوب", "علم_التعمية", "شبكة_حاسوب",
          "نظام_تشغيل", "برمجيات_خبيثة", "علم_الأدلة_الجنائية"],
       "max_pages": 1500},
      "tier-2 utama untuk target AR"),
]

# Stage 3 — repo GitHub (topological pack untuk 64K-128K)
STAGE3 = [
    S("how2heap", 3, "github", "exploitation", "en", 1, 454_365, "MIT",
      "https://github.com/shellphish/how2heap"),
    S("nightmare", 3, "github", "exploitation", "en", 1, 542_780, "MIT",
      "https://github.com/guyinatuxedo/nightmare"),
    S("ctf-wiki", 3, "github", "exploitation", "zh", 1, 1_712_766, "CC-BY-SA",
      "https://github.com/ctf-wiki/ctf-wiki"),
    S("PoC-in-GitHub", 3, "github", "exploitation", "en", 1, 12_108_513, "mixed",
      "https://github.com/nomi-sec/PoC-in-GitHub"),
    S("radare2", 3, "github", "malware", "en", 1, 14_222_439, "LGPL-3.0",
      "https://github.com/radareorg/radare2"),
    S("rizin", 3, "github", "malware", "en", 1, 15_354_129, "LGPL-3.0",
      "https://github.com/rizinorg/rizin"),
    S("capa", 3, "github", "malware", "en", 1, 1_214_684, "Apache-2.0",
      "https://github.com/mandiant/capa"),
    S("volatility3", 3, "github", "forensics", "en", 1, 2_462_097, "VSL-1.0",
      "https://github.com/volatilityfoundation/volatility3"),
    S("plaso", 3, "github", "forensics", "en", 1, 2_649_799, "Apache-2.0",
      "https://github.com/log2timeline/plaso"),
    S("velociraptor", 3, "github", "forensics", "en", 1, 4_071_286, "AGPL-3.0",
      "https://github.com/Velocidex/velociraptor"),
    S("wazuh", 3, "github", "forensics", "en", 1, 29_188_411, "GPL-2.0",
      "https://github.com/wazuh/wazuh"),
    S("nmap", 3, "github", "network", "en", 1, 11_360_836, "NPSL",
      "https://github.com/nmap/nmap"),
    S("wireshark", 3, "github", "network", "en", 1, 89_631_781, "GPL-2.0",
      "https://github.com/wireshark/wireshark"),
    S("tcpdump", 3, "github", "network", "en", 1, 953_233, "BSD-3-Clause",
      "https://github.com/the-tcpdump-group/tcpdump"),
    S("bettercap", 3, "github", "network", "en", 1, 9_780_034, "GPL-3.0",
      "https://github.com/bettercap/bettercap"),
    S("owasp-wstg", 3, "github", "web", "en", 1, 600_777, "CC-BY-SA",
      "https://github.com/OWASP/wstg"),
    S("PayloadsAllTheThings", 3, "github", "web", "en", 1, 1_176_477, "MIT",
      "https://github.com/swisskyrepo/PayloadsAllTheThings"),
    S("sqlmap", 3, "github", "web", "en", 1, 2_676_680, "GPL-2.0",
      "https://github.com/sqlmapproject/sqlmap"),
    S("nuclei", 3, "github", "web", "en", 1, 3_323_579, "MIT",
      "https://github.com/projectdiscovery/nuclei"),
    S("gophish", 3, "github", "social", "en", 1, 165_392, "MIT",
      "https://github.com/gophish/gophish"),
    S("social-engineer-toolkit", 3, "github", "social", "en", 1, 263_608, "GPL-3.0",
      "https://github.com/trustedsec/social-engineer-toolkit"),
    S("crypto-attacks", 3, "github", "crypto", "en", 1, 96_325, "MIT",
      "https://github.com/jvdsn/crypto-attacks"),
    S("RsaCtfTool", 3, "github", "crypto", "en", 1, 175_654, "GPL-3.0",
      "https://github.com/RsaCtfTool/RsaCtfTool"),
    S("hashcat", 3, "github", "crypto", "en", 1, 10_009_087, "MIT",
      "https://github.com/hashcat/hashcat"),
    S("sliver", 3, "github", "botnet", "en", 1, 9_950_159, "GPL-3.0",
      "https://github.com/BishopFox/sliver"),
    S("havoc", 3, "github", "botnet", "en", 1, 1_011_712, "MIT",
      "https://github.com/HavocFramework/Havoc"),
    S("mythic", 3, "github", "botnet", "en", 1, 4_223_562, "BSD-3-Clause",
      "https://github.com/its-a-feature/Mythic"),
    S("caldera", 3, "github", "botnet", "en", 1, 413_229, "Apache-2.0",
      "https://github.com/mitre/caldera"),
    S("dga", 3, "github", "botnet", "en", 1, 9_165_709, "Apache-2.0",
      "https://github.com/baderj/domain_generation_algorithms"),
    S("Mirai-Source-Code", 3, "github", "botnet", "en", 1, 107_360, "GPL-2.0",
      "https://github.com/jgamblin/Mirai-Source-Code"),
    S("SecLists", 3, "github", "exploitation", "en", 1, 150_318_413, "MIT",
      "https://github.com/danielmiessler/SecLists"),
    S("ghidra", 3, "github", "malware", "en", 1, 55_093_531, "Apache-2.0",
      "https://github.com/NationalSecurityAgency/ghidra"),
    S("capstone", 3, "github", "malware", "en", 1, 24_647_378, "BSD-3-Clause",
      "https://github.com/capstone-engine/capstone"),
    S("atomic-red-team", 3, "github", "exploitation", "en", 1, 15_761_154, "MIT",
      "https://github.com/redcanaryco/atomic-red-team"),
    S("nuclei-templates", 3, "github", "web", "en", 1, 11_920_598, "MIT",
      "https://github.com/projectdiscovery/nuclei-templates"),
    S("john", 3, "github", "crypto", "en", 1, 10_163_775, "GPL-2.0",
      "https://github.com/openwall/john"),
    S("angr", 3, "github", "malware", "en", 1, 6_462_714, "BSD-2-Clause",
      "https://github.com/angr/angr"),
    S("hacktricks", 3, "github", "web", "en", 1, 4_839_659, "unverified",
      "https://github.com/carlospolop/hacktricks"),
    S("zaproxy", 3, "github", "web", "en", 1, 4_353_637, "Apache-2.0",
      "https://github.com/zaproxy/zaproxy"),
    S("sleuthkit", 3, "github", "forensics", "en", 1, 3_927_504, "CPL-1.0",
      "https://github.com/sleuthkit/sleuthkit"),
    S("pwndbg", 3, "github", "exploitation", "en", 1, 3_589_856, "MIT",
      "https://github.com/pwndbg/pwndbg"),
    S("write-ups-2017", 3, "github", "exploitation", "en", 1, 2_515_037, "unverified",
      "https://github.com/ctfs/write-ups-2017"),
    S("write-ups-2016", 3, "github", "exploitation", "en", 1, 2_479_236, "unverified",
      "https://github.com/ctfs/write-ups-2016"),
    S("sigma", 3, "github", "forensics", "en", 1, 2_145_802, "DRL-1.1",
      "https://github.com/SigmaHQ/sigma"),
    S("libewf", 3, "github", "forensics", "en", 1, 2_079_394, "LGPL-3.0",
      "https://github.com/libyal/libewf"),
    S("write-ups-2015", 3, "github", "exploitation", "en", 1, 2_047_944, "unverified",
      "https://github.com/ctfs/write-ups-2015"),
    S("write-ups-2014", 3, "github", "exploitation", "en", 1, 1_983_306, "unverified",
      "https://github.com/ctfs/write-ups-2014"),
    S("rules", 3, "github", "malware", "en", 1, 1_612_274, "GPL-2.0",
      "https://github.com/Yara-Rules/rules"),
    S("mitmproxy", 3, "github", "network", "en", 1, 1_489_864, "MIT",
      "https://github.com/mitmproxy/mitmproxy"),
    S("commix", 3, "github", "web", "en", 1, 1_364_489, "GPL-3.0",
      "https://github.com/commixproject/commix"),
    S("CTF-All-In-One", 3, "github", "exploitation", "en", 1, 853_089, "CC-BY-SA-4.0",
      "https://github.com/firmianay/CTF-All-In-One"),
    S("CheatSheetSeries", 3, "github", "web", "en", 1, 829_030, "CC-BY-SA-4.0",
      "https://github.com/OWASP/CheatSheetSeries"),
    S("aircrack-ng", 3, "github", "network", "en", 1, 754_749, "GPL-2.0",
      "https://github.com/aircrack-ng/aircrack-ng"),
    S("thc-hydra", 3, "github", "crypto", "en", 1, 581_581, "AGPL-3.0",
      "https://github.com/vanhauser-thc/thc-hydra"),
    S("masscan", 3, "github", "network", "en", 1, 533_853, "AGPL-3.0",
      "https://github.com/robertdavidgraham/masscan"),
    S("gef", 3, "github", "exploitation", "en", 1, 339_381, "MIT",
      "https://github.com/hugsy/gef"),
    S("flare-floss", 3, "github", "malware", "en", 1, 281_214, "Apache-2.0",
      "https://github.com/mandiant/flare-floss"),
    S("ffuf", 3, "github", "web", "en", 1, 120_414, "Apache-2.0",
      "https://github.com/ffuf/ffuf"),
    S("evilginx2", 3, "github", "social", "en", 1, 61_116, "BSD-3-Clause",
      "https://github.com/kgretzky/evilginx2"),
    S("hollows-hunter", 3, "github", "malware", "en", 1, 57_551, "BSD-2-Clause",
      "https://github.com/hasherezade/hollows_hunter"),
    S("MBE", 3, "github", "exploitation", "en", 1, 34_078, "BSD-2-Clause",
      "https://github.com/RPISEC/MBE"),
    S("frida", 3, "github", "malware", "en", 1, 8_245, "wxWindows-3.1",
      "https://github.com/frida/frida"),
]

# Stage 4 — blog vendor, riset, media 6 bahasa
STAGE4 = [
    S("talos", 4, "web", "malware", "en", 1, 3_412_998, "proprietary-blog",
      "https://blog.talosintelligence.com", {"same_host": True, "max_pages": 2986}),
    S("unit42", 4, "web", "malware", "en", 1, 3_046_504, "proprietary-blog",
      "https://unit42.paloaltonetworks.com", {"same_host": True, "max_pages": 3559}),
    S("mandiant_blog", 4, "web", "malware", "en", 1, 1_080_000, "proprietary-blog",
      "https://www.mandiant.com/resources/blog", {"same_host": True, "max_pages": 600}),
    S("securelist", 4, "web", "malware", "en", 1, 10_970_856, "proprietary-blog",
      "https://securelist.com", {"same_host": True, "max_pages": 3907}),
    S("welivesecurity", 4, "web", "malware", "en", 1, 1_080_000, "proprietary-blog",
      "https://www.welivesecurity.com", {"same_host": True, "max_pages": 600}),
    S("checkpoint_research", 4, "web", "malware", "en", 1, 1_382_076, "proprietary-blog",
      "https://research.checkpoint.com", {"same_host": True, "max_pages": 1206}),
    S("virustotal_blog", 4, "web", "malware", "en", 1, 720_000, "proprietary-blog",
      "https://blog.virustotal.com", {"same_host": True, "max_pages": 400}),
    S("sans_isc", 4, "web", "forensics", "en", 1, 1_620_000, "proprietary-blog",
      "https://isc.sans.edu", {"same_host": True, "max_pages": 900,
                               "link_kw": ("diary", "story")},
      "SANS ISC diaries — forensik & IR"),
    S("dfir_ru", 4, "web", "forensics", "en", 1, 540_000, "proprietary-blog",
      "https://dfir.ru", {"same_host": True, "max_pages": 300}),
    S("malware_traffic_analysis", 4, "web", "network", "en", 1, 720_000,
      "proprietary-blog", "https://www.malware-traffic-analysis.net",
      {"same_host": True, "max_pages": 400}),
    S("anquanke_zh", 4, "web", "web", "zh", 1, 1_440_000, "proprietary-blog",
      "https://www.anquanke.com", {"same_host": True, "max_pages": 800}),
    S("xz_aliyun_zh", 4, "web", "web", "zh", 1, 14_093_534, "proprietary-blog",
      "https://xz.aliyun.com", {"same_host": True, "max_pages": 5138},
      "先知社区 — writeup eksploitasi"),
    S("pediy_zh", 4, "web", "malware", "zh", 1, 1_260_000, "proprietary-forum",
      "https://bbs.pediy.com", {"same_host": True, "max_pages": 700,
                                "link_kw": ("thread", "forum")},
      "看雪 — reverse engineering"),
    S("tencent_security_zh", 4, "web", "malware", "zh", 1, 720_000,
      "proprietary-blog", "https://security.tencent.com",
      {"same_host": True, "max_pages": 400}),
    S("qianxin_zh", 4, "web", "botnet", "zh", 1, 720_000, "proprietary-blog",
      "https://research.qianxin.com", {"same_host": True, "max_pages": 400}),
    S("qiita_ja", 4, "web", "web", "ja", 1, 1_620_000, "proprietary-blog",
      "https://qiita.com", {"same_host": True, "max_pages": 900,
                            "link_kw": ("/items/",)},
      "Qiita — artikel keamanan JP"),
    S("zenn_ja", 4, "web", "web", "ja", 1, 1_260_000, "proprietary-blog",
      "https://zenn.dev", {"same_host": True, "max_pages": 700,
                           "link_kw": ("/articles/",)}),
    S("jpcert_ja", 4, "web", "forensics", "ja", 2, 720_000, "public-report",
      "https://www.jpcert.or.jp", {"same_host": True, "max_pages": 400}),
    S("jvn_ja", 4, "web", "network", "ja", 2, 720_000, "public-gov",
      "https://jvn.jp", {"same_host": True, "max_pages": 400}),
    S("ipa_security_ja", 4, "web", "social", "ja", 2, 720_000, "public-gov",
      "https://www.ipa.go.jp/security/", {"same_host": True, "max_pages": 400}),
    S("hackerone_reports", 4, "web", "web", "en", 1, 1_080_000, "public-disclosure",
      "https://hackerone.com/hacktivity", {"same_host": True, "max_pages": 600},
      "laporan bug bounty publik"),
]

# Stage 5 — dataset HF + adjacency per-bahasa
STAGE5 = [
    S("hf_ctfhoard", 5, "hf", "exploitation", "en", 1, 200_000_000, "check-card",
      "own2pwn-fr/ctfhoard-corpus", {"text_fields": ("text", "content", "writeup")}),
    S("hf_alibaba_ctf", 5, "hf", "exploitation", "zh", 1, 100_000, "apache-2.0",
      "Alibaba-AAIG/alibaba-ctf", {"text_fields": ("text", "content", "question")}),
    S("hf_wmdp", 5, "hf", "web", "en", 1, 256_000_000, "MIT",
      "cais/wmdp-corpora", {"text_fields": ("text", "content"),
                            "config": "cyber-retain-corpus"},
      "WMDP cyber-retain: korpus Bio/Cyber yang dipakai benchmark WMDP"),
    S("hf_arxiv_papers", 5, "hf", "exploitation", "en", 1, 667_000_000, "check-card",
      "common-pile/arxiv_papers_filtered", {"text_fields": ("text",)},
      "lisensi arXiv per-dokumen wajib difilter"),
    S("hf_phishing_emails", 5, "hf", "social", "en", 1, 14_000_000, "check-card",
      "zefang-liu/phishing-email-dataset", {"text_fields": ("text", "Email Text",
                                                            "body", "content")}),
    S("hf_malware_fenrir", 5, "hf", "malware", "en", 1, 120_000_000, "apache-2.0",
      "AlicanKiraz0/Cybersecurity-Dataset-Fenrir-v2.1",
      {"text_fields": ("text", "content", "instruction")}),
    S("hf_cve_cwe", 5, "hf", "web", "en", 1, 10_000_000, "check-card",
      "stasvinokur/cve-and-cwe-dataset-1999-2025",
      {"text_fields": ("text", "description", "content")}),
    S("hf_fineweb2", 5, "hf", "forensics", "ar", 2, 29_455_000_000, "ODC-By",
      "HuggingFaceFW/fineweb-2",
      {"text_fields": ("text",), "config": "arb_Arab",
       "note": "slice bahasa; filter kata kunci keamanan wajib"},
      "adjacency AR — filter keyword keamanan sebelum diterima"),
    S("hf_fineweb2_ko", 5, "hf", "network", "ko", 2, 29_395_000_000, "ODC-By",
      "HuggingFaceFW/fineweb-2",
      {"text_fields": ("text",), "config": "kor_Hang"}),
    S("hf_fineweb2_id", 5, "hf", "network", "id", 2, 42_281_000_000, "ODC-By",
      "HuggingFaceFW/fineweb-2",
      {"text_fields": ("text",), "config": "ind_Latn"}),
    S("hf_hplt2_ar", 5, "hf", "social", "ar", 2, 68_591_000_000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"text_fields": ("text",), "config": "ara_Arab"}),
    S("hf_hplt2_ko", 5, "hf", "network", "ko", 2, 33_721_000_000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"text_fields": ("text",), "config": "kor_Hang"}),
    S("hf_hplt2_id", 5, "hf", "network", "id", 2, 63_382_000_000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"text_fields": ("text",), "config": "ind_Latn"}),
    S("hf_filter_ko", 5, "hf_filter", "forensics", "ko", 2, 200000000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"config": "kor_Hang", "drop_pii": True, "page_size": 100,
       "keywords": ["악성코드",
                       "해킹",
                       "랜섬웨어",
                       "침해사고",
                       "익스플로잇",
                       "사이버 공격",
                       "제로데이",
                       "포렌식",
                       "취약점"]},
      "HPLT-2 KO via datasets-server /filter (tanpa unduh korpus)"),
    S("hf_filter_id", 5, "hf_filter", "network", "id", 2, 200000000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"config": "ind_Latn", "drop_pii": True, "page_size": 100,
       "keywords": ["peretasan",
                       "serangan siber",
                       "celah keamanan",
                       "ransomware",
                       "forensik",
                       "kebocoran data",
                       "phishing"]},
      "HPLT-2 ID via /filter"),
    S("hf_filter_ja", 5, "hf_filter", "exploitation", "ja", 2, 300000000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"config": "jpn_Jpan", "drop_pii": True, "page_size": 100,
       "keywords": ["マルウェア",
                       "不正アクセス",
                       "ランサムウェア",
                       "サイバー攻撃",
                       "ゼロデイ",
                       "フォレンジック",
                       "標的型攻撃",
                       "脆弱性"]},
      "HPLT-2 JA via /filter"),
    S("hf_filter_zh", 5, "hf_filter", "exploitation", "zh", 2, 300000000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"config": "zho_Hans", "drop_pii": True, "page_size": 100,
       "keywords": ["恶意软件",
                       "勒索软件",
                       "网络攻击",
                       "数据泄露",
                       "渗透测试",
                       "零日漏洞",
                       "入侵检测",
                       "取证"]},
      "HPLT-2 ZH via /filter"),
    S("hf_filter_ar", 5, "hf_filter", "social", "ar", 2, 200000000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"config": "ara_Arab", "drop_pii": True, "page_size": 100,
       "keywords": ["اختراق",
                       "برمجيات خبيثة",
                       "تصيد",
                       "هجوم سيبراني",
                       "فدية",
                       "تسريب بيانات"]},
      "HPLT-2 AR via /filter"),
    S("hf_hplt2_ja", 5, "hf", "exploitation", "ja", 2, 372_037_000_000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"text_fields": ("text",), "config": "jpn_Jpan"}),
    S("hf_hplt2_zh", 5, "hf", "exploitation", "zh", 2, 1_196_487_000_000, "CC0",
      "HPLT/HPLT2.0_cleaned",
      {"text_fields": ("text",), "config": "zho_Hans"}),
]

REGISTRY: list[Source] = STAGE1 + STAGE2 + STAGE3 + STAGE4 + STAGE5

# ---------------------------------------------------------------------------
# Yield terukur (bukan tebakan)
# ---------------------------------------------------------------------------
# `est_tokens` di registry adalah **plafon mentah**. Untuk sumber Tier-2
# (HPLT-2 / FineWeb-2 = crawl web umum), porsi yang benar-benar membahas
# keamanan ofensif diukur oleh `measure_hacking_adjacency_yield.py` dan
# disimpan di cache di bawah. `--plan` memakai laju itu supaya angka pool
# tidak menyesatkan (`1836B` mentah vs usable nyata).
ADJACENCY_CACHE = (SCRIPT_DIR.parent / "data"
                   / "hacking_adjacency_yield_cache.json")


def adjacency_rates() -> dict[str, float]:
    """{`dataset#config@tag`: laju STRONG} — hanya entri dari regex terkini."""
    try:
        payload = json.loads(ADJACENCY_CACHE.read_text(encoding="utf-8"))
    except Exception:
        return {}
    suffix = f"@{strong_kw_tag()}"
    out: dict[str, float] = {}
    for key, rec in payload.items():
        if not key.endswith(suffix):
            continue
        rate = rec.get("strong_rate")
        if isinstance(rate, (int, float)) and rec.get("sampled_docs"):
            out[key] = float(rate)
    return out


def usable_tokens(src: Source, rates: dict[str, float] | None = None) -> int | None:
    """Yield unik yang diharapkan; `None` bila sumber Tier-2 belum diukur."""
    if src.tier != 2:
        return src.est_tokens
    cfg = src.options.get("config") if src.options else None
    if not cfg:
        return src.est_tokens
    rates = adjacency_rates() if rates is None else rates
    rate = rates.get(f"{src.url}#{cfg}@{strong_kw_tag()}")
    if rate is None:
        return None
    return int(src.est_tokens * rate)


# Kata kunci keamanan untuk sumber adjacency (fineweb/hplt) agar tetap relevan.
# Dua tingkat: WEAK (generik, banyak false positive: "aman", "enkripsi") dan
# STRONG (khas keamanan ofensif / insiden). Sumber Tier-2 WAJIB cocok STRONG,
# karena pengukuran 2026-12-31 pada HPLT-2 `ara_Arab` memberi hit WEAK 23%
# sementara sebagian besar hanya memuat "أمن" dalam arti umum.
SECURITY_KW = re.compile(
    r"(?:\b(?:exploit|malware|ransomware|phishing|vulnerab\w*|CVE-\d{4}|\"\
    r\"pentest\w*|forensic\w*|botnet|backdoor|keylogger|shellcode|\"\
    r\"buffer overflow|SQL injection|XSS|CSRF|zero[- ]day|threat actor|\"\
    r\"incident response|cryptanalysis|cipher|backdoor)\b)"
    r"|(?:악성코드|보안|취약점|해킹|랜섬웨어|포렌식|침해사고)"
    r"|(?:恶意软件|安全|漏洞|入侵|勒索|取证|攻击)"
    r"|(?:マルウェア|セキュリティ|脆弱性|攻撃|フォレンジック|不正アクセス)"
    r"|(?:keamanan|serangan|kerentanan|malware|peretasan|forensik)"
    r"|(?:اختراق|أمن|ثغرة|برمجيات خبيثة|تصيد|تشفير)",
    re.I,
)

# Hanya istilah yang hampir tidak muncul di luar konteks keamanan ofensif.
# Sumber Tier-2 (HPLT/FineWeb) WAJIB cocok pola ini; WEAK hanya untuk Tier-1.
#
# Revisi 2026-12-31 (pengukuran pertama HPLT, 2000 dok/config): laju STRONG
# awal 2.1-3.1% untuk AR/ID/KO ternyata **false positive** karena kata
# ambigu ikut cocok:
#   ID `eksploitasi` = "eksploitasi alam" (SDA), `kerentanan` = rentan apa saja
#   ZH `漏洞`       = muncul di catatan patch perangkat lunak biasa
#   AR `أمن`        = "aman" (sehari-hari), bukan "keamanan siber"
# Karena itu daftar di bawah hanya memuat istilah yang praktis selalu
# menunjuk insiden/teknik ofensif.
STRONG_KW = re.compile(
    r"(?:\b(?:shellcode|ransomware|phishing|botnet|keylogger|"
    r"buffer overflow|SQL injection|privilege escalation|"
    r"threat actor|zero[- ]day|rootkit|penetration test\w*|"
    r"incident response|cryptanalysis|CVE-\d{4}-\d+)\b)"
    # KO: 해킹/익스플로잇/침해사고 spesifik; `취약점` sengaja dibuang (generik)
    r"|(?:악성코드|랜섬웨어|침해사고|익스플로잇|해킹|사이버 공격|제로데이)"
    # ZH: `漏洞` polos dibuang; hanya frasa exploit/attack
    r"|(?:恶意软件|漏洞利用|勒索软件|提权|入侵检测|渗透测试|远程代码执行"
    r"|零日漏洞|网络攻击|数据泄露)"
    # JA: `脆弱性` polos dibuang
    r"|(?:マルウェア|不正アクセス|ランサムウェア|標的型攻撃|サイバー攻撃"
    r"|脆弱性を悪用|ゼロデイ)"
    # ID: `eksploitasi`/`kerentanan` polos dibuang (ambigu di berita umum)
    r"|(?:peretasan|serangan siber|celah keamanan|perangkat lunak berbahaya"
    r"|kebocoran data|serangan ransomware|eksploitasi celah)"
    # AR: `أمن`/`ثغرة` polos dibuang
    r"|(?:اختراق|برمجيات خبيثة|هجوم سيبراني|تصيد احتيالي|فدية|استغلال ثغرة"
    r"|تسريب بيانات)",
    re.I,
)


def strong_kw_tag() -> str:
    """Sidik regex STRONG; cache hasil ukur diikat ke versi regex ini.

    Tanpa ini, setelah regex diperbaiki `--plan` bisa diam-diam memakai laju
    hasil regex lama (kejadian 2026-12-31: laju `2.55%` masih berasal dari
    daftar yang memuat `kerentanan`/`eksploitasi` yang ambigu).
    """
    return hashlib.sha1(STRONG_KW.pattern.encode("utf-8")).hexdigest()[:12]


# ---------------------------------------------------------------------------
# Utilitas teks
# ---------------------------------------------------------------------------
def sanitize(text: str) -> str:
    if conv is not None:
        return conv.sanitize_v4(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\ufffd", "")
    text = CTRL_RE.sub("", text)
    return re.sub(r"\n{4,}", "\n\n\n", text).strip()


def estimate_tokens(text: str) -> int:
    if conv is not None:
        return conv.estimate_tokens(text)
    return max(1, len(text) // 4)


def detect_lang(text: str) -> str:
    if conv is not None:
        return conv.detect_lang_6(text)
    return "en"


def lang_gate_ok(text: str, lang: str) -> bool:
    """Gate skrip per-bahasa (HACKING_PLAN.md §G.3)."""
    n = max(1, len(text))
    n_ar = len(ARABIC_RE.findall(text))
    n_ko = len(HANGUL_RE.findall(text))
    n_ja = len(KANA_RE.findall(text))
    n_zh = len(HAN_RE.findall(text))
    if lang == "ar":
        return n_ar / n >= 0.35
    if lang == "zh":
        return n_zh / n >= 0.35 and n_ja / n < 0.02
    if lang == "ko":
        return n_ko / n >= 0.25
    if lang == "ja":
        return (n_ja + n_zh) / n >= 0.25 and n_ja / n >= 0.05
    if lang == "id":
        words = [w.lower() for w in WORD_RE.findall(text[:4000])]
        id_hits = sum(1 for w in words if w in ID_STOPWORDS)
        en_hits = sum(1 for w in words if w in EN_STOPWORDS)
        return id_hits > en_hits and id_hits >= 4
    # en: dominan Latin, sedikit CJK/Arab
    return (n_ar + n_ko + n_ja + n_zh) / n < 0.05


def content_hash(text: str) -> bytes:
    h = hashlib.blake2b(digest_size=12)
    h.update(len(text).to_bytes(8, "little", signed=False))
    h.update(text[:2048].strip().encode("utf-8", errors="ignore"))
    return h.digest()


# ---------------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------------
def http_get(url: str, timeout: int = 30, retries: int = 2) -> bytes:
    last = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers={
                "User-Agent": USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/pdf,"
                          "application/json,text/plain;q=0.9,*/*;q=0.8",
            })
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
            last = exc
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"GET gagal {url}: {last}")


def html_to_text(raw: bytes) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw.decode("utf-8", errors="replace"), "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer",
                     "header", "form", "aside"]):
        tag.decompose()
    return soup.get_text("\n", strip=True)


def links_in(raw: bytes, base: str, same_host: bool, link_kw) -> list[str]:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(raw.decode("utf-8", errors="replace"), "lxml")
    base_host = urllib.parse.urlparse(base).netloc
    out, seen = [], set()
    for a in soup.find_all("a", href=True):
        href = urllib.parse.urljoin(base, a["href"].strip())
        if not href.startswith(("http://", "https://")):
            continue
        if same_host and urllib.parse.urlparse(href).netloc != base_host:
            continue
        if link_kw and not any(k in href for k in link_kw):
            continue
        clean = href.split("#")[0]
        if clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
    return out


# ---------------------------------------------------------------------------
# Sink: tulis JSONL per subdomain, dedup, disk guard, state
# ---------------------------------------------------------------------------
class DiskFull(RuntimeError):
    pass


class Sink:
    def __init__(self, root: Path, reserve_gb: float, state_path: Path) -> None:
        self.root = root
        self.reserve_gb = reserve_gb
        self.state_path = state_path
        self.seen: set[bytes] = set()
        self.handles: dict[Path, object] = {}
        self.docs = 0
        self.tokens = 0
        # Token pada awal sumber yang sedang diproses. Adapter WAJIB memakai
        # `tokens - base_tokens` saat membandingkan dengan `cap_tokens`; memakai
        # `sink.tokens` langsung membuat sumber ke-2 dan seterusnya terpotong
        # karena totalnya sudah kumulatif sejak sumber pertama.
        self.base_tokens = 0
        self.written_since_check = 0
        self.per_lang: dict[str, int] = {l: 0 for l in LANGS}
        self.per_sub: dict[str, int] = {s: 0 for s in SUBDOMAINS}
        self._seed_seen()

    def _seed_seen(self) -> None:
        """Muat hash dari korpus yang SUDAH ditulis, supaya `--force`/resume tidak
        menambah duplikat ke file yang sama (dedup `seen` aslinya hanya di memori).

        Hanya memindai `<root>/<subdomain>/<lang>.jsonl`; direktori bantu seperti
        `repos_topo/` sengaja dilewati (ukurannya GB dan bukan keluaran Sink).
        """
        for sub in SUBDOMAINS:
            for lang in LANGS:
                p = self.root / sub / f"{lang}.jsonl"
                if not p.exists():
                    continue
                with p.open(encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        txt = rec.get("text")
                        if txt:
                            self.seen.add(content_hash(txt))

    # -- disk ------------------------------------------------------------
    def _check_disk(self) -> None:
        free_gb = shutil.disk_usage(self.root).free / 1e9
        if free_gb < self.reserve_gb:
            raise DiskFull(f"sisa disk {free_gb:.2f} GB < reserve {self.reserve_gb:.2f} GB")

    def _handle(self, sub: str, lang: str):
        p = self.root / sub / f"{lang}.jsonl"
        if p not in self.handles:
            p.parent.mkdir(parents=True, exist_ok=True)
            self.handles[p] = open(p, "a", encoding="utf-8", newline="\n")
        return self.handles[p]

    # -- emit ------------------------------------------------------------
    def emit(self, *, source: Source, text: str, url: str, declared_lang: str | None = None) -> bool:
        clean = sanitize(text)
        if len(clean) < MIN_TEXT_CHARS:
            return False
        # Sumber adjacency Tier-2 (fineweb/hplt/hf_filter = crawl web umum) WAJIB
        # cocok `STRONG_KW`, sesuai aturan di HACKING_PLAN.md. Sebelumnya kunci
        # `hf_filter` tidak tercakup sehingga hasil panen /filter lolos tanpa
        # gate apa pun dan bercampur siaran pers biasa (diukur 2027-01-01:
        # hanya ~1/3 dok yang benar-benar membahas insiden/teknik ofensif).
        if source.key.startswith(("hf_fineweb", "hf_hplt", "hf_filter")) \
                and not STRONG_KW.search(clean):
            return False
        lang = detect_lang(clean)
        if declared_lang and declared_lang in LANGS:
            # izinkan override deklaratif hanya bila gate bahasa deklaratif lolos
            if lang_gate_ok(clean, declared_lang) and not lang_gate_ok(clean, lang or "en"):
                lang = declared_lang
        if lang not in LANGS:
            return False
        if not lang_gate_ok(clean, lang):
            return False
        ch = content_hash(clean)
        if ch in self.seen:
            return False
        self.seen.add(ch)
        toks = estimate_tokens(clean)
        rec = {
            "id": hashlib.sha1(f"{source.key}|{url}".encode()).hexdigest()[:16],
            "source": source.key,
            "source_url": source.url,
            "url": url,
            "lang": lang,
            "subcabang": source.subdomain,
            "tier": source.tier,
            "license": source.license,
            "tokens": toks,
            "text": clean,
        }
        self._handle(source.subdomain, lang).write(json.dumps(rec, ensure_ascii=False) + "\n")
        self.docs += 1
        self.tokens += toks
        self.per_lang[lang] += toks
        self.per_sub[source.subdomain] += toks
        self.written_since_check += 1
        if self.written_since_check >= 200:
            self.written_since_check = 0
            self._check_disk()
        return True

    def close(self) -> None:
        for h in self.handles.values():
            h.close()
        self.handles.clear()


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------
def fetch_github(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    """Shallow clone -> ekstrak file teks -> hapus clone."""
    if conv is None:
        return {"error": "modul konverter tidak tersedia"}
    work = stage_dir / src.key
    if work.exists():
        shutil.rmtree(work, ignore_errors=True)
    work.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1", "--single-branch", "--quiet", src.url, str(work)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=1800)
    except subprocess.CalledProcessError as exc:
        return {"error": f"git clone gagal: {exc.stderr.decode()[:200]}"}
    got = 0
    try:
        for dirpath, dirnames, filenames in os.walk(work):
            dirnames[:] = [d for d in dirnames if d.lower() not in conv.SKIP_DIRS]
            for fn in filenames:
                if got >= cap_tokens:
                    break
                p = Path(dirpath) / fn
                low = fn.lower()
                ext = p.suffix.lower()
                if low in conv.SKIP_FILENAMES or any(low.endswith(x) for x in conv.SKIP_FILENAME_PATTERNS):
                    continue
                if ext not in conv.ALL_CONVERTIBLE_EXTS:
                    if not (not ext and low in conv.EXTENSIONLESS_NAMES):
                        continue
                try:
                    if p.stat().st_size > 15 * 1024 * 1024:
                        continue
                    if ext == ".pdf":
                        txt = conv.extract_pdf(p)
                    elif ext == ".ipynb":
                        txt = conv.extract_ipynb(p)
                    elif ext in (".html", ".htm"):
                        txt = conv.extract_html(p)
                    else:
                        raw = p.read_bytes()
                        if b"\x00" in raw[:4096]:
                            continue
                        txt = raw.decode("utf-8", errors="replace")
                except Exception:
                    continue
                rel = p.relative_to(work).as_posix()
                if sink.emit(source=src, text=f"# {src.key} :: {rel}\n\n{txt}",
                             url=f"{src.url}/blob/HEAD/{rel}"):
                    got = sink.tokens - sink.base_tokens  # cap berbasis token per sumber
                if got >= cap_tokens:
                    break
            if got >= cap_tokens:
                break
    finally:
        shutil.rmtree(work, ignore_errors=True)     # jangan simpan raw
    return {"tokens": got}


def _resolve_hf_config(ds_name: str) -> str | None:
    """`load_dataset` tanpa config gagal pada dataset multi-config.

    Ambil daftar config dari `huggingface.co/api/datasets/<id>` dan pilih yang
    pertama. Kembalikan None bila dataset memang single-config.
    """
    try:
        raw = http_get(f"https://huggingface.co/api/datasets/{ds_name}", timeout=20)
        info = json.loads(raw)
    except Exception:
        return None
    cfgs = info.get("cardData", {}).get("configs") or []
    names = []
    for c in cfgs:
        if isinstance(c, dict) and c.get("config_name"):
            names.append(c["config_name"])
    if not names:
        # `configs` kadang hanya daftar string
        names = [c for c in cfgs if isinstance(c, str)]
    if not names:
        return None
    # Utamakan config yang relevan domain keamanan bila ada.
    for hint in ("cyber", "security", "malware", "defense", "offense"):
        for n in names:
            if hint in n.lower():
                return n
    return names[0]


def fetch_hf(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    from datasets import load_dataset
    ds_name = src.url
    cfg = src.options.get("config")
    fields = src.options.get("text_fields", ("text",))
    # `max_rows` mengukur **laju lolos per baris** (jumlah baris yang dipindai),
    # terpisah dari `cap_tokens` (jumlah token yang disimpan). Tanpa ini,
    # probe sumber Tier-2 hanya bisa ditebak dari est_tokens yang sudah terbukti
    # melebih-lebihkan 18x-41x.
    max_rows = int(src.options.get("max_rows") or 0)
    got, rows = 0, 0
    try:
        if cfg:
            ds = load_dataset(ds_name, cfg, split="train", streaming=True)
        else:
            ds = load_dataset(ds_name, split="train", streaming=True)
    except Exception as exc:
        if cfg or "Config name is missing" not in str(exc):
            return {"error": f"load_dataset gagal: {type(exc).__name__}: {exc}"}
        cfg = _resolve_hf_config(ds_name)
        if not cfg:
            return {"error": f"butuh config, tidak bisa ditebak: {exc}"}
        try:
            ds = load_dataset(ds_name, cfg, split="train", streaming=True)
        except Exception as exc2:
            return {"error": f"load_dataset(config={cfg}) gagal: {exc2}"}
    for row in ds:
        if got >= cap_tokens:
            break
        if max_rows and rows >= max_rows:
            break
        rows += 1
        text = ""
        for f in fields:
            v = row.get(f)
            if isinstance(v, str) and len(v) > MIN_TEXT_CHARS:
                text = v
                break
        if not text and isinstance(row.get("messages"), list):
            text = "\n\n".join(m.get("content", "") for m in row["messages"]
                               if isinstance(m, dict) and isinstance(m.get("content"), str))
        if not text:
            continue
        if sink.emit(source=src, text=text, url=f"hf:{ds_name}#{rows}"):
            got = sink.tokens - sink.base_tokens
    return {"tokens": got, "rows_scanned": rows}


def fetch_web(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    max_pages = int(src.options.get("max_pages", 300))
    same_host = bool(src.options.get("same_host", True))
    kw = src.options.get("link_kw")
    start = src.url
    got, pages = 0, 0
    queue: list[str] = [start]
    seen: set[str] = set()
    while queue and pages < max_pages and got < cap_tokens:
        url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            raw = http_get(url, timeout=25)
        except Exception:
            continue
        pages += 1
        ctype = "html"
        if raw[:5] == b"%PDF-":
            ctype = "pdf"
        try:
            if ctype == "pdf":
                if conv is None:
                    continue
                import fitz
                doc = fitz.open(stream=raw, filetype="pdf")
                txt = "\n\n".join(pg.get_text("text") for pg in doc)
                doc.close()
            else:
                txt = html_to_text(raw)
        except Exception:
            continue
        if sink.emit(source=src, text=txt, url=url):
            got = sink.tokens - sink.base_tokens
        if len(queue) < max_pages:
            try:
                queue.extend(links_in(raw, url, same_host, kw)[:60])
            except Exception:
                pass
    return {"tokens": got, "pages": pages}


def fetch_wiki(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    api = src.url.rstrip("/") + "/w/api.php"
    got, pages = 0, 0
    max_pages = int(src.options.get("max_pages", 800))
    for cat in src.options.get("categories", []):
        if got >= cap_tokens or pages >= max_pages:
            break
        cursor: str | None = ""
        while got < cap_tokens and pages < max_pages:
            params = {
                "action": "query", "format": "json", "list": "categorymembers",
                "cmtitle": f"Category:{cat}", "cmlimit": "100",
                "cmtype": "page", "cmsort": "timestamp",
            }
            if cursor:
                params["cmcontinue"] = cursor
            try:
                data = json.loads(http_get(api + "?" + urllib.parse.urlencode(params)))
            except Exception:
                break
            members = data.get("query", {}).get("categorymembers", [])
            if not members:
                break
            for m in members:
                if got >= cap_tokens or pages >= max_pages:
                    break
                pages += 1
                ep = {
                    "action": "query", "format": "json", "prop": "extracts",
                    "explaintext": "1", "exsectionformat": "plain",
                    "titles": m["title"], "redirects": "1",
                }
                try:
                    ed = json.loads(http_get(api + "?" + urllib.parse.urlencode(ep)))
                    pg = next(iter(ed.get("query", {}).get("pages", {}).values()), {})
                    txt = pg.get("extract") or ""
                except Exception:
                    continue
                if sink.emit(source=src, text=txt,
                             url=f"{src.url}/wiki/{m['title'].replace(' ', '_')}"):
                    got = sink.tokens - sink.base_tokens
            cursor = data.get("continue", {}).get("cmcontinue")
            if not cursor:
                break
    return {"tokens": got, "pages": pages}


def fetch_arxiv(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    max_results = int(src.options.get("max_results", 1000))
    with_pdf = bool(src.options.get("with_pdf", True))
    # `queries` memungkinkan kueri bebas (mis. `all:malware AND all:forensics`);
    # `catalogs` dipertahankan untuk sumber lama yang hanya menyaring kategori.
    search = list(src.options.get("queries", [])) or [
        f"cat:{c}" for c in src.options.get("catalogs", ["cs.CR"])]
    got, n = 0, 0
    for sq in search:
        start = 0
        enc = urllib.parse.quote(sq, safe=":()")
        while start < max_results and got < cap_tokens:
            q = (f"http://export.arxiv.org/api/query?search_query={enc}"
                 f"&start={start}&max_results=100&sortBy=submittedDate&sortOrder=descending")
            try:
                raw = http_get(q, timeout=40)
            except Exception:
                break
            ids = re.findall(rb"<id>http://arxiv.org/abs/([^<]+)</id>", raw)
            if not ids:
                break
            for aid in ids:
                aid_s = aid.decode()
                if got >= cap_tokens:
                    break
                n += 1
                text = ""
                if with_pdf:
                    try:
                        pdf = http_get(f"https://arxiv.org/pdf/{aid_s}", timeout=60)
                        import fitz
                        doc = fitz.open(stream=pdf, filetype="pdf")
                        text = "\n\n".join(pg.get_text("text") for pg in doc)
                        doc.close()
                    except Exception:
                        text = ""
                if sink.emit(source=src, text=text, url=f"https://arxiv.org/abs/{aid_s}"):
                    got = sink.tokens - sink.base_tokens
            start += 100
            time.sleep(3)       # sopan terhadap API arXiv
    return {"tokens": got, "entries": n}


def fetch_rfc(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    got = 0
    for num in src.options.get("specs", []):
        if got >= cap_tokens:
            break
        url = f"https://www.rfc-editor.org/rfc/rfc{num}.txt"
        try:
            raw = http_get(url, timeout=30)
        except Exception:
            continue
        if sink.emit(source=src, text=raw.decode("utf-8", errors="replace"), url=url):
            got = sink.tokens - sink.base_tokens
        time.sleep(0.5)
    return {"tokens": got}


def fetch_pdf(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    if conv is None:
        return {"error": "modul konverter tidak tersedia"}
    got, n = 0, 0
    for url in src.options.get("urls", []):
        if got >= cap_tokens:
            break
        try:
            raw = http_get(url, timeout=60)
        except Exception:
            continue
        n += 1
        try:
            import fitz
            doc = fitz.open(stream=raw, filetype="pdf")
            txt = "\n\n".join(pg.get_text("text") for pg in doc)
            doc.close()
        except Exception:
            continue
        if sink.emit(source=src, text=txt, url=url):
            got = sink.tokens - sink.base_tokens
    return {"tokens": got, "pdfs": n}


def fetch_hf_filter(src: Source, sink: Sink, stage_dir: Path, cap_tokens: int) -> dict:
    """Ambil baris lewat `datasets-server` `/filter`, bukan dengan mengunduh korpus.

    Latar belakang (diukur `2027-01-01`): streaming `datasets` untuk
    `HPLT2.0_cleaned` MATI di tengah jalan
    (`Got disconnected from remote data host. Retrying in 5sec [1/20]`) setelah
    `2j13m` tanpa progres, dan tetap mengunduh shard parquet penuh
    (`3,3 GB` untuk `2.000` baris). `/filter` menyaring di sisi server sehingga
    yang diunduh hanya baris yang cocok.

    Batasan yang harus diterima: `num_rows_total` dilaporkan `partial=True`,
    artinya server hanya memindai sebagian file. Nilai itu adalah **plafon
    halaman**, bukan jumlah sebenarnya di dataset.
    """
    ds_name = src.url
    cfg = src.options.get("config")
    keyword_field = src.options.get("keyword_field", "text")
    # Klausa disusun di sini, bukan diketik di registry: menghindari escaping
    # bersarang `"text" LIKE '%kw%'` yang mudah salah dan sulit dibaca.
    where_list = list(src.options.get("where", [])) or [
        f'"{keyword_field}" LIKE ' + "'%" + kw + "%'"
        for kw in src.options.get("keywords", [])
    ]
    max_rows = int(src.options.get("max_rows") or 0)
    drop_pii = bool(src.options.get("drop_pii", True))
    page = int(src.options.get("page_size", 100))
    got, rows, pages = 0, 0, 0
    for where in where_list:
        offset = 0
        total = None
        while got < cap_tokens:
            if max_rows and rows >= max_rows:
                return {"tokens": got, "rows_scanned": rows, "pages": pages}
            params = {"dataset": ds_name, "config": cfg, "split": "train",
                      "where": where, "length": page, "offset": offset}
            url = ("https://datasets-server.huggingface.co/filter?"
                   + urllib.parse.urlencode(params))
            data = None
            for attempt in range(4):
                try:
                    data = json.loads(http_get(url, timeout=60))
                    break
                except Exception as exc:            # 503 = rate-limit
                    last = exc
                    time.sleep(6 * (attempt + 1))
            if data is None:
                print(f"      filter gagal ({where[:40]}): {type(last).__name__}",
                      flush=True)
                break
            total = data.get("num_rows_total")
            batch = data.get("rows", [])
            if not batch:
                break
            pages += 1
            for item in batch:
                row = item.get("row", item)
                if got >= cap_tokens:
                    break
                rows += 1
                if drop_pii and row.get("pii"):
                    continue                    # jangan simpan data pribadi
                text = row.get(keyword_field) or ""
                if not isinstance(text, str) or len(text) < MIN_TEXT_CHARS:
                    continue
                url_doc = row.get("u") or row.get("url") or f"hf:{ds_name}#{rows}"
                if sink.emit(source=src, text=text, url=str(url_doc)):
                    got = sink.tokens - sink.base_tokens
            offset += len(batch)
            if total is not None and offset >= total:
                break
            time.sleep(1.5)                        # sopan ke datasets-server
    return {"tokens": got, "rows_scanned": rows, "pages": pages}


ADAPTERS = {
    "github": fetch_github, "hf": fetch_hf, "web": fetch_web, "wiki": fetch_wiki,
    "arxiv": fetch_arxiv, "rfc": fetch_rfc, "pdf": fetch_pdf,
    "hf_filter": fetch_hf_filter,
}


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def topo_repo_slugs() -> set[str]:
    """Slug GitHub yang sudah dipacking topologis (lowercase)."""
    try:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import pack_repos_topo_128k as prt
    except Exception:
        return set()
    out = set()
    for _name, url, *_rest in getattr(prt, "REGISTRY_HACKING", ()):
        out.add(url.split("github.com/")[-1].removesuffix(".git").strip("/").lower())
    return out


def load_state(path: Path) -> dict:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def run(args) -> dict:
    root = Path(args.root)
    stage_dir = root / "_staging"
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "state.json"
    state = load_state(state_path)

    free_gb = shutil.disk_usage(root).free / 1e9
    reserve = args.reserve_gb if args.reserve_gb is not None else min(8.0, free_gb * 0.35)
    if args.max_disk_gb:
        budget = args.max_disk_gb
    else:
        budget = max(1.0, free_gb - reserve)
    print(f"[disk] free={free_gb:.2f}GB reserve={reserve:.2f}GB budget={budget:.2f}GB", flush=True)

    wanted_stages = set(range(1, 6)) if args.stage == "all" else {int(args.stage)}
    wanted_langs = set(args.langs.split(",")) if args.langs else set(LANGS)
    wanted_subs = set(args.subdomains.split(",")) if args.subdomains else set(SUBDOMAINS)

    want_src = {k.strip() for k in getattr(args, "sources", "").split(",") if k.strip()}
    selected = [s for s in REGISTRY
                if s.stage in wanted_stages
                and (s.lang in wanted_langs or s.lang == "multi")
                and s.subdomain in wanted_subs
                and (not want_src or s.key in want_src)]
    if want_src:
        missing = want_src - {s.key for s in selected}
        if missing:
            raise SystemExit(f"[gagal] sumber tidak dipilih: {sorted(missing)}")

    # Repo yang sudah dikemas `pack_repos_topo_128k.py --registry hacking`
    # menjadi jendela 32K-128K TIDAK boleh diambil ulang sebagai dokumen
    # pendek: isinya sama, hanya ukurannya beda, sehingga dedup exact/near-dup
    # di tahap curate tidak akan menangkapnya dan pool jadi dobel hitung.
    if not getattr(args, "keep_topo_overlap", False):
        topo_slugs = topo_repo_slugs()
        if topo_slugs:
            kept = []
            for s in selected:
                slug = s.url.split("github.com/")[-1].removesuffix(".git").strip("/")
                if s.kind == "github" and slug.lower() in topo_slugs:
                    print(f"[topo] {s.key:26s} dilewati: sudah dikemas sebagai "
                          f"jendela panjang (repos_topo_128k.jsonl)", flush=True)
                    state.setdefault(s.key, {})["status"] = "superseded_by_topo"
                    continue
                kept.append(s)
            selected = kept

    # Batas halaman global (pilot / uji cepat). Menghormati batas per-sumber
    # bila sudah lebih kecil.
    if args.max_pages:
        for s in selected:
            cur = s.options.get("max_pages")
            if cur is None:
                s.options["max_pages"] = args.max_pages
            else:
                s.options["max_pages"] = min(int(cur), args.max_pages)

    if args.max_rows:
        for s_ in selected:
            s_.options.setdefault("max_rows", args.max_rows)

    sink = Sink(root, reserve_gb=reserve, state_path=state_path)
    report = {}
    start_docs, start_tokens = sink.docs, sink.tokens

    try:
        for src in selected:
            prev = state.get(src.key, {})
            if prev.get("status") == "done" and not args.force:
                print(f"[skip] {src.key:26s} sudah selesai ({prev.get('tokens', 0)/1e6:.1f}M)", flush=True)
                continue
            cap = args.max_tokens_per_source or src.est_tokens
            print(f"[{src.stage}] {src.key:26s} {src.kind:6s} {src.subdomain:12s} "
                  f"{src.lang:2s} cap={cap/1e6:.0f}M", flush=True)
            t0 = time.time()
            before = sink.tokens
            sink.base_tokens = before
            try:
                res = ADAPTERS[src.kind](src, sink, stage_dir, cap)
                status = "done" if not res.get("error") else "error"
            except DiskFull as exc:
                state[src.key] = {"status": "paused_disk", "error": str(exc)}
                print(f"      DISK STOP: {exc}", flush=True)
                status, res = "paused_disk", {"error": str(exc)}
            except KeyboardInterrupt:
                state[src.key] = {"status": "interrupted"}
                print("      interrupted", flush=True)
                raise
            except Exception as exc:
                status, res = "error", {"error": f"{type(exc).__name__}: {exc}"}
            dt = time.time() - t0
            new_tok = sink.tokens - before
            state[src.key] = {
                "status": status, "kind": src.kind, "subdomain": src.subdomain,
                "lang": src.lang, "tier": src.tier, "license": src.license,
                "new_tokens": new_tok, "elapsed_sec": round(dt, 1), **res,
            }
            state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"      -> {status} +{new_tok/1e6:.2f}M tok in {dt:.0f}s"
                  + (f"  ERR={res['error'][:90]}" if res.get("error") else ""), flush=True)
            report[src.key] = state[src.key]
            if status == "paused_disk":
                break
    finally:
        sink.close()

    total_new = sink.tokens - start_tokens
    summary = {
        "root": str(root),
        "sources_selected": len(selected),
        "docs": sink.docs - start_docs,
        "tokens": total_new,
        "per_lang": sink.per_lang,
        "per_subdomain": sink.per_sub,
        "disk_budget_gb": round(budget, 2),
        "reserve_gb": round(reserve, 2),
        "sources": report,
    }
    (root / "fetch_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 74)
    print(f"dokumen: {summary['docs']:,} | token: {total_new/1e6:.2f}M")
    for l, v in sink.per_lang.items():
        if v:
            print(f"  {l}: {v/1e6:.2f}M")
    print(f"laporan: {root/'fetch_report.json'}")
    print("=" * 74)
    return summary


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def cmd_list() -> int:
    print(f"{'stage':>5} {'key':26s} {'kind':6s} {'sub':12s} {'lang':4s} "
          f"{'tier':>4} {'est':>7}  license")
    total = 0
    for s in REGISTRY:
        total += s.est_tokens
        print(f"{s.stage:>5} {s.key:26s} {s.kind:6s} {s.subdomain:12s} {s.lang:4s} "
              f"{s.tier:>4} {s.est_tokens/1e6:>6.0f}M  {s.license}")
    print(f"\nsumber: {len(REGISTRY)} | perkiraan pool: {total/1e9:.2f}B token")
    return 0


def cmd_plan(free_gb: float) -> int:
    print(f"Rencana per stage (pool > target {TARGET_TOKENS/1e9:.2f}B, "
          f"epoch <= 0.8x)")
    print("'usable' = est_tokens x laju STRONG terukur ("
          "measure_hacking_adjacency_yield.py); sumber Tier-2 tanpa ukuran "
          "ditandai '?' dan dihitung mentah.\n")
    rates = adjacency_rates()
    grand_raw = grand_usable = 0
    for stage in range(1, 6):
        srcs = [s for s in REGISTRY if s.stage == stage]
        tot = sum(s.est_tokens for s in srcs)
        core = sum(s.est_tokens for s in srcs if s.tier == 1)
        usable = 0
        unmeasured = 0
        by_lang: dict[str, int] = {}
        for s in srcs:
            u = usable_tokens(s, rates)
            if u is None:
                unmeasured += 1
                u = s.est_tokens
            usable += u
            by_lang[s.lang] = by_lang.get(s.lang, 0) + u
        grand_raw += tot
        grand_usable += usable
        langs = ", ".join(f"{k}:{v/1e9:.2f}B" for k, v in sorted(by_lang.items()))
        q = f" [{unmeasured} belum diukur]" if unmeasured else ""
        print(f"Stage {stage}: {len(srcs):2d} sumber | raw {tot/1e9:7.2f}B | "
              f"usable {usable/1e9:6.2f}B (core {core/1e9:4.2f}B){q}")
        print(f"          per bahasa (usable): {langs}")
    print(f"\nTOTAL: raw {grand_raw/1e9:.2f}B -> usable {grand_usable/1e9:.3f}B")
    need = TARGET_TOKENS * 1.30
    verdict = "CUKUP" if grand_usable >= need else "TIDAK CUKUP"
    print(f"Target Tabel C v3.1 {TARGET_TOKENS/1e9:.3f}B x 1.30 = "
          f"{need/1e9:.3f}B pool -> {verdict}")
    print(f"epoch = {TARGET_TOKENS/max(grand_usable,1):.3f}x "
          f"(syarat <= 0.80x)")
    if grand_usable < need:
        safe = grand_usable / 1.30
        print(f"Target maksimum yang didukung bukti: {safe/1e9:.3f}B token")
    # Sebelumnya argumen `max_gb` adalah ruang bebas, tetapi dicetak seolah
    # syarat. Sekarang keduanya dipisah supaya angka tidak salah dibaca.
    gb_zst = TARGET_TOKENS * 0.853 / 1e9      # terukur (HACKING_PLAN_FETCH §11)
    gb_tok = TARGET_TOKENS * 0.971 / 1e9      # batas konservatif
    gb_need = gb_tok + gb_zst + 5.0           # .tok + .zst + ruang kerja
    print(f"\nDisk: butuh >= {gb_need:.1f} GB bebas "
          f"(.tok {gb_tok:.2f} GB + .zst {gb_zst:.2f} GB + 5 GB kerja); "
          f"tersedia {free_gb:.1f} GB -> "
          f"{'OK' if free_gb >= gb_need else 'KURANG'}")
    return 0


def cmd_selftest(args) -> int:
    """Uji tiap adapter dengan 1 unit sumber (murah, beberapa MB)."""
    root = Path(args.root) / "selftest"
    # WAJIB bersih: `Sink._seed_seen()` memuat hash dari file yang sudah ada,
    # sehingga menjalankan selftest dua kali di direktori yang sama membuat
    # semua probe terdedup dan dilaporkan EMPTY padahal adapter sehat.
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True, exist_ok=True)
    sink = Sink(root, reserve_gb=1.0, state_path=root / "state.json")
    probes = [
        ("rfc",      "rfc_probe",      "network", "en",
         {"specs": ["8446"]}, "https://www.rfc-editor.org"),
        ("wiki",     "wiki_probe",     "network", "ko",
         {"categories": ["컴퓨터_보안"], "max_pages": 2}, "https://ko.wikipedia.org"),
        ("web",      "web_probe",      "web",     "en",
         {"same_host": True, "max_pages": 2}, "https://owasp.org/www-project-top-ten/"),
        ("arxiv",    "arxiv_probe",    "exploitation", "en",
         {"catalogs": ["cs.CR"], "max_results": 2, "with_pdf": True},
         "https://export.arxiv.org"),
        ("pdf",      "pdf_probe",      "forensics", "en",
         {"urls": ["https://nvlpubs.nist.gov/nistpubs/Legacy/SP/nistspecialpublication800-86.pdf"]},
         "https://nvlpubs.nist.gov"),
        ("github",   "gh_probe",       "exploitation", "en", {},
         "https://github.com/shellphish/how2heap"),
        ("hf",       "hf_probe",       "web",     "en",
         {"text_fields": ("text", "content")}, "cais/wmdp-corpora"),
        ("hf_filter", "hff_probe",     "forensics", "ko",
         {"config": "kor_Hang", "keywords": ["악성코드"], "page_size": 3},
         "HPLT/HPLT2.0_cleaned"),
    ]
    ok = 0
    for kind, key, sub, lang, opts, url in probes:
        src = S("probe_"+key, 0, kind, sub, lang, 1, 2_000_000, "test", url, opts)
        before = sink.tokens
        sink.base_tokens = before      # cap berlaku per-adapter, bukan kumulatif
        try:
            res = ADAPTERS[kind](src, sink, root, cap_tokens=2_000_000)
            got = (sink.tokens - before) / 1e6
            status = "OK " if got > 0 else "EMPTY"
            if got > 0:
                ok += 1
        except Exception as exc:
            res, got, status = {"error": f"{type(exc).__name__}: {exc}"}, 0.0, "FAIL"
        print(f"  {kind:7s} {status:6s} +{got:6.3f}M  {res}")
    sink.close()
    print(f"\n{ok}/{len(probes)} adapter menghasilkan token. Output: {root}")
    return 0 if ok >= 5 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=None,
                    help="folder output (default: D:\\korpus_bahasa\\data\\hacking_v3 di Windows, "
                         "else data/hacking_v3_fetch)")
    ap.add_argument("--list", action="store_true", help="tampilkan registry sumber")
    ap.add_argument("--plan", action="store_true", help="ringkasan pool per stage")
    ap.add_argument("--selftest", action="store_true", help="uji tiap adapter (murah)")
    ap.add_argument("--stage", default="1", help="1..5 atau all (default 1)")
    ap.add_argument("--langs", default="", help="mis. ko,id")
    ap.add_argument("--subdomains", default="", help="mis. web,social")
    ap.add_argument("--sources", default="",
                    help="batasi ke kunci sumber tertentu, mis. "
                         "rfc_security,nist_sp,arxiv_cscr")
    ap.add_argument("--max-disk-gb", type=float, default=None,
                    help="batas pemakaian; default = free - reserve")
    ap.add_argument("--reserve-gb", type=float, default=None,
                    help="sisa disk minimum yang harus dipertahankan (default min(8, 35%% free))")
    ap.add_argument("--max-tokens-per-source", type=int, default=None)
    ap.add_argument("--max-pages", type=int, default=None,
                    help="batas halaman global per sumber (untuk pilot)")
    ap.add_argument("--max-rows", type=int, default=None,
                    help="batas baris dipindai per sumber HF (mengukur laju lolos)")
    ap.add_argument("--force", action="store_true", help="ulangi sumber yang sudah done")
    ap.add_argument("--keep-topo-overlap", dest="keep_topo_overlap",
                    action="store_true",
                    help="jangan lewati repo yang sudah dikemas "
                         "pack_repos_topo_128k (default: dilewati, mencegah dobel hitung)")
    args = ap.parse_args()

    if args.root is None:
        if os.name == "nt":
            args.root = r"D:\korpus_bahasa\data\hacking_v3"
        else:
            args.root = str(SCRIPT_DIR.parent / "data" / "hacking_v3_fetch")

    if args.list:
        return cmd_list()
    if args.plan:
        free_gb = shutil.disk_usage(".").free / 1e9
        return cmd_plan(free_gb)
    if args.selftest:
        return cmd_selftest(args)
    return 0 if run(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
