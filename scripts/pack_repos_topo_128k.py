#!/usr/bin/env python3
r"""
pack_repos_topo_128k.py — Topological Dependency-Ordered Single-Repository 64K-128K Builder
(ZERO Artificial Random Stitching · Genuine Long-Range Code Dependencies).

Dua mode:

1. **code** (default, perilaku lama) — repo umum/kode untuk korpus `code_docs`:
   Rust/Kotlin/Flutter/Swift/C++/Python/Lean. Dipakai oleh
   `build_phase_context_corpora_6lang.py` (`import pack_repos_topo_128k as prt`).

2. **hacking** (`--registry hacking`) — Domain #13 `unknown` (offensive security).
   Mengemas repo ofensif/DFIR menjadi jendela panjang `.jsonl` dengan skema yang
   langsung diterima `tokenize_hacking_corpus.py` (`subcabang`, `lang`,
   `tokens`, `phase_bucket`, `text`). Ini melengkapi `HACKING_PLAN.md` §G.8.4:
   tanpa mode ini, fase `p2`-`p7` hanya berisi `0` dokumen `>16K`.

Instead of concatenating unrelated files, this tool clones ONE real open-source
repository at a time, parses actual cross-file dependencies (`import`, `use`,
`#include`, `mod`, `package:`, `require`), sorts files topologically via Kahn's
algorithm (core definitions/types FIRST -> consumers/screens/tests AFTER), and
emits coherent 64K-128K-token repository documents (or chapter-ordered whole
technical guides for JA/KO/ZH/EN)!

Supports:
  - Rust (tokio, axum, serde, rust-lang/book)
  - Kotlin / Android (android/nowinandroid, android/compose-samples, kotlinx.coroutines)
  - Dart / Flutter (flutter/samples, flutter/packages/go_router, riverpod)
  - Swift / iOS (swift-foundation, swift-composable-architecture, swiftlang/swift-book)
  - C++ / CUDA (NVIDIA/cccl, CppCoreGuidelines)
  - Python (fastapi, pydantic)
  - Lean 4 / Math (mathlib4 coherent submodules)
  - Whole-Module Technical Books in JA / KO / ZH (mdn/translated-content whole Web guides)
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

CODE_EXTS = {
    ".rs", ".kt", ".kts", ".java", ".dart", ".swift", ".py", ".c", ".h",
    ".cc", ".cpp", ".hpp", ".cu", ".cuh", ".go", ".ts", ".tsx", ".js",
    ".css", ".html", ".lean", ".md", ".toml", ".gradle",
}
SKIP_DIRS = {".git", "node_modules", "target", "build", "dist", ".gradle", "vendor", "Pods", "__pycache__", "assets", "images"}
SKIP_SUFFIXES = (".g.dart", ".freezed.dart", ".min.css", ".min.js", ".lock", ".pb.swift", ".pb.go")

# Regexes to extract referenced module/file stems for topological sorting
RE_IMPORTS = [
    re.compile(r"^\s*#include\s+[\"<]([^\">]+)[\">]", re.M),                # C / C++ / CUDA
    re.compile(r"^\s*(?:pub\s+)?(?:use|mod)\s+([a-zA-Z0-9_:]+)", re.M),     # Rust
    re.compile(r"^\s*import\s+['\"]?([a-zA-Z0-9_./:-]+)['\"]?", re.M),      # Kotlin / Java / Dart / Swift / Python / JS
    re.compile(r"^\s*from\s+([a-zA-Z0-9_.]+)\s+import\b", re.M),            # Python
]

REPOS = [
    ("rust_tokio",       "https://github.com/tokio-rs/tokio.git",                       ["tokio/src", "examples"]),
    ("rust_axum",        "https://github.com/tokio-rs/axum.git",                        ["axum/src", "examples"]),
    ("rust_book_2024",   "https://github.com/rust-lang/book.git",                       ["src"]),
    ("kotlin_nia",       "https://github.com/android/nowinandroid.git",                 ["app", "core", "feature"]),
    ("kotlin_compose",   "https://github.com/android/compose-samples.git",              ["Jetcaster", "JetNews", "Reply"]),
    ("flutter_samples",  "https://github.com/flutter/samples.git",                      ["compass_app", "veggieseasons", "wonderous"]),
    ("flutter_gorouter", "https://github.com/flutter/packages.git",                     ["packages/go_router"]),
    ("swift_tca",        "https://github.com/pointfreeco/swift-composable-architecture.git", ["Sources", "Examples"]),
    ("swift_book_6",     "https://github.com/swiftlang/swift-book.git",                 ["TSPL.docc"]),
    ("python_fastapi",   "https://github.com/fastapi/fastapi.git",                      ["fastapi", "docs/en/docs"]),
    ("cpp_cccl_cuda",    "https://github.com/NVIDIA/cccl.git",                          ["thrust/thrust", "cub/cub/block"]),
    ("lean4_mathlib_alg","https://github.com/leanprover-community/mathlib4.git",        ["Mathlib/Algebra/Group", "Mathlib/Algebra/Ring", "Mathlib/Analysis/Calculus"]),
]

# ---------------------------------------------------------------------------
# Mode `--registry hacking` — Domain #13 `unknown` (offensive security / DFIR)
# ---------------------------------------------------------------------------
# `est_tokens` di bawah adalah hasil **ukur** `scripts/estimate_hacking_source_yield.py
# --measure` (shallow clone -> tokenisasi -> hapus), bukan angka ketikan. Audit
# 2026-12-31 menemukan `est_tokens` registry lama dilebih-lebihkan 18x-41x, jadi
# setiap penambahan repo di sini wajib punya angka terukur.
#
# `subs = None` berarti clone penuh (tanpa sparse-checkout).
REGISTRY_HACKING = [
    # Diukur dengan `estimate_hacking_source_yield.py --measure` (clone -> hitung
    # -> hapus). `subs=None` = clone penuh, sama seperti saat pengukuran, supaya
    # `tokens` hasil pack sebanding dengan `est_tokens`.
    # nama, url, sparse dirs, sub-cabang, lang, est_tokens, lisensi
    ('SecLists', 'https://github.com/danielmiessler/SecLists.git', None, 'exploitation', "en", 150_318_413, 'MIT'),
    ('wireshark', 'https://github.com/wireshark/wireshark.git', None, 'network', "en", 89_631_781, 'GPL-2.0'),
    ('ghidra', 'https://github.com/NationalSecurityAgency/ghidra.git', None, 'malware', "en", 55_093_531, 'Apache-2.0'),
    ('wazuh', 'https://github.com/wazuh/wazuh.git', None, 'forensics', "en", 29_188_411, 'GPL-2.0'),
    ('capstone', 'https://github.com/capstone-engine/capstone.git', None, 'malware', "en", 24_647_378, 'BSD-3-Clause'),
    ('atomic-red-team', 'https://github.com/redcanaryco/atomic-red-team.git', None, 'exploitation', "en", 15_761_154, 'MIT'),
    ('rizin', 'https://github.com/rizinorg/rizin.git', None, 'malware', "en", 15_354_129, 'LGPL-3.0'),
    ('radare2', 'https://github.com/radareorg/radare2.git', None, 'malware', "en", 14_222_439, 'LGPL-3.0'),
    ('PoC-in-GitHub', 'https://github.com/nomi-sec/PoC-in-GitHub.git', None, 'exploitation', "en", 12_108_513, 'mixed'),
    ('nuclei-templates', 'https://github.com/projectdiscovery/nuclei-templates.git', None, 'web', "en", 11_920_598, 'MIT'),
    ('nmap', 'https://github.com/nmap/nmap.git', None, 'network', "en", 11_360_836, 'NPSL'),
    ('john', 'https://github.com/openwall/john.git', None, 'crypto', "en", 10_163_775, 'GPL-2.0'),
    ('hashcat', 'https://github.com/hashcat/hashcat.git', None, 'crypto', "en", 10_009_087, 'MIT'),
    ('sliver', 'https://github.com/BishopFox/sliver.git', None, 'botnet', "en", 9_950_159, 'GPL-3.0'),
    ('bettercap', 'https://github.com/bettercap/bettercap.git', None, 'network', "en", 9_780_034, 'GPL-3.0'),
    ('domain-generation-algorithms', 'https://github.com/baderj/domain_generation_algorithms.git', None, 'botnet', "en", 9_165_709, 'Apache-2.0'),
    ('angr', 'https://github.com/angr/angr.git', None, 'malware', "en", 6_462_714, 'BSD-2-Clause'),
    ('hacktricks', 'https://github.com/carlospolop/hacktricks.git', None, 'web', "en", 4_839_659, 'unverified'),
    ('zaproxy', 'https://github.com/zaproxy/zaproxy.git', None, 'web', "en", 4_353_637, 'Apache-2.0'),
    ('Mythic', 'https://github.com/its-a-feature/Mythic.git', None, 'botnet', "en", 4_223_562, 'BSD-3-Clause'),
    ('velociraptor', 'https://github.com/Velocidex/velociraptor.git', None, 'forensics', "en", 4_071_286, 'AGPL-3.0'),
    ('sleuthkit', 'https://github.com/sleuthkit/sleuthkit.git', None, 'forensics', "en", 3_927_504, 'CPL-1.0'),
    ('pwndbg', 'https://github.com/pwndbg/pwndbg.git', None, 'exploitation', "en", 3_589_856, 'MIT'),
    ('nuclei', 'https://github.com/projectdiscovery/nuclei.git', None, 'web', "en", 3_323_579, 'MIT'),
    ('sqlmap', 'https://github.com/sqlmapproject/sqlmap.git', None, 'web', "en", 2_676_680, 'GPL-2.0'),
    ('plaso', 'https://github.com/log2timeline/plaso.git', None, 'forensics', "en", 2_649_799, 'Apache-2.0'),
    ('write-ups-2017', 'https://github.com/ctfs/write-ups-2017.git', None, 'exploitation', "en", 2_515_037, 'unverified'),
    ('write-ups-2016', 'https://github.com/ctfs/write-ups-2016.git', None, 'exploitation', "en", 2_479_236, 'unverified'),
    ('volatility3', 'https://github.com/volatilityfoundation/volatility3.git', None, 'forensics', "en", 2_462_097, 'VSL-1.0'),
    ('sigma', 'https://github.com/SigmaHQ/sigma.git', None, 'forensics', "en", 2_145_802, 'DRL-1.1'),
    ('libewf', 'https://github.com/libyal/libewf.git', None, 'forensics', "en", 2_079_394, 'LGPL-3.0'),
    ('write-ups-2015', 'https://github.com/ctfs/write-ups-2015.git', None, 'exploitation', "en", 2_047_944, 'unverified'),
    ('write-ups-2014', 'https://github.com/ctfs/write-ups-2014.git', None, 'exploitation', "en", 1_983_306, 'unverified'),
    ('ctf-wiki', 'https://github.com/ctf-wiki/ctf-wiki.git', None, 'exploitation', "en", 1_712_766, 'CC-BY-SA'),
    ('rules', 'https://github.com/Yara-Rules/rules.git', None, 'malware', "en", 1_612_274, 'GPL-2.0'),
    ('mitmproxy', 'https://github.com/mitmproxy/mitmproxy.git', None, 'network', "en", 1_489_864, 'MIT'),
    ('commix', 'https://github.com/commixproject/commix.git', None, 'web', "en", 1_364_489, 'GPL-3.0'),
    ('capa', 'https://github.com/mandiant/capa.git', None, 'malware', "en", 1_214_684, 'Apache-2.0'),
    ('PayloadsAllTheThings', 'https://github.com/swisskyrepo/PayloadsAllTheThings.git', None, 'web', "en", 1_176_477, 'MIT'),
    ('Havoc', 'https://github.com/HavocFramework/Havoc.git', None, 'botnet', "en", 1_011_712, 'MIT'),
    ('tcpdump', 'https://github.com/the-tcpdump-group/tcpdump.git', None, 'network', "en", 953_233, 'BSD-3-Clause'),
    ('CTF-All-In-One', 'https://github.com/firmianay/CTF-All-In-One.git', None, 'exploitation', "en", 853_089, 'CC-BY-SA-4.0'),
    ('CheatSheetSeries', 'https://github.com/OWASP/CheatSheetSeries.git', None, 'web', "en", 829_030, 'CC-BY-SA-4.0'),
    ('aircrack-ng', 'https://github.com/aircrack-ng/aircrack-ng.git', None, 'network', "en", 754_749, 'GPL-2.0'),
    ('wstg', 'https://github.com/OWASP/wstg.git', None, 'web', "en", 600_777, 'CC-BY-SA'),
    ('thc-hydra', 'https://github.com/vanhauser-thc/thc-hydra.git', None, 'crypto', "en", 581_581, 'AGPL-3.0'),
    ('nightmare', 'https://github.com/guyinatuxedo/nightmare.git', None, 'exploitation', "en", 542_780, 'MIT'),
    ('masscan', 'https://github.com/robertdavidgraham/masscan.git', None, 'network', "en", 533_853, 'AGPL-3.0'),
    ('how2heap', 'https://github.com/shellphish/how2heap.git', None, 'exploitation', "en", 454_365, 'MIT'),
    ('caldera', 'https://github.com/mitre/caldera.git', None, 'botnet', "en", 413_229, 'Apache-2.0'),
    ('gef', 'https://github.com/hugsy/gef.git', None, 'exploitation', "en", 339_381, 'MIT'),
    ('flare-floss', 'https://github.com/mandiant/flare-floss.git', None, 'malware', "en", 281_214, 'Apache-2.0'),
    ('social-engineer-toolkit', 'https://github.com/trustedsec/social-engineer-toolkit.git', None, 'social', "en", 263_608, 'GPL-3.0'),
    ('RsaCtfTool', 'https://github.com/RsaCtfTool/RsaCtfTool.git', None, 'crypto', "en", 175_654, 'GPL-3.0'),
    ('gophish', 'https://github.com/gophish/gophish.git', None, 'social', "en", 165_392, 'MIT'),
    ('ffuf', 'https://github.com/ffuf/ffuf.git', None, 'web', "en", 120_414, 'Apache-2.0'),
    ('Mirai-Source-Code', 'https://github.com/jgamblin/Mirai-Source-Code.git', None, 'botnet', "en", 107_360, 'GPL-2.0'),
    ('crypto-attacks', 'https://github.com/jvdsn/crypto-attacks.git', None, 'crypto', "en", 96_325, 'MIT'),
    ('evilginx2', 'https://github.com/kgretzky/evilginx2.git', None, 'social', "en", 61_116, 'BSD-3-Clause'),
    ('hollows-hunter', 'https://github.com/hasherezade/hollows_hunter.git', None, 'malware', "en", 57_551, 'BSD-2-Clause'),
    ('MBE', 'https://github.com/RPISEC/MBE.git', None, 'exploitation', "en", 34_078, 'BSD-2-Clause'),
    ('frida', 'https://github.com/frida/frida.git', None, 'malware', "en", 8_245, 'wxWindows-3.1'),
]
# `Tabel E` hanya menyebut 6 repo; `HACKING_E6` = `--tier e6`.
HACKING_E6 = ("ghidra", "wazuh", "radare2", "nuclei-templates", "sliver", "volatility3")

# Skema keluaran = skema `curate_hacking_corpus.py`, sehingga
# `tokenize_hacking_corpus.py` bisa membacanya langsung.
HACKING_MIN_TOKENS = 16_384       # di bawah ini jatuh ke `p0`/`p1`
HACKING_MAX_TOKENS = 131_072      # batas `max_seq_len`
HACKING_TARGET_TOKENS = 65_536    # ideal `p4_long_64k`
MAX_FILE_CHARS = 120_000          # file lebih besar dipecah, bukan dibuang

# --- Jadwal jendela campuran (v3.2) -----------------------------------------
# Satu jendela `65.536` menaruh 70% dokumen di bucket `32K`-`64K`, sehingga
# hanya `p4`/`p5`/`p7` yang terisi sementara `p2`/`p3`/`p6` kosong dan `±290M`
# token dibuang (`drop_phase_full`). `tokenize_hacking_corpus.route_phase`
# menentukan fase dari PANJANG dokumen, jadi satu-satunya cara mengisi `p2`/
# `p3`/`p6` adalah mengeluarkan dokumen yang memang sepanjang itu.
#
# Porsi tiap kelas = jumlah anggaran fase yang dilayaninya, dibagi panjang
# jendela kelas itu (jadi porsinya dalam TOKEN, bukan jumlah dokumen).
WINDOW_CLASSES = (
    #  nama     panjang maks   fase yang dilayani
    #
    # `w4k`/`w8k` ditambahkan di v3.3 (keputusan `D1 = Opsi B`). Sebelumnya
    # `p0` (`9.200M` = 65% anggaran) dan `p1` (`1.290M`) TIDAK punya kelas
    # jendela sama sekali: satu-satunya jalur ke sana adalah
    # `tokenize_hacking_corpus.route_phase`, yang merutekan DOKUMEN ASLI
    # menurut panjangnya. Karena hasil harvest rata-rata `8.138` token/dokumen
    # (`HACKING_PLAN.md` §G.13.6), `p0` mentok di `0,00%` dan `p1` di `0,01%`
    # — `10,44B` dari `13,04B` kekurangan terkunci di fase tanpa mesin pengisi.
    #
    # Dengan dua kelas ini dokumen panjang DIPOTONG menjadi jendela `4K`/`8K`
    # dan tiap token masuk tepat satu jendela (jendela bergerak maju sepanjang
    # dokumen), jadi tidak ada token yang dihitung dua kali. Yang berubah:
    # `p0`/`p1` kini berarti "latih pada konteks 4K/8K", bukan "dokumen pendek".
    ("w4k",      4_096,     ("p0_base_4k",)),
    ("w8k",      8_192,     ("p1_mid_8k",)),
    ("w16k",    16_384,     ("p2_long_16k", "p6_anneal_16k")),
    ("w32k",    32_768,     ("p3_long_32k",)),
    ("w64k",    65_536,     ("p4_long_64k",)),
    ("w128k",  131_072,     ("p5_long_128k", "p7_anneal_128k")),
)
# Resolusi siklus HARUS naik dari `100` ke `1000` setelah `w4k`/`w8k` masuk.
# `w4k` menyumbang `88%` DOKUMEN karena jendelanya hanya `±3,4K` token, jadi
# dengan siklus `100` kelas `w64k` (`0,35` dok/siklus) dan `w128k`
# (`0,31` dok/siklus) terbulatkan ke `0` — `p4`/`p5`/`p7` mati, dan selftest
# `set(counts) == semua kelas` gagal. Resolusi `0,1%` memperbaiki keduanya.
SCHEDULE_CYCLE = 1000             # panjang siklus dokumen (resolusi 0,1%)
_WINDOW_MAX = {name: mx for name, mx, _ in WINDOW_CLASSES}
_WINDOW_PHASES = {name: ph for name, _, ph in WINDOW_CLASSES}
# Batas atas bucket di bawah kelas ini (`route_phase` memakai `<=`).
_PREV_MAX = {4_096: 2_048, 8_192: 4_096, 16_384: 8_192,
             32_768: 16_384, 65_536: 32_768, 131_072: 65_536}


def _class_params(name: str) -> dict:
    """Batas token satu kelas jendela, dijamin jatuh di fase yang dituju.

    `min` = satu token di atas plafon bucket sebelumnya, `max` = plafon bucket.
    `route_phase` memakai `<=`, jadi `min .. max` selalu memetakan ke fase yang
    sama. `piece` (1/6 jendela) membatasi satu potongan file: dengan potongan
    sekecil itu, buffer di bawah `min` tidak mungkin langsung melompati `max`,
    sehingga dokumen tidak pernah gagal masuk kelasnya sendiri.
    """
    mx = _WINDOW_MAX[name]
    prev = _PREV_MAX[mx]
    piece = max(2_048, mx // 6)
    if mx - piece <= prev + 1:
        # Kelas pendek (`w4k`): `mx // 6` = 2.048 terlalu besar dibanding ruang
        # `prev+1 .. mx` yang hanya 2.047 token, sehingga `target` jatuh di
        # bawah `min` dan invarian `min < target < max` gagal.
        piece = max(1, (mx - prev) // 3)
    return {"class": name, "min": prev + 1, "max": mx,
            "target": mx - piece, "piece": piece}


def _schedule_classes() -> list[str]:
    """Siklus nama kelas, proporsional terhadap `conv.PHASE_BUDGETS`."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import convert_hacking_raw_to_supported as conv
    budget = {n: b for n, _seq, b, _subs in conv.PHASE_BUDGETS}
    weights = [sum(budget[p] for p in ph) / _class_params(n)["target"]
               for n, _mx, ph in WINDOW_CLASSES]
    total = sum(weights)
    exact = [w * SCHEDULE_CYCLE / total for w in weights]
    counts = [int(x) for x in exact]
    # largest remainder (Hamilton) supaya jumlahnya tetap `SCHEDULE_CYCLE`
    order = sorted(range(len(counts)), key=lambda i: exact[i] - counts[i],
                   reverse=True)
    for i in order[: SCHEDULE_CYCLE - sum(counts)]:
        counts[i] += 1
    # sebar merata (Bresenham): jangan 70 dokumen `w16k` berurutan
    left = dict(enumerate(counts))
    cycle: list[str] = []
    while sum(left.values()):
        i = max(left, key=lambda k: left[k] / max(1, counts[k]))
        cycle.append(WINDOW_CLASSES[i][0])
        left[i] -= 1
    return cycle

_BPE_SINGLETON = None


def _bpe():
    """Tokenizer referensi (`vocab_10`) — satu-satunya yang benar untuk plan ini."""
    global _BPE_SINGLETON
    if _BPE_SINGLETON is None:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from bpe_reference import BPEReference
        _BPE_SINGLETON = BPEReference()
    return _BPE_SINGLETON


def _bucket(tok: int) -> str:
    """Sama dengan `convert_hacking_raw_to_supported.length_bucket`."""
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


def _collect_files(clone_dir: Path) -> list[Path]:
    """Seleksi file mode `code` (CODE_EXTS)."""
    files: list[Path] = []
    for r, dnames, fnames in os.walk(clone_dir):
        dnames[:] = [d for d in dnames if d not in SKIP_DIRS]
        for fn in fnames:
            if fn.endswith(SKIP_SUFFIXES):
                continue
            p = Path(r) / fn
            if p.suffix.lower() in CODE_EXTS:
                files.append(p)
    return files


def _hacking_files(clone_dir: Path) -> list[Path]:
    """Seleksi file mode `hacking`.

    Memakai aturan yang SAMA dengan `estimate_hacking_source_yield.py --measure`
    (`conv.ALL_CONVERTIBLE_EXTS` + skip list), supaya `tokens` hasil pack bisa
    dibandingkan langsung dengan `est_tokens` terukur. Kalau aturannya beda,
    faktor hasil/terukur jatuh ke ~0.4x dan selisihnya tidak bisa dijelaskan.
    """
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import convert_hacking_raw_to_supported as conv
    skip_dirs = {d.lower() for d in conv.SKIP_DIRS}
    files: list[Path] = []
    for r, dnames, fnames in os.walk(clone_dir):
        dnames[:] = [d for d in dnames if d.lower() not in skip_dirs
                     and d.lower() not in SKIP_DIRS]
        for fn in fnames:
            low, ext = fn.lower(), Path(fn).suffix.lower()
            if low in conv.SKIP_FILENAMES:
                continue
            if any(low.endswith(x) for x in conv.SKIP_FILENAME_PATTERNS):
                continue
            if ext not in conv.ALL_CONVERTIBLE_EXTS and not (
                    not ext and low in conv.EXTENSIONLESS_NAMES):
                continue
            p = Path(r) / fn
            try:
                if p.stat().st_size > conv.MAX_FILE_BYTES_TEXT:
                    continue
            except OSError:
                continue
            files.append(p)
    return files


def _bytes_per_token(files: list[Path], samples: int = 12) -> float:
    """Kalibrasi byte/token pada repo ini (kode != prosa, jadi tidak boleh ditebak)."""
    bpe = _bpe()
    step = max(1, len(files) // samples)
    tot_b = tot_t = 0
    for p in files[::step][:samples]:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if len(txt) < 200:
            continue
        tot_b += len(txt[:20_000].encode("utf-8"))
        tot_t += len(bpe.encode(txt[:20_000]))
    if tot_t == 0:
        return 3.2                      # cadangan konservatif untuk kode
    return max(1.2, min(8.0, tot_b / tot_t))


def _split_large(txt: str, limit: int) -> list[str]:
    """Pecah teks di batas baris; dipakai untuk file > `limit` karakter."""
    if len(txt) <= limit:
        return [txt]
    out: list[str] = []
    start = 0
    while start < len(txt):
        stop = start + limit
        if stop < len(txt):
            nl = txt.rfind("\n", start, stop)
            if nl > start + limit // 2:
                stop = nl + 1
        out.append(txt[start:stop])
        start = stop
    return out


def pack_hacking_repo(entry, out_fh, tmp_root: Path, *,
                      schedule: list[str] | None = None,
                      target_tokens: int = HACKING_TARGET_TOKENS,
                      min_tokens: int = HACKING_MIN_TOKENS,
                      max_tokens: int = HACKING_MAX_TOKENS,
                      log=print) -> dict:
    """Clone satu repo -> urutkan topologis -> keluar jendela `.jsonl` panjang.

    `schedule` = daftar kelas jendela (`_schedule_classes()`). Bila `None`,
    perilaku lama dipertahankan: satu jendela seragam `target_tokens`.
    """
    name, url, subs, sub, lang, est, lic = entry
    clone_dir = tmp_root / name
    stat = {"repo": name, "docs": 0, "tokens": 0, "files": 0,
            "skipped_short": 0, "truncated": 0, "est_tokens": est,
            "license": lic, "bpt": 0.0, "classes": {}}
    bpt = 3.2
    try:
        if subs:
            cmd = ["git", "clone", "--depth", "1", "--filter=blob:none",
                   "--sparse", url, str(clone_dir)]
        else:
            cmd = ["git", "clone", "--depth", "1", url, str(clone_dir)]
        rc = subprocess.run(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
        if rc.returncode != 0:
            log(f"  [WARN] clone gagal {name}: {rc.stderr.strip()[:160]}")
            stat["error"] = "clone gagal"
            return stat
        if subs:
            subprocess.run(["git", "-c", "safe.directory=*", "-C",
                            str(clone_dir), "sparse-checkout", "set", *subs],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        files = _hacking_files(clone_dir)
        if not files:
            stat["error"] = "tidak ada file teks"
            return stat
        stat["files"] = len(files)
        ordered = topo_sort_repo_files(clone_dir, files)
        bpt = _bytes_per_token(ordered)
        stat["bpt"] = round(bpt, 3)
        cycle = schedule or [None]
        cursor = 0

        def new_limits(cls) -> dict:
            if cls is None:
                mn, tg, mx, piece = (min_tokens, target_tokens,
                                     max_tokens, MAX_FILE_CHARS)
            else:
                p = _class_params(cls)
                mn, tg, mx = p["min"], p["target"], p["max"]
                piece = max(2_000, int(p["piece"] * bpt))
            return {"class": cls, "min": mn, "target": tg, "max": mx,
                    "piece": piece}

        lim = new_limits(cycle[0])

        header = (f"# === REPOSITORY (DEPENDENCY-ORDERED): {name} "
                  f"({len(ordered)} files) ===\n"
                  f"# Domain #13 `unknown` / {sub} — urutan: definisi inti -> konsumen\n")
        cont_header = f"# === REPOSITORY (DEPENDENCY-ORDERED, cont.): {name} ===\n"
        buf: list[str] = [header]
        buf_b = len(header.encode("utf-8"))
        buf_toks = 0
        used: list[str] = []

        def flush() -> int:
            """Tulis satu dokumen; kembalikan panjang tokennya."""
            nonlocal buf_toks
            if not used:
                return 0
            text = "".join(buf)
            cap, floor = lim["max"], lim["min"]
            toks = buf_toks
            # `buf_toks` = jumlah token tiap potongan, jadi ia >= jumlah token
            # teks gabungan (BPE bisa menggabung di batas potongan). Selisihnya
            # kecil, tetapi di dekat batas bucket harus dihitung tepat karena
            # `route_phase` memilih fase dari panjang itu.
            if toks > cap * 0.97 or toks < floor * 1.03:
                toks = len(_bpe().encode(text))
                if toks > cap:
                    cut = int(len(text) * cap / toks)
                    for _ in range(40):
                        text = (text[:cut] +
                                "\n// === TRUNCATED at window boundary ===\n")
                        toks = len(_bpe().encode(text))
                        if toks <= cap:
                            break
                        cut = max(1, int(cut * 0.985))
                    stat["truncated"] += 1
            cls = lim["class"] or "single"
            st = stat["classes"].setdefault(cls, {"docs": 0, "tokens": 0})
            st["docs"] += 1
            st["tokens"] += toks
            rec = {
                "id": hashlib.sha1(
                    f"{name}|{stat['docs']}|{used[0]}".encode()).hexdigest()[:16],
                "lang": lang,
                "lang_declared": lang,
                "subcabang": sub,
                "tokens": toks,
                "phase_bucket": _bucket(toks),
                "source": f"github:{name}",
                "license": lic,
                "repo": name,
                "repo_files": len(used),
                "window_class": cls,
                "text": text,
            }
            out_fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stat["docs"] += 1
            stat["tokens"] += toks
            buf_toks = 0
            return toks

        def emit(chunk: str, label: str) -> None:
            """Masukkan satu potongan; tutup jendela bila penuh.

            Urutannya penting. Potongan yang tidak muat TIDAK boleh memaksa
            jendela yang masih di bawah `min` ditutup (itu menghasilkan dokumen
            `p0`/`p1` yang membuang satu slot fase). Kalau jendela masih pendek
            dan potongan juga lebih besar dari `max`, potongannya yang dipecah.
            """
            nonlocal buf, buf_b, buf_toks, used, cursor, lim
            while chunk:
                piece = f"\n// === FILE: {label} ===\n{chunk}\n"
                pt = len(_bpe().encode(piece))
                if (used and buf_toks >= lim["min"]
                        and pt > lim["target"] - buf_toks):
                    done = flush()
                    buf = [cont_header]
                    buf_b = len(cont_header.encode("utf-8"))
                    used = []
                    if done >= lim["min"]:
                        # jendela terisi penuh: kelas berikutnya
                        cursor += 1
                        lim = new_limits(cycle[cursor % len(cycle)])
                    continue
                if pt > lim["max"] - buf_toks:
                    # Potongan ini tidak muat di jendela yang sedang berjalan
                    # (termasuk jendela kosong): pecah di batas baris. Kalau
                    # dibiarkan, `flush()` terpaksa memotong di `cap`.
                    # `stop` WAJIB lebih kecil dari `len(chunk)`, kalau tidak
                    # pemecahan tidak maju dan rekursi tak berujung (ini yang
                    # membuat pack mati di file satu-baris).
                    limit = max(2_000, int(lim["piece"]))
                    if len(chunk) <= limit:
                        limit = len(chunk) // 2
                    stop = max(1, min(len(chunk) - 1, limit))
                    nl = chunk.rfind("\n", 0, stop)
                    if nl > stop // 2:
                        stop = nl + 1
                    stop = max(1, min(stop, len(chunk) - 1))
                    emit(chunk[:stop], label)
                    chunk = chunk[stop:]
                    label = f"{label} (cont)"
                    continue
                buf.append(piece)
                buf_b += len(piece.encode("utf-8"))
                buf_toks += pt
                used.append(label)
                return

        def emit_text(txt: str, rel: str) -> None:
            """Pecah file mengikuti batas kelas yang AKTIF saat potongan ditulis.

            Dulu pemecahan dilakukan sekali di awal dengan `lim` saat file
            dibaca; kalau kelas berganti di tengah file, potongan sepanjang
            kelas lama (mis. `w128k` = 40K karakter) masuk ke kelas `w16k` dan
            terpaksa dipotong di `cap`. Sekarang tiap potongan mengikuti kelas
            yang sedang berjalan, jadi pemotongan paksa hilang.
            """
            pos, idx = 0, 0
            while pos < len(txt):
                limit = max(2_000, int(lim["piece"]))
                stop = min(len(txt), pos + limit)
                if stop < len(txt):
                    nl = txt.rfind("\n", pos, stop)
                    if nl > pos + limit // 2:
                        stop = nl + 1
                chunk = txt[pos:stop]
                whole = pos == 0 and stop >= len(txt)
                pos = stop
                idx += 1
                emit(chunk, rel if whole else f"{rel} (part {idx})")

        for p in ordered:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore").replace(
                    "\r\n", "\n").strip()
            except Exception:
                continue
            if len(txt) < 80 or "\x00" in txt:
                stat["skipped_short"] += 1
                continue
            emit_text(txt, p.relative_to(clone_dir).as_posix())

        if used:
            flush()
    finally:
        shutil.rmtree(clone_dir, ignore_errors=True)

    mix = " ".join(f"{k}={v['docs']}" for k, v in sorted(stat["classes"].items()))
    log(f"  [TOPO] {name:14s} {stat['docs']:4d} dok {stat['tokens']/1e6:7.2f}M tok "
        f"({stat['files']:5d} file, terukur {est/1e6:6.2f}M, "
        f"{stat['bpt']:.2f} b/tok) [{mix}]")
    return stat


def topo_sort_repo_files(root: Path, files: list[Path]) -> list[Path]:
    """Order files inside ONE repository using Kahn's topological sort on real imports/includes."""
    rels = [f.relative_to(root).as_posix() for f in files]
    stem_to_idxs: dict[str, list[int]] = collections.defaultdict(list)
    for idx, f in enumerate(files):
        stem_to_idxs[f.stem.lower()].append(idx)

    adj: dict[int, set[int]] = collections.defaultdict(set)
    indeg = [0] * len(files)

    for idx, f in enumerate(files):
        try:
            head = f.read_text(encoding="utf-8", errors="ignore")[:4096]
        except Exception:
            continue
        deps: set[int] = set()
        for rx in RE_IMPORTS:
            for m in rx.findall(head):
                token = re.split(r"[/::.\-]", m)[-1].lower()
                if token in stem_to_idxs:
                    for dep_idx in stem_to_idxs[token]:
                        if dep_idx != idx:
                            deps.add(dep_idx)
        for dep_idx in deps:
            if idx not in adj[dep_idx]:
                adj[dep_idx].add(idx)
                indeg[idx] += 1

    # Priority queue (alphabetical tie-breaker; manifest/README/lib/mod files first)
    def priority(i: int) -> tuple[int, str]:
        name = files[i].name.lower()
        rank = 0 if name in ("readme.md", "cargo.toml", "pubspec.yaml", "package.swift", "build.gradle.kts", "lib.rs", "mod.rs", "__init__.py") else 1
        return (rank, rels[i])

    ready = sorted([i for i in range(len(files)) if indeg[i] == 0], key=priority)
    order: list[int] = []
    visited = [False] * len(files)

    while ready:
        cur = ready.pop(0)
        if visited[cur]:
            continue
        visited[cur] = True
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
        ready.sort(key=priority)

    # Append any remaining cycle nodes in deterministic path order
    for i in sorted([i for i in range(len(files)) if not visited[i]], key=priority):
        order.append(i)
    return [files[i] for i in order]


def pack_single_repo(name: str, url: str, subdirs: list[str], out_fh, tmp_root: Path, target_bytes: int = 380_000, min_bytes: int = 120_000) -> tuple[int, int]:
    clone_dir = tmp_root / name
    written = docs = 0
    try:
        cmd = ["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", url, str(clone_dir)]
        rc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if rc.returncode != 0:
            print(f"  [WARN] clone failed {name}: {rc.stderr.strip()[:120]}", flush=True)
            return 0, 0
        subprocess.run(["git", "-c", "safe.directory=*", "-C", str(clone_dir), "sparse-checkout", "set", *subdirs],
                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        files: list[Path] = []
        for r, dnames, fnames in os.walk(clone_dir):
            dnames[:] = [d for d in dnames if d not in SKIP_DIRS]
            for fn in fnames:
                if fn.endswith(SKIP_SUFFIXES):
                    continue
                p = Path(r) / fn
                if p.suffix.lower() in CODE_EXTS:
                    files.append(p)
        if not files:
            return 0, 0

        ordered = topo_sort_repo_files(clone_dir, files)
        tree_preview = "\n".join(f"  - {p.relative_to(clone_dir).as_posix()}" for p in ordered[:120])
        header = f"# === REPOSITORY (DEPENDENCY-ORDERED): {name} ({len(ordered)} files) ===\n# File order (core definitions -> consumers):\n{tree_preview}\n"

        cur_parts = [header]
        cur_bytes = len(header.encode("utf-8"))
        for p in ordered:
            try:
                txt = p.read_text(encoding="utf-8", errors="ignore").replace("\r\n", "\n").strip()
            except Exception:
                continue
            if len(txt) < 80 or len(txt) > 150_000 or "\x00" in txt:
                continue
            rel = p.relative_to(clone_dir).as_posix()
            piece = f"\n// === FILE: {rel} ===\n{txt}\n"
            pb = len(piece.encode("utf-8"))
            if cur_bytes + pb > target_bytes and cur_bytes >= min_bytes:
                full = "".join(cur_parts) + DOC_SEP
                out_fh.write(full)
                written += len(full.encode("utf-8"))
                docs += 1
                cur_parts = [f"# === REPOSITORY (DEPENDENCY-ORDERED, cont.): {name} ===\n"]
                cur_bytes = len(cur_parts[0].encode("utf-8"))
            cur_parts.append(piece)
            cur_bytes += pb

        if cur_bytes >= min_bytes:
            full = "".join(cur_parts) + DOC_SEP
            out_fh.write(full)
            written += len(full.encode("utf-8"))
            docs += 1
    finally:
        shutil.rmtree(clone_dir, ignore_errors=True)
    print(f"  [REPO-TOPO] {name:18s} -> {written/MB:5.2f} MiB ({docs:3d} x 64K-128K dependency-ordered docs)", flush=True)
    return written, docs


def cmd_hacking(args) -> int:
    """Mode Domain #13: kemas repo ofensif/DFIR menjadi `.jsonl` fase panjang."""
    only = set(args.only.split(",")) if args.only else None
    entries = [e for e in REGISTRY_HACKING
               if (only is None or e[0] in only)
               and (args.tier != "e6" or e[0] in HACKING_E6)]
    if not entries:
        print(f"tidak ada repo cocok (--only={args.only}, --tier={args.tier})")
        return 1

    out_dir = args.out_dir or (Path(__file__).resolve().parent.parent
                               / "data" / "hacking_v3_fetch" / "repos_topo")
    out_p = out_dir / "repos_topo_128k.jsonl"
    total_est = sum(e[5] for e in entries)
    schedule = _schedule_classes() if args.schedule == "proportional" else None
    print(f"=== Domain #13 topo pack: {len(entries)} repo -> {out_p}")
    if schedule:
        counts = collections.Counter(schedule)
        share = {k: _class_params(k)["target"] * counts[k] for k in counts}
        tot = sum(share.values())
        print(f"    est terukur {total_est/1e6:.2f}M token | jadwal campuran "
              f"({len(schedule)} dok/siklus)")
        for name, _mx, phases in WINDOW_CLASSES:
            p = _class_params(name)
            print(f"      {name:6s} {counts[name]:4d}/{SCHEDULE_CYCLE} dok "
                  f"({100*share[name]/tot:5.1f}% token) | "
                  f"panjang {p['min']:,}-{p['max']:,} -> {'/'.join(phases)}")
    else:
        print(f"    est terukur {total_est/1e6:.2f}M token | jendela target "
              f"{args.window:,} tok | min {args.min_tokens:,} | max {args.max_tokens:,}")

    if args.dry_run:
        for e in entries:
            print(f"  - {e[0]:14s} {e[3]:13s} {e[4]} est {e[5]/1e6:7.2f}M  {e[6]:12s} {e[1]}")
        return 0

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(tempfile.mkdtemp(prefix="topo_hacking_"))
    t0 = time.time()
    stats = []
    try:
        with out_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
            for e in entries:
                stats.append(pack_hacking_repo(
                    e, fh, tmp_root,
                    schedule=schedule,
                    target_tokens=args.window,
                    min_tokens=args.min_tokens,
                    max_tokens=args.max_tokens))
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)

    docs = sum(s["docs"] for s in stats)
    toks = sum(s["tokens"] for s in stats)
    trunc = sum(s["truncated"] for s in stats)
    print(f"\n{'repo':13s} {'dok':>6s} {'token':>12s} {'terukur':>10s} {'faktor':>7s}")
    for s in stats:
        if s.get("error"):
            print(f"{s['repo']:13s} GAGAL: {s['error']}")
            continue
        f = s["tokens"] / s["est_tokens"] if s["est_tokens"] else 0
        print(f"{s['repo']:13s} {s['docs']:6d} {s['tokens']:12,} "
              f"{s['est_tokens']:10,} {f:6.2f}x")
    print(f"{'TOTAL':13s} {docs:6d} {toks:12,} {total_est:10,} "
          f"{toks/max(total_est,1):6.2f}x")
    print(f"\n{docs} dokumen, {toks/1e6:.2f}M token, {trunc} dipotong, "
          f"{time.time()-t0:.0f}s -> {out_p}")

    # distribusi fase: inti dari latihan ini
    buckets = collections.Counter()
    by_class: dict[str, dict] = {}
    with out_p.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            buckets[r["phase_bucket"]] += 1
            c = r.get("window_class") or "single"
            b = by_class.setdefault(c, {"docs": 0, "tokens": 0})
            b["docs"] += 1
            b["tokens"] += r["tokens"]
    print("\ndistribusi bucket panjang (jumlah dokumen):")
    for b in sorted(buckets):
        print(f"  {b:12s} {buckets[b]:5d}")
    if by_class:
        print(f"\n{'kelas':7s} {'dok':>6s} {'token':>14s} {'panjang':>12s} fase")
        for name, _mx, phases in WINDOW_CLASSES:
            b = by_class.get(name)
            if not b:
                continue
            p = _class_params(name)
            print(f"{name:7s} {b['docs']:6d} {b['tokens']:14,} "
                  f"{p['min']:>5,}-{p['max']:<6,} {'/'.join(phases)}")
    long_docs = sum(v for k, v in buckets.items()
                    if k in ("2_8k_16k", "3_16k_32k", "4_32k_64k", "5_64k_128k"))
    print(f"\ndokumen >= 8K token: {long_docs} "
          f"(ini yang mengisi `p2`-`p7`; sebelumnya `0`)")
    return 0


def selftest_hacking() -> int:
    ok = total = 0

    def chk(c: bool, m: str) -> None:
        nonlocal ok, total
        total += 1
        ok += bool(c)
        print(f"  {'PASS' if c else 'FAIL'}  {m}")

    import io
    tmp = Path(tempfile.mkdtemp(prefix="topo_selftest_"))
    repo = tmp / "src_repo"
    try:
        repo.mkdir()
        # b.py = definisi inti, a.py = konsumen -> topo sort harus b dulu
        (repo / "b.py").write_text(
            "class Core:\n    def exploit(self):\n        return \"shellcode\"\n"
            + "\n".join(f"def helper_{i}(x):\n    return x + {i}\n" for i in range(400)),
            encoding="utf-8")
        (repo / "a.py").write_text(
            "from b import Core\n\n" + "\n".join(
                f"def use_{i}(c):\n    return c.exploit()\n" for i in range(400)),
            encoding="utf-8")
        (repo / "README.md").write_text("# repo\n" + "teks\n" * 200, encoding="utf-8")
        subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.email", "t@t"], cwd=repo, check=True)
        subprocess.run(["git", "config", "user.name", "t"], cwd=repo, check=True)
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "x"], cwd=repo, check=True)

        entry = ("selftest_repo", f"file://{repo}", None, "exploitation", "en", 0, "MIT")
        buf = io.StringIO()
        stat = pack_hacking_repo(entry, buf, tmp, target_tokens=900,
                                 min_tokens=200, max_tokens=131_072,
                                 log=lambda *a, **k: None)
        lines = [json.loads(l) for l in buf.getvalue().splitlines() if l.strip()]
        chk(stat["docs"] >= 1, f"menghasilkan >=1 dokumen ({stat['docs']})")
        chk(all("subcabang" in r and "tokens" in r and "text" in r for r in lines),
            "skema cocok dengan curate (subcabang/tokens/text)")
        chk(all(r["subcabang"] == "exploitation" for r in lines), "sub-cabang benar")
        chk(all(r["tokens"] > 0 for r in lines), "tokens > 0")
        chk(all(_bucket(r["tokens"]) == r["phase_bucket"] for r in lines),
            "phase_bucket konsisten dengan panjang")
        joined = "".join(r["text"] for r in lines)
        chk(joined.index("FILE: b.py") < joined.index("FILE: a.py"),
            "topo sort: b.py (inti) mendahului a.py (konsumen)")
        chk(joined.index("README.md") < joined.index("FILE: a.py"),
            "README (rank 0) didahulukan")
        big = ("x " * 400_000)
        chk(len(_bpe().encode(big[:20_000])) > 0, "tokenizer referensi aktif")

        # --- jadwal jendela campuran -------------------------------------
        cycle = _schedule_classes()
        counts = collections.Counter(cycle)
        chk(len(cycle) == SCHEDULE_CYCLE and
            set(counts) == {n for n, _m, _p in WINDOW_CLASSES},
            f"siklus {len(cycle)} dokumen memuat keenam kelas")
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import convert_hacking_raw_to_supported as conv
        import tokenize_hacking_corpus as tok
        budget = {n: b for n, _s, b, _x in conv.PHASE_BUDGETS}
        exp = {n: sum(budget[p] for p in ph) for n, _m, ph in WINDOW_CLASSES}
        got = {n: _class_params(n)["target"] * counts[n] for n in counts}
        worst = max(abs(got[n] / sum(got.values()) -
                        exp[n] / sum(exp.values())) for n in got)
        chk(worst <= 0.03,
            f"porsi token tiap kelas <=3% dari porsi anggaran fase "
            f"(simpang {worst:.1%})")
        bad = []
        for n, _m, phases in WINDOW_CLASSES:
            p = _class_params(n)
            for probe in (p["min"], p["target"], p["max"]):
                if tok.route_phase(probe, "malware") != phases[0]:
                    bad.append((n, probe, "malware",
                                tok.route_phase(probe, "malware")))
                if tok.route_phase(probe, "forensics") not in phases:
                    bad.append((n, probe, "forensics",
                                tok.route_phase(probe, "forensics")))
        chk(not bad, f"min/target/max tiap kelas jatuh di fase yang dituju "
                     f"({bad[:2]})")
        chk(all(_class_params(n)["min"] < _class_params(n)["target"]
                < _class_params(n)["max"] for n, _m, _p in WINDOW_CLASSES),
            "urutan min < target < max tiap kelas")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"\n{ok}/{total} selftest lulus")
    return 0 if ok == total else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Topological dependency-ordered 64K-128K single-repo documents.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Mode `code` (default) untuk korpus code_docs; "
               "`--registry hacking` untuk Domain #13 `unknown`.")
    ap.add_argument("--registry", choices=("code", "hacking"), default="code")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="default: D:\\... untuk mode code, data/hacking_v3_fetch/repos_topo untuk hacking")
    ap.add_argument("--dry_run", "--dry-run", action="store_true", dest="dry_run")
    # khusus mode hacking
    ap.add_argument("--tier", choices=("e6", "all"), default="all",
                    help="e6 = 6 repo yang disebut Tabel E")
    ap.add_argument("--only", default=None, help="daftar nama repo, dipisah koma")
    ap.add_argument("--window", type=int, default=HACKING_TARGET_TOKENS,
                    help="target token per dokumen (hanya --schedule single)")
    ap.add_argument("--schedule", choices=("proportional", "single"),
                    default="proportional",
                    help="proportional = jadwal jendela campuran 16K/32K/64K/128K "
                         "sesuai anggaran fase (default); single = satu jendela "
                         "`--window` seperti v3.1")
    ap.add_argument("--min_tokens", type=int, default=HACKING_MIN_TOKENS)
    ap.add_argument("--max_tokens", type=int, default=HACKING_MAX_TOKENS)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        return selftest_hacking()
    if args.registry == "hacking":
        return cmd_hacking(args)

    if args.out_dir is None:
        args.out_dir = Path(r"D:\transformer_175b_data\corpus_128k_natural")

    if args.dry_run:
        print(f"=== DRY RUN: {len(REPOS)} topological repos -> {args.out_dir / 'code' / 'repos_topo_128k.txt'} ===")
        for name, url, subs in REPOS:
            print(f"  - {name:18s}: {url} ({subs})")
        return 0

    t0 = time.time()
    out_p = args.out_dir / "code" / "repos_topo_128k.txt"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_parent = Path(r"D:\transformer_175b_data\.tmp")
    tmp_root = Path(tempfile.mkdtemp(
        prefix="topo128k_", dir=str(tmp_parent) if tmp_parent.is_dir() else None))
    tot_b = tot_d = 0
    try:
        print(f"=== Building Dependency-Ordered Single-Repo 64K-128K Code -> {out_p} ===", flush=True)
        with out_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
            for name, url, subs in REPOS:
                b, d = pack_single_repo(name, url, subs, fh, tmp_root)
                tot_b += b
                tot_d += d
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"\n=== REPO TOPO PACK COMPLETE in {time.time() - t0:.1f}s: {tot_b/MB:.2f} MiB ({tot_d:,} docs) ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
