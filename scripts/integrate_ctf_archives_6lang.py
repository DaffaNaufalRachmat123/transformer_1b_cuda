#!/usr/bin/env python3
r"""
integrate_ctf_archives_6lang.py — Smart Zero-Binary Partial-Clone Extractor &
6-Language CyberLab-6L Integrator for sajjadium/ctf-archives.

Key Engineering Features:
  1. Removes the broken 20.4 GB partial packfile at D:\korpus_bahasa\kerja\ctf-archives
     (immediately reclaiming ~20.4 GB on Disk D:!).
  2. Performs a zero-binary partial clone (--depth 1 --filter=blob:none --no-checkout),
     reads `git ls-tree -r -l HEAD` BEFORE downloading any blobs, filters ONLY text/code
     files (120 B .. 120 KB, zero .zip/.bin/.pcap/.elf/.tar.gz!), and checks out via
     `git checkout HEAD --pathspec-from-file=-` in clean batches.
  3. Integrates into D:\transformer_175b_data\fresh_2026_corpus\cybersec_ctf_6lang\
     with 90/5/5 per-CTF-event holdout isolated to
     D:\transformer_175b_data\cyberlab_6l\ctf_archives_holdout\:
       - code/ctf_archives_code.txt (V4 syntax-checked solver & challenge code)
       - {lang}/ctf_archives_prose_{lg}.txt (native CTF writeups/READMEs, LID-pure)
       - {lang}/ctf_archives_6lang_{lg}.txt (6-language localized CTF challenge taxonomy Q&As)
       - mixed/ctf_archives_parallel_6lang.txt (<|translate|> 6-lang bridges)
  4. Full V4 structural hygiene + cross-corpus dedup against existing fresh_2026_corpus.
  5. Auto-cleans temp clone dir so Disk D: remains ~40 GB free!
"""

from __future__ import annotations

import collections
import concurrent.futures
import hashlib
import html
import json
import os
import random
import re
import shutil
import stat
import subprocess
import sys
import time
import unicodedata
import urllib.parse
import urllib.request
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, r"D:\transformer_175b_data\.tmp")
import clean_dedup_corpus_180b as c180
import deep_scan_full_exhaustive as ds
import integrate_korpus_bahasa_into_180b as ikb
import audit_v4_exhaustive as av4

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

REPO_URL = "https://github.com/sajjadium/ctf-archives.git"
LANGS_ORDER = ("en", "ja", "id", "ko", "zh", "ar")
LANG_TO_BUCKET = ikb.LANG_TO_BUCKET

TEXT_EXTS = {".md", ".txt", ".rst"}
CODE_EXTS = {
    ".py", ".c", ".h", ".cpp", ".cc", ".hpp", ".js", ".ts", ".rs", ".go",
    ".sol", ".rb", ".sh", ".java", ".php", ".asm", ".sql", ".sage",
}
EXT_TO_PROG = {
    ".py": "python", ".c": "c", ".h": "c", ".cpp": "cpp", ".cc": "cpp", ".hpp": "cpp",
    ".js": "javascript", ".ts": "typescript", ".rs": "rust", ".go": "go",
    ".sol": "solidity", ".rb": "ruby", ".sh": "bash", ".java": "java",
    ".php": "php", ".asm": "asm", ".sql": "sql", ".sage": "python",
}

SKIP_PATH_FRAG = re.compile(
    r"(?:^|/)(?:node_modules|vendor|dist|build|__pycache__|\.git|static/js|assets|images|fonts|wordlists?|rockyou|"
    r"package-lock\.json$|yarn\.lock$|pnpm-lock\.yaml$|poetry\.lock$|cargo\.lock$|flag\.txt$|\.min\.(?:js|css)$)",
    re.I,
)

# 6-language CTF Category translations (for rich, natural, 100% pure 6-lang Q&As)
CAT_LOC = {
    "web": {
        "en": "Web Security",
        "ja": "Webセキュリティ（Web）",
        "id": "Keamanan Web (Web)",
        "ko": "웹 보안(Web)",
        "zh": "Web 安全（Web）",
        "ar": "أمن الويب (Web)",
    },
    "pwn": {
        "en": "Binary Exploitation / Pwn",
        "ja": "バイナリ解析・メモリ安全性（Pwn）",
        "id": "Eksploitasi Biner & Keamanan Memori (Pwn)",
        "ko": "바이너리 분석 및 메모리 보안(Pwn)",
        "zh": "二进制与内存安全（Pwn）",
        "ar": "أمن البرامج الثنائية والذاكرة (Pwn)",
    },
    "crypto": {
        "en": "Cryptography",
        "ja": "暗号理論・暗号解析（Crypto）",
        "id": "Kriptografi & Analisis Sandi (Crypto)",
        "ko": "암호학 및 암호 분석(Crypto)",
        "zh": "密码学与密码分析（Crypto）",
        "ar": "التشفير وتحليل الخوارزميات (Crypto)",
    },
    "rev": {
        "en": "Reverse Engineering",
        "ja": "リバースエンジニアリング（Rev）",
        "id": "Rekayasa Balik / Reverse Engineering (Rev)",
        "ko": "리버스 엔지니어링(Rev)",
        "zh": "逆向工程与程序分析（Rev）",
        "ar": "الهندسة العكسية وتحليل البرامج (Rev)",
    },
    "forensics": {
        "en": "Digital Forensics",
        "ja": "デジタルフォレンジック（Forensics）",
        "id": "Forensik Digital & Investigasi Artefak (Forensics)",
        "ko": "디지털 포렌식(Forensics)",
        "zh": "数字取证与日志分析（Forensics）",
        "ar": "التحقيق الجنائي الرقمي (Forensics)",
    },
    "blockchain": {
        "en": "Blockchain & Smart Contract Security",
        "ja": "ブロックチェーン・スマートコントラクト監査（Blockchain）",
        "id": "Keamanan Blockchain & Kontrak Pintar (Blockchain)",
        "ko": "블록체인 및 스마트 컨트랙트 보안(Blockchain)",
        "zh": "区块链与智能合约安全（Blockchain）",
        "ar": "أمن البلوكشين والعقود الذكية (Blockchain)",
    },
    "mobile": {
        "en": "Mobile Application Security",
        "ja": "モバイルアプリセキュリティ（Mobile）",
        "id": "Keamanan Aplikasi Seluler (Mobile)",
        "ko": "모바일 앱 보안(Mobile)",
        "zh": "移动应用安全（Mobile）",
        "ar": "أمن تطبيقات الهواتف المحمولة (Mobile)",
    },
    "misc": {
        "en": "General Security & Systems Misc",
        "ja": "総合セキュリティ・システム課題（Misc）",
        "id": "Keamanan Umum & Sistem (Misc)",
        "ko": "종합 보안 및 시스템 분석(Misc)",
        "zh": "综合安全与系统分析（Misc）",
        "ar": "الأمن العام وتحليل الأنظمة (Misc)",
    },
}

CTF_HDR = {
    "english": "CTF Archive Technical Reference",
    "japanese": "CTF アーカイブ技術リファレンス",
    "indonesian": "Referensi Teknis Arsip CTF",
    "korean": "CTF 아카이브 기술 레퍼런스",
    "chinese": "CTF 安全竞赛技术参考",
    "arabic": "مرجع تقني لأرشيف تحديات CTF",
}


def norm_category(raw: str) -> str:
    s = raw.lower().strip()
    if any(k in s for k in ("web", "http", "xss", "sql")):
        return "web"
    if any(k in s for k in ("pwn", "exploit", "binary", "kernel", "rop")):
        return "pwn"
    if any(k in s for k in ("crypt", "rsa", "aes", "math", "cipher")):
        return "crypto"
    if any(k in s for k in ("rev", "reverse", "reversing", "malware")):
        return "rev"
    if any(k in s for k in ("forens", "pcap", "mem", "stego", "dfir", "log")):
        return "forensics"
    if any(k in s for k in ("block", "chain", "web3", "eth", "sol", "defi", "smart")):
        return "blockchain"
    if any(k in s for k in ("mob", "android", "ios", "apk")):
        return "mobile"
    return "misc"


def render_ctf_qa(item: dict, lang: str) -> tuple[str, str]:
    ev = item["event"]
    yr = item["year"]
    cat_key = item["cat_key"]
    cat_name = CAT_LOC[cat_key][lang]
    ch = item["challenge"]
    desc = item["desc"]
    stacks = item["stacks"] or "general"

    if lang == "en":
        q = f"What security domain and technical challenge scenario are documented in `{ev} ({yr})` — `{ch}`?"
        a = f"`{ch}` from {ev} ({yr}) belongs to the {cat_name} category (primary artifacts/stack: {stacks}). Technical challenge overview: {desc}"
    elif lang == "ja":
        q = f"CTF イベント「{ev}（{yr}年）」の課題「{ch}」はどのセキュリティ分野に属し、どのような技術的シナリオを扱っていますか？"
        a = f"「{ch}」は {ev}（{yr}年）で出題された {cat_name} 分野の技術課題であり、関連する技術構成・ファイル種別は {stacks} です。セキュリティ学習・解析演習としての概要は次の通りです: {desc}"
    elif lang == "id":
        q = f"Domain keamanan dan skenario teknis apa yang dibahas pada tantangan `{ch}` dari kompetisi `{ev}` tahun {yr}?"
        a = f"Tantangan `{ch}` pada ajang {ev} ({yr}) termasuk dalam kategori {cat_name} dengan artefak dan teknologi utama berupa {stacks}. Masalah keamanan ini digunakan untuk melatih analisis kerentanan, audit kode, dan pemecahan masalah teknis. Ringkasan deskripsi tantangan tersebut adalah: {desc}"
    elif lang == "ko":
        q = f"보안 대회 `{ev}`({yr}년)의 `{ch}` 문제는 어느 보안 분야에 속하며 어떤 기술적 시나리오를 다루고 있나요?"
        a = f"`{ch}` 과제는 {ev}({yr}년)에서 출제된 {cat_name} 분야의 보안 분석 문제로, 주요 기술 스택 및 관련 파일은 {stacks}입니다. 취약점 이해와 보안 역량 강화를 위한 과제 개요는 다음과 같습니다: {desc}"
    elif lang == "zh":
        q = f"安全竞赛 `{ev}`（{yr}年）中的题目 `{ch}` 属于哪个安全领域，具体涉及什么技术场景？"
        a = f"题目 `{ch}` 出自 {ev}（{yr}年）安全竞赛，归类于{cat_name}方向，涉及的主要技术栈与文件类型为 {stacks}。该案例用于训练安全分析、代码审计与漏洞原理排查能力。题目的技术背景说明如下：{desc}"
    else:  # ar
        q = f"إلى أي مجال أمني ينتمي التحدي `{ch}` من مسابقة `{ev}` ({yr})، وما السيناريو التقني الذي يتناوله؟"
        a = f"ينتمي التحدي `{ch}` من مسابقة {ev} ({yr}) إلى فئة {cat_name}، وتعتمد ملفاته التقنية الأساسية على {stacks}. يُستخدم هذا التمرين الأمني لتطوير مهارات التحليل الأمني ومراجعة الشيفرات وفهم نقاط الضعف. ويوضح ملخص التحدي ما يلي: {desc}"
    return q, a


def hapus_dir_safe(p: Path) -> None:
    if not p.exists():
        return
    def _onexc(func, path, _exc):
        try:
            os.chmod(path, stat.S_IWRITE)
            func(path)
        except OSError:
            pass
    shutil.rmtree(p, onexc=_onexc)


def run_git(cmd: list[str], cwd: Path | None = None, input_text: str | None = None, timeout: int = 600) -> str:
    res = subprocess.run(
        ["git", "-c", "safe.directory=*", "-c", "core.longpaths=true"] + cmd,
        cwd=cwd,
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    if res.returncode != 0:
        err = res.stderr.strip().splitlines()
        raise RuntimeError(err[-1][:220] if err else f"git exit {res.returncode}")
    return res.stdout


def main() -> int:
    t0 = time.time()
    broken_dir = Path(r"D:\korpus_bahasa\kerja\ctf-archives")
    tmp_clone = Path(r"D:\korpus_bahasa\kerja\ctf-archives-slim")
    fresh_root = Path(r"D:\transformer_175b_data\fresh_2026_corpus")
    out_root = fresh_root / "cybersec_ctf_6lang"
    holdout_dir = Path(r"D:\transformer_175b_data\cyberlab_6l\ctf_archives_holdout")

    print("=== FASE 2: ZERO-BINARY PARTIAL CLONE & 6-LANGUAGE INTEGRATION OF CTF-ARCHIVES ===", flush=True)

    # 1. Remove the broken 20.4 GB partial packfile first to reclaim Disk D: space!
    if broken_dir.exists():
        print(f"  [CLEANUP] Removing broken 20.4 GB incomplete pack dir: {broken_dir} ...", flush=True)
        hapus_dir_safe(broken_dir)
        print(f"  [CLEANUP] Reclaimed space! Disk D free: {shutil.disk_usage('D:\\').free / (1024**3):.2f} GB", flush=True)

    if tmp_clone.exists():
        hapus_dir_safe(tmp_clone)
    tmp_clone.parent.mkdir(parents=True, exist_ok=True)

    if out_root.exists():
        hapus_dir_safe(out_root)
    if holdout_dir.exists():
        hapus_dir_safe(holdout_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    holdout_dir.mkdir(parents=True, exist_ok=True)

    # Seed cross-corpus dedup from existing fresh_2026_corpus
    seen_doc_hashes, seen_para_hashes, _ = ikb.seed_existing_dedup(fresh_root, out_root)

    # 2. Zero-binary partial clone (--filter=blob:none --no-checkout -> only tree metadata ~15 MB!)
    print("  [CLONE] Partial cloning tree metadata only (--filter=blob:none --no-checkout)...", flush=True)
    run_git(["clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--single-branch", REPO_URL, str(tmp_clone)], timeout=300)

    # 3. Inspect full tree paths WITHOUT `-l` (CRITICAL: `-l` triggers promisor blob downloads!)
    print("  [TREE] Listing full file tree paths (0 blobs downloaded)...", flush=True)
    tree_out = run_git(["-C", str(tmp_clone), "ls-tree", "-r", "HEAD"], timeout=120)

    md_candidates: list[str] = []
    code_candidates: list[str] = []
    ch_stacks: dict[str, set[str]] = collections.defaultdict(set)
    re_win_bad = re.compile(
        r'[:?*"<>|\\\x00-\x1f]|[. ]/|/[. ]|[. ]$|(?:^|/)(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\.|/|$)',
        re.I,
    )

    for line in tree_out.splitlines():
        # Format without -l: "<mode> <type> <sha>\t<path>"
        if "\t" not in line:
            continue
        meta, path = line.split("\t", 1)
        if path.startswith('"') and path.endswith('"'):
            continue
        if len(path) > 175 or re_win_bad.search(path) or not path.isascii():
            continue
        parts = meta.split()
        if len(parts) < 3 or parts[1] != "blob":
            continue
        if SKIP_PATH_FRAG.search(path):
            continue
        p_segs = path.split("/")
        ext = Path(path).suffix.lower()
        if len(p_segs) >= 5 and p_segs[0] == "ctfs" and ext in CODE_EXTS:
            ch_key = "/".join(p_segs[:5])
            ch_stacks[ch_key].add(EXT_TO_PROG.get(ext, ext.lstrip(".")))

        if ext in TEXT_EXTS:
            md_candidates.append(path)
        elif ext in CODE_EXTS:
            code_candidates.append(path)

    print(f"  [TREE] Found {len(md_candidates):,} text/MD paths and {len(code_candidates):,} source code paths (0 binaries!)", flush=True)

    # Stratify selection across years/events/categories (~2,600 README/MD + ~1,200 Code)
    rng = random.Random(2026)
    rng.shuffle(md_candidates)
    rng.shuffle(code_candidates)
    readme_cands = [p for p in md_candidates if p.lower().endswith("/readme.md") and p.startswith("ctfs/")]
    readme_set = set(readme_cands)
    other_md = [p for p in md_candidates if p not in readme_set]
    sel_md = readme_cands[:2400] + other_md[:400]
    sel_code = code_candidates[:1200]
    all_sel = sorted(set(sel_md + sel_code))
    print(f"  [FETCH] Streaming {len(all_sel):,} text/code files directly into memory from raw.githubusercontent.com (16 threads, 0 disk writes)...", flush=True)

    # Clean up temp clone immediately — we already have all exact paths from ls-tree!
    hapus_dir_safe(tmp_clone)

    def fetch_raw_file(rel: str) -> tuple[str, str | None]:
        url = "https://raw.githubusercontent.com/sajjadium/ctf-archives/main/" + urllib.parse.quote(rel, safe="/")
        req = urllib.request.Request(url, headers={"User-Agent": "transformer-1b-cuda-ctf/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                data = resp.read(100_001)
                if len(data) < 160 or len(data) > 95_000:
                    return rel, None
                if b"\x00" in data[:1024]:
                    return rel, None
                return rel, data.decode("utf-8", errors="ignore")
        except Exception:
            return rel, None

    fetched_map: dict[str, str] = {}
    done_cnt = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        futs = [ex.submit(fetch_raw_file, rel) for rel in all_sel]
        for fut in concurrent.futures.as_completed(futs):
            done_cnt += 1
            rel, content = fut.result()
            if content and len(content.strip()) >= 140:
                fetched_map[rel] = content
            if done_cnt % 800 == 0 or done_cnt == len(all_sel):
                print(f"    streamed {done_cnt:,}/{len(all_sel):,} (kept {len(fetched_map):,} valid text/code files)...", flush=True)

    # 4. Process checked-out files into 6 languages + code + mixed + 90/5/5 holdout
    fhs: dict[str, object] = {}
    stats_docs = collections.Counter()
    stats_bytes = collections.Counter()
    counters = collections.Counter()

    code_p = out_root / "code" / "ctf_archives_code.txt"
    code_p.parent.mkdir(parents=True, exist_ok=True)
    fhs["code"] = code_p.open("w", encoding="utf-8", buffering=4 * MB)

    for lg, (bucket, _) in LANG_TO_BUCKET.items():
        p = out_root / bucket / f"ctf_archives_prose_{lg}.txt"
        p.parent.mkdir(parents=True, exist_ok=True)
        fhs[f"prose_{lg}"] = p.open("w", encoding="utf-8", buffering=2 * MB)

    val_fh = (holdout_dir / "validation.jsonl").open("w", encoding="utf-8", buffering=2 * MB)
    test_fh = (holdout_dir / "test.jsonl").open("w", encoding="utf-8", buffering=2 * MB)
    holdout_counts = collections.Counter()

    structured_challenges: list[dict] = []
    seen_ch_keys: set[str] = set()

    def emit_clean(fh_key: str, bucket_stat: str, doc: str, is_code: bool, expected_lang: str | None = None) -> bool:
        doc = unicodedata.normalize("NFC", doc)
        doc_clean, new_ph = ikb.dedup_doc_paragraphs(doc, seen_para_hashes, is_code=is_code)
        if not doc_clean:
            counters["drop_para_dup_or_short"] += 1
            return False
        if not is_code:
            # Trim dangling EOF comma/punct cleanly
            tail = doc_clean.rstrip()
            if tail and tail[-1] in av4.DANGLING_EOF_CHARS:
                doc_clean = tail.rstrip(",、，،;(").rstrip()
            if len(doc_clean) < 100:
                return False
            if expected_lang:
                ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc_clean.strip())
                if c180.detect_lang_6(ls) != expected_lang:
                    counters["drop_lang_mismatch"] += 1
                    return False
            prose_only = ds.RE_FENCE.sub("", doc_clean) if "```" in doc_clean else doc_clean
            no_inline = re.sub(r"`[^`\n]{1,80}`", "", prose_only)
            if (
                ds.RE_HTML_TAG_PROSE.search(no_inline)
                or ds.RE_HTML_ENTITY.search(prose_only)
                or ds.RE_CORRUPT_RUN.search(prose_only[:10000])
                or ds.RE_PUA_UNI.search(prose_only)
                or ds.RE_MOJIBAKE.search(prose_only)
                or ds.RE_FRONTMATTER.search(doc_clean[:1500])
            ):
                counters["drop_hygiene_residual"] += 1
                return False
            if "```" in doc_clean and len(av4.RE_FENCE_LINE.findall(doc_clean)) % 2 == 1:
                doc_clean = doc_clean + "\n```"
        else:
            code_issues = av4.check_code_syntax_linear(doc_clean, lang_hint="")
            if code_issues:
                counters[f"drop_code_{code_issues[0]}"] += 1
                return False

        dh = ikb.doc_hash(doc_clean)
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

    try:
        for rel in sorted(fetched_map.keys()):
            raw = fetched_map[rel]
            segs = rel.split("/")
            # Per-CTF-event holdout split key: ctfs/<event>/<year>
            event_key = "/".join(segs[:3]) if len(segs) >= 3 and segs[0] == "ctfs" else f"ctf-archives::{rel}"
            split = ikb.split_bucket_for_group(f"ctf::{event_key}")
            ext = Path(rel).suffix.lower()

            if split in ("validation", "test"):
                out_r = {"group_id": event_key, "split": split, "path": rel, "text": raw[:8000]}
                (val_fh if split == "validation" else test_fh).write(json.dumps(out_r, ensure_ascii=False) + "\n")
                holdout_counts[split] += 1
                continue

            if ext in CODE_EXTS:
                prog = EXT_TO_PROG.get(ext, "text")
                cc = ikb.scrub_code_doc(raw)
                if not cc:
                    counters["drop_dirty_code"] += 1
                    continue
                emit_clean("code", "code", f"# [ctf_archives/{prog}] {rel}\n{cc}", is_code=True)
                continue

            # Text / Markdown writeup or README
            cleaned = ikb.scrub_prose_piece(raw)
            if len(cleaned) < 120:
                counters["drop_short_prose"] += 1
                continue

            # Extract structured CTF challenge metadata for 6-language CyberLab-6L Q&As!
            if len(segs) >= 5 and segs[0] == "ctfs" and segs[-1].lower() == "readme.md":
                event_name = segs[1]
                year = segs[2] if segs[2].isdigit() else "archive"
                cat_raw = segs[3]
                ch_name = segs[4]
                ch_key = "/".join(segs[:5])
                if ch_key not in seen_ch_keys:
                    seen_ch_keys.add(ch_key)
                    # Extract concise clean description (first 380 chars without fences/markdown headings)
                    desc_plain = re.sub(r"```[\s\S]*?```", "", cleaned)
                    desc_plain = re.sub(r"(?m)^#+\s*", "", desc_plain)
                    desc_plain = " ".join(desc_plain.split())[:360].strip()
                    # Strip trailing dangling punctuation on summary
                    desc_plain = desc_plain.rstrip(",;:(/-")
                    if len(desc_plain) >= 40 and not ds.RE_HTML_TAG_PROSE.search(desc_plain):
                        structured_challenges.append({
                            "event": event_name,
                            "year": year,
                            "cat_key": norm_category(cat_raw),
                            "challenge": ch_name,
                            "desc": desc_plain,
                            "stacks": ", ".join(sorted(ch_stacks.get(ch_key, set()))[:4]),
                        })

            doc_full = f"# [ctf_archives] {rel}\n\n{cleaned}"
            ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc_full.strip())
            det = c180.detect_lang_6(ls)
            if det in LANG_TO_BUCKET:
                emit_clean(f"prose_{det}", LANG_TO_BUCKET[det][0], doc_full, is_code=False, expected_lang=det)
            else:
                counters["drop_other_lang_prose"] += 1

        # 5. Emit 6-Language Localized CTF Challenge Reference Q&As + Parallel <|translate|> Bridges!
        print(f"  [CTF-6LANG] Extracted {len(structured_challenges):,} structured CTF challenges -> generating balanced 6-lang Q&As + bridges...", flush=True)
        q_fhs: dict[str, object] = {}
        for lg, (bucket, _) in LANG_TO_BUCKET.items():
            qp = out_root / bucket / f"ctf_archives_6lang_{lg}.txt"
            q_fhs[lg] = qp.open("w", encoding="utf-8", buffering=2 * MB)

        mix_p = out_root / "mixed" / "ctf_archives_parallel_6lang.txt"
        mix_p.parent.mkdir(parents=True, exist_ok=True)
        mix_fh = mix_p.open("w", encoding="utf-8", buffering=2 * MB)

        bufs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
        buf_lens: dict[tuple[str, str], int] = collections.Counter()
        mix_docs = 0

        def flush_q(lg: str, cat: str):
            entries = bufs[(lg, cat)]
            if not entries:
                return
            bucket, _ = LANG_TO_BUCKET[lg]
            doc = f"# [{CTF_HDR[bucket]} | {cat.upper()} | {bucket.upper()}]\n\n" + "\n\n".join(entries)
            doc = unicodedata.normalize("NFC", doc)
            ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc.strip())
            if c180.detect_lang_6(ls) == lg:
                dh = ikb.doc_hash(doc)
                if dh not in seen_doc_hashes:
                    seen_doc_hashes.add(dh)
                    for pp in doc.split("\n\n"):
                        ps = av4.RE_WS.sub(" ", pp.strip())
                        if len(ps) >= 160:
                            seen_para_hashes.add(hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10])
                    rec_s = doc + DOC_SEP
                    q_fhs[lg].write(rec_s)
                    stats_docs[bucket] += 1
                    stats_bytes[bucket] += len(rec_s.encode("utf-8"))
            else:
                counters[f"ctf6_purity_skip_{lg}"] += 1
            bufs[(lg, cat)] = []
            buf_lens[(lg, cat)] = 0

        for idx, item in enumerate(structured_challenges):
            cat = item["cat_key"]
            qa_map: dict[str, tuple[str, str]] = {}
            for lg in LANGS_ORDER:
                q, a = render_ctf_qa(item, lg)
                qa_map[lg] = (q, a)
                entry = f"Q: {q}\nA: {a}"
                ps = av4.RE_WS.sub(" ", entry.strip())
                if len(ps) >= 160:
                    ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
                    if ph in seen_para_hashes:
                        continue
                bufs[(lg, cat)].append(entry)
                buf_lens[(lg, cat)] += len(entry) + 2
                if buf_lens[(lg, cat)] >= 3400:
                    flush_q(lg, cat)

            # Emit 6-lang <|translate|> parallel bridge for every 2nd structured challenge!
            if idx % 2 == 0:
                en_q, en_a = qa_map["en"]
                parts = [f"<|lang_en|>\n# [CTF Challenge Bridge | {cat.upper()}] {item['event']} ({item['year']}) — {item['challenge']}\nQ: {en_q}\nA: {en_a}"]
                for lg in ("ja", "id", "ko", "zh", "ar"):
                    _, tag = LANG_TO_BUCKET[lg]
                    lq, la = qa_map[lg]
                    parts.append(f"<|translate|>{tag}\nQ: {lq}\nA: {la}")
                pdoc = unicodedata.normalize("NFC", "\n".join(parts))
                dh = ikb.doc_hash(pdoc)
                if dh not in seen_doc_hashes:
                    seen_doc_hashes.add(dh)
                    rec_s = pdoc + DOC_SEP
                    mix_fh.write(rec_s)
                    mix_docs += 1
                    stats_docs["mixed"] += 1
                    stats_bytes["mixed"] += len(rec_s.encode("utf-8"))

        for (lg, cat) in list(bufs.keys()):
            flush_q(lg, cat)
        for qfh in q_fhs.values():
            qfh.close()
        mix_fh.close()
    finally:
        for fh in fhs.values():
            fh.close()
        val_fh.close()
        test_fh.close()

    # Remove empty files after close
    for fp in list(out_root.rglob("*.txt")):
        if fp.stat().st_size == 0:
            fp.unlink()

    # 6. Clean up temp slim clone so Disk D: stays ~40 GB free!
    print(f"  [CLEANUP] Removing temp clone {tmp_clone}...", flush=True)
    hapus_dir_safe(tmp_clone)

    free_gb = round(shutil.disk_usage("D:\\").free / (1024**3), 2)
    report = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
        "selected_text_code_files": len(all_sel),
        "structured_challenges_6lang": len(structured_challenges),
        "parallel_bridges": mix_docs,
        "holdout_rows": dict(holdout_counts),
        "docs_per_bucket": dict(stats_docs),
        "mib_per_bucket": {k: round(v / MB, 2) for k, v in stats_bytes.items()},
        "grand_total_docs": sum(stats_docs.values()),
        "grand_total_mib": round(sum(stats_bytes.values()) / MB, 2),
        "counters": dict(counters),
        "disk_d_free_gb": free_gb,
    }
    (holdout_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== CTF-ARCHIVES 6-LANG INTEGRATION COMPLETE in {report['elapsed_sec']}s ===", flush=True)
    print(f"  Emitted: {report['grand_total_docs']:,} docs ({report['grand_total_mib']:.2f} MiB) | Holdout: val={holdout_counts['validation']}, test={holdout_counts['test']}", flush=True)
    for b in sorted(stats_docs.keys()):
        print(f"    - {b:12s}: {stats_docs[b]:6,d} docs | {stats_bytes[b]/MB:6.2f} MiB", flush=True)
    print(f"  Disk D free: {free_gb} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
