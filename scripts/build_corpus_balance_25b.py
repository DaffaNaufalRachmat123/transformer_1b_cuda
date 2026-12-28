#!/usr/bin/env python3
r"""
build_corpus_balance_25b.py — Opsi A Zero-Cache Rolling Streaming Engine
(+24.50B Unique Fertility-Balanced Tokens Across AR, ZH, KO, JA, ID + 6L Parallel 4K->128K)

Writes directly to D:\transformer_175b_data\corpus_balance_25b\ in Seekable Zstd-15
`.tok.zst` + `.zstidx` format (~0.92 GB / 1B tokens -> ~22.5 GB total on Disk D:)
with:
  - Temp prefetch dir on fast C: SSD (immediate safe_unlink after each Parquet shard)
  - Hard 8 GB free-space safety floor on Disk D:
  - Per-branch crash-safe checkpointing & .tok.zst/.zstidx reconciliation on resume
  - Native C++17 `fast_bpe_zst.dll` (multi-threaded uint16 BPE + Bloom dedup + holdout decontam)
  - Strict V4 structural hygiene + 6-language LID BEFORE tokenizing
  - ZERO NSFW / judol / topic censorship (explicitly overrides tok_zst_engine regex!)
  - ZERO distillation (100% human-authored ungated open-access HF datasets)
  - Uncut 64K-128K book & document preservation (max_bytes=600_000!)
  - Simultaneous curated staging export (D:\transformer_175b_data\.tmp\balance_staging_txt\)
    to rebalance corpus_6tier_balanced_98k per domain & tier without re-downloading!
"""

from __future__ import annotations

import argparse
import collections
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

SCRIPT_DIR = Path(__file__).resolve().parent
ENGINE_DIR = Path(r"C:\Users\naufa\.gemini\antigravity\scratch\transformer_100m\scripts")
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(ENGINE_DIR))

import tok_zst_engine as tze
import clean_dedup_corpus_180b as c180

# CRITICAL POLICY ENFORCEMENT: ZERO NSFW / topic filtering! Keep only extreme URL spam guard.
tze.BAD_URL_SPAM_RE = re.compile(r"http[s]?://\S{240,}", re.I)

MB = 1024 * 1024
GB = 1024 * 1024 * 1024
DOC_SEP = "\n<|endoftext|>\n"

LANG_TAG = {
    "en": "<|lang_en|>", "ja": "<|lang_ja|>", "id": "<|lang_id|>",
    "ko": "<|lang_ko|>", "zh": "[ZH]", "ar": "[AR]",
}
BPT98 = {
    "en": 3.643, "ja": 3.752, "id": 4.168, "ko": 3.426, "zh": 2.849, "ar": 3.244, "mixed": 3.500,
}

# Fast domain filters (native + technical markers) for STEM/Math/Code/CyberSec branches
STEM_KW = {
    "ar": (
        "رياضيات", "معادلة", "مبرهنة", "مصفوفة", "التفاضل", "التكامل", "الجبر", "الهندسة", "الاحتمالات",
        "خوارزمية", "لغة برمجة", "هياكل البيانات", "نظام تشغيل", "قاعدة بيانات", "مترجم", "برمجة", "لينكس", "بايثون",
        "أمن الحاسوب", "الأمن السيبراني", "تشفير", "تعمية", "ثغرة", "جدار ناري", "مصادقة",
        "فيزياء", "كيمياء", "أحياء", "طب", "فلك", "جزيء", "ذرة", "خلية", "بروتين", "حمض نووي", "كمومي", "نسبية",
        "algorithm", "python", "linux", "theorem", "quantum", "cve-", "owasp", "http", "sql",
    ),
    "zh": (
        "数学", "方程", "定理", "矩阵", "微积分", "代数", "几何", "概率", "导数", "积分", "拓扑",
        "编程语言", "算法", "数据结构", "操作系统", "数据库", "编译器", "源代码", "linux", "python", "rust", "c++", "java",
        "网络安全", "计算机安全", "信息安全", "密码学", "加密", "漏洞", "防火墙", "身份验证",
        "物理", "化学", "生物", "医学", "天文", "分子", "原子", "细胞", "蛋白质", "基因", "量子", "相对论",
        "#include", "def ", "function ", "theorem", "\\frac",
    ),
    "ko": (
        "수학", "방정식", "정리", "행렬", "미적분", "대수학", "기하학", "확률", "위상수학",
        "프로그래밍", "알고리즘", "자료 구조", "운영 체제", "데이터베이스", "컴파일러", "파이썬", "자바", "리눅스",
        "보안", "암호화", "암호학", "취약점", "악성코드", "방화벽", "인증",
        "물리학", "화학", "생물학", "의학", "천문학", "분자", "원자", "세포", "단백질", "유전자", "양자역학",
        "#include", "def ", "function ", "python", "sql", "linux",
    ),
    "ja": (
        "数学", "方程式", "定理", "行列", "微分", "積分", "代数", "幾何学", "確率", "位相空間",
        "プログラミング", "アルゴリズム", "データ構造", "オペレーティングシステム", "データベース", "コンパイラ", "python", "rust", "java",
        "セキュリティ", "情報セキュリティ", "暗号", "脆弱性", "マルウェア", "ファイアウォール", "認証",
        "物理学", "化学", "生物学", "医学", "天文学", "分子", "原子", "細胞", "タンパク質", "遺伝子", "量子力学",
        "#include", "def ", "function ", "sql", "linux",
    ),
    "id": (
        "matematika", "persamaan", "teorema", "matriks", "kalkulus", "aljabar", "geometri", "probabilitas", "statistika",
        "pemrograman", "algoritma", "struktur data", "sistem operasi", "basis data", "kompilator", "python", "java", "javascript", "sql", "linux",
        "keamanan siber", "keamanan komputer", "kriptografi", "enkripsi", "kerentanan", "malware", "firewall", "otentikasi", "owasp",
        "fisika", "kimia", "biologi", "kedokteran", "astronomi", "molekul", "atom", "sel", "protein", "dna", "kuantum", "genetika",
    ),
}

SUBDOM_KW = {
    "code": ("#include", "def ", "function ", "struct ", "class ", "import ", "python", "javascript", "java", "rust", "c++", "sql", "linux", "خوارزمية", "برمجة", "算法", "编程语言", "数据结构", "프로그래밍", "알고리즘", "プログラミング", "アルゴリズム", "pemrograman", "algoritma"),
    "math": ("\\frac", "\\begin{", "$$", "theorem", "equation", "رياضيات", "معادلة", "مبرهنة", "مصفوفة", "数学", "方程", "定理", "微积分", "수학", "방정식", "미적분", "数学", "方程式", "微分", "matematika", "persamaan", "kalkulus"),
    "cybersec": ("cve-", "owasp", "tls", "aes-", "firewall", "vulnerability", "encryption", "أمن الحاسوب", "الأمن السيبراني", "تشفير", "ثغرة", "网络安全", "密码学", "漏洞", "보안", "암호화", "취약점", "セキュリティ", "暗号", "脆弱性", "keamanan siber", "kriptografi", "kerentanan"),
    "science": ("quantum", "protein", "molecule", "genome", "physics", "chemistry", "biology", "فيزياء", "كيمياء", "أحياء", "طب", "جزيء", "物理", "化学", "生物", "医学", "물리학", "화학", "생물학", "의학", "物理学", "化学", "生物学", "fisika", "kimia", "biologi", "kedokteran"),
}


def classify_subdom(txt: str) -> str:
    low = txt[:3000].lower()
    for d in ("cybersec", "math", "code", "science"):
        if sum(1 for k in SUBDOM_KW[d] if k in low) >= 2:
            return d
    return "prose"


def fast_v4_clean(txt: str, expected_lang: str | None = None, is_parallel: bool = False) -> str | None:
    """Fast, strict V4 pre-tokenization cleaner (0% NSFW filter, 0% distill leaks)."""
    if not txt or len(txt) < 120:
        return None
    if "\ufffd" in txt or c180.RE_DISTILL_OR_FOREIGN_TAG.search(txt):
        return None
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = txt.replace("<|endoftext|>", "").replace("<|end|>", "")
    txt = c180.RE_CTRL.sub("", txt)
    txt = c180.RE_PUA.sub("", txt)
    if "<" in txt and not is_parallel:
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
    # Close odd markdown fences cleanly
    if "```" in txt and txt.count("```") % 2 == 1:
        txt = txt.rstrip() + "\n```"
    if "$$" in txt and txt.count("$$") % 2 == 1:
        idx = txt.rfind("$$")
        txt = txt[:idx] + txt[idx + 2:]
    txt = unicodedata.normalize("NFC", txt).strip()
    if len(txt) < 120:
        return None
    if expected_lang is not None and not is_parallel:
        if c180.detect_lang_6(txt) != expected_lang:
            return None
    return txt


class StagingExporter:
    """
    Exports a compact, curated, fertility-weighted staging sample (long-context 8K..128K,
    STEM/Math/Code/CyberSec, and 6-lang parallel) while streaming the 24.5B .tok.zst corpus
    so Step 4 immediately rebalances corpus_6tier_balanced_98k with ZERO re-downloading!
    """

    def __init__(self, stage_dir: Path):
        self.stage_dir = stage_dir
        self.stage_dir.mkdir(parents=True, exist_ok=True)
        self.bytes_written: dict[tuple[str, str, str], int] = collections.Counter()
        self.fhs: dict[tuple[str, str, str], any] = {}
        # Cap MiB per (lang, dom, tier) scaled to vocab_10 fertility!
        fert = {"en": 1.00, "id": 1.02, "zh": 1.18, "ja": 1.27, "ko": 1.33, "ar": 1.74}
        self.limits_mb: dict[tuple[str, str, str], float] = {}
        for l, fm in fert.items():
            for d in ("parallel", "code", "math", "cybersec", "science", "prose"):
                base = 14.0 if d in ("science", "prose") else (12.0 if d in ("code", "math", "parallel") else 8.0)
                for tk in ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k"):
                    # Extra generous for 64K/128K uncut books & docs!
                    tmult = 1.6 if tk in ("ctx64k", "ctx128k") else 1.0
                    self.limits_mb[(l, d, tk)] = base * fm * tmult

    def maybe_save(self, txt: str, lang: str, dom: str):
        if lang not in ("ar", "ko", "ja", "zh", "id"):
            return
        bpt = BPT98.get(lang, 3.5) if dom != "parallel" else 3.5
        nt = len(txt.encode("utf-8")) / bpt
        if nt <= 4096: tk = "ctx4k"
        elif nt <= 8192: tk = "ctx8k"
        elif nt <= 16384: tk = "ctx16k"
        elif nt <= 32768: tk = "ctx32k"
        elif nt <= 65536: tk = "ctx64k"
        else: tk = "ctx128k"
        key = (lang, dom, tk)
        lim = int(self.limits_mb.get(key, 0) * MB)
        if self.bytes_written[key] >= lim:
            return
        if key not in self.fhs:
            p = self.stage_dir / f"{lang}_{dom}_{tk}.txt"
            self.fhs[key] = p.open("a", encoding="utf-8", buffering=1 * MB)
        rec = txt + DOC_SEP
        self.fhs[key].write(rec)
        self.bytes_written[key] += len(rec.encode("utf-8"))

    def close(self):
        for fh in self.fhs.values():
            try:
                fh.close()
            except Exception:
                pass
        self.fhs.clear()


# ---------------------------------------------------------------------------
# Specialized Parquet Streamers (Wikisource Books, STEM Filter, Multi-Tier Parallel)
# ---------------------------------------------------------------------------
def iter_wikisource_books(pq_path: Path, lang: str):
    """Group Wikisource subpages by book root title into uncut 32K-128K full books!"""
    pf = pq.ParquetFile(pq_path)
    books: dict[str, list[tuple[str, str]]] = collections.defaultdict(list)
    try:
        cols = [c for c in ("title", "text") if c in pf.schema.names]
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            titles = tbl.column("title").to_pylist() if "title" in cols else [""] * len(tbl)
            texts = tbl.column("text").to_pylist()
            for t, body in zip(titles, texts):
                if not isinstance(body, str) or len(body) < 200:
                    continue
                t_str = str(t or "").strip()
                root = t_str.split("/", 1)[0] if "/" in t_str else t_str
                books[root].append((t_str, body.strip()))
    finally:
        pf.close()

    batch: list[str] = []
    target_bytes = int(105_000 * BPT98.get(lang, 3.5))  # ~105K vocab_10 tokens (~320-400 KB)
    for root, pages in sorted(books.items()):
        pages.sort(key=lambda x: x[0])
        cur = [f"# {root}\n"]
        cb = len(cur[0].encode("utf-8"))
        for pt, pb in pages:
            piece = f"\n## {pt}\n{pb}\n" if pt != root else f"\n{pb}\n"
            pb_len = len(piece.encode("utf-8"))
            if cb + pb_len > target_bytes and cb >= 40_000:
                cl = fast_v4_clean("".join(cur), expected_lang=lang)
                if cl:
                    batch.append(cl)
                cur = [f"# {root} (cont.)\n"]
                cb = len(cur[0].encode("utf-8"))
            cur.append(piece)
            cb += pb_len
            if len(batch) >= 64:
                yield batch
                batch = []
        if cb >= 600:
            cl = fast_v4_clean("".join(cur), expected_lang=lang)
            if cl:
                batch.append(cl)
        if len(batch) >= 64:
            yield batch
            batch = []
    if batch:
        yield batch


def iter_monolingual_parquet(
    pq_path: Path,
    lang: str,
    stem_only: bool = False,
    min_chars: int = 250,
    prefer_long_ratio: float = 0.0,
):
    """Stream cleaned monolingual docs from FineWeb-2 / 101B Arabic / Fineweb-Edu-ZH / HAERAE / Wikipedia."""
    pf = pq.ParquetFile(pq_path)
    kws = STEM_KW.get(lang, ())
    try:
        sset = set(pf.schema.names)
        text_col = next((c for c in ("text", "content", "article", "body") if c in sset), None)
        if text_col is None:
            return
        cols = [text_col]
        if "title" in sset:
            cols.append("title")
        doc_seq = 0
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg, columns=cols)
            vals = tbl.column(text_col).to_pylist()
            titles = tbl.column("title").to_pylist() if "title" in cols else None
            batch: list[str] = []
            for i, v in enumerate(vals):
                if isinstance(v, bytes):
                    v = v.decode("utf-8", errors="replace")
                if not isinstance(v, str) or len(v) < min_chars:
                    continue
                doc_seq += 1
                # Optional long-doc prioritization: keep ALL docs >= 14KB (~4K+ tok), sample shorter docs
                if prefer_long_ratio > 0.0 and len(v) < 14_000:
                    if (doc_seq % 10) >= int(round((1.0 - prefer_long_ratio) * 10)):
                        continue
                if stem_only:
                    low = v[:3500].lower()
                    if sum(1 for k in kws if k in low) < 2:
                        continue
                if titles is not None and isinstance(titles[i], str) and titles[i].strip():
                    v = f"# {titles[i].strip()}\n\n{v}"
                cl = fast_v4_clean(v, expected_lang=lang)
                if cl:
                    batch.append(cl)
                    if len(batch) >= 512:
                        yield batch
                        batch = []
            if batch:
                yield batch
    finally:
        pf.close()


def iter_parallel_multitier_parquet(pq_path: Path, src_lang: str, tgt_lang: str):
    """
    Stream bidirectional human parallel pairs (50% src->tgt, 50% tgt->src) from
    Helsinki-NLP/un_pc, Helsinki-NLP/opus-100, and parallel-sentences-wikimatrix,
    packing across ALL 6 context sizes (4K, 8K, 16K, 32K, 64K, 128K) natively!
    """
    pf = pq.ParquetFile(pq_path)
    # Tier pack targets in bytes (~tokens * 3.5):
    # Rotate pairs into 4K (45%), 8K (15%), 16K (12%), 32K (10%), 64K (9%), 128K (9%)
    tier_slots = [
        ("ctx4k", 4_200), ("ctx4k", 4_200), ("ctx4k", 4_200), ("ctx4k", 4_200), ("ctx4k", 4_200),
        ("ctx8k", 21_000), ("ctx8k", 21_000),
        ("ctx16k", 42_000),
        ("ctx32k", 84_000),
        ("ctx64k", 168_000),
        ("ctx128k", 310_000),
    ]
    bufs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    buf_bytes: dict[tuple[str, str], int] = collections.Counter()
    pair_idx = 0

    try:
        sset = set(pf.schema.names)
        for rg in range(pf.num_row_groups):
            tbl = pf.read_row_group(rg)
            rows = tbl.to_pylist()
            batch: list[tuple[str, str]] = []  # (primary_lang, text)
            for r in rows:
                if not isinstance(r, dict):
                    continue
                a = b = ""
                if "translation" in r and isinstance(r["translation"], dict):
                    td = r["translation"]
                    a = str(td.get(src_lang) or "").strip()
                    b = str(td.get(tgt_lang) or "").strip()
                    if not a or not b:
                        vals = [str(v).strip() for v in td.values() if isinstance(v, str) and v.strip()]
                        if len(vals) >= 2:
                            a, b = vals[0], vals[1]
                elif "english" in r and "non_english" in r:
                    a = str(r.get("english") or "").strip()
                    b = str(r.get("non_english") or "").strip()
                else:
                    vals = [str(v).strip() for v in r.values() if isinstance(v, str) and v.strip()]
                    if len(vals) >= 2:
                        a, b = vals[0], vals[1]
                if len(a) < 16 or len(b) < 12 or "\ufffd" in a or "\ufffd" in b:
                    continue
                if c180.RE_DISTILL_OR_FOREIGN_TAG.search(a) or c180.RE_DISTILL_OR_FOREIGN_TAG.search(b):
                    continue
                a = c180.RE_CTRL.sub("", a).replace("<|endoftext|>", "").replace("<|end|>", "")
                b = c180.RE_CTRL.sub("", b).replace("<|endoftext|>", "").replace("<|end|>", "")

                pair_idx += 1
                # Alternate direction 50/50 so BOTH src->tgt and tgt->src are trained!
                if pair_idx & 1:
                    dom_lang, target_tag = src_lang, LANG_TAG[tgt_lang]
                    entry = f"{a}\n<|translate|>{target_tag}\n{b}"
                else:
                    dom_lang, target_tag = tgt_lang, LANG_TAG[src_lang]
                    entry = f"{b}\n<|translate|>{target_tag}\n{a}"

                slot_name, slot_goal = tier_slots[(pair_idx // 8) % len(tier_slots)]
                key = (dom_lang, slot_name)
                bufs[key].append(entry)
                buf_bytes[key] += len(entry.encode("utf-8"))
                if buf_bytes[key] >= slot_goal:
                    doc = "\n\n".join(bufs[key])
                    bufs[key].clear()
                    buf_bytes[key] = 0
                    batch.append((dom_lang, doc))
                    if len(batch) >= 256:
                        yield batch
                        batch = []
            if batch:
                yield batch

        # Flush remaining buffers >= 1 KB
        tail = []
        for (dom_lang, _), items in bufs.items():
            if items:
                doc = "\n\n".join(items)
                if len(doc) >= 400:
                    tail.append((dom_lang, doc))
        if tail:
            yield tail
    finally:
        pf.close()


# ---------------------------------------------------------------------------
# Branch Runner (Sequential on Disk D:, 1-Ahead Download Prefetch on C: SSD)
# ---------------------------------------------------------------------------
def run_branch(
    branch_name: str,
    prefix: str,
    quota_tokens: int,
    sources: list[dict],
    out_root: Path,
    tmp_dir: Path,
    cache_dir: Path,
    enc: tze.FastBpeEncoder,
    stager: StagingExporter,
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
    print(
        f"\n=== BRANCH {branch_name} | quota={quota_tokens/1e9:.2f}B | "
        f"already={writer.total_tokens/1e9:.3f}B | free_D={shutil.disk_usage(out_root).free/GB:.2f} GB ===",
        flush=True,
    )

    if writer.total_tokens >= quota_tokens:
        print(f"  [SKIP] Already reached quota ({writer.total_tokens/1e9:.3f}B / {quota_tokens/1e9:.2f}B)", flush=True)
        writer.flush_tail_and_close()
        return {"branch": branch_name, "tokens": writer.total_tokens, "gb": round(writer.total_comp_bytes / GB, 3), "disk_floor_hit": False}

    try:
        for src in sources:
            if writer.total_tokens >= quota_tokens or writer.disk_floor_hit:
                break
            repo = src["repo"]
            kw = src["kw"]
            kind = src["kind"]  # "wikisource", "mono", "parallel"
            lang = src["lang"]
            sub_cap = src.get("sub_cap")  # optional token cap for this source
            sub_start_toks = writer.total_tokens + len(writer.buf_u16) // 2
            # If resuming a branch where prior sources already exceeded this source's cumulative target, skip cleanly
            src_limit = min(quota_tokens, sub_start_toks + sub_cap) if sub_cap else quota_tokens
            if src.get("cum_cap"):
                src_limit = min(quota_tokens, src["cum_cap"])
                if (writer.total_tokens + len(writer.buf_u16) // 2) >= src_limit:
                    print(f"  [SKIP-SRC] {repo} ({kw}) already reached cum_cap={src_limit/1e9:.2f}B", flush=True)
                    continue

            all_f = tze.list_hf_files_cached(repo, cache_dir)
            matched = [
                f for f in all_f
                if f.endswith(".parquet")
                and kw in f
                and "removed" not in f
                and "/test/" not in f and "test-" not in f
                and "validation-" not in f and "dev-" not in f
            ]
            if src.get("offset"):
                matched = matched[src["offset"]:]
            if src.get("max_files"):
                matched = matched[: src["max_files"]]
            pending = [f for f in matched if f"{repo}::{f}" not in done_files]
            if not pending:
                continue

            print(
                f"  [SRC] {repo} ({kw}) | kind={kind} | pending={len(pending)}/{len(matched)} | "
                f"target={(src_limit - writer.total_tokens)/1e9:.2f}B",
                flush=True,
            )

            def stop_fn() -> bool:
                return (writer.total_tokens + len(writer.buf_u16) // 2) >= src_limit or writer.disk_floor_hit

            for fn, local_p, cleanup_p in tze.iter_prefetched_hf_files(repo, pending, tmp_dir, prefix, stop_fn):
                if stop_fn():
                    tze.safe_unlink(cleanup_p)
                    break
                f_toks_before = writer.total_tokens
                try:
                    if kind == "wikisource":
                        gen = iter_wikisource_books(local_p, lang)
                        for batch in gen:
                            if stop_fn():
                                break
                            for d in batch:
                                stager.maybe_save(d, lang, "prose")
                            raw_u16, ntok, kept, dups, _ = enc.encode_docs(batch, min_bytes=160, max_bytes=600_000)
                            if raw_u16:
                                _, ok = writer.append_u16_bytes(raw_u16, max_tokens_cap=src_limit)
                                writer.docs_written += kept
                                writer.dups_skipped += dups
                                if not ok:
                                    break
                    elif kind == "mono":
                        gen = iter_monolingual_parquet(
                            local_p,
                            lang=lang,
                            stem_only=src.get("stem_only", False),
                            min_chars=src.get("min_chars", 250),
                            prefer_long_ratio=src.get("prefer_long_ratio", 0.0),
                        )
                        for batch in gen:
                            if stop_fn():
                                break
                            for d in batch:
                                stager.maybe_save(d, lang, classify_subdom(d))
                            raw_u16, ntok, kept, dups, _ = enc.encode_docs(batch, min_bytes=160, max_bytes=600_000)
                            if raw_u16:
                                _, ok = writer.append_u16_bytes(raw_u16, max_tokens_cap=src_limit)
                                writer.docs_written += kept
                                writer.dups_skipped += dups
                                if not ok:
                                    break
                    elif kind == "parallel":
                        gen = iter_parallel_multitier_parquet(local_p, src["src_lang"], src["tgt_lang"])
                        for batch_pairs in gen:
                            if stop_fn():
                                break
                            docs_only = []
                            for dom_l, d in batch_pairs:
                                docs_only.append(d)
                                stager.maybe_save(d, dom_l, "parallel")
                            raw_u16, ntok, kept, dups, _ = enc.encode_docs(docs_only, min_bytes=120, max_bytes=600_000)
                            if raw_u16:
                                _, ok = writer.append_u16_bytes(raw_u16, max_tokens_cap=src_limit)
                                writer.docs_written += kept
                                writer.dups_skipped += dups
                                if not ok:
                                    break
                except Exception as e:
                    print(f"    [WARN] {fn}: {type(e).__name__}: {str(e)[:120]}", flush=True)
                finally:
                    tze.safe_unlink(cleanup_p)

                # Mark file completed if we finished it (didn't stop mid-file due to disk floor or cap)
                cur_eff_toks = writer.total_tokens + len(writer.buf_u16) // 2
                if not writer.disk_floor_hit and cur_eff_toks < src_limit:
                    done_files.add(f"{repo}::{fn}")
                    state.setdefault("completed_files", {})[branch_name] = sorted(done_files)
                    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

                delta_m = (cur_eff_toks - f_toks_before) / 1e6
                free_gb = shutil.disk_usage(out_root).free / GB
                print(
                    f"    -> {fn[-42:]:42s} | +{delta_m:6.1f}M | branch={cur_eff_toks/1e9:5.3f}/{quota_tokens/1e9:.2f}B "
                    f"| free_D={free_gb:5.2f}GB | {time.time()-t0:.0f}s",
                    flush=True,
                )
    finally:
        writer.flush_tail_and_close()
        enc.flush()

    res = {
        "branch": branch_name,
        "tokens": writer.total_tokens,
        "tokens_b": round(writer.total_tokens / 1e9, 4),
        "quota_b": round(quota_tokens / 1e9, 2),
        "gb": round(writer.total_comp_bytes / GB, 3),
        "docs": writer.docs_written,
        "dups_skipped": writer.dups_skipped,
        "disk_floor_hit": writer.disk_floor_hit,
        "elapsed_s": round(time.time() - t0, 1),
    }
    print(f"  [DONE {branch_name}] {res['tokens_b']:.3f}/{res['quota_b']:.2f}B | {res['gb']:.2f} GB | disk_floor={res['disk_floor_hit']}", flush=True)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="Opsi A: +24.5B Fertility-Balanced 6-Language & Long-Context Expansion")
    ap.add_argument("--out_root", type=Path, default=Path(r"D:\transformer_175b_data\corpus_balance_25b"))
    ap.add_argument("--min_free_gb", type=float, default=8.0, help="Hard Disk D: free-space floor (GB)")
    ap.add_argument("--only_branch", type=str, default="", help="Optional: run only one branch name")
    ap.add_argument("--scale", type=float, default=1.0, help="Quota multiplier (default 1.0 = full 24.5B)")
    args = ap.parse_args()

    t_all = time.time()
    args.out_root.mkdir(parents=True, exist_ok=True)
    scratch = Path(r"C:\Users\naufa\.gemini\antigravity\brain\8b379c01-9a4b-4f73-b9c1-4eb4099c4134\scratch")
    tmp_dir = scratch / "dl_tmp_25b"
    cache_dir = scratch / "hf_cache_25b"
    bloom_path = scratch / "bloom_balance_25b.bin"
    stage_dir = Path(r"D:\transformer_175b_data\.tmp\balance_staging_txt")
    state_path = args.out_root / "state_25b.json"

    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"completed_files": {}, "branches": {}}
    holdout_probes = tze.collect_holdout_probes(Path(r"C:\Users\naufa\Documents\transformer_1b_cuda"))
    print(f"=== OPSI A: +24.5B FERTILITY-BALANCED CORPUS BUILDER -> {args.out_root} ===", flush=True)
    print(f"  Disk D: free={shutil.disk_usage(args.out_root).free/GB:.2f} GB | hard_floor={args.min_free_gb:.1f} GB | holdout_probes={len(holdout_probes):,}", flush=True)

    enc = tze.FastBpeEncoder(
        dll_path=Path(r"D:\transformer_175b_data\bin\fast_bpe_zst.dll"),
        bpe_bin_path=Path(r"D:\transformer_175b_data\tokenizer_v10_65k\bpe_v10_65k.bin"),
        vocab_dir=Path(r"D:\transformer_175b_data\tokenizer_v10_65k"),
        bloom_path=bloom_path,
        bloom_bytes=1_200_000_000,  # 1.2 GB Bloom filter on C: SSD (fast & fits cleanly!)
        num_threads=4,
        holdout_probes=holdout_probes,
    )
    stager = StagingExporter(stage_dir)
    sc = args.scale
    B = 1_000_000_000

    # 8 Structured Branches totaling exactly 24.50B unique fertility-balanced tokens!
    plan = [
        # 1. AR General + Long-Context 64K-128K (+6.50B)
        ("03a_ar_general_longctx", "03a", int(6.50 * B * sc), [
            {"repo": "wikimedia/wikisource", "kw": ".ar/", "kind": "wikisource", "lang": "ar"},
            {"repo": "ClusterlabAi/101_billion_arabic_words_dataset", "kw": "data/train-", "kind": "mono", "lang": "ar", "cum_cap": int(3.75 * B * sc), "prefer_long_ratio": 0.45},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/arb_Arab/train/", "kind": "mono", "lang": "ar", "cum_cap": int(6.50 * B * sc), "prefer_long_ratio": 0.45},
        ]),
        # 2. AR STEM / Math / Code / CyberSec (+2.00B)
        ("03b_ar_stem_code_math_cyber", "03b", int(2.00 * B * sc), [
            {"repo": "wikimedia/wikipedia", "kw": ".ar/", "kind": "mono", "lang": "ar", "stem_only": True},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/arb_Arab/train/", "kind": "mono", "lang": "ar", "stem_only": True, "offset": 10},
            {"repo": "ClusterlabAi/101_billion_arabic_words_dataset", "kw": "data/train-", "kind": "mono", "lang": "ar", "stem_only": True, "offset": 120},
        ]),
        # 3. ZH Educational STEM / Math / Code / Science (+4.00B)
        ("03c_zh_edu_stem_code_math", "03c", int(4.00 * B * sc), [
            {"repo": "wikimedia/wikipedia", "kw": ".zh/", "kind": "mono", "lang": "zh", "stem_only": True},
            {"repo": "opencsg/Fineweb-Edu-Chinese-V2.1", "kw": "4_5/", "kind": "mono", "lang": "zh", "sub_cap": int(3.80 * B * sc), "prefer_long_ratio": 0.35},
        ]),
        # 4. ZH General + Long-Context 64K-128K (+2.80B)
        ("03d_zh_general_longctx", "03d", int(2.80 * B * sc), [
            {"repo": "wikimedia/wikisource", "kw": ".zh/", "kind": "wikisource", "lang": "zh"},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/cmn_Hani/train/", "kind": "mono", "lang": "zh", "prefer_long_ratio": 0.55},
        ]),
        # 5. KO Long-Context + STEM / Math / Code / CyberSec (+2.60B)
        ("03e_ko_longctx_stem_code", "03e", int(2.60 * B * sc), [
            {"repo": "wikimedia/wikisource", "kw": ".ko/", "kind": "wikisource", "lang": "ko"},
            {"repo": "wikimedia/wikipedia", "kw": ".ko/", "kind": "mono", "lang": "ko", "stem_only": True},
            {"repo": "HAERAE-HUB/KOREAN-WEBTEXT", "kw": "data/train-", "kind": "mono", "lang": "ko", "sub_cap": int(1.30 * B * sc), "prefer_long_ratio": 0.50},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/kor_Hang/train/", "kind": "mono", "lang": "ko", "stem_only": True, "sub_cap": int(0.80 * B * sc)},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/kor_Hang/train/", "kind": "mono", "lang": "ko", "prefer_long_ratio": 0.70, "offset": 8},
        ]),
        # 6. JA Long-Context + STEM / Math / Code / CyberSec (+2.10B)
        ("03f_ja_longctx_stem_code", "03f", int(2.10 * B * sc), [
            {"repo": "wikimedia/wikisource", "kw": ".ja/", "kind": "wikisource", "lang": "ja"},
            {"repo": "wikimedia/wikipedia", "kw": ".ja/", "kind": "mono", "lang": "ja", "stem_only": True},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/jpn_Jpan/train/", "kind": "mono", "lang": "ja", "stem_only": True, "sub_cap": int(0.80 * B * sc)},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/jpn_Jpan/train/", "kind": "mono", "lang": "ja", "prefer_long_ratio": 0.70, "offset": 30},
        ]),
        # 7. ID Long-Context + STEM / Math / Code / CyberSec (+1.20B)
        ("03g_id_longctx_stem_code", "03g", int(1.20 * B * sc), [
            {"repo": "wikimedia/wikisource", "kw": ".id/", "kind": "wikisource", "lang": "id"},
            {"repo": "wikimedia/wikipedia", "kw": ".id/", "kind": "mono", "lang": "id", "stem_only": True},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/ind_Latn/train/", "kind": "mono", "lang": "id", "stem_only": True, "sub_cap": int(0.50 * B * sc)},
            {"repo": "HuggingFaceFW/fineweb-2", "kw": "data/ind_Latn/train/", "kind": "mono", "lang": "id", "prefer_long_ratio": 0.70, "offset": 8},
        ]),
        # 8. 6-Language Bidirectional Multi-Tier Parallel 4K->128K (+3.30B: ZH 1.2B, AR 1.0B, KO 0.4B, JA 0.4B, ID 0.3B)
        ("03h_parallel_6lang_longctx", "03h", int(3.30 * B * sc), [
            {"repo": "Helsinki-NLP/un_pc", "kw": "en-zh/", "kind": "parallel", "lang": "zh", "src_lang": "en", "tgt_lang": "zh", "sub_cap": int(0.95 * B * sc)},
            {"repo": "Helsinki-NLP/opus-100", "kw": "en-zh/", "kind": "parallel", "lang": "zh", "src_lang": "en", "tgt_lang": "zh", "sub_cap": int(0.15 * B * sc)},
            {"repo": "sentence-transformers/parallel-sentences-wikimatrix", "kw": "en-zh/", "kind": "parallel", "lang": "zh", "src_lang": "en", "tgt_lang": "zh", "sub_cap": int(0.10 * B * sc)},
            {"repo": "Helsinki-NLP/un_pc", "kw": "ar-en/", "kind": "parallel", "lang": "ar", "src_lang": "en", "tgt_lang": "ar", "sub_cap": int(0.65 * B * sc)},
            {"repo": "Helsinki-NLP/un_pc", "kw": "ar-zh/", "kind": "parallel", "lang": "ar", "src_lang": "ar", "tgt_lang": "zh", "sub_cap": int(0.35 * B * sc)},
            {"repo": "Helsinki-NLP/opus-100", "kw": "en-ko/", "kind": "parallel", "lang": "ko", "src_lang": "en", "tgt_lang": "ko", "sub_cap": int(0.25 * B * sc)},
            {"repo": "sentence-transformers/parallel-sentences-wikimatrix", "kw": "en-ko/", "kind": "parallel", "lang": "ko", "src_lang": "en", "tgt_lang": "ko", "sub_cap": int(0.15 * B * sc)},
            {"repo": "Helsinki-NLP/opus-100", "kw": "en-ja/", "kind": "parallel", "lang": "ja", "src_lang": "en", "tgt_lang": "ja", "sub_cap": int(0.25 * B * sc)},
            {"repo": "sentence-transformers/parallel-sentences-wikimatrix", "kw": "en-ja/", "kind": "parallel", "lang": "ja", "src_lang": "en", "tgt_lang": "ja", "sub_cap": int(0.15 * B * sc)},
            {"repo": "Helsinki-NLP/opus-100", "kw": "en-id/", "kind": "parallel", "lang": "id", "src_lang": "en", "tgt_lang": "id", "sub_cap": int(0.20 * B * sc)},
            {"repo": "sentence-transformers/parallel-sentences-wikimatrix", "kw": "en-id/", "kind": "parallel", "lang": "id", "src_lang": "en", "tgt_lang": "id", "sub_cap": int(0.10 * B * sc)},
        ]),
    ]

    results = []
    try:
        for bname, pref, quota, srcs in plan:
            if args.only_branch and args.only_branch != bname:
                continue
            r = run_branch(
                bname, pref, quota, srcs, args.out_root, tmp_dir, cache_dir,
                enc, stager, int(args.min_free_gb * GB), state, state_path,
            )
            results.append(r)
            state.setdefault("branches", {})[bname] = r
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            if r["disk_floor_hit"]:
                print(f"\n[STOP] Hard Disk D: safety floor ({args.min_free_gb} GB) reached cleanly!", flush=True)
                break
    finally:
        stager.close()
        enc.close()
        # Clean up temp bloom on C: only if full run completed all 8 branches cleanly
        if not args.only_branch and len(results) == len(plan) and not any(r["disk_floor_hit"] for r in results):
            tze.safe_unlink(bloom_path)

    tot_toks = sum(r["tokens"] for r in results)
    tot_gb = sum(r["gb"] for r in results)
    manifest = {
        "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "elapsed_sec": round(time.time() - t_all, 1),
        "total_tokens": tot_toks,
        "total_tokens_b": round(tot_toks / 1e9, 4),
        "total_gb": round(tot_gb, 3),
        "nsfw_filtered_docs": 0,
        "d_free_gb": round(shutil.disk_usage(args.out_root).free / GB, 2),
        "branches": {r["branch"]: r for r in results},
    }
    (args.out_root / "manifest_balance_25b.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n=== CORPUS_BALANCE_25B COMPLETE: {manifest['total_tokens_b']:.3f}B tokens | {manifest['total_gb']:.2f} GB | D: free={manifest['d_free_gb']:.2f} GB ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
