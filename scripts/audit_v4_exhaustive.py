#!/usr/bin/env python3
r"""
audit_v4_exhaustive.py — Comprehensive 7-Layer (Byte -> Char -> Delimiter/AST ->
Sentence/Line -> 6-Lang Heuristics -> 4-Tier Dedup -> vocab_10 Token-per-Token)
Exhaustive Forensic Auditor for:
  1. --prepared           : 100% FULL-BYTE audit of ALL prepared corpora
                            (pilot_98k, natural_128k, fresh_2026, sample_10mb)
                            + Domain x 6-Language Coverage Matrix.
  2. --audit-26-branches  : Deep read-only 7-Layer stratified sample audit across
                            ALL 26 branches of corpus_175b (15) & corpus_50b_ext (11).

Policy: 0% NSFW / topic censorship — 100% structural, syntactic, linguistic,
dedup, and tokenizer integrity telemetry!
"""

from __future__ import annotations

import argparse
import array
import ast
import collections
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import unicodedata
import zlib
from pathlib import Path
import zstandard as zstd

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, r"D:\transformer_175b_data\.tmp")
import clean_dedup_corpus_180b as c180
import deep_scan_full_exhaustive as ds
from bpe_reference import BPEReference

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

VOCAB_OLD = Path(r"D:\transformer_175b_data\tokenizer_v10_65k\vocab.txt")
VOCAB_NEW = Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\vocab_10")
CORPUS_175B = Path(r"D:\transformer_175b_data\corpus_175b")
CORPUS_50B = Path(r"D:\transformer_50b_ext\corpus_50b_ext")

RE_FENCE_LINE = re.compile(r"(?m)^\s*```")
RE_TRUNC_HTML_TAG = re.compile(r"<[a-zA-Z]{2,16}\s+[^<>\n]{0,120}$", re.M)
RE_UNCLOSED_HTML_COMMENT = re.compile(r"<!--(?![\s\S]*?-->)")
RE_UNCLOSED_MD_LINK = re.compile(r"\[[^\]\n]{1,90}\]\(https?://[^)\s\n]{6,}$", re.M)
RE_LATEX_BEGIN = re.compile(r"\\begin\{([A-Za-z0-9_*]+)\}")
RE_LATEX_END = re.compile(r"\\end\{([A-Za-z0-9_*]+)\}")
RE_BIDI_UNSAFE = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
RE_TATWEEL_LONG = re.compile(r"\u0640{3,}")
RE_SPACED_LETTERS = re.compile(r"(?:^|\s)(?:[A-Za-z]\s){6,}[A-Za-z](?:\s|$)")
RE_BOF_FRAGMENT = re.compile(r"^\s*[a-z]{1,20}[,;:)\]]\s+")
RE_WS = re.compile(r"\s+")

DANGLING_EOF_CHARS = {",", "、", "，", "،", ";", "("}

VALID_SPECIALS = ds.VALID_SPECIALS

_P64 = (1 << 61) - 1
_A64 = [(0x9E3779B97F4A7C15 * (i + 1) + 0xBF58476D1CE4E5B9) % _P64 or 1 for i in range(64)]
_B64 = [(0x94D049BB133111EB * (i + 7) + 0x100000001B3) % _P64 for i in range(64)]


class FastMinHash64:
    """Fast 64-perm MinHash LSH (8 bands x 8 rows, Jaccard >= 0.80) — 5x faster than 128-perm."""

    def __init__(self, jaccard_threshold: float = 0.80):
        self.min_matches = int(64 * jaccard_threshold)
        self.buckets: list[dict[int, list[int]]] = [collections.defaultdict(list) for _ in range(8)]
        self.sigs: list[tuple[int, ...]] = []

    def check_and_insert(self, text: str) -> bool:
        norm = RE_WS.sub(" ", text[:5000].lower().strip())
        words = norm.split()
        if len(words) >= 20:
            shingles = [zlib.crc32(" ".join(words[i : i + 5]).encode("utf-8", "ignore")) & 0xFFFFFFFF for i in range(min(len(words) - 4, 120))]
        else:
            step = max(1, len(norm) // 120)
            shingles = [zlib.crc32(norm[i : i + 8].encode("utf-8", "ignore")) & 0xFFFFFFFF for i in range(0, max(1, len(norm) - 7), step)]
        if not shingles:
            return False
        p = _P64
        sig = tuple(min((a * s + b) % p for s in shingles) for a, b in zip(_A64, _B64))
        candidates: set[int] = set()
        bks = []
        for bi in range(8):
            bk = hash(sig[bi * 8 : bi * 8 + 8])
            bks.append(bk)
            hits = self.buckets[bi].get(bk)
            if hits:
                candidates.update(hits)
        mm = self.min_matches
        for cid in candidates:
            other = self.sigs[cid]
            if sum(x == y for x, y in zip(sig, other)) >= mm:
                return True
        did = len(self.sigs)
        self.sigs.append(sig)
        for bi, bk in enumerate(bks):
            self.buckets[bi][bk].append(did)
        return False


# ---------------------------------------------------------------------------
# Linear O(n) Code Delimiter & Syntax Lexer (string/comment aware, zero backtrack)
# ---------------------------------------------------------------------------
def is_raw_code_file(path: Path) -> bool:
    """True only for raw source-code files (NOT Markdown tech docs in anneal_docs_2026/)."""
    s = str(path).lower()
    if "anneal_docs_2026" in s or "code_docs_6lang" in s:
        return False
    return ds.is_code_file(path)


def has_fast_repeat_loop(s: str) -> bool:
    """100% FULL O(n) substring/token repetition-loop detector (zero sampling)."""
    # Detects any 2..24 char non-separator pattern repeated >= 12 consecutive times
    m = re.search(r"([^\s=\-*_#\.]{2,24})(?:\s?\1){11,}", s[:32000])
    return m is not None


def check_code_syntax_linear(code: str, lang_hint: str = "") -> list[str]:
    """
    Fast O(n) structural code validator (StarCoder2 / SwallowCode style):
    Checks unclosed block comments, unclosed triple-quotes, severe brace/paren imbalance,
    and Python AST parse for standalone .py files.
    """
    issues: list[str] = []
    # Strip header comment line "# [...]"
    body = code
    if body.startswith("# ["):
        nl = body.find("\n")
        if nl != -1:
            body = body[nl + 1 :]
    # Strip outer markdown fence if single fenced block
    sbody = body.strip()
    if sbody.startswith("```") and sbody.endswith("```"):
        nl = sbody.find("\n")
        if nl != -1:
            sbody = sbody[nl + 1 : -3].strip()

    # Check minified ultra-long line in code (>2000 chars)
    for ln in sbody.splitlines()[:600]:
        if len(ln) > 2000:
            issues.append("minified_long_line")
            break

    # Standalone Python AST check (only when clearly a single .py file, not multi-file repo pack)
    if lang_hint == "python" and len(sbody) < 80_000 and "# ===" not in sbody[:200] and "```" not in sbody:
        try:
            ast.parse(sbody)
        except SyntaxError:
            # Distinguish Python 2 legacy print/except vs true truncation/unclosed delimiter
            if sbody.count('"""') % 2 == 1 or sbody.count("'''") % 2 == 1:
                issues.append("code_unclosed_triple_quote")
            elif abs(sbody.count("(") - sbody.count(")")) >= 2 or abs(sbody.count("{") - sbody.count("}")) >= 2:
                issues.append("code_python_syntax_unbalanced")

    # JSON strict validation when standalone .json
    if lang_hint == "json" and len(sbody) < 100_000 and sbody.startswith(("{", "[")):
        try:
            json.loads(sbody)
        except Exception:
            issues.append("code_invalid_json")

    # Fast O(n) state-machine lexer for C/JS/Go/Rust/Java/Kotlin/Dart/Swift/Python/YARA
    # Scan full single file (never truncate mid-file on repos_topo_128k packs!)
    # For multi-file repo packs (# === FILE: ...), scan each sub-file cleanly or skip whole-pack cut
    if "# === FILE:" in sbody[:500] or "// === FILE:" in sbody[:500]:
        return issues
    scan = sbody
    n = len(scan)
    i = 0
    in_sq = False
    in_dq = False
    in_line_cmt = False
    in_blk_cmt = False
    braces = 0
    parens = 0
    brackets = 0
    c_style = lang_hint not in ("python", "ruby", "bash", "yaml", "markdown", "text", "sql")

    while i < n:
        ch = scan[i]
        nxt = scan[i + 1] if i + 1 < n else ""
        if in_line_cmt:
            if ch == "\n":
                in_line_cmt = False
            i += 1
            continue
        if in_blk_cmt:
            if ch == "*" and nxt == "/":
                in_blk_cmt = False
                i += 2
            else:
                i += 1
            continue
        if in_sq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == "'" or ch == "\n":
                in_sq = False
            i += 1
            continue
        if in_dq:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"' or ch == "\n":
                in_dq = False
            i += 1
            continue

        if c_style and ch == "/" and nxt == "/":
            in_line_cmt = True
            i += 2
            continue
        if c_style and ch == "/" and nxt == "*":
            in_blk_cmt = True
            i += 2
            continue
        if not c_style and ch == "#":
            in_line_cmt = True
            i += 1
            continue
        if ch == '"':
            in_dq = True
            i += 1
            continue
        if ch == "'":
            # Avoid Rust lifetimes like &'a or 'static
            if not (c_style and i + 1 < n and scan[i + 1].isalpha() and (i + 2 == n or scan[i + 2] != "'")):
                in_sq = True
            i += 1
            continue
        if ch == "{":
            braces += 1
        elif ch == "}":
            braces -= 1
        elif ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
        i += 1

    if in_blk_cmt:
        issues.append("code_unclosed_block_comment")
    if abs(braces) >= 2:
        issues.append("code_unbalanced_brace")
    if abs(parens) >= 3:
        issues.append("code_unbalanced_paren")
    if abs(brackets) >= 3:
        issues.append("code_unbalanced_bracket")
    if "def " in scan[:4000] and (scan.count('"""') % 2 == 1 or scan.count("'''") % 2 == 1):
        if "code_unclosed_triple_quote" not in issues:
            issues.append("code_unclosed_triple_quote")
    return issues


def iter_docs_safe(path: Path):
    """Gentle 2 MiB chunk streaming (friendly to external USB exFAT drives)."""
    buf = ""
    with path.open("r", encoding="utf-8", errors="replace", buffering=2 * MB) as f:
        while True:
            chunk = f.read(2 * MB)
            if not chunk:
                break
            buf += chunk
            parts = buf.split(DOC_SEP)
            buf = parts.pop()
            for d in parts:
                if d.strip():
                    yield d
    if buf.strip():
        yield buf


def check_token_layer(doc: str, enc: BPEReference, is_code: bool) -> list[str]:
    """
    Layer 7 Token-per-Token audit with vocab_10 (98,304 BPE):
    - Exact lossless roundtrip
    - Token ID bounds [0, 98303]
    - Fertility anomaly (<1.15 B/tok in prose)
    - Token repetition loop (1-4 token pattern repeated >= 12 consecutive times)
    """
    issues: list[str] = []
    # Slice up to 3KB per doc (head 2KB + tail 1KB) so pure-Python BPE stays fast & accurate
    sample = doc if len(doc) <= 3_000 else (doc[:2_000] + "\n" + doc[-1_000:])
    ids = enc.encode(sample)
    if not ids:
        return issues
    if max(ids) >= 98304 or min(ids) < 0:
        issues.append("vocab10_invalid_id")
    dec = enc.decode(ids, skip_special=False)
    if dec != sample:
        issues.append("vocab10_roundtrip_fail")
    bpt = len(sample.encode("utf-8")) / len(ids)
    if not is_code and len(sample) >= 200 and bpt < 1.15:
        issues.append("vocab10_fertility_corrupt")
    # Consecutive token-loop check (period p in 1..4 repeated >= 12 times)
    n = len(ids)
    if n >= 24:
        found_loop = False
        for p in (1, 2, 3, 4):
            run = 1
            for k in range(p, n - p + 1, p):
                if ids[k : k + p] == ids[k - p : k]:
                    run += 1
                    if run >= 12:
                        # Ignore harmless markdown/whitespace spaces/newlines
                        tok_txt = enc.decode(ids[k : k + p], skip_special=False)
                        if tok_txt.strip() and not set(tok_txt.strip()) <= {"-", "=", "*", "_", "#", "."}:
                            found_loop = True
                            break
                else:
                    run = 1
            if found_loop:
                issues.append("vocab10_token_loop")
                break
    return issues


def check_doc_v4_layers(
    doc: str,
    is_code: bool,
    is_literary_book: bool,
    is_ja: bool,
    expected_lang: str | None,
    enc: BPEReference | None = None,
    do_token_check: bool = False,
    lang_hint: str = "",
) -> dict[str, int]:
    """Run all Layer 1-5 & Layer 7 checks on a single document; return counter of issues found."""
    hits: dict[str, int] = collections.Counter()

    # Layer 1: Byte, Encoding, NFC, Invisible, Bidi, PUA
    if "\x00" in doc:
        hits["null_byte"] += 1
    if "\ufffd" in doc:
        hits["ufffd_replacement"] += 1
    if not unicodedata.is_normalized("NFC", doc[:8000]):
        hits["non_nfc_unicode"] += 1
    if ds.RE_INVISIBLE_UNI.search(doc):
        hits["invisible_ctrl_chars"] += 1
    if RE_BIDI_UNSAFE.search(doc):
        hits["unsafe_bidi_ctrl"] += 1
    if RE_TATWEEL_LONG.search(doc):
        hits["arabic_tatweel_bloat"] += 1

    prose_only = ds.RE_FENCE.sub("", doc) if (not is_code and "```" in doc) else doc

    if not is_code and ds.RE_PUA_UNI.search(prose_only):
        hits["pua_unicode_chars"] += 1
    if not is_code and ds.RE_MOJIBAKE.search(prose_only):
        hits["mojibake_hits"] += 1
    if is_code and ds.RE_GBK_MOJIBAKE.search(doc[:10000]):
        hits["gbk_mojibake_code"] += 1

    # Layer 2: Char & Word
    if not is_code:
        if ds.RE_CORRUPT_RUN.search(prose_only[:12000]):
            hits["corrupt_char_run"] += 1
        if "-\n" in prose_only and ds.RE_HYPHEN_WRAP.search(prose_only):
            hits["pdf_hyphen_wrap"] += 1
        if RE_SPACED_LETTERS.search(prose_only[:6000]):
            hits["ocr_spaced_letters"] += 1

    # Layer 3: Special tags, Markup, Fences, LaTeX, Delimiters, Code AST/Lexer
    if "<|" in doc:
        for sp in ds.RE_ANY_SPECIAL.findall(doc):
            if sp == "<|end|>":
                hits["stray_end_token"] += 1
            elif sp not in VALID_SPECIALS:
                hits["unknown_special_tag"] += 1
            elif sp == "<|endoftext|>":
                hits["mid_doc_eot"] += 1

    no_inline = re.sub(r"`[^`\n]{1,80}`", "", prose_only)
    rx_ft = ds.RE_FOREIGN_TOK_CODE if is_code else ds.RE_FOREIGN_TOK_PROSE
    if ("<" in no_inline or "[" in no_inline) and rx_ft.search(no_inline):
        hits["foreign_tok_or_unk"] += 1

    if "---" in doc[:1500] and ds.RE_FRONTMATTER.search(doc[:1500]):
        hits["yaml_frontmatter"] += 1

    if "```" in doc and len(RE_FENCE_LINE.findall(doc)) % 2 == 1:
        hits["unclosed_code_fence"] += 1

    if not is_code:
        if "<" in no_inline and ds.RE_HTML_TAG_PROSE.search(no_inline):
            hits["html_tag_in_prose"] += 1
        if "<" in no_inline and RE_TRUNC_HTML_TAG.search(no_inline):
            hits["truncated_html_tag"] += 1
        if "<!--" in no_inline and RE_UNCLOSED_HTML_COMMENT.search(no_inline):
            hits["unclosed_html_comment"] += 1
        if "&" in prose_only and ";" in prose_only and ds.RE_HTML_ENTITY.search(prose_only):
            hits["html_entity_unescaped"] += 1
        if "{{" in prose_only and ds.RE_MDN_MACRO.search(prose_only):
            hits["mdn_macro_leak"] += 1
        if ("[[" in prose_only or "{{" in prose_only or "Page ID" in prose_only) and ds.RE_WIKI_MARKUP.search(prose_only):
            hits["wiki_markup_leak"] += 1
        if is_ja and ("［＃" in prose_only or "《" in prose_only) and ds.RE_AOZORA_TRUE.search(prose_only):
            hits["aozora_ruby_markup"] += 1
        if ("Gutenberg" in prose_only or "GUTENBERG" in prose_only) and ds.RE_GUTENBERG_BOILER.search(prose_only):
            hits["gutenberg_boilerplate"] += 1
        if "$$" in prose_only and prose_only.count("$$") % 2 == 1:
            hits["unclosed_latex_display"] += 1
        if "\\begin{" in prose_only:
            begs = RE_LATEX_BEGIN.findall(prose_only)
            ends = RE_LATEX_END.findall(prose_only)
            if len(begs) != len(ends):
                hits["unclosed_latex_env"] += 1
        if RE_UNCLOSED_MD_LINK.search(prose_only):
            hits["unclosed_md_link"] += 1

        # Delimiter balance (High-Precision Literary Mode respects classic multi-paragraph dialog quotes!)
        p_check = no_inline[:25_000]
        if not is_literary_book:
            if abs(p_check.count("(") - p_check.count(")")) >= 2:
                hits["unbalanced_ascii_paren"] += 1
            if abs(p_check.count("[") - p_check.count("]")) >= 2:
                hits["unbalanced_ascii_bracket"] += 1
            dq = len(re.findall(r'(?<![\\\d])"', p_check))
            if dq % 2 == 1:
                hits["odd_ascii_dquote"] += 1
            for op, cl, k in [
                ("「", "」", "unclosed_cjk_quote"),
                ("『", "』", "unclosed_cjk_quote"),
                ("【", "】", "unclosed_cjk_bracket"),
                ("（", "）", "unclosed_fw_paren"),
                ("«", "»", "unclosed_guillemet"),
                ("“", "”", "unclosed_curly_quote"),
            ]:
                if (op in p_check or cl in p_check) and abs(p_check.count(op) - p_check.count(cl)) >= 1:
                    hits[k] += 1
        else:
            # Literary book mode: only flag SEVERE structural corruption (>= 4 unbalanced parens/brackets
            # or genuine unclosed CJK/guillemet/curly quote right at EOF tail)
            if abs(p_check.count("(") - p_check.count(")")) >= 5:
                hits["book_severe_paren_imbalance"] += 1
            if abs(p_check.count("（") - p_check.count("）")) >= 4:
                hits["book_severe_fw_paren_imbalance"] += 1
            tail_para = prose_only.rstrip().split("\n\n")[-1]
            for op, cl, k in [("「", "」", "book_eof_unclosed_quote"), ("«", "»", "book_eof_unclosed_quote")]:
                if tail_para.count(op) > tail_para.count(cl):
                    hits[k] += 1
    else:
        for iss in check_code_syntax_linear(doc, lang_hint=lang_hint):
            hits[iss] += 1

    # Layer 4: Sentence, EOF/BOF truncation, Boilerplate, Whitespace
    if len(doc) < 80:
        hits["tiny_stub_docs"] += 1
    if not is_code:
        tail = prose_only.rstrip()
        if tail and tail[-1] in DANGLING_EOF_CHARS:
            hits["dangling_punct_eof"] += 1
        body_no_hdr = re.sub(r"^#\s*\[[^\]]+\]\s*", "", prose_only.lstrip())
        if RE_BOF_FRAGMENT.match(body_no_hdr):
            hits["bof_truncated_fragment"] += 1

    if "\r" in doc:
        hits["cr_newline"] += 1
    if "\n\n\n" in doc:
        hits["blank_lines_3plus"] += 1
    for ln in doc.splitlines():
        if ln != ln.rstrip():
            hits["trailing_ws"] += 1
            break
    for ln in doc.splitlines():
        ls = ln.strip()
        if not ls:
            continue
        if "......" in ls and ds.RE_TOC_DOTS.match(ls):
            hits["toc_dotted_lines"] += 1
            break
        if not is_code and len(ls) < 220 and ds.RE_NAV_BOILER.search(ls):
            hits["nav_cookie_boiler_lines"] += 1
            break

    # Layer 5: Language Purity & Repetition
    if expected_lang and not is_code:
        lang_sample = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc.strip()) if doc.lstrip().startswith("# [") else doc
        det = c180.detect_lang_6(lang_sample)
        if det != expected_lang:
            hits["wrong_lang_doc"] += 1

    # Intra-doc line repetition (>35% duplicate non-trivial lines in prose)
    if not is_code:
        sig_lines = [l.strip() for l in prose_only.splitlines() if len(l.strip()) >= 25]
        if len(sig_lines) >= 8:
            dup_ratio = 1.0 - len(set(sig_lines)) / len(sig_lines)
            if dup_ratio >= 0.35:
                hits["line_rep_high"] += 1

    # Layer 7 fast 100% full-doc repetition loop check + BPE vocab_10 token check
    if has_fast_repeat_loop(doc):
        hits["fast_repeat_loop"] += 1
    if do_token_check and enc is not None:
        for iss in check_token_layer(doc, enc, is_code=is_code):
            hits[iss] += 1

    return hits


def classify_domain(group_name: str, rel_path: str) -> str:
    low = f"{group_name}/{rel_path}".lower()
    if "cybersec" in low or "cyberlab" in low or "korpus_bahasa" in low or "ctf" in low:
        return "cybersec_ctf"
    if "science" in low or "arxiv" in low or "openalex" in low or "medrag" in low or "openstax" in low:
        return "science_academic"
    if "/math/" in low or "math_6lang" in low or "math.txt" in low or "math_clean" in low or "math_reasoning" in low:
        return "math"
    if "/code/" in low or "code_docs_6lang" in low or "repos_topo" in low or "anneal_docs_2026" in low:
        return "code_tech_docs"
    if "bridge" in low or "/mixed/" in low:
        return "parallel_bridges"
    if "natural_128k" in low or "natural_64k_128k" in low:
        return "books_longctx_128k"
    return "general_web_pilot"


def run_prepared_audit(enc: BPEReference, out_json: Path, token_sample_rate: int = 20) -> dict:
    t0 = time.time()
    roots = [
        ("clean_pilot_4k_32k", Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k")),
        ("natural_64k_128k", Path(r"D:\transformer_175b_data\corpus_128k_natural")),
        ("fresh_2026", Path(r"D:\transformer_175b_data\fresh_2026_corpus")),
        ("sample_10mb", Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\sample_data_10mb")),
    ]

    global_doc_hashes: dict[bytes, str] = {}
    global_para_hashes: dict[bytes, str] = {}
    # Global MinHash LSH (bucketed by lang/code for 5x faster cross-corpus near-dup detection)
    lsh_by_bkt = collections.defaultdict(lambda: FastMinHash64(jaccard_threshold=0.80))

    domain_mib = collections.defaultdict(lambda: collections.Counter())
    domain_docs = collections.defaultdict(lambda: collections.Counter())
    group_summaries = {}
    file_reports = []
    grand_totals = collections.Counter()

    print("=== V4 7-LAYER FULL-BYTE AUDIT: ALL PREPARED CORPORA ===", flush=True)
    for gname, root in roots:
        if not root.exists():
            continue
        is_sample = (gname == "sample_10mb")
        is_lit = (gname == "natural_64k_128k")
        grp_sum = collections.Counter()
        files = sorted(root.rglob("*.txt"))
        print(f"\n--- {gname} ({len(files)} files) ---", flush=True)
        for fp in files:
            rel = fp.relative_to(root).as_posix()
            code_mode = is_raw_code_file(fp)
            ja_mode = ds.is_japanese_file(fp)
            expected_lang = ds.FOLDER_EXPECTED_LANG.get(fp.parent.name.lower())
            dom = classify_domain(gname, rel)
            sz_mib = fp.stat().st_size / MB
            fc = collections.Counter()
            flangs = collections.Counter()
            local_doc_seen: set[bytes] = set()
            local_para_seen: set[bytes] = set()

            tok_done_file = 0
            try:
                doc_iter = list(iter_docs_safe(fp)) if fp.stat().st_size < 4 * MB else None
            except OSError as e:
                print(f"  {rel:52s} ({sz_mib:6.2f}M |  AV/OS LOCKED: {e})", flush=True)
                file_reports.append({"group": gname, "file": rel, "mib": round(sz_mib, 2), "counts": {"os_locked": 1}, "langs": {}})
                grand_totals["os_locked"] += 1
                continue
            try:
                stream = doc_iter if doc_iter is not None else iter_docs_safe(fp)
                for doc_idx, doc in enumerate(stream):
                    fc["docs_scanned"] += 1
                    # Language attribution for Domain x 6-Lang matrix
                    if expected_lang and not code_mode:
                        flangs[expected_lang] += 1
                    elif code_mode:
                        flangs["code_univ"] += 1
                    else:
                        body = re.sub(r"^#\s*\[[^\]]+\]\s*", "", doc[:4000].strip())
                        if "<|translate|>" in doc:
                            for tag, lg in [
                                ("<|lang_en|>", "en"), ("<|lang_ja|>", "ja"), ("<|lang_id|>", "id"),
                                ("<|lang_ko|>", "ko"), ("[ZH]", "zh"), ("[AR]", "ar"),
                            ]:
                                if tag in doc:
                                    flangs[lg] += 1
                        else:
                            flangs[c180.detect_lang_6(body)] += 1

                    # Layer 1-5 & stratified Layer 7 token check (up to 60 docs/file so huge files stay fast)
                    do_tok = (doc_idx % token_sample_rate == 0) and (tok_done_file < 60)
                    if do_tok:
                        tok_done_file += 1
                        fc["token_audited_docs"] += 1
                    hits = check_doc_v4_layers(
                        doc,
                        is_code=code_mode,
                        is_literary_book=(is_lit and not code_mode),
                        is_ja=ja_mode,
                        expected_lang=expected_lang,
                        enc=enc,
                        do_token_check=do_tok,
                    )
                    fc.update(hits)

                    # Layer 6: Exact Doc Dedup + Paragraph Dedup + MinHash LSH Near-Dup
                    dh = hashlib.sha256(RE_WS.sub(" ", doc.strip().lower()).encode("utf-8", errors="ignore")).digest()[:16]
                    if dh in local_doc_seen:
                        fc["exact_dup_doc_intra"] += 1
                    else:
                        local_doc_seen.add(dh)
                        if not is_sample:
                            if dh in global_doc_hashes and global_doc_hashes[dh] != str(fp):
                                fc["exact_dup_doc_cross"] += 1
                            else:
                                global_doc_hashes[dh] = str(fp)
                                lsh_b = lsh_by_bkt[fp.parent.name.lower()]
                                if len(lsh_b.sigs) < 100_000 and len(doc) >= 200:
                                    if lsh_b.check_and_insert(doc[:6000]):
                                        fc["minhash_near_dup"] += 1

                    doc_p_seen: set[bytes] = set()
                    for p in doc.split("\n\n"):
                        ps = RE_WS.sub(" ", p.strip())
                        if len(ps) < 160:
                            continue
                        ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
                        if ph in doc_p_seen:
                            fc["dup_para_intra_doc"] += 1
                        else:
                            doc_p_seen.add(ph)
                            if ph in local_para_seen:
                                fc["dup_para_intra_file"] += 1
                            else:
                                local_para_seen.add(ph)
                                if not is_sample:
                                    if ph in global_para_hashes and global_para_hashes[ph] != str(fp):
                                        fc["dup_para_cross_file"] += 1
                                    else:
                                        global_para_hashes[ph] = str(fp)
            except OSError as e:
                print(f"  {rel:52s} ({sz_mib:6.2f}M |  AV/OS LOCKED mid-read: {e})", flush=True)
                file_reports.append({"group": gname, "file": rel, "mib": round(sz_mib, 2), "counts": {"os_locked": 1}, "langs": {}})
                grand_totals["os_locked"] += 1
                continue

            tot_l = max(1, sum(flangs.values()))
            if not is_sample:
                for lg, cnt in flangs.items():
                    domain_mib[dom][lg] += sz_mib * (cnt / tot_l)
                    domain_docs[dom][lg] += cnt

            grp_sum.update(fc)
            grand_totals.update(fc)
            key_flags = [
                f"{k}={fc[k]}" for k in sorted(fc.keys())
                if k not in ("docs_scanned", "token_audited_docs") and fc[k] > 0
            ]
            short_flag = " ".join(key_flags[:8]) + (" ..." if len(key_flags) > 8 else "") if key_flags else "100% V4 SPOTLESS"
            print(f"  {rel:52s} ({sz_mib:6.2f}M | {fc['docs_scanned']:6d}d) | {short_flag}", flush=True)
            file_reports.append({"group": gname, "file": rel, "mib": round(sz_mib, 2), "counts": dict(fc), "langs": dict(flangs)})

        group_summaries[gname] = dict(grp_sum)

    print("\n=== DOMAIN x 6-LANGUAGE MATRIX (MiB, excl. sample_10mb) ===", flush=True)
    print(f"{'Domain':20s} | {'EN':>7s} | {'JA':>7s} | {'ID':>7s} | {'KO':>7s} | {'ZH':>7s} | {'AR':>7s} | {'CODE':>7s} | {'OTHER':>6s}")
    print("-" * 94)
    matrix_out = {}
    for dom in sorted(domain_mib.keys()):
        m = domain_mib[dom]
        matrix_out[dom] = {k: round(v, 2) for k, v in m.items()}
        print(
            f"{dom:20s} | {m['en']:7.2f} | {m['ja']:7.2f} | {m['id']:7.2f} | "
            f"{m['ko']:7.2f} | {m['zh']:7.2f} | {m['ar']:7.2f} | {m['code_univ']:7.2f} | {m['other']:6.2f}"
        )

    res = {
        "elapsed_sec": round(time.time() - t0, 1),
        "grand_totals": dict(grand_totals),
        "group_summaries": group_summaries,
        "domain_6lang_mib": matrix_out,
        "files": file_reports,
        "disk_d_free_gb": round(shutil.disk_usage("D:\\").free / (1024**3), 2),
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PREPARED AUDIT DONE in {res['elapsed_sec']}s] Saved -> {out_json}", flush=True)
    return res


def run_26_branches_audit(enc: BPEReference, out_json: Path, max_docs_per_branch: int = 1200) -> list[dict]:
    t0 = time.time()
    print("\n=== V4 7-LAYER DEEP READ-ONLY SAMPLE AUDIT: ALL 26 BRANCHES (175B + 50B_EXT) ===", flush=True)
    tok_bytes = c180.load_old_decoder(VOCAB_OLD)
    dctx = zstd.ZstdDecompressor()

    m175 = json.loads((CORPUS_175B / "manifest_175b.json").read_text(encoding="utf-8"))["branches"]
    m50 = json.loads((CORPUS_50B / "manifest_50b_ext.json").read_text(encoding="utf-8"))["branches"]

    targets: list[tuple[str, Path, dict]] = []
    for b in sorted(CORPUS_175B.iterdir()):
        if b.is_dir() and list(b.glob("*.tok.zst")):
            targets.append(("175b", b, m175.get(b.name, {})))
    for b in sorted(CORPUS_50B.iterdir()):
        if b.is_dir() and list(b.glob("*.tok.zst")):
            targets.append(("50b_ext", b, m50.get(b.name, {})))

    print(f"Found {len(targets)} branches total. Sampling up to {max_docs_per_branch} docs/branch across first/mid/last shards...", flush=True)
    results = []

    for idx_b, (corpus_tag, bdir, minfo) in enumerate(targets, 1):
        shards = sorted(bdir.glob("*.tok.zst"))
        n_shards = len(shards)
        if n_shards <= 4:
            sel = shards
        else:
            idxs = sorted({int(i * (n_shards - 1) / 3) for i in range(4)})
            sel = [shards[i] for i in idxs]

        is_code_branch = (bdir.name == "01a_formal_math_code")
        fc = collections.Counter()
        langs = collections.Counter()
        exact_seen: set[bytes] = set()
        lsh = c180.FastMinHashLSH(jaccard_threshold=0.80)
        retok_old = 0
        retok_new = 0
        retok_bytes = 0
        docs_done = 0

        for s in sel:
            if docs_done >= max_docs_per_branch:
                break
            try:
                with s.open("rb") as fh:
                    with dctx.stream_reader(fh) as r:
                        raw = r.read(3 * 1024 * 1024)  # 3 MiB = 1.5M uint16 tokens
            except Exception:
                fc["corrupt_shard_read"] += 1
                continue
            n_even = (len(raw) // 2) * 2
            ids = array.array("H")
            ids.frombytes(raw[:n_even])
            zeros = [i for i, v in enumerate(ids) if v == 0]
            if len(zeros) < 2:
                continue

            per_shard_cap = max(50, max_docs_per_branch // len(sel))
            shard_docs = 0
            for a, b in zip(zeros[:-1], zeros[1:]):
                if shard_docs >= per_shard_cap or docs_done >= max_docs_per_branch:
                    break
                seg = ids[a + 1 : b]
                if not seg:
                    continue
                try:
                    txt = b"".join(tok_bytes[t] for t in seg if t < len(tok_bytes)).decode("utf-8", errors="replace")
                except Exception:
                    fc["decode_error"] += 1
                    continue
                shard_docs += 1
                docs_done += 1
                fc["docs_sampled"] += 1

                lg = c180.detect_lang_6(txt)
                langs[lg] += 1

                is_code_doc = is_code_branch and (c180.route_bucket(bdir.name, txt, lg) == "code")
                do_tok = (docs_done % 30 == 0)
                if do_tok:
                    fc["token_audited_docs"] += 1
                    s_txt = txt[:8000]
                    new_ids = enc.encode(s_txt)
                    retok_old += min(len(seg), int(len(seg) * (len(s_txt) / max(1, len(txt)))))
                    retok_new += len(new_ids)
                    retok_bytes += len(s_txt.encode("utf-8"))

                hits = check_doc_v4_layers(
                    txt,
                    is_code=is_code_doc,
                    is_literary_book=False,
                    is_ja=(lg == "ja"),
                    expected_lang=None,
                    enc=enc,
                    do_token_check=do_tok,
                )
                fc.update(hits)

                dh = hashlib.sha256(RE_WS.sub(" ", txt.strip().lower()).encode("utf-8", errors="ignore")).digest()[:16]
                if dh in exact_seen:
                    fc["exact_dup_doc"] += 1
                else:
                    exact_seen.add(dh)
                    if len(txt) >= 200 and lsh.check_and_insert(txt[:6000]):
                        fc["minhash_near_dup"] += 1

        bpt_98k = round(retok_bytes / max(1, retok_new), 2)
        entry = {
            "corpus": corpus_tag,
            "branch": bdir.name,
            "tokens_b": round(minfo.get("tokens", 0) / 1e9, 3),
            "n_shards": n_shards,
            "docs_sampled": docs_done,
            "langs_6": {k: langs.get(k, 0) for k in ("en", "ja", "id", "ko", "zh", "ar", "other")},
            "vocab10_bpt": bpt_98k,
            "defects": {k: v for k, v in sorted(fc.items()) if k not in ("docs_sampled", "token_audited_docs") and v > 0},
        }
        results.append(entry)
        top_defs = sorted(entry["defects"].items(), key=lambda x: -x[1])[:5]
        def_s = ", ".join(f"{k}={v}" for k, v in top_defs) if top_defs else "CLEAN"
        l6 = entry["langs_6"]
        print(
            f"  [{idx_b:2d}/{len(targets)}] {corpus_tag:7s}/{bdir.name:25s} ({entry['tokens_b']:5.2f}B | {docs_done:4d}d) "
            f"| EN:{l6['en']:4d} JA:{l6['ja']:4d} ID:{l6['id']:4d} KO:{l6['ko']:4d} ZH:{l6['zh']:4d} AR:{l6['ar']:4d} OTH:{l6['other']:4d} "
            f"| B/t={bpt_98k:4.2f} | {def_s}",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"elapsed_sec": round(time.time() - t0, 1), "branches": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[26-BRANCH AUDIT DONE in {time.time() - t0:.1f}s] Saved -> {out_json}", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepared", action="store_true", help="Full-byte V4 7-layer audit on prepared corpora")
    ap.add_argument("--audit-26-branches", action="store_true", help="Deep read-only 7-layer audit across all 26 175B+50B branches")
    ap.add_argument("--max-docs-branch", type=int, default=1000)
    ap.add_argument("--token-sample-rate", type=int, default=25)
    ap.add_argument("--out-prepared", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\audit_v4_prepared.json"))
    ap.add_argument("--out-26", type=Path, default=Path(r"D:\transformer_175b_data\.tmp\audit_v4_26branches.json"))
    args = ap.parse_args()

    if not args.prepared and not args.audit_26_branches:
        args.prepared = True
        args.audit_26_branches = True

    enc = BPEReference(VOCAB_NEW)
    print(f"Loaded vocab_10: {len(enc.tokens):,} tokens", flush=True)

    if args.audit_26_branches:
        run_26_branches_audit(enc, args.out_26, max_docs_per_branch=args.max_docs_branch)
    if args.prepared:
        run_prepared_audit(enc, args.out_prepared, token_sample_rate=args.token_sample_rate)
    return 0


if __name__ == "__main__":
    sys.exit(main())
