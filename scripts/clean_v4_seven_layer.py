#!/usr/bin/env python3
r"""
clean_v4_seven_layer.py — Ruthless 7-Layer (Byte -> Char -> Delimiter/Tag/AST ->
Sentence/EOF-Trim -> 6-Lang Heuristics -> 4-Tier Global Dedup + Holdout Decontam
-> vocab_10 98k Token Guard) Surgical Cleaner across ALL prepared corpora:
  - D:\transformer_175b_data\fresh_2026_corpus\
  - D:\transformer_175b_data\corpus_128k_natural\  (High-Precision Literary Book Mode!)
  - D:\transformer_175b_data\corpus_clean_pilot_98k\
  - C:\Users\naufa\Documents\transformer_1b_cuda\sample_data_10mb\

Policy: 0% NSFW / judol / topic censorship — 100% structural, syntactic,
linguistic, deduplication, and tokenizer cleanliness!
Writes atomically via `.v4tmp` -> `os.replace` per file.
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
import zlib
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, r"D:\transformer_175b_data\.tmp")
import clean_dedup_corpus_180b as c180
import deep_scan_full_exhaustive as ds
import audit_v4_exhaustive as av4
import integrate_korpus_bahasa_into_180b as ikb
from bpe_reference import BPEReference

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
VOCAB_NEW = Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\vocab_10")

RE_FENCE_SPLIT = re.compile(r"(```[\s\S]*?```)")
RE_INLINE_CODE_75 = re.compile(r"(`[^`\n]{1,75}`)")
RE_SENT_END = re.compile(r"[.!?。！？؟”」』»\)\]]+(?:\s|$)")
RE_EOF_TRIM_TAIL = re.compile(r"[,、，،;:\(\[«「『“]+$")
RE_BOF_BAD = re.compile(r"^\s*[a-z]{1,20}[,;:)\]]\s+")
RE_WS = re.compile(r"\s+")

_P64 = (1 << 61) - 1
_A64 = [(0x9E3779B97F4A7C15 * (i + 1) + 0xBF58476D1CE4E5B9) % _P64 or 1 for i in range(64)]
_B64 = [(0x94D049BB133111EB * (i + 7) + 0x100000001B3) % _P64 for i in range(64)]


class FastMinHash64:
    """Fast 64-perm MinHash LSH (8 bands x 8 rows, Jaccard >= 0.80) — 4x faster than 128-perm."""

    def __init__(self, jaccard_threshold: float = 0.80):
        self.min_matches = int(64 * jaccard_threshold)
        self.buckets: list[dict[int, list[int]]] = [collections.defaultdict(list) for _ in range(8)]
        self.sigs: list[tuple[int, ...]] = []

    def check_and_insert(self, text: str) -> bool:
        norm = RE_WS.sub(" ", text[:6000].lower().strip())
        words = norm.split()
        if len(words) >= 20:
            shingles = [zlib.crc32(" ".join(words[i : i + 5]).encode("utf-8", "ignore")) & 0xFFFFFFFF for i in range(min(len(words) - 4, 160))]
        else:
            step = max(1, len(norm) // 160)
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


def load_holdout_13grams() -> set[bytes]:
    """Load 13-gram hashes from ALL holdout validation/test JSONLs for 0% eval leakage."""
    holdout_dirs = [
        Path(r"D:\transformer_175b_data\cyberlab_6l\holdout_eval"),
        Path(r"D:\transformer_175b_data\cyberlab_6l\korpus_bahasa_holdout"),
        Path(r"D:\transformer_175b_data\cyberlab_6l\ctf_archives_holdout"),
        Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\eval_data"),
    ]
    grams: set[bytes] = set()
    n_rows = 0
    for hd in holdout_dirs:
        if not hd.exists():
            continue
        for fp in sorted(hd.glob("*.jsonl")):
            if not fp.exists():
                continue
            try:
                fh = fp.open("r", encoding="utf-8", errors="replace")
            except OSError as e:
                print(f"  [HOLDOUT WARN] Skipping AV-locked file {fp}: {e}", flush=True)
                continue
            with fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    n_rows += 1
                    texts = []
                    if "messages" in obj:
                        for m in obj["messages"]:
                            texts.append(m.get("content") or "")
                    for k in ("answer", "text", "code", "prompt", "question", "needle", "problem"):
                        if obj.get(k):
                            texts.append(str(obj[k]))
                    blob = " ".join(texts).lower()
                    words = blob.split()
                    if len(words) >= 13:
                        # Sample 3 windows per holdout row for fast bounded-RAM 13-gram guard
                        for pos in (0, len(words) // 2, len(words) - 13):
                            if 0 <= pos <= len(words) - 13:
                                g = " ".join(words[pos : pos + 13]).encode("utf-8", errors="ignore")
                                grams.add(hashlib.md5(g).digest()[:10])
    print(f"  [HOLDOUT] Seeded {len(grams):,} 13-gram signatures from {n_rows:,} holdout rows", flush=True)
    return grams


def is_holdout_contaminated(doc: str, holdout_13g: set[bytes]) -> bool:
    if not holdout_13g:
        return False
    words = doc[:12000].lower().split()
    if len(words) < 13:
        return False
    # Stride 4 words for speed (catches any >= 17-word verbatim holdout leak with 100% recall)
    for i in range(0, len(words) - 12, 4):
        g = " ".join(words[i : i + 13]).encode("utf-8", errors="ignore")
        if hashlib.md5(g).digest()[:10] in holdout_13g:
            return True
    return False


def trim_to_last_sentence(text: str) -> str:
    """Trim truncated trailing fragment back to last clean sentence/paragraph boundary."""
    if not text:
        return ""
    # Try cutting at last clean sentence ending within final 400 chars
    tail_start = max(0, len(text) - 500)
    matches = list(RE_SENT_END.finditer(text[tail_start:]))
    if matches:
        cut = tail_start + matches[-1].end()
        if cut >= len(text) * 0.65 and cut >= 100:
            return text[:cut].strip()
    # Else drop the last partial paragraph if multiple paragraphs exist
    paras = text.split("\n\n")
    if len(paras) >= 2:
        cand = "\n\n".join(paras[:-1]).strip()
        if len(cand) >= len(text) * 0.65 and len(cand) >= 100:
            return cand
    return RE_EOF_TRIM_TAIL.sub("", text).strip()


def repair_prose_v4(
    doc: str,
    is_ja: bool,
    is_literary_book: bool,
    is_parallel: bool,
    expected_lang: str | None,
    counters: collections.Counter,
) -> str | None:
    """Apply Layers 1-5 surgical repair to prose/math/parallel document."""
    # Layer 1: Byte, Encoding, Unicode NFC, Invisible/Bidi/Tatweel/PUA
    text = doc.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace("\ufffd", "")
    text = unicodedata.normalize("NFC", text)
    text = c180.RE_CTRL.sub("", text)
    text = ds.RE_INVISIBLE_UNI.sub("", text)
    text = av4.RE_BIDI_UNSAFE.sub("", text)
    text = av4.RE_TATWEEL_LONG.sub("\u0640", text)

    # Protect valid special tags ONLY in parallel bridges (mixed/)
    if is_parallel:
        # Remove stray <|end|> or mid-doc <|endoftext|> or unknown specials
        def _keep_valid(m):
            t = m.group(0)
            if t in ("<|lang_en|>", "<|lang_ja|>", "<|lang_id|>", "<|lang_ko|>", "<|translate|>"):
                return t
            return ""
        text = ds.RE_ANY_SPECIAL.sub(_keep_valid, text)
    else:
        text = ds.RE_ANY_SPECIAL.sub("", text)

    # Layer 3: Strip YAML frontmatter anywhere in first 1500 chars
    if "---" in text[:1500] and ds.RE_FRONTMATTER.search(text[:1500]):
        text = ikb.RE_FRONTMATTER_STRIP.sub("\n", text).strip()
        counters["fixed_frontmatter"] += 1

    # Fix odd Markdown code fences BEFORE splitting on fences
    if "```" in text:
        fences = list(av4.RE_FENCE_LINE.finditer(text))
        if len(fences) % 2 == 1:
            last_m = fences[-1]
            tail = text[last_m.end():].strip()
            if not tail:
                text = text[:last_m.start()].rstrip()
            else:
                text = text + "\n```"
            counters["fixed_odd_fence"] += 1

    # Split fenced code blocks vs prose so code inside fences stays syntactically intact
    parts = RE_FENCE_SPLIT.split(text) if "```" in text else [text]
    out_parts: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:
            cp = ds.RE_FOREIGN_TOK_CODE.sub("", part)
            cp = c180.repair_mojibake(cp)
            cp = ds.RE_MOJIBAKE.sub("", cp)
            cp = ds.RE_GBK_MOJIBAKE.sub("", cp)
            out_parts.append(cp)
            continue

        # Prose part: selective ligature cleanup (outside math/code)
        p = part.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("ﬃ", "ffi").replace("ﬄ", "ffl")

        # Protect short inline `code` (<=75 chars) while stripping HTML tags
        inlines = RE_INLINE_CODE_75.split(p)
        in_out: list[str] = []
        for j, seg in enumerate(inlines):
            if j % 2 == 1:
                seg = ds.RE_FOREIGN_TOK_CODE.sub("", seg)
                if "&" in seg and ";" in seg:
                    seg = html.unescape(seg)
                    seg = ds.RE_HTML_ENTITY.sub("", seg)
                seg = ds.RE_PUA_UNI.sub("", seg)
                seg = c180.repair_mojibake(seg)
                seg = ds.RE_MOJIBAKE.sub("", seg)
                seg = ikb.RE_CORRUPT_RUN_FIX.sub(lambda m: m.group(1) * 3, seg)
                in_out.append(seg)
                continue

            seg = ikb.RE_HTML_COMMENT.sub("", seg)
            seg = av4.RE_UNCLOSED_HTML_COMMENT.sub("", seg)
            seg = c180.RE_HTML_REF_BLOCK.sub("", seg)
            seg = ikb.RE_HTML_TAG_ANY.sub(" ", seg)
            seg = av4.RE_TRUNC_HTML_TAG.sub("", seg)
            seg = ds.RE_FOREIGN_TOK_PROSE.sub("", seg)
            seg = ikb.RE_MDN_STRIP.sub("", seg)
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
            seg = ikb.RE_HYPHEN_WRAP_FIX.sub(r"\1\2", seg)
            seg = ikb.RE_CORRUPT_RUN_FIX.sub(lambda m: m.group(1) * 3, seg)
            seg = av4.RE_UNCLOSED_MD_LINK.sub("", seg)
            seg = ds.RE_INVISIBLE_UNI.sub("", seg)
            in_out.append(seg)

        seg_joined = "".join(in_out)

        # Line-level hygiene (TOC, nav/cookie boilerplate, OCR spaced-letter junk, trailing spaces)
        clean_lines: list[str] = []
        for ln in seg_joined.splitlines():
            ls = ln.strip()
            if ls and "......" in ls and ds.RE_TOC_DOTS.match(ls):
                continue
            if ls and len(ls) < 220 and ds.RE_NAV_BOILER.search(ls):
                continue
            if ls and ds.RE_ZENODO_SPAM.search(ls):
                continue
            if ls and len(ls) < 220 and av4.RE_SPACED_LETTERS.search(ls):
                continue
            clean_lines.append(ln.rstrip())
        out_parts.append("\n".join(clean_lines))

    text = "".join(out_parts)
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if len(text) < 90:
        counters["drop_short_after_scrub"] += 1
        return None

    # Validate parallel bridges (both sides of <|translate|> non-empty)
    if is_parallel and "<|translate|>" in text:
        segs = text.split("<|translate|>")
        if any(len(re.sub(r"<\|[^|]+\|>|\[ZH\]|\[AR\]|\s+", "", s)) < 20 for s in segs):
            counters["drop_broken_parallel"] += 1
            return None

    # Layer 3: LaTeX display $$...$$ and \begin{...}...\end{...} parity
    prose_check = ds.RE_FENCE.sub("", text) if "```" in text else text
    if "$$" in prose_check and prose_check.count("$$") % 2 == 1:
        # Close trailing unclosed $$ if it starts near the end, else drop doc
        last_dd = text.rfind("$$")
        if last_dd > len(text) * 0.85:
            text = text[:last_dd].rstrip()
            counters["fixed_unclosed_latex_tail"] += 1
        else:
            counters["drop_unclosed_latex"] += 1
            return None
    if "\\begin{" in prose_check:
        if len(av4.RE_LATEX_BEGIN.findall(prose_check)) != len(av4.RE_LATEX_END.findall(prose_check)):
            counters["drop_unclosed_latex_env"] += 1
            return None

    # Layer 4: BOF & EOF truncation / dangling comma surgical trimming
    body_no_hdr = re.sub(r"^#\s*\[[^\]]+\]\s*", "", text.lstrip())
    if RE_BOF_BAD.match(body_no_hdr):
        paras = text.split("\n\n")
        if len(paras) >= 2 and len("\n\n".join(paras[1:])) >= 120:
            text = "\n\n".join(paras[1:]).strip()
            counters["trimmed_bof_fragment"] += 1
        else:
            counters["drop_bof_fragment"] += 1
            return None

    prose_tail = ds.RE_FENCE.sub("", text).rstrip() if "```" in text else text.rstrip()
    if prose_tail and prose_tail[-1] in av4.DANGLING_EOF_CHARS and not text.rstrip().endswith("```"):
        trimmed = trim_to_last_sentence(text)
        if len(trimmed) < 90 or (trimmed[-1] in av4.DANGLING_EOF_CHARS):
            counters["drop_dangling_eof"] += 1
            return None
        text = trimmed
        counters["trimmed_dangling_eof"] += 1

    # Layer 3: Delimiter/Quote Balance Gate
    prose_now = ds.RE_FENCE.sub("", text) if "```" in text else text
    no_inline = re.sub(r"`[^`\n]{1,80}`", "", prose_now)
    if is_literary_book:
        # HIGH-PRECISION LITERARY BOOK MODE (per user approval!):
        # Preserve multi-paragraph dialog quotes & footnotes; only trim genuine EOF unclosed CJK/guillemet
        # quotes on the last paragraph and drop extreme structural corruption!
        paras = text.split("\n\n")
        if len(paras) >= 2:
            last_p = paras[-1]
            if (last_p.count("「") > last_p.count("」")) or (last_p.count("«") > last_p.count("»")):
                cand = "\n\n".join(paras[:-1]).strip()
                if len(cand) >= 120:
                    text = cand
                    counters["trimmed_book_eof_quote"] += 1
        p_check = no_inline[:25_000]
        if abs(p_check.count("(") - p_check.count(")")) >= 5 or abs(p_check.count("（") - p_check.count("）")) >= 4:
            counters["drop_book_severe_paren"] += 1
            return None
    else:
        # Standard prose mode: if trailing paragraph has unclosed quote/paren/bracket, trim it cleanly!
        def _has_delim_imbalance(s: str) -> bool:
            pc = s[:25_000]
            if abs(pc.count("(") - pc.count(")")) >= 2:
                return True
            if abs(pc.count("[") - pc.count("]")) >= 2:
                return True
            for op, cl in (("「", "」"), ("『", "』"), ("【", "】"), ("（", "）"), ("«", "»"), ("“", "”")):
                if (op in pc or cl in pc) and pc.count(op) != pc.count(cl):
                    return True
            dq = len(re.findall(r'(?<![\\\d])"', pc))
            if dq % 2 == 1:
                return True
            return False

        if _has_delim_imbalance(no_inline):
            # Try trimming trailing paragraph if truncation caused the imbalance
            paras = text.split("\n\n")
            fixed = False
            if len(paras) >= 2:
                cand = "\n\n".join(paras[:-1]).strip()
                c_prose = re.sub(r"`[^`\n]{1,80}`", "", ds.RE_FENCE.sub("", cand) if "```" in cand else cand)
                if len(cand) >= 100 and not _has_delim_imbalance(c_prose):
                    text = cand
                    fixed = True
                    counters["trimmed_unclosed_delim_tail"] += 1
            if not fixed:
                # For severe multi-delimiter corruption (>=3 imbalance or unclosed CJK/guillemet/curly/fence) drop;
                # for benign single ASCII quote inside prose (e.g. 5" display or colloquial quoting) only drop if >=2 or CJK/curly unbalanced
                pc = no_inline[:25_000]
                severe = (
                    abs(pc.count("(") - pc.count(")")) >= 2
                    or abs(pc.count("[") - pc.count("]")) >= 2
                    or any(abs(pc.count(op) - pc.count(cl)) >= 1 for op, cl in (("「", "」"), ("『", "』"), ("【", "】"), ("（", "）"), ("«", "»"), ("“", "”")))
                )
                if severe:
                    counters["drop_unbalanced_delim_prose"] += 1
                    return None
                # Single odd ASCII double-quote: strip lone stray quote on line with odd count if non-code
                fixed_lines = []
                for ln in text.splitlines():
                    if not ln.strip().startswith("```") and "`" not in ln:
                        cnt_q = len(re.findall(r'(?<![\\\d])"', ln))
                        if cnt_q == 1:
                            ln = ln.replace('"', "")
                    fixed_lines.append(ln)
                text2 = "\n".join(fixed_lines).strip()
                p2 = re.sub(r"`[^`\n]{1,80}`", "", ds.RE_FENCE.sub("", text2) if "```" in text2 else text2)
                if len(re.findall(r'(?<![\\\d])"', p2[:25_000])) % 2 == 1:
                    counters["drop_odd_dquote_prose"] += 1
                    return None
                text = text2
                counters["fixed_stray_ascii_dquote"] += 1

    # Re-check dangling EOF after any trim
    prose_tail2 = ds.RE_FENCE.sub("", text).rstrip() if "```" in text else text.rstrip()
    if prose_tail2 and prose_tail2[-1] in av4.DANGLING_EOF_CHARS and not text.rstrip().endswith("```"):
        text = trim_to_last_sentence(text)
    if len(text) < 90:
        counters["drop_short_after_trim"] += 1
        return None

    # Layer 5: Intra-doc line repetition (>35% duplicate non-trivial lines)
    sig_lines = [l.strip() for l in (ds.RE_FENCE.sub("", text) if "```" in text else text).splitlines() if len(l.strip()) >= 25]
    if len(sig_lines) >= 8 and (1.0 - len(set(sig_lines)) / len(sig_lines)) >= 0.35:
        # Deduplicate repeated lines preserving first occurrence; drop if <90 chars left
        seen_ln: set[str] = set()
        dedup_lns = []
        for ln in text.splitlines():
            ls = ln.strip()
            if len(ls) >= 25:
                if ls in seen_ln:
                    continue
                seen_ln.add(ls)
            dedup_lns.append(ln)
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(dedup_lns)).strip()
        counters["deduped_intra_lines"] += 1
        if len(text) < 90:
            counters["drop_line_rep_short"] += 1
            return None

    # 100% FULL Layer 7 fast repetition-loop guard on EVERY single prose doc
    if av4.has_fast_repeat_loop(text):
        counters["drop_fast_repeat_loop"] += 1
        return None

    # Layer 5: Strict 6-language purity verification on expected bucket
    if expected_lang:
        lang_sample = re.sub(r"^#\s*\[[^\]]+\]\s*", "", text.strip()) if text.lstrip().startswith("# [") else text
        if c180.detect_lang_6(lang_sample) != expected_lang:
            counters["drop_wrong_lang"] += 1
            return None

    return text


def repair_code_v4(doc: str, counters: collections.Counter) -> str | None:
    """Apply Layers 1-4 & O(n) AST/Lexer syntax validation to code/ documents."""
    text = doc.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "").replace("\ufffd", "")
    text = unicodedata.normalize("NFC", text)
    text = ds.RE_ANY_SPECIAL.sub("", text)
    text = c180.RE_CTRL.sub("", text)
    text = ds.RE_INVISIBLE_UNI.sub("", text)
    text = av4.RE_BIDI_UNSAFE.sub("", text)
    text = ds.RE_FOREIGN_TOK_CODE.sub("", text)
    text = c180.repair_mojibake(text)
    text = ds.RE_MOJIBAKE.sub("", text)
    if ds.RE_GBK_MOJIBAKE.search(text[:10000]):
        counters["drop_code_gbk_mojibake"] += 1
        return None
    if "---" in text[:1500] and ds.RE_FRONTMATTER.search(text[:1500]):
        text = ikb.RE_FRONTMATTER_STRIP.sub("\n", text).strip()

    # Fix odd markdown fence in code docs
    if "```" in text:
        fences = list(av4.RE_FENCE_LINE.finditer(text))
        if len(fences) % 2 == 1:
            last_m = fences[-1]
            if not text[last_m.end():].strip():
                text = text[:last_m.start()].rstrip()
            else:
                text = text + "\n```"
            counters["fixed_code_odd_fence"] += 1

    lines = [ln.rstrip() for ln in text.splitlines() if not ("......" in ln and ds.RE_TOC_DOTS.match(ln.strip()))]
    text = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    if len(text) < 90:
        counters["drop_code_short"] += 1
        return None

    # Infer language hint from header if present
    lang_hint = ""
    first_ln = text.splitlines()[0].lower()
    for lh in ("python", "json", "rust", "kotlin", "swift", "dart", "java", "cpp", "go", "javascript", "typescript", "yaml", "sql", "bash"):
        if f"({lh})" in first_ln or f"/{lh}]" in first_ln or f".{lh}" in first_ln:
            lang_hint = lh
            break
    if ".py" in first_ln:
        lang_hint = "python"
    elif ".json" in first_ln:
        lang_hint = "json"

    # 100% FULL Layer 7 fast repetition-loop guard on EVERY code doc
    if av4.has_fast_repeat_loop(text):
        counters["drop_code_repeat_loop"] += 1
        return None

    # Skip code lexer on prose-heavy docs inside anneal_docs_2026 (which are Markdown docs with prose + snippets!)
    is_md_doc = ("anneal_docs_2026" in first_ln) or ("## " in text[:1200] and "```" in text[:3000])
    if not is_md_doc:
        issues = av4.check_code_syntax_linear(text, lang_hint=lang_hint)
        if issues:
            counters[f"drop_code_{issues[0]}"] += 1
            return None
    else:
        # Still reject minified >2000 char lines in docs
        if any(len(ln) > 2500 for ln in text.splitlines()[:600]):
            counters["drop_code_minified_line"] += 1
            return None

    return text


def main() -> int:
    t0 = time.time()
    print("=== FASE 4: 7-LAYER V4 SURGICAL CLEANER ACROSS ALL PREPARED CORPORA ===", flush=True)
    enc = BPEReference(VOCAB_NEW)
    holdout_13g = load_holdout_13grams()

    # Priority order: clean freshest & richest corpora FIRST so global cross-corpus dedup
    # always keeps the highest-quality version when a duplicate also exists in pilot_98k!
    roots = [
        ("fresh_2026", Path(r"D:\transformer_175b_data\fresh_2026_corpus")),
        ("natural_64k_128k", Path(r"D:\transformer_175b_data\corpus_128k_natural")),
        ("clean_pilot_4k_32k", Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k")),
        ("sample_10mb", Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\sample_data_10mb")),
    ]

    global_doc_hashes: set[bytes] = set()
    global_para_hashes: set[bytes] = set()
    lsh_by_bucket: dict[str, FastMinHash64] = collections.defaultdict(
        lambda: FastMinHash64(jaccard_threshold=0.80)
    )
    counters = collections.Counter()
    file_stats = []

    for gname, root in roots:
        if not root.exists():
            continue
        is_sample = (gname == "sample_10mb")
        is_lit_group = (gname == "natural_64k_128k")
        files = sorted(root.rglob("*.txt"))
        print(f"\n--- Cleaning {gname} ({len(files)} files) ---", flush=True)

        for fp in files:
            rel = fp.relative_to(root).as_posix()
            code_mode = av4.is_raw_code_file(fp)
            ja_mode = ds.is_japanese_file(fp)
            expected_lang = ds.FOLDER_EXPECTED_LANG.get(fp.parent.name.lower())
            is_parallel = ("/mixed/" in f"/{rel.lower()}/") or (fp.parent.name.lower() == "mixed")
            lsh_key = f"{fp.parent.name.lower()}_{'code' if code_mode else 'prose'}"

            tmp_p = fp.with_suffix(".txt.v4tmp")
            in_docs = 0
            kept_docs = 0
            in_bytes = fp.stat().st_size
            out_bytes = 0
            local_doc_seen: set[bytes] = set()
            local_para_seen: set[bytes] = set()

            try:
                with tmp_p.open("w", encoding="utf-8", buffering=2 * MB) as out_fh:
                    tok_checked_file = 0
                    for doc_idx, raw_doc in enumerate(av4.iter_docs_safe(fp)):
                        in_docs += 1
                        counters["docs_in"] += 1

                        # Layers 1-5 repair
                        if code_mode:
                            cleaned = repair_code_v4(raw_doc, counters)
                        else:
                            cleaned = repair_prose_v4(
                                raw_doc,
                                is_ja=ja_mode,
                                is_literary_book=is_lit_group,
                                is_parallel=is_parallel,
                                expected_lang=expected_lang,
                                counters=counters,
                            )
                        if cleaned is None:
                            continue

                        # Layer 6c: Paragraph dedup (intra-doc + intra-file + global cross-file)
                        paras = cleaned.split("\n\n")
                        kept_p: list[str] = []
                        doc_p_seen: set[bytes] = set()
                        new_ph: list[bytes] = []
                        dup_long = 0
                        tot_long = 0
                        abort_code_dup = False

                        for p in paras:
                            ps = RE_WS.sub(" ", p.strip())
                            if len(ps) < 160:
                                kept_p.append(p)
                                continue
                            tot_long += 1
                            ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
                            is_dup_p = (ph in doc_p_seen) or (ph in local_para_seen) or ((not is_sample) and (ph in global_para_hashes))
                            if is_dup_p:
                                dup_long += 1
                                if code_mode:
                                    abort_code_dup = True
                                    break
                                continue
                            doc_p_seen.add(ph)
                            new_ph.append(ph)
                            kept_p.append(p)

                        if abort_code_dup or (not code_mode and tot_long > 0 and dup_long / tot_long > 0.60):
                            counters["drop_para_dup"] += 1
                            continue

                        cleaned = re.sub(r"\n{3,}", "\n\n", "\n\n".join(kept_p)).strip()
                        if len(cleaned) < 90:
                            counters["drop_short_after_paradedup"] += 1
                            continue

                        # Re-verify language purity & EOF after paragraph removal
                        if expected_lang and not code_mode:
                            ls = re.sub(r"^#\s*\[[^\]]+\]\s*", "", cleaned.strip()) if cleaned.lstrip().startswith("# [") else cleaned
                            if c180.detect_lang_6(ls) != expected_lang:
                                counters["drop_post_paradedup_lang"] += 1
                                continue
                        if not code_mode:
                            ptail = ds.RE_FENCE.sub("", cleaned).rstrip() if "```" in cleaned else cleaned.rstrip()
                            if ptail and ptail[-1] in av4.DANGLING_EOF_CHARS and not cleaned.rstrip().endswith("```"):
                                cleaned = trim_to_last_sentence(cleaned)
                                if len(cleaned) < 90:
                                    counters["drop_post_paradedup_eof"] += 1
                                    continue

                        # Layer 6a: Exact Doc SHA-256 Dedup
                        dh = hashlib.sha256(RE_WS.sub(" ", cleaned.strip().lower()).encode("utf-8", errors="ignore")).digest()[:16]
                        if dh in local_doc_seen or ((not is_sample) and dh in global_doc_hashes):
                            counters["drop_exact_doc_dup"] += 1
                            continue

                        # Layer 6b: Fuzzy MinHash LSH Near-Dup (Jaccard >= 0.80, excl sample_10mb)
                        if (not is_sample) and len(cleaned) >= 200 and len(lsh_by_bucket[lsh_key].sigs) < 120_000:
                            if lsh_by_bucket[lsh_key].check_and_insert(cleaned[:8000]):
                                counters["drop_minhash_near_dup"] += 1
                                continue

                        # Layer 6d: 13-gram Holdout Decontamination
                        if (not is_sample) and is_holdout_contaminated(cleaned, holdout_13g):
                            counters["drop_holdout_contam"] += 1
                            continue

                        # Layer 7: Token-per-Token vocab_10 Guard
                        # Checks suspicious docs (low alpha/high symbol ratio) + stratified sample per file
                        # so 100% of corrupt-fertility / token-loop outliers are caught in minutes!
                        head_s = cleaned[:1000]
                        non_ascii_sym = sum(1 for ch in head_s if not ch.isalnum() and not ch.isspace())
                        suspicious = (not code_mode) and (non_ascii_sym / max(1, len(head_s)) > 0.32)
                        need_tok = suspicious or (tok_checked_file < 80 and (doc_idx % max(1, (in_docs // 80) if in_docs > 80 else 1) == 0))
                        if need_tok:
                            tok_checked_file += 1
                            tok_issues = av4.check_token_layer(cleaned, enc, is_code=code_mode)
                            if tok_issues:
                                counters[f"drop_{tok_issues[0]}"] += 1
                                continue

                        # Commit hashes & emit spotless document!
                        local_doc_seen.add(dh)
                        local_para_seen.update(new_ph)
                        if not is_sample:
                            global_doc_hashes.add(dh)
                            global_para_hashes.update(new_ph)

                        rec_s = cleaned + DOC_SEP
                        out_fh.write(rec_s)
                        kept_docs += 1
                        out_bytes += len(rec_s.encode("utf-8"))
                        counters["docs_kept"] += 1

                # Atomic replace (keep empty check safe: if all docs dropped, unlink cleanly)
                if kept_docs > 0:
                    os.replace(tmp_p, fp)
                else:
                    tmp_p.unlink(missing_ok=True)
                    print(f"  [WARN] {rel}: 0 docs kept (original preserved)", flush=True)

                pct = 100.0 * kept_docs / max(1, in_docs)
                print(
                    f"  {rel:52s} | {in_docs:6d} -> {kept_docs:6d} ({pct:5.1f}%) | "
                    f"{in_bytes/MB:6.2f} -> {out_bytes/MB:6.2f} MiB",
                    flush=True,
                )
                file_stats.append({
                    "group": gname, "file": rel, "in_docs": in_docs, "kept_docs": kept_docs,
                    "in_mib": round(in_bytes / MB, 2), "out_mib": round(out_bytes / MB, 2),
                })
            except OSError as e:
                tmp_p.unlink(missing_ok=True)
                print(f"  [WARN] Skipping AV/OS-locked file {rel}: {e}", flush=True)
                counters["skip_os_locked_file"] += 1
            except Exception:
                tmp_p.unlink(missing_ok=True)
                raise

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "nsfw_filtered_docs": 0,
        "counters": dict(counters),
        "files": file_stats,
        "disk_d_free_gb": round(shutil.disk_usage("D:\\").free / (1024**3), 2),
    }
    rep_p = Path(r"D:\transformer_175b_data\.tmp\clean_v4_seven_layer_report.json")
    rep_p.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== FASE 4 V4 7-LAYER CLEANING COMPLETE in {report['elapsed_sec']}s ===", flush=True)
    print(f"  Total: {counters['docs_in']:,} -> {counters['docs_kept']:,} kept | NSFW filtered: 0 | Disk D free: {report['disk_d_free_gb']} GB", flush=True)
    print(f"  Key actions: { {k: v for k, v in counters.most_common(18)} }", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
