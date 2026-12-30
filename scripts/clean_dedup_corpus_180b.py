#!/usr/bin/env python3
r"""
clean_dedup_corpus_180b.py — V2 8-Stage Surgical Structural Cleaner, 2-Level Deduplicator
(Exact SHA-256 + MinHash LSH 0.80), Parallel Tag Repair, Zero-Distillation Guard,
& Holdout Decontaminator for Tier A 1.37B (6 Languages EN/JA/ID/KO/ZH/AR · V=98,304 · 180B Budget).

Policy:
  - ZERO NSFW / adult / topic filtering (strictly structural attribute cleanliness only!).
  - ZERO distillation / synthetic teacher CoT (drops <|begin_of_thought|>/<|im_start|> leaks).
  - Option B (--mode pilot): cleans a stratified multi-branch pilot sample into
    D:\transformer_175b_data\corpus_clean_pilot_98k\ WITHOUT modifying or deleting
    a single byte of 175b or 50b_ext.
  - Option A (--mode full): streams all shards per branch (never deletes originals
    unless --delete-source-after-verify is explicitly passed).
"""

from __future__ import annotations

import argparse
import array
import collections
import hashlib
import html
import json
import re
import sys
import time
import unicodedata
import zlib
from pathlib import Path
try:
    import zstandard as zstd
except ImportError:
    zstd = None  # optional when only text scrubbers are imported

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024
KB = 1024

# ---------------------------------------------------------------------------
# V2 Structural Hygiene Patterns (ZERO NSFW / Topic keywords!)
# ---------------------------------------------------------------------------
RE_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b\u200c\u200d\ufeff\xad\u202a-\u202e\u2060]")
RE_PUA = re.compile(r"[\ue000-\uf8ff]")
RE_CORRUPT_LETTER_RUN = re.compile(r"([^\W\d_])\1{9,}", re.U)
RE_ASCII_DIVIDER = re.compile(r"([=\-*_#~`\.])\1{16,}")
RE_WS = re.compile(r"\s+")

# Foreign / Distillation tokenizer artifacts (MUST DROP whole doc if present!)
RE_DISTILL_OR_FOREIGN_TAG = re.compile(
    r"(?:<\|(?:begin_of_thought|end_of_thought|begin_of_solution|end_of_solution|im_start|im_end|eot_id|start_header_id|end_header_id|reserved_special_token[^|]*)\|>|<unk>|\[UNK\]|\[CLS\]|\[SEP\])",
    re.I,
)
# Stray <s> / </s> in prose ONLY (never used on code or Isabelle \<s>!)
RE_STRAY_PROSE_S_TAG = re.compile(r"(?<!\\)</?s>(?!\w)")

# Non-code HTML/XML leaks (safe against LaTeX $1<p<2$ and bra-ket <a|b>!)
RE_HTML_SOUP = re.compile(r"<(?:div|span|script|style|table|tbody|tr|td|th|a\s+href|img\s+src|meta|link|iframe)\b[^>]*>", re.I)
RE_HTML_REF_BLOCK = re.compile(r"<ref\b[^>]*>[\s\S]{0,800}?</ref>", re.I)
RE_HTML_TAG_STRIP = re.compile(
    r"</?(?:div|span|p|br|table|tbody|thead|tr|td|th|ref|ul|ol|li|a|img|script|style|font|center|h[1-6]|sup|sub|small|big|blockquote|hr|b|i|u|strong|em)(?:\s+[^<>]{0,260})?/?>",
    re.I,
)
RE_MSO_STYLE_LINE = re.compile(r"(?:style\s*=\s*['\"][^'\"]*(?:mso-|font-size|windowtext|margin-top)[^'\"]*['\"]|solid windowtext\s+[\d.]+pt)", re.I)

# Wiki / LibreTexts markup leaks
RE_WIKI_INFOBOX = re.compile(r"\{\{\s*(?:Infobox|cite\b|reflist|navbox|stub|formatnum|Gutenberg|main|see also)[^}\n]{0,400}(?:\}\})?", re.I)
RE_WIKI_FILE_CAT = re.compile(r"\[\[(?:Category|File|Image|Portal|Special|Kategori|Berkas|ファイル|분류|分类|تصنيف):[^\]\n]{1,200}\]?\]?", re.I)
RE_WIKI_TABLE_START = re.compile(r"^\s*\{\|\s*(?:class|style)=.*$", re.M | re.I)
RE_LIBRETEXTS_HDR = re.compile(r"\bLast updated\s+Save as PDF\s+Page ID\s+\d+\b", re.I)

# Aozora true editorial annotations & furigana (preserves modern JA emphasis 《語彙》!)
RE_AOZORA_NOTE = re.compile(r"［＃[^］]{1,150}］")
RE_AOZORA_RUBY = re.compile(r"(?:｜([^《\n]{1,20})《([ぁ-ゖァ-ヺー・]{1,20})》|([\u4e00-\u9fff々〆ヵヶ]{1,8})《([ぁ-ゖァ-ヺー]{1,16})》)")

# Gutenberg boilerplate boundaries
RE_GUTENBERG_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*\*\*\*", re.I)
RE_GUTENBERG_END = re.compile(r"(?:\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*|End of (?:the )?Project Gutenberg(?:'s)? [^\n]*)", re.I)

# Structural boilerplate lines ONLY (0% NSFW / topic words!)
RE_BOILER_LINE = re.compile(
    r"(?:"
    r"All [Rr]ights [Rr]eserved\.?(?:\s*\|.*)?$"
    r"|Copyright\s*(?:©|\(c\)|ⓒ|@)\s*\d{4}"
    r"|By using this website you agree to our Cookie Policy"
    r"|^\s*(?:Skip to (?:main )?content|Jump to (?:navigation|search)|Share on (?:Facebook|Twitter)|Click here to (?:return to|find Questions)|Privacy Policy|Cookie Policy|Terms of (?:Service|Use)|Back to top)\b"
    r"|本微信公众号发布的文字及图片除原创外"
    r"|新しい記事を書く事で広告が消せます"
    r"|この広告は、90日以上更新していないブログに表示しています"
    r"|上記の広告は[１1]ヶ月以上更新のないブログに表示されています"
    r"|引用をストックできませんでした|限定公開記事のため引用できません|引用するにはまずログインしてください"
    r"|등록된 댓글이 없습니다"
    r"|^\s*(?:email@example\.com|firstname\.lastname@example\.org)\s*$"
    r"|لن يتم نشر عنوان بريدك الإلكتروني"
    r"|إضافة رد من هو لاعبك المفضل"
    r"|<translation type=\"unfinished\"></translation>"
    r"|^\s*(?:0x[0-9a-fA-F]{8},\s*){3,}"
    r"|Lookup\s*\|\s*Welcome\s*\|\s*Wiki\s*\|\s*Register"
    r"|Thank you for using the timer\s*-\s*this advanced tool"
    r"|This topic is locked\.\s*If you want to discuss"
    r"|^\s*\.{5,}\s*\d+\s*$"
    r"|^.{2,120}\.{6,}\s*\d+\s*$"
    r"|^\s*(?:[-_=*#~]){12,}\s*$"
    r")",
    re.I,
)

# Junk / truncated opening lines (only clearly broken scrapes, preserves Korean/JA/ID sentences starting with loanwords!)
RE_TRUNC_LEAD_LINE = re.compile(
    r"^(?:"
    r"[.,;:!?)\]}>]+(?:\s|$)"
    r"|\.{2,}\s*[a-z]"
    r"|(?:https?://|www\.)\S+\s*$"
    r"|(?:search|iklan|wawancara|sumber gambar:.*|files/\s*--.*|of\s+\d+\s*/\s*\d+|ⓒ\s*\S+)\s*$"
    r")",
    re.I,
)

# Mojibake UTF-8-decoded-as-CP1252/Latin1 repair table
MOJIBAKE_MAP = [
    ("â€™", "’"), ("â€˜", "‘"), ("â€œ", "“"), ("â€\x9d", "”"), ("â€\x9c", "“"),
    ("â€\x94", "—"), ("â€\x93", "–"), ("â€”", "—"), ("â€“", "–"), ("â€¦", "…"),
    ("â€¢", "•"), ("â€", "”"),
    ("Ã©", "é"), ("Ã¨", "è"), ("Ãª", "ê"), ("Ã«", "ë"), ("Ã¡", "á"), ("Ã ", "à"),
    ("Ã¢", "â"), ("Ã¤", "ä"), ("Ã³", "ó"), ("Ã²", "ò"), ("Ã´", "ô"), ("Ã¶", "ö"),
    ("Ãº", "ú"), ("Ã¹", "ù"), ("Ã»", "û"), ("Ã¼", "ü"), ("Ã±", "ñ"), ("Ã§", "ç"),
    ("Ã­", "í"), ("Ã®", "î"), ("Ã¯", "ï"), ("Ã—", "×"), ("Ã·", "÷"),
    ("Â ", " "), ("Â ", " "), ("Â©", "©"), ("Â®", "®"), ("Â°", "°"), ("Â±", "±"),
    ("ï»¿", ""),
]
RE_SEVERE_GBK_MOJIBAKE = re.compile(r"[À-ÿ][¼½¾±°´¹º»¿×÷]{2,}|4ď&#x20AC;")

# Permissive license header collapser (for code)
RE_LICENSE_HDR = re.compile(
    r"(?is)^(?:/\*[\s\S]{250,3500}?(?:apache license|mit license|gnu general public license|bsd|permission is hereby granted|redistribution and use in source|licensed under|copyright)[\s\S]*?\*/"
    r"|(?:(?://|#|--)\s*(?:copyright|licensed under|apache|mit|bsd|use of this source code|you may not use this file|see https?://|spdx-license)[^\n]*\n(?:(?://|#|--)\s*[^\n]*\n){2,30}))"
)

# 128-permutation MinHash constants (universal hashing mod Mersenne prime 2^61 - 1)
MERSENNE_PRIME = (1 << 61) - 1
NUM_PERM = 128
NUM_BANDS = 16
ROWS_PER_BAND = 8
_MINHASH_A = [(0x9E3779B97F4A7C15 * (i + 1) + 0xBF58476D1CE4E5B9) % MERSENNE_PRIME or 1 for i in range(NUM_PERM)]
_MINHASH_B = [(0x94D049BB133111EB * (i + 7) + 0x100000001B3) % MERSENNE_PRIME for i in range(NUM_PERM)]


class FastMinHashLSH:
    """Zero-dependency 128-perm MinHash LSH (16 bands x 8 rows) with exact signature verification."""

    def __init__(self, jaccard_threshold: float = 0.80):
        self.threshold = jaccard_threshold
        self.buckets: list[dict[int, list[int]]] = [collections.defaultdict(list) for _ in range(NUM_BANDS)]
        self.sigs: list[tuple[int, ...]] = []

    @staticmethod
    def compute_signature(text: str) -> tuple[int, ...]:
        norm = RE_WS.sub(" ", text.lower().strip())
        words = norm.split()
        if len(words) >= 20:
            shingles = {
                zlib.crc32(" ".join(words[i : i + 5]).encode("utf-8", errors="ignore")) & 0xFFFFFFFF
                for i in range(min(len(words) - 4, 400))
            }
        else:
            step = max(1, len(norm) // 400)
            shingles = {
                zlib.crc32(norm[i : i + 8].encode("utf-8", errors="ignore")) & 0xFFFFFFFF
                for i in range(0, max(1, len(norm) - 7), step)
            }
        if not shingles:
            return (0,) * NUM_PERM
        sig = []
        p = MERSENNE_PRIME
        for a, b in zip(_MINHASH_A, _MINHASH_B):
            m = p
            for sh in shingles:
                hv = (a * sh + b) % p
                if hv < m:
                    m = hv
            sig.append(m)
        return tuple(sig)

    def check_and_insert(self, text: str) -> bool:
        sig = self.compute_signature(text)
        candidates: set[int] = set()
        band_keys = []
        for b_idx in range(NUM_BANDS):
            start = b_idx * ROWS_PER_BAND
            bk = hash(sig[start : start + ROWS_PER_BAND])
            band_keys.append(bk)
            hits = self.buckets[b_idx].get(bk)
            if hits:
                candidates.update(hits)

        min_matches = int(NUM_PERM * self.threshold)
        for cid in candidates:
            other = self.sigs[cid]
            matches = sum(1 for x, y in zip(sig, other) if x == y)
            if matches >= min_matches:
                return True

        doc_id = len(self.sigs)
        self.sigs.append(sig)
        for b_idx, bk in enumerate(band_keys):
            self.buckets[b_idx][bk].append(doc_id)
        return False


def load_old_decoder(vocab_path: Path):
    with vocab_path.open("r", encoding="utf-8") as f:
        vocab = [line.rstrip("\r\n") for line in f]
    c2b = {vocab[16 + b]: b for b in range(256)}
    return [vocab[i].encode("utf-8") if i < 16 else bytes(c2b[ch] for ch in vocab[i]) for i in range(len(vocab))]


def detect_lang_6(s: str) -> str:
    """
    V2 Dominant-Script Ratio 6-language classifier (en, ja, id, ko, zh, ar, other).
    Samples start + middle of document to prevent English books with a few Hanzi/Kana
    citations or Latin Pe̍h-ōe-jī from ever being misrouted!
    """
    n = len(s)
    sample = s[:2500] + (s[n // 2 : n // 2 + 2500] if n > 6000 else "")
    ja = ko = han = ar = cyr = ind_scr = lat = 0
    for ch in sample:
        o = ord(ch)
        if 0x3040 <= o <= 0x30FF:
            ja += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1
        elif 0x0400 <= o <= 0x04FF:
            cyr += 1
        elif 0x0900 <= o <= 0x0D7F:
            ind_scr += 1
        elif (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1

    total = ja + ko + han + ar + cyr + ind_scr + lat
    if total < 12:
        return "other"

    if (ja + han) / total >= 0.25 and ja / total >= 0.08:
        return "ja"
    if ko / total >= 0.25:
        return "ko"
    if han / total >= 0.30 and ja / total < 0.05:
        return "zh"
    if ar / total >= 0.30:
        return "ar"
    if (cyr + ind_scr) / total >= 0.25:
        return "other"
    if lat / total >= 0.50:
        low = " " + sample.lower() + " "
        id_hits = sum(1 for m in (" yang ", " dan ", " dengan ", " untuk ", " dari ", " dalam ", " pada ", " tidak ", " adalah ", " ini ", " saya ", " kamu ", " dia ", " atau ", " oleh ") if m in low)
        en_hits = sum(1 for m in (" the ", " and ", " of ", " to ", " in ", " is ", " that ", " for ", " with ", " was ", " are ", " have ", " this ", " from ") if m in low)
        if id_hits >= 2 and id_hits >= en_hits:
            return "id"
        if en_hits >= 2:
            return "en"
    return "other"


def repair_mojibake(text: str) -> str:
    if any(m in text for m in ("â€", "Ã", "Â ", "Â ", "Â©", "Â®", "Â°", "Â±", "ï»¿")):
        for bad, good in MOJIBAKE_MAP:
            if bad in text:
                text = text.replace(bad, good)
    return text


def scrub_prose_attributes(text: str, lang: str, counters: dict) -> str | None:
    """V2 Attribute-Level Scrubber for prose/math (ZERO NSFW/topic filtering!)."""
    # Strip Gutenberg header/footer if present
    m_start = RE_GUTENBERG_START.search(text[:6000])
    if m_start:
        text = text[m_start.end():].lstrip()
        counters["gutenberg_stripped"] += 1
    m_end = RE_GUTENBERG_END.search(text)
    if m_end and m_end.start() > len(text) * 0.4:
        text = text[:m_end.start()].rstrip()
        counters["gutenberg_stripped"] += 1

    # Strip <ref>...</ref>, HTML tags, Wiki/LibreTexts markup, stray </s>
    if "<ref" in text.lower():
        text = RE_HTML_REF_BLOCK.sub("", text)
    if "<" in text:
        text = RE_HTML_TAG_STRIP.sub("", text)
        text = RE_STRAY_PROSE_S_TAG.sub("", text)
    if "{{" in text or "[[" in text or "{|" in text or "Page ID" in text:
        text = RE_WIKI_INFOBOX.sub("", text)
        text = RE_WIKI_FILE_CAT.sub("", text)
        text = RE_WIKI_TABLE_START.sub("", text)
        text = RE_LIBRETEXTS_HDR.sub("", text)

    # Unescape HTML entities AFTER tag stripping
    if "&" in text and ";" in text:
        text = html.unescape(text)
        # Clean up any leftover entities that turned into tags/controls
        text = RE_CTRL.sub("", text)

    # Repair UTF-8-as-Latin1 mojibake
    text = repair_mojibake(text)
    if RE_SEVERE_GBK_MOJIBAKE.search(text[:4000]):
        counters["drop_severe_mojibake"] += 1
        return None

    # Strip Unicode PUA chars in prose (broken PDF math glyphs)
    # Strip Unicode PUA chars in prose (broken PDF math glyphs)
    if RE_PUA.search(text):
        text = RE_PUA.sub("", text)

    # V4 L1/L2/L3 upgrades: strip unknown special tags (e.g. 01f_interdisciplinary),
    # unsafe Bidi controls, excessive Arabic tatweel, truncated HTML tags & unclosed comments
    text = re.sub(r"<\|[A-Za-z0-9_/-]{1,40}\|>", "", text)
    text = re.sub(r"[\u202a-\u202e\u2066-\u2069]", "", text)
    text = re.sub(r"\u0640{3,}", "\u0640", text)
    text = re.sub(r"<!--(?![\s\S]*?-->)[\s\S]*$", "", text)
    text = re.sub(r"(?m)<[a-zA-Z]{2,16}\s+[^<>\n]{0,120}$", "", text)
    text = text.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("ﬀ", "ff").replace("ﬃ", "ffi").replace("ﬄ", "ffl")

    # V4 L3: close odd markdown code fences
    if "```" in text:
        fences = list(re.finditer(r"(?m)^\s*```", text))
        if len(fences) % 2 == 1:
            last_m = fences[-1]
            text = text[:last_m.start()].rstrip() if not text[last_m.end():].strip() else (text + "\n```")

    # True Aozora editorial brackets & furigana (JA only; keeps 《emphasis》!)
    if lang == "ja":
        text = RE_AOZORA_NOTE.sub("", text)
        text = RE_AOZORA_RUBY.sub(lambda m: m.group(1) or m.group(3) or "", text)

    # Line-by-line boilerplate & MS-Word CSS filter + trailing whitespace strip
    lines = text.splitlines()
    clean_lines = []
    for ln in lines:
        ls = ln.strip()
        if not ls:
            clean_lines.append("")
            continue
        if RE_BOILER_LINE.search(ls) or RE_MSO_STYLE_LINE.search(ls):
            counters["boiler_lines_removed"] += 1
            continue
        clean_lines.append(ln.rstrip())

    # Trim clearly broken / truncated leading lines (up to first 3 lines)
    trimmed = 0
    while clean_lines and trimmed < 3:
        first = clean_lines[0].strip()
        if not first:
            clean_lines.pop(0)
            continue
        if RE_TRUNC_LEAD_LINE.match(first):
            clean_lines.pop(0)
            trimmed += 1
            counters["trunc_lead_trimmed"] += 1
            continue
        # Catch truncated English sentence fragment (starts with lowercase word + space, purely Latin, not URL/math/Korean loanword)
        if lang == "en" and first[0].islower() and len(first) < 220 and not first.startswith(("http", "e.g.", "i.e.")):
            # Only trim if very short orphan fragment like "tation of card."
            if len(first.split()) <= 6:
                clean_lines.pop(0)
                trimmed += 1
                counters["trunc_lead_trimmed"] += 1
                continue
        break

    text = "\n".join(clean_lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    # V4 L3/L4: LaTeX $$ parity & dangling EOF comma/punct clean sentence trim
    if "$$" in text and text.count("$$") % 2 == 1:
        last_dd = text.rfind("$$")
        if last_dd > len(text) * 0.85:
            text = text[:last_dd].rstrip()
        else:
            counters["drop_unclosed_latex"] += 1
            return None
    if text and text[-1] in (",", "、", "，", "،", ";", "(") and not text.endswith("```"):
        tail_s = max(0, len(text) - 500)
        ms = list(re.finditer(r"[.!?。！？؟”」』»]+(?:\s|$)", text[tail_s:]))
        if ms and (tail_s + ms[-1].end()) >= len(text) * 0.65:
            text = text[: tail_s + ms[-1].end()].strip()
        else:
            text = text.rstrip(",、，،;(").rstrip()
        counters["v4_eof_trimmed"] += 1

    text = unicodedata.normalize("NFC", text)
    if len(text) < 80:
        counters["drop_stub_short"] += 1
        return None
    return text


def is_broken_ocr_table(s: str) -> bool:
    lines = [l for l in s.splitlines()[:80] if l.strip()]
    if len(lines) < 8:
        return False
    pipe_lines = sum(1 for l in lines if l.count("|") >= 2)
    if pipe_lines / len(lines) >= 0.45:
        digits = sum(1 for c in s[:2000] if c.isdigit() or c == "|")
        if digits / max(1, min(len(s), 2000)) >= 0.18:
            return True
    return False


def scrub_parallel_doc(doc: str, counters: dict, single_record_mode: bool = False, task: str = "parallel") -> str | None:
    """
    V2/P2.06 Repair for 02e_multilingual_parallel and single-record CLKT pairs:
      - Skips translation-only stripping for `anchor` and `comparable` tasks!
      - Recognizes ALL 6 canonical tags (<|lang_en/ja/id/ko|>, [ZH], [AR]) on BOTH sides before
        language detection so [ZH]/[AR] are never stripped or mis-detected!
      - Supports `single_record_mode=True` (or single-pair documents) so 1 valid pair survives.
      - Idempotent: scrub_parallel_doc(scrub_parallel_doc(x)) == scrub_parallel_doc(x).
    """
    doc = doc.replace("<|end|>", "")
    doc = RE_CTRL.sub("", doc)
    doc = RE_PUA.sub("", doc)
    if "&" in doc and ";" in doc:
        doc = html.unescape(doc)
    doc = repair_mojibake(doc)

    # P2.06: Never send anchor or comparable blocks through the translation-only pair scrubber
    if task in ("anchor", "comparable"):
        cleaned = doc.strip()
        return cleaned if len(cleaned) >= 6 else None

    chunks = re.split(r"\n{2,}", doc.strip())
    kept = []
    seen_pairs: set[str] = set()
    tag_map = {"en": "<|lang_en|>", "ja": "<|lang_ja|>", "id": "<|lang_id|>", "ko": "<|lang_ko|>", "zh": "[ZH]", "ar": "[AR]"}
    tag_re = re.compile(r"^\s*(<\|lang_[a-z]+\|>|\[ZH\]|\[AR\])\s*(.*)$", re.S)

    for block in chunks:
        if "<|translate|>" not in block:
            continue
        left_raw, right = block.split("<|translate|>", 1)
        ml = tag_re.match(left_raw)
        orig_src_tag = ml.group(1) if ml else ""
        left = RE_HTML_TAG_STRIP.sub("", (ml.group(2) if ml else left_raw)).strip()

        mr = tag_re.match(right)
        orig_tag = mr.group(1) if mr else ""
        target_txt = RE_HTML_TAG_STRIP.sub("", (mr.group(2) if mr else right)).strip()
        if len(left) < 12 or len(target_txt) < 12:
            continue
        if RE_BOILER_LINE.search(left) or RE_BOILER_LINE.search(target_txt):
            continue
        if RE_TRUNC_LEAD_LINE.match(left) or RE_TRUNC_LEAD_LINE.match(target_txt):
            continue

        src_lang = detect_lang_6(left + " " + left)
        tgt_lang = detect_lang_6(target_txt + " " + target_txt)
        if src_lang == "other" or tgt_lang == "other":
            continue

        fixed_src_tag = tag_map[src_lang]
        fixed_tag = tag_map[tgt_lang]
        if orig_tag and orig_tag != fixed_tag:
            counters["tag_repaired"] += 1
        if orig_src_tag and orig_src_tag != fixed_src_tag:
            counters["tag_repaired"] += 1

        pair_key = RE_WS.sub(" ", (left + "=>" + target_txt).lower())
        if pair_key in seen_pairs:
            counters["parallel_pair_deduped"] += 1
            continue
        seen_pairs.add(pair_key)
        src_prefix = f"{fixed_src_tag}\n" if orig_src_tag else ""
        kept.append(f"{src_prefix}{left}\n<|translate|>{fixed_tag}\n{target_txt}")

    min_kept = 1 if (single_record_mode or len(chunks) == 1) else 2
    if len(kept) < min_kept:
        return None
    return "\n\n".join(kept)


def scrub_intra_doc_repetition(text: str, is_code: bool, global_para_counts: dict[str, int], counters: dict) -> str | None:
    """
    Stage 3: Collapse code license headers, remove intra-doc duplicate paragraphs,
    drop global boilerplate paragraphs (>5x), and enforce Gopher/FineWeb repetition gates.
    """
    if is_code:
        new_t, n_sub = RE_LICENSE_HDR.subn("// [permissive-license-header]\n", text, count=1)
        if n_sub:
            text = new_t
            counters["license_hdr_collapsed"] += 1
        if RE_SEVERE_GBK_MOJIBAKE.search(text[:6000]):
            counters["drop_severe_mojibake"] += 1
            return None

    paras = text.split("\n\n")
    if len(paras) >= 2:
        seen_p: set[str] = set()
        clean_paras = []
        removed_p = 0
        for p in paras:
            ps = p.strip()
            if len(ps) >= 80:
                ph = hashlib.md5(RE_WS.sub(" ", ps.lower()).encode("utf-8", errors="ignore")).hexdigest()[:12]
                if ph in seen_p:
                    removed_p += 1
                    continue
                seen_p.add(ph)
                if len(ps) >= 160 and not is_code:
                    cnt = global_para_counts.get(ph, 0) + 1
                    global_para_counts[ph] = cnt
                    if cnt > 4:
                        counters["global_boilerplate_para_removed"] += 1
                        continue
            clean_paras.append(p)
        if removed_p:
            counters["intra_para_removed"] += removed_p
        text = "\n\n".join(clean_paras).strip()
        if len(text) < 80:
            counters["drop_stub_short"] += 1
            return None

    if not is_code:
        lines = [l.strip() for l in text.splitlines() if len(l.strip()) >= 20]
        if len(lines) >= 10:
            dup_line_frac = 1.0 - (len(set(lines)) / len(lines))
            if dup_line_frac > 0.30:
                counters["drop_line_rep"] += 1
                return None

    words = text.split()
    if len(words) >= 80:
        w = words[:2000]
        ng8 = [tuple(w[i : i + 8]) for i in range(len(w) - 7)]
        dup_8g = 1.0 - (len(set(ng8)) / len(ng8))
        limit_8g = 0.35 if is_code else 0.20
        if dup_8g > limit_8g:
            counters["drop_ngram_rep"] += 1
            return None
        ng5 = collections.Counter(tuple(w[i : i + 5]) for i in range(len(w) - 4))
        top5_cnt = ng5.most_common(1)[0][1]
        if (top5_cnt * 5) / len(w) > (0.25 if is_code else 0.15):
            counters["drop_top5gram_loop"] += 1
            return None

    return text


def build_holdout_13gram_index(repo_root: Path) -> set[bytes]:
    grams: set[bytes] = set()
    eval_dirs = [
        repo_root / "eval_data",
        repo_root / "data" / "gsm8k",
        Path(r"D:\transformer_175b_data\cyberlab_6l\holdout_eval"),
        Path(r"D:\transformer_175b_data\cyberlab_6l\korpus_bahasa_holdout"),
        Path(r"D:\transformer_175b_data\cyberlab_6l\ctf_archives_holdout"),
    ]
    for ed in eval_dirs:
        if not ed.exists():
            continue
        for fp in ed.rglob("*.jsonl"):
            try:
                for line in fp.read_text(encoding="utf-8", errors="ignore").splitlines():
                    row = json.loads(line)
                    texts = [row.get(k) for k in ("question", "prompt", "text", "problem", "answer") if isinstance(row.get(k), str)]
                    for m in row.get("messages") or []:
                        if isinstance(m.get("content"), str):
                            texts.append(m["content"])
                    for v in texts:
                        ws = RE_WS.sub(" ", v.lower()).split()
                        for i in range(0, max(0, len(ws) - 12), 4):
                            grams.add(hashlib.md5(" ".join(ws[i : i + 13]).encode()).digest()[:8])
            except Exception:
                continue
    return grams


def has_holdout_contamination(text: str, holdout_13g: set[bytes]) -> bool:
    if not holdout_13g:
        return False
    ws = RE_WS.sub(" ", text[:8000].lower()).split()
    if len(ws) < 13:
        return False
    for i in range(0, len(ws) - 12, 3):
        if hashlib.md5(" ".join(ws[i : i + 13]).encode()).digest()[:8] in holdout_13g:
            return True
    return False


def iter_zst_docs(shard_path: Path, tok_bytes: list, max_raw_bytes: int):
    """V2 Decoder: splits on ID 0 (<|endoftext|>) AND strips trailing/stray ID 4 (<|end|>)!"""
    dctx = zstd.ZstdDecompressor()
    buf_ids = array.array("H")
    seen_first = False
    read_total = 0
    leftover = b""
    with shard_path.open("rb") as fh:
        with dctx.stream_reader(fh, read_across_frames=True, read_size=2 * MB) as reader:
            while read_total < max_raw_bytes:
                chunk = reader.read(512 * 1024)
                if not chunk:
                    break
                read_total += len(chunk)
                data = leftover + chunk
                n_even = (len(data) // 2) * 2
                leftover = data[n_even:]
                ids = array.array("H")
                ids.frombytes(data[:n_even])
                start = 0
                n = len(ids)
                for i in range(n):
                    if ids[i] == 0:
                        if not seen_first:
                            seen_first = True
                            buf_ids = array.array("H")
                            start = i + 1
                            continue
                        if start < i:
                            buf_ids.extend(ids[start:i])
                        # V2 FIX: strip trailing <|end|> (token ID 4) so it NEVER glues onto doc text!
                        while buf_ids and buf_ids[-1] == 4:
                            buf_ids.pop()
                        if len(buf_ids) > 0:
                            raw = b"".join(tok_bytes[t] for t in buf_ids if t != 4)
                            yield len(buf_ids), raw.decode("utf-8", errors="replace")
                        buf_ids = array.array("H")
                        start = i + 1
                if seen_first and start < n:
                    buf_ids.extend(ids[start:n])
                    if len(buf_ids) > 400_000:
                        buf_ids = array.array("H")


def route_bucket(branch: str, text: str, lang: str) -> str | None:
    if branch in ("02e_multilingual_parallel", "03h_parallel_6lang_longctx"):
        return "mixed"
    if branch == "01a_formal_math_code":
        code_hits = sum(1 for p in ("#include", "int ", "void ", "return ", "function ", "const ", "class ", "struct ", "func ", "package ", "public ", "def ", "=>", "->", "};") if p in text[:3000])
        return "code" if code_hits >= 3 else "math"
    if branch == "04l_math_6lang_hq":
        return "math"
    if branch == "04m_code_6lang_hq":
        return "code"
    if branch in (
        "03b_ar_stem_code_math_cyber", "03c_zh_edu_stem_code_math", "03e_ko_longctx_stem_code",
        "03f_ja_longctx_stem_code", "03g_id_longctx_stem_code",
        "04a_ar_hplt_hq", "04b_ar_101b_fw2", "04c_zh_edu_hq", "04d_zh_hplt_fw2",
        "04e_ko_edu_hq", "04f_ko_hplt_fw2", "04g_ja_edu_books", "04h_ja_hplt_fw2",
        "04i_id_hplt_edu", "04j_id_news_fw2", "04k_cybersec_6lang_hq", "04n_books_stem_6lang_hq",
    ):
        low = text[:3000].lower()
        code_hits = sum(1 for p in ("#include", "function ", "return ", "class ", "struct ", "import ", "const ", "def ", "=>", "};", "```") if p in low)
        math_hits = sum(1 for p in ("\\frac", "\\begin{", "$$", "theorem", "equation", "معادلة", "رياضيات", "数学", "方程", "방정식", "수학", "matematika", "persamaan") if p in low)
        if code_hits >= 3:
            return "code"
        if math_hits >= 2:
            return "math"
        return {"en": "english", "ja": "japanese", "id": "indonesian", "ko": "korean", "zh": "chinese", "ar": "arabic"}.get(lang)
    if branch in ("01b_natural_sciences", "01c_social_sciences", "01d_humanities", "01e_applied_sciences", "01f_interdisciplinary", "03a_ar_general_longctx", "03d_zh_general_longctx"):
        return {"en": "english", "ja": "japanese", "id": "indonesian", "ko": "korean", "zh": "chinese", "ar": "arabic"}.get(lang)
    if branch == "02b_id_fineweb":
        return "indonesian" if lang == "id" else None
    if branch in ("02b_ja_fineweb", "02b_ja_fineweb_b"):
        return "japanese" if lang == "ja" else None
    if branch == "02b_ko_fineweb":
        return "korean" if lang == "ko" else None
    if branch in ("02b_core4_id_en_ja_ko", "02c_macro9_world", "02d_1800_longtail_langs"):
        return {"en": "english", "ja": "japanese", "id": "indonesian", "ko": "korean", "zh": "chinese", "ar": "arabic"}.get(lang)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="V2 8-Stage Zero-NSFW Structural Cleaner & 2-Level Deduplicator (Tier A 1.37B).")
    ap.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    ap.add_argument("--out_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k"))
    ap.add_argument("--pilot_raw_mb_per_branch", type=int, default=24)
    ap.add_argument("--split_context_tiers", action="store_true", default=True,
                    help="Emit 6 context-size-matched files per bucket (_ctx4k.._ctx128k) for 4K->128K curriculum.")
    ap.add_argument("--flat_output", action="store_true",
                    help="Disable 6-tier splitting and write one flat file per bucket.")
    args = ap.parse_args()
    split_tiers = args.split_context_tiers and (not args.flat_output)

    t0 = time.time()
    repo_root = Path(r"C:\Users\naufa\Documents\transformer_1b_cuda")
    vocab_old = Path(r"D:\transformer_175b_data\tokenizer_v10_65k\vocab.txt")
    c175 = Path(r"D:\transformer_175b_data\corpus_175b")
    c50 = Path(r"D:\transformer_50b_ext\corpus_50b_ext")
    c25 = Path(r"D:\transformer_175b_data\corpus_balance_25b")
    c103 = Path(r"D:\transformer_175b_data\corpus_opsi1_103b")

    print(f"=== V2 8-Stage Zero-NSFW Surgical Cleaner ({args.mode.upper()} mode) -> {args.out_dir} ===", flush=True)
    tok_bytes = load_old_decoder(vocab_old)
    holdout_13g = build_holdout_13gram_index(repo_root)
    print(f"Loaded holdout 13-gram decontamination index: {len(holdout_13g):,} entries", flush=True)

    active_branches = [
        ("175b", c175 / "01a_formal_math_code"),
        ("175b", c175 / "01b_natural_sciences"),
        ("175b", c175 / "01c_social_sciences"),
        ("175b", c175 / "01d_humanities"),
        ("175b", c175 / "01e_applied_sciences"),
        ("175b", c175 / "01f_interdisciplinary"),
        ("175b", c175 / "02b_core4_id_en_ja_ko"),
        ("175b", c175 / "02b_id_fineweb"),
        ("175b", c175 / "02b_ja_fineweb"),
        ("175b", c175 / "02b_ja_fineweb_b"),
        ("175b", c175 / "02b_ko_fineweb"),
        ("175b", c175 / "02c_macro9_world"),
        ("175b", c175 / "02d_1800_longtail_langs"),
        ("175b", c175 / "02e_multilingual_parallel"),
        ("50b_ext", c50 / "01a_formal_math_code"),
        ("50b_ext", c50 / "01b_natural_sciences"),
        ("50b_ext", c50 / "01c_social_sciences"),
        ("50b_ext", c50 / "01d_humanities"),
        ("50b_ext", c50 / "01e_applied_sciences"),
        ("50b_ext", c50 / "01f_interdisciplinary"),
        ("50b_ext", c50 / "02b_core4_id_en_ja_ko"),
        ("50b_ext", c50 / "02c_macro9_world"),
        ("50b_ext", c50 / "02d_1800_longtail_langs"),
        ("50b_ext", c50 / "02e_multilingual_parallel"),
        ("bal_25b", c25 / "03a_ar_general_longctx"),
        ("bal_25b", c25 / "03b_ar_stem_code_math_cyber"),
        ("bal_25b", c25 / "03c_zh_edu_stem_code_math"),
        ("bal_25b", c25 / "03d_zh_general_longctx"),
        ("bal_25b", c25 / "03e_ko_longctx_stem_code"),
        ("bal_25b", c25 / "03f_ja_longctx_stem_code"),
        ("bal_25b", c25 / "03g_id_longctx_stem_code"),
        ("bal_25b", c25 / "03h_parallel_6lang_longctx"),
        ("opsi1_103b", c103 / "04a_ar_hplt_hq"),
        ("opsi1_103b", c103 / "04b_ar_101b_fw2"),
        ("opsi1_103b", c103 / "04c_zh_edu_hq"),
        ("opsi1_103b", c103 / "04d_zh_hplt_fw2"),
        ("opsi1_103b", c103 / "04e_ko_edu_hq"),
        ("opsi1_103b", c103 / "04f_ko_hplt_fw2"),
        ("opsi1_103b", c103 / "04g_ja_edu_books"),
        ("opsi1_103b", c103 / "04h_ja_hplt_fw2"),
        ("opsi1_103b", c103 / "04i_id_hplt_edu"),
        ("opsi1_103b", c103 / "04j_id_news_fw2"),
        ("opsi1_103b", c103 / "04k_cybersec_6lang_hq"),
        ("opsi1_103b", c103 / "04l_math_6lang_hq"),
        ("opsi1_103b", c103 / "04m_code_6lang_hq"),
        ("opsi1_103b", c103 / "04n_books_stem_6lang_hq"),
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    buckets = ["english", "japanese", "indonesian", "korean", "chinese", "arabic", "code", "math", "mixed"]
    tiers = ["ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k"]
    bpt_by_bucket = {
        "english": 3.643, "japanese": 3.752, "indonesian": 4.168, "korean": 3.426,
        "chinese": 2.849, "arabic": 3.244, "code": 3.040, "math": 3.562, "mixed": 3.500,
    }
    out_files = {}
    for b in buckets:
        (args.out_dir / b).mkdir(parents=True, exist_ok=True)
        if split_tiers:
            for t in tiers:
                p = args.out_dir / b / f"{b}_clean_{args.mode}_{t}.txt"
                out_files[(b, t)] = p.open("w", encoding="utf-8", buffering=2 * MB)
        else:
            p = args.out_dir / b / f"{b}_clean_{args.mode}.txt"
            out_files[(b, "all")] = p.open("w", encoding="utf-8", buffering=4 * MB)

    exact_seen: set[bytes] = set()
    lsh_by_bucket = {b: FastMinHashLSH(jaccard_threshold=0.80) for b in buckets}
    global_para_counts: dict[str, int] = {}
    counters = collections.Counter()
    bucket_bytes = collections.Counter()
    bucket_docs = collections.Counter()
    tier_bytes = collections.Counter()
    tier_docs = collections.Counter()
    # Multi-tier bundler for 02e_multilingual_parallel (grouped by target tag)
    # so `mixed/` has genuine 8K..128K multi-block parallel sequences in --mode full!
    par_targets = [("ctx8k", 6000), ("ctx16k", 12000), ("ctx32k", 24000), ("ctx64k", 48000), ("ctx128k", 96000)]
    par_bufs: dict[tuple[str, str], list[str]] = collections.defaultdict(list)
    par_toks: dict[tuple[str, str], float] = collections.Counter()
    par_seq_i = 0

    try:
        for corpus_tag, bdir in active_branches:
            if not bdir.exists():
                continue
            shards = sorted(bdir.glob("*.tok.zst"))
            if not shards:
                continue
            if args.mode == "pilot":
                idxs = sorted({int(i * (len(shards) - 1) / min(3, len(shards) - 1)) for i in range(min(4, len(shards)))}) if len(shards) > 1 else [0]
                sel_shards = [shards[i] for i in idxs]
                per_shard_raw = (args.pilot_raw_mb_per_branch * MB) // len(sel_shards)
            else:
                sel_shards = shards
                per_shard_raw = 10_000_000_000

            b_in = b_kept = 0
            for shard in sel_shards:
                for old_tok_len, txt in iter_zst_docs(shard, tok_bytes, per_shard_raw):
                    counters["docs_in"] += 1
                    b_in += 1

                    # Stage 1: Normalize UTF-8, strip stray <|end|> & invisible/control chars
                    txt = txt.replace("<|end|>", "")
                    txt = RE_CTRL.sub("", txt.replace("\r\n", "\n").replace("\r", "\n"))
                    txt = unicodedata.normalize("NFC", txt).strip()

                    # Stage 2: Structural & Zero-Distillation Guard (0% NSFW filter!)
                    if "\ufffd" in txt or RE_DISTILL_OR_FOREIGN_TAG.search(txt):
                        counters["drop_distill_or_foreign_tok"] += 1
                        continue
                    is_parallel = (bdir.name in ("02e_multilingual_parallel", "03h_parallel_6lang_longctx"))
                    min_toks = 32 if (is_parallel or bdir.name == "01a_formal_math_code") else 64
                    if old_tok_len < min_toks or len(txt) < 80:
                        counters["drop_stub_short"] += 1
                        continue
                    if RE_CORRUPT_LETTER_RUN.search(txt[:4000]):
                        counters["drop_corrupt_char_run"] += 1
                        continue
                    txt = RE_ASCII_DIVIDER.sub(lambda m: m.group(1) * 16, txt)

                    if is_parallel:
                        repaired = scrub_parallel_doc(txt, counters)
                        if repaired is None:
                            counters["drop_parallel_non6lang_or_dup"] += 1
                            continue
                        txt = repaired
                        lang = "mixed"
                        bucket = "mixed"
                    else:
                        lang = detect_lang_6(txt)
                        bucket = route_bucket(bdir.name, txt, lang)
                        if bucket is None:
                            counters["drop_non6lang"] += 1
                            continue
                        is_code = (bucket == "code")
                        if not is_code and len(RE_HTML_SOUP.findall(txt[:4000])) >= 4:
                            counters["drop_html_soup"] += 1
                            continue
                        if not is_code and is_broken_ocr_table(txt):
                            counters["drop_broken_ocr_table"] += 1
                            continue

                        # Stage 2b: V2 Prose/Math Attribute Scrubber (HTML, Wiki, Mojibake, Boiler, PUA)
                        if not is_code:
                            txt = scrub_prose_attributes(txt, lang, counters)
                            if txt is None:
                                continue

                        # Stage 3: Intra-doc repetition & boilerplate scrubber
                        cleaned = scrub_intra_doc_repetition(txt, is_code, global_para_counts, counters)
                        if cleaned is None:
                            continue
                        txt = cleaned

                    # Stage 4a: Exact Normalized SHA-256 Deduplication
                    norm_key = RE_WS.sub(" ", txt.lower()).encode("utf-8", errors="ignore")
                    eh = hashlib.sha256(norm_key).digest()[:16]
                    if eh in exact_seen:
                        counters["drop_exact_dup"] += 1
                        continue
                    exact_seen.add(eh)

                    # Stage 4b: Fuzzy MinHash LSH Near-Duplicate (Jaccard >= 0.80)
                    if lsh_by_bucket[bucket].check_and_insert(txt):
                        counters["drop_minhash_near_dup"] += 1
                        continue

                    # Stage 6: Holdout 13-gram Decontamination
                    if has_holdout_contamination(txt, holdout_13g):
                        counters["drop_holdout_contam"] += 1
                        continue

                    # Stage 7: Emit spotless document routed to exact vocab_10 context-size tier!
                    if "<|endoftext|>" in txt:
                        txt = txt.replace("<|endoftext|>", "")
                    if "<|end|>" in txt:
                        txt = txt.replace("<|end|>", "")
                    if split_tiers and bucket == "mixed" and is_parallel:
                        par_seq_i += 1
                        est_t = len(txt.encode("utf-8")) / bpt_by_bucket["mixed"]
                        # Route 35% of clean 02e blocks into cohesive same-pair 8K..128K volumes
                        if est_t <= 4096 and (par_seq_i % 20) < 7:
                            t_slot, t_goal = par_targets[(par_seq_i // 20) % len(par_targets)]
                            m_tag = re.search(r"<\|translate\|>(<\|lang_[a-z]+\|>|\[[A-Z]{2}\])", txt)
                            pair_tag = m_tag.group(1) if m_tag else "multi"
                            pkey = (pair_tag, t_slot)
                            par_bufs[pkey].append(txt)
                            par_toks[pkey] += est_t
                            if par_toks[pkey] >= t_goal:
                                bundled = "\n\n".join(par_bufs[pkey]) + DOC_SEP
                                nb_b = len(bundled.encode("utf-8"))
                                out_files[("mixed", t_slot)].write(bundled)
                                bucket_bytes["mixed"] += nb_b
                                bucket_docs["mixed"] += 1
                                tier_bytes[("mixed", t_slot)] += nb_b
                                tier_docs[("mixed", t_slot)] += 1
                                counters["docs_kept"] += 1
                                b_kept += 1
                                par_bufs[pkey].clear()
                                par_toks[pkey] = 0.0
                            continue
                    rec = txt + DOC_SEP
                    nb = len(rec.encode("utf-8"))
                    if split_tiers:
                        est_tok = nb / bpt_by_bucket.get(bucket, 3.5)
                        if est_tok <= 4096: tkey = "ctx4k"
                        elif est_tok <= 8192: tkey = "ctx8k"
                        elif est_tok <= 16384: tkey = "ctx16k"
                        elif est_tok <= 32768: tkey = "ctx32k"
                        elif est_tok <= 65536: tkey = "ctx64k"
                        else: tkey = "ctx128k"
                    else:
                        tkey = "all"
                    out_files[(bucket, tkey)].write(rec)
                    bucket_bytes[bucket] += nb
                    bucket_docs[bucket] += 1
                    tier_bytes[(bucket, tkey)] += nb
                    tier_docs[(bucket, tkey)] += 1
                    counters["docs_kept"] += 1
                    b_kept += 1

            print(f"  [{corpus_tag:7s}] {bdir.name:26s} | in={b_in:6d} -> kept={b_kept:6d} ({100*b_kept/max(1,b_in):5.1f}%)", flush=True)
    finally:
        for fh in out_files.values():
            fh.close()

    report = {
        "version": "v2_surgical_attribute_scrubber",
        "mode": args.mode,
        "elapsed_sec": round(time.time() - t0, 1),
        "nsfw_filtered_docs": 0,
        "counters": dict(counters),
        "buckets": {
            b: {
                "docs": bucket_docs[b],
                "mib": round(bucket_bytes[b] / MB, 2),
                "tiers": {
                    t: {"docs": tier_docs[(b, t)], "mib": round(tier_bytes[(b, t)] / MB, 2)}
                    for t in (tiers if split_tiers else ["all"])
                },
            }
            for b in buckets
        },
        "total_clean_mib": round(sum(bucket_bytes.values()) / MB, 2),
    }
    rep_path = args.out_dir / "cleaning_telemetry_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== V2 CLEANING COMPLETE in {report['elapsed_sec']}s -> {args.out_dir} ===", flush=True)
    print(f"  Total in={counters['docs_in']:,} -> kept={counters['docs_kept']:,} ({100*counters['docs_kept']/max(1,counters['docs_in']):.1f}%) | Clean output: {report['total_clean_mib']:.2f} MiB", flush=True)
    print(f"  NSFW filtered: 0 | Tags repaired: {counters['tag_repaired']:,} | Boiler lines stripped: {counters['boiler_lines_removed']:,} | Distill/foreign dropped: {counters['drop_distill_or_foreign_tok']:,}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
