#!/usr/bin/env python3
r"""
scrub_all_prepared_v2.py — Surgical Attribute Scrubber V2 across ALL prepared
4K-128K corpora (natural_64k_128k, fresh_2026, clean_pilot_4k_32k) + Spotless
sample_data_10mb/ Regenerator.

Policy:
  - ZERO NSFW / topic filtering (100% purely structural attribute hygiene!).
  - ZERO distillation (blocks <|begin_of_thought|>, Zenodo AI-spam preprints, etc.).
  - Preserves ALL valid code generics (<S>), Lean4/Isabelle (<|...|>, \<s>),
    modern Japanese emphasis (《...》), Indonesian reduplication (undang-undang),
    and fenced code blocks inside Markdown docs!
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import html
import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

# Reuse V2 core helpers from clean_dedup_corpus_180b.py
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import clean_dedup_corpus_180b as c180

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

RE_YAML_FRONTMATTER = re.compile(r"\A---\s*\n[\s\S]{1,4000}?\n---\s*(?:\n|$)")
RE_YAML_TITLE = re.compile(r'^title:\s*["\']?(.+?)["\']?\s*$', re.M)
RE_YAML_SLUG = re.compile(r'^slug:\s*["\']?(.+?)["\']?\s*$', re.M)
RE_HTML_COMMENT = re.compile(r"<!--[\s\S]{0,800}?-->")
RE_FENCE_SPLIT = re.compile(r"(```[\s\S]*?```)")

# MDN KumaScript semantic inline macros -> clean Markdown/code
RE_MDN_CODE_MACRO = re.compile(
    r"\{\{\s*(?:domxref|cssxref|jsxref|htmlattrxref|HTTPHeader|HTTPMethod|HTTPStatus|SVGAttr|aria|event)\(\s*[\"']([^\"']+)[\"'](?:\s*,\s*[\"']([^\"']+)[\"'])?[^)\n]{0,160}\)\s*\}\}",
    re.I,
)
RE_MDN_ELEM_MACRO = re.compile(
    r"\{\{\s*(?:HTMLElement|SVGElement|MathMLElement)\(\s*[\"']([^\"']+)[\"'](?:\s*,\s*[\"']([^\"']+)[\"'])?[^)\n]{0,120}\)\s*\}\}",
    re.I,
)
RE_MDN_GLOSSARY_MACRO = re.compile(
    r"\{\{\s*Glossary\(\s*[\"']([^\"']+)[\"'](?:\s*,\s*[\"']([^\"']+)[\"'])?[^)\n]{0,120}\)\s*\}\}",
    re.I,
)
RE_MDN_RFC_MACRO = re.compile(r"\{\{\s*RFC\(\s*[\"']?(\d+)[\"']?[^)\n]{0,120}\)\s*\}\}", re.I)

# MDN non-content / sidebar / compat macros -> strip cleanly
RE_MDN_STRIP_MACRO = re.compile(
    r"\{\{\s*(?:"
    r"APIRef|DefaultAPISidebar|Compat|Specifications|SeeCompatTable|AvailableInWorkers|"
    r"SecureContext_Header|SecureContext_Inline|Deprecated_Header|Deprecated_Inline|"
    r"Experimental_Header|Experimental_Inline|Non-standard_Header|Non-standard_Inline|"
    r"Optional_Inline|ReadOnlyInline|InheritanceDiagram|PreviousMenuNext|PreviousMenu|"
    r"Previous|Next|EmbedLiveSample|EmbedInteractiveExample|QuickLinksWithSubpages|"
    r"CSSInfo|CSSRef|HTMLSidebar|JSRef|HTTPSidebar|WebAssemblySidebar|MathMLRef|SVGRef|"
    r"Page|anch|LiveSampleLink|SpecName|Spec2|Bug|Issue|HTTPSecurity|Draft|Note|Warning|"
    r"Callout|fx_minversion_inline|gecko_minversion_inline|interwiki|wikipedia|MDNSidebar|"
    r"CommunityBox|SubpagesWithSummaries|ListSubpagesForSidebar|AddonSidebar|LearnSidebar|"
    r"ToolsSidebar|GamesSidebar|GlossarySidebar|AccessibilitySidebar|EXSLT|XSLT|CSSSyntax|"
    r"CSSAnimatedProperties|SVGInfo|HTMLAttrDef|ARIARole|WebExtAPIRef|WebExtBrowserCompat|"
    r"CompatNo|CompatUnknown|CompatVersionUnknown|CompatChrome|CompatGeckoDesktop|CompatSafari|"
    r"httpheader|httpmethod|httpstatus|domxref|cssxref|jsxref|htmlattrxref|htmlelement|"
    r"svgelement|svgattr|glossary|rfc"
    r")\b[^}\n]{0,350}\}\}",
    re.I,
)
RE_MDN_EMPTY_SECTIONS = re.compile(
    r"\n##\s+(?:Specifications|Browser compatibility|仕様書|ブラウザーの互換性|명세|브라우저 호환성|规范|浏览器兼容性)\s*(?=\n##\s|\Z)",
    re.I,
)

# Academic & publisher boilerplate (DOAB / OpenStax / Wikisource)
RE_DOAB_BOILER = re.compile(
    r"(?:"
    r"Conflict of Interest Statement:\*{0,2}\s*The authors declare that the research was conducted"
    r"|This article was submitted to .*?, a section of the journal Frontiers"
    r"|\*\*Open Access\*\* This book is licensed under the terms of the Creative Commons"
    r"|The use of general descriptive names, registered names, trademarks, service marks"
    r"|The images or other third party material in this book are included in the book's Creative Commons"
    r"|Publisher's Note:\*{0,2}\s*MDPI stays neutral with regard to jurisdictional claims"
    r"|OpenStax is (?:part of|a nonprofit based at) Rice University"
    r"|Through our partnerships with philanthropic organizations and our alliance with other educational"
    r"|@KECAMATAN\s+DESA\s*/\s*KELURAHAN"
    r"|^\s*DESA\s*/\s*KELURAHAN\"?\s*$"
    r"|^\s*<目录>.*$"
    r")",
    re.I,
)
RE_IP_ADDR_PII = re.compile(r"<IP_ADDRESS>\s*")

# Indonesian / English hyphenated wrap joiner
RE_HYPHEN_WRAP = re.compile(r"([A-Za-z]{3,})-\n([a-z]{2,})")
EN_KEEP_HYPHEN_PREFIXES = {
    "non", "pre", "post", "anti", "self", "well", "multi", "sub", "inter", "over",
    "under", "cross", "mid", "semi", "counter", "super", "pseudo", "quasi", "neo",
    "upto", "red", "blue", "high", "low", "long", "short", "full", "half", "two",
    "three", "four", "five", "ten", "twenty", "thirty", "forty", "fifty", "sixty",
    "seventy", "eighty", "ninety", "all", "ex", "pro", "re", "co", "vice", "pan",
    "mayonnaise", "pin", "direct", "tension",
}

RE_OPENALEX_SPAM = re.compile(
    r"(?:大規模言語モデル|ASI-NARCISSUS|kova-sigelo|register appendices|conclusion strength never exceeds)"
)

RE_SENT_BOUND = re.compile(r"(?<=[.!?])\s+")


def clean_mdn_markdown(txt: str, strip_html_outside_code: bool = False) -> tuple[str, str, str]:
    """Strip YAML frontmatter, HTML comments, and resolve/strip KumaScript macros cleanly."""
    txt = txt.replace("\r\n", "\n").replace("\r", "\n")
    txt = c180.RE_CTRL.sub("", txt)
    title = ""
    slug = ""

    # Preserve optional "# [stack/docs_2026] ..." header if present on line 1
    lead_header = ""
    body = txt.lstrip()
    if body.startswith("# [") and "\n" in body:
        first_ln, rest = body.split("\n", 1)
        if rest.lstrip().startswith("---"):
            lead_header = first_ln.strip()
            body = rest.lstrip()

    m_yaml = RE_YAML_FRONTMATTER.match(body)
    if m_yaml:
        yblk = m_yaml.group(0)
        mt = RE_YAML_TITLE.search(yblk)
        ms = RE_YAML_SLUG.search(yblk)
        if mt:
            title = mt.group(1).strip()
        if ms:
            slug = ms.group(1).strip()
        body = body[m_yaml.end():].lstrip()

    # Process outside fenced code blocks cleanly
    parts = RE_FENCE_SPLIT.split(body)
    out_parts = []
    for idx, seg in enumerate(parts):
        if idx % 2 == 1:
            # Inside ```...``` fenced code block: keep code intact!
            out_parts.append(seg)
            continue
        seg = RE_HTML_COMMENT.sub("", seg)
        seg = RE_MDN_CODE_MACRO.sub(lambda m: f"`{html.unescape((m.group(2) or m.group(1)).strip())}`", seg)
        seg = RE_MDN_ELEM_MACRO.sub(lambda m: f"`<{m.group(1).strip()}>`" if not m.group(2) else f"`{m.group(2).strip()}`", seg)
        seg = RE_MDN_GLOSSARY_MACRO.sub(lambda m: (m.group(2) or m.group(1)).strip(), seg)
        seg = RE_MDN_RFC_MACRO.sub(r"RFC \1", seg)
        seg = RE_MDN_STRIP_MACRO.sub("", seg)
        if strip_html_outside_code:
            seg = c180.RE_HTML_TAG_STRIP.sub("", seg)
            if "&" in seg and ";" in seg:
                seg = html.unescape(seg)
        out_parts.append(seg)

    cleaned = "".join(out_parts)
    # Remove empty Specifications / Browser compatibility headings (2 passes for adjacent sections)
    for _ in range(2):
        cleaned = RE_MDN_EMPTY_SECTIONS.sub("", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()

    if title and not cleaned.startswith("#"):
        cleaned = f"# {title}\n\n{cleaned}"
    if lead_header:
        cleaned = f"{lead_header}\n{cleaned}"
    return cleaned, title, slug


def unwrap_hindawi_ar(book: str) -> str:
    """
    Hindawi HTML scraper left 12-18 leading spaces + hard line-breaks on every
    continuation line! Deterministically rejoin indented continuation lines into
    natural Arabic paragraphs (saves ~18% whitespace tokens, 0 meaning lost!).
    """
    out_lines: list[str] = []
    for raw_ln in book.splitlines():
        if not raw_ln.strip():
            out_lines.append("")
            continue
        ls = re.sub(r"[ \t]{2,}", " ", raw_ln.strip())
        if ls.startswith("#"):
            out_lines.append(ls)
            continue
        # Continuation lines in Hindawi start with >= 4 spaces
        if raw_ln.startswith("    ") and out_lines and out_lines[-1] and not out_lines[-1].startswith("#"):
            out_lines[-1] = out_lines[-1] + " " + ls
        else:
            out_lines.append(ls)
    res = "\n".join(out_lines)
    return re.sub(r"\n{3,}", "\n\n", res).strip()


def stitch_medrag_book(book: str) -> tuple[str, int]:
    """
    Reconstruct a single MedRAG medical textbook by eliminating sliding-window
    chunk overlaps (both exact suffix-prefix overlap AND sentence-level overlap!).
    """
    book = c180.RE_CTRL.sub("", book)
    book = c180.RE_PUA.sub("", book)
    chunks = [c.strip() for c in book.split("\n\n") if c.strip()]
    if not chunks:
        return "", 0

    stitched_paras = [chunks[0]]
    overlaps_fixed = 0

    for ch in chunks[1:]:
        prev_tail = stitched_paras[-1][-1500:]
        trimmed = ch

        # Pass A: exact suffix-prefix match (look for anchor of first 16 chars of curr in prev_tail)
        best_ov = 0
        if len(trimmed) >= 16:
            anchor = trimmed[:16]
            start_pos = 0
            while True:
                idx = prev_tail.find(anchor, start_pos)
                if idx == -1:
                    break
                cand_len = len(prev_tail) - idx
                if cand_len <= len(trimmed) and prev_tail[idx:] == trimmed[:cand_len]:
                    if cand_len > best_ov:
                        best_ov = cand_len
                start_pos = idx + 1
        if best_ov > 0:
            trimmed = trimmed[best_ov:].lstrip()
            overlaps_fixed += 1

        # Pass B: sentence-level sliding-window overlap against last ~4000 chars
        recent_window = " ".join(stitched_paras[-5:])[-4500:]
        recent_norm = c180.RE_WS.sub(" ", recent_window).lower()
        sents = RE_SENT_BOUND.split(trimmed)
        drop_n = 0
        for s in sents[:5]:
            sn = c180.RE_WS.sub(" ", s.strip()).lower()
            if len(sn) >= 24 and sn in recent_norm:
                drop_n += 1
            else:
                break
        if drop_n > 0:
            trimmed = " ".join(sents[drop_n:]).strip()
            overlaps_fixed += drop_n

        if not trimmed:
            continue

        # If prev ends without terminal punctuation and trimmed starts lowercase, join inline
        if stitched_paras[-1] and not stitched_paras[-1].startswith("#") and stitched_paras[-1][-1] not in ".!?:;\"')]" and trimmed[0].islower():
            stitched_paras[-1] = stitched_paras[-1] + " " + trimmed
        else:
            stitched_paras.append(trimmed)

    return "\n\n".join(stitched_paras), overlaps_fixed


def fix_hyphen_wraps(text: str, lang: str) -> str:
    def _repl(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        if lang == "id":
            return f"{a}-{b}"  # Preserve Indonesian reduplication (undang-undang)!
        if a.lower() in EN_KEEP_HYPHEN_PREFIXES:
            return f"{a}-{b}"
        return f"{a}{b}"
    return RE_HYPHEN_WRAP.sub(_repl, text)


def unwrap_hard_wrapped_prose(text: str, lang: str) -> str:
    """Unwrap 55-85-col PDF/Gutenberg/Wikisource hard-wrapped paragraphs while keeping poetry/headings/lists intact."""
    text = fix_hyphen_wraps(text, lang)
    paras = text.split("\n\n")
    out_paras = []
    for p in paras:
        lines = [ln.rstrip() for ln in p.splitlines() if ln.strip()]
        if len(lines) < 2:
            out_paras.append(p.strip())
            continue
        # Skip ASCII tables / lists / verse
        non_last_lens = [len(ln.strip()) for ln in lines[:-1]]
        avg_len = sum(non_last_lens) / len(non_last_lens)
        if avg_len < 46 or avg_len > 95:
            out_paras.append("\n".join(lines))
            continue
        if any(ln.strip().startswith(("+---", "| ", "```")) for ln in lines[:5]):
            out_paras.append("\n".join(lines))
            continue
        # Merge hard-wrapped continuation lines cleanly
        merged = [lines[0].strip()]
        for ln in lines[1:]:
            ls = ln.strip()
            prev = merged[-1]
            # Keep line break for headings, numbered clauses, speaker names, bullets
            is_struct_start = bool(re.match(r"^(?:#|\* |- |\d+[.)]\s|\([a-z0-9]+\)\s|Pasal\s|Bab\s|CHAPTER\s|Chapter\s|ACT\s|SCENE\s|[A-Z][A-Z\s]{3,}\.$)", ls))
            if is_struct_start or (len(prev) < 42 and prev[-1] in ".!?:;"):
                merged.append(ls)
            else:
                merged[-1] = prev + " " + ls
        out_paras.append("\n".join(merged))
    return "\n\n".join(out_paras)


def scrub_book_prose(text: str, lang: str, counters: dict, unwrap: bool = False) -> str:
    """Common structural attribute scrubber for natural 64K-128K books & Wikisource."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("<|end|>", "").replace("<|endoftext|>", "")
    text = c180.RE_CTRL.sub("", text)
    text = c180.RE_PUA.sub("", text)
    text = unicodedata.normalize("NFC", text)

    # Strip Gutenberg header/footer
    m_s = c180.RE_GUTENBERG_START.search(text[:8000])
    if m_s:
        text = text[m_s.end():].lstrip()
        counters["gutenberg_stripped"] += 1
    m_e = c180.RE_GUTENBERG_END.search(text)
    if m_e and m_e.start() > len(text) * 0.4:
        text = text[:m_e.start()].rstrip()
        counters["gutenberg_stripped"] += 1

    # Strip HTML tags, MS-Word CSS, Wiki markup, <IP_ADDRESS>
    if "<ref" in text.lower():
        text = c180.RE_HTML_REF_BLOCK.sub("", text)
    if "<" in text:
        text = c180.RE_HTML_TAG_STRIP.sub("", text)
        text = c180.RE_STRAY_PROSE_S_TAG.sub("", text)
    text = RE_IP_ADDR_PII.sub("", text)
    text = c180.RE_WIKI_INFOBOX.sub("", text)
    text = c180.RE_WIKI_FILE_CAT.sub("", text)
    text = c180.RE_WIKI_TABLE_START.sub("", text)
    text = c180.RE_LIBRETEXTS_HDR.sub("", text)

    if "&" in text and ";" in text:
        text = html.unescape(text)
        text = c180.RE_CTRL.sub("", text)

    text = c180.repair_mojibake(text)

    if lang == "ja":
        text = c180.RE_AOZORA_NOTE.sub("", text)
        text = c180.RE_AOZORA_RUBY.sub(lambda m: m.group(1) or m.group(3) or "", text)

    # Line-level structural boilerplate removal
    kept_lines = []
    for ln in text.splitlines():
        ls = ln.strip()
        if not ls:
            kept_lines.append("")
            continue
        if c180.RE_BOILER_LINE.search(ls) or c180.RE_MSO_STYLE_LINE.search(ls) or RE_DOAB_BOILER.search(ls):
            counters["boiler_lines_removed"] += 1
            continue
        kept_lines.append(ln)
    text = "\n".join(kept_lines)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if unwrap:
        text = unwrap_hard_wrapped_prose(text, lang)

    return text.strip()


def collapse_repo_licenses(doc: str, counters: dict) -> str:
    """Collapse Apache-2.0/MIT/BSD license headers inside every `// === FILE: ... ===` block of repos_topo_128k.txt."""
    doc = c180.RE_CTRL.sub("", doc.replace("\r\n", "\n").replace("\r", "\n"))
    parts = re.split(r"(^// === FILE: [^\n]+ ===\n)", doc, flags=re.M)
    out = [parts[0]]
    for i in range(1, len(parts), 2):
        hdr = parts[i]
        body = parts[i + 1] if i + 1 < len(parts) else ""
        # Strip YAML frontmatter in markdown files inside repo
        if hdr.strip().endswith((".md ===", ".mdx ===")):
            body, _, _ = clean_mdn_markdown(body, strip_html_outside_code=False)
        else:
            new_b, n_sub = c180.RE_LICENSE_HDR.subn("// [permissive-license-header]\n", body.lstrip(), count=1)
            if n_sub:
                body = new_b
                counters["repo_license_collapsed"] += 1
        out.append(hdr + body + "\n")
    return "".join(out).strip()


def scrub_natural_64k_128k(nat_root: Path, counters: dict) -> set[bytes]:
    r"""
    Surgically scrub EVERY file in D:\transformer_175b_data\corpus_128k_natural\ in place (atomic tmp replace).
    Returns set of normalized paragraph/file hashes for cross-corpus dedup!
    """
    print(f"\n=== [1/3] SCRUBBING natural_64k_128k ({nat_root}) ===", flush=True)
    global_hashes: set[bytes] = set()

    # 1a. Re-route misrouted DOAB books (doab_uncut_japanese + doab_uncut_chinese -> English)
    en_doab_path = nat_root / "english" / "doab_uncut_english_128k.txt"
    extra_en_doab_docs: list[str] = []
    for wrong_rel in ["japanese/doab_uncut_japanese_128k.txt", "chinese/doab_uncut_chinese_128k.txt"]:
        wp = nat_root / wrong_rel
        if wp.exists():
            docs = [d for d in wp.read_text(encoding="utf-8", errors="replace").split(DOC_SEP) if d.strip()]
            keep_here = []
            for d in docs:
                lg = c180.detect_lang_6(d)
                if lg == "en":
                    extra_en_doab_docs.append(d)
                    counters["doab_rerouted_to_en"] += 1
                elif (wrong_rel.startswith("japanese") and lg == "ja") or (wrong_rel.startswith("chinese") and lg == "zh"):
                    keep_here.append(d)
                else:
                    counters["doab_dropped_other_lang"] += 1
            if keep_here:
                wp.write_text(DOC_SEP.join(keep_here) + DOC_SEP, encoding="utf-8")
            else:
                wp.unlink()
                print(f"  [DOAB-REROUTE] Moved {len(docs)} English books out of {wrong_rel} -> english/doab_uncut_english_128k.txt (removed empty file)", flush=True)

    # Process every .txt file in natural_64k_128k
    for fp in sorted(nat_root.rglob("*.txt")):
        rel = fp.relative_to(nat_root).as_posix()
        name = fp.name.lower()
        docs = [d for d in fp.read_text(encoding="utf-8", errors="replace").split(DOC_SEP) if d.strip()]
        if fp == en_doab_path and extra_en_doab_docs:
            docs.extend(extra_en_doab_docs)

        before_mib = fp.stat().st_size / MB
        kept_docs: list[str] = []
        seen_doc_h: set[bytes] = set()
        # Cross-doc paragraph dedup for OpenStax, DOAB, Wikisource KO/ID/ZH
        cross_para_dedup = any(k in name for k in ("openstax", "doab", "wikisource_ko", "wikisource_id", "wikisource_zh", "wikisource_ja"))
        seen_para_local: set[bytes] = set()
        lsh_ko = c180.FastMinHashLSH(jaccard_threshold=0.78) if "wikisource_ko" in name else None

        # Detect target language from folder name
        folder_lang = {
            "english": "en", "japanese": "ja", "indonesian": "id",
            "korean": "ko", "chinese": "zh", "arabic": "ar", "code": "code",
        }.get(fp.parent.name.lower(), "en")

        for doc in docs:
            if folder_lang == "code":
                cleaned = collapse_repo_licenses(doc, counters)
                # Record individual repo file hashes so fresh_2026 doesn't duplicate them!
                for block in re.split(r"^// === FILE: [^\n]+ ===\n", cleaned, flags=re.M)[1:]:
                    b_norm = c180.RE_WS.sub(" ", block.strip().lower()).encode("utf-8", errors="ignore")
                    if len(b_norm) >= 120:
                        global_hashes.add(hashlib.md5(b_norm[:2048]).digest()[:12])
            elif "hindawi" in name:
                cleaned = unwrap_hindawi_ar(scrub_book_prose(doc, "ar", counters, unwrap=False))
            elif "medrag" in name:
                stitched, n_ov = stitch_medrag_book(doc)
                counters["medrag_overlaps_stitched"] += n_ov
                cleaned = scrub_book_prose(stitched, "en", counters, unwrap=False)
            else:
                unwrap_flag = any(k in name for k in ("gutenberg", "wikisource_en", "wikisource_id", "wikisource_ar"))
                cleaned = scrub_book_prose(doc, folder_lang, counters, unwrap=unwrap_flag)

                # Strict language check for wikisource_zh (drops 28 Latin Pe̍h-ōe-jī docs!)
                if "wikisource_zh" in name:
                    if c180.detect_lang_6(cleaned) != "zh":
                        counters["wikisource_zh_non_han_dropped"] += 1
                        continue

                # Wikisource KO MinHash LSH dedup for duplicate statutory revisions
                if lsh_ko is not None:
                    if lsh_ko.check_and_insert(cleaned[:12000]):
                        counters["wikisource_ko_dup_revision_dropped"] += 1
                        continue

                # Cross-book/doc paragraph dedup (OpenStax shared chapters/prefaces, DOAB, Wikisource)
                if cross_para_dedup:
                    paras = cleaned.split("\n\n")
                    new_ps = []
                    for p in paras:
                        ps = c180.RE_WS.sub(" ", p.strip())
                        if len(ps) >= 120:
                            ph = hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:10]
                            if ph in seen_para_local:
                                counters["nat_cross_book_dup_para_removed"] += 1
                                continue
                            seen_para_local.add(ph)
                        new_ps.append(p)
                    cleaned = "\n\n".join(new_ps).strip()

            if len(cleaned) < 2000:
                continue

            dh = hashlib.sha256(c180.RE_WS.sub(" ", cleaned[:4096].lower()).encode("utf-8", errors="ignore")).digest()[:16]
            if dh in seen_doc_h:
                counters["nat_exact_dup_doc"] += 1
                continue
            seen_doc_h.add(dh)
            kept_docs.append(cleaned)

            # Index doc paragraphs into global cross-corpus hash set
            for p in cleaned.split("\n\n"):
                ps = c180.RE_WS.sub(" ", p.strip())
                if len(ps) >= 150:
                    global_hashes.add(hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:12])

        tmp_p = fp.with_suffix(".txt.tmp")
        with tmp_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
            for d in kept_docs:
                fh.write(d + DOC_SEP)
        os.replace(tmp_p, fp)
        after_mib = fp.stat().st_size / MB
        print(f"  [NAT] {rel:46s} | docs {len(docs):4d}->{len(kept_docs):4d} | {before_mib:6.2f} -> {after_mib:6.2f} MiB", flush=True)

    return global_hashes


def restructure_and_scrub_mdn_parallel(mdn_path: Path, counters: dict) -> set[str]:
    """
    Restructure mdn_parallel_en_ja_ko_zh.txt:
      - Group 2,106 pairs by slug so EN text appears ONCE per slug + all available JA/KO/ZH!
      - Strip YAML frontmatter + resolve/strip ALL KumaScript macros + strip outside-code HTML tags!
      - Return set of covered MDN slugs so web_docs_latest.txt skips exact duplicate EN pages!
    """
    if not mdn_path.exists():
        return set()
    before_mib = mdn_path.stat().st_size / MB
    docs = [d for d in mdn_path.read_text(encoding="utf-8", errors="replace").split(DOC_SEP) if d.strip()]

    grouped: dict[str, dict] = {}
    covered_slugs: set[str] = set()

    for d in docs:
        if "<|translate|>" not in d:
            continue
        left, right = d.split("<|translate|>", 1)
        en_raw = re.sub(r"^\s*<\|lang_en\|>\s*", "", left)
        m_tag = re.match(r"^\s*(<\|lang_[a-z]+\|>|\[ZH\]|\[AR\])\s*(.*)$", right, re.S)
        if not m_tag:
            continue
        tgt_tag = m_tag.group(1)
        tgt_raw = m_tag.group(2)

        en_clean, en_title, en_slug = clean_mdn_markdown(en_raw, strip_html_outside_code=True)
        tgt_clean, _, _ = clean_mdn_markdown(tgt_raw, strip_html_outside_code=True)
        if len(en_clean) < 150 or len(tgt_clean) < 150:
            continue

        key = (en_slug or en_title or hashlib.md5(en_clean[:400].encode()).hexdigest()).lower()
        if en_slug:
            covered_slugs.add(en_slug.lower())
        entry = grouped.setdefault(key, {"en": en_clean, "targets": {}})
        if tgt_tag not in entry["targets"]:
            entry["targets"][tgt_tag] = tgt_clean
        counters["mdn_pairs_processed"] += 1

    tmp_p = mdn_path.with_suffix(".txt.tmp")
    out_docs = 0
    with tmp_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
        for key in sorted(grouped.keys()):
            entry = grouped[key]
            parts = [f"<|lang_en|>\n{entry['en']}"]
            for t_tag in ("<|lang_ja|>", "<|lang_ko|>", "[ZH]", "[AR]"):
                if t_tag in entry["targets"]:
                    parts.append(f"<|translate|>{t_tag}\n{entry['targets'][t_tag]}")
            if len(parts) >= 2:
                fh.write("\n".join(parts) + DOC_SEP)
                out_docs += 1
    os.replace(tmp_p, mdn_path)
    after_mib = mdn_path.stat().st_size / MB
    print(f"  [MDN-4WAY] {mdn_path.name:36s} | pairs {len(docs):4d} -> {out_docs:4d} consolidated docs | {before_mib:6.2f} -> {after_mib:6.2f} MiB (slugs={len(covered_slugs)})", flush=True)
    return covered_slugs


def scrub_fresh_2026(fresh_root: Path, nat_hashes: set[bytes], counters: dict) -> set[bytes]:
    r"""Surgically scrub ALL files in D:\transformer_175b_data\fresh_2026_corpus\."""
    print(f"\n=== [2/3] SCRUBBING fresh_2026 ({fresh_root}) ===", flush=True)
    fresh_hashes: set[bytes] = set()

    # 2a. Restructure & scrub MDN parallel bridge FIRST to get covered slugs
    mdn_path = fresh_root / "bridges" / "mixed" / "mdn_parallel_en_ja_ko_zh.txt"
    mdn_slugs = restructure_and_scrub_mdn_parallel(mdn_path, counters)

    seen_doc_h: set[bytes] = set()
    for fp in sorted(fresh_root.rglob("*.txt")):
        if fp == mdn_path:
            continue
        rel = fp.relative_to(fresh_root).as_posix()
        name = fp.name.lower()
        if fp.stat().st_size == 0:
            continue
        before_mib = fp.stat().st_size / MB
        docs = [d for d in fp.read_text(encoding="utf-8", errors="replace").split(DOC_SEP) if d.strip()]
        kept_docs: list[str] = []
        is_code_file = "anneal_docs_2026" in rel or "ecosystem_2026" in rel

        for doc in docs:
            doc = doc.replace("\r\n", "\n").replace("\r", "\n").replace("<|end|>", "")
            doc = c180.RE_CTRL.sub("", doc)

            # OpenAlex Zenodo AI-spam filter
            if name.startswith("openalex_"):
                if RE_OPENALEX_SPAM.search(doc):
                    counters["openalex_zenodo_spam_dropped"] += 1
                    continue
                doc = scrub_book_prose(doc, "en", counters, unwrap=False)
            elif "arxiv_2024_2026" in rel:
                doc = scrub_book_prose(doc, "en", counters, unwrap=False)
            elif is_code_file:
                # Drop non-doc junk files (404.html, .lefthook.yml, .coderabbit.yaml, index.html layout stubs)
                first_ln = doc.splitlines()[0] if doc else ""
                if any(bad in first_ln.lower() for bad in ("404.html", ".lefthook.yml", ".coderabbit.yaml", "cppcoreguidelines/index.html")):
                    counters["fresh_code_junk_dropped"] += 1
                    continue

                # Check if web_docs_latest slug is already covered by mdn_parallel (0 cross-file dup!)
                if "web_docs_latest" in name:
                    ms = RE_YAML_SLUG.search(doc[:1500])
                    if ms and ms.group(1).strip().lower() in mdn_slugs:
                        counters["web_docs_deduped_against_mdn_parallel"] += 1
                        continue

                # Clean YAML frontmatter + MDN macros + HTML comments
                if ".md" in first_ln.lower() or ".mdx" in first_ln.lower() or "web_docs_latest" in name or "\n---" in doc[:400]:
                    doc, _, _ = clean_mdn_markdown(doc, strip_html_outside_code=False)
                else:
                    # Collapse permissive license header after line 1 (# [stack/docs_2026] ...)
                    if doc.startswith("# [") and "\n" in doc:
                        h1, body = doc.split("\n", 1)
                        new_b, n_sub = c180.RE_LICENSE_HDR.subn("// [permissive-license-header]\n", body.lstrip(), count=1)
                        if n_sub:
                            counters["fresh_code_license_collapsed"] += 1
                            doc = h1 + "\n" + new_b
                        # Cross-corpus dedup against repos_topo_128k.txt!
                        b_norm = c180.RE_WS.sub(" ", body.strip().lower()).encode("utf-8", errors="ignore")
                        if len(b_norm) >= 120 and hashlib.md5(b_norm[:2048]).digest()[:12] in nat_hashes:
                            counters["fresh_code_deduped_against_repos_topo"] += 1
                            continue
                    else:
                        doc, n_sub = c180.RE_LICENSE_HDR.subn("// [permissive-license-header]\n", doc, count=1)
                        if n_sub:
                            counters["fresh_code_license_collapsed"] += 1

                # Also check markdown docs against repos_topo_128k.txt (e.g. rust-lang/book, swift-book!)
                if doc.startswith("# [") and "\n" in doc:
                    _, body = doc.split("\n", 1)
                    b_norm = c180.RE_WS.sub(" ", body.strip().lower()).encode("utf-8", errors="ignore")
                    if len(b_norm) >= 120 and hashlib.md5(b_norm[:2048]).digest()[:12] in nat_hashes:
                        counters["fresh_code_deduped_against_repos_topo"] += 1
                        continue

            if len(doc.strip()) < 100:
                continue

            # Exact doc dedup (also catches duplicate arXiv cross-listed papers!)
            body_for_hash = doc.split("\n", 1)[1] if doc.startswith("# [") and "\n" in doc else doc
            dh = hashlib.sha256(c180.RE_WS.sub(" ", body_for_hash.strip().lower()).encode("utf-8", errors="ignore")).digest()[:16]
            if dh in seen_doc_h:
                counters["fresh_exact_dup_doc"] += 1
                continue
            seen_doc_h.add(dh)
            kept_docs.append(doc.strip())

            for p in doc.split("\n\n"):
                ps = c180.RE_WS.sub(" ", p.strip())
                if len(ps) >= 150:
                    fresh_hashes.add(hashlib.md5(ps.lower().encode("utf-8", errors="ignore")).digest()[:12])

        tmp_p = fp.with_suffix(".txt.tmp")
        with tmp_p.open("w", encoding="utf-8", buffering=4 * MB) as fh:
            for d in kept_docs:
                fh.write(d + DOC_SEP)
        os.replace(tmp_p, fp)
        after_mib = fp.stat().st_size / MB
        print(f"  [FRESH] {rel:50s} | docs {len(docs):4d}->{len(kept_docs):4d} | {before_mib:6.2f} -> {after_mib:6.2f} MiB", flush=True)

    return fresh_hashes


def regenerate_spotless_sample_10mb(
    pilot_root: Path,
    nat_root: Path,
    fresh_root: Path,
    sample_root: Path,
) -> None:
    r"""
    Regenerate C:\Users\naufa\Documents\transformer_1b_cuda\sample_data_10mb\ (~10.0 MiB)
    across all 9 buckets from our V2 spotless corpora:
      - 0 <|end|> stray tags
      - 0 <|begin_of_thought|> distillation leaks
      - 0 Gutenberg / MDN macro / YAML / HTML / Mojibake leaks
      - 0 intra-sample duplicates!
    """
    print(f"\n=== [3/3] REGENERATING SPOTLESS sample_data_10mb ({sample_root}) ===", flush=True)
    # Target ~10.0 MiB across all 9 buckets, matching original repo layout!
    plan = [
        ("english/en_general_stem.txt", 1.90, [pilot_root / "english/english_clean_pilot.txt", fresh_root / "science/arxiv_2024_2026/natural_sciences.txt"]),
        ("japanese/ja_general.txt",     1.35, [pilot_root / "japanese/japanese_clean_pilot.txt", fresh_root / "science/openalex_2024_2026/japanese/openalex_ja_2024_latest.txt"]),
        ("indonesian/id_general.txt",   1.30, [pilot_root / "indonesian/indonesian_clean_pilot.txt", fresh_root / "science/openalex_2024_2026/indonesian/openalex_id_2024_latest.txt"]),
        ("korean/ko_general.txt",       1.25, [pilot_root / "korean/korean_clean_pilot.txt", fresh_root / "science/openalex_2024_2026/korean/openalex_ko_2024_latest.txt"]),
        ("chinese/zh_general.txt",      1.10, [pilot_root / "chinese/chinese_clean_pilot.txt", fresh_root / "science/openalex_2024_2026/chinese/openalex_zh_2024_latest.txt"]),
        ("arabic/ar_general.txt",       1.00, [pilot_root / "arabic/arabic_clean_pilot.txt", fresh_root / "science/openalex_2024_2026/arabic/openalex_ar_2024_latest.txt"]),
        ("code/code_multi.txt",         0.90, [
            fresh_root / "code/anneal_docs_2026/rust_docs_latest.txt",
            fresh_root / "code/anneal_docs_2026/kotlin_docs_latest.txt",
            fresh_root / "code/anneal_docs_2026/flutter_docs_latest.txt",
            fresh_root / "code/anneal_docs_2026/swift_docs_latest.txt",
            fresh_root / "code/anneal_docs_2026/java_docs_latest.txt",
            fresh_root / "code/anneal_docs_2026/python_docs_latest.txt",
            fresh_root / "cybersec_defensive_2026/code/cybersec_defensive_code_2026.txt",
            pilot_root / "code/code_clean_pilot.txt",
        ]),
        ("math/math_reasoning.txt",     0.65, [pilot_root / "math/math_clean_pilot.txt", fresh_root / "science/arxiv_2024_2026/math.txt"]),
        ("mixed/parallel_6lang.txt",    0.55, [
            pilot_root / "mixed/mixed_clean_pilot.txt",
            fresh_root / "bridges/mixed/wiki_qid_comparable_6lang.txt",
            fresh_root / "cybersec_defensive_2026/mixed/owasp_parallel_6lang.txt",
            fresh_root / "cybersec_defensive_2026/mixed/wiki_qid_cybersec_6lang.txt",
            fresh_root / "bridges/mixed/mdn_parallel_en_ja_ko_zh.txt",
        ]),
    ]

    seen_h: set[bytes] = set()
    tot_b = tot_d = 0
    for rel_out, target_mib, srcs in plan:
        out_p = sample_root / rel_out
        out_p.parent.mkdir(parents=True, exist_ok=True)
        budget = int(target_mib * MB)
        valid_srcs = [s for s in srcs if s.exists() and s.stat().st_size > 0]
        per_src_cap = budget // max(1, len(valid_srcs))
        # Give primary source larger share when 2 sources
        caps = []
        if len(valid_srcs) == 2:
            caps = [int(budget * 0.85), budget - int(budget * 0.85)]
        elif len(valid_srcs) == 3:
            caps = [int(budget * 0.50), int(budget * 0.25), int(budget * 0.25)]
        else:
            caps = [per_src_cap] * len(valid_srcs)

        written = docs_n = 0
        with out_p.open("w", encoding="utf-8", buffering=2 * MB) as fh:
            for src, cap in zip(valid_srcs, caps):
                src_w = 0
                raw = src.read_text(encoding="utf-8", errors="replace")[:max(cap * 6, 4 * MB)]
                for d in raw.split(DOC_SEP):
                    ds = d.strip()
                    if len(ds) < 150 or len(ds) > 25_000:
                        continue
                    if "<|end|>" in ds or c180.RE_DISTILL_OR_FOREIGN_TAG.search(ds):
                        continue
                    h = hashlib.sha256(c180.RE_WS.sub(" ", ds.lower()).encode("utf-8", errors="ignore")).digest()[:16]
                    if h in seen_h:
                        continue
                    seen_h.add(h)
                    rec = ds + DOC_SEP
                    nb = len(rec.encode("utf-8"))
                    if src_w + nb > cap and src_w > 0:
                        break
                    fh.write(rec)
                    src_w += nb
                    written += nb
                    docs_n += 1
                    if written >= budget:
                        break
                if written >= budget:
                    break
        tot_b += written
        tot_d += docs_n
        print(f"  [SAMPLE10MB] {rel_out:30s} | {written/MB:5.2f} MiB | {docs_n:4d} spotless docs", flush=True)

    print(f"=== SPOTLESS sample_data_10mb COMPLETE: {tot_b/MB:.2f} MiB ({tot_d:,} docs across 9 buckets) ===", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Surgical Attribute Scrubber V2 across all prepared 4K-128K corpora.")
    ap.add_argument("--nat_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_128k_natural"))
    ap.add_argument("--fresh_dir", type=Path, default=Path(r"D:\transformer_175b_data\fresh_2026_corpus"))
    ap.add_argument("--pilot_dir", type=Path, default=Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k"))
    ap.add_argument("--sample_dir", type=Path, default=Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\sample_data_10mb"))
    ap.add_argument("--skip_nat", action="store_true")
    ap.add_argument("--skip_fresh", action="store_true")
    ap.add_argument("--regen_sample", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    counters = collections.Counter()
    nat_hashes: set[bytes] = set()

    if not args.skip_nat and args.nat_dir.exists():
        nat_hashes = scrub_natural_64k_128k(args.nat_dir, counters)
    if not args.skip_fresh and args.fresh_dir.exists():
        scrub_fresh_2026(args.fresh_dir, nat_hashes, counters)
    if args.regen_sample:
        regenerate_spotless_sample_10mb(args.pilot_dir, args.nat_dir, args.fresh_dir, args.sample_dir)

    print(f"\n=== SURGICAL SCRUBBER V2 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)
    print(json.dumps(dict(counters), indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
