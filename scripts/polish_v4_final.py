#!/usr/bin/env python3
r"""
polish_v4_final.py — Ultra-fast surgical post-polish pass (no MinHash re-run) that
eliminates the tiny post-dedup residuals (odd code fences created when paragraph-dedup
removed a fence boundary, trailing whitespace, residual HTML/MDN tags inside MDN parallel,
unclosed EOF book quotes, OCR spaced-letter lines, and residual code syntax glitches).
"""
from __future__ import annotations

import collections
import html
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, r"D:\transformer_175b_data\.tmp")
import clean_dedup_corpus_180b as c180
import deep_scan_full_exhaustive as ds
import audit_v4_exhaustive as av4
import integrate_korpus_bahasa_into_180b as ikb
import clean_v4_seven_layer as cv4

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024


def fix_doc_fast(doc: str, is_code: bool, is_lit: bool, is_ja: bool, expected_lang: str | None) -> tuple[str | None, bool]:
    """Return (fixed_doc_or_None, was_modified)."""
    # Quick check via exact audit predicate: if 0 hits, leave untouched!
    hits = av4.check_doc_v4_layers(
        doc,
        is_code=is_code,
        is_literary_book=is_lit,
        is_ja=is_ja,
        expected_lang=expected_lang,
        enc=None,
        do_token_check=False,
    )
    if not hits:
        return doc, False

    t = unicodedata.normalize("NFC", doc.replace("\r\n", "\n").replace("\r", "\n"))

    # 1. Strip trailing ws & collapse 3+ newlines
    t = "\n".join(ln.rstrip() for ln in t.splitlines())
    t = re.sub(r"\n{3,}", "\n\n", t).strip()

    # 2. Close any odd markdown code fence (e.g. from paragraph-dedup removing fence half)
    if "```" in t:
        fences = list(av4.RE_FENCE_LINE.finditer(t))
        if len(fences) % 2 == 1:
            last_m = fences[-1]
            t = t[: last_m.start()].rstrip() if not t[last_m.end():].strip() else (t + "\n```")

    if is_code:
        # Re-run exact code syntax check; drop only the few truly broken syntax snippets
        if av4.check_code_syntax_linear(t) or av4.has_fast_repeat_loop(t):
            return None, True
        return t, True

    # Prose surgical fixes
    if any(k in hits for k in ("html_tag_in_prose", "truncated_html_tag", "html_entity_unescaped", "mdn_macro_leak", "foreign_tok_or_unk", "nav_cookie_boiler_lines", "ocr_spaced_letters")):
        parts = cv4.RE_FENCE_SPLIT.split(t) if "```" in t else [t]
        out_p = []
        for idx, p in enumerate(parts):
            if idx % 2 == 1:
                out_p.append(p)
                continue
            p = ikb.RE_HTML_TAG_ANY.sub(" ", p)
            p = av4.RE_TRUNC_HTML_TAG.sub("", p)
            p = ikb.RE_MDN_STRIP.sub("", p)
            p = ds.RE_FOREIGN_TOK_PROSE.sub("", p)
            if "&" in p and ";" in p:
                p = html.unescape(p)
                p = ds.RE_HTML_ENTITY.sub("", p)
            lns = []
            for ln in p.splitlines():
                ls = ln.strip()
                if ls and len(ls) < 220 and ds.RE_NAV_BOILER.search(ls):
                    continue
                if ls and av4.RE_SPACED_LETTERS.search(ls):
                    # Collapse spaced letters like "I n t r o" or drop line if short
                    if len(ls) < 120:
                        continue
                    ln = av4.RE_SPACED_LETTERS.sub(" ", ln)
                lns.append(ln.rstrip())
            out_p.append("\n".join(lns))
        t = re.sub(r"\n{3,}", "\n\n", "".join(out_p)).strip()

    if "book_eof_unclosed_quote" in hits:
        paras = t.split("\n\n")
        while len(paras) >= 2 and (paras[-1].count("「") > paras[-1].count("」") or paras[-1].count("«") > paras[-1].count("»")):
            paras.pop()
        t = "\n\n".join(paras).strip()

    if "bof_truncated_fragment" in hits:
        paras = t.split("\n\n")
        if len(paras) >= 2:
            t = "\n\n".join(paras[1:]).strip()
        else:
            return None, True

    if "dangling_punct_eof" in hits:
        t = cv4.trim_to_last_sentence(t)

    if len(t) < 90:
        return None, True

    # Final verification: if still has structural hits, drop cleanly
    hits2 = av4.check_doc_v4_layers(
        t,
        is_code=False,
        is_literary_book=is_lit,
        is_ja=is_ja,
        expected_lang=expected_lang,
        enc=None,
        do_token_check=False,
    )
    if hits2:
        return None, True
    return t, True


def main() -> int:
    t0 = time.time()
    roots = [
        ("fresh_2026", Path(r"D:\transformer_175b_data\fresh_2026_corpus")),
        ("natural_64k_128k", Path(r"D:\transformer_175b_data\corpus_128k_natural")),
        ("clean_pilot_4k_32k", Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k")),
        ("sample_10mb", Path(r"C:\Users\naufa\Documents\transformer_1b_cuda\sample_data_10mb")),
    ]
    print("=== V4.1 SURGICAL RESIDUAL POLISH (ZERO REGRESSIONS) ===", flush=True)
    files_changed = 0
    docs_fixed = 0
    docs_dropped = 0
    for gname, root in roots:
        if not root.exists():
            continue
        is_lit = (gname == "natural_64k_128k")
        for fp in sorted(root.rglob("*.txt")):
            rel = fp.relative_to(root).as_posix()
            code_mode = av4.is_raw_code_file(fp)
            ja_mode = ds.is_japanese_file(fp)
            expected_lang = ds.FOLDER_EXPECTED_LANG.get(fp.parent.name.lower())
            tmp_p = fp.with_suffix(".txt.p41tmp")
            changed = False
            kept = 0
            dropped = 0
            fixed = 0
            try:
                with tmp_p.open("w", encoding="utf-8", buffering=2 * MB) as out:
                    for doc in av4.iter_docs_safe(fp):
                        res, mod = fix_doc_fast(doc, code_mode, is_lit and not code_mode, ja_mode, expected_lang)
                        if mod:
                            changed = True
                        if res is None:
                            dropped += 1
                            continue
                        if mod:
                            fixed += 1
                        out.write(res + DOC_SEP)
                        kept += 1
                if changed and kept > 0:
                    os.replace(tmp_p, fp)
                    files_changed += 1
                    docs_fixed += fixed
                    docs_dropped += dropped
                    print(f"  [POLISHED] {gname}/{rel:48s} | fixed={fixed:4d} dropped={dropped:4d} kept={kept:6d}", flush=True)
                else:
                    tmp_p.unlink(missing_ok=True)
            except OSError as e:
                tmp_p.unlink(missing_ok=True)
                print(f"  [SKIP LOCKED] {gname}/{rel}: {e}", flush=True)
    print(f"=== V4.1 POLISH DONE in {time.time() - t0:.1f}s | files_changed={files_changed} fixed={docs_fixed} dropped={docs_dropped} ===", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
