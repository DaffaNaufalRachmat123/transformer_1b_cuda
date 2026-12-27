"""pair_ok — 6-language heuristic bitext alignment check (EN/JA/ID/KO/ZH/AR).

Kept dependency-free (stdlib only) so the LaBSE filter has no hidden imports
beyond sentence-transformers. Runs cheap structural checks before LaBSE scoring
to reject untranslated copies, swapped columns, extreme length ratios, number
mismatches, and URL-spam boilerplate.
"""

import re

LONG_URL_RE = re.compile(r"https?://\S{200,}", re.I)
KANA_RE = re.compile(r"[\u3040-\u30ff\uff66-\uff9f]")
CJK_RE = re.compile(r"[\u3040-\u30ff\uff66-\uff9f\u3400-\u4dbf\u4e00-\u9fff]")
HAN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
ARABIC_RE = re.compile(r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff]")
LATIN_RE = re.compile(r"[A-Za-z]")
DIGITS_RE = re.compile(r"\d+")

_SCRIPT_CHECK = {
    "en": lambda s: bool(LATIN_RE.search(s)),
    "id": lambda s: bool(LATIN_RE.search(s)),
    "ja": lambda s: bool(KANA_RE.search(s) and CJK_RE.search(s)),
    "zh": lambda s: bool(HAN_RE.search(s)),
    "ko": lambda s: bool(HANGUL_RE.search(s)),
    "ar": lambda s: bool(ARABIC_RE.search(s)),
}


def _length_bounds(lang: str):
    if lang in ("ja", "zh", "ko"):
        return (4, 350)
    return (8, 500)


def pair_ok(src: str, tgt: str, src_lang: str = "en", tgt_lang: str = "ja") -> bool:
    """Reject misaligned bitext pairs for any pair among EN/JA/ID/KO/ZH/AR."""
    src, tgt = src.strip(), tgt.strip()
    if not src or not tgt:
        return False
    if src.casefold() == tgt.casefold():
        return False
    if "\ufffd" in src or "\ufffd" in tgt:
        return False

    s_lo, s_hi = _length_bounds(src_lang)
    t_lo, t_hi = _length_bounds(tgt_lang)
    if not (s_lo <= len(src) <= s_hi) or not (t_lo <= len(tgt) <= t_hi):
        return False

    s_chk = _SCRIPT_CHECK.get(src_lang)
    t_chk = _SCRIPT_CHECK.get(tgt_lang)
    if s_chk and not s_chk(src):
        return False
    if t_chk and not t_chk(tgt):
        return False

    # Prevent swapped/merged CJK columns on Latin-script sides
    if src_lang in ("en", "id") and tgt_lang in ("ja", "zh") and len(CJK_RE.findall(src)) > 3:
        return False
    if tgt_lang in ("en", "id") and src_lang in ("ja", "zh") and len(CJK_RE.findall(tgt)) > 3:
        return False

    ratio = len(src) / max(1, len(tgt))
    if src_lang in ("en", "id") and tgt_lang in ("ja", "zh"):
        if not (0.6 <= ratio <= 6.5):
            return False
    elif src_lang in ("ja", "zh") and tgt_lang in ("en", "id"):
        if not (0.15 <= ratio <= 1.8):
            return False
    else:
        if not (0.25 <= ratio <= 4.5):
            return False

    de, dj = set(DIGITS_RE.findall(src)), set(DIGITS_RE.findall(tgt))
    if de and dj and not (de & dj):
        return False
    if len(de) >= 2 and not dj:
        return False
    if len(dj) >= 2 and not de:
        return False

    return not (LONG_URL_RE.search(src) or LONG_URL_RE.search(tgt))
