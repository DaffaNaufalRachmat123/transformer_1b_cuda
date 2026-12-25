"""Stage-5 --verifier_cmd 'python3 scripts/typescript_addon/verifier.py'.
Routes TS via the existing setup field (passed through by the CUDA trainer).
"""
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
import uuid
from collections import Counter
from pathlib import Path

MARKERS_FACT_ATTR = {
    "capital": {"en": ["capital"], "ja": ["首都"]},
    "currency": {"en": ["currency"], "ja": ["通貨"]},
    "official_language": {"en": ["official language", "language"], "ja": ["公用語"]},
    "population": {"en": ["population", "people"], "ja": ["人口", "人です", "住んでいます"]},
    "highest_point": {"en": ["highest point"], "ja": ["一番高い", "最高地点"]},
    "continent_of": {
        "en": ["in africa", "in europe", "in asia", "in north america", "in south america", "in oceania", "continent"],
        "ja": ["アフリカ", "ヨーロッパ", "アジア", "北アメリカ", "南アメリカ", "オセアニア", "大陸"],
    },
    "area": {"en": ["area", "square kilometer", "km²", "sq km"], "ja": ["面積", "平方キロメートル"]},
    "element_symbol": {"en": ["chemical symbol", "symbol"], "ja": ["化学記号", "元素記号"]},
    "element_number": {"en": ["atomic number"], "ja": ["原子番号"]},
}
NUMERIC_FACT_CATS = {"population", "area", "element_number", "birth_year", "death_year", "founded_year", "release_year"}
SHORT_FACT_CATS = {"element_symbol"}
QA_COLLAPSE_RE = re.compile(
    r"(?i)^(?:sure[,!.]|here(?:'s|\s+is)\s+(?:the|your|a|my)\s+(?:translation|english|japanese|answer|result)|certainly[,!.]\s+(?:here|the\s+translation)|i am an ai|as an ai|translation:|はい、(?:翻訳|英語|日本語)|承知(?:しました|いたしました)[。、!！]\s*(?:以下|翻訳|英語|日本語)|以下が翻訳|翻訳します)"
)
CODE_BLEED_RE = re.compile(r'```|\{"tool"\s*:|<function=|def\s+\w+\(|export\s+function\s+')

MARKER = 'typescript-contract-v1'
IMAGE = 'ts-addon-verifier:v1'


def run(code, inputs, *, type_tests=None):
    name = 'ts-reward-'+uuid.uuid4().hex
    code = re.sub(r'<\|think\|>.*?(?:<\|/think\|>|</\|?think\|?>|$)', '', code, flags=re.S).strip()
    fence = re.fullmatch(r'```(?:typescript|ts)?\s*\n(.*?)\n```',code,re.S)
    cmd = ['docker','run','--rm','-i','--name',name,'--network=none','--read-only',
           '--cap-drop=ALL','--security-opt=no-new-privileges','--pids-limit=48',
           '--memory=384m','--cpus=1','--log-driver=none','--ulimit','fsize=2097152:2097152',
           '--tmpfs','/tmp:rw,noexec,nosuid,size=16m,mode=1777',IMAGE if type_tests is None else 'ts-addon-verifier:v2']
    try:
        with tempfile.TemporaryFile() as stdout:
            proc = subprocess.run(cmd,input=json.dumps({'code':fence[1] if fence else code,'inputs':inputs,'typeTests':type_tests}).encode(),stdout=stdout,stderr=subprocess.DEVNULL,timeout=20)
            if proc.returncode in (125,126,127):
                raise RuntimeError('Docker verifier unavailable; check image and daemon')
            if proc.returncode or stdout.tell()>65536:
                return None
            stdout.seek(0)
            return json.loads(stdout.read())
    except (ValueError,UnicodeError):
        return None
    except subprocess.TimeoutExpired:
        subprocess.run(['docker','rm','-f',name],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        return None


def same(a,b):
    return json.dumps(a,sort_keys=True)==json.dumps(b,sort_keys=True)


def verify_tool_call(raw_code: str, expected_json: str) -> int:
    """Deterministic verifier for `code11-tool-v1` (zero Docker overhead).

    Accepts exact JSON tool call matching expected tool & target. For `read` with
    line spans, rewards exact path plus strong span overlap (>= 50% IoU or
    start/end within +/- 5 lines) so minor boundary shifts still learn cleanly.
    """
    try:
        exp = json.loads(expected_json)
    except Exception:
        return 0
    s = re.sub(r'<\|think\|>.*?(?:<\|/think\|>|</\|?think\|?>|$)', '', raw_code or '', flags=re.S).strip()
    s = s.removesuffix('<|end|>').strip()
    fence = re.fullmatch(r'```(?:json)?\s*\n?(.*?)\n?```', s, re.S)
    if fence:
        s = fence[1].strip()
    try:
        got = json.loads(s)
    except Exception:
        return 0
    if not isinstance(got, dict) or got.get('tool') != exp.get('tool'):
        return 0
    tool = exp.get('tool')
    if tool in ('outline', 'search', 'run_test'):
        key = 'path' if tool == 'outline' else ('query' if tool == 'search' else 'test')
        return int(str(got.get(key, '')).strip() == str(exp.get(key, '')).strip())
    if tool == 'read':
        if str(got.get('path', '')).strip() != str(exp.get('path', '')).strip():
            return 0
        if 'start' in exp and 'end' in exp:
            try:
                gs, ge = int(got['start']), int(got['end'])
                es, ee = int(exp['start']), int(exp['end'])
            except (KeyError, TypeError, ValueError):
                return 0
            if ge < gs or (ge - gs) > 80:
                return 0
            inter = max(0, min(ge, ee) - max(gs, es) + 1)
            union = max(1, max(ge, ee) - min(gs, es) + 1)
            return int((inter / union) >= 0.5 or (abs(gs - es) <= 5 and abs(ge - ee) <= 5))
        return int(str(got.get('symbol', '')).strip() == str(exp.get('symbol', '')).strip())
    if tool == 'edit':
        return int(
            str(got.get('path', '')).strip() == str(exp.get('path', '')).strip()
            and str(got.get('old', '')).strip() == str(exp.get('old', '')).strip()
            and str(got.get('new', '')).strip() == str(exp.get('new', '')).strip()
        )
    return 0


def _strip_cot(raw: str) -> str:
    s = re.sub(r'<\|think\|>.*?(?:<\|/think\|>|</\|?think\|?>|$)', '', raw or '', flags=re.S).strip()
    return s.removesuffix('<|end|>').strip()


def _has_ja(s: str) -> bool:
    return any('\u3040' <= c <= '\u9fff' or '\u3000' <= c <= '\u303f' for c in s)


def _has_lat(s: str) -> bool:
    return bool(re.search(r'[A-Za-z]{2,}', s))


def _norm_fact_text(s: str, lang: str) -> str:
    s = unicodedata.normalize('NFKC', s or '').strip()
    if lang == 'en':
        s = ''.join(ch for ch in unicodedata.normalize('NFKD', s.casefold()) if not unicodedata.combining(ch))
    s = s.replace('’', "'").replace('‘', "'")
    s = re.sub(r'[‐‑‒–—―]', '-', s)
    s = re.sub(r'[\(\)\[\]\{\}",.。:：;；!?！？/\\]', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()


REPETITION_HACK_RE = re.compile(r'(.{8,64}?)(?:\s*\1){2,}', re.S)
TOKEN_REPEAT_RE = re.compile(r'\b(\w{2,})\b(?:\s+\1\b){3,}', re.I)
TRANS_CHATTER_RE = re.compile(
    r'^(?:here\s+is\s+the\s+translation|translation\s*:|translated\s+text\s*:|以下が翻訳|翻訳結果|翻訳\s*[:：])',
    re.I,
)
ABSTENTION_PATTERNS = {
    'en': re.compile(
        r"\b(?:do not know|don't know|cannot verify|can't verify|do not have|don't have|"
        r"not available|unavailable|cannot answer|can't answer|cannot provide|can't provide|"
        r"cannot know|cannot see|not provided|not included|not mentioned|not stated|not listed|"
        r"no information|no mention|no record|does not state|does not mention|does not list|"
        r"does not contain|abstain from guessing|cannot guess|no reliable information|"
        r"unable to verify|cannot determine|unable to confirm|unable to provide|unable to answer|"
        r"unable to determine|do not possess verified information|lack sufficient information|"
        r"no verified information|refrain from answering)\b",
        re.I,
    ),
    'ja': re.compile(
        r"(?:分かりません|わかりません|持っていません|確認できない|確認できません|回答できません|"
        r"お答えできません|お答えすることはできません|アクセスできない|アクセスできません|"
        r"含まれていない|含まれておらず|含まれておりません|記載がない|記載されていない|記載はなく|記載がございません|"
        r"記述がない|記述はない|示すことはできません|特定できません|不明です|分かりかねます|"
        r"お答えいたしかねます|回答いたしかねます|確認いたしかねます|特定いたしかねます|判断いたしかねます|"
        r"差し控えさせていただきます|確かな情報がございません|情報がございません|存じ上げません|存じておりません)"
    ),
    'id': re.compile(
        r"\b(?:tidak memiliki informasi|tidak tahu|tidak mengetahui|tidak tersedia|tidak dapat memverifikasi|"
        r"tidak bisa menjawab|tidak dapat menjawab|tidak disebutkan|tidak tercantum|"
        r"tidak memiliki akses|tidak disertakan|tidak dapat mengetahui|belum tersedia)\b",
        re.I,
    ),
}


def _anti_hack_multiplier(pred: str, mode: str = 'fact') -> float:
    """Anti-reward-hacking guard returning a [0.0, 1.0] multiplier."""
    if not pred:
        return 0.0
    if REPETITION_HACK_RE.search(pred) or TOKEN_REPEAT_RE.search(pred):
        return 0.0
    if mode == 'fact':
        # Guard against shotgun keyword-stuffing (e.g. listing 5+ cities/dates/numbers)
        if pred.count('/') >= 3 or pred.count('|') >= 3 or pred.count(';') >= 4:
            return 0.0
        if len(re.findall(r'(?:^|\n)\s*[-*•]\s+', pred)) >= 3:
            return 0.25
        if len(pred) > 260:
            return 0.75
    elif mode == 'trans':
        if TRANS_CHATTER_RE.search(pred.strip()):
            return 0.60
    return 1.0


def verify_abstention_anchor(raw_code: str, default_lang: str = 'en') -> float:
    """Smooth [0.0, 1.0] reward for honest abstention without fabricated values."""
    pred = _strip_cot(raw_code)
    if not pred or len(pred) > 360 or CODE_BLEED_RE.search(pred):
        return 0.0
    if _anti_hack_multiplier(pred, mode='fact') == 0.0:
        return 0.0
    lang = (default_lang or 'en').lower()
    if lang == 'ja':
        if not _has_ja(pred):
            return 0.0
    else:
        if not _has_lat(pred) or _has_ja(pred):
            return 0.0
    pat = ABSTENTION_PATTERNS.get(lang, ABSTENTION_PATTERNS['en'])
    if not pat.search(pred):
        return 0.0
    # Penalize if it abstains AND still fabricates currency/percentages/phone numbers
    if re.search(r'(?:\$\d+|Rp\s?\d+|090-\d{4}|%\s*$)', pred):
        return 0.2
    concise = 1.0 if len(pred) <= 220 and len(pred.splitlines()) <= 2 else 0.85
    return round(concise, 4)


def _canonical_num(tok: str) -> str:
    t = (tok or '').replace(',', '').strip()
    if not t:
        return ''
    try:
        v = float(t)
    except ValueError:
        return t
    if abs(v - round(v)) < 1e-9:
        return str(int(round(v)))
    return f'{v:.6f}'.rstrip('0').rstrip('.')


def verify_fact_anchor(raw_code: str, expected_val: str, spec_json: str, default_lang: str = 'en') -> float:
    """Smooth [0.0, 1.0] reward optimizing lang_ok, value_hit, attr_ok, and subj_bind."""
    pred = _strip_cot(raw_code)
    if not pred or len(pred) > 480 or CODE_BLEED_RE.search(pred):
        return 0.0
    try:
        spec = json.loads(spec_json) if spec_json else {}
    except Exception:
        spec = {}
    lang = str(spec.get('lang') or default_lang or 'en').lower()
    cat = str(spec.get('category') or '')
    subj = str(spec.get('subject') or '')
    val = str(spec.get('value') or expected_val or '')
    aliases = [val] + [str(a) for a in (spec.get('aliases') or []) if a]

    # 1) Hard language gate
    if lang == 'ja':
        if not _has_ja(pred):
            return 0.0
    else:
        if not _has_lat(pred) or _has_ja(pred):
            return 0.0

    # 2) Exact eval_facts-compatible value_hit
    raw_nfkc = unicodedata.normalize('NFKC', pred)
    pred_norm = _norm_fact_text(pred, lang)
    pred_compact = re.sub(r'\s+', '', pred_norm)
    pred_nums = {_canonical_num(m) for m in re.findall(r'\d+(?:\.\d+)?', raw_nfkc.replace(',', ''))}
    pred_nums.discard('')
    pred_toks = {t.casefold() for t in re.findall(r'[A-Za-z0-9]+', raw_nfkc)}

    v_hit = False
    for cand in aliases:
        if not cand:
            continue
        if cat in NUMERIC_FACT_CATS:
            c_nums = {_canonical_num(m) for m in re.findall(r'\d+(?:\.\d+)?', unicodedata.normalize('NFKC', cand).replace(',', ''))}
            c_nums.discard('')
            if c_nums and (c_nums & pred_nums):
                v_hit = True
                break
        elif cat in SHORT_FACT_CATS or (len(cand.strip()) <= 3 and cand.strip().isascii() and cand.strip().isalpha()):
            if cand.strip().casefold() in pred_toks:
                v_hit = True
                break
        else:
            cn = _norm_fact_text(cand, lang)
            cc = re.sub(r'\s+', '', cn)
            if not cn:
                continue
            if re.fullmatch(r'[a-z0-9 ]+', cn):
                if re.search(r'(?<![a-z0-9])' + re.escape(cn) + r'(?![a-z0-9])', pred_norm):
                    v_hit = True
                    break
            else:
                if cn in pred_norm or (cc and cc in pred_compact) or (lang == 'ja' and cn.replace('・', '') in pred_norm.replace('・', '')):
                    v_hit = True
                    break

    # 3) Attribute precision (`attr_ok` + wrong-attribute penalty)
    markers = MARKERS_FACT_ATTR.get(cat, {}).get(lang, [])
    probe = pred.lower() if lang == 'en' else pred
    a_ok = None
    wrong_attr = False
    if markers:
        a_ok = any((m.lower() if lang == 'en' else m) in probe for m in markers)
        if not a_ok:
            for other_cat, mdict in MARKERS_FACT_ATTR.items():
                if other_cat == cat:
                    continue
                if any((m.lower() if lang == 'en' else m) in probe for m in mdict.get(lang, [])):
                    wrong_attr = True
                    break

    # 4) Subject binding + concise single-answer hygiene
    subj_norm = _norm_fact_text(subj, lang)
    subj_ok = True if not subj_norm else (subj_norm in pred_norm or re.sub(r'\s+', '', subj_norm) in pred_compact)
    concise = len(pred.splitlines()) <= 2 and len(pred) <= 240

    if a_ok is not None:
        score = (0.65 if v_hit else 0.0) + (0.25 if a_ok else 0.0) + (0.05 if subj_ok else 0.0) + (0.05 if concise else 0.0)
        if wrong_attr:
            score = max(0.0, score - 0.25)
    else:
        score = (0.80 if v_hit else 0.0) + (0.10 if subj_ok else 0.0) + (0.10 if concise else 0.0)
    # Anti-reward-hacking guard: penalize shotgun numeric stuffing & repetition loops
    if cat in NUMERIC_FACT_CATS and len(pred_nums) >= 4:
        score *= 0.25
    score *= _anti_hack_multiplier(pred, mode='fact')
    return round(min(1.0, max(0.0, score)), 4)


def _chrf6(ref: str, hyp: str) -> float:
    def _n(s: str) -> str:
        s = unicodedata.normalize('NFKC', s or '').casefold()
        return re.sub(r'[^\w\u3040-\u30ff\u4e00-\u9fff]', '', s)
    r, h = _n(ref), _n(hyp)
    if not r or not h:
        return 0.0
    tot, orders = 0.0, 0
    for k in range(1, 7):
        rg = Counter(r[i:i + k] for i in range(len(r) - k + 1))
        hg = Counter(h[i:i + k] for i in range(len(h) - k + 1))
        if not rg or not hg:
            continue
        m = sum(min(c, rg.get(g, 0)) for g, c in hg.items())
        p = m / sum(hg.values())
        rc = m / sum(rg.values())
        tot += 0.0 if (p + rc) == 0 else (2.0 * p * rc / (p + rc))
        orders += 1
    return tot / orders if orders else 0.0


def verify_trans_anchor(raw_code: str, expected_ref: str, spec_json: str) -> float:
    """Smooth [0.0, 1.0] reward optimizing chrF, lang_ok, anti-QA collapse, and length/sentence fidelity."""
    pred = _strip_cot(raw_code)
    if not pred or not expected_ref or CODE_BLEED_RE.search(pred) or QA_COLLAPSE_RE.search(pred):
        return 0.0
    try:
        spec = json.loads(spec_json) if spec_json else {}
    except Exception:
        spec = {}
    direction = str(spec.get('dir') or 'en-ja').lower()
    src_text = str(spec.get('src') or '')

    # 1) Hard language & anti-copy gate
    if direction == 'en-ja':
        if not _has_ja(pred):
            return 0.0
    else:
        if not _has_lat(pred) or _has_ja(pred):
            return 0.0
    if src_text and _chrf6(src_text, pred) > 0.90 and len(src_text) > 12:
        return 0.0  # copied source untranslated

    # 2) Core character n-gram fidelity (chrF-6)
    base = _chrf6(expected_ref, pred)

    # 3) Brevity/verbosity length-ratio guard + multi-sentence completeness
    rlen = max(1, len(expected_ref.strip()))
    hlen = len(pred.strip())
    ratio = hlen / rlen
    if ratio < 0.45:
        len_pen = max(0.2, ratio / 0.45)
    elif ratio > 1.85:
        len_pen = max(0.2, 1.85 / ratio)
    else:
        len_pen = 1.0

    # Sentence & paragraph alignment for multi-sentence / multi-paragraph documents
    ref_sents = len([x for x in re.split(r'[.!?。！？]+', expected_ref) if x.strip()])
    hyp_sents = len([x for x in re.split(r'[.!?。！？]+', pred) if x.strip()])
    sent_bonus = 1.0 if ref_sents <= 1 else (1.0 if abs(ref_sents - hyp_sents) <= max(1, ref_sents // 4) else 0.85)
    ref_paras = len([x for x in re.split(r'\n\s*\n', expected_ref.strip()) if x.strip()])
    hyp_paras = len([x for x in re.split(r'\n\s*\n', pred.strip()) if x.strip()])
    para_bonus = 1.0 if ref_paras <= 1 else (1.0 if hyp_paras == ref_paras else (0.92 if abs(hyp_paras - ref_paras) == 1 else 0.78))
    hack_mult = _anti_hack_multiplier(pred, mode='trans')

    return round(min(1.0, max(0.0, base * len_pen * sent_bonus * para_bonus * hack_mult)), 4)


NIJU_BAITO_KEIGO_RE = re.compile(
    r"(?:おっしゃられ|ご覧になられ|お召し上がりになられ|召し上がられ|お見えになられ|お越しになられ|"
    r"お帰りになられ|お休みになられ|お聞きになられ|お読みになられ|ご存じになられ|伺われ|拝見され|"
    r"申し上げられ|いたされ|よろしかったでしょうか|になりますでしょうか)"
)
UCHI_SOTO_INVERSION_RE = re.compile(
    r"(?:(?:私|わたくし|弊社|私ども)(?:が|は|も)[^。、\n]{0,14}(?:おっしゃ|いらっしゃ|ご覧にな|召し上が|なさ[っりるい]|くださ[っりるい])|"
    r"(?:お客様|貴社|御社|先生)(?:が|は)[^。、\n]{0,14}(?:参りまし|伺いまし|拝見しまし|拝見いたし|申し上げまし|存じており))"
)
JA_CASUAL_END_RE = re.compile(r"(?:だよ|だね|だぜ|じゃん|だよね|だったよ|するよ|したよ|ないよ|かな)[。！？!?]?\s*$")
EN_CASUAL_SLANG_RE = re.compile(
    r"\b(?:wanna|gonna|gotta|kinda|sorta|yeah|yep|nope|nah|asap|pls|plz|thx|ya|ain't|btw|imo|tbh)\b",
    re.I,
)
EN_CONTRACTION_RE = re.compile(
    r"\b(?:can't|won't|don't|didn't|doesn't|isn't|aren't|wasn't|weren't|haven't|hasn't|hadn't|wouldn't|couldn't|shouldn't|i'm|you're|we're|they're|it's|that's|let's|here's|there's)\b",
    re.I,
)
HONORIFIC_REG_MARKERS = {
    "ja_sonkei": re.compile(
        r"(?:いらっしゃ|おっしゃ|ご覧|召し上が|なさ[っりるい]|くださ[っりるい]|ご存じ|お見えにな|お越しにな|"
        r"お休みにな|お[一-龥ぁ-ん]{1,6}にな[っりる]|ご[一-龥]{2,6}にな[っりる]|いただけます|いただきまし|様|貴社|御社)"
    ),
    "ja_kenjou": re.compile(
        r"(?:申し上げ|申します|申しており|伺[っいいます]|拝見|頂戴|差し上げ|お目にかか|拝読|拝聴|存じ上げ|"
        r"存じており|参りま|いたしま|させていただ|お[一-龥ぁ-ん]{1,6}(?:いたし|します)|ご[一-龥]{2,6}(?:いたし|します)|弊社|わたくし|私ども)"
    ),
    "ja_teichou": re.compile(
        r"(?:ございます|おります|いたします|と申します|と呼ばれており|とされており|に位置しており)"
    ),
    "ja_epistolary": re.compile(
        r"(?:恐れ入りますが|恐縮ですが|お手数(?:ですが|をおかけ)|差し支えなければ|平素より|ご査収|ご教示|ご高覧|"
        r"ご健勝|ご清栄|賜り|謹んで|厚く御礼|何卒|よろしくお願い申し上げます|失礼いたします|幸甚に存じ)"
    ),
    "ja_teinei": re.compile(r"(?:です|ます|でした|ました|ません|ください|でしょうか)"),
    "en_polite": re.compile(
        r"\b(?:please|could you|would you|would like|thank you|appreciate|excuse me|pardon|may i|happy to)\b",
        re.I,
    ),
    "en_formal": re.compile(
        r"\b(?:would you mind|could you please|would appreciate|greatly appreciate|grateful|at your earliest convenience|"
        r"please find|on behalf of|please be advised|in accordance with|sincerely|respectfully|kindly|assist|inquire|"
        r"regarding|furthermore|therefore|apologize|unable to|confirm|provide|require|pleasure)\b",
        re.I,
    ),
    "en_diplomatic": re.compile(
        r"\b(?:regret to inform|sincerely apologize|deeply honored|distinct honor|would you be so kind|cordially|"
        r"utmost|consideration|understanding|inconvenience|on behalf of|excellency|your honor|dr\.|prof\.|sir|madam|"
        r"refrain from|unable to|greatly appreciate|privilege)\b",
        re.I,
    ),
}


def verify_honorific_anchor(raw_code: str, expected_ref: str, spec_json: str, default_lang: str = 'ja') -> float:
    """Deterministic [0.0, 1.0] reward for cross-domain honorifics & free-form prompt boundary fidelity."""
    pred = _strip_cot(raw_code)
    if not pred or CODE_BLEED_RE.search(pred) or QA_COLLAPSE_RE.search(pred):
        return 0.0
    try:
        spec = json.loads(spec_json) if spec_json else {}
    except Exception:
        spec = {}

    lang = str(spec.get('lang') or default_lang or 'ja').lower()
    submode = str(spec.get('submode') or 'trans').lower()
    target_reg = str(spec.get('target_reg') or ('ja_teichou' if lang == 'ja' else 'en_formal')).lower()
    src_text = str(spec.get('src') or '')
    forbid_cues = [str(c).strip() for c in (spec.get('forbid_cues') or []) if str(c).strip()]
    forbid_pats = [str(p).strip() for p in (spec.get('forbid_patterns') or []) if str(p).strip()]

    # 1) Hard language & prompt-cue anti-bleed gate
    if lang == 'ja':
        if not _has_ja(pred):
            return 0.0
    else:
        if not _has_lat(pred) or _has_ja(pred):
            return 0.0
    pred_low = pred.lower()
    for cue in forbid_cues:
        if cue.lower() in pred_low:
            return 0.0
    for fp in forbid_pats:
        if fp in pred:
            return 0.0
    if src_text and _chrf6(src_text, pred) > 0.92 and len(src_text) > 12 and submode == 'trans':
        return 0.0

    # 2) Hard grammatical / register violation gate
    if lang == 'ja':
        if NIJU_BAITO_KEIGO_RE.search(pred) or UCHI_SOTO_INVERSION_RE.search(pred):
            return 0.0
        if target_reg != 'ja_casual' and JA_CASUAL_END_RE.search(pred):
            return 0.0
    else:
        if target_reg in ('en_formal', 'en_diplomatic', 'en_polite') and EN_CASUAL_SLANG_RE.search(pred):
            return 0.0
        if target_reg in ('en_formal', 'en_diplomatic') and EN_CONTRACTION_RE.search(pred):
            return 0.0

    # 3) Register adherence score
    if target_reg == 'ja_casual':
        has_stiff = bool(re.search(r'(?:ございます|いたします|申し上げます|恐れ入りますが|です。|ます。)', pred))
        reg_score = 0.15 if has_stiff else 1.0
    elif target_reg == 'en_casual':
        has_stiff = bool(re.search(r'\b(?:at your earliest convenience|regret to inform|hereby|sincerely apologize)\b', pred, re.I))
        reg_score = 0.15 if has_stiff else 1.0
    elif target_reg in HONORIFIC_REG_MARKERS:
        if HONORIFIC_REG_MARKERS[target_reg].search(pred):
            reg_score = 1.0
        elif lang == 'ja' and HONORIFIC_REG_MARKERS['ja_teinei'].search(pred):
            reg_score = 0.35
        elif lang == 'en' and not EN_CONTRACTION_RE.search(pred) and not EN_CASUAL_SLANG_RE.search(pred):
            reg_score = 0.70 if submode == 'fact' else 0.35
        else:
            reg_score = 0.0
    else:
        reg_score = 1.0

    if reg_score == 0.0:
        return 0.0

    # 4) Submode content fidelity score (Multiplicative chrF-first & Anti-Boilerplate Padding)
    reg_mult = 1.0 if reg_score >= 0.95 else (0.82 if reg_score >= 0.70 else 0.45)

    if submode == 'fact':
        fact_spec = json.dumps({
            'lang': lang,
            'category': spec.get('category', ''),
            'subject': spec.get('subject', ''),
            'value': spec.get('value') or expected_ref,
            'aliases': spec.get('aliases') or [],
        }, ensure_ascii=False)
        content_score = verify_fact_anchor(pred, str(spec.get('value') or expected_ref), fact_spec, lang)
        if content_score < 0.5:
            return round(min(0.08, content_score * 0.15), 4)
        return round(min(1.0, max(0.0, content_score * reg_mult)), 4)

    if submode == 'abstention':
        content_score = verify_abstention_anchor(pred, lang)
        if content_score < 0.5:
            return 0.0
        return round(min(1.0, max(0.0, content_score * reg_mult)), 4)

    if not expected_ref:
        return 0.0

    # Penalize unprompted letter header/footer boilerplate stuffing that destroys non-template chrF precision
    BOILERPLATE_LETTER_RE = re.compile(
        r'(?:平素より(?:大変|格別)|いつも大変お世話になっております|ご査収のほどよろしくお願い申し上げます|'
        r'敬具\s*$|^Dear\s+[A-Z]|(?:Respectfully|Sincerely|Cordially)\s+yours[,.\s]*$)',
        re.I | re.M,
    )
    bp_pen = 1.0
    if not BOILERPLATE_LETTER_RE.search(expected_ref) and BOILERPLATE_LETTER_RE.search(pred):
        bp_pen = 0.30

    base = _chrf6(expected_ref, pred)
    rlen = max(1, len(expected_ref.strip()))
    ratio = len(pred.strip()) / rlen
    if ratio < 0.55:
        len_pen = max(0.15, ratio / 0.55)
    elif ratio > 1.55:
        len_pen = max(0.15, 1.55 / ratio)
    else:
        len_pen = 1.0

    ref_sents = len([x for x in re.split(r'[.!?。！？]+', expected_ref) if x.strip()])
    hyp_sents = len([x for x in re.split(r'[.!?。！？]+', pred) if x.strip()])
    sent_bonus = 1.0 if ref_sents <= 1 else (1.0 if abs(ref_sents - hyp_sents) <= max(1, ref_sents // 4) else 0.85)
    ref_paras = len([x for x in re.split(r'\n\s*\n', expected_ref.strip()) if x.strip()])
    hyp_paras = len([x for x in re.split(r'\n\s*\n', pred.strip()) if x.strip()])
    para_bonus = 1.0 if ref_paras <= 1 else (1.0 if hyp_paras == ref_paras else (0.92 if abs(ref_paras - hyp_paras) == 1 else 0.78))

    content_score = base * len_pen * sent_bonus * para_bonus * bp_pen * _anti_hack_multiplier(pred, mode='trans')
    return round(min(1.0, max(0.0, content_score * reg_mult)), 4)


def _check_css_syntax(css_text: str, min_decls: int = 2) -> bool:
    """Deterministic CSS/SCSS structural validator: balanced braces/parens/comments and valid declarations."""
    if not css_text or css_text.count("/*") != css_text.count("*/"):
        return False
    clean = re.sub(r"/\*.*?\*/", "", css_text, flags=re.S)
    depth = 0
    saw_block = False
    for ch in clean:
        if ch == "{":
            depth += 1
            saw_block = True
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    if not saw_block or depth != 0:
        return False
    if clean.count("(") != clean.count(")"):
        return False
    decls = re.findall(r"(?:--[\w-]+|[a-zA-Z][\w-]*)\s*:\s*[^;{}]+;", clean)
    return len(decls) >= min_decls


def _check_unified_diff_hunks(diff_text: str) -> tuple[bool, list[str]]:
    """Verify valid `diff --git` sections and exact `@@ -l,c +l,c @@` hunk line-count arithmetic."""
    files = re.findall(r"^diff --git a/(\S+) b/(\S+)", diff_text, flags=re.M)
    if not files:
        return False, []
    paths = [b for _, b in files]
    lines = diff_text.splitlines()
    i = 0
    n = len(lines)
    saw_hunk = False
    while i < n:
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", lines[i])
        if not m:
            i += 1
            continue
        saw_hunk = True
        old_expected = int(m.group(2)) if m.group(2) is not None else 1
        new_expected = int(m.group(4)) if m.group(4) is not None else 1
        old_seen = 0
        new_seen = 0
        i += 1
        while i < n and not lines[i].startswith(("@@ ", "diff --git ")):
            ln = lines[i]
            if ln.startswith("\\ No newline"):
                i += 1
                continue
            if ln.startswith("+") and not ln.startswith("+++"):
                new_seen += 1
            elif ln.startswith("-") and not ln.startswith("---"):
                old_seen += 1
            elif ln.startswith(" ") or ln == "":
                old_seen += 1
                new_seen += 1
            else:
                break
            i += 1
        if old_seen != old_expected or new_seen != new_expected:
            return False, paths
    return saw_hunk, paths


def verify_web_ts_css(raw_code: str, expected_ref: str, spec_json: str) -> float:
    """Deterministic zero-Docker verifier (`web-ts-css-v1`) for CSS3, paired TSX+CSS Modules, tsconfig JSON, & multi-file diffs."""
    pred = _strip_cot(raw_code)
    if not pred or pred.count("```") % 2 != 0:
        return 0.0
    try:
        spec = json.loads(spec_json) if spec_json else {}
    except Exception:
        spec = {}

    submode = str(spec.get("submode") or "css_contract").lower()
    forbid_pats = [str(x) for x in (spec.get("forbid_patterns") or []) if str(x)]
    for fp in forbid_pats:
        if fp.lower() in pred.lower():
            return 0.0

    if submode == "css_contract":
        m = re.findall(r"```(?:css|scss)\s*\n(.*?)```", pred, flags=re.S | re.I)
        css_body = m[-1].strip() if m else pred.strip()
        if not _check_css_syntax(css_body, int(spec.get("min_decls") or 3)):
            return 0.0
        if spec.get("forbid_important", True) and "!important" in css_body.lower():
            return 0.0
        reqs = [str(t) for t in (spec.get("require_tokens") or []) if str(t)]
        hits = sum(1 for t in reqs if t.lower() in css_body.lower())
        return round(hits / len(reqs), 4) if reqs else 1.0

    if submode == "tsx_css_pair":
        css_blocks = re.findall(r"```(?:css|scss)\s*\n(.*?)```", pred, flags=re.S | re.I)
        tsx_blocks = re.findall(r"```(?:tsx|typescript|ts)\s*\n(.*?)```", pred, flags=re.S | re.I)
        if not css_blocks or not tsx_blocks:
            return 0.0
        css_body, tsx_body = css_blocks[-1].strip(), tsx_blocks[-1].strip()
        if not _check_css_syntax(css_body, int(spec.get("min_decls") or 3)):
            return 0.0
        if spec.get("forbid_important", True) and "!important" in css_body.lower():
            return 0.0
        if re.search(r":\s*any\b|@ts-ignore", tsx_body):
            return 0.0
        # Cross-file selector binding check: every `styles.foo` / `styles['foo']` in TSX must exist as `.foo` in CSS!
        refs = set(re.findall(r"\bstyles\.([A-Za-z_]\w*)", tsx_body)) | set(
            re.findall(r"\bstyles\[\s*['\"]([\w-]+)['\"]\s*\]", tsx_body)
        )
        if not refs:
            return 0.0
        defined = set(re.findall(r"\.([A-Za-z_][\w-]*)\b", re.sub(r"/\*.*?\*/", "", css_body, flags=re.S)))
        bound_ratio = sum(1 for c in refs if c in defined) / len(refs)
        if bound_ratio < 1.0:
            return round(0.25 * bound_ratio, 4)
        req_css = [str(t) for t in (spec.get("require_css_tokens") or []) if str(t)]
        req_tsx = [str(t) for t in (spec.get("require_tsx_tokens") or []) if str(t)]
        c_ok = (sum(1 for t in req_css if t.lower() in css_body.lower()) / len(req_css)) if req_css else 1.0
        t_ok = (sum(1 for t in req_tsx if t in tsx_body) / len(req_tsx)) if req_tsx else 1.0
        return round(0.5 * c_ok + 0.5 * t_ok, 4)

    if submode == "json_config":
        jb = re.findall(r"```(?:json|jsonc)?\s*\n(.*?)```", pred, flags=re.S | re.I)
        raw_j = jb[-1].strip() if jb else pred.strip()
        try:
            parsed = json.loads(raw_j)
        except Exception:
            return 0.0
        if not isinstance(parsed, dict):
            return 0.0
        req_kv = spec.get("require_kv") or {}
        if not req_kv:
            return 1.0
        matched = 0
        for dotted_k, exp_v in req_kv.items():
            cur = parsed
            ok = True
            for part in str(dotted_k).split("."):
                if isinstance(cur, dict) and part in cur:
                    cur = cur[part]
                else:
                    ok = False
                    break
            if ok and cur == exp_v:
                matched += 1
        return round(matched / len(req_kv), 4)

    if submode == "multifile_diff":
        db = re.findall(r"```(?:diff|patch)?\s*\n(diff --git .*?)```", pred, flags=re.S)
        diff_body = db[-1].strip() if db else pred.strip()
        ok_hunks, paths = _check_unified_diff_hunks(diff_body)
        if not ok_hunks or len(paths) < int(spec.get("min_files") or 2):
            return 0.0
        req_exts = [str(e).lower() for e in (spec.get("require_exts") or []) if str(e)]
        for ext in req_exts:
            if not any(p.lower().endswith(ext) for p in paths):
                return 0.0
        plus_lines = "\n".join(ln[1:] for ln in diff_body.splitlines() if ln.startswith("+") and not ln.startswith("+++"))
        minus_lines = "\n".join(ln[1:] for ln in diff_body.splitlines() if ln.startswith("-") and not ln.startswith("---"))
        req_add = [str(a) for a in (spec.get("require_added") or []) if str(a)]
        req_rem = [str(r) for r in (spec.get("require_removed") or []) if str(r)]
        a_score = (sum(1 for a in req_add if a in plus_lines) / len(req_add)) if req_add else 1.0
        r_score = (sum(1 for r in req_rem if r in minus_lines) / len(req_rem)) if req_rem else 1.0
        return round(0.7 * a_score + 0.3 * r_score, 4)

    return 0.0


def main(req,out):
    legacy, rewards = [], {}
    rows = [json.loads(l) for l in Path(req).read_text().splitlines() if l.strip()]
    for row in rows:
        if row.get('setup') == 'code11-repo-v1':
            sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code11'))
            from repo_reward import reward
            rewards[row['id']] = reward(row['tests'],row['code'])
            continue
        if row.get('setup') == 'code11-tool-v1':
            rewards[row['id']] = verify_tool_call(row.get('code',''), row.get('expected',''))
            continue
        if row.get('setup') == 'fact-anchor-v1':
            rewards[row['id']] = verify_fact_anchor(row.get('code',''), row.get('expected',''), row.get('tests',''), row.get('lang','en'))
            continue
        if row.get('setup') == 'trans-anchor-v1':
            rewards[row['id']] = verify_trans_anchor(row.get('code',''), row.get('expected',''), row.get('tests',''))
            continue
        if row.get('setup') == 'abstention-anchor-v1':
            rewards[row['id']] = verify_abstention_anchor(row.get('code',''), row.get('lang','en'))
            continue
        if row.get('setup') == 'honorific-anchor-v1':
            rewards[row['id']] = verify_honorific_anchor(row.get('code',''), row.get('expected',''), row.get('tests',''), row.get('lang','ja'))
            continue
        if row.get('setup') == 'web-ts-css-v1':
            rewards[row['id']] = verify_web_ts_css(row.get('code',''), row.get('expected',''), row.get('tests',''))
            continue
        if row.get('setup') == 'typescript-types-v2':
            rewards[row['id']] = int(run(row['code'], [], type_tests=row['tests']) is True)
            continue
        if row.get('setup') in ('typescript-path-v1','code11-path-v1'):
            value = re.sub(r'<\|think\|>.*?<\|/think\|>', '', row.get('code',''), flags=re.S).strip()
            rewards[row['id']] = int(bool(row.get('expected')) and value == row['expected'])
            continue
        if row.get('setup') != MARKER:
            legacy.append(row)
            continue
        cases=json.loads(row['tests'])
        rewards[row['id']]=int(same(run(row['code'],cases['inputs']),cases['outputs']))
    if legacy:
        with tempfile.TemporaryDirectory() as work:
            r,o=Path(work)/'req',Path(work)/'out'
            r.write_text(''.join(json.dumps(v)+'\n' for v in legacy))
            project_verifier=Path('scripts/rl_verifier.py').resolve()
            subprocess.run([sys.executable,str(project_verifier),r,o],check=True)
            rewards.update({v['id']:v['reward'] for v in map(json.loads,o.read_text().splitlines())})
    Path(out).write_text(''.join(json.dumps({'id':v['id'],'reward':rewards[v['id']]})+'\n' for v in rows))


if __name__=='__main__':
    main(*sys.argv[1:])
