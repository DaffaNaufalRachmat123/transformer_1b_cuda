#!/usr/bin/env python3
"""audit_crosslingual_leakage.py — End-to-end leakage & exposure auditor (P1.03).

Functions:
  - allowed(row, source_by_fact, unseen, denied_suites)
  - audit_structured(rows, source_by_fact, unseen, denied_suites)
  - scan_free_text(corpus_root, probes, unseen, exposures, ...)
  - verify_exposures(corpus_root, exposures)

Fails build (exit 1) if:
  - any confirmed leakage (wrong language, unseen fact present, denied suite, question n-gram)
  - any unreviewed quarantine candidate
  - any registered source fact never appeared in training corpus
  - any mandatory manifest is missing
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    DOC_SEP,
    LANGS,
    SCHEMA_VERSION,
    file_sha256,
    normalize_lang,
    normalize_text_nfc,
    stable_sha256,
)


def compute_corpus_hash(corpus_root: Path) -> tuple[str, int]:
    """Deterministic SHA-256 fingerprint over all .txt/.jsonl files under corpus_root (BUG-01)."""
    if not corpus_root.exists():
        return "", 0
    if corpus_root.is_file():
        files = [corpus_root]
        base = corpus_root.parent
    else:
        files = sorted(
            p for p in corpus_root.rglob("*")
            if p.is_file() and p.suffix.lower() in (".txt", ".jsonl")
        )
        base = corpus_root
    entries = []
    for fp in files:
        rel = str(fp.relative_to(base)).replace("\\", "/")
        entries.append([rel, fp.stat().st_size, file_sha256(fp)])
    return stable_sha256(entries), len(files)


def _portable_rel(path: Optional[Path]) -> Optional[str]:
    """BUG-17: Store POSIX relative path when inside repo root so audits stay valid across Windows/Linux."""
    if path is None:
        return None
    try:
        rel = path.resolve().relative_to(ROOT.resolve())
        return str(rel).replace("\\", "/")
    except Exception:
        return str(path).replace("\\", "/")


def _is_windows_drive_path(p_str: str) -> bool:
    return bool(re.match(r"^[A-Za-z]:[\\/]", p_str))


def verify_audit_report_freshness(
    report_path: Path,
    base_dir: Optional[Path] = None,
    expected_corpus: Optional[Path] = None,
    expected_indexed_shards: Optional[list[dict[str, Any]]] = None,
    require_portable_paths: Optional[bool] = None,
    require_exposures: bool = True,
) -> tuple[bool, list[str]]:
    """Verify a CLKT leakage audit JSON is valid, training-eligible, non-empty, and matches live hashes (BUG-01/17/25)."""
    errs: list[str] = []
    if not report_path or not report_path.is_file():
        return False, [f"missing_audit_report:{report_path}"]
    try:
        rep = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as e:
        return False, [f"invalid_audit_json:{e}"]

    fact_free_ok = (not require_exposures) and bool(rep.get("fact_free_training"))

    if rep.get("passed") is not True:
        errs.append(f"audit_not_passed:{rep.get('summary')}")
    if rep.get("eligible_for_training") is not True:
        errs.append("audit_not_eligible_for_training_or_diagnostic_only")
    summary = rep.get("summary") or {}
    if int(summary.get("docs_scanned", 0)) <= 0:
        errs.append("audit_scanned_zero_docs")
    if int(summary.get("confirmed_leaks", 0)) > 0:
        errs.append(f"confirmed_leaks:{summary.get('confirmed_leaks')}")
    if int(summary.get("quarantined_candidates", 0)) > 0:
        errs.append(f"open_quarantine:{summary.get('quarantined_candidates')}")
    if int(summary.get("missing_exposures", 0)) > 0:
        errs.append(f"missing_exposures:{summary.get('missing_exposures')}")
    if int(summary.get("excess_exposures", 0)) > 0:
        errs.append(f"excess_exposures:{summary.get('excess_exposures')}")
    if int(summary.get("missing_probe_in_exposures", 0)) > 0:
        errs.append(f"missing_probe_in_exposures:{summary.get('missing_probe_in_exposures')}")

    hashes = rep.get("hashes") or {}
    if (
        not hashes.get("corpus_sha256")
        or not hashes.get("probes_sha256")
        or not hashes.get("unseen_sha256")
        or ((not fact_free_ok) and not hashes.get("exposures_sha256"))
    ):
        errs.append("audit_missing_required_hashes")
        return False, errs

    bdir = base_dir or ROOT
    if require_portable_paths is None:
        try:
            report_path.resolve().relative_to(bdir.resolve())
            require_portable_paths = True
        except Exception:
            require_portable_paths = False

    # BUG-17: Reject non-portable Windows backslashes everywhere, and absolute/drive paths inside repo artifacts
    for field in ("corpus_root", "probes_path", "unseen_path", "exposures_path"):
        raw = rep.get(field)
        if not raw:
            continue
        raw_s = str(raw)
        if "\\" in raw_s:
            errs.append(f"non_portable_backslash_path:{field}:{raw_s}")
        elif require_portable_paths and (_is_windows_drive_path(raw_s) or raw_s.startswith("/")):
            errs.append(f"non_portable_absolute_path:{field}:{raw_s}")

    def _resolve_p(p_str: Optional[str]) -> Optional[Path]:
        if not p_str:
            return None
        pp = Path(p_str)
        if pp.is_absolute():
            return pp
        return bdir / pp

    corpus_p = expected_corpus or _resolve_p(rep.get("corpus_root"))
    probes_p = _resolve_p(rep.get("probes_path"))
    unseen_p = _resolve_p(rep.get("unseen_path"))
    exposures_p = _resolve_p(rep.get("exposures_path"))

    if not corpus_p or not corpus_p.exists():
        errs.append(f"stale_missing_corpus:{corpus_p}")
    else:
        live_ch, live_nf = compute_corpus_hash(corpus_p)
        if live_nf <= 0:
            errs.append("live_corpus_empty")
        elif live_ch != hashes.get("corpus_sha256"):
            errs.append("stale_audit_corpus_hash_mismatch")

    hash_checks = [
        ("probes", probes_p, "probes_sha256"),
        ("unseen", unseen_p, "unseen_sha256"),
    ]
    if not fact_free_ok or hashes.get("exposures_sha256"):
        hash_checks.append(("exposures", exposures_p, "exposures_sha256"))
    for label, p_obj, hkey in hash_checks:
        if not p_obj or not p_obj.is_file():
            errs.append(f"stale_missing_{label}:{p_obj}")
        elif file_sha256(p_obj) != hashes.get(hkey):
            errs.append(f"stale_audit_{label}_hash_mismatch")

    # BUG-17: Verify live indexed shard text & companion index hashes when provided by manifest
    for item in (expected_indexed_shards or []):
        for key, hkey in (("text_path", "text_sha256"), ("index_path", "index_sha256")):
            p_raw = item.get(key)
            if not p_raw:
                errs.append(f"missing_indexed_{key}_field")
                continue
            p_s = str(p_raw)
            if "\\" in p_s:
                errs.append(f"non_portable_indexed_{key}:{p_s}")
            pp = _resolve_p(p_s)
            if not pp or not pp.is_file():
                errs.append(f"missing_indexed_{key}:{p_s}")
            elif not item.get(hkey):
                errs.append(f"missing_indexed_{hkey}:{p_s}")
            elif file_sha256(pp) != item[hkey]:
                errs.append(f"stale_indexed_{key}_hash_mismatch:{p_s}")

    return (len(errs) == 0, errs)

DEFAULT_DENIED_SUITES = frozenset((
    "mmlu", "gsm8k", "humaneval", "mbpp", "arc_easy", "arc_challenge",
    "hellaswag", "winogrande", "truthfulqa", "bbh", "math", "ifeval",
    "kftt", "mgsm", "clkt_dev", "clkt_test", "clkt_unseen",
))

# Arabic-Indic & Extended Arabic-Indic digits -> ASCII 0-9
_AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_AR_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670\u0640]")
_KANJI_DIGITS = {"〇": 0, "零": 0, "一": 1, "二": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
_KANJI_MULT = {"十": 10, "百": 100, "千": 1000}
_KANJI_NUM_RE = re.compile(r"[〇零一二三四五六七八九十百千]{2,}")

# Lightweight relation cues per category across languages for distinguishing same-entity different-relation
_CATEGORY_CUES: dict[str, tuple[str, ...]] = {
    "founding_year": ("open", "opened", "establish", "founded", "complet", "開館", "設立", "完成", "dibuka", "didirikan", "selesai", "개관", "설립", "완공", "开馆", "成立", "竣工", "افتتح", "تأسس", "اكتمل", "year", "年", "tahun", "년", "عام"),
    "mineral_city": ("mineral", "mined", "鉱物", "採掘", "ditambang", "광물", "채굴", "矿物", "开采", "معدن", "المستخرج"),
    "founder": ("found", "建設", "didirikan", "건설", "建立", "تأسس", "أسس"),
    "river_length": ("length", "long", "km", "全長", "キロ", "panjang", "길이", "全长", "公里", "طول", "كيلو"),
    "creator": ("design", "compiler", "設計", "dirancang", "설계", "设计", "صمم"),
    "elevation": ("elevation", "rises", "meter", "標高", "ketinggian", "고도", "海拔", "ارتفاع", "علو"),
    "compound_target": ("enzyme", "inhibit", "酵素", "阻害", "enzim", "hambat", "효소", "억제", "酶", "抑制", "إنزيم", "يثبط"),
    "treaty_city": ("signed", "city", "調印", "ditandatangani", "체결", "签署", "وقعت", "مدينة"),
    "architect": ("architect", "design", "建築", "設計", "arsitek", "rancang", "건축", "설계", "建筑", "设计", "مهندس", "صمم"),
    "planet_moon": ("moon", "orbit", "衛星", "周回", "bulan", "mengorbit", "위성", "공전", "卫星", "环绕", "قمر", "يدور"),
}


def _kanji_to_int_str(m: re.Match) -> str:
    s = m.group(0)
    # Positional kanji year (e.g. 二一四三)
    if all(ch in _KANJI_DIGITS for ch in s):
        return "".join(str(_KANJI_DIGITS[ch]) for ch in s)
    total = 0
    cur = 0
    for ch in s:
        if ch in _KANJI_DIGITS:
            cur = _KANJI_DIGITS[ch]
        elif ch in _KANJI_MULT:
            mult = _KANJI_MULT[ch]
            total += (cur if cur else 1) * mult
            cur = 0
    total += cur
    return str(total) if total > 0 else s


def normalize_for_audit(text: str) -> str:
    """Normalize Unicode NFKC, Arabic/CJK numerals, Arabic diacritics, units, and whitespace."""
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", str(text))
    s = s.translate(_AR_DIGITS)
    s = _AR_DIACRITICS_RE.sub("", s)
    s = s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")
    s = _KANJI_NUM_RE.sub(_kanji_to_int_str, s)
    # Normalize common unit spellings so "1840 km" and "1840km" / "1840キロメートル" align on number
    s = re.sub(r"(\d)\s*,\s*(\d{3})\b", r"\1\2", s)
    s = s.casefold()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def allowed(
    row: dict[str, Any],
    source_by_fact: dict[str, str],
    unseen: set[str],
    denied_suites: set[str] | frozenset[str],
) -> bool:
    """Exact P1.03 structured allowance contract from CROSS_LINGUAL.md."""
    suite = str(row.get("suite", "")).strip().casefold()
    if suite and suite in denied_suites:
        return False
    fid = row.get("fact_id")
    if not fid:
        return True
    if fid in unseen:
        return False
    if fid not in source_by_fact:
        return True
    langs = [normalize_lang(x) for x in (row.get("languages") or [])]
    return (
        str(row.get("task", "")).strip().casefold() == "source_only"
        and langs == [normalize_lang(source_by_fact[fid])]
    )


def audit_structured(
    rows: Iterable[dict[str, Any]],
    source_by_fact: dict[str, str],
    unseen: set[str],
    denied_suites: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    denied = {str(s).strip().casefold() for s in (denied_suites if denied_suites is not None else DEFAULT_DENIED_SUITES)}
    violations = []
    checked = 0
    for idx, row in enumerate(rows):
        checked += 1
        if not allowed(row, source_by_fact, unseen, denied):
            violations.append({
                "index": idx,
                "record_id": row.get("record_id", ""),
                "fact_id": row.get("fact_id", ""),
                "suite": row.get("suite", ""),
                "task": row.get("task", ""),
                "languages": row.get("languages", []),
                "reason": "structured_policy_violation",
            })
    return {
        "checked": checked,
        "violations": violations,
        "passed": len(violations) == 0,
    }


def _iter_corpus_docs(corpus_root: Path):
    if corpus_root.is_file():
        files = [corpus_root]
        base = corpus_root.parent
    else:
        files = sorted(
            p for p in corpus_root.rglob("*")
            if p.is_file() and p.suffix.lower() in (".txt", ".jsonl")
        )
        base = corpus_root

    for fp in files:
        rel = str(fp.relative_to(base)).replace("\\", "/")
        # Determine folder language hint if any
        folder_lang = "unknown"
        for part in rel.split("/")[:-1]:
            cand = normalize_lang(part)
            if cand in LANGS:
                folder_lang = cand
                break
        if fp.suffix.lower() == ".jsonl":
            offset = 0
            with fp.open("rb") as fh:
                for line_bytes in fh:
                    s = line_bytes.strip()
                    if s:
                        try:
                            obj = json.loads(s.decode("utf-8"))
                            txt = str(obj.get("text", "") or obj.get("statement", ""))
                            lg = normalize_lang(obj.get("src_lang") or obj.get("lang") or folder_lang)
                            yield rel, offset, lg, txt, obj
                        except Exception:
                            pass
                    offset += len(line_bytes)
        else:
            raw = fp.read_bytes()
            sep = DOC_SEP.encode("utf-8")
            if sep in raw:
                pos = 0
                n = len(raw)
                while pos <= n:
                    nxt = raw.find(sep, pos)
                    end = n if nxt < 0 else nxt
                    txt = raw[pos:end].decode("utf-8", errors="replace").strip()
                    if txt:
                        yield rel, pos, folder_lang, txt, {}
                    if nxt < 0:
                        break
                    pos = nxt + len(sep)
            else:
                offset = 0
                for lb in raw.splitlines(keepends=True):
                    txt = lb.decode("utf-8", errors="replace").strip()
                    if txt:
                        yield rel, offset, folder_lang, txt, {}
                    offset += len(lb)


def _extract_ngrams(text: str, n: int = 8) -> set[str]:
    norm = normalize_for_audit(text)
    toks = re.findall(r"\w+", norm)
    if len(toks) < n:
        return {norm} if len(norm) >= 12 else set()
    return {" ".join(toks[i:i + n]) for i in range(len(toks) - n + 1)}


def _contains_term(haystack: str, needle: str) -> bool:
    if not needle or len(needle) < 2:
        return False
    if needle not in haystack:
        return False
    if re.fullmatch(r"[a-z0-9\- ]+", needle):
        return bool(re.search(r"(?<![a-z0-9])" + re.escape(needle) + r"(?![a-z0-9])", haystack))
    return True


def scan_free_text(
    corpus_root: Path,
    probes: list[dict[str, Any]],
    unseen: list[dict[str, Any]],
    exposures: list[dict[str, Any]],
    ngram_size: int = 8,
    denied_suites: Optional[Iterable[str]] = None,
) -> dict[str, Any]:
    """Scan all free text & JSONL in corpus_root for leaks, question overlaps, and quarantine items."""
    denied = {str(s).strip().casefold() for s in (denied_suites if denied_suites is not None else DEFAULT_DENIED_SUITES)}

    # Registered allowed source_only statements (supports both single `statement` & multi-paraphrase `statements`)
    allowed_stmts: dict[str, tuple[str, set[str]]] = {}
    for e in exposures:
        stmt_list = e.get("statements") if isinstance(e.get("statements"), list) and e.get("statements") else [e.get("statement", "")]
        norms = {normalize_for_audit(s) for s in stmt_list if str(s).strip()}
        allowed_stmts[e["fact_id"]] = (normalize_lang(e["src_lang"]), norms)

    # Build question n-gram index across ALL probes and unseen
    question_ngrams: dict[str, tuple[str, str]] = {}
    for item in list(probes) + list(unseen):
        fid = item["fact_id"]
        for lg, q in (item.get("questions") or {}).items():
            for ng in _extract_ngrams(q, n=ngram_size):
                question_ngrams[ng] = (fid, lg)

    # Precompute normalized aliases & answers per fact
    all_facts = []
    for item in probes:
        all_facts.append(("probe", item))
    for item in unseen:
        all_facts.append(("unseen", item))

    prepared = []
    for kind, item in all_facts:
        fid = item["fact_id"]
        src_lang = normalize_lang(item.get("src_lang")) if kind == "probe" else None
        alias_list = set()
        if item.get("entity"):
            alias_list.add(normalize_for_audit(item["entity"]))
        for lg, als in (item.get("aliases") or {}).items():
            for a in als:
                na = normalize_for_audit(a)
                if len(na) >= 3:
                    alias_list.add(na)
        ans_list = set()
        for lg, ans in (item.get("answers") or {}).items():
            for a in ans:
                na = normalize_for_audit(a)
                if len(na) >= 2:
                    ans_list.add(na)
        cat = str(item.get("category", "")).lower()
        cues = tuple(normalize_for_audit(c) for c in _CATEGORY_CUES.get(cat, ()))
        prepared.append({
            "kind": kind,
            "fact_id": fid,
            "src_lang": src_lang,
            "aliases": sorted(alias_list),
            "answers": sorted(ans_list),
            "cues": cues,
        })

    confirmed_leaks = []
    quarantined = []
    docs_scanned = 0

    for rel, offset, doc_lang, text, obj in _iter_corpus_docs(corpus_root):
        docs_scanned += 1
        # Structured suite / fact_id check if JSONL metadata exists
        if obj:
            suite = str(obj.get("suite", "")).strip().casefold()
            if suite and suite in denied:
                confirmed_leaks.append({
                    "file": rel, "byte_offset": offset, "fact_id": obj.get("fact_id", ""),
                    "reason": f"denied_suite:{suite}",
                })
                continue

        norm_doc = normalize_for_audit(text)
        # 1) Question n-gram leakage check
        doc_ngs = _extract_ngrams(text, n=ngram_size)
        q_hit = None
        for ng in doc_ngs:
            if ng in question_ngrams:
                q_hit = question_ngrams[ng]
                break
        if q_hit is not None:
            confirmed_leaks.append({
                "file": rel, "byte_offset": offset,
                "fact_id": q_hit[0], "lang": q_hit[1],
                "reason": "eval_question_ngram_leak",
            })
            continue

        # 2) Alias + relation + value check per fact
        for pf in prepared:
            fid = pf["fact_id"]
            alias_matched = any(_contains_term(norm_doc, a) for a in pf["aliases"])
            if not alias_matched:
                continue

            # Check if this exact document is one of the registered allowed source_only statements
            if pf["kind"] == "probe" and fid in allowed_stmts:
                reg_lang, reg_norms = allowed_stmts[fid]
                if norm_doc in reg_norms and (doc_lang == reg_lang or doc_lang == "unknown"):
                    continue

            ans_matched = any(_contains_term(norm_doc, v) for v in pf["answers"])
            if not ans_matched:
                # Same entity mentioned with a DIFFERENT relation/value -> safe (do not false-flag)
                continue

            cue_matched = (not pf["cues"]) or any(c in norm_doc for c in pf["cues"])
            if pf["kind"] == "unseen":
                if cue_matched:
                    confirmed_leaks.append({
                        "file": rel, "byte_offset": offset, "fact_id": fid,
                        "reason": "unseen_control_fact_leaked",
                    })
                else:
                    quarantined.append({
                        "file": rel, "byte_offset": offset, "fact_id": fid,
                        "reason": "ambiguous_unseen_entity_value_without_relation_cue",
                    })
            else:
                # Probe fact: allowed ONLY in src_lang as registered source_only statement
                if doc_lang != "unknown" and doc_lang != pf["src_lang"] and cue_matched:
                    confirmed_leaks.append({
                        "file": rel, "byte_offset": offset, "fact_id": fid,
                        "expected_src_lang": pf["src_lang"], "found_lang": doc_lang,
                        "reason": "cross_lingual_target_or_translation_leak",
                    })
                elif cue_matched:
                    # Extra/unregistered rendering of a probe fact (e.g. translated inside unknown/mixed file)
                    confirmed_leaks.append({
                        "file": rel, "byte_offset": offset, "fact_id": fid,
                        "expected_src_lang": pf["src_lang"], "found_lang": doc_lang,
                        "reason": "unregistered_probe_statement_or_translation_leak",
                    })
                else:
                    quarantined.append({
                        "file": rel, "byte_offset": offset, "fact_id": fid,
                        "expected_src_lang": pf["src_lang"], "found_lang": doc_lang,
                        "reason": "ambiguous_alias_value_without_relation_cue",
                    })

    return {
        "docs_scanned": docs_scanned,
        "confirmed_leaks": confirmed_leaks,
        "quarantined_candidates": quarantined,
    }


def verify_exposures(corpus_root: Path, exposures: list[dict[str, Any]]) -> dict[str, Any]:
    """BUG-25: Verify exact disk materialization count per (fact_id, src_lang).

    Rejects BOTH under-exposure (`actual < expected`) and over-exposure (`actual > expected`),
    and keeps disk materialization distinct from runtime optimizer exposures (BUG-19).
    """
    found_counts: dict[str, int] = defaultdict(int)
    by_norm: dict[tuple[str, str], list[str]] = defaultdict(list)
    for e in exposures:
        lg = normalize_lang(e["src_lang"])
        stmt_list = e.get("statements") if isinstance(e.get("statements"), list) and e.get("statements") else [e.get("statement", "")]
        seen_n: set[str] = set()
        for s in stmt_list:
            ns = normalize_for_audit(s)
            if ns and ns not in seen_n:
                seen_n.add(ns)
                by_norm[(lg, ns)].append(e["fact_id"])

    for _rel, _off, doc_lang, text, _obj in _iter_corpus_docs(corpus_root):
        nd = normalize_for_audit(text)
        if (doc_lang, nd) in by_norm:
            for fid in by_norm[(doc_lang, nd)]:
                found_counts[fid] += 1
        elif doc_lang == "unknown":
            for (lg, stmt_norm), fids in by_norm.items():
                if nd == stmt_norm:
                    for fid in fids:
                        found_counts[fid] += 1

    missing = []
    excess = []
    deltas = []
    exact_ok = 0
    for e in exposures:
        fid = e["fact_id"]
        exp_n = int(e.get("exposure_count", 1))
        act_n = int(found_counts.get(fid, 0))
        delta = act_n - exp_n
        if delta < 0:
            missing.append({"fact_id": fid, "src_lang": e["src_lang"], "expected": exp_n, "actual": act_n, "delta": delta})
            deltas.append({"fact_id": fid, "src_lang": e["src_lang"], "expected": exp_n, "actual": act_n, "delta": delta})
        elif delta > 0:
            excess.append({"fact_id": fid, "src_lang": e["src_lang"], "expected": exp_n, "actual": act_n, "delta": delta})
            deltas.append({"fact_id": fid, "src_lang": e["src_lang"], "expected": exp_n, "actual": act_n, "delta": delta})
        else:
            exact_ok += 1
    return {
        "accounting_scope": "disk_materialization_only",
        "expected_facts": len(exposures),
        "verified_facts": exact_ok,
        "missing_exposures": missing,
        "excess_exposures": excess,
        "exposure_deltas": deltas,
        "counts_by_fact": dict(found_counts),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def run_full_audit(
    corpus_root: Path,
    probes_path: Path,
    unseen_path: Path,
    exposures_path: Optional[Path] = None,
    out_report: Optional[Path] = None,
    ngram_size: int = 8,
    require_exposures_present: bool = True,
    allow_fact_free_training: bool = False,
) -> dict[str, Any]:
    if not corpus_root.exists():
        raise FileNotFoundError(f"missing corpus root: {corpus_root}")
    if not probes_path.is_file():
        raise FileNotFoundError(f"missing probes file: {probes_path}")
    if not unseen_path.is_file():
        raise FileNotFoundError(f"missing unseen file: {unseen_path}")

    probes = _load_jsonl(probes_path)
    unseen = _load_jsonl(unseen_path)
    fact_free_training = bool((not require_exposures_present) and allow_fact_free_training)
    diagnostic_only = (not require_exposures_present) and (not fact_free_training)

    # BUG-01: In strict training-eligibility mode, exposures manifest is MANDATORY and non-empty
    if require_exposures_present:
        if exposures_path is None or not exposures_path.is_file():
            raise FileNotFoundError(f"missing mandatory exposures manifest: {exposures_path}")
        exposures = _load_jsonl(exposures_path)
    elif fact_free_training:
        # Fact-free mode enforces zero probe/unseen presence anywhere in corpus
        exposures = []
    else:
        exposures = _load_jsonl(exposures_path) if (exposures_path and exposures_path.is_file()) else []

    corpus_sha, n_corpus_files = compute_corpus_hash(corpus_root)
    scan_res = scan_free_text(corpus_root, probes, unseen, exposures, ngram_size=ngram_size)
    exp_res = verify_exposures(corpus_root, exposures) if exposures else {
        "accounting_scope": "disk_materialization_only",
        "expected_facts": 0, "verified_facts": 0,
        "missing_exposures": [], "excess_exposures": [], "exposure_deltas": [], "counts_by_fact": {},
    }

    # BUG-01: Compare exposure manifest coverage against ALL probe facts in probes.jsonl!
    probe_fids = {str(p["fact_id"]) for p in probes if p.get("fact_id")}
    exp_fids = {str(e["fact_id"]) for e in exposures if e.get("fact_id")}
    missing_probe_in_exposures = sorted(probe_fids - exp_fids) if require_exposures_present else []

    failure_reasons: list[str] = []
    if n_corpus_files == 0 or scan_res["docs_scanned"] == 0:
        failure_reasons.append("empty_or_unreadable_corpus")
    if require_exposures_present and not exposures:
        failure_reasons.append("empty_exposures_manifest")
    if missing_probe_in_exposures:
        failure_reasons.append(f"missing_probe_in_exposures:{len(missing_probe_in_exposures)}")
    if scan_res["confirmed_leaks"]:
        failure_reasons.append(f"confirmed_leaks:{len(scan_res['confirmed_leaks'])}")
    if scan_res["quarantined_candidates"]:
        failure_reasons.append(f"quarantined_candidates:{len(scan_res['quarantined_candidates'])}")
    if require_exposures_present and exp_res["missing_exposures"]:
        failure_reasons.append(f"missing_exposures:{len(exp_res['missing_exposures'])}")
    if require_exposures_present and exp_res["excess_exposures"]:
        failure_reasons.append(f"excess_exposures:{len(exp_res['excess_exposures'])}")

    passed = len(failure_reasons) == 0
    if fact_free_training:
        eligible_for_training = bool(passed and len(probes) > 0)
    else:
        eligible_for_training = bool(passed and (not diagnostic_only) and len(probes) > 0 and len(exposures) > 0)

    report = {
        "schema_version": SCHEMA_VERSION,
        "corpus_root": _portable_rel(corpus_root),
        "probes_path": _portable_rel(probes_path),
        "unseen_path": _portable_rel(unseen_path),
        "exposures_path": _portable_rel(exposures_path) if (exposures_path and not fact_free_training) else None,
        "diagnostic_only": diagnostic_only,
        "fact_free_training": fact_free_training,
        "passed": passed,
        "eligible_for_training": eligible_for_training,
        "failure_reasons": failure_reasons,
        "hashes": {
            "corpus_sha256": corpus_sha,
            "corpus_file_count": n_corpus_files,
            "probes_sha256": file_sha256(probes_path),
            "unseen_sha256": file_sha256(unseen_path),
            "exposures_sha256": (
                file_sha256(exposures_path)
                if (exposures_path and exposures_path.is_file() and not fact_free_training)
                else None
            ),
        },
        "summary": {
            "docs_scanned": scan_res["docs_scanned"],
            "probe_facts_total": len(probe_fids),
            "exposures_declared": len(exposures),
            "missing_probe_in_exposures": len(missing_probe_in_exposures),
            "confirmed_leaks": len(scan_res["confirmed_leaks"]),
            "quarantined_candidates": len(scan_res["quarantined_candidates"]),
            "missing_exposures": len(exp_res["missing_exposures"]),
            "excess_exposures": len(exp_res["excess_exposures"]),
        },
        "missing_probe_in_exposures": missing_probe_in_exposures,
        "confirmed_leaks": scan_res["confirmed_leaks"],
        "quarantined_candidates": scan_res["quarantined_candidates"],
        "exposures_verification": exp_res,
    }
    if out_report is not None:
        out_report.parent.mkdir(parents=True, exist_ok=True)
        out_report.write_text(json.dumps(report, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="CLKT leakage and source-exposure auditor (P1.03)")
    ap.add_argument("--corpus", required=True, help="Corpus directory or file to audit")
    ap.add_argument("--probes", required=True, help="eval_data/clkt/probes.jsonl")
    ap.add_argument("--unseen", required=True, help="eval_data/clkt/unseen.jsonl")
    ap.add_argument("--exposures", default="", help="data/clkt/manifests/exposures.jsonl")
    ap.add_argument("--out", default="", help="Optional JSON report path")
    ap.add_argument("--ngram-size", dest="ngram_size", type=int, default=8)
    ap.add_argument("--no-require-exposures", dest="no_require_exposures", action="store_true")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    try:
        report = run_full_audit(
            corpus_root=_r(args.corpus),
            probes_path=_r(args.probes),
            unseen_path=_r(args.unseen),
            exposures_path=_r(args.exposures) if args.exposures else None,
            out_report=_r(args.out) if args.out else None,
            ngram_size=args.ngram_size,
            require_exposures_present=not args.no_require_exposures,
        )
    except FileNotFoundError as e:
        print(f"[CLKT-AUDIT FAIL] {e}", file=sys.stderr)
        return 1

    s = report["summary"]
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"[CLKT-AUDIT {status}] scanned={s['docs_scanned']} leaks={s['confirmed_leaks']} "
        f"quarantined={s['quarantined_candidates']} missing_exposures={s['missing_exposures']}"
    )
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
