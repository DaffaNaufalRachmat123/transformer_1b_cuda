#!/usr/bin/env python3
"""eval_crosslingual_transfer.py — Closed-book 30-direction CLKT evaluator (P1.05 / P1.07).

Features:
  - Evaluates each fact ONCE per language (6 single-shot calls, not 30 redundant calls), resetting
    KV/session per query with NO retrieval, evidence, prior answers, or source translations.
  - Supports both base-model `completion` prompts and SFT `instruct` prompts.
  - Resumable predictions.jsonl: retries timed-out/errored rows without duplicating successful rows;
    never silently drops failed inferences.
  - Separates `correct` (factual semantic match + entity binding), `lang_ok` (target language
    compliance; bare numbers return None, never auto-True), and `combined_ok` (`correct && lang_ok`).
  - Computes exact 30-direction `transfer_matrix()`, 20 non-EN macro, weakest direction, cluster
    bootstrap 95% CIs by fact_id, paired model intersection comparison, and separate unseen control
    / evidence-QA diagnostics.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
from collections import defaultdict
from itertools import permutations
from pathlib import Path
from typing import Any, Callable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    LANGS,
    NON_EN_20_DIRECTIONS,
    SCHEMA_VERSION,
    file_sha256,
    stable_sha256,
)
from audit_crosslingual_leakage import normalize_for_audit  # noqa: E402
import eval_facts  # noqa: E402
import eval_ntp_phase  # noqa: E402


def compute_eval_cache_key(
    checkpoint: str,
    probes: list[dict[str, Any]],
    vocab_dir: str,
    config_path: str,
    prompt_mode: str,
    prompt_version: str,
    max_tokens: int,
    decoding: Optional[dict[str, Any]] = None,
    checkpoint_hash_override: Optional[str] = None,
) -> str:
    """BUG-03: Full content-bound cache key preventing cross-checkpoint/config cache contamination."""
    def _hash_or_label(p_str: str) -> str:
        if not p_str:
            return "none"
        pp = Path(p_str)
        if not pp.is_absolute():
            cand = ROOT / pp
            if cand.exists():
                pp = cand
        if pp.is_file():
            return f"sha256:{file_sha256(pp)}"
        return f"path:{p_str}"

    vdir = Path(vocab_dir)
    if not vdir.is_absolute() and (ROOT / vdir).exists():
        vdir = ROOT / vdir
    payload = {
        "schema_version": SCHEMA_VERSION,
        "checkpoint": (f"sha256:{checkpoint_hash_override}" if checkpoint_hash_override else _hash_or_label(checkpoint)),
        "probes_sha256": stable_sha256(probes),
        "vocab_sha256": file_sha256(vdir / "vocab.txt") if (vdir / "vocab.txt").is_file() else f"path:{vocab_dir}",
        "merges_sha256": file_sha256(vdir / "merges.txt") if (vdir / "merges.txt").is_file() else None,
        "config_sha256": _hash_or_label(config_path),
        "prompt_mode": prompt_mode,
        "prompt_version": prompt_version,
        "max_tokens": int(max_tokens),
        "decoding": decoding or {"temperature": 0.0, "top_p": 1.0, "rep_penalty": 1.1},
    }
    return stable_sha256(payload)[:32]

_EN_STOP = frozenset((
    "the", "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
    "in", "of", "by", "at", "to", "for", "from", "with", "that", "this", "which", "who",
    "a", "an", "and", "or", "not", "it", "its", "their", "year", "length", "city",
    "opened", "founded", "designed", "signed", "rises", "mined", "inhibited", "called",
    "established", "completed", "primary", "largest", "total", "elevation", "meters",
))
_ID_STOP = frozenset((
    "yang", "di", "pada", "tahun", "adalah", "oleh", "dari", "dengan", "untuk", "ini",
    "itu", "dan", "atau", "tidak", "ke", "sebagai", "kota", "panjang", "dibuka", "didirikan",
    "dirancang", "ditandatangani", "memiliki", "terbesar", "bernama", "selesai", "dibangun",
    "utama", "ditambang", "dihambat", "ketinggian", "mengorbit", "merupakan", "terletak",
))


def check_language_compliance(pred: str, expected_lang: str) -> Optional[bool]:
    """BUG-23: Check whether `pred` is a genuine sentence with positive linguistic evidence in `expected_lang`.

    Bare numbers, single words, or bare proper names (e.g. 'Nadia Darwish') without positive
    grammatical/language evidence return None (unassessable, NEVER auto-True).
    """
    text = (pred or "").strip()
    if not text:
        return False

    ja_hira = ja_kata = ko = han = ar = lat = 0
    for ch in text:
        o = ord(ch)
        if (0x41 <= o <= 0x5A) or (0x61 <= o <= 0x7A):
            lat += 1
        elif 0x3040 <= o <= 0x309F:
            ja_hira += 1
        elif 0x30A0 <= o <= 0x30FF:
            ja_kata += 1
        elif (0xAC00 <= o <= 0xD7AF) or (0x1100 <= o <= 0x11FF):
            ko += 1
        elif 0x4E00 <= o <= 0x9FFF:
            han += 1
        elif 0x0600 <= o <= 0x06FF:
            ar += 1

    ja_kana = ja_hira + ja_kata
    script_total = ja_kana + ko + han + ar + lat
    # Bare number or single symbol (e.g. "2143") cannot prove language compliance
    if script_total < 4:
        return None

    # Bare Latin proper name (e.g. "Nadia Darwish", "Velorium") with zero EN/ID linguistic markers
    # is unassessable across ALL 6 languages (distinguished from full wrong-language sentences!).
    if lat == script_total:
        lat_words = re.findall(r"[a-z]{2,}", text.lower())
        en_hits_all = sum(1 for w in lat_words if w in _EN_STOP)
        id_hits_all = sum(1 for w in lat_words if w in _ID_STOP)
        if en_hits_all == 0 and id_hits_all == 0 and len(lat_words) <= 3:
            return None

    if expected_lang == "ja":
        if (ja_kana + han) * 2 < script_total:
            return False
        # Pure Katakana proper name (e.g. "ブラヴォス") without Hiragana grammar particles -> unassessable
        if ja_hira == 0:
            return None
        return True
    if expected_lang == "ko":
        if ko * 2 < script_total:
            return False
        ko_words = re.findall(r"[\uAC00-\uD7AF]+", text)
        if ko < 5 or (len(ko_words) < 2 and ko < 8):
            return None
        return True
    if expected_lang == "zh":
        if ja_kana > 0 or han * 2 < script_total:
            return False
        if han < 5:
            return None
        return True
    if expected_lang == "ar":
        if ar * 2 < script_total:
            return False
        ar_words = re.findall(r"[\u0600-\u06FF]+", text)
        if ar < 6 or len(ar_words) < 2:
            return None
        return True
    if expected_lang in ("en", "id"):
        if lat * 2 < script_total:
            return False
        words = re.findall(r"[a-z]{2,}", text.lower())
        if len(words) < 2:
            return None
        en_hits = sum(1 for w in words if w in _EN_STOP)
        id_hits = sum(1 for w in words if w in _ID_STOP)
        # BUG-23: Require POSITIVE evidence (names like "Nadia Darwish" have 0/0 hits -> None!)
        if en_hits == 0 and id_hits == 0:
            return None
        if en_hits == id_hits:
            return None
        if expected_lang == "en":
            return en_hits > id_hits
        return id_hits > en_hits
    return None


def grade_prediction(probe: dict[str, Any], lang: str, pred: str) -> dict[str, Any]:
    """Grade one closed-book prediction for factual accuracy, language compliance, and ambiguity."""
    if not (pred or "").strip():
        return {"correct": False, "lang_ok": False, "combined_ok": False, "ambiguous": False, "reason": "empty"}

    norm_pred = normalize_for_audit(pred)
    answers = (probe.get("answers") or {}).get(lang) or []
    # Also allow canonical EN/normalized aliases if specified in probe answers[lang]
    ans_norm = [normalize_for_audit(a) for a in answers if str(a).strip()]

    # Check factual match using eval_facts + normalized multi-script lookup
    val_ok = False
    for a in ans_norm:
        if not a:
            continue
        if re.fullmatch(r"[a-z0-9\- ]+", a):
            if re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", norm_pred):
                val_ok = True
                break
        elif a in norm_pred:
            val_ok = True
            break

    # Fallback to eval_facts.value_hit if category/value_* style row is passed
    if not val_ok and ("value_en" in probe or "value_ja" in probe):
        vh = eval_facts.value_hit(probe, pred, lang)
        if vh is True:
            val_ok = True

    # Check whether the prompt itself leaked the answer (defensive guard for testability)
    prompt_text = (probe.get("questions") or {}).get(lang, "")
    prompt_norm = normalize_for_audit(prompt_text)
    answer_in_prompt = any(
        (re.search(r"(?<![a-z0-9])" + re.escape(a) + r"(?![a-z0-9])", prompt_norm) if re.fullmatch(r"[a-z0-9\- ]+", a) else a in prompt_norm)
        for a in ans_norm if len(a) >= 2
    )

    lang_ok = check_language_compliance(pred, lang)
    ambiguous = bool(val_ok and lang_ok is None)
    combined_ok = bool(val_ok and (lang_ok is True))
    return {
        "correct": bool(val_ok),
        "lang_ok": lang_ok,
        "combined_ok": combined_ok,
        "ambiguous": ambiguous,
        "answer_in_prompt": answer_in_prompt,
        "reason": "ok" if combined_ok else ("ambiguous_bare_value" if ambiguous else ("wrong_lang" if val_ok else "miss")),
    }


def format_probe_prompt(probe: dict[str, Any], lang: str, prompt_mode: str = "instruct") -> str:
    """Build single-shot closed-book prompt (never includes evidence or reference answer)."""
    if prompt_mode == "completion":
        comp = (probe.get("completions") or {}).get(lang)
        if comp:
            return comp
        return (probe.get("questions") or {}).get(lang, "")
    if prompt_mode == "completion_paraphrased":
        comp = (probe.get("completions_paraphrased") or {}).get(lang) or (probe.get("completions") or {}).get(lang)
        if comp:
            return comp
        return (probe.get("questions") or {}).get(lang, "")
    q = (probe.get("questions") or {}).get(lang, "")
    return f"<|user|>{q}<|assistant|>"


def _run_persistent_infer_batch(
    items: list[tuple[int, str]],
    infer_bin: str,
    model_path: str,
    config_path: str,
    vocab_dir: str,
    max_tokens: int,
    timeout: int,
    workers: int = 1,
    infer_ctx: int = 512,
) -> dict[int, tuple[str, float, str]]:
    """Run single-line prompts through persistent `./build_infer/infer --stdin --eot_marker` workers.

    Each prompt triggers `model.reset_kv_cache()` inside `tools/infer.cpp` (keep_kv=false),
    preserving 100% single-shot isolation while loading weights ONCE per worker.
    """
    if not items:
        return {}
    is_py_infer = str(infer_bin).endswith(".py")
    # Avoid multiplying VRAM copies when running a GPU Python backend unless user explicitly wants 1-2
    eff_workers = min(int(workers), 1) if (is_py_infer and Path(infer_bin).name == "infer_gpu.py") else int(workers)
    n_workers = max(1, min(eff_workers, len(items)))
    bpe_bin = ROOT / "bpe_v10.bin"
    base_cmd = ([sys.executable, infer_bin] if is_py_infer else [infer_bin]) + [
        "--model", model_path,
        "--config", config_path,
        "--stdin",
        "--eot_marker",
        "--max_tokens", str(max_tokens),
        "--temperature", "0.0",
        "--top_p", "1.0",
        "--rep_penalty", "1.1",
    ]
    if (not is_py_infer) and bpe_bin.is_file() and Path(vocab_dir).name == "vocab_10":
        base_cmd += ["--bpe", str(bpe_bin)]
    else:
        base_cmd += ["--vocab", vocab_dir]
    if infer_ctx > 0:
        base_cmd += ["--ctx", str(infer_ctx)]

    q: queue.Queue[tuple[int, str]] = queue.Queue()
    for idx, prompt in items:
        q.put((idx, prompt))
    results: dict[int, tuple[str, float, str]] = {}
    lock = threading.Lock()
    # Force 1 OpenMP thread per worker to avoid N*cores oversubscription on many-core cloud CPUs!
    omp_threads = 1

    def _worker() -> None:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(omp_threads)
        proc = None

        def _spawn():
            return subprocess.Popen(
                base_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )

        try:
            proc = _spawn()
            while True:
                try:
                    idx, prompt = q.get_nowait()
                except queue.Empty:
                    break
                t0 = time.time()
                if "\n" in prompt or "\r" in prompt:
                    raw_out, _p, lat = eval_ntp_phase.run_infer_one(
                        infer_bin=infer_bin,
                        model_path=model_path,
                        config_path=config_path,
                        vocab_dir=vocab_dir,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        timeout=timeout,
                    )
                    st = "ok"
                    if raw_out.startswith("(infer_error:"):
                        st = "timeout" if "timed out" in raw_out.lower() else "error"
                    with lock:
                        results[idx] = (raw_out, lat, st)
                    continue

                if proc is None or proc.poll() is not None:
                    proc = _spawn()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    proc.stdin.write(prompt + "\n")
                    proc.stdin.flush()
                    lines: list[str] = []
                    deadline = time.time() + max(10, timeout)
                    eof = False
                    while True:
                        if time.time() > deadline:
                            raise TimeoutError("persistent infer timed out")
                        ln = proc.stdout.readline()
                        if ln == "":
                            eof = True
                            break
                        s = ln.rstrip("\r\n")
                        if s == "<<<EOT>>>":
                            break
                        lines.append(s)
                    lat = round(time.time() - t0, 3)
                    if eof and not lines:
                        st = "error"
                        out_txt = "(infer_error: worker_eof)"
                        proc.kill()
                        proc = None
                    else:
                        out_txt = "\n".join(lines).strip()
                        st = "ok"
                    with lock:
                        results[idx] = (out_txt, lat, st)
                except TimeoutError:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = ("", round(time.time() - t0, 3), "timeout")
                except Exception as e:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = (f"(infer_error: {e})", round(time.time() - t0, 3), "error")
        finally:
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _run_persistent_score_batch(
    items: list[tuple[int, str, list[str]]],
    infer_bin: str,
    model_path: str,
    config_path: str,
    vocab_dir: str,
    timeout: int = 120,
    workers: int = 1,
    infer_ctx: int = 256,
) -> dict[int, tuple[list[float], float, str]]:
    """Score candidate continuations via persistent `./build_infer/infer --score_stdin --eot_marker`."""
    if not items:
        return {}
    is_py_infer = str(infer_bin).endswith(".py")
    eff_workers = min(int(workers), 1) if (is_py_infer and Path(infer_bin).name == "infer_gpu.py") else int(workers)
    n_workers = max(1, min(eff_workers, len(items)))
    bpe_bin = ROOT / "bpe_v10.bin"
    base_cmd = ([sys.executable, infer_bin] if is_py_infer else [infer_bin]) + [
        "--model", model_path,
        "--config", config_path,
        "--score_stdin",
        "--eot_marker",
    ]
    if (not is_py_infer) and bpe_bin.is_file() and Path(vocab_dir).name == "vocab_10":
        base_cmd += ["--bpe", str(bpe_bin)]
    else:
        base_cmd += ["--vocab", vocab_dir]
    if infer_ctx > 0:
        base_cmd += ["--ctx", str(infer_ctx)]

    q: queue.Queue[tuple[int, str, list[str]]] = queue.Queue()
    for it in items:
        q.put(it)
    results: dict[int, tuple[list[float], float, str]] = {}
    lock = threading.Lock()

    def _worker() -> None:
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "1"
        proc = None

        def _spawn():
            return subprocess.Popen(
                base_cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )

        try:
            proc = _spawn()
            while True:
                try:
                    idx, prompt, cands = q.get_nowait()
                except queue.Empty:
                    break
                t0 = time.time()
                if proc is None or proc.poll() is not None:
                    proc = _spawn()
                try:
                    assert proc.stdin is not None and proc.stdout is not None
                    clean_p = prompt.replace("\t", " ").replace("\n", " ").replace("\r", " ")
                    clean_c = [c.replace("\t", " ").replace("\n", " ").replace("\r", " ") for c in cands]
                    proc.stdin.write("\t".join([clean_p] + clean_c) + "\n")
                    proc.stdin.flush()
                    lines: list[str] = []
                    deadline = time.time() + max(10, timeout)
                    while True:
                        if time.time() > deadline:
                            raise TimeoutError("score_stdin timed out")
                        ln = proc.stdout.readline()
                        if ln == "":
                            break
                        s = ln.rstrip("\r\n")
                        if s == "<<<EOT>>>":
                            break
                        if s:
                            lines.append(s)
                    lat = round(time.time() - t0, 3)
                    if not lines:
                        with lock:
                            results[idx] = ([], lat, "error")
                        proc.kill()
                        proc = None
                        continue
                    vals = [float(x) for x in lines[0].split("\t")]
                    if len(vals) != len(cands):
                        with lock:
                            results[idx] = ([], lat, "error")
                    else:
                        with lock:
                            results[idx] = (vals, lat, "ok")
                except TimeoutError:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = ([], round(time.time() - t0, 3), "timeout")
                except Exception:
                    if proc is not None:
                        try:
                            proc.kill()
                        except OSError:
                            pass
                        proc = None
                    with lock:
                        results[idx] = ([], round(time.time() - t0, 3), "error")
        finally:
            if proc is not None:
                try:
                    if proc.stdin:
                        proc.stdin.close()
                    proc.wait(timeout=5)
                except Exception:
                    try:
                        proc.kill()
                    except OSError:
                        pass

    threads = [threading.Thread(target=_worker, daemon=True) for _ in range(n_workers)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return results


def _candidate_prefix_for_lang(lang: str) -> str:
    # Space-delimited languages need a leading space after completion prefix; CJK attaches directly
    return "" if lang in ("ja", "zh") else " "


def run_mc_scoring(
    probes: list[dict[str, Any]],
    out_scores: Path,
    checkpoint: str,
    score_fn: Optional[Callable[[str, list[str], str, dict[str, Any]], tuple[list[float], float, str]]] = None,
    infer_bin: str = "./build_infer/infer",
    config_path: str = "config_proxy_160m.json",
    vocab_dir: str = "vocab_10",
    prompt_mode: str = "completion",
    timeout: int = 120,
    workers: int = 4,
    infer_ctx: int = 256,
) -> list[dict[str, Any]]:
    """Compute smooth continuous log-prob, 10-way MC accuracy, rank & MRR (Schaeffer et al. 2023; Qi et al. 2023)."""
    out_scores.parent.mkdir(parents=True, exist_ok=True)
    # Build items for probes that have mc_candidates
    items: list[tuple[int, str, list[str]]] = []
    meta_list: list[tuple[dict[str, Any], str, str, list[str], str]] = []
    idx = 0
    for probe in probes:
        cands = probe.get("mc_candidates") or []
        true_val = str(probe.get("canonical_value") or ((probe.get("answers") or {}).get("en") or [""])[0].split()[0])
        if len(cands) < 2 or true_val not in cands:
            continue
        for lg in LANGS:
            prompt = format_probe_prompt(probe, lg, prompt_mode=prompt_mode)
            pref = _candidate_prefix_for_lang(lg)
            cand_strs = [pref + str(c) for c in cands]
            items.append((idx, prompt, cand_strs))
            meta_list.append((probe, lg, prompt, [str(c) for c in cands], true_val))
            idx += 1

    batch_res: dict[int, tuple[list[float], float, str]] = {}
    if score_fn is None and items:
        batch_res = _run_persistent_score_batch(
            items=items,
            infer_bin=infer_bin,
            model_path=checkpoint,
            config_path=config_path,
            vocab_dir=vocab_dir,
            timeout=timeout,
            workers=workers,
            infer_ctx=infer_ctx,
        )

    rows: list[dict[str, Any]] = []
    for i, (probe, lg, prompt, cands, true_val) in enumerate(meta_list):
        if score_fn is not None:
            lps, lat, st = score_fn(prompt, cands, lg, probe)
        else:
            lps, lat, st = batch_res.get(i, ([], 0.0, "error"))
        true_idx = cands.index(true_val)
        if st == "ok" and len(lps) == len(cands) and all(math.isfinite(x) for x in lps):
            true_lp = lps[true_idx]
            mx = max(lps)
            exps = [math.exp(x - mx) for x in lps]
            z = sum(exps) or 1.0
            probs = [e / z for e in exps]
            true_prob = probs[true_idx]
            best_idx = max(range(len(lps)), key=lambda j: lps[j])
            mc_correct = (best_idx == true_idx)
            rank = 1 + sum(1 for x in lps if x > true_lp)
            mrr = 1.0 / rank
            nll = -true_lp
        else:
            true_lp, true_prob, mc_correct, rank, mrr, nll = float("nan"), 0.0, False, len(cands), 0.0, float("nan")
        rows.append({
            "schema_version": SCHEMA_VERSION,
            "fact_id": probe["fact_id"],
            "group_id": probe.get("group_id", probe["fact_id"]),
            "domain": probe.get("domain", "general"),
            "track": probe.get("track", "default"),
            "split": probe.get("split", "dev"),
            "src_lang": probe.get("src_lang"),
            "tgt_lang": lg,
            "n_candidates": len(cands),
            "true_val": true_val,
            "true_logp": round(true_lp, 6) if math.isfinite(true_lp) else None,
            "true_nll": round(nll, 6) if math.isfinite(nll) else None,
            "true_prob": round(true_prob, 6),
            "mc_correct": bool(mc_correct),
            "rank": int(rank),
            "mrr": round(mrr, 6),
            "latency_s": lat,
            "status": st,
        })

    tmp = out_scores.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out_scores)
    return rows


def summarize_mc_scores(
    score_rows: list[dict[str, Any]],
    baseline_rows: Optional[list[dict[str, Any]]] = None,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Summarize smooth MC10 accuracy, NLL, prob, MRR overall, per-track, and paired vs baseline."""
    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        ok = [r for r in subset if r.get("status") == "ok" and r.get("true_nll") is not None]
        if not ok:
            return {"n": 0, "mc_acc": None, "mean_nll": None, "mean_prob": None, "mean_mrr": None}
        return {
            "n": len(ok),
            "mc_acc": round(sum(1 for r in ok if r["mc_correct"]) / len(ok), 4),
            "mean_nll": round(sum(float(r["true_nll"]) for r in ok) / len(ok), 4),
            "mean_prob": round(sum(float(r["true_prob"]) for r in ok) / len(ok), 4),
            "mean_mrr": round(sum(float(r["mrr"]) for r in ok) / len(ok), 4),
        }

    src_rows = [r for r in score_rows if r.get("src_lang") and r["tgt_lang"] == r["src_lang"]]
    tgt_rows = [r for r in score_rows if r.get("src_lang") and r["tgt_lang"] != r["src_lang"]]
    non_en_tgt = [r for r in tgt_rows if r["src_lang"] != "en" and r["tgt_lang"] != "en"]
    unseen_rows = [r for r in score_rows if not r.get("src_lang")]

    # Conditional MC10 transfer (on facts known in src_lang under MC10)
    known_fids = {r["fact_id"] for r in src_rows if r.get("mc_correct")}
    cond_tgt = [r for r in tgt_rows if r["fact_id"] in known_fids]

    by_track: dict[str, Any] = {}
    for tr in sorted({str(r.get("track", "default")) for r in score_rows}):
        t_all = [r for r in score_rows if str(r.get("track", "default")) == tr]
        t_src = [r for r in t_all if r.get("src_lang") and r["tgt_lang"] == r["src_lang"]]
        t_tgt = [r for r in t_all if r.get("src_lang") and r["tgt_lang"] != r["src_lang"]]
        t_known = {r["fact_id"] for r in t_src if r.get("mc_correct")}
        t_cond = [r for r in t_tgt if r["fact_id"] in t_known]
        by_track[tr] = {"src": _agg(t_src), "tgt_all": _agg(t_tgt), "tgt_cond_on_src_known": _agg(t_cond)}

    by_src_lang: dict[str, Any] = {}
    for sl in LANGS:
        ls_src = [r for r in src_rows if r.get("src_lang") == sl]
        ls_tgt = [r for r in tgt_rows if r.get("src_lang") == sl]
        ls_known = {r["fact_id"] for r in ls_src if r.get("mc_correct")}
        ls_cond = [r for r in ls_tgt if r["fact_id"] in ls_known]
        by_src_lang[sl] = {"src": _agg(ls_src), "tgt_all": _agg(ls_tgt), "tgt_cond_on_src_known": _agg(ls_cond)}

    matrix_30: list[dict[str, Any]] = []
    for a, b in permutations(LANGS, 2):
        sub = [r for r in tgt_rows if r.get("src_lang") == a and r.get("tgt_lang") == b]
        st = _agg(sub)
        matrix_30.append({"src": a, "tgt": b, **st})

    def _paired_stats(pair_list: list[tuple[dict[str, Any], dict[str, Any]]]) -> Optional[dict[str, Any]]:
        if not pair_list:
            return None
        d_mc = [((1.0 if c["mc_correct"] else 0.0) - (1.0 if b["mc_correct"] else 0.0)) for b, c in pair_list]
        d_nll = [(float(c["true_nll"]) - float(b["true_nll"])) for b, c in pair_list]  # negative = better!
        d_prob = [(float(c["true_prob"]) - float(b["true_prob"])) for b, c in pair_list]
        by_fid: dict[str, list[tuple[float, float, float]]] = defaultdict(list)
        for (b, c), dm, dn, dp in zip(pair_list, d_mc, d_nll, d_prob):
            by_fid[c["fact_id"]].append((dm, dn, dp))
        fkeys = sorted(by_fid.keys())
        rng = random.Random(seed)
        b_dm, b_dn = [], []
        for _ in range(n_boot):
            sm = sn = cnt = 0.0
            for _ in range(len(fkeys)):
                for dm, dn, _ in by_fid[rng.choice(fkeys)]:
                    sm += dm; sn += dn; cnt += 1.0
            if cnt > 0:
                b_dm.append(sm / cnt)
                b_dn.append(sn / cnt)
        b_dm.sort(); b_dn.sort()
        lo, hi = int(0.025 * (len(b_dm) - 1)), int(0.975 * (len(b_dm) - 1))
        return {
            "paired_tgt_queries": len(pair_list),
            "delta_mc_acc": round(sum(d_mc) / len(d_mc), 4),
            "delta_mc_acc_ci95": [round(b_dm[lo], 4), round(b_dm[hi], 4)] if b_dm else None,
            "delta_target_nll": round(sum(d_nll) / len(d_nll), 4),
            "delta_target_nll_ci95": [round(b_dn[lo], 4), round(b_dn[hi], 4)] if b_dn else None,
            "delta_true_prob": round(sum(d_prob) / len(d_prob), 4),
        }

    paired = None
    paired_by_track: dict[str, Any] = {}
    if baseline_rows is not None:
        bmap = {(r["fact_id"], r["tgt_lang"]): r for r in baseline_rows if r.get("status") == "ok" and r.get("true_nll") is not None}
        cmap = {(r["fact_id"], r["tgt_lang"]): r for r in score_rows if r.get("status") == "ok" and r.get("true_nll") is not None}
        common_tgt = [
            (bmap[k], cmap[k])
            for k in sorted(set(bmap) & set(cmap))
            if cmap[k].get("src_lang") and cmap[k]["tgt_lang"] != cmap[k]["src_lang"]
        ]
        paired = _paired_stats(common_tgt)
        for tr in sorted({str(c.get("track", "default")) for _, c in common_tgt}):
            sub_pairs = [(b, c) for b, c in common_tgt if str(c.get("track", "default")) == tr]
            paired_by_track[tr] = _paired_stats(sub_pairs)

    return {
        "src": _agg(src_rows),
        "tgt_all_30": _agg(tgt_rows),
        "tgt_non_en_20": _agg(non_en_tgt),
        "tgt_cond_on_src_known": _agg(cond_tgt),
        "unseen": _agg(unseen_rows),
        "by_track": by_track,
        "by_src_lang": by_src_lang,
        "paired_vs_baseline": paired,
        "paired_by_track": paired_by_track if baseline_rows is not None else None,
        "matrix_30": matrix_30,
    }


def run_probe(
    probes: list[dict[str, Any]],
    out_predictions: Path,
    checkpoint: str,
    infer_fn: Optional[Callable[[str, str, dict[str, Any]], tuple[str, float, str]]] = None,
    infer_bin: str = "./build_infer/infer",
    config_path: str = "config_1b_128k.json",
    vocab_dir: str = "vocab_10",
    prompt_mode: str = "instruct",
    prompt_version: str = "v1",
    max_tokens: int = 48,
    timeout: int = 120,
    resume: bool = True,
    checkpoint_hash_override: Optional[str] = None,
    persistent_infer: bool = False,
    workers: int = 1,
    infer_ctx: int = 512,
) -> list[dict[str, Any]]:
    """Run closed-book single-shot queries (6 per fact), preserving timeouts and supporting safe content-keyed resume."""
    out_predictions.parent.mkdir(parents=True, exist_ok=True)

    # BUG-03: Cache key binds checkpoint content hash + probes + tokenizer + config + prompt + decoding
    eval_cache_key = compute_eval_cache_key(
        checkpoint=checkpoint,
        probes=probes,
        vocab_dir=vocab_dir,
        config_path=config_path,
        prompt_mode=prompt_mode,
        prompt_version=prompt_version,
        max_tokens=max_tokens,
        checkpoint_hash_override=checkpoint_hash_override,
    )

    # Load existing successful rows ONLY when eval_cache_key matches AND output is valid non-empty (BUG-03/24!)
    existing_ok: dict[tuple[str, str], dict[str, Any]] = {}
    if resume and out_predictions.is_file():
        for ln in out_predictions.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            row = json.loads(ln)
            if row.get("eval_cache_key") != eval_cache_key:
                continue
            key = (row["fact_id"], row["tgt_lang"])
            if row.get("status") == "ok" and str(row.get("raw_output", "")).strip():
                existing_ok[key] = row

    # Optional persistent --stdin batch execution (loads model ONCE per worker, resets KV per prompt)
    batch_results: dict[int, tuple[str, float, str]] = {}
    if infer_fn is None and persistent_infer:
        pending_items: list[tuple[int, str]] = []
        q_idx = 0
        for probe in probes:
            fid = probe["fact_id"]
            for lg in LANGS:
                if (fid, lg) not in existing_ok:
                    pending_items.append((q_idx, format_probe_prompt(probe, lg, prompt_mode=prompt_mode)))
                q_idx += 1
        batch_results = _run_persistent_infer_batch(
            items=pending_items,
            infer_bin=infer_bin,
            model_path=checkpoint,
            config_path=config_path,
            vocab_dir=vocab_dir,
            max_tokens=max_tokens,
            timeout=timeout,
            workers=workers,
            infer_ctx=infer_ctx,
        )

    final_rows: list[dict[str, Any]] = []
    q_idx = 0
    for probe in probes:
        fid = probe["fact_id"]
        for lg in LANGS:
            cur_idx = q_idx
            q_idx += 1
            key = (fid, lg)
            if key in existing_ok:
                final_rows.append(existing_ok[key])
                continue

            prompt = format_probe_prompt(probe, lg, prompt_mode=prompt_mode)
            t0 = time.time()
            status = "ok"
            raw_out = ""
            if infer_fn is not None:
                try:
                    raw_out, latency, status = infer_fn(prompt, lg, probe)
                except TimeoutError:
                    raw_out, latency, status = "", round(time.time() - t0, 3), "timeout"
                except Exception as e:
                    raw_out, latency, status = f"(error: {e})", round(time.time() - t0, 3), "error"
            elif cur_idx in batch_results:
                raw_out, latency, status = batch_results[cur_idx]
            else:
                raw_out, _probs, latency = eval_ntp_phase.run_infer_one(
                    infer_bin=infer_bin,
                    model_path=checkpoint,
                    config_path=config_path,
                    vocab_dir=vocab_dir,
                    prompt=prompt,
                    max_tokens=max_tokens,
                    timeout=timeout,
                )
                if raw_out.startswith("(infer_error:"):
                    status = "timeout" if "timed out" in raw_out.lower() else "error"

            # BUG-24: Empty or whitespace-only outputs are NEVER recorded as status='ok'
            if status == "ok" and not str(raw_out or "").strip():
                status = "empty_output"

            if status == "ok":
                graded = grade_prediction(probe, lg, raw_out)
            else:
                graded = {
                    "correct": False, "lang_ok": False, "combined_ok": False,
                    "ambiguous": False, "answer_in_prompt": False, "reason": status,
                }

            rec = {
                "schema_version": SCHEMA_VERSION,
                "eval_cache_key": eval_cache_key,
                "fact_id": fid,
                "group_id": probe.get("group_id", fid),
                "domain": probe.get("domain", "general"),
                "track": probe.get("track", "default"),
                "split": probe.get("split", "dev"),
                "src_lang": probe.get("src_lang"),
                "tgt_lang": lg,
                "prompt_mode": prompt_mode,
                "prompt_version": prompt_version,
                "checkpoint": checkpoint,
                "raw_output": raw_out,
                "latency_s": latency,
                "status": status,
                **graded,
            }
            final_rows.append(rec)

    # Atomically rewrite deduplicated predictions.jsonl preserving every row including failures
    tmp = out_predictions.with_suffix(".jsonl.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        for r in final_rows:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    tmp.replace(out_predictions)
    return final_rows


def collapse_predictions_to_fact_rows(predictions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group per-(fact_id, tgt_lang) prediction rows into one fact row with per-lang bool maps."""
    by_fact: dict[str, dict[str, Any]] = {}
    for p in predictions:
        fid = p["fact_id"]
        if fid not in by_fact:
            by_fact[fid] = {
                "fact_id": fid,
                "group_id": p.get("group_id", fid),
                "domain": p.get("domain", "general"),
                "track": p.get("track", "default"),
                "split": p.get("split", "dev"),
                "src_lang": p.get("src_lang"),
                "correct": {lg: False for lg in LANGS},
                "lang_ok": {lg: None for lg in LANGS},
                "combined_ok": {lg: False for lg in LANGS},
                "status": {lg: "missing" for lg in LANGS},
            }
        lg = p["tgt_lang"]
        if lg in LANGS:
            by_fact[fid]["correct"][lg] = bool(p.get("correct", False))
            by_fact[fid]["lang_ok"][lg] = p.get("lang_ok")
            by_fact[fid]["combined_ok"][lg] = bool(p.get("combined_ok", False))
            by_fact[fid]["status"][lg] = p.get("status", "ok")
    return [by_fact[k] for k in sorted(by_fact.keys())]


def transfer_matrix(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Exact 30-direction conditional transfer matrix (P1.07 / CROSS_LINGUAL.md §2.2).

    `rows`: one dict per fact with `src_lang`, `correct[lang]` (and optional `combined_ok[lang]`, `status[lang]`).
    Returns exactly 30 rows in canonical `permutations(LANGS, 2)` order.
    """
    rows = list(rows)
    out: list[dict[str, Any]] = []
    for a, b in permutations(LANGS, 2):
        group = [r for r in rows if r.get("src_lang") == a]
        known = [r for r in group if r["correct"].get(a, False)]
        hits = sum(1 for r in known if r["correct"].get(b, False))
        comb_known = [r for r in group if (r.get("combined_ok") or r["correct"]).get(a, False)]
        comb_hits = sum(1 for r in known if (r.get("combined_ok") or r["correct"]).get(b, False))
        acc_tgt_hits = sum(1 for r in group if r["correct"].get(b, False))
        comb_tgt_hits = sum(1 for r in group if (r.get("combined_ok") or r["correct"]).get(b, False))
        errs = sum(
            1 for r in group
            if (r.get("status") or {}).get(a, "ok") != "ok" or (r.get("status") or {}).get(b, "ok") != "ok"
        )
        out.append({
            "src": a,
            "tgt": b,
            "n": len(group),
            "known": len(known),
            "hits": hits,
            "transfer": (hits / len(known)) if known else None,
            "acc_src": (len(known) / len(group)) if group else None,
            "acc_tgt": (acc_tgt_hits / len(group)) if group else None,
            "combined_hits": comb_hits,
            "combined_transfer": (comb_hits / len(known)) if known else None,
            "combined_acc_tgt": (comb_tgt_hits / len(group)) if group else None,
            "combined_known_src": len(comb_known),
            "errors": errs,
        })
    return out


def summarize_matrix(mat: list[dict[str, Any]]) -> dict[str, Any]:
    valid_30 = [r for r in mat if r["transfer"] is not None]
    non_en = [r for r in valid_30 if r["src"] != "en" and r["tgt"] != "en"]
    macro_30 = (sum(r["transfer"] for r in valid_30) / len(valid_30)) if valid_30 else None
    macro_non_en = (sum(r["transfer"] for r in non_en) / len(non_en)) if non_en else None
    macro_comb_30 = (sum(r["combined_transfer"] for r in valid_30) / len(valid_30)) if valid_30 else None
    src_accs = [r["acc_src"] for r in mat if r["acc_src"] is not None]
    macro_src = (sum(src_accs) / len(src_accs)) if src_accs else None
    weakest = min(valid_30, key=lambda r: (r["transfer"], f"{r['src']}->{r['tgt']}")) if valid_30 else None
    return {
        "valid_directions_of_30": len(valid_30),
        "valid_non_en_of_20": len(non_en),
        "macro_transfer_30": macro_30,
        "macro_transfer_non_en_20": macro_non_en,
        "macro_combined_transfer_30": macro_comb_30,
        "macro_acc_src": macro_src,
        "weakest_direction": (
            {"dir": f"{weakest['src']}->{weakest['tgt']}", "transfer": weakest["transfer"], "known": weakest["known"]}
            if weakest else None
        ),
    }


def bootstrap_by_group(
    rows: list[dict[str, Any]],
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, Any]:
    """Cluster bootstrap by group_id/fact_id returning 95% confidence intervals."""
    if not rows:
        return {"n_boot": 0, "macro_transfer_30_ci95": None, "macro_non_en_ci95": None}
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        groups[str(r.get("group_id") or r["fact_id"])].append(r)
    gkeys = sorted(groups.keys())
    rng = random.Random(seed)
    vals_30, vals_non_en, vals_comb = [], [], []
    for _ in range(n_boot):
        sample = []
        for _ in range(len(gkeys)):
            sample.extend(groups[rng.choice(gkeys)])
        s = summarize_matrix(transfer_matrix(sample))
        if s["macro_transfer_30"] is not None:
            vals_30.append(s["macro_transfer_30"])
        if s["macro_transfer_non_en_20"] is not None:
            vals_non_en.append(s["macro_transfer_non_en_20"])
        if s["macro_combined_transfer_30"] is not None:
            vals_comb.append(s["macro_combined_transfer_30"])

    def _ci(arr: list[float]):
        if not arr:
            return None
        arr.sort()
        lo = arr[int(0.025 * (len(arr) - 1))]
        hi = arr[int(0.975 * (len(arr) - 1))]
        return [round(lo, 4), round(hi, 4)]

    return {
        "n_boot": n_boot,
        "macro_transfer_30_ci95": _ci(vals_30),
        "macro_non_en_ci95": _ci(vals_non_en),
        "macro_combined_ci95": _ci(vals_comb),
    }


def compare_on_shared_known(
    rows_a: list[dict[str, Any]],
    rows_b: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare two models strictly on facts BOTH models know in src_lang (prevents denominator drift)."""
    map_a = {r["fact_id"]: r for r in rows_a}
    map_b = {r["fact_id"]: r for r in rows_b}
    shared_a, shared_b = [], []
    for fid in sorted(set(map_a) & set(map_b)):
        ra, rb = map_a[fid], map_b[fid]
        src = ra.get("src_lang")
        if src and ra["correct"].get(src) and rb["correct"].get(src):
            shared_a.append(ra)
            shared_b.append(rb)
    sa = summarize_matrix(transfer_matrix(shared_a))
    sb = summarize_matrix(transfer_matrix(shared_b))
    delta = (
        (sb["macro_transfer_30"] - sa["macro_transfer_30"])
        if (sa["macro_transfer_30"] is not None and sb["macro_transfer_30"] is not None)
        else None
    )
    return {
        "shared_known_facts": len(shared_a),
        "baseline": sa,
        "candidate": sb,
        "delta_macro_transfer_30": delta,
    }


def classify_eval_gate(
    predictions: list[dict[str, Any]],
    summary: dict[str, Any],
    unseen_preds: Optional[list[dict[str, Any]]] = None,
    unseen_summary: Optional[dict[str, Any]] = None,
    fact_rows: Optional[list[dict[str, Any]]] = None,
    max_unseen_guess_rate: float = 0.05,
    min_known_per_src: int = 1,
    min_valid_directions: int = 30,
    min_acc_src: float = 0.25,
    min_combined_transfer: float = 0.05,
) -> tuple[str, int, dict[str, Any]]:
    """BUG-02 / BUG-20 / BUG-24: Separate technical completion from promotion eligibility.

    Returns `(gate_status, exit_code, health)`:
      - `incomplete`       (2): technical failure (error, timeout, empty_output, or 0 queries)
      - `failed`           (1): negative control (unseen) leaked above threshold
      - `inconclusive`     (3): technically complete, but coverage/denominators below threshold
      - `failed_threshold` (4): technically complete & sufficient coverage, but acc_src or combined_transfer below threshold
      - `passed`           (0): technically complete AND all coverage/quality thresholds passed
    """
    all_preds = list(predictions) + (list(unseen_preds) if unseen_preds else [])
    total_q = len(all_preds)
    err_q = sum(1 for p in all_preds if p.get("status") == "error")
    to_q = sum(1 for p in all_preds if p.get("status") == "timeout")
    empty_q = sum(
        1 for p in all_preds
        if p.get("status") == "empty_output" or (p.get("status") == "ok" and not str(p.get("raw_output", "")).strip())
    )
    ok_q = sum(1 for p in all_preds if p.get("status") == "ok" and str(p.get("raw_output", "")).strip())

    known_by_src = {}
    if fact_rows is not None:
        known_by_src = {
            lg: sum(1 for r in fact_rows if r.get("src_lang") == lg and r["correct"].get(lg))
            for lg in LANGS
        }
    min_known_actual = min(known_by_src.values()) if known_by_src else 0

    technical_ok = (total_q > 0 and err_q == 0 and to_q == 0 and empty_q == 0)
    health = {
        "technical_ok": technical_ok,
        "total_queries": total_q,
        "ok_queries": ok_q,
        "error_queries": err_q,
        "timeout_queries": to_q,
        "empty_output_queries": empty_q,
        "known_by_src": known_by_src,
        "min_known_per_src_actual": min_known_actual,
        "thresholds": {
            "min_known_per_src": min_known_per_src,
            "min_valid_directions": min_valid_directions,
            "min_acc_src": min_acc_src,
            "min_combined_transfer": min_combined_transfer,
            "max_unseen_guess_rate": max_unseen_guess_rate,
        },
    }
    if not technical_ok:
        return "incomplete", 2, health
    if unseen_summary is not None and unseen_summary.get("guess_rate") is not None:
        if float(unseen_summary["guess_rate"]) > max_unseen_guess_rate:
            return "failed", 1, health

    valid_dirs = int(summary.get("valid_directions_of_30", 0))
    if valid_dirs < int(min_valid_directions) or (fact_rows is not None and min_known_actual < int(min_known_per_src)):
        return "inconclusive", 3, health

    acc_src = summary.get("macro_acc_src")
    comb_tr = summary.get("macro_combined_transfer_30")
    if (acc_src is None or float(acc_src) < float(min_acc_src)) or (
        comb_tr is None or float(comb_tr) < float(min_combined_transfer)
    ):
        return "failed_threshold", 4, health
    return "passed", 0, health


def write_report(
    out_dir: Path,
    fact_rows: list[dict[str, Any]],
    unseen_rows: Optional[list[dict[str, Any]]] = None,
    meta: Optional[dict[str, Any]] = None,
    n_boot: int = 500,
    predictions: Optional[list[dict[str, Any]]] = None,
    unseen_predictions: Optional[list[dict[str, Any]]] = None,
    min_known_per_src: int = 1,
    min_valid_directions: int = 30,
    min_acc_src: float = 0.25,
    min_combined_transfer: float = 0.05,
    baseline_fact_rows: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    """Emit matrix.csv, summary.json, and report.md with explicit technical health & promotion gate_status."""
    out_dir.mkdir(parents=True, exist_ok=True)
    mat = transfer_matrix(fact_rows)
    assert len(mat) == 30, f"expected 30 directions, got {len(mat)}"
    summary = summarize_matrix(mat)
    boot = bootstrap_by_group(fact_rows, n_boot=n_boot)

    # Per-domain and per-track breakdown
    by_dom: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_track_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in fact_rows:
        by_dom[str(r.get("domain", "general"))].append(r)
        by_track_rows[str(r.get("track", "default"))].append(r)
    domain_summaries = {dom: summarize_matrix(transfer_matrix(drows)) for dom, drows in sorted(by_dom.items())}
    track_summaries = {tr: summarize_matrix(transfer_matrix(trows)) for tr, trows in sorted(by_track_rows.items())}

    # Negative control (unseen)
    unseen_summary = None
    if unseen_rows is not None:
        total_q = len(unseen_rows) * len(LANGS)
        hits = sum(1 for r in unseen_rows for lg in LANGS if r["correct"].get(lg))
        unseen_summary = {
            "unseen_facts": len(unseen_rows),
            "total_queries": total_q,
            "accidental_hits": hits,
            "guess_rate": (hits / total_q) if total_q else None,
        }

    # Technical health + promotion gate status (BUG-02 / BUG-20 / BUG-24)
    if predictions is not None:
        gate_status, gate_exit_code, health = classify_eval_gate(
            predictions, summary,
            unseen_preds=unseen_predictions,
            unseen_summary=unseen_summary,
            fact_rows=fact_rows,
            min_known_per_src=min_known_per_src,
            min_valid_directions=min_valid_directions,
            min_acc_src=min_acc_src,
            min_combined_transfer=min_combined_transfer,
        )
    else:
        synth_preds = [
            {"status": (r.get("status") or {}).get(lg, "ok"), "raw_output": "synthetic"}
            for r in fact_rows for lg in LANGS
        ]
        gate_status, gate_exit_code, health = classify_eval_gate(
            synth_preds, summary,
            unseen_summary=unseen_summary,
            fact_rows=fact_rows,
            min_known_per_src=min_known_per_src,
            min_valid_directions=min_valid_directions,
            min_acc_src=min_acc_src,
            min_combined_transfer=min_combined_transfer,
        )

    paired_vs_baseline = (
        compare_on_shared_known(baseline_fact_rows, fact_rows) if baseline_fact_rows is not None else None
    )

    # Write matrix.csv (exact 30 rows)
    csv_path = out_dir / "matrix.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as cfh:
        w = csv.writer(cfh)
        w.writerow([
            "src", "tgt", "n", "known", "hits", "transfer", "acc_src", "acc_tgt",
            "combined_hits", "combined_transfer", "combined_acc_tgt", "errors",
        ])
        for r in mat:
            fmt = lambda v: "N/A" if v is None else f"{v:.6f}"
            w.writerow([
                r["src"], r["tgt"], r["n"], r["known"], r["hits"],
                fmt(r["transfer"]), fmt(r["acc_src"]), fmt(r["acc_tgt"]),
                r["combined_hits"], fmt(r["combined_transfer"]), fmt(r["combined_acc_tgt"]), r["errors"],
            ])

    full_summary = {
        "schema_version": SCHEMA_VERSION,
        "technical_ok": health["technical_ok"],
        "gate_status": gate_status,
        "gate_exit_code": gate_exit_code,
        "health": health,
        "meta": meta or {},
        "overall": summary,
        "bootstrap": boot,
        "by_domain": domain_summaries,
        "by_track": track_summaries,
        "unseen_control": unseen_summary,
        "paired_vs_baseline": paired_vs_baseline,
        "matrix": mat,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(full_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    def _pct(v: Optional[float]) -> str:
        return "N/A" if v is None else f"{100.0 * v:.1f}%"

    md = [
        f"# Cross-Lingual Knowledge Transfer — Closed-Book Report (`{gate_status.upper()}`)",
        "",
        f"- **Gate Status:** `{gate_status}` (exit={gate_exit_code}) | Health: ok={health['ok_queries']}/{health['total_queries']} errors={health['error_queries']} timeouts={health['timeout_queries']} empty={health['empty_output_queries']}",
        f"- **Valid Directions:** {summary['valid_directions_of_30']}/30 (non-EN: {summary['valid_non_en_of_20']}/20)",
        f"- **Macro Transfer (30-dir):** {_pct(summary['macro_transfer_30'])} (95% CI: {boot['macro_transfer_30_ci95']})",
        f"- **Macro Transfer (20 non-EN):** {_pct(summary['macro_transfer_non_en_20'])} (95% CI: {boot['macro_non_en_ci95']})",
        f"- **Macro Combined (correct && lang_ok):** {_pct(summary['macro_combined_transfer_30'])}",
        f"- **Macro Source Accuracy:** {_pct(summary['macro_acc_src'])}",
        f"- **Weakest Direction:** `{summary['weakest_direction']}`",
    ]
    if unseen_summary is not None:
        md.append(
            f"- **Unseen Negative Control:** {unseen_summary['accidental_hits']}/{unseen_summary['total_queries']} "
            f"({_pct(unseen_summary['guess_rate'])})"
        )
    if health.get("known_by_src"):
        ks = ", ".join(f"{lg}:{health['known_by_src'].get(lg, 0)}" for lg in LANGS)
        md.append(f"- **Known Facts per Source Language:** `{ks}` (min={health['min_known_per_src_actual']})")
    if paired_vs_baseline is not None:
        md.append(
            f"- **Paired Shared-Known vs Baseline:** `shared_known={paired_vs_baseline['shared_known_facts']}`, "
            f"`delta_macro_transfer_30={paired_vs_baseline['delta_macro_transfer_30']}`"
        )
    md += [
        "",
        "## 30-Direction Transfer Matrix",
        "",
        "| Src -> Tgt | N | Known | Hits | Transfer | Acc Src | Acc Tgt | Combined | Errors |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in mat:
        md.append(
            f"| `{r['src']}->{r['tgt']}` | {r['n']} | {r['known']} | {r['hits']} | "
            f"{_pct(r['transfer'])} | {_pct(r['acc_src'])} | {_pct(r['acc_tgt'])} | "
            f"{_pct(r['combined_transfer'])} | {r['errors']} |"
        )
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return full_summary


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def main() -> int:
    ap = argparse.ArgumentParser(description="Closed-book 30-direction CLKT evaluator (P1.05 / P1.07)")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--probes", required=True)
    ap.add_argument("--unseen", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--infer_bin", default="./build_infer/infer")
    ap.add_argument("--config", default="config_1b_128k.json")
    ap.add_argument("--vocab", default="vocab_10")
    ap.add_argument("--prompt_mode", choices=("instruct", "completion", "completion_paraphrased"), default="instruct")
    ap.add_argument("--prompt_version", default="v1")
    ap.add_argument("--max_tokens", type=int, default=48)
    ap.add_argument("--timeout", type=int, default=120)
    ap.add_argument("--persistent_infer", action="store_true",
                    help="Reuse persistent `--stdin --eot_marker` infer workers (resets KV per prompt)")
    ap.add_argument("--score_mc", action="store_true",
                    help="Also compute smooth continuous log-prob, 10-way MC transfer & MRR via --score_stdin")
    ap.add_argument("--compare_mc_scores", default="",
                    help="Optional baseline mc_scores.jsonl for paired delta_mc_acc & delta_target_nll")
    ap.add_argument("--workers", type=int, default=1,
                    help="Number of parallel persistent infer workers (with --persistent_infer)")
    ap.add_argument("--infer_ctx", type=int, default=512,
                    help="KV-cache cap for persistent closed-book infer workers")
    ap.add_argument("--no_resume", action="store_true")
    ap.add_argument("--n_boot", type=int, default=500)
    ap.add_argument("--min_known_per_src", type=int, default=1)
    ap.add_argument("--min_valid_directions", type=int, default=30)
    ap.add_argument("--min_acc_src", type=float, default=0.25)
    ap.add_argument("--min_combined_transfer", type=float, default=0.05)
    ap.add_argument("--compare_predictions", default="",
                    help="Optional baseline predictions.jsonl for paired shared-known comparison")
    ap.add_argument("--strict_gate", action="store_true",
                    help="(Default behavior) Return nonzero exit code on incomplete(2)/inconclusive(3)/failed_threshold(4)/failed(1)")
    ap.add_argument("--allow_below_threshold", action="store_true",
                    help="Measurement-only mode: return 0 on inconclusive(3)/failed_threshold(4); still nonzero on incomplete(2)/failed(1)")
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    out_dir = _r(args.out)
    probes = _load_jsonl(_r(args.probes))
    preds = run_probe(
        probes=probes,
        out_predictions=out_dir / "predictions.jsonl",
        checkpoint=args.checkpoint,
        infer_bin=args.infer_bin,
        config_path=args.config,
        vocab_dir=args.vocab,
        prompt_mode=args.prompt_mode,
        prompt_version=args.prompt_version,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        resume=not args.no_resume,
        persistent_infer=args.persistent_infer,
        workers=args.workers,
        infer_ctx=args.infer_ctx,
    )
    fact_rows = collapse_predictions_to_fact_rows(preds)

    unseen_rows = None
    unseen_preds = None
    if args.unseen:
        unseen_probes = _load_jsonl(_r(args.unseen))
        unseen_preds = run_probe(
            probes=unseen_probes,
            out_predictions=out_dir / "unseen_predictions.jsonl",
            checkpoint=args.checkpoint,
            infer_bin=args.infer_bin,
            config_path=args.config,
            vocab_dir=args.vocab,
            prompt_mode=args.prompt_mode,
            prompt_version=args.prompt_version,
            max_tokens=args.max_tokens,
            timeout=args.timeout,
            resume=not args.no_resume,
            persistent_infer=args.persistent_infer,
            workers=args.workers,
            infer_ctx=args.infer_ctx,
        )
        unseen_rows = collapse_predictions_to_fact_rows(unseen_preds)

    base_rows = None
    if args.compare_predictions:
        base_rows = collapse_predictions_to_fact_rows(_load_jsonl(_r(args.compare_predictions)))

    mc_summary = None
    if args.score_mc:
        mc_probes = list(probes)
        if args.unseen:
            mc_probes.extend(_load_jsonl(_r(args.unseen)))
        mc_rows = run_mc_scoring(
            probes=mc_probes,
            out_scores=out_dir / "mc_scores.jsonl",
            checkpoint=args.checkpoint,
            infer_bin=args.infer_bin,
            config_path=args.config,
            vocab_dir=args.vocab,
            prompt_mode=(args.prompt_mode if args.prompt_mode != "instruct" else "completion"),
            timeout=args.timeout,
            workers=max(1, args.workers),
            infer_ctx=args.infer_ctx,
        )
        base_mc = _load_jsonl(_r(args.compare_mc_scores)) if args.compare_mc_scores else None
        mc_summary = summarize_mc_scores(mc_rows, baseline_rows=base_mc, n_boot=args.n_boot)
        (out_dir / "mc_summary.json").write_text(
            json.dumps(mc_summary, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(
            f"[CLKT-MC10] src_mc={mc_summary['src']['mc_acc']} tgt30_mc={mc_summary['tgt_all_30']['mc_acc']} "
            f"tgt30_nll={mc_summary['tgt_all_30']['mean_nll']} unseen_mc={mc_summary['unseen']['mc_acc']} "
            f"paired={mc_summary['paired_vs_baseline']}",
            flush=True,
        )

    rep = write_report(
        out_dir=out_dir,
        fact_rows=fact_rows,
        unseen_rows=unseen_rows,
        meta={
            "checkpoint": args.checkpoint,
            "probes": args.probes,
            "unseen": args.unseen or None,
            "prompt_mode": args.prompt_mode,
            "prompt_version": args.prompt_version,
        },
        n_boot=args.n_boot,
        predictions=preds,
        unseen_predictions=unseen_preds,
        min_known_per_src=args.min_known_per_src,
        min_valid_directions=args.min_valid_directions,
        min_acc_src=args.min_acc_src,
        min_combined_transfer=args.min_combined_transfer,
        baseline_fact_rows=base_rows,
    )
    ov = rep["overall"]
    gs = rep["gate_status"]
    g_rc = int(rep["gate_exit_code"])
    print(
        f"[CLKT-EVAL] status={gs} technical_ok={rep['technical_ok']} valid={ov['valid_directions_of_30']}/30 "
        f"macro30={ov['macro_transfer_30']} combined30={ov['macro_combined_transfer_30']} "
        f"errors={rep['health']['error_queries']} timeouts={rep['health']['timeout_queries']} "
        f"empty={rep['health']['empty_output_queries']} out={out_dir}"
    )
    # BUG-02 / BUG-20: Default to returning gate_exit_code directly so 0% transfer (4) and
    # insufficient coverage (3) NEVER exit 0 as "passed".
    if g_rc in (1, 2):
        return g_rc
    if args.allow_below_threshold and not args.strict_gate:
        return 0
    return g_rc


if __name__ == "__main__":
    sys.exit(main())
