#!/usr/bin/env python3
"""build_crossicpt_mini_exp.py — Build 100% Zero-Synthetic-Translation CrossIC-PT Causal Mini-Experiment.

Compares two strictly unconfounded arms on 160.8M proxy (0% <|translate|>, 0% synthetic parallel sentences):
  - Shared Warm-Start (180M tok): 12 MB/lang clean 6-lang Disk D: prose + pure entity_aliases_only.txt (0 fact values).
  - Arm A0 (Monolingual Separated Control, 90M tok):
      Exact same retained comparable human articles (Wikipedia QID 6-lang + MDN + OWASP/ProGit),
      placed SEPARATELY into each language's own monolingual folder and shuffled independently
      (NEVER co-located in the same 4K context window!) + identical 6-paraphrase source-only facts.
  - Arm A1 (CrossIC-PT 10% SWA-Aware Interleaved, 90M tok):
      EXACT SAME retained comparable human articles, rendered via `render_crossic_pt_chunks()`
      at `chunk_tokens <= 320` (so adjacent cross-lingual chunks span <= 768 tokens << SWA=2048!)
      across all 30 directed pairs (including all 20 Non-EN pairs directly), 0% <|translate|>!
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    CANONICAL_LANG_TAGS,
    DOC_SEP,
    LANGS,
    NON_EN_20_DIRECTIONS,
    TRANSLATE_TAG,
    make_record_id,
    stable_sha256,
)
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    render_crossic_pt_chunks,
    split_text_semantic_chunks,
    write_indexed_shard,
)
from audit_crosslingual_leakage import run_full_audit  # noqa: E402
from build_clkt_v2_from_local_d import (  # noqa: E402
    DEFAULT_6TIER_ROOT,
    DEFAULT_CLEAN_ROOT,
    extract_local_prose,
    pack_dedup_tarball,
)
from build_crosslingual_holdout import (  # noqa: E402
    LANG_TO_BUCKET_DIR,
    assign_source,
    generate_controlled_facts,
    group_facts,
    write_entity_alias_bridge,
    write_splits,
)
from compile_clkt_plan import _portable_path, compile_plan  # noqa: E402

DEFAULT_FRESH_2026 = Path(r"D:\transformer_175b_data\fresh_2026_corpus")
DEFAULT_WIKI_QID_JSONL = ROOT / "data" / "crossic_pt_corpus" / "wiki_qid_6lang_comparable.jsonl"

_TAG_PATTERNS: list[tuple[str, str]] = [
    ("<|lang_en|>", "en"),
    ("<|lang_ja|>", "ja"),
    ("<|lang_id|>", "id"),
    ("<|lang_ko|>", "ko"),
    ("[ZH]", "zh"),
    ("[AR]", "ar"),
    ("<|lang_zh|>", "zh"),
    ("<|lang_ar|>", "ar"),
]
_TAG_SPLIT_RE = re.compile(
    r"(<\|lang_en\|>|<\|lang_ja\|>|<\|lang_id\|>|<\|lang_ko\|>|<\|lang_zh\|>|<\|lang_ar\|>|\[ZH\]|\[AR\])"
)


def _strip_translate_and_clean(text: str) -> str:
    t = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    t = t.replace(TRANSLATE_TAG, "\n").replace(DOC_SEP, "\n\n")
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def _parse_multilang_comparable_file(path: Path, source_prefix: str, domain: str) -> list[dict[str, Any]]:
    """Parse legacy Disk D comparable .txt files into clean per-language dicts with 0 <|translate|>."""
    if not path.is_file():
        return []
    raw = path.read_text(encoding="utf-8", errors="replace")
    docs = [d.strip() for d in raw.split(DOC_SEP) if d.strip()]
    tag_to_lang = dict(_TAG_PATTERNS)
    out: list[dict[str, Any]] = []
    for idx, doc in enumerate(docs):
        doc_clean = doc.replace(TRANSLATE_TAG, "\n")
        parts = _TAG_SPLIT_RE.split(doc_clean)
        texts: dict[str, str] = {}
        cur_lg: str | None = None
        for p in parts:
            if p in tag_to_lang:
                cur_lg = tag_to_lang[p]
            elif cur_lg is not None:
                body = _strip_translate_and_clean(p)
                if len(body) >= 140:
                    if cur_lg in texts:
                        texts[cur_lg] = texts[cur_lg] + "\n\n" + body
                    else:
                        texts[cur_lg] = body
        if len(texts) >= 2:
            out.append({
                "group_id": f"{source_prefix}:{idx:05d}",
                "source_id": f"diskd:{source_prefix}:{idx:05d}",
                "domain": domain,
                "task": "crossic_pt_docs" if domain in ("code", "cybersec") else "crossic_pt_wiki",
                "texts": texts,
            })
    return out


def load_comparable_human_corpus(
    wiki_qid_jsonl: Path,
    fresh_2026_root: Path,
    max_mdn_docs: int = 450,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load 100% human-authored comparable multi-language documents (0% synthetic translation)."""
    docs: list[dict[str, Any]] = []
    seen_gids: set[str] = set()

    # 1. Fresh curated 6-language Wikipedia QID Vital L4 articles
    if wiki_qid_jsonl.is_file():
        for ln in wiki_qid_jsonl.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            row = json.loads(ln)
            qid = str(row.get("qid") or "").strip()
            if not qid or qid in seen_gids:
                continue
            texts = {
                lg: _strip_translate_and_clean(txt)
                for lg, txt in (row.get("texts") or {}).items()
                if lg in LANGS and len(_strip_translate_and_clean(txt)) >= 140
            }
            if len(texts) >= 2:
                seen_gids.add(qid)
                docs.append({
                    "group_id": f"wiki:{qid}",
                    "source_id": f"wikimedia:{qid}",
                    "domain": str(row.get("domain") or "science"),
                    "task": "crossic_pt_wiki",
                    "texts": texts,
                })

    # 2. Local Disk D human-authored comparable Wikipedia/OWASP/ProGit/MDN docs (legacy <|translate|> stripped!)
    if fresh_2026_root.is_dir():
        local_specs = [
            (fresh_2026_root / "bridges" / "mixed" / "wiki_qid_comparable_6lang.txt", "diskd_wiki_gen", "science"),
            (fresh_2026_root / "science_6lang" / "mixed" / "wiki_science_parallel_6lang.txt", "diskd_wiki_sci", "science"),
            (fresh_2026_root / "math_6lang" / "mixed" / "wiki_math_parallel_6lang.txt", "diskd_wiki_math", "math"),
            (fresh_2026_root / "code_docs_6lang" / "mixed" / "wiki_cs_code_parallel_6lang.txt", "diskd_wiki_cs", "technology"),
            (fresh_2026_root / "cybersec_defensive_2026" / "mixed" / "wiki_qid_cybersec_6lang.txt", "diskd_wiki_sec", "technology"),
            (fresh_2026_root / "cybersec_defensive_2026" / "mixed" / "owasp_parallel_6lang.txt", "diskd_owasp", "cybersec"),
            (fresh_2026_root / "code_docs_6lang" / "mixed" / "progit2_parallel_6lang.txt", "diskd_progit", "code"),
        ]
        for fp, pref, dom in local_specs:
            if "corrupt_skip" in str(fp).lower():
                continue
            docs.extend(_parse_multilang_comparable_file(fp, pref, dom))

        mdn_fp = fresh_2026_root / "bridges" / "mixed" / "mdn_parallel_en_ja_ko_zh.txt"
        if mdn_fp.is_file() and max_mdn_docs > 0:
            mdn_all = _parse_multilang_comparable_file(mdn_fp, "diskd_mdn", "code")
            rng = random.Random(seed)
            rng.shuffle(mdn_all)
            docs.extend(mdn_all[:max_mdn_docs])

    if not docs:
        raise RuntimeError(f"No comparable human documents found (checked {wiki_qid_jsonl} and {fresh_2026_root})")

    by_task: dict[str, int] = defaultdict(int)
    by_dom: dict[str, int] = defaultdict(int)
    for d in docs:
        by_task[d["task"]] += 1
        by_dom[d["domain"]] += 1
    print(f"[CROSSIC-CORPUS] Loaded {len(docs)} human comparable groups | by_task={dict(by_task)} | by_dom={dict(by_dom)}", flush=True)
    return docs


def build_balanced_30dir_crossicpt_records(
    docs: list[dict[str, Any]],
    per_dir_target: int = 80,
    chunk_tokens: int = 320,
    max_total_tokens: int = 3600,
    seed: int = 42,
    tokenizer=None,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], dict[str, Any]]:
    """Build strictly balanced 30-direction SWA-aware CrossIC-PT records AND exact parity monolingual chunks.

    Returns:
      - `a1_records`: interleaved CrossIC-PT records for Arm A1 (0% <|translate|>, SWA-2048 aware)
      - `a0_mono_by_lang`: EXACT SAME retained chunks per language for Arm A0 (separated by language!)
      - `stats`: coverage, direction counts, token counts, and max SWA cross-lang span
    """
    rng = random.Random(seed)
    pool_by_dir: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for doc in docs:
        avail = sorted(doc["texts"].keys())
        for sl in avail:
            for tl in avail:
                if sl != tl:
                    pool_by_dir[(sl, tl)].append(doc)

    missing_dirs = [d for d in ALL_30_DIRECTIONS if not pool_by_dir.get(d)]
    if missing_dirs:
        raise RuntimeError(f"Comparable corpus missing directions: {missing_dirs}")

    # Assign each document group to under-filled directions first (minimizes group repeats across directions)
    a1_records: list[dict[str, Any]] = []
    a0_mono_by_lang: dict[str, list[str]] = {lg: [] for lg in LANGS}
    dir_counts: dict[tuple[str, str], int] = defaultdict(int)
    task_counts: dict[str, int] = defaultdict(int)
    opening_counts: dict[str, int] = defaultdict(int)
    max_span_seen = 0
    max_chunk_seen = 0
    total_a1_tokens = 0
    total_a0_tokens = 0

    # Shuffle each direction pool deterministically; select `per_dir_target` per direction.
    # Cap technical docs (MDN/OWASP/ProGit) to <= 20% per direction so Wikipedia QID articles
    # dominate (>= 64 of 80) across ALL 30 directions (prevents MDN crowding out EN/JA/KO/ZH!).
    # Use a single unified task="crossic_pt" across all 30/30 directions so C++ PretrainDataset
    # assigns exact equal 1/30th token quota to every direction (ZERO sparse-task oversampling!).
    max_docs_per_dir = max(4, per_dir_target // 5)
    group_use_count: dict[str, int] = defaultdict(int)
    for sl, tl in ALL_30_DIRECTIONS:
        pool = list(pool_by_dir[(sl, tl)])
        wiki_pool = [d for d in pool if d["task"] == "crossic_pt_wiki"]
        docs_pool = [d for d in pool if d["task"] != "crossic_pt_wiki"]
        rng.shuffle(wiki_pool)
        rng.shuffle(docs_pool)
        wiki_pool.sort(key=lambda d: group_use_count[d["group_id"]])
        docs_pool.sort(key=lambda d: group_use_count[d["group_id"]])
        take_docs = docs_pool[: min(max_docs_per_dir, len(docs_pool))]
        need_wiki = per_dir_target - len(take_docs)
        take_wiki = wiki_pool[:need_wiki]
        chosen = take_wiki + take_docs
        if len(chosen) < per_dir_target:
            # Fallback if a direction has fewer wiki items than need_wiki
            extra = [d for d in docs_pool[len(take_docs) :] if d not in chosen]
            chosen.extend(extra[: per_dir_target - len(chosen)])
        for idx, doc in enumerate(chosen):
            gid = doc["group_id"]
            group_use_count[gid] += 1
            pair_texts = {sl: doc["texts"][sl], tl: doc["texts"][tl]}
            rendered, meta = render_crossic_pt_chunks(
                pair_texts,
                [sl, tl],
                chunk_tokens=chunk_tokens,
                max_total_tokens=max_total_tokens,
                tokenizer=tokenizer,
            )
            assert TRANSLATE_TAG not in rendered, f"Unexpected <|translate|> in {gid}"
            max_span_seen = max(max_span_seen, int(meta["max_adjacent_cross_lang_span_tokens"]))
            max_chunk_seen = max(max_chunk_seen, int(meta["max_chunk_tokens"]))

            chash = stable_sha256(rendered)
            a1_records.append({
                "record_id": make_record_id(gid, "crossic_pt", sl, tl, chash, variant=f"crossic:{sl}_{tl}:{idx}"),
                "group_id": gid,
                "source_id": doc["source_id"],
                "domain": doc["domain"],
                "task": "crossic_pt",
                "sub_source": doc["task"],
                "split": "train",
                "src_lang": sl,
                "tgt_lang": tl,
                "target_byte_offset": int(meta["target_byte_offset"]),
                "token_count": int(meta["total_tokens"]),
                "text": rendered,
            })
            total_a1_tokens += int(meta["total_tokens"])
            dir_counts[(sl, tl)] += 1
            task_counts[doc["task"]] += 1
            opening_counts[sl] += 1

            # Extract the EXACT SAME retained chunks per language directly from meta["emitted_blocks"]
            # (never re-splitting on "\n\n", so multi-paragraph chunks are preserved 100.0% byte-for-byte!)
            src_blocks = [body for blg, body in meta["emitted_blocks"] if blg == sl]
            tgt_blocks = [body for blg, body in meta["emitted_blocks"] if blg == tl]
            stag = CANONICAL_LANG_TAGS[sl]
            ttag = CANONICAL_LANG_TAGS[tl]
            if src_blocks:
                s_mono = f"{stag}\n" + "\n\n".join(src_blocks)
                a0_mono_by_lang[sl].append(s_mono)
                total_a0_tokens += (
                    len(tokenizer.encode(s_mono, add_bos=True, add_eos=True))
                    if tokenizer is not None
                    else max(12, len(s_mono.encode("utf-8")) // 3)
                )
            if tgt_blocks:
                t_mono = f"{ttag}\n" + "\n\n".join(tgt_blocks)
                a0_mono_by_lang[tl].append(t_mono)
                total_a0_tokens += (
                    len(tokenizer.encode(t_mono, add_bos=True, add_eos=True))
                    if tokenizer is not None
                    else max(12, len(t_mono.encode("utf-8")) // 3)
                )

    rng.shuffle(a1_records)
    for lg in LANGS:
        rng.shuffle(a0_mono_by_lang[lg])

    stats = {
        "n_a1_records": len(a1_records),
        "directions_covered": len(dir_counts),
        "non_en_20_records": sum(dir_counts[d] for d in NON_EN_20_DIRECTIONS),
        "by_task": dict(task_counts),
        "opening_by_lang": dict(opening_counts),
        "min_per_dir": min(dir_counts.values()),
        "max_per_dir": max(dir_counts.values()),
        "max_chunk_tokens": max_chunk_seen,
        "max_adjacent_cross_lang_span_tokens": max_span_seen,
        "total_a1_tokens": total_a1_tokens,
        "total_a0_tokens": total_a0_tokens,
        "a0_docs_by_lang": {lg: len(a0_mono_by_lang[lg]) for lg in LANGS},
    }
    print(
        f"[CROSSIC-30DIR] records={stats['n_a1_records']} dirs={stats['directions_covered']}/30 "
        f"non_en_20={stats['non_en_20_records']} max_chunk={max_chunk_seen} max_swa_span={max_span_seen} "
        f"a1_toks={total_a1_tokens:,} a0_toks={total_a0_tokens:,}",
        flush=True,
    )
    return a1_records, a0_mono_by_lang, stats


def materialize_crossicpt_arm(
    code: str,
    seed: int,
    arm_dir: Path,
    base_prose_dir: Path,
    exposures: list[dict[str, Any]],
    a1_records: list[dict[str, Any]],
    a0_mono_by_lang: dict[str, list[str]],
    arm_tokens: int,
    probes_path: Path,
    unseen_path: Path,
    exposures_path: Path,
    base_cfg: dict[str, Any],
    arch_config: str,
    fact_budget_pct: float,
    fact_max_repeats: int,
    alignment_pct: int,
    tokenizer=None,
) -> Path:
    corpus_dir = arm_dir / "corpus"
    idx_dir = arm_dir / "indexes"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    if idx_dir.exists():
        shutil.rmtree(idx_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    idx_dir.mkdir(parents=True, exist_ok=True)
    if isinstance(fact_budget_pct, bool):
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}")
    try:
        eff_fact_pct = float(fact_budget_pct)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}") from exc
    if not math.isfinite(eff_fact_pct) or eff_fact_pct < 0 or eff_fact_pct >= 100:
        raise ValueError(f"invalid fact_budget_pct={fact_budget_pct!r}")
    if type(fact_max_repeats) is not int or fact_max_repeats < 0:
        raise ValueError(f"invalid fact_max_repeats={fact_max_repeats!r}")
    fact_enabled = eff_fact_pct > 0  # zero budget disables facts; fact_max_repeats=0 means unlimited cap
    if tokenizer is None:
        raise ValueError("exact BPE tokenizer required for CrossIC-PT arm materialization")
    if fact_enabled:
        for req_p in (exposures_path, probes_path, unseen_path):
            if req_p is None or not req_p.is_file() or req_p.stat().st_size == 0:
                raise ValueError(f"missing required CLKT input: {req_p}")

    # Stream 2: copy base clean 6-lang prose (deduped in tarball and symlinked on Linux!)
    for lg in LANGS:
        bname = LANG_TO_BUCKET_DIR[lg]
        dst_b = corpus_dir / bname
        dst_b.mkdir(parents=True, exist_ok=True)
        for src_f in (base_prose_dir / bname).glob("*.txt"):
            shutil.copy2(src_f, dst_b / src_f.name)

    # Stream 1: Locked multi-paraphrase source_only fact shards (100% IDENTICAL across Arm A0 & Arm A1!)
    fact_shards: list[dict[str, Any]] = []
    if fact_enabled:
        by_lang_exp: dict[str, list[dict[str, Any]]] = {lg: [] for lg in LANGS}
        for e in exposures:
            by_lang_exp[e["src_lang"]].append(e)
        fact_shards = []
        for lg in LANGS:
            frecs = []
            max_p = max(
                (len(e["statements"]) if isinstance(e.get("statements"), list) and e.get("statements") else 1)
                for e in by_lang_exp[lg]
            )
            for pidx in range(max_p):
                for e in by_lang_exp[lg]:
                    stmt_list = e.get("statements") if isinstance(e.get("statements"), list) and e.get("statements") else [e["statement"]]
                    if pidx >= len(stmt_list):
                        continue
                    s = str(stmt_list[pidx])
                    chash = stable_sha256(s)
                    frecs.append({
                        "record_id": make_record_id(e["group_id"], "source_only", lg, None, chash, variant=f"fact:{pidx}"),
                        "group_id": e["group_id"],
                        "fact_id": e["fact_id"],
                        "source_id": e["source_id"],
                        "domain": e.get("domain", "general"),
                        "task": "source_only",
                        "split": "train",
                        "src_lang": lg,
                        "tgt_lang": "",
                        "target_byte_offset": 0,
                        "text": s,
                    })
            ftxt = corpus_dir / "facts" / LANG_TO_BUCKET_DIR[lg] / "source.txt"
            fidx = idx_dir / f"fact_shard_{lg}.idx.jsonl"
            write_indexed_shard(frecs, ftxt, fidx, tokenizer=tokenizer)
            fact_shards.append({"text_path": _portable_path(ftxt), "index_path": _portable_path(fidx)})
    # Stream 3: Arm A0 (separated per-language monolingual comparable docs!) vs Arm A1 (interleaved CrossIC-PT 10%)
    is_crossic = (code == "A1")
    indexed_shards = []
    bos_eos_comp = 0
    if not is_crossic:
        # Place 6 SEPARATE single-language files inside `corpus/mixed/` (one file per language, shuffled independently)!
        # Why?
        #   1) C++ PretrainDataset allocates EXACT `alignment_pct = 10%` weight to `Language::Mixed` (exact parity with Arm A1!)
        #   2) Each shard load reads from ONE language file only -> ZERO cross-lingual mixing inside any 4K window!
        mix_dir = corpus_dir / "mixed"
        mix_dir.mkdir(parents=True, exist_ok=True)
        for lg in LANGS:
            out_mono = mix_dir / f"a0_mono_{lg}.txt"
            with out_mono.open("w", encoding="utf-8", newline="\n") as fh:
                for doc_txt in a0_mono_by_lang[lg]:
                    assert TRANSLATE_TAG not in doc_txt
                    fh.write(doc_txt + "\n" + DOC_SEP + "\n")
        dirs_cov = 0
        # BOS/EOS compensation: separated pairs emit 1 extra BOS+EOS per pair (~2 tokens per pair per pass)
        align_budget = int(round(arm_tokens * alignment_pct / 100.0))
        a1_pass_toks = max(1, sum(int(r.get("token_count") or 1) for r in a1_records))
        per_pass_ov = len(a1_records) * 2
        bos_eos_comp = max(per_pass_ov, int(round(align_budget * (per_pass_ov / a1_pass_toks))))
    else:
        stxt = corpus_dir / "mixed" / "arm_A1_crossicpt.txt"
        sidx = idx_dir / "arm_A1_crossicpt.idx.jsonl"
        info = write_indexed_shard(a1_records, stxt, sidx, tokenizer=tokenizer)
        indexed_shards = [{"text_path": _portable_path(stxt), "index_path": _portable_path(sidx)}]
        dirs_cov = len(info["by_direction"])

    # Mandatory leakage audit (0 leaks, 0 quarantine!)
    audit_p = arm_dir / "leakage_audit.json"
    rep = run_full_audit(
        corpus_root=corpus_dir,
        probes_path=probes_path,
        unseen_path=unseen_path,
        exposures_path=(exposures_path if fact_enabled else None),
        out_report=audit_p,
        require_exposures_present=fact_enabled,
    )
    if not rep["passed"] or (fact_enabled and not rep["eligible_for_training"]):
        raise RuntimeError(f"Arm {code} failed leakage audit: {rep['failure_reasons']}")

    eff_tokens = int(arm_tokens) + bos_eos_comp
    cfg_copy = dict(base_cfg)
    cfg_copy["arch_config"] = arch_config
    # Single unified task `crossic_pt` populated across all 30/30 directions -> exact 1/30th quota per direction!
    cfg_copy["alignment_subquotas_ratio"] = {"crossic_pt": 100}

    manifest = compile_plan(
        cfg_copy,
        alignment_pct=alignment_pct,
        pilot_tokens=eff_tokens,
        pilot_seq=4096,
        indexed_shards=indexed_shards,
        fact_shards=fact_shards,
        fact_budget_pct=eff_fact_pct,
        fact_max_repeats=fact_max_repeats,
        leakage_audit_report=_portable_path(audit_p),
        seed=seed,
        paired_required=is_crossic,
        pilot_run={
            "code": code,
            "version": "crossic_pt_v1_zero_synth",
            "paired": is_crossic,
            "zero_synthetic_translation": True,
            "forbid_translate_tag": True,
            "rotate_directions": is_crossic,
            "directions_covered": dirs_cov,
            "n_bridge_records": len(a1_records),
            "bos_eos_compensation_tokens": bos_eos_comp,
            "nominal_content_tokens": int(arm_tokens),
            "effective_total_tokens": eff_tokens,
        },
    )
    mpath = arm_dir / "manifest.json"
    with mpath.open("w", encoding="utf-8", newline="\n") as mfh:
        mfh.write(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(
        f"[ARM {code} CrossIC-PT seed={seed}] dirs={dirs_cov} tokens={eff_tokens:,} "
        f"tasks={cfg_copy['alignment_subquotas_ratio']} audit=PASS -> {mpath}",
        flush=True,
    )
    return mpath


def pack_crossic_tarball(work_dir: Path, out_tar: Path) -> None:
    """Pack compact tarball deduping only `local_prose.txt` (keeps Arm A0's `comparable_mono_*.txt`!)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    lang_buckets = set(LANG_TO_BUCKET_DIR.values())
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        for p in sorted(work_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            parts = p.relative_to(work_dir).parts
            # Deduplicate ONLY local_prose.txt (symlinked from warmstart_corpus on remote Linux!)
            if (
                len(parts) >= 4
                and parts[0].startswith("arm_")
                and parts[1] == "corpus"
                and parts[2] in lang_buckets
                and p.name == "local_prose.txt"
            ):
                continue
            tf.add(p, arcname=rel)
    print(f"[PACK-CROSSIC] Compact bundle -> {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build zero-synthetic-translation CrossIC-PT mini-experiment (Arm A0 vs Arm A1).")
    ap.add_argument("--work_root", default="data/crossic_pt_mini_v1")
    ap.add_argument("--wiki_qid_jsonl", type=Path, default=DEFAULT_WIKI_QID_JSONL)
    ap.add_argument("--fresh_2026_root", type=Path, default=DEFAULT_FRESH_2026)
    ap.add_argument("--mb_per_lang", type=float, default=12.0)
    ap.add_argument("--per_dir_target", type=int, default=80)
    ap.add_argument("--chunk_tokens", type=int, default=320)
    ap.add_argument("--max_total_tokens", type=int, default=3600)
    ap.add_argument("--n_exposed", type=int, default=360)
    ap.add_argument("--n_unseen", type=int, default=60)
    ap.add_argument("--n_paraphrases", type=int, default=6)
    ap.add_argument("--arm_tokens", type=int, default=90_000_000)
    ap.add_argument("--alignment_pct", type=int, default=10)
    ap.add_argument("--fact_budget_pct", type=float, default=1.8, help="0 disables fact stream; >0 requires fact shards")
    ap.add_argument("--fact_max_repeats", type=int, default=0, help="per-record repeat cap; 0 = unlimited (not zero budget)")
    ap.add_argument("--arch_config", default="config_proxy_160m.json")
    ap.add_argument("--out_tar", default="data/crossic_pt_mini_v1.tar.gz")
    args = ap.parse_args()

    work = ROOT / args.work_root
    prose_dir = work / "warmstart_corpus"
    holdout_eval = work / "eval_v2"
    holdout_train = work / "holdout_train_v2"
    holdout_man = work / "holdout_manifests_v2"

    extract_local_prose(DEFAULT_CLEAN_ROOT, DEFAULT_6TIER_ROOT, prose_dir, mb_per_lang=args.mb_per_lang)

    from bpe_reference import BPEReference
    tok = BPEReference(ROOT / "vocab_10")

    docs = load_comparable_human_corpus(args.wiki_qid_jsonl, args.fresh_2026_root, max_mdn_docs=450, seed=42)
    a1_records, a0_mono_by_lang, cstats = build_balanced_30dir_crossicpt_records(
        docs,
        per_dir_target=args.per_dir_target,
        chunk_tokens=args.chunk_tokens,
        max_total_tokens=args.max_total_tokens,
        seed=42,
        tokenizer=tok,
    )
    (work / "crossic_stats.json").write_text(json.dumps(cstats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Identical 2-track holdout facts (360 exposed + 60 unseen, 6 paraphrases in src_lang ONLY)
    facts = generate_controlled_facts(
        n_exposed=args.n_exposed,
        n_unseen=args.n_unseen,
        seed=42,
        two_track=True,
        n_paraphrases=args.n_paraphrases,
    )
    unseen_frac = args.n_unseen / max(1, args.n_exposed + args.n_unseen)
    dev_r, test_r, unseen_r = assign_source(group_facts(facts), seed=42, unseen_frac=unseen_frac, dev_frac=0.50)
    hsum = write_splits(dev_r, test_r, unseen_r, holdout_eval, holdout_train, holdout_man, seed=42)
    print(f"[HOLDOUT] dev={hsum['dev_facts']} test={hsum['test_facts']} unseen={hsum['unseen_facts']}", flush=True)

    # Pure entity-alias dictionary (0 fact values, 0 <|translate|>) placed in Shared Warm-Start BEFORE fork
    write_entity_alias_bridge(dev_r + test_r, prose_dir / "mixed" / "entity_aliases_only.txt", seed=42, repeats=12)

    ws_audit = run_full_audit(
        corpus_root=prose_dir,
        probes_path=holdout_eval / "probes.jsonl",
        unseen_path=holdout_eval / "unseen.jsonl",
        exposures_path=holdout_man / "exposures.jsonl",
        out_report=work / "warmstart_leakage_audit.json",
        require_exposures_present=False,
    )
    if ws_audit["summary"]["confirmed_leaks"] != 0 or ws_audit["summary"]["quarantined_candidates"] != 0:
        raise RuntimeError(f"Warm-Start leaked holdout facts: {ws_audit['summary']}")
    print(f"[WARMSTART-AUDIT] PASS (0 leaks, 0 quarantine)", flush=True)

    exposures = [json.loads(ln) for ln in (holdout_man / "exposures.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b_crossicpt.json").read_text(encoding="utf-8"))

    for code in ("A0", "A1"):
        materialize_crossicpt_arm(
            code=code,
            seed=42,
            arm_dir=work / f"arm_{code}_seed42",
            base_prose_dir=prose_dir,
            exposures=exposures,
            a1_records=a1_records,
            a0_mono_by_lang=a0_mono_by_lang,
            arm_tokens=args.arm_tokens,
            probes_path=holdout_eval / "probes.jsonl",
            unseen_path=holdout_eval / "unseen.jsonl",
            exposures_path=holdout_man / "exposures.jsonl",
            base_cfg=base_cfg,
            arch_config=args.arch_config,
            fact_budget_pct=args.fact_budget_pct,
            fact_max_repeats=args.fact_max_repeats,
            alignment_pct=args.alignment_pct,
            tokenizer=tok,
        )

    if args.out_tar:
        pack_crossic_tarball(work, ROOT / args.out_tar if not Path(args.out_tar).is_absolute() else Path(args.out_tar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
