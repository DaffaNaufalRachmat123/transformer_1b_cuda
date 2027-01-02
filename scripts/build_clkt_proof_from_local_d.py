#!/usr/bin/env python3
"""build_clkt_proof_from_local_d.py — Build 100% local, zero-HF-download 6-lang CLKT proof bundle from Disk D:.

Reads real 6-language prose and parallel bridges already stored on D:\transformer_175b_data,
builds 360+60 holdout facts, materializes Arm A (unpaired) and Arm C (paired rotated 30-dir 5%),
passes strict `audit_crosslingual_leakage.py` on both arms, and packs a compact tarball ready
for instant upload to Vast.ai (zero streaming, zero HF delays/errors).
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
    make_record_id,
    stable_sha256,
)
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    render_pair,
    write_indexed_shard,
)
from audit_crosslingual_leakage import run_full_audit  # noqa: E402
from build_crosslingual_holdout import (  # noqa: E402
    LANG_TO_BUCKET_DIR,
    assign_source,
    generate_controlled_facts,
    group_facts,
    write_splits,
)
from compile_clkt_plan import _portable_path, compile_plan  # noqa: E402

DEFAULT_CLEAN_ROOT = Path(r"D:\transformer_175b_data\corpus_clean_pilot_98k")
DEFAULT_6TIER_MIXED = Path(r"D:\transformer_175b_data\corpus_6tier_balanced_98k\mixed")
DEFAULT_BRIDGES_DIR = Path(r"D:\transformer_175b_data\fresh_2026_corpus\bridges\mixed")


def _detect_lang(s: str) -> str:
    ja_k = sum(1 for c in s if "\u3040" <= c <= "\u30ff")
    ko = sum(1 for c in s if "\uac00" <= c <= "\ud7af")
    ar = sum(1 for c in s if "\u0600" <= c <= "\u06ff")
    han = sum(1 for c in s if "\u4e00" <= c <= "\u9fff")
    if ja_k >= 2:
        return "ja"
    if ko >= 2:
        return "ko"
    if ar >= 2:
        return "ar"
    if han >= 2:
        return "zh"
    low = " " + s.lower() + " "
    if any(w in low for w in (" yang ", " dan ", " pada ", " dengan ", " tidak ", " untuk ", " adalah ")):
        return "id"
    return "en"


def extract_local_prose(clean_root: Path, out_dir: Path, mb_per_lang: float = 6.0) -> dict[str, int]:
    """Slice clean documents from D:\\transformer_175b_data\\corpus_clean_pilot_98k up to mb_per_lang."""
    stats: dict[str, int] = {}
    target_bytes = int(mb_per_lang * 1024 * 1024)
    for lg in LANGS:
        bname = LANG_TO_BUCKET_DIR[lg]
        src = clean_root / bname / f"{bname}_clean_pilot.txt"
        if not src.is_file():
            raise FileNotFoundError(f"Missing local prose file: {src}")
        dst_dir = out_dir / bname
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "local_prose.txt"

        written = 0
        docs = 0
        buf: list[str] = []
        with src.open("r", encoding="utf-8", errors="replace") as rf, dst.open("w", encoding="utf-8", newline="\n") as wf:
            for line in rf:
                if DOC_SEP in line:
                    doc = "".join(buf).strip()
                    buf.clear()
                    if len(doc) >= 120:
                        if not doc.startswith("<|lang_"):
                            doc = f"{CANONICAL_LANG_TAGS[lg]}\n{doc}"
                        out_s = doc + "\n" + DOC_SEP + "\n"
                        wf.write(out_s)
                        written += len(out_s.encode("utf-8"))
                        docs += 1
                        if written >= target_bytes:
                            break
                else:
                    buf.append(line)
            if written < target_bytes and buf:
                doc = "".join(buf).strip()
                if len(doc) >= 120:
                    if not doc.startswith("<|lang_"):
                        doc = f"{CANONICAL_LANG_TAGS[lg]}\n{doc}"
                    out_s = doc + "\n" + DOC_SEP + "\n"
                    wf.write(out_s)
                    written += len(out_s.encode("utf-8"))
                    docs += 1
        stats[lg] = written
        print(f"[LOCAL-PROSE] {lg}: {written/1e6:.2f} MB ({docs} docs) <- {src.name}", flush=True)
    return stats


def load_local_30dir_pairs(
    bridges_dir: Path,
    sixtier_mixed: Path,
    clean_mixed: Path,
    per_dir_cap: int = 80,
    seed: int = 42,
) -> list[tuple[str, str, str, str, str, str]]:
    """Collect balanced real parallel pairs across ALL 30 directions from Disk D: + repo 30-dir fixture.

    Returns list of `(group_id, task, src_lang, tgt_lang, src_text, tgt_text)`.
    """
    by_dir: dict[tuple[str, str], list[tuple[str, str, str, str, str, str]]] = defaultdict(list)

    # 1. 6-way Wikipedia QID comparable articles (covers ALL 30 directions!)
    wq = bridges_dir / "wiki_qid_comparable_6lang.txt"
    if wq.is_file():
        raw = wq.read_text(encoding="utf-8", errors="replace")
        for idx, doc in enumerate(raw.split(DOC_SEP)):
            doc = doc.strip()
            if not doc:
                continue
            segs = re.split(r"<\|translate\|>", doc)
            texts: dict[str, str] = {}
            for seg in segs:
                m = re.match(r"\s*<\|lang_(\w+)\|>\s*(.*)", seg.strip(), flags=re.S)
                if m and m.group(1) in LANGS:
                    t = m.group(2).strip()[:1200]
                    if len(t) >= 40:
                        texts[m.group(1)] = t
            if len(texts) >= 2:
                gid = f"local_wiki_qid:{idx:04d}"
                for sl in texts:
                    for tl in texts:
                        if sl != tl:
                            by_dir[(sl, tl)].append((gid, "wiki_comparable", sl, tl, texts[sl], texts[tl]))

    # 2. Repo 6-way parallel fixture (guarantees all 30 directions even for sparse non-EN pairs)
    fx = ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl"
    if fx.is_file():
        for ln in fx.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            texts = obj.get("texts") or {}
            gid = obj.get("group_id", "fx")
            task = obj.get("task", "parallel")
            for sl in texts:
                for tl in texts:
                    if sl != tl and sl in LANGS and tl in LANGS:
                        by_dir[(sl, tl)].append((gid, task, sl, tl, texts[sl], texts[tl]))

    # 3. Local 6-tier parallel files (real ar/id/ja/ko/zh/en pairs + bidirectional reverse!)
    if sixtier_mixed.is_dir():
        pidx = 0
        for fp in sorted(sixtier_mixed.glob("mixed_parallel_*.txt")):
            txt = fp.read_text(encoding="utf-8", errors="replace")
            for blk in re.split(r"\n\s*\n|<\|endoftext\|>", txt):
                m = re.search(r"<\|translate\|><\|lang_(\w+)\|>", blk)
                if not m:
                    continue
                tl = m.group(1)
                if tl not in LANGS:
                    continue
                s_txt = re.sub(r"^<\|lang_\w+\|>\s*", "", blk[: m.start()].strip()).strip()[:900]
                t_txt = blk[m.end() :].strip()[:900]
                if len(s_txt) < 20 or len(t_txt) < 20:
                    continue
                sl = _detect_lang(s_txt)
                if sl == tl:
                    continue
                gid = f"local_6tier:{pidx:06d}"
                pidx += 1
                by_dir[(sl, tl)].append((gid, "parallel", sl, tl, s_txt, t_txt))
                by_dir[(tl, sl)].append((gid + ":rev", "parallel", tl, sl, t_txt, s_txt))

    # 4. Local mixed_clean_pilot.txt (real en/id/ko pairs + reverse, capped read to first 6MB for speed)
    if clean_mixed.is_file():
        with clean_mixed.open("r", encoding="utf-8", errors="replace") as fh:
            chunk = fh.read(6_000_000)
        pidx = 0
        for blk in re.split(r"\n\s*\n|<\|endoftext\|>", chunk):
            m = re.search(r"<\|translate\|><\|lang_(\w+)\|>", blk)
            if not m:
                continue
            tl = m.group(1)
            if tl not in LANGS:
                continue
            s_txt = re.sub(r"^<\|lang_\w+\|>\s*", "", blk[: m.start()].strip()).strip()[:900]
            t_txt = blk[m.end() :].strip()[:900]
            if len(s_txt) < 20 or len(t_txt) < 20:
                continue
            sl = _detect_lang(s_txt)
            if sl == tl:
                continue
            gid = f"local_clean:{pidx:06d}"
            pidx += 1
            by_dir[(sl, tl)].append((gid, "parallel", sl, tl, s_txt, t_txt))
            by_dir[(tl, sl)].append((gid + ":rev", "parallel", tl, sl, t_txt, s_txt))

    # 5. Balance across all 30 directions deterministically
    rng = random.Random(seed)
    selected: list[tuple[str, str, str, str, str, str]] = []
    missing = []
    for d in ALL_30_DIRECTIONS:
        pool = by_dir.get(d, [])
        if not pool:
            missing.append(d)
            continue
        rng.shuffle(pool)
        selected.extend(pool[:per_dir_cap])
    if missing:
        raise RuntimeError(f"Missing bridge directions: {missing}")

    rng.shuffle(selected)
    print(
        f"[LOCAL-BRIDGES] 30/30 directions covered, total selected pairs={len(selected)} "
        f"(min_per_dir={min(len(by_dir[d]) for d in ALL_30_DIRECTIONS)}, cap={per_dir_cap})",
        flush=True,
    )
    return selected


def materialize_arm(
    code: str,
    seed: int,
    arm_dir: Path,
    base_prose_dir: Path,
    exposures: list[dict[str, Any]],
    pairs: list[tuple[str, str, str, str, str, str]],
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

    # Stream 2: copy prose for local audit (we strip duplicates when tarring and symlink on Linux!)
    for lg in LANGS:
        bname = LANG_TO_BUCKET_DIR[lg]
        dst_b = corpus_dir / bname
        dst_b.mkdir(parents=True, exist_ok=True)
        for src_f in (base_prose_dir / bname).glob("*.txt"):
            shutil.copy2(src_f, dst_b / src_f.name)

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
    fact_enabled = eff_fact_pct > 0
    if tokenizer is None:
        raise ValueError("exact BPE tokenizer required for local CLKT proof arm materialization")
    if fact_enabled:
        for req_p in (exposures_path, probes_path, unseen_path):
            if req_p is None or not req_p.is_file() or req_p.stat().st_size == 0:
                raise ValueError(f"missing required CLKT input: {req_p}")

    # Stream 1: Locked identical source_only fact shards across Arm A & Arm C
    fact_shards = []
    if fact_enabled:
        by_lang_exp: dict[str, list[dict[str, Any]]] = {lg: [] for lg in LANGS}
        for e in exposures:
            by_lang_exp[e["src_lang"]].append(e)
        for lg in LANGS:
            frecs = []
            for e in by_lang_exp[lg]:
                stmt = str(e["statement"])
                chash = stable_sha256(stmt)
                frecs.append({
                    "record_id": make_record_id(e["group_id"], "source_only", lg, None, chash, variant="fact:0"),
                    "group_id": e["group_id"],
                    "fact_id": e["fact_id"],
                    "source_id": e["source_id"],
                    "domain": e.get("domain", "general"),
                    "task": "source_only",
                    "split": "train",
                    "src_lang": lg,
                    "tgt_lang": "",
                    "target_byte_offset": 0,
                    "text": stmt,
                })
            ftxt = corpus_dir / "facts" / LANG_TO_BUCKET_DIR[lg] / "source.txt"
            fidx = idx_dir / f"fact_shard_{lg}.idx.jsonl"
            write_indexed_shard(frecs, ftxt, fidx, tokenizer=tokenizer)
            fact_shards.append({"text_path": _portable_path(ftxt), "index_path": _portable_path(fidx)})

    # Stream 3: Arm A (unpaired) vs Arm C (paired rotated 30-dir)
    paired = (code != "A")
    indexed_shards = []
    bos_eos_comp = 0
    if not paired:
        out_txt = corpus_dir / "mixed" / "arm_A_unpaired_docs.txt"
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        per_pass_par = 0
        per_pass_ov = 0
        with out_txt.open("w", encoding="utf-8", newline="\n") as fh:
            for gid, task, sl, tl, s_raw, t_raw in pairs:
                s_txt = f"{CANONICAL_LANG_TAGS[sl]}\n{s_raw}"
                t_txt = f"{CANONICAL_LANG_TAGS[tl]}\n{t_raw}"
                fh.write(s_txt + "\n" + DOC_SEP + "\n")
                fh.write(t_txt + "\n" + DOC_SEP + "\n")
                paired_txt, _ = render_pair(sl, tl, s_raw, t_raw, task=task)
                np_u = len(tokenizer.encode(s_txt, True, True)) + len(tokenizer.encode(t_txt, True, True))
                np_p = len(tokenizer.encode(paired_txt, True, True))
                per_pass_par += np_p
                per_pass_ov += max(0, np_u - np_p)
        align_budget = int(round(arm_tokens * alignment_pct / 100.0))
        bos_eos_comp = max(per_pass_ov, int(round(align_budget * (per_pass_ov / max(1, per_pass_par)))))
        dirs_cov = 0
    else:
        recs = []
        for idx, (gid, task, sl, tl, s_raw, t_raw) in enumerate(pairs):
            rendered, tgt_off = render_pair(sl, tl, s_raw, t_raw, task=task)
            chash = stable_sha256(rendered)
            recs.append({
                "record_id": make_record_id(gid, task, sl, tl, chash, variant=f"{code}:{idx}"),
                "group_id": gid,
                "source_id": f"local_bridge:{gid}",
                "domain": "general",
                "task": task,
                "split": "train",
                "src_lang": sl,
                "tgt_lang": tl,
                "target_byte_offset": tgt_off,
                "text": rendered,
            })
        stxt = corpus_dir / "mixed" / f"arm_{code}_pairs.txt"
        sidx = idx_dir / f"arm_{code}_pairs.idx.jsonl"
        info = write_indexed_shard(recs, stxt, sidx, tokenizer=tokenizer)
        indexed_shards = [{"text_path": _portable_path(stxt), "index_path": _portable_path(sidx)}]
        dirs_cov = len(info["by_direction"])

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
        paired_required=paired,
        pilot_run={
            "code": code,
            "paired": paired,
            "rotate_directions": paired,
            "directions_covered": dirs_cov,
            "n_bridge_records": len(pairs),
            "bos_eos_compensation_tokens": bos_eos_comp,
            "nominal_content_tokens": int(arm_tokens),
            "effective_total_tokens": eff_tokens,
        },
    )
    mpath = arm_dir / "manifest.json"
    with mpath.open("w", encoding="utf-8", newline="\n") as mfh:
        mfh.write(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"[ARM {code} seed={seed}] dirs={dirs_cov} tokens={eff_tokens:,} audit=PASS -> {mpath}", flush=True)
    return mpath


def pack_dedup_tarball(work_dir: Path, out_tar: Path) -> None:
    """Pack data/clkt_proof_150 excluding duplicate arm_*/corpus/<lang>/local_prose.txt (symlinked on Linux)."""
    out_tar.parent.mkdir(parents=True, exist_ok=True)
    lang_buckets = set(LANG_TO_BUCKET_DIR.values())
    with tarfile.open(out_tar, "w:gz", compresslevel=6) as tf:
        for p in sorted(work_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            parts = p.relative_to(work_dir).parts
            # Skip duplicate prose copies inside arm_*/corpus/<lang>/local_prose.txt (re-symlinked in 0.1s on GPU!)
            if len(parts) >= 4 and parts[0].startswith("arm_") and parts[1] == "corpus" and parts[2] in lang_buckets:
                continue
            tf.add(p, arcname=rel)
    print(f"[PACK] Compact local data bundle -> {out_tar} ({out_tar.stat().st_size / 1e6:.2f} MB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work_root", default="data/clkt_proof_150")
    ap.add_argument("--mb_per_lang", type=float, default=6.0)
    ap.add_argument("--per_dir_cap", type=int, default=80)
    ap.add_argument("--n_exposed", type=int, default=360)
    ap.add_argument("--n_unseen", type=int, default=60)
    ap.add_argument("--arm_tokens", type=int, default=45_000_000)
    ap.add_argument("--fact_budget_pct", type=float, default=0.8, help="0 disables fact stream; default 0.8 fits 360 facts x 48 repeats @ 45M tokens")
    ap.add_argument("--fact_max_repeats", type=int, default=48)
    ap.add_argument("--out_tar", default="")
    args = ap.parse_args()

    work = ROOT / args.work_root
    prose_dir = work / "warmstart_corpus"
    holdout_eval = work / "eval_600"
    holdout_train = work / "holdout_train_600"
    holdout_man = work / "holdout_manifests_600"

    extract_local_prose(DEFAULT_CLEAN_ROOT, prose_dir, mb_per_lang=args.mb_per_lang)
    pairs = load_local_30dir_pairs(
        DEFAULT_BRIDGES_DIR,
        DEFAULT_6TIER_MIXED,
        DEFAULT_CLEAN_ROOT / "mixed" / "mixed_clean_pilot.txt",
        per_dir_cap=args.per_dir_cap,
        seed=42,
    )

    facts = generate_controlled_facts(n_exposed=args.n_exposed, n_unseen=args.n_unseen, seed=42)
    unseen_frac = args.n_unseen / max(1, args.n_exposed + args.n_unseen)
    dev_r, test_r, unseen_r = assign_source(group_facts(facts), seed=42, unseen_frac=unseen_frac, dev_frac=0.50)
    hsum = write_splits(dev_r, test_r, unseen_r, holdout_eval, holdout_train, holdout_man, seed=42)
    print(f"[HOLDOUT] dev={hsum['dev_facts']} test={hsum['test_facts']} unseen={hsum['unseen_facts']}", flush=True)

    exposures = [json.loads(ln) for ln in (holdout_man / "exposures.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))

    from bpe_reference import BPEReference
    tok = BPEReference(ROOT / "vocab_10")

    for code in ("A", "C"):
        materialize_arm(
            code=code,
            seed=42,
            arm_dir=work / f"arm_{code}_seed42",
            base_prose_dir=prose_dir,
            exposures=exposures,
            pairs=pairs,
            arm_tokens=args.arm_tokens,
            probes_path=holdout_eval / "probes.jsonl",
            unseen_path=holdout_eval / "unseen.jsonl",
            exposures_path=holdout_man / "exposures.jsonl",
            base_cfg=base_cfg,
            arch_config="config_proxy_120m.json",
            fact_budget_pct=args.fact_budget_pct,
            fact_max_repeats=args.fact_max_repeats,
            alignment_pct=5,
            tokenizer=tok,
        )

    if args.out_tar:
        pack_dedup_tarball(work, Path(args.out_tar))
    return 0


if __name__ == "__main__":
    sys.exit(main())
