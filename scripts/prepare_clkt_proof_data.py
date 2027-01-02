#!/usr/bin/env python3
"""prepare_clkt_proof_data.py — Fast, real 6-language data & 30-direction bridge builder for $1.50 CLKT proof.

Downloads real non-gated 6-language prose (Wikipedia EN/JA/ID/KO/ZH/AR) and real
multi-parallel 6-language bridges (FLORES-200 / Wikimedia QID comparable / Tatoeba)
directly on the GPU server, generates controlled 600+120 closed-book holdout facts,
materializes decoupled 3-stream Arm A (unpaired) and Arm C (paired rotated 30-dir),
and passes strict `audit_crosslingual_leakage.py` on both arms before training starts.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import sys
import urllib.request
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
    choose_edge,
    render_pair,
    valid_edges,
    write_indexed_shard,
)
from audit_crosslingual_leakage import run_full_audit  # noqa: E402
from build_crosslingual_holdout import (  # noqa: E402
    LANG_TO_BUCKET_DIR,
    assign_source,
    generate_controlled_facts,
    generate_general_filler_corpus,
    group_facts,
    write_splits,
)
from compile_clkt_plan import _portable_path, compile_plan  # noqa: E402

FLORES_CODE = {
    "en": "eng_Latn",
    "ja": "jpn_Jpan",
    "id": "ind_Latn",
    "ko": "kor_Hang",
    "zh": "zho_Hans",
    "ar": "arb_Arab",
}
WIKI_CONFIG = {
    "en": "20231101.en",
    "ja": "20231101.ja",
    "id": "20231101.id",
    "ko": "20231101.ko",
    "zh": "20231101.zh",
    "ar": "20231101.ar",
}


def download_wiki_prose(out_dir: Path, mb_per_lang: float = 25.0) -> dict[str, int]:
    """Stream real Wikimedia Wikipedia articles for all 6 languages (fallback to HF datasets or wiki REST)."""
    stats: dict[str, int] = {}
    target_bytes = int(mb_per_lang * 1024 * 1024)
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        load_dataset = None

    for lg in LANGS:
        bdir = out_dir / LANG_TO_BUCKET_DIR[lg]
        bdir.mkdir(parents=True, exist_ok=True)
        out_f = bdir / "wiki_general.txt"
        if out_f.is_file() and out_f.stat().st_size >= int(target_bytes * 0.8):
            stats[lg] = out_f.stat().st_size
            print(f"[DATA] Reusing cached {out_f} ({stats[lg]/1e6:.1f} MB)", flush=True)
            continue

        written = 0
        docs = 0
        if load_dataset is not None:
            try:
                print(f"[DATA] Streaming wikimedia/wikipedia ({WIKI_CONFIG[lg]}) up to {mb_per_lang:.0f} MB...", flush=True)
                ds = load_dataset("wikimedia/wikipedia", WIKI_CONFIG[lg], split="train", streaming=True)
                with out_f.open("w", encoding="utf-8", newline="\n") as fh:
                    for row in ds:
                        txt = (row.get("text") or "").strip()
                        title = (row.get("title") or "").strip()
                        if len(txt) < 200:
                            continue
                        doc = f"{CANONICAL_LANG_TAGS[lg]}\n{title}\n{txt}".replace(DOC_SEP, "")
                        fh.write(doc + "\n" + DOC_SEP + "\n")
                        written += len(doc.encode("utf-8"))
                        docs += 1
                        if written >= target_bytes:
                            break
            except Exception as e:
                print(f"[DATA] WARN: HF wikipedia stream failed for {lg}: {e}", flush=True)

        if written < 100_000:
            # Fallback: fetch live Wikipedia random summaries via Wikimedia REST API + benign filler
            print(f"[DATA] Using Wikimedia REST fallback for {lg}...", flush=True)
            ua = {"User-Agent": "transformer-1b-cuda-clkt-proof/1.0"}
            with out_f.open("w", encoding="utf-8", newline="\n") as fh:
                for _ in range(120):
                    try:
                        req = urllib.request.Request(
                            f"https://{lg}.wikipedia.org/api/rest_v1/page/random/summary", headers=ua
                        )
                        with urllib.request.urlopen(req, timeout=10) as resp:
                            obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                        ext = (obj.get("extract") or "").strip()
                        ttl = (obj.get("title") or "").strip()
                        if len(ext) >= 80:
                            doc = f"{CANONICAL_LANG_TAGS[lg]}\n{ttl}\n{ext}".replace(DOC_SEP, "")
                            fh.write(doc + "\n" + DOC_SEP + "\n")
                            written += len(doc.encode("utf-8"))
                            docs += 1
                    except Exception:
                        break
            if written < 100_000:
                generate_general_filler_corpus(out_dir, seed=42, docs_per_lang=200, use_bucket_names=True)
                written = (bdir / "general_filler.txt").stat().st_size
        stats[lg] = written
        print(f"[DATA] {lg}: {written/1e6:.2f} MB ({docs} docs)", flush=True)
    return stats


def download_multiparallel_groups(cache_jsonl: Path, max_groups: int = 2000) -> list[dict[str, Any]]:
    """Fetch genuine 6-language multi-parallel sentences (FLORES-200 / NLLB / fallback Wikimedia QID + fixture)."""
    if cache_jsonl.is_file() and cache_jsonl.stat().st_size > 10_000:
        rows = [json.loads(ln) for ln in cache_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(rows) >= 100:
            print(f"[BRIDGE] Reusing {len(rows)} cached 6-lang parallel groups from {cache_jsonl}", flush=True)
            return rows

    groups: list[dict[str, Any]] = []
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        load_dataset = None

    # Primary source: openlanguagedata/flores_plus or Muennighoff/flores200 (multi-way aligned across all 6 langs!)
    if load_dataset is not None:
        for ds_name, split_name in (
            ("Muennighoff/flores200", "devtest"),
            ("Muennighoff/flores200", "dev"),
            ("facebook/flores", "devtest"),
        ):
            try:
                print(f"[BRIDGE] Trying multi-parallel source {ds_name} ({split_name})...", flush=True)
                per_lang: dict[str, list[str]] = {}
                ok_all = True
                for lg in LANGS:
                    sub = load_dataset(ds_name, FLORES_CODE[lg], split=split_name)
                    col = "sentence" if "sentence" in sub.column_names else "text"
                    per_lang[lg] = [str(x[col]).strip() for x in sub]
                    if not per_lang[lg]:
                        ok_all = False
                        break
                if ok_all:
                    n = min(max_groups, min(len(v) for v in per_lang.values()))
                    for i in range(n):
                        texts = {lg: per_lang[lg][i] for lg in LANGS}
                        if all(len(t) >= 15 for t in texts.values()):
                            groups.append({
                                "group_id": f"flores:{split_name}:{i:05d}",
                                "domain": "general",
                                "task": "parallel",
                                "texts": texts,
                            })
                    print(f"[BRIDGE] Loaded {len(groups)} 6-way parallel groups from {ds_name}/{split_name}", flush=True)
                    if len(groups) >= 500:
                        break
            except Exception as e:
                print(f"[BRIDGE] WARN: {ds_name}/{split_name} unavailable ({e})", flush=True)

    # Secondary source: OPUS Tatoeba / Wikimedia QID comparable pairs if < 500 groups
    if len(groups) < 500:
        print("[BRIDGE] Augmenting with live Wikimedia QID 6-language comparable articles...", flush=True)
        try:
            import build_crosslingual_bridges_6lang as bcb  # noqa: E402
            ua = {"User-Agent": bcb.USER_AGENT}
            for topic in bcb.DEFAULT_SEED_TOPICS:
                try:
                    q_url = (
                        "https://en.wikipedia.org/w/api.php?action=query&prop=langlinks|pageprops"
                        "&lllimit=500&format=json&titles=" + urllib.request.quote(topic)
                    )
                    data = json.loads(urllib.request.urlopen(urllib.request.Request(q_url, headers=ua), timeout=15).read())
                    pages = data.get("query", {}).get("pages", {})
                    for pg in pages.values():
                        qid = (pg.get("pageprops") or {}).get("wikibase_item", "")
                        ll = {x["lang"]: x["*"] for x in pg.get("langlinks", [])}
                        ll["en"] = pg.get("title", topic)
                        if not qid or not all(lg in ll for lg in LANGS):
                            continue
                        texts = {}
                        for lg in LANGS:
                            su = f"https://{lg}.wikipedia.org/api/rest_v1/page/summary/{urllib.request.quote(ll[lg])}"
                            so = json.loads(urllib.request.urlopen(urllib.request.Request(su, headers=ua), timeout=10).read())
                            ext = (so.get("extract") or "").strip()
                            if len(ext) >= 60:
                                texts[lg] = ext
                        if len(texts) == 6:
                            groups.append({
                                "group_id": f"wiki:{qid}",
                                "domain": "science",
                                "task": "wiki_comparable",
                                "texts": texts,
                            })
                except Exception:
                    continue
        except Exception as e:
            print(f"[BRIDGE] WARN: wiki QID fallback skipped: {e}", flush=True)

    # Always include clean fixture groups as minimum baseline if online sources were unreachable
    if len(groups) < 20:
        fx = ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl"
        groups.extend(json.loads(ln) for ln in fx.read_text(encoding="utf-8").splitlines() if ln.strip())

    cache_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with cache_jsonl.open("w", encoding="utf-8", newline="\n") as fh:
        for g in groups:
            fh.write(json.dumps(g, ensure_ascii=False, sort_keys=True) + "\n")
    print(f"[BRIDGE] Saved {len(groups)} total 6-lang bridge groups -> {cache_jsonl}", flush=True)
    return groups


def _materialize_arm(
    code: str,
    seed: int,
    arm_dir: Path,
    base_prose_dir: Path,
    exposures: list[dict[str, Any]],
    bridge_groups: list[dict[str, Any]],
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
    """Materialize Arm A (unpaired) or Arm C (paired rotated 30-dir) sharing identical prose & facts."""
    corpus_dir = arm_dir / "corpus"
    idx_dir = arm_dir / "indexes"
    if corpus_dir.exists():
        shutil.rmtree(corpus_dir)
    if idx_dir.exists():
        shutil.rmtree(idx_dir)
    corpus_dir.mkdir(parents=True, exist_ok=True)
    idx_dir.mkdir(parents=True, exist_ok=True)

    # Stream 2: Symlink/copy identical real 6-language Wikipedia prose filler (zero duplication on disk!)
    for lg in LANGS:
        bname = LANG_TO_BUCKET_DIR[lg]
        dst_b = corpus_dir / bname
        dst_b.mkdir(parents=True, exist_ok=True)
        for src_f in (base_prose_dir / bname).glob("*.txt"):
            dst_f = dst_b / src_f.name
            try:
                dst_f.symlink_to(src_f.resolve())
            except OSError:
                shutil.copy2(src_f, dst_f)

    # Stream 1: Locked indexed source_only fact shards (IDENTICAL across Arm A and Arm C!)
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
        raise ValueError("exact BPE tokenizer required for CLKT proof arm materialization")
    if fact_enabled:
        for req_p in (exposures_path, probes_path, unseen_path):
            if req_p is None or not req_p.is_file() or req_p.stat().st_size == 0:
                raise ValueError(f"missing required CLKT input: {req_p}")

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

    # Stream 3: Select balanced 30-direction edges deterministically from `seed`
    rng = random.Random(seed)
    exposures_per_group = 3
    target = {e: max(1, (len(bridge_groups) * exposures_per_group) // 30 + 2) for e in ALL_30_DIRECTIONS}
    delivered: dict[tuple[str, str], int] = {}
    g_counts: dict[str, int] = {}
    selected: list[tuple[dict[str, Any], str, str]] = []
    for _ in range(exposures_per_group):
        order = list(bridge_groups)
        rng.shuffle(order)
        for grp in order:
            texts = grp["texts"]
            task = grp.get("task", "parallel")
            all_e = [(a, b) for a in texts for b in texts if a != b]
            ve = valid_edges(texts, task, validated_pairs=all_e if task == "parallel" else None)
            edge = choose_edge(texts, ve, target, delivered, rng,
                               group_id=grp["group_id"], group_counts=g_counts, max_group_repeats=exposures_per_group)
            if edge is not None:
                delivered[edge] = delivered.get(edge, 0) + 1
                g_counts[grp["group_id"]] = g_counts.get(grp["group_id"], 0) + 1
                selected.append((grp, edge[0], edge[1]))

    paired = (code != "A")
    indexed_shards = []
    bos_eos_comp = 0
    if not paired:
        # Arm A: split every pair into 2 independent monolingual documents + proportional BOS/END compensation
        out_txt = corpus_dir / "mixed" / "arm_A_unpaired_docs.txt"
        out_txt.parent.mkdir(parents=True, exist_ok=True)
        per_pass_par = 0
        per_pass_ov = 0
        with out_txt.open("w", encoding="utf-8", newline="\n") as fh:
            for grp, sl, tl in selected:
                s_txt = f"{CANONICAL_LANG_TAGS[sl]}\n{grp['texts'][sl]}"
                t_txt = f"{CANONICAL_LANG_TAGS[tl]}\n{grp['texts'][tl]}"
                fh.write(s_txt + "\n" + DOC_SEP + "\n")
                fh.write(t_txt + "\n" + DOC_SEP + "\n")
                paired_txt, _ = render_pair(sl, tl, grp["texts"][sl], grp["texts"][tl], task=grp.get("task", "parallel"))
                np_u = len(tokenizer.encode(s_txt, True, True)) + len(tokenizer.encode(t_txt, True, True))
                np_p = len(tokenizer.encode(paired_txt, True, True))
                per_pass_par += np_p
                per_pass_ov += max(0, np_u - np_p)
        align_budget = int(round(arm_tokens * alignment_pct / 100.0))
        bos_eos_comp = max(per_pass_ov, int(round(align_budget * (per_pass_ov / max(1, per_pass_par)))))
        dirs_cov = 0
    else:
        recs = []
        for idx, (grp, sl, tl) in enumerate(selected):
            task = grp.get("task", "parallel")
            rendered, tgt_off = render_pair(sl, tl, grp["texts"][sl], grp["texts"][tl], task=task)
            chash = stable_sha256(rendered)
            recs.append({
                "record_id": make_record_id(grp["group_id"], task, sl, tl, chash, variant=f"{code}:{idx}"),
                "group_id": grp["group_id"],
                "source_id": f"bridge:{grp['group_id']}",
                "domain": grp.get("domain", "general"),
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

    # Mandatory leakage audit per arm!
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
            "n_bridge_records": len(selected),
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare real 6-lang prose, 30-dir bridges & 600+120 facts for $1.50 CLKT proof")
    ap.add_argument("--work_root", default="data/clkt_proof_150")
    ap.add_argument("--mb_per_lang", type=float, default=20.0)
    ap.add_argument("--n_exposed", type=int, default=600)
    ap.add_argument("--n_unseen", type=int, default=120)
    ap.add_argument("--arm_tokens", type=int, default=40_000_000)
    ap.add_argument("--seeds", default="42,43")
    ap.add_argument("--alignment_pct", type=int, default=5)
    ap.add_argument("--fact_budget_pct", type=float, default=0.5, help="0 disables fact stream; default 0.5 fits 600 facts x 16 repeats @ 40M tokens")
    ap.add_argument("--fact_max_repeats", type=int, default=16)
    ap.add_argument("--arch_config", default="config_proxy_120m.json")
    args = ap.parse_args()

    work = Path(args.work_root)
    if not work.is_absolute():
        work = ROOT / work
    prose_dir = work / "warmstart_corpus"
    holdout_eval = work / "eval_600"
    holdout_train = work / "holdout_train_600"
    holdout_man = work / "holdout_manifests_600"
    bridges_cache = work / "bridges_30dir.jsonl"

    download_wiki_prose(prose_dir, mb_per_lang=args.mb_per_lang)
    bridge_groups = download_multiparallel_groups(bridges_cache)

    # Generate stratified 600 exposed + 120 unseen benchmark (300 dev + 300 test + 120 unseen)
    facts = generate_controlled_facts(n_exposed=args.n_exposed, n_unseen=args.n_unseen, seed=42)
    unseen_frac = args.n_unseen / max(1, args.n_exposed + args.n_unseen)
    dev_r, test_r, unseen_r = assign_source(group_facts(facts), seed=42, unseen_frac=unseen_frac, dev_frac=0.50)
    hsum = write_splits(dev_r, test_r, unseen_r, holdout_eval, holdout_train, holdout_man, seed=42)
    print(f"[HOLDOUT] dev={hsum['dev_facts']} test={hsum['test_facts']} unseen={hsum['unseen_facts']} dirs={hsum['directions_possible_by_split']}", flush=True)

    exposures = [json.loads(ln) for ln in (holdout_man / "exposures.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    base_cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))

    from bpe_reference import BPEReference
    tok = BPEReference(ROOT / "vocab_10")

    seeds = [int(x.strip()) for x in args.seeds.split(",") if x.strip()]
    for seed in seeds:
        for code in ("A", "C"):
            _materialize_arm(
                code=code,
                seed=seed,
                arm_dir=work / f"arm_{code}_seed{seed}",
                base_prose_dir=prose_dir,
                exposures=exposures,
                bridge_groups=bridge_groups,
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
    print(f"[DONE] All $1.50 CLKT proof data prepared under {_portable_path(work)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
