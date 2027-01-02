#!/usr/bin/env python3
"""test_clkt_contract.py — End-to-end contract & integration tests for PLAN_03_CLKT.md.

Covers:
  - Strict grader & cache key versioning (sf-013 founding_year, negation, contradiction, Arabic digits,
    category templates, prompt-leak invalidation on actual rendered prompts, unresolved prose).
  - Compiler & stream feasibility (check_capacity, fact_lengths, 12 reproducible A–D manifests across
    seeds 42–44, LF vs CRLF canonicalization, Arm A nominal fact target isolation, byte/ID/missing
    mutations rejected before launch, CrossIC-PT SWA 2,048 bound & trailing-chunk refusal).
  - Teacher-forced MC scoring contract (compiled tools/infer.cpp parity at prefixes 2,047/2,048/2,049
    with multi-token suffixes & reversed candidate order, malformed candidate set rejection, -1e9
    sentinel & omitted-language completeness failures, raw NLL vs candidate-normalized prob separation).
  - Metrics & selection-bias audit (100-fact 60/18/12/+7 example: conditional 30%, combined 20%,
    unconditional 25%, zero-known undefined, A/C shared-known intersection + entity-group bootstrap).
  - Shell `run_required` exit-code propagation (0–4 under `tee`) & `stage_already_done` stale/deleted
    gate rejection.
"""

from __future__ import annotations

import json
import math
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import DOC_SEP, LANGS, file_sha256  # noqa: E402
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    render_crossic_pt_chunks,
    render_pair,
    write_indexed_shard,
)
from bpe_reference import BPEReference  # noqa: E402
import compile_clkt_plan as ccp  # noqa: E402
from compile_clkt_plan import check_capacity, compile_plan  # noqa: E402
import eval_crosslingual_transfer as ect  # noqa: E402
from eval_crosslingual_transfer import (  # noqa: E402
    check_eval_completeness,
    classify_eval_gate,
    compare_on_shared_known,
    compute_eval_cache_key,
    grade_prediction,
    run_mc_scoring,
    summarize_mc_scores,
    transfer_matrix,
)
import run_clkt_pilot as rcp  # noqa: E402
import train_pipeline as tp  # noqa: E402


def _write_tiny_safetensors(path: Path, cfg: dict, seed: int = 123) -> None:
    rng = random.Random(seed)
    V = cfg["vocab_size"]
    D = cfg["d_model"]
    L = cfg["n_layers"]
    KVD = cfg["n_kv_heads"] * cfg["d_head"]
    FFN = cfg["ffn_dim"]
    DH = cfg["d_head"]
    tensors: list[tuple[str, list[int], bytes]] = []

    def add(name: str, shape: list[int], scale: float = 0.05) -> None:
        n = 1
        for s in shape:
            n *= s
        vals = [rng.gauss(0.0, scale) for _ in range(n)]
        tensors.append((name, shape, struct.pack(f"<{n}f", *vals)))

    def add_ones(name: str, shape: list[int]) -> None:
        n = 1
        for s in shape:
            n *= s
        tensors.append((name, shape, struct.pack(f"<{n}f", *([1.0] * n))))

    add("embed.weight", [V, D], 0.1)
    for l in range(L):
        p = f"layer.{l}."
        add(p + "wq.weight", [D, D], 0.2)
        add(p + "wk.weight", [D, KVD], 0.2)
        add(p + "wv.weight", [D, KVD], 0.2)
        add(p + "wo.weight", [D, D], 0.2)
        add(p + "w1.weight", [D, FFN], 0.2)
        add(p + "w2.weight", [FFN, D], 0.2)
        add(p + "w3.weight", [D, FFN], 0.2)
        add_ones(p + "rms_attn.weight", [D])
        add_ones(p + "rms_ffn.weight", [D])
        add_ones(p + "q_norm.weight", [DH])
        add_ones(p + "k_norm.weight", [DH])
    add_ones("final_rms.weight", [D])

    header: dict = {}
    off = 0
    for name, shape, raw in tensors:
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        for _, _, raw in tensors:
            fh.write(raw)


class TestPlan03GraderAndCapacityContract(unittest.TestCase):
    def test_plan03_exact_sf013_and_check_capacity_assertions(self):
        probe = next(
            json.loads(s)
            for s in (ROOT / "eval_data/clkt/probes.jsonl").read_text(encoding="utf-8").splitlines()
            if s.strip() and json.loads(s).get("fact_id") == "sf-013"
        )
        for pred in ["The Varen Guild was not founded in 1642.", "1642 or 1720", "11642", ""]:
            self.assertFalse(grade_prediction(probe, "en", pred)["correct"], f"should fail: {pred!r}")
        self.assertTrue(grade_prediction(probe, "en", "The Varen Guild was founded in 1642.")["combined_ok"])
        self.assertFalse(grade_prediction(probe, "en", "1642")["combined_ok"])
        self.assertTrue(grade_prediction(probe, "en", "1642")["correct"])
        self.assertTrue(grade_prediction(probe, "en", "1642")["ambiguous"])
        self.assertTrue(grade_prediction(probe, "ar", "١٦٤٢")["correct"])
        self.assertTrue(grade_prediction(probe, "ar", "تأسست نقابة فارين عام ١٦٤٢.")["combined_ok"])

        # Unrecognized prose is retained in denominator as unresolved (not a hit)
        unres = grade_prediction(probe, "en", "Historians casually mention 1642 in passing.")
        self.assertFalse(unres["correct"])
        self.assertTrue(unres["unresolved"])
        self.assertEqual(unres["reason"], "unresolved_prose")

        # Prompt-leak invalidation uses actual rendered prompt (including completion form!)
        leaked_probe = dict(probe)
        leaked_probe["completions"] = dict(probe["completions"], en="The Varen Guild was founded in 1642")
        leaked = grade_prediction(
            leaked_probe, "en", "The Varen Guild was founded in 1642.", prompt_mode="completion"
        )
        self.assertTrue(leaked["answer_in_prompt"])
        self.assertTrue(leaked["invalid"])
        self.assertFalse(leaked["correct"])
        self.assertFalse(leaked["combined_ok"])

        # Capacity screening assertions from PLAN_03 §5
        p = [{"seq_len": 4096, "budget_tokens": {"facts": 50000}}]
        with self.assertRaises(ValueError):
            check_capacity({"r": 253}, p, 16)
        check_capacity({"r": 3125}, p, 16)
        # Cap=0 means unlimited repeats, still requiring at least one fitting record
        check_capacity({"r": 253}, p, 0)
        with self.assertRaises(ValueError):
            check_capacity({"r": 5000}, p, 0)

    def test_non_year_categories_and_cache_key_versioning(self):
        probes = [
            json.loads(s)
            for s in (ROOT / "eval_data/clkt/probes.jsonl").read_text(encoding="utf-8").splitlines()
            if s.strip()
        ]
        arch = next(p for p in probes if p["fact_id"] == "sf-009")
        self.assertTrue(grade_prediction(arch, "en", "Nadia Darwish")["correct"])
        self.assertFalse(grade_prediction(arch, "en", "Nadia Darwish")["combined_ok"])
        self.assertTrue(
            grade_prediction(arch, "en", "The Helios Spire was designed by architect Nadia Darwish.")["combined_ok"]
        )
        self.assertFalse(
            grade_prediction(arch, "en", "The Helios Spire was not designed by Nadia Darwish.")["correct"]
        )

        # Cache key changes on grader_version, infer_bin bytes, candidate_construction, and prompt_mode
        with tempfile.TemporaryDirectory() as td:
            bin_p = Path(td) / "infer_stub"
            bin_p.write_bytes(b"INFERV1")
            k1 = compute_eval_cache_key("m.st", [arch], "vocab_10", "config_1b.json", "instruct", "v1", 32, infer_bin=str(bin_p))
            k_mode = compute_eval_cache_key("m.st", [arch], "vocab_10", "config_1b.json", "completion", "v1", 32, infer_bin=str(bin_p))
            k_gv = compute_eval_cache_key("m.st", [arch], "vocab_10", "config_1b.json", "instruct", "v1", 32, infer_bin=str(bin_p), grader_version="v99")
            k_cc = compute_eval_cache_key("m.st", [arch], "vocab_10", "config_1b.json", "instruct", "v1", 32, infer_bin=str(bin_p), candidate_construction="v2")
            bin_p.write_bytes(b"INFERV2_CHANGED")
            k_bin = compute_eval_cache_key("m.st", [arch], "vocab_10", "config_1b.json", "instruct", "v1", 32, infer_bin=str(bin_p))
            self.assertEqual(len({k1, k_mode, k_gv, k_cc, k_bin}), 5)


class TestPlan03IntegrationMatrix(unittest.TestCase):
    def test_integration_row1_12_manifests_lf_crlf_and_mutations(self):
        """Row 1: A-D x seeds 42-44, LF vs CRLF canonicalization, nominal 50k fact target, mutations rejected."""
        tok = BPEReference(ROOT / "vocab_10")
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ev, tr, mf = base / "eval", base / "train", base / "manifests"
            subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/build_crosslingual_holdout.py"),
                 "--generate_controlled_n", "180", "--generate_unseen_n", "36",
                 "--out", str(ev), "--train-out", str(tr), "--manifest-out", str(mf)],
                cwd=ROOT, check=True,
            )
            inputs = dict(
                holdout_train_dir=tr,
                probes_path=ev / "probes.jsonl",
                eval_probes_path=ev / "dev_probes.jsonl",
                unseen_path=ev / "unseen.jsonl",
                exposures_path=mf / "exposures.jsonl",
                fact_budget_pct=5.0,
                fact_max_repeats=16,
            )
            out1 = base / "suite1"
            suite1 = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=out1,
                pilot_tokens=1_000_000,
                seeds=[42, 43, 44],
                arms=["A", "B", "C", "D"],
                max_total_suite_tokens=13_000_000,
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                filler_docs_per_lang=6,
                execute=False,
                **inputs,
            )
            self.assertEqual(len(suite1["runs"]), 12)

            # Convert exposures.jsonl to CRLF and recompile into suite2 -> canonical LF indexes & identical hashes!
            crlf_exp = mf / "exposures_crlf.jsonl"
            crlf_exp.write_bytes((mf / "exposures.jsonl").read_bytes().replace(b"\n", b"\r\n"))
            out2 = base / "suite2"
            suite2 = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=out2,
                pilot_tokens=1_000_000,
                seeds=[42, 43, 44],
                arms=["A", "B", "C", "D"],
                max_total_suite_tokens=13_000_000,
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                filler_docs_per_lang=6,
                execute=False,
                **dict(inputs, exposures_path=crlf_exp),
            )
            self.assertEqual(len(suite2["runs"]), 12)

            by_id1 = {r["run_id"]: r for r in suite1["runs"]}
            by_id2 = {r["run_id"]: r for r in suite2["runs"]}
            for seed in (42, 43, 44):
                fact_hashes_ref = None
                for code, expected_align in (("A", 5), ("B", 5), ("C", 5), ("D", 10)):
                    rid = f"pilot_{code}_seed{seed}"
                    m1 = json.loads(Path(by_id1[rid]["manifest_path"]).read_text(encoding="utf-8"))
                    m2 = json.loads(Path(by_id2[rid]["manifest_path"]).read_text(encoding="utf-8"))
                    self.assertEqual(m1["alignment_pct"], expected_align)
                    self.assertEqual(m1["budget_totals"]["facts"], 50_000)
                    self.assertTrue(m1["executable"])
                    # LF vs CRLF input produces IDENTICAL index & text SHA-256 hashes (no CRLF in index!)
                    h1 = [(s["text_sha256"], s["index_sha256"]) for s in m1["fact_shards"]]
                    h2 = [(s["text_sha256"], s["index_sha256"]) for s in m2["fact_shards"]]
                    self.assertEqual(h1, h2)
                    for fs_entry in m1["fact_shards"]:
                        self.assertNotIn(b"\r\n", Path(fs_entry["index_path"]).read_bytes())
                    if fact_hashes_ref is None:
                        fact_hashes_ref = h1
                    else:
                        self.assertEqual(h1, fact_hashes_ref)

            # Mutation 1: missing exposures when fact_budget_pct > 0 MUST reject before launch
            with self.assertRaises(ValueError):
                rcp.build_pilot_suite(
                    ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                    out_root=base / "mut_missing",
                    pilot_tokens=1_000_000,
                    seeds=[42],
                    arms=["A"],
                    max_total_suite_tokens=2_000_000,
                    pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                    execute=False,
                    **dict(inputs, exposures_path=base / "does_not_exist.jsonl"),
                )

            # Inspect a valid compiled Arm C manifest for direct compiler mutation tests
            m_c = json.loads(Path(by_id1["pilot_C_seed42"]["manifest_path"]).read_text(encoding="utf-8"))
            fact_shards = m_c["fact_shards"]
            align_shards = m_c["indexed_shards"]

            # Mutation 2: mutate 1 byte in fact shard text -> rejected!
            bad_ftxt = Path(fact_shards[0]["text_path"])
            orig_bytes = bad_ftxt.read_bytes()
            mut_bytes = bytearray(orig_bytes)
            mut_bytes[0] = ord("X") if mut_bytes[0] != ord("X") else ord("Y")
            bad_ftxt.write_bytes(bytes(mut_bytes))
            try:
                with self.assertRaises(ValueError):
                    compile_plan(
                        cfg, alignment_pct=5, pilot_tokens=1_000_000,
                        indexed_shards=align_shards, fact_shards=fact_shards,
                        fact_budget_pct=5.0, fact_max_repeats=16, paired_required=True,
                    )
            finally:
                bad_ftxt.write_bytes(orig_bytes)

            # Mutation 3: duplicate record_id in fact shard index -> rejected!
            bad_fidx = Path(fact_shards[0]["index_path"])
            orig_idx = bad_fidx.read_text(encoding="utf-8")
            first_line = orig_idx.splitlines()[0]
            bad_fidx.write_text(orig_idx + first_line + "\n", encoding="utf-8", newline="\n")
            try:
                with self.assertRaises(ValueError):
                    compile_plan(
                        cfg, alignment_pct=5, pilot_tokens=1_000_000,
                        indexed_shards=align_shards, fact_shards=fact_shards,
                        fact_budget_pct=5.0, fact_max_repeats=16, paired_required=True,
                    )
            finally:
                bad_fidx.write_text(orig_idx, encoding="utf-8", newline="\n")

            # Mutation 4: mutate 1 byte in alignment shard text -> rejected!
            bad_atxt = Path(align_shards[0]["text_path"])
            orig_ab = bad_atxt.read_bytes()
            mut_ab = bytearray(orig_ab)
            mut_ab[5] = ord("Q") if mut_ab[5] != ord("Q") else ord("Z")
            bad_atxt.write_bytes(bytes(mut_ab))
            try:
                with self.assertRaises(ValueError):
                    compile_plan(
                        cfg, alignment_pct=5, pilot_tokens=1_000_000,
                        indexed_shards=align_shards, fact_shards=fact_shards,
                        fact_budget_pct=5.0, fact_max_repeats=16, paired_required=True,
                    )
            finally:
                bad_atxt.write_bytes(orig_ab)

            # Mutation 5: validate_shards=False MUST mark manifest non-executable
            non_exec = compile_plan(
                cfg, alignment_pct=5, pilot_tokens=1_000_000,
                indexed_shards=align_shards, fact_shards=fact_shards,
                fact_budget_pct=5.0, fact_max_repeats=16, paired_required=True,
                validate_shards=False,
            )
            self.assertFalse(non_exec["executable"])

            # CrossIC-PT apple/satu SWA 2,048 bound check with real BPEReference tokenizer
            rendered, meta = render_crossic_pt_chunks(
                {"en": "apple " * 1024, "id": "satu " * 1024},
                ["en", "id"],
                chunk_tokens=1024,
                max_total_tokens=120000,
                tokenizer=tok,
                swa_window=2048,
            )
            self.assertLessEqual(meta["max_adjacent_cross_lang_span_tokens"], 2048)
            self.assertEqual(meta["span_measurement"], "tokenizer")
            # Reject silent truncation when max_total_tokens is too small
            with self.assertRaises(ValueError):
                render_crossic_pt_chunks(
                    {"en": "apple " * 1024, "id": "satu " * 1024},
                    ["en", "id"],
                    chunk_tokens=512,
                    max_total_tokens=1000,
                    tokenizer=tok,
                )

            # write_indexed_shard rejects invalid target_byte_offset=0 and embedded DOC_SEP
            txt_p, toff = render_pair("en", "ja", "Hello world.", "こんにちは世界。", task="parallel")
            with self.assertRaises(ValueError):
                write_indexed_shard(
                    [{"record_id": "bad_toff", "group_id": "g", "src_lang": "en", "tgt_lang": "ja",
                      "target_byte_offset": 0, "text": txt_p}],
                    base / "bad.txt", base / "bad.idx.jsonl", tokenizer=tok,
                )
            with self.assertRaises(ValueError):
                write_indexed_shard(
                    [{"record_id": "bad_sep", "group_id": "g", "src_lang": "en", "tgt_lang": "ja",
                      "target_byte_offset": toff, "text": txt_p + f"\n{DOC_SEP}\nextra"}],
                    base / "bad2.txt", base / "bad2.idx.jsonl", tokenizer=tok,
                )

    def test_integration_row3_mc_prefix_2047_2048_2049_and_completeness(self):
        """Row 3: Real CPU infer.cpp MC parity at prefixes 2,047/2,048/2,049 + evaluator sentinel/omission gates."""
        tok = BPEReference(ROOT / "vocab_10")
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            infer_bin = tdp / "infer_mc_test"
            subprocess.run(
                ["c++", "-std=c++17", "-O2", "-pthread", "-I.", "-Ibpe", "-Itransformer",
                 "tools/infer.cpp", "transformer/transformer.cpp", "transformer/model_config.cpp",
                 "bpe/bpe_tokenizer.cpp", "-o", str(infer_bin)],
                cwd=ROOT, check=True,
            )
            cfg = {
                "vocab_size": 98304, "d_model": 16, "n_layers": 2,
                "n_heads": 2, "n_kv_heads": 2, "d_head": 8, "ffn_dim": 32,
                "max_seq_len": 2100, "rms_norm_eps": 1e-6,
                "rope_theta": 500000.0, "rope_theta_global": 500000.0, "rope_theta_local": 10000.0,
                "swa_window": 2048, "swa_global_every": 4, "qk_norm": True,
            }
            cfg_p = tdp / "cfg.json"
            cfg_p.write_text(json.dumps(cfg), encoding="utf-8")
            st_p = tdp / "tiny.safetensors"
            _write_tiny_safetensors(st_p, cfg)

            unit_ids = tok.encode(" cat", False, False)
            self.assertEqual(len(unit_ids), 1)

            def make_prefix(n_with_bos: int) -> str:
                s = " cat" * (n_with_bos - 1)
                self.assertEqual(len(tok.encode(s, True, False)), n_with_bos)
                return s

            cands = [" alpha beta gamma delta", " one two three four", " sun moon star sky"]
            lines_fwd, lines_rev = [], []
            for plen in (2047, 2048, 2049):
                p = make_prefix(plen)
                lines_fwd.append("\t".join([p] + cands))
                lines_rev.append("\t".join([p] + list(reversed(cands))))
            lines_fwd.append("\t".join([""] + cands))

            def run_infer(lines: list[str], extra: list[str]) -> list[list[float]]:
                cmd = [
                    str(infer_bin), "--model", str(st_p), "--config", str(cfg_p),
                    "--bpe", str(ROOT / "bpe_v10.bin"), "--score_stdin", "--eot_marker", "--ctx", "2100",
                ] + extra
                r = subprocess.run(cmd, input="\n".join(lines) + "\n", text=True, capture_output=True, check=True)
                out = [ln for ln in r.stdout.splitlines() if ln and ln != "<<<EOT>>>"]
                return [[float(x) for x in ln.split("\t")] for ln in out]

            ref_fwd = run_infer(lines_fwd, [])
            ref_rev = run_infer(lines_rev, [])
            opt_fwd = run_infer(lines_fwd, ["--score_reuse_prefix"])
            opt_rev = run_infer(lines_rev, ["--score_reuse_prefix"])

            # Empty prefix must be rejected upstream with -1e9 sentinel
            self.assertTrue(all(x <= -1e9 for x in ref_fwd[-1]))
            self.assertTrue(all(x <= -1e9 for x in opt_fwd[-1]))

            for idx, plen in enumerate((2047, 2048, 2049)):
                rf, rr = ref_fwd[idx], list(reversed(ref_rev[idx]))
                of, orv = opt_fwd[idx], list(reversed(opt_rev[idx]))
                self.assertTrue(all(math.isfinite(x) and x > -1e9 for x in rf), (plen, rf))
                self.assertLess(max(abs(a - b) for a, b in zip(rf, rr)), 1e-5)
                self.assertLess(max(abs(a - b) for a, b in zip(rf, of)), 1e-5)
                self.assertLess(max(abs(a - b) for a, b in zip(of, orv)), 1e-5)

            # Evaluator MC contract: malformed candidate sets rejected BEFORE scoring
            base_probe = {
                "fact_id": "mc-1", "group_id": "g-mc-1", "src_lang": "en", "split": "dev",
                "canonical_value": "1642",
                "questions": {lg: "Year?" for lg in LANGS},
                "completions": {lg: "Year is" for lg in LANGS},
                "answers": {lg: ["1642"] for lg in LANGS},
                "mc_candidates": ["1642", "1643", "1644", "1645", "1646", "1647", "1648", "1649", "1650", "1651"],
            }
            for bad_cands in (
                ["1642", "1643"],  # not 10 candidates
                ["1642", "1642", "1644", "1645", "1646", "1647", "1648", "1649", "1650", "1651"],  # duplicate
                ["1700", "1643", "1644", "1645", "1646", "1647", "1648", "1649", "1650", "1651"],  # missing gold
            ):
                bad_p = dict(base_probe, mc_candidates=bad_cands)
                with self.assertRaises(ValueError):
                    run_mc_scoring([bad_p], tdp / "bad_mc.jsonl", "m.st", score_fn=lambda *a: ([0.0]*10, 0.0, "ok"))

            # Inject -1e9 sentinel on one language -> row invalid_score, mc_summary incomplete!
            def sentinel_score(prompt, cands, lg, pr):
                if lg == "ar":
                    return [-1e9] * len(cands), 0.01, "ok"
                return [-1.0] + [-5.0] * (len(cands) - 1), 0.01, "ok"

            rows_s = run_mc_scoring([base_probe], tdp / "sent_mc.jsonl", "m.st", score_fn=sentinel_score)
            ar_row = [r for r in rows_s if r["tgt_lang"] == "ar"][0]
            self.assertEqual(ar_row["status"], "invalid_score")
            self.assertIsNone(ar_row["raw_suffix_nll"])
            self.assertIsNone(ar_row["candidate_norm_prob"])
            en_row = [r for r in rows_s if r["tgt_lang"] == "en"][0]
            self.assertAlmostEqual(en_row["raw_suffix_nll"], 1.0, places=5)
            self.assertGreater(en_row["candidate_norm_prob"], 0.5)
            ms_s = summarize_mc_scores(rows_s, expected_probes=[base_probe])
            self.assertFalse(ms_s["complete"])
            self.assertEqual(ms_s["status"], "incomplete")

            # Omit one language -> completeness check fails!
            ok_rows = run_mc_scoring(
                [base_probe], tdp / "ok_mc.jsonl", "m.st",
                score_fn=lambda p, c, lg, pr: ([-1.0] + [-5.0] * (len(c) - 1), 0.01, "ok"),
            )
            self.assertTrue(summarize_mc_scores(ok_rows, expected_probes=[base_probe])["complete"])
            omitted = [r for r in ok_rows if r["tgt_lang"] != "ko"]
            ms_omit = summarize_mc_scores(omitted, expected_probes=[base_probe])
            self.assertFalse(ms_omit["complete"])
            self.assertEqual(ms_omit["completeness"]["missing_count"], 1)

            # Duplicate key -> completeness check fails!
            dup_comp = check_eval_completeness(ok_rows + [ok_rows[0]], require_mc_scores=True)
            self.assertFalse(dup_comp["complete"])
            self.assertEqual(dup_comp["duplicate_count"], 1)

    def test_integration_row4_conditional_combined_unconditional_and_selection_bias(self):
        """Row 4: 100 facts (60 known, 18 tgt hits, 12 combined, +7 extra) + zero-known + A/C selection bias."""
        rows = []
        for i in range(100):
            src_ok = i < 60
            # 18 known target hits (0..17), 12 combined (0..11), + 7 additional outside known (60..66)
            tgt_ok = (i < 18) or (60 <= i < 67)
            comb_ok = i < 12
            rows.append({
                "fact_id": f"f-{i:03d}", "group_id": f"g-{i:03d}", "domain": "history", "src_lang": "en",
                "correct": {lg: (src_ok if lg == "en" else (tgt_ok if lg == "ja" else False)) for lg in LANGS},
                "combined_ok": {lg: (src_ok if lg == "en" else (comb_ok if lg == "ja" else False)) for lg in LANGS},
                "status": {lg: "ok" for lg in LANGS},
            })
        # Zero-known direction from AR
        for i in range(10):
            rows.append({
                "fact_id": f"ar-{i:02d}", "group_id": f"gar-{i:02d}", "domain": "science", "src_lang": "ar",
                "correct": {lg: False for lg in LANGS},
                "combined_ok": {lg: False for lg in LANGS},
                "status": {lg: "ok" for lg in LANGS},
            })

        mat = transfer_matrix(rows)
        en_ja = [r for r in mat if r["src"] == "en" and r["tgt"] == "ja"][0]
        self.assertEqual(en_ja["n"], 100)
        self.assertEqual(en_ja["known"], 60)
        self.assertAlmostEqual(en_ja["transfer"], 0.30, places=6)           # 18 / 60
        self.assertAlmostEqual(en_ja["combined_transfer"], 0.20, places=6)  # 12 / 60
        self.assertAlmostEqual(en_ja["acc_tgt"], 0.25, places=6)            # (18 + 7) / 100
        self.assertAlmostEqual(en_ja["unconditional_acc_tgt"], 0.25, places=6)
        for ar_r in [r for r in mat if r["src"] == "ar"]:
            self.assertIsNone(ar_r["transfer"])
            self.assertIsNone(ar_r["combined_transfer"])

        # Selection-bias counterexample (CLKT_ANALYSIS.md §4):
        # Arm A knows 80 facts -> 24 target hits (30% conditional, 24% unconditional)
        # Arm C knows only 40 of those -> 16 target hits (40% conditional, 16% unconditional!)
        rows_a, rows_c = [], []
        for i in range(100):
            a_src, c_src = (i < 80), (i < 40)
            a_tgt = (i < 24)
            c_tgt = (i < 16)
            rows_a.append({
                "fact_id": f"sb-{i:03d}", "group_id": f"gsb-{i // 2:03d}", "src_lang": "en",
                "correct": {lg: (a_src if lg == "en" else a_tgt) for lg in LANGS},
                "combined_ok": {lg: (a_src if lg == "en" else a_tgt) for lg in LANGS},
                "status": {lg: "ok" for lg in LANGS},
            })
            rows_c.append({
                "fact_id": f"sb-{i:03d}", "group_id": f"gsb-{i // 2:03d}", "src_lang": "en",
                "correct": {lg: (c_src if lg == "en" else c_tgt) for lg in LANGS},
                "combined_ok": {lg: (c_src if lg == "en" else c_tgt) for lg in LANGS},
                "status": {lg: "ok" for lg in LANGS},
            })
        cmp_res = compare_on_shared_known(rows_a, rows_c, n_boot=100, seed=42)
        self.assertEqual(cmp_res["shared_known_facts"], 40)
        self.assertEqual(cmp_res["shared_known_groups"], 20)
        # On the 40 shared-known facts, A gets 24/40 (60%) vs C 16/40 (40%) -> negative delta!
        self.assertLess(cmp_res["delta_macro_transfer_30"], 0.0)
        self.assertLess(cmp_res["delta_unconditional_acc_tgt_30"], 0.0)
        self.assertLess(cmp_res["delta_acc_src"], 0.0)
        self.assertIsNotNone(cmp_res["delta_macro_transfer_30_ci95"])
        self.assertIsNotNone(cmp_res["delta_unconditional_acc_tgt_30_ci95"])

    def test_integration_row5_shell_tee_codes_0_to_4_and_cached_stage_invalidation(self):
        """Row 5: Stub eval returning 0..4 under tee via run_required, plus deleted/stale gate cache rejection."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1) Test run_required under set -euo pipefail with tee for every exit code 0..4
            for stub_rc in (0, 1, 2, 3, 4):
                log_a = tdp / f"arm_a_{stub_rc}.log"
                log_b = tdp / f"arm_b_{stub_rc}.log"
                script = f"""
set -euo pipefail
failed=0
run_required() {{
  local log=$1
  shift
  local -a rc
  if "$@" 2>&1 | tee "$log"; then return 0; else rc=("${{PIPESTATUS[@]}}"); fi
  printf 'evaluation rc=%s, log rc=%s\\n' "${{rc[0]}}" "${{rc[1]}}" >&2
  failed=1
}}
run_required "{log_a}" python3 -c "print('armA'); raise SystemExit({stub_rc})"
run_required "{log_b}" python3 -c "print('armB'); raise SystemExit(0)"
(( failed == 0 )) || exit 1
"""
                r = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                # Both paired arms MUST have been collected even when arm A failed!
                self.assertIn("armA", log_a.read_text(encoding="utf-8"))
                self.assertIn("armB", log_b.read_text(encoding="utf-8"))
                if stub_rc == 0:
                    self.assertEqual(r.returncode, 0, r.stderr)
                else:
                    self.assertNotEqual(r.returncode, 0)
                    self.assertIn(f"evaluation rc={stub_rc}", r.stderr)

            # 2) stage_already_done: only complete matching artifacts for current checkpoint SHA-256 skip
            ckpt = tdp / "ckpt"
            ev = tdp / "eval_out" / "final"
            ckpt.mkdir(parents=True)
            ev.mkdir(parents=True)
            ckpt_file = ckpt / "ckpt_pretrain_final.safetensors"
            ckpt_file.write_bytes(b"MODEL_WEIGHTS_V1")
            ckpt_sha = file_sha256(ckpt_file)
            (ckpt / "run_fingerprint_pretrain.txt").write_text("fp_abc\n", encoding="utf-8")
            (ckpt / "clkt_gate_final.txt").write_text(
                f"status=passed\nrc=0\nout_dir={ev}\ncheckpoint_sha256={ckpt_sha}\n",
                encoding="utf-8",
            )
            (ev / "predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-013", "tgt_lang": "en", "eval_cache_key": "k1", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            (ev / "unseen_predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-011", "tgt_lang": "en", "eval_cache_key": "k1", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            (ev / "matrix.csv").write_text(
                "src,tgt,n\n" + "".join(f"en,ja,{i}\n" for i in range(30)),
                encoding="utf-8",
            )
            from eval_crosslingual_transfer import GRADER_VERSION
            summary_p = ev / "summary.json"
            summary_obj = {
                "gate_status": "passed",
                "gate_exit_code": 0,
                "technical_ok": True,
                "grader_version": GRADER_VERSION,
                "meta": {
                    "checkpoint_sha256": ckpt_sha,
                    "eval_cache_key": "k1",
                    "unseen_eval_cache_key": "uk1",
                    "unseen": "unseen.jsonl",
                    "grader_version": GRADER_VERSION,
                },
            }
            (ev / "unseen_predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-011", "tgt_lang": "en", "eval_cache_key": "uk1", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            summary_p.write_text(json.dumps(summary_obj), encoding="utf-8")

            self.assertTrue(
                tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                      require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
            )
            # P3-M9: Stale grader_version MUST invalidate cache!
            stale_summary = dict(summary_obj, grader_version="clkt_grader.v1")
            stale_summary["meta"] = dict(summary_obj["meta"], grader_version="clkt_grader.v1")
            summary_p.write_text(json.dumps(stale_summary), encoding="utf-8")
            self.assertFalse(
                tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                      require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
            )
            summary_p.write_text(json.dumps(summary_obj), encoding="utf-8")
            # Tampered/stale unseen_predictions.jsonl (wrong cache key) MUST invalidate cache!
            (ev / "unseen_predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-011", "tgt_lang": "en", "eval_cache_key": "WRONG_KEY", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            self.assertFalse(
                tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                      require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
            )
            (ev / "unseen_predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-011", "tgt_lang": "en", "eval_cache_key": "uk1", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            # Truncated matrix.csv (<30 directions) MUST invalidate cache!
            (ev / "matrix.csv").write_text("src,tgt,n\nen,ja,1\n", encoding="utf-8")
            self.assertFalse(
                tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                      require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
            )
            (ev / "matrix.csv").write_text(
                "src,tgt,n\n" + "".join(f"en,ja,{i}\n" for i in range(30)),
                encoding="utf-8",
            )
            # Delete gate report -> cached stage MUST NOT skip!
            summary_p.unlink()
            self.assertFalse(
                tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                      require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
            )
            # Restore report, mutate checkpoint bytes -> stale checkpoint MUST NOT skip!
            summary_p.write_text(json.dumps(summary_obj), encoding="utf-8")
            ckpt_file.write_bytes(b"MODEL_WEIGHTS_V2_STALE")
            self.assertFalse(
                tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                      require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
            )
            # Restore checkpoint, test non-zero gate exit codes 1..4 in summary.json -> all blocked!
            ckpt_file.write_bytes(b"MODEL_WEIGHTS_V1")
            for st_name, rc_val in (("failed", 1), ("incomplete", 2), ("inconclusive", 3), ("failed_threshold", 4)):
                summary_p.write_text(
                    json.dumps(dict(summary_obj, gate_status=st_name, gate_exit_code=rc_val)),
                    encoding="utf-8",
                )
                self.assertFalse(
                    tp.stage_already_done(ckpt, "pretrain", expected_fingerprint="fp_abc",
                                          require_clkt_gate=True, eval_out_dir=tdp / "eval_out", require_unseen=True)
                )

    def test_deep_audit_edge_cases_bool_mc_prompt_leak_paraphrase_and_oversize_word(self):
        """Regression tests for deep-audit catches: bool MC scores, MC prompt leak -> rc=1,
        multi-paraphrase pilot exposures, oversize URL chunking, duplicate write_indexed_shard,
        and bool/cross-stream checks in compile_plan."""
        tok = BPEReference(ROOT / "vocab_10")
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # 1) Bool MC scores MUST be rejected as invalid_score (bool is subclass of int in Python!)
            probe = {
                "fact_id": "mc-bool", "group_id": "g-bool", "src_lang": "en", "split": "dev",
                "canonical_value": "1642",
                "questions": {lg: "Year?" for lg in LANGS},
                "completions": {lg: "Year is" for lg in LANGS},
                "answers": {lg: ["1642"] for lg in LANGS},
                "mc_candidates": ["1642", "1643", "1644", "1645", "1646", "1647", "1648", "1649", "1650", "1651"],
            }
            rows_b = run_mc_scoring(
                [probe], tdp / "bool_mc.jsonl", "m.st",
                score_fn=lambda p, c, lg, pr: ([True] + [False] * (len(c) - 1), 0.01, "ok"),
            )
            self.assertTrue(all(r["status"] == "invalid_score" for r in rows_b))
            self.assertFalse(summarize_mc_scores(rows_b, expected_probes=[probe])["complete"])

            # 2) Pure MC prompt leak classifies as control failure (failed, exit=1), NOT incomplete(2)
            leaked_probe = dict(probe, completions=dict(probe["completions"], en="Year is 1642"))
            rows_lk = run_mc_scoring(
                [leaked_probe], tdp / "leak_mc.jsonl", "m.st",
                score_fn=lambda p, c, lg, pr: ([-1.0] + [-5.0] * (len(c) - 1), 0.01, "ok"),
            )
            ms_lk = summarize_mc_scores(rows_lk, expected_probes=[leaked_probe])
            self.assertEqual(ms_lk["completeness"]["prompt_leak_count"], 1)
            dummy_preds = [
                {"fact_id": "mc-bool", "tgt_lang": lg, "prompt_mode": "instruct", "variant": "v1",
                 "status": "ok", "raw_output": "1642", "answer_in_prompt": False, "invalid": False}
                for lg in LANGS
            ]
            gs, rc, _ = classify_eval_gate(
                dummy_preds, {"valid_directions_of_30": 30, "macro_acc_src": 1.0, "macro_combined_transfer_30": 1.0},
                mc_summary=ms_lk,
            )
            self.assertEqual((gs, rc), ("failed", 1))

            # 3) write_indexed_shard rejects duplicate record_id at write time
            txt_p, toff = render_pair("en", "ja", "Hello world.", "こんにちは世界。", task="parallel")
            with self.assertRaises(ValueError):
                write_indexed_shard(
                    [
                        {"record_id": "dup_1", "group_id": "g1", "src_lang": "en", "tgt_lang": "ja",
                         "target_byte_offset": toff, "text": txt_p},
                        {"record_id": "dup_1", "group_id": "g2", "src_lang": "en", "tgt_lang": "ja",
                         "target_byte_offset": toff, "text": txt_p},
                    ],
                    tdp / "dup.txt", tdp / "dup.idx.jsonl", tokenizer=tok,
                )

            # 4) Oversize single space-delimited word (long URL) still obeys chunk_tokens / swa_window
            long_url = "https://example.org/" + ("segment_" * 400)
            rendered, meta = render_crossic_pt_chunks(
                {"en": f"See {long_url} now.", "id": "Lihat tautan ini sekarang. " * 20},
                ["en", "id"], chunk_tokens=128, max_total_tokens=4096, tokenizer=tok, swa_window=512,
            )
            self.assertLessEqual(meta["max_adjacent_cross_lang_span_tokens"], 512)
            self.assertIn("https://example.org/", rendered)

            # 5) compile_plan rejects bool fact_budget_pct and fact_lengths raises ValueError on missing keys
            with self.assertRaises(ValueError):
                compile_plan(cfg, alignment_pct=5, fact_budget_pct=True, fact_max_repeats=0)
            bad_idx = tdp / "bad_fact.idx.jsonl"
            bad_txt = tdp / "bad_fact.txt"
            bad_txt.write_text("hello\n", encoding="utf-8")
            bad_idx.write_text(json.dumps({"record_id": "r1", "fact_id": "f1", "task": "source_only"}) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                ccp.fact_lengths([{"text_path": str(bad_txt), "index_path": str(bad_idx)}], tok, ROOT)

            # 6) run_clkt_pilot materializes ALL paraphrases from multi-paraphrase exposures.jsonl
            import build_crosslingual_holdout as bch
            ev, tr, mf = tdp / "ev", tdp / "tr", tdp / "mf"
            mp_facts = bch.generate_controlled_facts(n_exposed=12, n_unseen=6, seed=42, n_paraphrases=4)
            mp_splits = bch.assign_source(bch.group_facts(mp_facts), seed=42, unseen_frac=6 / 18)
            bch.write_splits(*mp_splits, eval_out=ev, train_out=tr, manifest_out=mf, seed=42)
            suite_mp = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=tdp / "suite_mp",
                pilot_tokens=200_000,
                seeds=[42],
                arms=["C"],
                max_total_suite_tokens=1_000_000,
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                holdout_train_dir=tr,
                probes_path=ev / "probes.jsonl",
                eval_probes_path=ev / "dev_probes.jsonl",
                unseen_path=ev / "unseen.jsonl",
                exposures_path=mf / "exposures.jsonl",
                fact_budget_pct=5.0,
                fact_max_repeats=0,
                filler_docs_per_lang=4,
                execute=False,
            )
            m_mp = json.loads(Path(suite_mp["runs"][0]["manifest_path"]).read_text(encoding="utf-8"))
            en_fs = [s for s in m_mp["fact_shards"] if "fact_shard_en" in s["index_path"]][0]
            en_txt = Path(en_fs["text_path"]).read_text(encoding="utf-8")
            # 2 EN facts x 4 distinct paraphrases = 8 distinct statements emitted!
            en_docs = [d.strip() for d in en_txt.split(DOC_SEP) if d.strip()]
            self.assertEqual(len(set(en_docs)), 8)

    def test_p3_h5_completion_mode_continuations_paraphrases_and_gate(self):
        """P3-H5: completion-mode continuations & all 6 controlled paraphrases pass while strict negation/instruct stays tight."""
        import build_crosslingual_holdout as bch

        facts = bch.generate_controlled_facts(n_exposed=6, n_unseen=0, seed=42, n_paraphrases=6)
        by_cat = {f["category"]: f for f in facts}
        fy = by_cat["founding_year"]
        el = by_cat["elevation"]
        rl = by_cat["river_length"]

        # All 6 controlled paraphrases in all 6 languages must grade correct in instruct mode!
        for pr in (fy, el, rl):
            for lg in LANGS:
                for p_stmt in pr["paraphrases"][lg]:
                    g = grade_prediction(pr, lg, p_stmt, prompt_mode="instruct")
                    self.assertTrue(g["correct"], f"paraphrase rejected ({pr['category']}/{lg}): {p_stmt!r} -> {g}")

        # Natural completion-mode continuations accepted ONLY in completion/completion_paraphrased modes
        y = fy["canonical_value"]
        v_el = el["canonical_value"]
        v_rl = rl["canonical_value"]
        self.assertTrue(grade_prediction(fy, "ja", f"{y}年です。", prompt_mode="completion")["correct"])
        self.assertTrue(grade_prediction(fy, "ko", f"{y}년입니다.", prompt_mode="completion")["correct"])
        self.assertTrue(grade_prediction(el, "en", f"{v_el} meters above sea level.", prompt_mode="completion")["correct"])
        self.assertTrue(grade_prediction(rl, "en", f"{v_rl} km long. It flows east.", prompt_mode="completion_paraphrased")["correct"])
        self.assertTrue(grade_prediction(el, "ar", f"{v_el} متراً فوق سطح البحر.", prompt_mode="completion")["correct"])

        # Negation & contradictory extra numbers still rejected in completion mode!
        self.assertFalse(grade_prediction(fy, "en", f"not {y}.", prompt_mode="completion")["correct"])
        self.assertFalse(grade_prediction(fy, "en", f"{y} or 2999.", prompt_mode="completion")["correct"])
        self.assertFalse(grade_prediction(el, "en", f"not {v_el} meters.", prompt_mode="completion")["correct"])

        # Instruct mode remains strictly bounded (unrecognized prose stays unresolved)
        self.assertFalse(grade_prediction(fy, "ja", f"{y}年です。", prompt_mode="instruct")["correct"])

        # Completion-mode gate accepts 100% accurate bare numeric completions (lang_ok=None)
        # while STILL rejecting wrong_lang (lang_ok=False)!
        comp_preds_ok = [
            {
                "fact_id": f"f-{i}", "src_lang": sl, "tgt_lang": tl,
                "prompt_mode": "completion", "variant": "v1", "status": "ok",
                "raw_output": "2310.", "correct": True, "lang_ok": None, "combined_ok": False,
            }
            for i, sl in enumerate(LANGS) for tl in LANGS
        ]
        summary_bare = {
            "valid_directions_of_30": 30, "macro_acc_src": 1.0,
            "macro_transfer_30": 1.0, "macro_combined_transfer_30": 0.0,
        }
        gs_ok, rc_ok, health_ok = classify_eval_gate(comp_preds_ok, summary_bare)
        self.assertEqual((gs_ok, rc_ok), ("passed", 0))
        self.assertAlmostEqual(health_ok["completion_mode_non_wrong_lang_transfer_30"], 1.0)

        comp_preds_wrong_lang = [
            dict(r, lang_ok=(False if r["tgt_lang"] != r["src_lang"] else None))
            for r in comp_preds_ok
        ]
        gs_bad, rc_bad, _ = classify_eval_gate(comp_preds_wrong_lang, summary_bare)
        self.assertEqual((gs_bad, rc_bad), ("failed_threshold", 4))

    def test_tier2_plan03_regressions(self):
        """Tier 2 regressions: P3-M1 (fact-free training eligibility), P3-M2 (non-canonical offset reject),
        P3-M7 (strict fact category grader), P3-M8 (MC10 tie-break & baseline completeness)."""
        import audit_crosslingual_leakage as acl
        from eval_crosslingual_transfer import summarize_mc_scores
        from llm_data_pipeline.mixing.crosslingual import write_indexed_shard

        # P3-M7: category == "fact" must NOT fall back to permissive substring grading
        fact_probe = {
            "fact_id": "f-gen-1", "src_lang": "en", "category": "fact",
            "canonical_value": "Cobaltite", "answers": {"en": ["Cobaltite"]},
        }
        self.assertFalse(
            grade_prediction(fact_probe, "en", "It is definitely not Cobaltite in the museum.", prompt_mode="instruct")["correct"]
        )
        self.assertTrue(
            grade_prediction(fact_probe, "en", "Cobaltite", prompt_mode="instruct")["correct"]
        )

        # P3-M8: summarize_mc_scores flags incomplete baseline_rows even when expected_probes is omitted
        mc_row = {
            "fact_id": "f1", "group_id": "g1", "src_lang": "en", "tgt_lang": "ja",
            "prompt_mode": "completion", "variant": "v1", "status": "ok",
            "raw_suffix_logp": -0.5, "raw_suffix_nll": 0.5, "candidate_norm_prob": 0.6,
            "true_logp": -0.5, "true_nll": 0.5, "true_prob": 0.6,
            "mc_correct": True, "rank": 1, "mrr": 1.0,
        }
        mc_sum = summarize_mc_scores([mc_row], baseline_rows=[])
        self.assertFalse(mc_sum["complete"])
        self.assertEqual(mc_sum["status"], "incomplete")
        self.assertFalse(mc_sum["baseline_completeness"]["complete"])

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # P3-M2: write_indexed_shard rejects non-canonical text with CRLF when tgt_lang & offset > 0
            with self.assertRaisesRegex(ValueError, "non-canonical"):
                write_indexed_shard(
                    [{"text": "src\r\n  tgt", "src_lang": "en", "tgt_lang": "ja", "target_byte_offset": 5}],
                    tdp / "bad_crlf.txt",
                    tdp / "bad_crlf.idx.jsonl",
                )

            # P3-M1: Fact-free pilot corpus passes audit with allow_fact_free_training=True & freshness check
            corp = tdp / "corp"
            corp.mkdir()
            (corp / "en_general.txt").write_text("General text about mountains and oceans.\n", encoding="utf-8")
            probes_p = tdp / "probes.jsonl"
            unseen_p = tdp / "unseen.jsonl"
            probes_p.write_text(
                json.dumps({
                    "fact_id": "pf-1", "src_lang": "en", "category": "founding_year",
                    "entity_aliases": {"en": ["Zorblax Observatory"]},
                    "answers": {"en": ["2199"]},
                    "questions": {"en": ["In what year was Zorblax Observatory founded?"]},
                }) + "\n",
                encoding="utf-8",
            )
            unseen_p.write_text(
                json.dumps({
                    "fact_id": "uf-1", "src_lang": "en", "category": "founding_year",
                    "entity_aliases": {"en": ["Quorix Archive"]},
                    "answers": {"en": ["2244"]},
                    "questions": {"en": ["In what year was Quorix Archive founded?"]},
                }) + "\n",
                encoding="utf-8",
            )
            audit_p = tdp / "audit.json"
            rep = acl.run_full_audit(
                corpus_root=corp, probes_path=probes_p, unseen_path=unseen_p,
                exposures_path=None, out_report=audit_p,
                require_exposures_present=False, allow_fact_free_training=True,
            )
            self.assertTrue(rep["passed"])
            self.assertTrue(rep["eligible_for_training"])
            self.assertTrue(rep["fact_free_training"])
            ok_ff, errs_ff = acl.verify_audit_report_freshness(
                audit_p, base_dir=ROOT, expected_corpus=corp, require_exposures=False
            )
            self.assertTrue(ok_ff, errs_ff)
            # Still rejected if caller requires exposures!
            ok_req, _ = acl.verify_audit_report_freshness(
                audit_p, base_dir=ROOT, expected_corpus=corp, require_exposures=True
            )
            self.assertFalse(ok_req)


if __name__ == "__main__":
    unittest.main()
