#!/usr/bin/env python3
"""test_clkt_plan.py — Unit & acceptance tests for P4 5D plan compiler, launcher checks, and A-D pilot (P4.09).

Run with:
    python3 -m unittest discover -s scripts -p "test_clkt_plan.py"
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import compile_clkt_plan as ccp  # noqa: E402
import run_clkt_pilot as rcp  # noqa: E402


class TestP4PlanCompilerAndLauncher(unittest.TestCase):
    def test_180b_exact_integer_schedule_and_5_vs_10_pct(self):
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))
        cand = ccp.compile_plan(cfg, alignment_pct=10)
        ctrl = ccp.compile_plan(cfg, alignment_pct=5)

        # Exact 65/15/8/6/4/2% table from 5D_PLAN.md (117, 27, 14.4, 10.8, 7.2, 3.6 B)
        expected_phases = [
            117_000_000_000,
             27_000_000_000,
             14_400_000_000,
             10_800_000_000,
              7_200_000_000,
              3_600_000_000,
        ]
        self.assertEqual([p["phase_tokens"] for p in cand["phases"]], expected_phases)
        self.assertEqual(sum(p["phase_tokens"] for p in cand["phases"]), 180_000_000_000)

        # Candidate 10%: General 45B, Knowledge 81B, Code 36B, Alignment 18B
        self.assertEqual(cand["budget_totals"], {
            "general": 45_000_000_000,
            "knowledge": 81_000_000_000,
            "code": 36_000_000_000,
            "alignment": 18_000_000_000,
        })
        # Control 5%: General 54B, Knowledge 81B, Code 36B, Alignment 9B
        self.assertEqual(ctrl["budget_totals"], {
            "general": 54_000_000_000,
            "knowledge": 81_000_000_000,
            "code": 36_000_000_000,
            "alignment": 9_000_000_000,
        })
        # Alignment 18B sub-quotas exact: 6B / 4B / 3B / 2B / 2B / 1B
        self.assertEqual(cand["alignment_subquotas_total"], {
            "parallel": 6_000_000_000,
            "wiki_comparable": 4_000_000_000,
            "interleaved": 3_000_000_000,
            "anchor": 2_000_000_000,
            "qa": 2_000_000_000,
            "code_switch": 1_000_000_000,
        })
        self.assertIn("4096:117000000000@500000", cand["curriculum"])
        self.assertIn("131072:3600000000@5000000", cand["curriculum"])

    def test_220b_exact_integer_schedule_and_5_vs_10_pct(self):
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_220b.json").read_text(encoding="utf-8"))
        cand = ccp.compile_plan(cfg, alignment_pct=10)
        ctrl = ccp.compile_plan(cfg, alignment_pct=5)

        expected_phases = [
            143_000_000_000,
             33_000_000_000,
             17_600_000_000,
             13_200_000_000,
              8_800_000_000,
              4_400_000_000,
        ]
        self.assertEqual([p["phase_tokens"] for p in cand["phases"]], expected_phases)
        self.assertEqual(sum(p["phase_tokens"] for p in cand["phases"]), 220_000_000_000)
        self.assertEqual(cand["budget_totals"]["alignment"], 22_000_000_000)
        self.assertEqual(ctrl["budget_totals"]["alignment"], 11_000_000_000)
        self.assertEqual(sum(cand["alignment_subquotas_total"].values()), 22_000_000_000)

    def test_train_pipeline_rejects_220b_vs_default_180b_conflict_and_passes_when_matched(self):
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_220b.json").read_text(encoding="utf-8"))
        # Build fresh clean audit & indexed shard fixture so BUG-01 & BUG-04 strict gates can be verified
        import audit_crosslingual_leakage as acl
        import build_crosslingual_holdout as bch
        from llm_data_pipeline.mixing.crosslingual import write_indexed_shard, render_pair
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            facts = bch.load_jsonl_facts(ROOT / "eval_data/clkt/fixtures/manual_fictional_facts.jsonl")
            s = bch.assign_source(bch.group_facts(facts), seed=42)
            bch.write_splits(*s, eval_out=root / "eval", train_out=root / "train", manifest_out=root / "manifests", seed=42)
            txt, toff = render_pair("en", "ja", "Water boils at 100 C.", "水は100度で沸騰します。", task="parallel")
            stxt, sidx = root / "train/mixed/p.txt", root / "indexes/p.idx.jsonl"
            write_indexed_shard([{"record_id": "r1", "group_id": "g1", "domain": "science", "task": "parallel",
                                  "src_lang": "en", "tgt_lang": "ja", "target_byte_offset": toff, "text": txt}], stxt, sidx)
            audit_p = root / "audit.json"
            acl.run_full_audit(root / "train", root / "eval/probes.jsonl", root / "eval/unseen.jsonl",
                               exposures_path=root / "manifests/exposures.jsonl", out_report=audit_p)

            compiled = ccp.compile_plan(
                cfg, alignment_pct=10, seed=77,
                indexed_shards=[{"text_path": str(stxt), "index_path": str(sidx)}],
                leakage_audit_report=str(audit_p),
            )
            mpath = root / "clkt_220b_compiled.json"
            mpath.write_text(json.dumps(compiled), encoding="utf-8")

            # Omitting --max_tokens leaves default 180B -> MUST fail against 220B manifest!
            r_bad = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(mpath), "--seed", "77",
                 "--clkt_eval_probes", str(root / "eval/dev_probes.jsonl"),
                 "--clkt_eval_unseen", str(root / "eval/unseen.jsonl"),
                 "--clkt_eval_out", str(root / "eval_out"),
                 "--checkpoint_dir", str(root / "ckpt"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertIn("conflicts with manifest", r_bad.stdout + r_bad.stderr)

            # Passing explicit --max_tokens 220000000000, --seed 77 & 128K --arch_config succeeds & forwards --seed 77 (BUG-09)!
            r_ok = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(mpath),
                 "--arch_config", "config_1b_128k.json",
                 "--max_tokens", "220000000000", "--seed", "77",
                 "--clkt_eval_probes", str(root / "eval/dev_probes.jsonl"),
                 "--clkt_eval_unseen", str(root / "eval/unseen.jsonl"),
                 "--clkt_eval_out", str(root / "eval_out"),
                 "--checkpoint_dir", str(root / "ckpt"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            rj = json.loads((root / "ckpt/run_pretrain.json").read_text(encoding="utf-8"))
            self.assertIn("--seed", rj["effective_cli"])
            self.assertIn("77", rj["effective_cli"])
            self.assertTrue(rj["promotable"])

            # BUG-04: Paired manifest with empty indexed_shards MUST be blocked by train_pipeline!
            bad_m = dict(compiled)
            bad_m["indexed_shards"] = []
            bad_mp = root / "clkt_no_idx.json"
            bad_mp.write_text(json.dumps(bad_m), encoding="utf-8")
            r_noidx = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(bad_mp),
                 "--max_tokens", "220000000000", "--seed", "77",
                 "--clkt_eval_probes", str(root / "eval/dev_probes.jsonl"),
                 "--clkt_eval_unseen", str(root / "eval/unseen.jsonl"),
                 "--clkt_eval_out", str(root / "eval_out2"),
                 "--checkpoint_dir", str(root / "ckpt2"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_noidx.returncode, 0)
            self.assertIn("indexed_shards", r_noidx.stdout + r_noidx.stderr)

    def test_pilot_suite_a_to_d_distinct_treatments_fingerprints_and_portable_paths(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pilot"
            suite = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=out,
                pilot_tokens=1_000_000,
                seeds=[42, 43],
                max_total_suite_tokens=12_500_000,
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                holdout_train_dir=None,
                probes_path=ROOT / "eval_data/clkt/probes.jsonl",
                eval_probes_path=ROOT / "eval_data/clkt/dev_probes.jsonl",
                unseen_path=ROOT / "eval_data/clkt/unseen.jsonl",
                exposures_path=None,
                fact_budget_pct=0.0,
                fact_max_repeats=0,
                execute=False,
            )
            self.assertFalse(suite["executed"])
            self.assertEqual(len(suite["runs"]), 8)  # 2 seeds x 4 runs (A,B,C,D)
            by_id = {r["run_id"]: r for r in suite["runs"]}

            # BUG-07: B and C MUST have DISTINCT plan_fingerprints & different direction coverage!
            self.assertNotEqual(by_id["pilot_B_seed42"]["plan_fingerprint"], by_id["pilot_C_seed42"]["plan_fingerprint"])
            self.assertGreater(by_id["pilot_C_seed42"]["directions_covered"], by_id["pilot_B_seed42"]["directions_covered"])
            self.assertEqual(by_id["pilot_C_seed42"]["directions_covered"], 30)
            # BUG-04: Arm A has paired=False & indexed_shards=[]; Arms B/C/D have indexed_shards!
            self.assertFalse(by_id["pilot_A_seed42"]["paired"])
            self.assertEqual(by_id["pilot_A_seed42"]["indexed_shards"], [])
            self.assertEqual(len(by_id["pilot_B_seed42"]["indexed_shards"]), 1)
            self.assertEqual(len(by_id["pilot_C_seed42"]["indexed_shards"]), 1)
            self.assertEqual(len(by_id["pilot_D_seed42"]["indexed_shards"]), 1)
            # Arm A gets measured BOS/END compensation tokens (> 0)
            self.assertGreater(by_id["pilot_A_seed42"]["effective_total_tokens"], 1_000_000)
            self.assertEqual(by_id["pilot_B_seed42"]["effective_total_tokens"], 1_000_000)
            # Portable commands use 'python3', forward --seed & mandatory CLKT eval flags (BUG-18/29)
            cmd_c = by_id["pilot_C_seed42"]["cmd"]
            self.assertEqual(cmd_c[0], "python3")
            self.assertIn("--seed", cmd_c)
            self.assertIn("--clkt_eval_probes", cmd_c)
            self.assertIn("--clkt_eval_unseen", cmd_c)
            self.assertIn("--clkt_eval_out", cmd_c)
            # Isolated corpus & eval output directories per arm
            self.assertEqual(len({r["corpus_dir"] for r in suite["runs"]}), 8)
            self.assertEqual(len({r["eval_out_dir"] for r in suite["runs"]}), 8)

    def test_bug28_auto_resume_keeps_experiment_fingerprint_and_requires_passed_gate(self):
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))
        import audit_crosslingual_leakage as acl
        import build_crosslingual_holdout as bch
        from llm_data_pipeline.mixing.crosslingual import render_pair, write_indexed_shard
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            facts = bch.load_jsonl_facts(ROOT / "eval_data/clkt/fixtures/manual_fictional_facts.jsonl")
            s = bch.assign_source(bch.group_facts(facts), seed=42)
            bch.write_splits(*s, eval_out=root / "eval", train_out=root / "train", manifest_out=root / "manifests", seed=42)
            txt, toff = render_pair("en", "ja", "Water boils at 100 C.", "水は100度で沸騰します。", task="parallel")
            stxt, sidx = root / "train/mixed/p.txt", root / "indexes/p.idx.jsonl"
            write_indexed_shard([{"record_id": "r1", "group_id": "g1", "domain": "science", "task": "parallel",
                                  "src_lang": "en", "tgt_lang": "ja", "target_byte_offset": toff, "text": txt}], stxt, sidx)
            audit_p = root / "audit.json"
            acl.run_full_audit(root / "train", root / "eval/probes.jsonl", root / "eval/unseen.jsonl",
                               exposures_path=root / "manifests/exposures.jsonl", out_report=audit_p)
            compiled = ccp.compile_plan(
                cfg, alignment_pct=5, pilot_tokens=1_000_000, seed=42,
                indexed_shards=[{"text_path": str(stxt), "index_path": str(sidx)}],
                leakage_audit_report=str(audit_p),
            )
            mpath = root / "m.json"
            mpath.write_text(json.dumps(compiled), encoding="utf-8")
            ckpt = root / "ckpt"
            base_cmd = [
                sys.executable, "-B", "scripts/train_pipeline.py",
                "--stages", "pretrain", "--data_dir", str(root / "train"),
                "--clkt_manifest", str(mpath), "--max_tokens", "1000000", "--seed", "42",
                "--clkt_eval_probes", str(root / "eval/dev_probes.jsonl"),
                "--clkt_eval_unseen", str(root / "eval/unseen.jsonl"),
                "--clkt_eval_out", str(root / "eval_out"),
                "--checkpoint_dir", str(ckpt), "--dry_run",
            ]
            # Run 1: fresh directory (no --resume)
            r1 = subprocess.run(base_cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
            rj1 = json.loads((ckpt / "run_pretrain.json").read_text(encoding="utf-8"))
            self.assertFalse(rj1["resume_enabled"])
            fp1 = rj1["experiment_fingerprint"]

            # Create placeholder train_state.txt + final ckpt + fingerprint (NO gate yet!) -> auto-resume active
            (ckpt / "train_state.txt").write_text("step=10\n", encoding="utf-8")
            (ckpt / "ckpt_pretrain_final.safetensors").write_bytes(b"FINAL")
            (ckpt / "run_fingerprint_pretrain.txt").write_text(fp1 + "\n", encoding="utf-8")
            r2 = subprocess.run(base_cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
            rj2 = json.loads((ckpt / "run_pretrain.json").read_text(encoding="utf-8"))
            self.assertTrue(rj2["resume_enabled"])
            self.assertEqual(rj2["experiment_fingerprint"], fp1)
            self.assertNotIn("[SKIP]", r2.stdout)  # missing clkt_gate_final.txt MUST NOT skip!

            # Failed gate MUST NOT skip
            (ckpt / "clkt_gate_final.txt").write_text("status=failed_threshold\nrc=4\n", encoding="utf-8")
            r2b = subprocess.run(base_cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertNotIn("[SKIP]", r2b.stdout)

            # Passed marker WITHOUT gate report (summary.json) + raw matching outputs MUST NOT skip (PLAN_03 §4)
            (ckpt / "clkt_gate_final.txt").write_text("status=passed\nrc=0\n", encoding="utf-8")
            r2c = subprocess.run(base_cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertNotIn("[SKIP]", r2c.stdout)

            # Complete gate report + raw matching outputs for current checkpoint SHA-256 -> [SKIP] triggers!
            from llm_data_pipeline.common.clkt_schema import file_sha256
            from eval_crosslingual_transfer import GRADER_VERSION
            ev_final = root / "eval_out" / "final"
            ev_final.mkdir(parents=True, exist_ok=True)
            ckpt_sha = file_sha256(ckpt / "ckpt_pretrain_final.safetensors")
            (ev_final / "predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-001", "tgt_lang": "en", "eval_cache_key": "ck1", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            (ev_final / "unseen_predictions.jsonl").write_text(
                json.dumps({"fact_id": "sf-011", "tgt_lang": "en", "eval_cache_key": "ck1", "status": "ok"}) + "\n",
                encoding="utf-8",
            )
            (ev_final / "matrix.csv").write_text(
                "src,tgt,n\n" + "".join(f"en,ja,{i}\n" for i in range(30)),
                encoding="utf-8",
            )
            (ev_final / "summary.json").write_text(
                json.dumps({
                    "gate_status": "passed",
                    "gate_exit_code": 0,
                    "technical_ok": True,
                    "grader_version": GRADER_VERSION,
                    "meta": {
                        "checkpoint_sha256": ckpt_sha,
                        "eval_cache_key": "ck1",
                        "unseen_eval_cache_key": "ck1",
                        "unseen": str(root / "eval/unseen.jsonl"),
                        "grader_version": GRADER_VERSION,
                    },
                }),
                encoding="utf-8",
            )
            (ckpt / "clkt_gate_final.txt").write_text(
                f"status=passed\nrc=0\nout_dir={ev_final}\ncheckpoint_sha256={ckpt_sha}\n",
                encoding="utf-8",
            )
            r3 = subprocess.run(base_cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r3.returncode, 0, r3.stdout + r3.stderr)
            self.assertIn("[SKIP]", r3.stdout)
            rj3 = json.loads((ckpt / "run_pretrain.json").read_text(encoding="utf-8"))
            self.assertEqual(rj3["experiment_fingerprint"], fp1)

            # Mutating checkpoint bytes invalidates cached gate (stale checkpoint MUST NOT skip!)
            (ckpt / "ckpt_pretrain_final.safetensors").write_bytes(b"FINAL_UPDATED")
            r3_stale = subprocess.run(base_cmd, cwd=str(ROOT), capture_output=True, text=True)
            self.assertNotIn("[SKIP]", r3_stale.stdout)
            (ckpt / "ckpt_pretrain_final.safetensors").write_bytes(b"FINAL")

            # Changing an experiment parameter (--lr) changes fingerprint & does NOT skip!
            r4 = subprocess.run(base_cmd + ["--lr", "3e-4"], cwd=str(ROOT), capture_output=True, text=True)
            self.assertEqual(r4.returncode, 0, r4.stdout + r4.stderr)
            self.assertNotIn("[SKIP]", r4.stdout)
            rj4 = json.loads((ckpt / "run_pretrain.json").read_text(encoding="utf-8"))
            self.assertNotEqual(rj4["experiment_fingerprint"], fp1)

    def test_bug29_launcher_enforces_seed_parity_dev_probes_unseen_and_diagnostic_flag(self):
        cfg = json.loads((ROOT / "llm_data_pipeline/configs/clkt_180b.json").read_text(encoding="utf-8"))
        import audit_crosslingual_leakage as acl
        import build_crosslingual_holdout as bch
        from llm_data_pipeline.mixing.crosslingual import render_pair, write_indexed_shard
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            facts = bch.load_jsonl_facts(ROOT / "eval_data/clkt/fixtures/manual_fictional_facts.jsonl")
            s = bch.assign_source(bch.group_facts(facts), seed=42)
            bch.write_splits(*s, eval_out=root / "eval", train_out=root / "train", manifest_out=root / "manifests", seed=42)
            txt, toff = render_pair("en", "ja", "Water boils at 100 C.", "水は100度で沸騰します。", task="parallel")
            stxt, sidx = root / "train/mixed/p.txt", root / "indexes/p.idx.jsonl"
            write_indexed_shard([{"record_id": "r1", "group_id": "g1", "domain": "science", "task": "parallel",
                                  "src_lang": "en", "tgt_lang": "ja", "target_byte_offset": toff, "text": txt}], stxt, sidx)
            audit_p = root / "audit.json"
            acl.run_full_audit(root / "train", root / "eval/probes.jsonl", root / "eval/unseen.jsonl",
                               exposures_path=root / "manifests/exposures.jsonl", out_report=audit_p)
            compiled = ccp.compile_plan(
                cfg, alignment_pct=5, pilot_tokens=1_000_000, seed=42,
                indexed_shards=[{"text_path": str(stxt), "index_path": str(sidx)}],
                leakage_audit_report=str(audit_p),
            )
            mpath = root / "m.json"
            mpath.write_text(json.dumps(compiled), encoding="utf-8")

            # 1) Seed 99 against seed-42 manifest -> REJECTED!
            r_seed = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(mpath), "--max_tokens", "1000000", "--seed", "99",
                 "--clkt_eval_probes", str(root / "eval/dev_probes.jsonl"),
                 "--clkt_eval_unseen", str(root / "eval/unseen.jsonl"),
                 "--clkt_eval_out", str(root / "ev1"),
                 "--checkpoint_dir", str(root / "c1"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_seed.returncode, 0)
            self.assertIn("manifest seed", r_seed.stdout + r_seed.stderr)

            # 2) Omitting eval flags without --diagnostic_no_eval -> REJECTED!
            r_noeval = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(mpath), "--max_tokens", "1000000", "--seed", "42",
                 "--checkpoint_dir", str(root / "c2"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_noeval.returncode, 0)
            self.assertIn("--clkt_eval_probes", r_noeval.stdout + r_noeval.stderr)

            # 3) Passing test_probes.jsonl (split='test') instead of dev_probes.jsonl -> REJECTED!
            r_test = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(mpath), "--max_tokens", "1000000", "--seed", "42",
                 "--clkt_eval_probes", str(root / "eval/test_probes.jsonl"),
                 "--clkt_eval_unseen", str(root / "eval/unseen.jsonl"),
                 "--clkt_eval_out", str(root / "ev3"),
                 "--checkpoint_dir", str(root / "c3"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_test.returncode, 0)
            self.assertIn("split='dev'", r_test.stdout + r_test.stderr)

            # 4) Explicit --diagnostic_no_eval succeeds & marks promotable=False in run.json
            r_diag = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--data_dir", str(root / "train"),
                 "--clkt_manifest", str(mpath), "--max_tokens", "1000000", "--seed", "42",
                 "--diagnostic_no_eval", "--checkpoint_dir", str(root / "c4"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_diag.returncode, 0, r_diag.stdout + r_diag.stderr)
            rj_diag = json.loads((root / "c4/run_pretrain.json").read_text(encoding="utf-8"))
            self.assertFalse(rj_diag["promotable"])
            self.assertTrue(rj_diag["diagnostic_no_eval"])

    def test_bug18_pilot_suite_token_cap_subset_and_fail_fast_execute(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pilot_cap"
            # 1) Reject suite exceeding combined token cap BEFORE launch/materialization (explicitly fact-free)
            with self.assertRaises(ValueError):
                rcp.build_pilot_suite(
                    ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                    out_root=out,
                    pilot_tokens=5_000_000,
                    seeds=[42, 43, 44],
                    arms=["A", "B", "C", "D"],
                    max_total_suite_tokens=12_500_000,
                    probes_path=ROOT / "eval_data/clkt/probes.jsonl",
                    eval_probes_path=ROOT / "eval_data/clkt/dev_probes.jsonl",
                    unseen_path=ROOT / "eval_data/clkt/unseen.jsonl",
                    exposures_path=None,
                    fact_budget_pct=0.0,
                    fact_max_repeats=0,
                    execute=False,
                )
            self.assertFalse((out / "pilot_suite.json").exists())

            # 2) Subset arms=["A","B"] + fail-fast execute stops immediately when arm A fails (explicitly fact-free)!
            executed_ids = []
            def mock_runner(cmd, run_id):
                executed_ids.append(run_id)
                return 7 if run_id == "pilot_A_seed42" else 0

            suite = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=Path(td) / "pilot_ff",
                pilot_tokens=200_000,
                seeds=[42],
                arms=["A", "B"],
                max_total_suite_tokens=1_000_000,
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                holdout_train_dir=None,
                probes_path=ROOT / "eval_data/clkt/probes.jsonl",
                eval_probes_path=ROOT / "eval_data/clkt/dev_probes.jsonl",
                unseen_path=ROOT / "eval_data/clkt/unseen.jsonl",
                exposures_path=None,
                fact_budget_pct=0.0,
                fact_max_repeats=0,
                execute=True,
                runner_fn=mock_runner,
            )
            self.assertEqual(executed_ids, ["pilot_A_seed42"])
            self.assertEqual(suite["aborted_on_run_id"], "pilot_A_seed42")
            self.assertEqual(suite["failed_exit_code"], 7)
            self.assertEqual(len(suite["runs"]), 1)

    def test_bug19_three_stream_decoupling_fact_parity_and_scaled_arm_a_compensation(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            ev, tr, mf = base / "eval", base / "train", base / "manifests"
            subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/build_crosslingual_holdout.py"),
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
                fact_max_repeats=0,
            )
            out = base / "pilot_bug19"
            suite = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=out,
                pilot_tokens=1_000_000,
                seeds=[42],
                arms=["A", "B", "C", "D"],
                max_total_suite_tokens=6_000_000,
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                filler_docs_per_lang=10,
                execute=False,
                **inputs,
            )
            by_code = {r["code"]: r for r in suite["runs"]}
            # Locked fact_shards & fact_budget_pct MUST be IDENTICAL across A, B, C, D!
            m_by_code = {c: json.loads((ROOT / by_code[c]["manifest_path"]).read_text(encoding="utf-8")) if not Path(by_code[c]["manifest_path"]).is_absolute()
                         else json.loads(Path(by_code[c]["manifest_path"]).read_text(encoding="utf-8"))
                         for c in ("A", "B", "C", "D")}
            for c in ("A", "B", "C", "D"):
                self.assertEqual(m_by_code[c]["fact_budget_pct"], 5.0)
                self.assertEqual(len(m_by_code[c]["fact_shards"]), 6)
                self.assertEqual(m_by_code[c]["pilot_stream_shares_pct"]["facts"], 5.0)
                # Nominal fact target is identical (50,000) across A, B, C, D including Arm A!
                self.assertEqual(m_by_code[c]["budget_totals"]["facts"], 50_000)
            # Only general_filler absorbs 5% -> 10% alignment swap (90% -> 85%), and budget_totals matches 3 streams!
            self.assertEqual(m_by_code["C"]["pilot_stream_shares_pct"], {"facts": 5.0, "alignment": 5.0, "general_filler": 90.0})
            self.assertEqual(m_by_code["D"]["pilot_stream_shares_pct"], {"facts": 5.0, "alignment": 10.0, "general_filler": 85.0})
            self.assertEqual(m_by_code["C"]["budget_totals"], {"facts": 50_000, "alignment": 50_000, "general": 900_000, "knowledge": 0, "code": 0})
            self.assertEqual(m_by_code["D"]["budget_totals"], {"facts": 50_000, "alignment": 100_000, "general": 850_000, "knowledge": 0, "code": 0})
            # Arm A keeps overhead strictly isolated in alignment accounting, not facts or general
            pm_a = m_by_code["A"]["pilot_run"]
            self.assertGreater(pm_a["bos_eos_compensation_tokens"], pm_a["per_pass_bos_eos_overhead_tokens"] * 5)
            self.assertEqual(m_by_code["A"]["budget_totals"]["general"], 900_000)
            self.assertEqual(m_by_code["A"]["budget_totals"]["alignment"], 50_000 + pm_a["bos_eos_compensation_tokens"])
            self.assertEqual(m_by_code["A"]["phases"][0]["bos_eos_overhead_tokens"], pm_a["bos_eos_compensation_tokens"])
            # Identical fact shard text SHA-256 across A, B, C, D!
            fact_hashes_a = [s["text_sha256"] for s in m_by_code["A"]["fact_shards"]]
            for c in ("B", "C", "D"):
                self.assertEqual([s["text_sha256"] for s in m_by_code[c]["fact_shards"]], fact_hashes_a)
            # Independent benign filler prose exists in all 6 language buckets
            cdir_d = Path(by_code["D"]["corpus_dir"])
            for b in ("english", "japanese", "indonesian", "korean", "chinese", "arabic"):
                self.assertTrue((cdir_d / b / "general_filler.txt").is_file())

            # Separate capacity rejection check: 12 small facts with cap=16 CANNOT satisfy 50,000 tokens!
            cap_inputs = dict(inputs, fact_max_repeats=16)
            with self.assertRaises(ValueError):
                rcp.build_pilot_suite(
                    ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                    out_root=base / "pilot_cap_reject",
                    pilot_tokens=1_000_000,
                    seeds=[42],
                    arms=["A"],
                    max_total_suite_tokens=6_000_000,
                    pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                    filler_docs_per_lang=10,
                    execute=False,
                    **cap_inputs,
                )

    def test_plan01_260b_128k_launcher_validation_and_run_json(self):
        import train_pipeline as tp
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rj_path = root / "run_260b.json"

            # 1) Wrong max_tokens rejected for 260b_128k
            r_tok = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "260b_128k",
                 "--max_tokens", "180000000000", "--seq", "4096",
                 "--arch_config", "config_1b_128k.json",
                 "--checkpoint_dir", str(root / "c1"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_tok.returncode, 0)
            self.assertIn("260b_128k requires 260B", r_tok.stdout + r_tok.stderr)

            # 2) Wrong initial --seq rejected for 260b_128k
            r_seq = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "260b_128k",
                 "--max_tokens", "260000000000", "--seq", "2048",
                 "--arch_config", "config_1b_128k.json",
                 "--checkpoint_dir", str(root / "c2"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_seq.returncode, 0)
            self.assertIn("4096", r_seq.stdout + r_seq.stderr)

            # 3) Too-small arch_config (32K) rejected for 260b_128k
            r_arch = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "260b_128k",
                 "--max_tokens", "260000000000", "--seq", "4096",
                 "--arch_config", "config_1b.json",
                 "--checkpoint_dir", str(root / "c3"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_arch.returncode, 0)
            self.assertIn("131072", r_arch.stdout + r_arch.stderr)

            # 3b) Empty --arch_config (built-in 32K default) rejected for 260b_128k
            r_empty_arch = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "260b_128k",
                 "--max_tokens", "260000000000", "--seq", "4096",
                 "--arch_config", "",
                 "--checkpoint_dir", str(root / "c3b"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_empty_arch.returncode, 0)
            self.assertIn("131072", r_empty_arch.stdout + r_empty_arch.stderr)

            # 3c) Other *_128k presets and custom >32K specs rejected against 32K config_1b.json
            r_180_32k = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "180b_128k",
                 "--max_tokens", "180000000000", "--seq", "4096",
                 "--arch_config", "config_1b.json",
                 "--checkpoint_dir", str(root / "c3c"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_180_32k.returncode, 0)
            r_cust_64k = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "4096:1000,65536:1000",
                 "--max_tokens", "2000", "--seq", "4096",
                 "--arch_config", "config_1b.json",
                 "--checkpoint_dir", str(root / "c3d"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_cust_64k.returncode, 0)

            small_arch = root / "config_16k.json"
            small_arch.write_text(json.dumps({"max_seq_len": 16384}), encoding="utf-8")
            r_100b_16k = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "100b",
                 "--max_tokens", "100000000000", "--seq", "4096",
                 "--arch_config", str(small_arch),
                 "--checkpoint_dir", str(root / "c3e"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_100b_16k.returncode, 0)
            self.assertIn("32768", r_100b_16k.stdout + r_100b_16k.stderr)

            # 4) Exact 260B + seq=4096 + config_1b_128k.json (including mixed case) succeeds & records resolved identity
            r_mixed = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "260B_128k",
                 "--max_tokens", "260000000000", "--seq", "4096", "--batch_size", "4",
                 "--arch_config", "config_1b_128k.json",
                 "--checkpoint_dir", str(root / "c4m"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_mixed.returncode, 0, r_mixed.stdout + r_mixed.stderr)

            r_ok = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--curriculum", "260b_128k",
                 "--max_tokens", "260000000000", "--seq", "4096", "--batch_size", "4",
                 "--arch_config", "config_1b_128k.json",
                 "--run_json", str(rj_path),
                 "--checkpoint_dir", str(root / "c4"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            rj = json.loads(rj_path.read_text(encoding="utf-8"))
            self.assertEqual(rj["curriculum"], "260b_128k")
            self.assertEqual(rj["ref_batch_size"], 4)
            self.assertEqual(rj["ref_seq_len"], 4096)
            self.assertEqual(rj["arch_max_seq_len"], 131072)
            self.assertTrue(rj["native_curriculum_meta"].endswith("curriculum_run_meta.json"))
            self.assertTrue(callable(tp.build_pretrain_cmd))


if __name__ == "__main__":
    unittest.main()
