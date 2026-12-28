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
                cfg, alignment_pct=10,
                indexed_shards=[{"text_path": str(stxt), "index_path": str(sidx)}],
                leakage_audit_report=str(audit_p),
            )
            mpath = root / "clkt_220b_compiled.json"
            mpath.write_text(json.dumps(compiled), encoding="utf-8")

            # Omitting --max_tokens leaves default 180B -> MUST fail against 220B manifest!
            r_bad = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--clkt_manifest", str(mpath),
                 "--checkpoint_dir", str(root / "ckpt"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertIn("conflicts with manifest", r_bad.stdout + r_bad.stderr)

            # Passing explicit --max_tokens 220000000000 & --seed 77 succeeds & forwards --seed 77 (BUG-09)!
            r_ok = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--clkt_manifest", str(mpath),
                 "--max_tokens", "220000000000", "--seed", "77",
                 "--checkpoint_dir", str(root / "ckpt"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            rj = json.loads((root / "ckpt/run_pretrain.json").read_text(encoding="utf-8"))
            self.assertIn("--seed", rj["effective_cli"])
            self.assertIn("77", rj["effective_cli"])

            # BUG-04: Paired manifest with empty indexed_shards MUST be blocked by train_pipeline!
            bad_m = dict(compiled)
            bad_m["indexed_shards"] = []
            bad_mp = root / "clkt_no_idx.json"
            bad_mp.write_text(json.dumps(bad_m), encoding="utf-8")
            r_noidx = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--clkt_manifest", str(bad_mp),
                 "--max_tokens", "220000000000",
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
                pilot_tokens=50_000_000,
                seeds=[42, 43],
                pairs_fixture_path=ROOT / "eval_data/clkt/fixtures/pilot_30dir_pairs.jsonl",
                holdout_train_dir=ROOT / "data/clkt/train",
                probes_path=ROOT / "eval_data/clkt/probes.jsonl",
                unseen_path=ROOT / "eval_data/clkt/unseen.jsonl",
                exposures_path=ROOT / "data/clkt/manifests/exposures.jsonl",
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
            self.assertGreater(by_id["pilot_A_seed42"]["effective_total_tokens"], 50_000_000)
            self.assertEqual(by_id["pilot_B_seed42"]["effective_total_tokens"], 50_000_000)
            # Portable commands use 'python3' (not Windows C:\...py.exe) and forward --seed
            self.assertEqual(by_id["pilot_C_seed42"]["cmd"][0], "python3")
            self.assertIn("--seed", by_id["pilot_C_seed42"]["cmd"])
            # Isolated corpus directories per arm
            cdirs = {r["corpus_dir"] for r in suite["runs"]}
            self.assertEqual(len(cdirs), 8)


if __name__ == "__main__":
    unittest.main()
