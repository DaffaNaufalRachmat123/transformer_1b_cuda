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
        compiled = ccp.compile_plan(cfg, alignment_pct=10)
        with tempfile.TemporaryDirectory() as td:
            mpath = Path(td) / "clkt_220b_compiled.json"
            mpath.write_text(json.dumps(compiled), encoding="utf-8")

            # Omitting --max_tokens leaves default 180B -> MUST fail against 220B manifest!
            r_bad = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--clkt_manifest", str(mpath),
                 "--checkpoint_dir", str(Path(td) / "ckpt"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0)
            self.assertIn("conflicts with manifest", r_bad.stdout + r_bad.stderr)

            # Passing explicit --max_tokens 220000000000 succeeds in --dry_run & emits run.json!
            r_ok = subprocess.run(
                [sys.executable, "-B", "scripts/train_pipeline.py",
                 "--stages", "pretrain", "--clkt_manifest", str(mpath),
                 "--max_tokens", "220000000000",
                 "--checkpoint_dir", str(Path(td) / "ckpt"), "--dry_run"],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
            self.assertTrue((Path(td) / "ckpt" / "run_pretrain.json").is_file())

    def test_pilot_suite_a_to_d_isolation_and_bos_eos_compensation(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pilot"
            suite = rcp.build_pilot_suite(
                ROOT / "llm_data_pipeline/configs/clkt_180b.json",
                out_root=out,
                data_dir="sample_data_10mb",
                pilot_tokens=50_000_000,
                seeds=[42, 43],
                estimated_pairs_in_pilot=10_000,
            )
            self.assertEqual(len(suite["runs"]), 8)  # 2 seeds x 4 runs (A,B,C,D)
            by_id = {r["run_id"]: r for r in suite["runs"]}
            # Run A gets +20,000 BOS/END compensation tokens vs Run B
            self.assertEqual(by_id["pilot_A_seed42"]["effective_total_tokens"], 50_020_000)
            self.assertEqual(by_id["pilot_B_seed42"]["effective_total_tokens"], 50_000_000)
            # Isolated run directories
            dirs = {r["run_dir"] for r in suite["runs"]}
            self.assertEqual(len(dirs), 8)


if __name__ == "__main__":
    unittest.main()
