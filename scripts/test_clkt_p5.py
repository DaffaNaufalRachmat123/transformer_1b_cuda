#!/usr/bin/env python3
"""test_clkt_p5.py — Unit & acceptance tests for P5 evidence-QA, SFT QA builder, and decision gate (P5.04-P5.07).

Run with:
    python3 -m unittest discover -s scripts -p "test_clkt_p5.py"
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import LANGS  # noqa: E402
from bpe_reference import BPEReference  # noqa: E402
import eval_ntp_phase  # noqa: E402
import build_crosslingual_qa as bcqa  # noqa: E402
import report_clkt  # noqa: E402


def _make_fact_rows(per_lang: int, src_acc: float, tgt_acc: float) -> list[dict]:
    rows = []
    idx = 0
    for lg in LANGS:
        n_src = int(round(per_lang * src_acc))
        n_tgt = int(round(n_src * tgt_acc))
        for i in range(per_lang):
            src_ok = i < n_src
            tgt_ok = src_ok and (i < n_tgt)
            corr = {l: (src_ok if l == lg else tgt_ok) for l in LANGS}
            rows.append({
                "fact_id": f"f-{idx:04d}",
                "group_id": f"g-{idx:04d}",
                "domain": "science",
                "src_lang": lg,
                "correct": corr,
                "combined_ok": dict(corr),
                "status": {l: "ok" for l in LANGS},
            })
            idx += 1
    return rows


class TestP5EvidenceQAAndSFTBuilder(unittest.TestCase):
    def test_token_accurate_evidence_positions_10_50_90_and_controls(self):
        enc = BPEReference(ROOT / "vocab_10")
        ev = "The archive of Neral-47 opened in 2143."
        q = "ネラル47の資料館は何年に開館しましたか？"
        p10 = eval_ntp_phase.build_clkt_evidence_prompt(ev, q, "en", "ja", seq_len=512, tokenizer=enc, position_frac=0.10, reserve_gen_tokens=64)
        p50 = eval_ntp_phase.build_clkt_evidence_prompt(ev, q, "en", "ja", seq_len=512, tokenizer=enc, position_frac=0.50, reserve_gen_tokens=64)
        p90 = eval_ntp_phase.build_clkt_evidence_prompt(ev, q, "en", "ja", seq_len=512, tokenizer=enc, position_frac=0.90, reserve_gen_tokens=64)
        self.assertFalse(p10["truncated"])
        self.assertFalse(p50["truncated"])
        self.assertFalse(p90["truncated"])
        self.assertLess(p10["evidence_start_token"], p50["evidence_start_token"])
        self.assertLess(p50["evidence_start_token"], p90["evidence_start_token"])

        rem = eval_ntp_phase.build_clkt_evidence_prompt(ev, q, "en", "ja", seq_len=512, tokenizer=enc, mode="removed")
        self.assertNotIn("Neral-47", rem["prompt"])
        swp = eval_ntp_phase.build_clkt_evidence_prompt(ev, q, "en", "ja", seq_len=512, tokenizer=enc, mode="swapped", swapped_evidence="Mount Alvor is 4725 meters high.")
        self.assertIn("Mount Alvor", swp["prompt"])
        self.assertNotIn("Neral-47", swp["prompt"])

    def test_bug12_production_clkt_evidence_mode_reports_positions_and_excludes_truncated(self):
        items = [{
            "id": "ev-001",
            "evidence_lang": "en",
            "question_lang": "ja",
            "evidence": "The archive of Neral-47 opened in 2143.",
            "question": "ネラル47の資料館は何年に開館しましたか？",
            "expected_any": ["2143"],
            "swapped_evidence": "Mount Alvor rises to 4725 meters.",
        }]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rep, rc = eval_ntp_phase.run_clkt_evidence_eval(
                items=items, seq_len=512, vocab_dir="vocab_10", out_dir=out_dir,
                model_path="m.st", config_path="config_1b_128k.json", max_tokens=32,
                infer_fn=lambda prompt, built: ("2143年です。" if "2143" in prompt else "不明です。", [], 0.01),
            )
            self.assertEqual(rc, 0)
            self.assertEqual(rep["eval_type"], "evidence_qa_longctx")
            self.assertEqual(rep["total_cases"], 5)  # 10%, 50%, 90%, removed, swapped
            self.assertEqual(rep["full_length_valid"], 3)
            self.assertEqual(rep["full_length_hits"], 3)
            self.assertEqual(rep["truncated_cases"], 0)
            # Removed and swapped controls did NOT hit
            ctrl = [r for r in rep["results"] if r["mode"] in ("removed", "swapped")]
            self.assertEqual(len(ctrl), 2)
            self.assertTrue(all(not r["gen_hit"] for r in ctrl))
            # Verify separate report files created
            self.assertTrue((out_dir / "clkt_evidence" / "clkt_evidence_seq512_step0.json").is_file())
            self.assertTrue((out_dir / "clkt_evidence" / "clkt_evidence_seq512_step0.md").is_file())

            # Truncated prompt (seq_len=32, reserve=32) MUST NOT count as full_length_valid!
            rep_tr, _ = eval_ntp_phase.run_clkt_evidence_eval(
                items=items, seq_len=32, vocab_dir="vocab_10", out_dir=out_dir / "trunc",
                model_path="m.st", config_path="config_1b_128k.json", max_tokens=32,
                infer_fn=lambda prompt, built: ("2143", [], 0.01),
            )
            self.assertEqual(rep_tr["full_length_valid"], 0)
            self.assertEqual(rep_tr["truncated_cases"], 5)

    def test_bug30_empty_and_whitespace_outputs_incomplete_and_nonzero(self):
        items = [{
            "id": "ev-empty",
            "evidence_lang": "en",
            "question_lang": "ja",
            "evidence": "The archive of Neral-47 opened in 2143.",
            "question": "ネラル47の資料館は何年に開館しましたか？",
            "expected_any": ["2143"],
            "swapped_evidence": "Mount Alvor rises to 4725 meters.",
        }]
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            rep_empty, rc_empty = eval_ntp_phase.run_clkt_evidence_eval(
                items=items, seq_len=512, vocab_dir="vocab_10", out_dir=out_dir / "empty",
                model_path="m.st", config_path="config_1b_128k.json", max_tokens=32,
                infer_fn=lambda prompt, built: ("   \n\t  ", [], 0.01),
            )
            self.assertEqual(rc_empty, 2)
            self.assertEqual(rep_empty["status"], "incomplete")
            self.assertEqual(rep_empty["full_length_valid"], 0)
            self.assertEqual(rep_empty["empty_output_cases"], 5)
            self.assertTrue(all(r["status"] == "incomplete" and not r["counts_as_full_length"] for r in rep_empty["results"]))

    def test_build_crosslingual_qa_blocks_probe_leak_and_validates_mask(self):
        facts = [
            {
                "fact_id": "train-001", "group_id": "g-train-1", "split": "train",
                "statements": {"en": "Water boils at 100 C.", "ja": "水は100度で沸騰します。"},
                "questions": {"en": "At what temp does water boil?", "ja": "水は何℃で沸騰しますか？"},
                "answers": {"en": ["100 C"], "ja": ["100度です。"]},
            },
            {
                "fact_id": "sf-001", "group_id": "ent:neral47", "split": "train",  # forbidden probe ID!
                "statements": {"en": "Neral-47 opened in 2143.", "ja": "ネラル47は2143年に開館。"},
                "questions": {"en": "When?", "ja": "いつ？"},
                "answers": {"en": ["2143"], "ja": ["2143年"]},
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sft_clkt_qa.jsonl"
            stats = bcqa.build_qa_sft(
                train_facts=facts,
                out_jsonl=out,
                vocab_dir=ROOT / "vocab_10",
                forbidden_fact_ids={"sf-001"},
                forbidden_group_ids={"ent:neral47"},
                max_seq=512,
                pairs_per_fact=2,
            )
            self.assertEqual(stats["rejected_split_leak"], 1)
            self.assertEqual(stats["accepted"], 2)
            self.assertGreater(stats["sft_assistant_loss_tokens"], 0)
            rows = [json.loads(ln) for ln in out.read_text(encoding="utf-8").splitlines() if ln.strip()]
            for r in rows:
                self.assertEqual(r["text"].count("<|end|>"), 1)
                self.assertNotEqual(r["fact_id"], "sf-001")


class TestP5DecisionGate(unittest.TestCase):
    def _base_meta(self, label, rows, **kw):
        d = {
            "run_id": label, "label": label, "checkpoint": f"{label}.safetensors",
            "checkpoint_hash": "abc123", "probe_version": "v1",
            "split": "dev", "stage_type": "base", "eval_type": "closed_book",
            "fact_rows": rows, "unseen_leaked": False, "unseen_guess_rate": 0.0,
            "leakage_audit_passed": True, "gpu_hours": 10.0, "cost_usd": 20.0,
        }
        d.update(kw)
        return d

    def test_unseen_leak_forces_hold_even_when_all_scores_rise(self):
        b = self._base_meta("control_5pct", _make_fact_rows(120, 0.9, 0.40))
        c = self._base_meta("cand_10pct", _make_fact_rows(120, 0.95, 0.85), unseen_leaked=True)
        res = report_clkt.decide_scale_gate(b, c, min_known_per_src=100, n_boot=100)
        self.assertEqual(res["decision"], "HOLD")
        self.assertEqual(res["selected_candidate"], "none")

    def test_insufficient_known_facts_returns_inconclusive(self):
        b = self._base_meta("control_5pct", _make_fact_rows(20, 0.9, 0.40))
        c = self._base_meta("cand_10pct", _make_fact_rows(20, 0.9, 0.70))
        res = report_clkt.decide_scale_gate(b, c, min_known_per_src=100, n_boot=100)
        self.assertEqual(res["decision"], "INCONCLUSIVE")

    def test_10pct_not_better_selects_5pct_only_if_control_passes(self):
        b = self._base_meta("control_5pct", _make_fact_rows(120, 0.9, 0.60), control_beats_unpaired=True)
        c = self._base_meta("cand_10pct", _make_fact_rows(120, 0.9, 0.59))
        res = report_clkt.decide_scale_gate(b, c, min_known_per_src=100, n_boot=100)
        self.assertEqual(res["decision"], "GO")
        self.assertEqual(res["selected_candidate"], "control_5pct")

        # If control itself failed unpaired check -> HOLD instead of choosing 5%
        b_bad = self._base_meta("control_5pct", _make_fact_rows(120, 0.9, 0.60), control_beats_unpaired=False)
        res2 = report_clkt.decide_scale_gate(b_bad, c, min_known_per_src=100, n_boot=100)
        self.assertEqual(res2["decision"], "HOLD")

    def test_10pct_beats_5pct_cleanly_selects_10pct_and_writes_decision_md(self):
        b = self._base_meta("control_5pct", _make_fact_rows(120, 0.9, 0.40), cost_usd=100.0)
        c = self._base_meta("cand_10pct", _make_fact_rows(120, 0.9, 0.65), cost_usd=150.0)
        res = report_clkt.decide_scale_gate(b, c, min_known_per_src=100, n_boot=100)
        self.assertEqual(res["decision"], "GO")
        self.assertEqual(res["selected_candidate"], "cand_10pct")
        with tempfile.TemporaryDirectory() as td:
            dec_p = report_clkt.write_decision_markdown(Path(td), res)
            self.assertTrue(dec_p.is_file())
            self.assertIn("GO", dec_p.read_text(encoding="utf-8"))

    def test_mismatched_probe_version_raises(self):
        b = self._base_meta("control_5pct", _make_fact_rows(10, 0.9, 0.40), probe_version="v1")
        c = self._base_meta("cand_10pct", _make_fact_rows(10, 0.9, 0.65), probe_version="v2")
        with self.assertRaises(ValueError):
            report_clkt.decide_scale_gate(b, c)

    def test_bug13_missing_audit_or_unseen_or_control_proof_never_issues_go(self):
        # Missing leakage_audit_passed -> INCONCLUSIVE (NEVER GO!)
        b = self._base_meta("control_5pct", _make_fact_rows(120, 0.9, 0.40))
        c = self._base_meta("cand_10pct", _make_fact_rows(120, 0.9, 0.70))
        del c["leakage_audit_passed"]
        res = report_clkt.decide_scale_gate(b, c, min_known_per_src=100, n_boot=50)
        self.assertEqual(res["decision"], "INCONCLUSIVE")

        # Missing unseen_guess_rate -> INCONCLUSIVE
        c2 = self._base_meta("cand_10pct", _make_fact_rows(120, 0.9, 0.70))
        c2["unseen_guess_rate"] = None
        res2 = report_clkt.decide_scale_gate(b, c2, min_known_per_src=100, n_boot=50)
        self.assertEqual(res2["decision"], "INCONCLUSIVE")

        # Candidate doesn't beat control AND control_beats_unpaired proof missing -> INCONCLUSIVE (not GO!)
        b3 = self._base_meta("control_5pct", _make_fact_rows(120, 0.9, 0.60))
        c3 = self._base_meta("cand_10pct", _make_fact_rows(120, 0.9, 0.59))
        res3 = report_clkt.decide_scale_gate(b3, c3, min_known_per_src=100, n_boot=50)
        self.assertEqual(res3["decision"], "INCONCLUSIVE")


if __name__ == "__main__":
    unittest.main()
