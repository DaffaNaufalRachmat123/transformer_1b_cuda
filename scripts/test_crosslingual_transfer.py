#!/usr/bin/env python3
"""test_crosslingual_transfer.py — Unit & acceptance tests for P0 & P1 CLKT benchmark/audit/eval (P1.08).

Run with:
    python3 -m unittest discover -s scripts -p "test_crosslingual_transfer.py"
"""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    BOS_ID,
    END_ID,
    LANGS,
    PAD_ID,
    FactKey,
    RecordMeta,
    count_sequence_tokens,
    stable_sha256,
    validate_record,
)
import build_crosslingual_holdout as bch  # noqa: E402
import audit_crosslingual_leakage as acl  # noqa: E402
import eval_crosslingual_transfer as ect  # noqa: E402


class TestP0SchemaAndCounters(unittest.TestCase):
    def test_fact_key_alias_and_qualifier(self):
        amap = {"Neral-47": "ent:neral47", "ネラル47": "ent:neral47", "نيرال-47": "ent:neral47"}
        a = FactKey.from_aliases("Neral-47", "opened", "2143", "v1", amap).fact_id()
        b = FactKey.from_aliases("ネラル47", "opened", "2143", "v1", amap).fact_id()
        c = FactKey.from_aliases("نيرال-47", "opened", "2143", "v2", amap).fact_id()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_token_counters_fixture(self):
        c = count_sequence_tokens([BOS_ID, 500, END_ID, PAD_ID])
        self.assertEqual((c.slot_tokens, c.exposure_tokens, c.loss_tokens), (4, 3, 2))

    def test_validate_record(self):
        rec = RecordMeta(
            record_id="rec:1", group_id="wd:Q2", source_id="wikidata:Q2",
            license="cc0", domain="science", task="anchor", split="train",
            src_lang="en", tgt_lang="ja", quality=1.0, token_count=12,
            content_hash=stable_sha256("Earth"), tokenizer_version="vocab_10",
        )
        ok, errs = validate_record(rec)
        self.assertTrue(ok, errs)
        bad = RecordMeta(
            record_id="rec:2", group_id="wd:Q2", source_id="wikidata:Q2",
            license="cc0", domain="science", task="parallel", split="train",
            src_lang="en", tgt_lang="en", quality=1.0, token_count=12,
            content_hash=stable_sha256("Earth"), tokenizer_version="vocab_10",
        )
        ok2, errs2 = validate_record(bad)
        self.assertFalse(ok2)
        self.assertTrue(any("same_lang" in e for e in errs2))


class TestP1HoldoutAndLeakageAudit(unittest.TestCase):
    def setUp(self):
        self.fixture = ROOT / "eval_data" / "clkt" / "fixtures" / "manual_fictional_facts.jsonl"

    def test_holdout_order_invariance_and_clean_audit(self):
        facts = bch.load_jsonl_facts(self.fixture)
        g1 = bch.group_facts(facts)
        g2 = bch.group_facts(list(reversed(facts)))
        s1 = bch.assign_source(g1, seed=42)
        s2 = bch.assign_source(g2, seed=42)
        self.assertEqual(
            [(r["fact_id"], r["split"], r["src_lang"]) for r in s1[0] + s1[1] + s1[2]],
            [(r["fact_id"], r["split"], r["src_lang"]) for r in s2[0] + s2[1] + s2[2]],
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bch.write_splits(
                *s1,
                eval_out=root / "eval",
                train_out=root / "train",
                manifest_out=root / "manifests",
                seed=42,
            )
            rep = acl.run_full_audit(
                corpus_root=root / "train",
                probes_path=root / "eval" / "probes.jsonl",
                unseen_path=root / "eval" / "unseen.jsonl",
                exposures_path=root / "manifests" / "exposures.jsonl",
            )
            self.assertTrue(rep["passed"], rep)
            self.assertEqual(rep["summary"]["confirmed_leaks"], 0)
            self.assertEqual(rep["summary"]["missing_exposures"], 0)

    def test_leakage_detection_translation_alias_arabic_numeral_and_question(self):
        facts = bch.load_jsonl_facts(self.fixture)
        groups = bch.group_facts(facts)
        dev, test, unseen = bch.assign_source(groups, seed=42)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bch.write_splits(
                dev, test, unseen,
                eval_out=root / "eval",
                train_out=root / "train",
                manifest_out=root / "manifests",
                seed=42,
            )
            probes = dev + test
            target_probe = probes[0]
            other_lang = [lg for lg in LANGS if lg != target_probe["src_lang"]][0]

            # Case 1: Same entity with DIFFERENT relation/value should NOT trigger confirmed leak
            benign_path = root / "train" / other_lang / "benign.txt"
            benign_path.write_text(
                f"{target_probe['entity']} is famous for its silver gardens.\n<|endoftext|>\n",
                encoding="utf-8",
            )
            rep_benign = acl.run_full_audit(
                root / "train", root / "eval" / "probes.jsonl",
                root / "eval" / "unseen.jsonl", root / "manifests" / "exposures.jsonl",
            )
            self.assertTrue(rep_benign["passed"], rep_benign)

            # Case 2: Translated probe statement leaked in another language -> FAIL
            leak_path = root / "train" / other_lang / "leak.txt"
            leak_path.write_text(
                target_probe["statements"][other_lang] + "\n<|endoftext|>\n",
                encoding="utf-8",
            )
            rep_leak = acl.run_full_audit(
                root / "train", root / "eval" / "probes.jsonl",
                root / "eval" / "unseen.jsonl", root / "manifests" / "exposures.jsonl",
            )
            self.assertFalse(rep_leak["passed"])
            self.assertGreaterEqual(rep_leak["summary"]["confirmed_leaks"], 1)
            leak_path.unlink()

            # Case 3: Arabic numeral + alias leak for sf-001 (if in probes/unseen)
            sf1 = [x for x in facts if x["fact_id"] == "sf-001"][0]
            ar_leak = root / "train" / "ar" / "ar_num_leak.txt"
            ar_leak.write_text("افتتح أرشيف نيرال-47 في عام ٢١٤٣.\n<|endoftext|>\n", encoding="utf-8")
            rep_ar = acl.run_full_audit(
                root / "train", root / "eval" / "probes.jsonl",
                root / "eval" / "unseen.jsonl", root / "manifests" / "exposures.jsonl",
            )
            # If sf-001's src_lang happened to be ar, inject into ja instead
            if rep_ar["passed"]:
                ar_leak.unlink()
                ja_leak = root / "train" / "ja" / "ja_num_leak.txt"
                ja_leak.write_text("ネラル47の資料館は二千百四十三年開館。\n<|endoftext|>\n", encoding="utf-8")
                rep_ar = acl.run_full_audit(
                    root / "train", root / "eval" / "probes.jsonl",
                    root / "eval" / "unseen.jsonl", root / "manifests" / "exposures.jsonl",
                )
                ja_leak.unlink()
            else:
                ar_leak.unlink()
            self.assertFalse(rep_ar["passed"])

            # Case 4: Question n-gram leak -> FAIL
            q_leak = root / "train" / "en" / "q_leak.txt"
            q_leak.write_text(target_probe["questions"]["en"] + "\n<|endoftext|>\n", encoding="utf-8")
            rep_q = acl.run_full_audit(
                root / "train", root / "eval" / "probes.jsonl",
                root / "eval" / "unseen.jsonl", root / "manifests" / "exposures.jsonl",
            )
            self.assertFalse(rep_q["passed"])
            self.assertTrue(any(x["reason"] == "eval_question_ngram_leak" for x in rep_q["confirmed_leaks"]))

    def test_structured_allowed_contract(self):
        src_map = {"sf-001": "en"}
        unseen = {"sf-010"}
        denied = {"mmlu"}
        self.assertTrue(acl.allowed({"fact_id": "sf-001", "task": "source_only", "languages": ["en"]}, src_map, unseen, denied))
        self.assertFalse(acl.allowed({"fact_id": "sf-001", "task": "source_only", "languages": ["ja"]}, src_map, unseen, denied))
        self.assertFalse(acl.allowed({"fact_id": "sf-001", "task": "parallel", "languages": ["en", "ja"]}, src_map, unseen, denied))
        self.assertFalse(acl.allowed({"fact_id": "sf-010", "task": "source_only", "languages": ["en"]}, src_map, unseen, denied))
        self.assertFalse(acl.allowed({"fact_id": "other", "suite": " MMLU ", "task": "monolingual", "languages": ["en"]}, src_map, unseen, denied))

    def test_bug01_empty_corpus_diagnostic_and_stale_audit_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_dir = root / "empty"
            empty_dir.mkdir()
            # Empty corpus MUST fail even with require_exposures_present=False
            rep_empty = acl.run_full_audit(
                empty_dir, ROOT / "eval_data/clkt/probes.jsonl",
                ROOT / "eval_data/clkt/unseen.jsonl", require_exposures_present=False,
                out_report=root / "empty_rep.json",
            )
            self.assertFalse(rep_empty["passed"])
            self.assertFalse(rep_empty["eligible_for_training"])
            self.assertIn("empty_or_unreadable_corpus", rep_empty["failure_reasons"])

            # Build real clean holdout
            facts = bch.load_jsonl_facts(self.fixture)
            s = bch.assign_source(bch.group_facts(facts), seed=42)
            bch.write_splits(*s, eval_out=root / "eval", train_out=root / "train", manifest_out=root / "manifests", seed=42)

            # Diagnostic audit (without exposures) CANNOT pass training freshness gate
            acl.run_full_audit(
                root / "train", root / "eval/probes.jsonl", root / "eval/unseen.jsonl",
                out_report=root / "diag.json", require_exposures_present=False,
            )
            ok_d, errs_d = acl.verify_audit_report_freshness(root / "diag.json")
            self.assertFalse(ok_d)
            self.assertTrue(any("eligible" in e for e in errs_d), errs_d)

            # Missing probe in exposures manifest MUST fail
            exp_lines = (root / "manifests/exposures.jsonl").read_text(encoding="utf-8").splitlines()
            (root / "manifests/exposures_partial.jsonl").write_text("\n".join(exp_lines[:-1]) + "\n", encoding="utf-8")
            rep_part = acl.run_full_audit(
                root / "train", root / "eval/probes.jsonl", root / "eval/unseen.jsonl",
                exposures_path=root / "manifests/exposures_partial.jsonl",
            )
            self.assertFalse(rep_part["passed"])
            self.assertGreater(rep_part["summary"]["missing_probe_in_exposures"], 0)

            # Clean audit passes freshness, then editing 1 byte in corpus makes it STALE -> blocked!
            rep_ok = acl.run_full_audit(
                root / "train", root / "eval/probes.jsonl", root / "eval/unseen.jsonl",
                exposures_path=root / "manifests/exposures.jsonl",
                out_report=root / "clean.json",
            )
            self.assertTrue(rep_ok["passed"] and rep_ok["eligible_for_training"])
            ok_live, errs_live = acl.verify_audit_report_freshness(root / "clean.json")
            self.assertTrue(ok_live, errs_live)
            (root / "train/en/extra.txt").write_text("tampered after audit\n<|endoftext|>\n", encoding="utf-8")
            ok_stale, errs_stale = acl.verify_audit_report_freshness(root / "clean.json")
            self.assertFalse(ok_stale)
            self.assertTrue(any("stale_audit_corpus_hash_mismatch" in e for e in errs_stale), errs_stale)


class TestP1EvaluatorAcceptance(unittest.TestCase):
    def test_transfer_matrix_6_of_8_and_zero_denom_na(self):
        # Acceptance criterion (CROSS_LINGUAL.md §2.2 / P1.08):
        # 10 EN facts: 8 correct in EN, 6 of those 8 correct in JA, plus 1 extra correct ONLY in JA
        # -> transfer(EN->JA) == 0.75 (75%), acc_src == 0.80, acc_tgt == 0.70.
        # AR has 0 known -> all 5 directions from AR must be None (N/A).
        rows = []
        for i in range(10):
            en_ok = i < 8
            ja_ok = (i < 6) or (i == 8)  # 6 joint + 1 JA-only = 7 total JA
            rows.append({
                "fact_id": f"f-{i}",
                "group_id": f"g-{i}",
                "domain": "fiction",
                "src_lang": "en",
                "correct": {"en": en_ok, "ja": ja_ok, "id": False, "ko": False, "zh": False, "ar": False},
                "combined_ok": {"en": en_ok, "ja": ja_ok, "id": False, "ko": False, "zh": False, "ar": False},
                "status": {lg: "ok" for lg in LANGS},
            })
        # Add 2 AR facts with 0 correct in AR
        for i in range(2):
            rows.append({
                "fact_id": f"ar-{i}",
                "group_id": f"gar-{i}",
                "domain": "science",
                "src_lang": "ar",
                "correct": {lg: False for lg in LANGS},
                "combined_ok": {lg: False for lg in LANGS},
                "status": {lg: "ok" for lg in LANGS},
            })

        mat = ect.transfer_matrix(rows)
        self.assertEqual(len(mat), 30)
        en_ja = [r for r in mat if r["src"] == "en" and r["tgt"] == "ja"][0]
        self.assertEqual(en_ja["n"], 10)
        self.assertEqual(en_ja["known"], 8)
        self.assertEqual(en_ja["hits"], 6)
        self.assertAlmostEqual(en_ja["transfer"], 0.75)
        self.assertAlmostEqual(en_ja["acc_src"], 0.80)
        self.assertAlmostEqual(en_ja["acc_tgt"], 0.70)

        ar_rows = [r for r in mat if r["src"] == "ar"]
        self.assertEqual(len(ar_rows), 5)
        for r in ar_rows:
            self.assertIsNone(r["transfer"])

    def test_language_compliance_bare_digits_and_multiscript(self):
        # Bare number must NOT auto-pass lang_ok
        self.assertIsNone(ect.check_language_compliance("2143", "ja"))
        self.assertTrue(ect.check_language_compliance("ネラル47の資料館は2143年に開館しました。", "ja"))
        self.assertTrue(ect.check_language_compliance("네랄47 기록관은 2143년에 개관했습니다.", "ko"))
        self.assertTrue(ect.check_language_compliance("涅拉尔47档案馆于2143年开馆。", "zh"))
        self.assertTrue(ect.check_language_compliance("افتتح أرشيف نيرال-47 في عام ٢١٤٣.", "ar"))
        self.assertFalse(ect.check_language_compliance("The archive opened in 2143.", "ja"))

    def test_run_probe_resume_dedup_timeout_and_prompt_leak_flag(self):
        probe = {
            "fact_id": "sf-001",
            "group_id": "ent:neral47",
            "domain": "fiction",
            "src_lang": "en",
            "split": "dev",
            "questions": {
                "en": "When did the archive open?",
                "ja": "ネラル47の資料館は何年に開館しましたか？",
                "id": "Kapan arsip dibuka? (2143)",  # intentional answer-in-prompt test
                "ko": "몇 년에 개관했습니까?",
                "zh": "哪一年开馆？",
                "ar": "في أي عام افتتح؟",
            },
            "answers": {
                "en": ["2143"], "ja": ["2143", "二千百四十三年"], "id": ["2143"],
                "ko": ["2143"], "zh": ["2143"], "ar": ["2143", "٢١٤٣"],
            },
        }
        calls = {"count": 0}

        def mock_infer_pass1(prompt, lg, pr):
            calls["count"] += 1
            if lg == "ko":
                raise TimeoutError("mock timeout")
            if lg == "ja":
                return "ネラル47は二千百四十三年開館しました。", 0.05, "ok"
            if lg == "ar":
                return "افتتح في عام ٢١٤٣.", 0.05, "ok"
            return "The archive opened in 2143.", 0.05, "ok"

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            preds1 = ect.run_probe([probe], out_dir / "predictions.jsonl", "ckpt.st", infer_fn=mock_infer_pass1)
            self.assertEqual(len(preds1), 6)
            self.assertEqual(calls["count"], 6)
            ko_row = [r for r in preds1 if r["tgt_lang"] == "ko"][0]
            self.assertEqual(ko_row["status"], "timeout")
            id_row = [r for r in preds1 if r["tgt_lang"] == "id"][0]
            self.assertTrue(id_row["answer_in_prompt"])
            ja_row = [r for r in preds1 if r["tgt_lang"] == "ja"][0]
            self.assertTrue(ja_row["combined_ok"])
            ar_row = [r for r in preds1 if r["tgt_lang"] == "ar"][0]
            self.assertTrue(ar_row["combined_ok"])

            # Pass 2 resume: should ONLY retry ko (not duplicate the 5 ok rows)
            def mock_infer_pass2(prompt, lg, pr):
                calls["count"] += 1
                return "네랄47 기록관은 2143년에 개관했습니다.", 0.04, "ok"

            preds2 = ect.run_probe([probe], out_dir / "predictions.jsonl", "ckpt.st", infer_fn=mock_infer_pass2, resume=True)
            self.assertEqual(len(preds2), 6)
            self.assertEqual(calls["count"], 7)  # 6 + 1 retry only
            fact_rows = ect.collapse_predictions_to_fact_rows(preds2)
            rep = ect.write_report(out_dir, fact_rows, n_boot=50)
            self.assertEqual(len(rep["matrix"]), 30)
            with (out_dir / "matrix.csv").open(encoding="utf-8") as cfh:
                csv_rows = list(csv.DictReader(cfh))
            self.assertEqual(len(csv_rows), 30)

    def test_bug02_missing_binary_and_zero_denom_gate_status(self):
        import subprocess
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            r = subprocess.run(
                [sys.executable, "-B", "scripts/eval_crosslingual_transfer.py",
                 "--checkpoint", "fake.safetensors",
                 "--probes", "eval_data/clkt/dev_probes.jsonl",
                 "--infer_bin", str(root / "does_not_exist_infer"),
                 "--out", str(root / "out_missing")],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
            s = json.loads((root / "out_missing/summary.json").read_text(encoding="utf-8"))
            self.assertEqual(s["gate_status"], "incomplete")
            self.assertGreater(s["health"]["error_queries"], 0)

            # Valid clean run with 0 known facts -> inconclusive (exit 3), distinct from process error (2)
            probe = json.loads((ROOT / "eval_data/clkt/dev_probes.jsonl").read_text(encoding="utf-8").splitlines()[0])
            preds = ect.run_probe(
                [probe], root / "out_zero/predictions.jsonl", "ckpt.st",
                infer_fn=lambda p, lg, pr: ("I do not know the year in English.", 0.01, "ok"),
                resume=False,
            )
            rep = ect.write_report(root / "out_zero", ect.collapse_predictions_to_fact_rows(preds), predictions=preds, n_boot=20)
            self.assertEqual(rep["gate_status"], "inconclusive")
            self.assertEqual(rep["gate_exit_code"], 3)
            self.assertEqual(rep["health"]["error_queries"], 0)

    def test_bug03_cross_checkpoint_cache_invalidation_even_same_path(self):
        probe = json.loads((ROOT / "eval_data/clkt/dev_probes.jsonl").read_text(encoding="utf-8").splitlines()[0])
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt = root / "ckpt_pretrain.safetensors"
            ckpt.write_bytes(b"CHECKPOINT_A_BYTES")
            calls = {"n": 0}
            def mock_infer(p, lg, pr):
                calls["n"] += 1
                return "The archive opened in 2143.", 0.01, "ok"

            ect.run_probe([probe], root / "preds.jsonl", str(ckpt), infer_fn=mock_infer, resume=True)
            self.assertEqual(calls["n"], 6)
            # Identical checkpoint resume reuses all 6 cached ok rows
            ect.run_probe([probe], root / "preds.jsonl", str(ckpt), infer_fn=mock_infer, resume=True)
            self.assertEqual(calls["n"], 6)
            # Overwriting SAME file path with Checkpoint B bytes MUST invalidate cache & re-run all 6
            ckpt.write_bytes(b"CHECKPOINT_B_DIFFERENT_WEIGHTS")
            ect.run_probe([probe], root / "preds.jsonl", str(ckpt), infer_fn=mock_infer, resume=True)
            self.assertEqual(calls["n"], 12)


if __name__ == "__main__":
    unittest.main()
