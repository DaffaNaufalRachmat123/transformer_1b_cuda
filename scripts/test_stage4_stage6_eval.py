#!/usr/bin/env python3
"""test_stage4_stage6_eval.py — Comprehensive unit & acceptance tests for Stage 4 & Stage 6 upgrades.

Run with:
    python3 scripts/test_stage4_stage6_eval.py
"""

from __future__ import annotations

import json
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import compile_clkt_plan as ccp  # noqa: E402
import eval_6lang_suite as e6s  # noqa: E402
import eval_dapt_retention as edr  # noqa: E402
import eval_facts as ef  # noqa: E402
import eval_multiskill as em  # noqa: E402
import fetch_crossicpt_wiki_qid as fq  # noqa: E402
from eval_crosslingual_transfer import check_language_compliance  # noqa: E402

LANGS = ("en", "id", "ja", "ko", "zh", "ar")
DOMAINS = ("science", "math", "code", "cybersec", "medicine", "general")


class TestStage4AndStage6Upgrades(unittest.TestCase):
    def test_stage4_crossicpt_configs_and_qid_seeds(self):
        for cfg_rel in (
            "llm_data_pipeline/configs/clkt_180b_crossicpt.json",
            "llm_data_pipeline/configs/clkt_220b_crossicpt.json",
        ):
            cfg = json.loads((ROOT / cfg_rel).read_text(encoding="utf-8"))
            doms = cfg["crossic_pt_policy"]["eligible_domains"]
            self.assertIn("medicine", doms)
            self.assertIn("cybersec", doms)
            plan = ccp.compile_plan(cfg, alignment_pct=10)
            self.assertEqual(plan["total_tokens"], cfg["total_tokens"])

        self.assertIn("medicine", fq.ALL_DOMAINS)
        self.assertIn("cybersec", fq.ALL_DOMAINS)
        for d in ("medicine", "cybersec"):
            seeds = fq.CURATED_DOMAIN_SEEDS[d]
            self.assertGreaterEqual(len(seeds), 30)
            self.assertEqual(len(seeds), len(set(seeds)))
            self.assertEqual([s for s in seeds if fq.is_denied_suite_or_title(s)], [])

    def test_stage6_eval_facts_6lang(self):
        self.assertTrue(ef.attr_ok("capital", "서울은 대한민국의 수도입니다.", "ko"))
        self.assertTrue(ef.attr_ok("capital", "北京是中国的首都。", "zh"))
        self.assertTrue(ef.attr_ok("capital", "الرياض هي عاصمة المملكة.", "ar"))
        self.assertTrue(ef.attr_ok("capital", "Jakarta adalah ibu kota Indonesia.", "id"))
        self.assertTrue(ef.attr_ok("capital", "日本の首都は東京です。", "ja"))
        self.assertTrue(ef.attr_ok("capital", "The capital of France is Paris.", "en"))
        self.assertGreaterEqual(len(ef.tokenize("서울은 대한민국의 수도", "ko")), 3)
        self.assertEqual(len(ef.tokenize("北京是首都", "zh")), 5)
        self.assertEqual(len(ef.tokenize("القاهرة عاصمة مصر", "ar")), 3)

    def test_stage6_eval_multiskill_6lang_and_legacy_compat(self):
        # Legacy SFT turn splitting remains intact
        pr, gd = em.extract_prompt_and_gold(
            {"text": "<|system|>Sys<|user|>Hi<|assistant|>Hello world.<|end|>"}
        )
        self.assertEqual(pr, "<|system|>Sys<|user|>Hi<|assistant|>")
        self.assertEqual(gd, "Hello world.")

        # 6-language scoring + wrong-language detection + Arabic digit normalization + bare-number guard
        s_ar = em.score({"family": "reasoning", "lang": "ar", "gold_answers": ["33"]}, "الإجابة الصحيحة هي ٣٣.", "33")
        self.assertEqual(s_ar["answer_hit"], 1.0)
        self.assertEqual(s_ar["lang_ok"], 1.0)

        s_leak = em.score(
            {"family": "medicine", "lang": "id", "gold_answers": ["insulin"]},
            "The hormone that regulates blood sugar is insulin.",
            "insulin",
        )
        self.assertEqual(s_leak["value_hit"], 1.0)
        self.assertEqual(s_leak["lang_ok"], 0.0)

        s_bare = em.score({"family": "math", "lang": "ko", "gold_answers": ["120"]}, "120", "120")
        self.assertEqual(s_bare["answer_hit"], 1.0)
        self.assertEqual(s_bare["lang_assessed"], 0.0)
        self.assertNotIn("lang_ok", s_bare)

    def test_stage6_eval_data_integrity_570_items(self):
        dom_rows = [json.loads(l) for l in (ROOT / "eval_data/domain_6lang_eval.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        reas_rows = [json.loads(l) for l in (ROOT / "eval_data/multilingual_reasoning_6lang.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ret_rows = [json.loads(l) for l in (ROOT / "eval_data/retention_6lang_heldout.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        ntp_rows = [json.loads(l) for l in (ROOT / "eval_data/ntp_6lang_domains.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

        self.assertEqual(len(dom_rows), 360)
        self.assertEqual(Counter(r["lang"] for r in dom_rows), {lg: 60 for lg in LANGS})
        self.assertEqual(Counter(r["domain"] for r in dom_rows), {d: 60 for d in DOMAINS})
        for r in dom_rows:
            self.assertIn(r["canonical_value"], r["mc_candidates"])
            self.assertEqual(len(set(r["mc_candidates"])), 4)
            self.assertIs(check_language_compliance(r["completion_prompt"], r["lang"]), True)

        self.assertEqual(len(reas_rows), 90)
        self.assertEqual(Counter(r["lang"] for r in reas_rows), {lg: 15 for lg in LANGS})
        for r in reas_rows:
            self.assertIn(r["canonical_value"], r["mc_candidates"])
            self.assertEqual(len(set(r["mc_candidates"])), 4)
            self.assertIs(check_language_compliance(r["completion_prompt"], r["lang"]), True)

        self.assertEqual(len(ret_rows), 72)
        self.assertEqual(Counter((r["domain"], r["lang"]) for r in ret_rows), {(d, lg): 2 for d in DOMAINS for lg in LANGS})
        for r in ret_rows:
            self.assertEqual(r["full_text"], r["prefix"] + r["continuation"])
            self.assertIs(check_language_compliance(r["full_text"], r["lang"]), True)

        self.assertEqual(len(ntp_rows), 48)
        self.assertEqual(Counter(r["domain"] for r in ntp_rows)["medicine"], 6)
        self.assertEqual(Counter(r["lang"] for r in ntp_rows), {lg: 8 for lg in LANGS})

    def test_stage6_dapt_retention_pass_and_forgetting_detection(self):
        passages = edr._load_jsonl(ROOT / "eval_data/retention_6lang_heldout.jsonl")

        # Baseline: ~2.0 nats per token across all 72 passages
        def score_before(pref, cont, row):
            ntok = max(1, len(cont.encode("utf-8")) // 4)
            return (-2.0 * ntok, "ok")

        # Case A: Clean DAPT (improves medicine/cybersec slightly, preserves others)
        def score_after_good(pref, cont, row):
            ntok = max(1, len(cont.encode("utf-8")) // 4)
            rate = 1.85 if row["domain"] in ("medicine", "cybersec") else 2.01
            return (-rate * ntok, "ok")

        # Case B: Catastrophic forgetting on AR and JA (+0.30 nats/tok degradation)
        def score_after_forget(pref, cont, row):
            ntok = max(1, len(cont.encode("utf-8")) // 4)
            rate = 2.35 if row["lang"] in ("ar", "ja") else 1.98
            return (-rate * ntok, "ok")

        before = edr.evaluate_retention_checkpoint(passages, "before.st", "config_1b_128k.json", "vocab_10", score_fn=score_before)
        after_good = edr.evaluate_retention_checkpoint(passages, "after_good.st", "config_1b_128k.json", "vocab_10", score_fn=score_after_good)
        after_bad = edr.evaluate_retention_checkpoint(passages, "after_bad.st", "config_1b_128k.json", "vocab_10", score_fn=score_after_forget)

        comp_good = edr.compare_retention(before, after_good)
        self.assertTrue(comp_good["passed"])
        self.assertEqual(comp_good["status"], "PASS_NO_FORGETTING")
        self.assertEqual(comp_good["flagged_languages"], [])

        comp_bad = edr.compare_retention(before, after_bad)
        self.assertFalse(comp_bad["passed"])
        self.assertEqual(comp_bad["status"], "FAIL_FORGETTING_DETECTED")
        self.assertIn("ar", comp_bad["flagged_languages"])
        self.assertIn("ja", comp_bad["flagged_languages"])

        md = edr.format_retention_markdown(after_bad, comp_bad)
        self.assertIn("FAIL_FORGETTING_DETECTED", md)

        # Regression test: format_retention_markdown MUST NOT crash when a language fails inference (delta_nll=None)
        def score_err_ar(pref, cont, row):
            if row["lang"] == "ar":
                return (float("nan"), "error")
            return (-2.0 * max(1, len(cont.encode("utf-8")) // 4), "ok")
        after_err = edr.evaluate_retention_checkpoint(passages, "after_err.st", "config_1b_128k.json", "vocab_10", score_fn=score_err_ar)
        comp_err = edr.compare_retention(before, after_err)
        self.assertFalse(comp_err["passed"])
        self.assertIn("ar", comp_err["flagged_languages"])
        md_err = edr.format_retention_markdown(after_err, comp_err)
        self.assertIn("N/A", md_err)

    def test_stage6_unified_suite_mc4_greedy_consistency_and_markdown(self):
        dom_rows = e6s._load_jsonl(ROOT / "eval_data/domain_6lang_eval.jsonl")
        reas_rows = e6s._load_jsonl(ROOT / "eval_data/multilingual_reasoning_6lang.jsonl")

        native_templates = {
            "en": "The verified answer is {v}.",
            "id": "Jawaban yang benar adalah {v}.",
            "ja": "正しい答えは{v}です。",
            "ko": "정확한 정답은 {v}입니다.",
            "zh": "这道题目的正确答案是{v}。",
            "ar": "الإجابة الصحيحة لهذه المسألة هي {v}.",
        }

        def mock_mc(prompt, cands, lg, rec):
            canon = rec["canonical_value"]
            return ([-0.2 if c == canon else -4.5 for c in cands], "ok")

        def mock_gen(prompt, lg, rec):
            # Inject 1 intentional language leak on ID in reasoning to verify consistency detector catches it
            if rec["id"] == "reas_01_boxes_id":
                return ("The verified answer is 33.", "ok")
            return (native_templates[lg].format(v=rec["canonical_value"]), "ok")

        dom_res = e6s.evaluate_mc_and_greedy_suite(
            dom_rows, "m.st", "config_1b_128k.json", "vocab_10", score_fn=mock_mc, gen_fn=mock_gen
        )
        reas_res = e6s.evaluate_mc_and_greedy_suite(
            reas_rows, "m.st", "config_1b_128k.json", "vocab_10", score_fn=mock_mc, gen_fn=mock_gen
        )
        self.assertEqual(dom_res["overall"]["mc_acc"], 1.0)
        self.assertEqual(dom_res["overall"]["greedy_acc"], 1.0)
        self.assertEqual(reas_res["overall"]["mc_acc"], 1.0)
        self.assertEqual(reas_res["overall"]["greedy_acc"], 1.0)

        cons = e6s.aggregate_language_consistency([dom_res, reas_res])
        self.assertEqual(cons["overall_total"], 450)
        self.assertEqual(cons["overall_assessed"], 450)
        # 449/450 compliant (only the 1 injected EN-in-ID leak failed!)
        self.assertAlmostEqual(cons["overall_lang_ok_rate"], 449 / 450, places=4)
        self.assertLess(cons["by_language"]["id"]["lang_ok_rate"], 1.0)
        self.assertEqual(cons["by_language"]["ja"]["lang_ok_rate"], 1.0)

        md = e6s.format_suite_markdown({
            "model": "m.st", "config": "config_1b_128k.json", "infer_bin": "scripts/infer_gpu.py",
            "prompt_mode": "completion",
            "pillar2_domain": {k: v for k, v in dom_res.items() if k != "items"},
            "pillar3_reasoning": {k: v for k, v in reas_res.items() if k != "items"},
            "pillar4_consistency": cons,
        })
        self.assertIn("Domain-specific Knowledge (360)", md)
        self.assertIn("Multilingual Reasoning (90)", md)
        self.assertIn("Language Consistency (6 Langs)", md)


if __name__ == "__main__":
    unittest.main(verbosity=2)
