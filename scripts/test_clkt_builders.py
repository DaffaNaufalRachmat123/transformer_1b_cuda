#!/usr/bin/env python3
"""test_clkt_builders.py — Offline tests for P2 alignment builders, scrubbers, and indexed shards (P2.08).

Run with:
    python3 -m unittest discover -s scripts -p "test_clkt_builders.py"
"""

from __future__ import annotations

import collections
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import ALL_30_DIRECTIONS, LANGS  # noqa: E402
from llm_data_pipeline.mixing.crosslingual import (  # noqa: E402
    check_numbers_preserved,
    check_split_integrity,
    choose_edge,
    compute_direction_deficits,
    crossic_pt_phase_spec,
    read_indexed_record,
    render_crossic_pt_chunks,
    render_pair,
    valid_edges,
    write_indexed_shard,
)
import build_crosslingual_bridges_6lang as bridges  # noqa: E402
import filter_parallel_labse as labse_flt  # noqa: E402
import clean_dedup_corpus_180b as c180  # noqa: E402
import audit_crosslingual_leakage as acl  # noqa: E402
import build_crosslingual_holdout as bch  # noqa: E402


class TestP2DirectedMixingAndDeficits(unittest.TestCase):
    def test_parallel_never_synthesizes_transitive_edge_and_reports_deficit(self):
        texts = {
            "en": "Water boils at 100 degrees Celsius.",
            "ja": "水は摂氏100度で沸騰します。",
            "ar": "يغلي الماء عند 100 درجة مئوية.",
        }
        # Only EN<->JA and EN<->AR were validated; JA->AR must NOT be invented!
        v_edges = valid_edges(texts, "parallel", validated_pairs=[("en", "ja"), ("ja", "en"), ("en", "ar"), ("ar", "en")])
        self.assertNotIn(("ja", "ar"), v_edges)
        self.assertNotIn(("ar", "ja"), v_edges)
        self.assertIn(("ja", "en"), v_edges)

        target = {e: 1 for e in ALL_30_DIRECTIONS}
        delivered = {}
        rng = random.Random(42)
        group_counts = {}
        for _ in range(4):
            e = choose_edge(texts, v_edges, target, delivered, rng, group_id="g1", group_counts=group_counts, max_group_repeats=4)
            self.assertIsNotNone(e)
            delivered[e] = delivered.get(e, 0) + 1
            group_counts["g1"] = group_counts.get("g1", 0) + 1

        # 5th attempt hits repeat cap -> None
        self.assertIsNone(choose_edge(texts, v_edges, target, delivered, rng, group_id="g1", group_counts=group_counts, max_group_repeats=4))
        deficits = compute_direction_deficits(target, delivered)
        self.assertEqual(deficits["ja->ar"]["deficit"], 1)
        self.assertEqual(deficits["en->ja"]["deficit"], 0)

    def test_comparable_and_anchor_never_emit_translate_tag(self):
        txt_comp, off_c = render_pair("zh", "ar", "光合作用是植物将光能转化为化学能的过程。", "التمثيل الضوئي عملية حيوية مهمة في النباتات.", task="comparable")
        self.assertNotIn("<|translate|>", txt_comp)
        self.assertIn("[ZH]", txt_comp)
        self.assertIn("[AR]", txt_comp)
        self.assertGreater(off_c, 0)

        txt_anc, _ = render_pair("ko", "id", "지구", "Bumi", task="anchor")
        self.assertNotIn("<|translate|>", txt_anc)
        self.assertIn("<|lang_ko|>", txt_anc)
        self.assertIn("<|lang_id|>", txt_anc)

    def test_labse_numeric_mismatch_quarantined(self):
        self.assertTrue(check_numbers_preserved("The river is 1,840 km long.", "يبلغ طول النهر ١٨٤٠ كيلومتراً."))
        self.assertFalse(check_numbers_preserved("The river is 1840 km long.", "The river is 2840 km long."))
        meta = labse_flt.validate_parallel_pair(
            "Mount Alvor is 4725 meters high.",
            "アルヴォール山の標高は4925メートルです。",
            score=0.96, src_lang="en", tgt_lang="ja", threshold=0.70,
        )
        self.assertEqual(meta["status"], "quarantined_number_mismatch")
        self.assertFalse(meta["numbers_match"])

    def test_split_integrity_rejects_reversed_cross_split_pair(self):
        recs = [
            {"record_id": "r1", "group_id": "wd:Q2", "split": "train", "src_lang": "en", "tgt_lang": "ja"},
            {"record_id": "r2", "group_id": "wd:Q2", "split": "test", "src_lang": "ja", "tgt_lang": "en"},
        ]
        errs = check_split_integrity(recs)
        self.assertTrue(any("cross_split_group_leak" in e for e in errs))


class TestP2WikidataAnchorsScrubberAndIndexedShard(unittest.TestCase):
    def test_wikidata_anchors_accounting_and_qid_guard(self):
        fixture_lines = [
            json.dumps({"qid": "Q2", "domain": "science", "labels": {"en": "Earth", "ja": "地球", "id": "Bumi", "ko": "지구", "zh": "地球", "ar": "الأرض"}}),
            json.dumps({"qid": "INVALID_NO_QID", "domain": "science", "labels": {"en": "Earth", "ja": "地球"}}),
            json.dumps({"qid": "Q999", "suite": "global-mmlu", "domain": "science", "labels": {"en": "MMLU Q", "ja": "MMLU質問"}}),
            json.dumps({"qid": "Q42", "domain": "science", "labels": {"en": "SingleOnly"}}),
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            dump = root / "wd.jsonl"
            dump.write_text("\n".join(fixture_lines) + "\n", encoding="utf-8")
            staging = root / "staging" / "bridges.jsonl"
            stats = bridges.build_wikidata_anchors(root / "corpus", dump, staging_out=staging, seed=42)
            # Invariant: input == accepted + rejected + quarantined
            self.assertEqual(stats["input"], stats["accepted"] + stats["rejected"] + stats["quarantined"])
            self.assertEqual(stats["accepted"], 1)
            self.assertEqual(stats["quarantined"], 1)  # missing valid QID
            self.assertEqual(stats["rejected"], 2)     # denied suite + single-lang
            out_txt = (root / "corpus" / "mixed" / "wikidata_anchors_6lang.txt").read_text(encoding="utf-8")
            self.assertNotIn("<|translate|>", out_txt)

    def test_scrub_parallel_single_pair_zh_ar_and_idempotency(self):
        counters = collections.Counter()
        doc, _ = render_pair(
            "zh", "ar",
            "在现代物理学中，光速在真空中是一个基本常数，约为每秒三十万公里。",
            "في الفيزياء الحديثة، تُعد سرعة الضوء في الفراغ ثابتاً أساسياً يبلغ نحو ثلاثمائة ألف كيلومتر في الثانية.",
            task="parallel",
        )
        once = c180.scrub_parallel_doc(doc, counters, single_record_mode=True)
        self.assertIsNotNone(once)
        self.assertIn("[ZH]", once)
        self.assertIn("[AR]", once)
        twice = c180.scrub_parallel_doc(once, counters, single_record_mode=True)
        self.assertEqual(once, twice)

        # Anchor must pass untouched through task="anchor"
        anc, _ = render_pair("en", "ja", "Earth", "地球", task="anchor")
        self.assertEqual(c180.scrub_parallel_doc(anc, counters, task="anchor"), anc)

    def test_indexed_shard_random_seek_and_post_export_audit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Build clean holdout first
            facts = bch.load_jsonl_facts(ROOT / "eval_data" / "clkt" / "fixtures" / "manual_fictional_facts.jsonl")
            s = bch.assign_source(bch.group_facts(facts), seed=42)
            bch.write_splits(*s, eval_out=root / "eval", train_out=root / "train", manifest_out=root / "manifests", seed=42)

            # Build indexed shard covering all 30 directions (benign sentences)
            sample_by_lang = {
                "en": "Water boils at one hundred degrees Celsius at sea level.",
                "ja": "海面気圧において水は摂氏百度で沸騰します。",
                "id": "Pada permukaan laut air mendidih pada suhu seratus derajat Celsius.",
                "ko": "해수면 기압에서 물은 섭씨 백 도에서 끓습니다.",
                "zh": "在海平面气压下，水在摄氏一百度沸腾。",
                "ar": "يغلي الماء عند مستوى سطح البحر عند درجة مئة مئوية.",
            }
            recs = []
            for idx, (a, b) in enumerate(ALL_30_DIRECTIONS):
                txt, tgt_off = render_pair(a, b, sample_by_lang[a], sample_by_lang[b], task="parallel")
                recs.append({
                    "record_id": f"par:{idx:02d}",
                    "group_id": f"grp:boiling:{idx:02d}",
                    "source_id": "fixture:boiling",
                    "domain": "science",
                    "task": "parallel",
                    "split": "train",
                    "src_lang": a,
                    "tgt_lang": b,
                    "target_byte_offset": tgt_off,
                    "text": txt,
                })

            shard_txt = root / "train" / "mixed" / "clkt_30dir.txt"
            shard_idx = root / "indexes" / "clkt_30dir.idx.jsonl"  # outside corpus_root!
            info = write_indexed_shard(recs, shard_txt, shard_idx)
            self.assertEqual(info["records"], 30)
            self.assertEqual(len(info["by_direction"]), 30)

            # Random byte-seek reconstruction matches exact UTF-8 text & checksum
            idx_rows = [json.loads(ln) for ln in shard_idx.read_text(encoding="utf-8").splitlines() if ln.strip()]
            self.assertEqual(len(idx_rows), 30)
            rng = random.Random(7)
            for pos in rng.sample(range(30), 10):
                reconstructed = read_indexed_record(shard_txt, idx_rows[pos])
                self.assertEqual(reconstructed, recs[pos]["text"])

            # Post-export leakage audit across full train corpus (including the new indexed shard!)
            rep = acl.run_full_audit(
                corpus_root=root / "train",
                probes_path=root / "eval" / "probes.jsonl",
                unseen_path=root / "eval" / "unseen.jsonl",
                exposures_path=root / "manifests" / "exposures.jsonl",
            )
            self.assertTrue(rep["passed"], rep)


class TestCrossICPTChunkingAndPhaseSpecs(unittest.TestCase):
    def test_phase_specs_respect_swa_window_across_4k_to_128k(self):
        for seq in (4096, 8192, 16384, 32768, 65536, 131072):
            spec = crossic_pt_phase_spec(seq, swa_window=2048)
            self.assertLessEqual(spec["chunk_tokens"], 1024)
            self.assertLess(spec["max_total_tokens"], seq)
            self.assertGreaterEqual(spec["max_langs"], 2)

    def test_render_crossic_pt_chunks_zero_translate_and_swa_bound(self):
        # Multi-paragraph comparable texts (with an injected stray <|translate|> to test defensive strip)
        texts = {
            "ko": ("광합성은 식물이 빛 에너지를 화학 에너지로 바꾸는 과정입니다. " * 18)
                  + "\n\n"
                  + ("엽록체 내부에서 이산화탄소와 물이 포도당과 산소로 전환됩니다. " * 18),
            "id": ("Fotosintesis adalah proses tumbuhan mengubah energi cahaya menjadi energi kimia. <|translate|> " * 18)
                  + "\n\n"
                  + ("Di dalam kloroplas, karbon dioksida dan air diubah menjadi glukosa dan oksigen. " * 18),
        }
        rendered, meta = render_crossic_pt_chunks(texts, ["ko", "id"], chunk_tokens=200, max_total_tokens=2000)
        self.assertNotIn("<|translate|>", rendered)
        self.assertFalse(meta["has_translate_tag"])
        self.assertEqual(meta["emitted_langs"], ["ko", "id"])
        self.assertGreater(meta["target_byte_offset"], 0)
        self.assertGreaterEqual(meta["n_chunks"], 4)
        # Adjacent cross-lingual chunks must stay well inside swa_window=2048
        self.assertLess(meta["max_adjacent_cross_lang_span_tokens"], 1024)
        # Verify emitted_blocks preserves every paragraph cleanly without dropping multi-paragraph blocks
        self.assertEqual(len(meta["emitted_blocks"]), meta["n_chunks"])
        for lg, body in meta["emitted_blocks"]:
            self.assertIn(lg, ("ko", "id"))
            self.assertNotIn("<|translate|>", body)
            self.assertIn(body, rendered)

    def test_crossicpt_180b_and_220b_configs_valid(self):
        for cfg_name in ("clkt_180b_crossicpt.json", "clkt_220b_crossicpt.json"):
            cfg = json.loads((ROOT / "llm_data_pipeline" / "configs" / cfg_name).read_text(encoding="utf-8"))
            self.assertTrue(cfg["crossic_pt_policy"]["zero_synthetic_translation"])
            self.assertTrue(cfg["crossic_pt_policy"]["forbid_translate_tag"])
            self.assertEqual(sum(cfg["phase_pct"]), 100)
            self.assertEqual(len(cfg["context"]), 6)
            self.assertNotIn("parallel", cfg["alignment_subquotas_ratio"])

    def test_dense_unspaced_cjk_markdown_urls_respect_chunk_bound(self):
        dense = "传统的单字节编码：" + "、".join(
            f"[`'iso-8859-{i}'`](https://en.wikipedia.org/wiki/ISO/IEC_8859-{i})" for i in range(1, 45)
        )
        en_txt = "Character encoding maps code points to byte sequences across legacy single-byte pages. " * 25
        with self.assertRaises(ValueError):
            render_crossic_pt_chunks({"zh": dense, "en": en_txt}, ["zh", "en"], chunk_tokens=200, max_total_tokens=1600)
        rendered, meta = render_crossic_pt_chunks({"zh": dense, "en": en_txt}, ["zh", "en"], chunk_tokens=200, max_total_tokens=4000)
        self.assertNotIn("<|translate|>", rendered)
        self.assertLessEqual(meta["max_chunk_tokens"], 220)
        self.assertLess(meta["max_adjacent_cross_lang_span_tokens"], 500)


if __name__ == "__main__":
    unittest.main()
