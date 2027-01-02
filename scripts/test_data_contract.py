#!/usr/bin/env python3
"""test_data_contract.py — PLAN_02_DATA contract, parity and integration tests.

Run with:
    python3 -B -m unittest discover -s scripts -p "test_data_contract.py"
"""

from __future__ import annotations

import copy
import json
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm_data_pipeline.binary_dataset.index_builder import (  # noqa: E402
    INDEX_ENTRY_FORMAT,
    IndexBuilder,
)
from llm_data_pipeline.binary_dataset.shard_writer import (  # noqa: E402
    SHARD_FORMAT,
    SHARD_HEADER_SIZE,
    SHARD_MAGIC,
    ShardWriter,
    validate_row,
)
from llm_data_pipeline.pipeline_runner import PipelineRunner  # noqa: E402
from llm_data_pipeline.tokenization.encoder import (  # noqa: E402
    APPROVED_ASSET_SHA256,
    RAW_TOKEN_ARRAY_FORMAT,
    TokenizationEncoder,
)
from llm_data_pipeline.tokenization.sequence_packer import (  # noqa: E402
    RAW_V3_ARRAY_FORMAT,
    SequencePacker,
)


EXTRA_TEXTS = [
    "ネラル駅のランタンは青色です。",
    "فانوس محطة نيرال أزرق.",
    "Hi, how can I help you today?",
    "biru",
    "한국어",
    "蓝色",
    "a\r\n😀",
    "e\u0301 a\u0308 n\u0303 \u0915\u094d\u0937",
    "....!!!!????----____====~~~~" * 12,
]

BOUNDARY_IDS = [0, 16, 4, 0, 98303, 4, 15]
BOUNDARY_SEG = [0, 0, 0, 1, 1, 1, -2]


def _load_encoder(**kwargs) -> TokenizationEncoder:
    enc = TokenizationEncoder(**kwargs)
    enc.load_vocab()
    return enc


def _write_config(root: Path, seq_len: int = 64) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(
        (ROOT / "llm_data_pipeline/configs/pretrain.yaml").read_text(encoding="utf-8")
    )
    cfg["pipeline"]["data_root"] = str(root / "raw")
    cfg["pipeline"]["output_root"] = str(root / "out")
    cfg["monitoring"]["log_dir"] = str(root / "logs")
    cfg["tokenization"]["max_seq_len"] = seq_len
    cfg["binary_dataset"]["shard_size_mb"] = 1
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return path


def _trainer_doc_pos_mask(row, tok_bos=0, tok_eos=4, tok_pad=15):
    """Exact mirror of transformer/train_cuda.cu doc_id/pos_id/mask logic."""
    seq_len = len(row)
    doc_ids = [0] * seq_len
    pos_ids = [0] * seq_len
    cur_doc, cur_pos = 0, 0
    for s in range(seq_len):
        tok_cur = row[s]
        if s > 0:
            tok_prev = row[s - 1]
            new_doc = (tok_cur == tok_bos) or (
                tok_prev == tok_eos and tok_cur != tok_eos
            )
            if new_doc:
                cur_doc += 1
                cur_pos = 0
            else:
                cur_pos += 1
        doc_ids[s] = cur_doc
        pos_ids[s] = cur_pos
    mask = [0] * seq_len
    for s in range(seq_len - 1):
        if (
            doc_ids[s] == doc_ids[s + 1]
            and row[s] != tok_pad
            and row[s + 1] != tok_pad
        ):
            mask[s] = 1
    return doc_ids, pos_ids, mask


class DataContract(unittest.TestCase):
    # ── tokenizer / encoder contract ─────────────────────────────────────
    def test_vectors(self):
        e = _load_encoder()
        cases = json.loads((ROOT / "mobile/tokenizer_test_vectors.json").read_text(
            encoding="utf-8"
        ))["cases"]
        self.assertEqual(len(cases), 13)
        for x in cases:
            self.assertEqual(e.ref.encode(x["text"]), x["ids"])
        for text in [
            "ネラル駅のランタンは青色です。",
            "فانوس محطة نيرال أزرق.",
            "Hi, how can I help you today?",
            "biru",
            "한국어",
            "蓝色",
            "a\r\n😀",
        ]:
            ids = e.encode(text)
            self.assertEqual((ids[0], ids[-1]), (0, 4))
            self.assertNotIn(15, ids)
            self.assertEqual(e.decode(ids), text)
            raw = e.encode(text, add_bos=False, add_eos=False)
            self.assertEqual(ids, [0] + raw + [4])
            self.assertEqual(e.decode(raw), text)
        with self.assertRaises(ValueError):
            e.encode("x<|pad|>")
        with self.assertRaisesRegex(ValueError, "doc=bad-doc"):
            e.encode_documents([{"doc_id": "bad-doc", "text": "x<|pad|>"}])

        small = _load_encoder(max_seq_len=3)
        with self.assertRaisesRegex(
            ValueError, r"doc=long-doc: document needs \d+ slots, limit 3"
        ):
            small.encode_documents([{"doc_id": "long-doc", "text": "Hello world"}])
        with self.assertRaisesRegex(ValueError, r"doc=long-bin:"):
            small.encode_to_binary([{"doc_id": "long-bin", "text": "Hello world"}])

        # Unloaded encoder raises RuntimeError cleanly.
        unloaded = TokenizationEncoder()
        with self.assertRaises(RuntimeError):
            unloaded.encode("Hello")
        with self.assertRaises(RuntimeError):
            unloaded.decode([0, 16, 4])

        # Empty/whitespace/non-string input rejected and counted.
        empty_before = e.stats["empty"]
        for bad in ("", "   \n\t ", None):
            with self.assertRaises(ValueError):
                e.encode(bad)
        self.assertEqual(e.stats["empty"], empty_before + 3)

        # Raw little-endian v3 binary arrays (<I) match v10 IDs.
        self.assertEqual(RAW_TOKEN_ARRAY_FORMAT, "raw_uint32_le_v3")
        self.assertEqual(RAW_V3_ARRAY_FORMAT, "raw_uint32_le_v3")
        hello_ids = e.encode("Hello world")
        raw_bins = e.encode_to_binary([{"doc_id": "h1", "text": "Hello world"}])
        self.assertEqual(raw_bins[0], struct.pack(f"<{len(hello_ids)}I", *hello_ids))

        # Swapped assets and tampered native binary hash are rejected.
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            other_dir = tmp / "other"
            other_dir.mkdir()
            shutil.copy2(ROOT / "vocab_10/merges.txt", other_dir / "merges.txt")
            swapped = TokenizationEncoder(
                vocab_path=str(ROOT / "vocab_10/vocab.txt"),
                merges_path=str(other_dir / "merges.txt"),
            )
            with self.assertRaisesRegex(ValueError, "matching vocab.txt and merges.txt"):
                swapped.load_vocab()

            tampered_bpe = tmp / "bpe_v10_bad.bin"
            raw_bpe = bytearray((ROOT / "bpe_v10.bin").read_bytes())
            raw_bpe[-1] ^= 1
            tampered_bpe.write_bytes(raw_bpe)
            bad_hash = TokenizationEncoder(bpe_path=str(tampered_bpe))
            with self.assertRaisesRegex(ValueError, "tokenizer asset hash mismatch"):
                bad_hash.load_vocab()

    def test_boundary(self):
        p = SequencePacker(seq_len=7)
        docs = [{"token_ids": [0, t, 4]} for t in (16, 98303)]
        self.assertEqual(
            p.pack(docs),
            ([[0, 16, 4, 0, 98303, 4, 15]], [[0, 0, 0, 1, 1, 1, -2]]),
        )
        self.assertEqual(
            (p.stats["tokens_used"], p.stats["tokens_wasted"]), (6, 1)
        )
        # Second call on the same packer verifies per-call cumulative deltas.
        rows2, segs2 = p.pack([{"token_ids": [0, 16, 17, 4]}, {"token_ids": [0, 18, 4]}])
        self.assertEqual(rows2, [[0, 16, 17, 4, 0, 18, 4]])
        self.assertEqual(segs2, [[0, 0, 0, 0, 1, 1, 1]])
        self.assertEqual(
            (p.stats["tokens_used"], p.stats["tokens_wasted"]), (13, 1)
        )
        with self.assertRaises(ValueError):
            p.pack([{"token_ids": [0] + [16] * 6 + [4]}])

        # Verify NFD ordering (next-fit decreasing) and little-endian pack_to_binary.
        nfd = SequencePacker(seq_len=7)
        nfd_rows, nfd_segs = nfd.pack([
            {"token_ids": [0, 20, 4]},
            {"token_ids": [0, 16, 17, 4]},
            {"token_ids": [0, 21, 4]},
            {"token_ids": [0, 18, 19, 4]},
        ])
        self.assertEqual(len(nfd_rows), 3)
        self.assertEqual(nfd_rows[0], [0, 16, 17, 4, 15, 15, 15])
        self.assertEqual(nfd_rows[1], [0, 18, 19, 4, 0, 20, 4])
        self.assertEqual(nfd_rows[2], [0, 21, 4, 15, 15, 15, 15])
        self.assertEqual(nfd_segs[1], [0, 0, 0, 0, 1, 1, 1])

        tb, mb = SequencePacker(seq_len=7).pack_to_binary([{"token_ids": [0, 16, 4]}])
        self.assertEqual(tb, struct.pack("<7I", 0, 16, 4, 15, 15, 15, 15))
        self.assertEqual(mb, struct.pack("<7i", 0, 0, 0, -2, -2, -2, -2))

        # Old unframed input must reject; complete framed docs at S=4 stay whole.
        with self.assertRaises(ValueError):
            SequencePacker(seq_len=4).pack(
                [{"token_ids": [16, 17]}, {"token_ids": [18, 19]}]
            )
        framed = SequencePacker(seq_len=4)
        self.assertEqual(
            framed.pack(
                [
                    {"token_ids": [0, 16, 17, 4]},
                    {"token_ids": [0, 18, 19, 4]},
                ]
            ),
            (
                [[0, 16, 17, 4], [0, 18, 19, 4]],
                [[0, 0, 0, 0], [0, 0, 0, 0]],
            ),
        )
        # Bool/float endpoints and obsolete special IDs / settings must reject.
        with self.assertRaises(ValueError):
            SequencePacker(seq_len=5).pack([{"token_ids": [False, 16, 4.0]}])
        with self.assertRaises(ValueError):
            SequencePacker(seq_len=5, bos_id=0, eos_id=0, pad_id=15).pack(
                [{"token_ids": [0, 16, 0]}]
            )
        with self.assertRaises(ValueError):
            SequencePacker(seq_len=7, document_boundary_marker=True).pack(
                [{"token_ids": [0, 16, 4]}]
            )
        with self.assertRaises(ValueError):
            SequencePacker(seq_len=7, packing_algorithm="first_fit_decreasing").pack(
                [{"token_ids": [0, 16, 4]}]
            )

    # ── native / reference / encoder parity ───────────────────────────────
    def test_native_binary_text_reference_encoder_parity(self):
        if shutil.which("c++") is None:
            self.skipTest("c++ compiler not available")
        helper = r'''
#include "bpe_tokenizer.h"
#include <iostream>
#include <string>
#include <vector>

static std::string unhex(const std::string& h) {
    std::string out;
    out.reserve(h.size() / 2);
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        auto v = [](char c) -> int {
            if (c >= '0' && c <= '9') return c - '0';
            if (c >= 'a' && c <= 'f') return c - 'a' + 10;
            if (c >= 'A' && c <= 'F') return c - 'A' + 10;
            return 0;
        };
        out.push_back(char((v(h[i]) << 4) | v(h[i + 1])));
    }
    return out;
}
static void print_ids(const std::vector<TokenID>& ids) {
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << ids[i];
    }
}
static void print_hex(const std::string& s) {
    static const char* d = "0123456789abcdef";
    for (unsigned char c : s) {
        std::cout << d[c >> 4] << d[c & 15];
    }
}
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    BPEEncoder binary;
    if (!binary.load_binary(argv[1])) return 3;
    BPEEncoder text;
    text.load_vocab(argv[2]);
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        std::string input = unhex(line);
        auto bp = binary.encode(input, false, false);
        auto bw = binary.encode(input, true, true);
        auto tp = text.encode(input, false, false);
        auto tw = text.encode(input, true, true);
        print_ids(bp); std::cout << '\t';
        print_ids(bw); std::cout << '\t';
        print_ids(tp); std::cout << '\t';
        print_ids(tw); std::cout << '\t';
        print_hex(binary.decode(bp, false)); std::cout << '\t';
        print_hex(text.decode(tp, false)); std::cout << '\n';
    }
    return 0;
}
'''
        vectors = json.loads(
            (ROOT / "mobile/tokenizer_test_vectors.json").read_text(encoding="utf-8")
        )["cases"]
        # Explicitly mark which cases contain reserved control tokens rather than
        # inferring dynamically (so ordinary text emitting PAD=15 cannot hide).
        cases_with_kind = [
            (x["text"], any(i < 16 for i in x["ids"]), x["ids"])
            for x in vectors
        ] + [(t, False, None) for t in EXTRA_TEXTS]
        self.assertEqual(sum(1 for _, is_ctrl, _ in cases_with_kind if is_ctrl), 2)
        texts = [t for t, _, _ in cases_with_kind]
        encoder = _load_encoder()
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            cpp = tmp / "native_parity.cpp"
            exe = tmp / "native_parity"
            cpp.write_text(helper, encoding="utf-8")
            build = subprocess.run(
                [
                    "c++", "-O2", "-std=c++17", "-pthread",
                    f"-I{ROOT / 'bpe'}",
                    str(cpp), str(ROOT / "bpe/bpe_tokenizer.cpp"),
                    "-o", str(exe),
                ],
                capture_output=True, text=True,
            )
            if build.returncode != 0:
                self.fail(f"native parity helper build failed:\n{build.stderr}")
            payload = "".join(t.encode("utf-8").hex() + "\n" for t in texts)
            run = subprocess.run(
                [str(exe), str(ROOT / "bpe_v10.bin"), str(ROOT / "vocab_10")],
                input=payload, capture_output=True, text=True,
            )
            if run.returncode != 0:
                self.fail(f"native parity helper failed:\n{run.stderr}")
            lines = run.stdout.splitlines()
            self.assertEqual(len(lines), len(texts))
            for (text, is_control, golden_ids), line in zip(cases_with_kind, lines):
                fields = line.split("\t")
                self.assertEqual(len(fields), 6)
                bp, bw, tp, tw = (
                    [int(x) for x in f.split(",") if x] for f in fields[:4]
                )
                expected = encoder.ref.encode(text, False, False)
                if golden_ids is not None:
                    self.assertEqual(expected, golden_ids, repr(text))
                self.assertEqual(bp, expected, repr(text))
                self.assertEqual(tp, expected, repr(text))
                self.assertEqual(bw, [0] + expected + [4], repr(text))
                self.assertEqual(tw, bw, repr(text))
                if not is_control:
                    self.assertTrue(
                        all(16 <= i < 98304 for i in expected),
                        f"ordinary text emitted reserved/PAD token: {text!r} -> {expected}",
                    )
                    self.assertEqual(bytes.fromhex(fields[4]), text.encode("utf-8"))
                    self.assertEqual(bytes.fromhex(fields[5]), text.encode("utf-8"))
                    self.assertEqual(encoder.encode(text, False, False), expected)
                    self.assertEqual(encoder.encode(text), [0] + expected + [4])
                    self.assertEqual(encoder.decode(encoder.encode(text)), text)
                else:
                    with self.assertRaises(ValueError):
                        encoder.encode(text)

    # ── six-language config and upstream script routing ───────────────────
    def test_six_language_config_and_upstream_routing(self):
        # Verify pretrain.yaml has zero duplicate keys.
        class _UniqueKeyLoader(yaml.SafeLoader):
            pass

        dups = []

        def _construct_mapping(loader, node, deep=False):
            mapping = {}
            for k_node, v_node in node.value:
                k = loader.construct_object(k_node, deep=deep)
                if k in mapping:
                    dups.append((k_node.start_mark.line + 1, k))
                mapping[k] = loader.construct_object(v_node, deep=deep)
            return mapping

        _UniqueKeyLoader.add_constructor(
            yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct_mapping
        )
        cfg = yaml.load(
            (ROOT / "llm_data_pipeline/configs/pretrain.yaml").read_text(
                encoding="utf-8"
            ),
            Loader=_UniqueKeyLoader,
        )
        self.assertEqual(dups, [], f"Duplicate YAML keys in pretrain.yaml: {dups}")

        langs = cfg["language_id"]["target_languages"]
        self.assertEqual(langs, ["en", "id", "ja", "ko", "zh", "ar"])
        routing = cfg["language_id"]["script_routing"]
        self.assertEqual(set(routing["cjk"]), {"ja", "ko", "zh"})
        self.assertEqual(routing["arabic"], ["ar"])

        from llm_data_pipeline.filtering.composition_filter import CompositionFilter
        from llm_data_pipeline.language_id.classifier import LanguageClassifier

        classifier = LanguageClassifier(
            target_languages=set(langs), paragraph_level=False
        )
        kept, rejected = classifier.classify_documents(
            [
                {
                    "doc_id": "ja",
                    "text": "日本語は日本で話されている言語で、ひらがな、カタカナ、漢字があります。",
                },
                {
                    "doc_id": "ko",
                    "text": "한국어는 한반도와 그 주변 지역에서 약 8천만 명이 사용하는 언어입니다.",
                },
                {
                    "doc_id": "zh",
                    "text": "设计赫利俄斯尖塔的建筑师是纳迪娅·达尔维什，她来自一个偏远的村庄。",
                },
                {
                    "doc_id": "ar",
                    "text": "صمّمت نادية درويش برج هيليوس في مدينة بعيدة عن الساحل.",
                },
                {
                    "doc_id": "zh_ar_quote",
                    "text": "这是一段很长的中文技术文章关于计算机科学与人工智能发展历程的介绍，其中提到了阿拉伯语词汇 مرحبا 作为示例说明。" * 2,
                },
            ]
        )
        self.assertEqual(rejected, [])
        by_id = {d["doc_id"]: d for d in kept}
        self.assertEqual(by_id["ja"]["language"], "ja")
        self.assertEqual(by_id["ko"]["language"], "ko")
        self.assertEqual(by_id["zh"]["language"], "zh")
        self.assertEqual(by_id["ar"]["language"], "ar")
        self.assertEqual(by_id["zh_ar_quote"]["language"], "zh")
        # Without FastText loaded, classifier must truthfully report script_heuristic.
        for doc in kept:
            self.assertEqual(doc["language_method"], "script_heuristic")
        self.assertEqual(classifier.stats["classified"]["ja"], 1)
        self.assertEqual(classifier.stats["classified"]["ko"], 1)
        self.assertEqual(classifier.stats["classified"]["zh"], 2)
        self.assertEqual(classifier.stats["classified"]["ar"], 1)

        # CompositionFilter must not fall back to English stopwords for zh/ar.
        cf = CompositionFilter()
        ok_zh, info_zh = cf.check(by_id["zh"]["text"], "zh")
        ok_ar, info_ar = cf.check(by_id["ar"]["text"], "ar")
        self.assertTrue(ok_zh, info_zh)
        self.assertTrue(ok_ar, info_ar)

    # ── shard roundtrip / active mask ────────────────────────────────────
    def test_roundtrip_boundary_and_active_mask(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            writer = ShardWriter(output_dir=td, shard_size_mb=1, seq_len=7)
            paths = writer.write_shards([(BOUNDARY_IDS, BOUNDARY_SEG)], language="en")
            self.assertEqual(len(paths), 1)
            header = writer.read_shard_header(paths[0])
            self.assertEqual(header["version"], 3)
            self.assertEqual(header["magic"], SHARD_MAGIC.hex())
            self.assertEqual(header["seq_len"], 7)
            self.assertEqual(header["n_samples"], 1)
            self.assertEqual(header["shard_idx"], 0)
            json.dumps(header)  # metadata must be JSON serializable

            ids, seg = writer.read_shard_row(paths[0], 0)
            self.assertEqual((ids, seg), (BOUNDARY_IDS, BOUNDARY_SEG))
            self.assertEqual(writer.read_shard_tokens(paths[0], 0), BOUNDARY_IDS)
            iter_header, iter_rows = writer.iter_shard_rows(paths[0])
            self.assertEqual(iter_header["sha256"], header["sha256"])
            self.assertEqual(list(iter_rows), [(BOUNDARY_IDS, BOUNDARY_SEG)])
            with self.assertRaises(TypeError):
                writer.read_shard_row(paths[0], 0.5)
            with self.assertRaises(TypeError):
                writer.read_shard_row(paths[0], False)

            builder = IndexBuilder(output_dir=td, version_prefix="pretrain_v3")
            index_bin, index_json = builder.build(
                {"en": paths}, writer, {"test": True}
            )
            meta = builder.verify_index(index_bin, index_json)
            self.assertEqual(meta["format_version"], 3)
            self.assertEqual(meta["shard_table"], ["en/shard_000000.bin"])
            self.assertEqual(meta["total_sequences"], 1)
            self.assertEqual(meta["total_tokens"], 7)
            self.assertEqual(builder.lookup(0, index_bin), (0, 0))

            # Row 3: compare shard active mask against trainer doc_ids/pos_ids/mask.
            for row_ids, row_seg, expected_active, expected_pos in (
                (BOUNDARY_IDS, BOUNDARY_SEG, [1, 1, 0, 1, 1, 0, 0], [0, 1, 2, 0, 1, 2, 0]),
                ([0, 16, 17, 4, 15, 15, 15], [0, 0, 0, 0, -2, -2, -2], [1, 1, 1, 0, 0, 0, 0], [0, 1, 2, 3, 0, 1, 2]),
                ([0, 16, 4, 0, 17, 4], [0, 0, 0, 1, 1, 1], [1, 1, 0, 1, 1, 0], [0, 1, 2, 0, 1, 2]),
            ):
                active = [
                    int(row_seg[i] >= 0 and row_seg[i] == row_seg[i + 1])
                    for i in range(len(row_seg) - 1)
                ] + [0]
                _, pos_ids, trainer_mask = _trainer_doc_pos_mask(row_ids)
                self.assertEqual(active, expected_active)
                self.assertEqual(trainer_mask, expected_active)
                self.assertEqual(pos_ids, expected_pos)
                for idx, tok in enumerate(row_ids):
                    if tok == 0:
                        self.assertEqual(pos_ids[idx], 0)
            self.assertEqual(ids[4], 98303)

    # ── runner tokenization → binary export / index / ranks ───────────────
    def test_pipeline_export_index_ranks_and_old_export_preserved(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = _write_config(root, seq_len=64)
            runner = PipelineRunner(str(cfg_path))
            docs = [
                {"doc_id": "en-1", "language": "en", "text": "Hello world."},
                {"doc_id": "ja-1", "language": "ja", "text": "日本の首都は東京です。"},
            ]
            runner._current_docs = copy.deepcopy(docs)
            runner._run_tokenization()
            tokenized = copy.deepcopy(runner._current_docs)
            self.assertEqual(sorted(d["language"] for d in tokenized), ["en", "ja"])
            in_mem = {
                d["language"]: (list(d["token_ids"]), list(d["attention_mask"]))
                for d in tokenized
            }
            for d in tokenized:
                self.assertEqual(len(d["token_ids"]), 64)
                self.assertEqual(len(d["attention_mask"]), 64)
                self.assertEqual(d["seq_len"], 64)

            raw_dir = Path(runner.data_root)
            manifest = json.loads(
                (raw_dir / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(manifest["tokenizer_assets"], APPROVED_ASSET_SHA256)
            self.assertEqual(manifest["shard_format"], SHARD_FORMAT)

            runner._run_binary_dataset()
            out = Path(runner.output_root)
            meta = json.loads((out / "index.json").read_text(encoding="utf-8"))
            self.assertEqual(meta["format_version"], 3)
            self.assertEqual(meta["total_sequences"], 2)
            self.assertEqual(meta["total_tokens"], 2 * 64)
            self.assertEqual(meta["languages"], ["en", "ja"])
            self.assertEqual(
                meta["shard_table"],
                ["en/shard_000000.bin", "ja/shard_000000.bin"],
            )
            self.assertEqual(meta["tokenizer_assets"], APPROVED_ASSET_SHA256)
            self.assertEqual(meta["shard_format"], SHARD_FORMAT)
            export_manifest = json.loads(
                (out / "run_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(export_manifest["tokenizer_assets"], APPROVED_ASSET_SHA256)
            self.assertEqual(export_manifest["shard_format"], SHARD_FORMAT)
            self.assertTrue((root / "logs").is_dir())

            writer = ShardWriter(seq_len=64)
            builder = IndexBuilder(str(out))
            self.assertEqual(builder.lookup(0), (0, 0))
            self.assertEqual(builder.lookup(1), (1, 0))
            self.assertEqual(meta["shard_table"][0], "en/shard_000000.bin")
            self.assertEqual(meta["shard_table"][1], "ja/shard_000000.bin")
            for rel, lang in zip(meta["shard_table"], ["en", "ja"]):
                header = writer.read_shard_header(str(out / rel))
                self.assertEqual(
                    (header["language"], header["shard_idx"], header["version"],
                     header["seq_len"]),
                    (lang, 0, 3, 64),
                )

            encoder = _load_encoder()
            for global_idx, lang, text in (
                (0, "en", docs[0]["text"]),
                (1, "ja", docs[1]["text"]),
            ):
                ordinal, offset = builder.lookup(global_idx)
                self.assertEqual(meta["shard_table"][ordinal], f"{lang}/shard_000000.bin")
                ids, seg = writer.read_shard_row(
                    str(out / meta["shard_table"][ordinal]), offset
                )
                self.assertEqual((ids, seg), in_mem[lang])
                self.assertEqual(encoder.decode(ids), text)

            rank0 = set(builder.distributed_assignment(str(out / "index.json"), 2, 0))
            rank1 = set(builder.distributed_assignment(str(out / "index.json"), 2, 1))
            self.assertEqual(rank0, {0})
            self.assertEqual(rank1, {1})
            self.assertTrue(rank0.isdisjoint(rank1))
            self.assertEqual(rank0 | rank1, {0, 1})
            for bad_rank in (-1, 2):
                with self.assertRaises(ValueError):
                    builder.distributed_assignment(
                        str(out / "index.json"), 2, bad_rank
                    )

            old_index_bytes = (out / "index.json").read_bytes()
            old_bin_bytes = (out / "index.bin").read_bytes()
            old_shards = {
                rel: (out / rel).read_bytes() for rel in meta["shard_table"]
            }

            def assert_old_export_intact():
                self.assertEqual((out / "index.json").read_bytes(), old_index_bytes)
                self.assertEqual((out / "index.bin").read_bytes(), old_bin_bytes)
                for rel, data in old_shards.items():
                    self.assertEqual((out / rel).read_bytes(), data)
                self.assertEqual(builder.lookup(0), (0, 0))
                ids, seg = writer.read_shard_row(str(out / meta["shard_table"][0]), 0)
                self.assertEqual((ids, seg), in_mem["en"])

            base_row = next(d for d in tokenized if d["language"] == "en")

            invalid_id = copy.deepcopy(base_row)
            invalid_id["doc_id"] = "bad-id"
            invalid_id["token_ids"][1] = 98304
            width_bad = copy.deepcopy(base_row)
            width_bad["doc_id"] = "bad-width"
            width_bad["token_ids"].append(15)
            width_bad["attention_mask"].append(-2)
            bad_segment = copy.deepcopy(base_row)
            bad_segment["doc_id"] = "bad-seg"
            bad_segment["attention_mask"][0] = 1
            unknown_lang = copy.deepcopy(base_row)
            unknown_lang["doc_id"] = "bad-lang"
            unknown_lang["language"] = "xx"

            for bad_doc in (invalid_id, width_bad, bad_segment, unknown_lang):
                with self.subTest(doc_id=bad_doc["doc_id"]):
                    bad_runner = PipelineRunner(str(cfg_path))
                    bad_runner._current_docs = [bad_doc]
                    with self.assertRaises(Exception):
                        bad_runner._run_binary_dataset()
                    leftovers = [
                        p.name for p in out.parent.iterdir()
                        if p.name.startswith(f".{out.name}.staging-")
                    ]
                    self.assertEqual(leftovers, [])
                    assert_old_export_intact()

    # ── malformed shards / missing files / wrong versions ─────────────────
    def test_malformed_shards_fail_at_owner_and_baseline_stays_readable(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            base.mkdir()
            writer = ShardWriter(output_dir=str(base), shard_size_mb=1, seq_len=7)
            paths = writer.write_shards([(BOUNDARY_IDS, BOUNDARY_SEG)], language="en")
            builder = IndexBuilder(output_dir=str(base), version_prefix="pretrain_v3")
            builder.build({"en": paths}, writer, {"test": True})
            shard_rel = Path("en/shard_000000.bin")

            def fresh_copy(name: str) -> Path:
                dst = root / name
                shutil.copytree(base, dst)
                return dst

            def assert_base_readable():
                b = IndexBuilder(output_dir=str(base))
                self.assertEqual(b.lookup(0), (0, 0))
                ids, seg = ShardWriter(seq_len=7).read_shard_row(
                    str(base / shard_rel), 0
                )
                self.assertEqual((ids, seg), (BOUNDARY_IDS, BOUNDARY_SEG))

            # Body bit flip.
            d = fresh_copy("flip")
            sp = d / shard_rel
            raw = bytearray(sp.read_bytes())
            raw[SHARD_HEADER_SIZE + 4] ^= 1
            sp.write_bytes(raw)
            with self.assertRaises(ValueError):
                IndexBuilder(output_dir=str(d)).lookup(0)
            with self.assertRaises(ValueError):
                ShardWriter(seq_len=7).read_shard_header(str(sp))

            # Missing shard file.
            d = fresh_copy("missing")
            (d / shard_rel).unlink()
            with self.assertRaises(FileNotFoundError):
                IndexBuilder(output_dir=str(d)).lookup(0)
            with self.assertRaises(FileNotFoundError):
                ShardWriter(seq_len=7).read_shard_header(str(d / shard_rel))

            # v2 header.
            d = fresh_copy("v2")
            sp = d / shard_rel
            raw = bytearray(sp.read_bytes())
            struct.pack_into("<I", raw, 8, 2)
            sp.write_bytes(raw)
            with self.assertRaisesRegex(ValueError, "unsupported shard version"):
                ShardWriter(seq_len=7).read_shard_header(str(sp))

            # Truncated trailer and extra trailing bytes.
            d = fresh_copy("trunc")
            sp = d / shard_rel
            sp.write_bytes(sp.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                ShardWriter(seq_len=7).read_shard_header(str(sp))

            d = fresh_copy("extra")
            sp = d / shard_rel
            sp.write_bytes(sp.read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                ShardWriter(seq_len=7).read_shard_header(str(sp))

            # Forged shard with stripped payload_sha256 metadata must reject.
            d = fresh_copy("forged")
            sp = d / shard_rel
            raw = bytearray(sp.read_bytes())
            payload_end = SHARD_HEADER_SIZE + 8 * 7 * 1
            raw[SHARD_HEADER_SIZE + 4] ^= 1
            sp.write_bytes(bytes(raw[:payload_end]) + struct.pack("<I", 2) + b"{}")
            with self.assertRaisesRegex(ValueError, "missing shard payload_sha256"):
                ShardWriter(seq_len=7).read_shard_header(str(sp))

            # IndexBuilder negative checks: empty/mismatched/duplicate/mixed/OOB/traversal.
            ib = IndexBuilder(output_dir=str(base))
            with self.assertRaises(ValueError):
                ib.build({}, writer)
            with self.assertRaises(ValueError):
                ib.build({"en": []}, writer)
            with self.assertRaisesRegex(ValueError, "shard language mismatch"):
                ib.build({"ja": paths}, writer)
            with self.assertRaisesRegex(ValueError, "duplicate shard"):
                ib.build({"en": [paths[0], paths[0]]}, writer)
            with self.assertRaisesRegex(ValueError, "core keys"):
                ib.build({"en": paths}, writer, extra_metadata={"shard_table": []})

            # Mixed shard widths rejected by IndexBuilder.build().
            mixed_dir = root / "mixed_w"
            w7 = ShardWriter(output_dir=str(mixed_dir), shard_size_mb=1, seq_len=7)
            w4 = ShardWriter(output_dir=str(mixed_dir), shard_size_mb=1, seq_len=4)
            p7 = w7.write_shards([(BOUNDARY_IDS, BOUNDARY_SEG)], language="en")
            p4 = w4.write_shards([([0, 16, 17, 4], [0, 0, 0, 0])], language="ja")
            with self.assertRaisesRegex(ValueError, "mixed shard widths"):
                IndexBuilder(output_dir=str(mixed_dir)).build(
                    {"en": p7, "ja": p4}, w7
                )

            # Index lookup/tamper checks: negative, OOB, bool, truncated, bad ordinal, traversal, v2 meta.
            with self.assertRaises(IndexError):
                ib.lookup(-1)
            with self.assertRaises(IndexError):
                ib.lookup(1)
            with self.assertRaises(IndexError):
                ib.lookup(True)

            d = fresh_copy("idx_trunc")
            (d / "index.bin").write_bytes((d / "index.bin").read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError, "short index file"):
                IndexBuilder(output_dir=str(d)).lookup(0)

            d = fresh_copy("idx_oob_ord")
            (d / "index.bin").write_bytes(struct.pack(INDEX_ENTRY_FORMAT, 99, 0))
            with self.assertRaisesRegex(ValueError, "ordinal outside shard table"):
                IndexBuilder(output_dir=str(d)).lookup(0)

            d = fresh_copy("idx_oob_off")
            (d / "index.bin").write_bytes(struct.pack(INDEX_ENTRY_FORMAT, 0, 5))
            with self.assertRaisesRegex(ValueError, "offset outside shard sample count"):
                IndexBuilder(output_dir=str(d)).lookup(0)

            d = fresh_copy("idx_traversal")
            idx_meta = json.loads((d / "index.json").read_text(encoding="utf-8"))
            idx_meta["shard_table"] = ["../base/en/shard_000000.bin"]
            (d / "index.json").write_text(json.dumps(idx_meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "escapes index directory"):
                IndexBuilder(output_dir=str(d)).lookup(0)

            d = fresh_copy("idx_v2")
            idx_meta = json.loads((d / "index.json").read_text(encoding="utf-8"))
            idx_meta["format_version"] = 2
            (d / "index.json").write_text(json.dumps(idx_meta), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported index format version"):
                IndexBuilder(output_dir=str(d)).lookup(0)

            # Multi-shard hard size cap including header + trailer enforced.
            cap_dir = root / "cap"
            w_cap = ShardWriter(output_dir=str(cap_dir), shard_size_mb=1, seq_len=7)
            w_cap.shard_size_bytes = SHARD_HEADER_SIZE + w_cap._trailer_size(None) + 8 * 7
            cap_paths = w_cap.write_shards(
                [(BOUNDARY_IDS, BOUNDARY_SEG), (BOUNDARY_IDS, BOUNDARY_SEG)],
                language="en",
            )
            self.assertEqual(len(cap_paths), 2)
            for cp in cap_paths:
                self.assertLessEqual(Path(cp).stat().st_size, w_cap.shard_size_bytes)

            # Invalid segment and width S+1 are rejected before any file lands.
            bad_out = root / "bad_writer_out"
            w = ShardWriter(output_dir=str(bad_out), shard_size_mb=1, seq_len=7)
            with self.assertRaises(ValueError):
                w.write_shards(
                    [(BOUNDARY_IDS, [0, 1, 0, 1, 1, 1, -2])], language="en"
                )
            with self.assertRaises(ValueError):
                w.write_shards(
                    [(BOUNDARY_IDS + [15], BOUNDARY_SEG + [-2])], language="en"
                )
            with self.assertRaises(TypeError):
                w.write_shards([BOUNDARY_IDS], language="en")
            with self.assertRaises(ValueError):
                w.write_shards([(BOUNDARY_IDS, BOUNDARY_SEG)], language="../escape")
            with self.assertRaises(ValueError):
                validate_row(BOUNDARY_IDS, [0, 0, 0, 1, 1, 1, -2], 6)
            self.assertFalse(bad_out.exists() and any(bad_out.rglob("*")))

            assert_base_readable()

    # ── empty / short stages and runner guards ────────────────────────────
    def test_short_documents_and_runner_guards_never_publish_empty(self):
        from llm_data_pipeline.filtering.length_filter import LengthFilter
        from llm_data_pipeline.filtering.repetition_filter import RepetitionFilter
        from llm_data_pipeline.filtering.composition_filter import CompositionFilter
        from llm_data_pipeline.smoke_test import (
            POSITIVE_SMOKE_DOC_ID,
            POSITIVE_SMOKE_TEXT,
            generate_synthetic_docs,
        )

        self.assertGreater(len(POSITIVE_SMOKE_TEXT), 200)
        self.assertGreater(len(POSITIVE_SMOKE_TEXT.split()), 20)
        synthetic = generate_synthetic_docs(10)
        positive = [
            d for d in synthetic if d.get("doc_id") == POSITIVE_SMOKE_DOC_ID
        ]
        self.assertEqual(len(positive), 1)
        kept = positive
        for flt in (
            LengthFilter(),
            RepetitionFilter(),
            CompositionFilter(),
        ):
            kept, _ = flt.filter_documents(kept)
        self.assertEqual(len(kept), 1)

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            cfg_path = _write_config(root, seq_len=64)
            runner = PipelineRunner(str(cfg_path))

            with self.assertRaises(ValueError):
                runner.run(["not_a_stage"])
            with self.assertRaises(FileNotFoundError):
                runner.run(["tokenization"])

            short_docs = [
                {"doc_id": "short-1", "language": "en", "text": "Too short."}
            ]
            runner._current_docs = short_docs
            with self.assertRaisesRegex(RuntimeError, "0 documents"):
                runner._run_filtering()
            self.assertFalse((Path(runner.data_root) / "filtering.jsonl").exists())
            self.assertFalse((Path(runner.output_root) / "index.json").exists())

            existing = Path(runner.data_root) / "filtering.jsonl"
            existing.write_text('{"doc_id":"old"}\n', encoding="utf-8")
            old = existing.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "0 documents"):
                runner._save_docs([], "filtering")
            self.assertEqual(existing.read_bytes(), old)

            # P2-H1: Unregistered predecessor (missing run_manifest.json entry) MUST be rejected!
            empty_pred = Path(runner.data_root) / "tokenization.jsonl"
            empty_pred.write_text("", encoding="utf-8")
            runner_unreg = PipelineRunner(str(cfg_path))
            with self.assertRaisesRegex(ValueError, "Missing verified predecessor record"):
                runner_unreg.run(["binary_dataset"])

            # P2-H1: Non-contiguous multi-stage list MUST be rejected!
            with self.assertRaisesRegex(ValueError, "contiguous"):
                runner_unreg.run(["safety", "tokenization"])

            # P2-H1: Corrupt run_manifest.json MUST raise instead of silently ignoring!
            corrupt_root = root / "corrupt_manifest"
            corrupt_cfg = _write_config(corrupt_root, seq_len=64)
            r_corrupt = PipelineRunner(str(corrupt_cfg))
            (Path(r_corrupt.data_root) / "safety.jsonl").write_text('{"doc_id":"a"}\n', encoding="utf-8")
            (Path(r_corrupt.data_root) / "run_manifest.json").write_text("{not-json", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Corrupt run_manifest.json"):
                r_corrupt.run(["deduplication"])

            # P2-H3: output_root must NOT be created in __init__ (deferred to publish)
            defer_root = root / "defer_out"
            defer_cfg = _write_config(defer_root, seq_len=64)
            r_defer = PipelineRunner(str(defer_cfg))
            self.assertFalse(Path(r_defer.output_root).exists())

            # P2-H3: Refuse to overwrite existing directory containing legacy non-v3 shards!
            legacy_out = Path(r_defer.output_root)
            (legacy_out / "en").mkdir(parents=True)
            legacy_hdr = struct.pack("<8sIIII32s", SHARD_MAGIC, 2, 64, 1, 0, b"en".ljust(32, b"\x00"))
            (legacy_out / "en" / "shard_000000.bin").write_bytes(legacy_hdr + b"\x00" * 64)
            r_defer._current_docs = [
                {"doc_id": "en-1", "language": "en", "text": "Hello world."}
            ]
            r_defer._run_tokenization()
            with self.assertRaisesRegex(ValueError, "legacy non-v3 shard"):
                r_defer._run_binary_dataset()
            self.assertTrue((legacy_out / "en" / "shard_000000.bin").is_file())

            # P2-H2: read_shard_row caches verified header on unchanged shard and re-verifies on modification!
            cache_dir = root / "cache_test"
            w_cache = ShardWriter(output_dir=str(cache_dir), shard_size_mb=1, seq_len=7)
            c_paths = w_cache.write_shards([(BOUNDARY_IDS, BOUNDARY_SEG), (BOUNDARY_IDS, BOUNDARY_SEG)], language="en")
            self.assertEqual(w_cache.read_shard_row(c_paths[0], 0), (BOUNDARY_IDS, BOUNDARY_SEG))
            self.assertEqual(len(w_cache._verified_header_cache), 1)
            self.assertEqual(w_cache.read_shard_row(c_paths[0], 1), (BOUNDARY_IDS, BOUNDARY_SEG))
            # Tamper shard size/bytes on disk -> cache invalidates and rejects!
            Path(c_paths[0]).write_bytes(Path(c_paths[0]).read_bytes() + b"\x00")
            with self.assertRaises(ValueError):
                w_cache.read_shard_row(c_paths[0], 0)

            # Run-level stage exceptions re-raise and record failure.
            runner2 = PipelineRunner(str(cfg_path))
            runner2._current_docs = [{"doc_id": "x", "language": "xx",
                                      "text": "Hello world."}]
            with self.assertRaises(ValueError):
                runner2.run(["tokenization"])

            # Obsolete config flags must be rejected by PipelineRunner.
            bad_marker_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            bad_marker_cfg["tokenization"]["document_boundary_marker"] = True
            bm_path = root / "bad_marker.yaml"
            bm_path.write_text(yaml.safe_dump(bad_marker_cfg, sort_keys=False), encoding="utf-8")
            r_bm = PipelineRunner(str(bm_path))
            r_bm._current_docs = [{"doc_id": "en-1", "language": "en", "text": "Hello world."}]
            with self.assertRaisesRegex(ValueError, "expected framed next-fit input"):
                r_bm._run_tokenization()

            bad_ver_cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            bad_ver_cfg["binary_dataset"]["version_prefix"] = "pretrain_v1"
            bv_path = root / "bad_ver.yaml"
            bv_path.write_text(yaml.safe_dump(bad_ver_cfg, sort_keys=False), encoding="utf-8")
            r_bv = PipelineRunner(str(bv_path))
            r_bv._current_docs = [{
                "doc_id": "en_0", "language": "en",
                "token_ids": [0, 16, 4] + [15] * 61,
                "attention_mask": [0, 0, 0] + [-2] * 61,
                "seq_len": 64,
            }]
            with self.assertRaisesRegex(ValueError, "v3"):
                r_bv._run_binary_dataset()

            # Skipped optional stages persist passthrough for single-stage restart,
            # and tampered predecessors fail SHA-256 verification.
            rs_root = root / "restart"
            rs_cfg = _write_config(rs_root, seq_len=64)
            r_pass = PipelineRunner(str(rs_cfg))
            r_pass._current_docs = positive
            r_pass.run(["safety"])
            r_dedup = PipelineRunner(str(rs_cfg))
            r_dedup.run(["deduplication"])
            self.assertEqual(len(r_dedup._current_docs), 1)
            # Tamper with deduplication.jsonl and ensure restart rejects mismatch.
            dedup_file = Path(r_dedup.data_root) / "deduplication.jsonl"
            dedup_file.write_text(
                dedup_file.read_text(encoding="utf-8") + '{"doc_id":"injected"}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                PipelineRunner(str(rs_cfg)).run(["contamination"])

            # Row 4 CLI test: all-short docs exit nonzero with no success banner,
            # while a previously published export remains readable.
            cli_root = root / "cli"
            cli_cfg = _write_config(cli_root, seq_len=64)
            good_runner = PipelineRunner(str(cli_cfg))
            good_runner._current_docs = [
                {"doc_id": "en-1", "language": "en", "text": "Hello world."}
            ]
            good_runner._run_tokenization()
            good_runner._run_binary_dataset()
            # Prepare short predecessor for `filtering` (contamination.jsonl).
            good_runner._save_docs(
                [{"doc_id": "short-cli", "language": "en", "text": "Too short."}],
                "contamination",
            )
            proc = subprocess.run(
                [
                    sys.executable, "-B", "-m", "llm_data_pipeline.pipeline_runner",
                    "--config", str(cli_cfg), "--stage", "filtering",
                ],
                cwd=str(ROOT), capture_output=True, text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertNotIn("Pipeline complete.", proc.stdout)
            # Previously published export must still read cleanly.
            self.assertEqual(IndexBuilder(str(cli_root / "out")).lookup(0), (0, 0))

    def test_tier2_plan02_regressions(self):
        """Tier 2 regressions: P2-M1 (raw format exports), P2-M3 (IndexBuilder symlink & total>0),
        P2-M5 (zh with stray Katakana), P2-M6 (vocalized Arabic combining marks), P2-M7 (non-negative rejected)."""
        from llm_data_pipeline.tokenization import RAW_PACKED_ARRAY_FORMAT, RAW_TOKEN_ARRAY_FORMAT
        from llm_data_pipeline.language_id.classifier import LanguageClassifier
        from llm_data_pipeline.filtering.composition_filter import CompositionFilter
        from llm_data_pipeline.monitoring.stage_metrics import PipelineMonitor

        # P2-M1: Distinct raw v3 format constants exported
        self.assertNotEqual(RAW_TOKEN_ARRAY_FORMAT, RAW_PACKED_ARRAY_FORMAT)

        # P2-M5: Long Chinese document with a single Katakana character stays 'zh' (not 'ja')
        clf = LanguageClassifier()
        zh_text = "人工智能技术在自然语言处理与机器学习领域取得了显著进展，广泛应用于翻译与问答系统。" * 4 + "ア"
        lang_pred = clf.classify(zh_text)["language"]
        self.assertEqual(lang_pred, "zh")

        # P2-M6: Vocalized Arabic text with combining diacritics (Mn) passes CompositionFilter
        comp_f = CompositionFilter()
        ar_vocalized = "الْحَمْدُ لِلَّهِ رَبِّ الْعَالَمِينَ فِي هَذَا الْكِتَابِ الْعِلْمِيِّ عَنْ تَطْوِيرِ النَّمَاذِجِ اللُّغَوِيَّةِ الْحَدِيثَةِ " * 3
        ar_ok, _ = comp_f.check(ar_vocalized, language="ar")
        self.assertTrue(ar_ok)

        # P2-M7: Upsampling / acquisition (docs_out > docs_in) clamps documents_rejected to >= 0
        with tempfile.TemporaryDirectory() as td:
            pm = PipelineMonitor(log_dir=td)
            st_mix = pm.record_stage("mixing", docs_in=10, docs_out=25)
            self.assertEqual(st_mix.documents_rejected, 0)

            # P2-M3: IndexBuilder rejects symlink escaping base_dir
            tdp = Path(td)
            base = tdp / "idx_base"
            base.mkdir()
            outside = tdp / "outside.bin"
            outside.write_bytes(b"fake")
            link = base / "shard_000000.bin"
            link.symlink_to(outside)
            ib = IndexBuilder(str(base))
            with self.assertRaisesRegex(ValueError, "escapes"):
                ib._verify_shard(str(base), "shard_000000.bin", {})


if __name__ == "__main__":
    unittest.main()
