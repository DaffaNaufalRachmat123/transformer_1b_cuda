#!/usr/bin/env python3
"""
Smoke Test — run the full pipeline on a small subset to verify correctness.

Usage:
    python llm_data_pipeline/smoke_test.py --num-docs 1000
"""

import argparse
import json
import os
import random
import sys
import tempfile
import uuid
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

POSITIVE_SMOKE_DOC_ID = "smoke-positive-en"
POSITIVE_SMOKE_TEXT = (
    "A field team planted native trees along a river in early spring.\n\n"
    "Each month the volunteers measured changes in water clarity and recorded "
    "the birds nesting nearby.\n\n"
    "Their final report compared the new observations with the previous winter "
    "and explained the differences.\n\n"
    "The report also described how the new trees changed shade and soil moisture "
    "across the site.\n\n"
    "Community members reviewed the findings and planned the next planting "
    "season together."
)


def generate_synthetic_docs(n: int = 100) -> list:
    """Generate synthetic documents for smoke testing the pipeline."""
    random.seed(42)

    en_texts = [
        "The quick brown fox jumps over the lazy dog. This is a normal English sentence about animals and nature. It contains multiple words and has proper grammatical structure.",
        "Machine learning is a subset of artificial intelligence that enables systems to learn from data without being explicitly programmed. It has revolutionized many industries.",
        "Python is a high-level programming language known for its readability and versatility. It was created by Guido van Rossum and first released in 1991 as a successor to the ABC language.",
        "The theory of relativity revolutionized our understanding of space, time, and gravity. Albert Einstein published his special theory in 1905 and the general theory in 1915.",
        "Climate change poses significant challenges to ecosystems and human societies worldwide. Rising temperatures, extreme weather events, and sea level rise are all consequences.",
        "Quantum computing leverages the principles of superposition and entanglement to perform calculations that would be infeasible on classical computers.",
    ]

    id_texts = [
        "Bahasa Indonesia adalah bahasa resmi negara Indonesia yang digunakan oleh lebih dari 270 juta orang di seluruh nusantara. Bahasa ini memiliki banyak dialek dan variasi regional yang unik.",
        "Pembelajaran mesin merupakan cabang dari kecerdasan buatan yang memungkinkan sistem belajar dari data. Teknologi ini telah mengubah cara kita berinteraksi dengan komputer.",
        "Masakan Indonesia sangat beragam dan kaya akan rempah-rempah dari berbagai daerah. Setiap daerah memiliki hidangan khas yang mencerminkan budaya dan tradisi setempat.",
    ]

    ja_texts = [
        "日本語は日本で話されている言語で、約1億2500万人が使用しています。日本語にはひらがな、カタカナ、漢字の三つの文字体系があります。",
        "機械学習は、データから学習することを可能にする人工知能の一分野です。近年、深層学習の発展により多くの分野で革新的な成果が生まれています。",
        "東京は日本の首都であり、世界で最も人口の多い都市圏の一つです。歴史的な寺院や神社と最新のテクノロジーが共存しています。",
    ]

    ko_texts = [
        "한국어는 한반도와 그 주변 지역에서 약 8천만 명이 사용하는 언어입니다. 한국어는 독특한 문자 체계인 한글로 작성되며 과학적인 구조를 가지고 있습니다.",
        "기계 학습은 데이터로부터 학습할 수 있게 하는 인공지능의 한 분야입니다. 이 기술은 의료 진단부터 자율 주행 차량까지 다양한 분야에서 활용되고 있습니다.",
        "서울은 대한민국의 수도이며 세계에서 가장 큰 도시 중 하나입니다. 전통과 현대가 조화롭게 공존하는 역동적인 도시입니다.",
    ]

    code_texts = [
        "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n\n# This function calculates the nth Fibonacci number using recursion\nresult = fibonacci(10)\nprint(f'The 10th Fibonacci number is {result}')",
        "function quickSort(arr) {\n    if (arr.length <= 1) return arr;\n    const pivot = arr[0];\n    const left = arr.slice(1).filter(x => x < pivot);\n    const right = arr.slice(1).filter(x => x >= pivot);\n    return [...quickSort(left), pivot, ...quickSort(right)];\n}\n\nconst sorted = quickSort([3, 1, 4, 1, 5, 9, 2, 6, 5, 3]);\nconsole.log(sorted);",
        "public class HelloWorld {\n    public static void main(String[] args) {\n        System.out.println(\"Hello, World!\");\n        System.out.println(\"This is a Java program\");\n    }\n}",
    ]

    math_texts = [
        "Theorem: For any real numbers a and b, (a + b)^2 = a^2 + 2ab + b^2. This is known as the binomial theorem for the square of a sum. It can be proven by expanding the product.",
        "Solve: $$\\int_0^\\infty e^{-x^2} dx = \\frac{\\sqrt{\\pi}}{2}$$. This is the Gaussian integral, a fundamental result in probability theory and mathematical physics.",
        "The derivative of f(x) = x^n is f'(x) = n * x^(n-1) for any real number n. This is the power rule of differentiation and is widely used in calculus.",
    ]

    boilerplate_text = "Copyright (c) 2024 All rights reserved. Terms of Service | Privacy Policy | Contact Us. This website is protected by copyright law. Unauthorized reproduction is prohibited."

    docs = []
    for i in range(n):
        lang = random.choice(["en", "en", "en", "en", "id", "ja", "ko"])
        source = random.choice(["fineweb_edu", "wikipedia", "the_stack_v2/python", "mathpile", "cc_news"])

        if lang == "en":
            texts = en_texts
            is_boilerplate = i % 20 == 0
        elif lang == "id":
            texts = id_texts
            is_boilerplate = i % 15 == 0
        elif lang == "ja":
            texts = ja_texts
            is_boilerplate = i % 15 == 0
        elif lang == "ko":
            texts = ko_texts
            is_boilerplate = i % 15 == 0
        else:
            texts = en_texts
            is_boilerplate = False

        if source in ("the_stack_v2/python", "the_stack_v2/javascript", "the_stack_v2/java"):
            text = random.choice(code_texts)
        elif source == "mathpile":
            text = random.choice(math_texts)
        elif is_boilerplate:
            text = boilerplate_text
        else:
            text = random.choice(texts)

        # Occasionally create duplicate
        if i % 25 == 0 and i > 0:
            text = docs[i - 5]["text"]

        docs.append({
            "doc_id": str(uuid.uuid4()),
            "source": source,
            "source_url": f"https://example.com/doc-{i}",
            "language": lang,
            "license": "CC-BY-4.0" if lang != "code" else "MIT",
            "text": text,
        })

    docs.append({
        "doc_id": POSITIVE_SMOKE_DOC_ID,
        "source": "fineweb_edu",
        "source_url": "https://example.com/doc-positive",
        "language": "en",
        "license": "CC-BY-4.0",
        "text": POSITIVE_SMOKE_TEXT,
    })

    return docs


def run_smoke_test(num_docs: int = 100):
    """Run the full pipeline on synthetic data to verify correctness."""

    print(f"\n{'#'*60}")
    print(f"# SMOKE TEST — {num_docs} synthetic documents")
    print(f"{'#'*60}")

    # Generate synthetic documents
    docs = generate_synthetic_docs(num_docs)
    print(f"\nGenerated {len(docs)} synthetic documents")

    # Stage 1: Validation
    from llm_data_pipeline.extraction.validator import FileValidator
    validator = FileValidator(min_file_size_bytes=10)  # low threshold for short synth texts
    passed = 0
    for doc in docs:
        is_valid, _ = validator.validate_text(doc["text"])
        if is_valid:
            passed += 1
    validator.print_summary()
    if passed != len(docs):
        raise RuntimeError(f"All docs should pass, got {passed}/{len(docs)}")

    # Stage 2: Normalization
    from llm_data_pipeline.extraction.normalizer import TextNormalizer
    normalizer = TextNormalizer()
    docs = normalizer.normalize_documents(docs)
    for doc in docs:
        if not (doc.get("normalized_text") and doc["normalized_text"].strip()):
            raise RuntimeError("Empty normalized text")
    print("[SMOKE] Normalization: PASSED")

    # Stage 3: Language ID
    from llm_data_pipeline.language_id.classifier import LanguageClassifier
    classifier = LanguageClassifier(
        primary_threshold=0.5,  # lower for smoke test with short texts
        target_languages={"en", "id", "ja", "ko", "zh", "ar"},
        paragraph_level=False,
    )
    kept, rejected = classifier.classify_documents(docs)
    print(f"[SMOKE] Language ID: {len(kept)} kept, {len(rejected)} rejected")
    if not kept:
        raise RuntimeError("no surviving documents")
    docs = kept

    # Stage 4: Cleaning
    from llm_data_pipeline.cleaning.web_artifact_removal import WebArtifactRemover
    from llm_data_pipeline.cleaning.text_repair import TextRepairer
    from llm_data_pipeline.cleaning.boilerplate_detector import BoilerplateDetector

    remover = WebArtifactRemover()
    docs = remover.clean_documents(docs)
    repairer = TextRepairer()
    docs = repairer.repair_documents(docs)
    detector = BoilerplateDetector(main_content_ratio_threshold=0.3)
    docs, rejected = detector.filter_documents(docs)
    print(f"[SMOKE] Cleaning: {len(docs)} kept, {len(rejected)} rejected")
    if not docs:
        raise RuntimeError("no surviving documents")

    # Stage 5: Quality Scoring
    from llm_data_pipeline.quality_scoring.heuristic import HeuristicQualityScorer
    heuristic = HeuristicQualityScorer()
    scores = [heuristic.score(d["text"], d.get("language", "en")) for d in docs]
    if len(scores) != len(docs):
        raise RuntimeError("All docs should have scores")
    print(f"[SMOKE] Quality Scoring: {len(scores)} scored")
    for s in scores:
        if s["perplexity"] <= 0:
            raise RuntimeError("Perplexity should be > 0")
        if not 0 <= s["readability"] <= 1:
            raise RuntimeError("Readability should be 0-1")

    # Stage 6: Safety
    from llm_data_pipeline.safety.pii_detector import PIIDetector
    from llm_data_pipeline.safety.toxic_classifier import ToxicClassifier
    from llm_data_pipeline.safety.secrets_detector import SecretsDetector

    pii = PIIDetector()
    docs = pii.redact_documents(docs)
    tox = ToxicClassifier()
    docs, _ = tox.filter_documents(docs)
    sec = SecretsDetector()
    docs, _ = sec.filter_documents(docs)
    print(f"[SMOKE] Safety: {len(docs)} docs passed")
    if not docs:
        raise RuntimeError("no surviving documents")

    # Stage 7: Dedup
    from llm_data_pipeline.deduplication.exact_dedup import ExactDeduplicator
    dedup = ExactDeduplicator()
    docs = dedup.deduplicate(docs)
    print(f"[SMOKE] Dedup: {len(docs)} unique docs")
    if not docs:
        raise RuntimeError("no surviving documents")

    # Stage 8: Contamination
    from llm_data_pipeline.contamination.ngram_detector import NgramContaminationDetector
    detector = NgramContaminationDetector(ngram_size=5)
    detector.build_index(["hello world this is a benchmark test"], "test")
    clean, contaminated = detector.check_corpus(docs)
    print(f"[SMOKE] Contamination: {len(clean)} clean, {len(contaminated)} contaminated")
    if len(clean) != len(docs):
        raise RuntimeError("No synthetic docs should match benchmark")
    docs = clean
    if not docs:
        raise RuntimeError("no surviving documents")

    # Stage 9: Filtering
    from llm_data_pipeline.filtering.length_filter import LengthFilter
    from llm_data_pipeline.filtering.repetition_filter import RepetitionFilter
    from llm_data_pipeline.filtering.composition_filter import CompositionFilter

    lf = LengthFilter(min_tokens=3, max_tokens=5000)
    docs, _ = lf.filter_documents(docs)
    rf = RepetitionFilter()
    docs, _ = rf.filter_documents(docs)
    cf = CompositionFilter(alpha_min_ratio=0.3, require_stopwords=False)
    docs, _ = cf.filter_documents(docs)
    print(f"[SMOKE] Filtering: {len(docs)} docs passed")
    if not docs:
        raise RuntimeError("no surviving documents")
    if not any(d.get("doc_id") == POSITIVE_SMOKE_DOC_ID for d in docs):
        raise RuntimeError("positive smoke fixture did not survive filtering")

    # Stage 10: Mixing
    from llm_data_pipeline.mixing.domain_proportions import DomainProportionMixer
    mixer = DomainProportionMixer()
    docs = mixer.assign_weights(docs)
    if not docs:
        raise RuntimeError("no surviving documents")
    for doc in docs:
        if "sampling_weight" not in doc:
            raise RuntimeError("Should have sampling_weight")
        if doc["sampling_weight"] <= 0:
            raise RuntimeError("Weight should be > 0")
    print(f"[SMOKE] Mixing: {len(docs)} docs weighted")

    export_summary = _smoke_export(docs)
    print(
        f"[SMOKE] Export: {export_summary['total_sequences']} sequences, "
        f"{export_summary['shard_count']} shards in temporary directory"
    )

    print(f"\n{'='*60}")
    print(f" ALL SMOKE TESTS PASSED ({len(docs)} docs)")
    print(f"{'='*60}")

    return docs


def _smoke_export(docs: list) -> dict:
    """Run v10 tokenization plus binary/index export in a temporary directory."""
    from llm_data_pipeline.binary_dataset.index_builder import IndexBuilder
    from llm_data_pipeline.binary_dataset.shard_writer import ShardWriter
    from llm_data_pipeline.tokenization.encoder import TokenizationEncoder
    from llm_data_pipeline.tokenization.sequence_packer import SequencePacker

    base = Path(__file__).resolve().parent.parent / "vocab_10"
    size = 2048
    special = {"bos_id": 0, "eos_id": 4, "pad_id": 15}
    encoder = TokenizationEncoder(
        str(base / "vocab.txt"),
        str(base / "merges.txt"),
        max_seq_len=size,
        **special,
    )
    encoder.load_vocab()

    allowed = {"en", "id", "ja", "ko", "zh", "ar"}
    groups: dict = {}
    for doc in docs:
        lang = doc.get("language")
        if lang not in allowed:
            raise RuntimeError(f"unmapped smoke language: {lang!r}")
        groups.setdefault(lang, []).append(doc)

    packed = []
    for lang, lang_docs in sorted(groups.items()):
        packer = SequencePacker(
            seq_len=size,
            packing_algorithm="next_fit_decreasing",
            **special,
        )
        rows, masks = packer.pack(encoder.encode_documents(lang_docs))
        if masks is None or not rows or len(rows) != len(masks):
            raise RuntimeError("missing segmented smoke output")
        for row, mask in zip(rows, masks):
            packed.append({
                "language": lang,
                "token_ids": row,
                "attention_mask": mask,
            })
    if not packed:
        raise RuntimeError("no surviving documents")

    with tempfile.TemporaryDirectory(prefix="smoke_export_") as td:
        writer = ShardWriter(output_dir=td, shard_size_mb=1, seq_len=size)
        paths_by_lang = {}
        expected_rows = []
        for lang in sorted({d["language"] for d in packed}):
            rows = [
                (d["token_ids"], d["attention_mask"])
                for d in packed
                if d["language"] == lang
            ]
            paths_by_lang[lang] = writer.write_shards(rows, language=lang)
            expected_rows.extend(rows)
        builder = IndexBuilder(output_dir=td, version_prefix="smoke_v3")
        index_bin, index_json = builder.build(paths_by_lang, writer, {"smoke_test": True})
        with open(index_json, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("format_version") != 3:
            raise RuntimeError("smoke index format version mismatch")
        if meta.get("total_sequences") != len(packed):
            raise RuntimeError("smoke index sequence count mismatch")
        for global_idx in range(meta["total_sequences"]):
            ordinal, offset = builder.lookup(global_idx, index_bin)
            rel = meta["shard_table"][ordinal]
            ids, seg = writer.read_shard_row(os.path.join(td, rel), offset)
            if (ids, seg) != expected_rows[global_idx]:
                raise RuntimeError("smoke readback content mismatch")
            if not encoder.decode(ids).strip():
                raise RuntimeError("smoke readback decoded empty text")
        return {
            "total_sequences": meta["total_sequences"],
            "shard_count": len(meta["shard_table"]),
        }


def main():
    parser = argparse.ArgumentParser(description="Smoke test for data pipeline")
    parser.add_argument("--num-docs", type=int, default=100, help="Number of synthetic docs")
    args = parser.parse_args()

    run_smoke_test(num_docs=args.num_docs)


if __name__ == "__main__":
    main()
