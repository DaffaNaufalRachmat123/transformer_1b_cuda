#!/usr/bin/env python3
"""
Pipeline Runner — orchestrate all pre-training data pipeline stages.

Usage:
    python llm_data_pipeline/pipeline_runner.py --config configs/pretrain.yaml
    python llm_data_pipeline/pipeline_runner.py --config configs/pretrain.yaml --stage acquisition
    python llm_data_pipeline/pipeline_runner.py --config configs/pretrain.yaml --smoke-test
"""

import argparse
import json
import os
import shutil
import struct
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Dict, List, Optional

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm_data_pipeline.common import ensure_dir, file_sha256, load_jsonl, write_jsonl
from llm_data_pipeline.monitoring.stage_metrics import PipelineMonitor, StageMetrics

STAGE_ORDER = [
    "acquisition", "validation", "extraction", "normalization",
    "language_id", "cleaning", "quality_scoring", "safety",
    "deduplication", "contamination", "filtering", "mixing",
    "tokenization", "binary_dataset",
]


class PipelineRunner:
    """Run the full pre-training data pipeline."""

    def __init__(self, config_path: str):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.pipeline_cfg = self.config.get("pipeline", {})
        self.output_root = self.pipeline_cfg.get("output_root", "data/corpus_final")
        self.data_root = self.pipeline_cfg.get("data_root", "data/raw")
        self.smoke_test = self.pipeline_cfg.get("smoke_test", False)
        self.smoke_docs = self.pipeline_cfg.get("smoke_test_docs", 1000)
        self.seed = self.pipeline_cfg.get("seed", 42)
        self.num_workers = self.pipeline_cfg.get("num_workers", 8)

        mon_cfg = self.config.get("monitoring", {})
        self.log_dir = mon_cfg.get("log_dir", "logs")
        self.monitor = PipelineMonitor(
            log_dir=self.log_dir,
            pipeline_version=self.pipeline_cfg.get("name", "pretrain_v3"),
        )
        self._current_docs: List[Dict] = []
        self._tokenizer_assets: Optional[Dict[str, str]] = None

        ensure_dir(self.data_root)

    def run(self, stages: Optional[List[str]] = None):
        """Run the pipeline. If stages is None, run all."""
        stages_to_run = stages or STAGE_ORDER
        for stage_name in stages_to_run:
            if stage_name not in STAGE_ORDER:
                raise ValueError(f"[runner] Unknown stage: {stage_name}")
        if len(stages_to_run) > 1:
            stage_idxs = [STAGE_ORDER.index(s) for s in stages_to_run]
            if any(b != a + 1 for a, b in zip(stage_idxs, stage_idxs[1:])):
                raise ValueError(
                    f"[runner] Requested stages must be contiguous in STAGE_ORDER, got {stages_to_run}"
                )
        if stages and not self._current_docs:
            first_stage = stages_to_run[0]
            if first_stage != "acquisition":
                self._load_predecessor(first_stage)
        print(f"\n{'#'*70}\n# PRETRAINING DATA PIPELINE\n# Version: {self.pipeline_cfg.get('name','v1')}\n# Stages: {stages_to_run}\n{'#'*70}")

        for stage_name in stages_to_run:
            before = len(self._current_docs)
            t_start = time.time()
            print(f"\n{'='*60}\n STAGE: {stage_name.upper()}\n{'='*60}")

            try:
                self._run_stage(stage_name)
            except Exception as e:
                elapsed = time.time() - t_start
                print(f"[runner] ERROR in {stage_name} after {elapsed:.1f}s: {e}")
                traceback.print_exc()
                self.monitor.record_stage(stage_name, docs_in=before, docs_out=0)
                raise

            elapsed = time.time() - t_start
            self.monitor.record_stage(
                stage_name,
                docs_in=before,
                docs_out=len(self._current_docs),
                bytes_processed=sum(
                    len(str(d.get("text", "")).encode("utf-8"))
                    for d in self._current_docs
                ),
            )
            print(f"[runner] {stage_name} completed in {elapsed:.1f}s, {len(self._current_docs):,} docs")

        self.monitor.print_summary()
        self.monitor.save_report()
        print(f"\n[runner] Pipeline complete. Output: {self.output_root}")

    def _validated_target_languages(self) -> set:
        """Require an explicit, non-empty language allowlist in config."""
        lang_cfg = self.config.get("language_id")
        if not isinstance(lang_cfg, dict):
            raise ValueError("missing language_id configuration section")
        langs = lang_cfg.get("target_languages")
        if (
            not isinstance(langs, list)
            or not langs
            or any(not isinstance(lg, str) or not lg.strip() for lg in langs)
        ):
            raise ValueError(
                f"language_id.target_languages must be a non-empty list of strings, got {langs!r}"
            )
        return set(langs)

    def _validated_version_prefix(self, cfg: Dict) -> str:
        """Require an explicit v3 binary dataset version prefix."""
        prefix = cfg.get("version_prefix")
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError("binary_dataset.version_prefix must be a non-empty string")
        if "v3" not in prefix.lower():
            raise ValueError(
                f"binary_dataset.version_prefix must select v3 format, got {prefix!r}"
            )
        return prefix

    def _read_run_manifest(self) -> Dict:
        path = self._run_manifest_path()
        if not os.path.isfile(path):
            return {}
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
        except Exception as exc:
            raise ValueError(f"[runner] Corrupt run_manifest.json at {path}: {exc}") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"[runner] Corrupt run_manifest.json at {path}: expected JSON object")
        return loaded

    def _load_predecessor(self, stage_name: str):
        """Load and validate the predecessor stage output for a single-stage restart."""
        idx = STAGE_ORDER.index(stage_name)
        if idx == 0:
            return
        prev = STAGE_ORDER[idx - 1]
        path = os.path.join(self.data_root, f"{prev}.jsonl")
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"[runner] Missing verified predecessor for {stage_name}: {path}"
            )
        manifest = self._read_run_manifest()
        stages_map = manifest.get("stages")
        stage_record = stages_map.get(prev) if isinstance(stages_map, dict) else None
        expected_sha = stage_record.get("sha256") if isinstance(stage_record, dict) else None
        expected_docs = stage_record.get("docs") if isinstance(stage_record, dict) else None
        if (
            not isinstance(stage_record, dict)
            or not isinstance(expected_sha, str)
            or len(expected_sha) != 64
            or type(expected_docs) is not int
            or expected_docs <= 0
        ):
            raise ValueError(
                f"[runner] Missing verified predecessor record for '{prev}' in run_manifest.json"
            )
        actual_sha = file_sha256(path)
        if actual_sha != expected_sha:
            raise ValueError(
                f"[runner] Predecessor {path} SHA-256 mismatch against run_manifest.json"
            )
        try:
            docs = list(load_jsonl(path))
        except Exception as exc:
            raise ValueError(f"[runner] Invalid predecessor file {path}: {exc}") from exc
        if not docs:
            raise ValueError(f"[runner] Empty predecessor file for {stage_name}: {path}")
        if len(docs) != expected_docs:
            raise ValueError(
                f"[runner] Predecessor {path} doc count mismatch "
                f"(got {len(docs)}, manifest expected {expected_docs})"
            )
        if any(not isinstance(d, dict) for d in docs):
            raise ValueError(f"[runner] Non-object record in predecessor file: {path}")
        self._current_docs = docs
        print(f"[runner] Loaded predecessor {prev}.jsonl ({len(docs):,} docs)")

    def _run_manifest_path(self) -> str:
        return os.path.join(self.data_root, "run_manifest.json")

    def _write_run_manifest(self, updates: Dict):
        """Atomically record tokenizer/export identity in the run manifest."""
        path = self._run_manifest_path()
        manifest = self._read_run_manifest()
        manifest.update(updates)
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=".run_manifest.", suffix=".tmp",
                dir=self.data_root, delete=False
            ) as f:
                tmp = f.name
                json.dump(manifest, f, indent=2, ensure_ascii=False, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
            tmp = None
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)

    def _run_stage(self, stage_name: str):
        """Dispatch to the appropriate stage handler."""
        if stage_name == "acquisition":
            self._run_acquisition()
        elif stage_name == "validation":
            self._run_validation()
        elif stage_name == "extraction":
            self._run_extraction()
        elif stage_name == "normalization":
            self._run_normalization()
        elif stage_name == "language_id":
            self._run_language_id()
        elif stage_name == "cleaning":
            self._run_cleaning()
        elif stage_name == "quality_scoring":
            self._run_quality_scoring()
        elif stage_name == "safety":
            self._run_safety()
        elif stage_name == "deduplication":
            self._run_deduplication()
        elif stage_name == "contamination":
            self._run_contamination()
        elif stage_name == "filtering":
            self._run_filtering()
        elif stage_name == "mixing":
            self._run_mixing()
        elif stage_name == "tokenization":
            self._run_tokenization()
        elif stage_name == "binary_dataset":
            self._run_binary_dataset()

    def _load_docs(self, path: str) -> List[Dict]:
        """Load documents from JSONL file."""
        if not os.path.exists(path):
            print(f"[runner] No data found: {path}")
            return []
        return list(load_jsonl(path))

    def _save_docs(self, docs: List[Dict], stage_name: str):
        """Atomically save stage documents to JSONL and record stage identity."""
        if not docs:
            raise RuntimeError(
                f"[runner] Stage {stage_name} produced 0 documents; refusing to publish empty output"
            )
        path = os.path.join(self.data_root, f"{stage_name}.jsonl")
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=f".{stage_name}.", suffix=".tmp",
                dir=self.data_root, delete=False
            ) as tf:
                tmp = tf.name
            write_jsonl(tmp, docs)
            with open(tmp, "rb") as rf:
                os.fsync(rf.fileno())
            os.replace(tmp, path)
            tmp = None
        finally:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
        manifest = self._read_run_manifest()
        stages_meta = dict(manifest.get("stages") or {})
        stages_meta[stage_name] = {
            "file": f"{stage_name}.jsonl",
            "docs": len(docs),
            "sha256": file_sha256(path),
        }
        self._write_run_manifest({"stages": stages_meta})
        self._current_docs = docs
        print(f"[runner] Saved {len(docs):,} docs → {stage_name}.jsonl")

    def _run_acquisition(self):
        cfg = self.config.get("acquisition", {})
        from llm_data_pipeline.acquisition.sources import DataAcquisition
        from llm_data_pipeline.acquisition.provenance import ProvenanceTracker

        prov = ProvenanceTracker(
            db_path=cfg.get("provenance", {}).get("log_file", "data/provenance.db"),
        )
        prov.open()

        acquire = DataAcquisition(cfg, os.path.join(self.data_root, "acquisition"))
        acquire.download_all()

        source_files = []
        for root, _, files in os.walk(os.path.join(self.data_root, "acquisition")):
            for f in files:
                if f.endswith(".jsonl"):
                    source_files.append(os.path.join(root, f))

        all_docs = []
        for sf in source_files:
            docs = list(load_jsonl(sf))
            all_docs.extend(docs)

        if self.smoke_test:
            import random
            random.seed(self.seed)
            all_docs = random.sample(all_docs, min(self.smoke_docs, len(all_docs)))

        prov.register_batch(all_docs)
        prov.close()
        self._save_docs(all_docs, "acquisition")

    def _run_validation(self):
        cfg = self.config.get("validation", {})
        from llm_data_pipeline.extraction.validator import FileValidator

        docs = self._current_docs
        validator = FileValidator(
            encoding=cfg.get("encoding", "utf-8"),
            reject_non_utf8=cfg.get("reject_non_utf8", True),
            bom_strip=cfg.get("bom_strip", True),
            checksum_algorithm=cfg.get("checksum_algorithm", "blake3"),
            quarantine_dir=cfg.get("quarantine_dir", "data/raw/quarantine"),
            min_file_size_bytes=cfg.get("min_file_size_bytes", 100),
            remove_empty=cfg.get("remove_empty", True),
        )

        valid_docs = []
        rejected = 0
        for doc in docs:
            text = doc.get("text", "")
            is_valid, error = validator.validate_text(text)
            if is_valid:
                valid_docs.append(doc)
            else:
                rejected += 1

        validator.print_summary()
        self._save_docs(valid_docs, "validation")

    def _run_extraction(self):
        cfg = self.config.get("extraction", {})
        from llm_data_pipeline.extraction.text_extractor import TextExtractor

        docs = self._current_docs
        extractor = TextExtractor(
            primary_extractor=cfg.get("primary_extractor", "trafilatura"),
            fallback_chain=cfg.get("fallback_chain", None),
        )

        results = extractor.extract_batch(docs)
        valid_docs = [r for r in results if r.get("extraction_status") == "ok" and r.get("extracted_text", "").strip()]
        for r in valid_docs:
            r["text"] = r.pop("extracted_text", "")

        extractor.print_summary()
        self._save_docs(valid_docs, "extraction")

    def _run_normalization(self):
        cfg = self.config.get("extraction", {}).get("normalization", {})
        from llm_data_pipeline.extraction.normalizer import TextNormalizer

        docs = self._current_docs
        normalizer = TextNormalizer(
            unicode_form=cfg.get("unicode_form", "NFC"),
            ftfy_enabled=cfg.get("ftfy_enabled", True),
            collapse_whitespace=cfg.get("collapse_whitespace", True),
            line_ending=cfg.get("line_ending", "\n"),
            remove_zero_width=cfg.get("remove_zero_width", True),
            remove_control_chars=cfg.get("remove_control_chars", True),
            preserve_math=cfg.get("preserve_math", True),
            preserve_code_blocks=cfg.get("preserve_code_blocks", True),
        )
        results = normalizer.normalize_documents(docs)
        self._save_docs(results, "normalization")

    def _run_language_id(self):
        cfg = self.config.get("language_id", {})
        from llm_data_pipeline.language_id.classifier import LanguageClassifier

        docs = self._current_docs
        target_langs = self._validated_target_languages()

        classifier = LanguageClassifier(
            fasttext_model_path=cfg.get("primary_model", None),
            primary_threshold=cfg.get("primary_threshold", 0.65),
            secondary_threshold=cfg.get("secondary_threshold", 0.5),
            target_languages=target_langs,
            paragraph_level=cfg.get("paragraph_level", True),
        )

        kept, rejected = classifier.classify_documents(docs)
        classifier.print_summary()
        self._save_docs(kept, "language_id")

    def _run_cleaning(self):
        cfg = self.config.get("cleaning", {})
        from llm_data_pipeline.cleaning.web_artifact_removal import WebArtifactRemover
        from llm_data_pipeline.cleaning.text_repair import TextRepairer
        from llm_data_pipeline.cleaning.boilerplate_detector import BoilerplateDetector

        docs = self._current_docs

        wa_cfg = cfg.get("web_artifact_removal", {})
        remover = WebArtifactRemover(
            remove_html_tags=wa_cfg.get("remove_html_tags", True),
            remove_css=wa_cfg.get("remove_css", True),
            remove_javascript=wa_cfg.get("remove_javascript", True),
            remove_navigation=wa_cfg.get("remove_navigation", True),
            remove_footer=wa_cfg.get("remove_footer", True),
            remove_header=wa_cfg.get("remove_header", True),
            remove_cookie_banners=wa_cfg.get("remove_cookie_banners", True),
            remove_ads=wa_cfg.get("remove_ads", True),
            remove_social_widgets=wa_cfg.get("remove_social_widgets", True),
            remove_tracking=wa_cfg.get("remove_tracking", True),
        )
        docs = remover.clean_documents(docs)
        remover.print_summary()

        tr_cfg = cfg.get("text_repair", {})
        repairer = TextRepairer(
            ftfy_enabled=tr_cfg.get("ftfy_enabled", True),
            emoji_normalize=tr_cfg.get("emoji_normalize", True),
            url_normalize=tr_cfg.get("url_normalize", True),
            email_normalize=tr_cfg.get("email_normalize", True),
            phone_normalize=tr_cfg.get("phone_normalize", True),
            excessive_punctuation=tr_cfg.get("excessive_punctuation", True),
            excessive_whitespace=tr_cfg.get("excessive_whitespace", True),
        )
        docs = repairer.repair_documents(docs)

        bd_cfg = cfg.get("boilerplate_detection", {})
        detector = BoilerplateDetector(
            main_content_ratio_threshold=bd_cfg.get("main_content_ratio_threshold", 0.3),
        )
        docs, rejected = detector.filter_documents(docs)
        detector.print_summary()

        self._save_docs(docs, "cleaning")

    def _run_quality_scoring(self):
        cfg = self.config.get("quality_scoring", {})
        from llm_data_pipeline.quality_scoring.heuristic import HeuristicQualityScorer
        from llm_data_pipeline.quality_scoring.composite import CompositeQualityScorer

        docs = self._current_docs

        heur_cfg = cfg.get("heuristic", {})
        heuristic = HeuristicQualityScorer(
            perplexity_threshold=heur_cfg.get("perplexity", {}).get("threshold", 10000),
            entropy_min=heur_cfg.get("entropy", {}).get("min_entropy", 2.0),
            entropy_max=heur_cfg.get("entropy", {}).get("max_entropy", 7.0),
            compression_min=heur_cfg.get("compression_ratio", {}).get("min_ratio", 1.5),
            compression_max=heur_cfg.get("compression_ratio", {}).get("max_ratio", 12.0),
        )

        comp_cfg = cfg.get("composite", {})
        weights = comp_cfg.get("weights", {})
        composite = CompositeQualityScorer(
            weights=weights if weights else None,
            min_final_score=comp_cfg.get("min_final_score", 0.3),
        )

        model_cfg = cfg.get("model_based", {})
        score_using_model = model_cfg.get("enabled", True)
        model_scorer = None
        edu_scorer = None

        scored_docs = []
        for doc in docs:
            text = doc.get("text", "")
            lang = doc.get("language", "en")
            h_scores = heuristic.score(text, lang)
            m_score = 0.5
            e_score = 0.0

            if model_scorer:
                m_score = model_scorer.score(text)
            if edu_scorer:
                e_score = edu_scorer.score(text)

            final, all_scores = composite.score_document(text, heuristic, model_scorer, edu_scorer, lang)
            scored_docs.append({**doc, **all_scores})

        passing = [d for d in scored_docs if d.get("quality_final", 0) >= composite.min_score]
        composite.print_summary([d for d in scored_docs if "quality_final" in d])
        self._save_docs(passing, "quality_scoring")

    def _run_safety(self):
        cfg = self.config.get("safety", {})
        if not any(sub.get("enabled", False) for sub in cfg.values() if isinstance(sub, dict)):
            print("[runner] Safety filtering disabled — writing passthrough stage")
            self._save_docs(self._current_docs, "safety")
            return

        docs = self._current_docs

        if cfg.get("pii_detection", {}).get("enabled", False):
            from llm_data_pipeline.safety.pii_detector import PIIDetector
            pii = PIIDetector()
            docs = pii.redact_documents(docs)
            pii.print_summary()

        if cfg.get("toxic_detection", {}).get("enabled", False):
            from llm_data_pipeline.safety.toxic_classifier import ToxicClassifier
            tox = ToxicClassifier()
            docs, _ = tox.filter_documents(docs)
            tox.print_summary()

        if cfg.get("secrets_detection", {}).get("enabled", False):
            from llm_data_pipeline.safety.secrets_detector import SecretsDetector
            sec = SecretsDetector()
            docs, _ = sec.filter_documents(docs)
            sec.print_summary()

        if cfg.get("copyright_check", {}).get("enabled", False):
            from llm_data_pipeline.safety.copyright_checker import CopyrightChecker
            cop = CopyrightChecker()
            docs, _ = cop.filter_documents(docs)
            cop.print_summary()

        self._save_docs(docs, "safety")

    def _run_deduplication(self):
        cfg = self.config.get("deduplication", {})
        docs = self._current_docs
        total_before = len(docs)

        if cfg.get("exact", {}).get("enabled", False):
            from llm_data_pipeline.deduplication.exact_dedup import ExactDeduplicator
            dd = ExactDeduplicator()
            docs = dd.deduplicate(docs)
            dd.print_summary()

        if cfg.get("minhash", {}).get("enabled", False):
            from llm_data_pipeline.deduplication.minhash_dedup import MinHashDeduplicator
            md = MinHashDeduplicator()
            docs = md.deduplicate(docs)
            md.print_summary()

        if cfg.get("suffix_array", {}).get("enabled", False):
            from llm_data_pipeline.deduplication.suffix_array_dedup import SuffixArrayDeduplicator
            sd = SuffixArrayDeduplicator()
            docs = sd.deduplicate_streaming(docs, window_size=100000)
            sd.print_summary()

        if cfg.get("paragraph", {}).get("enabled", False):
            from llm_data_pipeline.deduplication.paragraph_dedup import ParagraphDeduplicator
            pd = ParagraphDeduplicator()
            docs = pd.deduplicate(docs)
            pd.print_summary()

        removed = total_before - len(docs)
        print(f"[runner] Dedup removed {removed:,} docs ({100*removed/max(1,total_before):.1f}%)")
        self._save_docs(docs, "deduplication")

    def _run_contamination(self):
        cfg = self.config.get("contamination", {})
        from llm_data_pipeline.contamination.benchmark_loader import BenchmarkLoader
        from llm_data_pipeline.contamination.ngram_detector import NgramContaminationDetector
        from llm_data_pipeline.contamination.contamination_report import ContaminationReporter

        bench_names = cfg.get("benchmarks", ["mmlu", "arc_easy", "arc_challenge", "hellaswag",
                                              "winogrande", "gsm8k", "humaneval", "mbpp",
                                              "truthfulqa", "bbh", "math", "ifeval"])
        detect_cfg = cfg.get("detection", {})
        ngram_size = detect_cfg.get("ngram_size", 13)

        loader = BenchmarkLoader(cache_dir="data/benchmarks", benchmarks=bench_names)
        benchmarks = loader.load_cached()
        clkt_cfg = cfg.get("clkt", {})
        if clkt_cfg.get("enabled", False):
            # P1.04: Mandatory CLKT leakage audit — distinct from optional general benchmark cache
            from pathlib import Path
            import sys as _sys
            _repo_root = Path(__file__).resolve().parent.parent
            if str(_repo_root / "scripts") not in _sys.path:
                _sys.path.insert(0, str(_repo_root / "scripts"))
            from audit_crosslingual_leakage import run_full_audit

            corpus_p = Path(clkt_cfg.get("corpus", ""))
            probes_p = Path(clkt_cfg.get("probes", ""))
            unseen_p = Path(clkt_cfg.get("unseen", ""))
            exposures_p = Path(clkt_cfg["exposures"]) if clkt_cfg.get("exposures") else None
            out_p = Path(clkt_cfg.get("report_file", "results/clkt/leakage_audit.json"))
            if not (corpus_p and probes_p.is_file() and unseen_p.is_file()):
                raise RuntimeError("[runner][CLKT] Mandatory CLKT audit inputs missing; blocking pipeline.")
            clkt_rep = run_full_audit(
                corpus_root=corpus_p,
                probes_path=probes_p,
                unseen_path=unseen_p,
                exposures_path=exposures_p,
                out_report=out_p,
                require_exposures_present=bool(exposures_p),
            )
            if not clkt_rep.get("passed"):
                raise RuntimeError(f"[runner][CLKT] Leakage audit FAILED: {clkt_rep.get('summary')}")

        if not benchmarks:
            print("[runner] No cached benchmarks — run benchmark_loader.load_all(download=True) first")
            print("[runner] Skipping contamination check — writing passthrough stage")
            self._save_docs(self._current_docs, "contamination")
            return

        detector = NgramContaminationDetector(ngram_size=ngram_size)
        all_bench_texts = loader.extract_all_texts(benchmarks)
        detector.build_index(all_bench_texts)

        docs = self._current_docs
        clean, contaminated = detector.check_corpus(docs)

        reporter = ContaminationReporter(
            report_path=cfg.get("report_file", "data/contamination_report.json"),
        )
        report = reporter.generate_report(
            len(clean), len(contaminated), detector.get_stats(),
            contaminated, bench_names,
        )

        quarantine_dir = cfg.get("quarantine_dir", "data/raw/contaminated")
        ensure_dir(quarantine_dir)
        if contaminated:
            path = os.path.join(quarantine_dir, "contaminated_docs.jsonl")
            write_jsonl(path, contaminated)

        detector.print_summary()
        reporter.print_report(report)
        reporter.save_report(report)

        print(f"[runner] Contamination: {len(clean):,} clean, {len(contaminated):,} quarantined")
        self._save_docs(clean, "contamination")

    def _run_filtering(self):
        cfg = self.config.get("filtering", {})
        from llm_data_pipeline.filtering.length_filter import LengthFilter
        from llm_data_pipeline.filtering.repetition_filter import RepetitionFilter
        from llm_data_pipeline.filtering.composition_filter import CompositionFilter

        docs = self._current_docs

        len_cfg = cfg.get("length", {})
        lf = LengthFilter(
            min_tokens=len_cfg.get("min_tokens", 50),
            max_tokens=len_cfg.get("max_tokens", 100000),
            min_sentences=3,
            min_chars=200,
            min_words=20,
        )
        docs, _ = lf.filter_documents(docs)
        lf.print_summary()

        rep_cfg = cfg.get("repetition", {})
        rf = RepetitionFilter(
            line_dup_max=rep_cfg.get("line_dup_max", 0.3),
            paragraph_dup_max=rep_cfg.get("paragraph_dup_max", 0.2),
            ngram_max_repeat=rep_cfg.get("ngram_max_repeat", 10),
            ngram_size=rep_cfg.get("ngram_size", 10),
            char_max_ratio=rep_cfg.get("char_max_ratio", 0.2),
        )
        docs, _ = rf.filter_documents(docs)
        rf.print_summary()

        comp_cfg = cfg.get("composition", {})
        cf = CompositionFilter(
            alpha_min_ratio=comp_cfg.get("alpha_min_ratio", 0.6),
            numeric_max_ratio=comp_cfg.get("numeric_max_ratio", 0.2),
            symbol_max_ratio=comp_cfg.get("symbol_max_ratio", 0.1),
            non_printable_max=comp_cfg.get("non_printable_max", 0.01),
            mean_word_length_min=comp_cfg.get("mean_word_length_min", 3),
            mean_word_length_max=comp_cfg.get("mean_word_length_max", 15),
        )
        docs, _ = cf.filter_documents(docs)
        cf.print_summary()

        self._save_docs(docs, "filtering")

    def _run_mixing(self):
        cfg = self.config.get("mixing", {})
        from llm_data_pipeline.mixing.domain_proportions import DomainProportionMixer
        from llm_data_pipeline.mixing.upsampling import DomainUpsampler
        from llm_data_pipeline.mixing.curriculum import CurriculumScheduler

        docs = self._current_docs

        domain_cfg = cfg.get("domain_proportions", {})
        lang_cfg = cfg.get("language_proportions", {})
        mixer = DomainProportionMixer(
            domain_weights=domain_cfg if domain_cfg else None,
            language_weights=lang_cfg if lang_cfg else None,
        )
        docs = mixer.assign_weights(docs)
        mixer.print_distribution(docs)

        up_cfg = cfg.get("upsampling", {})
        upsampler = DomainUpsampler(
            upsample_factors={
                "code": up_cfg.get("code", 3.0),
                "math": up_cfg.get("math", 5.0),
                "wikipedia": up_cfg.get("wikipedia", 3.0),
                "educational": up_cfg.get("educational", 2.0),
            },
            max_epochs=cfg.get("max_epochs", 5),
        )
        docs = upsampler.apply(docs)
        upsampler.print_upsampling_plan(docs)

        total_target = cfg.get("target_tokens", 10_000_000_000)
        curriculum = CurriculumScheduler(total_target_tokens=total_target)
        curriculum.print_plan()

        self._save_docs(docs, "mixing")

    def _run_tokenization(self):
        cfg = self.config.get("tokenization", {})
        from collections import defaultdict

        from llm_data_pipeline.binary_dataset.shard_writer import SHARD_FORMAT
        from llm_data_pipeline.tokenization.encoder import TokenizationEncoder
        from llm_data_pipeline.tokenization.sequence_packer import SequencePacker

        base = Path(cfg.get("vocab_dir", "vocab_10"))
        raw_size = cfg.get("max_seq_len", 2048)
        if type(raw_size) is not int or raw_size < 3:
            raise ValueError(f"invalid tokenization.max_seq_len: {raw_size!r}")
        size = raw_size
        special = {}
        for k in ("bos_id", "eos_id", "pad_id"):
            val = cfg.get(k)
            if type(val) is not int:
                raise ValueError(f"invalid tokenization.{k}: {val!r}")
            special[k] = val
        attn_fmt = cfg.get("attention_mask_format", "document_id")
        if attn_fmt != "document_id":
            raise ValueError(f"unsupported attention_mask_format: {attn_fmt!r}")
        doc_boundary_marker = cfg.get("document_boundary_marker", False)
        if not isinstance(doc_boundary_marker, bool):
            raise ValueError(
                f"tokenization.document_boundary_marker must be a bool, got {doc_boundary_marker!r}"
            )

        encoder = TokenizationEncoder(
            str(base / "vocab.txt"),
            str(base / "merges.txt"),
            max_seq_len=size,
            bpe_path=cfg.get("bpe_binary"),
            **special,
        )
        encoder.load_vocab()
        self._tokenizer_assets = dict(encoder.asset_hashes)

        groups = defaultdict(list)
        allowed = self._validated_target_languages()
        for doc in self._current_docs:
            lang = doc.get("language")
            if not isinstance(lang, str) or lang not in allowed:
                raise ValueError(f"unmapped language: {lang!r}")
            groups[lang].append(doc)

        packed_docs = []
        for lang, docs in sorted(groups.items()):
            p = SequencePacker(
                seq_len=size,
                packing_algorithm=cfg["packing_algorithm"],
                document_boundary_marker=doc_boundary_marker,
                **special,
            )
            rows, masks = p.pack(encoder.encode_documents(docs))
            if masks is None or not rows or len(rows) != len(masks):
                raise ValueError("missing segmented output")
            for i, (row, mask) in enumerate(zip(rows, masks)):
                packed_docs.append(dict(
                    doc_id=f"{lang}_{i:010d}",
                    language=lang,
                    token_ids=row,
                    attention_mask=mask,
                    seq_len=size,
                ))
        if not packed_docs:
            raise ValueError("no packed rows")
        encoder.print_summary()
        # P2-M2: Defer run_manifest update until packing succeeds so failed tokenization never mutates manifest
        self._write_run_manifest({
            "tokenizer_assets": self._tokenizer_assets,
            "vocab_dir": str(base),
            "max_seq_len": size,
            "bos_id": special["bos_id"],
            "eos_id": special["eos_id"],
            "pad_id": special["pad_id"],
            "packing_algorithm": cfg["packing_algorithm"],
            "shard_format": SHARD_FORMAT,
        })
        self._save_docs(packed_docs, "tokenization")

    def _assert_safe_publish_target(self, target_dir: str) -> None:
        """Refuse to overwrite an existing directory containing legacy non-v3 shards."""
        from llm_data_pipeline.binary_dataset.shard_writer import (
            SHARD_MAGIC,
            SHARD_VERSION,
        )
        for root_dir, _, files in os.walk(target_dir):
            for fname in sorted(files):
                if not fname.endswith(".bin") or fname == "index.bin":
                    continue
                fpath = os.path.join(root_dir, fname)
                try:
                    with open(fpath, "rb") as fh:
                        hdr = fh.read(12)
                except OSError as exc:
                    raise ValueError(
                        f"[runner] Refusing to overwrite unreadable binary shard in {target_dir}: {fpath}"
                    ) from exc
                if len(hdr) < 12:
                    raise ValueError(
                        f"[runner] Refusing to overwrite non-v3 shard in {target_dir}: {fpath}"
                    )
                magic, version = struct.unpack("<8sI", hdr)
                if magic != SHARD_MAGIC or version != SHARD_VERSION:
                    raise ValueError(
                        f"[runner] Refusing to overwrite legacy non-v3 shard (version={version}) in {target_dir}: {fpath}"
                    )

    def _publish_staging_dir(self, staging_dir: str, target_dir: str):
        """Publish a fully checked staging directory by same-filesystem rename without TOCTOU."""
        parent = os.path.dirname(target_dir)
        backup_holder = None
        backup = None
        if os.path.exists(target_dir):
            if not os.path.isdir(target_dir):
                raise ValueError(
                    f"[runner] Refusing to overwrite non-directory output_root: {target_dir}"
                )
            self._assert_safe_publish_target(target_dir)
            backup_holder = tempfile.mkdtemp(
                prefix=f".{os.path.basename(target_dir)}.backup-", dir=parent
            )
            backup = os.path.join(backup_holder, "old")
            os.rename(target_dir, backup)
        try:
            os.rename(staging_dir, target_dir)
        except Exception:
            if backup and os.path.exists(backup) and not os.path.exists(target_dir):
                os.rename(backup, target_dir)
                backup = None
            if backup_holder and os.path.exists(backup_holder):
                shutil.rmtree(backup_holder, ignore_errors=True)
            raise
        else:
            if backup_holder and os.path.exists(backup_holder):
                shutil.rmtree(backup_holder, ignore_errors=True)

    def _run_binary_dataset(self):
        cfg = self.config.get("binary_dataset", {})
        tok_cfg = self.config.get("tokenization", {})
        from llm_data_pipeline.binary_dataset.shard_writer import (
            SHARD_FORMAT,
            ShardWriter,
        )
        from llm_data_pipeline.binary_dataset.index_builder import IndexBuilder
        from llm_data_pipeline.tokenization.encoder import (
            APPROVED_ASSET_SHA256,
            tokenizer_asset_hashes,
        )

        docs = self._current_docs
        if not docs:
            raise ValueError("binary_dataset requires non-empty documents")
        size = int(tok_cfg["max_seq_len"])
        allowed = self._validated_target_languages()
        version_prefix = self._validated_version_prefix(cfg)

        docs_by_lang: Dict[str, List[Dict]] = {}
        for doc in docs:
            lang = doc.get("language")
            if not isinstance(lang, str) or lang not in allowed:
                raise ValueError(f"unknown language for binary export: {lang!r}")
            ids = doc.get("token_ids")
            mask = doc.get("attention_mask")
            if not isinstance(ids, list) or not isinstance(mask, list):
                raise ValueError(
                    f"missing token_ids or attention_mask for {doc.get('doc_id')}"
                )
            if len(ids) != size or len(mask) != size:
                raise ValueError(
                    f"row width mismatch for {doc.get('doc_id')}: "
                    f"ids={len(ids)} mask={len(mask)} expected={size}"
                )
            if (
                "seq_len" not in doc
                or type(doc["seq_len"]) is not int
                or doc["seq_len"] != size
            ):
                raise ValueError(
                    f"declared seq_len mismatch for {doc.get('doc_id')}: "
                    f"{doc.get('seq_len')!r} != {size}"
                )
            docs_by_lang.setdefault(lang, []).append(doc)
        if not docs_by_lang:
            raise ValueError("no documents to export")

        assets = tokenizer_asset_hashes(
            str(Path(tok_cfg.get("vocab_dir", "vocab_10"))),
            tok_cfg.get("bpe_binary"),
        )
        if assets != APPROVED_ASSET_SHA256:
            raise ValueError("tokenizer assets do not match approved checkpoint hashes")
        self._tokenizer_assets = assets

        shard_size_mb = cfg.get("shard_size_mb", 512)
        output_root = os.path.abspath(self.output_root)
        parent = os.path.dirname(output_root)
        os.makedirs(parent, exist_ok=True)
        staging_dir = tempfile.mkdtemp(
            prefix=f".{os.path.basename(output_root)}.staging-", dir=parent
        )
        published = False
        try:
            writer = ShardWriter(
                output_dir=staging_dir,
                shard_size_mb=shard_size_mb,
                seq_len=size,
                mmap_enabled=cfg.get("mmap_enabled", True),
            )
            shard_paths = writer.write_all_languages(docs_by_lang)
            writer.print_summary()

            for lang, paths in shard_paths.items():
                if not paths:
                    raise ValueError(f"no shards written for language {lang}")
                expected_rows = docs_by_lang[lang]
                pos = 0
                for path in paths:
                    header, row_iter = writer.iter_shard_rows(path)
                    if header["language"] != lang:
                        raise ValueError("shard language mismatch")
                    if header["seq_len"] != size or header["version"] != 3:
                        raise ValueError("shard header contract mismatch")
                    for ids, seg in row_iter:
                        if pos >= len(expected_rows):
                            raise ValueError("shard has more rows than input documents")
                        expected_doc = expected_rows[pos]
                        pos += 1
                        if (
                            ids != expected_doc["token_ids"]
                            or seg != expected_doc["attention_mask"]
                        ):
                            raise ValueError(
                                f"readback mismatch for {expected_doc.get('doc_id')}"
                            )
                if pos != len(expected_rows):
                    raise ValueError("not all packed rows were persisted")

            index_info = None
            if cfg.get("index_enabled", True):
                builder = IndexBuilder(
                    output_dir=staging_dir,
                    version_prefix=version_prefix,
                )
                extra_metadata = {
                    "tokenizer_assets": assets,
                    "shard_format": SHARD_FORMAT,
                }
                index_bin, index_json = builder.build(
                    shard_paths, writer, self.config, extra_metadata=extra_metadata
                )
                meta = builder.verify_index(index_bin, index_json)
                if meta.get("format_version") != 3:
                    raise ValueError("index format version mismatch")
                total_sequences = meta["total_sequences"]
                if total_sequences != len(docs):
                    raise ValueError("index sequence count mismatch")
                if meta.get("total_tokens") != total_sequences * size:
                    raise ValueError("index total token count mismatch")
                table = meta.get("shard_table") or []
                for probe_idx in sorted({0, total_sequences - 1}):
                    ordinal, offset = builder.lookup(probe_idx, index_bin)
                    writer.read_shard_row(
                        os.path.join(staging_dir, table[ordinal]), offset
                    )
                index_info = {"index_bin": "index.bin", "index_json": "index.json"}

            export_manifest = {
                "tokenizer_assets": assets,
                "shard_format": SHARD_FORMAT,
                "vocab_dir": str(tok_cfg.get("vocab_dir", "vocab_10")),
                "seq_len": size,
                "languages": sorted(docs_by_lang),
                "total_sequences": len(docs),
                "total_tokens": len(docs) * size,
                "index": index_info,
            }
            with open(
                os.path.join(staging_dir, "run_manifest.json"), "w", encoding="utf-8"
            ) as f:
                json.dump(export_manifest, f, indent=2, ensure_ascii=False, sort_keys=True)

            self._publish_staging_dir(staging_dir, output_root)
            published = True
            self._write_run_manifest({
                "tokenizer_assets": assets,
                "binary_dataset": export_manifest,
            })
        finally:
            if not published and os.path.isdir(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)

        print(f"\n[runner] Binary dataset written to {self.output_root}")


def main():
    parser = argparse.ArgumentParser(description="Pre-training data pipeline runner")
    parser.add_argument("--config", required=True, help="Path to pretrain.yaml")
    parser.add_argument("--stage", nargs="+", help="Run specific stage(s)")
    parser.add_argument("--smoke-test", action="store_true", help="Run on 1000 docs only")
    parser.add_argument("--list-stages", action="store_true", help="List all stages")
    args = parser.parse_args()

    if args.list_stages:
        for i, s in enumerate(STAGE_ORDER):
            print(f"  {i+1:>2}. {s}")
        return

    runner = PipelineRunner(args.config)
    if args.smoke_test:
        runner.pipeline_cfg["smoke_test"] = True
        runner.smoke_test = True

    runner.run(args.stage)


if __name__ == "__main__":
    main()
