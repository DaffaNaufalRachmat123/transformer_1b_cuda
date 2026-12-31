# Corpus, tokenizer and loader specification

**Decision:** use the native v10 text loader as the reference contract. The generic Python pipeline is useful for experimentation, but its current encoder, packing and shard output cannot be substituted for this trainer. A “passed” smoke test produced zero usable documents here. Baseline `c9b6480` plus local edits; [file inventory](LLM_SOURCE_INDEX.md), [training](LLM_FULL_PIPELINE.md), [transfer design](CLKT_ANALYSIS.md).

## 1. Two different routes

```mermaid
flowchart TD
 A[Source snapshots and rights metadata] --> B[Specialized corpus builders]
 B --> C[Clean by domain and language]
 C --> D[Dedup and holdout audit]
 D --> E[UTF-8 text buckets]
 D --> F[Validated paired records and source facts]
 F --> G[Text plus separate byte indexes and manifest]
 E --> H[Native discovery and weighted sampling]
 G --> H
 I[Native BPE trainer or pinned v10] --> J[Native encoder]
 H --> J --> K[Pack, prefetch and mask]
 K --> L[CUDA trainer]
 M[Generic YAML runner] --> N[Python quality and filtering]
 N --> O[Generic encoder and sequence packer]
 O --> P[Binary shards: different contract]
```

Arrows represent data dependencies, not one working end-to-end invocation. `5D_PLAN.md` is a target; local files do not prove delivery of 260B clean tokens. Distinguish raw download bytes, decoded documents, unique accepted v10 tokens, physical slots, committed exposures, and active loss positions. They will not match. Do not add alignment, language and domain totals together: these are overlapping views.

### Specialized path and handoffs

|Owner|Role|Check before handing off|
|---|---|---|
|`scripts/build_opsi1_103b_13domains.py`, `build_opsi1_v35_5dom_patch.py`|Source-specific extraction, quotas, code grouping, math, volume aggregation. Patch describes +3.5B math, +4B code, +3B books/STEM.|Manifest actual revision, license, source ID, bytes, decoded hash and v10 counts. Targets and estimates from older vocabularies are not measurements.|
|`scripts/clean_dedup_corpus_180b.py:151–210,268–590,635+`|Repair mojibake, route prose/code/parallel data, remove repetition and OCR artifacts, MinHash and holdout checks.|Check encoding before decoding legacy compressed IDs. Retain source-to-output mapping and rejection examples by script.|
|`scripts/clean_v4_seven_layer.py:42,56–95,145+,469+,673+`|Alternative cleaner with 64-component signatures, contamination guard, prose and code paths and vocabulary checks.|Parameterize machine-specific paths. Do not assume chaining two cleaners improves retention.|
|`labse_bpe_colab/pair_ok.py`, `scripts/filter_parallel_labse.py`|Heuristics and LaBSE similarity, default threshold .70, direction overrides, numerical checks and candidate quarantine.|Calibrate per direction; a high embedding score can hide swapped values, negation or reversed relations.|
|`llm_data_pipeline/mixing/crosslingual.py:40–122,146–433,452–561`|Number normalization, allowed edges, paired/interleaved rendering, semantic chunks, UTF-8 text and external index.|Verify actual bytes, tokenizer identity, whole-pair fit and shifted target position. No inferred transitive parallel edges.|
|`scripts/build_crosslingual_holdout.py:760–821`, `compile_clkt_plan.py:124–261`|One exposure language, separate probes/unseen controls, integer phase budgets and subquotas.|Keep indexes, prompts, answers and manifests outside discoverable training roots. Require nonempty streams and feasible repeat limits.|
|`transformer/pretrain_dataset.cpp:1100+,1454+,1665+,2005+,2183+,2337+`|Discover, classify, sample, decode records, enqueue token sequences and track spans.|Compare delivered IDs and counts to intended language/domain/tier/phase. A directory name alone is not evidence.|

### Generic modules and libraries

`llm_data_pipeline/configs/pretrain.yaml` describes a different four-language, 100B, older `vocab_6` setup with safety/dedup switches off. Inspect the effective YAML and runtime dependencies rather than extrapolating from the module list. `pipeline_runner.py` gathers JSONL into Python lists; `acquisition` and `provenance` track acquisition, `extraction` handles document content, `cleaning` normalizes it, `language_id` classifies, `quality_scoring` assigns features, `safety`, `deduplication`, `contamination` and `filtering` decide eligibility, `mixing` weights survivors. `inspection`, `monitoring` and `data_registry.py` support reporting. `sft` and `dpo` build distinct supervision formats. `multimodal_runner.py` orchestrates additional vision/voice paths; the specified decoder consumes token IDs, not raw media.

The Python scripts use `datasets`/PyArrow for source tables, compression readers for transport, NumPy for numerical operations, optional fastText/CLD3 for identification and learned multilingual embeddings for bitext. The smoke run reported CLD3 unavailable; record the actual backend. Pin versions, model revisions and normalization settings. A successful import does not establish that a learned model ran. `quality_scoring/composite.py:40–64` combines model quality, `clip(100/perplexity,0,1)`, readability, information density and education/5 by weight. Perplexities 20 and 95 both contribute 1; compare distributions per script/domain, not one global cutoff. Low perplexity can also mean copied boilerplate.

## 2. Native tokenizer contract

1. `tools/train_bpe.cpp` drives `bpe/bpe_tokenizer.cpp`. Training pretokenization handles whitespace, digits and script boundaries; preserve newlines and indentation. The exact separator line is excluded from merge learning. Normalize **before** counting and use the same policy later. Do not normalize significant code whitespace or rename Unicode identifiers.
2. Start from named controls plus all byte values. Count adjacent symbol pairs weighted by occurrence. The heap chooses frequent pairs; the inverted word index limits updates to affected words. `apply_merge_and_update` at 741+ computes local pair-count deltas and reduces them. Repeated patterns such as `aaaa` must merge non-overlapping occurrences; compare incremental counts with a fresh recount on tiny fixtures. Parallel counting and checkpoint restart also need tie-order tests.
3. At inference recognize controls, segment ordinary text, represent bytes and apply learned merges in rank order. This is not a Unicode-character lookup. Check `encode_chunk_common`, `encode_text_common`, text loading at 1733+ (real `#` merges) and binary loading at 1791+. `scripts/bpe_reference.py` is a parity candidate, distinct from the generic encoder. Compare **ID sequences**, not just lengths or decode success.
4. `bpe_v10.bin` and `vocab_10/{vocab,merges}.txt` describe 98,304 entries and 98,032 merges. BOS/document marker `<|endoftext|>` = 0, response end `<|end|>` = 4, PAD = 15. ID/EN/JA/KO use dedicated 11–14, ZH/AR use `[ZH]`/`[AR]` text (`common/clkt_schema.py:38–60`). IDs 16 and 17 are already bytes. A new tokenizer changes embedding/output semantics even if its size is identical.

**Golden set:** test all six languages, composed/decomposed marks, Arabic and ASCII digits, no-space CJK, tabs, CRLF, `#`, emoji, empty input, literal role markers, a marker split across chunks and long code. For ordinary text require native binary = native text = reference IDs, byte round-trip and zero PAD. For control-containing text specify escaping and expected control count. Cache keys should contain tokenizer hash, source hash, normalization version and BOS/EOS policy.

## 3. Loader, weights and actual supervision

The native directory path searches text-like `.txt`, `.jsonl`, `.tsv` files, not the generic `.bin` format. Prefer explicit UTF-8 documents separated by a line exactly `<|endoftext|>`. `file_uses_separator` probes the first MiB; a larger first document can conceal the format. Newlines inside a document matter. With random seeks the loader may skip to the next boundary. Test first/last records and very large documents; `max_doc_bytes=8192` bounds processing chunks and is not automatically a maximum context. Verify one document ID survives internal chunking.

In ordinary sampling, a file's weight is bucket weight × effective context-tier weight × file bytes / available bytes in that bucket and tier (`pretrain_dataset.cpp:1454–1550`). Missing tiers redistribute probability. The printed 128K target tier mix is 10/5/10/10/15/50% for 4/8/16/32/64/128K. This is not 100% full-length material. Indexed pairs and facts bypass that ordinary byte normalization; the quota logic treats them specially. Track actual content and active labels, since repeated short records spend more on boundaries.

|Default six-language plus code/math bucket|p0, 152B|p1–5, 83B|p6–7, 25B intended|
|---|---:|---:|---:|
|EN prose|15.0%|9.5%|3.6%|
|ID|9.5%|9.3%|9.0%|
|ZH|10.9%|10.7%|10.5%|
|JA|11.7%|11.6%|11.3%|
|KO|12.3%|12.1%|11.8%|
|AR|17.0%|16.7%|15.4%|
|Code|11.3%|14.9%|20.0%|
|Math|7.5%|11.1%|14.4%|
|Mixed|4.8%|4.1%|4.0%|

Each column sums to 100%. From `pretrain_dataset.h:103–118`, subject to detected buckets, environment overrides and manifest logic. Intended weighted totals: code 34.543B, math 24.213B, mixed 11.699B. The plan’s effective EN share counts English embedded in other domains; direct EN prose weights cannot verify it. `5D_PLAN.md:52–66` estimates 60.85B EN exposures / 52.36B unique ≈1.16 passes. Verify unique tokens **after** all filtering and cross-source clustering. Equal token shares are not equal semantic coverage: compare aligned paragraphs, facts and fertility per language.

**Blocking discrepancy:** the native dataset defaults to four legacy stages; phase ID can freeze at 3 while length advances. Thus the third column is a specification, not reliable execution. See [reproduction and impact](LLM_FULL_PIPELINE.md#curriculum-reproduction).

**Mask example** (`train_cuda.cu:2850–2906`): `[0,A,4,0,B,4,15]` gives shifted active predictions `0→A`, `A→4`, `0→B`, `B→4`; no loss from EOS to next BOS, into PAD or from the final slot. Positions restart with each document. `TokenPacker::try_feed_pair` must fit the record atomically. One internal BOS/EOS can break intended pair visibility. `target_begin` identifies a boundary for auditing, not an instruction to train only the translation. Prefix tokenization can disagree with full-text tokenization across a merge; test that the proposed token index actually matches a stable prefix. In debug mode check span continuity, positions and loss at `target_begin−1`.

## 4. Reproducible faults and preventive tests

|Priority and evidence|Why it matters|Proposed repair and acceptance test|
|---|---|---|
|Block generic encoding: `tokenization/encoder.py` with v10 text vocabulary and no BOS/EOS produced 17 IDs including 6 PAD for `Hi, how can I help you today?` vs 9 native; `ネラル駅のランタンは青色です。` produced 45/45 PAD; `فانوس محطة نيرال أزرق.` 39/40 PAD. All three round-trips failed.|Character/hex-fallback assumptions do not match byte vocabulary. Generic EOS defaults to 0.|Use one native implementation or parity-tested binding; fail on unknown control policy or ordinary PAD. This result does **not** indict native CUDA input.|
|Block generic packing: `tokenization/sequence_packer.py:70–124`, length 4, docs `[16,17]` and `[18,19]` → `[16,17,0,18,19]`, `tokens_wasted=-1`, `tokens_used=6`.|Fit check ignores separator; sorted single open bin is next-fit decreasing, not first-fit. Long documents are truncated.|Charge boundary before fit; use configured EOS, explicit split/continuation policy, sum non-PAD slots once. Assert exact length, nonnegative waste, ID conservation.|
|Block generic interchange: `binary_dataset/shard_writer.py` pads with zero and does not preserve the packer's document mask in token payload.|BOS and PAD are different. A file can be readable yet semantically wrong.|Version header, uint32 IDs (98,303 exceeds 65,535), byte order, checksums, segment lengths, label semantics, matching reader; compare next-batch tensors before adoption.|
|High: `python3 -B -m llm_data_pipeline.smoke_test` returned success: 100 validated → 96 cleaned → 21 unique → 21 clean → **0 filtered survivors** → 0 weighted.|No positive end-to-end example; an empty pipeline looks healthy.|Require known survivors and known rejections per stage, nonzero labels, write/read round-trip and a native batch. Keep a separate expected-empty negative test.|
|High: `pipeline_runner.py:69–83,592–615` takes counts too late, uses character lengths as bytes and loses language in token grouping; most stage errors can continue.|False retention, biased multilingual accounting or stale downstream output.|Snapshot inputs before each stage, use UTF-8 byte counts, carry IDs and language tuples, invalidate descendants on failure. Inject one failed stage and require no promoted output.|
|High: `build_opsi1_v35_5dom_patch.py:198–220` falls back to language or `misc_code` for missing repository identities and uses character lengths in byte budgets.|Unrelated files can look like one repo; multibyte text can exceed byte caps.|Keep unknown repos standalone, count encoded bytes and v10 tokens separately, test two unrelated same-language records.|
|Risk: `clean_v4_seven_layer.py:56–95` signatures sample a prefix and limited shingles.|Same boilerplate can hide different bodies; non-space scripts follow different shingling behavior.|Verify candidates over full normalized text and compare unique suffixes. Audit precision/recall by script and domain before deletion.|

Minimal independent Python reproduction from repository root:

```python
from llm_data_pipeline.tokenization.encoder import TokenizationEncoder
from llm_data_pipeline.tokenization.sequence_packer import SequencePacker
e = TokenizationEncoder('vocab_10/vocab.txt', 'vocab_10/merges.txt')
e.load_vocab()
for text in ['Hi, how can I help you today?', 'ネラル駅のランタンは青色です。', 'فانوس محطة نيرال أزرق.']:
    ids = e.encode(text, False, False)
    print(len(ids), ids.count(15), e.decode(ids) == text)
p = SequencePacker(seq_len=4)
print(p.pack([{'token_ids':[16,17]}, {'token_ids':[18,19]}]), p.stats)
```

## 5. Recommended production sequence and NeMo Curator decision

1. Snapshot source identity, revision, rights, retrieval date, language hints and group keys. Preserve raw bytes separately. Quarantine malformed encoding and retain reversible transformations. Split by repository/fork, book, URL family and multilingual entity cluster before learning filters; reconcile duplicate clusters across splits, keeping evaluation isolated.
2. Extract main content, normalize prose conservatively, preserve code and equations, identify language by paragraph. Keep intentional bilingual material in a separate stream; sample naturally mixed documents before enforcing a single-language purity cutoff. Remove template/navigation duplication and sensitive identifiers. Audit false rejects with human samples by script.
3. Hash normalized exact duplicates globally, then generate fuzzy candidates by MinHash/LSH. For ideal independent 8×8 bands, retrieval probability at Jaccard .8 is `1−(1−.8⁸)⁸ ≈ .77`, **not** a hard .8 threshold. Verify candidate overlap and choose representatives by quality and provenance. Semantic clustering can collapse valid translations or distinct dates; protect linked versions and evaluate conflicts.
4. Compare held-out prompts, solutions and paraphrases with exact spans, n-grams and entity/value relations across scripts. A 13-gram guard alone misses short or translated leaks. Rebuild after merging all streams. Freeze held-out clusters across pretraining, SFT, preferences and RL.
5. Stream immutable partitions rather than collecting the corpus into lists. At 260B IDs, even uint32 alone is 1.04 TB decimal before metadata; materializing Python objects is much larger. Hash every partition, record rejection reasons, count native tokens and choose quotas **after** quality gates. Dry-run through the actual C++ loader, including resume.

|Approach|Advantages|Costs and decision|
|---|---|---|
|Current scripts plus streaming CPU shards|Cheap local diagnosis, exact custom boundaries, easy to inspect|Many variants and host paths; prefix MinHash and memory growth. Establish this deterministic reference first.|
|[NVIDIA NeMo Curator deduplication](https://docs.nvidia.com/nemo/curator/curate-text/process-data/deduplication)|Distributed exact, fuzzy and semantic workflows; GPU acceleration and partitioning for large collections|Ray/GPU environment, shuffle, storage and scheduling costs; output requires adapter. Start with exact + fuzzy on matched partitions, not a wholesale rewrite.|
|Semantic dedup after lexical filtering|Finds paraphrases and copied meaning|Embedding cost, threshold bias and lost bilingual bridges. Use as review queue until a labeled sample shows net benefit.|

Compare implementations on identical 1% stratified snapshots plus cross-partition duplicate pairs. Record accepted unique v10 tokens/hour and per dollar including I/O, peak RAM/VRAM, duplicate precision/recall, clean retention per language, leakage, and downstream held-out NLL at fixed consumed tokens. Keep the winner only if quality gates hold. [FineWeb](https://arxiv.org/abs/2406.17557) motivates controlled filtering ablations; [DataComp-LM](https://arxiv.org/abs/2406.11794) compares curation under controlled training; [Lee et al.](https://aclanthology.org/2022.acl-long.577/) document duplication effects. English web results do not validate thresholds for Arabic, Japanese or source code.

**Two review checks:** the plan and sampler tables reconcile algebraically, but the phase guard blocks faithful delivery. The independent smoke, Unicode and exact-fit counterexamples disprove the assumption that passing stage logs establish a usable training batch.
