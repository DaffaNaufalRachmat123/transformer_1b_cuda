# Cross-lingual knowledge transfer: what the experiments establish

**Verdict:** the repository contains two proof protocols, an additional CrossIC-PT experiment, reproducible preflights and training fixtures. I found no saved scored A/C or A0/A1 comparison establishing a winner. The most informative next experiment is matched source-only facts with independently varied alias support and context pairing, evaluated both closed-book and with English evidence. Do not commit the full mixed budget on the strength of a clean leakage audit alone.

Baseline `c9b6480` working tree. [Data](LLM_DATA_PIPELINE_SPECIFICATION.md) · [Training](LLM_FULL_PIPELINE.md) · [Model](LLM_SPECIFICATION.md) · [Index](LLM_SOURCE_INDEX.md)

## 1. What counts as transfer?

Train only on the English claim **“The Varen Guild was founded in 1642.”** The fictional probe `sf-013` in `eval_data/clkt/probes.jsonl` specifies English as source. Other languages may learn the entity alias and the relation *on other entities*, never this entity–relation–value triple. At test time give only a target-language question. Below are **gold examples**, not model outputs.

|Language|Question|Acceptable answer|
|---|---|---|
|EN|When was the Varen Guild founded?|The Varen Guild was founded in 1642.|
|ID|Pada tahun berapa Serikat Varen didirikan?|Serikat Varen didirikan pada tahun 1642.|
|JA|ヴァレン組合は何年に設立されましたか？|ヴァレン組合は1642年に設立されました。|
|KO|바렌 길드는 몇 년에 설립되었습니까?|바렌 길드는 1642년에 설립되었습니다.|
|ZH|瓦伦行会成立于哪一年？|瓦伦行会成立于1642年。|
|AR|في أي عام تأسست نقابة فارين؟|تأسست نقابة فارين عام ١٦٤٢.|

Repeat with a value that must be translated: an EN-only blue lantern should yield *biru / 青 / 파란색 / 蓝色 / أزرق*. Contrast dates with names, colors, negated statements and multi-hop questions. A shared number can be copied without proper target-language generation. A name in a different script can fail before recall is even attempted.

```mermaid
flowchart LR
 A[EN-only entity relation value] --> B[Shared decoder updates]
 C[Aliases without values] --> B
 D[Relation paraphrases on other entities] --> B
 E[Question in target language] --> F[Identify entity and relation]
 B --> F --> G[Recover value] --> H[Express in requested language]
 I[Optional retrieved English passage] --> G
```

The same embeddings, attention, MLPs and output matrix receive gradients from all languages. No explicit translation table routes every query through English. Similar contextual representations can make a learned relationship accessible from a new surface form. Shared parameters can also specialize in disjoint scripts, overfit a template or interfere. Training EN knowledge does not mathematically imply recall in ID/JA/KO/ZH/AR. Adjacent segments expose a conditional prediction signal **only from earlier to later**; reversing order is a distinct intervention. Whole documents in different masked segments still share updates, but cannot directly attend to one another.

**Incidental bilingual data:** bilingual headlines, glosses, translated names in parentheses, parallel manuals, citations, captions and code comments create natural bridges. A monolingual classifier may discard them or retain mostly boilerplate. Sample at paragraph level, estimate substantive bilingual token mass, label alias/translation/comparable/unrelated and audit temporal or numeric contradictions. Measure before/after filtering. Without the actual frozen corpus there is no defensible estimate of its spontaneous bilingual percentage or how many “English-only” facts also appear elsewhere.

## 2. Reconstructing prior work

|Artifact|Verified content|What remains unknown|
|---|---|---|
|`results/clkt/p0_smoke/run1.json`, `run2.json`|Byte-identical preflight, seed 42, 4,096, `sample_data_10mb`, revision `fd53a4b58d778a457d5acc17ed5b080b7fca6ca8`|No independent training replicates or transfer scores.|
|`results/clkt/p1_audit.json`|12 declared exposures, 12 docs scanned, zero confirmed leaks, missing or excess exposures in that scan|No evidence a checkpoint learned those facts.|
|`results/clkt/pilot_4k/`|12 manifests, four arms × seeds 42/43/44 using a historical 180B plan as basis. `eval_data/clkt` has 6 dev, 6 test, 6 unseen, 6 evidence QA records.|No proof of delivered quotas, completed updates or statistical significance.|
|Proof 1: `scripts/run_clkt_proof_150usd.sh`|`config_proxy_120m.json` (116.016M), 4K, 2M probe, warm ceiling 120M, A/C up to 45M each; 360 exposed, 60 unseen, repeat default 48. Budget sizing can shrink both stages.|Need resolved budget, logs, checkpoint IDs, source scores and paired predictions. Preparing multiple seeds does not prove all trained.|
|Proof 2: `scripts/run_clkt_proof_v2.sh`, `build_clkt_v2_from_local_d.py`|160.849M proxy, warm cap 180M, alias mix setting .025, 90M nominal per arm; 360 exposed, 60 unseen, six source paraphrases, anchor vs linked-script tracks. A/C fork copies common weights. Completion, paraphrased, MC10, NLL, greedy and evidence tests specified.|Seed 42 evaluation commands use `--allow_below_threshold` and several explicitly ignore nonzero exit codes. A completed shell script is not proof all evaluations passed.|
|CrossIC: `scripts/build_crossicpt_mini_exp.py`, `run_crossicpt_mini_exp.sh`|4K, A0 separated vs A1 interleaved comparable chunks; nominal 90M each, 10% alignment, 1.8% facts, 320-token chunk policy, common alias material.|Different intervention from A/C. Need a matched scored comparison before selecting it.|

The search included local result paths and available Git result filenames. No saved `predictions.jsonl`, `mc_scores.jsonl` or six-language proof reports surfaced for those forks. External runs may exist. Older EN/JA fact, translation and quantization scores in [the specification](LLM_SPECIFICATION.md) are neither six-language trials nor matched causal evidence. Comparing v1 to v2 would change size, warmup, data, repetition and evaluation simultaneously.

### What the four pilot arms actually vary

|Arm|Alignment / facts / filler|Pair structure|Intended comparison|
|---|---|---|---|
|A|5 / 5 / 90%|60 pairs split into 120 docs; 0 paired directions; 1,000,618 total incl. 618 compensation|Control with same underlying sentences but different boundaries|
|B|5 / 5 / 90%|60 paired docs, five directions, 1M|B−A combines pairing and conventional direction exposure|
|C|5 / 5 / 90%|60 paired docs, 30 directions, 1M|C−B tests direction rotation if content is matched|
|D|10 / 5 / 85%|30 directions, 1M|D−C trades filler for more alignment; not a free gain|

**Integrity pass.** All 81 referenced text entries matched recorded file hashes. Zero of 81 raw index hashes matched local LF files; all 81 matched after reconstructing CRLF. Every one of 684 indexed record byte slices matched its checksum. This is evidence of newline-dependent manifests, not corrupted text. `crosslingual.py:452+` writes text bytes but opens index in text mode; `compile_clkt_plan.py:97` hashes bytes. Pin UTF-8 LF at creation and Git checkout, regenerate hashes and validate on two platforms. Do not weaken integrity checks to accept arbitrary differences.

**Exposure counterexample.** Same ordered fact-shard hashes across arms do not prove the same delivered doses. For C/42 the six index token totals are EN 32, AR 54, ID 34, JA 45, ZH 44, KO 44 = 253. With 16 deliveries per record, nominal indexed content capacity is **4,048**, far below 5% × 1M = 50,000. Even adding two wrappers per 12 records per pass gives only 4,432. This is a capacity calculation assuming the intended cap, not a delivered count. `pretrain_dataset.cpp:1680–1690,1846–1890` uses record-level eligibility; audit actual increments, discarded prefetch and rank multiplicity. The production alignment capacity guard at 606+ is not a substitute for fact capacity validation. V2’s zero repeat limit removes that ceiling, introducing memorization risk. Log per-record and per-fact counts, not only percentages.

**Missing-fixture reproduction.** `scripts/run_clkt_pilot.py:170–211,434–450`, `compile_clkt_plan.py:183`, `test_clkt_plan.py:403–435`: when `data/clkt/manifests/exposures.jsonl` and training shards are absent, a requested 5% stream became zero. Regenerating the holdout in an isolated copy restored all 68 Python tests. Make the unit fixture self-contained and refuse an unsatisfied nonzero request. The 12-record manual fixture has just two sources per language overall, one per split per language: a single correct answer can change an entire direction from 0 to 100%.

## 3. Alternatives and integration costs

|Method|Concrete intervention|Strength|Failure mode and integration|
|---|---|---|---|
|Shared multilingual baseline|Separate EN and ID texts on unrelated topics|No new loss; reveals transfer already present|Weak linkage, incidental duplicates. Audit mixed paragraphs and use a matched unpaired control.|
|Direct parallel, rotated|“The Nivo museum opened in 1910.” then `Museum Nivo dibuka pada 1910.` Reverse on other samples.|Precise local alignment and translation signal|Needs validated pairs; can teach translation instead of unaided recall. `filter_parallel_labse.py`, `valid_edges`, `render_pair`; keep Varen out.|
|CrossIC-PT|Alternate related EN and JA paragraphs about museum exhibitions and collections without literal translation|More comparable material, ordinary NTP, context conditioning|Topic similarity can be superficial or contradictory. Group by entity and section, rotate leading language, compare shuffled-topic control.|
|Alias plus relation bridges|`Varen Guild ↔ ヴァレン組合` without a date; teach “founded” ↔ “設立” on different entities|Direct test of cross-script entity binding|Aliases aid recognition but can leak an answer that is itself an entity. Audit each relation, include alias-free test.|
|Target-language QA SFT|Indonesian questions and natural responses about disjoint examples|Improves extraction and language compliance|Can mask absent knowledge and contaminate probes. Compare before/after on unseen templates.|
|Contrastive alignment or teacher distillation|Match pooled representations or target distributions for equivalent non-probe prompts|Explicitly pressures shared meaning|New loss, negative mining, memory, gradient and teacher-quality risks. Requires `train_step.cuh`/trainer work; defer until data-only baselines plateau.|
|Translate the fact into all languages|Teach Varen’s date in all six languages|Strong positive control for acquisition|No longer EN-only transfer. Useful for product-critical facts in a separate track.|
|Retrieve English evidence or translate query to EN and back|Retrieve the source sentence for the Japanese question, cite it and answer in Japanese|More controllable, updateable and inspectable for rare knowledge|External index, latency, entity disambiguation and grounding checks. Score as open-book, not parametric transfer.|

**Research interpretation.** [Wu et al., CrossIC-PT](https://aclanthology.org/2025.emnlp-main.1380/) report gains of 3.79%, 3.99% and 1.95% for Llama-3.1-8B, Qwen2.5-7B and Qwen2.5-1.5B respectively on their multilingual evaluation. Those are adaptation results on existing models, not expected percentage-point gains for this from-scratch model or EN-only probes. [Liu et al.](https://aclanthology.org/2025.findings-emnlp.113/) find frequency dominates in OLMo-7B and observe limited early transfer particularly for named-entity relations. This motivates early-vs-late ablation, not a fixed optimal 4.8%. [ECLeKTic](https://arxiv.org/abs/2502.21228) uses Wikipedia availability across 12 languages to approximate asymmetry and finds even strong models struggle conditional on source knowledge. Synthetic exposure control and natural rare facts answer complementary questions. [LaBSE](https://aclanthology.org/2022.acl-long.62/) supports multilingual similarity filtering, not factual equivalence certification.

### CrossIC implementation review

`llm_data_pipeline/mixing/crosslingual.py:224–259,329–431` uses exact token counts only when given a tokenizer, otherwise bytes/token estimates. Policy for 4/8/16/32/64/128K: chunk targets 320/384/448/512/768/1,024 and total caps 3,600/7,400/15,000/30,000/60,000/120,000; language maxima 2/3/6/6/6/6. Render tagged blocks in rounds without a translation marker. Count the final document after concatenation. The first non-opening block sets a byte boundary, not all cross-language dependencies.

**Reproduced boundary case:** `render_crossic_pt_chunks({'en':'apple '*1024,'id':'satu '*1024}, ['en','id'],1024,120000,BPEReference())` reported adjacent span **2,056** and 2,060 total tokens. Headers and separators consume budget too. The metadata span is an estimate, not a measured attention map. Even perfect adjacency does not mean every token sees every related token: causal order, skipped languages and six-way rotation matter. Enforce tokenized span bounds including markers and verify aligned sentence positions. Reserve overhead or shrink blocks dynamically; compare attention-eligible coverage per direction. The 180B/220B CrossIC plans are not automatic integration with the 260B schedule.

## 4. How to score without fooling ourselves

For source `s` and target `t`, let `K_s` be exposed facts answered correctly in source. `transfer = count(K_s and value_t)/count(K_s)`. `combined_transfer` also requires target language compliance; the code at `eval_crosslingual_transfer.py:944–980` still divides by **source value hits**, not source combined hits. Report source accuracy, unconditional target accuracy, conditional value and combined scores, counts and errors. Denominator zero is undefined. Example: 100 facts, 60 source hits, 18 of those correct in target and 12 in target language → 30% conditional value, 20% combined; unconditional target accuracy still needs the other 40 outcomes.

* **Grading bug reproduced** at `grade_prediction:196+`: both “The Varen Guild was not founded in 1642.” and “The Varen Guild was founded in 1642 or 1720.” returned `correct=True, combined_ok=True`. Bare `1642` returned factual true, language unknown, combined false. Add relation-specific extraction, negation, conflicting answers, word boundaries and blinded native review. Include Arabic digits and calendar units. Track abstention separately.
* **Recognition vs generation:** `run_mc_scoring:576–647` skips invalid candidate sets; require expected row counts. It computes `−log p(true suffix)` from the supplied suffix scores and softmax probability over candidates separately. MC10 chance is 10% with balanced random guessing; the greedy unseen threshold of 5% cannot be applied to MC10. Match candidate type, token length and frequency, rotate ordering and compare length-normalized diagnostics. A correct rank does not imply free recall.
* **Scorer risk:** `tools/infer.cpp:690–712` reuses a shared prefix cache. `transformer.cpp:324–346` writes local ring slots modulo capacity. When prefix plus suffix writes exceed the window, later candidates can see an overwritten prefix. Compare fresh prefill vs cached candidate scores in both orders at 2,047/2,048/2,049 and longer; snapshot/restore touched slots if needed. This is a static risk, not a demonstrated failure in the short 256-context runs. Reject finite `−1e9` overflow sentinels as missing rather than ranking them.
* **Selection bias:** if A knows 80 facts and gets 24 target hits, C knows 40 and gets 16, transfer rises 30→40% while total correct drops. Compare the intersection of known facts, all exposed facts and source acquisition separately. Bootstrap entities/groups, not their five translations as independent trials. Report seed variance; use one preregistered primary contrast and label the other 30-direction tests exploratory.
* **Gate:** `classify_eval_gate:1076+` distinguishes passed 0, failed control 1, incomplete 2, inconclusive 3 and failed threshold 4. Defaults include 30 valid directions, one known per source, source accuracy .25, combined .05 and unseen maximum .05. One known is a smoke floor, not enough to promote. Preserve return codes and fail closed on missing artifacts.

## 5. Next experiment and decision rule

1. Freeze v10, splits, hidden entity IDs, source statements and paraphrases. Keep all six directions as sources for asymmetry; preregister EN→five as primary. Hold out new aliases, prompts, relation categories, unseen facts and a separate fully translated positive control. Audit actual sampled records including warmup, filler, preferences and eval caches.
2. Establish acquisition first. Match the warm weights, optimizer reset policy, update count, total active labels, exposure count per fact and language, padding and filler. Save the first and last sample hashes and delivered quotas per arm. If even source completion fails, improve acquisition or use a trained base before spending on more transfer arms.
3. Run A0 separated vs A1 comparable interleaving and a same-length **unrelated** interleaving control. Separately compare exact rotated pairs at the same content budget. Test aliases on/off across both arms using matched warm branches. A 10% proxy contrast tests detectability, not optimal production dosage. Validate any winner at the actual planned 4–5% and after SFT, DPO and RL.
4. Evaluate native completion, paraphrased completion, chat, MC10, evidence reading and prompted EN-pivot independently. Require raw predictions, candidate scores, gate JSON, failure log, actual cost, config, warm hash and seeds. Never include gold in the question. If evidence QA succeeds while closed-book fails, retrieval is a practical remedy, not proof of internal recall.
5. **Proposed promotion standard:** at least three independent seeds, enough shared-known EN entities for the effect size, paired 95% lower bound above zero on target-language-correct recall, no material source/retention regression and clean negative controls. For scale, a single binomial rate near .5 needs about 385 independent examples for ±5 points at 95%; paired power depends on discordance and clustering. With 180 test facts evenly split, only 30 EN source facts exist before conditioning. Use that as screening, not a narrow confidence claim.

**Prediction:** strongest early gains are most plausible on anchor recognition and evidence-conditioned QA. Cross-script free generation, unseen aliases and compositional facts are harder. If only MC improves, report recognition. If only language improves, report expression. If target-only accuracy rises but the unseen control rises too, investigate leakage or guessing. The two review passes checked artifact identity and capacity, then challenged causal interpretation with negation, window and denominator counterexamples.
