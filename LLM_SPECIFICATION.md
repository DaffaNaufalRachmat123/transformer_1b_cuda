# Model specification and capability forecast

**Baseline:** working tree at `c9b6480`, specifically [config_1b_128k.json](config_1b_128k.json). This is a 1.374B dense causal decoder. Its strongest supported claim is architectural capacity. There is no corresponding scored 260B-token checkpoint in the inspected results. A 128K window is neither a measured recall length nor a promise of 128K coherent output.

[Training and performance](LLM_FULL_PIPELINE.md) · [Data](LLM_DATA_PIPELINE_SPECIFICATION.md) · [Transfer](CLKT_ANALYSIS.md) · [Upgrades](PREDICTABLE_UPGRADE.md) · [Source index](LLM_SOURCE_INDEX.md)

## 1. What executes

```mermaid
flowchart TD
 A[UTF-8 and control tokens] --> B[Shared 98304 by 2048 embedding]
 B --> X[Residual stream]
 X --> N[RMSNorm and Q K V projections]
 N --> Q[Q and K normalization then rotary positions]
 Q --> M[Causal grouped attention: local or global]
 M --> O[Output projection]
 X --> R[Add]
 O --> R
 R --> F[RMSNorm and two FFN projections]
 F --> G[SwiGLU then down projection]
 G --> H[Add]
 R --> H
 H -->|next block| X
 H -->|after block 26| Z[Final RMSNorm and tied embedding transpose]
 Z --> T[Logits: loss or decoding]
```

Read `transformer/model_config.cpp:358+`, `arch_runtime.h`, `transformer.cpp`, `train_step.cuh`, `cuda/attn_kernels.cuh` and `scripts/infer_gpu.py:283–386` together. CPU reference, explicit CUDA training and PyTorch inference have different memory behavior. The config loader retains compatibility with older JSON: omitting hybrid attention or QK normalization keys can change the computation even when dimensions match. Save the resolved config with weights; a filename containing “1b” is insufficient.

|Quantity|Value and consequence|
|---|---|
|Vocabulary|98,304 rows, 16 special IDs, 256 byte bases, 98,032 merges; one shared output space|
|Stream|26 blocks, width 2,048, no separate language towers; the same weights are used at every position within a layer, not tied across blocks|
|Q/K/V|32 query heads, 8 key/value heads, width 64; four queries share a KV head; 512 KV channels|
|Attention|1-based blocks 4, 8, 12, 16, 20, 24 **and 26** global; remaining 19 have a 2,048-position inclusive causal window|
|Position|Interleaved rotary pairs, local base 10,000, final global base 5,000,000. [32K config](config_1b.json) uses 500,000 globally. No learned position matrix to resize.|
|FFN|5,632 channels per branch; CPU `swiglu` computes gate times SiLU(up); use actual tensor order when exporting|
|Regularization/updates|JSON lists decay 0.1 and clip 1.0; pretrainer CLI clip default 0.5. Runtime optimizer options matter.|

For each token normalize `x / sqrt(mean(x²)+eps)` with learned gain. After projecting, normalize Q and K over head width with separate shared 64-entry gains. Rotate each adjacent coordinate pair by its position-dependent angle. Head `h` uses KV head `floor(h/4)`; weight permitted keys with softmax of `q·k / 8`. Causality, document IDs when enabled, and local distance `<2048` all apply. A token at position 2,048 can directly attend to position 1 but not 0 in a local layer. Global attention can cross that distance **within** a document; it cannot recover a masked document. The residual and gated MLP then update the stream. This explains why two translations separated by a document boundary are a poor substitute for a paired training example.

### Parameter reconciliation

|Component|Calculation|Parameters|
|---|---:|---:|
|Tied input/output|98,304 × 2,048|201,326,592|
|Q and output per layer|2 × 2,048²|8,388,608|
|K and V per layer|2 × 2,048 × 512|2,097,152|
|FFN per layer|3 × 2,048 × 5,632|34,603,008|
|Gains per layer|2 × 2,048 + 2 × 64|4,224|
|Block subtotal|sum of four block rows|45,092,992|
|Final norm|2,048|2,048|
|**Total**|201,326,592 + 26 × 45,092,992 + 2,048|**1,373,746,432**|

Tying saves another 201.3M weights but still requires the vocabulary projection and accumulation of both input and output gradients. At 2 bytes/parameter the raw weights are 2.56 GiB; FP32 is 5.12 GiB. A **scenario** with 16 bytes/parameter (16-bit weights and gradients, FP32 master and two moments) needs 20.47 GiB before activations, scratch and communication. Actual optimizer, gradient types, sharing and allocation lifetimes determine peak. The two small experimental architectures (116,016,256 and 160,849,408 parameters) are different models.

## 2. Exact context accounting

Let `C` be the effective context and `P` the **fully rendered** token count, including BOS, roles, instructions, prior messages, retrieved source and tool responses. For a nonempty generation, strict admission requires `P < C` and `1 ≤ requested_new ≤ C−P`. CPU `--ctx` only reduces the configured ceiling (`transformer.cpp:13–24`). Use `--strict_context` to expose overflow rather than relying on permissive behavior. EOS can end generation early. Scoring is distinct: `tools/infer.cpp:690–712` requires the candidate sequence to be strictly shorter than the context in that path.

|C|Max prompt for one new token|Max prompt for 384 new|Max prompt for 2,048 new|Max new with 1,024 prompt|
|---:|---:|---:|---:|---:|
|1,024|1,023|640|impossible|0 (reject)|
|4,096|4,095|3,712|2,048|3,072|
|16,384|16,383|16,000|14,336|15,360|
|32,768|32,767|32,384|30,720|31,744|
|131,072|131,071|130,688|129,024|130,048|

At 128K, a one-token seed leaves at most **131,071** generated tokens; a 120,000-token prompt leaves 11,072. Neither bound describes a trained answer length. `tools/infer.cpp:460–510` defaults to 200 new, temperature 0, top-p .9, top-k 50 and repetition penalty 1.3 over 64 positions. `scripts/infer_gpu.py` defaults to 64 new. Compare backends using identical decoding settings; greedy with a penalty is different from raw argmax. Pretraining predicts shifted targets, with no reserved response segment. Stage 2–5 native default sequence cap is 1,024 total; RL defaults to six samples and up to 384 new, further limited by the longest prompt in the group (`train_cuda_unified.cu:2076–86`). A 900-token prompt leaves 124, not 384. Increasing the inference cap does not provide longer supervised traces.

**RL admission comes first:** `train_cuda_unified.cu:615–640` reserves `min(max(64,max_new),floor(max_seq/2))` and sets a minimum prompt cap of 16. Under defaults a rendered prompt above **640** is skipped, so the arithmetic 900-token example would never reach rollout.

**Measured native v10**, excluding wrappers: `Hi, how can I help you today?` = 9 tokens; `The lantern at Neral Station is blue.` = 11. One translation set of this statement measured EN/ID/JA/KO/ZH/AR = 11/11/11/14/13/13, all round-tripped. These are single examples, not conversion ratios. A 9-token raw prompt plus one BOS at 4K leaves 4,086; formatting it as chat changes that arithmetic.

### What will fit in memory?

For one sequence of length `T`, ideal retained cache bytes = `2 × 8 × 64 × bytes_per_scalar × (7T + 19 min(T,2048))`. CPU uses floats and bounded local storage. At 16 bits, 4K/32K/128K need 0.129/0.512/1.824 GiB; double for FP32. Full 26-layer retention at 128K would take 6.5 GiB at 16 bits. Multiply by live sequences, not by the number of query heads again.

**Critical exception:** `scripts/infer_gpu.py:327–370,517,582` slices local caches but prefills the whole prompt and materializes FP32 scores `[B,32,T,S]`. For B=1 and S=T, one tensor costs 2 GiB at 4K, 128 GiB at 32K and **2 TiB at 128K**. Softmax, masks, repeated KV heads and slices retaining backing storage add pressure. The local mask is applied after the multiply. The ideal cache estimate is not a GPU fit test. Use bounded query chunks with absolute positions and a verified memory-efficient attention kernel; check non-square causal alignment against CPU before trusting it. Concatenating growing K/V each decode step also copies history.

## 3. What each checkpoint might say

**Illustrative predictions, not generated text.** Assume clean six-language training, task-matched chat examples and successful updates. Each column starts from the preceding checkpoint; use completion prompts on base and proper role tags thereafter. Exact words have very low confidence. The useful prediction is which failure should become less frequent.

|Test|Base pretraining|After SFT|After DPO|After verifier RL|
|---|---|---|---|---|
|“I bought 3 packs of 12 and gave away 7. How many remain?”|“How many did I give away?” (worksheet continuation)|“You have 29 left.”|“29. Three packs give 36, minus 7.”|“29” if rewarded for final numeric answers; can still err on changed units|
|“Python: first even integer or None. No explanation.”|`def first_even(xs):` then possibly more examples|`return [x for x in xs if x % 2 == 0][0]` inside a function; fails empty input|`def first_even(xs): return next((x for x in xs if x % 2 == 0), None)` if edge handling was preferred|Same solution plausible if tests include empty, zero and negatives; weak tests may accept a shortcut|
|“Lampu di Stasiun Neral berwarna apa?” after only EN exposure|“Stasiun Neral terletak di …”|“Warnanya merah.” (fluent but wrong)|“Saya belum tahu.” if uncertainty is preferred|No inherent improvement from arithmetic/code reward; “Biru.” requires transfer or evidence|
|“In this excerpt `total = subtotal - discount`; explain in Japanese.”|`total = …`|“小計から割引額を引きます。”|“合計は小計から割引額を引いた金額です。”|Likely similar if Japanese retention is protected|
|“Fix all callers of a renamed type across 1,500 files.”|Continues a plausible file|“I’ll update the imports.”|May suggest a search and targeted tests|Can propose one tool call if trained on that schema; no evidence it can find all callers unaided|

SFT most directly changes instruction following and stopping. A preference loss shifts relative probability between offered responses, not factual coverage by itself. Verifier RL can reinforce solutions the policy sometimes samples and the grader distinguishes. If all six samples fail equally there is no relative reward signal. Neither DPO nor RL guarantees monotonic gains, especially after a narrow adaptation stage.

## 4. Actual evidence and release tests

|Saved artifact|Observation|Interpretation limit|
|---|---|---|
|`results/facts_eval_v8_honest.json`|10 per language, language compliance 10/10 in EN and JA; value hits 2/10 and 4/10|Fluency and knowledge diverge; tiny historical sample|
|`results/demo_eval_facts_ckpt.json`|“Bangladesh is in Asia.”; “Saint Kitts and Nevis is in North America.” for a founding date|Entity association can be right while relation is wrong|
|`results/baseline_facts_ckpt_multiskill.json`|25 per family; facts value .24, math answer 0, code presence 0, translation chrF .0353|Presence/overlap is not executable correctness|
|`results/translation_eval_final.json`|100 items; reported combined BLEU .72666 and chrF .38785; example turns wanting a kiss into `彼女にキスしたくない`|Inspect negation and metric scale; do not present raw score as percent correct|
|`results/q_*.json`|Historical F16, Q8_0, Q5_K_M, Q4_K_M: 3/10 EN and 3/10 JA; Q4_0: 4/10 and 3/10|One changed answer does not establish a quantization improvement|

For a real forecast update, freeze prompts before training. At every checkpoint record hash, tokenizer, theta, template, stopping policy, raw generations and failure counts. Measure held-out NLL per language and bits per UTF-8 byte, answer and language jointly, exact arithmetic, hidden executable tests, refusal on unknowable items, citation accuracy and long-distance retrieval by quartile. Include paired differences and confidence intervals by independent task. Run base completion and chat separately to isolate formatting effects. Check CPU vs GPU next-token logits on short, boundary and post-window inputs. `scripts/convert_to_gguf.py:21–28` warns that a stock full-attention/single-base reader changes this architecture; compare native logits before attributing a regression to quantization.

**Two review checks:** shape accounting includes shared QK gains and only one embedding. Counterexample to the nominal capacity claim: a dense GPU prefill can exhaust memory long before cached decoding would. Counterexample to “good language = good recall”: the v8 factual results above.
