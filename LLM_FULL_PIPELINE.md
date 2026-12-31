# Training, evaluation and performance audit

**Recommendation: validate the sampler before funding a long run.** The eight-phase trainer changes sequence length correctly in its schedule, but a native reproduction shows the dataset staying at phase index 3. Generic preprocessing, the repository-agent CLI and factual grading also have reproducible failures. This report describes repairs; no implementation files were changed.

[Architecture and predictions](LLM_SPECIFICATION.md) · [Data contracts](LLM_DATA_PIPELINE_SPECIFICATION.md) · [CLKT](CLKT_ANALYSIS.md) · [Repository roadmap](PREDICTABLE_UPGRADE.md) · [Per-file audit index](LLM_SOURCE_INDEX.md)

## Scope and verification ledger

Working tree based on `c9b6480`, including pre-existing edits and deletions. The index accounts for 950 tracked paths: 32 absent locally, 15 outside this general-model audit, 903 inventoried. Mechanical scan: 897 UTF-8 texts, 476,657 lines including data/logs, 417 source files with 139,011 lines; 323 Python ASTs, 1,743 top-level definitions. JSON, JSONL and notebook parsing reported no exceptions. Binary hashes, language parsing and source counts establish coverage, **not** semantic verification of every line, dependency or notebook. Key algorithms were traced manually and selected failure paths exercised. Ignored downloads, remote runs and external library internals were not exhaustively audited. No `nvcc` here: CUDA execution, gradient parity, peak VRAM, collectives and current-model training speed are open tests.

|Evidence|Observed result|
|---|---|
|`python3 -B -m unittest discover -s scripts -p 'test_*py'`|67/68 passed locally; BUG-19 expected 5% facts, got 0%.|
|Same suite in a temporary copy after `python3 -B scripts/build_crosslingual_holdout.py`|68/68 passed with `labse_bpe_colab`, scripts, pipeline, eval fixtures, configs and v10 copied. This establishes a fixture dependency; it does not repair the checkout.|
|`python3 -B -m unittest discover -s scripts/agent_compaction -p 'test*py'`|6/6 passed; actual CLI invocation still fails.|
|C++17 `tools/test_clkt_packer.cpp` plus dataset, tokenizer, model config|All packer tests passed. They do not cover the eight-phase handoff.|
|CPU inference build and argument probe|Compiled; agent invocation rejected `--temp`. No checkpoint inference implied.|
|Native v10 and generic smoke/fixtures|Native sample round-trips; generic encoder PAD corruption, overlength packing and empty smoke success reproduced.|
|Saved pilot indexes and grader|684/684 record byte checksums matched; raw index hashes mismatched after newline conversion. Grader accepted negation. See CLKT report.|

```mermaid
flowchart TD
 A[Freeze splits, v10, configs and manifest] --> B[Native dataset and exposure audit]
 B --> C[Pretrain on shifted active targets]
 C --> D[Save model, optimizer, counters and sampler]
 D --> E{Phase evaluation complete and acceptable?}
 E -->|no| F[Stop promotion and inspect]
 E -->|next phase| C
 E -->|base accepted| G[Stage 2 assistant SFT]
 G --> H[Stage 3 preference fork]
 H --> I[Optional stage 4 phone specialization]
 H --> J[Stage 5 verifier RL]
 I --> J
 J --> K[Retention, capability and export parity]
```

This is a recommended gated workflow. `scripts/train_pipeline.py:441,693–744` defaults to **pretrain,sft** and handles pretrain, SFT and DPO only. Phone and RL require separate native stage invocations. A phase gate is not guaranteed when evaluation flags are disabled. Treat launcher, config, manifest and checkpoint as separate inputs.

## 1. Pretraining contract

|Entry|Defaults or intended choice|
|---|---|
|`transformer/train_cuda.cu:100–121`|AdamW, cosine, 2B initial token setting, batch 8, sequence 2,048, accumulation 1, document masking, z-loss 1e−4. Presets can replace an implicit budget.|
|`scripts/train_pipeline.py:109–145,454–486`|`config_1b.json`, `vocab_10`, 180B explicit, sequence 4,096, no preset, Muon, WSD, LR .0006, clip .5, 262,144 global slots, auto recompute and CE chunks of 2,048.|
|`5D_PLAN.md` v3.5 intent|`config_1b_128k.json`, `260b_128k`, 260B, end decay 25B. The default wrapper is not this run.|

**Argument contract to verify**, not a claim the current build is ready: `--arch_config config_1b_128k.json --vocab_dir vocab_10 --curriculum 260b_128k --max_tokens 260000000000 --optimizer muon --lr_schedule wsd --wsd_decay_tokens 25000000000 --global_batch_tokens 262144 --grad_ckpt auto --ce_chunk_size 2048 --z_loss 0.0001 --grad_clip 0.5`. Use native flags or explicitly forward them; supply the audited data/checkpoint directories and a measured microbatch. Do not attach a 180B CLKT manifest. `train_cuda.cu:2040–2099` checks manifest totals and warns on a truncated preset. With an explicit 180B budget the schedule stops 1.5B into p2. WSD defaults at 260B are warmup min(2%,1.5B)=1.5B and decay 26B starting at 234B, one billion earlier than planned; default shape `1−sqrt(progress)` to minimum zero. A different theta for the same tensors changes predictions: match the evaluation config to the phase.

|ID|Sequence|Increment B|End B|Global theta|Slots per 262,144 / sequence|
|---|---:|---:|---:|---:|---:|
|0|4,096|152|152|500,000|64 sequences|
|1|8,192|26.5|178.5|500,000|32|
|2|16,384|17|195.5|750,000|16|
|3|32,768|14.5|210|1,000,000|8|
|4|65,536|12|222|2,500,000|4|
|5|131,072|13|235|5,000,000|2|
|6|16,384|15.5|250.5|5,000,000|16|
|7|131,072|9.5|260|5,000,000|2|

Source `train_cuda.cu:663–680`. At 128K, four ordinary data-parallel ranks with just one sequence each already require 524,288 slots per update. Accumulation cannot be fractional. Recalculate optimizer steps, LR and update noise before changing world size. Only 22.5B/260B ≈ 8.65% of slots are scheduled at 128K, and actual document spans can be much shorter.

### Curriculum reproduction

**P0, reproduced without CUDA.** `train_cuda.cu:2121–2147` constructs `ds_cfg` without replacing `pretrain_dataset.h:361–366`’s four legacy rows. The dataset constructor initially searches by sequence length. `pretrain_dataset.cpp:766–781` only sets `stage_idx_` if the new ID is in bounds, while changing sequence unconditionally. It then applies quotas and language weights using that index. Minimal C++ body linked with `transformer/pretrain_dataset.cpp`, `transformer/model_config.cpp`, `bpe/bpe_tokenizer.cpp` (`-std=c++17 -I. -Ibpe -Itransformer`):

```cpp
#include "transformer/pretrain_dataset.h"
int main() {
    PretrainDatasetConfig c; c.seq_len = 4096;
    PretrainDataset d(c);
    unsigned lengths[] = {4096,8192,16384,32768,65536,131072,16384,131072};
    for (unsigned i=0; i<8; ++i) {
        d.transition_phase(i,lengths[i]);
        std::cout << i << ' ' << d.current_seq_len() << ' ' << d.current_stage().name << '\n';
    }
}
```

Observed: `Phase1_basic`, `Phase2_medium`, `Phase25_transition`, then `Phase3_long` for **3,4,5,6,7**. Lengths follow the array. In the six-language code/math default branch p6–7 therefore use 14.9% code and 11.1% math instead of 20% and 14.4%. At nominal 25B that means **1.275B fewer code and 825M fewer math tokens** before overrides, missing buckets and actual delivery effects. p4–5 share the middle language weights but can still have wrong phase-specific quotas. This is a control-flow reproduction, not observed corpus consumption.

**Fix design:** construct the dataset curriculum from resolved trainer phases, pass explicit initial phase before discovery and prefetch, reject invalid IDs, and restore by phase ID rather than length. p2/p6 and p5/p7 repeat lengths. Test uninterrupted transitions and fresh resume at each phase, same-length different quotas, a delayed prefetch thread, stale generation discard and per-rank stream parity. The timed pause loop at `pretrain_dataset.cpp:770` is not proof of quiescence; test slow I/O and use an acknowledged barrier before mutable state changes. Verify realized quotas, not just printed labels. `5D_PLAN.md` phase/language and domain tables sum correctly to 260B; rounding to sample weights changes code 34.50→34.543B, math 24.20→24.213B and mixed 11.70→11.699B even with correct stages.

## 2. One optimizer update, including failure paths

1. At a phase transition save/evaluate as configured, change rotary tables, compute feasible microbatch and accumulation and flush old shards. `budget_progress()` at 248 uses `g_tokens_processed` normally and committed exposed tokens with a CLKT manifest. Record packed slots, supervised labels, exposed content and completed versus committed pairs separately.
2. Prefetch packed IDs. CPU constructs shifted targets, same-document masks and reset positions (`train_cuda.cu:2840–2911`). Upload IDs and masks. `train_step.cuh` is the manual forward/backward path, not a generic autograd call. CUDA context/allocator/tensor files manage streams, lifetimes, memory arena and dtype. Verify that temporary buffers survive asynchronous consumers.
3. `cuda/attn_kernels.cuh:320+` tiles forward 64×32 and backward 32×32 at head dimension 64. Online softmax maintains a running maximum and rescaled normalizer/output rather than storing the entire score matrix. Causal/window/document predicates must agree in forward, dQ and dKV. Grouped queries contribute to the same KV gradients. Check tail tiles, all-masked regions, different document IDs and positions 2047–2049; a passing short single-document sample cannot cover these.
4. Tied projection uses `X Eᵀ`. For an active row, CE = `logsumexp(z)−z[target]`; pretraining adds a configurable squared log-partition penalty, derivative contribution `2λ logsumexp(z) softmax(z)`. Check reported CE separately from regularization. `cuda/ce_embed_kernels.cuh`, `cuda/cuda_kernels.cu` and `train_step.cuh` handle fused reductions and embedding gradients. Chunking the **rows**, not vocabulary, preserves the full softmax. Two 16-bit buffers at 2,048 × 98,304 require **768 MiB**, not 512. The input lookup and output projection both update the same table.
5. Accumulate microbatch sums with a common CE scale. `train_cuda.cu:2799+,3150–58` compensates for averaged all-reduced gradients via the average active count; averaging independently normalized microbatches would bias short ones. Check nonfinite loss, gradients, overflow and rank agreement before committing. Read counters can advance on skipped steps; exposed/loss/committed counters advance on successful steps (`3325–3350`). Validate the optimizer’s actual skip signal with injected nonfinite data.
6. `adamw_cuda.cuh` uses moment estimates and decoupled decay. Hybrid `muon_cuda.cuh` uses Nesterov momentum on selected matrices, Frobenius normalization, five quintic Newton–Schulz iterations using the smaller Gram dimension, shape scaling `0.2√max(R,C)` and decay. Embeddings and vectors use AdamW. This changes update geometry, compute and checkpoint state. Compare validation loss at equal cost, not immediate throughput alone.
7. Save paired weights, optimizer/master tensors, counters, configuration and per-rank sampler state. `train_cuda.cu:1803–1827` initializes masters from loaded reduced-precision weights unless full state is restored. `2152–2183` verifies step, world size and manifest when **both** marker and rank state exist; a missing file bypasses that block. Require a complete generation for exact resume, with a distinct intentional weights-only fork mode. Validate pending evaluation obligations and generation before continuing. For ordinary resume the progress-derived data seed is not proof of byte-identical sampling. Compare next record IDs and next optimizer update after a forced interruption.

## 3. Post-training algorithms and defects

|Stage in `transformer/train_cuda_unified.cu`|Data and objective|Important qualification|
|---|---|---|
|2 SFT, 410–504, 1586+|JSONL `text` with role tokens. Mask at assistant marker predicts first answer token; final answer token predicts end. Skip overlength/empty masks, batch by padded length, optimize active-token CE.|Filename exclusions are not split isolation. Count skipped examples by task/language. Full `[B×S,V]` logits and dlogits here, not the pretrain chunk path.|
|3 DPO, 517–579, 1718–1950|`system,prompt,chosen,rejected`; skip pair if either exceeds cap. Mean masked log probabilities from `cuda/cuda_ops.cu:864+`; fixed reference and trainable policy. Chosen and rejected gradients accumulate with opposite signs.|Length-normalized, clipped variant rather than canonical summed [DPO](https://arxiv.org/abs/2305.18290). Keep reference hash fixed.|
|4 phone, 1364,1586|Same CE path with phone directory and LR multiplied by .3.|Name “adapter” does not establish a frozen base or LoRA. Separate `lora.cpp` is not evidence that this stage uses it. Test general retention.|
|5 RL, 596–655, 1998–2395|`prompt`, optional `system`, `task`, `lang`, expected output or tests. Sample N=6, score via `scripts/rl_verifier.py`, standardize rewards per prompt, update response tokens with reference penalty.|Rule-based group-relative training, not a demonstrated general reasoning upgrade. The printed token loss is not average reward.|

**P1: SFT/phone DDP averages rank means.** Lines 886–943 divide by local active count, then 865–872 average gradients across ranks. With 10 supervised tokens on rank A and 90 on B, A gets 50% weight rather than 10% under global token mean. If the goal is one-GPU equivalence, reduce active counts and scale local sums by world/global count before averaging. Test the same concatenated batch with deliberately unequal masks and zero-active rank. This is a mathematical discrepancy, not a CUDA measurement.

**P1: DPO loss/derivative mismatch.** Let `m=(policy_c−ref_c)−(policy_r−ref_r)` using mean log probabilities. Logged loss `softplus(−.1 clamp(m,−4,4))`. Code at 1862–1889 zeros the factor only for `m≥4`. At `m=−5` the displayed loss is locally constant but the update still pushes chosen up with magnitude `.1 sigmoid(.4)≈.05987` before batch/token normalization. Decide whether to keep a useful linear tail below −4 and log the consistent surrogate, or use the literal two-sided derivative (risk: no signal for severe losses). Finite-difference −5, −3, 0, 3, 5. Do not silently change the algorithm during speed tuning.

**P1: reward integrity.** `rl_verifier.py:216–345` normalizes math answers and checks code I/O or assertions. Score on independently curated hidden tests in isolated workers. In `train_cuda_unified.cu:2216–2247` rewards start at zero; missing/invalid IDs can look like failed solutions. Require exactly one finite score per ID and distinguish infrastructure failure. A group `[1,0,0,0,0,0]` has advantages approximately `[2.236,−.447,…]`; uniform rewards give zero advantage. `2356–59` uses `r=CE_policy−CE_ref=log(ref/policy)` and scale `(adv−β(1−exp(clamp(r,−20,20))))/(G×active_response_length)`. Verify the penalty direction with a two-token toy model; it can remain active on uniform groups. Report reward variance, all-fail/all-pass, parse/timeouts, hidden pass rate and retention separately.

## 4. Evaluation and promotion

|Question|Existing evidence path|Required stronger check|
|---|---|---|
|Can it continue held-out text?|Phase NTP and loss logs|Stratified independent document NLL, bytes-normalized loss and exact tokenizer identity.|
|Can it use long evidence?|`scripts/eval_ntp_phase.py:49–59,221–230` puts a needle first, repeats filler capped at 64,000 **characters**, accepts substrings and first four characters of first-step top-five text.|Measure real BPE lengths and positions; vary distractors and require full answer plus citation. This gate cannot certify 128K recall.|
|Did knowledge transfer?|`eval_crosslingual_transfer.py`, `eval_6lang_suite.py`, `eval_dapt_retention.py`|Closed-book vs supplied evidence, unseen controls, matched known facts, all languages, per-category regressions.|
|Does code work?|`eval_multiskill.py`, `scripts/code11/`, agent harness|Build and test held-out repositories. A code block, chrF or model claim does not count as success.|
|Can we ship another runtime?|`tools/infer.cpp`, `scripts/infer_gpu.py`, `convert_to_gguf.py`, `tools/llama_runner.cpp`|Tokenizer and logits before/after conversion at local-window boundaries; then quantized task deltas and memory.|

For each stage persist model hash, tokenizer, input/split hashes, build flags, prompt versions, raw predictions, per-record failures and separate evaluation status. Keep dev for selection and run locked test once. A skipped evaluation, empty corpus or missing prediction artifact is incomplete, never a win. Use paired resampling over independent groups and predeclare acceptable regressions.

### Mini-benchmarks, wrappers and mobile boundaries

The following fixture results are **historical reports** in `wrapper/experiment/README.md` and `wrapper/experiment/parity/README.md`, not new CUDA runs.

* The synchronous CPU shim implements seven fixture kernels for RMSNorm, SwiGLU and rotary forward/backward including a gain conversion. A deliberately incorrect rotary inverse is the negative control. The MLX worker on M3 Pro reportedly passed four groups in 14 launches. Matching half-precision `00 3c` for the printed all-ones RMS scalar at seven widths only checks that scalar.
* `wrapper/experiment/gemm` tests operand reversal, transpose layouts, cancellation and FP16 stores against a scalar oracle with exactly representable inputs. The reported 415,786 matching values support layout correctness, not real-data cuBLAS parity or speed.
* `wrapper/experiment/attention` uses B=2, S=7, Q/KV=20/5, head width 64. NumPy FP64 oracle, prefix invariance and deliberately wrong masking/group gradients are useful controls. Extend to 32/8 and both sides of the 2,048 boundary with document resets before relying on it for this config.
* `wrapper/experiment/parity/ce_embed.py` uses 513 vocabulary columns, fractional masks and repeated IDs. The recorded MLX scatter fixture is exact against its NumPy reference; CE is numerical. Full RTX state parity still requires matched real captures including the optimizer. IPC and per-launch copies make these correctness fixtures unsuitable for throughput projections.
* `mobile/README.md` describes older 204M Q4_K_M and `vocab_6` assets, whereas `mobile/tokenizer_test_vectors.json` declares v10. **New check:** all 13 vector ID lists matched `scripts/bpe_reference.py` with v10. Neither Swift nor Kotlin was executed. Pin the model/tokenizer pair, then test the native ports, Android JNI and iOS runner with the same vectors and logits. The documented workflow passes pre-encoded IDs rather than relying on a generic GGUF tokenizer.

## 5. Throughput: measured evidence before optimization

Source: [historical benchmark](deploy_bundles/Mode_A/gpu_benchmarks.md), **492M**, normally batch 8 per GPU × 512. These are host-specific observations, not measurements for the current architecture, market quotes or long-sequence capacity.

|Hardware|Historical global tok/s|Interpretation|
|---|---:|---|
|V100S|6,800–6,900|Historical $0.193/h at 6,800 ≈ $7.88/B tokens|
|RTX 4090|12,631|$0.366/h ≈ $8.05/B; batch 14 recorded only 9,500|
|RTX 5090|16,400|$0.613/h ≈ $10.38/B; fastest of these singles|
|3090 Ti / A100 SXM4|7,300 / 9,300|Do not rank by advertised FLOPS|
|3090 single → dual|6,400–7,000 → 9,000|64–70% scaling efficiency; recorded step .6→.9 s|
|L40S single → dual|12,600 → 18,400|1.46×, 73% efficiency|

Costs above use `1e9 / (3600 × tok/s) × hourly_rate` without interruptions. Dual 5090 provisioning failures are **not** throughput samples. A crude parameter-only sanity check gives `12,631 × 492M/1373.746M ≈ 4,524 tok/s` on the 4090 **if** utilization matched and the model fit. It ignores context, optimizer, recompute and memory, so do not budget from this number. For production sum `phase tokens / measured committed global rate` across phases, adding evaluation, checkpoint and restart time. At hypothetical sustained 10K/100K/1M global tokens/s, 260B alone is 301/30.1/3.01 days.

### Recommended optimization order

|Priority and owner|Keep the mathematical objective|Tradeoff and proof|
|---|---|---|
|1 `train_cuda.cu`, `cuda_monitor.cu`, `pretrain_dataset.cpp`|Trace CPU wait, transfer, forward, backward, optimizer, exposed NCCL, saves and eval. Sweep feasible batch/accumulation at constant global slots and same sample order.|Start with 1/2/4/8 where possible. Larger batches can lose. Exclude warmup but include a separate end-to-end number.|
|2 dataset, `cuda_context.cu`, `cuda_allocator.h`|If data-bound, cache native per-record IDs with offsets and policy hashes; preserve exact selection and document masks. Double-buffer pinned transfers with events, reuse allocations.|Extra storage/host RAM and stale-cache risk. Compare batch hashes on restart. Existing prefetch and staged loss copies mean some overlap already exists.|
|3 `train_step.cuh`, CE kernels, unified trainer|Sweep chunk rows 512/1024/2048/4096: ideal paired buffers 192/384/768/1536 MiB. Extend exact chunking to post-training, retain full softmax, accumulate tied gradients in FP32.|Smaller chunks cost GEMM launches; recomputation saves VRAM but adds FLOPs. Compare gradients, not just loss.|
|4 `cuda_ddp.h`, trainers|Profile topology and communication tail. Bucket gradients as they become complete, reduce after final microbatch, overlap lower-layer backward; keep tied embedding last.|Synchronization/order and extra buffer cost. Require same globally normalized update and rank-wide skip decisions. At 73% efficiency equal-priced dual GPUs cost about 37% more per token.|
|5 `attn_kernels.cuh`, `cuda_ops.cu`|Tune tile shape, occupancy and shared-memory use by architecture. Evaluate an exact memory-efficient attention backend with GQA, local, causal and segmented masks.|Floating-point order may change. Reject if it leaks across documents, drops last-global behavior or alters local indexing. Use [FlashAttention-2](https://arxiv.org/abs/2307.08691) as a design reference, not an assumed multiplier.|
|6 `train_cuda_unified.cu`, `infer_gpu.py`|Cache fixed-reference DPO log probabilities keyed by full token IDs/mask/reference; reuse prompt KV for RL samples; use tiled prefill.|Reference invalidation and sampler reproducibility; compare candidate scores, stop positions and peak allocation.|

**Different experiments:** FP8 (`cuda_fp8.cu`), changing optimizer, fewer global layers, a smaller vocabulary, new data mixture, truncation or skipping evaluation change precision, objective, coverage or evidence. Benchmark them separately. For bottleneck fraction `f` made `s` times faster, ceiling `1/(1−f+f/s)`; doubling a 20% component yields only 1.11× overall. [NVIDIA CUDA Best Practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html) and [NCCL collectives](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/collectives.html) support profiling and overlap, not a project speed claim.

**Acceptance protocol:** pin commit, config, GPU/driver, clocks, build/dtype, host, corpus hash, masks, global slots and seed. Run `cuda/grad_check.cu` via the matching build and add reference comparisons where coverage is missing. Warm 20 updates, time 100 or more, repeat on three seeds/hosts as appropriate. Record median and p95 step, active labels/s, committed exposure/s, peak allocated/reserved memory, rank skew, overflow, loss trajectory and dollars per committed billion. Check short and full-window cases, phase switch, partial final batch, forced interruption, unequal rank masks and one checkpoint cycle. Require a repeatable end-to-end gain above noise with no mask/counter changes and numerical differences inside predeclared dtype tolerances. No measured gain is claimed here.

**Two review checks:** schedule totals and arguments were reconciled against both entry points; a separate native transition test invalidated the assumption that the trainer and loader share phase identity. DDP and DPO counterexamples also show why a finite loss alone is insufficient.
