# Predictable upgrades for 1,000–1,500-file repositories

**Start with the current 1.374B model, a tested 16–32K working window, repository search and recoverable state.** Treat 128K as a capability to validate. If retrieval finds the right source but edits still fail, compare a 2.005B depth-only model with the current one. If the model misses files, improve navigation first. Feeding an entire repository to a larger model is unlikely to be the cheapest remedy.

This is a decision plan, not a trained-model benchmark. [Model](LLM_SPECIFICATION.md) · [Performance and training](LLM_FULL_PIPELINE.md) · [Measured file sizes](LLM_SOURCE_INDEX.md)

## 1. How large is a real repository?

Native `bpe_v10.bin`, each eligible source file separately without wrappers: **417 files, 139,011 lines, 2,368,360 tokens**, median 2,768, mean 5,679.52, sorted element at index `floor(.9N)` 12,598, maximum 77,329. This is a source-heavy ML repository, not a representative sample of every frontend or Go application. The index records the exact scope and local hashes. Tokenize the actual target checkout before purchase decisions.

|Raw window|Files individually fitting out of 417|Illustrative whole median-size files with 25% reserved|
|---:|---:|---:|
|1,024|67|0|
|4,096|257|1|
|8,192|337|2|
|16,384|391|4|
|32,768|410|8|
|65,536|414|17|
|131,072|417|35|

Fitting **any one** file is not fitting all files. Here, `transformer/train_cuda.cu` 69,532 + `pretrain_dataset.cpp` 39,499 + `pretrain_dataset.h` 11,062 = **120,093**. Add `train_step.cuh` 13,844 and the total hits 133,937 before the task, logs and answer. The compaction package alone accounts for 25,961 source tokens. This entire source inventory needs at least 19 raw 128K windows or 25 at 75% payload, even with perfect splitting.

|Scenario, excluding wrappers|1,000 files|1,500 files|Minimum 128K calls at 98,304 source tokens/call|
|---|---:|---:|---:|
|Small, 500 tokens/file|0.50M|0.75M|6–8|
|2,768 each, using measured median as a scenario|2.768M|4.152M|29–43|
|Same mean as this inventory|5.680M|8.519M|58–87|

These are sequential coverage bounds, not the number of calls needed to fix a ticket. Most tickets require a small connected subgraph. Even 1,500 outlines at 100 tokens each occupy 150K. Keep the full index outside the prompt and first retrieve a directory-level map plus likely symbols. Exclude generated copies, dependencies and build artifacts from default retrieval while retaining paths for explicit lookup.

## 2. Current harness: what is usable and what fails

`scripts/agent_compaction/ast_outline.py` uses Python AST with fallback and custom brace-aware Go and TS/TSX scanners. They are useful for line spans, not full type resolution. `obs_compactor.py` shortens search, errors and edit observations. `state_renderer.py` rebuilds a prompt from the ticket, compact state and latest observation. `runner.py` parses JSON, executes search, outline, read, edit and run_test, blocks immediately repeated calls and records traces. Library default 12 steps; `run_agent_cli.py` defaults to 14, preset 2,048 and 320 new tokens. Six unit tests passed; the following separate cases show what they miss.

|Severity and verified case|Behavior|Repair and acceptance condition|
|---|---|---|
|P0 CLI `run_agent_cli.py:34–47` vs `tools/infer.cpp:490–530`|Compiled CPU infer rejected `--temp`. Wrapper also omits required config and vocabulary/binary.|Use `--temperature`, explicit `--config` and `--bpe` or `--vocab`, match BOS/template and request strict context. Test one actual model response parsed as JSON through the wrapper. Avoid double-wrapping already-rendered chat.|
|P0 accounting `state_renderer.py:40–83,165–227`|Looks for absent `bpe_v9.bin`, falls back to ceil(UTF-8 bytes/3). `WorkingState(repo='demo',ticket='fix formatting')` with observation `'1.'*700`, preset 1024: reported **506**, v10 `BPEReference.encode` with BOS **1,428**. Even the observation line alone exceeded the input allowance in native measurement.|Use the checkpoint’s exact tokenizer everywhere, cache by hash, reserve BOS and actual output, enforce final bound or return an explicit budget error. Test dense punctuation, CJK and long paths.|
|P0 completion `runner.py:275–327`|In a temporary two-line file task, a stub passing `run_test('unrelated')` immediately produced `success=True`, “All verification tests passed.” and no edits.|Controller owns required tests and acceptance criteria. Require all mandatory checks against the final diff, evidence for each requirement and a valid no-change reason when appropriate.|
|P1 edits `runner.py:254–274`|Two identical `a = 1` lines; an edit intended for the second replaced line 1. Uses first match.|Require unique anchored context, current content hash and expected span. On mismatch reread; verify diff and parse before progressing.|
|P1 compaction|Preset 1,024 reserves 340 → 684 prompt; 2,048 reserves 560 → 1,488. Renderer can discard inspected spans, shorten ticket, then drop **all** state. Character floors can still exceed budget.|Persist requirements and verification ledger outside model text. Pin identifiers and references; retrieve detail instead of losing it. Synchronize reserve with `--max_new_tokens`.|
|P1 scope and persistence|Current structural languages do not include native C++/CUDA. Trace history in memory does not by itself provide crash recovery. Existing unrelated work can appear in a Git diff.|Add compile-database-aware indexing for native code; save a starting diff and per-action deltas, persist a revisioned event log. Test resume against modified files.|

The `scripts/code11/compacted_steps.py` dataset builder contains compact SFT trajectories, wrong-range/loop preference negatives and tool tasks, often constrained to 1,024 tokens. The builder and the runtime can use different counters. `repo_reward.py` is a distinct repository evaluation path. Verify that structured tool rewards actually reach the chosen training stage: a math/code verifier does not automatically grade navigation. Hold out whole repositories and forks, not merely prompt hashes. Replay traces against the correct pre-edit revision to prevent gold-diff hints in the observations.

## 3. Proposed long-horizon loop

```mermaid
flowchart TD
 A[Ticket and immutable acceptance list] --> B[Query symbol, text and dependency indexes]
 B --> C[Rank paths and inspect focused ranges]
 C --> D[Save evidence with path, hash and span]
 D --> E{Enough evidence?}
 E -->|no| B
 E -->|yes| F[Anchored edit and diff review]
 F --> G[Run mandatory tests and inspect failures]
 G -->|failed| B
 G -->|passed| H{Every requirement covered?}
 H -->|no| B
 H -->|yes| I[Report verified change]
 D --> J[External evidence and action log]
 F --> J
 G --> J
 J --> K[Compact state and recover exact excerpts]
 K --> C
```

**Retrieval.** Index revision, path, imports, exports, definitions, callers, related tests and package boundaries. Start lexical search with ticket strings and failure locations; expand one dependency hop in both directions. Rank exact symbol definitions, direct callers and tests above generic semantic matches. Diversify across packages and remove duplicate hunks. Embedding search can find concept matches but adds latency and can miss exact identifiers. Use language-server/AST edges where supported and search fallback for dynamic dispatch, re-exports, generated types and string references.

**Working set.** Example proposed 32,768 budget: 2,048 pinned instructions and requirements + 2,048 current plan and evidence ledger + 4,096 ranked outlines + 14,336 active source spans + 4,096 diff and failing test + 2,048 recent actions + 4,096 output. Count the fully rendered prompt. For a 16K model halve these starting allowances, then rebalance according to the task. For a single JSON action 4,096 output is usually excessive; return unused reserve to source only after measuring action lengths. Narrow the active set instead of copying every prior search result.

**Compaction rule, proposed:** before each call, if the next observation would exceed input capacity or current usage exceeds 75% of it, compress to 50–60%. First discard repeated successful logs, then replace inactive source with content-addressed references, then collapse completed steps. Keep exact requirements, unresolved contradictions, pending checks, last failure, active diff and rollback references. Record action, result, revision, origin and confidence. Reopen by ID when an assumption becomes relevant; after an edit invalidate stale line numbers and dependent test outcomes. A summary cannot authorize a destructive edit against an unseen current file.

```json
{
  "goal": "Use the same curriculum phase in trainer and sampler",
  "required": ["eight transitions", "resume p6", "old schedules still work"],
  "evidence": [{"path":"transformer/pretrain_dataset.cpp","lines":[766,781],"revision":"c9b6480","finding":"phase index guarded by dataset schedule size"}],
  "hypothesis": "trainer does not pass its phase vector",
  "last_check": "CPU reproduction: p6 length 16384, stage Phase3_long",
  "pending": ["verify dataset construction", "test p2 and p6 separately"],
  "edits": []
}
```

**Worked prediction for this ticket:** a short-context model given only `transition_phase` may suggest removing the guard. That would allow invalid indexing of `current_stage()`. With a retrieved constructor, config and trainer handoff it can instead propose passing the complete curriculum before dataset initialization. A useful next action is `{"tool":"search","query":"PretrainDatasetConfig"}`. Require regression evidence for p2 and p6, which share length but not phase. This illustrates why retrieval plus a counterexample matters more than merely reading a longer contiguous file.

**Second scenario:** “Rename `Invoice.total` to `grossTotal` internally; keep the public JSON key `total`.” A plausible shallow answer renames everything, breaking clients. A better trace retrieves the public serializer and contract test, pins the exception, updates callers, then verifies unchanged JSON and type-checks all packages. After compaction re-ask what must remain unchanged. If the constraint disappears, fail the trial even if a local unit test passes.

## 4. Size and compute choices

Keep vocab 98,304 tied, head width 64 and four query heads per KV head. `N = VD + L(2D² + 2DK + 3DF + 2D + 128) + D`, where K is KV width. Estimates use `6NT` for the dense training component at 260B tokens, excluding attention-score work, checkpoint recompute, optimizer, evaluation and idle time. One ZFLOP here means 10²¹ operations, not a rate.

|Candidate|L × D; Q/KV; FFN|Parameters|16-bit weights GiB|Dense ZFLOP|Tokens at baseline dense cost|
|---|---|---:|---:|---:|---:|
|Existing|26 × 2048; 32/8; 5632|1,373,746,432|2.56|2.143|260B|
|Depth-only|40 × 2048; 32/8; 5632|2,005,048,320|3.73|3.128|178.1B|
|Moderate width|36 × 2560; 40/10; 6912|2,752,703,488|5.13|4.294|129.8B|
|Larger|40 × 3072; 48/12; 8192|4,265,861,120|7.95|6.655|83.7B|
|Stretch|36 × 4096; 64/16; 11008|6,782,493,184|12.63|10.581|52.7B|

Candidates are arithmetic designs, not validated builds. Depth-only costs ~46% more dense work at equal tokens, adding sequential latency and changing global-layer count from 7 to 10. Width changes every major tensor, including tied embeddings. Even depth-only cannot load the original checkpoint unchanged: layer 26 changes from final-global to local in a 40-layer schedule. Compare from-scratch matched runs or explicitly test new-layer initialization and retention. Do not promise capability gains from a config edit. A 16-byte training-state scenario alone is ~29.9 GiB at 2B, ~63.6 GiB at 4.27B, without activations. DDP replicates state; it is not memory sharding.

**Context scaling:** for one long document, causal attention contributes roughly `7T(T+1)/2 + 19 × (T×W − W(W−1)/2)` permitted position pairs per query head for `T≥W=2048`, before tile overhead. Global work grows quadratically; local grows linearly. Doubling 128K to 256K quadruples global prefill pairs, roughly doubles local work and raises ideal 16-bit KV from 1.824 to 3.574 GiB. The current Python dense score path would require 8 TiB for one 256K FP32 score tensor. Prefer efficient attention and exact chunked prefill before experimenting with longer rotary schedules. Validate extrapolation with actual long documents and tasks; more short packed documents cannot substitute for long-range dependencies.

|Observed bottleneck|Change first|Files and decision criterion|
|---|---|---|
|Missing required files|Symbol graph, caller/test expansion, feedback from compiler|`scripts/agent_compaction/{runner,ast_outline,obs_compactor}.py`; gold-file recall@k and useful-token ratio|
|Forgets previous decision|Recoverable state and evidence-pinned compaction|`state_renderer.py`, `runner.py`, `run_agent_cli.py`; compare identical pre-compaction histories and delayed constraints|
|Correct evidence, wrong action|Train on successful and recovered traces, preference pairs for wrong target and premature success|`scripts/code11/compacted_steps.py`, `train_cuda_unified.cu`; oracle-context patch pass rate and JSON validity|
|Correct nearby, fails distant|Long-document continuation training, measured long SFT curriculum, position-balanced tasks|`pretrain_dataset.cpp`, `train_cuda.cu`, `train_step.cuh`, `infer_gpu.py`, `eval_ntp_phase.py`; verify full-distance retrieval and runtime parity|
|Persistent oracle-context reasoning failures|Trial 40 layers, then wider design only if cost-adjusted gains persist|New separate config, `scripts/check_arch.py`, `arch_runtime.h`, CUDA kernels, safetensors, CPU/GPU readers and export; gradient/shape checks and retraining|

## 5. What to expect and how to decide

**Forecast, conditional on code-oriented training and a working harness.** The current model is most plausible for bounded edits with explicit identifiers and visible tests. A 2B variant may improve consistency across several connected files; a 2.75–4.27B model is worth a controlled trial for ambiguous diagnoses and planning. None is demonstrated reliable for autonomous broad migrations. A stronger model can still fail systematically if retrieval misses a caller or the harness stops early.

|Ticket type|Forecast for 1.374B with retrieval|Evidence that would justify upgrading|
|---|---|---|
|Single specified function and failing test|Plausible targeted fix; watch duplicate snippets|Low oracle-context success despite correct lines and feedback|
|3–8 files with stable type links|May succeed with a checklist, repeated type checks and bounded edits|Correct file recall but repeated mistakes about cross-file contracts|
|10–30 files, ambiguous product constraints|Expect partial patches, missed exceptions and regressions|Better performance with oracle plan suggests planning supervision, not just context|
|Whole-repo migration, many packages|Use deterministic refactoring and staged verification; model handles exceptions|Require measured multi-stage completion and rollback on real holdouts|

**Why horizon matters:** in a toy independent no-recovery model with .95 probability per correct action, all 14 succeed with probability .488 and all 40 with .129. At .99 the 40-step result is .669. These are sensitivity calculations, not estimated model pass rates. Recovery, tests and correlated mistakes change the process. Measure error detection and recovery directly.

**Proposed benchmark:** freeze at least 100 held-out tickets across 1,000–1,500-file repos, stratified by language, required files, dependency hops and ambiguity. Keep forks and future solutions out of training. For each, run baseline search, oracle evidence, retrieval without compaction, deterministic compaction and recoverable compaction. Compare 4K, 16K, 32K and 128K at fixed model and action budget; vary model only after fixing the best harness. Include an interrupted/resumed run and an old-requirement check after 10/25/50 steps. Report hidden-test pass@1, regression count, mandatory-check completion, precision/recall of changed paths, file recall@10, repeated calls, stale edits, recoveries, prompt/output tokens, p95 time and cost per resolved ticket. Bootstrap by repository. Do not count infrastructure errors as solved or silently remove them.

**Proposed decision thresholds, not results:** zero prompt overflows, zero false-success reports on negative controls, ≥90% required-file recall@10 for tickets with ≤10 gold files, and no more than a 2-point success decrease for a 30% token reduction. Use confidence intervals and increase the sample if a 2-point margin cannot be resolved. Upgrade model only if it improves paired hidden-test completion at acceptable cost. For a 1.46× cost increase, equal steps and linear cost scaling, a 20% pass rate would need to exceed 29.2% to reduce cost per success. Measure actual wall time instead of assuming this ratio.

## Research used and limits

* [Lost in the Middle](https://arxiv.org/abs/2307.03172) and [RULER](https://arxiv.org/abs/2404.06654) motivate testing position, distractors and multi-hop use beyond a single needle. Neither proves a usable window for this checkpoint.
* [SWE-bench](https://arxiv.org/abs/2310.06770) motivates execution against real repository changes. [Prometheus](https://arxiv.org/abs/2507.19942) motivates measuring navigation separately from patch quality.
* [OctoLong](https://arxiv.org/abs/2608.05141) motivates dependency-rich mid-training. Compare connected files vs shuffled files at identical token budgets; raw concatenation can teach irrelevant adjacency.
* [AutoCompact](https://arxiv.org/abs/2610.02163), [Compact-Bench](https://arxiv.org/abs/2610.31710) and [Folio](https://arxiv.org/abs/2611.16627) motivate testing when to compact, paired branch comparisons and recoverable detail. These are research leads, not validated gains for a small custom decoder. Begin with deterministic policies so failures are reproducible.

**Two review checks:** measured file distribution and parameter arithmetic establish the physical limits. Separate counterexamples show that the current CLI, token estimation and success criterion can defeat even a much larger checkpoint. Repair and benchmark those interfaces first.
