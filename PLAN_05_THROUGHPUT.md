# 05 · Improve throughput without changing the training objective

**Proposed experiments, not applied patches or new GPU measurements.** Original lines at working tree `c9b6480`. [Measured historical context](LLM_FULL_PIPELINE.md) · [01 schedule](PLAN_01_CURRICULUM.md) · [02 data](PLAN_02_DATA.md) · [03 delivery](PLAN_03_CLKT.md). Keep each optimization separately switchable and default off until it passes. No GPU rental or long run is needed to review this document.

## 1. What is worth testing first?

The [old 492M benchmarks](deploy_bundles/Mode_A/gpu_benchmarks.md) show 12,631 tok/s on a 4090 versus 9,500 at batch 14; dual L40S reached 18,400 against 12,600 single. Neither predicts a 1.374B, 128K result. Start with batch/accumulation and copy stalls. Only implement the later experiments when profiles justify them. A component consuming 10% of the step cannot yield more than 1.11× overall even if completely removed.

|Work package|Edit locations|Existing contract / dependency|
|---|---|---|
|A. Measurement and reuse|`transformer/train_cuda.cu:2299–2356,2680–2750,2813–2847,2914–2937,2964–3020,3135–3145,3349` and proposed `scripts/bench_committed.py`|`scripts/train_pipeline.py:109–145,345–395` forwards run args. `CMakeLists.txt:100–146,178–181,196–206` targets; `cuda/cuda_monitor.cu` optional telemetry, wall clock remains authoritative.|
|B. Staged copies and optional token cache|`cuda/cuda_context.h:22–23,64–65,98`, `cuda/cuda_context.cu:113–121,204–226,322+`; `transformer/pretrain_dataset.cpp:1863,1992–2009,2158,2308–2318`|`cuda/cuda_tensor.h:187–190` already stages `from_host`. `cuda/cuda_allocator.h` arena lifetime; do not reuse while another stream is reading.|
|C. Chunked CE|`transformer/train_cuda_unified.cu:898–936,1018`, `scripts/train_pipeline.py:174–215`|Copy proven layout from `transformer/train_cuda.cu:2964–3002`, preserve `transformer/train_step.cuh:434,645–650`. Pretraining already supports `--ce_chunk_size`.|
|D. DDP handoff|`cuda/cuda_ddp.h:59,97–103,259,302,352–369`, `transformer/train_cuda.cu:3021–3040,3128–3145`, `transformer/train_cuda_unified.cu:869`|`transformer/train_step.cuh:580–650` gradient readiness. Change stream ordering only after rank parity.|
|E. Attention / prefill|`cuda/attn_kernels.cuh:292–310,318–348,1098–1113,1124–1182`, `scripts/infer_gpu.py:330–373,515–521,553–594`|`cuda/grad_check.cu` extend parity cases. The native fast path already uses WMMA; Python dense inference is a separate issue.|
|F. Frozen DPO and rollout|`transformer/train_cuda_unified.cu:661–692,1725–1759,1818–1856,2041–2055,2095–2127,2292–2294`|Fixed reference only. Never cache trainable policy scores across optimizer updates.|

## 2. A — benchmark the same work

Prerequisites: CUDA-compatible build, driver, dataset and checkpoint isolated from production. Use verified 01/02/03 paths and a passing numerical baseline. Record GPU name, driver, SM, compiler, dtype, Git/tree hash, tokenizer/config/corpus hashes, seed, optimizer, recomputation, effective B/S/accumulation, world size and power cap. Compare the same starting checkpoint including optimizer, or freshly initialized matched runs. Do not compare a new optimizer against an old run. The current SFT rank-weighting and DPO clipping findings are separate correctness changes; freeze a validated baseline before timing those stages.

```sh
cmake -S . -B build-perf -DCMAKE_BUILD_TYPE=Release
cmake --build build-perf --target grad_check train_pretrain_cuda train_sft_cuda -j 4
./build-perf/grad_check
nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit --format=csv
```

Example single-GPU **bounded** run, fresh `$OUT` per variant, `$DATA` a fixed text fixture large enough for 120 updates. `31,457,280 = 120 × 262,144` slots; count actual commits, extending the run if needed. Use identical budget/LR schedule across variants. Only run feasible shapes. A trainer may save on exit, so include disk headroom.

```sh
./build-perf/train_pretrain_cuda --arch_config config_1b_128k.json --vocab_dir vocab_10 \
  --data_dir "$DATA" --checkpoint_dir "$OUT" --seed 42 --seq 4096 --batch_size 1 \
  --max_tokens 31457280 --global_batch_tokens 262144 --optimizer muon --lr_schedule wsd \
  --grad_ckpt auto --ce_chunk_size 2048 --log_every 1 --save_every 120 --debug_steps 2
```

At 2813–2847 hoist host vectors outside the micro loop **after** B,S are set for the current step. Preserve the per-micro metadata object, raw read, mask calculation and `arena.reset()`. Replace the inner vector declarations with resets; do not let stale labels leak through padding. Time `next_batch` with a CPU clock; device timings need events, not CPU launch duration.

```cpp
using Clock = std::chrono::steady_clock;
double wait_ms = 0;
std::vector<uint32_t> batch_raw(BS);
std::vector<int> tokens_cpu(BS), targets_cpu(BS), doc_ids_cpu, pos_ids_cpu;
std::vector<float> mask_cpu(BS);
if (g_doc_mask) { doc_ids_cpu.resize(BS); pos_ids_cpu.resize(BS); }
// inside the existing loop, after want_clkt_meta is defined
const auto t0 = Clock::now();
const bool have = dataset.next_batch(batch_raw.data(), B, want_clkt_meta ? &clkt_meta : nullptr);
wait_ms += std::chrono::duration<double,std::milli>(Clock::now()-t0).count();
if (!have) { dataset_eof=true; break; }
std::fill(mask_cpu.begin(), mask_cpu.end(), 0.0f);
std::fill(targets_cpu.begin(), targets_cpu.end(), 0);
// keep original per-token loop, explicitly fill every document and position entry
```

Add a benchmark-only event pool with e.g. three markers per outstanding micro. Create before timing, record on `cuda::ctx.compute_stream` before uploads, before forward and after backward. Read results only after a completed event or at the end of a window. Destroy on exit. Example for one stage, with CUDA return checks via the project's error wrapper:

```cpp
cudaEvent_t begin{}, end{};
cudaEventCreate(&begin); cudaEventCreate(&end);
cudaEventRecord(begin, cuda::ctx.compute_stream);
// existing ts::forward call
cudaEventRecord(end, cuda::ctx.compute_stream);
// later, outside measured enqueue path, after end has completed
float ms=0; cudaEventElapsedTime(&ms, begin, end);
cudaEventDestroy(begin); cudaEventDestroy(end);
```

For the official comparison disable detailed tracing. Synchronize device and ranks only at timed window boundaries; include failed attempts in elapsed time, exclude their tokens. At the accepted-step branch near 3349 add local `step_clkt_exposed` and `step_clkt_loss` **before any existing global reduction**, or consume the already-reduced totals once. Check variable scope against the actual DDP branch; never multiply global counters by world size again. Report waited CPU time, H2D, forward, CE, backward, optimizer, exposed communication, saves/eval, peak allocated/reserved, failed attempts and step p50/p95. Overlapping intervals do not sum to wall time.

Proposed `scripts/bench_committed.py` core, reading one JSON object per attempt **per rank**, after warmup; emit one summary per rank with elapsed wall time for the whole synchronized window. Store replay signatures separately (IDs, masks, positions, order, accepted step). Use exactly the same measurement policy in both arms.

```python
def summarize(ranks, hourly_usd):
    if not ranks or any(r['elapsed_s'] <= 0 for r in ranks):
        raise ValueError('invalid window')
    decisions = [[(s['step'], s['accepted']) for s in r['attempts']] for r in ranks]
    if any(x != decisions[0] for x in decisions):
        raise ValueError('rank decisions diverged')
    if sum(ok for _, ok in decisions[0]) < 100:
        raise ValueError('too few accepted updates')
    elapsed = max(r['elapsed_s'] for r in ranks)
    good = [s for r in ranks for s in r['attempts'] if s['accepted']]
    rate = sum(s['nonpad_local'] for s in good) / elapsed
    if rate <= 0: raise ValueError('no committed tokens')
    return dict(committed_s=rate, labels_s=sum(s['labels_local'] for s in good)/elapsed,
                usd_per_billion=hourly_usd*1e9/(3600*rate))
```

One-step arithmetic fixture for the aggregator: repeat 100 times, two ranks each committing 50 non-PAD and 40 active labels, elapsed 10 and 12.5 s. Expect 800 committed/s and 640 labels/s. Add a skipped attempt to both ranks without adding its tokens; include its elapsed time. Flip one rank's skip bit: must raise. Hourly price is for the **whole allocation**.

## 3. B — remove a measured upload stall before adding streams

`from_host` calls a pinned ring of eight 256 KiB slots. `copy_h2d_async` synchronizes the compute stream on oversize copies. At 65,536 four-byte items a tensor exactly fits; at 131,072 it is 512 KiB. Tokens, targets, masks, document and position IDs can each hit this fallback. Confirm using counters. First try splitting oversize copies on the existing stream: keep the allocation-failure fallback and event-protected source lifetime. At `cuda_context.cu:204–226`, before the fallback insert:

```cpp
if (initialized && compute_stream && pinned_h2d_ring && nbytes > kH2DSlotBytes) {
    auto* dst = static_cast<unsigned char*>(dst_dev);
    const auto* src = static_cast<const unsigned char*>(src_host);
    for (size_t off = 0; off < nbytes; ) {
        const size_t n = std::min(kH2DSlotBytes, nbytes - off);
        copy_h2d_async(dst + off, src + off, n); // each subcall fits, no further split
        off += n;
    }
    return;
}
```

Include `<algorithm>` and check CUDA calls in the original tail. Compare against changing just `kH2DSlotBytes` to `512*1024` (4 MiB pinned total). Do not combine in the first trial. Splitting may still wait on slot wrap: five 512 KiB inputs need ten slots. If waits dominate, test 16 slots. Do not claim compute overlap from same-stream staging. If separate copy stream is justified, allocate two **persistent** input sets outside the reset arena and guard each slot with two events:

```cpp
// per slot; events created once, first use has no prior consumption
if (used) cudaStreamWaitEvent(copy_stream, consumed, 0);
cudaMemcpyAsync(device, pinned, bytes, cudaMemcpyHostToDevice, copy_stream);
cudaEventRecord(uploaded, copy_stream);
cudaStreamWaitEvent(cuda::ctx.compute_stream, uploaded, 0);
// after the last backward reader of device, not just after forward
cudaEventRecord(consumed, cuda::ctx.compute_stream);
```

Wait for `uploaded` on the host before **refilling pinned bytes**. On sequence change drain both streams, resize and reset event ownership. Never prefetch the next training step across an unresolved skip or phase boundary. Verify 0, 1, 262143, 262144, 262145, 524288 and 8×slot+17 byte copies; overwrite host immediately after the staging call and compare device bytes including guard regions. Force no pinned allocation; require correct synchronous fallback. Test a 128K→16K switch and compute-sanitizer. Any stale bytes, race, wrong labels or slower median: roll back.

**Only if CPU-tokenization bound:** at `pretrain_dataset.cpp:2308` cache the exact input to `tokenize_fn_`, not a packed sample. A minimal bounded producer-local trial, with `std::unordered_map<std::string,std::vector<uint32_t>> token_cache_;` in the dataset header and a fixed tokenizer per object:

```cpp
if (tokenize_fn_ && text.size() <= 8192) {
    const auto it = token_cache_.find(text);
    if (it != token_cache_.end()) { ids = it->second; return; }
    ids.clear(); tokenize_fn_(text, ids);
    if (token_cache_.size() >= 1024) token_cache_.clear();
    token_cache_.emplace(text, ids);
    return;
}
```

Clear on tokenizer change; do not share across producers without synchronization. For persistent cache use content digest, tokenizer and policy hashes, offsets, checksum and length; compare byte-for-byte with uncached and invalidate on changes. Leave the sampler RNG, source order, pair admission, positions and quotas outside the cache. Run hit/miss, prefix vs full pair, regenerated vocabulary and interrupted replay controls. Reject if RSS or miss overhead outweighs savings.

## 4. C — tune existing CE and reuse it for SFT

At vocabulary 98,304 two 16-bit logits buffers cost `4*C*98304` bytes: 512/1024/2048/4096 rows → 192/384/768/1536 MiB. Test those pretraining CLI values first; 0 is the unchunked control only if it fits. Do not split the vocabulary. For SFT add `static int g_sft_ce_chunk=0;` near stage globals, parse `--sft_ce_chunk` beside 1018, reject negative values, and forward through `scripts/train_pipeline.py:174–215` with a distinct parser option near 509. Replace unified lines 907–923 only, preserving `d_loss_sum`, local `ce_grad_scale`, `ts::backward` and loss resolution. SFT here is one micro per call; if accumulation is introduced, only the first chunk of the first micro uses beta zero.

```cpp
const int C = g_sft_ce_chunk > 0 ? std::min(BS, g_sft_ce_chunk) : BS;
cuda::CudaTensor dx_final({(int64_t)BS, (int64_t)D_MODEL}, cuda::kActDType);
{
    cuda::ArenaScope scope;
    cuda::CudaTensor z({(int64_t)C,(int64_t)MODEL_VOCAB}, cuda::kActDType);
    cuda::CudaTensor dz({(int64_t)C,(int64_t)MODEL_VOCAB}, cuda::kActDType);
    for (int off=0; off<BS; off+=C) {
        int n=std::min(C,BS-off);
        auto x=cuda::slice_rows_2d(x_final,off,n);
        auto dx=cuda::slice_rows_2d(dx_final,off,n);
        auto a=cuda::slice_rows_2d(z,0,n);
        auto da=cuda::slice_rows_2d(dz,0,n);
        cuda::matmul_into(a,x,params[0],false,true,0.0f);
        launch_ce_fwd_bwd_scaled((const act_t*)a.data,(const int*)d_targets.data+off,
            (const float*)d_mask.data+off,ce_grad_scale,nullptr,nullptr,
            (float*)d_loss_sum.data,(act_t*)da.data,n,MODEL_VOCAB,cuda::ctx.compute_stream);
        cuda::matmul_into(dx,da,params[0],false,false,0.0f);
        cuda::matmul_into(st.grads.embed_accum,da,x,true,false,off ? 1.0f : 0.0f);
    }
}
float* staged_loss = cuda::ctx.stage_loss_d2h_async((const float*)d_loss_sum.data,1);
```

Test `BS=513,C=512`, C=1, C>BS, C=0, masked first chunk, only one active label in last row, repeated embedding IDs and all-zero mask. Validate loss **sum**, dx, FP32 projection plus embedding scatter and final updated weights against unchunked output. A repeated beta=0 discards earlier contributions even when loss agrees. Do not use the pretraining z-loss in SFT unless already enabled. Require no optimizer advance on globally empty supervised data; treat a baseline violation as a separate blocker.

## 5. D — replace redundant waits, then consider buckets

At `cuda_ddp.h:352–364`, `allreduce_grads` already inserts compute→NCCL ordering via event at 97–103. Verify initialization first. In `train_cuda.cu:3135–3144` replace host-wide waits only in the guarded fast path. Add the reverse event to DDP state, create/destroy with `compute_to_nccl_event` at 259/302. All consumers must run on the waiting stream. Keep old path for missing events, diagnostic mode or host reads. Never just delete both synchronizations.

```cpp
// inside cuda::ddp namespace; add cudaEvent_t reduced = nullptr to state
inline void reduce_then_wait(std::vector<CudaTensor*>& grads) {
    auto& s = state();
    if (!s.compute_to_nccl_event || !s.reduced || !s.nccl_stream || !::cuda::ctx.compute_stream) {
        ::cuda::sync_compute(); allreduce_grads(grads); sync(); return;
    }
    allreduce_grads(grads);
    DDP_CUDA_CHECK(cudaEventRecord(s.reduced, s.nccl_stream));
    DDP_CUDA_CHECK(cudaStreamWaitEvent(::cuda::ctx.compute_stream, s.reduced, 0));
}
```

Call `cuda::ddp::reduce_then_wait(all_grads);` then preserve the original averaging loop **once**. If overlapping buckets later, add a final-micro callback after each layer backward at `train_step.cuh:623–644` for complete tensors only. The current EOF consensus occurs **after backward**. Before early collectives, agree on a complete final micro on every rank; otherwise disable overlap for that update. Fix deterministic descending layer order on all ranks, exclude tied weights until final conversion, and remove already-reduced tensors from the tail. Do not move clipping, overflow checks or loss-scale handling across reduction.

Test two ranks with asymmetric valid masks, simulated slow rank, forced overflow on one rank, early EOF, partial update, and gradient checkpointing on/off. Require identical collective order, one global decision, no hangs and matching post-update tensors. Compare to existing synchronized DDP first, then a correctly globally weighted single-device oracle. A pre-existing mismatch is not permission to relax the oracle. No multi-GPU result means no DDP promotion.

## 6. E — memory-bounded inference and native dispatch

At `infer_gpu.py:515–521` replace whole-prompt prefill with ordered chunks. Apply the same helper to the common-prefix prefill near 583. Keep strict admission before allocation. This caps query rows, not all memory: at 128K with 32 heads, 64 FP32 query rows alone need 1 GiB of score storage, before softmax, expanded KV and temporary tensors. Start smaller on constrained devices. Global attention work is still quadratic.

```python
def prefill(model, ids, block=64):
    if not ids or block < 1:
        raise ValueError('invalid prefill')
    past = None
    for pos in range(0, len(ids), block):
        chunk = torch.tensor([ids[pos:pos+block]], device=model.device, dtype=torch.long)
        logits, past = model.forward(chunk, start_pos=pos, past_kv=past,
                                     return_all_logits=False)
    return logits, past

logits, past_kv = prefill(model, prompt_ids)
next_logits = logits[0, 0]
cur_pos = len(prompt_ids)
```

Keep `kv_start_pos`, `win+T−1` and absolute causal mask. At 347–350 clone retained SWA slices if profiling shows views pinning old storage. For a second experiment tile the keys too using online softmax with per-row running max and denominator; do not substitute a square causal mask for a cached offset mask. Native WMMA already dispatches at `attn_kernels.cuh:1104,1132`. Instrument fast/reference hits and fallback allocations; compare reference and current before changing tile layout. Use a test-only `force_reference` boolean to guard both DH=64 branches (`if (!force_reference && DH == 64 && ...)`). Never change only block size when shared arrays and warp ownership are fixed. Profile first, then separately specialize a measured bottleneck. No kernel change is required for Python chunking.

Test 31/32/33, 63/64/65, 2047/2048/2049, nonzero cache offset, Q/KV 32/8 and last global layer. Compare tiled vs full final logits and teacher-forced continuations where full fits. Perturb earlier document tokens: later segmented outputs must stay invariant on the native training path. Compare dQ/dK/dV and LSE to reference. For 128K use sampled-position reference, memory trace and smaller exact cases. An OOM-free run alone is not parity.

## 7. F — avoid repeated reference and rollout work

At unified 1831–1841 wrap **only** the two frozen reference passes. Proposed bounded map `std::unordered_map<std::string,std::pair<std::vector<float>,std::vector<float>>> ref_cache;` scoped to one loaded reference and one fixed config. Start with whole-batch keys; shuffled batches may have few hits. Build a collision-free in-process key from B,S and the raw bytes of all six fixed-length input/target/mask arrays. For persistent use include reference, tokenizer, template, dtype, runtime and reduction hashes. On miss retain the original passes and copy results; cache **after** both checked D2H copies at 1855–1856. On hit skip reference D2H too, assigning `h_rlp_c/r` from the cache, not uninitialized device buffers.

```cpp
std::string key=std::to_string(B)+":"+std::to_string(S)+":";
auto append=[&](const auto& v) {
    key.append(reinterpret_cast<const char*>(v.data()), v.size()*sizeof(v[0]));
};
append(chosen_tok); append(chosen_tgt); append(chosen_mask);
append(rejected_tok); append(rejected_tgt); append(rejected_mask);
const auto hit=ref_cache.find(key);
// guard original reference forward blocks with if (hit==ref_cache.end())
// after policy scores are copied:
if (hit!=ref_cache.end()) {
    h_rlp_c=hit->second.first; h_rlp_r=hit->second.second;
} else {
    // retain both original reference D2H copies here, checking their return values
    if (ref_cache.size()>=128) ref_cache.clear();
    ref_cache.emplace(std::move(key),std::make_pair(h_rlp_c,h_rlp_r));
}
```

RL 2116–2125 currently projects every `[mg*L,D]` hidden row to vocabulary, then gathers `mg` rows. Lower-risk first step: extract the hidden-output portion of `forward_logits` at 2041, **before** projection. Reuse the existing contiguous row gather with width `D_MODEL` then project the selected states. Keep the original full helper for reference loss at 2292. This avoids changing autoregressive cache handling.

```cpp
auto hidden = forward_hidden(params, d_tok_rs, mg, L); // new helper returning [mg*L,D]
auto indices = cuda::CudaTensor::from_host(sub_row_idx.data(), {mg});
cuda::CudaTensor picked({(int64_t)mg,(int64_t)D_MODEL}, cuda::kActDType);
launch_gather_logits_rows((const act_t*)hidden.data, (const int*)indices.data,
    (act_t*)picked.data, mg, D_MODEL, cuda::ctx.compute_stream);
auto out = cuda::slice_rows_2d(d_rows, g0, mg);
cuda::matmul_into(out, picked, params[0], false, true, 0.0f);
```

Allocate returned hidden states outside any rewound scope. Validate mixed prompt lengths, G not divisible by cap, EOS and independent sampler RNG. Compare full vs selected logits at `j*L+plen[g]+t−1`; reject wrong row, changed stop position, rewards or unstable token choice. Cache tests: repeat exact batch → hit; change one mask, order, reference or tokenizer → miss. If measured hit rate is low, defer caching or key per example. Prefix KV sharing for RL requires separate per-branch mutable tails and decode kernels; defer until the row-projection baseline passes.

## 8. Combined promotion test

1. Warm 20 updates, measure ≥100 accepted updates, three paired runs in alternating order per shape. Sweep B=1/2/4/8 and CE rows separately, keeping `262144 % (world*B*S) == 0`. At S=131072, world=2 permits only B=1 at that budget. Reject rounding, not just OOM. Freeze actual sampling order via a captured replay fixture; separately benchmark live input.
2. Compare CPU input → H2D → forward → CE → backward → reduction → update → checkpoint/resume. Exact equality for IDs, masks, positions, counts, exposure identities, decisions and untouched outputs. For arithmetic reordering preregister tolerances against repeated baseline variation and FP32 reference; suggested initial normalized L2 ceilings 0.002 FP16 / 0.01 BF16, finite values throughout, absolute checks for zero rows and no systematic drift over 100 updates. Never loosen after seeing a failure. Test single optimizations then the combined build.
3. Repeat transition and resume controls from 01/03. Check one checkpoint/evaluation cycle in wall time and one forced interruption. Peak memory must fit declared headroom. No data, objective, precision, skipped evaluations or budget change counts as a speedup.
4. Suggested acceptance: ≥5% median end-to-end committed/s improvement above measured noise, consistent direction in all repeats, p95 no worse than 5%, no correctness failure and no increase in cost per committed billion unless explicitly accepted for memory. Otherwise keep the original path. Archive raw logs, diffs, traces and failed attempts. Report unavailable CUDA/DDP coverage as **untested**, never passed.
