# 01 · Make the trainer and sampler use one curriculum

**Design only.** Coordinates refer to the working tree audited at `c9b6480`, before any proposed insertions. Code blocks are proposed replacements or insertion fragments; new files and tests are future work. Run from the repository root in an isolated build. [Audit and reproducer](LLM_FULL_PIPELINE.md) · [02 Data](PLAN_02_DATA.md) · [03 CLKT](PLAN_03_CLKT.md) · [05 Performance](PLAN_05_THROUGHPUT.md) · [06 Agent](PLAN_06_AGENT.md)

## Failure, scope and order

The trainer owns eight rows. The dataset defaults to four. At p4 the producer changes stride but retains p3; at p6 the weights remain in the middle regime. Sequence length alone also cannot distinguish p2 from p6 or p5 from p7. Fix identity before changing any proportions. Keep the existing schedule and learning-rate policy; a separate WSD change would confound this test.

|File and original lines|Proposed responsibility|
|---|---|
|`transformer/train_cuda.cu:570–575,663–680,723–765,2040–2099,2120–2151`|Resolve the active row from restored budget, pass every row before construction. Keep theta under trainer ownership.|
|`transformer/pretrain_dataset.h:311–318,361–366,393–419,452–495,523–525,554`|Add explicit initial index, validated setters, startup and producer barrier API. Never remove bounds checking.|
|`transformer/pretrain_dataset.cpp:22–67,450–471,549–606,766–979,1621–1655`|Select stage before manifest/distribution, validate manifest, transition atomically, restore before producer starts.|
|`transformer/train_cuda.cu:2152–2183,2299–2300,2680–2750`|Restore without clearing counters; scale batch consistently; verify both phase-only and length changes.|
|`scripts/train_pipeline.py:109–145,345–395,454–486`|Validate named run arguments and record resolved identity. Do not change unrelated defaults.|
|`tools/test_clkt_packer.cpp:216–247,290–484` and proposed `tools/test_curriculum.cpp`|Test equal lengths, restore, producer synchronization and eight rows.|
|Read-only oracles: `5D_PLAN.md`, `config_1b_128k.json`, `pretrain_dataset.h:80–149`, `pretrain_dataset.cpp:1201–1244,1324–1366,1595`, `scripts/compile_clkt_plan.py:215–255`|Compare planned regime, available buckets, length-tier replay and manifest. Tier selection by **length** is distinct from domain selection by **phase**.|

## 1. Bind the schedule before `dataset.init()`

Append fields to `PretrainDatasetConfig` (include `<optional>`). Preserve the legacy default vector for independent callers. Add a public owner-thread accessor next to `current_stage()`.

```cpp
// config
std::optional<uint32_t> initial_stage;
bool defer_prefetch = false;
// PretrainDataset public
uint32_t stage_index() const noexcept { return stage_idx_; }
void start_prefetch();
```

At `train_cuda.cu:2085–2092`, replace only the conditional assignment of the initial phase and length; preserve theta initialization. Resolve once, including the implicit sequence switch. Capture the microbatch reference **before** overwriting `g_max_seq`; remove the duplicate declarations at 2299–2300. Base the named curriculum on its first row. Reuse the same scaling formula at 2689 and 2735, including `TW_SEQ_SWITCH_BATCH` for later stages.

```cpp
// after compute_phases, before the init_phase block
if (phases.empty()) throw std::invalid_argument("empty schedule");
const int cli_batch_size = g_batch_size;
const int cli_seq = phases.front().seq_len;
const auto active = get_phase_idx_for_tokens(budget_progress(), phases);
const auto& row = phases.at(active);
if (row.seq_len <= 0 || row.seq_len > MAX_SEQ_LEN) throw std::invalid_argument("context");
g_current_phase = static_cast<int>(active);
g_max_seq = row.seq_len;
auto batch_for = [&](size_t i) {
    if (i == 0) return cli_batch_size;
    if (const char* b = std::getenv("TW_SEQ_SWITCH_BATCH"); b && *b)
        return std::max(1, std::atoi(b));
    return int(std::max<int64_t>(1, int64_t(cli_batch_size)*cli_seq/phases.at(i).seq_len));
};
g_batch_size = batch_for(active);
// after ds_cfg.seq_len, before PretrainDataset dataset(ds_cfg)
ds_cfg.curriculum.clear();
for (const auto& p : phases) {
    if (p.seq_len <= 0 || p.seq_len > MAX_SEQ_LEN || !p.tokens)
        throw std::invalid_argument("invalid schedule row");
    ds_cfg.curriculum.push_back({uint32_t(p.seq_len), p.tokens, p.label});
}
ds_cfg.initial_stage = uint32_t(active);
ds_cfg.defer_prefetch = g_resume && !g_clkt_manifest.empty();
```

For a custom plan that starts with repeated lengths, apply the batch override only on a length change and inherit the preceding effective batch on repeat. Validate the reference batch against the current device on resume; store it in run metadata. Reject incompatible saved geometry instead of silently changing accumulation. Check the total against the requested budget for the full preset (use an explicitly labelled truncated test for shorter experiments). At `scripts/train_pipeline.py:109` insert before command construction:

```python
if (args.curriculum or '').lower() == '260b_128k':
    if int(args.max_tokens) != 260_000_000_000:
        raise ValueError('full 260b_128k requires 260B; use a custom schedule for smoke tests')
    if int(args.seq) != 4096:
        raise ValueError('initial batch reference must use 4096 slots per sample')
```

Record `phases` as ordered `(seq_len,tokens,theta,label)` in the native run metadata; include the schedule digest in the resume fingerprint. Do not build another independent eight-row table in Python. Reject a smaller architecture context before starting data threads.

In the constructor at `pretrain_dataset.cpp:31–35` replace first-length matching for explicit callers. Keep the old inference branch only for callers without a stage, including single-length legacy configs where the requested stride is authoritative.

```cpp
if (cfg_.initial_stage.has_value()) {
    stage_idx_ = *cfg_.initial_stage;
    const auto& p = cfg_.curriculum.at(stage_idx_);
    if (cfg_.seq_len && cfg_.seq_len != p.seq_len)
        throw std::invalid_argument("stage/stride mismatch");
    cfg_.seq_len = p.seq_len;
} else {
    if (!cfg_.seq_len) cfg_.seq_len = cfg_.curriculum.front().seq_len;
    for (uint32_t i=0; i<cfg_.curriculum.size(); ++i)
        if (cfg_.curriculum[i].seq_len == cfg_.seq_len) { stage_idx_=i; break; }
}
seq_len_atomic_.store(cfg_.seq_len);
```

## 2. One transition path and a real producer barrier

At 766 validate **before** pausing, changing the sequence or invalidating queues. Replace `if (new_stage < ...) stage_idx_ = ...` with unconditional assignment after validation. Keep 775–787 (generation bump, target application, distribution refresh and removal of active, ready and leftover shards). For explicit full manifests validate every phase count, length and integer budget against the dataset once at 603, using the parsed phase index as well as array order. Reject missing or duplicate rows, not `min(index,last)`. Standalone one-phase pilots must use a one-phase trainer config. No-manifest callers can retain legacy fallback.

```cpp
if (new_stage >= cfg_.curriculum.size() || !new_seq ||
    cfg_.curriculum[new_stage].seq_len != new_seq)
    throw std::invalid_argument("unknown stage or wrong stride");
if (stage_idx_ == new_stage && current_seq_len() == new_seq) return;
// enter scoped producer pause here; retain existing flush/rebuild body
stage_idx_ = new_stage;
```

Replace `set_stage_idx` with `transition_phase(stage, cfg_.curriculum.at(stage).seq_len);`. In `set_seq_len` require exactly one matching row or throw; for legacy arbitrary lengths keep a separately named single-stage API that replaces its one row under the same barrier. Replace `advance_curriculum()` at 955–979:

```cpp
if (stage_idx_ + 1 >= cfg_.curriculum.size()) return false;
set_stage_idx(stage_idx_ + 1);
return true;
```

The existing 200×1 ms spin proceeds even without acknowledgement. A safer implementation uses one mutex around each producer iteration. Add `std::mutex producer_mtx_, control_mtx_;` to the class; remove `prefetch_is_paused_`. At 1625–1630 replace the polling block with the following, **holding `producer` until after enqueue or discard**. Keep `pause_prefetch_` in the full-ring predicate at 1651. A `continue` must release the lock before sleeping.

```cpp
if (pause_prefetch_.load()) { std::this_thread::yield(); continue; }
std::unique_lock<std::mutex> producer(producer_mtx_);
if (pause_prefetch_.load() || stop_flag_.load()) continue;
```

Use this private nested RAII helper in the header and `ProducerPause guard(*this);` in place of **both** spin loops and their manual unpause tails at 768–772/788–789 and 794–798/859–860. Notify under the ring wait mutex when changing the predicate to prevent missed wakeups. Serialize transitions, snapshots and consumption at the trainer step boundary; never take this lock while holding a distribution or quota lock.

```cpp
struct ProducerPause {
    PretrainDataset& d;
    std::unique_lock<std::mutex> control, producer;
    explicit ProducerPause(PretrainDataset& x)
      : d(x), control(x.control_mtx_), producer(x.producer_mtx_, std::defer_lock) {
        { std::lock_guard<std::mutex> lock(d.ring_mtx_); d.pause_prefetch_.store(true); }
        d.ring_cv_not_full_.notify_all();
        producer.lock();
    }
    ~ProducerPause() {
        d.pause_prefetch_.store(false);
        d.ring_cv_not_full_.notify_all();
    }
};
```

If storage stalls, stop the run through a watchdog; never mutate behind a live producer. Replace yielding with a condition variable if snapshots are slow. Test a full ring, empty ring and deliberately stalled tokenizer. A concurrent `next_batch` consumer requires a separate consumer barrier; the proposed contract is one trainer owner.

## 3. Restore versus transition

At `init()` line 66 use `if (!cfg_.defer_prefetch) start_prefetch();`. Move the thread construction there:

```cpp
void PretrainDataset::start_prefetch() {
    if (prefetch_thread_.joinable() || stop_flag_.load())
        throw std::logic_error("invalid producer lifecycle");
    prefetch_thread_ = std::thread([this]{ prefetch_loop(); });
}
```

Load into a **fresh, deferred** dataset only. Reject a running producer at entry to `load_sampler_state`; adjust `tools/test_clkt_packer.cpp:243–246` to use fresh objects per attempt. Validate required step, generation, rank/world, manifest hash, schedule identity, saved stage and stride before publishing state. Parse into temporaries rather than narrowing unchecked `stoul` at 901–902. On a malformed file discard the new object. In trainer 2160–2183 make missing marker/rank file an error for exact resume. Remove the unconditional `transition_phase` at 2179: `apply_phase_clkt_targets` clears the just-restored bucket counters. For a checkpoint exactly crossing a boundary, store the owner of the completed update separately from the **next** row. Only accept a previous-stage snapshot if the saved before/after progress proves that crossing; run one real transition after reconciling the old phase. Otherwise enforce:

```cpp
if (dataset.stage_index() != uint32_t(g_current_phase) ||
    dataset.current_seq_len() != uint32_t(g_max_seq)) return 1;
dataset.start_prefetch(); // only deferred restore path, after validation
```

Fresh init already built weights for the selected stage. Same-phase resume preserves counters. New phases reset phase counters once, lifetime counts persist. [Plan 03](PLAN_03_CLKT.md) owns outstanding reservations. A saved RNG alone cannot reproduce prefetched batches: persist queued record IDs, active offsets and pending spans or drain/reconstruct them deterministically before claiming byte-identical replay. Until then label resume as counter-consistent only. Non-manifest resume currently reseeds at 2130–2136; test phase identity separately from sample identity.

## 4. Tests and release gate

Proposed `tools/test_curriculum.cpp` (CPU only, assertions enabled). Also factor the trainer projection into a shared CPU header for testing the real conversion, rather than relying on this synthetic vector alone.

```cpp
#include "transformer/pretrain_dataset.h"
#include <cassert>
#include <cmath>
int main() {
    PretrainDatasetConfig c; c.curriculum.clear();
    unsigned s[]={4096,8192,16384,32768,65536,131072,16384,131072};
    for(unsigned i=0;i<8;i++) c.curriculum.push_back({s[i],100,"p"+std::to_string(i)});
    c.initial_stage=0; c.seq_len=s[0]; PretrainDataset d(c);
    for(unsigned i=0;i<8;i++) {
        d.transition_phase(i,s[i]);
        assert(d.stage_index()==i && d.current_seq_len()==s[i]);
        assert(d.current_stage().name=="p"+std::to_string(i));
        auto w=[&](Language l){return lang_sample_weight(l,d.stage_index(),true,true,true,true,true);};
        assert(std::abs(w(Language::Code)-(i==0?.113:i<6?.149:.200))<1e-6);
        assert(std::abs(w(Language::Math)-(i==0?.075:i<6?.111:.144))<1e-6);
    }
    for(unsigned bad:{7u,8u}) {
        try { d.transition_phase(bad,4096); assert(false); }
        catch(const std::invalid_argument&) {}
        assert(d.stage_index()==7 && d.current_seq_len()==131072);
    }
    c.initial_stage=6; c.seq_len=s[6]; PretrainDataset resumed(c);
    assert(resumed.current_stage().name=="p6");
}
```

```sh
c++ -std=c++17 -pthread -I. -Ibpe -Itransformer tools/test_curriculum.cpp transformer/pretrain_dataset.cpp transformer/model_config.cpp bpe/bpe_tokenizer.cpp -o "$TMPDIR/test_curriculum"
env -u TW_W_CODE -u TW_W_MATH "$TMPDIR/test_curriculum"
c++ -std=c++17 -pthread -I. -Ibpe -Itransformer tools/test_clkt_packer.cpp transformer/pretrain_dataset.cpp transformer/model_config.cpp bpe/bpe_tokenizer.cpp -o "$TMPDIR/test_clkt"
"$TMPDIR/test_clkt"
python3 -B -m unittest discover -s scripts -p 'test_clkt_plan.py'
```

|Test across files|Expected|Fail if|
|---|---|---|
|Trainer selector with progress one token below, at and above 152, 178.5, 195.5, 210, 222, 235 and 250.5 billion|Indices 0→1→2→3→4→5→6→7; 260B terminates before another update. p2 theta 750k vs p6 5M.|Off-by-one, wrong theta, or stale stage despite correct length.|
|Launcher → native → dataset: custom eight short stages, e.g. `--curriculum 256:4096,512:4096,256:4096,512:4096,256:4096,512:4096,256:4096,512:4096 --max_tokens 32768 --seq 256 --batch_size 1 --global_batch_tokens 512` on a supported GPU, full buckets, log each update|Trainer and dataset IDs equal before every fetch. Add a consecutive equal-length variant. No stale-generation data. Compare **actual distribution inputs** for code/math/mixed: .113/.075/.048 → .149/.111/.041 → .200/.144/.040.|No p6 shift, malformed stride, stale leftovers, or phase transitions triggered only by length. A small sample need not match target frequency exactly.|
|Producer sleeps 350 ms, ring depth 1, save and switch repeatedly with thread sanitizer CPU build|Controller waits for acknowledgement; no deadlock/race. First new batch uses the new generation.|Timeout proceeds with mutation, hangs, sanitizer reports or mixed-width samples.|
|Save mid-p6 after 3 commits; restart, compare stage, theta, geometry, counters, then advance p7|Same-phase counts unchanged before next update. Phase totals reset once on p7. Old/smaller manifest, bad rank, corrupt stage or missing marker reject before fetch.|p2 selected, zeroed counts, unvalidated fallback, or duplicated exposure.|
|Legacy no preset, custom two-row and single pilot; one missing bucket and one explicit override|Legacy lengths work; override honored; absent bucket reported and normalization explicit. Require full buckets for the production target test.|Claiming realized proportions from raw defaults, silently dropping requested buckets or changing legacy CLI behavior.|

Promote only after CPU, startup, threaded restore and short GPU cross-file tests pass. Archive stage logs, effective weights and first batch signatures. Revert the launcher and dataset contract together if a guard fails; never continue a mixed-version checkpoint silently.
