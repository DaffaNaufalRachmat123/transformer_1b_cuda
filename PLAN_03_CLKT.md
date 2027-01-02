# 03 · Make cross-lingual exposure and evaluation auditable

**Design only, original working-tree lines at `c9b6480`.** [Evidence](CLKT_ANALYSIS.md) · [01 sampler lifecycle](PLAN_01_CURRICULUM.md) · [02 tokenizer](PLAN_02_DATA.md) · [05 throughput](PLAN_05_THROUGHPUT.md). Separate three outcomes: valid data, correctly delivered training, and a positive model result. A passing fixture establishes only the first.

## 1. Change map

|Owner and original ranges|Required change|
|---|---|
|`scripts/build_crosslingual_holdout.py:706–821,831–853` and `scripts/test_clkt_plan.py:166–210,360–435`|Reuse builder with temporary roots. Make each test explicitly fact-enabled or fact-free. No dependency on ignored `data/clkt` files.|
|`scripts/run_clkt_pilot.py:170–207,233–257,305–348,371–398,403–453,575–596`|Check exposures and controls, require exact tokenization, stop replacing requested share with zero, isolate Arm A overhead.|
|`llm_data_pipeline/mixing/crosslingual.py:224–259,329–431,452–558`|Canonical LF index, exact framed counts, validate offsets/checksums and local span claims.|
|`scripts/compile_clkt_plan.py:51–101,156–186,215–256,258–288`|Validate share, capacity and per-phase feasibility before fingerprint. Callers `scripts/build_clkt_v2_from_local_d.py:686–694,740–741` and `scripts/build_crossicpt_mini_exp.py:460–468,532–533` must distinguish zero cap from zero budget.|
|`transformer/pretrain_dataset.h:219–253,375–379,449–453,536–550`; `transformer/pretrain_dataset.cpp:450–471,529–534,603–656,682–745,793–952,981–1200,1688–1704,1846–1900`|Count reservations, accepted optimizer exposures and discarded work separately. Include state in snapshots.|
|`transformer/train_cuda.cu:2142–2145,2810–2841,3021–3040,3349` and `tools/test_clkt_packer.cpp:216–247,343–484,487+`|Finalize microbatches once per optimizer decision; compare committed counts after interruption.|
|`scripts/eval_crosslingual_transfer.py:53–108,196–244,562–654,768–917,944–1080,1152–1238,1342–1461`|Version grader/cache, strict numeric contracts, completeness, unconditional and paired metrics, enforce exit code.|
|`tools/infer.cpp:659–714`; read-only `transformer/transformer.cpp:324–346`|Use independent candidate prefills as the correctness baseline for local-ring cache tests.|
|`scripts/run_clkt_proof_150usd.sh:208–240`, `scripts/run_clkt_proof_v2.sh:171–268`, `scripts/run_crossicpt_mini_exp.sh:208–251`, `scripts/train_pipeline.py:298–345`|Propagate failures, audit all required artifacts and refuse stale cached gates.|

## 2. Fail before launch when a stream is impossible

The pilot currently accepts missing exposure files at 171, writes 0% at 434/450 and the compiler repeats that fallback at 183. In `build_pilot_suite` validate before materialization and use `float(fact_budget_pct)` unconditionally in both places. Explicit zero must suppress fact materialization. Require nonempty probes, unseen and leakage audit on the experimental path. Keep fact-free smoke tests explicit with `fact_budget_pct=0`.

```python
if fact_budget_pct > 0:
    for path in (exposures_path, probes_path, unseen_path):
        if path is None or not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'missing required CLKT input: {path}')
else:
    exposures_path = None
# Replace optional tokenizer fallback at 371+; no byte estimate in proof mode.
from scripts.bpe_reference import BPEReference
tok = BPEReference(ROOT / 'vocab_10')
```

Use the launcher's existing import convention if run as a file. At `crosslingual.py:474` open `out_index_path.open('w', encoding='utf-8', newline='\n')`. Reject an invalid `target_byte_offset` rather than clamping to zero for paired rows. Require UTF-8 prefix decode, no embedded document separators, nonempty target and a token-stable boundary. For CrossIC compare actual encoded adjacent tagged blocks including separators with the declared 2,048 limit. Reduce chunk size and rerender from original content, or reject the local-visibility claim. Reject silent loss of trailing chunks. For instance the `apple`/`satu` case in the analysis measured 2,056, not 2,048. Byte estimates may remain diagnostic only.

At `compile_clkt_plan.py:183` replace the conditional fallback. Import `math`. At 255 perform capacity validation before computing the manifest hash. Validate shard paths relative to the repository root, not the process directory. `token_count` at `crosslingual.py:489–494` **already includes both wrappers when `token_mode=tokenizer`**. Re-encode the actual indexed slices. Never add two to an already framed count. Earlier 253×16 is a screening calculation; an estimated index is not an exact capacity certificate.

```python
eff_fact_pct = float(fact_budget_pct)
if not math.isfinite(eff_fact_pct) or eff_fact_pct < 0 or not 0 <= apct < 100:
    raise ValueError('invalid stream percentage')
if eff_fact_pct + apct >= 100 or type(fact_max_repeats) is not int or fact_max_repeats < 0:
    raise ValueError('invalid filler or repeat budget')
if bool(fact_shards_final) != (eff_fact_pct > 0):
    raise ValueError('fact shards and requested budget disagree')
```

Proposed compiler helper (imports `json`, `hashlib`, `Path`). Pass absolute paths or resolve from `ROOT`. For six-language proofs separately require coverage of each requested source language. Each record ID must be unique, even when a fact has multiple paraphrases. The repeat cap is per **record** across the run; also report aggregate by fact.

```python
def fact_lengths(shards, tokenizer, root):
    lengths = {}
    for shard in shards:
        ip = root / shard['index_path']
        with (root / shard['text_path']).open('rb') as src:
            for line in ip.read_text(encoding='utf-8').splitlines():
                e = json.loads(line)
                rid = e['record_id']
                if not rid or rid in lengths or not e.get('fact_id') or e['task'] != 'source_only':
                    raise ValueError('bad fact identity')
                src.seek(e['byte_offset'])
                raw = src.read(e['byte_length'])
                if not raw or len(raw) != e['byte_length'] or hashlib.sha256(raw).hexdigest() != e['checksum']:
                    raise ValueError(f'bad fact slice: {rid}')
                n = len(tokenizer.encode(raw.decode('utf-8'), True, True))
                if e['token_mode'] != 'tokenizer' or n != e['token_count']:
                    raise ValueError(f'reindex with pinned tokenizer: {rid}')
                lengths[rid] = n
    if not lengths:
        raise ValueError('empty fact stream')
    return lengths

def check_capacity(lengths, phases, cap):
    need = 0
    for p in sorted(phases, key=lambda x: x['seq_len']):
        target = p['budget_tokens'].get('facts', 0)
        need += target
        available = sum(n for n in lengths.values() if n <= p['seq_len'])
        if target and not available:
            raise ValueError('no fact fits this phase')
        if cap and need > cap * available:
            raise ValueError(f'fact demand {need} exceeds capacity {cap*available}')
```

Call `check_capacity(fact_lengths(fact_shards_final, tok, ROOT), phase_list, fact_max_repeats)` when enabled. This is a necessary bound, not a packing proof. Do not mark a manifest executable with `validate_shards=False`. A cap of 0 means unlimited repetitions, still requiring at least one fitting record. For the 1M pilot, 5% requires 50,000 framed slots; 16 repeats require ≥3,125 eligible slots per complete pass. Prefer more independent facts over increasing repeats. Preserve historical fixtures as evidence; regenerate separately.

**Arm A:** currently `eff_tokens` includes wrapper compensation. Multiplying its full 1,000,618 by 5% increases the fact target by about 31. In the pilot branch at 247 allocate shares on `pilot_run['nominal_content_tokens']`, then add the difference only to the unpaired treatment's alignment accounting. Keep a distinct overhead field; do not treat those tokens as new semantic content. Require nonnegative overhead and phase sum equality. Use the same nominal fact target for A/B/C/D. Example insertion replacing `p_alloc = ...`:

```python
base = p['phase_tokens']
if pilot_tokens and pilot_run:
    base = int(pilot_run.get('nominal_content_tokens', base))
if not 0 < base <= p['phase_tokens']:
    raise ValueError('invalid nominal budget')
p_alloc = allocate_integer_tokens(base, shares)
p_alloc['alignment'] += p['phase_tokens'] - base
```

If unpaired text is sampled as ordinary filler, label it with the treatment budget group at ingestion or report delivery as unverified. Compare semantic sentences and actual framed doses, not only manifest totals. The compiler and native credit scheduler must use the same integer fact target divided by effective phase tokens, not the nominal percentage on compensated totals.

## 3. Producer → microbatch → committed step

`clkt_fact_delivered_` increments at pack time, before the optimizer decision. Keep it as telemetry. Add `reserved_` and `committed_records_` maps of `std::string` to `uint64_t` beside line 550, protected by `clkt_quota_mtx_`. Replace **both** eligibility lookups at 1688 and 1846 with a helper under that lock. For the first implementation restrict capped experiments to one rank; reject capped multi-rank launches until a global assignment exists. Otherwise every rank can spend the full cap. For future DDP assign record ownership or deterministic disjoint per-rank caps and sum across ranks at every gate.

```cpp
bool eligible_locked(const std::string& id) {
    return !clkt_fact_max_repeats_ ||
        committed_records_[id] + reserved_[id] < clkt_fact_max_repeats_;
}
void settle_locked(const PairSpan& sp, bool accepted) {
    if (sp.fact_id.empty()) return;
    auto& n = reserved_.at(sp.record_id);
    if (!n) throw std::logic_error("double settlement");
    --n;
    if (accepted) {
        ++committed_records_[sp.record_id];
        ++clkt_fact_exposures_[sp.fact_id];
    }
}
```

1. In `PairFit::Added` at 1887–1892 increment `++reserved_[rk]` alongside delivered count. Require nonempty record IDs; a single producer owns admission. Use one reservation per occurrence. Track outstanding tokens as well as record count. A full reserved cap is **not** proof of permanent exhaustion: let filler proceed while waiting for settlement.
2. Transfer ownership from pending packer → ready shard → active sample → `ClktBatchMeta`. Have exactly one owner release discarded pending spans, unread shard tails and interrupted microbatches. Do not release a span still held by step metadata. A simple implementation assigns each occurrence a monotonic reservation ID inside `PairSpan`; reject repeated settlements by ID, including when the same record has other pending occurrences.
3. Replace `clkt_fact_exposures_[sp.fact_id]++` at 699–702 with `settle_locked(sp,true)` inside the existing lock. Keep `sample_non_pad_tokens` for bucket totals; never add span tokens again. Add a `discard_batch` entry point taking the same lock and calling `settle_locked(sp,false)` for each fact. At `train_cuda.cu:3349` commit only when the update succeeded; on skipped/overflow/abandoned steps call discard once. Include early EOF/error exits after 3021 via a step-owned guard. On successful commit disarm that guard.
4. At 793–952 version sampler state to include committed per-record counts, next reservation ID and outstanding ownership. Snapshot only at a settled step under [01's barrier](PLAN_01_CURRICULUM.md). Serialize queued samples with reservations or discard them and release reservations before snapshot and on the uninterrupted control branch. Never reload outstanding counts without their owners. Reject ambiguous old snapshots for exact replay.
5. Quota gating: `fact_credit_` schedules shards, which can have different fill ratios. Add the actual committed non-PAD total by group to the phase report, summed over ranks. Compare `actual − target` to a declared bound, e.g. one global update's non-PAD tokens for the pilot; also require matched per-fact counts across paired arms. If the gap exceeds that tolerance, fail delivery even if the optimizer finished. For tighter control schedule by the largest token deficit including outstanding work, then remeasure. Do not silently refill missing facts with general text.

## 4. Correct the grader and preserve failures

At `eval_crosslingual_transfer.py:196–244` a token hit alone passes a negation or two contradictory answers. Use a strict **founding-year** rule after the legacy fallback and before computing `combined_ok`. Below is a conservative reference allowlist for `sf-013`. Extend approved templates per relation and language with native review. Treat unrecognized prose as unresolved and retain it in the denominator, not as a proven contradiction. Do not apply a four-digit rule to colors or people.

```python
import re, unicodedata
def canonical_digits(text):
    return ''.join(str(unicodedata.decimal(c)) if c.isdecimal() else c
                   for c in unicodedata.normalize('NFKC', text)).strip()

def founding_year_ok(probe, lang, pred):
    text = canonical_digits(pred).rstrip('.。!！').strip()
    numbers = re.findall(r'\d+', text)
    gold = {n for a in probe['answers'][lang] for n in re.findall(r'\d+', canonical_digits(a))}
    if len(numbers) != 1 or numbers[0] not in gold:
        return False
    y = numbers[0]
    if text in {y, y+'年', y+'년'}:
        return True
    for name in probe.get('aliases', {}).get(lang, []):
        formats = {'en': f'The {name} was founded in {y}',
                   'id': f'{name} didirikan pada tahun {y}',
                   'ja': f'{name}は{y}年に設立されました',
                   'ko': f'{name}는 {y}년에 설립되었습니다',
                   'zh': f'{name}成立于{y}年',
                   'ar': f'تأسست {name} عام {y}'}
        if text.casefold() == canonical_digits(formats[lang]).casefold():
            return True
    return False

# inside grade_prediction, after every permissive fallback
if probe.get('category') == 'founding_year':
    val_ok = founding_year_ok(probe, lang, pred)
```

For other categories use exact normalized accepted aliases in short-answer mode; require category-specific positive templates or adjudication for prose. Keep raw answers and reviewer reasons. Bare `1642` is value-correct but language-ambiguous. Score language independently; test response variants per prompt mode. Mark prompt leaks invalid before aggregation using the **actual rendered prompt**, including completion forms. Add grader version, tokenizer, candidate construction, prompt mode and inference binary hash to `compute_eval_cache_key`; never reuse earlier scores.

At `tools/infer.cpp:692–710` move prefix reset and forward **inside** the candidate loop for the reference path. This removes a possible ring-overwrite dependence at the cost of extra work. Test first; keep the fast path only if identical under candidate reordering and long contexts.

```cpp
// inside the valid full_ids branch, before computing lp
model.reset_kv_cache();
std::vector<float> base_logits;
for (size_t i=0; i<common_p; ++i)
    model.forward_one_token(base_logits, int(full_ids[i]), int(i));
// retain log_prob_of and suffix loop, reject empty prefix upstream
```

At evaluator 614 require `st == 'ok' and len(lps) == len(cands) and all(math.isfinite(x) and x > -1e9 for x in lps)`. Reject malformed candidate sets before scoring (one gold, ten unique alternatives **including** gold for MC10). Compare expected and actual unique `(fact_id, language, mode, variant)` keys; duplicates, omissions, overflow sentinels and inference errors must yield incomplete status, not smaller denominators. Keep raw suffix NLL and candidate-normalized probability separate.

At all three launchers enable `set -euo pipefail`, remove `--allow_below_threshold` and trailing ignored failures from mandatory evaluations. For paired studies collect both arms even on failure and exit nonzero at the end. Example replacement pattern for each pipeline, keeping its original arguments:

```bash
failed=0
run_required() {
  local log=$1
  shift
  local -a rc
  if "$@" 2>&1 | tee "$log"; then return 0; else rc=("${PIPESTATUS[@]}"); fi
  printf 'evaluation rc=%s, log rc=%s\n' "${rc[0]}" "${rc[1]}" >&2
  failed=1
}
# run_required "$log" python3 scripts/eval_crosslingual_transfer.py --strict_gate ...
# after all required invocations, before export or promotion:
(( failed == 0 )) || exit 1
```

Require the gate report and raw matching outputs for the current checkpoint fingerprint in `stage_already_done`. Distinguish passed 0, failed control 1, incomplete 2, inconclusive 3, failed threshold 4. A technically valid negative result remains useful evidence.

## 5. Tests, with an isolated fixture

Insert into `scripts/test_clkt_plan.py:405` under the existing temporary directory. Pass the generated paths to `build_pilot_suite` instead of tracked evaluation paths and ignored training paths. Use unlimited repeats **only** for the materialization-positive test or generate enough facts. Keep 16 for a separate capacity rejection. Update fact-free tests at 166 and 360 to request 0 explicitly. Never regenerate in the working checkout.

```python
import subprocess, sys
base = Path(td)
ev, tr, mf = base/'eval', base/'train', base/'manifests'
subprocess.run([sys.executable, '-B', str(ROOT/'scripts/build_crosslingual_holdout.py'),
                '--out', str(ev), '--train-out', str(tr), '--manifest-out', str(mf)],
               cwd=ROOT, check=True)
inputs = dict(holdout_train_dir=tr, probes_path=ev/'probes.jsonl',
              eval_probes_path=ev/'dev_probes.jsonl', unseen_path=ev/'unseen.jsonl',
              exposures_path=mf/'exposures.jsonl', fact_budget_pct=5.0, fact_max_repeats=0)
# Pass **inputs once instead of the seven corresponding keyword arguments.
```

Proposed `scripts/test_clkt_contract.py` assertions in a unittest method with imported `grade_prediction`, `check_capacity`:

```python
probe = next(json.loads(s) for s in (ROOT/'eval_data/clkt/probes.jsonl').read_text().splitlines()
             if json.loads(s).get('fact_id') == 'sf-013')
for pred in ['The Varen Guild was not founded in 1642.', '1642 or 1720', '11642', '']:
    self.assertFalse(grade_prediction(probe, 'en', pred)['correct'])
self.assertTrue(grade_prediction(probe, 'en', 'The Varen Guild was founded in 1642.')['combined_ok'])
self.assertFalse(grade_prediction(probe, 'en', '1642')['combined_ok'])
self.assertTrue(grade_prediction(probe, 'ar', '١٦٤٢')['correct'])
p = [{'seq_len':4096, 'budget_tokens':{'facts':50000}}]
with self.assertRaises(ValueError): check_capacity({'r':253}, p, 16)
check_capacity({'r':3125}, p, 16)
```

```sh
python3 -B -m unittest discover -s scripts -p 'test_clkt*.py'
python3 -B -m unittest discover -s scripts -p 'test_*py'
c++ -std=c++17 -pthread -I. -Ibpe -Itransformer tools/test_clkt_packer.cpp transformer/pretrain_dataset.cpp transformer/model_config.cpp bpe/bpe_tokenizer.cpp -o "$TMPDIR/clkt_contract"
"$TMPDIR/clkt_contract"
bash -n scripts/run_clkt_proof_150usd.sh
bash -n scripts/run_clkt_proof_v2.sh
bash -n scripts/run_crossicpt_mini_exp.sh
```

|Integration procedure|Expected|Release blocker|
|---|---|---|
|Generate A–D, seeds 42–44, same held-out entities. Recompile on LF and CRLF hosts. Delete one exposure, mutate a byte and duplicate an ID in separate runs.|12 reproducible manifests after path canonicalization; same source-fact hashes, nominal 50k target, 5/5/5/10% alignment. Each mutation rejects before launch.|Zeroed share, changed fact dose, mismatched bytes, missing controls or split leakage.|
|In native test reserve two records with cap 1 each, skip one step, retry, commit the other, flush queue, restore and consume again.|Skip does not spend cap; committed record never eligible again. After drain `reserved=0`, sum of per-record committed counts equals fact occurrences. Same-phase restore preserves totals.|Double commit, lost opportunity, repeated committed record, underdelivery accepted or per-rank cap multiplication.|
|Teacher-forced MC with prefixes 2,047/2,048/2,049 and multi-token suffixes; reverse candidate order. Inject sentinel and omit one language.|Fresh prefill and optimized scores match by candidate within predeclared tolerance, e.g. 1e−5 absolute in CPU log-probability. Bad rows fail completeness.|Rank changes, omitted rows accepted or sentinel considered a finite score.|
|100 facts, 60 source hits, 18 known target hits, 12 combined; 7 additional target hits outside known. Add a zero-known direction.|Conditional 30%, combined 20%, unconditional 25%; zero-known undefined. Compare A/C intersection by entity and bootstrap groups.|Inflated denominator, zero-known shown as valid, or a gain claimed from fewer source-known facts.|
|Stub evaluation returning codes 0–4 under `tee`, then delete report and rerun cached stage.|Only 0 with complete matching artifacts eligible; other outcomes logged and block promotion.|Shell exit 0 after failed required evaluation, cached success on stale checkpoint.|

The historical 67/68 checkout result is a baseline, not the acceptance count after adding tests. Require zero failures in a fresh checkout without prebuilt holdouts. Passing all controls authorizes an experiment; it does not establish that paired training improves recall.
