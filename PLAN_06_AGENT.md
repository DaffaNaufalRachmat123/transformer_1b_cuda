# 06 · Repair repository-agent execution, compaction and verification

**Documentation only.** Original coordinates at working tree `c9b6480`. Proposed code is organized by owner; apply together in a future implementation. [Reasoning and sizing study](PREDICTABLE_UPGRADE.md) · [02 tokenizer contract](PLAN_02_DATA.md) · [05 inference](PLAN_05_THROUGHPUT.md).

## 1. What currently goes wrong

The native binary rejected `--temp`; the wrapper also omits required config and tokenizer arguments. A punctuation-heavy prompt reported 506 tokens but required 1,428 with v10 BOS. Two identical lines led to the first line being changed instead of the intended second. A passing stub named `unrelated` made the runner stop without edits. The existing six passing tests do not rule out these failures. Resolve in this order: native command → exact budget → validated reads and edits → controller-owned verification → recovery and training parity.

|Original file and lines|Responsibility after change|
|---|---|
|`scripts/agent_compaction/run_agent_cli.py:9–31,34–63,66–107`|Resolve model, config, tokenizer, context cap and fixed test command. Propagate model/test timeouts and nonzero exits.|
|`tools/infer.cpp:211–224,486–529,588–620`; `infer_cpp/CMakeLists.txt:12–26`|Read-only native contract, CPU integration target. Use text vocabulary directory and one pre-rendered chat string.|
|`scripts/agent_compaction/state_renderer.py:18–84,86–114,126–157,158–226,228–248`|Replace global v9 fallback, preserve constraints, exact final count, strict tool schema.|
|`scripts/agent_compaction/runner.py:59–136,138–176,177–254,255–331`|Session-local state, bounded search, file snapshots, unique span replacement, verification ledger and truthful report.|
|`scripts/agent_compaction/ast_outline.py:150–232,265–476,486–550,570–623`; `obs_compactor.py:19–80,83–124,193–198`|Do not silently select a similarly named symbol. Preserve excerpt provenance and full diagnostic references. Keep existing language parsers.|
|Proposed `scripts/agent_compaction/session_store.py`; `__init__.py` only if exporting its public names|Persist a revisioned event log and full observations outside the working tree. Recover the controller state rather than trusting model recollection.|
|`scripts/code11/compacted_steps.py:42,188–272,513–590,730–734,770–779`; `scripts/code11/corpus.py:16–20`; `scripts/bpe_reference.py:57–84,173–211`|Compacted training examples and runtime use identical prompt accounting. Avoid changing historical corpus counts by accident.|
|`scripts/agent_compaction/test_compaction.py:159–209,255–298,298–376` plus proposed `test_agent_contract.py`|Keep existing language coverage; add independent token oracle, command capture, stale-state and false-success controls.|

## 2. One tokenizer and one context budget

At `state_renderer.py:38–84` replace the singleton, implicit compilation and byte estimate. `scripts/` is on `sys.path` for the current CLI and tests. Support repository-root imports too. Construct once per run; cache only by verified asset hash if necessary. `root` means model project, not the target checkout. Reject missing/mismatched weights, config and v10 vocabulary in the launcher using the checkpoint's recorded tokenizer hashes. Reading the size alone cannot prove compatibility.

```python
try:
    from scripts.bpe_reference import BPEReference
except ModuleNotFoundError:
    from bpe_reference import BPEReference

def get_token_counter(root=None, *, vocab_dir=None):
    base = Path(root) if root else Path(__file__).resolve().parents[2]
    enc = BPEReference(Path(vocab_dir) if vocab_dir else base/'vocab_10')
    if len(enc.tokens) != 98304 or enc.tok2id.get('<|endoftext|>') != 0:
        raise ValueError('wrong tokenizer')
    def count(text):
        ids = enc.encode(text, False, False)
        return len(ids) + int(not ids or ids[0] != enc.bos)
    return count
```

The BOS rule matches `infer.cpp:595–605`. No automatic EOS is added to the prompt. With a requested 320-token answer at preset 1,024, allow **704 including BOS**; with the legacy training reserve 340, allow 684. At preset 2,048 with reserve 560 allow 1,488. A CLI cap must not exceed `max_seq_len` or a smaller verified checkpoint limit. Never silently grant the current minimum of 128 input tokens when the reserve already consumed them.

In `render_step_prompt` keep the `build()` function and existing role template. Replace `max(128,...)` and the trimming block after `build`. Keep the full original ticket, required checks, last failure and pending exceptions. Optional history may shrink. A short ticket with many repeated observations should fit; an irreducibly oversized ticket must yield an explicit error before inference. Store the raw observation externally first.

```python
if not 0 < res_out < preset:
    raise ValueError('invalid output reservation')
max_input_tokens = preset - res_out
# after build(); do not apply max_ticket_chars to required content
pinned = 'Checklist: ' + '; '.join(state.requirements) if state.requirements else ''
if state.last_test:
    pinned += ' LastTest: ' + state.last_test
optional = ' | '.join(x for x in state.compact_summary().split(' | ')
                      if not x.startswith(('Checklist:', 'LastTest:')))
if count_tok(build(ticket, pinned, '')) > max_input_tokens:
    raise ValueError('pinned state exceeds context; split the task or increase preset')
for summary in [pinned + ' ' + optional, pinned]:
    candidate = build(ticket, summary.strip(), obs)
    n = count_tok(candidate)
    if n <= max_input_tokens:
        return candidate, n
keep = len(obs)
while keep:
    keep = keep * 3 // 4
    short = obs[:keep] + '\n[partial observation: re-read before editing]'
    candidate = build(ticket, pinned, short)
    n = count_tok(candidate)
    if n <= max_input_tokens:
        return candidate, n
raise ValueError('no space for observation and recovery hint')
```

Mark partial observations in the controller, **not just in text**. A partial file read cannot authorize an edit. Include an observation ID in the hint, and expose existing `read(path,start,end)` for recovery. When no source line fits, request a smaller task or larger preset. Before every model call independently check `count(prompt) == reported` and `reported + reserve <= preset`. Make the check an explicit exception, not a Python `assert` removed by `-O`.

## 3. CLI → native inference

Replace `run_agent_cli.py:34–47`. Keep `--temp` as a wrapper compatibility name only. The binary expects `--temperature`, `--max_tokens`, `--config` and `--vocab` (directory). Do not add `--chat_format` because the renderer already emits `<|system|>…<|user|>…<|assistant|>`. Leave stderr out of tool JSON. Keep the single-shot timeout configurable for large CPU models.

```python
def make_infer_model_fn(infer_bin, model_path, max_new_tokens, temperature,
                        *, config, vocab_dir, preset, count, timeout=120):
    def call(prompt):
        n = count(prompt)
        if not prompt or max_new_tokens < 1 or n + max_new_tokens > preset:
            raise ValueError('invalid prompt budget')
        cmd = [str(infer_bin), '--model', str(model_path), '--config', str(config),
               '--vocab', str(vocab_dir), '--ctx', str(preset), '--strict_context',
               '--max_tokens', str(max_new_tokens), '--temperature', str(temperature),
               '--prompt', prompt]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode or not p.stdout.strip():
            raise RuntimeError(f'inference rc={p.returncode}: {p.stderr[:400]}')
        return p.stdout.strip()
    return call
```

Add `import json` and `from agent_compaction.state_renderer import get_token_counter`. Insert the following parser options before 83, then replace harness and model construction at 88–95. Add matching keyword-only constructor arguments in `runner.py:138–155`. Preserve the existing native binary path and report language. Use a fixed controller check `required` for the single-command CLI. In a multi-check library client map stable names to separate test callables.

```python
ap.add_argument('--config', required=True, type=Path)
ap.add_argument('--vocab_dir', type=Path, default=ROOT/'vocab_10')
# after parsing and resolving repo_root/repo_name
cfg = json.loads(args.config.read_text(encoding='utf-8'))
if cfg['vocab_size'] != 98304 or not 0 < args.max_new_tokens < args.preset <= cfg['max_seq_len']:
    ap.error('model and requested context disagree')
count = get_token_counter(vocab_dir=args.vocab_dir)
model_fn = make_infer_model_fn(args.infer_bin, args.model, args.max_new_tokens, args.temp,
    config=args.config, vocab_dir=args.vocab_dir, preset=args.preset, count=count)
harness = CompactedRepoHarness(repo_root=repo_root, repo_name=repo_name, lang=args.lang,
    preset=args.preset, token_fn=count, reserve_output=args.max_new_tokens,
    required_tests=('required',),
    test_runner=make_shell_test_runner(repo_root, args.test_cmd, args.test_timeout))
```

At 50–63 resolve the operator-provided command once, never substitute a model-selected test for the acceptance suite. For a simple argv command use `argv=shlex.split(test_cmd_template)` and `subprocess.run(argv, cwd=repo_root, capture_output=True, text=True, timeout=timeout_s)`; reject empty argv and `{test}` placeholders for this mode. For multiple commands use a fixed project test script. Catch `TimeoutExpired`, `OSError`, budget and inference failures at the CLI boundary; report **infrastructure failure** separately (suggest exit 2), unresolved ticket exit 1, verified exit 0. Update the example at 9–18 with both required inputs.

## 4. Validate the action and the actual observed text

At `parse_tool_call:228–248` keep supported exact fenced JSON and optional thought stripping, replace first/last brace extraction with `json.loads(s)` consuming the entire remainder. Reject duplicate JSON keys via `object_pairs_hook`, unknown fields, multiple actions and wrong types. No implicit `str(None)` or `int('abc')`. Example validation after parsing:

```python
required = {'search':('query',), 'outline':('path',), 'read':('path',),
            'edit':('path','old','new'), 'run_test':('test',)}
if not isinstance(obj, dict) or not isinstance(obj.get('tool'), str): return None
tool = obj['tool']
if tool not in required: return None
fields = required[tool]
if any(not isinstance(obj.get(k), str) or (k != 'new' and not obj[k].strip()) for k in fields):
    return None
allowed = {'tool', *fields} | ({'start','end','symbol'} if tool == 'read' else set())
if set(obj) - allowed: return None
for k in ('start','end'):
    if k in obj and (type(obj[k]) is not int or obj[k] < 1): return None
if 'symbol' in obj and (not isinstance(obj['symbol'],str) or not obj['symbol'].strip()): return None
if obj.get('end', obj.get('start',1)) < obj.get('start',1): return None
return obj
```

At `ast_outline.py:570–585` replace first fuzzy match with `if len(exact) != 1: raise ValueError('symbol missing or ambiguous; specify lines')` then `match = exact[0]`. Reject starts beyond EOF. At 597–604 handle a single overlong first line explicitly; either support column windows or reject with a smaller-context hint. Do not report unseen text as inspected. In `runner.py:177–200` distinguish `rg`/`grep` exit 1 (no hits) from other failures and handle missing binaries/timeouts. For large repos prefer `git grep -n -F -- query` for tracked files plus a bounded untracked search. Cap **raw** output via streaming, not only after `capture_output`; preserve path spaces. Record full test output in the external log before `obs_compactor.py:83–124` trims it. Include exact path, line, first actionable error and observation ID in the compact version.

### Replace first-match editing at `runner.py:255–274`

Initialize `self.reads`, `self.before` and `self.after` as empty dictionaries per run. Continue to enforce `_safe_path`. At targeted read, use `raw=p.read_bytes()` then `src=raw.decode('utf-8')` strictly. Record `(digest,start,end)` for the **visible** range after rendering. Use a pending-read object until the next prompt contains the complete rendered window; an outline or clipped prompt is not authorization. Re-read if the source changed. For minimal scope require a unique exact match within the inspected span. Reject stale reads even if the snippet still appears. Use `hashlib.sha256` on bytes, not normalized text.

```python
from hashlib import sha256
def replace_seen(raw, seen, old, new):
    digest, start, end = seen
    if sha256(raw).hexdigest() != digest:
        raise ValueError('stale read')
    if not old or old == new or not 1 <= start <= end:
        raise ValueError('invalid edit')
    src = raw.decode('utf-8')
    lines = src.splitlines(keepends=True)
    if end > len(lines): raise ValueError('range outside file')
    span = ''.join(lines[start-1:end])
    newline = '\r\n' if '\r\n' in span else '\n'
    if newline == '\r\n' and '\n' in span.replace('\r\n',''):
        raise ValueError('mixed line endings')
    old, new = [v.replace('\r\n','\n').replace('\n',newline) for v in (old,new)]
    i = span.find(old)
    if i < 0 or span.find(old, i+1) >= 0 or old == new:
        raise ValueError('missing, ambiguous or unchanged snippet')
    line = start + span[:i].count('\n')
    result = ''.join(lines[:start-1]) + span[:i] + new + span[i+len(old):] + ''.join(lines[end:])
    return result.encode('utf-8'), line, line + new.count('\n')
```

Controller integration fragment after existing path validation. Catch `ValueError`, `KeyError`, `UnicodeError` and `OSError` and return a compact failure with a reread instruction. Use an isolated checkout or a cooperative write lock, because hash comparison and replacement are not a single filesystem transaction.

```python
import os, stat, tempfile
raw = p.read_bytes()
updated, start_line, end_line = replace_seen(raw, self.reads[rel], old, new)
mode = stat.S_IMODE(p.stat().st_mode)
fd, tmp = tempfile.mkstemp(dir=p.parent)
try:
    with os.fdopen(fd, 'wb') as f:
        f.write(updated); f.flush(); os.fsync(f.fileno())
    os.chmod(tmp, mode)
    if p.read_bytes() != raw: raise ValueError('changed during edit')
    os.replace(tmp, p)
finally:
    Path(tmp).unlink(missing_ok=True)
self.before.setdefault(rel, sha256(raw).hexdigest())
self.after[rel] = sha256(updated).hexdigest()
self.reads.pop(rel, None)
self.passed.clear()
state.last_test = 'pending after edit'
# retain the existing edited tag and compact_edit_result return
```

If `rel` was already edited and differs from `self.after[rel]`, block until the controller reconciles external work. For reporting use the sorted paths in `self.after` whose current hash still equals the agent output and differs from `self.before`. A reverted edit is not a change. Report external drift separately; do not attribute all `git diff` and untracked files to this run. Preserve an initial snapshot of pre-existing changes, including staged files.

## 5. Controller-owned success and recovery

In the constructor add `token_fn=None, reserve_output=None, required_tests=()` as keyword-only parameters. Store `self.token_fn=token_fn or get_token_counter()`, default reserve from `self.cfg` only when omitted and `self.required_tests=tuple(dict.fromkeys(required_tests))`. At the beginning of each run clear per-run maps and `self.passed=set()`. For repair mode require at least one fixed test; expose check names to the model in pinned instructions. A diagnostic request with no edits may report a diagnosis but is not a verified repair.

```python
# runner.py loop at 299+, before model_fn
prompt, ptoks = render_step_prompt(state, obs, preset=self.preset,
    reserve_output=self.reserve_output, token_fn=self.token_fn,
    system_prompt='Choose one JSON tool call. Required tests: ' + ', '.join(self.required_tests))
if ptoks != self.token_fn(prompt) or ptoks + self.reserve_output > self.preset:
    raise ValueError('prompt accounting mismatch')
# pending_read is set by read only and cleared on every consumption
if self.pending_read is not None:
    rel, digest, start, end, rendered = self.pending_read
    if rendered in prompt:
        self.reads[rel] = (digest,start,end)
    self.pending_read = None
```

Set `self.pending_read=None` at run start. At `read_window` return in runner 252 use `self.pending_read=(rel,sha256(raw).hexdigest(),win['start'],win['end'],win['rendered'])`. For robust provenance pass a retained-observation boolean from the renderer instead of relying only on substring containment. Reject edits after a partial read and remove any previous permission for that path at new read time.

Replace `run_test` near 275–285. The controller maps each required ticket condition to an acceptance test or explicit manual check **before** running. Track manual pending requirements separately. A real test must exercise the reported defect: for acceptance fixtures run the same check on the original snapshot and verify that it fails for the expected reason. If no trustworthy oracle exists, return unverified. Example with all conditions mapped to mandatory checks:

```python
name = call['test']
if not self.test_runner or not self.required_tests or name not in self.required_tests:
    return 'Unknown or missing mandatory check.', False
if not any(self.before[k] != v for k,v in self.after.items()):
    return 'No effective repair yet.', False
def current():
    return all(sha256((self.repo_root/k).read_bytes()).hexdigest() == v
               for k,v in self.after.items())
if not current():
    self.passed.clear(); return 'Workspace changed; re-read.', False
ok, raw_out = self.test_runner(name)
if not current():
    self.passed.clear(); return 'Workspace changed during tests.', False
state.last_test = ('PASS ' if ok else 'FAIL ') + name
if not ok:
    self.passed.discard(name)
    return compact_test_error(self.lang, raw_out, test_name=name), False
self.passed.add(name)
pending = sorted(set(self.required_tests) - self.passed)
return ('Pending: ' + ', '.join(pending), False) if pending else ('Required checks passed.', True)
```

Before the success return at 323 compare the full tracked input snapshot including related test/config files to the revision tested; any drift invalidates all results. If manual requirements remain unresolved, continue or exit unverified. Replace both calls to `collect_changed_files` with the session-local comparison. In `format_final_report:103–136` list every required check and its status in EN/JA. A passing test summary must identify the tested revision. On budget exhaustion, invalid outputs or repetition, return failure with outstanding actions. Detect A→B→A→B loops via the tuple of normalized action, revision and observation hash. Invalidate duplicate history on edits; failed checks can then legitimately be retried.

### Recovery without losing evidence

Proposed `session_store.py`: write outside the target repository. Key records by session ID and monotonically increasing step; keep content-addressed raw observations, immutable original ticket, requirements, baseline revision, config/tokenizer hashes, action, affected ranges, before/after hashes, test command and return code. Store an intent **before** mutation and completion afterward. Example append primitive for a single writer:

```python
import json, os
def append_event(path, event):
    data = (json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False)+'\n').encode()
    with path.open('ab') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
```

On restart validate revision and hashes. If the last edit has only an intent, compare current bytes to the recorded before and expected after hashes. Before → require fresh read; after → recover completed edit without applying again; neither → stop for reconciliation. Reject interior log corruption; preserve a partial last record for inspection. Rehydrate pending requirements, invalidate test receipts and read permissions, then rerun required checks. Never rely on a compact summary for current bytes. A 14-step limit does not prove 50-step recovery: run explicit 10/25/50-step interruptions in the extended harness.

## 6. Align generated trajectories with the runtime

`scripts/code11/compacted_steps.py:771` calls `native()` from `scripts/code11/corpus.py:16–20`, which hardcodes `bpe_v9.bin` in an `assert`. Avoid changing historical corpus-token counting globally. Replace that import/use **for compacted examples only** with the same counter as the runtime, preserving the bytes callback used at 188, 230, 272, 513, 536, 550, 590 and 730:

```python
from agent_compaction.state_renderer import get_token_counter
counter = get_token_counter(vocab_dir=Path(__file__).resolve().parents[2]/'vocab_10')
def tok_len(raw):
    return counter(raw.decode('utf-8'))
```

Count the final concatenated prompt, action and terminator again; never assume counts are additive across a merge boundary. Reject over-budget rows with stage/reason counts instead of truncating JSON. Require training edit examples to include an observed, unambiguous range before mutation. Add hard negatives for stale reads, wrong duplicate, unrelated success, forgotten public API constraints and edit-after-pass. Split by repository/fork before generation. Regenerate into a versioned directory only after accepting the format; old trajectories cannot certify the new policy.

## 7. How to test all components

Proposed `test_agent_contract.py` fragments in addition to existing tests. Reuse imports from `test_compaction.py`; import `BPEReference` from `bpe_reference` and `replace_seen` from the runner. Use an independent native check below because counting twice with the same callable can reproduce the same error.

```python
def test_dense(self):
    state = WorkingState(repo='demo', ticket='fix formatting')
    for cap, reserve in [(1024,340),(2048,560),(1024,320)]:
        text, n = render_step_prompt(state,'1.'*700,preset=cap,reserve_output=reserve)
        self.assertEqual(n,len(BPEReference().encode(text,True,False)))
        self.assertLessEqual(n+reserve,cap)
        self.assertIn('fix formatting',text)
    with self.assertRaises(ValueError):
        render_step_prompt(state,'x',preset=1024,reserve_output=1024)

def test_duplicate(self):
    raw=b'a = 1\r\na = 1\r\n'
    h=sha256(raw).hexdigest()
    with self.assertRaises(ValueError): replace_seen(raw,(h,1,2),'a = 1','a = 2')
    result, start, end=replace_seen(raw,(h,2,2),'a = 1','a = 2')
    self.assertEqual((result,start,end),(b'a = 1\r\na = 2\r\n',2,2))
    with self.assertRaises(ValueError): replace_seen(result,(h,1,1),'a = 1','a = 2')
```

Modify existing tests at 189–208 to distinguish oversized pinned content (expect budget exception) from optional long logs (fit). At 286 and 369 declare required test names matching the fakes. Insert fresh reads before each edit, including the second recovery edit; update trace expectations by action rather than hardcoded total. Include a fresh file already modified by the user and an unrelated untracked file. Neither belongs in `changed_files`.

```sh
python3 -B -m unittest discover -s scripts/agent_compaction -p 'test*py'
cmake -S infer_cpp -B build-agent -DCMAKE_BUILD_TYPE=Release
cmake --build build-agent --target infer -j 4
./build-agent/infer --help
```

**Cross-file deterministic fixture:** in an isolated temporary repository create `calc.py` with `def total(a, b): return a - b` and `test_calc.py` with a `unittest` asserting `total(3,2)==5` and `total(-1,1)==0`. First run `python3 -m unittest test_calc` and confirm assertion failures. Inject a scripted model returning these JSON objects in order. Run the real subprocess test runner with that fixed command. This separates harness validity from model skill.

```json
[
  {"tool":"run_test","test":"unrelated"},
  {"tool":"read","path":"calc.py","start":1,"end":1},
  {"tool":"edit","path":"calc.py","old":"return a - b","new":"return a + b"},
  {"tool":"run_test","test":"required"}
]
```

Expected steps: 1 refused, no success; 2 digest and range visible in next prompt; 3 exact one-line change and invalidated checks; 4 both tests pass, only `calc.py` reported. Delete step 2 → no edit. Replace step 3 with an incorrect change → final nonzero, failure preserved. Add a second required check and edit again after the first passes → both must rerun on final bytes.

**Real checkpoint smoke**, only in that disposable checkout after restoring the failing fixture. `$MODEL` and `$CONFIG` must match v10. Use a fresh temporary log for each run.

```sh
python3 -B scripts/agent_compaction/run_agent_cli.py --repo "$FIXTURE" --lang python \
  --infer_bin ./build-agent/infer --model "$MODEL" --config "$CONFIG" --vocab_dir vocab_10 \
  --preset 1024 --max_new_tokens 320 --max_steps 14 --temp 0 --verbose \
  --test_cmd 'python3 -m unittest test_calc' --ticket 'Fix total in calc.py to add both inputs.'
```

|Boundary|Expected|Failure condition|
|---|---|---|
|CLI mock captures argv, real binary reads same prompt|One template, exact native stderr `prompt_tokens` equals renderer. Exact fit accepted; +1 rejected before model call and by native strict mode if called independently.|`--temp` reaches binary, double BOS, hidden truncation, missing assets silently estimated.|
|Malformed JSON, repeated keys, wrong types, missing symbol, duplicate range, timed-out test, empty output|No unverified writes or green report; actionable failure. Consecutive parse errors consume the action budget.|Exception mislabeled as pass, wrong first match, stale permission or endless cycle.|
|Modify a second file externally during tests, crash immediately before/after replacement, then resume|No duplicate write; drift detected; required checks rerun; initial user work preserved.|Overwritten external edit, stale pass reused or wrong file claimed.|
|1,000–1,500 files, delayed JSON-key exception at step 25, forced compaction|Retrieve serializer and contract test; retain exception; record file recall, action count, prompt sum, test outcomes and elapsed time.|Missing exception, fabricated evidence, overflow, or related file omitted despite local test passing.|

Gate the harness on zero false successes, zero budget overruns, zero stale or ambiguous writes, passing deterministic fixtures and real CLI parity. Record actual model task success separately. A model failing to emit valid JSON is a capability failure if the inference contract passed. No matching checkpoint means the live-model test remains pending.
