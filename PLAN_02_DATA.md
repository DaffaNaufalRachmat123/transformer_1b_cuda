# 02 · v10 token parity, bounded packing and verifiable dataset output

**Proposal only, working tree `c9b6480`.** Line numbers below refer to the original files. The Python pipeline is an alternative export path. `transformer/train_cuda.cu:2142–2145` calls native `tok.encode(text,true,true)` on text. Do not point the native text loader at the binary directory. [Original failures](LLM_DATA_PIPELINE_SPECIFICATION.md) · [01](PLAN_01_CURRICULUM.md) · [03](PLAN_03_CLKT.md) · [06](PLAN_06_AGENT.md)

## Change map and format contract

Paths below are under `llm_data_pipeline/` unless qualified. Apply as one format migration in a new output directory. Do not rewrite old shards in place.

|File: original lines|Fault → change|
|---|---|
|`configs/pretrain.yaml:199–207,369–409,421`|Old vocabulary, EOS and packing name. Select v10, validate explicit language allowlist and version. Review older mixing schedule separately; a tokenizer fix does not implement the 260B curriculum.|
|`tokenization/encoder.py:17–51,51–107,121–189`|Character/hex fallback generates PAD. Delegate to one byte-level implementation, reject truncation, standardize endian.|
|`tokenization/sequence_packer.py:20–49,56–137,146–158`|Fit excludes inserted marker; long tails vanish. Pack complete framed documents once, with exact segment IDs and counters.|
|`pipeline_runner.py:55–85,128–133,565–639`|Empty stages, stale results, missing language, masking and incompatible defaults. Validate before stage publication, group before packing.|
|`binary_dataset/shard_writer.py:17–20,46–83,84–144,146–175`|Short rows silently omitted or padded with BOS. Persist signed segment IDs; version and validate reads.|
|`binary_dataset/index_builder.py:36–87,100–125`|Shard numbers restart by language; metadata contains non-JSON bytes. Use global ordinal and ordered path list.|
|`smoke_test.py:19–53,110–115,192–230` and proposed `scripts/test_data_contract.py`|Exercise real survivors, malformed rows, cross-language lookup and native parity.|
|Read-only oracles: `scripts/bpe_reference.py:57–84,173–220`, `bpe/bpe_tokenizer.cpp`, `mobile/tokenizer_test_vectors.json`, `vocab_10/{vocab,merges}.txt`, `bpe_v10.bin`, `transformer/train_cuda.cu:2844–2909`|v10 IDs, shifted labels and boundary resets. Keep `filtering/length_filter.py:20–29,43–80` production thresholds; improve the fixture.|

Contract: unsigned 32-bit IDs `0..98303`; BOS 0, EOS 4, PAD 15. Only padding has segment −2. Nonnegative IDs identify documents within the row. Do not confuse segment IDs with a binary loss mask. Documents in the plain-text API cannot contain reserved control IDs. Tagged CLKT is a separate validated path. Long documents fail with source ID and required size; route them to a larger context or an explicit reviewed segmentation job. No implicit discard, tail slicing or oversize row.

## A. Encoder and configuration

Merge these keys into the existing sections, preserving unrelated keys. Use a run-specific staging root. For six-language exports explicitly set `language_id.target_languages: [en, id, ja, ko, zh, ar]` and verify upstream routing and proportions for all six; do not invent missing proportions.

```yaml
tokenization:
  vocab_dir: vocab_10
  bos_id: 0
  eos_id: 4
  pad_id: 15
  max_seq_len: 2048
  packing_algorithm: next_fit_decreasing
binary_dataset:
  version_prefix: pretrain_v3
  index_enabled: true
```

Change constructor paths and `eos_token='<|end|>'`, `eos_id=4`. Replace `load_vocab`, `encode`, `decode` and delete the incompatible `_bpe_encode`; retain `encode_documents` and stats. Run as a module from the repository root so `scripts` is importable. Use the reference for correctness first; a native binding can replace it only after equality checks.

```python
from pathlib import Path
from scripts.bpe_reference import BPEReference

def load_vocab(self):
    vp, mp = Path(self.vocab_path).resolve(), Path(self.merges_path).resolve()
    if vp.name != 'vocab.txt' or mp != vp.with_name('merges.txt'):
        raise ValueError('expected a matching vocab.txt and merges.txt')
    ref = BPEReference(vp.parent)
    names = (self.bos_token, self.eos_token, self.pad_token)
    ids = tuple(ref.tok2id[n] for n in names)
    if len(ref.tokens) != 98304 or ids != (0, 4, 15) or ids != (self.bos_id, self.eos_id, self.pad_id):
        raise ValueError('v10 special-token contract mismatch')
    self.ref, self.vocab, self.vocab_size = ref, ref.tok2id, len(ref.tokens)
    self.id_to_token = dict(enumerate(ref.tokens))

def encode(self, text, add_bos=True, add_eos=True, max_len=None):
    if not isinstance(text, str) or not text.strip():
        self.stats['empty'] += 1
        raise ValueError('empty document')
    body = self.ref.encode(text, False, False)
    if not body or any(i < 16 or i >= self.vocab_size for i in body):
        raise ValueError('reserved token in plain text')
    ids = ([self.bos_id] if add_bos else []) + body + ([self.eos_id] if add_eos else [])
    limit = self.max_seq_len if max_len is None else max_len
    if len(ids) > limit:
        raise ValueError(f'document needs {len(ids)} slots, limit {limit}')
    self.stats['total_documents'] += 1
    self.stats['total_tokens'] += len(ids)
    return ids

def decode(self, ids, skip_special=True):
    return self.ref.decode(ids, skip_special=skip_special)
```

Wrap `encode_documents` line 113 errors with `raise ValueError(f"doc={doc.get('doc_id')}: {exc}") from exc`. Record SHA-256 of both text assets and native binary in the run manifest; compare against the approved checkpoint hashes before export. Size and special IDs alone do not establish identity. Use `<` instead of `>` in `encoder.py:128` and both `sequence_packer.py:149–155` struct format strings. Mark those **raw** arrays as v3-only in caller metadata, distinct from shard files with headers.

## B. Pack the entire framed length

Change packer defaults to `eos_id=4`, `packing_algorithm='next_fit_decreasing'`, `document_boundary_marker=False`. Replace `pack` body. A new boundary is unnecessary because the encoder already supplied both markers. Reject obsolete settings rather than silently changing algorithm. Keep `_finalize_sequence` padding and stats with the precondition below.

```python
if self.seq_len < 3 or self.doc_boundary_marker or self.algorithm != 'next_fit_decreasing':
    raise ValueError('expected framed next-fit input')
rows, segments = [], [] if return_attention_mask and self.generate_attn_mask else None
items = []
for doc in documents:
    ids = doc[token_ids_field]
    if not isinstance(ids, list) or not 3 <= len(ids) <= self.seq_len:
        raise ValueError(f"invalid length for {doc.get('doc_id')}")
    if ids[0] != self.bos_id or ids[-1] != self.eos_id or any(
        type(i) is not int or not 16 <= i < 98304 for i in ids[1:-1]):
        raise ValueError('invalid document frame or payload')
    items.append(ids)
seq, mask, seg = [], [], 0
for ids in sorted(items, key=len, reverse=True):
    if len(seq) + len(ids) > self.seq_len:
        self._finalize_sequence(seq, mask, rows, segments)
        seq, mask, seg = [], [], 0
    seq.extend(ids)
    mask.extend([seg] * len(ids))
    seg += 1
    self.stats['total_documents_packed'] += 1
    self.stats['total_tokens'] += len(ids)
if seq:
    self._finalize_sequence(seq, mask, rows, segments)
return rows, segments
```

Before line 128 insert `if not 0 < len(seq) <= self.seq_len or mask is None or len(mask) != len(seq): raise ValueError('invalid row')`. For each call check **deltas** in cumulative counters: `used == input framed tokens`, `wasted >= 0`, `used + wasted == len(rows)*S`. The old unframed `[16,17],[18,19]` at S=4 must now reject. Framed `[0,16,17,4],[0,18,19,4]` must produce two complete four-slot rows. No extra separator.

## C. Orchestrate the stages

At `pipeline_runner.py:60–85` raise on unknown stage; capture `before=len(self._current_docs)` before dispatch, pass `docs_in=before`, and re-raise stage exceptions after recording the failure. A failed stage cannot be followed by a success summary. Reject empty required stages in `_save_docs` **before** writing. For a single-stage restart require a verified predecessor file or fail explicitly. Replace 571–600 after imports:

```python
from collections import defaultdict
from pathlib import Path
base = Path(cfg.get('vocab_dir', 'vocab_10'))
size = int(cfg.get('max_seq_len', 2048))
special = {k: int(cfg[k]) for k in ('bos_id','eos_id','pad_id')}
encoder = TokenizationEncoder(str(base/'vocab.txt'), str(base/'merges.txt'),
                              max_seq_len=size, **special)
encoder.load_vocab()
groups = defaultdict(list)
allowed = set(self.config['language_id']['target_languages'])
for doc in self._current_docs:
    if doc.get('language') not in allowed:
        raise ValueError(f"unmapped language: {doc.get('language')}")
    groups[doc['language']].append(doc)
packed_docs = []
for lang, docs in sorted(groups.items()):
    p = SequencePacker(seq_len=size, packing_algorithm=cfg['packing_algorithm'], **special)
    rows, masks = p.pack(encoder.encode_documents(docs))
    if masks is None or not rows or len(rows) != len(masks):
        raise ValueError('missing segmented output')
    for i, (row, mask) in enumerate(zip(rows, masks)):
        packed_docs.append(dict(doc_id=f'{lang}_{i:010d}', language=lang,
                                token_ids=row, attention_mask=mask, seq_len=size))
if not packed_docs:
    raise ValueError('no packed rows')
self._save_docs(packed_docs, 'tokenization')
```

At 608–618 forbid empty input and unknown language, require all declared widths equal `config['tokenization']['max_seq_len']`. Do not mix language and domain fields. If the input includes non-language buckets give them a separate declared mapping or reject. At 626–634 build the index only after readback; publish the staged directory by same-filesystem rename after all checks. A failed run must not overwrite a previous `index.json`.

## D. Writer ↔ reader ↔ index: migrate together

Use `SHARD_VERSION=3` at line 18, retain `<8sIIII32s` header. Each row is `S` little-endian uint32 IDs then `S` little-endian int32 segments, followed **after all rows** by existing metadata length and JSON. Update size estimate at 61 to `8*self.seq_len`; include actual header/trailer when enforcing a hard size cap. At 84–98 replace silent filtering with `return self.write_shards([(d[token_ids_field], d['attention_mask']) for d in documents], language, {'source':'pipeline'})`. Change type annotations of both `write_shards` and `_write_shard_file` to `List[Tuple[List[int],List[int]]]` and import `Tuple`. Reject callers supplying a bare token list. Validate before opening the output and again on read.

```python
def validate_row(ids, seg, size):
    if len(ids) != size or len(seg) != size:
        raise ValueError('row width')
    n, expected = 0, 0
    while n < size and ids[n] != 15:
        if ids[n] != 0:
            raise ValueError('missing BOS')
        end = ids.index(4, n+1)  # missing EOS raises ValueError
        if end <= n+1 or any(not 16 <= t < 98304 for t in ids[n+1:end]):
            raise ValueError('payload')
        if any(s != expected for s in seg[n:end+1]):
            raise ValueError('segment mismatch')
        n, expected = end+1, expected+1
    if not expected or any(t != 15 for t in ids[n:]) or any(s != -2 for s in seg[n:]):
        raise ValueError('invalid padding')

# replace writer lines 131–136 inside the existing file context
for ids, seg in sequences:
    validate_row(ids, seg, self.seq_len)
    f.write(struct.pack(f'<{self.seq_len}I{self.seq_len}i', *ids, *seg))
```

At 146–165 reject short header, incorrect magic/version, zero width/count and truncated/extra payload. Validate trailer length at `SHARD_HEADER_SIZE + 8*seq_len*n_samples` against file size. Store hashes of complete files in metadata, verify before first lookup. Return magic as `magic.hex()` **after** byte comparison, so metadata serializes. Replace 167–175:

```python
def read_shard_row(self, path, sample_idx):
    h = self.read_shard_header(path)
    if not 0 <= sample_idx < h['n_samples']:
        raise IndexError(sample_idx)
    s = h['seq_len']
    with open(path, 'rb') as f:
        f.seek(SHARD_HEADER_SIZE + sample_idx*8*s)
        row = struct.unpack(f'<{s}I{s}i', f.read(8*s))
    ids, seg = list(row[:s]), list(row[s:])
    validate_row(ids, seg, s)
    return ids, seg

def read_shard_tokens(self, path, sample_idx):
    return self.read_shard_row(path, sample_idx)[0]
```

In `index_builder.py:53–76` reject empty lists, duplicate `(language,shard_idx)` and mixed widths or versions. Sort as today. Replace the inner index loop and add the ordered table to metadata; retain the path mapping for existing consumers. Use paths relative to `output_dir` before publication. `lookup` must reject negative or out-of-range indices, short entries and ordinals outside this table. Pin little-endian `<II` for both write/read. Rank assignment must use global ordinal, validate `0 <= rank < world_size`, open once outside its loop.

```python
for ordinal, shard in enumerate(all_shards):
    for offset in range(shard['n_samples']):
        f.write(struct.pack(INDEX_ENTRY_FORMAT, ordinal, offset))
        total_sequences += 1
# immediately after metadata construction, before JSON serialization
metadata['shard_table'] = [os.path.relpath(s['path'], self.output_dir) for s in all_shards]
metadata['format_version'] = 3
```

## E. Smoke and integration tests

In `smoke_test.py:110–115` add a unique valid document to the raw synthetic fixture using the same schema as an existing English row. Use three original sentences totaling >200 characters and >20 words, e.g. `A field team planted native trees along a river in early spring. Each month the volunteers measured changes in water clarity and recorded the birds nesting nearby. Their final report compared the new observations with the previous winter and explained the differences.` Retain short negative controls. At 200 use `docs=clean`; at 214 and before 225 raise `RuntimeError('no surviving documents')` if empty. Check the positive fixture survives. Use explicit exceptions so `python -O` cannot turn off the gate. Extend smoke through export in a temporary directory; do not use production data or defaults.

Proposed `scripts/test_data_contract.py`, core independent expectations:

```python
import json, unittest
from pathlib import Path
from llm_data_pipeline.tokenization.encoder import TokenizationEncoder
from llm_data_pipeline.tokenization.sequence_packer import SequencePacker

class DataContract(unittest.TestCase):
    def test_vectors(self):
        e = TokenizationEncoder(); e.load_vocab()
        cases = json.loads(Path('mobile/tokenizer_test_vectors.json').read_text())['cases']
        for x in cases:
            self.assertEqual(e.ref.encode(x['text']), x['ids'])
        for text in ['ネラル駅のランタンは青色です。','فانوس محطة نيرال أزرق.',
                     'Hi, how can I help you today?', 'biru', '한국어', '蓝色', 'a\r\n😀']:
            ids = e.encode(text)
            self.assertEqual((ids[0], ids[-1]), (0,4))
            self.assertNotIn(15, ids)
            self.assertEqual(e.decode(ids), text)
        with self.assertRaises(ValueError): e.encode('x<|pad|>')

    def test_boundary(self):
        p = SequencePacker(seq_len=7)
        docs = [{'token_ids':[0,t,4]} for t in (16,98303)]
        self.assertEqual(p.pack(docs), ([[0,16,4,0,98303,4,15]], [[0,0,0,1,1,1,-2]]))
        self.assertEqual((p.stats['tokens_used'],p.stats['tokens_wasted']), (6,1))
        with self.assertRaises(ValueError): p.pack([{'token_ids':[0]+[16]*6+[4]}])
```

```sh
python3 -B -m unittest discover -s scripts -p 'test_data_contract.py'
python3 -B -m llm_data_pipeline.smoke_test --num-docs 100
python3 -B -O -m llm_data_pipeline.smoke_test --num-docs 100
python3 -B -m unittest discover -s scripts -p 'test_*py'
```

|Combined test procedure|Required result|Failure signal|
|---|---|---|
|Native binary and text tokenizer → reference → encoder, no wrappers then both wrappers, 13 vectors + six scripts, combining marks and long punctuation|Same ID lists, exact bytes on ordinary input; control-vector ID tests run directly on tokenizer, not plain-text ingestion.|Any divergent ID, ordinary PAD, normalization drift or swapped assets.|
|Set `PipelineRunner._current_docs` to EN and JA fixtures, S=64, temp roots. Call `_run_tokenization()` then `_run_binary_dataset()`. Read both index entries, resolve `shard_table`, decode.|Two rows, `en/` and `ja/` both local index 0, global `(0,0)` and `(1,0)`. Row masks equal in-memory masks. Rank 0 and 1 sets disjoint, union complete.|`unknown`, one overwritten file, JSON bytes error, same lookup twice, dropped mask or stale path.|
|Read `[0,16,4,0,98303,4,15]` and derive `active[i] = seg[i]>=0 and seg[i]==seg[i+1]` with last false. Compare trainer mask on same fixture.|`[1,1,0,1,1,0,0]`; active positions per doc start at zero. ID 98303 survives.|EOS→BOS label, PAD prediction, 16-bit wrap or different next-token targets.|
|Feed all short documents, one invalid ID, missing file, width S+1, body bit flip, invalid segment, v2 header or truncated trailer separately.|Each fails at owner stage with nonzero exit and no published new index. Explicitly assert an old successful export still reads.|Success banner, zero sequences, partial publication, implicit padding or truncation.|

Release only after all positive and negative controls pass together. Keep text training as the reference until a separate native v3 reader demonstrates identical tokens, positions, masks, sample order and restart behavior. A Python readback alone is insufficient.
