"""
Shard Writer — per PLAN_02_DATA D.

Version 3 shard layout (little-endian):
  - header: SHARD_HEADER_FORMAT = <8sIIII32s
  - n_samples rows: S uint32 token IDs followed by S int32 segment IDs
  - trailer: uint32 metadata length + UTF-8 JSON metadata

Only padding has segment -2. Plain token payloads are in [16, 98304).
"""

import hashlib
import json
import os
import struct
from typing import Dict, Iterator, List, Optional, Tuple


SHARD_MAGIC = b"TS650M\x00\x00"
SHARD_VERSION = 3
SHARD_FORMAT = "ts650m_shard_v3"
SHARD_HEADER_FORMAT = "<8sIIII32s"
SHARD_HEADER_SIZE = struct.calcsize(SHARD_HEADER_FORMAT)
PAD_ID = 15
BOS_ID = 0
EOS_ID = 4
VOCAB_SIZE = 98304


def _validate_language(language: str) -> bytes:
    """Validate shard language label and pack into the fixed 32-byte header slot."""
    if not isinstance(language, str) or not language:
        raise ValueError("language must be a non-empty string")
    if (
        language in {".", ".."}
        or "\x00" in language
        or "/" in language
        or "\\" in language
    ):
        raise ValueError(f"invalid shard language label: {language!r}")
    encoded = language.encode("utf-8")
    if len(encoded) > 32:
        raise ValueError(f"shard language exceeds 32 UTF-8 bytes: {language!r}")
    return encoded.ljust(32, b"\x00")


def validate_row(ids: List[int], seg: List[int], size: int) -> None:
    """Validate one fixed-width row against the v10 framed-segment contract."""
    if not isinstance(ids, list) or not isinstance(seg, list):
        raise ValueError("row types")
    if len(ids) != size or len(seg) != size:
        raise ValueError("row width")
    if any(type(i) is not int for i in ids) or any(type(s) is not int for s in seg):
        raise ValueError("row types")
    n, expected = 0, 0
    while n < size and ids[n] != PAD_ID:
        if ids[n] != BOS_ID:
            raise ValueError("missing BOS")
        end = ids.index(EOS_ID, n + 1)  # missing EOS raises ValueError
        if end <= n + 1 or any(not 16 <= t < VOCAB_SIZE for t in ids[n + 1:end]):
            raise ValueError("payload")
        if any(s != expected for s in seg[n:end + 1]):
            raise ValueError("segment mismatch")
        n, expected = end + 1, expected + 1
    if not expected or any(t != PAD_ID for t in ids[n:]) or any(s != -2 for s in seg[n:]):
        raise ValueError("invalid padding")


class ShardWriter:
    """Write token/segment sequences to binary shard files."""

    def __init__(
        self,
        output_dir: str = "data/corpus_final",
        shard_size_mb: int = 512,
        seq_len: int = 256,
        mmap_enabled: bool = True,
    ):
        if type(seq_len) is not int or seq_len < 3:
            raise ValueError(f"seq_len must be an int >= 3, got {seq_len!r}")
        if type(shard_size_mb) is not int or shard_size_mb <= 0:
            raise ValueError(f"shard_size_mb must be a positive int, got {shard_size_mb!r}")
        self.output_dir = output_dir
        self.shard_size_bytes = shard_size_mb * 1024 * 1024
        self.seq_len = seq_len
        self.mmap_enabled = mmap_enabled

        self.stats = {
            "total_shards": 0,
            "total_sequences": 0,
            "total_tokens": 0,
            "total_bytes": 0,
            "shards_by_language": {},
        }
        self._verified_header_cache: Dict[Tuple, Dict] = {}

    def _validate_sequences(self, sequences) -> List[Tuple[List[int], List[int]]]:
        if not isinstance(sequences, list):
            raise TypeError("sequences must be a list of (token_ids, segments) pairs")
        validated: List[Tuple[List[int], List[int]]] = []
        for item in sequences:
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise TypeError(
                    "each sequence must be a (token_ids, segments) pair; bare token lists are not supported"
                )
            ids, seg = item
            if not isinstance(ids, list) or not isinstance(seg, list):
                raise TypeError("token_ids and segments must be lists")
            validate_row(ids, seg, self.seq_len)
            validated.append((ids, seg))
        return validated

    def _trailer_size(self, metadata: Optional[Dict]) -> int:
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dict or None")
        preview = dict(metadata or {})
        preview["payload_sha256"] = "0" * 64
        return 4 + len(json.dumps(preview).encode("utf-8"))

    def write_shards(
        self,
        sequences: List[Tuple[List[int], List[int]]],
        language: str = "en",
        metadata: Optional[Dict] = None,
    ) -> List[str]:
        """Write token/segment pairs to shard files for a language."""
        validated = self._validate_sequences(sequences)
        _validate_language(language)

        trailer_bytes = self._trailer_size(metadata)
        row_bytes = 8 * self.seq_len
        fixed_bytes = SHARD_HEADER_SIZE + trailer_bytes
        if fixed_bytes + row_bytes > self.shard_size_bytes:
            raise ValueError("shard size limit cannot fit one complete row and trailer")
        seqs_per_shard = max(1, (self.shard_size_bytes - fixed_bytes) // row_bytes)

        lang_dir = os.path.join(self.output_dir, language)
        if validated:
            os.makedirs(lang_dir, exist_ok=True)

        shard_paths = []
        shard_idx = 0
        n_seqs = len(validated)

        for start in range(0, n_seqs, seqs_per_shard):
            chunk = validated[start:start + seqs_per_shard]
            path = os.path.join(lang_dir, f"shard_{shard_idx:06d}.bin")

            self._write_shard_file(path, chunk, language, shard_idx, metadata)
            shard_paths.append(path)

            size = os.path.getsize(path)
            if size > self.shard_size_bytes:
                try:
                    os.remove(path)
                finally:
                    raise ValueError(
                        f"shard exceeds hard size cap: {size} > {self.shard_size_bytes}"
                    )
            self.stats["total_shards"] += 1
            self.stats["total_sequences"] += len(chunk)
            self.stats["total_tokens"] += len(chunk) * self.seq_len
            self.stats["total_bytes"] += size
            self.stats["shards_by_language"][language] = (
                self.stats["shards_by_language"].get(language, 0) + 1
            )

            shard_idx += 1

        print(f"[shard_writer] {language}: wrote {shard_idx} shards, {n_seqs:,} sequences")
        return shard_paths

    def write_shards_from_documents(
        self,
        documents: List[Dict],
        language: str = "en",
        token_ids_field: str = "token_ids",
    ) -> List[str]:
        """Extract token IDs and segment IDs from documents and write shards."""
        return self.write_shards(
            [(d[token_ids_field], d["attention_mask"]) for d in documents],
            language,
            {"source": "pipeline"},
        )

    def write_all_languages(
        self,
        documents_by_language: Dict[str, List[Dict]],
        token_ids_field: str = "token_ids",
    ) -> Dict[str, List[str]]:
        """Write shards for all languages. Returns {lang: [paths]}."""
        all_paths = {}
        for lang, docs in documents_by_language.items():
            paths = self.write_shards_from_documents(docs, lang, token_ids_field)
            all_paths[lang] = paths
        return all_paths

    def _write_shard_file(self, path: str, sequences: List[Tuple[List[int], List[int]]],
                          language: str, shard_idx: int,
                          metadata: Optional[Dict] = None):
        """Write a single v3 shard binary file with header and metadata trailer."""
        if metadata is not None and not isinstance(metadata, dict):
            raise TypeError("metadata must be a dict or None")
        if not sequences:
            raise ValueError("empty shard")
        for ids, seg in sequences:
            validate_row(ids, seg, self.seq_len)

        n_samples = len(sequences)
        lang_encoded = _validate_language(language)
        row_struct = struct.Struct(f"<{self.seq_len}I{self.seq_len}i")

        header = struct.pack(
            SHARD_HEADER_FORMAT,
            SHARD_MAGIC,
            SHARD_VERSION,
            self.seq_len,
            n_samples,
            shard_idx,
            lang_encoded,
        )
        payload_hasher = hashlib.sha256()
        payload_hasher.update(header)

        try:
            with open(path, "wb") as f:
                f.write(header)
                for ids, seg in sequences:
                    row = row_struct.pack(*ids, *seg)
                    payload_hasher.update(row)
                    f.write(row)

                meta_out = dict(metadata or {})
                meta_out["payload_sha256"] = payload_hasher.hexdigest()
                meta_bytes = json.dumps(meta_out).encode("utf-8")
                f.write(struct.pack("<I", len(meta_bytes)))
                f.write(meta_bytes)
        except Exception:
            if os.path.exists(path):
                os.remove(path)
            raise

    def read_shard_header(
        self,
        path: str,
        *,
        verify_hash: bool = True,
        use_cache: bool = False,
    ) -> Dict:
        """Read and strictly validate a v3 shard header, trailer, and SHA-256."""
        st = os.stat(path)
        cache_key = (
            os.path.realpath(path),
            st.st_ino,
            st.st_mtime_ns,
            st.st_ctime_ns,
            st.st_size,
        )
        if use_cache:
            cached = self._verified_header_cache.get(cache_key)
            if cached is not None:
                out = dict(cached)
                out["path"] = path
                return out
        file_size = st.st_size
        if file_size < SHARD_HEADER_SIZE + 4:
            raise ValueError("short shard header or trailer")
        with open(path, "rb") as f:
            data = f.read(SHARD_HEADER_SIZE)
            if len(data) != SHARD_HEADER_SIZE:
                raise ValueError("short shard header")
            magic, version, seq_len, n_samples, shard_idx, lang_bytes = struct.unpack(
                SHARD_HEADER_FORMAT, data
            )
            if magic != SHARD_MAGIC:
                raise ValueError("incorrect shard magic")
            magic_hex = magic.hex()
            if version != SHARD_VERSION:
                raise ValueError(f"unsupported shard version: {version}")
            if seq_len < 3 or n_samples == 0:
                raise ValueError("invalid shard width or sample count")

            payload_end = SHARD_HEADER_SIZE + 8 * seq_len * n_samples
            if file_size < payload_end + 4:
                raise ValueError("truncated shard payload or trailer")
            f.seek(payload_end)
            meta_len_raw = f.read(4)
            if len(meta_len_raw) != 4:
                raise ValueError("truncated shard trailer")
            meta_len = struct.unpack("<I", meta_len_raw)[0]
            if payload_end + 4 + meta_len != file_size:
                raise ValueError("invalid shard trailer length")
            meta_raw = f.read(meta_len)
            if len(meta_raw) != meta_len:
                raise ValueError("truncated shard metadata")

            try:
                language = lang_bytes.rstrip(b"\x00").decode("utf-8")
            except UnicodeDecodeError as exc:
                raise ValueError("invalid shard language") from exc
            _validate_language(language)

            if not meta_len:
                raise ValueError("missing shard metadata")
            try:
                metadata = json.loads(meta_raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError("invalid shard metadata JSON") from exc
            if not isinstance(metadata, dict):
                raise ValueError("invalid shard metadata")

            stored_payload = metadata.get("payload_sha256")
            if not isinstance(stored_payload, str) or len(stored_payload) != 64:
                raise ValueError("missing shard payload_sha256")

            full_sha = ""
            if verify_hash:
                full_hasher = hashlib.sha256()
                payload_hasher = hashlib.sha256()
                pos = 0
                f.seek(0)
                while True:
                    chunk = f.read(1024 * 1024)
                    if not chunk:
                        break
                    full_hasher.update(chunk)
                    if pos < payload_end:
                        take = min(len(chunk), payload_end - pos)
                        payload_hasher.update(chunk[:take])
                    pos += len(chunk)
                if pos != file_size:
                    raise ValueError("shard size changed while reading")
                if stored_payload != payload_hasher.hexdigest():
                    raise ValueError("shard payload hash mismatch")
                full_sha = full_hasher.hexdigest()

        result = {
            "path": path,
            "magic": magic_hex,
            "version": version,
            "seq_len": seq_len,
            "n_samples": n_samples,
            "shard_idx": shard_idx,
            "language": language,
            "size_bytes": file_size,
            "tokens": n_samples * seq_len,
            "metadata": metadata,
            "sha256": full_sha,
        }
        if verify_hash:
            self._verified_header_cache[cache_key] = dict(result)
        return result

    def iter_shard_rows(
        self, path: str
    ) -> Tuple[Dict, Iterator[Tuple[List[int], List[int]]]]:
        """Validate shard header/hashes once and stream validated rows in O(N)."""
        header = self.read_shard_header(path)
        s = header["seq_len"]
        n_samples = header["n_samples"]
        row_bytes = 8 * s
        row_struct = struct.Struct(f"<{s}I{s}i")

        def _rows() -> Iterator[Tuple[List[int], List[int]]]:
            with open(path, "rb") as f:
                f.seek(SHARD_HEADER_SIZE)
                for _ in range(n_samples):
                    raw = f.read(row_bytes)
                    if len(raw) != row_bytes:
                        raise ValueError("short shard row")
                    row = row_struct.unpack(raw)
                    ids, seg = list(row[:s]), list(row[s:])
                    validate_row(ids, seg, s)
                    yield ids, seg

        return header, _rows()

    def read_shard_row(self, path: str, sample_idx: int) -> Tuple[List[int], List[int]]:
        """Read one validated (token_ids, segments) row from a shard."""
        if type(sample_idx) is not int:
            raise TypeError("sample_idx must be an int")
        h = self.read_shard_header(path, use_cache=True)
        if not 0 <= sample_idx < h["n_samples"]:
            raise IndexError(sample_idx)
        s = h["seq_len"]
        with open(path, "rb") as f:
            f.seek(SHARD_HEADER_SIZE + sample_idx * 8 * s)
            raw = f.read(8 * s)
        if len(raw) != 8 * s:
            raise ValueError("short shard row")
        row = struct.unpack(f"<{s}I{s}i", raw)
        ids, seg = list(row[:s]), list(row[s:])
        validate_row(ids, seg, s)
        return ids, seg

    def read_shard_tokens(self, path: str, sample_idx: int) -> List[int]:
        """Read just token IDs for one sample."""
        return self.read_shard_row(path, sample_idx)[0]

    def get_stats(self) -> Dict:
        return dict(self.stats)

    def print_summary(self):
        s = self.stats
        print(f"\n{'='*60}\n BINARY SHARD WRITER SUMMARY\n{'='*60}")
        print(f"  Shard size          : {self.shard_size_bytes // (1024*1024)} MB")
        print(f"  Seq length          : {self.seq_len}")
        print(f"  Total shards        : {s['total_shards']:,}")
        print(f"  Total sequences     : {s['total_sequences']:,}")
        print(f"  Total tokens        : {s['total_tokens']:,}")
        print(f"  Total written       : {s['total_bytes'] // (1024*1024):,} MB")
        print("-" * 60)
        for lang, count in s.get("shards_by_language", {}).items():
            print(f"  {lang:<15s}: {count:>6,} shards")
        print("=" * 60)
