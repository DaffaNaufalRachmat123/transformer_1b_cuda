"""
Index Builder — per PLAN_02_DATA D.

Builds a global index mapping global_idx -> (shard_ordinal, offset_in_shard)
using little-endian uint32 pairs. Shard ordinals are global across languages
and follow the ordered `shard_table` stored in index.json.
"""

import hashlib
import json
import os
import struct
import tempfile
from datetime import datetime
from typing import Dict, List, Optional, Tuple


INDEX_ENTRY_FORMAT = "<II"
INDEX_ENTRY_STRUCT = struct.Struct(INDEX_ENTRY_FORMAT)
INDEX_ENTRY_SIZE = INDEX_ENTRY_STRUCT.size
FORMAT_VERSION = 3
_CORE_METADATA_KEYS = frozenset({
    "version",
    "format_version",
    "total_sequences",
    "total_tokens",
    "seq_len",
    "num_shards",
    "shard_paths",
    "shard_table",
    "shard_hashes",
    "languages",
    "config_hash",
    "created_at",
})


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class IndexBuilder:
    """Build global index for binary shard dataset."""

    def __init__(
        self,
        output_dir: str = "data/corpus_final",
        version_prefix: str = "pretrain_v3",
    ):
        self.output_dir = output_dir
        self.version_prefix = version_prefix
        self._config_hash = ""
        self._verified_shards: Dict[Tuple[str, int, int, int, int], str] = {}
        self._meta_cache: Dict[Tuple[str, int, int, int, int], Dict] = {}

    def build(
        self,
        shard_paths_by_language: Dict[str, List[str]],
        shard_writer,
        config: Optional[Dict] = None,
        extra_metadata: Optional[Dict] = None,
    ) -> Tuple[str, str]:
        """Build global index from sharded files.

        Returns (index_bin_path, index_json_path).
        """
        if not isinstance(shard_paths_by_language, dict) or not shard_paths_by_language:
            raise ValueError("empty shard path mapping")
        for lang, paths in shard_paths_by_language.items():
            if not isinstance(paths, list) or not paths:
                raise ValueError(f"empty shard list for language {lang}")

        all_shards = []
        seen = set()
        seq_lens = set()
        versions = set()
        for lang, paths in shard_paths_by_language.items():
            for path in paths:
                header = shard_writer.read_shard_header(path)
                if header["language"] != lang:
                    raise ValueError(
                        f"shard language mismatch: key={lang!r} header={header['language']!r}"
                    )
                key = (header["language"], header["shard_idx"])
                if key in seen:
                    raise ValueError(f"duplicate shard: {key}")
                seen.add(key)
                seq_lens.add(header["seq_len"])
                versions.add(header["version"])
                all_shards.append(header)

        if not all_shards:
            raise ValueError("no shards to index")
        if len(seq_lens) != 1:
            raise ValueError("mixed shard widths")
        if len(versions) != 1:
            raise ValueError("mixed shard versions")
        version = next(iter(versions))
        if version != FORMAT_VERSION:
            raise ValueError(f"unsupported shard version: {version}")

        # Deterministic ordering across languages and local shard numbers.
        all_shards.sort(key=lambda s: (s["language"], s["shard_idx"]))

        # Paths are stored relative to output_dir before publication (use realpath against symlink escape).
        output_real = os.path.realpath(self.output_dir)
        for shard in all_shards:
            actual_path = os.path.realpath(shard["path"])
            if os.path.commonpath([output_real, actual_path]) != output_real:
                raise ValueError(f"shard outside output_dir: {shard['path']}")
            rel = os.path.relpath(actual_path, output_real)
            if rel == os.pardir or rel.startswith(os.pardir + os.sep):
                raise ValueError(f"shard outside output_dir: {shard['path']}")
            shard["path"] = rel
            if not shard.get("sha256"):
                shard["sha256"] = _file_sha256(actual_path)

        os.makedirs(self.output_dir, exist_ok=True)
        index_path = os.path.join(self.output_dir, "index.bin")
        meta_path = os.path.join(self.output_dir, "index.json")
        tmp_index = None
        tmp_meta = None

        total_sequences = 0
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=".index.bin.", suffix=".tmp",
                dir=self.output_dir, delete=False
            ) as f:
                tmp_index = f.name
                for ordinal, shard in enumerate(all_shards):
                    for offset in range(shard["n_samples"]):
                        f.write(INDEX_ENTRY_STRUCT.pack(ordinal, offset))
                        total_sequences += 1
                f.flush()
                os.fsync(f.fileno())

            metadata = {
                "version": f"{self.version_prefix}_{datetime.now().strftime('%Y%m%d')}",
                "total_sequences": total_sequences,
                "total_tokens": total_sequences * all_shards[0]["seq_len"],
                "seq_len": all_shards[0]["seq_len"],
                "num_shards": len(all_shards),
                "shard_paths": {s["path"]: s for s in all_shards},
                "shard_table": [s["path"] for s in all_shards],
                "shard_hashes": {s["path"]: s["sha256"] for s in all_shards},
                "languages": sorted(set(s["language"] for s in all_shards)),
                "config_hash": self._compute_config_hash(config),
                "created_at": datetime.now().isoformat(),
            }
            if extra_metadata:
                if not isinstance(extra_metadata, dict):
                    raise TypeError("extra_metadata must be a dict or None")
                overlap = _CORE_METADATA_KEYS.intersection(extra_metadata)
                if overlap:
                    raise ValueError(
                        f"extra_metadata cannot override core keys: {sorted(overlap)}"
                    )
                metadata.update(extra_metadata)
            metadata["format_version"] = FORMAT_VERSION

            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", prefix=".index.json.", suffix=".tmp",
                dir=self.output_dir, delete=False
            ) as f:
                tmp_meta = f.name
                json.dump(metadata, f, indent=2, ensure_ascii=False)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_index, index_path)
            tmp_index = None
            os.replace(tmp_meta, meta_path)
            tmp_meta = None
        except Exception:
            for p in (tmp_index, tmp_meta):
                if p and os.path.exists(p):
                    os.remove(p)
            raise

        print(f"[index] Built index: {total_sequences:,} sequences across {len(all_shards)} shards")
        return index_path, meta_path

    def _load_meta(self, meta_path: str) -> Dict:
        real_path = os.path.realpath(meta_path)
        st = os.stat(real_path)
        cache_key = (real_path, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        cached = self._meta_cache.get(cache_key)
        if cached is not None:
            return cached
        with open(real_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            raise ValueError("invalid index metadata")
        if meta.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unsupported index format version: {meta.get('format_version')}")
        table = meta.get("shard_table")
        if not isinstance(table, list) or not table or any(not isinstance(p, str) for p in table):
            raise ValueError("invalid shard_table")
        total = meta.get("total_sequences")
        if type(total) is not int or total <= 0:
            raise ValueError("invalid total_sequences")
        shard_paths = meta.get("shard_paths")
        if shard_paths is not None and not isinstance(shard_paths, dict):
            raise ValueError("invalid shard_paths")
        shard_hashes = meta.get("shard_hashes")
        if shard_hashes is not None and not isinstance(shard_hashes, dict):
            raise ValueError("invalid shard_hashes")
        self._meta_cache[cache_key] = meta
        return meta

    def _resolve_meta_path(self, index_bin_path: str) -> str:
        return os.path.join(os.path.dirname(os.path.realpath(index_bin_path)), "index.json")

    def _verify_shard(self, base_dir: str, rel: str, meta: Dict) -> str:
        if not isinstance(rel, str) or not rel or os.path.isabs(rel):
            raise ValueError(f"invalid relative shard path: {rel!r}")
        base_real = os.path.realpath(base_dir)
        joined = os.path.join(base_real, rel)
        path = os.path.realpath(joined)
        if os.path.commonpath([base_real, path]) != base_real:
            raise ValueError(f"shard path escapes index directory: {rel!r}")
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        sp_map = meta.get("shard_paths")
        sh_map = meta.get("shard_hashes")
        if sp_map is not None and not isinstance(sp_map, dict):
            raise ValueError("invalid shard_paths metadata")
        if sh_map is not None and not isinstance(sh_map, dict):
            raise ValueError("invalid shard_hashes metadata")
        expected_p = None
        if isinstance(sp_map, dict):
            header = sp_map.get(rel)
            if isinstance(header, dict):
                expected_p = header.get("sha256")
        expected_h = sh_map.get(rel) if isinstance(sh_map, dict) else None
        if expected_p and expected_h and expected_p != expected_h:
            raise ValueError(f"conflicting shard hashes for {rel} in index metadata")
        expected = expected_p or expected_h
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"missing shard hash for {rel}")
        st = os.stat(path)
        cache_key = (path, st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
        cached = self._verified_shards.get(cache_key)
        if cached == expected:
            return path
        actual = _file_sha256(path)
        if actual != expected:
            raise ValueError(f"shard hash mismatch for {rel}")
        self._verified_shards[cache_key] = expected
        return path

    def _shard_sample_limits(self, meta: Dict) -> List[Optional[int]]:
        shard_paths = meta.get("shard_paths")
        if not isinstance(shard_paths, dict):
            shard_paths = {}
        limits: List[Optional[int]] = []
        for rel in meta["shard_table"]:
            header = shard_paths.get(rel)
            if isinstance(header, dict) and type(header.get("n_samples")) is int:
                limits.append(header["n_samples"])
            else:
                limits.append(None)
        return limits

    def verify_index(
        self,
        index_bin_path: Optional[str] = None,
        index_meta_path: Optional[str] = None,
    ) -> Dict:
        """Verify index.json, every shard hash, and every index.bin entry in O(N)."""
        bin_path = index_bin_path or os.path.join(self.output_dir, "index.bin")
        meta_path = index_meta_path or self._resolve_meta_path(bin_path)
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(meta_path)
        meta = self._load_meta(meta_path)
        total = meta["total_sequences"]
        table = meta["shard_table"]
        base_dir = os.path.dirname(os.path.abspath(meta_path))

        for rel in table:
            self._verify_shard(base_dir, rel, meta)

        expected_size = total * INDEX_ENTRY_SIZE
        actual_size = os.path.getsize(bin_path)
        if actual_size < expected_size:
            raise ValueError("short index file")
        if actual_size != expected_size:
            raise ValueError("index file size mismatch")

        limits = self._shard_sample_limits(meta)
        with open(bin_path, "rb") as f:
            for _ in range(total):
                raw = f.read(INDEX_ENTRY_SIZE)
                if len(raw) != INDEX_ENTRY_SIZE:
                    raise ValueError("short index entry")
                ordinal, offset = INDEX_ENTRY_STRUCT.unpack(raw)
                if ordinal >= len(table):
                    raise ValueError("ordinal outside shard table")
                limit = limits[ordinal]
                if limit is not None and offset >= limit:
                    raise ValueError("offset outside shard sample count")
        return meta

    def distributed_assignment(
        self,
        index_meta_path: str,
        world_size: int,
        rank: int,
        seed: int = 42,
    ) -> List[int]:
        """Return global indices assigned to rank by global shard ordinal."""
        if type(world_size) is not int or world_size <= 0:
            raise ValueError("world_size must be positive")
        if type(rank) is not int or not 0 <= rank < world_size:
            raise ValueError("rank out of range")
        meta = self._load_meta(index_meta_path)
        total = meta["total_sequences"]
        table = meta["shard_table"]
        limits = self._shard_sample_limits(meta)
        base_dir = os.path.dirname(os.path.realpath(index_meta_path))
        for ordinal, rel in enumerate(table):
            if ordinal % world_size == rank:
                self._verify_shard(base_dir, rel, meta)
        index_bin_path = os.path.join(base_dir, "index.bin")
        expected_size = total * INDEX_ENTRY_SIZE
        actual_size = os.path.getsize(index_bin_path)
        if actual_size < expected_size:
            raise ValueError("short index file")
        if actual_size != expected_size:
            raise ValueError("index file size mismatch")

        assigned = []
        with open(index_bin_path, "rb") as f:
            for global_idx in range(total):
                raw = f.read(INDEX_ENTRY_SIZE)
                if len(raw) != INDEX_ENTRY_SIZE:
                    raise ValueError("short index entry")
                ordinal, offset = INDEX_ENTRY_STRUCT.unpack(raw)
                if ordinal >= len(table):
                    raise ValueError("ordinal outside shard table")
                limit = limits[ordinal]
                if limit is not None and offset >= limit:
                    raise ValueError("offset outside shard sample count")
                if ordinal % world_size == rank:
                    assigned.append(global_idx)
        return assigned

    def lookup(self, global_idx: int, index_bin_path: Optional[str] = None) -> Tuple[int, int]:
        """Look up (shard_ordinal, offset) for a global index."""
        if type(global_idx) is not int or global_idx < 0:
            raise IndexError(global_idx)
        path = index_bin_path or os.path.join(self.output_dir, "index.bin")
        meta_path = self._resolve_meta_path(path)
        if not os.path.isfile(meta_path):
            raise FileNotFoundError(meta_path)
        meta = self._load_meta(meta_path)
        total = meta["total_sequences"]
        if global_idx >= total:
            raise IndexError(global_idx)
        expected_size = total * INDEX_ENTRY_SIZE
        actual_size = os.path.getsize(path)
        if actual_size < expected_size:
            raise ValueError("short index file")
        if actual_size != expected_size:
            raise ValueError("index file size mismatch")

        with open(path, "rb") as f:
            f.seek(global_idx * INDEX_ENTRY_SIZE)
            raw = f.read(INDEX_ENTRY_SIZE)
        if len(raw) != INDEX_ENTRY_SIZE:
            raise ValueError("short index entry")
        ordinal, offset = INDEX_ENTRY_STRUCT.unpack(raw)
        table = meta["shard_table"]
        if ordinal >= len(table):
            raise ValueError("ordinal outside shard table")
        rel = table[ordinal]
        base_dir = os.path.dirname(os.path.realpath(meta_path))
        self._verify_shard(base_dir, rel, meta)
        header = meta.get("shard_paths", {}).get(rel)
        if isinstance(header, dict) and "n_samples" in header:
            if offset >= int(header["n_samples"]):
                raise ValueError("offset outside shard sample count")
        return ordinal, offset

    def _compute_config_hash(self, config: Optional[Dict]) -> str:
        """Compute a hash of the pipeline config for reproducibility."""
        if config is None:
            return "no_config"
        config_str = json.dumps(config, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(config_str.encode()).hexdigest()[:16]
