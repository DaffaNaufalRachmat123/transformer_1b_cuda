"""
Tokenization Encoder — per PLAN_02_DATA A.

Byte-level v10 BPE encoder backed by the exact Python reference
(scripts/bpe_reference.py). It emits BOS 0 / EOS 4, PAD 15, rejects
truncation and reserved control IDs in ordinary plain text, and records
the pinned tokenizer asset hashes.
"""

import hashlib
import struct
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from scripts.bpe_reference import BPEReference


VOCAB_SIZE = 98304
BOS_ID, EOS_ID, PAD_ID = 0, 4, 15

APPROVED_ASSET_SHA256 = {
    "vocab_sha256": "38642a8f472ba7950d99e948e1ae8adb695327a1e9f2cfa90753d794e276b1d5",
    "merges_sha256": "d2464d021f0c6a9c001106819743ef7f037f582c68a3bf3761598e0dfca4e217",
    "bpe_sha256": "65cffc6e0e0e5d385a3e4edd10614c6c5f26459c94dfc7fd80490d10c05998c3",
}


RAW_TOKEN_ARRAY_FORMAT = "raw_uint32_le_v3"


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def tokenizer_asset_hashes(
    vocab_dir: str = "vocab_10",
    bpe_path: Optional[str] = None,
) -> Dict[str, str]:
    """Compute the SHA-256 identity of the v10 text assets and native binary."""
    base = Path(vocab_dir).resolve()
    vp = base / "vocab.txt"
    mp = base / "merges.txt"
    if bpe_path is not None:
        if not isinstance(bpe_path, str) or not bpe_path.strip():
            raise ValueError(f"invalid bpe_path: {bpe_path!r}")
        bp = Path(bpe_path).resolve()
    else:
        bp = Path(__file__).resolve().parents[2] / "bpe_v10.bin"
    for asset in (vp, mp, bp):
        if not asset.is_file():
            raise FileNotFoundError(f"Tokenizer asset not found: {asset}")
    return {
        "vocab_sha256": _file_sha256(vp),
        "merges_sha256": _file_sha256(mp),
        "bpe_sha256": _file_sha256(bp),
    }


class TokenizationEncoder:
    """Encode text into v10 BPE token IDs with enforced framing."""

    def __init__(
        self,
        vocab_path: str = "vocab_10/vocab.txt",
        merges_path: str = "vocab_10/merges.txt",
        bos_token: str = "<|endoftext|>",
        eos_token: str = "<|end|>",
        pad_token: str = "<|pad|>",
        bos_id: int = 0,
        eos_id: int = 4,
        pad_id: int = 15,
        max_seq_len: int = 2048,
        bpe_path: Optional[str] = None,
    ):
        self.vocab_path = vocab_path
        self.merges_path = merges_path
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.max_seq_len = max_seq_len
        self.bpe_path = bpe_path

        self.vocab: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self.merges: Dict[Tuple[int, int], int] = {}
        self.vocab_size = 0
        self.ref = None
        self.asset_hashes: Dict[str, str] = {}

        self.stats = {
            "total_documents": 0,
            "total_tokens": 0,
            "truncated": 0,
            "empty": 0,
        }

    def load_vocab(self):
        """Load and validate the pinned vocab_10 tokenizer assets."""
        vp = Path(self.vocab_path).resolve()
        mp = Path(self.merges_path).resolve()
        if vp.name != "vocab.txt" or mp != vp.with_name("merges.txt"):
            raise ValueError("expected a matching vocab.txt and merges.txt")
        if not vp.is_file():
            raise FileNotFoundError(f"Vocab not found: {vp}")
        if not mp.is_file():
            raise FileNotFoundError(f"Merges not found: {mp}")

        ref = BPEReference(vp.parent)
        if (
            type(self.bos_id) is not int
            or type(self.eos_id) is not int
            or type(self.pad_id) is not int
            or type(self.max_seq_len) is not int
            or self.max_seq_len < 3
        ):
            raise ValueError("v10 special-token IDs and max_seq_len must be strict ints")
        names = (self.bos_token, self.eos_token, self.pad_token)
        ids = tuple(ref.tok2id[n] for n in names)
        if len(ref.tokens) != VOCAB_SIZE or ids != (0, 4, 15) or ids != (
            self.bos_id, self.eos_id, self.pad_id
        ):
            raise ValueError("v10 special-token contract mismatch")

        self.asset_hashes = tokenizer_asset_hashes(str(vp.parent), self.bpe_path)
        if self.asset_hashes != APPROVED_ASSET_SHA256:
            raise ValueError(
                f"tokenizer asset hash mismatch: {self.asset_hashes} != {APPROVED_ASSET_SHA256}"
            )

        self.ref, self.vocab, self.vocab_size = ref, ref.tok2id, len(ref.tokens)
        self.id_to_token = dict(enumerate(ref.tokens))
        self.merges = ref.merges
        print(
            f"[tokenization] Loaded v10: {self.vocab_size:,} tokens, "
            f"{len(self.merges):,} merges"
        )

    def encode(self, text: str, add_bos: bool = True, add_eos: bool = True,
               max_len: Optional[int] = None) -> List[int]:
        """Encode one non-empty plain-text document without truncation."""
        if self.ref is None:
            raise RuntimeError("tokenizer not loaded; call load_vocab() first")
        if not isinstance(text, str) or not text.strip():
            self.stats["empty"] += 1
            raise ValueError("empty document")
        body = self.ref.encode(text, False, False)
        if not body or any(i < 16 or i >= self.vocab_size for i in body):
            raise ValueError("reserved token in plain text")
        ids = ([self.bos_id] if add_bos else []) + body + (
            [self.eos_id] if add_eos else []
        )
        limit = self.max_seq_len if max_len is None else max_len
        if len(ids) > limit:
            raise ValueError(f"document needs {len(ids)} slots, limit {limit}")
        self.stats["total_documents"] += 1
        self.stats["total_tokens"] += len(ids)
        return ids

    def encode_documents(self, documents: List[Dict], text_field: str = "text",
                         add_bos: bool = True, add_eos: bool = True) -> List[Dict]:
        """Encode a batch of documents, adding token_ids field."""
        results = []
        for doc in documents:
            try:
                text = doc.get(text_field, "")
                token_ids = self.encode(text, add_bos=add_bos, add_eos=add_eos)
            except Exception as exc:
                raise ValueError(f"doc={doc.get('doc_id')}: {exc}") from exc
            doc_out = dict(doc)
            doc_out["token_ids"] = token_ids
            doc_out["token_count"] = len(token_ids)
            results.append(doc_out)
        return results

    def encode_to_binary(self, documents: List[Dict], text_field: str = "text") -> List[bytes]:
        """Encode documents to raw little-endian uint32 token arrays (v3-only)."""
        results = []
        for doc in documents:
            try:
                text = doc.get(text_field, "")
                ids = self.encode(text)
            except Exception as exc:
                raise ValueError(f"doc={doc.get('doc_id')}: {exc}") from exc
            binary = struct.pack(f"<{len(ids)}I", *ids)
            results.append(binary)
        return results

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        """Decode token IDs back to text using the reference implementation."""
        if self.ref is None:
            raise RuntimeError("tokenizer not loaded; call load_vocab() first")
        return self.ref.decode(ids, skip_special=skip_special)

    def get_stats(self) -> Dict:
        s = dict(self.stats)
        total_docs = max(s["total_documents"], 1)
        s["avg_tokens_per_doc"] = s["total_tokens"] / total_docs
        return s

    def print_summary(self):
        s = self.get_stats()
        print(f"\n{'='*60}\n TOKENIZATION SUMMARY\n{'='*60}")
        print(f"  Vocab size          : {self.vocab_size:,}")
        print(f"  Documents encoded   : {s['total_documents']:,}")
        print(f"  Total tokens        : {s['total_tokens']:,}")
        print(f"  Avg tokens/doc      : {s.get('avg_tokens_per_doc', 0):.1f}")
        print(f"  Truncated           : {s['truncated']:,}")
        print(f"  Empty documents     : {s['empty']:,}")
        print("=" * 60)
