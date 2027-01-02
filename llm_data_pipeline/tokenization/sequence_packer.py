"""
Sequence Packer — per PLAN_02_DATA B.

Packs complete BOS/EOS-framed v10 documents using next-fit decreasing.
Each row is fixed width S with exact little-endian uint32 token IDs and
int32 segment IDs. Only padding uses segment -2; document segments are
non-negative and contiguous from 0 within each row.
"""

import struct
from typing import Dict, List, Optional, Tuple


RAW_V3_ARRAY_FORMAT = "raw_uint32_le_v3"
RAW_PACKED_ARRAY_FORMAT = "raw_uint32_int32_le_v3"


class SequencePacker:
    """Pack framed token sequences into fixed-length training blocks."""

    def __init__(
        self,
        seq_len: int = 256,
        bos_id: int = 0,
        eos_id: int = 4,
        pad_id: int = 15,
        packing_algorithm: str = "next_fit_decreasing",
        document_boundary_marker: bool = False,
        generate_attention_mask: bool = True,
        efficiency_target: float = 0.995,
    ):
        self.seq_len = seq_len
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.pad_id = pad_id
        self.algorithm = packing_algorithm
        self.doc_boundary_marker = document_boundary_marker
        self.generate_attn_mask = generate_attention_mask
        self.efficiency_target = efficiency_target

        self.stats = {
            "total_documents_packed": 0,
            "total_tokens": 0,
            "tokens_used": 0,
            "tokens_wasted": 0,
            "sequences_produced": 0,
            "documents_truncated": 0,
        }

    def pack(self, documents: List[Dict], token_ids_field: str = "token_ids",
             return_attention_mask: bool = True) -> Tuple[List[List[int]], Optional[List[List[int]]]]:
        """Pack complete framed documents into fixed-length sequences."""
        if (
            type(self.seq_len) is not int
            or self.seq_len < 3
            or type(self.bos_id) is not int
            or type(self.eos_id) is not int
            or type(self.pad_id) is not int
            or not isinstance(self.doc_boundary_marker, bool)
            or self.doc_boundary_marker
            or self.algorithm != "next_fit_decreasing"
            or (self.bos_id, self.eos_id, self.pad_id) != (0, 4, 15)
        ):
            raise ValueError("expected framed next-fit input")

        rows: List[List[int]] = []
        segments: Optional[List[List[int]]] = (
            [] if return_attention_mask and self.generate_attn_mask else None
        )
        items: List[List[int]] = []
        for doc in documents:
            ids = doc[token_ids_field]
            if not isinstance(ids, list) or not 3 <= len(ids) <= self.seq_len:
                raise ValueError(f"invalid length for {doc.get('doc_id')}")
            if (
                type(ids[0]) is not int
                or type(ids[-1]) is not int
                or ids[0] != self.bos_id
                or ids[-1] != self.eos_id
                or any(type(i) is not int or not 16 <= i < 98304 for i in ids[1:-1])
            ):
                raise ValueError("invalid document frame or payload")
            items.append(ids)

        input_tokens = sum(len(ids) for ids in items)
        used_before = self.stats["tokens_used"]
        wasted_before = self.stats["tokens_wasted"]

        seq: List[int] = []
        mask: List[int] = []
        seg = 0
        for ids in sorted(items, key=len, reverse=True):
            if len(seq) + len(ids) > self.seq_len:
                self._finalize_sequence(seq, mask, rows, segments)
                seq, mask, seg = [], [], 0
            seq.extend(ids)
            mask.extend([seg] * len(ids))
            seg += 1
            self.stats["total_documents_packed"] += 1
            self.stats["total_tokens"] += len(ids)
        if seq:
            self._finalize_sequence(seq, mask, rows, segments)

        used_delta = self.stats["tokens_used"] - used_before
        wasted_delta = self.stats["tokens_wasted"] - wasted_before
        if used_delta != input_tokens:
            raise ValueError("packing counter mismatch: used tokens")
        if wasted_delta < 0:
            raise ValueError("packing counter mismatch: negative waste")
        if used_delta + wasted_delta != len(rows) * self.seq_len:
            raise ValueError("packing counter mismatch: row width")
        return rows, segments

    def _finalize_sequence(self, seq: List[int], mask: Optional[List[int]],
                           sequences: List[List[int]], masks: Optional[List[List[int]]]):
        """Pad and finalize a sequence."""
        if not 0 < len(seq) <= self.seq_len or mask is None or len(mask) != len(seq):
            raise ValueError("invalid row")
        pad_len = self.seq_len - len(seq)
        seq.extend([self.pad_id] * pad_len)
        sequences.append(seq)
        self.stats["sequences_produced"] += 1
        self.stats["tokens_used"] += len(seq) - pad_len
        self.stats["tokens_wasted"] += pad_len

        if masks is not None:
            mask.extend([-2] * pad_len)
            masks.append(mask)

    def pack_to_binary(self, documents: List[Dict],
                       token_ids_field: str = "token_ids") -> Tuple[bytes, Optional[bytes]]:
        """Pack documents into raw little-endian arrays (v3-only, no shard headers)."""
        sequences, masks = self.pack(documents, token_ids_field, return_attention_mask=True)

        tokens_binary = b"".join(
            struct.pack(f"<{len(seq)}I", *seq) for seq in sequences
        )

        mask_binary = None
        if masks:
            mask_binary = b"".join(
                struct.pack(f"<{len(m)}i", *m) for m in masks
            )

        return tokens_binary, mask_binary

    def get_efficiency(self) -> float:
        """Return current packing efficiency (0-1)."""
        total = self.stats["tokens_used"] + self.stats["tokens_wasted"]
        if total == 0:
            return 0.0
        return self.stats["tokens_used"] / total

    def get_stats(self) -> Dict:
        s = dict(self.stats)
        s["packing_efficiency"] = self.get_efficiency()
        return s

    def print_summary(self):
        s = self.get_stats()
        print(f"\n{'='*60}\n SEQUENCE PACKING SUMMARY\n{'='*60}")
        print(f"  Seq length          : {self.seq_len}")
        print(f"  Algorithm           : {self.algorithm}")
        print(f"  Documents packed    : {s['total_documents_packed']:,}")
        print(f"  Total tokens        : {s['total_tokens']:,}")
        print(f"  Sequences produced  : {s['sequences_produced']:,}")
        print(f"  Tokens used         : {s['tokens_used']:,}")
        print(f"  Tokens wasted       : {s['tokens_wasted']:,}")
        print(f"  Packing efficiency  : {s['packing_efficiency']:.4f} ({100*s['packing_efficiency']:.2f}%)")
        print(f"  Target              : > {self.efficiency_target:.4f}")
        print("=" * 60)
