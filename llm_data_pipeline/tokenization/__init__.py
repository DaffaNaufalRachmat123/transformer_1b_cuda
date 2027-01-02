"""Tokenization & sequence packing per DATA_PIPELINE_PLAN A.13.

Sub-modules:
  encoder          — BPE encode documents using trained tokenizer
  sequence_packer  — Next-fit-decreasing bin packing for framed v10 documents
"""

from .encoder import RAW_TOKEN_ARRAY_FORMAT, TokenizationEncoder
from .sequence_packer import RAW_PACKED_ARRAY_FORMAT, RAW_V3_ARRAY_FORMAT, SequencePacker

__all__ = [
    "RAW_TOKEN_ARRAY_FORMAT",
    "RAW_PACKED_ARRAY_FORMAT",
    "RAW_V3_ARRAY_FORMAT",
    "TokenizationEncoder",
    "SequencePacker",
]
