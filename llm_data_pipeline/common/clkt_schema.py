#!/usr/bin/env python3
"""clkt_schema.py — Canonical data contract for Cross-Lingual Knowledge Transfer (P0.01 / P0.06).

Freezes:
  - Stable, language-independent `fact_id` (NFC Unicode + SHA-256, never Python hash()).
  - `FactKey`, `RecordMeta`, `Exposure`, and `TokenCounters`.
  - Canonical 6-language registry, tag registry (preserving vocab_10 IDs 0..15; [ZH]/[AR] as text).
  - Exact token counter definitions (`slot_tokens`, `exposure_tokens`, `loss_tokens`).
  - Deterministic run-config fingerprinting for preflight and launchers.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

SCHEMA_VERSION = "clkt.v1"

LANGS: tuple[str, ...] = ("en", "ja", "id", "ko", "zh", "ar")
LANG_SET = frozenset(LANGS)
EXTRA_LANGS = frozenset(("code", "multi", "unknown"))
ALL_VALID_LANGS = LANG_SET | EXTRA_LANGS

# 30 directed cross-lingual pairs (a -> b, a != b)
ALL_30_DIRECTIONS: tuple[tuple[str, str], ...] = tuple(
    (a, b) for a in LANGS for b in LANGS if a != b
)
NON_EN_20_DIRECTIONS: tuple[tuple[str, str], ...] = tuple(
    (a, b) for a, b in ALL_30_DIRECTIONS if a != "en" and b != "en"
)

# vocab_10/vocab.txt exact IDs 0..15 (NEVER allocate ID 16/17 as new special tokens)
VOCAB10_SPECIALS: tuple[str, ...] = (
    "<|endoftext|>", "<|system|>", "<|user|>", "<|assistant|>", "<|end|>",
    "<|code|>", "<|/code|>", "<|translate|>", "<|summary|>",
    "<|think|>", "<|/think|>", "<|lang_id|>", "<|lang_en|>",
    "<|lang_ja|>", "<|lang_ko|>", "<|pad|>",
)
BOS_ID = 0
END_ID = 4
TRANSLATE_ID = 7
PAD_ID = 15

# Canonical language tags used across builders & scrubbers:
# ID/EN/JA/KO are single special tokens (11..14); ZH/AR are text markers (multi-token in vocab_10).
CANONICAL_LANG_TAGS: dict[str, str] = {
    "id": "<|lang_id|>",
    "en": "<|lang_en|>",
    "ja": "<|lang_ja|>",
    "ko": "<|lang_ko|>",
    "zh": "[ZH]",
    "ar": "[AR]",
}
TAG_TO_LANG: dict[str, str] = {v: k for k, v in CANONICAL_LANG_TAGS.items()}
# Legacy / alias tag forms recognized during normalization (never emitted as new IDs)
LEGACY_TAG_ALIASES: dict[str, str] = {
    "<|lang_zh|>": "zh",
    "<|lang_ar|>": "ar",
    "[EN]": "en",
    "[JA]": "ja",
    "[ID]": "id",
    "[KO]": "ko",
    "[ZH]": "zh",
    "[AR]": "ar",
}

DOC_SEP = "<|endoftext|>"
TRANSLATE_TAG = "<|translate|>"

VALID_TASKS = frozenset((
    "monolingual",
    "source_only",
    "parallel",
    "comparable",
    "anchor",
    "interleaved",
    "qa",
    "code_switch",
))
DIRECTED_TASKS = frozenset(("parallel", "comparable", "anchor", "qa"))
VALID_SPLITS = frozenset(("train", "dev", "test", "unseen", "holdout", "val"))
VALID_LABEL_ORIGINS = frozenset(("explicit", "inferred", "unknown"))

# Mapping from the 10 masterplan domain groups to the 4 5D budget buckets
BUDGET_GROUPS: tuple[str, ...] = ("general", "knowledge", "code", "alignment")
MASTERPLAN_TO_BUDGET_GROUP: dict[str, str] = {
    "general": "general",
    "web": "general",
    "news": "general",
    "books": "general",
    "wiki": "knowledge",
    "math": "knowledge",
    "science": "knowledge",
    "natural_science": "knowledge",
    "applied_science": "knowledge",
    "humanities": "knowledge",
    "social_science": "knowledge",
    "interdisciplinary": "knowledge",
    "cybersec": "knowledge",
    "defensive_security": "knowledge",
    "fiction": "knowledge",
    "knowledge": "knowledge",
    "code": "code",
    "alignment": "alignment",
    "mixed": "alignment",
    "parallel": "alignment",
    "comparable": "alignment",
    "anchor": "alignment",
    "interleaved": "alignment",
    "qa": "alignment",
    "code_switch": "alignment",
}

CONTEXT_BUCKETS: tuple[tuple[str, int], ...] = (
    ("4k", 4096),
    ("8k", 8192),
    ("16k", 16384),
    ("32k", 32768),
    ("64k", 65536),
    ("128k", 131072),
)

# Shared P0.03 / P0.04 tokenizer parity fixtures
CLKT_TOKENIZER_FIXTURES: list[dict[str, str]] = [
    {"name": "tag_en", "text": "<|lang_en|>Hello world."},
    {"name": "tag_ja", "text": "<|lang_ja|>東京は日本の首都です。"},
    {"name": "tag_id", "text": "<|lang_id|>Jakarta adalah ibu kota Indonesia."},
    {"name": "tag_ko", "text": "<|lang_ko|>서울은 대한민국의 수도입니다."},
    {"name": "tag_zh", "text": "[ZH]北京是中国的首都。"},
    {"name": "tag_ar", "text": "[AR]القاهرة عاصمة مصر."},
    {"name": "translate_en_ja", "text": "<|lang_en|>Water boils at 100 C.<|translate|><|lang_ja|>水は100度で沸騰します。"},
    {"name": "translate_zh_ar", "text": "[ZH]光速约为每秒三十万公里。<|translate|>[AR]تبلغ سرعة الضوء نحو ثلاثمائة ألف كيلومتر في الثانية."},
    {"name": "translate_ko_id", "text": "<|lang_ko|>지구는 태양 주위를 공전합니다.<|translate|><|lang_id|>Bumi mengorbit matahari."},
    {"name": "sentinels", "text": "<|system|>sys<|user|>hi<|assistant|>ok<|end|>"},
    {"name": "pad_marker", "text": "<|pad|>"},
    {"name": "whitespace_blank", "text": "  leading and  \n\n  trailing spaces  "},
    {"name": "multibyte_mix", "text": "Neral-47 / ネラル47 / 네랄47 / 涅拉尔47 / نيرال-47 — 2143年"},
]

TW_ENV_KEYS: tuple[str, ...] = (
    "TW_W_EN", "TW_W_JA", "TW_W_ID", "TW_W_KO", "TW_W_ZH", "TW_W_AR",
    "TW_W_CODE", "TW_W_MATH", "TW_W_MIXED",
)

_WS_RE = re.compile(r"\s+")
_LANG_SYNONYMS: dict[str, str] = {
    "en": "en", "eng": "en", "english": "en",
    "ja": "ja", "jp": "ja", "jpn": "ja", "japanese": "ja",
    "id": "id", "ind": "id", "indonesian": "id",
    "ko": "ko", "kr": "ko", "kor": "ko", "korean": "ko",
    "zh": "zh", "cn": "zh", "zho": "zh", "chi": "zh", "chinese": "zh",
    "ar": "ar", "ara": "ar", "arabic": "ar",
    "code": "code", "multi": "multi", "mixed": "multi", "unknown": "unknown", "": "unknown",
}


def normalize_text_nfc(text: str) -> str:
    """Unicode NFC normalization + trimmed single spaces (preserves non-Latin scripts)."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    return _WS_RE.sub(" ", s).strip()


def normalize_key_part(text: str) -> str:
    """Stable casefolded NFC key normalization for language-independent hashing."""
    return normalize_text_nfc(text).casefold()


def normalize_lang(lang: Optional[str]) -> str:
    if lang is None:
        return "unknown"
    raw = normalize_text_nfc(lang).casefold()
    if raw in _LANG_SYNONYMS:
        return _LANG_SYNONYMS[raw]
    # Handle tags like <|lang_en|> or [ZH]
    for k, v in TAG_TO_LANG.items():
        if raw == k.casefold():
            return v
    for k, v in LEGACY_TAG_ALIASES.items():
        if raw == k.casefold():
            return v
    return "unknown"


def canonical_json_bytes(obj: Any) -> bytes:
    """Deterministic UTF-8 JSON serialization for cryptographic hashing."""
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def stable_sha256(obj: Any) -> str:
    if isinstance(obj, bytes):
        data = obj
    elif isinstance(obj, str):
        data = unicodedata.normalize("NFC", obj).encode("utf-8")
    else:
        data = canonical_json_bytes(obj)
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path, chunk_size: int = 1 << 20) -> Optional[str]:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            b = fh.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def length_bucket(token_count: int) -> str:
    if token_count <= 0:
        return "unknown"
    for name, limit in CONTEXT_BUCKETS:
        if token_count <= limit:
            return name
    return ">128k"


def map_domain_to_budget(domain: str) -> str:
    d = normalize_key_part(domain)
    return MASTERPLAN_TO_BUDGET_GROUP.get(d, "general")


@dataclass(frozen=True)
class FactKey:
    """Language-independent canonical fact identifier (entity + property + value + qualifier).

    Aliases of the same entity must map to the same canonical `entity` (e.g., QID or canonical
    entity ID) before building `FactKey`. Different qualifiers (e.g., years 2020 vs 2024) produce
    distinct `fact_id` values.
    """
    entity: str
    prop: str
    value: str
    qualifier: str = ""

    def canonical_tuple(self) -> tuple[str, str, str, str]:
        return (
            normalize_key_part(self.entity),
            normalize_key_part(self.prop),
            normalize_key_part(self.value),
            normalize_key_part(self.qualifier),
        )

    def fact_id(self) -> str:
        ent, prop, val, qual = self.canonical_tuple()
        payload = {"entity": ent, "prop": prop, "value": val, "qualifier": qual}
        return "fact:" + stable_sha256(payload)[:20]

    @classmethod
    def from_aliases(
        cls,
        entity_or_alias: str,
        prop: str,
        value: str,
        qualifier: str = "",
        alias_map: Optional[dict[str, str]] = None,
    ) -> "FactKey":
        ent = normalize_key_part(entity_or_alias)
        if alias_map:
            norm_map = {normalize_key_part(k): normalize_key_part(v) for k, v in alias_map.items()}
            ent = norm_map.get(ent, ent)
        return cls(entity=ent, prop=prop, value=value, qualifier=qualifier)


def make_group_id(source_kind: str, canonical_id: str) -> str:
    return f"{normalize_key_part(source_kind)}:{normalize_text_nfc(canonical_id)}"


def make_record_id(
    group_id: str,
    task: str,
    src_lang: str,
    tgt_lang: Optional[str],
    content_hash: str,
    variant: str = "",
) -> str:
    payload = {
        "group_id": normalize_text_nfc(group_id),
        "task": normalize_key_part(task),
        "src_lang": normalize_lang(src_lang),
        "tgt_lang": normalize_lang(tgt_lang) if tgt_lang else "",
        "content_hash": content_hash,
        "variant": variant,
    }
    return "rec:" + stable_sha256(payload)[:20]


@dataclass
class RecordMeta:
    """Canonical metadata for a single rendered CLKT/pretraining record."""
    record_id: str
    group_id: str
    source_id: str
    license: str
    domain: str
    task: str
    split: str
    src_lang: str
    tgt_lang: Optional[str] = None
    fact_id: Optional[str] = None
    quality: float = 1.0
    token_count: int = 0
    content_hash: str = ""
    tokenizer_version: str = "vocab_10"
    label_origin: str = "explicit"
    suite: str = ""
    languages: list[str] = field(default_factory=list)
    byte_offset: int = 0
    byte_length: int = 0
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Exposure:
    """Single audited exposure event (P0.01 / P0.06)."""
    record_id: str
    group_id: str
    src_lang: str
    domain: str
    task: str
    split: str
    phase: int = 0
    tgt_lang: Optional[str] = None
    fact_id: Optional[str] = None
    slot_tokens: int = 0
    exposure_tokens: int = 0
    loss_tokens: int = 0
    pair_complete: bool = True
    exposure_count: int = 1
    checksum: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TokenCounters:
    """Frozen token accounting units (P0.06).

    - `slot_tokens`: computational capacity (microbatch * B * S * world), includes PAD.
    - `exposure_tokens`: non-PAD input token IDs including markers (5D budget unit).
    - `loss_tokens`: valid next-token prediction targets passing loss mask.
    """
    slot_tokens: int
    exposure_tokens: int
    loss_tokens: int


def count_sequence_tokens(
    ids: Iterable[int],
    pad_id: int = PAD_ID,
    eos_id: int = END_ID,
    bos_id: int = BOS_ID,
) -> TokenCounters:
    """Compute exact (slot_tokens, exposure_tokens, loss_tokens) for a packed token sequence.

    Matches train_cuda.cu next-token mask contract:
      - slot_tokens     = len(seq)
      - exposure_tokens = count(tok != pad_id)
      - loss_tokens     = count of positions i in [0, len-1) where
                          seq[i] != pad_id and seq[i+1] != pad_id
                          and seq[i] != eos_id and seq[i+1] != bos_id
    Fixture check (P0.06): [BOS, A, END, PAD] -> slot=4, exposure=3, loss=2.
    """
    seq = list(ids)
    slot = len(seq)
    exposure = sum(1 for t in seq if t != pad_id)
    loss = 0
    for i in range(slot - 1):
        cur, nxt = seq[i], seq[i + 1]
        if cur == pad_id or nxt == pad_id:
            continue
        if cur == eos_id:
            continue
        if nxt == bos_id:
            continue
        loss += 1
    return TokenCounters(slot_tokens=slot, exposure_tokens=exposure, loss_tokens=loss)


def validate_record(rec: RecordMeta | dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate RecordMeta or dict against frozen CLKT v1 contract."""
    d = rec.to_dict() if isinstance(rec, RecordMeta) else dict(rec)
    errs: list[str] = []

    for req in ("record_id", "group_id", "source_id", "domain", "task", "split", "src_lang", "tokenizer_version"):
        if not str(d.get(req, "")).strip():
            errs.append(f"missing_required:{req}")

    src_lang = normalize_lang(d.get("src_lang"))
    if src_lang not in ALL_VALID_LANGS:
        errs.append(f"invalid_src_lang:{d.get('src_lang')}")

    tgt_raw = d.get("tgt_lang")
    tgt_lang = normalize_lang(tgt_raw) if tgt_raw not in (None, "") else None
    if tgt_lang is not None and tgt_lang not in ALL_VALID_LANGS:
        errs.append(f"invalid_tgt_lang:{tgt_raw}")

    task = normalize_key_part(d.get("task", ""))
    if task not in VALID_TASKS:
        errs.append(f"invalid_task:{d.get('task')}")
    if task in DIRECTED_TASKS:
        if tgt_lang is None or tgt_lang == "unknown":
            errs.append(f"directed_task_missing_tgt_lang:{task}")
        elif src_lang == tgt_lang and src_lang in LANG_SET:
            errs.append(f"directed_task_same_lang:{src_lang}")

    split = normalize_key_part(d.get("split", ""))
    if split not in VALID_SPLITS:
        errs.append(f"invalid_split:{d.get('split')}")

    try:
        q = float(d.get("quality", 1.0))
        if not (0.0 <= q <= 1.0):
            errs.append(f"quality_out_of_range:{q}")
    except (TypeError, ValueError):
        errs.append(f"invalid_quality:{d.get('quality')}")

    try:
        tc = int(d.get("token_count", 0))
        if tc < 0:
            errs.append(f"negative_token_count:{tc}")
    except (TypeError, ValueError):
        errs.append(f"invalid_token_count:{d.get('token_count')}")

    origin = normalize_key_part(d.get("label_origin", "explicit"))
    if origin not in VALID_LABEL_ORIGINS:
        errs.append(f"invalid_label_origin:{d.get('label_origin')}")

    if not str(d.get("content_hash", "")).strip():
        errs.append("missing_required:content_hash")

    return (len(errs) == 0, errs)


def collect_tw_overrides(env: Optional[dict[str, str]] = None) -> dict[str, str]:
    src = os.environ if env is None else env
    return {k: src[k] for k in TW_ENV_KEYS if k in src and src[k] != ""}


def compute_run_fingerprint(payload: dict[str, Any]) -> str:
    """Stable configuration fingerprint excluding wall-clock timestamps."""
    filtered = {
        k: v for k, v in payload.items()
        if k not in ("timestamp", "started_at", "finished_at", "elapsed_s", "pid", "hostname")
    }
    return stable_sha256(filtered)[:24]
