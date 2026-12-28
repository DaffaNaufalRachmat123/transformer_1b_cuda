#!/usr/bin/env python3
"""build_crosslingual_qa.py — Cross-lingual evidence->QA SFT builder (P5.05).

Format:
  `<|user|>{src_tag}\n{evidence_A}\n\n{tgt_tag}\n{question_B}<|assistant|>{answer_B}<|end|>`

Compatible with `transformer/train_cuda_unified.cu::load_sft_data()` and `build_assistant_mask()`.

Strict safeguards:
  - Audits split BEFORE export: rejects any `fact_id` or `group_id` present in probes/unseen/test!
  - Uses actual BPE tokenizer (`BPEReference`) to measure full length and assistant mask length;
    rejects records exceeding `max_seq` or yielding zero assistant loss tokens.
  - Reports SFT token budget separately from pretraining (never double-counted).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from llm_data_pipeline.common.clkt_schema import (  # noqa: E402
    ALL_30_DIRECTIONS,
    CANONICAL_LANG_TAGS,
    END_ID,
    LANG_SET,
    LANGS,
    SCHEMA_VERSION,
    normalize_lang,
    stable_sha256,
)

ASSISTANT_ID = 3  # <|assistant|> in vocab_10


def render_qa(
    evidence_lang: str,
    q_lang: str,
    evidence: str,
    question: str,
    answer: str,
) -> str:
    """Render single-turn SFT JSONL text field with evidence A + question B in user, answer B in assistant."""
    sl = normalize_lang(evidence_lang)
    tl = normalize_lang(q_lang)
    if sl not in LANG_SET or tl not in LANG_SET or sl == tl:
        raise ValueError(f"invalid QA direction {evidence_lang} -> {q_lang}")
    ev = str(evidence).strip().replace("<|end|>", "").replace("<|endoftext|>", "")
    q = str(question).strip().replace("<|end|>", "").replace("<|endoftext|>", "")
    a = str(answer).strip().replace("<|end|>", "").replace("<|endoftext|>", "")
    if not ev or not q or not a:
        raise ValueError("empty evidence, question, or answer")
    return (
        f"<|user|>{CANONICAL_LANG_TAGS[sl]}\n{ev}\n\n"
        f"{CANONICAL_LANG_TAGS[tl]}\n{q}"
        f"<|assistant|>{a}<|end|>"
    )


def count_assistant_mask_tokens(token_ids: list[int], assistant_id: int = ASSISTANT_ID, end_id: int = END_ID) -> int:
    """Mirror train_cuda_unified.cu::build_assistant_mask(): count tokens after <|assistant|> up to <|end|>."""
    in_asst = False
    n = 0
    for tid in token_ids:
        if tid == assistant_id:
            in_asst = True
            continue
        if in_asst:
            n += 1
            if tid == end_id:
                in_asst = False
    return n


def build_qa_sft(
    train_facts: Iterable[dict[str, Any]],
    out_jsonl: Path,
    vocab_dir: Path,
    forbidden_fact_ids: set[str],
    forbidden_group_ids: set[str],
    max_seq: int = 1024,
    seed: int = 42,
    pairs_per_fact: int = 2,
) -> dict[str, Any]:
    from bpe_reference import BPEReference
    enc = BPEReference(vocab_dir)
    rng = random.Random(seed)

    stats = {
        "schema_version": SCHEMA_VERSION,
        "budget_category": "sft_separate_from_pretraining",
        "input_candidates": 0,
        "accepted": 0,
        "rejected_split_leak": 0,
        "rejected_too_long": 0,
        "rejected_empty_mask": 0,
        "rejected_invalid": 0,
        "sft_total_tokens": 0,
        "sft_assistant_loss_tokens": 0,
        "by_direction": {},
    }

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    seen_hashes: set[str] = set()

    with out_jsonl.open("w", encoding="utf-8") as fh:
        for fact in train_facts:
            fid = str(fact.get("fact_id", "")).strip()
            gid = str(fact.get("group_id", "")).strip()
            split = str(fact.get("split", "train")).strip().lower()
            if fid in forbidden_fact_ids or gid in forbidden_group_ids or split in ("dev", "test", "unseen", "holdout"):
                stats["input_candidates"] += 1
                stats["rejected_split_leak"] += 1
                continue

            stmts = fact.get("statements") or {}
            qs = fact.get("questions") or {}
            ans = fact.get("answers") or {}
            avail_edges = [
                (a, b) for a, b in ALL_30_DIRECTIONS
                if stmts.get(a) and qs.get(b) and ans.get(b)
            ]
            if not avail_edges:
                stats["input_candidates"] += 1
                stats["rejected_invalid"] += 1
                continue

            rng.shuffle(avail_edges)
            for a, b in avail_edges[:max(1, pairs_per_fact)]:
                stats["input_candidates"] += 1
                ans_val = ans[b][0] if isinstance(ans[b], list) else str(ans[b])
                try:
                    text = render_qa(a, b, stmts[a], qs[b], ans_val)
                except ValueError:
                    stats["rejected_invalid"] += 1
                    continue
                if text.count("<|end|>") != 1:
                    stats["rejected_invalid"] += 1
                    continue

                h = stable_sha256(text)
                if h in seen_hashes:
                    continue
                seen_hashes.add(h)

                ids = enc.encode(text, add_bos=True, add_eos=False)
                if len(ids) > max_seq:
                    stats["rejected_too_long"] += 1
                    continue
                asst_toks = count_assistant_mask_tokens(ids)
                if asst_toks <= 0:
                    stats["rejected_empty_mask"] += 1
                    continue

                row = {
                    "text": text,
                    "fact_id": fid,
                    "group_id": gid,
                    "src_lang": a,
                    "tgt_lang": b,
                    "task": "clkt_qa_sft",
                    "split": "train",
                    "token_count": len(ids),
                    "assistant_loss_tokens": asst_toks,
                }
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
                stats["accepted"] += 1
                stats["sft_total_tokens"] += len(ids)
                stats["sft_assistant_loss_tokens"] += asst_toks
                dkey = f"{a}->{b}"
                stats["by_direction"][dkey] = stats["by_direction"].get(dkey, 0) + 1

    return stats


def _load_ids(path: Optional[Path]) -> tuple[set[str], set[str]]:
    fids, gids = set(), set()
    if path and path.is_file():
        for ln in path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            obj = json.loads(ln)
            if obj.get("fact_id"):
                fids.add(str(obj["fact_id"]))
            if obj.get("group_id"):
                gids.add(str(obj["group_id"]))
    return fids, gids


def main() -> int:
    ap = argparse.ArgumentParser(description="Build cross-lingual evidence->QA SFT JSONL (P5.05)")
    ap.add_argument("--train_facts", required=True, help="Input train-only 6-lang facts JSONL")
    ap.add_argument("--out", required=True, help="Output SFT JSONL path")
    ap.add_argument("--probes", default="eval_data/clkt/probes.jsonl", help="Probes JSONL to exclude")
    ap.add_argument("--unseen", default="eval_data/clkt/unseen.jsonl", help="Unseen JSONL to exclude")
    ap.add_argument("--vocab_dir", default="vocab_10")
    ap.add_argument("--max_seq", type=int, default=1024)
    ap.add_argument("--pairs_per_fact", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    def _r(p: str) -> Path:
        pp = Path(p)
        return pp if pp.is_absolute() else (ROOT / pp)

    pf, pg = _load_ids(_r(args.probes))
    uf, ug = _load_ids(_r(args.unseen))
    facts = [json.loads(ln) for ln in _r(args.train_facts).read_text(encoding="utf-8").splitlines() if ln.strip()]
    stats = build_qa_sft(
        train_facts=facts,
        out_jsonl=_r(args.out),
        vocab_dir=_r(args.vocab_dir),
        forbidden_fact_ids=pf | uf,
        forbidden_group_ids=pg | ug,
        max_seq=args.max_seq,
        seed=args.seed,
        pairs_per_fact=args.pairs_per_fact,
    )
    print(
        f"[build_crosslingual_qa] accepted={stats['accepted']} leak_rejected={stats['rejected_split_leak']} "
        f"too_long={stats['rejected_too_long']} empty_mask={stats['rejected_empty_mask']} "
        f"sft_tokens={stats['sft_total_tokens']:,} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
