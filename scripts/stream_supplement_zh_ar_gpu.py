#!/usr/bin/env python3
r"""
stream_supplement_zh_ar_gpu.py — Optional GPU-Server Zero-Distillation ZH + AR Supply Booster
(For Full 180B Pre-Training at <= 4.0 Epochs on All 6 Languages)

Context (from 100% 425-shard audit of corpus_175b + corpus_50b_ext):
  - EN (142.4B), KO (11.8B), JA (11.6B), ID (9.9B) already sit in the optimal
    0.2x - 3.6x epoch range for a 180B run with fertility-adjusted weights.
  - AR has 5.41B unique tokens on Disk D: (~4.5-5.4x epochs at 18.0% share).
  - ZH has 2.60B unique tokens on Disk D: (~9.8x epochs at 12.5% share).

Run this script directly on the high-bandwidth Vast.ai / cloud GPU server to
stream an additional ~6B clean Chinese (FineWeb-2 cmn_Hani) + ~3B clean Arabic
(FineWeb-2 arb_Arab) + ~1B EN<->ZH OPUS/Tatoeba parallel pairs directly into
the 6 context-tier files (`_ctx4k.._ctx128k`) with full V4 structural cleaning
and ZERO NSFW/topic filtering!
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import clean_dedup_corpus_180b as c180

DOC_SEP = "\n<|endoftext|>\n"
MB = 1024 * 1024

BPT98 = {"chinese": 2.849, "arabic": 3.244, "mixed": 3.500}
TIERS = ("ctx4k", "ctx8k", "ctx16k", "ctx32k", "ctx64k", "ctx128k")


def tier_for_tokens(ntok: float) -> str:
    if ntok <= 4096: return "ctx4k"
    if ntok <= 8192: return "ctx8k"
    if ntok <= 16384: return "ctx16k"
    if ntok <= 32768: return "ctx32k"
    if ntok <= 65536: return "ctx64k"
    return "ctx128k"


def stream_hf_fineweb2(out_dir: Path, bucket: str, hf_config: str, target_tokens_b: float, lang_code: str):
    try:
        from datasets import load_dataset
    except ImportError:
        print("Install `datasets`: pip install datasets huggingface_hub", file=sys.stderr)
        return 1

    bpt = BPT98[bucket]
    target_bytes = int(target_tokens_b * 1e9 * bpt)
    bdir = out_dir / bucket
    bdir.mkdir(parents=True, exist_ok=True)
    fhs = {t: (bdir / f"{bucket}_fw2_supp_{t}.txt").open("a", encoding="utf-8", buffering=4 * MB) for t in TIERS}

    seen: set[bytes] = set()
    counters = {}
    global_para: dict[str, int] = {}
    import collections
    counters = collections.Counter()
    written = 0
    docs = 0
    t0 = time.time()

    print(f"=== Streaming HuggingFaceFW/fineweb-2 ({hf_config}) -> {bucket} (target {target_tokens_b:.1f}B tok) ===", flush=True)
    ds = load_dataset("HuggingFaceFW/fineweb-2", name=hf_config, split="train", streaming=True)
    try:
        for row in ds:
            txt = row.get("text") or ""
            if len(txt) < 120 or "\ufffd" in txt or c180.RE_DISTILL_OR_FOREIGN_TAG.search(txt):
                continue
            if c180.detect_lang_6(txt) != lang_code:
                continue
            cleaned = c180.scrub_prose_attributes(txt, lang_code, counters)
            if not cleaned:
                continue
            cleaned = c180.scrub_intra_doc_repetition(cleaned, False, global_para, counters)
            if not cleaned:
                continue
            eh = hashlib.sha256(c180.RE_WS.sub(" ", cleaned.lower()).encode("utf-8", "ignore")).digest()[:16]
            if eh in seen:
                continue
            seen.add(eh)
            rec = cleaned.replace("<|endoftext|>", "").replace("<|end|>", "") + DOC_SEP
            nb = len(rec.encode("utf-8"))
            tk = tier_for_tokens(nb / bpt)
            fhs[tk].write(rec)
            written += nb
            docs += 1
            if docs % 50000 == 0:
                print(f"  [{bucket}] docs={docs:,} | {(written/bpt)/1e9:.3f}B / {target_tokens_b:.1f}B tok | {time.time()-t0:.0f}s", flush=True)
            if written >= target_bytes:
                break
    finally:
        for fh in fhs.values():
            fh.close()
    print(f"  DONE [{bucket}]: docs={docs:,} | ~{(written/bpt)/1e9:.3f}B vocab_10 tokens", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Optional GPU-server ZH/AR FineWeb-2 supplementer (6-tier output).")
    ap.add_argument("--out_dir", type=Path, required=True, help="Target PretrainDataset corpus root")
    ap.add_argument("--zh_b", type=float, default=6.0, help="Additional Chinese tokens (Billions)")
    ap.add_argument("--ar_b", type=float, default=3.0, help="Additional Arabic tokens (Billions)")
    args = ap.parse_args()
    if args.zh_b > 0:
        stream_hf_fineweb2(args.out_dir, "chinese", "cmn_Hani", args.zh_b, "zh")
    if args.ar_b > 0:
        stream_hf_fineweb2(args.out_dir, "arabic", "arb_Arab", args.ar_b, "ar")
    return 0


if __name__ == "__main__":
    sys.exit(main())
