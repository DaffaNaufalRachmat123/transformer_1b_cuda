#!/usr/bin/env python3
"""filter_parallel_labse.py — drop misaligned 6-language bitext pairs with LaBSE.

Standalone version for Google Colab & Linux/macOS: pair_ok is imported from
local pair_ok.py and device auto-detects cuda -> mps -> cpu.

Usage:
    python3 filter_parallel_labse.py --src par_ccmatrix.txt --out par_labse.txt \
        --src_lang en --tgt_lang ja --threshold 0.70
"""

import argparse
import sys
import time
from pathlib import Path

from pair_ok import pair_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/parallel_raw/en-ja/par_ccmatrix.txt")
    ap.add_argument("--out", default="data/parallel_raw/en-ja/par_ccmatrix_labse.txt")
    ap.add_argument("--src_lang", default="en", choices=["en", "ja", "id", "ko", "zh", "ar"])
    ap.add_argument("--tgt_lang", default="ja", choices=["en", "ja", "id", "ko", "zh", "ar"])
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--out_cand", default="",
                    help="optional candidate output: cand_min <= score < threshold")
    ap.add_argument("--cand_min", type=float, default=0.65)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--max_seq", type=int, default=96)
    ap.add_argument("--device", default=None,
                    help="auto = cuda -> mps -> cpu")
    ap.add_argument("--fp32", action="store_true",
                    help="disable fp16 acceleration on GPU")
    args = ap.parse_args()

    if args.batch <= 0 or args.max_seq <= 0:
        ap.error("--batch and --max_seq must be > 0")
    if not (0.0 <= args.cand_min <= args.threshold <= 1.0):
        ap.error("require 0.0 <= --cand_min <= --threshold <= 1.0")

    src, out = Path(args.src), Path(args.out)
    if not src.exists():
        print(f"[ERR] missing {src}", file=sys.stderr)
        return 1

    import torch
    if args.device is None:
        if torch.cuda.is_available():
            args.device = "cuda"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            args.device = "mps"
        else:
            args.device = "cpu"
    print(f"[device] {args.device}  pair={args.src_lang}->{args.tgt_lang}  threshold={args.threshold}")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("sentence-transformers/LaBSE", device=args.device)
    model.max_seq_length = args.max_seq
    if not args.fp32 and (args.device.startswith("cuda") or args.device == "mps"):
        model = model.half()

    total = kept = pre_dropped = cand = malformed = 0
    t0 = time.time()
    buf = []

    f_cand = None
    if args.out_cand:
        out_cand = Path(args.out_cand)
        out_cand.parent.mkdir(parents=True, exist_ok=True)
        f_cand = out_cand.open("w", encoding="utf-8")

    def flush(fout, f_cand, buf):
        nonlocal kept, cand
        if not buf:
            return
        lhs = [b[0] for b in buf]
        rhs = [b[1] for b in buf]
        a = model.encode(lhs, batch_size=args.batch, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=False)
        b = model.encode(rhs, batch_size=args.batch, convert_to_tensor=True,
                         normalize_embeddings=True, show_progress_bar=False)
        for (e, j), s in zip(buf, (a * b).sum(-1).tolist()):
            if s >= args.threshold:
                fout.write(f"{e}\t{j}\n")
                kept += 1
            elif f_cand is not None and s >= args.cand_min:
                f_cand.write(f"{e}\t{j}\n")
                cand += 1

    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        with src.open(encoding="utf-8", errors="replace") as fin, out.open("w", encoding="utf-8") as fout:
            for line in fin:
                cols = line.rstrip("\r\n").split("\t")
                if len(cols) < 2:
                    malformed += 1
                    continue
                total += 1
                e, j = cols[0].strip(), cols[1].strip()
                if not pair_ok(e, j, src_lang=args.src_lang, tgt_lang=args.tgt_lang):
                    pre_dropped += 1
                    continue
                buf.append((e, j))
                if len(buf) >= args.batch * 8:
                    flush(fout, f_cand, buf)
                    buf = []
                    el = time.time() - t0
                    rate = total / max(el, 1)
                    print(f"  {total:>9,} read  core {kept:>9,}  cand {cand:>8,}  "
                          f"malformed {malformed:>6,}  {rate:,.0f} pair/s", flush=True)
            flush(fout, f_cand, buf)
    finally:
        if f_cand is not None:
            f_cand.close()

    print(f"\n[done] {out}" + (f" (+ {args.out_cand})" if f_cand is not None else ""))
    print(f"  read {total:,}  malformed {malformed:,}  heuristic-dropped {pre_dropped:,}  "
          f"core {kept:,}  cand {cand:,}  in {(time.time()-t0)/3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
