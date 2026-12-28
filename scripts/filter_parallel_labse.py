#!/usr/bin/env python3
"""filter_parallel_labse.py — drop misaligned EN<->JA pairs with LaBSE.

CCMatrix is bitext mined at a permissive threshold, so it is large and noisy:
hand-scoring 28 random pairs put it at ~61% genuinely parallel. A misaligned
pair is worse than no pair because it actively teaches a wrong translation, so
cutting 8.4M pairs down to the ~5M that score well is expected to raise chrF
rather than lower it.

LaBSE is used rather than a paraphrase model because it is trained with a
translation-ranking objective. Measured on 1,500 real CCMatrix rows: garbage
lands at 0.15-0.17, genuine pairs at 0.75-0.95, and 0.70 keeps ~60%.

The heuristic filters in fetch_corpus.pair_ok still apply on top — LaBSE scores
"What You Probably Never Knew About X" against "What あなた Probably Never Knew
About X" at 0.99, because the words really are the same, even though the
Japanese side is untranslated.

Usage:
  python3 scripts/filter_parallel_labse.py --threshold 0.70
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "labse_bpe_colab"))
from pair_ok import pair_ok  # noqa: E402
from llm_data_pipeline.mixing.crosslingual import check_numbers_preserved  # noqa: E402


def validate_parallel_pair(
    src_text: str,
    tgt_text: str,
    score: float,
    src_lang: str,
    tgt_lang: str,
    threshold: float = 0.70,
    cand_min: float = 0.65,
    check_numbers: bool = True,
) -> dict:
    """P2.03: Per-direction LaBSE + numeric preservation decision with metadata."""
    nums_ok = check_numbers_preserved(src_text, tgt_text) if check_numbers else True
    if score >= threshold:
        status = "kept" if nums_ok else "quarantined_number_mismatch"
    elif score >= cand_min:
        status = "candidate" if nums_ok else "quarantined_number_mismatch"
    else:
        status = "dropped"
    return {
        "src_lang": src_lang,
        "tgt_lang": tgt_lang,
        "score": round(float(score), 5),
        "threshold": threshold,
        "numbers_match": nums_ok,
        "status": status,
    }


def _resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (ROOT / path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/parallel_raw/en-ja/par_ccmatrix.txt")
    ap.add_argument("--out", default="data/parallel_raw/en-ja/par_ccmatrix_labse.txt")
    ap.add_argument("--src_lang", default="en", choices=["en", "ja", "id", "ko", "zh", "ar"])
    ap.add_argument("--tgt_lang", default="ja", choices=["en", "ja", "id", "ko", "zh", "ar"])
    ap.add_argument("--threshold", type=float, default=0.70)
    ap.add_argument("--out_cand", default="",
                    help="optional candidate output: cand_min <= score < threshold")
    ap.add_argument("--out_meta", default="",
                    help="P2.03: optional JSONL metadata per pair (score, direction, numbers_match, status)")
    ap.add_argument("--thresholds_json", default="",
                    help="P2.03: optional per-direction calibrated threshold JSON e.g. {'en->ja': 0.70}")
    ap.add_argument("--no_check_numbers", action="store_true",
                    help="disable quarantining pairs whose numbers differ")
    ap.add_argument("--cand_min", type=float, default=0.65)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--max_seq", type=int, default=96)
    ap.add_argument("--device", default=None, help="auto = cuda -> mps -> cpu")
    ap.add_argument("--fp32", action="store_true", help="disable fp16 acceleration on GPU")
    args = ap.parse_args()

    if args.batch <= 0 or args.max_seq <= 0:
        ap.error("--batch and --max_seq must be > 0")
    if not (0.0 <= args.cand_min <= args.threshold <= 1.0):
        ap.error("require 0.0 <= --cand_min <= --threshold <= 1.0")

    src, out = _resolve(args.src), _resolve(args.out)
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

    eff_threshold = args.threshold
    if args.thresholds_json:
        tmap = json.loads(_resolve(args.thresholds_json).read_text(encoding="utf-8"))
        dkey = f"{args.src_lang}->{args.tgt_lang}"
        if dkey in tmap:
            eff_threshold = float(tmap[dkey])

    f_cand = None
    if args.out_cand:
        out_cand = _resolve(args.out_cand)
        out_cand.parent.mkdir(parents=True, exist_ok=True)
        f_cand = out_cand.open("w", encoding="utf-8")
    f_meta = None
    if args.out_meta:
        out_meta = _resolve(args.out_meta)
        out_meta.parent.mkdir(parents=True, exist_ok=True)
        f_meta = out_meta.open("w", encoding="utf-8")

    def flush(f, f_cand, buf):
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
            meta = validate_parallel_pair(
                e, j, s, args.src_lang, args.tgt_lang,
                threshold=eff_threshold, cand_min=args.cand_min,
                check_numbers=not args.no_check_numbers,
            )
            if f_meta is not None:
                f_meta.write(json.dumps(meta, ensure_ascii=False, sort_keys=True) + "\n")
            if meta["status"] == "kept":
                f.write(f"{e}\t{j}\n")
                kept += 1
            elif f_cand is not None and meta["status"] == "candidate":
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
