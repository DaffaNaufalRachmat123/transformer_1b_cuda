#!/usr/bin/env python3
"""kaggle_labse_filter.py — Streaming LaBSE embedding-quality filter for noisy parallel pairs.

Runs on Kaggle T4 / Colab / Vast.ai in O(batch_size) RAM (never loads the entire
corpus or all 768-d embeddings into memory at once). Drops empty pairs, identical
untranslated copies, and pairs whose LaBSE cosine similarity falls below threshold.

Input : 2-col or 3-col raw TSV  (a \t b [\t source])
Output: 2-col clean TSV (a \t b) + JSON report with summary stats.

Usage:
    python3 scripts/kaggle_labse_filter.py --raw wikimatrix.tsv \
        --pair ja-id --out wikimatrix_labse.tsv
"""

import argparse
import json
from pathlib import Path

PAIR_DEFAULT_THRESHOLDS = {
    "en-id": 0.72, "id-en": 0.72,
    "ja-id": 0.65, "id-ja": 0.65,
    "en-ja": 0.65, "ja-en": 0.65,
    "en-ko": 0.66, "ko-en": 0.66,
    "en-zh": 0.68, "zh-en": 0.68,
    "en-ar": 0.68, "ar-en": 0.68,
}


def _clean_field(s: str) -> str:
    return " ".join(s.replace("\t", " ").replace("\r", " ").replace("\n", " ").split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, help="Raw TSV (a \\t b [\\t source])")
    ap.add_argument("--pair", required=True, help="Language pair tag, e.g. en-id, ja-id, en-ja, en-ko, en-zh, en-ar")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", default="labse_filter_report.json")
    ap.add_argument("--threshold", type=float, default=0.0,
                    help="0 = use per-pair default (fallback 0.68)")
    ap.add_argument("--batch_size", type=int, default=256)
    args = ap.parse_args()

    if args.batch_size <= 0:
        ap.error("--batch_size must be > 0")

    import torch
    from transformers import AutoTokenizer, AutoModel

    thr = args.threshold if args.threshold > 0.0 else PAIR_DEFAULT_THRESHOLDS.get(args.pair.lower(), 0.68)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained("sentence-transformers/LaBSE")
    model = AutoModel.from_pretrained("sentence-transformers/LaBSE").to(device).eval()

    @torch.no_grad()
    def score_batch(batch_pairs):
        a_list = [p[0] for p in batch_pairs]
        b_list = [p[1] for p in batch_pairs]
        ea_in = tok(a_list, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        eb_in = tok(b_list, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        ea = torch.nn.functional.normalize(model(**ea_in).pooler_output, dim=1)
        eb = torch.nn.functional.normalize(model(**eb_in).pooler_output, dim=1)
        return (ea * eb).sum(dim=1).detach().cpu().tolist()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    n_raw = 0
    n_empty_or_ident = 0
    n_kept = 0
    n_rejected = 0
    sim_sum = 0.0
    n_scored = 0
    rejected_sample = []
    batch = []
    cur_bs = args.batch_size

    def flush(out_f):
        nonlocal n_kept, n_rejected, sim_sum, n_scored, cur_bs
        if not batch:
            return
        idx = 0
        while idx < len(batch):
            sub = batch[idx:idx + cur_bs]
            try:
                sims = score_batch(sub)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and cur_bs > 16:
                    if device == "cuda":
                        torch.cuda.empty_cache()
                    cur_bs = max(16, cur_bs // 2)
                    print(f"[WARN] OOM -> reducing batch_size to {cur_bs}", flush=True)
                    continue
                raise
            for (a, b), s in zip(sub, sims):
                sim_sum += s
                n_scored += 1
                if s >= thr:
                    out_f.write(f"{a}\t{b}\n")
                    n_kept += 1
                else:
                    n_rejected += 1
                    if len(rejected_sample) < 100:
                        rejected_sample.append({"a": a, "b": b, "sim": round(s, 4)})
            idx += len(sub)
        batch.clear()

    with open(args.raw, "r", encoding="utf-8", errors="replace") as in_f, \
         open(out_path, "w", encoding="utf-8") as out_f:
        for line in in_f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 2:
                continue
            n_raw += 1
            a = _clean_field(parts[0])
            b = _clean_field(parts[1])
            if not a or not b or a.casefold() == b.casefold():
                n_empty_or_ident += 1
                n_rejected += 1
                continue
            batch.append((a, b))
            if len(batch) >= cur_bs:
                flush(out_f)
        flush(out_f)

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump({
            "pair": args.pair,
            "raw": n_raw,
            "empty_or_identical_dropped": n_empty_or_ident,
            "scored": n_scored,
            "kept": n_kept,
            "rejected": n_rejected,
            "threshold": thr,
            "mean_sim": round(sim_sum / max(n_scored, 1), 6),
            "rejected_sample": rejected_sample,
        }, f, ensure_ascii=False, indent=2)

    print(
        f"kept {n_kept}/{n_raw} ({100*n_kept/max(n_raw,1):.1f}%, "
        f"dropped empty/identical={n_empty_or_ident}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
