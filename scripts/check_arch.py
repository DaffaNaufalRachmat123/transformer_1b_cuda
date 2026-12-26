#!/usr/bin/env python3
"""Validate an architecture JSON against the C++ trainer's expectations.

Mirrors ModelConfig::param_count() in transformer/model_config.h exactly, and
adds the T4 capacity numbers that decide whether a config is trainable at all:
optimizer/master-weight VRAM, per-sample activation cost, and the resulting
batch ceiling. Throughput is extrapolated from the measured 204M baseline
(10.5K tok/s on Kaggle T4 x2 @ seq=256, see loss_log.txt).

  python3 scripts/check_arch.py config_492m.json
  python3 scripts/check_arch.py config_*.json --seq 256 --vram 14.6
"""
import argparse
import json
import sys
from pathlib import Path

# Measured on Kaggle T4 x2 DDP, FP16 + grad checkpointing, seq=256, batch=35/GPU.
BASE_PARAMS = 204_304_128
BASE_TOK_S = 10_450
BASE_VRAM_ACT_GB = 9.7   # 13.0 GB observed minus 3.3 GB static
BASE_BATCH = 35
BASE_D_MODEL = 768
BASE_LAYERS = 18


def param_count(c):
    """Byte-for-byte port of ModelConfig::param_count()."""
    v, d, L = c["vocab_size"], c["d_model"], c["n_layers"]
    dh = c["d_head"]
    q_dim = c["n_q_heads"] * dh
    kv_dim = c["n_kv_heads"] * dh
    ffn = c["ffn_dim"]
    qk_norm = bool(c.get("qk_norm", False))
    embed = v * d
    per_layer = (
        d * q_dim + d * kv_dim + d * kv_dim + q_dim * d   # wq wk wv wo
        + d * ffn + ffn * d + d * ffn                     # w1 w2 w3
        + d * 2                                           # rms_attn rms_ffn
        + (dh * 2 if qk_norm else 0)                      # q_norm k_norm
    )
    return embed + per_layer * L + d


def validate(c):
    """Same checks as arch::load() in transformer/arch_runtime.h."""
    errs = []
    if c["n_q_heads"] * c["d_head"] != c["d_model"]:
        errs.append(
            f"n_q_heads({c['n_q_heads']}) * d_head({c['d_head']}) "
            f"!= d_model({c['d_model']})"
        )
    if c["n_kv_heads"] == 0 or c["n_q_heads"] % c["n_kv_heads"] != 0:
        errs.append(
            f"n_q_heads({c['n_q_heads']}) not divisible by "
            f"n_kv_heads({c['n_kv_heads']})"
        )
    if c["d_head"] % 2:
        errs.append(f"d_head({c['d_head']}) must be even (RoPE rotates pairs)")
    return errs


def report(path, seq, vram_gb):
    c = json.loads(Path(path).read_text())
    errs = validate(c)
    n = param_count(c)

    print(f"\n=== {path} ===")
    print(f"  D={c['d_model']} L={c['n_layers']} QH={c['n_q_heads']} "
          f"KVH={c['n_kv_heads']} DH={c['d_head']} FFN={c['ffn_dim']} "
          f"V={c['vocab_size']}")
    print(f"  params          : {n/1e6:.1f}M")

    # Hybrid SWA + Dual RoPE topology summary
    swa_w = int(c.get("swa_window", 0))
    g_every = int(c.get("global_attn_every", 1))
    L = int(c["n_layers"])
    if swa_w > 0 and g_every > 1:
        n_global = sum(1 for l in range(L) if ((l + 1) % g_every == 0) or (l + 1 == L))
        n_swa = L - n_global
        th_l = float(c.get("rope_theta_local", 10000.0))
        th_g = float(c.get("rope_theta_global", c.get("rope_theta", 500000.0)))
        print(f"  attention       : Hybrid SWA W={swa_w} ({n_swa} local / {n_global} global, every {g_every})")
        print(f"  dual RoPE theta : local={th_l:.0f} | global={th_g:.0f} | max_seq={c.get('max_seq_len', 2048)}")
    else:
        print(f"  attention       : Full causal ({L} global layers) | max_seq={c.get('max_seq_len', 2048)}")

    # Parameter breakdown: 2D hidden weights (Muon) vs 1D/embed (AdamW)
    d, dh = c["d_model"], c["d_head"]
    q_dim, kv_dim, ffn = c["n_q_heads"] * dh, c["n_kv_heads"] * dh, c["ffn_dim"]
    muon_2d = L * (d * q_dim + 2 * d * kv_dim + q_dim * d + 3 * d * ffn)
    adamw_only = n - muon_2d

    # AdamW keeps FP32 master + m + v alongside BF16/FP16 weights and grads (16 B/param).
    # Muon drops FP32 `v` for all internal 2D weights (12 B/param on Muon group).
    static_adamw_gb = n * (2 + 4 + 4 + 4 + 2) / 1024**3
    static_muon_gb  = (adamw_only * 16 + muon_2d * 12) / 1024**3
    print(f"  static VRAM     : {static_adamw_gb:.2f} GB (AdamW) | {static_muon_gb:.2f} GB (Muon, saves {static_adamw_gb - static_muon_gb:.2f} GB)")

    # Optimized training VRAM estimate (Per-Layer Grad-Ckpt + Chunked CE chunk=2048)
    ce_chunk = min(seq, 2048)
    ckpt_saved_gb = (L * seq * d * 2) / 1024**3
    one_layer_peak_gb = (seq * (12 * d + 6 * kv_dim + 8 * ffn + 8 * c["n_q_heads"] + 4 * c["n_kv_heads"]) * 2) / 1024**3
    chunked_ce_gb = (2 * ce_chunk * c["vocab_size"] * 2) / 1024**3
    opt_act_gb = ckpt_saved_gb + max(one_layer_peak_gb, chunked_ce_gb) + 0.15  # +0.15 GB NS/cuBLAS workspace
    opt_total_muon_gb = static_muon_gb + opt_act_gb
    print(f"  opt VRAM (B=1)  : {opt_total_muon_gb:.2f} GB @ seq={seq} (Muon + grad_ckpt + ce_chunk={ce_chunk}, act={opt_act_gb:.2f} GB)")

    # Legacy T4 un-checkpointed estimate (preserved for backwards comparison)
    static_gb = static_adamw_gb
    act_scale = (c["d_model"] / BASE_D_MODEL) * (c["n_layers"] / BASE_LAYERS)
    logits_gb = seq * c["vocab_size"] * 6 / 1024**3          # fp16 + fp32 softmax
    act_per_sample = (BASE_VRAM_ACT_GB / BASE_BATCH) * act_scale * (seq / 256)
    per_sample = act_per_sample + logits_gb
    budget = vram_gb - static_gb
    batch = int(budget / per_sample) if per_sample > 0 else 0

    print(f"  legacy act (T4) : {per_sample*1024:.0f} MB @ seq={seq} (no ckpt/chunk)")
    if batch < 1:
        print(f"  legacy batch/GPU: DOES NOT FIT in {vram_gb} GB (use grad_ckpt + ce_chunk)")
    else:
        print(f"  legacy batch/GPU: ~{batch} (in {budget:.2f} GB free)")

    tok_s = BASE_TOK_S * BASE_PARAMS / n
    print(f"  est throughput  : {tok_s/1000:.1f}K tok/s (T4 x2, seq=256)")
    for budget_tok in (3e9, 6e9, 10e9):
        hours = budget_tok / tok_s / 3600
        print(f"    {budget_tok/1e9:>4.0f}B tokens : {hours:5.0f} GPU-hours "
              f"= {hours/30:4.1f} weeks of Kaggle quota")

    if errs:
        for e in errs:
            print(f"  INVALID: {e}")
        return False
    print("  OK")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--vram", type=float, default=14.6,
                    help="usable VRAM per GPU in GB (T4 reports 14.6)")
    a = ap.parse_args()
    ok = all(report(p, a.seq, a.vram) for p in a.configs)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
