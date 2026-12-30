#!/usr/bin/env python3
"""convert_to_gguf.py — Convert a Tier A 1.37B 6-language transformer checkpoint to GGUF.

Designed so swapping checkpoints is a one-flag change:

    python3 scripts/convert_to_gguf.py --model checkpoints/sft_final.safetensors \
        --config config_1b.json --vocab vocab_10

The architecture (d_model, layers, heads, ffn, QK-Norm) is DETECTED from tensor
shapes, while non-shape parameters (rope_theta_global/local, swa_window,
global_attn_every, d_head, max_seq_len, rms_norm_eps, special token IDs) come
from the config JSON.

Layout notes (verified against transformer/transformer.cpp & train_step.cuh):
  * Linear weights are stored [D_in, D_out] because the runtime computes
    y = x @ W.  GGUF/ggml needs [D_out, D_in], so linears are TRANSPOSED.
  * embed.weight is already [vocab, d_model] == token_embd layout, no transpose.
  * SwiGLU operand order: train_step.cuh / transformer.cpp compute
      ff = w1(x) * silu(w3(x))
    so w1 -> ffn_up and w3 -> ffn_gate (verified identical).
  * Native RoPE is interleaved (head[2j], head[2j+1]) == ggml rope type NORM.
    When exporting to `--arch qwen3` (which supports QK-Norm in stock llama.cpp
    but uses NEOX split-half RoPE), wq/wk output rows and q_norm/k_norm are
    permuted automatically from interleaved -> NEOX so RoPE math matches.
  * Note on Hybrid SWA 3:1 + Dual-RoPE: stock llama.cpp's `qwen3` architecture
    runs full causal attention with a single `rope.freq_base`. Custom metadata
    keys (`attention.sliding_window`, `attention.sliding_window_pattern`,
    `rope.freq_base_local`) are still written, and `--arch trilingual_hybrid`
    exports native interleaved RoPE without permutation for a custom runtime.
"""

import argparse
import json
import re
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import gguf
except ImportError:
    gguf = None  # Only required when writing .gguf (not for --inspect / tensor tests)

ROOT = Path(__file__).resolve().parent.parent

# Source tensor suffix -> (GGUF name template, needs_transpose, required)
LINEAR_MAP = {
    "wq":       ("blk.{i}.attn_q.weight",       True,  True),
    "wk":       ("blk.{i}.attn_k.weight",       True,  True),
    "wv":       ("blk.{i}.attn_v.weight",       True,  True),
    "wo":       ("blk.{i}.attn_output.weight",  True,  True),
    # SwiGLU: ff = w1(x) * silu(w3(x)) -> w1=ffn_up, w3=ffn_gate
    "w1":       ("blk.{i}.ffn_up.weight",       True,  True),
    "w2":       ("blk.{i}.ffn_down.weight",     True,  True),
    "w3":       ("blk.{i}.ffn_gate.weight",     True,  True),
    "rms_attn": ("blk.{i}.attn_norm.weight",    False, True),
    "rms_ffn":  ("blk.{i}.ffn_norm.weight",     False, True),
    # Per-head QK-Norm (Tier A 1.37B, present when qk_norm=true)
    "q_norm":   ("blk.{i}.attn_q_norm.weight",  False, False),
    "k_norm":   ("blk.{i}.attn_k_norm.weight",  False, False),
}
GLOBAL_MAP = {
    "embed.weight":     ("token_embd.weight",  False, True),
    "final_rms.weight": ("output_norm.weight", False, True),
    "lm_head.weight":   ("output.weight",      True,  False),
}

# Defaults for Tier A 1.37B (config_1b.json) when fields are absent from cfg.
DEFAULTS = {
    "d_head": 64,
    "rope_theta_global": 1000000.0,
    "rope_theta_local": 10000.0,
    "swa_window": 2048,
    "global_attn_every": 4,
    "max_seq_len": 32768,
    "rms_norm_eps": 1e-6,
    "bos_token_id": 0,        # <|endoftext|>
    "eos_token_id": 4,        # <|end|>
    "pad_token_id": 15,       # <|pad|>
    "n_special": 16,          # ids 0..15 are <|...|> control tokens
}


# ── safetensors ─────────────────────────────────────────────────────────────

def read_safetensors(path):
    """Minimal safetensors reader -> {name: np.ndarray(float32)}."""
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len))
        data_start = 8 + hdr_len
        tensors = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            dtype = {"F16": np.float16, "F32": np.float32,
                     "BF16": np.uint16}[meta["dtype"]]
            arr = np.frombuffer(raw, dtype=dtype)
            if meta["dtype"] == "BF16":
                arr = (arr.astype(np.uint32) << 16).view(np.float32)
            tensors[name] = arr.astype(np.float32).reshape(meta["shape"])
    return tensors


# ── architecture detection ──────────────────────────────────────────────────

def detect_arch(tensors, cfg):
    """Infer model geometry from tensor shapes; cfg only fills the rest."""
    if "embed.weight" not in tensors:
        sys.exit("checkpoint has no 'embed.weight' - unsupported layout")

    vocab_size, d_model = tensors["embed.weight"].shape
    layer_ids = {int(m.group(1)) for n in tensors
                 if (m := re.match(r"layer\.(\d+)\.", n))}
    if not layer_ids:
        sys.exit("no 'layer.N.*' tensors found - unsupported layout")
    n_layers = max(layer_ids) + 1

    d_head = int(cfg.get("d_head", DEFAULTS["d_head"]))
    q_dim = tensors["layer.0.wq.weight"].shape[1]
    kv_dim = tensors["layer.0.wk.weight"].shape[1]
    ffn_dim = tensors["layer.0.w1.weight"].shape[1]

    for label, dim in (("q_dim", q_dim), ("kv_dim", kv_dim)):
        if dim % d_head:
            sys.exit(f"{label}={dim} not divisible by d_head={d_head}; "
                     f"pass the right --config")

    has_qknorm = ("layer.0.q_norm.weight" in tensors and
                  "layer.0.k_norm.weight" in tensors)
    rope_theta_global = float(
        cfg.get("rope_theta_global",
                cfg.get("rope_theta", DEFAULTS["rope_theta_global"]))
    )
    rope_theta_local = float(
        cfg.get("rope_theta_local",
                cfg.get("rope_theta", DEFAULTS["rope_theta_local"]))
    )
    swa_window = int(cfg.get("swa_window", DEFAULTS["swa_window"] if has_qknorm else 0))
    global_attn_every = int(cfg.get("global_attn_every",
                                    DEFAULTS["global_attn_every"] if swa_window > 0 else 1))
    rms_eps = float(cfg.get("rms_norm_eps", cfg.get("rms_eps", DEFAULTS["rms_norm_eps"])))

    return {
        "vocab_size": int(vocab_size),
        "d_model": int(d_model),
        "n_layers": int(n_layers),
        "n_q_heads": q_dim // d_head,
        "n_kv_heads": kv_dim // d_head,
        "d_head": d_head,
        "ffn_dim": int(ffn_dim),
        "n_params": sum(t.size for t in tensors.values()),
        "context_length": int(cfg.get("max_seq_len", DEFAULTS["max_seq_len"])),
        "rope_theta_global": rope_theta_global,
        "rope_theta_local": rope_theta_local,
        "swa_window": swa_window,
        "global_attn_every": global_attn_every,
        "qk_norm": has_qknorm,
        "rms_eps": rms_eps,
        "bos": int(cfg.get("bos_token_id", DEFAULTS["bos_token_id"])),
        "eos": int(cfg.get("eos_token_id", DEFAULTS["eos_token_id"])),
        "pad": int(cfg.get("pad_token_id", DEFAULTS["pad_token_id"])),
        "weight_tying": bool(cfg.get("weight_tying", "lm_head.weight" not in tensors)),
    }


# ── tokenizer ───────────────────────────────────────────────────────────────

def read_vocab(vocab_dir, n_special):
    """Load vocab.txt + merges.txt, mirroring BPEEncoder::load_text exactly.

    Only the '#version:' header is a comment (real '#' merges like '#!', '##'
    are preserved) and CRLF line endings are stripped cleanly.
    """
    vocab_dir = Path(vocab_dir)
    tokens = (vocab_dir / "vocab.txt").read_text(encoding="utf-8").splitlines()

    merges = []
    for line in (vocab_dir / "merges.txt").read_text(encoding="utf-8").splitlines():
        if not line or line.startswith("#version:"):
            continue
        if " " in line:
            merges.append(line)

    types = [
        (gguf.TokenType.CONTROL if gguf is not None else 3) if i < n_special
        else (gguf.TokenType.NORMAL if gguf is not None else 1)
        for i in range(len(tokens))
    ]
    return tokens, merges, types


def _f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> bfloat16 stored as uint16 (bit-exact for GGML_TYPE_BF16)."""
    u32 = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # Round-to-nearest-even: add 0x7FFF + lsb bit of truncated bf16
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    # Preserve NaN without wrapping
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = np.where(is_nan, u32 | np.uint32(0x00400000), u32 + rounding_bias)
    return (rounded >> np.uint32(16)).astype(np.uint16)


# ── conversion ──────────────────────────────────────────────────────────────

def _permute_interleaved_to_neox_2d(w_out_in: np.ndarray, n_heads: int, d_head: int) -> np.ndarray:
    """Permute [n_heads * d_head, D_in] rows from interleaved (2j, 2j+1) to NEOX (j, j+dh/2)."""
    half = d_head // 2
    w = w_out_in.reshape(n_heads, half, 2, -1)
    # interleaved axis-2: 0=even (0,2,4..), 1=odd (1,3,5..) -> NEOX [even..., odd...]
    return w.transpose(0, 2, 1, 3).reshape(n_heads * d_head, -1).copy()


def _permute_interleaved_to_neox_1d(v: np.ndarray, d_head: int) -> np.ndarray:
    """Permute [d_head] QK-Norm vector from interleaved (2j, 2j+1) to NEOX (j, j+dh/2)."""
    half = d_head // 2
    return v.reshape(half, 2).transpose(1, 0).reshape(d_head).copy()


def build_tensor_list(tensors, arch, permute_neox=False):
    """Yield (gguf_name, ndarray) in GGUF layout. Raises on anything unmapped."""
    out = []
    consumed = set()

    for src, (dst, transpose, required) in GLOBAL_MAP.items():
        if src not in tensors:
            if required:
                sys.exit(f"missing required tensor: {src}")
            continue
        arr = tensors[src]
        out.append((dst, arr.T.copy() if transpose else arr))
        consumed.add(src)

    for i in range(arch["n_layers"]):
        for suffix, (tmpl, transpose, required) in LINEAR_MAP.items():
            src = f"layer.{i}.{suffix}.weight"
            if src not in tensors:
                if required or (arch["qk_norm"] and suffix in ("q_norm", "k_norm")):
                    sys.exit(f"missing tensor {src}")
                continue
            arr = tensors[src]
            w = arr.T.copy() if transpose else arr.copy()
            if permute_neox:
                if suffix == "wq":
                    w = _permute_interleaved_to_neox_2d(w, arch["n_q_heads"], arch["d_head"])
                elif suffix == "wk":
                    w = _permute_interleaved_to_neox_2d(w, arch["n_kv_heads"], arch["d_head"])
                elif suffix in ("q_norm", "k_norm"):
                    w = _permute_interleaved_to_neox_1d(w, arch["d_head"])
            out.append((tmpl.format(i=i), w))
            consumed.add(src)

    leftover = set(tensors) - consumed
    if leftover:
        sys.exit(f"unmapped tensors (update LINEAR_MAP/GLOBAL_MAP): "
                 f"{sorted(leftover)[:8]}")
    return out


def main():
    ap = argparse.ArgumentParser(
        description="Convert a Tier A 1.37B 6-language transformer checkpoint to GGUF.")
    ap.add_argument("--model", default="checkpoints/sft_final.safetensors",
                    help="source .safetensors checkpoint")
    ap.add_argument("--config", default="config_1b_128k.json",
                    help="JSON with rope_theta_global/local, swa_window, d_head, max_seq_len")
    ap.add_argument("--vocab", default="vocab_10", help="dir with vocab.txt + merges.txt")
    ap.add_argument("--arch", default="auto",
                    choices=["auto", "llama", "qwen3", "trilingual_hybrid"],
                    help="target GGUF architecture (auto: qwen3 if qk_norm else llama)")
    ap.add_argument("--outfile", default="", help="output .gguf (default: auto-named)")
    ap.add_argument("--outtype", default="bf16", choices=["bf16", "f16", "f32"],
                    help="tensor dtype in GGUF (bf16 preserves native BF16 training range)")
    ap.add_argument("--name", default="", help="model name recorded in GGUF")
    ap.add_argument("--inspect", action="store_true",
                    help="print detected architecture and exit without writing")
    args = ap.parse_args()

    model_path = (ROOT / args.model) if not Path(args.model).is_absolute() else Path(args.model)
    if not model_path.exists():
        sys.exit(f"model not found: {model_path}")

    cfg_path = (ROOT / args.config) if not Path(args.config).is_absolute() else Path(args.config)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    if not cfg:
        print(f"[warn] no config at {cfg_path}; using defaults {DEFAULTS}")

    print(f"reading {model_path.name} …")
    tensors = read_safetensors(model_path)
    arch = detect_arch(tensors, cfg)

    target_arch = args.arch
    if target_arch == "auto":
        target_arch = "qwen3" if arch["qk_norm"] else "llama"

    if target_arch == "llama" and arch["qk_norm"]:
        sys.exit(
            "ERROR: checkpoint contains QK-Norm tensors (q_norm/k_norm) which are NOT "
            "supported by GGUF arch 'llama'. Use --arch qwen3 or --arch trilingual_hybrid."
        )

    permute_neox = (target_arch == "qwen3")

    print("\ndetected architecture")
    print("─" * 52)
    for k in ("vocab_size", "d_model", "n_layers", "n_q_heads", "n_kv_heads",
              "d_head", "ffn_dim", "context_length", "qk_norm",
              "swa_window", "global_attn_every",
              "rope_theta_global", "rope_theta_local", "rms_eps",
              "weight_tying"):
        print(f"  {k:<20} {arch[k]}")
    print(f"  {'target_gguf_arch':<20} {target_arch} (permute_neox={permute_neox})")
    print(f"  {'n_params':<20} {arch['n_params']:,}")
    print(f"  {'n_tensors':<20} {len(tensors)}")
    print("─" * 52)

    if target_arch == "qwen3" and (arch["swa_window"] > 0 or
                                   arch["rope_theta_local"] != arch["rope_theta_global"]):
        print(
            "[WARN] Stock llama.cpp 'qwen3' supports QK-Norm + SwiGLU + NEOX RoPE, "
            "but does NOT natively apply Hybrid SWA 3:1 (swa_window="
            f"{arch['swa_window']}, global_attn_every={arch['global_attn_every']}) or "
            f"Dual-RoPE (local={arch['rope_theta_local']} vs global={arch['rope_theta_global']}).\n"
            "       Metadata keys are embedded; for exact 128K Hybrid SWA + Dual-RoPE parity, "
            "use a patched llama.cpp runtime or --arch trilingual_hybrid.",
            file=sys.stderr,
        )

    vocab_dir = (ROOT / args.vocab) if not Path(args.vocab).is_absolute() else Path(args.vocab)
    tokens, merges, types = read_vocab(vocab_dir, DEFAULTS["n_special"])
    print(f"tokenizer: {len(tokens)} tokens, {len(merges)} merges")
    if len(tokens) != arch["vocab_size"]:
        sys.exit(f"vocab.txt has {len(tokens)} tokens but embed expects "
                 f"{arch['vocab_size']} - wrong --vocab dir?")

    if args.inspect:
        print("\n--inspect: nothing written.")
        return

    if gguf is None:
        sys.exit("missing dependency: pip install gguf")

    stem = args.name or f"{model_path.parent.name}-{arch['n_params'] // 10**6}m"
    out = Path(args.outfile) if args.outfile else ROOT / "gguf" / f"{stem}-{args.outtype}.gguf"
    out.parent.mkdir(parents=True, exist_ok=True)

    writer = gguf.GGUFWriter(str(out), target_arch)
    writer.add_name(stem)
    writer.add_context_length(arch["context_length"])
    writer.add_embedding_length(arch["d_model"])
    writer.add_block_count(arch["n_layers"])
    writer.add_feed_forward_length(arch["ffn_dim"])
    writer.add_head_count(arch["n_q_heads"])
    writer.add_head_count_kv(arch["n_kv_heads"])
    writer.add_rope_dimension_count(arch["d_head"])
    writer.add_rope_freq_base(arch["rope_theta_global"])
    writer.add_layer_norm_rms_eps(arch["rms_eps"])
    if arch["swa_window"] > 0:
        writer.add_uint32(f"{target_arch}.attention.sliding_window", arch["swa_window"])
        writer.add_uint32(f"{target_arch}.attention.sliding_window_pattern", arch["global_attn_every"])
        # Explicit per-layer SWA mask (records that final layer is also global even when L % every != 0)
        n_l = arch["n_layers"]
        g_ev = arch["global_attn_every"]
        swa_mask = [
            not (((l + 1) % g_ev == 0) or (l + 1 == n_l)) if g_ev > 1 else False
            for l in range(n_l)
        ]
        writer.add_array(f"{target_arch}.attention.layer_is_swa", swa_mask)
    if arch["rope_theta_local"] != arch["rope_theta_global"]:
        writer.add_float32(f"{target_arch}.rope.freq_base_local", arch["rope_theta_local"])
        writer.add_float32(f"{target_arch}.rope.freq_base_swa", arch["rope_theta_local"])

    if args.outtype == "bf16" and hasattr(gguf.LlamaFileType, "MOSTLY_BF16"):
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    elif args.outtype == "f16":
        writer.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
    else:
        writer.add_file_type(gguf.LlamaFileType.ALL_F32)

    # NOTE: the runtime tokenizer is NOT GPT-2 compatible (whitespace
    # pre-tokenizer + longest-match seeding). "gpt2" is recorded so llama.cpp
    # loads and detokenizes correctly; prompts must be ENCODED with
    # scripts/bpe_reference.py or the Kotlin/Swift port.
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("default")
    writer.add_token_list(tokens)
    writer.add_token_types(types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(arch["bos"])
    writer.add_eos_token_id(arch["eos"])
    writer.add_pad_token_id(arch["pad"])
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    use_bf16 = (args.outtype == "bf16" and hasattr(gguf.GGMLQuantizationType, "BF16"))
    if args.outtype == "bf16" and not use_bf16:
        print("[warn] installed gguf-py lacks GGMLQuantizationType.BF16; falling back to F16", file=sys.stderr)
    np_dtype = np.float16 if args.outtype in ("f16", "bf16") else np.float32
    total = 0
    for name, arr in build_tensor_list(tensors, arch, permute_neox=permute_neox):
        if arr.ndim == 1:
            writer.add_tensor(name, arr.astype(np.float32))
        elif use_bf16:
            bf16_u16 = _f32_to_bf16_u16(arr)
            writer.add_tensor(name, bf16_u16, raw_dtype=gguf.GGMLQuantizationType.BF16)
        else:
            writer.add_tensor(name, arr.astype(np_dtype))
        total += arr.size

    print(f"\nwriting {out} …")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    size_mb = out.stat().st_size / 2 ** 20
    print(f"\ndone: {out}  ({size_mb:.1f} MB, {total:,} values)")
    print("\nnext (GPU Metal di Mac / CUDA di NVIDIA via -ngl 99):")
    print(f"  llama-cli -m {out} -ngl 99 -p 'Observatorium Velorari-445 dibuka pada tahun' -n 16 --temp 0")
    print(f"  # Opsional: quantize ke Q8_0 (hampir lossless) atau Q4_K_M (4x lebih hemat RAM):")
    print(f"  llama-quantize {out} {out.with_name(stem + '-q8_0.gguf')} Q8_0")


if __name__ == "__main__":
    main()
