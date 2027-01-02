#!/usr/bin/env python3
"""infer_gpu.py — Universal GPU/MPS/CUDA Inference Engine for Tier A Transformer.

100% mathematically equivalent to transformer/transformer.cpp & transformer/train_cuda.cu:
  - Architecture : GQA + Hybrid SWA 3:1 + Dual-RoPE (interleaved, FP64 tables)
                   + Per-head QK-Norm + RMSNorm + SwiGLU (w1 * silu(w3)) + Weight Tying
  - Accelerators : Auto-selects NVIDIA CUDA (BF16/FP16), Apple Silicon Metal (MPS), or CPU
  - CLI Drop-in  : Supports the exact same flags & stdin/stdout/stderr protocol as
                   `tools/infer.cpp` (--prompt, --stdin, --score_stdin, --eot_marker,
                   --show_probs, --temperature 0.0, --rep_penalty, --ctx, --strict_context).

Usage examples:
  # Single prompt NTP + Top-5 probs (auto GPU/MPS)
  python3 scripts/infer_gpu.py --model ckpt.safetensors --config config_proxy_160m.json \
      --vocab vocab_10 --prompt "Observatorium Velorari-445 dibuka pada tahun" \
      --max_tokens 10 --temperature 0.0 --show_probs --show_probs_topk 5

  # 10-way Multiple Choice (--score_stdin, batched GPU prefix-KV scoring)
  printf "The observatory of TALAR-214 opened in\t 2424\t 2502\n" | \
      python3 scripts/infer_gpu.py --model ckpt.safetensors --config config_proxy_160m.json \
      --vocab vocab_10 --score_stdin --eot_marker --ctx 256
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from bpe_reference import BPEReference  # noqa: E402

try:
    import torch
    import torch.nn.functional as F
except ImportError as exc:
    sys.exit(
        "[infer_gpu] ERROR: PyTorch (`torch`) is required for GPU/MPS inference.\n"
        "  Install on macOS / Linux / Windows:\n"
        "    pip install torch\n"
        f"  (ImportError: {exc})"
    )


# =============================================================================
# Zero-dependency Safetensors Reader -> PyTorch Tensors (BF16 / F16 / F32)
# =============================================================================

_ST_DTYPE_MAP = {
    "F32": (torch.float32, 4),
    "F16": (torch.float16, 2),
    "BF16": (torch.bfloat16, 2),
    "I32": (torch.int32, 4),
    "I64": (torch.int64, 8),
    "U8": (torch.uint8, 1),
}


def load_safetensors_torch(path: str | Path) -> dict[str, torch.Tensor]:
    """Read a .safetensors checkpoint directly into PyTorch tensors (no extra package needed)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    tensors: dict[str, torch.Tensor] = {}
    with p.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dt_str = meta["dtype"]
            if dt_str not in _ST_DTYPE_MAP:
                raise ValueError(f"Unsupported safetensors dtype '{dt_str}' for tensor '{name}'")
            tdtype, elem_bytes = _ST_DTYPE_MAP[dt_str]
            start, end = meta["data_offsets"]
            nbytes = end - start
            shape = tuple(int(x) for x in meta["shape"])
            f.seek(data_start + start)
            buf = bytearray(f.read(nbytes))
            if len(buf) != nbytes:
                raise IOError(f"Truncated safetensors read on '{name}': got {len(buf)}/{nbytes} bytes")
            if nbytes == 0:
                t = torch.empty(shape, dtype=tdtype)
            else:
                t = torch.frombuffer(buf, dtype=tdtype).clone().reshape(shape)
            tensors[name] = t
    return tensors


# =============================================================================
# Device & Dtype Auto-Selection (CUDA / Apple MPS / CPU)
# =============================================================================

def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> tuple[torch.device, torch.dtype]:
    dev_s = (device_arg or "auto").lower()
    if dev_s == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(dev_s)

    dt_s = (dtype_arg or "auto").lower()
    if dt_s == "fp32":
        return device, torch.float32
    if dt_s == "fp16":
        return device, torch.float16
    if dt_s == "bf16":
        return device, torch.bfloat16

    # Auto dtype matched to hardware capabilities
    if device.type == "cuda":
        if torch.cuda.is_bf16_supported():
            return device, torch.bfloat16
        return device, torch.float16
    if device.type == "mps":
        # Verify MPS bfloat16 matmul support cleanly (PyTorch >= 2.3 on macOS 14+ supports bf16)
        try:
            a = torch.ones((2, 2), device=device, dtype=torch.bfloat16)
            _ = (a @ a).float().sum().item()
            return device, torch.bfloat16
        except Exception:
            return device, torch.float16
    return device, torch.float32


# =============================================================================
# Tier A Transformer Forward Engine (Exact Parity with transformer.cpp)
# =============================================================================

def rms_norm(x: torch.Tensor, gamma: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    rscale = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * rscale * gamma.float()).to(x.dtype)


def apply_rope_interleaved(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply interleaved RoPE matching transformer.cpp:
      head[2j]   = x0 * c - x1 * s
      head[2j+1] = x0 * s + x1 * c
    x:   [B, T, H, DH]
    cos: [1, T, 1, DH//2]
    sin: [1, T, 1, DH//2]
    """
    xf = x.float()
    x0 = xf[..., 0::2]
    x1 = xf[..., 1::2]
    out0 = x0 * cos - x1 * sin
    out1 = x0 * sin + x1 * cos
    return torch.stack((out0, out1), dim=-1).flatten(-2).to(x.dtype)


class TierATransformerGPU:
    """Exact GPU/MPS/CPU inference implementation of ModelConfig + transformer.cpp."""

    def __init__(
        self,
        cfg: dict,
        tensors: dict[str, torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
        max_ctx_override: int = 0,
        clone_swa_kv: bool = False,
    ) -> None:
        self.cfg = cfg
        self.device = device
        self.dtype = dtype
        self.clone_swa_kv = bool(clone_swa_kv)

        self.vocab_size = int(cfg["vocab_size"])
        self.d_model = int(cfg["d_model"])
        self.n_layers = int(cfg["n_layers"])
        self.n_q_heads = int(cfg["n_q_heads"])
        self.n_kv_heads = int(cfg["n_kv_heads"])
        self.d_head = int(cfg["d_head"])
        self.ffn_dim = int(cfg["ffn_dim"])
        self.n_rep = self.n_q_heads // self.n_kv_heads
        self.eps = float(cfg.get("rms_norm_eps", 1e-6)) or 1e-6
        self.qk_norm = bool(cfg.get("qk_norm", False))
        self.weight_tying = bool(cfg.get("weight_tying", True))
        self.swa_window = int(cfg.get("swa_window", 0))
        self.global_attn_every = int(cfg.get("global_attn_every", 1))
        self.rope_theta_global = float(cfg.get("rope_theta_global", cfg.get("rope_theta", 500000.0)))
        self.rope_theta_local = float(cfg.get("rope_theta_local", 10000.0))

        cfg_max = int(cfg.get("max_seq_len", 4096))
        self.max_ctx = min(cfg_max, max_ctx_override) if max_ctx_override > 0 else cfg_max
        self.attn_scale = 1.0 / math.sqrt(float(self.d_head))

        # Per-layer global/SWA map (matches ModelConfig::is_global_layer)
        self.layer_is_global: list[bool] = []
        self.layer_window: list[int] = []
        for l in range(self.n_layers):
            if self.swa_window == 0 or self.global_attn_every <= 1:
                is_g = True
            else:
                is_g = (((l + 1) % self.global_attn_every == 0) or (l + 1 == self.n_layers))
            self.layer_is_global.append(is_g)
            self.layer_window.append(0 if is_g else self.swa_window)

        # Load weights onto target device/dtype.
        # Note: checkpoint stores linear weights as [D_in, D_out] for x @ W.
        # Transposing once to [D_out, D_in] enables fast contiguous F.linear(x, W_t).
        def _w2d_t(name: str) -> torch.Tensor:
            return tensors[name].to(device=device, dtype=dtype).t().contiguous()

        def _w1d(name: str) -> torch.Tensor:
            return tensors[name].to(device=device, dtype=torch.float32).contiguous()

        self.embed = tensors["embed.weight"].to(device=device, dtype=dtype).contiguous()
        if not self.weight_tying and "lm_head.weight" in tensors:
            self.lm_head_t = _w2d_t("lm_head.weight")
        else:
            self.lm_head_t = self.embed  # [V, D] -> F.linear(x, embed) == x @ embed.T

        self.final_rms = _w1d("final_rms.weight")

        self.layers: list[dict[str, Optional[torch.Tensor]]] = []
        missing_qknorm = 0
        for l in range(self.n_layers):
            p = f"layer.{l}."
            qn_name = p + "q_norm.weight"
            kn_name = p + "k_norm.weight"
            if self.qk_norm:
                has_q = qn_name in tensors
                has_k = kn_name in tensors
                if not has_q or not has_k:
                    missing_qknorm += 1
                q_norm = _w1d(qn_name) if has_q else torch.ones(self.d_head, device=device, dtype=torch.float32)
                k_norm = _w1d(kn_name) if has_k else torch.ones(self.d_head, device=device, dtype=torch.float32)
            else:
                q_norm = None
                k_norm = None

            self.layers.append({
                "wq_t": _w2d_t(p + "wq.weight"),
                "wk_t": _w2d_t(p + "wk.weight"),
                "wv_t": _w2d_t(p + "wv.weight"),
                "wo_t": _w2d_t(p + "wo.weight"),
                "w1_t": _w2d_t(p + "w1.weight"),  # linear branch
                "w2_t": _w2d_t(p + "w2.weight"),  # down
                "w3_t": _w2d_t(p + "w3.weight"),  # SiLU branch
                "rms_attn": _w1d(p + "rms_attn.weight"),
                "rms_ffn": _w1d(p + "rms_ffn.weight"),
                "q_norm": q_norm,
                "k_norm": k_norm,
            })

        if missing_qknorm > 0:
            print(
                f"[infer_gpu] WARNING: qk_norm=true but {missing_qknorm}/{self.n_layers} layers "
                "missing q_norm/k_norm (defaulting to 1.0)",
                file=sys.stderr,
            )

        # Precompute Dual-RoPE tables in FP64 (matches transformer.cpp precompute_rope)
        self.rope_cos_global, self.rope_sin_global = self._build_rope(self.rope_theta_global)
        self.rope_cos_local, self.rope_sin_local = self._build_rope(self.rope_theta_local)

    def _build_rope(self, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
        half = self.d_head // 2
        j = torch.arange(half, dtype=torch.float64)
        inv_freq = 1.0 / (float(theta) ** (2.0 * j / float(self.d_head)))
        pos = torch.arange(self.max_ctx, dtype=torch.float64)
        angles = pos[:, None] * inv_freq[None, :]
        cos_tbl = torch.cos(angles).to(device=self.device, dtype=torch.float32)
        sin_tbl = torch.sin(angles).to(device=self.device, dtype=torch.float32)
        return cos_tbl, sin_tbl

    @torch.inference_mode()
    def forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int = 0,
        past_kv: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
        return_all_logits: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass with exact Hybrid SWA 3:1 + Dual-RoPE + KV-cache.

        input_ids: [B, T] (int64)
        past_kv:   list of L tuples (k_cache, v_cache) each [B, HKV, P, DH], or None
        returns:   (logits [B, T or 1, V] in float32, new_kv)
        """
        B, T = input_ids.shape
        if start_pos + T > self.max_ctx:
            raise ValueError(f"Sequence pos {start_pos}+{T} exceeds max_ctx={self.max_ctx}")

        x = F.embedding(input_ids, self.embed)  # [B, T, D]
        cos_g = self.rope_cos_global[start_pos : start_pos + T][None, :, None, :]
        sin_g = self.rope_sin_global[start_pos : start_pos + T][None, :, None, :]
        cos_l = self.rope_cos_local[start_pos : start_pos + T][None, :, None, :]
        sin_l = self.rope_sin_local[start_pos : start_pos + T][None, :, None, :]

        new_kv: list[tuple[torch.Tensor, torch.Tensor]] = []

        for l, lw in enumerate(self.layers):
            n1 = rms_norm(x, lw["rms_attn"], self.eps)
            q = F.linear(n1, lw["wq_t"]).view(B, T, self.n_q_heads, self.d_head)
            k = F.linear(n1, lw["wk_t"]).view(B, T, self.n_kv_heads, self.d_head)
            v = F.linear(n1, lw["wv_t"]).view(B, T, self.n_kv_heads, self.d_head)

            if self.qk_norm:
                q = rms_norm(q, lw["q_norm"], self.eps)
                k = rms_norm(k, lw["k_norm"], self.eps)

            is_g = self.layer_is_global[l]
            q = apply_rope_interleaved(q, cos_g if is_g else cos_l, sin_g if is_g else sin_l)
            k = apply_rope_interleaved(k, cos_g if is_g else cos_l, sin_g if is_g else sin_l)

            # Transpose to [B, H, T, DH]
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)

            if past_kv is not None:
                pk, pv = past_kv[l]
                k_all = torch.cat([pk, k], dim=2)
                v_all = torch.cat([pv, v], dim=2)
            else:
                k_all, v_all = k, v

            win = self.layer_window[l]
            # For SWA layers, trim KV cache to at most `win + T - 1` tokens
            if win > 0 and k_all.size(2) > win + T - 1:
                keep_len = win + T - 1
                k_use = k_all[:, :, -keep_len:, :]
                v_use = v_all[:, :, -keep_len:, :]
            else:
                k_use = k_all
                v_use = v_all
            kv_start_pos = (start_pos + T) - k_use.size(2)

            # Keep bounded KV cache for next decode steps (at most `win` for SWA).
            # Opt-in --clone_swa_kv clones trimmed SWA slices so older backing storage can be freed.
            if win > 0 and k_all.size(2) > win:
                k_keep = k_all[:, :, -win:, :]
                v_keep = v_all[:, :, -win:, :]
                if self.clone_swa_kv:
                    k_keep = k_keep.clone()
                    v_keep = v_keep.clone()
                new_kv.append((k_keep, v_keep))
            else:
                new_kv.append((k_all, v_all))

            # Repeat KV heads for GQA
            S = k_use.size(2)
            if self.n_rep > 1:
                k_rep = k_use.repeat_interleave(self.n_rep, dim=1)
                v_rep = v_use.repeat_interleave(self.n_rep, dim=1)
            else:
                k_rep, v_rep = k_use, v_use

            # Exact causal + sliding-window attention
            scores = torch.matmul(q.float(), k_rep.float().transpose(-2, -1)) * self.attn_scale
            if T > 1 or win > 0:
                q_pos = torch.arange(start_pos, start_pos + T, device=self.device)[:, None]
                k_pos = torch.arange(kv_start_pos, kv_start_pos + S, device=self.device)[None, :]
                allowed = k_pos <= q_pos
                if win > 0:
                    allowed = allowed & (k_pos >= (q_pos - win + 1))
                scores = scores.masked_fill(~allowed[None, None, :, :], float("-inf"))

            probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
            attn_out = torch.matmul(probs, v_rep)  # [B, HQ, T, DH]
            attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.d_model)

            x_mid = x + F.linear(attn_out, lw["wo_t"])
            n2 = rms_norm(x_mid, lw["rms_ffn"], self.eps)

            # SwiGLU: ff = w1(n2) * silu(w3(n2))  (matches transformer.cpp)
            gate = F.linear(n2, lw["w1_t"])
            up = F.linear(n2, lw["w3_t"])
            ff = gate * F.silu(up)
            x = x_mid + F.linear(ff, lw["w2_t"])

        if not return_all_logits:
            x = x[:, -1:, :]
        x_final = rms_norm(x, self.final_rms, self.eps)
        logits = F.linear(x_final, self.lm_head_t).float()
        return logits, new_kv


# =============================================================================
# Decoding, Top-K Display & Fast Batched MC Scoring (--score_stdin)
# =============================================================================

def _format_topk_probs(logits_1d: torch.Tensor, temp: float, enc: BPEReference, topk: int) -> str:
    if topk <= 0:
        return ""
    inv_t = (1.0 / temp) if temp > 0.0 else 1.0
    probs = torch.softmax(logits_1d * inv_t, dim=-1)
    vals, idxs = torch.topk(probs, k=min(topk, probs.numel()))
    parts = []
    for p, tid in zip(vals.tolist(), idxs.tolist()):
        tok_s = enc.decode([int(tid)], skip_special=False).replace("\n", " ").replace("\r", " ")
        if len(tok_s) > 40:
            tok_s = tok_s[:37] + "..."
        tok_s = tok_s.strip() or "(space)"
        parts.append(f"{tok_s} {p * 100.0:.1f}%")
    return "    [" + ", ".join(parts) + "]"


def _apply_rep_penalty_and_hard_block(
    logits_1d: torch.Tensor,
    recent: list[int],
    rep_penalty: float,
    rep_window: int,
    hard_block: int = 0,
) -> torch.Tensor:
    """Exact port of tools/infer.cpp repetition penalty (generated-only window + freq ramp + hard_block)."""
    if not recent or (rep_penalty <= 1.0 and hard_block <= 0):
        return logits_1d
    window = recent[-rep_window:] if rep_window > 0 else recent
    if not window:
        return logits_1d
    freq: dict[int, int] = {}
    for t in window:
        freq[t] = freq.get(t, 0) + 1
    out = logits_1d.clone()
    vlen = out.numel()
    if rep_penalty > 1.0:
        for tok, cnt in freq.items():
            if 0 <= tok < vlen:
                p = rep_penalty + (cnt - 1) * 0.2
                val = float(out[tok].item())
                out[tok] = (val / p) if val > 0.0 else (val * p)
    if hard_block > 0:
        for tok, cnt in freq.items():
            if cnt >= hard_block and 16 <= tok < vlen:
                out[tok] = -1e30
        last_tok = window[-1]
        if 16 <= last_tok < vlen:
            out[last_tok] = -1e30
    return out


def _sample_next(
    logits_1d: torch.Tensor,
    temperature: float,
    top_p: float,
    top_k: int,
    gen: torch.Generator,
) -> int:
    if temperature <= 0.0:
        return int(torch.argmax(logits_1d).item())
    scaled = (logits_1d / temperature).float().cpu()
    probs = torch.softmax(scaled, dim=-1)
    if 0 < top_k < probs.numel():
        vals, idxs = torch.topk(probs, k=top_k)
        probs = torch.zeros_like(probs)
        probs.scatter_(0, idxs, vals)
        probs = probs / probs.sum().clamp_min(1e-12)
    if 0.0 < top_p < 1.0:
        sorted_p, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_p, dim=-1)
        keep = cumsum - sorted_p <= top_p
        keep[0] = True
        sorted_p = sorted_p * keep.to(sorted_p.dtype)
        sorted_p = sorted_p / sorted_p.sum().clamp_min(1e-12)
        choice = int(torch.multinomial(sorted_p, num_samples=1, generator=gen).item())
        return int(sorted_idx[choice].item())
    return int(torch.multinomial(probs, num_samples=1, generator=gen).item())


@torch.inference_mode()
def prefill(
    model: TierATransformerGPU,
    ids: list[int],
    block: int = 64,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Ordered chunked prefill capping query rows per forward pass (PLAN_05 §6)."""
    if not ids or block < 1:
        raise ValueError("invalid prefill")
    if len(ids) > model.max_ctx:
        raise ValueError(f"Sequence length {len(ids)} exceeds max_ctx={model.max_ctx}")
    past = None
    logits = None
    for pos in range(0, len(ids), block):
        chunk = torch.tensor([ids[pos : pos + block]], device=model.device, dtype=torch.long)
        logits, past = model.forward(
            chunk, start_pos=pos, past_kv=past, return_all_logits=False
        )
    assert logits is not None and past is not None
    return logits, past


def _decode_generated_tokens(enc: BPEReference, generated: list[int]) -> str:
    """Decode generated tokens matching tools/infer.cpp (`skip_special=false`, preserving <|think|> tags)."""
    return enc.decode(generated, skip_special=False)


@torch.inference_mode()
def generate_one(
    model: TierATransformerGPU,
    enc: BPEReference,
    prompt_ids: list[int],
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    rep_penalty: float,
    rep_window: int,
    hard_block: int,
    eos_id: int,
    show_probs: bool,
    show_probs_topk: int,
    eot_marker: bool,
    strict_context: bool,
    rng_gen: torch.Generator,
    prefill_block: int = 0,
) -> int:
    if not prompt_ids:
        print("[infer_gpu] WARN: empty prompt", file=sys.stderr)
        if eot_marker:
            print("<<<EOT>>>", flush=True)
        return 0

    max_ctx = model.max_ctx
    will_truncate = len(prompt_ids) >= max_ctx
    exceeds = (len(prompt_ids) + max_new_tokens > max_ctx) or will_truncate
    print(
        f"[infer] prompt_tokens={len(prompt_ids)} max_new_tokens={max_new_tokens} "
        f"ctx={max_ctx} truncated={1 if (will_truncate and not strict_context) else 0}",
        file=sys.stderr,
    )
    if strict_context and exceeds:
        print(
            f"[infer] ERROR (--strict_context): prompt ({len(prompt_ids)}) + max_tokens ({max_new_tokens}) "
            f"exceeds ctx ({max_ctx})",
            file=sys.stderr,
        )
        return 2

    if len(prompt_ids) >= max_ctx:
        prompt_ids = prompt_ids[-(max_ctx - 1) :]

    # Prefill prompt (whole prompt by default, or ordered chunks when prefill_block > 0)
    if prefill_block > 0:
        logits, past_kv = prefill(model, prompt_ids, block=prefill_block)
    else:
        ids_t = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
        logits, past_kv = model.forward(ids_t, start_pos=0, past_kv=None, return_all_logits=False)
    next_logits = logits[0, 0]  # [V]
    cur_pos = len(prompt_ids)

    generated: list[int] = []
    recent: list[int] = []  # ONLY generated tokens (matches tools/infer.cpp!)
    for step in range(max_new_tokens):
        if cur_pos >= max_ctx:
            break
        pen_logits = _apply_rep_penalty_and_hard_block(
            next_logits, recent, rep_penalty, rep_window, hard_block
        )
        if show_probs:
            print(_format_topk_probs(pen_logits, temperature if temperature > 0 else 1.0, enc, show_probs_topk), file=sys.stderr, flush=True)
        tok = _sample_next(pen_logits, temperature, top_p, top_k, rng_gen)
        if tok == eos_id:
            break
        generated.append(tok)
        recent.append(tok)
        if rep_window > 0 and len(recent) > rep_window:
            recent.pop(0)
        if step + 1 >= max_new_tokens or cur_pos + 1 >= max_ctx:
            break
        tok_t = torch.tensor([[tok]], dtype=torch.long, device=model.device)
        logits, past_kv = model.forward(tok_t, start_pos=cur_pos, past_kv=past_kv, return_all_logits=False)
        next_logits = logits[0, 0]
        cur_pos += 1

    out_text = _decode_generated_tokens(enc, generated)
    print(out_text, flush=True)
    if eot_marker:
        print("<<<EOT>>>", flush=True)
    return 0


@torch.inference_mode()
def score_candidates_batched(
    model: TierATransformerGPU,
    prompt_ids: list[int],
    cand_full_ids: list[list[int]],
    prefill_block: int = 0,
) -> list[float]:
    """Score K candidates using ONE shared prefix prefill + ONE batched GPU pass for suffixes.

    Matches tools/infer.cpp --score_stdin common-prefix logic (zero BPE seam bias!).
    """
    K = len(cand_full_ids)
    if K == 0:
        return []
    max_ctx = model.max_ctx
    if not prompt_ids or len(prompt_ids) >= max_ctx - 2:
        return [-1e9] * K

    # Find longest common prefix across prompt_ids and all cand_full_ids
    common_p = len(prompt_ids)
    for fids in cand_full_ids:
        cp = 0
        lim = min(common_p, len(fids))
        while cp < lim and prompt_ids[cp] == fids[cp]:
            cp += 1
        common_p = cp
    if common_p == 0:
        return [-1e9] * K

    # 1. Prefill shared common prefix ONCE (batch=1; ordered chunks when prefill_block > 0)
    if prefill_block > 0:
        pref_logits, pref_kv = prefill(model, prompt_ids[:common_p], block=prefill_block)
    else:
        pref_t = torch.tensor([prompt_ids[:common_p]], dtype=torch.long, device=model.device)
        pref_logits, pref_kv = model.forward(pref_t, start_pos=0, past_kv=None, return_all_logits=False)
    first_logp = F.log_softmax(pref_logits[0, 0], dim=-1)  # predicts token at index common_p

    # Extract each candidate's suffix after common_p
    suffixes: list[list[int]] = []
    max_suf = 0
    for fids in cand_full_ids:
        suf = fids[common_p:max_ctx]
        suffixes.append(suf)
        if len(suf) > max_suf:
            max_suf = len(suf)

    scores = [0.0] * K
    if max_suf == 0:
        return scores

    # Token 0 of every suffix is scored directly from first_logp (no extra forward needed!)
    for i, suf in enumerate(suffixes):
        if len(suf) >= 1:
            scores[i] += float(first_logp[suf[0]].item())

    if max_suf == 1:
        return scores

    # 2. Score remaining suffix tokens [1 .. max_suf-1] in ONE batched GPU forward pass!
    # We feed suffix tokens [0 .. max_suf-2] of shape [K, max_suf-1] with prefix KV expanded to K!
    feed_len = max_suf - 1
    pad_id = int(model.cfg.get("pad_token_id", 15))
    feed_ids = torch.full((K, feed_len), pad_id, dtype=torch.long, device=model.device)
    for i, suf in enumerate(suffixes):
        take = min(len(suf) - 1, feed_len)
        if take > 0:
            feed_ids[i, :take] = torch.tensor(suf[:take], dtype=torch.long, device=model.device)

    # Zero-copy expand prefix KV cache from [1, HKV, P, DH] -> [K, HKV, P, DH]
    exp_kv = [(pk.expand(K, -1, -1, -1), pv.expand(K, -1, -1, -1)) for pk, pv in pref_kv]
    suf_logits, _ = model.forward(feed_ids, start_pos=common_p, past_kv=exp_kv, return_all_logits=True)
    suf_logp = F.log_softmax(suf_logits, dim=-1)  # [K, feed_len, V]

    for i, suf in enumerate(suffixes):
        for t in range(1, len(suf)):
            scores[i] += float(suf_logp[i, t - 1, suf[t]].item())
    return scores


# =============================================================================
# CLI Entrypoint (Drop-in Compatible with tools/infer.cpp)
# =============================================================================

def _resolve_vocab_dir(vocab_dir: str, bpe_path: str) -> Path:
    if vocab_dir:
        p = Path(vocab_dir)
        if p.is_dir():
            return p
        if (ROOT / p).is_dir():
            return ROOT / p
    # If caller passed --bpe bpe_v10.bin, map cleanly to vocab_10/
    if bpe_path:
        for cand in (ROOT / "vocab_10", Path(bpe_path).parent / "vocab_10"):
            if cand.is_dir():
                return cand
    raise FileNotFoundError(f"Could not locate vocab directory (vocab='{vocab_dir}', bpe='{bpe_path}')")


def main() -> int:
    ap = argparse.ArgumentParser(description="Universal GPU/MPS/CUDA inference (drop-in for tools/infer.cpp)")
    ap.add_argument("--model", required=True, help="Path to .safetensors checkpoint")
    ap.add_argument("--config", required=True, help="Path to model config JSON")
    ap.add_argument("--vocab", default="", help="Dir containing vocab.txt + merges.txt")
    ap.add_argument("--bpe", default="", help="Optional binary BPE alias (maps to vocab_10 dir)")
    ap.add_argument("--prompt", default="", help="Single prompt string")
    ap.add_argument("--prompt_file", default="", help="Read prompt from UTF-8 file")
    ap.add_argument("--stdin", action="store_true", help="Persistent line-by-line generation mode")
    ap.add_argument("--score_stdin", action="store_true", help="Persistent TAB-separated MC scoring mode")
    ap.add_argument("--eot_marker", action="store_true", help="Emit <<<EOT>>> after each response")
    ap.add_argument("--max_tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--greedy", action="store_true", help="Alias for --temperature 0.0 (parity with tools/infer.cpp)")
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=0)
    ap.add_argument("--rep_penalty", type=float, default=1.1)
    ap.add_argument("--rep_window", type=int, default=64)
    ap.add_argument("--show_probs", action="store_true")
    ap.add_argument("--show_probs_topk", type=int, default=5)
    ap.add_argument("--ctx", type=int, default=0, help="Optional max context cap (0 = config max_seq_len)")
    ap.add_argument("--strict_context", action="store_true")
    ap.add_argument("--no_bos", action="store_true")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--system", default="")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hard_block", type=int, default=0, help="Accepted for CLI parity with infer.cpp")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
    ap.add_argument("--prefill_block", type=int, default=0,
                    help="Opt-in: chunked prefill query block size (0=whole prompt) [0]")
    ap.add_argument("--clone_swa_kv", action="store_true",
                    help="Opt-in: clone trimmed SWA KV slices to release older backing storage [off]")
    args = ap.parse_args()
    if args.greedy:
        args.temperature = 0.0
    if args.prefill_block < 0:
        print(
            f"[infer_gpu] ERROR: --prefill_block ({args.prefill_block}) must be >= 0",
            file=sys.stderr,
        )
        return 1

    modes = sum([bool(args.prompt), bool(args.prompt_file), bool(args.stdin), bool(args.score_stdin)])
    if modes > 1:
        print("[infer_gpu] ERROR: --prompt, --prompt_file, --stdin, and --score_stdin are mutually exclusive", file=sys.stderr)
        return 1

    cfg_path = Path(args.config)
    if not cfg_path.is_file() and (ROOT / cfg_path).is_file():
        cfg_path = ROOT / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    vdir = _resolve_vocab_dir(args.vocab, args.bpe)
    enc = BPEReference(vdir)
    if len(enc.tokens) != int(cfg["vocab_size"]):
        print(
            f"[infer_gpu] ERROR: vocab_size mismatch: tokenizer={len(enc.tokens)} vs config={cfg['vocab_size']}",
            file=sys.stderr,
        )
        return 1

    device, dtype = resolve_device_and_dtype(args.device, args.dtype)
    print(f"[infer_gpu] Device={device} dtype={dtype} | Loading {args.model}", file=sys.stderr, flush=True)
    tensors = load_safetensors_torch(args.model)
    model = TierATransformerGPU(
        cfg, tensors, device=device, dtype=dtype,
        max_ctx_override=args.ctx,
        clone_swa_kv=args.clone_swa_kv,
    )
    print(
        f"[infer_gpu] Model ready. (vocab={model.vocab_size} d={model.d_model} L={model.n_layers} "
        f"ctx={model.max_ctx} swa={model.swa_window} qk_norm={model.qk_norm})",
        file=sys.stderr,
        flush=True,
    )

    bos_id = enc.tok2id.get("<|endoftext|>", int(cfg.get("bos_token_id", 0)))
    eos_id = enc.tok2id.get("<|end|>", int(cfg.get("eos_token_id", 4)))

    def build_prompt_ids(user_input: str) -> list[int]:
        if args.chat:
            full = ""
            if args.system:
                full += "<|system|>" + args.system
            full += "<|user|>" + user_input + "<|assistant|>"
            ids = enc.encode(full, add_bos=False, add_eos=False)
        else:
            ids = enc.encode(user_input, add_bos=False, add_eos=False)
        if not args.no_bos and (not ids or ids[0] != bos_id):
            ids = [bos_id] + ids
        return ids

    rng_gen = torch.Generator(device="cpu")
    rng_gen.manual_seed(int(args.seed))

    # Mode 1: Single prompt / prompt_file
    if args.prompt or args.prompt_file:
        text = Path(args.prompt_file).read_text(encoding="utf-8") if args.prompt_file else args.prompt
        return generate_one(
            model=model,
            enc=enc,
            prompt_ids=build_prompt_ids(text),
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            rep_penalty=args.rep_penalty,
            rep_window=args.rep_window,
            hard_block=args.hard_block,
            eos_id=eos_id,
            show_probs=args.show_probs,
            show_probs_topk=args.show_probs_topk,
            eot_marker=args.eot_marker,
            strict_context=args.strict_context,
            rng_gen=rng_gen,
            prefill_block=args.prefill_block,
        )

    # Mode 2: Persistent --stdin generation (unbuffered readline to avoid pipe deadlocks)
    if args.stdin:
        while True:
            raw_line = sys.stdin.readline()
            if not raw_line:
                break
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            rc = generate_one(
                model=model,
                enc=enc,
                prompt_ids=build_prompt_ids(line),
                max_new_tokens=args.max_tokens,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
                rep_penalty=args.rep_penalty,
                rep_window=args.rep_window,
                hard_block=args.hard_block,
                eos_id=eos_id,
                show_probs=args.show_probs,
                show_probs_topk=args.show_probs_topk,
                eot_marker=args.eot_marker,
                strict_context=args.strict_context,
                rng_gen=rng_gen,
                prefill_block=args.prefill_block,
            )
            if rc != 0:
                return rc
        return 0

    # Mode 3: Persistent --score_stdin (batched GPU prefix-KV scoring, unbuffered readline)
    if args.score_stdin:
        while True:
            raw_line = sys.stdin.readline()
            if not raw_line:
                break
            line = raw_line.rstrip("\r\n")
            if not line:
                continue
            fields = line.split("\t")
            if len(fields) < 2:
                print("")
                if args.eot_marker:
                    print("<<<EOT>>>")
                sys.stdout.flush()
                continue
            prompt_s = fields[0]
            prompt_ids = build_prompt_ids(prompt_s)
            cand_full_ids = [build_prompt_ids(prompt_s + c) for c in fields[1:]]
            scores = score_candidates_batched(
                model, prompt_ids, cand_full_ids, prefill_block=args.prefill_block
            )
            print("\t".join(f"{s:.6f}" for s in scores))
            if args.eot_marker:
                print("<<<EOT>>>")
            sys.stdout.flush()
        return 0

    # Default interactive prompt if no mode flag was specified
    print("[infer_gpu] Interactive mode (Ctrl-D to exit).", file=sys.stderr)
    while True:
        raw_line = sys.stdin.readline()
        if not raw_line:
            break
        line = raw_line.rstrip("\r\n")
        if not line:
            continue
        generate_one(
            model=model,
            enc=enc,
            prompt_ids=build_prompt_ids(line),
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            rep_penalty=args.rep_penalty,
            rep_window=args.rep_window,
            hard_block=args.hard_block,
            eos_id=eos_id,
            show_probs=args.show_probs,
            show_probs_topk=args.show_probs_topk,
            eot_marker=args.eot_marker,
            strict_context=args.strict_context,
            rng_gen=rng_gen,
            prefill_block=args.prefill_block,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
