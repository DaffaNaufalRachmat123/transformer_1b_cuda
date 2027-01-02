#!/usr/bin/env python3
"""CLI wrapper connecting `./build-agent/infer` (or `./build_infer/infer`) to CompactedRepoHarness.

Supports:
  - Exact v10 BPE token accounting (`vocab_10`) matching `tools/infer.cpp` BOS + `--strict_context`
  - Up-front verification of checkpoint SafeTensors header, config, and recorded tokenizer hashes
  - Fixed operator-provided `--test_cmd` (resolved once without shell interpolation or `{test}`)
  - Separated exit codes: 0 = verified success, 1 = unresolved ticket, 2 = infrastructure failure

Example:
  python3 -B scripts/agent_compaction/run_agent_cli.py \
      --repo /path/to/repo \
      --lang python \
      --preset 1024 \
      --max_new_tokens 320 \
      --max_steps 14 \
      --report_lang en \
      --infer_bin ./build-agent/infer \
      --model checkpoints/ckpt_rl_final.safetensors \
      --config config_1b.json \
      --vocab_dir vocab_10 \
      --temp 0 \
      --test_cmd "python3 -m unittest test_calc" \
      --ticket "Fix total in calc.py to add both inputs."
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

try:
    from scripts.agent_compaction.runner import CompactedRepoHarness
    from scripts.agent_compaction.session_store import SessionStore
    from scripts.agent_compaction.state_renderer import V10_VOCAB_SIZE, get_token_counter
except ModuleNotFoundError:
    from agent_compaction.runner import CompactedRepoHarness
    from agent_compaction.session_store import SessionStore
    from agent_compaction.state_renderer import V10_VOCAB_SIZE, get_token_counter

_NATIVE_PROMPT_TOKENS_RE = re.compile(r"\[infer\]\s+prompt_tokens=(\d+)\b")
_TOKENIZER_HASH_KEYS = (
    "vocab_txt_sha256",
    "vocab_sha256",
    "merges_txt_sha256",
    "merges_sha256",
    "tokenizer_sha256",
)


_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024  # 100 MiB DoS cap


def _read_safetensors_header(model_path: Path) -> Dict[str, Any]:
    """Read and validate the SafeTensors JSON header without loading weight tensors."""
    if not model_path.is_file():
        raise FileNotFoundError(f"missing checkpoint file: {model_path}")
    size = model_path.stat().st_size
    if size < 10:
        raise ValueError(f"invalid or truncated safetensors checkpoint: {model_path}")
    with model_path.open("rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        if hdr_len < 2 or hdr_len > _MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > size:
            raise ValueError(f"corrupt safetensors header length ({hdr_len}) in {model_path}")
        raw_hdr = f.read(hdr_len)
    try:
        header = json.loads(raw_hdr.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"corrupt safetensors JSON header in {model_path}: {exc}") from exc
    if not isinstance(header, dict) or not header:
        raise ValueError(f"empty safetensors header in {model_path}")
    data_bytes = size - (8 + hdr_len)
    for name, desc in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(desc, dict) or "data_offsets" not in desc or "shape" not in desc:
            raise ValueError(f"malformed tensor descriptor `{name}` in {model_path}")
        offs = desc["data_offsets"]
        if (
            not isinstance(offs, list)
            or len(offs) != 2
            or not all(type(v) is int for v in offs)
            or offs[0] < 0
            or offs[1] < offs[0]
            or offs[1] > data_bytes
        ):
            raise ValueError(f"truncated tensor `{name}` offsets {offs} (data={data_bytes}) in {model_path}")
    for req_tensor in ("embed.weight", "final_rms.weight"):
        if not isinstance(header.get(req_tensor), dict):
            raise ValueError(f"missing required tensor `{req_tensor}` in {model_path}")
    return header


def _collect_recorded_checkpoint_meta(model_path: Path, header: Dict[str, Any]) -> Dict[str, Any]:
    """Collect tokenizer hashes and optional context cap from safetensors __metadata__ and sidecars."""
    recorded: Dict[str, Any] = {}
    meta = header.get("__metadata__")
    if isinstance(meta, dict):
        recorded.update(meta)

    sidecars = [
        model_path.with_suffix(model_path.suffix + ".manifest.json"),
        model_path.with_suffix(".manifest.json"),
        model_path.parent / "manifest.json",
        model_path.parent / "tokenizer_hashes.json",
    ]
    if model_path.parent.is_dir():
        sidecars.extend(sorted(model_path.parent.glob("run_*.json")))
    for sc in sidecars:
        if sc.is_file():
            try:
                obj = json.loads(sc.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"corrupt checkpoint sidecar {sc}: {exc}") from exc
            if isinstance(obj, dict):
                for k, v in obj.items():
                    if k not in recorded:
                        recorded[k] = v
                tok_sub = obj.get("tokenizer")
                if isinstance(tok_sub, dict):
                    for k, v in tok_sub.items():
                        if k not in recorded:
                            recorded[k] = v
    return recorded


def verify_checkpoint_and_assets(
    model_path: Path,
    config_path: Path,
    vocab_dir: Path,
    *,
    preset: int,
    max_new_tokens: int,
    expected_vocab_sha256: str = "",
    expected_merges_sha256: str = "",
) -> Tuple[Dict[str, Any], Callable[[str], int], Dict[str, Any]]:
    """Verify config, SafeTensors checkpoint compatibility, context bounds, and v10 tokenizer hashes."""
    config_path = Path(config_path)
    model_path = Path(model_path)
    vocab_dir = Path(vocab_dir)

    if not config_path.is_file():
        raise FileNotFoundError(f"missing config file: {config_path}")
    cfg_bytes = config_path.read_bytes()
    cfg = json.loads(cfg_bytes.decode("utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"config must be a JSON object: {config_path}")

    if cfg.get("vocab_size") != V10_VOCAB_SIZE:
        raise ValueError(f"config vocab_size={cfg.get('vocab_size')} != {V10_VOCAB_SIZE}")
    if cfg.get("bos_token_id", 0) != 0 or cfg.get("eos_token_id", 4) != 4 or cfg.get("pad_token_id", 15) != 15:
        raise ValueError("config special token IDs disagree with v10 (bos=0, eos=4, pad=15)")

    header = _read_safetensors_header(model_path)
    embed = header.get("embed.weight")
    if not isinstance(embed, dict):
        raise ValueError(f"missing required tensor `embed.weight` in {model_path}")
    shape = embed.get("shape")
    if not isinstance(shape, list) or len(shape) != 2:
        raise ValueError(f"unexpected embed.weight shape in {model_path}: {shape}")
    if shape[0] != cfg["vocab_size"]:
        raise ValueError(
            f"checkpoint embed.weight vocab_size={shape[0]} disagrees with config ({cfg['vocab_size']})"
        )
    if "d_model" in cfg and shape[1] != cfg["d_model"]:
        raise ValueError(
            f"checkpoint embed.weight d_model={shape[1]} disagrees with config ({cfg['d_model']})"
        )

    final_rms = header.get("final_rms.weight")
    if not isinstance(final_rms, dict):
        raise ValueError(f"missing required tensor `final_rms.weight` in {model_path}")
    rms_shape = final_rms.get("shape")
    if not isinstance(rms_shape, list) or len(rms_shape) != 1:
        raise ValueError(f"unexpected final_rms.weight shape in {model_path}: {rms_shape}")
    if "d_model" in cfg and rms_shape[0] != cfg["d_model"]:
        raise ValueError(
            f"checkpoint final_rms.weight d_model={rms_shape[0]} disagrees with config ({cfg['d_model']})"
        )

    raw_max_seq = cfg.get("max_seq_len")
    if type(raw_max_seq) is not int or raw_max_seq <= 0:
        raise ValueError(f"invalid or missing max_seq_len in {config_path}: {raw_max_seq!r}")

    recorded = _collect_recorded_checkpoint_meta(model_path, header)
    ckpt_max_seq = raw_max_seq
    for cap_key in ("checkpoint_max_seq_len", "max_seq_len", "ctx_limit"):
        raw_cap = recorded.get(cap_key)
        if raw_cap is not None and str(raw_cap).strip():
            try:
                parsed_cap = int(str(raw_cap).strip())
            except ValueError as exc:
                raise ValueError(f"invalid checkpoint context cap {cap_key}={raw_cap!r}") from exc
            if parsed_cap <= 0:
                raise ValueError(f"invalid checkpoint context cap {cap_key}={raw_cap}")
            ckpt_max_seq = min(ckpt_max_seq, parsed_cap)

    if not 0 < max_new_tokens < preset <= ckpt_max_seq:
        raise ValueError(
            f"model and requested context disagree: max_new_tokens={max_new_tokens}, "
            f"preset={preset}, verified_max_seq_len={ckpt_max_seq}"
        )

    expected_hashes: Dict[str, str] = {}
    for k in _TOKENIZER_HASH_KEYS:
        val = recorded.get(k)
        if isinstance(val, str) and val.strip():
            expected_hashes[k] = val.strip()
    if expected_vocab_sha256.strip():
        expected_hashes["vocab_txt_sha256"] = expected_vocab_sha256.strip()
    if expected_merges_sha256.strip():
        expected_hashes["merges_txt_sha256"] = expected_merges_sha256.strip()

    if not expected_hashes:
        raise ValueError(
            f"checkpoint {model_path} has no recorded tokenizer hashes in safetensors metadata or sidecars, "
            "and neither --expected_vocab_sha256 nor --expected_merges_sha256 was provided"
        )

    count = get_token_counter(vocab_dir=vocab_dir, expected_hashes=expected_hashes)
    meta = {
        "config_sha256": hashlib.sha256(cfg_bytes).hexdigest(),
        "verified_max_seq_len": ckpt_max_seq,
        "vocab_hashes": dict(getattr(count, "vocab_hashes", {})),
    }
    return cfg, count, meta


def make_infer_model_fn(
    infer_bin: str | Path,
    model_path: str | Path,
    max_new_tokens: int,
    temperature: float,
    *,
    config: str | Path,
    vocab_dir: str | Path,
    preset: int,
    count: Callable[[str], int],
    timeout: int = 120,
) -> Callable[[str], str]:
    """Create a strictly-budgeted single-shot native inference callable matching `tools/infer.cpp`."""
    def call(prompt: str) -> str:
        n = count(prompt)
        if not prompt or max_new_tokens < 1 or n + max_new_tokens > preset:
            raise ValueError(
                f"invalid prompt budget: prompt_tokens={n}, max_new_tokens={max_new_tokens}, preset={preset}"
            )
        cmd = [
            str(infer_bin),
            "--model", str(model_path),
            "--config", str(config),
            "--vocab", str(vocab_dir),
            "--ctx", str(preset),
            "--strict_context",
            "--max_tokens", str(max_new_tokens),
            "--temperature", str(temperature),
            "--prompt", prompt,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode or not p.stdout.strip():
            raise RuntimeError(f"inference rc={p.returncode}: {(p.stderr or '')[:400]}")
        m = _NATIVE_PROMPT_TOKENS_RE.search(p.stderr or "")
        if m is not None:
            native_n = int(m.group(1))
            if native_n != n:
                raise RuntimeError(
                    f"native prompt_tokens mismatch: renderer={n}, binary={native_n}"
                )
        return p.stdout.strip()
    return call


def make_shell_test_runner(repo_root: Path, test_cmd_template: str, timeout_s: int = 120):
    """Resolve the fixed operator test command once without shell=True or `{test}` substitution."""
    if not isinstance(test_cmd_template, str) or not test_cmd_template.strip():
        raise ValueError("test_cmd must be non-empty")
    if "{test}" in test_cmd_template:
        raise ValueError("`{test}` placeholder is forbidden in fixed single-command mode; use a fixed test script")
    argv = shlex.split(test_cmd_template)
    if not argv:
        raise ValueError("test_cmd resolved to empty argv")

    def _run_test(_test_name: str) -> Tuple[bool, str]:
        proc = subprocess.run(
            argv,
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        _run_test.last_returncode = int(proc.returncode)  # type: ignore[attr-defined]
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode == 0, combined

    _run_test.argv = tuple(argv)  # type: ignore[attr-defined]
    _run_test.command_str = test_cmd_template  # type: ignore[attr-defined]
    _run_test.last_returncode = None  # type: ignore[attr-defined]
    return _run_test


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run compacted repository bug-fixing agent with verified report.")
    ap.add_argument("--repo", required=True, help="Path to target repository checkout")
    ap.add_argument("--repo_name", default="", help="Display repository name (default: folder name)")
    ap.add_argument("--ticket", default="", help="Bug/feature ticket text (EN or JA; required unless --resume)")
    ap.add_argument("--lang", default="tsx", choices=("typescript", "tsx", "go", "python"))
    ap.add_argument("--preset", type=int, default=2048, choices=(1024, 2048))
    ap.add_argument("--max_steps", type=int, default=14)
    ap.add_argument("--report_lang", default="en", choices=("en", "ja"))
    ap.add_argument("--no_checklist", action="store_true", help="Disable auto multi-condition checklist")
    ap.add_argument("--infer_bin", default="./build_infer/infer")
    ap.add_argument("--model", required=True, help="Path to .safetensors checkpoint")
    ap.add_argument("--config", required=True, type=Path, help="Path to model config JSON")
    ap.add_argument("--vocab_dir", type=Path, default=ROOT / "vocab_10", help="Path to v10 vocab directory")
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--temp", type=float, default=0.0, help="Sampling temperature (forwarded as --temperature)")
    ap.add_argument("--infer_timeout", type=int, default=120, help="Per-call inference timeout in seconds")
    ap.add_argument("--test_cmd", required=True, help="Fixed test argv command (no shell interpolation or {test})")
    ap.add_argument("--test_timeout", type=int, default=120)
    ap.add_argument("--session_dir", type=Path, default=None, help="External session log directory (outside --repo)")
    ap.add_argument("--session_id", default="", help="Optional session identifier for persistence/recovery")
    ap.add_argument("--resume", action="store_true", help="Resume an existing session from --session_dir/--session_id")
    ap.add_argument("--expected_vocab_sha256", default="", help="Optional pinned SHA-256 of vocab.txt")
    ap.add_argument("--expected_merges_sha256", default="", help="Optional pinned SHA-256 of merges.txt")
    ap.add_argument("--verbose", action="store_true")
    return ap


def main(argv: Optional[list[str]] = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    repo_root = Path(args.repo).resolve()
    repo_name = args.repo_name or repo_root.name

    try:
        if not repo_root.is_dir():
            raise FileNotFoundError(f"target repo directory not found: {repo_root}")
        infer_bin = Path(args.infer_bin)
        if not infer_bin.is_file():
            raise FileNotFoundError(f"inference binary not found: {infer_bin}")

        cfg, count, asset_meta = verify_checkpoint_and_assets(
            Path(args.model),
            args.config,
            args.vocab_dir,
            preset=args.preset,
            max_new_tokens=args.max_new_tokens,
            expected_vocab_sha256=args.expected_vocab_sha256,
            expected_merges_sha256=args.expected_merges_sha256,
        )
        if cfg["vocab_size"] != V10_VOCAB_SIZE or not 0 < args.max_new_tokens < args.preset <= cfg["max_seq_len"]:
            ap.error("model and requested context disagree")

        test_runner = make_shell_test_runner(repo_root, args.test_cmd, args.test_timeout)
        model_fn = make_infer_model_fn(
            infer_bin,
            args.model,
            args.max_new_tokens,
            args.temp,
            config=args.config,
            vocab_dir=args.vocab_dir,
            preset=args.preset,
            count=count,
            timeout=args.infer_timeout,
        )

        store: Optional[SessionStore] = None
        tmp_session_ctx = None
        if args.resume:
            if args.session_dir is None or not args.session_id:
                raise ValueError("--resume requires both --session_dir and --session_id")
            store = SessionStore(args.session_dir, repo_root=repo_root)
        else:
            if not (args.ticket and args.ticket.strip()):
                raise ValueError("--ticket is required unless --resume is specified")
            if args.session_dir is not None:
                store = SessionStore(args.session_dir, repo_root=repo_root)
            else:
                tmp_session_ctx = tempfile.TemporaryDirectory(prefix="agent_compaction_session_")
                store = SessionStore(Path(tmp_session_ctx.name), repo_root=repo_root)

        try:
            harness = CompactedRepoHarness(
                repo_root=repo_root,
                repo_name=repo_name,
                lang=args.lang,
                preset=args.preset,
                token_fn=count,
                reserve_output=args.max_new_tokens,
                required_tests=("required",),
                test_runner=test_runner,
                session_store=store,
                session_id=args.session_id or None,
                config_hash=asset_meta["config_sha256"],
                tokenizer_hashes=asset_meta["vocab_hashes"],
            )
            if args.resume:
                res = harness.resume(
                    session_id=args.session_id,
                    model_fn=model_fn,
                    max_steps=args.max_steps,
                    report_lang=args.report_lang,
                )
            else:
                res = harness.run(
                    ticket=args.ticket,
                    model_fn=model_fn,
                    max_steps=args.max_steps,
                    auto_checklist=not args.no_checklist,
                    report_lang=args.report_lang,
                )
        finally:
            if tmp_session_ctx is not None:
                tmp_session_ctx.cleanup()

    except (subprocess.TimeoutExpired, OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"Infrastructure failure: {exc}", file=sys.stderr)
        sys.exit(2)

    if args.verbose:
        for st in res.steps:
            print(f"[Step {st.step} | {st.prompt_tokens} tok] call={st.tool_call}\n  obs={st.observation[:220]}")
        print("-" * 60)

    print(res.final_report)
    sys.exit(0 if res.success else 1)


if __name__ == "__main__":
    main()
