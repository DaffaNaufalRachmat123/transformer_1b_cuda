#!/usr/bin/env python3
"""
train_pipeline.py — Auto-continue training pipeline (Pretrain → SFT → DPO)

Usage:
  # Full pipeline (auto-continue all stages):
  python3 scripts/train_pipeline.py --auto_continue --stages pretrain,sft,dpo [flags...]

  # Single stage only:
  python3 scripts/train_pipeline.py --stages sft --sft_lr 3e-5 --resume

  # Pretrain only (equivalent to running train_pretrain_cuda directly):
  python3 scripts/train_pipeline.py --stages pretrain --batch_size 24 --lr 1.4e-4

Environment auto-detection:
  - Kaggle:  /kaggle/working present → uses Kaggle paths, DDP x2
  - Colab:   /content present → uses Colab paths, single GPU
  - Local:   falls back to cwd
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def detect_min_vram_mib():
    """Return smallest GPU total VRAM in MiB via nvidia-smi, or 0 if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, text=True, timeout=5,
        )
        vals = [int(x.strip()) for x in out.strip().splitlines() if x.strip().isdigit()]
        return min(vals) if vals else 0
    except Exception:
        return 0


def detect_environment():
    if os.path.exists("/kaggle/working"):
        return "kaggle"
    elif os.path.exists("/content"):
        return "colab"
    return "local"


def find_work_dir(_env):
    """Always anchor to the repository containing this script."""
    return str(Path(__file__).resolve().parent.parent)


def checkpoint_exists(ckpt_dir, pattern):
    return any(Path(ckpt_dir).glob(pattern))


def _step_num(path: Path) -> int:
    m = re.search(r"step(\d+)", path.name)
    return int(m.group(1)) if m else -1


def run_stage(cmd, cwd, env_vars, stage_name):
    """Run a training stage, streaming output. Returns exit code."""
    print(f"\n{'='*60}")
    print(f"  [{stage_name}] Starting...")
    print(f"  CMD: {' '.join(cmd[:8])}...")
    print(f"{'='*60}\n")

    proc_env = os.environ.copy()
    proc_env.update(env_vars)

    full_cmd = (["stdbuf", "-oL"] + cmd) if shutil.which("stdbuf") else cmd
    proc = subprocess.Popen(
        full_cmd,
        cwd=cwd,
        env=proc_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=0,
    )

    try:
        for raw in iter(proc.stdout.readline, b""):
            print(raw.decode("utf-8", errors="replace"), end="", flush=True)
    except KeyboardInterrupt:
        proc.terminate()
        print(f"\n[{stage_name}] Interrupted by user (Ctrl+C).")
        proc.wait()
        return -1

    proc.wait()
    rc = proc.returncode

    if rc == 0:
        print(f"\n[{stage_name}] Completed successfully.")
    elif rc == 2:
        print(f"\n[{stage_name}] CUDA OOM — reduce batch size and retry.")
    else:
        print(f"\n[{stage_name}] Failed with exit code {rc}.")

    return rc


_KNOWN_CURRICULUM_PRESETS = {
    "100b": [4096, 8192, 16384, 32768, 4096],
    "180b_128k": [4096, 8192, 16384, 32768, 65536, 131072, 16384, 131072],
    "240b_128k": [4096, 8192, 16384, 32768, 65536, 131072, 16384, 131072],
    "260b_128k": [4096, 8192, 16384, 32768, 65536, 131072, 16384, 131072],
}


def build_pretrain_cmd(args, _env):
    curr_low = (args.curriculum or '').strip().lower()
    if curr_low and ':' not in curr_low and curr_low not in _KNOWN_CURRICULUM_PRESETS:
        raise ValueError(f'unknown --curriculum preset: {args.curriculum!r}')
    if curr_low == '260b_128k':
        if int(args.max_tokens) != 260_000_000_000:
            raise ValueError('full 260b_128k requires 260B; use a custom schedule for smoke tests')
        if int(args.seq) != 4096:
            raise ValueError('initial batch reference must use 4096 slots per sample')

    # Resolve architecture context limit (built-in ModelConfig default is 32768 when --arch_config is empty).
    # Resolve relative paths against work_dir FIRST before falling back to CWD.
    arch_max = 32768
    arch_cfg = getattr(args, 'arch_config', '') or ''
    if arch_cfg:
        base_dir = Path(getattr(args, 'work_dir', '') or Path(__file__).resolve().parent.parent)
        arch_p = Path(arch_cfg)
        if not arch_p.is_absolute():
            cand_wd = base_dir / arch_cfg
            arch_p = cand_wd if cand_wd.is_file() else arch_p
        if not arch_p.is_file():
            raise ValueError(f'arch_config not found: {arch_cfg}')
        arch_obj = json.loads(arch_p.read_text(encoding='utf-8'))
        arch_max = int(arch_obj.get('max_seq_len', 32768))

    if int(args.seq) <= 0 or int(args.seq) > arch_max:
        raise ValueError(f'--seq {args.seq} exceeds arch max_seq_len {arch_max}')
    if curr_low.endswith('_128k') and arch_max < 131072:
        raise ValueError(
            f'{args.curriculum} requires arch max_seq_len >= 131072 (got {arch_max} from {arch_cfg or "built-in default"})'
        )
    if curr_low == '100b' and arch_max < 32768:
        raise ValueError(
            f'{args.curriculum} requires arch max_seq_len >= 32768 (got {arch_max} from {arch_cfg or "built-in default"})'
        )
    phase_seqs: list[int] = []
    if curr_low in _KNOWN_CURRICULUM_PRESETS:
        phase_seqs = list(_KNOWN_CURRICULUM_PRESETS[curr_low])
    elif ':' in curr_low:
        for entry in curr_low.split(','):
            entry = entry.strip()
            if not entry or ':' not in entry:
                raise ValueError(f'invalid --curriculum entry: {entry!r}')
            seq_str = entry.split(':', 1)[0].strip()
            if not seq_str.isdigit() or int(seq_str) <= 0:
                raise ValueError(f'invalid seq_len in --curriculum entry: {entry!r}')
            seq_val = int(seq_str)
            if seq_val > arch_max:
                raise ValueError(
                    f'curriculum seq_len={seq_str} exceeds arch max_seq_len={arch_max} ({arch_cfg or "built-in default"})'
                )
            phase_seqs.append(seq_val)
    else:
        phase_seqs = [int(args.seq)]

    # PLAN_05 validation of opt-in numeric ranges and strict global batch divisibility across all phases
    h2d_slot_kb = int(getattr(args, "h2d_slot_kb", 256))
    h2d_slots = int(getattr(args, "h2d_slots", 8))
    bench_warmup = int(getattr(args, "bench_warmup", 20))
    bench_steps = int(getattr(args, "bench_steps", 0))
    if h2d_slot_kb <= 0:
        raise ValueError(f'--h2d_slot_kb must be > 0, got {h2d_slot_kb}')
    if not (1 <= h2d_slots <= 64):
        raise ValueError(f'--h2d_slots must be in [1, 64], got {h2d_slots}')
    if bench_warmup < 0:
        raise ValueError(f'--bench_warmup must be >= 0, got {bench_warmup}')
    if bench_steps < 0:
        raise ValueError(f'--bench_steps must be >= 0, got {bench_steps}')
    if getattr(args, "bench_events", False) and not getattr(args, "bench_jsonl", ""):
        raise ValueError('--bench_events requires --bench_jsonl')
    if getattr(args, "strict_global_batch", False) and int(args.global_batch_tokens) > 0:
        world = int(args.num_gpus) if args.ddp else 1
        ref_b = int(args.batch_size)
        ref_s = phase_seqs[0]
        cur_b = ref_b
        seq_switch_b = int(os.environ.get("TW_SEQ_SWITCH_BATCH", "0") or "0")
        for idx, ps in enumerate(phase_seqs):
            if idx > 0 and ps != phase_seqs[idx - 1]:
                cur_b = max(1, seq_switch_b) if seq_switch_b > 0 else max(1, (ref_b * ref_s) // ps)
            micro = world * cur_b * ps
            if int(args.global_batch_tokens) % micro != 0:
                raise ValueError(
                    f'--strict_global_batch violated at phase {idx} (seq={ps}, batch={cur_b}, world={world}): '
                    f'global_batch_tokens={args.global_batch_tokens} % {micro} != 0'
                )
    cmd = [
        "./build/train_pretrain_cuda",
        "--data_dir", args.data_dir,
        "--vocab_dir", args.vocab_dir,
        "--checkpoint_dir", args.checkpoint_dir,
        "--batch_size", str(args.batch_size),
        "--seq", str(args.seq),
        "--max_tokens", str(args.max_tokens),
        "--lr", str(args.lr),
        "--save_every", str(args.save_every),
        "--log_every", str(args.log_every),
        "--grad_clip", str(args.grad_clip),
        "--safety", args.safety,
        "--optimizer", args.optimizer,
        "--lr_schedule", args.lr_schedule,
        "--grad_ckpt", args.grad_ckpt,
        "--ce_chunk_size", str(args.ce_chunk_size),
        "--z_loss", str(args.z_loss),
    ]
    if args.loss_scale > 0:
        cmd += ["--loss_scale", str(args.loss_scale)]
    if args.global_batch_tokens > 0:
        cmd += ["--global_batch_tokens", str(args.global_batch_tokens)]
    if args.curriculum:
        cmd += ["--curriculum", args.curriculum]
    if args.fp8:
        cmd += ["--fp8"]
    if args.upload_on_phase_end:
        cmd += ["--upload_on_phase_end"]
    if args.vram_probe_on_switch:
        cmd += ["--vram_probe_on_switch"]
    if args.arch_config:
        cmd += ["--arch_config", args.arch_config]
    if args.bpe and Path(args.bpe).exists():
        cmd += ["--bpe", args.bpe]
    if args.upload_every > 0:
        cmd += ["--upload_every", str(args.upload_every)]
    if args.upload_script:
        cmd += ["--upload_script", args.upload_script]
    if args.eval_every_tokens > 0:
        cmd += ["--eval_every_tokens", str(args.eval_every_tokens)]
    if args.eval_infer_bin:
        cmd += ["--eval_infer_bin", args.eval_infer_bin]
    should_resume = args.resume or (
        not args.no_skip_done and checkpoint_exists(args.checkpoint_dir, "train_state.txt")
    )
    if should_resume:
        cmd += ["--resume"]
    if args.ddp:
        cmd += ["--ddp", "--num_gpus", str(args.num_gpus)]
    # BUG-09: Forward seed end-to-end to C++/CUDA trainer for weights, data sampling & shuffle!
    if hasattr(args, "seed") and args.seed is not None:
        cmd += ["--seed", str(args.seed)]
    if getattr(args, "clkt_manifest", ""):
        cmd += ["--clkt_manifest", args.clkt_manifest]
    if getattr(args, "clkt_eval_probes", ""):
        cmd += ["--clkt_eval_probes", args.clkt_eval_probes]
    if getattr(args, "clkt_eval_unseen", ""):
        cmd += ["--clkt_eval_unseen", args.clkt_eval_unseen]
    if getattr(args, "clkt_eval_out", ""):
        cmd += ["--clkt_eval_out", args.clkt_eval_out]
    # PLAN_05 opt-in throughput & benchmark flags (all default OFF; omitted unless requested)
    if getattr(args, "reuse_host_buffers", False):
        cmd += ["--reuse_host_buffers"]
    if getattr(args, "strict_global_batch", False):
        cmd += ["--strict_global_batch"]
    if getattr(args, "bench_jsonl", ""):
        cmd += ["--bench_jsonl", args.bench_jsonl]
    if bench_warmup != 20:
        cmd += ["--bench_warmup", str(bench_warmup)]
    if bench_steps > 0:
        cmd += ["--bench_steps", str(bench_steps)]
    if getattr(args, "bench_replay_sig", ""):
        cmd += ["--bench_replay_sig", args.bench_replay_sig]
    if getattr(args, "bench_events", False):
        cmd += ["--bench_events"]
    if getattr(args, "h2d_split_oversize", False):
        cmd += ["--h2d_split_oversize"]
    if h2d_slot_kb != 256:
        cmd += ["--h2d_slot_kb", str(h2d_slot_kb)]
    if h2d_slots != 8:
        cmd += ["--h2d_slots", str(h2d_slots)]
    if getattr(args, "h2d_stats", False):
        cmd += ["--h2d_stats"]
    if getattr(args, "enable_token_cache", False):
        cmd += ["--enable_token_cache"]
    if args.ddp and getattr(args, "ddp_event_handoff", False):
        cmd += ["--ddp_event_handoff"]
    return cmd


def build_sft_cmd(args, _env):
    base_model = args.sft_base_model
    if not base_model:
        final = Path(args.checkpoint_dir) / "ckpt_pretrain_final.safetensors"
        latest = Path(args.checkpoint_dir) / "ckpt_pretrain.safetensors"
        if final.exists():
            base_model = str(final)
        elif latest.exists():
            base_model = str(latest)
        else:
            print("[SFT] ERROR: No pretrained model found. Run pretrain first.")
            return None

    cmd = [
        "./build/train_sft_cuda",
        "--stage", "2",
        "--sft_dir", args.sft_dir,
        "--vocab_dir", args.vocab_dir,
        "--checkpoint_dir", args.checkpoint_dir,
        "--base_model", base_model,
        "--batch_size", str(args.sft_batch_size),
        "--max_seq", str(args.sft_max_seq),
        "--epochs", str(args.sft_epochs),
        "--lr", str(args.sft_lr),
        "--warmup", str(args.sft_warmup),
        "--grad_clip", str(args.sft_grad_clip),
        "--save_every", str(args.sft_save_every),
        "--log_every", str(args.log_every),
    ]
    if args.arch_config:
        cmd += ["--arch_config", args.arch_config]
    if args.bpe and Path(args.bpe).exists():
        cmd += ["--bpe", args.bpe]
    if args.sft_max_steps > 0:
        cmd += ["--max_steps", str(args.sft_max_steps)]
    sft_ce_chunk = int(getattr(args, "sft_ce_chunk", 0))
    if sft_ce_chunk < 0:
        raise ValueError(f"--sft_ce_chunk must be >= 0 (got {sft_ce_chunk})")
    if sft_ce_chunk > 0:
        cmd += ["--sft_ce_chunk", str(sft_ce_chunk)]
    if args.sft_upload_every > 0:
        cmd += ["--sft_upload_every", str(args.sft_upload_every)]
    elif args.upload_every > 0:
        cmd += ["--upload_every", str(args.upload_every)]
    if args.upload_script:
        cmd += ["--upload_script", args.upload_script]
    should_resume = args.resume or (
        not args.no_skip_done and checkpoint_exists(args.checkpoint_dir, "train_state_sft.txt")
    )
    if should_resume:
        cmd += ["--resume"]
    if args.ddp:
        cmd += ["--ddp", "--num_gpus", str(args.num_gpus)]
        if getattr(args, "ddp_event_handoff", False):
            cmd += ["--ddp_event_handoff"]
    return cmd


def build_dpo_cmd(args, _env):
    base_model = args.dpo_base_model
    if not base_model:
        sft_final = Path(args.checkpoint_dir) / "ckpt_sft_final.safetensors"
        if sft_final.exists():
            base_model = str(sft_final)
        else:
            sft_periodic = Path(args.checkpoint_dir) / "ckpt_sft.safetensors"
            sft_ckpts = sorted(
                Path(args.checkpoint_dir).glob("ckpt_sft_step*.safetensors"),
                key=_step_num,
            )
            if sft_periodic.exists():
                base_model = str(sft_periodic)
            elif sft_ckpts:
                base_model = str(sft_ckpts[-1])
            else:
                print("[DPO] ERROR: No SFT model found. Run SFT first.")
                return None

    ref_model = args.dpo_ref_model or base_model

    cmd = [
        "./build/train_sft_cuda",
        "--stage", "3",
        "--dpo_dir", args.dpo_dir,
        "--vocab_dir", args.vocab_dir,
        "--checkpoint_dir", args.checkpoint_dir,
        "--base_model", base_model,
        "--batch_size", str(args.dpo_batch_size),
        "--max_seq", str(args.dpo_max_seq),
        "--epochs", str(args.dpo_epochs),
        "--lr", str(args.dpo_lr),
        "--dpo_beta", str(args.dpo_beta),
        "--dpo_max_margin", str(args.dpo_max_margin),
        "--warmup", str(args.dpo_warmup),
        "--grad_clip", str(args.dpo_grad_clip),
        "--save_every", str(args.dpo_save_every),
        "--log_every", str(args.log_every),
    ]
    if ref_model:
        cmd += ["--ref_model", ref_model]
    if args.arch_config:
        cmd += ["--arch_config", args.arch_config]
    if args.bpe and Path(args.bpe).exists():
        cmd += ["--bpe", args.bpe]
    if args.dpo_max_steps > 0:
        cmd += ["--max_steps", str(args.dpo_max_steps)]
    if getattr(args, "dpo_ref_cache", False):
        cmd += ["--dpo_ref_cache"]
    if args.dpo_upload_every > 0:
        cmd += ["--dpo_upload_every", str(args.dpo_upload_every)]
    elif args.upload_every > 0:
        cmd += ["--upload_every", str(args.upload_every)]
    if args.upload_script:
        cmd += ["--upload_script", args.upload_script]
    should_resume = args.resume or (
        not args.no_skip_done and checkpoint_exists(args.checkpoint_dir, "train_state_dpo.txt")
    )
    if should_resume:
        cmd += ["--resume"]
    if args.ddp:
        cmd += ["--ddp", "--num_gpus", str(args.num_gpus)]
        if getattr(args, "ddp_event_handoff", False):
            cmd += ["--ddp_event_handoff"]
    return cmd


_OP_BOOL_FLAGS = frozenset((
    "--resume", "--dry_run", "--upload_on_phase_end", "--vram_probe_on_switch",
    "--bench_events", "--h2d_stats",
))
_OP_VALUE_FLAGS = frozenset((
    "--checkpoint_dir", "--log_every", "--save_every", "--upload_every",
    "--upload_script", "--run_json", "--eval_infer_bin", "--clkt_eval_out",
    "--bench_jsonl", "--bench_replay_sig", "--bench_warmup", "--bench_steps",
))


def canonical_experiment_cli(cmd: list[str]) -> list[str]:
    """BUG-28: Strip operational/runtime flags (like --resume) so experiment fingerprint is invariant."""
    out: list[str] = []
    i = 0
    while i < len(cmd):
        tok = cmd[i]
        if tok in _OP_BOOL_FLAGS:
            i += 1
            continue
        if tok in _OP_VALUE_FLAGS:
            i += 2
            continue
        out.append(tok)
        i += 1
    return out


def stage_already_done(
    ckpt_dir,
    stage,
    expected_fingerprint="",
    require_clkt_gate=False,
    eval_out_dir=None,
    require_unseen=False,
):
    """Check if a stage's final checkpoint exists, matches experiment fingerprint, and passes CLKT gate (BUG-28 / PLAN_03)."""
    patterns = {
        "pretrain": "ckpt_pretrain_final.safetensors",
        "sft": "ckpt_sft_final.safetensors",
        "dpo": "ckpt_dpo_final.safetensors",
    }
    p = patterns.get(stage)
    if not p:
        return False
    ckpt_path = Path(ckpt_dir) / p
    if not ckpt_path.is_file() or ckpt_path.stat().st_size == 0:
        return False
    if expected_fingerprint:
        fp_file = Path(ckpt_dir) / f"run_fingerprint_{stage}.txt"
        if not fp_file.exists():
            return False
        if fp_file.read_text(encoding="utf-8").strip() != expected_fingerprint:
            return False
    if require_clkt_gate and stage == "pretrain":
        gate_file = Path(ckpt_dir) / "clkt_gate_final.txt"
        if not gate_file.is_file():
            return False
        gate_kv = {}
        for ln in gate_file.read_text(encoding="utf-8").splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                gate_kv[k.strip()] = v.strip()
        if gate_kv.get("status") != "passed" or gate_kv.get("rc") != "0":
            return False

        repo_root = Path(__file__).resolve().parent.parent
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from llm_data_pipeline.common.clkt_schema import file_sha256

        ckpt_sha = file_sha256(ckpt_path)
        if gate_kv.get("checkpoint_sha256") and gate_kv["checkpoint_sha256"] != ckpt_sha:
            return False

        # Locate the gate report (summary.json) and raw matching outputs for the current checkpoint fingerprint.
        # When gate_kv explicitly records out_dir, treat it as authoritative (never silently fall back
        # to stale directories if that report was deleted!).
        cand_dirs: list[Path] = []
        if gate_kv.get("out_dir"):
            od = Path(gate_kv["out_dir"])
            if od.is_absolute():
                cand_dirs.append(od)
            else:
                cand_dirs.append(repo_root / od)
                cand_dirs.append(Path(ckpt_dir) / od)
        else:
            if eval_out_dir:
                eo = Path(eval_out_dir)
                cand_dirs.append(eo / "final")
                cand_dirs.append(eo)
            cand_dirs.append(Path(ckpt_dir) / "clkt_eval_final")

        report_dir = None
        for d in cand_dirs:
            sp = d / "summary.json"
            if sp.is_file() and sp.stat().st_size > 0:
                report_dir = d
                break
        if report_dir is None:
            return False

        try:
            summary = json.loads((report_dir / "summary.json").read_text(encoding="utf-8"))
        except Exception:
            return False
        if (
            summary.get("gate_status") != "passed"
            or int(summary.get("gate_exit_code", -1)) != 0
            or summary.get("technical_ok") is not True
        ):
            return False

        meta = summary.get("meta") or {}
        rep_ckpt_sha = meta.get("checkpoint_sha256") or summary.get("checkpoint_sha256")
        if not rep_ckpt_sha or str(rep_ckpt_sha) != ckpt_sha:
            return False

        # Verify summary.json grader_version matches LIVE eval_crosslingual_transfer.GRADER_VERSION (P3-M9)
        scripts_dir = str(repo_root / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        from eval_crosslingual_transfer import GRADER_VERSION as LIVE_GRADER_VERSION

        expected_grader = summary.get("grader_version") or meta.get("grader_version")
        if expected_grader != LIVE_GRADER_VERSION:
            return False

        def _validate_jsonl_artifact(
            path: Path, expected_key: str | None, expected_rows: int | None = None
        ) -> bool:
            if not path.is_file() or path.stat().st_size == 0:
                return False
            count = 0
            try:
                for ln in path.read_text(encoding="utf-8").splitlines():
                    if not ln.strip():
                        continue
                    row = json.loads(ln)
                    if expected_key and row.get("eval_cache_key") != expected_key:
                        return False
                    if row.get("grader_version") and row.get("grader_version") != LIVE_GRADER_VERSION:
                        return False
                    if row.get("status") != "ok":
                        return False
                    if row.get("invalid") or row.get("answer_in_prompt"):
                        return False
                    count += 1
            except Exception:
                return False
            if count <= 0:
                return False
            if expected_rows is not None and expected_rows > 0 and count != expected_rows:
                return False
            return True

        comp = (summary.get("health") or {}).get("completeness") or {}
        exp_probe_n = (comp.get("probes") or {}).get("expected_count")
        exp_unseen_n = (comp.get("unseen") or {}).get("expected_count")
        pred_path = report_dir / "predictions.jsonl"
        mat_path = report_dir / "matrix.csv"
        if not _validate_jsonl_artifact(pred_path, meta.get("eval_cache_key"), exp_probe_n):
            return False
        if not mat_path.is_file() or mat_path.stat().st_size == 0:
            return False
        mat_lines = [ln for ln in mat_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if len(mat_lines) < 31:
            return False

        need_unseen = bool(
            require_unseen
            or meta.get("unseen")
            or (meta.get("artifacts") or {}).get("unseen_predictions")
            or summary.get("unseen_control") is not None
        )
        if need_unseen:
            upath = report_dir / "unseen_predictions.jsonl"
            if not _validate_jsonl_artifact(upath, meta.get("unseen_eval_cache_key"), exp_unseen_n):
                return False

        mc_sum = summary.get("mc_summary")
        if mc_sum is not None or (meta.get("artifacts") or {}).get("mc_scores"):
            mc_path = report_dir / "mc_scores.jsonl"
            exp_mc_n = ((mc_sum or {}).get("completeness") or {}).get("expected_count") if isinstance(mc_sum, dict) else None
            if not _validate_jsonl_artifact(mc_path, meta.get("mc_eval_cache_key"), exp_mc_n):
                return False
            if isinstance(mc_sum, dict) and not mc_sum.get("complete", False):
                return False
    return True


def write_pipeline_run_json(args, cmd, work_dir, stage, run_json_path):
    """P0.05 / P4.02 / BUG-28 / BUG-29: emit reproducible run.json with operational flags separated from fingerprint."""
    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    from llm_data_pipeline.common.clkt_schema import (
        SCHEMA_VERSION,
        collect_tw_overrides,
        compute_run_fingerprint,
        file_sha256,
    )

    def _r(p):
        if not p:
            return None
        pp = Path(p)
        return pp if pp.is_absolute() else (Path(work_dir) / pp)

    git_rev = "unknown"
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(work_dir), capture_output=True, text=True, timeout=5)
        if r.returncode == 0:
            git_rev = r.stdout.strip()
    except Exception:
        pass

    vocab_dir = _r(args.vocab_dir)
    bpe_path = _r(args.bpe)
    arch_path = _r(args.arch_config)
    arch_max_seq_len = None
    if arch_path and arch_path.is_file():
        try:
            arch_max_seq_len = int(json.loads(arch_path.read_text(encoding="utf-8")).get("max_seq_len", 0)) or None
        except Exception:
            arch_max_seq_len = None
    manifest_path = _r(getattr(args, "clkt_manifest", ""))
    probes_path = _r(getattr(args, "clkt_eval_probes", ""))
    unseen_path = _r(getattr(args, "clkt_eval_unseen", ""))
    diag_no_eval = bool(getattr(args, "diagnostic_no_eval", False))
    promotable = bool((not diag_no_eval) and (not manifest_path or (probes_path and unseen_path)))

    experiment_identity = {
        "schema_version": SCHEMA_VERSION,
        "stage": stage,
        "git_revision": git_rev,
        "data_dir": str(args.data_dir).replace("\\", "/"),
        "vocab_dir": str(args.vocab_dir).replace("\\", "/"),
        "vocab_sha256": file_sha256(vocab_dir / "vocab.txt") if vocab_dir else None,
        "merges_sha256": file_sha256(vocab_dir / "merges.txt") if vocab_dir else None,
        "bpe_sha256": file_sha256(bpe_path) if bpe_path else None,
        "arch_config": str(args.arch_config).replace("\\", "/"),
        "arch_config_sha256": file_sha256(arch_path) if arch_path else None,
        "arch_max_seq_len": arch_max_seq_len,
        "clkt_manifest": str(getattr(args, "clkt_manifest", "") or "").replace("\\", "/") or None,
        "clkt_manifest_sha256": file_sha256(manifest_path) if manifest_path else None,
        "clkt_eval_probes_sha256": file_sha256(probes_path) if (probes_path and probes_path.is_file()) else None,
        "clkt_eval_unseen_sha256": file_sha256(unseen_path) if (unseen_path and unseen_path.is_file()) else None,
        "max_tokens": args.max_tokens,
        "curriculum": (
            args.curriculum.strip().lower()
            if (args.curriculum or "").strip().lower() in _KNOWN_CURRICULUM_PRESETS
            else args.curriculum
        ),
        "ref_batch_size": int(args.batch_size),
        "ref_seq_len": int(args.seq),
        "global_batch_tokens": int(args.global_batch_tokens),
        "lr_schedule": args.lr_schedule,
        "seed": getattr(args, "seed", 42),
        "world_size": args.num_gpus if args.ddp else 1,
        "canonical_experiment_cli": canonical_experiment_cli(cmd),
        "tw_weight_overrides": collect_tw_overrides(),
        "token_count_mode": "tokenizer_manifest" if manifest_path else "byte_estimate",
    }
    exp_fp = compute_run_fingerprint(experiment_identity)
    def _portable_str(p):
        if not p:
            return None
        pp = Path(p)
        try:
            return str(pp.resolve().relative_to(Path(work_dir).resolve())).replace("\\", "/")
        except Exception:
            return str(p).replace("\\", "/")

    payload = dict(experiment_identity)
    payload.update({
        "checkpoint_dir": _portable_str(args.checkpoint_dir),
        "native_curriculum_meta": _portable_str(Path(args.checkpoint_dir) / "curriculum_run_meta.json"),
        "clkt_eval_probes": _portable_str(getattr(args, "clkt_eval_probes", "")),
        "clkt_eval_unseen": _portable_str(getattr(args, "clkt_eval_unseen", "")),
        "clkt_eval_out": _portable_str(getattr(args, "clkt_eval_out", "")),
        "diagnostic_no_eval": diag_no_eval,
        "promotable": promotable,
        "resume_enabled": "--resume" in cmd,
        "effective_cli": cmd,
        "experiment_fingerprint": exp_fp,
        "config_fingerprint": exp_fp,
    })
    out = Path(run_json_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def main():
    parser = argparse.ArgumentParser(
        description="Tier A 1.37B Training Pipeline (Pretrain -> SFT -> DPO)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # ─── Pipeline control ───────────────────────────────────────────────
    parser.add_argument("--auto_continue", action="store_true",
                        help="(Compat flag) run listed stages in sequence")
    parser.add_argument("--stages", default="pretrain,sft",
                        help="Comma-separated stages to run [pretrain,sft]")
    parser.add_argument("--skip_done", action="store_true", default=True,
                        help="Skip stages that have *_final.safetensors (default: True)")
    parser.add_argument("--no_skip_done", action="store_true",
                        help="Do NOT skip stages that already have *_final.safetensors")
    parser.add_argument("--resume", action="store_true",
                        help="Resume each stage from its checkpoint")

    # ─── Common flags ───────────────────────────────────────────────────
    parser.add_argument("--work_dir", default="",
                        help="Working directory (defaults to repo root)")
    parser.add_argument("--checkpoint_dir", default="checkpoints")
    parser.add_argument("--vocab_dir", default="vocab_10")
    parser.add_argument("--bpe", default="bpe_v10.bin")
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--upload_every", type=int, default=0)
    parser.add_argument("--upload_script", default="")
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--num_gpus", type=int, default=2)

    # ─── Pretrain flags (Tier A 1.37B defaults) ─────────────────────────
    parser.add_argument("--data_dir", default="data/corpus_180b_6lang")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--seq", "--max_seq", dest="seq", type=int, default=4096,
                        help="Pretrain sequence length (--seq or --max_seq) [4096]")
    parser.add_argument("--max_tokens", type=int, default=180_000_000_000)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--grad_clip", type=float, default=0.5)
    parser.add_argument("--loss_scale", type=float, default=0.0,
                        help="Manual FP16 loss scale (0 = auto / disabled on BF16)")
    parser.add_argument("--safety", default="light")
    parser.add_argument("--optimizer", default="muon", choices=["muon", "adamw"])
    parser.add_argument("--lr_schedule", default="wsd", choices=["wsd", "cosine"])
    parser.add_argument("--curriculum", default="", help="Curriculum preset or spec (e.g. 180b_128k)")
    parser.add_argument("--global_batch_tokens", type=int, default=262144)
    parser.add_argument("--grad_ckpt", default="auto")
    parser.add_argument("--ce_chunk_size", type=int, default=2048)
    parser.add_argument("--z_loss", type=float, default=1e-4)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--upload_on_phase_end", action="store_true")
    parser.add_argument("--vram_probe_on_switch", action="store_true")
    parser.add_argument("--save_every", type=int, default=500)
    parser.add_argument("--eval_every_tokens", type=int, default=200_000_000)
    parser.add_argument("--eval_infer_bin", default="./build_infer/infer")
    parser.add_argument("--arch_config", default="config_1b.json",
                        help="architecture JSON [config_1b.json]")
    parser.add_argument("--clkt_manifest", default="",
                        help="CLKT 5D manifest JSON path (enables CLKT budget/audit gate)")
    parser.add_argument("--clkt_eval_probes", default="",
                        help="Optional CLKT dev probes JSONL for phase-end evaluation")
    parser.add_argument("--clkt_eval_unseen", default="",
                        help="Optional CLKT unseen control JSONL for phase-end evaluation")
    parser.add_argument("--clkt_eval_out", default="",
                        help="CLKT phase-end eval output root (required for promotable CLKT runs)")
    parser.add_argument("--diagnostic_no_eval", action="store_true",
                        help="Explicit non-promotable diagnostic CLKT run without eval probes/unseen (BUG-29)")
    parser.add_argument("--run_json", default="",
                        help="Path to write reproducible run.json before trainer launch (P0.05)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true",
                        help="Validate config, write run.json, print effective CLI without launching")
    # ─── PLAN_05 opt-in throughput & benchmark flags (all default OFF) ──
    parser.add_argument("--reuse_host_buffers", action="store_true",
                        help="Opt-in: hoist & reuse per-micro host vectors in pretrain")
    parser.add_argument("--strict_global_batch", action="store_true",
                        help="Opt-in: reject global_batch_tokens %% (world*B*S) != 0")
    parser.add_argument("--bench_jsonl", default="",
                        help="Opt-in: emit per-rank attempt & window_summary JSONL")
    parser.add_argument("--bench_replay_sig", default="",
                        help="Opt-in: emit separate replay signature JSONL")
    parser.add_argument("--bench_warmup", type=int, default=20,
                        help="Accepted warmup updates before timed benchmark window [20]")
    parser.add_argument("--bench_steps", type=int, default=0,
                        help="Stop after N measured accepted updates (0=budget) [0]")
    parser.add_argument("--bench_events", action="store_true",
                        help="Opt-in: record per-stage CUDA events (off for wall-clock comparison)")
    parser.add_argument("--h2d_split_oversize", action="store_true",
                        help="Opt-in: split oversize H2D uploads across pinned ring slots")
    parser.add_argument("--h2d_slot_kb", type=int, default=256,
                        help="Pinned H2D ring slot size in KiB [256]")
    parser.add_argument("--h2d_slots", type=int, default=8,
                        help="Pinned H2D ring slot count [8]")
    parser.add_argument("--h2d_stats", action="store_true",
                        help="Opt-in: print H2D upload counters at exit")
    parser.add_argument("--enable_token_cache", action="store_true",
                        help="Opt-in: producer-local bounded token cache in PretrainDataset")
    parser.add_argument("--ddp_event_handoff", action="store_true",
                        help="Opt-in: event-ordered compute<->NCCL handoff in DDP")

    # ─── SFT flags ──────────────────────────────────────────────────────
    parser.add_argument("--sft_dir", default="sft_train_data")
    parser.add_argument("--sft_lr", type=float, default=2e-5)
    parser.add_argument("--sft_epochs", type=int, default=2)
    parser.add_argument("--sft_batch_size", type=int, default=4)
    parser.add_argument("--sft_max_seq", type=int, default=1024)
    parser.add_argument("--sft_warmup", type=int, default=200)
    parser.add_argument("--sft_grad_clip", type=float, default=1.0)
    parser.add_argument("--sft_save_every", type=int, default=1000)
    parser.add_argument("--sft_upload_every", type=int, default=0,
                        help="Upload SFT checkpoint every N steps [0=use --upload_every]")
    parser.add_argument("--sft_max_steps", type=int, default=-1)
    parser.add_argument("--sft_ce_chunk", type=int, default=0,
                        help="Opt-in: chunked LM-head/CE rows for SFT (0=unchunked) [0]")
    parser.add_argument("--sft_base_model", default="",
                        help="Override base model for SFT (default: auto from pretrain)")

    # ─── DPO flags ──────────────────────────────────────────────────────
    parser.add_argument("--dpo_dir", default="dpo_train_data")
    parser.add_argument("--dpo_lr", type=float, default=5e-6)
    parser.add_argument("--dpo_beta", type=float, default=0.1)
    parser.add_argument("--dpo_epochs", type=int, default=1)
    parser.add_argument("--dpo_batch_size", type=int, default=2)
    parser.add_argument("--dpo_max_seq", type=int, default=1024)
    parser.add_argument("--dpo_warmup", type=int, default=50)
    parser.add_argument("--dpo_grad_clip", type=float, default=1.0)
    parser.add_argument("--dpo_max_margin", type=float, default=4.0,
                        help="Clamp raw margin to [-M, M] to prevent over-optimization")
    parser.add_argument("--dpo_save_every", type=int, default=1000)
    parser.add_argument("--dpo_upload_every", type=int, default=0,
                        help="Upload DPO checkpoint every N steps [0=use --upload_every]")
    parser.add_argument("--dpo_max_steps", type=int, default=-1)
    parser.add_argument("--dpo_ref_cache", action="store_true",
                        help="Opt-in: bounded frozen DPO reference score cache [off]")
    parser.add_argument("--dpo_base_model", default="",
                        help="Override base model for DPO (default: auto from SFT)")
    parser.add_argument("--dpo_ref_model", default="",
                        help="Override reference model for DPO (default: SFT base_model)")

    args = parser.parse_args()

    # ─── Environment detection ──────────────────────────────────────────
    env = detect_environment()
    work_dir = args.work_dir or find_work_dir(env)

    print(f"╔══════════════════════════════════════════════════════════╗")
    print(f"║  Tier A 1.37B Training Pipeline — {env.upper():8s}               ║")
    print(f"║  Work dir: {work_dir:<44s}║")
    print(f"║  Stages:   {args.stages:<44s}║")
    print(f"╚══════════════════════════════════════════════════════════╝")

    if not os.path.isabs(args.checkpoint_dir):
        args.checkpoint_dir = os.path.join(work_dir, args.checkpoint_dir)
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    # Calibrated VRAM safety guard for Tier A 1.37B
    vram_mib = detect_min_vram_mib()
    if 0 < vram_mib < 18000:
        print(f"[VRAM-GUARD] WARN: Detected {vram_mib} MiB GPU — Tier A 1.37B requires >= 24 GB VRAM "
              "(use --grad_ckpt on and small batch sizes).")
        if args.sft_batch_size > 1:
            print(f"[VRAM-GUARD] Clamping --sft_batch_size {args.sft_batch_size} -> 1 for <=16 GB GPU")
            args.sft_batch_size = 1
        if args.dpo_batch_size > 1:
            print(f"[VRAM-GUARD] Clamping --dpo_batch_size {args.dpo_batch_size} -> 1 for <=16 GB GPU")
            args.dpo_batch_size = 1
    elif 18000 <= vram_mib < 28000:
        # 24 GB GPUs (RTX 3090 / 4090 / L4): Tier A 1.37B needs tight SFT/DPO batch caps
        if args.sft_max_seq >= 2048 and args.sft_batch_size > 1:
            print(f"[VRAM-GUARD] Clamping --sft_batch_size {args.sft_batch_size} -> 1 for 24 GB GPU @ max_seq={args.sft_max_seq}")
            args.sft_batch_size = 1
        elif args.sft_max_seq >= 1024 and args.sft_batch_size > 2:
            print(f"[VRAM-GUARD] Clamping --sft_batch_size {args.sft_batch_size} -> 2 for 24 GB GPU @ max_seq={args.sft_max_seq}")
            args.sft_batch_size = 2
        if args.dpo_max_seq >= 1024 and args.dpo_batch_size > 1:
            print(f"[VRAM-GUARD] Clamping --dpo_batch_size {args.dpo_batch_size} -> 1 for 24 GB GPU @ max_seq={args.dpo_max_seq}")
            args.dpo_batch_size = 1

    env_vars = {}
    if env == "kaggle":
        env_vars["NCCL_P2P_DISABLE"] = "1"

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    results = {}
    t_pipeline_start = time.time()

    # P4.02 / P1.04: Validate CLKT manifest consistency & leakage audit gate before launching
    if args.clkt_manifest:
        mpath = Path(args.clkt_manifest)
        if not mpath.is_absolute():
            mpath = Path(work_dir) / mpath
        if not mpath.is_file():
            print(f"[CLKT] ERROR: --clkt_manifest not found: {mpath}")
            sys.exit(1)
        mobj = json.loads(mpath.read_text(encoding="utf-8"))
        if mobj.get("executable") is False:
            print("[CLKT] ERROR: CLKT manifest is marked executable=false (compiled without shard validation); refusing to launch.")
            sys.exit(1)
        plan_tokens = int(mobj.get("total_tokens", 0))
        if plan_tokens > 0 and args.max_tokens != plan_tokens:
            # Reject silent 180B default conflict when running a 220B (or pilot) manifest
            print(
                f"[CLKT] ERROR: --max_tokens ({args.max_tokens}) conflicts with manifest "
                f"total_tokens ({plan_tokens}). Pass --max_tokens {plan_tokens} explicitly."
            )
            sys.exit(1)
        if mobj.get("curriculum") and not args.curriculum:
            args.curriculum = mobj["curriculum"]
        elif mobj.get("curriculum") and args.curriculum != mobj["curriculum"]:
            print(
                f"[CLKT] ERROR: --curriculum ({args.curriculum}) conflicts with manifest "
                f"curriculum ({mobj['curriculum']})."
            )
            sys.exit(1)
        # BUG-01 / BUG-17: Mandatory training-eligible & hash-fresh leakage audit + indexed shard check
        audit_report = mobj.get("leakage_audit_report")
        if not audit_report:
            print("[CLKT] ERROR: CLKT manifest is missing mandatory 'leakage_audit_report'; refusing to launch.")
            sys.exit(1)
        apath = Path(audit_report)
        if not apath.is_absolute():
            apath = Path(work_dir) / apath
        dpath = Path(args.data_dir)
        if not dpath.is_absolute():
            dpath = Path(work_dir) / dpath
        indexed_shards = mobj.get("indexed_shards") or []
        fact_shards = mobj.get("fact_shards") or []
        has_fact_budget = (
            bool(fact_shards)
            or any(
                int((ph.get("budget_tokens") or {}).get("facts", 0)) > 0
                for ph in (mobj.get("phases") or [])
                if isinstance(ph, dict)
            )
            or float((mobj.get("pilot_run") or {}).get("fact_budget_pct", 0.0)) > 0.0
        )
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from audit_crosslingual_leakage import verify_audit_report_freshness
        fresh_ok, fresh_errs = verify_audit_report_freshness(
            apath,
            base_dir=Path(work_dir),
            expected_corpus=(dpath if dpath.is_dir() else None),
            expected_indexed_shards=list(indexed_shards) + list(fact_shards),
            require_exposures=has_fact_budget,
        )
        if not fresh_ok:
            print(f"[CLKT] ERROR: leakage audit gate blocked launch: {'; '.join(fresh_errs)}")
            sys.exit(1)
        # BUG-29: Enforce seed equality with CLKT manifest
        manifest_seed = mobj.get("seed")
        if manifest_seed is not None and int(args.seed) != int(manifest_seed):
            print(
                f"[CLKT] ERROR: --seed ({args.seed}) conflicts with manifest seed ({manifest_seed}). "
                f"Pass --seed {manifest_seed} explicitly."
            )
            sys.exit(1)
        # BUG-29: Require dev probes + unseen negative control + isolated eval_out unless --diagnostic_no_eval
        if not args.diagnostic_no_eval:
            missing_eval = []
            if not args.clkt_eval_probes:
                missing_eval.append("--clkt_eval_probes")
            if not args.clkt_eval_unseen:
                missing_eval.append("--clkt_eval_unseen")
            if not args.clkt_eval_out:
                missing_eval.append("--clkt_eval_out")
            if missing_eval:
                print(
                    f"[CLKT] ERROR: promotable CLKT run missing required evaluation flags: {', '.join(missing_eval)}. "
                    "Pass dev probes, unseen control, and isolated --clkt_eval_out (or --diagnostic_no_eval for non-promotable debug runs)."
                )
                sys.exit(1)
            pr_p = Path(args.clkt_eval_probes)
            if not pr_p.is_absolute():
                pr_p = Path(work_dir) / pr_p
            un_p = Path(args.clkt_eval_unseen)
            if not un_p.is_absolute():
                un_p = Path(work_dir) / un_p
            if not pr_p.is_file():
                print(f"[CLKT] ERROR: --clkt_eval_probes not found: {pr_p}")
                sys.exit(1)
            if not un_p.is_file():
                print(f"[CLKT] ERROR: --clkt_eval_unseen not found: {un_p}")
                sys.exit(1)
            probe_rows = [json.loads(ln) for ln in pr_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            unseen_rows = [json.loads(ln) for ln in un_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not probe_rows:
                print(f"[CLKT] ERROR: --clkt_eval_probes is empty: {pr_p}")
                sys.exit(1)
            if not unseen_rows:
                print(f"[CLKT] ERROR: --clkt_eval_unseen is empty: {un_p}")
                sys.exit(1)
            bad_splits = sorted({str(r.get("split", "")) for r in probe_rows if str(r.get("split", "")).lower() != "dev"})
            if bad_splits:
                print(
                    f"[CLKT] ERROR: --clkt_eval_probes must contain ONLY split='dev' probes (found {bad_splits}); "
                    "never evaluate test probes during training gates."
                )
                sys.exit(1)
        else:
            print("[CLKT-DIAGNOSTIC] Running with --diagnostic_no_eval (recorded as promotable=false in run.json).")
        # BUG-04: Reject paired manifests with empty indexed_shards unless unpaired control explicitly declared
        paired_required = mobj.get("paired_required", True)
        if paired_required and len(indexed_shards) == 0:
            print("[CLKT] ERROR: paired CLKT manifest has empty 'indexed_shards'; set paired_required=false only for unpaired control.")
            sys.exit(1)

    for stage in stages:
        if stage == "pretrain":
            cmd = build_pretrain_cmd(args, env)
        elif stage == "sft":
            cmd = build_sft_cmd(args, env)
            if cmd is None:
                results[stage] = 1
                break
        elif stage == "dpo":
            cmd = build_dpo_cmd(args, env)
            if cmd is None:
                results[stage] = 1
                break
        else:
            print(f"[ERROR] Unknown stage: {stage}")
            results[stage] = 1
            break

        run_json_target = args.run_json or (
            os.path.join(args.checkpoint_dir, f"run_{stage}.json") if args.clkt_manifest else ""
        )
        run_fp = ""
        if run_json_target:
            rj = write_pipeline_run_json(args, cmd, work_dir, stage, run_json_target)
            run_fp = rj["config_fingerprint"]
            print(f"[RUN.JSON] {run_json_target} (fingerprint={run_fp})")

        skip = args.skip_done and not args.no_skip_done
        require_gate = bool(args.clkt_manifest and not args.diagnostic_no_eval and args.clkt_eval_probes)
        eval_out_resolved = None
        if args.clkt_eval_out:
            eo_p = Path(args.clkt_eval_out)
            eval_out_resolved = str(eo_p if eo_p.is_absolute() else (Path(work_dir) / eo_p))
        if skip and stage_already_done(
            args.checkpoint_dir,
            stage,
            expected_fingerprint=run_fp if args.clkt_manifest else "",
            require_clkt_gate=require_gate,
            eval_out_dir=eval_out_resolved,
            require_unseen=bool(args.clkt_eval_unseen),
        ):
            print(f"\n[SKIP] {stage} already has *_final checkpoint — skipping.")
            results[stage] = 0
            continue

        if args.dry_run:
            print(f"\n[DRY-RUN] {stage}: {' '.join(cmd)}")
            results[stage] = 0
            continue

        rc = run_stage(cmd, work_dir, env_vars, stage.upper())
        results[stage] = rc
        if rc == 0 and run_fp:
            (Path(args.checkpoint_dir) / f"run_fingerprint_{stage}.txt").write_text(run_fp + "\n", encoding="utf-8")

        if rc != 0:
            print(f"\n[PIPELINE] Stage '{stage}' failed (rc={rc}). Stopping pipeline.")
            break

    # ─── Summary ────────────────────────────────────────────────────────
    elapsed = time.time() - t_pipeline_start
    hours = int(elapsed // 3600)
    mins = int((elapsed % 3600) // 60)

    print(f"\n{'='*60}")
    print(f"  PIPELINE SUMMARY ({hours}h{mins:02d}m)")
    print(f"{'='*60}")
    for stage, rc in results.items():
        status = "✓ DONE" if rc == 0 else f"✗ FAIL (rc={rc})"
        print(f"  {stage:12s} {status}")
    print(f"{'='*60}")

    # Rank by failure, not by numeric value: a signal-killed child returns a
    # NEGATIVE code (-9 OOM-kill, -11 SIGSEGV), so max() over {skipped: 0,
    # killed: -9} yields 0 and the caller sees the dead run as a success.
    sys.exit(1 if any(rc != 0 for rc in results.values()) else 0)


if __name__ == "__main__":
    main()
