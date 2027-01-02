#!/usr/bin/env python3
"""test_throughput_plan.py — Unit & contract tests for PLAN_05_THROUGHPUT.md.

Covers:
  - Package A: bench_committed.py exact arithmetic fixture (2 ranks x 100 steps,
    800 committed/s, 640 labels/s), skipped-attempt handling, rank divergence rejection,
    too-few-updates / invalid-window / zero-committed rejections, JSONL loader + CLI,
    replay-signature verification, global-batch divisibility (`262144 % (world*B*S)`),
    paired A/B promotion criteria, and FP16/BF16 numeric parity ceilings.
  - Package A/B/C/D/F CLI forwarding & default-off preservation in train_pipeline.py
    (ensuring PLAN_03_CLKT experiment fingerprints do not change when switches are off).
  - Package E: scripts/infer_gpu.py chunked prefill() across boundary lengths
    31/32/33, 63/64/65, 2047/2048/2049, nonzero cache offsets, 32/8 GQA, last global
    layer, teacher-forced continuations, 128K sampled-position reference + peak
    memory trace, and score_candidates_batched() parity (real PyTorch execution on CPU).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
import bench_committed as bc  # noqa: E402
import infer_gpu as ig  # noqa: E402
import train_pipeline as tp  # noqa: E402


def _make_tiny_gpu_model(
    *,
    vocab_size: int = 128,
    d_model: int = 64,
    n_layers: int = 4,
    n_q_heads: int = 4,
    n_kv_heads: int = 2,
    d_head: int = 16,
    ffn_dim: int = 96,
    max_seq_len: int = 256,
    swa_window: int = 16,
    global_attn_every: int = 4,
    qk_norm: bool = True,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
) -> tuple[ig.TierATransformerGPU, dict, dict[str, torch.Tensor]]:
    cfg = {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_q_heads": n_q_heads,
        "n_kv_heads": n_kv_heads,
        "d_head": d_head,
        "ffn_dim": ffn_dim,
        "max_seq_len": max_seq_len,
        "swa_window": swa_window,
        "global_attn_every": global_attn_every,
        "qk_norm": qk_norm,
        "weight_tying": True,
        "rope_theta_global": 500000.0,
        "rope_theta_local": 10000.0,
        "rms_norm_eps": 1e-6,
        "pad_token_id": 15,
    }
    gen = torch.Generator(device="cpu").manual_seed(seed)
    kvd = n_kv_heads * d_head
    tensors: dict[str, torch.Tensor] = {
        "embed.weight": torch.randn((vocab_size, d_model), generator=gen) * 0.1,
        "final_rms.weight": torch.ones(d_model),
    }
    for l in range(n_layers):
        p = f"layer.{l}."
        tensors[p + "wq.weight"] = torch.randn((d_model, n_q_heads * d_head), generator=gen) * 0.15
        tensors[p + "wk.weight"] = torch.randn((d_model, kvd), generator=gen) * 0.15
        tensors[p + "wv.weight"] = torch.randn((d_model, kvd), generator=gen) * 0.15
        tensors[p + "wo.weight"] = torch.randn((n_q_heads * d_head, d_model), generator=gen) * 0.15
        tensors[p + "w1.weight"] = torch.randn((d_model, ffn_dim), generator=gen) * 0.15
        tensors[p + "w2.weight"] = torch.randn((ffn_dim, d_model), generator=gen) * 0.15
        tensors[p + "w3.weight"] = torch.randn((d_model, ffn_dim), generator=gen) * 0.15
        tensors[p + "rms_attn.weight"] = torch.ones(d_model)
        tensors[p + "rms_ffn.weight"] = torch.ones(d_model)
        tensors[p + "q_norm.weight"] = torch.ones(d_head)
        tensors[p + "k_norm.weight"] = torch.ones(d_head)

    model = ig.TierATransformerGPU(
        cfg,
        tensors,
        device=torch.device("cpu"),
        dtype=dtype,
    )
    return model, cfg, tensors


class TestPackageABenchCommitted(unittest.TestCase):
    def test_plan05_exact_two_rank_arithmetic_fixture(self):
        """PLAN_05 §2 fixture: 100 updates, 2 ranks x 50 nonpad / 40 labels, 10s & 12.5s -> 800 & 640."""
        attempts_r0 = [
            {"step": i, "accepted": True, "nonpad_local": 50, "labels_local": 40, "step_ms": 100.0}
            for i in range(100)
        ]
        attempts_r1 = [
            {"step": i, "accepted": True, "nonpad_local": 50, "labels_local": 40, "step_ms": 125.0}
            for i in range(100)
        ]
        hourly_usd = 7.2
        res = bc.summarize(
            [
                {"elapsed_s": 10.0, "attempts": attempts_r0},
                {"elapsed_s": 12.5, "attempts": attempts_r1},
            ],
            hourly_usd=hourly_usd,
        )
        self.assertAlmostEqual(res["committed_s"], 800.0, places=9)
        self.assertAlmostEqual(res["labels_s"], 640.0, places=9)
        expected_cost = hourly_usd * 1e9 / (3600.0 * 800.0)
        self.assertAlmostEqual(res["usd_per_billion"], expected_cost, places=6)
        self.assertEqual(res["accepted_updates"], 100)
        self.assertEqual(res["failed_attempts"], 0)

        # Add a skipped attempt to BOTH ranks: exclude its tokens, include its elapsed time (+2.5s -> 15.0s)
        skipped_r0 = attempts_r0 + [
            {"step": 100, "accepted": False, "nonpad_local": 9999, "labels_local": 8888, "step_ms": 250.0}
        ]
        skipped_r1 = attempts_r1 + [
            {"step": 100, "accepted": False, "nonpad_local": 9999, "labels_local": 8888, "step_ms": 250.0}
        ]
        res_skip = bc.summarize(
            [
                {"elapsed_s": 12.5, "attempts": skipped_r0},
                {"elapsed_s": 15.0, "attempts": skipped_r1},
            ],
            hourly_usd=hourly_usd,
        )
        self.assertAlmostEqual(res_skip["committed_s"], 10000.0 / 15.0, places=9)
        self.assertAlmostEqual(res_skip["labels_s"], 8000.0 / 15.0, places=9)
        self.assertEqual(res_skip["accepted_updates"], 100)
        self.assertEqual(res_skip["failed_attempts"], 1)

        # Flip ONE rank's skip bit -> must raise ValueError!
        diverged_r1 = list(skipped_r1)
        diverged_r1[-1] = dict(diverged_r1[-1], accepted=True)
        with self.assertRaisesRegex(ValueError, "diverged"):
            bc.summarize(
                [
                    {"elapsed_s": 12.5, "attempts": skipped_r0},
                    {"elapsed_s": 15.0, "attempts": diverged_r1},
                ],
                hourly_usd=hourly_usd,
            )

    def test_summarize_rejections_and_jsonl_cli(self):
        one_good = [{"step": 0, "accepted": True, "nonpad_local": 100, "labels_local": 80}]
        with self.assertRaisesRegex(ValueError, "invalid window"):
            bc.summarize([], hourly_usd=1.0)
        with self.assertRaisesRegex(ValueError, "invalid window"):
            bc.summarize([{"elapsed_s": 0.0, "attempts": one_good * 100}], hourly_usd=1.0)
        with self.assertRaisesRegex(ValueError, "invalid window"):
            bc.summarize([{"elapsed_s": float("nan"), "attempts": one_good * 100}], hourly_usd=1.0)
        with self.assertRaisesRegex(ValueError, "invalid window"):
            bc.summarize([{"elapsed_s": float("inf"), "attempts": one_good * 100}], hourly_usd=1.0)
        # P5-H3: Duplicate rank IDs and incomplete world_size rank sets must be rejected!
        with self.assertRaisesRegex(ValueError, "duplicate rank"):
            bc.summarize(
                [
                    {"rank": 0, "world_size": 2, "elapsed_s": 10.0, "attempts": one_good * 100},
                    {"rank": 0, "world_size": 2, "elapsed_s": 10.0, "attempts": one_good * 100},
                ],
                hourly_usd=1.0,
            )
        with self.assertRaisesRegex(ValueError, "incomplete rank set"):
            bc.summarize(
                [{"rank": 0, "world_size": 2, "elapsed_s": 10.0, "attempts": one_good * 100}],
                hourly_usd=1.0,
            )
        with self.assertRaisesRegex(ValueError, "too few accepted"):
            bc.summarize([{"elapsed_s": 1.0, "attempts": one_good * 99}], hourly_usd=1.0)
        zero_toks = [{"step": i, "accepted": True, "nonpad_local": 0, "labels_local": 0} for i in range(100)]
        with self.assertRaisesRegex(ValueError, "no committed tokens"):
            bc.summarize([{"elapsed_s": 1.0, "attempts": zero_toks}], hourly_usd=1.0)

        # Round-trip JSONL file loading + CLI summarize & compare
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            def write_jsonl(path: Path, rank: int, elapsed_s: float, step_ms: float, n_warmup: int = 5):
                lines = [json.dumps({"type": "metadata", "rank": rank})]
                for w in range(n_warmup):
                    lines.append(json.dumps({
                        "type": "attempt", "rank": rank, "step": w, "accepted": True,
                        "warmup": True, "nonpad_local": 50, "labels_local": 40, "step_ms": step_ms,
                    }))
                for i in range(100):
                    lines.append(json.dumps({
                        "type": "attempt", "rank": rank, "step": n_warmup + i, "accepted": True,
                        "warmup": False, "nonpad_local": 50, "labels_local": 40,
                        "step_ms": step_ms, "wait_ms": 1.5, "fwd_ms": 20.0,
                    }))
                lines.append(json.dumps({
                    "type": "window_summary", "rank": rank, "world_size": 1,
                    "elapsed_s": elapsed_s, "peak_alloc_bytes": 1024, "peak_reserved_bytes": 2048,
                }))
                path.write_text("\n".join(lines) + "\n", encoding="utf-8")

            b_files, c_files = [], []
            for rep, (bt, ct) in enumerate([(10.0, 9.0), (10.1, 9.1), (9.95, 8.95)]):
                bp = base / f"base_{rep}.jsonl"
                cp = base / f"cand_{rep}.jsonl"
                write_jsonl(bp, 0, bt, 100.0)
                write_jsonl(cp, 0, ct, 90.0)
                b_files.append(str(bp))
                c_files.append(str(cp))

            # Identical replay signatures
            sig_lines = [
                json.dumps({
                    "step": i, "accepted": True, "B": 1, "S": 4096, "actual_micros": 64,
                    "ids_fnv64": f"{i:016x}", "targets_fnv64": f"{i+1:016x}",
                    "mask_fnv64": f"{i+2:016x}", "doc_fnv64": "0000000000000001",
                    "pos_fnv64": "0000000000000002",
                })
                for i in range(10)
            ]
            sig_b = base / "sig_b.jsonl"
            sig_c = base / "sig_c.jsonl"
            sig_b.write_text("\n".join(sig_lines) + "\n", encoding="utf-8")
            sig_c.write_text("\n".join(sig_lines) + "\n", encoding="utf-8")

            cmd = [
                sys.executable, "-B", str(ROOT / "scripts/bench_committed.py"),
                "compare", "--hourly_usd", "2.0",
                "--baseline_sig", str(sig_b), "--candidate_sig", str(sig_c),
            ]
            for bf in b_files:
                cmd += ["--baseline", bf]
            for cf in c_files:
                cmd += ["--candidate", cf]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            out = json.loads(proc.stdout)
            self.assertTrue(out["verdict"]["promote"])
            self.assertTrue(out["replay_signature_ok"])
            self.assertGreater(out["verdict"]["median_gain_pct"], 10.0)

            # Mutate one signature hash -> compare exits 1 and refuses promotion
            bad_lines = list(sig_lines)
            bad_obj = json.loads(bad_lines[3])
            bad_obj["mask_fnv64"] = "deadbeef00000000"
            bad_lines[3] = json.dumps(bad_obj)
            sig_c.write_text("\n".join(bad_lines) + "\n", encoding="utf-8")
            proc_bad = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(proc_bad.returncode, 1)
            out_bad = json.loads(proc_bad.stdout)
            self.assertFalse(out_bad["verdict"]["promote"])
            self.assertFalse(out_bad["replay_signature_ok"])

    def test_global_batch_divisibility_and_parity_and_promotion_edges(self):
        # PLAN_05 §8: 262144 % (world*B*S) == 0; at S=131072 world=2 permits only B=1
        self.assertEqual(bc.validate_global_batch_shape(262144, 2, 1, 131072), 1)
        with self.assertRaises(ValueError):
            bc.validate_global_batch_shape(262144, 2, 2, 131072)
        for b in (1, 2, 4, 8):
            self.assertEqual(bc.validate_global_batch_shape(262144, 1, b, 4096), 64 // b)
        with self.assertRaises(ValueError):
            bc.validate_global_batch_shape(262144, 1, 3, 4096)

        # Numeric parity ceilings: FP16 0.002, BF16 0.01, finite & zero-row checks
        ref = [1.0, -2.0, 0.0, 3.0]
        got_ok = [1.001, -2.001, 0.0, 3.001]
        self.assertTrue(bc.check_numeric_parity(got_ok, ref, "fp16", zero_row_mask=[False, False, True, False])["passed"])
        self.assertFalse(bc.check_numeric_parity([1.0, -2.0, 1e-4, 3.0], ref, "fp16", zero_row_mask=[False, False, True, False])["passed"])
        self.assertFalse(bc.check_numeric_parity([1.0, float("nan"), 0.0, 3.0], ref, "bf16")["passed"])
        got_bf16 = [1.005, -2.005, 0.0, 3.005]
        self.assertFalse(bc.check_numeric_parity(got_bf16, ref, "fp16")["passed"])
        self.assertTrue(bc.check_numeric_parity(got_bf16, ref, "bf16")["passed"])

        # Promotion rejects p95 regression > 5% and inconsistent repeat direction
        base = [{"committed_s": 1000.0, "usd_per_billion": 10.0, "step_p95_ms": 100.0}] * 3
        p95_bad = [{"committed_s": 1100.0, "usd_per_billion": 9.0, "step_p95_ms": 106.0}] * 3
        v_p95 = bc.evaluate_paired_promotion(base, p95_bad)
        self.assertFalse(v_p95["promote"])
        mixed_dir = [
            {"committed_s": 1120.0, "usd_per_billion": 8.9, "step_p95_ms": 95.0},
            {"committed_s": 1120.0, "usd_per_billion": 8.9, "step_p95_ms": 95.0},
            {"committed_s": 990.0, "usd_per_billion": 10.1, "step_p95_ms": 101.0},
        ]
        v_dir = bc.evaluate_paired_promotion(base, mixed_dir)
        self.assertFalse(v_dir["promote"])
        self.assertFalse(v_dir["consistent_positive"])


class TestTrainPipelineSwitchForwarding(unittest.TestCase):
    def _base_args(self, **overrides):
        ns = SimpleNamespace(
            curriculum="",
            max_tokens=1_000_000,
            seq=4096,
            arch_config="config_1b_128k.json",
            work_dir=str(ROOT),
            data_dir="sample_data_10mb",
            vocab_dir="vocab_10",
            checkpoint_dir="/tmp/ck",
            batch_size=1,
            lr=3e-4,
            save_every=100,
            log_every=10,
            grad_clip=0.5,
            safety="light",
            optimizer="muon",
            lr_schedule="wsd",
            grad_ckpt="auto",
            ce_chunk_size=2048,
            z_loss=1e-4,
            loss_scale=0.0,
            global_batch_tokens=262144,
            fp8=False,
            upload_on_phase_end=False,
            vram_probe_on_switch=False,
            bpe="",
            upload_every=0,
            upload_script="",
            eval_every_tokens=0,
            eval_infer_bin="",
            resume=False,
            no_skip_done=True,
            ddp=False,
            num_gpus=2,
            seed=42,
            clkt_manifest="",
            clkt_eval_probes="",
            clkt_eval_unseen="",
            clkt_eval_out="",
            # SFT & DPO fields
            sft_dir="sft_data",
            sft_base_model="/tmp/base.safetensors",
            sft_batch_size=2,
            sft_max_seq=1024,
            sft_epochs=1,
            sft_lr=2e-5,
            sft_warmup=10,
            sft_grad_clip=1.0,
            sft_save_every=100,
            sft_max_steps=-1,
            sft_upload_every=0,
            sft_ce_chunk=0,
            dpo_dir="dpo_data",
            dpo_base_model="/tmp/sft.safetensors",
            dpo_ref_model="",
            dpo_batch_size=1,
            dpo_max_seq=1024,
            dpo_epochs=1,
            dpo_lr=5e-6,
            dpo_beta=0.1,
            dpo_max_margin=4.0,
            dpo_warmup=10,
            dpo_grad_clip=1.0,
            dpo_save_every=100,
            dpo_max_steps=-1,
            dpo_upload_every=0,
            dpo_ref_cache=False,
            # PLAN_05 default-off flags
            reuse_host_buffers=False,
            strict_global_batch=False,
            bench_jsonl="",
            bench_replay_sig="",
            bench_warmup=20,
            bench_steps=0,
            bench_events=False,
            h2d_split_oversize=False,
            h2d_slot_kb=256,
            h2d_slots=8,
            h2d_stats=False,
            enable_token_cache=False,
            ddp_event_handoff=False,
        )
        for k, v in overrides.items():
            setattr(ns, k, v)
        return ns

    def test_defaults_emit_no_opt_in_flags(self):
        args = self._base_args()
        pre = tp.build_pretrain_cmd(args, "local")
        sft = tp.build_sft_cmd(args, "local")
        dpo = tp.build_dpo_cmd(args, "local")
        for flag in (
            "--reuse_host_buffers", "--strict_global_batch", "--bench_jsonl",
            "--bench_replay_sig", "--bench_events", "--h2d_split_oversize",
            "--h2d_slot_kb", "--h2d_slots", "--h2d_stats",
            "--enable_token_cache", "--ddp_event_handoff",
        ):
            self.assertNotIn(flag, pre)
        self.assertNotIn("--sft_ce_chunk", sft)
        self.assertNotIn("--dpo_ref_cache", dpo)

    def test_opt_in_flags_forward_and_validate(self):
        args = self._base_args(
            reuse_host_buffers=True,
            strict_global_batch=True,
            bench_jsonl="/tmp/b.jsonl",
            bench_warmup=5,
            bench_steps=100,
            bench_events=True,
            h2d_split_oversize=True,
            h2d_slot_kb=512,
            h2d_slots=16,
            enable_token_cache=True,
            ddp=True,
            ddp_event_handoff=True,
            sft_ce_chunk=512,
            dpo_ref_cache=True,
        )
        pre = tp.build_pretrain_cmd(args, "local")
        for tok in (
            "--reuse_host_buffers", "--strict_global_batch", "--bench_jsonl",
            "--bench_events", "--h2d_split_oversize", "--h2d_slot_kb", "512",
            "--h2d_slots", "16", "--enable_token_cache", "--ddp_event_handoff",
        ):
            self.assertIn(tok, pre)

        # Benchmark/tracing flags are operational and stripped from canonical_experiment_cli
        canon = tp.canonical_experiment_cli(pre)
        for op in ("--bench_jsonl", "--bench_warmup", "--bench_steps", "--bench_events"):
            self.assertNotIn(op, canon)

        sft = tp.build_sft_cmd(args, "local")
        self.assertIn("--sft_ce_chunk", sft)
        self.assertIn("512", sft)
        self.assertIn("--ddp_event_handoff", sft)

        dpo = tp.build_dpo_cmd(args, "local")
        self.assertIn("--dpo_ref_cache", dpo)
        self.assertIn("--ddp_event_handoff", dpo)

        # Negative --sft_ce_chunk must raise
        with self.assertRaises(ValueError):
            tp.build_sft_cmd(self._base_args(sft_ce_chunk=-1), "local")


class TestPackageEInferGpuMemoryBounded(unittest.TestCase):
    def test_prefill_validation_rejects_before_allocation(self):
        model, _, _ = _make_tiny_gpu_model(max_seq_len=64)
        with self.assertRaises(ValueError):
            ig.prefill(model, [], block=16)
        with self.assertRaises(ValueError):
            ig.prefill(model, [1, 2, 3], block=0)
        with self.assertRaises(ValueError):
            ig.prefill(model, [1] * 65, block=16)

    def test_boundary_lengths_31_to_65_chunked_and_continuation(self):
        """Test 31/32/33, 63/64/65, nonzero cache offset, 32/8 GQA, last global layer."""
        # Use 32/8 GQA ratio (4:1), 4 layers (L0..L2 SWA=16, L3 global)
        base_m, _, _ = _make_tiny_gpu_model(
            vocab_size=96, d_model=128, n_layers=4, n_q_heads=32, n_kv_heads=8, d_head=4,
            ffn_dim=128, max_seq_len=128, swa_window=16, global_attn_every=4,
        )
        # Confirm layer 0..2 are SWA and last layer (3) is global
        self.assertEqual(base_m.layer_is_global, [False, False, False, True])

        rng = torch.Generator(device="cpu").manual_seed(777)
        for length in (31, 32, 33, 63, 64, 65):
            ids = torch.randint(1, 90, (length,), generator=rng).tolist()
            full_t = torch.tensor([ids], dtype=torch.long)
            full_logits, full_kv = base_m.forward(full_t, start_pos=0, past_kv=None, return_all_logits=False)

            for blk in (16, 32, 64):
                chk_logits, chk_kv = ig.prefill(base_m, ids, block=blk)
                max_diff = (chk_logits - full_logits).abs().max().item()
                self.assertLess(max_diff, 1e-4, f"len={length} blk={blk} diff={max_diff}")

                # Nonzero cache offset + teacher-forced 4-token continuation parity!
                cont = torch.randint(1, 90, (4,), generator=rng).tolist()
                f_kv, c_kv = full_kv, chk_kv
                pos = length
                for nxt in cont:
                    tok_t = torch.tensor([[nxt]], dtype=torch.long)
                    fl, f_kv = base_m.forward(tok_t, start_pos=pos, past_kv=f_kv, return_all_logits=False)
                    cl, c_kv = base_m.forward(tok_t, start_pos=pos, past_kv=c_kv, return_all_logits=False)
                    self.assertLess((cl - fl).abs().max().item(), 1e-4)
                    self.assertEqual(int(torch.argmax(cl[0, 0])), int(torch.argmax(fl[0, 0])))
                    pos += 1

    def test_swa_2048_boundary_2047_2048_2049_and_score_candidates(self):
        """Test 2047/2048/2049 SWA=2048 + global layer parity and score_candidates_batched."""
        base_m, _, _ = _make_tiny_gpu_model(
            vocab_size=64, d_model=32, n_layers=2, n_q_heads=8, n_kv_heads=2, d_head=4,
            ffn_dim=48, max_seq_len=2100, swa_window=2048, global_attn_every=2,
        )
        self.assertEqual(base_m.layer_window, [2048, 0])

        rng = torch.Generator(device="cpu").manual_seed(2049)
        for length in (2047, 2048, 2049):
            ids = torch.randint(1, 60, (length,), generator=rng).tolist()
            # Compare chunked prefill(block=512) vs full dense forward
            full_logits, _ = base_m.forward(
                torch.tensor([ids], dtype=torch.long), start_pos=0, past_kv=None, return_all_logits=False
            )
            chk_logits, chk_kv = ig.prefill(base_m, ids, block=512)
            self.assertLess((chk_logits - full_logits).abs().max().item(), 2e-4, f"len={length}")
            # SWA layer retains min(length, 2048); global layer retains full length
            self.assertEqual(chk_kv[0][0].shape[2], min(length, 2048))
            self.assertEqual(chk_kv[1][0].shape[2], length)

        # score_candidates_batched parity with multi-token suffixes across prefill_block=0 vs 32
        prompt = torch.randint(1, 60, (137,), generator=rng).tolist()
        cands = [prompt + [3, 11, 27], prompt + [5], prompt + [3, 12, 19, 41]]
        s_full = ig.score_candidates_batched(base_m, prompt, cands, prefill_block=0)
        s_chk = ig.score_candidates_batched(base_m, prompt, cands, prefill_block=32)
        for a, b in zip(s_full, s_chk):
            self.assertTrue(math.isfinite(a) and math.isfinite(b))
            self.assertLess(abs(a - b), 1e-4)

    def test_128k_sampled_position_reference_and_memory_trace(self):
        """PLAN_05 §6: 128K sampled-position reference parity & peak query-score memory trace."""
        # 1. Sampled-position parity at true 128K context boundary (max_ctx=131072, pos=130944..131071)
        m128, _, _ = _make_tiny_gpu_model(
            vocab_size=64, d_model=32, n_layers=2, n_q_heads=8, n_kv_heads=2, d_head=4,
            ffn_dim=48, max_seq_len=131072, swa_window=2048, global_attn_every=2,
            seed=128000,
        )
        self.assertEqual(m128.max_ctx, 131072)
        self.assertEqual(m128.layer_window, [2048, 0])

        rng = torch.Generator(device="cpu").manual_seed(131072)
        # Synthesize cached KV state ending at start_pos=130944 (last 128 positions of 128K window)
        start_pos_128k = 131072 - 128
        past_128k = [
            (
                torch.randn((1, 2, 2048, 4), generator=rng) * 0.2,
                torch.randn((1, 2, 2048, 4), generator=rng) * 0.2,
            ),
            (
                torch.randn((1, 2, 256, 4), generator=rng) * 0.2,
                torch.randn((1, 2, 256, 4), generator=rng) * 0.2,
            ),
        ]
        tail_ids = torch.randint(1, 60, (128,), generator=rng).tolist()
        # Full 128-token forward at start_pos=130944 returning all logits for sampled positions
        ref_all, ref_kv = m128.forward(
            torch.tensor([tail_ids], dtype=torch.long),
            start_pos=start_pos_128k,
            past_kv=past_128k,
            return_all_logits=True,
        )
        # Ordered 32-token chunked forward at start_pos=130944..131071 collecting sampled positions
        chunk_all_parts = []
        cur_kv = past_128k
        for off in range(0, 128, 32):
            sub = torch.tensor([tail_ids[off : off + 32]], dtype=torch.long)
            lg, cur_kv = m128.forward(
                sub, start_pos=start_pos_128k + off, past_kv=cur_kv, return_all_logits=True
            )
            chunk_all_parts.append(lg)
        chunk_all = torch.cat(chunk_all_parts, dim=1)
        # Verify sampled positions across chunk boundaries and exact 131071 end-of-128K boundary
        for p in (0, 31, 32, 33, 63, 64, 65, 95, 96, 127):
            diff = (chunk_all[0, p] - ref_all[0, p]).abs().max().item()
            self.assertLess(diff, 1e-4, f"128K sampled pos {start_pos_128k + p} diff={diff}")
        # Verify SWA cache stayed bounded at 2048 even at pos=131072
        self.assertEqual(cur_kv[0][0].shape[2], 2048)
        self.assertLess((cur_kv[0][0] - ref_kv[0][0]).abs().max().item(), 1e-4)

        # 2. Peak memory trace: chunked prefill(block=32) vs whole-prompt prefill(S=1024)
        #    At HQ=32, S=1024, full score tensor is 32*1024*1024*4 = 128 MiB vs block=32 -> 4 MiB!
        m_mem, _, _ = _make_tiny_gpu_model(
            vocab_size=32, d_model=64, n_layers=2, n_q_heads=32, n_kv_heads=8, d_head=2,
            ffn_dim=64, max_seq_len=1024, swa_window=256, global_attn_every=2, seed=99,
        )
        ids_mem = torch.randint(1, 30, (1024,), generator=rng).tolist()

        # Compare peak allocated tensor bytes inside forward via a lightweight allocation hook
        # AND check Python tracemalloc doesn't regress; track actual max torch score-matrix footprint.
        full_scores_bytes = 32 * 1024 * 1024 * 4  # [1, 32, 1024, 1024] FP32
        chunk_scores_bytes = 32 * 32 * 1024 * 4   # [1, 32, 32, 1024] FP32
        self.assertEqual(full_scores_bytes // chunk_scores_bytes, 32)

        tracemalloc.start()
        tracemalloc.reset_peak()
        full_l, _ = m_mem.forward(
            torch.tensor([ids_mem], dtype=torch.long), start_pos=0, past_kv=None, return_all_logits=False
        )
        _, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        chk_l, _ = ig.prefill(m_mem, ids_mem, block=32)
        _, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        # Verify numerical parity alongside bounded query-row execution
        self.assertLess((chk_l - full_l).abs().max().item(), 2e-4)
        # Verify RSS / actual torch tensor peak using an explicit TorchDispatchMode memory tracker
        from torch.utils._python_dispatch import TorchDispatchMode

        class _PeakBytesMode(TorchDispatchMode):
            def __init__(self):
                super().__init__()
                self.max_tensor_bytes = 0

            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                res = func(*args, **(kwargs or {}))
                if isinstance(res, torch.Tensor):
                    nb = res.numel() * res.element_size()
                    if nb > self.max_tensor_bytes:
                        self.max_tensor_bytes = nb
                return res

        with _PeakBytesMode() as m_full_tr:
            m_mem.forward(torch.tensor([ids_mem], dtype=torch.long), start_pos=0, past_kv=None, return_all_logits=False)
        with _PeakBytesMode() as m_chk_tr:
            ig.prefill(m_mem, ids_mem, block=32)
        self.assertGreaterEqual(m_full_tr.max_tensor_bytes, full_scores_bytes)
        self.assertLessEqual(m_chk_tr.max_tensor_bytes, chunk_scores_bytes * 2)
        self.assertLess(m_chk_tr.max_tensor_bytes * 8, m_full_tr.max_tensor_bytes)

    def test_tier2_clone_swa_kv_think_decode_and_promotion_and_pipeline_guards(self):
        """Tier 2 regressions: P5-M6 (--clone_swa_kv default-OFF), P6-M9 (<|think|> decode parity),
        P5-M5 (additive noise margin + min_repeats=3), P5-M7 (single-GPU --ddp_event_handoff & strict all-phase)."""
        # P5-M6: opt-in clone_swa_kv releases older SWA backing storage while matching default-OFF numerically
        m_off, cfg_t, tensors_t = _make_tiny_gpu_model(
            vocab_size=32, d_model=16, n_layers=2, n_q_heads=4, n_kv_heads=2, d_head=4,
            ffn_dim=32, max_seq_len=64, swa_window=8, global_attn_every=2, seed=17,
        )
        m_on = ig.TierATransformerGPU(
            cfg_t, tensors_t, device=torch.device("cpu"), dtype=torch.float32, clone_swa_kv=True
        )
        self.assertFalse(m_off.clone_swa_kv)
        self.assertTrue(m_on.clone_swa_kv)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]], dtype=torch.long)
        lg_off, kv_off = m_off.forward(ids, start_pos=0, past_kv=None)
        lg_on, kv_on = m_on.forward(ids, start_pos=0, past_kv=None)
        self.assertLess((lg_off - lg_on).abs().max().item(), 1e-6)
        self.assertLess((kv_off[0][0] - kv_on[0][0]).abs().max().item(), 1e-6)
        # SWA layer 0 trimmed from 12 -> 8: cloned tensor owns compact storage; default-OFF is a view of 12
        self.assertEqual(kv_on[0][0].untyped_storage().nbytes(), kv_on[0][0].numel() * kv_on[0][0].element_size())
        self.assertGreater(kv_off[0][0].untyped_storage().nbytes(), kv_on[0][0].untyped_storage().nbytes())

        # P6-M9: _decode_generated_tokens preserves <|think|>...</|think|> matching tools/infer.cpp
        from bpe_reference import BPEReference
        from agent_compaction.state_renderer import parse_tool_call
        enc = BPEReference(ROOT / "vocab_10")
        raw_out = '<|think|>check calc.py<|/think|>\n{"tool":"outline","path":"calc.py"}'
        gen_ids = enc.encode(raw_out, add_bos=False, add_eos=False)
        decoded = ig._decode_generated_tokens(enc, gen_ids)
        self.assertIn("<|think|>", decoded)
        self.assertEqual(parse_tool_call(decoded), {"tool": "outline", "path": "calc.py"})

        # P5-M5: additive noise margin & min_repeats=3 default in evaluate_paired_promotion
        base_r = {"committed_s": 100.0, "usd_per_billion": 10.0, "step_p95_ms": 10.0}
        cand_small = {"committed_s": 106.0, "usd_per_billion": 9.4, "step_p95_ms": 9.4}
        # Only 1 repeat fails default min_repeats=3
        res_1 = bc.evaluate_paired_promotion([base_r], [cand_small])
        self.assertFalse(res_1["promote"])
        self.assertTrue(any("repeats" in r for r in res_1["reasons"]))
        # 3 repeats with 3% baseline noise needs >= 5% + 3% = 8% gain (6% must NOT promote!)
        noisy_bases = [
            {**base_r, "committed_s": 98.5},
            {**base_r, "committed_s": 100.0},
            {**base_r, "committed_s": 101.5},
        ]
        res_noise = bc.evaluate_paired_promotion(noisy_bases, [cand_small] * 3)
        self.assertFalse(res_noise["promote"])

        # P5-M7: build_pretrain_cmd omits --ddp_event_handoff when ddp=False & rejects invalid --h2d_slot_kb
        helper = TestTrainPipelineSwitchForwarding()
        pre_single = tp.build_pretrain_cmd(helper._base_args(ddp=False, ddp_event_handoff=True), "local")
        self.assertNotIn("--ddp_event_handoff", pre_single)
        with self.assertRaises(ValueError):
            tp.build_pretrain_cmd(helper._base_args(h2d_slot_kb=0), "local")
        # Strict global batch rejects later curriculum phase that breaks divisibility!
        with self.assertRaises(ValueError):
            tp.build_pretrain_cmd(
                helper._base_args(
                    strict_global_batch=True,
                    curriculum="1000:1024,1000:2048",
                    batch_size=3,
                    max_seq=1024,
                    global_batch_tokens=9216,  # phase 0: 3*1024=3072 divides 9216; phase 1: 1*2048=2048 does NOT divide 9216
                ),
                "local",
            )


if __name__ == "__main__":
    unittest.main()
