#!/usr/bin/env python3
"""Contract & integration test suite for PLAN_06_AGENT.md.

Covers:
  - Exact v10 tokenizer accounting (BOS parity with tools/infer.cpp, dense punctuation,
    independent BPEReference oracle, no silent 128-token floor, partial-read rejection).
  - Native CLI contract (argv capture, real ./build-agent/infer stderr prompt_tokens parity,
    exact-fit acceptance, +1 strict_context rejection, missing/mismatched checkpoint &
    tokenizer hash rejection, fixed argv test runner, exit codes 0 / 1 / 2).
  - Strict JSON schema validation & read_window provenance (duplicate keys, wrong types,
    missing/ambiguous symbols, EOF bounds, overlong lines, path spaces in search).
  - Unique-span replace_seen edits (duplicate lines, CRLF, mixed endings, stale digest).
  - Cross-file deterministic fixture (`calc.py` + `test_calc.py`) and all negative/variant runs.
  - Workspace drift during tests, pre-existing staged/unstaged/untracked work preservation,
    crash immediately before/after os.replace + SessionStore recovery, interior corruption
    vs partial trailing record inspection.
  - 1,050-file repo delayed JSON-key constraint retention across 10/25/50-step recovery
    with forced compaction.
  - Training trajectory parity (`scripts/code11/compacted_steps.py`) with v10 accounting,
    concatenated boundary counting, observed-read edits, 5 hard negatives, and fork split.
"""
from __future__ import annotations

import json
import os
import random
import re
import stat
import struct
import subprocess
import sys
import tempfile
import time
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from bpe_reference import BPEReference
from agent_compaction import (
    LogCorruptionError,
    ReconciliationError,
    SessionStore,
    WorkingState,
    compact_search,
    compact_test_error,
    compute_vocab_hashes,
    get_token_counter,
    parse_tool_call,
    read_window,
    render_step_prompt,
    render_step_prompt_with_meta,
)
from agent_compaction.run_agent_cli import (
    make_infer_model_fn,
    make_shell_test_runner,
    verify_checkpoint_and_assets,
)
from agent_compaction.runner import CompactedRepoHarness, format_final_report, replace_seen


class _SimulatedCrash(BaseException):
    """Sentinel BaseException simulating abrupt process termination (bypasses normal Exception handlers)."""


def _write_tiny_v10_safetensors(
    path: Path,
    cfg: dict,
    *,
    metadata: dict | None = None,
    seed: int = 7,
) -> None:
    rng = random.Random(seed)
    V = cfg["vocab_size"]
    D = cfg["d_model"]
    L = cfg["n_layers"]
    KVD = cfg["n_kv_heads"] * cfg["d_head"]
    FFN = cfg["ffn_dim"]
    DH = cfg["d_head"]
    tensors: list[tuple[str, list[int], bytes]] = []

    def add(name: str, shape: list[int], scale: float = 0.05) -> None:
        n = 1
        for s in shape:
            n *= s
        vals = [rng.gauss(0.0, scale) for _ in range(n)]
        tensors.append((name, shape, struct.pack(f"<{n}f", *vals)))

    def add_ones(name: str, shape: list[int]) -> None:
        n = 1
        for s in shape:
            n *= s
        tensors.append((name, shape, struct.pack(f"<{n}f", *([1.0] * n))))

    add("embed.weight", [V, D], 0.08)
    for l in range(L):
        p = f"layer.{l}."
        add(p + "wq.weight", [D, D], 0.1)
        add(p + "wk.weight", [D, KVD], 0.1)
        add(p + "wv.weight", [D, KVD], 0.1)
        add(p + "wo.weight", [D, D], 0.1)
        add(p + "w1.weight", [D, FFN], 0.1)
        add(p + "w2.weight", [FFN, D], 0.1)
        add(p + "w3.weight", [D, FFN], 0.1)
        add_ones(p + "rms_attn.weight", [D])
        add_ones(p + "rms_ffn.weight", [D])
        add_ones(p + "q_norm.weight", [DH])
        add_ones(p + "k_norm.weight", [DH])
    add_ones("final_rms.weight", [D])

    header: dict = {}
    if metadata is not None:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}
    off = 0
    for name, shape, raw in tensors:
        header[name] = {"dtype": "F32", "shape": shape, "data_offsets": [off, off + len(raw)]}
        off += len(raw)
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(hbytes)))
        fh.write(hbytes)
        for _, _, raw in tensors:
            fh.write(raw)


def _init_git_repo(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)


def _create_calc_fixture(root: Path) -> Tuple[Path, Path]:
    calc = root / "calc.py"
    test_calc = root / "test_calc.py"
    calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
    test_calc.write_text(
        "import unittest\n"
        "from calc import total\n\n"
        "class TestCalc(unittest.TestCase):\n"
        "    def test_positive(self):\n"
        "        self.assertEqual(total(3, 2), 5)\n"
        "    def test_opposite(self):\n"
        "        self.assertEqual(total(-1, 1), 0)\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n",
        encoding="utf-8",
    )
    return calc, test_calc


class TestPlan06AgentContract(unittest.TestCase):
    # ------------------------------------------------------------------
    # 1. Exact v10 tokenizer accounting & dense punctuation (PLAN_06 §2 & §7)
    # ------------------------------------------------------------------
    def test_dense(self):
        state = WorkingState(repo="demo", ticket="fix formatting")
        oracle = BPEReference(ROOT / "vocab_10")
        for cap, reserve in [(1024, 340), (2048, 560), (1024, 320)]:
            text, n = render_step_prompt(state, "1." * 700, preset=cap, reserve_output=reserve)
            self.assertEqual(n, len(oracle.encode(text, True, False)))
            self.assertLessEqual(n + reserve, cap)
            self.assertIn("fix formatting", text)
        # Invalid reserve_output >= preset or <= 0 MUST fail explicitly (no silent 128-token floor)
        with self.assertRaises(ValueError):
            render_step_prompt(state, "x", preset=1024, reserve_output=1024)
        with self.assertRaises(ValueError):
            render_step_prompt(state, "x", preset=1024, reserve_output=0)
        with self.assertRaises(ValueError):
            render_step_prompt(state, "x", preset=1024, reserve_output=1020)

        # Partial observation must record obs_id and obs_retained=False
        text_p, n_p, meta = render_step_prompt_with_meta(
            state, "1." * 700, preset=1024, reserve_output=320, obs_id="deadbeef12345678"
        )
        self.assertFalse(meta["obs_retained"])
        self.assertTrue(meta["obs_truncated"])
        self.assertIn("deadbeef12345678", text_p)
        self.assertIn("read(path,start,end)", text_p)
        self.assertLessEqual(n_p + 320, 1024)

        # Missing vocab_dir must raise explicitly (no silent byte estimate fallback!)
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(FileNotFoundError):
                get_token_counter(vocab_dir=Path(td) / "missing_vocab")

    # ------------------------------------------------------------------
    # 2. Unique span replacement (PLAN_06 §4 & §7)
    # ------------------------------------------------------------------
    def test_duplicate(self):
        raw = b"a = 1\r\na = 1\r\n"
        h = sha256(raw).hexdigest()
        with self.assertRaises(ValueError):
            replace_seen(raw, (h, 1, 2), "a = 1", "a = 2")
        result, start, end = replace_seen(raw, (h, 2, 2), "a = 1", "a = 2")
        self.assertEqual((result, start, end), (b"a = 1\r\na = 2\r\n", 2, 2))
        # Stale digest rejected even though line 1 still matches "a = 1"
        with self.assertRaises(ValueError):
            replace_seen(result, (h, 1, 1), "a = 1", "a = 2")
        # Mixed line endings rejected
        mixed = b"a = 1\r\nb = 2\n"
        hm = sha256(mixed).hexdigest()
        with self.assertRaises(ValueError):
            replace_seen(mixed, (hm, 1, 2), "a = 1", "a = 2")
        # Out-of-file range rejected
        with self.assertRaises(ValueError):
            replace_seen(raw, (h, 1, 5), "a = 1", "a = 2")

    # ------------------------------------------------------------------
    # 3. Strict JSON tool schema, symbols, overlong line, path spaces
    # ------------------------------------------------------------------
    def test_strict_tool_call_schema_and_read_window_controls(self):
        # Valid calls (plain, fenced, thought-prefixed, empty new for delete)
        self.assertEqual(parse_tool_call('{"tool":"read","path":"calc.py","start":1,"end":1}'),
                         {"tool": "read", "path": "calc.py", "start": 1, "end": 1})
        self.assertEqual(
            parse_tool_call('<|think|>inspect first<|/think|>\n```json\n{"tool":"edit","path":"a.py","old":"x","new":""}\n```<|end|>'),
            {"tool": "edit", "path": "a.py", "old": "x", "new": ""},
        )
        # Rejected inputs: malformed, trailing prose, two JSON objects, duplicate keys, unknown field, wrong types
        bad_outputs = [
            "",
            "   ",
            "Here is the call: {\"tool\":\"outline\",\"path\":\"a.py\"}",
            '{"tool":"outline","path":"a.py"} extra prose',
            '{"tool":"outline","path":"a.py"}\n{"tool":"outline","path":"b.py"}',
            '{"tool":"outline","path":"a.py","path":"b.py"}',
            '{"tool":"outline","path":"a.py","extra":1}',
            '{"tool":"read","path":"a.py","start":"1"}',
            '{"tool":"read","path":"a.py","start":true}',
            '{"tool":"read","path":"a.py","start":0}',
            '{"tool":"read","path":"a.py","start":5,"end":2}',
            '{"tool":"read","path":"a.py","symbol":"   "}',
            '{"tool":"edit","path":"a.py","old":"","new":"x"}',
            '{"tool":"edit","path":"a.py","old":"   ","new":"x"}',
            '{"tool":"edit","path":"a.py","old":"x","new":123}',
            '{"tool":"search","query":"   "}',
            '{"tool":"run_test","test":null}',
            '{"tool":"unknown","path":"a.py"}',
        ]
        for raw in bad_outputs:
            self.assertIsNone(parse_tool_call(raw), f"should reject: {raw!r}")

        # Strict symbol matching in read_window (no silent fuzzy selection, reject ambiguous)
        py_src = (
            "def foo():\n    return 1\n\n"
            "class Bar:\n    def foo(self):\n        return 2\n\n"
            "def decodeShortString(x):\n    return x\n"
        )
        with self.assertRaises(ValueError):
            read_window(py_src, symbol="decodeShort", lang="python", path="m.py")
        with self.assertRaises(ValueError):
            read_window(py_src, symbol="foo", lang="python", path="m.py")
        exact = read_window(py_src, symbol="Bar.foo", lang="python", path="m.py")
        self.assertEqual(exact["symbol"], "Bar.foo")
        self.assertEqual(exact["start"], 5)
        with self.assertRaises(ValueError):
            read_window(py_src, start=999, lang="python", path="m.py")

        # Overlong single first line: reject without col window; allow non-authorizing col window
        long_line = "x = '" + ("a" * 500) + "'\n"
        with self.assertRaises(ValueError):
            read_window(long_line, start=1, end=1, max_chars=100, path="min.py")
        col_win = read_window(long_line, start=1, end=1, max_chars=100, path="min.py", col_start=1, col_end=40)
        self.assertFalse(col_win["complete_lines"])
        self.assertEqual(len(col_win["content"]), 40)

        # Search compactor preserves spaces in paths
        spaced = compact_search("src/my folder/calc helper.py:12:def total(a, b):", query="total")
        self.assertIn("src/my folder/calc helper.py:12:", spaced)

        # Unittest error compactor keeps exact file:line, AssertionError, and obs_id
        ut_err = (
            'FAIL: test_positive (test_calc.TestCalc.test_positive)\n'
            'Traceback (most recent call last):\n'
            '  File "/tmp/repo/test_calc.py", line 6, in test_positive\n'
            '    self.assertEqual(total(3, 2), 5)\n'
            'AssertionError: 1 != 5\n'
        )
        comp = compact_test_error("python", ut_err, test_name="required", obs_id="abcdef0123456789")
        self.assertIn("abcdef0123456789", comp)
        self.assertIn("test_calc.py", comp)
        self.assertIn("AssertionError: 1 != 5", comp)

    # ------------------------------------------------------------------
    # 4. Cross-file deterministic fixture (`calc.py` + `test_calc.py`)
    # ------------------------------------------------------------------
    def test_cross_file_deterministic_fixture_and_all_controls(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            store_dir = Path(td) / "sessions"
            root.mkdir()
            _init_git_repo(root)
            calc, test_calc = _create_calc_fixture(root)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

            # Confirm fixture fails BEFORE any agent action
            pre = subprocess.run(
                [sys.executable, "-m", "unittest", "test_calc"],
                cwd=root,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(pre.returncode, 0)
            self.assertIn("AssertionError", pre.stderr)

            runner_fn = make_shell_test_runner(root, f"{sys.executable} -m unittest test_calc", timeout_s=30)
            store = SessionStore(store_dir, repo_root=root)

            # 4a. Golden 4-step sequence from PLAN_06 §7
            prompts_seen: list[str] = []
            seq = iter([
                json.dumps({"tool": "run_test", "test": "unrelated"}),
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])

            def scripted_model(p: str) -> str:
                prompts_seen.append(p)
                return next(seq)

            harness = CompactedRepoHarness(
                repo_root=root,
                repo_name="demo/calc",
                lang="python",
                preset=1024,
                reserve_output=320,
                required_tests=("required",),
                test_runner=runner_fn,
                session_store=store,
            )
            res = harness.run("Fix total in calc.py to add both inputs.", scripted_model, max_steps=6)
            self.assertTrue(res.success)
            self.assertEqual(len(res.steps), 4)
            # Step 1 refused
            self.assertIn("Unknown or missing mandatory check", res.steps[0].observation)
            # Step 2 read rendered visibly in step 3 prompt
            self.assertIn("def total(a, b): return a - b", prompts_seen[2])
            # Step 3 applied exact 1-line change
            self.assertEqual(calc.read_text(encoding="utf-8"), "def total(a, b): return a + b\n")
            # Step 4 passed; only calc.py reported; JA report also lists checks & revision
            self.assertEqual(res.changed_files, ["calc.py"])
            self.assertEqual(res.required_tests_status, {"required": "PASS"})
            self.assertTrue(res.tested_revision)
            self.assertIn("Required checks:\n- required: PASS", res.final_report)
            self.assertIn("Tested revision:", res.final_report)
            ja_report = format_final_report(
                True, res.changed_files, res.edited_files, "PASS required", lang="ja",
                required_tests=("required",), passed_tests=("required",), tested_revision=res.tested_revision,
            )
            self.assertIn("必須チェック:\n- required: PASS", ja_report)
            self.assertIn("検証済みリビジョン:", ja_report)

            # 4b. Delete step 2 (no read before edit) -> no edit, fails
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            seq_no_read = iter([
                json.dumps({"tool": "run_test", "test": "unrelated"}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_nr = harness.run("Fix total.", lambda _p: next(seq_no_read), max_steps=3)
            self.assertFalse(res_nr.success)
            self.assertEqual(calc.read_text(encoding="utf-8"), "def total(a, b): return a - b\n")
            self.assertEqual(res_nr.changed_files, [])

            # 4c. Replace step 3 with incorrect change -> fails, failure preserved & archived in store
            seq_wrong = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a * b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_bad = harness.run("Fix total.", lambda _p: next(seq_wrong), max_steps=3)
            self.assertFalse(res_bad.success)
            self.assertIn("AssertionError", res_bad.final_observation)
            self.assertIn("FAIL required", res_bad.final_report)
            self.assertTrue(res_bad.steps[-1].obs_id)
            raw_test_log = store.load_observation(res_bad.steps[-1].obs_id)
            self.assertIn("test_calc.py", raw_test_log)

            # 4d. Two required checks + edit after first passes -> BOTH must rerun on final bytes
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            check_calls: list[str] = []

            def two_checks(name: str):
                check_calls.append(name)
                if name == "unit":
                    return runner_fn(name)
                if name == "style":
                    src = calc.read_text(encoding="utf-8")
                    return ("# ok" in src), ("style ok" if "# ok" in src else "missing # ok comment")
                return False, "unknown"

            harness2 = CompactedRepoHarness(
                repo_root=root,
                repo_name="demo/calc",
                lang="python",
                preset=1024,
                reserve_output=320,
                required_tests=("unit", "style"),
                test_runner=two_checks,
            )
            seq_two = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "unit"}),      # passes unit; style still pending
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a + b", "new": "return a + b  # ok"}),
                json.dumps({"tool": "run_test", "test": "style"}),     # passes style, but unit was invalidated by edit!
                json.dumps({"tool": "run_test", "test": "unit"}),      # reruns unit on final bytes -> BOTH pass!
            ])
            res_two = harness2.run("Fix total and add # ok.", lambda _p: next(seq_two), max_steps=8)
            self.assertTrue(res_two.success)
            self.assertEqual(check_calls, ["unit", "style", "unit"])
            self.assertIn("Pending: unit", res_two.steps[5].observation)

            # 4e. Reverted edit is NOT a change and cannot pass
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            seq_rev = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a + b", "new": "return a - b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_rev = harness.run("Fix total.", lambda _p: next(seq_rev), max_steps=5)
            self.assertFalse(res_rev.success)
            self.assertEqual(res_rev.changed_files, [])
            self.assertIn("No effective repair yet", res_rev.steps[-1].observation)

            # 4f. A->B->A->B loop detection + invalidation on edit + parse errors consume budget
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            seq_loop = iter([
                "not json at all",
                json.dumps({"tool": "search", "query": "total"}),
                json.dumps({"tool": "outline", "path": "calc.py"}),
                json.dumps({"tool": "search", "query": "total"}),
                json.dumps({"tool": "outline", "path": "calc.py"}),  # A->B->A->B blocked!
            ])
            res_loop = harness.run("Fix total.", lambda _p: next(seq_loop), max_steps=5)
            self.assertFalse(res_loop.success)
            self.assertIn("Invalid JSON", res_loop.steps[0].observation)
            self.assertIn("cycle detected", res_loop.steps[4].observation)

            # 4g. Partial-prompt read does NOT authorize edit
            big_py = root / "big.py"
            big_py.write_text("\n".join(f"v_{i} = '{'z' * 40}'" for i in range(40)) + "\n", encoding="utf-8")
            seq_partial = iter([
                json.dumps({"tool": "read", "path": "big.py", "start": 1, "end": 40}),
                json.dumps({"tool": "edit", "path": "big.py", "old": "v_0 = '", "new": "v_0 = 'X"}),
            ])
            tight_harness = CompactedRepoHarness(
                repo_root=root,
                repo_name="demo/calc",
                lang="python",
                preset=512,
                reserve_output=320,  # only 192 input tokens -> big.py read will be partially trimmed!
                required_tests=("required",),
                test_runner=runner_fn,
            )
            res_part = tight_harness.run("Edit big.py.", lambda _p: next(seq_partial), max_steps=2)
            self.assertFalse(res_part.success)
            self.assertFalse(res_part.steps[1].obs_retained)
            self.assertIn("Edit failed", res_part.steps[1].observation)
            self.assertIn("v_0 = 'zzzz", big_py.read_text(encoding="utf-8"))

            # 4h. Unresolved manual requirement prevents verified green repair
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            manual_harness = CompactedRepoHarness(
                repo_root=root,
                repo_name="demo/calc",
                lang="python",
                preset=1024,
                reserve_output=320,
                required_tests=("required",),
                test_runner=runner_fn,
                manual_requirements=("Confirm browser visual layout",),
            )
            seq_man = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_man = manual_harness.run("Fix total.", lambda _p: next(seq_man), max_steps=3)
            self.assertFalse(res_man.success)
            self.assertEqual(res_man.pending_manual_checks, ["Confirm browser visual layout"])
            self.assertIn("Pending manual checks:", res_man.final_report)

    # ------------------------------------------------------------------
    # 5. Native CLI contract, real ./build-agent/infer parity, strict_context, exit codes 0/1/2
    # ------------------------------------------------------------------
    def test_cli_argv_native_binary_strict_context_and_exit_codes(self):
        infer_bin = ROOT / "build-agent" / "infer"
        if not infer_bin.is_file():
            self.skipTest("build-agent/infer not built")

        count = get_token_counter(vocab_dir=ROOT / "vocab_10")
        v_hashes = compute_vocab_hashes(ROOT / "vocab_10")
        tiny_cfg = {
            "vocab_size": 98304,
            "d_model": 16,
            "n_layers": 1,
            "n_q_heads": 2,
            "n_kv_heads": 2,
            "d_head": 8,
            "ffn_dim": 32,
            "max_seq_len": 1024,
            "rms_norm_eps": 1e-6,
            "rope_theta": 500000.0,
            "rope_theta_global": 500000.0,
            "rope_theta_local": 10000.0,
            "swa_window": 2048,
            "global_attn_every": 4,
            "qk_norm": True,
            "bos_token_id": 0,
            "eos_token_id": 4,
            "pad_token_id": 15,
        }

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            cfg_p = tdp / "tiny_v10.json"
            cfg_p.write_text(json.dumps(tiny_cfg), encoding="utf-8")
            ckpt_p = tdp / "tiny_v10.safetensors"
            _write_tiny_v10_safetensors(ckpt_p, tiny_cfg, metadata=v_hashes)

            # 5a. Asset verification accepts valid v10 checkpoint + matching tokenizer hashes
            cfg_loaded, cnt_loaded, meta = verify_checkpoint_and_assets(
                ckpt_p, cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320
            )
            self.assertEqual(cfg_loaded["vocab_size"], 98304)
            self.assertEqual(meta["vocab_hashes"]["vocab_txt_sha256"], v_hashes["vocab_txt_sha256"])

            # Reject mismatched recorded tokenizer hash in checkpoint metadata
            bad_ckpt = tdp / "bad_hash.safetensors"
            _write_tiny_v10_safetensors(
                bad_ckpt, tiny_cfg, metadata={**v_hashes, "vocab_txt_sha256": "0" * 64}
            )
            with self.assertRaises(ValueError):
                verify_checkpoint_and_assets(bad_ckpt, cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320)

            # Reject CLI preset exceeding smaller verified checkpoint max_seq_len
            cap_ckpt = tdp / "cap512.safetensors"
            _write_tiny_v10_safetensors(
                cap_ckpt, tiny_cfg, metadata={**v_hashes, "checkpoint_max_seq_len": "512"}
            )
            with self.assertRaises(ValueError):
                verify_checkpoint_and_assets(cap_ckpt, cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320)

            # Reject config vocab_size != 98304
            bad_cfg_p = tdp / "bad_cfg.json"
            bad_cfg_p.write_text(json.dumps({**tiny_cfg, "vocab_size": 32000}), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_checkpoint_and_assets(ckpt_p, bad_cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320)

            # 5b. CLI mock captures exact argv (no --temp, no --chat_format)
            state = WorkingState(repo="demo/calc", ticket="Fix total in calc.py")
            prompt, ptoks = render_step_prompt(state, "Start.", preset=1024, reserve_output=320, token_fn=cnt_loaded)
            captured_cmds: list[list[str]] = []

            def fake_run(cmd, **_kw):
                captured_cmds.append(list(cmd))
                return subprocess.CompletedProcess(
                    cmd, 0, stdout='{"tool":"search","query":"total"}\n',
                    stderr=f"[infer] prompt_tokens={ptoks} max_new_tokens=320 ctx=1024 truncated=0\n",
                )

            with mock.patch("subprocess.run", side_effect=fake_run):
                mfn = make_infer_model_fn(
                    infer_bin, ckpt_p, 320, 0.0,
                    config=cfg_p, vocab_dir=ROOT / "vocab_10", preset=1024, count=cnt_loaded,
                )
                out = mfn(prompt)
            self.assertEqual(out, '{"tool":"search","query":"total"}')
            argv = captured_cmds[0]
            self.assertNotIn("--temp", argv)
            self.assertNotIn("--chat_format", argv)
            self.assertIn("--temperature", argv)
            self.assertIn("--config", argv)
            self.assertIn("--vocab", argv)
            self.assertIn("--ctx", argv)
            self.assertIn("--strict_context", argv)
            self.assertIn("--max_tokens", argv)

            # 5c. REAL ./build-agent/infer binary reads the SAME rendered prompt:
            #     native stderr prompt_tokens MUST equal renderer count, exact fit accepted, +1 rejected!
            max_new = 4
            exact_ctx = ptoks + max_new
            real_ok = subprocess.run(
                [
                    str(infer_bin),
                    "--model", str(ckpt_p),
                    "--config", str(cfg_p),
                    "--vocab", str(ROOT / "vocab_10"),
                    "--ctx", str(exact_ctx),
                    "--strict_context",
                    "--max_tokens", str(max_new),
                    "--temperature", "0",
                    "--prompt", prompt,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(real_ok.returncode, 0, real_ok.stderr)
            m_pt = re.search(r"\[infer\]\s+prompt_tokens=(\d+)\s+max_new_tokens=(\d+)\s+ctx=(\d+)\s+truncated=(\d+)", real_ok.stderr)
            self.assertIsNotNone(m_pt, real_ok.stderr)
            self.assertEqual(int(m_pt.group(1)), ptoks)
            self.assertEqual(int(m_pt.group(4)), 0)

            # +1 overflow (ctx = ptoks + max_new - 1): rejected BEFORE model call by wrapper
            wrapper_over = make_infer_model_fn(
                infer_bin, ckpt_p, max_new, 0.0,
                config=cfg_p, vocab_dir=ROOT / "vocab_10", preset=exact_ctx - 1, count=cnt_loaded,
            )
            with self.assertRaises(ValueError):
                wrapper_over(prompt)

            # AND rejected with nonzero (rc=2) by native binary --strict_context if called independently!
            real_over = subprocess.run(
                [
                    str(infer_bin),
                    "--model", str(ckpt_p),
                    "--config", str(cfg_p),
                    "--vocab", str(ROOT / "vocab_10"),
                    "--ctx", str(exact_ctx - 1),
                    "--strict_context",
                    "--max_tokens", str(max_new),
                    "--temperature", "0",
                    "--prompt", prompt,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(real_over.returncode, 2, real_over.stderr)

            # 5d. make_shell_test_runner rejects {test} placeholder & empty argv, propagates timeout
            with self.assertRaises(ValueError):
                make_shell_test_runner(tdp, "pytest {test}")
            with self.assertRaises(ValueError):
                make_shell_test_runner(tdp, "   ")
            timeout_runner = make_shell_test_runner(
                tdp, f"{sys.executable} -c 'import time; time.sleep(5)'", timeout_s=1
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                timeout_runner("required")

            # 5e. End-to-end run_agent_cli.py exit codes: 0 (verified), 1 (unresolved), 2 (infra failure)
            repo = tdp / "cli_repo"
            repo.mkdir()
            _init_git_repo(repo)
            _create_calc_fixture(repo)
            subprocess.run(["git", "add", "."], cwd=repo, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=repo, check=True)

            # Stub infer executable returning valid JSON tool calls across invocations
            state_file = tdp / "stub_step.txt"
            state_file.write_text("0", encoding="utf-8")
            stub_bin = tdp / "stub_infer.py"
            stub_bin.write_text(
                f"#!{sys.executable}\n"
                "import json, sys\n"
                "from pathlib import Path\n"
                f"sf = Path({str(state_file)!r})\n"
                "assert '--temp' not in sys.argv and '--temperature' in sys.argv and '--strict_context' in sys.argv\n"
                "idx = int(sf.read_text())\n"
                "sf.write_text(str(idx + 1))\n"
                "actions = [\n"
                '  {"tool":"run_test","test":"unrelated"},\n'
                '  {"tool":"read","path":"calc.py","start":1,"end":1},\n'
                '  {"tool":"edit","path":"calc.py","old":"return a - b","new":"return a + b"},\n'
                '  {"tool":"run_test","test":"required"},\n'
                "]\n"
                "print(json.dumps(actions[min(idx, len(actions)-1)]))\n",
                encoding="utf-8",
            )
            os.chmod(stub_bin, 0o755)

            cli = str(ROOT / "scripts/agent_compaction/run_agent_cli.py")
            base_cli_cmd = [
                sys.executable, "-B", cli,
                "--repo", str(repo),
                "--lang", "python",
                "--infer_bin", str(stub_bin),
                "--model", str(ckpt_p),
                "--config", str(cfg_p),
                "--vocab_dir", str(ROOT / "vocab_10"),
                "--preset", "1024",
                "--max_new_tokens", "320",
                "--max_steps", "6",
                "--temp", "0",
                "--test_cmd", f"{sys.executable} -m unittest test_calc",
                "--ticket", "Fix total in calc.py to add both inputs.",
            ]
            # Exit 0: verified repair
            p0 = subprocess.run(base_cli_cmd, capture_output=True, text=True, timeout=30)
            self.assertEqual(p0.returncode, 0, p0.stderr + p0.stdout)
            self.assertIn("Changed files:\n- calc.py", p0.stdout)

            # Exit 1: unresolved ticket (only 1 step allowed after resetting calc.py)
            (repo / "calc.py").write_text("def total(a, b): return a - b\n", encoding="utf-8")
            state_file.write_text("0", encoding="utf-8")
            p1 = subprocess.run(
                base_cli_cmd + ["--max_steps", "1"], capture_output=True, text=True, timeout=30
            )
            self.assertEqual(p1.returncode, 1, p1.stderr + p1.stdout)

            # Exit 2: infrastructure failure (test timeout)
            state_file.write_text("1", encoding="utf-8")
            p2_to = subprocess.run(
                [
                    sys.executable, "-B", cli,
                    "--repo", str(repo), "--lang", "python",
                    "--infer_bin", str(stub_bin), "--model", str(ckpt_p),
                    "--config", str(cfg_p), "--vocab_dir", str(ROOT / "vocab_10"),
                    "--preset", "1024", "--max_new_tokens", "320", "--max_steps", "5",
                    "--test_timeout", "1",
                    "--test_cmd", f"{sys.executable} -c 'import time; time.sleep(5)'",
                    "--ticket", "Fix total.",
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(p2_to.returncode, 2, p2_to.stderr + p2_to.stdout)
            self.assertIn("Infrastructure failure", p2_to.stderr)

            # Exit 2: infrastructure failure (mismatched tokenizer hash)
            p2_hash = subprocess.run(
                [
                    sys.executable, "-B", cli,
                    "--repo", str(repo), "--lang", "python",
                    "--infer_bin", str(stub_bin), "--model", str(bad_ckpt),
                    "--config", str(cfg_p), "--vocab_dir", str(ROOT / "vocab_10"),
                    "--preset", "1024", "--max_new_tokens", "320",
                    "--test_cmd", f"{sys.executable} -m unittest test_calc",
                    "--ticket", "Fix total.",
                ],
                capture_output=True, text=True, timeout=30,
            )
            self.assertEqual(p2_hash.returncode, 2, p2_hash.stderr + p2_hash.stdout)
            self.assertIn("Infrastructure failure", p2_hash.stderr)

    # ------------------------------------------------------------------
    # 6. External drift during tests, pre-existing work, crash before/after replace, log corruption
    # ------------------------------------------------------------------
    def test_workspace_drift_and_crash_recovery_intents(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "repo"
            store_dir = Path(td) / "external_store"
            root.mkdir()
            _init_git_repo(root)
            calc, _ = _create_calc_fixture(root)
            helper = root / "helper.py"
            helper.write_text("X = 1\n", encoding="utf-8")
            staged_file = root / "staged_wip.py"
            staged_file.write_text("S = 1\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

            # Pre-existing staged change + unstaged change + untracked file
            staged_file.write_text("S = 2\n", encoding="utf-8")
            subprocess.run(["git", "add", "staged_wip.py"], cwd=root, check=True)
            (root / "untracked_user.txt").write_text("keep me\n", encoding="utf-8")

            # SessionStore MUST reject path inside target repository
            with self.assertRaises(ValueError):
                SessionStore(root / ".agent_logs", repo_root=root)

            store = SessionStore(store_dir, repo_root=root)

            # 6a. External edit to a SECOND file (`helper.py`) during tests invalidates test pass
            mutated_once = False

            def drift_during_test(_name: str):
                nonlocal mutated_once
                if not mutated_once:
                    mutated_once = True
                    helper.write_text("X = 999\n", encoding="utf-8")
                return True, "OK"

            h_drift = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=drift_during_test, session_store=store,
            )
            seq_d = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_d = h_drift.run("Fix total.", lambda _p: next(seq_d), max_steps=3)
            self.assertFalse(res_d.success)
            self.assertIn("Workspace changed during tests", res_d.steps[-1].observation)
            self.assertIn("helper.py", res_d.external_drift)
            self.assertEqual(res_d.changed_files, ["calc.py"])
            self.assertNotIn("staged_wip.py", res_d.changed_files)
            self.assertNotIn("untracked_user.txt", res_d.changed_files)

            # 6b. Crash immediately BEFORE os.replace -> disk still at before-hash -> resume requires fresh read
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            helper.write_text("X = 1\n", encoding="utf-8")
            real_runner = make_shell_test_runner(root, f"{sys.executable} -m unittest test_calc")
            h_pre = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=real_runner, session_store=store,
                session_id="crash-before",
            )
            h_pre._before_replace_hook = lambda _rel: (_ for _ in ()).throw(_SimulatedCrash("crash before replace"))
            seq_pre = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
            ])
            with self.assertRaises(_SimulatedCrash):
                h_pre.run("Fix total.", lambda _p: next(seq_pre), max_steps=4)
            # File was NOT modified before crash
            self.assertEqual(calc.read_text(encoding="utf-8"), "def total(a, b): return a - b\n")

            # Resume: attempting edit without fresh read MUST fail; fresh read + edit + run_test succeeds!
            h_pre_resume = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=real_runner, session_store=store,
            )
            seq_pre_r = iter([
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),  # rejected!
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_pre_r = h_pre_resume.resume("crash-before", lambda _p: next(seq_pre_r), max_steps=6)
            self.assertTrue(res_pre_r.success)
            self.assertIn("Edit failed", res_pre_r.steps[0].observation)
            self.assertEqual(res_pre_r.changed_files, ["calc.py"])
            self.assertEqual(staged_file.read_text(encoding="utf-8"), "S = 2\n")
            self.assertEqual((root / "untracked_user.txt").read_text(encoding="utf-8"), "keep me\n")

            # 6c. Crash immediately AFTER os.replace (before edit_complete) -> resume recovers edit without re-applying!
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            h_post = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=real_runner, session_store=store,
                session_id="crash-after",
            )
            h_post._after_replace_hook = lambda _rel: (_ for _ in ()).throw(_SimulatedCrash("crash after replace"))
            seq_post = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
            ])
            with self.assertRaises(_SimulatedCrash):
                h_post.run("Fix total.", lambda _p: next(seq_post), max_steps=4)
            # Edit already landed on disk before crash
            self.assertEqual(calc.read_text(encoding="utf-8"), "def total(a, b): return a + b\n")

            # Append a truncated partial last record simulating mid-flush crash at tail
            log_p = store.log_path("crash-after")
            with log_p.open("ab") as f:
                f.write(b'{"schema_version":1,"seq":99,"type":"partial_trun')

            h_post_resume = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=real_runner, session_store=store,
            )
            # Only need to rerun required test — edit was recovered without duplicate write!
            seq_post_r = iter([json.dumps({"tool": "run_test", "test": "required"})])
            res_post_r = h_post_resume.resume("crash-after", lambda _p: next(seq_post_r), max_steps=3)
            self.assertTrue(res_post_r.success)
            self.assertEqual(res_post_r.changed_files, ["calc.py"])
            self.assertTrue((store_dir / "crash-after.partial_tail.txt").is_file())
            # Subsequent recovery still parses cleanly (no interior corruption introduced!)
            rec_again = store.recover("crash-after", root)
            self.assertEqual(rec_again.after["calc.py"], sha256(calc.read_bytes()).hexdigest())

            # 6d. Crash with conflicting disk bytes (neither before nor after) -> ReconciliationError
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            h_conf = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=real_runner, session_store=store,
                session_id="crash-conflict",
            )
            h_conf._before_replace_hook = lambda _rel: (_ for _ in ()).throw(_SimulatedCrash("crash"))
            seq_c = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
            ])
            with self.assertRaises(_SimulatedCrash):
                h_conf.run("Fix total.", lambda _p: next(seq_c), max_steps=3)
            calc.write_text("def total(a, b): return 42  # external conflict\n", encoding="utf-8")
            with self.assertRaises(ReconciliationError):
                store.recover("crash-conflict", root)

            # 6e. P6-C1 regression: double-recovery after crash-before + subsequent edit, AND mid-edit ValueError
            # Restore calc.py to crash-before's completed state (6d overwrote it with `42`) and verify clean recovery!
            calc.write_text("def total(a, b): return a + b\n", encoding="utf-8")
            rec_before_again = store.recover("crash-before", root)
            self.assertIn("calc.py", rec_before_again.after)

            # Mid-edit ValueError ("changed during edit") after record_edit_intent must emit edit_aborted
            calc.write_text("def total(a, b): return a - b\n", encoding="utf-8")
            h_abort = CompactedRepoHarness(
                repo_root=root, repo_name="demo", lang="python", preset=1024, reserve_output=320,
                required_tests=("required",), test_runner=real_runner, session_store=store,
                session_id="abort-then-edit",
            )
            fired = {"once": False}
            def _abort_once(_rel: str):
                if not fired["once"]:
                    fired["once"] = True
                    # Simulate concurrent disk change before replace -> triggers edit_aborted and updates rev
                    calc.write_text("def total(a, b): return a - b  # v2\n", encoding="utf-8")
                    raise ValueError("changed during edit")
            h_abort._before_replace_hook = _abort_once
            seq_abort = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 1}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b  # v2", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_abort = h_abort.run("Fix total.", lambda _p: next(seq_abort), max_steps=6)
            self.assertTrue(res_abort.success)
            rec_abort = store.recover("abort-then-edit", root)
            self.assertEqual(rec_abort.after["calc.py"], sha256(calc.read_bytes()).hexdigest())

            # 6f. Interior log corruption MUST be rejected
            corrupt_log = store.log_path("crash-before")
            lines = corrupt_log.read_text(encoding="utf-8").splitlines()
            lines.insert(1, "{corrupt interior json")
            corrupt_log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with self.assertRaises(LogCorruptionError):
                store.recover("crash-before", root)

    # ------------------------------------------------------------------
    # 7. 1,050-file repo, delayed JSON-key exception at step 25, forced compaction, 10/25/50-step recovery
    # ------------------------------------------------------------------
    def test_large_repo_1050_files_delayed_constraint_and_10_25_50_step_recovery(self):
        t0 = time.monotonic()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "big_repo"
            store_dir = Path(td) / "big_sessions"
            root.mkdir()
            _init_git_repo(root)

            # Populate 1,046 background modules across packages (1,050 files total)
            for pkg_i in range(20):
                pdir = root / f"pkg_{pkg_i:02d}"
                pdir.mkdir(parents=True, exist_ok=True)
                for mod_i in range(52 if pkg_i < 19 else 58):
                    (pdir / f"mod_{mod_i:03d}.py").write_text(
                        f"VALUE_{pkg_i}_{mod_i} = {pkg_i * 100 + mod_i}\n",
                        encoding="utf-8",
                    )

            # Core target files: model, serializer (public JSON key "total"), caller, contract test
            inv_dir = root / "src" / "invoice"
            inv_dir.mkdir(parents=True, exist_ok=True)
            (root / "src" / "__init__.py").write_text("", encoding="utf-8")
            (inv_dir / "__init__.py").write_text("", encoding="utf-8")
            (inv_dir / "model.py").write_text(
                "class Invoice:\n"
                "    def __init__(self, amount: int):\n"
                "        self.total = amount\n",
                encoding="utf-8",
            )
            (inv_dir / "serializer.py").write_text(
                "from src.invoice.model import Invoice\n\n"
                "def serialize_invoice(inv: Invoice) -> dict:\n"
                '    return {"total": inv.total}\n',
                encoding="utf-8",
            )
            (inv_dir / "caller.py").write_text(
                "from src.invoice.model import Invoice\n\n"
                "def double_amount(inv: Invoice) -> int:\n"
                "    return inv.total * 2\n",
                encoding="utf-8",
            )
            tests_dir = root / "tests"
            tests_dir.mkdir(parents=True, exist_ok=True)
            (tests_dir / "__init__.py").write_text("", encoding="utf-8")
            (tests_dir / "test_invoice_contract.py").write_text(
                "import unittest\n"
                "from src.invoice.model import Invoice\n"
                "from src.invoice.serializer import serialize_invoice\n"
                "from src.invoice.caller import double_amount\n\n"
                "class TestInvoiceContract(unittest.TestCase):\n"
                "    def test_internal_rename_and_public_json_key(self):\n"
                "        inv = Invoice(50)\n"
                "        self.assertTrue(hasattr(inv, 'grossTotal'))\n"
                "        self.assertFalse(hasattr(inv, 'total'))\n"
                "        self.assertEqual(inv.grossTotal, 50)\n"
                "        self.assertEqual(double_amount(inv), 100)\n"
                '        self.assertEqual(serialize_invoice(inv), {"total": 50})\n\n'
                "if __name__ == '__main__':\n"
                "    unittest.main()\n",
                encoding="utf-8",
            )
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init 1050 files"], cwd=root, check=True)

            total_files = sum(1 for _ in root.rglob("*.py"))
            self.assertGreaterEqual(total_files, 1050)

            count = get_token_counter(ROOT)
            store = SessionStore(store_dir, repo_root=root)
            test_runner = make_shell_test_runner(
                root, f"{sys.executable} -m unittest tests/test_invoice_contract.py", timeout_s=30
            )
            ticket = "Rename Invoice.total to grossTotal internally across src/invoice; update callers and pass contract tests."
            delayed_exception = 'Keep public JSON key "total" unchanged in serialize_invoice'

            all_prompts: list[tuple[int, str, int]] = []
            step_counter = [0]

            # Build a 52-step realistic exploration/compaction/edit/verify plan interrupted at 10, 25, and 50!
            # Steps 1..10: explore packages + model
            phase1_actions = [
                json.dumps({"tool": "search", "query": f"VALUE_{i:02d}_0" if i < 8 else "self.total"})
                for i in range(9)
            ] + [json.dumps({"tool": "outline", "path": "src/invoice/model.py"})]

            # Steps 11..25: inspect more files + serializer + contract test + edit model
            phase2_actions = [
                json.dumps({"tool": "search", "query": f"VALUE_0{(i % 9) + 1}_{i + 2}"})
                for i in range(11)
            ] + [
                json.dumps({"tool": "read", "path": "src/invoice/model.py", "start": 1, "end": 3}),
                json.dumps({"tool": "edit", "path": "src/invoice/model.py", "old": "self.total = amount", "new": "self.grossTotal = amount"}),
                json.dumps({"tool": "read", "path": "src/invoice/serializer.py", "start": 1, "end": 4}),
                json.dumps({"tool": "read", "path": "tests/test_invoice_contract.py", "start": 1, "end": 16}),
            ]

            # Steps 26..50: pin delayed exception at step 25 recovery; force compaction with dense search/reads,
            # edit caller and serializer while keeping JSON key "total", interrupt again at step 50!
            phase3_actions = [
                json.dumps({"tool": "search", "query": f"VALUE_1{(i % 9)}_{i + 5}"})
                for i in range(21)
            ] + [
                json.dumps({"tool": "read", "path": "src/invoice/caller.py", "start": 1, "end": 4}),
                json.dumps({"tool": "edit", "path": "src/invoice/caller.py", "old": "return inv.total * 2", "new": "return inv.grossTotal * 2"}),
                json.dumps({"tool": "read", "path": "src/invoice/serializer.py", "start": 1, "end": 4}),
                json.dumps({"tool": "edit", "path": "src/invoice/serializer.py", "old": 'return {"total": inv.total}', "new": 'return {"total": inv.grossTotal}'}),
            ]

            # Steps 51..52 (after 50-step interruption): re-verify contract test after recovery!
            phase4_actions = [
                json.dumps({"tool": "run_test", "test": "contract"}),
            ]

            def make_model(actions):
                it = iter(actions)

                def fn(p: str) -> str:
                    step_counter[0] += 1
                    pt = count(p)
                    self.assertLessEqual(pt + 320, 1024)
                    all_prompts.append((step_counter[0], p, pt))
                    return next(it)

                return fn

            harness = CompactedRepoHarness(
                repo_root=root, repo_name="demo/invoice", lang="python", preset=1024, reserve_output=320,
                required_tests=("contract",), test_runner=test_runner, session_store=store,
                session_id="invoice-50step",
            )
            # Segment 1: steps 1..10 (interrupted at step 10)
            r1 = harness.run(ticket, make_model(phase1_actions), max_steps=10)
            self.assertFalse(r1.success)
            self.assertEqual(r1.steps[-1].step, 10)

            # Segment 2: resume at step 11..25 (interrupted at step 25)
            r2 = harness.resume("invoice-50step", make_model(phase2_actions), max_steps=15)
            self.assertFalse(r2.success)
            self.assertEqual(r2.steps[-1].step, 25)

            # Segment 3: resume at step 26..50 WITH delayed JSON-key exception pinned at step 25!
            r3 = harness.resume(
                "invoice-50step",
                make_model(phase3_actions),
                max_steps=25,
                additional_constraints=(delayed_exception,),
            )
            self.assertFalse(r3.success)
            self.assertEqual(r3.steps[-1].step, 50)

            # Segment 4: resume after 50-step interruption -> exception MUST still be retained; run contract test!
            r4 = harness.resume("invoice-50step", make_model(phase4_actions), max_steps=2)
            self.assertTrue(r4.success)
            self.assertEqual(r4.steps[-1].step, 51)

            # Verify delayed exception present in EVERY prompt from step 26 onward (across recovery & compaction!)
            post_25_prompts = [p for st_no, p, _ in all_prompts if st_no >= 26]
            self.assertEqual(len(post_25_prompts), 26)
            self.assertTrue(all(delayed_exception in p for p in post_25_prompts))

            # Verify metrics: file recall, action count, prompt token sum, test outcomes, elapsed time
            expected_files = {"src/invoice/model.py", "src/invoice/serializer.py", "src/invoice/caller.py"}
            recalled_files = set(r4.changed_files)
            file_recall = len(expected_files & recalled_files) / len(expected_files)
            prompt_tok_sum = sum(pt for _, _, pt in all_prompts)
            elapsed = time.monotonic() - t0
            self.assertEqual(file_recall, 1.0)
            self.assertEqual(recalled_files, expected_files)
            self.assertEqual(r4.required_tests_status, {"contract": "PASS"})
            self.assertEqual(len(all_prompts), 51)
            self.assertGreater(prompt_tok_sum, 0)
            self.assertGreater(elapsed, 0.0)

    # ------------------------------------------------------------------
    # 8. Training trajectory parity (`scripts/code11/compacted_steps.py`)
    # ------------------------------------------------------------------
    def test_training_parity_compacted_steps(self):
        if str(ROOT / "scripts/code11") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts/code11"))
        if str(ROOT / "scripts/typescript_addon") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))
        import compacted_steps as cs

        # Must NOT import corpus.native into compacted_steps
        self.assertFalse(hasattr(cs, "native"))

        # Exact v10 token parity with runtime get_token_counter & BPEReference
        tok_len = cs.make_v10_tok_len(ROOT / "vocab_10")
        rt_count = get_token_counter(vocab_dir=ROOT / "vocab_10")
        sample = "<|system|>Choose one JSON tool call.<|user|>1.2.3.日本語<|assistant|>"
        self.assertEqual(tok_len(sample.encode("utf-8")), rt_count(sample))

        # Concatenated prompt + action + <|end|> check rejects over-budget rows with stage:reason counts
        rejects: Counter = Counter()
        st = WorkingState(repo="org/demo", ticket="Fix calc.py", inspected=["calc.py:L1-L1"])
        obs = "Read calc.py (L1-L1/1):\ndef total(a, b): return a - b"
        prompt_chat, _ = render_step_prompt(st, obs, preset=1024, reserve_output=340, token_fn=rt_count)
        good_edit = json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"})
        ok, full = cs.validate_concatenated_example(
            "sft", prompt_chat, good_edit, 1024, tok_len, rejects, state=st, obs_str=obs
        )
        self.assertTrue(ok)
        self.assertLessEqual(tok_len(full.encode("utf-8")), 1024)

        # Over-budget rejected (never truncated!)
        ok_over, _ = cs.validate_concatenated_example(
            "sft", prompt_chat, good_edit, 10, tok_len, rejects, state=st, obs_str=obs
        )
        self.assertFalse(ok_over)
        self.assertEqual(rejects["sft:over_budget"], 1)

        # Edit without observed unique range rejected
        st_no_read = WorkingState(repo="org/demo", ticket="Fix calc.py")
        ok_no_obs, _ = cs.validate_concatenated_example(
            "sft", prompt_chat, good_edit, 1024, tok_len, rejects, state=st_no_read, obs_str="Outline calc.py"
        )
        self.assertFalse(ok_no_obs)
        self.assertEqual(rejects["sft:edit_missing_observed_range"], 1)

        # All 5 hard-negative DPO pairs generated, valid JSON, and <= 1024 v10 tokens
        seen_dpo = set()
        meta = dict(
            task="demo::t1", lang="en", code_lang="python", repo="org/demo",
            commit="abc123", source="unit", revision="abc123", license="MIT",
        )
        hrows = cs.build_hard_negative_dpo_rows(
            tok_len, repo="org/demo", path="src/invoice.py", lang="python",
            meta=meta, rejects=rejects, seen_dpo=seen_dpo,
        )
        objectives = {r["objective"] for r in hrows}
        self.assertEqual(
            objectives,
            {
                "hard_neg_stale_read",
                "hard_neg_wrong_duplicate",
                "hard_neg_unrelated_success",
                "hard_neg_forgotten_api_constraint",
                "hard_neg_edit_after_pass",
            },
        )
        for r in hrows:
            self.assertIsNotNone(parse_tool_call(r["chosen"]))
            self.assertIsNotNone(parse_tool_call(r["rejected"]))
            chat_p = f"<|system|>{r['system']}<|user|>{r['prompt']}<|assistant|>"
            self.assertLessEqual(tok_len((chat_p + r["chosen"] + "<|end|>").encode("utf-8")), 1024)
            self.assertLessEqual(tok_len((chat_p + r["rejected"] + "<|end|>").encode("utf-8")), 1024)

        # Fork-aware split keeps forks in the exact same train/eval bucket as upstream
        fork_map = {"myuser/upstream-repo": "org/upstream-repo"}
        self.assertEqual(
            cs.is_eval_repo_family("myuser/upstream-repo", fork_map=fork_map),
            cs.is_eval_repo_family("org/upstream-repo", fork_map=fork_map),
        )
        self.assertEqual(
            cs.canonical_repo_family("ForkUser/Repo.git", fork_parent="Org/Repo"),
            "org/repo",
        )

    def test_tier1_plan06_regressions(self):
        """Regressions for P6-H1 (trailing blank line read auth), P6-H2 (strict hash & tensor checks),
        P6-H3/H4 (compacted_steps obs_retained & OpenHands msgs[i+1]), P6-H5 (malformed max_seq_len),
        and P6-H6 (loop_key strips variable obs_id)."""
        if str(ROOT / "scripts/code11") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts/code11"))
        if str(ROOT / "scripts/typescript_addon") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))
        import compacted_steps as cs

        v_hashes = compute_vocab_hashes(ROOT / "vocab_10")
        tiny_cfg = {
            "vocab_size": 98304, "d_model": 16, "n_layers": 1, "n_q_heads": 2,
            "n_kv_heads": 2, "d_head": 8, "ffn_dim": 32, "max_seq_len": 1024,
            "rms_norm_eps": 1e-6, "rope_theta": 500000.0, "rope_theta_global": 500000.0,
            "rope_theta_local": 10000.0, "swa_window": 2048, "global_attn_every": 4,
            "qk_norm": True, "bos_token_id": 0, "eos_token_id": 4, "pad_token_id": 15,
        }

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)

            # P6-H1: Read window ending in trailing blank line authorizes edit!
            repo_h1 = tdp / "repo_h1"
            repo_h1.mkdir()
            f_blank = repo_h1 / "calc.py"
            f_blank.write_text("def total(a, b):\n    return a - b\n\n", encoding="utf-8")
            h1 = CompactedRepoHarness(
                repo_root=repo_h1, repo_name="demo/h1", lang="python",
                preset=1024, reserve_output=320, required_tests=("required",),
                test_runner=lambda _t: ("return a + b" in f_blank.read_text(encoding="utf-8"), "ok"),
            )
            seq_h1 = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 3}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"}),
                json.dumps({"tool": "run_test", "test": "required"}),
            ])
            res_h1 = h1.run("Fix total.", lambda _p: next(seq_h1), max_steps=3)
            self.assertTrue(res_h1.success, res_h1.final_report)
            self.assertIn("return a + b", f_blank.read_text(encoding="utf-8"))

            # P6-H6: Variable test timing changing obs_id MUST NOT evade A->B->A->B loop detection!
            f_blank.write_text("def total(a, b):\n    return a - b\n", encoding="utf-8")
            call_num = {"n": 0}
            def varying_fail_runner(test_name: str):
                call_num["n"] += 1
                return False, f"FAILED {test_name}\nAssertionError: 1 != 2\nRan 1 test in 0.00{call_num['n']}s\n"

            h6 = CompactedRepoHarness(
                repo_root=repo_h1, repo_name="demo/h6", lang="python",
                preset=1024, reserve_output=320, required_tests=("tA", "tB"),
                test_runner=varying_fail_runner,
            )
            seq_h6 = iter([
                json.dumps({"tool": "read", "path": "calc.py", "start": 1, "end": 2}),
                json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a * b"}),
                json.dumps({"tool": "run_test", "test": "tA"}),
                json.dumps({"tool": "run_test", "test": "tB"}),
                json.dumps({"tool": "run_test", "test": "tA"}),
                json.dumps({"tool": "run_test", "test": "tB"}),
            ])
            res_h6 = h6.run("Fix tests.", lambda _p: next(seq_h6), max_steps=6)
            self.assertEqual(call_num["n"], 3)  # tA, tB, tA ran; 2nd tB blocked as cycle despite new obs_id!
            self.assertIn("cycle detected", res_h6.steps[5].observation.lower())

            # P6-H2: Unconditional rejection of checkpoint without tokenizer hashes,
            # missing embed.weight / final_rms.weight, and acceptance via run_pretrain.json sidecar
            cfg_p = tdp / "cfg.json"
            cfg_p.write_text(json.dumps(tiny_cfg), encoding="utf-8")

            no_hash_dir = tdp / "no_hash"
            no_hash_dir.mkdir()
            no_hash_ckpt = no_hash_dir / "ckpt.safetensors"
            _write_tiny_v10_safetensors(no_hash_ckpt, tiny_cfg, metadata=None)
            with self.assertRaisesRegex(ValueError, "no recorded tokenizer hashes"):
                verify_checkpoint_and_assets(no_hash_ckpt, cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320)

            # Adding run_pretrain.json sidecar with vocab_sha256/merges_sha256 (train_pipeline.py format) succeeds!
            (no_hash_dir / "run_pretrain.json").write_text(
                json.dumps({
                    "vocab_sha256": v_hashes["vocab_txt_sha256"],
                    "merges_sha256": v_hashes["merges_txt_sha256"],
                }),
                encoding="utf-8",
            )
            _, _, meta_sc = verify_checkpoint_and_assets(
                no_hash_ckpt, cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320
            )
            self.assertEqual(meta_sc["vocab_hashes"]["vocab_txt_sha256"], v_hashes["vocab_txt_sha256"])

            # Missing embed.weight rejected
            no_embed = tdp / "no_embed.safetensors"
            hdr_ne = json.dumps({"final_rms.weight": {"dtype": "F32", "shape": [16], "data_offsets": [0, 64]}, "__metadata__": v_hashes}).encode("utf-8")
            no_embed.write_bytes(struct.pack("<Q", len(hdr_ne)) + hdr_ne + b"\x00" * 64)
            with self.assertRaisesRegex(ValueError, "embed.weight"):
                verify_checkpoint_and_assets(no_embed, cfg_p, ROOT / "vocab_10", preset=1024, max_new_tokens=320)

            # P6-H5: Missing / null max_seq_len raises ValueError cleanly (CLI exits 2)
            bad_cfg_null = tdp / "cfg_null_seq.json"
            bad_cfg_null.write_text(json.dumps({**tiny_cfg, "max_seq_len": None}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "max_seq_len"):
                verify_checkpoint_and_assets(no_hash_ckpt, bad_cfg_null, ROOT / "vocab_10", preset=1024, max_new_tokens=320)

            # P6-H3: validate_concatenated_example rejects edit when obs_retained=False
            tok_len = cs.make_v10_tok_len(ROOT / "vocab_10")
            rt_count = get_token_counter(vocab_dir=ROOT / "vocab_10")
            st = WorkingState(repo="org/demo", ticket="Fix calc.py", inspected=["calc.py:L1-L1"])
            obs = "Read calc.py (L1-L1/1):\ndef total(a, b): return a - b"
            p_chat, _ = render_step_prompt(st, obs, preset=1024, reserve_output=340, token_fn=rt_count)
            good_edit = json.dumps({"tool": "edit", "path": "calc.py", "old": "return a - b", "new": "return a + b"})
            rej_h3: Counter = Counter()
            ok_trunc, _ = cs.validate_concatenated_example(
                "sft", p_chat, good_edit, 1024, tok_len, rej_h3,
                state=st, obs_str=obs, obs_retained=False,
            )
            self.assertFalse(ok_trunc)
            self.assertEqual(rej_h3["sft:edit_obs_truncated"], 1)

    def test_tier2_plan06_regressions(self):
        """Tier 2 regressions for P6-M1..M8, P6-M10, P6-L1, P6-L5."""
        if str(ROOT / "scripts/code11") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts/code11"))
        if str(ROOT / "scripts/typescript_addon") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts/typescript_addon"))
        import compacted_steps as cs
        from agent_compaction.obs_compactor import compact_test_error
        from agent_compaction.run_agent_cli import build_arg_parser

        # P6-M3: ' | ' inside requirement or pinned constraint never corrupts optional_parts
        st_pipe = WorkingState(
            repo="demo/pipe",
            ticket="Fix pipe handling",
            requirements=["Handle a | b cleanly"],
            pinned_constraints=["Keep x | y intact"],
            found_paths=["src/app.py"],
        )
        self.assertEqual(st_pipe.optional_parts(), ["Files: src/app.py"])

        # P6-M4: Leading <|think|> stripped, literal "<|think|>" inside JSON edit preserved!
        raw_think_edit = (
            '<|think|>reasoning first<|/think|>\n'
            '{"tool":"edit","path":"a.py","old":"tag = \\"<|think|>\\"","new":"tag = \\"<|plan|>\\""}'
        )
        parsed = parse_tool_call(raw_think_edit)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["old"], 'tag = "<|think|>"')

        # P6-M5: General Python exception classes (ModuleNotFoundError, custom exceptions) preserved
        err_obs = compact_test_error(
            "python",
            'Traceback (most recent call last):\n  File "app.py", line 3, in <module>\n'
            'ModuleNotFoundError: No module named "foo"\nCustomDomainException: bad state\n',
            test_name="required",
        )
        self.assertIn("ModuleNotFoundError", err_obs)
        self.assertIn("CustomDomainException", err_obs)

        # P6-M6: Overlong line error message does not suggest unsupported column window
        with self.assertRaises(ValueError) as cm:
            read_window("x" * 500, start=1, end=1, path="big.py", max_chars=50)
        self.assertNotIn("column window", str(cm.exception))

        # P6-M10: Case-insensitive fork_map normalization
        self.assertEqual(
            cs.canonical_repo_family("User/Fork.git", fork_map={"USER/FORK": "Org/Upstream.git"}),
            "org/upstream",
        )

        # P6-L1: --resume does not require --ticket at argparse level
        ap = build_arg_parser()
        parsed_cli = ap.parse_args([
            "--repo", ".", "--model", "m.st", "--config", "c.json",
            "--test_cmd", "pytest", "--resume", "--session_dir", "/tmp/s", "--session_id", "s1",
        ])
        self.assertTrue(parsed_cli.resume)
        self.assertEqual(parsed_cli.ticket, "")

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            repo = tdp / "repo"
            repo.mkdir()
            (repo / "calc.py").write_text("x = 1\n", encoding="utf-8")
            outside = tdp / "secret.txt"
            outside.write_text("TOP_SECRET_MARKER\n", encoding="utf-8")
            (repo / "leak_link.txt").symlink_to(outside)

            h = CompactedRepoHarness(
                repo_root=repo, repo_name="demo/sec", lang="python",
                preset=1024, reserve_output=320, required_tests=("required",),
                test_runner=lambda _t: (True, "ok"),
            )
            # P6-M1: Embedded NUL byte in path returns None safely instead of unhandled ValueError
            self.assertIsNone(h._safe_path("calc.py\x00.txt"))

            # P6-M2: Python fallback search skips symlinks escaping repo_root
            out_s, _ = h._python_fallback_search("TOP_SECRET_MARKER", 4096)
            self.assertEqual(out_s, "")

            # P6-M8: SessionStore rejects duplicate record_init, repo_root mismatch, and cleans trailing blanks
            store_dir = tdp / "sessions"
            store = SessionStore(store_dir, repo_root=repo)
            store.record_init(
                "s-dup",
                repo_root=repo, repo_name="demo/sec", ticket="Fix",
                requirements=[], pinned_constraints=[], pending_manual_checks=[],
                required_tests=("required",), baseline_revision="", baseline_snapshot={},
                config_hash="cfg1", tokenizer_hashes={}, preset=1024, reserve_output=320,
            )
            with self.assertRaises(FileExistsError):
                store.record_init(
                    "s-dup",
                    repo_root=repo, repo_name="demo/sec", ticket="Fix",
                    requirements=[], pinned_constraints=[], pending_manual_checks=[],
                    required_tests=("required",), baseline_revision="", baseline_snapshot={},
                    config_hash="cfg1", tokenizer_hashes={}, preset=1024, reserve_output=320,
                )
            # Mismatched repo_root rejected
            other_repo = tdp / "other_repo"
            other_repo.mkdir()
            with self.assertRaises(ReconciliationError):
                store.recover("s-dup", other_repo)
            # Trailing blank line cleaned on recover so subsequent append + recover succeeds
            lp = store.log_path("s-dup")
            lp.write_bytes(lp.read_bytes() + b"\n")
            store.recover("s-dup", repo)
            store.record_found_path("s-dup", step=1, path="calc.py")
            rec2 = store.recover("s-dup", repo)
            self.assertIn("calc.py", rec2.found_paths)

            # P6-L5: resume cannot drop previously required_tests
            h_drop = CompactedRepoHarness(
                repo_root=repo, repo_name="demo/sec", lang="python",
                preset=1024, reserve_output=320, required_tests=("other_only",),
                test_runner=lambda _t: (True, "ok"), session_store=store,
            )
            with self.assertRaisesRegex(ValueError, "drop previously required tests"):
                h_drop.resume("s-dup", lambda _p: "{}", max_steps=1)


if __name__ == "__main__":
    unittest.main()
