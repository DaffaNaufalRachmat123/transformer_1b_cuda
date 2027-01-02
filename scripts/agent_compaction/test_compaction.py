"""Unit tests for the 3-Layer Deterministic Compaction Engine (TS/TSX, Go, Python)."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from agent_compaction import (
    WorkingState,
    compact_edit_result,
    compact_search,
    compact_test_error,
    extract_symbols,
    get_token_counter,
    outline_file,
    parse_tool_call,
    read_window,
    render_step_prompt,
)
from agent_compaction.runner import CompactedRepoHarness


def make_long_ts_file() -> str:
    header = [
        "import { addHexPrefix, removeHexPrefix } from './encode';",
        "import { isHex } from './number';",
        "import type { BigNumberish } from './types';",
        "",
        "export interface DecodeOptions {",
        "  strict?: boolean;",
        "  encoding?: 'ascii' | 'utf8';",
        "}",
        "",
    ]
    blocks = list(header)
    for i in range(18):
        blocks.append(f"export function helperFn{i}(input: string, opts?: DecodeOptions): string {{")
        blocks.append(f"  // ignore brace in comment }} and string '{{}}'")
        for j in range(14):
            blocks.append(f"  const step{j} = input.trim().slice(0, {j + 1});")
        blocks.append(f"  return step13 + '{i}';")
        blocks.append("}")
        blocks.append("")
    blocks.extend([
        "export function decodeShortString(str: string): string {",
        "  if (!isHex(str)) {",
        "    return str;",
        "  }",
        "  return removeHexPrefix(str).replace(/.{2}/g, (h) => String.fromCharCode(parseInt(h, 16)));",
        "}",
    ])
    return "\n".join(blocks) + "\n"


def make_long_tsx_file() -> str:
    lines = [
        "import React, { useState, useMemo } from 'react';",
        "import { Button } from './Button';",
        "",
        "export interface ModalProps {",
        "  open: boolean;",
        "  title: string;",
        "  onClose: () => void;",
        "}",
        "",
    ]
    for i in range(12):
        lines.append(f"export const SubPanel{i} = ({{ label }}: {{ label: string }}) => {{")
        for j in range(15):
            lines.append(f"  const v{j} = label + '{j}';")
        lines.append("  return <div className=\"panel\"><span>{v14}</span></div>;")
        lines.append("};")
        lines.append("")
    lines.extend([
        "export function ConfirmModal({ open, title, onClose }: ModalProps) {",
        "  const [busy, setBusy] = useState(false);",
        "  if (!open) return null;",
        "  return (",
        "    <section role=\"dialog\" aria-label={title}>",
        "      <h2>{title}</h2>",
        "      <Button disabled={busy} onClick={onClose}>Close</Button>",
        "    </section>",
        "  );",
        "}",
    ])
    return "\n".join(lines) + "\n"


def make_long_go_file() -> str:
    lines = [
        "package parser",
        "",
        "import (",
        '\t"context"',
        '\t"errors"',
        '\t"fmt"',
        '\t"strings"',
        ")",
        "",
        "type Config struct {",
        "\tStrict bool",
        "\tMaxDepth int",
        "}",
        "",
        "type Runner interface {",
        "\tRun(ctx context.Context, src string) error",
        "}",
        "",
    ]
    for i in range(15):
        lines.append(f"func (c *Config) ProcessBatch{i}(items []string) (int, error) {{")
        lines.append('\traw := `raw string with } brace and { brace`')
        lines.append("\t_ = raw")
        for j in range(14):
            lines.append(f"\tn{j} := len(items) + {j}")
        lines.append("\treturn n13, nil")
        lines.append("}")
        lines.append("")
    lines.extend([
        "func NormalizePath(p string) string {",
        '\treturn strings.TrimPrefix(strings.TrimSpace(p), "./")',
        "}",
    ])
    return "\n".join(lines) + "\n"


def make_long_python_file() -> str:
    lines = [
        "from __future__ import annotations",
        "import json",
        "from pathlib import Path",
        "from typing import List, Optional",
        "",
        "class FilterEngine:",
        "    def __init__(self, strict: bool = False) -> None:",
        "        self.strict = strict",
        "",
    ]
    for i in range(16):
        lines.append(f"    def transform_{i}(self, items: List[str]) -> List[str]:")
        for j in range(14):
            lines.append(f"        tmp_{j} = [x.strip() for x in items if len(x) > {j}]")
        lines.append("        return tmp_13")
        lines.append("")
    lines.extend([
        "def parse_query(raw: str) -> Optional[str]:",
        "    cleaned = raw.strip()",
        "    return cleaned if cleaned else None",
    ])
    return "\n".join(lines) + "\n"


class TestCompactionEngine(unittest.TestCase):
    def test_layer1_outline_compression_and_spans(self):
        cases = [
            ("typescript", "src/shortString.ts", make_long_ts_file(), "decodeShortString"),
            ("tsx", "src/ConfirmModal.tsx", make_long_tsx_file(), "ConfirmModal"),
            ("go", "pkg/parser/config.go", make_long_go_file(), "NormalizePath"),
            ("python", "src/filter_engine.py", make_long_python_file(), "parse_query"),
        ]
        for lang, path, src, target_sym in cases:
            with self.subTest(lang=lang):
                outline = outline_file(src, lang, path=path, focus_symbols=[target_sym])
                ratio = len(src) / max(1, len(outline))
                self.assertGreaterEqual(ratio, 5.0, f"{lang} outline ratio too low: {ratio:.2f}x")
                self.assertIn(target_sym, outline)

                win = read_window(src, symbol=target_sym, lang=lang, path=path)
                self.assertEqual(win["symbol"], target_sym)
                self.assertIn(target_sym, win["content"])
                # Ensure no line-number prefixes pollute raw code for exact edit matching
                first_line = win["content"].splitlines()[0]
                self.assertFalse(first_line.startswith(f"{win['start']}:"))

    def test_layer1_god_function_sliding_window(self):
        body = "\n".join(f"  x += {i};" for i in range(120))
        src = f"export function giantFn(x: number): number {{\n{body}\n  return x;\n}}\n"
        win = read_window(src, symbol="giantFn", lang="typescript", path="src/giant.ts", max_lines=40)
        self.assertTrue(win["truncated"])
        self.assertEqual(win["start"], 1)
        self.assertLessEqual(win["end"], 40)
        self.assertIn("call read(path, start=", win["rendered"])

    def test_layer2_native_bpe_token_budget_1024_and_2048(self):
        tok_len = get_token_counter(ROOT)
        # Oversized pinned ticket MUST raise a budget exception rather than silently truncating pinned content.
        huge_ticket = "Bug report: " + ("something fails with detailed context " * 180)
        oversized_state = WorkingState(
            repo="org/repo",
            ticket=huge_ticket,
            last_test="FAIL decodeShortString",
        )
        with self.assertRaises(ValueError):
            render_step_prompt(oversized_state, "obs", preset=1024, reserve_output=340, token_fn=tok_len)

        # Normal ticket + optional long logs / huge observation MUST fit cleanly within preset - reserve.
        normal_ticket = "Fix decodeShortString edge case for decimal input and rerun unit tests."
        huge_obs = "Read src/big.ts (L1-L50/900):\n" + ("export const value = computeSomething(a, b, c);\n" * 120)
        state = WorkingState(
            repo="org/repo",
            ticket=normal_ticket,
            plan="Reproduce failure, inspect decodeShortString, fix edge case, rerun tests.",
            found_paths=["src/a.ts", "src/b.ts", "src/c.ts"],
            inspected=["src/a.ts:outline", "src/a.ts:L1-L40"],
            edited=["src/a.ts:L10-L20"],
            last_test="FAIL decodeShortString",
        )
        for preset, reserve in [(1024, 340), (2048, 560)]:
            prompt, n_toks, meta = render_step_prompt(
                state,
                huge_obs,
                preset=preset,
                reserve_output=reserve,
                token_fn=tok_len,
                return_meta=True,
            )
            self.assertLessEqual(n_toks, preset - reserve)
            self.assertEqual(n_toks, tok_len(prompt))
            self.assertIn(normal_ticket, prompt)
            self.assertIn("LastTest: FAIL decodeShortString", prompt)
            self.assertTrue(prompt.startswith("<|system|>"))
            self.assertTrue(prompt.endswith("<|assistant|>"))
            if preset == 1024:
                self.assertFalse(meta["obs_retained"])
                self.assertIn("partial observation", prompt)

    def test_layer3_observation_compaction_all_langs(self):
        tok_len = get_token_counter(ROOT)

        rg_raw = "\n".join(f"./src/file_{i}.ts:{10+i}:  const x = removeHexPrefix(val);" for i in range(25))
        s_out = compact_search(rg_raw, query="removeHexPrefix", max_hits=6)
        self.assertIn("25 match(es)", s_out)
        self.assertIn("+19 more", s_out)
        self.assertLessEqual(tok_len(s_out), 220)

        tsc_log = "\n".join([
            "node_modules/foo/index.d.ts(10,2): error TS1000: ignore me",
            "src/utils/shortString.ts(45,12): error TS2345: Argument of type 'number' is not assignable to parameter of type 'string'.",
            "src/utils/shortString.ts(52,5): error TS2322: Type 'null' is not assignable to type 'string'.",
        ] + ["verbose line " * 10] * 40)
        ts_c = compact_test_error("typescript", tsc_log, test_name="tsc")
        self.assertIn("src/utils/shortString.ts:45:12", ts_c)
        self.assertNotIn("node_modules/", ts_c)
        self.assertLessEqual(tok_len(ts_c), 200)

        go_log = "\n".join([
            "=== RUN   TestNormalizePath",
            "    config_test.go:88: expected 'pkg/a.go', got './pkg/a.go'",
            "--- FAIL: TestNormalizePath (0.00s)",
            "FAIL\tgithub.com/org/repo/pkg/parser\t0.123s",
        ] + ["=== RUN   TestPass" + str(i) for i in range(50)])
        go_c = compact_test_error("go", go_log, test_name="TestNormalizePath")
        self.assertIn("config_test.go:88", go_c)
        self.assertIn("--- FAIL: TestNormalizePath", go_c)
        self.assertLessEqual(tok_len(go_c), 200)

        py_log = "\n".join([
            "============================= test session starts ==============================",
            '  File "/usr/lib/python3.11/site-packages/pytest/runner.py", line 99, in call',
            '  File "src/filter_engine.py", line 241, in parse_query',
            "E       AssertionError: assert None == 'ok'",
            "FAILED tests/test_filter.py::test_parse_query - AssertionError",
        ] + ["passed test line " * 8] * 40)
        py_c = compact_test_error("python", py_log, test_name="test_parse_query")
        self.assertIn("src/filter_engine.py", py_c)
        self.assertIn("AssertionError", py_c)
        self.assertNotIn("site-packages/", py_c)
        self.assertLessEqual(tok_len(py_c), 200)

        ed = compact_edit_result("src/a.ts", 43, 50, True)
        self.assertIn("L43-L50", ed)

    def test_end_to_end_compacted_runner_loop_with_guardrails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src_dir = root / "src"
            src_dir.mkdir()
            ts_file = src_dir / "shortString.ts"
            ts_file.write_text(make_long_ts_file(), encoding="utf-8")

            def fake_test(name: str):
                content = ts_file.read_text(encoding="utf-8")
                if "isHex(str) ? removeHexPrefix(str)" in content:
                    return True, "PASS"
                return False, "FAIL should decode decimal\nAssertionError: Expected 'hello', Received 'bad'\n  at src/shortString.ts:305:5"

            # Simulated 500M SLM sequence including:
            # 1) search, 2) duplicate search (blocked!), 3) un-ranged read on >80-line file (auto-outline!),
            # 4) targeted read by symbol, 5) edit, 6) run_test -> PASS
            scripted = iter([
                json.dumps({"tool": "search", "query": "decodeShortString"}),
                json.dumps({"tool": "search", "query": "decodeShortString"}),  # duplicate!
                json.dumps({"tool": "read", "path": "src/shortString.ts"}),     # triggers auto-outline!
                json.dumps({"tool": "read", "path": "src/shortString.ts", "symbol": "decodeShortString"}),
                json.dumps({
                    "tool": "edit",
                    "path": "src/shortString.ts",
                    "old": "  if (!isHex(str)) {\n    return str;\n  }\n  return removeHexPrefix(str).replace(/.{2}/g, (h) => String.fromCharCode(parseInt(h, 16)));",
                    "new": "  const hex = isHex(str) ? removeHexPrefix(str) : BigInt(str).toString(16);\n  return hex.replace(/.{2}/g, (h) => String.fromCharCode(parseInt(h, 16)));",
                }),
                json.dumps({"tool": "run_test", "test": "should decode decimal"}),
            ])

            # Pre-existing unrelated user file must not be claimed as changed by this run.
            (src_dir / "user_notes.txt").write_text("existing user note\n", encoding="utf-8")

            harness = CompactedRepoHarness(
                root,
                "org/starknet",
                lang="typescript",
                preset=1024,
                test_runner=fake_test,
                required_tests=("should decode decimal",),
            )
            res = harness.run("decodeShortString fails on decimal string", lambda _p: next(scripted), max_steps=8)

            self.assertTrue(res.success)
            tools_taken = [st.tool_call["tool"] for st in res.steps if st.tool_call]
            self.assertEqual(tools_taken, ["search", "search", "read", "read", "edit", "run_test"])
            self.assertTrue(any("Duplicate tool call blocked" in st.observation for st in res.steps))
            self.assertTrue(any("Outline src/shortString.ts" in st.observation for st in res.steps))
            self.assertTrue(all(st.prompt_tokens <= 1024 - 340 for st in res.steps))
            self.assertIsNotNone(parse_tool_call('```json\n{"tool": "outline", "path": "a.ts"}\n```'))
            self.assertEqual(res.changed_files, ["src/shortString.ts"])
            self.assertNotIn("src/user_notes.txt", res.changed_files)
            self.assertIn("src/shortString.ts", res.final_report)

    def test_multi_condition_ui_checklist_recovery_and_git_report(self):
        import subprocess

        ticket = (
            "At disbursement detail page, there are 2 conditions of different productLine code, "
            "if the productLine code is RETAIL then we should show the label and the field named \"Kode Retail\" and enabled it, "
            "but if the productLine code is RTO then we should hide the label and the field named \"Kode Retail\" and show the label and the field named \"Kode RTO\". "
            "Also, make the submit button is disabled until those fields are filled by the user, "
            "after you done, please test them correctly in the chrome browser and tell me which files you were changed for this requirement"
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=root, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=root, check=True)

            page = root / "src/pages/DisbursementDetailPage.tsx"
            page.parent.mkdir(parents=True, exist_ok=True)
            page.write_text(
                "import React, { useState } from 'react';\n"
                "export function DisbursementDetailPage({ productLine }: { productLine: 'RETAIL' | 'RTO' }) {\n"
                "  const [retailCode, setRetailCode] = useState('');\n"
                "  const [rtoCode, setRtoCode] = useState('');\n"
                "  return (\n"
                "    <form>\n"
                "      <label>Kode Retail<input value={retailCode} onChange={(e) => setRetailCode(e.target.value)} /></label>\n"
                "      <button type=\"submit\">Submit</button>\n"
                "    </form>\n"
                "  );\n"
                "}\n",
                encoding="utf-8",
            )
            user_wip = root / "src/user_wip.ts"
            user_wip.parent.mkdir(parents=True, exist_ok=True)
            user_wip.write_text("export const wip = 1;\n", encoding="utf-8")
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "init"], cwd=root, check=True)

            # Pre-existing user modification AND unrelated untracked file must NOT appear in changed_files.
            user_wip.write_text("export const wip = 2;\n", encoding="utf-8")
            (root / "scratch_untracked.txt").write_text("local scratch\n", encoding="utf-8")

            def fake_playwright_test(_name: str):
                src = page.read_text(encoding="utf-8")
                has_branches = "productLine === 'RETAIL'" in src and "Kode RTO" in src
                has_disabled = "disabled={submitDisabled}" in src
                if has_branches and has_disabled:
                    return True, "4 passed (chromium)"
                if has_branches and not has_disabled:
                    return False, "FAIL disbursement.spec.ts > disables submit until active field is filled\nAssertionError: expected button to be disabled"
                return False, "FAIL disbursement.spec.ts > toggles Kode Retail vs Kode RTO"

            seen_prompts = []
            scripted = iter([
                json.dumps({"tool": "search", "query": "DisbursementDetailPage"}),
                json.dumps({"tool": "read", "path": "src/pages/DisbursementDetailPage.tsx", "start": 1, "end": 12}),
                # First edit handles RETAIL/RTO visibility but forgets Submit disabled (realistic 491M miss!)
                json.dumps({
                    "tool": "edit",
                    "path": "src/pages/DisbursementDetailPage.tsx",
                    "old": "      <label>Kode Retail<input value={retailCode} onChange={(e) => setRetailCode(e.target.value)} /></label>\n      <button type=\"submit\">Submit</button>",
                    "new": "      {productLine === 'RETAIL' && <label>Kode Retail<input value={retailCode} onChange={(e) => setRetailCode(e.target.value)} /></label>}\n      {productLine === 'RTO' && <label>Kode RTO<input value={rtoCode} onChange={(e) => setRtoCode(e.target.value)} /></label>}\n      <button type=\"submit\">Submit</button>",
                }),
                json.dumps({"tool": "run_test", "test": "disbursement.spec.ts"}),
                # Fresh read before the second recovery edit (first edit invalidated earlier read auth!)
                json.dumps({"tool": "read", "path": "src/pages/DisbursementDetailPage.tsx", "start": 1, "end": 15}),
                # Recovery edit fixes the missed Submit disabled condition!
                json.dumps({
                    "tool": "edit",
                    "path": "src/pages/DisbursementDetailPage.tsx",
                    "old": "  return (\n    <form>\n      {productLine === 'RETAIL' && <label>Kode Retail<input value={retailCode} onChange={(e) => setRetailCode(e.target.value)} /></label>}\n      {productLine === 'RTO' && <label>Kode RTO<input value={rtoCode} onChange={(e) => setRtoCode(e.target.value)} /></label>}\n      <button type=\"submit\">Submit</button>",
                    "new": "  const submitDisabled = productLine === 'RETAIL' ? !retailCode.trim() : !rtoCode.trim();\n  return (\n    <form>\n      {productLine === 'RETAIL' && <label>Kode Retail<input value={retailCode} onChange={(e) => setRetailCode(e.target.value)} /></label>}\n      {productLine === 'RTO' && <label>Kode RTO<input value={rtoCode} onChange={(e) => setRtoCode(e.target.value)} /></label>}\n      <button type=\"submit\" disabled={submitDisabled}>Submit</button>",
                }),
                json.dumps({"tool": "run_test", "test": "disbursement.spec.ts"}),
            ])

            def model_fn(p: str) -> str:
                seen_prompts.append(p)
                return next(scripted)

            harness = CompactedRepoHarness(
                root,
                "app/disbursement",
                lang="tsx",
                preset=2048,
                test_runner=fake_playwright_test,
                required_tests=("disbursement.spec.ts",),
            )
            res = harness.run(ticket, model_fn, max_steps=12, report_lang="en")

            self.assertTrue(res.success)
            self.assertTrue(any("Checklist:" in p for p in seen_prompts))
            tools_taken = [st.tool_call["tool"] for st in res.steps if st.tool_call]
            self.assertEqual(tools_taken, ["search", "read", "edit", "run_test", "read", "edit", "run_test"])
            self.assertEqual(res.changed_files, ["src/pages/DisbursementDetailPage.tsx"])
            self.assertNotIn("src/user_wip.ts", res.changed_files)
            self.assertNotIn("scratch_untracked.txt", res.changed_files)
            self.assertIn("Changed files:\n- src/pages/DisbursementDetailPage.tsx", res.final_report)
            self.assertIn("Required checks:\n- disbursement.spec.ts: PASS", res.final_report)
            self.assertIn("All verification tests passed.", res.final_report)


if __name__ == "__main__":
    unittest.main()
