#!/usr/bin/env python3
"""CLI wrapper connecting `./build_infer/infer` (or any model command) to CompactedRepoHarness.

Supports:
  - Automatic multi-condition requirement checklist in WorkingState (Fix #4)
  - Real test execution via `--test_cmd` (e.g. `npx vitest run`, `npx playwright test`, `pytest`, `go test ./...`)
  - Deterministic final summary in EN or JA listing exact changed files from `git diff --name-only` (Fix #6)

Example:
  python3 scripts/agent_compaction/run_agent_cli.py \
      --repo /path/to/frontend-repo \
      --lang tsx \
      --preset 2048 \
      --max_steps 14 \
      --report_lang en \
      --model checkpoints/ckpt_rl_final.safetensors \
      --test_cmd "npx playwright test tests/disbursement.spec.ts" \
      --ticket "At disbursement detail page, if productLine is RETAIL show Kode Retail..."
"""
from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from agent_compaction.runner import CompactedRepoHarness


def make_infer_model_fn(infer_bin: str, model_path: str, max_new_tokens: int, temperature: float):
    def _call(prompt: str) -> str:
        cmd = [
            infer_bin,
            "--model", model_path,
            "--max_tokens", str(max_new_tokens),
            "--temp", str(temperature),
            "--prompt", prompt,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if proc.returncode != 0:
            raise RuntimeError(f"Inference failed (rc={proc.returncode}): {proc.stderr[:400]}")
        return proc.stdout.strip()
    return _call


def make_shell_test_runner(repo_root: Path, test_cmd_template: str, timeout_s: int = 120):
    def _run_test(test_name: str):
        cmd_str = test_cmd_template.replace("{test}", shlex.quote(test_name)) if "{test}" in test_cmd_template else test_cmd_template
        proc = subprocess.run(
            cmd_str,
            cwd=repo_root,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        return proc.returncode == 0, combined
    return _run_test


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 491.6M compacted bug-fixing agent with verified file report.")
    ap.add_argument("--repo", required=True, help="Path to target repository checkout")
    ap.add_argument("--repo_name", default="", help="Display repository name (default: folder name)")
    ap.add_argument("--ticket", required=True, help="Bug/feature ticket text (EN or JA)")
    ap.add_argument("--lang", default="tsx", choices=("typescript", "tsx", "go", "python"))
    ap.add_argument("--preset", type=int, default=2048, choices=(1024, 2048))
    ap.add_argument("--max_steps", type=int, default=14)
    ap.add_argument("--report_lang", default="en", choices=("en", "ja"))
    ap.add_argument("--no_checklist", action="store_true", help="Disable auto multi-condition checklist")
    ap.add_argument("--infer_bin", default="./build_infer/infer")
    ap.add_argument("--model", required=True, help="Path to .safetensors checkpoint")
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--test_cmd", required=True, help="Shell test command (optionally containing {test})")
    ap.add_argument("--test_timeout", type=int, default=120)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    repo_root = Path(args.repo).resolve()
    repo_name = args.repo_name or repo_root.name

    harness = CompactedRepoHarness(
        repo_root=repo_root,
        repo_name=repo_name,
        lang=args.lang,
        preset=args.preset,
        test_runner=make_shell_test_runner(repo_root, args.test_cmd, timeout_s=args.test_timeout),
    )
    model_fn = make_infer_model_fn(args.infer_bin, args.model, args.max_new_tokens, args.temp)
    res = harness.run(
        ticket=args.ticket,
        model_fn=model_fn,
        max_steps=args.max_steps,
        auto_checklist=not args.no_checklist,
        report_lang=args.report_lang,
    )

    if args.verbose:
        for st in res.steps:
            print(f"[Step {st.step} | {st.prompt_tokens} tok] call={st.tool_call}\n  obs={st.observation[:220]}")
        print("-" * 60)

    print(res.final_report)
    sys.exit(0 if res.success else 1)


if __name__ == "__main__":
    main()
