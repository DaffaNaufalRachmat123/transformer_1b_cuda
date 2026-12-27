#!/usr/bin/env python3
"""
rl_verifier.py (v4) — Hardened, parallel, 6-language rule-based reward for RL.

Handles three completion kinds per request row:
  1. ASSERT rows (non-empty `tests`): append assert block + per-call random
     sentinel print so `sys.exit(0)` / `os._exit(0)` cannot hack reward=1.0.
  2. CODE rows (non-empty `input`, or explicit coding `task`/`setup`): extract
     a Python block, run in an isolated temp dir with sanitized env + POSIX
     rlimits + process-group kill on timeout. If a test-bank generator matches,
     also run 3 EXTRA freshly generated instances with varied RNG seeds.
  3. MATH rows (no `tests`, no `input`, non-coding): extract CoT anchor across
     all 6 Tier A languages (EN, ID, JA, KO, ZH, AR) or balanced `\\boxed{...}`
     (supporting nested braces like `\\boxed{\\frac{1}{2}}`).

Reads a request JSONL (one line per sampled completion):
    {"id": <int>, "lang": "en"|"ja"|"id"|"ko"|"zh"|"ar", "task": "<opt>",
     "code": "<generated text>", "input": "<stdin or empty>",
     "expected": "<expected>", "tests": "<assert block or empty>",
     "setup": "<optional preamble>"}

Writes reward JSONL: {"id": <int>, "reward": 0.0|1.0}

Usage:
    python3 scripts/rl_verifier.py req.jsonl reward.jsonl [--workers 4] [--seed N]
"""
import argparse
import concurrent.futures
import json
import os
import random
import re
import secrets
import signal
import subprocess
import sys
import tempfile

try:
    import resource
except ImportError:
    resource = None

EXTRA_CASES = 3  # additional fresh instances for matched code tasks

# Reasoning is scratch work, never part of the answer. An unterminated opener is
# dropped to the end so a truncated completion cannot leak its plan into the
# executed program.
THINK_RE = re.compile(r"<\|think\|>.*?(?:<\|/think\|>|</\|?think\|?>|$)", re.DOTALL)

# Case-insensitive Python fences + generic fences
PY_FENCE_RE = re.compile(r"```(?:python|py)\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
ANY_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)


def strip_think(text):
    return THINK_RE.sub("", text or "").strip()


def extract_code(text):
    """Pull Python code out of a model completion (markdown-safe, case-insensitive)."""
    text = strip_think(text)
    if not text:
        return ""
    py_fences = PY_FENCE_RE.findall(text)
    if py_fences:
        return py_fences[-1].strip()
    any_fences = ANY_FENCE_RE.findall(text)
    if any_fences:
        return any_fences[-1].strip()
    return text.strip()


def _make_preexec(timeout_sec):
    """POSIX resource limits for untrusted model-generated Python execution."""
    if resource is None or os.name != "posix":
        return None

    cpu_limit = max(2, int(timeout_sec) + 2)
    mem_bytes = 1024 * 1024 * 1024  # 1 GiB virtual address space cap
    fsize_bytes = 8 * 1024 * 1024   # 8 MiB max file write

    def _apply_limits():
        for lim_name, val in (
            ("RLIMIT_CPU", (cpu_limit, cpu_limit + 1)),
            ("RLIMIT_AS", (mem_bytes, mem_bytes)),
            ("RLIMIT_FSIZE", (fsize_bytes, fsize_bytes)),
            ("RLIMIT_NPROC", (32, 32)),
        ):
            lim = getattr(resource, lim_name, None)
            if lim is None:
                continue
            try:
                soft, hard = resource.getrlimit(lim)
                new_hard = val[1] if hard == resource.RLIM_INFINITY else min(hard, val[1])
                new_soft = min(val[0], new_hard)
                resource.setrlimit(lim, (new_soft, new_hard))
            except (ValueError, OSError):
                pass

    return _apply_limits


def run_code(code, stdin_data, timeout=5.0):
    """Execute Python code in an isolated temp directory with sanitized env & pg-kill."""
    with tempfile.TemporaryDirectory(prefix="rl_eval_") as tmpdir:
        path = os.path.join(tmpdir, "solution.py")
        with open(path, "w", encoding="utf-8") as f:
            f.write(code)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": tmpdir,
            "TMPDIR": tmpdir,
            "TEMP": tmpdir,
            "TMP": tmpdir,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONNOUSERSITE": "1",
        }
        if os.name == "nt" and "SYSTEMROOT" in os.environ:
            env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

        kwargs = {
            "stdin": subprocess.PIPE,
            "stdout": subprocess.PIPE,
            "stderr": subprocess.PIPE,
            "text": True,
            "encoding": "utf-8",
            "errors": "replace",
            "cwd": tmpdir,
            "env": env,
        }
        if os.name == "posix":
            kwargs["start_new_session"] = True
            preexec = _make_preexec(timeout)
            if preexec is not None:
                kwargs["preexec_fn"] = preexec

        proc = subprocess.Popen([sys.executable, "-I", path], **kwargs)
        try:
            stdout, stderr = proc.communicate(input=stdin_data, timeout=timeout)
            return proc.returncode, stdout, stderr
        except subprocess.TimeoutExpired:
            if os.name == "posix":
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    proc.kill()
            else:
                proc.kill()
            try:
                proc.communicate(timeout=1.0)
            except Exception:
                pass
            return -1, "", "TIMEOUT"


# ── 6-language math anchor extraction (EN, ID, JA, KO, ZH, AR) ─────────────
ANCHOR_RE = re.compile(
    r"(?:the answer is|final answer(?:\s+is)?|jawabannya adalah|jawaban akhirnya adalah|"
    r"答えは|解答は|정답은|답은|答案是|答案为|结果是|الإجابة هي|الجواب هو|الناتج هو)"
    r"\s*[:：]?\s*(.+?)\s*(?:(?:です|입니다|이다)\s*(?:[。.]|$)|[。۔](?!\d)|\.(?!\d)|$)",
    re.IGNORECASE,
)


def extract_last_boxed(text):
    """Extract the last balanced \\boxed{...} expression (supports nested braces)."""
    last = None
    marker = "\\boxed{"
    start = 0
    while True:
        idx = text.find(marker, start)
        if idx == -1:
            break
        i = idx + len(marker)
        depth = 1
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            last = text[idx + len(marker):i - 1].strip()
        start = idx + len(marker)
    return last


def strip_polite_suffixes(s):
    s = s.strip()
    for suf in ("です。", "です.", "です", "입니다.", "입니다", "이다.", "이다", "。", "۔", "."):
        if s.endswith(suf):
            s = s[: -len(suf)].strip()
    return s


def norm_answer(s):
    """Normalise an answer string for comparison: strip spaces/punctuation/case."""
    s = strip_polite_suffixes(s)
    s = re.sub(r"\s+", " ", s)
    s = s.replace(", ", ",").replace(" ,", ",")
    return s.casefold()


def norm_number(s):
    """Thousand-separator tolerant normalisation without merging lists like '1, 2, 3'."""
    t = norm_answer(s)
    # Only remove commas that separate 3-digit groups inside a single number (e.g. 12,000 -> 12000)
    t = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", t)
    t = t.replace(" ", "")
    return t


def math_reward(text, expected):
    """Extract the anchor-line or balanced \\boxed{} answer from CoT text; compare to expected."""
    text = strip_think(text)
    if not text:
        return False
    lines = [l for l in text.strip().split("\n") if l.strip()]
    if not lines:
        return False
    # Prefer the LAST anchor occurrence
    m = None
    for line in lines:
        mm = ANCHOR_RE.search(line)
        if mm:
            m = mm
    if m is not None:
        got = strip_polite_suffixes(m.group(1))
    else:
        got = extract_last_boxed(text)
        if got is None:
            return False
    exp = expected.strip()
    if norm_number(got) == norm_number(exp):
        return True
    if norm_answer(got) == norm_answer(exp):
        return True
    return False


# ── code test bank ──────────────────────────────────────────────────────────
def load_test_bank():
    """(input,expected) -> task name; plus TASK_INPUT from the coding builder."""
    bank = {}
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    for cand in (os.path.join(root, "rl_data", "ceiling_enja", "train.jsonl"),
                 os.path.join(root, "rl_data", "coding.jsonl"),
                 os.path.join(root, "rl_data", "coding_v2.jsonl"),
                 os.path.join(root, "rl_data", "coding_v3.jsonl")):
        if os.path.exists(cand):
            try:
                with open(cand, "r", encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            r = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        inp = (r.get("mock_input") or "").strip()
                        exp = (r.get("expected_output") or "").strip()
                        task = r.get("task", "")
                        if inp and exp and task:
                            bank[(inp, exp)] = task
            except OSError:
                pass
    gen = {}
    if bank:
        try:
            sys.path.insert(0, here)
            import build_sft_coding_v3 as B3
            gen = dict(getattr(B3.V2, "TASK_INPUT", {}))
            for k, v in getattr(B3, "NEW_INPUT", {}).items():
                gen[k] = v
        except Exception:
            try:
                import build_sft_coding_v2 as B
                gen = getattr(B, "TASK_INPUT", {})
            except Exception:
                gen = {}
    return bank, gen


def code_reward(code, stdin_data, expected, bank, gen, rng, setup=""):
    if not code:
        return False
    program = "\n\n".join(p for p in (setup, code) if p and p.strip())
    rc, stdout, _ = run_code(program, stdin_data)
    if rc != 0 or (stdout or "").strip() != expected:
        return False
    # Primary case passed — try the multi-case bank
    task = bank.get((stdin_data.strip(), expected))
    if task and task in gen:
        for _ in range(EXTRA_CASES):
            extra_in, extra_exp = gen[task](rng)
            rc, stdout, _ = run_code(program, extra_in)
            if rc != 0 or (stdout or "").strip() != extra_exp.strip():
                return False
    return True


def assert_reward(code, tests, setup="", timeout=10.0):
    """MBPP/HumanEval contract with nonce sentinel closing the sys.exit(0) reward hack."""
    if not code or not tests:
        return False
    nonce = f"__RL_VERIFIER_OK_{secrets.token_hex(12)}__"
    sentinel_line = f"\nprint({nonce!r}, flush=True)\n"
    program = "\n\n".join(p for p in (setup, code, tests) if p and p.strip()) + sentinel_line
    rc, stdout, _ = run_code(program, "", timeout=timeout)
    if rc != 0:
        return False
    return nonce in (stdout or "").splitlines()


def is_coding_task(rec):
    """Explicit task/setup check so stdin-free coding problems are not misrouted to math."""
    task = (rec.get("task") or rec.get("kind") or "").strip().lower()
    if any(k in task for k in ("code", "coding", "python", "mbpp", "humaneval", "algo", "program")):
        return True
    setup = (rec.get("setup") or "").strip()
    if setup:
        return True
    return False


def score_record(rec, bank, gen, row_seed):
    sid = rec["id"]
    text = rec.get("code", "")
    stdin_data = rec.get("input", "") or ""
    expected = (rec.get("expected", "") or "").strip()
    tests = rec.get("tests", "") or ""
    setup = rec.get("setup", "") or ""

    if tests.strip():
        ok = assert_reward(extract_code(text), tests, setup)
        return sid, (1.0 if ok else 0.0), "assert"
    if stdin_data != "" or is_coding_task(rec):
        rng = random.Random(row_seed)
        ok = code_reward(extract_code(text), stdin_data, expected, bank, gen, rng, setup=setup)
        return sid, (1.0 if ok else 0.0), "code"
    ok = math_reward(text, expected)
    return sid, (1.0 if ok else 0.0), "math"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("req")
    ap.add_argument("out")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=None,
                    help="Optional base seed (default: fresh OS entropy per batch)")
    args = ap.parse_args()

    bank, gen = load_test_bank()
    if bank:
        print(f"[rl-verifier] test bank: {len(bank)} rows, "
              f"{len(gen)} task generators", flush=True)

    base_seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(8), "little")

    records = []
    malformed = 0
    with open(args.req, "r", encoding="utf-8", errors="replace") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                malformed += 1
                print(f"[rl-verifier][WARN] malformed JSON on line {lineno}: {e}",
                      file=sys.stderr, flush=True)
                continue
            if "id" not in rec:
                malformed += 1
                continue
            records.append(rec)

    workers = max(1, min(args.workers, max(1, len(records))))
    results_ordered = [None] * len(records)
    counts = {"code": 0, "math": 0, "assert": 0}

    if workers == 1 or len(records) <= 1:
        for i, rec in enumerate(records):
            sid, rew, kind = score_record(rec, bank, gen, base_seed + i * 1000003)
            results_ordered[i] = {"id": sid, "reward": rew}
            counts[kind] += 1
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(score_record, rec, bank, gen, base_seed + i * 1000003): i
                for i, rec in enumerate(records)
            }
            for fut in concurrent.futures.as_completed(futs):
                i = futs[fut]
                try:
                    sid, rew, kind = fut.result()
                except Exception as e:
                    print(f"[rl-verifier][WARN] record idx={i} raised {e}",
                          file=sys.stderr, flush=True)
                    sid, rew, kind = records[i]["id"], 0.0, "code"
                results_ordered[i] = {"id": sid, "reward": rew}
                counts[kind] += 1

    with open(args.out, "w", encoding="utf-8") as f:
        for r in results_ordered:
            if r is not None:
                f.write(json.dumps(r) + "\n")

    n = len(results_ordered)
    ok = sum(1 for r in results_ordered if r and r["reward"] > 0.0)
    print(f"[rl-verifier] {ok}/{n} passed ({100.0 * ok / max(1, n):.1f}%) "
          f"[code: {counts['code']}, math: {counts['math']}, assert: {counts['assert']}, "
          f"malformed: {malformed}, workers: {workers}]", flush=True)


if __name__ == "__main__":
    main()
