"""Runtime Agent Harness with Session-Local State, Verified Span Edits, and Controller-Owned Checks.

Executes strictly validated single-step JSON tool calls (`search`, `outline`, `read`, `edit`,
`run_test`) against a local repository checkout with deterministic guardrails:
  - Exact v10 token accounting verified before every model call
  - Path traversal guard (`_safe_path`) and bounded streaming search preserving path spaces
  - File byte-digest snapshots (`reads`, `before`, `after`) authorizing unique span replacement only
    after the complete read window is retained in the prompt
  - Atomic file replacement (`mkstemp` + `fsync` + `chmod` + re-check + `os.replace`)
  - Controller-owned mandatory test verification (`required_tests`), workspace drift invalidation,
    A->B->A->B cycle detection (invalidated on edits), external SessionStore persistence & recovery,
    and truthful session-local EN/JA reporting.
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import selectors
import stat
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

from .ast_outline import outline_file, read_window
from .obs_compactor import compact_edit_result, compact_search, compact_test_error
from .session_store import SessionStore
from .state_renderer import (
    BUDGET_1024,
    BUDGET_2048,
    SYSTEM_TOOL_PROMPT,
    WorkingState,
    extract_requirements,
    get_token_counter,
    parse_tool_call,
    render_step_prompt_with_meta,
)

EXT_LANG = {
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "typescript",
    ".jsx": "tsx",
    ".go": "go",
    ".py": "python",
}

_IGNORED_SNAPSHOT_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "node_modules",
    ".venv",
    "venv",
    ".coverage",
    "coverage",
    "test-results",
    "playwright-report",
    ".nyc_output",
}

_TRACKED_CONFIG_NAMES = {
    "package.json",
    "tsconfig.json",
    "pyproject.toml",
    "pytest.ini",
    "setup.cfg",
    "go.mod",
    "go.sum",
    "Makefile",
    "CMakeLists.txt",
}

_TEST_FILE_RE = re.compile(
    r"(?i)(?:^|/)(?:__tests__|tests?|specs?)/|(?:_test\.go|\.(?:test|spec)\.[jt]sx?|test_[^/]+\.py|_test\.py)$"
)


def replace_seen(
    raw: bytes,
    seen: Tuple[str, int, int],
    old: str,
    new: str,
) -> Tuple[bytes, int, int]:
    """Replace `old` with `new` strictly inside the inspected line span `[start, end]` after digest check."""
    digest, start, end = seen
    if sha256(raw).hexdigest() != digest:
        raise ValueError("stale read")
    if not old or old == new or not 1 <= start <= end:
        raise ValueError("invalid edit")
    src = raw.decode("utf-8")
    lines = src.splitlines(keepends=True)
    if end > len(lines):
        raise ValueError("range outside file")
    span = "".join(lines[start - 1 : end])
    newline = "\r\n" if "\r\n" in span else "\n"
    if newline == "\r\n" and "\n" in span.replace("\r\n", ""):
        raise ValueError("mixed line endings")
    old_n, new_n = [v.replace("\r\n", "\n").replace("\n", newline) for v in (old, new)]
    i = span.find(old_n)
    if i < 0 or span.find(old_n, i + 1) >= 0 or old_n == new_n:
        raise ValueError("missing, ambiguous or unchanged snippet")
    line = start + span[:i].count("\n")
    result = (
        "".join(lines[: start - 1])
        + span[:i]
        + new_n
        + span[i + len(old_n) :]
        + "".join(lines[end:])
    )
    return result.encode("utf-8"), line, line + new_n.count("\n")


@dataclass
class StepTrace:
    step: int
    prompt_tokens: int
    raw_output: str
    tool_call: Optional[Dict[str, object]]
    observation: str
    obs_id: str = ""
    obs_retained: bool = True


@dataclass
class RunResult:
    success: bool
    steps: List[StepTrace] = field(default_factory=list)
    edited_files: List[str] = field(default_factory=list)
    changed_files: List[str] = field(default_factory=list)
    final_observation: str = ""
    final_report: str = ""
    required_tests_status: Dict[str, str] = field(default_factory=dict)
    tested_revision: str = ""
    external_drift: List[str] = field(default_factory=list)
    pending_manual_checks: List[str] = field(default_factory=list)
    session_id: str = ""


def collect_changed_files(repo_root: Path, edited_tags: List[str]) -> List[str]:
    """Legacy helper retained for external callers; CompactedRepoHarness uses session-local digests."""
    fallback: List[str] = []
    for tag in edited_tags:
        fp = tag.split(":L", 1)[0].strip()
        if fp and fp not in fallback:
            fallback.append(fp)
    return sorted(fallback)


def format_final_report(
    success: bool,
    changed_files: List[str],
    edited_tags: List[str],
    last_test: str,
    lang: str = "en",
    *,
    required_tests: Sequence[str] = (),
    passed_tests: Sequence[str] = (),
    tested_revision: str = "",
    external_drift: Sequence[str] = (),
    pending_manual_checks: Sequence[str] = (),
) -> str:
    """Deterministic EN/JA summary of required check statuses, tested revision, and session-local changes."""
    is_ja = str(lang or "en").lower().startswith("ja")
    passed_set = set(passed_tests)
    req_list = list(required_tests)
    drift_list = sorted(set(external_drift))
    manual_list = list(pending_manual_checks)

    if is_ja:
        status = "テストに合格しました。" if success else "すべてのテストには合格していません。"
        lines = [status, f"最終テスト結果: {last_test or '未実行'}"]
        if tested_revision and (success or passed_set):
            lines.append(f"検証済みリビジョン: {tested_revision}")
        if req_list:
            lines.append("必須チェック:")
            for name in req_list:
                st = "PASS" if name in passed_set else "PENDING"
                lines.append(f"- {name}: {st}")
        if manual_list:
            lines.append("未解決の手動チェック:")
            for item in manual_list:
                lines.append(f"- {item}")
        if changed_files:
            lines.append("変更されたファイル:")
            for fp in changed_files:
                lines.append(f"- {fp}")
        else:
            lines.append("変更されたファイル: なし")
        if drift_list:
            lines.append("外部変更 (ドリフト):")
            for fp in drift_list:
                lines.append(f"- {fp}")
        if edited_tags:
            lines.append("編集箇所: " + ", ".join(edited_tags))
        return "\n".join(lines)

    status = (
        "All verification tests passed."
        if success
        else "Verification tests did not pass within the step budget."
    )
    lines = [status, f"Last test: {last_test or 'not run'}"]
    if tested_revision and (success or passed_set):
        lines.append(f"Tested revision: {tested_revision}")
    if req_list:
        lines.append("Required checks:")
        for name in req_list:
            st = "PASS" if name in passed_set else "PENDING"
            lines.append(f"- {name}: {st}")
    if manual_list:
        lines.append("Pending manual checks:")
        for item in manual_list:
            lines.append(f"- {item}")
    if changed_files:
        lines.append("Changed files:")
        for fp in changed_files:
            lines.append(f"- {fp}")
    else:
        lines.append("Changed files: none")
    if drift_list:
        lines.append("External drift (not attributed to this session):")
        for fp in drift_list:
            lines.append(f"- {fp}")
    if edited_tags:
        lines.append("Edited spans: " + ", ".join(edited_tags))
    return "\n".join(lines)


def _run_streaming_command(
    cmd: Sequence[str],
    cwd: Path,
    *,
    timeout_s: float = 10.0,
    byte_cap: int = 65536,
) -> Tuple[int, str, str, bool]:
    """Run a search command while streaming stdout up to `byte_cap` bytes and `timeout_s` seconds."""
    proc = subprocess.Popen(
        list(cmd),
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdout is not None and proc.stderr is not None
    out_chunks: List[bytes] = []
    err_chunks: List[bytes] = []
    out_len = 0
    err_len = 0
    capped = False
    deadline = time.monotonic() + timeout_s
    out_fd = proc.stdout.fileno()
    err_fd = proc.stderr.fileno()
    sel = selectors.DefaultSelector()
    sel.register(out_fd, selectors.EVENT_READ, "out")
    sel.register(err_fd, selectors.EVENT_READ, "err")

    try:
        while sel.get_map():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                proc.kill()
                proc.wait(timeout=2)
                raise subprocess.TimeoutExpired(list(cmd), timeout_s)
            events = sel.select(timeout=min(0.2, remaining))
            for key, _ in events:
                fd = key.fd
                chunk = os.read(fd, 4096)
                if not chunk:
                    sel.unregister(fd)
                    continue
                if key.data == "out":
                    take = min(len(chunk), max(0, byte_cap - out_len))
                    if take > 0:
                        out_chunks.append(chunk[:take])
                        out_len += take
                    if out_len >= byte_cap:
                        capped = True
                        for reg_fd in list(sel.get_map().keys()):
                            sel.unregister(reg_fd)
                        # Close pipes before terminating/waiting so child gets SIGPIPE immediately instead of blocking
                        for stream in (proc.stdout, proc.stderr):
                            try:
                                stream.close()
                            except OSError:
                                pass
                        proc.terminate()
                        break
                else:
                    if err_len < 8192:
                        take_e = min(len(chunk), 8192 - err_len)
                        err_chunks.append(chunk[:take_e])
                        err_len += take_e
        try:
            rc = proc.wait(timeout=max(0.1, min(2.0 if capped else timeout_s, deadline - time.monotonic())))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
            if not capped:
                raise
            rc = 0
    finally:
        sel.close()
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2)
            except (OSError, subprocess.SubprocessError):
                pass
        for stream in (proc.stdout, proc.stderr):
            try:
                stream.close()
            except OSError:
                pass

    stdout_s = b"".join(out_chunks).decode("utf-8", errors="replace")
    stderr_s = b"".join(err_chunks).decode("utf-8", errors="replace")
    if capped and "\n" in stdout_s:
        stdout_s = stdout_s.rsplit("\n", 1)[0]
    return rc, stdout_s, stderr_s, capped


class CompactedRepoHarness:
    def __init__(
        self,
        repo_root: Path,
        repo_name: str,
        lang: str = "typescript",
        preset: int = 1024,
        test_runner: Optional[Callable[[str], Tuple[bool, str]]] = None,
        auto_outline_threshold: int = 80,
        *,
        token_fn: Optional[Callable[[str], int]] = None,
        reserve_output: Optional[int] = None,
        required_tests: Sequence[str] = (),
        session_store: Optional[SessionStore] = None,
        session_id: Optional[str] = None,
        tracked_input_paths: Sequence[str] = (),
        manual_requirements: Sequence[str] = (),
        pinned_constraints: Sequence[str] = (),
        mode: str = "repair",
        config_hash: str = "",
        tokenizer_hashes: Optional[Dict[str, str]] = None,
        search_byte_cap: int = 65536,
        search_timeout: float = 10.0,
    ):
        self.repo_root = Path(repo_root).resolve()
        self.repo_name = repo_name
        self.lang = lang
        self.preset = int(preset)
        self.cfg = BUDGET_2048 if self.preset >= 2048 else BUDGET_1024
        self.token_fn = token_fn or get_token_counter()
        self.reserve_output = (
            int(self.cfg["reserve_output"]) if reserve_output is None else int(reserve_output)
        )
        if not 0 < self.reserve_output < self.preset:
            raise ValueError(
                f"invalid output reservation: reserve_output={self.reserve_output}, preset={self.preset}"
            )
        self.test_runner = test_runner
        self.auto_outline_threshold = int(auto_outline_threshold)
        self.required_tests = tuple(
            dict.fromkeys(str(t).strip() for t in required_tests if str(t).strip())
        )
        self.session_store = session_store
        self.default_session_id = session_id
        self.tracked_input_paths = tuple(
            dict.fromkeys(str(p).strip() for p in tracked_input_paths if str(p).strip())
        )
        self.initial_manual_requirements = list(manual_requirements)
        self.initial_pinned_constraints = list(pinned_constraints)
        if mode != "repair":
            raise ValueError(f"unsupported harness mode: {mode!r} (only 'repair' is supported)")
        self.mode = mode
        self.config_hash = config_hash
        self.tokenizer_hashes = dict(
            tokenizer_hashes
            if tokenizer_hashes is not None
            else getattr(self.token_fn, "vocab_hashes", {})
        )
        self.search_byte_cap = int(search_byte_cap)
        self.search_timeout = float(search_timeout)
        self._is_git_repo_cached: Optional[bool] = None

        # Session-local mutable state (always cleared at start of every run)
        self.reads: Dict[str, Tuple[str, int, int]] = {}
        self.before: Dict[str, str] = {}
        self.after: Dict[str, str] = {}
        self.passed: Set[str] = set()
        self.pending_read: Optional[Tuple[str, str, int, int, str, bool]] = None
        self.baseline_revision: str = ""
        self.baseline_snapshot: Dict[str, Optional[str]] = {}
        self.tested_snapshot: Optional[Dict[str, Optional[str]]] = None
        self.tested_head: str = ""
        self.tested_revision: str = ""
        self.external_drift: Set[str] = set()
        self.pending_manual_checks: List[str] = list(self.initial_manual_requirements)
        self._active_session_id: str = ""
        self._current_step: int = 0
        self._last_obs_id: str = ""
        self._last_edit_committed: bool = False

        # Optional deterministic hooks for crash-recovery testing (no-op by default)
        self._before_replace_hook: Optional[Callable[[str], None]] = None
        self._after_replace_hook: Optional[Callable[[str], None]] = None

    def _reset_session_state(self) -> None:
        self.reads = {}
        self.before = {}
        self.after = {}
        self.passed = set()
        self.pending_read = None
        self.baseline_revision = ""
        self.baseline_snapshot = {}
        self.tested_snapshot = None
        self.tested_head = ""
        self.tested_revision = ""
        self.external_drift = set()
        self.pending_manual_checks = list(self.initial_manual_requirements)
        self._current_step = 0
        self._last_obs_id = ""
        self._last_edit_committed = False

    def _safe_path(self, rel_path: str) -> Optional[Path]:
        if not isinstance(rel_path, str) or not rel_path or "\x00" in rel_path or rel_path.startswith("/"):
            return None
        try:
            rel_p = Path(rel_path)
            if ".." in rel_p.parts:
                return None
            full = (self.repo_root / rel_p).resolve()
            full.relative_to(self.repo_root)
        except (OSError, ValueError):
            return None
        return full

    def _norm_rel(self, rel_path: str) -> Optional[str]:
        p = self._safe_path(rel_path)
        if p is None:
            return None
        return p.relative_to(self.repo_root).as_posix()

    def _lang_for(self, path: Path) -> str:
        return EXT_LANG.get(path.suffix.lower(), self.lang)

    @staticmethod
    def _focus_symbols(ticket: str) -> List[str]:
        syms = re.findall(r"`([A-Za-z_][A-Za-z0-9_]{2,})`", ticket)
        syms += [
            w
            for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]{4,}\b", ticket)
            if any(c.isupper() or c == "_" for c in w[1:])
        ]
        return list(dict.fromkeys(syms))[:10]

    def _is_git_repo(self) -> bool:
        if self._is_git_repo_cached is not None:
            return self._is_git_repo_cached
        try:
            p = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                timeout=5,
            )
            self._is_git_repo_cached = p.returncode == 0 and p.stdout.strip() == "true"
        except (FileNotFoundError, subprocess.SubprocessError):
            self._is_git_repo_cached = False
        return self._is_git_repo_cached

    def _git_head(self) -> str:
        try:
            p = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if p.returncode == 0 and p.stdout.strip():
                return p.stdout.strip()
        except (FileNotFoundError, subprocess.SubprocessError):
            pass
        return ""

    @contextlib.contextmanager
    def _edit_lock(self) -> Iterator[None]:
        """Cooperative lock placed outside the target repo to serialize hash-check + replace."""
        if fcntl is None:
            yield
            return
        lock_root = (
            self.session_store.store_dir
            if self.session_store is not None
            else Path(tempfile.gettempdir())
        )
        lock_key = sha256(str(self.repo_root).encode("utf-8")).hexdigest()[:16]
        lock_path = lock_root / f".agent_edit_{lock_key}.lock"
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def _hash_rel(self, rel: str) -> Optional[str]:
        p = self._safe_path(rel)
        if p is None or not p.is_file():
            return None
        try:
            return sha256(p.read_bytes()).hexdigest()
        except OSError:
            return None

    def _snapshot_workspace(self) -> Dict[str, Optional[str]]:
        """Capture deterministic content hashes for tracked inputs, test/config files, and dirty files."""
        paths: Set[str] = set()
        paths.update(self.before.keys())
        paths.update(self.after.keys())
        paths.update(self.reads.keys())
        paths.update(self.tracked_input_paths)
        paths.update(self.baseline_snapshot.keys())

        if self._is_git_repo():
            try:
                st = subprocess.run(
                    ["git", "status", "--porcelain=v1", "-z", "-uall"],
                    cwd=self.repo_root,
                    capture_output=True,
                    timeout=5,
                )
                if st.returncode == 0:
                    entries = st.stdout.split(b"\x00")
                    i = 0
                    while i < len(entries):
                        ent = entries[i]
                        if len(ent) >= 4:
                            code = ent[:2].decode("ascii", errors="replace")
                            rel = ent[3:].decode("utf-8", errors="replace")
                            parts = Path(rel).parts
                            if not any(part in _IGNORED_SNAPSHOT_DIRS for part in parts):
                                paths.add(rel)
                            if code[0] in ("R", "C") and i + 1 < len(entries):
                                i += 1
                        i += 1
            except (FileNotFoundError, subprocess.SubprocessError):
                pass
            # Also track test & config files in git repo (bounded scan).
            try:
                ls = subprocess.run(
                    ["git", "ls-files", "-z"],
                    cwd=self.repo_root,
                    capture_output=True,
                    timeout=5,
                )
                if ls.returncode == 0:
                    for raw_rel in ls.stdout.split(b"\x00"):
                        if not raw_rel:
                            continue
                        rel = raw_rel.decode("utf-8", errors="replace")
                        if Path(rel).name in _TRACKED_CONFIG_NAMES or _TEST_FILE_RE.search(rel):
                            paths.add(rel)
            except (FileNotFoundError, subprocess.SubprocessError):
                pass
        else:
            # Non-git temporary directory: hash repo files cleanly while skipping caches.
            count = 0
            for dirpath, dirnames, filenames in os.walk(self.repo_root):
                dirnames[:] = sorted(d for d in dirnames if d not in _IGNORED_SNAPSHOT_DIRS)
                for fn in sorted(filenames):
                    if fn.endswith(".pyc"):
                        continue
                    rel = (Path(dirpath) / fn).relative_to(self.repo_root).as_posix()
                    paths.add(rel)
                    count += 1
                    if count >= 5000:
                        break
                if count >= 5000:
                    break

        return {rel: self._hash_rel(rel) for rel in sorted(paths)}

    def _compute_revision_tag(self, snap: Dict[str, Optional[str]]) -> str:
        payload = json.dumps(snap, sort_keys=True, separators=(",", ":")).encode("utf-8")
        snap_h = sha256(payload).hexdigest()[:12]
        head = self._git_head()
        return f"{head[:12]}@{snap_h}" if head else f"worktree@{snap_h}"

    def _current_workspace_revision(self) -> str:
        return self._compute_revision_tag(self._snapshot_workspace())

    def _record_external_drift(
        self,
        ref_snap: Dict[str, Optional[str]],
        cur_snap: Dict[str, Optional[str]],
    ) -> List[str]:
        drifted: List[str] = []
        for k in sorted(set(ref_snap) | set(cur_snap)):
            if ref_snap.get(k) != cur_snap.get(k):
                self.external_drift.add(k)
                drifted.append(k)
        return drifted

    def _persist_obs(self, kind: str, raw_text: str, *, truncated: bool = False) -> str:
        if self.session_store is None or not self._active_session_id:
            return ""
        obs_id, _ = self.session_store.record_observation(
            self._active_session_id,
            step=self._current_step,
            kind=kind,
            raw_text=raw_text,
            truncated=truncated,
        )
        self._last_obs_id = obs_id
        return obs_id

    def _search_untracked_files(self, query: str, remaining_bytes: int) -> Tuple[str, bool]:
        if remaining_bytes <= 0:
            return "", True
        try:
            proc = subprocess.run(
                ["git", "ls-files", "--others", "--exclude-standard", "-z"],
                cwd=self.repo_root,
                capture_output=True,
                timeout=min(5.0, self.search_timeout),
            )
            if proc.returncode != 0:
                return "", False
            untracked = [p.decode("utf-8", errors="replace") for p in proc.stdout.split(b"\x00") if p]
        except (FileNotFoundError, subprocess.SubprocessError):
            return "", False

        lines_out: List[str] = []
        used = 0
        capped = False
        for rel in untracked[:500]:
            if any(part in _IGNORED_SNAPSHOT_DIRS for part in Path(rel).parts):
                continue
            p = self._safe_path(rel)
            if not p or not p.is_file():
                continue
            try:
                if p.stat().st_size > 1_000_000:
                    continue
                raw = p.read_bytes()
                if b"\x00" in raw[:4096]:
                    continue
                text = raw.decode("utf-8", errors="replace")
            except OSError:
                continue
            hits = 0
            for idx, ln in enumerate(text.splitlines(), 1):
                if query in ln:
                    row = f"{rel}:{idx}:{ln}"
                    row_b = len(row.encode("utf-8")) + 1
                    if used + row_b > remaining_bytes:
                        capped = True
                        break
                    lines_out.append(row)
                    used += row_b
                    hits += 1
                    if hits >= 3:
                        break
            if capped:
                break
        return "\n".join(lines_out), capped

    def _python_fallback_search(self, query: str, byte_cap: int) -> Tuple[str, bool]:
        lines_out: List[str] = []
        used = 0
        capped = False
        deadline = time.monotonic() + self.search_timeout
        for dirpath, dirnames, filenames in os.walk(self.repo_root, followlinks=False):
            dp = Path(dirpath)
            dirnames[:] = sorted(
                d for d in dirnames
                if d not in _IGNORED_SNAPSHOT_DIRS and not (dp / d).is_symlink()
            )
            for fn in sorted(filenames):
                if time.monotonic() > deadline:
                    raise subprocess.TimeoutExpired(["python-search", query], self.search_timeout)
                full = dp / fn
                if full.is_symlink():
                    continue
                try:
                    rel = full.relative_to(self.repo_root).as_posix()
                except ValueError:
                    continue
                safe_p = self._safe_path(rel)
                if safe_p is None or not safe_p.is_file():
                    continue
                try:
                    if safe_p.stat().st_size > 1_000_000:
                        continue
                    raw = safe_p.read_bytes()
                    if b"\x00" in raw[:4096]:
                        continue
                    text = raw.decode("utf-8", errors="replace")
                except OSError:
                    continue
                hits = 0
                for idx, ln in enumerate(text.splitlines(), 1):
                    if query in ln:
                        row = f"{rel}:{idx}:{ln}"
                        row_b = len(row.encode("utf-8")) + 1
                        if used + row_b > byte_cap:
                            capped = True
                            break
                        lines_out.append(row)
                        used += row_b
                        hits += 1
                        if hits >= 3:
                            break
                if capped:
                    break
            if capped:
                break
        return "\n".join(lines_out), capped

    def _bounded_search(self, query: str) -> Tuple[str, Optional[str]]:
        """Execute bounded streaming search. Returns `(raw_output, error_message_or_None)`."""
        if self._is_git_repo():
            try:
                rc, out, err, capped = _run_streaming_command(
                    ["git", "grep", "-n", "-F", "--", query],
                    cwd=self.repo_root,
                    timeout_s=self.search_timeout,
                    byte_cap=self.search_byte_cap,
                )
                if rc not in (0, 1) and not capped:
                    return "", f"Search failed (`git grep` rc={rc}): {err.strip()[:200]}"
                rem = max(0, self.search_byte_cap - len(out.encode("utf-8")))
                untracked_out, _ = self._search_untracked_files(query, rem)
                combined = "\n".join(x for x in (out.strip(), untracked_out.strip()) if x)
                return combined, None
            except subprocess.TimeoutExpired:
                return "", f"Search timed out after {self.search_timeout:.0f}s for `{query}`."
            except FileNotFoundError:
                pass

        for cmd, label in (
            (["rg", "-n", "--fixed-strings", "--max-count", "3", "--", query, "."], "rg"),
            (["grep", "-rnF", "--", query, "."], "grep"),
        ):
            try:
                rc, out, err, capped = _run_streaming_command(
                    cmd,
                    cwd=self.repo_root,
                    timeout_s=self.search_timeout,
                    byte_cap=self.search_byte_cap,
                )
                if rc == 0 or rc == 1 or capped:
                    return out, None
                return "", f"Search failed (`{label}` rc={rc}): {err.strip()[:200]}"
            except FileNotFoundError:
                continue
            except subprocess.TimeoutExpired:
                return "", f"Search timed out after {self.search_timeout:.0f}s for `{query}`."
            except OSError as exc:
                return "", f"Search failed (`{label}`): {exc}"

        try:
            out, _ = self._python_fallback_search(query, self.search_byte_cap)
            return out, None
        except subprocess.TimeoutExpired:
            return "", f"Search timed out after {self.search_timeout:.0f}s for `{query}`."

    def pin_constraint(self, state: WorkingState, constraint: str) -> None:
        """Pin an immutable requirement/exception (e.g., delayed API key rule) into state and session log."""
        text = (constraint or "").strip()
        if not text:
            return
        if text not in state.pinned_constraints:
            state.pinned_constraints.append(text)
        if self.session_store is not None and self._active_session_id:
            self.session_store.record_constraint(
                self._active_session_id,
                step=self._current_step,
                constraint=text,
            )

    def _collect_session_changed_files(self) -> Tuple[List[str], List[str]]:
        """Compute truthful session-local changed files and separate external drift."""
        changed: List[str] = []
        drift: Set[str] = set(self.external_drift)

        for rel, after_hash in sorted(self.after.items()):
            cur_hash = self._hash_rel(rel)
            before_hash = self.before.get(rel)
            if cur_hash == after_hash and cur_hash != before_hash:
                changed.append(rel)
            elif cur_hash != after_hash and cur_hash != before_hash:
                drift.add(rel)

        cur_snap = self._snapshot_workspace()
        for rel in sorted(set(self.baseline_snapshot) | set(cur_snap)):
            if rel in self.after:
                continue
            if self.baseline_snapshot.get(rel) != cur_snap.get(rel):
                drift.add(rel)

        cur_head = self._git_head()
        if self.baseline_revision and cur_head != self.baseline_revision:
            drift.add(f"git:HEAD({self.baseline_revision[:12]}->{cur_head[:12] or 'none'})")

        return sorted(changed), sorted(drift)

    def execute_tool(self, call: Dict[str, object], state: WorkingState) -> Tuple[str, bool]:
        """Execute a strictly validated JSON tool call. Returns `(compacted_observation, tests_passed)`."""
        tool = call.get("tool")
        self._last_edit_committed = False

        if tool == "search":
            query = str(call.get("query", "")).strip()
            if not query:
                return "Search failed: empty query.", False
            raw, err = self._bounded_search(query)
            if err is not None:
                obs_id = self._persist_obs("error", err)
                return f"{err} [obs:{obs_id}]" if obs_id else err, False
            obs_id = self._persist_obs("search", raw)
            obs = compact_search(raw, query=query, max_hits=8, obs_id=obs_id)
            for line in obs.splitlines()[1:]:
                m = re.match(r"^([^:]+):\d+:", line)
                if m:
                    fp = m.group(1)
                    if fp not in state.found_paths:
                        state.found_paths.append(fp)
                        if self.session_store is not None and self._active_session_id:
                            self.session_store.record_found_path(
                                self._active_session_id, step=self._current_step, path=fp
                            )
            return obs, False

        if tool == "outline":
            rel_in = str(call.get("path", "")).strip()
            rel = self._norm_rel(rel_in)
            p = self._safe_path(rel_in)
            if not p or not rel or not p.is_file():
                return f"Outline failed: `{rel_in}` not found. Use search to verify the path.", False
            try:
                src = p.read_bytes().decode("utf-8")
            except (UnicodeError, OSError) as exc:
                return f"Outline failed on `{rel}`: {exc}", False
            if rel not in state.found_paths:
                state.found_paths.append(rel)
                if self.session_store is not None and self._active_session_id:
                    self.session_store.record_found_path(
                        self._active_session_id, step=self._current_step, path=rel
                    )
            state.inspected.append(f"{rel}:outline")
            rendered = outline_file(
                src,
                self._lang_for(p),
                path=rel,
                max_chars=min(1200, self.cfg["max_obs_chars"]),
                focus_symbols=self._focus_symbols(state.ticket),
            )
            self._persist_obs("outline", rendered)
            return rendered, False

        if tool == "read":
            rel_in = str(call.get("path", "")).strip()
            rel = self._norm_rel(rel_in)
            p = self._safe_path(rel_in)
            # Remove any previous read permission for this path at new read time.
            if rel:
                self.reads.pop(rel, None)
            self.pending_read = None
            if not p or not rel or not p.is_file():
                return f"Read failed: `{rel_in}` not found. Use search to verify the path.", False
            try:
                raw = p.read_bytes()
                src = raw.decode("utf-8")
            except (UnicodeError, OSError) as exc:
                return f"Read failed on `{rel}`: {exc}", False
            total = len(src.splitlines())
            start = call.get("start")
            end = call.get("end")
            symbol = call.get("symbol")

            # Guardrail: auto-compact to outline if model requests whole long file (NOT edit auth!)
            if start is None and end is None and not symbol and total > self.auto_outline_threshold:
                state.inspected.append(f"{rel}:outline")
                rendered = (
                    outline_file(
                        src,
                        self._lang_for(p),
                        path=rel,
                        max_chars=min(1200, self.cfg["max_obs_chars"]),
                        focus_symbols=self._focus_symbols(state.ticket),
                    )
                    + f"\nNote: file exceeds {self.auto_outline_threshold} lines; "
                    + "call read(path, start, end) or read(path, symbol) for target lines."
                )
                self._persist_obs("outline", rendered)
                return rendered, False

            try:
                win = read_window(
                    src,
                    start=start if start is not None else 1,  # type: ignore[arg-type]
                    end=end,  # type: ignore[arg-type]
                    symbol=str(symbol) if symbol else None,
                    lang=self._lang_for(p),
                    path=rel,
                    max_lines=self.cfg["max_read_lines"],
                    max_chars=self.cfg["max_obs_chars"],
                )
            except ValueError as exc:
                msg = f"Read failed on `{rel}`: {exc}"
                self._persist_obs("error", msg)
                return msg, False

            self._persist_obs("read", win["rendered"], truncated=bool(win.get("truncated", False)))
            if rel not in state.found_paths:
                state.found_paths.append(rel)
            if win.get("complete_lines", True) and win["end"] >= win["start"]:
                state.inspected.append(f"{rel}:L{win['start']}-L{win['end']}")
                self.pending_read = (
                    rel,
                    sha256(raw).hexdigest(),
                    int(win["start"]),
                    int(win["end"]),
                    str(win["rendered"]),
                    True,
                )
            return str(win["rendered"]), False

        if tool == "edit":
            rel_in = str(call.get("path", "")).strip()
            old = str(call.get("old", ""))
            new = str(call.get("new", ""))
            rel = self._norm_rel(rel_in)
            p = self._safe_path(rel_in)
            if not p or not rel or not p.is_file():
                return compact_edit_result(rel_in, 0, 0, False, "file does not exist"), False
            try:
                with self._edit_lock():
                    raw = p.read_bytes()
                    cur_hash = sha256(raw).hexdigest()
                    if rel in self.after and cur_hash != self.after[rel]:
                        self.external_drift.add(rel)
                        self.reads.pop(rel, None)
                        self.passed.clear()
                        self.tested_snapshot = None
                        self.tested_head = ""
                        self.tested_revision = ""
                        return compact_edit_result(
                            rel,
                            0,
                            0,
                            False,
                            "file modified externally since last edit; reconcile external changes and re-read",
                        ), False

                    if rel not in self.reads:
                        raise KeyError("no valid complete read authorization; call read(path, start, end) first")

                    updated, start_line, end_line = replace_seen(raw, self.reads[rel], old, new)
                    after_hash = sha256(updated).hexdigest()

                    intent_recorded = False
                    if self.session_store is not None and self._active_session_id:
                        self.session_store.record_edit_intent(
                            self._active_session_id,
                            step=self._current_step,
                            path=rel,
                            before_sha256=cur_hash,
                            expected_after_sha256=after_hash,
                            start_line=start_line,
                            end_line=end_line,
                            old_sha256=sha256(old.encode("utf-8")).hexdigest(),
                            new_sha256=sha256(new.encode("utf-8")).hexdigest(),
                        )
                        intent_recorded = True

                    mode = stat.S_IMODE(p.stat().st_mode)
                    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".agent_edit_")
                    replaced = False
                    try:
                        with os.fdopen(fd, "wb") as f:
                            f.write(updated)
                            f.flush()
                            os.fsync(f.fileno())
                        os.chmod(tmp, mode)
                        if p.read_bytes() != raw:
                            raise ValueError("changed during edit")
                        if self._before_replace_hook is not None:
                            self._before_replace_hook(rel)
                        os.replace(tmp, p)
                        replaced = True
                        if p.suffix.lower() == ".py":
                            pycache = p.parent / "__pycache__"
                            if pycache.is_dir():
                                for pyc in pycache.glob(f"{p.stem}.*.pyc"):
                                    pyc.unlink(missing_ok=True)
                        if self._after_replace_hook is not None:
                            self._after_replace_hook(rel)
                    except (ValueError, KeyError, UnicodeError, OSError) as edit_exc:
                        if intent_recorded and not replaced and self.session_store is not None and self._active_session_id:
                            self.session_store.record_edit_aborted(
                                self._active_session_id,
                                step=self._current_step,
                                path=rel,
                                before_sha256=cur_hash,
                                reason=str(edit_exc),
                            )
                        raise
                    finally:
                        Path(tmp).unlink(missing_ok=True)

                    self.before.setdefault(rel, cur_hash)
                    self.after[rel] = after_hash
                    self.reads.pop(rel, None)
                    self.passed.clear()
                    self.tested_snapshot = None
                    self.tested_head = ""
                    self.tested_revision = ""
                    state.last_test = "pending after edit"
                    self._last_edit_committed = True

                    if self.session_store is not None and self._active_session_id:
                        self.session_store.record_edit_complete(
                            self._active_session_id,
                            step=self._current_step,
                            path=rel,
                            before_sha256=cur_hash,
                            after_sha256=after_hash,
                            start_line=start_line,
                            end_line=end_line,
                        )
            except (ValueError, KeyError, UnicodeError, OSError) as exc:
                detail = str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)
                msg = compact_edit_result(
                    rel,
                    0,
                    0,
                    False,
                    f"{detail}; re-read via read(path, start, end)",
                )
                self._persist_obs("error", msg)
                return msg, False

            tag = f"{rel}:L{start_line}-L{end_line}"
            if tag not in state.edited:
                state.edited.append(tag)
            obs_text = compact_edit_result(rel, start_line, end_line, True)
            self._persist_obs("edit", obs_text)
            return obs_text, False

        if tool == "run_test":
            name = str(call.get("test", "")).strip()
            if not self.test_runner or not self.required_tests or name not in self.required_tests:
                return "Unknown or missing mandatory check.", False
            if not any(self.before.get(k) != v for k, v in self.after.items()):
                return "No effective repair yet.", False

            def current_edited_ok() -> bool:
                for k, expected_h in self.after.items():
                    if self._hash_rel(k) != expected_h:
                        return False
                return True

            if not current_edited_ok():
                self.passed.clear()
                self.tested_snapshot = None
                self.tested_head = ""
                self.tested_revision = ""
                return "Workspace changed; re-read.", False

            pre_snap = self._snapshot_workspace()
            pre_head = self._git_head()
            if (
                self.tested_snapshot is not None
                and (pre_snap != self.tested_snapshot or pre_head != self.tested_head)
            ):
                self._record_external_drift(self.tested_snapshot, pre_snap)
                if pre_head != self.tested_head and self.tested_head:
                    self.external_drift.add(
                        f"git:HEAD({self.tested_head[:12]}->{pre_head[:12] or 'none'})"
                    )
                self.passed.clear()
                self.tested_snapshot = None
                self.tested_head = ""
                self.tested_revision = ""

            cmd_str = str(getattr(self.test_runner, "command_str", name))
            try:
                ok, raw_out = self.test_runner(name)
            except (subprocess.TimeoutExpired, OSError) as exc:
                self.passed.discard(name)
                state.last_test = f"ERROR {name}"
                self._persist_obs("error", f"test runner failure ({name}): {exc}")
                raise

            obs_id = self._persist_obs("test", raw_out)
            post_snap = self._snapshot_workspace()
            post_head = self._git_head()
            if not current_edited_ok() or post_snap != pre_snap or post_head != pre_head:
                self._record_external_drift(pre_snap, post_snap)
                if post_head != pre_head:
                    self.external_drift.add(
                        f"git:HEAD({pre_head[:12] or 'none'}->{post_head[:12] or 'none'})"
                    )
                self.passed.clear()
                self.tested_snapshot = None
                self.tested_head = ""
                self.tested_revision = ""
                state.last_test = f"INVALIDATED {name}"
                return "Workspace changed during tests.", False

            rev_tag = self._compute_revision_tag(post_snap)
            if self.session_store is not None and self._active_session_id:
                raw_rc = getattr(self.test_runner, "last_returncode", None)
                recorded_rc = raw_rc if type(raw_rc) is int else (0 if ok else 1)
                self.session_store.record_test_result(
                    self._active_session_id,
                    step=self._current_step,
                    test_name=name,
                    command=cmd_str,
                    returncode=recorded_rc,
                    passed=ok,
                    obs_id=obs_id,
                    tested_revision=rev_tag,
                    tested_files_sha256={k: v for k, v in self.after.items()},
                )

            state.last_test = ("PASS " if ok else "FAIL ") + name
            if not ok:
                self.passed.discard(name)
                return compact_test_error(self.lang, raw_out, test_name=name, obs_id=obs_id), False

            self.passed.add(name)
            self.tested_snapshot = post_snap
            self.tested_head = post_head
            self.tested_revision = rev_tag
            pending = sorted(set(self.required_tests) - self.passed)
            if pending:
                return "Pending: " + ", ".join(pending), False
            if self.pending_manual_checks:
                return (
                    "Automated checks passed; pending manual checks: "
                    + "; ".join(self.pending_manual_checks),
                    False,
                )
            return "Required checks passed.", True

        return f"Unsupported tool `{tool}`.", False

    def _build_system_prompt(self) -> str:
        if self.required_tests:
            return "Choose one JSON tool call. Required tests: " + ", ".join(self.required_tests)
        return SYSTEM_TOOL_PROMPT

    def _build_result(
        self,
        success: bool,
        traces: List[StepTrace],
        state: WorkingState,
        final_obs: str,
        report_lang: str,
        reason: str = "",
    ) -> RunResult:
        changed, drift = self._collect_session_changed_files()
        req_status = {
            name: ("PASS" if name in self.passed else "PENDING") for name in self.required_tests
        }
        report = format_final_report(
            success,
            changed,
            list(state.edited),
            state.last_test,
            lang=report_lang,
            required_tests=self.required_tests,
            passed_tests=sorted(self.passed),
            tested_revision=self.tested_revision,
            external_drift=drift,
            pending_manual_checks=self.pending_manual_checks,
        )
        if self.session_store is not None and self._active_session_id:
            self.session_store.record_finish(
                self._active_session_id,
                step=self._current_step,
                success=success,
                changed_files=changed,
                external_drift=drift,
                required_tests_status=req_status,
                reason=reason,
            )
        return RunResult(
            success=success,
            steps=traces,
            edited_files=list(state.edited),
            changed_files=changed,
            final_observation=final_obs,
            final_report=report,
            required_tests_status=req_status,
            tested_revision=self.tested_revision,
            external_drift=drift,
            pending_manual_checks=list(self.pending_manual_checks),
            session_id=self._active_session_id,
        )

    def _run_loop(
        self,
        state: WorkingState,
        initial_obs: str,
        model_fn: Callable[[str], str],
        start_step: int,
        max_steps: int,
        report_lang: str,
    ) -> RunResult:
        obs = initial_obs
        traces: List[StepTrace] = []
        seen_actions: Set[Tuple[str, str, str]] = set()
        last_action_rev: Optional[Tuple[str, str]] = None
        sys_prompt = self._build_system_prompt()

        for step in range(start_step, start_step + max_steps):
            self._current_step = step
            obs_id = self._last_obs_id or self._persist_obs("step", obs)
            prompt, ptoks, meta = render_step_prompt_with_meta(
                state,
                obs,
                preset=self.preset,
                reserve_output=self.reserve_output,
                system_prompt=sys_prompt,
                token_fn=self.token_fn,
                obs_id=obs_id or None,
            )
            if ptoks != self.token_fn(prompt) or ptoks + self.reserve_output > self.preset:
                raise ValueError("prompt accounting mismatch")

            obs_retained = bool(meta["obs_retained"])
            if self.pending_read is not None:
                rel, digest, start, end, rendered, complete_lines = self.pending_read
                norm_rendered = (rendered or "").replace("\r\n", "\n").replace("\r", "\n").strip()
                if obs_retained and complete_lines and norm_rendered and norm_rendered in prompt:
                    self.reads[rel] = (digest, start, end)
                self.pending_read = None

            raw = model_fn(prompt)
            call = parse_tool_call(raw)
            if self.session_store is not None and self._active_session_id:
                self.session_store.record_action(
                    self._active_session_id,
                    step=step,
                    prompt_tokens=ptoks,
                    prompt_sha256=sha256(prompt.encode("utf-8")).hexdigest(),
                    raw_output=raw if isinstance(raw, str) else repr(raw),
                    tool_call=call,
                    obs_retained=obs_retained,
                )

            if call is None:
                self._last_obs_id = ""
                obs = (
                    "Invalid JSON tool call. Return exactly one JSON object with tool in "
                    "{search, outline, read, edit, run_test}."
                )
                traces.append(StepTrace(step, ptoks, raw, None, obs, obs_id, obs_retained))
                continue

            sig = json.dumps(call, sort_keys=True, ensure_ascii=False)
            cur_rev = self._current_workspace_revision()
            obs_for_loop = re.sub(r"(?:\[obs:[0-9a-f]{16}\]|\bid=[0-9a-f]{16}\b)", "", obs or "")
            loop_key = (
                sig,
                cur_rev,
                sha256(obs_for_loop.encode("utf-8")).hexdigest(),
            )
            if last_action_rev == (sig, cur_rev) or loop_key in seen_actions:
                self._last_obs_id = ""
                obs = (
                    "Duplicate tool call blocked (cycle detected): choose a different query, "
                    "line range, or action."
                )
                traces.append(StepTrace(step, ptoks, raw, call, obs, obs_id, obs_retained))
                continue
            seen_actions.add(loop_key)
            last_action_rev = (sig, cur_rev)

            self._last_obs_id = ""
            obs, passed = self.execute_tool(call, state)
            traces.append(StepTrace(step, ptoks, raw, call, obs, self._last_obs_id, obs_retained))

            if self._last_edit_committed:
                seen_actions.clear()
                last_action_rev = None

            if passed:
                final_snap = self._snapshot_workspace()
                final_head = self._git_head()
                changed_now, _ = self._collect_session_changed_files()
                all_req_passed = bool(self.required_tests) and set(self.required_tests).issubset(self.passed)
                no_drift = (
                    self.tested_snapshot is not None
                    and final_snap == self.tested_snapshot
                    and final_head == self.tested_head
                )
                has_effective_change = bool(changed_now)
                if all_req_passed and no_drift and has_effective_change and not self.pending_manual_checks:
                    return self._build_result(
                        True, traces, state, obs, report_lang, reason="verified"
                    )
                if not no_drift and self.tested_snapshot is not None:
                    self._record_external_drift(self.tested_snapshot, final_snap)
                    if final_head != self.tested_head and self.tested_head:
                        self.external_drift.add(
                            f"git:HEAD({self.tested_head[:12]}->{final_head[:12] or 'none'})"
                        )
                self.passed.clear()
                self.tested_snapshot = None
                self.tested_head = ""
                self.tested_revision = ""
                obs = "Verification invalidated before completion (workspace drift or missing effective change); re-read and rerun required checks."

        return self._build_result(
            False, traces, state, obs, report_lang, reason="step_budget_exhausted"
        )

    def run(
        self,
        ticket: str,
        model_fn: Callable[[str], str],
        max_steps: int = 12,
        auto_checklist: bool = True,
        report_lang: str = "en",
        *,
        session_id: Optional[str] = None,
    ) -> RunResult:
        self._reset_session_state()
        self._active_session_id = (
            session_id or self.default_session_id or f"session-{uuid.uuid4().hex[:12]}"
        )
        self.baseline_revision = self._git_head()
        self.baseline_snapshot = self._snapshot_workspace()

        reqs = extract_requirements(ticket) if auto_checklist else []
        state = WorkingState(
            repo=self.repo_name,
            ticket=ticket,
            requirements=reqs,
            pinned_constraints=list(self.initial_pinned_constraints),
            pending_manual_checks=list(self.pending_manual_checks),
        )
        if self.session_store is not None:
            self.session_store.record_init(
                self._active_session_id,
                repo_root=self.repo_root,
                repo_name=self.repo_name,
                ticket=ticket,
                requirements=reqs,
                pinned_constraints=state.pinned_constraints,
                pending_manual_checks=state.pending_manual_checks,
                required_tests=self.required_tests,
                baseline_revision=self.baseline_revision,
                baseline_snapshot=self.baseline_snapshot,
                config_hash=self.config_hash,
                tokenizer_hashes=self.tokenizer_hashes,
                preset=self.preset,
                reserve_output=self.reserve_output,
                test_cmd=str(getattr(self.test_runner, "command_str", "")),
            )

        initial_obs = "Workspace: compacted repository harness. Start with search or outline."
        return self._run_loop(
            state=state,
            initial_obs=initial_obs,
            model_fn=model_fn,
            start_step=1,
            max_steps=max_steps,
            report_lang=report_lang,
        )

    def resume(
        self,
        session_id: str,
        model_fn: Callable[[str], str],
        max_steps: int = 12,
        report_lang: str = "en",
        *,
        additional_constraints: Sequence[str] = (),
    ) -> RunResult:
        """Recover controller state from external SessionStore, invalidate receipts/reads, and resume."""
        if self.session_store is None:
            raise ValueError("resume requires a configured session_store")
        self._reset_session_state()
        rec = self.session_store.recover(
            session_id,
            self.repo_root,
            expected_config_hash=self.config_hash or None,
            expected_tokenizer_hashes=self.tokenizer_hashes or None,
        )
        self._active_session_id = rec.session_id
        self.baseline_revision = rec.baseline_revision
        self.baseline_snapshot = dict(rec.baseline_snapshot)
        self.before = dict(rec.before)
        self.after = dict(rec.after)
        self.reads = {}
        self.passed = set()
        self.pending_read = None
        self.tested_snapshot = None
        self.tested_head = ""
        self.tested_revision = ""
        if rec.required_tests:
            if not self.required_tests:
                self.required_tests = rec.required_tests
            elif not set(rec.required_tests).issubset(set(self.required_tests)):
                missing = sorted(set(rec.required_tests) - set(self.required_tests))
                raise ValueError(
                    f"resume cannot drop previously required tests: {missing}"
                )
        self.pending_manual_checks = list(rec.pending_manual_checks)

        state = WorkingState(
            repo=rec.repo_name or self.repo_name,
            ticket=rec.ticket,
            requirements=list(rec.requirements),
            found_paths=list(rec.found_paths),
            edited=list(rec.edited_tags),
            last_test=rec.last_test,
            pinned_constraints=list(rec.pinned_constraints),
            pending_manual_checks=list(rec.pending_manual_checks),
        )
        self._current_step = rec.last_step
        for c in additional_constraints:
            self.pin_constraint(state, c)

        note = rec.intent_recovery_note or "Session recovered from external store."
        initial_obs = (
            f"{note} All previous read permissions and test receipts were invalidated; "
            "re-read before editing and rerun all required checks."
        )
        return self._run_loop(
            state=state,
            initial_obs=initial_obs,
            model_fn=model_fn,
            start_step=rec.last_step + 1,
            max_steps=max_steps,
            report_lang=report_lang,
        )
