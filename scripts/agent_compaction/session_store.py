"""External revisioned session store and crash recovery for CompactedRepoHarness.

Persists content-addressed raw observations and a monotonically sequenced JSONL
event log strictly outside the target repository working tree so the controller
can recover immutable requirements, pinned constraints, edit intents, and hashes
without relying on model recollection or compact summaries.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCHEMA_VERSION = 1
_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")


class LogCorruptionError(ValueError):
    """Raised when interior corruption or sequence violation is detected in a session log."""


class ReconciliationError(RuntimeError):
    """Raised when on-disk repository state conflicts with recorded edit intents or hashes."""


def append_event(path: Path, event: Dict[str, Any]) -> None:
    """Atomically append one canonical JSONL record with flush + fsync (single-writer primitive)."""
    data = (json.dumps(event, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("ab") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def _is_inside(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _git_head(repo_root: Path) -> str:
    try:
        p = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=5,
        )
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return ""


def _validate_session_id(session_id: str) -> str:
    if not isinstance(session_id, str) or not _SAFE_SESSION_ID_RE.match(session_id) or session_id in (".", ".."):
        raise ValueError(f"invalid session_id: {session_id!r}")
    return session_id


@dataclass
class RecoveredSession:
    session_id: str
    repo_name: str
    ticket: str
    requirements: List[str] = field(default_factory=list)
    pinned_constraints: List[str] = field(default_factory=list)
    pending_manual_checks: List[str] = field(default_factory=list)
    required_tests: Tuple[str, ...] = ()
    baseline_revision: str = ""
    baseline_snapshot: Dict[str, Optional[str]] = field(default_factory=dict)
    config_hash: str = ""
    tokenizer_hashes: Dict[str, str] = field(default_factory=dict)
    before: Dict[str, str] = field(default_factory=dict)
    after: Dict[str, str] = field(default_factory=dict)
    edited_tags: List[str] = field(default_factory=list)
    found_paths: List[str] = field(default_factory=list)
    last_step: int = 0
    next_seq: int = 1
    last_test: str = "pending after recovery"
    partial_tail: Optional[str] = None
    partial_tail_path: Optional[Path] = None
    intent_recovery_note: str = ""


class SessionStore:
    """Revisioned event log + content-addressed raw observation store outside target repo."""

    def __init__(self, store_dir: Path, *, repo_root: Optional[Path] = None):
        self.store_dir = Path(store_dir).resolve()
        if repo_root is not None and _is_inside(self.store_dir, Path(repo_root).resolve()):
            raise ValueError(
                f"session store ({self.store_dir}) must reside outside target repository ({Path(repo_root).resolve()})"
            )
        self.obs_dir = self.store_dir / "observations"
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.obs_dir.mkdir(parents=True, exist_ok=True)
        self._seq_by_session: Dict[str, int] = {}
        self._step_by_session: Dict[str, int] = {}

    def log_path(self, session_id: str) -> Path:
        sid = _validate_session_id(session_id)
        return self.store_dir / f"{sid}.events.jsonl"

    def save_observation(self, raw_text: str) -> Tuple[str, str]:
        """Persist raw observation content-addressed by SHA-256 and return `(obs_id, full_sha256)`."""
        raw_bytes = (raw_text or "").encode("utf-8")
        full_sha = hashlib.sha256(raw_bytes).hexdigest()
        obs_id = full_sha[:16]
        target = self.obs_dir / f"{obs_id}.txt"
        if target.is_file():
            existing = target.read_bytes()
            if hashlib.sha256(existing).hexdigest() != full_sha:
                raise LogCorruptionError(f"observation content hash collision/corruption for {obs_id}")
            return obs_id, full_sha
        fd, tmp = tempfile.mkstemp(dir=self.obs_dir, prefix=f".{obs_id}.")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(raw_bytes)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, target)
        finally:
            Path(tmp).unlink(missing_ok=True)
        return obs_id, full_sha

    def load_observation(self, obs_id: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{16}", obs_id or ""):
            raise ValueError(f"invalid obs_id: {obs_id!r}")
        target = self.obs_dir / f"{obs_id}.txt"
        if not target.is_file():
            raise FileNotFoundError(f"observation not found: {obs_id}")
        raw = target.read_bytes()
        if hashlib.sha256(raw).hexdigest()[:16] != obs_id:
            raise LogCorruptionError(f"observation digest mismatch for {obs_id}")
        return raw.decode("utf-8")

    def _next_seq(self, session_id: str, step: int) -> int:
        prev_step = self._step_by_session.get(session_id, 0)
        if step < prev_step:
            raise ValueError(f"non-monotonic step for session {session_id}: {step} < {prev_step}")
        seq = self._seq_by_session.get(session_id, 0) + 1
        self._seq_by_session[session_id] = seq
        self._step_by_session[session_id] = step
        return seq

    def record_event(self, session_id: str, event_type: str, *, step: int, payload: Dict[str, Any]) -> Dict[str, Any]:
        sid = _validate_session_id(session_id)
        seq = self._next_seq(sid, int(step))
        event = {
            "schema_version": SCHEMA_VERSION,
            "session_id": sid,
            "seq": seq,
            "step": int(step),
            "type": event_type,
            **payload,
        }
        append_event(self.log_path(sid), event)
        return event

    def record_init(
        self,
        session_id: str,
        *,
        repo_root: Path,
        repo_name: str,
        ticket: str,
        requirements: List[str],
        pinned_constraints: List[str],
        pending_manual_checks: List[str],
        required_tests: Tuple[str, ...],
        baseline_revision: str,
        baseline_snapshot: Dict[str, Optional[str]],
        config_hash: str,
        tokenizer_hashes: Dict[str, str],
        preset: int,
        reserve_output: int,
        test_cmd: str = "",
    ) -> Dict[str, Any]:
        sid = _validate_session_id(session_id)
        if self.log_path(sid).exists():
            raise FileExistsError(f"session log already exists for session_id={sid!r}")
        return self.record_event(
            session_id,
            "session_init",
            step=0,
            payload={
                "repo_root": str(Path(repo_root).resolve()),
                "repo_name": repo_name,
                "ticket": ticket,
                "requirements": list(requirements),
                "pinned_constraints": list(pinned_constraints),
                "pending_manual_checks": list(pending_manual_checks),
                "required_tests": list(required_tests),
                "baseline_revision": baseline_revision,
                "baseline_snapshot": dict(baseline_snapshot),
                "config_hash": config_hash,
                "tokenizer_hashes": dict(tokenizer_hashes),
                "preset": int(preset),
                "reserve_output": int(reserve_output),
                "test_cmd": test_cmd,
            },
        )

    def record_observation(
        self,
        session_id: str,
        *,
        step: int,
        kind: str,
        raw_text: str,
        truncated: bool = False,
    ) -> Tuple[str, str]:
        obs_id, full_sha = self.save_observation(raw_text)
        self.record_event(
            session_id,
            "observation",
            step=step,
            payload={
                "kind": kind,
                "obs_id": obs_id,
                "obs_sha256": full_sha,
                "truncated": bool(truncated),
                "bytes": len((raw_text or "").encode("utf-8")),
            },
        )
        return obs_id, full_sha

    def record_action(
        self,
        session_id: str,
        *,
        step: int,
        prompt_tokens: int,
        prompt_sha256: str,
        raw_output: str,
        tool_call: Optional[Dict[str, object]],
        obs_retained: bool,
    ) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "action",
            step=step,
            payload={
                "prompt_tokens": int(prompt_tokens),
                "prompt_sha256": prompt_sha256,
                "raw_output": raw_output,
                "tool_call": tool_call,
                "obs_retained": bool(obs_retained),
            },
        )

    def record_edit_intent(
        self,
        session_id: str,
        *,
        step: int,
        path: str,
        before_sha256: str,
        expected_after_sha256: str,
        start_line: int,
        end_line: int,
        old_sha256: str,
        new_sha256: str,
    ) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "edit_intent",
            step=step,
            payload={
                "path": path,
                "before_sha256": before_sha256,
                "expected_after_sha256": expected_after_sha256,
                "start_line": int(start_line),
                "end_line": int(end_line),
                "old_sha256": old_sha256,
                "new_sha256": new_sha256,
            },
        )

    def record_edit_complete(
        self,
        session_id: str,
        *,
        step: int,
        path: str,
        before_sha256: str,
        after_sha256: str,
        start_line: int,
        end_line: int,
        recovered: bool = False,
    ) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "edit_complete",
            step=step,
            payload={
                "path": path,
                "before_sha256": before_sha256,
                "after_sha256": after_sha256,
                "start_line": int(start_line),
                "end_line": int(end_line),
                "recovered": bool(recovered),
            },
        )

    def record_edit_aborted(
        self,
        session_id: str,
        *,
        step: int,
        path: str,
        before_sha256: str,
        reason: str = "",
        recovered: bool = False,
    ) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "edit_aborted",
            step=step,
            payload={
                "path": path,
                "before_sha256": before_sha256,
                "reason": reason,
                "recovered": bool(recovered),
            },
        )

    def record_test_result(
        self,
        session_id: str,
        *,
        step: int,
        test_name: str,
        command: str,
        returncode: Optional[int],
        passed: bool,
        obs_id: str,
        tested_revision: str,
        tested_files_sha256: Dict[str, str],
    ) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "test_result",
            step=step,
            payload={
                "test_name": test_name,
                "command": command,
                "returncode": returncode,
                "passed": bool(passed),
                "obs_id": obs_id,
                "tested_revision": tested_revision,
                "tested_files_sha256": dict(tested_files_sha256),
            },
        )

    def record_constraint(self, session_id: str, *, step: int, constraint: str) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "constraint_pinned",
            step=step,
            payload={"constraint": constraint},
        )

    def record_found_path(self, session_id: str, *, step: int, path: str) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "found_path",
            step=step,
            payload={"path": path},
        )

    def record_finish(
        self,
        session_id: str,
        *,
        step: int,
        success: bool,
        changed_files: List[str],
        external_drift: List[str],
        required_tests_status: Dict[str, str],
        reason: str = "",
    ) -> Dict[str, Any]:
        return self.record_event(
            session_id,
            "session_finish",
            step=step,
            payload={
                "success": bool(success),
                "changed_files": list(changed_files),
                "external_drift": list(external_drift),
                "required_tests_status": dict(required_tests_status),
                "reason": reason,
            },
        )

    def recover(
        self,
        session_id: str,
        repo_root: Path,
        *,
        expected_config_hash: Optional[str] = None,
        expected_tokenizer_hashes: Optional[Dict[str, str]] = None,
    ) -> RecoveredSession:
        """Recover controller state from disk, reconciling edit intents and rejecting interior corruption."""
        sid = _validate_session_id(session_id)
        repo_root = Path(repo_root).resolve()
        if _is_inside(self.store_dir, repo_root):
            raise ValueError("session store must reside outside target repository")

        path = self.log_path(sid)
        if not path.is_file():
            raise FileNotFoundError(f"session log not found: {path}")

        raw_bytes = path.read_bytes()
        if not raw_bytes:
            raise LogCorruptionError(f"empty session log: {path}")

        raw_lines = raw_bytes.split(b"\n")
        if raw_lines and raw_lines[-1] == b"":
            raw_lines = raw_lines[:-1]

        events: List[Dict[str, Any]] = []
        valid_raw_lines: List[bytes] = []
        partial_tail: Optional[str] = None
        partial_tail_path: Optional[Path] = None
        had_trailing_blank = False
        last_seq = 0
        last_step = 0

        for idx, line_bytes in enumerate(raw_lines):
            is_last = idx == len(raw_lines) - 1
            if not line_bytes.strip():
                if not is_last:
                    raise LogCorruptionError(f"blank interior record at line {idx + 1} in {path}")
                had_trailing_blank = True
                continue
            try:
                text = line_bytes.decode("utf-8")
                obj = json.loads(text)
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                if is_last:
                    partial_tail = line_bytes.decode("utf-8", errors="replace")
                    partial_tail_path = self.store_dir / f"{sid}.partial_tail.txt"
                    partial_tail_path.write_bytes(line_bytes)
                    break
                raise LogCorruptionError(f"interior log corruption at line {idx + 1} in {path}: {exc}") from exc

            if not isinstance(obj, dict):
                raise LogCorruptionError(f"non-object record at line {idx + 1}")
            if obj.get("schema_version") != SCHEMA_VERSION or obj.get("session_id") != sid:
                raise LogCorruptionError(f"schema/session mismatch at line {idx + 1}")
            seq = obj.get("seq")
            step = obj.get("step")
            if type(seq) is not int or seq <= last_seq:
                raise LogCorruptionError(f"non-monotonic seq at line {idx + 1}: {seq} <= {last_seq}")
            if type(step) is not int or step < last_step:
                raise LogCorruptionError(f"non-monotonic step at line {idx + 1}: {step} < {last_step}")
            last_seq = seq
            last_step = step
            events.append(obj)
            valid_raw_lines.append(line_bytes)

        if not events or events[0].get("type") != "session_init":
            raise LogCorruptionError(f"session log {path} missing leading session_init record")

        # If a truncated trailing record or trailing blank line was found, rewrite the active log
        # cleanly up to the last complete valid record so subsequent appends stay valid JSONL.
        if partial_tail is not None or had_trailing_blank:
            fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{sid}.recover.")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(b"\n".join(valid_raw_lines) + b"\n")
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(tmp, path)
            finally:
                Path(tmp).unlink(missing_ok=True)

        init_ev = events[0]
        rec_repo_root = init_ev.get("repo_root")
        if rec_repo_root and Path(str(rec_repo_root)).resolve() != repo_root:
            raise ReconciliationError(
                f"session repo_root mismatch: recorded={rec_repo_root}, current={repo_root}"
            )
        if expected_config_hash and init_ev.get("config_hash") and init_ev["config_hash"] != expected_config_hash:
            raise ValueError(
                f"config hash mismatch on recovery: recorded={init_ev['config_hash']} != expected={expected_config_hash}"
            )
        if expected_tokenizer_hashes and init_ev.get("tokenizer_hashes"):
            rec_tok = init_ev["tokenizer_hashes"]
            for k, v in expected_tokenizer_hashes.items():
                if k in rec_tok and rec_tok[k] != v:
                    raise ValueError(
                        f"tokenizer hash mismatch on recovery for {k}: recorded={rec_tok[k]} != expected={v}"
                    )

        baseline_rev = str(init_ev.get("baseline_revision") or "")
        cur_head = _git_head(repo_root)
        if baseline_rev and (not cur_head or cur_head != baseline_rev):
            raise ReconciliationError(
                f"repository HEAD changed or unavailable since session start: baseline={baseline_rev}, current={cur_head or 'none'}"
            )

        rec = RecoveredSession(
            session_id=sid,
            repo_name=str(init_ev.get("repo_name", repo_root.name)),
            ticket=str(init_ev.get("ticket", "")),
            requirements=list(init_ev.get("requirements", [])),
            pinned_constraints=list(init_ev.get("pinned_constraints", [])),
            pending_manual_checks=list(init_ev.get("pending_manual_checks", [])),
            required_tests=tuple(init_ev.get("required_tests", ())),
            baseline_revision=baseline_rev,
            baseline_snapshot=dict(init_ev.get("baseline_snapshot", {})),
            config_hash=str(init_ev.get("config_hash", "")),
            tokenizer_hashes=dict(init_ev.get("tokenizer_hashes", {})),
            last_step=last_step,
            next_seq=last_seq + 1,
            last_test="pending after recovery",
            partial_tail=partial_tail,
            partial_tail_path=partial_tail_path,
        )

        pending_intent: Optional[Dict[str, Any]] = None
        for ev in events[1:]:
            etype = ev.get("type")
            if etype == "edit_intent":
                if pending_intent is not None:
                    raise LogCorruptionError("nested edit_intent without matching edit_complete")
                pending_intent = ev
            elif etype == "edit_complete":
                rel = str(ev["path"])
                rec.before.setdefault(rel, str(ev["before_sha256"]))
                rec.after[rel] = str(ev["after_sha256"])
                tag = f"{rel}:L{ev['start_line']}-L{ev['end_line']}"
                if tag not in rec.edited_tags:
                    rec.edited_tags.append(tag)
                pending_intent = None
            elif etype == "edit_aborted":
                pending_intent = None
            elif etype == "constraint_pinned":
                c = str(ev.get("constraint", "")).strip()
                if c and c not in rec.pinned_constraints:
                    rec.pinned_constraints.append(c)
            elif etype == "found_path":
                fp = str(ev.get("path", "")).strip()
                if fp and fp not in rec.found_paths:
                    rec.found_paths.append(fp)

        # Synchronize sequence counters so any subsequent recovery event appends cleanly.
        self._seq_by_session[sid] = last_seq
        self._step_by_session[sid] = last_step

        # Verify previously completed edited files still match recorded `after` hashes.
        pending_path = str(pending_intent["path"]) if pending_intent is not None else None
        for rel, expected_after in rec.after.items():
            if rel == pending_path:
                continue
            target = (repo_root / rel).resolve()
            if not _is_inside(target, repo_root) or not target.is_file():
                raise ReconciliationError(f"edited file missing on recovery: {rel}")
            disk_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            if disk_hash != expected_after:
                raise ReconciliationError(
                    f"external drift on previously edited file `{rel}`: expected={expected_after}, disk={disk_hash}"
                )

        # Reconcile an interrupted edit intent (before -> require fresh read; after -> recover; neither -> stop).
        if pending_intent is not None:
            rel = str(pending_intent["path"])
            target = (repo_root / rel).resolve()
            if not _is_inside(target, repo_root) or not target.is_file():
                raise ReconciliationError(f"pending edit target missing on recovery: {rel}")
            disk_hash = hashlib.sha256(target.read_bytes()).hexdigest()
            before_h = str(pending_intent["before_sha256"])
            exp_after_h = str(pending_intent["expected_after_sha256"])
            if disk_hash == before_h:
                self.record_edit_aborted(
                    sid,
                    step=last_step,
                    path=rel,
                    before_sha256=before_h,
                    reason="uncommitted_on_recovery",
                    recovered=True,
                )
                rec.next_seq = self._seq_by_session[sid] + 1
                rec.intent_recovery_note = (
                    f"Interrupted edit on {rel} did not commit (matches before hash); fresh read required."
                )
            elif disk_hash == exp_after_h:
                rec.before.setdefault(rel, before_h)
                rec.after[rel] = exp_after_h
                tag = f"{rel}:L{pending_intent['start_line']}-L{pending_intent['end_line']}"
                if tag not in rec.edited_tags:
                    rec.edited_tags.append(tag)
                # Active log was already cleanly truncated above if a partial tail existed.
                self.record_edit_complete(
                    sid,
                    step=last_step,
                    path=rel,
                    before_sha256=before_h,
                    after_sha256=exp_after_h,
                    start_line=int(pending_intent["start_line"]),
                    end_line=int(pending_intent["end_line"]),
                    recovered=True,
                )
                rec.next_seq = self._seq_by_session[sid] + 1
                rec.intent_recovery_note = (
                    f"Recovered committed edit on {rel} (matches expected after hash) without re-applying."
                )
            else:
                raise ReconciliationError(
                    f"edit intent conflict on `{rel}`: disk={disk_hash} matches neither "
                    f"before={before_h} nor expected_after={exp_after_h}"
                )

        return rec
