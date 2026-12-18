"""Append-only Task Planner run logs under <platform>/task_log/."""

from __future__ import annotations

import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from ..lerobot.policy_run import platform_root

_LOG_DIR_NAME = "task_log"
_LOCK = threading.Lock()
_SESSIONS: dict[str, Path] = {}


def _task_log_dir() -> Path:
    return platform_root() / _LOG_DIR_NAME


def _ts() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="milliseconds")


def _timestamp_filename() -> str:
    local = datetime.now(timezone.utc).astimezone()
    stamp = local.strftime("%Y%m%d_%H%M%S")
    millis = local.strftime("%f")[:3]
    return f"task_{stamp}_{millis}.log"


def create_session(*, profile: str = "") -> tuple[str, Path]:
    log_dir = _task_log_dir()
    log_dir.mkdir(parents=True, exist_ok=True)
    session_id = secrets.token_hex(8)
    path = log_dir / _timestamp_filename()
    with _LOCK:
        while session_id in _SESSIONS:
            session_id = secrets.token_hex(8)
        _SESSIONS[session_id] = path
    profile_text = str(profile or "").strip()
    header = f"{_ts()} TASK_START"
    if profile_text:
        header += f" profile={profile_text}"
    _append_unlocked(path, header)
    return session_id, path


def append_line(session_id: str, line: str) -> None:
    text = str(line or "").rstrip("\n")
    if not text:
        return
    with _LOCK:
        path = _SESSIONS.get(str(session_id or "").strip())
        if path is None:
            raise KeyError("unknown task run log session")
        _append_unlocked(path, text)


def finish_session(session_id: str, *, outcome: str, detail: str = "") -> Path:
    key = str(session_id or "").strip()
    allowed = {"completed", "failed", "stopped"}
    status = str(outcome or "").strip().lower()
    if status not in allowed:
        raise ValueError(f"outcome must be one of {sorted(allowed)}")
    with _LOCK:
        path = _SESSIONS.pop(key, None)
        if path is None:
            raise KeyError("unknown task run log session")
    line = f"{_ts()} TASK_END outcome={status}"
    detail_text = str(detail or "").strip().replace("\n", " ")
    if detail_text:
        line += f" detail={detail_text}"
    _append_unlocked(path, line)
    return path


def _append_unlocked(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line.rstrip("\n") + "\n")
        handle.flush()