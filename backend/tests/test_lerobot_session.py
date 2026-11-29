"""policy_run session routing, against a stand-in control socket (no ROS, no GPU).

The real process is covered by backend/tests/lerobot_session_e2e.py.
"""
import json
import os
import socket
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backend.lerobot import policy_run as pr


class FakeSession:
    """Answers the session protocol from a script of canned replies."""

    def __init__(self, path: Path):
        self.requests = []
        self.state = "idle"
        self.run_reply = {"ok": True, "status": {"pid": 4242, "state": "running"}}
        self.stop_reply = {"ok": True, "stopped": True}
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(path))
        self._sock.listen(8)
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            with conn:
                request = json.loads(conn.makefile("rb").readline())
                self.requests.append(request)
                reply = self._reply(request)
                if reply is not None:
                    conn.sendall(json.dumps(reply).encode("utf-8") + b"\n")

    def _reply(self, request):
        command = request["cmd"]
        if command == "status":
            return {
                "ok": True,
                "status": {
                    "pid": 4242,
                    "state": self.state,
                    "policy": "box_a" if self.state == "running" else "",
                    "cached_models": ["box_a", "box_b"],
                    "preload_pending": 0,
                },
            }
        if command == "run":
            if self.run_reply and self.run_reply.get("ok"):
                self.state = "running"
            return self.run_reply
        if command == "stop":
            if self.stop_reply and self.stop_reply.get("ok"):
                self.state = "idle"
            return self.stop_reply
        return {"ok": True}

    def commands(self):
        return [request["cmd"] for request in self.requests]

    def close(self):
        self._sock.close()


@pytest.fixture
def harness(tmp_path, monkeypatch):
    """policy_run pointed at a temp work dir, with every process launcher recorded."""
    for name, file_name in (
        ("LOG_FILE", "run.log"),
        ("POLICY_FILE", "current_policy"),
        ("ACTIVE_POLICY_FILE", "active_policy.json"),
        ("SESSION_PID_FILE", "session.pid"),
        ("SESSION_SOCKET", "session.sock"),
        ("SESSION_INFO_FILE", "session.json"),
    ):
        monkeypatch.setattr(pr, name, tmp_path / file_name)
    monkeypatch.delenv("OAP_LEROBOT_SESSION", raising=False)
    calls = {"oneshot": [], "oneshot_stop": 0, "kill_session": 0, "stop_session": 0, "controllers": 0}

    def start_process(bwr, token, active_policy, **kwargs):
        calls["oneshot"].append(token)
        return {"ok": True, "policy": token}

    def stop_process():
        calls["oneshot_stop"] += 1
        return {"ok": True, "running": False}

    def kill_session(pid=None):
        calls["kill_session"] += 1
        pr.SESSION_PID_FILE.unlink(missing_ok=True)

    def stop_session():
        calls["stop_session"] += 1
        pr.SESSION_PID_FILE.unlink(missing_ok=True)
        return {"ok": True, "state": "off", "stopped": True}

    monkeypatch.setattr(pr, "_start_policy_process", start_process)
    monkeypatch.setattr(pr, "_stop_policy_process", stop_process)
    monkeypatch.setattr(pr, "_kill_session", kill_session)
    monkeypatch.setattr(pr, "stop_session", stop_session)
    monkeypatch.setattr(
        pr, "_kill_other_controllers", lambda: calls.__setitem__("controllers", calls["controllers"] + 1)
    )
    monkeypatch.setattr(pr, "_process_policy_status", lambda: {"running": False, "pid": None, "policy": ""})
    monkeypatch.setattr(pr, "ensure_model", lambda bwr, token: token)
    monkeypatch.setattr(pr, "write_active_policy", lambda token, **kwargs: pr.ACTIVE_POLICY_FILE)
    monkeypatch.setattr(pr, "deployment_config", lambda: {})
    return calls


@pytest.fixture
def session(harness, monkeypatch):
    """A live session: this test process stands in for the session pid."""
    pr.SESSION_PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    monkeypatch.setattr(pr, "SESSION_GENERATOR", "pytest")  # matches our own cmdline
    pr._write_session_info({"started_at": 0.0, "ready": True})
    fake = FakeSession(pr.SESSION_SOCKET)
    yield fake
    fake.close()


def test_without_session_everything_is_one_shot(harness):
    assert pr.session_status()["state"] == "off"
    assert pr.policy_status() == {"running": False, "pid": None, "policy": ""}
    assert pr.start_policy("box_a") == {"ok": True, "policy": "box_a"}
    assert harness["oneshot"] == ["box_a"]
    assert harness["stop_session"] == 0
    pr.stop_policy()
    assert harness["oneshot_stop"] == 1


def test_idle_session_is_not_a_running_policy(session):
    status = pr.policy_status()
    assert status["running"] is False
    assert status["session"]["state"] == "idle"
    assert status["session"]["cached_models"] == ["box_a", "box_b"]


def test_only_keepalive_polls_reset_the_idle_timer(session):
    pr.policy_status()
    pr.session_status(keepalive=True)
    assert [request.get("keepalive") for request in session.requests] == [False, True]


def test_start_runs_in_the_session(harness, session):
    result = pr.start_policy("box_a", skip_warmup=True, timeout=12.0)
    assert result["session"] is True
    assert harness["oneshot"] == []
    assert harness["controllers"] == 1
    run = next(request for request in session.requests if request["cmd"] == "run")
    assert run == {
        "cmd": "run",
        "policy": str(pr.ACTIVE_POLICY_FILE),
        "skip_warmup": True,
        "timeout": 12.0,
    }
    status = pr.policy_status()
    assert status["running"] is True and status["policy"] == "box_a"
    with pytest.raises(ValueError, match="이미 정책이 실행 중"):
        pr.start_policy("box_b")
    assert session.commands().count("run") == 1


def test_busy_session_is_an_error_not_a_fallback(harness, session):
    session.run_reply = {"ok": False, "code": "busy", "error": "a policy is already running"}
    with pytest.raises(ValueError, match="이미 정책이 실행 중"):
        pr.start_policy("box_a")
    assert harness["oneshot"] == [] and harness["stop_session"] == 0


@pytest.mark.parametrize(
    "run_reply",
    [
        {"ok": False, "code": "unusable", "error": "servo fault latched"},
        None,  # the session drops the connection without answering
    ],
)
def test_session_that_cannot_run_is_replaced_by_one_shot(harness, session, monkeypatch, run_reply):
    monkeypatch.setattr(pr, "SESSION_RUN_REQUEST_TIMEOUT_SECONDS", 0.5)
    session.run_reply = run_reply
    result = pr.start_policy("box_a")
    # The session must be gone before the one-shot generator exists.
    assert harness["stop_session"] == 1
    assert harness["oneshot"] == ["box_a"]
    assert result["session_fallback"]


def test_stop_keeps_a_healthy_session(harness, session):
    pr.start_policy("box_a")
    result = pr.stop_policy()
    assert result["session"] is True and result["running"] is False
    assert harness["kill_session"] == 0 and harness["oneshot_stop"] == 0
    assert pr.session_status()["state"] == "idle"


def test_unconfirmed_stop_kills_the_session(harness, session, monkeypatch):
    monkeypatch.setattr(pr, "SESSION_STOP_REQUEST_TIMEOUT_SECONDS", 0.5)
    pr.start_policy("box_a")
    session.stop_reply = None
    pr.stop_policy()
    assert harness["kill_session"] == 1
    assert harness["oneshot_stop"] == 1


def test_session_script_starts_no_controller_kill(monkeypatch):
    monkeypatch.delenv("OAP_LEROBOT_ACTIVATE", raising=False)
    config = pr.deployment_config()
    session_script = pr.build_session_script(config)
    one_shot_script = pr.build_run_script(config, "/tmp/policy.json")
    assert "pkill" not in session_script
    assert "policy_session_agibot_g2.py" in session_script
    # The one-shot script is unchanged: it still clears other controllers itself.
    assert "pkill -f 'agibot_g2.*teleop' || true" in one_shot_script
    assert "pkill -f g2_bridge || true" in one_shot_script
