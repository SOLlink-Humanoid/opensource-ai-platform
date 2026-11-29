#!/usr/bin/env python3
"""Backend ↔ policy session, end to end, without a robot.

Drives backend.lerobot.policy_run exactly as the API routes do, but the session
process it launches is lerobot_runtime/deployment/tests/fake_gdk_session.py
(fake GDK, isolated ROS domain, its own work dir and tmux session). The one-shot
launcher is replaced by a recorder, so nothing here can start a real generator
or signal a real controller. Needs the GPU and the robot's Python/ROS install:

    /home/agi/venv-g2/bin/python3 backend/tests/lerobot_session_e2e.py

Exits non-zero if any check fails.
"""
import json
import os
import shlex
import sys
import tempfile
import time
from pathlib import Path

_PLATFORM_ROOT = Path(__file__).resolve().parents[2]
if str(_PLATFORM_ROOT) not in sys.path:
    sys.path.insert(0, str(_PLATFORM_ROOT))

_TMP = Path(tempfile.mkdtemp(prefix="oap_sess_e2e_"))
_STATS_FILE = _TMP / "servo_stats.json"
_RUNTIME = _PLATFORM_ROOT / "lerobot_runtime"

# A custom activation: same environment as production, minus the controller
# pkill lines, plus everything that keeps the fake session to itself.
os.environ["OAP_LEROBOT_ACTIVATE"] = "\n".join(
    [
        "source /home/agi/app/env.sh",
        "source /home/agi/venv-g2/bin/activate",
        "source /opt/ros/kilted/setup.bash",
        f'export PYTHONPATH="{_RUNTIME}/deployment/main:{_RUNTIME}/deployment:${{PYTHONPATH:-}}"',
        "export ROS_DOMAIN_ID=98",
        f"export OAP_PLATFORM_ROOT={shlex.quote(str(_TMP))}",
        f"export FAKE_GDK_STATS_FILE={shlex.quote(str(_STATS_FILE))}",
    ]
)
os.environ["OAP_LEROBOT_STATE_FILE"] = str(_TMP / "live.json")
os.environ.pop("OAP_LEROBOT_SESSION", None)

from backend.lerobot import policy_run as pr

pr.WORK = _TMP
for _name, _file in (
    ("PID_FILE", "run.pid"),
    ("PROCESS_PID_FILE", "process.pid"),
    ("LOG_FILE", "run.log"),
    ("SCRIPT_FILE", "run.sh"),
    ("POLICY_FILE", "current_policy"),
    ("ACTIVE_POLICY_FILE", "active_policy.json"),
    ("SESSION_PID_FILE", "session.pid"),
    ("SESSION_SCRIPT_FILE", "session.sh"),
    ("SESSION_SOCKET", "session.sock"),
    ("SESSION_INFO_FILE", "session.json"),
    ("SESSION_BOOT_POLICY_FILE", "session_boot_policy.json"),
    ("SESSION_PRELOAD_FILE", "session_preload.json"),
):
    setattr(pr, _name, _TMP / _file)
pr.TMUX_SESSION = "oap_lerobot_policy_e2e"
pr.SESSION_TMUX = "oap_lerobot_session_e2e"
pr.SESSION_GENERATOR = "deployment/tests/fake_gdk_session.py"
pr.CONTROLLER_KILL_PATTERNS = ()

_oneshot_launches = []


def _record_oneshot(bwr, token, active_policy, **kwargs):
    _oneshot_launches.append({"policy": token, **kwargs})
    return {"ok": True, "pid": "", "policy": token, "oneshot": True}


pr._start_policy_process = _record_oneshot
pr._stop_policy_process = lambda: {"ok": True, "running": False, "oneshot": True}

# No stream port, no writes to the platform's lerobot_action.log.
QUIET = {"stream_inference_images": False, "lerobot_action_log": {"enabled": False}}

_failures = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{' — ' + detail if detail else ''}", flush=True)
    if not ok:
        _failures.append(name)


def servo_frames() -> int:
    try:
        return int(json.loads(_STATS_FILE.read_text(encoding="utf-8"))["servo_frames"])
    except (OSError, ValueError, KeyError):
        return 0


def frames_during(seconds: float) -> int:
    before = servo_frames()
    time.sleep(seconds)
    return servo_frames() - before


def wait_for(predicate, timeout: float, period: float = 0.25) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(period)
    return bool(predicate())


def timed_run(model: str):
    """Start a policy through the backend; seconds until the first servo frame."""
    before = servo_frames()
    started = time.time()
    result = pr.start_policy(model, runtime_overrides=dict(QUIET))
    accepted = time.time() - started
    moved = wait_for(lambda: servo_frames() > before, timeout=30.0, period=0.02)
    return result, accepted, (time.time() - started) if moved else None


def main() -> int:
    models = [item["id"] for item in pr.list_policies() if item["model_compatible"]]
    if len(models) < 3:
        raise SystemExit(f"need 3 compatible checkpoints, found {len(models)}")
    first, second = models[1], models[2]
    print(f"work={_TMP} checkpoints={len(models)}", flush=True)

    try:
        check("no session before start", pr.session_status()["state"] == "off")
        check("policy_status without a session",
              pr.policy_status() == {"running": False, "pid": None, "policy": ""})

        boot_started = time.time()
        status = pr.start_session([first], preload_all=True)
        check("start_session returns while booting", status["state"] in ("booting", "idle"),
              f"state={status['state']} after {time.time() - boot_started:.2f}s")
        check("start_session again while booting does not relaunch",
              pr.start_session([first])["pid"] == status["pid"])
        ready = wait_for(lambda: pr.session_status()["state"] == "idle", timeout=90.0)
        check("session becomes idle", ready, f"{time.time() - boot_started:.1f}s after start")
        check("idle session is not a running policy", pr.policy_status()["running"] is False)
        check("idle session is reported in policy_status",
              pr.policy_status().get("session", {}).get("state") == "idle")

        preloaded = wait_for(
            lambda: len(pr.session_status().get("cached_models") or []) >= len(models)
            and pr.session_status().get("preload_pending") == 0,
            timeout=180.0,
            period=0.5,
        )
        cached = pr.session_status()
        check("all compatible checkpoints preloaded", preloaded,
              f"{len(cached.get('cached_models') or [])}/{len(models)} "
              f"{time.time() - boot_started:.1f}s after start, errors={cached.get('preload_errors')}")
        check("idle session sent no servo frame so far", servo_frames() == 0,
              f"{servo_frames()} frames")

        result, accepted, first_frame = timed_run(first)
        check("policy runs in the session", result.get("session") is True and first_frame is not None,
              f"API returned in {accepted:.2f}s, first servo frame after {first_frame:.2f}s"
              if first_frame else str(result))
        running = pr.policy_status()
        check("policy_status reports it", running["running"] and running["policy"] == first,
              str({k: running.get(k) for k in ("running", "pid", "policy")}))
        try:
            pr.start_policy(second, runtime_overrides=dict(QUIET))
            check("second start while running is rejected", False)
        except ValueError as exc:
            check("second start while running is rejected", "이미 정책이 실행 중" in str(exc))
        check("rejected start left the session alone",
              pr.policy_status()["running"] and not _oneshot_launches)

        stopped = pr.stop_policy()
        check("stop_policy keeps the session", stopped.get("session") is True
              and pr.session_status()["state"] == "idle")
        check("no servo frame after stop", frames_during(1.5) == 0)
        check("policy_status after stop", pr.policy_status()["running"] is False)

        result, accepted, first_frame = timed_run(second)
        check("another policy starts in the same session",
              result.get("session") is True and first_frame is not None,
              f"API returned in {accepted:.2f}s, first servo frame after {first_frame:.2f}s"
              if first_frame else str(result))
        pid_before = pr.session_status()["pid"]
        pr.stop_policy()
        check("same process served both runs", pr.session_status()["pid"] == pid_before)

        # A policy the session cannot take must end up in the one-shot launcher,
        # with the session gone first.
        template = json.loads(pr.policy_template_path().read_text(encoding="utf-8"))
        template["observation"]["images"][0]["obs_key"] = "head_color_other"
        other_template = _TMP / "other_template.json"
        other_template.write_text(json.dumps(template), encoding="utf-8")
        real_template_path = pr.policy_template_path
        pr.policy_template_path = lambda: other_template
        try:
            result = pr.start_policy(first, runtime_overrides=dict(QUIET))
        finally:
            pr.policy_template_path = real_template_path
        check("unusable session falls back to the one-shot launcher",
              result.get("oneshot") is True and len(_oneshot_launches) == 1
              and bool(result.get("session_fallback")), str(result.get("session_fallback")))
        check("session is gone before the one-shot starts", pr.session_status()["state"] == "off")
        check("no servo frame after fallback teardown", frames_during(1.0) == 0)

        # Session again, then stop it while a policy is executing.
        pr.start_session([first], preload_all=False)
        check("session restarts", wait_for(lambda: pr.session_status()["state"] == "idle", 90.0))
        result, _, first_frame = timed_run(first)
        check("policy runs after restart", first_frame is not None)
        stop_started = time.time()
        pr.stop_session()
        check("stop_session ends a running policy and the process",
              pr.session_status()["state"] == "off" and pr.policy_status()["running"] is False,
              f"{time.time() - stop_started:.1f}s")
        check("no servo frame after stop_session", frames_during(1.0) == 0)
        check("stop_session twice is harmless", pr.stop_session()["stopped"] is False)

        os.environ["OAP_LEROBOT_SESSION"] = "0"
        try:
            pr.start_session([first])
            check("OAP_LEROBOT_SESSION=0 disables the session", False)
        except ValueError:
            check("OAP_LEROBOT_SESSION=0 disables the session", True)
        os.environ.pop("OAP_LEROBOT_SESSION", None)
    finally:
        pr.stop_session()

    print(f"\n{'FAILED: ' + ', '.join(_failures) if _failures else 'ALL CHECKS PASSED'}", flush=True)
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
