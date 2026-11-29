#!/usr/bin/env python3
"""End-to-end check of the policy session without a robot.

Real rclpy node (isolated ROS domain), real ACT checkpoints on the GPU, fake
GDK. Needs the robot's Python environment, so run it by hand:

    source /home/agi/app/env.sh && source /home/agi/venv-g2/bin/activate \
      && source /opt/ros/kilted/setup.bash \
      && python3 lerobot_runtime/deployment/tests/session_smoke_test.py

Exits non-zero if any check fails.
"""
import json
import os
import socket
import sys
import tempfile
import threading
import time
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent
_DEPLOYMENT_DIR = _TESTS_DIR.parent
_RUNTIME_DIR = _DEPLOYMENT_DIR.parent
_PLATFORM_ROOT = _RUNTIME_DIR.parent
_TMP = Path(tempfile.mkdtemp(prefix="oap_session_smoke_"))

# Keep every side effect away from the live platform and the robot.
os.environ["ROS_DOMAIN_ID"] = os.environ.get("OAP_SMOKE_ROS_DOMAIN_ID", "97")
os.environ["OAP_LEROBOT_STATE_FILE"] = str(_TMP / "live.json")
os.environ["OAP_PLATFORM_ROOT"] = str(_TMP)

for _path in (_TESTS_DIR, _DEPLOYMENT_DIR / "main", _DEPLOYMENT_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import fake_agibot_gdk as fake

sys.modules["agibot_gdk"] = fake

ROBOT_CONFIG = _DEPLOYMENT_DIR / "configs" / "robot" / "agibot_g2_opensource_ai.json"
POLICY_TEMPLATE = _RUNTIME_DIR / "agibot_g2_act.json"
MODELS_ROOT = Path(
    os.environ.get("OAP_SMOKE_MODELS_DIR") or _PLATFORM_ROOT / "models" / "LeRobot"
)

_failures = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}{' — ' + detail if detail else ''}", flush=True)
    if not ok:
        _failures.append(name)


def checkpoints(count: int):
    found = [
        path
        for path in sorted(MODELS_ROOT.iterdir())
        if (path / "config.json").is_file() and (path / "model.safetensors").is_file()
    ]
    if len(found) < count:
        raise SystemExit(f"need {count} checkpoints under {MODELS_ROOT}, found {len(found)}")
    return found[:count]


def write_policy(model_dir: Path, tag: str = "", mutate=None) -> Path:
    policy = json.loads(POLICY_TEMPLATE.read_text(encoding="utf-8"))
    policy["name"] = model_dir.name
    policy["model_path"] = str(model_dir)
    runtime = policy.setdefault("runtime", {})
    runtime["stream_inference_images"] = False
    runtime["lerobot_action_log"] = {"enabled": True, "path": str(_TMP / "action.log")}
    if mutate is not None:
        mutate(policy)
    path = _TMP / f"policy_{model_dir.name}{tag}.json"
    path.write_text(json.dumps(policy), encoding="utf-8")
    return path


def request(sock_path: Path, payload: dict, timeout: float = 30.0) -> dict:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        conn.settimeout(timeout)
        conn.connect(str(sock_path))
        conn.sendall(json.dumps(payload).encode("utf-8") + b"\n")
        buffer = b""
        while b"\n" not in buffer:
            chunk = conn.recv(65536)
            if not chunk:
                break
            buffer += chunk
    return json.loads(buffer.decode("utf-8"))


def wait_for(predicate, timeout: float, period: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(period)
    return bool(predicate())


def frames_after(seconds: float) -> int:
    """Servo frames sent during the next `seconds`."""
    before = fake.servo_frames()
    time.sleep(seconds)
    return fake.servo_frames() - before


def run_and_time_first_frame(sock_path: Path, policy_path: Path, **extra):
    before = fake.servo_frames()
    started = time.monotonic()
    reply = request(sock_path, {"cmd": "run", "policy": str(policy_path), **extra})
    accepted = time.monotonic() - started
    moved = wait_for(lambda: fake.servo_frames() > before, timeout=20.0)
    return reply, accepted, (time.monotonic() - started) if moved else None


def main() -> int:
    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    from general_policy_action_generator_agibot_g2 import AgibotG2PolicyActionGenerator
    from policy_session_agibot_g2 import AgibotG2PolicySession, SessionControlServer

    model_a, model_b, model_c = checkpoints(3)
    policy_a = write_policy(model_a)
    policy_b = write_policy(model_b)
    policy_c = write_policy(model_c)
    sock_path = _TMP / "session.sock"
    print(f"tmp={_TMP} models={[m.name for m in (model_a, model_b, model_c)]}", flush=True)

    rclpy.init()

    # --- One-shot generator still works after the refactor ----------------
    oneshot = AgibotG2PolicyActionGenerator(
        str(ROBOT_CONFIG), str(policy_a), async_model_load=True
    )
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(oneshot)
    threading.Thread(target=executor.spin, daemon=True).start()
    oneshot.start(timeout=20.0)  # a cold checkpoint load alone takes ~7 s
    check("one-shot generator publishes servo frames", fake.servo_frames() > 0,
          f"{fake.servo_frames()} frames")
    executor.shutdown(timeout_sec=1.0)
    oneshot.destroy_node()
    check("one-shot generator is silent after destroy", frames_after(0.5) == 0)

    # --- Session -----------------------------------------------------------
    boot_started = time.monotonic()
    session = AgibotG2PolicySession(str(ROBOT_CONFIG), str(policy_a))
    executor = MultiThreadedExecutor(num_threads=3)
    executor.add_node(session)
    threading.Thread(target=executor.spin, daemon=True).start()
    server = SessionControlServer(session, str(sock_path))
    server.start()
    print(f"session constructed in {time.monotonic() - boot_started:.2f}s", flush=True)

    try:
        check("session boots idle", request(sock_path, {"cmd": "status"})["status"]["state"] == "idle")
        check("idle session sends no servo frame", frames_after(1.5) == 0)

        reply = request(sock_path, {"cmd": "preload", "models": [str(model_a), str(model_b)]})
        check("preload accepted", reply.get("ok") is True, str(reply.get("queued")))
        loaded = wait_for(
            lambda: {model_a.name, model_b.name}
            <= set(request(sock_path, {"cmd": "status"})["status"]["cached_models"]),
            timeout=60.0,
            period=0.2,
        )
        check("preloaded models are cached", loaded)
        check("preload sends no servo frame", frames_after(0.5) == 0)

        reply, accepted, first = run_and_time_first_frame(sock_path, policy_a)
        check("run (cached model) accepted", reply.get("ok") is True, str(reply.get("error")))
        check("run reaches the robot", first is not None,
              f"accepted in {accepted:.2f}s, first servo frame after {first:.2f}s" if first else "")
        check("status reports running policy",
              request(sock_path, {"cmd": "status"})["status"]["policy"] == model_a.name)
        check("policy keeps commanding", frames_after(1.0) > 0)
        busy = request(sock_path, {"cmd": "run", "policy": str(policy_b)})
        check("second run while running is refused as busy", busy.get("code") == "busy")

        stop_started = time.monotonic()
        reply = request(sock_path, {"cmd": "stop"})
        check("stop accepted", reply.get("ok") is True and reply.get("stopped") is True,
              f"{time.monotonic() - stop_started:.2f}s")
        check("no servo frame after stop returns", frames_after(1.5) == 0)
        check("session idle after stop", reply["status"]["state"] == "idle")

        reply, accepted, first = run_and_time_first_frame(sock_path, policy_b)
        check("switch to another cached model", reply.get("ok") is True and first is not None,
              f"accepted in {accepted:.2f}s, first servo frame after {first:.2f}s" if first else str(reply))
        check("status reports the new policy",
              request(sock_path, {"cmd": "status"})["status"]["policy"] == model_b.name)
        request(sock_path, {"cmd": "stop"})
        check("no servo frame after second stop", frames_after(1.0) == 0)

        reply, accepted, first = run_and_time_first_frame(sock_path, policy_c)
        check("run with a model that was not preloaded", reply.get("ok") is True and first is not None,
              f"accepted in {accepted:.2f}s, first servo frame after {first:.2f}s" if first else str(reply))
        request(sock_path, {"cmd": "stop"})
        check("stop when already idle is harmless",
              request(sock_path, {"cmd": "stop"}).get("stopped") is False)

        reply, _, first = run_and_time_first_frame(sock_path, policy_a, timeout=2.0)
        check("run with timeout starts", reply.get("ok") is True and first is not None)
        ended = wait_for(
            lambda: request(sock_path, {"cmd": "status"})["status"]["state"] == "idle",
            timeout=10.0,
            period=0.1,
        )
        check("timeout stops the policy", ended)
        check("no servo frame after timeout stop", frames_after(1.0) == 0)

        def rename_camera(policy):
            policy["observation"]["images"][0]["obs_key"] = "head_color_other"

        mismatch = write_policy(model_a, tag="_mismatch", mutate=rename_camera)
        reply = request(sock_path, {"cmd": "run", "policy": str(mismatch)})
        check("different layout is refused as unusable", reply.get("code") == "unusable", str(reply))
        check("refused run sends no servo frame", frames_after(0.5) == 0)

        reply, _, first = run_and_time_first_frame(sock_path, policy_a)
        check("session still runs after a refused policy", reply.get("ok") is True and first is not None)
        fake.fail_servo["code"] = 7
        fake.fail_servo["count"] = 2
        faulted = wait_for(
            lambda: request(sock_path, {"cmd": "status"})["status"]["fault"] is not None,
            timeout=10.0,
            period=0.1,
        )
        check("servo fault is latched and reported", faulted)
        ended = wait_for(
            lambda: request(sock_path, {"cmd": "status"})["status"]["state"] == "idle",
            timeout=10.0,
            period=0.1,
        )
        check("faulted policy ends", ended)
        check("no servo frame after fault", frames_after(1.0) == 0)
        reply = request(sock_path, {"cmd": "run", "policy": str(policy_a)})
        check("faulted session refuses further runs as unusable", reply.get("code") == "unusable")

        reply = request(sock_path, {"cmd": "shutdown"})
        check("shutdown accepted", reply.get("ok") is True and session.shutdown_requested.is_set())
    finally:
        server.close()
        session.shutdown_requested.set()
        session.stop_policy()
        executor.shutdown(timeout_sec=1.0)
        session.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

    check("nothing commands the robot after teardown", frames_after(0.5) == 0)
    print(f"\n{'FAILED: ' + ', '.join(_failures) if _failures else 'ALL CHECKS PASSED'}", flush=True)
    return 1 if _failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
