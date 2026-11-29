#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""AgiBot G2 policy session: one process, many policies.

The one-shot generator pays for shell activation, Python imports, ROS/GDK
setup and a cold model load on every policy start. A session pays once: the
node, the GDK state/camera polling and the loaded models stay alive, and each
"run" only swaps the policy JSON and the model.

Between policies the adapter is idle (AgibotG2Adapter.set_idle), so this
process sends no servo command unless a policy is executing.

Control is a Unix socket carrying one JSON object per line, one request per
connection:

    {"cmd": "status"}                 (add "keepalive": true to reset the idle timer)
    {"cmd": "run", "policy": "/abs/policy.json", "skip_warmup": false, "timeout": -1}
    {"cmd": "stop"}
    {"cmd": "preload", "models": ["/abs/checkpoint_dir", ...]}
    {"cmd": "shutdown"}

Replies are {"ok": true, ...} or {"ok": false, "code": ..., "error": ...}.
code "busy" means a policy is already running; "unusable" means the session
must be restarted (latched servo fault, or a policy whose layout differs from
the one the ROS/camera interfaces were built for).
"""
import json
import os
import socket
import sys
import threading
import time
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

_MAIN_DIR = Path(__file__).resolve().parent
if str(_MAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_MAIN_DIR))

from general_policy_action_generator import load_and_validate_configs
from general_policy_action_generator_agibot_g2 import AgibotG2PolicyActionGenerator

# Policy JSON keys that may change between runs. Everything else was baked
# into ROS subscriptions and camera polling when the session started.
_PER_RUN_POLICY_KEYS = frozenset(
    {
        "_comment",
        "name",
        "model_path",
        "task_description",
        "runtime",
        "action",
        "hand_key_poses",
        "hand_pose_transition_sec",
        "complete_conditions",
        "duration",
    }
)

MAX_REQUEST_BYTES = 1 << 20


class SessionError(RuntimeError):
    code = "error"


class SessionBusy(SessionError):
    code = "busy"


class SessionUnusable(SessionError):
    code = "unusable"


def _policy_layout(policy: Dict[str, Any]) -> Dict[str, Any]:
    layout = {
        key: value for key, value in policy.items() if key not in _PER_RUN_POLICY_KEYS
    }
    layout["action.order"] = (policy.get("action") or {}).get("order")
    return layout


class AgibotG2PolicySession(AgibotG2PolicyActionGenerator):
    """G2 generator that survives its policies and caches their models."""

    def __init__(
        self,
        robot_config_path,
        policy_config_path,
        max_cached_models: int = 16,
    ):
        # The base constructor starts the model loader and installs the signal
        # handler, so everything they touch has to exist first.
        self.shutdown_requested = threading.Event()
        self._session_lock = threading.RLock()
        self._agent_cache: "OrderedDict[str, Any]" = OrderedDict()
        self._agent_cache_lock = threading.Lock()
        self._cached_model_paths: List[str] = []
        self._max_cached_models = max(1, int(max_cached_models))
        self._preload_queue: deque = deque()
        self._preload_errors: Dict[str, str] = {}
        self._run_timer: Optional[threading.Timer] = None
        self._last_result: Dict[str, Any] = {}
        self._session_started_at = time.time()
        super().__init__(robot_config_path, policy_config_path, async_model_load=True)
        self.robot_io.set_idle(True)
        threading.Thread(
            target=self._preload_worker,
            daemon=True,
            name="policy_session_preload",
        ).start()

    # ------------------------------------------------------------------
    # Model cache
    # ------------------------------------------------------------------

    def _agent_cache_key(self, model_path) -> str:
        return repr((str(Path(model_path).resolve()), self._policy_agent_kwargs()))

    def _build_policy_agent(self, model_path: Path):
        key = self._agent_cache_key(model_path)
        # Held across the load: preload and run never load two models at once.
        with self._agent_cache_lock:
            agent = self._agent_cache.get(key)
            if agent is not None:
                self._agent_cache.move_to_end(key)
                self._apply_agent_backend_flags(agent)
                self.get_logger().info(f"Policy model cache hit: {model_path}")
                return agent
            agent = super()._build_policy_agent(model_path)
            self._agent_cache[key] = agent
            while len(self._agent_cache) > self._max_cached_models:
                evicted_key, _ = self._agent_cache.popitem(last=False)
                self.get_logger().info(f"Policy model cache evicted: {evicted_key[:120]}")
            self._cached_model_paths = [
                str(cached.model_path) for cached in self._agent_cache.values()
            ]
            return agent

    @staticmethod
    def _apply_agent_backend_flags(agent) -> None:
        """PolicyAgent sets these process-wide in its constructor; redo on reuse."""
        if agent.device.type != "cuda":
            return
        import torch

        torch.backends.cudnn.benchmark = agent.cudnn_benchmark
        torch.backends.cuda.matmul.allow_tf32 = agent.allow_tf32
        torch.backends.cudnn.allow_tf32 = agent.allow_tf32

    def request_preload(self, model_dirs: Sequence[str]) -> int:
        queued = 0
        cached = set(self._cached_model_paths)
        for raw in model_dirs:
            path = str(Path(str(raw)).expanduser().resolve())
            if path in cached or path in self._preload_queue:
                continue
            self._preload_queue.append(path)
            queued += 1
        return queued

    def _preload_worker(self) -> None:
        while not self.shutdown_requested.wait(0.2):
            # Never compete with a running policy for the GPU.
            if self.is_executing() or not self._preload_queue:
                continue
            try:
                path = self._preload_queue.popleft()
            except IndexError:
                continue
            try:
                self._build_policy_agent(Path(path))
                self._preload_errors.pop(path, None)
            except Exception as exc:  # noqa: BLE001 - one bad checkpoint must not stop the rest
                self._preload_errors[path] = str(exc)
                self.get_logger().warning(f"Preload failed for {path}: {exc}")

    # ------------------------------------------------------------------
    # Policy lifecycle
    # ------------------------------------------------------------------

    def is_executing(self) -> bool:
        thread = getattr(self, "_inference_thread", None)
        return thread is not None and thread.is_alive()

    def _stop_inference_stream(self) -> None:
        streamer = getattr(self, "_inference_image_stream", None)
        if streamer is None:
            return
        try:
            streamer.stop()
        except Exception:  # noqa: BLE001 - best effort, mirrors stop()
            pass
        self._inference_image_stream = None

    def _switch_policy(self, policy_config_path: str) -> None:
        configs = load_and_validate_configs(self.configs.robot_path, policy_config_path)
        if (
            configs.state_order != self.state_order
            or configs.action_order != self.action_order
            or configs.image_specs != self.image_specs
            or _policy_layout(configs.policy) != _policy_layout(self.policy_config)
        ):
            raise SessionUnusable(
                "policy layout differs from the one this session was started with"
            )

        # A loader still running would publish the previous model after the reset.
        loader = self._model_load_thread
        if loader is not None and loader.is_alive():
            loader.join()

        self._stop_inference_stream()
        self._apply_loaded_configs(configs)
        self._apply_motion_speed_from_policy()
        self._active_complete_conditions = self._parse_complete_conditions_from_policy()
        self._joint_reached_settle_starts = {}
        for component in self._gripper_command_bit:
            self._gripper_command_bit[component] = 0
        with self._state_lock:
            self._stop_requested = False
            self._failed = False
            self._failure_message = ""
            self._current_task_status = "Initializing"
            self._process_done = True

        self.action_policy = None
        self._model_load_error = None
        self._model_load_event.clear()
        self._model_load_thread = threading.Thread(
            target=self._model_load_worker,
            daemon=True,
            name=f"{self.get_name()}_model_loader",
        )
        self._model_load_thread.start()
        if self._stream_inference_images:
            self._start_inference_image_stream()

    def run_policy(
        self,
        policy_config_path: str,
        skip_warmup: bool = False,
        timeout: float = -1.0,
    ) -> None:
        with self._session_lock:
            if self.is_executing():
                raise SessionBusy("a policy is already running")
            fault = self.robot_io.command_fault
            if fault:
                raise SessionUnusable(f"servo fault latched: {fault}")
            self._cancel_run_timer()
            self._switch_policy(policy_config_path)
            self.get_logger().info(
                f"===== session run: {self.policy_config.get('name')} ====="
            )
            self.robot_io.set_idle(False)
            if not self.asyncStart(skip_warmup=bool(skip_warmup)):
                self.robot_io.set_idle(True)
                raise SessionError("generator refused to start")
            if timeout is not None and float(timeout) > 0:
                self._run_timer = threading.Timer(float(timeout), self._on_run_timeout)
                self._run_timer.daemon = True
                self._run_timer.start()

    def _on_run_timeout(self) -> None:
        self.get_logger().warning("Execution timeout; stopping policy")
        self.stop_policy()

    def _cancel_run_timer(self) -> None:
        timer, self._run_timer = self._run_timer, None
        if timer is not None:
            timer.cancel()

    def stop_policy(self) -> bool:
        """Stop the running policy and wait until the session is idle again."""
        with self._session_lock:
            self._cancel_run_timer()
            if not self.is_executing():
                self.robot_io.set_idle(True)
                return False
            self.stop(wait=True)
            return True

    def _execution_loop(self):
        policy_name = self.policy_config.get("name")
        try:
            super()._execution_loop()
        finally:
            self._enter_idle(policy_name)

    def _enter_idle(self, policy_name) -> None:
        # On the failure path the base loop does not join its workers.
        for thread in (
            getattr(self, "_policy_inference_thread", None),
            getattr(self, "_publish_thread", None),
        ):
            if (
                thread is not None
                and thread is not threading.current_thread()
                and thread.is_alive()
            ):
                thread.join(timeout=5.0)
        self.robot_io.set_idle(True)
        with self._state_lock:
            status = str(self._current_task_status or "").lower()
            message = self._failure_message
        self._last_result = {
            "policy": policy_name,
            "status": status,
            "message": message,
            "ended_at": time.time(),
        }
        self.get_logger().info(
            f"Session idle: policy {policy_name!r} {status}; servo loop silenced"
        )

    def _signal_handler(self, sig, frame):
        self.get_logger().info(f"Signal {sig} received, shutting session down")
        self.shutdown_requested.set()
        self.stop(wait=False)

    def session_status(self) -> Dict[str, Any]:
        executing = self.is_executing()
        status: Dict[str, Any] = {
            "pid": os.getpid(),
            "state": "running" if executing else "idle",
            "task_status": self.getTaskStatus() if executing else "",
            "policy": self.policy_config.get("name") if executing else "",
            "cached_models": [Path(path).name for path in self._cached_model_paths],
            "preload_pending": len(self._preload_queue),
            "preload_errors": dict(self._preload_errors),
            "fault": self.robot_io.command_fault,
            "missing_observations": self._missing_observations(),
            "last_result": dict(self._last_result),
            "uptime_s": round(time.time() - self._session_started_at, 1),
        }
        if executing:
            status["inference"] = self.getInferenceInfo()
        return status


class SessionControlServer:
    """Line-delimited JSON over a Unix socket; one request per connection."""

    def __init__(self, session: AgibotG2PolicySession, socket_path: str):
        self._session = session
        self._path = Path(socket_path)
        self._sock: Optional[socket.socket] = None
        self._closed = threading.Event()
        self._last_activity = time.monotonic()

    def start(self) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._path.unlink(missing_ok=True)
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.bind(str(self._path))
        os.chmod(self._path, 0o600)
        sock.listen(8)
        sock.settimeout(0.5)
        self._sock = sock
        threading.Thread(
            target=self._accept_loop,
            daemon=True,
            name="policy_session_control",
        ).start()

    def close(self) -> None:
        self._closed.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
        self._path.unlink(missing_ok=True)

    def touch(self) -> None:
        self._last_activity = time.monotonic()

    def idle_seconds(self) -> float:
        return time.monotonic() - self._last_activity

    def _accept_loop(self) -> None:
        while not self._closed.is_set():
            sock = self._sock
            if sock is None:
                return
            try:
                conn, _ = sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(
                target=self._handle_connection,
                args=(conn,),
                daemon=True,
                name="policy_session_request",
            ).start()

    def _handle_connection(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(10.0)
            buffer = b""
            while b"\n" not in buffer and len(buffer) < MAX_REQUEST_BYTES:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buffer += chunk
            try:
                request = json.loads(buffer.split(b"\n", 1)[0].decode("utf-8"))
                if not isinstance(request, dict):
                    raise ValueError("request must be a JSON object")
            except (ValueError, UnicodeDecodeError) as exc:
                reply = {"ok": False, "code": "error", "error": f"bad request: {exc}"}
            else:
                reply = self._dispatch(request)
            conn.settimeout(None)
            conn.sendall(json.dumps(reply, ensure_ascii=False).encode("utf-8") + b"\n")
        except OSError:
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch(self, request: Dict[str, Any]) -> Dict[str, Any]:
        session = self._session
        command = str(request.get("cmd") or "")
        # A plain status poll must not keep an abandoned session alive.
        if command != "status" or request.get("keepalive"):
            self.touch()
        try:
            if command == "status":
                return {"ok": True, "status": session.session_status()}
            if command == "run":
                policy = str(request.get("policy") or "").strip()
                if not policy:
                    raise SessionError("run needs a policy path")
                session.run_policy(
                    policy,
                    skip_warmup=bool(request.get("skip_warmup", False)),
                    timeout=float(request.get("timeout", -1.0) or -1.0),
                )
                return {"ok": True, "status": session.session_status()}
            if command == "stop":
                stopped = session.stop_policy()
                return {"ok": True, "stopped": stopped, "status": session.session_status()}
            if command == "preload":
                models = request.get("models") or []
                if not isinstance(models, list):
                    raise SessionError("preload needs a list of checkpoint directories")
                queued = session.request_preload(models)
                return {"ok": True, "queued": queued, "status": session.session_status()}
            if command == "shutdown":
                session.shutdown_requested.set()
                return {"ok": True}
            raise SessionError(f"unknown command: {command!r}")
        except SessionError as exc:
            return {"ok": False, "code": exc.code, "error": str(exc)}
        except Exception as exc:  # noqa: BLE001 - report every failure to the caller
            return {"ok": False, "code": "error", "error": f"{type(exc).__name__}: {exc}"}


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="AgiBot G2 policy session - keeps ROS/GDK and models warm between policies",
    )
    parser.add_argument("--robot", required=True, help="Robot JSON config")
    parser.add_argument(
        "--policy", required=True,
        help="Policy JSON used to build the interfaces; its model is loaded first",
    )
    parser.add_argument("--control-socket", required=True, help="Unix socket path")
    parser.add_argument(
        "--idle-timeout", type=float, default=300.0,
        help="Exit after this many seconds with no policy running and no request. <=0 = never",
    )
    parser.add_argument("--max-models", type=int, default=16)
    parser.add_argument(
        "--preload-file",
        help="JSON list of checkpoint directories to load in the background, in order",
    )
    args = parser.parse_args()

    import rclpy
    from rclpy.executors import MultiThreadedExecutor

    rclpy.init()
    session = None
    executor = None
    server = None
    try:
        session = AgibotG2PolicySession(
            args.robot,
            args.policy,
            max_cached_models=args.max_models,
        )
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(session)
        threading.Thread(target=executor.spin, daemon=True).start()

        if args.preload_file:
            try:
                models = json.loads(Path(args.preload_file).read_text(encoding="utf-8"))
                session.request_preload([str(model) for model in models])
            except (OSError, ValueError, TypeError) as exc:
                session.get_logger().warning(f"Ignoring preload file: {exc}")

        server = SessionControlServer(session, args.control_socket)
        server.start()
        session.get_logger().info(
            f"Policy session ready: socket={args.control_socket} "
            f"idle_timeout={args.idle_timeout:g}s"
        )
        while not session.shutdown_requested.wait(0.5):
            if session.is_executing():
                server.touch()
            elif args.idle_timeout > 0 and server.idle_seconds() > args.idle_timeout:
                session.get_logger().info(
                    f"No request for {args.idle_timeout:g}s; session exiting"
                )
                break
        return 0
    except KeyboardInterrupt:
        print("\nInterrupted by user")
        return 1
    finally:
        if server is not None:
            server.close()
        if session is not None:
            session.shutdown_requested.set()
            session.stop_policy()
        if executor is not None:
            executor.shutdown(timeout_sec=1.0)
        if session is not None:
            session.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
