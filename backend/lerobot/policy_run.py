"""Onboard LeRobot ACT: shared policy template + checkpoints under models/LeRobot."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from . import hand_pose_map

WORK = Path("/tmp/oap_lerobot_policy")
PID_FILE = WORK / "run.pid"
PROCESS_PID_FILE = WORK / "process.pid"
LOG_FILE = WORK / "run.log"
SCRIPT_FILE = WORK / "run.sh"
POLICY_FILE = WORK / "current_policy"
ACTIVE_POLICY_FILE = WORK / "active_policy.json"
TMUX_SESSION = "oap_lerobot_policy"
SYSTEMD_UNIT = "oap-lerobot-policy.service"

REMOTE_PID_FILE_WAIT_ITER = 200
POLICY_STARTUP_ALIVE_SECONDS = 30.0
POLICY_STARTUP_POLL_SECONDS = 0.5
POLICY_STARTUP_FAILURE_LOG_LINES = 500
LOG_FLUSH_BEFORE_TAIL_SECONDS = 1.0

_PLATFORM_ROOT = Path(__file__).resolve().parents[2]
LEROBOT_ACTION_LOG_FILE = _PLATFORM_ROOT / "lerobot_action.log"
_DEFAULT_LEROBOT_RUNTIME = _PLATFORM_ROOT / "lerobot_runtime"
_DEFAULT_MODELS_ROOT = _PLATFORM_ROOT / "models" / "LeRobot"
_DEFAULT_POLICY_TEMPLATE = "agibot_g2_act.json"
_DEFAULT_ROBOT_CONFIG = "deployment/configs/robot/agibot_g2_opensource_ai.json"
_DEFAULT_GENERATOR = "deployment/main/general_policy_action_generator_agibot_g2.py"

# Policy session: one long-lived process that keeps ROS/GDK, the camera polling
# and the loaded models warm, so a policy start does not pay for them again.
# It sends no servo command while no policy is executing.
SESSION_PID_FILE = WORK / "session.pid"
SESSION_SCRIPT_FILE = WORK / "session.sh"
SESSION_SOCKET = WORK / "session.sock"
SESSION_INFO_FILE = WORK / "session.json"
SESSION_BOOT_POLICY_FILE = WORK / "session_boot_policy.json"
SESSION_PRELOAD_FILE = WORK / "session_preload.json"
SESSION_TMUX = "oap_lerobot_session"
SESSION_GENERATOR = "deployment/main/policy_session_agibot_g2.py"
SESSION_BOOT_TIMEOUT_SECONDS = 90.0
SESSION_IDLE_TIMEOUT_SECONDS = 300.0
SESSION_MAX_MODELS = 16
SESSION_RUN_REQUEST_TIMEOUT_SECONDS = 30.0
SESSION_STOP_REQUEST_TIMEOUT_SECONDS = 20.0
SESSION_EXIT_WAIT_SECONDS = 12.0

# Other arm controllers that must not run next to a policy.
CONTROLLER_KILL_PATTERNS = ("agibot_g2.*teleop", "g2_bridge")

_SESSION_LOCK = threading.RLock()

_LEGACY_BWR_ROOT = "/home/agi/bwr-lerobot"
_LEGACY_POLICY_DIR = "bwr/deployment/workflow/action/policy_action/opensource-ai"


def platform_root() -> Path:
    raw = (
        os.environ.get("OAP_PLATFORM_ROOT")
        or os.environ.get("OAP_VLA_ROOT")
        or ""
    ).strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return _PLATFORM_ROOT


def lerobot_runtime_root() -> Path:
    raw = (
        os.environ.get("OAP_LEROBOT_ROOT")
        or os.environ.get("OAP_BWR_ROOT")
        or ""
    ).strip()
    if raw:
        return Path(raw).expanduser().resolve()
    env_rel = os.environ.get("OAP_LEROBOT_RUNTIME", "").strip()
    if env_rel:
        path = Path(env_rel).expanduser()
        if not path.is_absolute():
            path = platform_root() / path
        return path.resolve()
    return _DEFAULT_LEROBOT_RUNTIME


def models_root() -> Path:
    raw = (
        os.environ.get("OAP_LEROBOT_MODELS_DIR")
        or os.environ.get("OAP_LEROBOT_MODELS_ROOT")
        or ""
    ).strip()
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = platform_root() / path
        return path.resolve()
    return _DEFAULT_MODELS_ROOT


def policy_template_relative() -> str:
    return (
        os.environ.get("OAP_LEROBOT_POLICY_TEMPLATE")
        or _DEFAULT_POLICY_TEMPLATE
    ).strip().lstrip("/")


def policy_template_path() -> Path:
    return lerobot_runtime_root() / policy_template_relative()


def _default_activate(runtime_root: Path, *, kill_controllers: bool = True) -> str:
    lr = shlex.quote(str(runtime_root))
    py_path = (
        f"{lr}/deployment/main:"
        f"{lr}/deployment"
    )
    lines = [
        "source /home/agi/app/env.sh",
        "source /home/agi/venv-g2/bin/activate",
        "source /opt/ros/kilted/setup.bash",
        f'export PYTHONPATH="{py_path}:${{PYTHONPATH:-}}"',
    ]
    if kill_controllers:
        lines.extend(
            f"pkill -f {shlex.quote(pattern)} || true"
            for pattern in CONTROLLER_KILL_PATTERNS
        )
    return "\n".join(lines)


def _custom_activate() -> str:
    return os.environ.get("OAP_LEROBOT_ACTIVATE", "").strip()


def deployment_config() -> dict[str, str]:
    runtime = lerobot_runtime_root()
    cfg: dict[str, str] = {
        "root": str(runtime),
        "platform_root": str(platform_root()),
        "models_dir": str(models_root()),
        "policy_template": policy_template_relative(),
        "robot_config": (
            os.environ.get("OAP_LEROBOT_ROBOT_CONFIG")
            or os.environ.get("OAP_BWR_ROBOT_CONFIG")
            or _DEFAULT_ROBOT_CONFIG
        ).strip(),
        "generator": _DEFAULT_GENERATOR,
        "activate": _custom_activate() or _default_activate(runtime),
    }
    return cfg


_MODEL_LABEL_RE = re.compile(r"^run_simple_(.+)_\d{8}$", re.IGNORECASE)


def model_display_name(folder_name: str) -> str:
    match = _MODEL_LABEL_RE.match(folder_name)
    if match:
        return match.group(1).replace("_", " ")
    return folder_name.replace("_", " ")


def task_description_for_model(folder_name: str) -> str:
    label = model_display_name(folder_name)
    return f"pick and place into the {label}"


def is_lerobot_checkpoint(path: Path) -> bool:
    if not path.is_dir():
        return False
    name = path.name
    if name.startswith(".") or name == "README.txt":
        return False
    return (path / "config.json").is_file() and (path / "model.safetensors").is_file()


def load_policy_template() -> dict[str, Any]:
    path = policy_template_path()
    if not path.is_file():
        raise ValueError(f"공통 정책 JSON이 없습니다: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"공통 정책 JSON을 읽지 못했습니다: {path}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"공통 정책 JSON 루트가 객체가 아닙니다: {path}")
    from shared.action_layout import apply_to_lerobot_policy

    return apply_to_lerobot_policy(data)


def _normalize_shape(raw: Any) -> list[int] | None:
    if not isinstance(raw, (list, tuple)):
        return None
    out: list[int] = []
    for item in raw:
        try:
            out.append(int(item))
        except (TypeError, ValueError):
            return None
    return out


def _feature_shape(features: dict[str, Any], key: str) -> list[int] | None:
    entry = features.get(key)
    if not isinstance(entry, dict):
        return None
    return _normalize_shape(entry.get("shape"))


def model_contract_from_template() -> dict[str, Any]:
    contract = load_policy_template().get("oap_model_contract")
    if isinstance(contract, dict):
        return contract
    return {}


def validate_checkpoint_against_contract(
    model_dir: Path,
) -> tuple[bool, str | None]:
    """Compare checkpoint config.json with agibot_g2_act.json oap_model_contract."""
    cfg_path = model_dir / "config.json"
    try:
        model_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, f"config.json 읽기 실패: {exc}"

    contract = model_contract_from_template()
    expected = contract.get("input_features")
    if not isinstance(expected, dict) or not expected:
        return True, None

    input_feats = model_cfg.get("input_features") or {}
    output_feats = model_cfg.get("output_features") or {}
    mismatches: list[str] = []
    for feat_key, exp_raw in expected.items():
        exp_shape = _normalize_shape(exp_raw)
        if exp_shape is None:
            continue
        if feat_key == "action":
            got = _feature_shape(output_feats, "action")
        else:
            got = _feature_shape(input_feats, feat_key)
        if got != exp_shape:
            got_txt = got if got is not None else "없음"
            mismatches.append(f"{feat_key}: 기대 {exp_shape}, 체크포인트 {got_txt}")

    if mismatches:
        summary = contract.get("state_order_summary") or "oap_model_contract"
        return False, f"{summary} — " + "; ".join(mismatches)
    return True, None


def run_defaults() -> dict[str, Any]:
    """Default runtime/action fields from agibot_g2_act.json (UI + run overrides)."""
    template = load_policy_template()
    runtime = dict(template.get("runtime") or {})
    action = template.get("action") or {}
    gripper = action.get("gripper_threshold", 0.5)
    arm_pp = dict((runtime.get("arm_action_postprocess") or {}))
    motion_speed = float(runtime.get("motion_speed", 0.012))
    return {
        "runtime": {
            "publish_hz": float(runtime.get("publish_hz", 2.5)),
            "inference_hz": float(runtime.get("inference_hz", 0.5)),
            "max_publish_hz": float(runtime.get("max_publish_hz", 2.5)),
            "warming_up_time": float(runtime.get("warming_up_time", 0.3)),
            "min_run_time_before_complete": float(
                runtime.get("min_run_time_before_complete", 160.0)
            ),
            "max_image_age_s": float(runtime.get("max_image_age_s", 1.0)),
            "reinfer_threshold": int(runtime.get("reinfer_threshold", -1)),
            "action_chunk_execute_steps": runtime.get("action_chunk_execute_steps"),
            "clear_action_queue_on_reinfer": bool(
                runtime.get("clear_action_queue_on_reinfer", False)
            ),
            "motion_speed": motion_speed,
            "publish_consume": dict(runtime.get("publish_consume") or {}),
            "arm_action_postprocess": {
                "enabled": bool(arm_pp.get("enabled", True)),
                "min_cutoff": float(arm_pp.get("min_cutoff", 0.4)),
                "beta": float(arm_pp.get("beta", 0.01)),
                "derivative_cutoff": float(arm_pp.get("derivative_cutoff", 0.4)),
            },
        },
        "action": {"gripper_threshold": float(gripper)},
        "cli": {
            "motion_speed": motion_speed,
            "timeout": -1.0,
            "skip_warmup": False,
        },
    }


def _merge_policy_overrides(
    policy: dict[str, Any],
    *,
    runtime_overrides: dict[str, Any] | None,
    action_overrides: dict[str, Any] | None,
) -> dict[str, Any]:
    if runtime_overrides:
        rt = policy.setdefault("runtime", {})
        for key, value in runtime_overrides.items():
            if key == "arm_action_postprocess" and isinstance(value, dict):
                arm = rt.setdefault("arm_action_postprocess", {})
                if isinstance(arm, dict):
                    arm.update(value)
                else:
                    rt[key] = value
            elif key == "publish_consume" and isinstance(value, dict):
                pc = rt.setdefault("publish_consume", {})
                if isinstance(pc, dict):
                    pc.update(value)
                else:
                    rt[key] = value
            else:
                rt[key] = value
    if action_overrides:
        policy.setdefault("action", {}).update(action_overrides)
    _clamp_runtime_hz_ceiling(policy)
    return policy


def _clamp_runtime_hz_ceiling(policy: dict[str, Any]) -> None:
    """Never run faster than agibot_g2_act.json caps (slower is OK)."""
    template_rt = load_policy_template().get("runtime") or {}
    rt = policy.setdefault("runtime", {})
    try:
        cap_pub = float(rt.get("max_publish_hz", template_rt.get("max_publish_hz", 0)))
    except (TypeError, ValueError):
        cap_pub = 0.0
    if cap_pub <= 0:
        try:
            cap_pub = float(template_rt.get("publish_hz", 2.5))
        except (TypeError, ValueError):
            cap_pub = 2.5
    try:
        base_inf = float(template_rt.get("inference_hz", 0.5))
    except (TypeError, ValueError):
        base_inf = 0.5
    try:
        base_pub = float(template_rt.get("publish_hz", 2.5))
    except (TypeError, ValueError):
        base_pub = 2.5
    cap_inf = base_inf if base_pub <= 0 else base_inf * (cap_pub / base_pub)

    for key, cap in (("publish_hz", cap_pub), ("inference_hz", cap_inf)):
        if key not in rt:
            continue
        try:
            value = float(rt[key])
        except (TypeError, ValueError):
            continue
        if value > cap + 1e-9:
            rt[key] = cap


def merge_policy_for_model(model_dir: Path) -> dict[str, Any]:
    if not is_lerobot_checkpoint(model_dir):
        raise ValueError(f"유효한 LeRobot 체크포인트가 아닙니다: {model_dir}")
    ok, reason = validate_checkpoint_against_contract(model_dir)
    if not ok:
        raise ValueError(
            f"체크포인트가 공통 정책(agibot_g2_act.json)과 맞지 않습니다. {reason}"
        )
    policy = load_policy_template()
    policy["name"] = model_dir.name
    policy["model_path"] = str(model_dir.resolve())
    policy["task_description"] = task_description_for_model(model_dir.name)
    return policy


def write_active_policy(
    model_id: str,
    *,
    runtime_overrides: dict[str, Any] | None = None,
    action_overrides: dict[str, Any] | None = None,
    path: Path | None = None,
) -> Path:
    target = path or ACTIVE_POLICY_FILE
    model_dir = models_root() / model_id
    merged = merge_policy_for_model(model_dir)
    _merge_policy_overrides(
        merged,
        runtime_overrides=runtime_overrides,
        action_overrides=action_overrides,
    )
    hand_table = hand_pose_map.table_for_policy(model_id)
    if hand_table is not None:
        merged["hand_key_poses"] = hand_table
        merged["hand_pose_transition_sec"] = 1.0
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return target


def resolve_model_id(selection: str) -> str:
    """API selection: checkpoint folder name under models/LeRobot."""
    token = (selection or "").strip().strip("/")
    if not token:
        raise ValueError("모델을 선택하세요")
    if ".." in token.split("/"):
        raise ValueError("잘못된 모델 경로입니다")
    # Legacy: relative policy JSON path → use parent folder name if under models/LeRobot
    if token.endswith(".json"):
        raise ValueError(
            "정책 JSON 경로 대신 models/LeRobot 아래 체크포인트 폴더 이름을 선택하세요 "
            f"(예: run_simple_small_empty_box_20261111). 받은 값: {token!r}"
        )
    return token.split("/")[-1]


def build_run_script(
    bwr: dict[str, str],
    policy_path: str,
    *,
    skip_warmup: bool = False,
    timeout: float | None = None,
) -> str:
    root = (bwr.get("root") or "").strip()
    if not root.startswith("/"):
        raise ValueError("lerobot runtime root 는 절대경로여야 합니다")
    generator = (bwr.get("generator") or "").strip()
    robot_config = (bwr.get("robot_config") or "").strip()
    policy = (policy_path or "").strip()
    if not generator or not robot_config or not policy:
        raise ValueError("generator / robot_config / policy 경로가 없습니다")
    activate = (bwr.get("activate") or "").strip()
    pid_path = shlex.quote(str(PROCESS_PID_FILE))
    lines = [
        "#!/bin/bash",
        "set -eo pipefail",
        f"cd {shlex.quote(root)}",
    ]
    if activate:
        lines.append("set +e")
        lines.extend(activate.splitlines())
        lines.append("set -eo pipefail")
    lines.append("export PYTHONUNBUFFERED=1")
    lines.append("export OAP_LEROBOT_STATE_FILE=/tmp/oap_lerobot_live.json")
    lines.append(f"echo $$ > {pid_path}")
    lines.append("echo '[oap] starting python'")
    cli_tail: list[str] = []
    if timeout is not None:
        cli_tail.append(f"--timeout {float(timeout)}")
    if skip_warmup:
        cli_tail.append("--skip-warmup")
    extra = f" {' '.join(cli_tail)}" if cli_tail else ""
    lines.append(
        "exec python3 -u "
        f"{shlex.quote(generator)} --robot {shlex.quote(robot_config)} "
        f"--policy {shlex.quote(policy)}{extra}"
    )
    return "\n".join(lines) + "\n"


def display_command(
    bwr: dict[str, str],
    policy_path: str,
    *,
    skip_warmup: bool = False,
    timeout: float | None = None,
) -> str:
    return build_run_script(
        bwr,
        policy_path,
        skip_warmup=skip_warmup,
        timeout=timeout,
    ).strip()


def _run_shell(command: str, timeout: int = 60, check: bool = True) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["bash", "-lc", command],
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if check and proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "명령 실패").strip()
        raise ValueError(err)
    return proc.returncode, proc.stdout or "", proc.stderr or ""


def _list_legacy_bwr_policies(deployment: dict[str, str]) -> list[dict[str, Any]]:
    """Optional fallback when OAP_LEROBOT_LEGACY_BWR=1."""
    root = (deployment.get("root") or "").strip()
    if root != _LEGACY_BWR_ROOT and not os.environ.get("OAP_LEROBOT_LEGACY_BWR"):
        return []
    legacy_root = Path(
        os.environ.get("OAP_BWR_ROOT", _LEGACY_BWR_ROOT)
    ).expanduser()
    sub = _LEGACY_POLICY_DIR.strip("/")
    folder = legacy_root / sub
    if not folder.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for name in sorted(os.listdir(folder)):
        if not name.endswith(".json"):
            continue
        path = folder / name
        label = path.stem
        model = ""
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                if data.get("name"):
                    label = str(data["name"])
                model = str(data.get("model_path") or "").strip()
        except (OSError, json.JSONDecodeError):
            pass
        if model and not os.path.isabs(model):
            model = os.path.normpath(str(path.parent / model))
        items.append(
            {
                "id": f"{sub}/{name}",
                "name": label,
                "path": f"{sub}/{name}",
                "model_path": model,
                "model_exists": bool(model and os.path.exists(model)),
                "kind": "legacy_policy_json",
            }
        )
    return items


def list_policies(deployment: dict[str, str] | None = None) -> list[dict[str, Any]]:
    _ = deployment
    root = models_root()
    if not root.is_dir():
        raise ValueError(f"LeRobot 모델 폴더가 없습니다: {root}")
    template_ok = policy_template_path().is_file()
    if not template_ok:
        raise ValueError(f"공통 정책 템플릿이 없습니다: {policy_template_path()}")

    items: list[dict[str, Any]] = []
    for name in sorted(os.listdir(root)):
        model_dir = root / name
        if not is_lerobot_checkpoint(model_dir):
            continue
        compatible, incompatible_reason = validate_checkpoint_against_contract(model_dir)
        contract = model_contract_from_template()
        items.append(
            {
                "id": name,
                "name": model_display_name(name),
                "path": name,
                "model_path": str(model_dir.resolve()),
                "model_exists": True,
                "model_compatible": compatible,
                "incompatible_reason": incompatible_reason,
                "expected_state_dim": contract.get("state_dim"),
                "expected_action_dim": contract.get("action_dim"),
                "kind": "checkpoint",
                "policy_template": policy_template_relative(),
            }
        )
    if not items:
        legacy = _list_legacy_bwr_policies(deployment or deployment_config())
        if legacy:
            return legacy
        raise ValueError(
            f"models/LeRobot 에 config.json + model.safetensors 가 있는 체크포인트가 없습니다: {root}"
        )
    return items


def ensure_model(bwr: dict[str, str], model_id: str) -> str:
    _ = bwr
    token = resolve_model_id(model_id)
    model_dir = models_root() / token
    if not is_lerobot_checkpoint(model_dir):
        raise ValueError(f"모델이 없거나 불완전합니다: {model_dir}")
    ok, reason = validate_checkpoint_against_contract(model_dir)
    if not ok:
        raise ValueError(
            f"모델이 공통 정책(agibot_g2_act.json)과 호환되지 않습니다. {reason}"
        )
    return str(model_dir.resolve())


def _read_policy_line_from_file() -> str:
    try:
        return POLICY_FILE.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


class SessionUnavailable(RuntimeError):
    """The session cannot take the request; the caller should not rely on it."""


class SessionBusy(RuntimeError):
    """The session is already executing a policy."""


def session_enabled() -> bool:
    raw = os.environ.get("OAP_LEROBOT_SESSION", "1").strip().lower()
    return raw not in ("0", "false", "off", "no")


def _append_log(text: str) -> None:
    try:
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(text)
    except OSError:
        pass


def _session_request(payload: dict[str, Any], timeout: float = 3.0) -> dict[str, Any]:
    """One JSON line to the session's control socket, one JSON line back."""
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
            conn.settimeout(timeout)
            conn.connect(str(SESSION_SOCKET))
            conn.sendall(json.dumps(payload).encode("utf-8") + b"\n")
            buffer = b""
            while b"\n" not in buffer:
                chunk = conn.recv(65536)
                if not chunk:
                    break
                buffer += chunk
        reply = json.loads(buffer.decode("utf-8"))
    except (OSError, ValueError) as exc:
        raise SessionUnavailable(f"세션 제어 소켓 오류: {exc}") from exc
    if not isinstance(reply, dict):
        raise SessionUnavailable("세션 응답 형식이 올바르지 않습니다")
    return reply


def _session_pid() -> int | None:
    try:
        pid = int(SESSION_PID_FILE.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    if not _pid_alive(pid):
        return None
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace")
    except OSError:
        return pid
    # The pid file outlives the process; do not mistake a recycled pid for it.
    markers = (SESSION_SCRIPT_FILE.name, Path(SESSION_GENERATOR).name)
    return pid if any(marker in cmdline for marker in markers) else None


def _read_session_info() -> dict[str, Any]:
    try:
        data = json.loads(SESSION_INFO_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _write_session_info(info: dict[str, Any]) -> None:
    try:
        SESSION_INFO_FILE.parent.mkdir(parents=True, exist_ok=True)
        SESSION_INFO_FILE.write_text(json.dumps(info), encoding="utf-8")
    except OSError:
        pass


def session_status(*, keepalive: bool = False) -> dict[str, Any]:
    """state: off | booting | idle | running | hung.

    keepalive=True resets the session's idle timer; plain polls do not, so a
    session nobody holds any more shuts itself down.
    """
    result: dict[str, Any] = {
        "ok": True,
        "enabled": session_enabled(),
        "state": "off",
        "pid": None,
    }
    pid = _session_pid()
    if pid is None:
        return result
    result["pid"] = pid
    info = _read_session_info()
    request = {"cmd": "status", "keepalive": bool(keepalive)}
    try:
        reply = _session_request(request)
    except SessionUnavailable:
        reply = None
        if info.get("ready"):
            # It answered before; one slow reply is not enough to call it hung.
            time.sleep(0.5)
            try:
                reply = _session_request(request, timeout=6.0)
            except SessionUnavailable:
                reply = None
    if reply is None or not reply.get("ok"):
        elapsed = time.time() - float(info.get("started_at") or 0.0)
        booting = not info.get("ready") and elapsed < SESSION_BOOT_TIMEOUT_SECONDS
        result["state"] = "booting" if booting else "hung"
        result["boot_elapsed_s"] = round(elapsed, 1)
        return result
    if not info.get("ready"):
        info["ready"] = True
        info["ready_after_s"] = round(time.time() - float(info.get("started_at") or 0.0), 1)
        _write_session_info(info)
    status = reply.get("status") or {}
    result["state"] = "running" if status.get("state") == "running" else "idle"
    for key in (
        "policy",
        "task_status",
        "cached_models",
        "preload_pending",
        "preload_errors",
        "fault",
        "missing_observations",
        "last_result",
        "uptime_s",
    ):
        if key in status:
            result[key] = status[key]
    result["ready_after_s"] = info.get("ready_after_s")
    return result


def _session_preload_models(
    policies: list[str] | None,
    preload_all: bool,
) -> list[Path]:
    """Checkpoints to keep loaded: the requested ones first, then the rest."""
    root = models_root()
    names: list[str] = []
    for raw in policies or []:
        try:
            names.append(resolve_model_id(str(raw)))
        except ValueError:
            continue
    if preload_all and root.is_dir():
        names.extend(sorted(os.listdir(root)))
    ordered: list[Path] = []
    for name in names:
        model_dir = root / name
        if model_dir in ordered or not is_lerobot_checkpoint(model_dir):
            continue
        if validate_checkpoint_against_contract(model_dir)[0]:
            ordered.append(model_dir)
    return ordered[:SESSION_MAX_MODELS]


def build_session_script(bwr: dict[str, str]) -> str:
    root = (bwr.get("root") or "").strip()
    if not root.startswith("/"):
        raise ValueError("lerobot runtime root 는 절대경로여야 합니다")
    robot_config = (bwr.get("robot_config") or "").strip()
    if not robot_config:
        raise ValueError("robot_config 경로가 없습니다")
    # Starting a session moves nothing, so it leaves other controllers alone;
    # they are stopped when a policy actually starts (_kill_other_controllers).
    activate = _custom_activate() or _default_activate(
        lerobot_runtime_root(),
        kill_controllers=False,
    )
    state_file = os.environ.get("OAP_LEROBOT_STATE_FILE", "/tmp/oap_lerobot_live.json")
    lines = [
        "#!/bin/bash",
        "set -eo pipefail",
        f"cd {shlex.quote(root)}",
        "set +e",
        *activate.splitlines(),
        "set -eo pipefail",
        "export PYTHONUNBUFFERED=1",
        f"export OAP_LEROBOT_STATE_FILE={shlex.quote(state_file)}",
        f"echo $$ > {shlex.quote(str(SESSION_PID_FILE))}",
        "echo '[oap] starting policy session'",
        "exec python3 -u "
        f"{shlex.quote(SESSION_GENERATOR)} --robot {shlex.quote(robot_config)} "
        f"--policy {shlex.quote(str(SESSION_BOOT_POLICY_FILE))} "
        f"--control-socket {shlex.quote(str(SESSION_SOCKET))} "
        f"--idle-timeout {float(SESSION_IDLE_TIMEOUT_SECONDS)} "
        f"--max-models {int(SESSION_MAX_MODELS)} "
        f"--preload-file {shlex.quote(str(SESSION_PRELOAD_FILE))}",
    ]
    return "\n".join(lines) + "\n"


def start_session(
    policies: list[str] | None = None,
    *,
    preload_all: bool = True,
    deployment: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Bring the session up (or reuse it) and queue checkpoints for preloading.

    Returns as soon as the process exists; poll session_status() for "idle".
    """
    if not session_enabled():
        raise ValueError("LeRobot 세션 모드가 꺼져 있습니다 (OAP_LEROBOT_SESSION=0)")
    bwr = deployment or deployment_config()
    with _SESSION_LOCK:
        models = _session_preload_models(policies, preload_all)
        current = session_status(keepalive=True)
        if current["state"] in ("idle", "running"):
            if models:
                try:
                    _session_request(
                        {"cmd": "preload", "models": [str(path) for path in models]}
                    )
                except SessionUnavailable:
                    pass
            return session_status()
        if current["state"] == "booting":
            return current
        if current["state"] == "hung":
            _kill_session()
        if _process_policy_status().get("running"):
            raise ValueError(
                "LeRobot 정책이 실행 중입니다. 정책을 중지한 뒤 세션을 시작하세요."
            )
        if not models:
            raise ValueError(
                f"세션에 올릴 수 있는 호환 체크포인트가 없습니다: {models_root()}"
            )
        write_active_policy(models[0].name, path=SESSION_BOOT_POLICY_FILE)
        SESSION_PRELOAD_FILE.write_text(
            json.dumps([str(path) for path in models[1:]]),
            encoding="utf-8",
        )
        script = build_session_script(bwr)
        SESSION_SCRIPT_FILE.write_text(script, encoding="utf-8")
        SESSION_SCRIPT_FILE.chmod(0o755)
        SESSION_SOCKET.unlink(missing_ok=True)
        SESSION_PID_FILE.unlink(missing_ok=True)
        LOG_FILE.write_text(
            "===== 세션 시작 =====\n" + script + "\n\n===== 로그 =====\n",
            encoding="utf-8",
        )
        _write_session_info(
            {
                "started_at": time.time(),
                "ready": False,
                "boot_model": models[0].name,
                "preload": [path.name for path in models[1:]],
            }
        )
        log_q = shlex.quote(str(LOG_FILE))
        script_q = shlex.quote(str(SESSION_SCRIPT_FILE))
        pid_q = shlex.quote(str(SESSION_PID_FILE))
        tmux_q = shlex.quote(SESSION_TMUX)
        run_in_tmux = f"bash {script_q} >> {log_q} 2>&1"
        command = (
            "if command -v tmux >/dev/null 2>&1; then "
            f"tmux kill-session -t {tmux_q} 2>/dev/null || true; "
            f"tmux new-session -d -s {tmux_q} {shlex.quote(run_in_tmux)}; "
            "else "
            f"nohup setsid bash {script_q} >> {log_q} 2>&1 < /dev/null & "
            "fi; "
            f"i=0; while [ ! -s {pid_q} ] && [ \"$i\" -lt {REMOTE_PID_FILE_WAIT_ITER} ]; "
            "do sleep 0.1; i=$((i+1)); done; "
            f"if [ ! -s {pid_q} ]; then "
            "echo '세션 프로세스가 PID를 쓰지 못했습니다' >&2; exit 1; fi"
        )
        _run_shell(command, timeout=60)
        return session_status()


def _wait_pid_exit(pid: int, seconds: float) -> bool:
    deadline = time.time() + seconds
    while time.time() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.1)
    return not _pid_alive(pid)


def _kill_session(pid: int | None = None) -> None:
    """Make sure the session process is gone, then clear its files."""
    pid = pid if pid is not None else _session_pid()
    if pid is not None:
        for sig, wait in ((signal.SIGINT, 8.0), (signal.SIGKILL, 3.0)):
            try:
                os.kill(pid, sig)
            except OSError:
                break
            if _wait_pid_exit(pid, wait):
                break
    _run_shell(
        f"tmux kill-session -t {shlex.quote(SESSION_TMUX)} 2>/dev/null || true",
        timeout=10,
        check=False,
    )
    for path in (SESSION_PID_FILE, SESSION_SOCKET, SESSION_INFO_FILE):
        path.unlink(missing_ok=True)


def stop_session() -> dict[str, Any]:
    """End the session, including any policy it is executing."""
    with _SESSION_LOCK:
        pid = _session_pid()
        if pid is None:
            _kill_session()
            return {"ok": True, "state": "off", "stopped": False}
        try:
            _session_request({"cmd": "shutdown"})
            exited = _wait_pid_exit(pid, SESSION_EXIT_WAIT_SECONDS)
        except SessionUnavailable:
            exited = False
        _kill_session(None if exited else pid)
        POLICY_FILE.unlink(missing_ok=True)
        _append_log("\n===== 세션 종료 =====\n")
        return {"ok": True, "state": "off", "stopped": True}


def _wait_for_session_boot() -> str:
    """Session state, after giving a booting session the chance to come up."""
    if not session_enabled():
        return "off"
    while True:
        state = session_status()["state"]
        if state != "booting":
            return state
        time.sleep(0.5)


def _kill_other_controllers() -> None:
    """What the one-shot run script does before every policy start."""
    if _custom_activate():
        return  # a custom activation script owns this decision
    for pattern in CONTROLLER_KILL_PATTERNS:
        try:
            subprocess.run(
                ["pkill", "-f", pattern],
                capture_output=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            pass


def _start_policy_in_session(
    token: str,
    active_policy: Path,
    *,
    skip_warmup: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    _kill_other_controllers()
    POLICY_FILE.write_text(token, encoding="utf-8")
    request = {
        "cmd": "run",
        "policy": str(active_policy),
        "skip_warmup": bool(skip_warmup),
        "timeout": float(timeout) if timeout is not None else -1.0,
    }
    # The session keeps appending to this file; start the visible log afresh.
    LOG_FILE.write_text(
        "===== 실행 (세션) =====\n"
        + json.dumps(request, ensure_ascii=False)
        + "\n\n===== 로그 =====\n",
        encoding="utf-8",
    )
    reply = _session_request(request, timeout=SESSION_RUN_REQUEST_TIMEOUT_SECONDS)
    if not reply.get("ok"):
        POLICY_FILE.unlink(missing_ok=True)
        message = str(reply.get("error") or "세션이 실행을 거부했습니다")
        if reply.get("code") == "busy":
            raise SessionBusy(message)
        raise SessionUnavailable(message)
    status = reply.get("status") or {}
    return {
        "ok": True,
        "pid": str(status.get("pid") or ""),
        "policy": token,
        "model_path": str((models_root() / token).resolve()),
        "active_policy_file": str(active_policy),
        "command": f"policy session run {active_policy}",
        "log_path": str(LOG_FILE),
        "session": True,
    }


def policy_status() -> dict[str, Any]:
    """Whether a policy is executing, in the session or as a one-shot process.

    An idle session is not a running policy; it is reported under "session".
    """
    session = session_status()
    if session["state"] == "running":
        return {
            "running": True,
            "pid": str(session["pid"]),
            "policy": session.get("policy") or _read_policy_line_from_file(),
            "session": session,
        }
    status = _process_policy_status()
    if session["state"] != "off":
        status["session"] = session
    return status


def _process_policy_status() -> dict[str, Any]:
    if PROCESS_PID_FILE.is_file():
        pid_s = PROCESS_PID_FILE.read_text(encoding="utf-8").strip()
        if pid_s.isdigit() and _pid_alive(int(pid_s)):
            return {
                "running": True,
                "pid": pid_s,
                "policy": _read_policy_line_from_file(),
            }
    try:
        _, out, _ = _run_shell(
            (
                f"if command -v tmux >/dev/null 2>&1 && tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null; then "
                f"pid=$(tmux list-panes -t {shlex.quote(TMUX_SESSION)} -F '#{{pane_pid}}' 2>/dev/null | head -n 1); "
                'echo "RUNNING:${pid:-tmux}"; '
                f"cat {shlex.quote(str(POLICY_FILE))} 2>/dev/null || true; "
                "else echo STOPPED; fi"
            ),
            timeout=10,
            check=False,
        )
        lines = out.strip().splitlines()
        if lines and lines[0].startswith("RUNNING:"):
            return {
                "running": True,
                "pid": lines[0].split(":", 1)[1].strip(),
                "policy": lines[1].strip() if len(lines) > 1 else "",
            }
    except (ValueError, subprocess.TimeoutExpired):
        pass
    if PID_FILE.is_file():
        pid_s = PID_FILE.read_text(encoding="utf-8").strip()
        if pid_s.isdigit() and _pid_alive(int(pid_s)):
            return {
                "running": True,
                "pid": pid_s,
                "policy": _read_policy_line_from_file(),
            }
    return {"running": False, "pid": None, "policy": ""}


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def start_policy(
    model_id: str,
    deployment: dict[str, str] | None = None,
    *,
    runtime_overrides: dict[str, Any] | None = None,
    action_overrides: dict[str, Any] | None = None,
    skip_warmup: bool = False,
    timeout: float | None = None,
) -> dict[str, Any]:
    bwr = deployment or deployment_config()
    with _SESSION_LOCK:
        status = policy_status()
        if status.get("running"):
            raise ValueError(f"이미 정책이 실행 중입니다 (pid {status.get('pid')})")
        token = resolve_model_id(model_id)
        ensure_model(bwr, token)
        active_policy = write_active_policy(
            token,
            runtime_overrides=runtime_overrides,
            action_overrides=action_overrides,
        )
        fallback = ""
        session_state = _wait_for_session_boot()
        if session_state == "running":
            raise ValueError("이미 정책이 실행 중입니다")
        if session_state == "idle":
            try:
                return _start_policy_in_session(
                    token,
                    active_policy,
                    skip_warmup=skip_warmup,
                    timeout=timeout,
                )
            except SessionBusy as exc:
                raise ValueError("이미 정책이 실행 중입니다") from exc
            except SessionUnavailable as exc:
                fallback = str(exc) or "세션이 응답하지 않습니다"
        # A one-shot generator and a session must never hold the robot together.
        if _session_pid() is not None:
            stop_session()
        result = _start_policy_process(
            bwr,
            token,
            active_policy,
            skip_warmup=skip_warmup,
            timeout=timeout,
            note=(
                f"[oap] 세션으로 실행하지 못해 단독 프로세스로 전환했습니다: {fallback}\n"
                if fallback
                else ""
            ),
        )
        if fallback:
            result["session_fallback"] = fallback
        return result


def _start_policy_process(
    bwr: dict[str, str],
    token: str,
    active_policy: Path,
    *,
    skip_warmup: bool = False,
    timeout: float | None = None,
    note: str = "",
) -> dict[str, Any]:
    script = build_run_script(
        bwr,
        str(active_policy),
        skip_warmup=skip_warmup,
        timeout=timeout if timeout is not None else -1.0,
    )
    WORK.mkdir(parents=True, exist_ok=True)
    SCRIPT_FILE.write_text(script, encoding="utf-8")
    SCRIPT_FILE.chmod(0o755)
    POLICY_FILE.write_text(token, encoding="utf-8")
    PROCESS_PID_FILE.unlink(missing_ok=True)
    header = (
        note
        + "===== 실행 =====\n"
        + script
        + "\n\n===== 로그 =====\n"
    )
    LOG_FILE.write_text(header, encoding="utf-8")
    log_q = shlex.quote(str(LOG_FILE))
    run_in_tmux = f"bash {shlex.quote(str(SCRIPT_FILE))} >> {log_q} 2>&1"
    command = (
        f"if command -v tmux >/dev/null 2>&1; then "
        f"tmux kill-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null || true; "
        "pgrep -f 'general_policy_action_generator_agibot_g2\\.py' | xargs -r kill -INT 2>/dev/null || true; "
        "pgrep -f 'general_policy_action_generator\\.py' | xargs -r kill -INT 2>/dev/null || true; "
        "sleep 0.3; "
        f"tmux new-session -d -s {shlex.quote(TMUX_SESSION)} {shlex.quote(run_in_tmux)}; "
        f"i=0; while [ ! -s {shlex.quote(str(PROCESS_PID_FILE))} ] && [ \"$i\" -lt {REMOTE_PID_FILE_WAIT_ITER} ]; do sleep 0.1; i=$((i+1)); done; "
        f"if [ ! -s {shlex.quote(str(PROCESS_PID_FILE))} ]; then "
        "echo '정책 프로세스가 PID를 쓰지 못했습니다' >&2; exit 1; fi; "
        f"pid=$(cat {shlex.quote(str(PROCESS_PID_FILE))}); "
        f"echo \"$pid\" > {shlex.quote(str(PID_FILE))}; "
        'echo "$pid"; '
        "else "
        f"nohup setsid bash {shlex.quote(str(SCRIPT_FILE))} >> {log_q} 2>&1 < /dev/null & "
        f"i=0; while [ ! -s {shlex.quote(str(PROCESS_PID_FILE))} ] && [ \"$i\" -lt {REMOTE_PID_FILE_WAIT_ITER} ]; do sleep 0.1; i=$((i+1)); done; "
        f"if [ ! -s {shlex.quote(str(PROCESS_PID_FILE))} ]; then "
        "echo '정책 프로세스가 PID를 쓰지 못했습니다' >&2; exit 1; fi; "
        f"pid=$(cat {shlex.quote(str(PROCESS_PID_FILE))}); "
        f"echo \"$pid\" > {shlex.quote(str(PID_FILE))}; echo \"$pid\"; "
        "fi"
    )
    _, stdout, _ = _run_shell(command, timeout=60)
    pid = stdout.strip().splitlines()[-1].strip() if stdout.strip() else ""
    deadline = time.time() + POLICY_STARTUP_ALIVE_SECONDS
    alive = False
    while time.time() < deadline:
        if _process_policy_status().get("running"):
            alive = True
            break
        time.sleep(POLICY_STARTUP_POLL_SECONDS)
    if not alive:
        time.sleep(LOG_FLUSH_BEFORE_TAIL_SECONDS)
        log = policy_log(POLICY_STARTUP_FAILURE_LOG_LINES).strip()
        marker = "[oap] starting python"
        legacy = "[ms] starting python"
        if (marker in log or legacy in log) and "General policy" not in log and "Traceback" not in log:
            log += (
                "\n\n힌트: Python이 로그를 남기기 전에 종료되었습니다. "
                "10초 후 재시도하거나 tail -f /tmp/oap_lerobot_policy/run.log 로 확인하세요."
            )
        raise ValueError("정책이 바로 종료되었습니다.\n" + log)
    return {
        "ok": True,
        "pid": pid,
        "policy": token,
        "model_path": str((models_root() / token).resolve()),
        "active_policy_file": str(active_policy),
        "command": display_command(bwr, str(active_policy)),
        "log_path": str(LOG_FILE),
    }


def stop_policy() -> dict[str, Any]:
    """Stop the running policy. A healthy session stays up for the next one."""
    # No session lock here: a stop must never queue behind a start.
    state = session_status()["state"]
    if state in ("idle", "running"):
        try:
            reply = _session_request(
                {"cmd": "stop"},
                timeout=SESSION_STOP_REQUEST_TIMEOUT_SECONDS,
            )
        except SessionUnavailable:
            reply = {}
        if reply.get("ok"):
            if _process_policy_status().get("running"):
                return _stop_policy_process()
            POLICY_FILE.unlink(missing_ok=True)
            _append_log("\n===== 중지 완료 (세션 대기) =====\n")
            return {
                "ok": True,
                "running": False,
                "session": True,
                "message": "정책이 중지되었습니다. 세션은 대기 상태로 유지됩니다.",
            }
        # The stop was not confirmed, so make sure nothing keeps commanding.
        _kill_session()
    elif state == "hung":
        _kill_session()
    return _stop_policy_process()


def _stop_policy_process() -> dict[str, Any]:
    pid_path = shlex.quote(str(PROCESS_PID_FILE))
    rid_path = shlex.quote(str(PID_FILE))
    log_q = shlex.quote(str(LOG_FILE))
    command = (
        f"pid=$(cat {pid_path} 2>/dev/null || cat {rid_path} 2>/dev/null || true); "
        "pgid=''; "
        "if [ -n \"$pid\" ]; then pgid=$(ps -o pgid= -p \"$pid\" 2>/dev/null | tr -d ' '); fi; "
        f"if command -v tmux >/dev/null 2>&1 && tmux has-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null; then "
        f"tmux send-keys -t {shlex.quote(TMUX_SESSION)} C-c; "
        "fi; "
        "if [ -n \"$pgid\" ]; then kill -INT -- \"-$pgid\" 2>/dev/null || true; "
        "elif [ -n \"$pid\" ]; then kill -INT \"$pid\" 2>/dev/null || true; "
        "fi; "
        "sleep 0.5; "
        f"tmux kill-session -t {shlex.quote(TMUX_SESSION)} 2>/dev/null || true; "
        f"rm -f {rid_path} {pid_path} {shlex.quote(str(POLICY_FILE))}; "
        f"printf '\\n===== 중지 완료 =====\\n' >> {log_q}; "
        "echo STOPPED"
    )
    _, stdout, _ = _run_shell(command, timeout=20)
    if stdout.strip().startswith("STILL_RUNNING"):
        raise ValueError("정책 프로세스를 중지하지 못했습니다")
    return {
        "ok": True,
        "running": False,
        "message": "정책 프로세스가 중지되었습니다.",
    }


def read_live_policy_targets() -> dict[str, Any]:
    """Latest LeRobot publish targets written to OAP_LEROBOT_STATE_FILE."""
    import os

    path = Path(
        os.environ.get("OAP_LEROBOT_STATE_FILE", "/tmp/oap_lerobot_live.json")
    )
    if not path.is_file():
        return {"ok": True, "available": False}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "available": False, "error": str(exc)}
    if not isinstance(raw, dict):
        return {"ok": True, "available": False}
    return {"ok": True, "available": True, "state": raw}


def lerobot_action_log_tail(lines: int = 300) -> dict[str, Any]:
    n = max(10, min(int(lines), 5000))
    path = LEROBOT_ACTION_LOG_FILE
    if not path.is_file():
        return {"ok": True, "path": str(path), "log": ""}
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return {"ok": True, "path": str(path), "log": ""}
    log_lines = text.splitlines()
    if len(log_lines) > n:
        log_lines = log_lines[-n:]
    return {"ok": True, "path": str(path), "log": "\n".join(log_lines) + ("\n" if log_lines else "")}


def policy_log(lines: int = 2000) -> str:
    n = max(10, min(int(lines), 20000))
    if not LOG_FILE.is_file():
        return ""
    try:
        text = LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    log_lines = text.splitlines()
    if len(log_lines) <= n:
        return text if text.endswith("\n") else text + ("\n" if text else "")
    return "\n".join(log_lines[-n:]) + "\n"
