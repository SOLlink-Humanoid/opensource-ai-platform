"""Stand-in for the vendor agibot_gdk module, for tests that must not reach a robot.

Register it before the adapter imports the real SDK:

    import fake_agibot_gdk
    sys.modules["agibot_gdk"] = fake_agibot_gdk

Joints follow every servo command instantly, cameras return synthetic frames,
and every servo frame is counted so a test can assert when the process is
(and is not) commanding the robot.
"""
import json
import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

_DEFAULT_ROBOT_CONFIG = (
    Path(__file__).resolve().parents[1] / "configs" / "robot" / "agibot_g2_opensource_ai.json"
)
_IMAGE_HW = (480, 640)

_lock = threading.Lock()
_positions = {}
_hand_names = {"left": [], "right": []}
_stats = {"servo_frames": 0, "last_servo_at": 0.0, "last_stats_write": 0.0}
# Make the next `count` joint_servo_control calls return `code` (non-zero = failure).
fail_servo = {"count": 0, "code": 0}


class GDKRes:
    kSuccess = 0


class CameraType:
    kHeadColor = "kHeadColor"
    kHeadDepth = "kHeadDepth"


class Encoding:
    UNCOMPRESSED = "UNCOMPRESSED"
    JPEG = "JPEG"
    PNG = "PNG"


class ColorFormat:
    RGB = "RGB"
    BGR = "BGR"
    GRAY8 = "GRAY8"
    GRAY16 = "GRAY16"


class JointServoControlReq:
    def __init__(self):
        self.control_period = 0.0
        self.joint_names = []
        self.joint_positions = []


def _load_joint_names():
    path = Path(os.environ.get("FAKE_GDK_ROBOT_CONFIG") or _DEFAULT_ROBOT_CONFIG)
    joints = json.loads(path.read_text(encoding="utf-8"))["joints"]
    with _lock:
        _positions.clear()
        for key, cfg in joints.items():
            if not isinstance(cfg, dict):
                continue
            order = [str(name).strip() for name in cfg.get("order", [])]
            if key in ("left_hand", "right_hand"):
                _hand_names[key.split("_")[0]] = order
            for name in order:
                _positions[name] = 0.0


def gdk_init():
    _load_joint_names()
    return GDKRes.kSuccess


def gdk_release():
    return GDKRes.kSuccess


def servo_frames() -> int:
    with _lock:
        return int(_stats["servo_frames"])


def last_servo_at() -> float:
    with _lock:
        return float(_stats["last_servo_at"])


def _record_servo_frame():
    now = time.monotonic()
    _stats["servo_frames"] += 1
    _stats["last_servo_at"] = now
    path = os.environ.get("FAKE_GDK_STATS_FILE")
    if path and now - _stats["last_stats_write"] >= 0.05:
        _stats["last_stats_write"] = now
        try:
            Path(path).write_text(
                json.dumps({"servo_frames": _stats["servo_frames"], "wall": time.time()}),
                encoding="utf-8",
            )
        except OSError:
            pass


class Robot:
    def get_joint_states(self):
        with _lock:
            return {
                "states": [
                    {"name": name, "motor_position": value}
                    for name, value in _positions.items()
                ]
            }

    def get_end_state(self):
        with _lock:
            return {
                f"{side}_end_state": {
                    "names": list(names),
                    "end_states": [{"position": _positions[name]} for name in names],
                }
                for side, names in _hand_names.items()
            }

    def joint_servo_control(self, request, enable_low_latency=False):
        with _lock:
            if fail_servo["count"] > 0:
                fail_servo["count"] -= 1
                return fail_servo["code"]
            for name, value in zip(request.joint_names, request.joint_positions):
                _positions[str(name)] = float(value)
            _record_servo_frame()
        return 0

    def move_head_joint_servo(self, positions, period, blocking):
        with _lock:
            _record_servo_frame()
        return 0


class Camera:
    def get_latest_image(self, camera_type, timeout_ms):
        height, width = _IMAGE_HW
        if camera_type == CameraType.kHeadDepth:
            data = np.full((height, width), 1000, dtype=np.uint16)
            return SimpleNamespace(
                data=data.tobytes(),
                height=height,
                width=width,
                encoding=Encoding.UNCOMPRESSED,
                color_format=ColorFormat.GRAY16,
            )
        data = np.full((height, width, 3), 127, dtype=np.uint8)
        return SimpleNamespace(
            data=data.tobytes(),
            height=height,
            width=width,
            encoding=Encoding.UNCOMPRESSED,
            color_format=ColorFormat.RGB,
        )

    def get_image_shape(self, camera_type):
        return (*_IMAGE_HW, 3)

    def get_image_fps(self, camera_type):
        return 30.0

    def close_camera(self):
        return None
