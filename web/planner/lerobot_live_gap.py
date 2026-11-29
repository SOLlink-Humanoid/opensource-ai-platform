"""LeRobot live publish targets vs OpenVLA target joints (per-part rad error)."""

from __future__ import annotations

from typing import Any

from shared.action_layout import load_action_layout

from .openvla_joint_gap import part_errors_vs_openvla_target

_PART_ERR_KEYS = {
    "left_arm": "error_left_arm",
    "right_arm": "error_right_arm",
    "left_hand": "error_left_hand",
    "right_hand": "error_right_hand",
}


def _published_to_vector(published: dict[str, Any]) -> list[float] | None:
    layout = load_action_layout()
    body: list[float] = []
    for channel in layout.channels:
        cid = channel["id"]
        raw = published.get(cid)
        if raw is None:
            return None
        if channel["kind"] == "joints":
            if not isinstance(raw, list):
                return None
            vals = [float(v) for v in raw]
            if len(vals) != channel["size"]:
                return None
            body.extend(vals)
        elif channel["kind"] == "gripper_scalar":
            scalar = float(raw[0] if isinstance(raw, list) else raw)
            body.append(scalar)
        else:
            return None
    if len(body) != layout.vector_dim:
        return None
    return body


def compute_lerobot_live_gap(
    live_state: dict[str, Any] | None,
    openvla_target_joints: dict[str, float],
    *,
    inferred_joints_by_part: dict[str, list[str]] | None = None,
) -> dict[str, Any]:
    target = {str(k): float(v) for k, v in (openvla_target_joints or {}).items()}
    if not target:
        return {
            "ok": False,
            "available": False,
            "error": "OpenVLA target_joints 없음",
            "part_errors": {},
        }
    if not live_state or not isinstance(live_state, dict):
        return {
            "ok": True,
            "available": False,
            "error": "",
            "part_errors": {},
        }
    published = live_state.get("published")
    if not isinstance(published, dict):
        return {
            "ok": True,
            "available": False,
            "error": "LeRobot published 없음",
            "part_errors": {},
        }
    vector = _published_to_vector(published)
    if vector is None:
        return {
            "ok": True,
            "available": False,
            "error": "published 형식 불일치",
            "part_errors": {},
        }
    try:
        layout = load_action_layout()
        decoded, _phase = layout.decode(vector)
    except (TypeError, ValueError) as exc:
        return {
            "ok": False,
            "available": False,
            "error": str(exc),
            "part_errors": {},
        }
    parts = part_errors_vs_openvla_target(
        decoded,
        target,
        inferred_joints_by_part=inferred_joints_by_part,
    )
    part_errors = {
        _PART_ERR_KEYS[k]: (float(v) if v is not None else None)
        for k, v in parts.items()
        if k in _PART_ERR_KEYS
    }
    tick = live_state.get("publish_tick")
    return {
        "ok": True,
        "available": True,
        "error": "",
        "publish_tick": int(tick) if tick is not None else None,
        "part_errors": part_errors,
    }