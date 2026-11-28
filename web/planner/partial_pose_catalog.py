"""Waist entries from poses/partial_body_poses (PartialLayout JSON)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from shared.joint_names import BODY_JOINTS

_PLATFORM_ROOT = Path(__file__).resolve().parents[2]


def _platform_root() -> Path:
    raw = (
        os.environ.get("OAP_PLATFORM_ROOT")
        or os.environ.get("OAP_VLA_ROOT")
        or ""
    ).strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return _PLATFORM_ROOT


def partial_body_poses_dir() -> Path:
    raw = os.environ.get("OAP_PARTIAL_POSES_DIR", "").strip()
    if raw:
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = (_platform_root() / path).resolve()
        return path
    return (_platform_root().parent / "poses" / "partial_body_poses").resolve()


def _safe_json_name(name: str) -> str:
    raw = str(name or "").strip()
    if not raw or "\0" in raw or "/" in raw or "\\" in raw:
        raise ValueError(f"invalid partial pose file: {name!r}")
    base = Path(raw).name
    if not base.lower().endswith(".json"):
        raise ValueError(f"partial pose file must be .json: {name!r}")
    return base


def _load_document(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _iter_partial_poses(data: dict[str, Any]) -> list[dict[str, Any]]:
    layout = data.get("PartialLayout")
    if not isinstance(layout, dict):
        return []
    items = layout.get("items")
    if not isinstance(items, list):
        return []
    rows: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        folder = str(item.get("name") or "").strip()
        poses = item.get("poses")
        if not isinstance(poses, list):
            continue
        for pose in poses:
            if not isinstance(pose, dict):
                continue
            waist = pose.get("waist")
            if not isinstance(waist, list) or not waist:
                continue
            name = str(pose.get("name") or "").strip()
            if not name:
                continue
            rows.append({"name": name, "folder": folder, "waist": waist})
    return rows


def list_partial_files() -> list[str]:
    folder = partial_body_poses_dir()
    if not folder.is_dir():
        return []
    files = sorted(
        child.name
        for child in folder.iterdir()
        if child.is_file() and child.suffix.lower() == ".json"
    )
    return files


def list_waist_pose_catalog() -> list[dict[str, Any]]:
    """[{file, poses: [{name, folder}]}] for poses that define waist."""
    out: list[dict[str, Any]] = []
    folder = partial_body_poses_dir()
    for filename in list_partial_files():
        path = folder / filename
        rows = _iter_partial_poses(_load_document(path))
        if not rows:
            continue
        out.append(
            {
                "file": filename,
                "poses": [
                    {"name": row["name"], "folder": row.get("folder") or ""}
                    for row in rows
                ],
            }
        )
    return out


def waist_joints_from_partial(file: str, pose_name: str) -> dict[str, float] | None:
    folder = partial_body_poses_dir()
    name = _safe_json_name(file)
    path = (folder / name).resolve()
    try:
        path.relative_to(folder.resolve())
    except ValueError as exc:
        raise ValueError(f"invalid partial pose file: {file!r}") from exc
    if not path.is_file():
        return None
    wanted = str(pose_name or "").strip()
    if not wanted:
        return None
    for row in _iter_partial_poses(_load_document(path)):
        if row["name"] != wanted:
            continue
        values = row["waist"]
        if len(values) != len(BODY_JOINTS):
            continue
        joints: dict[str, float] = {}
        for joint, raw in zip(BODY_JOINTS, values, strict=True):
            try:
                joints[joint] = float(raw)
            except (TypeError, ValueError):
                return None
        return joints or None
    return None


def waist_joints_from_body_map(joints: dict[str, float]) -> dict[str, float] | None:
    out: dict[str, float] = {}
    for name in BODY_JOINTS:
        if name not in joints:
            return None
        out[name] = float(joints[name])
    return out