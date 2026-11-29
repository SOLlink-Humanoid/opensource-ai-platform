"""Task phase logs: one fixed-layout .log file per phase a Task enters.

Every Task run gets its own folder ``phase_logs_<YYYYMMDD_HHMMSS>``; inside it each phase
is written once, at the moment the Task enters it, as ``<YYYYMMDD_HHMMSS>_<phase name>.log``.
The layout is the one produced by ``scripts/phase_joint_log_format.py``.
"""

from __future__ import annotations

import math
import re
from datetime import datetime
from pathlib import Path
from typing import Iterable, Mapping

from shared.joint_names import (
    BODY_JOINTS,
    HEAD_JOINTS,
    LEFT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_HAND_JOINTS,
)

RUN_DIR_PREFIX = "phase_logs_"
RUN_DIR_PATTERN = re.compile(r"^phase_logs_\d{8}_\d{6}(_\d+)?$")

REAL = "real"
OPENVLA = "openvla"

# (line label, joints, value sources in order of preference).
# Arms: the OpenVLA target joints. Everything else: the robot's real joints. The platform
# cannot read the real hand joints, so the hands fall back to OpenVLA's hand output.
PART_LINES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("허리", BODY_JOINTS, (REAL,)),
    ("머리", HEAD_JOINTS, (REAL,)),
    ("왼팔", LEFT_ARM_JOINTS, (OPENVLA,)),
    ("오른팔", RIGHT_ARM_JOINTS, (OPENVLA,)),
    ("왼손", LEFT_HAND_JOINTS, (REAL, OPENVLA)),
    ("오른손", RIGHT_HAND_JOINTS, (REAL, OPENVLA)),
)

# float64 in decimal: 16 decimals, fixed width including sign and integer part.
VALUE_DECIMALS = 16
VALUE_WIDTH = 21


def parse_client_time(text: str | None) -> datetime:
    """Local time sent by the browser ("YYYY-MM-DD HH:MM:SS"); the server clock otherwise."""
    try:
        return datetime.strptime((text or "").strip(), "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return datetime.now().replace(microsecond=0)


def stamp(when: datetime) -> str:
    return when.strftime("%Y%m%d_%H%M%S")


def phase_name_token(description: str | None, number: int) -> str:
    """File-name-safe phase name: "pick-empty-box" → "pick_empty_box"."""
    token = re.sub(r"[^0-9A-Za-z가-힣]+", "_", str(description or "")).strip("_")
    return token or f"phase_{number:02d}"


def phase_name_width(tokens: Iterable[str]) -> int:
    """Width of the phase name field: every file of one profile gets the same layout."""
    return max((len(token) for token in tokens), default=0)


def create_run_dir(base_dir: Path, when: datetime) -> Path:
    """Create a new folder for one Task run. Never reuses an existing folder."""
    base_dir.mkdir(parents=True, exist_ok=True)
    name = f"{RUN_DIR_PREFIX}{stamp(when)}"
    for suffix in range(1, 1000):
        path = base_dir / (name if suffix == 1 else f"{name}_{suffix}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path
    raise RuntimeError(f"Cannot create a new log folder for {name}")


def resolve_run_dir(base_dir: Path, run: str) -> Path | None:
    """The folder of a run created by create_run_dir, or None."""
    if not RUN_DIR_PATTERN.match(run or ""):
        return None
    path = base_dir / run
    return path if path.is_dir() else None


def compose_joint_values(
    real: Mapping[str, float] | None,
    openvla: Mapping[str, float] | None,
) -> tuple[list[tuple[str, list[float]]], list[str]]:
    """Pick each joint's value from its part's sources.

    Returns the values per part line and the labels of the parts in which some joint had
    no usable value in any source (those joints are written as 0).
    """
    sources = {REAL: real or {}, OPENVLA: openvla or {}}
    lines: list[tuple[str, list[float]]] = []
    missing: list[str] = []
    for label, joints, order in PART_LINES:
        values: list[float] = []
        complete = True
        for name in joints:
            value = None
            for source in order:
                value = _finite(sources[source].get(name))
                if value is not None:
                    break
            if value is None:
                complete = False
                value = 0.0
            values.append(value)
        lines.append((label, values))
        if not complete:
            missing.append(label)
    return lines, missing


def _finite(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def render_phase_log(
    number: int,
    name: str,
    when: datetime,
    lines: list[tuple[str, list[float]]],
    *,
    name_width: int = 0,
) -> str:
    out = [
        f"* Phase {number:02d}\n",
        f"* Phase 명: {name.ljust(name_width)}\n",
        f"* Time stamp: {when.strftime('%Y/%m/%d %H:%M:%S')}\n",
        "* 출력 관절\n",
    ]
    for label, values in lines:
        text = " ".join(f"{value:{VALUE_WIDTH}.{VALUE_DECIMALS}f}" for value in values)
        out.append(f"    {label}:\t{text}\n")
    return "".join(out)


def write_phase_log(
    run_dir: Path,
    *,
    number: int,
    name: str,
    when: datetime,
    real: Mapping[str, float] | None,
    openvla: Mapping[str, float] | None,
    name_width: int = 0,
) -> tuple[Path, list[str]]:
    """Write one phase file. Returns its path and the part labels with missing values."""
    lines, missing = compose_joint_values(real, openvla)
    path = run_dir / f"{stamp(when)}_{name}.log"
    path.write_bytes(
        render_phase_log(number, name, when, lines, name_width=name_width).encode("utf-8")
    )
    return path, missing
