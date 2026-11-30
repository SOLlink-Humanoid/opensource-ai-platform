"""Task phase logs: folder per Task run, one fixed-layout file per phase."""

import importlib.util
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, HTTPException

from backend.planner import task_phase_log
from backend.planner.planner_routes import register_planner_routes
from shared.joint_names import (
    BODY_JOINTS,
    HEAD_JOINTS,
    LEFT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    RIGHT_ARM_JOINTS,
    RIGHT_HAND_JOINTS,
)
from web.planner.phase_store import PhaseStore
from web.planner.schemas import TaskPhaseLogPhaseRequest, TaskPhaseLogStartRequest

ROOT = Path(__file__).resolve().parents[2]
WHEN = datetime(2026, 11, 16, 20, 17, 28)
ALL_PARTS = (
    BODY_JOINTS,
    HEAD_JOINTS,
    LEFT_ARM_JOINTS,
    RIGHT_ARM_JOINTS,
    LEFT_HAND_JOINTS,
    RIGHT_HAND_JOINTS,
)


def _joints(names, value):
    return {name: value for name in names}


def test_render_matches_the_sample_format_script():
    spec = importlib.util.spec_from_file_location(
        "phase_joint_log_format", ROOT / "scripts" / "phase_joint_log_format.py"
    )
    sample = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sample)
    seed = 0.5234198574829103
    lines = []
    for (label, joints, _sources), part in zip(task_phase_log.PART_LINES, sample.PART_LINES):
        assert (label, joints) == part
        lines.append((label, [seed + 1.0e-10 * i for i in range(len(joints))]))
        seed += 0.1

    text = task_phase_log.render_phase_log(
        3, "lift_empty_box", WHEN, lines, name_width=sample.PHASE_NAME_WIDTH
    )

    assert text == sample.render_phase_log(3, "lift_empty_box", WHEN)


def test_arms_come_from_openvla_and_the_rest_from_the_robot():
    real = {}
    openvla = {}
    for part in ALL_PARTS:
        real.update(_joints(part, 1.0))
        openvla.update(_joints(part, 2.0))

    lines, missing = task_phase_log.compose_joint_values(real, openvla)

    by_label = {label: set(values) for label, values in lines}
    assert by_label == {
        "허리": {1.0},
        "머리": {1.0},
        "왼팔": {2.0},
        "오른팔": {2.0},
        "왼손": {1.0},
        "오른손": {1.0},
    }
    assert missing == []


def test_hands_fall_back_to_openvla_when_the_robot_does_not_report_them():
    real = {**_joints(BODY_JOINTS, 1.0), **_joints(HEAD_JOINTS, 1.0)}
    real.update(_joints(LEFT_ARM_JOINTS + RIGHT_ARM_JOINTS, 1.0))
    openvla = {}
    for part in ALL_PARTS:
        openvla.update(_joints(part, 2.0))

    lines, missing = task_phase_log.compose_joint_values(real, openvla)

    by_label = {label: set(values) for label, values in lines}
    assert by_label["왼손"] == {2.0} and by_label["오른손"] == {2.0}
    assert by_label["허리"] == {1.0} and by_label["왼팔"] == {2.0}
    assert missing == []


def test_joints_without_a_value_are_written_as_zero_and_reported():
    # No robot joints at all, and OpenVLA output without the right arm.
    openvla = _joints(LEFT_ARM_JOINTS + LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS, 2.0)
    openvla[LEFT_ARM_JOINTS[0]] = float("nan")

    lines, missing = task_phase_log.compose_joint_values({}, openvla)

    by_label = dict(lines)
    assert by_label["허리"] == [0.0] * 5
    assert by_label["왼팔"] == [0.0] + [2.0] * 6
    assert by_label["오른팔"] == [0.0] * 7
    assert missing == ["허리", "머리", "왼팔", "오른팔"]


def test_each_run_gets_a_new_folder(tmp_path):
    first = task_phase_log.create_run_dir(tmp_path / "task_logs", WHEN)
    second = task_phase_log.create_run_dir(tmp_path / "task_logs", WHEN)

    assert first.name == "phase_logs_20261116_201728"
    assert second.name == "phase_logs_20261116_201728_2"
    assert first.is_dir() and second.is_dir()
    assert task_phase_log.resolve_run_dir(tmp_path / "task_logs", first.name) == first
    assert task_phase_log.resolve_run_dir(tmp_path / "task_logs", "../etc") is None
    assert task_phase_log.resolve_run_dir(tmp_path / "task_logs", "phase_logs_20200101_000000") is None


def test_phase_name_token():
    assert task_phase_log.phase_name_token("pick-empty-box", 2) == "pick_empty_box"
    assert task_phase_log.phase_name_token("  place to ship ", 10) == "place_to_ship"
    assert task_phase_log.phase_name_token("", 7) == "phase_07"
    assert task_phase_log.phase_name_token("../x", 1) == "x"


@pytest.fixture
def routes(tmp_path):
    phase_store = PhaseStore(tmp_path / "phases.json")
    phase_store.replace_document(
        active_profile="big",
        profiles={
            "big": {
                "phases": [
                    {"id": "p1", "number": 1, "description": "start", "pose_name": "a"},
                    {"id": "p11", "number": 1.1, "description": "", "pose_name": "b"},
                    {"id": "p2", "number": 2, "description": "pick-empty-box", "pose_name": "c"},
                ],
                "tags": [],
            },
        },
    )
    real = {}
    for part in ALL_PARTS[:4]:
        real.update(_joints(part, 0.25))
    # Filled by a test to make the robot report its hand joints.
    real_hands: dict[str, float] = {}
    app = FastAPI()
    register_planner_routes(
        app,
        settings=MagicMock(),
        state={},
        phase_store=phase_store,
        task_rules_store=MagicMock(),
        continuous_task_store=MagicMock(),
        pose_catalog=MagicMock(),
        current_joints=lambda: dict(real),
        hand_joints=lambda: dict(real_hands),
        ros=MagicMock(),
        task_logs_dir=tmp_path / "task_logs",
    )
    endpoints = {route.path: route.endpoint for route in app.routes}
    return (
        endpoints["/api/planner/task-logs/start"],
        endpoints["/api/planner/task-logs/phase"],
        tmp_path / "task_logs",
        real_hands,
    )


def _openvla_joints():
    joints = {}
    for part in ALL_PARTS:
        joints.update(_joints(part, -1.5))
    return joints


def test_routes_write_one_file_per_phase_in_the_run_folder(routes):
    start, phase, logs_dir, _real_hands = routes

    run = start(TaskPhaseLogStartRequest(at="2026-11-16 20:17:28"))
    first = phase(
        TaskPhaseLogPhaseRequest(
            run=run.run, profile="big", phase_id="p1", at="2026-11-16 20:17:28",
            openvla_joints=_openvla_joints(),
        )
    )
    second = phase(
        TaskPhaseLogPhaseRequest(
            run=run.run, phase_id="p2", at="2026-11-16 20:18:05",
            openvla_joints=_openvla_joints(),
        )
    )

    run_dir = logs_dir / "phase_logs_20261116_201728"
    assert run.directory == str(run_dir)
    assert sorted(path.name for path in run_dir.iterdir()) == [
        "20261116_201728_start.log",
        "20261116_201805_pick_empty_box.log",
    ]
    assert first.file == "20261116_201728_start.log" and first.missing == []
    assert second.missing == []
    text = (run_dir / first.file).read_text(encoding="utf-8").splitlines()
    assert text[:4] == [
        "* Phase 01",
        "* Phase 명: start         ",
        "* Time stamp: 2026/11/16 20:17:28",
        "* 출력 관절",
    ]
    assert text[4].split() == ["허리:"] + ["0.2500000000000000"] * 5
    assert text[6].split() == ["왼팔:"] + ["-1.5000000000000000"] * 7
    assert text[8].split() == ["왼손:"] + ["-1.5000000000000000"] * 10
    # Fixed layout: every phase file of the profile has the same size.
    sizes = {path.stat().st_size for path in run_dir.iterdir()}
    assert len(sizes) == 1


def test_routes_reject_unknown_runs_phases_and_via_phases(routes):
    start, phase, _logs_dir, _real_hands = routes
    run = start(TaskPhaseLogStartRequest())

    with pytest.raises(HTTPException) as unknown_run:
        phase(TaskPhaseLogPhaseRequest(run="phase_logs_20200101_000000", phase_id="p1"))
    with pytest.raises(HTTPException) as unknown_phase:
        phase(TaskPhaseLogPhaseRequest(run=run.run, phase_id="nope"))
    with pytest.raises(HTTPException) as via_phase:
        phase(TaskPhaseLogPhaseRequest(run=run.run, phase_id="p11"))

    assert unknown_run.value.status_code == 404
    assert unknown_phase.value.status_code == 404
    assert via_phase.value.status_code == 400


def test_hands_are_the_real_joints_when_the_robot_reports_them(routes):
    start, phase, logs_dir, real_hands = routes
    real_hands.update(_joints(LEFT_HAND_JOINTS + RIGHT_HAND_JOINTS, 0.75))
    run = start(TaskPhaseLogStartRequest(at="2026-11-16 20:17:28"))

    written = phase(
        TaskPhaseLogPhaseRequest(
            run=run.run, phase_id="p1", at="2026-11-16 20:17:28",
            openvla_joints=_openvla_joints(),
        )
    )

    text = (logs_dir / run.run / written.file).read_text(encoding="utf-8").splitlines()
    assert text[6].split() == ["왼팔:"] + ["-1.5000000000000000"] * 7
    assert text[8].split() == ["왼손:"] + ["0.7500000000000000"] * 10
    assert text[9].split() == ["오른손:"] + ["0.7500000000000000"] * 10
    assert written.missing == []
