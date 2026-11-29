"""GET /api/planner/phase-pose-joints: the pose configured for a phase of a profile."""

import json
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.planner.planner_routes import register_planner_routes
from web.planner.phase_store import PhaseStore
from web.planner.pose_catalog import PoseCatalog


def _pose(arm: float) -> dict:
    return {
        "waist": [0.1, 0.2, 0.3, 0.4, 0.5],
        "head": [0.0, 0.0, 0.0],
        "left_arm": [arm] * 7,
        "right_arm": [-arm] * 7,
    }


@pytest.fixture
def client(tmp_path):
    poses_dir = tmp_path / "poses"
    poses_dir.mkdir()
    # The same pose name in both files: the profile's body pose file decides.
    (poses_dir / "big.json").write_text(json.dumps({"pick": _pose(1.0)}), encoding="utf-8")
    (poses_dir / "small.json").write_text(
        json.dumps({"pick": _pose(0.5), "lift": _pose(0.7)}), encoding="utf-8"
    )
    phase_store = PhaseStore(tmp_path / "phases.json")
    phase_store.replace_document(
        active_profile="small",
        profiles={
            "big": {
                "phases": [{"id": "b2", "number": 2, "pose_name": "pick"}],
                "tags": [],
                "body_pose_file": "big.json",
                "hand_pose_file": "",
            },
            "small": {
                "phases": [
                    {"id": "s2", "number": 2, "pose_name": "pick"},
                    {"id": "s3", "number": 3, "pose_name": "lift", "pose_file": "small.json"},
                    {"id": "s4", "number": 4, "pose_name": ""},
                ],
                "tags": [],
                "body_pose_file": "small.json",
                "hand_pose_file": "",
            },
        },
    )
    app = FastAPI()
    register_planner_routes(
        app,
        settings=MagicMock(),
        state={},
        phase_store=phase_store,
        task_rules_store=MagicMock(),
        continuous_task_store=MagicMock(),
        pose_catalog=PoseCatalog(poses_dir),
        current_joints=lambda: {},
        ros=MagicMock(),
    )
    return TestClient(app)


def _arm_values(joints: dict, side: str) -> list[float]:
    return [value for name, value in joints.items() if f"_arm_{side}_" in name]


def test_pose_of_a_phase_comes_from_the_profiles_pose_file(client):
    small = client.get(
        "/api/planner/phase-pose-joints", params={"profile": "small", "phase_id": "s2"}
    ).json()
    assert small["phase_id"] == "s2" and small["pose_name"] == "pick"
    assert _arm_values(small["joints"], "l") == [0.5] * 7
    assert _arm_values(small["joints"], "r") == [-0.5] * 7

    big = client.get(
        "/api/planner/phase-pose-joints", params={"profile": "big", "phase_id": "b2"}
    ).json()
    assert _arm_values(big["joints"], "l") == [1.0] * 7


def test_empty_profile_means_the_active_profile(client):
    body = client.get("/api/planner/phase-pose-joints", params={"phase_id": "s3"}).json()
    assert body["pose_name"] == "lift"
    assert _arm_values(body["joints"], "l") == [0.7] * 7


@pytest.mark.parametrize(
    ("params", "status"),
    [
        ({"profile": "small"}, 400),  # no phase
        ({"profile": "small", "phase_id": "b2"}, 404),  # a phase of another profile
        ({"profile": "small", "phase_id": "s4"}, 404),  # no pose configured
    ],
)
def test_phase_without_a_readable_pose_is_an_error(client, params, status):
    assert client.get("/api/planner/phase-pose-joints", params=params).status_code == status


def test_waist_joints_of_a_phase_still_resolve(client):
    body = client.get(
        "/api/planner/waist-joints",
        params={"mode": "phase", "profile": "small", "phase_id": "s2"},
    ).json()
    assert list(body["joints"].values()) == [0.1, 0.2, 0.3, 0.4, 0.5]
