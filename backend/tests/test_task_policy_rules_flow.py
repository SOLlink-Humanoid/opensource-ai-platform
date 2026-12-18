"""Task flow settings ("OpenVLA 재탐지 조건") survive the rules store round trip."""

import json

import pytest
from pydantic import ValidationError

from web.planner.schemas import SaveTaskPolicyRulesRequest, TaskFlowSettings
from web.planner.task_policy_rules_store import TaskPolicyRulesStore

FLOW = {
    "still_speed_rad_s": 0.02,
    "still_hold_sec": 2.5,
    "policy_min_run_sec": 4.0,
    "converge_error_rad": 0.8,
    "hand_converge_error_rad": 0.6,
}


def _document(**extra):
    return {
        "active_phase_profile": "big-box",
        "by_phase_profile": {"big-box": {"triggers": [{"id": "p1", "phase_id": "p1"}]}},
        **extra,
    }


def test_flow_is_stored_and_read_back(tmp_path):
    store = TaskPolicyRulesStore(tmp_path / "rules.json")
    store.replace(_document(flow=FLOW))
    assert store.read()["flow"] == FLOW
    assert json.loads(store.path.read_text(encoding="utf-8"))["flow"] == FLOW


def test_document_without_flow_stays_without_flow(tmp_path):
    store = TaskPolicyRulesStore(tmp_path / "rules.json")
    store.replace(_document())
    assert "flow" not in store.read()
    assert TaskFlowSettings.model_validate(store.read().get("flow") or {}) == TaskFlowSettings()


def test_replacing_flat_rules_keeps_flow(tmp_path):
    store = TaskPolicyRulesStore(tmp_path / "rules.json")
    store.replace(_document(flow=FLOW))
    store.replace_flat_rules([{"id": "p2", "phase_id": "p2"}])
    doc = store.read()
    assert doc["flow"] == FLOW
    assert doc["by_phase_profile"]["big-box"]["triggers"] == [{"id": "p2", "phase_id": "p2"}]


def test_save_request_flow_is_optional_and_range_checked():
    assert SaveTaskPolicyRulesRequest(by_phase_profile={}).flow is None
    dumped = SaveTaskPolicyRulesRequest(by_phase_profile={}, flow=FLOW).flow.model_dump()
    assert {key: dumped[key] for key in FLOW} == FLOW
    with pytest.raises(ValidationError):
        SaveTaskPolicyRulesRequest(by_phase_profile={}, flow={**FLOW, "still_hold_sec": 0})


def test_converge_range_default_and_retired_interval_key():
    assert TaskFlowSettings().converge_error_rad == 1.0
    # Files saved before the convergence range existed still carry the old interval.
    old = TaskFlowSettings.model_validate({"still_hold_sec": 5.0, "reinfer_interval_sec": 2.0})
    assert old.model_dump() == {**TaskFlowSettings().model_dump(), "still_hold_sec": 5.0}
    with pytest.raises(ValidationError):
        TaskFlowSettings(converge_error_rad=0)


def test_hand_converge_range_is_separate_from_the_arm_range():
    assert TaskFlowSettings().hand_converge_error_rad == 1.0
    # Files saved before the hand range existed keep their arm range and get the default.
    old = TaskFlowSettings.model_validate({"converge_error_rad": 0.5})
    assert (old.converge_error_rad, old.hand_converge_error_rad) == (0.5, 1.0)
    with pytest.raises(ValidationError):
        TaskFlowSettings(hand_converge_error_rad=0)


def test_recovery_pose_only_enables_recovery_without_required_tags():
    parsed = TaskFlowSettings.model_validate(
        {
            **FLOW,
            "recovery_pose_file": "small-box-full-poese.json",
            "recovery_pose_name": "start (small/1)",
        }
    )
    assert parsed.recovery_required_tags == []
    assert parsed.recovery_pose_name.startswith("start")


def test_recovery_fields_round_trip_in_flow():
    payload = {
        **FLOW,
        "recovery_required_tags": ["box-ok", "parcel-in"],
        "recovery_pose_file": "small-box-full-poese.json",
        "recovery_pose_name": "start (small/1)",
        "recovery_speed": 0.08,
    }
    parsed = TaskFlowSettings.model_validate(payload)
    assert parsed.recovery_required_tags == ["box-ok", "parcel-in"]
    assert parsed.recovery_pose_name.startswith("start")
    assert parsed.recovery_speed == 0.08
