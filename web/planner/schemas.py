"""Planner REST models expected by backend.planner.planner_routes."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class PhaseModel(BaseModel):
    id: str
    number: float | None = None
    description: str = ""
    pose_name: str = ""
    error_sum: float | None = None
    error_body: float | None = None
    error_arms: float | None = None
    error_head: float | None = None


class PoseInfo(BaseModel):
    name: str
    id: str | None = None
    file: str = ""


class PoseFileGroup(BaseModel):
    file: str
    poses: list[PoseInfo]


class PosesResponse(BaseModel):
    file: str
    poses: list[PoseInfo]
    files: list[PoseFileGroup] = Field(default_factory=list)


class HandPoseFileOption(BaseModel):
    id: str
    name: str


class PhaseProfilePayload(BaseModel):
    phases: list["PhaseEntryInput"] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list, max_length=5)
    body_pose_file: str = ""
    hand_pose_file: str = ""


class PhasesResponse(BaseModel):
    file: str
    active_profile: str = "기본"
    profiles: dict[str, PhaseProfilePayload] = Field(default_factory=dict)
    phases: list[PhaseModel]
    hand_pose_files: list[HandPoseFileOption] = Field(default_factory=list)


class PhaseEntryInput(BaseModel):
    id: str | None = None
    number: float | None = None
    after_phase: int | None = None
    description: str = ""
    pose_name: str = ""
    pose_file: str = ""


class SavePhasesRequest(BaseModel):
    active_profile: str | None = None
    profiles: dict[str, PhaseProfilePayload] | None = None
    phases: list[PhaseEntryInput] | None = None


class ApplyCommandRequest(BaseModel):
    target_joints: dict[str, float]
    speed: float = Field(0.05, ge=0.01, le=2.0)


class MovePartialWaistRequest(BaseModel):
    partial_file: str = ""
    pose_name: str = ""
    speed: float = Field(0.05, ge=0.01, le=2.0)


class ApplyCommandResponse(BaseModel):
    ok: bool
    message: str
    motion_error_code: int = 0
    motion_ms: float | None = None


class StopMotionRequest(BaseModel):
    speed: float = Field(0.05, ge=0.01, le=2.0)


class StopMotionResponse(BaseModel):
    ok: bool
    message: str
    motion_error_code: int = 0
    motion_ms: float | None = None


class PartialWaistPoseInfo(BaseModel):
    name: str
    folder: str = ""


class PartialWaistFileGroup(BaseModel):
    file: str
    poses: list[PartialWaistPoseInfo] = Field(default_factory=list)


class PartialWaistPosesResponse(BaseModel):
    directory: str
    files: list[PartialWaistFileGroup] = Field(default_factory=list)


class WaistJointsResponse(BaseModel):
    joints: dict[str, float] = Field(default_factory=dict)


class PhasePoseJointsResponse(BaseModel):
    """Joints of the pose configured for one phase of a phase profile."""

    phase_id: str
    pose_name: str = ""
    joints: dict[str, float] = Field(default_factory=dict)


class TaskPhaseLogStartRequest(BaseModel):
    """Start the phase log of one Task run. ``at``: browser local time "YYYY-MM-DD HH:MM:SS"."""

    at: str = ""


class TaskPhaseLogStartResponse(BaseModel):
    run: str
    directory: str


class TaskPhaseLogPhaseRequest(BaseModel):
    """Write the log file of a phase the Task has just entered."""

    run: str
    profile: str = ""
    phase_id: str
    at: str = ""
    # Target joints of the OpenVLA detection that put the Task in this phase.
    openvla_joints: dict[str, float] = Field(default_factory=dict)


class TaskPhaseLogPhaseResponse(BaseModel):
    file: str
    path: str
    # Part labels (허리, 왼팔, …) that had joints with no value; those are written as 0.
    missing: list[str] = Field(default_factory=list)


class TaskActionStep(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    kind: str = ""
    policy_id: str = ""
    section: str = ""
    waist_mode: str = ""
    waist_partial_file: str = ""
    waist_pose_name: str = ""
    waist_speed: float = Field(0.05, ge=0.01, le=2.0)


class TaskTriggerCondition(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str = ""
    kind: str = ""


class TaskPolicyRule(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    phase_id: str = ""
    name: str = ""
    conditions: list[TaskTriggerCondition] = Field(default_factory=list)
    openvla_profile: str = ""
    openvla_phase_id: str = ""
    yolo_tag: str = ""
    yolo_label: str = ""
    yolo_min_count: int = Field(1, ge=0, le=99)
    end_openvla_profile: str = ""
    end_openvla_phase_id: str = ""
    end_yolo_tag: str = ""
    end_yolo_label: str = ""
    end_yolo_min_count: int = Field(1, ge=0, le=99)
    actions: list[TaskActionStep] = Field(default_factory=list)
    policy_id: str = ""
    waist_mode: str = ""
    waist_partial_file: str = ""
    waist_pose_name: str = ""
    waist_speed: float = Field(0.05, ge=0.01, le=2.0)


class TaskPhaseProfileTriggers(BaseModel):
    triggers: list[TaskPolicyRule] = Field(default_factory=list)


class TaskFlowSettings(BaseModel):
    """When OpenVLA detects again during a Task (frontend: planner_task_flow.js)."""

    still_speed_rad_s: float = Field(0.012, ge=0.001, le=0.5)
    still_hold_sec: float = Field(1.0, ge=0.2, le=30.0)
    policy_min_run_sec: float = Field(3.0, ge=0.0, le=120.0)
    # Per-arm sum of |phase pose - current| within which the arms count as converged.
    converge_error_rad: float = Field(1.0, ge=0.01, le=20.0)
    # The same for each hand (sum over its joints); checked separately from the arms.
    hand_converge_error_rad: float = Field(1.0, ge=0.01, le=20.0)


class TaskPolicyRulesResponse(BaseModel):
    file: str
    active_phase_profile: str = ""
    by_phase_profile: dict[str, TaskPhaseProfileTriggers] = Field(default_factory=dict)
    rules: list[TaskPolicyRule] = Field(default_factory=list)
    flow: TaskFlowSettings = Field(default_factory=TaskFlowSettings)


class SaveTaskPolicyRulesRequest(BaseModel):
    active_phase_profile: str = ""
    by_phase_profile: dict[str, TaskPhaseProfileTriggers] | None = None
    rules: list[TaskPolicyRule] | None = None
    # None keeps the stored settings (older clients do not send it).
    flow: TaskFlowSettings | None = None


class ContinuousTaskStep(BaseModel):
    id: str
    kind: str = ""
    policy_id: str = ""
    waist_partial_file: str = ""
    waist_pose_name: str = ""
    waist_speed: float = Field(0.05, ge=0.01, le=2.0)


class ContinuousTaskProfile(BaseModel):
    id: str
    name: str = ""
    phase_profile: str = ""
    steps: list[ContinuousTaskStep] = Field(default_factory=list)


class ContinuousTasksResponse(BaseModel):
    file: str
    active_profile_id: str = ""
    profiles: list[ContinuousTaskProfile] = Field(default_factory=list)


class SaveContinuousTasksRequest(BaseModel):
    active_profile_id: str = ""
    profiles: list[ContinuousTaskProfile] = Field(default_factory=list)


class LerobotChunkCheckRequest(BaseModel):
    action_chunk: list[list[float]] = Field(default_factory=list)
    openvla_target_joints: dict[str, float] = Field(default_factory=dict)
    inferred_joints_by_part: dict[str, list[str]] = Field(default_factory=dict)
    part_abort_rad: float | None = Field(default=None, gt=0, le=3.0)


class LerobotChunkCheckResponse(BaseModel):
    ok: bool = True
    reject: bool = False
    reason: str = ""
    max_publish_steps: int = 0
    divergence_step: int | None = None
    steps_analyzed: int = 0
    initial_error_sum: float | None = None
    final_error_sum: float | None = None
    converging: bool | None = None


class LerobotLiveGapRequest(BaseModel):
    openvla_target_joints: dict[str, float] = Field(default_factory=dict)
    inferred_joints_by_part: dict[str, list[str]] = Field(default_factory=dict)


class LerobotLiveGapResponse(BaseModel):
    ok: bool = True
    available: bool = False
    error: str = ""
    publish_tick: int | None = None
    part_errors: dict[str, float | None] = Field(default_factory=dict)
