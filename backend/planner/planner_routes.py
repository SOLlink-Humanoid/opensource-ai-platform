"""Task Planner REST routes (poses, phases, apply motion)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, HTTPException

from ..lerobot import hand_pose_map
from web.planner.phase_store import DEFAULT_PROFILE_NAME, PhaseStore
from web.planner.pose_catalog import PoseCatalog
from web.planner.schemas import (
    ApplyCommandRequest,
    ApplyCommandResponse,
    HandPoseFileOption,
    PhasesResponse,
    PosesResponse,
    PoseFileGroup,
    PoseInfo,
    PhaseEntryInput,
    PhaseProfilePayload,
    SavePhasesRequest,
    SaveTaskPolicyRulesRequest,
    SaveContinuousTasksRequest,
    ContinuousTasksResponse,
    ContinuousTaskProfile,
    StopMotionRequest,
    StopMotionResponse,
    TaskFlowSettings,
    TaskPhaseProfileTriggers,
    TaskPolicyRule,
    TaskPolicyRulesResponse,
    LerobotChunkCheckRequest,
    LerobotChunkCheckResponse,
    LerobotLiveGapRequest,
    LerobotLiveGapResponse,
    PartialWaistPosesResponse,
    PartialWaistFileGroup,
    PartialWaistPoseInfo,
    PhasePoseJointsResponse,
    TaskPhaseLogPhaseRequest,
    TaskPhaseLogPhaseResponse,
    TaskPhaseLogStartRequest,
    TaskPhaseLogStartResponse,
    WaistJointsResponse,
    MovePartialWaistRequest,
)
from shared.joint_names import BODY_JOINTS
from web.planner.partial_pose_catalog import (
    list_waist_pose_catalog,
    partial_body_poses_dir,
    waist_joints_from_body_map,
    waist_joints_from_partial,
)
from web.planner.continuous_task_store import ContinuousTaskStore
from web.planner.task_policy_rules_store import TaskPolicyRulesStore
from web.planner.lerobot_chunk_analysis import analyze_lerobot_chunk_vs_openvla
from web.planner.lerobot_live_gap import compute_lerobot_live_gap

from ..lerobot import policy_run
from web.runtime.joint_motion import JointMotionController

from . import task_phase_log
from .planner_board import build_phase_models

log = logging.getLogger(__name__)

TASK_LOGS_DIR = Path(__file__).resolve().parents[2] / "task_logs"


def register_planner_routes(
    app: FastAPI,
    *,
    settings: Any,
    state: dict[str, object],
    phase_store: PhaseStore,
    task_rules_store: TaskPolicyRulesStore,
    continuous_task_store: ContinuousTaskStore,
    pose_catalog: PoseCatalog,
    current_joints: Callable[[], dict[str, float]],
    ros: Callable[[], Any],
    hand_joints: Callable[[], dict[str, float]] = lambda: {},
    task_logs_dir: Path = TASK_LOGS_DIR,
) -> None:
    @app.get("/api/poses", response_model=PosesResponse)
    def list_poses() -> PosesResponse:
        groups = pose_catalog.list_file_groups()
        return PosesResponse(
            file=str(pose_catalog.location()),
            files=[
                PoseFileGroup(
                    file=str(group["file"]),
                    poses=[
                        PoseInfo(
                            name=str(row["name"]),
                            id=row.get("id"),
                            file=str(row.get("file") or group["file"]),
                        )
                        for row in group["poses"]
                    ],
                )
                for group in groups
            ],
            poses=[
                PoseInfo(
                    name=str(row["name"]),
                    id=row.get("id"),
                    file=str(row.get("file") or ""),
                )
                for row in pose_catalog.list_pose_infos()
            ],
        )

    def _phase_rows_from_input(items: list[PhaseEntryInput]) -> list[dict[str, object]]:
        import secrets

        rows: list[dict[str, object]] = []
        for item in items:
            phase_id = (item.id or "").strip() or secrets.token_hex(6)
            row: dict[str, object] = {
                "id": phase_id,
                "description": item.description.strip(),
                "pose_name": item.pose_name.strip(),
            }
            if item.number is not None:
                row["number"] = round(float(item.number), 1)
            if item.after_phase is not None:
                row["after_phase"] = int(item.after_phase)
            pose_file = item.pose_file.strip()
            if pose_file:
                row["pose_file"] = pose_file
            rows.append(row)
        return rows

    def _phases_response() -> PhasesResponse:
        active = phase_store.active_profile()
        all_profiles = phase_store.all_profiles()
        profiles_payload: dict[str, PhaseProfilePayload] = {}
        for name, bucket in all_profiles.items():
            rows = bucket.get("phases") if isinstance(bucket, dict) else []
            tags = bucket.get("tags") if isinstance(bucket, dict) else []
            profiles_payload[name] = PhaseProfilePayload(
                phases=[
                    PhaseEntryInput(
                        id=str(row["id"]),
                        number=float(row["number"]) if row.get("number") is not None else None,
                        after_phase=int(row["after_phase"])
                        if row.get("after_phase") is not None
                        else None,
                        description=str(row.get("description") or ""),
                        pose_name=str(row.get("pose_name") or ""),
                        pose_file=str(row.get("pose_file") or ""),
                    )
                    for row in rows or []
                ],
                tags=[str(tag) for tag in (tags or [])],
                body_pose_file=str(bucket.get("body_pose_file") or "")
                if isinstance(bucket, dict)
                else "",
                hand_pose_file=str(bucket.get("hand_pose_file") or "")
                if isinstance(bucket, dict)
                else "",
            )
        hand_files = [
            HandPoseFileOption(id=str(item["id"]), name=str(item["name"]))
            for item in hand_pose_map.list_pose_files()
        ]
        return PhasesResponse(
            file=str(phase_store.path),
            active_profile=active,
            profiles=profiles_payload,
            phases=build_phase_models(phase_store, pose_catalog, current_joints()),
            hand_pose_files=hand_files,
        )

    @app.get("/api/phases", response_model=PhasesResponse)
    def list_phases() -> PhasesResponse:
        return _phases_response()

    @app.put("/api/phases", response_model=PhasesResponse)
    def save_phases(request: SavePhasesRequest) -> PhasesResponse:
        try:
            if request.profiles:
                active = (request.active_profile or "").strip() or DEFAULT_PROFILE_NAME
                document: dict[str, dict[str, object]] = {}
                for name, bucket in request.profiles.items():
                    profile_name = str(name).strip()
                    if not profile_name:
                        continue
                    tags: list[str] = []
                    seen: set[str] = set()
                    for raw in bucket.tags or []:
                        text = str(raw).strip()
                        if not text or text in seen:
                            continue
                        seen.add(text)
                        tags.append(text)
                        if len(tags) >= 5:
                            break
                    body_pose_file = hand_pose_map.normalize_pose_filename(
                        bucket.body_pose_file
                    )
                    hand_pose_file = hand_pose_map.normalize_pose_filename(
                        bucket.hand_pose_file
                    )
                    document[profile_name] = {
                        "phases": _phase_rows_from_input(list(bucket.phases or [])),
                        "tags": tags,
                        "body_pose_file": body_pose_file,
                        "hand_pose_file": hand_pose_file,
                    }
                phase_store.replace_document(active_profile=active, profiles=document)
            elif request.phases is not None:
                phase_store.replace(_phase_rows_from_input(list(request.phases)))
            else:
                raise HTTPException(
                    status_code=400,
                    detail="profiles or phases is required",
                )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OSError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _phases_response()

    @app.post("/api/command/apply", response_model=ApplyCommandResponse)
    def apply_command(request: ApplyCommandRequest) -> ApplyCommandResponse:
        ros_rt = ros()
        motion_started = time.perf_counter()
        try:
            error_code, error_msg = ros_rt.apply_joint_targets(
                request.target_joints,
                speed=request.speed,
                timeout_sec=settings.motion_timeout_sec,
            )
        except ValueError as exc:
            log.warning("Motion rejected before ROS call: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Motion apply failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        motion_ms = (time.perf_counter() - motion_started) * 1000.0

        ok = error_code == 0
        if ok:
            message = "Pose applied"
        elif error_msg:
            message = f"Motion failed:\n{error_msg}"
        else:
            message = "Motion failed"
        return ApplyCommandResponse(
            ok=ok,
            message=message,
            motion_error_code=error_code,
            motion_ms=motion_ms,
        )

    def _joint_motion() -> JointMotionController:
        ctrl = state.get("joint_motion")
        if not isinstance(ctrl, JointMotionController):
            raise HTTPException(status_code=503, detail="Joint motion unavailable")
        return ctrl

    @app.post("/api/motion/move-partial-waist", response_model=ApplyCommandResponse)
    def motion_move_partial_waist(
        request: MovePartialWaistRequest,
    ) -> ApplyCommandResponse:
        partial_file = str(request.partial_file or "").strip()
        pose_name = str(request.pose_name or "").strip()
        if not partial_file or not pose_name:
            raise HTTPException(
                status_code=400,
                detail="partial_file 및 pose_name이 필요합니다",
            )
        try:
            target_joints = waist_joints_from_partial(partial_file, pose_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target_joints:
            raise HTTPException(
                status_code=404,
                detail="partial 허리 pose를 찾을 수 없습니다",
            )
        yaw = target_joints.get("idx05_body_joint5")
        log.info(
            "partial waist move %s / %s → idx05=%.4f rad (5 joints)",
            partial_file,
            pose_name,
            float(yaw or 0),
        )
        motion_started = time.perf_counter()
        ctrl = _joint_motion()
        try:
            ctrl.start_move(dict(target_joints), speed=float(request.speed))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("partial waist move failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finished = ctrl.wait(timeout=125.0)
        motion_ms = (time.perf_counter() - motion_started) * 1000.0
        if not finished:
            return ApplyCommandResponse(
                ok=False,
                message="이동 시간이 초과되었습니다",
                motion_error_code=1,
                motion_ms=motion_ms,
            )
        return ApplyCommandResponse(
            ok=True,
            message="",
            motion_error_code=0,
            motion_ms=motion_ms,
        )

    @app.post("/api/motion/move", response_model=ApplyCommandResponse)
    def motion_move(request: ApplyCommandRequest) -> ApplyCommandResponse:
        if not request.target_joints:
            raise HTTPException(status_code=400, detail="No joint targets")
        motion_started = time.perf_counter()
        ctrl = _joint_motion()
        targets = dict(request.target_joints)
        if set(BODY_JOINTS) <= set(targets.keys()):
            log.info(
                "body move idx05=%.4f rad",
                float(targets.get("idx05_body_joint5", 0)),
            )
        try:
            ctrl.start_move(
                targets,
                speed=float(request.speed),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Motion move failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finished = ctrl.wait(timeout=125.0)
        motion_ms = (time.perf_counter() - motion_started) * 1000.0
        if not finished:
            return ApplyCommandResponse(
                ok=False,
                message="이동 시간이 초과되었습니다",
                motion_error_code=1,
                motion_ms=motion_ms,
            )
        return ApplyCommandResponse(
            ok=True,
            message="",
            motion_error_code=0,
            motion_ms=motion_ms,
        )

    @app.post("/api/motion/stop", response_model=StopMotionResponse)
    def motion_stop(request: StopMotionRequest = StopMotionRequest()) -> StopMotionResponse:
        motion_started = time.perf_counter()
        try:
            error_code, error_msg = _joint_motion().stop(speed=float(request.speed))
        except ValueError as exc:
            log.warning("Motion stop rejected: %s", exc)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            log.exception("Motion stop failed")
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        motion_ms = (time.perf_counter() - motion_started) * 1000.0
        ok = error_code == 0
        message = "관절 이동을 중지했습니다" if ok else (error_msg or "Stop failed")
        return StopMotionResponse(
            ok=ok,
            message=message,
            motion_error_code=error_code,
            motion_ms=motion_ms,
        )

    @app.get("/api/planner/partial-waist-poses", response_model=PartialWaistPosesResponse)
    def list_partial_waist_poses() -> PartialWaistPosesResponse:
        groups = [
            PartialWaistFileGroup(
                file=str(row["file"]),
                poses=[
                    PartialWaistPoseInfo(
                        name=str(p["name"]),
                        folder=str(p.get("folder") or ""),
                    )
                    for p in row.get("poses") or []
                ],
            )
            for row in list_waist_pose_catalog()
        ]
        return PartialWaistPosesResponse(
            directory=str(partial_body_poses_dir()),
            files=groups,
        )

    def _phase_row(profile: str, phase_id: str) -> tuple[str, dict[str, Any]]:
        """The profile name (active profile when empty) and the phase row with this id."""
        profile_name = str(profile or "").strip() or phase_store.active_profile()
        phase_row = next(
            (
                row
                for row in phase_store.phases_for(profile_name)
                if str(row.get("id") or "") == phase_id
            ),
            None,
        )
        if not isinstance(phase_row, dict):
            raise HTTPException(status_code=404, detail="Phase를 찾을 수 없습니다")
        return profile_name, phase_row

    def _phase_pose(profile: str, phase_id: str) -> tuple[dict[str, Any], dict[str, float]]:
        """The phase row and the joints of the pose configured for it."""
        profile_name, phase_row = _phase_row(profile, phase_id)
        pose_file = (
            str(phase_row.get("pose_file") or "").strip()
            or phase_store.body_pose_file_for(profile_name)
            or None
        )
        pose_name_value = str(phase_row.get("pose_name") or "").strip()
        joints = None
        if pose_name_value:
            joints = pose_catalog.joints_for(pose_name_value, file=pose_file)
        if not joints:
            joints = pose_catalog.joints_for_id(phase_id, file=pose_file)
        if not joints:
            raise HTTPException(
                status_code=404,
                detail="Phase pose에서 관절을 읽을 수 없습니다",
            )
        return phase_row, joints

    @app.get("/api/planner/phase-pose-joints", response_model=PhasePoseJointsResponse)
    def phase_pose_joints(profile: str = "", phase_id: str = "") -> PhasePoseJointsResponse:
        phase_key = str(phase_id or "").strip()
        if not phase_key:
            raise HTTPException(status_code=400, detail="phase_id가 필요합니다")
        phase_row, joints = _phase_pose(profile, phase_key)
        return PhasePoseJointsResponse(
            phase_id=phase_key,
            pose_name=str(phase_row.get("pose_name") or ""),
            joints=joints,
        )

    def _main_phase_number(row: dict[str, Any]) -> int | None:
        """The number of an integer phase (a Phase card); None for via-phases like 1.1."""
        try:
            number = float(row.get("number"))
        except (TypeError, ValueError):
            return None
        return round(number) if abs(number - round(number)) < 0.001 else None

    @app.post("/api/planner/task-logs/start", response_model=TaskPhaseLogStartResponse)
    def task_phase_log_start(request: TaskPhaseLogStartRequest) -> TaskPhaseLogStartResponse:
        """Create the log folder of a new Task run."""
        try:
            run_dir = task_phase_log.create_run_dir(
                task_logs_dir, task_phase_log.parse_client_time(request.at)
            )
        except (OSError, RuntimeError) as exc:
            raise HTTPException(
                status_code=500, detail=f"로그 폴더를 만들 수 없습니다: {exc}"
            ) from exc
        return TaskPhaseLogStartResponse(run=run_dir.name, directory=str(run_dir))

    @app.post("/api/planner/task-logs/phase", response_model=TaskPhaseLogPhaseResponse)
    def task_phase_log_phase(request: TaskPhaseLogPhaseRequest) -> TaskPhaseLogPhaseResponse:
        """Write the log file of the phase the Task has just entered."""
        run_dir = task_phase_log.resolve_run_dir(task_logs_dir, request.run)
        if run_dir is None:
            raise HTTPException(status_code=404, detail="Phase 로그 폴더가 없습니다")
        profile_name, phase_row = _phase_row(request.profile, request.phase_id.strip())
        number = _main_phase_number(phase_row)
        if number is None:
            raise HTTPException(status_code=400, detail="정수 Phase만 기록합니다")
        # Same name field width for every phase of the profile: all files share one layout.
        tokens = [
            task_phase_log.phase_name_token(row.get("description"), n)
            for row in phase_store.phases_for(profile_name)
            if (n := _main_phase_number(row)) is not None
        ]
        try:
            path, missing = task_phase_log.write_phase_log(
                run_dir,
                number=number,
                name=task_phase_log.phase_name_token(phase_row.get("description"), number),
                when=task_phase_log.parse_client_time(request.at),
                real={**current_joints(), **hand_joints()},
                openvla=request.openvla_joints,
                name_width=task_phase_log.phase_name_width(tokens),
            )
        except OSError as exc:
            raise HTTPException(
                status_code=500, detail=f"Phase 로그를 쓸 수 없습니다: {exc}"
            ) from exc
        return TaskPhaseLogPhaseResponse(file=path.name, path=str(path), missing=missing)

    @app.get("/api/planner/waist-joints", response_model=WaistJointsResponse)
    def resolve_waist_joints(
        mode: str = "",
        partial_file: str = "",
        pose_name: str = "",
        profile: str = "",
        phase_id: str = "",
    ) -> WaistJointsResponse:
        token = str(mode or "").strip().lower()
        if token in {"", "none", "skip"}:
            return WaistJointsResponse(joints={})
        if token == "partial":
            try:
                joints = waist_joints_from_partial(partial_file, pose_name)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            if not joints:
                raise HTTPException(
                    status_code=404,
                    detail="partial 허리 pose를 찾을 수 없습니다",
                )
            return WaistJointsResponse(joints=joints)
        if token == "phase":
            phase_key = str(phase_id or "").strip()
            if not phase_key:
                raise HTTPException(
                    status_code=400,
                    detail="Phase 연동 모드에는 OpenVLA 다음 Phase가 필요합니다",
                )
            _, all_joints = _phase_pose(profile, phase_key)
            waist = waist_joints_from_body_map(all_joints)
            if not waist:
                raise HTTPException(
                    status_code=404,
                    detail="Phase pose에 허리 관절(5)이 없습니다",
                )
            return WaistJointsResponse(joints=waist)
        raise HTTPException(status_code=400, detail=f"지원하지 않는 waist_mode: {mode}")

    def _task_rules_response() -> TaskPolicyRulesResponse:
        task_rules_store.ensure_file()
        doc = task_rules_store.read()
        active = str(doc.get("active_phase_profile") or "").strip()
        by_raw = doc.get("by_phase_profile") if isinstance(doc.get("by_phase_profile"), dict) else {}
        by_phase_profile: dict[str, TaskPhaseProfileTriggers] = {}
        for name, bucket in by_raw.items():
            key = str(name).strip()
            if not key or not isinstance(bucket, dict):
                continue
            triggers = [
                TaskPolicyRule.model_validate(row)
                for row in (bucket.get("triggers") or [])
                if isinstance(row, dict)
            ]
            by_phase_profile[key] = TaskPhaseProfileTriggers(triggers=triggers)
        rules: list[TaskPolicyRule] = []
        if active and active in by_phase_profile:
            rules = list(by_phase_profile[active].triggers)
        elif by_phase_profile:
            first = next(iter(by_phase_profile.values()))
            rules = list(first.triggers)
            active = next(iter(by_phase_profile))
        return TaskPolicyRulesResponse(
            file=str(task_rules_store.path),
            active_phase_profile=active,
            by_phase_profile=by_phase_profile,
            rules=rules,
            flow=TaskFlowSettings.model_validate(doc.get("flow") or {}),
        )

    @app.get("/api/planner/task-policy-rules", response_model=TaskPolicyRulesResponse)
    def list_task_policy_rules() -> TaskPolicyRulesResponse:
        return _task_rules_response()

    @app.put("/api/planner/task-policy-rules", response_model=TaskPolicyRulesResponse)
    def save_task_policy_rules(
        request: SaveTaskPolicyRulesRequest,
    ) -> TaskPolicyRulesResponse:
        try:
            if request.by_phase_profile is not None:
                by_out: dict[str, dict[str, object]] = {}
                for name, bucket in request.by_phase_profile.items():
                    key = str(name).strip()
                    if not key:
                        continue
                    by_out[key] = {
                        "triggers": [rule.model_dump() for rule in bucket.triggers]
                    }
                payload = {
                    "active_phase_profile": (request.active_phase_profile or "").strip(),
                    "by_phase_profile": by_out,
                    "flow": (
                        request.flow.model_dump()
                        if request.flow is not None
                        else task_rules_store.read().get("flow")
                    ),
                }
                task_rules_store.replace(payload)
            elif request.rules is not None:
                task_rules_store.replace_flat_rules(
                    [rule.model_dump() for rule in request.rules]
                )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="by_phase_profile 또는 rules가 필요합니다",
                )
        except OSError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return _task_rules_response()

    @app.get("/api/planner/continuous-tasks", response_model=ContinuousTasksResponse)
    def list_continuous_tasks() -> ContinuousTasksResponse:
        continuous_task_store.ensure_file()
        doc = continuous_task_store.read()
        profiles = [
            ContinuousTaskProfile.model_validate(row) for row in doc.get("profiles") or []
        ]
        return ContinuousTasksResponse(
            file=str(continuous_task_store.path),
            active_profile_id=str(doc.get("active_profile_id") or ""),
            profiles=profiles,
        )

    @app.put("/api/planner/continuous-tasks", response_model=ContinuousTasksResponse)
    def save_continuous_tasks(
        request: SaveContinuousTasksRequest,
    ) -> ContinuousTasksResponse:
        payload = {
            "active_profile_id": request.active_profile_id,
            "profiles": [p.model_dump() for p in request.profiles],
        }
        try:
            continuous_task_store.replace(payload)
        except OSError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        return ContinuousTasksResponse(
            file=str(continuous_task_store.path),
            active_profile_id=request.active_profile_id,
            profiles=request.profiles,
        )

    @app.post(
        "/api/planner/lerobot-chunk-check",
        response_model=LerobotChunkCheckResponse,
    )
    def lerobot_chunk_check(body: LerobotChunkCheckRequest) -> LerobotChunkCheckResponse:
        kwargs: dict[str, object] = {
            "action_chunk": body.action_chunk,
            "openvla_target_joints": dict(body.openvla_target_joints),
            "inferred_joints_by_part": dict(body.inferred_joints_by_part),
        }
        if body.part_abort_rad is not None:
            kwargs["part_abort_rad"] = float(body.part_abort_rad)
        try:
            result = analyze_lerobot_chunk_vs_openvla(**kwargs)  # type: ignore[arg-type]
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return LerobotChunkCheckResponse(**result)

    @app.post(
        "/api/planner/lerobot-live-gap",
        response_model=LerobotLiveGapResponse,
    )
    def lerobot_live_gap(body: LerobotLiveGapRequest) -> LerobotLiveGapResponse:
        live = policy_run.read_live_policy_targets()
        state = live.get("state") if live.get("available") else None
        result = compute_lerobot_live_gap(
            state if isinstance(state, dict) else None,
            dict(body.openvla_target_joints),
            inferred_joints_by_part=dict(body.inferred_joints_by_part),
        )
        return LerobotLiveGapResponse(**result)
