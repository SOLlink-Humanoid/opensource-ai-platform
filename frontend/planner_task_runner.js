/**
 * Task 흐름: OpenVLA 탐지 → 현재 Phase 결정 → Phase가 바뀌었으면 그 Phase 카드의
 * 동작을 차례대로 실행 → 다시 탐지. Stop, 실패, 또는 마지막 Phase 완료까지 반복한다.
 * 다시 탐지하는 시점은 LeRobot 움직임이 거의 멎었을 때, 그리고 Policy 실행 중 로봇이
 * 목표 자세에 수렴했을 때다. 수렴 후 OpenVLA로 다음 Phase를 보기 전에는 활성 YOLO 태그 중
 * 현재 Phase·다음 Phase에 설정한 전환 태그가 하나도 없으면 리커버리 자세와 OpenVLA 재판단을 한다.
 * 수렴은 팔과 손을 따로 본다: 양팔 각각의 관절 오차 합이 팔 수렴
 * 범위 이하이고, 양손 각각의 관절 오차 합이 손 수렴 범위 이하여야 한다 (자세에 손 값이 없거나
 * 로봇 손 관절값을 읽을 수 없으면 팔만 본다). 목표 자세는 OpenVLA가 출력한 다음 Phase에 설정한 자세이며
 * (OpenVLA가 추론한 관절값은 쓰지 않는다), 양팔이 수렴 범위 안에 있는 동안에는 OpenVLA가
 * 다른 Phase를 출력할 때까지 REDETECT_GAP_MS 간격으로 계속 탐지한다.
 * 완료: OpenVLA가 출력한 다음 Phase가 프로필의 마지막 Phase이고, 양팔이 그 Phase에 설정한
 * 자세의 수렴 범위 안으로 들어오면 Task를 끝낸다.
 * Phase 로그: Task마다 새 로그 폴더를 만들고, 각 Phase에 처음 들어가는 순간(마지막 Phase는
 * 그 자세에 수렴해 Task가 끝나는 순간) 그 Phase의 로그 파일을 하나씩 남긴다.
 */

import { formatOpenvlaResultPhaseText } from "./openvla_phase_display.js";
import {
  executeTaskRuleActions,
  ruleHasRunnableActions,
  ruleInterruptsRunningPolicy,
} from "./planner_task_actions.js";
import {
  TARGET_POSE_IGNORED_JOINTS,
  formatPoseRange,
  formatTargetPoseErrors,
  lastPhaseRow,
  poseHasHandJoints,
  poseWithinRange,
  advanceTagNamesForNextPhase,
  phaseAdvanceYoloGateSatisfied,
  recoveryConfigured,
  resolveTaskPhase,
  targetPoseErrors,
  taskPhaseLabel,
} from "./planner_task_flow.js";
import {
  finishTaskFileLog,
  logTaskFileOpenvlaInfer,
  logTaskFilePhaseActions,
  startTaskFileLog,
} from "./planner_task_file_log.js";
import { appendPlannerTaskLog } from "./planner_task_log.js";
import { findPhaseCard } from "./planner_task_match.js";
import {
  clearRuntimePhaseProfileForTask,
  getEffectivePlannerRules,
  getPlannerTaskFlowSettings,
  initPlannerTaskRulesCache,
  policyDisplayName,
  setPlannerCurrentPhase,
  setPlannerRunningAction,
  setRuntimePhaseProfileForTask,
} from "./planner_task_settings.js";
import { applyTaskWaistStep } from "./planner_task_waist.js";

const POLL_MS = 250;
const POLICY_STOP_WAIT_MS = 10_000;
const POLICY_START_GRACE_MS = 3_000;
const POLICY_PUBLISH_WAIT_MS = 180_000;
const JOINT_READ_FAIL_LIMIT = 20;
const MIN_SPEED_SAMPLE_MS = 50;
/** 탐지가 끝난 뒤 다음 탐지까지 두는 최소 간격 (새 Policy를 시작한 경우는 최소 실행 시간을 따른다). */
const REDETECT_GAP_MS = 2_000;
/** Policy 시작 자세에서 이만큼 움직여야 "관절값이 변하고 있다"고 본다 (rad). */
const TARGET_MOVE_MIN_RAD = 0.02;

/** Task를 끝내야 하는 실패. 메시지가 그대로 작업 로그에 남는다. */
class TaskFailure extends Error {}

let deps = null;
let taskRun = idleTaskRun();

/**
 * goal: OpenVLA가 마지막으로 출력한 다음 Phase와 그 Phase에 설정한 자세
 *   { key: Phase id, label, joints | null }. 수렴 감시의 목표다.
 * policyId: 이 Task가 실행해 둔 LeRobot Policy ("" = 없음).
 * targetWatch: 실행 중인 Policy의 목표 자세 수렴 감시 (없으면 null).
 * watchedGoalKey: 수렴 감시를 마지막으로 건 목표 Phase. 목표가 바뀔 때만 새로 건다.
 * poseJoints: Phase id → 그 Phase에 설정한 자세의 관절값 (읽지 못했으면 null).
 * handNoticed: 로봇 손 관절값을 읽을 수 없다고 이미 알렸는지 (Task마다 한 번).
 * finish: 프로필의 마지막 Phase와 그 자세 { key, row, label, joints | null, away }. 첫 탐지 때
 *   정한다 (undefined = 아직 정하지 않음, null = 마지막 Phase 없음). away 는 이 Task 동안
 *   양팔이 그 자세의 수렴 범위 밖에 있었던 적이 있는지다: 시작 자세와 마지막 Phase 자세가
 *   같은 프로필에서, 출발하기도 전에 완료로 보지 않기 위한 것이다.
 */
function idleTaskRun() {
  return {
    active: false,
    abort: null,
    waistMoving: false,
    goal: null,
    policyId: "",
    targetWatch: null,
    watchedGoalKey: "",
    poseJoints: new Map(),
    finish: undefined,
    handNoticed: false,
  };
}

export function setPlannerTaskRunnerDeps(d) {
  deps = d && typeof d === "object" ? d : null;
}

export function isPlannerTaskRunning() {
  return taskRun.active;
}

/**
 * 흐름을 끊고 로봇을 바로 멈춘다: 실행 중인 LeRobot Policy 중지, 진행 중인 허리 이동 중지.
 * 흐름이 풀려나기를 기다리지 않는다 (허리 이동 요청은 끝날 때까지 돌아오지 않는다).
 */
export async function stopPlannerTask(reason = "사용자 중지") {
  if (!taskRun.active || taskRun.abort?.signal.aborted) return;
  taskRun.abort.abort();
  appendPlannerTaskLog(reason, { level: "err" });
  const jobs = [deps.lerobotPolicyStop({ silent: true, force: true })];
  if (taskRun.waistMoving) jobs.push(deps.apiPost("/api/motion/stop", {}));
  const [policyStop] = await Promise.allSettled(jobs);
  if (policyStop.status === "rejected" || policyStop.value === false) {
    appendPlannerTaskLog("LeRobot Policy 중지 요청 실패 — LeRobot 탭에서 상태를 확인하세요", {
      level: "err",
    });
  }
}

function requireDeps() {
  if (!deps?.api || !deps?.apiPost) {
    throw new Error("Task runner가 초기화되지 않았습니다");
  }
}

function throwIfAborted(signal) {
  if (signal.aborted) throw new DOMException("aborted", "AbortError");
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal.aborted) {
      reject(new DOMException("aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("aborted", "AbortError"));
      },
      { once: true }
    );
  });
}

/** null = 상태를 읽지 못함. */
async function policyStatus() {
  try {
    return await deps.api("/api/lerobot/policies/status");
  } catch {
    return null;
  }
}

/** LeRobot이 마지막으로 내보낸 명령 상태. 없으면 null. */
async function policyLiveState() {
  try {
    const live = await deps.api("/api/lerobot/policies/live-targets");
    return live?.available && live.state ? live.state : null;
  } catch {
    return null;
  }
}

async function stopRunningPolicy(signal, why) {
  // 수렴 감시는 Policy와 함께 끝난다.
  taskRun.targetWatch = null;
  taskRun.policyId = "";
  const before = await policyStatus();
  if (before && !before.running) return;
  appendPlannerTaskLog(`LeRobot Policy 중지 (${why})`);
  await deps.lerobotPolicyStop({ silent: true });
  const deadline = Date.now() + POLICY_STOP_WAIT_MS;
  for (;;) {
    const now = await policyStatus();
    if (now && !now.running) return;
    if (Date.now() >= deadline) {
      throw new TaskFailure("LeRobot Policy가 중지되지 않았습니다");
    }
    await sleep(POLL_MS, signal);
  }
}

function policyMotionSpeedFromStep(step) {
  const raw = Number(step?.motion_speed);
  if (!Number.isFinite(raw)) return 0.01;
  return Math.min(0.05, Math.max(0.002, raw));
}

/** @returns gate: 이 Policy의 움직임 감시에 필요한 정보. 시작 실패 시 null. */
async function startPolicy(policyId, step, signal) {
  const label = policyDisplayName(policyId);
  const motionSpeed = policyMotionSpeedFromStep(step);
  const status = await policyStatus();
  if (status?.running && String(status.policy || "") === policyId) {
    appendPlannerTaskLog(`LeRobot Policy 이미 실행 중 — 그대로 유지: ${label}`, { level: "ok" });
    taskRun.policyId = policyId;
    return { policyId, alreadyRunning: true };
  }
  await stopRunningPolicy(signal, "다음 Policy로 교체");
  await deps.lerobotSessionStarted?.();
  throwIfAborted(signal);
  const before = await policyLiveState();
  const startState = await readJointState();
  const started = await deps.lerobotPolicyPlay(policyId, {
    silent: true,
    motionSpeed,
  });
  if (signal.aborted) {
    // 시작 요청이 나가 있는 동안 Stop이 눌렸다: 방금 뜬 Policy를 남겨 두지 않는다.
    await deps.lerobotPolicyStop({ silent: true });
    throwIfAborted(signal);
  }
  if (!started) {
    appendPlannerTaskLog(`LeRobot Policy 시작 실패: ${label}`, { level: "err" });
    return null;
  }
  appendPlannerTaskLog(
    `LeRobot Policy 시작: ${label} (동작 속도 ${motionSpeed} rad/tick)`,
    { level: "ok" }
  );
  taskRun.policyId = policyId;
  armTargetWatch(startState);
  return {
    policyId,
    alreadyRunning: false,
    startedAt: Date.now(),
    baselineStamp: before?.timestamp ?? null,
  };
}

/**
 * Phase에 설정한 자세의 관절값. 읽을 수 없으면 null (Phase마다 한 번만 알린다).
 * consequence: 읽지 못했을 때 로그에 덧붙이는, 그래서 무엇을 못 하게 되는지.
 */
async function phasePoseJoints(
  row,
  consequence = "이 Phase가 목표인 동안은 움직임이 멎을 때만 다시 탐지합니다"
) {
  const run = taskRun;
  const phaseId = String(row.id || "");
  if (run.poseJoints.has(phaseId)) return run.poseJoints.get(phaseId);
  let joints = null;
  let why = "설정한 자세에 관절값이 없습니다";
  try {
    const params = new URLSearchParams({
      profile: deps.getOpenvlaInferenceProfileName?.() || "",
      phase_id: phaseId,
    });
    const body = await deps.api(`/api/planner/phase-pose-joints?${params}`);
    if (body?.joints && Object.keys(body.joints).length) joints = body.joints;
  } catch (err) {
    why = String(err?.message || err);
    if (why === "Not Found") why = "자세 조회 API 없음 — 백엔드를 재시작했는지 확인하세요";
  }
  run.poseJoints.set(phaseId, joints);
  if (!joints) {
    appendPlannerTaskLog(
      `${taskPhaseLabel(row)}에 설정한 자세를 읽을 수 없습니다 (${why}) — ${consequence}`,
      { level: "err" }
    );
  }
  return joints;
}

/** OpenVLA가 출력한 다음 Phase를 수렴 목표로 삼는다. */
async function setGoalPhase(row) {
  const run = taskRun;
  const key = String(row.id || "");
  if (run.goal?.key === key) return;
  run.goal = { key, label: taskPhaseLabel(row), joints: await phasePoseJoints(row) };
}

/** 첫 탐지 때 프로필의 마지막 Phase와 그 자세를 정해 둔다 (Task 완료 판정에 쓴다). */
async function ensureFinishPhase(phaseRows) {
  const run = taskRun;
  if (run.finish !== undefined) return;
  const row = lastPhaseRow(phaseRows);
  if (!row) {
    run.finish = null;
    return;
  }
  const label = taskPhaseLabel(row);
  const joints = await phasePoseJoints(
    row,
    "마지막 Phase 자세에 도달해도 Task가 스스로 끝나지 않습니다 (Stop으로 종료)"
  );
  run.finish = { key: String(row.id || ""), row, label, joints, away: false };
  if (!joints) return;
  const flow = getPlannerTaskFlowSettings();
  const range = formatPoseRange(flow, poseHasHandJoints(joints));
  appendPlannerTaskLog(
    `마지막 Phase: ${label} — OpenVLA 다음 Phase가 이 Phase이고 그 자세와의 오차가 ` +
      `${range}가 되면 Task를 종료합니다`
  );
}

/**
 * 목표 자세와 지금 로봇 자세의 팔·손 오차. 자세에 손 값이 있는데 로봇 손 관절값을 읽지
 * 못하면 손은 빼고 팔만 보며, 그 사실을 Task마다 한 번 알린다.
 */
function poseErrorsNow(target, state) {
  const errors = targetPoseErrors(target, { ...state.positions, ...state.hands });
  if (errors && errors.hands == null && !taskRun.handNoticed && poseHasHandJoints(target)) {
    taskRun.handNoticed = true;
    appendPlannerTaskLog(
      "로봇의 손 관절값을 읽을 수 없어 손은 보지 않고 팔만 봅니다 — " +
        "백엔드를 재시작했는지 확인하세요",
      { level: "err" }
    );
  }
  return errors;
}

/**
 * 실행 중인 Policy에 목표 자세 수렴 감시를 건다. 목표는 지금의 목표 Phase에 설정한 자세다.
 * 감시는 목표 Phase가 바뀌거나 Policy가 멈출 때까지 유지된다.
 */
function armTargetWatch(startState) {
  const goal = taskRun.goal;
  taskRun.targetWatch = null;
  taskRun.watchedGoalKey = goal?.key ?? "";
  if (!goal?.joints) return;
  const errors = startState ? poseErrorsNow(goal.joints, startState) : null;
  if (startState && !errors) {
    appendPlannerTaskLog(`${goal.label}에 설정한 자세에 팔 관절이 없어 목표 자세 수렴은 보지 않습니다`);
    return;
  }
  taskRun.targetWatch = {
    label: goal.label,
    target: goal.joints,
    // 팔·손을 합친 시작 자세: Policy가 관절을 움직이기 시작했는지 볼 때 쓴다.
    start: startState ? { ...startState.positions, ...startState.hands } : null,
    moved: false,
    hits: 0,
    handWaitNoted: false,
  };
  const range = formatPoseRange(
    getPlannerTaskFlowSettings(),
    errors ? errors.hands != null : poseHasHandJoints(goal.joints)
  );
  appendPlannerTaskLog(
    `목표 자세: ${goal.label} (지금 ${formatTargetPoseErrors(errors)}) — ` +
      `${range}인 동안 Phase가 바뀔 때까지 다시 탐지합니다`
  );
}

/** 목표 Phase가 바뀌었는데 Policy가 그대로 실행 중이면 새 목표로 수렴 감시를 다시 건다. */
async function followGoalChange() {
  const goal = taskRun.goal;
  if (!taskRun.policyId || !goal || goal.key === taskRun.watchedGoalKey) return;
  armTargetWatch(await readJointState());
}

/** 방금 시작한 Policy가 실제로 명령을 내기 시작할 때까지 기다린다. */
async function waitPolicyPublishing(gate, signal) {
  const deadline = gate.startedAt + POLICY_PUBLISH_WAIT_MS;
  for (;;) {
    throwIfAborted(signal);
    const live = await policyLiveState();
    if (live && live.timestamp !== gate.baselineStamp && Number(live.publish_tick) > 0) return;
    const status = await policyStatus();
    if (status && !status.running && Date.now() - gate.startedAt > POLICY_START_GRACE_MS) {
      throw new TaskFailure("LeRobot Policy가 명령을 내기 전에 종료되었습니다");
    }
    if (Date.now() >= deadline) {
      throw new TaskFailure(
        `LeRobot Policy가 ${POLICY_PUBLISH_WAIT_MS / 1000}초 동안 명령을 내지 않았습니다`
      );
    }
    await sleep(POLL_MS, signal);
  }
}

function maxJointDelta(prev, next) {
  let max = 0;
  for (const [name, value] of Object.entries(next)) {
    const before = Number(prev[name]);
    const after = Number(value);
    if (!Number.isFinite(before) || !Number.isFinite(after)) continue;
    max = Math.max(max, Math.abs(after - before));
  }
  return max;
}

/**
 * 로봇의 지금 관절값 { positions: 허리·머리·양팔, hands: 양손 }. 손을 읽지 못하면 hands 는
 * 빈 객체다. 움직임 속도(정지 판정)는 positions 로만 본다. 읽지 못하면 null.
 */
async function readJointState() {
  try {
    const body = await deps.api("/api/joints?hands=1");
    const positions = body?.positions;
    if (positions && typeof positions === "object" && Object.keys(positions).length) {
      const hands = body.hands && typeof body.hands === "object" ? body.hands : {};
      return { positions, hands };
    }
  } catch {
    /* 아래에서 실패로 센다 */
  }
  return null;
}

async function readJointPositions() {
  return (await readJointState())?.positions ?? null;
}

/**
 * 다음 탐지 시점까지 기다린다. 아래 중 먼저 오는 쪽으로 돌아온다.
 *  - 정지: 가장 빠른 관절의 속도가 기준보다 느린 상태가 유지 시간만큼 이어진다.
 *  - 수렴 (watchTarget 일 때만): 실행 중인 Policy가 관절을 움직였고, 목표 자세(목표 Phase에
 *    설정한 자세)와의 오차가 팔·손 모두 수렴 범위 이하다 (poseWithinRange). 범위 안에 있는
 *    동안은 부를 때마다 다시 일어나므로, 부르는 쪽이 minGapMs 로 탐지 간격을 둔다.
 *  - 완료 (watchTarget 일 때만): 목표 Phase가 프로필의 마지막 Phase이고, 양팔이 이 Task 동안
 *    그 자세의 팔 수렴 범위 밖에 있은 적이 있으며, 지금 팔·손 모두 수렴 범위 안이다.
 *    기다리는 시간 없이 바로 돌아온다.
 * gate 가 방금 시작한 Policy이면 명령이 나오기 시작하고 최소 실행 시간이 지난 뒤에만,
 * 아니면 minGapMs 가 지난 뒤에만 돌아온다.
 * @returns {Promise<{ reason: "still", speed: number } |
 *   { reason: "converged", errors: object, label: string, first: boolean } |
 *   { reason: "finished", errors: object, label: string }>}
 */
async function waitForRedetect(signal, { gate = null, minGapMs = 0, watchTarget = false } = {}) {
  const flow = getPlannerTaskFlowSettings();
  let notBefore = Date.now() + minGapMs;
  if (gate && !gate.alreadyRunning) {
    await waitPolicyPublishing(gate, signal);
    notBefore = Date.now() + flow.policy_min_run_sec * 1000;
  }
  let prev = null;
  let prevAt = 0;
  let stillSince = null;
  let failures = 0;
  for (;;) {
    throwIfAborted(signal);
    const state = await readJointState();
    const positions = state?.positions;
    const now = Date.now();
    if (!state) {
      failures += 1;
      if (failures >= JOINT_READ_FAIL_LIMIT) {
        throw new TaskFailure("로봇 관절 상태를 읽을 수 없습니다");
      }
    } else {
      failures = 0;
      const finish = taskRun.finish;
      const finishErrors = finish?.joints ? poseErrorsNow(finish.joints, state) : null;
      if (finishErrors) {
        if (finishErrors.arms > flow.converge_error_rad) {
          finish.away = true;
        } else if (
          watchTarget &&
          finish.away &&
          taskRun.goal?.key === finish.key &&
          poseWithinRange(finishErrors, flow)
        ) {
          return { reason: "finished", errors: finishErrors, label: finish.label };
        }
      }
      const watch = watchTarget ? taskRun.targetWatch : null;
      if (watch) {
        const joints = { ...positions, ...state.hands };
        watch.start ??= joints;
        watch.moved ||= maxJointDelta(watch.start, joints) >= TARGET_MOVE_MIN_RAD;
        const errors = poseErrorsNow(watch.target, state);
        if (watch.moved && now >= notBefore && poseWithinRange(errors, flow)) {
          watch.hits += 1;
          return { reason: "converged", errors, label: watch.label, first: watch.hits === 1 };
        }
        if (errors && errors.arms <= flow.converge_error_rad && !watch.handWaitNoted) {
          // 팔은 범위 안인데 손이 아직 다르다: 목표마다 한 번 알린다 (손 범위를 정할 때 참고).
          watch.handWaitNoted = true;
          appendPlannerTaskLog(
            `${watch.label} 자세: 팔은 수렴 범위 안, 손이 범위 밖 ` +
              `(${formatTargetPoseErrors(errors)}) — 손까지 범위 안이 되면 다시 탐지합니다`
          );
        }
      }
      if (prev && now - prevAt >= MIN_SPEED_SAMPLE_MS) {
        const speed = maxJointDelta(prev, positions) / ((now - prevAt) / 1000);
        if (speed < flow.still_speed_rad_s) {
          if (stillSince == null) stillSince = prevAt;
          if (now >= notBefore && now - stillSince >= flow.still_hold_sec * 1000) {
            return { reason: "still", speed };
          }
        } else {
          stillSince = null;
        }
      }
      prev = positions;
      prevAt = now;
    }
    await sleep(POLL_MS, signal);
  }
}

/**
 * OpenVLA 탐지 1회: 결과를 화면에 반영하고, 출력된 다음 Phase에 설정한 자세를 수렴 목표로
 * 삼는다. Phase를 해석할 수 없는 결과면 목표는 그대로 둔다.
 */
async function detect(signal) {
  throwIfAborted(signal);
  const openvla = await deps.runOpenvlaInferCore();
  deps.renderPlannerAfterOpenvla?.(openvla);
  throwIfAborted(signal);
  if (openvla?.error) throw new TaskFailure(`OpenVLA 오류: ${openvla.error}`);
  const phaseRows = deps.getOpenvlaInferencePhaseRows?.() || [];
  await ensureFinishPhase(phaseRows);
  const resolved = resolveTaskPhase(openvla, phaseRows);
  if (resolved.predictedRow) {
    await setGoalPhase(resolved.predictedRow);
    throwIfAborted(signal);
  }
  await logTaskFileOpenvlaInfer(deps.apiPost, {
    openvla,
    phaseRows,
    resolved,
    policyLabelFn: deps.policyDisplayName,
  });
  return { openvla, phaseRows, resolved };
}

async function moveWaist(step, rule, signal) {
  // 허리는 플랫폼이 직접 움직인다. LeRobot Policy와 동시에 명령하지 않는다.
  await stopRunningPolicy(signal, "허리 이동 전");
  throwIfAborted(signal);
  taskRun.waistMoving = true;
  try {
    // readJoints 를 넘기면 허리가 실제로 목표에 도달했을 때만 성공으로 돌아온다.
    const res = await applyTaskWaistStep(step, rule, {
      apiPost: deps.apiPost,
      readJoints: readJointPositions,
      signal,
    });
    return res?.ok === true;
  } catch (err) {
    if (err?.name === "AbortError") throw err;
    appendPlannerTaskLog(`허리 이동 실패: ${err?.message || err}`, { level: "err" });
    return false;
  } finally {
    taskRun.waistMoving = false;
  }
}

function actionHooks(signal) {
  return {
    onStep: (step) => setPlannerRunningAction(step?.id || ""),
    moveWaist: (step, rule) => moveWaist(step, rule, signal),
    applySection: (section) => deps.applyOpenvlaSection(section),
    inferOpenvla: async () => {
      // 새 Adapter의 결과로 목표 Phase(수렴 목표)를 갱신한다. 현재 Phase는 다음 탐지에서 정한다.
      const { openvla, phaseRows } = await detect(signal);
      const text = predictedPhaseText(openvla, phaseRows);
      appendPlannerTaskLog(`OpenVLA Adapter 변경 후 탐지 — 다음 Phase: ${text || "해석 불가"}`, {
        level: "ok",
      });
      return true;
    },
    startPolicy: (policyId, step) => startPolicy(policyId, step, signal),
    finishPolicy: async (gate) => {
      appendPlannerTaskLog("LeRobot 움직임이 멎으면 다음 동작으로 넘어갑니다");
      const { speed } = await waitForRedetect(signal, { gate });
      appendPlannerTaskLog(`움직임 거의 없음 (${speed.toFixed(4)} rad/s)`, { level: "ok" });
      await stopRunningPolicy(signal, "다음 동작으로 진행");
    },
  };
}

/** 새 현재 Phase 카드의 동작을 실행한다. @returns 마지막에 시작한 Policy의 gate 또는 null */
async function runPhaseActions(phase, signal) {
  const rule = findPhaseCard(getEffectivePlannerRules(), phase.id);
  if (!rule || !ruleHasRunnableActions(rule)) {
    appendPlannerTaskLog(`${taskPhaseLabel(phase)} — 설정된 동작 없음 (지금 상태 유지)`);
    await logTaskFilePhaseActions(deps.apiPost, phase, rule, deps.policyDisplayName);
    return null;
  }
  await logTaskFilePhaseActions(deps.apiPost, phase, rule, deps.policyDisplayName);
  if (ruleInterruptsRunningPolicy(rule)) {
    // 허리 이동·Adapter 변경이 있는 카드: 실행 중인 Policy를 바로 멈추고 시작한다.
    await stopRunningPolicy(signal, "이 Phase의 동작 실행 전");
    throwIfAborted(signal);
  }
  const result = await executeTaskRuleActions(rule, { signal, hooks: actionHooks(signal) });
  if (!result.ok) {
    throw new TaskFailure(`${taskPhaseLabel(phase)} 동작 실패`);
  }
  appendPlannerTaskLog(`${taskPhaseLabel(phase)} 동작 완료`, { level: "ok" });
  return result.gate;
}

function predictedPhaseText(openvla, phaseRows) {
  const formatted = formatOpenvlaResultPhaseText(openvla, phaseRows);
  return formatted && !formatted.error ? formatted.text : "";
}

function activeYoloTags() {
  const tags = deps.getYoloActiveTags?.();
  return Array.isArray(tags) ? tags : [];
}

async function fetchRecoveryPoseJoints(flow) {
  const params = new URLSearchParams({
    pose_file: flow.recovery_pose_file,
    pose_name: flow.recovery_pose_name,
  });
  const body = await deps.api(`/api/planner/full-body-pose-joints?${params}`);
  if (body?.joints && Object.keys(body.joints).length) return body.joints;
  return null;
}

/**
 * 수렴 후 YOLO 태그가 부족하면 리커버리 자세로 이동하고 OpenVLA로 Phase·동작을 다시 잡는다.
 * @returns {Promise<boolean>} 리커버리 흐름을 탔으면 true
 */
async function maybeRecoverAfterConverge(signal, { phaseKey }) {
  const flow = getPlannerTaskFlowSettings();
  if (!recoveryConfigured(flow)) return false;

  const rules = getEffectivePlannerRules();
  const currentRule = findPhaseCard(rules, phaseKey);
  const goalKey = taskRun.goal?.key || "";
  const goalRule = findPhaseCard(rules, goalKey);
  const sectionAdapterTags = deps.getOpenvlaAdapterTagsForPhaseRule?.(currentRule) || [];
  const advanceTags = advanceTagNamesForNextPhase({
    currentRule,
    goalRule,
    sectionAdapterTags,
    flow,
  });
  const tags = activeYoloTags();
  if (phaseAdvanceYoloGateSatisfied({ advanceTags, activeTags: tags })) return false;

  const required = advanceTags.length ? advanceTags.join(", ") : "(조건 없음 — 검사 생략)";
  const active = tags.length ? tags.join(", ") : "(없음)";
  appendPlannerTaskLog(
    `수렴 후 다음 Phase 전환용 YOLO 태그 없음 (기대 태그 중 활성: ${required} / 활성 태그: ${active}) — ` +
      "리커버리 자세로 이동합니다",
    { level: "err" }
  );
  await stopRunningPolicy(signal, "리커버리");
  throwIfAborted(signal);

  const joints = await fetchRecoveryPoseJoints(flow);
  if (!joints) {
    throw new TaskFailure("리커버리 자세를 읽을 수 없습니다");
  }
  const res = await deps.apiPost("/api/motion/move", {
    target_joints: joints,
    speed: flow.recovery_speed,
  });
  if (!res?.ok) {
    throw new TaskFailure(res?.message || "리커버리 자세 이동 실패");
  }
  appendPlannerTaskLog(
    `리커버리 자세 도착 (${flow.recovery_pose_file} · ${flow.recovery_pose_name}) — OpenVLA로 Phase를 다시 판단합니다`,
    { level: "ok" }
  );

  taskRun.targetWatch = null;
  taskRun.policyId = "";
  const { openvla, phaseRows, resolved } = await detect(signal);
  const profile = deps.getOpenvlaInferenceProfileName?.() || "";
  const nextKey = resolved.current ? String(resolved.current.id) : "";
  setPlannerCurrentPhase(profile, nextKey);
  const text = predictedPhaseText(openvla, phaseRows);
  let gate = null;
  if (resolved.current) {
    appendPlannerTaskLog(`OpenVLA 재판단 — 현재 Phase: ${taskPhaseLabel(resolved.current)}`, { level: "ok" });
    appendPlannerTaskLog(`OpenVLA 다음 Phase: ${text || "—"}`, { level: "info" });
    gate = await runPhaseActions(resolved.current, signal);
  } else {
    appendPlannerTaskLog(
      `OpenVLA 재판단 — 현재 Phase 없음 (다음 Phase: ${text || "—"})`,
      { level: "info" }
    );
  }
  return {
    phaseKey: nextKey,
    phaseLabel: resolved.current ? taskPhaseLabel(resolved.current) : "",
    predictedText: text,
    gate,
  };
}

async function runFlow(signal) {
  /** undefined = 아직 탐지 전, "" = 현재 Phase 없음 */
  let phaseKey;
  let phaseLabel = "";
  let predictedText = null;
  let repeats = 0;

  if (TARGET_POSE_IGNORED_JOINTS.length) {
    appendPlannerTaskLog(
      `목표 자세 오차 계산에서 제외한 관절: ${TARGET_POSE_IGNORED_JOINTS.join(", ")}`
    );
  }
  for (;;) {
    const { openvla, phaseRows, resolved } = await detect(signal);
    const text = predictedPhaseText(openvla, phaseRows);
    const nextKey = resolved.current ? String(resolved.current.id) : "";
    let gate = null;

    if (resolved.predictedNumber == null) {
      // 해석할 수 없는 결과로는 Phase를 바꾸지 않는다.
      if (predictedText !== "") {
        appendPlannerTaskLog("OpenVLA Phase 결과를 해석할 수 없습니다 — 다시 탐지합니다", {
          level: "err",
        });
      }
      predictedText = "";
    } else if (nextKey !== phaseKey) {
      // 첫 번째 "변화 없음"은 이미 로그에 남겼다.
      if (repeats > 1) appendPlannerTaskLog(`(같은 Phase로 ${repeats - 1}회 더 탐지)`);
      repeats = 0;
      appendPlannerTaskLog(`OpenVLA 다음 Phase: ${text}`, { level: "ok" });
      const from = phaseKey === undefined ? "" : `${phaseLabel || "없음"} → `;
      phaseKey = nextKey;
      predictedText = text;
      if (resolved.current) {
        phaseLabel = taskPhaseLabel(resolved.current);
        appendPlannerTaskLog(`현재 Phase: ${from}${phaseLabel}`, { level: "ok" });
        throwIfAborted(signal);
        gate = await runPhaseActions(resolved.current, signal);
      } else {
        phaseLabel = "";
        appendPlannerTaskLog(
          `현재 Phase: ${from}없음 (다음 Phase가 첫 Phase) — 실행할 동작 없음`
        );
      }
    } else if (text !== predictedText) {
      predictedText = text;
      appendPlannerTaskLog(`OpenVLA 다음 Phase: ${text} (현재 ${phaseLabel || "Phase 없음"} 유지)`);
    } else {
      if (repeats === 0) {
        appendPlannerTaskLog("Phase 변화 없음 — 움직임이 멎거나 목표 자세 수렴 범위 안에 있는 동안 계속 탐지합니다");
      }
      repeats += 1;
    }

    await followGoalChange();
    const wake = await waitForRedetect(signal, {
      gate,
      minGapMs: REDETECT_GAP_MS,
      watchTarget: true,
    });
    if (wake.reason === "finished") {
      appendPlannerTaskLog(
        `마지막 ${wake.label} 자세에 수렴 (${formatTargetPoseErrors(wake.errors)}) — ` +
          "마지막 Phase까지 마쳤습니다",
        { level: "ok" }
      );
      await stopRunningPolicy(signal, "마지막 Phase 완료");
      return;
    }
    if (wake.reason === "converged") {
      const errors = formatTargetPoseErrors(wake.errors);
      appendPlannerTaskLog(
        wake.first
          ? `${wake.label} 자세에 수렴 (${errors}) — OpenVLA가 다시 탐지합니다`
          : `${wake.label} 자세 수렴 범위 안 (${errors}) — 다시 탐지합니다`,
        { level: wake.first ? "ok" : "info" }
      );
      const recovery = await maybeRecoverAfterConverge(signal, { phaseKey });
      if (recovery) {
        phaseKey = recovery.phaseKey;
        phaseLabel = recovery.phaseLabel;
        predictedText = recovery.predictedText;
        gate = recovery.gate;
        repeats = 0;
        continue;
      }
    }
  }
}

/**
 * Stop, 실패, 또는 마지막 Phase 완료까지 흐름을 돌린다. 끝날 때 실행 중인 LeRobot Policy를
 * 중지한다. completed 는 마지막 Phase 자세에 수렴해서 스스로 끝났을 때만 true 다.
 * @returns {Promise<{ aborted: boolean, failure: string, completed: boolean }>}
 */
export async function runPlannerTaskFlow() {
  requireDeps();
  if (taskRun.active) {
    return { aborted: false, failure: "이전 Task를 아직 정리하는 중입니다", completed: false };
  }
  const abort = new AbortController();
  taskRun = { ...idleTaskRun(), active: true, abort };
  let failure = "";
  let completed = false;
  try {
    await initPlannerTaskRulesCache();
    const profile = deps.getOpenvlaInferenceProfileName?.() || "";
    setRuntimePhaseProfileForTask(profile);
    await startTaskFileLog(deps.apiPost, { profile });
    await runFlow(abort.signal);
    completed = true;
  } catch (err) {
    if (err?.name !== "AbortError") {
      failure = err instanceof TaskFailure ? err.message : `Task 오류: ${err?.message || err}`;
    }
  } finally {
    setPlannerRunningAction("");
    clearRuntimePhaseProfileForTask();
    try {
      await deps.lerobotPolicyStop({ silent: true, force: true });
    } catch {
      /* 이미 멈춰 있음 */
    }
    taskRun = idleTaskRun();
    await deps.lerobotPolicyLoad?.();
  }
  const aborted = abort.signal.aborted;
  let outcome = "failed";
  if (aborted) outcome = "stopped";
  else if (completed && !failure) outcome = "completed";
  await finishTaskFileLog(deps.apiPost, outcome, failure || "");
  return { aborted, failure, completed: completed && !aborted };
}
