/**
 * Task 흐름: OpenVLA 탐지 → 현재 Phase 결정 → Phase가 바뀌었으면 그 Phase 카드의
 * 동작을 차례대로 실행 → 다시 탐지. Stop까지 반복한다.
 * 다시 탐지하는 시점은 LeRobot 움직임이 거의 멎었을 때, 그리고 Policy를 시작한 뒤
 * 양팔이 그 Policy를 시작시킨 탐지의 목표 자세에 수렴했을 때(Policy 시작마다 한 번)이다.
 */

import { formatOpenvlaResultPhaseText } from "./openvla_phase_display.js";
import { executeTaskRuleActions, ruleHasRunnableActions } from "./planner_task_actions.js";
import {
  armTargetErrors,
  formatArmTargetErrors,
  resolveTaskPhase,
  taskPhaseLabel,
} from "./planner_task_flow.js";
import { appendPlannerTaskLog } from "./planner_task_log.js";
import { findPhaseCard } from "./planner_task_match.js";
import {
  clearRuntimePhaseProfileForTask,
  getEffectivePlannerRules,
  getPlannerTaskFlowSettings,
  initPlannerTaskRulesCache,
  policyDisplayName,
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
/** Phase 카드의 동작을 실행하지 않은 탐지 뒤, 다음 탐지까지 두는 최소 간격. */
const REDETECT_GAP_MS = 2_000;
/** Policy 시작 자세에서 이만큼 움직여야 "관절값이 변하고 있다"고 본다 (rad). */
const TARGET_MOVE_MIN_RAD = 0.02;

/** Task를 끝내야 하는 실패. 메시지가 그대로 작업 로그에 남는다. */
class TaskFailure extends Error {}

let deps = null;
let taskRun = idleTaskRun();

/**
 * targetJoints: Phase 카드의 동작을 시작시킨 탐지의 OpenVLA 목표 관절값.
 * targetWatch: 실행 중인 Policy의 목표 자세 수렴 감시 (없으면 null).
 */
function idleTaskRun() {
  return { active: false, abort: null, waistMoving: false, targetJoints: null, targetWatch: null };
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
  const jobs = [deps.lerobotPolicyStop({ silent: true })];
  if (taskRun.waistMoving) jobs.push(deps.apiPost("/api/motion/stop", {}));
  await Promise.allSettled(jobs);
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
    return { policyId, alreadyRunning: true };
  }
  await stopRunningPolicy(signal, "다음 Policy로 교체");
  await deps.lerobotSessionStarted?.();
  throwIfAborted(signal);
  const before = await policyLiveState();
  const startPositions = await readJointPositions();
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
  armTargetWatch(startPositions);
  return {
    policyId,
    alreadyRunning: false,
    startedAt: Date.now(),
    baselineStamp: before?.timestamp ?? null,
  };
}

/** 방금 시작한 Policy에 목표 자세 수렴 감시를 건다. 목표는 이 Policy를 시작시킨 탐지의 것이다. */
function armTargetWatch(startPositions) {
  const target = taskRun.targetJoints;
  const errors = startPositions ? armTargetErrors(target, startPositions) : null;
  if (startPositions && !errors) {
    appendPlannerTaskLog("OpenVLA 목표 관절값에 팔 관절이 없어 목표 자세 수렴은 보지 않습니다");
    return;
  }
  taskRun.targetWatch = { target, start: startPositions, moved: false };
  const limit = getPlannerTaskFlowSettings().converge_error_rad;
  appendPlannerTaskLog(
    `목표 자세까지 ${formatArmTargetErrors(errors)} — 양팔 모두 ${limit} rad 이하가 되면 한 번 다시 탐지합니다`
  );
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

async function readJointPositions() {
  try {
    const body = await deps.api("/api/joints");
    const positions = body?.positions;
    if (positions && typeof positions === "object" && Object.keys(positions).length) {
      return positions;
    }
  } catch {
    /* 아래에서 실패로 센다 */
  }
  return null;
}

/**
 * 다음 탐지 시점까지 기다린다. 둘 중 먼저 오는 쪽으로 돌아온다.
 *  - 정지: 가장 빠른 관절의 속도가 기준보다 느린 상태가 유지 시간만큼 이어진다.
 *  - 수렴 (watchTarget 일 때만): 실행 중인 Policy가 관절을 움직였고, 양팔 각각의 목표 자세
 *    오차가 수렴 범위 이하가 된다. Policy를 시작할 때마다 한 번만 일어난다.
 * gate 가 방금 시작한 Policy이면 명령이 나오기 시작하고 최소 실행 시간이 지난 뒤에만,
 * 아니면 minGapMs 가 지난 뒤에만 돌아온다.
 * @returns {Promise<{ reason: "still", speed: number } | { reason: "converged", errors: object }>}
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
    const positions = await readJointPositions();
    const now = Date.now();
    if (!positions) {
      failures += 1;
      if (failures >= JOINT_READ_FAIL_LIMIT) {
        throw new TaskFailure("로봇 관절 상태를 읽을 수 없습니다");
      }
    } else {
      failures = 0;
      const watch = watchTarget ? taskRun.targetWatch : null;
      if (watch) {
        watch.start ??= positions;
        watch.moved ||= maxJointDelta(watch.start, positions) >= TARGET_MOVE_MIN_RAD;
        const errors = armTargetErrors(watch.target, positions);
        if (watch.moved && now >= notBefore && errors && errors.worst <= flow.converge_error_rad) {
          taskRun.targetWatch = null;
          return { reason: "converged", errors };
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

async function moveWaist(step, rule, signal) {
  // 허리는 플랫폼이 직접 움직인다. LeRobot Policy와 동시에 명령하지 않는다.
  await stopRunningPolicy(signal, "허리 이동 전");
  throwIfAborted(signal);
  taskRun.waistMoving = true;
  try {
    const res = await applyTaskWaistStep(step, rule, { apiPost: deps.apiPost, signal });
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
    return null;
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

async function runFlow(signal) {
  /** undefined = 아직 탐지 전, "" = 현재 Phase 없음 */
  let phaseKey;
  let phaseLabel = "";
  let predictedText = null;
  let repeats = 0;

  for (;;) {
    throwIfAborted(signal);
    const openvla = await deps.runOpenvlaInferCore();
    deps.renderPlannerAfterOpenvla?.(openvla);
    throwIfAborted(signal);
    if (openvla?.error) throw new TaskFailure(`OpenVLA 오류: ${openvla.error}`);

    const phaseRows = deps.getOpenvlaInferencePhaseRows?.() || [];
    const resolved = resolveTaskPhase(openvla, phaseRows);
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
        taskRun.targetJoints = openvla.target_joints || null;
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
        appendPlannerTaskLog("Phase 변화 없음 — 움직임이 멎을 때마다 계속 탐지합니다");
      }
      repeats += 1;
    }

    const wake = await waitForRedetect(signal, {
      gate,
      minGapMs: gate ? 0 : REDETECT_GAP_MS,
      watchTarget: true,
    });
    if (wake.reason === "converged") {
      appendPlannerTaskLog(
        `목표 자세에 수렴 (${formatArmTargetErrors(wake.errors)}) — OpenVLA가 다시 탐지합니다`,
        { level: "ok" }
      );
    }
  }
}

/**
 * Stop 또는 실패까지 흐름을 돌린다. 끝날 때 실행 중인 LeRobot Policy를 중지한다.
 * @returns {Promise<{ aborted: boolean, failure: string }>}
 */
export async function runPlannerTaskFlow() {
  requireDeps();
  if (taskRun.active) {
    return { aborted: false, failure: "이전 Task를 아직 정리하는 중입니다" };
  }
  const abort = new AbortController();
  taskRun = { ...idleTaskRun(), active: true, abort };
  let failure = "";
  try {
    await initPlannerTaskRulesCache();
    setRuntimePhaseProfileForTask(deps.getOpenvlaInferenceProfileName?.() || "");
    await runFlow(abort.signal);
  } catch (err) {
    if (err?.name !== "AbortError") {
      failure = err instanceof TaskFailure ? err.message : `Task 오류: ${err?.message || err}`;
    }
  } finally {
    setPlannerRunningAction("");
    clearRuntimePhaseProfileForTask();
    try {
      await deps.lerobotPolicyStop({ silent: true });
    } catch {
      /* 이미 멈춰 있음 */
    }
    taskRun = idleTaskRun();
    await deps.lerobotPolicyLoad?.();
  }
  return { aborted: abort.signal.aborted, failure };
}
