/** 연속 Task: 프로필 단계를 순서대로 실행 (Policy 정지 = 5초 이상 관절 정지). */

import { ACTION_KINDS } from "./planner_task_actions.js";
import {
  appendPlannerTaskLog,
  appendPlannerTaskStage,
  refreshPlannerTaskLog,
} from "./planner_task_log.js";
import { applyTaskWaistStep } from "./planner_task_waist.js";
import {
  getContinuousProfileById,
  getSelectedContinuousProfileId,
  policyDisplayName,
  setContinuousRunHighlight,
  clearContinuousRunHighlight,
} from "./planner_continuous_settings.js";

const STILL_EPS_RAD = 0.003;
const STILL_HOLD_MS = 5000;
const MOTION_POLL_MS = 250;
const POLICY_READY_TIMEOUT_MS = 180_000;
const POLICY_PRELOAD_PAUSE_MS = 250;

let cachedWarmupMs = null;

let deps = null;
let running = false;
let abort = null;

export function setPlannerContinuousRunnerDeps(d) {
  deps = d && typeof d === "object" ? d : null;
}

export function isPlannerContinuousRunning() {
  return running;
}

export function stopPlannerContinuous(reason = "연속 Task 중지") {
  if (!running) return;
  abort?.abort();
  clearContinuousRunHighlight();
  appendPlannerTaskLog(reason, { level: "err" });
  try {
    void deps?.lerobotPolicyStop?.({ silent: true });
  } catch {
    /* ignore */
  }
  try {
    void deps?.motionStop?.();
  } catch {
    /* ignore */
  }
}

function requireDeps() {
  if (!deps?.api || !deps?.apiPost) {
    throw new Error("연속 Task runner가 초기화되지 않았습니다");
  }
}

function sleep(ms, signal) {
  return new Promise((resolve, reject) => {
    if (signal?.aborted) {
      reject(new DOMException("aborted", "AbortError"));
      return;
    }
    const timer = setTimeout(resolve, ms);
    signal?.addEventListener(
      "abort",
      () => {
        clearTimeout(timer);
        reject(new DOMException("aborted", "AbortError"));
      },
      { once: true }
    );
  });
}

async function policyStatus() {
  try {
    return await deps.api("/api/lerobot/policies/status");
  } catch {
    return { running: false };
  }
}

async function policyWarmupMs() {
  if (cachedWarmupMs != null) return cachedWarmupMs;
  let ms = 800;
  try {
    const data = await deps.api("/api/lerobot/policies/run-defaults");
    const w = Number(data?.defaults?.runtime?.warming_up_time ?? 0.3);
    if (Number.isFinite(w)) ms = Math.max(500, w * 1000 + 400);
  } catch {
    /* ignore */
  }
  cachedWarmupMs = ms;
  return ms;
}

async function fetchPolicyLive() {
  try {
    return await deps.api("/api/lerobot/policies/live-targets");
  } catch {
    return { ok: false, available: false };
  }
}

async function waitForPolicyRunning(signal, policyId, timeoutMs = POLICY_READY_TIMEOUT_MS) {
  const want = String(policyId || "").trim();
  const deadline = Date.now() + timeoutMs;
  while (!signal.aborted && Date.now() < deadline) {
    const st = await policyStatus();
    if (!st?.running) {
      await sleep(MOTION_POLL_MS, signal);
      continue;
    }
    const active = String(st.policy || "").trim();
    if (!want || !active || active === want) {
      return true;
    }
    await sleep(MOTION_POLL_MS, signal);
  }
  return false;
}

/** Policy PID 가 살아 있어도 모델 로드·워밍업 중에는 정지 판정을 하지 않는다. */
async function waitForPolicyInferenceReady(signal, timeoutMs = POLICY_READY_TIMEOUT_MS) {
  const warmupMs = await policyWarmupMs();
  const started = Date.now();
  const deadline = started + timeoutMs;
  let activityAt = null;

  while (!signal.aborted && Date.now() < deadline) {
    const st = await policyStatus();
    if (!st?.running) {
      return false;
    }
    const live = await fetchPolicyLive();
    const state = live?.available ? live.state : null;
    const inf = Number(state?.inference_count ?? 0);
    const tick = Number(state?.publish_tick ?? 0);
    if (inf > 0 || tick > 0) {
      if (activityAt == null) activityAt = Date.now();
      if (Date.now() - activityAt >= warmupMs) {
        return true;
      }
    }
    await sleep(MOTION_POLL_MS, signal);
  }
  return false;
}

function uniquePolicyIdsFromSteps(steps) {
  const seen = new Set();
  const out = [];
  for (const step of steps || []) {
    if (String(step?.kind || "") !== "lerobot_policy") continue;
    const id = String(step.policy_id || "").trim();
    if (!id || seen.has(id)) continue;
    seen.add(id);
    out.push(id);
  }
  return out;
}

async function preloadProfilePolicies(steps, signal) {
  const ids = uniquePolicyIdsFromSteps(steps);
  if (!ids.length) return;

  appendPlannerTaskStage("연속", `LeRobot 사전 로드 (${ids.length}개)`);
  appendPlannerTaskLog(
    "단계 시작 전에 프로필 Policy를 순서대로 기동·로드합니다. (모델마다 수십 초 걸릴 수 있음)",
    { level: "ok" }
  );

  let n = 0;
  for (const id of ids) {
    if (signal.aborted) {
      throw new DOMException("aborted", "AbortError");
    }
    n += 1;
    appendPlannerTaskLog(`사전 로드 ${n}/${ids.length} — ${policyDisplayName(id)}`, { level: "ok" });
    try {
      await deps.lerobotPolicyStop?.({ silent: true });
    } catch {
      /* ignore */
    }
    await sleep(POLICY_PRELOAD_PAUSE_MS, signal);

    const started = await deps.lerobotPolicyPlay(id, { silent: true });
    if (!started) {
      throw new Error(`Policy 사전 로드 실패: ${policyDisplayName(id)}`);
    }
    if (!(await waitForPolicyRunning(signal, id))) {
      throw new Error(`Policy 기동 대기 시간 초과: ${policyDisplayName(id)}`);
    }
    const ready = await waitForPolicyInferenceReady(signal);
    if (!ready) {
      throw new Error(`Policy 추론 준비 시간 초과: ${policyDisplayName(id)}`);
    }
    appendPlannerTaskLog(`로드 완료 — ${policyDisplayName(id)}`, { level: "ok" });
    try {
      await deps.lerobotPolicyStop({ silent: true });
    } catch {
      /* ignore */
    }
    await sleep(POLICY_PRELOAD_PAUSE_MS, signal);
  }
  appendPlannerTaskLog("LeRobot 사전 로드 완료 — 1단계부터 실행합니다", { level: "ok" });
}

function stepReady(step) {
  const kind = String(step?.kind || "");
  if (kind === "waist") {
    return Boolean(
      String(step.waist_partial_file || "").trim() &&
        String(step.waist_pose_name || "").trim()
    );
  }
  if (kind === "lerobot_policy") {
    return Boolean(String(step.policy_id || "").trim());
  }
  return false;
}

async function waitForPolicyStill(signal, policyId) {
  requireDeps();
  const running = await waitForPolicyRunning(signal, policyId);
  if (!running) {
    return "policy_start_timeout";
  }
  const warmed = await waitForPolicyInferenceReady(signal);
  if (!warmed) {
    return "policy_warmup_timeout";
  }
  appendPlannerTaskLog("Policy 추론 준비 완료 — 정지 감시 시작", { level: "ok" });

  let prev = null;
  let stillSince = null;

  while (!signal.aborted) {
    const status = await policyStatus();
    if (!status?.running) {
      return "policy_ended";
    }

    let positions = {};
    try {
      const body = await deps.api("/api/joints");
      positions = body?.positions && typeof body.positions === "object" ? body.positions : {};
    } catch {
      await sleep(MOTION_POLL_MS, signal);
      continue;
    }

    if (prev) {
      let maxDelta = 0;
      for (const [name, value] of Object.entries(positions)) {
        const prevVal = prev[name];
        if (prevVal == null) continue;
        maxDelta = Math.max(maxDelta, Math.abs(Number(value) - Number(prevVal)));
      }
      if (maxDelta < STILL_EPS_RAD) {
        if (stillSince == null) stillSince = Date.now();
        else if (Date.now() - stillSince >= STILL_HOLD_MS) {
          return "still";
        }
      } else {
        stillSince = null;
      }
    }
    prev = { ...positions };
    await sleep(MOTION_POLL_MS, signal);
  }
  throw new DOMException("aborted", "AbortError");
}

async function runContinuousProfile(profile) {
  requireDeps();
  const allSteps = profile.steps || [];
  const steps = allSteps.filter(stepReady);
  const skipped = allSteps.length - steps.length;
  if (skipped > 0) {
    appendPlannerTaskLog(`미완성 단계 ${skipped}개 제외`, { level: "err" });
  }
  if (!steps.length) {
    throw new Error("실행할 단계가 없습니다");
  }

  refreshPlannerTaskLog();
  appendPlannerTaskLog(`연속 Task 시작 — ${profile.name || profile.id}`);
  setContinuousRunHighlight(profile.id, "");

  await preloadProfilePolicies(steps, abort.signal);

  let stepNo = 0;
  for (const step of steps) {
    if (abort?.signal.aborted) {
      throw new DOMException("aborted", "AbortError");
    }
    stepNo += 1;
    setContinuousRunHighlight(profile.id, step.id);
    const kind = String(step.kind || "");
    if (kind === "waist") {
      appendPlannerTaskStage(
        "연속",
        `단계 ${stepNo}/${steps.length} — 허리 (${step.waist_pose_name})`
      );
      const waistStep = {
        waist_mode: "partial",
        waist_partial_file: step.waist_partial_file,
        waist_pose_name: step.waist_pose_name,
        waist_speed: step.waist_speed ?? 0.05,
      };
      const res = await applyTaskWaistStep(waistStep, {}, {
        apiPost: deps.apiPost,
        signal: abort.signal,
      });
      if (res?.ok === false) {
        throw new Error("허리 이동 실패");
      }
      continue;
    }
    if (kind === "lerobot_policy") {
      const policyId = String(step.policy_id || "").trim();
      appendPlannerTaskStage(
        "연속",
        `단계 ${stepNo}/${steps.length} — Policy ${policyDisplayName(policyId)}`
      );
      const started = await deps.lerobotPolicyPlay(policyId, { silent: true });
      if (!started) {
        throw new Error("Policy 기동 실패");
      }
      appendPlannerTaskLog("Policy 실행 — 추론 준비 후 5초 이상 정지 시 다음 단계", { level: "ok" });
      let endReason = "aborted";
      try {
        endReason = await waitForPolicyStill(abort.signal, policyId);
      } finally {
        await deps.lerobotPolicyStop({ silent: true });
      }
      if (abort?.signal.aborted) {
        throw new DOMException("aborted", "AbortError");
      }
      if (endReason === "still") {
        appendPlannerTaskLog("로봇 정지 감지 — Policy 종료", { level: "ok" });
      } else if (endReason !== "aborted") {
        appendPlannerTaskLog(`Policy 종료 (${endReason})`, { level: "err" });
      }
      continue;
    }
  }

  clearContinuousRunHighlight();
  appendPlannerTaskStage("연속", "프로필 완료", { level: "ok" });
}

export function startPlannerContinuous() {
  void (async () => {
    if (running) return;
    requireDeps();
    const profileId = getSelectedContinuousProfileId();
    const profile = getContinuousProfileById(profileId);
    if (!profile) {
      appendPlannerTaskLog("연속 Task 프로필을 선택하세요", { level: "err" });
      return;
    }

    running = true;
    abort = new AbortController();
    deps.setRunBusy?.(true, "continuous");

    try {
      await runContinuousProfile(profile);
    } catch (e) {
      if (e?.name !== "AbortError") {
        appendPlannerTaskLog(`연속 Task 오류: ${e.message || e}`, { level: "err" });
      }
    } finally {
      clearContinuousRunHighlight();
      try {
        await deps.lerobotPolicyStop({ silent: true });
      } catch {
        /* ignore */
      }
      await deps.lerobotPolicyLoad?.();
      running = false;
      abort = null;
      deps.setRunBusy?.(false, "continuous");
    }
  })();
}

export function continuousActionKindLabel(kind) {
  return ACTION_KINDS[kind] || kind || "—";
}
