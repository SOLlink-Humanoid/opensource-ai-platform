/** Task 실행 단계 — 허리 관절 이동. */

import { appendPlannerTaskLog, appendPlannerTaskStage } from "./planner_task_log.js";

/** 허리 관절이 목표에서 이 안에 들어와야 도달로 본다 (rad, 관절별). */
const WAIST_ARRIVE_TOL_RAD = 0.02;
/** 이동 요청이 끝난 뒤 도달을 확인하는 시간. */
const WAIST_ARRIVE_CHECK_MS = 3000;
const WAIST_ARRIVE_POLL_MS = 250;

function waistMode(step) {
  return String(step?.waist_mode || "")
    .trim()
    .toLowerCase();
}

async function fetchWaistJoints(step, rule) {
  const mode = waistMode(step);
  if (!mode || mode === "none" || mode === "skip") return null;
  const params = new URLSearchParams({ mode });
  if (mode === "partial") {
    params.set("partial_file", String(step.waist_partial_file || "").trim());
    params.set("pose_name", String(step.waist_pose_name || "").trim());
  } else if (mode === "phase") {
    params.set("profile", String(rule?.openvla_profile || "").trim());
    params.set("phase_id", String(rule?.openvla_phase_id || "").trim());
  }
  const res = await fetch(`/api/planner/waist-joints?${params}`, { cache: "no-store" });
  if (!res.ok) {
    let detail = `${res.status}`;
    try {
      const body = await res.json();
      if (body.detail) detail = String(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  const body = await res.json();
  const joints = body?.joints;
  if (!joints || typeof joints !== "object" || !Object.keys(joints).length) {
    return null;
  }
  return joints;
}

/** 목표 허리 관절과 지금 값의 가장 큰 차이 (rad). 비교할 관절을 읽지 못하면 null. */
function waistMaxError(target, positions) {
  let max = null;
  for (const [name, goal] of Object.entries(target)) {
    const now = positions?.[name];
    if (goal == null || now == null) return null;
    const diff = Math.abs(Number(goal) - Number(now));
    if (!Number.isFinite(diff)) return null;
    max = max == null ? diff : Math.max(max, diff);
  }
  return max;
}

/**
 * 이동 요청은 시간 초과·관절 읽기 실패로 끝나도 성공으로 돌아올 수 있다. 그래서 허리가
 * 실제로 목표에 와 있는지 관절값으로 확인한다.
 * @returns {Promise<{ arrived: boolean, error: number | null }>}
 */
async function confirmWaistArrived(target, readJoints, signal) {
  const deadline = Date.now() + WAIST_ARRIVE_CHECK_MS;
  let error = null;
  for (;;) {
    if (signal?.aborted) throw new DOMException("aborted", "AbortError");
    error = waistMaxError(target, await readJoints());
    if (error != null && error <= WAIST_ARRIVE_TOL_RAD) return { arrived: true, error };
    if (Date.now() >= deadline) return { arrived: false, error };
    await new Promise((resolve) => setTimeout(resolve, WAIST_ARRIVE_POLL_MS));
  }
}

/**
 * @param {{ apiPost: Function, signal?: AbortSignal, readJoints?: () => Promise<object | null> }} opts
 *   readJoints 를 주면 허리가 목표에 실제로 도달했을 때만 { ok: true } 를 돌려준다.
 */
export async function applyTaskWaistStep(step, rule, { apiPost, signal, readJoints }) {
  const mode = waistMode(step);
  if (!mode || mode === "none" || mode === "skip") {
    return { skipped: true };
  }
  const speedRaw = Number(step?.waist_speed);
  const speed = Number.isFinite(speedRaw) ? Math.min(2, Math.max(0.01, speedRaw)) : 0.1;
  const label =
    mode === "partial"
      ? `partial · ${step.waist_pose_name || "—"}`
      : "Phase pose · 허리(5)";
  appendPlannerTaskStage("허리", `${label} (${speed} rad/s)`);
  if (signal?.aborted) {
    throw new DOMException("aborted", "AbortError");
  }
  let res;
  let target = null;
  if (mode === "partial") {
    const partial_file = String(step.waist_partial_file || "").trim();
    const pose_name = String(step.waist_pose_name || "").trim();
    if (!partial_file || !pose_name) {
      appendPlannerTaskLog("partial 파일·pose가 비어 있습니다", { level: "err" });
      return { ok: false };
    }
    const preview = await fetchWaistJoints(step, rule);
    target = preview;
    const yaw = Number(preview?.idx05_body_joint5);
    appendPlannerTaskLog(
      Number.isFinite(yaw)
        ? `${partial_file} · ${pose_name} — yaw(idx05)=${yaw.toFixed(3)} rad`
        : `${partial_file} · ${pose_name}`,
      { level: "ok" }
    );
    res = await apiPost("/api/motion/move-partial-waist", {
      partial_file,
      pose_name,
      speed,
    });
  } else {
    const target_joints = await fetchWaistJoints(step, rule);
    if (!target_joints) {
      appendPlannerTaskLog("허리 목표를 찾지 못했습니다", { level: "err" });
      return { ok: false };
    }
    const yaw = Number(target_joints.idx05_body_joint5);
    if (Number.isFinite(yaw)) {
      appendPlannerTaskLog(`허리 목표 — idx05(yaw)=${yaw.toFixed(3)} rad`, { level: "ok" });
    }
    target = target_joints;
    res = await apiPost("/api/motion/move", { target_joints, speed });
  }
  if (!res?.ok) {
    appendPlannerTaskLog(res?.message || "허리 이동 실패", { level: "err" });
    return { ok: false };
  }
  if (signal?.aborted) {
    throw new DOMException("aborted", "AbortError");
  }
  if (!readJoints) {
    appendPlannerTaskLog("허리 이동 완료", { level: "ok" });
    return { ok: true };
  }
  if (!target) {
    appendPlannerTaskLog("허리 목표 관절값을 알 수 없어 도달을 확인하지 못했습니다", { level: "err" });
    return { ok: false };
  }
  const { arrived, error } = await confirmWaistArrived(target, readJoints, signal);
  if (!arrived) {
    appendPlannerTaskLog(
      error == null
        ? "허리 관절값을 읽지 못해 목표 도달을 확인하지 못했습니다"
        : `허리가 목표에 도달하지 못했습니다 (남은 오차 ${error.toFixed(3)} rad)`,
      { level: "err" }
    );
    return { ok: false };
  }
  appendPlannerTaskLog(`허리 이동 완료 (목표와의 오차 ${error.toFixed(3)} rad)`, { level: "ok" });
  return { ok: true };
}

/** @deprecated 규칙 레거시 필드 — migrate 후 제거 예정 */
export async function applyTaskRuleWaist(rule, opts) {
  const step = {
    waist_mode: rule?.waist_mode,
    waist_partial_file: rule?.waist_partial_file,
    waist_pose_name: rule?.waist_pose_name,
    waist_speed: rule?.waist_speed,
  };
  return applyTaskWaistStep(step, rule, opts);
}

export function waistRuleSignature(rule) {
  const mode = waistMode(rule);
  if (!mode || mode === "none" || mode === "skip") return "";
  return [mode, rule?.waist_partial_file, rule?.waist_pose_name, rule?.waist_speed].join("|");
}