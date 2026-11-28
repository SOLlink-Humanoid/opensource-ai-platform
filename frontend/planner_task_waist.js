/** Task 실행 단계 — 허리 관절 이동. */

import { appendPlannerTaskLog, appendPlannerTaskStage } from "./planner_task_log.js";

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

export async function applyTaskWaistStep(step, rule, { apiPost, signal }) {
  const mode = waistMode(step);
  if (!mode || mode === "none" || mode === "skip") {
    return { skipped: true };
  }
  const speedRaw = Number(step?.waist_speed);
  const speed = Number.isFinite(speedRaw) ? Math.min(2, Math.max(0.01, speedRaw)) : 0.05;
  const label =
    mode === "partial"
      ? `partial · ${step.waist_pose_name || "—"}`
      : "Phase pose · 허리(5)";
  appendPlannerTaskStage("허리", `${label} (${speed} rad/s)`);
  if (signal?.aborted) {
    throw new DOMException("aborted", "AbortError");
  }
  let res;
  if (mode === "partial") {
    const partial_file = String(step.waist_partial_file || "").trim();
    const pose_name = String(step.waist_pose_name || "").trim();
    if (!partial_file || !pose_name) {
      appendPlannerTaskLog("partial 파일·pose가 비어 있습니다", { level: "err" });
      return { ok: false };
    }
    const preview = await fetchWaistJoints(step, rule);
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
    res = await apiPost("/api/motion/move", { target_joints, speed });
  }
  if (!res?.ok) {
    appendPlannerTaskLog(res?.message || "허리 이동 실패", { level: "err" });
    return { ok: false };
  }
  appendPlannerTaskLog("허리 이동 완료", { level: "ok" });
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