/** Task Planner disk log via /api/planner/task-run-log (task_log/task_*.log). */

import { formatOpenvlaResultPhaseText } from "./openvla_phase_display.js";
import { runnableActionSteps } from "./planner_task_actions.js";
import { taskPhaseLabel } from "./planner_task_flow.js";

let sessionId = null;
let logFile = "";

function fileTs() {
  return new Date().toISOString();
}

async function post(apiPost, path, body) {
  if (!apiPost || !sessionId) return;
  try {
    await apiPost(path, { session_id: sessionId, ...body });
  } catch {
    /* logging must not break the task */
  }
}

async function appendRaw(apiPost, line) {
  const text = String(line || "").trim();
  if (!text) return;
  await post(apiPost, "/api/planner/task-run-log/append", { line: text });
}

function formatJointMap(joints) {
  const entries = Object.entries(joints || {}).sort(([a], [b]) => a.localeCompare(b));
  if (!entries.length) return "(none)";
  return entries
    .map(([name, value]) => {
      const n = Number(value);
      return `${name}=${Number.isFinite(n) ? n.toFixed(5) : value}`;
    })
    .join(" ");
}

function formatFloatList(values) {
  const list = Array.isArray(values) ? values : [];
  if (!list.length) return "(none)";
  return list
    .map((v) => {
      const n = Number(v);
      return Number.isFinite(n) ? n.toFixed(5) : String(v);
    })
    .join(" ");
}

function describeActionStep(step, policyLabelFn) {
  const kind = String(step?.kind || "");
  if (kind === "waist") {
    return (
      `waist mode=${step.waist_mode || "partial"} file=${step.waist_partial_file || ""} ` +
      `pose=${step.waist_pose_name || ""} speed=${step.waist_speed ?? ""}`
    );
  }
  if (kind === "openvla_adapter") {
    return `openvla_adapter section=${step.section || ""}`;
  }
  if (kind === "lerobot_policy") {
    const id = String(step.policy_id || "").trim();
    const label =
      typeof policyLabelFn === "function" ? policyLabelFn(id) : id;
    return `lerobot_policy id=${id} name=${label} motion_speed=${step.motion_speed ?? ""}`;
  }
  return kind || "unknown";
}

export function taskFileLogPath() {
  return logFile;
}

export async function startTaskFileLog(apiPost, { profile = "" } = {}) {
  sessionId = null;
  logFile = "";
  if (!apiPost) return null;
  try {
    const body = await apiPost("/api/planner/task-run-log/session", {
      profile: String(profile || "").trim(),
    });
    sessionId = body?.session_id || null;
    logFile = body?.file || "";
  } catch {
    sessionId = null;
    logFile = "";
  }
  return sessionId;
}

export async function logTaskFileOpenvlaInfer(
  apiPost,
  { openvla, phaseRows, resolved, policyLabelFn }
) {
  if (!sessionId) return;
  const phaseText = formatOpenvlaResultPhaseText(openvla, phaseRows);
  const nextPhase = phaseText && !phaseText.error ? phaseText.text : String(openvla?.phase_text || "");
  const predicted = resolved?.predictedNumber;
  const current = resolved?.current ? taskPhaseLabel(resolved.current) : "";
  const joints = openvla?.target_joints || {};
  const predictedAction = openvla?.predicted_action || [];
  const predictedJoints = openvla?.predicted_joints || [];
  const line =
    `${fileTs()} OPENVLA_INFER ` +
    `next_phase=${nextPhase || "—"} predicted_number=${predicted ?? "—"} ` +
    `current_phase=${current || "—"} ` +
    `target_joints={${formatJointMap(joints)}} ` +
    `predicted_action=[${formatFloatList(predictedAction)}] ` +
    `predicted_joints=[${formatFloatList(predictedJoints)}]`;
  await appendRaw(apiPost, line);
}

export async function logTaskFilePhaseActions(apiPost, phase, rule, policyLabelFn) {
  if (!sessionId || !rule) return;
  const steps = runnableActionSteps(rule);
  const parts = steps.map((step, index) => `${index + 1}:${describeActionStep(step, policyLabelFn)}`);
  const line =
    `${fileTs()} PHASE_ACTIONS phase=${taskPhaseLabel(phase)} ` +
    `count=${parts.length} actions=[${parts.join("; ") || "(none)"}]`;
  await appendRaw(apiPost, line);
}

export async function finishTaskFileLog(apiPost, outcome, detail = "") {
  if (!apiPost || !sessionId) {
    sessionId = null;
    logFile = "";
    return null;
  }
  const id = sessionId;
  sessionId = null;
  const saved = logFile;
  logFile = "";
  try {
    const body = await apiPost("/api/planner/task-run-log/finish", {
      session_id: id,
      outcome: String(outcome || "failed"),
      detail: String(detail || "").trim(),
    });
    return body?.file || saved;
  } catch {
    return saved;
  }
}