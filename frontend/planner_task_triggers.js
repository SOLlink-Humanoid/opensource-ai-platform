/** Task Planner triggers: extensible condition / action kinds + evaluation. */

import {
  openvlaHasResultPhase,
  openvlaPhaseRoundedNumber,
  openvlaPhaseRowForDisplayNumber,
} from "./openvla_phase_display.js";
import {
  ACTION_KINDS as BASE_ACTION_KINDS,
  defaultActionStep,
  normalizeActions,
  primaryPolicyIdFromRule,
  ruleHasRunnableActions,
} from "./planner_task_actions.js";

export function yoloLabelCounts(yolo) {
  const targets = (yolo?.targets || []).filter((row) => row.enabled);
  const allowed = new Set(targets.map((row) => String(row.name || "").trim()).filter(Boolean));
  const counts = new Map();
  for (const det of yolo?.detections || []) {
    const label = String(det.label || "").trim();
    if (!allowed.has(label)) continue;
    counts.set(label, (counts.get(label) || 0) + 1);
  }
  return counts;
}

export function openvlaPredictedPhaseId(openvla, phaseRows) {
  if (!openvlaHasResultPhase(openvla)) return "";
  const num = openvlaPhaseRoundedNumber(openvla, phaseRows);
  if (num == null || num < 0) return "";
  const row = openvlaPhaseRowForDisplayNumber(num, phaseRows);
  const id = row?.id != null ? String(row.id).trim() : "";
  return id;
}

export const CONDITION_KINDS = {
  yolo_active_tags: "활성화된 태그",
  openvla_phase: "OpenVLA Phase",
  joint_error_worsening: "목표 관절값에서 멀어짐",
  profile_pose_diverging: "목표 프로필 자세에서 멀어짐",
  motion_complete: "움직임 완료",
  /** @deprecated legacy detection-class match */
  yolo_detection: "YOLO 탐지 클래스 (레거시)",
};

export const ACTION_KINDS = {
  ...BASE_ACTION_KINDS,
};

export function newTriggerId() {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `trg-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function newPieceId() {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `piece-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function defaultCondition(kind) {
  const token = String(kind || "").trim();
  const base = { id: newPieceId(), kind: token };
  switch (token) {
    case "yolo_active_tags":
      return { ...base, tags: [], match: "all" };
    case "openvla_phase":
      return { ...base, openvla_profile: "", openvla_phase_id: "" };
    case "yolo_detection":
      return { ...base, label: "", min_count: 1 };
    case "joint_error_worsening":
    case "profile_pose_diverging":
    case "motion_complete":
      return { ...base, enabled: true };
    default:
      return base;
  }
}

export function defaultTrigger() {
  return {
    id: newTriggerId(),
    conditions: [],
    actions: [],
  };
}

function legacyConditionsFromRule(rule) {
  const out = [];
  const tag = String(rule?.yolo_tag || "").trim();
  if (tag) {
    out.push({
      id: newPieceId(),
      kind: "yolo_active_tags",
      tags: [tag],
      match: "all",
    });
  }
  const label = String(rule?.yolo_label || "").trim();
  if (label) {
    out.push({
      id: newPieceId(),
      kind: "yolo_detection",
      label,
      min_count: rule?.yolo_min_count ?? 1,
    });
  }
  const profile = String(rule?.openvla_profile || "").trim();
  const phaseId = String(rule?.openvla_phase_id || "").trim();
  if (profile || phaseId) {
    out.push({
      id: newPieceId(),
      kind: "openvla_phase",
      openvla_profile: profile,
      openvla_phase_id: phaseId,
    });
  }
  return out;
}

export function normalizeTrigger(raw) {
  const base = defaultTrigger();
  if (!raw || typeof raw !== "object") return base;
  const phaseId = String(raw.phase_id || raw.openvla_phase_id || "").trim();
  const id = String(raw.id || phaseId || "").trim() || newTriggerId();
  let conditions = [];
  if (Array.isArray(raw.conditions) && raw.conditions.length) {
    conditions = raw.conditions
      .filter((row) => row && String(row.kind || "").trim())
      .map((row) => ({
        ...defaultCondition(row.kind),
        ...row,
        id: String(row.id || "").trim() || newPieceId(),
        kind: String(row.kind || "").trim(),
      }));
  } else {
    conditions = legacyConditionsFromRule(raw);
  }
  const actions = normalizeActions(raw);
  return {
    id,
    phase_id: phaseId,
    conditions,
    actions,
    // legacy flat fields kept for API round-trip / older tools
    name: String(raw.name || "").trim(),
    openvla_profile: String(raw.openvla_profile || "").trim(),
    openvla_phase_id: String(raw.openvla_phase_id || "").trim(),
    yolo_tag: String(raw.yolo_tag || "").trim(),
    yolo_label: String(raw.yolo_label || "").trim(),
    yolo_min_count: Number(raw.yolo_min_count) || 1,
    policy_id: String(raw.policy_id || "").trim(),
  };
}

export function buildTriggerSnapshot({
  yolo,
  openvla,
  phaseRows,
  phaseProfile,
  motionComplete = false,
}) {
  const active = Array.isArray(yolo?.active_tags) ? yolo.active_tags : [];
  const activeSet = new Set(
    active.map((t) => String(t || "").trim().toLowerCase()).filter(Boolean)
  );
  return {
    phaseProfile: String(phaseProfile || "").trim(),
    predictedPhaseId: openvlaPredictedPhaseId(openvla, phaseRows),
    yoloActiveTags: activeSet,
    yoloCounts: yoloLabelCounts(yolo ?? {}),
    errorTrend: String(openvla?.error_trend || "unknown").toLowerCase(),
    jointErrorSum:
      openvla?.joint_error_sum != null && Number.isFinite(Number(openvla.joint_error_sum))
        ? Number(openvla.joint_error_sum)
        : null,
    motionComplete: Boolean(motionComplete),
    openvlaReady: openvla?.ready === true,
  };
}

function tagsConditionPasses(cond, snapshot) {
  const tags = Array.isArray(cond.tags)
    ? cond.tags.map((t) => String(t || "").trim().toLowerCase()).filter(Boolean)
    : [];
  if (!tags.length) return true;
  const match = String(cond.match || "all").toLowerCase() === "any" ? "any" : "all";
  if (match === "any") {
    return tags.some((t) => snapshot.yoloActiveTags.has(t));
  }
  return tags.every((t) => snapshot.yoloActiveTags.has(t));
}

function phaseConditionPasses(cond, snapshot) {
  const profileNeed = String(cond.openvla_profile || "").trim();
  if (profileNeed && profileNeed !== snapshot.phaseProfile) return false;
  const phaseNeed = String(cond.openvla_phase_id || "").trim();
  if (phaseNeed) {
    if (!snapshot.predictedPhaseId || phaseNeed !== snapshot.predictedPhaseId) {
      return false;
    }
  }
  return true;
}

function detectionConditionPasses(cond, snapshot) {
  const labelNeed = String(cond.label || "").trim();
  if (!labelNeed) return true;
  const minCount = Number(cond.min_count);
  const min = Number.isFinite(minCount) ? Math.max(0, Math.min(99, minCount)) : 1;
  const have = snapshot.yoloCounts.get(labelNeed) || 0;
  return have >= min;
}

function worseningTrend(snapshot) {
  const t = snapshot.errorTrend;
  return t === "increasing" || t === "worsening";
}

export function evaluateCondition(cond, snapshot) {
  if (!cond || typeof cond !== "object") return false;
  const kind = String(cond.kind || "").trim();
  if (!kind) return false;
  switch (kind) {
    case "yolo_active_tags":
      return tagsConditionPasses(cond, snapshot);
    case "openvla_phase":
      return phaseConditionPasses(cond, snapshot);
    case "yolo_detection":
      return detectionConditionPasses(cond, snapshot);
    case "joint_error_worsening":
      return worseningTrend(snapshot);
    case "profile_pose_diverging":
      return worseningTrend(snapshot);
    case "motion_complete":
      return snapshot.motionComplete;
    default:
      return false;
  }
}

export function triggerConditions(rule) {
  if (Array.isArray(rule?.conditions) && rule.conditions.length) {
    return rule.conditions;
  }
  return legacyConditionsFromRule(rule);
}

export function triggerMatches(rule, snapshot) {
  const conditions = triggerConditions(rule);
  if (!conditions.length) return false;
  return conditions.every((cond) => evaluateCondition(cond, snapshot));
}

export function triggerIsRunnable(rule) {
  return ruleHasRunnableActions(rule) || Boolean(primaryPolicyIdFromRule(rule));
}

export function describeTriggerBrief(rule, phaseRows = []) {
  if (!rule) return "—";
  const conds = triggerConditions(rule);
  const bits = conds.map((cond) => {
    const kind = String(cond.kind || "");
    if (kind === "yolo_active_tags") {
      const tags = (cond.tags || []).join(", ");
      return tags ? `태그[${tags}]` : "태그";
    }
    if (kind === "openvla_phase") {
      const p = String(cond.openvla_profile || "").trim();
      const ph = String(cond.openvla_phase_id || "").trim();
      const row = (phaseRows || []).find((r) => String(r.id) === ph);
      const phaseLabel = row
        ? `P${row.number}${row.description ? ` ${row.description}` : ""}`
        : ph || "무관";
      return `Phase ${p || "무관"}/${phaseLabel}`;
    }
    if (kind === "yolo_detection") {
      return `YOLO ${cond.label || "?"}≥${cond.min_count ?? 1}`;
    }
    return CONDITION_KINDS[kind] || kind;
  });
  const actBits = normalizeActions(rule).map((step) => ACTION_KINDS[step.kind] || step.kind);
  const head = bits.length ? bits.join(" ∧ ") : "조건 없음";
  const tail = actBits.length ? actBits.join(" → ") : "";
  return tail ? `${head} ⇒ ${tail}` : head;
}

export { defaultActionStep, normalizeActions, primaryPolicyIdFromRule };