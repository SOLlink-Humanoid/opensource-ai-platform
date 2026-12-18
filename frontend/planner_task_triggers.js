/** Task Planner Phase 카드: Phase 하나에 묶인 실행 동작 목록. */

import {
  ACTION_KINDS as BASE_ACTION_KINDS,
  defaultActionStep,
  normalizeActions,
  primaryPolicyIdFromRule,
} from "./planner_task_actions.js";

export const ACTION_KINDS = {
  ...BASE_ACTION_KINDS,
};

export function newTriggerId() {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `trg-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export function defaultTrigger() {
  return {
    id: newTriggerId(),
    conditions: [],
    actions: [],
  };
}

/**
 * 저장된 카드 한 장을 정규화한다. 발동 조건은 더 이상 쓰지 않는다: Phase가 바뀌면
 * 그 Phase 카드의 동작이 무조건 실행되므로 conditions 는 항상 비운다.
 */
export function normalizeTrigger(raw) {
  const base = defaultTrigger();
  if (!raw || typeof raw !== "object") return base;
  const phaseId = String(raw.phase_id || raw.openvla_phase_id || "").trim();
  const id = String(raw.id || phaseId || "").trim() || newTriggerId();
  let minCount = Number(raw.yolo_min_count);
  if (!Number.isFinite(minCount)) minCount = 1;
  minCount = Math.min(99, Math.max(0, Math.round(minCount)));
  let endMinCount = Number(raw.end_yolo_min_count);
  if (!Number.isFinite(endMinCount)) endMinCount = 1;
  endMinCount = Math.min(99, Math.max(0, Math.round(endMinCount)));
  return {
    id,
    phase_id: phaseId,
    conditions: [],
    actions: normalizeActions(raw),
    openvla_profile: String(raw.openvla_profile || "").trim(),
    openvla_phase_id: String(raw.openvla_phase_id || "").trim(),
    yolo_tag: String(raw.yolo_tag || "").trim(),
    yolo_label: String(raw.yolo_label || "").trim(),
    yolo_min_count: minCount,
    end_openvla_profile: String(raw.end_openvla_profile || "").trim(),
    end_openvla_phase_id: String(raw.end_openvla_phase_id || "").trim(),
    end_yolo_tag: String(raw.end_yolo_tag || "").trim(),
    end_yolo_label: String(raw.end_yolo_label || "").trim(),
    end_yolo_min_count: endMinCount,
  };
}

export { defaultActionStep, normalizeActions, primaryPolicyIdFromRule };
