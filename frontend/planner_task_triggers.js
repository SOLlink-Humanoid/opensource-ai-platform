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
  return {
    id,
    phase_id: phaseId,
    conditions: [],
    actions: normalizeActions(raw),
    // 허리 "Phase pose" 모드가 읽는 필드
    openvla_profile: String(raw.openvla_profile || "").trim(),
    openvla_phase_id: String(raw.openvla_phase_id || "").trim(),
  };
}

export { defaultActionStep, normalizeActions, primaryPolicyIdFromRule };
