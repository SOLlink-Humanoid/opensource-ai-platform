/** OpenVLA 결과 → 현재 Phase → Phase 연동 설정의 카드. */

import { resolveTaskPhase } from "./planner_task_flow.js";
import { primaryPolicyIdFromRule } from "./planner_task_triggers.js";

/** phaseId 에 묶인 카드. 없으면 null. */
export function findPhaseCard(rules, phaseId) {
  const want = String(phaseId || "").trim();
  if (!want) return null;
  const list = Array.isArray(rules) ? rules : [];
  return list.find((rule) => String(rule?.phase_id || rule?.id || "").trim() === want) || null;
}

/**
 * 현재 Phase(OpenVLA 다음 Phase의 바로 앞 Phase) 카드와 그 카드의 첫 LeRobot Policy.
 * @returns {{ policyId: string, rule: object | null, phase: object | null }}
 */
export function matchPlannerTaskPolicy(rules, { openvla, phaseRows }) {
  const { current } = resolveTaskPhase(openvla, phaseRows);
  const rule = current ? findPhaseCard(rules, current.id) : null;
  return {
    policyId: rule ? primaryPolicyIdFromRule(rule) : "",
    rule,
    phase: current,
  };
}
