/** Compare live YOLO + OpenVLA to Task 설정 triggers → LeRobot policy. */

import {
  buildTriggerSnapshot,
  openvlaPredictedPhaseId,
  primaryPolicyIdFromRule,
  triggerIsRunnable,
  triggerMatches,
  yoloLabelCounts,
} from "./planner_task_triggers.js";

export { openvlaPredictedPhaseId, yoloLabelCounts };

/**
 * @returns {{ policyId: string, rule: object | null, index: number } | null}
 */
export function matchPlannerTaskPolicy(
  rules,
  { yolo, openvla, phaseRows, phaseProfile, motionComplete = false }
) {
  const list = Array.isArray(rules) ? rules : [];
  if (!list.length) return null;

  const snapshot = buildTriggerSnapshot({
    yolo,
    openvla,
    phaseRows,
    phaseProfile,
    motionComplete,
  });

  for (let i = 0; i < list.length; i += 1) {
    const rule = list[i];
    if (!rule) continue;
    if (!triggerMatches(rule, snapshot)) continue;
    if (!triggerIsRunnable(rule)) continue;
    const policyId = primaryPolicyIdFromRule(rule);
    return {
      policyId,
      rule,
      index: i,
    };
  }
  return { policyId: "", rule: null, index: -1 };
}