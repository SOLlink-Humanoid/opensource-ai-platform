/** Phase 카드의 실행 동작(허리 · OpenVLA Adapter · LeRobot Policy) 정규화·순차 실행. */

import { appendPlannerTaskLog, appendPlannerTaskStage } from "./planner_task_log.js";

export const ACTION_KINDS = {
  waist: "허리 이동",
  openvla_adapter: "OpenVLA Adapter 변경",
  lerobot_policy: "LeRobot Policy",
};

function newActionId() {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `act-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

const POLICY_MOTION_SPEED_DEFAULT = 0.01;

export function defaultActionStep(kind) {
  const token = String(kind || "").trim();
  const step = {
    id: newActionId(),
    kind: token,
    policy_id: "",
    section: "",
    waist_mode: token === "waist" ? "partial" : "",
    waist_partial_file: "",
    waist_pose_name: "",
    waist_speed: 0.1,
  };
  if (token === "lerobot_policy") {
    step.motion_speed = POLICY_MOTION_SPEED_DEFAULT;
  }
  return step;
}

export function normalizeActions(rule) {
  if (!rule || typeof rule !== "object") return [];
  if (Array.isArray(rule.actions) && rule.actions.length) {
    return rule.actions.map((raw) => {
      const kind = String(raw?.kind || "").trim();
      return {
        ...defaultActionStep(kind),
        ...raw,
        id: raw?.id || newActionId(),
        kind,
      };
    });
  }
  const steps = [];
  const waist = String(rule.waist_mode || "")
    .trim()
    .toLowerCase();
  if (waist && waist !== "none" && waist !== "skip") {
    steps.push({
      id: newActionId(),
      kind: "waist",
      waist_mode: waist,
      waist_partial_file: String(rule.waist_partial_file || ""),
      waist_pose_name: String(rule.waist_pose_name || ""),
      waist_speed: Number(rule.waist_speed) || 0.1,
    });
  }
  const policy = String(rule.policy_id || "").trim();
  if (policy) {
    steps.push({
      id: newActionId(),
      kind: "lerobot_policy",
      policy_id: policy,
    });
  }
  return steps;
}

function waistStepReady(step) {
  const mode = String(step?.waist_mode || "")
    .trim()
    .toLowerCase();
  if (!mode || mode === "none" || mode === "skip") return false;
  if (mode === "partial") {
    return Boolean(
      String(step.waist_partial_file || "").trim() &&
        String(step.waist_pose_name || "").trim()
    );
  }
  if (mode === "phase") return true;
  return false;
}

function adapterStepReady(step) {
  return (
    String(step?.kind || "") === "openvla_adapter" &&
    Boolean(String(step.section || "").trim())
  );
}

function policyStepReady(step) {
  return (
    String(step?.kind || "") === "lerobot_policy" &&
    Boolean(String(step.policy_id || "").trim())
  );
}

/** 필요한 값이 모두 채워져 실제로 실행할 수 있는 동작만, 설정한 순서대로. */
export function runnableActionSteps(rule) {
  return normalizeActions(rule).filter((step) => {
    const kind = String(step.kind || "");
    if (kind === "waist") return waistStepReady(step);
    if (kind === "openvla_adapter") return adapterStepReady(step);
    if (kind === "lerobot_policy") return policyStepReady(step);
    return false;
  });
}

export function ruleHasRunnableActions(rule) {
  return runnableActionSteps(rule).length > 0;
}

/**
 * 이 카드로 넘어오는 즉시 실행 중인 LeRobot Policy를 멈춰야 하는지: 허리 이동이나
 * OpenVLA Adapter 변경이 있는 카드. LeRobot Policy만 있는 카드는 같은 Policy면 그대로
 * 이어 가고 다른 Policy면 시작할 때 교체하므로 여기서 멈추지 않는다.
 */
export function ruleInterruptsRunningPolicy(rule) {
  return runnableActionSteps(rule).some(
    (step) => step.kind === "waist" || step.kind === "openvla_adapter"
  );
}

export function primaryPolicyIdFromRule(rule) {
  for (const step of normalizeActions(rule)) {
    if (policyStepReady(step)) {
      return String(step.policy_id).trim();
    }
  }
  return "";
}

/**
 * 카드의 동작을 위에서부터 차례대로 실행한다. 로봇을 움직이는 일은 모두 hooks 가 한다.
 *
 * hooks:
 *   moveWaist(step, rule) → boolean        허리 이동이 끝나면 true
 *   applySection(section) → boolean        OpenVLA Adapter 변경
 *   inferOpenvla() → boolean               Adapter 변경 직후 OpenVLA 탐지 1회
 *   startPolicy(policyId, step) → gate | null    LeRobot Policy 시작 (실패 시 null)
 *   finishPolicy(gate)                     움직임이 멎을 때까지 기다린 뒤 Policy 중지
 *   onStep(step | null)                    지금 실행 중인 동작 표시
 *
 * LeRobot Policy 뒤에 동작이 더 있으면 그 Policy가 끝난 뒤(finishPolicy) 다음으로 넘어간다.
 * 마지막 동작이 LeRobot Policy 이면 실행 중인 채로 두고 그 gate 를 돌려준다.
 *
 * @returns {Promise<{ ok: boolean, gate: object | null }>}
 */
export async function executeTaskRuleActions(rule, { signal, hooks }) {
  const steps = runnableActionSteps(rule);
  const skipped = normalizeActions(rule).length - steps.length;
  if (skipped > 0) {
    appendPlannerTaskLog(`값이 비어 있는 동작 ${skipped}개는 건너뜁니다`, { level: "err" });
  }
  let gate = null;
  try {
    for (let i = 0; i < steps.length; i += 1) {
      if (signal?.aborted) throw new DOMException("aborted", "AbortError");
      const step = steps[i];
      const kind = String(step.kind || "");
      const head = `동작 ${i + 1}/${steps.length}`;
      hooks.onStep?.(step);
      if (kind === "waist") {
        appendPlannerTaskStage(head, `허리 이동 (${step.waist_pose_name})`);
        if (!(await hooks.moveWaist(step, rule))) return { ok: false, gate: null };
      } else if (kind === "openvla_adapter") {
        const section = String(step.section || "").trim();
        appendPlannerTaskStage(head, `OpenVLA Adapter → Section ${section}`);
        if (!(await hooks.applySection(section))) {
          appendPlannerTaskLog(`OpenVLA Adapter 변경 실패: Section ${section}`, { level: "err" });
          return { ok: false, gate: null };
        }
        if (hooks.inferOpenvla && !(await hooks.inferOpenvla())) {
          appendPlannerTaskLog(`OpenVLA Adapter 변경 후 탐지 실패: Section ${section}`, {
            level: "err",
          });
          return { ok: false, gate: null };
        }
      } else if (kind === "lerobot_policy") {
        const policyId = String(step.policy_id || "").trim();
        appendPlannerTaskStage(head, `LeRobot Policy ${policyId}`);
        gate = await hooks.startPolicy(policyId, step);
        if (!gate) return { ok: false, gate: null };
        if (i < steps.length - 1) {
          await hooks.finishPolicy(gate);
          gate = null;
        }
      }
    }
  } finally {
    hooks.onStep?.(null);
  }
  return { ok: true, gate };
}
