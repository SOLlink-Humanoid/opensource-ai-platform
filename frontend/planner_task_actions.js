/** Task 규칙의 실행 단계(허리 · LeRobot Policy) 정규화·실행. */

import { appendPlannerTaskLog, appendPlannerTaskStage } from "./planner_task_log.js";
import { applyTaskWaistStep } from "./planner_task_waist.js";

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

export function defaultActionStep(kind) {
  const token = String(kind || "").trim();
  return {
    id: newActionId(),
    kind: token,
    policy_id: "",
    section: "",
    waist_mode: token === "waist" ? "partial" : "",
    waist_partial_file: "",
    waist_pose_name: "",
    waist_speed: 0.05,
  };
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
      waist_speed: Number(rule.waist_speed) || 0.05,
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

export function ruleHasRunnableActions(rule) {
  const steps = normalizeActions(rule);
  return steps.some((step) => {
    const kind = String(step.kind || "");
    if (kind === "waist") return waistStepReady(step);
    if (kind === "openvla_adapter") return adapterStepReady(step);
    if (kind === "lerobot_policy") return policyStepReady(step);
    return false;
  });
}

export function primaryPolicyIdFromRule(rule) {
  for (const step of normalizeActions(rule)) {
    if (policyStepReady(step)) {
      return String(step.policy_id).trim();
    }
  }
  return "";
}

export function ruleExecutionSignature(rule, ruleIndex) {
  const steps = normalizeActions(rule);
  const parts = steps.map((step) => {
    const kind = String(step.kind || "");
    if (kind === "openvla_adapter") {
      return `a:${step.section}`;
    }
    if (kind === "lerobot_policy") {
      return `p:${step.policy_id}`;
    }
    if (kind === "waist") {
      return [
        "w",
        step.waist_mode,
        step.waist_partial_file,
        step.waist_pose_name,
        step.waist_speed,
      ].join(":");
    }
    return `?:${step.id}`;
  });
  return `${ruleIndex}|${rule?.id || ""}|${parts.join(">")}`;
}

export function describeActionStepsBrief(rule) {
  const steps = normalizeActions(rule);
  if (!steps.length) return "실행 단계 없음";
  return steps
    .map((step, i) => {
      const kind = String(step.kind || "");
      if (kind === "openvla_adapter") {
        const sec = String(step.section || "").trim();
        return `${i + 1}. Adapter ${sec || "—"}`;
      }
      if (kind === "lerobot_policy") {
        const id = String(step.policy_id || "").trim();
        return `${i + 1}. Policy ${id || "—"}`;
      }
      if (kind === "waist") {
        const mode = String(step.waist_mode || "");
        if (mode === "partial") {
          return `${i + 1}. 허리 ${step.waist_pose_name || "—"}`;
        }
        if (mode === "phase") {
          return `${i + 1}. 허리(Phase pose)`;
        }
        return `${i + 1}. 허리`;
      }
      return `${i + 1}. —`;
    })
    .join(" → ");
}

export async function executeTaskRuleActions(
  rule,
  { apiPost, signal, ensurePolicy, currentPolicyId }
) {
  const steps = normalizeActions(rule).filter((step) => {
    const kind = String(step.kind || "");
    if (kind === "waist") return waistStepReady(step);
    if (kind === "openvla_adapter") return adapterStepReady(step);
    if (kind === "lerobot_policy") return policyStepReady(step);
    return false;
  });

  let policyId = String(currentPolicyId || "");
  let stepNo = 0;

  for (const step of steps) {
    stepNo += 1;
    if (signal?.aborted) {
      throw new DOMException("aborted", "AbortError");
    }
    const kind = String(step.kind || "");
    if (kind === "waist") {
      appendPlannerTaskStage("실행", `단계 ${stepNo}/${steps.length} — 허리 이동`);
      const waistRes = await applyTaskWaistStep(step, rule, { apiPost, signal });
      if (waistRes?.ok === false) {
        return { ok: false, policyId: "" };
      }
      continue;
    }
    if (kind === "openvla_adapter") {
      const section = String(step.section || "").trim();
      appendPlannerTaskStage(
        "실행",
        `단계 ${stepNo}/${steps.length} — OpenVLA Section ${section}`
      );
      try {
        await apiPost("/api/openvla/section", { section });
        appendPlannerTaskLog(`OpenVLA Section → ${section}`, { level: "ok" });
      } catch (err) {
        appendPlannerTaskLog(`Section 변경 실패: ${err?.message || err}`, { level: "err" });
        return { ok: false, policyId: "" };
      }
      continue;
    }
    if (kind === "lerobot_policy") {
      const nextId = String(step.policy_id || "").trim();
      appendPlannerTaskStage(
        "실행",
        `단계 ${stepNo}/${steps.length} — LeRobot Policy ${nextId}`
      );
      policyId = await ensurePolicy(nextId, policyId, signal);
      if (!policyId) {
        return { ok: false, policyId: "" };
      }
      continue;
    }
  }

  appendPlannerTaskLog(`실행 순서 완료 (${steps.length}단계)`, { level: "ok" });
  return { ok: true, policyId: policyId || primaryPolicyIdFromRule(rule) };
}