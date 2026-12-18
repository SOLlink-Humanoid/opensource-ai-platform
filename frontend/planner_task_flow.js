/** Task 흐름의 순수 로직: OpenVLA "다음 Phase" → 현재 Phase, 재탐지 설정값, 목표 자세 오차. */

import {
  openvlaHasResultPhase,
  openvlaPhaseRoundedNumber,
  openvlaPhaseRowForDisplayNumber,
} from "./openvla_phase_display.js";

const PHASE_NUMBER_EPS = 0.051;

/** 재탐지 설정: [기본값, 최소, 최대]. 백엔드 TaskFlowSettings 와 같은 범위다. */
const TASK_FLOW_FIELDS = {
  still_speed_rad_s: [0.012, 0.001, 0.5],
  still_hold_sec: [1.0, 0.2, 30],
  policy_min_run_sec: [3.0, 0, 120],
  converge_error_rad: [1.0, 0.01, 20],
  hand_converge_error_rad: [1.0, 0.01, 20],
};

export const TASK_FLOW_FIELD_NAMES = Object.keys(TASK_FLOW_FIELDS);

export function normalizeTaskFlowSettings(raw) {
  const out = {};
  for (const [key, [fallback, min, max]] of Object.entries(TASK_FLOW_FIELDS)) {
    const value = raw?.[key];
    const n = value === "" || value == null ? NaN : Number(value);
    out[key] = Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
  }
  out.recovery_pose_file = String(raw?.recovery_pose_file || "").trim();
  out.recovery_pose_name = String(raw?.recovery_pose_name || "").trim();
  const speed = Number(raw?.recovery_speed);
  out.recovery_speed = Number.isFinite(speed) ? Math.min(2.0, Math.max(0.01, speed)) : 0.05;
  const tagSet = new Set();
  const rawTags = raw?.recovery_required_tags;
  if (Array.isArray(rawTags)) {
    for (const part of rawTags) {
      const name = String(part || "").trim();
      if (name) tagSet.add(name);
    }
  }
  out.recovery_required_tags = [...tagSet];
  return out;
}

function normalizeTagName(raw) {
  return String(raw || "").trim().toLowerCase();
}

/** 다음 Phase로 넘어갈 때 활성 YOLO 태그 중 하나라도 맞아야 하는 태그 이름 목록. */
export function advanceTagNamesForNextPhase({
  currentRule,
  goalRule,
  sectionAdapterTags = [],
  flow,
}) {
  const names = new Set();
  const add = (raw) => {
    const token = String(raw || "").trim();
    if (token) names.add(token);
  };
  add(currentRule?.end_yolo_tag);
  add(goalRule?.yolo_tag);
  for (const tag of sectionAdapterTags || []) add(tag);
  const settings = normalizeTaskFlowSettings(flow || {});
  for (const tag of settings.recovery_required_tags || []) add(tag);
  return [...names];
}

/**
 * 활성 YOLO 태그 중 다음 Phase 전환 조건을 하나라도 만족하는지.
 * 전환 조건 태그가 하나도 없으면 검사하지 않는다 (통과).
 */
export function phaseAdvanceYoloGateSatisfied({ advanceTags, activeTags }) {
  const advance = (advanceTags || []).map(normalizeTagName).filter(Boolean);
  if (!advance.length) return true;
  const active = new Set((activeTags || []).map(normalizeTagName).filter(Boolean));
  return advance.some((tag) => active.has(tag));
}

/** @deprecated use phaseAdvanceYoloGateSatisfied — kept for older call sites. */
export function recoveryGateSatisfied(flow, activeTags) {
  const required = normalizeTaskFlowSettings(flow).recovery_required_tags;
  if (!required.length) return true;
  return phaseAdvanceYoloGateSatisfied({ advanceTags: required, activeTags });
}

export function recoveryConfigured(flow) {
  const settings = normalizeTaskFlowSettings(flow);
  return Boolean(settings.recovery_pose_file && settings.recovery_pose_name);
}

/**
 * 목표 자세 수렴을 보는 부위. 팔과 손은 따로 본다: 팔은 converge_error_rad,
 * 손은 hand_converge_error_rad 가 수렴 범위다.
 */
const TARGET_POSE_PARTS = [
  { label: "왼팔", pattern: /_arm_l_/, group: "arms" },
  { label: "오른팔", pattern: /_arm_r_/, group: "arms" },
  { label: "왼손", pattern: /_hand_l_/, group: "hands" },
  { label: "오른손", pattern: /_hand_r_/, group: "hands" },
];

/**
 * 목표 자세 오차 계산에서 빼는 관절. 고장 나서 명령을 따라가지 못하는 관절을 넣는다
 * (넣어 두면 그 관절 때문에 수렴·Task 종료가 막히지 않는다). 고치면 여기서 지운다.
 * - idx32_hand_l_thumb_abad_joint: 왼손 엄지 고장 (명령 1.64 rad, 실측 0 rad 근처에 머문다).
 */
export const TARGET_POSE_IGNORED_JOINTS = ["idx32_hand_l_thumb_abad_joint"];

const ignoredPoseJoints = new Set(TARGET_POSE_IGNORED_JOINTS);

/** 목표 자세에 (오차를 보는) 손 관절값이 들어 있는지. */
export function poseHasHandJoints(targetJoints) {
  return Object.keys(targetJoints || {}).some(
    (name) => /_hand_[lr]_/.test(name) && !ignoredPoseJoints.has(name)
  );
}

/**
 * 목표 자세(Phase에 설정한 자세)와 지금 관절값의 부위별 오차: 그 부위 관절들의
 * |목표 − 현재| 합 (rad). 양쪽에 모두 값이 있는 관절만 세고, TARGET_POSE_IGNORED_JOINTS 는 뺀다.
 * arms / hands 는 그 묶음에서 가장 큰 부위 오차이고, 비교할 관절이 없는 묶음은 null 이다.
 * 비교할 팔 관절이 하나도 없으면 전체가 null 이다 (손만으로는 수렴을 보지 않는다).
 * @returns {{ parts: { label: string, error: number }[], arms: number, hands: number | null } | null}
 */
export function targetPoseErrors(targetJoints, positions) {
  const parts = [];
  const worst = { arms: null, hands: null };
  for (const { label, pattern, group } of TARGET_POSE_PARTS) {
    let error = 0;
    let count = 0;
    for (const [name, target] of Object.entries(targetJoints || {})) {
      if (!pattern.test(name) || ignoredPoseJoints.has(name)) continue;
      const now = positions?.[name];
      if (target == null || now == null) continue;
      const diff = Number(target) - Number(now);
      if (!Number.isFinite(diff)) continue;
      error += Math.abs(diff);
      count += 1;
    }
    if (!count) continue;
    parts.push({ label, error });
    worst[group] = worst[group] == null ? error : Math.max(worst[group], error);
  }
  if (worst.arms == null) return null;
  return { parts, arms: worst.arms, hands: worst.hands };
}

/** 양팔이 팔 수렴 범위 안이고, 손을 비교할 수 있으면 양손도 손 수렴 범위 안인지. */
export function poseWithinRange(errors, flow) {
  if (!errors || errors.arms > flow.converge_error_rad) return false;
  return errors.hands == null || errors.hands <= flow.hand_converge_error_rad;
}

/** "왼팔 0.04 · 오른팔 3.30 · 왼손 0.10 · 오른손 0.12 rad" */
export function formatTargetPoseErrors(errors) {
  if (!errors) return "오차를 알 수 없음";
  return `${errors.parts.map((part) => `${part.label} ${part.error.toFixed(2)}`).join(" · ")} rad`;
}

/** "양팔 모두 1 rad · 양손 모두 0.5 rad 이하" (withHands 가 아니면 팔만). */
export function formatPoseRange(flow, withHands) {
  const arms = `양팔 모두 ${flow.converge_error_rad} rad`;
  if (!withHands) return `${arms} 이하`;
  return `${arms} · 양손 모두 ${flow.hand_converge_error_rad} rad 이하`;
}

/** Phase 연동 설정의 카드가 되는 정수 Phase (1.1 같은 경유 Phase 제외), 번호순. */
export function mainPhaseRows(rows) {
  return (rows || [])
    .filter((row) => {
      if (!row || typeof row !== "object") return false;
      if (row.after_phase != null && row.after_phase !== "") return false;
      const n = Number(row.number);
      return Number.isFinite(n) && Math.abs(n - Math.round(n)) < 0.001;
    })
    .sort((a, b) => Number(a.number) - Number(b.number));
}

/** 프로필의 마지막 Phase (번호가 가장 큰 행). Phase가 둘 미만이면 null. */
export function lastPhaseRow(rows) {
  const numbered = (rows || []).filter(
    (row) => row && typeof row === "object" && Number.isFinite(Number(row.number))
  );
  if (numbered.length < 2) return null;
  return numbered.reduce((last, row) => (Number(row.number) > Number(last.number) ? row : last));
}

export function taskPhaseLabel(row) {
  if (!row) return "—";
  const n = Number(row.number);
  const head = Number.isFinite(n) ? String(Math.round(n * 10) / 10) : "?";
  const desc = String(row.description || "").trim();
  return desc ? `Phase ${head} — ${desc}` : `Phase ${head}`;
}

/**
 * OpenVLA는 지금 화면 다음에 올 Phase를 출력한다. 그 Phase에 도달하기 전까지는
 * 바로 앞의 정수 Phase가 현재 Phase다 (다음 Phase 2 또는 1.1 → 현재 Phase 1).
 * 다음 Phase가 첫 Phase이거나 해석할 수 없으면 current 는 null 이다.
 */
export function resolveTaskPhase(openvla, phaseRows) {
  const none = { predictedNumber: null, predictedRow: null, current: null };
  if (!openvlaHasResultPhase(openvla)) return none;
  const rounded = openvlaPhaseRoundedNumber(openvla, phaseRows);
  if (rounded == null || rounded < 0) return none;
  const predictedRow = openvlaPhaseRowForDisplayNumber(rounded, phaseRows);
  const rowNumber = Number(predictedRow?.number);
  const predictedNumber = Number.isFinite(rowNumber) ? rowNumber : rounded;
  let current = null;
  for (const row of mainPhaseRows(phaseRows)) {
    if (Number(row.number) < predictedNumber - PHASE_NUMBER_EPS) current = row;
    else break;
  }
  return { predictedNumber, predictedRow, current };
}
