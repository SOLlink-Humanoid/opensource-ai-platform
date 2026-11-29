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
};

export const TASK_FLOW_FIELD_NAMES = Object.keys(TASK_FLOW_FIELDS);

export function normalizeTaskFlowSettings(raw) {
  const out = {};
  for (const [key, [fallback, min, max]] of Object.entries(TASK_FLOW_FIELDS)) {
    const value = raw?.[key];
    const n = value === "" || value == null ? NaN : Number(value);
    out[key] = Number.isFinite(n) ? Math.min(max, Math.max(min, n)) : fallback;
  }
  return out;
}

/** 목표 자세 수렴을 보는 부위. 실제 관절값을 읽을 수 있는 것은 양팔뿐이다 (손은 읽지 못한다). */
const TARGET_ARM_PARTS = [
  ["왼팔", /_arm_l_/],
  ["오른팔", /_arm_r_/],
];

/**
 * 목표 자세(Phase에 설정한 자세)와 지금 관절값의 팔별 오차: 그 팔 관절들의 |목표 − 현재| 합 (rad).
 * 양쪽에 모두 값이 있는 관절만 센다. 비교할 팔 관절이 하나도 없으면 null.
 * @returns {{ parts: { label: string, error: number }[], worst: number } | null}
 */
export function armTargetErrors(targetJoints, positions) {
  const parts = [];
  for (const [label, pattern] of TARGET_ARM_PARTS) {
    let error = 0;
    let count = 0;
    for (const [name, target] of Object.entries(targetJoints || {})) {
      if (!pattern.test(name)) continue;
      const now = positions?.[name];
      if (target == null || now == null) continue;
      const diff = Number(target) - Number(now);
      if (!Number.isFinite(diff)) continue;
      error += Math.abs(diff);
      count += 1;
    }
    if (count) parts.push({ label, error });
  }
  if (!parts.length) return null;
  return { parts, worst: Math.max(...parts.map((part) => part.error)) };
}

/** "왼팔 0.04 · 오른팔 3.30 rad" */
export function formatArmTargetErrors(errors) {
  if (!errors) return "오차를 알 수 없음";
  return `${errors.parts.map((part) => `${part.label} ${part.error.toFixed(2)}`).join(" · ")} rad`;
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
