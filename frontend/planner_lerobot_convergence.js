/** Task Planner: LeRobot live command vs OpenVLA target (trend-colored part errors). */

import { OPENVLA_PHASE_ERR_PARTS } from "./openvla_part_errors.js";

const GAP_ERR_PREFIX = "planner-lerobot-gap-err-";
const IMPROVE_EPS = 0.002;
const WORSEN_EPS = 0.002;
const HUE_STEP = 24;
const HUE_GREEN = 142;
const HUE_RED = 0;
const HUE_NEUTRAL = 48;

let gapApiPost = null;
let gapInFlight = false;
let gapContextKey = "";
const partTrend = new Map();

function gapErrId(part) {
  return `${GAP_ERR_PREFIX}${part.replaceAll("_", "-")}`;
}

function magnitudeHue(value) {
  const t = Math.min(1, Math.max(0, value) / 1.5);
  return Math.round(HUE_NEUTRAL + (HUE_GREEN - HUE_NEUTRAL) * (1 - t));
}

function trendColor(hue) {
  return `hsl(${hue} 70% 58%)`;
}

function updatePartTrend(part, value, tick) {
  if (value == null || !Number.isFinite(value)) {
    partTrend.delete(part);
    return null;
  }
  let row = partTrend.get(part);
  if (!row) {
    row = { last: value, hue: magnitudeHue(value), lastTick: tick };
    partTrend.set(part, row);
    return row.hue;
  }
  if (tick != null && row.lastTick === tick) {
    return row.hue;
  }
  const delta = value - row.last;
  if (delta < -IMPROVE_EPS) {
    row.hue = Math.min(HUE_GREEN, row.hue + HUE_STEP);
  } else if (delta > WORSEN_EPS) {
    row.hue = Math.max(HUE_RED, row.hue - HUE_STEP);
  }
  row.last = value;
  row.lastTick = tick ?? row.lastTick;
  return row.hue;
}

function setGapMetric(el, value, hue) {
  if (!(el instanceof HTMLElement)) return;
  el.innerHTML = "";
  if (value == null || !Number.isFinite(value)) {
    el.textContent = "—";
    el.style.color = "";
    return;
  }
  if (hue != null) {
    el.style.color = trendColor(hue);
  } else {
    el.style.color = "";
  }
  const num = document.createElement("span");
  num.className = "openvla-metric-num";
  num.textContent = value.toFixed(4);
  const unit = document.createElement("span");
  unit.className = "openvla-metric-unit";
  unit.textContent = " rad";
  el.appendChild(num);
  el.appendChild(unit);
}

export function setPlannerLerobotGapClient({ apiPost }) {
  gapApiPost = typeof apiPost === "function" ? apiPost : null;
}

export function resetPlannerLerobotGapTrends() {
  partTrend.clear();
  gapContextKey = "";
}

export function clearPlannerLerobotLiveGap({ message = "—" } = {}) {
  const wrap = document.getElementById("planner-lerobot-gap-wrap");
  const meta = document.getElementById("planner-lerobot-gap-meta");
  if (wrap instanceof HTMLElement) wrap.hidden = true;
  if (meta instanceof HTMLElement) {
    meta.hidden = false;
    meta.textContent = message;
    meta.classList.remove("err");
  }
  for (const [part] of OPENVLA_PHASE_ERR_PARTS) {
    const el = document.getElementById(gapErrId(part));
    if (el) {
      el.textContent = "—";
      el.style.color = "";
    }
  }
}

function renderGapMetrics(partErrors, publishTick) {
  const wrap = document.getElementById("planner-lerobot-gap-wrap");
  const meta = document.getElementById("planner-lerobot-gap-meta");
  if (wrap instanceof HTMLElement) wrap.hidden = false;
  if (meta instanceof HTMLElement) meta.hidden = true;

  for (const [part, key] of OPENVLA_PHASE_ERR_PARTS) {
    const el = document.getElementById(gapErrId(part));
    const raw = partErrors?.[key];
    const value = raw != null && Number.isFinite(Number(raw)) ? Number(raw) : null;
    const hue = updatePartTrend(part, value, publishTick);
    setGapMetric(el, value, hue);
  }
}

function shouldRefreshGap(openvla, { running }) {
  if (!running) return false;
  if (!openvla?.ready) return false;
  const target = openvla.target_joints;
  return target && typeof target === "object" && Object.keys(target).length > 0;
}

export async function refreshPlannerLerobotLiveGap(openvla, { running }) {
  if (!gapApiPost) return;
  const ctx = `${openvla?.frame_id ?? ""}|${running ? "1" : "0"}`;
  if (ctx !== gapContextKey) {
    gapContextKey = ctx;
    resetPlannerLerobotGapTrends();
  }
  if (!shouldRefreshGap(openvla, { running })) {
    clearPlannerLerobotLiveGap({
      message: running
        ? "OpenVLA 추론 결과가 없습니다"
        : "LeRobot 정책이 실행 중이 아닙니다",
    });
    return;
  }
  if (gapInFlight) return;
  gapInFlight = true;
  try {
    const data = await gapApiPost("/api/planner/lerobot-live-gap", {
      openvla_target_joints: openvla.target_joints || {},
      inferred_joints_by_part: openvla.inferred_joints_by_part || {},
    });
    if (!data?.available) {
      clearPlannerLerobotLiveGap({
        message: data?.error
          ? String(data.error)
          : "LeRobot 목표 데이터 대기 중…",
      });
      return;
    }
    if (!data?.ok) {
      clearPlannerLerobotLiveGap({ message: data?.error || "오차 계산 실패" });
      return;
    }
    renderGapMetrics(data.part_errors || {}, data.publish_tick);
  } catch (err) {
    clearPlannerLerobotLiveGap({
      message: err?.message ? String(err.message) : "오차 조회 실패",
    });
  } finally {
    gapInFlight = false;
  }
}