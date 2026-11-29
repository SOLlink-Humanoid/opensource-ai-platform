/** Task Planner tab: combined YOLO / OpenVLA / LeRobot inference status. */

import {
  applyOpenvlaResultPhaseDisplay,
  openvlaHasResultPhase,
} from "./openvla_phase_display.js";
import {
  clearOpenvlaPhasePartErrors,
  renderOpenvlaPhasePartErrorValues,
} from "./openvla_part_errors.js";
import { resolveTaskPhase } from "./planner_task_flow.js";
import { matchPlannerTaskPolicy } from "./planner_task_match.js";
import {
  getEffectivePlannerRules,
  policyDisplayName,
  setPlannerCurrentPhase,
} from "./planner_task_settings.js";
import { getYoloActiveTags } from "./yolo_tag_conditions.js";

const PLANNER_OPENVLA_ERR_PREFIX = "planner-openvla-phase-err-";

let plannerPaneChangeListener = null;

export function setPlannerPaneChangeListener(fn) {
  plannerPaneChangeListener = typeof fn === "function" ? fn : null;
}

function yoloActiveTagsForPlanner(yolo) {
  if (Array.isArray(yolo?.active_tags) && yolo.active_tags.length) {
    return yolo.active_tags.map((tag) => String(tag).trim()).filter(Boolean);
  }
  return getYoloActiveTags().map((tag) => String(tag).trim()).filter(Boolean);
}

function setPlannerYoloMeta(meta, message, { err = false, show = true } = {}) {
  if (!meta) return;
  if (!show || !message) {
    meta.hidden = true;
    meta.textContent = "";
    meta.classList.remove("err");
    return;
  }
  meta.hidden = false;
  meta.textContent = message;
  meta.classList.toggle("err", err);
}

function renderPlannerYolo(yolo) {
  const meta = document.getElementById("planner-yolo-meta");
  const root = document.getElementById("planner-yolo-overview");
  if (!root) return;

  root.innerHTML = "";
  if (yolo?.error) {
    setPlannerYoloMeta(meta, `오류: ${yolo.error}`, { err: true });
    return;
  }
  if (!yolo?.ready) {
    setPlannerYoloMeta(meta, "대기 중…");
    const empty = document.createElement("p");
    empty.className = "planner-model-empty";
    empty.textContent = "—";
    root.appendChild(empty);
    return;
  }

  setPlannerYoloMeta(meta, null, { show: false });

  const tags = yoloActiveTagsForPlanner(yolo);
  if (!tags.length) {
    const empty = document.createElement("span");
    empty.className = "yolo-tag-active-empty";
    empty.textContent = "활성 태그 없음";
    root.appendChild(empty);
    return;
  }

  const wrap = document.createElement("div");
  wrap.className = "yolo-tag-active";
  for (const tag of tags) {
    const chip = document.createElement("span");
    chip.className = "yolo-tag-active-chip";
    chip.textContent = tag;
    wrap.appendChild(chip);
  }
  root.appendChild(wrap);
}

/** 현재 Phase(다음 Phase의 바로 앞 Phase)가 실행하도록 설정된 LeRobot Policy. */
function renderPlannerLerobotPolicyMatch({ openvla, phaseRows }) {
  const root = document.getElementById("planner-lerobot-match");
  if (!(root instanceof HTMLElement)) return;

  const rules = getEffectivePlannerRules();
  if (!rules.length) {
    root.hidden = true;
    root.textContent = "";
    root.classList.remove("is-match", "is-empty");
    root.dataset.policyId = "";
    return;
  }

  const policyId = matchPlannerTaskPolicy(rules, { openvla, phaseRows }).policyId;

  root.dataset.policyId = policyId;
  root.classList.toggle("is-match", Boolean(policyId));
  root.classList.toggle("is-empty", !policyId);

  if (policyId) {
    root.hidden = false;
    root.textContent = policyDisplayName(policyId);
    return;
  }
  root.hidden = true;
  root.textContent = "";
}

function renderPlannerOpenvlaPhaseProfile(profileName) {
  const el = document.getElementById("planner-openvla-phase-profile");
  if (!el) return;
  const text = String(profileName || "").trim();
  el.textContent = text || "—";
}

function renderPlannerOpenvlaInferenceSection(sectionId) {
  const el = document.getElementById("planner-openvla-inference-section");
  if (!el) return;
  const text = String(sectionId || "").trim();
  el.textContent = text ? `Section ${text}` : "—";
}

/**
 * OpenVLA가 출력한 다음 Phase에 도달하기 전까지는 그 앞 Phase가 현재 Phase다.
 * Task 실행 패널의 "현재 Phase"와 Phase 연동 설정의 카드를 함께 하이라이트한다.
 */
function renderPlannerCurrentPhase(openvla, rows, phaseProfile) {
  const current = resolveTaskPhase(openvla, rows).current;
  const el = document.getElementById("planner-current-phase");
  if (el instanceof HTMLElement) {
    el.classList.toggle("is-active", Boolean(current));
    if (current) {
      const name = String(current.description || "").trim() || "(unknown phase)";
      el.textContent = `${current.number} - ${name}`;
    } else {
      el.textContent = "—";
    }
  }
  setPlannerCurrentPhase(phaseProfile, current?.id);
}

function renderPlannerOpenvlaPhaseBlock(openvla, phaseRows, phaseProfile) {
  const phaseEl = document.getElementById("planner-predicted-phase");
  if (!phaseEl) return;

  const rows = phaseRows ?? [];
  const hasResult = openvlaHasResultPhase(openvla);
  applyOpenvlaResultPhaseDisplay(phaseEl, openvla, rows, hasResult);
  renderPlannerCurrentPhase(openvla, rows, phaseProfile);

  if (!hasResult) {
    clearOpenvlaPhasePartErrors(PLANNER_OPENVLA_ERR_PREFIX);
    return;
  }
  renderOpenvlaPhasePartErrorValues(
    openvla,
    openvla.target_phase_pose,
    hasResult,
    PLANNER_OPENVLA_ERR_PREFIX
  );
}

function renderOpenvlaInference(openvla, phaseRows, phaseProfile, inferenceSection) {
  renderPlannerOpenvlaInferenceSection(inferenceSection);
  renderPlannerOpenvlaPhaseProfile(phaseProfile);
  const grid = document.getElementById("planner-inference-grid");
  const meta = document.getElementById("planner-openvla-meta");

  if (meta) {
    if (openvla?.error) {
      meta.hidden = false;
      meta.textContent = `오류: ${openvla.error}`;
      meta.classList.add("err");
    } else if (openvla?.engine_status === "loading") {
      meta.hidden = false;
      meta.textContent = "모델 로딩 중…";
      meta.classList.remove("err");
    } else if (openvla?.ready) {
      meta.hidden = true;
      meta.textContent = "";
      meta.classList.remove("err");
    } else if (openvla?.engine_ready === false) {
      meta.hidden = false;
      meta.textContent = openvla.engine_error || "엔진 준비 안 됨";
      meta.classList.add("err");
    } else {
      meta.hidden = false;
      meta.textContent = "대기 중…";
      meta.classList.remove("err");
    }
  }

  if (!openvla?.ready) {
    if (grid) grid.hidden = true;
    renderPlannerOpenvlaPhaseBlock(openvla, phaseRows, phaseProfile);
    return;
  }

  if (grid) grid.hidden = false;
  renderPlannerOpenvlaPhaseBlock(openvla, phaseRows, phaseProfile);
}

export function renderPlannerPanel(body) {
  const openvla = body.openvla ?? {};
  const phaseRows = body.openvlaPhaseRows ?? [];
  const phaseProfile = body.openvlaPhaseProfile ?? "";
  const inferenceSection = body.openvlaInferenceSection ?? "";
  const yolo = body.yolo ?? {};
  renderPlannerYolo(yolo);
  renderOpenvlaInference(openvla, phaseRows, phaseProfile, inferenceSection);
  renderPlannerLerobotPolicyMatch({ openvla, phaseRows });
}

function setPlannerSidePane(paneId) {
  const panes = {
    run: document.getElementById("planner-pane-run"),
    settings: document.getElementById("planner-pane-settings"),
  };
  const tabs = document.querySelectorAll(".openvla-bookmark[data-planner-pane]");
  for (const tab of tabs) {
    const active = tab.dataset.plannerPane === paneId;
    tab.classList.toggle("is-active", active);
    tab.setAttribute("aria-selected", active ? "true" : "false");
  }
  for (const [key, el] of Object.entries(panes)) {
    if (!el) continue;
    el.hidden = key !== paneId;
  }
  plannerPaneChangeListener?.(paneId);
}

function bindPlannerSideBookmarks() {
  const nav = document.getElementById("planner-bookmarks");
  if (!nav || nav.dataset.bound === "1") return;
  nav.dataset.bound = "1";
  nav.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof HTMLElement)) return;
    const tab = target.closest(".openvla-bookmark[data-planner-pane]");
    if (!tab) return;
    const paneId = tab.dataset.plannerPane;
    if (!paneId) return;
    setPlannerSidePane(paneId);
  });
}

export function initPlannerPanel() {
  bindPlannerSideBookmarks();
}