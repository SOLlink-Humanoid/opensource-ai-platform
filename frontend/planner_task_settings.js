/** Task Planner → Phase 연동 설정: Phase별 실행 동작과 OpenVLA 재탐지 조건 편집. */

import { TASK_FLOW_FIELD_NAMES, normalizeTaskFlowSettings } from "./planner_task_flow.js";
import {
  ACTION_KINDS,
  defaultActionStep,
  defaultTrigger,
  normalizeTrigger,
} from "./planner_task_triggers.js";

const LOCAL_RULES_KEY = "oap-planner-task-policy-rules";

let settingsDeps = null;
/** @type {{ active_phase_profile: string, by_phase_profile: Record<string, { triggers: object[] }>, flow: object }} */
let taskDoc = {
  active_phase_profile: "",
  by_phase_profile: {},
  flow: normalizeTaskFlowSettings(null),
};
/** Task Planner가 표시 중인 현재 Phase (카드 하이라이트). */
let currentPhaseMark = { profile: "", phaseId: "" };
/** Task가 지금 실행 중인 동작의 id. */
let runningActionId = "";
/** OpenVLA phase profile name used for current Task 실행. */
let runtimePhaseProfileName = "";
/** Phase profile name open in Phase 연동 설정 UI. */
let activeEditPhaseProfile = "";

let rules = [];
let catalog = {
  profiles: {},
  activeProfile: "",
  policies: [],
  openvlaSections: [],
  partialWaist: [],
  fullBodyPoseFiles: [],
  yoloTagNames: [],
};
let saveTimer = null;
let loaded = false;

export function setPlannerTaskSettingsDeps(d) {
  settingsDeps = d && typeof d === "object" ? d : null;
}

async function plannerApi(path, options) {
  const res = await fetch(path, { cache: "no-store", ...options });
  if (!res.ok) {
    let detail = `${res.status} ${path}`;
    try {
      const body = await res.json();
      if (body.detail) detail = String(body.detail);
    } catch {
      /* ignore */
    }
    throw new Error(detail);
  }
  return res.json();
}

function isMainIntegerPhaseRow(row) {
  if (!row || typeof row !== "object") return false;
  if (row.after_phase != null && row.after_phase !== "") return false;
  const n = Number(row.number);
  if (!Number.isFinite(n)) return true;
  return Math.abs(n - Math.round(n)) < 0.001;
}

function openvlaPhaseRowsForProfile(profileName) {
  const key = String(profileName || "").trim();
  const bucket = catalog.profiles?.[key];
  const raw = Array.isArray(bucket?.phases) ? [...bucket.phases] : [];
  let rows = raw.filter(isMainIntegerPhaseRow);
  if (!rows.length && raw.length) {
    rows = raw.filter((row) => !Array.isArray(row.waypoints) || row.waypoints.length === 0);
    rows = rows.filter(isMainIntegerPhaseRow);
  }
  rows.sort((a, b) => {
    const na = Number(a?.number);
    const nb = Number(b?.number);
    if (Number.isFinite(na) && Number.isFinite(nb) && na !== nb) return na - nb;
    return String(a?.id || "").localeCompare(String(b?.id || ""));
  });
  return rows;
}

function phaseCardTitle(phase) {
  const n = Number(phase?.number);
  const head = Number.isFinite(n) ? String(Math.round(n)) : "?";
  const desc = String(phase?.description || "").trim();
  return desc ? `Phase ${head} — ${desc}` : `Phase ${head}`;
}

function bindStepToOpenvlaPhase(step, profileName, phase) {
  const pid = String(phase?.id || "").trim();
  if (!pid) return normalizeTrigger(step);
  return normalizeTrigger({
    ...(step && typeof step === "object" ? step : {}),
    id: pid,
    phase_id: pid,
    openvla_profile: profileName,
    openvla_phase_id: pid,
  });
}

function syncPhaseTriggersForProfile(profileName) {
  const name = String(profileName || "").trim();
  if (!name) return;
  const bucket = ensurePhaseProfileBucket(name);
  if (!bucket) return;
  const phases = openvlaPhaseRowsForProfile(name);
  if (!phases.length) {
    bucket.triggers = [];
    return;
  }
  const prev = Array.isArray(bucket.triggers) ? bucket.triggers : [];
  const byPhaseId = new Map();
  for (const row of prev) {
    const key = String(row?.phase_id || row?.id || "").trim();
    if (key) byPhaseId.set(key, row);
  }
  const unmapped = prev.filter((row) => {
    const key = String(row?.phase_id || row?.id || "").trim();
    return !key || !phases.some((p) => String(p.id) === key);
  });
  const next = [];
  for (let i = 0; i < phases.length; i += 1) {
    const phase = phases[i];
    const pid = String(phase.id || "").trim();
    if (!pid) continue;
    let step = byPhaseId.get(pid);
    if (!step && unmapped.length) {
      step = unmapped.shift();
    }
    next.push(bindStepToOpenvlaPhase(step || defaultTrigger(), name, phase));
  }
  bucket.triggers = next;
}

function openvlaPhaseProfileNames() {
  const keys = Object.keys(catalog.profiles || {});
  if (keys.length) return keys.sort((a, b) => a.localeCompare(b));
  return Object.keys(taskDoc.by_phase_profile || {}).sort((a, b) => a.localeCompare(b));
}

function ensurePhaseProfileBucket(name) {
  const key = String(name || "").trim();
  if (!key) return null;
  if (!taskDoc.by_phase_profile[key]) {
    taskDoc.by_phase_profile[key] = { triggers: [] };
  }
  return taskDoc.by_phase_profile[key];
}

function normalizeTaskDoc(raw) {
  const flow = normalizeTaskFlowSettings(raw?.flow);
  if (raw?.by_phase_profile && typeof raw.by_phase_profile === "object") {
    const by_phase_profile = {};
    for (const [name, bucket] of Object.entries(raw.by_phase_profile)) {
      const key = String(name).trim();
      if (!key) continue;
      const triggers = Array.isArray(bucket?.triggers)
        ? bucket.triggers.map((t) => normalizeTrigger(t))
        : [];
      by_phase_profile[key] = { triggers };
    }
    let active = String(raw.active_phase_profile || "").trim();
    if (!active || !by_phase_profile[active]) {
      active = Object.keys(by_phase_profile)[0] || "기본";
    }
    if (!Object.keys(by_phase_profile).length) {
      by_phase_profile[active] = { triggers: [] };
    }
    return { active_phase_profile: active, by_phase_profile, flow };
  }
  const by_phase_profile = {};
  if (Array.isArray(raw?.profiles)) {
    for (const row of raw.profiles) {
      const name = String(row?.name || row?.id || "").trim();
      if (!name) continue;
      by_phase_profile[name] = {
        triggers: Array.isArray(row.triggers) ? row.triggers.map((t) => normalizeTrigger(t)) : [],
      };
    }
  }
  if (!Object.keys(by_phase_profile).length && Array.isArray(raw?.rules)) {
    by_phase_profile.기본 = { triggers: raw.rules.map((t) => normalizeTrigger(t)) };
  }
  if (!Object.keys(by_phase_profile).length) {
    by_phase_profile.기본 = { triggers: [] };
  }
  let active = String(raw?.active_phase_profile || raw?.active_profile_id || "").trim();
  if (!active || !by_phase_profile[active]) {
    active = Object.keys(by_phase_profile)[0];
  }
  return { active_phase_profile: active, by_phase_profile, flow };
}

function getTriggersBucket(name) {
  const key = String(name || "").trim();
  if (!key) return null;
  return taskDoc.by_phase_profile[key] || null;
}

function getActiveEditBucket() {
  const name = activeEditPhaseProfile || taskDoc.active_phase_profile;
  ensurePhaseProfileBucket(name);
  return getTriggersBucket(name);
}

function commitTriggersToActiveEditProfile() {
  // 카드가 아직 그려지지 않았으면 DOM에는 저장할 것이 없다 (빈 목록으로 덮어쓰지 않는다).
  const list = document.getElementById("planner-task-rules-list");
  if (!list?.querySelector(".planner-task-rule")) return;
  const name = activeEditPhaseProfile || taskDoc.active_phase_profile;
  const bucket = ensurePhaseProfileBucket(name);
  if (!bucket) return;
  bucket.triggers = collectRulesFromDom();
}

export function setRuntimePhaseProfileForTask(profileName) {
  runtimePhaseProfileName = String(profileName || "").trim();
}

export function clearRuntimePhaseProfileForTask() {
  runtimePhaseProfileName = "";
}

export function getRuntimePhaseProfileName() {
  if (runtimePhaseProfileName) return runtimePhaseProfileName;
  return (
    settingsDeps?.getOpenvlaPhaseProfileName?.() ||
    taskDoc.active_phase_profile ||
    ""
  );
}

export function getTriggersForOpenvlaPhaseProfile(profileName) {
  const name = String(profileName || "").trim();
  if (!name) return [];
  const bucket = taskDoc.by_phase_profile[name];
  return bucket?.triggers ? bucket.triggers.map((row) => ({ ...row })) : [];
}

function setSettingsStatus(message, { err = false } = {}) {
  const el = document.getElementById("planner-task-settings-status");
  if (!el) return;
  if (!message) {
    el.hidden = true;
    el.textContent = "";
    el.classList.remove("err");
    return;
  }
  el.hidden = false;
  el.textContent = message;
  el.classList.toggle("err", err);
}

function appendOption(select, value, label, { disabled = false, selected = false } = {}) {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  opt.disabled = disabled;
  opt.selected = selected;
  select.appendChild(opt);
}

function fillYoloTagSelect(select, tagName) {
  select.innerHTML = "";
  const value = String(tagName || "").trim();
  appendOption(select, "", "없음 (자세 수렴만)", { selected: value === "" });
  const items = [...(catalog.yoloTagNames || [])].sort((a, b) => a.localeCompare(b, "ko"));
  for (const name of items) {
    appendOption(select, name, name, { selected: value === name });
  }
  if (value && !items.includes(value)) {
    appendOption(select, value, `${value} (저장됨)`, { selected: true });
  }
}

function fillPolicySelect(select, policyId) {
  select.innerHTML = "";
  appendOption(select, "", "Policy 선택…", { selected: policyId === "" });
  const items = [...(catalog.policies || [])].sort((a, b) =>
    String(a.name || a.id).localeCompare(String(b.name || b.id), "ko")
  );
  for (const p of items) {
    const id = String(p.id || "");
    if (!id) continue;
    const title = String(p.name || id);
    const runnable = p.model_exists !== false && p.model_compatible !== false;
    const suffix = runnable ? "" : " (실행 불가)";
    appendOption(select, id, `${title}${suffix}`, {
      selected: policyId === id,
      disabled: !runnable,
    });
  }
}

function actionFromEl(stepEl) {
  const kind = String(stepEl.dataset.actionKind || "").trim();
  const id = String(stepEl.dataset.actionId || "").trim();
  const base = defaultActionStep(kind);
  base.id = id || base.id;
  if (kind === "lerobot_policy") {
    base.policy_id = stepEl.querySelector('[data-field="policy_id"]')?.value ?? "";
    const speedRaw = Number(stepEl.querySelector('[data-field="motion_speed"]')?.value ?? "");
    base.motion_speed = Number.isFinite(speedRaw)
      ? Math.min(0.05, Math.max(0.002, speedRaw))
      : 0.01;
    return base;
  }
  if (kind === "openvla_adapter") {
    base.section = stepEl.querySelector('[data-field="section"]')?.value ?? "";
    return base;
  }
  if (kind === "waist") {
    base.waist_partial_file =
      stepEl.querySelector('[data-field="waist_partial_file"]')?.value ?? "";
    base.waist_pose_name =
      stepEl.querySelector('[data-field="waist_pose_name"]')?.value ?? "";
    const speedRaw = Number(stepEl.querySelector('[data-field="waist_speed"]')?.value ?? "");
    base.waist_speed = Number.isFinite(speedRaw)
      ? Math.min(2, Math.max(0.01, speedRaw))
      : 0.1;
    base.waist_mode = "partial";
    return base;
  }
  return base;
}

function triggerFromRowEl(rowEl) {
  const actions = [];
  for (const step of rowEl.querySelectorAll(".planner-task-action-step")) {
    actions.push(actionFromEl(step));
  }
  const phaseId = rowEl.dataset.phaseId || rowEl.dataset.ruleId || "";
  const profileName = activeEditPhaseProfile || taskDoc.active_phase_profile;
  const endYolo =
    rowEl.querySelector('[data-field="end_yolo_tag"]')?.value?.trim() ?? "";
  const partial = normalizeTrigger({
    id: phaseId,
    phase_id: phaseId,
    actions,
    end_yolo_tag: endYolo,
  });
  const phase = openvlaPhaseRowsForProfile(profileName).find((p) => String(p.id) === phaseId);
  if (phase) return bindStepToOpenvlaPhase(partial, profileName, phase);
  return partial;
}

function collectRulesFromDom() {
  const list = document.getElementById("planner-task-rules-list");
  if (!list) return [...rules];
  const out = [];
  for (const row of list.querySelectorAll(".planner-task-rule")) {
    out.push(triggerFromRowEl(row));
  }
  return out;
}

function persistLocal(data) {
  try {
    localStorage.setItem(LOCAL_RULES_KEY, JSON.stringify(data));
  } catch {
    /* ignore */
  }
}

function collectTaskDocFromDom() {
  commitTriggersToActiveEditProfile();
  const active = activeEditPhaseProfile || taskDoc.active_phase_profile;
  const rawFlow = {};
  for (const input of flowInputs()) rawFlow[input.dataset.flowField] = input.value;
  return {
    active_phase_profile: active,
    by_phase_profile: { ...taskDoc.by_phase_profile },
    flow: normalizeTaskFlowSettings({ ...rawFlow, ...readRecoveryFlowPatch() }),
  };
}

function syncEditProfileToOpenvlaSelection() {
  const preferred =
    settingsDeps?.getOpenvlaPhaseProfileName?.() ||
    catalog.activeProfile ||
    "";
  const names = openvlaPhaseProfileNames();
  if (preferred && (names.includes(preferred) || taskDoc.by_phase_profile[preferred])) {
    activeEditPhaseProfile = preferred;
    taskDoc.active_phase_profile = preferred;
    ensurePhaseProfileBucket(preferred);
    return;
  }
  if (!activeEditPhaseProfile && names.length) {
    activeEditPhaseProfile = names[0];
    taskDoc.active_phase_profile = names[0];
    ensurePhaseProfileBucket(names[0]);
  }
}

function renderPhaseProfileTabs() {
  const bar = document.getElementById("planner-task-profiles");
  if (!bar) return;
  bar.innerHTML = "";
  const names = openvlaPhaseProfileNames();
  const active = activeEditPhaseProfile || taskDoc.active_phase_profile;
  if (!names.length) {
    const empty = document.createElement("p");
    empty.className = "planner-meta";
    empty.textContent = "OpenVLA Phase 프로필이 없습니다.";
    bar.appendChild(empty);
    return;
  }
  for (const name of names) {
    ensurePhaseProfileBucket(name);
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "openvla-phase-profile-tab";
    tab.role = "tab";
    tab.dataset.phaseProfile = name;
    tab.setAttribute("aria-selected", name === active ? "true" : "false");
    tab.title = name;
    tab.textContent = name;
    bar.appendChild(tab);
  }
}

function switchPhaseProfile(name) {
  const next = String(name || "").trim();
  if (!next || next === activeEditPhaseProfile) return;
  commitTriggersToActiveEditProfile();
  activeEditPhaseProfile = next;
  taskDoc.active_phase_profile = next;
  ensurePhaseProfileBucket(next);
  syncPhaseTriggersForProfile(next);
  renderPhaseProfileTabs();
  renderRulesList();
  scheduleSave();
}

function scheduleSave() {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    void flushSave();
  }, 450);
}

async function flushSave() {
  taskDoc = collectTaskDocFromDom();
  const bucket = getActiveEditBucket();
  rules = bucket?.triggers || collectRulesFromDom();
  persistLocal(taskDoc);
  if (!catalog.policies.length) {
    try {
      const data = await plannerApi("/api/lerobot/policies");
      catalog.policies = data.policies || [];
    } catch {
      /* ignore */
    }
  }
  try {
    const data = await plannerApi("/api/planner/task-policy-rules", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        active_phase_profile: taskDoc.active_phase_profile,
        by_phase_profile: taskDoc.by_phase_profile,
        flow: taskDoc.flow,
      }),
    });
    // flow 를 모르는 예전 서버의 응답에는 flow 가 없다: 보낸 값을 그대로 둔다.
    taskDoc = normalizeTaskDoc({ ...data, flow: data?.flow ?? taskDoc.flow });
    activeEditPhaseProfile = taskDoc.active_phase_profile;
    rules = getActiveEditBucket()?.triggers || [];
    persistLocal(taskDoc);
    setSettingsStatus("");
  } catch (e) {
    setSettingsStatus(`서버 저장 실패 (로컬만 유지): ${e.message}`, { err: true });
  }
}

function mkField(labelText, control) {
  const wrap = document.createElement("label");
  wrap.className = "planner-task-rule-field";
  const cap = document.createElement("span");
  cap.className = "planner-sublabel";
  cap.textContent = labelText;
  wrap.append(cap, control);
  return wrap;
}

function fillSectionSelect(select, section) {
  select.innerHTML = "";
  appendOption(select, "", "Section 선택…", { selected: section === "" });
  for (const id of catalog.openvlaSections || []) {
    appendOption(select, id, `Section ${id}`, { selected: section === id });
  }
}

function partialWaistPosesForFile(filename) {
  const file = String(filename || "").trim();
  const hit = (catalog.partialWaist || []).find((row) => String(row.file) === file);
  return hit?.poses || [];
}

function fillPartialFileSelect(select, fileValue) {
  select.innerHTML = "";
  appendOption(select, "", "JSON 파일…", { selected: fileValue === "" });
  const files = [
    ...new Set((catalog.partialWaist || []).map((r) => String(r.file || "")).filter(Boolean)),
  ];
  files.sort((a, b) => a.localeCompare(b, "ko"));
  for (const name of files) {
    appendOption(select, name, name, { selected: fileValue === name });
  }
}

function fillWaistPoseSelect(select, fileValue, poseName) {
  select.innerHTML = "";
  appendOption(select, "", "허리 pose…", { selected: poseName === "" });
  for (const row of partialWaistPosesForFile(fileValue)) {
    const name = String(row.name || "").trim();
    if (!name) continue;
    appendOption(select, name, name, { selected: poseName === name });
  }
}

/** LeRobot Policy를 멈추고 Task 전체를 끝내는 버튼 (어느 카드에서 눌러도 같다). */
function buildPolicyStopButton() {
  const stop = document.createElement("button");
  stop.type = "button";
  stop.className = "btn-danger planner-task-action-stop";
  stop.textContent = "중지";
  stop.title = "LeRobot Policy를 중지하고 Task를 종료합니다";
  stop.addEventListener("click", async () => {
    const run = settingsDeps?.stopLerobotPolicyAndEndTask;
    if (typeof run !== "function") return;
    stop.disabled = true;
    try {
      if (!(await run())) {
        setSettingsStatus("LeRobot Policy 중지 요청 실패 — LeRobot 탭에서 상태를 확인하세요", {
          err: true,
        });
      }
    } catch (e) {
      setSettingsStatus(`LeRobot Policy 중지 실패: ${e?.message || e}`, { err: true });
    } finally {
      stop.disabled = false;
    }
  });
  return stop;
}

function buildActionStep(step, card) {
  const kind = String(step.kind || "").trim();
  const li = document.createElement("li");
  li.className = "planner-task-action-step";
  li.dataset.actionId = step.id;
  li.dataset.actionKind = kind;
  const head = document.createElement("div");
  head.className = "planner-task-action-head";
  const title = document.createElement("span");
  title.className = "planner-task-action-title";
  title.textContent = ACTION_KINDS[kind] || kind;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "btn-ghost planner-task-action-remove";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    li.remove();
    scheduleSave();
  });
  head.append(title);
  const body = document.createElement("div");
  body.className = "planner-task-action-body";
  if (kind === "lerobot_policy") {
    const row = document.createElement("div");
    row.className = "planner-task-action-policy-row";
    const policySel = document.createElement("select");
    policySel.dataset.field = "policy_id";
    policySel.className = "planner-task-rule-policy";
    fillPolicySelect(policySel, step.policy_id || "");
    policySel.addEventListener("change", scheduleSave);
    const policyWrap = document.createElement("label");
    policyWrap.className = "planner-task-rule-field planner-task-rule-policy-wrap";
    policyWrap.append(policySel);
    const speed = document.createElement("input");
    speed.type = "number";
    speed.min = "0.002";
    speed.max = "0.05";
    speed.step = "0.001";
    speed.dataset.field = "motion_speed";
    speed.className = "planner-task-rule-min";
    const speedNum = Number(step.motion_speed);
    speed.value = String(Number.isFinite(speedNum) ? speedNum : 0.01);
    speed.addEventListener("input", scheduleSave);
    const speedWrap = document.createElement("div");
    speedWrap.className = "planner-task-policy-speed";
    const speedUnit = document.createElement("span");
    speedUnit.className = "planner-task-policy-speed-unit";
    speedUnit.textContent = "rad/tick";
    speedWrap.append(speed, speedUnit);
    row.append(policyWrap, speedWrap);
    body.append(row);
  } else if (kind === "openvla_adapter") {
    const sectionSel = document.createElement("select");
    sectionSel.dataset.field = "section";
    fillSectionSelect(sectionSel, step.section || "");
    sectionSel.addEventListener("change", scheduleSave);
    body.append(mkField("Section 어댑터", sectionSel));
  } else if (kind === "waist") {
    const fileSel = document.createElement("select");
    fileSel.dataset.field = "waist_partial_file";
    fileSel.className = "planner-task-rule-policy";
    fillPartialFileSelect(fileSel, step.waist_partial_file || "");
    const poseSel = document.createElement("select");
    poseSel.dataset.field = "waist_pose_name";
    poseSel.className = "planner-task-rule-policy";
    fillWaistPoseSelect(
      poseSel,
      String(step.waist_partial_file || ""),
      step.waist_pose_name || ""
    );
    const speed = document.createElement("input");
    speed.type = "number";
    speed.min = "0.01";
    speed.max = "2";
    speed.step = "0.01";
    speed.dataset.field = "waist_speed";
    speed.className = "planner-task-rule-min";
    speed.value = String(Number(step.waist_speed) || 0.1);
    fileSel.addEventListener("change", () => {
      fillWaistPoseSelect(poseSel, fileSel.value, "");
      scheduleSave();
    });
    poseSel.addEventListener("change", scheduleSave);
    speed.addEventListener("input", scheduleSave);
    const fileWrap = document.createElement("label");
    fileWrap.className = "planner-task-rule-field planner-task-waist-file-wrap";
    fileWrap.append(fileSel);
    const poseRow = document.createElement("div");
    poseRow.className = "planner-task-action-policy-row";
    const poseWrap = document.createElement("label");
    poseWrap.className = "planner-task-rule-field planner-task-rule-policy-wrap";
    poseWrap.append(poseSel);
    const speedWrap = document.createElement("div");
    speedWrap.className = "planner-task-policy-speed";
    const speedUnit = document.createElement("span");
    speedUnit.className = "planner-task-policy-speed-unit";
    speedUnit.textContent = "rad/s";
    speedWrap.append(speed, speedUnit);
    poseRow.append(poseWrap, speedWrap);
    body.append(fileWrap, poseRow);
  }
  const main = document.createElement("div");
  main.className = "planner-task-action-main";
  main.append(head, body);
  const side = document.createElement("div");
  side.className = "planner-task-action-side";
  side.append(remove);
  if (kind === "lerobot_policy") side.append(buildPolicyStopButton());
  li.append(main, side);
  return li;
}

function appendAction(card, kind) {
  const list = card.querySelector(".planner-task-act-list");
  const empty = list?.querySelector(".planner-task-actions-empty");
  if (empty) empty.remove();
  const step = defaultActionStep(kind);
  list?.appendChild(buildActionStep(step, card));
  scheduleSave();
}

function buildPhaseCardRow(phase, rule) {
  const profileName = activeEditPhaseProfile || taskDoc.active_phase_profile;
  const trigger = bindStepToOpenvlaPhase(rule, profileName, phase);
  const li = document.createElement("li");
  li.className = "planner-task-rule planner-task-phase-card";
  const phaseId = String(phase?.id || trigger.phase_id || trigger.id || "");
  li.dataset.ruleId = phaseId;
  li.dataset.phaseId = phaseId;

  const head = document.createElement("div");
  head.className = "planner-task-rule-head";
  const title = document.createElement("span");
  title.className = "planner-task-rule-title";
  title.textContent = phaseCardTitle(phase);
  head.append(title);

  const endYoloSel = document.createElement("select");
  endYoloSel.dataset.field = "end_yolo_tag";
  endYoloSel.className = "planner-task-rule-policy";
  fillYoloTagSelect(endYoloSel, trigger.end_yolo_tag || "");
  endYoloSel.addEventListener("change", scheduleSave);
  const endYoloField = mkField("다음 Phase 전 YOLO 태그", endYoloSel);
  endYoloField.classList.add("planner-task-rule-end-yolo");

  const actList = document.createElement("ul");
  actList.className = "planner-task-action-list planner-task-act-list";
  const actions = trigger.actions || [];
  for (const step of actions) {
    actList.appendChild(buildActionStep(step, li));
  }
  if (!actions.length) {
    const empty = document.createElement("li");
    empty.className = "planner-meta planner-task-actions-empty";
    empty.textContent = "동작 없음";
    actList.appendChild(empty);
  }

  const actAddBar = document.createElement("div");
  actAddBar.className = "planner-task-action-add-bar";
  const actKindSel = document.createElement("select");
  actKindSel.className = "planner-task-action-kind-select";
  for (const [val, label] of Object.entries(ACTION_KINDS)) {
    appendOption(actKindSel, val, label);
  }
  const actAddBtn = document.createElement("button");
  actAddBtn.type = "button";
  actAddBtn.className = "btn-ghost planner-task-action-add";
  actAddBtn.textContent = "+ 동작 추가";
  actAddBtn.addEventListener("click", () => appendAction(li, actKindSel.value || "waist"));
  actAddBar.append(actKindSel, actAddBtn);

  const actSection = document.createElement("section");
  actSection.className = "planner-task-rule-section planner-task-rule-section--run";
  actSection.append(actList, actAddBar);

  const body = document.createElement("div");
  body.className = "planner-task-rule-body";
  body.append(endYoloField, actSection);

  li.append(head, body);
  return li;
}

function renderRulesList() {
  const list = document.getElementById("planner-task-rules-list");
  if (!list) return;
  list.innerHTML = "";
  const profileName = activeEditPhaseProfile || taskDoc.active_phase_profile;
  syncPhaseTriggersForProfile(profileName);
  const phases = openvlaPhaseRowsForProfile(profileName);
  const bucket = getActiveEditBucket();
  const rows = bucket?.triggers || [];
  rules = rows;
  for (let i = 0; i < phases.length; i += 1) {
    const step = rows[i] || bindStepToOpenvlaPhase(defaultTrigger(), profileName, phases[i]);
    list.appendChild(buildPhaseCardRow(phases[i], step));
  }
  if (!phases.length) {
    const empty = document.createElement("p");
    empty.className = "planner-meta planner-task-rules-empty";
    empty.textContent =
      "이 OpenVLA Phase 프로필에 등록된 Phase가 없습니다. OpenVLA 목표 프로필 설정에서 Phase를 추가하세요.";
    list.appendChild(empty);
  }
  applyRunMarks();
}

/** 현재 Phase 카드와 실행 중인 동작을 표시한다. */
function applyRunMarks() {
  const list = document.getElementById("planner-task-rules-list");
  if (!list) return null;
  const editing = activeEditPhaseProfile || taskDoc.active_phase_profile;
  const phaseId = currentPhaseMark.profile === editing ? currentPhaseMark.phaseId : "";
  let currentCard = null;
  for (const card of list.querySelectorAll(".planner-task-rule")) {
    const on = Boolean(phaseId) && card.dataset.phaseId === phaseId;
    card.classList.toggle("is-current-phase", on);
    if (on) currentCard = card;
  }
  for (const step of list.querySelectorAll(".planner-task-action-step")) {
    step.classList.toggle(
      "continuous-step-running",
      Boolean(runningActionId) && step.dataset.actionId === runningActionId
    );
  }
  return currentCard;
}

/** OpenVLA 다음 Phase의 바로 앞 Phase(현재 Phase) 카드를 하이라이트한다. */
export function setPlannerCurrentPhase(profileName, phaseId) {
  const profile = String(profileName || "").trim();
  const id = String(phaseId || "").trim();
  if (currentPhaseMark.profile === profile && currentPhaseMark.phaseId === id) return;
  currentPhaseMark = { profile, phaseId: id };
  const card = applyRunMarks();
  if (card && !document.getElementById("planner-pane-settings")?.hidden) {
    card.scrollIntoView({ block: "nearest" });
  }
}

export function setPlannerRunningAction(actionId) {
  const id = String(actionId || "").trim();
  if (runningActionId === id) return;
  runningActionId = id;
  applyRunMarks();
}

export function getPlannerTaskFlowSettings() {
  return normalizeTaskFlowSettings(taskDoc.flow);
}

function flowInputs() {
  return [...document.querySelectorAll("[data-flow-field]")].filter(
    (el) => el instanceof HTMLInputElement && TASK_FLOW_FIELD_NAMES.includes(el.dataset.flowField)
  );
}

function renderFlowInputs() {
  const flow = getPlannerTaskFlowSettings();
  for (const input of flowInputs()) {
    input.value = String(flow[input.dataset.flowField]);
  }
  renderRecoverySettings();
}

function recoveryFieldEls() {
  return {
    file: document.getElementById("planner-recovery-pose-file"),
    name: document.getElementById("planner-recovery-pose-name"),
    speed: document.querySelector("[data-recovery-field='speed']"),
    tags: document.getElementById("planner-recovery-required-tags"),
  };
}

function posesInRecoveryFile(fileName) {
  const token = String(fileName || "").trim();
  const group = (catalog.fullBodyPoseFiles || []).find((row) => row.file === token);
  return group?.poses || [];
}

function renderRecoverySettings() {
  const flow = getPlannerTaskFlowSettings();
  const { file, name, speed, tags } = recoveryFieldEls();
  if (file instanceof HTMLSelectElement) {
    const prev = file.value;
    file.innerHTML = "";
    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "(선택)";
    file.appendChild(blank);
    for (const group of catalog.fullBodyPoseFiles || []) {
      const opt = document.createElement("option");
      opt.value = group.file;
      opt.textContent = group.file;
      file.appendChild(opt);
    }
    file.value = flow.recovery_pose_file || prev || "";
  }
  if (name instanceof HTMLSelectElement) {
    const selectedFile =
      file instanceof HTMLSelectElement ? file.value : flow.recovery_pose_file;
    name.innerHTML = "";
    const blank = document.createElement("option");
    blank.value = "";
    blank.textContent = "(선택)";
    name.appendChild(blank);
    for (const pose of posesInRecoveryFile(selectedFile)) {
      const opt = document.createElement("option");
      opt.value = pose.name;
      opt.textContent = pose.name;
      name.appendChild(opt);
    }
    name.value = flow.recovery_pose_name || "";
  }
  if (speed instanceof HTMLInputElement) {
    speed.value = String(flow.recovery_speed ?? 0.05);
  }
  if (tags instanceof HTMLElement) {
    tags.innerHTML = "";
    const selected = new Set(flow.recovery_required_tags || []);
    const names = catalog.yoloTagNames || [];
    if (!names.length) {
      const empty = document.createElement("span");
      empty.className = "yolo-tag-target-empty";
      empty.textContent = "YOLO 태그 조건에 등록된 태그 이름이 없습니다.";
      tags.appendChild(empty);
    } else {
      for (const tag of names) {
        const checkLabel = document.createElement("label");
        checkLabel.className = "yolo-tag-target-check";
        const cb = document.createElement("input");
        cb.type = "checkbox";
        cb.className = "planner-recovery-tag-cb";
        cb.value = tag;
        cb.checked = selected.has(tag);
        const span = document.createElement("span");
        span.textContent = tag;
        checkLabel.appendChild(cb);
        checkLabel.appendChild(span);
        tags.appendChild(checkLabel);
      }
    }
  }
}

function readRecoveryFlowPatch() {
  const { file, name, speed, tags } = recoveryFieldEls();
  const recovery_required_tags = [];
  if (tags instanceof HTMLElement) {
    for (const cb of tags.querySelectorAll(".planner-recovery-tag-cb")) {
      if (cb instanceof HTMLInputElement && cb.checked && cb.value) {
        recovery_required_tags.push(cb.value);
      }
    }
  }
  return {
    recovery_pose_file: file instanceof HTMLSelectElement ? file.value.trim() : "",
    recovery_pose_name: name instanceof HTMLSelectElement ? name.value.trim() : "",
    recovery_speed: speed instanceof HTMLInputElement ? speed.value : "0.05",
    recovery_required_tags,
  };
}

function onFlowInputChange() {
  const raw = {};
  for (const input of flowInputs()) raw[input.dataset.flowField] = input.value;
  taskDoc.flow = normalizeTaskFlowSettings({ ...taskDoc.flow, ...raw, ...readRecoveryFlowPatch() });
  renderFlowInputs();
  scheduleSave();
}

function onRecoveryChange(ev) {
  taskDoc.flow = normalizeTaskFlowSettings({
    ...taskDoc.flow,
    ...readRecoveryFlowPatch(),
  });
  if (ev?.target?.dataset?.recoveryField === "pose_file") {
    const { name } = recoveryFieldEls();
    if (name instanceof HTMLSelectElement) name.value = "";
    taskDoc.flow.recovery_pose_name = "";
  }
  renderRecoverySettings();
  scheduleSave();
}

async function refreshCatalog() {
  const tasks = [
    plannerApi("/api/phases").then((data) => {
      catalog.profiles = data.profiles || {};
      catalog.activeProfile = data.active_profile || "";
    }),
    plannerApi("/api/lerobot/policies").then((data) => {
      catalog.policies = data.policies || [];
    }),
    plannerApi("/api/openvla/models").then((data) => {
      const latest = data.latest_version;
      const model = (data.models || []).find((row) => row.id === latest);
      catalog.openvlaSections = Array.isArray(model?.sections)
        ? model.sections.map((id) => String(id))
        : [];
    }),
    plannerApi("/api/planner/partial-waist-poses").then((data) => {
      catalog.partialWaist = data.files || [];
    }),
    plannerApi("/api/poses").then((data) => {
      catalog.fullBodyPoseFiles = data.files || [];
    }),
    plannerApi("/api/yolo/config")
      .then((data) => {
        const names = new Set();
        for (const row of data?.tag_conditions || []) {
          const tag = String(row?.tag_name || "").trim();
          if (tag) names.add(tag);
        }
        catalog.yoloTagNames = [...names].sort((a, b) => a.localeCompare(b));
      })
      .catch(() => {
        catalog.yoloTagNames = [];
      }),
  ];
  await Promise.all(tasks);
}

function readLocalTaskDoc() {
  try {
    const raw = localStorage.getItem(LOCAL_RULES_KEY);
    return raw ? JSON.parse(raw) : null;
  } catch {
    return null;
  }
}

async function loadRules() {
  const local = readLocalTaskDoc();
  let source = local || {};
  try {
    const data = await plannerApi("/api/planner/task-policy-rules");
    // flow 를 모르는 예전 서버라면 이 브라우저에 저장해 둔 값을 쓴다.
    source = { ...data, flow: data?.flow ?? local?.flow };
  } catch {
    /* offline: 로컬 사본 사용 */
  }
  taskDoc = normalizeTaskDoc(source);
  activeEditPhaseProfile = taskDoc.active_phase_profile;
  rules = getActiveEditBucket()?.triggers || [];
  persistLocal(taskDoc);
  renderFlowInputs();
}

export function getPlannerTaskPolicyRules() {
  return getEffectivePlannerRules();
}

export function getEffectivePlannerRules() {
  const profileName = getRuntimePhaseProfileName();
  if (profileName) {
    return getTriggersForOpenvlaPhaseProfile(profileName);
  }
  const list = document.getElementById("planner-task-rules-list");
  if (list?.querySelector(".planner-task-rule")) {
    return collectRulesFromDom();
  }
  const bucket = getActiveEditBucket();
  const source = bucket?.triggers?.length ? bucket.triggers : rules;
  return source.map((row) => ({ ...row }));
}

export function policyDisplayName(policyId) {
  const token = String(policyId || "").trim();
  if (!token) return "";
  const hit = (catalog.policies || []).find((p) => String(p.id) === token);
  return hit ? String(hit.name || hit.id) : token;
}

export function syncPlannerPolicyCatalog(policies) {
  catalog.policies = Array.isArray(policies) ? policies : [];
}

export async function initPlannerTaskRulesCache() {
  if (!loaded) {
    await loadRules();
    loaded = true;
  }
  try {
    const data = await plannerApi("/api/lerobot/policies");
    catalog.policies = data.policies || [];
  } catch {
    /* policies optional for display */
  }
}

export async function onPlannerSettingsPaneOpen() {
  setSettingsStatus("목록 불러오는 중…");
  try {
    await refreshCatalog();
    if (!loaded) {
      await loadRules();
      loaded = true;
    }
    syncEditProfileToOpenvlaSelection();
    renderPhaseProfileTabs();
    renderRulesList();
    renderFlowInputs();
    setSettingsStatus("");
  } catch (e) {
    setSettingsStatus(e.message || String(e), { err: true });
  }
}

export function initPlannerTaskSettings() {
  const profileBar = document.getElementById("planner-task-profiles");
  if (profileBar && profileBar.dataset.bound !== "1") {
    profileBar.dataset.bound = "1";
    profileBar.addEventListener("click", (event) => {
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const tab = target.closest(".openvla-phase-profile-tab[data-phase-profile]");
      if (!tab) return;
      switchPhaseProfile(tab.dataset.phaseProfile);
    });
  }
  for (const input of flowInputs()) {
    if (input.dataset.bound === "1") continue;
    input.dataset.bound = "1";
    input.addEventListener("change", onFlowInputChange);
  }
  const recoveryCard = document.querySelector(".planner-task-recovery-grid");
  if (recoveryCard && recoveryCard.dataset.bound !== "1") {
    recoveryCard.dataset.bound = "1";
    recoveryCard.addEventListener("change", onRecoveryChange);
  }
  const recoveryTags = document.getElementById("planner-recovery-required-tags");
  if (recoveryTags && recoveryTags.dataset.bound !== "1") {
    recoveryTags.dataset.bound = "1";
    recoveryTags.addEventListener("change", onRecoveryChange);
  }
  renderFlowInputs();
}