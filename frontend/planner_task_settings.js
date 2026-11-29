/** Task Planner → Phase 연동 설정: OpenVLA Phase 프로필별 Trigger 편집. */

import {
  ACTION_KINDS,
  CONDITION_KINDS,
  defaultActionStep,
  defaultCondition,
  defaultTrigger,
  normalizeTrigger,
} from "./planner_task_triggers.js";

const LOCAL_RULES_KEY = "oap-planner-task-policy-rules";

let settingsDeps = null;
/** @type {{ active_phase_profile: string, by_phase_profile: Record<string, { triggers: object[] }> }} */
let taskDoc = {
  active_phase_profile: "",
  by_phase_profile: {},
};
/** OpenVLA phase profile name used for current Task 실행. */
let runtimePhaseProfileName = "";
/** Phase profile name open in Phase 연동 설정 UI. */
let activeEditPhaseProfile = "";

let rules = [];
let catalog = {
  profiles: {},
  activeProfile: "",
  yoloTargets: [],
  policies: [],
  openvlaSections: [],
  partialWaist: [],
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
  const normalized = normalizeTrigger({
    ...(step && typeof step === "object" ? step : {}),
    id: pid,
    phase_id: pid,
  });
  const other = (normalized.conditions || []).filter((c) => c.kind !== "openvla_phase");
  const bound = {
    ...defaultCondition("openvla_phase"),
    openvla_profile: profileName,
    openvla_phase_id: pid,
  };
  normalized.conditions = [bound, ...other];
  return normalized;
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
    return { active_phase_profile: active, by_phase_profile };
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
  return { active_phase_profile: active, by_phase_profile };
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

function phasesForProfile(profileName) {
  const key = (profileName || "").trim();
  if (key && catalog.profiles[key]?.phases) {
    return catalog.profiles[key].phases;
  }
  const names = Object.keys(catalog.profiles);
  const fallback = (key || catalog.activeProfile || names[0] || "").trim();
  if (fallback && catalog.profiles[fallback]?.phases) {
    return catalog.profiles[fallback].phases;
  }
  return [];
}

function appendOption(select, value, label, { disabled = false, selected = false } = {}) {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  opt.disabled = disabled;
  opt.selected = selected;
  select.appendChild(opt);
}

function fillProfileSelect(select, value) {
  select.innerHTML = "";
  appendOption(select, "", "(프로필 무관)", { selected: value === "" });
  const names = Object.keys(catalog.profiles).sort((a, b) => a.localeCompare(b, "ko"));
  for (const name of names) {
    appendOption(select, name, name, { selected: value === name });
  }
}

function fillPhaseSelect(select, profileName, phaseId) {
  select.innerHTML = "";
  appendOption(select, "", "(Phase 무관)", { selected: phaseId === "" });
  const rows = phasesForProfile(profileName);
  for (const row of rows) {
    const id = String(row.id || "");
    const num = row.number != null ? `P${row.number}` : "";
    const desc = (row.description || "").trim();
    const label = [num, desc].filter(Boolean).join(" · ") || id || "—";
    if (!id) continue;
    appendOption(select, id, label, { selected: phaseId === id });
  }
}

function fillYoloSelect(select, labelValue) {
  select.innerHTML = "";
  appendOption(select, "", "(클래스 무관)", { selected: labelValue === "" });
  const names = catalog.yoloTargets
    .map((t) => String(t.name || "").trim())
    .filter(Boolean);
  const uniq = [...new Set(names)].sort((a, b) => a.localeCompare(b, "ko"));
  for (const name of uniq) {
    appendOption(select, name, name, { selected: labelValue === name });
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

function readTagsFromChipWrap(wrap) {
  if (!wrap) return [];
  const chips = wrap.querySelectorAll(".openvla-phase-tag-label");
  const out = [];
  for (const el of chips) {
    const t = String(el.textContent || "").trim();
    if (t) out.push(t);
  }
  return out;
}

function conditionFromEl(condEl) {
  const kind = String(condEl.dataset.condKind || "").trim();
  const id = String(condEl.dataset.condId || "").trim();
  const base = defaultCondition(kind);
  base.id = id || base.id;
  if (kind === "yolo_active_tags") {
    const matchSel = condEl.querySelector('[data-field="match"]');
    base.match = matchSel instanceof HTMLSelectElement ? matchSel.value : "all";
    const wrap = condEl.querySelector('[data-field="tags_wrap"]');
    base.tags = readTagsFromChipWrap(wrap);
    return base;
  }
  if (kind === "openvla_phase") {
    base.openvla_profile =
      condEl.querySelector('[data-field="openvla_profile"]')?.value ?? "";
    base.openvla_phase_id =
      condEl.querySelector('[data-field="openvla_phase_id"]')?.value ?? "";
    return base;
  }
  if (kind === "yolo_detection") {
    base.label = condEl.querySelector('[data-field="label"]')?.value ?? "";
    const minRaw = condEl.querySelector('[data-field="min_count"]')?.value ?? "1";
    let min = Number.parseInt(String(minRaw), 10);
    if (!Number.isFinite(min)) min = 1;
    base.min_count = Math.max(0, Math.min(99, min));
    return base;
  }
  return base;
}

function actionFromEl(stepEl) {
  const kind = String(stepEl.dataset.actionKind || "").trim();
  const id = String(stepEl.dataset.actionId || "").trim();
  const base = defaultActionStep(kind);
  base.id = id || base.id;
  if (kind === "lerobot_policy") {
    base.policy_id = stepEl.querySelector('[data-field="policy_id"]')?.value ?? "";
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
      : 0.05;
    base.waist_mode = "partial";
    return base;
  }
  return base;
}

function triggerFromRowEl(rowEl) {
  const conditions = [];
  for (const cond of rowEl.querySelectorAll(".planner-task-cond-row")) {
    conditions.push(conditionFromEl(cond));
  }
  const actions = [];
  for (const step of rowEl.querySelectorAll(".planner-task-action-step")) {
    actions.push(actionFromEl(step));
  }
  const phaseId = rowEl.dataset.phaseId || rowEl.dataset.ruleId || "";
  const profileName = activeEditPhaseProfile || taskDoc.active_phase_profile;
  const partial = normalizeTrigger({
    id: phaseId,
    phase_id: phaseId,
    conditions,
    actions,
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
  return {
    active_phase_profile: active,
    by_phase_profile: { ...taskDoc.by_phase_profile },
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
      }),
    });
    taskDoc = normalizeTaskDoc(data);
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

function buildTagChips(wrap, tags, onChange) {
  wrap.innerHTML = "";
  wrap.dataset.field = "tags_wrap";
  if (!tags.length) {
    const empty = document.createElement("p");
    empty.className = "openvla-phase-tags-empty";
    empty.textContent = "태그 없음";
    wrap.appendChild(empty);
  } else {
    for (const text of tags) {
      const chip = document.createElement("span");
      chip.className = "openvla-phase-tag";
      const chipLabel = document.createElement("span");
      chipLabel.className = "openvla-phase-tag-label";
      chipLabel.textContent = text;
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "openvla-phase-tag-remove";
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", (e) => {
        e.preventDefault();
        chip.remove();
        if (!wrap.querySelector(".openvla-phase-tag")) {
          const p = document.createElement("p");
          p.className = "openvla-phase-tags-empty";
          p.textContent = "태그 없음";
          wrap.appendChild(p);
        }
        onChange();
      });
      chip.append(chipLabel, removeBtn);
      wrap.appendChild(chip);
    }
  }
}

function buildConditionRow(cond, card) {
  const kind = String(cond.kind || "").trim();
  const li = document.createElement("li");
  li.className = "planner-task-cond-row";
  li.dataset.condId = cond.id;
  li.dataset.condKind = kind;

  const head = document.createElement("div");
  head.className = "planner-task-action-head";
  const title = document.createElement("span");
  title.className = "planner-task-action-title";
  title.textContent = CONDITION_KINDS[kind] || kind;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "btn-ghost planner-task-action-remove";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    li.remove();
    scheduleSave();
  });
  head.append(title, remove);

  const body = document.createElement("div");
  body.className = "planner-task-action-body";

  if (kind === "yolo_active_tags") {
    const matchSel = document.createElement("select");
    matchSel.dataset.field = "match";
    appendOption(matchSel, "all", "모든 태그 일치", {
      selected: String(cond.match || "all") !== "any",
    });
    appendOption(matchSel, "any", "하나라도 일치", {
      selected: String(cond.match || "all") === "any",
    });
    matchSel.addEventListener("change", scheduleSave);
    const wrap = document.createElement("div");
    wrap.className = "openvla-phase-tags";
    buildTagChips(wrap, cond.tags || [], scheduleSave);
    const tagInput = document.createElement("input");
    tagInput.type = "text";
    tagInput.className = "planner-task-rule-name";
    tagInput.placeholder = "태그 입력 후 Enter";
    tagInput.addEventListener("keydown", (e) => {
      if (e.key !== "Enter") return;
      e.preventDefault();
      const value = String(tagInput.value || "").trim();
      if (!value) return;
      tagInput.value = "";
      const tags = readTagsFromChipWrap(wrap);
      if (tags.includes(value)) return;
      const empty = wrap.querySelector(".openvla-phase-tags-empty");
      if (empty) empty.remove();
      const chip = document.createElement("span");
      chip.className = "openvla-phase-tag";
      const chipLabel = document.createElement("span");
      chipLabel.className = "openvla-phase-tag-label";
      chipLabel.textContent = value;
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "openvla-phase-tag-remove";
      removeBtn.textContent = "×";
      removeBtn.addEventListener("click", (ev) => {
        ev.preventDefault();
        chip.remove();
        if (!wrap.querySelector(".openvla-phase-tag")) {
          const p = document.createElement("p");
          p.className = "openvla-phase-tags-empty";
          p.textContent = "태그 없음";
          wrap.appendChild(p);
        }
        scheduleSave();
      });
      chip.append(chipLabel, removeBtn);
      wrap.appendChild(chip);
      scheduleSave();
    });
    body.append(mkField("일치 방식", matchSel), mkField("활성 태그", wrap), tagInput);
  } else if (kind === "yolo_detection") {
    const yoloSel = document.createElement("select");
    yoloSel.dataset.field = "label";
    fillYoloSelect(yoloSel, cond.label || "");
    yoloSel.addEventListener("change", scheduleSave);
    const minInp = document.createElement("input");
    minInp.type = "number";
    minInp.min = "0";
    minInp.max = "99";
    minInp.dataset.field = "min_count";
    minInp.className = "planner-task-rule-min";
    minInp.value = String(cond.min_count ?? 1);
    minInp.addEventListener("change", scheduleSave);
    body.append(mkField("탐지 클래스", yoloSel), mkField("최소 개수", minInp));
  } else {
    const hint = document.createElement("p");
    hint.className = "planner-meta planner-task-end-hint";
    hint.textContent = "추론·모션 스냅샷이 이 조건을 만족하면 Phase 카드가 발동합니다.";
    body.appendChild(hint);
  }

  li.append(head, body);
  return li;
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
  head.append(title, remove);
  const body = document.createElement("div");
  body.className = "planner-task-action-body";
  if (kind === "lerobot_policy") {
    const policySel = document.createElement("select");
    policySel.dataset.field = "policy_id";
    policySel.className = "planner-task-rule-policy";
    fillPolicySelect(policySel, step.policy_id || "");
    policySel.addEventListener("change", scheduleSave);
    body.append(mkField("LeRobot Policy", policySel));
  } else if (kind === "openvla_adapter") {
    const sectionSel = document.createElement("select");
    sectionSel.dataset.field = "section";
    fillSectionSelect(sectionSel, step.section || "");
    sectionSel.addEventListener("change", scheduleSave);
    body.append(mkField("Section 어댑터", sectionSel));
  } else if (kind === "waist") {
    const fileSel = document.createElement("select");
    fileSel.dataset.field = "waist_partial_file";
    fillPartialFileSelect(fileSel, step.waist_partial_file || "");
    const poseSel = document.createElement("select");
    poseSel.dataset.field = "waist_pose_name";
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
    speed.value = String(Number(step.waist_speed) || 0.05);
    fileSel.addEventListener("change", () => {
      fillWaistPoseSelect(poseSel, fileSel.value, "");
      scheduleSave();
    });
    poseSel.addEventListener("change", scheduleSave);
    speed.addEventListener("input", scheduleSave);
    body.append(
      mkField("partial_body_poses", fileSel),
      mkField("허리 pose", poseSel),
      mkField("속도 (rad/s)", speed)
    );
  }
  li.append(head, body);
  return li;
}

function appendCondition(card, kind) {
  const list = card.querySelector(".planner-task-cond-list");
  const empty = list?.querySelector(".planner-task-cond-empty");
  if (empty) empty.remove();
  const cond = defaultCondition(kind);
  list?.appendChild(buildConditionRow(cond, card));
  scheduleSave();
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

  const condTitle = document.createElement("p");
  condTitle.className = "planner-task-section-label";
  condTitle.textContent = "발동 조건";

  const condList = document.createElement("ul");
  condList.className = "planner-task-action-list planner-task-cond-list";
  const conditions = (trigger.conditions || []).filter((c) => c.kind !== "openvla_phase");
  if (conditions.length) {
    for (const cond of conditions) condList.appendChild(buildConditionRow(cond, li));
  } else {
    const empty = document.createElement("li");
    empty.className = "planner-meta planner-task-cond-empty";
    empty.textContent = "조건을 추가하세요 (모든 조건을 동시에 만족하면 발동).";
    condList.appendChild(empty);
  }

  const condAddBar = document.createElement("div");
  condAddBar.className = "planner-task-action-add-bar";
  const condKindSel = document.createElement("select");
  condKindSel.className = "planner-task-action-kind-select";
  for (const [val, label] of Object.entries(CONDITION_KINDS)) {
    if (val === "yolo_detection" || val === "openvla_phase") continue;
    appendOption(condKindSel, val, label);
  }
  const condAddBtn = document.createElement("button");
  condAddBtn.type = "button";
  condAddBtn.className = "btn-ghost planner-task-action-add";
  condAddBtn.textContent = "+ 조건 추가";
  condAddBtn.addEventListener("click", () =>
    appendCondition(li, condKindSel.value || "yolo_active_tags")
  );
  condAddBar.append(condKindSel, condAddBtn);

  const condSection = document.createElement("section");
  condSection.className =
    "planner-task-rule-section planner-task-rule-section--match planner-task-cond-block planner-task-cond-block--start";
  condSection.append(condTitle, condList, condAddBar);

  const actTitle = document.createElement("p");
  actTitle.className = "planner-task-section-label";
  actTitle.textContent = "발동 시 동작";

  const actList = document.createElement("ul");
  actList.className = "planner-task-action-list planner-task-act-list";
  const actions = trigger.actions || [];
  for (const step of actions) {
    actList.appendChild(buildActionStep(step, li));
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
  actSection.append(actTitle, actList, actAddBar);

  const body = document.createElement("div");
  body.className = "planner-task-rule-body";
  body.append(condSection, actSection);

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
}

async function refreshCatalog() {
  const tasks = [
    plannerApi("/api/phases").then((data) => {
      catalog.profiles = data.profiles || {};
      catalog.activeProfile = data.active_profile || "";
    }),
    plannerApi("/api/yolo/config").then((data) => {
      catalog.yoloTargets = data.targets || [];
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
  ];
  await Promise.all(tasks);
}

async function loadRules() {
  try {
    const data = await plannerApi("/api/planner/task-policy-rules");
    taskDoc = normalizeTaskDoc(data);
    activeEditPhaseProfile = taskDoc.active_phase_profile;
    rules = getActiveEditBucket()?.triggers || [];
    persistLocal(taskDoc);
    return;
  } catch {
    /* offline */
  }
  try {
    const raw = localStorage.getItem(LOCAL_RULES_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      taskDoc = normalizeTaskDoc(parsed);
      activeEditPhaseProfile = taskDoc.active_phase_profile;
      rules = getActiveEditBucket()?.triggers || [];
    }
  } catch {
    taskDoc = normalizeTaskDoc({});
    rules = [];
  }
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
}