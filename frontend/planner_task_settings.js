/** Task Planner → Task 설정: Trigger (조건 + 동작) 편집. */

import {
  ACTION_KINDS,
  CONDITION_KINDS,
  defaultActionStep,
  defaultCondition,
  defaultTrigger,
  normalizeTrigger,
} from "./planner_task_triggers.js";

const LOCAL_RULES_KEY = "oap-planner-task-policy-rules";
const TASK_MAX_PROFILE_TAGS = 8;

let taskDoc = {
  active_profile_id: "",
  auto_profile_from_tags: true,
  profiles: [],
};
/** Profile selected for current Task 실행 (set at Task 시작). */
let runtimeTaskProfileId = "";
/** Profile tab open in Task 설정 UI. */
let activeEditProfileId = "";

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
let taskProfileRenaming = false;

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

function defaultRule() {
  return defaultTrigger();
}

function newTaskProfileId() {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? `tplprof-${crypto.randomUUID()}`
    : `tplprof-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function defaultTaskProfile(name = "") {
  return {
    id: newTaskProfileId(),
    name: name || `프로필 ${(taskDoc.profiles?.length || 0) + 1}`,
    tags: [],
    triggers: [],
  };
}

function normalizeTaskDoc(raw) {
  const profilesIn = Array.isArray(raw?.profiles) ? raw.profiles : [];
  let profiles = profilesIn.map((row) => ({
    id: String(row.id || "").trim() || newTaskProfileId(),
    name: String(row.name || "").trim() || "기본",
    tags: Array.isArray(row.tags) ? row.tags.map((t) => String(t).trim()).filter(Boolean) : [],
    triggers: Array.isArray(row.triggers)
      ? row.triggers.map((t) => normalizeTrigger(t))
      : [],
  }));
  if (!profiles.length && Array.isArray(raw?.rules)) {
    profiles = [defaultTaskProfile("기본")];
    profiles[0].triggers = raw.rules.map((t) => normalizeTrigger(t));
  }
  if (!profiles.length) {
    profiles = [defaultTaskProfile("기본")];
  }
  let active = String(raw?.active_profile_id || "").trim();
  if (!active || !profiles.some((p) => p.id === active)) {
    active = profiles[0].id;
  }
  return {
    active_profile_id: active,
    auto_profile_from_tags: raw?.auto_profile_from_tags !== false,
    profiles,
  };
}

function getTaskProfileById(id) {
  const token = String(id || "").trim();
  return (taskDoc.profiles || []).find((p) => p.id === token) || null;
}

function getActiveEditProfile() {
  const id = activeEditProfileId || taskDoc.active_profile_id;
  return getTaskProfileById(id) || taskDoc.profiles?.[0] || null;
}

function commitTriggersToActiveEditProfile() {
  const profile = getActiveEditProfile();
  if (!profile) return;
  profile.triggers = collectRulesFromDom();
}

function scoreTaskProfileTags(profile, activeTags) {
  const activeSet = new Set(
    activeTags.map((t) => String(t || "").trim().toLowerCase()).filter(Boolean)
  );
  if (!activeSet.size) return 0;
  let score = 0;
  for (const tag of profile.tags || []) {
    const needle = String(tag || "").trim().toLowerCase();
    if (needle && activeSet.has(needle)) score += 1;
  }
  return score;
}

export function pickTaskProfileFromYolo(activeTags) {
  const profiles = taskDoc.profiles || [];
  if (!profiles.length) return null;
  if (!taskDoc.auto_profile_from_tags) {
    return getTaskProfileById(taskDoc.active_profile_id);
  }
  const tags = Array.isArray(activeTags) ? activeTags : [];
  if (!tags.length) {
    return getTaskProfileById(taskDoc.active_profile_id);
  }
  const scored = profiles.map((p) => ({ profile: p, score: scoreTaskProfileTags(p, tags) }));
  const best = Math.max(0, ...scored.map((r) => r.score));
  if (best === 0) {
    return getTaskProfileById(taskDoc.active_profile_id);
  }
  const winners = scored.filter((r) => r.score === best);
  if (winners.length !== 1) {
    return getTaskProfileById(taskDoc.active_profile_id);
  }
  return winners[0].profile;
}

export function setRuntimeTaskProfileForTask(profileId) {
  runtimeTaskProfileId = String(profileId || "").trim();
}

export function clearRuntimeTaskProfileForTask() {
  runtimeTaskProfileId = "";
}

export function getRuntimeTaskProfile() {
  if (runtimeTaskProfileId) {
    return getTaskProfileById(runtimeTaskProfileId);
  }
  return getTaskProfileById(taskDoc.active_profile_id);
}

export function taskProfileDisplayName(profile) {
  if (!profile) return "";
  return String(profile.name || "").trim() || profile.id.slice(0, 10);
}

function syncAutoProfileCheckbox() {
  const auto = document.getElementById("planner-task-auto-profile-tag");
  if (auto instanceof HTMLInputElement) {
    auto.checked = taskDoc.auto_profile_from_tags !== false;
  }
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
  return normalizeTrigger({
    id: rowEl.dataset.ruleId || "",
    conditions,
    actions,
  });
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
  const auto = document.getElementById("planner-task-auto-profile-tag");
  const autoOn = auto instanceof HTMLInputElement ? auto.checked : taskDoc.auto_profile_from_tags;
  const active = activeEditProfileId || taskDoc.active_profile_id;
  return {
    ...taskDoc,
    active_profile_id: active,
    auto_profile_from_tags: autoOn,
    profiles: [...(taskDoc.profiles || [])],
  };
}

function renderTaskProfileTabs() {
  const bar = document.getElementById("planner-task-profiles");
  if (!bar) return;
  bar.innerHTML = "";
  const profiles = taskDoc.profiles || [];
  const active = activeEditProfileId || taskDoc.active_profile_id;
  for (const profile of profiles) {
    const tab = document.createElement("button");
    tab.type = "button";
    tab.className = "openvla-phase-profile-tab";
    tab.role = "tab";
    tab.dataset.profileId = profile.id;
    tab.setAttribute("aria-selected", profile.id === active ? "true" : "false");
    tab.title = profile.name || profile.id;
    tab.textContent = profile.name || "프로필";
    bar.appendChild(tab);
  }
  const add = document.createElement("button");
  add.type = "button";
  add.className = "openvla-phase-profile-tab openvla-phase-profile-tab--add";
  add.dataset.action = "add-task-profile";
  add.setAttribute("aria-label", "Task 프로필 추가");
  add.textContent = "+";
  bar.appendChild(add);
}

function renderTaskProfileTags() {
  const profile = getActiveEditProfile();
  const wrap = document.getElementById("planner-task-profile-tags");
  const input = document.getElementById("planner-task-profile-tag-input");
  if (!wrap) return;
  wrap.innerHTML = "";
  const tags = profile?.tags || [];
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
        if (!profile) return;
        profile.tags = profile.tags.filter((t) => t !== text);
        renderTaskProfileTags();
        scheduleSave();
      });
      chip.append(chipLabel, removeBtn);
      wrap.appendChild(chip);
    }
  }
  if (input instanceof HTMLInputElement) {
    input.disabled = tags.length >= TASK_MAX_PROFILE_TAGS;
    input.placeholder =
      tags.length >= TASK_MAX_PROFILE_TAGS
        ? `태그는 최대 ${TASK_MAX_PROFILE_TAGS}개`
        : `태그 입력 후 Enter (최대 ${TASK_MAX_PROFILE_TAGS}개)`;
  }
}

function switchTaskProfile(profileId) {
  const next = String(profileId || "").trim();
  if (!next || next === activeEditProfileId) return;
  const hit = getTaskProfileById(next);
  if (!hit) return;
  commitTriggersToActiveEditProfile();
  activeEditProfileId = next;
  taskDoc.active_profile_id = next;
  renderTaskProfileTabs();
  renderTaskProfileTags();
  renderRulesList();
  scheduleSave();
}

function addTaskProfile() {
  commitTriggersToActiveEditProfile();
  const profile = defaultTaskProfile();
  taskDoc.profiles = [...(taskDoc.profiles || []), profile];
  activeEditProfileId = profile.id;
  taskDoc.active_profile_id = profile.id;
  renderTaskProfileTabs();
  renderTaskProfileTags();
  renderRulesList();
  scheduleSave();
}

function beginTaskProfileRename(profileId) {
  const bar = document.getElementById("planner-task-profiles");
  const profile = getTaskProfileById(profileId);
  if (!bar || !profile || taskProfileRenaming) return;
  taskProfileRenaming = true;
  bar.innerHTML = "";
  const input = document.createElement("input");
  input.type = "text";
  input.className = "openvla-phase-profile-rename";
  input.value = profile.name || "";
  input.spellcheck = false;
  input.setAttribute("aria-label", "Task 프로필 이름");
  bar.appendChild(input);
  input.focus();
  input.select();

  const cancel = () => {
    taskProfileRenaming = false;
    renderTaskProfileTabs();
  };

  const commit = () => {
    const next = input.value.trim();
    taskProfileRenaming = false;
    if (!next || next === profile.name) {
      renderTaskProfileTabs();
      return;
    }
    profile.name = next;
    renderTaskProfileTabs();
    scheduleSave();
  };

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      commit();
    } else if (event.key === "Escape") {
      event.preventDefault();
      cancel();
    }
  });
  input.addEventListener("blur", () => commit());
}

function scheduleSave() {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => {
    void flushSave();
  }, 450);
}

async function flushSave() {
  taskDoc = collectTaskDocFromDom();
  const profile = getActiveEditProfile();
  rules = profile?.triggers || collectRulesFromDom();
  persistLocal(taskDoc);
  if (!catalog.policies.length) {
    try {
      const data = await plannerApi("/api/lerobot/policies");
      catalog.policies = data.policies || [];
    } catch {
      /* ignore */
    }
  }
  setSettingsStatus("저장 중…");
  try {
    const data = await plannerApi("/api/planner/task-policy-rules", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        active_profile_id: taskDoc.active_profile_id,
        auto_profile_from_tags: taskDoc.auto_profile_from_tags,
        profiles: taskDoc.profiles,
      }),
    });
    taskDoc = normalizeTaskDoc(data);
    activeEditProfileId = taskDoc.active_profile_id;
    rules = getActiveEditProfile()?.triggers || [];
    persistLocal(taskDoc);
    setSettingsStatus("저장됨");
    window.setTimeout(() => setSettingsStatus(""), 1200);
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
  } else if (kind === "openvla_phase") {
    const profileSel = document.createElement("select");
    profileSel.dataset.field = "openvla_profile";
    fillProfileSelect(profileSel, cond.openvla_profile || "");
    profileSel.addEventListener("change", () => {
      const phaseSel = li.querySelector('[data-field="openvla_phase_id"]');
      if (phaseSel) fillPhaseSelect(phaseSel, profileSel.value, "");
      scheduleSave();
    });
    const phaseSel = document.createElement("select");
    phaseSel.dataset.field = "openvla_phase_id";
    fillPhaseSelect(phaseSel, cond.openvla_profile, cond.openvla_phase_id || "");
    phaseSel.addEventListener("change", scheduleSave);
    body.append(mkField("Phase 프로필", profileSel), mkField("다음 Phase", phaseSel));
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
    hint.textContent = "추론·모션 스냅샷이 이 조건을 만족하면 Trigger가 발동합니다.";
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
  const list = card.querySelector(".planner-task-action-list");
  const empty = list?.querySelector(".planner-task-actions-empty");
  if (empty) empty.remove();
  const step = defaultActionStep(kind);
  list?.appendChild(buildActionStep(step, card));
  scheduleSave();
}

function buildRuleRow(rule, index) {
  const trigger = normalizeTrigger(rule);
  const li = document.createElement("li");
  li.className = "planner-task-rule";
  li.dataset.ruleId = trigger.id;

  const head = document.createElement("div");
  head.className = "planner-task-rule-head";
  const title = document.createElement("span");
  title.className = "planner-task-rule-title";
  title.textContent = `Trigger ${index + 1}`;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "btn-ghost planner-task-rule-remove";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    li.remove();
    renumberRuleTitles();
    const profile = getActiveEditProfile();
    if (profile) {
      profile.triggers = collectRulesFromDom();
      rules = profile.triggers;
    } else {
      rules = collectRulesFromDom();
    }
    scheduleSave();
  });
  head.append(title, remove);

  const condTitle = document.createElement("p");
  condTitle.className = "planner-task-section-label";
  condTitle.textContent = "발동 조건";

  const condList = document.createElement("ul");
  condList.className = "planner-task-action-list planner-task-cond-list";
  const conditions = trigger.conditions || [];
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
    if (val === "yolo_detection") continue;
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
  actList.className = "planner-task-action-list";
  const actions = trigger.actions || [];
  if (actions.length) {
    for (const step of actions) actList.appendChild(buildActionStep(step, li));
  } else {
    const empty = document.createElement("li");
    empty.className = "planner-meta planner-task-actions-empty";
    empty.textContent = "허리 · Adapter 변경 · LeRobot 실행 등을 추가하세요.";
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
  actSection.append(actTitle, actList, actAddBar);

  const body = document.createElement("div");
  body.className = "planner-task-rule-body";
  body.append(condSection, actSection);

  li.append(head, body);
  return li;
}

function renumberRuleTitles() {
  const list = document.getElementById("planner-task-rules-list");
  if (!list) return;
  list.querySelectorAll(".planner-task-rule").forEach((row, i) => {
    const title = row.querySelector(".planner-task-rule-title");
    if (title) title.textContent = `Trigger ${i + 1}`;
  });
}

function renderRulesList() {
  const list = document.getElementById("planner-task-rules-list");
  if (!list) return;
  list.innerHTML = "";
  const profile = getActiveEditProfile();
  const rows = profile?.triggers?.length ? profile.triggers : rules;
  rows.forEach((rule, index) => {
    list.appendChild(buildRuleRow(rule, index));
  });
  if (!rows.length) {
    const empty = document.createElement("p");
    empty.className = "planner-meta planner-task-rules-empty";
    empty.textContent =
      "Trigger가 없습니다. 아래 「Trigger 추가」로 발동 조건과 실행 동작을 구성하세요.";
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
    activeEditProfileId = taskDoc.active_profile_id;
    rules = getActiveEditProfile()?.triggers || [];
    persistLocal(taskDoc);
    syncAutoProfileCheckbox();
    return;
  } catch {
    /* offline */
  }
  try {
    const raw = localStorage.getItem(LOCAL_RULES_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      taskDoc = normalizeTaskDoc(parsed);
      activeEditProfileId = taskDoc.active_profile_id;
      rules = getActiveEditProfile()?.triggers || [];
    }
  } catch {
    taskDoc = normalizeTaskDoc({});
    rules = [];
  }
  syncAutoProfileCheckbox();
}

export function getPlannerTaskPolicyRules() {
  return getEffectivePlannerRules();
}

export function getEffectivePlannerRules() {
  if (runtimeTaskProfileId) {
    const runtime = getRuntimeTaskProfile();
    return (runtime?.triggers || []).map((row) => ({ ...row }));
  }
  const list = document.getElementById("planner-task-rules-list");
  if (list?.querySelector(".planner-task-rule")) {
    return collectRulesFromDom();
  }
  const edit = getActiveEditProfile();
  const source = edit?.triggers?.length ? edit.triggers : rules;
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
    syncAutoProfileCheckbox();
    renderTaskProfileTabs();
    renderTaskProfileTags();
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
      if (taskProfileRenaming) return;
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const addBtn = target.closest("[data-action='add-task-profile']");
      if (addBtn) {
        event.preventDefault();
        addTaskProfile();
        return;
      }
      const tab = target.closest(".openvla-phase-profile-tab[data-profile-id]");
      if (!tab) return;
      switchTaskProfile(tab.dataset.profileId);
    });
    profileBar.addEventListener("dblclick", (event) => {
      if (taskProfileRenaming) return;
      const target = event.target;
      if (!(target instanceof HTMLElement)) return;
      const tab = target.closest(".openvla-phase-profile-tab[data-profile-id]");
      if (!tab) return;
      const profileId = tab.dataset.profileId;
      if (!profileId) return;
      event.preventDefault();
      beginTaskProfileRename(profileId);
    });
  }
  const auto = document.getElementById("planner-task-auto-profile-tag");
  if (auto && auto.dataset.bound !== "1") {
    auto.dataset.bound = "1";
    auto.addEventListener("change", () => {
      taskDoc.auto_profile_from_tags = auto.checked;
      scheduleSave();
    });
  }
  const tagInput = document.getElementById("planner-task-profile-tag-input");
  if (tagInput && tagInput.dataset.bound !== "1") {
    tagInput.dataset.bound = "1";
    tagInput.addEventListener("keydown", (event) => {
      if (event.key !== "Enter") return;
      event.preventDefault();
      const profile = getActiveEditProfile();
      if (!profile) return;
      const value = String(tagInput.value || "").trim();
      if (!value) return;
      tagInput.value = "";
      if (profile.tags.includes(value)) return;
      if (profile.tags.length >= TASK_MAX_PROFILE_TAGS) return;
      profile.tags.push(value);
      renderTaskProfileTags();
      scheduleSave();
    });
  }
  const addBtn = document.getElementById("planner-task-rule-add");
  if (addBtn && addBtn.dataset.bound !== "1") {
    addBtn.dataset.bound = "1";
    addBtn.addEventListener("click", () => {
      const profile = getActiveEditProfile();
      if (!profile) return;
      const list = document.getElementById("planner-task-rules-list");
      if (!list) return;
      const empty = list.querySelector(".planner-task-rules-empty");
      if (empty) empty.remove();
      profile.triggers = collectRulesFromDom();
      const rule = defaultRule();
      profile.triggers.push(rule);
      rules = profile.triggers;
      const index = profile.triggers.length - 1;
      list.appendChild(buildRuleRow(rule, index));
      scheduleSave();
    });
  }
}