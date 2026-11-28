/** 연속 Task 프로필 편집 · 저장. */

import { ACTION_KINDS, defaultActionStep } from "./planner_task_actions.js";

function defaultContinuousStep(kind) {
  const step = defaultActionStep(kind);
  if (kind === "waist") step.waist_mode = "partial";
  return step;
}

const LOCAL_KEY = "oap-continuous-tasks";

let doc = { active_profile_id: "", profiles: [] };
let catalog = {
  policies: [],
  partialWaist: [],
};
let saveTimer = null;
let loaded = false;
let runHighlightProfileId = "";
let runHighlightStepId = "";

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

function newId(prefix) {
  return typeof crypto !== "undefined" && crypto.randomUUID
    ? crypto.randomUUID()
    : `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function defaultProfile() {
  return { id: newId("ctprof"), name: "", phase_profile: "", steps: [] };
}

function setStatus(message, { err = false } = {}) {
  const el = document.getElementById("planner-continuous-status");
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

function appendOption(select, value, label, { selected = false, disabled = false } = {}) {
  const opt = document.createElement("option");
  opt.value = value;
  opt.textContent = label;
  opt.selected = selected;
  opt.disabled = disabled;
  select.appendChild(opt);
}

function partialWaistPosesForFile(filename) {
  const file = String(filename || "").trim();
  const hit = (catalog.partialWaist || []).find((row) => String(row.file) === file);
  return hit?.poses || [];
}

function fillPartialFileSelect(select, fileValue) {
  select.innerHTML = "";
  appendOption(select, "", "JSON 파일…", { selected: fileValue === "" });
  const files = [...new Set((catalog.partialWaist || []).map((r) => String(r.file || "")).filter(Boolean))];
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
    const folder = String(row.folder || "").trim();
    let label = folder ? `${folder} / ${name}` : name;
    if (name === "turn") {
      label += " (yaw 0 — 정면)";
    } else if (name === "turn-right") {
      label += " (오른쪽)";
    } else if (name === "turn-left") {
      label += " (왼쪽)";
    }
    appendOption(select, name, label, { selected: poseName === name });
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
    const runnable = p.model_exists !== false && p.model_compatible !== false;
    appendOption(select, id, `${p.name || id}${runnable ? "" : " (실행 불가)"}`, {
      selected: policyId === id,
      disabled: !runnable,
    });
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

function stepFromEl(stepEl) {
  const kind = stepEl.dataset.actionKind || "";
  const id = stepEl.dataset.actionId || newId("ctstep");
  if (kind === "lerobot_policy") {
    return {
      id,
      kind,
      policy_id: stepEl.querySelector('[data-field="policy_id"]')?.value ?? "",
    };
  }
  const speedRaw = Number(stepEl.querySelector('[data-field="waist_speed"]')?.value ?? "");
  return {
    id,
    kind: "waist",
    waist_partial_file: stepEl.querySelector('[data-field="waist_partial_file"]')?.value ?? "",
    waist_pose_name: stepEl.querySelector('[data-field="waist_pose_name"]')?.value ?? "",
    waist_speed: Number.isFinite(speedRaw) ? Math.min(2, Math.max(0.01, speedRaw)) : 0.05,
  };
}

function profileFromEl(card) {
  const steps = [];
  for (const step of card.querySelectorAll(".planner-task-action-step")) {
    steps.push(stepFromEl(step));
  }
  return {
    id: card.dataset.profileId || newId("ctprof"),
    name: String(card.querySelector('[data-field="name"]')?.value ?? "").trim(),
    phase_profile: "",
    steps,
  };
}

function collectDocFromDom() {
  const list = document.getElementById("planner-continuous-profiles-list");
  const profiles = [];
  if (list) {
    for (const card of list.querySelectorAll(".continuous-profile-card")) {
      profiles.push(profileFromEl(card));
    }
  }
  const active = document.getElementById("planner-continuous-active-profile");
  const activeId =
    active instanceof HTMLSelectElement ? active.value : doc.active_profile_id || "";
  return { active_profile_id: activeId, profiles };
}

function scheduleSave() {
  if (saveTimer) clearTimeout(saveTimer);
  saveTimer = setTimeout(() => void flushSave(), 450);
}

async function flushSave() {
  doc = collectDocFromDom();
  try {
    localStorage.setItem(LOCAL_KEY, JSON.stringify(doc));
  } catch {
    /* ignore */
  }
  setStatus("저장 중…");
  try {
    const data = await plannerApi("/api/planner/continuous-tasks", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(doc),
    });
    doc = {
      active_profile_id: data.active_profile_id || "",
      profiles: data.profiles || doc.profiles,
    };
    syncRunProfileSelect();
    setStatus("저장됨");
    window.setTimeout(() => setStatus(""), 1200);
  } catch (e) {
    setStatus(`저장 실패: ${e.message}`, { err: true });
  }
}

function buildStepRow(step, card, index) {
  const kind = String(step.kind || "waist");
  const li = document.createElement("li");
  li.className = "planner-task-action-step";
  li.dataset.actionId = step.id;
  li.dataset.actionKind = kind;

  const head = document.createElement("div");
  head.className = "planner-task-action-head";
  const title = document.createElement("span");
  title.className = "planner-task-action-title";
  title.textContent = `단계 ${index + 1}`;
  const kindLabel = document.createElement("span");
  kindLabel.className = "planner-task-action-kind";
  kindLabel.textContent = ACTION_KINDS[kind] || kind;
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "btn-ghost planner-task-action-remove";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    li.remove();
    renumberSteps(card);
    scheduleSave();
  });
  head.append(title, kindLabel, remove);

  const body = document.createElement("div");
  body.className = "planner-task-action-body";

  if (kind === "lerobot_policy") {
    const policySel = document.createElement("select");
    policySel.dataset.field = "policy_id";
    policySel.className = "planner-task-rule-policy";
    fillPolicySelect(policySel, step.policy_id);
    policySel.addEventListener("change", scheduleSave);
    body.append(mkField("LeRobot Policy", policySel));
  } else {
    const fileSel = document.createElement("select");
    fileSel.dataset.field = "waist_partial_file";
    fillPartialFileSelect(fileSel, step.waist_partial_file);
    const poseSel = document.createElement("select");
    poseSel.dataset.field = "waist_pose_name";
    fillWaistPoseSelect(poseSel, String(step.waist_partial_file || ""), step.waist_pose_name);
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

function renumberSteps(card) {
  card.querySelectorAll(".planner-task-action-step").forEach((row, i) => {
    const t = row.querySelector(".planner-task-action-title");
    if (t) t.textContent = `단계 ${i + 1}`;
  });
}

function appendStep(card, kind) {
  const list = card.querySelector(".planner-continuous-steps");
  const empty = list?.querySelector(".planner-task-actions-empty");
  if (empty) empty.remove();
  const step = defaultContinuousStep(kind);
  const index = list.querySelectorAll(".planner-task-action-step").length;
  list.appendChild(buildStepRow(step, card, index));
  scheduleSave();
}

function buildProfileCard(profile, index) {
  const li = document.createElement("li");
  li.className = "continuous-profile-card planner-task-rule";
  li.dataset.profileId = profile.id;

  const head = document.createElement("div");
  head.className = "planner-task-rule-head";
  const nameWrap = document.createElement("label");
  nameWrap.className = "planner-task-rule-name-wrap";
  const nameLabel = document.createElement("span");
  nameLabel.className = "planner-task-rule-name-label";
  nameLabel.textContent = "프로필";
  const nameInput = document.createElement("input");
  nameInput.type = "text";
  nameInput.className = "planner-task-rule-name";
  nameInput.dataset.field = "name";
  nameInput.placeholder = `연속 프로필 ${index + 1}`;
  nameInput.value = profile.name || "";
  nameInput.addEventListener("input", scheduleSave);
  nameWrap.append(nameLabel, nameInput);
  const remove = document.createElement("button");
  remove.type = "button";
  remove.className = "btn-ghost planner-task-rule-remove";
  remove.textContent = "삭제";
  remove.addEventListener("click", () => {
    li.remove();
    refreshRunSelectOptions();
    scheduleSave();
  });
  head.append(nameWrap, remove);

  const runTitle = document.createElement("p");
  runTitle.className = "planner-task-section-label";
  runTitle.textContent = "실행 순서";

  const stepList = document.createElement("ul");
  stepList.className = "planner-task-action-list planner-continuous-steps";
  const steps = profile.steps || [];
  if (steps.length) {
    steps.forEach((s, i) => stepList.appendChild(buildStepRow(s, li, i)));
  } else {
    const empty = document.createElement("li");
    empty.className = "planner-meta planner-task-actions-empty";
    empty.textContent = "허리 턴과 Policy를 번갈아 추가하세요.";
    stepList.appendChild(empty);
  }

  const addBar = document.createElement("div");
  addBar.className = "planner-task-action-add-bar";
  const kindSelect = document.createElement("select");
  kindSelect.className = "planner-task-action-kind-select";
  for (const [val, label] of Object.entries(ACTION_KINDS)) {
    appendOption(kindSelect, val, label);
  }
  const addBtn = document.createElement("button");
  addBtn.type = "button";
  addBtn.className = "btn-ghost planner-task-action-add";
  addBtn.textContent = "+ 단계 추가";
  addBtn.addEventListener("click", () => appendStep(li, kindSelect.value || "waist"));
  addBar.append(kindSelect, addBtn);

  const runSection = document.createElement("section");
  runSection.className = "planner-task-rule-section planner-task-rule-section--run";
  runSection.append(runTitle, stepList, addBar);

  li.append(head, runSection);
  return li;
}

function refreshRunSelectOptions() {
  const runSel = document.getElementById("planner-continuous-run-profile");
  const activeSel = document.getElementById("planner-continuous-active-profile");
  const profiles = doc.profiles || collectDocFromDom().profiles;
  for (const sel of [runSel, activeSel]) {
    if (!(sel instanceof HTMLSelectElement)) continue;
    const prev = sel.value;
    sel.innerHTML = "";
    appendOption(sel, "", "프로필 선택…", { selected: !prev });
    for (const p of profiles) {
      const id = String(p.id || "");
      const label = String(p.name || "").trim() || id.slice(0, 8);
      appendOption(sel, id, label, { selected: prev === id });
    }
  }
}

export function syncRunProfileSelect() {
  refreshRunSelectOptions();
  const runSel = document.getElementById("planner-continuous-run-profile");
  if (runSel instanceof HTMLSelectElement && doc.active_profile_id) {
    runSel.value = doc.active_profile_id;
  }
}

export function getSelectedContinuousProfileId() {
  const activeSel = document.getElementById("planner-continuous-active-profile");
  if (activeSel instanceof HTMLSelectElement && activeSel.value) {
    return activeSel.value;
  }
  const runSel = document.getElementById("planner-continuous-run-profile");
  if (runSel instanceof HTMLSelectElement && runSel.value) {
    return runSel.value;
  }
  return doc.active_profile_id || "";
}

export function getContinuousProfileById(id) {
  const token = String(id || "").trim();
  if (!token) return null;
  const fromDom = collectDocFromDom();
  const list = fromDom.profiles.length ? fromDom.profiles : doc.profiles;
  return list.find((p) => String(p.id) === token) || null;
}

function applyContinuousRunHighlight() {
  const list = document.getElementById("planner-continuous-profiles-list");
  if (!list) return;
  const profileToken = String(runHighlightProfileId || "");
  const stepToken = String(runHighlightStepId || "");
  for (const card of list.querySelectorAll(".continuous-profile-card")) {
    const pid = String(card.dataset.profileId || "");
    const profileOn = Boolean(profileToken && pid === profileToken);
    card.classList.toggle("continuous-profile-running", profileOn);
    for (const row of card.querySelectorAll(".planner-task-action-step")) {
      const sid = String(row.dataset.actionId || "");
      const stepOn = profileOn && Boolean(stepToken && sid === stepToken);
      row.classList.toggle("continuous-step-running", stepOn);
      if (stepOn) {
        row.scrollIntoView({ block: "nearest", behavior: "smooth" });
      }
    }
  }
}

export function setContinuousRunHighlight(profileId, stepId) {
  runHighlightProfileId = String(profileId || "").trim();
  runHighlightStepId = String(stepId || "").trim();
  applyContinuousRunHighlight();
}

export function clearContinuousRunHighlight() {
  runHighlightProfileId = "";
  runHighlightStepId = "";
  applyContinuousRunHighlight();
}

export function policyDisplayName(policyId) {
  const token = String(policyId || "").trim();
  const hit = (catalog.policies || []).find((p) => String(p.id) === token);
  return hit ? String(hit.name || hit.id) : token;
}

function renderProfiles() {
  const list = document.getElementById("planner-continuous-profiles-list");
  if (!list) return;
  list.innerHTML = "";
  const profiles = doc.profiles || [];
  profiles.forEach((p, i) => list.appendChild(buildProfileCard(p, i)));
  if (!profiles.length) {
    const empty = document.createElement("p");
    empty.className = "planner-meta planner-task-rules-empty";
    empty.textContent = "「프로필 추가」로 연속 실행 순서를 만드세요.";
    list.appendChild(empty);
  }
  refreshRunSelectOptions();
  applyContinuousRunHighlight();
}

async function refreshCatalog() {
  await Promise.all([
    plannerApi("/api/lerobot/policies").then((data) => {
      catalog.policies = data.policies || [];
    }),
    plannerApi("/api/planner/partial-waist-poses").then((data) => {
      catalog.partialWaist = data.files || [];
    }),
  ]);
}

async function loadDoc() {
  try {
    const data = await plannerApi("/api/planner/continuous-tasks");
    doc = {
      active_profile_id: data.active_profile_id || "",
      profiles: data.profiles || [],
    };
    localStorage.setItem(LOCAL_KEY, JSON.stringify(doc));
    return;
  } catch {
    /* offline */
  }
  try {
    const raw = localStorage.getItem(LOCAL_KEY);
    if (raw) doc = JSON.parse(raw);
  } catch {
    doc = { active_profile_id: "", profiles: [] };
  }
}

export async function initPlannerContinuousCache() {
  if (!loaded) {
    await loadDoc();
    loaded = true;
  }
  syncRunProfileSelect();
}

export async function onPlannerContinuousPaneOpen() {
  setStatus("불러오는 중…");
  try {
    await refreshCatalog();
    if (!loaded) {
      await loadDoc();
      loaded = true;
    }
    renderProfiles();
    const activeSel = document.getElementById("planner-continuous-active-profile");
    if (activeSel instanceof HTMLSelectElement) {
      activeSel.value = doc.active_profile_id || "";
    }
    setStatus("");
  } catch (e) {
    setStatus(e.message || String(e), { err: true });
  }
}

export function initPlannerContinuousSettings() {
  const addBtn = document.getElementById("planner-continuous-profile-add");
  addBtn?.addEventListener("click", () => {
    const list = document.getElementById("planner-continuous-profiles-list");
    if (!list) return;
    const empty = list.querySelector(".planner-task-rules-empty");
    empty?.remove();
    const profile = defaultProfile();
    doc = collectDocFromDom();
    doc.profiles.push(profile);
    list.appendChild(buildProfileCard(profile, doc.profiles.length - 1));
    refreshRunSelectOptions();
    scheduleSave();
  });

  const activeSel = document.getElementById("planner-continuous-active-profile");
  activeSel?.addEventListener("change", scheduleSave);

  const runSel = document.getElementById("planner-continuous-run-profile");
  runSel?.addEventListener("change", () => {
    if (runSel instanceof HTMLSelectElement && runSel.value) {
      doc.active_profile_id = runSel.value;
      if (activeSel instanceof HTMLSelectElement) {
        activeSel.value = runSel.value;
      }
      scheduleSave();
    }
  });
}