/** Task 실행 하단 작업 로그 (Task 시작 시 초기화·갱신). */

/** Task는 Stop까지 계속 돌기 때문에 오래된 줄은 버린다. */
const MAX_LOG_LINES = 1500;

let lines = [];

function ts() {
  return new Date().toLocaleTimeString("ko-KR", { hour12: false });
}

function renderPlannerTaskLogView() {
  const el = document.getElementById("planner-task-log");
  if (!(el instanceof HTMLElement)) return;
  if (!lines.length) {
    el.textContent = "Task 시작을 누르면 작업 로그가 표시됩니다.";
    el.classList.add("is-placeholder");
    return;
  }
  el.classList.remove("is-placeholder");
  el.textContent = lines.join("\n");
  el.scrollTop = el.scrollHeight;
}

export function refreshPlannerTaskLog() {
  lines = [];
  renderPlannerTaskLogView();
}

export function appendPlannerTaskLog(message, { level = "info" } = {}) {
  const text = String(message ?? "").trim();
  if (!text) return;
  const prefix = level === "err" ? "[!] " : level === "ok" ? "[✓] " : "";
  lines.push(`[${ts()}] ${prefix}${text}`);
  if (lines.length > MAX_LOG_LINES) {
    lines.splice(0, lines.length - MAX_LOG_LINES);
  }
  renderPlannerTaskLogView();
}

/** 단계 전환·의사결정 (관절값은 넣지 않음). */
export function appendPlannerTaskStage(stage, detail, { level = "info" } = {}) {
  const tag = String(stage || "").trim();
  const body = String(detail || "").trim();
  if (!body) return;
  const line = tag ? `${tag} — ${body}` : body;
  appendPlannerTaskLog(line, { level });
}

export function initPlannerTaskLog() {
  renderPlannerTaskLogView();
}
