from backend.planner import task_run_log as log_mod
from backend.planner.task_run_log import append_line, create_session, finish_session


def test_task_run_log_session_lifecycle(monkeypatch, tmp_path):
    monkeypatch.setattr(log_mod, "platform_root", lambda: tmp_path)
    monkeypatch.setattr(log_mod, "_SESSIONS", {})

    session_id, path = create_session(profile="small-box-vertical")
    assert path.is_file()
    assert session_id

    append_line(session_id, "2026-01-01T00:00:00 OPENVLA_INFER next_phase=2")
    append_line(session_id, "2026-01-01T00:00:01 PHASE_ACTIONS phase=Phase 1 count=1")

    finished = finish_session(session_id, outcome="completed", detail="ok")
    assert finished == path
    text = path.read_text(encoding="utf-8")
    assert "TASK_START" in text
    assert "profile=small-box-vertical" in text
    assert "OPENVLA_INFER" in text
    assert "PHASE_ACTIONS" in text
    assert "TASK_END outcome=completed" in text
    assert "detail=ok" in text