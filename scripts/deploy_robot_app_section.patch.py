#!/usr/bin/env python3
"""Patch robot app.py for OpenVLA section bundle API (idempotent)."""

from __future__ import annotations

from pathlib import Path

APP = Path("/home/agi/app/openvla-script/opensource-ai-platform/backend/app.py")


def main() -> None:
    text = APP.read_text(encoding="utf-8")
    original = text

    if "OpenVLAModelEntry" not in text:
        text = text.replace(
            "    OpenVLAModelsResponse,\n",
            "    OpenVLAModelEntry,\n"
            "    OpenVLAModelsResponse,\n"
            "    OpenVLASetSectionRequest,\n"
            "    OpenVLASetSectionResponse,\n",
        )

    old_engine = """        openvla = OpenVLAEngine(
            settings.openvla_root if not settings.mock else None,
            default_unnorm_key=settings.default_unnorm_key,
            mock=settings.mock,
            device_preference=settings.openvla_device,
        )"""
    new_engine = """        openvla = OpenVLAEngine(
            settings.openvla_root if not settings.mock else None,
            default_unnorm_key=settings.default_unnorm_key,
            mock=settings.mock,
            device_preference=settings.openvla_device,
            default_section=settings.openvla_section,
        )"""
    text = text.replace(old_engine, new_engine)

    old_models = """    @app.get("/api/openvla/models", response_model=OpenVLAModelsResponse)
    def openvla_models() -> OpenVLAModelsResponse:
        versions = [m["id"] for m in settings.list_model_versions()]
        latest = resolve_latest_model_version(settings)
        return OpenVLAModelsResponse(
            latest_version=latest,
            model_root=str(settings.openvla_root),
            versions=versions,
        )"""
    new_models = """    @app.get("/api/openvla/models", response_model=OpenVLAModelsResponse)
    def openvla_models() -> OpenVLAModelsResponse:
        entries = settings.list_model_versions()
        versions = [m["id"] for m in entries]
        latest = resolve_latest_model_version(settings)
        engine = state.get("openvla")
        active = getattr(engine, "active_section", None)
        models = [
            OpenVLAModelEntry(
                id=m["id"],
                bundle_format=m.get("bundle_format"),
                sections=list(m.get("sections") or []),
            )
            for m in entries
        ]
        return OpenVLAModelsResponse(
            latest_version=latest,
            model_root=str(settings.openvla_root),
            versions=versions,
            models=models,
            default_section=settings.openvla_section,
            active_section=active,
        )

    @app.post("/api/openvla/section", response_model=OpenVLASetSectionResponse)
    def openvla_set_section(body: OpenVLASetSectionRequest) -> OpenVLASetSectionResponse:
        engine = _openvla_engine()
        try:
            engine.set_active_section(body.section.strip())
        except (KeyError, RuntimeError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        live = state.get("openvla_live")
        if live is not None and hasattr(live, "set_section"):
            live.set_section(engine.active_section or body.section.strip())
        return OpenVLASetSectionResponse(
            ok=True,
            active_section=engine.active_section or body.section.strip(),
            model_version=engine.loaded_version,
        )"""
    if old_models in text:
        text = text.replace(old_models, new_models)
    elif "openvla_set_section" not in text:
        raise SystemExit("openvla_models block not found; patch manually")

    marker = "                snap = run_openvla_on_snapshot("
    if "section=section" not in text and marker in text:
        text = text.replace(
            "        phase_profile = _resolve_openvla_phase_profile(body.phase_profile)\n\n        engine = _openvla_engine()",
            "        phase_profile = _resolve_openvla_phase_profile(body.phase_profile)\n"
            "        section = (body.section or settings.openvla_section).strip() or \"1\"\n\n"
            "        engine = _openvla_engine()",
            1,
        )
        text = text.replace(
            "                    instruction=instruction,\n",
            "                    instruction=instruction,\n"
            "                    section=section,\n",
            1,
        )

    live_marker = "                    joint_stopped_epsilon=platform.joint_stopped_epsilon,\n                )"
    if "section=settings.openvla_section" not in text and live_marker in text:
        text = text.replace(
            live_marker,
            "                    joint_stopped_epsilon=platform.joint_stopped_epsilon,\n"
            "                    section=settings.openvla_section,\n                )",
            1,
        )

    snap_marker = "        model_version=snap.model_version,\n        phase_text=snap.phase_text,"
    if "openvla_section=snap.openvla_section" not in text and snap_marker in text:
        text = text.replace(
            snap_marker,
            "        model_version=snap.model_version,\n"
            "        openvla_section=snap.openvla_section,\n"
            "        phase_text=snap.phase_text,",
        )

    if text == original:
        print("no changes (already patched?)")
        return
    APP.write_text(text, encoding="utf-8")
    print("patched", APP)


if __name__ == "__main__":
    main()