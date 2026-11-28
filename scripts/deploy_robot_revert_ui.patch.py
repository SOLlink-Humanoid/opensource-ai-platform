#!/usr/bin/env python3
"""Revert section UI/API on robot; keep OpenVLA engine bundle inference."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path("/home/agi/app/openvla-script/opensource-ai-platform")
APP = ROOT / "backend/app.py"
SCHEMAS = ROOT / "backend/platform/schemas.py"
RUN = ROOT / "backend/openvla/openvla_run.py"
LIVE = ROOT / "backend/openvla/openvla_live.py"
INDEX = ROOT / "frontend/index.html"
APPJS = ROOT / "frontend/app.js"


def revert_app(text: str) -> str:
    text = text.replace(
        "    OpenVLAModelEntry,\n"
        "    OpenVLAModelsResponse,\n"
        "    OpenVLASetSectionRequest,\n"
        "    OpenVLASetSectionResponse,\n",
        "    OpenVLAModelsResponse,\n",
    )
    if "openvla_set_section" in text:
        text = re.sub(
            r"\n    @app\.post\(\"/api/openvla/section\", response_model=OpenVLASetSectionResponse\)\n"
            r"    def openvla_set_section\(body: OpenVLASetSectionRequest\) -> OpenVLASetSectionResponse:.*?\n\n",
            "\n",
            text,
            count=1,
            flags=re.DOTALL,
        )
        old = """        entries = settings.list_model_versions()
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
        )"""
        new = """        versions = [m["id"] for m in settings.list_model_versions()]
        latest = resolve_latest_model_version(settings)
        return OpenVLAModelsResponse(
            latest_version=latest,
            model_root=str(settings.openvla_root),
            versions=versions,
        )"""
        text = text.replace(old, new)

    text = text.replace(
        '        section = (body.section or settings.openvla_section).strip() or "1"\n\n',
        "",
    )
    text = text.replace(
        "                    instruction=instruction,\n"
        "                    section=section,\n",
        "                    instruction=instruction,\n",
    )
    text = text.replace(
        "                    joint_stopped_epsilon=platform.joint_stopped_epsilon,\n"
        "                    section=settings.openvla_section,\n",
        "                    joint_stopped_epsilon=platform.joint_stopped_epsilon,\n",
    )
    text = text.replace(
        "        openvla_section=snap.openvla_section,\n",
        "",
    )
    return text


def revert_schemas(text: str) -> str:
    text = text.replace("    section: str | None = None\n", "")
    text = text.replace("    openvla_section: str | None = None\n", "")
    for block in (
        "class OpenVLAModelEntry(BaseModel):\n"
        "    id: str\n"
        "    bundle_format: str | None = None\n"
        "    sections: list[str] = Field(default_factory=list)\n\n\n",
        "    models: list[OpenVLAModelEntry] = Field(default_factory=list)\n"
        "    default_section: str = \"1\"\n"
        "    active_section: str | None = None\n\n\n"
        "class OpenVLASetSectionRequest(BaseModel):\n"
        "    section: str = Field(..., min_length=1)\n\n\n"
        "class OpenVLASetSectionResponse(BaseModel):\n"
        "    ok: bool\n"
        "    active_section: str\n"
        "    model_version: str | None = None\n\n\n",
    ):
        text = text.replace(block, "")
    return text


def revert_run(text: str) -> str:
    text = text.replace(
        "    section: str | None = None,\n",
        "",
    )
    text = text.replace(
        "        section=section,\n",
        "",
    )
    text = text.replace(
        "        openvla_section=inference.section,\n",
        "",
    )
    return text


def revert_live(text: str) -> str:
    text = text.replace("    openvla_section: str | None = None\n", "")
    text = text.replace(
        "        section: str | None = None,\n",
        "",
    )
    text = text.replace("        self._section = (section or \"\").strip() or None\n", "")
    text = text.replace(
        "\n    def set_section(self, section: str | None) -> None:\n"
        "        text = (section or \"\").strip()\n"
        "        self._section = text or None\n",
        "",
    )
    text = text.replace("            section=self._section,\n", "")
    text = text.replace("            openvla_section=inference.section,\n", "")
    return text


def revert_index(html: str) -> str:
    block = re.compile(
        r"\s*<label class=\"meta\" for=\"openvla-section\">section</label>.*?"
        r"</select>\n",
        re.DOTALL,
    )
    return block.sub("\n", html)


def revert_appjs(js: str) -> str:
    js = re.sub(
        r"\nasync function applyOpenvlaSection[\s\S]*?\n}\n",
        "\n",
        js,
        count=1,
    )
    js = js.replace(
        "      const sec = openvlaModelsCache.active_section || openvlaModelsCache.default_section;\n"
        "      el.textContent = `model: ${openvlaModelsCache.latest_version}${sec ? ` · section ${sec}` : \"\"}`;\n",
        "      el.textContent = `model: ${openvlaModelsCache.latest_version}`;\n",
    )
    js = re.sub(
        r"\n    const sel = document\.getElementById\(\"openvla-section\"\);[\s\S]*?sel\.value = [\s\S]*?\n    }",
        "",
        js,
        count=1,
    )
    js = re.sub(
        r"\n    const sectionSel[\s\S]*?await applyOpenvlaSection\(section\);\n",
        "\n",
        js,
        count=1,
    )
    js = js.replace(
        '    const result = await apiPost("/api/openvla/infer", { section });',
        '    const result = await apiPost("/api/openvla/infer", {});',
    )
    js = js.replace(
        "  const sec = v.openvla_section ? `section ${v.openvla_section} · ` : \"\";\n"
        "  document.getElementById(\"openvla-meta\").textContent = v.ready\n"
        "    ? `${sec}${v.model_version} · ${v.inference_ms?.toFixed(0) ?? \"—\"} ms · \"${v.command}\" · ${status}`\n",
        "  document.getElementById(\"openvla-meta\").textContent = v.ready\n"
        "    ? `${v.model_version} · ${v.inference_ms?.toFixed(0) ?? \"—\"} ms · \"${v.command}\" · ${status}`\n",
    )
    js = re.sub(
        r"\ndocument\.getElementById\(\"openvla-section\"\)\?\.addEventListener[\s\S]*?\n\}\);\n",
        "\n",
        js,
        count=1,
    )
    return js


def main() -> None:
    APP.write_text(revert_app(APP.read_text(encoding="utf-8")), encoding="utf-8")
    SCHEMAS.write_text(revert_schemas(SCHEMAS.read_text(encoding="utf-8")), encoding="utf-8")
    RUN.write_text(revert_run(RUN.read_text(encoding="utf-8")), encoding="utf-8")
    LIVE.write_text(revert_live(LIVE.read_text(encoding="utf-8")), encoding="utf-8")
    if INDEX.is_file():
        INDEX.write_text(revert_index(INDEX.read_text(encoding="utf-8")), encoding="utf-8")
    if APPJS.is_file():
        APPJS.write_text(revert_appjs(APPJS.read_text(encoding="utf-8")), encoding="utf-8")
    print("reverted UI/API; engine bundle load unchanged")


if __name__ == "__main__":
    main()