"""Detect and describe openvla-model-factory section bundles (base + LoRA adapters)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

BUNDLE_FORMAT = "openvla-section-bundle"
SECTIONS_MANIFEST = "sections.json"


def adapter_key(section_id: str) -> str:
    text = str(section_id).strip()
    if text.startswith("section-"):
        return text
    return f"section-{text}"


def is_section_bundle(model_dir: Path) -> bool:
    """True when ``model_dir`` is a packaged sections bundle (not a merged full model)."""
    root = model_dir.expanduser().resolve()
    manifest = root / SECTIONS_MANIFEST
    base_config = root / "base" / "config.json"
    return manifest.is_file() and base_config.is_file()


def read_sections_manifest(model_dir: Path) -> dict[str, Any]:
    path = model_dir.expanduser().resolve() / SECTIONS_MANIFEST
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"{path} is not an {BUNDLE_FORMAT} bundle")
    return payload


def list_section_ids(manifest: dict[str, Any]) -> list[str]:
    ids: list[str] = []
    for item in manifest.get("adapters") or []:
        section = str(item.get("section", "")).strip()
        if section:
            ids.append(section)
    return ids