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


def normalize_section_id(raw: str) -> str:
    """Manifest/UI id (e.g. ``1-big``), not a Peft adapter name."""
    text = str(raw or "").strip()
    if text.startswith("section-"):
        return text[len("section-") :]
    return text


def initial_active_section(manifest: dict[str, Any]) -> str | None:
    raw = manifest.get("active_on_load")
    if raw is None or str(raw).strip() == "":
        return None
    section = normalize_section_id(str(raw))
    return section or None


def paired_section_dirs(adapter_dir: Path) -> tuple[Path, Path] | None:
    joints = adapter_dir / "joints"
    phase = adapter_dir / "phase"
    if not (joints / "adapter_model.safetensors").is_file():
        return None
    if not (phase / "adapter_model.safetensors").is_file():
        return None
    return joints, phase


def is_paired_adapter_path(adapter_dir: Path) -> bool:
    return paired_section_dirs(adapter_dir) is not None


def build_paired_manifest(model_dir: Path) -> dict[str, Any] | None:
    root = model_dir.expanduser().resolve()
    adapters_root = root / "adapters"
    if not adapters_root.is_dir():
        return None
    entries: list[dict[str, Any]] = []
    for section_dir in sorted(p for p in adapters_root.iterdir() if p.is_dir()):
        if not is_paired_adapter_path(section_dir):
            continue
        name = section_dir.name
        section = name[len("section-") :] if name.startswith("section-") else name
        rel = section_dir.relative_to(root).as_posix()
        meta: dict[str, Any] = {}
        section_json = section_dir / "joints" / "section.json"
        if section_json.is_file():
            try:
                raw = json.loads(section_json.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    meta = raw
            except (OSError, json.JSONDecodeError):
                pass
        entries.append(
            {
                "section": section,
                "path": rel,
                "paired": True,
                "shards": list(meta.get("shards") or []),
                "image_path_prefix": str(meta.get("image_path_prefix") or ""),
            }
        )
    if not entries:
        return None
    return {
        "format": BUNDLE_FORMAT,
        "bundle_variant": "paired-adapters",
        "base_model": "openvla/openvla-7b",
        "base_path": "base",
        "load_all_adapters": True,
        "adapters": entries,
    }


def is_section_bundle(model_dir: Path) -> bool:
    """True when ``model_dir`` is a packaged sections bundle (not a merged full model)."""
    root = model_dir.expanduser().resolve()
    base_config = root / "base" / "config.json"
    if not base_config.is_file():
        return False
    if (root / SECTIONS_MANIFEST).is_file():
        return True
    return build_paired_manifest(root) is not None


def resolve_bundle_manifest(model_dir: Path) -> dict[str, Any]:
    root = model_dir.expanduser().resolve()
    manifest_path = root / SECTIONS_MANIFEST
    if manifest_path.is_file():
        return read_sections_manifest(root)
    paired = build_paired_manifest(root)
    if paired is not None:
        return paired
    raise FileNotFoundError(f"No {SECTIONS_MANIFEST} or paired adapters under {root}")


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


def manifest_uses_paired_adapters(manifest: dict[str, Any], bundle_dir: Path) -> bool:
    if manifest.get("bundle_variant") == "paired-adapters":
        return True
    for item in manifest.get("adapters") or []:
        rel = str(item.get("path") or "").strip()
        if not rel:
            continue
        if is_paired_adapter_path(bundle_dir / rel):
            return True
    return False