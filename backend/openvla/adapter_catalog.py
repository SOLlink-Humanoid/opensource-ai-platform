"""List section adapter ids for the latest OpenVLA bundle."""

from __future__ import annotations

from pathlib import Path

from web.config import Settings
from web.openvla.openvla_section_bundle import (
    build_paired_manifest,
    is_section_bundle,
    list_section_ids,
    resolve_bundle_manifest,
)

from .openvla_run import resolve_latest_model_version


def _sections_for_model_dir(model_dir: Path) -> list[str]:
    if not is_section_bundle(model_dir):
        return []
    try:
        manifest = resolve_bundle_manifest(model_dir)
    except (OSError, ValueError):
        paired = build_paired_manifest(model_dir)
        if paired is None:
            return []
        manifest = paired
    try:
        return list_section_ids(manifest)
    except (TypeError, AttributeError):
        return []


def latest_model_adapters(settings: Settings) -> tuple[str | None, list[str]]:
    latest = resolve_latest_model_version(settings)
    if not latest:
        return None, []
    model_dir = settings.model_dir(latest)
    if model_dir is None:
        return latest, []
    return latest, _sections_for_model_dir(model_dir.expanduser().resolve())