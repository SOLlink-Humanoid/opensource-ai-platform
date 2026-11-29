"""Task Planner trigger profiles (per-profile ordered triggers + YOLO tags)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

_DEFAULT_PROFILE_NAME = "기본"


def _new_profile_id() -> str:
    return f"tplprof-{uuid4()}"


class TaskPolicyRulesStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def ensure_file(self) -> None:
        if self.path.is_file():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write(self._empty_document())

    def read(self) -> dict[str, Any]:
        self.ensure_file()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            return self._migrate_legacy_list(raw)
        if not isinstance(raw, dict):
            return self._empty_document()
        profiles = raw.get("profiles")
        if not isinstance(profiles, list):
            legacy_rules = raw.get("rules")
            if isinstance(legacy_rules, list):
                return self._migrate_legacy_list(legacy_rules)
            return self._empty_document()
        active = str(raw.get("active_profile_id") or "").strip()
        auto = raw.get("auto_profile_from_tags")
        auto_profile_from_tags = True if auto is None else bool(auto)
        normalized_profiles: list[dict[str, Any]] = []
        for row in profiles:
            if not isinstance(row, dict):
                continue
            pid = str(row.get("id") or "").strip() or _new_profile_id()
            name = str(row.get("name") or "").strip() or _DEFAULT_PROFILE_NAME
            tags_raw = row.get("tags")
            tags = (
                [str(t).strip() for t in tags_raw if str(t).strip()]
                if isinstance(tags_raw, list)
                else []
            )
            triggers_raw = row.get("triggers")
            triggers = [t for t in triggers_raw if isinstance(t, dict)] if isinstance(triggers_raw, list) else []
            normalized_profiles.append(
                {
                    "id": pid,
                    "name": name,
                    "tags": tags[:8],
                    "triggers": triggers,
                }
            )
        if not normalized_profiles:
            normalized_profiles.append(self._default_profile([]))
        if not active or not any(p["id"] == active for p in normalized_profiles):
            active = normalized_profiles[0]["id"]
        return {
            "active_profile_id": active,
            "auto_profile_from_tags": auto_profile_from_tags,
            "profiles": normalized_profiles,
        }

    def replace(self, document: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(document, list):
            document = self._migrate_legacy_list(document)
        elif not isinstance(document, dict):
            document = self._empty_document()
        self._write(document)

    def replace_flat_rules(self, rules: list[dict[str, Any]]) -> None:
        """Legacy PUT { rules: [...] } — keep single active profile."""
        doc = self.read()
        active = doc.get("active_profile_id") or ""
        profiles = doc.get("profiles") or []
        hit = next((p for p in profiles if p.get("id") == active), None)
        if hit is None:
            hit = self._default_profile(rules)
            profiles = [hit]
        else:
            hit["triggers"] = rules
        doc["profiles"] = profiles
        doc["active_profile_id"] = hit["id"]
        self._write(doc)

    def _empty_document(self) -> dict[str, Any]:
        profile = self._default_profile([])
        return {
            "active_profile_id": profile["id"],
            "auto_profile_from_tags": True,
            "profiles": [profile],
        }

    def _default_profile(self, triggers: list[dict[str, Any]]) -> dict[str, Any]:
        pid = _new_profile_id()
        return {
            "id": pid,
            "name": _DEFAULT_PROFILE_NAME,
            "tags": [],
            "triggers": triggers,
        }

    def _migrate_legacy_list(self, rules: list[Any]) -> dict[str, Any]:
        triggers = [row for row in rules if isinstance(row, dict)]
        profile = self._default_profile(triggers)
        return {
            "active_profile_id": profile["id"],
            "auto_profile_from_tags": True,
            "profiles": [profile],
        }

    def _write(self, document: dict[str, Any]) -> None:
        self.path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )