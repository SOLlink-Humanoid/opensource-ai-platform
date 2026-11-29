"""Task Planner triggers keyed by OpenVLA phase profile name."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_DEFAULT_PROFILE_NAME = "기본"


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
        by_raw = raw.get("by_phase_profile")
        if isinstance(by_raw, dict):
            return self._normalize_document(raw)
        profiles = raw.get("profiles")
        if isinstance(profiles, list):
            return self._migrate_legacy_profiles(raw)
        legacy_rules = raw.get("rules")
        if isinstance(legacy_rules, list):
            return self._migrate_legacy_list(legacy_rules)
        return self._empty_document()

    def replace(self, document: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(document, list):
            document = self._migrate_legacy_list(document)
        elif not isinstance(document, dict):
            document = self._empty_document()
        else:
            document = self._normalize_document(document)
        self._write(document)

    def replace_flat_rules(self, rules: list[dict[str, Any]]) -> None:
        doc = self.read()
        active = str(doc.get("active_phase_profile") or "").strip()
        by_profile: dict[str, Any] = dict(doc.get("by_phase_profile") or {})
        if not active or active not in by_profile:
            active = next(iter(by_profile), _DEFAULT_PROFILE_NAME)
            if active not in by_profile:
                by_profile[active] = {"triggers": []}
        by_profile[active] = {"triggers": rules}
        doc["active_phase_profile"] = active
        doc["by_phase_profile"] = by_profile
        self._write(doc)

    def _empty_document(self) -> dict[str, Any]:
        return {
            "active_phase_profile": _DEFAULT_PROFILE_NAME,
            "by_phase_profile": {_DEFAULT_PROFILE_NAME: {"triggers": []}},
        }

    def _normalize_by_phase_profile(self, value: Any) -> dict[str, dict[str, list[dict[str, Any]]]]:
        if not isinstance(value, dict):
            return {_DEFAULT_PROFILE_NAME: {"triggers": []}}
        out: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for key, bucket in value.items():
            name = str(key).strip()
            if not name:
                continue
            triggers: list[dict[str, Any]] = []
            if isinstance(bucket, dict):
                raw_triggers = bucket.get("triggers")
                if isinstance(raw_triggers, list):
                    triggers = [t for t in raw_triggers if isinstance(t, dict)]
            out[name] = {"triggers": triggers}
        if not out:
            out[_DEFAULT_PROFILE_NAME] = {"triggers": []}
        return out

    def _normalize_document(self, raw: dict[str, Any]) -> dict[str, Any]:
        by_profile = self._normalize_by_phase_profile(raw.get("by_phase_profile"))
        active = str(raw.get("active_phase_profile") or "").strip()
        if not active or active not in by_profile:
            active = next(iter(by_profile))
        document: dict[str, Any] = {
            "active_phase_profile": active,
            "by_phase_profile": by_profile,
        }
        flow = raw.get("flow")
        if isinstance(flow, dict):
            document["flow"] = dict(flow)
        return document

    def _migrate_legacy_list(self, rules: list[Any]) -> dict[str, Any]:
        triggers = [row for row in rules if isinstance(row, dict)]
        return {
            "active_phase_profile": _DEFAULT_PROFILE_NAME,
            "by_phase_profile": {_DEFAULT_PROFILE_NAME: {"triggers": triggers}},
        }

    def _migrate_legacy_profiles(self, raw: dict[str, Any]) -> dict[str, Any]:
        by_profile: dict[str, dict[str, list[dict[str, Any]]]] = {}
        profiles = raw.get("profiles")
        if isinstance(profiles, list):
            for row in profiles:
                if not isinstance(row, dict):
                    continue
                name = str(row.get("name") or row.get("id") or "").strip()
                if not name:
                    continue
                triggers_raw = row.get("triggers")
                triggers = (
                    [t for t in triggers_raw if isinstance(t, dict)]
                    if isinstance(triggers_raw, list)
                    else []
                )
                by_profile[name] = {"triggers": triggers}
        if not by_profile:
            return self._migrate_legacy_list(
                raw.get("rules") if isinstance(raw.get("rules"), list) else []
            )
        active = str(raw.get("active_profile_id") or "").strip()
        active_name = ""
        if isinstance(profiles, list):
            for row in profiles:
                if not isinstance(row, dict):
                    continue
                if str(row.get("id") or "").strip() == active:
                    active_name = str(row.get("name") or active).strip()
                    break
        if not active_name or active_name not in by_profile:
            active_name = next(iter(by_profile))
        return {
            "active_phase_profile": active_name,
            "by_phase_profile": by_profile,
        }

    def _write(self, document: dict[str, Any]) -> None:
        payload = self._normalize_document(document)
        self.path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )