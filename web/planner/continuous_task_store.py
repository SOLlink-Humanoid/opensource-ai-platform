"""Persist 연속 Task profiles (waist · LeRobot steps)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ContinuousTaskStore:
    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def ensure_file(self) -> None:
        if self.path.is_file():
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write({"active_profile_id": "", "profiles": []})

    def read(self) -> dict[str, Any]:
        self.ensure_file()
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return {"active_profile_id": "", "profiles": []}
        profiles = raw.get("profiles")
        if not isinstance(profiles, list):
            profiles = []
        return {
            "active_profile_id": str(raw.get("active_profile_id") or ""),
            "profiles": [p for p in profiles if isinstance(p, dict)],
        }

    def replace(self, document: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._write(document)

    def _write(self, document: dict[str, Any]) -> None:
        self.path.write_text(
            json.dumps(document, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )