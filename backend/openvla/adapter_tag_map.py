"""Per-adapter YOLO tag labels (OpenVLA 추론 설정 — adapter tags)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

_MAX_TAGS = 5
_ADAPTER_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def _mappings_path() -> Path:
    from ..platform.model_config_dir import openvla_adapter_tag_mappings_file

    return openvla_adapter_tag_mappings_file(create_dir=True)


def _adapter_token(adapter: str) -> str:
    token = str(adapter or "").strip()
    if not token or token in {".", ".."} or "/" in token or "\\" in token:
        raise ValueError("잘못된 어댑터 id입니다")
    if not _ADAPTER_RE.match(token):
        raise ValueError("잘못된 어댑터 id입니다")
    return token


def _normalize_tags(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
        if len(out) >= _MAX_TAGS:
            break
    return out


def _read_store() -> dict[str, list[str]]:
    path = _mappings_path()
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    raw = data.get("tags_by_adapter") if isinstance(data, dict) else None
    if not isinstance(raw, dict):
        return {}
    store: dict[str, list[str]] = {}
    for key, value in raw.items():
        try:
            adapter = _adapter_token(str(key))
        except ValueError:
            continue
        tags = _normalize_tags(value)
        if tags:
            store[adapter] = tags
    return store


def tags_by_adapter() -> dict[str, list[str]]:
    return _read_store()


def set_adapter_tags(adapter: str, tags: list[str]) -> dict[str, list[str]]:
    token = _adapter_token(adapter)
    normalized = _normalize_tags(tags)
    current = _read_store()
    if normalized:
        current[token] = normalized
    else:
        current.pop(token, None)
    path = _mappings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"tags_by_adapter": current}
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    return current


def max_tags() -> int:
    return _MAX_TAGS