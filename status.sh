#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATCH=' -m backend'
found=0

for pid in $(pgrep -f "$MATCH" 2>/dev/null || true); do
  [[ -d "/proc/$pid" ]] || continue
  cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
  if [[ "$cwd" == "$ROOT" ]]; then
    ps -p "$pid" -o pid=,cmd= 2>/dev/null || true
    found=1
  fi
done

if [[ $found -eq 0 ]]; then
  echo "(not running)"
fi
