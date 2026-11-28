#!/usr/bin/env bash
# Open Source AI Platform 중지 (이 프로젝트 cwd 의 python -m backend 만)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MATCH=' -m backend'

_pids_for_root() {
  local pid cwd
  for pid in $(pgrep -f "$MATCH" 2>/dev/null || true); do
    [[ -d "/proc/$pid" ]] || continue
    cwd="$(readlink -f "/proc/$pid/cwd" 2>/dev/null || true)"
    if [[ "$cwd" == "$ROOT" ]]; then
      echo "$pid"
    fi
  done
}

mapfile -t PIDS < <(_pids_for_root)

if [[ ${#PIDS[@]} -eq 0 ]]; then
  echo "(not running)"
  exit 0
fi

for pid in "${PIDS[@]}"; do
  kill "$pid" 2>/dev/null || true
done
sleep 0.5

mapfile -t REMAINING < <(_pids_for_root)
if [[ ${#REMAINING[@]} -gt 0 ]]; then
  for pid in "${REMAINING[@]}"; do
    kill -9 "$pid" 2>/dev/null || true
  done
fi

echo "stopped"
