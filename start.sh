#!/usr/bin/env bash
# Open Source AI Platform — shared camera hub + 4-tab UI
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Sibling task_planner is optional. This Thor image ships a bundled web/ runtime.
TASK_PLANNER_CANDIDATE="${TASK_PLANNER_DIR:-}"
if [[ -z "$TASK_PLANNER_CANDIDATE" && -d "$SCRIPT_DIR/../g2-controller/task_planner/web" ]]; then
  TASK_PLANNER_CANDIDATE="$(cd "$SCRIPT_DIR/../g2-controller/task_planner" && pwd)"
fi
# Layout on this robot: opensource-ai-platform next to task_planner (not under g2-controller).
if [[ -z "$TASK_PLANNER_CANDIDATE" && -d "$SCRIPT_DIR/../task_planner/web" ]]; then
  TASK_PLANNER_CANDIDATE="$(cd "$SCRIPT_DIR/../task_planner" && pwd)"
fi
if [[ -n "$TASK_PLANNER_CANDIDATE" && -d "$TASK_PLANNER_CANDIDATE/web" ]]; then
  TASK_PLANNER_DIR="$TASK_PLANNER_CANDIDATE"
else
  echo "task_planner web not found; using bundled runtime at $SCRIPT_DIR/web" >&2
  TASK_PLANNER_DIR="$SCRIPT_DIR"
fi

cd "$SCRIPT_DIR"

export OAP_CONFIG="${OAP_CONFIG:-$SCRIPT_DIR/config.yaml}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

# ROS / GDK. No-op when those files are absent (Mac dev).
if [[ -z "${OAP_SKIP_ROS_SETUP:-}" ]]; then
  set +u
  APP_DIR="${AGIBOT_APP_DIR:-/home/agi/app}"
  if [[ -f /opt/ros/kilted/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/kilted/setup.bash
  elif [[ -f /opt/ros/humble/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/humble/setup.bash
  fi
  if [[ -f "$APP_DIR/share/genie_msgs/local_setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "$APP_DIR/share/genie_msgs/local_setup.bash"
  fi
  ENV_SH="${TASK_PLANNER_ENV_SH:-$APP_DIR/gdk/scripts/env.sh}"
  if [[ -f "$ENV_SH" ]]; then
    # shellcheck disable=SC1090
    source "$ENV_SH" "$APP_DIR"
  elif [[ -f "$APP_DIR/env.sh" ]]; then
    # shellcheck disable=SC1090
    source "$APP_DIR/env.sh" "$APP_DIR"
  fi
  set -u
fi

# gdk/scripts/env.sh overwrites SCRIPT_DIR while it is sourced.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PYTHON="${OAP_PYTHON:-}"
# Prefer the Thor platform venv when present; otherwise system python3
# (same as task_planner/start_web.sh). Do not pick task_planner/.venv —
# it lacks robot system packages such as cv2.
if [[ -z "$PYTHON" && -x "$SCRIPT_DIR/.venv-thor/bin/python" ]]; then
  PYTHON="$SCRIPT_DIR/.venv-thor/bin/python"
fi
if [[ -z "$PYTHON" ]]; then
  for candidate in python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
      PYTHON="$candidate"
      break
    fi
  done
fi
if [[ -z "$PYTHON" ]]; then
  echo "python3 not found" >&2
  exit 1
fi

if [[ "$PYTHON" == "$SCRIPT_DIR/.venv-thor/bin/python" ]]; then
  export OAP_USE_VENV_DEPS=1
fi

resolve_pydeps_dir() {
  if [[ -n "${OPENVLA_PYDEPS:-}" ]] && [[ -d "$OPENVLA_PYDEPS/torch" ]]; then
    echo "$OPENVLA_PYDEPS"
    return
  fi
  if [[ -f "$TASK_PLANNER_DIR/.openvla_pydeps_path" ]]; then
    local saved
    saved="$(tr -d '\n' < "$TASK_PLANNER_DIR/.openvla_pydeps_path")"
    if [[ -d "$saved/torch" ]]; then
      echo "$saved"
      return
    fi
  fi
  if [[ -d "$TASK_PLANNER_DIR/pydeps/torch" ]]; then
    echo "$TASK_PLANNER_DIR/pydeps"
    return
  fi
  if [[ -d /data/agi/openvla_pydeps/torch ]]; then
    echo /data/agi/openvla_pydeps
    return
  fi
  echo "$TASK_PLANNER_DIR/pydeps"
}

if [[ "$(uname -s)" == "Darwin" ]]; then
  export OAP_USE_VENV_DEPS="${OAP_USE_VENV_DEPS:-1}"
fi

export PYTHONPATH="$SCRIPT_DIR${PYTHONPATH:+:$PYTHONPATH}"
if [[ "$TASK_PLANNER_DIR" != "$SCRIPT_DIR" ]]; then
  export PYTHONPATH="$TASK_PLANNER_DIR${PYTHONPATH:+:$PYTHONPATH}"
fi

if [[ "${OAP_USE_VENV_DEPS:-}" != "1" ]]; then
  PYDEPS_DIR="$(resolve_pydeps_dir)"
  export OPENVLA_PYDEPS="$PYDEPS_DIR"
  if [[ -d "$PYDEPS_DIR" ]]; then
    export PYTHONPATH="$PYDEPS_DIR${PYTHONPATH:+:$PYTHONPATH}"
  fi
  G2_PYDEPS="/home/agi/app/openvla-script/g2_bridge/server/pydeps"
  if [[ -d "$G2_PYDEPS" ]]; then
    export PYTHONPATH="$G2_PYDEPS${PYTHONPATH:+:$PYTHONPATH}"
  fi
  if [[ -d "$PYDEPS_DIR/nvpl/lib" ]]; then
    export LD_LIBRARY_PATH="$PYDEPS_DIR/nvpl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  if [[ -d "$TASK_PLANNER_DIR/pydeps/nvpl/lib" ]] \
    && [[ "$PYDEPS_DIR" != "$TASK_PLANNER_DIR/pydeps" ]]; then
    export LD_LIBRARY_PATH="$TASK_PLANNER_DIR/pydeps/nvpl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  fi
  export OPENVLA_DEVICE="${OPENVLA_DEVICE:-cuda}"
fi

# CUDA libs for the Thor venv (cu130 wheels need libcudss on LD_LIBRARY_PATH).
if [[ "$(uname -s)" == "Linux" ]]; then
  for lib_dir in \
    "$SCRIPT_DIR/.cuda-libs" \
    /usr/lib/aarch64-linux-gnu/libcudss/13 \
    /usr/local/cuda-13.0/targets/sbsa-linux/lib \
    /usr/local/cuda/lib64
  do
    if [[ -d "$lib_dir" ]]; then
      export LD_LIBRARY_PATH="$lib_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    fi
  done
fi

export OAP_HOST="${OAP_HOST:-0.0.0.0}"
export OAP_PORT="${OAP_PORT:-8095}"
export TASK_PLANNER_PORT="$OAP_PORT"
export TASK_PLANNER_HOST="$OAP_HOST"
# YOLO_ENABLED / OPENVLA_ENABLED: config.yaml (apply_config_file). Shell default would block false.

OAP_VERSION="$("$PYTHON" -c "import sys; sys.path.insert(0, '$SCRIPT_DIR'); from backend import __version__; print(__version__)" 2>/dev/null || echo "?")"

echo "listen  : http://$OAP_HOST:$OAP_PORT"
echo "runtime : $TASK_PLANNER_DIR"
echo "python  : $PYTHON ($("$PYTHON" -V 2>&1))"
echo "platform: $OAP_VERSION"

exec "$PYTHON" -m backend "$@"
