#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT/h2_train"
if command -v uv >/dev/null; then
  uv sync --frozen --inexact --quiet
elif [[ ! -x .venv/bin/python ]]; then
  echo "Install uv, then rerun ./start_dashboard.sh to set up Python 3.12." >&2
  exit 1
fi
exec .venv/bin/python -u act_dashboard.py "$@"
