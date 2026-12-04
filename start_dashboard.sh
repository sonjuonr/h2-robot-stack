#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")" && pwd)
cd "$ROOT/h2_train"
if [[ ! -x .venv/bin/python ]]; then
  echo "Install dashboard dependencies first: cd h2_train && uv sync" >&2
  exit 1
fi
exec .venv/bin/python -u act_dashboard.py "$@"
