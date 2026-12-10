#!/usr/bin/env bash
# Render manuscript figures using the workspace interpreter and headless defaults.
set -euo pipefail
workspace_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export MPLBACKEND="${MPLBACKEND:-Agg}"
export PYTHONPATH="$workspace_dir/python_scripts${PYTHONPATH:+:$PYTHONPATH}"
cd "$workspace_dir"
exec "$workspace_dir/workspace_venv/bin/python" -m rheology_figures "$@"
