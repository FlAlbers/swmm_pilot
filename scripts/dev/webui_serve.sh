#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
static_index="${repo_root}/src/swmm_pilot/webui_static/index.html"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -f "${static_index}" ]]; then
  echo "Built webui not found:" >&2
  echo "  ${static_index}" >&2
  echo "Run scripts/dev/webui_build.sh first." >&2
  exit 1
fi

if command -v python >/dev/null 2>&1; then
  python_bin="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
  python_bin="$(command -v python3)"
else
  echo "Could not find python or python3 on PATH." >&2
  exit 1
fi

cd "${repo_root}"
exec "${python_bin}" -m swmm_pilot.webui
