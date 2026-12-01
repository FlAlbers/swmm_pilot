#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

if command -v python >/dev/null 2>&1; then
  python_bin="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
  python_bin="$(command -v python3)"
else
  echo "Could not find python or python3 on PATH." >&2
  exit 1
fi

shared_root="${SWMM_PILOT_SHARED_ROOT:-${repo_root}}"
tracking_dir="${shared_root}/tracking"
mkdir -p "${tracking_dir}"

exec "${python_bin}" -m mlflow ui \
  --backend-store-uri "sqlite:///${tracking_dir}/mlflow.db" \
  --host 127.0.0.1 \
  --port 5000
