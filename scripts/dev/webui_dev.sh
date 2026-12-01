#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
frontend_root="${repo_root}/frontend"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"
export VITE_SWMM_PILOT_DEV_PROXY_TARGET="${VITE_SWMM_PILOT_DEV_PROXY_TARGET:-http://127.0.0.1:8000}"

if [[ ! -f "${frontend_root}/package.json" ]]; then
  echo "Could not find frontend package.json:" >&2
  echo "  ${frontend_root}/package.json" >&2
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

find_npm() {
  if [[ -n "${NPM_BIN:-}" && -x "${NPM_BIN}" ]]; then
    printf '%s\n' "${NPM_BIN}"
    return 0
  fi
  if command -v npm >/dev/null 2>&1; then
    command -v npm
    return 0
  fi
  python_dir="$("${python_bin}" - <<'PY'
import sys
from pathlib import Path
print(Path(sys.executable).resolve().parent)
PY
)"
  for candidate in \
    "${python_dir}/npm" \
    "${python_dir}/../bin/npm" \
    "${python_dir}/../Scripts/npm.cmd"
  do
    if [[ -x "${candidate}" ]]; then
      printf '%s\n' "${candidate}"
      return 0
    fi
  done
  return 1
}

if ! npm_bin="$(find_npm)"; then
  echo "Could not find npm for frontend development." >&2
  echo "Checked PATH and common locations near the active Python environment." >&2
  echo "Install Node.js/npm in your active environment or set NPM_BIN explicitly." >&2
  echo "Examples:" >&2
  echo "  conda install -c conda-forge nodejs" >&2
  echo "  export NPM_BIN=/path/to/npm" >&2
  exit 1
fi

cleanup() {
  if [[ -n "${api_pid:-}" ]]; then
    kill "${api_pid}" >/dev/null 2>&1 || true
    wait "${api_pid}" >/dev/null 2>&1 || true
  fi
}

trap cleanup EXIT

(
  cd "${repo_root}"
  "${python_bin}" -m swmm_pilot.webapi
) &
api_pid=$!

cd "${frontend_root}"
echo "Backend API: ${VITE_SWMM_PILOT_DEV_PROXY_TARGET}"
echo "Frontend dev UI: http://127.0.0.1:5173"
exec "${npm_bin}" run dev
