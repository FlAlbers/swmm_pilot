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

mode="${1:-all}"

case "${mode}" in
  unit)
    exec "${python_bin}" -m pytest tests/unit -v
    ;;
  integration)
    exec "${python_bin}" -m pytest tests/integration -v -s
    ;;
  all)
    exec "${python_bin}" -m pytest tests -v
    ;;
  verbose)
    exec "${python_bin}" -m pytest tests -vv -s
    ;;
  *)
    exec "${python_bin}" -m pytest "$@"
    ;;
esac
