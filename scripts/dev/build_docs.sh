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

rm -rf docs/_build/html

"${python_bin}" -m sphinx -W --keep-going -b html docs docs/_build/html

echo
echo "Docs build complete. Open docs/_build/html/index.html"
