#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${repo_root}"
export PYTHONPATH="${repo_root}/src${PYTHONPATH:+:${PYTHONPATH}}"

if [[ ! -f "${repo_root}/frontend/package.json" ]]; then
  echo "Could not find frontend package.json:" >&2
  echo "  ${repo_root}/frontend/package.json" >&2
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
  echo "Could not find npm for frontend build." >&2
  echo "Install Node.js/npm in your active environment or set NPM_BIN explicitly." >&2
  exit 1
fi

export NPM_BIN="${npm_bin}"
exec "${python_bin}" -m scripts.web.build_webui_static
