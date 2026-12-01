#!/usr/bin/env bash

set -euo pipefail

RAY_TMP_DIR="${RAY_TMP_DIR:-/tmp/ray}"

if [[ ! -d "${RAY_TMP_DIR}" ]]; then
    echo "Ray temp directory does not exist: ${RAY_TMP_DIR}"
    exit 0
fi

if ps -eo pid=,cmd= | grep -E '[r]aylet|[g]cs_server|[d]ashboard|[m]onitor\.py|[r]ay start' >/dev/null; then
    echo "Active Ray processes detected. Refusing to delete ${RAY_TMP_DIR}."
    ps -eo pid=,cmd= | grep -E '[r]aylet|[g]cs_server|[d]ashboard|[m]onitor\.py|[r]ay start'
    exit 1
fi

echo "Removing stale Ray sessions from ${RAY_TMP_DIR}"
find "${RAY_TMP_DIR}" -maxdepth 1 -mindepth 1 -type d -name 'session_*' -print -exec rm -rf {} +

if [[ -L "${RAY_TMP_DIR}/session_latest" || -f "${RAY_TMP_DIR}/session_latest" ]]; then
    rm -f "${RAY_TMP_DIR}/session_latest"
fi

echo "Cleanup finished."
ls -la "${RAY_TMP_DIR}"
