#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 <training-command> [args...]" >&2
  exit 2
fi

driver_command="$1"
shift

if [[ "${driver_command}" != */* ]]; then
  resolved_driver_command="$(command -v -- "${driver_command}" || true)"
else
  resolved_driver_command="${driver_command}"
fi

if [[ -z "${resolved_driver_command}" ]]; then
  echo "Could not resolve training command on the submit node: ${driver_command}" >&2
  exit 127
fi

if [[ ! -x "${resolved_driver_command}" ]]; then
  echo "Training command is not executable: ${resolved_driver_command}" >&2
  exit 127
fi

resolved_nodelist="${SLURM_JOB_NODELIST:-${SWMM_PILOT_SLURM_NODELIST:-}}"

if [[ -z "${resolved_nodelist}" ]]; then
  echo "SLURM_JOB_NODELIST or SWMM_PILOT_SLURM_NODELIST is required." >&2
  exit 2
fi

mapfile -t hostnames < <(scontrol show hostnames "${resolved_nodelist}")
if [[ ${#hostnames[@]} -eq 0 ]]; then
  echo "No Slurm hostnames resolved from nodelist=${resolved_nodelist}." >&2
  exit 2
fi

head_host="${SWMM_PILOT_RAY_HEAD_HOST:-${hostnames[0]}}"
head_port="${SWMM_PILOT_RAY_HEAD_PORT:-6379}"
dashboard_port="${SWMM_PILOT_RAY_DASHBOARD_PORT:-8265}"
startup_wait_s="${SWMM_PILOT_RAY_STARTUP_WAIT_S:-10}"

export SWMM_PILOT_RAY_HEAD_HOST="${head_host}"
export SWMM_PILOT_RAY_HEAD_PORT="${head_port}"
export SWMM_PILOT_RAY_DASHBOARD_PORT="${dashboard_port}"
export PYTHONUNBUFFERED=1

all_hosts_csv="$(IFS=,; echo "${hostnames[*]}")"
worker_step_pid=""
head_step_pid=""
driver_status=0

cleanup() {
  if [[ -n "${worker_step_pid}" ]]; then
    kill "${worker_step_pid}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${head_step_pid}" ]]; then
    kill "${head_step_pid}" >/dev/null 2>&1 || true
  fi
  srun --overlap \
    --nodes="${#hostnames[@]}" \
    --ntasks="${#hostnames[@]}" \
    --ntasks-per-node=1 \
    -w "${all_hosts_csv}" \
    ray stop --force >/dev/null 2>&1 || true
  if [[ -n "${worker_step_pid}" ]]; then
    wait "${worker_step_pid}" >/dev/null 2>&1 || true
  fi
  if [[ -n "${head_step_pid}" ]]; then
    wait "${head_step_pid}" >/dev/null 2>&1 || true
  fi
}

trap cleanup EXIT

echo "Resolved driver command: ${resolved_driver_command}" >&2
echo "Resolved Slurm nodelist: ${resolved_nodelist}" >&2
echo "Allocated Slurm hosts: ${all_hosts_csv}" >&2

srun --overlap \
  --nodes="${#hostnames[@]}" \
  --ntasks="${#hostnames[@]}" \
  --ntasks-per-node=1 \
  -w "${all_hosts_csv}" \
  bash -lc 'if [[ ! -x "$1" ]]; then echo "$(hostname): missing executable $1" >&2; exit 127; fi; echo "$(hostname): executable ok $1" >&2' \
  _ "${resolved_driver_command}"

if [[ -n "${SWMM_PILOT_SHARED_ROOT:-}" ]]; then
  echo "Checking shared root on all allocated nodes: ${SWMM_PILOT_SHARED_ROOT}" >&2
  srun --overlap \
    --nodes="${#hostnames[@]}" \
    --ntasks="${#hostnames[@]}" \
    --ntasks-per-node=1 \
    -w "${all_hosts_csv}" \
    bash -lc 'if [[ ! -d "$1" ]]; then echo "$(hostname): shared root missing $1" >&2; exit 2; fi; if [[ ! -w "$1" ]]; then echo "$(hostname): shared root not writable $1" >&2; exit 2; fi; echo "$(hostname): shared root ok $1" >&2' \
    _ "${SWMM_PILOT_SHARED_ROOT}"
fi

echo "Starting Ray head on ${head_host}:${head_port}" >&2
srun --overlap \
  --nodes=1 \
  --ntasks=1 \
  -w "${head_host}" \
  ray start \
    --head \
    --node-ip-address="${head_host}" \
    --port="${head_port}" \
    --dashboard-host=0.0.0.0 \
    --dashboard-port="${dashboard_port}" \
    --block &
head_step_pid="$!"

sleep "${startup_wait_s}"

if [[ ${#hostnames[@]} -gt 1 ]]; then
  worker_hosts=("${hostnames[@]:1}")
  worker_hosts_csv="$(IFS=,; echo "${worker_hosts[*]}")"
  echo "Starting Ray workers on ${worker_hosts_csv}" >&2
  srun --overlap \
    --nodes="${#worker_hosts[@]}" \
    --ntasks="${#worker_hosts[@]}" \
    --ntasks-per-node=1 \
    -w "${worker_hosts_csv}" \
    ray start \
      --address="${head_host}:${head_port}" \
      --block &
  worker_step_pid="$!"
  sleep "${startup_wait_s}"
fi

echo "Running training command on ${head_host}: ${resolved_driver_command} $*" >&2
set +e
srun --overlap --nodes=1 --ntasks=1 -w "${head_host}" "${resolved_driver_command}" "$@"
driver_status=$?
set -e

exit "${driver_status}"
