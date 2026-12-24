#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=32
export OMP_DYNAMIC=false

readonly HPCKIT_ROOT="${HPCKIT_ROOT:-/fs_real_a800/PAC2026/HPCKit26/HPCKit/26.1.RC1}"
readonly KUPL_LIB="${KUPL_LIB:-${HPCKIT_ROOT}/kupl/bisheng/release/lib}"
readonly BIN="${BIN:-./main_kupl}"
readonly CPU_RANGE="${CPU_RANGE:-0-31}"
readonly CPU_NODE="${CPU_NODE:-0}"
readonly MEM_NODE="${MEM_NODE:-0}"

case "${BIN}" in
  *kupl*)
    unset OMP_PROC_BIND
    unset OMP_PLACES
    export KUPL_EXECUTOR_BACKEND="${KUPL_EXECUTOR_BACKEND:-pthread}"
    export KUPL_EXECUTOR_COUNT=32
    export KUPL_KERNEL_CONCURRENCY=32
    export LD_LIBRARY_PATH="${KUPL_LIB}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
    ;;
  *)
    export OMP_PROC_BIND=close
    export OMP_PLACES=cores
    ;;
esac

exec numactl --membind="${MEM_NODE}" \
  --cpunodebind="${CPU_NODE}" \
  taskset -c "${CPU_RANGE}" "${BIN}" "$@"
