#!/usr/bin/env bash

set -e -o pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if [[ -n ${HPCKIT_SET_VARS:-} ]]; then
    set +e
    source "$HPCKIT_SET_VARS"
    rc=$?
    set -e
    (( rc == 0 )) || exit "$rc"
fi
set -u

# CPU NUMA node 0 contains 38 physical cores (0-37).  Memory node 16 is the
# paired 4 GiB high-bandwidth node shown by the cluster topology.
NUM_THREADS=${NUM_THREADS:-38}
CPU_LIST=${CPU_LIST:-0-37}
MEM_NODE=${MEM_NODE:-16}

export OMP_NUM_THREADS="$NUM_THREADS"
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=false
export OMP_WAIT_POLICY=ACTIVE

printf 'NUM_THREADS=%s CPU_LIST=%s MEM_NODE=%s\n' \
    "$NUM_THREADS" "$CPU_LIST" "$MEM_NODE"

exec taskset -c "$CPU_LIST" \
    numactl --membind="$MEM_NODE" \
    ./main
