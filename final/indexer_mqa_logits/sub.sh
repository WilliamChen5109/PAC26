#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ -x ./main ]] || { echo 'Run bash make.sh bisheng first.' >&2; exit 2; }
mkdir -p log/out log/err
setup="${HPCKIT_SET_VARS:-${HPCKIT_ROOT:-$HOME/HPCKit/latest}/setvars.sh}"
printf -v command 'env HPCKIT_SET_VARS=%q NUM_THREADS=%q CPU_LIST=%q MEM_NODE=%q bash %q' \
    "$setup" "${NUM_THREADS:-38}" "${CPU_LIST:-0-37}" "${MEM_NODE:-16}" "$PWD/test.sh"
dsub -q "${PAC_QUEUE:-q_pacopt}" -o "$PWD/log/out/out_%J.log" -e "$PWD/log/err/err_%J.log" "$command"
