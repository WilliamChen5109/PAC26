#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
[[ -x ./tensor_contraction_3way_mpi ]] || bash ./build.sh
# Pass the paths explicitly even on sites that filter exported variables.
export HPCKIT_SET_VARS="${HPCKIT_SET_VARS:-${HPCKIT_ROOT:-$HOME/HPCKit/latest}/setvars.sh}"
export PAC_DATA_DIR="${PAC_DATA_DIR:-$PWD/tensor_data}"
export PAC_RANKFILE="${PAC_RANKFILE:-$PWD/rankfile_8x36.txt}"
printf -v command 'env HPCKIT_SET_VARS=%q PAC_DATA_DIR=%q PAC_RANKFILE=%q PAC_C1_B_SDMA=%q bash %q' \
    "$HPCKIT_SET_VARS" "$PAC_DATA_DIR" "$PAC_RANKFILE" "${PAC_C1_B_SDMA:-1}" "$PWD/run.sh"
dsub -q "${PAC_QUEUE:-q_pacopt}" -x job -rpn 8 \
    -o "$PWD/out_%J.log" -e "$PWD/err_%J.log" "$command"
