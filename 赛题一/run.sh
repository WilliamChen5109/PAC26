#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source "${HPCKIT_SET_VARS:-/fs_real_a800/PAC2026/HPCKit/latest/setvars.sh}"
export UCX_TLS=sm,self;
export OMPI_MCA_btl=vader,self;
mpirun -np 8 --rankfile "${PAC_RANKFILE:-rankfile_8x36.txt}" -x UCX_TLS -x OMPI_MCA_btl -x OMP_NUM_THREADS=36 -x OMP_PLACES=cores -x OMP_PROC_BIND=close ./tensor_contraction
