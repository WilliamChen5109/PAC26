#!/bin/bash
# HyperMPI 单节点：test4 / test3
#
# 正常（含正确性）:
#   DO_COMPILE=1 SRC=test4.cpp ./run_hmpi.sh
# 仅性能测试（编译期去掉全部验证）:
#   DO_COMPILE=1 PERF=1 SRC=test4.cpp ./run_hmpi.sh

set -euo pipefail
source /fs_real_a800/PAC2026/HPCKit/latest/setvars.sh

echo "mpirun: $(which mpirun)"
echo "mpic++: $(which mpic++)"
mpirun --version | head -n 3 || true

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

DEPTH="${DEPTH:-4}"
DEPTH1="${DEPTH1:-$DEPTH}"
DEPTH2="${DEPTH2:-$DEPTH}"
SB_CHUNK="${SB_CHUNK:-8}"
ALG="${ALG:-}"
BLOCKS="${BLOCKS:-0}"
K="${K:-3}"
BIN="${BIN:-./tensor_contraction}"
SRC="${SRC:-test4.cpp}"
DO_COMPILE="${DO_COMPILE:-0}"
OPT="${OPT:-O2}"
PERF="${PERF:-0}"

export UCX_TLS="${UCX_TLS:-sm,self}"
export OMPI_MCA_btl="${OMPI_MCA_btl:-vader,self}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-36}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"

if [[ -z "${SME_RUNTIME:-}" ]]; then
  RESOURCE_DIR="$(clang++ --print-resource-dir)"
  SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
fi

compile_one() {
  echo "==== compile -${OPT} SRC=${SRC} PERF=${PERF} SB_CHUNK=${SB_CHUNK} ===="
  local link_kupl=(-lkupl)
  if [[ -n "${KUPL_LIB:-}" ]]; then
    link_kupl=(-L"$KUPL_LIB" -lkupl)
  fi
  local extra_defs=()
  if [[ "${PERF}" == "1" ]]; then
    extra_defs+=(-DPERF=1)
  fi
  mpic++ -${OPT} -std=c++17 -fopenmp \
    -march=armv9-a+sme+sme-f64f64 \
    -DUSE_KUPL_MMA -DUSE_HBM -DHBM_OFFSET=16 \
    -DPREFETCH_DEPTH="${DEPTH}" \
    -DPREFETCH_DEPTH_CASE1="${DEPTH1}" -DPREFETCH_DEPTH_CASE2="${DEPTH2}" \
    -DSB_CHUNK="${SB_CHUNK}" \
    "${extra_defs[@]}" \
    "${SRC}" \
    "${link_kupl[@]}" -lnuma \
    "$SME_RUNTIME" \
    -o "${BIN}"
}

run_one() {
  local alg="${1:-}"
  local extra_x=()
  if [[ -n "$alg" ]]; then
    extra_x+=(-x "UCG_PLANC_UCX_BCAST_ATTR=I:${alg}")
    extra_x+=(-x "UCG_PLANC_UCX_IBCAST_ATTR=I:${alg}")
  fi
  if [[ "$alg" == "9" ]]; then
    extra_x+=(-x "UCG_PLANC_UCX_BCAST_ESBT_BLOCKS=${BLOCKS}")
  fi
  if [[ "$alg" == "4" ]]; then
    extra_x+=(-x "UCG_PLANC_UCX_BCAST_NA_KNTREE_INTRA_DEGREE=${K}")
  fi
  echo "==== run ALG=${alg:-default} UCX_TLS=$UCX_TLS (binary PERF baked at compile) ===="
  mpirun -np 8 --rankfile rankfile_8x36.txt \
    -x UCX_TLS \
    -x OMPI_MCA_btl \
    -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
    "${extra_x[@]}" \
    "${BIN}"
}

if [[ "$DO_COMPILE" == "1" ]]; then
  compile_one
elif [[ ! -x "$BIN" ]]; then
  echo "error: ${BIN} missing; run with DO_COMPILE=1" >&2
  exit 1
fi
run_one "$ALG"
