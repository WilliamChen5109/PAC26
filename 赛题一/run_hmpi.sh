#!/bin/bash
# HyperMPI (HPCKit hmpi) 单节点试跑 — test3 Bcast 模式 / UCG 算法扫描
# 文档: https://www.hikunpeng.com/document/detail/zh/kunpenghpcs/hpckit/devg/userg_huaweimpi_0020.html
#
# 用法:
#   DO_COMPILE=1 MODE=0 ./run_hmpi.sh     # panel Ibcast（默认）
#   DO_COMPILE=1 MODE=1 ./run_hmpi.sh     # 整块 B Ibcast → 本地 HBM
#   DO_COMPILE=1 MODE=2 ./run_hmpi.sh     # SHM + 每 panel 拷到本地 HBM
#   DO_COMPILE=1 MODE=0 CHUNKS=4 ./run_hmpi.sh
#   ALG=4 ./run_hmpi.sh                   # 只改 UCG 算法，不重编
#   ALG=9 BLOCKS=4 ./run_hmpi.sh
#   DO_COMPILE=1 SWEEP=1 ./run_hmpi.sh    # MODE×ALG 扫描

set -euo pipefail
source /fs_real_a800/PAC2026/HPCKit/latest/setvars.sh

echo "mpirun: $(which mpirun)"
echo "mpic++: $(which mpic++)"
mpirun --version | head -n 3 || true

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

MODE="${MODE:-0}"
CHUNKS="${CHUNKS:-1}"
TOUCH="${TOUCH:-1}"
DEPTH1="${DEPTH1:-4}"
DEPTH2="${DEPTH2:-16}"
ALG="${ALG:-}"
BLOCKS="${BLOCKS:-0}"
K="${K:-3}"
BIN="${BIN:-./tensor_contraction}"
SRC="${SRC:-test3.cpp}"
SWEEP="${SWEEP:-0}"
DO_COMPILE="${DO_COMPILE:-0}"

# ---------- 传输：共享内存 + CMA 单拷贝 ----------
export UCX_TLS="${UCX_TLS:-sm,cma,self}"
# 若 CMA 不可用: UCX_TLS=sm,xpmem,self
export OMPI_MCA_btl="${OMPI_MCA_btl:-vader,self}"
export OMPI_MCA_btl_vader_single_copy_mechanism="${OMPI_MCA_btl_vader_single_copy_mechanism:-cma}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-36}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"

# 按机器改 KUPL_LIB / SME_RUNTIME 后取消注释链接选项
# RESOURCE_DIR=$(clang++ --print-resource-dir)
# SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
# KUPL_LIB=.../kupl/bisheng/release/lib

compile_one() {
  local mode="$1" chunks="$2"
  echo "==== compile BCAST_MODE=${mode} BCAST_CHUNKS=${chunks} DEPTH1=${DEPTH1} DEPTH2=${DEPTH2} ===="
  mpic++ -O3 -std=c++17 -fopenmp -march=armv9-a+sme+sme-f64f64 \
    -DUSE_KUPL_MMA -DUSE_HBM -DHBM_OFFSET=16 \
    -DBCAST_MODE="${mode}" -DBCAST_CHUNKS="${chunks}" -DTOUCH_B_PANELS="${TOUCH}" \
    -DPREFETCH_DEPTH_CASE1="${DEPTH1}" -DPREFETCH_DEPTH_CASE2="${DEPTH2}" \
    "${SRC}" -lkupl -lnuma -o "${BIN}"
  # 若需要显式 SME runtime / KUPL 路径，改为:
  # ... "${SRC}" -L"$KUPL_LIB" -lkupl -lnuma "$SME_RUNTIME" -o "${BIN}"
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

  echo "==== run ALG=${alg:-default} (binary BCAST_MODE baked at compile) ===="
  mpirun -np 8 --rankfile rankfile_8x36.txt \
    -x UCX_TLS \
    -x OMPI_MCA_btl \
    -x OMPI_MCA_btl_vader_single_copy_mechanism \
    -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
    "${extra_x[@]}" \
    "${BIN}"
}

if [[ "$SWEEP" == "1" ]]; then
  for mode in 0 1 2; do
    compile_one "$mode" "$CHUNKS"
    for alg in "" 4 9; do
      run_one "$alg" || true
    done
  done
  compile_one 0 4
  run_one "${ALG}" || true
else
  if [[ "$DO_COMPILE" == "1" ]]; then
    compile_one "$MODE" "$CHUNKS"
  elif [[ ! -x "$BIN" ]]; then
    echo "error: ${BIN} missing; run with DO_COMPILE=1 MODE=${MODE}" >&2
    exit 1
  fi
  run_one "$ALG"
fi
