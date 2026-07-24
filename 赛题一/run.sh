#!/bin/bash
# Compile once, run 4 times, print mean time / GFlops for each test case.

set -euo pipefail

# kupl::parallel_for reads OMP_NUM_THREADS as concurrency.
export UCX_TLS="${UCX_TLS:-sm,self}"
export OMPI_MCA_btl="${OMPI_MCA_btl:-vader,self}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-36}"
export OMP_PLACES="${OMP_PLACES:-cores}"
export OMP_PROC_BIND="${OMP_PROC_BIND:-close}"

NRUNS="${NRUNS:-4}"
BIN="${BIN:-./tensor_contraction}"
SRC="${SRC:-test4.cpp}"
RANKFILE="${RANKFILE:-rankfile_8x36.txt}"

if [[ -z "${SME_RUNTIME:-}" ]]; then
  RESOURCE_DIR="$(clang++ --print-resource-dir)"
  SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
fi

mpic++ -O2 -std=c++17 -fopenmp \
  -march=armv9-a+sme+sme-f64f64 \
  -DUSE_KUPL_MMA -DUSE_HBM -DHBM_OFFSET=16 -DPREFETCH_DEPTH=4 -DSB_CHUNK=8 \
  "${SRC}" \
  -L"${KUPL_LIB}" -lkupl -lnuma \
  "${SME_RUNTIME}" \
  -o "${BIN}"

declare -a t1=() g1=() t2=() g2=()

for ((i = 1; i <= NRUNS; i++)); do
  echo "==== run ${i}/${NRUNS} ===="
  out="$(mpirun -np 8 --rankfile "${RANKFILE}" \
    -x UCX_TLS \
    -x OMPI_MCA_btl \
    -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
    "${BIN}" 2>&1)" || {
    echo "${out}"
    echo "error: run ${i} failed" >&2
    exit 1
  }
  echo "${out}"

  # rank 0 lines: "rank 0 time: <t> s ... GFlops: <g>" (case1 then case2)
  mapfile -t lines < <(echo "${out}" | grep -E '^rank 0 time:' || true)
  if [[ ${#lines[@]} -lt 2 ]]; then
    echo "error: expected 2 'rank 0 time' lines, got ${#lines[@]}" >&2
    exit 1
  fi

  t1+=("$(echo "${lines[0]}" | sed -E 's/.*time: ([0-9.eE+-]+) s.*/\1/')")
  g1+=("$(echo "${lines[0]}" | sed -E 's/.*GFlops: ([0-9.eE+-]+).*/\1/')")
  t2+=("$(echo "${lines[1]}" | sed -E 's/.*time: ([0-9.eE+-]+) s.*/\1/')")
  g2+=("$(echo "${lines[1]}" | sed -E 's/.*GFlops: ([0-9.eE+-]+).*/\1/')")
done

avg() {
  awk -v n="$NRUNS" 'BEGIN{s=0} {s+=$1} END{if(n>0) printf "%.6f", s/n; else print 0}' <<<"$(printf '%s\n' "$@")"
}

echo
echo "==== average over ${NRUNS} runs ===="
echo "Case1  time: $(avg "${t1[@]}") s    GFlops: $(avg "${g1[@]}")"
echo "Case2  time: $(avg "${t2[@]}") s    GFlops: $(avg "${g2[@]}")"
echo "Case1 runs time=[${t1[*]}]  GFlops=[${g1[*]}]"
echo "Case2 runs time=[${t2[*]}]  GFlops=[${g2[*]}]"
