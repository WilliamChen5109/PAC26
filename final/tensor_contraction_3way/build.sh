#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh

kupl="${KUPL_ROOT:-$HPCKIT_ROOT/kupl/bisheng/release}"
lib="${KUPL_LIB:-$kupl/lib}"
include="${KUPL_INCLUDE:-$kupl/include}"
runtime="${PAC_CLANG_RUNTIME:-$(clang++ --print-resource-dir)/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a}"
extra=()
if [[ -n ${SDMA_ROOT:-} ]]; then
    extra+=("-I$SDMA_ROOT/include" "-L$SDMA_ROOT/lib" "-Wl,-rpath,$SDMA_ROOT/lib")
fi
[[ ! -f "$runtime" ]] || extra+=("$runtime")
mpic++ -O3 -std=c++17 -fopenmp -pthread \
    -march=armv9-a+sme+sve2+sme-fa64 \
    -DUSE_HBM -DHBM_OFFSET=16 -DUSE_KUPL_MMA \
    -I"$include" tensor_contraction_3way_mpi.cpp \
    -L"$lib" -Wl,-rpath,"$lib" "${extra[@]}" -lkupl -lsdma_dk \
    -o tensor_contraction_3way_mpi
clang++ -O2 verify_result.cpp -o verify_result
clang++ -O2 ../baseline/tensor_contraction_3way/verify_result.cpp -o verify_problem
