#!/usr/bin/env bash
set -euo pipefail

# Build test14: test13 plus a compact next_n=1 private Q workspace.
readonly HPCKIT_ROOT="${HPCKIT_ROOT:-/fs_real_a800/PAC2026/HPCKit26/HPCKit/26.1.RC1}"
readonly KUPL_INCLUDE="${KUPL_INCLUDE:-${HPCKIT_ROOT}/kupl/bisheng/release/include}"
readonly KUPL_LIB="${KUPL_LIB:-${HPCKIT_ROOT}/kupl/bisheng/release/lib}"
readonly OUTPUT_OMP="${OUTPUT_OMP:-main_omp}"
readonly OUTPUT_KUPL="${OUTPUT_KUPL:-main_kupl}"
readonly BUILD_BACKEND="${BUILD_BACKEND:-kupl}"

case "${BUILD_BACKEND}" in
  both|omp|kupl) ;;
  *)
    echo "ERROR: BUILD_BACKEND must be 'both', 'omp', or 'kupl'" >&2
    exit 1
    ;;
esac

if [[ "${BUILD_BACKEND}" == "both" || "${BUILD_BACKEND}" == "kupl" ]]; then
  test -f "${KUPL_INCLUDE}/kupl.h"
  test -e "${KUPL_LIB}/libkupl.so"
  readelf -Ws "${KUPL_LIB}/libkupl.so" | awk '
    $8 == "kupl_parallel_for" { parallel_for = 1 }
    END { exit !parallel_for }
  '
fi

common_flags=(
  -O3 -stdlib=libc++
  -march=armv9-a+sme+bf16+sve2
  -fopenmp -rtlib=compiler-rt -unwindlib=libunwind
)

declare -a built_outputs=()

if [[ "${BUILD_BACKEND}" == "both" || "${BUILD_BACKEND}" == "omp" ]]; then
  clang++ "${common_flags[@]}" "$@" \
    main.cpp -lnuma -o "${OUTPUT_OMP}"
  built_outputs+=("${OUTPUT_OMP}")
fi

if [[ "${BUILD_BACKEND}" == "both" || "${BUILD_BACKEND}" == "kupl" ]]; then
  clang++ "${common_flags[@]}" \
    -DINDEXER_KUPL \
    -I"${KUPL_INCLUDE}" "$@" \
    main.cpp -L"${KUPL_LIB}" -Wl,--disable-new-dtags \
    -Wl,-rpath,"${KUPL_LIB}" -lkupl -lnuma -o "${OUTPUT_KUPL}"
  built_outputs+=("${OUTPUT_KUPL}")
fi

clang++ --version | head -2
sha256sum indexer_mqa_logits.h "${built_outputs[@]}"

if [[ "${BUILD_BACKEND}" == "both" || "${BUILD_BACKEND}" == "kupl" ]]; then
  readelf -d "${OUTPUT_KUPL}" | grep -E 'RPATH|RUNPATH|NEEDED'
  ldd "${OUTPUT_KUPL}" | grep -E 'kupl|not found'
  readelf -Ws "${OUTPUT_KUPL}" | grep -E 'kupl_parallel_for' | sort -u

  resolved_kupl="$({ ldd "${OUTPUT_KUPL}" || true; } | awk '
    $1 ~ /^libkupl\.so/ { print $3; exit }
  ')"
  case "${resolved_kupl}" in
    "${KUPL_LIB}"/libkupl.so*) ;;
    *)
      echo "ERROR: wrong libkupl resolved: ${resolved_kupl:-<not found>}" >&2
      echo "EXPECTED: ${KUPL_LIB}/libkupl.so" >&2
      exit 1
      ;;
  esac
fi
