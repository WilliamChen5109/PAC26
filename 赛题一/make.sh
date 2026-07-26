#!/usr/bin/env bash
set -euo pipefail

# test7.cpp build modes:
#   default:            SHM attach + TC_PROFILE
#   SHM_ATTACH=0:       MPI_Ibcast comparison
#   PROFILE=0:          disable profiling for the scored run
# Examples:
#   bash make.sh
#   SHM_ATTACH=0 bash make.sh
#   PROFILE=0 bash make.sh

source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh

SHM_ATTACH="${SHM_ATTACH:-1}"
PROFILE="${PROFILE:-1}"
OUTPUT="${OUTPUT:-tensor_contraction}"
MPICXX="${MPICXX:-mpic++}"

if [[ "$SHM_ATTACH" != "0" && "$SHM_ATTACH" != "1" ]]; then
    echo "SHM_ATTACH must be 0 or 1" >&2
    exit 2
fi
if [[ "$PROFILE" != "0" && "$PROFILE" != "1" ]]; then
    echo "PROFILE must be 0 or 1" >&2
    exit 2
fi
if [[ ! -f test7.cpp ]]; then
    echo "test7.cpp not found; run this script from its directory" >&2
    exit 2
fi

RESOURCE_DIR="$(clang++ --print-resource-dir)"
SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
KUPL_LIB="/fs_real_a800/PAC2026/HPCKit26/HPCKit/26.1.RC1/kupl/bisheng/release/lib"

echo "Building test7.cpp: SHM_ATTACH=$SHM_ATTACH PROFILE=$PROFILE OUTPUT=$OUTPUT"

"$MPICXX" -O3 -std=c++17 -fopenmp \
    -mcpu=hip11 -foptimize-loops \
    -DUSE_KUPL_MMA \
    -DUSE_HBM -DHBM_OFFSET=16 \
    -DUSE_KUPL_SHM_ATTACH="$SHM_ATTACH" \
    -DTC_PROFILE="$PROFILE" \
    -DPREFETCH_DEPTH=4 \
    -DCASE1_PREFETCH_DEPTH=4 \
    -DCASE2_PREFETCH_DEPTH=4 \
    -DMMA_PROGRESS_BATCH_TILES=64 \
    -DRECV_BUFFER_HBM=0 \
    -DCASE2_PANEL_ORDER=1 \
    -DSB_CHUNK=8 \
    test7.cpp \
    -L"$KUPL_LIB" -lkupl -lnuma \
    "$SME_RUNTIME" \
    -o "$OUTPUT"

echo "Built $OUTPUT"
