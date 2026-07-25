#!/bin/bash
# 编译 test8：test5 底座 + test7 early post / 可选 HotBuf
# §7.2：-mcpu=hip11 -foptimize-loops；§7.4：-DUSE_KUPL_MMA -lkupl
# 默认：SHM + numa HBM；可选再加 -DUSE_KUPL_HBW 用 kupl_hbw HotBuf

source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh
RESOURCE_DIR=$(clang++ --print-resource-dir)
SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
KUPL_LIB="/fs_real_a800/PAC2026/HPCKit26/HPCKit/26.1.RC1/kupl/bisheng/release/lib"

mpic++ -O3 -std=c++17 -fopenmp \
    -mcpu=hip11 -foptimize-loops \
    -DUSE_KUPL_MMA -DUSE_HBM -DHBM_OFFSET=16 -DPREFETCH_DEPTH=4 \
    -DCASE2_PANEL_ORDER=1 -DSB_CHUNK=8 \
    test8.cpp \
    -L"$KUPL_LIB" -lkupl -lnuma \
    "$SME_RUNTIME" \
    -o tensor_contraction
