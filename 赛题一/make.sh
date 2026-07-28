source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh
RESOURCE_DIR=$(clang++ --print-resource-dir)
SME_RUNTIME="$RESOURCE_DIR/lib/aarch64-unknown-linux-gnu/libclang_rt.builtins.a"
KUPL_LIB="/fs_real_a800/PAC2026/HPCKit26/HPCKit/26.1.RC1/kupl/bisheng/release/lib"

mpic++ -O2 -std=c++17 -fopenmp \
  -march=armv9-a+sme+sme-f64f64 \
  -DUSE_KUPL_MMA  -DUSE_HBM -DHBM_OFFSET=16 -lnuma \
  test11.cpp \
  -L"$KUPL_LIB" -lkupl \
  "$SME_RUNTIME" \
  -o tensor_contraction