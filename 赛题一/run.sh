source /fs_real_a800/PAC2026/HPCKit/latest/setvars.sh
# test2：ld1d 喂数优化 — 建议开本地 HBM 放 A_packed/B_packed（B_panels 仍 DDR）
#   mpic++ -O3 -std=c++17 -fopenmp -march=armv9-a+sme+sme-f64f64 \
#     -DUSE_KUPL_MMA -DUSE_HBM -DHBM_OFFSET=16 test2.cpp \
#     -L"$KUPL_LIB" -lkupl -lnuma "$SME_RUNTIME" -o tensor_contraction
export UCX_TLS=sm,cma,self;
export OMPI_MCA_btl=vader,self;
export OMPI_MCA_btl_vader_single_copy_mechanism=cma;
mpirun -np 8 --rankfile rankfile_8x36.txt -x UCX_TLS -x OMPI_MCA_btl -x OMPI_MCA_btl_vader_single_copy_mechanism -x OMP_NUM_THREADS=36 -x OMP_PLACES=cores -x OMP_PROC_BIND=close ./tensor_contraction
