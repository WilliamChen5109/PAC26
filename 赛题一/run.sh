export UCX_TLS=sm,self
export OMPI_MCA_btl=vader,self
export OMP_NUM_THREADS=36
export OMP_PLACES=cores
export OMP_PROC_BIND=close

# CPU: rankfile → NUMA 8..15；内存优先绑到配对 HBM 24..31
# OOM 可把 --preferred 改成去掉（仅 CPU 绑核），或确认容量后再用 -m
mpirun -np 8 --rankfile rankfile_8x36.txt \
    -x UCX_TLS -x OMPI_MCA_btl \
    -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
    bash -c 'hbm=$(( ${OMPI_COMM_WORLD_LOCAL_RANK} + 24 ));
             exec numactl --preferred="$hbm" ./tensor_contraction'
