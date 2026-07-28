export UCX_TLS=posix,sdma,self
export OMP_NUM_THREADS=36
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export OMP_DYNAMIC=false
export OMP_WAIT_POLICY=active
export OMP_MAX_ACTIVE_LEVELS=1
unset OMPI_MCA_btl
mpirun -np 8 --rankfile rankfile_8x36.txt \
  -mca pml ucx \
  -mca coll_ucg_enable_coll barrier \
  -x UCX_TLS \
  -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
  -x OMP_DYNAMIC -x OMP_WAIT_POLICY -x OMP_MAX_ACTIVE_LEVELS \
  ./tensor_contraction