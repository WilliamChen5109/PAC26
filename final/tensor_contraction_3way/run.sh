#!/usr/bin/env bash
# Run only within an allocated eight-rank job on the Kunpeng node.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
source ./env.sh
export UCX_TLS="${UCX_TLS:-posix,sdma,self}"
export OMPI_MCA_btl=vader,self
export OMPI_MCA_io=romio321
export UCX_WARN_UNUSED_ENV_VARS=n
export OMP_NUM_THREADS=36 OMP_PLACES=cores OMP_PROC_BIND=close
export PAC_C1_B_SDMA="${PAC_C1_B_SDMA:-1}"
export PAC_C2_TREE="${PAC_C2_TREE:-1}"
export PAC_C2_SCATTER="${PAC_C2_SCATTER:-1}"

data_root="$(cd -- "${PAC_DATA_DIR:-tensor_data}" && pwd -P)"
rankfile="${PAC_RANKFILE:-$PWD/rankfile_8x36.txt}"
[[ -r "$rankfile" ]] || { echo "Missing rankfile: $rankfile" >&2; exit 2; }
files=({A,B,C}_tc{1,2}.bin)
for f in "${files[@]}"; do
    [[ -r "$data_root/$f" ]] || { echo "Missing input: $data_root/$f" >&2; exit 2; }
done
mkdir -p runs
run_dir="$(mktemp -d "$PWD/runs/run.XXXXXXXX")"
for f in "${files[@]}"; do
    ln -s -- "$data_root/$f" "$run_dir/$f"
done
printf '%s\n' "$data_root" > "$run_dir/data-root"
echo "RUN_DIR=$run_dir"
mpirun -np 8 --rankfile "$rankfile" \
    -x UCX_TLS -x OMPI_MCA_btl -x OMPI_MCA_io \
    -x OMP_NUM_THREADS -x OMP_PLACES -x OMP_PROC_BIND \
    -x PAC_C1_B_SDMA -x PAC_C2_TREE -x PAC_C2_SCATTER \
    ./tensor_contraction_3way_mpi "$run_dir"
for f in result_tc{1,2}.bin; do
    [[ $(stat -c %s "$run_dir/$f") == 512000000 ]] || { echo "Invalid output: $f" >&2; exit 1; }
done
printf '%s\n' "$run_dir" > "$run_dir/last"
mv -- "$run_dir/last" .last-run
echo "RUN_DONE=$run_dir"
