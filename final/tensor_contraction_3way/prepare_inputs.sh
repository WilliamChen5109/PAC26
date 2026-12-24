#!/usr/bin/env bash
# Use one MPI process and a serial PRNG, as in the original data files.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
dest="${PAC_DATA_DIR:-$PWD/tensor_data}"
mkdir -p -- "$dest"
dest="$(cd -- "$dest" && pwd -P)"
for name in {A,B,C}_tc{1,2}.bin; do
    if [[ -e "$dest/$name" || -L "$dest/$name" ]]; then
        echo "Input already exists: $dest/$name. Use an empty directory." >&2
        exit 2
    fi
done
work="$(mktemp -d "$dest/.prepare.XXXXXXXX")"
trap 'rm -rf -- "$work"' EXIT
mkdir "$work/tensor_data"
"${MPICXX:-mpic++}" -std=c++17 -O2 generate_tensor_data.cpp -o "$work/generate"
manifest="$PWD/tensor_data.sha256"
(
    cd -- "$work"
    OMP_NUM_THREADS=1 ./generate 1
    cd tensor_data
    for name in {A,B,C}_tc{1,2}; do
        mv -- "${name}_1.bin" "$name.bin"
    done
    awk '$2 ~ /^[ABC]_tc[12]\.bin$/ {print}' "$manifest" | sha256sum -c -
)
for name in {A,B,C}_tc{1,2}.bin; do
    ln -- "$work/tensor_data/$name" "$dest/$name"
done
echo "Six verified inputs in $dest. Reference results are supplied separately by the contest."
