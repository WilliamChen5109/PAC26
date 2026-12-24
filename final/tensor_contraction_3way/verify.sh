#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
case "${1:-problem}" in
    problem) checker=./verify_problem; src=../baseline/tensor_contraction_3way/verify_result.cpp ;;
    submission) checker=./verify_result; src=verify_result.cpp ;;
    *) echo "Usage: bash verify.sh [problem|submission] [run_dir]" >&2; exit 2 ;;
esac
(( $# <= 2 )) || exit 2
run_dir="${2:-}"
if [[ -z "$run_dir" ]]; then
    [[ -s .last-run ]] || { echo "Specify a completed run directory" >&2; exit 2; }
    run_dir="$(<.last-run)"
fi
if [[ -f "$run_dir/data-root" ]]; then
    data_root="$(<"$run_dir/data-root")"
else
    data_root="$PWD/tensor_data"
fi
data_root="${PAC_DATA_DIR:-$data_root}"
if [[ ! -x "$checker" || "$src" -nt "$checker" ]]; then
    "${CXX:-c++}" -O2 "$src" -o "$checker"
fi
echo "Checker: $src, run: $run_dir"
status=0
for tc in 1 2; do
    ref="$data_root/result_tc${tc}_check.bin"
    out="$run_dir/result_tc${tc}.bin"
    for f in "$ref" "$out"; do
        [[ -f "$f" && $(stat -c %s "$f") == 512000000 ]] || { echo "Missing or incomplete file: $f" >&2; exit 2; }
    done
    if [[ $tc == 1 ]]; then dims=(4000 4000 4); else dims=(8000 4000 2); fi
    "$checker" "$ref" "$out" "${dims[@]}" || status=1
done
exit "$status"
