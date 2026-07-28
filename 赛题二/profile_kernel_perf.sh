#!/usr/bin/env bash
set -euo pipefail

NUM_THREADS=${NUM_THREADS:-38}
CPU_FIRST=${CPU_FIRST:-0}
CPU_RANGE=${CPU_RANGE:-${CPU_FIRST}-$((CPU_FIRST + NUM_THREADS - 1))}
CPU_NODE=${CPU_NODE:-0}
MEM_NODE=${MEM_NODE:-0}
PROFILE_DIR=${PROFILE_DIR:-profile_kernel}
PROFILE_BIN=${PROFILE_BIN:-profile_kernel_main}
CASE1_RUNS=${CASE1_RUNS:-5000}
CASE2_RUNS=${CASE2_RUNS:-1500}
# Keep repeated perf runs manageable by default.  Use 28/7 to emulate the
# approximately 2 GiB datalist footprint used by main.cpp.
CASE1_DATASETS=${CASE1_DATASETS:-8}
CASE2_DATASETS=${CASE2_DATASETS:-2}
WARMUPS=${WARMUPS:-20}
BUILD=${BUILD:-1}

mkdir -p "${PROFILE_DIR}"

export OMP_NUM_THREADS="${NUM_THREADS}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export OMP_DYNAMIC=false

RUN_PREFIX=(numactl --membind="${MEM_NODE}" --cpunodebind="${CPU_NODE}" \
            taskset -c "${CPU_RANGE}")

echo "===== Environment ====="
date
hostname
pwd
echo "NUM_THREADS=${NUM_THREADS}"
echo "CPU_RANGE=${CPU_RANGE}"
echo "CPU_NODE=${CPU_NODE}"
echo "MEM_NODE=${MEM_NODE}"
echo "CASE1_RUNS=${CASE1_RUNS}"
echo "CASE2_RUNS=${CASE2_RUNS}"
echo "CASE1_DATASETS=${CASE1_DATASETS}"
echo "CASE2_DATASETS=${CASE2_DATASETS}"
echo "WARMUPS=${WARMUPS}"
echo "BUILD=${BUILD}"
echo "PROFILE_BIN=${PROFILE_BIN}"
echo "NOTE: Avg kernel time covers the timed operator loop; perf counters also include process setup."
sha256sum indexer_mqa_logits.h
echo

if [[ "${BUILD}" == "1" ]]; then
    echo "===== Build profile_kernel ====="
    set +u
    source /fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh
    set -u
    clang++ --version | head -n 3
    clang++ -O3 -g \
        -stdlib=libc++ -march=armv9-a+sme+bf16+sve2 -fopenmp \
        -rtlib=compiler-rt -unwindlib=libunwind -lnuma \
        profile_kernel.cpp -o "${PROFILE_BIN}"
    ls -lh "./${PROFILE_BIN}"
    sha256sum "./${PROFILE_BIN}"
    echo
fi

perf list > "${PROFILE_DIR}/perf_list.txt" 2>&1 || true
grep -Ei "l1|l2|llc|cache|stall|fp|simd|sve|cycle|inst|branch" \
    "${PROFILE_DIR}/perf_list.txt" > "${PROFILE_DIR}/perf_list_filtered.txt" || true

run_case() {
    local case_id="$1"
    local runs="$2"
    local datasets="$3"
    local prefix="${PROFILE_DIR}/case${case_id}"

    echo "===== Warmup/profile_kernel case ${case_id} ====="
    "${RUN_PREFIX[@]}" "./${PROFILE_BIN}" "${case_id}" 10 2 1 | tee "${prefix}_smoke.log"
    echo

    echo "===== perf stat basic case ${case_id} ====="
    perf stat -r 4 \
        -e task-clock,cycles,instructions,branches,branch-misses,context-switches,cpu-migrations,cache-references,cache-misses \
        -o "${prefix}_perf_basic.txt" \
        -- "${RUN_PREFIX[@]}" "./${PROFILE_BIN}" "${case_id}" "${runs}" "${WARMUPS}" "${datasets}"
    cat "${prefix}_perf_basic.txt"
    echo

    echo "===== perf stat detail case ${case_id} ====="
    perf stat -d -d -d -r 4 \
        -o "${prefix}_perf_detail.txt" \
        -- "${RUN_PREFIX[@]}" "./${PROFILE_BIN}" "${case_id}" "${runs}" "${WARMUPS}" "${datasets}"
    cat "${prefix}_perf_detail.txt"
    echo

    echo "===== perf record/report case ${case_id} ====="
    local record_event=""
    local record_log="${prefix}_perf_record.log"
    : > "${record_log}"

    echo "Attempt 1: cycles:u at 499 Hz" | tee -a "${record_log}"
    rm -f "${prefix}_perf.data"
    if perf record -m 8 -e cycles:u -F 499 \
        -o "${prefix}_perf.data" \
        -- "${RUN_PREFIX[@]}" "./${PROFILE_BIN}" "${case_id}" "${runs}" "${WARMUPS}" "${datasets}" \
        2>> "${record_log}"; then
        record_event="cycles:u"
    else
        echo "Attempt 2: cpu-clock at 99 Hz" | tee -a "${record_log}"
        rm -f "${prefix}_perf.data"
        if perf record -m 8 -e cpu-clock -F 99 \
            -o "${prefix}_perf.data" \
            -- "${RUN_PREFIX[@]}" "./${PROFILE_BIN}" "${case_id}" "${runs}" "${WARMUPS}" "${datasets}" \
            2>> "${record_log}"; then
            record_event="cpu-clock"
        else
            echo "Attempt 3: task-clock with a 1 ms period" | tee -a "${record_log}"
            rm -f "${prefix}_perf.data"
            if perf record -m 8 -e task-clock -c 1000000 \
                -o "${prefix}_perf.data" \
                -- "${RUN_PREFIX[@]}" "./${PROFILE_BIN}" "${case_id}" "${runs}" "${WARMUPS}" "${datasets}" \
                2>> "${record_log}"; then
                record_event="task-clock"
            fi
        fi
    fi

    if [[ -n "${record_event}" ]]; then
        echo "Selected sampling event: ${record_event}" | tee -a "${record_log}"
        perf report --stdio --sort comm,dso,symbol \
            -i "${prefix}_perf.data" > "${prefix}_perf_report.txt" || true
        perf annotate --stdio -i "${prefix}_perf.data" > "${prefix}_perf_annotate.txt" || true
        echo "Saved ${prefix}_perf_report.txt"
        echo "Saved ${prefix}_perf_annotate.txt"
    else
        {
            echo "All perf record modes failed for case ${case_id}."
            echo "perf version: $(perf version 2>&1)"
            echo -n "perf_event_paranoid: "
            cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null || echo "unavailable"
        } | tee "${prefix}_perf_record_failed.txt"
        cat "${record_log}"
    fi
    echo
}

run_case 1 "${CASE1_RUNS}" "${CASE1_DATASETS}"
run_case 2 "${CASE2_RUNS}" "${CASE2_DATASETS}"

echo "===== Output files ====="
ls -lh "${PROFILE_DIR}"
echo "Profiling finished."
