#!/usr/bin/env bash
set -euo pipefail

readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly DEFAULT_HPCKIT_SETUP="/fs_real_a800/PAC2026/HPCKit26/HPCKit/latest/setvars.sh"

# Internal entry point executed by dsub on a PAC compute node.
if [[ "${1:-}" == "--run-job" ]]; then
    if (( $# < 4 )); then
        echo "ERROR: invalid --run-job invocation" >&2
        exit 2
    fi

    job_binary="$2"
    job_log_file="$3"
    job_status_file="$4"
    shift 4

    cd "${SCRIPT_DIR}"
    mkdir -p "$(dirname -- "${job_log_file}")" \
        "$(dirname -- "${job_status_file}")"

    set +e
    env BIN="${job_binary}" "$@" ./test.sh 2>&1 | tee "${job_log_file}"
    job_pipeline_status=("${PIPESTATUS[@]}")
    job_status="${job_pipeline_status[0]}"
    if (( job_status == 0 && job_pipeline_status[1] != 0 )); then
        job_status="${job_pipeline_status[1]}"
    fi

    printf '%s\n' "${job_status}" > "${job_status_file}.tmp.$$"
    mv "${job_status_file}.tmp.$$" "${job_status_file}"
    exit "${job_status}"
fi

readonly HPCKIT_SETUP="${HPCKIT_SETUP:-${DEFAULT_HPCKIT_SETUP}}"
readonly BENCH_BACKEND="${BENCH_BACKEND:-kupl}"
readonly AB_REPEATS="${AB_REPEATS:-5}"
readonly DSUB_NODE_LIST="${DSUB_NODE_LIST:-PAC}"
readonly DSUB_ACCOUNT="${DSUB_ACCOUNT:-PAC}"
readonly DSUB_TIMEOUT_SECONDS="${DSUB_TIMEOUT_SECONDS:-1800}"
readonly DSUB_POLL_SECONDS="${DSUB_POLL_SECONDS:-2}"

if [[ ! -f "${HPCKIT_SETUP}" ]]; then
    echo "ERROR: HPCKit setup script not found: ${HPCKIT_SETUP}" >&2
    exit 1
fi

if [[ ! "${AB_REPEATS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: AB_REPEATS must be a positive integer" >&2
    exit 1
fi

if [[ ! "${DSUB_TIMEOUT_SECONDS}" =~ ^[1-9][0-9]*$ ||
      ! "${DSUB_POLL_SECONDS}" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: DSUB timeout and poll values must be positive integers" >&2
    exit 1
fi

case "${BENCH_BACKEND}" in
    omp|kupl) ;;
    *)
        echo "ERROR: BENCH_BACKEND must be 'omp' or 'kupl'" >&2
        exit 1
        ;;
esac

cd "${SCRIPT_DIR}"

# shellcheck disable=SC1090
set +u
source "${HPCKIT_SETUP}"
set -euo pipefail

for required_tool in clang++ llvm-profdata dsub; do
    if ! command -v "${required_tool}" >/dev/null 2>&1; then
        echo "ERROR: required tool not found: ${required_tool}" >&2
        exit 1
    fi
done

if [[ -n "${PGO_RUN_ROOT:-}" ]]; then
    if [[ -e "${PGO_RUN_ROOT}" ]]; then
        echo "ERROR: PGO_RUN_ROOT already exists: ${PGO_RUN_ROOT}" >&2
        echo "Use a new directory to avoid mixing stale profiles." >&2
        exit 1
    fi
    mkdir -p "${PGO_RUN_ROOT}"
else
    PGO_RUN_ROOT="$(mktemp -d "${SCRIPT_DIR}/pgo_run.XXXXXX")"
fi
readonly PGO_RUN_ROOT

readonly RAW_DIR="${PGO_RUN_ROOT}/raw"
readonly PROFILE_DATA="${PGO_RUN_ROOT}/BiSheng.profdata"
readonly RESULTS_TSV="${PGO_RUN_ROOT}/ab_results.tsv"

readonly OMP_BASE="${PGO_RUN_ROOT}/main_omp_base"
readonly KUPL_BASE="${PGO_RUN_ROOT}/main_kupl_base"
readonly OMP_GEN="${PGO_RUN_ROOT}/main_omp_pgo_gen"
readonly KUPL_GEN="${PGO_RUN_ROOT}/main_kupl_pgo_gen"
readonly OMP_PGO="${PGO_RUN_ROOT}/main_omp_pgo"
readonly KUPL_PGO="${PGO_RUN_ROOT}/main_kupl_pgo"

mkdir -p "${RAW_DIR}" "${PGO_RUN_ROOT}/logs"

run_and_log() {
    local binary="$1"
    local log_file="$2"
    local job_key status_file dsub_stdout dsub_stderr submission_log
    local job_command env_assignment job_status deadline
    local -a submit_pipeline_status
    shift 2

    job_key="${log_file##*/}"
    job_key="${job_key%.log}"
    job_key="${job_key//[^[:alnum:]_.-]/_}"
    status_file="${PGO_RUN_ROOT}/jobs/${job_key}.status"
    dsub_stdout="${PGO_RUN_ROOT}/logs/dsub_${job_key}_%J.out"
    dsub_stderr="${PGO_RUN_ROOT}/logs/dsub_${job_key}_%J.err"
    submission_log="${PGO_RUN_ROOT}/logs/submit_${job_key}.log"

    mkdir -p "${PGO_RUN_ROOT}/jobs"
    if [[ -e "${status_file}" ]]; then
        echo "ERROR: stale job status exists: ${status_file}" >&2
        exit 1
    fi

    printf -v job_command 'bash %q --run-job %q %q %q' \
        "${SCRIPT_DIR}/pgo.sh" "${binary}" "${log_file}" "${status_file}"
    for env_assignment in "$@"; do
        if [[ ! "${env_assignment}" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; then
            echo "ERROR: invalid job environment assignment: ${env_assignment}" >&2
            exit 1
        fi
        printf -v job_command '%s %q' "${job_command}" "${env_assignment}"
    done

    echo "Submitting binary to ${DSUB_NODE_LIST}: ${binary}"
    set +e
    dsub -x job \
        -o "${dsub_stdout}" -e "${dsub_stderr}" \
        -nl "${DSUB_NODE_LIST}" -A "${DSUB_ACCOUNT}" \
        "${job_command}" 2>&1 | tee "${submission_log}"
    submit_pipeline_status=("${PIPESTATUS[@]}")
    set -e

    if (( submit_pipeline_status[1] != 0 )); then
        echo "ERROR: tee failed while recording dsub output" >&2
        exit "${submit_pipeline_status[1]}"
    fi
    if (( submit_pipeline_status[0] != 0 )) && [[ ! -s "${status_file}" ]]; then
        echo "ERROR: dsub failed with status ${submit_pipeline_status[0]}" >&2
        echo "Submission log: ${submission_log}" >&2
        exit "${submit_pipeline_status[0]}"
    fi

    deadline=$((SECONDS + DSUB_TIMEOUT_SECONDS))
    while [[ ! -s "${status_file}" ]]; do
        if (( SECONDS >= deadline )); then
            echo "ERROR: timed out waiting for compute job: ${job_key}" >&2
            echo "Submission log: ${submission_log}" >&2
            echo "dsub stdout pattern: ${dsub_stdout}" >&2
            echo "dsub stderr pattern: ${dsub_stderr}" >&2
            exit 124
        fi
        sleep "${DSUB_POLL_SECONDS}"
    done

    read -r job_status < "${status_file}"
    if [[ ! "${job_status}" =~ ^[0-9]+$ ]]; then
        echo "ERROR: invalid compute job status: ${job_status}" >&2
        exit 1
    fi
    if (( job_status != 0 )); then
        if (( job_status == 132 )); then
            echo "ERROR: ${binary} terminated with SIGILL on the compute node." >&2
        else
            echo "ERROR: ${binary} exited with status ${job_status} on the compute node." >&2
        fi
        echo "Test log: ${log_file}" >&2
        echo "dsub stderr pattern: ${dsub_stderr}" >&2
        exit "${job_status}"
    fi
}

append_measurements() {
    local variant="$1"
    local round="$2"
    local log_file="$3"
    local performance_count

    performance_count="$(grep -c '^Performance:' "${log_file}" || true)"
    if [[ "${performance_count}" != "2" ]]; then
        echo "ERROR: expected two testcase results in ${log_file}" >&2
        exit 1
    fi

    awk -v variant="${variant}" -v round="${round}" '
        /Running on Testcase [0-9]+:/ {
            case_id = $4
            sub(/:$/, "", case_id)
        }
        /cos_diff:/ {
            cos_diff = $2
        }
        /cost time:/ {
            cost_us = $3
        }
        /Performance:/ {
            print variant, round, case_id, cos_diff, cost_us, $2
        }
    ' OFS='\t' "${log_file}" >> "${RESULTS_TSV}"
}

run_benchmark() {
    local variant="$1"
    local round="$2"
    local binary="$3"
    local log_file="${PGO_RUN_ROOT}/logs/${variant}_round${round}.log"

    echo
    echo "===== ${variant} round ${round}: ${binary} ====="
    run_and_log "${binary}" "${log_file}"
    append_measurements "${variant}" "${round}" "${log_file}"
}

print_medians() {
    printf 'variant\tcase\tmedian_cost_us\tmedian_tflops\tsamples\n'
    awk -F '\t' '
        NR == 1 { next }
        {
            key = $1 SUBSEP $3
            count[key]++
            cost[key, count[key]] = $5 + 0
            perf[key, count[key]] = $6 + 0
        }
        END {
            for (key in count) {
                for (i = 1; i <= count[key]; ++i) {
                    for (j = i + 1; j <= count[key]; ++j) {
                        if (cost[key, i] > cost[key, j]) {
                            temp = cost[key, i]
                            cost[key, i] = cost[key, j]
                            cost[key, j] = temp
                        }
                        if (perf[key, i] > perf[key, j]) {
                            temp = perf[key, i]
                            perf[key, i] = perf[key, j]
                            perf[key, j] = temp
                        }
                    }
                }

                middle = int((count[key] + 1) / 2)
                if (count[key] % 2) {
                    median_cost = cost[key, middle]
                    median_perf = perf[key, middle]
                } else {
                    median_cost = (cost[key, middle] + cost[key, middle + 1]) / 2
                    median_perf = (perf[key, middle] + perf[key, middle + 1]) / 2
                }

                split(key, fields, SUBSEP)
                printf "%s\t%s\t%.6f\t%.6f\t%d\n", \
                    fields[1], fields[2], median_cost, median_perf, count[key]
            }
        }
    ' "${RESULTS_TSV}" | sort -t $'\t' -k1,1 -k2,2n
}

echo "PGO output directory: ${PGO_RUN_ROOT}"
clang++ --version | head -2 | tee "${PGO_RUN_ROOT}/compiler.txt"
llvm-profdata --version | head -1 | tee -a "${PGO_RUN_ROOT}/compiler.txt"
sha256sum indexer_mqa_logits.h make.sh test.sh | \
    tee "${PGO_RUN_ROOT}/sources.sha256"

echo
echo "===== 1/5 Build ${BENCH_BACKEND} baseline binary ====="
BUILD_BACKEND="${BENCH_BACKEND}" \
    OUTPUT_OMP="${OMP_BASE}" OUTPUT_KUPL="${KUPL_BASE}" \
    ./make.sh 2>&1 | tee "${PGO_RUN_ROOT}/logs/build_base.log"

echo
echo "===== 2/5 Build ${BENCH_BACKEND} profile-generation binary ====="
BUILD_BACKEND="${BENCH_BACKEND}" \
    OUTPUT_OMP="${OMP_GEN}" OUTPUT_KUPL="${KUPL_GEN}" \
    ./make.sh "-fprofile-generate=${RAW_DIR}" 2>&1 | \
    tee "${PGO_RUN_ROOT}/logs/build_generate.log"

echo
echo "===== 3/5 Collect representative ${BENCH_BACKEND} profile ====="
case "${BENCH_BACKEND}" in
    omp)
        run_and_log "${OMP_GEN}" "${PGO_RUN_ROOT}/logs/train_omp.log" \
            "LLVM_PROFILE_FILE=${RAW_DIR}/omp-%m-%p.profraw"
        ;;
    kupl)
        run_and_log "${KUPL_GEN}" "${PGO_RUN_ROOT}/logs/train_kupl.log" \
            "LLVM_PROFILE_FILE=${RAW_DIR}/kupl-%m-%p.profraw"
        ;;
esac

shopt -s nullglob
profile_files=("${RAW_DIR}"/*.profraw)
shopt -u nullglob
if (( ${#profile_files[@]} == 0 )); then
    echo "ERROR: no .profraw files were generated" >&2
    exit 1
fi

llvm-profdata merge -output="${PROFILE_DATA}" "${profile_files[@]}"
if [[ ! -s "${PROFILE_DATA}" ]]; then
    echo "ERROR: merged profile is empty: ${PROFILE_DATA}" >&2
    exit 1
fi

echo
echo "===== 4/5 Build ${BENCH_BACKEND} profile-use binary ====="
BUILD_BACKEND="${BENCH_BACKEND}" \
    OUTPUT_OMP="${OMP_PGO}" OUTPUT_KUPL="${KUPL_PGO}" \
    ./make.sh "-fprofile-use=${PROFILE_DATA}" 2>&1 | \
    tee "${PGO_RUN_ROOT}/logs/build_use.log"

if grep -Eiq \
    'profile.*(out of date|mismatch)|hash mismatch|no profile data' \
    "${PGO_RUN_ROOT}/logs/build_use.log"; then
    echo "ERROR: the profile-use build reported stale or mismatched data" >&2
    exit 1
fi

case "${BENCH_BACKEND}" in
    omp)
        BASE_BINARY="${OMP_BASE}"
        PGO_BINARY="${OMP_PGO}"
        ;;
    kupl)
        BASE_BINARY="${KUPL_BASE}"
        PGO_BINARY="${KUPL_PGO}"
        ;;
esac
readonly BASE_BINARY PGO_BINARY

printf 'variant\tround\tcase\tcos_diff\tcost_us\ttflops\n' > "${RESULTS_TSV}"

echo
echo "===== 5/5 Alternating A/B benchmark (${BENCH_BACKEND}) ====="
for ((round = 1; round <= AB_REPEATS; ++round)); do
    if (( round % 2 == 1 )); then
        run_benchmark baseline "${round}" "${BASE_BINARY}"
        run_benchmark pgo "${round}" "${PGO_BINARY}"
    else
        run_benchmark pgo "${round}" "${PGO_BINARY}"
        run_benchmark baseline "${round}" "${BASE_BINARY}"
    fi
done

echo
echo "===== Median results ====="
print_medians | tee "${PGO_RUN_ROOT}/median_results.tsv"

echo
echo "PGO run completed successfully."
echo "Artifacts: ${PGO_RUN_ROOT}"
