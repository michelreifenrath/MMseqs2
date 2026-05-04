#!/usr/bin/env bash
set -u

usage() {
    cat <<'EOF'
usage: scripts/fwbw_gpu_profile_v7.sh [--build-dir DIR] [--output-dir DIR] [--phase PHASE]
                                      [--bucket tiny|small|medium] [--pairs N]
                                      [--repeats N] [--warmup N]

Runs the V7 parseable benchmark baseline and, when available, conservative
Nsight Systems / Nsight Compute profiling commands. Missing Nsight tools are
recorded as skips; the non-Nsight benchmark still runs.
EOF
}

phase="V7.1"
build_dir=""
output_dir=""
bucket="small"
pairs="4"
repeats="9"
warmup="2"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --phase)
            [ "$#" -ge 2 ] || { echo "missing value for --phase" >&2; exit 2; }
            phase="$2"
            shift 2
            ;;
        --build-dir)
            [ "$#" -ge 2 ] || { echo "missing value for --build-dir" >&2; exit 2; }
            build_dir="$2"
            shift 2
            ;;
        --output-dir)
            [ "$#" -ge 2 ] || { echo "missing value for --output-dir" >&2; exit 2; }
            output_dir="$2"
            shift 2
            ;;
        --bucket)
            [ "$#" -ge 2 ] || { echo "missing value for --bucket" >&2; exit 2; }
            bucket="$2"
            shift 2
            ;;
        --pairs)
            [ "$#" -ge 2 ] || { echo "missing value for --pairs" >&2; exit 2; }
            pairs="$2"
            shift 2
            ;;
        --repeats)
            [ "$#" -ge 2 ] || { echo "missing value for --repeats" >&2; exit 2; }
            repeats="$2"
            shift 2
            ;;
        --warmup)
            [ "$#" -ge 2 ] || { echo "missing value for --warmup" >&2; exit 2; }
            warmup="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"

find_test_binary() {
    local dir="$1"
    if [ -x "${dir}/src/fwbw_gpu_baseline_test" ]; then
        printf '%s\n' "${dir}/src/fwbw_gpu_baseline_test"
        return 0
    fi
    if [ -x "${dir}/fwbw_gpu_baseline_test" ]; then
        printf '%s\n' "${dir}/fwbw_gpu_baseline_test"
        return 0
    fi
    return 1
}

test_bin=""
if [ -n "${build_dir}" ]; then
    case "${build_dir}" in
        /*) candidate="${build_dir}" ;;
        *) candidate="${repo_root}/${build_dir}" ;;
    esac
    test_bin="$(find_test_binary "${candidate}")" || {
        echo "fwbw_gpu_baseline_test not found under ${candidate}" >&2
        exit 2
    }
else
    for candidate in \
        "${repo_root}/build-gpu-debug" \
        "${repo_root}/build-cuda-debug" \
        "${repo_root}/build" \
        "${repo_root}/../build-gpu-debug" \
        "${repo_root}/../build-cuda-debug"; do
        if test_bin="$(find_test_binary "${candidate}")"; then
            break
        fi
    done
    if [ -z "${test_bin}" ]; then
        echo "fwbw_gpu_baseline_test not found; pass --build-dir" >&2
        exit 2
    fi
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
if [ -z "${output_dir}" ]; then
    output_dir="${repo_root}/validation/fwbw_gpu/${phase}/profile/${timestamp}"
fi
mkdir -p "${output_dir}"

summary="${output_dir}/summary.md"
benchmark_json="${output_dir}/benchmark_v7_${bucket}.jsonl"
legacy_log="${output_dir}/benchmark_legacy.log"
nsys_log="${output_dir}/nsys_${bucket}.log"
ncu_log="${output_dir}/ncu_${bucket}.log"

bench_cmd=(
    "${test_bin}"
    --benchmark-v7
    --benchmark-json
    --benchmark-output "${benchmark_json}"
    --benchmark-warmup "${warmup}"
    --benchmark-repeat "${repeats}"
    --benchmark-pairs "${pairs}"
    --benchmark-bucket "${bucket}"
    --benchmark-mode full
)

legacy_cmd=("${test_bin}" --benchmark --benchmark-repeat "${repeats}")

{
    echo "# FwBw GPU ${phase} Profiling Summary"
    echo
    echo "- timestamp_utc: ${timestamp}"
    echo "- repo: ${repo_root}"
    echo "- binary: ${test_bin}"
    echo "- bucket: ${bucket}"
    echo "- pairs: ${pairs}"
    echo "- warmup: ${warmup}"
    echo "- repeats: ${repeats}"
    echo "- parseable_benchmark: ${benchmark_json}"
    echo "- legacy_benchmark_log: ${legacy_log}"
} >"${summary}"

(
    cd "${repo_root}" &&
    "${bench_cmd[@]}"
) >>"${summary}" 2>&1
bench_status=$?
echo "- benchmark_v7_exit: ${bench_status}" >>"${summary}"

(
    cd "${repo_root}" &&
    "${legacy_cmd[@]}"
) >"${legacy_log}" 2>&1
legacy_status=$?
echo "- legacy_benchmark_exit: ${legacy_status}" >>"${summary}"

if command -v nsys >/dev/null 2>&1; then
    nsys_bin="$(command -v nsys)"
    echo "- nsys: ${nsys_bin}" >>"${summary}"
    (
        cd "${repo_root}" &&
        nsys profile \
            --force-overwrite=true \
            --sample=none \
            --trace=cuda \
            --output="${output_dir}/nsys_${bucket}" \
            "${test_bin}" \
            --benchmark-v7 \
            --benchmark-json \
            --benchmark-warmup 1 \
            --benchmark-repeat 3 \
            --benchmark-pairs "${pairs}" \
            --benchmark-bucket "${bucket}" \
            --benchmark-mode full
    ) >"${nsys_log}" 2>&1
    nsys_status=$?
    echo "- nsys_profile_exit: ${nsys_status}" >>"${summary}"
    if [ "${nsys_status}" -ne 0 ]; then
        echo "- nsys_profile_note: failed; inspect ${nsys_log}" >>"${summary}"
    fi
    if [ "${nsys_status}" -eq 0 ] && command -v nsys >/dev/null 2>&1; then
        nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum "${output_dir}/nsys_${bucket}.nsys-rep" \
            >>"${nsys_log}" 2>&1 || true
    fi
else
    echo "- nsys: skipped_not_found (command -v nsys failed)" >>"${summary}"
    echo "nsys skipped: command not found" >"${nsys_log}"
fi

if command -v ncu >/dev/null 2>&1; then
    ncu_bin="$(command -v ncu)"
    echo "- ncu: ${ncu_bin}" >>"${summary}"
    (
        cd "${repo_root}" &&
        ncu \
            --target-processes all \
            --set default \
            --launch-count 5 \
            --force-overwrite \
            --export "${output_dir}/ncu_${bucket}" \
            "${test_bin}" \
            --benchmark-v7 \
            --benchmark-json \
            --benchmark-warmup 1 \
            --benchmark-repeat 3 \
            --benchmark-pairs "${pairs}" \
            --benchmark-bucket "${bucket}" \
            --benchmark-mode full
    ) >"${ncu_log}" 2>&1
    ncu_status=$?
    echo "- ncu_profile_exit: ${ncu_status}" >>"${summary}"
    if grep -q "ERR_NVGPUCTRPERM" "${ncu_log}"; then
        echo "- ncu_profile_note: skipped_metrics_ERR_NVGPUCTRPERM_gpu_performance_counters_not_permitted" >>"${summary}"
    elif [ "${ncu_status}" -ne 0 ]; then
        echo "- ncu_profile_note: failed; inspect ${ncu_log}" >>"${summary}"
    fi
    if grep -q "No kernels were profiled" "${ncu_log}"; then
        echo "- ncu_kernel_metrics: not_available" >>"${summary}"
    fi
else
    echo "- ncu: skipped_not_found (command -v ncu failed)" >>"${summary}"
    echo "ncu skipped: command not found" >"${ncu_log}"
fi

{
    echo "- nsys_log: ${nsys_log}"
    echo "- ncu_log: ${ncu_log}"
    echo "- note: profiler artifacts stay under output-dir and should not be committed"
} >>"${summary}"

echo "fwbw-gpu-v7-profile summary=${summary} benchmark=${benchmark_json}"
if [ "${bench_status}" -ne 0 ]; then
    exit "${bench_status}"
fi
exit "${legacy_status}"
