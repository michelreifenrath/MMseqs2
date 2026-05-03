#!/usr/bin/env bash
set -u

usage() {
    cat <<'EOF'
usage: scripts/fwbw_gpu_real_data_smoke.sh [--phase PHASE] [--build-dir DIR]

Runs fwbw_gpu_baseline_test --real-data-smoke and stores log/summary under
validation/fwbw_gpu/<phase>/<timestamp>/.
EOF
}

phase="R0"
build_dir=""

while [ "$#" -gt 0 ]; do
    case "$1" in
        --phase)
            if [ "$#" -lt 2 ]; then
                echo "missing value for --phase" >&2
                exit 2
            fi
            phase="$2"
            shift 2
            ;;
        --build-dir)
            if [ "$#" -lt 2 ]; then
                echo "missing value for --build-dir" >&2
                exit 2
            fi
            build_dir="$2"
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
out_dir="${repo_root}/validation/fwbw_gpu/${phase}/${timestamp}"
mkdir -p "${out_dir}"
log_path="${out_dir}/real-data-smoke.log"
summary_path="${out_dir}/summary.json"

cmd=("${test_bin}" "--real-data-smoke")
(
    cd "${repo_root}" &&
    "${cmd[@]}"
) >"${log_path}" 2>&1
status=$?

if [ "${status}" -eq 0 ]; then
    result="PASS"
else
    result="FAIL"
fi

cat >"${summary_path}" <<EOF
{
  "phase": "${phase}",
  "timestamp_utc": "${timestamp}",
  "gate": "R0 real-data-smoke",
  "result": "${result}",
  "exit_code": ${status},
  "binary": "${test_bin}",
  "command": "${test_bin} --real-data-smoke",
  "log": "${log_path}"
}
EOF

echo "real-data-smoke ${result} phase=${phase} log=${log_path} summary=${summary_path}"
exit "${status}"
