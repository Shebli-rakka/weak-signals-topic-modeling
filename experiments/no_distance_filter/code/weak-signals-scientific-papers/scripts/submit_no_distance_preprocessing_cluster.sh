#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/project_env.sh"

EXPECTED_PROJECT_DIR="${NO_DISTANCE_PROJECT_DIR:-/home/zve/weak-signals/experiments/no_distance_filter/code/weak-signals-scientific-papers}"
EXPECTED_PROCESSED_DIR="${NO_DISTANCE_PROCESSED_DIR:-/home/zve/weak-signals/experiments/no_distance_filter/data/processed}"
EXPECTED_PYTHON="${NO_DISTANCE_PYTHON:-/home/shebli/.conda/envs/weak_signals/bin/python}"

if [[ "${1:-}" != "--submit" || $# -ne 1 ]]; then
    echo "Usage: bash scripts/submit_no_distance_preprocessing_cluster.sh --submit" >&2
    exit 2
fi

fail() {
    echo "ERROR=$*" >&2
    exit 1
}

command -v sbatch >/dev/null || fail "sbatch is unavailable"
[[ -x "${EXPECTED_PYTHON}" ]] || fail "expected Python is not executable"
[[ "$(realpath "${PROJECT_DIR}")" == "$(realpath "${EXPECTED_PROJECT_DIR}")" ]] \
    || fail "wrong project directory"
[[ "$(realpath "${FILTERED_DIR}")" == "$(realpath "${EXPECTED_PROCESSED_DIR}")" ]] \
    || fail "wrong isolated processed-data directory"
[[ "$(realpath "${PYTHON_BIN}")" == "$(realpath "${EXPECTED_PYTHON}")" ]] \
    || fail "wrong Python environment"

cd "${PROJECT_DIR}"
[[ "$(git branch --show-current)" == "experiment/no-distance-filter" ]] \
    || fail "wrong Git branch"
[[ -z "$(git status --porcelain)" ]] || fail "Git worktree is not clean"

PREPROCESSING_CONFIG="${PROJECT_DIR}/configs/preprocessing.env"
[[ -f "${PREPROCESSING_CONFIG}" ]] || fail "missing preprocessing config"
set -a
# shellcheck disable=SC1090
source "${PREPROCESSING_CONFIG}"
set +a

[[ "$(realpath "${PREPROCESSING_OUTPUT_DIR}")" == "$(realpath "${EXPECTED_PROCESSED_DIR}")" ]] \
    || fail "preprocessing output is not isolated"
[[ "$(realpath "${PREPROCESSING_PYTHON}")" == "$(realpath "${EXPECTED_PYTHON}")" ]] \
    || fail "preprocessing Python changed"
[[ "${PREPROCESSING_TOPICS}" == "T10320,T11273,T10211" ]] || fail "topic selection changed"
[[ "${PREPROCESSING_APPLY_DISTANCE_FILTER,,}" == "false" ]] || fail "distance filter is active"
[[ "${PREPROCESSING_DISTANCE_THRESHOLD}" == "0.1" ]] || fail "reference threshold changed"
[[ "${PREPROCESSING_MIN_YEAR}" == "1980" ]] || fail "minimum year changed"
[[ "${PREPROCESSING_MIN_WORDS}" == "20" ]] || fail "minimum words changed"
[[ "${PREPROCESSING_UPPER_QUANTILE}" == "0.995" ]] || fail "upper quantile changed"
[[ "${PREPROCESSING_REQUIRE_ENGLISH,,}" == "true" ]] || fail "English filter changed"

if find "${FILTERED_DIR}" -mindepth 1 -print -quit | grep -q .; then
    fail "processed-data directory is not empty"
fi

mkdir -p logs
check_job_raw=$(sbatch --parsable slurm/preprocessing/check_environment.slurm)
check_job="${check_job_raw%%;*}"
filter_job_raw=$(
    sbatch --parsable --dependency="afterok:${check_job}" \
        slurm/preprocessing/run_filtering.slurm
)
filter_job="${filter_job_raw%%;*}"
figures_job_raw=$(
    sbatch --parsable --dependency="afterok:${filter_job}" \
        slurm/preprocessing/run_figures.slurm
)
figures_job="${figures_job_raw%%;*}"
validation_job_raw=$(
    sbatch --parsable --dependency="afterok:${figures_job}" \
        slurm/preprocessing/validate_no_distance.slurm
)
validation_job="${validation_job_raw%%;*}"

echo "NO_DISTANCE_PREPROCESSING_SUBMITTED=YES"
echo "environment_check_job=${check_job}"
echo "filtering_job=${filter_job}"
echo "figures_job=${figures_job}"
echo "validation_job=${validation_job}"
echo "monitor=squeue -j ${check_job},${filter_job},${figures_job},${validation_job}"
