#!/usr/bin/env bash
#SBATCH --job-name=collect_tm_figures
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -Eeuo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-}"

if [[ -z "${REPO_DIR}" || ! -f "${REPO_DIR}/scripts/project_env.sh" ]]; then
    echo "ERROR: repository root not found" >&2
    echo "SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}" >&2
    exit 1
fi

export PROJECT_DIR="${REPO_DIR}"
source "${PROJECT_DIR}/scripts/project_env.sh"
cd "${PROJECT_DIR}"

echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "args: $*"
"${PYTHON_BIN}" --version

"${PYTHON_BIN}" scripts/pipeline/build_final_540_artifacts.py "$@"
