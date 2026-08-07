#!/usr/bin/env bash
#SBATCH --job-name=validate_no_distance
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G

set -euo pipefail

REPOSITORY_ROOT="${PREPROCESSING_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
source "${REPOSITORY_ROOT}/scripts/project_env.sh"
cd "${PROJECT_DIR}"
module load python/anaconda3 || true

"${PYTHON_BIN}" scripts/preprocessing/validate_preprocessing_outputs.py \
    "${FILTERED_DIR}" --mode no-distance-filter
