#!/usr/bin/env bash
#SBATCH --job-name=preprocessing_filter
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G

set -euo pipefail

REPOSITORY_ROOT="${PREPROCESSING_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
module load python/anaconda3 || true

bash scripts/preprocessing/run_preprocessing.sh filter
