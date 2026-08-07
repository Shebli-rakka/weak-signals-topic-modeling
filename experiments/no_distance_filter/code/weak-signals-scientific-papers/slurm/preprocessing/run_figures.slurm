#!/usr/bin/env bash
#SBATCH --job-name=preprocessing_figures
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail

REPOSITORY_ROOT="${PREPROCESSING_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "${REPOSITORY_ROOT}"
module load python/anaconda3 || true

bash scripts/preprocessing/run_preprocessing.sh figures
