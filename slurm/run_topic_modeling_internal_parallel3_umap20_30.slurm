#!/bin/bash
#SBATCH --job-name=tm2030_p3
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/tm2030_internal_p3_%j.out
#SBATCH --error=logs/tm2030_internal_p3_%j.err

set -euo pipefail

SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"
cd "${PROJECT_DIR}"

mkdir -p logs

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "Working dir: $(pwd)"

module load python/anaconda3 || true

"${PYTHON_BIN}" scripts/experiments/run_topic_modeling_internal_parallel3.py

echo "Job finished at $(date)"
