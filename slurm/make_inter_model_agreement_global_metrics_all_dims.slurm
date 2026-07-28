#!/bin/bash
#SBATCH --job-name=agree_all_dims
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/agree_all_dims_%j.out
#SBATCH --error=logs/agree_all_dims_%j.err

set -euo pipefail

SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"

cd "$PROJECT_DIR"

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "PWD: $(pwd)"

"$PYTHON_BIN" scripts/figures/generate_inter_model_agreement_figures.py
"$PYTHON_BIN" scripts/figures/generate_global_metrics_figures.py

echo "Job finished at $(date)"
