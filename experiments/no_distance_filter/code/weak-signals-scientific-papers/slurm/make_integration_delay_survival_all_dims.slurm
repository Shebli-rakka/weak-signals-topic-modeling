#!/bin/bash
#SBATCH --job-name=delay_all_dims
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/delay_all_dims_%j.out
#SBATCH --error=logs/delay_all_dims_%j.err

set -euo pipefail

SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"

cd "$PROJECT_DIR"

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "PWD: $(pwd)"

"$PYTHON_BIN" scripts/figures/generate_integration_delay_figures.py

echo "Job finished at $(date)"
