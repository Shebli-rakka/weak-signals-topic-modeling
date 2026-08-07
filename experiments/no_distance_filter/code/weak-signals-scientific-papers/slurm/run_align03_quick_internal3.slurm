#!/bin/bash
#SBATCH --job-name=align03_q
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --output=logs/align03_quick_%j.out
#SBATCH --error=logs/align03_quick_%j.err

set -euo pipefail

SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"

cd "$PROJECT_DIR"

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "PWD: $(pwd)"

"$PYTHON_BIN" scripts/experiments/run_align03_quick_internal3.py

echo "Job finished at $(date)"
