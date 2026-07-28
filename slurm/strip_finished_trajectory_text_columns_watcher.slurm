#!/bin/bash
#SBATCH --job-name=strip_text_watch
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/strip_text_watch_%j.out
#SBATCH --error=logs/strip_text_watch_%j.err

set -euo pipefail

SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"
cd "${PROJECT_DIR}"

echo "Cleaner watcher started at $(date)"
echo "Host: $(hostname)"

"${PYTHON_BIN}" scripts/maintenance/strip_finished_trajectory_text_columns_watcher.py

echo "Cleaner watcher finished at $(date)"
