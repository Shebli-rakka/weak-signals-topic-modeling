#!/usr/bin/env bash
#SBATCH --job-name=collect_tm_figures
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" scripts/pipeline/build_final_540_artifacts.py
