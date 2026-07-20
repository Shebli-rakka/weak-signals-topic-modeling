#!/bin/bash
#SBATCH --job-name=align03_q
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=06:00:00
#SBATCH --output=logs/align03_quick_%j.out
#SBATCH --error=logs/align03_quick_%j.err

set -euo pipefail

PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"

cd "$PROJECT_DIR"

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "PWD: $(pwd)"

"$PYTHON_BIN" scripts/run_align03_quick_internal3.py

echo "Job finished at $(date)"
