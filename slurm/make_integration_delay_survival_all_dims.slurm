#!/bin/bash
#SBATCH --job-name=delay_all_dims
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/delay_all_dims_%j.out
#SBATCH --error=logs/delay_all_dims_%j.err

set -euo pipefail

PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"

cd "$PROJECT_DIR"

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "PWD: $(pwd)"

"$PYTHON_BIN" scripts/make_integration_delay_survival_all_dims.py

echo "Job finished at $(date)"
