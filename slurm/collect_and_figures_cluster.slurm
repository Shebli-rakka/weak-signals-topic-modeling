#!/usr/bin/env bash
#SBATCH --job-name=collect_tm_figures
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G

set -euo pipefail
PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" scripts/collect_topic_modeling_results.py
"${PYTHON_BIN}" scripts/make_topic_modeling_figures.py
