#!/usr/bin/env bash
#SBATCH --job-name=download_embed_models
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gpus=a100_3g.40gb:1

set -euo pipefail
PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"
export HF_HOME="${PROJECT_DIR}/cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence_transformers"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "PYTHON_BIN=${PYTHON_BIN}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" scripts/download_embedding_models.py
