#!/usr/bin/env bash
#SBATCH --job-name=embed_topics
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --gpus=a100_3g.40gb:1
#SBATCH --array=0-26

set -euo pipefail
PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"
export HF_HOME="${PROJECT_DIR}/cache/huggingface"
export TRANSFORMERS_CACHE="${HF_HOME}"
export SENTENCE_TRANSFORMERS_HOME="${HF_HOME}/sentence_transformers"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "task=${SLURM_ARRAY_TASK_ID}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" scripts/compute_embeddings.py --task-id "${SLURM_ARRAY_TASK_ID}"
