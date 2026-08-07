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
SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}/scripts/project_env.sh"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "task=${SLURM_ARRAY_TASK_ID}"
echo "extra_args=${EMBED_EXTRA_ARGS:-}"
"${PYTHON_BIN}" --version
extra_args=()
if [[ -n "${EMBED_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "${EMBED_EXTRA_ARGS}"
fi
"${PYTHON_BIN}" scripts/pipeline/compute_embeddings.py \
    --task-id "${SLURM_ARRAY_TASK_ID}" "${extra_args[@]}"
