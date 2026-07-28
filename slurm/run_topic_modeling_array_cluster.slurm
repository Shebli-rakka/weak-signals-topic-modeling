#!/usr/bin/env bash
#SBATCH --job-name=topic_model_grid
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-539%3

set -euo pipefail
SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "task=${SLURM_ARRAY_TASK_ID}"
echo "extra_args=${TM_EXTRA_ARGS:-}"
"${PYTHON_BIN}" --version
extra_args=()
if [[ -n "${TM_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "${TM_EXTRA_ARGS}"
fi
"${PYTHON_BIN}" scripts/pipeline/run_topic_modeling_config.py \
    --task-id "${SLURM_ARRAY_TASK_ID}" "${extra_args[@]}"
