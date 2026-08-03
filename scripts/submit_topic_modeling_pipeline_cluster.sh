#!/usr/bin/env bash

# BEGIN CANONICAL EMBEDDINGS ACTIVATION
_CANONICAL_SCRIPT_DIR="$(
    cd "$(dirname "${BASH_SOURCE[0]}")" && pwd
)"
source "$_CANONICAL_SCRIPT_DIR/project_env.sh" || exit 1
"$_CANONICAL_SCRIPT_DIR/activate_canonical_embeddings.sh" || exit 1
# END CANONICAL EMBEDDINGS ACTIVATION

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/project_env.sh"

cd "${PROJECT_DIR}"
mkdir -p logs outputs/reports
echo "Submitting environment check..."
check_job=$(sbatch --parsable slurm/check_topic_modeling_env.slurm)
echo "check_job=${check_job}"

"${PYTHON_BIN}" scripts/pipeline/build_embedding_tasks.py
"${PYTHON_BIN}" scripts/pipeline/build_experiment_grid.py

download_job=$(sbatch --parsable --dependency=afterok:${check_job} slurm/download_embedding_models_cluster.slurm)
echo "download_job=${download_job}"
embed_job=$(sbatch --parsable --dependency=afterok:${download_job} slurm/run_embeddings_array_cluster.slurm)
echo "embed_job=${embed_job}"
tm_job=$(sbatch --parsable --dependency=afterok:${embed_job} slurm/run_topic_modeling_array_cluster.slurm)
echo "tm_job=${tm_job}"
fig_job=$(sbatch --parsable --dependency=afterok:${tm_job} slurm/collect_and_figures_cluster.slurm)
echo "fig_job=${fig_job}"
