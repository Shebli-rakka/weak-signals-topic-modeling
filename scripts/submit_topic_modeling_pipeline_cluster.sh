#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"

cd "${PROJECT_DIR}"
echo "Submitting environment check..."
check_job=$(sbatch --parsable slurm/check_topic_modeling_env.slurm)
echo "check_job=${check_job}"

"${PYTHON_BIN}" scripts/build_embedding_tasks.py
"${PYTHON_BIN}" scripts/build_experiment_grid.py

download_job=$(sbatch --parsable slurm/download_embedding_models_cluster.slurm)
echo "download_job=${download_job}"
embed_job=$(sbatch --parsable --dependency=afterok:${download_job} slurm/run_embeddings_array_cluster.slurm)
echo "embed_job=${embed_job}"
tm_job=$(sbatch --parsable --dependency=afterok:${embed_job} slurm/run_topic_modeling_array_cluster.slurm)
echo "tm_job=${tm_job}"
fig_job=$(sbatch --parsable --dependency=afterok:${tm_job} slurm/collect_and_figures_cluster.slurm)
echo "fig_job=${fig_job}"
