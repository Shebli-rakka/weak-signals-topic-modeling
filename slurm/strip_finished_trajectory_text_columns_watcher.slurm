#!/bin/bash
#SBATCH --job-name=strip_text_watch
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/strip_text_watch_%j.out
#SBATCH --error=logs/strip_text_watch_%j.err

set -euo pipefail

cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING

echo "Cleaner watcher started at $(date)"
echo "Host: $(hostname)"

/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python scripts/strip_finished_trajectory_text_columns_watcher.py

echo "Cleaner watcher finished at $(date)"
