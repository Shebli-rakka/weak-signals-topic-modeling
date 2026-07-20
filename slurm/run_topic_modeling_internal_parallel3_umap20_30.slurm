#!/bin/bash
#SBATCH --job-name=tm2030_p3
#SBATCH --partition=convergence
#SBATCH --cpus-per-task=24
#SBATCH --mem=192G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/tm2030_internal_p3_%j.out
#SBATCH --error=logs/tm2030_internal_p3_%j.err

set -euo pipefail

cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING

mkdir -p logs

echo "Job started at $(date)"
echo "Host: $(hostname)"
echo "Working dir: $(pwd)"

module load python/anaconda3 || true

/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python scripts/run_topic_modeling_internal_parallel3.py

echo "Job finished at $(date)"
