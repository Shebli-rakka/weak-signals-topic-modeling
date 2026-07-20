#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
cd "$PROJECT_DIR"

MAX_ACTIVE=3
GRID="configs/experiment_grid.csv"
SLURM_SCRIPT="slurm/run_topic_modeling_array_cluster.slurm"
LOG="logs/auto_run_topic_modeling_umap20_30_max3.log"
JOB_IDS_FILE="logs/auto_run_topic_modeling_umap20_30_jobids.txt"

mkdir -p logs
touch "$JOB_IDS_FILE"

TOTAL_CONFIGS=$(( $(wc -l < "$GRID") - 1 ))

echo "============================================================" | tee -a "$LOG"
echo "AUTO TOPIC MODELING RUNNER UMAP 20/30 - $(date)" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
echo "Total configs: $TOTAL_CONFIGS" | tee -a "$LOG"
echo "Max active jobs: $MAX_ACTIVE" | tee -a "$LOG"
echo "Grid: $GRID" | tee -a "$LOG"
echo "Slurm script: $SLURM_SCRIPT" | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"

active_count() {
    local count=0
    while read -r jid; do
        [ -z "$jid" ] && continue
        if squeue -h -j "$jid" | grep -q .; then
            count=$((count + 1))
        fi
    done < "$JOB_IDS_FILE"
    echo "$count"
}

for ((i=0; i<TOTAL_CONFIGS; i++)); do

    while true; do
        active=$(active_count)

        if [ "$active" -lt "$MAX_ACTIVE" ]; then
            break
        fi

        echo "[$(date)] Active queued jobs: $active / $MAX_ACTIVE. Waiting..." | tee -a "$LOG"
        sleep 60
    done

    echo "[$(date)] Submitting config $i / $((TOTAL_CONFIGS-1))" | tee -a "$LOG"

    jid=$(sbatch --parsable --array=${i}-${i} "$SLURM_SCRIPT")
    echo "$jid" >> "$JOB_IDS_FILE"

    echo "[$(date)] Submitted config $i as job $jid" | tee -a "$LOG"

    sleep 3
done

echo "============================================================" | tee -a "$LOG"
echo "All configs submitted. Waiting for remaining jobs to finish..." | tee -a "$LOG"

while true; do
    active=$(active_count)
    echo "[$(date)] Active queued jobs: $active / $MAX_ACTIVE" | tee -a "$LOG"

    if [ "$active" -eq 0 ]; then
        break
    fi

    sleep 60
done

echo "All topic modeling tasks completed at $(date)." | tee -a "$LOG"
echo "============================================================" | tee -a "$LOG"
