#!/usr/bin/env bash
#SBATCH --job-name=topic_chunk5
#SBATCH --partition=convergence
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=1-00:00:00
#SBATCH --output=logs/topic_chunk5_%A_%a.out
#SBATCH --error=logs/topic_chunk5_%A_%a.err
#SBATCH --requeue

set -euo pipefail

PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"

cd "$PROJECT_DIR"

CHUNK_SIZE=5
TOTAL_TASKS=324

CHUNK_ID="${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}"

START=$((CHUNK_ID * CHUNK_SIZE))
END=$((START + CHUNK_SIZE - 1))

if [ "$END" -ge "$TOTAL_TASKS" ]; then
    END=$((TOTAL_TASKS - 1))
fi

echo "============================================================"
echo "Topic modeling chunk job"
echo "Date       : $(date)"
echo "Host       : $(hostname)"
echo "Chunk ID   : $CHUNK_ID"
echo "Configs    : $START to $END"
echo "Project    : $PROJECT_DIR"
echo "============================================================"

for CONFIG_ID in $(seq "$START" "$END"); do
    echo
    echo "------------------------------------------------------------"
    echo "Checking config $CONFIG_ID"
    echo "------------------------------------------------------------"

    IS_DONE=$(
        "$PYTHON_BIN" - "$CONFIG_ID" <<'PY'
import sys
import pandas as pd
from pathlib import Path

config_id = int(sys.argv[1])

for p in Path("outputs/runs").rglob("topic_modeling_summary.csv"):
    try:
        df = pd.read_csv(p)
        if "config_id" in df.columns and len(df) > 0:
            if int(df["config_id"].iloc[0]) == config_id:
                print("DONE")
                raise SystemExit
    except SystemExit:
        raise
    except Exception:
        pass

print("MISSING")
PY
    )

    if [ "$IS_DONE" = "DONE" ]; then
        echo "Config $CONFIG_ID already completed. Skipping."
        continue
    fi

    echo "Running config $CONFIG_ID"
    "$PYTHON_BIN" scripts/run_topic_modeling_config.py --config-id "$CONFIG_ID"

    echo "Finished config $CONFIG_ID at $(date)"
done

echo
echo "============================================================"
echo "Chunk $CHUNK_ID finished at $(date)"
echo "============================================================"
