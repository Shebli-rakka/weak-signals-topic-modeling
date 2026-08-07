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
#SBATCH --array=0-107%3
#SBATCH --requeue

set -euo pipefail

SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"

cd "$PROJECT_DIR"

CHUNK_SIZE=5
TOTAL_TASKS=$(
    "$PYTHON_BIN" - <<'PY'
import pandas as pd

grid = pd.read_csv("configs/experiment_grid.csv")
expected_ids = set(range(540))
ids = pd.to_numeric(grid.get("config_id"), errors="coerce")
required = {
    "config_id",
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "run_output_dir",
}
missing = sorted(required - set(grid.columns))
valid = (
    not missing
    and len(grid) == 540
    and not ids.isna().any()
    and not ids.duplicated().any()
    and set(ids.astype(int)) == expected_ids
    and set(pd.to_numeric(grid["umap_dim"]).astype(int)) == {2, 5, 10, 20, 30}
    and set(pd.to_numeric(grid["alignment_threshold"]).astype(float)) == {0.5, 0.7}
    and set(
        zip(
            pd.to_numeric(grid["hdbscan_min_cluster_size"]).astype(int),
            pd.to_numeric(grid["hdbscan_min_samples"]).astype(int),
        )
    ) == {(5, 5), (10, 10)}
)
if not valid:
    raise SystemExit(
        "Invalid scientific experiment grid; expected 540 unique configs "
        "with IDs 0..539 and the final parameter domains. "
        f"Missing columns: {missing}"
    )
print(len(grid))
PY
)

CHUNK_ID="${SLURM_ARRAY_TASK_ID:?Missing SLURM_ARRAY_TASK_ID}"

START=$((CHUNK_ID * CHUNK_SIZE))
if [ "$START" -ge "$TOTAL_TASKS" ]; then
    echo "Chunk ID $CHUNK_ID is outside the valid range 0..$(((TOTAL_TASKS - 1) / CHUNK_SIZE))" >&2
    exit 2
fi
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
echo "Extra args : ${TM_EXTRA_ARGS:-}"
echo "============================================================"

extra_args=()
if [[ -n "${TM_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "${TM_EXTRA_ARGS}"
fi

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
grid = pd.read_csv("configs/experiment_grid.csv")
row = grid.loc[pd.to_numeric(grid["config_id"]) == config_id].iloc[0]
run_dir = Path(str(row["run_output_dir"]))
summary_path = run_dir / "topic_modeling_summary.csv"
if not summary_path.is_file():
    print("MISSING")
    raise SystemExit
summary = pd.read_csv(summary_path)
done = (
    len(summary) == 1
    and "config_id" in summary.columns
    and int(summary["config_id"].iloc[0]) == config_id
    and str(summary.get("model_revision", pd.Series([""])).iloc[0])
    == str(row["model_revision"])
    and str(
        summary.get(
            "embedding_model_revision_resolved",
            pd.Series([""]),
        ).iloc[0]
    )
    == str(row["model_revision"])
)
print("DONE" if done else "MISSING")
PY
    )

    if [ "$IS_DONE" = "DONE" ]; then
        echo "Config $CONFIG_ID already completed. Skipping."
        continue
    fi

    echo "Running config $CONFIG_ID"
    "$PYTHON_BIN" scripts/pipeline/run_topic_modeling_config.py \
        --config-id "$CONFIG_ID" "${extra_args[@]}"

    echo "Finished config $CONFIG_ID at $(date)"
done

echo
echo "============================================================"
echo "Chunk $CHUNK_ID finished at $(date)"
echo "============================================================"
