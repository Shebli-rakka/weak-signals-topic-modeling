#!/usr/bin/env bash
#SBATCH --job-name=topic_model_chunks
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=1-00:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --array=0-26%3

set -Eeuo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-}"

if [[ -z "$REPO_DIR" || ! -f "$REPO_DIR/scripts/project_env.sh" ]]; then
    echo "ERROR: repository root unavailable" >&2
    echo "SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-<unset>}" >&2
    exit 1
fi

export PROJECT_DIR="$REPO_DIR"
source "$PROJECT_DIR/scripts/project_env.sh"
cd "$PROJECT_DIR"

IDS_FILE="$PROJECT_DIR/configs/remaining_config_ids_no_distance_filter.txt"
CHUNK_SIZE=20

[[ -f "$IDS_FILE" ]] || {
    echo "ERROR: missing configuration list: $IDS_FILE" >&2
    exit 1
}

mapfile -t CONFIG_IDS < "$IDS_FILE"

TOTAL="${#CONFIG_IDS[@]}"
START=$((SLURM_ARRAY_TASK_ID * CHUNK_SIZE))
STOP=$((START + CHUNK_SIZE))

if (( STOP > TOTAL )); then
    STOP="$TOTAL"
fi

if (( START >= TOTAL )); then
    echo "No configuration assigned to chunk $SLURM_ARRAY_TASK_ID"
    exit 0
fi

extra_args=()
if [[ -n "${TM_EXTRA_ARGS:-}" ]]; then
    read -r -a extra_args <<< "$TM_EXTRA_ARGS"
fi

echo "hostname=$(hostname)"
echo "project_dir=$PROJECT_DIR"
echo "python_bin=$PYTHON_BIN"
echo "chunk_id=$SLURM_ARRAY_TASK_ID"
echo "chunk_start_position=$START"
echo "chunk_stop_position=$STOP"
echo "chunk_configuration_count=$((STOP - START))"

"$PYTHON_BIN" --version

for ((POSITION=START; POSITION<STOP; POSITION++)); do
    CONFIG_ID="${CONFIG_IDS[$POSITION]}"
    STARTED_AT=$(date --iso-8601=seconds)
    START_SECONDS=$(date +%s)

    echo
    echo "============================================================"
    echo "CONFIG_START id=$CONFIG_ID position=$POSITION time=$STARTED_AT"
    echo "============================================================"

    "$PYTHON_BIN" scripts/pipeline/run_topic_modeling_config.py \
        --task-id "$CONFIG_ID" \
        "${extra_args[@]}"

    END_SECONDS=$(date +%s)

    echo "CONFIG_DONE id=$CONFIG_ID seconds=$((END_SECONDS - START_SECONDS))"
done

echo
echo "CHUNK_COMPLETED id=$SLURM_ARRAY_TASK_ID configurations=$((STOP - START))"
