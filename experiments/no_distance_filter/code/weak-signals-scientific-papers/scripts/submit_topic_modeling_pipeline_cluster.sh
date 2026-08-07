#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/project_env.sh"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/submit_topic_modeling_pipeline_cluster.sh --mode historical-reuse
  bash scripts/submit_topic_modeling_pipeline_cluster.sh --mode verified-recompute

historical-reuse
  Validate and reuse the imported historical embeddings and all 540 archived
  runs. No embedding or topic-model run is recomputed. If a run is missing,
  the collection job fails instead of mixing unknown historical revisions with
  the pinned future baseline.

verified-recompute
  Compute embeddings and all topic-model runs with the immutable revisions in
  configs/embedding_models.yaml. Outputs are written below
  outputs/verified_recompute by default, separate from historical artifacts.
EOF
}

MODE="${TOPIC_MODELING_MODE:-}"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            [[ $# -ge 2 ]] || { usage >&2; exit 2; }
            MODE="$2"
            shift 2
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR=UNKNOWN_ARGUMENT:$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

case "$MODE" in
    historical-reuse|verified-recompute) ;;
    *)
        echo "ERROR=EXPLICIT_TOPIC_MODELING_MODE_REQUIRED" >&2
        usage >&2
        exit 2
        ;;
esac

cd "${PROJECT_DIR}"
mkdir -p logs outputs/reports

if [[ "$MODE" == "historical-reuse" ]]; then
    export EMBEDDING_OUTPUT_ROOT="outputs/embeddings"
    export RUN_OUTPUT_ROOT="outputs/runs"

    "${SCRIPT_DIR}/activate_canonical_embeddings.sh"
    "${PYTHON_BIN}" scripts/pipeline/build_embedding_tasks.py
    "${PYTHON_BIN}" scripts/pipeline/build_experiment_grid.py

    echo "TOPIC_MODELING_MODE=historical-reuse"
    echo "HISTORICAL_EMBEDDING_RECOMPUTATION=DISABLED"
    echo "HISTORICAL_RUN_RECOMPUTATION=DISABLED"
    echo "Submitting environment check..."
    check_job=$(sbatch --parsable slurm/check_topic_modeling_env.slurm)
    echo "check_job=${check_job}"
    fig_job=$(
        sbatch --parsable --dependency="afterok:${check_job}" \
            slurm/collect_and_figures_cluster.slurm
    )
    echo "fig_job=${fig_job}"
    exit 0
fi

export EMBEDDING_OUTPUT_ROOT="${EMBEDDING_OUTPUT_ROOT_VERIFIED:-outputs/verified_recompute/embeddings}"
export RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT_VERIFIED:-outputs/verified_recompute/runs}"

"${PYTHON_BIN}" - <<'PY'
import os
from pathlib import Path

project = Path(os.environ["PROJECT_DIR"]).resolve()
canonical = Path(os.environ["CANONICAL_EMBEDDINGS_ROOT"]).resolve()
configured = Path(os.environ["EMBEDDING_OUTPUT_ROOT"])
output = (project / configured).resolve() if not configured.is_absolute() else configured.resolve()
if output == canonical or canonical in output.parents:
    raise SystemExit(
        "ERROR=VERIFIED_OUTPUT_OVERLAPS_HISTORICAL_CANONICAL_EMBEDDINGS"
    )
PY

"${PYTHON_BIN}" scripts/pipeline/build_embedding_tasks.py
"${PYTHON_BIN}" scripts/pipeline/build_experiment_grid.py

echo "TOPIC_MODELING_MODE=verified-recompute"
echo "EMBEDDING_OUTPUT_ROOT=${EMBEDDING_OUTPUT_ROOT}"
echo "RUN_OUTPUT_ROOT=${RUN_OUTPUT_ROOT}"
echo "Submitting environment check..."
check_job=$(sbatch --parsable slurm/check_topic_modeling_env.slurm)
echo "check_job=${check_job}"
download_job=$(
    sbatch --parsable --dependency="afterok:${check_job}" \
        slurm/download_embedding_models_cluster.slurm
)
echo "download_job=${download_job}"
embed_job=$(
    sbatch --parsable --dependency="afterok:${download_job}" \
        slurm/run_embeddings_array_cluster.slurm
)
echo "embed_job=${embed_job}"
tm_job=$(
    sbatch --parsable --dependency="afterok:${embed_job}" \
        slurm/run_topic_modeling_array_cluster.slurm
)
echo "tm_job=${tm_job}"
fig_job=$(
    sbatch --parsable --dependency="afterok:${tm_job}" \
        slurm/collect_and_figures_cluster.slurm
)
echo "fig_job=${fig_job}"
