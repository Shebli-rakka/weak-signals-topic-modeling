#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/project_env.sh"

EXPECTED_PROJECT_DIR="${NO_DISTANCE_PROJECT_DIR:-/home/zve/weak-signals/experiments/no_distance_filter/code/weak-signals-scientific-papers}"
EXPECTED_EXPERIMENT_ROOT="${NO_DISTANCE_EXPERIMENT_ROOT:-/home/zve/weak-signals/experiments/no_distance_filter}"
EXPECTED_PROCESSED_DIR="${NO_DISTANCE_PROCESSED_DIR:-${EXPECTED_EXPERIMENT_ROOT}/data/processed}"
EXPECTED_PYTHON="${NO_DISTANCE_PYTHON:-/home/shebli/.conda/envs/weak_signals/bin/python}"

usage() {
    cat <<'EOF'
Usage:
  bash scripts/launch_no_distance_experiment_cluster.sh --submit
  bash scripts/launch_no_distance_experiment_cluster.sh --resume

--submit requires empty verified-recompute output roots.
--resume requires the same code, grids, and three input-dataset SHA-256 hashes
recorded by an earlier invocation.

The job chain is: environment check -> model download -> 27 embeddings ->
three topic pilots -> full 540 grid -> final collection and figures.
EOF
}

MODE=""
case "${1:-}" in
    --submit) MODE="submit" ;;
    --resume) MODE="resume" ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -eq 1 ]] || { usage >&2; exit 2; }

fail() {
    echo "ERROR=$*" >&2
    exit 1
}

command -v git >/dev/null || fail "git is unavailable"
command -v sbatch >/dev/null || fail "sbatch is unavailable"
[[ -x "${EXPECTED_PYTHON}" ]] || fail "expected Python is not executable: ${EXPECTED_PYTHON}"
[[ "$(realpath "${PROJECT_DIR}")" == "$(realpath "${EXPECTED_PROJECT_DIR}")" ]] \
    || fail "wrong project directory: ${PROJECT_DIR}"
[[ "$(realpath "${WEAK_SIGNALS_ROOT}")" == "$(realpath "${EXPECTED_EXPERIMENT_ROOT}")" ]] \
    || fail "wrong experiment root: ${WEAK_SIGNALS_ROOT}"
[[ "$(realpath "${FILTERED_DIR}")" == "$(realpath "${EXPECTED_PROCESSED_DIR}")" ]] \
    || fail "FILTERED_DIR is not the isolated processed-data directory: ${FILTERED_DIR}"
[[ "$(realpath "${PYTHON_BIN}")" == "$(realpath "${EXPECTED_PYTHON}")" ]] \
    || fail "PYTHON_BIN does not match the verified environment: ${PYTHON_BIN}"

cd "${PROJECT_DIR}"
[[ "$(git branch --show-current)" == "experiment/no-distance-filter" ]] \
    || fail "wrong Git branch"
[[ -z "$(git status --porcelain)" ]] || fail "Git worktree is not clean"

PREPROCESSING_CONFIG="${PROJECT_DIR}/configs/preprocessing.env"
[[ -f "${PREPROCESSING_CONFIG}" ]] || fail "missing ${PREPROCESSING_CONFIG}"
set -a
# shellcheck disable=SC1090
source "${PREPROCESSING_CONFIG}"
set +a

[[ "$(realpath "${PREPROCESSING_INPUT_DIR}")" == \
    "$(realpath /home/zve/weak-signals/data/raw/SOUS_ENSEMBLE_SELECTION_TOP3_TOPICS-distance)" ]] \
    || fail "unexpected preprocessing input root"
[[ "$(realpath "${PREPROCESSING_OUTPUT_DIR}")" == "$(realpath "${EXPECTED_PROCESSED_DIR}")" ]] \
    || fail "unexpected preprocessing output root"
[[ "$(realpath "${PREPROCESSING_PYTHON}")" == "$(realpath "${EXPECTED_PYTHON}")" ]] \
    || fail "unexpected preprocessing Python"
[[ "${PREPROCESSING_TOPICS}" == "T10320,T11273,T10211" ]] \
    || fail "unexpected topic selection"
[[ "${PREPROCESSING_APPLY_DISTANCE_FILTER,,}" == "false" ]] \
    || fail "distance filter is not disabled"
[[ "${PREPROCESSING_DISTANCE_THRESHOLD}" == "0.1" ]] \
    || fail "reference distance threshold changed"
[[ "${PREPROCESSING_MIN_YEAR}" == "1980" ]] || fail "minimum year changed"
[[ "${PREPROCESSING_MIN_WORDS}" == "20" ]] || fail "minimum words changed"
[[ "${PREPROCESSING_UPPER_QUANTILE}" == "0.995" ]] || fail "upper quantile changed"
[[ "${PREPROCESSING_REQUIRE_ENGLISH,,}" == "true" ]] || fail "English filter changed"

"${PYTHON_BIN}" scripts/preprocessing/validate_preprocessing_outputs.py \
    "${FILTERED_DIR}" --mode no-distance-filter

export EMBEDDING_OUTPUT_ROOT="${EMBEDDING_OUTPUT_ROOT_VERIFIED:-outputs/verified_recompute/embeddings}"
export RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT_VERIFIED:-outputs/verified_recompute/runs}"

"${PYTHON_BIN}" scripts/pipeline/build_embedding_tasks.py
"${PYTHON_BIN}" scripts/pipeline/build_experiment_grid.py
git diff --exit-code -- configs/embedding_tasks.csv configs/experiment_grid.csv \
    >/dev/null || fail "generated grids differ from the committed experiment grids"

MANIFEST_PATH="${PROJECT_DIR}/outputs/reports/no_distance_launch_manifest.json"
mkdir -p "$(dirname "${MANIFEST_PATH}")" logs
export NO_DISTANCE_LAUNCH_MODE="${MODE}"
export NO_DISTANCE_LAUNCH_MANIFEST="${MANIFEST_PATH}"

"${PYTHON_BIN}" - <<'PY'
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

project = Path(os.environ["PROJECT_DIR"]).resolve()
processed = Path(os.environ["FILTERED_DIR"]).resolve()
embedding_root = Path(os.environ["EMBEDDING_OUTPUT_ROOT"])
run_root = Path(os.environ["RUN_OUTPUT_ROOT"])
canonical = Path(os.environ["CANONICAL_EMBEDDINGS_ROOT"]).resolve()
mode = os.environ["NO_DISTANCE_LAUNCH_MODE"]
manifest_path = Path(os.environ["NO_DISTANCE_LAUNCH_MANIFEST"])


def resolve(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project / path).resolve()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


embedding_tasks_path = project / "configs/embedding_tasks.csv"
experiment_grid_path = project / "configs/experiment_grid.csv"
tasks = read_csv(embedding_tasks_path)
grid = read_csv(experiment_grid_path)
expected_topics = {"T10320", "T11273", "T10211"}
if len(tasks) != 27 or {int(row["task_id"]) for row in tasks} != set(range(27)):
    raise SystemExit("ERROR=embedding task inventory is not exactly 0..26")
if len(grid) != 540 or {int(row["config_id"]) for row in grid} != set(range(540)):
    raise SystemExit("ERROR=experiment grid is not exactly 0..539")
if {row["topic_id"] for row in tasks} != expected_topics:
    raise SystemExit("ERROR=embedding task topics changed")
if {row["topic_id"] for row in grid} != expected_topics:
    raise SystemExit("ERROR=experiment grid topics changed")

dataset_paths = sorted({resolve(row["input_dataset_path"]) for row in tasks})
if len(dataset_paths) != 3:
    raise SystemExit("ERROR=expected exactly three input datasets")
for path in dataset_paths:
    if not path.is_file() or processed not in path.parents:
        raise SystemExit(f"ERROR=invalid experiment dataset path: {path}")

resolved_embedding_root = resolve(embedding_root)
resolved_run_root = resolve(run_root)
if resolved_embedding_root == canonical or canonical in resolved_embedding_root.parents:
    raise SystemExit("ERROR=verified embeddings overlap canonical historical embeddings")
if resolved_embedding_root == resolved_run_root:
    raise SystemExit("ERROR=embedding and run output roots overlap")

for rows, field, expected_root in (
    (tasks, "embedding_output_dir", resolved_embedding_root),
    (grid, "embedding_output_dir", resolved_embedding_root),
    (grid, "run_output_dir", resolved_run_root),
):
    if any(expected_root not in resolve(row[field]).parents for row in rows):
        raise SystemExit(f"ERROR={field} escapes the verified output root")

code_commit = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=project, text=True
).strip()
stable = {
    "experiment": "no-distance-filter",
    "code_commit": code_commit,
    "preprocessing_contract_sha256": sha256(
        processed / "reports/preprocessing_contract.json"
    ),
    "embedding_tasks_sha256": sha256(embedding_tasks_path),
    "experiment_grid_sha256": sha256(experiment_grid_path),
    "embedding_output_root": str(resolved_embedding_root),
    "run_output_root": str(resolved_run_root),
    "datasets": [
        {
            "path": str(path),
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path),
        }
        for path in dataset_paths
    ],
}

def nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())

if mode == "submit":
    if nonempty(resolved_embedding_root) or nonempty(resolved_run_root):
        raise SystemExit(
            "ERROR=verified output roots are not empty; use --resume only for "
            "this exact manifest"
        )
    payload = {
        **stable,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
else:
    if not manifest_path.is_file():
        raise SystemExit("ERROR=cannot resume without the prior launch manifest")
    existing = json.loads(manifest_path.read_text(encoding="utf-8"))
    observed = {key: existing.get(key) for key in stable}
    if observed != stable:
        raise SystemExit(
            "ERROR=resume refused because code, grids, contract, paths, or "
            "dataset hashes changed"
        )

print(f"INPUT_MANIFEST={manifest_path}")
for item in stable["datasets"]:
    print(f"DATASET_SHA256={item['sha256']} {item['path']}")
PY

check_job_raw=$(sbatch --parsable slurm/check_topic_modeling_env.slurm)
check_job="${check_job_raw%%;*}"
download_job_raw=$(
    sbatch --parsable --dependency="afterok:${check_job}" \
        slurm/download_embedding_models_cluster.slurm
)
download_job="${download_job_raw%%;*}"
embed_job_raw=$(
    sbatch --parsable --dependency="afterok:${download_job}" \
        slurm/run_embeddings_array_cluster.slurm
)
embed_job="${embed_job_raw%%;*}"
pilot_job_raw=$(
    sbatch --parsable --dependency="afterok:${embed_job}" \
        --array=0,180,360 slurm/run_topic_modeling_array_cluster.slurm
)
pilot_job="${pilot_job_raw%%;*}"
full_job_raw=$(
    sbatch --parsable --dependency="afterok:${pilot_job}" \
        --array=0-539%3 slurm/run_topic_modeling_array_cluster.slurm
)
full_job="${full_job_raw%%;*}"
collect_job_raw=$(
    sbatch --parsable --dependency="afterok:${full_job}" \
        slurm/collect_and_figures_cluster.slurm
)
collect_job="${collect_job_raw%%;*}"

echo "NO_DISTANCE_PIPELINE_SUBMITTED=YES"
echo "check_job=${check_job}"
echo "download_job=${download_job}"
echo "embedding_array_job=${embed_job}"
echo "pilot_array_job=${pilot_job}"
echo "full_540_array_job=${full_job}"
echo "collection_job=${collect_job}"
echo "monitor=squeue -j ${check_job},${download_job},${embed_job},${pilot_job},${full_job},${collect_job}"
