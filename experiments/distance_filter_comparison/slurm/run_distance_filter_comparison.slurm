#!/usr/bin/env bash
#SBATCH --job-name=distance_compare
#SBATCH --output=experiments/distance_filter_comparison/logs/%x_%j.out
#SBATCH --error=experiments/distance_filter_comparison/logs/%x_%j.err
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G

set -Eeuo pipefail

REPO_DIR="${SLURM_SUBMIT_DIR:-}"
if [[ -z "$REPO_DIR" ]]; then
  echo "ERROR: SLURM_SUBMIT_DIR is unset" >&2
  exit 1
fi
cd "$REPO_DIR"

PYTHON_BIN="${PYTHON_BIN:-python3}"
echo "hostname=$(hostname)"
echo "repo=$PWD"
echo "python=$PYTHON_BIN"
"$PYTHON_BIN" --version

"$PYTHON_BIN" experiments/distance_filter_comparison/scripts/build_distance_filter_comparison.py
"$PYTHON_BIN" experiments/distance_filter_comparison/scripts/build_deep_screening_comparison.py
"$PYTHON_BIN" experiments/distance_filter_comparison/scripts/build_filter_attribution_comparison.py
"$PYTHON_BIN" experiments/distance_filter_comparison/scripts/validate_distance_filter_comparison.py
