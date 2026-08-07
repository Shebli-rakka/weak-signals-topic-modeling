#!/usr/bin/env bash
#SBATCH --job-name=check_preprocessing
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G

REPOSITORY_ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
source "${REPOSITORY_ROOT}/scripts/project_env.sh"
cd "${PROJECT_DIR}"

set -euo pipefail

REPOSITORY_ROOT="${PREPROCESSING_REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
PYTHON_BIN="${PREPROCESSING_PYTHON:-${PYTHON_BIN}}"

cd "${REPOSITORY_ROOT}"
module load python/anaconda3 || true

"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import importlib
for name in ["pandas", "pyarrow", "matplotlib", "numpy", "langdetect"]:
    module = importlib.import_module(name)
    print(f"OK {name}: {getattr(module, '__version__', 'version unavailable')}")
PY
"${PYTHON_BIN}" -m py_compile \
  scripts/preprocessing/filter_separate_topics.py \
  scripts/preprocessing/make_separate_topics_figures.py \
  scripts/preprocessing/validate_preprocessing_outputs.py
