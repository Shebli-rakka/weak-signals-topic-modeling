#!/usr/bin/env bash
#SBATCH --job-name=check_topic_modeling_env
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_DIR}/../scripts/project_env.sh"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "PYTHON_BIN=${PYTHON_BIN}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import importlib
for name in ["pandas","pyarrow","numpy","sklearn","sentence_transformers","transformers","torch","umap","hdbscan","matplotlib","yaml"]:
    mod = importlib.import_module(name)
    print("OK", name, getattr(mod, "__version__", "version unavailable"))
PY
"${PYTHON_BIN}" -m py_compile scripts/*.py
