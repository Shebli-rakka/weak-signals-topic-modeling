#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/project_env.sh"
ENV_NAME="topic_modeling_gpu_py310"

cd "${PROJECT_DIR}"
module load python/anaconda3 || true

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.10
fi

CONDA_BIN="$(conda info --base)/bin/conda"
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install --upgrade pip
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install -r requirements_topic_modeling.txt
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip check
"${CONDA_BIN}" run -n "${ENV_NAME}" python - <<'PY'
import sys
print(sys.executable)
for name in ["torch", "sentence_transformers", "transformers", "umap", "hdbscan"]:
    mod = __import__(name)
    print(name, getattr(mod, "__version__", "version unavailable"))
PY
