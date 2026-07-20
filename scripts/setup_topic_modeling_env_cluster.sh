#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
ENV_NAME="topic_modeling_gpu_py310"

cd "${PROJECT_DIR}"
module load python/anaconda3 || true

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -y -n "${ENV_NAME}" python=3.10
fi

CONDA_BIN="$(conda info --base)/bin/conda"
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install --upgrade pip
"${CONDA_BIN}" run -n "${ENV_NAME}" python -m pip install -r requirements_topic_modeling.txt
"${CONDA_BIN}" run -n "${ENV_NAME}" python - <<'PY'
import sys
print(sys.executable)
for name in ["torch", "sentence_transformers", "transformers", "umap", "hdbscan"]:
    mod = __import__(name)
    print(name, getattr(mod, "__version__", "version unavailable"))
PY
