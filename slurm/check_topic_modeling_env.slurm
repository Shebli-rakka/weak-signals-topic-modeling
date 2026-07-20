#!/usr/bin/env bash
#SBATCH --job-name=check_topic_modeling_env
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
PROJECT_DIR="/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING"
PYTHON_BIN="/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python"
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
