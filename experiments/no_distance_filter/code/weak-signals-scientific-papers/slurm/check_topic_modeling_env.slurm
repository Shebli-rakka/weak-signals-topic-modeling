#!/usr/bin/env bash
#SBATCH --job-name=check_topic_modeling_env
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G

set -euo pipefail
SLURM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "${SLURM_SUBMIT_DIR:?SLURM_SUBMIT_DIR is not set}/scripts/project_env.sh"
cd "${PROJECT_DIR}"
echo "hostname: $(hostname)"
echo "pwd: $(pwd)"
echo "PYTHON_BIN=${PYTHON_BIN}"
"${PYTHON_BIN}" --version
"${PYTHON_BIN}" - <<'PY'
import importlib
import importlib.metadata
from pathlib import Path

requirements = Path("requirements_topic_modeling.txt")
if not requirements.is_file():
    raise SystemExit(f"Missing requirements file: {requirements}")

for raw_line in requirements.read_text(encoding="utf-8").splitlines():
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    if "==" not in line:
        raise SystemExit(f"Requirement is not exactly pinned: {line}")
    distribution, expected = line.split("==", 1)
    actual = importlib.metadata.version(distribution)
    if actual != expected:
        raise SystemExit(
            f"Version mismatch for {distribution}: "
            f"expected {expected}, found {actual}"
        )
    print("PIN OK", distribution, actual)

for name in ["pandas","pyarrow","numpy","sklearn","sentence_transformers","transformers","torch","umap","hdbscan","matplotlib","yaml"]:
    mod = importlib.import_module(name)
    print("OK", name, getattr(mod, "__version__", "version unavailable"))
PY
"${PYTHON_BIN}" -m pip check
mapfile -d '' PYTHON_SCRIPTS < <(
    find scripts -type f -name '*.py' -print0
)

if [ "${#PYTHON_SCRIPTS[@]}" -eq 0 ]; then
    echo "ERROR: no Python scripts found under scripts/" >&2
    exit 1
fi

echo "Compiling ${#PYTHON_SCRIPTS[@]} Python scripts recursively"
"${PYTHON_BIN}" -m py_compile "${PYTHON_SCRIPTS[@]}"
