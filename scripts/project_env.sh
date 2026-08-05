#!/usr/bin/env bash

# Shared, relocatable environment setup for local and Slurm entry points.
# The repository is expected at <workspace>/code/weak-signals-scientific-papers.
PROJECT_ENV_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${PROJECT_ENV_DIR}/.." && pwd)}"
export WEAK_SIGNALS_ROOT="${WEAK_SIGNALS_ROOT:-$(cd -- "${PROJECT_DIR}/../.." && pwd)}"
export WEAK_SIGNALS_DATA_ROOT="${WEAK_SIGNALS_DATA_ROOT:-${WEAK_SIGNALS_ROOT}/data}"
export RAW_DATA_DIR="${RAW_DATA_DIR:-${WEAK_SIGNALS_DATA_ROOT}/raw/SOUS_ENSEMBLE_SELECTION_TOP3_TOPICS-distance}"
export PROCESSED_DATA_DIR="${PROCESSED_DATA_DIR:-${WEAK_SIGNALS_DATA_ROOT}/processed}"
export FILTERED_DIR="${FILTERED_DIR:-${PROCESSED_DATA_DIR}}"
export EMBEDDING_OUTPUT_ROOT="${EMBEDDING_OUTPUT_ROOT:-outputs/embeddings}"
export RUN_OUTPUT_ROOT="${RUN_OUTPUT_ROOT:-outputs/runs}"

RUNTIME_ENV="${WEAK_SIGNALS_RUNTIME_ENV:-${WEAK_SIGNALS_ROOT}/environment/runtime.env}"
if [[ -f "${RUNTIME_ENV}" ]]; then
    # Local cluster paths belong here and are never committed to GitLab.
    source "${RUNTIME_ENV}"
fi

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && -x "${CONDA_PREFIX}/bin/python" ]]; then
        PYTHON_BIN="${CONDA_PREFIX}/bin/python"
    else
        PYTHON_BIN="$(command -v python3 || true)"
    fi
fi
export PYTHON_BIN

export HF_HOME="${HF_HOME:-${PROJECT_DIR}/cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HOME}/sentence_transformers}"

if [[ -z "${PYTHON_BIN}" || ! -x "${PYTHON_BIN}" ]]; then
    echo "ERROR: PYTHON_BIN is not executable: ${PYTHON_BIN:-<empty>}" >&2
    return 1 2>/dev/null || exit 1
fi

# BEGIN CANONICAL EMBEDDINGS
_CANONICAL_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_CANONICAL_PROJECT_ROOT="$(cd "$_CANONICAL_REPO_ROOT/../.." && pwd)"

export CANONICAL_EMBEDDINGS_ROOT="${CANONICAL_EMBEDDINGS_ROOT:-$_CANONICAL_PROJECT_ROOT/data/reference/canonical_embeddings}"
# END CANONICAL EMBEDDINGS
