#!/usr/bin/env bash

# Shared, relocatable environment setup for local and Slurm entry points.
# Callers may override PROJECT_DIR, PYTHON_BIN, FILTERED_DIR, or cache paths.
PROJECT_ENV_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export PROJECT_DIR="${PROJECT_DIR:-$(cd -- "${PROJECT_ENV_DIR}/.." && pwd)}"
export PYTHON_BIN="${PYTHON_BIN:-$(command -v python3)}"
export FILTERED_DIR="${FILTERED_DIR:-${PROJECT_DIR}/../02_SEPARATE_TOPIC_ANALYSIS/outputs/by_topic}"
export HF_HOME="${HF_HOME:-${PROJECT_DIR}/cache/huggingface}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}}"
export SENTENCE_TRANSFORMERS_HOME="${SENTENCE_TRANSFORMERS_HOME:-${HF_HOME}/sentence_transformers}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
    echo "ERROR: PYTHON_BIN is not executable: ${PYTHON_BIN}" >&2
    return 1 2>/dev/null || exit 1
fi
