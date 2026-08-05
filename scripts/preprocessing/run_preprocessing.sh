#!/usr/bin/env bash
set -euo pipefail

REPOSITORY_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CONFIG_FILE="${PREPROCESSING_CONFIG:-${REPOSITORY_ROOT}/configs/preprocessing.env}"

if [[ -f "${CONFIG_FILE}" ]]; then
  # shellcheck disable=SC1090
  source "${CONFIG_FILE}"
fi

ACTION="${1:-all}"
INPUT_DIR="${PREPROCESSING_INPUT_DIR:-}"
OUTPUT_DIR="${PREPROCESSING_OUTPUT_DIR:-${REPOSITORY_ROOT}/results/preprocessing}"
PYTHON_BIN="${PREPROCESSING_PYTHON:-python3}"
TOPICS="${PREPROCESSING_TOPICS:-T10320,T11273,T10211}"
APPLY_DISTANCE_FILTER="${PREPROCESSING_APPLY_DISTANCE_FILTER:-true}"
DISTANCE_THRESHOLD="${PREPROCESSING_DISTANCE_THRESHOLD:-0.1}"
MIN_YEAR="${PREPROCESSING_MIN_YEAR:-1980}"
MIN_WORDS="${PREPROCESSING_MIN_WORDS:-20}"
UPPER_QUANTILE="${PREPROCESSING_UPPER_QUANTILE:-0.995}"
REQUIRE_ENGLISH="${PREPROCESSING_REQUIRE_ENGLISH:-true}"

if [[ "${OUTPUT_DIR}" != /* ]]; then
  OUTPUT_DIR="${REPOSITORY_ROOT}/${OUTPUT_DIR}"
fi

run_filtering() {
  if [[ -z "${INPUT_DIR}" ]]; then
    echo "Set PREPROCESSING_INPUT_DIR or create configs/preprocessing.env" >&2
    exit 2
  fi
  "${PYTHON_BIN}" "${REPOSITORY_ROOT}/scripts/preprocessing/filter_separate_topics.py" \
    --input-dir "${INPUT_DIR}" \
    --output-dir "${OUTPUT_DIR}" \
    --apply-distance-filter "${APPLY_DISTANCE_FILTER}" \
    --distance-threshold "${DISTANCE_THRESHOLD}" \
    --min-year "${MIN_YEAR}" \
    --min-words "${MIN_WORDS}" \
    --upper-quantile "${UPPER_QUANTILE}" \
    --require-english "${REQUIRE_ENGLISH}" \
    --topics "${TOPICS}"
}

run_figures() {
  "${PYTHON_BIN}" "${REPOSITORY_ROOT}/scripts/preprocessing/make_separate_topics_figures.py" \
    --output-dir "${OUTPUT_DIR}" \
    --topics "${TOPICS}"
}

case "${ACTION}" in
  filter)
    run_filtering
    ;;
  figures)
    run_figures
    ;;
  all)
    run_filtering
    run_figures
    ;;
  *)
    echo "Usage: $0 [filter|figures|all]" >&2
    exit 2
    ;;
esac
