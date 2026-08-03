#!/usr/bin/env bash
set -Eeuo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROJECT_ROOT="$(cd "$REPO/../.." && pwd)"

ROOT="${CANONICAL_EMBEDDINGS_ROOT:-$PROJECT_ROOT/data/reference/canonical_embeddings}"
PYTHON="${PYTHON:-python3}"

exec "$PYTHON" "$REPO/scripts/validate_canonical_embeddings.py" \
    --root "$ROOT" \
    --manifest "$REPO/provenance/canonical_embeddings_sha256.tsv"
