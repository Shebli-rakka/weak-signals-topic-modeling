#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"

source "$SCRIPT_DIR/project_env.sh"

ROOT="$(realpath -e "$CANONICAL_EMBEDDINGS_ROOT")"
RUNTIME_PATH="$REPO/outputs/embeddings"
PYTHON="${PYTHON:-python3}"

CANONICAL_EMBEDDINGS_ROOT="$ROOT" PYTHON="$PYTHON" \
    "$SCRIPT_DIR/check_canonical_embeddings.sh"

mkdir -p "$REPO/outputs"

if [[ -L "$RUNTIME_PATH" ]]; then
    CURRENT="$(realpath -e "$RUNTIME_PATH")"
    if [[ "$CURRENT" != "$ROOT" ]]; then
        echo "ERROR=EMBEDDINGS_LINK_POINTS_TO:$CURRENT"
        exit 1
    fi
elif [[ -e "$RUNTIME_PATH" ]]; then
    echo "ERROR=REFUSING_TO_REPLACE_EXISTING_PATH:$RUNTIME_PATH"
    exit 1
else
    ln -s "$ROOT" "$RUNTIME_PATH"
fi

echo "CANONICAL_EMBEDDINGS_ACTIVE=YES"
echo "RUNTIME_PATH=$RUNTIME_PATH"
echo "CANONICAL_ROOT=$ROOT"
