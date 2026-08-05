#!/usr/bin/env bash
set -Eeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"

source "$SCRIPT_DIR/project_env.sh"

ROOT="$(realpath -e "$CANONICAL_EMBEDDINGS_ROOT")"
RUNTIME_PATH="$REPO/outputs/embeddings"
PYTHON="${PYTHON:-python3}"
RELATIVE_ROOT="$(realpath --relative-to="$(dirname "$RUNTIME_PATH")" "$ROOT")"

CANONICAL_EMBEDDINGS_ROOT="$ROOT" PYTHON="$PYTHON" \
    "$SCRIPT_DIR/check_canonical_embeddings.sh"

mkdir -p "$REPO/outputs"

if [[ -L "$RUNTIME_PATH" ]]; then
    CURRENT_TARGET="$(readlink "$RUNTIME_PATH")"
    if [[ "$CURRENT_TARGET" = /* ]]; then
        rm -- "$RUNTIME_PATH"
        ln -s "$RELATIVE_ROOT" "$RUNTIME_PATH"
    elif CURRENT="$(realpath -e "$RUNTIME_PATH" 2>/dev/null)"; then
        if [[ "$CURRENT" != "$ROOT" ]]; then
            echo "ERROR=EMBEDDINGS_LINK_POINTS_TO:$CURRENT"
            exit 1
        fi
        if [[ "$CURRENT_TARGET" != "$RELATIVE_ROOT" ]]; then
            rm -- "$RUNTIME_PATH"
            ln -s "$RELATIVE_ROOT" "$RUNTIME_PATH"
        fi
    else
        echo "ERROR=BROKEN_RELATIVE_EMBEDDINGS_LINK:$CURRENT_TARGET"
        exit 1
    fi
elif [[ -e "$RUNTIME_PATH" ]]; then
    echo "ERROR=REFUSING_TO_REPLACE_EXISTING_PATH:$RUNTIME_PATH"
    exit 1
else
    ln -s "$RELATIVE_ROOT" "$RUNTIME_PATH"
fi

echo "CANONICAL_EMBEDDINGS_ACTIVE=YES"
echo "RUNTIME_PATH=$RUNTIME_PATH"
echo "CANONICAL_ROOT=$ROOT"
echo "LINK_TARGET=$(readlink "$RUNTIME_PATH")"
