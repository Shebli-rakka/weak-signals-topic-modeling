#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import (
    ID_CANDIDATES,
    PROJECT_DIR,
    TEXT_CANDIDATES,
    TITLE_CANDIDATES,
    ensure_dir,
    first_existing,
    load_models,
    write_json,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_task(task_id: int) -> dict:
    df = pd.read_csv(PROJECT_DIR / "configs/embedding_tasks.csv")
    return df.loc[df["task_id"] == task_id].iloc[0].to_dict()


def find_task(topic_slug: str, model_slug: str) -> dict:
    df = pd.read_csv(PROJECT_DIR / "configs/embedding_tasks.csv")
    rows = df[(df["topic_slug"] == topic_slug) & (df["model_slug"] == model_slug)]
    if rows.empty:
        raise ValueError(f"No embedding task for topic={topic_slug} model={model_slug}")
    return rows.iloc[0].to_dict()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--topic-slug")
    parser.add_argument("--model-slug")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    task = read_task(args.task_id) if args.task_id is not None else find_task(args.topic_slug, args.model_slug)
    model = next(m for m in load_models() if m["model_slug"] == task["model_slug"])
    requested_revision = str(model["revision"])
    if str(task.get("model_revision", "")) != requested_revision:
        raise ValueError(
            "Embedding task model_revision does not match "
            f"configs/embedding_models.yaml for {model['model_slug']}"
        )
    input_dataset_path = Path(task["input_dataset_path"])
    input_dataset_sha256 = sha256_file(input_dataset_path)
    input_dataset_size_bytes = input_dataset_path.stat().st_size
    out_dir = Path(task["embedding_output_dir"])
    protected_historical_roots = []
    canonical_root_text = os.environ.get("CANONICAL_EMBEDDINGS_ROOT")
    if canonical_root_text:
        protected_historical_roots.append(
            Path(canonical_root_text).expanduser().resolve()
        )
    historical_runtime = PROJECT_DIR / "outputs/embeddings"
    if historical_runtime.is_symlink():
        protected_historical_roots.append(historical_runtime.resolve())
    resolved_output = out_dir.resolve()
    for historical_root in protected_historical_roots:
        if (
            resolved_output == historical_root
            or historical_root in resolved_output.parents
        ):
            raise ValueError(
                "Refusing to write into the historical canonical embeddings. "
                "Use the historical-reuse pipeline mode, or set "
                "EMBEDDING_OUTPUT_ROOT to a separate directory for a "
                "verified recomputation."
            )
    out_dir = ensure_dir(out_dir)
    emb_path = out_dir / "embeddings.npy"
    if emb_path.exists() and not args.overwrite:
        metadata_path = out_dir / "embedding_metadata.json"
        if not metadata_path.is_file():
            raise ValueError(
                f"Embeddings exist without revision metadata: {emb_path}. "
                "Use --overwrite to rebuild them from the pinned revision."
            )
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
        existing_requested = str(
            existing.get("model_revision_requested", "")
        )
        existing_resolved = str(
            existing.get("model_revision_resolved", "")
        )
        if (
            existing_requested != requested_revision
            or existing_resolved != requested_revision
            or str(existing.get("input_dataset_sha256", ""))
            != input_dataset_sha256
            or int(existing.get("input_dataset_size_bytes", -1))
            != input_dataset_size_bytes
        ):
            raise ValueError(
                f"Existing embeddings for {model['model_slug']} do not "
                "match the pinned revision and exact input dataset. Use "
                "--overwrite to rebuild."
            )
        print(
            "Embeddings already exist with the pinned revision, skipping: "
            f"{emb_path}"
        )
        return
    started = time.time()
    df = pd.read_parquet(input_dataset_path)
    id_col = first_existing(list(df.columns), ID_CANDIDATES)
    title_col = first_existing(list(df.columns), TITLE_CANDIDATES)
    text_col = first_existing(list(df.columns), TEXT_CANDIDATES)
    if not id_col or not text_col:
        raise ValueError(f"Need id and text columns. Columns={list(df.columns)}")
    title = df[title_col].fillna("").astype(str) if title_col else ""
    docs = (title + "\n\n" + df[text_col].fillna("").astype(str)).str.strip()
    keep = docs.str.len() > 0
    df = df.loc[keep].copy()
    docs = docs.loc[keep].tolist()
    if model.get("document_prefix"):
        docs = [model["document_prefix"] + doc for doc in docs]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device={device}; cuda_available={torch.cuda.is_available()}; n_docs={len(docs)}")
    st = SentenceTransformer(
        model["model_id"],
        revision=requested_revision,
        trust_remote_code=bool(model.get("trust_remote_code", False)),
        device=device,
    )
    batch_size = args.batch_size or int(model.get("batch_size", 64))
    embeddings = st.encode(docs, batch_size=batch_size, show_progress_bar=True, convert_to_numpy=True, normalize_embeddings=bool(model.get("normalize_embeddings", True)))
    embeddings = embeddings.astype("float32")
    if embeddings.shape[1] != int(model["expected_dimension"]):
        raise ValueError(f"Dimension mismatch for {model['model_slug']}: expected {model['expected_dimension']} got {embeddings.shape[1]}")
    np.save(emb_path, embeddings)
    pd.DataFrame({"work_id": df[id_col].astype(str).values}).to_parquet(out_dir / "article_ids.parquet", index=False)
    write_json(
        out_dir / "embedding_metadata.json",
        {
            "task": task,
            "model": model,
            "model_revision_requested": requested_revision,
            "model_revision_resolved": requested_revision,
            "input_dataset_sha256": input_dataset_sha256,
            "input_dataset_size_bytes": input_dataset_size_bytes,
            "n_documents": len(docs),
            "embedding_shape": list(embeddings.shape),
            "device": device,
            "seconds": time.time() - started,
        },
    )
    (out_dir / "embedding_status.txt").write_text("ok\n", encoding="utf-8")
    print(f"Wrote embeddings to {emb_path}")


if __name__ == "__main__":
    main()
