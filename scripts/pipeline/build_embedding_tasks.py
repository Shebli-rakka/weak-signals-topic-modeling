#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import (
    EMBEDDING_OUTPUT_ROOT,
    PROJECT_DIR,
    TOPICS,
    load_models,
    topic_dataset_path,
)


def main() -> None:
    rows = []
    task_id = 0
    for topic_id, info in TOPICS.items():
        for model in load_models():
            rows.append(
                {
                    "task_id": task_id,
                    "topic_id": topic_id,
                    "topic_slug": info["topic_slug"],
                    "topic_label": info["topic_label"],
                    "model_id": model["model_id"],
                    "model_slug": model["model_slug"],
                    "model_revision": model["revision"],
                    "embedding_dim_expected": model["expected_dimension"],
                    "input_dataset_path": topic_dataset_path(info["topic_slug"]),
                    "embedding_output_dir": EMBEDDING_OUTPUT_ROOT
                    / info["topic_slug"]
                    / model["model_slug"],
                }
            )
            task_id += 1
    out = PROJECT_DIR / "configs/embedding_tasks.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} embedding tasks to {out}")


if __name__ == "__main__":
    main()
