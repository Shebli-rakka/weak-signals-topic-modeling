#!/usr/bin/env python3
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import (
    EMBEDDING_OUTPUT_ROOT,
    PROJECT_DIR,
    RUN_OUTPUT_ROOT,
    TOPICS,
    load_models,
    topic_dataset_path,
)


UMAP_DIMS = [2, 5, 10, 20, 30]
ALIGNMENT_THRESHOLDS = [0.5, 0.7]
MIN_CLUSTER_SIZES = [5, 10]


def main() -> None:
    rows = []
    config_id = 0
    for topic_id, info in TOPICS.items():
        for model in load_models():
            for dim in UMAP_DIMS:
                for align in ALIGNMENT_THRESHOLDS:
                    for mcs in MIN_CLUSTER_SIZES:
                        run_name = f"d{dim}_align{str(align).replace('.', 'p')}_mcs{mcs}"
                        rows.append(
                            {
                                "config_id": config_id,
                                "topic_id": topic_id,
                                "topic_slug": info["topic_slug"],
                                "model_id": model["model_id"],
                                "model_slug": model["model_slug"],
                                "model_revision": model["revision"],
                                "embedding_dim_expected": model["expected_dimension"],
                                "umap_dim": dim,
                                "alignment_threshold": align,
                                "hdbscan_min_cluster_size": mcs,
                                "hdbscan_min_samples": mcs,
                                "input_dataset_path": topic_dataset_path(info["topic_slug"]),
                                "embedding_output_dir": EMBEDDING_OUTPUT_ROOT
                                / info["topic_slug"]
                                / model["model_slug"],
                                "run_output_dir": RUN_OUTPUT_ROOT
                                / info["topic_slug"]
                                / model["model_slug"]
                                / run_name,
                            }
                        )
                        config_id += 1
    out = PROJECT_DIR / "configs/experiment_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(rows[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} configs to {out}")


if __name__ == "__main__":
    main()
