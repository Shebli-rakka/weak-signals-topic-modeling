from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

PROJECT_DIR = Path(
    os.environ.get("PROJECT_DIR", Path(__file__).resolve().parents[2])
).expanduser().resolve()
FILTERED_DIR = Path(
    os.environ.get(
        "FILTERED_DIR",
        PROJECT_DIR.parent / "02_SEPARATE_TOPIC_ANALYSIS" / "outputs" / "by_topic",
    )
).expanduser().resolve()

TOPICS = {
    "T10320": {"topic_slug": "T10320_neural_networks", "topic_label": "Neural Networks"},
    "T11273": {"topic_slug": "T11273_gnn", "topic_label": "Graph Neural Networks / GNN"},
    "T10211": {"topic_slug": "T10211_drug_discovery", "topic_label": "Drug Discovery"},
}

ID_CANDIDATES = ["work_id", "article_id", "id", "openalex_id"]
TITLE_CANDIDATES = ["title", "display_name", "paper_title"]
TEXT_CANDIDATES = ["text", "abstract", "abstract_text", "body", "description", "concat_text"]


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def load_models(path: Path | None = None) -> list[dict[str, Any]]:
    path = path or PROJECT_DIR / "configs/embedding_models.yaml"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data["models"]


def topic_dataset_path(topic_slug: str) -> Path:
    return FILTERED_DIR / topic_slug / "final" / f"final_{topic_slug}_unique_articles.parquet"


def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    available = set(columns)
    for candidate in candidates:
        if candidate in available:
            return candidate
    return None


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
