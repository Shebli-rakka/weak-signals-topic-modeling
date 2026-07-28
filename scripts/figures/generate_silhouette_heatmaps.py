#!/usr/bin/env python3
"""
Generate publication-quality silhouette heatmaps from the final 540-configuration summary.

Inputs
------
results/final_540/source_data/topic_modeling_configurations_540.csv

Outputs
-------
results/final_540/figure_data/silhouette_heatmaps/
results/final_540/figures/silhouette_heatmaps/png/
results/final_540/figures/silhouette_heatmaps/pdf/
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
FINAL_ROOT = Path(
    os.environ.get(
        "FINAL_540_ROOT",
        PROJECT / "results/final_540",
    )
)
if not FINAL_ROOT.is_absolute():
    FINAL_ROOT = PROJECT / FINAL_ROOT

INPUT_CSV = (
    FINAL_ROOT
    / "source_data/topic_modeling_configurations_540.csv"
)
DATA_DIR = FINAL_ROOT / "figure_data/silhouette_heatmaps"
PNG_DIR = FINAL_ROOT / "figures/silhouette_heatmaps/png"
PDF_DIR = FINAL_ROOT / "figures/silhouette_heatmaps/pdf"


TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks",
}


MODEL_LABELS = {
    "paraphrase_multilingual_minilm_l12_v2": "paraphrase-multilingual-MiniLM",
    "paraphrase_multilingual_mpnet_base_v2": "paraphrase-multilingual-mpnet",
    "labse": "LaBSE",
    "multilingual_e5_large": "multilingual-e5-large",
    "snowflake_arctic_embed_l_v2": "snowflake-arctic-l-v2",
    "bge_m3": "BGE-M3",
    "qwen3_embedding_0_6b": "Qwen3-Embedding-0.6B",
    "bge_small_en_v1_5": "BGE-small-en-v1.5",
    "all_mpnet_base_v2": "all-mpnet-base-v2",
}


def find_column(df: pd.DataFrame, candidates: list[str], keyword: str | None = None) -> str:
    for col in candidates:
        if col in df.columns:
            return col

    if keyword is not None:
        matches = [col for col in df.columns if keyword.lower() in col.lower()]
        if len(matches) == 1:
            return matches[0]

    raise ValueError(
        f"Could not find column. Tried candidates={candidates}, keyword={keyword}. "
        f"Available columns are: {list(df.columns)}"
    )


def clean_model_label(model: str) -> str:
    value = str(model)
    key = (
        value.lower()
        .replace("sentence-transformers/", "")
        .replace("intfloat/", "")
        .replace("snowflake/", "")
        .replace("baai/", "")
        .replace("qwen/", "")
        .replace("-", "_")
        .replace(".", "_")
    )

    for known_key, label in MODEL_LABELS.items():
        if known_key in key:
            return label

    return value.split("/")[-1].replace("_", "-")


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.8,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def annotate_heatmap(ax, matrix: pd.DataFrame, image, cmap, vmin: float, vmax: float) -> None:
    values = matrix.to_numpy(dtype=float)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            val = values[i, j]
            if np.isnan(val):
                continue

            normalized = (val - vmin) / (vmax - vmin + 1e-12)
            r, g, b, _ = cmap(normalized)
            luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
            text_color = "white" if luminance < 0.45 else "#111111"

            ax.text(
                j,
                i,
                f"{val:.3f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8.5,
                fontweight="medium",
            )


def make_heatmap(
    matrix: pd.DataFrame,
    topic_slug: str,
    vmin: float,
    vmax: float,
) -> None:
    topic_label = TOPIC_LABELS.get(topic_slug, topic_slug)

    cmap = plt.get_cmap("cividis").copy()
    cmap.set_bad("#f2f2f2")

    fig_width = 7.4
    fig_height = max(4.8, 0.46 * len(matrix.index) + 1.8)

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))

    image = ax.imshow(
        matrix.to_numpy(dtype=float),
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        aspect="auto",
    )

    ax.set_title(f"Mean silhouette score by model and UMAP dimension\n{topic_label}", pad=14)
    ax.set_xlabel("UMAP dimension")
    ax.set_ylabel("Embedding model")

    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels([str(col) for col in matrix.columns])

    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels(matrix.index)

    ax.set_xticks(np.arange(-0.5, len(matrix.columns), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(matrix.index), 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.4)
    ax.tick_params(which="minor", bottom=False, left=False)

    annotate_heatmap(ax, matrix, image, cmap, vmin, vmax)

    cbar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.03)
    cbar.set_label("Mean silhouette score")

    fig.tight_layout()

    png_path = PNG_DIR / f"silhouette_heatmap_{topic_slug}.png"
    pdf_path = PDF_DIR / f"silhouette_heatmap_{topic_slug}.pdf"

    fig.savefig(png_path, dpi=400, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_style()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"Missing input file: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    topic_col = find_column(df, ["topic_slug", "dataset", "topic"], keyword="topic")
    model_col = find_column(
        df,
        ["model_slug", "model_id", "model_key", "embedding_model_key", "embedding_model", "model_name", "model"],
        keyword="model",
    )
    umap_col = find_column(df, ["umap_dim", "umap_dimension", "n_components"], keyword="umap")
    sil_col = find_column(
        df,
        ["silhouette_sampled_final_window", "silhouette_score", "silhouette", "mean_silhouette", "silhouette_mean"],
        keyword="silhouette",
    )

    required_dims = {2, 5, 10, 20, 30}
    found_dims = set(int(x) for x in df[umap_col].dropna().unique())

    if len(df) != 540:
        print(f"WARNING: expected 540 rows, found {len(df)} rows.")

    if found_dims != required_dims:
        print(f"WARNING: expected UMAP dims {sorted(required_dims)}, found {sorted(found_dims)}.")

    df = df.copy()
    df[umap_col] = df[umap_col].astype(int)
    df["dataset_label"] = df[topic_col].map(TOPIC_LABELS).fillna(df[topic_col])
    df["model_label"] = df[model_col].apply(clean_model_label)

    long = (
        df.groupby([topic_col, "dataset_label", model_col, "model_label", umap_col], dropna=False)
        .agg(
            mean_silhouette=(sil_col, "mean"),
            std_silhouette=(sil_col, "std"),
            n_configs=(sil_col, "count"),
        )
        .reset_index()
        .sort_values([topic_col, "mean_silhouette"], ascending=[True, False])
    )

    long_path = DATA_DIR / "silhouette_heatmap_long.csv"
    long.to_csv(long_path, index=False)

    vmin = float(np.floor(long["mean_silhouette"].min() * 20) / 20)
    vmax = float(np.ceil(long["mean_silhouette"].max() * 20) / 20)

    for topic_slug in sorted(long[topic_col].unique()):
        sub = long[long[topic_col] == topic_slug].copy()

        model_order = (
            sub.groupby("model_label")["mean_silhouette"]
            .mean()
            .sort_values(ascending=False)
            .index
            .tolist()
        )

        matrix = sub.pivot_table(
            index="model_label",
            columns=umap_col,
            values="mean_silhouette",
            aggfunc="mean",
        )

        matrix = matrix.reindex(index=model_order)
        matrix = matrix.reindex(columns=sorted(matrix.columns))

        matrix_path = DATA_DIR / f"silhouette_heatmap_{topic_slug}.csv"
        matrix.to_csv(matrix_path)

        make_heatmap(matrix, topic_slug, vmin=vmin, vmax=vmax)

    metadata = {
        "script": "scripts/figures/generate_silhouette_heatmaps.py",
        "input_file": str(INPUT_CSV),
        "data_output_dir": str(DATA_DIR),
        "png_output_dir": str(PNG_DIR),
        "pdf_output_dir": str(PDF_DIR),
        "rows_in_input": int(len(df)),
        "topic_column": topic_col,
        "model_column": model_col,
        "umap_column": umap_col,
        "silhouette_column": sil_col,
        "umap_dimensions": sorted(int(x) for x in df[umap_col].unique()),
        "color_map": "cividis",
        "aggregation": "mean silhouette over alignment thresholds and HDBSCAN min_cluster_size for each dataset/model/UMAP dimension",
    }

    with open(DATA_DIR / "silhouette_heatmap_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print("Generated silhouette heatmaps.")
    print(f"Data: {DATA_DIR}")
    print(f"PNG:  {PNG_DIR}")
    print(f"PDF:  {PDF_DIR}")


if __name__ == "__main__":
    main()
