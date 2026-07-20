#!/usr/bin/env python3
from __future__ import annotations

import os

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import PROJECT_DIR


SCORE_COL = "silhouette_sampled_final_window"
TOPIC_LABELS = {
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
    "T10211_drug_discovery": "Drug Discovery",
}


def config_label(row: pd.Series) -> str:
    return (
        f"{row['model_slug']} | "
        f"d={int(row['umap_dim'])} | "
        f"align={row['alignment_threshold']} | "
        f"mcs={int(row['hdbscan_min_cluster_size'])}"
    )


def save_topic_plot(topic_slug: str, topic_df: pd.DataFrame) -> None:
    png_dir = PROJECT_DIR / "outputs/figures/png"
    pdf_dir = PROJECT_DIR / "outputs/figures/pdf"
    data_dir = PROJECT_DIR / "outputs/figures/data"
    png_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    top10 = topic_df.sort_values(SCORE_COL, ascending=False).head(10).copy()
    top10["configuration"] = top10.apply(config_label, axis=1)
    top10.to_csv(data_dir / f"silhouette_top10_configurations_{topic_slug}.csv", index=False)

    plot_df = top10.iloc[::-1].copy()
    title_label = TOPIC_LABELS.get(topic_slug, topic_slug)
    fig_height = max(5.5, 0.58 * len(plot_df) + 1.8)
    fig, ax = plt.subplots(figsize=(14, fig_height))
    bars = ax.barh(plot_df["configuration"], plot_df[SCORE_COL], color="#2F6F9F")
    ax.set_title(f"{title_label}: Top 10 configurations by silhouette score", fontsize=15, pad=12)
    ax.set_xlabel("Silhouette score")
    ax.set_ylabel("Configuration")
    ax.grid(axis="x", alpha=0.28)

    max_score = float(plot_df[SCORE_COL].max())
    min_score = float(plot_df[SCORE_COL].min())
    x_margin = max(0.025, (max_score - min_score) * 0.18)
    ax.set_xlim(0, max_score + x_margin)

    for bar, score in zip(bars, plot_df[SCORE_COL]):
        ax.text(
            bar.get_width() + x_margin * 0.15,
            bar.get_y() + bar.get_height() / 2,
            f"{score:.3f}",
            va="center",
            ha="left",
            fontsize=10,
        )

    fig.tight_layout()
    png_path = png_dir / f"silhouette_top10_configurations_{topic_slug}.png"
    pdf_path = pdf_dir / f"silhouette_top10_configurations_{topic_slug}.pdf"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)
    print(png_path)
    print(pdf_path)


def main() -> None:
    summary_path = PROJECT_DIR / "outputs/reports/topic_modeling_all_runs_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing summary file: {summary_path}")
    df = pd.read_csv(summary_path)
    required = ["topic_slug", "model_slug", "umap_dim", "alignment_threshold", "hdbscan_min_cluster_size", SCORE_COL]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {summary_path}: {missing}")
    df = df.dropna(subset=[SCORE_COL]).copy()
    if df.empty:
        raise ValueError(f"No non-null {SCORE_COL} values found in {summary_path}")

    all_top10 = []
    for topic_slug, topic_df in sorted(df.groupby("topic_slug")):
        save_topic_plot(topic_slug, topic_df)
        all_top10.append(topic_df.sort_values(SCORE_COL, ascending=False).head(10).copy())

    combined = pd.concat(all_top10, ignore_index=True)
    combined.to_csv(PROJECT_DIR / "outputs/figures/data/silhouette_top10_configurations_by_dataset.csv", index=False)


if __name__ == "__main__":
    main()
