#!/usr/bin/env python3
"""
Generate silhouette-summary figures from the validated final 540 grid.

Input
-----
results/final_540/source_data/topic_modeling_configurations_540.csv

Outputs
-------
results/final_540/figure_data/silhouette_summary/
results/final_540/figures/silhouette_summary/png/
results/final_540/figures/silhouette_summary/pdf/
"""

from __future__ import annotations

import io
import json
import os
import shutil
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

FIGURE_ROOT = Path(
    os.environ.get(
        "SILHOUETTE_FIGURE_DIR",
        FINAL_ROOT / "figures/silhouette_summary",
    )
)
if not FIGURE_ROOT.is_absolute():
    FIGURE_ROOT = PROJECT / FIGURE_ROOT

DATA_DIR = Path(
    os.environ.get(
        "SILHOUETTE_DATA_DIR",
        FINAL_ROOT / "figure_data/silhouette_summary",
    )
)
if not DATA_DIR.is_absolute():
    DATA_DIR = PROJECT / DATA_DIR

PNG_DIR = FIGURE_ROOT / "png"
PDF_DIR = FIGURE_ROOT / "pdf"

SIL_COL = "silhouette_sampled_final_window"
CMAP_NAME = "cividis"

GRID_COLUMNS = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]

EXPECTED_TOPICS = {
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
}

EXPECTED_DIMS = {2, 5, 10, 20, 30}
EXPECTED_ALIGNMENTS = {0.5, 0.7}
EXPECTED_MCS = {5, 10}

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks",
}

MODEL_LABELS = {
    "all_mpnet_base_v2": "all-mpnet-base-v2",
    "bge_m3": "BGE-M3",
    "bge_small_en_v1_5": "BGE-small-en-v1.5",
    "labse": "LaBSE",
    "multilingual_e5_large": "multilingual-e5-large",
    "paraphrase_multilingual_minilm_l12_v2":
        "paraphrase-multilingual-MiniLM",
    "paraphrase_multilingual_mpnet_base_v2":
        "paraphrase-multilingual-mpnet",
    "qwen3_embedding_0_6b": "Qwen3-Embedding-0.6B",
    "snowflake_arctic_embed_l_v2":
        "snowflake-arctic-embed-l-v2",
}


def fail(message: str) -> None:
    raise RuntimeError(message)


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.size": 10,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 9,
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


def prepare_output_directories() -> None:
    for directory in [PNG_DIR, PDF_DIR, DATA_DIR]:
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)


def load_and_validate() -> pd.DataFrame:
    if not INPUT_CSV.exists():
        fail(f"Missing input file: {INPUT_CSV}")

    df = pd.read_csv(INPUT_CSV)

    required = set(GRID_COLUMNS + [SIL_COL, "config_id"])
    missing = sorted(required - set(df.columns))

    if missing:
        fail(f"Missing required columns: {missing}")

    if len(df) != 540:
        fail(f"Expected 540 rows, found {len(df)}")

    if df[GRID_COLUMNS].drop_duplicates().shape[0] != 540:
        fail("The full configuration grid is not unique")

    if int(df.duplicated(GRID_COLUMNS).sum()) != 0:
        fail("Duplicated grid configurations detected")

    if set(df["topic_slug"]) != EXPECTED_TOPICS:
        fail(
            "Unexpected topics: "
            f"{sorted(df['topic_slug'].unique())}"
        )

    if df["model_slug"].nunique() != 9:
        fail(
            "Expected 9 models, found "
            f"{df['model_slug'].nunique()}"
        )

    if set(df["umap_dim"].astype(int)) != EXPECTED_DIMS:
        fail(
            "Unexpected UMAP dimensions: "
            f"{sorted(df['umap_dim'].unique())}"
        )

    if set(df["alignment_threshold"].astype(float)) != (
        EXPECTED_ALIGNMENTS
    ):
        fail(
            "Unexpected alignment thresholds: "
            f"{sorted(df['alignment_threshold'].unique())}"
        )

    if set(
        df["hdbscan_min_cluster_size"].astype(int)
    ) != EXPECTED_MCS:
        fail(
            "Unexpected HDBSCAN sizes: "
            f"{sorted(df['hdbscan_min_cluster_size'].unique())}"
        )

    if df[SIL_COL].isna().any():
        fail(
            "Missing silhouette values: "
            f"{int(df[SIL_COL].isna().sum())}"
        )

    per_topic = df["topic_slug"].value_counts()

    if not (per_topic == 180).all():
        fail(
            "Expected 180 configurations per topic, found "
            f"{per_topic.to_dict()}"
        )

    per_dimension = df["umap_dim"].value_counts()

    if not (per_dimension == 108).all():
        fail(
            "Expected 108 configurations per UMAP dimension, "
            f"found {per_dimension.to_dict()}"
        )

    df = df.copy()
    df["topic_label"] = (
        df["topic_slug"].map(TOPIC_LABELS)
    )
    df["model_label"] = (
        df["model_slug"]
        .map(MODEL_LABELS)
        .fillna(df["model_slug"])
    )
    df["umap_dim"] = df["umap_dim"].astype(int)

    return df


def topic_colors() -> dict[str, tuple]:
    cmap = plt.get_cmap(CMAP_NAME)
    topics = sorted(EXPECTED_TOPICS)

    return {
        topic: cmap(value)
        for topic, value in zip(
            topics,
            np.linspace(0.18, 0.85, len(topics)),
        )
    }


def save_figure(
    fig: plt.Figure,
    basename: str,
) -> None:
    png_path = PNG_DIR / f"{basename}.png"
    pdf_path = PDF_DIR / f"{basename}.pdf"
    png_buffer = io.BytesIO()
    pdf_buffer = io.BytesIO()
    fig.savefig(
        png_buffer,
        format="png",
        dpi=400,
        bbox_inches="tight",
    )
    fig.savefig(
        pdf_buffer,
        format="pdf",
        bbox_inches="tight",
    )
    for path, payload in (
        (png_path, png_buffer.getvalue()),
        (pdf_path, pdf_buffer.getvalue()),
    ):
        temporary = path.with_name(f".{path.name}.tmp")
        with temporary.open("wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    plt.close(fig)


def make_distribution(
    df: pd.DataFrame,
    colors: dict[str, tuple],
) -> None:
    topic_order = [
        "T10211_drug_discovery",
        "T10320_neural_networks",
        "T11273_gnn",
    ]

    plot_data = df[
        [
            "config_id",
            "topic_slug",
            "topic_label",
            "model_slug",
            "umap_dim",
            "alignment_threshold",
            "hdbscan_min_cluster_size",
            SIL_COL,
        ]
    ].sort_values(GRID_COLUMNS)

    plot_data.to_csv(
        DATA_DIR / "silhouette_distribution_by_topic.csv",
        index=False,
    )

    values = [
        df.loc[df["topic_slug"] == topic, SIL_COL].to_numpy()
        for topic in topic_order
    ]

    fig, ax = plt.subplots(figsize=(8.5, 5.8))

    box = ax.boxplot(
        values,
        labels=[TOPIC_LABELS[t] for t in topic_order],
        showmeans=True,
        patch_artist=True,
        widths=0.55,
        medianprops={
            "color": "#111111",
            "linewidth": 1.5,
        },
        meanprops={
            "marker": "D",
            "markerfacecolor": "white",
            "markeredgecolor": "#111111",
            "markersize": 5,
        },
    )

    for patch, topic in zip(box["boxes"], topic_order):
        patch.set_facecolor(colors[topic])
        patch.set_alpha(0.9)

    ax.set_ylabel("Silhouette score")
    ax.set_title(
        "Silhouette score distribution by dataset\n"
        "Final 540-configuration grid"
    )
    ax.grid(axis="y", alpha=0.22)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, "silhouette_distribution_by_topic")


def make_dimension_summary(
    df: pd.DataFrame,
    colors: dict[str, tuple],
) -> None:
    summary = (
        df.groupby(
            ["topic_slug", "topic_label", "umap_dim"],
            as_index=False,
        )
        .agg(
            mean_silhouette=(SIL_COL, "mean"),
            std_silhouette=(SIL_COL, "std"),
            min_silhouette=(SIL_COL, "min"),
            max_silhouette=(SIL_COL, "max"),
            n_configs=(SIL_COL, "count"),
        )
        .sort_values(["topic_slug", "umap_dim"])
    )

    summary.to_csv(
        DATA_DIR / "silhouette_mean_by_topic_umap.csv",
        index=False,
    )

    fig, ax = plt.subplots(figsize=(9.2, 5.8))

    for topic in [
        "T10211_drug_discovery",
        "T10320_neural_networks",
        "T11273_gnn",
    ]:
        sub = summary[summary["topic_slug"] == topic]

        ax.errorbar(
            sub["umap_dim"],
            sub["mean_silhouette"],
            yerr=sub["std_silhouette"],
            marker="o",
            markersize=6,
            linewidth=2,
            capsize=3,
            color=colors[topic],
            label=TOPIC_LABELS[topic],
        )

    ax.set_xticks(sorted(EXPECTED_DIMS))
    ax.set_xlabel("UMAP dimension")
    ax.set_ylabel("Mean silhouette score")
    ax.set_title(
        "Mean silhouette score by UMAP dimension\n"
        "Mean ± standard deviation over 36 configurations"
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.22)
    ax.set_axisbelow(True)

    fig.tight_layout()
    save_figure(fig, "silhouette_mean_by_umap_dimension")


def make_model_summaries(
    df: pd.DataFrame,
) -> None:
    summary = (
        df.groupby(
            [
                "topic_slug",
                "topic_label",
                "model_slug",
                "model_label",
            ],
            as_index=False,
        )
        .agg(
            mean_silhouette=(SIL_COL, "mean"),
            std_silhouette=(SIL_COL, "std"),
            min_silhouette=(SIL_COL, "min"),
            max_silhouette=(SIL_COL, "max"),
            n_configs=(SIL_COL, "count"),
        )
        .sort_values(
            ["topic_slug", "mean_silhouette"],
            ascending=[True, False],
        )
    )

    summary.to_csv(
        DATA_DIR / "silhouette_mean_by_topic_model.csv",
        index=False,
    )

    cmap = plt.get_cmap(CMAP_NAME)

    for topic in sorted(EXPECTED_TOPICS):
        sub = (
            summary[summary["topic_slug"] == topic]
            .sort_values("mean_silhouette", ascending=True)
            .reset_index(drop=True)
        )

        normalized = plt.Normalize(
            summary["mean_silhouette"].min(),
            summary["mean_silhouette"].max(),
        )

        bar_colors = [
            cmap(normalized(value))
            for value in sub["mean_silhouette"]
        ]

        fig, ax = plt.subplots(figsize=(10.5, 6.7))

        bars = ax.barh(
            sub["model_label"],
            sub["mean_silhouette"],
            xerr=sub["std_silhouette"],
            color=bar_colors,
            alpha=0.95,
            error_kw={
                "ecolor": "#333333",
                "capsize": 3,
                "elinewidth": 1,
            },
        )

        label_offset = 0.006

        for bar, mean_value, std_value in zip(
            bars,
            sub["mean_silhouette"],
            sub["std_silhouette"].fillna(0),
        ):
            ax.text(
                mean_value + std_value + label_offset,
                bar.get_y() + bar.get_height() / 2,
                f"{mean_value:.3f}",
                va="center",
                ha="left",
                fontsize=8.5,
                clip_on=False,
            )

        ax.set_xlabel("Mean silhouette score")
        ax.set_title(
            "Mean silhouette score by embedding model\n"
            f"{TOPIC_LABELS[topic]} — mean ± standard deviation "
            "over 20 configurations"
        )
        ax.grid(axis="x", alpha=0.22)
        ax.set_axisbelow(True)

        upper = (
            sub["mean_silhouette"]
            + sub["std_silhouette"].fillna(0)
        ).max()

        ax.set_xlim(
            max(0, sub["mean_silhouette"].min() - 0.08),
            min(1.0, upper + 0.10),
        )

        fig.tight_layout()

        save_figure(
            fig,
            f"silhouette_mean_by_model_{topic.lower()}",
        )


def make_top15_by_topic(df: pd.DataFrame) -> None:
    """Generate one Top-15 figure and CSV for each dataset."""
    cmap = plt.get_cmap(CMAP_NAME)
    normalized = plt.Normalize(
        df[SIL_COL].min(),
        df[SIL_COL].max(),
    )

    for topic in sorted(EXPECTED_TOPICS):
        top = (
            df[df["topic_slug"] == topic]
            .sort_values(
                [SIL_COL, "config_id"],
                ascending=[False, True],
            )
            .head(15)
            .copy()
        )

        top["rank"] = np.arange(1, len(top) + 1)
        top["plot_label"] = (
            top["model_label"]
            + " | d="
            + top["umap_dim"].astype(str)
            + " | a="
            + top["alignment_threshold"].map(
                lambda value: f"{value:g}"
            )
            + " | mcs="
            + top["hdbscan_min_cluster_size"].astype(str)
        )

        output_columns = [
            "rank",
            "config_id",
            "topic_slug",
            "topic_label",
            "model_slug",
            "model_label",
            "umap_dim",
            "alignment_threshold",
            "hdbscan_min_cluster_size",
            SIL_COL,
        ]

        optional_columns = [
            "final_noise_ratio",
            "n_TOAfirst",
            "n_TOAlate",
            "n_TODlate",
        ]
        output_columns.extend(
            column
            for column in optional_columns
            if column in top.columns
        )

        basename = (
            f"silhouette_top15_configurations_{topic.lower()}"
        )

        top[output_columns].to_csv(
            DATA_DIR / f"{basename}.csv",
            index=False,
        )

        plotted = top.iloc[::-1].copy()
        fig, ax = plt.subplots(figsize=(12.5, 8.2))

        bars = ax.barh(
            plotted["plot_label"],
            plotted[SIL_COL],
            color=[
                cmap(normalized(value))
                for value in plotted[SIL_COL]
            ],
            alpha=0.95,
        )

        score_range = (
            plotted[SIL_COL].max()
            - plotted[SIL_COL].min()
        )
        label_offset = max(0.002, score_range * 0.04)

        for bar, value in zip(bars, plotted[SIL_COL]):
            ax.text(
                value + label_offset,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.3f}",
                va="center",
                ha="left",
                fontsize=8.5,
                clip_on=False,
            )

        ax.set_xlim(
            max(
                0,
                plotted[SIL_COL].min()
                - max(0.02, score_range * 0.30),
            ),
            min(
                1.0,
                plotted[SIL_COL].max()
                + max(0.035, score_range * 0.50),
            ),
        )
        ax.set_xlabel("Silhouette score")
        ax.set_title(
            "Top 15 configurations by silhouette score\n"
            f"{TOPIC_LABELS[topic]} — final 180 configurations"
        )
        ax.grid(axis="x", alpha=0.20)
        ax.set_axisbelow(True)

        fig.tight_layout()
        save_figure(fig, basename)


def write_metadata(df: pd.DataFrame) -> None:
    metadata = {
        "source": {
            "path": str(INPUT_CSV),
            "rows": int(len(df)),
            "unique_full_grid_configurations": int(
                df[GRID_COLUMNS].drop_duplicates().shape[0]
            ),
            "silhouette_column": SIL_COL,
            "missing_silhouette_values": int(
                df[SIL_COL].isna().sum()
            ),
        },
        "grid": {
            "topics": sorted(df["topic_slug"].unique()),
            "models": sorted(df["model_slug"].unique()),
            "umap_dimensions": sorted(
                int(value)
                for value in df["umap_dim"].unique()
            ),
            "alignment_thresholds": sorted(
                float(value)
                for value in
                df["alignment_threshold"].unique()
            ),
            "hdbscan_min_cluster_sizes": sorted(
                int(value)
                for value in
                df["hdbscan_min_cluster_size"].unique()
            ),
            "configurations_per_topic": 180,
            "configurations_per_dimension": 108,
            "configurations_per_topic_model": 20,
        },
        "palette": {
            "name": CMAP_NAME,
            "note": (
                "The cividis visual family is used consistently "
                "with the other final-result figure families."
            ),
        },
        "aggregations": {
            "distribution_by_topic": (
                "All 180 configurations for each topic."
            ),
            "mean_by_topic_umap": (
                "36 configurations per topic and UMAP dimension."
            ),
            "mean_by_topic_model": (
                "20 configurations per topic and model."
            ),
            "top15_by_topic": (
                "Fifteen highest silhouette scores selected "
                "independently for each dataset."
            ),
        },
        "excluded_runs": {
            "alignment_0_3_sensitivity_runs": (
                "Not included. The source contains only alignment "
                "thresholds 0.5 and 0.7."
            ),
        },
        "script": (
            "scripts/figures/"
            "generate_silhouette_summary_figures.py"
        ),
    }

    with (
        DATA_DIR / "silhouette_summary_metadata.json"
    ).open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def validate_outputs() -> None:
    expected_figures = {
        "silhouette_distribution_by_topic",
        "silhouette_mean_by_umap_dimension",
        "silhouette_mean_by_model_t10211_drug_discovery",
        "silhouette_mean_by_model_t10320_neural_networks",
        "silhouette_mean_by_model_t11273_gnn",
        "silhouette_top15_configurations_t10211_drug_discovery",
        "silhouette_top15_configurations_t10320_neural_networks",
        "silhouette_top15_configurations_t11273_gnn",
    }

    expected_data = {
        "silhouette_distribution_by_topic.csv",
        "silhouette_mean_by_topic_umap.csv",
        "silhouette_mean_by_topic_model.csv",
        "silhouette_top15_configurations_t10211_drug_discovery.csv",
        "silhouette_top15_configurations_t10320_neural_networks.csv",
        "silhouette_top15_configurations_t11273_gnn.csv",
        "silhouette_summary_metadata.json",
    }

    png = {path.stem for path in PNG_DIR.glob("*.png")}
    pdf = {path.stem for path in PDF_DIR.glob("*.pdf")}
    data = {
        path.name
        for path in DATA_DIR.iterdir()
        if path.is_file()
    }

    if png != expected_figures:
        fail(f"Unexpected PNG output set: {sorted(png)}")

    if pdf != expected_figures:
        fail(f"Unexpected PDF output set: {sorted(pdf)}")

    if data != expected_data:
        fail(f"Unexpected figure-data set: {sorted(data)}")

    dimension_summary = pd.read_csv(
        DATA_DIR / "silhouette_mean_by_topic_umap.csv"
    )
    model_summary = pd.read_csv(
        DATA_DIR / "silhouette_mean_by_topic_model.csv"
    )
    distribution = pd.read_csv(
        DATA_DIR / "silhouette_distribution_by_topic.csv"
    )
    top15_tables = {
        topic: pd.read_csv(
            DATA_DIR
            / f"silhouette_top15_configurations_{topic.lower()}.csv"
        )
        for topic in sorted(EXPECTED_TOPICS)
    }

    if len(dimension_summary) != 15:
        fail("Expected 15 topic/dimension summary rows")

    if set(dimension_summary["umap_dim"]) != EXPECTED_DIMS:
        fail("Not all five UMAP dimensions reached figure data")

    if not (
        dimension_summary["n_configs"] == 36
    ).all():
        fail("Expected 36 runs per topic/dimension")

    if len(model_summary) != 27:
        fail("Expected 27 topic/model summary rows")

    if not (model_summary["n_configs"] == 20).all():
        fail("Expected 20 runs per topic/model")

    if len(distribution) != 540:
        fail("Distribution figure data does not contain 540 rows")

    for topic, table in top15_tables.items():
        if len(table) != 15:
            fail(f"Expected 15 Top configurations for {topic}")

        if set(table["topic_slug"]) != {topic}:
            fail(f"Incorrect dataset in Top-15 data for {topic}")

        if table[SIL_COL].is_monotonic_decreasing is False:
            fail(f"Top-15 data is not ranked correctly for {topic}")

    print("PNG figures:", len(png))
    print("PDF figures:", len(pdf))
    print("Distribution-data rows:", len(distribution))
    print("Topic/dimension rows:", len(dimension_summary))
    print("Topic/model rows:", len(model_summary))
    print(
        "Top-configuration rows per dataset:",
        [len(table) for table in top15_tables.values()],
    )
    print("Palette:", CMAP_NAME)
    print("STATUS: SUCCESS")


def main() -> None:
    setup_style()
    prepare_output_directories()
    df = load_and_validate()

    colors = topic_colors()

    make_distribution(df, colors)
    make_dimension_summary(df, colors)
    make_model_summaries(df)
    make_top15_by_topic(df)
    write_metadata(df)
    validate_outputs()


if __name__ == "__main__":
    main()
