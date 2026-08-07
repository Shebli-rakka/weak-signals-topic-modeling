#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import os
import shutil
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
FINAL_ROOT = Path(
    os.environ.get(
        "FINAL_540_ROOT",
        PROJECT / "results" / "final_540",
    )
)
if not FINAL_ROOT.is_absolute():
    FINAL_ROOT = PROJECT / FINAL_ROOT

SOURCE_PATH = (
    FINAL_ROOT
    / "source_data"
    / "topic_modeling_configurations_540.csv"
)

DATA_DIR = (
    FINAL_ROOT
    / "figure_data"
    / "global_metrics"
)

DEFAULT_FIGURE_DIR = (
    FINAL_ROOT
    / "figures"
    / "global_metrics"
)

figure_dir_override = os.environ.get(
    "GLOBAL_METRICS_FIGURE_DIR"
)

if figure_dir_override:
    FIGURE_DIR = Path(figure_dir_override)

    if not FIGURE_DIR.is_absolute():
        FIGURE_DIR = PROJECT / FIGURE_DIR
else:
    FIGURE_DIR = DEFAULT_FIGURE_DIR

PNG_DIR = FIGURE_DIR / "png"
PDF_DIR = FIGURE_DIR / "pdf"

TOPIC_SUMMARY_PATH = (
    DATA_DIR / "global_metrics_topic_summary.csv"
)

MODEL_SUMMARY_PATH = (
    DATA_DIR / "global_metrics_model_summary.csv"
)

TAXONOMY_SUMMARY_PATH = (
    DATA_DIR / "global_metrics_taxonomy_summary.csv"
)

METADATA_PATH = (
    DATA_DIR / "global_metrics_metadata.json"
)

GRID_COLUMNS = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]

TOPIC_ORDER = [
    "T10211_drug_discovery",
    "T11273_gnn",
    "T10320_neural_networks",
]

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T11273_gnn": "Graph Neural Networks / GNN",
    "T10320_neural_networks": "Neural Networks",
}

MODEL_ORDER = [
    "all_mpnet_base_v2",
    "bge_m3",
    "bge_small_en_v1_5",
    "labse",
    "multilingual_e5_large",
    "paraphrase_multilingual_minilm_l12_v2",
    "paraphrase_multilingual_mpnet_base_v2",
    "qwen3_embedding_0_6b",
    "snowflake_arctic_embed_l_v2",
]

MODEL_LABELS = {
    "all_mpnet_base_v2": "all-mpnet-\nbase-v2",
    "bge_m3": "bge-m3",
    "bge_small_en_v1_5": "bge-small-\nen-v1.5",
    "labse": "LaBSE",
    "multilingual_e5_large": "multilingual-\ne5-large",
    "paraphrase_multilingual_minilm_l12_v2": (
        "multilingual-\nMiniLM-L12"
    ),
    "paraphrase_multilingual_mpnet_base_v2": (
        "multilingual-\nMPNet"
    ),
    "qwen3_embedding_0_6b": "Qwen3-\nEmbedding-0.6B",
    "snowflake_arctic_embed_l_v2": (
        "Snowflake-\nArctic-L-v2"
    ),
}

TAXONOMY_COLUMNS = [
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
]

TAXONOMY_LABELS = {
    "n_TOAfirst": "TOAfirst",
    "n_TOAlate": "TOAlate",
    "n_TODlate": "TODlate",
    "n_Tfirst": "Tfirst",
    "n_Tlate": "Tlate",
    "n_Orecent": "Orecent",
    "n_Oold": "Oold",
}

METRIC_COLUMNS = [
    "n_final_clusters",
    "n_final_outliers",
    "final_noise_ratio",
    "n_global_topics",
]

EXPECTED_DIMS = {2, 5, 10, 20, 30}
EXPECTED_ALIGNMENTS = {0.5, 0.7}
EXPECTED_MCS = {5, 10}

CMAP_NAME = "cividis"
CMAP = plt.get_cmap(CMAP_NAME)

TOPIC_COLORS = {
    "T10211_drug_discovery": CMAP(0.18),
    "T11273_gnn": CMAP(0.55),
    "T10320_neural_networks": CMAP(0.82),
}

MODEL_COLORS = {
    model: CMAP(position)
    for model, position in zip(
        MODEL_ORDER,
        np.linspace(0.08, 0.92, len(MODEL_ORDER)),
    )
}

TAXONOMY_COLOR_POSITIONS = {
    "n_TOAfirst": 0.08,
    "n_TOAlate": 0.18,
    "n_TODlate": 0.32,
    "n_Tfirst": 0.48,
    "n_Tlate": 0.62,
    "n_Orecent": 0.78,
    "n_Oold": 0.92,
}

TAXONOMY_COLORS = {
    column: CMAP(position)
    for column, position in TAXONOMY_COLOR_POSITIONS.items()
}

EXPECTED_FIGURE_STEMS = {
    "global_final_clusters_by_topic",
    "global_final_outliers_by_topic",
    "global_final_noise_ratio_by_topic",
    "global_topic_lineages_by_topic",
    "global_final_clusters_by_model",
    "global_noise_ratio_by_model",
    "global_taxonomy_cases_by_topic",
}

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 15,
        "axes.labelsize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "grid.color": "#d0d0d0",
        "grid.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def fail(message: str) -> None:
    raise RuntimeError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(
            lambda: handle.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def validate_summary(df: pd.DataFrame) -> None:
    required_columns = set(
        GRID_COLUMNS
        + [
            "n_articles",
            "n_final_clusters",
            "n_final_outliers",
            "final_noise_ratio",
            "n_global_topics",
            "n_integrated_outliers",
            "n_outlier_phase_documents",
        ]
        + TAXONOMY_COLUMNS
    )

    missing_columns = sorted(
        required_columns - set(df.columns)
    )

    if missing_columns:
        fail(
            "Source summary is missing required columns: "
            f"{missing_columns}"
        )

    if len(df) != 540:
        fail(
            "Expected exactly 540 configurations, "
            f"found {len(df)}"
        )

    if df.duplicated(GRID_COLUMNS).any():
        duplicate_rows = df.loc[
            df.duplicated(
                GRID_COLUMNS,
                keep=False,
            ),
            GRID_COLUMNS,
        ]

        fail(
            "Duplicate full-grid configurations found:\n"
            + duplicate_rows.to_string(index=False)
        )

    observed_topics = set(
        df["topic_slug"].astype(str)
    )

    observed_models = set(
        df["model_slug"].astype(str)
    )

    if observed_topics != set(TOPIC_ORDER):
        fail(
            "Unexpected topics: "
            f"{sorted(observed_topics)}"
        )

    if observed_models != set(MODEL_ORDER):
        fail(
            "Unexpected models: "
            f"{sorted(observed_models)}"
        )

    observed_dims = set(
        df["umap_dim"].astype(int)
    )

    observed_alignments = {
        round(float(value), 6)
        for value in df["alignment_threshold"]
    }

    observed_mcs = set(
        df[
            "hdbscan_min_cluster_size"
        ].astype(int)
    )

    if observed_dims != EXPECTED_DIMS:
        fail(
            "Unexpected UMAP dimensions: "
            f"{sorted(observed_dims)}"
        )

    if observed_alignments != EXPECTED_ALIGNMENTS:
        fail(
            "Unexpected alignment thresholds: "
            f"{sorted(observed_alignments)}"
        )

    if observed_mcs != EXPECTED_MCS:
        fail(
            "Unexpected HDBSCAN mcs values: "
            f"{sorted(observed_mcs)}"
        )

    expected_grid = set(
        product(
            TOPIC_ORDER,
            MODEL_ORDER,
            EXPECTED_DIMS,
            EXPECTED_ALIGNMENTS,
            EXPECTED_MCS,
        )
    )

    observed_grid = {
        (
            str(row.topic_slug),
            str(row.model_slug),
            int(row.umap_dim),
            round(
                float(row.alignment_threshold),
                6,
            ),
            int(
                row.hdbscan_min_cluster_size
            ),
        )
        for row in df[
            GRID_COLUMNS
        ].itertuples(index=False)
    }

    missing_grid = expected_grid - observed_grid
    unexpected_grid = observed_grid - expected_grid

    if missing_grid or unexpected_grid:
        fail(
            "Final-grid mismatch. "
            f"Missing={len(missing_grid)}, "
            f"unexpected={len(unexpected_grid)}"
        )

    topic_counts = (
        df["topic_slug"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    expected_topic_counts = {
        topic: 180
        for topic in TOPIC_ORDER
    }

    if topic_counts != expected_topic_counts:
        fail(
            "Unexpected run counts by topic: "
            f"{topic_counts}"
        )

    model_counts = (
        df["model_slug"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    expected_model_counts = {
        model: 60
        for model in MODEL_ORDER
    }

    if model_counts != expected_model_counts:
        fail(
            "Unexpected run counts by model: "
            f"{model_counts}"
        )

    topic_model_counts = (
        df.groupby(
            ["topic_slug", "model_slug"]
        )
        .size()
    )

    if not (
        topic_model_counts.eq(20).all()
        and len(topic_model_counts) == 27
    ):
        fail(
            "Each topic/model pair must contain "
            "exactly 20 configurations"
        )

    plotted_columns = (
        METRIC_COLUMNS
        + TAXONOMY_COLUMNS
        + [
            "n_articles",
            "n_integrated_outliers",
            "n_outlier_phase_documents",
        ]
    )

    if df[plotted_columns].isna().any().any():
        missing = (
            df[plotted_columns]
            .isna()
            .sum()
        )

        fail(
            "Missing metric values found:\n"
            + missing[
                missing.gt(0)
            ].to_string()
        )

    nonnegative_columns = (
        [
            "n_articles",
            "n_final_clusters",
            "n_final_outliers",
            "n_global_topics",
            "n_integrated_outliers",
            "n_outlier_phase_documents",
        ]
        + TAXONOMY_COLUMNS
    )

    if (
        df[nonnegative_columns] < 0
    ).any().any():
        fail("Negative count metrics found")

    noise = df["final_noise_ratio"].astype(float)

    if (
        noise.lt(0).any()
        or noise.gt(1).any()
    ):
        fail(
            "final_noise_ratio must stay in [0, 1]"
        )

    taxonomy_total = (
        df[TAXONOMY_COLUMNS]
        .sum(axis=1)
        .astype(float)
    )

    if not np.allclose(
        taxonomy_total,
        df["n_articles"].astype(float),
    ):
        bad = df.loc[
            ~np.isclose(
                taxonomy_total,
                df["n_articles"].astype(float),
            ),
            GRID_COLUMNS
            + ["n_articles"]
            + TAXONOMY_COLUMNS,
        ]

        fail(
            "Taxonomy counts do not partition all "
            "articles for some configurations:\n"
            + bad.head(20).to_string(index=False)
        )

    expected_integrated = (
        df["n_TOAfirst"]
        + df["n_TOAlate"]
        + df["n_TODlate"]
    )

    if not np.allclose(
        expected_integrated,
        df["n_integrated_outliers"],
    ):
        fail(
            "n_integrated_outliers does not match "
            "TOAfirst + TOAlate + TODlate"
        )

    # This metric counts every document that was observed as
    # an outlier at least once in any cumulative time window.
    # It is therefore not required to equal the sum of the
    # final taxonomy categories involving an outlier phase.
    reported_outlier_phase = (
        df["n_outlier_phase_documents"]
        .astype(float)
    )

    taxonomy_outlier_cases = (
        expected_integrated
        + df["n_Orecent"]
        + df["n_Oold"]
    ).astype(float)

    if (
        reported_outlier_phase
        < df["n_integrated_outliers"].astype(float)
    ).any():
        fail(
            "n_outlier_phase_documents is smaller than "
            "n_integrated_outliers for some configurations"
        )

    if (
        reported_outlier_phase
        > df["n_articles"].astype(float)
    ).any():
        fail(
            "n_outlier_phase_documents exceeds n_articles "
            "for some configurations"
        )

    outlier_phase_mismatch = ~np.isclose(
        reported_outlier_phase,
        taxonomy_outlier_cases,
    )

    outlier_phase_mismatch_count = int(
        outlier_phase_mismatch.sum()
    )

    if outlier_phase_mismatch_count:
        difference = (
            reported_outlier_phase
            - taxonomy_outlier_cases
        )

        print(
            "NOTE: n_outlier_phase_documents differs from "
            "the sum of final taxonomy outlier categories "
            f"for {outlier_phase_mismatch_count}/540 runs."
        )

        print(
            "Outlier-phase difference range:",
            f"{float(difference.min()):g}",
            "to",
            f"{float(difference.max()):g}",
        )

    article_variation = (
        df.groupby("topic_slug")["n_articles"]
        .nunique()
    )

    if not article_variation.eq(1).all():
        fail(
            "n_articles unexpectedly changes inside "
            "a topic"
        )

    print("===== SOURCE VALIDATION =====")
    print("rows:", len(df))
    print(
        "unique full-grid configurations:",
        df[GRID_COLUMNS]
        .drop_duplicates()
        .shape[0],
    )
    print("topics:", len(observed_topics))
    print("models:", len(observed_models))
    print("topic/model groups:", len(topic_model_counts))
    print("configurations per topic/model: 20")
    print("STATUS: FINAL 540 GRID VALID")


def aggregate_metrics(
    df: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    aggregation = {
        "n_configs": (
            "topic_slug",
            "size",
        ),
        "n_articles": (
            "n_articles",
            "first",
        ),
    }

    for metric in METRIC_COLUMNS:
        aggregation[
            f"{metric}_mean"
        ] = (
            metric,
            "mean",
        )

        aggregation[
            f"{metric}_median"
        ] = (
            metric,
            "median",
        )

        aggregation[
            f"{metric}_min"
        ] = (
            metric,
            "min",
        )

        aggregation[
            f"{metric}_max"
        ] = (
            metric,
            "max",
        )

    return (
        df.groupby(
            group_columns,
            observed=True,
            sort=False,
        )
        .agg(**aggregation)
        .reset_index()
    )


def build_plot_data(
    df: pd.DataFrame,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:
    topic_summary = aggregate_metrics(
        df,
        ["topic_slug"],
    )

    topic_summary["topic_label"] = (
        topic_summary["topic_slug"]
        .map(TOPIC_LABELS)
    )

    topic_order = {
        topic: index
        for index, topic in enumerate(TOPIC_ORDER)
    }

    topic_summary["_topic_order"] = (
        topic_summary["topic_slug"]
        .map(topic_order)
    )

    topic_summary = (
        topic_summary
        .sort_values("_topic_order")
        .drop(columns="_topic_order")
        .reset_index(drop=True)
    )

    model_summary = aggregate_metrics(
        df,
        ["topic_slug", "model_slug"],
    )

    model_summary["topic_label"] = (
        model_summary["topic_slug"]
        .map(TOPIC_LABELS)
    )

    model_summary["model_label"] = (
        model_summary["model_slug"]
        .map(MODEL_LABELS)
    )

    model_order = {
        model: index
        for index, model in enumerate(MODEL_ORDER)
    }

    model_summary["_topic_order"] = (
        model_summary["topic_slug"]
        .map(topic_order)
    )

    model_summary["_model_order"] = (
        model_summary["model_slug"]
        .map(model_order)
    )

    model_summary = (
        model_summary
        .sort_values(
            ["_topic_order", "_model_order"]
        )
        .drop(
            columns=[
                "_topic_order",
                "_model_order",
            ]
        )
        .reset_index(drop=True)
    )

    taxonomy_rows: list[dict] = []

    for topic in TOPIC_ORDER:
        topic_df = df[
            df["topic_slug"].eq(topic)
        ]

        for column in TAXONOMY_COLUMNS:
            values = topic_df[column].astype(float)

            taxonomy_rows.append(
                {
                    "topic_slug": topic,
                    "topic_label": TOPIC_LABELS[topic],
                    "taxonomy_column": column,
                    "taxonomy_label": TAXONOMY_LABELS[column],
                    "n_configs": len(values),
                    "mean_count": values.mean(),
                    "median_count": values.median(),
                    "min_count": values.min(),
                    "max_count": values.max(),
                }
            )

    taxonomy_summary = pd.DataFrame(
        taxonomy_rows
    )

    return (
        topic_summary,
        model_summary,
        taxonomy_summary,
    )


def write_plot_data(
    topic_summary: pd.DataFrame,
    model_summary: pd.DataFrame,
    taxonomy_summary: pd.DataFrame,
) -> None:
    DATA_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    topic_summary.to_csv(
        TOPIC_SUMMARY_PATH,
        index=False,
        float_format="%.10g",
    )

    model_summary.to_csv(
        MODEL_SUMMARY_PATH,
        index=False,
        float_format="%.10g",
    )

    taxonomy_summary.to_csv(
        TAXONOMY_SUMMARY_PATH,
        index=False,
        float_format="%.10g",
    )

    metadata = {
        "source": {
            "path": str(
                SOURCE_PATH.relative_to(PROJECT)
            ),
            "sha256": sha256_file(SOURCE_PATH),
            "rows": 540,
            "unique_full_grid_configurations": 540,
        },
        "grid": {
            "topics": TOPIC_ORDER,
            "models": MODEL_ORDER,
            "umap_dimensions": sorted(
                EXPECTED_DIMS
            ),
            "alignment_thresholds": sorted(
                EXPECTED_ALIGNMENTS
            ),
            "hdbscan_min_cluster_sizes": sorted(
                EXPECTED_MCS
            ),
            "configurations_per_topic": 180,
            "configurations_per_model": 60,
            "configurations_per_topic_model": 20,
        },
        "aggregation": {
            "topic_level": (
                "Mean, median, minimum, and maximum "
                "across 180 configurations per topic."
            ),
            "model_level": (
                "Mean, median, minimum, and maximum "
                "across 20 configurations per "
                "topic/model pair."
            ),
        },
        "validation_notes": {
            "n_outlier_phase_documents": (
                "Number of documents whose first_outlier_index "
                "is non-null, meaning they were observed as an "
                "outlier at least once in any cumulative window. "
                "This metric is bounded by n_integrated_outliers "
                "and n_articles, but is not required to equal the "
                "sum of final taxonomy outlier categories."
            ),
        },
        "palette": {
            "name": CMAP_NAME,
            "topic_positions": {
                "T10211_drug_discovery": 0.18,
                "T11273_gnn": 0.55,
                "T10320_neural_networks": 0.82,
            },
            "taxonomy_positions": (
                TAXONOMY_COLOR_POSITIONS
            ),
        },
        "figures": sorted(
            EXPECTED_FIGURE_STEMS
        ),
        "redundancy_policy": {
            "comparison_dashboard": (
                "Removed because it duplicates "
                "individual topic-level figures."
            ),
            "theta_integrat_p90": (
                "Handled in the dedicated "
                "integration_delay result family."
            ),
            "silhouette_figures": (
                "Handled in a dedicated silhouette "
                "result family, not global_metrics."
            ),
        },
    }

    with METADATA_PATH.open(
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(
            metadata,
            handle,
            indent=2,
            sort_keys=True,
        )

        handle.write("\n")

    print("\n===== FIGURE DATA =====")
    print(
        TOPIC_SUMMARY_PATH.relative_to(PROJECT)
    )
    print(
        MODEL_SUMMARY_PATH.relative_to(PROJECT)
    )
    print(
        TAXONOMY_SUMMARY_PATH.relative_to(PROJECT)
    )
    print(
        METADATA_PATH.relative_to(PROJECT)
    )


def prepare_output_directories() -> None:
    PNG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PDF_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for directory in [PNG_DIR, PDF_DIR]:
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


def save_figure(
    fig: plt.Figure,
    stem: str,
) -> None:
    png_path = PNG_DIR / f"{stem}.png"
    pdf_path = PDF_DIR / f"{stem}.pdf"

    fig.savefig(
        png_path,
        dpi=400,
        bbox_inches="tight",
    )

    fig.savefig(
        pdf_path,
        bbox_inches="tight",
    )

    plt.close(fig)

    print(
        "Wrote:",
        png_path.relative_to(PROJECT),
    )

    print(
        "Wrote:",
        pdf_path.relative_to(PROJECT),
    )


def format_value(
    value: float,
    value_type: str,
) -> str:
    if value_type == "percentage":
        return f"{value:.1f}%"

    if abs(value) >= 1000:
        return f"{value:,.0f}"

    if np.isclose(value, round(value)):
        return f"{value:,.0f}"

    return f"{value:,.1f}"


def annotate_bars_above_whiskers(
    ax: plt.Axes,
    bars,
    displayed_values: np.ndarray,
    upper_limits: np.ndarray,
    value_type: str,
) -> None:
    for bar, displayed_value, upper_limit in zip(
        bars,
        displayed_values,
        upper_limits,
    ):
        ax.annotate(
            format_value(
                float(displayed_value),
                value_type,
            ),
            xy=(
                bar.get_x()
                + bar.get_width() / 2,
                float(upper_limit),
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#111111",
            clip_on=False,
            zorder=10,
        )


def set_dynamic_upper_limit(
    ax: plt.Axes,
    upper_values: np.ndarray,
    value_type: str,
) -> None:
    maximum = float(
        np.nanmax(upper_values)
    )

    if value_type == "percentage":
        upper = min(
            105.0,
            max(
                10.0,
                maximum * 1.22,
            ),
        )
    else:
        margin = max(
            1.0,
            maximum * 0.20,
        )

        upper = maximum + margin

    ax.set_ylim(0, upper)


def make_topic_metric_figure(
    topic_summary: pd.DataFrame,
    metric: str,
    stem: str,
    title: str,
    ylabel: str,
    value_type: str,
) -> None:
    data = (
        topic_summary
        .set_index("topic_slug")
        .loc[TOPIC_ORDER]
    )

    means = data[
        f"{metric}_mean"
    ].to_numpy(dtype=float)

    minimums = data[
        f"{metric}_min"
    ].to_numpy(dtype=float)

    maximums = data[
        f"{metric}_max"
    ].to_numpy(dtype=float)

    if value_type == "percentage":
        means = 100.0 * means
        minimums = 100.0 * minimums
        maximums = 100.0 * maximums

    positions = np.arange(
        len(TOPIC_ORDER)
    )

    fig, ax = plt.subplots(
        figsize=(8.8, 5.6)
    )

    bars = ax.bar(
        positions,
        means,
        width=0.62,
        color=[
            TOPIC_COLORS[topic]
            for topic in TOPIC_ORDER
        ],
        edgecolor="#222222",
        linewidth=0.8,
        yerr=np.vstack(
            [
                means - minimums,
                maximums - means,
            ]
        ),
        capsize=6,
        zorder=3,
    )

    ax.set_xticks(
        positions,
        [
            TOPIC_LABELS[topic]
            for topic in TOPIC_ORDER
        ],
    )

    ax.set_title(
        title,
        pad=15,
    )

    ax.set_ylabel(ylabel)
    ax.grid(
        axis="y",
        alpha=0.75,
        zorder=0,
    )

    ax.set_axisbelow(True)

    set_dynamic_upper_limit(
        ax,
        maximums,
        value_type,
    )

    annotate_bars_above_whiskers(
        ax,
        bars,
        means,
        maximums,
        value_type,
    )

    ax.text(
        0.01,
        -0.17,
        (
            "Bars: mean across 180 configurations "
            "per topic. Whiskers: minimum–maximum."
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    fig.tight_layout()
    save_figure(fig, stem)


def make_model_metric_figure(
    model_summary: pd.DataFrame,
    metric: str,
    stem: str,
    title: str,
    ylabel: str,
    value_type: str,
) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(14.5, 13.0),
    )

    for ax, topic in zip(
        axes,
        TOPIC_ORDER,
    ):
        topic_data = (
            model_summary[
                model_summary[
                    "topic_slug"
                ].eq(topic)
            ]
            .set_index("model_slug")
            .loc[MODEL_ORDER]
        )

        means = topic_data[
            f"{metric}_mean"
        ].to_numpy(dtype=float)

        minimums = topic_data[
            f"{metric}_min"
        ].to_numpy(dtype=float)

        maximums = topic_data[
            f"{metric}_max"
        ].to_numpy(dtype=float)

        if value_type == "percentage":
            means = 100.0 * means
            minimums = 100.0 * minimums
            maximums = 100.0 * maximums

        positions = np.arange(
            len(MODEL_ORDER)
        )

        bars = ax.bar(
            positions,
            means,
            width=0.68,
            color=[
                MODEL_COLORS[model]
                for model in MODEL_ORDER
            ],
            edgecolor="#222222",
            linewidth=0.65,
            yerr=np.vstack(
                [
                    means - minimums,
                    maximums - means,
                ]
            ),
            capsize=4,
            zorder=3,
        )

        ax.set_xticks(
            positions,
            [
                MODEL_LABELS[model]
                for model in MODEL_ORDER
            ],
        )

        ax.tick_params(
            axis="x",
            labelsize=8,
        )

        ax.set_title(
            TOPIC_LABELS[topic],
            pad=11,
            color=TOPIC_COLORS[topic],
            fontweight="bold",
        )

        ax.set_ylabel(ylabel)
        ax.grid(
            axis="y",
            alpha=0.75,
            zorder=0,
        )

        ax.set_axisbelow(True)

        set_dynamic_upper_limit(
            ax,
            maximums,
            value_type,
        )

        annotate_bars_above_whiskers(
            ax,
            bars,
            means,
            maximums,
            value_type,
        )

    fig.suptitle(
        title,
        fontsize=17,
        y=0.995,
    )

    fig.text(
        0.01,
        0.005,
        (
            "Bars: mean across 20 configurations "
            "per topic/model pair. "
            "Whiskers: minimum–maximum."
        ),
        ha="left",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.025, 1, 0.98)
    )

    save_figure(fig, stem)


def make_taxonomy_figure(
    taxonomy_summary: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(
        nrows=3,
        ncols=1,
        figsize=(12.5, 13.0),
    )

    for ax, topic in zip(
        axes,
        TOPIC_ORDER,
    ):
        topic_data = (
            taxonomy_summary[
                taxonomy_summary[
                    "topic_slug"
                ].eq(topic)
            ]
            .set_index(
                "taxonomy_column"
            )
            .loc[TAXONOMY_COLUMNS]
        )

        means = topic_data[
            "mean_count"
        ].to_numpy(dtype=float)

        minimums = topic_data[
            "min_count"
        ].to_numpy(dtype=float)

        maximums = topic_data[
            "max_count"
        ].to_numpy(dtype=float)

        positions = np.arange(
            len(TAXONOMY_COLUMNS)
        )

        bars = ax.bar(
            positions,
            means,
            width=0.68,
            color=[
                TAXONOMY_COLORS[column]
                for column in TAXONOMY_COLUMNS
            ],
            edgecolor="#222222",
            linewidth=0.65,
            yerr=np.vstack(
                [
                    means - minimums,
                    maximums - means,
                ]
            ),
            capsize=4,
            zorder=3,
        )

        ax.set_xticks(
            positions,
            [
                TAXONOMY_LABELS[column]
                for column in TAXONOMY_COLUMNS
            ],
        )

        ax.set_title(
            TOPIC_LABELS[topic],
            pad=11,
            color=TOPIC_COLORS[topic],
            fontweight="bold",
        )

        ax.set_ylabel(
            "Mean document count"
        )

        ax.grid(
            axis="y",
            alpha=0.75,
            zorder=0,
        )

        ax.set_axisbelow(True)

        set_dynamic_upper_limit(
            ax,
            maximums,
            "count",
        )

        annotate_bars_above_whiskers(
            ax,
            bars,
            means,
            maximums,
            "count",
        )

    fig.suptitle(
        "Average document taxonomy by topic",
        fontsize=17,
        y=0.995,
    )

    fig.text(
        0.01,
        0.005,
        (
            "Bars: mean across 180 configurations "
            "per topic. Whiskers: minimum–maximum."
        ),
        ha="left",
        va="bottom",
        fontsize=9,
    )

    fig.tight_layout(
        rect=(0, 0.025, 1, 0.98)
    )

    save_figure(
        fig,
        "global_taxonomy_cases_by_topic",
    )


def main() -> None:
    print(
        "===== GENERATE GLOBAL-METRICS FIGURES ====="
    )

    print("Project:", PROJECT)
    print("Source:", SOURCE_PATH)
    print("Figure directory:", FIGURE_DIR)

    if not SOURCE_PATH.exists():
        fail(
            f"Missing source summary: {SOURCE_PATH}"
        )

    df = pd.read_csv(SOURCE_PATH)

    validate_summary(df)

    (
        topic_summary,
        model_summary,
        taxonomy_summary,
    ) = build_plot_data(df)

    write_plot_data(
        topic_summary,
        model_summary,
        taxonomy_summary,
    )

    prepare_output_directories()

    make_topic_metric_figure(
        topic_summary=topic_summary,
        metric="n_final_clusters",
        stem="global_final_clusters_by_topic",
        title=(
            "Average final clusters by topic"
        ),
        ylabel="Final clusters",
        value_type="count",
    )

    make_topic_metric_figure(
        topic_summary=topic_summary,
        metric="n_final_outliers",
        stem="global_final_outliers_by_topic",
        title=(
            "Average final outliers by topic"
        ),
        ylabel="Final outliers",
        value_type="count",
    )

    make_topic_metric_figure(
        topic_summary=topic_summary,
        metric="final_noise_ratio",
        stem=(
            "global_final_noise_ratio_by_topic"
        ),
        title=(
            "Average final noise ratio by topic"
        ),
        ylabel="Final outliers (%)",
        value_type="percentage",
    )

    make_topic_metric_figure(
        topic_summary=topic_summary,
        metric="n_global_topics",
        stem="global_topic_lineages_by_topic",
        title=(
            "Average topic lineages across time "
            "by topic"
        ),
        ylabel="Global topic lineages",
        value_type="count",
    )

    make_model_metric_figure(
        model_summary=model_summary,
        metric="n_final_clusters",
        stem="global_final_clusters_by_model",
        title=(
            "Average final clusters by embedding model"
        ),
        ylabel="Final clusters",
        value_type="count",
    )

    make_model_metric_figure(
        model_summary=model_summary,
        metric="final_noise_ratio",
        stem="global_noise_ratio_by_model",
        title=(
            "Average final noise ratio "
            "by embedding model"
        ),
        ylabel="Final outliers (%)",
        value_type="percentage",
    )

    make_taxonomy_figure(
        taxonomy_summary
    )

    png_files = sorted(
        PNG_DIR.glob("*.png")
    )

    pdf_files = sorted(
        PDF_DIR.glob("*.pdf")
    )

    png_stems = {
        path.stem
        for path in png_files
    }

    pdf_stems = {
        path.stem
        for path in pdf_files
    }

    if png_stems != EXPECTED_FIGURE_STEMS:
        fail(
            "Unexpected PNG output set. "
            f"Missing={sorted(EXPECTED_FIGURE_STEMS - png_stems)}, "
            f"extra={sorted(png_stems - EXPECTED_FIGURE_STEMS)}"
        )

    if pdf_stems != EXPECTED_FIGURE_STEMS:
        fail(
            "Unexpected PDF output set. "
            f"Missing={sorted(EXPECTED_FIGURE_STEMS - pdf_stems)}, "
            f"extra={sorted(pdf_stems - EXPECTED_FIGURE_STEMS)}"
        )

    print("\n===== FINAL OUTPUT CHECK =====")
    print("PNG figures:", len(png_files))
    print("PDF figures:", len(pdf_files))
    print("Topic-summary rows:", len(topic_summary))
    print("Model-summary rows:", len(model_summary))
    print(
        "Taxonomy-summary rows:",
        len(taxonomy_summary),
    )
    print("STATUS: SUCCESS")


if __name__ == "__main__":
    main()
