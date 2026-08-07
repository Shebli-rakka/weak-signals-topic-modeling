#!/usr/bin/env python3

from __future__ import annotations

import json
import os
import shutil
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
        PROJECT / "results/final_540",
    )
)
if not FINAL_ROOT.is_absolute():
    FINAL_ROOT = PROJECT / FINAL_ROOT

DATA_DIR = (
    FINAL_ROOT
    / "figure_data"
    / "integration_delay"
)

FIGURE_DIR = (
    FINAL_ROOT
    / "figures"
    / "integration_delay"
)

PNG_DIR = FIGURE_DIR / "png"
PDF_DIR = FIGURE_DIR / "pdf"

PLOT_DATA_PATH = DATA_DIR / "integration_delay_plot_data.csv"
SUMMARY_PATH = DATA_DIR / "integration_delay_dataset_summary.csv"
RUN_LEVEL_PATH = DATA_DIR / "integration_delay_run_level_quantiles.csv"
BEST_CONFIGS_PATH = DATA_DIR / "integration_delay_best_configs.csv"
METADATA_PATH = DATA_DIR / "integration_delay_metadata.json"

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

CMAP_NAME = "cividis"
CMAP = plt.get_cmap(CMAP_NAME)

TOPIC_COLORS = {
    "T10211_drug_discovery": CMAP(0.18),
    "T11273_gnn": CMAP(0.55),
    "T10320_neural_networks": CMAP(0.82),
}

GRID_COLUMNS = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]

EXPECTED_DIMS = {2, 5, 10, 20, 30}
EXPECTED_ALIGNMENTS = {0.5, 0.7}
EXPECTED_MCS = {5, 10}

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


def require_file(path: Path) -> None:
    if not path.exists():
        fail(f"Required file is missing: {path}")


def prepare_output_directories() -> None:
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    for directory in [PNG_DIR, PDF_DIR]:
        for path in directory.iterdir():
            if path.is_file():
                path.unlink()
            elif path.is_dir():
                shutil.rmtree(path)


def save_figure(fig: plt.Figure, stem: str) -> None:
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

    print("Wrote:", png_path.relative_to(PROJECT))
    print("Wrote:", pdf_path.relative_to(PROJECT))


def validate_inputs(
    plot_data: pd.DataFrame,
    summary: pd.DataFrame,
    run_level: pd.DataFrame,
    best_configs: pd.DataFrame,
    metadata: dict,
) -> None:
    print("===== INPUT VALIDATION =====")

    if len(run_level) != 540:
        fail(
            "Expected 540 run-level configurations, "
            f"found {len(run_level)}"
        )

    missing_grid_columns = sorted(
        set(GRID_COLUMNS) - set(run_level.columns)
    )

    if missing_grid_columns:
        fail(
            "Run-level data is missing grid columns: "
            f"{missing_grid_columns}"
        )

    if run_level.duplicated(GRID_COLUMNS).any():
        fail("Duplicate full-grid configurations found")

    topic_counts = (
        run_level["topic_slug"]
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
            "Unexpected configuration counts by topic: "
            f"{topic_counts}"
        )

    dims = set(run_level["umap_dim"].astype(int))
    alignments = {
        round(float(value), 6)
        for value in run_level["alignment_threshold"]
    }
    mcs_values = set(
        run_level["hdbscan_min_cluster_size"].astype(int)
    )

    if dims != EXPECTED_DIMS:
        fail(f"Unexpected UMAP dimensions: {sorted(dims)}")

    if alignments != EXPECTED_ALIGNMENTS:
        fail(
            "Unexpected alignment thresholds: "
            f"{sorted(alignments)}"
        )

    if mcs_values != EXPECTED_MCS:
        fail(
            "Unexpected HDBSCAN mcs values: "
            f"{sorted(mcs_values)}"
        )

    best_mask = run_level["is_best_config"].astype(bool)

    if int(best_mask.sum()) != 15:
        fail(
            "Expected 15 best configurations, found "
            f"{int(best_mask.sum())}"
        )

    best_counts = (
        run_level.loc[best_mask, "topic_slug"]
        .value_counts()
        .sort_index()
        .to_dict()
    )

    expected_best_counts = {
        topic: 5
        for topic in TOPIC_ORDER
    }

    if best_counts != expected_best_counts:
        fail(
            "Unexpected best-configuration counts: "
            f"{best_counts}"
        )

    if len(best_configs) != 15:
        fail(
            "Expected 15 rows in the saved best-config table, "
            f"found {len(best_configs)}"
        )

    expected_scopes = {
        "all_540_configs",
        "best_configs",
    }

    observed_scopes = set(
        plot_data["dataset_scope"].astype(str)
    )

    if observed_scopes != expected_scopes:
        fail(
            "Unexpected plot-data scopes: "
            f"{sorted(observed_scopes)}"
        )

    if len(summary) != 6:
        fail(
            "Expected six summary rows "
            "(three topics × two scopes), "
            f"found {len(summary)}"
        )

    for scope in sorted(expected_scopes):
        scoped = plot_data[
            plot_data["dataset_scope"].eq(scope)
        ]

        topics = set(scoped["topic_slug"].astype(str))

        if topics != set(TOPIC_ORDER):
            fail(
                f"Scope {scope} does not contain all topics: "
                f"{sorted(topics)}"
            )

        for topic in TOPIC_ORDER:
            sub = scoped[
                scoped["topic_slug"].eq(topic)
            ].sort_values("delay_years")

            if sub.empty:
                fail(f"No plot data for {scope}, {topic}")

            counts = pd.to_numeric(
                sub["count"],
                errors="raise",
            )

            if (counts < 0).any():
                fail(f"Negative delay counts for {scope}, {topic}")

            totals = pd.to_numeric(
                sub["total_count"],
                errors="raise",
            ).unique()

            if len(totals) != 1:
                fail(
                    f"Inconsistent total_count for {scope}, {topic}"
                )

            if int(counts.sum()) != int(totals[0]):
                fail(
                    f"Counts do not sum to total_count for "
                    f"{scope}, {topic}"
                )

            cumulative = pd.to_numeric(
                sub["cumulative_percentage"],
                errors="raise",
            ).to_numpy()

            survival = pd.to_numeric(
                sub["survival"],
                errors="raise",
            ).to_numpy()

            if not np.all(np.diff(cumulative) >= -1e-10):
                fail(
                    f"Non-monotonic cumulative curve for "
                    f"{scope}, {topic}"
                )

            if not np.all(np.diff(survival) <= 1e-10):
                fail(
                    f"Non-monotonic survival curve for "
                    f"{scope}, {topic}"
                )

            if not np.isclose(cumulative[-1], 100.0):
                fail(
                    f"Final cumulative percentage is not 100 "
                    f"for {scope}, {topic}"
                )

            if not np.isclose(survival[-1], 0.0):
                fail(
                    f"Final survival is not zero for "
                    f"{scope}, {topic}"
                )

    final_grid = metadata.get("final_grid", {})

    if final_grid.get("configurations") != 540:
        fail(
            "Metadata does not confirm 540 configurations"
        )

    discovery = metadata.get("parquet_discovery", {})

    if discovery.get("files_selected_from_final_summary") != 540:
        fail(
            "Metadata does not confirm selection of 540 files"
        )

    if discovery.get("files_not_selected") != 18:
        fail(
            "Metadata does not confirm exclusion of 18 "
            "sensitivity files"
        )

    print("run-level rows:", len(run_level))
    print("best configurations:", int(best_mask.sum()))
    print("plot-data rows:", len(plot_data))
    print("summary rows:", len(summary))
    print("excluded sensitivity runs:", 18)
    print("STATUS: INPUT DATA VALID")


def make_survival_figure(
    plot_data: pd.DataFrame,
    summary: pd.DataFrame,
    scope: str,
    stem: str,
    title: str,
) -> None:
    scoped = plot_data[
        plot_data["dataset_scope"].eq(scope)
    ]

    scoped_summary = (
        summary[
            summary["dataset_scope"].eq(scope)
        ]
        .set_index("topic_slug")
    )

    fig, ax = plt.subplots(figsize=(8.4, 5.4))

    for topic in TOPIC_ORDER:
        sub = scoped[
            scoped["topic_slug"].eq(topic)
        ].sort_values("delay_years")

        p90 = float(
            scoped_summary.loc[
                topic,
                "pooled_delay_p90",
            ]
        )

        ax.step(
            sub["delay_years"],
            100.0 * sub["survival"],
            where="post",
            linewidth=2.4,
            color=TOPIC_COLORS[topic],
            label=(
                f"{TOPIC_LABELS[topic]} "
                f"(pooled P90 = {p90:g} years)"
            ),
        )

    ax.set_title(title, pad=14)
    ax.set_xlabel("Integration delay ΔT = TI − TA (years)")
    ax.set_ylabel("Not yet integrated (%)")
    ax.set_ylim(0, 101)
    ax.set_xlim(left=0)
    ax.grid(axis="both", alpha=0.75)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    save_figure(fig, stem)


def make_p90_figure(summary: pd.DataFrame) -> None:
    all_summary = (
        summary[
            summary["dataset_scope"].eq(
                "all_540_configs"
            )
        ]
        .set_index("topic_slug")
        .loc[TOPIC_ORDER]
    )

    medians = all_summary[
        "run_delay_p90_median"
    ].to_numpy(dtype=float)

    minimums = all_summary[
        "run_delay_p90_min"
    ].to_numpy(dtype=float)

    maximums = all_summary[
        "run_delay_p90_max"
    ].to_numpy(dtype=float)

    lower_errors = medians - minimums
    upper_errors = maximums - medians

    positions = np.arange(len(TOPIC_ORDER))

    fig, ax = plt.subplots(figsize=(8.2, 5.2))

    bars = ax.bar(
        positions,
        medians,
        width=0.62,
        color=[
            TOPIC_COLORS[topic]
            for topic in TOPIC_ORDER
        ],
        yerr=np.vstack(
            [lower_errors, upper_errors]
        ),
        capsize=6,
        edgecolor="#222222",
        linewidth=0.8,
    )

    ax.set_xticks(positions)
    ax.set_xticklabels(
        [
            TOPIC_LABELS[topic]
            for topic in TOPIC_ORDER
        ]
    )

    ax.set_ylabel("Integration-delay P90 (years)")
    ax.set_title(
        "Integration-delay threshold by topic",
        pad=14,
    )

    ax.grid(axis="y", alpha=0.75)
    ax.set_axisbelow(True)
    # Keep enough headroom for labels placed above the whiskers.
    upper_margin = max(2.5, 0.18 * float(max(maximums)))

    ax.set_ylim(
        0,
        float(max(maximums)) + upper_margin,
    )

    # Place each median label above the corresponding upper
    # error-bar limit so that the text never overlaps the whisker.
    for bar, median, upper_limit in zip(
        bars,
        medians,
        maximums,
    ):
        ax.annotate(
            f"{median:g}",
            xy=(
                bar.get_x() + bar.get_width() / 2,
                upper_limit,
            ),
            xytext=(0, 7),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=11,
            fontweight="bold",
            color="#111111",
            clip_on=False,
            zorder=10,
        )

    ax.text(
        0.01,
        -0.18,
        (
            "Bars: median run-level P90 across the "
            "180 configurations per topic. "
            "Whiskers: minimum–maximum."
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=9,
    )

    fig.tight_layout()
    save_figure(
        fig,
        "integration_delay_p90_by_topic",
    )


def make_distribution_figures(
    plot_data: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    all_data = plot_data[
        plot_data["dataset_scope"].eq(
            "all_540_configs"
        )
    ]

    all_summary = (
        summary[
            summary["dataset_scope"].eq(
                "all_540_configs"
            )
        ]
        .set_index("topic_slug")
    )

    for topic in TOPIC_ORDER:
        sub = all_data[
            all_data["topic_slug"].eq(topic)
        ].sort_values("delay_years")

        p90 = float(
            all_summary.loc[
                topic,
                "pooled_delay_p90",
            ]
        )

        max_delay = int(sub["delay_years"].max())

        fig, ax = plt.subplots(figsize=(8.2, 5.2))

        ax.bar(
            sub["delay_years"],
            sub["percentage"],
            width=0.82,
            color=TOPIC_COLORS[topic],
            edgecolor="#222222",
            linewidth=0.45,
        )

        ax.axvline(
            p90,
            linestyle="--",
            linewidth=1.7,
            color="#333333",
            label=f"P90 = {p90:g} years",
        )

        ax.set_title(
            f"Integration-delay distribution — "
            f"{TOPIC_LABELS[topic]}",
            pad=14,
        )

        ax.set_xlabel(
            "Integration delay ΔT = TI − TA (years)"
        )
        ax.set_ylabel("Integrated outliers (%)")
        ax.set_xlim(-0.6, max_delay + 0.8)
        ax.set_xticks(
            np.arange(0, max_delay + 1, 5)
        )
        ax.grid(axis="y", alpha=0.75)
        ax.set_axisbelow(True)
        ax.legend(frameon=False)

        fig.tight_layout()

        save_figure(
            fig,
            f"integration_delay_distribution_{topic}",
        )


def make_cumulative_figures(
    plot_data: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    all_data = plot_data[
        plot_data["dataset_scope"].eq(
            "all_540_configs"
        )
    ]

    all_summary = (
        summary[
            summary["dataset_scope"].eq(
                "all_540_configs"
            )
        ]
        .set_index("topic_slug")
    )

    for topic in TOPIC_ORDER:
        sub = all_data[
            all_data["topic_slug"].eq(topic)
        ].sort_values("delay_years")

        p90 = float(
            all_summary.loc[
                topic,
                "pooled_delay_p90",
            ]
        )

        max_delay = int(sub["delay_years"].max())

        fig, ax = plt.subplots(figsize=(8.2, 5.2))

        ax.step(
            sub["delay_years"],
            sub["cumulative_percentage"],
            where="post",
            linewidth=2.5,
            color=TOPIC_COLORS[topic],
        )

        ax.axhline(
            90,
            linestyle=":",
            linewidth=1.5,
            color="#555555",
        )

        ax.axvline(
            p90,
            linestyle="--",
            linewidth=1.7,
            color="#333333",
            label=f"P90 = {p90:g} years",
        )

        ax.set_title(
            f"Cumulative integration by delay — "
            f"{TOPIC_LABELS[topic]}",
            pad=14,
        )

        ax.set_xlabel(
            "Integration delay ΔT = TI − TA (years)"
        )
        ax.set_ylabel("Integrated outliers by this delay (%)")
        ax.set_ylim(0, 101)
        ax.set_xlim(0, max_delay)
        ax.set_xticks(
            np.arange(0, max_delay + 1, 5)
        )
        ax.grid(axis="both", alpha=0.75)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, loc="lower right")

        fig.tight_layout()

        save_figure(
            fig,
            f"integration_delay_cumulative_percent_{topic}",
        )


def main() -> None:
    print("===== GENERATE INTEGRATION-DELAY FIGURES =====")
    print("Project:", PROJECT)
    print("Data:", DATA_DIR)

    for path in [
        PLOT_DATA_PATH,
        SUMMARY_PATH,
        RUN_LEVEL_PATH,
        BEST_CONFIGS_PATH,
        METADATA_PATH,
    ]:
        require_file(path)

    plot_data = pd.read_csv(PLOT_DATA_PATH)
    summary = pd.read_csv(SUMMARY_PATH)
    run_level = pd.read_csv(RUN_LEVEL_PATH)
    best_configs = pd.read_csv(BEST_CONFIGS_PATH)

    with METADATA_PATH.open(
        "r",
        encoding="utf-8",
    ) as handle:
        metadata = json.load(handle)

    validate_inputs(
        plot_data=plot_data,
        summary=summary,
        run_level=run_level,
        best_configs=best_configs,
        metadata=metadata,
    )

    prepare_output_directories()

    make_survival_figure(
        plot_data=plot_data,
        summary=summary,
        scope="all_540_configs",
        stem=(
            "integration_delay_survival_by_topic_"
            "all_configs"
        ),
        title=(
            "Integration-delay survival curves by topic "
            "— all 540 configurations"
        ),
    )

    make_survival_figure(
        plot_data=plot_data,
        summary=summary,
        scope="best_configs",
        stem=(
            "integration_delay_survival_by_topic_"
            "best_configs"
        ),
        title=(
            "Integration-delay survival curves by topic "
            "— selected best configurations"
        ),
    )

    make_p90_figure(summary)

    make_distribution_figures(
        plot_data=plot_data,
        summary=summary,
    )

    make_cumulative_figures(
        plot_data=plot_data,
        summary=summary,
    )

    png_files = sorted(PNG_DIR.glob("*.png"))
    pdf_files = sorted(PDF_DIR.glob("*.pdf"))

    if len(png_files) != 9:
        fail(
            f"Expected 9 PNG figures, found {len(png_files)}"
        )

    if len(pdf_files) != 9:
        fail(
            f"Expected 9 PDF figures, found {len(pdf_files)}"
        )

    print("\n===== FINAL OUTPUT CHECK =====")
    print("PNG figures:", len(png_files))
    print("PDF figures:", len(pdf_files))
    print("STATUS: SUCCESS")


if __name__ == "__main__":
    main()
