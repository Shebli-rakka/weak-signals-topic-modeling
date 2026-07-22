#!/usr/bin/env python3
"""
Generate clean inter-model agreement figures from saved agreement metrics.

This script does not recompute agreement from parquet files.
It reads the already computed 60-row agreement table and regenerates
publication-quality PNG/PDF figures with adapted y-axis scales.

Input:
  results/final_540/figure_data/inter_model_agreement/inter_model_agreement_metrics.csv

Outputs:
  results/final_540/figure_data/inter_model_agreement/
  results/final_540/figures/inter_model_agreement/png/
  results/final_540/figures/inter_model_agreement/pdf/
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, FormatStrFormatter


PROJECT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT / "results/final_540/figure_data/inter_model_agreement"
PNG_DIR = PROJECT / "results/final_540/figures/inter_model_agreement/png"
PDF_DIR = PROJECT / "results/final_540/figures/inter_model_agreement/pdf"

METRICS_CSV = DATA_DIR / "inter_model_agreement_metrics.csv"

DIMS = [2, 5, 10, 20, 30]
ALIGNS = [0.5, 0.7]
MCS_VALUES = [5, 10]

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

# Same visual family as the silhouette heatmaps.
# The silhouette script uses the "cividis" colormap; here we sample
# distinct positions from the same colormap for line plots.
COLOR_MAP_NAME = "cividis"

_CMAP = plt.get_cmap(COLOR_MAP_NAME)

TOPIC_COLORS = {
    "T10211_drug_discovery": _CMAP(0.18),
    "T11273_gnn": _CMAP(0.55),
    "T10320_neural_networks": _CMAP(0.82),
}

METRIC_COLORS = {
    "fleiss_kappa_toa_binary": _CMAP(0.25),
    "majority_agreement_toa_binary": _CMAP(0.75),
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 16,
            "axes.labelsize": 12,
            "xtick.labelsize": 8,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "axes.edgecolor": "#222222",
            "axes.linewidth": 0.9,
            "text.color": "#111111",
            "axes.labelcolor": "#111111",
            "xtick.color": "#111111",
            "ytick.color": "#111111",
            "grid.color": "#d0d0d0",
            "grid.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_figure(fig: plt.Figure, name: str) -> None:
    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    fig.savefig(PNG_DIR / f"{name}.png", dpi=400, bbox_inches="tight")
    fig.savefig(PDF_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_order_table() -> pd.DataFrame:
    rows = []

    for dim in DIMS:
        for align in ALIGNS:
            for mcs in MCS_VALUES:
                rows.append(
                    {
                        "umap_dim": dim,
                        "alignment_threshold": align,
                        "hdbscan_min_cluster_size": mcs,
                    }
                )

    order_df = pd.DataFrame(rows)
    order_df["x_index"] = range(len(order_df))

    order_df["config_label"] = order_df.apply(
        lambda r: (
            f"d{int(r['umap_dim'])}\n"
            f"a={float(r['alignment_threshold']):g}\n"
            f"m={int(r['hdbscan_min_cluster_size'])}"
        ),
        axis=1,
    )

    order_df["config_label_short"] = order_df.apply(
        lambda r: (
            f"d{int(r['umap_dim'])}_"
            f"a{str(float(r['alignment_threshold'])).replace('.', 'p')}_"
            f"m{int(r['hdbscan_min_cluster_size'])}"
        ),
        axis=1,
    )

    return order_df


def set_zoomed_ylim(
    ax: plt.Axes,
    values,
    pad_ratio: float = 0.08,
    min_pad: float = 0.002,
    lower: float | None = None,
    upper: float | None = None,
) -> None:
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]

    if vals.size == 0:
        return

    vmin = float(vals.min())
    vmax = float(vals.max())
    vrange = vmax - vmin

    pad = max(vrange * pad_ratio, min_pad)

    ymin = vmin - pad
    ymax = vmax + pad

    if lower is not None:
        ymin = max(ymin, lower)

    if upper is not None:
        ymax = min(ymax, upper)

    if np.isclose(ymin, ymax):
        ymin -= min_pad
        ymax += min_pad

    ax.set_ylim(ymin, ymax)


def style_axis(ax: plt.Axes, order_df: pd.DataFrame, xlabel: str = "Parameter setting") -> None:
    ax.set_xticks(order_df["x_index"])
    ax.set_xticklabels(order_df["config_label"], rotation=0, ha="center")

    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.grid(True, axis="x", linestyle=":", alpha=0.22)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel(xlabel)

    # Light separators between UMAP dimension blocks.
    for sep in [3.5, 7.5, 11.5, 15.5]:
        ax.axvline(sep, color="#bdbdbd", linewidth=0.8, alpha=0.55)


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not METRICS_CSV.exists():
        raise FileNotFoundError(
            f"Missing input file: {METRICS_CSV}\n"
            "Expected the precomputed 60-row agreement metrics CSV."
        )

    res = pd.read_csv(METRICS_CSV)

    required = {
        "topic_slug",
        "umap_dim",
        "alignment_threshold",
        "hdbscan_min_cluster_size",
        "fleiss_kappa_toa_binary",
        "majority_agreement_toa_binary",
    }

    missing = sorted(required - set(res.columns))
    if missing:
        raise ValueError(f"Missing required columns in {METRICS_CSV}: {missing}")

    res = res[
        res["topic_slug"].isin(TOPIC_ORDER)
        & res["umap_dim"].isin(DIMS)
        & res["alignment_threshold"].isin(ALIGNS)
        & res["hdbscan_min_cluster_size"].isin(MCS_VALUES)
    ].copy()

    res = res.drop(
        columns=[c for c in ["x_index", "config_label", "config_label_short"] if c in res.columns],
        errors="ignore",
    )

    order_df = make_order_table()

    res = res.merge(
        order_df,
        on=["umap_dim", "alignment_threshold", "hdbscan_min_cluster_size"],
        how="left",
    )

    res["dataset_label"] = res["topic_slug"].map(TOPIC_LABELS).fillna(res["topic_slug"])
    res = res.sort_values(["topic_slug", "x_index"])

    if len(res) != 60:
        print(f"WARNING: expected 60 agreement rows, found {len(res)}.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Save the exact plotted data in a clean form.
    res.to_csv(DATA_DIR / "inter_model_agreement_plot_data.csv", index=False)
    order_df.to_csv(DATA_DIR / "inter_model_agreement_parameter_order.csv", index=False)

    dataset_summary = (
        res.groupby(["topic_slug", "dataset_label"], dropna=False)
        .agg(
            mean_fleiss_kappa=("fleiss_kappa_toa_binary", "mean"),
            min_fleiss_kappa=("fleiss_kappa_toa_binary", "min"),
            max_fleiss_kappa=("fleiss_kappa_toa_binary", "max"),
            mean_majority_agreement=("majority_agreement_toa_binary", "mean"),
            min_majority_agreement=("majority_agreement_toa_binary", "min"),
            max_majority_agreement=("majority_agreement_toa_binary", "max"),
            n_parameter_settings=("x_index", "count"),
        )
        .reset_index()
    )

    if "n_documents" in res.columns:
        docs_summary = (
            res.groupby("topic_slug")
            .agg(
                mean_n_documents=("n_documents", "mean"),
                min_n_documents=("n_documents", "min"),
                max_n_documents=("n_documents", "max"),
            )
            .reset_index()
        )
        dataset_summary = dataset_summary.merge(docs_summary, on="topic_slug", how="left")

    dataset_summary.to_csv(DATA_DIR / "inter_model_agreement_dataset_summary.csv", index=False)

    metadata = {
        "script": "scripts/generate_inter_model_agreement_figures.py",
        "input_file": str(METRICS_CSV.relative_to(PROJECT)),
        "plot_data_file": str((DATA_DIR / "inter_model_agreement_plot_data.csv").relative_to(PROJECT)),
        "data_output_dir": str(DATA_DIR.relative_to(PROJECT)),
        "png_output_dir": str(PNG_DIR.relative_to(PROJECT)),
        "pdf_output_dir": str(PDF_DIR.relative_to(PROJECT)),
        "rows_used": int(len(res)),
        "expected_rows": 60,
        "source_experiment_grid": "540 configurations",
        "umap_dimensions": DIMS,
        "alignment_thresholds": ALIGNS,
        "hdbscan_min_cluster_size": MCS_VALUES,
        "metrics": [
            "fleiss_kappa_toa_binary",
            "majority_agreement_toa_binary",
        ],
        "palette": "cividis sampled at positions 0.18, 0.55, 0.82 for datasets and 0.25, 0.75 for metrics",
        "important_design_choice": "Each metric uses an adaptive zoomed y-axis; majority agreement is not plotted on [0, 1].",
    }

    with open(DATA_DIR / "inter_model_agreement_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return res, order_df


def plot_global_metric(
    res: pd.DataFrame,
    order_df: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    filename: str,
    min_pad: float,
    lower: float | None = None,
    upper: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(18, 6.8))

    all_values = []

    for topic in TOPIC_ORDER:
        sub = res[res["topic_slug"] == topic].sort_values("x_index")
        y = sub[metric].to_numpy(dtype=float)
        all_values.extend(y)

        ax.plot(
            sub["x_index"],
            y,
            marker="o",
            linewidth=2.4,
            markersize=5.5,
            label=TOPIC_LABELS.get(topic, topic),
            color=TOPIC_COLORS[topic],
        )

    ax.set_title(title, pad=16)
    ax.set_ylabel(ylabel)

    style_axis(
        ax,
        order_df,
        xlabel="Parameter setting: UMAP dimension / alignment threshold / HDBSCAN mcs",
    )

    set_zoomed_ylim(ax, all_values, pad_ratio=0.10, min_pad=min_pad, lower=lower, upper=upper)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    ax.legend(frameon=True, loc="best")

    fig.tight_layout()
    save_figure(fig, filename)


def plot_global_two_panel(res: pd.DataFrame, order_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(19, 6.8), sharex=True)

    metric_specs = [
        (
            "fleiss_kappa_toa_binary",
            "Fleiss' κ for TOA labels",
            "Fleiss' κ",
            0.006,
            None,
            None,
        ),
        (
            "majority_agreement_toa_binary",
            "Majority agreement for TOA labels",
            "Majority agreement",
            0.0015,
            None,
            1.0,
        ),
    ]

    for ax, (metric, title, ylabel, min_pad, lower, upper) in zip(axes, metric_specs):
        all_values = []

        for topic in TOPIC_ORDER:
            sub = res[res["topic_slug"] == topic].sort_values("x_index")
            y = sub[metric].to_numpy(dtype=float)
            all_values.extend(y)

            ax.plot(
                sub["x_index"],
                y,
                marker="o",
                linewidth=2.2,
                markersize=5.0,
                label=TOPIC_LABELS.get(topic, topic),
                color=TOPIC_COLORS[topic],
            )

        ax.set_title(title, pad=12)
        ax.set_ylabel(ylabel)
        style_axis(ax, order_df, xlabel="Parameter setting")

        set_zoomed_ylim(ax, all_values, pad_ratio=0.10, min_pad=min_pad, lower=lower, upper=upper)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    axes[0].legend(
        frameon=True,
        ncol=3,
        loc="upper center",
        bbox_to_anchor=(1.08, 1.22),
    )

    fig.suptitle("Inter-model agreement across the final 540-configuration grid", y=1.04)
    fig.tight_layout()
    save_figure(fig, "inter_model_agreement_global_metrics")


def plot_dataset_two_panel(res: pd.DataFrame, order_df: pd.DataFrame, topic: str) -> None:
    sub = res[res["topic_slug"] == topic].sort_values("x_index")
    label = TOPIC_LABELS.get(topic, topic)

    fig, axes = plt.subplots(1, 2, figsize=(19, 6.8), sharex=True)

    specs = [
        (
            "fleiss_kappa_toa_binary",
            "Fleiss' κ",
            "Fleiss' κ",
            METRIC_COLORS["fleiss_kappa_toa_binary"],
            "o",
            0.006,
            None,
            None,
        ),
        (
            "majority_agreement_toa_binary",
            "Majority agreement",
            "Majority agreement",
            METRIC_COLORS["majority_agreement_toa_binary"],
            "s",
            0.0015,
            None,
            1.0,
        ),
    ]

    for ax, (metric, title, ylabel, color, marker, min_pad, lower, upper) in zip(axes, specs):
        y = sub[metric].to_numpy(dtype=float)

        ax.plot(
            sub["x_index"],
            y,
            marker=marker,
            linewidth=2.5,
            markersize=5.5,
            color=color,
        )

        ax.set_title(title, pad=12)
        ax.set_ylabel(ylabel)
        style_axis(ax, order_df, xlabel="Parameter setting")

        set_zoomed_ylim(ax, y, pad_ratio=0.12, min_pad=min_pad, lower=lower, upper=upper)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    fig.suptitle(f"Inter-model agreement by parameter setting — {label}", y=1.04)
    fig.tight_layout()
    save_figure(fig, f"inter_model_agreement_{topic}")


def main() -> None:
    setup_style()

    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    res, order_df = prepare_data()

    print("Rows used:", len(res))
    print("Rows per dataset:")
    print(res["topic_slug"].value_counts().to_string())

    plot_global_two_panel(res, order_df)

    plot_global_metric(
        res=res,
        order_df=order_df,
        metric="fleiss_kappa_toa_binary",
        title="Fleiss' κ for binary TOA labels across parameter settings",
        ylabel="Fleiss' κ",
        filename="fleiss_kappa_toa_global",
        min_pad=0.006,
    )

    plot_global_metric(
        res=res,
        order_df=order_df,
        metric="majority_agreement_toa_binary",
        title="Majority agreement for binary TOA labels across parameter settings",
        ylabel="Majority agreement",
        filename="majority_agreement_toa_global",
        min_pad=0.0015,
        upper=1.0,
    )

    for topic in TOPIC_ORDER:
        plot_dataset_two_panel(res, order_df, topic)

    print("Generated inter-model agreement figures.")
    print(f"Data: {DATA_DIR.relative_to(PROJECT)}")
    print(f"PNG:  {PNG_DIR.relative_to(PROJECT)}")
    print(f"PDF:  {PDF_DIR.relative_to(PROJECT)}")


if __name__ == "__main__":
    main()
