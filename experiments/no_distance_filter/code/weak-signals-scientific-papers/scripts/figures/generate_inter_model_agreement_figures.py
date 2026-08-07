#!/usr/bin/env python3
"""
Generate all final inter-model agreement figures from complete 540-configuration data.

Inputs:
  results/final_540/figure_data/inter_model_agreement/inter_model_agreement_summary.csv
  results/final_540/figure_data/inter_model_agreement/inter_model_agreement_model_level_stats.csv
  results/final_540/figure_data/inter_model_agreement/inter_model_agreement_cumulative_thresholds.csv
  results/final_540/figure_data/inter_model_agreement/inter_model_agreement_best_settings_by_topic.csv

Outputs:
  results/final_540/figure_data/inter_model_agreement/*_plot_data.csv
  results/final_540/figures/inter_model_agreement/png/*.png
  results/final_540/figures/inter_model_agreement/pdf/*.pdf
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FormatStrFormatter, MaxNLocator


PROJECT = Path(__file__).resolve().parents[2]
FINAL_ROOT = Path(
    os.environ.get(
        "FINAL_540_ROOT",
        PROJECT / "results/final_540",
    )
)
if not FINAL_ROOT.is_absolute():
    FINAL_ROOT = PROJECT / FINAL_ROOT

DATA_DIR = FINAL_ROOT / "figure_data/inter_model_agreement"
PNG_DIR = FINAL_ROOT / "figures/inter_model_agreement/png"
PDF_DIR = FINAL_ROOT / "figures/inter_model_agreement/pdf"

SUMMARY_CSV = DATA_DIR / "inter_model_agreement_summary.csv"
MODEL_LEVEL_CSV = DATA_DIR / "inter_model_agreement_model_level_stats.csv"
CUMULATIVE_CSV = DATA_DIR / "inter_model_agreement_cumulative_thresholds.csv"
BEST_CSV = DATA_DIR / "inter_model_agreement_best_settings_by_topic.csv"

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

CMAP_NAME = "cividis"
CMAP = plt.get_cmap(CMAP_NAME)

# Same visual family as silhouette heatmaps.
TOPIC_COLORS = {
    "T10211_drug_discovery": CMAP(0.18),
    "T11273_gnn": CMAP(0.55),
    "T10320_neural_networks": CMAP(0.82),
}

METRIC_COLORS = {
    "fleiss": CMAP(0.22),
    "majority": CMAP(0.78),
    "topic_T": CMAP(0.20),
    "toa": CMAP(0.82),
}

CASE_COLUMNS = [
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
]

CASE_LABELS = {
    "n_TOAfirst": "TOAfirst",
    "n_TOAlate": "TOAlate",
    "n_TODlate": "TODlate",
    "n_Tfirst": "Tfirst",
    "n_Tlate": "Tlate",
    "n_Orecent": "Orecent",
    "n_Oold": "Oold",
}

CASE_COLORS = {
    "n_TOAfirst": CMAP(0.08),
    "n_TOAlate": CMAP(0.18),
    "n_TODlate": CMAP(0.32),
    "n_Tfirst": CMAP(0.48),
    "n_Tlate": CMAP(0.62),
    "n_Orecent": CMAP(0.78),
    "n_Oold": CMAP(0.92),
}


def setup_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "xtick.labelsize": 8,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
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

    png_path = PNG_DIR / f"{name}.png"
    pdf_path = PDF_DIR / f"{name}.pdf"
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


def require_file(path: Path) -> None:
    if not path.exists() or path.stat().st_size == 0:
        raise FileNotFoundError(f"Missing or empty file: {path}")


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

    order = pd.DataFrame(rows)
    order["x_index"] = range(len(order))

    order["config_label"] = order.apply(
        lambda r: (
            f"d{int(r['umap_dim'])}\n"
            f"a={float(r['alignment_threshold']):g}\n"
            f"m={int(r['hdbscan_min_cluster_size'])}"
        ),
        axis=1,
    )

    order["config_label_short"] = order.apply(
        lambda r: (
            f"d{int(r['umap_dim'])}_"
            f"a{str(float(r['alignment_threshold'])).replace('.', 'p')}_"
            f"m{int(r['hdbscan_min_cluster_size'])}"
        ),
        axis=1,
    )

    return order


def set_zoomed_ylim(
    ax: plt.Axes,
    values,
    pad_ratio: float = 0.10,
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


def style_setting_axis(ax: plt.Axes, order: pd.DataFrame, xlabel: str) -> None:
    ax.set_xticks(order["x_index"])
    ax.set_xticklabels(order["config_label"], rotation=0, ha="center")

    ax.grid(True, axis="y", linestyle="--", alpha=0.45)
    ax.grid(True, axis="x", linestyle=":", alpha=0.22)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.set_xlabel(xlabel)

    for sep in [3.5, 7.5, 11.5, 15.5]:
        ax.axvline(sep, color="#bdbdbd", linewidth=0.8, alpha=0.55)


def clean_model_label(model: str) -> str:
    replacements = {
        "paraphrase_multilingual_minilm_l12_v2": "MiniLM-L12",
        "paraphrase_multilingual_mpnet_base_v2": "multilingual-mpnet",
        "multilingual_e5_large": "multilingual-e5",
        "snowflake_arctic_embed_l_v2": "snowflake-arctic",
        "qwen3_embedding_0_6b": "Qwen3-0.6B",
        "bge_small_en_v1_5": "BGE-small",
        "all_mpnet_base_v2": "all-mpnet",
        "bge_m3": "BGE-M3",
        "labse": "LaBSE",
    }

    out = str(model)

    for old, new in replacements.items():
        out = out.replace(old, new)

    return out.replace("_", "-")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    for p in [SUMMARY_CSV, MODEL_LEVEL_CSV, CUMULATIVE_CSV, BEST_CSV]:
        require_file(p)

    summary = pd.read_csv(SUMMARY_CSV)
    model_level = pd.read_csv(MODEL_LEVEL_CSV)
    cumulative = pd.read_csv(CUMULATIVE_CSV)
    best = pd.read_csv(BEST_CSV)

    order = make_order_table()

    summary = summary[
        summary["topic_slug"].isin(TOPIC_ORDER)
        & summary["umap_dim"].isin(DIMS)
        & summary["alignment_threshold"].isin(ALIGNS)
        & summary["hdbscan_min_cluster_size"].isin(MCS_VALUES)
    ].copy()

    model_level = model_level[
        model_level["topic_slug"].isin(TOPIC_ORDER)
        & model_level["umap_dim"].isin(DIMS)
        & model_level["alignment_threshold"].isin(ALIGNS)
        & model_level["hdbscan_min_cluster_size"].isin(MCS_VALUES)
    ].copy()

    cumulative = cumulative[
        cumulative["topic_slug"].isin(TOPIC_ORDER)
        & cumulative["umap_dim"].isin(DIMS)
        & cumulative["alignment_threshold"].isin(ALIGNS)
        & cumulative["hdbscan_min_cluster_size"].isin(MCS_VALUES)
    ].copy()

    if len(summary) != 60:
        raise ValueError(f"Expected 60 rows in summary, got {len(summary)}")

    if len(model_level) != 540:
        raise ValueError(f"Expected 540 rows in model_level, got {len(model_level)}")

    if len(cumulative) != 540:
        raise ValueError(f"Expected 540 rows in cumulative, got {len(cumulative)}")

    summary = summary.drop(
        columns=[c for c in ["x_index", "config_label", "config_label_short"] if c in summary.columns],
        errors="ignore",
    )

    summary = summary.merge(
        order,
        on=["umap_dim", "alignment_threshold", "hdbscan_min_cluster_size"],
        how="left",
    )

    summary["dataset_label"] = summary["topic_slug"].map(TOPIC_LABELS).fillna(summary["topic_slug"])
    summary = summary.sort_values(["topic_slug", "x_index"])

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    order.to_csv(DATA_DIR / "inter_model_agreement_parameter_order.csv", index=False)
    summary.to_csv(DATA_DIR / "inter_model_agreement_global_plot_data.csv", index=False)

    dataset_summary = (
        summary.groupby(["topic_slug", "dataset_label"], dropna=False)
        .agg(
            mean_fleiss_kappa_TOA=("fleiss_kappa_TOA_binary", "mean"),
            min_fleiss_kappa_TOA=("fleiss_kappa_TOA_binary", "min"),
            max_fleiss_kappa_TOA=("fleiss_kappa_TOA_binary", "max"),
            mean_majority_agreement_TOA=("majority_agreement_TOA_binary", "mean"),
            min_majority_agreement_TOA=("majority_agreement_TOA_binary", "min"),
            max_majority_agreement_TOA=("majority_agreement_TOA_binary", "max"),
            mean_fleiss_kappa_delay=("fleiss_kappa_delay_multiclass", "mean"),
            min_fleiss_kappa_delay=("fleiss_kappa_delay_multiclass", "min"),
            max_fleiss_kappa_delay=("fleiss_kappa_delay_multiclass", "max"),
            mean_majority_agreement_delay=("majority_agreement_delay_multiclass", "mean"),
            min_majority_agreement_delay=("majority_agreement_delay_multiclass", "min"),
            max_majority_agreement_delay=("majority_agreement_delay_multiclass", "max"),
            n_parameter_settings=("x_index", "count"),
        )
        .reset_index()
    )

    dataset_summary.to_csv(DATA_DIR / "inter_model_agreement_dataset_summary.csv", index=False)

    metadata_path = DATA_DIR / "inter_model_agreement_metadata.json"
    metadata = {}
    if metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata.update({
        "script": "scripts/figures/generate_inter_model_agreement_figures.py",
        "source_experiment_grid": "540 configurations",
        "input_files": [
            str(SUMMARY_CSV.relative_to(PROJECT)),
            str(MODEL_LEVEL_CSV.relative_to(PROJECT)),
            str(CUMULATIVE_CSV.relative_to(PROJECT)),
            str(BEST_CSV.relative_to(PROJECT)),
        ],
        "png_output_dir": str(PNG_DIR.relative_to(PROJECT)),
        "pdf_output_dir": str(PDF_DIR.relative_to(PROJECT)),
        "umap_dimensions": DIMS,
        "alignment_thresholds": ALIGNS,
        "hdbscan_min_cluster_size": MCS_VALUES,
        "color_map": CMAP_NAME,
        "note": "All agreement figures use the cividis visual family, consistent with the silhouette heatmaps.",
    })

    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return summary, model_level, cumulative, best, order


def plot_metric_by_setting(
    summary: pd.DataFrame,
    order: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    filename: str,
    min_pad: float,
    upper: float | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(18, 6.8))
    all_values = []

    for topic in TOPIC_ORDER:
        sub = summary[summary["topic_slug"] == topic].sort_values("x_index")
        y = sub[metric].to_numpy(dtype=float)
        all_values.extend(y)

        ax.plot(
            sub["x_index"],
            y,
            marker="o",
            linewidth=2.4,
            markersize=5.5,
            color=TOPIC_COLORS[topic],
            label=TOPIC_LABELS[topic],
        )

    ax.set_title(title, pad=16)
    ax.set_ylabel(ylabel)

    style_setting_axis(
        ax,
        order,
        xlabel="Parameter setting: UMAP dimension / alignment threshold / HDBSCAN mcs",
    )

    set_zoomed_ylim(ax, all_values, pad_ratio=0.10, min_pad=min_pad, upper=upper)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    ax.legend(frameon=True, loc="best")

    fig.tight_layout()
    save_figure(fig, filename)


def plot_global_four_panel(summary: pd.DataFrame, order: pd.DataFrame) -> None:
    specs = [
        ("fleiss_kappa_TOA_binary", "Fleiss' κ — TOA labels", "Fleiss' κ", 0.006, None),
        ("majority_agreement_TOA_binary", "Majority agreement — TOA labels", "Majority agreement", 0.0015, 1.0),
        ("fleiss_kappa_delay_multiclass", "Fleiss' κ — delay labels", "Fleiss' κ", 0.006, None),
        ("majority_agreement_delay_multiclass", "Majority agreement — delay labels", "Majority agreement", 0.004, 1.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex=True)

    for ax, (metric, title, ylabel, min_pad, upper) in zip(axes.ravel(), specs):
        all_values = []

        for topic in TOPIC_ORDER:
            sub = summary[summary["topic_slug"] == topic].sort_values("x_index")
            y = sub[metric].to_numpy(dtype=float)
            all_values.extend(y)

            ax.plot(
                sub["x_index"],
                y,
                marker="o",
                linewidth=2.1,
                markersize=4.8,
                color=TOPIC_COLORS[topic],
                label=TOPIC_LABELS[topic],
            )

        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)

        style_setting_axis(ax, order, xlabel="Parameter setting")
        set_zoomed_ylim(ax, all_values, pad_ratio=0.10, min_pad=min_pad, upper=upper)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    axes[0, 0].legend(frameon=True, ncol=3, loc="upper center", bbox_to_anchor=(1.08, 1.25))

    fig.suptitle("Inter-model agreement across the final 540-configuration grid", y=1.01)
    fig.tight_layout()
    save_figure(fig, "inter_model_agreement_global_metrics")


def plot_dataset_four_panel(summary: pd.DataFrame, order: pd.DataFrame, topic: str) -> None:
    sub = summary[summary["topic_slug"] == topic].sort_values("x_index")
    label = TOPIC_LABELS[topic]

    specs = [
        ("fleiss_kappa_TOA_binary", "Fleiss' κ — TOA labels", "Fleiss' κ", METRIC_COLORS["fleiss"], 0.006, None),
        ("majority_agreement_TOA_binary", "Majority agreement — TOA labels", "Majority agreement", METRIC_COLORS["majority"], 0.0015, 1.0),
        ("fleiss_kappa_delay_multiclass", "Fleiss' κ — delay labels", "Fleiss' κ", METRIC_COLORS["fleiss"], 0.006, None),
        ("majority_agreement_delay_multiclass", "Majority agreement — delay labels", "Majority agreement", METRIC_COLORS["majority"], 0.004, 1.0),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex=True)

    for ax, (metric, title, ylabel, color, min_pad, upper) in zip(axes.ravel(), specs):
        y = sub[metric].to_numpy(dtype=float)

        ax.plot(
            sub["x_index"],
            y,
            marker="o",
            linewidth=2.3,
            markersize=5.0,
            color=color,
        )

        ax.set_title(title, pad=10)
        ax.set_ylabel(ylabel)

        style_setting_axis(ax, order, xlabel="Parameter setting")
        set_zoomed_ylim(ax, y, pad_ratio=0.12, min_pad=min_pad, upper=upper)

        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))

    fig.suptitle(f"Inter-model agreement by parameter setting — {label}", y=1.01)
    fig.tight_layout()
    save_figure(fig, f"inter_model_agreement_{topic}")


def best_row_for_topic(best: pd.DataFrame, topic: str) -> pd.Series:
    rows = best[best["topic_slug"] == topic]

    if rows.empty:
        raise ValueError(f"No best setting found for topic: {topic}")

    return rows.iloc[0]


def filter_best_setting(df: pd.DataFrame, best_row: pd.Series) -> pd.DataFrame:
    return df[
        (df["topic_slug"] == best_row["topic_slug"])
        & (df["umap_dim"] == best_row["umap_dim"])
        & (df["alignment_threshold"] == best_row["alignment_threshold"])
        & (df["hdbscan_min_cluster_size"] == best_row["hdbscan_min_cluster_size"])
    ].copy()


def plot_cumulative_agreement(cumulative: pd.DataFrame, best: pd.DataFrame) -> None:
    all_rows = []

    for topic in TOPIC_ORDER:
        row = best_row_for_topic(best, topic)
        sub = filter_best_setting(cumulative, row).sort_values("N_models")
        all_rows.append(sub)

        label = TOPIC_LABELS[topic]

        fig, ax = plt.subplots(figsize=(11.5, 6.4))

        ax.plot(
            sub["N_models"],
            sub["prop_at_least_N_models_T"],
            marker="o",
            linewidth=2.7,
            markersize=6,
            color=METRIC_COLORS["topic_T"],
            label="Integrated to topic (T)",
        )

        ax.plot(
            sub["N_models"],
            sub["prop_at_least_N_models_TOA"],
            marker="o",
            linewidth=2.7,
            markersize=6,
            color=METRIC_COLORS["toa"],
            label="Anticipatory outlier (TOA)",
        )

        ax.set_title(
            f"Cumulative inter-model agreement — {label}\n"
            f"Best setting: d={int(row['umap_dim'])}, "
            f"a={float(row['alignment_threshold']):g}, "
            f"mcs={int(row['hdbscan_min_cluster_size'])}",
            pad=14,
        )

        ax.set_xlabel("At least N models agree")
        ax.set_ylabel("Proportion of articles")
        ax.set_xticks(sorted(sub["N_models"].unique()))
        ax.set_ylim(0, 1.02)
        ax.grid(True, linestyle="--", alpha=0.38)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, loc="upper right")

        fig.tight_layout()
        save_figure(fig, f"cumulative_agreement_{topic}")

    pd.concat(all_rows, ignore_index=True).to_csv(
        DATA_DIR / "inter_model_agreement_cumulative_best_plot_data.csv",
        index=False,
    )


def plot_taxonomy_distribution(model_level: pd.DataFrame, best: pd.DataFrame) -> None:
    all_rows = []

    for topic in TOPIC_ORDER:
        row = best_row_for_topic(best, topic)
        sub = filter_best_setting(model_level, row).copy()
        sub["model_label"] = sub["model_slug"].apply(clean_model_label)
        sub = sub.sort_values("model_label")
        all_rows.append(sub)

        label = TOPIC_LABELS[topic]
        x = np.arange(len(sub))

        fig, ax = plt.subplots(figsize=(13.5, 6.8))
        bottom = np.zeros(len(sub), dtype=float)

        for col in CASE_COLUMNS:
            vals = sub[col].to_numpy(dtype=float)

            ax.bar(
                x,
                vals,
                bottom=bottom,
                label=CASE_LABELS[col],
                color=CASE_COLORS[col],
                edgecolor="white",
                linewidth=0.4,
            )

            bottom += vals

        ax.set_title(
            f"Taxonomy case distribution by model — {label}\n"
            f"Best setting: d={int(row['umap_dim'])}, "
            f"a={float(row['alignment_threshold']):g}, "
            f"mcs={int(row['hdbscan_min_cluster_size'])}",
            pad=14,
        )

        ax.set_xlabel("Embedding model")
        ax.set_ylabel("Number of articles")
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model_label"], rotation=45, ha="right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(frameon=True, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))

        fig.tight_layout()
        save_figure(fig, f"taxonomy_distribution_{topic}")

    pd.concat(all_rows, ignore_index=True).to_csv(
        DATA_DIR / "inter_model_agreement_taxonomy_best_plot_data.csv",
        index=False,
    )


def plot_toa_share_outliers(model_level: pd.DataFrame, best: pd.DataFrame) -> None:
    all_rows = []

    for topic in TOPIC_ORDER:
        row = best_row_for_topic(best, topic)
        sub = filter_best_setting(model_level, row).copy()
        sub["model_label"] = sub["model_slug"].apply(clean_model_label)
        sub = sub.sort_values("share_TOA_among_outlier_related", ascending=False)
        all_rows.append(sub)

        label = TOPIC_LABELS[topic]
        x = np.arange(len(sub))
        colors = [CMAP(v) for v in np.linspace(0.18, 0.86, len(sub))]

        fig, ax = plt.subplots(figsize=(12.5, 6.4))

        bars = ax.bar(
            x,
            sub["share_TOA_among_outlier_related"],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )

        mean_val = float(sub["share_TOA_among_outlier_related"].mean())
        ax.axhline(mean_val, color="#333333", linestyle="--", linewidth=1.1)

        ax.text(
            len(sub) - 0.2,
            mean_val,
            f"mean={mean_val:.2f}",
            va="bottom",
            ha="right",
            fontsize=9,
            color="#333333",
        )

        for bar, value in zip(bars, sub["share_TOA_among_outlier_related"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        ax.set_title(
            f"Share of anticipatory outliers among outlier-related cases — {label}\n"
            f"Best setting: d={int(row['umap_dim'])}, "
            f"a={float(row['alignment_threshold']):g}, "
            f"mcs={int(row['hdbscan_min_cluster_size'])}",
            pad=14,
        )

        ax.set_xlabel("Embedding model")
        ax.set_ylabel("TOA / (TO + O)")
        ax.set_ylim(0, max(0.01, float(sub["share_TOA_among_outlier_related"].max()) * 1.18))
        ax.set_xticks(x)
        ax.set_xticklabels(sub["model_label"], rotation=45, ha="right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        fig.tight_layout()
        save_figure(fig, f"toa_share_outliers_{topic}")

    pd.concat(all_rows, ignore_index=True).to_csv(
        DATA_DIR / "inter_model_agreement_toa_share_best_plot_data.csv",
        index=False,
    )


def main() -> None:
    setup_style()

    PNG_DIR.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)

    summary, model_level, cumulative, best, order = load_data()

    print("Summary rows:", len(summary))
    print("Model-level rows:", len(model_level))
    print("Cumulative rows:", len(cumulative))
    print("Best-setting rows:", len(best))

    plot_global_four_panel(summary, order)

    plot_metric_by_setting(
        summary=summary,
        order=order,
        metric="fleiss_kappa_TOA_binary",
        title="Fleiss' κ for binary TOA labels across parameter settings",
        ylabel="Fleiss' κ",
        filename="fleiss_kappa_toa_global",
        min_pad=0.006,
    )

    plot_metric_by_setting(
        summary=summary,
        order=order,
        metric="majority_agreement_TOA_binary",
        title="Majority agreement for binary TOA labels across parameter settings",
        ylabel="Majority agreement",
        filename="majority_agreement_toa_global",
        min_pad=0.0015,
        upper=1.0,
    )

    plot_metric_by_setting(
        summary=summary,
        order=order,
        metric="fleiss_kappa_delay_multiclass",
        title="Fleiss' κ for delay labels across parameter settings",
        ylabel="Fleiss' κ",
        filename="fleiss_kappa_delay_global",
        min_pad=0.006,
    )

    plot_metric_by_setting(
        summary=summary,
        order=order,
        metric="majority_agreement_delay_multiclass",
        title="Majority agreement for delay labels across parameter settings",
        ylabel="Majority agreement",
        filename="majority_agreement_delay_global",
        min_pad=0.004,
        upper=1.0,
    )

    for topic in TOPIC_ORDER:
        plot_dataset_four_panel(summary, order, topic)

    plot_cumulative_agreement(cumulative, best)
    plot_taxonomy_distribution(model_level, best)
    plot_toa_share_outliers(model_level, best)

    print("Generated all final inter-model agreement figures.")
    print("PNG:", PNG_DIR.relative_to(PROJECT))
    print("PDF:", PDF_DIR.relative_to(PROJECT))
    print("DATA:", DATA_DIR.relative_to(PROJECT))


if __name__ == "__main__":
    main()
