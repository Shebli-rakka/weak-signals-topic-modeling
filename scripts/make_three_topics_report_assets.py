#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import PROJECT_DIR


REPORT_DIR = PROJECT_DIR / "outputs/report_pdf"
FIG_DIR = REPORT_DIR / "figures"
TAB_DIR = REPORT_DIR / "tables"
SUMMARY_PATH = PROJECT_DIR / "outputs/reports/topic_modeling_all_runs_summary.csv"
SHORTLIST_PATH = PROJECT_DIR / "outputs/reports/TOAfirst_manual_validation_shortlist.csv"
SCORE = "silhouette_sampled_final_window"
TOPIC_LABELS = {
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
    "T10211_drug_discovery": "Drug Discovery",
}
CASE_COLS = ["n_TOAfirst", "n_TOAlate", "n_TODlate", "n_Tfirst", "n_Tlate", "n_Orecent", "n_Oold"]
CASE_LABELS = ["TOAfirst", "TOAlate", "TODlate", "Tfirst", "Tlate", "Orecent", "Oold"]


def ensure_dirs() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    TAB_DIR.mkdir(parents=True, exist_ok=True)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def fmt_int(x: float | int) -> str:
    return f"{int(round(float(x))):,}"


def latex_escape(value: object) -> str:
    text = (
        str(value)
        .replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    return (
        text.replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def write_latex_table(path: Path, headers: list[str], rows: list[list[object]], align: str | None = None) -> None:
    align = align or ("l" * len(headers))
    lines = [f"\\begin{{tabular}}{{{align}}}", "\\toprule"]
    lines.append(" & ".join(latex_escape(h) for h in headers) + " \\\\")
    lines.append("\\midrule")
    for row in rows:
        lines.append(" & ".join(latex_escape(x) for x in row) + " \\\\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def short_text(value: object, max_len: int = 72) -> str:
    text = (
        str(value)
        .replace("\n", " ")
        .replace("\u2010", "-")
        .replace("\u2011", "-")
        .replace("\u2012", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
        .strip()
    )
    if len(text) <= max_len:
        return text
    return text[: max_len - 3].rstrip() + "..."


def save(fig: plt.Figure, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def add_bar_labels(ax: plt.Axes, fmt: str = "{:.3f}") -> None:
    for patch in ax.patches:
        width = patch.get_width()
        ax.text(
            width + max(0.005, ax.get_xlim()[1] * 0.01),
            patch.get_y() + patch.get_height() / 2,
            fmt.format(width),
            va="center",
            ha="left",
            fontsize=8,
        )


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["topic_label"] = df["topic_slug"].map(TOPIC_LABELS).fillna(df["topic_slug"])
    df["toa_count"] = df["n_TOAfirst"] + df["n_TOAlate"]
    df["outlier_related_count"] = df["n_TOAfirst"] + df["n_TOAlate"] + df["n_TODlate"] + df["n_Orecent"] + df["n_Oold"]
    df["toa_ratio_articles"] = df["toa_count"] / df["n_articles"]
    df["toa_ratio_outlier_related"] = np.where(
        df["outlier_related_count"] > 0,
        df["toa_count"] / df["outlier_related_count"],
        np.nan,
    )
    df["topic_case_total"] = df[CASE_COLS].sum(axis=1)
    return df


def write_summary_tables(df: pd.DataFrame) -> None:
    summary = (
        df.groupby(["topic_slug", "topic_label"])
        .agg(
            runs=("config_id", "count"),
            articles=("n_articles", "max"),
            max_sil=(SCORE, "max"),
            mean_sil=(SCORE, "mean"),
            min_noise=("final_noise_ratio", "min"),
            mean_noise=("final_noise_ratio", "mean"),
            max_toa_share=("toa_ratio_articles", "max"),
            mean_toa_share=("toa_ratio_articles", "mean"),
            theta_med=("theta_integrat_p90", "median"),
        )
        .reset_index()
    )
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            [
                row["topic_label"],
                fmt_int(row["articles"]),
                fmt_int(row["runs"]),
                f"{row['max_sil']:.3f}",
                f"{row['mean_sil']:.3f}",
                pct(row["min_noise"]),
                pct(row["max_toa_share"]),
                f"{row['theta_med']:.1f}",
            ]
        )
    write_latex_table(
        TAB_DIR / "dataset_summary.tex",
        ["Dataset", "Articles", "Runs", "Best sil.", "Mean sil.", "Min noise", "Max TOA/art.", "Med. theta"],
        rows,
        align="lrrrrrrr",
    )

    best = df.sort_values(SCORE, ascending=False).groupby("topic_slug", as_index=False).head(1)
    rows = []
    for _, row in best.sort_values("topic_label").iterrows():
        rows.append(
            [
                row["topic_label"],
                row["model_slug"],
                int(row["umap_dim"]),
                row["alignment_threshold"],
                int(row["hdbscan_min_cluster_size"]),
                f"{row[SCORE]:.3f}",
                pct(row["final_noise_ratio"]),
                fmt_int(row["n_final_clusters"]),
                pct(row["toa_ratio_articles"]),
            ]
        )
    write_latex_table(
        TAB_DIR / "best_configurations.tex",
        ["Dataset", "Model", "d", "align", "mcs", "Sil.", "Noise", "Clusters", "TOA/art."],
        rows,
        align="llrrrrrrr",
    )

    model_rank_rows = []
    model_scores = (
        df.groupby(["topic_slug", "topic_label", "model_slug"])
        .agg(mean_sil=(SCORE, "mean"), mean_noise=("final_noise_ratio", "mean"), mean_toa=("toa_ratio_articles", "mean"))
        .reset_index()
    )
    for topic_slug, group in model_scores.groupby("topic_slug"):
        top = group.sort_values("mean_sil", ascending=False).head(5)
        for rank, (_, row) in enumerate(top.iterrows(), start=1):
            model_rank_rows.append(
                [
                    row["topic_label"],
                    rank,
                    row["model_slug"],
                    f"{row['mean_sil']:.3f}",
                    pct(row["mean_noise"]),
                    pct(row["mean_toa"]),
                ]
            )
    write_latex_table(
        TAB_DIR / "top_models_by_dataset.tex",
        ["Dataset", "Rank", "Model", "Mean sil.", "Mean noise", "Mean TOA/art."],
        model_rank_rows,
        align="lrlrrr",
    )


def plot_dataset_overview(df: pd.DataFrame) -> None:
    overview = (
        df.groupby(["topic_slug", "topic_label"])
        .agg(
            n_articles=("n_articles", "max"),
            best_sil=(SCORE, "max"),
            min_noise=("final_noise_ratio", "min"),
            best_toa=("toa_ratio_articles", "max"),
        )
        .reset_index()
        .sort_values("topic_label")
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    colors = ["#2F6F9F", "#4B8F8C", "#C06C47"]
    panels = [
        ("n_articles", "Articles", "{:,.0f}"),
        ("best_sil", "Best silhouette", "{:.3f}"),
        ("min_noise", "Minimum final noise ratio", "{:.2f}"),
        ("best_toa", "Maximum TOA share among articles", "{:.2%}"),
    ]
    for ax, (col, title, fmt) in zip(axes.ravel(), panels):
        bars = ax.bar(overview["topic_label"], overview[col], color=colors)
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.25)
        for bar, value in zip(bars, overview[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), fmt.format(value), ha="center", va="bottom", fontsize=8)
    save(fig, "dataset_overview_metrics")


def plot_heatmaps(df: pd.DataFrame) -> None:
    for topic_slug, group in df.groupby("topic_slug"):
        pivot = (
            group.groupby(["model_slug", "umap_dim"])[SCORE]
            .mean()
            .reset_index()
            .pivot(index="model_slug", columns="umap_dim", values=SCORE)
        )
        fig, ax = plt.subplots(figsize=(9, 6))
        values = pivot.values.astype(float)
        im = ax.imshow(values, cmap="Blues", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels([str(c) for c in pivot.columns])
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_title(f"{TOPIC_LABELS.get(topic_slug, topic_slug)}: mean silhouette by model and UMAP dimension")
        ax.set_xlabel("UMAP dimension")
        threshold = np.nanmin(values) + 0.58 * (np.nanmax(values) - np.nanmin(values))
        for i in range(pivot.shape[0]):
            for j in range(pivot.shape[1]):
                value = float(pivot.iloc[i, j])
                text_color = "white" if value >= threshold else "#111827"
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=7, fontweight="bold")
        fig.colorbar(im, ax=ax, label="Mean silhouette")
        save(fig, f"heatmap_silhouette_model_umap_{topic_slug}")


def plot_score_tradeoffs(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    for topic_slug, group in df.groupby("topic_slug"):
        ax.scatter(group["final_noise_ratio"], group[SCORE], s=36, alpha=0.70, label=TOPIC_LABELS.get(topic_slug, topic_slug))
    ax.set_xlabel("Final noise ratio")
    ax.set_ylabel("Silhouette score")
    ax.set_title("Silhouette versus final outlier ratio across 324 configurations")
    ax.grid(alpha=0.25)
    ax.legend()
    save(fig, "scatter_silhouette_vs_noise_all_topics")

    corr_rows = []
    for topic_slug, group in df.groupby("topic_slug"):
        metrics = group[[SCORE, "final_noise_ratio", "n_final_clusters", "toa_ratio_articles", "theta_integrat_p90"]]
        corr = metrics.corr(method="spearman")
        corr_rows.append([TOPIC_LABELS.get(topic_slug, topic_slug), f"{corr.loc[SCORE, 'final_noise_ratio']:.2f}", f"{corr.loc[SCORE, 'toa_ratio_articles']:.2f}", f"{corr.loc[SCORE, 'n_final_clusters']:.2f}"])
    write_latex_table(
        TAB_DIR / "score_agreement_spearman.tex",
        ["Dataset", "Sil. vs noise", "Sil. vs TOA/art.", "Sil. vs clusters"],
        corr_rows,
        align="lrrr",
    )


def plot_taxonomy(df: pd.DataFrame) -> None:
    best = df.sort_values(SCORE, ascending=False).groupby("topic_slug", as_index=False).head(1).copy()
    best = best.sort_values("topic_label")
    case_share = best[CASE_COLS].div(best["n_articles"], axis=0)
    fig, ax = plt.subplots(figsize=(12, 6))
    left = np.zeros(len(best))
    colors = ["#1F77B4", "#6BAED6", "#FF9F1C", "#2CA02C", "#98DF8A", "#D62728", "#FF9896"]
    for col, label, color in zip(CASE_COLS, CASE_LABELS, colors):
        vals = case_share[col].to_numpy()
        ax.barh(best["topic_label"], vals, left=left, label=label, color=color)
        left += vals
    ax.set_xlabel("Share of articles in best-silhouette run")
    ax.set_title("Taxonomy distribution in the best-silhouette configuration")
    ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, -0.32))
    ax.grid(axis="x", alpha=0.25)
    save(fig, "taxonomy_distribution_best_runs")

    toa = (
        df.groupby(["topic_slug", "topic_label", "model_slug"])["toa_ratio_outlier_related"]
        .mean()
        .reset_index()
    )
    for topic_slug, group in toa.groupby("topic_slug"):
        top = group.sort_values("toa_ratio_outlier_related", ascending=False).head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(10.5, 5.8))
        ax.barh(top["model_slug"], top["toa_ratio_outlier_related"], color="#2F6F9F")
        ax.set_xlabel("TOA / outlier-related cases")
        ax.set_title(f"{TOPIC_LABELS.get(topic_slug, topic_slug)}: anticipatory-outlier share by model")
        ax.grid(axis="x", alpha=0.25)
        add_bar_labels(ax, "{:.2f}")
        save(fig, f"toa_share_by_model_{topic_slug}")


def plot_model_score_matrix(df: pd.DataFrame) -> None:
    score_df = (
        df.groupby(["topic_slug", "topic_label", "model_slug"])
        .agg(
            silhouette=(SCORE, "mean"),
            low_noise=("final_noise_ratio", lambda x: 1 - x.mean()),
            toa_share=("toa_ratio_articles", "mean"),
            clusters=("n_final_clusters", "mean"),
        )
        .reset_index()
    )
    rows = []
    for topic_slug, group in score_df.groupby("topic_slug"):
        ranking = group.copy()
        for metric in ["silhouette", "low_noise", "toa_share", "clusters"]:
            ranking[f"rank_{metric}"] = ranking[metric].rank(ascending=False, method="min")
        ranking["mean_rank"] = ranking[[c for c in ranking.columns if c.startswith("rank_")]].mean(axis=1)
        best = ranking.sort_values("mean_rank").head(5)
        for _, row in best.iterrows():
            rows.append([row["topic_label"], row["model_slug"], f"{row['mean_rank']:.1f}", int(row["rank_silhouette"]), int(row["rank_low_noise"]), int(row["rank_toa_share"]), int(row["rank_clusters"])])
    write_latex_table(
        TAB_DIR / "model_score_agreement.tex",
        ["Dataset", "Model", "Mean rank", "Sil.", "Low noise", "TOA", "Clusters"],
        rows,
        align="llrrrrr",
    )


def plot_integration_delay_thresholds(df: pd.DataFrame) -> None:
    rows = []
    for topic_slug, group in df.groupby("topic_slug"):
        label = TOPIC_LABELS.get(topic_slug, topic_slug)
        vals = pd.to_numeric(group["theta_integrat_p90"], errors="coerce").dropna()
        rows.append(
            [
                label,
                f"{vals.min():.1f}",
                f"{vals.median():.1f}",
                f"{vals.max():.1f}",
                fmt_int(group["n_integrated_outliers"].median()),
            ]
        )
        fig, ax = plt.subplots(figsize=(8.4, 5.2))
        counts = vals.value_counts().sort_index()
        ax.bar(counts.index.astype(float), counts.values, width=0.35, color="#2F6F9F", alpha=0.88)
        ax.axvline(vals.median(), color="#F59E0B", linestyle="--", linewidth=2, label=f"median = {vals.median():.1f} y")
        ax.set_title(f"{label}: integration-delay threshold across configurations")
        ax.set_xlabel(r"$\theta_{integrat}$ = P90 of integration delays (years)")
        ax.set_ylabel("Number of configurations")
        ax.set_xticks(sorted(counts.index.astype(float)))
        ax.grid(axis="y", alpha=0.30)
        ax.legend()
        for patch in ax.patches:
            ax.text(
                patch.get_x() + patch.get_width() / 2,
                patch.get_height(),
                f"{int(patch.get_height())}",
                ha="center",
                va="bottom",
                fontsize=9,
            )
        save(fig, f"integration_delay_theta_p90_{topic_slug}")

    write_latex_table(
        TAB_DIR / "integration_delay_theta_summary.tex",
        ["Dataset", "Min P90", "Median P90", "Max P90", "Median integrated outliers"],
        rows,
        align="lrrrr",
    )


def write_manual_validation_tables() -> None:
    if not SHORTLIST_PATH.exists():
        return
    df = pd.read_csv(SHORTLIST_PATH)
    summary = (
        df.groupby("topic_label")
        .agg(
            candidates=("work_id", "count"),
            max_models=("n_TOAfirst_models", "max"),
            median_share=("share_TOAfirst_models", "median"),
            median_anticipation=("anticipation_years_median", "median"),
            max_score=("selection_score", "max"),
        )
        .reset_index()
    )
    rows = []
    for _, row in summary.iterrows():
        rows.append(
            [
                row["topic_label"],
                fmt_int(row["candidates"]),
                f"{int(row['max_models'])}/9",
                pct(row["median_share"]),
                f"{row['median_anticipation']:.1f}",
                fmt_int(row["max_score"]),
            ]
        )
    write_latex_table(
        TAB_DIR / "toa_shortlist_summary.tex",
        ["Dataset", "Candidates", "Max agreement", "Median agreement", "Median anticipation", "Max score"],
        rows,
        align="lrrrrr",
    )

    candidate_rows = []
    for topic_label, group in df.groupby("topic_label"):
        top = group.sort_values(["selection_score", "share_TOAfirst_models"], ascending=False).head(3)
        for _, row in top.iterrows():
            candidate_rows.append(
                [
                    topic_label,
                    short_text(row["title"], 66),
                    int(row["year"]) if pd.notna(row["year"]) else "",
                    f"{int(row['n_TOAfirst_models'])}/{int(row['n_models'])}",
                    f"{row['anticipation_years_median']:.1f}",
                    int(row["selection_score"]),
                ]
            )
    write_latex_table(
        TAB_DIR / "toa_shortlist_top_candidates.tex",
        ["Dataset", "Candidate article title", "Year", "Agreement", "Anticip.", "Score"],
        candidate_rows,
        align="llrrrr",
    )


def main() -> None:
    ensure_dirs()
    df = prepare(pd.read_csv(SUMMARY_PATH))
    write_summary_tables(df)
    plot_dataset_overview(df)
    plot_heatmaps(df)
    plot_score_tradeoffs(df)
    plot_taxonomy(df)
    plot_model_score_matrix(df)
    plot_integration_delay_thresholds(df)
    write_manual_validation_tables()
    print(f"Report assets written to {REPORT_DIR}")


if __name__ == "__main__":
    main()
