#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import PROJECT_DIR


def save(fig, name: str) -> None:
    png = PROJECT_DIR / "outputs/figures/png" / f"{name}.png"
    pdf = PROJECT_DIR / "outputs/figures/pdf" / f"{name}.pdf"
    png.parent.mkdir(parents=True, exist_ok=True); pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(png, dpi=300, bbox_inches="tight"); fig.savefig(pdf, bbox_inches="tight"); plt.close(fig)


def bar(df: pd.DataFrame, x: str, y: str, title: str, name: str) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(df[x].astype(str), df[y], color="#2F6F9F")
    ax.set_title(title); ax.set_ylabel(y); ax.tick_params(axis="x", rotation=35)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}" if df[y].dtype.kind == "f" else f"{int(p.get_height()):,}", (p.get_x()+p.get_width()/2, p.get_height()), textcoords="offset points", xytext=(0,5), ha="center", fontsize=8)
    save(fig, name)


def main() -> None:
    summary_path = PROJECT_DIR / "outputs/reports/topic_modeling_all_runs_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing {summary_path}. Run collect_topic_modeling_results.py first.")
    df = pd.read_csv(summary_path)
    data_dir = PROJECT_DIR / "outputs/figures/data"; data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_dir / "topic_modeling_all_runs_summary_for_figures.csv", index=False)
    if df.empty:
        print("No runs to plot.")
        return
    if "n_final_clusters" not in df.columns and "n_clusters" in df.columns:
        df["n_final_clusters"] = df["n_clusters"]
    if "final_noise_ratio" not in df.columns and "noise_ratio" in df.columns:
        df["final_noise_ratio"] = df["noise_ratio"]
    if "n_final_outliers" not in df.columns and "n_outliers" in df.columns:
        df["n_final_outliers"] = df["n_outliers"]
    if "theta_integrat_p90" not in df.columns:
        df["theta_integrat_p90"] = float("nan")
    taxonomy_cols = ["n_TOAfirst", "n_TOAlate", "n_TODlate", "n_Tfirst", "n_Tlate", "n_Orecent", "n_Oold"]
    for col in taxonomy_cols:
        if col not in df.columns:
            df[col] = 0
    topic = df.groupby("topic_slug").agg(
        n_final_clusters=("n_final_clusters", "mean"),
        final_noise_ratio=("final_noise_ratio", "mean"),
        n_final_outliers=("n_final_outliers", "mean"),
        theta_integrat_p90=("theta_integrat_p90", "mean"),
    ).reset_index()
    bar(topic, "topic_slug", "n_final_clusters", "Average final clusters by topic", "figure_global_clusters_by_topic")
    bar(topic, "topic_slug", "final_noise_ratio", "Average final noise ratio by topic", "figure_global_noise_ratio_by_topic")
    bar(topic, "topic_slug", "n_final_outliers", "Average final outliers by topic", "figure_global_outliers_by_topic")
    bar(topic, "topic_slug", "theta_integrat_p90", "Average theta_integrat P90 by topic", "figure_global_theta_by_topic")
    taxonomy = df.groupby("topic_slug")[taxonomy_cols].mean().reset_index()
    taxonomy_long = taxonomy.melt(id_vars="topic_slug", var_name="taxonomy_case", value_name="mean_count")
    fig, ax = plt.subplots(figsize=(13, 6))
    for topic_slug, group in taxonomy_long.groupby("topic_slug"):
        ax.plot(group["taxonomy_case"], group["mean_count"], marker="o", label=topic_slug)
    ax.set_title("Average Weak-Signal Taxonomy Cases by Topic")
    ax.set_ylabel("Mean document count")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.35)
    ax.legend()
    save(fig, "figure_global_taxonomy_cases_by_topic")
    for topic_slug, group in df.groupby("topic_slug"):
        model = group.groupby("model_slug").agg(
            n_final_clusters=("n_final_clusters", "mean"),
            final_noise_ratio=("final_noise_ratio", "mean"),
            theta_integrat_p90=("theta_integrat_p90", "mean"),
            n_final_outliers=("n_final_outliers", "mean"),
        ).reset_index()
        bar(model, "model_slug", "n_final_clusters", f"{topic_slug}: final clusters by model", f"figure_{topic_slug}_clusters_by_model")
        bar(model, "model_slug", "final_noise_ratio", f"{topic_slug}: final noise ratio by model", f"figure_{topic_slug}_noise_by_model")
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0,0].bar(topic["topic_slug"], topic["n_final_clusters"]); axes[0,0].set_title("Avg final clusters")
    axes[0,1].bar(topic["topic_slug"], topic["final_noise_ratio"]); axes[0,1].set_title("Avg final noise ratio")
    axes[1,0].bar(topic["topic_slug"], topic["n_final_outliers"]); axes[1,0].set_title("Avg final outliers")
    axes[1,1].bar(topic["topic_slug"], topic["theta_integrat_p90"]); axes[1,1].set_title("Avg theta P90")
    for ax in axes.ravel(): ax.tick_params(axis="x", rotation=25)
    save(fig, "figure_08_comparison_dashboard")
    print("Topic modeling figures written.")


if __name__ == "__main__":
    main()
