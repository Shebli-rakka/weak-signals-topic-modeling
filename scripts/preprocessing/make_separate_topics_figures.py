#!/usr/bin/env python3
"""Create per-topic and comparison figures for separate topic filtering."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = Path(
    os.environ.get("PREPROCESSING_OUTPUT_DIR", REPOSITORY_ROOT / "results/preprocessing")
).expanduser()

TOPICS = {
    "T10320": {"slug": "T10320_neural_networks", "label": "Neural Networks"},
    "T11273": {"slug": "T11273_gnn", "label": "Graph Neural Networks / GNN"},
    "T10211": {"slug": "T10211_drug_discovery", "label": "Drug Discovery"},
}


def style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.grid": True,
            "grid.color": "#DDE2EA",
            "grid.linewidth": 0.8,
            "font.size": 11,
            "axes.titleweight": "bold",
        }
    )


def save(fig, png_path: Path, pdf_path: Path) -> None:
    png_path.parent.mkdir(parents=True, exist_ok=True)
    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def fmt_int(ax) -> None:
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{int(value):,}"))


def annotate_bars(ax, fmt="{:,.0f}", fontsize=8) -> None:
    max_value = max((p.get_height() for p in ax.patches), default=0)
    for patch in ax.patches:
        value = patch.get_height()
        if value == 0:
            continue
        ax.annotate(fmt.format(value), (patch.get_x() + patch.get_width() / 2, value), textcoords="offset points", xytext=(0, 5), ha="center", va="bottom", fontsize=fontsize)
    if max_value > 0:
        ax.set_ylim(0, max_value * 1.16)


def topic_base(output_dir: Path, topic_id: str) -> Path:
    return output_dir / "by_topic" / TOPICS[topic_id]["slug"]


def read_required(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}. Run separate topic filtering first.")
    return pd.read_csv(path)


def clean_year_for_plot(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "year" not in out.columns:
        raise ValueError("Expected a year column for year distribution plotting.")
    out["year"] = pd.to_numeric(out["year"], errors="coerce")
    out = out.dropna(subset=["year"]).copy()
    out["year"] = out["year"].astype(int)
    return out.sort_values("year")


def plot_line(labels, values, title, ylabel, png, pdf, note: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    x = list(range(len(labels)))
    ax.plot(x, values, marker="o", linewidth=2.8, color="#2F6F9F")
    ax.set_xticks(x, labels, rotation=35, ha="right")
    ax.set_title(title, fontsize=15, pad=24 if note else 12)
    if note:
        ax.text(0.5, 1.02, note, transform=ax.transAxes, ha="center", va="bottom", color="#555555")
    ax.set_ylabel(ylabel)
    fmt_int(ax)
    span = max(values) - min(values) if values else 0
    offset = max(span * 0.035, max(values) * 0.012 if values else 1)
    for i, value in enumerate(values):
        ax.annotate(f"{int(value):,}", (i, value), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    if values:
        ax.set_ylim(max(0, min(values) - offset), max(values) + offset * 2.2)
    save(fig, png, pdf)


def plot_bar(labels, values, title, ylabel, png, pdf, color="#C44E52") -> None:
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.bar(labels, values, color=color)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.tick_params(axis="x", rotation=35)
    fmt_int(ax)
    annotate_bars(ax)
    save(fig, png, pdf)


def per_topic_figures(output_dir: Path, topic_id: str) -> None:
    info = TOPICS[topic_id]
    slug = info["slug"]
    base = topic_base(output_dir, topic_id)
    png = base / "figures/png"
    pdf = base / "figures/pdf"
    summary = read_required(base / "reports/filtering_summary.csv")
    labels = summary["step"].str.replace("step_", "", regex=False).tolist()

    plot_line(labels, summary["rows_after"].tolist(), f"{info['label']}: Article-topic Rows Remaining", "Rows", png / f"figure_01_{slug}_rows_filtering_funnel.png", pdf / f"figure_01_{slug}_rows_filtering_funnel.pdf")
    plot_line(labels, summary["unique_articles_after"].tolist(), f"{info['label']}: Unique Articles Remaining", "Unique articles", png / f"figure_02_{slug}_unique_articles_filtering_funnel.png", pdf / f"figure_02_{slug}_unique_articles_filtering_funnel.pdf", "Counts are distinct work/article IDs")
    plot_bar(labels[1:], summary["rows_removed"].tolist()[1:], f"{info['label']}: Rows Removed by Step", "Rows removed", png / f"figure_03_{slug}_rows_removed_by_step.png", pdf / f"figure_03_{slug}_rows_removed_by_step.pdf")
    removed_unique = [0] + [max(summary["unique_articles_after"].iloc[i - 1] - summary["unique_articles_after"].iloc[i], 0) for i in range(1, len(summary))]
    plot_bar(labels[1:], removed_unique[1:], f"{info['label']}: Unique Articles Removed by Step", "Unique articles removed", png / f"figure_04_{slug}_unique_articles_removed_by_step.png", pdf / f"figure_04_{slug}_unique_articles_removed_by_step.pdf", "#8172B3")

    year = clean_year_for_plot(read_required(base / "figure_data/year_distribution.csv"))
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(year["year"], year["rows"], color="#2F6F9F", linewidth=2)
    ax.set_title(f"{info['label']}: Year Distribution After Filtering")
    ax.set_xlabel("Year")
    ax.set_ylabel("Rows")
    fmt_int(ax)
    save(fig, png / f"figure_05_{slug}_year_distribution.png", pdf / f"figure_05_{slug}_year_distribution.pdf")

    dist = read_required(base / "figure_data/topic_distance_values.csv")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.hist(dist["topic_distance"].dropna(), bins=60, color="#2F6F9F", alpha=0.8)
    ax.set_title(f"{info['label']}: Topic Distance Distribution")
    ax.set_xlabel("topic_distance")
    ax.set_ylabel("Rows")
    fmt_int(ax)
    save(fig, png / f"figure_06_{slug}_topic_distance_distribution.png", pdf / f"figure_06_{slug}_topic_distance_distribution.pdf")

    wc = read_required(base / "figure_data/wordcount_values.csv")
    fig, ax = plt.subplots(figsize=(9, 5.5))
    xmax = wc["word_count"].quantile(0.995)
    for stage, color in [("before_q995", "#9E9E9E"), ("after_q995", "#2F6F9F")]:
        ax.hist(wc.loc[wc["stage"] == stage, "word_count"], bins=60, alpha=0.55, label=stage, color=color)
    ax.set_xlim(0, xmax)
    ax.set_title(f"{info['label']}: Word-count Distribution")
    ax.set_xlabel("Word count")
    ax.set_ylabel("Rows")
    ax.legend()
    fmt_int(ax)
    save(fig, png / f"figure_07_{slug}_wordcount_distribution.png", pdf / f"figure_07_{slug}_wordcount_distribution.pdf")

    availability = read_required(base / "figure_data/availability_summary.csv")
    plot_bar(availability["field"].tolist(), availability["available"].tolist(), f"{info['label']}: DOI/Title/Text Availability", "Available rows", png / f"figure_08_{slug}_availability_summary.png", pdf / f"figure_08_{slug}_availability_summary.pdf", "#55A868")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].plot(labels, summary["rows_after"], marker="o", color="#2F6F9F")
    axes[0, 0].set_title("Rows after each step")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 1].plot(labels, summary["unique_articles_after"], marker="o", color="#8172B3")
    axes[0, 1].set_title("Unique articles after each step")
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[1, 0].plot(year["year"], year["rows"], color="#55A868")
    axes[1, 0].set_title("Final year distribution")
    axes[1, 1].hist(dist["topic_distance"].dropna(), bins=50, color="#C44E52", alpha=0.75)
    axes[1, 1].set_title("Final distance distribution")
    for ax in axes.ravel():
        fmt_int(ax)
    save(fig, png / f"figure_09_{slug}_summary_dashboard.png", pdf / f"figure_09_{slug}_summary_dashboard.pdf")


def comparison_figures(output_dir: Path, topic_ids: list[str]) -> None:
    png = output_dir / "comparison/figures/png"
    pdf = output_dir / "comparison/figures/pdf"
    summary = read_required(output_dir / "comparison/separate_topics_summary.csv")
    labels = summary["label"].tolist()
    plot_bar(labels, summary["final_unique_articles"].tolist(), "Final Unique Articles by Topic", "Unique articles", png / "figure_01_comparison_final_unique_articles_by_topic.png", pdf / "figure_01_comparison_final_unique_articles_by_topic.pdf", "#2F6F9F")
    plot_bar(labels, summary["final_rows"].tolist(), "Final Article-topic Rows by Topic", "Rows", png / "figure_02_comparison_final_rows_by_topic.png", pdf / "figure_02_comparison_final_rows_by_topic.pdf", "#55A868")

    fig, ax = plt.subplots(figsize=(12, 6))
    for t in topic_ids:
        year = clean_year_for_plot(read_required(topic_base(output_dir, t) / "figure_data/year_distribution.csv"))
        ax.plot(year["year"], year["rows"], label=TOPICS[t]["label"], linewidth=2)
    ax.set_title("Final Year Distribution by Topic")
    ax.set_xlabel("Year")
    ax.set_ylabel("Rows")
    ax.legend()
    fmt_int(ax)
    save(fig, png / "figure_03_comparison_year_distribution_by_topic.png", pdf / "figure_03_comparison_year_distribution_by_topic.pdf")

    fig, ax = plt.subplots(figsize=(10, 6))
    for t in topic_ids:
        wc = read_required(topic_base(output_dir, t) / "figure_data/wordcount_values.csv")
        ax.hist(wc.loc[wc["stage"] == "after_q995", "word_count"], bins=50, alpha=0.45, label=TOPICS[t]["label"])
    ax.set_title("Final Word-count Distribution by Topic")
    ax.set_xlabel("Word count")
    ax.set_ylabel("Rows")
    ax.legend()
    fmt_int(ax)
    save(fig, png / "figure_04_comparison_wordcount_by_topic.png", pdf / "figure_04_comparison_wordcount_by_topic.pdf")

    long = read_required(output_dir / "comparison/separate_topics_filtering_summary_long.csv")
    fig, ax = plt.subplots(figsize=(12, 6))
    for label, group in long.groupby("topic_label"):
        pct = 100 * group["rows_after"] / group["rows_after"].iloc[0]
        ax.plot(group["step"].str.replace("step_", "", regex=False), pct, marker="o", label=label)
    ax.set_title("Filtering Retention Comparison by Topic")
    ax.set_ylabel("% rows retained")
    ax.tick_params(axis="x", rotation=35)
    ax.legend()
    save(fig, png / "figure_05_comparison_filtering_retention_by_topic.png", pdf / "figure_05_comparison_filtering_retention_by_topic.pdf")

    fig, ax = plt.subplots(figsize=(12, 6))
    pivot = long.pivot_table(index="step", columns="topic_label", values="unique_articles_after", aggfunc="first")
    removed = pivot.shift(1) - pivot
    removed.iloc[0] = 0
    removed.plot(kind="bar", ax=ax)
    ax.set_title("Removed Unique Articles by Step and Topic")
    ax.set_ylabel("Unique articles removed")
    ax.tick_params(axis="x", rotation=35)
    fmt_int(ax)
    save(fig, png / "figure_06_comparison_unique_removed_by_step_topic.png", pdf / "figure_06_comparison_unique_removed_by_step_topic.pdf")

    fig, ax = plt.subplots(figsize=(10, 6))
    for t in topic_ids:
        dist = read_required(topic_base(output_dir, t) / "figure_data/topic_distance_values.csv")
        ax.hist(dist["topic_distance"].dropna(), bins=50, alpha=0.45, label=TOPICS[t]["label"])
    ax.set_title("Topic Distance Distribution by Topic")
    ax.set_xlabel("topic_distance")
    ax.set_ylabel("Rows")
    ax.legend()
    fmt_int(ax)
    save(fig, png / "figure_07_comparison_topic_distance_by_topic.png", pdf / "figure_07_comparison_topic_distance_by_topic.pdf")

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    axes[0, 0].bar(labels, summary["final_unique_articles"], color="#2F6F9F")
    axes[0, 0].set_title("Final unique articles")
    annotate_bars(axes[0, 0], fontsize=8)
    axes[0, 1].bar(labels, summary["final_rows"], color="#55A868")
    axes[0, 1].set_title("Final rows")
    annotate_bars(axes[0, 1], fontsize=8)
    for t in topic_ids:
        year = clean_year_for_plot(read_required(topic_base(output_dir, t) / "figure_data/year_distribution.csv"))
        axes[1, 0].plot(year["year"], year["rows"], label=TOPICS[t]["label"])
    axes[1, 0].set_title("Year distributions")
    axes[1, 0].legend()
    for label, group in long.groupby("topic_label"):
        pct = 100 * group["rows_after"] / group["rows_after"].iloc[0]
        axes[1, 1].plot(group["step"].str.replace("step_", "", regex=False), pct, marker="o", label=label)
    axes[1, 1].set_title("Retention")
    axes[1, 1].tick_params(axis="x", rotation=35)
    axes[1, 1].legend()
    for ax in axes.ravel():
        fmt_int(ax)
    save(fig, png / "figure_08_comparison_dashboard.png", pdf / "figure_08_comparison_dashboard.pdf")


def write_readme(output_dir: Path) -> None:
    text = """# Separate Topic Figures

Figures are separated by selected topic: Neural Networks, Graph Neural Networks / GNN, and Drug Discovery.

- Row-based figures count article-topic rows.
- Unique-article figures count distinct work/article IDs.
- The Q99.5 word-count cutoff is computed separately inside each topic.
- Per-topic figures show filtering funnels, removals, year distributions, distance distributions, word-count distributions, availability, and a dashboard.
- Comparison figures summarize final sizes, retention, year/word-count/distance distributions, and removed unique articles across the three topics.
"""
    (output_dir / "FIGURES_README.md").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--topics", default="T10320,T11273,T10211")
    args = parser.parse_args()
    style()
    topic_ids = [t.strip() for t in args.topics.split(",") if t.strip()]
    for t in topic_ids:
        per_topic_figures(args.output_dir, t)
    comparison_figures(args.output_dir, topic_ids)
    write_readme(args.output_dir)
    print(f"Separate topic figures written under {args.output_dir}")


if __name__ == "__main__":
    main()
