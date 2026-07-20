from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

BASE = Path(".")
RUNS_DIR = BASE / "outputs/runs"
FIG_DATA_DIR = BASE / "outputs/figures/data"
PNG_DIR = BASE / "outputs/figures/png"
PDF_DIR = BASE / "outputs/figures/pdf"

FIG_DATA_DIR.mkdir(parents=True, exist_ok=True)
PNG_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)

topic_labels = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

# ------------------------------------------------------------
# Load pooled integration delays
# Prefer prebuilt CSV if available, otherwise rebuild from runs
# ------------------------------------------------------------
csv_path = FIG_DATA_DIR / "integration_delays_all_configs.csv"

if csv_path.exists():
    df = pd.read_csv(csv_path)
else:
    rows = []
    for p in RUNS_DIR.rglob("integration_delays.parquet"):
        try:
            d = pd.read_parquet(p)
        except Exception:
            continue
        if "integration_delay_years" not in d.columns:
            continue

        # infer topic_slug from path: outputs/runs/<topic_slug>/<model_slug>/...
        parts = p.parts
        try:
            idx = parts.index("runs")
            topic_slug = parts[idx + 1]
        except Exception:
            topic_slug = "unknown"

        d = d[["integration_delay_years"]].copy()
        d["topic_slug"] = topic_slug
        rows.append(d)

    if not rows:
        raise RuntimeError("No integration delay data found.")
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(csv_path, index=False)

df = df.dropna(subset=["integration_delay_years"]).copy()
df = df[df["integration_delay_years"] >= 0].copy()
df["topic_label"] = df["topic_slug"].map(topic_labels).fillna(df["topic_slug"])

# ------------------------------------------------------------
# Summary table with P50/P75/P90/P95
# ------------------------------------------------------------
summary_rows = []
for topic_label, sub in df.groupby("topic_label"):
    vals = sub["integration_delay_years"].astype(float)
    summary_rows.append({
        "topic_label": topic_label,
        "n_observations": len(vals),
        "mean": vals.mean(),
        "p50": vals.quantile(0.50),
        "p75": vals.quantile(0.75),
        "p90": vals.quantile(0.90),
        "p95": vals.quantile(0.95),
        "max": vals.max(),
    })

summary_df = pd.DataFrame(summary_rows).sort_values("topic_label")
summary_df.to_csv(FIG_DATA_DIR / "integration_delay_percentage_summary.csv", index=False)

# ------------------------------------------------------------
# 1) Percentage histogram + P90 per topic
# ------------------------------------------------------------
for topic_label, sub in df.groupby("topic_label"):
    vals = sub["integration_delay_years"].astype(float)
    p90 = vals.quantile(0.90)

    max_x = int(np.ceil(vals.max()))
    bins = np.arange(0, max_x + 2) - 0.5

    weights = np.ones(len(vals)) / len(vals) * 100.0

    plt.figure(figsize=(11, 6))
    plt.hist(vals, bins=bins, weights=weights, edgecolor="black")
    plt.axvline(p90, linestyle="--", linewidth=2, label=f"P90 = {p90:.1f} years")

    ymax = plt.gca().get_ylim()[1]
    plt.text(
        p90 + 0.3,
        ymax * 0.92,
        f"P90 = {p90:.1f} years",
        rotation=90,
        va="top",
        ha="left"
    )

    plt.xlabel("Integration delay ΔT = TI - TA (years)")
    plt.ylabel("Percentage of integrated outlier observations (%)")
    plt.title(f"Integration delay distribution (%) — {topic_label}")
    plt.grid(True, axis="y", alpha=0.25)
    plt.legend()
    plt.tight_layout()

    safe_name = (
        topic_label.lower()
        .replace(" ", "_")
        .replace("/", "")
        .replace("__", "_")
    )

    plt.savefig(PNG_DIR / f"integration_delay_distribution_percent_{safe_name}.png", dpi=220)
    plt.savefig(PDF_DIR / f"integration_delay_distribution_percent_{safe_name}.pdf")
    plt.close()

# ------------------------------------------------------------
# 2) Cumulative percentage curve + P90 per topic
# ------------------------------------------------------------
for topic_label, sub in df.groupby("topic_label"):
    vals = np.sort(sub["integration_delay_years"].astype(float).values)
    p90 = np.quantile(vals, 0.90)

    unique_x = np.unique(vals)
    cum_pct = [(vals <= x).mean() * 100.0 for x in unique_x]

    plt.figure(figsize=(11, 6))
    plt.step(unique_x, cum_pct, where="post", linewidth=2, label="Cumulative percentage")
    plt.axvline(p90, linestyle="--", linewidth=2, label=f"P90 = {p90:.1f} years")
    plt.axhline(90, linestyle=":", linewidth=1.8, label="90% threshold")

    plt.text(
        p90 + 0.3,
        10,
        f"P90 = {p90:.1f} years",
        rotation=90,
        va="bottom",
        ha="left"
    )

    plt.xlabel("Integration delay ΔT = TI - TA (years)")
    plt.ylabel("Cumulative percentage of integrated outlier observations (%)")
    plt.title(f"Cumulative integration delay distribution — {topic_label}")
    plt.ylim(0, 100)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    safe_name = (
        topic_label.lower()
        .replace(" ", "_")
        .replace("/", "")
        .replace("__", "_")
    )

    plt.savefig(PNG_DIR / f"integration_delay_cumulative_percent_{safe_name}.png", dpi=220)
    plt.savefig(PDF_DIR / f"integration_delay_cumulative_percent_{safe_name}.pdf")
    plt.close()

# ------------------------------------------------------------
# 3) Comparison bar chart of P90 by topic
# ------------------------------------------------------------
plot_df = summary_df.copy()

plt.figure(figsize=(9, 5))
plt.bar(plot_df["topic_label"], plot_df["p90"])
for i, v in enumerate(plot_df["p90"]):
    plt.text(i, v + 0.2, f"{v:.1f}", ha="center", va="bottom")

plt.ylabel("P90 integration delay (years)")
plt.title("P90 integration delay by topic")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()

plt.savefig(PNG_DIR / "integration_delay_p90_by_topic.png", dpi=220)
plt.savefig(PDF_DIR / "integration_delay_p90_by_topic.pdf")
plt.close()

print("Done. New figures written to:")
print(" - outputs/figures/png")
print(" - outputs/figures/pdf")
print("Summary CSV:")
print(" - outputs/figures/data/integration_delay_percentage_summary.csv")
