from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

RUNS_DIR = Path("outputs/runs")
REPORTS_DIR = Path("outputs/reports")
PNG_DIR = Path("outputs/figures/png")
PDF_DIR = Path("outputs/figures/pdf")
DATA_DIR = Path("outputs/figures/data")

PNG_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = REPORTS_DIR / "topic_modeling_all_runs_summary.csv"

if not SUMMARY_FILE.exists():
    raise FileNotFoundError(f"Missing summary file: {SUMMARY_FILE}")

summary = pd.read_csv(SUMMARY_FILE)

delay_rows = []

for _, row in summary.iterrows():
    run_dir = Path(row["run_output_dir"])
    delay_path = run_dir / "integration_delays.parquet"

    if not delay_path.exists():
        continue

    try:
        d = pd.read_parquet(delay_path)
    except Exception as e:
        print(f"[SKIP] Cannot read {delay_path}: {e}")
        continue

    if "integration_delay_years" not in d.columns:
        print(f"[SKIP] No integration_delay_years column in {delay_path}")
        continue

    d = d[["work_id", "integration_delay_years"]].copy()
    d = d.dropna(subset=["integration_delay_years"])
    d = d[d["integration_delay_years"] >= 0]

    if len(d) == 0:
        continue

    d["config_id"] = int(row["config_id"])
    d["topic_slug"] = row["topic_slug"]
    d["model_slug"] = row["model_slug"]
    d["umap_dim"] = row["umap_dim"]
    d["alignment_threshold"] = row["alignment_threshold"]
    d["hdbscan_min_cluster_size"] = row["hdbscan_min_cluster_size"]

    delay_rows.append(d)

if not delay_rows:
    raise RuntimeError("No integration delay data found.")

delays = pd.concat(delay_rows, ignore_index=True)

delays.to_csv(DATA_DIR / "integration_delays_all_configs.csv", index=False)

topic_labels = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

delays["topic_label"] = delays["topic_slug"].map(topic_labels).fillna(delays["topic_slug"])


def survival_table(values):
    values = pd.Series(values).dropna()
    values = values[values >= 0]

    if values.empty:
        return pd.DataFrame(columns=["delay", "survival"])

    max_delay = int(values.max())
    xs = list(range(max_delay + 1))

    rows = []
    n = len(values)

    for x in xs:
        # S(t) = P(delay > t)
        s = (values > x).sum() / n
        rows.append({"delay": x, "survival": s})

    return pd.DataFrame(rows)


# ============================================================
# 1. One survival curve per topic, pooled across all configs
# ============================================================

plt.figure(figsize=(10, 6))

topic_survival_rows = []

for topic_label, sub in delays.groupby("topic_label"):
    st = survival_table(sub["integration_delay_years"])
    st["topic_label"] = topic_label
    topic_survival_rows.append(st)

    plt.step(st["delay"], st["survival"], where="post", label=topic_label)

pd.concat(topic_survival_rows, ignore_index=True).to_csv(
    DATA_DIR / "integration_delay_survival_by_topic_all_configs.csv",
    index=False,
)

plt.xlabel("Integration delay ΔT = TI - TA (years)")
plt.ylabel("Survival S(t) = P(ΔT > t)")
plt.title("Integration delay survival curves by topic — all configurations")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(PNG_DIR / "integration_delay_survival_by_topic_all_configs.png", dpi=220)
plt.savefig(PDF_DIR / "integration_delay_survival_by_topic_all_configs.pdf")
plt.close()


# ============================================================
# 2. P50 / P75 / P90 / P95 delay quantiles by topic
# ============================================================

quant_rows = []

for topic_label, sub in delays.groupby("topic_label"):
    vals = sub["integration_delay_years"].dropna()
    quant_rows.append({
        "topic_label": topic_label,
        "n_integrated_outlier_observations": len(vals),
        "p50": vals.quantile(0.50),
        "p75": vals.quantile(0.75),
        "p90": vals.quantile(0.90),
        "p95": vals.quantile(0.95),
        "max": vals.max(),
    })

quant = pd.DataFrame(quant_rows)
quant.to_csv(DATA_DIR / "integration_delay_quantiles_by_topic.csv", index=False)

print()
print("Integration delay quantiles by topic:")
print(quant.to_string(index=False))


# ============================================================
# 3. Survival curves for best configs only
# ============================================================

BEST_FILE = REPORTS_DIR / "topic_modeling_best_configs.csv"

if BEST_FILE.exists():
    best = pd.read_csv(BEST_FILE)
    best_ids = set(best["config_id"].astype(int))

    best_delays = delays[delays["config_id"].isin(best_ids)].copy()

    if len(best_delays) > 0:
        plt.figure(figsize=(10, 6))

        best_survival_rows = []

        for topic_label, sub in best_delays.groupby("topic_label"):
            st = survival_table(sub["integration_delay_years"])
            st["topic_label"] = topic_label
            best_survival_rows.append(st)

            plt.step(st["delay"], st["survival"], where="post", label=topic_label)

        pd.concat(best_survival_rows, ignore_index=True).to_csv(
            DATA_DIR / "integration_delay_survival_by_topic_best_configs.csv",
            index=False,
        )

        plt.xlabel("Integration delay ΔT = TI - TA (years)")
        plt.ylabel("Survival S(t) = P(ΔT > t)")
        plt.title("Integration delay survival curves by topic — best configurations")
        plt.grid(True, alpha=0.3)
        plt.legend()
        plt.tight_layout()

        plt.savefig(PNG_DIR / "integration_delay_survival_by_topic_best_configs.png", dpi=220)
        plt.savefig(PDF_DIR / "integration_delay_survival_by_topic_best_configs.pdf")
        plt.close()


# ============================================================
# 4. Histogram / distribution by topic
# ============================================================

for topic_label, sub in delays.groupby("topic_label"):
    safe_name = (
        topic_label.lower()
        .replace(" ", "_")
        .replace("/", "")
        .replace("__", "_")
    )

    plt.figure(figsize=(9, 5))
    plt.hist(sub["integration_delay_years"], bins=range(0, int(sub["integration_delay_years"].max()) + 2), edgecolor="black")
    plt.xlabel("Integration delay ΔT = TI - TA (years)")
    plt.ylabel("Number of integrated outlier observations")
    plt.title(f"Integration delay distribution — {topic_label}")
    plt.tight_layout()

    plt.savefig(PNG_DIR / f"integration_delay_distribution_{safe_name}.png", dpi=220)
    plt.savefig(PDF_DIR / f"integration_delay_distribution_{safe_name}.pdf")
    plt.close()


print()
print("Figures written:")
for p in sorted(PNG_DIR.glob("integration_delay*.png")):
    print(" -", p)

print()
print("Data written:")
for p in sorted(DATA_DIR.glob("integration_delay*.csv")):
    print(" -", p)
