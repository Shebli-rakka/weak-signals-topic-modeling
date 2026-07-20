from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
SUMMARY = PROJECT / "outputs/reports/topic_modeling_all_runs_summary.csv"

OUTDIR = PROJECT / "outputs/figures/integration_delay_all_dims"
DATADIR = OUTDIR / "data"
OUTDIR.mkdir(parents=True, exist_ok=True)
DATADIR.mkdir(parents=True, exist_ok=True)

DIMS = [2, 5, 10, 20, 30]
ALIGNS = [0.5, 0.7]
MCS_VALUES = [5, 10]

INTEGRATED_OUTLIER_CASES = {"TOAfirst", "TOAlate", "TODlate"}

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

TOPIC_COLORS = {
    "T10211_drug_discovery": "#1f77b4",
    "T11273_gnn": "#17becf",
    "T10320_neural_networks": "#0b3c8c",
}


def read_delays_from_run(run_dir: Path) -> np.ndarray:
    """
    Reads integration delays for integrated outliers:
    TOAfirst, TOAlate, TODlate.
    Delay is ΔT = TI - TA, already stored as integration_delay_years.
    """
    p = run_dir / "document_trajectories.parquet"

    if not p.exists():
        print(f"WARNING: missing {p}", flush=True)
        return np.array([], dtype=float)

    schema = pq.read_schema(p)
    cols = list(schema.names)

    needed = ["taxonomy_case", "integration_delay_years"]
    missing = [c for c in needed if c not in cols]
    if missing:
        print(f"WARNING: missing columns {missing} in {p}", flush=True)
        return np.array([], dtype=float)

    table = pq.read_table(p, columns=needed)
    df = table.to_pandas()

    mask = df["taxonomy_case"].isin(INTEGRATED_OUTLIER_CASES)
    delays = pd.to_numeric(df.loc[mask, "integration_delay_years"], errors="coerce")
    delays = delays.dropna()
    delays = delays[delays >= 0]

    return delays.to_numpy(dtype=float)


def survival_curve(delays: np.ndarray) -> pd.DataFrame:
    """
    Empirical survival curve S(t) = P(ΔT > t).
    """
    if len(delays) == 0:
        return pd.DataFrame(columns=["delay_years", "survival"])

    max_delay = int(np.ceil(delays.max()))
    grid = np.arange(0, max_delay + 1)

    surv = np.array([(delays > t).mean() for t in grid])

    return pd.DataFrame({
        "delay_years": grid,
        "survival": surv,
    })


def main():
    print("=" * 100)
    print("Generating integration-delay survival curves for expanded grid")
    print("=" * 100)

    df = pd.read_csv(SUMMARY)

    # Keep only the main 540 configurations
    df = df[df["umap_dim"].isin(DIMS)].copy()
    df = df[df["alignment_threshold"].isin(ALIGNS)].copy()
    df = df[df["hdbscan_min_cluster_size"].isin(MCS_VALUES)].copy()

    print("Rows after filtering:", len(df))
    print("UMAP dims:", sorted(df["umap_dim"].unique()))
    print("Align thresholds:", sorted(df["alignment_threshold"].unique()))
    print("MCS:", sorted(df["hdbscan_min_cluster_size"].unique()))
    print("Runs per topic:")
    print(df["topic_slug"].value_counts())

    if len(df) != 540:
        print("WARNING: expected 540 rows. Found:", len(df))

    delays_by_topic = {t: [] for t in TOPIC_ORDER}
    run_quantile_rows = []

    for i, row in df.iterrows():
        topic = row["topic_slug"]
        run_dir = Path(row["run_output_dir"])

        delays = read_delays_from_run(run_dir)

        if topic not in delays_by_topic:
            delays_by_topic[topic] = []

        if len(delays) > 0:
            delays_by_topic[topic].append(delays)

        q = {
            "topic_slug": topic,
            "model_slug": row["model_slug"],
            "umap_dim": int(row["umap_dim"]),
            "alignment_threshold": float(row["alignment_threshold"]),
            "hdbscan_min_cluster_size": int(row["hdbscan_min_cluster_size"]),
            "run_output_dir": str(run_dir),
            "n_integrated_outlier_delays_from_trajectories": int(len(delays)),
        }

        if len(delays) > 0:
            q.update({
                "delay_p50": float(np.percentile(delays, 50)),
                "delay_p75": float(np.percentile(delays, 75)),
                "delay_p90": float(np.percentile(delays, 90)),
                "delay_p95": float(np.percentile(delays, 95)),
                "delay_max": float(np.max(delays)),
            })
        else:
            q.update({
                "delay_p50": np.nan,
                "delay_p75": np.nan,
                "delay_p90": np.nan,
                "delay_p95": np.nan,
                "delay_max": np.nan,
            })

        run_quantile_rows.append(q)

        if (len(run_quantile_rows) % 50) == 0:
            print(f"Processed {len(run_quantile_rows)} / {len(df)} runs", flush=True)

    run_quantiles = pd.DataFrame(run_quantile_rows)
    run_quantiles_path = DATADIR / "integration_delay_run_level_quantiles_all_dims.csv"
    run_quantiles.to_csv(run_quantiles_path, index=False)
    print("Wrote:", run_quantiles_path)

    # Threshold summary from topic_modeling_all_runs_summary.csv
    threshold_summary = (
        df.groupby("topic_slug")
        .agg(
            runs=("topic_slug", "size"),
            min_p90=("theta_integrat_p90", "min"),
            median_p90=("theta_integrat_p90", "median"),
            max_p90=("theta_integrat_p90", "max"),
            median_integrated_outliers=("n_integrated_outliers", "median"),
        )
        .reset_index()
    )

    threshold_summary["topic_label"] = threshold_summary["topic_slug"].map(TOPIC_LABELS)
    threshold_summary["topic_order"] = threshold_summary["topic_slug"].map({t: i for i, t in enumerate(TOPIC_ORDER)})
    threshold_summary = threshold_summary.sort_values("topic_order").drop(columns="topic_order")

    threshold_path = DATADIR / "integration_delay_threshold_summary_all_dims.csv"
    threshold_summary.to_csv(threshold_path, index=False)
    print("Wrote:", threshold_path)

    # Pooled delay quantiles + survival curves
    survival_frames = []
    pooled_rows = []

    for topic in TOPIC_ORDER:
        if topic not in delays_by_topic or not delays_by_topic[topic]:
            print(f"WARNING: no delays for {topic}")
            continue

        delays = np.concatenate(delays_by_topic[topic])

        pooled_rows.append({
            "topic_slug": topic,
            "topic_label": TOPIC_LABELS.get(topic, topic),
            "n_pooled_delay_observations": int(len(delays)),
            "pooled_delay_p50": float(np.percentile(delays, 50)),
            "pooled_delay_p75": float(np.percentile(delays, 75)),
            "pooled_delay_p90": float(np.percentile(delays, 90)),
            "pooled_delay_p95": float(np.percentile(delays, 95)),
            "pooled_delay_max": float(np.max(delays)),
        })

        surv = survival_curve(delays)
        surv["topic_slug"] = topic
        surv["topic_label"] = TOPIC_LABELS.get(topic, topic)
        survival_frames.append(surv)

    pooled_quantiles = pd.DataFrame(pooled_rows)
    pooled_path = DATADIR / "integration_delay_pooled_quantiles_all_dims.csv"
    pooled_quantiles.to_csv(pooled_path, index=False)
    print("Wrote:", pooled_path)

    survival_df = pd.concat(survival_frames, ignore_index=True)
    survival_path = DATADIR / "integration_delay_survival_points_all_dims.csv"
    survival_df.to_csv(survival_path, index=False)
    print("Wrote:", survival_path)

    print("\nThreshold summary:")
    print(threshold_summary.to_string(index=False))

    print("\nPooled delay quantiles:")
    print(pooled_quantiles.to_string(index=False))

    # ------------------------------------------------------------------
    # Figure 1: survival curves only
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(12, 7))

    for topic in TOPIC_ORDER:
        sub = survival_df[survival_df["topic_slug"] == topic].sort_values("delay_years")
        if sub.empty:
            continue

        ax.step(
            sub["delay_years"],
            sub["survival"],
            where="post",
            linewidth=2.8,
            label=TOPIC_LABELS.get(topic, topic),
            color=TOPIC_COLORS.get(topic, None),
        )

    ax.set_title("Integration delay survival curves by topic — expanded grid", fontsize=16, pad=14)
    ax.set_xlabel(r"Integration delay $\Delta T = T_I - T_A$ (years)", fontsize=12)
    ax.set_ylabel(r"Survival $S(t)=P(\Delta T > t)$", fontsize=12)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, fontsize=11)

    fig.tight_layout()

    out_png = OUTDIR / "integration_delay_survival_curves_all_dims.png"
    out_pdf = OUTDIR / "integration_delay_survival_curves_all_dims.pdf"
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("Wrote:", out_png)
    print("Wrote:", out_pdf)

    # ------------------------------------------------------------------
    # Figure 2: slide-ready panel with survival curve + summary table
    # ------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(3, 3, figure=fig, height_ratios=[0.12, 0.68, 0.20], width_ratios=[0.68, 0.02, 0.30])

    # Header
    ax_header = fig.add_subplot(gs[0, :])
    ax_header.axis("off")
    ax_header.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax_header.transAxes, color="#001A3A"))
    ax_header.text(
        0.02, 0.5,
        "Integration Delay Thresholds and Survival Curves",
        color="white",
        fontsize=24,
        fontweight="bold",
        va="center",
        ha="left",
    )
    ax_header.text(
        0.98, 0.5,
        "Expanded grid: UMAP 2, 5, 10, 20, 30",
        color="#25C4C9",
        fontsize=15,
        fontweight="bold",
        va="center",
        ha="right",
    )

    # Main curve
    ax_curve = fig.add_subplot(gs[1, 0])

    for topic in TOPIC_ORDER:
        sub = survival_df[survival_df["topic_slug"] == topic].sort_values("delay_years")
        if sub.empty:
            continue

        ax_curve.step(
            sub["delay_years"],
            sub["survival"],
            where="post",
            linewidth=2.7,
            label=TOPIC_LABELS.get(topic, topic),
            color=TOPIC_COLORS.get(topic, None),
        )

    ax_curve.set_title("Integration delay survival curves by topic — all 540 configurations", fontsize=14, pad=10)
    ax_curve.set_xlabel(r"Integration delay $\Delta T = T_I - T_A$ (years)", fontsize=11)
    ax_curve.set_ylabel(r"Survival $S(t)=P(\Delta T > t)$", fontsize=11)
    ax_curve.grid(True, linestyle="--", alpha=0.35)
    ax_curve.legend(frameon=True, fontsize=10)

    # Right table
    ax_table = fig.add_subplot(gs[1, 2])
    ax_table.axis("off")

    display_table = threshold_summary.copy()
    display_table["Dataset"] = display_table["topic_label"]
    display_table["Min P90"] = display_table["min_p90"].round(1)
    display_table["Median P90"] = display_table["median_p90"].round(1)
    display_table["Max P90"] = display_table["max_p90"].round(1)
    display_table["Median integrated outliers"] = display_table["median_integrated_outliers"].round(0).astype(int)

    table_cols = ["Dataset", "Min P90", "Median P90", "Max P90", "Median integrated outliers"]
    table_data = display_table[table_cols].values.tolist()

    ax_table.set_title("P90 threshold summary", fontsize=14, fontweight="bold", loc="left", pad=12)

    tbl = ax_table.table(
        cellText=table_data,
        colLabels=table_cols,
        loc="upper left",
        cellLoc="center",
        colLoc="center",
        bbox=[0, 0.43, 1, 0.52],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.5)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#D0D7E2")
        if r == 0:
            cell.set_facecolor("#001A3A")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#F8FBFF")

    interpretation = (
        r"$\theta_{integrat}$ is the empirical P90 of integration delays."
        "\nIt separates recent non-integrated outliers from persistent old outliers."
        "\n\nGNN integrates fastest with the lowest delay thresholds."
        "\nNeural Networks shows the longest tail, while Drug Discovery is intermediate."
    )

    ax_table.text(
        0.02,
        0.25,
        "Interpretation",
        fontsize=13,
        fontweight="bold",
        color="#001A3A",
        transform=ax_table.transAxes,
    )
    ax_table.text(
        0.02,
        0.02,
        interpretation,
        fontsize=10.5,
        color="#101828",
        va="bottom",
        transform=ax_table.transAxes,
    )

    # Bottom note
    ax_note = fig.add_subplot(gs[2, :])
    ax_note.axis("off")
    ax_note.add_patch(
        plt.Rectangle(
            (0.01, 0.18), 0.98, 0.64,
            transform=ax_note.transAxes,
            facecolor="#F3FBFC",
            edgecolor="#25C4C9",
            linewidth=1.3,
        )
    )
    ax_note.text(
        0.03,
        0.50,
        "Main takeaway:",
        fontsize=14,
        fontweight="bold",
        color="#001A3A",
        va="center",
        transform=ax_note.transAxes,
    )
    ax_note.text(
        0.18,
        0.50,
        "Adding UMAP dimensions 20 and 30 updates the experimental grid to 540 configurations, "
        "but the integration-delay hierarchy remains stable: GNN is fastest, Neural Networks slowest.",
        fontsize=13,
        color="#101828",
        va="center",
        transform=ax_note.transAxes,
    )

    fig.tight_layout()

    panel_png = OUTDIR / "integration_delay_slide_panel_all_dims.png"
    panel_pdf = OUTDIR / "integration_delay_slide_panel_all_dims.pdf"

    fig.savefig(panel_png, dpi=250, bbox_inches="tight")
    fig.savefig(panel_pdf, bbox_inches="tight")
    plt.close(fig)

    print("Wrote:", panel_png)
    print("Wrote:", panel_pdf)

    print("=" * 100)
    print("Done.")
    print("=" * 100)


if __name__ == "__main__":
    main()
