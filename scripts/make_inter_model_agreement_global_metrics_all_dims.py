from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")

SUMMARY = PROJECT / "outputs/reports/topic_modeling_all_runs_summary.csv"

OUTDIR = PROJECT / "outputs/figures/inter_model_agreement_all_dims"
OUTDIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = OUTDIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

TOA_CASES = {"TOAfirst", "TOAlate"}
DIMS = [2, 5, 10, 20, 30]
ALIGNS = [0.5, 0.7]
MCS_VALUES = [5, 10]

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

TOPIC_ORDER = [
    "T10211_drug_discovery",
    "T11273_gnn",
    "T10320_neural_networks",
]

# Blue / teal professional palette
TOPIC_COLORS = {
    "T10211_drug_discovery": "#1f77b4",
    "T11273_gnn": "#17becf",
    "T10320_neural_networks": "#0b3c8c",
}


def fleiss_kappa_binary(labels_matrix: np.ndarray) -> float:
    """
    labels_matrix shape: n_items × n_raters, values 0/1.
    Fleiss' kappa for binary labels.
    """
    if labels_matrix.size == 0:
        return np.nan

    n_items, n_raters = labels_matrix.shape
    if n_items == 0 or n_raters < 2:
        return np.nan

    counts_0 = (labels_matrix == 0).sum(axis=1)
    counts_1 = (labels_matrix == 1).sum(axis=1)

    # Per-item agreement
    P_i = (counts_0 * (counts_0 - 1) + counts_1 * (counts_1 - 1)) / (n_raters * (n_raters - 1))
    P_bar = P_i.mean()

    # Category proportions
    p_0 = counts_0.sum() / (n_items * n_raters)
    p_1 = counts_1.sum() / (n_items * n_raters)
    P_e = p_0**2 + p_1**2

    if np.isclose(1 - P_e, 0):
        return np.nan

    return (P_bar - P_e) / (1 - P_e)


def majority_agreement_binary(labels_matrix: np.ndarray) -> float:
    """
    Mean majority agreement per article.
    For each article: max(#TOA, #non-TOA) / number_of_models.
    """
    if labels_matrix.size == 0:
        return np.nan

    n_items, n_raters = labels_matrix.shape
    if n_items == 0 or n_raters == 0:
        return np.nan

    counts_1 = (labels_matrix == 1).sum(axis=1)
    counts_0 = n_raters - counts_1
    majority = np.maximum(counts_0, counts_1) / n_raters

    return majority.mean()


def read_binary_toa_labels(run_dir: Path, model_slug: str) -> pd.DataFrame:
    """
    Reads work_id + taxonomy_case from document_trajectories.parquet
    and returns binary TOA labels for one embedding model.
    """
    p = run_dir / "document_trajectories.parquet"

    if not p.exists():
        raise FileNotFoundError(p)

    schema = pq.read_schema(p)
    cols = list(schema.names)

    id_col = None
    for candidate in ["work_id", "article_id", "id"]:
        if candidate in cols:
            id_col = candidate
            break

    if id_col is None:
        raise RuntimeError(f"No document id column found in {p}. Available columns: {cols}")

    if "taxonomy_case" not in cols:
        raise RuntimeError(f"No taxonomy_case column found in {p}")

    table = pq.read_table(p, columns=[id_col, "taxonomy_case"])
    df = table.to_pandas()

    df = df.rename(columns={id_col: "doc_id"})
    df = df.dropna(subset=["doc_id"])

    # One row per document
    df = df.drop_duplicates(subset=["doc_id"])

    df[model_slug] = df["taxonomy_case"].isin(TOA_CASES).astype(int)

    return df[["doc_id", model_slug]]


def compute_agreement_for_group(group: pd.DataFrame) -> dict:
    topic = group["topic_slug"].iloc[0]
    dim = int(group["umap_dim"].iloc[0])
    align = float(group["alignment_threshold"].iloc[0])
    mcs = int(group["hdbscan_min_cluster_size"].iloc[0])

    model_frames = []

    for _, row in group.iterrows():
        model_slug = row["model_slug"]
        run_dir = Path(row["run_output_dir"])

        try:
            mdf = read_binary_toa_labels(run_dir, model_slug)
            model_frames.append(mdf)
        except Exception as e:
            print(f"WARNING: failed reading {topic} d={dim} align={align} mcs={mcs} model={model_slug}: {e}", flush=True)

    if len(model_frames) < 2:
        return {
            "topic_slug": topic,
            "umap_dim": dim,
            "alignment_threshold": align,
            "hdbscan_min_cluster_size": mcs,
            "n_models": len(model_frames),
            "n_documents": 0,
            "fleiss_kappa_toa_binary": np.nan,
            "majority_agreement_toa_binary": np.nan,
        }

    merged = model_frames[0]
    for mdf in model_frames[1:]:
        merged = merged.merge(mdf, on="doc_id", how="inner")

    model_cols = [c for c in merged.columns if c != "doc_id"]

    labels = merged[model_cols].to_numpy(dtype=int)

    return {
        "topic_slug": topic,
        "umap_dim": dim,
        "alignment_threshold": align,
        "hdbscan_min_cluster_size": mcs,
        "config_label": f"d{dim}\na={align:g}\nmcs={mcs}",
        "config_label_short": f"d{dim}_a{str(align).replace('.', 'p')}_m{mcs}",
        "n_models": len(model_cols),
        "n_documents": labels.shape[0],
        "fleiss_kappa_toa_binary": fleiss_kappa_binary(labels),
        "majority_agreement_toa_binary": majority_agreement_binary(labels),
    }


def main():
    print("=" * 100)
    print("Inter-model agreement global metrics with UMAP dimensions 2,5,10,20,30")
    print("=" * 100)

    df = pd.read_csv(SUMMARY)

    # Keep only main experiment, not align=0.3 sensitivity test
    df = df[df["umap_dim"].isin(DIMS)].copy()
    df = df[df["alignment_threshold"].isin(ALIGNS)].copy()
    df = df[df["hdbscan_min_cluster_size"].isin(MCS_VALUES)].copy()

    print("Rows in filtered summary:", len(df))
    print("Dims:", sorted(df["umap_dim"].unique()))
    print("Align thresholds:", sorted(df["alignment_threshold"].unique()))
    print("MCS:", sorted(df["hdbscan_min_cluster_size"].unique()))
    print("Runs per topic:")
    print(df["topic_slug"].value_counts())

    results = []

    group_cols = [
        "topic_slug",
        "umap_dim",
        "alignment_threshold",
        "hdbscan_min_cluster_size",
    ]

    for key, group in df.groupby(group_cols):
        print("Computing:", key, "models:", len(group), flush=True)
        results.append(compute_agreement_for_group(group))

    res = pd.DataFrame(results)

    # Stable order on x-axis
    order_df = pd.DataFrame(
        [
            {"umap_dim": d, "alignment_threshold": a, "hdbscan_min_cluster_size": m}
            for d in DIMS
            for a in ALIGNS
            for m in MCS_VALUES
        ]
    )
    order_df["x_index"] = range(len(order_df))

    res = res.merge(order_df, on=["umap_dim", "alignment_threshold", "hdbscan_min_cluster_size"], how="left")
    res = res.sort_values(["topic_slug", "x_index"])

    out_csv = DATA_DIR / "inter_model_agreement_global_metrics_all_dims.csv"
    res.to_csv(out_csv, index=False)
    print("Wrote:", out_csv)

    print("\nPreview:")
    print(res.head(20).to_string(index=False))

    # Common x labels
    x_labels = (
        order_df
        .sort_values("x_index")
        .apply(lambda r: f"d{int(r['umap_dim'])}\na={r['alignment_threshold']:g}\nm={int(r['hdbscan_min_cluster_size'])}", axis=1)
        .tolist()
    )
    x = np.arange(len(x_labels))

    # ---------- Figure 1: both metrics side by side ----------
    fig, axes = plt.subplots(1, 2, figsize=(18, 7), sharex=True)

    metrics = [
        ("fleiss_kappa_toa_binary", "Fleiss' kappa for TOA labels", "Fleiss' κ"),
        ("majority_agreement_toa_binary", "Majority agreement for TOA labels", "Majority agreement"),
    ]

    for ax, (metric, title, ylabel) in zip(axes, metrics):
        for topic in TOPIC_ORDER:
            sub = res[res["topic_slug"] == topic].sort_values("x_index")
            ax.plot(
                sub["x_index"],
                sub[metric],
                marker="o",
                linewidth=2.2,
                markersize=5,
                label=TOPIC_LABELS.get(topic, topic),
                color=TOPIC_COLORS.get(topic),
            )

        ax.set_title(title, fontsize=14, pad=12)
        ax.set_xlabel("Parameter setting: UMAP dimension / alignment threshold / mcs")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=9)

    fig.suptitle(
        "Inter-Model Agreement for TOA Labels Across Expanded Parameter Grid",
        fontsize=18,
        fontweight="bold",
        y=1.02,
    )

    fig.tight_layout()

    out_png = OUTDIR / "inter_model_agreement_global_metrics_all_dims.png"
    out_pdf = OUTDIR / "inter_model_agreement_global_metrics_all_dims.pdf"

    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    print("Wrote:", out_png)
    print("Wrote:", out_pdf)

    # ---------- Figure 2: separate cleaner Fleiss ----------
    for metric, title, ylabel, fname in [
        ("fleiss_kappa_toa_binary", "Fleiss' kappa for TOA labels", "Fleiss' κ", "fleiss_kappa_toa_all_dims"),
        ("majority_agreement_toa_binary", "Majority agreement for TOA labels", "Majority agreement", "majority_agreement_toa_all_dims"),
    ]:
        fig, ax = plt.subplots(figsize=(14, 6))

        for topic in TOPIC_ORDER:
            sub = res[res["topic_slug"] == topic].sort_values("x_index")
            ax.plot(
                sub["x_index"],
                sub[metric],
                marker="o",
                linewidth=2.3,
                markersize=5.5,
                label=TOPIC_LABELS.get(topic, topic),
                color=TOPIC_COLORS.get(topic),
            )

        ax.set_title(title, fontsize=16, pad=12)
        ax.set_xlabel("Parameter setting: UMAP dimension / alignment threshold / mcs")
        ax.set_ylabel(ylabel)
        ax.set_xticks(x)
        ax.set_xticklabels(x_labels, rotation=45, ha="right", fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=True, fontsize=10)
        fig.tight_layout()

        fig.savefig(OUTDIR / f"{fname}.png", dpi=250, bbox_inches="tight")
        fig.savefig(OUTDIR / f"{fname}.pdf", bbox_inches="tight")
        plt.close(fig)

        print("Wrote:", OUTDIR / f"{fname}.png")
        print("Wrote:", OUTDIR / f"{fname}.pdf")

    print("=" * 100)
    print("Done.")
    print("=" * 100)


if __name__ == "__main__":
    main()
