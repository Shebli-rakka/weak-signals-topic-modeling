from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(".")
REPORTS_DIR = BASE / "outputs/reports"
RUNS_DIR = BASE / "outputs/runs"
PNG_DIR = BASE / "outputs/figures/png"
PDF_DIR = BASE / "outputs/figures/pdf"
DATA_DIR = BASE / "outputs/figures/data"

PNG_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

SUMMARY_FILE = REPORTS_DIR / "topic_modeling_all_runs_summary.csv"

if not SUMMARY_FILE.exists():
    raise FileNotFoundError(f"Missing {SUMMARY_FILE}")

summary = pd.read_csv(SUMMARY_FILE)

GROUP_COLS = [
    "topic_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]

CASE_ORDER = [
    "TOAfirst",
    "TOAlate",
    "TODlate",
    "Tfirst",
    "Tlate",
    "Orecent",
    "Oold",
]

TOA_CASES = {"TOAfirst", "TOAlate"}
T_CASES = {"TOAfirst", "TOAlate", "TODlate", "Tfirst", "Tlate"}
OUTLIER_RELATED_CASES = {"TOAfirst", "TOAlate", "TODlate", "Orecent", "Oold"}

topic_labels = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}


def fleiss_kappa(label_df: pd.DataFrame):
    """
    label_df: rows = articles, columns = models, values = categorical labels.
    """
    if label_df.empty:
        return np.nan, np.nan, 0

    M = label_df.shape[1]
    if M < 2:
        return np.nan, np.nan, len(label_df)

    tmp = label_df.copy()
    tmp["__doc_id__"] = np.arange(len(tmp))

    long = tmp.melt(id_vars="__doc_id__", var_name="model", value_name="label")
    counts = pd.crosstab(long["__doc_id__"], long["label"])

    # Ensure each doc has M labels
    row_sums = counts.sum(axis=1)
    counts = counts.loc[row_sums == M]

    N = len(counts)
    if N == 0:
        return np.nan, np.nan, 0

    P_i = ((counts ** 2).sum(axis=1) - M) / (M * (M - 1))
    P_bar = P_i.mean()

    p_j = counts.sum(axis=0) / (N * M)
    P_e = (p_j ** 2).sum()

    if np.isclose(1 - P_e, 0):
        kappa = np.nan
    else:
        kappa = (P_bar - P_e) / (1 - P_e)

    majority_agreement = (counts.max(axis=1) / M).mean()

    return float(kappa), float(majority_agreement), int(N)


def make_delay_labels(case_df: pd.DataFrame, delay_df: pd.DataFrame):
    """
    Delay labels:
    - integrated documents: rounded integration_delay_years
    - non-integrated outliers: INF
    """
    out = pd.DataFrame(index=case_df.index)

    for model in case_df.columns:
        cases = case_df[model]
        delays = delay_df[model]

        labels = []
        for c, d in zip(cases, delays):
            if c in {"Orecent", "Oold"}:
                labels.append("INF")
            else:
                if pd.isna(d):
                    labels.append("0")
                else:
                    labels.append(str(int(round(float(d)))))

        out[model] = labels

    return out


agreement_rows = []
model_rows = []
cumulative_rows = []

print("Computing inter-model agreement...")

for group_key, g in summary.groupby(GROUP_COLS):
    topic_slug, umap_dim, align, mcs = group_key

    model_cases = {}
    model_delays = {}

    for _, row in g.iterrows():
        model = row["model_slug"]
        run_dir = Path(row["run_output_dir"])
        traj_path = run_dir / "document_trajectories.parquet"

        if not traj_path.exists():
            print(f"[SKIP] missing {traj_path}")
            continue

        try:
            d = pd.read_parquet(
                traj_path,
                columns=["work_id", "taxonomy_case", "integration_delay_years"]
            )
        except Exception as e:
            print(f"[SKIP] cannot read {traj_path}: {e}")
            continue

        d = d.drop_duplicates(subset=["work_id"]).set_index("work_id")

        model_cases[model] = d["taxonomy_case"]
        model_delays[model] = d["integration_delay_years"]

        counts = d["taxonomy_case"].value_counts().to_dict()

        n_articles = len(d)
        n_TOA = counts.get("TOAfirst", 0) + counts.get("TOAlate", 0)
        n_T = sum(counts.get(c, 0) for c in T_CASES)
        n_outlier_related = sum(counts.get(c, 0) for c in OUTLIER_RELATED_CASES)

        model_rows.append({
            "topic_slug": topic_slug,
            "topic_label": topic_labels.get(topic_slug, topic_slug),
            "umap_dim": umap_dim,
            "alignment_threshold": align,
            "hdbscan_min_cluster_size": mcs,
            "model_slug": model,
            "n_articles": n_articles,
            "n_TOA": n_TOA,
            "share_TOA_all_articles": n_TOA / n_articles if n_articles else np.nan,
            "n_T": n_T,
            "share_T_all_articles": n_T / n_articles if n_articles else np.nan,
            "n_outlier_related": n_outlier_related,
            "share_TOA_among_outlier_related": n_TOA / n_outlier_related if n_outlier_related else np.nan,
            **{f"n_{c}": counts.get(c, 0) for c in CASE_ORDER},
        })

    if len(model_cases) < 2:
        continue

    case_df = pd.concat(model_cases, axis=1, join="inner")
    delay_df = pd.concat(model_delays, axis=1, join="inner")

    # Same article order
    delay_df = delay_df.loc[case_df.index]

    n_models = case_df.shape[1]
    n_articles_common = case_df.shape[0]

    # Full 7-case taxonomy agreement
    k_case, ma_case, n_case = fleiss_kappa(case_df.astype(str))

    # Binary TOA agreement
    toa_df = case_df.apply(lambda col: col.isin(TOA_CASES).map({True: "TOA", False: "non_TOA"}))
    k_toa, ma_toa, n_toa = fleiss_kappa(toa_df)

    # Binary integrated topic T agreement
    t_df = case_df.apply(lambda col: col.isin(T_CASES).map({True: "T", False: "O"}))
    k_t, ma_t, n_t = fleiss_kappa(t_df)

    # Delay agreement
    delay_label_df = make_delay_labels(case_df, delay_df)
    k_delay, ma_delay, n_delay = fleiss_kappa(delay_label_df)

    agreement_rows.append({
        "topic_slug": topic_slug,
        "topic_label": topic_labels.get(topic_slug, topic_slug),
        "umap_dim": umap_dim,
        "alignment_threshold": align,
        "hdbscan_min_cluster_size": mcs,
        "n_models": n_models,
        "n_articles_common": n_articles_common,
        "fleiss_kappa_case_7classes": k_case,
        "majority_agreement_case_7classes": ma_case,
        "fleiss_kappa_TOA_binary": k_toa,
        "majority_agreement_TOA_binary": ma_toa,
        "fleiss_kappa_T_binary": k_t,
        "majority_agreement_T_binary": ma_t,
        "fleiss_kappa_delay_multiclass": k_delay,
        "majority_agreement_delay_multiclass": ma_delay,
    })

    # Cumulative agreement thresholds: at least N models say T or TOA
    toa_counts = case_df.apply(lambda col: col.isin(TOA_CASES)).sum(axis=1)
    t_counts = case_df.apply(lambda col: col.isin(T_CASES)).sum(axis=1)

    for N in range(1, n_models + 1):
        cumulative_rows.append({
            "topic_slug": topic_slug,
            "topic_label": topic_labels.get(topic_slug, topic_slug),
            "umap_dim": umap_dim,
            "alignment_threshold": align,
            "hdbscan_min_cluster_size": mcs,
            "N_models": N,
            "prop_at_least_N_models_TOA": (toa_counts >= N).mean(),
            "prop_at_least_N_models_T": (t_counts >= N).mean(),
        })


agreement = pd.DataFrame(agreement_rows)
model_stats = pd.DataFrame(model_rows)
cumulative = pd.DataFrame(cumulative_rows)

agreement.to_csv(REPORTS_DIR / "inter_model_agreement_summary.csv", index=False)
model_stats.to_csv(REPORTS_DIR / "inter_model_agreement_model_level_stats.csv", index=False)
cumulative.to_csv(REPORTS_DIR / "inter_model_agreement_cumulative_thresholds.csv", index=False)

# Selection score for representative setting per topic.
# This favors TOA agreement, then delay agreement, then full taxonomy agreement.
agreement["selection_score"] = (
    agreement["fleiss_kappa_TOA_binary"].fillna(0)
    + 0.50 * agreement["fleiss_kappa_delay_multiclass"].fillna(0)
    + 0.25 * agreement["fleiss_kappa_case_7classes"].fillna(0)
)

best_settings = (
    agreement.sort_values(["topic_slug", "selection_score"], ascending=[True, False])
    .groupby("topic_slug", as_index=False)
    .head(1)
    .copy()
)

best_settings.to_csv(REPORTS_DIR / "inter_model_agreement_best_settings_by_topic.csv", index=False)

print()
print("Best agreement settings by topic:")
print(best_settings[
    [
        "topic_label",
        "umap_dim",
        "alignment_threshold",
        "hdbscan_min_cluster_size",
        "n_models",
        "fleiss_kappa_TOA_binary",
        "majority_agreement_TOA_binary",
        "fleiss_kappa_delay_multiclass",
        "majority_agreement_delay_multiclass",
        "selection_score",
    ]
].to_string(index=False))


# ============================================================
# Figures
# ============================================================

# 1. Summary agreement by topic/setting
for metric, title, filename in [
    ("majority_agreement_TOA_binary", "Majority agreement for TOA labels", "intermodel_majority_agreement_TOA_by_setting"),
    ("fleiss_kappa_TOA_binary", "Fleiss kappa for TOA labels", "intermodel_fleiss_kappa_TOA_by_setting"),
    ("majority_agreement_delay_multiclass", "Majority agreement for delay labels", "intermodel_majority_agreement_delay_by_setting"),
    ("fleiss_kappa_delay_multiclass", "Fleiss kappa for delay labels", "intermodel_fleiss_kappa_delay_by_setting"),
]:
    plt.figure(figsize=(11, 6))

    for topic_label, sub in agreement.groupby("topic_label"):
        sub = sub.sort_values(["umap_dim", "alignment_threshold", "hdbscan_min_cluster_size"])
        x = np.arange(len(sub))
        plt.plot(x, sub[metric], marker="o", label=topic_label)

    plt.ylabel(metric)
    plt.xlabel("Parameter settings")
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(PNG_DIR / f"{filename}.png", dpi=220)
    plt.savefig(PDF_DIR / f"{filename}.pdf")
    plt.close()


# 2. Detailed figures for best setting of each topic
for _, best in best_settings.iterrows():
    topic_slug = best["topic_slug"]
    topic_label = best["topic_label"]
    umap_dim = best["umap_dim"]
    align = best["alignment_threshold"]
    mcs = best["hdbscan_min_cluster_size"]

    safe_topic = (
        topic_label.lower()
        .replace(" ", "_")
        .replace("/", "")
        .replace("__", "_")
    )

    sub_model = model_stats[
        (model_stats["topic_slug"] == topic_slug)
        & (model_stats["umap_dim"] == umap_dim)
        & (model_stats["alignment_threshold"] == align)
        & (model_stats["hdbscan_min_cluster_size"] == mcs)
    ].copy()

    sub_model = sub_model.sort_values("share_TOA_among_outlier_related", ascending=False)

    # 2a. Taxonomy case distribution by model
    plot_counts = sub_model[["model_slug"] + [f"n_{c}" for c in CASE_ORDER]].copy()
    plot_counts = plot_counts.set_index("model_slug")
    plot_props = plot_counts.div(plot_counts.sum(axis=1), axis=0)

    plt.figure(figsize=(12, 7))
    bottom = np.zeros(len(plot_props))

    x = np.arange(len(plot_props))
    for c in CASE_ORDER:
        values = plot_props[f"n_{c}"].values
        plt.bar(x, values, bottom=bottom, label=c)
        bottom += values

    plt.xticks(x, plot_props.index, rotation=35, ha="right")
    plt.ylabel("Proportion of articles")
    plt.title(f"Taxonomy case distribution by model — {topic_label}\nUMAP {umap_dim}, align={align}, mcs={mcs}")
    plt.legend(ncol=4, fontsize=8)
    plt.tight_layout()

    plt.savefig(PNG_DIR / f"intermodel_taxonomy_distribution_best_{safe_topic}.png", dpi=220)
    plt.savefig(PDF_DIR / f"intermodel_taxonomy_distribution_best_{safe_topic}.pdf")
    plt.close()

    # 2b. TOA share among outlier-related documents
    plt.figure(figsize=(10, 5))
    plt.bar(sub_model["model_slug"], sub_model["share_TOA_among_outlier_related"])
    plt.ylabel("TOA share among outlier-related cases")
    plt.title(f"Per-model TOA share among outliers — {topic_label}")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()

    plt.savefig(PNG_DIR / f"intermodel_toa_share_outliers_best_{safe_topic}.png", dpi=220)
    plt.savefig(PDF_DIR / f"intermodel_toa_share_outliers_best_{safe_topic}.pdf")
    plt.close()

    # 2c. Cumulative agreement thresholds
    sub_cum = cumulative[
        (cumulative["topic_slug"] == topic_slug)
        & (cumulative["umap_dim"] == umap_dim)
        & (cumulative["alignment_threshold"] == align)
        & (cumulative["hdbscan_min_cluster_size"] == mcs)
    ].copy()

    plt.figure(figsize=(9, 5))
    plt.plot(
        sub_cum["N_models"],
        sub_cum["prop_at_least_N_models_T"],
        marker="o",
        label="Integrated to topic (T)"
    )
    plt.plot(
        sub_cum["N_models"],
        sub_cum["prop_at_least_N_models_TOA"],
        marker="o",
        label="Anticipatory outlier (TOA)"
    )

    plt.xlabel("At least N models agree")
    plt.ylabel("Proportion of articles")
    plt.title(f"Cumulative inter-model agreement — {topic_label}")
    plt.ylim(0, 1.02)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()

    plt.savefig(PNG_DIR / f"intermodel_cumulative_agreement_best_{safe_topic}.png", dpi=220)
    plt.savefig(PDF_DIR / f"intermodel_cumulative_agreement_best_{safe_topic}.pdf")
    plt.close()


print()
print("Written CSV files:")
for p in [
    REPORTS_DIR / "inter_model_agreement_summary.csv",
    REPORTS_DIR / "inter_model_agreement_model_level_stats.csv",
    REPORTS_DIR / "inter_model_agreement_cumulative_thresholds.csv",
    REPORTS_DIR / "inter_model_agreement_best_settings_by_topic.csv",
]:
    print(" -", p)

print()
print("Written figures:")
for p in sorted(PNG_DIR.glob("intermodel*.png")):
    print(" -", p)
