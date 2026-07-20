from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

REPORT = Path("outputs/reports/topic_modeling_all_runs_summary.csv")
PNG_DIR = Path("outputs/figures/png")
PDF_DIR = Path("outputs/figures/pdf")
DATA_DIR = Path("outputs/figures/data")

PNG_DIR.mkdir(parents=True, exist_ok=True)
PDF_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(REPORT)

sil_col = "silhouette_sampled_final_window"

if sil_col not in df.columns:
    raise ValueError(f"Column {sil_col} not found. Available columns: {list(df.columns)}")

df = df.dropna(subset=[sil_col]).copy()

# Short labels
df["topic_label"] = df["topic_slug"].replace({
    "T10320_neural_networks": "T10320 Neural Networks",
    "T11273_gnn": "T11273 GNN",
    "T10211_drug_discovery": "T10211 Drug Discovery",
})

# -------------------------------------------------------------------
# 1. Silhouette distribution by topic
# -------------------------------------------------------------------
plt.figure(figsize=(10, 6))
topics = list(df["topic_label"].drop_duplicates())
data = [df.loc[df["topic_label"] == t, sil_col].values for t in topics]

plt.boxplot(data, labels=topics, showmeans=True)
plt.ylabel("Silhouette score")
plt.title("Silhouette score distribution by topic")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()

plt.savefig(PNG_DIR / "silhouette_distribution_by_topic.png", dpi=200)
plt.savefig(PDF_DIR / "silhouette_distribution_by_topic.pdf")
plt.close()

# -------------------------------------------------------------------
# 2. Mean silhouette by UMAP dimension and topic
# -------------------------------------------------------------------
summary_umap = (
    df.groupby(["topic_label", "umap_dim"], as_index=False)[sil_col]
      .mean()
      .sort_values(["topic_label", "umap_dim"])
)

summary_umap.to_csv(DATA_DIR / "silhouette_mean_by_topic_umap.csv", index=False)

plt.figure(figsize=(10, 6))

for topic in topics:
    sub = summary_umap[summary_umap["topic_label"] == topic]
    plt.plot(sub["umap_dim"], sub[sil_col], marker="o", label=topic)

plt.xlabel("UMAP dimension")
plt.ylabel("Mean silhouette score")
plt.title("Mean silhouette score by UMAP dimension")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(PNG_DIR / "silhouette_mean_by_umap_dimension.png", dpi=200)
plt.savefig(PDF_DIR / "silhouette_mean_by_umap_dimension.pdf")
plt.close()

# -------------------------------------------------------------------
# 3. Mean silhouette by model and topic
# -------------------------------------------------------------------
summary_model = (
    df.groupby(["topic_label", "model_slug"], as_index=False)[sil_col]
      .mean()
      .sort_values(["topic_label", sil_col], ascending=[True, False])
)

summary_model.to_csv(DATA_DIR / "silhouette_mean_by_topic_model.csv", index=False)

for topic in topics:
    sub = summary_model[summary_model["topic_label"] == topic].copy()
    sub = sub.sort_values(sil_col, ascending=True)

    plt.figure(figsize=(11, 7))
    plt.barh(sub["model_slug"], sub[sil_col])
    plt.xlabel("Mean silhouette score")
    plt.title(f"Mean silhouette score by embedding model — {topic}")
    plt.tight_layout()

    safe_topic = topic.lower().replace(" ", "_")
    plt.savefig(PNG_DIR / f"silhouette_mean_by_model_{safe_topic}.png", dpi=200)
    plt.savefig(PDF_DIR / f"silhouette_mean_by_model_{safe_topic}.pdf")
    plt.close()

# -------------------------------------------------------------------
# 4. Top 30 configurations by silhouette
# -------------------------------------------------------------------
top = df.sort_values(sil_col, ascending=False).head(30).copy()
top["label"] = (
    top["topic_slug"].astype(str)
    + " | "
    + top["model_slug"].astype(str)
    + " | d="
    + top["umap_dim"].astype(str)
    + " | align="
    + top["alignment_threshold"].astype(str)
    + " | mcs="
    + top["hdbscan_min_cluster_size"].astype(str)
)

top[[
    "config_id",
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    sil_col,
    "final_noise_ratio",
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
]].to_csv(DATA_DIR / "silhouette_top30_configs.csv", index=False)

plt.figure(figsize=(12, 10))
plt.barh(top["label"][::-1], top[sil_col][::-1])
plt.xlabel("Silhouette score")
plt.title("Top 30 configurations by silhouette score")
plt.tight_layout()

plt.savefig(PNG_DIR / "silhouette_top30_configurations.png", dpi=200)
plt.savefig(PDF_DIR / "silhouette_top30_configurations.pdf")
plt.close()

print("Silhouette figures written:")
for p in sorted(PNG_DIR.glob("silhouette*.png")):
    print(" -", p)
