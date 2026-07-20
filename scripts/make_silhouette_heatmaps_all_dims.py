from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
REPORT = PROJECT / "outputs/reports/topic_modeling_all_runs_summary.csv"
OUTDIR = PROJECT / "outputs/figures/silhouette_heatmaps_all_dims"
OUTDIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(REPORT)

metric = "silhouette_sampled_final_window"

# Keep only main experiment: align 0.5 and 0.7
if "alignment_threshold" in df.columns:
    df = df[df["alignment_threshold"].isin([0.5, 0.7])].copy()

# Average over alignment threshold and mcs
grouped = (
    df.groupby(["topic_slug", "model_slug", "umap_dim"], as_index=False)[metric]
    .mean()
)

wanted_dims = [2, 5, 10, 20, 30]

for topic in sorted(grouped["topic_slug"].unique()):
    sub = grouped[grouped["topic_slug"] == topic].copy()

    pivot = sub.pivot_table(
        index="model_slug",
        columns="umap_dim",
        values=metric,
        aggfunc="mean"
    )

    pivot = pivot[[d for d in wanted_dims if d in pivot.columns]]
    pivot = pivot.loc[pivot.max(axis=1).sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(12, 7))

    data = pivot.values
    im = ax.imshow(data, aspect="auto")

    ax.set_title(
        f"Mean silhouette score by embedding model and UMAP dimension\n{topic}",
        fontsize=14,
        pad=14
    )
    ax.set_xlabel("UMAP dimension")
    ax.set_ylabel("Embedding model")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(c) for c in pivot.columns])

    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = data[i, j]
            if pd.notna(val):
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Mean silhouette score")

    fig.tight_layout()

    out_png = OUTDIR / f"silhouette_heatmap_{topic}_all_dims.png"
    out_pdf = OUTDIR / f"silhouette_heatmap_{topic}_all_dims.pdf"

    fig.savefig(out_png, dpi=250)
    fig.savefig(out_pdf)
    plt.close(fig)

    print("Wrote:", out_png)
    print("Wrote:", out_pdf)
