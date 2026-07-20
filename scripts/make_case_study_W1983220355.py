from pathlib import Path
import textwrap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# Configuration
# ============================================================

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")

WORK_ID = "W1983220355"

TOPIC_SLUG = "T10320_neural_networks"
REP_MODEL = "all_mpnet_base_v2"
REP_RUN = "d10_align0p7_mcs10"

RUNS_DIR = PROJECT / "outputs" / "runs"
OUT_DIR = PROJECT / "outputs" / "case_studies" / WORK_ID
OUT_DIR.mkdir(parents=True, exist_ok=True)

REP_TRAJ = RUNS_DIR / TOPIC_SLUG / REP_MODEL / REP_RUN / "document_trajectories.parquet"

MODELS = [
    "paraphrase_multilingual_minilm_l12_v2",
    "paraphrase_multilingual_mpnet_base_v2",
    "labse",
    "multilingual_e5_large",
    "snowflake_arctic_embed_l_v2",
    "bge_m3",
    "qwen3_embedding_0_6b",
    "bge_small_en_v1_5",
    "all_mpnet_base_v2",
]

PARAM_RUN = "d10_align0p7_mcs10"

# ============================================================
# Helpers
# ============================================================

def safe_read_parquet(path, columns=None, filters=None):
    try:
        return pd.read_parquet(path, columns=columns, filters=filters)
    except Exception:
        df = pd.read_parquet(path, columns=columns)
        if filters:
            # supports only simple work_id filter here
            for col, op, val in filters:
                if op == "==":
                    df = df[df[col].astype(str) == str(val)]
        return df

def norm_num(x):
    if pd.isna(x):
        return np.nan
    try:
        return float(x)
    except Exception:
        return np.nan

def wrap_title(s, width=62):
    if pd.isna(s):
        return ""
    return "\n".join(textwrap.wrap(str(s), width=width))

def save_table_image(df, path, title=None, max_rows=12, fontsize=8):
    show = df.head(max_rows).copy()
    for c in show.columns:
        show[c] = show[c].astype(str).str.replace("&amp;", "&", regex=False)
        show[c] = show[c].apply(lambda x: "\n".join(textwrap.wrap(x, 42)) if len(x) > 42 else x)

    fig_h = max(2.5, 0.45 * len(show) + 1.4)
    fig, ax = plt.subplots(figsize=(15, fig_h))
    ax.axis("off")

    if title:
        ax.set_title(title, fontsize=15, fontweight="bold", pad=12)

    table = ax.table(
        cellText=show.values,
        colLabels=show.columns,
        loc="center",
        cellLoc="left",
        colLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(fontsize)
    table.scale(1, 1.5)

    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", color="white")
            cell.set_facecolor("#08122d")
        else:
            cell.set_facecolor("#f7f9fc")
        cell.set_edgecolor("#b8c2d6")

    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)

def save_csv_md(df, base_name):
    df.to_csv(OUT_DIR / f"{base_name}.csv", index=False)
    try:
        (OUT_DIR / f"{base_name}.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    except Exception:
        pass

# ============================================================
# 1. Load representative trajectory
# ============================================================

if not REP_TRAJ.exists():
    raise FileNotFoundError(f"Representative trajectory not found: {REP_TRAJ}")

base_cols = [
    "work_id", "title", "date", "year", "taxonomy_case",
    "TA", "TT", "TI", "integration_delay_years",
    "global_topic_id_at_TI", "final_global_topic_id",
]

traj = pd.read_parquet(REP_TRAJ, columns=[c for c in base_cols if c in pd.read_parquet(REP_TRAJ).columns])

target = traj[traj["work_id"].astype(str) == WORK_ID].copy()
if target.empty:
    raise ValueError(f"Work ID {WORK_ID} not found in representative run: {REP_TRAJ}")

target_row = target.iloc[0].to_dict()

TT = norm_num(target_row.get("TT"))
TI = norm_num(target_row.get("TI"))
TA = norm_num(target_row.get("TA"))
GID_TI = norm_num(target_row.get("global_topic_id_at_TI"))
FINAL_GID = norm_num(target_row.get("final_global_topic_id"))

# ============================================================
# 2. Compute inter-model agreement for this article
# ============================================================

agreement_rows = []
for model in MODELS:
    p = RUNS_DIR / TOPIC_SLUG / model / PARAM_RUN / "document_trajectories.parquet"
    if not p.exists():
        agreement_rows.append({
            "model": model,
            "found": False,
            "taxonomy_case": None,
            "TA": None,
            "TT": None,
            "TI": None,
            "integration_delay_years": None,
        })
        continue

    try:
        df_one = safe_read_parquet(
            p,
            columns=[c for c in base_cols if c in pd.read_parquet(p).columns],
            filters=[("work_id", "==", WORK_ID)]
        )
    except Exception:
        df_one = pd.read_parquet(p, columns=[c for c in base_cols if c in pd.read_parquet(p).columns])
        df_one = df_one[df_one["work_id"].astype(str) == WORK_ID]

    if df_one.empty:
        agreement_rows.append({
            "model": model,
            "found": False,
            "taxonomy_case": None,
            "TA": None,
            "TT": None,
            "TI": None,
            "integration_delay_years": None,
        })
    else:
        r = df_one.iloc[0]
        agreement_rows.append({
            "model": model,
            "found": True,
            "taxonomy_case": r.get("taxonomy_case"),
            "TA": r.get("TA"),
            "TT": r.get("TT"),
            "TI": r.get("TI"),
            "integration_delay_years": r.get("integration_delay_years"),
        })

agreement_df = pd.DataFrame(agreement_rows)
agreement_found = agreement_df[agreement_df["found"] == True]
toa_agreement = int((agreement_found["taxonomy_case"] == "TOAfirst").sum())
n_models_found = int(len(agreement_found))

save_csv_md(agreement_df, "01_inter_model_agreement_for_target")

# ============================================================
# 3. Articles forming the topic at creation time
# ============================================================

def close_float_series(s, value):
    return pd.to_numeric(s, errors="coerce").round(6) == round(float(value), 6)

creation = traj[
    close_float_series(traj["TI"], TI)
    & close_float_series(traj["TT"], TT)
    & close_float_series(traj["global_topic_id_at_TI"], GID_TI)
].copy()

creation = creation.sort_values(["year", "taxonomy_case", "title"])
save_csv_md(creation, "02_articles_forming_topic_at_creation")

# ============================================================
# 4. Same final topic after creation
# ============================================================

if not pd.isna(FINAL_GID):
    evolution = traj[
        close_float_series(traj["final_global_topic_id"], FINAL_GID)
        & (pd.to_numeric(traj["year"], errors="coerce") >= TT)
        & (pd.to_numeric(traj["year"], errors="coerce") <= TT + 5)
    ].copy()
else:
    evolution = traj[
        close_float_series(traj["global_topic_id_at_TI"], GID_TI)
        & (pd.to_numeric(traj["year"], errors="coerce") >= TT)
        & (pd.to_numeric(traj["year"], errors="coerce") <= TT + 5)
    ].copy()

evolution = evolution.sort_values(["year", "taxonomy_case", "title"])
save_csv_md(evolution, "03_topic_evolution_after_creation")

# ============================================================
# 5. Summary markdown for slides
# ============================================================

summary_md = f"""# Case study — {WORK_ID}

## Candidate article

- **Work ID:** {WORK_ID}
- **Title:** {target_row.get("title")}
- **Date:** {target_row.get("date")}
- **Dataset:** Neural Networks / T10320
- **Representative model:** {REP_MODEL}
- **Representative run:** {REP_RUN}
- **Taxonomy case:** {target_row.get("taxonomy_case")}
- **Agreement:** {toa_agreement}/{n_models_found} models classify it as TOAfirst
- **TA:** {target_row.get("TA")}
- **TT:** {target_row.get("TT")}
- **TI:** {target_row.get("TI")}
- **Anticipation:** {TT - TA if not pd.isna(TT) and not pd.isna(TA) else "NA"} years
- **Topic at creation/integration:** {target_row.get("global_topic_id_at_TI")}
- **Final topic:** {target_row.get("final_global_topic_id")}

## Interpretation

This article appears in **{int(TA)}** before the topic is created in **{int(TT)}**.
It is integrated exactly when the topic is created:

`TA < TT = TI`

Therefore, it is a strong retrospective example of a **TOAfirst** article.

## Topic creation

At topic creation time, the topic contains:

- **{len(creation)} articles**
- Taxonomy distribution:

{creation["taxonomy_case"].value_counts().to_string()}

## Topic evolution

In the same final topic from {int(TT)} to {int(TT+5)}, we find **{len(evolution)} articles**.

This confirms whether the emerging topic continued as a coherent research direction after the candidate article.
"""

(OUT_DIR / "00_case_study_summary.md").write_text(summary_md, encoding="utf-8")

# ============================================================
# 6. Figure A — Candidate timeline
# ============================================================

fig, ax = plt.subplots(figsize=(14, 4.8))

events = [
    (TA, "Article appears\nas outlier", "#1f77b4"),
    (TT, "Topic created\nand article integrates", "#d62728"),
]
for x, label, color in events:
    ax.scatter([x], [0], s=500, color=color, zorder=3)
    ax.text(x, 0.22, label, ha="center", va="bottom", fontsize=13, fontweight="bold", color=color)

ax.plot([TA, TT], [0, 0], linewidth=4, color="#8796ad", zorder=1)
ax.annotate(
    f"anticipation = {int(TT-TA)} year",
    xy=((TA+TT)/2, 0),
    xytext=((TA+TT)/2, -0.35),
    ha="center",
    arrowprops=dict(arrowstyle="->", color="#08122d"),
    fontsize=13,
    color="#08122d",
)

ax.set_xlim(TA - 0.8, TT + 0.8)
ax.set_ylim(-0.7, 0.8)
ax.set_yticks([])
ax.set_xticks([TA, TT])
ax.set_xticklabels([int(TA), int(TT)], fontsize=13)
ax.set_title("TOAfirst trajectory — W1983220355", fontsize=18, fontweight="bold")
ax.text(
    TA, -0.55,
    wrap_title(target_row.get("title"), 50),
    ha="left",
    va="top",
    fontsize=12,
    bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f8ff", edgecolor="#9bb7d4"),
)
ax.grid(axis="x", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_A_candidate_timeline.png", dpi=220, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_A_candidate_timeline.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 7. Figure A2 — Candidate card
# ============================================================

fig, ax = plt.subplots(figsize=(13, 7))
ax.axis("off")

card_text = f"""
Work ID: {WORK_ID}

Title:
{wrap_title(target_row.get("title"), 72)}

Dataset: Neural Networks / T10320
Taxonomy case: {target_row.get("taxonomy_case")}
Agreement: {toa_agreement}/{n_models_found} models

TA = {int(TA)}    TT = {int(TT)}    TI = {int(TI)}
Anticipation: {int(TT-TA)} year

Representative run:
{REP_MODEL} / {REP_RUN}
"""

ax.text(
    0.03, 0.95,
    "High-agreement TOAfirst candidate",
    fontsize=22,
    fontweight="bold",
    color="#08122d",
    va="top",
)

ax.text(
    0.04, 0.82,
    card_text,
    fontsize=15,
    va="top",
    family="monospace",
    bbox=dict(boxstyle="round,pad=0.8", facecolor="#f7f9fc", edgecolor="#9bb7d4"),
)

ax.text(
    0.04, 0.08,
    "Interpretation: the article appears before the topic exists, then integrates exactly when the topic is created.",
    fontsize=14,
    fontweight="bold",
    color="#006d77",
)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig_A_candidate_card.png", dpi=220, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_A_candidate_card.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 8. Figure B — Topic creation composition
# ============================================================

case_counts = creation["taxonomy_case"].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(case_counts.index, case_counts.values)
ax.set_title(f"Articles forming the topic at creation time TT={int(TT)}", fontsize=16, fontweight="bold")
ax.set_ylabel("Number of articles")
ax.set_xlabel("Taxonomy case")
ax.grid(axis="y", alpha=0.25)

for b in bars:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.2, int(b.get_height()), ha="center", fontsize=12)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig_B_creation_case_counts.png", dpi=220, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_B_creation_case_counts.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 9. Figure B2 — Bubble map at creation
# ============================================================

plot_df = creation.copy()
plot_df["year_num"] = pd.to_numeric(plot_df["year"], errors="coerce")
plot_df["is_target"] = plot_df["work_id"].astype(str) == WORK_ID

colors = {
    "TOAfirst": "#1f77b4",
    "Tfirst": "#2ca02c",
    "TOAlate": "#ff7f0e",
    "Tlate": "#98df8a",
    "TODlate": "#9467bd",
}

fig, ax = plt.subplots(figsize=(15, 7))

for case, sub in plot_df.groupby("taxonomy_case"):
    y = np.arange(len(sub))
    x = sub["year_num"].values
    ax.scatter(
        x,
        y,
        s=np.where(sub["is_target"], 380, 160),
        color=colors.get(case, "#777777"),
        edgecolor=np.where(sub["is_target"], "#d62728", "#333333"),
        linewidth=np.where(sub["is_target"], 3, 0.6),
        label=case,
        alpha=0.9,
    )
    for xi, yi, title, wid, is_target in zip(x, y, sub["title"], sub["work_id"], sub["is_target"]):
        label = str(title)
        label = label[:55] + "..." if len(label) > 58 else label
        if is_target:
            label = "TARGET: " + label
        ax.text(xi + 0.05, yi, label, va="center", fontsize=8.5)

ax.axvline(TT, color="#d62728", linestyle="--", linewidth=2)
ax.text(TT + 0.05, len(plot_df) + 0.5, f"Topic creation TT={int(TT)}", color="#d62728", fontsize=12, fontweight="bold")
ax.set_title("Topic creation neighborhood: finance + neural networks", fontsize=17, fontweight="bold")
ax.set_xlabel("Article year")
ax.set_yticks([])
ax.set_xlim(min(plot_df["year_num"].min(), TA) - 1, TT + 1.5)
ax.set_ylim(-1, len(plot_df) + 1.5)
ax.legend(loc="lower right")
ax.grid(axis="x", alpha=0.25)
fig.tight_layout()
fig.savefig(OUT_DIR / "fig_B_creation_bubble_map.png", dpi=220, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_B_creation_bubble_map.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 10. Tables as images
# ============================================================

table_cols = ["work_id", "title", "date", "year", "taxonomy_case", "TA", "TT", "TI"]
table_cols = [c for c in table_cols if c in creation.columns]

save_table_image(
    creation[table_cols],
    OUT_DIR / "table_B_articles_forming_topic_at_creation.png",
    title=f"Articles forming the topic at creation time TT={int(TT)}",
    max_rows=22,
    fontsize=7,
)

save_table_image(
    evolution[table_cols],
    OUT_DIR / "table_C_topic_evolution_articles.png",
    title=f"Articles in the same final topic from {int(TT)} to {int(TT+5)}",
    max_rows=18,
    fontsize=7,
)

# ============================================================
# 11. Figure C — Topic evolution after creation
# ============================================================

evo_counts = (
    evolution
    .assign(year_num=pd.to_numeric(evolution["year"], errors="coerce"))
    .groupby(["year_num", "taxonomy_case"])
    .size()
    .reset_index(name="count")
)

pivot = evo_counts.pivot(index="year_num", columns="taxonomy_case", values="count").fillna(0).sort_index()

fig, ax = plt.subplots(figsize=(12, 6))
bottom = np.zeros(len(pivot))
for case in pivot.columns:
    ax.bar(pivot.index.astype(int), pivot[case].values, bottom=bottom, label=case, color=colors.get(case, None))
    bottom += pivot[case].values

ax.axvline(TT, color="#d62728", linestyle="--", linewidth=2)
ax.set_title(f"Evolution of the same final topic after creation — final topic {int(FINAL_GID) if not pd.isna(FINAL_GID) else 'NA'}", fontsize=16, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Number of articles")
ax.legend()
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig_C_topic_evolution_by_year.png", dpi=220, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_C_topic_evolution_by_year.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 12. Figure C2 — Retrospective validation timeline
# ============================================================

fig, ax = plt.subplots(figsize=(15, 5.5))

timeline_items = [
    (1990, "Candidate article appears\nas TOAfirst outlier"),
    (1991, "Topic creation:\nfinance + neural networks"),
    (1992, "ARIMA vs neural networks\nfor stock market prediction"),
    (1993, "Combining neural networks\nand statistics"),
    (1994, "Stock performance modeling\nusing neural networks"),
    (1996, "S&P 500 nonlinear\nprediction system"),
]

x = [a for a, _ in timeline_items]
labels = [b for _, b in timeline_items]

ax.plot(x, np.zeros(len(x)), color="#8796ad", linewidth=4)
for xi, lab in zip(x, labels):
    ax.scatter([xi], [0], s=300, color="#006d77", zorder=3)
    ax.text(xi, 0.17, lab, ha="center", va="bottom", fontsize=11)

ax.scatter([1990], [0], s=450, color="#d62728", zorder=4)
ax.text(1990, -0.33, "W1983220355", ha="center", va="top", fontsize=12, fontweight="bold", color="#d62728")

ax.set_xlim(1989.4, 1996.6)
ax.set_ylim(-0.55, 0.65)
ax.set_yticks([])
ax.set_xticks(x)
ax.set_title("Retrospective validation: the candidate anticipates a coherent research direction", fontsize=16, fontweight="bold")
ax.grid(axis="x", alpha=0.25)

fig.tight_layout()
fig.savefig(OUT_DIR / "fig_C_retrospective_validation_timeline.png", dpi=220, bbox_inches="tight")
fig.savefig(OUT_DIR / "fig_C_retrospective_validation_timeline.pdf", bbox_inches="tight")
plt.close(fig)

# ============================================================
# 13. Slide notes
# ============================================================

slide_notes = f"""# Speaker notes for 3 case-study slides

## Slide A — High-agreement TOAfirst candidate

This slide introduces the selected case-study article. The article is titled
"Stock market prediction system with modular neural networks" and appeared in 1990.
In the representative run, it is classified as TOAfirst. This means that the article
first appeared before the topic existed, and was integrated exactly when the topic was created.

The important point is the inter-model agreement: {toa_agreement}/{n_models_found} embedding models
classify it as TOAfirst. So this is not just a model-specific artifact. It is a high-confidence
candidate for qualitative validation.

## Slide B — Topic formed around the article

This slide looks at the articles that formed the topic at creation time.
The topic appears in {int(TT)}, and the target article is integrated into topic {int(GID_TI)}.
At this creation point, the topic contains {len(creation)} articles:
{creation["taxonomy_case"].value_counts().to_dict()}.

The titles show a coherent theme around neural networks for financial and economic prediction:
stock-market prediction, bond rating, mortgage underwriting, bank bankruptcy, and decision making.
This suggests that the detected topic is semantically meaningful.

## Slide C — Retrospective validation

This slide checks whether the topic continues after its creation.
After {int(TT)}, follow-up articles from 1992 to 1996 continue the same direction:
ARIMA vs neural networks, backpropagation and market efficiency, stock forecasting,
stock performance modeling, and S&P 500 prediction.

This supports the weak-signal hypothesis retrospectively:
the 1990 article appeared before the topic was clearly formed, and later joined a coherent
research direction. We should not say that it predicted the future, but it is a strong
example of an anticipatory outlier.
"""

(OUT_DIR / "04_speaker_notes_for_case_study_slides.md").write_text(slide_notes, encoding="utf-8")

# ============================================================
# 14. Print summary
# ============================================================

print("="*100)
print("CASE STUDY OUTPUTS GENERATED")
print("="*100)
print(f"Output directory: {OUT_DIR}")
print()
print("Target:")
print(f"  work_id: {WORK_ID}")
print(f"  title: {target_row.get('title')}")
print(f"  taxonomy_case: {target_row.get('taxonomy_case')}")
print(f"  agreement: {toa_agreement}/{n_models_found}")
print(f"  TA={TA}, TT={TT}, TI={TI}")
print(f"  topic at creation/integration: {GID_TI}")
print(f"  final topic: {FINAL_GID}")
print()
print("Topic creation:")
print(f"  articles at creation: {len(creation)}")
print(creation["taxonomy_case"].value_counts())
print()
print("Topic evolution:")
print(f"  articles from {int(TT)} to {int(TT+5)} in same final topic: {len(evolution)}")
print()
print("Files:")
for p in sorted(OUT_DIR.iterdir()):
    print(" ", p.name)
