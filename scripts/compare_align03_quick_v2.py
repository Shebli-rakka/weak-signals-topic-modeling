from pathlib import Path
import pandas as pd
import re
import numpy as np

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
RUNS = PROJECT / "outputs" / "runs"
REPORTS = PROJECT / "outputs" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

CASE_COLS = [
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
]

def parse_path(p: Path):
    run_dir = p.parent
    run_name = run_dir.name
    model = run_dir.parent.name
    topic = run_dir.parent.parent.name

    m = re.match(r"d(\d+)_align(\d+p\d+)_mcs(\d+)", run_name)
    if not m:
        return None

    dim = int(m.group(1))
    align = float(m.group(2).replace("p", "."))
    mcs = int(m.group(3))

    return topic, model, dim, align, mcs, str(run_dir)

def get_total_articles(row):
    # First try explicit article count columns
    for col in ["n_articles", "n_documents", "n_docs", "total_articles"]:
        if col in row.index and pd.notna(row[col]) and row[col] > 0:
            return row[col]

    # Otherwise reconstruct from all taxonomy cases, only if all are present
    if all(c in row.index for c in CASE_COLS):
        total = sum(row[c] for c in CASE_COLS if pd.notna(row[c]))
        if total > 0:
            return total

    return np.nan

rows = []

for f in RUNS.rglob("topic_modeling_summary.csv"):
    parsed = parse_path(f)
    if parsed is None:
        continue

    topic, model, dim, align, mcs, run_dir = parsed

    try:
        df = pd.read_csv(f)
    except Exception:
        continue

    if df.empty:
        continue

    r = df.iloc[0].copy()
    r["_topic"] = topic
    r["_model"] = model
    r["_umap_dim"] = dim
    r["_align"] = align
    r["_mcs"] = mcs
    r["_run_dir"] = run_dir

    total = get_total_articles(r)
    r["_n_articles_total"] = total

    if pd.notna(total) and total > 0:
        r["_toa_rate"] = (r.get("n_TOAfirst", 0) + r.get("n_TOAlate", 0)) / total
    else:
        r["_toa_rate"] = np.nan

    rows.append(r)

allruns = pd.DataFrame(rows)

quick = allruns[
    (allruns["_align"] == 0.3)
    & (allruns["_mcs"] == 10)
].copy()

if quick.empty:
    raise SystemExit("No align=0.3 results found.")

metrics = [
    "silhouette_sampled_final_window",
    "final_noise_ratio",
    "n_global_topics",
    "n_final_clusters",
    "n_TOAfirst",
    "n_TOAlate",
    "_toa_rate",
]

comparison_rows = []

for _, q in quick.iterrows():
    topic = q["_topic"]
    model = q["_model"]
    dim = q["_umap_dim"]
    mcs = q["_mcs"]

    base = allruns[
        (allruns["_topic"] == topic)
        & (allruns["_model"] == model)
        & (allruns["_umap_dim"] == dim)
        & (allruns["_mcs"] == mcs)
        & (allruns["_align"].isin([0.5, 0.7]))
    ]

    row = {
        "topic": topic,
        "model": model,
        "umap_dim": dim,
        "mcs": mcs,
        "n_articles_total_align03": q["_n_articles_total"],
        "run_align03": q["_run_dir"],
    }

    for metric in metrics:
        val03 = q.get(metric, np.nan)
        clean_metric = metric.replace("_", "", 1) if metric.startswith("_") else metric

        row[f"{clean_metric}_align03"] = val03

        for a in [0.5, 0.7]:
            tag = str(a).replace(".", "p")
            b = base[base["_align"] == a]

            if b.empty:
                row[f"{clean_metric}_align{tag}"] = np.nan
                row[f"delta_{clean_metric}_03_minus_{tag}"] = np.nan
            else:
                valb = b.iloc[0].get(metric, np.nan)
                row[f"{clean_metric}_align{tag}"] = valb
                row[f"delta_{clean_metric}_03_minus_{tag}"] = val03 - valb

    comparison_rows.append(row)

comp = pd.DataFrame(comparison_rows)

out_csv = REPORTS / "align03_quick_comparison_v2.csv"
comp.to_csv(out_csv, index=False)

def med_abs(col):
    if col not in comp.columns:
        return np.nan
    return comp[col].abs().median()

sil_change = med_abs("delta_silhouette_sampled_final_window_03_minus_0p5")
noise_change_pp = med_abs("delta_final_noise_ratio_03_minus_0p5") * 100
toa_change_pp = med_abs("delta_toa_rate_03_minus_0p5") * 100
topics_change_pct = np.nan

topic_pct_changes = []
for _, r in comp.iterrows():
    a = r.get("n_global_topics_align03", np.nan)
    b = r.get("n_global_topics_align0p5", np.nan)
    if pd.notna(a) and pd.notna(b) and b != 0:
        topic_pct_changes.append(abs((a - b) / b) * 100)

if topic_pct_changes:
    topics_change_pct = float(np.median(topic_pct_changes))

useful_flags = 0
if pd.notna(sil_change) and sil_change > 0.02:
    useful_flags += 1
if pd.notna(noise_change_pp) and noise_change_pp > 3:
    useful_flags += 1
if pd.notna(toa_change_pp) and toa_change_pp > 1:
    useful_flags += 1
if pd.notna(topics_change_pct) and topics_change_pct > 10:
    useful_flags += 1

if useful_flags >= 2:
    conclusion = (
        "The lower alignment threshold 0.3 changes the results substantially. "
        "It is useful as a sensitivity test, but it may be too permissive and should be interpreted carefully."
    )
else:
    conclusion = (
        "The lower alignment threshold 0.3 does not substantially change the results compared with 0.5. "
        "It is therefore not worth expanding the full experimental grid to this threshold."
    )

out_md = REPORTS / "align03_quick_conclusion_v2.md"
out_md.write_text(f"""# Quick sensitivity test: alignment threshold 0.3

Compared configurations: {len(comp)}

## Median absolute changes versus align=0.5

- Silhouette change: {sil_change:.4f}
- Final noise ratio change: {noise_change_pp:.2f} percentage points
- TOA rate change: {toa_change_pp:.3f} percentage points
- Number of global topics change: {topics_change_pct:.2f} %

## Conclusion

{conclusion}

## Output CSV

{out_csv}
""")

print("=" * 80)
print(f"Wrote comparison CSV: {out_csv}")
print(f"Wrote conclusion MD: {out_md}")
print("=" * 80)
print(out_md.read_text())

print("\nPreview TOA rates:")
cols = [
    "topic",
    "model",
    "umap_dim",
    "toa_rate_align03",
    "toa_rate_align0p5",
    "delta_toa_rate_03_minus_0p5",
]
print(comp[cols].head(18).to_string(index=False))
