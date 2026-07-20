from pathlib import Path
import pandas as pd
import re
import numpy as np

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
RUNS = PROJECT / "outputs" / "runs"
REPORTS = PROJECT / "outputs" / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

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

    return topic, model, run_name, dim, align, mcs, str(run_dir)

rows = []

for f in RUNS.rglob("topic_modeling_summary.csv"):
    parsed = parse_path(f)
    if parsed is None:
        continue

    topic, model, run_name, dim, align, mcs, run_dir = parsed

    try:
        df = pd.read_csv(f)
    except Exception:
        continue

    if df.empty:
        continue

    r = df.iloc[0].to_dict()
    r["_topic_dir"] = topic
    r["_model_dir"] = model
    r["_run_name"] = run_name
    r["_umap_dim_parsed"] = dim
    r["_align_parsed"] = align
    r["_mcs_parsed"] = mcs
    r["_run_dir"] = run_dir
    rows.append(r)

allruns = pd.DataFrame(rows)

quick = allruns[
    (allruns["_align_parsed"] == 0.3)
    & (allruns["_mcs_parsed"] == 10)
].copy()

if quick.empty:
    raise SystemExit("No align=0.3 quick results found.")

for c in ["n_TOAfirst", "n_TOAlate", "n_articles"]:
    if c not in allruns.columns:
        allruns[c] = np.nan

allruns["toa_rate"] = (allruns["n_TOAfirst"] + allruns["n_TOAlate"]) / allruns["n_articles"]

metrics = [
    "silhouette_sampled_final_window",
    "final_noise_ratio",
    "n_global_topics",
    "n_final_clusters",
    "n_TOAfirst",
    "n_TOAlate",
    "toa_rate",
]

comparison_rows = []

for _, q in quick.iterrows():
    key_topic = q["_topic_dir"]
    key_model = q["_model_dir"]
    key_dim = q["_umap_dim_parsed"]
    key_mcs = q["_mcs_parsed"]

    base = allruns[
        (allruns["_topic_dir"] == key_topic)
        & (allruns["_model_dir"] == key_model)
        & (allruns["_umap_dim_parsed"] == key_dim)
        & (allruns["_mcs_parsed"] == key_mcs)
        & (allruns["_align_parsed"].isin([0.5, 0.7]))
    ]

    row = {
        "topic": key_topic,
        "model": key_model,
        "umap_dim": key_dim,
        "mcs": key_mcs,
        "run_align03": q["_run_dir"],
    }

    for metric in metrics:
        if metric not in allruns.columns:
            continue

        val03 = q.get(metric, np.nan)
        row[f"{metric}_align03"] = val03

        for a in [0.5, 0.7]:
            tag = str(a).replace(".", "p")
            b = base[base["_align_parsed"] == a]

            if b.empty:
                row[f"{metric}_align{tag}"] = np.nan
                row[f"delta_{metric}_03_minus_{tag}"] = np.nan
            else:
                valb = b.iloc[0].get(metric, np.nan)
                row[f"{metric}_align{tag}"] = valb
                row[f"delta_{metric}_03_minus_{tag}"] = val03 - valb

    comparison_rows.append(row)

comp = pd.DataFrame(comparison_rows)

out_csv = REPORTS / "align03_quick_comparison.csv"
comp.to_csv(out_csv, index=False)

def med_abs(col):
    if col not in comp.columns:
        return np.nan
    return comp[col].abs().median()

sil_change = med_abs("delta_silhouette_sampled_final_window_03_minus_0p5")
noise_change_pp = med_abs("delta_final_noise_ratio_03_minus_0p5") * 100
toa_change_pp = med_abs("delta_toa_rate_03_minus_0p5") * 100

topic_pct_changes = []
for _, r in comp.iterrows():
    a = r.get("n_global_topics_align03", np.nan)
    b = r.get("n_global_topics_align0p5", np.nan)
    if pd.notna(a) and pd.notna(b) and b != 0:
        topic_pct_changes.append(abs((a - b) / b) * 100)

topic_change_pct = float(np.median(topic_pct_changes)) if topic_pct_changes else np.nan

useful_flags = 0
if pd.notna(sil_change) and sil_change > 0.02:
    useful_flags += 1
if pd.notna(noise_change_pp) and noise_change_pp > 3:
    useful_flags += 1
if pd.notna(toa_change_pp) and toa_change_pp > 1:
    useful_flags += 1
if pd.notna(topic_change_pct) and topic_change_pct > 10:
    useful_flags += 1

if useful_flags >= 2:
    conclusion = (
        "align=0.3 changes the results substantially. "
        "It is useful as a sensitivity test, but it may be too permissive "
        "and should be interpreted carefully."
    )
else:
    conclusion = (
        "align=0.3 does not substantially change the results compared with align=0.5. "
        "It is probably not worth expanding to a full experiment."
    )

out_md = REPORTS / "align03_quick_conclusion.md"
out_md.write_text(f"""# Quick sensitivity test: alignment threshold 0.3

Compared configurations: {len(comp)}

## Median absolute changes versus align=0.5

- Silhouette change: {sil_change:.4f}
- Noise ratio change: {noise_change_pp:.2f} percentage points
- TOA rate change: {toa_change_pp:.2f} percentage points
- Number of global topics change: {topic_change_pct:.2f} %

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
