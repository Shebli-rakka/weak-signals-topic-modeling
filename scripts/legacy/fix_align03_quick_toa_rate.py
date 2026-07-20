from pathlib import Path
import pandas as pd
import numpy as np

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
REPORTS = PROJECT / "outputs" / "reports"

p = REPORTS / "align03_quick_comparison.csv"
df = pd.read_csv(p)

case_cols = [
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
]

# For each alignment, reconstruct total articles from taxonomy counts
for suffix in ["align03", "align0p5", "align0p7"]:
    cols = [f"{c}_{suffix}" for c in case_cols if f"{c}_{suffix}" in df.columns]

    if cols:
        total = df[cols].sum(axis=1)
        df[f"n_articles_reconstructed_{suffix}"] = total
        df[f"toa_rate_fixed_{suffix}"] = (
            df[f"n_TOAfirst_{suffix}"] + df[f"n_TOAlate_{suffix}"]
        ) / total

# Deltas
df["delta_toa_rate_fixed_03_minus_0p5"] = df["toa_rate_fixed_align03"] - df["toa_rate_fixed_align0p5"]
df["delta_toa_rate_fixed_03_minus_0p7"] = df["toa_rate_fixed_align03"] - df["toa_rate_fixed_align0p7"]

out = REPORTS / "align03_quick_comparison_fixed_toa_rate.csv"
df.to_csv(out, index=False)

toa_change_pp_05 = df["delta_toa_rate_fixed_03_minus_0p5"].abs().median() * 100
toa_change_pp_07 = df["delta_toa_rate_fixed_03_minus_0p7"].abs().median() * 100

print("Wrote:", out)
print()
print("Median absolute TOA-rate change:")
print(f"align 0.3 vs 0.5: {toa_change_pp_05:.3f} percentage points")
print(f"align 0.3 vs 0.7: {toa_change_pp_07:.3f} percentage points")
print()
print("Preview:")
cols = [
    "topic", "model", "umap_dim",
    "toa_rate_fixed_align03",
    "toa_rate_fixed_align0p5",
    "delta_toa_rate_fixed_03_minus_0p5",
]
print(df[cols].head(10).to_string(index=False))
