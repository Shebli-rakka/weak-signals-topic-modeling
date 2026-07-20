#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import PROJECT_DIR


def main() -> None:
    reports = PROJECT_DIR / "outputs/reports"
    reports.mkdir(parents=True, exist_ok=True)
    files = sorted((PROJECT_DIR / "outputs/runs").rglob("topic_modeling_summary.csv"))
    rows = []
    failures = []
    for path in files:
        try:
            df = pd.read_csv(path)
            df["summary_path"] = str(path)
            rows.append(df)
        except Exception as exc:
            failures.append({"path": str(path), "error": repr(exc)})
    all_df = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(all_df):
        if "n_final_clusters" not in all_df.columns and "n_clusters" in all_df.columns:
            all_df["n_final_clusters"] = all_df["n_clusters"]
        if "final_noise_ratio" not in all_df.columns and "noise_ratio" in all_df.columns:
            all_df["final_noise_ratio"] = all_df["noise_ratio"]
        if "n_final_outliers" not in all_df.columns and "n_outliers" in all_df.columns:
            all_df["n_final_outliers"] = all_df["n_outliers"]
        if "silhouette_sampled_final_window" not in all_df.columns and "silhouette_sampled" in all_df.columns:
            all_df["silhouette_sampled_final_window"] = all_df["silhouette_sampled"]
        if "silhouette_sampled_final_window" not in all_df.columns:
            all_df["silhouette_sampled_final_window"] = 0
        taxonomy_cols = ["n_TOAfirst", "n_TOAlate", "n_TODlate", "n_Tfirst", "n_Tlate", "n_Orecent", "n_Oold"]
        for col in taxonomy_cols:
            if col not in all_df.columns:
                all_df[col] = 0
    all_path = reports / "topic_modeling_all_runs_summary.csv"
    all_df.to_csv(all_path, index=False)
    if len(all_df):
        candidates = all_df[(all_df["n_final_clusters"] >= 5) & (all_df["final_noise_ratio"] <= 0.80)].copy()
        if candidates.empty:
            candidates = all_df.copy()
        candidates["rank_score"] = (
            candidates["final_noise_ratio"].fillna(1)
            - 0.01 * candidates["n_final_clusters"].fillna(0)
            - candidates["silhouette_sampled_final_window"].fillna(0)
        )
        best = candidates.sort_values(["topic_slug", "rank_score"]).groupby("topic_slug", as_index=False).head(5)
    else:
        best = pd.DataFrame()
    best.to_csv(reports / "topic_modeling_best_configs.csv", index=False)
    pd.DataFrame(failures).to_csv(reports / "topic_modeling_failures.csv", index=False)
    md = "# Topic Modeling Summary\n\n"
    md += f"- Runs collected: {len(all_df)}\n"
    md += f"- Failures while reading summaries: {len(failures)}\n\n"
    if len(all_df):
        md += "## Cumulative Temporal Metrics\n\n"
        md += "- Main clustering metric: `n_final_clusters`\n"
        md += "- Main outlier metric: `final_noise_ratio`\n"
        md += "- Weak-signal taxonomy columns: `n_TOAfirst`, `n_TOAlate`, `n_TODlate`, `n_Tfirst`, `n_Tlate`, `n_Orecent`, `n_Oold`\n"
        md += "- `theta_integrat_p90` is computed as P90 of `TI - TA` among real outlier-to-topic integrations.\n\n"
    if len(best):
        md += "## Best Config Candidates\n\n```csv\n" + best.to_csv(index=False) + "```\n"
    (reports / "topic_modeling_markdown_summary.md").write_text(md, encoding="utf-8")
    print(f"Collected {len(all_df)} run summaries into {all_path}")


if __name__ == "__main__":
    main()
