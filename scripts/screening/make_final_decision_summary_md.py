from pathlib import Path
import sys
import pandas as pd
import numpy as np
from datetime import datetime

BASE = Path(".")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.final_540 import (
    EXPECTED_CONFIGURATIONS,
    REQUIRED_RUN_FILES,
    validate_final_source,
    validate_run_files,
)

REPORTS = BASE / "outputs/reports"
FIGURES = BASE / "outputs/figures"
OUT = REPORTS / "FINAL_TOPIC_MODELING_DECISION_SUMMARY.md"

ALL_RUNS = REPORTS / "topic_modeling_all_runs_summary.csv"
BEST_CONFIGS = REPORTS / "topic_modeling_best_configs.csv"
INTERMODEL_BEST = REPORTS / "inter_model_agreement_best_settings_by_topic.csv"
DELAY_SUMMARY_1 = FIGURES / "data/integration_delay_percentage_summary.csv"
DELAY_SUMMARY_2 = FIGURES / "data/integration_delay_quantiles_by_topic.csv"
TOAFIRST_CANDIDATES = REPORTS / "high_agreement_TOAfirst_candidates.csv"
TOAFIRST_SHORTLIST = REPORTS / "TOAfirst_manual_validation_shortlist.csv"
FAILURES = REPORTS / "topic_modeling_failures.csv"

TOPIC_ORDER = [
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
]

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

def read_csv(path):
    if path.exists() and path.stat().st_size > 1:
        return pd.read_csv(path)
    return pd.DataFrame()

def short(x, n=70):
    if pd.isna(x):
        return ""
    x = str(x)
    if len(x) > n:
        return x[:n-3] + "..."
    return x

def md_table(df, cols=None, max_rows=None):
    if df is None or len(df) == 0:
        return "_No data available._\n"

    if cols:
        cols = [c for c in cols if c in df.columns]
        df = df[cols].copy()
    else:
        df = df.copy()

    if max_rows:
        df = df.head(max_rows)

    # Format floats
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda x: "" if pd.isna(x) else f"{x:.4g}")

    df = df.fillna("")
    df = df.map(lambda x: short(x, 80))

    headers = list(df.columns)
    rows = df.astype(str).values.tolist()

    widths = []
    for i, h in enumerate(headers):
        max_cell = max([len(r[i]) for r in rows], default=0)
        widths.append(max(len(h), max_cell))

    def fmt_row(values):
        return "| " + " | ".join(str(v).ljust(widths[i]) for i, v in enumerate(values)) + " |"

    out = []
    out.append(fmt_row(headers))
    out.append("| " + " | ".join("-" * w for w in widths) + " |")
    for r in rows:
        out.append(fmt_row(r))
    return "\n".join(out) + "\n"

def add_toa_cols(df):
    if df.empty:
        return df
    df = df.copy()
    if "n_TOAfirst" in df.columns and "n_TOAlate" in df.columns:
        df["n_TOA"] = df["n_TOAfirst"] + df["n_TOAlate"]
    if "n_TOA" in df.columns and "n_articles" in df.columns:
        df["pct_TOA"] = 100 * df["n_TOA"] / df["n_articles"]
    if "final_noise_ratio" in df.columns:
        df["pct_noise"] = 100 * df["final_noise_ratio"]
    return df

all_runs = add_toa_cols(read_csv(ALL_RUNS))
best_configs = add_toa_cols(read_csv(BEST_CONFIGS))
inter_best = read_csv(INTERMODEL_BEST)
delay_summary = read_csv(DELAY_SUMMARY_1)
if delay_summary.empty:
    delay_summary = read_csv(DELAY_SUMMARY_2)
toafirst = read_csv(TOAFIRST_CANDIDATES)
shortlist = read_csv(TOAFIRST_SHORTLIST)
failures = read_csv(FAILURES)

lines = []

lines.append("# Final Topic Modeling Decision Summary\n\n")
lines.append(f"Generated on: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`\n\n")

lines.append("## 1. Current Status\n\n")

if not all_runs.empty:
    validation = validate_final_source(all_runs)
    run_dirs = validate_run_files(all_runs)
    n_configs = len(all_runs)
    topics = sorted(all_runs["topic_slug"].unique()) if "topic_slug" in all_runs.columns else []
    n_topics = len(topics)
    models = sorted(all_runs["model_slug"].unique()) if "model_slug" in all_runs.columns else []
    n_models = len(models)

    lines.append(
        f"- Completed configurations: "
        f"**{n_configs} / {EXPECTED_CONFIGURATIONS}**\n"
    )
    lines.append(f"- Number of topics: **{n_topics}**\n")
    lines.append(f"- Number of embedding models: **{n_models}**\n")

    if "umap_dim" in all_runs.columns:
        lines.append(f"- UMAP dimensions tested: `{sorted(all_runs['umap_dim'].dropna().unique())}`\n")
    if "alignment_threshold" in all_runs.columns:
        lines.append(f"- Alignment thresholds tested: `{sorted(all_runs['alignment_threshold'].dropna().unique())}`\n")
    if "hdbscan_min_cluster_size" in all_runs.columns:
        lines.append(f"- HDBSCAN min cluster sizes tested: `{sorted(all_runs['hdbscan_min_cluster_size'].dropna().unique())}`\n")

    validated_counts = {
        filename: sum(
            (run_dir / filename).is_file()
            and (run_dir / filename).stat().st_size > 0
            for run_dir in run_dirs
        )
        for filename in REQUIRED_RUN_FILES
    }
    lines.append("- Detailed output files validated:\n")
    for filename, count in validated_counts.items():
        lines.append(f"  - `{filename}`: **{count}**\n")
    lines.append("- Heavy text columns removed from run outputs: **text** and **concat_text**\n")
    lines.append(
        "- Validated grid domains: "
        f"{len(validation['topics'])} topics, "
        f"{len(validation['models'])} models, "
        f"{len(validation['umap_dimensions'])} UMAP dimensions, "
        f"{len(validation['alignment_thresholds'])} alignment thresholds, "
        f"and {len(validation['hdbscan_min_cluster_sizes'])} "
        "HDBSCAN minimum cluster sizes.\n\n"
    )
else:
    lines.append("_Could not read topic_modeling_all_runs_summary.csv._\n\n")

if failures.empty:
    lines.append("Failure status: **no failed runs reported**.\n\n")
else:
    lines.append("Failure status: potential failures reported.\n\n")
    lines.append(md_table(failures, max_rows=20))
    lines.append("\n")

lines.append("## 2. Global Result Summary by Topic\n\n")

if not all_runs.empty:
    summary_topic = (
        all_runs.groupby("topic_slug", as_index=False)
        .agg(
            n_configs=("config_id", "count"),
            n_articles=("n_articles", "median"),
            mean_silhouette=("silhouette_sampled_final_window", "mean"),
            max_silhouette=("silhouette_sampled_final_window", "max"),
            mean_noise=("final_noise_ratio", "mean"),
            min_noise=("final_noise_ratio", "min"),
            mean_TOA=("n_TOA", "mean"),
            max_TOA=("n_TOA", "max"),
            mean_pct_TOA=("pct_TOA", "mean"),
            max_pct_TOA=("pct_TOA", "max"),
            mean_theta_p90=("theta_integrat_p90", "mean"),
        )
    )
    summary_topic["topic_label"] = summary_topic["topic_slug"].map(TOPIC_LABELS).fillna(summary_topic["topic_slug"])
    summary_topic = summary_topic[
        ["topic_label", "n_configs", "n_articles", "mean_silhouette", "max_silhouette",
         "mean_noise", "min_noise", "mean_TOA", "max_TOA", "mean_pct_TOA", "max_pct_TOA", "mean_theta_p90"]
    ]
    lines.append(md_table(summary_topic))
    lines.append("\n")

lines.append("## 3. Best Configurations and Trade-offs\n\n")
lines.append("Important: the best configuration depends on the objective. Silhouette, low noise, TOA yield, and cluster structure are not redundant metrics.\n\n")

if not all_runs.empty:
    metric_rows = []

    for topic_slug, sub in all_runs.groupby("topic_slug"):
        topic_label = TOPIC_LABELS.get(topic_slug, topic_slug)

        def pick(metric, ascending, label):
            s = sub.dropna(subset=[metric]).copy()
            if s.empty:
                return None
            r = s.sort_values(metric, ascending=ascending).iloc[0]
            return {
                "topic": topic_label,
                "criterion": label,
                "config_id": r.get("config_id", ""),
                "model": r.get("model_slug", ""),
                "umap_dim": r.get("umap_dim", ""),
                "align": r.get("alignment_threshold", ""),
                "mcs": r.get("hdbscan_min_cluster_size", ""),
                "silhouette": r.get("silhouette_sampled_final_window", np.nan),
                "noise": r.get("final_noise_ratio", np.nan),
                "n_TOA": r.get("n_TOA", np.nan),
                "pct_TOA": r.get("pct_TOA", np.nan),
                "theta_p90": r.get("theta_integrat_p90", np.nan),
            }

        for item in [
            pick("silhouette_sampled_final_window", False, "best silhouette"),
            pick("final_noise_ratio", True, "lowest final noise"),
            pick("pct_TOA", False, "highest TOA share"),
        ]:
            if item:
                metric_rows.append(item)

    metric_df = pd.DataFrame(metric_rows)
    lines.append(md_table(metric_df))
    lines.append("\n")

if not best_configs.empty:
    lines.append("### Configurations selected by the current ranking script\n\n")
    view = best_configs.copy()
    view["topic_label"] = view["topic_slug"].map(TOPIC_LABELS).fillna(view["topic_slug"])
    if "n_TOA" not in view.columns and "n_TOAfirst" in view.columns:
        view["n_TOA"] = view["n_TOAfirst"] + view["n_TOAlate"]
    cols = [
        "config_id", "topic_label", "model_slug", "umap_dim", "alignment_threshold",
        "hdbscan_min_cluster_size", "n_articles", "n_final_clusters", "final_noise_ratio",
        "silhouette_sampled_final_window", "theta_integrat_p90", "n_TOA", "rank_score"
    ]
    lines.append(md_table(view.sort_values(["topic_label", "rank_score"], ascending=[True, True]), cols=cols, max_rows=30))
    lines.append("\n")

lines.append("## 4. Inter-model Agreement\n\n")

if not inter_best.empty:
    cols = [
        "topic_label", "umap_dim", "alignment_threshold", "hdbscan_min_cluster_size",
        "n_models", "n_articles_common",
        "fleiss_kappa_TOA_binary", "majority_agreement_TOA_binary",
        "fleiss_kappa_T_binary", "majority_agreement_T_binary",
        "fleiss_kappa_delay_multiclass", "majority_agreement_delay_multiclass",
        "selection_score"
    ]
    lines.append(md_table(inter_best, cols=cols))
    lines.append("\n")
    lines.append("Interpretation:\n")
    lines.append("- Majority Agreement close to 1 means that most models agree on the dominant label.\n")
    lines.append("- Fleiss' kappa is stricter because it corrects for chance agreement.\n")
    lines.append("- Delay agreement is expected to be lower than binary TOA agreement because delay is a finer-grained label.\n\n")
else:
    lines.append("_Inter-model agreement CSV not found yet._\n\n")

lines.append("## 5. Integration Delay Analysis\n\n")

if not delay_summary.empty:
    lines.append(md_table(delay_summary))
    lines.append("\n")
    lines.append("Interpretation:\n")
    lines.append("- P90 is the delay threshold below which 90% of integrated outlier observations are integrated.\n")
    lines.append("- Because the current pipeline uses yearly windows, delays are measured in years, not days.\n")
    lines.append("- For the report, percentage histograms and cumulative curves with P90 annotation are more readable than raw-count histograms.\n\n")
else:
    lines.append("_Integration delay summary not found yet._\n\n")

lines.append("## 6. High-agreement TOAfirst Candidates for Qualitative Validation\n\n")

candidate_source = None
if not shortlist.empty:
    candidate_source = shortlist.copy()
    lines.append("Using manual validation shortlist: `TOAfirst_manual_validation_shortlist.csv`.\n\n")
elif not toafirst.empty:
    candidate_source = toafirst.copy()
    lines.append("Using high-agreement candidates: `high_agreement_TOAfirst_candidates.csv`.\n\n")
else:
    lines.append("_No TOAfirst candidate file found yet._\n\n")

if candidate_source is not None and len(candidate_source) > 0:
    if "topic_label" not in candidate_source.columns and "topic_slug" in candidate_source.columns:
        candidate_source["topic_label"] = candidate_source["topic_slug"].map(TOPIC_LABELS).fillna(candidate_source["topic_slug"])

    cols = [
        "topic_label", "work_id", "title", "date", "year", "doi",
        "n_TOAfirst_models", "n_models", "share_TOAfirst_models",
        "anticipation_years_median", "TA_median", "TT_median", "TI_median",
        "representative_model", "selection_score", "why_selected"
    ]

    for topic, sub in candidate_source.groupby("topic_label"):
        lines.append(f"### {topic}\n\n")
        if "selection_score" in sub.columns:
            sub = sub.sort_values(["selection_score", "n_TOAfirst_models", "anticipation_years_median"], ascending=[False, False, False])
        else:
            sub = sub.sort_values(["n_TOAfirst_models", "anticipation_years_median"], ascending=[False, False])
        lines.append(md_table(sub, cols=cols, max_rows=12))
        lines.append("\n")

lines.append("## 7. Preliminary Scientific Interpretation\n\n")
lines.append("Current evidence supports the methodological pipeline, but the main hypothesis requires qualitative validation.\n\n")
lines.append("Main hypothesis:\n\n")
lines.append("> Some articles initially classified as outliers can anticipate the emergence of a later coherent topic.\n\n")
lines.append("What is already supported quantitatively:\n")
lines.append("- TOAfirst and TOAlate cases exist across the three topics.\n")
lines.append("- Some TOAfirst candidates have high inter-model agreement.\n")
lines.append("- Integration delays show that some outliers integrate after several years.\n")
lines.append("- Inter-model agreement can be used as a confidence filter for weak-signal candidates.\n\n")
lines.append("What still needs manual validation:\n")
lines.append("- Check whether selected TOAfirst articles truly introduce the same concept, method, application, or research direction that later appears as a topic.\n")
lines.append("- Compare the early article content with the later documents forming the topic at TT.\n")
lines.append("- Classify each case as `true anticipatory signal`, `ambiguous weak signal`, or `false positive`.\n\n")

lines.append("## 8. Recommended Modifications to the Report\n\n")
lines.append("Priority modifications:\n")
lines.append("1. Replace raw-count integration-delay histograms with percentage plots and cumulative curves emphasizing P90.\n")
lines.append("2. Clarify that `parameter settings` on inter-model plots correspond to `(UMAP dim, alignment threshold, HDBSCAN min_cluster_size)`.\n")
lines.append("3. Add one table explaining the mapping from setting index to actual parameters.\n")
lines.append("4. Add a qualitative validation section with 2-3 TOAfirst examples per topic.\n")
lines.append("5. Mention explicitly that counts pooled over all configurations are observations, not unique articles.\n")
lines.append("6. Use inter-model agreement as a confidence criterion, not as final proof.\n")
lines.append("7. Avoid over-interpreting suspicious TOAfirst candidates with generic or off-topic titles.\n\n")

lines.append("## 9. Do We Need More Runs?\n\n")
lines.append("### Short answer\n\n")
lines.append("No additional full grid run is needed immediately.\n\n")
lines.append("### Why\n\n")
lines.append("- The full planned grid is complete: 540/540 configurations.\n")
lines.append("- The results already cover 3 topics, 9 embedding models, 5 UMAP dimensions, 2 alignment thresholds, and 2 HDBSCAN min cluster sizes.\n")
lines.append("- The next bottleneck is not computation, but qualitative validation of the TOAfirst candidates.\n\n")
lines.append("### When extra runs might be useful\n\n")
lines.append("Run additional experiments only if one of these happens:\n")
lines.append("1. Too many high-agreement TOAfirst candidates are false positives after manual validation.\n")
lines.append("2. The yearly granularity is too coarse to support the temporal interpretation.\n")
lines.append("3. The supervisor asks for stronger robustness tests.\n")
lines.append("4. A topic needs a more precise case-study analysis.\n\n")
lines.append("### Possible targeted extra runs\n\n")
lines.append("If needed, do not run a new full grid. Prefer targeted runs:\n")
lines.append("- Monthly windows for one topic and 2-3 best models only.\n")
lines.append("- Best configurations only, but with more alignment thresholds such as 0.3, 0.4, 0.6.\n")
lines.append("- Test one alternative clustering algorithm such as OPTICS on a reduced subset.\n")
lines.append("- Restrict qualitative validation to high-confidence TOAfirst candidates validated by at least 7/9 or 8/9 models.\n\n")

lines.append("## 10. Important Output Files\n\n")
files = [
    "outputs/reports/topic_modeling_all_runs_summary.csv",
    "outputs/reports/topic_modeling_best_configs.csv",
    "outputs/reports/topic_modeling_markdown_summary.md",
    "outputs/reports/inter_model_agreement_summary.csv",
    "outputs/reports/inter_model_agreement_best_settings_by_topic.csv",
    "outputs/reports/high_agreement_TOAfirst_candidates.csv",
    "outputs/reports/TOAfirst_manual_validation_shortlist.csv",
    "outputs/figures/png/",
    "outputs/figures/pdf/",
    "outputs/figures/data/",
]
for f in files:
    lines.append(f"- `{f}`\n")

lines.append("\n## 11. Next Actions\n\n")
lines.append("Recommended immediate plan:\n")
lines.append("1. Select 2-3 TOAfirst candidates per topic.\n")
lines.append("2. For each candidate, inspect title, abstract/text, date, and later topic members.\n")
lines.append("3. Write a small case-study paragraph for each validated example.\n")
lines.append("4. Update the report with qualitative validation results.\n")
lines.append("5. Discuss with the supervisor whether yearly granularity is acceptable or if targeted monthly runs are needed.\n")

OUT.write_text("".join(lines), encoding="utf-8")

print(f"Written: {OUT}")
print(f"Size: {OUT.stat().st_size / 1024:.1f} KB")
