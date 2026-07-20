from pathlib import Path
import argparse
import re
import textwrap
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import matplotlib.pyplot as plt

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")

CANDIDATE_FILES = [
    PROJECT / "outputs/case_studies/high_agreement_TOA_candidates/stable_high_agreement_TOA_candidates_by_article.csv",
    PROJECT / "outputs/case_studies/high_agreement_TOA_candidates/top20_high_agreement_TOA_candidates_per_dataset.csv",
]

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

CASE_ORDER = {
    "TOAfirst": 0,
    "TOAlate": 1,
    "TODlate": 2,
    "Tfirst": 3,
    "Tlate": 4,
    "Orecent": 5,
    "Oold": 6,
}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generic case-study extractor for high-agreement TOA candidates."
    )

    parser.add_argument("--work-id", required=True, help="Target work_id, e.g. W2093152516")
    parser.add_argument("--topic-slug", default=None, help="Dataset/topic slug, e.g. T11273_gnn")
    parser.add_argument("--model-slug", default=None, help="Embedding model slug, e.g. all_mpnet_base_v2")
    parser.add_argument("--setting", default=None, help="Run setting, e.g. d2_align0p5_mcs5")
    parser.add_argument("--max-report-articles", type=int, default=120)
    parser.add_argument("--out-suffix", default=None, help="Optional suffix for output folder")

    return parser.parse_args()


def clean_text(x, width=110):
    if pd.isna(x):
        return ""
    x = str(x)
    x = re.sub(r"<[^>]+>", "", x)
    x = x.replace("\n", " ").replace("\r", " ").strip()
    x = re.sub(r"\s+", " ", x)
    return textwrap.shorten(x, width=width, placeholder="...")


def safe_float(x):
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def infer_from_candidate_files(work_id: str):
    hits = []

    for p in CANDIDATE_FILES:
        if not p.exists():
            continue

        df = pd.read_csv(p)
        if "work_id" not in df.columns:
            continue

        sub = df[df["work_id"].astype(str) == work_id].copy()
        if sub.empty:
            continue

        hits.append(sub)

    if not hits:
        return {}

    cand = pd.concat(hits, ignore_index=True)

    sort_cols = []
    ascending = []

    for col in [
        "best_toafirst_votes",
        "best_toa_votes",
        "n_high_agreement_settings",
        "example_anticipation_years",
    ]:
        if col in cand.columns:
            sort_cols.append(col)
            ascending.append(False)

    if sort_cols:
        cand = cand.sort_values(sort_cols, ascending=ascending)

    row = cand.iloc[0].to_dict()

    return {
        "topic_slug": row.get("topic_slug"),
        "model_slug": row.get("example_ref_model"),
        "setting": row.get("example_setting"),
        "candidate_row": row,
    }


def resolve_inputs(args):
    inferred = infer_from_candidate_files(args.work_id)

    topic_slug = args.topic_slug or inferred.get("topic_slug")
    model_slug = args.model_slug or inferred.get("model_slug")
    setting = args.setting or inferred.get("setting")

    missing = []
    if not topic_slug:
        missing.append("--topic-slug")
    if not model_slug:
        missing.append("--model-slug")
    if not setting:
        missing.append("--setting")

    if missing:
        raise SystemExit(
            "Could not infer required values from candidate CSVs. "
            f"Please provide: {' '.join(missing)}"
        )

    return topic_slug, model_slug, setting, inferred.get("candidate_row", {})


def read_trajectory(run_dir: Path):
    p = run_dir / "document_trajectories.parquet"

    if not p.exists():
        raise FileNotFoundError(f"Missing trajectory file: {p}")

    available_cols = pq.read_schema(p).names

    wanted_cols = [
        "work_id",
        "doi",
        "title",
        "year",
        "date",
        "taxonomy_case",
        "TA",
        "TT",
        "TI",
        "first_outlier_time",
        "integration_delay_years",
        "global_topic_id_at_TI",
        "final_global_topic_id",
        "topic_creation_time",
        "matched_topic_name",
        "topic_score",
        "topic_distance",
    ]

    cols = [c for c in wanted_cols if c in available_cols]
    df = pq.read_table(p, columns=cols).to_pandas()

    for c in [
        "year",
        "TA",
        "TT",
        "TI",
        "first_outlier_time",
        "integration_delay_years",
        "global_topic_id_at_TI",
        "final_global_topic_id",
        "topic_creation_time",
        "topic_score",
        "topic_distance",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return df


def build_output_dir(work_id, topic_slug, model_slug, setting, out_suffix=None):
    safe_model = re.sub(r"[^A-Za-z0-9_.-]+", "_", model_slug)
    safe_setting = re.sub(r"[^A-Za-z0-9_.-]+", "_", setting)

    if out_suffix:
        name = f"{work_id}_{topic_slug}_{out_suffix}"
    else:
        name = f"{work_id}_{topic_slug}_{safe_model}_{safe_setting}"

    outdir = PROJECT / "outputs/case_studies" / name
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir


def save_bar_plot(df, x_col, y_col, title, xlabel, ylabel, out_png, out_pdf, vertical_line=None):
    plt.figure(figsize=(9.5, 5.2))

    x = pd.to_numeric(df[x_col], errors="coerce")
    y = pd.to_numeric(df[y_col], errors="coerce")

    plt.bar(x, y, width=0.65)

    if vertical_line is not None and pd.notna(vertical_line):
        plt.axvline(float(vertical_line), linestyle="--", linewidth=2)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(axis="y", linestyle="--", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_png, dpi=220)
    plt.savefig(out_pdf)
    plt.close()


def dataframe_preview(df, cols, n=40):
    existing = [c for c in cols if c in df.columns]
    if not existing:
        return ""
    return df[existing].head(n).to_string(index=False)


def main():
    args = parse_args()

    topic_slug, model_slug, setting, candidate_row = resolve_inputs(args)

    run_dir = PROJECT / "outputs/runs" / topic_slug / model_slug / setting
    outdir = build_output_dir(args.work_id, topic_slug, model_slug, setting, args.out_suffix)

    print("=" * 100)
    print("Generic case study")
    print("=" * 100)
    print("work_id   :", args.work_id)
    print("topic     :", topic_slug)
    print("model     :", model_slug)
    print("setting   :", setting)
    print("run_dir   :", run_dir)
    print("outdir    :", outdir)
    print("=" * 100)

    df = read_trajectory(run_dir)

    target_rows = df[df["work_id"].astype(str) == args.work_id].copy()

    if target_rows.empty:
        raise SystemExit(f"Target work_id {args.work_id} not found in {run_dir}")

    target = target_rows.iloc[0].copy()

    target_title = target.get("title", "")
    target_case = target.get("taxonomy_case", "")
    target_TA = safe_float(target.get("TA", np.nan))
    target_TT = safe_float(target.get("TT", np.nan))
    target_TI = safe_float(target.get("TI", np.nan))
    target_creation_topic = safe_float(target.get("global_topic_id_at_TI", np.nan))
    target_final_topic = safe_float(target.get("final_global_topic_id", np.nan))

    target_rows.to_csv(outdir / "00_target_article.csv", index=False)

    print("\nTarget article:")
    print(dataframe_preview(
        target_rows,
        ["work_id", "title", "taxonomy_case", "TA", "TT", "TI", "global_topic_id_at_TI", "final_global_topic_id", "doi"],
        n=5
    ))

    print("\nTarget topic ids:")
    print("global_topic_id_at_TI:", target_creation_topic)
    print("final_global_topic_id:", target_final_topic)

    # ------------------------------------------------------------------
    # Articles integrated at topic creation
    # ------------------------------------------------------------------
    creation_df = df[
        (df["global_topic_id_at_TI"] == target_creation_topic)
        & (df["TI"] == target_TT)
    ].copy()

    creation_df["_case_order"] = creation_df["taxonomy_case"].map(CASE_ORDER).fillna(99)
    creation_df = creation_df.sort_values(["_case_order", "TA", "work_id"]).drop(columns=["_case_order"])

    creation_df.to_csv(outdir / "01_articles_integrated_at_topic_creation.csv", index=False)

    creation_case_counts = (
        creation_df["taxonomy_case"]
        .value_counts()
        .rename_axis("taxonomy_case")
        .reset_index(name="n_articles")
    )
    creation_case_counts.to_csv(outdir / "02_creation_case_counts.csv", index=False)

    # ------------------------------------------------------------------
    # Same final topic evolution
    # ------------------------------------------------------------------
    same_final_df = df[df["final_global_topic_id"] == target_final_topic].copy()
    same_final_df = same_final_df.sort_values(["TA", "TI", "work_id"])

    same_final_df.to_csv(outdir / "03_same_final_topic_all_articles.csv", index=False)

    after_creation_by_integration = same_final_df[same_final_df["TI"] > target_TT].copy()
    after_creation_by_integration.to_csv(
        outdir / "04_articles_integrated_after_topic_creation.csv",
        index=False,
    )

    after_creation_by_appearance = same_final_df[same_final_df["TA"] > target_TT].copy()
    after_creation_by_appearance.to_csv(
        outdir / "05_articles_appearing_after_topic_creation.csv",
        index=False,
    )

    evolution_by_TA = (
        same_final_df
        .groupby("TA")
        .agg(
            n_articles=("work_id", "count"),
            n_TOAfirst=("taxonomy_case", lambda s: (s == "TOAfirst").sum()),
            n_TOAlate=("taxonomy_case", lambda s: (s == "TOAlate").sum()),
            n_TODlate=("taxonomy_case", lambda s: (s == "TODlate").sum()),
            n_Tfirst=("taxonomy_case", lambda s: (s == "Tfirst").sum()),
            n_Tlate=("taxonomy_case", lambda s: (s == "Tlate").sum()),
        )
        .reset_index()
        .sort_values("TA")
    )
    evolution_by_TA.to_csv(outdir / "06_topic_evolution_by_appearance_year.csv", index=False)

    evolution_by_TI = (
        same_final_df
        .dropna(subset=["TI"])
        .groupby("TI")
        .agg(
            n_integrated_articles=("work_id", "count"),
            n_TOAfirst=("taxonomy_case", lambda s: (s == "TOAfirst").sum()),
            n_TOAlate=("taxonomy_case", lambda s: (s == "TOAlate").sum()),
            n_TODlate=("taxonomy_case", lambda s: (s == "TODlate").sum()),
            n_Tfirst=("taxonomy_case", lambda s: (s == "Tfirst").sum()),
            n_Tlate=("taxonomy_case", lambda s: (s == "Tlate").sum()),
        )
        .reset_index()
        .sort_values("TI")
    )
    evolution_by_TI.to_csv(outdir / "07_topic_evolution_by_integration_year.csv", index=False)

    # Readable CSVs
    for name, sub in [
        ("08_readable_articles_at_creation.csv", creation_df),
        ("09_readable_articles_integrated_after_creation.csv", after_creation_by_integration),
        ("10_readable_same_final_topic_articles.csv", same_final_df),
    ]:
        tmp = sub.copy()
        if "title" in tmp.columns:
            tmp["short_title"] = tmp["title"].map(clean_text)
        readable_cols = [
            "work_id",
            "short_title",
            "title",
            "taxonomy_case",
            "TA",
            "TT",
            "TI",
            "integration_delay_years",
            "doi",
            "global_topic_id_at_TI",
            "final_global_topic_id",
        ]
        tmp[[c for c in readable_cols if c in tmp.columns]].to_csv(outdir / name, index=False)

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    if not creation_case_counts.empty:
        plt.figure(figsize=(8, 4.5))
        plt.bar(creation_case_counts["taxonomy_case"], creation_case_counts["n_articles"])
        plt.title("Taxonomy cases in the topic at creation")
        plt.xlabel("Taxonomy case")
        plt.ylabel("Number of articles")
        plt.grid(axis="y", linestyle="--", alpha=0.3)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(outdir / "fig_01_creation_case_counts.png", dpi=220)
        plt.savefig(outdir / "fig_01_creation_case_counts.pdf")
        plt.close()

    if not evolution_by_TA.empty:
        save_bar_plot(
            evolution_by_TA,
            x_col="TA",
            y_col="n_articles",
            title="Evolution of the same final topic by article appearance year",
            xlabel="Article appearance year",
            ylabel="Number of articles",
            out_png=outdir / "fig_02_topic_evolution_by_appearance_year.png",
            out_pdf=outdir / "fig_02_topic_evolution_by_appearance_year.pdf",
            vertical_line=target_TT,
        )

    if not evolution_by_TI.empty:
        save_bar_plot(
            evolution_by_TI,
            x_col="TI",
            y_col="n_integrated_articles",
            title="Evolution of the same final topic by integration year",
            xlabel="Integration year",
            ylabel="Number of integrated articles",
            out_png=outdir / "fig_03_topic_evolution_by_integration_year.png",
            out_pdf=outdir / "fig_03_topic_evolution_by_integration_year.pdf",
            vertical_line=target_TT,
        )

    # ------------------------------------------------------------------
    # Markdown report
    # ------------------------------------------------------------------
    anticipation = np.nan
    if pd.notna(target_TT) and pd.notna(target_TA):
        anticipation = target_TT - target_TA

    md = []
    md.append(f"# Case study: {args.work_id}\n")
    md.append(f"**Title:** {clean_text(target_title, width=200)}\n")
    md.append(f"**Dataset:** {TOPIC_LABELS.get(topic_slug, topic_slug)}\n")
    md.append(f"**Representative run:** `{model_slug}` / `{setting}`\n")
    md.append(f"**Taxonomy case:** `{target_case}`\n")
    md.append(f"**TA:** {target_TA}\n")
    md.append(f"**TT:** {target_TT}\n")
    md.append(f"**TI:** {target_TI}\n")
    md.append(f"**Anticipation:** {anticipation} years\n")
    md.append(f"**Topic at integration:** {target_creation_topic}\n")
    md.append(f"**Final topic id:** {target_final_topic}\n")

    if candidate_row:
        md.append("\n## High-agreement information\n")
        for col in [
            "best_toa_votes",
            "best_toafirst_votes",
            "best_toalate_votes",
            "n_high_agreement_settings",
            "example_setting",
            "example_ref_model",
        ]:
            if col in candidate_row:
                md.append(f"- **{col}:** {candidate_row[col]}")

    md.append("\n## Articles integrated at topic creation\n")
    md.append(f"Number of articles integrated at topic creation: **{len(creation_df)}**\n")
    md.append("\nCase counts at creation:\n")
    md.append("```text")
    md.append(creation_case_counts.to_string(index=False))
    md.append("```")

    md.append("\nSelected articles at creation:\n")
    for _, r in creation_df.head(args.max_report_articles).iterrows():
        marker = "TARGET" if str(r.get("work_id")) == args.work_id else ""
        md.append(
            f"- **{r.get('work_id')}** {marker} — {clean_text(r.get('title'))} "
            f"| case={r.get('taxonomy_case')} | TA={r.get('TA')} | TI={r.get('TI')} | DOI={r.get('doi', '')}"
        )

    md.append("\n## Articles integrated after topic creation\n")
    md.append(f"Number of articles integrated after creation: **{len(after_creation_by_integration)}**\n")
    for _, r in after_creation_by_integration.head(args.max_report_articles).iterrows():
        md.append(
            f"- **{r.get('work_id')}** — {clean_text(r.get('title'))} "
            f"| case={r.get('taxonomy_case')} | TA={r.get('TA')} | TT={r.get('TT')} | TI={r.get('TI')} | DOI={r.get('doi', '')}"
        )

    md.append("\n## Evolution of the same final topic\n")
    md.append(f"Number of articles in same final topic: **{len(same_final_df)}**\n")

    md.append("\nEvolution by article appearance year:\n")
    md.append("```text")
    md.append(evolution_by_TA.to_string(index=False))
    md.append("```")

    md.append("\nEvolution by integration year:\n")
    md.append("```text")
    md.append(evolution_by_TI.to_string(index=False))
    md.append("```")

    md.append("\nSelected articles in same final topic:\n")
    for _, r in same_final_df.head(args.max_report_articles).iterrows():
        marker = "TARGET" if str(r.get("work_id")) == args.work_id else ""
        md.append(
            f"- **{r.get('work_id')}** {marker} — {clean_text(r.get('title'))} "
            f"| case={r.get('taxonomy_case')} | TA={r.get('TA')} | TT={r.get('TT')} | TI={r.get('TI')} | DOI={r.get('doi', '')}"
        )

    md.append("\n## Generated files\n")
    for f in sorted(outdir.iterdir()):
        md.append(f"- `{f.name}`")

    report_path = outdir / "00_case_study_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    print("\nGenerated files in:")
    print(outdir)

    print("\nMain report:")
    print(report_path)

    print("\nPreview:")
    print(report_path.read_text(encoding="utf-8")[:5000])

    print("\nDone.")


if __name__ == "__main__":
    main()
