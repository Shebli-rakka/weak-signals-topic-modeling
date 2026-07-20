from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
SUMMARY = PROJECT / "outputs/reports/topic_modeling_all_runs_summary.csv"

OUTDIR = PROJECT / "outputs/case_studies/high_agreement_TOA_candidates"
OUTDIR.mkdir(parents=True, exist_ok=True)

DIMS = [2, 5, 10, 20, 30]
ALIGNS = [0.5, 0.7]
MCS_VALUES = [5, 10]

TOA_CASES = {"TOAfirst", "TOAlate"}
MIN_TOA_VOTES = 8

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

KNOWN_EXAMPLES = {"W1983220355"}  # previous Neural Networks case study


def available_columns(parquet_path: Path):
    return set(pq.read_schema(parquet_path).names)


def read_run_labels(row):
    run_dir = Path(row["run_output_dir"])
    p = run_dir / "document_trajectories.parquet"

    if not p.exists():
        raise FileNotFoundError(p)

    cols_avail = available_columns(p)

    wanted = [
        "work_id",
        "title",
        "doi",
        "date",
        "year",
        "taxonomy_case",
        "TA",
        "TT",
        "TI",
        "global_topic_id_at_TI",
        "final_global_topic_id",
    ]

    cols = [c for c in wanted if c in cols_avail]

    df = pq.read_table(p, columns=cols).to_pandas()
    df = df.drop_duplicates(subset=["work_id"])

    return df


def pick_ref_model(row, model_slugs):
    # Prefer a model that gives TOAfirst, then TOAlate
    for target_case in ["TOAfirst", "TOAlate"]:
        for m in model_slugs:
            col = f"case__{m}"
            if col in row and row[col] == target_case:
                return m
    return model_slugs[0]


def main():
    print("=" * 100)
    print("Finding high-agreement TOA candidates")
    print("=" * 100)

    summary = pd.read_csv(SUMMARY)

    # Main 540 configs only
    summary = summary[summary["umap_dim"].isin(DIMS)].copy()
    summary = summary[summary["alignment_threshold"].isin(ALIGNS)].copy()
    summary = summary[summary["hdbscan_min_cluster_size"].isin(MCS_VALUES)].copy()

    print("Runs:", len(summary))
    print("Datasets:")
    print(summary["topic_slug"].value_counts().to_string())

    all_candidates = []

    group_cols = [
        "topic_slug",
        "umap_dim",
        "alignment_threshold",
        "hdbscan_min_cluster_size",
    ]

    for key, group in summary.groupby(group_cols):
        topic_slug, dim, align, mcs = key
        group = group.sort_values("model_slug").copy()
        model_slugs = group["model_slug"].tolist()

        print(f"\nProcessing {topic_slug} | d={dim} align={align} mcs={mcs} | models={len(model_slugs)}", flush=True)

        merged = None
        meta_cols = None

        for _, r in group.iterrows():
            model = r["model_slug"]
            df = read_run_labels(r)

            if merged is None:
                meta_cols = [c for c in ["work_id", "title", "doi", "date", "year", "TA"] if c in df.columns]
                merged = df[meta_cols].copy()

            keep = ["work_id", "taxonomy_case"]

            for c in ["TT", "TI", "global_topic_id_at_TI", "final_global_topic_id"]:
                if c in df.columns:
                    keep.append(c)

            tmp = df[keep].copy()
            rename = {"taxonomy_case": f"case__{model}"}

            for c in ["TT", "TI", "global_topic_id_at_TI", "final_global_topic_id"]:
                if c in tmp.columns:
                    rename[c] = f"{c}__{model}"

            tmp = tmp.rename(columns=rename)

            merged = merged.merge(tmp, on="work_id", how="inner")

        case_cols = [f"case__{m}" for m in model_slugs if f"case__{m}" in merged.columns]
        n_models = len(case_cols)

        if n_models < 2:
            print("Skipping: not enough models")
            continue

        cases = merged[case_cols]

        merged["n_models"] = n_models
        merged["toa_votes"] = cases.isin(TOA_CASES).sum(axis=1)
        merged["toafirst_votes"] = (cases == "TOAfirst").sum(axis=1)
        merged["toalate_votes"] = (cases == "TOAlate").sum(axis=1)
        merged["agreement_ratio"] = merged["toa_votes"] / n_models

        # Keep high-agreement TOA candidates
        cand = merged[merged["toa_votes"] >= MIN_TOA_VOTES].copy()

        if cand.empty:
            print("No high-agreement TOA candidates for this setting")
            continue

        cand["topic_slug"] = topic_slug
        cand["topic_label"] = TOPIC_LABELS.get(topic_slug, topic_slug)
        cand["umap_dim"] = int(dim)
        cand["alignment_threshold"] = float(align)
        cand["hdbscan_min_cluster_size"] = int(mcs)
        cand["setting"] = f"d{int(dim)}_align{str(align).replace('.', 'p')}_mcs{int(mcs)}"

        # Choose reference model for TT/TI/final topic
        ref_models = []
        ref_cases = []
        ref_TT = []
        ref_TI = []
        ref_global_topic_id_at_TI = []
        ref_final_global_topic_id = []

        for _, row in cand.iterrows():
            ref = pick_ref_model(row, model_slugs)
            ref_models.append(ref)
            ref_cases.append(row.get(f"case__{ref}", np.nan))
            ref_TT.append(row.get(f"TT__{ref}", np.nan))
            ref_TI.append(row.get(f"TI__{ref}", np.nan))
            ref_global_topic_id_at_TI.append(row.get(f"global_topic_id_at_TI__{ref}", np.nan))
            ref_final_global_topic_id.append(row.get(f"final_global_topic_id__{ref}", np.nan))

        cand["ref_model"] = ref_models
        cand["ref_case"] = ref_cases
        cand["ref_TT"] = ref_TT
        cand["ref_TI"] = ref_TI
        cand["ref_global_topic_id_at_TI"] = ref_global_topic_id_at_TI
        cand["ref_final_global_topic_id"] = ref_final_global_topic_id

        # Robust numeric conversion for temporal fields.
        # Some parquet files store TA as a string, so direct subtraction can fail.
        if "TA" in cand.columns:
            ta_num = pd.to_numeric(cand["TA"], errors="coerce")
        else:
            ta_num = pd.Series(np.nan, index=cand.index)

        # Fallback: if TA is not numeric, use publication year when available.
        if "year" in cand.columns:
            year_num = pd.to_numeric(cand["year"], errors="coerce")
            ta_num = ta_num.fillna(year_num)

        tt_num = pd.to_numeric(cand["ref_TT"], errors="coerce")
        ti_num = pd.to_numeric(cand["ref_TI"], errors="coerce")

        cand["example_TA_numeric"] = ta_num
        cand["example_TT_numeric"] = tt_num
        cand["example_TI_numeric"] = ti_num
        cand["anticipation_years_ref"] = tt_num - ta_num

        all_candidates.append(cand)

        print(f"Candidates found: {len(cand)}", flush=True)

    if not all_candidates:
        raise SystemExit("No high-agreement candidates found.")

    all_cand = pd.concat(all_candidates, ignore_index=True)

    # Remove previous known example from the main ranking, but keep full file
    all_cand["is_known_example"] = all_cand["work_id"].isin(KNOWN_EXAMPLES)

    # Save full candidate table
    full_path = OUTDIR / "all_high_agreement_TOA_candidates_by_setting.csv"
    all_cand.to_csv(full_path, index=False)
    print("\nWrote:", full_path)

    # Stable summary by article
    agg = (
        all_cand
        .groupby(["topic_slug", "topic_label", "work_id"], as_index=False)
        .agg(
            title=("title", "first"),
            doi=("doi", "first"),
            date=("date", "first"),
            year=("year", "first"),
            best_toa_votes=("toa_votes", "max"),
            best_toafirst_votes=("toafirst_votes", "max"),
            best_toalate_votes=("toalate_votes", "max"),
            max_agreement_ratio=("agreement_ratio", "max"),
            n_high_agreement_settings=("setting", "nunique"),
            example_setting=("setting", "first"),
            example_ref_model=("ref_model", "first"),
            example_ref_case=("ref_case", "first"),
            example_TA=("TA", "first"),
            example_TT=("ref_TT", "first"),
            example_TI=("ref_TI", "first"),
            example_anticipation_years=("anticipation_years_ref", "first"),
            example_global_topic_id_at_TI=("ref_global_topic_id_at_TI", "first"),
            example_final_global_topic_id=("ref_final_global_topic_id", "first"),
            is_known_example=("is_known_example", "max"),
        )
    )

    # Prefer new examples, TOAfirst, high votes, repeated across many settings, longer anticipation
    agg = agg.sort_values(
        [
            "is_known_example",
            "best_toafirst_votes",
            "best_toa_votes",
            "n_high_agreement_settings",
            "example_anticipation_years",
        ],
        ascending=[True, False, False, False, False],
    )

    stable_path = OUTDIR / "stable_high_agreement_TOA_candidates_by_article.csv"
    agg.to_csv(stable_path, index=False)
    print("Wrote:", stable_path)

    # Top candidates per dataset
    top_rows = []
    for topic, sub in agg[~agg["is_known_example"]].groupby("topic_slug"):
        top_rows.append(sub.head(20))

    top = pd.concat(top_rows, ignore_index=True)
    top_path = OUTDIR / "top20_high_agreement_TOA_candidates_per_dataset.csv"
    top.to_csv(top_path, index=False)
    print("Wrote:", top_path)

    # Markdown report
    md = []
    md.append("# High-agreement TOA candidates\n")
    md.append("Selection: articles with at least 8/9 embedding models assigning TOAfirst or TOAlate under at least one parameter setting.\n")
    md.append("The previous known example W1983220355 is excluded from the top list but remains in the full CSV.\n")

    for topic in ["T10211_drug_discovery", "T11273_gnn", "T10320_neural_networks"]:
        sub = top[top["topic_slug"] == topic].head(10)
        if sub.empty:
            continue

        md.append(f"\n## {TOPIC_LABELS.get(topic, topic)}\n")

        for _, r in sub.iterrows():
            title = str(r.get("title", "")).replace("\n", " ")
            md.append(
                f"- **{r['work_id']}** — {title}\n"
                f"  - Agreement: TOA {int(r['best_toa_votes'])}/9, TOAfirst {int(r['best_toafirst_votes'])}/9, TOAlate {int(r['best_toalate_votes'])}/9\n"
                f"  - High-agreement settings: {int(r['n_high_agreement_settings'])}\n"
                f"  - Example: {r['example_ref_case']} | setting `{r['example_setting']}` | model `{r['example_ref_model']}`\n"
                f"  - TA={r['example_TA']}, TT={r['example_TT']}, TI={r['example_TI']}, anticipation≈{r['example_anticipation_years']} years\n"
                f"  - DOI: {r.get('doi', '')}\n"
            )

    md_path = OUTDIR / "top_high_agreement_TOA_candidates.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print("Wrote:", md_path)

    print("\n" + "=" * 100)
    print("TOP CANDIDATES")
    print("=" * 100)
    print(md_path.read_text(encoding="utf-8"))

    print("\nDone.")


if __name__ == "__main__":
    main()
