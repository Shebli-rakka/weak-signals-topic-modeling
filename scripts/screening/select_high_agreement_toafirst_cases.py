from pathlib import Path
from collections import Counter, defaultdict
import math
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

BASE = Path(".")
REPORTS_DIR = BASE / "outputs/reports"
RUNS_DIR = BASE / "outputs/runs"

SUMMARY_FILE = REPORTS_DIR / "topic_modeling_all_runs_summary.csv"
BEST_AGREEMENT_FILE = REPORTS_DIR / "inter_model_agreement_best_settings_by_topic.csv"

OUT_CSV = REPORTS_DIR / "high_agreement_TOAfirst_candidates.csv"
OUT_MD = REPORTS_DIR / "high_agreement_TOAfirst_qualitative_pack.md"

MIN_AGREE_FRACTION = 0.67   # with 9 models, this means at least 7 if using ceil
TOP_PER_TOPIC = 12

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

TEXT_COLUMNS_PRIORITY = [
    "concat_text",
    "text",
    "abstract",
    "description",
    "full_text",
    "body",
]

META_COLUMNS_PRIORITY = [
    "work_id",
    "article_id",
    "id",
    "title",
    "date",
    "year",
    "doi",
    "topic_score",
    "topic_distance",
    "word_count",
    "language_filter_value",
    "matched_topic_name",
    "topic_id",
] + TEXT_COLUMNS_PRIORITY


def available_columns(path):
    return pq.ParquetFile(path).schema_arrow.names


def read_parquet_existing(path, wanted):
    cols = available_columns(path)
    use = [c for c in wanted if c in cols]
    return pd.read_parquet(path, columns=use)


def normalize_work_id(df):
    if "work_id" in df.columns:
        df["work_id"] = df["work_id"].astype(str)
        return df

    for c in ["article_id", "id"]:
        if c in df.columns:
            df = df.rename(columns={c: "work_id"})
            df["work_id"] = df["work_id"].astype(str)
            return df

    raise ValueError("No work_id/article_id/id column found.")


def first_nonempty(row, columns):
    for c in columns:
        if c in row and pd.notna(row[c]) and str(row[c]).strip():
            return str(row[c])
    return ""


def short_text(x, n=900):
    if pd.isna(x):
        return ""
    x = str(x).replace("\n", " ").replace("\r", " ")
    x = " ".join(x.split())
    if len(x) > n:
        return x[:n] + "..."
    return x


summary = pd.read_csv(SUMMARY_FILE)

if BEST_AGREEMENT_FILE.exists():
    best_settings = pd.read_csv(BEST_AGREEMENT_FILE)
else:
    raise FileNotFoundError(
        f"Missing {BEST_AGREEMENT_FILE}. Run make_inter_model_agreement_stats.py first."
    )

all_candidates = []
case_packets = []

for _, best in best_settings.iterrows():
    topic_slug = best["topic_slug"]
    topic_label = TOPIC_LABELS.get(topic_slug, topic_slug)
    umap_dim = int(best["umap_dim"])
    align = float(best["alignment_threshold"])
    mcs = int(best["hdbscan_min_cluster_size"])

    g = summary[
        (summary["topic_slug"] == topic_slug)
        & (summary["umap_dim"] == umap_dim)
        & (summary["alignment_threshold"].astype(float) == align)
        & (summary["hdbscan_min_cluster_size"].astype(int) == mcs)
    ].copy()

    if g.empty:
        print(f"[SKIP] no runs for {topic_slug}, d={umap_dim}, align={align}, mcs={mcs}")
        continue

    n_models = g["model_slug"].nunique()
    min_models = math.ceil(MIN_AGREE_FRACTION * n_models)

    print(f"\n=== {topic_label} ===")
    print(f"Setting: UMAP={umap_dim}, align={align}, mcs={mcs}")
    print(f"Models: {n_models}, threshold: >= {min_models} TOAfirst models")

    long_rows = []

    for _, row in g.iterrows():
        model = row["model_slug"]
        run_dir = Path(row["run_output_dir"])
        traj_path = run_dir / "document_trajectories.parquet"

        if not traj_path.exists():
            print(f"[SKIP] missing {traj_path}")
            continue

        wanted = [
            "work_id",
            "title",
            "date",
            "year",
            "doi",
            "taxonomy_case",
            "TA",
            "TT",
            "TI",
            "TA_index",
            "TT_index",
            "TI_index",
            "first_outlier_time",
            "integration_delay_years",
            "final_global_topic_id",
            "global_topic_id_at_TI",
        ]

        try:
            d = read_parquet_existing(traj_path, wanted)
        except Exception as e:
            print(f"[SKIP] cannot read {traj_path}: {e}")
            continue

        d = normalize_work_id(d)
        d["model_slug"] = model
        d["run_output_dir"] = str(run_dir)
        d["config_id"] = int(row["config_id"])
        long_rows.append(d)

    if not long_rows:
        continue

    long = pd.concat(long_rows, ignore_index=True)

    # Build consensus per article
    records = []

    for work_id, sub in long.groupby("work_id"):
        labels = sub["taxonomy_case"].fillna("").astype(str).tolist()
        counts = Counter(labels)

        n_toafirst = counts.get("TOAfirst", 0)
        n_toalate = counts.get("TOAlate", 0)
        n_todlate = counts.get("TODlate", 0)
        n_tfirst = counts.get("Tfirst", 0)
        n_tlate = counts.get("Tlate", 0)
        n_orecent = counts.get("Orecent", 0)
        n_oold = counts.get("Oold", 0)

        if n_toafirst < min_models:
            continue

        toafirst_sub = sub[sub["taxonomy_case"].eq("TOAfirst")].copy()
        if toafirst_sub.empty:
            continue

        # Representative model = first model that says TOAfirst
        rep = toafirst_sub.iloc[0].to_dict()

        def med(col):
            if col not in toafirst_sub.columns:
                return np.nan
            return pd.to_numeric(toafirst_sub[col], errors="coerce").median()

        TA_med = med("TA_index")
        TT_med = med("TT_index")
        TI_med = med("TI_index")

        anticipation = TT_med - TA_med if pd.notna(TT_med) and pd.notna(TA_med) else np.nan
        delay = TI_med - TA_med if pd.notna(TI_med) and pd.notna(TA_med) else np.nan

        title = first_nonempty(rep, ["title"])
        date = first_nonempty(rep, ["date"])
        year = first_nonempty(rep, ["year"])
        doi = first_nonempty(rep, ["doi"])

        records.append({
            "topic_slug": topic_slug,
            "topic_label": topic_label,
            "work_id": work_id,
            "title": title,
            "date": date,
            "year": year,
            "doi": doi,
            "umap_dim": umap_dim,
            "alignment_threshold": align,
            "hdbscan_min_cluster_size": mcs,
            "n_models": n_models,
            "min_models_threshold": min_models,
            "n_TOAfirst_models": n_toafirst,
            "share_TOAfirst_models": n_toafirst / n_models,
            "n_TOAlate_models": n_toalate,
            "n_TODlate_models": n_todlate,
            "n_Tfirst_models": n_tfirst,
            "n_Tlate_models": n_tlate,
            "n_Orecent_models": n_orecent,
            "n_Oold_models": n_oold,
            "TA_median": TA_med,
            "TT_median": TT_med,
            "TI_median": TI_med,
            "anticipation_years_median": anticipation,
            "integration_delay_years_median": delay,
            "TOAfirst_models": "; ".join(sorted(toafirst_sub["model_slug"].unique())),
            "all_label_counts": dict(counts),
            "representative_model": rep.get("model_slug", ""),
            "representative_run_dir": rep.get("run_output_dir", ""),
            "representative_config_id": rep.get("config_id", ""),
            "representative_global_topic_id_at_TI": rep.get("global_topic_id_at_TI", np.nan),
            "representative_final_global_topic_id": rep.get("final_global_topic_id", np.nan),
        })

    cand = pd.DataFrame(records)

    if cand.empty:
        print(f"No high-agreement TOAfirst candidates for {topic_label}")
        continue

    # Join original metadata/text
    input_path = Path(g["input_dataset_path"].iloc[0])

    try:
        meta_cols = available_columns(input_path)
        use_cols = [c for c in META_COLUMNS_PRIORITY if c in meta_cols]
        meta = pd.read_parquet(input_path, columns=use_cols)
        meta = normalize_work_id(meta)
        meta = meta.drop_duplicates("work_id")
    except Exception as e:
        print(f"[WARN] cannot load original metadata/text for {topic_slug}: {e}")
        meta = pd.DataFrame({"work_id": cand["work_id"].astype(str)})

    cand = cand.merge(meta, on="work_id", how="left", suffixes=("", "_original"))

    # Prefer original metadata if available
    for c in ["title", "date", "year", "doi"]:
        oc = f"{c}_original"
        if oc in cand.columns:
            cand[c] = cand[oc].combine_first(cand[c])

    # Choose best text column
    text_col = None
    for c in TEXT_COLUMNS_PRIORITY:
        if c in cand.columns:
            text_col = c
            break

    if text_col:
        cand["article_excerpt"] = cand[text_col].apply(lambda x: short_text(x, 1200))
    else:
        cand["article_excerpt"] = ""

    cand = cand.sort_values(
        ["n_TOAfirst_models", "anticipation_years_median", "share_TOAfirst_models"],
        ascending=[False, False, False]
    )

    all_candidates.append(cand)

    # Build qualitative packet: top candidates with emerged-topic evidence
    top = cand.head(TOP_PER_TOPIC).copy()

    case_packets.append(f"\n# {topic_label}\n")
    case_packets.append(
        f"Selected setting: UMAP={umap_dim}, alignment={align}, "
        f"HDBSCAN min_cluster_size={mcs}. "
        f"High agreement threshold: TOAfirst by at least {min_models}/{n_models} models.\n"
    )

    for i, (_, r) in enumerate(top.iterrows(), start=1):
        case_packets.append(f"\n## Candidate {i}: {r.get('title','')}\n")
        case_packets.append(f"- work_id: `{r['work_id']}`\n")
        case_packets.append(f"- date/year: {r.get('date','')} / {r.get('year','')}\n")
        case_packets.append(f"- DOI: {r.get('doi','')}\n")
        case_packets.append(f"- Agreement: {int(r['n_TOAfirst_models'])}/{int(r['n_models'])} models classify it as `TOAfirst`\n")
        case_packets.append(f"- Anticipation: TT - TA ≈ {r['anticipation_years_median']:.1f} years\n")
        case_packets.append(f"- Median TA / TT / TI: {r['TA_median']} / {r['TT_median']} / {r['TI_median']}\n")
        case_packets.append(f"- Representative model: `{r['representative_model']}`\n")
        case_packets.append(f"- Label counts across models: `{r['all_label_counts']}`\n")

        excerpt = r.get("article_excerpt", "")
        if isinstance(excerpt, str) and excerpt.strip():
            case_packets.append("\n**Article excerpt**\n\n")
            case_packets.append(f"> {excerpt}\n")

        # Evidence: future topic members from representative run
        rep_run = Path(str(r["representative_run_dir"]))
        traj_path = rep_run / "document_trajectories.parquet"

        try:
            cols = available_columns(traj_path)
            wanted = [
                "work_id",
                "title",
                "date",
                "year",
                "TA",
                "TA_index",
                "taxonomy_case",
                "final_global_topic_id",
                "global_topic_id_at_TI",
            ]
            use_cols = [c for c in wanted if c in cols]
            traj = pd.read_parquet(traj_path, columns=use_cols)
            traj = normalize_work_id(traj)

            gid = r["representative_global_topic_id_at_TI"]
            if pd.isna(gid):
                gid = r["representative_final_global_topic_id"]

            if pd.notna(gid) and "final_global_topic_id" in traj.columns:
                same_topic = traj[
                    pd.to_numeric(traj["final_global_topic_id"], errors="coerce").eq(float(gid))
                ].copy()

                if "TA_index" in same_topic.columns:
                    same_topic["TA_index_num"] = pd.to_numeric(same_topic["TA_index"], errors="coerce")
                    tt = float(r["TT_median"])
                    same_topic = same_topic[same_topic["TA_index_num"] >= tt]
                    same_topic = same_topic.sort_values(["TA_index_num", "date"], na_position="last")

                same_topic = same_topic.head(12)

                if len(same_topic) > 0:
                    case_packets.append("\n**Articles that later form/stabilize the same representative topic**\n\n")
                    for _, er in same_topic.iterrows():
                        case_packets.append(
                            f"- [{er.get('TA','')}] {er.get('title','')} "
                            f"({er.get('taxonomy_case','')})\n"
                        )
        except Exception as e:
            case_packets.append(f"\n[Could not load representative topic evidence: {e}]\n")

        case_packets.append("\n**Manual validation questions**\n\n")
        case_packets.append("- Does the early article mention the same concept, method, application, dataset, model, or problem that later appears in the topic?\n")
        case_packets.append("- Is the article really before topic creation, not merely a late integration artifact?\n")
        case_packets.append("- Do the later topic articles confirm that the concept became a coherent research direction?\n")
        case_packets.append("- Verdict: `true anticipatory signal` / `weak signal but ambiguous` / `false positive`.\n")


if not all_candidates:
    raise RuntimeError("No high-agreement TOAfirst candidates found. Try lowering MIN_AGREE_FRACTION.")

final = pd.concat(all_candidates, ignore_index=True)

final.to_csv(OUT_CSV, index=False)

md = []
md.append("# High-agreement TOAfirst qualitative validation pack\n\n")
md.append(
    "This file lists articles classified as `TOAfirst` by a high number of embedding models. "
    "These are candidates for manual validation of the hypothesis that some outlier articles "
    "anticipate the emergence of later topics.\n\n"
)
md.extend(case_packets)

OUT_MD.write_text("".join(md), encoding="utf-8")

print("\nDone.")
print(f"Candidates CSV: {OUT_CSV}")
print(f"Qualitative pack: {OUT_MD}")
print("\nCandidate counts by topic:")
print(final.groupby("topic_label").size().to_string())
print("\nTop candidates:")
print(
    final[
        [
            "topic_label",
            "work_id",
            "title",
            "n_TOAfirst_models",
            "n_models",
            "anticipation_years_median",
            "TA_median",
            "TT_median",
            "representative_model",
        ]
    ]
    .head(30)
    .to_string(index=False)
)
