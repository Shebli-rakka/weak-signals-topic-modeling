from pathlib import Path
import argparse
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")

CANDIDATES_CSV = PROJECT / "outputs/case_studies/high_agreement_TOA_candidates/stable_high_agreement_TOA_candidates_by_article.csv"

OUTDIR = PROJECT / "outputs/case_studies/weak_signal_screening_all_datasets"
DETAIL_DIR = OUTDIR / "candidate_details"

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

STOPWORDS = {
    "the", "and", "for", "with", "using", "based", "from", "into", "between", "among",
    "study", "studies", "analysis", "method", "methods", "approach", "system",
    "systems", "model", "models", "new", "novel", "efficient", "improved",
    "towards", "toward", "application", "applications", "problem", "problems",
    "data", "algorithm", "algorithms", "learning", "network", "networks",
    "a", "an", "of", "in", "on", "to", "by", "as", "is", "are", "at",
    "part", "ii", "iii", "i",
}

ARTIFACT_RULES = [
    {
        "name": "ccdc_database_artifact",
        "patterns": [
            "ccdc",
            "experimental crystal structure determination",
            "10.5517",
        ],
    },
    {
        "name": "iupac_glossary_or_terminology_artifact",
        "patterns": [
            "glossary",
            "iupac",
            "10.1515/iupac",
            "recommendations",
        ],
    },
    {
        "name": "generic_editorial_or_letter",
        "patterns": [
            "letter to the editor",
            "editorial",
            "book review",
            "proceedings",
        ],
    },
    {
        "name": "possible_process_engineering_not_drug_discovery",
        "patterns": [
            "distillation",
            "heat exchanger",
            "heat-exchanger",
            "reactor",
            "tank reactors",
            "bunch crossing",
        ],
    },
]


def parse_args():
    p = argparse.ArgumentParser(
        description="Screen high-agreement TOA candidates and produce structured case-study files."
    )
    p.add_argument("--top-per-dataset", type=int, default=80,
                   help="Number of raw high-agreement candidates to analyze per dataset before ranking.")
    p.add_argument("--min-toa-votes", type=int, default=8)
    p.add_argument("--min-settings", type=int, default=1)
    p.add_argument("--max-creation-titles", type=int, default=30)
    p.add_argument("--max-after-titles", type=int, default=45)
    p.add_argument("--max-final-report-per-dataset", type=int, default=20)
    p.add_argument("--include-known", action="store_true",
                   help="Include known previous examples if they are in the candidate file.")
    return p.parse_args()


def clean_html(x):
    if pd.isna(x):
        return ""
    x = str(x)
    x = re.sub(r"<[^>]+>", "", x)
    x = x.replace("\n", " ").replace("\r", " ")
    x = re.sub(r"\s+", " ", x).strip()
    return x


def short(x, n=130):
    x = clean_html(x)
    if len(x) <= n:
        return x
    return x[: n - 3].rstrip() + "..."


def safe_num(x):
    try:
        if pd.isna(x):
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def tokenize_title(x):
    x = clean_html(x).lower()
    x = re.sub(r"[^a-z0-9]+", " ", x)
    toks = []
    for t in x.split():
        if len(t) < 3:
            continue
        if t in STOPWORDS:
            continue
        if t.isdigit():
            continue
        toks.append(t)
    return toks


def dominant_keywords(titles, top_k=12):
    counter = Counter()
    for title in titles:
        counter.update(tokenize_title(title))
    return counter.most_common(top_k)


def keyword_coverage(titles, keywords):
    if not titles or not keywords:
        return 0.0
    kw = {k for k, _ in keywords[:8]}
    if not kw:
        return 0.0
    ok = 0
    for title in titles:
        toks = set(tokenize_title(title))
        if toks & kw:
            ok += 1
    return ok / len(titles)


def normalized_title_key(title):
    x = clean_html(title).lower()
    x = re.sub(r"\d+", "NUM", x)
    x = re.sub(r"[^a-zA-Z]+", " ", x)
    x = re.sub(r"\s+", " ", x).strip()
    return x[:90]


def repeated_title_ratio(titles):
    if not titles:
        return 0.0
    keys = [normalized_title_key(t) for t in titles if clean_html(t)]
    if not keys:
        return 0.0
    c = Counter(keys)
    return c.most_common(1)[0][1] / len(keys)


def detect_artifacts(all_text, topic_slug):
    text = clean_html(all_text).lower()
    flags = []

    for rule in ARTIFACT_RULES:
        matched = [pat for pat in rule["patterns"] if pat.lower() in text]
        if matched:
            if rule["name"] == "possible_process_engineering_not_drug_discovery":
                if topic_slug == "T10211_drug_discovery":
                    flags.append(rule["name"])
            else:
                flags.append(rule["name"])

    return sorted(set(flags))


def read_trajectory(run_dir: Path):
    p = run_dir / "document_trajectories.parquet"
    if not p.exists():
        raise FileNotFoundError(p)

    available = pq.read_schema(p).names
    wanted = [
        "work_id",
        "doi",
        "title",
        "year",
        "date",
        "taxonomy_case",
        "TA",
        "TT",
        "TI",
        "integration_delay_years",
        "global_topic_id_at_TI",
        "final_global_topic_id",
        "topic_score",
        "topic_distance",
    ]
    cols = [c for c in wanted if c in available]
    df = pq.read_table(p, columns=cols).to_pandas()

    for c in [
        "year", "TA", "TT", "TI", "integration_delay_years",
        "global_topic_id_at_TI", "final_global_topic_id",
        "topic_score", "topic_distance",
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    if "title" in df.columns:
        df["title_clean"] = df["title"].map(clean_html)
    else:
        df["title_clean"] = ""

    if "doi" in df.columns:
        df["doi_clean"] = df["doi"].map(clean_html)
    else:
        df["doi_clean"] = ""

    return df


_TRAJ_CACHE = {}


def get_trajectory(topic_slug, model_slug, setting):
    key = (topic_slug, model_slug, setting)
    if key in _TRAJ_CACHE:
        return _TRAJ_CACHE[key]

    run_dir = PROJECT / "outputs/runs" / topic_slug / model_slug / setting
    df = read_trajectory(run_dir)
    _TRAJ_CACHE[key] = df
    return df


def case_counts(df):
    if df.empty or "taxonomy_case" not in df.columns:
        return {}
    return df["taxonomy_case"].value_counts().to_dict()


def build_case_analysis(candidate_row):
    work_id = str(candidate_row["work_id"])
    topic_slug = str(candidate_row["topic_slug"])
    model_slug = str(candidate_row["example_ref_model"])
    setting = str(candidate_row["example_setting"])

    df = get_trajectory(topic_slug, model_slug, setting)

    target_df = df[df["work_id"].astype(str) == work_id].copy()
    if target_df.empty:
        return None

    target = target_df.iloc[0]

    target_TA = safe_num(target.get("TA", np.nan))
    target_TT = safe_num(target.get("TT", np.nan))
    target_TI = safe_num(target.get("TI", np.nan))
    target_creation_topic = safe_num(target.get("global_topic_id_at_TI", np.nan))
    target_final_topic = safe_num(target.get("final_global_topic_id", np.nan))

    # Articles integrated at the moment of topic creation
    creation_df = df[
        (df["global_topic_id_at_TI"] == target_creation_topic)
        & (df["TI"] == target_TT)
    ].copy()

    if not creation_df.empty:
        creation_df["_case_order"] = creation_df["taxonomy_case"].map(CASE_ORDER).fillna(99)
        creation_df = creation_df.sort_values(["_case_order", "TA", "work_id"]).drop(columns=["_case_order"])

    # Same final topic evolution
    if pd.notna(target_final_topic):
        final_df = df[df["final_global_topic_id"] == target_final_topic].copy()
    else:
        final_df = df.iloc[0:0].copy()

    if not final_df.empty:
        final_df = final_df.sort_values(["TA", "TI", "work_id"])

    after_df = final_df[final_df["TI"] > target_TT].copy() if not final_df.empty else final_df.copy()

    after_appearance_df = final_df[final_df["TA"] > target_TT].copy() if not final_df.empty else final_df.copy()

    evolution_by_TA = pd.DataFrame()
    evolution_by_TI = pd.DataFrame()

    if not final_df.empty:
        evolution_by_TA = (
            final_df.groupby("TA")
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

        evolution_by_TI = (
            final_df.dropna(subset=["TI"])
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

    creation_titles = creation_df["title_clean"].tolist() if "title_clean" in creation_df.columns else []
    after_titles = after_df["title_clean"].tolist() if "title_clean" in after_df.columns else []
    all_titles = creation_titles + after_titles

    creation_keywords = dominant_keywords(creation_titles, 12)
    after_keywords = dominant_keywords(after_titles, 12)
    combined_keywords = dominant_keywords(all_titles, 15)

    creation_cov = keyword_coverage(creation_titles, combined_keywords)
    after_cov = keyword_coverage(after_titles, combined_keywords)
    rep_ratio = repeated_title_ratio(all_titles)

    all_text = " ".join(all_titles) + " " + " ".join(
        creation_df.get("doi_clean", pd.Series(dtype=str)).astype(str).tolist()
    ) + " " + " ".join(
        after_df.get("doi_clean", pd.Series(dtype=str)).astype(str).tolist()
    )

    artifact_flags = detect_artifacts(all_text, topic_slug)

    n_creation = len(creation_df)
    n_after = len(after_df)
    n_final = len(final_df)
    n_years_after = int(after_df["TI"].nunique()) if not after_df.empty and "TI" in after_df.columns else 0

    creation_case_counts = case_counts(creation_df)
    after_case_counts = case_counts(after_df)

    best_toa_votes = int(candidate_row.get("best_toa_votes", 0))
    best_toafirst_votes = int(candidate_row.get("best_toafirst_votes", 0))
    best_toalate_votes = int(candidate_row.get("best_toalate_votes", 0))
    n_settings = int(candidate_row.get("n_high_agreement_settings", 0))
    anticipation = safe_num(candidate_row.get("example_anticipation_years", np.nan))

    # Quality score: designed for quick screening, not as a final scientific truth.
    score = 0.0

    score += min(best_toa_votes, 9) * 3.0
    score += min(best_toafirst_votes, 9) * 1.5
    score += min(n_settings, 20) * 1.2

    if pd.notna(anticipation):
        score += min(max(anticipation, 0), 10) * 1.0

    if pd.notna(target_final_topic):
        score += 15.0
    else:
        score -= 30.0

    if n_after >= 5:
        score += 10.0
    if n_after >= 15:
        score += 10.0
    if n_after >= 40:
        score += 5.0

    if n_years_after >= 3:
        score += 8.0
    if n_years_after >= 8:
        score += 5.0

    if creation_cov >= 0.65:
        score += 6.0
    if after_cov >= 0.65:
        score += 8.0

    if rep_ratio >= 0.55:
        score -= 25.0

    if artifact_flags:
        score -= 30.0

    if n_after == 0:
        score -= 35.0

    # Class label
    if artifact_flags:
        status = "artifact_or_low_scientific_value"
    elif pd.isna(target_final_topic) or n_after == 0:
        status = "weak_or_no_retrospective_confirmation"
    elif n_after < 5:
        status = "small_topic_needs_manual_check"
    elif score >= 75:
        status = "strong_candidate"
    elif score >= 55:
        status = "medium_candidate"
    else:
        status = "needs_manual_check"

    creation_preview = creation_df[
        [c for c in ["work_id", "title_clean", "taxonomy_case", "TA", "TT", "TI", "doi_clean"] if c in creation_df.columns]
    ].head(200).copy()

    after_preview = after_df[
        [c for c in ["work_id", "title_clean", "taxonomy_case", "TA", "TT", "TI", "doi_clean"] if c in after_df.columns]
    ].head(500).copy()

    result = {
        "work_id": work_id,
        "topic_slug": topic_slug,
        "topic_label": TOPIC_LABELS.get(topic_slug, topic_slug),
        "model_slug": model_slug,
        "setting": setting,
        "title": clean_html(target.get("title", "")),
        "doi": clean_html(target.get("doi", "")),
        "taxonomy_case": clean_html(target.get("taxonomy_case", "")),
        "TA": target_TA,
        "TT": target_TT,
        "TI": target_TI,
        "anticipation_years": anticipation,
        "global_topic_id_at_TI": target_creation_topic,
        "final_global_topic_id": target_final_topic,
        "best_toa_votes": best_toa_votes,
        "best_toafirst_votes": best_toafirst_votes,
        "best_toalate_votes": best_toalate_votes,
        "n_high_agreement_settings": n_settings,
        "n_articles_at_creation": n_creation,
        "n_articles_after_creation": n_after,
        "n_articles_same_final_topic": n_final,
        "n_integration_years_after_creation": n_years_after,
        "creation_case_counts": creation_case_counts,
        "after_case_counts": after_case_counts,
        "creation_keywords": creation_keywords,
        "after_keywords": after_keywords,
        "combined_keywords": combined_keywords,
        "creation_keyword_coverage": round(float(creation_cov), 3),
        "after_keyword_coverage": round(float(after_cov), 3),
        "repeated_title_ratio": round(float(rep_ratio), 3),
        "artifact_flags": artifact_flags,
        "quality_score": round(float(score), 2),
        "status": status,
        "creation_articles": creation_preview.to_dict(orient="records"),
        "after_creation_articles": after_preview.to_dict(orient="records"),
        "evolution_by_TA": evolution_by_TA.to_dict(orient="records") if not evolution_by_TA.empty else [],
        "evolution_by_TI": evolution_by_TI.to_dict(orient="records") if not evolution_by_TI.empty else [],
    }

    return result


def write_candidate_detail(result, rank):
    work_id = result["work_id"]
    topic_slug = result["topic_slug"]
    safe_title = re.sub(r"[^A-Za-z0-9]+", "_", result["title"])[:50].strip("_")
    base = DETAIL_DIR / f"{rank:03d}_{topic_slug}_{work_id}_{safe_title}"
    base.mkdir(parents=True, exist_ok=True)

    # JSON detail
    with open(base / "case_study_detail.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)

    # CSVs
    pd.DataFrame(result["creation_articles"]).to_csv(base / "articles_at_topic_creation.csv", index=False)
    pd.DataFrame(result["after_creation_articles"]).to_csv(base / "articles_integrated_after_creation.csv", index=False)
    pd.DataFrame(result["evolution_by_TA"]).to_csv(base / "evolution_by_appearance_year.csv", index=False)
    pd.DataFrame(result["evolution_by_TI"]).to_csv(base / "evolution_by_integration_year.csv", index=False)

    # Markdown detail
    md = []
    md.append(f"# {result['work_id']} — {result['title']}\n")
    md.append(f"- Dataset: **{result['topic_label']}**")
    md.append(f"- Status: **{result['status']}**")
    md.append(f"- Quality score: **{result['quality_score']}**")
    md.append(f"- Case: `{result['taxonomy_case']}`")
    md.append(f"- Agreement: TOA {result['best_toa_votes']}/9, TOAfirst {result['best_toafirst_votes']}/9, TOAlate {result['best_toalate_votes']}/9")
    md.append(f"- High-agreement settings: {result['n_high_agreement_settings']}")
    md.append(f"- TA={result['TA']}, TT={result['TT']}, TI={result['TI']}, anticipation={result['anticipation_years']} years")
    md.append(f"- Topic at creation: {result['global_topic_id_at_TI']}")
    md.append(f"- Final topic: {result['final_global_topic_id']}")
    md.append(f"- Articles at creation: {result['n_articles_at_creation']}")
    md.append(f"- Articles integrated after creation: {result['n_articles_after_creation']}")
    md.append(f"- Same final topic articles: {result['n_articles_same_final_topic']}")
    md.append(f"- Artifact flags: {', '.join(result['artifact_flags']) if result['artifact_flags'] else 'none'}")
    md.append(f"- Combined keywords: {', '.join([k for k, _ in result['combined_keywords'][:12]])}")

    md.append("\n## Articles at topic creation\n")
    for a in result["creation_articles"][:80]:
        marker = "TARGET" if a.get("work_id") == result["work_id"] else ""
        md.append(
            f"- **{a.get('work_id')}** {marker} — {short(a.get('title_clean', ''), 160)} "
            f"| case={a.get('taxonomy_case')} | TA={a.get('TA')} | TI={a.get('TI')} | DOI={a.get('doi_clean', '')}"
        )

    md.append("\n## Articles integrated after creation\n")
    for a in result["after_creation_articles"][:120]:
        md.append(
            f"- **{a.get('work_id')}** — {short(a.get('title_clean', ''), 160)} "
            f"| case={a.get('taxonomy_case')} | TA={a.get('TA')} | TT={a.get('TT')} | TI={a.get('TI')} | DOI={a.get('doi_clean', '')}"
        )

    md.append("\n## Evolution by integration year\n")
    if result["evolution_by_TI"]:
        md.append("```text")
        md.append(pd.DataFrame(result["evolution_by_TI"]).to_string(index=False))
        md.append("```")
    else:
        md.append("_No final-topic evolution._")

    (base / "case_study_detail.md").write_text("\n".join(md), encoding="utf-8")

    return base


def format_article_line(a):
    return (
        f"- **{a.get('work_id')}** — {short(a.get('title_clean', ''), 150)} "
        f"| case={a.get('taxonomy_case')} | TA={a.get('TA')} | TI={a.get('TI')}"
    )


def main():
    args = parse_args()

    OUTDIR.mkdir(parents=True, exist_ok=True)
    DETAIL_DIR.mkdir(parents=True, exist_ok=True)

    if not CANDIDATES_CSV.exists():
        raise FileNotFoundError(f"Missing candidate file: {CANDIDATES_CSV}")

    cand = pd.read_csv(CANDIDATES_CSV)

    required = [
        "work_id",
        "topic_slug",
        "title",
        "best_toa_votes",
        "best_toafirst_votes",
        "n_high_agreement_settings",
        "example_ref_model",
        "example_setting",
    ]
    missing = [c for c in required if c not in cand.columns]
    if missing:
        raise SystemExit(f"Candidate CSV missing columns: {missing}")

    cand = cand[cand["best_toa_votes"] >= args.min_toa_votes].copy()
    cand = cand[cand["n_high_agreement_settings"] >= args.min_settings].copy()

    if not args.include_known and "is_known_example" in cand.columns:
        cand = cand[~cand["is_known_example"].astype(bool)].copy()

    sort_cols = []
    asc = []
    for col in [
        "best_toafirst_votes",
        "best_toa_votes",
        "n_high_agreement_settings",
        "example_anticipation_years",
    ]:
        if col in cand.columns:
            sort_cols.append(col)
            asc.append(False)

    cand = cand.sort_values(sort_cols, ascending=asc)

    selected = []
    for topic_slug, sub in cand.groupby("topic_slug", sort=False):
        selected.append(sub.head(args.top_per_dataset))
    selected = pd.concat(selected, ignore_index=True)

    print("=" * 100)
    print("Weak-signal screening")
    print("=" * 100)
    print("Candidate file:", CANDIDATES_CSV)
    print("Candidates after filters:", len(cand))
    print("Selected for analysis:", len(selected))
    print("Per dataset:")
    print(selected["topic_slug"].value_counts().to_string())
    print("=" * 100)

    results = []

    for i, row in selected.iterrows():
        work_id = row["work_id"]
        topic = row["topic_slug"]
        print(f"[{i+1}/{len(selected)}] {topic} | {work_id} | {short(row.get('title', ''), 80)}", flush=True)

        try:
            res = build_case_analysis(row)
            if res is not None:
                results.append(res)
        except Exception as e:
            print(f"WARNING: failed {work_id}: {e}", flush=True)

    if not results:
        raise SystemExit("No results generated.")

    results = sorted(
        results,
        key=lambda r: (
            r["status"] != "strong_candidate",
            -r["quality_score"],
            -r["best_toa_votes"],
            -r["n_articles_after_creation"],
        )
    )

    # Save detailed folders
    detail_paths = {}
    for rank, res in enumerate(results, start=1):
        detail_paths[res["work_id"]] = str(write_candidate_detail(res, rank))

    # Ranked CSV
    rows = []
    for rank, r in enumerate(results, start=1):
        rows.append({
            "rank": rank,
            "topic_label": r["topic_label"],
            "topic_slug": r["topic_slug"],
            "work_id": r["work_id"],
            "title": r["title"],
            "doi": r["doi"],
            "status": r["status"],
            "quality_score": r["quality_score"],
            "taxonomy_case": r["taxonomy_case"],
            "best_toa_votes": r["best_toa_votes"],
            "best_toafirst_votes": r["best_toafirst_votes"],
            "best_toalate_votes": r["best_toalate_votes"],
            "n_high_agreement_settings": r["n_high_agreement_settings"],
            "TA": r["TA"],
            "TT": r["TT"],
            "TI": r["TI"],
            "anticipation_years": r["anticipation_years"],
            "n_articles_at_creation": r["n_articles_at_creation"],
            "n_articles_after_creation": r["n_articles_after_creation"],
            "n_articles_same_final_topic": r["n_articles_same_final_topic"],
            "n_integration_years_after_creation": r["n_integration_years_after_creation"],
            "creation_keyword_coverage": r["creation_keyword_coverage"],
            "after_keyword_coverage": r["after_keyword_coverage"],
            "repeated_title_ratio": r["repeated_title_ratio"],
            "artifact_flags": ";".join(r["artifact_flags"]),
            "combined_keywords": ", ".join([k for k, _ in r["combined_keywords"][:12]]),
            "model_slug": r["model_slug"],
            "setting": r["setting"],
            "detail_folder": detail_paths.get(r["work_id"], ""),
        })

    ranked = pd.DataFrame(rows)
    ranked_path = OUTDIR / "weak_signal_candidates_ranked.csv"
    ranked.to_csv(ranked_path, index=False)

    # JSON compact
    compact_path = OUTDIR / "weak_signal_candidates_structured.json"
    with open(compact_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, default=str)

    # Main markdown report
    md = []
    md.append("# Probable weak-signal candidates — automatic screening\n")
    md.append("This report ranks high-agreement TOA candidates and shows the topic creation context plus later integrated articles.\n")
    md.append("Use this as a **fast inspection file**. The score is only a screening heuristic; final validation must remain manual.\n")
    md.append("\n## Status meaning\n")
    md.append("- **strong_candidate**: high agreement, final-topic trajectory, enough later integrations, no obvious artifact.")
    md.append("- **medium_candidate**: promising but needs manual confirmation.")
    md.append("- **small_topic_needs_manual_check**: coherent maybe, but limited evolution.")
    md.append("- **weak_or_no_retrospective_confirmation**: no final topic or no later integrations.")
    md.append("- **artifact_or_low_scientific_value**: likely database/glossary/editorial/process artifact.\n")

    for topic_slug in ["T10320_neural_networks", "T11273_gnn", "T10211_drug_discovery"]:
        sub = ranked[ranked["topic_slug"] == topic_slug].copy()
        if sub.empty:
            continue

        sub = sub.sort_values("quality_score", ascending=False).head(args.max_final_report_per_dataset)

        md.append(f"\n# {TOPIC_LABELS.get(topic_slug, topic_slug)}\n")

        for _, row in sub.iterrows():
            res = next(r for r in results if r["work_id"] == row["work_id"])

            md.append(f"\n## Rank {int(row['rank'])} — {res['work_id']} — {res['title']}\n")
            md.append(f"**Status:** {res['status']}  ")
            md.append(f"**Score:** {res['quality_score']}  ")
            md.append(f"**Case:** `{res['taxonomy_case']}`  ")
            md.append(f"**Agreement:** TOA {res['best_toa_votes']}/9, TOAfirst {res['best_toafirst_votes']}/9  ")
            md.append(f"**TA={res['TA']} | TT={res['TT']} | TI={res['TI']} | anticipation={res['anticipation_years']} years**  ")
            md.append(f"**At creation:** {res['n_articles_at_creation']} articles  ")
            md.append(f"**After creation:** {res['n_articles_after_creation']} articles  ")
            md.append(f"**Final topic articles:** {res['n_articles_same_final_topic']}  ")
            md.append(f"**Warnings:** {', '.join(res['artifact_flags']) if res['artifact_flags'] else 'none'}  ")
            md.append(f"**Keywords:** {', '.join([k for k, _ in res['combined_keywords'][:10]])}\n")

            md.append("### Articles at topic creation\n")
            for a in res["creation_articles"][:args.max_creation_titles]:
                marker = "TARGET" if a.get("work_id") == res["work_id"] else ""
                md.append(format_article_line(a).replace("—", f"{marker} —", 1) if marker else format_article_line(a))

            md.append("\n### Articles integrated after creation\n")
            if res["after_creation_articles"]:
                for a in res["after_creation_articles"][:args.max_after_titles]:
                    md.append(format_article_line(a))
            else:
                md.append("_No later integrated article._")

            md.append("\n---\n")

    report_path = OUTDIR / "weak_signal_screening_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")

    print("\n" + "=" * 100)
    print("DONE")
    print("=" * 100)
    print("Main report:", report_path)
    print("Ranked CSV:", ranked_path)
    print("Structured JSON:", compact_path)
    print("Details:", DETAIL_DIR)
    print("\nTop 30:")
    print(ranked.head(30)[[
        "rank", "topic_label", "work_id", "status", "quality_score",
        "n_articles_after_creation", "artifact_flags", "title"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
