#!/usr/bin/env python3
"""Generate an unranked weak-signal candidate listing from the validated 540 runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


DIMS = [2, 5, 10, 20, 30]
ALIGNMENTS = [0.5, 0.7]
MIN_CLUSTER_SIZES = [5, 10]
EXPECTED_TOPICS = [
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
]
EXPECTED_MODELS_PER_SETTING = 9
EXPECTED_SETTING_GROUPS = 60
EXPECTED_RUNS = 540
TOA_CASES = {"TOAfirst", "TOAlate"}
MIN_TOA_VOTES = 8

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

RUN_KEY = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]
SETTING_KEY = [
    "topic_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]
IDENTITY_COLUMNS = ["work_id", "title", "doi", "date", "year", "TA"]
MODEL_COLUMNS = [
    "taxonomy_case",
    "TT",
    "TI",
    "integration_delay_years",
    "global_topic_id_at_TI",
    "final_global_topic_id",
]
CONTEXT_COLUMNS = [
    "work_id",
    "title",
    "doi",
    "date",
    "year",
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the 540-run experiment and generate all candidates having "
            "at least 8/9 TOA votes in at least one parameter setting."
        )
    )
    parser.add_argument(
        "--project",
        type=Path,
        required=True,
        help="Root of 03_SEPARATE_TOPIC_MODELING on the cluster.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help=(
            "Run-summary CSV. Default: "
            "<project>/outputs/reports/topic_modeling_all_runs_summary.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "New preview directory. Default: "
            "<project>/results/final_540/weak_signal_screening_preview"
        ),
    )
    parser.add_argument(
        "--skip-context",
        action="store_true",
        help="Generate the global listing without per-candidate context folders.",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_value(value):
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def write_json(path: Path, data: dict) -> None:
    path.write_text(
        json.dumps(json_value(data), ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"<[^>]+>", "", str(value))
    return re.sub(r"\s+", " ", text).strip()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def setting_id(dim, alignment, min_cluster_size) -> str:
    alignment_text = f"{float(alignment):g}".replace(".", "p")
    return f"d{int(dim)}_align{alignment_text}_mcs{int(min_cluster_size)}"


def candidate_id(topic_slug, work_id) -> str:
    safe_work_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(work_id)).strip("_")
    return f"{topic_slug}__{safe_work_id}"


def trajectory_path(run_row: pd.Series) -> Path:
    if "run_output_dir" not in run_row or pd.isna(run_row["run_output_dir"]):
        raise ValueError("Run summary has no usable run_output_dir.")
    return Path(str(run_row["run_output_dir"])) / "document_trajectories.parquet"


def read_columns(path: Path, wanted: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    available = set(pq.read_schema(path).names)
    required = {"work_id", "taxonomy_case"}
    missing = sorted(required - available)
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    columns = [column for column in wanted if column in available]
    frame = pq.read_table(path, columns=columns).to_pandas()
    frame["work_id"] = frame["work_id"].astype(str)
    return frame.drop_duplicates(subset=["work_id"], keep="first")


def validate_grid(summary_path: Path) -> tuple[pd.DataFrame, list[str]]:
    summary = pd.read_csv(summary_path)
    missing = sorted(set(RUN_KEY + ["run_output_dir"]) - set(summary.columns))
    if missing:
        raise SystemExit(f"Run summary is missing columns: {missing}")

    for column in ["umap_dim", "alignment_threshold", "hdbscan_min_cluster_size"]:
        summary[column] = numeric(summary[column])

    grid = summary[
        summary["topic_slug"].isin(EXPECTED_TOPICS)
        & summary["umap_dim"].isin(DIMS)
        & summary["alignment_threshold"].isin(ALIGNMENTS)
        & summary["hdbscan_min_cluster_size"].isin(MIN_CLUSTER_SIZES)
    ].copy()

    duplicate_mask = grid.duplicated(RUN_KEY, keep=False)
    if duplicate_mask.any():
        sample = grid.loc[duplicate_mask, RUN_KEY].head(20)
        raise SystemExit(
            "Duplicate run keys found in the canonical grid:\n"
            + sample.to_string(index=False)
        )

    topics = sorted(grid["topic_slug"].astype(str).unique())
    if topics != sorted(EXPECTED_TOPICS):
        raise SystemExit(f"Unexpected topic grid: {topics}")

    model_sets = (
        grid.groupby(SETTING_KEY)["model_slug"]
        .agg(lambda values: tuple(sorted(set(map(str, values)))))
    )
    if len(model_sets) != EXPECTED_SETTING_GROUPS:
        raise SystemExit(
            f"Expected {EXPECTED_SETTING_GROUPS} parameter-setting groups, "
            f"found {len(model_sets)}."
        )
    bad_sizes = model_sets[model_sets.map(len) != EXPECTED_MODELS_PER_SETTING]
    if not bad_sizes.empty:
        raise SystemExit(
            "Every parameter setting must contain exactly nine models:\n"
            + bad_sizes.to_string()
        )
    distinct_model_sets = set(model_sets.tolist())
    if len(distinct_model_sets) != 1:
        raise SystemExit("The same nine model slugs are not present in every setting.")
    model_slugs = list(next(iter(distinct_model_sets)))

    if len(grid) != EXPECTED_RUNS:
        raise SystemExit(f"Expected {EXPECTED_RUNS} unique runs, found {len(grid)}.")

    missing_trajectories = [
        str(trajectory_path(row))
        for _, row in grid.iterrows()
        if not trajectory_path(row).is_file()
    ]
    if missing_trajectories:
        preview = "\n".join(missing_trajectories[:30])
        raise SystemExit(
            f"Missing {len(missing_trajectories)} trajectory files. First paths:\n"
            f"{preview}"
        )

    return grid.sort_values(RUN_KEY).reset_index(drop=True), model_slugs


def build_candidate_tables(
    grid: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    support_frames: list[pd.DataFrame] = []
    vote_frames: list[pd.DataFrame] = []

    grouped = grid.groupby(SETTING_KEY, sort=True, dropna=False)
    total_groups = len(grouped)

    for group_number, (key, runs) in enumerate(grouped, start=1):
        topic_slug, dim, alignment, min_cluster_size = key
        runs = runs.sort_values("model_slug").reset_index(drop=True)
        this_setting = setting_id(dim, alignment, min_cluster_size)
        print(
            f"[{group_number:02d}/{total_groups}] {topic_slug} | {this_setting}",
            flush=True,
        )

        merged = None
        per_model: dict[str, pd.DataFrame] = {}

        for _, run in runs.iterrows():
            model_slug = str(run["model_slug"])
            frame = read_columns(
                trajectory_path(run),
                ["work_id", *IDENTITY_COLUMNS[1:], *MODEL_COLUMNS],
            )
            per_model[model_slug] = frame

            if merged is None:
                metadata = [
                    column for column in IDENTITY_COLUMNS if column in frame.columns
                ]
                merged = frame[metadata].copy()

            keep = [
                column
                for column in ["work_id", *MODEL_COLUMNS]
                if column in frame.columns
            ]
            renamed = {
                column: f"{column}__{model_slug}"
                for column in keep
                if column != "work_id"
            }
            merged = merged.merge(
                frame[keep].rename(columns=renamed),
                on="work_id",
                how="inner",
                validate="one_to_one",
            )

        if merged is None:
            continue

        model_slugs = runs["model_slug"].astype(str).tolist()
        case_columns = [f"taxonomy_case__{model}" for model in model_slugs]
        cases = merged[case_columns]
        merged["n_models"] = len(model_slugs)
        merged["toa_votes"] = cases.isin(TOA_CASES).sum(axis=1)
        merged["toafirst_votes"] = (cases == "TOAfirst").sum(axis=1)
        merged["toalate_votes"] = (cases == "TOAlate").sum(axis=1)
        selected = merged[merged["toa_votes"] >= MIN_TOA_VOTES].copy()
        if selected.empty:
            continue

        selected["candidate_id"] = [
            candidate_id(topic_slug, work_id) for work_id in selected["work_id"]
        ]
        selected["topic_slug"] = topic_slug
        selected["topic_label"] = TOPIC_LABELS.get(topic_slug, topic_slug)
        selected["umap_dim"] = int(dim)
        selected["alignment_threshold"] = float(alignment)
        selected["hdbscan_min_cluster_size"] = int(min_cluster_size)
        selected["setting_id"] = this_setting
        selected["agreement_ratio"] = selected["toa_votes"] / selected["n_models"]

        support_columns = [
            "candidate_id",
            "topic_slug",
            "topic_label",
            "work_id",
            *[column for column in IDENTITY_COLUMNS[1:] if column in selected.columns],
            "setting_id",
            "umap_dim",
            "alignment_threshold",
            "hdbscan_min_cluster_size",
            "n_models",
            "toa_votes",
            "toafirst_votes",
            "toalate_votes",
            "agreement_ratio",
        ]
        support_frames.append(selected[support_columns].copy())

        selected_ids = set(selected["work_id"].astype(str))
        for _, run in runs.iterrows():
            model_slug = str(run["model_slug"])
            frame = per_model[model_slug]
            frame = frame[frame["work_id"].isin(selected_ids)].copy()
            frame["candidate_id"] = [
                candidate_id(topic_slug, work_id) for work_id in frame["work_id"]
            ]
            frame["topic_slug"] = topic_slug
            frame["setting_id"] = this_setting
            frame["umap_dim"] = int(dim)
            frame["alignment_threshold"] = float(alignment)
            frame["hdbscan_min_cluster_size"] = int(min_cluster_size)
            frame["model_slug"] = model_slug
            frame["is_toa_vote"] = frame["taxonomy_case"].isin(TOA_CASES)
            vote_columns = [
                "candidate_id",
                "topic_slug",
                "work_id",
                "setting_id",
                "umap_dim",
                "alignment_threshold",
                "hdbscan_min_cluster_size",
                "model_slug",
                "taxonomy_case",
                "is_toa_vote",
                *[
                    column
                    for column in MODEL_COLUMNS[1:]
                    if column in frame.columns
                ],
            ]
            vote_frames.append(frame[vote_columns])

    if not support_frames:
        raise SystemExit("No candidate met the 8/9 TOA-vote rule.")

    support = pd.concat(support_frames, ignore_index=True)
    votes = pd.concat(vote_frames, ignore_index=True)
    for column in ["title", "doi", "date", "year", "TA"]:
        if column not in support.columns:
            support[column] = np.nan
    support = support.sort_values(
        ["topic_slug", "work_id", "umap_dim", "alignment_threshold",
         "hdbscan_min_cluster_size"]
    ).reset_index(drop=True)
    votes = votes.sort_values(
        ["topic_slug", "work_id", "umap_dim", "alignment_threshold",
         "hdbscan_min_cluster_size", "model_slug"]
    ).reset_index(drop=True)

    summary = (
        support.groupby(
            ["candidate_id", "topic_slug", "topic_label", "work_id"],
            as_index=False,
        )
        .agg(
            title=("title", "first"),
            doi=("doi", "first"),
            date=("date", "first"),
            year=("year", "first"),
            TA=("TA", "first"),
            max_toa_votes=("toa_votes", "max"),
            max_toafirst_votes=("toafirst_votes", "max"),
            max_toalate_votes=("toalate_votes", "max"),
            max_agreement_ratio=("agreement_ratio", "max"),
            n_supporting_settings=("setting_id", "nunique"),
        )
        .sort_values(["topic_slug", "work_id"])
        .reset_index(drop=True)
    )
    return summary, support, votes


def representative_support(
    candidate_support: pd.DataFrame,
    candidate_votes: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    support = candidate_support.sort_values(
        [
            "toa_votes",
            "toafirst_votes",
            "toalate_votes",
            "umap_dim",
            "alignment_threshold",
            "hdbscan_min_cluster_size",
        ],
        ascending=[False, False, False, True, True, True],
    )
    chosen_support = support.iloc[0]
    chosen_votes = candidate_votes[
        candidate_votes["setting_id"] == chosen_support["setting_id"]
    ].copy()
    chosen_votes["_case_order"] = chosen_votes["taxonomy_case"].map(
        {"TOAfirst": 0, "TOAlate": 1}
    ).fillna(2)
    chosen_vote = chosen_votes.sort_values(
        ["_case_order", "model_slug"]
    ).iloc[0]
    return chosen_support, chosen_vote


def clean_context_frame(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    for column in [
        "year",
        "TA",
        "TT",
        "TI",
        "integration_delay_years",
        "global_topic_id_at_TI",
        "final_global_topic_id",
        "topic_score",
        "topic_distance",
    ]:
        if column in output.columns:
            output[column] = numeric(output[column])
    if "title" in output.columns:
        output["title"] = output["title"].map(clean_text)
    if "doi" in output.columns:
        output["doi"] = output["doi"].map(clean_text)
    return output


def trajectory_for_reference(
    grid: pd.DataFrame,
    support_row: pd.Series,
    vote_row: pd.Series,
) -> Path:
    mask = (
        (grid["topic_slug"] == support_row["topic_slug"])
        & (grid["model_slug"].astype(str) == str(vote_row["model_slug"]))
        & (grid["umap_dim"] == support_row["umap_dim"])
        & (grid["alignment_threshold"] == support_row["alignment_threshold"])
        & (
            grid["hdbscan_min_cluster_size"]
            == support_row["hdbscan_min_cluster_size"]
        )
    )
    matching = grid[mask]
    if len(matching) != 1:
        raise ValueError(
            f"Expected one reference run, found {len(matching)} for "
            f"{support_row['candidate_id']}."
        )
    return trajectory_path(matching.iloc[0])


def evolution(frame: pd.DataFrame, time_column: str, count_name: str) -> pd.DataFrame:
    if frame.empty or time_column not in frame.columns:
        return pd.DataFrame()
    usable = frame.dropna(subset=[time_column]).copy()
    if usable.empty:
        return pd.DataFrame()
    cases = ["TOAfirst", "TOAlate", "TODlate", "Tfirst", "Tlate", "Orecent", "Oold"]
    result = (
        usable.groupby(time_column)
        .agg(**{count_name: ("work_id", "count")})
        .reset_index()
    )
    for case in cases:
        counts = (
            usable.assign(_match=usable["taxonomy_case"].eq(case).astype(int))
            .groupby(time_column)["_match"]
            .sum()
        )
        result[f"n_{case}"] = result[time_column].map(counts).fillna(0).astype(int)
    return result.sort_values(time_column).reset_index(drop=True)


def create_candidate_contexts(
    output: Path,
    grid: pd.DataFrame,
    candidates: pd.DataFrame,
    support: pd.DataFrame,
    votes: pd.DataFrame,
) -> None:
    candidates_dir = output / "candidates"
    candidates_dir.mkdir()
    trajectory_cache: dict[str, pd.DataFrame] = {}

    for number, candidate in candidates.iterrows():
        cid = candidate["candidate_id"]
        print(
            f"[candidate {number + 1}/{len(candidates)}] {cid}",
            flush=True,
        )
        candidate_support = support[support["candidate_id"] == cid].copy()
        candidate_votes = votes[votes["candidate_id"] == cid].copy()
        chosen_support, chosen_vote = representative_support(
            candidate_support, candidate_votes
        )
        path = trajectory_for_reference(grid, chosen_support, chosen_vote)
        cache_key = str(path)
        if cache_key in trajectory_cache:
            frame = trajectory_cache[cache_key]
        else:
            frame = clean_context_frame(read_columns(path, CONTEXT_COLUMNS))
            trajectory_cache[cache_key] = frame

        target_rows = frame[frame["work_id"] == str(candidate["work_id"])]
        if target_rows.empty:
            raise ValueError(f"Candidate {cid} missing from reference trajectory {path}.")
        target = target_rows.iloc[0]

        target_tt = pd.to_numeric(pd.Series([target.get("TT")]), errors="coerce").iloc[0]
        creation_topic = pd.to_numeric(
            pd.Series([target.get("global_topic_id_at_TI")]), errors="coerce"
        ).iloc[0]
        final_topic = pd.to_numeric(
            pd.Series([target.get("final_global_topic_id")]), errors="coerce"
        ).iloc[0]

        if pd.notna(creation_topic) and pd.notna(target_tt):
            creation = frame[
                frame["global_topic_id_at_TI"].eq(creation_topic)
                & frame["TI"].eq(target_tt)
            ].copy()
        else:
            creation = frame.iloc[0:0].copy()

        if pd.notna(final_topic):
            same_final_topic = frame[
                frame["final_global_topic_id"].eq(final_topic)
            ].copy()
        else:
            same_final_topic = frame.iloc[0:0].copy()

        if pd.notna(target_tt):
            integrated_after = same_final_topic[
                same_final_topic["TI"] > target_tt
            ].copy()
        else:
            integrated_after = same_final_topic.iloc[0:0].copy()

        creation = creation.sort_values(["TA", "TI", "work_id"], na_position="last")
        integrated_after = integrated_after.sort_values(
            ["TI", "TA", "work_id"], na_position="last"
        )
        appearance_evolution = evolution(
            same_final_topic, "TA", "n_articles"
        )
        integration_evolution = evolution(
            same_final_topic, "TI", "n_integrated_articles"
        )

        folder = candidates_dir / cid
        folder.mkdir()
        candidate_support.to_csv(
            folder / "supporting_configurations.csv", index=False
        )
        candidate_votes.to_csv(folder / "model_votes.csv", index=False)
        creation.to_csv(folder / "articles_at_topic_creation.csv", index=False)
        integrated_after.to_csv(
            folder / "articles_integrated_after_creation.csv", index=False
        )
        appearance_evolution.to_csv(
            folder / "evolution_by_appearance_year.csv", index=False
        )
        integration_evolution.to_csv(
            folder / "evolution_by_integration_year.csv", index=False
        )

        case_counts_creation = (
            creation["taxonomy_case"].value_counts().sort_index().to_dict()
            if not creation.empty
            else {}
        )
        case_counts_after = (
            integrated_after["taxonomy_case"].value_counts().sort_index().to_dict()
            if not integrated_after.empty
            else {}
        )
        metadata = {
            **candidate.to_dict(),
            "reference_configuration": {
                "setting_id": chosen_support["setting_id"],
                "umap_dim": chosen_support["umap_dim"],
                "alignment_threshold": chosen_support["alignment_threshold"],
                "hdbscan_min_cluster_size": chosen_support[
                    "hdbscan_min_cluster_size"
                ],
                "model_slug": chosen_vote["model_slug"],
                "taxonomy_case": chosen_vote["taxonomy_case"],
                "trajectory_path": str(path),
                "selection": (
                    "Highest TOA vote count, then highest TOAfirst count, "
                    "then deterministic parameter/model order. This selects "
                    "context only; it does not order candidates."
                ),
            },
            "reference_temporal_information": {
                "taxonomy_case": target.get("taxonomy_case"),
                "TA": target.get("TA"),
                "TT": target.get("TT"),
                "TI": target.get("TI"),
                "integration_delay_years": target.get("integration_delay_years"),
                "global_topic_id_at_TI": target.get("global_topic_id_at_TI"),
                "final_global_topic_id": target.get("final_global_topic_id"),
            },
            "context_counts": {
                "articles_at_topic_creation": len(creation),
                "articles_integrated_after_creation": len(integrated_after),
                "articles_in_same_final_topic": len(same_final_topic),
                "creation_taxonomy_counts": case_counts_creation,
                "after_creation_taxonomy_counts": case_counts_after,
            },
        }
        write_json(folder / "candidate.json", metadata)


def write_readme(output: Path, include_context: bool) -> None:
    context_text = (
        """
`candidates/` contains one stable folder per candidate. Each folder contains
candidate metadata, all supporting parameter settings, all nine model votes for
each supporting setting, topic-creation articles, later integrated articles,
and evolution tables by appearance and integration year.
"""
        if include_context
        else "\nPer-candidate context generation was skipped for this run.\n"
    )
    text = f"""# Weak-signal candidate listing

This directory contains an unordered listing of high-agreement TOA candidates
derived from the validated 540-run experiment.

Selection rule: an article is included when at least {MIN_TOA_VOTES} of the
{EXPECTED_MODELS_PER_SETTING} embedding models classify it as `TOAfirst` or
`TOAlate` in at least one parameter setting.

No candidate is excluded, scored, assigned a screening status, or limited by a
top-N rule. Candidate rows and folders use stable dataset/work identifiers.

## Files

- `candidates.csv`: one row per unique dataset/article candidate.
- `supporting_configurations.csv`: one row per candidate and qualifying setting.
- `model_votes.csv`: the nine model classifications behind each qualifying setting.
- `source_runs.csv`: the exact 540 validated runs used for generation.
- `provenance.json`: grid validation, selection rule, counts, and source checksum.
{context_text}
## Regeneration

Run `scripts/screening/generate_weak_signal_candidate_listing.py` on the LIP6 cluster,
then validate the preview with `scripts/screening/validate_weak_signal_candidate_listing.py`.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    project = args.project.expanduser().resolve()
    summary_path = (
        args.summary.expanduser().resolve()
        if args.summary
        else project / "outputs/reports/topic_modeling_all_runs_summary.csv"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output
        else project / "results/final_540/weak_signal_screening_preview"
    )

    if not summary_path.is_file():
        raise SystemExit(f"Missing run summary: {summary_path}")
    if output.exists():
        raise SystemExit(
            f"Output already exists: {output}\n"
            "Choose a new preview path or move the existing preview aside."
        )
    output.mkdir(parents=True)

    try:
        grid, model_slugs = validate_grid(summary_path)
        print(
            f"Validated {len(grid)} unique runs, "
            f"{EXPECTED_SETTING_GROUPS} settings, {len(model_slugs)} models."
        )
        candidates, support, votes = build_candidate_tables(grid)

        candidates.to_csv(output / "candidates.csv", index=False)
        support.to_csv(output / "supporting_configurations.csv", index=False)
        votes.to_csv(output / "model_votes.csv", index=False)

        source_columns = [
            *RUN_KEY,
            *[
                column
                for column in ["config_id", "setting", "run_output_dir"]
                if column in grid.columns
            ],
        ]
        grid[source_columns].to_csv(output / "source_runs.csv", index=False)

        if not args.skip_context:
            create_candidate_contexts(
                output, grid, candidates, support, votes
            )

        topic_counts = (
            candidates["topic_slug"].value_counts().sort_index().to_dict()
        )
        provenance = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "generator": Path(__file__).name,
            "summary_path": str(summary_path),
            "summary_sha256": sha256(summary_path),
            "validated_run_count": len(grid),
            "validated_setting_group_count": EXPECTED_SETTING_GROUPS,
            "models_per_setting": EXPECTED_MODELS_PER_SETTING,
            "model_slugs": model_slugs,
            "topics": EXPECTED_TOPICS,
            "umap_dimensions": DIMS,
            "alignment_thresholds": ALIGNMENTS,
            "hdbscan_min_cluster_sizes": MIN_CLUSTER_SIZES,
            "run_key_columns": RUN_KEY,
            "selection": {
                "accepted_taxonomy_cases": sorted(TOA_CASES),
                "minimum_toa_votes": MIN_TOA_VOTES,
                "required_models_per_setting": EXPECTED_MODELS_PER_SETTING,
                "candidate_scope": "all qualifying candidates; no truncation",
            },
            "candidate_count": len(candidates),
            "candidate_count_by_topic": topic_counts,
            "supporting_configuration_count": len(support),
            "model_vote_row_count": len(votes),
            "per_candidate_context_generated": not args.skip_context,
        }
        write_json(output / "provenance.json", provenance)
        write_readme(output, include_context=not args.skip_context)
    except Exception:
        marker = output / "GENERATION_INCOMPLETE.txt"
        marker.write_text(
            "Generation failed. Do not install this preview.\n",
            encoding="utf-8",
        )
        raise

    print("\nGeneration completed.")
    print("Preview:", output)
    print("Candidates:", len(candidates))
    print(candidates["topic_slug"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
