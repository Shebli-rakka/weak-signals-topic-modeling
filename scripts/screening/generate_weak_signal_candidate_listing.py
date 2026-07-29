#!/usr/bin/env python3
"""Generate an unranked weak-signal candidate listing from the validated 540 runs."""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.final_540 import (
    CONFIGURATION_KEY,
    FULL_SHA_PATTERN,
    canonicalize_source_paths,
    git_commit,
    project_relative_path,
    resolve_project_path,
    sha256_file,
    validate_final_source,
    write_json,
)
from scripts.screening.weak_signal_schema import (
    APPEARANCE_EVOLUTION_COLUMNS,
    CANDIDATE_COLUMNS,
    CANONICAL_SOURCE_RELATIVE,
    CODE_COMMIT_SEMANTICS,
    CONTEXT_COLUMNS,
    EXPECTED_ALIGNMENTS,
    EXPECTED_CANDIDATES,
    EXPECTED_DIMS,
    EXPECTED_MODEL_VOTES,
    EXPECTED_MODELS,
    EXPECTED_RUNS,
    EXPECTED_SETTINGS,
    EXPECTED_SUPPORTING_CONFIGURATIONS,
    EXPECTED_TOPICS,
    INTEGRATION_EVOLUTION_COLUMNS,
    MIN_TOA_VOTES,
    PROVENANCE_SCHEMA_VERSION,
    RUN_KEY,
    SETTING_KEY,
    SOURCE_HASH_SEMANTICS,
    SOURCE_RUN_COLUMNS,
    SUPPORT_COLUMNS,
    TAXONOMY_CASES,
    TOA_CASES,
    TOPIC_LABELS,
    VOTE_COLUMNS,
    setting_id,
)


DIMS = sorted(EXPECTED_DIMS)
ALIGNMENTS = sorted(EXPECTED_ALIGNMENTS)
MIN_CLUSTER_SIZES = [5, 10]
EXPECTED_MODELS_PER_SETTING = EXPECTED_MODELS
EXPECTED_SETTING_GROUPS = EXPECTED_SETTINGS
IDENTITY_COLUMNS = ["work_id", "title", "doi", "date", "year", "TA"]
MODEL_COLUMNS = [
    "taxonomy_case",
    "TT",
    "TI",
    "integration_delay_years",
    "global_topic_id_at_TI",
    "final_global_topic_id",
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
        default=Path(__file__).resolve().parents[2],
        help="Project root. Defaults to the current repository.",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help=(
            "Validated canonical 540-row source CSV. Default: "
            "<project>/results/final_540/source_data/"
            "topic_modeling_configurations_540.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Final screening directory. Default: "
            "<project>/results/final_540/weak_signal_screening"
        ),
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help=(
            "Atomically replace an existing output after the staged build "
            "passes deep validation."
        ),
    )
    parser.add_argument(
        "--code-source-commit",
        default=None,
        help=(
            "Full commit containing the generator code. Defaults to the "
            "current Git HEAD."
        ),
    )
    return parser.parse_args()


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


def clean_text(value) -> str:
    if pd.isna(value):
        return ""
    text = re.sub(r"<[^>]+>", "", str(value))
    return re.sub(r"\s+", " ", text).strip()


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def candidate_id(topic_slug, work_id) -> str:
    safe_work_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(work_id)).strip("_")
    return f"{topic_slug}__{safe_work_id}"


def trajectory_path(run_row: pd.Series, project: Path) -> Path:
    if "run_output_dir" not in run_row or pd.isna(run_row["run_output_dir"]):
        raise ValueError("Run summary has no usable run_output_dir.")
    return (
        resolve_project_path(str(run_row["run_output_dir"]), project)
        / "document_trajectories.parquet"
    )


def read_columns(
    path: Path,
    wanted: list[str],
    *,
    required: set[str] | None = None,
) -> pd.DataFrame:
    import pyarrow.parquet as pq

    if not path.is_file():
        raise FileNotFoundError(path)
    available = set(pq.read_schema(path).names)
    mandatory = required or {"work_id", "taxonomy_case"}
    missing = sorted(mandatory - available)
    if missing:
        raise ValueError(f"{path} is missing required columns: {missing}")
    columns = [column for column in wanted if column in available]
    frame = pq.read_table(path, columns=columns).to_pandas()
    frame["work_id"] = frame["work_id"].astype(str)
    if frame["work_id"].duplicated().any():
        duplicates = (
            frame.loc[frame["work_id"].duplicated(keep=False), "work_id"]
            .drop_duplicates()
            .head(10)
            .tolist()
        )
        raise ValueError(
            f"{path} contains duplicate work_id values: {duplicates}"
        )
    return frame


def validate_grid(
    source_path: Path,
    project: Path,
) -> tuple[pd.DataFrame, list[str]]:
    grid = canonicalize_source_paths(
        pd.read_csv(source_path),
        project_dir=project,
    )
    validate_final_source(
        grid,
        require_run_files=True,
        project_dir=project,
    )

    model_sets = (
        grid.groupby(list(SETTING_KEY))["model_slug"]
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

    missing_trajectories = [
        str(trajectory_path(row, project))
        for _, row in grid.iterrows()
        if not trajectory_path(row, project).is_file()
    ]
    if missing_trajectories:
        preview = "\n".join(missing_trajectories[:30])
        raise SystemExit(
            f"Missing {len(missing_trajectories)} trajectory files. First paths:\n"
            f"{preview}"
        )

    return (
        grid.sort_values("config_id", kind="stable").reset_index(drop=True),
        model_slugs,
    )


def build_candidate_tables(
    grid: pd.DataFrame,
    project: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    support_frames: list[pd.DataFrame] = []
    vote_frames: list[pd.DataFrame] = []

    grouped = grid.groupby(list(SETTING_KEY), sort=True, dropna=False)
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
                trajectory_path(run, project),
                ["work_id", *IDENTITY_COLUMNS[1:], *MODEL_COLUMNS],
                required={"work_id", *IDENTITY_COLUMNS[1:], *MODEL_COLUMNS},
            )
            per_model[model_slug] = frame

            if per_model:
                expected_work_ids = set(
                    next(iter(per_model.values()))["work_id"]
                )
                observed_work_ids = set(frame["work_id"])
                if observed_work_ids != expected_work_ids:
                    raise ValueError(
                        "Trajectory work_id coverage differs across models "
                        f"for {topic_slug}/{this_setting}/{model_slug}: "
                        f"missing={len(expected_work_ids - observed_work_ids)}, "
                        f"foreign={len(observed_work_ids - expected_work_ids)}"
                    )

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

        support_frames.append(selected[list(SUPPORT_COLUMNS)].copy())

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
            vote_frames.append(frame[list(VOTE_COLUMNS)])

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
    return summary[list(CANDIDATE_COLUMNS)], support, votes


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
) -> pd.Series:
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
    return matching.iloc[0]


def evolution(frame: pd.DataFrame, time_column: str, count_name: str) -> pd.DataFrame:
    expected_columns = (
        APPEARANCE_EVOLUTION_COLUMNS
        if time_column == "TA"
        else INTEGRATION_EVOLUTION_COLUMNS
    )
    if frame.empty or time_column not in frame.columns:
        return pd.DataFrame(columns=expected_columns)
    usable = frame.dropna(subset=[time_column]).copy()
    if usable.empty:
        return pd.DataFrame(columns=expected_columns)
    cases = sorted(
        TAXONOMY_CASES,
        key=(
            "TOAfirst",
            "TOAlate",
            "TODlate",
            "Tfirst",
            "Tlate",
            "Orecent",
            "Oold",
        ).index,
    )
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
    return (
        result[list(expected_columns)]
        .sort_values(time_column)
        .reset_index(drop=True)
    )


def create_candidate_contexts(
    output: Path,
    project: Path,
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
        reference_run = trajectory_for_reference(
            grid,
            chosen_support,
            chosen_vote,
        )
        path = trajectory_path(reference_run, project)
        cache_key = str(path)
        if cache_key in trajectory_cache:
            frame = trajectory_cache[cache_key]
        else:
            frame = clean_context_frame(
                read_columns(
                    path,
                    list(CONTEXT_COLUMNS),
                    required=set(CONTEXT_COLUMNS),
                )
            )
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
                "config_id": int(reference_run["config_id"]),
                "setting_id": chosen_support["setting_id"],
                "umap_dim": chosen_support["umap_dim"],
                "alignment_threshold": chosen_support["alignment_threshold"],
                "hdbscan_min_cluster_size": chosen_support[
                    "hdbscan_min_cluster_size"
                ],
                "hdbscan_min_samples": int(
                    reference_run["hdbscan_min_samples"]
                ),
                "model_slug": chosen_vote["model_slug"],
                "taxonomy_case": chosen_vote["taxonomy_case"],
                "trajectory_path": project_relative_path(path, project),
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
        write_json(folder / "candidate.json", json_value(metadata))


def write_readme(output: Path) -> None:
    context_text = """
`candidates/` contains one stable folder per candidate. Each folder contains
candidate metadata, all supporting parameter settings, all nine model votes for
each supporting setting, topic-creation articles, later integrated articles,
and evolution tables by appearance and integration year.
"""
    text = f"""# Weak-signal candidate listing

This directory contains an unordered listing of high-agreement TOA candidates
derived from the same validated canonical 540-row source used for the final
summaries, figure data, and figures.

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
- `provenance.json`: canonical source hash, code revision, selection rule,
  schemas, and validated counts.
{context_text}
## Regeneration

The central `scripts/pipeline/build_final_540_artifacts.py` workflow regenerates
this directory from the fresh 540 run trajectories in a staging tree, validates
every CSV and JSON file, and promotes it atomically with the other final
artifacts. It never reuses this checked-in directory as an input.
"""
    (output / "README.md").write_text(text, encoding="utf-8")


def make_provenance(
    *,
    source_path: Path,
    code_source_commit: str,
    grid: pd.DataFrame,
    model_slugs: list[str],
    candidates: pd.DataFrame,
    support: pd.DataFrame,
    votes: pd.DataFrame,
    generator: str = (
        "scripts/screening/generate_weak_signal_candidate_listing.py"
    ),
) -> dict:
    topic_counts = (
        candidates["topic_slug"].value_counts().sort_index().to_dict()
    )
    return {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "generator": generator,
        "validator": (
            "scripts/screening/"
            "validate_weak_signal_candidate_listing.py"
        ),
        "canonical_source_path": CANONICAL_SOURCE_RELATIVE.as_posix(),
        "canonical_source_sha256": sha256_file(source_path),
        "canonical_source_sha256_semantics": SOURCE_HASH_SEMANTICS,
        "code_source_commit": code_source_commit,
        "code_source_commit_semantics": CODE_COMMIT_SEMANTICS,
        "validated_run_count": len(grid),
        "validated_setting_group_count": EXPECTED_SETTING_GROUPS,
        "models_per_setting": EXPECTED_MODELS_PER_SETTING,
        "model_slugs": model_slugs,
        "topics": sorted(EXPECTED_TOPICS),
        "umap_dimensions": DIMS,
        "alignment_thresholds": ALIGNMENTS,
        "hdbscan_min_cluster_sizes": MIN_CLUSTER_SIZES,
        "run_key_columns": list(RUN_KEY),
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
        "per_candidate_context_generated": True,
        "csv_schemas": {
            "candidates.csv": list(CANDIDATE_COLUMNS),
            "supporting_configurations.csv": list(SUPPORT_COLUMNS),
            "model_votes.csv": list(VOTE_COLUMNS),
            "source_runs.csv": list(SOURCE_RUN_COLUMNS),
            "candidate_context": {
                "articles": list(CONTEXT_COLUMNS),
                "evolution_by_appearance_year": list(
                    APPEARANCE_EVOLUTION_COLUMNS
                ),
                "evolution_by_integration_year": list(
                    INTEGRATION_EVOLUTION_COLUMNS
                ),
            },
        },
    }


def resolve_code_source_commit(
    project: Path,
    explicit: str | None,
) -> str:
    value = explicit or git_commit(project)
    if value is None or not FULL_SHA_PATTERN.fullmatch(value):
        raise ValueError(
            "A full 40-character code source commit is required for "
            "screening provenance."
        )
    return value


def promote_screening(staged: Path, output: Path) -> None:
    backup = output.parent / f".{output.name}.backup"
    if backup.exists():
        raise FileExistsError(
            f"Refusing to overwrite leftover screening backup: {backup}"
        )
    moved_old = False
    try:
        if output.exists():
            output.rename(backup)
            moved_old = True
        staged.rename(output)
    except Exception:
        if output.exists() and not staged.exists():
            output.rename(staged)
        if moved_old and backup.exists() and not output.exists():
            backup.rename(output)
        raise
    else:
        if backup.exists():
            shutil.rmtree(backup)


def build_screening(
    *,
    project: Path,
    source_path: Path,
    output: Path,
    code_source_commit: str,
    replace: bool,
) -> Path:
    if not source_path.is_file():
        raise FileNotFoundError(f"Missing canonical source: {source_path}")
    if output.exists() and not replace:
        raise FileExistsError(
            f"Output already exists: {output}. Pass --replace to replace it "
            "only after a staged build passes validation."
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = Path(
        tempfile.mkdtemp(
            prefix=f".{output.name}.staging.",
            dir=output.parent,
        )
    )
    staged = staging_parent / output.name
    staged.mkdir()

    try:
        grid, model_slugs = validate_grid(source_path, project)
        print(
            f"Validated {len(grid)} unique runs, "
            f"{EXPECTED_SETTING_GROUPS} settings, {len(model_slugs)} models."
        )
        candidates, support, votes = build_candidate_tables(grid, project)
        counts = {
            "candidates": len(candidates),
            "supporting_configurations": len(support),
            "model_votes": len(votes),
        }
        expected_counts = {
            "candidates": EXPECTED_CANDIDATES,
            "supporting_configurations": (
                EXPECTED_SUPPORTING_CONFIGURATIONS
            ),
            "model_votes": EXPECTED_MODEL_VOTES,
        }
        if counts != expected_counts:
            raise ValueError(
                "Screening scientific counts changed. Investigate the run "
                f"inputs and selection logic before accepting: observed="
                f"{counts}, expected={expected_counts}"
            )

        candidates.to_csv(staged / "candidates.csv", index=False)
        support.to_csv(staged / "supporting_configurations.csv", index=False)
        votes.to_csv(staged / "model_votes.csv", index=False)

        grid[list(SOURCE_RUN_COLUMNS)].to_csv(
            staged / "source_runs.csv",
            index=False,
        )

        create_candidate_contexts(
            staged,
            project,
            grid,
            candidates,
            support,
            votes,
        )

        provenance = make_provenance(
            source_path=source_path,
            code_source_commit=code_source_commit,
            grid=grid,
            model_slugs=model_slugs,
            candidates=candidates,
            support=support,
            votes=votes,
        )
        write_json(staged / "provenance.json", json_value(provenance))
        write_readme(staged)

        from scripts.screening.validate_weak_signal_candidate_listing import (
            validate_screening,
        )

        validate_screening(
            staged,
            source_path=source_path,
            project=project,
            expected_code_source_commit=code_source_commit,
        )
        promote_screening(staged, output)
    except Exception:
        shutil.rmtree(staging_parent, ignore_errors=True)
        raise
    else:
        shutil.rmtree(staging_parent, ignore_errors=True)

    print("\nGeneration completed.")
    print("Screening:", output)
    print("Candidates:", len(candidates))
    print(candidates["topic_slug"].value_counts().sort_index().to_string())
    return output


def main() -> None:
    args = parse_args()
    project = args.project.expanduser().resolve()
    source_path = (
        args.source.expanduser().resolve()
        if args.source
        else project / CANONICAL_SOURCE_RELATIVE
    )
    output = (
        args.output.expanduser().resolve()
        if args.output
        else project / "results/final_540/weak_signal_screening"
    )
    code_source_commit = resolve_code_source_commit(
        project,
        args.code_source_commit,
    )
    build_screening(
        project=project,
        source_path=source_path,
        output=output,
        code_source_commit=code_source_commit,
        replace=args.replace,
    )


if __name__ == "__main__":
    main()
