#!/usr/bin/env python3
"""Fail-closed validation for final weak-signal screening artifacts."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.final_540 import (
    CONFIGURATION_KEY,
    EXPECTED_CONFIG_IDS,
    FULL_SHA_PATTERN,
    canonicalize_source_paths,
    sha256_file,
    validate_final_source,
)
from scripts.screening.weak_signal_schema import (
    APPEARANCE_EVOLUTION_COLUMNS,
    BANNED_COLUMNS,
    CANDIDATE_COLUMNS,
    CANDIDATE_CSV_SCHEMAS,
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
    REQUIRED_CANDIDATE_FILES,
    REQUIRED_TOP_LEVEL_ITEMS,
    SOURCE_HASH_SEMANTICS,
    SOURCE_RUN_COLUMNS,
    SUPPORT_COLUMNS,
    TAXONOMY_CASES,
    TOA_CASES,
    TOPIC_LABELS,
    TOP_LEVEL_CSV_SCHEMAS,
    VOTE_COLUMNS,
    setting_id,
)


MACHINE_PATH_PATTERN = re.compile(
    r"(?:^|[\s\"'=,])"
    r"(?:/home/|/Users/|/local/|/workspace/|/tmp/|/mnt/|[A-Za-z]:[\\/])"
)
OBSOLETE_COMMIT = "abe932adf782febf42ae0291efdcd006392f90b3"
SUPPORT_KEY = ["candidate_id", "setting_id"]
VOTE_KEY = [*SUPPORT_KEY, "model_slug"]


class ScreeningValidationError(ValueError):
    """Raised when any screening artifact fails validation."""


def fail(message: str) -> None:
    raise ScreeningValidationError(message)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("screening", type=Path)
    parser.add_argument("--project", type=Path, default=None)
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--code-source-commit", default=None)
    return parser.parse_args()


def read_csv_strict(
    path: Path,
    expected_columns: tuple[str, ...],
) -> pd.DataFrame:
    if not path.is_file():
        fail(f"Missing CSV: {path}")
    try:
        frame = pd.read_csv(path)
    except Exception as exc:
        fail(f"Unreadable or headerless CSV {path}: {type(exc).__name__}: {exc}")
    observed = tuple(frame.columns)
    if observed != expected_columns:
        fail(
            f"{path} schema mismatch: observed={list(observed)}, "
            f"expected={list(expected_columns)}"
        )
    present = sorted(BANNED_COLUMNS & set(frame.columns))
    if present:
        fail(f"{path} contains removed screening fields: {present}")
    return frame


def read_json_strict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        fail(f"Missing JSON: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Unreadable JSON {path}: {type(exc).__name__}: {exc}")
    if not isinstance(payload, dict):
        fail(f"JSON root must be an object: {path}")
    return payload


def reject_machine_paths(value: Any, *, location: str) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            reject_machine_paths(item, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            reject_machine_paths(item, location=f"{location}[{index}]")
    elif isinstance(value, str):
        path_value = value.strip()
        if Path(path_value).is_absolute() or MACHINE_PATH_PATTERN.search(value):
            fail(
                f"Machine-specific absolute path at {location}: {value[:180]}"
            )


def require_integer(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    allow_na: bool = False,
) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if not allow_na and values.isna().any():
            fail(f"{column} contains missing or non-numeric values")
        usable = values.dropna()
        if not np.allclose(usable, np.round(usable), rtol=0, atol=0):
            fail(f"{column} contains non-integer values")


def require_numeric(
    frame: pd.DataFrame,
    columns: list[str],
    *,
    allow_na: bool = True,
) -> None:
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        if not allow_na and values.isna().any():
            fail(f"{column} contains missing or non-numeric values")
        original_nonempty = frame[column].notna() & frame[column].astype(str).ne("")
        if values[original_nonempty].isna().any():
            fail(f"{column} contains malformed numeric values")


def bool_series(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.strip().str.lower()
    if not normalized.isin({"true", "false"}).all():
        fail(f"{series.name} contains values other than true/false")
    return normalized.eq("true")


def expected_candidate_id(topic_slug: object, work_id: object) -> str:
    safe_work_id = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "_",
        str(work_id),
    ).strip("_")
    return f"{topic_slug}__{safe_work_id}"


def assert_frame_content_equal(
    observed: pd.DataFrame,
    expected: pd.DataFrame,
    *,
    columns: tuple[str, ...],
    sort_by: list[str],
    label: str,
) -> None:
    left = (
        observed[list(columns)]
        .sort_values(sort_by, kind="stable")
        .reset_index(drop=True)
    )
    right = (
        expected[list(columns)]
        .sort_values(sort_by, kind="stable")
        .reset_index(drop=True)
    )
    try:
        pd.testing.assert_frame_equal(
            left,
            right,
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-12,
        )
    except AssertionError as exc:
        fail(f"{label} differs from its top-level source: {exc}")


def validate_source_runs(
    runs: pd.DataFrame,
    canonical: pd.DataFrame,
) -> None:
    if len(runs) != EXPECTED_RUNS:
        fail(f"source_runs.csv has {len(runs)} rows, expected 540")
    require_integer(
        runs,
        [
            "config_id",
            "umap_dim",
            "hdbscan_min_cluster_size",
            "hdbscan_min_samples",
        ],
    )
    require_numeric(runs, ["alignment_threshold"], allow_na=False)
    ids = set(pd.to_numeric(runs["config_id"]).astype(int))
    if ids != EXPECTED_CONFIG_IDS:
        fail(
            "source_runs.csv canonical ID coverage mismatch: "
            f"missing={sorted(EXPECTED_CONFIG_IDS - ids)[:20]}, "
            f"foreign={sorted(ids - EXPECTED_CONFIG_IDS)[:20]}"
        )
    if runs["config_id"].duplicated().any():
        fail("source_runs.csv contains duplicate config_id values")
    if runs.duplicated(CONFIGURATION_KEY).any():
        fail("source_runs.csv contains duplicate scientific keys")
    if set(runs["topic_slug"].astype(str)) != EXPECTED_TOPICS:
        fail("source_runs.csv has an unexpected topic set")
    if runs["model_slug"].nunique() != EXPECTED_MODELS:
        fail("source_runs.csv does not contain exactly nine models")
    for column in ("run_output_dir", "summary_path"):
        for value in runs[column].astype(str):
            if Path(value).is_absolute() or ".." in Path(value).parts:
                fail(f"source_runs.csv contains unsafe {column}: {value}")
            reject_machine_paths(value, location=f"source_runs.csv.{column}")

    expected = canonical[list(SOURCE_RUN_COLUMNS)].copy()
    assert_frame_content_equal(
        runs,
        expected,
        columns=SOURCE_RUN_COLUMNS,
        sort_by=["config_id"],
        label="source_runs.csv",
    )


def validate_provenance(
    provenance: dict[str, Any],
    *,
    source_path: Path,
    candidates: pd.DataFrame,
    support: pd.DataFrame,
    votes: pd.DataFrame,
    canonical_models: set[str],
    expected_code_source_commit: str | None,
) -> None:
    reject_machine_paths(provenance, location="provenance.json")
    obsolete_keys = {"summary_path", "summary_sha256", "git_commit"}
    present = sorted(obsolete_keys & set(provenance))
    if present:
        fail(f"provenance.json contains obsolete fields: {present}")
    expected_values = {
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "validator": (
            "scripts/screening/"
            "validate_weak_signal_candidate_listing.py"
        ),
        "canonical_source_path": CANONICAL_SOURCE_RELATIVE.as_posix(),
        "canonical_source_sha256": sha256_file(source_path),
        "canonical_source_sha256_semantics": SOURCE_HASH_SEMANTICS,
        "code_source_commit_semantics": CODE_COMMIT_SEMANTICS,
        "validated_run_count": EXPECTED_RUNS,
        "validated_setting_group_count": EXPECTED_SETTINGS,
        "models_per_setting": EXPECTED_MODELS,
        "candidate_count": len(candidates),
        "supporting_configuration_count": len(support),
        "model_vote_row_count": len(votes),
        "per_candidate_context_generated": True,
        "topics": sorted(EXPECTED_TOPICS),
        "umap_dimensions": sorted(EXPECTED_DIMS),
        "alignment_thresholds": sorted(EXPECTED_ALIGNMENTS),
        "hdbscan_min_cluster_sizes": [5, 10],
        "model_slugs": sorted(canonical_models),
        "run_key_columns": list(CONFIGURATION_KEY),
    }
    for key, expected in expected_values.items():
        if provenance.get(key) != expected:
            fail(
                f"provenance.json {key} mismatch: "
                f"observed={provenance.get(key)!r}, expected={expected!r}"
            )
    allowed_generators = {
        "scripts/screening/generate_weak_signal_candidate_listing.py",
        "scripts/screening/resynchronize_checked_in_screening.py",
    }
    if provenance.get("generator") not in allowed_generators:
        fail(
            "provenance.json names a foreign generator: "
            f"{provenance.get('generator')!r}"
        )
    expected_selection = {
        "accepted_taxonomy_cases": sorted(TOA_CASES),
        "minimum_toa_votes": MIN_TOA_VOTES,
        "required_models_per_setting": EXPECTED_MODELS,
        "candidate_scope": "all qualifying candidates; no truncation",
    }
    if provenance.get("selection") != expected_selection:
        fail("provenance.json selection rule is stale or foreign")
    code_commit = provenance.get("code_source_commit")
    if not isinstance(code_commit, str) or not FULL_SHA_PATTERN.fullmatch(
        code_commit
    ):
        fail("provenance.json code_source_commit is not a full Git SHA")
    if code_commit == OBSOLETE_COMMIT:
        fail("provenance.json retains the obsolete abe932a commit")
    if (
        expected_code_source_commit is not None
        and code_commit != expected_code_source_commit
    ):
        fail(
            "provenance.json code_source_commit is stale or foreign: "
            f"{code_commit} != {expected_code_source_commit}"
        )
    expected_topic_counts = (
        candidates["topic_slug"].value_counts().sort_index().to_dict()
    )
    if provenance.get("candidate_count_by_topic") != expected_topic_counts:
        fail("provenance.json candidate_count_by_topic does not match data")
    expected_schemas = {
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
    }
    if provenance.get("csv_schemas") != expected_schemas:
        fail("provenance.json csv_schemas does not match the validator schemas")


def validate_global_tables(
    candidates: pd.DataFrame,
    support: pd.DataFrame,
    votes: pd.DataFrame,
    *,
    canonical_models: set[str],
    expected_candidates: int,
    expected_support: int,
    expected_votes: int,
) -> None:
    observed_counts = (len(candidates), len(support), len(votes))
    expected_counts = (
        expected_candidates,
        expected_support,
        expected_votes,
    )
    if observed_counts != expected_counts:
        fail(
            "Screening scientific counts changed: "
            f"observed={observed_counts}, expected={expected_counts}"
        )
    if candidates["candidate_id"].duplicated().any():
        fail("candidates.csv contains duplicate candidate IDs")
    if support.duplicated(SUPPORT_KEY).any():
        fail("supporting_configurations.csv contains duplicate candidate/setting")
    if votes.duplicated(VOTE_KEY).any():
        fail("model_votes.csv contains duplicate candidate/setting/model")

    expected_ids = pd.Series(
        [
            expected_candidate_id(topic, work)
            for topic, work in zip(
                candidates["topic_slug"],
                candidates["work_id"],
            )
        ],
        index=candidates.index,
    )
    if not candidates["candidate_id"].astype(str).eq(expected_ids).all():
        fail("candidates.csv contains malformed or unstable candidate IDs")
    if set(candidates["topic_slug"].astype(str)) != EXPECTED_TOPICS:
        fail("candidates.csv topic domain mismatch")
    expected_labels = candidates["topic_slug"].map(TOPIC_LABELS)
    if not candidates["topic_label"].eq(expected_labels).all():
        fail("candidates.csv topic labels are inconsistent")

    candidate_ids = set(candidates["candidate_id"].astype(str))
    if set(support["candidate_id"].astype(str)) != candidate_ids:
        fail("Supporting candidate IDs do not exactly match candidates.csv")
    if set(votes["candidate_id"].astype(str)) != candidate_ids:
        fail("Vote candidate IDs do not exactly match candidates.csv")
    require_integer(
        candidates,
        [
            "max_toa_votes",
            "max_toafirst_votes",
            "max_toalate_votes",
            "n_supporting_settings",
        ],
    )
    require_integer(
        support,
        [
            "umap_dim",
            "hdbscan_min_cluster_size",
            "n_models",
            "toa_votes",
            "toafirst_votes",
            "toalate_votes",
        ],
    )
    require_numeric(
        support,
        ["alignment_threshold", "agreement_ratio"],
        allow_na=False,
    )
    require_integer(votes, ["umap_dim", "hdbscan_min_cluster_size"])
    require_numeric(
        votes,
        [
            "alignment_threshold",
            "TT",
            "TI",
            "integration_delay_years",
            "global_topic_id_at_TI",
            "final_global_topic_id",
        ],
    )

    if not set(support["umap_dim"].astype(int)).issubset(EXPECTED_DIMS):
        fail("Supporting configurations contain a foreign UMAP dimension")
    if not set(support["alignment_threshold"].astype(float)).issubset(
        EXPECTED_ALIGNMENTS
    ):
        fail("Supporting configurations contain a foreign alignment threshold")
    computed_setting_ids = [
        setting_id(dim, alignment, mcs)
        for dim, alignment, mcs in zip(
            support["umap_dim"],
            support["alignment_threshold"],
            support["hdbscan_min_cluster_size"],
        )
    ]
    if support["setting_id"].astype(str).tolist() != computed_setting_ids:
        fail("Supporting setting_id values do not match their parameters")
    vote_setting_ids = [
        setting_id(dim, alignment, mcs)
        for dim, alignment, mcs in zip(
            votes["umap_dim"],
            votes["alignment_threshold"],
            votes["hdbscan_min_cluster_size"],
        )
    ]
    if votes["setting_id"].astype(str).tolist() != vote_setting_ids:
        fail("Vote setting_id values do not match their parameters")
    if set(votes["taxonomy_case"].astype(str)) - TAXONOMY_CASES:
        fail("model_votes.csv contains an unknown taxonomy case")

    toa_flags = bool_series(votes["is_toa_vote"])
    expected_flags = votes["taxonomy_case"].isin(TOA_CASES)
    if not toa_flags.eq(expected_flags).all():
        fail("model_votes.csv is_toa_vote conflicts with taxonomy_case")
    vote_group_sizes = votes.groupby(SUPPORT_KEY).size()
    if not vote_group_sizes.eq(EXPECTED_MODELS).all():
        fail("Each candidate/setting must have exactly nine vote rows")
    model_sets = votes.groupby(SUPPORT_KEY)["model_slug"].agg(set)
    if not model_sets.map(lambda value: value == canonical_models).all():
        fail("A vote group does not contain the canonical nine models")
    recorded_votes = (
        support.set_index(SUPPORT_KEY)["toa_votes"].astype(int).sort_index()
    )
    computed_votes = (
        toa_flags.groupby(
            [votes["candidate_id"], votes["setting_id"]]
        )
        .sum()
        .astype(int)
        .sort_index()
    )
    if not recorded_votes.equals(computed_votes):
        fail("Recorded TOA vote counts do not match model_votes.csv")
    if (recorded_votes < MIN_TOA_VOTES).any():
        fail("A supporting configuration falls below the 8/9 threshold")
    if not support["n_models"].astype(int).eq(EXPECTED_MODELS).all():
        fail("supporting_configurations.csv n_models must equal nine")
    expected_ratio = support["toa_votes"].astype(float) / EXPECTED_MODELS
    if not np.allclose(
        support["agreement_ratio"].astype(float),
        expected_ratio,
        rtol=0,
        atol=1e-12,
    ):
        fail("supporting_configurations.csv agreement_ratio is inconsistent")

    aggregates = (
        support.groupby("candidate_id")
        .agg(
            max_toa_votes=("toa_votes", "max"),
            max_toafirst_votes=("toafirst_votes", "max"),
            max_toalate_votes=("toalate_votes", "max"),
            max_agreement_ratio=("agreement_ratio", "max"),
            n_supporting_settings=("setting_id", "nunique"),
        )
        .sort_index()
    )
    recorded = (
        candidates.set_index("candidate_id")[
            list(aggregates.columns)
        ]
        .sort_index()
    )
    try:
        pd.testing.assert_frame_equal(
            recorded,
            aggregates,
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-12,
        )
    except AssertionError as exc:
        fail(f"Candidate aggregate fields are inconsistent: {exc}")

    candidate_identity = candidates.set_index("candidate_id")[
        ["topic_slug", "work_id"]
    ]
    for label, frame in (("support", support), ("votes", votes)):
        joined = frame.join(
            candidate_identity,
            on="candidate_id",
            rsuffix="_candidate",
        )
        if not joined["topic_slug"].astype(str).eq(
            joined["topic_slug_candidate"].astype(str)
        ).all() or not joined["work_id"].astype(str).eq(
            joined["work_id_candidate"].astype(str)
        ).all():
            fail(f"{label} rows contain inconsistent candidate references")


def select_reference(
    candidate_support: pd.DataFrame,
    candidate_votes: pd.DataFrame,
) -> tuple[pd.Series, pd.Series]:
    chosen_support = candidate_support.sort_values(
        [
            "toa_votes",
            "toafirst_votes",
            "toalate_votes",
            "umap_dim",
            "alignment_threshold",
            "hdbscan_min_cluster_size",
        ],
        ascending=[False, False, False, True, True, True],
        kind="stable",
    ).iloc[0]
    setting_votes = candidate_votes[
        candidate_votes["setting_id"] == chosen_support["setting_id"]
    ].copy()
    setting_votes["_case_order"] = (
        setting_votes["taxonomy_case"]
        .map({"TOAfirst": 0, "TOAlate": 1})
        .fillna(2)
    )
    chosen_vote = setting_votes.sort_values(
        ["_case_order", "model_slug"],
        kind="stable",
    ).iloc[0]
    return chosen_support, chosen_vote


def equal_json_scalar(observed: Any, expected: Any) -> bool:
    if observed is None and pd.isna(expected):
        return True
    if isinstance(observed, (int, float)) and not isinstance(observed, bool):
        numeric_expected = pd.to_numeric(
            pd.Series([expected]),
            errors="coerce",
        ).iloc[0]
        return pd.notna(numeric_expected) and bool(
            np.isclose(float(observed), float(numeric_expected), rtol=0, atol=1e-12)
        )
    return str(observed) == str(expected)


def validate_context_frame(path: Path, frame: pd.DataFrame) -> None:
    if frame["work_id"].astype(str).duplicated().any():
        fail(f"{path} contains duplicate work_id values")
    if set(frame["taxonomy_case"].dropna().astype(str)) - TAXONOMY_CASES:
        fail(f"{path} contains an unknown taxonomy case")
    require_numeric(
        frame,
        [
            "year",
            "TA",
            "TT",
            "TI",
            "integration_delay_years",
            "global_topic_id_at_TI",
            "final_global_topic_id",
            "topic_score",
            "topic_distance",
        ],
    )
    if not frame.empty:
        score = pd.to_numeric(frame["topic_score"], errors="coerce")
        distance = pd.to_numeric(frame["topic_distance"], errors="coerce")
        if score.isna().any() or distance.isna().any():
            fail(f"{path} contains missing topic score/distance values")
        if not score.between(0, 1).all() or not distance.between(0, 1).all():
            fail(f"{path} topic score/distance falls outside [0, 1]")
        if not np.allclose(score + distance, 1.0, rtol=0, atol=1e-12):
            fail(f"{path} topic_distance is not 1 - topic_score")


def validate_evolution(
    path: Path,
    frame: pd.DataFrame,
    *,
    time_column: str,
    total_column: str,
) -> None:
    require_numeric(frame, [time_column], allow_na=False)
    count_columns = [
        column for column in frame.columns if column.startswith("n_")
    ]
    require_integer(frame, count_columns)
    if frame[time_column].duplicated().any():
        fail(f"{path} contains duplicate {time_column} values")
    if not frame[time_column].is_monotonic_increasing:
        fail(f"{path} is not sorted by {time_column}")
    taxonomy_columns = [
        "n_TOAfirst",
        "n_TOAlate",
        "n_TODlate",
        "n_Tfirst",
        "n_Tlate",
        "n_Orecent",
        "n_Oold",
    ]
    if not frame[taxonomy_columns].sum(axis=1).eq(
        frame[total_column]
    ).all():
        fail(f"{path} taxonomy counts do not sum to {total_column}")


def validate_candidate_folder(
    folder: Path,
    *,
    candidate: pd.Series,
    global_support: pd.DataFrame,
    global_votes: pd.DataFrame,
    canonical_runs: pd.DataFrame,
) -> None:
    actual_entries = {path.name for path in folder.iterdir()}
    if actual_entries != REQUIRED_CANDIDATE_FILES:
        fail(
            f"{folder.name} file set mismatch: "
            f"observed={sorted(actual_entries)}, "
            f"expected={sorted(REQUIRED_CANDIDATE_FILES)}"
        )
    if any(not path.is_file() for path in folder.iterdir()):
        fail(f"{folder.name} contains a nested directory or non-file entry")

    detail = read_json_strict(folder / "candidate.json")
    reject_machine_paths(detail, location=f"{folder.name}/candidate.json")
    banned = sorted(BANNED_COLUMNS & set(detail))
    if banned:
        fail(f"{folder.name}/candidate.json contains banned fields: {banned}")
    for column in CANDIDATE_COLUMNS:
        if column not in detail or not equal_json_scalar(
            detail[column],
            candidate[column],
        ):
            fail(f"{folder.name}/candidate.json mismatch for {column}")

    local_support = read_csv_strict(
        folder / "supporting_configurations.csv",
        SUPPORT_COLUMNS,
    )
    local_votes = read_csv_strict(folder / "model_votes.csv", VOTE_COLUMNS)
    expected_support = global_support[
        global_support["candidate_id"] == folder.name
    ]
    expected_votes = global_votes[
        global_votes["candidate_id"] == folder.name
    ]
    assert_frame_content_equal(
        local_support,
        expected_support,
        columns=SUPPORT_COLUMNS,
        sort_by=["setting_id"],
        label=f"{folder.name}/supporting_configurations.csv",
    )
    assert_frame_content_equal(
        local_votes,
        expected_votes,
        columns=VOTE_COLUMNS,
        sort_by=["setting_id", "model_slug"],
        label=f"{folder.name}/model_votes.csv",
    )

    creation_path = folder / "articles_at_topic_creation.csv"
    after_path = folder / "articles_integrated_after_creation.csv"
    appearance_path = folder / "evolution_by_appearance_year.csv"
    integration_path = folder / "evolution_by_integration_year.csv"
    creation = read_csv_strict(creation_path, CONTEXT_COLUMNS)
    after = read_csv_strict(after_path, CONTEXT_COLUMNS)
    appearance = read_csv_strict(
        appearance_path,
        APPEARANCE_EVOLUTION_COLUMNS,
    )
    integration = read_csv_strict(
        integration_path,
        INTEGRATION_EVOLUTION_COLUMNS,
    )
    validate_context_frame(creation_path, creation)
    validate_context_frame(after_path, after)
    validate_evolution(
        appearance_path,
        appearance,
        time_column="TA",
        total_column="n_articles",
    )
    validate_evolution(
        integration_path,
        integration,
        time_column="TI",
        total_column="n_integrated_articles",
    )

    chosen_support, chosen_vote = select_reference(
        expected_support,
        expected_votes,
    )
    reference = detail.get("reference_configuration")
    if not isinstance(reference, dict):
        fail(f"{folder.name}/candidate.json lacks reference_configuration")
    mask = (
        (canonical_runs["topic_slug"] == candidate["topic_slug"])
        & (canonical_runs["model_slug"] == chosen_vote["model_slug"])
        & (canonical_runs["umap_dim"] == chosen_support["umap_dim"])
        & (
            canonical_runs["alignment_threshold"]
            == chosen_support["alignment_threshold"]
        )
        & (
            canonical_runs["hdbscan_min_cluster_size"]
            == chosen_support["hdbscan_min_cluster_size"]
        )
    )
    matching_runs = canonical_runs[mask]
    if len(matching_runs) != 1:
        fail(f"{folder.name} reference does not resolve to one canonical run")
    run = matching_runs.iloc[0]
    expected_reference = {
        "config_id": int(run["config_id"]),
        "setting_id": chosen_support["setting_id"],
        "umap_dim": int(chosen_support["umap_dim"]),
        "alignment_threshold": float(
            chosen_support["alignment_threshold"]
        ),
        "hdbscan_min_cluster_size": int(
            chosen_support["hdbscan_min_cluster_size"]
        ),
        "hdbscan_min_samples": int(run["hdbscan_min_samples"]),
        "model_slug": chosen_vote["model_slug"],
        "taxonomy_case": chosen_vote["taxonomy_case"],
        "trajectory_path": (
            Path(str(run["run_output_dir"]))
            / "document_trajectories.parquet"
        ).as_posix(),
    }
    for key, expected in expected_reference.items():
        if key not in reference or not equal_json_scalar(
            reference[key],
            expected,
        ):
            fail(
                f"{folder.name}/candidate.json reference mismatch for {key}"
            )
    trajectory = str(reference["trajectory_path"])
    if Path(trajectory).is_absolute() or ".." in Path(trajectory).parts:
        fail(f"{folder.name} reference trajectory path is not project-relative")

    temporal = detail.get("reference_temporal_information")
    if not isinstance(temporal, dict):
        fail(f"{folder.name} lacks reference_temporal_information")
    for key in (
        "taxonomy_case",
        "TT",
        "TI",
        "integration_delay_years",
        "global_topic_id_at_TI",
        "final_global_topic_id",
    ):
        if key not in temporal or not equal_json_scalar(
            temporal[key],
            chosen_vote[key],
        ):
            fail(f"{folder.name} reference temporal mismatch for {key}")
    if "TA" not in temporal or not equal_json_scalar(
        temporal["TA"],
        candidate["TA"],
    ):
        fail(f"{folder.name} reference temporal mismatch for TA")

    counts = detail.get("context_counts")
    if not isinstance(counts, dict):
        fail(f"{folder.name} lacks context_counts")
    if counts.get("articles_at_topic_creation") != len(creation):
        fail(f"{folder.name} creation context count mismatch")
    if counts.get("articles_integrated_after_creation") != len(after):
        fail(f"{folder.name} after-creation context count mismatch")
    creation_counts = (
        creation["taxonomy_case"].value_counts().sort_index().to_dict()
    )
    after_counts = after["taxonomy_case"].value_counts().sort_index().to_dict()
    if counts.get("creation_taxonomy_counts") != creation_counts:
        fail(f"{folder.name} creation taxonomy counts mismatch")
    if counts.get("after_creation_taxonomy_counts") != after_counts:
        fail(f"{folder.name} after-creation taxonomy counts mismatch")
    same_topic = counts.get("articles_in_same_final_topic")
    if not isinstance(same_topic, int) or same_topic < len(after):
        fail(f"{folder.name} invalid articles_in_same_final_topic count")


def validate_screening(
    root: Path,
    *,
    source_path: Path,
    project: Path,
    expected_code_source_commit: str | None = None,
    expected_candidates: int = EXPECTED_CANDIDATES,
    expected_support: int = EXPECTED_SUPPORTING_CONFIGURATIONS,
    expected_votes: int = EXPECTED_MODEL_VOTES,
) -> dict[str, Any]:
    root = root.expanduser().resolve()
    project = project.expanduser().resolve()
    source_path = source_path.expanduser().resolve()
    if not root.is_dir():
        fail(f"Not a directory: {root}")
    if not source_path.is_file():
        fail(f"Canonical source is missing: {source_path}")
    if (root / "GENERATION_INCOMPLETE.txt").exists():
        fail("Generation-incomplete marker is present")

    actual_top_level = {path.name for path in root.iterdir()}
    if actual_top_level != REQUIRED_TOP_LEVEL_ITEMS:
        fail(
            "Top-level screening inventory mismatch: "
            f"observed={sorted(actual_top_level)}, "
            f"expected={sorted(REQUIRED_TOP_LEVEL_ITEMS)}"
        )
    suspicious = [
        str(path.relative_to(root))
        for path in root.rglob("*")
        if re.search(
            r"rank|quality_score|top20|top80|screening_report",
            path.name,
            re.I,
        )
    ]
    if suspicious:
        fail(f"Found obsolete screening names: {suspicious[:20]}")
    readme = (root / "README.md").read_text(encoding="utf-8")
    reject_machine_paths(readme, location="README.md")

    canonical = canonicalize_source_paths(
        pd.read_csv(source_path),
        project_dir=project,
    )
    validate_final_source(canonical, project_dir=project)
    runs = read_csv_strict(
        root / "source_runs.csv",
        SOURCE_RUN_COLUMNS,
    )
    validate_source_runs(runs, canonical)

    candidates = read_csv_strict(
        root / "candidates.csv",
        CANDIDATE_COLUMNS,
    )
    support = read_csv_strict(
        root / "supporting_configurations.csv",
        SUPPORT_COLUMNS,
    )
    votes = read_csv_strict(root / "model_votes.csv", VOTE_COLUMNS)
    validate_global_tables(
        candidates,
        support,
        votes,
        canonical_models=set(canonical["model_slug"].astype(str)),
        expected_candidates=expected_candidates,
        expected_support=expected_support,
        expected_votes=expected_votes,
    )

    provenance = read_json_strict(root / "provenance.json")
    validate_provenance(
        provenance,
        source_path=source_path,
        candidates=candidates,
        support=support,
        votes=votes,
        canonical_models=set(canonical["model_slug"].astype(str)),
        expected_code_source_commit=expected_code_source_commit,
    )

    folder_root = root / "candidates"
    if not folder_root.is_dir():
        fail("candidates is not a directory")
    folders = sorted(path for path in folder_root.iterdir() if path.is_dir())
    non_directories = [
        path.name for path in folder_root.iterdir() if not path.is_dir()
    ]
    if non_directories:
        fail(f"Unexpected files under candidates/: {non_directories[:20]}")
    expected_folder_names = set(candidates["candidate_id"].astype(str))
    actual_folder_names = {folder.name for folder in folders}
    if actual_folder_names != expected_folder_names:
        fail(
            "Candidate folder names differ from candidates.csv: "
            f"missing={sorted(expected_folder_names - actual_folder_names)[:20]}, "
            f"extra={sorted(actual_folder_names - expected_folder_names)[:20]}"
        )
    candidate_index = candidates.set_index("candidate_id")
    for folder in folders:
        candidate = candidate_index.loc[folder.name].copy()
        candidate["candidate_id"] = folder.name
        validate_candidate_folder(
            folder,
            candidate=candidate,
            global_support=support,
            global_votes=votes,
            canonical_runs=runs,
        )

    observed_csvs = sorted(root.rglob("*.csv"))
    observed_jsons = sorted(root.rglob("*.json"))
    expected_csv_count = len(TOP_LEVEL_CSV_SCHEMAS) + (
        len(CANDIDATE_CSV_SCHEMAS) * len(folders)
    )
    expected_json_count = 1 + len(folders)
    if len(observed_csvs) != expected_csv_count:
        fail(
            f"CSV inventory mismatch: {len(observed_csvs)} != "
            f"{expected_csv_count}"
        )
    if len(observed_jsons) != expected_json_count:
        fail(
            f"JSON inventory mismatch: {len(observed_jsons)} != "
            f"{expected_json_count}"
        )

    return {
        "validated_runs": len(runs),
        "candidates": len(candidates),
        "supporting_configurations": len(support),
        "model_vote_rows": len(votes),
        "candidate_folders": len(folders),
        "csv_files": len(observed_csvs),
        "json_files": len(observed_jsons),
        "canonical_source_sha256": sha256_file(source_path),
        "code_source_commit": provenance["code_source_commit"],
    }


def main() -> None:
    args = parse_args()
    project = (
        args.project.expanduser().resolve()
        if args.project
        else Path(__file__).resolve().parents[2]
    )
    source_path = (
        args.source.expanduser().resolve()
        if args.source
        else project / CANONICAL_SOURCE_RELATIVE
    )
    try:
        audit = validate_screening(
            args.screening,
            source_path=source_path,
            project=project,
            expected_code_source_commit=args.code_source_commit,
        )
    except ScreeningValidationError as exc:
        raise SystemExit(f"VALIDATION FAILED: {exc}") from exc

    print("=" * 72)
    print("VALIDATION PASSED")
    print("=" * 72)
    for key, value in audit.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
