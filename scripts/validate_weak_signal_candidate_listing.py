#!/usr/bin/env python3
"""Validate a generated weak-signal candidate-listing preview."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import pandas as pd


EXPECTED_RUNS = 540
EXPECTED_SETTINGS = 60
EXPECTED_MODELS = 9
MIN_TOA_VOTES = 8
EXPECTED_TOPICS = {
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
}
BANNED_COLUMNS = {
    "rank",
    "quality_score",
    "status",
    "creation_keywords",
    "after_keywords",
    "combined_keywords",
    "creation_keyword_coverage",
    "after_keyword_coverage",
    "repeated_title_ratio",
    "artifact_flags",
}
REQUIRED_CANDIDATE_FILES = {
    "candidate.json",
    "supporting_configurations.csv",
    "model_votes.csv",
    "articles_at_topic_creation.csv",
    "articles_integrated_after_creation.csv",
    "evolution_by_appearance_year.csv",
    "evolution_by_integration_year.csv",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("preview", type=Path)
    return parser.parse_args()


def fail(message: str) -> None:
    raise SystemExit(f"VALIDATION FAILED: {message}")


def read_csv(path: Path) -> pd.DataFrame:
    if not path.is_file():
        fail(f"Missing {path}")
    return pd.read_csv(path)


def check_banned_columns(path: Path, frame: pd.DataFrame) -> None:
    present = sorted(BANNED_COLUMNS & set(frame.columns))
    if present:
        fail(f"{path} contains removed screening fields: {present}")


def main() -> None:
    root = parse_args().preview.expanduser().resolve()
    if not root.is_dir():
        fail(f"Not a directory: {root}")
    if (root / "GENERATION_INCOMPLETE.txt").exists():
        fail("Generation-incomplete marker is present.")

    required_top_level = {
        "README.md",
        "provenance.json",
        "candidates.csv",
        "supporting_configurations.csv",
        "model_votes.csv",
        "source_runs.csv",
        "candidates",
    }
    missing = sorted(name for name in required_top_level if not (root / name).exists())
    if missing:
        fail(f"Missing top-level items: {missing}")

    suspicious_names = [
        str(path.relative_to(root))
        for path in root.rglob("*")
        if re.search(r"rank|quality_score|top20|top80|screening_report", path.name, re.I)
    ]
    if suspicious_names:
        fail(f"Found obsolete screening names: {suspicious_names[:20]}")

    candidates = read_csv(root / "candidates.csv")
    support = read_csv(root / "supporting_configurations.csv")
    votes = read_csv(root / "model_votes.csv")
    runs = read_csv(root / "source_runs.csv")
    for path, frame in [
        (root / "candidates.csv", candidates),
        (root / "supporting_configurations.csv", support),
        (root / "model_votes.csv", votes),
    ]:
        check_banned_columns(path, frame)

    provenance = json.loads((root / "provenance.json").read_text(encoding="utf-8"))
    if provenance.get("validated_run_count") != EXPECTED_RUNS:
        fail("provenance.json does not certify 540 runs.")
    if provenance.get("validated_setting_group_count") != EXPECTED_SETTINGS:
        fail("provenance.json does not certify 60 parameter-setting groups.")
    if provenance.get("models_per_setting") != EXPECTED_MODELS:
        fail("provenance.json does not certify nine models per setting.")
    if not provenance.get("per_candidate_context_generated"):
        fail("Per-candidate context was not generated.")

    run_key = [
        "topic_slug",
        "model_slug",
        "umap_dim",
        "alignment_threshold",
        "hdbscan_min_cluster_size",
    ]
    if len(runs) != EXPECTED_RUNS:
        fail(f"source_runs.csv has {len(runs)} rows, expected 540.")
    if runs.duplicated(run_key).any():
        fail("source_runs.csv contains duplicate run keys.")
    if set(runs["topic_slug"]) != EXPECTED_TOPICS:
        fail("source_runs.csv has an unexpected topic set.")

    required_candidate_columns = {
        "candidate_id",
        "topic_slug",
        "work_id",
        "max_toa_votes",
        "n_supporting_settings",
    }
    if not required_candidate_columns.issubset(candidates.columns):
        fail("candidates.csv is missing required columns.")
    if candidates.empty:
        fail("No candidates were generated.")
    if candidates["candidate_id"].duplicated().any():
        fail("candidates.csv contains duplicate candidate IDs.")
    if (candidates["max_toa_votes"] < MIN_TOA_VOTES).any():
        fail("candidates.csv contains a candidate below the 8/9 threshold.")
    if set(candidates["topic_slug"]) - EXPECTED_TOPICS:
        fail("candidates.csv contains an unexpected topic.")

    support_key = ["candidate_id", "setting_id"]
    if support.duplicated(support_key).any():
        fail("supporting_configurations.csv contains duplicate candidate/setting rows.")
    if (support["toa_votes"] < MIN_TOA_VOTES).any():
        fail("supporting_configurations.csv contains a row below 8/9 votes.")
    if set(support["candidate_id"]) != set(candidates["candidate_id"]):
        fail("Candidate IDs differ between candidates.csv and supporting configurations.")

    vote_group_sizes = votes.groupby(support_key).size()
    if not vote_group_sizes.eq(EXPECTED_MODELS).all():
        fail("Every supporting candidate/setting must have exactly nine model-vote rows.")
    if votes.duplicated(["candidate_id", "setting_id", "model_slug"]).any():
        fail("model_votes.csv contains duplicate candidate/setting/model rows.")
    computed_votes = votes.groupby(support_key)["is_toa_vote"].apply(
        lambda values: values.astype(str).str.lower().eq("true").sum()
    )
    recorded_votes = support.set_index(support_key)["toa_votes"].astype(int)
    if not computed_votes.sort_index().equals(recorded_votes.sort_index()):
        fail("Recorded TOA-vote counts do not match model_votes.csv.")

    folder_root = root / "candidates"
    folders = sorted(path for path in folder_root.iterdir() if path.is_dir())
    if len(folders) != len(candidates):
        fail(
            f"Found {len(folders)} candidate folders for {len(candidates)} candidates."
        )
    expected_folder_names = set(candidates["candidate_id"].astype(str))
    actual_folder_names = {folder.name for folder in folders}
    if actual_folder_names != expected_folder_names:
        fail("Candidate folder names do not exactly match candidate IDs.")
    if any(re.match(r"^\d+_", folder.name) for folder in folders):
        fail("A candidate folder still has a numeric prefix.")

    for folder in folders:
        actual_files = {path.name for path in folder.iterdir() if path.is_file()}
        missing_files = REQUIRED_CANDIDATE_FILES - actual_files
        if missing_files:
            fail(f"{folder.name} is missing files: {sorted(missing_files)}")
        detail = json.loads((folder / "candidate.json").read_text(encoding="utf-8"))
        banned_json = BANNED_COLUMNS & set(detail)
        if banned_json:
            fail(f"{folder.name}/candidate.json contains: {sorted(banned_json)}")
        if detail.get("candidate_id") != folder.name:
            fail(f"{folder.name}/candidate.json has a different candidate_id.")

    print("=" * 72)
    print("VALIDATION PASSED")
    print("=" * 72)
    print(f"Validated runs:              {len(runs)}")
    print(f"Candidates:                  {len(candidates)}")
    print(f"Supporting configurations:   {len(support)}")
    print(f"Model-vote rows:             {len(votes)}")
    print(f"Candidate detail folders:    {len(folders)}")
    print("\nCandidates by topic:")
    print(candidates["topic_slug"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
