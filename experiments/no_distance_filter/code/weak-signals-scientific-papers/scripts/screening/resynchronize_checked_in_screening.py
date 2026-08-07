#!/usr/bin/env python3
"""Resynchronize the audited screening snapshot with the canonical PR4 source.

This is a one-time, artifact-level migration for the checked-in screening tree.
The central final-artifact workflow never invokes it: fresh executions rebuild
screening from all 540 run trajectories with
``generate_weak_signal_candidate_listing.py``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.final_540 import (
    canonicalize_source_paths,
    write_json,
)
from scripts.screening.generate_weak_signal_candidate_listing import (
    json_value,
    make_provenance,
    promote_screening,
    resolve_code_source_commit,
    write_readme,
)
from scripts.screening.validate_weak_signal_candidate_listing import (
    read_csv_strict,
    select_reference,
    validate_global_tables,
    validate_screening,
)
from scripts.screening.weak_signal_schema import (
    CANDIDATE_COLUMNS,
    CANDIDATE_CSV_SCHEMAS,
    CANONICAL_SOURCE_RELATIVE,
    EXPECTED_CANDIDATES,
    EXPECTED_MODEL_VOTES,
    EXPECTED_SUPPORTING_CONFIGURATIONS,
    SOURCE_RUN_COLUMNS,
    SUPPORT_COLUMNS,
    VOTE_COLUMNS,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--project",
        type=Path,
        default=Path(__file__).resolve().parents[2],
    )
    parser.add_argument("--source", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--code-source-commit", default=None)
    parser.add_argument("--replace", action="store_true")
    return parser.parse_args()


def matching_reference_run(
    canonical: pd.DataFrame,
    candidate: pd.Series,
    chosen_support: pd.Series,
    chosen_vote: pd.Series,
) -> pd.Series:
    mask = (
        (canonical["topic_slug"] == candidate["topic_slug"])
        & (canonical["model_slug"] == chosen_vote["model_slug"])
        & (canonical["umap_dim"] == chosen_support["umap_dim"])
        & (
            canonical["alignment_threshold"]
            == chosen_support["alignment_threshold"]
        )
        & (
            canonical["hdbscan_min_cluster_size"]
            == chosen_support["hdbscan_min_cluster_size"]
        )
    )
    matching = canonical[mask]
    if len(matching) != 1:
        raise ValueError(
            f"{candidate['candidate_id']} reference matched "
            f"{len(matching)} canonical runs"
        )
    return matching.iloc[0]


def copy_candidate_csv(
    source: Path,
    target: Path,
    expected_columns: tuple[str, ...],
) -> None:
    try:
        frame = read_csv_strict(source, expected_columns)
    except ValueError:
        if source.name not in {
            "evolution_by_appearance_year.csv",
            "evolution_by_integration_year.csv",
        }:
            raise
        if source.read_text(encoding="utf-8").strip():
            raise
        pd.DataFrame(columns=expected_columns).to_csv(target, index=False)
        return
    if tuple(frame.columns) != expected_columns:
        raise ValueError(f"Unexpected schema in {source}")
    shutil.copy2(source, target)


def resynchronize(
    *,
    project: Path,
    source_path: Path,
    input_root: Path,
    output: Path,
    code_source_commit: str,
    replace: bool,
) -> Path:
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    if output.exists() and output != input_root and not replace:
        raise FileExistsError(output)
    if output == input_root and not replace:
        raise ValueError("--replace is required when input and output match")

    canonical = canonicalize_source_paths(
        pd.read_csv(source_path),
        project_dir=project,
    ).sort_values("config_id", kind="stable").reset_index(drop=True)
    candidates = read_csv_strict(
        input_root / "candidates.csv",
        CANDIDATE_COLUMNS,
    )
    support = read_csv_strict(
        input_root / "supporting_configurations.csv",
        SUPPORT_COLUMNS,
    )
    votes = read_csv_strict(input_root / "model_votes.csv", VOTE_COLUMNS)
    validate_global_tables(
        candidates,
        support,
        votes,
        canonical_models=set(canonical["model_slug"].astype(str)),
        expected_candidates=EXPECTED_CANDIDATES,
        expected_support=EXPECTED_SUPPORTING_CONFIGURATIONS,
        expected_votes=EXPECTED_MODEL_VOTES,
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    staging_parent = Path(
        tempfile.mkdtemp(
            prefix=f".{output.name}.resync.",
            dir=output.parent,
        )
    )
    staged = staging_parent / output.name
    staged.mkdir()
    try:
        for filename in (
            "candidates.csv",
            "supporting_configurations.csv",
            "model_votes.csv",
        ):
            shutil.copy2(input_root / filename, staged / filename)
        canonical[list(SOURCE_RUN_COLUMNS)].to_csv(
            staged / "source_runs.csv",
            index=False,
        )
        write_readme(staged)

        candidate_root = staged / "candidates"
        candidate_root.mkdir()
        candidate_index = candidates.set_index("candidate_id")
        for number, candidate_id in enumerate(
            candidates["candidate_id"].astype(str),
            start=1,
        ):
            if number % 100 == 0 or number == len(candidates):
                print(
                    f"Resynchronized {number}/{len(candidates)} candidates",
                    flush=True,
                )
            source_folder = input_root / "candidates" / candidate_id
            target_folder = candidate_root / candidate_id
            target_folder.mkdir()
            for filename, schema in CANDIDATE_CSV_SCHEMAS.items():
                copy_candidate_csv(
                    source_folder / filename,
                    target_folder / filename,
                    schema,
                )

            detail = json.loads(
                (source_folder / "candidate.json").read_text(
                    encoding="utf-8"
                )
            )
            candidate = candidate_index.loc[candidate_id].copy()
            candidate["candidate_id"] = candidate_id
            candidate_support = support[
                support["candidate_id"] == candidate_id
            ]
            candidate_votes = votes[votes["candidate_id"] == candidate_id]
            chosen_support, chosen_vote = select_reference(
                candidate_support,
                candidate_votes,
            )
            run = matching_reference_run(
                canonical,
                candidate,
                chosen_support,
                chosen_vote,
            )
            reference = detail["reference_configuration"]
            reference.update(
                {
                    "config_id": int(run["config_id"]),
                    "setting_id": chosen_support["setting_id"],
                    "umap_dim": int(chosen_support["umap_dim"]),
                    "alignment_threshold": float(
                        chosen_support["alignment_threshold"]
                    ),
                    "hdbscan_min_cluster_size": int(
                        chosen_support["hdbscan_min_cluster_size"]
                    ),
                    "hdbscan_min_samples": int(
                        run["hdbscan_min_samples"]
                    ),
                    "model_slug": chosen_vote["model_slug"],
                    "taxonomy_case": chosen_vote["taxonomy_case"],
                    "trajectory_path": (
                        Path(str(run["run_output_dir"]))
                        / "document_trajectories.parquet"
                    ).as_posix(),
                }
            )
            write_json(
                target_folder / "candidate.json",
                json_value(detail),
            )

        model_slugs = sorted(canonical["model_slug"].astype(str).unique())
        provenance = make_provenance(
            source_path=source_path,
            code_source_commit=code_source_commit,
            grid=canonical,
            model_slugs=model_slugs,
            candidates=candidates,
            support=support,
            votes=votes,
            generator=(
                "scripts/screening/"
                "resynchronize_checked_in_screening.py"
            ),
        )
        provenance["scientific_payload_origin"] = (
            "Audited PR4 screening tables; IDs, paths, empty-table schemas, "
            "and provenance resynchronized against the canonical source. "
            "Fresh pipeline runs use all 540 trajectories instead."
        )
        write_json(staged / "provenance.json", json_value(provenance))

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
    return output


def main() -> None:
    args = parse_args()
    project = args.project.expanduser().resolve()
    source_path = (
        args.source.expanduser().resolve()
        if args.source
        else project / CANONICAL_SOURCE_RELATIVE
    )
    input_root = (
        args.input.expanduser().resolve()
        if args.input
        else project / "results/final_540/weak_signal_screening"
    )
    output = (
        args.output.expanduser().resolve()
        if args.output
        else project / "results/final_540/weak_signal_screening"
    )
    commit = resolve_code_source_commit(
        project,
        args.code_source_commit,
    )
    resynchronize(
        project=project,
        source_path=source_path,
        input_root=input_root,
        output=output,
        code_source_commit=commit,
        replace=args.replace,
    )


if __name__ == "__main__":
    main()
