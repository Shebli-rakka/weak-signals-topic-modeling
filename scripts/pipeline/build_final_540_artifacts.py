#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import PROJECT_DIR
from scripts.lib.final_540 import (
    CANONICAL_SOURCE_SHA256_SEMANTICS,
    CODE_SOURCE_COMMIT_SEMANTICS,
    EXPECTED_CONFIGURATIONS,
    FULL_SHA_PATTERN,
    PROVENANCE_SCHEMA_VERSION,
    canonicalize_source_paths,
    git_commit,
    project_relative_path,
    sha256_file,
    utc_now,
    validate_final_source,
    write_json,
)
from scripts.screening.validate_weak_signal_candidate_listing import (
    validate_screening,
)


CANONICAL_SOURCE_RELATIVE = Path(
    "results/final_540/source_data/"
    "topic_modeling_configurations_540.csv"
)
COLLECTED_SOURCE = (
    PROJECT_DIR
    / "outputs/reports/topic_modeling_all_runs_summary.csv"
)
FINAL_ROOT = PROJECT_DIR / "results/final_540"
PUBLISH_DIRECTORIES = (
    "source_data",
    "figure_data",
    "figures",
    "summaries",
    "weak_signal_screening",
)
FAMILIES = (
    "global_metrics",
    "silhouette_heatmaps",
    "silhouette_summary",
    "integration_delay",
    "inter_model_agreement",
)
EXPECTED_FIGURES = {
    "global_metrics": 7,
    "silhouette_heatmaps": 3,
    "silhouette_summary": 8,
    "integration_delay": 9,
    "inter_model_agreement": 17,
}
METADATA_FILENAMES = {
    "global_metrics": "global_metrics_metadata.json",
    "silhouette_heatmaps": "silhouette_heatmap_metadata.json",
    "silhouette_summary": "silhouette_summary_metadata.json",
    "integration_delay": "integration_delay_metadata.json",
    "inter_model_agreement": "inter_model_agreement_metadata.json",
}
GENERATOR_PATHS = {
    "global_metrics": [
        "scripts/figures/generate_global_metrics_figures.py",
    ],
    "silhouette_heatmaps": [
        "scripts/figures/generate_silhouette_heatmaps.py",
    ],
    "silhouette_summary": [
        "scripts/figures/generate_silhouette_summary_figures.py",
    ],
    "integration_delay": [
        "scripts/analysis/build_integration_delay_figure_data.py",
        "scripts/figures/generate_integration_delay_figures.py",
    ],
    "inter_model_agreement": [
        "scripts/analysis/build_inter_model_agreement_figure_data.py",
        "scripts/figures/generate_inter_model_agreement_figures.py",
    ],
}


def run_python(
    script: str,
    *arguments: str,
    env: dict[str, str] | None = None,
) -> None:
    command = [sys.executable, str(PROJECT_DIR / script), *arguments]
    subprocess.run(
        command,
        cwd=PROJECT_DIR,
        env=env,
        check=True,
    )


def collect_source() -> pd.DataFrame:
    run_python("scripts/pipeline/collect_topic_modeling_results.py")
    if not COLLECTED_SOURCE.is_file():
        raise FileNotFoundError(
            f"Collector did not write {COLLECTED_SOURCE}"
        )
    source = canonicalize_source_paths(
        pd.read_csv(COLLECTED_SOURCE),
        project_dir=PROJECT_DIR,
    )
    validate_final_source(
        source,
        require_run_files=True,
        project_dir=PROJECT_DIR,
    )
    return source.sort_values("config_id", kind="stable").reset_index(drop=True)


def canonicalize_metadata_paths(
    value: Any,
    *,
    staging_root: Path,
) -> Any:
    if isinstance(value, dict):
        return {
            key: canonicalize_metadata_paths(item, staging_root=staging_root)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [
            canonicalize_metadata_paths(item, staging_root=staging_root)
            for item in value
        ]
    if isinstance(value, str):
        replacements = [
            str(staging_root.resolve()),
            project_relative_path(staging_root, PROJECT_DIR),
        ]
        result = value
        for prefix in replacements:
            result = result.replace(prefix, "results/final_540")
        return result
    return value


def family_inventory(staging_root: Path, family: str) -> list[str]:
    paths = []
    for directory in (
        staging_root / "figure_data" / family,
        staging_root / "figures" / family,
    ):
        if directory.exists():
            for path in directory.rglob("*"):
                if path.is_file():
                    relative = path.relative_to(staging_root)
                    paths.append(
                        (Path("results/final_540") / relative).as_posix()
                    )
    return sorted(paths)


def enrich_metadata(
    staging_root: Path,
    source_path: Path,
    source: pd.DataFrame,
    validation: dict[str, Any],
    *,
    code_source_commit: str,
) -> None:
    fingerprint = sha256_file(source_path)
    generation_time = utc_now()

    for family in FAMILIES:
        metadata_path = (
            staging_root
            / "figure_data"
            / family
            / METADATA_FILENAMES[family]
        )
        payload: dict[str, Any] = {}
        if metadata_path.is_file():
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        payload = canonicalize_metadata_paths(
            payload,
            staging_root=staging_root,
        )
        for obsolete in (
            "git_commit",
            "project_relative_source_path",
            "source_summary_sha256",
        ):
            payload.pop(obsolete, None)
        checksums = payload.get("source_checksums_sha256")
        if isinstance(checksums, dict):
            checksums.pop("topic_modeling_all_runs_summary.csv", None)
            checksums[CANONICAL_SOURCE_RELATIVE.as_posix()] = fingerprint
        payload.update(
            {
                "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
                "canonical_source_path": (
                    CANONICAL_SOURCE_RELATIVE.as_posix()
                ),
                "canonical_source_sha256": fingerprint,
                "canonical_source_sha256_semantics": (
                    CANONICAL_SOURCE_SHA256_SEMANTICS
                ),
                "code_source_commit": code_source_commit,
                "code_source_commit_semantics": (
                    CODE_SOURCE_COMMIT_SEMANTICS
                ),
                "validated_configuration_count": EXPECTED_CONFIGURATIONS,
                "selected_run_count": EXPECTED_CONFIGURATIONS,
                "parameter_domains": {
                    "topics": validation["topics"],
                    "models": validation["models"],
                    "umap_dimensions": validation["umap_dimensions"],
                    "alignment_thresholds": validation[
                        "alignment_thresholds"
                    ],
                    "hdbscan_min_cluster_sizes": validation[
                        "hdbscan_min_cluster_sizes"
                    ],
                },
                "generating_scripts": GENERATOR_PATHS[family],
                "output_file_inventory": family_inventory(
                    staging_root,
                    family,
                ),
                "generation_time_utc": generation_time,
            }
        )
        payload.setdefault(
            "selected_per_run_input_files",
            (
                EXPECTED_CONFIGURATIONS
                if family in {"integration_delay", "inter_model_agreement"}
                else 0
            ),
        )
        write_json(metadata_path, payload)

    observed = set()
    for family in FAMILIES:
        path = (
            staging_root
            / "figure_data"
            / family
            / METADATA_FILENAMES[family]
        )
        payload = json.loads(path.read_text(encoding="utf-8"))
        observed.add(payload.get("canonical_source_sha256"))
    if observed != {fingerprint}:
        raise ValueError(
            "Final families do not share one source summary fingerprint: "
            f"{sorted(observed)}"
        )

    summary_metadata_path = (
        staging_root / "summaries/generation_metadata.json"
    )
    if summary_metadata_path.is_file():
        summary_metadata = json.loads(
            summary_metadata_path.read_text(encoding="utf-8")
        )
        summary_metadata = canonicalize_metadata_paths(
            summary_metadata,
            staging_root=staging_root,
        )
        summary_metadata["source_file"] = (
            CANONICAL_SOURCE_RELATIVE.as_posix()
        )
        summary_metadata["source_sha256"] = fingerprint
        write_json(summary_metadata_path, summary_metadata)


def validate_final_provenance(
    staging_root: Path,
    source_path: Path,
    *,
    expected_code_source_commit: str | None = None,
) -> None:
    fingerprint = sha256_file(source_path)
    observed_hashes: set[str | None] = set()
    observed_commits: set[str | None] = set()
    for family in FAMILIES:
        metadata_path = (
            staging_root
            / "figure_data"
            / family
            / METADATA_FILENAMES[family]
        )
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        obsolete = {
            "git_commit",
            "project_relative_source_path",
            "source_summary_sha256",
        } & set(payload)
        if obsolete:
            raise ValueError(
                f"{metadata_path} contains obsolete provenance fields: "
                f"{sorted(obsolete)}"
            )
        expected_values = {
            "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
            "canonical_source_path": CANONICAL_SOURCE_RELATIVE.as_posix(),
            "canonical_source_sha256": fingerprint,
            "canonical_source_sha256_semantics": (
                CANONICAL_SOURCE_SHA256_SEMANTICS
            ),
            "code_source_commit_semantics": (
                CODE_SOURCE_COMMIT_SEMANTICS
            ),
            "validated_configuration_count": EXPECTED_CONFIGURATIONS,
            "selected_run_count": EXPECTED_CONFIGURATIONS,
        }
        for key, expected in expected_values.items():
            if payload.get(key) != expected:
                raise ValueError(
                    f"{metadata_path} {key} mismatch: "
                    f"{payload.get(key)!r} != {expected!r}"
                )
        checksums = payload.get("source_checksums_sha256")
        if isinstance(checksums, dict):
            if "topic_modeling_all_runs_summary.csv" in checksums:
                raise ValueError(
                    f"{metadata_path} retains an archived source checksum"
                )
            if (
                checksums.get(CANONICAL_SOURCE_RELATIVE.as_posix())
                != fingerprint
            ):
                raise ValueError(
                    f"{metadata_path} nested source checksum does not match "
                    "the canonical source"
                )
        commit = payload.get("code_source_commit")
        if not isinstance(commit, str) or not FULL_SHA_PATTERN.fullmatch(
            commit
        ):
            raise ValueError(
                f"{metadata_path} has no full code_source_commit"
            )
        if commit == "abe932adf782febf42ae0291efdcd006392f90b3":
            raise ValueError(
                f"{metadata_path} retains obsolete abe932a provenance"
            )
        if (
            expected_code_source_commit is not None
            and commit != expected_code_source_commit
        ):
            raise ValueError(
                f"{metadata_path} has stale or foreign code provenance: "
                f"{commit} != {expected_code_source_commit}"
            )
        observed_hashes.add(payload.get("canonical_source_sha256"))
        observed_commits.add(commit)

    if observed_hashes != {fingerprint}:
        raise ValueError(
            "The five figure families do not share the canonical source hash"
        )
    if expected_code_source_commit is not None and observed_commits != {
        expected_code_source_commit
    }:
        raise ValueError(
            "Fresh figure families do not share one code source commit"
        )

    summary_metadata_path = (
        staging_root / "summaries/generation_metadata.json"
    )
    summary_metadata = json.loads(
        summary_metadata_path.read_text(encoding="utf-8")
    )
    if (
        summary_metadata.get("source_file")
        != CANONICAL_SOURCE_RELATIVE.as_posix()
        or summary_metadata.get("source_sha256") != fingerprint
    ):
        raise ValueError(
            "Summary provenance does not match the canonical source"
        )

    screening_audit = validate_screening(
        staging_root / "weak_signal_screening",
        source_path=source_path,
        project=PROJECT_DIR,
        expected_code_source_commit=expected_code_source_commit,
    )
    if screening_audit["canonical_source_sha256"] != fingerprint:
        raise ValueError(
            "Screening provenance does not match the canonical source"
        )


def validate_tabular_files(staging_root: Path) -> None:
    roots = [
        staging_root / "source_data",
        staging_root / "figure_data",
        staging_root / "summaries",
        staging_root / "weak_signal_screening",
    ]
    for root in roots:
        for path in sorted(root.rglob("*.csv")):
            try:
                pd.read_csv(path)
            except Exception as exc:
                raise ValueError(f"Could not parse generated CSV {path}") from exc
        for path in sorted(root.rglob("*.json")):
            try:
                json.loads(path.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(
                    f"Could not parse generated JSON {path}"
                ) from exc


def validate_figure_files(staging_root: Path) -> None:
    def validate_png(path: Path) -> None:
        with path.open("rb") as handle:
            if handle.read(8) != b"\x89PNG\r\n\x1a\n":
                raise ValueError(f"Invalid PNG signature: {path}")
            saw_iend = False
            while True:
                raw_length = handle.read(4)
                if len(raw_length) != 4:
                    break
                length = int.from_bytes(raw_length, "big")
                chunk_type = handle.read(4)
                chunk_data = handle.read(length)
                raw_crc = handle.read(4)
                if (
                    len(chunk_type) != 4
                    or len(chunk_data) != length
                    or len(raw_crc) != 4
                ):
                    raise ValueError(f"Truncated PNG chunk: {path}")
                expected_crc = int.from_bytes(raw_crc, "big")
                observed_crc = zlib.crc32(chunk_type)
                observed_crc = zlib.crc32(
                    chunk_data,
                    observed_crc,
                ) & 0xFFFFFFFF
                if observed_crc != expected_crc:
                    raise ValueError(f"Invalid PNG chunk checksum: {path}")
                if chunk_type == b"IEND":
                    saw_iend = True
                    if length != 0 or handle.read(1):
                        raise ValueError(
                            f"Invalid data after PNG IEND chunk: {path}"
                        )
                    break
            if not saw_iend:
                raise ValueError(f"PNG has no complete IEND chunk: {path}")

    def validate_pdf(path: Path) -> None:
        payload = path.read_bytes()
        if not payload.startswith(b"%PDF-"):
            raise ValueError(f"Invalid PDF signature: {path}")
        stripped = payload.rstrip()
        if (
            not stripped.endswith(b"%%EOF")
            or b"startxref" not in stripped[-2048:]
            or b"trailer" not in payload
        ):
            raise ValueError(f"Incomplete PDF structure: {path}")

    total_png = 0
    total_pdf = 0
    for family, expected in EXPECTED_FIGURES.items():
        png_dir = staging_root / "figures" / family / "png"
        pdf_dir = staging_root / "figures" / family / "pdf"
        pngs = sorted(png_dir.glob("*.png"))
        pdfs = sorted(pdf_dir.glob("*.pdf"))
        if len(pngs) != expected or len(pdfs) != expected:
            raise ValueError(
                f"{family}: expected {expected} PNG and PDF files, found "
                f"{len(pngs)} PNG and {len(pdfs)} PDF"
            )
        if {path.stem for path in pngs} != {path.stem for path in pdfs}:
            raise ValueError(f"{family}: PNG/PDF stems do not match")

        for path in pngs:
            if path.stat().st_size == 0:
                raise ValueError(f"Generated PNG is empty: {path}")
            validate_png(path)
        for path in pdfs:
            if path.stat().st_size == 0:
                raise ValueError(f"Generated PDF is empty: {path}")
            validate_pdf(path)
        total_png += len(pngs)
        total_pdf += len(pdfs)

    if total_png != 44 or total_pdf != 44:
        raise ValueError(
            f"Expected final inventory 44 PNG/44 PDF, found "
            f"{total_png} PNG/{total_pdf} PDF"
        )


def promote(staging_root: Path, final_root: Path) -> None:
    backup_root = Path(
        tempfile.mkdtemp(
            prefix=".final_540_backup_",
            dir=final_root.parent,
        )
    )
    moved_targets: list[str] = []
    backed_up: list[str] = []
    try:
        final_root.mkdir(parents=True, exist_ok=True)
        for name in PUBLISH_DIRECTORIES:
            staged = staging_root / name
            target = final_root / name
            backup = backup_root / name
            if not staged.is_dir():
                raise FileNotFoundError(
                    f"Staged publish directory is missing: {staged}"
                )
            if target.exists():
                target.rename(backup)
                backed_up.append(name)
            staged.rename(target)
            moved_targets.append(name)
    except Exception:
        for name in reversed(moved_targets):
            target = final_root / name
            staged = staging_root / name
            if target.exists() and not staged.exists():
                target.rename(staged)
        for name in reversed(backed_up):
            backup = backup_root / name
            target = final_root / name
            if backup.exists() and not target.exists():
                backup.rename(target)
        raise
    else:
        shutil.rmtree(backup_root)


def build(*, publish: bool = True, keep_staging: bool = False) -> Path:
    source = collect_source()
    code_source_commit = git_commit(PROJECT_DIR)
    if (
        code_source_commit is None
        or not FULL_SHA_PATTERN.fullmatch(code_source_commit)
    ):
        raise ValueError(
            "Final artifact generation requires a full committed code "
            "source revision."
        )
    results_dir = PROJECT_DIR / "results"
    staging_root = Path(
        tempfile.mkdtemp(
            prefix=".final_540_staging_",
            dir=results_dir,
        )
    )
    try:
        canonical_source = (
            staging_root
            / "source_data"
            / "topic_modeling_configurations_540.csv"
        )
        canonical_source.parent.mkdir(parents=True, exist_ok=True)
        source.to_csv(canonical_source, index=False)
        validation = validate_final_source(
            pd.read_csv(canonical_source),
            require_run_files=True,
            project_dir=PROJECT_DIR,
        )

        run_python(
            "scripts/analysis/build_integration_delay_figure_data.py",
            "--source",
            str(canonical_source),
            "--output-dir",
            str(staging_root / "figure_data/integration_delay"),
        )
        run_python(
            "scripts/analysis/build_inter_model_agreement_figure_data.py",
            "--source",
            str(canonical_source),
            "--output-dir",
            str(staging_root / "figure_data/inter_model_agreement"),
        )
        run_python(
            "scripts/analysis/generate_final_summaries.py",
            "--source",
            str(canonical_source),
            "--output-dir",
            str(staging_root / "summaries"),
        )
        run_python(
            "scripts/screening/generate_weak_signal_candidate_listing.py",
            "--project",
            str(PROJECT_DIR),
            "--source",
            str(canonical_source),
            "--output",
            str(staging_root / "weak_signal_screening"),
            "--code-source-commit",
            code_source_commit,
        )

        figure_env = os.environ.copy()
        figure_env["FINAL_540_ROOT"] = str(staging_root)
        for script in (
            "scripts/figures/generate_silhouette_heatmaps.py",
            "scripts/figures/generate_silhouette_summary_figures.py",
            "scripts/figures/generate_integration_delay_figures.py",
            "scripts/figures/generate_inter_model_agreement_figures.py",
            "scripts/figures/generate_global_metrics_figures.py",
        ):
            run_python(script, env=figure_env)

        enrich_metadata(
            staging_root,
            canonical_source,
            source,
            validation,
            code_source_commit=code_source_commit,
        )
        validate_tabular_files(staging_root)
        validate_figure_files(staging_root)
        validate_final_provenance(
            staging_root,
            canonical_source,
            expected_code_source_commit=code_source_commit,
        )

        if publish:
            promote(staging_root, FINAL_ROOT)
            if staging_root.exists():
                shutil.rmtree(staging_root)
            print(
                "Published validated final artifacts from one 540-run "
                f"source fingerprint: "
                f"{sha256_file(FINAL_ROOT / 'source_data' / canonical_source.name)}"
            )
            return FINAL_ROOT

        print(f"Validated staging tree without publishing: {staging_root}")
        return staging_root
    except Exception:
        if staging_root.exists() and not keep_staging:
            shutil.rmtree(staging_root)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Collect 540 runs, rebuild all final data and figures in a "
            "staging tree, validate them, then publish rollback-safely."
        )
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Build and validate a staging tree without publishing it.",
    )
    parser.add_argument(
        "--keep-staging-on-failure",
        action="store_true",
    )
    args = parser.parse_args()
    build(
        publish=not args.validate_only,
        keep_staging=args.keep_staging_on_failure,
    )


if __name__ == "__main__":
    main()
