from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from scripts.lib.common import PROJECT_DIR


EXPECTED_CONFIGURATIONS = 540
EXPECTED_CONFIG_IDS = set(range(EXPECTED_CONFIGURATIONS))
EXPECTED_TOPICS = {
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
}
EXPECTED_DIMENSIONS = {2, 5, 10, 20, 30}
EXPECTED_ALIGNMENTS = {0.5, 0.7}
EXPECTED_HDBSCAN_PAIRS = {(5, 5), (10, 10)}
EXPECTED_MODELS = 9

CONFIGURATION_KEY = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
]

TAXONOMY_CASES = [
    "TOAfirst",
    "TOAlate",
    "TODlate",
    "Tfirst",
    "Tlate",
    "Orecent",
    "Oold",
]
TAXONOMY_COLUMNS = [f"n_{case}" for case in TAXONOMY_CASES]

REQUIRED_SOURCE_COLUMNS = set(
    CONFIGURATION_KEY
    + TAXONOMY_COLUMNS
    + [
        "config_id",
        "topic_id",
        "model_id",
        "n_articles",
        "n_final_clusters",
        "n_final_outliers",
        "final_noise_ratio",
        "n_global_topics",
        "theta_integrat_p90",
        "n_outlier_phase_documents",
        "n_integrated_outliers",
        "silhouette_sampled_final_window",
        "run_output_dir",
        "summary_path",
    ]
)

REQUIRED_RUN_FILES = (
    "topic_modeling_summary.csv",
    "topic_modeling_summary.json",
    "integration_delays.parquet",
    "document_trajectories.parquet",
    "topic_lineages.parquet",
    "window_summaries.csv",
)

PATH_COLUMNS = (
    "input_dataset_path",
    "embedding_output_dir",
    "run_output_dir",
    "summary_path",
)

FULL_SHA_PATTERN = re.compile(r"^[0-9a-f]{40}$")
PROVENANCE_SCHEMA_VERSION = 2
CANONICAL_SOURCE_SHA256_SEMANTICS = (
    "SHA-256 of the exact canonical 540-row scientific source CSV consumed "
    "by the builder."
)
CODE_SOURCE_COMMIT_SEMANTICS = (
    "Full Git commit containing the committed builder and validator code used "
    "for generation. Generated artifacts may be committed in a later commit."
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def git_commit(project_dir: Path = PROJECT_DIR) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=project_dir,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    value = result.stdout.strip()
    return value or None


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def resolve_project_path(
    value: str | os.PathLike[str],
    project_dir: Path = PROJECT_DIR,
) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = project_dir / path
    return path.expanduser().resolve()


def project_relative_path(
    value: str | os.PathLike[str],
    project_dir: Path = PROJECT_DIR,
) -> str:
    path = Path(value)
    if not path.is_absolute():
        return path.as_posix()
    return Path(os.path.relpath(path, project_dir)).as_posix()


def canonicalize_source_paths(
    frame: pd.DataFrame,
    project_dir: Path = PROJECT_DIR,
) -> pd.DataFrame:
    result = frame.copy()
    for column in PATH_COLUMNS:
        if column in result.columns:
            result[column] = result[column].map(
                lambda value: (
                    project_relative_path(str(value), project_dir)
                    if pd.notna(value) and str(value).strip()
                    else value
                )
            )
    return result


def validate_canonical_configuration_mapping(
    frame: pd.DataFrame,
    *,
    project_dir: Path = PROJECT_DIR,
    grid_path: Path | None = None,
) -> None:
    """Verify that every scientific key maps to its canonical ID.

    Configuration IDs are provenance identifiers, not row positions.  This
    check deliberately joins on the stable scientific key so reordered source
    rows cannot alter the mapping and legacy reused IDs cannot pass.
    """

    expected_path = (
        grid_path
        if grid_path is not None
        else project_dir / "configs/experiment_grid.csv"
    )
    if not expected_path.is_file():
        raise FileNotFoundError(
            f"Canonical experiment grid is missing: {expected_path}"
        )
    expected = pd.read_csv(expected_path)
    required = {"config_id", *CONFIGURATION_KEY}
    for label, candidate in (
        ("final source", frame),
        ("canonical experiment grid", expected),
    ):
        missing = sorted(required - set(candidate.columns))
        if missing:
            raise ValueError(f"{label} is missing mapping columns: {missing}")
        if candidate.duplicated(CONFIGURATION_KEY).any():
            raise ValueError(
                f"{label} contains duplicate scientific configuration keys"
            )

    scientific = frame[list(required)].copy()
    canonical = expected[list(required)].copy()
    integer_columns = (
        "config_id",
        "umap_dim",
        "hdbscan_min_cluster_size",
        "hdbscan_min_samples",
    )
    for candidate in (scientific, canonical):
        for column in integer_columns:
            values = pd.to_numeric(candidate[column], errors="coerce")
            if values.isna().any() or not np.allclose(
                values,
                np.round(values),
                rtol=0,
                atol=0,
            ):
                raise ValueError(
                    f"Invalid integer values in mapping column {column}"
                )
            candidate[column] = values.astype(int)
        candidate["alignment_threshold"] = pd.to_numeric(
            candidate["alignment_threshold"],
            errors="coerce",
        )
        if candidate["alignment_threshold"].isna().any():
            raise ValueError(
                "Invalid alignment_threshold values in configuration mapping"
            )
        for column in ("topic_slug", "model_slug"):
            candidate[column] = candidate[column].astype(str)

    merged = scientific.merge(
        canonical,
        on=CONFIGURATION_KEY,
        how="outer",
        suffixes=("_source", "_canonical"),
        indicator=True,
        validate="one_to_one",
    )
    foreign = merged[merged["_merge"] == "left_only"]
    missing = merged[merged["_merge"] == "right_only"]
    matched = merged[merged["_merge"] == "both"]
    mismatched = matched[
        matched["config_id_source"] != matched["config_id_canonical"]
    ]
    if not foreign.empty or not missing.empty or not mismatched.empty:
        mismatch_preview = mismatched[
            [
                *CONFIGURATION_KEY,
                "config_id_source",
                "config_id_canonical",
            ]
        ].head(10)
        raise ValueError(
            "Canonical configuration mapping mismatch: "
            f"foreign={len(foreign)}, missing={len(missing)}, "
            f"wrong_ids={len(mismatched)}"
            + (
                "\n" + mismatch_preview.to_string(index=False)
                if not mismatch_preview.empty
                else ""
            )
        )


def _numeric_set(series: pd.Series, integer: bool = False) -> set:
    values = pd.to_numeric(series, errors="coerce")
    if values.isna().any():
        raise ValueError(f"Non-numeric values found in column {series.name}")
    if integer:
        if not np.allclose(values, np.round(values), rtol=0, atol=0):
            raise ValueError(f"Non-integer values found in column {series.name}")
        return set(values.astype(int))
    return set(values.astype(float))


def validate_final_source(
    frame: pd.DataFrame,
    *,
    require_run_files: bool = False,
    project_dir: Path = PROJECT_DIR,
    verify_canonical_mapping: bool = True,
) -> dict[str, Any]:
    missing_columns = sorted(REQUIRED_SOURCE_COLUMNS - set(frame.columns))
    if missing_columns:
        raise ValueError(
            "Final source is missing required columns: "
            + ", ".join(missing_columns)
        )

    errors: list[str] = []
    if len(frame) != EXPECTED_CONFIGURATIONS:
        errors.append(
            f"row count is {len(frame)}, expected {EXPECTED_CONFIGURATIONS}"
        )

    try:
        config_ids = _numeric_set(frame["config_id"], integer=True)
        if config_ids != EXPECTED_CONFIG_IDS:
            missing = sorted(EXPECTED_CONFIG_IDS - config_ids)
            unexpected = sorted(config_ids - EXPECTED_CONFIG_IDS)
            errors.append(
                f"config_id coverage mismatch; missing={missing[:20]}, "
                f"unexpected={unexpected[:20]}"
            )
    except ValueError as exc:
        errors.append(str(exc))

    numeric_ids = pd.to_numeric(frame["config_id"], errors="coerce")
    if numeric_ids.duplicated().any():
        duplicates = sorted(
            numeric_ids[numeric_ids.duplicated(keep=False)]
            .dropna()
            .astype(int)
            .unique()
            .tolist()
        )
        errors.append(f"duplicate config_id values: {duplicates[:20]}")

    if frame.duplicated(CONFIGURATION_KEY).any():
        errors.append("duplicate full-grid configuration keys")
    if frame[CONFIGURATION_KEY].isna().any().any():
        errors.append("missing values in full-grid configuration keys")

    if set(frame["topic_slug"].astype(str)) != EXPECTED_TOPICS:
        errors.append(
            "topic domain mismatch: "
            f"{sorted(frame['topic_slug'].astype(str).unique())}"
        )
    if frame["model_slug"].nunique() != EXPECTED_MODELS:
        errors.append(
            f"model count is {frame['model_slug'].nunique()}, "
            f"expected {EXPECTED_MODELS}"
        )

    try:
        if _numeric_set(frame["umap_dim"], integer=True) != EXPECTED_DIMENSIONS:
            errors.append(
                f"UMAP dimensions mismatch: "
                f"{sorted(_numeric_set(frame['umap_dim'], integer=True))}"
            )
        if _numeric_set(frame["alignment_threshold"]) != EXPECTED_ALIGNMENTS:
            errors.append(
                "alignment thresholds mismatch: "
                f"{sorted(_numeric_set(frame['alignment_threshold']))}"
            )
    except ValueError as exc:
        errors.append(str(exc))

    hdbscan_size = pd.to_numeric(
        frame["hdbscan_min_cluster_size"],
        errors="coerce",
    )
    hdbscan_samples = pd.to_numeric(
        frame["hdbscan_min_samples"],
        errors="coerce",
    )
    if hdbscan_size.isna().any() or hdbscan_samples.isna().any():
        errors.append("non-numeric HDBSCAN parameter values")
    else:
        pairs = set(
            zip(
                hdbscan_size.astype(int),
                hdbscan_samples.astype(int),
            )
        )
        if pairs != EXPECTED_HDBSCAN_PAIRS:
            errors.append(
                f"HDBSCAN parameter pairs mismatch: {sorted(pairs)}"
            )

    topic_counts = frame.groupby("topic_slug").size().to_dict()
    if set(topic_counts.values()) != {180} or len(topic_counts) != 3:
        errors.append(f"expected 180 configurations per topic: {topic_counts}")

    taxonomy = frame[TAXONOMY_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )
    articles = pd.to_numeric(frame["n_articles"], errors="coerce")
    if taxonomy.isna().any().any() or articles.isna().any():
        errors.append("non-numeric taxonomy or n_articles values")
    elif not taxonomy.sum(axis=1).eq(articles).all():
        errors.append("seven taxonomy counts do not partition n_articles")

    integrated = (
        pd.to_numeric(frame["n_TOAfirst"], errors="coerce")
        + pd.to_numeric(frame["n_TOAlate"], errors="coerce")
        + pd.to_numeric(frame["n_TODlate"], errors="coerce")
    )
    reported_integrated = pd.to_numeric(
        frame["n_integrated_outliers"],
        errors="coerce",
    )
    if not integrated.eq(reported_integrated).all():
        errors.append(
            "n_integrated_outliers does not equal "
            "n_TOAfirst + n_TOAlate + n_TODlate"
        )

    final_outliers = pd.to_numeric(
        frame["n_final_outliers"],
        errors="coerce",
    )
    noise = pd.to_numeric(frame["final_noise_ratio"], errors="coerce")
    expected_noise = final_outliers / articles
    if not np.allclose(
        expected_noise,
        noise,
        rtol=0,
        atol=1e-12,
        equal_nan=False,
    ):
        errors.append(
            "final_noise_ratio does not equal n_final_outliers / n_articles"
        )
    if not noise.between(0, 1).all():
        errors.append("final_noise_ratio values fall outside [0, 1]")

    silhouette = pd.to_numeric(
        frame["silhouette_sampled_final_window"],
        errors="coerce",
    )
    if silhouette.isna().any() or not silhouette.between(-1, 1).all():
        errors.append("silhouette values are missing or outside [-1, 1]")

    if "model_revision" in frame.columns:
        if frame["model_revision"].isna().any():
            errors.append("model_revision contains missing values")
        invalid = sorted(
            {
                str(value)
                for value in frame["model_revision"].dropna()
                if not FULL_SHA_PATTERN.fullmatch(str(value))
            }
        )
        if invalid:
            errors.append(
                "model_revision contains non-immutable revisions: "
                f"{invalid[:5]}"
            )
        revisions_per_model = (
            frame.groupby("model_slug")["model_revision"].nunique().to_dict()
        )
        if any(count != 1 for count in revisions_per_model.values()):
            errors.append(
                "each model_slug must map to exactly one model_revision: "
                f"{revisions_per_model}"
            )
        if "embedding_model_revision_resolved" in frame.columns:
            requested = frame["model_revision"].astype(str)
            resolved = frame[
                "embedding_model_revision_resolved"
            ].astype(str)
            if not requested.eq(resolved).all():
                errors.append(
                    "resolved embedding revisions do not match requested "
                    "model_revision values"
                )

    if not errors and verify_canonical_mapping:
        try:
            validate_canonical_configuration_mapping(
                frame,
                project_dir=project_dir,
            )
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))

    run_dirs: list[Path] = []
    if require_run_files and not errors:
        run_dirs = validate_run_files(frame, project_dir=project_dir)

    if errors:
        raise ValueError("Final 540 source validation failed: " + "; ".join(errors))

    return {
        "rows": int(len(frame)),
        "unique_configuration_keys": int(
            frame[CONFIGURATION_KEY].drop_duplicates().shape[0]
        ),
        "config_id_min": int(numeric_ids.min()),
        "config_id_max": int(numeric_ids.max()),
        "topics": sorted(EXPECTED_TOPICS),
        "models": sorted(frame["model_slug"].astype(str).unique()),
        "umap_dimensions": sorted(EXPECTED_DIMENSIONS),
        "alignment_thresholds": sorted(EXPECTED_ALIGNMENTS),
        "hdbscan_min_cluster_sizes": sorted(
            {pair[0] for pair in EXPECTED_HDBSCAN_PAIRS}
        ),
        "selected_run_count": (
            len(run_dirs) if require_run_files else EXPECTED_CONFIGURATIONS
        ),
    }


def validate_run_files(
    frame: pd.DataFrame,
    *,
    project_dir: Path = PROJECT_DIR,
    required_files: Iterable[str] = REQUIRED_RUN_FILES,
) -> list[Path]:
    allowed_outputs_roots = [
        (project_dir / "outputs" / "runs").resolve(),
    ]

    verified_root = os.environ.get("RUN_OUTPUT_ROOT_VERIFIED")
    if verified_root:
        allowed_outputs_roots.append(
            resolve_project_path(verified_root, project_dir)
        )

    run_dirs: list[Path] = []
    missing: list[str] = []

    for row in frame.sort_values("config_id").itertuples(index=False):
        run_dir = resolve_project_path(row.run_output_dir, project_dir)

        inside_allowed_root = False
        for outputs_root in allowed_outputs_roots:
            try:
                run_dir.relative_to(outputs_root)
                inside_allowed_root = True
                break
            except ValueError:
                pass

        if not inside_allowed_root:
            allowed = ", ".join(str(root) for root in allowed_outputs_roots)
            raise ValueError(
                f"config_id={int(row.config_id)} run_output_dir is outside "
                f"the allowed run trees ({allowed}): {run_dir}"
            )

        for filename in required_files:
            path = run_dir / filename
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(
                    f"config_id={int(row.config_id)}:{path}"
                )

        summary_path = resolve_project_path(row.summary_path, project_dir)
        if summary_path != run_dir / "topic_modeling_summary.csv":
            raise ValueError(
                f"config_id={int(row.config_id)} summary_path does not match "
                f"run_output_dir: {summary_path}"
            )
        run_dirs.append(run_dir)

    if missing:
        preview = "; ".join(missing[:20])
        raise FileNotFoundError(
            f"Required outputs are missing for {len(missing)} run/file "
            f"combinations: {preview}"
        )
    if len(set(run_dirs)) != EXPECTED_CONFIGURATIONS:
        raise ValueError(
            "Expected 540 distinct run_output_dir values in the final source"
        )
    return run_dirs


def select_best_integration_configs(frame: pd.DataFrame) -> pd.DataFrame:
    candidates = frame[
        (pd.to_numeric(frame["n_final_clusters"], errors="coerce") >= 5)
        & (
            pd.to_numeric(frame["final_noise_ratio"], errors="coerce")
            <= 0.80
        )
    ].copy()
    if candidates.empty:
        candidates = frame.copy()

    candidates["rank_score"] = (
        pd.to_numeric(
            candidates["final_noise_ratio"],
            errors="coerce",
        ).fillna(1)
        - 0.01
        * pd.to_numeric(
            candidates["n_final_clusters"],
            errors="coerce",
        ).fillna(0)
        - pd.to_numeric(
            candidates["silhouette_sampled_final_window"],
            errors="coerce",
        ).fillna(0)
    )
    best = (
        candidates.sort_values(
            ["topic_slug", "rank_score", "config_id"],
            ascending=[True, True, True],
            kind="stable",
        )
        .groupby("topic_slug", sort=False, as_index=False)
        .head(5)
        .copy()
    )
    counts = best.groupby("topic_slug").size().to_dict()
    if len(best) != 15 or counts != {
        topic: 5 for topic in sorted(EXPECTED_TOPICS)
    }:
        raise ValueError(
            f"Best integration selection must contain 5 rows per topic: {counts}"
        )
    return best
