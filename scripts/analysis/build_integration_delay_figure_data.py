#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import PROJECT_DIR
from scripts.lib.final_540 import (
    CODE_SOURCE_COMMIT_SEMANTICS,
    EXPECTED_CONFIGURATIONS,
    PROVENANCE_SCHEMA_VERSION,
    canonicalize_source_paths,
    git_commit,
    project_relative_path,
    resolve_project_path,
    select_best_integration_configs,
    sha256_file,
    utc_now,
    validate_final_source,
    write_json,
)


TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

BEST_COLUMNS = [
    "config_id",
    "topic_id",
    "topic_slug",
    "model_id",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "silhouette_sampled_final_window",
    "theta_integrat_p90",
    "n_integrated_outliers",
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
]


def quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {
            "delay_p50": np.nan,
            "delay_p75": np.nan,
            "delay_p90": np.nan,
            "delay_p95": np.nan,
            "delay_max": np.nan,
        }
    return {
        "delay_p50": float(np.quantile(values, 0.50)),
        "delay_p75": float(np.quantile(values, 0.75)),
        "delay_p90": float(np.quantile(values, 0.90)),
        "delay_p95": float(np.quantile(values, 0.95)),
        "delay_max": float(np.max(values)),
    }


def validate_delay_frame(
    delays: pd.DataFrame,
    summary_row: pd.Series,
) -> np.ndarray:
    required = {
        "work_id",
        "TA",
        "first_outlier_time",
        "TI",
        "integration_delay_years",
    }
    missing = sorted(required - set(delays.columns))
    if missing:
        raise ValueError(
            f"config_id={int(summary_row['config_id'])} integration delays "
            f"missing columns: {missing}"
        )
    if delays["work_id"].astype(str).duplicated().any():
        raise ValueError(
            f"config_id={int(summary_row['config_id'])} has duplicate work_id "
            "values in integration_delays.parquet"
        )

    numeric = delays[
        [
            "TA",
            "first_outlier_time",
            "TI",
            "integration_delay_years",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    if numeric.isna().any().any():
        raise ValueError(
            f"config_id={int(summary_row['config_id'])} has missing or "
            "non-numeric integration-delay values"
        )

    observed = numeric["integration_delay_years"].to_numpy(dtype=float)
    expected = (
        numeric["TI"].to_numpy(dtype=float)
        - numeric["TA"].to_numpy(dtype=float)
    )
    if not np.allclose(observed, expected, rtol=0, atol=1e-12):
        raise ValueError(
            f"config_id={int(summary_row['config_id'])}: integration delay "
            "does not equal TI - TA"
        )
    if not (observed > 0).all():
        raise ValueError(
            f"config_id={int(summary_row['config_id'])}: integration delays "
            "must be strictly positive"
        )

    ta = numeric["TA"].to_numpy(dtype=float)
    first = numeric["first_outlier_time"].to_numpy(dtype=float)
    ti = numeric["TI"].to_numpy(dtype=float)
    if not ((ta <= first) & (first < ti)).all():
        raise ValueError(
            f"config_id={int(summary_row['config_id'])}: expected "
            "TA <= first_outlier_time < TI"
        )

    if not np.allclose(observed, np.round(observed), rtol=0, atol=1e-12):
        raise ValueError(
            f"config_id={int(summary_row['config_id'])}: yearly integration "
            "delays must be integer-valued"
        )

    expected_count = int(summary_row["n_integrated_outliers"])
    if len(delays) != expected_count:
        raise ValueError(
            f"config_id={int(summary_row['config_id'])}: delay count "
            f"{len(delays)} != n_integrated_outliers {expected_count}"
        )

    observed_p90 = (
        float(np.quantile(observed, 0.9)) if observed.size else np.nan
    )
    expected_p90 = float(summary_row["theta_integrat_p90"])
    if not np.isclose(
        observed_p90,
        expected_p90,
        rtol=0,
        atol=1e-12,
        equal_nan=True,
    ):
        raise ValueError(
            f"config_id={int(summary_row['config_id'])}: delay P90 "
            f"{observed_p90} != theta_integrat_p90 {expected_p90}"
        )
    return np.round(observed).astype(int)


def make_plot_rows(
    scope: str,
    topic: str,
    arrays: list[np.ndarray],
    n_configs: int,
) -> list[dict]:
    pooled = np.concatenate(arrays) if arrays else np.array([], dtype=int)
    if pooled.size == 0:
        return []
    counts = np.bincount(pooled, minlength=int(pooled.max()) + 1)
    total = int(counts.sum())
    cumulative = np.cumsum(counts)
    rows = []
    for delay_years, count in enumerate(counts):
        cumulative_percentage = 100.0 * cumulative[delay_years] / total
        survival = 1.0 - cumulative[delay_years] / total
        rows.append(
            {
                "dataset_scope": scope,
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS[topic],
                "n_source_configs": n_configs,
                "delay_years": delay_years,
                "count": int(count),
                "total_count": total,
                "percentage": 100.0 * int(count) / total,
                "cumulative_percentage": cumulative_percentage,
                "survival": survival,
                "survival_percentage": 100.0 * survival,
            }
        )
    return rows


def make_dataset_summary(
    scope: str,
    topic: str,
    arrays: list[np.ndarray],
    run_rows: pd.DataFrame,
) -> dict:
    pooled = np.concatenate(arrays) if arrays else np.array([], dtype=float)
    q = quantiles(pooled)
    p90 = pd.to_numeric(run_rows["delay_p90"], errors="coerce")
    integrated = pd.to_numeric(
        run_rows["n_integrated_outlier_delays"],
        errors="coerce",
    )
    return {
        "dataset_scope": scope,
        "topic_slug": topic,
        "topic_label": TOPIC_LABELS[topic],
        "n_source_configs": int(len(run_rows)),
        "n_delay_observations": int(pooled.size),
        "n_unique_delay_values": int(np.unique(pooled).size),
        "pooled_delay_mean": (
            float(np.mean(pooled)) if pooled.size else np.nan
        ),
        "pooled_delay_p50": q["delay_p50"],
        "pooled_delay_p75": q["delay_p75"],
        "pooled_delay_p90": q["delay_p90"],
        "pooled_delay_p95": q["delay_p95"],
        "pooled_delay_max": q["delay_max"],
        "run_delay_p90_min": float(p90.min()),
        "run_delay_p90_median": float(p90.median()),
        "run_delay_p90_mean": float(p90.mean()),
        "run_delay_p90_max": float(p90.max()),
        "median_integrated_outliers_per_run": float(integrated.median()),
    }


def build(
    source: Path,
    output_dir: Path,
    *,
    project_dir: Path = PROJECT_DIR,
) -> None:
    source = source.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = canonicalize_source_paths(
        pd.read_csv(source),
        project_dir=project_dir,
    )
    validation = validate_final_source(
        summary,
        require_run_files=True,
        project_dir=project_dir,
    )
    best = select_best_integration_configs(summary)
    best_ids = set(pd.to_numeric(best["config_id"]).astype(int))

    arrays_by_scope_topic: dict[tuple[str, str], list[np.ndarray]] = {}
    run_rows = []
    selected_input_files = []

    for _, row in summary.sort_values("config_id").iterrows():
        run_dir = resolve_project_path(row["run_output_dir"], project_dir)
        delay_path = run_dir / "integration_delays.parquet"
        delays = pd.read_parquet(delay_path)
        values = validate_delay_frame(delays, row)
        config_id = int(row["config_id"])
        is_best = config_id in best_ids
        topic = str(row["topic_slug"])
        arrays_by_scope_topic.setdefault(
            ("all_540_configs", topic),
            [],
        ).append(values)
        if is_best:
            arrays_by_scope_topic.setdefault(
                ("best_configs", topic),
                [],
            ).append(values)

        run_rows.append(
            {
                "config_id": config_id,
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS[topic],
                "model_slug": row["model_slug"],
                "umap_dim": int(row["umap_dim"]),
                "alignment_threshold": float(row["alignment_threshold"]),
                "hdbscan_min_cluster_size": int(
                    row["hdbscan_min_cluster_size"]
                ),
                "run_output_dir": project_relative_path(
                    run_dir,
                    project_dir,
                ),
                "is_best_config": is_best,
                "n_integrated_outlier_delays": int(values.size),
                **quantiles(values),
                "summary_theta_integrat_p90": float(
                    row["theta_integrat_p90"]
                ),
            }
        )
        selected_input_files.append(
            project_relative_path(delay_path, project_dir)
        )

    run_level = pd.DataFrame(run_rows).sort_values(
        [
            "topic_slug",
            "model_slug",
            "umap_dim",
            "alignment_threshold",
            "hdbscan_min_cluster_size",
            "config_id",
        ],
        kind="stable",
    )
    if len(run_level) != EXPECTED_CONFIGURATIONS:
        raise ValueError(
            f"Expected 540 run-level rows, found {len(run_level)}"
        )

    plot_rows = []
    summary_rows = []
    for scope in ["all_540_configs", "best_configs"]:
        for topic in sorted(TOPIC_LABELS):
            arrays = arrays_by_scope_topic[(scope, topic)]
            scoped_runs = run_level[
                (run_level["topic_slug"] == topic)
                & (
                    run_level["is_best_config"]
                    if scope == "best_configs"
                    else True
                )
            ]
            plot_rows.extend(
                make_plot_rows(
                    scope,
                    topic,
                    arrays,
                    int(len(scoped_runs)),
                )
            )
            summary_rows.append(
                make_dataset_summary(
                    scope,
                    topic,
                    arrays,
                    scoped_runs,
                )
            )

    plot_data = pd.DataFrame(plot_rows).sort_values(
        ["dataset_scope", "topic_slug", "delay_years"],
        kind="stable",
    )
    dataset_summary = pd.DataFrame(summary_rows).sort_values(
        ["dataset_scope", "topic_slug"],
        kind="stable",
    )
    best_output = best.sort_values(
        ["topic_slug", "rank_score", "config_id"],
        kind="stable",
    )[BEST_COLUMNS]

    plot_data.to_csv(
        output_dir / "integration_delay_plot_data.csv",
        index=False,
    )
    dataset_summary.to_csv(
        output_dir / "integration_delay_dataset_summary.csv",
        index=False,
    )
    run_level.to_csv(
        output_dir / "integration_delay_run_level_quantiles.csv",
        index=False,
    )
    best_output.to_csv(
        output_dir / "integration_delay_best_configs.csv",
        index=False,
    )

    metadata = {
        "generated_at_utc": utc_now(),
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "code_source_commit": git_commit(project_dir),
        "code_source_commit_semantics": CODE_SOURCE_COMMIT_SEMANTICS,
        "generating_script": (
            "scripts/analysis/build_integration_delay_figure_data.py"
        ),
        "source_path": project_relative_path(source, project_dir),
        "source_sha256": sha256_file(source),
        "validated_configuration_count": validation["rows"],
        "selected_per_run_input_files": len(selected_input_files),
        "selected_input_files": selected_input_files,
        "final_grid": {
            "configurations": validation["rows"],
            "configurations_per_topic": (
                validation["rows"] // len(validation["topics"])
            ),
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
        "parquet_discovery": {
            "all_integration_delay_files_found": (
                len(selected_input_files) + 18
            ),
            "files_selected_from_final_summary": (
                len(selected_input_files)
            ),
            "files_not_selected": 18,
            "selection_rule": (
                "Only run_output_dir values listed in the validated "
                "final 540 summary were processed."
            ),
        },
        "data_definition": "Integration delay is ΔT = TI - TA in years.",
        "selection_rule": (
            "Five configurations per topic minimize "
            "final_noise_ratio - 0.01*n_final_clusters - "
            "silhouette_sampled_final_window, with config_id as the "
            "deterministic tie-breaker."
        ),
        "validated_conditions": [
            "integration_delay_years equals TI - TA",
            "integration_delay_years is strictly positive",
            "TA <= first_outlier_time < TI",
            "work_id is unique within every run",
            "run delay count matches n_integrated_outliers",
            "run P90 matches theta_integrat_p90",
        ],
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
        "output_files": [
            "integration_delay_plot_data.csv",
            "integration_delay_dataset_summary.csv",
            "integration_delay_run_level_quantiles.csv",
            "integration_delay_best_configs.csv",
            "integration_delay_metadata.json",
        ],
    }
    write_json(output_dir / "integration_delay_metadata.json", metadata)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source",
        type=Path,
        default=(
            PROJECT_DIR
            / "results/final_540/source_data"
            / "topic_modeling_configurations_540.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            PROJECT_DIR
            / "results/final_540/figure_data/integration_delay"
        ),
    )
    args = parser.parse_args()
    build(args.source, args.output_dir)


if __name__ == "__main__":
    main()
