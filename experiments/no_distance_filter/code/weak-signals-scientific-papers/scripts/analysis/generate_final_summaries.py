#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.final_540 import (
    EXPECTED_CONFIG_IDS,
    validate_final_source,
)


DEFAULT_SOURCE = Path(
    "results/final_540/source_data/"
    "topic_modeling_configurations_540.csv"
)

DEFAULT_OUTPUT = Path(
    "results/final_540/summaries"
)

CONFIGURATION_KEY = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
]

EXPECTED_TOPICS = {
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
}

EXPECTED_DIMENSIONS = {2, 5, 10, 20, 30}
EXPECTED_ALIGNMENT_THRESHOLDS = {0.5, 0.7}
EXPECTED_HDBSCAN_PAIRS = {(5, 5), (10, 10)}

CATEGORY_COLUMNS = [
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
]

SUMMARY_METRICS = [
    "silhouette_sampled_final_window",
    "final_noise_ratio",
    "n_final_clusters",
    "n_global_topics",
    "theta_integrat_p90",
    "n_integrated_outliers",
    "n_outlier_phase_documents",
    "seconds",
]

LOWER_IS_BETTER = {
    "final_noise_ratio",
    "theta_integrat_p90",
    "seconds",
}

CRITERION_LABELS = {
    "silhouette_sampled_final_window": "highest_silhouette",
    "final_noise_ratio": "lowest_noise_ratio",
    "n_final_clusters": "highest_final_cluster_count",
    "n_global_topics": "highest_global_topic_count",
    "theta_integrat_p90": "lowest_integration_p90",
    "n_integrated_outliers": "highest_integrated_outlier_count",
    "seconds": "lowest_runtime",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalized_values(series: pd.Series) -> set:
    values = series.dropna().unique().tolist()
    return {float(value) for value in values}


def validate_source(df: pd.DataFrame) -> dict:
    validate_final_source(df)
    required = set(
        CONFIGURATION_KEY
        + CATEGORY_COLUMNS
        + SUMMARY_METRICS
        + [
            "config_id",
            "topic_id",
            "model_id",
            "n_articles",
            "n_final_outliers",
            "n_Orecent",
            "n_Oold",
        ]
    )

    missing_columns = sorted(required - set(df.columns))
    if missing_columns:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing_columns)
        )

    checks = {}

    checks["row_count_540"] = len(df) == 540
    config_ids = pd.to_numeric(df["config_id"], errors="coerce")
    checks["config_id_0_through_539"] = (
        not config_ids.isna().any()
        and not config_ids.duplicated().any()
        and set(config_ids.astype(int)) == EXPECTED_CONFIG_IDS
    )

    checks["configuration_keys_complete"] = (
        df[CONFIGURATION_KEY].isna().sum().sum() == 0
    )

    checks["configuration_keys_unique"] = (
        not df.duplicated(CONFIGURATION_KEY).any()
    )

    checks["three_expected_topics"] = (
        set(df["topic_slug"].unique()) == EXPECTED_TOPICS
    )

    checks["nine_models"] = df["model_slug"].nunique() == 9

    checks["five_expected_dimensions"] = (
        normalized_values(df["umap_dim"])
        == {float(value) for value in EXPECTED_DIMENSIONS}
    )

    checks["two_expected_alignment_thresholds"] = (
        normalized_values(df["alignment_threshold"])
        == EXPECTED_ALIGNMENT_THRESHOLDS
    )

    observed_pairs = {
        (int(row.hdbscan_min_cluster_size),
         int(row.hdbscan_min_samples))
        for row in df[
            [
                "hdbscan_min_cluster_size",
                "hdbscan_min_samples",
            ]
        ].drop_duplicates().itertuples(index=False)
    }

    checks["two_expected_hdbscan_pairs"] = (
        observed_pairs == EXPECTED_HDBSCAN_PAIRS
    )

    per_topic = df.groupby("topic_slug").size()
    checks["180_configurations_per_topic"] = (
        len(per_topic) == 3
        and bool((per_topic == 180).all())
    )

    integrated_from_taxonomy = (
        df["n_TOAfirst"]
        + df["n_TOAlate"]
        + df["n_TODlate"]
    )

    checks["integrated_outlier_identity"] = bool(
        integrated_from_taxonomy.eq(
            df["n_integrated_outliers"]
        ).all()
    )

    taxonomy_total = df[CATEGORY_COLUMNS].sum(axis=1)

    checks["taxonomy_partitions_articles"] = bool(
        taxonomy_total.eq(df["n_articles"]).all()
    )

    expected_noise_ratio = (
        df["n_final_outliers"] / df["n_articles"]
    )

    checks["final_noise_ratio_identity"] = bool(
        (
            expected_noise_ratio
            - df["final_noise_ratio"]
        )
        .abs()
        .le(1e-12)
        .all()
    )

    checks["outlier_phase_bounds"] = bool(
        (
            df["n_integrated_outliers"]
            <= df["n_outlier_phase_documents"]
        ).all()
        and (
            df["n_outlier_phase_documents"]
            <= df["n_articles"]
        ).all()
    )

    checks["valid_noise_ratio"] = bool(
        df["final_noise_ratio"].between(0, 1).all()
    )

    checks["valid_silhouette"] = bool(
        df["silhouette_sampled_final_window"]
        .between(-1, 1)
        .all()
    )

    failed = [
        name for name, passed in checks.items()
        if not passed
    ]

    if failed:
        raise ValueError(
            "Source validation failed: "
            + ", ".join(failed)
        )

    return checks


def aggregate_summary(
    df: pd.DataFrame,
    group_columns: list[str],
) -> pd.DataFrame:
    aggregation = {}

    for metric in SUMMARY_METRICS:
        aggregation[metric] = [
            "mean",
            "median",
            "min",
            "max",
        ]

    result = (
        df.groupby(group_columns, as_index=False)
        .agg(aggregation)
    )

    result.columns = [
        "_".join(
            str(part)
            for part in column
            if str(part)
        ).rstrip("_")
        if isinstance(column, tuple)
        else column
        for column in result.columns
    ]

    counts = (
        df.groupby(group_columns)
        .size()
        .rename("n_configurations")
        .reset_index()
    )

    result = counts.merge(
        result,
        on=group_columns,
        how="left",
        validate="one_to_one",
    )

    return result


def select_best_configurations(
    df: pd.DataFrame,
) -> pd.DataFrame:
    rows = []

    retained_columns = (
        CONFIGURATION_KEY
        + [
            "config_id",
            "model_id",
            "silhouette_sampled_final_window",
            "final_noise_ratio",
            "n_final_clusters",
            "n_global_topics",
            "theta_integrat_p90",
            "n_integrated_outliers",
            "n_outlier_phase_documents",
            "seconds",
        ]
    )

    for topic_slug, topic_df in df.groupby("topic_slug"):
        for metric, criterion in CRITERION_LABELS.items():
            ascending = metric in LOWER_IS_BETTER

            ordered = topic_df.sort_values(
                by=[
                    metric,
                    "silhouette_sampled_final_window",
                    "final_noise_ratio",
                    "model_slug",
                    "umap_dim",
                    "alignment_threshold",
                    "hdbscan_min_cluster_size",
                ],
                ascending=[
                    ascending,
                    False,
                    True,
                    True,
                    True,
                    True,
                    True,
                ],
                kind="stable",
            )

            best = ordered.iloc[0][retained_columns].to_dict()
            best["criterion"] = criterion
            best["criterion_metric"] = metric
            best["criterion_value"] = best[metric]
            rows.append(best)

    result = pd.DataFrame(rows)

    ordered_columns = [
        "topic_slug",
        "criterion",
        "criterion_metric",
        "criterion_value",
    ] + [
        column
        for column in retained_columns
        if column != "topic_slug"
    ]

    return result[ordered_columns]


def pareto_front(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for topic_slug, topic_df in df.groupby("topic_slug"):
        topic_df = topic_df.copy()

        silhouettes = (
            topic_df["silhouette_sampled_final_window"]
            .to_numpy()
        )
        noises = topic_df["final_noise_ratio"].to_numpy()

        is_pareto = []

        for index in range(len(topic_df)):
            dominated = (
                (silhouettes >= silhouettes[index])
                & (noises <= noises[index])
                & (
                    (silhouettes > silhouettes[index])
                    | (noises < noises[index])
                )
            ).any()

            is_pareto.append(not dominated)

        front = topic_df.loc[is_pareto].copy()

        front = front.sort_values(
            [
                "silhouette_sampled_final_window",
                "final_noise_ratio",
            ],
            ascending=[False, True],
        )

        front.insert(
            0,
            "pareto_rank_within_topic",
            range(1, len(front) + 1),
        )

        rows.append(front)

    result = pd.concat(rows, ignore_index=True)

    retained = [
        "topic_slug",
        "pareto_rank_within_topic",
        "config_id",
        "model_slug",
        "umap_dim",
        "alignment_threshold",
        "hdbscan_min_cluster_size",
        "hdbscan_min_samples",
        "silhouette_sampled_final_window",
        "final_noise_ratio",
        "n_final_clusters",
        "n_global_topics",
        "theta_integrat_p90",
        "n_integrated_outliers",
        "seconds",
    ]

    return result[retained]


def write_readme(output_dir: Path) -> None:
    text = """# Final summaries for the 540 configurations

These files are generated reproducibly from:

`results/final_540/source_data/topic_modeling_configurations_540.csv`

The source contains:

- 3 datasets;
- 9 embedding models;
- 5 UMAP dimensions: 2, 5, 10, 20, and 30;
- 2 alignment thresholds: 0.5 and 0.7;
- 2 HDBSCAN parameter pairs: `(5, 5)` and `(10, 10)`;
- 540 unique configurations in total.

## Files

### `dataset_summary.csv`

Descriptive statistics for each dataset over its 180 configurations.

### `model_dataset_summary.csv`

Descriptive statistics for every dataset and embedding-model pair.
There are 27 rows: 3 datasets × 9 models.

### `best_configurations_by_criterion.csv`

The best configuration in every dataset according to separate criteria.

The criteria are intentionally reported independently. No arbitrary
weighted score combines silhouette, noise, cluster count, integration
delay, or runtime.

### `silhouette_noise_pareto_front.csv`

Non-dominated configurations for two objectives:

- maximize final-window silhouette;
- minimize final noise ratio.

A configuration belongs to the Pareto front when no other configuration
has both an equal-or-higher silhouette and an equal-or-lower noise ratio,
with at least one strict improvement.

### `validation_audit.csv`

Automatic validation of source completeness and metric identities.

### `generation_metadata.json`

Source path, SHA256 fingerprint, dimensions of the source table, and
output row counts.

## Metric interpretation

- `silhouette_sampled_final_window`: sampled silhouette score in the
  final cumulative time window.
- `final_noise_ratio`: proportion of final-window documents classified
  as HDBSCAN noise.
- `theta_integrat_p90`: 90th-percentile integration-delay threshold.
- `n_integrated_outliers`: documents with a measured transition from an
  outlier state to a topic.
- `n_outlier_phase_documents`: documents observed as outliers at least
  once; it is not a taxonomy category.

`n_final_outliers` counts documents classified as HDBSCAN noise in
the final cumulative window. `n_Orecent` and `n_Oold` are longitudinal
taxonomy categories, so their sum is not expected to equal
`n_final_outliers`.

The final-noise identity is:

`final_noise_ratio = n_final_outliers / n_articles`

The verified integration identity is:

`n_integrated_outliers = n_TOAfirst + n_TOAlate + n_TODlate`

The complete taxonomy partitions all articles:

`TOAfirst + TOAlate + TODlate + Tfirst + Tlate + Orecent + Oold = n_articles`
"""

    (output_dir / "README.md").write_text(
        text,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate reproducible summaries for the "
            "540 final topic-modeling configurations."
        )
    )

    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    args = parser.parse_args()

    source = args.source.resolve()
    output_dir = args.output_dir.resolve()

    if not source.is_file():
        raise FileNotFoundError(
            f"Source file not found: {source}"
        )

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output directory already exists: {output_dir}. "
                "Use --overwrite to replace it."
            )

        shutil.rmtree(output_dir)

    output_dir.mkdir(parents=True)

    df = pd.read_csv(source)
    checks = validate_source(df)

    dataset_summary = aggregate_summary(
        df,
        ["topic_slug"],
    )

    model_dataset_summary = aggregate_summary(
        df,
        ["topic_slug", "model_slug"],
    )

    best_configurations = select_best_configurations(df)
    pareto = pareto_front(df)

    dataset_summary.to_csv(
        output_dir / "dataset_summary.csv",
        index=False,
    )

    model_dataset_summary.to_csv(
        output_dir / "model_dataset_summary.csv",
        index=False,
    )

    best_configurations.to_csv(
        output_dir / "best_configurations_by_criterion.csv",
        index=False,
    )

    pareto.to_csv(
        output_dir / "silhouette_noise_pareto_front.csv",
        index=False,
    )

    validation = pd.DataFrame(
        [
            {
                "check": name,
                "passed": passed,
            }
            for name, passed in checks.items()
        ]
    )

    validation.to_csv(
        output_dir / "validation_audit.csv",
        index=False,
    )

    metadata = {
        "source_file": str(args.source),
        "source_sha256": sha256(source),
        "source_rows": int(len(df)),
        "source_columns": int(len(df.columns)),
        "unique_configurations": int(
            df[CONFIGURATION_KEY]
            .drop_duplicates()
            .shape[0]
        ),
        "output_rows": {
            "dataset_summary.csv":
                int(len(dataset_summary)),
            "model_dataset_summary.csv":
                int(len(model_dataset_summary)),
            "best_configurations_by_criterion.csv":
                int(len(best_configurations)),
            "silhouette_noise_pareto_front.csv":
                int(len(pareto)),
            "validation_audit.csv":
                int(len(validation)),
        },
        "source_path_columns_are_provenance_only": [
            "input_dataset_path",
            "embedding_output_dir",
            "run_output_dir",
            "summary_path",
        ],
    }

    (
        output_dir / "generation_metadata.json"
    ).write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )

    write_readme(output_dir)

    print("===== FINAL SUMMARY GENERATION =====")
    print("Source:", source)
    print("SHA256:", metadata["source_sha256"])
    print("Source shape:", df.shape)
    print("Output:", output_dir)

    print("\n===== OUTPUT FILES =====")
    for path in sorted(output_dir.iterdir()):
        if path.is_file():
            print(
                f"{path.name:<48}"
                f"{path.stat().st_size / 1024:>10.1f} KB"
            )

    print("\nAll source validations passed.")


if __name__ == "__main__":
    main()
