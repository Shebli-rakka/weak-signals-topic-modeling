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
    EXPECTED_MODELS,
    EXPECTED_TOPICS,
    PROVENANCE_SCHEMA_VERSION,
    TAXONOMY_CASES,
    canonicalize_source_paths,
    git_commit,
    project_relative_path,
    resolve_project_path,
    sha256_file,
    utc_now,
    validate_final_source,
    write_json,
)


SETTING_COLUMNS = [
    "topic_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
]
TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}
TOA_CASES = {"TOAfirst", "TOAlate"}
OUTLIER_RELATED_CASES = {
    "TOAfirst",
    "TOAlate",
    "TODlate",
    "Orecent",
    "Oold",
}
NON_INTEGRATED_CASES = {"Orecent", "Oold"}


def fleiss_kappa_and_majority(labels: np.ndarray) -> tuple[float, float]:
    if labels.ndim != 2 or labels.shape[1] != EXPECTED_MODELS:
        raise ValueError(
            f"Expected an n_items x 9 label matrix, got {labels.shape}"
        )
    n_items, n_raters = labels.shape
    if n_items == 0:
        raise ValueError("Cannot calculate agreement without common articles")

    flat = labels.astype(str).ravel()
    categories, inverse = np.unique(flat, return_inverse=True)
    encoded = inverse.reshape(n_items, n_raters)
    counts = np.zeros((n_items, len(categories)), dtype=np.int32)
    item_indices = np.repeat(np.arange(n_items), n_raters)
    np.add.at(counts, (item_indices, encoded.ravel()), 1)

    per_item = (
        (counts.astype(float) ** 2).sum(axis=1) - n_raters
    ) / (n_raters * (n_raters - 1))
    observed = float(per_item.mean())
    proportions = counts.sum(axis=0) / (n_items * n_raters)
    expected = float(np.square(proportions).sum())
    if np.isclose(expected, 1.0):
        kappa = 1.0 if np.isclose(observed, 1.0) else -1.0
    else:
        kappa = (observed - expected) / (1.0 - expected)
    majority = float((counts.max(axis=1) / n_raters).mean())
    if not np.isfinite(kappa) or not -1.0 <= kappa <= 1.0:
        raise ValueError(f"Invalid Fleiss kappa: {kappa}")
    if not np.isfinite(majority) or not 1 / n_raters <= majority <= 1:
        raise ValueError(f"Invalid majority agreement: {majority}")
    return float(kappa), majority


def _normalize_delay_labels(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    rounded = numeric.round()
    non_missing = numeric.notna()
    if not np.allclose(
        numeric[non_missing],
        rounded[non_missing],
        rtol=0,
        atol=1e-12,
    ):
        raise ValueError("Yearly integration-delay labels must be integers")
    result = rounded.astype("Int64").astype("string")
    return result.fillna("not_integrated")


def _load_trajectories(
    row: pd.Series,
    project_dir: Path,
) -> pd.DataFrame:
    run_dir = resolve_project_path(row["run_output_dir"], project_dir)
    path = run_dir / "document_trajectories.parquet"
    frame = pd.read_parquet(
        path,
        columns=[
            "work_id",
            "taxonomy_case",
            "integration_delay_years",
        ],
    )
    if frame["work_id"].astype(str).duplicated().any():
        raise ValueError(
            f"config_id={int(row['config_id'])} contains duplicate work_id "
            "values in document_trajectories.parquet"
        )
    cases = frame["taxonomy_case"].astype("string")
    invalid = sorted(set(cases.dropna()) - set(TAXONOMY_CASES))
    if invalid or cases.isna().any():
        raise ValueError(
            f"config_id={int(row['config_id'])} has invalid taxonomy labels: "
            f"{invalid}"
        )
    return pd.DataFrame(
        {
            "work_id": frame["work_id"].astype(str),
            "taxonomy_case": cases.astype(str),
            "delay_label": _normalize_delay_labels(
                frame["integration_delay_years"]
            ),
        }
    )


def _model_level_row(
    setting: tuple,
    model_slug: str,
    trajectories: pd.DataFrame,
) -> dict:
    cases = trajectories["taxonomy_case"]
    counts = cases.value_counts().to_dict()
    n_articles = int(len(trajectories))
    n_toa = int(cases.isin(TOA_CASES).sum())
    n_t = int((~cases.isin(NON_INTEGRATED_CASES)).sum())
    n_outlier_related = int(cases.isin(OUTLIER_RELATED_CASES).sum())
    topic, dim, align, mcs = setting
    return {
        "topic_slug": topic,
        "topic_label": TOPIC_LABELS[topic],
        "umap_dim": int(dim),
        "alignment_threshold": float(align),
        "hdbscan_min_cluster_size": int(mcs),
        "model_slug": model_slug,
        "n_articles": n_articles,
        "n_TOA": n_toa,
        "share_TOA_all_articles": n_toa / n_articles,
        "n_T": n_t,
        "share_T_all_articles": n_t / n_articles,
        "n_outlier_related": n_outlier_related,
        "share_TOA_among_outlier_related": (
            n_toa / n_outlier_related if n_outlier_related else np.nan
        ),
        **{
            f"n_{case}": int(counts.get(case, 0))
            for case in TAXONOMY_CASES
        },
    }


def _agreement_row(
    setting: tuple,
    model_frames: dict[str, pd.DataFrame],
) -> tuple[dict, list[dict]]:
    model_slugs = sorted(model_frames)
    common_ids = set(model_frames[model_slugs[0]]["work_id"])
    for frame in model_frames.values():
        common_ids.intersection_update(frame["work_id"])
    ordered_ids = sorted(common_ids)
    if not ordered_ids:
        raise ValueError(f"No common work_id values for setting {setting}")

    case_columns = []
    delay_columns = []
    toa_columns = []
    t_columns = []
    for model_slug in model_slugs:
        indexed = model_frames[model_slug].set_index("work_id").loc[ordered_ids]
        cases = indexed["taxonomy_case"].astype(str)
        case_columns.append(cases.to_numpy())
        delay_columns.append(
            indexed["delay_label"].astype(str).to_numpy()
        )
        toa_columns.append(
            cases.isin(TOA_CASES).astype(int).to_numpy()
        )
        t_columns.append(
            (~cases.isin(NON_INTEGRATED_CASES)).astype(int).to_numpy()
        )

    case_matrix = np.column_stack(case_columns)
    delay_matrix = np.column_stack(delay_columns)
    toa_matrix = np.column_stack(toa_columns)
    t_matrix = np.column_stack(t_columns)

    case_kappa, case_majority = fleiss_kappa_and_majority(case_matrix)
    toa_kappa, toa_majority = fleiss_kappa_and_majority(toa_matrix)
    t_kappa, t_majority = fleiss_kappa_and_majority(t_matrix)
    delay_kappa, delay_majority = fleiss_kappa_and_majority(delay_matrix)
    topic, dim, align, mcs = setting
    row = {
        "topic_slug": topic,
        "topic_label": TOPIC_LABELS[topic],
        "umap_dim": int(dim),
        "alignment_threshold": float(align),
        "hdbscan_min_cluster_size": int(mcs),
        "n_models": EXPECTED_MODELS,
        "n_articles_common": len(ordered_ids),
        "fleiss_kappa_case_7classes": case_kappa,
        "majority_agreement_case_7classes": case_majority,
        "fleiss_kappa_TOA_binary": toa_kappa,
        "majority_agreement_TOA_binary": toa_majority,
        "fleiss_kappa_T_binary": t_kappa,
        "majority_agreement_T_binary": t_majority,
        "fleiss_kappa_delay_multiclass": delay_kappa,
        "majority_agreement_delay_multiclass": delay_majority,
    }
    cumulative = []
    toa_votes = toa_matrix.sum(axis=1)
    t_votes = t_matrix.sum(axis=1)
    for threshold in range(1, EXPECTED_MODELS + 1):
        cumulative.append(
            {
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS[topic],
                "umap_dim": int(dim),
                "alignment_threshold": float(align),
                "hdbscan_min_cluster_size": int(mcs),
                "N_models": threshold,
                "prop_at_least_N_models_TOA": float(
                    np.mean(toa_votes >= threshold)
                ),
                "prop_at_least_N_models_T": float(
                    np.mean(t_votes >= threshold)
                ),
            }
        )
    return row, cumulative


def select_best_agreement_settings(
    agreement: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    scored = agreement.copy()
    scored["selection_score"] = (
        pd.to_numeric(scored["fleiss_kappa_TOA_binary"])
        + 0.5
        * pd.to_numeric(scored["fleiss_kappa_delay_multiclass"])
        + 0.25
        * pd.to_numeric(scored["fleiss_kappa_case_7classes"])
    )
    best = (
        scored.sort_values(
            [
                "topic_slug",
                "selection_score",
                "umap_dim",
                "alignment_threshold",
                "hdbscan_min_cluster_size",
            ],
            ascending=[True, False, True, True, True],
            kind="stable",
        )
        .groupby("topic_slug", sort=False, as_index=False)
        .head(1)
        .copy()
    )
    if len(best) != 3 or set(best["topic_slug"]) != EXPECTED_TOPICS:
        raise ValueError("Expected one best agreement setting per topic")
    return scored, best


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

    agreement_rows = []
    cumulative_rows = []
    model_rows = []
    selected_inputs = []

    for setting, group in summary.groupby(
        SETTING_COLUMNS,
        sort=True,
        dropna=False,
    ):
        if len(group) != EXPECTED_MODELS:
            raise ValueError(
                f"Setting {setting} contains {len(group)} rows, expected 9"
            )
        if group["model_slug"].nunique() != EXPECTED_MODELS:
            raise ValueError(
                f"Setting {setting} does not contain 9 distinct models"
            )

        model_frames = {}
        for _, row in group.sort_values("model_slug").iterrows():
            model_slug = str(row["model_slug"])
            trajectories = _load_trajectories(row, project_dir)
            model_frames[model_slug] = trajectories
            model_rows.append(
                _model_level_row(setting, model_slug, trajectories)
            )
            selected_inputs.append(
                project_relative_path(
                    resolve_project_path(
                        row["run_output_dir"],
                        project_dir,
                    )
                    / "document_trajectories.parquet",
                    project_dir,
                )
            )

        agreement, cumulative = _agreement_row(setting, model_frames)
        agreement_rows.append(agreement)
        cumulative_rows.extend(cumulative)

    agreement = pd.DataFrame(agreement_rows).sort_values(
        SETTING_COLUMNS,
        kind="stable",
    )
    model_level = pd.DataFrame(model_rows).sort_values(
        SETTING_COLUMNS + ["model_slug"],
        kind="stable",
    )
    cumulative = pd.DataFrame(cumulative_rows).sort_values(
        SETTING_COLUMNS + ["N_models"],
        kind="stable",
    )

    if len(agreement) != 60:
        raise ValueError(f"Expected 60 agreement rows, found {len(agreement)}")
    if len(model_level) != EXPECTED_CONFIGURATIONS:
        raise ValueError(
            f"Expected 540 model-level rows, found {len(model_level)}"
        )
    if len(cumulative) != 60 * EXPECTED_MODELS:
        raise ValueError(
            f"Expected 540 cumulative rows, found {len(cumulative)}"
        )

    agreement, best = select_best_agreement_settings(agreement)

    agreement_without_score = agreement.drop(columns=["selection_score"])
    agreement_without_score.to_csv(
        output_dir / "inter_model_agreement_summary.csv",
        index=False,
    )
    model_level.to_csv(
        output_dir / "inter_model_agreement_model_level_stats.csv",
        index=False,
    )
    cumulative.to_csv(
        output_dir / "inter_model_agreement_cumulative_thresholds.csv",
        index=False,
    )
    best.to_csv(
        output_dir / "inter_model_agreement_best_settings_by_topic.csv",
        index=False,
    )

    metadata = {
        "generated_at_utc": utc_now(),
        "provenance_schema_version": PROVENANCE_SCHEMA_VERSION,
        "code_source_commit": git_commit(project_dir),
        "code_source_commit_semantics": CODE_SOURCE_COMMIT_SEMANTICS,
        "generating_script": (
            "scripts/analysis/build_inter_model_agreement_figure_data.py"
        ),
        "source_path": project_relative_path(source, project_dir),
        "source_sha256": sha256_file(source),
        "validated_configuration_count": validation["rows"],
        "validated_setting_group_count": int(len(agreement)),
        "selected_per_run_input_files": len(selected_inputs),
        "selected_input_files": selected_inputs,
        "definitions": {
            "common_articles": (
                "Inner intersection by work_id across the nine models in "
                "each topic/dimension/alignment/HDBSCAN setting."
            ),
            "seven_class": TAXONOMY_CASES,
            "TOA_binary": ["TOAfirst", "TOAlate"],
            "T_binary": (
                "All integrated cases; equivalently taxonomy_case is not "
                "Orecent or Oold."
            ),
            "delay_multiclass": (
                "Exact integer integration_delay_years, with missing TI "
                "represented as not_integrated."
            ),
            "majority_agreement": (
                "Per-article largest label-vote count divided by nine, "
                "averaged across common articles."
            ),
            "cumulative_thresholds": (
                "Proportion of common articles receiving at least N positive "
                "TOA or T votes, for N=1..9."
            ),
            "selection_score": (
                "fleiss_kappa_TOA_binary + "
                "0.5*fleiss_kappa_delay_multiclass + "
                "0.25*fleiss_kappa_case_7classes"
            ),
        },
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
            "inter_model_agreement_summary.csv",
            "inter_model_agreement_model_level_stats.csv",
            "inter_model_agreement_cumulative_thresholds.csv",
            "inter_model_agreement_best_settings_by_topic.csv",
            "inter_model_agreement_metadata.json",
        ],
    }
    write_json(
        output_dir / "inter_model_agreement_metadata.json",
        metadata,
    )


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
            / "results/final_540/figure_data/inter_model_agreement"
        ),
    )
    args = parser.parse_args()
    build(args.source, args.output_dir)


if __name__ == "__main__":
    main()
