#!/usr/bin/env python3
"""Validate preprocessing outputs for the canonical or distance-ablation mode."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq


OFFICIAL_EXPECTED = {
    "T10211_drug_discovery": (227758, 167125),
    "T10320_neural_networks": (238200, 172536),
    "T11273_gnn": (45340, 33933),
}


def as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(f"Cannot interpret {value!r} as a boolean")


def non_empty(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def validate_no_distance_dataset(
    results_dir: Path,
    slug: str,
    row: pd.Series,
    errors: list[str],
) -> None:
    article_path = results_dir / slug / "article_topic_dataset.parquet"
    unique_path = results_dir / slug / "unique_articles.parquet"
    for path in (article_path, unique_path):
        if not path.is_file():
            errors.append(f"{slug}: missing canonical consumer file {path}")
            return

    article_rows = pq.ParquetFile(article_path).metadata.num_rows
    unique_rows = pq.ParquetFile(unique_path).metadata.num_rows
    if article_rows != int(row["final_rows"]):
        errors.append(
            f"{slug}: article-topic parquet rows {article_rows} do not match summary"
        )
    if unique_rows != int(row["final_unique_articles"]):
        errors.append(
            f"{slug}: unique parquet rows {unique_rows} do not match summary"
        )

    frame = pd.read_parquet(unique_path)
    required = {
        "work_id",
        "topic_distance",
        "year",
        "doi",
        "title",
        "text",
        "concat_text",
        "language_filter_value",
        "word_count",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        errors.append(f"{slug}: unique dataset missing columns {missing}")
        return
    if frame.empty:
        errors.append(f"{slug}: unique dataset is empty")
        return
    if frame["work_id"].astype(str).duplicated().any():
        errors.append(f"{slug}: unique dataset contains duplicate work_id values")
    years = pd.to_numeric(frame["year"], errors="coerce")
    if years.isna().any() or not (years >= 1980).all():
        errors.append(f"{slug}: year >= 1980 invariant failed")
    for column in ("doi", "title", "text"):
        if not non_empty(frame[column]).all():
            errors.append(f"{slug}: required {column} invariant failed")
    expected_concat = (
        frame["title"].fillna("").astype(str)
        + " "
        + frame["text"].fillna("").astype(str)
    )
    if not frame["concat_text"].astype(str).equals(expected_concat):
        errors.append(f"{slug}: concat_text != title + ' ' + text")
    languages = frame["language_filter_value"].astype(str).str.lower().str.strip()
    if not languages.isin({"en", "eng", "english"}).all():
        errors.append(f"{slug}: English-only invariant failed")
    words = pd.to_numeric(frame["word_count"], errors="coerce")
    if words.isna().any() or not (words > 20).all():
        errors.append(f"{slug}: word_count > 20 invariant failed")
    q995 = float(row["q995_word_threshold"])
    if not (words <= q995).all():
        errors.append(f"{slug}: per-topic Q99.5 upper bound failed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/preprocessing",
    )
    parser.add_argument(
        "--mode",
        choices=("canonical-distance-filtered", "no-distance-filter"),
        default="canonical-distance-filtered",
    )
    parser.add_argument(
        "--skip-figures",
        action="store_true",
        help="Validate filtering outputs before the separate figure job finishes.",
    )
    args = parser.parse_args()

    errors: list[str] = []
    summary_path = args.results_dir / "comparison/separate_topics_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"VALIDATION FAILED: missing {summary_path}")

    summary = pd.read_csv(summary_path)
    if set(summary.get("slug", [])) != set(OFFICIAL_EXPECTED):
        errors.append(
            "comparison summary must contain exactly the three canonical topic slugs"
        )
    summary = summary.set_index("slug")

    if args.mode == "no-distance-filter":
        contract_path = args.results_dir / "reports/preprocessing_contract.json"
        if not contract_path.is_file():
            errors.append(f"missing no-distance preprocessing contract: {contract_path}")
            contract = {}
        else:
            try:
                contract = json.loads(contract_path.read_text(encoding="utf-8"))
            except Exception as exc:
                errors.append(f"invalid preprocessing contract: {exc}")
                contract = {}
        expected_contract = {
            "experiment": "no-distance-filter",
            "upstream_topic_selection_preserved": True,
            "apply_distance_filter": False,
            "distance_threshold": 0.1,
            "distance_threshold_active": False,
            "min_year": 1980,
            "doi_required": True,
            "title_required": True,
            "text_required": True,
            "require_english": True,
            "concat_text_definition": "title + ' ' + text",
            "min_words_strictly_greater_than": 20,
            "upper_word_count_quantile_per_topic": 0.995,
        }
        for key, expected in expected_contract.items():
            if contract.get(key) != expected:
                errors.append(
                    f"preprocessing contract {key}={contract.get(key)!r}, expected {expected!r}"
                )

    deltas: list[str] = []
    for slug, official_counts in OFFICIAL_EXPECTED.items():
        if slug not in summary.index:
            errors.append(f"{slug}: missing comparison summary row")
            continue
        row = summary.loc[slug]
        actual = (int(row["final_rows"]), int(row["final_unique_articles"]))
        if args.mode == "canonical-distance-filtered":
            if actual != official_counts:
                errors.append(f"{slug}: counts {actual} != {official_counts}")
        else:
            required_summary_fields = {
                "distance_filter_applied",
                "distance_threshold",
                "distance_rows_before",
                "distance_rows_after",
                "distance_rows_at_or_above_threshold_after_step",
                "q995_word_threshold",
            }
            missing_fields = sorted(required_summary_fields - set(summary.columns))
            if missing_fields:
                errors.append(f"{slug}: summary missing fields {missing_fields}")
            else:
                if as_bool(row["distance_filter_applied"]):
                    errors.append(f"{slug}: distance filter is marked active")
                if float(row["distance_threshold"]) != 0.1:
                    errors.append(f"{slug}: reference distance threshold is not 0.1")
                if int(row["distance_rows_before"]) != int(row["distance_rows_after"]):
                    errors.append(f"{slug}: rows were removed at the distance decision")
                if int(row["distance_rows_at_or_above_threshold_after_step"]) <= 0:
                    errors.append(
                        f"{slug}: no row at or above 0.10 survived the skipped distance step"
                    )
            validate_no_distance_dataset(args.results_dir, slug, row, errors)
            deltas.append(
                f"{slug}: rows={actual[0]} ({actual[0] - official_counts[0]:+d}), "
                f"unique={actual[1]} ({actual[1] - official_counts[1]:+d})"
            )

        base = args.results_dir / "by_topic" / slug
        report_path = base / "reports/filtering_summary.csv"
        if not report_path.exists():
            errors.append(f"{slug}: filtering summary missing")
        else:
            report = pd.read_csv(report_path)
            if len(report) != 9:
                errors.append(f"{slug}: filtering summary has {len(report)} steps, expected 9")
            elif args.mode == "no-distance-filter":
                distance_row = report.iloc[1]
                if distance_row["step"] != "step_01_distance_filter_skipped":
                    errors.append(f"{slug}: distance step was not explicitly skipped")
                if (
                    int(distance_row["rows_before"]) != int(distance_row["rows_after"])
                    or int(distance_row["rows_removed"]) != 0
                ):
                    errors.append(f"{slug}: skipped distance step removed rows")
                skipped_path = base / "intermediate/step_01_distance_filter_skipped.parquet"
                if not skipped_path.is_file():
                    errors.append(f"{slug}: missing {skipped_path}")
        quality_path = base / "reports/final_quality_checks.txt"
        if not quality_path.is_file():
            errors.append(f"{slug}: final quality report missing")
        else:
            quality = quality_path.read_text(encoding="utf-8")
            if "FAIL |" in quality:
                errors.append(f"{slug}: final quality report contains FAIL")
            if (
                args.mode == "no-distance-filter"
                and "PASS | topic distance filter disabled" not in quality
            ):
                errors.append(f"{slug}: disabled-distance proof missing from quality report")

        if not args.skip_figures:
            if len(list((base / "figures/png").glob("*.png"))) != 9:
                errors.append(f"{slug}: expected 9 PNG figures")
            if len(list((base / "figures/pdf").glob("*.pdf"))) != 9:
                errors.append(f"{slug}: expected 9 PDF figures")
            if len(list((base / "figure_data").glob("*.csv"))) != 5:
                errors.append(f"{slug}: expected 5 figure-data CSV files")

    if not args.skip_figures:
        if len(list((args.results_dir / "comparison/figures/png").glob("*.png"))) != 8:
            errors.append("comparison: expected 8 PNG figures")
        if len(list((args.results_dir / "comparison/figures/pdf").glob("*.pdf"))) != 8:
            errors.append("comparison: expected 8 PDF figures")

    if errors:
        print("VALIDATION FAILED")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)

    print("VALIDATION PASSED")
    print(f"Mode: {args.mode}")
    print("Topics: 3")
    if args.mode == "canonical-distance-filtered":
        print("Final rows: T10211=227758 | T10320=238200 | T11273=45340")
    else:
        print("Distance filter: disabled explicitly; upstream topic selection preserved")
        for delta in deltas:
            print(delta)
    if not args.skip_figures:
        print("Figures: 27 PNG + 27 PDF per-topic; 8 PNG + 8 PDF comparison")


if __name__ == "__main__":
    main()
