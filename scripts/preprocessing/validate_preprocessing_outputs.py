#!/usr/bin/env python3
"""Compact validation of committed preprocessing summaries and figures."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EXPECTED = {
    "T10211_drug_discovery": (227758, 167125),
    "T10320_neural_networks": (238200, 172536),
    "T11273_gnn": (45340, 33933),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "results_dir",
        nargs="?",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "results/preprocessing",
    )
    args = parser.parse_args()

    errors: list[str] = []
    summary_path = args.results_dir / "comparison/separate_topics_summary.csv"
    if not summary_path.exists():
        raise SystemExit(f"VALIDATION FAILED: missing {summary_path}")

    summary = pd.read_csv(summary_path).set_index("slug")
    for slug, (expected_rows, expected_unique) in EXPECTED.items():
        if slug not in summary.index:
            errors.append(f"{slug}: missing comparison summary row")
            continue
        row = summary.loc[slug]
        actual = (int(row["final_rows"]), int(row["final_unique_articles"]))
        if actual != (expected_rows, expected_unique):
            errors.append(f"{slug}: counts {actual} != {(expected_rows, expected_unique)}")

        base = args.results_dir / "by_topic" / slug
        report = base / "reports/filtering_summary.csv"
        if not report.exists() or len(pd.read_csv(report)) != 9:
            errors.append(f"{slug}: filtering summary missing or incomplete")
        if len(list((base / "figures/png").glob("*.png"))) != 9:
            errors.append(f"{slug}: expected 9 PNG figures")
        if len(list((base / "figures/pdf").glob("*.pdf"))) != 9:
            errors.append(f"{slug}: expected 9 PDF figures")
        if len(list((base / "figure_data").glob("*.csv"))) != 5:
            errors.append(f"{slug}: expected 5 figure-data CSV files")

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
    print("Topics: 3 | Per-topic figures: 27 PNG + 27 PDF | Comparison: 8 PNG + 8 PDF")
    print("Final rows: T10211=227758 | T10320=238200 | T11273=45340")


if __name__ == "__main__":
    main()
