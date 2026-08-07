#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import PROJECT_DIR
from scripts.lib.final_540 import (
    CONFIGURATION_KEY,
    EXPECTED_CONFIGURATIONS,
    EXPECTED_CONFIG_IDS,
    FULL_SHA_PATTERN,
    canonicalize_source_paths,
    resolve_project_path,
    select_best_integration_configs,
    validate_final_source,
)


GRID_PATH = PROJECT_DIR / "configs/experiment_grid.csv"


def load_grid() -> pd.DataFrame:
    if not GRID_PATH.is_file():
        raise FileNotFoundError(f"Missing experiment grid: {GRID_PATH}")
    grid = pd.read_csv(GRID_PATH)
    required = set(
        CONFIGURATION_KEY
        + ["config_id", "model_revision", "run_output_dir"]
    )
    missing = sorted(required - set(grid.columns))
    if missing:
        raise ValueError(f"Experiment grid is missing columns: {missing}")
    ids = pd.to_numeric(grid["config_id"], errors="coerce")
    if (
        len(grid) != EXPECTED_CONFIGURATIONS
        or ids.isna().any()
        or ids.duplicated().any()
        or set(ids.astype(int)) != EXPECTED_CONFIG_IDS
        or grid.duplicated(CONFIGURATION_KEY).any()
        or not grid["model_revision"]
        .astype(str)
        .map(lambda value: bool(FULL_SHA_PATTERN.fullmatch(value)))
        .all()
    ):
        raise ValueError(
            "configs/experiment_grid.csv must contain exactly the unique "
            "540-configuration scientific grid with config_id 0..539"
        )
    return grid.sort_values("config_id", kind="stable").reset_index(drop=True)


def values_match(expected: object, observed: object) -> bool:
    try:
        return float(expected) == float(observed)
    except (TypeError, ValueError):
        return str(expected) == str(observed)


def read_selected_summaries(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    failures = []
    comparison_columns = CONFIGURATION_KEY + [
        "config_id",
        "topic_id",
        "model_id",
    ]
    for expected in grid.to_dict(orient="records"):
        config_id = int(expected["config_id"])
        run_dir = resolve_project_path(
            expected["run_output_dir"],
            PROJECT_DIR,
        )
        path = run_dir / "topic_modeling_summary.csv"
        try:
            summary = pd.read_csv(path)
            if len(summary) != 1:
                raise ValueError(
                    f"expected one summary row, found {len(summary)}"
                )
            row = summary.iloc[0].to_dict()
            for column in comparison_columns:
                if column not in row:
                    raise ValueError(
                        f"summary is missing grid field {column}"
                    )
                if not values_match(expected[column], row[column]):
                    raise ValueError(
                        f"{column}={row[column]!r} does not match "
                        f"grid value {expected[column]!r}"
                    )
            row["run_output_dir"] = expected["run_output_dir"]
            row["summary_path"] = path
            recorded_requested = row.get("model_revision")
            recorded_resolved = row.get(
                "embedding_model_revision_resolved"
            )
            if pd.notna(recorded_requested) and (
                str(recorded_requested) != str(expected["model_revision"])
            ):
                raise ValueError(
                    "recorded model_revision does not match the grid"
                )
            if pd.notna(recorded_resolved) and (
                str(recorded_resolved) != str(expected["model_revision"])
            ):
                raise ValueError(
                    "embedding_model_revision_resolved does not match "
                    "the grid model_revision"
                )
            if pd.notna(recorded_requested) != pd.notna(recorded_resolved):
                raise ValueError(
                    "run provenance must record both requested and resolved "
                    "model revisions, or neither for a historical run"
                )
            rows.append(row)
        except Exception as exc:
            failures.append(
                {
                    "config_id": config_id,
                    "path": str(path),
                    "error": repr(exc),
                }
            )

    if failures:
        preview = "; ".join(
            f"config_id={item['config_id']} ({item['error']})"
            for item in failures[:10]
        )
        raise RuntimeError(
            f"Could not collect {len(failures)} selected run "
            f"summaries: {preview}"
        )
    return pd.DataFrame(rows)


def main() -> None:
    reports = PROJECT_DIR / "outputs/reports"
    reports.mkdir(parents=True, exist_ok=True)
    grid = load_grid()
    all_df = canonicalize_source_paths(
        read_selected_summaries(grid),
        project_dir=PROJECT_DIR,
    ).sort_values("config_id", kind="stable").reset_index(drop=True)
    validate_final_source(
        all_df,
        require_run_files=True,
        project_dir=PROJECT_DIR,
    )
    all_path = reports / "topic_modeling_all_runs_summary.csv"
    all_df.to_csv(all_path, index=False)
    best = select_best_integration_configs(all_df)
    best.to_csv(reports / "topic_modeling_best_configs.csv", index=False)
    pd.DataFrame(
        columns=["config_id", "path", "error"]
    ).to_csv(
        reports / "topic_modeling_failures.csv",
        index=False,
    )
    md = "# Topic Modeling Summary\n\n"
    md += f"- Runs collected: {len(all_df)}\n"
    md += "- Failures while reading selected summaries: 0\n\n"
    if len(all_df):
        md += "## Cumulative Temporal Metrics\n\n"
        md += "- Main clustering metric: `n_final_clusters`\n"
        md += "- Main outlier metric: `final_noise_ratio`\n"
        md += "- Weak-signal taxonomy columns: `n_TOAfirst`, `n_TOAlate`, `n_TODlate`, `n_Tfirst`, `n_Tlate`, `n_Orecent`, `n_Oold`\n"
        md += "- `theta_integrat_p90` is computed as P90 of `TI - TA` among real outlier-to-topic integrations.\n\n"
    if len(best):
        md += "## Best Config Candidates\n\n```csv\n" + best.to_csv(index=False) + "```\n"
    (reports / "topic_modeling_markdown_summary.md").write_text(md, encoding="utf-8")
    print(f"Collected {len(all_df)} run summaries into {all_path}")


if __name__ == "__main__":
    main()
