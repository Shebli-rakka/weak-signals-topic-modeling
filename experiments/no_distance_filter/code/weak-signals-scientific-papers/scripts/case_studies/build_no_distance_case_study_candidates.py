#!/usr/bin/env python3
"""Build canonical case-study candidate artifacts for the no-distance-filter experiment.

This builder intentionally derives case-study candidates ONLY from the validated
no-distance weak-signal screening. It does not use hard-coded work IDs, a
filtered-experiment case-study directory, or ad-hoc candidate lists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


EXPECTED_SCREENING_CANDIDATES = 1048
EXPECTED_BY_TOPIC = {
    "T10211_drug_discovery": 431,
    "T10320_neural_networks": 430,
    "T11273_gnn": 187,
}
DEFAULT_MIN_TOAFIRST_VOTES = 7

REQUIRED_COLUMNS = {
    "candidate_id",
    "topic_slug",
    "topic_label",
    "work_id",
    "title",
    "doi",
    "date",
    "year",
    "TA",
    "max_toa_votes",
    "max_toafirst_votes",
    "max_toalate_votes",
    "max_agreement_ratio",
    "n_supporting_settings",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def git_head(project: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(project), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve()
    default_project = here.parents[2]

    p = argparse.ArgumentParser()
    p.add_argument(
        "--project-dir",
        type=Path,
        default=default_project,
        help="Root of the no-distance-filter weak-signals-scientific-papers tree.",
    )
    p.add_argument(
        "--min-toafirst-votes",
        type=int,
        default=DEFAULT_MIN_TOAFIRST_VOTES,
        help="Minimum TOAfirst model votes for the qualitative case-study pool.",
    )
    return p.parse_args()


def build_readme(
    source_count: int,
    case_count: int,
    min_votes: int,
    summary: pd.DataFrame,
    source_hash: str,
) -> str:
    rows = []
    for _, r in summary.iterrows():
        rows.append(
            f"| {r['topic_label']} | {int(r['screening_candidates'])} | "
            f"{int(r['case_study_candidates'])} |"
        )
    table_rows = "\n".join(rows)

    return f"""# Case studies — no-distance-filter experiment

This directory is the **canonical qualitative candidate pool** for the
no-distance-filter experiment.

It is generated from the validated no-distance weak-signal screening and does
not contain any hard-coded article-specific case study.

## Relationship to weak-signal screening

The source screening is:

```text
../weak_signal_screening/candidates.csv
```

The source contains **{source_count}** unique weak-signal candidates.

A source screening candidate has already satisfied the canonical rule:

```text
at least 8/9 embedding models classify the article as
TOAfirst OR TOAlate
in at least one parameter setting
```

For qualitative case-study inspection, this directory applies one additional,
transparent criterion:

```text
max_toafirst_votes >= {min_votes}
```

Therefore every row in `case_study_candidates.csv`:

1. is already one of the validated {source_count} no-distance screening candidates;
2. has at least {min_votes}/9 `TOAfirst` votes in a supporting parameter setting.

This makes the case-study pool a strict, reproducible subset of the canonical
no-distance screening rather than an independent or hard-coded selection.

## Counts

| Corpus | Screening candidates | Case-study candidates |
|---|---:|---:|
{table_rows}
| **Total** | **{source_count}** | **{case_count}** |

The exact number of case-study candidates is data-derived at generation time;
it is not hard-coded.

## Files

### `case_study_candidates.csv`

One row per no-distance screening candidate satisfying:

```text
max_toafirst_votes >= {min_votes}
```

Candidates are sorted deterministically by corpus, TOAfirst agreement,
overall TOA agreement, number of supporting settings, year, and candidate ID.

This file is the candidate pool for future manual scientific interpretation.
It is **not** a list of manually confirmed weak signals.

### `case_study_summary_by_topic.csv`

Counts of screening candidates and case-study candidates by corpus.

### `provenance.json`

Records:

- the no-distance screening source path;
- SHA-256 of the exact source `candidates.csv`;
- source screening count;
- selection rule;
- generated case-study count;
- counts by corpus;
- code revision when available.

## Deliberately excluded artifacts

This canonical directory does **not** contain article-specific outputs such as:

```text
topic_creation_articles_<WORK_ID>_*.csv
topic_evolution_articles_<WORK_ID>_*.csv
```

and it does not contain scripts or results tied to any fixed work ID.

If a particular candidate is selected later for manual interpretation, its
detailed topic trajectory should be generated on demand in a separate
non-canonical/manual-analysis workspace. Such a manual case must not be
silently promoted into this directory.

## Why this differs from the previous directory

The previous no-distance `case_studies/` contents were byte-identical to the
filtered experiment's case-study artifacts and included filtered,
article-specific material. Those artifacts were therefore removed.

The present directory is rebuilt exclusively from the validated no-distance
screening source.

## Provenance

Source SHA-256:

```text
{source_hash}
```

Generated by:

```text
scripts/case_studies/build_no_distance_case_study_candidates.py
```

Validated by:

```text
scripts/case_studies/validate_no_distance_case_study_candidates.py
```
"""


def main() -> None:
    args = parse_args()
    project = args.project_dir.resolve()
    min_votes = int(args.min_toafirst_votes)

    if not (1 <= min_votes <= 9):
        raise SystemExit("--min-toafirst-votes must be between 1 and 9.")

    screening_dir = project / "results" / "final_540" / "weak_signal_screening"
    source = screening_dir / "candidates.csv"
    out_dir = project / "results" / "final_540" / "case_studies"

    if not source.is_file():
        raise FileNotFoundError(f"Missing canonical no-distance screening source: {source}")

    df = pd.read_csv(source)

    missing = sorted(REQUIRED_COLUMNS - set(df.columns))
    if missing:
        raise RuntimeError(f"Missing screening columns: {missing}")

    if len(df) != EXPECTED_SCREENING_CANDIDATES:
        raise RuntimeError(
            f"Expected {EXPECTED_SCREENING_CANDIDATES} no-distance screening candidates, "
            f"found {len(df)}. Refusing to build from the wrong source."
        )

    if df["candidate_id"].duplicated().any():
        raise RuntimeError("Duplicate candidate_id values in screening source.")

    topic_counts = df.groupby("topic_slug").size().to_dict()
    if topic_counts != EXPECTED_BY_TOPIC:
        raise RuntimeError(
            f"Unexpected no-distance screening counts by topic: {topic_counts}; "
            f"expected {EXPECTED_BY_TOPIC}."
        )

    if (pd.to_numeric(df["max_toa_votes"], errors="coerce") < 8).any():
        raise RuntimeError("Source contains a candidate with max_toa_votes < 8.")

    numeric = [
        "max_toa_votes",
        "max_toafirst_votes",
        "max_toalate_votes",
        "max_agreement_ratio",
        "n_supporting_settings",
        "year",
    ]
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    pool = df[df["max_toafirst_votes"] >= min_votes].copy()
    if pool.empty:
        raise RuntimeError("No case-study candidates satisfy the requested TOAfirst threshold.")

    pool["case_study_selection_rule"] = (
        f"canonical_no_distance_screening_candidate_and_max_toafirst_votes>={min_votes}"
    )

    pool = pool.sort_values(
        [
            "topic_slug",
            "max_toafirst_votes",
            "max_toa_votes",
            "n_supporting_settings",
            "year",
            "candidate_id",
        ],
        ascending=[True, False, False, False, True, True],
        na_position="last",
    ).reset_index(drop=True)

    source_by_topic = (
        df.groupby(["topic_slug", "topic_label"], as_index=False)
        .size()
        .rename(columns={"size": "screening_candidates"})
    )
    case_by_topic = (
        pool.groupby(["topic_slug", "topic_label"], as_index=False)
        .size()
        .rename(columns={"size": "case_study_candidates"})
    )
    summary = source_by_topic.merge(
        case_by_topic, on=["topic_slug", "topic_label"], how="left"
    )
    summary["case_study_candidates"] = summary["case_study_candidates"].fillna(0).astype(int)
    summary["share_of_screening_candidates"] = (
        summary["case_study_candidates"] / summary["screening_candidates"]
    )

    # The caller is expected to remove the stale directory before execution.
    out_dir.mkdir(parents=True, exist_ok=True)

    allowed_existing = {
        "case_study_candidates.csv",
        "case_study_summary_by_topic.csv",
        "provenance.json",
        "README.md",
    }
    unexpected = [
        p.name for p in out_dir.iterdir()
        if p.name not in allowed_existing
    ]
    if unexpected:
        raise RuntimeError(
            "Refusing to mix canonical no-distance case-study outputs with stale files: "
            + ", ".join(sorted(unexpected))
        )

    source_hash = sha256(source)

    pool.to_csv(out_dir / "case_study_candidates.csv", index=False)
    summary.to_csv(out_dir / "case_study_summary_by_topic.csv", index=False)

    provenance = {
        "schema_version": 1,
        "experiment": "no_distance_filter",
        "source_screening_path": str(source.relative_to(project)),
        "source_screening_sha256": source_hash,
        "source_screening_candidates": int(len(df)),
        "expected_source_screening_candidates": EXPECTED_SCREENING_CANDIDATES,
        "selection_rule": {
            "source_requirement": "canonical screening candidate (max_toa_votes >= 8)",
            "case_study_requirement": f"max_toafirst_votes >= {min_votes}",
            "min_toafirst_votes": min_votes,
            "top_n": None,
            "hard_coded_work_ids": False,
        },
        "case_study_candidates": int(len(pool)),
        "counts_by_topic": {
            r["topic_slug"]: {
                "screening_candidates": int(r["screening_candidates"]),
                "case_study_candidates": int(r["case_study_candidates"]),
            }
            for _, r in summary.iterrows()
        },
        "generator": "scripts/case_studies/build_no_distance_case_study_candidates.py",
        "git_head": git_head(project),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    (out_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    (out_dir / "README.md").write_text(
        build_readme(len(df), len(pool), min_votes, summary, source_hash),
        encoding="utf-8",
    )

    print("NO_DISTANCE_CASE_STUDIES_BUILD=OK")
    print(f"source_screening_candidates={len(df)}")
    print(f"min_toafirst_votes={min_votes}")
    print(f"case_study_candidates={len(pool)}")
    for _, r in summary.iterrows():
        print(
            f"{r['topic_slug']}: screening={int(r['screening_candidates'])} "
            f"case_studies={int(r['case_study_candidates'])}"
        )


if __name__ == "__main__":
    main()
