#!/usr/bin/env python3
"""Validate canonical no-distance-filter case-study candidate artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd


EXPECTED_SCREENING_CANDIDATES = 1048
EXPECTED_BY_TOPIC = {
    "T10211_drug_discovery": 431,
    "T10320_neural_networks": 430,
    "T11273_gnn": 187,
}
ALLOWED_FILES = {
    "README.md",
    "case_study_candidates.csv",
    "case_study_summary_by_topic.csv",
    "provenance.json",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def parse_args():
    here = Path(__file__).resolve()
    p = argparse.ArgumentParser()
    p.add_argument("--project-dir", type=Path, default=here.parents[2])
    return p.parse_args()


def main() -> None:
    args = parse_args()
    project = args.project_dir.resolve()

    screening = project / "results/final_540/weak_signal_screening/candidates.csv"
    out_dir = project / "results/final_540/case_studies"

    required = {out_dir / x for x in ALLOWED_FILES}
    missing = sorted(str(p) for p in required if not p.is_file())
    if missing:
        raise RuntimeError(f"Missing case-study artifacts: {missing}")

    unexpected = sorted(p.name for p in out_dir.iterdir() if p.name not in ALLOWED_FILES)
    if unexpected:
        raise RuntimeError(f"Unexpected/hard-coded case-study artifacts remain: {unexpected}")

    # Fail closed on article-specific filenames.
    for p in out_dir.rglob("*"):
        name = p.name
        if re.search(r"W\d{5,}", name) or name.startswith("topic_creation_articles_") or name.startswith("topic_evolution_articles_"):
            raise RuntimeError(f"Hard-coded/article-specific artifact found: {p}")

    src = pd.read_csv(screening)
    pool = pd.read_csv(out_dir / "case_study_candidates.csv")
    summary = pd.read_csv(out_dir / "case_study_summary_by_topic.csv")
    prov = json.loads((out_dir / "provenance.json").read_text(encoding="utf-8"))

    if len(src) != EXPECTED_SCREENING_CANDIDATES:
        raise RuntimeError(f"Wrong screening source count: {len(src)}")

    counts = src.groupby("topic_slug").size().to_dict()
    if counts != EXPECTED_BY_TOPIC:
        raise RuntimeError(f"Wrong screening counts by topic: {counts}")

    if src["candidate_id"].duplicated().any():
        raise RuntimeError("Duplicate source candidate IDs.")
    if pool["candidate_id"].duplicated().any():
        raise RuntimeError("Duplicate case-study candidate IDs.")

    source_ids = set(src["candidate_id"].astype(str))
    pool_ids = set(pool["candidate_id"].astype(str))
    if not pool_ids <= source_ids:
        raise RuntimeError("Case-study pool contains candidates outside canonical screening.")

    min_votes = int(prov["selection_rule"]["min_toafirst_votes"])
    expected_ids = set(
        src.loc[
            pd.to_numeric(src["max_toafirst_votes"], errors="coerce") >= min_votes,
            "candidate_id",
        ].astype(str)
    )
    if pool_ids != expected_ids:
        raise RuntimeError(
            f"Case-study candidate set mismatch: actual={len(pool_ids)} expected={len(expected_ids)}"
        )

    if (pd.to_numeric(pool["max_toafirst_votes"], errors="coerce") < min_votes).any():
        raise RuntimeError("Candidate below configured TOAfirst threshold.")

    if (pd.to_numeric(pool["max_toa_votes"], errors="coerce") < 8).any():
        raise RuntimeError("Case-study candidate does not satisfy canonical 8/9 TOA screening.")

    if prov.get("experiment") != "no_distance_filter":
        raise RuntimeError("Provenance experiment is not no_distance_filter.")

    if prov.get("source_screening_sha256") != sha256(screening):
        raise RuntimeError("Screening source SHA-256 mismatch.")

    if int(prov.get("source_screening_candidates", -1)) != len(src):
        raise RuntimeError("Provenance screening count mismatch.")

    if int(prov.get("case_study_candidates", -1)) != len(pool):
        raise RuntimeError("Provenance case-study count mismatch.")

    summary_screening = int(summary["screening_candidates"].sum())
    summary_cases = int(summary["case_study_candidates"].sum())
    if summary_screening != len(src) or summary_cases != len(pool):
        raise RuntimeError("Summary totals do not match source/case-study files.")

    readme = (out_dir / "README.md").read_text(encoding="utf-8")
    if "hard-coded" not in readme or "no-distance-filter" not in readme:
        raise RuntimeError("README does not document no-distance/hard-coded policy.")

    print("NO_DISTANCE_CASE_STUDIES_VALIDATION=OK")
    print(f"source_screening_candidates={len(src)}")
    print(f"case_study_candidates={len(pool)}")
    print(f"min_toafirst_votes={min_votes}")
    print(f"source_sha256={sha256(screening)}")


if __name__ == "__main__":
    main()
