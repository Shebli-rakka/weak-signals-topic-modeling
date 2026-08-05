from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd


REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts/preprocessing/filter_separate_topics.py"


def make_input(root: Path) -> Path:
    input_dir = root / "raw"
    (input_dir / "global_files_filtered").mkdir(parents=True)
    (input_dir / "topic_files_filtered/works2text_byTopic").mkdir(parents=True)
    work_ids = [f"W{i}" for i in range(5)]
    pd.DataFrame(
        {
            "work_id": work_ids,
            "matched_topic_id": ["T10320"] * 5,
            "topic_distance": [0.05, 0.099, 0.10, 0.25, None],
            "topic_score": [0.95, 0.901, 0.90, 0.75, None],
        }
    ).to_csv(input_dir / "rapport_selection_work_ids_with_scores.csv", index=False)
    pd.DataFrame(
        {"work_id": work_ids, "year": [2000, 2001, 2002, 2003, 2004]}
    ).to_parquet(
        input_dir / "global_files_filtered/work2date_filtered.parquet",
        index=False,
    )
    pd.DataFrame(
        {"work_id": work_ids, "doi": [f"10.1/{i}" for i in range(5)]}
    ).to_parquet(
        input_dir / "global_files_filtered/work2doi_filtered.parquet",
        index=False,
    )
    text = " ".join(["scientific"] * 30)
    pd.DataFrame(
        {
            "work_id": work_ids,
            "title": [f"Paper {i}" for i in range(5)],
            "text": [text] * 5,
        }
    ).to_parquet(
        input_dir / "topic_files_filtered/works2text_byTopic/part.parquet",
        index=False,
    )
    return input_dir


def run_preprocessing(input_dir: Path, output_dir: Path, apply: bool) -> None:
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input-dir",
            str(input_dir),
            "--output-dir",
            str(output_dir),
            "--topics",
            "T10320",
            "--apply-distance-filter",
            str(apply).lower(),
            "--distance-threshold",
            "0.1",
            "--min-year",
            "1980",
            "--min-words",
            "20",
            "--upper-quantile",
            "0.995",
            "--require-english",
            "false",
        ],
        cwd=REPO,
        check=True,
        capture_output=True,
        text=True,
    )


class NoDistancePreprocessingTests(unittest.TestCase):
    def test_no_distance_mode_retains_every_selected_topic_row_at_step_01(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = make_input(root)
            output = root / "no_distance"
            run_preprocessing(input_dir, output, apply=False)

            base = output / "by_topic/T10320_neural_networks"
            filtering = pd.read_csv(base / "reports/filtering_summary.csv")
            distance = filtering.iloc[1]
            self.assertEqual(distance["step"], "step_01_distance_filter_skipped")
            self.assertEqual(int(distance["rows_before"]), 5)
            self.assertEqual(int(distance["rows_after"]), 5)
            self.assertEqual(int(distance["rows_removed"]), 0)
            step = pd.read_parquet(
                base / "intermediate/step_01_distance_filter_skipped.parquet"
            )
            self.assertEqual(len(step), 5)
            self.assertEqual(int((step["topic_distance"] >= 0.1).sum()), 2)
            self.assertEqual(int(step["topic_distance"].isna().sum()), 1)

            summary = pd.read_csv(
                output / "comparison/separate_topics_summary.csv"
            ).iloc[0]
            self.assertFalse(bool(summary["distance_filter_applied"]))
            self.assertEqual(int(summary["distance_rows_before"]), 5)
            self.assertEqual(int(summary["distance_rows_after"]), 5)
            self.assertEqual(
                int(summary["distance_rows_at_or_above_threshold_after_step"]),
                2,
            )
            quality = (base / "reports/final_quality_checks.txt").read_text()
            self.assertIn("PASS | topic distance filter disabled", quality)
            contract = json.loads(
                (output / "reports/preprocessing_contract.json").read_text()
            )
            self.assertEqual(contract["experiment"], "no-distance-filter")
            self.assertFalse(contract["apply_distance_filter"])
            self.assertFalse(contract["distance_threshold_active"])
            self.assertTrue(contract["upstream_topic_selection_preserved"])

    def test_canonical_mode_keeps_strict_less_than_semantics(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            input_dir = make_input(root)
            output = root / "canonical"
            run_preprocessing(input_dir, output, apply=True)

            base = output / "by_topic/T10320_neural_networks"
            filtering = pd.read_csv(base / "reports/filtering_summary.csv")
            distance = filtering.iloc[1]
            self.assertEqual(distance["step"], "step_01_distance_filtered")
            self.assertEqual(int(distance["rows_before"]), 5)
            self.assertEqual(int(distance["rows_after"]), 2)
            kept = pd.read_parquet(
                base / "intermediate/step_01_distance_filtered.parquet"
            )
            self.assertTrue((kept["topic_distance"] < 0.1).all())
            self.assertNotIn(0.1, kept["topic_distance"].tolist())

    def test_shell_launcher_forwards_the_explicit_mode(self) -> None:
        source = (
            REPO / "scripts/preprocessing/run_preprocessing.sh"
        ).read_text(encoding="utf-8")
        self.assertIn("PREPROCESSING_APPLY_DISTANCE_FILTER", source)
        self.assertIn('--apply-distance-filter "${APPLY_DISTANCE_FILTER}"', source)

    def test_invalid_boolean_is_rejected(self) -> None:
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--apply-distance-filter", "maybe"],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("Expected a boolean value", result.stderr)

    def test_downstream_outputs_are_bound_to_the_exact_input_dataset(self) -> None:
        embedding_source = (
            REPO / "scripts/pipeline/compute_embeddings.py"
        ).read_text(encoding="utf-8")
        modeling_source = (
            REPO / "scripts/pipeline/run_topic_modeling_config.py"
        ).read_text(encoding="utf-8")
        self.assertIn('"input_dataset_sha256": input_dataset_sha256', embedding_source)
        self.assertIn(
            'existing.get("input_dataset_sha256", "")',
            embedding_source,
        )
        self.assertIn('"input_dataset_sha256": input_dataset_sha256', modeling_source)
        self.assertIn(
            'existing.get("input_dataset_sha256", "")',
            modeling_source,
        )

    def test_experiment_launchers_are_guarded_and_use_fresh_outputs(self) -> None:
        preprocessing = (
            REPO / "scripts/submit_no_distance_preprocessing_cluster.sh"
        ).read_text(encoding="utf-8")
        downstream = (
            REPO / "scripts/launch_no_distance_experiment_cluster.sh"
        ).read_text(encoding="utf-8")
        self.assertIn('PREPROCESSING_APPLY_DISTANCE_FILTER,,}', preprocessing)
        self.assertIn('find "${FILTERED_DIR}" -mindepth 1', preprocessing)
        self.assertIn("--mode no-distance-filter", downstream)
        self.assertIn("outputs/verified_recompute/embeddings", downstream)
        self.assertIn("--array=0,180,360", downstream)
        self.assertIn("--array=0-539%3", downstream)
        self.assertNotIn("historical-reuse", downstream)


if __name__ == "__main__":
    unittest.main()
