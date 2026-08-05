from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def common_values(*, project: Path, filtered: Path | None = None) -> dict[str, str]:
    env = os.environ.copy()
    env["PROJECT_DIR"] = str(project)
    if filtered is None:
        env.pop("FILTERED_DIR", None)
    else:
        env["FILTERED_DIR"] = str(filtered)
    code = """
import json
from scripts.lib.common import FILTERED_DIR, topic_dataset_path
print(json.dumps({
    "filtered_dir": str(FILTERED_DIR),
    "dataset": str(topic_dataset_path("T10320_neural_networks")),
}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


class PipelineContractTests(unittest.TestCase):
    def test_default_dataset_path_keeps_portable_delivery_layout(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            project = Path(temporary) / "delivery" / "code" / "repository"
            values = common_values(project=project)
        self.assertEqual(
            values["dataset"],
            "../../data/processed/T10320_neural_networks/unique_articles.parquet",
        )

    def test_filtered_dir_override_is_used_by_grid_builders(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "delivery" / "code" / "repository"
            filtered = root / "custom-processed"
            values = common_values(project=project, filtered=filtered)
            self.assertEqual(values["filtered_dir"], str(filtered.resolve()))
            self.assertEqual(
                values["dataset"],
                str(
                    filtered.resolve()
                    / "T10320_neural_networks"
                    / "unique_articles.parquet"
                ),
            )

    def test_preprocessing_publishes_the_canonical_consumer_files(self) -> None:
        source = (
            REPO / "scripts/preprocessing/filter_separate_topics.py"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'canonical_topic_dir(output_dir, topic_id) / "unique_articles.parquet"',
            source,
        )
        self.assertIn(
            'canonical_topic_dir(output_dir, topic_id) / "article_topic_dataset.parquet"',
            source,
        )

    def test_launcher_requires_an_explicit_embedding_provenance_mode(self) -> None:
        launcher = REPO / "scripts/submit_topic_modeling_pipeline_cluster.sh"
        help_result = subprocess.run(
            ["bash", str(launcher), "--help"],
            cwd=REPO,
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertIn("historical-reuse", help_result.stdout)
        self.assertIn("verified-recompute", help_result.stdout)

        missing_mode = subprocess.run(
            ["bash", str(launcher)],
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        self.assertEqual(missing_mode.returncode, 2)
        self.assertIn(
            "EXPLICIT_TOPIC_MODELING_MODE_REQUIRED",
            missing_mode.stderr,
        )

    def test_historical_activation_creates_a_relative_link(self) -> None:
        source = (
            REPO / "scripts/activate_canonical_embeddings.sh"
        ).read_text(encoding="utf-8")
        self.assertIn(
            'realpath --relative-to="$(dirname "$RUNTIME_PATH")"',
            source,
        )
        self.assertIn('ln -s "$RELATIVE_ROOT" "$RUNTIME_PATH"', source)

    def test_embedding_computation_does_not_auto_skip_historical_data(self) -> None:
        source = (
            REPO / "scripts/pipeline/compute_embeddings.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("REUSING_CANONICAL_EMBEDDINGS", source)
        self.assertIn(
            "Refusing to write into the historical canonical embeddings",
            source,
        )


if __name__ == "__main__":
    unittest.main()
