from __future__ import annotations

import copy
import inspect
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from scripts.lib.final_540 import (
    validate_canonical_configuration_mapping,
)
from scripts.pipeline.build_final_540_artifacts import (
    FAMILIES,
    METADATA_FILENAMES,
    PUBLISH_DIRECTORIES,
    build,
)
from scripts.screening.generate_weak_signal_candidate_listing import (
    promote_screening,
)
from scripts.screening.validate_weak_signal_candidate_listing import (
    ScreeningValidationError,
    read_csv_strict,
    reject_machine_paths,
    validate_provenance,
    validate_screening,
    validate_source_runs,
)
from scripts.screening.weak_signal_schema import (
    APPEARANCE_EVOLUTION_COLUMNS,
    CANDIDATE_COLUMNS,
    EXPECTED_CANDIDATES,
    EXPECTED_MODEL_VOTES,
    EXPECTED_RUNS,
    EXPECTED_SUPPORTING_CONFIGURATIONS,
    SOURCE_RUN_COLUMNS,
    SUPPORT_COLUMNS,
    VOTE_COLUMNS,
)


PROJECT = Path(__file__).resolve().parents[1]
FINAL_ROOT = PROJECT / "results/final_540"
SOURCE = (
    FINAL_ROOT
    / "source_data"
    / "topic_modeling_configurations_540.csv"
)
SCREENING = FINAL_ROOT / "weak_signal_screening"
OBSOLETE_COMMIT = "abe932adf782febf42ae0291efdcd006392f90b3"


class ScreeningRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.canonical = pd.read_csv(SOURCE)
        cls.runs = pd.read_csv(SCREENING / "source_runs.csv")
        cls.candidates = pd.read_csv(SCREENING / "candidates.csv")
        cls.support = pd.read_csv(
            SCREENING / "supporting_configurations.csv"
        )
        cls.votes = pd.read_csv(SCREENING / "model_votes.csv")
        cls.provenance = json.loads(
            (SCREENING / "provenance.json").read_text(encoding="utf-8")
        )

    def test_deep_validation_parses_every_artifact(self) -> None:
        audit = validate_screening(
            SCREENING,
            source_path=SOURCE,
            project=PROJECT,
        )
        self.assertEqual(audit["validated_runs"], EXPECTED_RUNS)
        self.assertEqual(audit["candidates"], EXPECTED_CANDIDATES)
        self.assertEqual(
            audit["supporting_configurations"],
            EXPECTED_SUPPORTING_CONFIGURATIONS,
        )
        self.assertEqual(audit["model_vote_rows"], EXPECTED_MODEL_VOTES)
        self.assertEqual(audit["csv_files"], 6_742)
        self.assertEqual(audit["json_files"], 1_124)

    def test_rejects_legacy_configuration_id_mapping(self) -> None:
        wrong = self.runs.copy()
        wrong["config_id"] = wrong["config_id"].shift(
            1,
            fill_value=wrong["config_id"].iloc[-1],
        )
        with self.assertRaisesRegex(
            (ScreeningValidationError, ValueError),
            "duplicate config_id|mapping|differs from",
        ):
            validate_source_runs(wrong, self.canonical)

        remapped = self.canonical.copy()
        remapped["config_id"] = (
            remapped["config_id"].astype(int) + 1
        ) % EXPECTED_RUNS
        with self.assertRaisesRegex(ValueError, "wrong_ids=540"):
            validate_canonical_configuration_mapping(
                remapped,
                project_dir=PROJECT,
            )

    def test_rejects_headerless_zero_row_csv(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evolution.csv"
            path.write_text("\n", encoding="utf-8")
            with self.assertRaisesRegex(
                ScreeningValidationError,
                "Unreadable or headerless",
            ):
                read_csv_strict(
                    path,
                    APPEARANCE_EVOLUTION_COLUMNS,
                )

    def test_zero_row_csv_with_headers_is_valid(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "evolution.csv"
            pd.DataFrame(
                columns=APPEARANCE_EVOLUTION_COLUMNS
            ).to_csv(path, index=False)
            frame = read_csv_strict(
                path,
                APPEARANCE_EVOLUTION_COLUMNS,
            )
            self.assertTrue(frame.empty)

    def test_rejects_machine_specific_absolute_path(self) -> None:
        payload = {
            "reference_configuration": {
                "trajectory_path": (
                    "/home/shebli/project/outputs/runs/"
                    "document_trajectories.parquet"
                )
            }
        }
        with self.assertRaisesRegex(
            ScreeningValidationError,
            "Machine-specific absolute path",
        ):
            reject_machine_paths(payload, location="candidate.json")

    def test_rejects_stale_source_hash_and_foreign_commit(self) -> None:
        stale = copy.deepcopy(self.provenance)
        stale["canonical_source_sha256"] = "0" * 64
        with self.assertRaisesRegex(
            ScreeningValidationError,
            "canonical_source_sha256 mismatch",
        ):
            validate_provenance(
                stale,
                source_path=SOURCE,
                candidates=self.candidates,
                support=self.support,
                votes=self.votes,
                canonical_models=set(
                    self.canonical["model_slug"].astype(str)
                ),
                expected_code_source_commit=None,
            )

        with self.assertRaisesRegex(
            ScreeningValidationError,
            "stale or foreign",
        ):
            validate_provenance(
                self.provenance,
                source_path=SOURCE,
                candidates=self.candidates,
                support=self.support,
                votes=self.votes,
                canonical_models=set(
                    self.canonical["model_slug"].astype(str)
                ),
                expected_code_source_commit="f" * 40,
            )

    def test_final_pipeline_rebuilds_and_publishes_screening(self) -> None:
        self.assertIn("weak_signal_screening", PUBLISH_DIRECTORIES)
        source = inspect.getsource(build)
        self.assertIn(
            "generate_weak_signal_candidate_listing.py",
            source,
        )
        self.assertIn("validate_final_provenance", source)

    def test_atomic_promotion_refuses_leftover_backup(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            staged = root / "staged"
            output = root / "screening"
            backup = root / ".screening.backup"
            staged.mkdir()
            output.mkdir()
            backup.mkdir()
            (output / "sentinel.txt").write_text(
                "old-valid",
                encoding="utf-8",
            )
            with self.assertRaises(FileExistsError):
                promote_screening(staged, output)
            self.assertEqual(
                (output / "sentinel.txt").read_text(encoding="utf-8"),
                "old-valid",
            )

    def test_figure_metadata_has_defined_non_self_referential_provenance(
        self,
    ) -> None:
        for family in FAMILIES:
            path = (
                FINAL_ROOT
                / "figure_data"
                / family
                / METADATA_FILENAMES[family]
            )
            payload = json.loads(path.read_text(encoding="utf-8"))
            self.assertNotIn("git_commit", payload)
            self.assertNotIn("source_summary_sha256", payload)
            self.assertEqual(
                payload["canonical_source_sha256"],
                self.provenance["canonical_source_sha256"],
            )
            self.assertRegex(
                payload["code_source_commit"],
                r"^[0-9a-f]{40}$",
            )
            self.assertNotEqual(
                payload["code_source_commit"],
                OBSOLETE_COMMIT,
            )
            self.assertTrue(
                payload["canonical_source_sha256_semantics"]
            )
            self.assertTrue(payload["code_source_commit_semantics"])
            checksums = payload.get("source_checksums_sha256")
            if checksums is not None:
                self.assertNotIn(
                    "topic_modeling_all_runs_summary.csv",
                    checksums,
                )
                self.assertEqual(
                    checksums[
                        "results/final_540/source_data/"
                        "topic_modeling_configurations_540.csv"
                    ],
                    payload["canonical_source_sha256"],
                )


if __name__ == "__main__":
    unittest.main()
