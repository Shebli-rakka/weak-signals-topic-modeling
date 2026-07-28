from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.analysis.build_inter_model_agreement_figure_data import (
    SETTING_COLUMNS,
    fleiss_kappa_and_majority,
    select_best_agreement_settings,
)
from scripts.lib.common import load_models
from scripts.lib.final_540 import (
    CONFIGURATION_KEY,
    EXPECTED_CONFIG_IDS,
    select_best_integration_configs,
    validate_final_source,
)
from scripts.pipeline.build_final_540_artifacts import (
    validate_figure_files,
)


PROJECT = Path(__file__).resolve().parents[1]
FINAL_ROOT = PROJECT / "results/final_540"


def valid_source_frame() -> pd.DataFrame:
    grid = pd.read_csv(PROJECT / "configs/experiment_grid.csv")
    frame = grid.copy()
    frame["n_articles"] = 100
    frame["n_final_clusters"] = 5
    frame["n_final_outliers"] = 20
    frame["final_noise_ratio"] = 0.2
    frame["n_global_topics"] = 6
    frame["theta_integrat_p90"] = 4.0
    frame["n_outlier_phase_documents"] = 20
    frame["n_integrated_outliers"] = 0
    frame["silhouette_sampled_final_window"] = 0.3
    for column in [
        "n_TOAfirst",
        "n_TOAlate",
        "n_TODlate",
        "n_Tlate",
        "n_Orecent",
        "n_Oold",
    ]:
        frame[column] = 0
    frame["n_Tfirst"] = frame["n_articles"]
    frame["summary_path"] = (
        frame["run_output_dir"].astype(str)
        + "/topic_modeling_summary.csv"
    )
    return frame


class FinalSourceValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = valid_source_frame()

    def test_accepts_exact_grid(self) -> None:
        audit = validate_final_source(self.source)
        self.assertEqual(audit["rows"], 540)
        self.assertEqual(audit["config_id_min"], 0)
        self.assertEqual(audit["config_id_max"], 539)
        self.assertEqual(
            self.source[CONFIGURATION_KEY].drop_duplicates().shape[0],
            540,
        )

    def test_rejects_539_rows(self) -> None:
        with self.assertRaisesRegex(ValueError, "row count is 539"):
            validate_final_source(self.source.iloc[:-1].copy())

    def test_rejects_541_rows(self) -> None:
        extra = pd.concat(
            [self.source, self.source.iloc[[0]]],
            ignore_index=True,
        )
        with self.assertRaisesRegex(ValueError, "row count is 541"):
            validate_final_source(extra)

    def test_rejects_duplicate_and_unexpected_ids(self) -> None:
        duplicate = self.source.copy()
        duplicate.loc[duplicate.index[-1], "config_id"] = 0
        with self.assertRaisesRegex(ValueError, "coverage mismatch"):
            validate_final_source(duplicate)

        unexpected = self.source.copy()
        unexpected.loc[unexpected.index[-1], "config_id"] = 540
        with self.assertRaisesRegex(ValueError, "unexpected=\\[540\\]"):
            validate_final_source(unexpected)


class ScientificRegressionTests(unittest.TestCase):
    def test_archived_source_has_canonical_ids_and_best_selection(self) -> None:
        source = pd.read_csv(
            FINAL_ROOT
            / "source_data/topic_modeling_configurations_540.csv"
        )
        validate_final_source(source)
        self.assertEqual(
            set(pd.to_numeric(source["config_id"]).astype(int)),
            EXPECTED_CONFIG_IDS,
        )
        observed = (
            select_best_integration_configs(source)
            .groupby("topic_slug")["config_id"]
            .apply(list)
            .to_dict()
        )
        self.assertEqual(
            observed,
            {
                "T10211_drug_discovery": [400, 402, 420, 422, 520],
                "T10320_neural_networks": [40, 42, 62, 60, 80],
                "T11273_gnn": [220, 222, 260, 262, 300],
            },
        )

    def test_agreement_selection_matches_archived_result(self) -> None:
        data_dir = FINAL_ROOT / "figure_data/inter_model_agreement"
        summary = pd.read_csv(
            data_dir / "inter_model_agreement_summary.csv"
        )
        archived = pd.read_csv(
            data_dir
            / "inter_model_agreement_best_settings_by_topic.csv"
        )
        scored, selected = select_best_agreement_settings(summary)
        self.assertEqual(len(scored), 60)
        comparison = SETTING_COLUMNS + ["selection_score"]
        observed = selected[comparison].sort_values(
            "topic_slug"
        ).reset_index(drop=True)
        expected = archived[comparison].sort_values(
            "topic_slug"
        ).reset_index(drop=True)
        pd.testing.assert_frame_equal(
            observed,
            expected,
            check_exact=False,
            atol=1e-12,
            rtol=0,
        )

    def test_agreement_math_known_cases(self) -> None:
        identical = np.full((4, 9), "TOA", dtype=object)
        kappa, majority = fleiss_kappa_and_majority(identical)
        self.assertEqual(kappa, 1.0)
        self.assertEqual(majority, 1.0)


class RevisionAndInventoryTests(unittest.TestCase):
    def test_every_model_revision_is_immutable_and_propagated(self) -> None:
        models = load_models()
        self.assertEqual(len(models), 9)
        revisions = {
            model["model_slug"]: model["revision"]
            for model in models
        }
        tasks = pd.read_csv(PROJECT / "configs/embedding_tasks.csv")
        grid = pd.read_csv(PROJECT / "configs/experiment_grid.csv")
        self.assertEqual(len(tasks), 27)
        self.assertEqual(len(grid), 540)
        self.assertEqual(set(grid["config_id"]), EXPECTED_CONFIG_IDS)
        self.assertEqual(list(range(535, 540)), [535, 536, 537, 538, 539])
        for frame in (tasks, grid):
            expected = frame["model_slug"].map(revisions)
            self.assertTrue(frame["model_revision"].eq(expected).all())

    def test_final_figure_inventory(self) -> None:
        pngs = sorted((FINAL_ROOT / "figures").rglob("*.png"))
        pdfs = sorted((FINAL_ROOT / "figures").rglob("*.pdf"))
        self.assertEqual(len(pngs), 44)
        self.assertEqual(len(pdfs), 44)
        self.assertEqual(
            {path.stem for path in pngs},
            {path.stem for path in pdfs},
        )
        self.assertTrue(all(path.stat().st_size > 0 for path in pngs))
        self.assertTrue(all(path.stat().st_size > 0 for path in pdfs))
        validate_figure_files(FINAL_ROOT)


if __name__ == "__main__":
    unittest.main()
