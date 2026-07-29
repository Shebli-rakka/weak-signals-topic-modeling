"""Shared schemas and invariants for final weak-signal screening artifacts."""

from __future__ import annotations

from pathlib import Path

from scripts.lib.final_540 import (
    CANONICAL_SOURCE_SHA256_SEMANTICS,
    CODE_SOURCE_COMMIT_SEMANTICS,
    PROVENANCE_SCHEMA_VERSION,
)

EXPECTED_RUNS = 540
EXPECTED_SETTINGS = 60
EXPECTED_MODELS = 9
EXPECTED_CANDIDATES = 1_123
EXPECTED_SUPPORTING_CONFIGURATIONS = 5_656
EXPECTED_MODEL_VOTES = 50_904
MIN_TOA_VOTES = 8

EXPECTED_TOPICS = {
    "T10211_drug_discovery",
    "T10320_neural_networks",
    "T11273_gnn",
}
EXPECTED_DIMS = {2, 5, 10, 20, 30}
EXPECTED_ALIGNMENTS = {0.5, 0.7}
EXPECTED_HDBSCAN_PAIRS = {(5, 5), (10, 10)}
TOA_CASES = {"TOAfirst", "TOAlate"}
TAXONOMY_CASES = {
    "TOAfirst",
    "TOAlate",
    "TODlate",
    "Tfirst",
    "Tlate",
    "Orecent",
    "Oold",
}

TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T10320_neural_networks": "Neural Networks",
    "T11273_gnn": "Graph Neural Networks / GNN",
}

SETTING_KEY = (
    "topic_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
)
RUN_KEY = (
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
)

CANDIDATE_COLUMNS = (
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
)

SUPPORT_COLUMNS = (
    "candidate_id",
    "topic_slug",
    "topic_label",
    "work_id",
    "title",
    "doi",
    "date",
    "year",
    "TA",
    "setting_id",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "n_models",
    "toa_votes",
    "toafirst_votes",
    "toalate_votes",
    "agreement_ratio",
)

VOTE_COLUMNS = (
    "candidate_id",
    "topic_slug",
    "work_id",
    "setting_id",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "model_slug",
    "taxonomy_case",
    "is_toa_vote",
    "TT",
    "TI",
    "integration_delay_years",
    "global_topic_id_at_TI",
    "final_global_topic_id",
)

SOURCE_RUN_COLUMNS = (
    "config_id",
    "topic_id",
    "topic_slug",
    "model_id",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
    "run_output_dir",
    "summary_path",
)

CONTEXT_COLUMNS = (
    "work_id",
    "title",
    "doi",
    "date",
    "year",
    "taxonomy_case",
    "TA",
    "TT",
    "TI",
    "integration_delay_years",
    "global_topic_id_at_TI",
    "final_global_topic_id",
    "topic_score",
    "topic_distance",
)

APPEARANCE_EVOLUTION_COLUMNS = (
    "TA",
    "n_articles",
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
)

INTEGRATION_EVOLUTION_COLUMNS = (
    "TI",
    "n_integrated_articles",
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
)

TOP_LEVEL_CSV_SCHEMAS = {
    "candidates.csv": CANDIDATE_COLUMNS,
    "supporting_configurations.csv": SUPPORT_COLUMNS,
    "model_votes.csv": VOTE_COLUMNS,
    "source_runs.csv": SOURCE_RUN_COLUMNS,
}

CANDIDATE_CSV_SCHEMAS = {
    "supporting_configurations.csv": SUPPORT_COLUMNS,
    "model_votes.csv": VOTE_COLUMNS,
    "articles_at_topic_creation.csv": CONTEXT_COLUMNS,
    "articles_integrated_after_creation.csv": CONTEXT_COLUMNS,
    "evolution_by_appearance_year.csv": APPEARANCE_EVOLUTION_COLUMNS,
    "evolution_by_integration_year.csv": INTEGRATION_EVOLUTION_COLUMNS,
}

REQUIRED_CANDIDATE_FILES = {
    "candidate.json",
    *CANDIDATE_CSV_SCHEMAS,
}

REQUIRED_TOP_LEVEL_ITEMS = {
    "README.md",
    "provenance.json",
    "candidates",
    *TOP_LEVEL_CSV_SCHEMAS,
}

BANNED_COLUMNS = {
    "rank",
    "quality_score",
    "status",
    "creation_keywords",
    "after_keywords",
    "combined_keywords",
    "creation_keyword_coverage",
    "after_keyword_coverage",
    "repeated_title_ratio",
    "artifact_flags",
}

CANONICAL_SOURCE_RELATIVE = Path(
    "results/final_540/source_data/"
    "topic_modeling_configurations_540.csv"
)
SOURCE_HASH_SEMANTICS = CANONICAL_SOURCE_SHA256_SEMANTICS
CODE_COMMIT_SEMANTICS = CODE_SOURCE_COMMIT_SEMANTICS


def setting_id(dim: object, alignment: object, min_cluster_size: object) -> str:
    alignment_text = f"{float(alignment):g}".replace(".", "p")
    return (
        f"d{int(dim)}_align{alignment_text}_"
        f"mcs{int(min_cluster_size)}"
    )
