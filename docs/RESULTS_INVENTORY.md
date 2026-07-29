# Results Inventory

## Canonical final experiment

The canonical experiment is the 540-configuration grid summarized in:

```text
results/final_540/source_data/topic_modeling_configurations_540.csv
```

Expected content:

- 540 rows in total;
- 3 corpora;
- 9 embedding models;
- UMAP dimensions: `2`, `5`, `10`, `20`, `30`;
- cluster-alignment thresholds: `0.5`, `0.7`;
- HDBSCAN minimum cluster sizes: `5`, `10`;
- 180 configurations per corpus;
- 108 configurations per UMAP dimension.

The total follows:

```text
3 corpora × 9 models × 5 dimensions × 2 alignment thresholds × 2 minimum cluster sizes = 540
```

## Canonical result structure

```text
results/final_540/
├── summaries/
├── figures/
├── figure_data/
└── weak_signal_screening/
```

- `summaries/` contains consolidated tabular results derived from all runs.
- `figures/` contains publication-ready PNG and PDF figures.
- `figure_data/` contains the data used to reproduce the curated figures.
- `weak_signal_screening/` contains the exhaustive, unranked candidate listing.

## Figures

The main figure groups are:

```text
results/final_540/figures/global_metrics/
results/final_540/figures/silhouette_heatmaps/
results/final_540/figures/silhouette_summary/
results/final_540/figures/integration_delay/
results/final_540/figures/inter_model_agreement/
```

Where available, the corresponding reproducibility data are stored under the
same analysis name in:

```text
results/final_540/figure_data/
```

The curated figure directories replace older duplicate or partial figures in
working output folders.

## Weak-signal candidate listing

The final screening output is:

```text
results/final_540/weak_signal_screening/
```

Its top-level structure is:

```text
README.md
candidates.csv
supporting_configurations.csv
model_votes.csv
source_runs.csv
provenance.json
candidates/
```

Validated totals:

- source runs: 540;
- distinct candidates: 1,123;
- supporting-configuration rows: 5,656;
- model-vote rows: 50,904;
- candidate detail folders: 1,123;
- parseable screening CSV files: 6,742;
- parseable screening JSON files: 1,124.

Candidates by corpus:

- `T10211_drug_discovery`: 425;
- `T10320_neural_networks`: 479;
- `T11273_gnn`: 219.

This listing is exhaustive and unranked. It records candidate evidence across
the 540 runs but does not assign a quality score, a `strong/probable` label, or
an automatic scientific ranking. Scientific interpretation and case-study
selection remain separate steps.

Every zero-row screening table is still a schema-valid CSV with headers.
`source_runs.csv` uses the canonical configuration IDs `0–539`, joined by the
stable scientific key rather than by row position.

### Screening and figure provenance

The primary reproducibility identifier is `canonical_source_sha256`: the
SHA-256 of the exact canonical 540-row CSV consumed by the builder.
`canonical_source_path` is its project-relative location.

`code_source_commit` is a full Git commit containing the committed builder and
validator code used to generate the artifact. Generated artifacts may be
committed later, so this definition avoids asking a file to contain the hash of
the commit that contains that same file. `code_source_commit_semantics` and
`canonical_source_sha256_semantics` record these definitions directly in every
metadata file. The obsolete ambiguous `git_commit` field is not valid final
provenance.

The one-time
`scripts/screening/resynchronize_checked_in_screening.py` migration repairs the
audited PR4 snapshot's legacy IDs, paths, empty-table headers, and provenance.
It is not part of normal pipeline execution. Fresh runs always invoke
`generate_weak_signal_candidate_listing.py` from the central final-artifact
builder and recompute screening from the 540 trajectory files.

The deleted legacy files
`weak_signal_candidates_ranked.csv`,
`weak_signal_screening_report.md`, and `candidate_details/` are not canonical
outputs and must not be referenced.

## Sensitivity analysis

The quick `align=0.3` sensitivity test is not part of the canonical
540-configuration grid. It is stored separately in:

```text
results/sensitivity/align03/
```

Use:

- `align03_quick_comparison_v2.csv`
- `align03_quick_conclusion_v2.md`

Older `align=0.3` files without the `_v2` suffix are obsolete.

## Legacy 324-configuration experiment

The older 324-configuration experiment used only UMAP dimensions `2`, `5`, and
`10`. Its assets are intentionally absent from the active result tree because
the final analysis uses dimensions `2`, `5`, `10`, `20`, and `30`.

Historical versions remain recoverable from Git history and from the original
working environments if needed.
