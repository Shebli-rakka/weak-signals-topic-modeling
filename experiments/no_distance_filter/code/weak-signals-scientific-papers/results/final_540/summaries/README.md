# Final summaries for the 540 configurations

These files are generated reproducibly from:

`results/final_540/source_data/topic_modeling_configurations_540.csv`

The source contains:

- 3 datasets;
- 9 embedding models;
- 5 UMAP dimensions: 2, 5, 10, 20, and 30;
- 2 alignment thresholds: 0.5 and 0.7;
- 2 HDBSCAN parameter pairs: `(5, 5)` and `(10, 10)`;
- 540 unique configurations in total.

## Files

### `dataset_summary.csv`

Descriptive statistics for each dataset over its 180 configurations.

### `model_dataset_summary.csv`

Descriptive statistics for every dataset and embedding-model pair.
There are 27 rows: 3 datasets × 9 models.

### `best_configurations_by_criterion.csv`

The best configuration in every dataset according to separate criteria.

The criteria are intentionally reported independently. No arbitrary
weighted score combines silhouette, noise, cluster count, integration
delay, or runtime.

### `silhouette_noise_pareto_front.csv`

Non-dominated configurations for two objectives:

- maximize final-window silhouette;
- minimize final noise ratio.

A configuration belongs to the Pareto front when no other configuration
has both an equal-or-higher silhouette and an equal-or-lower noise ratio,
with at least one strict improvement.

### `validation_audit.csv`

Automatic validation of source completeness and metric identities.

### `generation_metadata.json`

Source path, SHA256 fingerprint, dimensions of the source table, and
output row counts.

## Metric interpretation

- `silhouette_sampled_final_window`: sampled silhouette score in the
  final cumulative time window.
- `final_noise_ratio`: proportion of final-window documents classified
  as HDBSCAN noise.
- `theta_integrat_p90`: 90th-percentile integration-delay threshold.
- `n_integrated_outliers`: documents with a measured transition from an
  outlier state to a topic.
- `n_outlier_phase_documents`: documents observed as outliers at least
  once; it is not a taxonomy category.

`n_final_outliers` counts documents classified as HDBSCAN noise in
the final cumulative window. `n_Orecent` and `n_Oold` are longitudinal
taxonomy categories, so their sum is not expected to equal
`n_final_outliers`.

The final-noise identity is:

`final_noise_ratio = n_final_outliers / n_articles`

The verified integration identity is:

`n_integrated_outliers = n_TOAfirst + n_TOAlate + n_TODlate`

The complete taxonomy partitions all articles:

`TOAfirst + TOAlate + TODlate + Tfirst + Tlate + Orecent + Oold = n_articles`
