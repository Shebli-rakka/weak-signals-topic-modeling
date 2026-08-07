# No-distance-filter experiment

This branch contains the complementary experiment in which the topic-distance
filter used in the main experiment is removed.

## Isolation

The main distance-filtered experiment remains unchanged.

All computations for this experiment were performed in the isolated workspace:

/home/zve/weak-signals/experiments/no_distance_filter/

Large intermediate artifacts are intentionally not versioned:

- outputs/verified_recompute/embeddings/
- outputs/verified_recompute/runs/

They remain available on the cluster.

## Experimental grid

- 540 validated configurations
- 3 scientific corpora
- 9 embedding models
- HDBSCAN only
- 5 UMAP dimensions: 2, 5, 10, 20, 30
- alignment thresholds: 0.5, 0.7
- HDBSCAN min_cluster_size / min_samples: 5/5 and 10/10

Validation result:

FINAL_VALIDATION=OK_540_OF_540

## Final results

Validated final artifacts are stored in:

results/final_540/

They include:

- source_data/
- summaries/
- figure_data/
- figures/
- case_studies/
- weak_signal_screening/

The final builder validated and published all artifacts successfully.

Final source fingerprint:

cd14d46c46aa02c755400e27d91eea9cc67df00af05e4acf648a51928c478789

The no-distance-filter screening contains 1048 weak-signal candidates.

## Reproducibility

Cluster launchers and analysis scripts are included in this branch.
The large verified embeddings and run outputs are retained on the cluster and
are not committed to GitLab.
