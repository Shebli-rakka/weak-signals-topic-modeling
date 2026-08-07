# No-distance-filter experiment

This directory contains the complete complementary experiment performed
without the topic-distance filtering criterion used in the main experiment.

The main experiment with the strict topic-distance filter remains unchanged.

## Structure

- `code/weak-signals-scientific-papers/configs/`: experimental grid
- `code/weak-signals-scientific-papers/scripts/`: preprocessing, topic-modeling,
  validation, analysis, screening and figure-generation scripts
- `code/weak-signals-scientific-papers/slurm/`: cluster launchers
- `code/weak-signals-scientific-papers/results/final_540/`: validated final results
- `manifests/`: lightweight provenance/validation records
- `environment/`: runtime configuration template

Large intermediate artifacts are intentionally not committed to GitLab:
embeddings and the individual 540 run directories remain on the cluster.

## Validation

- 540 / 540 configurations completed
- 0 missing run directories
- 0 incomplete run directories
- 3 scientific corpora
- 9 embedding models
- HDBSCAN only
- 60 parameter settings

Final validation:

`FINAL_VALIDATION=OK_540_OF_540`

Final source fingerprint:

`cd14d46c46aa02c755400e27d91eea9cc67df00af05e4acf648a51928c478789`

The final artifact builder completed successfully and published the validated
summaries, figure data, figures, case-study material and weak-signal screening.
