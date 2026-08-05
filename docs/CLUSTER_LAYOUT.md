# Portable GitLab and cluster layout

The GitLab repository contains code, lightweight configurations, and final
versioned results. Large datasets remain on the cluster.

```text
<workspace>/
├── code/weak-signals-scientific-papers/   # GitLab checkout
├── data/
│   ├── raw/SOUS_ENSEMBLE_SELECTION_TOP3_TOPICS-distance/
│   └── processed/
│       ├── T10211_drug_discovery/
│       ├── T10320_neural_networks/
│       └── T11273_gnn/
├── environment/runtime.env             # local, not versioned
├── manifests/
└── runs/                               # preprocessing archives
```

Tracked CSV configurations use repository-relative paths:

- `../../data/processed/<topic>/unique_articles.parquet`
- `outputs/embeddings/<topic>/<model>`
- `outputs/runs/<topic>/<model>/<configuration>`

The preprocessing command writes both its detailed audit tree and the two
canonical Parquet files consumed downstream:

- `data/processed/by_topic/<topic>/final/final_<topic>_*.parquet`
- `data/processed/<topic>/article_topic_dataset.parquet`
- `data/processed/<topic>/unique_articles.parquet`

No manual copy or rename is required between preprocessing and embeddings.

Before a local or Slurm entry point, source `scripts/project_env.sh`. Personal
Python paths belong in `<workspace>/environment/runtime.env`, never in GitLab.
The six canonical processed Parquet files are described by
`data/processed/dataset_manifest.csv` on the cluster and are not committed.
`FILTERED_DIR` may override `data/processed`; task and grid builders use the
override instead of a fixed workspace path.
