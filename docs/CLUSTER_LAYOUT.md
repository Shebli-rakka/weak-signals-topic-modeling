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

Before a local or Slurm entry point, source `scripts/project_env.sh`. Personal
Python paths belong in `<workspace>/environment/runtime.env`, never in GitLab.
The six canonical processed Parquet files are described by
`data/processed/dataset_manifest.csv` on the cluster and are not committed.
