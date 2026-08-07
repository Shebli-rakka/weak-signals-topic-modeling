# Weak Signals in Scientific Corpora

This repository contains the code and lightweight result summaries for a research internship project on detecting weak signals in scientific corpora using cumulative topic modeling.

## Objective

The goal is to identify scientific articles that first appear as outliers and later become integrated into emerging topics. These articles are treated as potential weak signals of future research directions.

## Final experiment

The final experimental grid contains:

- 3 datasets: Neural Networks, Graph Neural Networks, Drug Discovery
- 9 embedding models
- 5 UMAP dimensions: 2, 5, 10, 20, 30
- 2 topic-alignment thresholds: 0.5 and 0.7
- 2 HDBSCAN minimum cluster sizes: 5 and 10

Total: 540 configurations.

## Re-execution

The pipeline is relocatable. From a fresh clone, set the Python interpreter and
the processed-data root, then choose an explicit execution mode:

```bash
export PYTHON_BIN="/path/to/topic_modeling_gpu_py310/bin/python"
export FILTERED_DIR="/path/to/data/processed"
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

Use `--mode verified-recompute` instead to build new embeddings and runs with
the pinned model revisions. The two modes never mix their embedding artifacts.

The final collection stage intentionally fails unless it finds exactly 540
unique configuration summaries (`config_id` 0 through 539). See
`docs/README_TOPIC_MODELING.md` for cluster setup and monitoring details.

## Main pipeline

1. Dataset filtering and preparation
2. Text embedding generation
3. UMAP dimensionality reduction
4. Cumulative HDBSCAN clustering
5. Topic alignment over time
6. Document trajectory classification
7. Weak-signal candidate screening
8. Qualitative case-study validation

## Repository structure

- configs/: experiment configuration files
- scripts/: stable entry points plus functionally grouped implementations
  - pipeline/: task generation, embeddings, topic modeling, and collection
  - figures/: reproducible final-figure generators
  - analysis/: audits, comparisons, and final summaries
  - case_studies/: reusable and article-specific case studies
  - screening/: weak-signal candidate selection and validation
  - experiments/: optional and quick-test experiment runners
  - maintenance/: output-cleaning and storage utilities
  - preprocessing/: dataset preparation and validation
  - lib/: shared Python helpers
- slurm/: Slurm job scripts for the LIP6 cluster
- docs/: documentation and result inventory
- results/: lightweight final results, figures, tables, and selected case-study outputs

The stable full-pipeline entry point remains:

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

SLURM jobs call the grouped implementation paths directly. When moving a
script again, update both its SLURM caller and every documentation reference.

## Large files

Large experimental artifacts are not included in this repository:

- raw datasets
- embeddings
- full clustering outputs
- full document trajectory parquet files
- cache folders
- cluster logs

These files are stored separately on the LIP6 cluster.

## Cluster data layout

See [`docs/CLUSTER_LAYOUT.md`](docs/CLUSTER_LAYOUT.md) for the portable GitLab/cluster organization and path conventions.
