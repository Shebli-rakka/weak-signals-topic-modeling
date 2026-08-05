# Weak Signals in Scientific Corpora

This directory contains the code component of the final research-internship
delivery on detecting weak signals in scientific corpora using cumulative topic
modeling.

The complete operational delivery is installed on the LIP6 Convergence cluster:

```text
/home/zve/weak-signals
```

The code and lightweight versioned results are located in:

```text
/home/zve/weak-signals/code/weak-signals-scientific-papers
```

The GitLab repository versions the code, configurations, documentation, and
lightweight final results. The complete 58.19 GB delivery, including raw and
processed data, canonical embeddings, full runs, manifests, and logs, is stored
on the cluster and is not contained in GitLab.

## Objective

The goal is to identify scientific articles that first appear as outliers and
later become integrated into emerging topics. These articles are treated as
potential weak signals of future research directions.

## Final experiment

The final experimental grid contains:

- 3 datasets: Neural Networks, Graph Neural Networks, Drug Discovery
- 9 embedding models
- 5 UMAP dimensions: 2, 5, 10, 20, 30
- 2 topic-alignment thresholds: 0.5 and 0.7
- 2 HDBSCAN minimum cluster sizes: 5 and 10

Total: 540 configurations.

## Re-execution from the delivered cluster copy

On the LIP6 Convergence cluster, use the delivered workspace directly:

```bash
export WEAK_SIGNALS_ROOT="/home/zve/weak-signals"
export PROJECT_DIR="$WEAK_SIGNALS_ROOT/code/weak-signals-scientific-papers"
export PYTHON_BIN="/path/to/topic_modeling_gpu_py310/bin/python"
export FILTERED_DIR="$WEAK_SIGNALS_ROOT/data/processed"

cd "$PROJECT_DIR"
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

`historical-reuse` validates and reuses the delivered canonical embeddings and
the complete 540 historical runs. It does not recompute missing historical
artifacts or assign the later pinned revisions to them.

Use `--mode verified-recompute` to build new embeddings and runs with the pinned
model revisions. New outputs are written separately under
`outputs/verified_recompute/`; the two modes never mix their artifacts.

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

- `configs/`: experiment configuration files
- `scripts/`: stable entry points plus functionally grouped implementations
  - `pipeline/`: task generation, embeddings, topic modeling, and collection
  - `figures/`: reproducible final-figure generators
  - `analysis/`: audits, comparisons, and final summaries
  - `case_studies/`: reusable and article-specific case studies
  - `screening/`: weak-signal candidate selection and validation
  - `experiments/`: optional and quick-test experiment runners
  - `maintenance/`: output-cleaning and storage utilities
  - `preprocessing/`: dataset preparation and validation
  - `lib/`: shared Python helpers
- `slurm/`: Slurm job scripts for the LIP6 cluster
- `docs/`: documentation and result inventory
- `results/`: lightweight final results, figures, tables, and selected case-study outputs

The stable full-pipeline entry point remains:

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

Slurm jobs call the grouped implementation paths directly. When moving a
script again, update both its Slurm caller and every documentation reference.

## Complete cluster delivery

The following large artifacts are present in the cluster delivery but are not
included in GitLab:

- raw datasets
- embeddings
- full clustering outputs
- full document trajectory Parquet files
- cache folders
- cluster logs

The main cluster layout is:

```text
/home/zve/weak-signals/
├── code/weak-signals-scientific-papers/   # code and lightweight results
├── data/raw/                              # source datasets
├── data/processed/                        # canonical filtered datasets
├── data/reference/canonical_embeddings/   # historical embeddings
├── runs/                                  # preprocessing archives
├── manifests/                             # transfer and provenance records
└── logs/                                  # execution and delivery logs
```

Inside the code directory, `outputs/embeddings` is a portable relative symbolic
link to `data/reference/canonical_embeddings`. The data are stored only once.

## Cluster data layout

See [`docs/CLUSTER_LAYOUT.md`](docs/CLUSTER_LAYOUT.md) for the portable
GitLab/cluster organization and path conventions.
