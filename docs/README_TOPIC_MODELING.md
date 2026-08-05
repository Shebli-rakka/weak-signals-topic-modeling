# Separate Topic Modeling Pipeline

This pipeline applies cumulative temporal topic modeling independently to three
filtered scientific corpora:

- `T10320_neural_networks`: Neural Networks
- `T11273_gnn`: Graph Neural Networks (GNN)
- `T10211_drug_discovery`: Drug Discovery

The expected input for each corpus is:

```text
<FILTERED_DIR>/<topic_slug>/unique_articles.parquet
```

With the standard delivery layout, `FILTERED_DIR` is
`<workspace>/data/processed`. The preprocessing stage publishes this canonical
file directly while retaining its detailed `by_topic` audit outputs.

The current experiment contains:

- 27 embedding computations: 3 corpora × 9 embedding models;
- 540 topic-modeling configurations: 3 corpora × 9 models × 5 UMAP
  dimensions × 2 alignment thresholds × 2 HDBSCAN minimum cluster sizes;
- 180 topic-modeling configurations per corpus.

## Embedding models

The nine embedding models and their exact identifiers are defined in:

```text
configs/embedding_models.yaml
```

The configuration file is the authoritative source for model names and
immutable Hugging Face commit revisions. Embeddings are computed once for each
corpus/model pair and reused by all corresponding UMAP/HDBSCAN configurations.
The requested and resolved revisions are recorded in the embedding and run
metadata. Existing embeddings or runs without matching revision provenance are
not silently reused. See `docs/MODEL_REVISION_BASELINE.md`.

## Experiment grid

- UMAP dimensions: `2`, `5`, `10`, `20`, `30`
- Cluster-alignment thresholds: `0.5`, `0.7`
- HDBSCAN minimum cluster sizes: `5`, `10`
- HDBSCAN `min_samples`: equal to the minimum cluster size

The generated grid is stored in:

```text
configs/experiment_grid.csv
```

## Cumulative temporal topic modeling

The weak-signal analysis uses cumulative temporal topic modeling rather than a
single static clustering of the complete corpus.

For each configuration, the pipeline:

1. projects document embeddings into one stable UMAP space;
2. applies HDBSCAN to cumulative yearly snapshots over the available
   publication years;
3. aligns clusters between consecutive snapshots using centroid cosine
   distance and the configured alignment threshold;
4. tracks document trajectories through time;
5. computes article appearance time `TA`, topic appearance time `TT`, and first
   integration time `TI`;
6. computes the integration delay as `TI - TA`;
7. estimates `theta_integrat_p90` as the empirical 90th percentile of
   integration delays observed for articles that move from outlier status into
   a topic;
8. assigns one of the seven implemented taxonomy cases: `TOAfirst`, `TOAlate`,
   `TODlate`, `Tfirst`, `Tlate`, `Orecent`, or `Oold`.

This is an adaptation of the temporal weak-signal methodology to yearly
scientific corpora. The earlier static full-corpus test was only a technical
sanity check and is not part of the valid temporal analysis.

## Working outputs

- Embeddings: `outputs/embeddings/<topic_slug>/<model_slug>/`
- Individual runs:
  `outputs/runs/<topic_slug>/<model_slug>/d<dim>_align<threshold>_mcs<size>/`
- Reports: `outputs/reports/`
- Working figures: `outputs/figures/png/` and `outputs/figures/pdf/`

The curated, repository-ready results are stored separately under:

```text
results/final_540/
```

See `docs/RESULTS_INVENTORY.md` for the canonical result structure.

The final artifact flow is:

```text
outputs/runs/ (exact 540 grid-selected runs)
  -> outputs/reports/topic_modeling_all_runs_summary.csv
  -> results/final_540/source_data/topic_modeling_configurations_540.csv
  -> results/final_540/figure_data/<family>/
  -> results/final_540/figures/<family>/{png,pdf}/
```

The final stage builds into a temporary staging tree, validates the canonical
source, all derived CSV/JSON files, and the complete 44-PNG/44-PDF inventory,
then promotes the result with rollback protection. It never scans unrelated
historical or align-0.3 sensitivity runs and never falls back to archived
figure data.

To rebuild only the final artifact stage after all 540 canonical runs are
complete:

```bash
python scripts/pipeline/build_final_540_artifacts.py
```

Use `--validate-only` to perform the complete staged build without replacing
the current final artifact tree.

## Cluster setup

```bash
cd /path/to/03_SEPARATE_TOPIC_MODELING
chmod +x scripts/*.sh slurm/*.slurm
bash scripts/setup_topic_modeling_env_cluster.sh
```

`requirements_topic_modeling.txt` contains exact Python 3.10 package
versions. The setup script installs those versions and runs `pip check`.
The environment-check job also verifies every installed version and compiles
all Python files recursively under `scripts/`.

All entry points derive the repository root from their own location. By
default, they use the first `python3` found in `PATH`. Override the defaults
when needed:

```bash
export PROJECT_DIR="$PWD"
export PYTHON_BIN="/path/to/topic_modeling_gpu_py310/bin/python"
export FILTERED_DIR="/path/to/data/processed"
```

The same variables are propagated to all Python and SLURM stages, so the
repository can be cloned at another location without editing source files.

The top-level launch command is intentionally stable. Implementation scripts
are grouped by function under `scripts/pipeline/`, `scripts/figures/`,
`scripts/analysis/`, `scripts/case_studies/`, `scripts/screening/`,
`scripts/experiments/`, `scripts/maintenance/`, and `scripts/lib/`. SLURM
files remain under `slurm/` because they define cluster jobs rather than
scientific processing.

The final artifact command also rebuilds `weak_signal_screening` from the same
validated canonical 540-row source. It stages and deeply validates every
screening CSV and JSON file before atomically promoting screening together with
the source, summaries, figure data, and figures. Existing checked-in screening
artifacts are outputs only and are never accepted as inputs to a fresh build.

Check the cluster environment:

```bash
sbatch slurm/check_topic_modeling_env.slurm
```

## Build and run the complete grid

```bash
cd /path/to/03_SEPARATE_TOPIC_MODELING
export PYTHON_BIN="/path/to/topic_modeling_gpu_py310/bin/python"

bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

This mode reuses the complete imported historical artifacts and submits only
the environment check followed by collection and figures. It never attributes
the later pinned revisions to the historical embeddings. A missing historical
run is a hard failure.

For a new revision-verified execution, use:

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode verified-recompute
```

The verified mode creates `logs/`, rebuilds both task grids, and enforces the
dependency chain `environment check → model download → embeddings → 540
topic-modeling configurations → collection and figures`. Its outputs are kept
separate under `outputs/verified_recompute/` by default.

Within `verified-recompute`, stale files without matching revision metadata are
rejected. `EMBED_EXTRA_ARGS=--overwrite` and `TM_EXTRA_ARGS=--overwrite` can be
set for the corresponding SLURM stages when a deliberate rebuild is required.
These flags never make historical artifacts revision-verified.

Monitor jobs and inspect logs:

```bash
squeue -u shebli
find logs -maxdepth 1 -type f -name '*.err' -size +0 -print
tail -n 100 logs/*.out
```

To relaunch one failed topic-modeling array task, use its configuration ID. For
example:

```bash
sbatch --array=17 slurm/run_topic_modeling_array_cluster.slurm
```

## Reuse on another dataset

The methodology is reusable, but the current repository is configured for the
three corpora listed above. A new corpus must provide the expected article
schema and must be added to the relevant configuration/task-generation code.
Dataset-dependent quantities, including the integration-delay threshold, must
be recomputed. Check for assumptions tied to the three topic slugs, 540 runs,
input paths, plotting labels, and colors before calling the pipeline
dataset-agnostic.
