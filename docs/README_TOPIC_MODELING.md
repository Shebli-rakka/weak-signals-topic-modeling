# Separate Topic Modeling Pipeline

This folder prepares topic modeling separately for the three filtered topic-specific corpora:

- `T10320_neural_networks`: Neural Networks
- `T11273_gnn`: Graph Neural Networks / GNN
- `T10211_drug_discovery`: Drug Discovery

Inputs are the unique-article parquet datasets from:

```text
../02_SEPARATE_TOPIC_ANALYSIS/outputs/by_topic/<topic_slug>/final/final_<topic_slug>_unique_articles.parquet
```

The grid is large: 27 embedding computations and 324 UMAP/HDBSCAN configurations.

## Models

The embedding models are defined in `configs/embedding_models.yaml`. They include multilingual MiniLM, multilingual MPNet, LaBSE, multilingual E5, Snowflake Arctic, BGE-M3, Qwen3 embedding, BGE small English, and all-mpnet English.

## Grid

- UMAP dimensions: `2`, `5`, `10`
- alignment thresholds: `0.5`, `0.7`
- HDBSCAN min cluster size: `5`, `10`
- min samples: equal to min cluster size

Embeddings are computed once per topic/model, then reused for every UMAP/HDBSCAN config.

## Cumulative Temporal Topic Modeling

The valid weak-signal analysis uses cumulative temporal topic modeling, not one static clustering on the full corpus.

For each configuration, the script:

- computes UMAP once in a stable semantic space;
- runs HDBSCAN on cumulative yearly windows from 1980 to 2025;
- aligns clusters between consecutive windows using centroid cosine distance and the configured alignment threshold;
- tracks document trajectories;
- computes `TA`, `TT`, `TI`;
- estimates `theta_integrat_p90` as the empirical P90 of `TI - TA` among real outlier-to-topic integrations;
- assigns only the 7 official taxonomy cases: `TOAfirst`, `TOAlate`, `TODlate`, `Tfirst`, `Tlate`, `Orecent`, `Oold`.

The previous static test run was only a technical sanity check. It is not valid for weak-signal analysis because it does not model temporal cluster creation, document integration, or real outlier trajectories.

## Outputs

- Embeddings: `outputs/embeddings/<topic_slug>/<model_slug>/`
- Runs: `outputs/runs/<topic_slug>/<model_slug>/d<dim>_align<threshold>_mcs<size>/`
- Reports: `outputs/reports/`
- Figures: `outputs/figures/png/` and `outputs/figures/pdf/`

## Cluster Setup

```bash
cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING
bash scripts/setup_topic_modeling_env_cluster.sh
```

Runtime SLURM scripts use:

```text
/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python
```

They do not rely on `conda activate`.

## Run On Cluster

```bash
cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING
chmod +x scripts/*.sh slurm/*.slurm
sbatch slurm/check_topic_modeling_env.slurm
python scripts/build_embedding_tasks.py
python scripts/build_experiment_grid.py
bash scripts/submit_topic_modeling_pipeline_cluster.sh
```

Monitor:

```bash
squeue -u shebli
tail -n 100 logs/*.err
tail -n 100 logs/*.out
```

Relaunch failed array jobs by resubmitting the corresponding SLURM array range, for example:

```bash
sbatch --array=17 slurm/run_topic_modeling_array_cluster.slurm
```

Transfer results back with `rsync` from `outputs/reports`, `outputs/figures`, and selected `outputs/runs`.

## Clean And Re-Run One Test Config

To remove only the invalid static test output for config `0` on the cluster:

```bash
cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING
mkdir -p outputs/runs_static_test_archive
run_dir="$(
  /home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python - <<'PY'
import pandas as pd
from pathlib import Path
grid = pd.read_csv("configs/experiment_grid.csv")
print(Path(grid.loc[grid["config_id"] == 0, "run_output_dir"].iloc[0]))
PY
)"
if [ -d "$run_dir" ]; then mv "$run_dir" outputs/runs_static_test_archive/; fi
```

Then re-run config `0` with the corrected cumulative method:

```bash
TM_EXTRA_ARGS="--overwrite" sbatch --array=0 slurm/run_topic_modeling_array_cluster.slurm
```

To inspect taxonomy cases after the run:

```bash
/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python - <<'PY'
import pandas as pd
from pathlib import Path
grid = pd.read_csv("configs/experiment_grid.csv")
run_dir = Path(grid.loc[grid["config_id"] == 0, "run_output_dir"].iloc[0])
clusters = pd.read_parquet(run_dir / "clusters.parquet", columns=["taxonomy_case"])
print(clusters["taxonomy_case"].value_counts(dropna=False))
summary = pd.read_csv(run_dir / "topic_modeling_summary.csv")
print(summary[["theta_integrat_p90", "n_integrated_outliers", "n_Orecent", "n_Oold"]])
PY
```
