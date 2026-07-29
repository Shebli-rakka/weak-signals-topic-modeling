# Transfer the Topic Modeling Pipeline to the Cluster

## Paths

Local clean repository:

```text
/local/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING_GITLAB_CLEAN
```

Cluster execution directory:

```text
/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING
```

The required topic-specific input datasets must already be available relative
to the cluster execution directory at:

```text
../02_SEPARATE_TOPIC_ANALYSIS/outputs/by_topic/<topic_slug>/final/final_<topic_slug>_unique_articles.parquet
```

## Transfer code and configuration

Run this command from `departmentofeagles`. It transfers the pipeline without
the Git metadata, generated results, caches, or logs:

```bash
LOCAL_REPO=/local/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING_GITLAB_CLEAN
REMOTE_REPO=/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING

rsync -avh --progress --partial \
  --exclude '.git/' \
  --exclude 'results/' \
  --exclude 'outputs/' \
  --exclude 'logs/' \
  --exclude 'cache/' \
  --exclude '__pycache__/' \
  --exclude '*.pyc' \
  "$LOCAL_REPO/" \
  "shebli@front.convergence.lip6.fr:$REMOTE_REPO/"
```

This command does not use `--delete`, so unrelated cluster outputs are not
removed.

## Set up the cluster environment

```bash
ssh shebli@front.convergence.lip6.fr

cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING

chmod +x scripts/*.sh slurm/*.slurm
bash scripts/setup_topic_modeling_env_cluster.sh
```

The topic-modeling jobs use:

```text
/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python
```

Check the environment:

```bash
sbatch slurm/check_topic_modeling_env.slurm
```

Inspect the resulting job state and logs before launching the full experiment:

```bash
squeue -u shebli
find logs -maxdepth 1 -type f \( -name '*.out' -o -name '*.err' \) -printf '%f\n' | sort
```

## Build the task files

```bash
PYTHON=/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python

"$PYTHON" scripts/pipeline/build_embedding_tasks.py
"$PYTHON" scripts/pipeline/build_experiment_grid.py
```

The expected experiment contains 27 embedding tasks and 540 topic-modeling
configurations.

## Submit the pipeline

Use exactly one of the following submission methods.

### Method A: project submission script

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh
```

### Method B: submit the stages manually

```bash
download_job=$(sbatch --parsable slurm/download_embedding_models_cluster.slurm)
embed_job=$(sbatch --parsable \
  --dependency="afterok:$download_job" \
  slurm/run_embeddings_array_cluster.slurm)
tm_job=$(sbatch --parsable \
  --dependency="afterok:$embed_job" \
  slurm/run_topic_modeling_array_cluster.slurm)
collect_job=$(sbatch --parsable \
  --dependency="afterok:$tm_job" \
  slurm/collect_and_figures_cluster.slurm)

printf 'download=%s embeddings=%s topic_modeling=%s collect=%s\n' \
  "$download_job" "$embed_job" "$tm_job" "$collect_job"
```

Do not run Method A and Method B for the same experiment.

## Monitor execution

```bash
squeue -u shebli
```

Show non-empty error logs:

```bash
find logs -maxdepth 1 -type f -name '*.err' -size +0 -print
```

Inspect a specific job after it finishes:

```bash
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode,Elapsed,MaxRSS
```

Replace `JOB_ID` with the submitted job identifier.

## Copy selected results back

Run this from `departmentofeagles` after the cluster jobs finish:

```bash
LOCAL_REPO=/local/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING_GITLAB_CLEAN
REMOTE_REPO=/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING

mkdir -p "$LOCAL_REPO/outputs"

rsync -avh --progress --partial \
  "shebli@front.convergence.lip6.fr:$REMOTE_REPO/outputs/reports/" \
  "$LOCAL_REPO/outputs/reports/"

rsync -avh --progress --partial \
  "shebli@front.convergence.lip6.fr:$REMOTE_REPO/outputs/figures/" \
  "$LOCAL_REPO/outputs/figures/"
```

Copy only selected run directories when detailed per-run outputs are required;
the complete `outputs/runs/` tree can be large.

