# Transfer the Topic Modeling Pipeline to the Cluster

## Paths

Local clean repository:

```text
/path/to/legacy-topic-modeling_GITLAB_CLEAN
```

Cluster execution directory:

```text
/path/to/legacy-topic-modeling
```

The required topic-specific input datasets must already be available under
`FILTERED_DIR` at:

```text
<FILTERED_DIR>/<topic_slug>/unique_articles.parquet
```

## Transfer code and configuration

Run this command from `departmentofeagles`. It transfers the pipeline without
the Git metadata, generated results, caches, or logs:

```bash
LOCAL_REPO=/path/to/legacy-topic-modeling_GITLAB_CLEAN
REMOTE_REPO=/path/to/legacy-topic-modeling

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

cd /path/to/legacy-topic-modeling

chmod +x scripts/*.sh slurm/*.slurm
bash scripts/setup_topic_modeling_env_cluster.sh
```

The topic-modeling jobs use:

```text
${PYTHON_BIN}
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
PYTHON=${PYTHON_BIN}

"$PYTHON" scripts/pipeline/build_embedding_tasks.py
"$PYTHON" scripts/pipeline/build_experiment_grid.py
```

The expected experiment contains 27 embedding tasks and 540 topic-modeling
configurations.

## Submit the pipeline

Use exactly one of the following submission methods.

### Method A: project submission script

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

Use `--mode verified-recompute` for a new execution with pinned and verified
model revisions. Historical reuse does not submit embedding or topic-modeling
jobs and fails if any of the 540 archived runs is missing.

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
LOCAL_REPO=/path/to/legacy-topic-modeling_GITLAB_CLEAN
REMOTE_REPO=/path/to/legacy-topic-modeling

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
