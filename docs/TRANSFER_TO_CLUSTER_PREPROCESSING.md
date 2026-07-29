# Transfer and run preprocessing on the cluster

The code is part of the same clean GitLab repository as topic modeling. Raw inputs and large generated article datasets remain outside Git.

## Clone or update

```bash
ssh shebli@front.convergence.lip6.fr
cd /local/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE
git -C 03_SEPARATE_TOPIC_MODELING_GITLAB_CLEAN pull
cd 03_SEPARATE_TOPIC_MODELING_GITLAB_CLEAN
```

## Configure

```bash
cp configs/preprocessing.env.example configs/preprocessing.env
```

Set `PREPROCESSING_INPUT_DIR` to the existing `SOUS_ENSEMBLE_SELECTION_TOP3_TOPICS-distance` directory. Do not change the thresholds when reproducing the official corpora.

## Submit

```bash
mkdir -p logs
sbatch slurm/preprocessing/check_environment.slurm
filter_job=$(sbatch --parsable slurm/preprocessing/run_filtering.slurm)
sbatch --dependency=afterok:${filter_job} slurm/preprocessing/run_figures.slurm
```

The filtering job requests eight CPUs, 80 GB of memory, and six hours. The figure job requests four CPUs, 24 GB, and two hours.

## Generated data policy

Do not add these folders to Git:

```text
results/preprocessing/by_topic/*/intermediate/
results/preprocessing/by_topic/*/final/
```

Only reports, summaries, figure data, figures, and manifests belong in the repository.
