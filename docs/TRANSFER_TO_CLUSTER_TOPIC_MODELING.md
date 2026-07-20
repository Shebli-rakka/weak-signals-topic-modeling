# Transfer Topic Modeling Pipeline To Cluster

Cluster path:

```text
/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING
```

Transfer code:

```bash
rsync -avh --progress --partial \
  --exclude 'outputs/*' \
  --exclude 'logs/*' \
  --exclude 'cache/*' \
  --exclude '__pycache__/' \
  /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING/ \
  shebli@front.convergence.lip6.fr:/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING/
```

Setup environment:

```bash
ssh shebli@front.convergence.lip6.fr
cd /home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING
chmod +x scripts/*.sh slurm/*.slurm
bash scripts/setup_topic_modeling_env_cluster.sh
```

Check environment:

```bash
sbatch slurm/check_topic_modeling_env.slurm
```

Build configs:

```bash
/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python scripts/build_embedding_tasks.py
/home/shebli/.conda/envs/topic_modeling_gpu_py310/bin/python scripts/build_experiment_grid.py
```

Run full pipeline:

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh
```

Individual commands:

```bash
download_job=$(sbatch --parsable slurm/download_embedding_models_cluster.slurm)
embed_job=$(sbatch --parsable --dependency=afterok:$download_job slurm/run_embeddings_array_cluster.slurm)
tm_job=$(sbatch --parsable --dependency=afterok:$embed_job slurm/run_topic_modeling_array_cluster.slurm)
sbatch --dependency=afterok:$tm_job slurm/collect_and_figures_cluster.slurm
```
