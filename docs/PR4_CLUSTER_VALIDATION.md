# PR #4 cluster validation

The following checks must be completed on the LIP6 cluster before PR #4 is
described as GPU-validated. This development environment has no access to the
cluster scheduler, its Hugging Face cache, its external corpora, or its
complete 540 run directories, so no job IDs or successful cluster statuses are
claimed here.

| Check | Command | Job ID | Status |
|---|---|---:|---|
| Recursive environment check | `sbatch slurm/check_topic_modeling_env.slurm` | pending | not run |
| Nine pinned models and dimensions | `sbatch slurm/download_embedding_models_cluster.slurm` | pending | not run |
| Small CUDA embedding smoke test | `sbatch --array=0 slurm/run_embeddings_array_cluster.slurm` | pending | not run |
| Representative topic-model run | `sbatch --array=0 slurm/run_topic_modeling_array_cluster.slurm` | pending | not run |
| Final 540 artifact build | `sbatch slurm/collect_and_figures_cluster.slurm` | pending | not run |

For each job, record the scheduler job ID, terminal status, and a short log
excerpt showing:

- package/version validation passed;
- each requested model revision resolved to the same full commit SHA;
- all nine embedding dimensions matched the YAML configuration;
- the embedding smoke test reported a CUDA device;
- the representative run passed its existing output validation;
- the final artifact stage selected 540 exact run directories, used one source
  SHA-256 for all five families, and produced 44 PNG plus 44 matching PDF
  files.

If historical embeddings or run summaries lack revision provenance, do not
label them as revision-verified. Recompute with the explicit overwrite flags
before claiming validation against the new immutable baseline.
