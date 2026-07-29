# PR5 screening and provenance validation

## Scope

PR5 changes only final weak-signal screening reproducibility, fail-closed
screening validation, final-pipeline integration, provenance metadata, tests,
and the corrected screening text artifacts. It does not change preprocessing,
embedding selection, or any of the 540 scientific configurations.

## Local validation

The repository validation gate covers:

- compilation of every Python file;
- `bash -n` for every Shell and SLURM file;
- the nine PR4 regression tests and the PR5 screening/provenance tests;
- clean regeneration of 27 embedding tasks;
- clean regeneration of 540 configurations with IDs `0–539`, including
  `535–539`;
- isolated artifact-level resynchronization of all 1,123 checked-in candidate
  folders;
- parsing and relational validation of all 6,742 screening CSV files and all
  1,124 screening JSON files;
- screening totals of 540 source runs, 1,123 candidates, 5,656 supporting
  configurations, and 50,904 vote rows;
- one canonical source SHA-256 across final families and screening;
- deep validation of all 44 PNG and 44 matching PDF files;
- unchanged hashes for the 27 final figure-data CSVs;
- unchanged preprocessing and unchanged scientific configuration grids;
- repository-wide searches for legacy IDs, stale hashes, absolute
  machine-specific paths, archived screening reuse, and `abe932a`.

The artifact-level resynchronization preserves the audited scientific
candidate, support, vote, and context content. It corrects canonical IDs,
project-relative trajectory references, empty evolution-table headers, and
provenance.

## LIP6 cluster validation still required

Raw `document_trajectories.parquet` files for all 540 runs are intentionally
not stored in Git. Therefore this workspace does not claim a GPU or LIP6
cluster execution.

On the LIP6 cluster, run the central final-artifact workflow from the PR5 code
revision after the 540-run outputs are present. The workflow must freshly
recompute screening from those trajectories, validate it in staging, and
atomically promote it with all other final artifacts. Record the job IDs and
checks alongside the existing PR4 cluster-validation evidence.
