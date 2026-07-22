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
- scripts/: Python and shell scripts used for experiments and analysis
- slurm/: Slurm job scripts for the LIP6 cluster
- docs/: documentation and result inventory
- results/: lightweight final results, figures, tables, and selected case-study outputs

## Large files

Large experimental artifacts are not included in this repository:

- raw datasets
- embeddings
- full clustering outputs
- full document trajectory parquet files
- cache folders
- cluster logs

These files are stored separately on the LIP6 cluster.
