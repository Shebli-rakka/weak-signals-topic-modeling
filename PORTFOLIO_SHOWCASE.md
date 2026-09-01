# Weak Signals in Scientific Corpora — Portfolio Showcase

> **Research project | NLP · Scientific Document Embeddings · Temporal Topic Modeling · Unsupervised Learning**
>
> The full implementation is kept private. This page presents the project methodology, experimental design, engineering work, and selected results without exposing the research code or large experimental artifacts.

## Overview

This project investigates whether scientific articles that initially appear as **outliers** can later become integrated into emerging research topics, making them potential **weak signals** of future scientific directions.

The work was developed as a research pipeline for scientific corpora. Instead of clustering the complete corpus once, the method reconstructs topic evolution over time using **cumulative yearly snapshots**, tracks document trajectories, and measures when previously isolated papers become part of a topic.

## Research question

Can we identify papers that appear early, remain temporarily isolated from established topics, and are later absorbed into a coherent research cluster?

The project treats those trajectories as candidates for retrospective weak-signal analysis. The objective is **not** to claim causal influence or guaranteed prediction of future trends, but to build a reproducible prioritization method for finding scientifically interesting early papers.

## Method

The end-to-end pipeline is:

1. Prepare scientific corpora and metadata.
2. Generate semantic document embeddings.
3. Reduce embedding dimensionality with **UMAP**.
4. Apply **HDBSCAN** to cumulative yearly snapshots.
5. Align clusters across consecutive snapshots using centroid cosine distance.
6. Track article trajectories through time.
7. Measure article appearance, topic appearance, and first integration time.
8. Compute integration delays for outlier-to-topic transitions.
9. Screen articles that repeatedly exhibit weak-signal-like trajectories across experimental configurations.
10. Validate selected candidates through qualitative scientific case studies.

For each article, the temporal analysis tracks quantities such as:

- **TA** — article appearance time
- **TT** — topic appearance time
- **TI** — first integration time
- **Integration delay** — `TI - TA`

The pipeline assigns trajectory categories including `TOAfirst`, `TOAlate`, `TODlate`, `Tfirst`, `Tlate`, `Orecent`, and `Oold`.

## Experimental scale

The final experiment evaluates **540 configurations**:

| Dimension | Values |
|---|---|
| Scientific corpora | 3 |
| Embedding models | 9 |
| UMAP dimensions | 2, 5, 10, 20, 30 |
| Topic-alignment thresholds | 0.5, 0.7 |
| HDBSCAN minimum cluster sizes | 5, 10 |

This gives:

**3 × 9 × 5 × 2 × 2 = 540 configurations**

The three scientific domains are:

- Neural Networks
- Graph Neural Networks
- Drug Discovery

## Embedding models

The robustness study compares nine embedding models rather than relying on a single representation space:

- Sentence-Transformers `paraphrase-multilingual-MiniLM-L12-v2`
- Sentence-Transformers `paraphrase-multilingual-mpnet-base-v2`
- LaBSE
- multilingual-e5-large
- Snowflake Arctic Embed L v2.0
- BGE-M3
- Qwen3-Embedding-0.6B
- BGE-small-en-v1.5
- all-mpnet-base-v2

Model revisions are pinned so that verified recomputations use reproducible embedding versions.

## Results and robustness

The canonical experiment contains exactly **540 validated source runs**.

The resulting screening stage produced:

- **1,123 distinct weak-signal candidates**
- **5,656 supporting-configuration records**
- **50,904 model-vote records**

Candidate counts by corpus:

- Drug Discovery: **425**
- Neural Networks: **479**
- Graph Neural Networks: **219**

The screening output is intentionally **exhaustive and unranked**. A candidate is not automatically declared scientifically important; final interpretation still requires domain reading and bibliographic validation.

## Reproducibility and engineering

A major part of the project was making the research workflow reproducible at experiment scale.

The pipeline includes:

- configuration-driven experiment generation
- immutable embedding-model revision tracking
- separate historical-reuse and verified-recompute execution modes
- SLURM-based execution on a computing cluster
- validation that all **540 unique configurations** are present before final collection
- staged artifact generation with validation and rollback protection
- reproducible figure-generation data
- SHA-256 provenance for the canonical experimental source
- structured result inventories and candidate-level provenance

The verified execution chain is conceptually:

```text
environment validation
      ↓
model acquisition
      ↓
27 embedding computations
      ↓
540 temporal topic-modeling runs
      ↓
result collection
      ↓
robustness analysis + screening + figures
```

## Technical stack

**Machine learning / NLP**

- Transformer-based text embeddings
- Sentence Transformers / Hugging Face models
- UMAP
- HDBSCAN
- cosine-distance cluster alignment
- temporal document-trajectory analysis

**Engineering / experimentation**

- Python
- configuration-driven experiments
- SLURM / HPC execution
- reproducible experiment grids
- provenance tracking
- automated artifact validation
- CSV / Parquet-based scientific data workflows

## What this project demonstrates

This project combines research methodology with large-scale experimental engineering:

- designing an unsupervised temporal NLP pipeline
- comparing multiple modern embedding spaces
- reasoning about clustering stability and parameter sensitivity
- reconstructing topic evolution rather than using only static clustering
- running hundreds of controlled experiments on HPC infrastructure
- building reproducible scientific outputs and provenance checks
- separating quantitative candidate screening from scientific interpretation

## Interpretation boundaries

The method is best understood as a **retrospective weak-signal prioritization framework**.

It can help reconstruct article trajectories, identify papers preceding topic formation, compare emergence timescales, and prioritize candidates supported across multiple models and configurations.

It does **not** by itself prove:

- causal scientific influence
- innovation at publication time
- prospective prediction of future breakthroughs
- a ground-truth weak-signal label

The output therefore supports scientific investigation rather than replacing it.

## Repository access

🔒 **Full source code and detailed experimental artifacts are private.**

A technical walkthrough or repository access can be provided when appropriate for research collaboration or technical interviews.
