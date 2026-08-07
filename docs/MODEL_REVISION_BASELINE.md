# Immutable embedding-model baseline

`configs/embedding_models.yaml` pins every Hugging Face model to a full
40-character commit revision. The embedding-task builder and 540-configuration
grid carry that revision forward. Model download validation records both the
requested and resolved commit, and embedding/run reuse is permitted only when
the recorded revision matches.

## Future reproducibility baseline

| Model | Immutable revision |
|---|---|
| `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` | `e8f8c211226b894fcb81acc59f3b34ba3efd5f42` |
| `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` | `4328cf26390c98c5e3c738b4460a05b95f4911f5` |
| `sentence-transformers/LaBSE` | `836121a0533e5664b21c7aacc5d22951f2b8b25b` |
| `intfloat/multilingual-e5-large` | `3d7cfbdacd47fdda877c5cd8a79fbcc4f2a574f3` |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | `ac6544c8a46e00af67e330e85a9028c66b8cfd9a` |
| `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` |
| `Qwen/Qwen3-Embedding-0.6B` | `97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3` |
| `BAAI/bge-small-en-v1.5` | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| `sentence-transformers/all-mpnet-base-v2` | `e8c3b32edf5434bc2275fc9bab85f82640a19130` |

These commits were resolved from the upstream repositories on 2026-07-28.
They define the immutable baseline for future executions.

## Historical-run limitation

The Hugging Face cache used to produce the archived 540-run experiment was not
available while this baseline was prepared. The archived run summaries also
do not record model revisions. Therefore these pins are not evidence that the
archived embeddings are bitwise identical to embeddings produced by this
baseline.

Historical runs may still be collected to reproduce their derived tables and
figures, but their missing revision provenance remains explicit. New
embeddings and topic-model runs always record the requested and resolved
revision and cannot silently reuse unverified historical arrays.

## Explicit execution modes

The top-level launcher requires one of two modes; there is no automatic mode
selection:

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode historical-reuse
```

`historical-reuse` validates and reuses the byte-identical imported embeddings
and the complete set of 540 archived runs. It does not run embedding or topic
modeling jobs and does not claim a model revision. If an archived run is
missing, collection fails: a missing historical run cannot be reconstructed
with verified revision provenance from these arrays.

```bash
bash scripts/submit_topic_modeling_pipeline_cluster.sh \
  --mode verified-recompute
```

`verified-recompute` downloads the nine pinned revisions and computes new
embeddings and runs under `outputs/verified_recompute/`. It never writes into
the historical canonical embedding directory. Requested and resolved commits
must match before any new artifact can be reused.
