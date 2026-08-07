# Canonical embeddings provenance

- Canonical combinations: 27 (3 topics × 9 models)
- Files: 108
- Runtime location: data/reference/canonical_embeddings
- Embeddings recalculated during migration: no
- Files modified during migration: no
- Integrity mechanism: exact relative path, byte size and SHA-256
- Article-ID row mismatches at import: 0
- Model revisions recorded in source metadata: 0/27
- Historical source-generation commit: NOT_RECORDED
- Reference pipeline snapshot at migration: f2d486c70dfae690aba30fdab65bb30906d6fded
- Runtime path variable: CANONICAL_EMBEDDINGS_ROOT

The matrices were copied without alteration. Their exact artifact identity is
recorded in canonical_embeddings_sha256.tsv.

The original metadata does not contain Hugging Face model revisions. No
revision has been inferred or invented. Therefore the existing artifacts are
exactly verifiable and reusable, while the historical model snapshot cannot be
claimed as fully reproducible from the metadata alone.

Operationally, these files are accepted only by the explicit
`historical-reuse` workflow. They are never accepted as revision-verified input
to `verified-recompute`, whose outputs are stored separately.
