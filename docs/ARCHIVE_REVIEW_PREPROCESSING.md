# Preprocessing archive review

## Verdict

The supplied code implements the filtering logic that produced the official three corpora. Portabilization changes paths and repository organization only; it does not change the filters.

## Official logic preserved

1. Treat `T10211`, `T10320`, and `T11273` separately.
2. Keep `topic_distance < 0.1`.
3. Keep `year >= 1980`.
4. Require DOI, title, and text.
5. Keep English documents.
6. Compute `word_count` on `title + text` and require `word_count > 20`.
7. Remove rows above the topic-specific Q99.5 word-count cutoff.

## Archive integrity

All report CSVs and figure-data CSVs parsed successfully and match the official summary counts.

The attached archive did not contain final Parquet datasets. Three large CSV exports parsed completely:

- `T10320` unique articles: 172,536 rows;
- `T11273` article-topic dataset: 45,340 rows;
- `T11273` unique articles: 33,933 rows.

Three other large CSV exports were incomplete or malformed:

- `T10211` article-topic dataset;
- `T10211` unique articles;
- `T10320` article-topic dataset.

No final CSV is included in the GitLab overlay because of size and data-content concerns. The external Parquet outputs remain the intended authoritative inputs to topic modeling.

`preprocessing_extra.tar.gz` contained zero entries, so the upstream script that generated `rapport_selection_work_ids_with_scores.csv` remains unavailable.
