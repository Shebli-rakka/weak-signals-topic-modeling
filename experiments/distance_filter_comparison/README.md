# Distance-filter comparison

This directory compares the canonical experiment **with** the strict topic-distance filter against the isolated complementary experiment **without** the distance filter.

## Inputs

- With filter: `results/final_540/`
- Without filter: `experiments/no_distance_filter/code/weak-signals-scientific-papers/results/final_540/`

Both inputs contain 540 validated configurations over the same scientific grid (3 datasets, 9 embedding models, 5 UMAP dimensions, 2 alignment thresholds, HDBSCAN only, two min-cluster-size/min-samples settings).

## Comparison outputs

- `summaries/`: compact CSV tables intended for reporting and interpretation.
- `figure_data/`: row-level and candidate-level comparison data.
- `figures/png/` and `figures/pdf/`: matched figures.
- `manifests/`: SHA-256 provenance of comparison inputs.
- `scripts/`: reproducible builder and validator.

## Weak-signal screening comparison

The screening comparison is set-based, not only count-based. It reports retained, newly added, and removed candidates when the distance filter is removed; retention, novelty, removal, and Jaccard rates; candidate rates normalized by corpus size; support-setting overlap; retained-candidate agreement changes; and model-vote stability. This distinction matters because a larger input corpus does not imply a monotonic increase in the final screened candidate set.

## Colors

Dataset colors reproduce the existing final figures: the `cividis` colormap at positions 0.18 (Drug Discovery), 0.55 (GNN), and 0.82 (Neural Networks). Filter condition is shown using fill/hatching rather than changing dataset colors.

## Deep screening comparison

The screening comparison distinguishes candidate-set turnover from aggregate
count changes. It reports retained, added and removed candidates; candidate
rates normalized by corpus size; confidence profiles; TOAfirst/TOAlate
profiles; changes among retained candidates; and overlap coverage for
candidate-setting-model vote keys.

Vote stability is explicitly reported conditional on overlapping vote keys,
together with overlap coverage, because high agreement on the intersection
must not be interpreted as stability of the full support set.

The experiment uses 9 embedding models. Candidate unanimity therefore
corresponds to 9/9 TOA votes.

## Distance-filter attribution of candidate turnover

Candidate-set turnover is decomposed using the canonical raw topic-selection
report and the strict threshold `topic_distance < 0.10`.

For candidates that appear only in the no-distance experiment:

- `DIRECT_DISTANCE_FILTER_EFFECT_ADDED`: no raw candidate-topic row satisfies
  the strict distance threshold; the article becomes eligible only when the
  distance criterion is removed.
- `INDIRECT_CLUSTERING_EFFECT_ADDED`: at least one raw candidate-topic row
  already satisfies the strict threshold; the article was distance-eligible,
  but becomes a weak-signal candidate only after the corpus/clustering context
  changes.

This attribution assumes that all preprocessing rules other than the
topic-distance criterion are identical between the paired experiments.
Candidates with missing raw distance provenance are reported explicitly as
unresolved rather than inferred.
