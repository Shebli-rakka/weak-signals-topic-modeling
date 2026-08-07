# Distance-filter comparison

This experiment compares the validated scientific-paper topic-modeling pipeline
under two corpus-selection conditions:

1. **With distance filter** — the main experiment, using the strict criterion
   `topic_distance < 0.10`.
2. **Without distance filter** — the complementary experiment in
   `experiments/no_distance_filter/`.

The comparison is fully isolated under:

```text
experiments/distance_filter_comparison/
```

It does not modify the validated outputs of either source experiment.

## Experimental basis

The two conditions are compared on the same 540-configuration grid:

- 3 scientific corpora:
  - `T10211` — Drug Discovery
  - `T10320` — Neural Networks
  - `T11273` — Graph Neural Networks / GNN
- 9 embedding models
- UMAP dimensions: 2, 5, 10, 20, 30
- alignment thresholds: 0.5 and 0.7
- HDBSCAN only
- paired comparison of all 540 configurations

The comparison covers corpus size, clustering quality, noise ratio, number of
topics, temporal taxonomy, integration delay, inter-model agreement and
weak-signal screening.

---

# Main conclusion

Removing the topic-distance filter has **little effect on aggregate
topic-modeling metrics**, but it has a **large effect on the identity of the
weak-signal candidates**.

The aggregate quantities remain very close between the two experiments:
silhouette scores, HDBSCAN noise ratios, TOA shares, integration-delay P90
values and inter-model agreement change only slightly.

In contrast, the weak-signal candidate sets show substantial turnover.

---

# Weak-signal screening comparison

## Global candidate-set results

| Metric | Value |
|---|---:|
| Candidates with distance filter | 1123 |
| Candidates without distance filter | 1048 |
| Retained candidates | 652 |
| Added without filter | 396 |
| Removed without filter | 471 |
| Candidate union | 1519 |
| Jaccard similarity | 0.429 |
| Retention rate vs. filtered set | 58.1% |
| Novelty share of no-filter set | 37.8% |
| Removed rate vs. filtered set | 41.9% |
| Net candidate change | -75 (-6.7%) |
| Candidate turnover in the union | 57.1% |

Candidate density also decreases slightly after corpus normalization:

| Condition | Candidates per 10,000 articles |
|---|---:|
| With filter | 30.06 |
| Without filter | 26.79 |

The important result is therefore not the relatively small net change
`1123 -> 1048`, but the much larger change in **which articles** are selected
as weak-signal candidates.

---

# Candidate turnover by corpus

| Corpus | With filter | Without filter | Retained | Added | Removed | Jaccard |
|---|---:|---:|---:|---:|---:|---:|
| Drug Discovery | 425 | 431 | 234 | 197 | 191 | 0.376 |
| GNN | 219 | 187 | 158 | 29 | 61 | 0.637 |
| Neural Networks | 479 | 430 | 260 | 170 | 219 | 0.401 |
| **All datasets** | **1123** | **1048** | **652** | **396** | **471** | **0.429** |

Drug Discovery is especially informative: the total number of candidates is
almost unchanged (`425 -> 431`), but only 234 candidates are shared between the
two conditions. Thus, a nearly stable candidate count can hide substantial
candidate replacement.

---

# Direct vs. indirect effects of removing the distance filter

The 396 candidates that appear only without the distance filter were traced
back to the canonical raw topic-selection report:

```text
rapport_selection_work_ids_with_scores.csv
```

The attribution uses the strict selection rule:

```text
topic_distance < 0.10
```

All 1519 candidate/topic pairs in the union were matched to the raw provenance
data, and there are no unresolved added candidates.

## Attribution of the 396 added candidates

| Corpus | Added | Direct distance-filter effect | Indirect clustering effect | Indirect share |
|---|---:|---:|---:|---:|
| Drug Discovery | 197 | 36 | 161 | 81.7% |
| GNN | 29 | 1 | 28 | 96.6% |
| Neural Networks | 170 | 30 | 140 | 82.4% |
| **All datasets** | **396** | **67** | **329** | **83.1%** |

### Direct distance-filter effect

`67 / 396 = 16.9%` of the newly selected candidates are directly attributable
to removing the strict distance criterion.

For these candidates, no matched raw candidate-topic row satisfies
`topic_distance < 0.10`.

### Indirect clustering effect

`329 / 396 = 83.1%` of the newly selected candidates were already
**distance-eligible**: at least one raw article-topic association satisfied
`topic_distance < 0.10`.

These candidates therefore do not appear simply because their own distance
threshold was relaxed. Their emergence is attributed to the changed corpus
context and the resulting changes in clustering, temporal trajectories and
screening.

This is the main structural result of the comparison:

> **The dominant effect of removing the distance filter is indirect.**
> Enlarging the corpus changes the topic-modeling structure enough to alter
> which distance-eligible articles are ultimately selected as weak signals.

## Methodological wording

The 329 indirect candidates should be described as:

> **distance-eligible candidates with an indirect clustering effect**

This wording is preferable to claiming that their presence in every final
filtered preprocessing artifact was directly re-verified.

What is directly established is that at least one canonical raw
article-topic association satisfies the strict distance criterion.

The indirect interpretation assumes that the paired experiments preserve the
same preprocessing and modeling rules except for removal of the
topic-distance selection criterion.

---

# Distance profile of added candidates

The provenance analysis clearly separates the two mechanisms.

| Candidate mechanism | Median minimum topic distance |
|---|---:|
| Direct distance-filter effect | 0.3082 |
| Indirect clustering effect | 0.0090 |

Per corpus:

| Corpus | Direct median distance | Indirect median distance |
|---|---:|---:|
| Drug Discovery | 0.35065 | 0.01010 |
| GNN | 0.45930 | 0.00555 |
| Neural Networks | 0.30080 | 0.00865 |

The direct candidates are therefore generally far beyond the `0.10` threshold,
whereas the indirect candidates are well below it.

---

# Confidence of newly added candidates

The candidates directly introduced by removing the distance filter do not have
low model consensus.

| Metric | Direct effect | Indirect effect |
|---|---:|---:|
| Mean maximum TOA agreement | 0.917 | 0.896 |
| Median maximum TOA agreement | 0.889 | 0.889 |
| Mean TOA votes | 8.25 / 9 | 8.06 / 9 |
| Median TOA votes | 8 / 9 | 8 / 9 |
| Unanimous 9/9 share | 25.4% | 6.1% |

The higher unanimity among direct candidates is an observation rather than
evidence that direct candidates are intrinsically "better": there are only
67 direct candidates overall, including only one in the GNN corpus.

---

# Aggregate topic-modeling comparison

## Drug Discovery

| Metric | With filter | Without filter | Delta |
|---|---:|---:|---:|
| Articles | 167125 | 171671 | +4546 |
| Mean final-window silhouette | 0.48647 | 0.48481 | -0.00166 |
| Mean final noise ratio | 0.43312 | 0.43582 | +0.00270 |
| Mean global topics | 2321.34 | 2389.52 | +68.17 |
| Mean integration-delay P90 | 10.208 | 10.250 | +0.042 |
| Mean TOA share | 0.04621 | 0.04602 | -0.00019 |

## GNN

| Metric | With filter | Without filter | Delta |
|---|---:|---:|---:|
| Articles | 33933 | 34096 | +163 |
| Mean final-window silhouette | 0.56556 | 0.56296 | -0.00260 |
| Mean final noise ratio | 0.38046 | 0.38270 | +0.00224 |
| Mean global topics | 532.43 | 538.28 | +5.84 |
| Mean integration-delay P90 | 5.067 | 5.044 | -0.022 |
| Mean TOA share | 0.05118 | 0.05048 | -0.00070 |

## Neural Networks

| Metric | With filter | Without filter | Delta |
|---|---:|---:|---:|
| Articles | 172536 | 185449 | +12913 |
| Mean final-window silhouette | 0.47683 | 0.47563 | -0.00120 |
| Mean final noise ratio | 0.47381 | 0.47797 | +0.00417 |
| Mean global topics | 2390.39 | 2584.02 | +193.63 |
| Mean integration-delay P90 | 11.917 | 12.172 | +0.256 |
| Mean TOA share | 0.04916 | 0.04958 | +0.00042 |

These results support the conclusion that the filter has only a small effect on
the global clustering and temporal statistics, despite the much larger
candidate-set turnover.

---

# Integration-delay robustness

The pooled integration-delay quantiles are highly stable.

For all 180 configurations per corpus:

| Corpus | P50 filtered / no-filter | P75 | P90 | P95 |
|---|---:|---:|---:|---:|
| Drug Discovery | 3 / 3 | 6 / 6 | 10 / 10 | 14 / 14 |
| GNN | 2 / 2 | 3 / 3 | 5 / 5 | 7 / 7 |
| Neural Networks | 3 / 3 | 7 / 7 | 12 / 12 | 16 / 16 |

Thus, removal of the distance filter does not materially change the main
integration-delay thresholds.

---

# Inter-model agreement robustness

Mean TOA majority agreement remains almost unchanged:

| Corpus | With filter | Without filter | Delta |
|---|---:|---:|---:|
| Drug Discovery | 0.95605 | 0.95616 | +0.00011 |
| GNN | 0.95432 | 0.95483 | +0.00050 |
| Neural Networks | 0.95306 | 0.95260 | -0.00046 |

Mean Fleiss' kappa for TOA also changes only slightly:

| Corpus | With filter | Without filter | Delta |
|---|---:|---:|---:|
| Drug Discovery | 0.13028 | 0.12974 | -0.00054 |
| GNN | 0.20107 | 0.19905 | -0.00202 |
| Neural Networks | 0.12355 | 0.12170 | -0.00184 |

---

# Stability among retained candidates

For the 652 retained candidates, model-level TOA votes remain highly stable,
even though the exact supporting parameter settings change more strongly.

| Corpus | TOA vote stability | Taxonomy-case stability | Mean support-setting Jaccard |
|---|---:|---:|---:|
| Drug Discovery | 0.922 | 0.756 | 0.323 |
| GNN | 0.965 | 0.805 | 0.518 |
| Neural Networks | 0.919 | 0.757 | 0.358 |

This distinction is important:

- model-level weak-signal decisions are relatively stable for retained
  candidates;
- the exact parameter configurations supporting those candidates can change
  substantially between the two corpus-selection conditions.

---

# Provenance checks

The filter-attribution analysis validates the complete candidate union:

```text
candidate_union                         = 1519
candidate_topic_pairs_with_raw_match    = 1519
unresolved_added                        = 0
```

All 471 removed candidates and all 652 retained candidates are
distance-eligible according to the canonical selection report:

```text
removed_distance_eligible_share  = 1.0
retained_distance_eligible_share = 1.0
```

No missing candidate was classified by assumption.

---

# Directory structure

```text
experiments/distance_filter_comparison/
├── README.md
├── scripts/
│   ├── build_distance_filter_comparison.py
│   ├── build_deep_screening_comparison.py
│   ├── build_filter_attribution_comparison.py
│   └── validate_distance_filter_comparison.py
├── slurm/
│   └── run_distance_filter_comparison.slurm
├── summaries/
├── figure_data/
├── figures/
│   ├── png/
│   └── pdf/
└── manifests/
```

---

# Main summary CSVs

The most useful files for inspection include:

```text
summaries/comparison_key_findings.csv
summaries/dataset_metric_summary.csv
summaries/model_metric_summary.csv
summaries/umap_metric_summary.csv
summaries/taxonomy_case_comparison.csv
summaries/integration_delay_comparison.csv
summaries/inter_model_agreement_comparison.csv
summaries/screening_candidate_set_summary.csv
summaries/screening_added_candidates.csv
summaries/screening_removed_candidates.csv
summaries/screening_retained_candidates.csv
summaries/screening_support_stability_summary.csv
summaries/screening_vote_stability_summary.csv
summaries/screening_candidate_status_profile.csv
summaries/screening_retained_candidate_change_summary.csv
summaries/screening_vote_overlap_coverage.csv
summaries/screening_rate_turnover_summary.csv
summaries/screening_added_candidate_origin.csv
summaries/screening_filter_effect_attribution_summary.csv
summaries/screening_added_mechanism_profile.csv
```

Candidate-level figure data and provenance are also retained under
`figure_data/` and `manifests/`.

---

# Figures

The comparison contains **20 matched PNG/PDF figure pairs**.

The figures cover:

1. article counts by corpus;
2. silhouette comparison;
3. HDBSCAN noise ratio;
4. global topic counts;
5. integration-delay P90;
6. TOA majority agreement;
7. TOA Fleiss' kappa;
8. Drug Discovery taxonomy;
9. GNN taxonomy;
10. Neural Networks taxonomy;
11. screening candidate counts;
12. candidate overlap;
13. candidate-set rates;
14. retained-candidate agreement;
15. support-setting stability;
16. candidate unanimity by status;
17. overlapping-vote coverage;
18. retained-candidate agreement change;
19. direct vs. indirect origin of newly added candidates;
20. confidence of added candidates by mechanism.

Bar-chart figures include numeric value labels to facilitate inspection.

---

# Reproduction

From the repository root:

```bash
sbatch \
  --chdir="$PWD" \
  --export=ALL,PYTHON_BIN=/path/to/python \
  experiments/distance_filter_comparison/slurm/run_distance_filter_comparison.slurm
```

The workflow runs:

```text
build_distance_filter_comparison.py
build_deep_screening_comparison.py
build_filter_attribution_comparison.py
validate_distance_filter_comparison.py
```

The filter-attribution step expects access to the canonical raw selection
report. On the LIP6 cluster the validated source used for this experiment was:

```text
/home/zve/weak-signals/data/raw/
SOUS_ENSEMBLE_SELECTION_TOP3_TOPICS-distance/
rapport_selection_work_ids_with_scores.csv
```

The path can be overridden through the `SELECTION_REPORT` environment variable.

---

# Validation

The final validated comparison reports:

```text
COMPARISON_VALIDATION=OK
paired_runs=540
candidate_union=1519
retained=652
added_without_filter=396
removed_without_filter=471
direct_distance_filter_added=67
indirect_clustering_added=329
unresolved_added=0
matched_figure_pairs=20
```

The comparison package was generated from validated outputs from both source
experiments and is intended to provide a reproducible scientific analysis of
the effect of the topic-distance corpus-selection criterion.
