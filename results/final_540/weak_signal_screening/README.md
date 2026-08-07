# Weak-signal screening — experiment with distance filter

This directory contains the **exhaustive algorithmic weak-signal candidate listing**
for the validated main experiment using the strict topic-distance corpus filter:

```text
topic_distance < 0.10
```

It is different from `../case_studies/`: this directory answers **which articles
satisfy the automatic weak-signal screening rule across the full validated
540-run grid**, whereas `case_studies/` prepares a narrower set of `TOAfirst`
trajectories for qualitative/manual inspection.

## Source experiment

Before topic modeling, the main experiment uses the strict corpus-selection rule:

```text
topic_distance < 0.10
```

The screening is then generated from the validated 540 topic-modeling runs:

- 3 scientific corpora
- 20 parameter settings per corpus
- 9 embedding models per setting
- HDBSCAN only

Thus:

```text
3 corpora × 20 settings × 9 models = 540 runs
```

The 20 settings per corpus correspond to:

```text
5 UMAP dimensions × 2 alignment thresholds × 2 HDBSCAN settings
```

## Automatic selection rule

For each article and each parameter setting, the nine embedding models assign a
temporal taxonomy case.

A model contributes a **TOA vote** when it labels the article as either:

```text
TOAfirst
TOAlate
```

An article becomes a weak-signal candidate when, in **at least one parameter
setting**, at least **8 of the 9 embedding models** give a TOA vote:

```text
TOA votes >= 8 / 9
```

There is no top-N restriction and no qualitative/manual judgment at this stage.

A candidate that satisfies the rule in several parameter settings still appears
only once in `candidates.csv`; the different qualifying settings are stored in
`supporting_configurations.csv`.

## Validated counts

For the main experiment with `topic_distance < 0.10`:

```text
unique candidates                 = 1,123
supporting candidate/settings     = 5,656
stored model votes                = 50,904
```

The model-vote count is consistent with:

```text
5,656 qualifying candidate/settings × 9 models = 50,904 votes
```

Candidate counts by corpus:

```text
Drug Discovery       425
Neural Networks      479
GNN                  219
Total              1,123
```

## Files

- `candidates.csv`: one row per unique screened candidate.
- `supporting_configurations.csv`: one row per candidate and qualifying parameter setting.
- `model_votes.csv`: the nine individual model classifications behind every qualifying candidate/setting pair.
- `source_runs.csv`: the exact 540 validated source runs used to generate the screening.
- `provenance.json`: source fingerprints, schemas, selection rule and validated counts.
- `candidates/`: one detailed folder per candidate with metadata, supporting settings, votes and trajectory/topic context.

## Relationship to `case_studies/`

`weak_signal_screening/` is the **exhaustive quantitative screening output**.

`case_studies/` is a separate qualitative-analysis layer. Its principal
automatic builder is:

```text
scripts/screening/select_high_agreement_toafirst_cases.py
```

The case-study builder does **not** use exactly the same selection rule. It:

1. takes the single best inter-model-agreement parameter setting for each corpus;
2. focuses specifically on `TOAfirst`;
3. requires at least 67% agreement, which with nine models means at least
   **7/9 models classify the article as `TOAfirst`**;
4. computes anticipation and trajectory information;
5. prepares qualitative material for manual validation.

Therefore the two directories answer different questions:

```text
weak_signal_screening/
    Which articles pass the global automatic weak-signal screening rule?

case_studies/
    Which high-agreement TOAfirst trajectories are useful for detailed
    retrospective scientific inspection?
```

Because the thresholds and scopes differ (`8/9 TOA in any setting` versus
`>=7/9 TOAfirst in one selected setting`), the case-study pool is **not
mathematically guaranteed to be a strict subset** of the 1,123 screening
candidates.

See `../case_studies/README.md` for the detailed case-study selection logic.

## Relationship to the no-distance-filter experiment

The complementary experiment without the topic-distance filter is isolated under:

```text
experiments/no_distance_filter/
```

Its weak-signal screening contains 1,048 candidates. The controlled comparison
between the two experiments is documented under:

```text
experiments/distance_filter_comparison/
```

The comparison shows:

```text
with filter        1,123 candidates
without filter     1,048 candidates
retained             652
added without filter 396
removed without filter 471
Jaccard             0.429
```

These figures should be used for comparisons; this directory itself contains
only the canonical screening output for the **with-distance-filter** experiment.

## Regeneration

The final 540-artifact pipeline regenerates and validates the screening from
fresh trajectory outputs. The checked-in screening directory is a result, not
an input to recomputation.
