# Weak-signal screening — no-distance-filter experiment

This directory contains the **exhaustive algorithmic weak-signal candidate listing**
for the validated no-distance-filter experiment.

It is the canonical quantitative screening output for this experiment.

The related qualitative candidate pool is stored in:

```text
../case_studies/
```

Unlike the previous inherited/hard-coded case-study material, the current
no-distance `case_studies/` directory is generated directly from this screening
and is therefore a reproducible subset of it.

## Source experiment

The screening is generated from the validated 540 topic-modeling runs:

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

## Automatic screening rule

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

Equivalently:

```text
candidate(article) =
    exists parameter_setting
    such that at least 8/9 models classify the article
    as TOAfirst or TOAlate
```

There is no top-N restriction and no qualitative/manual judgment at this stage.

A candidate that satisfies the rule in several parameter settings still appears
only once in `candidates.csv`; the different qualifying settings are stored in
`supporting_configurations.csv`.

## Validated counts

For the no-distance-filter experiment:

```text
unique candidates                 = 1,048
supporting candidate/settings     = 5,417
stored model votes                = 48,753
```

The model-vote count is consistent with:

```text
5,417 qualifying candidate/settings × 9 models = 48,753 votes
```

Candidate counts by corpus:

| Corpus | Candidates |
|---|---:|
| Drug Discovery | 431 |
| Neural Networks | 430 |
| Graph Neural Networks / GNN | 187 |
| **Total** | **1,048** |

## Main files

### `candidates.csv`

One row per unique screened candidate.

Useful fields include:

- candidate/work identifier;
- corpus/topic;
- title, DOI and date metadata;
- `max_toa_votes`;
- `max_toafirst_votes`;
- `max_toalate_votes`;
- `max_agreement_ratio`;
- `n_supporting_settings`.

### `supporting_configurations.csv`

One row per candidate and parameter setting in which the candidate satisfies the
`>= 8/9 TOA` rule.

This file records where in the parameter grid each candidate is supported.

### `model_votes.csv`

The nine individual model classifications for every qualifying
candidate/setting pair.

This is the model-level evidence behind the screening decision.

### `source_runs.csv`

The exact validated source runs used to build the screening artifacts.

### `provenance.json`

Generation and validation provenance, including source fingerprints, expected
counts and schema information.

### `candidates/`

Detailed per-candidate folders containing metadata, supporting configurations,
model votes and trajectory/topic context.

## Relationship to `case_studies/`

The current no-distance case-study layer is generated **directly from this
canonical screening**.

The case-study builder is:

```text
scripts/case_studies/build_no_distance_case_study_candidates.py
```

and is validated by:

```text
scripts/case_studies/validate_no_distance_case_study_candidates.py
```

The selection logic is:

```text
canonical weak-signal screening candidate
+
max_toafirst_votes >= 7
```

Therefore a case-study candidate must first already satisfy the canonical
screening rule:

```text
>= 8/9 TOAfirst OR TOAlate
in at least one parameter setting
```

and then additionally satisfy:

```text
max_toafirst_votes >= 7
```

This creates a **strict, reproducible subset** of the 1,048 no-distance screening
candidates.

Current case-study counts are:

| Corpus | Screening candidates | Case-study candidates |
|---|---:|---:|
| Drug Discovery | 431 | 268 |
| Neural Networks | 430 | 289 |
| Graph Neural Networks / GNN | 187 | 163 |
| **Total** | **1,048** | **720** |

So the distinction is now:

```text
weak_signal_screening/
    exhaustive automatic weak-signal screening
    1,048 unique candidates
    rule: >= 8/9 TOAfirst OR TOAlate in at least one setting

case_studies/
    reproducible qualitative candidate pool
    720 candidates
    rule: screening candidate + max_toafirst_votes >= 7
```

The `case_studies/` directory no longer contains article-specific outputs tied
to a fixed work ID. Detailed scientific inspection of individual candidates
should be generated later, on demand, in a separate manual-analysis workspace.

See:

```text
../case_studies/README.md
```

for the full case-study documentation.

## Relationship to the distance-filtered experiment

The main experiment with the strict filter uses:

```text
topic_distance < 0.10
```

and contains:

```text
1,123 weak-signal candidates
```

The no-distance experiment contains:

```text
1,048 weak-signal candidates
```

The controlled comparison is documented under:

```text
experiments/distance_filter_comparison/
```

Key set-comparison results are:

```text
with filter             1,123
without filter          1,048
retained                  652
added without filter      396
removed without filter    471
Jaccard                  0.429
```

These comparison figures should be taken from
`experiments/distance_filter_comparison/`; this directory contains only the
canonical screening output for the no-distance experiment.

## Regeneration

The screening artifacts are generated from validated no-distance trajectory
outputs and must not be replaced by artifacts from the filtered experiment.

The case-study candidate layer is subsequently rebuilt from this canonical
screening, rather than from hard-coded candidate lists or article-specific
scripts.
