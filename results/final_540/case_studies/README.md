# Case studies — experiment with distance filter

This directory contains **qualitative validation material** for selected
anticipatory-outlier trajectories from the main experiment using:

```text
topic_distance < 0.10
```

It is not the exhaustive weak-signal candidate listing. The exhaustive automatic
screening is stored in:

```text
../weak_signal_screening/
```

The two directories use related but different selection logic.

## Scientific purpose

The temporal taxonomy distinguishes two anticipatory-outlier classes:

```text
TOAfirst : TA < TI = TT
TOAlate  : TA < TT < TI
```

where:

- `TA` is the article appearance time;
- `TT` is the creation time of the topic later joined by the article;
- `TI` is the article's first integration time.

`TOAfirst` is particularly convenient for retrospective case studies because
the article appears before the topic and joins it exactly when the topic forms.

The purpose of this directory is to inspect concrete examples and ask whether
an automatically detected trajectory corresponds to a scientifically meaningful
anticipatory signal rather than a clustering artifact.

## Main automatic case-study selection

The principal builder is:

```text
scripts/screening/select_high_agreement_toafirst_cases.py
```

For each corpus, the script:

1. reads the parameter setting selected as the best inter-model-agreement setting;
2. loads the nine model trajectories for that single setting;
3. counts how many models classify each article specifically as `TOAfirst`;
4. keeps the article when at least 67% of models agree;
5. with nine models, `ceil(0.67 × 9) = 7`, so the operational threshold is
   **at least 7/9 `TOAfirst` models**;
6. computes median temporal quantities over the `TOAfirst` models;
7. computes anticipation as `TT - TA`;
8. sorts candidates primarily by the number of `TOAfirst` models, then
   anticipation duration, then `TOAfirst` agreement share.

So the automatic case-study rule is:

```text
one selected parameter setting per corpus
+
TOAfirst only
+
at least 7/9 models
```

## Difference from `weak_signal_screening/`

The exhaustive screening rule is:

```text
at least 8/9 models classify the article as
TOAfirst OR TOAlate
in at least one of the 20 parameter settings
```

The case-study rule is:

```text
at least 7/9 models classify the article specifically as
TOAfirst
in the one selected best-agreement setting for the corpus
```

| Aspect | `weak_signal_screening/` | `case_studies/` |
|---|---|---|
| Purpose | exhaustive automatic detection | qualitative/manual inspection |
| Parameter settings | all 20 per corpus | one selected setting per corpus |
| Accepted taxonomy | `TOAfirst` or `TOAlate` | `TOAfirst` only |
| Model threshold | >= 8/9 TOA votes | >= 7/9 `TOAfirst` votes |
| Top-N | none | qualitative pack uses top candidates |
| Manual interpretation | no | yes |
| Output status | screening candidates | case-study candidates/evidence |

Consequently, `case_studies/` should **not** be described simply as a subset of
the 1,123 screened candidates. The procedures overlap conceptually, but strict
set containment is not guaranteed.

## Files

### `high_agreement_TOAfirst_candidates.csv`

The complete candidate table produced by the high-agreement `TOAfirst`
case-study procedure.

It contains fields such as corpus, work ID, selected parameters, model agreement,
median `TA`/`TT`/`TI`, anticipation, integration delay, representative
model/topic and article metadata.

This is a **case-study candidate pool**, not the canonical exhaustive
weak-signal screening list.

### `high_agreement_TOAfirst_qualitative_pack.md`

Human-readable inspection pack.

The case-study builder uses:

```text
TOP_PER_TOPIC = 12
```

so it prepares up to 12 leading cases per corpus after sorting the automatic
case-study candidates.

For each displayed case, the pack includes article identity, agreement,
anticipation, median `TA`/`TT`/`TI`, label counts, article excerpt when
available, later articles associated with the same representative topic, and
manual validation questions.

The intended manual verdict is:

```text
true anticipatory signal
weak signal but ambiguous
false positive
```

### `TOAfirst_manual_validation_shortlist.csv`

A further shortlist prepared for manual scientific validation.

The file contains fields such as:

```text
selection_score
why_selected
manual_verdict
notes
```

and current entries include prioritization signals such as unanimous/high
`TOAfirst` agreement, interpretable title keywords and reasonable anticipation
intervals.

Important provenance note: the inspected automatic builder
`select_high_agreement_toafirst_cases.py` does **not** define the exact
`selection_score` formula used by this shortlist. This shortlist should
therefore be treated as a **manual/practical prioritization layer**, not as an
additional canonical automatic screening rule, unless that scoring procedure is
documented separately.

### Candidate-specific topic evidence CSVs

Files such as:

```text
topic_creation_articles_W1983220355_TT1991_gid108.csv
topic_evolution_articles_W1983220355_TT1991_to_1996.csv
```

contain evidence assembled for one individually inspected case.

They are candidate-specific qualitative evidence and should not be interpreted
as exhaustive outputs for all weak-signal candidates.

## Example from the qualitative pack

For Drug Discovery, the generated qualitative pack records:

```text
UMAP = 10
alignment threshold = 0.5
HDBSCAN min_cluster_size = 10
high-agreement threshold = at least 7/9 TOAfirst models
```

One displayed Alzheimer's-related article from 1994 is classified `TOAfirst` by
9/9 models, with median topic creation/integration in 1997 and an estimated
three-year anticipation interval. The pack then lists later articles associated
with the same representative topic for qualitative checking.

## Recommended interpretation

Use `weak_signal_screening/` for quantitative statements such as the number of
automatically screened weak-signal candidates:

```text
1,123 candidates with topic_distance < 0.10
```

Use `case_studies/` for qualitative statements and concrete examples of
anticipatory topic trajectories.

Do not use the case-study candidate count as a replacement for the screening
candidate count, and do not present an automatically selected case study as a
confirmed scientific weak signal before manual validation.
