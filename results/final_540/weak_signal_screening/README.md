# Weak-signal candidate listing

This directory contains an unordered listing of high-agreement TOA candidates
derived from the same validated canonical 540-row source used for the final
summaries, figure data, and figures.

Selection rule: an article is included when at least 8 of the
9 embedding models classify it as `TOAfirst` or
`TOAlate` in at least one parameter setting.

No candidate is excluded, scored, assigned a screening status, or limited by a
top-N rule. Candidate rows and folders use stable dataset/work identifiers.

## Files

- `candidates.csv`: one row per unique dataset/article candidate.
- `supporting_configurations.csv`: one row per candidate and qualifying setting.
- `model_votes.csv`: the nine model classifications behind each qualifying setting.
- `source_runs.csv`: the exact 540 validated runs used for generation.
- `provenance.json`: canonical source hash, code revision, selection rule,
  schemas, and validated counts.

`candidates/` contains one stable folder per candidate. Each folder contains
candidate metadata, all supporting parameter settings, all nine model votes for
each supporting setting, topic-creation articles, later integrated articles,
and evolution tables by appearance and integration year.

## Regeneration

The central `scripts/pipeline/build_final_540_artifacts.py` workflow regenerates
this directory from the fresh 540 run trajectories in a staging tree, validates
every CSV and JSON file, and promotes it atomically with the other final
artifacts. It never reuses this checked-in directory as an input.
