# Weak-signal candidate listing

This directory contains an unordered listing of high-agreement TOA candidates
derived from the validated 540-run experiment.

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
- `provenance.json`: grid validation, selection rule, counts, and source checksum.

`candidates/` contains one stable folder per candidate. Each folder contains
candidate metadata, all supporting parameter settings, all nine model votes for
each supporting setting, topic-creation articles, later integrated articles,
and evolution tables by appearance and integration year.

## Regeneration

Run `scripts/screening/generate_weak_signal_candidate_listing.py` on the LIP6
cluster, then validate the preview with
`scripts/screening/validate_weak_signal_candidate_listing.py`.
