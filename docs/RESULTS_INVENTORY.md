# Results Inventory

## Canonical final results

The canonical final experiment is the 540-configuration grid:

results/final_540/summaries/topic_modeling_all_runs_summary.csv

Expected content:

- 540 rows
- UMAP dimensions: 2, 5, 10, 20, 30
- 180 configurations per dataset
- 108 configurations per UMAP dimension
- alignment thresholds: 0.5 and 0.7
- HDBSCAN minimum cluster sizes: 5 and 10

## Final result folders

results/final_540/summaries/
results/final_540/figures/
results/final_540/weak_signal_screening/

## Figures

Main figure folders:

results/final_540/figures/global_metrics/
results/final_540/figures/silhouette_heatmaps/
results/final_540/figures/silhouette_summary/
results/final_540/figures/integration_delay/
results/final_540/figures/inter_model_agreement/

## Weak-signal screening

Automatic weak-signal screening outputs are stored in:

results/final_540/weak_signal_screening/

Important files:

- weak_signal_screening_report.md
- weak_signal_candidates_ranked.csv
- candidate_details/

## Sensitivity analysis

The align=0.3 quick sensitivity test is not part of the main 540-configuration grid. It is stored separately in:

results/sensitivity/align03/

The valid files are:

- align03_quick_comparison_v2.csv
- align03_quick_conclusion_v2.md

Older align=0.3 files without the _v2 suffix should not be used.

## Legacy 324-configuration results

Older 324-configuration report assets are intentionally not kept in the active repository tree because the final analysis uses the 540-configuration grid.

They remain recoverable from Git history and from the original local and cluster workspaces if needed.
