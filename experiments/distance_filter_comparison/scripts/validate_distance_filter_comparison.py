#!/usr/bin/env python3
from pathlib import Path
import json
import pandas as pd

ROOT = Path.cwd() / "experiments" / "distance_filter_comparison"
SUMMARY = ROOT / "summaries"
FIGDATA = ROOT / "figure_data"
PNG = ROOT / "figures" / "png"
PDF = ROOT / "figures" / "pdf"

required = [
    ROOT / "README.md",
    ROOT / "manifests" / "comparison_provenance.json",
    FIGDATA / "paired_run_comparison_540.csv",
    FIGDATA / "screening_candidate_membership.csv",
    FIGDATA / "screening_support_setting_overlap.csv",
    FIGDATA / "screening_candidate_filter_attribution.csv",
    SUMMARY / "dataset_metric_summary.csv",
    SUMMARY / "model_metric_summary.csv",
    SUMMARY / "umap_metric_summary.csv",
    SUMMARY / "taxonomy_case_comparison.csv",
    SUMMARY / "integration_delay_comparison.csv",
    SUMMARY / "inter_model_agreement_comparison.csv",
    SUMMARY / "screening_candidate_set_summary.csv",
    SUMMARY / "screening_added_candidates.csv",
    SUMMARY / "screening_removed_candidates.csv",
    SUMMARY / "screening_retained_candidates.csv",
    SUMMARY / "comparison_key_findings.csv",
    SUMMARY / "screening_candidate_status_profile.csv",
    SUMMARY / "screening_retained_candidate_change_summary.csv",
    SUMMARY / "screening_candidate_subtype_summary.csv",
    SUMMARY / "screening_candidate_year_counts.csv",
    SUMMARY / "screening_vote_overlap_coverage.csv",
    SUMMARY / "screening_rate_turnover_summary.csv",
    SUMMARY / "paired_run_delta_distribution.csv",
    SUMMARY / "screening_added_candidate_origin.csv",
    SUMMARY / "screening_removed_candidate_filter_check.csv",
    SUMMARY / "screening_retained_candidate_filter_check.csv",
    SUMMARY / "screening_filter_effect_attribution_summary.csv",
    SUMMARY / "screening_added_mechanism_profile.csv",
]
missing = [str(p) for p in required if not p.is_file()]
if missing:
    raise SystemExit("Missing required outputs:\n" + "\n".join(missing))

paired = pd.read_csv(FIGDATA / "paired_run_comparison_540.csv")
if len(paired) != 540:
    raise SystemExit(f"paired_run_comparison_540.csv has {len(paired)} rows")

membership = pd.read_csv(FIGDATA / "screening_candidate_membership.csv")
if membership.candidate_id.duplicated().any():
    raise SystemExit("Duplicate candidate_id in screening_candidate_membership.csv")
valid_status = {"retained", "added_without_filter", "removed_without_filter"}
if set(membership.status) - valid_status:
    raise SystemExit(f"Unexpected screening statuses: {set(membership.status) - valid_status}")

summary = pd.read_csv(SUMMARY / "screening_candidate_set_summary.csv")
if set(summary.scope) != {"ALL", "T10211_drug_discovery", "T11273_gnn", "T10320_neural_networks"}:
    raise SystemExit("Unexpected screening scopes")
for r in summary.itertuples(index=False):
    if r.filtered_candidates != r.retained_candidates + r.removed_without_filter:
        raise SystemExit(f"Filtered candidate accounting failed for {r.scope}")
    if r.no_filter_candidates != r.retained_candidates + r.added_without_filter:
        raise SystemExit(f"No-filter candidate accounting failed for {r.scope}")
    union = r.retained_candidates + r.added_without_filter + r.removed_without_filter
    observed_union = membership.shape[0] if r.scope == "ALL" else membership[membership.topic_slug == r.scope].shape[0]
    if union != observed_union:
        raise SystemExit(f"Candidate union accounting failed for {r.scope}")

added = pd.read_csv(SUMMARY / "screening_added_candidates.csv")
removed = pd.read_csv(SUMMARY / "screening_removed_candidates.csv")
retained = pd.read_csv(SUMMARY / "screening_retained_candidates.csv")
allrow = summary[summary.scope == "ALL"].iloc[0]
if len(added) != allrow.added_without_filter or len(removed) != allrow.removed_without_filter or len(retained) != allrow.retained_candidates:
    raise SystemExit("Screening split CSV counts do not match ALL summary")

attrib = pd.read_csv(FIGDATA / "screening_candidate_filter_attribution.csv")
if len(attrib) != len(membership):
    raise SystemExit("Filter-attribution candidate union size mismatch")
if attrib.candidate_id.duplicated().any():
    raise SystemExit("Duplicate candidate_id in filter-attribution table")

origin = pd.read_csv(SUMMARY / "screening_filter_effect_attribution_summary.csv")
oall = origin[origin.scope == "ALL"]
if len(oall) != 1:
    raise SystemExit("Missing ALL filter-attribution summary row")
oall = oall.iloc[0]
if int(oall.added_candidates) != len(added):
    raise SystemExit("Added candidate attribution count mismatch")
if int(oall.direct_distance_filter_added + oall.indirect_clustering_added + oall.unresolved_added) != len(added):
    raise SystemExit("Added candidate attribution does not account for all added candidates")

png = {p.stem for p in PNG.glob("*.png")}
pdf = {p.stem for p in PDF.glob("*.pdf")}
if png != pdf:
    raise SystemExit(f"PNG/PDF stem mismatch: png_only={sorted(png-pdf)}, pdf_only={sorted(pdf-png)}")
if len(png) < 20:
    raise SystemExit(f"Expected at least 20 matched figures, found {len(png)}")

prov = json.loads((ROOT / "manifests" / "comparison_provenance.json").read_text())
if prov.get("paired_runs") != 540:
    raise SystemExit("Manifest paired_runs != 540")
deep = prov.get("deep_screening_extension", {})
if not deep.get("enabled"):
    raise SystemExit("Deep screening extension is not recorded in manifest")
if deep.get("n_embedding_models") != 9:
    raise SystemExit(f"Expected 9 embedding models, got {deep.get('n_embedding_models')}")
attrib_manifest = prov.get("distance_filter_attribution", {})
if not attrib_manifest.get("enabled"):
    raise SystemExit("Distance-filter attribution is not recorded in manifest")
if attrib_manifest.get("distance_threshold") != 0.10:
    raise SystemExit("Unexpected distance threshold in manifest")
if attrib_manifest.get("threshold_operator") != "<":
    raise SystemExit("Distance threshold must remain strict (<)")

print("COMPARISON_VALIDATION=OK")
print(f"paired_runs={len(paired)}")
print(f"candidate_union={len(membership)}")
print(f"retained={len(retained)}")
print(f"added_without_filter={len(added)}")
print(f"removed_without_filter={len(removed)}")
print(f"direct_distance_filter_added={int(oall.direct_distance_filter_added)}")
print(f"indirect_clustering_added={int(oall.indirect_clustering_added)}")
print(f"unresolved_added={int(oall.unresolved_added)}")
print(f"matched_figure_pairs={len(png)}")
