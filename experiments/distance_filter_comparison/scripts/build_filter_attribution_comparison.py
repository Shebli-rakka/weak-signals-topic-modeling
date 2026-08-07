#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT = Path.cwd().resolve()
ROOT = PROJECT / "experiments" / "distance_filter_comparison"
SUMMARY = ROOT / "summaries"
FIGDATA = ROOT / "figure_data"
PNG = ROOT / "figures" / "png"
PDF = ROOT / "figures" / "pdf"
MANIFESTS = ROOT / "manifests"

DEFAULT_SELECTION_REPORT = Path(
    "/home/zve/weak-signals/data/raw/"
    "SOUS_ENSEMBLE_SELECTION_TOP3_TOPICS-distance/"
    "rapport_selection_work_ids_with_scores.csv"
)
SELECTION_REPORT = Path(os.environ.get("SELECTION_REPORT", str(DEFAULT_SELECTION_REPORT)))

DISTANCE_THRESHOLD = 0.10  # strict: topic_distance < 0.10

TOPIC_ORDER = [
    "T10211_drug_discovery",
    "T11273_gnn",
    "T10320_neural_networks",
]
TOPIC_LABELS = {
    "T10211_drug_discovery": "Drug Discovery",
    "T11273_gnn": "Graph Neural Networks / GNN",
    "T10320_neural_networks": "Neural Networks",
}
TOPIC_IDS = {
    "T10211_drug_discovery": "T10211",
    "T11273_gnn": "T11273",
    "T10320_neural_networks": "T10320",
}
CMAP = plt.get_cmap("cividis")
TOPIC_COLORS = {
    "T10211_drug_discovery": CMAP(0.18),
    "T11273_gnn": CMAP(0.55),
    "T10320_neural_networks": CMAP(0.82),
}



def add_bar_value_labels(ax, fontsize=8, padding=3):
    """Display numeric values on top of vertical bars."""
    ymax = 0.0

    for container in ax.containers:
        # Only process matplotlib bar containers.
        if not hasattr(container, "patches"):
            continue

        labels = []
        has_bars = False

        for bar in container:
            if not hasattr(bar, "get_height"):
                labels.append("")
                continue

            h = bar.get_height()

            try:
                h = float(h)
            except (TypeError, ValueError):
                labels.append("")
                continue

            if not np.isfinite(h):
                labels.append("")
                continue

            has_bars = True
            ymax = max(ymax, h)

            # Adaptive precision.
            if abs(h) >= 100:
                labels.append(f"{h:,.0f}")
            elif abs(h) >= 10:
                labels.append(f"{h:.1f}")
            elif abs(h) >= 1:
                labels.append(f"{h:.2f}".rstrip("0").rstrip("."))
            else:
                labels.append(f"{h:.3f}".rstrip("0").rstrip("."))

        if has_bars:
            ax.bar_label(
                container,
                labels=labels,
                padding=padding,
                fontsize=fontsize,
            )

    # Leave enough room above labels.
    if ymax > 0:
        current_bottom, current_top = ax.get_ylim()
        required_top = ymax * 1.13
        if required_top > current_top:
            ax.set_ylim(current_bottom, required_top)


def read(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def save(df: pd.DataFrame, name: str, where: Path = SUMMARY) -> None:
    df.to_csv(where / name, index=False)


def savefig(fig, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(PNG / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def filled(frame: pd.DataFrame, left: str, right: str) -> pd.Series:
    a = frame[left] if left in frame.columns else pd.Series(np.nan, index=frame.index)
    b = frame[right] if right in frame.columns else pd.Series(np.nan, index=frame.index)
    return a.fillna(b)


def main() -> None:
    if not SELECTION_REPORT.is_file():
        raise FileNotFoundError(
            f"Selection report not found: {SELECTION_REPORT}\n"
            "Set SELECTION_REPORT to the canonical rapport_selection_work_ids_with_scores.csv."
        )

    membership = read(FIGDATA / "screening_candidate_membership.csv").copy()
    if membership["candidate_id"].duplicated().any():
        raise ValueError("candidate_id is not unique in screening_candidate_membership.csv")

    membership["work_id"] = filled(membership, "work_id_filtered", "work_id_no_filter").astype(str)
    membership["title"] = filled(membership, "title_filtered", "title_no_filter")
    membership["doi"] = filled(membership, "doi_filtered", "doi_no_filter")
    membership["year"] = filled(membership, "year_filtered", "year_no_filter")
    membership["matched_topic_id"] = membership["topic_slug"].map(TOPIC_IDS)

    if membership["matched_topic_id"].isna().any():
        bad = membership.loc[membership["matched_topic_id"].isna(), "topic_slug"].unique().tolist()
        raise ValueError(f"Unknown topic_slug values: {bad}")

    candidate_work_ids = set(membership["work_id"])
    topic_ids = set(TOPIC_IDS.values())

    usecols = [
        "id",
        "matched_topic_id",
        "matched_rank",
        "matched_rank_label",
        "selection_source",
        "topic_score",
        "topic_distance",
    ]
    raw = pd.read_csv(
        SELECTION_REPORT,
        usecols=usecols,
        dtype={
            "id": "string",
            "matched_topic_id": "string",
            "matched_rank_label": "string",
            "selection_source": "string",
        },
    )
    raw_selection_report_total_rows = len(raw)
    raw = raw[
        raw["id"].astype(str).isin(candidate_work_ids)
        & raw["matched_topic_id"].astype(str).isin(topic_ids)
    ].copy()
    raw["id"] = raw["id"].astype(str)
    raw["matched_topic_id"] = raw["matched_topic_id"].astype(str)
    raw["topic_distance"] = pd.to_numeric(raw["topic_distance"], errors="coerce")
    raw["topic_score"] = pd.to_numeric(raw["topic_score"], errors="coerce")
    raw["matched_rank"] = pd.to_numeric(raw["matched_rank"], errors="coerce")

    rows = []
    for (work_id, topic_id), g in raw.groupby(["id", "matched_topic_id"], sort=False):
        distances = g["topic_distance"].dropna()
        scores = g["topic_score"].dropna()
        ranks = g["matched_rank"].dropna()
        eligible = bool((distances < DISTANCE_THRESHOLD).any()) if len(distances) else False
        ineligible = bool((distances >= DISTANCE_THRESHOLD).any()) if len(distances) else False
        rows.append(
            {
                "work_id": work_id,
                "matched_topic_id": topic_id,
                "raw_matching_rows": len(g),
                "n_distinct_topic_distances": int(distances.nunique()),
                "topic_distance_min": distances.min() if len(distances) else np.nan,
                "topic_distance_median": distances.median() if len(distances) else np.nan,
                "topic_distance_max": distances.max() if len(distances) else np.nan,
                "topic_score_max": scores.max() if len(scores) else np.nan,
                "matched_rank_min": ranks.min() if len(ranks) else np.nan,
                "matched_rank_max": ranks.max() if len(ranks) else np.nan,
                "has_valid_topic_distance": bool(len(distances)),
                "distance_filter_eligible_any_row": eligible,
                "distance_filter_ineligible_any_row": ineligible,
                "mixed_distance_threshold_rows": bool(eligible and ineligible),
            }
        )

    raw_summary = pd.DataFrame(rows)
    attributed = membership.merge(
        raw_summary,
        on=["work_id", "matched_topic_id"],
        how="left",
        validate="many_to_one",
    )
    attributed["has_raw_selection_match"] = attributed["raw_matching_rows"].notna()
    attributed["distance_filter_eligible_any_row"] = (
        attributed["distance_filter_eligible_any_row"].fillna(False).astype(bool)
    )
    attributed["has_valid_topic_distance"] = (
        attributed["has_valid_topic_distance"].fillna(False).astype(bool)
    )
    attributed["distance_margin_from_threshold"] = (
        attributed["topic_distance_min"] - DISTANCE_THRESHOLD
    )

    def classify(row) -> str:
        status = row["status"]
        if not row["has_raw_selection_match"] or not row["has_valid_topic_distance"]:
            return "UNRESOLVED_RAW_DISTANCE"
        eligible = bool(row["distance_filter_eligible_any_row"])
        if status == "added_without_filter":
            return (
                "INDIRECT_CLUSTERING_EFFECT_ADDED"
                if eligible
                else "DIRECT_DISTANCE_FILTER_EFFECT_ADDED"
            )
        if status == "removed_without_filter":
            return (
                "INDIRECT_CLUSTERING_EFFECT_REMOVED"
                if eligible
                else "CONSISTENCY_WARNING_REMOVED_NOT_FILTER_ELIGIBLE"
            )
        if status == "retained":
            return (
                "STABLE_RETAINED"
                if eligible
                else "CONSISTENCY_WARNING_RETAINED_NOT_FILTER_ELIGIBLE"
            )
        return "UNRESOLVED_STATUS"

    attributed["filter_effect_attribution"] = attributed.apply(classify, axis=1)

    keep_cols = [
        "candidate_id",
        "topic_slug",
        "topic_label",
        "status",
        "work_id",
        "title",
        "doi",
        "year",
        "matched_topic_id",
        "filter_effect_attribution",
        "has_raw_selection_match",
        "raw_matching_rows",
        "n_distinct_topic_distances",
        "topic_distance_min",
        "topic_distance_median",
        "topic_distance_max",
        "topic_score_max",
        "matched_rank_min",
        "matched_rank_max",
        "has_valid_topic_distance",
        "distance_filter_eligible_any_row",
        "distance_filter_ineligible_any_row",
        "mixed_distance_threshold_rows",
        "distance_margin_from_threshold",
        "max_toa_votes_filtered",
        "max_toa_votes_no_filter",
        "max_agreement_ratio_filtered",
        "max_agreement_ratio_no_filter",
        "n_supporting_settings_filtered",
        "n_supporting_settings_no_filter",
    ]
    keep_cols = [c for c in keep_cols if c in attributed.columns]
    detailed = attributed[keep_cols].copy()
    save(detailed, "screening_candidate_filter_attribution.csv", FIGDATA)

    added = detailed[detailed["status"] == "added_without_filter"].copy()
    removed = detailed[detailed["status"] == "removed_without_filter"].copy()
    retained = detailed[detailed["status"] == "retained"].copy()

    save(added, "screening_added_candidate_origin.csv")
    save(removed, "screening_removed_candidate_filter_check.csv")
    save(retained, "screening_retained_candidate_filter_check.csv")

    direct_label = "DIRECT_DISTANCE_FILTER_EFFECT_ADDED"
    indirect_added_label = "INDIRECT_CLUSTERING_EFFECT_ADDED"
    unresolved_label = "UNRESOLVED_RAW_DISTANCE"

    summary_rows = []
    for scope in ["ALL"] + TOPIC_ORDER:
        a = added if scope == "ALL" else added[added["topic_slug"] == scope]
        r = removed if scope == "ALL" else removed[removed["topic_slug"] == scope]
        k = retained if scope == "ALL" else retained[retained["topic_slug"] == scope]

        direct = a[a["filter_effect_attribution"] == direct_label]
        indirect = a[a["filter_effect_attribution"] == indirect_added_label]
        unresolved = a[a["filter_effect_attribution"] == unresolved_label]

        def median_or_nan(df, col):
            return pd.to_numeric(df[col], errors="coerce").median() if len(df) and col in df else np.nan

        summary_rows.append(
            {
                "scope": scope,
                "topic_label": "All datasets" if scope == "ALL" else TOPIC_LABELS[scope],
                "added_candidates": len(a),
                "direct_distance_filter_added": len(direct),
                "indirect_clustering_added": len(indirect),
                "unresolved_added": len(unresolved),
                "direct_share_of_added": np.nan if len(a) == 0 else len(direct) / len(a),
                "indirect_share_of_added": np.nan if len(a) == 0 else len(indirect) / len(a),
                "unresolved_share_of_added": np.nan if len(a) == 0 else len(unresolved) / len(a),
                "direct_added_median_topic_distance": median_or_nan(direct, "topic_distance_min"),
                "indirect_added_median_topic_distance": median_or_nan(indirect, "topic_distance_min"),
                "direct_added_median_agreement_ratio": median_or_nan(direct, "max_agreement_ratio_no_filter"),
                "indirect_added_median_agreement_ratio": median_or_nan(indirect, "max_agreement_ratio_no_filter"),
                "direct_added_median_toa_votes": median_or_nan(direct, "max_toa_votes_no_filter"),
                "indirect_added_median_toa_votes": median_or_nan(indirect, "max_toa_votes_no_filter"),
                "removed_candidates": len(r),
                "removed_distance_eligible_share": (
                    np.nan if len(r) == 0
                    else float(r["distance_filter_eligible_any_row"].mean())
                ),
                "retained_candidates": len(k),
                "retained_distance_eligible_share": (
                    np.nan if len(k) == 0
                    else float(k["distance_filter_eligible_any_row"].mean())
                ),
            }
        )
    origin_summary = pd.DataFrame(summary_rows)
    save(origin_summary, "screening_filter_effect_attribution_summary.csv")

    # Distance/confidence profile for the two mechanisms among newly added candidates.
    profile_rows = []
    for scope in ["ALL"] + TOPIC_ORDER:
        a = added if scope == "ALL" else added[added["topic_slug"] == scope]
        for mechanism, label in [
            (direct_label, "Direct distance-filter effect"),
            (indirect_added_label, "Indirect clustering effect"),
            (unresolved_label, "Unresolved"),
        ]:
            g = a[a["filter_effect_attribution"] == mechanism]
            if g.empty:
                continue
            agreement = pd.to_numeric(g.get("max_agreement_ratio_no_filter"), errors="coerce")
            votes = pd.to_numeric(g.get("max_toa_votes_no_filter"), errors="coerce")
            distance = pd.to_numeric(g.get("topic_distance_min"), errors="coerce")
            profile_rows.append(
                {
                    "scope": scope,
                    "topic_label": "All datasets" if scope == "ALL" else TOPIC_LABELS[scope],
                    "mechanism": mechanism,
                    "mechanism_label": label,
                    "n_candidates": len(g),
                    "topic_distance_min_median": distance.median(),
                    "topic_distance_min_q25": distance.quantile(0.25),
                    "topic_distance_min_q75": distance.quantile(0.75),
                    "agreement_ratio_mean": agreement.mean(),
                    "agreement_ratio_median": agreement.median(),
                    "toa_votes_mean": votes.mean(),
                    "toa_votes_median": votes.median(),
                    "unanimous_9of9_share": float((votes >= 9).mean()),
                }
            )
    profile = pd.DataFrame(profile_rows)
    save(profile, "screening_added_mechanism_profile.csv")

    # Figure 19: mechanism split among added candidates.
    plot = origin_summary[origin_summary["scope"].isin(TOPIC_ORDER)].set_index("scope").reindex(TOPIC_ORDER).reset_index()
    x = np.arange(len(plot))
    fig, ax = plt.subplots(figsize=(10.3, 5.7))
    bottom = np.zeros(len(plot))
    mechanisms = [
        ("direct_distance_filter_added", "Direct distance-filter effect", ""),
        ("indirect_clustering_added", "Indirect clustering effect", "///"),
        ("unresolved_added", "Unresolved", "xx"),
    ]
    for col, label, hatch in mechanisms:
        vals = plot[col].to_numpy(dtype=float)
        for i, row in plot.iterrows():
            ax.bar(
                i,
                vals[i],
                bottom=bottom[i],
                color=TOPIC_COLORS[row.scope],
                alpha=0.95 if hatch == "" else 0.65,
                hatch=hatch,
                edgecolor="black",
                linewidth=0.6,
            )
        bottom += vals
    ax.set_xticks(x, [TOPIC_LABELS[t] for t in plot.scope], rotation=12, ha="right")
    ax.set_ylabel("New weak-signal candidates without distance filter")
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor="black", hatch=h, label=l)
            for _, l, h in mechanisms
        ],
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "19_screening_added_candidate_origin_by_topic")

    # Figure 20: confidence of direct vs indirect newly added candidates.
    p = profile[
        profile["scope"].isin(TOPIC_ORDER)
        & profile["mechanism"].isin([direct_label, indirect_added_label])
    ].copy()
    fig, ax = plt.subplots(figsize=(10.3, 5.7))
    width = 0.32
    for i, topic in enumerate(TOPIC_ORDER):
        color = TOPIC_COLORS[topic]
        d = p[(p.scope == topic) & (p.mechanism == direct_label)]
        q = p[(p.scope == topic) & (p.mechanism == indirect_added_label)]
        if not d.empty:
            ax.bar(
                i - width / 2,
                100 * d.iloc[0].agreement_ratio_mean,
                width,
                color=color,
                edgecolor="black",
                linewidth=0.6,
            )
        if not q.empty:
            ax.bar(
                i + width / 2,
                100 * q.iloc[0].agreement_ratio_mean,
                width,
                color=color,
                alpha=0.65,
                hatch="///",
                edgecolor="black",
                linewidth=0.6,
            )
    ax.set_xticks(range(len(TOPIC_ORDER)), [TOPIC_LABELS[t] for t in TOPIC_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Mean maximum TOA agreement ratio (%)")
    ax.legend(
        handles=[
            Patch(facecolor="white", edgecolor="black", label="Direct distance-filter effect"),
            Patch(facecolor="white", edgecolor="black", hatch="///", label="Indirect clustering effect"),
        ],
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "20_screening_added_candidate_confidence_by_origin")

    manifest_path = MANIFESTS / "comparison_provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["distance_filter_attribution"] = {
        "enabled": True,
        "distance_threshold": DISTANCE_THRESHOLD,
        "threshold_operator": "<",
        "selection_report_path": str(SELECTION_REPORT),
        "selection_report_sha256": sha256(SELECTION_REPORT),
        "selection_report_rows": raw_selection_report_total_rows,
        "classification_rule": {
            "direct_added": "No matched raw row for the candidate topic has topic_distance < 0.10.",
            "indirect_added": "At least one matched raw row already satisfies topic_distance < 0.10; candidate emergence is therefore attributed to the changed clustering/screening context, assuming all non-distance preprocessing invariants are unchanged.",
        },
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    readme_path = ROOT / "README.md"
    marker = "## Distance-filter attribution of candidate turnover"
    text = readme_path.read_text(encoding="utf-8")
    if marker not in text:
        text += f"""
{marker}

Candidate-set turnover is decomposed using the canonical raw topic-selection
report and the strict threshold `topic_distance < {DISTANCE_THRESHOLD:.2f}`.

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
"""
        readme_path.write_text(text, encoding="utf-8")

    allrow = origin_summary[origin_summary["scope"] == "ALL"].iloc[0]
    print("FILTER_ATTRIBUTION_COMPARISON=OK")
    print(f"selection_report={SELECTION_REPORT}")
    print(f"selection_report_rows={raw_selection_report_total_rows}")
    print(f"candidate_union={len(detailed)}")
    print(f"candidate_topic_pairs_with_raw_match={int(detailed['has_raw_selection_match'].sum())}")
    print(f"added_candidates={len(added)}")
    print(f"direct_distance_filter_added={int(allrow.direct_distance_filter_added)}")
    print(f"indirect_clustering_added={int(allrow.indirect_clustering_added)}")
    print(f"unresolved_added={int(allrow.unresolved_added)}")
    print("additional_figures=2")


if __name__ == "__main__":
    main()
