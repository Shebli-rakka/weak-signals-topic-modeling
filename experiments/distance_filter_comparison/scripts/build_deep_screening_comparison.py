#!/usr/bin/env python3
from __future__ import annotations

import json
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

FILTERED = PROJECT / "results" / "final_540" / "weak_signal_screening"
NOFILTER = (
    PROJECT / "experiments" / "no_distance_filter" / "code"
    / "weak-signals-scientific-papers" / "results" / "final_540"
    / "weak_signal_screening"
)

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


def save(df: pd.DataFrame, name: str) -> None:
    df.to_csv(SUMMARY / name, index=False)


def savefig(fig, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(PNG / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def safe_pct(new: float, old: float) -> float:
    if pd.isna(old) or old == 0:
        return np.nan
    return 100.0 * (new - old) / old


def main() -> None:
    membership = read(FIGDATA / "screening_candidate_membership.csv")
    support = read(FIGDATA / "screening_support_setting_overlap.csv")
    paired = read(FIGDATA / "paired_run_comparison_540.csv")
    set_summary = read(SUMMARY / "screening_candidate_set_summary.csv")

    fc = read(FILTERED / "candidates.csv")
    nc = read(NOFILTER / "candidates.csv")
    fmv = read(FILTERED / "model_votes.csv")
    nmv = read(NOFILTER / "model_votes.csv")

    n_models_f = int(fmv["model_slug"].nunique())
    n_models_n = int(nmv["model_slug"].nunique())
    if n_models_f != n_models_n:
        raise ValueError(f"Model-count mismatch: {n_models_f} vs {n_models_n}")
    n_models = n_models_f

    # ------------------------------------------------------------------
    # 1. Candidate confidence profiles by membership status + condition
    # ------------------------------------------------------------------
    profile_rows = []
    profile_specs = [
        ("retained", "with_filter", "_filtered"),
        ("retained", "without_filter", "_no_filter"),
        ("added_without_filter", "without_filter", "_no_filter"),
        ("removed_without_filter", "with_filter", "_filtered"),
    ]
    for status, condition, suffix in profile_specs:
        base = membership[membership["status"] == status].copy()
        for scope in ["ALL"] + TOPIC_ORDER:
            g = base if scope == "ALL" else base[base["topic_slug"] == scope]
            if g.empty:
                continue
            toa = g[f"max_toa_votes{suffix}"].dropna()
            agr = g[f"max_agreement_ratio{suffix}"].dropna()
            sup = g[f"n_supporting_settings{suffix}"].dropna()
            first = g[f"max_toafirst_votes{suffix}"].dropna()
            late = g[f"max_toalate_votes{suffix}"].dropna()
            profile_rows.append({
                "scope": scope,
                "topic_label": "All datasets" if scope == "ALL" else TOPIC_LABELS[scope],
                "candidate_status": status,
                "condition": condition,
                "n_candidates": len(g),
                "n_models": n_models,
                "mean_max_toa_votes": toa.mean(),
                "median_max_toa_votes": toa.median(),
                "unanimous_toa_candidates": int((toa >= n_models).sum()),
                "unanimous_toa_share": float((toa >= n_models).mean()),
                "mean_max_agreement_ratio": agr.mean(),
                "median_max_agreement_ratio": agr.median(),
                "mean_supporting_settings": sup.mean(),
                "median_supporting_settings": sup.median(),
                "mean_max_toafirst_votes": first.mean(),
                "median_max_toafirst_votes": first.median(),
                "mean_max_toalate_votes": late.mean(),
                "median_max_toalate_votes": late.median(),
            })
    profile = pd.DataFrame(profile_rows)
    save(profile, "screening_candidate_status_profile.csv")

    # ------------------------------------------------------------------
    # 2. Retained-candidate change directions
    # ------------------------------------------------------------------
    retained = membership[membership["status"] == "retained"].copy()
    retained_rows = []
    change_metrics = [
        "max_toa_votes",
        "max_agreement_ratio",
        "n_supporting_settings",
        "max_toafirst_votes",
        "max_toalate_votes",
    ]
    for scope in ["ALL"] + TOPIC_ORDER:
        g = retained if scope == "ALL" else retained[retained["topic_slug"] == scope]
        if g.empty:
            continue
        row = {
            "scope": scope,
            "topic_label": "All datasets" if scope == "ALL" else TOPIC_LABELS[scope],
            "retained_candidates": len(g),
        }
        for metric in change_metrics:
            d = g[f"{metric}_delta"].dropna()
            row[f"{metric}_mean_delta"] = d.mean()
            row[f"{metric}_median_delta"] = d.median()
            row[f"{metric}_increased_share"] = float((d > 0).mean())
            row[f"{metric}_unchanged_share"] = float((d == 0).mean())
            row[f"{metric}_decreased_share"] = float((d < 0).mean())
        retained_rows.append(row)
    retained_change = pd.DataFrame(retained_rows)
    save(retained_change, "screening_retained_candidate_change_summary.csv")

    # ------------------------------------------------------------------
    # 3. TOAfirst / TOAlate dominant subtype profiles
    # ------------------------------------------------------------------
    subtype_rows = []
    for status, condition, suffix in profile_specs:
        base = membership[membership["status"] == status].copy()
        first_col = f"max_toafirst_votes{suffix}"
        late_col = f"max_toalate_votes{suffix}"
        valid = base[first_col].notna() & base[late_col].notna()
        base = base[valid].copy()
        base["dominant_toa_subtype"] = np.select(
            [base[first_col] > base[late_col], base[first_col] < base[late_col]],
            ["TOAfirst", "TOAlate"],
            default="tie",
        )
        for scope in ["ALL"] + TOPIC_ORDER:
            g = base if scope == "ALL" else base[base["topic_slug"] == scope]
            if g.empty:
                continue
            counts = g["dominant_toa_subtype"].value_counts()
            for subtype in ["TOAfirst", "TOAlate", "tie"]:
                n = int(counts.get(subtype, 0))
                subtype_rows.append({
                    "scope": scope,
                    "topic_label": "All datasets" if scope == "ALL" else TOPIC_LABELS[scope],
                    "candidate_status": status,
                    "condition": condition,
                    "dominant_toa_subtype": subtype,
                    "n_candidates": n,
                    "share_within_group": n / len(g),
                })
    subtype = pd.DataFrame(subtype_rows)
    save(subtype, "screening_candidate_subtype_summary.csv")

    # ------------------------------------------------------------------
    # 4. Temporal profile of candidate turnover
    # ------------------------------------------------------------------
    year_rows = []
    for status, condition, suffix in profile_specs:
        base = membership[membership["status"] == status].copy()
        year_col = f"year{suffix}"
        if year_col not in base:
            continue
        base = base[base[year_col].notna()].copy()
        base["year_value"] = pd.to_numeric(base[year_col], errors="coerce")
        base = base[base["year_value"].notna()]
        for (topic, year), g in base.groupby(["topic_slug", "year_value"]):
            year_rows.append({
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS.get(topic, topic),
                "year": int(year),
                "candidate_status": status,
                "condition": condition,
                "n_candidates": len(g),
            })
    save(pd.DataFrame(year_rows), "screening_candidate_year_counts.csv")

    # ------------------------------------------------------------------
    # 5. Vote-key overlap coverage.
    # Existing vote stability is conditional on matched keys, so report
    # how much of each side is actually represented in that intersection.
    # ------------------------------------------------------------------
    retained_ids = set(retained["candidate_id"])
    topic_by_candidate = dict(zip(retained["candidate_id"], retained["topic_slug"]))
    keycols = ["candidate_id", "setting_id", "model_slug"]

    fmv_r = fmv[fmv["candidate_id"].isin(retained_ids)].copy()
    nmv_r = nmv[nmv["candidate_id"].isin(retained_ids)].copy()
    fmv_r["topic_slug_cmp"] = fmv_r["candidate_id"].map(topic_by_candidate)
    nmv_r["topic_slug_cmp"] = nmv_r["candidate_id"].map(topic_by_candidate)

    coverage_rows = []
    for scope in ["ALL"] + TOPIC_ORDER:
        ff = fmv_r if scope == "ALL" else fmv_r[fmv_r["topic_slug_cmp"] == scope]
        nn = nmv_r if scope == "ALL" else nmv_r[nmv_r["topic_slug_cmp"] == scope]
        fk = set(map(tuple, ff[keycols].astype(str).to_numpy()))
        nk = set(map(tuple, nn[keycols].astype(str).to_numpy()))
        inter = fk & nk
        union = fk | nk
        coverage_rows.append({
            "scope": scope,
            "topic_label": "All datasets" if scope == "ALL" else TOPIC_LABELS[scope],
            "filtered_vote_keys": len(fk),
            "no_filter_vote_keys": len(nk),
            "matched_vote_keys": len(inter),
            "vote_key_union": len(union),
            "vote_key_jaccard": np.nan if not union else len(inter) / len(union),
            "matched_share_of_filtered_vote_keys": np.nan if not fk else len(inter) / len(fk),
            "matched_share_of_no_filter_vote_keys": np.nan if not nk else len(inter) / len(nk),
        })
    vote_coverage = pd.DataFrame(coverage_rows)
    save(vote_coverage, "screening_vote_overlap_coverage.csv")

    # ------------------------------------------------------------------
    # 6. Candidate turnover normalized by corpus expansion.
    # ------------------------------------------------------------------
    rate_rows = []
    for r in set_summary.itertuples(index=False):
        union = r.retained_candidates + r.added_without_filter + r.removed_without_filter
        sym = r.added_without_filter + r.removed_without_filter
        rate_rows.append({
            "scope": r.scope,
            "topic_label": r.topic_label,
            "filtered_articles": r.filtered_articles,
            "no_filter_articles": r.no_filter_articles,
            "article_count_delta": r.no_filter_articles - r.filtered_articles,
            "article_growth_pct": safe_pct(r.no_filter_articles, r.filtered_articles),
            "filtered_candidates": r.filtered_candidates,
            "no_filter_candidates": r.no_filter_candidates,
            "candidate_count_delta": r.no_filter_candidates - r.filtered_candidates,
            "candidate_count_change_pct": safe_pct(r.no_filter_candidates, r.filtered_candidates),
            "filtered_candidates_per_10k_articles": r.filtered_candidates_per_10k_articles,
            "no_filter_candidates_per_10k_articles": r.no_filter_candidates_per_10k_articles,
            "candidate_rate_change_pct": safe_pct(
                r.no_filter_candidates_per_10k_articles,
                r.filtered_candidates_per_10k_articles,
            ),
            "candidate_symmetric_difference": sym,
            "candidate_union": union,
            "turnover_share_of_union": np.nan if union == 0 else sym / union,
            "retention_rate_vs_filtered": r.retention_rate_vs_filtered,
            "jaccard_candidate_sets": r.jaccard_candidate_sets,
        })
    rate_turnover = pd.DataFrame(rate_rows)
    save(rate_turnover, "screening_rate_turnover_summary.csv")

    # ------------------------------------------------------------------
    # 7. Paired-run delta distributions rather than means only.
    # ------------------------------------------------------------------
    paired_metrics = [
        "silhouette_sampled_final_window",
        "final_noise_ratio",
        "global_topics_per_1k",
        "theta_integrat_p90",
        "toa_share",
        "integrated_outlier_rate",
        "seconds",
    ]
    delta_rows = []
    for topic in TOPIC_ORDER:
        g = paired[paired["topic_slug"] == topic]
        for metric in paired_metrics:
            col = f"{metric}_delta"
            if col not in g:
                continue
            d = g[col].dropna()
            if d.empty:
                continue
            delta_rows.append({
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS[topic],
                "metric": metric,
                "n_paired_runs": len(d),
                "mean_delta": d.mean(),
                "median_delta": d.median(),
                "mean_absolute_delta": d.abs().mean(),
                "q05_delta": d.quantile(0.05),
                "q25_delta": d.quantile(0.25),
                "q75_delta": d.quantile(0.75),
                "q95_delta": d.quantile(0.95),
                "no_filter_higher_share": float((d > 0).mean()),
                "equal_share": float((d == 0).mean()),
                "no_filter_lower_share": float((d < 0).mean()),
            })
    save(pd.DataFrame(delta_rows), "paired_run_delta_distribution.csv")

    # ------------------------------------------------------------------
    # 8. Extend compact key findings with the new high-value quantities.
    # ------------------------------------------------------------------
    key_path = SUMMARY / "comparison_key_findings.csv"
    key = read(key_path)
    extra = []

    for r in rate_turnover.itertuples(index=False):
        for metric in [
            "article_growth_pct",
            "candidate_count_change_pct",
            "candidate_rate_change_pct",
            "candidate_symmetric_difference",
            "turnover_share_of_union",
        ]:
            extra.append({"scope": r.scope, "metric": metric, "value": getattr(r, metric)})

    for r in vote_coverage.itertuples(index=False):
        for metric in [
            "vote_key_jaccard",
            "matched_share_of_filtered_vote_keys",
            "matched_share_of_no_filter_vote_keys",
        ]:
            extra.append({"scope": r.scope, "metric": metric, "value": getattr(r, metric)})

    for r in retained_change.itertuples(index=False):
        for metric in [
            "max_toa_votes_mean_delta",
            "max_agreement_ratio_mean_delta",
            "n_supporting_settings_mean_delta",
        ]:
            extra.append({"scope": r.scope, "metric": f"retained_{metric}", "value": getattr(r, metric)})

    extra_df = pd.DataFrame(extra)
    combined = pd.concat([key, extra_df], ignore_index=True)
    combined = combined.drop_duplicates(["scope", "metric"], keep="last")
    combined.to_csv(key_path, index=False)

    # ------------------------------------------------------------------
    # 9. Three additional high-value figures, same cividis topic palette.
    # ------------------------------------------------------------------

    # Figure 16: unanimous TOA share by candidate membership group.
    plot_profile = profile[profile["scope"].isin(TOPIC_ORDER)].copy()
    groups = [
        ("retained", "with_filter", "Retained / with filter", ""),
        ("retained", "without_filter", "Retained / without filter", "///"),
        ("added_without_filter", "without_filter", "Added without filter", ".."),
        ("removed_without_filter", "with_filter", "Removed without filter", "xx"),
    ]
    x = np.arange(len(TOPIC_ORDER))
    width = 0.19
    fig, ax = plt.subplots(figsize=(11.2, 5.8))
    for j, (status, cond, label, hatch) in enumerate(groups):
        offset = (j - 1.5) * width
        for i, topic in enumerate(TOPIC_ORDER):
            g = plot_profile[
                (plot_profile.scope == topic)
                & (plot_profile.candidate_status == status)
                & (plot_profile.condition == cond)
            ]
            if g.empty:
                continue
            value = 100 * g.iloc[0].unanimous_toa_share
            ax.bar(
                x[i] + offset, value, width,
                color=TOPIC_COLORS[topic],
                alpha=0.95 if j == 0 else 0.68,
                hatch=hatch, edgecolor="black", linewidth=0.6,
            )
    ax.set_xticks(x, [TOPIC_LABELS[t] for t in TOPIC_ORDER], rotation=12, ha="right")
    ax.set_ylabel(f"Candidates with unanimous TOA support ({n_models}/{n_models}) (%)")
    ax.legend(
        handles=[Patch(facecolor="white", edgecolor="black", hatch=h, label=l) for _, _, l, h in groups],
        frameon=False,
    )
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "16_screening_candidate_unanimity_by_status")

    # Figure 17: overlap coverage contextualizes conditional vote stability.
    cov = vote_coverage[vote_coverage.scope != "ALL"].set_index("scope").reindex(TOPIC_ORDER).reset_index()
    supmed = support.groupby("topic_slug", as_index=False)["support_setting_jaccard"].median()
    cov = cov.merge(supmed, left_on="scope", right_on="topic_slug", how="left")
    fig, ax = plt.subplots(figsize=(9.8, 5.5))
    width = 0.32
    for i, row in cov.iterrows():
        color = TOPIC_COLORS[row.scope]
        ax.bar(i - width/2, 100*row.support_setting_jaccard, width, color=color,
               edgecolor="black", linewidth=0.6)
        ax.bar(i + width/2, 100*row.vote_key_jaccard, width, color=color,
               alpha=0.60, hatch="///", edgecolor="black", linewidth=0.6)
    ax.set_xticks(range(len(cov)), [TOPIC_LABELS[t] for t in cov.scope], rotation=12, ha="right")
    ax.set_ylabel("Overlap Jaccard (%)")
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor="black", label="Supporting settings"),
        Patch(facecolor="white", edgecolor="black", hatch="///", label="Candidate-setting-model vote keys"),
    ], frameon=False)
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "17_screening_overlap_coverage_by_topic")

    # Figure 18: direction of agreement-ratio changes for retained candidates.
    rc = retained_change[retained_change.scope != "ALL"].set_index("scope").reindex(TOPIC_ORDER).reset_index()
    direction_cols = [
        ("max_agreement_ratio_increased_share", "Increased", ""),
        ("max_agreement_ratio_unchanged_share", "Unchanged", "///"),
        ("max_agreement_ratio_decreased_share", "Decreased", "xx"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 5.6))
    width = 0.25
    for j, (col, label, hatch) in enumerate(direction_cols):
        for i, row in rc.iterrows():
            ax.bar(
                i + (j-1)*width, 100*row[col], width,
                color=TOPIC_COLORS[row.scope],
                alpha=0.95 if j == 0 else 0.66,
                hatch=hatch, edgecolor="black", linewidth=0.6,
            )
    ax.set_xticks(range(len(rc)), [TOPIC_LABELS[t] for t in rc.scope], rotation=12, ha="right")
    ax.set_ylabel("Retained candidates (%)")
    ax.legend(handles=[
        Patch(facecolor="white", edgecolor="black", hatch=h, label=l)
        for _, l, h in direction_cols
    ], frameon=False)
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "18_screening_retained_agreement_change_direction")

    # ------------------------------------------------------------------
    # Manifest extension + README note.
    # ------------------------------------------------------------------
    manifest_path = MANIFESTS / "comparison_provenance.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["deep_screening_extension"] = {
        "enabled": True,
        "n_embedding_models": n_models,
        "candidate_status_profiles": True,
        "retained_candidate_change_directions": True,
        "vote_overlap_coverage": True,
        "candidate_subtype_profiles": True,
        "candidate_year_counts": True,
        "paired_delta_distributions": True,
        "candidate_rate_turnover_normalization": True,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    readme_path = ROOT / "README.md"
    marker = "## Deep screening comparison"
    text = readme_path.read_text(encoding="utf-8")
    if marker not in text:
        text += f"""
{marker}

The screening comparison distinguishes candidate-set turnover from aggregate
count changes. It reports retained, added and removed candidates; candidate
rates normalized by corpus size; confidence profiles; TOAfirst/TOAlate
profiles; changes among retained candidates; and overlap coverage for
candidate-setting-model vote keys.

Vote stability is explicitly reported conditional on overlapping vote keys,
together with overlap coverage, because high agreement on the intersection
must not be interpreted as stability of the full support set.

The experiment uses {n_models} embedding models. Candidate unanimity therefore
corresponds to {n_models}/{n_models} TOA votes.
"""
        readme_path.write_text(text, encoding="utf-8")

    print("DEEP_SCREENING_COMPARISON=OK")
    print(f"n_models={n_models}")
    print(f"candidate_profiles_rows={len(profile)}")
    print(f"retained_change_rows={len(retained_change)}")
    print(f"vote_coverage_rows={len(vote_coverage)}")
    print("additional_figures=3")


if __name__ == "__main__":
    main()
