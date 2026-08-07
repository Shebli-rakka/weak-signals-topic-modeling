#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

PROJECT = Path.cwd().resolve()
OUT = PROJECT / "experiments" / "distance_filter_comparison"
FILTERED = PROJECT / "results" / "final_540"
NOFILTER = (
    PROJECT
    / "experiments"
    / "no_distance_filter"
    / "code"
    / "weak-signals-scientific-papers"
    / "results"
    / "final_540"
)

SUMMARY = OUT / "summaries"
FIGDATA = OUT / "figure_data"
PNG = OUT / "figures" / "png"
PDF = OUT / "figures" / "pdf"
MANIFESTS = OUT / "manifests"
for d in (SUMMARY, FIGDATA, PNG, PDF, MANIFESTS):
    d.mkdir(parents=True, exist_ok=True)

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
PAIR_KEY = [
    "topic_slug",
    "model_slug",
    "umap_dim",
    "alignment_threshold",
    "hdbscan_min_cluster_size",
    "hdbscan_min_samples",
]
RUN_METRICS = [
    "n_articles",
    "n_final_clusters",
    "n_final_outliers",
    "final_noise_ratio",
    "n_global_topics",
    "theta_integrat_p90",
    "n_TOAfirst",
    "n_TOAlate",
    "n_TODlate",
    "n_Tfirst",
    "n_Tlate",
    "n_Orecent",
    "n_Oold",
    "n_outlier_phase_documents",
    "n_integrated_outliers",
    "silhouette_sampled_final_window",
    "seconds",
]
TAXONOMY = [
    "TOAfirst", "TOAlate", "TODlate", "Tfirst", "Tlate", "Orecent", "Oold"
]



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


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def req(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(req(path))


def save_csv(df: pd.DataFrame, name: str, where: Path = SUMMARY) -> Path:
    path = where / name
    df.to_csv(path, index=False)
    return path


def savefig(fig, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(PNG / f"{stem}.png", dpi=220, bbox_inches="tight")
    fig.savefig(PDF / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def condition_legend():
    return [
        Patch(facecolor="white", edgecolor="black", label="With distance filter"),
        Patch(facecolor="white", edgecolor="black", hatch="///", label="Without distance filter"),
    ]


def paired_topic_bars(df: pd.DataFrame, filtered_col: str, nofilter_col: str, ylabel: str, stem: str) -> None:
    df = df.set_index("topic_slug").reindex(TOPIC_ORDER).reset_index()
    x = np.arange(len(df))
    width = 0.34
    fig, ax = plt.subplots(figsize=(9.2, 5.4))
    for i, row in df.iterrows():
        color = TOPIC_COLORS[row.topic_slug]
        ax.bar(x[i] - width / 2, row[filtered_col], width, color=color, alpha=0.95, edgecolor="black", linewidth=0.6)
        ax.bar(x[i] + width / 2, row[nofilter_col], width, color=color, alpha=0.55, edgecolor="black", linewidth=0.6, hatch="///")
    ax.set_xticks(x, [TOPIC_LABELS[t] for t in df.topic_slug], rotation=12, ha="right")
    ax.set_ylabel(ylabel)
    ax.legend(handles=condition_legend(), frameon=False)
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, stem)


def main() -> None:
    # ---------- Sources and run-level pairing ----------
    fsrc = read_csv(FILTERED / "source_data" / "topic_modeling_configurations_540.csv")
    nsrc = read_csv(NOFILTER / "source_data" / "topic_modeling_configurations_540.csv")
    if len(fsrc) != 540 or len(nsrc) != 540:
        raise ValueError(f"Expected 540+540 source rows, got {len(fsrc)} and {len(nsrc)}")
    for name, frame in [("filtered", fsrc), ("no_filter", nsrc)]:
        if frame.duplicated(PAIR_KEY).any():
            raise ValueError(f"Duplicate scientific settings in {name}")
    keys_f = set(map(tuple, fsrc[PAIR_KEY].to_numpy()))
    keys_n = set(map(tuple, nsrc[PAIR_KEY].to_numpy()))
    if keys_f != keys_n:
        raise ValueError("The two 540 grids do not contain the same scientific settings")

    cols = PAIR_KEY + [c for c in RUN_METRICS if c in fsrc.columns and c in nsrc.columns]
    paired = fsrc[cols].merge(nsrc[cols], on=PAIR_KEY, how="inner", suffixes=("_filtered", "_no_filter"), validate="one_to_one")
    if len(paired) != 540:
        raise ValueError(f"Expected 540 paired runs, found {len(paired)}")

    for metric in RUN_METRICS:
        a, b = f"{metric}_filtered", f"{metric}_no_filter"
        if a in paired and b in paired:
            paired[f"{metric}_delta"] = paired[b] - paired[a]
            denom = paired[a].replace(0, np.nan)
            paired[f"{metric}_pct_change_vs_filtered"] = 100.0 * paired[f"{metric}_delta"] / denom

    for case in TAXONOMY:
        for suffix in ("filtered", "no_filter"):
            count = f"n_{case}_{suffix}"
            nart = f"n_articles_{suffix}"
            if count in paired and nart in paired:
                paired[f"share_{case}_{suffix}"] = paired[count] / paired[nart]
        af, an = f"share_{case}_filtered", f"share_{case}_no_filter"
        if af in paired and an in paired:
            paired[f"share_{case}_delta"] = paired[an] - paired[af]

    paired["toa_share_filtered"] = (paired["n_TOAfirst_filtered"] + paired["n_TOAlate_filtered"]) / paired["n_articles_filtered"]
    paired["toa_share_no_filter"] = (paired["n_TOAfirst_no_filter"] + paired["n_TOAlate_no_filter"]) / paired["n_articles_no_filter"]
    paired["toa_share_delta"] = paired["toa_share_no_filter"] - paired["toa_share_filtered"]
    paired["global_topics_per_1k_filtered"] = 1000 * paired["n_global_topics_filtered"] / paired["n_articles_filtered"]
    paired["global_topics_per_1k_no_filter"] = 1000 * paired["n_global_topics_no_filter"] / paired["n_articles_no_filter"]
    paired["global_topics_per_1k_delta"] = paired["global_topics_per_1k_no_filter"] - paired["global_topics_per_1k_filtered"]
    paired["integrated_outlier_rate_filtered"] = paired["n_integrated_outliers_filtered"] / paired["n_outlier_phase_documents_filtered"].replace(0, np.nan)
    paired["integrated_outlier_rate_no_filter"] = paired["n_integrated_outliers_no_filter"] / paired["n_outlier_phase_documents_no_filter"].replace(0, np.nan)
    paired["integrated_outlier_rate_delta"] = paired["integrated_outlier_rate_no_filter"] - paired["integrated_outlier_rate_filtered"]
    save_csv(paired, "paired_run_comparison_540.csv", FIGDATA)

    # ---------- Dataset summary ----------
    metrics_for_summary = [
        "n_articles", "n_final_clusters", "final_noise_ratio", "n_global_topics",
        "theta_integrat_p90", "silhouette_sampled_final_window", "seconds",
        "toa_share", "global_topics_per_1k", "integrated_outlier_rate",
    ]
    rows = []
    for topic, g in paired.groupby("topic_slug", sort=False):
        for metric in metrics_for_summary:
            fc, nc = f"{metric}_filtered", f"{metric}_no_filter"
            if fc not in g or nc not in g:
                continue
            fvals, nvals = g[fc], g[nc]
            fmean, nmean = fvals.mean(), nvals.mean()
            rows.append({
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS.get(topic, topic),
                "metric": metric,
                "filtered_mean": fmean,
                "no_filter_mean": nmean,
                "mean_delta": nmean - fmean,
                "mean_pct_change_vs_filtered": np.nan if fmean == 0 else 100 * (nmean - fmean) / fmean,
                "filtered_median": fvals.median(),
                "no_filter_median": nvals.median(),
                "median_delta": nvals.median() - fvals.median(),
                "paired_no_filter_higher_share": (nvals.to_numpy() > fvals.to_numpy()).mean(),
                "n_paired_runs": len(g),
            })
    dataset_metric_summary = pd.DataFrame(rows)
    save_csv(dataset_metric_summary, "dataset_metric_summary.csv")

    model_rows = []
    for (topic, model), g in paired.groupby(["topic_slug", "model_slug"]):
        for metric in ["silhouette_sampled_final_window", "final_noise_ratio", "theta_integrat_p90", "toa_share", "global_topics_per_1k"]:
            fc, nc = f"{metric}_filtered", f"{metric}_no_filter"
            if fc in g and nc in g:
                model_rows.append({
                    "topic_slug": topic, "topic_label": TOPIC_LABELS.get(topic, topic), "model_slug": model,
                    "metric": metric, "filtered_mean": g[fc].mean(), "no_filter_mean": g[nc].mean(),
                    "delta": g[nc].mean() - g[fc].mean(), "n_settings": len(g),
                })
    save_csv(pd.DataFrame(model_rows), "model_metric_summary.csv")

    umap_rows = []
    for (topic, dim), g in paired.groupby(["topic_slug", "umap_dim"]):
        for metric in ["silhouette_sampled_final_window", "final_noise_ratio", "theta_integrat_p90", "toa_share", "global_topics_per_1k"]:
            fc, nc = f"{metric}_filtered", f"{metric}_no_filter"
            if fc in g and nc in g:
                umap_rows.append({
                    "topic_slug": topic, "topic_label": TOPIC_LABELS.get(topic, topic), "umap_dim": dim,
                    "metric": metric, "filtered_mean": g[fc].mean(), "no_filter_mean": g[nc].mean(),
                    "delta": g[nc].mean() - g[fc].mean(), "n_settings": len(g),
                })
    save_csv(pd.DataFrame(umap_rows), "umap_metric_summary.csv")

    taxonomy_rows = []
    for topic, g in paired.groupby("topic_slug"):
        for case in TAXONOMY:
            taxonomy_rows.append({
                "topic_slug": topic,
                "topic_label": TOPIC_LABELS.get(topic, topic),
                "taxonomy_case": case,
                "filtered_mean_share": g[f"share_{case}_filtered"].mean(),
                "no_filter_mean_share": g[f"share_{case}_no_filter"].mean(),
                "share_delta": g[f"share_{case}_no_filter"].mean() - g[f"share_{case}_filtered"].mean(),
                "filtered_mean_count": g[f"n_{case}_filtered"].mean(),
                "no_filter_mean_count": g[f"n_{case}_no_filter"].mean(),
            })
    taxonomy_summary = pd.DataFrame(taxonomy_rows)
    save_csv(taxonomy_summary, "taxonomy_case_comparison.csv")

    # ---------- Integration-delay and agreement summaries ----------
    fint = read_csv(FILTERED / "figure_data" / "integration_delay" / "integration_delay_dataset_summary.csv")
    nint = read_csv(NOFILTER / "figure_data" / "integration_delay" / "integration_delay_dataset_summary.csv")
    int_key = ["dataset_scope", "topic_slug"]
    int_cmp = fint.merge(nint, on=int_key, how="inner", suffixes=("_filtered", "_no_filter"), validate="one_to_one")
    for metric in ["pooled_delay_mean", "pooled_delay_p50", "pooled_delay_p75", "pooled_delay_p90", "pooled_delay_p95", "pooled_delay_max", "run_delay_p90_median", "median_integrated_outliers_per_run"]:
        a, b = f"{metric}_filtered", f"{metric}_no_filter"
        if a in int_cmp and b in int_cmp:
            int_cmp[f"{metric}_delta"] = int_cmp[b] - int_cmp[a]
    save_csv(int_cmp, "integration_delay_comparison.csv")

    fia = read_csv(FILTERED / "figure_data" / "inter_model_agreement" / "inter_model_agreement_dataset_summary.csv")
    nia = read_csv(NOFILTER / "figure_data" / "inter_model_agreement" / "inter_model_agreement_dataset_summary.csv")
    ia_cmp = fia.merge(nia, on="topic_slug", how="inner", suffixes=("_filtered", "_no_filter"), validate="one_to_one")
    for metric in ["mean_fleiss_kappa_TOA", "mean_majority_agreement_TOA", "mean_fleiss_kappa_delay", "mean_majority_agreement_delay"]:
        a, b = f"{metric}_filtered", f"{metric}_no_filter"
        if a in ia_cmp and b in ia_cmp:
            ia_cmp[f"{metric}_delta"] = ia_cmp[b] - ia_cmp[a]
    save_csv(ia_cmp, "inter_model_agreement_comparison.csv")

    # ---------- Weak-signal screening set comparison ----------
    fs = FILTERED / "weak_signal_screening"
    ns = NOFILTER / "weak_signal_screening"
    fc = read_csv(fs / "candidates.csv")
    nc = read_csv(ns / "candidates.csv")
    if fc.candidate_id.duplicated().any() or nc.candidate_id.duplicated().any():
        raise ValueError("candidate_id must be unique in candidates.csv")
    f_ids, n_ids = set(fc.candidate_id), set(nc.candidate_id)
    retained, added, removed = f_ids & n_ids, n_ids - f_ids, f_ids - n_ids

    fm = fc.add_suffix("_filtered").rename(columns={"candidate_id_filtered": "candidate_id"})
    nm = nc.add_suffix("_no_filter").rename(columns={"candidate_id_no_filter": "candidate_id"})
    membership = pd.DataFrame({"candidate_id": sorted(f_ids | n_ids)})
    membership = membership.merge(fm, on="candidate_id", how="left").merge(nm, on="candidate_id", how="left")
    membership["status"] = np.select(
        [membership.candidate_id.isin(retained), membership.candidate_id.isin(added), membership.candidate_id.isin(removed)],
        ["retained", "added_without_filter", "removed_without_filter"],
        default="unknown",
    )
    membership["topic_slug"] = membership["topic_slug_filtered"].fillna(membership["topic_slug_no_filter"])
    membership["topic_label"] = membership["topic_slug"].map(TOPIC_LABELS)
    for metric in ["max_toa_votes", "max_toafirst_votes", "max_toalate_votes", "max_agreement_ratio", "n_supporting_settings"]:
        a, b = f"{metric}_filtered", f"{metric}_no_filter"
        if a in membership and b in membership:
            membership[f"{metric}_delta"] = membership[b] - membership[a]
    save_csv(membership, "screening_candidate_membership.csv", FIGDATA)
    save_csv(membership[membership.status == "added_without_filter"], "screening_added_candidates.csv")
    save_csv(membership[membership.status == "removed_without_filter"], "screening_removed_candidates.csv")
    save_csv(membership[membership.status == "retained"], "screening_retained_candidates.csv")

    # Candidate set rates, overall and by topic.
    set_rows = []
    scopes = [("ALL", fc, nc)] + [(t, fc[fc.topic_slug == t], nc[nc.topic_slug == t]) for t in TOPIC_ORDER]
    # Dataset article counts for candidate-rate normalization.
    articles = paired.groupby("topic_slug")[["n_articles_filtered", "n_articles_no_filter"]].first()
    for scope, fdf, ndf in scopes:
        fi, ni = set(fdf.candidate_id), set(ndf.candidate_id)
        inter, aonly, ronly = fi & ni, ni - fi, fi - ni
        fcount, ncount = len(fi), len(ni)
        if scope == "ALL":
            f_articles = articles.n_articles_filtered.sum()
            n_articles = articles.n_articles_no_filter.sum()
            label = "All datasets"
        else:
            f_articles = articles.loc[scope, "n_articles_filtered"]
            n_articles = articles.loc[scope, "n_articles_no_filter"]
            label = TOPIC_LABELS[scope]
        union = len(fi | ni)
        set_rows.append({
            "scope": scope,
            "topic_label": label,
            "filtered_candidates": fcount,
            "no_filter_candidates": ncount,
            "retained_candidates": len(inter),
            "added_without_filter": len(aonly),
            "removed_without_filter": len(ronly),
            "net_candidate_delta": ncount - fcount,
            "net_percent_change_vs_filtered": np.nan if fcount == 0 else 100 * (ncount - fcount) / fcount,
            "retention_rate_vs_filtered": np.nan if fcount == 0 else len(inter) / fcount,
            "gross_added_rate_vs_filtered": np.nan if fcount == 0 else len(aonly) / fcount,
            "novelty_share_of_no_filter": np.nan if ncount == 0 else len(aonly) / ncount,
            "removed_rate_vs_filtered": np.nan if fcount == 0 else len(ronly) / fcount,
            "jaccard_candidate_sets": np.nan if union == 0 else len(inter) / union,
            "filtered_articles": f_articles,
            "no_filter_articles": n_articles,
            "filtered_candidates_per_10k_articles": 10000 * fcount / f_articles,
            "no_filter_candidates_per_10k_articles": 10000 * ncount / n_articles,
        })
    screening_set_summary = pd.DataFrame(set_rows)
    save_csv(screening_set_summary, "screening_candidate_set_summary.csv")

    # Supporting settings overlap for retained candidates.
    fsp = read_csv(fs / "supporting_configurations.csv")
    nsp = read_csv(ns / "supporting_configurations.csv")
    support_rows = []
    for cid in sorted(retained):
        fa = set(fsp.loc[fsp.candidate_id == cid, "setting_id"].astype(str))
        na = set(nsp.loc[nsp.candidate_id == cid, "setting_id"].astype(str))
        topic = fc.loc[fc.candidate_id == cid, "topic_slug"].iloc[0]
        union = fa | na
        support_rows.append({
            "candidate_id": cid,
            "topic_slug": topic,
            "filtered_supporting_settings": len(fa),
            "no_filter_supporting_settings": len(na),
            "retained_supporting_settings": len(fa & na),
            "added_supporting_settings": len(na - fa),
            "lost_supporting_settings": len(fa - na),
            "support_setting_jaccard": np.nan if not union else len(fa & na) / len(union),
        })
    support_overlap = pd.DataFrame(support_rows)
    save_csv(support_overlap, "screening_support_setting_overlap.csv", FIGDATA)
    if not support_overlap.empty:
        ss = support_overlap.groupby("topic_slug", as_index=False).agg(
            retained_candidates=("candidate_id", "size"),
            median_filtered_support=("filtered_supporting_settings", "median"),
            median_no_filter_support=("no_filter_supporting_settings", "median"),
            median_support_jaccard=("support_setting_jaccard", "median"),
            mean_support_jaccard=("support_setting_jaccard", "mean"),
        )
        ss["topic_label"] = ss.topic_slug.map(TOPIC_LABELS)
        save_csv(ss, "screening_support_stability_summary.csv")

    # Matched model-vote stability.
    fmv = read_csv(fs / "model_votes.csv")
    nmv = read_csv(ns / "model_votes.csv")
    vote_key = ["candidate_id", "setting_id", "model_slug"]
    common_votes = fmv[fmv.candidate_id.isin(retained)].merge(
        nmv[nmv.candidate_id.isin(retained)], on=vote_key, how="inner", suffixes=("_filtered", "_no_filter")
    )
    if not common_votes.empty:
        common_votes["same_toa_vote"] = common_votes.is_toa_vote_filtered.astype(str) == common_votes.is_toa_vote_no_filter.astype(str)
        common_votes["same_taxonomy_case"] = common_votes.taxonomy_case_filtered.astype(str) == common_votes.taxonomy_case_no_filter.astype(str)
        common_votes["topic_slug"] = common_votes["topic_slug_filtered"]
        vote_summary = common_votes.groupby("topic_slug", as_index=False).agg(
            matched_candidate_setting_model_votes=("candidate_id", "size"),
            toa_vote_stability=("same_toa_vote", "mean"),
            taxonomy_case_stability=("same_taxonomy_case", "mean"),
        )
        vote_summary["topic_label"] = vote_summary.topic_slug.map(TOPIC_LABELS)
        save_csv(vote_summary, "screening_vote_stability_summary.csv")

    # Vote-threshold robustness based on candidate maxima.
    threshold_rows = []
    for source, frame in [("with_filter", fc), ("without_filter", nc)]:
        for topic in ["ALL"] + TOPIC_ORDER:
            g = frame if topic == "ALL" else frame[frame.topic_slug == topic]
            for threshold in range(8, 10):
                threshold_rows.append({
                    "condition": source,
                    "topic_slug": topic,
                    "topic_label": "All datasets" if topic == "ALL" else TOPIC_LABELS[topic],
                    "min_max_toa_votes": threshold,
                    "n_candidates": int((g.max_toa_votes >= threshold).sum()),
                })
    vote_threshold = pd.DataFrame(threshold_rows)
    save_csv(vote_threshold, "screening_vote_threshold_counts.csv")

    # ---------- Key findings compact table ----------
    key_rows = []
    all_screen = screening_set_summary[screening_set_summary.scope == "ALL"].iloc[0]
    for k in [
        "filtered_candidates", "no_filter_candidates", "retained_candidates", "added_without_filter",
        "removed_without_filter", "net_candidate_delta", "net_percent_change_vs_filtered",
        "retention_rate_vs_filtered", "gross_added_rate_vs_filtered", "novelty_share_of_no_filter",
        "removed_rate_vs_filtered", "jaccard_candidate_sets",
        "filtered_candidates_per_10k_articles", "no_filter_candidates_per_10k_articles",
    ]:
        key_rows.append({"scope": "ALL", "metric": k, "value": all_screen[k]})
    for topic in TOPIC_ORDER:
        for metric in ["n_articles", "silhouette_sampled_final_window", "final_noise_ratio", "n_global_topics", "theta_integrat_p90", "toa_share"]:
            sub = dataset_metric_summary[(dataset_metric_summary.topic_slug == topic) & (dataset_metric_summary.metric == metric)]
            if not sub.empty:
                r = sub.iloc[0]
                key_rows.extend([
                    {"scope": topic, "metric": f"{metric}_filtered_mean", "value": r.filtered_mean},
                    {"scope": topic, "metric": f"{metric}_no_filter_mean", "value": r.no_filter_mean},
                    {"scope": topic, "metric": f"{metric}_delta", "value": r.mean_delta},
                ])
    save_csv(pd.DataFrame(key_rows), "comparison_key_findings.csv")

    # ---------- Figures ----------
    # Dataset article counts from paired run source.
    article_fig = articles.reset_index()
    paired_topic_bars(article_fig, "n_articles_filtered", "n_articles_no_filter", "Articles", "01_article_counts_by_topic")

    def topic_metric_frame(metric: str) -> pd.DataFrame:
        x = dataset_metric_summary[dataset_metric_summary.metric == metric][["topic_slug", "filtered_mean", "no_filter_mean"]].copy()
        return x.rename(columns={"filtered_mean": "filtered", "no_filter_mean": "no_filter"})

    paired_topic_bars(topic_metric_frame("silhouette_sampled_final_window"), "filtered", "no_filter", "Mean final-window silhouette", "02_silhouette_by_topic")
    paired_topic_bars(topic_metric_frame("final_noise_ratio"), "filtered", "no_filter", "Mean final noise ratio", "03_noise_ratio_by_topic")
    paired_topic_bars(topic_metric_frame("global_topics_per_1k"), "filtered", "no_filter", "Mean global topics per 1,000 articles", "04_global_topics_per_1k_by_topic")

    allint = int_cmp[int_cmp.dataset_scope == "all_540_configs"].copy()
    if not allint.empty:
        f = allint[["topic_slug", "pooled_delay_p90_filtered", "pooled_delay_p90_no_filter"]].rename(columns={"pooled_delay_p90_filtered": "filtered", "pooled_delay_p90_no_filter": "no_filter"})
        paired_topic_bars(f, "filtered", "no_filter", "P90 integration delay (years)", "05_integration_delay_p90_by_topic")

    if not ia_cmp.empty:
        f = ia_cmp[["topic_slug", "mean_majority_agreement_TOA_filtered", "mean_majority_agreement_TOA_no_filter"]].rename(columns={"mean_majority_agreement_TOA_filtered": "filtered", "mean_majority_agreement_TOA_no_filter": "no_filter"})
        paired_topic_bars(f, "filtered", "no_filter", "Mean majority agreement (TOA)", "06_majority_agreement_toa_by_topic")
        f = ia_cmp[["topic_slug", "mean_fleiss_kappa_TOA_filtered", "mean_fleiss_kappa_TOA_no_filter"]].rename(columns={"mean_fleiss_kappa_TOA_filtered": "filtered", "mean_fleiss_kappa_TOA_no_filter": "no_filter"})
        paired_topic_bars(f, "filtered", "no_filter", "Mean Fleiss' kappa (TOA)", "07_fleiss_kappa_toa_by_topic")

    for idx, topic in enumerate(TOPIC_ORDER, start=8):
        g = taxonomy_summary[taxonomy_summary.topic_slug == topic].set_index("taxonomy_case").reindex(TAXONOMY).reset_index()
        x = np.arange(len(g)); width = 0.34; color = TOPIC_COLORS[topic]
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.bar(x - width/2, 100*g.filtered_mean_share, width, color=color, edgecolor="black", linewidth=0.6, label="With distance filter")
        ax.bar(x + width/2, 100*g.no_filter_mean_share, width, color=color, alpha=0.55, hatch="///", edgecolor="black", linewidth=0.6, label="Without distance filter")
        ax.set_xticks(x, g.taxonomy_case)
        ax.set_ylabel("Mean share of articles (%)")
        ax.set_title(TOPIC_LABELS[topic])
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        add_bar_value_labels(ax)
        savefig(fig, f"{idx:02d}_taxonomy_shares_{topic}")

    # Screening candidate counts.
    topic_screen = screening_set_summary[screening_set_summary.scope != "ALL"].rename(columns={"scope": "topic_slug"})
    paired_topic_bars(topic_screen, "filtered_candidates", "no_filter_candidates", "Weak-signal candidates", "11_screening_candidate_counts_by_topic")

    # Retained / added / removed bars using topic colors and hatch patterns.
    x = np.arange(len(TOPIC_ORDER)); width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5.6))
    hatches = ["", "///", "xx"]
    cols = ["retained_candidates", "added_without_filter", "removed_without_filter"]
    labels = ["Retained", "Added without filter", "Removed without filter"]
    for j, (col, hatch, lab) in enumerate(zip(cols, hatches, labels)):
        for i, topic in enumerate(TOPIC_ORDER):
            row = topic_screen[topic_screen.topic_slug == topic].iloc[0]
            ax.bar(x[i] + (j-1)*width, row[col], width, color=TOPIC_COLORS[topic], alpha=0.95 if j == 0 else 0.62, hatch=hatch, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x, [TOPIC_LABELS[t] for t in TOPIC_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Candidates")
    ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch=h, label=l) for h, l in zip(hatches, labels)], frameon=False)
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "12_screening_candidate_overlap_by_topic")

    # Candidate set rates.
    fig, ax = plt.subplots(figsize=(10, 5.6))
    rate_cols = ["retention_rate_vs_filtered", "novelty_share_of_no_filter", "removed_rate_vs_filtered"]
    rate_labels = ["Retention / filtered", "Added share / no-filter", "Removed / filtered"]
    hatches = ["", "///", "xx"]
    for j, (col, hatch, lab) in enumerate(zip(rate_cols, hatches, rate_labels)):
        for i, topic in enumerate(TOPIC_ORDER):
            row = topic_screen[topic_screen.topic_slug == topic].iloc[0]
            ax.bar(x[i] + (j-1)*width, 100*row[col], width, color=TOPIC_COLORS[topic], alpha=0.95 if j == 0 else 0.62, hatch=hatch, edgecolor="black", linewidth=0.6)
    ax.set_xticks(x, [TOPIC_LABELS[t] for t in TOPIC_ORDER], rotation=12, ha="right")
    ax.set_ylabel("Candidate-set rate (%)")
    ax.legend(handles=[Patch(facecolor="white", edgecolor="black", hatch=h, label=l) for h, l in zip(hatches, rate_labels)], frameon=False)
    ax.grid(axis="y", alpha=0.2)
    add_bar_value_labels(ax)
    savefig(fig, "13_screening_candidate_set_rates_by_topic")

    # Retained candidate agreement ratio, paired medians by topic.
    retained_df = membership[membership.status == "retained"].copy()
    if not retained_df.empty:
        rows = []
        for topic, g in retained_df.groupby("topic_slug"):
            rows.append({
                "topic_slug": topic,
                "filtered": g.max_agreement_ratio_filtered.median(),
                "no_filter": g.max_agreement_ratio_no_filter.median(),
            })
        paired_topic_bars(pd.DataFrame(rows), "filtered", "no_filter", "Median max agreement ratio (retained candidates)", "14_screening_retained_candidate_agreement")

    # Support-setting Jaccard.
    if not support_overlap.empty:
        tmp = support_overlap.groupby("topic_slug", as_index=False).support_setting_jaccard.median()
        fig, ax = plt.subplots(figsize=(8.8, 5.2))
        tmp = tmp.set_index("topic_slug").reindex(TOPIC_ORDER).reset_index()
        ax.bar([TOPIC_LABELS[t] for t in tmp.topic_slug], 100*tmp.support_setting_jaccard, color=[TOPIC_COLORS[t] for t in tmp.topic_slug], edgecolor="black", linewidth=0.6)
        ax.set_ylabel("Median supporting-setting Jaccard (%)")
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", alpha=0.2)
        add_bar_value_labels(ax)
        savefig(fig, "15_screening_support_setting_stability")

    # ---------- Manifest and README ----------
    source_files = {
        "filtered_source": FILTERED / "source_data" / "topic_modeling_configurations_540.csv",
        "no_filter_source": NOFILTER / "source_data" / "topic_modeling_configurations_540.csv",
        "filtered_candidates": fs / "candidates.csv",
        "no_filter_candidates": ns / "candidates.csv",
        "filtered_support": fs / "supporting_configurations.csv",
        "no_filter_support": ns / "supporting_configurations.csv",
        "filtered_model_votes": fs / "model_votes.csv",
        "no_filter_model_votes": ns / "model_votes.csv",
    }
    manifest = {
        "comparison_schema_version": 1,
        "paired_runs": len(paired),
        "topic_order": TOPIC_ORDER,
        "palette": "cividis",
        "topic_color_positions": {TOPIC_ORDER[0]: 0.18, TOPIC_ORDER[1]: 0.55, TOPIC_ORDER[2]: 0.82},
        "inputs": {k: {"path": str(v.relative_to(PROJECT)), "sha256": sha256(v)} for k, v in source_files.items()},
    }
    (MANIFESTS / "comparison_provenance.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    readme = f"""# Distance-filter comparison\n\nThis directory compares the canonical experiment **with** the strict topic-distance filter against the isolated complementary experiment **without** the distance filter.\n\n## Inputs\n\n- With filter: `results/final_540/`\n- Without filter: `experiments/no_distance_filter/code/weak-signals-scientific-papers/results/final_540/`\n\nBoth inputs contain 540 validated configurations over the same scientific grid (3 datasets, 9 embedding models, 5 UMAP dimensions, 2 alignment thresholds, HDBSCAN only, two min-cluster-size/min-samples settings).\n\n## Comparison outputs\n\n- `summaries/`: compact CSV tables intended for reporting and interpretation.\n- `figure_data/`: row-level and candidate-level comparison data.\n- `figures/png/` and `figures/pdf/`: matched figures.\n- `manifests/`: SHA-256 provenance of comparison inputs.\n- `scripts/`: reproducible builder and validator.\n\n## Weak-signal screening comparison\n\nThe screening comparison is set-based, not only count-based. It reports retained, newly added, and removed candidates when the distance filter is removed; retention, novelty, removal, and Jaccard rates; candidate rates normalized by corpus size; support-setting overlap; retained-candidate agreement changes; and model-vote stability. This distinction matters because a larger input corpus does not imply a monotonic increase in the final screened candidate set.\n\n## Colors\n\nDataset colors reproduce the existing final figures: the `cividis` colormap at positions 0.18 (Drug Discovery), 0.55 (GNN), and 0.82 (Neural Networks). Filter condition is shown using fill/hatching rather than changing dataset colors.\n"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    print("STATUS: SUCCESS")
    print(f"Paired runs: {len(paired)}")
    print(f"Filtered candidates: {len(fc)}")
    print(f"No-filter candidates: {len(nc)}")
    print(f"Retained: {len(retained)} | Added: {len(added)} | Removed: {len(removed)}")
    print(f"Summary CSVs: {len(list(SUMMARY.glob('*.csv')))}")
    print(f"Figure-data CSVs: {len(list(FIGDATA.glob('*.csv')))}")
    print(f"PNG figures: {len(list(PNG.glob('*.png')))}")
    print(f"PDF figures: {len(list(PDF.glob('*.pdf')))}")


if __name__ == "__main__":
    main()
