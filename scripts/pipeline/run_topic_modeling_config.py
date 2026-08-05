#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import hdbscan
import numpy as np
import pandas as pd
import umap
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.lib.common import PROJECT_DIR, ensure_dir, first_existing, write_json


DATE_CANDIDATES = ["date", "publication_date", "published_date", "publication_year_date"]
YEAR_CANDIDATES = ["year", "publication_year", "pub_year"]
DEFAULT_START_YEAR = 1980
DEFAULT_END_YEAR = 2025
OFFICIAL_TAXONOMY_CASES = ["TOAfirst", "TOAlate", "TODlate", "Tfirst", "Tlate", "Orecent", "Oold"]


def load_config(config_id: int) -> dict:
    df = pd.read_csv(PROJECT_DIR / "configs/experiment_grid.csv")
    matches = df.loc[df["config_id"] == config_id]
    if matches.empty:
        raise ValueError(f"config_id={config_id} not found in configs/experiment_grid.csv")
    return matches.iloc[0].to_dict()


def cosine_distance_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-12, None)
    b_norm = b / np.clip(np.linalg.norm(b, axis=1, keepdims=True), 1e-12, None)
    return 1.0 - np.dot(a_norm, b_norm.T)


def clean_temporal_columns(article: pd.DataFrame, granularity: str) -> pd.DataFrame:
    article = article.copy()
    date_col = first_existing(list(article.columns), DATE_CANDIDATES)
    year_col = first_existing(list(article.columns), YEAR_CANDIDATES)

    if date_col:
        article["_date"] = pd.to_datetime(article[date_col], errors="coerce")
    else:
        article["_date"] = pd.NaT

    if year_col:
        article["_year"] = pd.to_numeric(article[year_col], errors="coerce")
    else:
        article["_year"] = np.nan

    missing_year = article["_year"].isna() & article["_date"].notna()
    article.loc[missing_year, "_year"] = article.loc[missing_year, "_date"].dt.year
    article["_year"] = article["_year"].round().astype("Int64")

    if granularity == "month":
        missing_date = article["_date"].isna() & article["_year"].notna()
        article.loc[missing_date, "_date"] = pd.to_datetime(
            article.loc[missing_date, "_year"].astype(str) + "-01-01",
            errors="coerce",
        )
        article["_time_period"] = article["_date"].dt.to_period("M")
        article["_time_index"] = article["_time_period"].map(lambda x: x.ordinal if pd.notna(x) else np.nan)
        article["_time_label"] = article["_time_period"].astype(str)
    else:
        article["_time_index"] = article["_year"].astype("float")
        article["_time_label"] = article["_year"].astype("string")

    valid = article["_time_index"].notna()
    if not valid.any():
        raise ValueError("No valid date/year information found for temporal topic modeling.")
    return article.loc[valid].reset_index(drop=True)


def make_windows(article: pd.DataFrame, granularity: str) -> list[dict]:
    if granularity == "month":
        start = pd.Period(f"{DEFAULT_START_YEAR}-01", freq="M")
        end = pd.Period(f"{DEFAULT_END_YEAR}-12", freq="M")
        periods = pd.period_range(start, end, freq="M")
        return [{"index": int(p.ordinal), "label": str(p), "value": p} for p in periods]
    return [{"index": year, "label": str(year), "value": year} for year in range(DEFAULT_START_YEAR, DEFAULT_END_YEAR + 1)]


def run_hdbscan_for_window(points: np.ndarray, min_cluster_size: int, min_samples: int) -> np.ndarray:
    if len(points) < min_cluster_size:
        return np.full(len(points), -1, dtype=int)
    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=min_cluster_size,
        min_samples=min_samples,
        metric="euclidean",
    )
    return clusterer.fit_predict(points)


def align_clusters(
    labels: np.ndarray,
    points: np.ndarray,
    previous_centroids: dict[int, np.ndarray],
    next_global_topic_id: int,
    window_index: int,
    alignment_threshold: float,
) -> tuple[dict[int, int], dict[int, np.ndarray], int, list[dict]]:
    local_clusters = sorted(int(x) for x in set(labels) if int(x) != -1)
    centroids = {
        cluster_id: points[labels == cluster_id].mean(axis=0)
        for cluster_id in local_clusters
    }
    mapping: dict[int, int] = {}
    matched_previous: dict[int, int | None] = {cluster_id: None for cluster_id in local_clusters}
    distances: dict[int, float] = {cluster_id: np.nan for cluster_id in local_clusters}

    if local_clusters and previous_centroids:
        prev_ids = list(previous_centroids)
        prev_matrix = np.vstack([previous_centroids[gid] for gid in prev_ids])
        curr_matrix = np.vstack([centroids[cid] for cid in local_clusters])
        cost = cosine_distance_matrix(curr_matrix, prev_matrix)
        row_ind, col_ind = linear_sum_assignment(cost)
        for row, col in zip(row_ind, col_ind):
            distance = float(cost[row, col])
            cluster_id = local_clusters[row]
            if distance <= alignment_threshold:
                mapping[cluster_id] = prev_ids[col]
                matched_previous[cluster_id] = prev_ids[col]
                distances[cluster_id] = distance

    for cluster_id in local_clusters:
        if cluster_id not in mapping:
            mapping[cluster_id] = next_global_topic_id
            next_global_topic_id += 1

    current_centroids = {mapping[cid]: centroid for cid, centroid in centroids.items()}
    lineage_rows = []
    for cluster_id in local_clusters:
        lineage_rows.append(
            {
                "window_index": window_index,
                "local_cluster_id": cluster_id,
                "global_topic_id": mapping[cluster_id],
                "cluster_size": int((labels == cluster_id).sum()),
                "matched_previous_global_topic_id": matched_previous[cluster_id],
                "alignment_distance": distances[cluster_id],
                "is_new_topic": matched_previous[cluster_id] is None,
            }
        )
    return mapping, current_centroids, next_global_topic_id, lineage_rows


def assign_taxonomy(row: pd.Series, theta: float, final_window_index: int) -> str:
    ta = row["TA_index"]
    tt = row["TT_index"]
    ti = row["TI_index"]
    first_outlier = row["first_outlier_index"]
    work_id = row.get("work_id", "")

    if pd.notna(ti):
        had_outlier_before = pd.notna(first_outlier) and first_outlier < ti
        if had_outlier_before:
            if pd.notna(tt) and ta < tt and ti == tt:
                return "TOAfirst"
            if pd.notna(tt) and ta < tt and tt < ti:
                return "TOAlate"
            if pd.notna(tt) and tt <= ta and ta < ti:
                return "TODlate"
            raise ValueError(
                "Cannot assign official taxonomy case for integrated outlier document: "
                f"work_id={work_id}, TA_index={ta}, TT_index={tt}, TI_index={ti}, "
                f"first_outlier_index={first_outlier}, had_outlier_phase_before_TI={had_outlier_before}"
            )
        if pd.notna(tt) and ta == ti and ti == tt:
            return "Tfirst"
        if pd.notna(tt) and tt < ta and ta == ti:
            return "Tlate"
        raise ValueError(
            "Cannot assign official taxonomy case for integrated non-outlier document: "
            f"work_id={work_id}, TA_index={ta}, TT_index={tt}, TI_index={ti}, "
            f"first_outlier_index={first_outlier}, had_outlier_phase_before_TI={had_outlier_before}"
        )

    if math.isnan(theta):
        return "Oold"
    return "Orecent" if final_window_index - ta < theta else "Oold"


def build_temporal_outputs(
    article: pd.DataFrame,
    umap_embeddings: np.ndarray,
    cfg: dict,
    granularity: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float]:
    min_cluster_size = int(cfg["hdbscan_min_cluster_size"])
    min_samples = int(cfg["hdbscan_min_samples"])
    alignment_threshold = float(cfg["alignment_threshold"])
    windows = make_windows(article, granularity)
    observed_windows = [w for w in windows if (article["_time_index"] <= w["index"]).any()]
    if not observed_windows:
        raise ValueError("No cumulative window contains articles.")

    n = len(article)
    first_outlier_index = np.full(n, np.nan)
    ti_index = np.full(n, np.nan)
    ti_global_topic = np.full(n, np.nan)
    final_cluster_id = np.full(n, -1, dtype=int)
    final_global_topic_id = np.full(n, np.nan)
    final_is_noise = np.ones(n, dtype=bool)

    topic_creation_index: dict[int, int] = {}
    previous_centroids: dict[int, np.ndarray] = {}
    next_global_topic_id = 0
    lineage_rows: list[dict] = []
    window_rows: list[dict] = []
    silhouette_final = np.nan
    final_labels_for_silhouette: np.ndarray | None = None
    final_indices_for_silhouette: np.ndarray | None = None

    for window in observed_windows:
        mask = article["_time_index"].to_numpy(dtype=float) <= float(window["index"])
        indices = np.where(mask)[0]
        points = umap_embeddings[indices]
        labels = run_hdbscan_for_window(points, min_cluster_size, min_samples)
        mapping, current_centroids, next_global_topic_id, rows = align_clusters(
            labels,
            points,
            previous_centroids,
            next_global_topic_id,
            int(window["index"]),
            alignment_threshold,
        )

        for row in rows:
            gid = int(row["global_topic_id"])
            if gid not in topic_creation_index:
                topic_creation_index[gid] = int(window["index"])
            row["window"] = window["label"]
            row["topic_creation_time"] = topic_creation_index[gid]
        lineage_rows.extend(rows)

        local_global = np.array([mapping[int(label)] if int(label) != -1 else np.nan for label in labels], dtype=float)
        is_noise = labels == -1
        window_doc_indices = indices
        first_noise_mask = is_noise & np.isnan(first_outlier_index[window_doc_indices])
        first_outlier_index[window_doc_indices[first_noise_mask]] = float(window["index"])

        non_noise_mask = ~is_noise
        first_integration_mask = non_noise_mask & np.isnan(ti_index[window_doc_indices])
        ti_index[window_doc_indices[first_integration_mask]] = float(window["index"])
        ti_global_topic[window_doc_indices[first_integration_mask]] = local_global[first_integration_mask]

        final_cluster_id[window_doc_indices] = labels
        final_global_topic_id[window_doc_indices] = local_global
        final_is_noise[window_doc_indices] = is_noise

        n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
        n_noise = int(is_noise.sum())
        window_rows.append(
            {
                "window": window["label"],
                "window_index": int(window["index"]),
                "n_articles_window": int(len(indices)),
                "n_clusters_window": n_clusters,
                "n_noise_window": n_noise,
                "noise_ratio_window": float(n_noise / len(indices)) if len(indices) else np.nan,
            }
        )
        previous_centroids = current_centroids
        final_labels_for_silhouette = labels
        final_indices_for_silhouette = indices

    ta_index = article["_time_index"].to_numpy(dtype=float)
    delay_mask = pd.notna(first_outlier_index) & pd.notna(ti_index) & (first_outlier_index < ti_index)
    integration_delays = ti_index[delay_mask] - ta_index[delay_mask]
    theta = float(np.nanquantile(integration_delays, 0.9)) if integration_delays.size else np.nan

    trajectories = article.copy()
    trajectories["final_cluster_id"] = final_cluster_id
    trajectories["final_global_topic_id"] = final_global_topic_id
    trajectories["final_is_noise"] = final_is_noise
    trajectories["TA_index"] = trajectories["_time_index"].astype(float)
    trajectories["TA"] = trajectories["_time_label"].astype(str)
    trajectories["first_outlier_index"] = first_outlier_index
    trajectories["first_outlier_time"] = first_outlier_index
    trajectories["TI_index"] = ti_index
    trajectories["TI"] = ti_index
    trajectories["global_topic_id_at_TI"] = ti_global_topic
    trajectories["TT_index"] = [
        topic_creation_index.get(int(gid), np.nan) if pd.notna(gid) else np.nan
        for gid in ti_global_topic
    ]
    trajectories["TT"] = trajectories["TT_index"]
    trajectories["topic_creation_time"] = trajectories["TT_index"]
    trajectories["had_outlier_phase_before_TI"] = delay_mask
    trajectories["integration_delay_years" if granularity == "year" else "integration_delay_windows"] = ti_index - trajectories["TA_index"]
    trajectories["theta_integrat"] = theta

    final_window_index = int(observed_windows[-1]["index"])
    trajectories["taxonomy_case"] = trajectories.apply(lambda row: assign_taxonomy(row, theta, final_window_index), axis=1)
    trajectories["outlier_age_class"] = np.where(
        trajectories["taxonomy_case"].eq("Orecent"),
        "recent_outlier",
        np.where(trajectories["taxonomy_case"].eq("Oold"), "old_outlier", ""),
    )

    delays_df = trajectories.loc[delay_mask, ["work_id", "TA", "first_outlier_time", "TI", "TT", "global_topic_id_at_TI"]].copy()
    if granularity == "year":
        delays_df["integration_delay_years"] = integration_delays
    else:
        delays_df["integration_delay_windows"] = integration_delays
    delays_df["theta_integrat"] = theta

    outlier_mask = pd.notna(first_outlier_index) | trajectories["final_is_noise"]
    outliers = trajectories.loc[outlier_mask].copy()
    lineages = pd.DataFrame(lineage_rows)
    windows_df = pd.DataFrame(window_rows)

    if final_labels_for_silhouette is not None and final_indices_for_silhouette is not None:
        labels = final_labels_for_silhouette
        non_noise = labels != -1
        n_final_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
        if n_final_clusters > 1 and non_noise.sum() > 10:
            sample = np.where(non_noise)[0]
            if len(sample) > 10000:
                rng = np.random.default_rng(42)
                sample = rng.choice(sample, 10000, replace=False)
            silhouette_final = float(silhouette_score(umap_embeddings[final_indices_for_silhouette][sample], labels[sample]))

    drop_internal = ["_date", "_time_period"]
    clusters = trajectories.drop(columns=[col for col in drop_internal if col in trajectories.columns])
    trajectories_out = clusters.copy()
    return clusters, outliers, delays_df, trajectories_out, lineages, windows_df, theta, silhouette_final


def validate_outputs(out_dir: Path, clusters: pd.DataFrame, outliers: pd.DataFrame, delays: pd.DataFrame, theta: float) -> None:
    if "taxonomy_case" not in clusters.columns:
        raise AssertionError("taxonomy_case missing from clusters.parquet content")
    if "taxonomy_case" not in outliers.columns:
        raise AssertionError("taxonomy_case missing from outliers.parquet content")
    value_counts = clusters["taxonomy_case"].value_counts(dropna=False)
    unexpected = [case for case in value_counts.index.astype(str) if case not in OFFICIAL_TAXONOMY_CASES]
    if unexpected:
        raise AssertionError(f"Unexpected taxonomy_case values found: {value_counts.to_dict()}")
    sum_7_cases = int(clusters["taxonomy_case"].isin(OFFICIAL_TAXONOMY_CASES).sum())
    if sum_7_cases != len(clusters):
        raise AssertionError(f"Official taxonomy count mismatch: n_articles={len(clusters)}, counts={value_counts.to_dict()}")
    if theta == 0.0:
        delay_cols = [c for c in delays.columns if c.startswith("integration_delay")]
        if delay_cols and not (pd.to_numeric(delays[delay_cols[0]], errors="coerce").fillna(0) == 0).all():
            raise AssertionError("theta_integrat_p90 is 0.0 but not all real integration delays are zero")
        print("WARNING: theta_integrat_p90 is 0.0 because all real integration delays are zero.")
    for name in ["document_trajectories.parquet", "topic_lineages.parquet", "window_summaries.csv"]:
        if not (out_dir / name).exists():
            raise AssertionError(f"Missing required output: {name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-id", type=int)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--time-granularity", choices=["year", "month"], default="year")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    config_id = args.config_id if args.config_id is not None else args.task_id
    if config_id is None:
        raise ValueError("Provide --config-id or --task-id.")

    print("RUN TYPE: CUMULATIVE TEMPORAL TOPIC MODELING")
    cfg = load_config(config_id)
    out_dir = ensure_dir(Path(cfg["run_output_dir"]))
    summary_path = out_dir / "topic_modeling_summary.json"

    emb_dir = Path(cfg["embedding_output_dir"])
    embedding_metadata_path = emb_dir / "embedding_metadata.json"
    if not embedding_metadata_path.is_file():
        raise FileNotFoundError(
            f"Missing embedding metadata: {embedding_metadata_path}"
        )
    embedding_metadata = json.loads(
        embedding_metadata_path.read_text(encoding="utf-8")
    )
    requested_revision = str(cfg.get("model_revision", ""))
    resolved_revision = str(
        embedding_metadata.get("model_revision_resolved", "")
    )
    metadata_requested_revision = str(
        embedding_metadata.get("model_revision_requested", "")
    )
    input_dataset_sha256 = str(
        embedding_metadata.get("input_dataset_sha256", "")
    )
    input_dataset_size_bytes = int(
        embedding_metadata.get("input_dataset_size_bytes", -1)
    )
    current_input_size = Path(cfg["input_dataset_path"]).stat().st_size
    if (
        not requested_revision
        or metadata_requested_revision != requested_revision
        or resolved_revision != requested_revision
        or len(input_dataset_sha256) != 64
        or input_dataset_size_bytes != current_input_size
    ):
        raise ValueError(
            "Embedding provenance mismatch for "
            f"config_id={config_id}: grid_revision={requested_revision!r}, "
            f"metadata_requested={metadata_requested_revision!r}, "
            f"metadata_resolved={resolved_revision!r}, "
            f"input_dataset_sha256={input_dataset_sha256!r}, "
            f"metadata_size={input_dataset_size_bytes}, "
            f"current_size={current_input_size}"
        )

    if summary_path.exists() and not args.overwrite:
        existing = json.loads(summary_path.read_text(encoding="utf-8"))
        if (
            str(existing.get("model_revision", ""))
            != requested_revision
            or str(
                existing.get(
                    "embedding_model_revision_resolved",
                    "",
                )
            )
            != requested_revision
            or str(existing.get("input_dataset_sha256", ""))
            != input_dataset_sha256
        ):
            raise ValueError(
                "Existing run lacks matching immutable model and dataset "
                f"provenance: {summary_path}. Use --overwrite to recompute "
                "this configuration."
            )
        print(
            "Run already exists with the pinned model revision, skipping: "
            f"{summary_path}"
        )
        return

    ensure_dir(out_dir / "figures/png")
    ensure_dir(out_dir / "figures/pdf")
    ensure_dir(out_dir / "logs")
    started = time.time()

    embeddings = np.load(emb_dir / "embeddings.npy")
    ids = pd.read_parquet(emb_dir / "article_ids.parquet")
    meta = pd.read_parquet(cfg["input_dataset_path"])
    if len(ids) != len(embeddings):
        raise ValueError(
            f"Article IDs and embeddings must have the same length: "
            f"len(article_ids)={len(ids)}, len(embeddings)={len(embeddings)}"
        )
    id_col = first_existing(list(ids.columns), ["work_id", "article_id", "id", "openalex_id"])
    if id_col is None:
        raise ValueError(f"No id column found in {emb_dir / 'article_ids.parquet'}")
    if id_col != "work_id":
        ids = ids.rename(columns={id_col: "work_id"})
    meta_id_col = first_existing(list(meta.columns), ["work_id", "article_id", "id", "openalex_id"])
    if meta_id_col is None:
        raise ValueError(f"No id column found in {cfg['input_dataset_path']}")
    if meta_id_col != "work_id":
        meta = meta.rename(columns={meta_id_col: "work_id"})
    ids["work_id"] = ids["work_id"].astype(str)
    meta["work_id"] = meta["work_id"].astype(str)
    if ids["work_id"].duplicated().any():
        duplicates = int(ids["work_id"].duplicated().sum())
        raise ValueError(f"Duplicate work_id values found in article_ids ({duplicates} duplicates); embeddings must map one-to-one to IDs.")
    if meta["work_id"].duplicated().any():
        duplicates = int(meta["work_id"].duplicated().sum())
        print(f"WARNING: metadata contains duplicate work_id values ({duplicates} duplicates). Keeping the first row per work_id.")
        meta = meta.drop_duplicates("work_id", keep="first").copy()
    article = ids.merge(meta, on="work_id", how="left")
    article["_embedding_row"] = np.arange(len(article))
    article = clean_temporal_columns(article, args.time_granularity)
    embeddings = embeddings[article["_embedding_row"].to_numpy(dtype=int)]
    if len(article) != len(embeddings):
        raise ValueError(
            f"Temporal filtering produced misaligned metadata/embeddings: "
            f"len(article)={len(article)}, len(embeddings_after_reindex)={len(embeddings)}"
        )

    reducer = umap.UMAP(
        n_components=int(cfg["umap_dim"]),
        metric="cosine",
        random_state=42,
        n_neighbors=15,
        min_dist=0.0,
    )
    umap_embeddings = reducer.fit_transform(embeddings)
    np.save(out_dir / "umap_embeddings.npy", umap_embeddings.astype("float32"))

    clusters, outliers, delays, trajectories, lineages, windows_df, theta, sil = build_temporal_outputs(
        article,
        umap_embeddings,
        cfg,
        args.time_granularity,
    )

    clusters.to_parquet(out_dir / "clusters.parquet", index=False)
    outliers.to_parquet(out_dir / "outliers.parquet", index=False)
    delays.to_parquet(out_dir / "integration_delays.parquet", index=False)
    trajectories.to_parquet(out_dir / "document_trajectories.parquet", index=False)
    lineages.to_parquet(out_dir / "topic_lineages.parquet", index=False)
    windows_df.to_csv(out_dir / "window_summaries.csv", index=False)

    final_noise_ratio = float(clusters["final_is_noise"].mean()) if len(clusters) else np.nan
    taxonomy_counts = clusters["taxonomy_case"].value_counts().to_dict()
    sum_7_cases = sum(int(taxonomy_counts.get(case, 0)) for case in OFFICIAL_TAXONOMY_CASES)
    if sum_7_cases != len(clusters):
        raise AssertionError(
            f"Official taxonomy counts do not sum to n_articles={len(clusters)}: "
            f"{clusters['taxonomy_case'].value_counts(dropna=False).to_dict()}"
        )
    summary = {
        **cfg,
        "embedding_model_revision_resolved": resolved_revision,
        "input_dataset_sha256": input_dataset_sha256,
        "input_dataset_size_bytes": input_dataset_size_bytes,
        "run_type": "cumulative_temporal_topic_modeling",
        "time_granularity": args.time_granularity,
        "n_articles": int(len(clusters)),
        "n_final_clusters": int(clusters.loc[~clusters["final_is_noise"], "final_global_topic_id"].nunique()),
        "n_final_outliers": int(clusters["final_is_noise"].sum()),
        "final_noise_ratio": final_noise_ratio,
        "n_global_topics": int(lineages["global_topic_id"].nunique()) if len(lineages) else 0,
        "n_windows": int(len(windows_df)),
        "theta_integrat_p90": theta,
        "n_TOAfirst": int(taxonomy_counts.get("TOAfirst", 0)),
        "n_TOAlate": int(taxonomy_counts.get("TOAlate", 0)),
        "n_TODlate": int(taxonomy_counts.get("TODlate", 0)),
        "n_Tfirst": int(taxonomy_counts.get("Tfirst", 0)),
        "n_Tlate": int(taxonomy_counts.get("Tlate", 0)),
        "n_Orecent": int(taxonomy_counts.get("Orecent", 0)),
        "n_Oold": int(taxonomy_counts.get("Oold", 0)),
        "n_outlier_phase_documents": int(pd.notna(clusters["first_outlier_index"]).sum()),
        "n_integrated_outliers": int(len(delays)),
        "silhouette_sampled_final_window": sil,
        "seconds": time.time() - started,
    }
    if len(delays) == 0:
        summary["theta_integrat_note"] = "No real outlier-to-topic integrations were observed; theta_integrat_p90 is NaN and non-integrated outliers are conservatively classified as Oold."
    elif theta == 0.0:
        summary["theta_integrat_note"] = "All observed real outlier-to-topic integration delays are zero."

    write_json(summary_path, summary)
    pd.DataFrame([summary]).to_csv(out_dir / "topic_modeling_summary.csv", index=False)
    validate_outputs(out_dir, clusters, outliers, delays, theta)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
