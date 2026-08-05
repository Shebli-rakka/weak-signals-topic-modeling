#!/usr/bin/env python3
"""Prepare the three selected scientific-topic corpora reproducibly."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pandas as pd
    import pyarrow.parquet as pq


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = Path(
    os.environ.get("PREPROCESSING_INPUT_DIR", REPOSITORY_ROOT / "data/preprocessing_source")
).expanduser()
DEFAULT_OUTPUT_DIR = Path(
    os.environ.get("PREPROCESSING_OUTPUT_DIR", REPOSITORY_ROOT / "results/preprocessing")
).expanduser()

TOPICS = {
    "T10320": {"slug": "T10320_neural_networks", "label": "Neural Networks"},
    "T11273": {"slug": "T11273_gnn", "label": "Graph Neural Networks / GNN"},
    "T10211": {"slug": "T10211_drug_discovery", "label": "Drug Discovery"},
}

ID_CANDIDATES = ["work_id", "article_id", "id", "openalex_id"]
TOPIC_CANDIDATES = ["matched_topic_id", "topic_id", "selected_topic_id", "topic", "primary_topic"]
SCORE_CANDIDATES = ["topic_score", "score", "similarity"]
DISTANCE_CANDIDATES = ["topic_distance", "distance", "proximity"]

DUPLICATE_COLUMN_WARNINGS: list[dict[str, str]] = []


def normalize_name(name: object) -> str:
    text = str(name).strip().lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return re.sub(r"_+", "_", text).strip("_")


def ensure_unique_columns(df: pd.DataFrame, context: str = "", logger: logging.Logger | None = None) -> pd.DataFrame:
    seen: dict[str, int] = {}
    used: set[str] = set()
    new_cols: list[str] = []
    renames: list[str] = []
    for col in df.columns:
        base = str(col)
        count = seen.get(base, 0)
        seen[base] = count + 1
        if count == 0 and base not in used:
            new_cols.append(base)
            used.add(base)
        else:
            new = f"{base}__dup{count}"
            while new in used:
                count += 1
                new = f"{base}__dup{count}"
            new_cols.append(new)
            used.add(new)
            renames.append(f"{base} -> {new}")
    if renames:
        message = f"Duplicate columns renamed in {context or 'unknown context'}: {', '.join(renames)}"
        DUPLICATE_COLUMN_WARNINGS.append({"context": context or "unknown", "renames": "; ".join(renames)})
        (logger or logging.getLogger("separate_topics")).warning(message)
        out = df.copy()
        out.columns = new_cols
        return out
    return df


def normalize_columns(df: pd.DataFrame, context: str = "") -> pd.DataFrame:
    out = df.copy()
    out.columns = [normalize_name(c) or "unnamed" for c in out.columns]
    return ensure_unique_columns(out, context=f"{context}: after normalizing columns")


def first_existing(columns: list[str], candidates: list[str]) -> str | None:
    available = set(columns)
    for candidate in candidates:
        norm = normalize_name(candidate)
        if norm in available:
            return norm
    return None


def parse_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Expected a boolean value, found {value!r}"
    )


def setup_logging(output_dir: Path) -> logging.Logger:
    log_dir = output_dir.parent / "logs" if output_dir.name == "outputs" else output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("separate_topics")
    logger.handlers.clear()
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(formatter)
    file_handler = logging.FileHandler(log_dir / f"filter_separate_topics_{datetime.now():%Y%m%d_%H%M%S}.log")
    file_handler.setFormatter(formatter)
    logger.addHandler(stream)
    logger.addHandler(file_handler)
    return logger


def topic_dir(output_dir: Path, topic_id: str) -> Path:
    return output_dir / "by_topic" / TOPICS[topic_id]["slug"]


def canonical_topic_dir(output_dir: Path, topic_id: str) -> Path:
    return output_dir / TOPICS[topic_id]["slug"]


def ensure_output_dirs(output_dir: Path, topic_ids: list[str]) -> None:
    for rel in ["comparison", "reports", "figures/png", "figures/pdf"]:
        (output_dir / rel).mkdir(parents=True, exist_ok=True)
    for topic_id in topic_ids:
        base = topic_dir(output_dir, topic_id)
        for rel in ["intermediate", "final", "reports", "figures/png", "figures/pdf", "figure_data"]:
            (base / rel).mkdir(parents=True, exist_ok=True)


def locate_file(input_dir: Path, name: str) -> Path:
    matches = sorted(input_dir.rglob(name))
    if not matches:
        raise FileNotFoundError(f"Cannot find required file under {input_dir}: {name}")
    return matches[0]


def parquet_columns(path: Path) -> list[str]:
    return list(pq.ParquetFile(path).schema_arrow.names)


def read_table(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    if path.suffix.lower() == ".parquet":
        actual = parquet_columns(path)
        selected = [c for c in (columns or actual) if c in actual]
        return ensure_unique_columns(pq.read_table(path, columns=selected).to_pandas(), context=f"loaded {path}")
    return ensure_unique_columns(pd.read_csv(path, usecols=columns), context=f"loaded {path}") if columns else ensure_unique_columns(pd.read_csv(path), context=f"loaded {path}")


def save_parquet(df: pd.DataFrame, path: Path, logger: logging.Logger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_unique_columns(df, context=f"before saving {path}", logger=logger).to_parquet(path, index=False)


def save_csv(df: pd.DataFrame, path: Path, logger: logging.Logger) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ensure_unique_columns(df, context=f"before saving {path}", logger=logger).to_csv(path, index=False)


def canonicalize_scores(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    df = normalize_columns(df, "central score file")
    id_col = first_existing(list(df.columns), ID_CANDIDATES)
    topic_col = first_existing(list(df.columns), TOPIC_CANDIDATES)
    score_col = first_existing(list(df.columns), SCORE_CANDIDATES)
    distance_col = first_existing(list(df.columns), DISTANCE_CANDIDATES)
    if not id_col or not topic_col:
        raise ValueError(f"Central file must contain an id and topic column. Columns={list(df.columns)}")
    df = df.rename(columns={id_col: "work_id", topic_col: "topic_id"})
    if "topic_distance" not in df.columns:
        if distance_col:
            df = df.rename(columns={distance_col: "topic_distance"})
            distance_source = "found_directly"
        elif score_col:
            if score_col != "topic_score":
                df = df.rename(columns={score_col: "topic_score"})
            df["topic_distance"] = 1 - pd.to_numeric(df["topic_score"], errors="coerce")
            distance_source = "computed_from_topic_score"
        else:
            raise ValueError("Neither topic_distance nor topic_score was found in central file.")
    else:
        distance_source = "found_directly"
    if "topic_score" not in df.columns and score_col and score_col in df.columns:
        df = df.rename(columns={score_col: "topic_score"})
    df["topic_distance"] = pd.to_numeric(df["topic_distance"], errors="coerce")
    if "topic_score" in df.columns:
        df["topic_score"] = pd.to_numeric(df["topic_score"], errors="coerce")
    return ensure_unique_columns(df, context="after canonicalizing central file"), distance_source


def non_empty(series: pd.Series) -> pd.Series:
    return series.notna() & series.astype(str).str.strip().ne("")


def clean_year_column(df: pd.DataFrame, logger: logging.Logger | None = None, context: str = "") -> pd.DataFrame:
    """Create/convert a numeric nullable year column robustly."""
    out = df.copy()
    context_text = context or "year cleaning"
    if "year" in out.columns:
        out["year"] = pd.to_numeric(out["year"], errors="coerce")
    elif "date" in out.columns:
        out["year"] = pd.to_datetime(out["date"], errors="coerce").dt.year
    elif "publication_date" in out.columns:
        out["year"] = pd.to_datetime(out["publication_date"], errors="coerce").dt.year
    elif "publication_year" in out.columns:
        out["year"] = pd.to_numeric(out["publication_year"], errors="coerce")
    else:
        message = f"No year/date column found during {context_text}"
        if logger:
            logger.warning(message)
        else:
            logging.getLogger("separate_topics").warning(message)
        return out
    invalid = int(out["year"].isna().sum())
    if logger:
        logger.info("%s | invalid/missing year rows after conversion: %s/%s", context_text, invalid, len(out))
    out["year"] = out["year"].astype("Int64")
    return out


def word_count(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str).str.findall(r"\b\w+\b").str.len()


def add_summary(rows: list[dict[str, Any]], step: str, before: int, after: int, unique_after: int, notes: str) -> None:
    rows.append(
        {
            "step": step,
            "rows_before": before,
            "rows_after": after,
            "rows_removed": before - after,
            "percent_removed": 100 * (before - after) / before if before else 0,
            "unique_articles_after": unique_after,
            "notes": notes,
        }
    )


def merge_left(left: pd.DataFrame, right: pd.DataFrame, path: Path, cols: list[str], merge_rows: list[dict[str, Any]], logger: logging.Logger) -> pd.DataFrame:
    left = ensure_unique_columns(left, context=f"left before merge {path}", logger=logger)
    right = normalize_columns(right, str(path))
    id_col = first_existing(list(right.columns), ID_CANDIDATES)
    if not id_col:
        raise ValueError(f"No id column found in {path}")
    right = right.rename(columns={id_col: "work_id"})
    keep = ["work_id"] + [c for c in cols if c in right.columns and c != "work_id"]
    right = right[keep].drop_duplicates("work_id")
    matched = left["work_id"].isin(set(right["work_id"])).sum()
    merge_rows.append({"file": str(path), "left_rows": len(left), "right_rows": len(right), "matched_left_rows": int(matched), "unmatched_left_rows": int(len(left) - matched), "columns_added": ", ".join(keep[1:])})
    logger.info("Merge %s | left=%s right=%s matched=%s unmatched=%s", path, len(left), len(right), matched, len(left) - matched)
    return ensure_unique_columns(left.merge(right, on="work_id", how="left"), context=f"after merge {path}", logger=logger)


def load_texts(input_dir: Path, wanted_ids: set[str], logger: logging.Logger) -> pd.DataFrame:
    text_dir = input_dir / "topic_files_filtered" / "works2text_byTopic"
    files = sorted(text_dir.glob("*.parquet"))
    chunks: list[pd.DataFrame] = []
    logger.info("Loading text/title from %s topic text parquet files", len(files))
    for idx, path in enumerate(files, start=1):
        cols = parquet_columns(path)
        norm_to_actual = {normalize_name(c): c for c in cols}
        id_col = first_existing(list(norm_to_actual), ID_CANDIDATES)
        title_col = first_existing(list(norm_to_actual), ["title", "display_name", "paper_title"])
        text_col = first_existing(list(norm_to_actual), ["text", "abstract", "abstract_text", "body", "description"])
        if not id_col or (not title_col and not text_col):
            continue
        read_cols = [norm_to_actual[c] for c in [id_col, title_col, text_col] if c]
        part = normalize_columns(pq.read_table(path, columns=read_cols).to_pandas(), str(path)).rename(columns={id_col: "work_id"})
        if title_col in part.columns:
            part = part.rename(columns={title_col: "title"})
        if text_col in part.columns:
            part = part.rename(columns={text_col: "text"})
        part = part[part["work_id"].isin(wanted_ids)]
        if len(part):
            chunks.append(part[[c for c in ["work_id", "title", "text"] if c in part.columns]])
        if idx % 250 == 0:
            logger.info("Processed %s/%s text files", idx, len(files))
    if not chunks:
        return pd.DataFrame(columns=["work_id", "title", "text"])
    out = pd.concat(chunks, ignore_index=True)
    out["text_len"] = out.get("text", "").fillna("").astype(str).str.len()
    return out.sort_values("text_len", ascending=False).drop_duplicates("work_id").drop(columns=["text_len"])


def filter_english(df: pd.DataFrame, require_english: bool, logger: logging.Logger) -> pd.DataFrame:
    if not require_english:
        df["language_filter_value"] = "not_required"
        return df
    lang_col = first_existing(list(df.columns), ["language", "lang", "detected_language"])
    if lang_col:
        df["language_filter_value"] = df[lang_col].astype(str).str.lower().str.strip()
        return df[df["language_filter_value"].isin({"en", "eng", "english"})].copy()
    try:
        from langdetect import DetectorFactory, detect
    except ImportError as exc:
        raise RuntimeError("No language column found and langdetect is unavailable. Install langdetect.") from exc
    DetectorFactory.seed = 42
    logger.info("No language column found; running langdetect after earlier filters.")

    def detect_safe(text: str) -> str:
        try:
            return detect(text[:5000]) if text.strip() else "unknown"
        except Exception:
            return "unknown"

    df["language_filter_value"] = df["concat_text"].fillna("").astype(str).map(detect_safe)
    return df[df["language_filter_value"].isin({"en", "eng", "english"})].copy()


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def json_default(value: object) -> object:
    """Convert pandas/numpy scalar values used in provenance payloads."""
    item = getattr(value, "item", None)
    if callable(item):
        return item()
    if pd.isna(value):
        return None
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def process_topic(
    topic_id: str,
    selected: pd.DataFrame,
    input_dir: Path,
    output_dir: Path,
    text_df: pd.DataFrame,
    date_df: pd.DataFrame,
    doi_df: pd.DataFrame,
    args: argparse.Namespace,
    logger: logging.Logger,
    distance_source: str,
) -> dict[str, Any]:
    info = TOPICS[topic_id]
    base = topic_dir(output_dir, topic_id)
    merge_rows: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    df = selected[selected["topic_id"] == topic_id].copy()
    save_parquet(df, base / "intermediate/step_00_topic_selected_raw.parquet", logger)
    add_summary(summary, "step_00_topic_selected_raw", len(df), len(df), df["work_id"].nunique(), f"{topic_id} {info['label']}")

    distance_rows_before = len(df)
    if args.apply_distance_filter:
        df = df[df["topic_distance"] < args.distance_threshold].copy()
        distance_step = "step_01_distance_filtered"
        distance_note = f"topic_distance < {args.distance_threshold}"
    else:
        distance_step = "step_01_distance_filter_skipped"
        distance_note = (
            "distance filter disabled; all selected-topic rows retained, "
            "including missing distances"
        )
    distance_rows_after = len(df)
    distance_rows_at_or_above_threshold = int(
        (df["topic_distance"].notna()
         & (df["topic_distance"] >= args.distance_threshold)).sum()
    )
    distance_rows_missing = int(df["topic_distance"].isna().sum())
    save_parquet(df, base / f"intermediate/{distance_step}.parquet", logger)
    add_summary(
        summary,
        distance_step,
        distance_rows_before,
        distance_rows_after,
        df["work_id"].nunique(),
        distance_note,
    )

    df = merge_left(df, date_df, input_dir / "global_files_filtered/work2date_filtered.parquet", ["year", "publication_year", "date", "publication_date"], merge_rows, logger)
    df = clean_year_column(df, logger=logger, context=f"{topic_id}: after merging date/year")
    before = len(df)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"].notna() & (df["year"] >= args.min_year)].copy()
    df["year"] = df["year"].astype("Int64")
    save_parquet(df, base / "intermediate/step_02_year_filtered.parquet", logger)
    add_summary(summary, "step_02_year_filtered", before, len(df), df["work_id"].nunique(), f"year >= {args.min_year}")

    df = merge_left(df, doi_df, input_dir / "global_files_filtered/work2doi_filtered.parquet", ["doi"], merge_rows, logger)
    before = len(df); df = df[non_empty(df["doi"])].copy()
    save_parquet(df, base / "intermediate/step_03_doi_filtered.parquet", logger)
    add_summary(summary, "step_03_doi_filtered", before, len(df), df["work_id"].nunique(), "DOI available")

    df = merge_left(df, text_df, input_dir / "topic_files_filtered/works2text_byTopic", ["title", "text"], merge_rows, logger)
    availability = pd.DataFrame([
        {"field": c, "available": int(non_empty(df[c]).sum()) if c in df else 0, "missing": int((~non_empty(df[c])).sum()) if c in df else len(df)}
        for c in ["doi", "title", "text"]
    ])
    save_csv(availability, base / "figure_data/availability_summary.csv", logger)
    before = len(df); df = df[non_empty(df["title"])].copy()
    save_parquet(df, base / "intermediate/step_04_title_filtered.parquet", logger)
    add_summary(summary, "step_04_title_filtered", before, len(df), df["work_id"].nunique(), "title available")
    before = len(df); df = df[non_empty(df["text"])].copy()
    save_parquet(df, base / "intermediate/step_05_text_filtered.parquet", logger)
    add_summary(summary, "step_05_text_filtered", before, len(df), df["work_id"].nunique(), "text available")

    df["concat_text"] = df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)
    before = len(df); df = filter_english(df, args.require_english, logger)
    save_parquet(df, base / "intermediate/step_06_english_filtered.parquet", logger)
    add_summary(summary, "step_06_english_filtered", before, len(df), df["work_id"].nunique(), "English only")

    df["word_count"] = word_count(df["concat_text"])
    before_q = df.copy()
    before = len(df); df = df[df["word_count"] > args.min_words].copy()
    save_parquet(df, base / "intermediate/step_07_min_words_filtered.parquet", logger)
    add_summary(summary, "step_07_min_words_filtered", before, len(df), df["work_id"].nunique(), f"word_count > {args.min_words}")

    q995 = float(df["word_count"].quantile(args.upper_quantile)) if len(df) else 0.0
    overlong = df[df["word_count"] > q995].copy()
    before = len(df); df = df[df["word_count"] <= q995].copy()
    save_parquet(df, base / "intermediate/step_08_q995_filtered.parquet", logger)
    add_summary(summary, "step_08_q995_filtered", before, len(df), df["work_id"].nunique(), f"topic-specific Q99.5 <= {q995:.2f}")

    slug = info["slug"]
    save_parquet(df, base / f"final/final_{slug}_article_topic_dataset.parquet", logger)
    save_csv(df, base / f"final/final_{slug}_article_topic_dataset.csv", logger)
    save_parquet(
        df,
        canonical_topic_dir(output_dir, topic_id) / "article_topic_dataset.parquet",
        logger,
    )
    best_sort = ["work_id", "topic_distance"] + (["topic_score"] if "topic_score" in df.columns else [])
    best_asc = [True, True] + ([False] if "topic_score" in df.columns else [])
    unique = df.sort_values(best_sort, ascending=best_asc).drop_duplicates("work_id")
    save_parquet(unique, base / f"final/final_{slug}_unique_articles.parquet", logger)
    save_csv(unique, base / f"final/final_{slug}_unique_articles.csv", logger)
    save_parquet(
        unique,
        canonical_topic_dir(output_dir, topic_id) / "unique_articles.parquet",
        logger,
    )

    summary_df = pd.DataFrame(summary)
    save_csv(summary_df, base / "reports/filtering_summary.csv", logger)
    save_csv(summary_df, base / "figure_data/filtering_summary.csv", logger)
    over_cols = [c for c in ["work_id", "topic_id", "topic_distance", "topic_score", "year", "doi", "word_count"] if c in overlong.columns]
    save_csv(overlong[over_cols], base / "reports/removed_overlong_articles.csv", logger)
    df = clean_year_column(df, logger=logger, context=f"{topic_id}: before final reports")
    year_numeric = pd.to_numeric(df["year"], errors="coerce")
    year_distribution = year_numeric.dropna().astype("Int64").value_counts().rename_axis("year").reset_index(name="rows").sort_values("year")
    save_csv(year_distribution, base / "figure_data/year_distribution.csv", logger)
    save_csv(pd.DataFrame({"topic_distance": df["topic_distance"]}), base / "figure_data/topic_distance_values.csv", logger)
    wordcount_values = pd.concat(
        [
            pd.DataFrame({"stage": "before_q995", "word_count": before_q["word_count"]}),
            pd.DataFrame({"stage": "after_q995", "word_count": df["word_count"]}),
        ],
        ignore_index=True,
    )
    save_csv(wordcount_values, base / "figure_data/wordcount_values.csv", logger)

    year_numeric = pd.to_numeric(df["year"], errors="coerce")
    year_check = bool(year_numeric.notna().all() and (year_numeric >= args.min_year).all())
    if args.apply_distance_filter:
        distance_check = (
            "topic_distance < threshold",
            bool((df["topic_distance"] < args.distance_threshold).all()),
        )
    else:
        distance_check = (
            "topic distance filter disabled",
            distance_rows_after == distance_rows_before,
        )
    checks = [
        distance_check,
        ("year >= min-year", year_check),
        ("DOI available", bool(non_empty(df["doi"]).all())),
        ("title available", bool(non_empty(df["title"]).all())),
        ("text available", bool(non_empty(df["text"]).all())),
        ("word_count > min_words", bool((df["word_count"] > args.min_words).all())),
        ("word_count <= topic Q99.5", bool((df["word_count"] <= q995).all())),
    ]
    write_text(base / "reports/final_quality_checks.txt", "\n".join(f"{'PASS' if ok else 'FAIL'} | {label}" for label, ok in checks) + "\n")
    wc = df["word_count"]
    write_text(
        base / "reports/final_dataset_summary.txt",
        f"""Topic: {topic_id} - {info['label']}
Final rows: {len(df)}
Final unique articles: {df['work_id'].nunique()}
Year min/max: {year_numeric.min() if len(df) else 'NA'} / {year_numeric.max() if len(df) else 'NA'}
Distance filter applied: {str(args.apply_distance_filter).lower()}
Distance threshold (inactive when filter is disabled): {args.distance_threshold}
Distance source: {distance_source}
Rows before distance decision: {distance_rows_before}
Rows after distance decision: {distance_rows_after}
Rows at or above distance threshold after decision: {distance_rows_at_or_above_threshold}
Rows with missing distance after decision: {distance_rows_missing}
Topic-specific Q99.5 word threshold: {q995:.2f}
Word count min/median/mean/q95/q99/q995/max: {wc.min() if len(wc) else 'NA'} / {wc.median() if len(wc) else 'NA'} / {wc.mean() if len(wc) else 'NA'} / {wc.quantile(.95) if len(wc) else 'NA'} / {wc.quantile(.99) if len(wc) else 'NA'} / {wc.quantile(.995) if len(wc) else 'NA'} / {wc.max() if len(wc) else 'NA'}
Removed overlong rows: {len(overlong)}
""",
    )
    merge_table = pd.DataFrame(merge_rows).to_csv(index=False)
    dup_table = pd.DataFrame(DUPLICATE_COLUMN_WARNINGS).to_csv(index=False) if DUPLICATE_COLUMN_WARNINGS else "No duplicate column renames recorded."
    write_text(base / "reports/schema_and_merge_report.md", f"# Schema and Merge Report\n\n## Merges\n\n```csv\n{merge_table}```\n\n## Duplicate Column Renames\n\n```csv\n{dup_table}```\n")
    if not all(ok for _, ok in checks):
        raise AssertionError(f"Quality checks failed for {topic_id}")
    return {
        "topic_id": topic_id,
        "slug": slug,
        "label": info["label"],
        "distance_filter_applied": args.apply_distance_filter,
        "distance_threshold": args.distance_threshold,
        "distance_rows_before": distance_rows_before,
        "distance_rows_after": distance_rows_after,
        "distance_rows_at_or_above_threshold_after_step": distance_rows_at_or_above_threshold,
        "distance_rows_missing_after_step": distance_rows_missing,
        "final_rows": len(df),
        "final_unique_articles": df["work_id"].nunique(),
        "q995_word_threshold": q995,
        "year_min": year_numeric.min() if len(df) else None,
        "year_max": year_numeric.max() if len(df) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--apply-distance-filter",
        type=parse_bool,
        default=True,
        help=(
            "Apply the strict topic-distance threshold. Set explicitly to "
            "false for the controlled no-distance-filter experiment."
        ),
    )
    parser.add_argument("--distance-threshold", type=float, default=0.1)
    parser.add_argument("--min-year", type=int, default=1980)
    parser.add_argument("--min-words", type=int, default=20)
    parser.add_argument("--upper-quantile", type=float, default=0.995)
    parser.add_argument("--require-english", type=parse_bool, default=True)
    parser.add_argument("--topics", default="T10320,T11273,T10211")
    args = parser.parse_args()

    # Keep --help and argument-validation errors usable before the scientific
    # environment is activated. The heavy tabular dependencies are required
    # only after argparse has accepted a concrete preprocessing request.
    global pd, pq
    import pandas as pd
    import pyarrow.parquet as pq

    topic_ids = [t.strip() for t in args.topics.split(",") if t.strip()]
    unknown = [t for t in topic_ids if t not in TOPICS]
    if unknown:
        raise ValueError(f"Unknown topics: {unknown}. Known topics: {list(TOPICS)}")
    ensure_output_dirs(args.output_dir, topic_ids)
    logger = setup_logging(args.output_dir)
    logger.info("Starting separate topic filtering for %s", topic_ids)

    central_path = locate_file(args.input_dir, "rapport_selection_work_ids_with_scores.csv")
    selected, distance_source = canonicalize_scores(pd.read_csv(central_path))
    date_df = clean_year_column(read_table(locate_file(args.input_dir, "work2date_filtered.parquet")), logger=logger, context="loaded date/year table")
    doi_df = read_table(locate_file(args.input_dir, "work2doi_filtered.parquet"))
    wanted_ids = set(selected[selected["topic_id"].isin(topic_ids)]["work_id"].astype(str))
    text_df = load_texts(args.input_dir, wanted_ids, logger)
    summaries = [process_topic(t, selected, args.input_dir, args.output_dir, text_df, date_df, doi_df, args, logger, distance_source) for t in topic_ids]

    summary_df = pd.DataFrame(summaries)
    save_csv(summary_df, args.output_dir / "comparison/separate_topics_summary.csv", logger)
    write_text(
        args.output_dir / "reports/preprocessing_contract.json",
        json.dumps(
            {
                "schema_version": 1,
                "experiment": (
                    "canonical-distance-filtered"
                    if args.apply_distance_filter
                    else "no-distance-filter"
                ),
                "input_dir": str(args.input_dir.resolve()),
                "selection_source": str(central_path.resolve()),
                "topics": topic_ids,
                "upstream_topic_selection_preserved": True,
                "apply_distance_filter": args.apply_distance_filter,
                "distance_threshold": args.distance_threshold,
                "distance_threshold_active": args.apply_distance_filter,
                "min_year": args.min_year,
                "doi_required": True,
                "title_required": True,
                "text_required": True,
                "require_english": args.require_english,
                "concat_text_definition": "title + ' ' + text",
                "min_words_strictly_greater_than": args.min_words,
                "upper_word_count_quantile_per_topic": args.upper_quantile,
                "topic_summaries": summaries,
            },
            indent=2,
            ensure_ascii=False,
            default=json_default,
        )
        + "\n",
    )
    long_frames = []
    for t in topic_ids:
        df = pd.read_csv(topic_dir(args.output_dir, t) / "reports/filtering_summary.csv")
        df.insert(0, "topic_id", t)
        df.insert(1, "topic_label", TOPICS[t]["label"])
        long_frames.append(df)
    save_csv(pd.concat(long_frames, ignore_index=True), args.output_dir / "comparison/separate_topics_filtering_summary_long.csv", logger)
    save_csv(summary_df[["topic_id", "slug", "label", "final_unique_articles", "final_rows"]], args.output_dir / "comparison/separate_topics_unique_articles_counts.csv", logger)
    save_csv(summary_df[["topic_id", "slug", "label", "q995_word_threshold"]], args.output_dir / "comparison/separate_topics_wordcount_summary.csv", logger)
    save_csv(summary_df[["topic_id", "slug", "label", "year_min", "year_max"]], args.output_dir / "comparison/separate_topics_year_summary.csv", logger)
    logger.info("Separate topic filtering complete.")


if __name__ == "__main__":
    main()
