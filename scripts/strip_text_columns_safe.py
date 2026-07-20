from pathlib import Path
import time
import pandas as pd
import pyarrow.parquet as pq

RUNS_DIR = Path("outputs/runs")

# On supprime seulement les colonnes confirmées par l'audit.
DROP_COLUMNS = ["text", "concat_text"]

# Si tu veux aussi supprimer title plus tard, mets:
# DROP_COLUMNS = ["text", "concat_text", "title"]

TARGET_FILES = [
    "clusters.parquet",
    "document_trajectories.parquet",
    "outliers.parquet",
]

MIN_AGE_SECONDS = 10 * 60  # nettoyer seulement les runs terminés depuis 10 minutes

now = time.time()
cleaned_files = 0
cleaned_runs = 0
skipped_young = 0

for summary in RUNS_DIR.rglob("topic_modeling_summary.csv"):
    run_dir = summary.parent

    try:
        age = now - summary.stat().st_mtime
    except FileNotFoundError:
        continue

    if age < MIN_AGE_SECONDS:
        skipped_young += 1
        continue

    marker = run_dir / ".text_columns_stripped"

    run_cleaned = False

    for filename in TARGET_FILES:
        p = run_dir / filename
        if not p.exists():
            continue

        try:
            cols = pq.ParquetFile(p).schema_arrow.names
        except Exception as e:
            print(f"[SKIP] Cannot read schema: {p} | {e}")
            continue

        cols_to_drop = [c for c in DROP_COLUMNS if c in cols]

        if not cols_to_drop:
            continue

        print(f"[CLEAN] {p}")
        print(f"        dropping: {cols_to_drop}")

        try:
            df = pd.read_parquet(p)
            df = df.drop(columns=cols_to_drop, errors="ignore")

            tmp = p.with_suffix(p.suffix + ".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(p)

            cleaned_files += 1
            run_cleaned = True

        except Exception as e:
            print(f"[ERROR] Failed cleaning {p}: {e}")

    if run_cleaned:
        marker.write_text("text and concat_text removed\n")
        cleaned_runs += 1

print("============================================================")
print(f"Cleaned runs        : {cleaned_runs}")
print(f"Cleaned files       : {cleaned_files}")
print(f"Skipped young runs  : {skipped_young}")
print("============================================================")
