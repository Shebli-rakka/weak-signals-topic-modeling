from pathlib import Path
import time
import pyarrow.parquet as pq

RUNS_DIR = Path("outputs/runs")

DROP_COLUMNS = {"text", "concat_text"}

TARGET_FILES = {
    "clusters.parquet",
    "document_trajectories.parquet",
    "outliers.parquet",
}

MIN_AGE_SECONDS = 20 * 60

now = time.time()
cleaned_files = 0
skipped_young = 0
skipped_clean = 0
errors = 0

for summary in RUNS_DIR.rglob("topic_modeling_summary.csv"):
    run_dir = summary.parent

    try:
        age = now - summary.stat().st_mtime
    except FileNotFoundError:
        continue

    if age < MIN_AGE_SECONDS:
        skipped_young += 1
        continue

    for filename in TARGET_FILES:
        p = run_dir / filename
        if not p.exists():
            continue

        tmp = p.with_suffix(p.suffix + ".tmp")

        try:
            if tmp.exists():
                tmp.unlink()

            pf = pq.ParquetFile(p)
            cols = pf.schema_arrow.names

            cols_to_drop = [c for c in cols if c in DROP_COLUMNS]

            if not cols_to_drop:
                skipped_clean += 1
                continue

            keep_cols = [c for c in cols if c not in DROP_COLUMNS]

            print(f"[CLEAN] {p}")
            print(f"        dropping: {cols_to_drop}")

            table = pq.read_table(p, columns=keep_cols)
            pq.write_table(table, tmp, compression="snappy")
            tmp.replace(p)

            cleaned_files += 1

        except Exception as e:
            errors += 1
            print(f"[ERROR] {p}: {e}")
            try:
                if tmp.exists():
                    tmp.unlink()
            except Exception:
                pass

print("============================================================")
print(f"Cleaned files      : {cleaned_files}")
print(f"Already clean      : {skipped_clean}")
print(f"Skipped young runs : {skipped_young}")
print(f"Errors             : {errors}")
print("============================================================")
