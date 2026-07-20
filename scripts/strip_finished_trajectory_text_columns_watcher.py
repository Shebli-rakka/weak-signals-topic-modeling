from pathlib import Path
import time
import os
import pandas as pd
import pyarrow.parquet as pq

PROJECT = Path("/home/shebli/Shebli_STAGE/09_new_data_topic_analysis/01_FILTERING_TOP3_TOPICS_DISTANCE/03_SEPARATE_TOPIC_MODELING")
GRID = PROJECT / "configs" / "experiment_grid.csv"
LOG_DIR = PROJECT / "logs"
LOG_DIR.mkdir(exist_ok=True)

DROP_COLS = {"text", "concat_text", "abstract", "full_text", "body"}
MIN_AGE_SECONDS = 10 * 60
SLEEP_SECONDS = 5 * 60

def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def file_age_seconds(p: Path) -> float:
    return time.time() - p.stat().st_mtime

def is_stable(p: Path, wait_seconds: int = 5) -> bool:
    try:
        size1 = p.stat().st_size
        mtime1 = p.stat().st_mtime
        time.sleep(wait_seconds)
        size2 = p.stat().st_size
        mtime2 = p.stat().st_mtime
        return size1 == size2 and mtime1 == mtime2
    except FileNotFoundError:
        return False

def strip_file(p: Path) -> str:
    if not p.exists() or p.stat().st_size == 0:
        return "missing_or_empty"

    if file_age_seconds(p) < MIN_AGE_SECONDS:
        return "too_recent"

    if not is_stable(p):
        return "not_stable"

    try:
        schema = pq.read_schema(p)
        cols = list(schema.names)
    except Exception as e:
        return f"schema_error: {e}"

    drop = [c for c in cols if c in DROP_COLS]
    if not drop:
        return "already_clean"

    keep = [c for c in cols if c not in DROP_COLS]

    tmp = p.with_suffix(".parquet.tmp")
    backup = p.with_suffix(".parquet.bak_inprogress")

    try:
        table = pq.read_table(p, columns=keep)
        pq.write_table(table, tmp, compression="snappy")

        # Atomic-ish replacement: keep backup only during replacement
        os.replace(p, backup)
        os.replace(tmp, p)
        backup.unlink(missing_ok=True)

        return f"cleaned dropped={drop}"
    except Exception as e:
        try:
            if tmp.exists():
                tmp.unlink()
            if backup.exists() and not p.exists():
                os.replace(backup, p)
        except Exception:
            pass
        return f"clean_error: {e}"

def main():
    grid = pd.read_csv(GRID)
    total = len(grid)

    log("=" * 80)
    log("Started trajectory text-column cleaner watcher")
    log(f"Total configs in grid: {total}")
    log(f"Minimum file age before cleaning: {MIN_AGE_SECONDS} seconds")
    log("=" * 80)

    cleaned_or_clean = set()

    while True:
        done = 0
        cleaned_now = 0
        waiting_recent = 0
        missing = 0
        errors = 0

        for _, r in grid.iterrows():
            config_id = int(r["config_id"])
            run_dir = Path(r["run_output_dir"])
            traj = run_dir / "document_trajectories.parquet"

            if not traj.exists():
                missing += 1
                continue

            done += 1

            status = strip_file(traj)

            if status.startswith("cleaned"):
                cleaned_now += 1
                cleaned_or_clean.add(config_id)
                log(f"config {config_id:03d}: {status}")
            elif status == "already_clean":
                cleaned_or_clean.add(config_id)
            elif status == "too_recent":
                waiting_recent += 1
            elif "error" in status:
                errors += 1
                log(f"config {config_id:03d}: {status}")

        log(
            f"status: done_files={done}/{total}, "
            f"cleaned_or_already_clean={len(cleaned_or_clean)}/{total}, "
            f"cleaned_now={cleaned_now}, too_recent={waiting_recent}, "
            f"missing={missing}, errors={errors}"
        )

        if len(cleaned_or_clean) >= total:
            log("All trajectory files are cleaned. Exiting.")
            break

        time.sleep(SLEEP_SECONDS)

if __name__ == "__main__":
    main()
