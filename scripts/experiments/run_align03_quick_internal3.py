from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import subprocess
import sys
import time
import os
import pandas as pd
import pyarrow.parquet as pq

PROJECT = Path(os.environ.get("PROJECT_DIR", Path(__file__).resolve().parents[2])).resolve()
PYTHON = os.environ.get("PYTHON_BIN", sys.executable)
GRID = PROJECT / "configs" / "experiment_grid.csv"
LOG_DIR = PROJECT / "logs" / "align03_quick_internal3"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = 3
DROP_COLS = {"text", "concat_text", "abstract", "full_text", "body"}

def log(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)

def is_done(run_dir: Path) -> bool:
    possible = [
        run_dir / "topic_modeling_summary.csv",
        run_dir / "summary.json",
        run_dir / "document_trajectories.parquet",
    ]
    return any(p.exists() and p.stat().st_size > 0 for p in possible)

def strip_heavy_text_columns(run_dir: Path):
    p = run_dir / "document_trajectories.parquet"
    if not p.exists() or p.stat().st_size == 0:
        return "no trajectory file"

    schema = pq.read_schema(p)
    cols = list(schema.names)
    drop = [c for c in cols if c in DROP_COLS]

    if not drop:
        return "already clean"

    keep = [c for c in cols if c not in DROP_COLS]
    tmp = p.with_suffix(".parquet.tmp")

    table = pq.read_table(p, columns=keep)
    pq.write_table(table, tmp, compression="snappy")
    os.replace(tmp, p)

    return f"dropped {drop}"

def run_config(row):
    config_id = int(row["config_id"])
    run_dir = Path(str(row["run_output_dir"]))

    out_log = LOG_DIR / f"config_{config_id:03d}.out"
    err_log = LOG_DIR / f"config_{config_id:03d}.err"

    if is_done(run_dir):
        clean_status = strip_heavy_text_columns(run_dir)
        return config_id, "SKIPPED_DONE", clean_status, 0.0

    cmd = [
        PYTHON,
        str(
            PROJECT
            / "scripts"
            / "pipeline"
            / "run_topic_modeling_config.py"
        ),
        "--config-id",
        str(config_id),
    ]

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"
    env["NUMEXPR_NUM_THREADS"] = "1"

    start = time.time()

    with open(out_log, "w") as fo, open(err_log, "w") as fe:
        proc = subprocess.run(cmd, cwd=PROJECT, stdout=fo, stderr=fe, env=env)

    elapsed = time.time() - start

    if proc.returncode != 0:
        return config_id, f"FAILED returncode={proc.returncode}", "not cleaned", elapsed

    clean_status = strip_heavy_text_columns(run_dir)
    return config_id, "OK", clean_status, elapsed

def main():
    grid = pd.read_csv(GRID)

    log("=" * 80)
    log("Quick align=0.3 internal runner")
    log(f"Configs: {len(grid)}")
    log(f"Workers: {MAX_WORKERS}")
    log("=" * 80)

    failed = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futures = [ex.submit(run_config, row) for _, row in grid.iterrows()]

        for fut in as_completed(futures):
            config_id, status, clean_status, elapsed = fut.result()
            log(f"[config {config_id:03d}] {status} in {elapsed/60:.1f} min | clean: {clean_status}")
            if status.startswith("FAILED"):
                failed.append(config_id)

    log("=" * 80)

    if failed:
        log(f"FAILED configs: {failed}")
        raise SystemExit(1)

    log("All quick align=0.3 configs completed successfully.")
    log("=" * 80)

if __name__ == "__main__":
    main()
