from pathlib import Path
import csv
import subprocess
import sys
import time
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

PROJECT = Path(os.environ.get("PROJECT_DIR", Path(__file__).resolve().parents[2])).resolve()
PYTHON = os.environ.get("PYTHON_BIN", sys.executable)
GRID = PROJECT / "configs" / "experiment_grid.csv"
LOG_DIR = PROJECT / "logs" / "internal_parallel3_umap20_30"
LOG_DIR.mkdir(parents=True, exist_ok=True)

MAX_WORKERS = 3

def is_done(run_output_dir: str) -> bool:
    p = Path(run_output_dir)

    possible_done_files = [
        p / "run_summary.json",
        p / "summary.json",
        p / "document_trajectories.parquet",
    ]

    return any(x.exists() and x.stat().st_size > 0 for x in possible_done_files)

def run_config(row):
    config_id = int(row["config_id"])
    run_output_dir = row["run_output_dir"]

    if is_done(run_output_dir):
        return config_id, "SKIPPED_DONE"

    out_log = LOG_DIR / f"config_{config_id:03d}.out"
    err_log = LOG_DIR / f"config_{config_id:03d}.err"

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
    env["OMP_NUM_THREADS"] = "8"
    env["OPENBLAS_NUM_THREADS"] = "8"
    env["MKL_NUM_THREADS"] = "8"
    env["NUMEXPR_NUM_THREADS"] = "8"

    with open(out_log, "w") as fo, open(err_log, "w") as fe:
        fo.write(f"Starting config {config_id}\n")
        fo.write("Command: " + " ".join(cmd) + "\n")
        fo.flush()

        start = time.time()
        proc = subprocess.run(
            cmd,
            cwd=str(PROJECT),
            stdout=fo,
            stderr=fe,
            env=env,
        )
        elapsed = time.time() - start

    if proc.returncode == 0:
        return config_id, f"OK in {elapsed/60:.1f} min"
    else:
        return config_id, f"FAILED returncode={proc.returncode}"

with open(GRID, newline="") as f:
    rows = list(csv.DictReader(f))

print("=" * 80, flush=True)
print("Internal parallel topic modeling runner", flush=True)
print(f"Total configs: {len(rows)}", flush=True)
print(f"Max workers: {MAX_WORKERS}", flush=True)
print("=" * 80, flush=True)

failed = []

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
    futures = [ex.submit(run_config, row) for row in rows]

    for fut in as_completed(futures):
        config_id, status = fut.result()
        print(f"[config {config_id:03d}] {status}", flush=True)
        if status.startswith("FAILED"):
            failed.append(config_id)

print("=" * 80, flush=True)
if failed:
    print(f"FAILED CONFIGS: {failed}", flush=True)
    raise SystemExit(1)
else:
    print("All configs completed successfully.", flush=True)
print("=" * 80, flush=True)
