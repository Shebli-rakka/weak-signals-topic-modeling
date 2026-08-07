from pathlib import Path
import os
import sys
import pandas as pd
import subprocess
import re
import shutil
import time

PROJECT = Path(os.environ.get("PROJECT_DIR", Path(__file__).resolve().parents[2])).resolve()
PYTHON = os.environ.get("PYTHON_BIN", sys.executable)

GRID = PROJECT / "configs" / "experiment_grid.csv"
BACKUP = PROJECT / "configs" / f"experiment_grid.backup_before_align03_quick_{time.strftime('%Y%m%d_%H%M%S')}.csv"
FULL_GRID = PROJECT / "configs" / "experiment_grid_all_dims_540_for_align03_template.csv"
QUICK_GRID = PROJECT / "configs" / "experiment_grid_align03_quick.csv"

BUILD_SCRIPT = PROJECT / "scripts" / "pipeline" / "build_experiment_grid.py"
TMP_BUILD = PROJECT / "scripts" / "experiments" / "_tmp_build_experiment_grid_all_dims.py"

# Quick sensitivity test:
# 3 datasets × 2 representative strong models × 3 dims × mcs=10 = 18 configs
TARGETS = {
    "T10211_drug_discovery": [
        "qwen3_embedding_0_6b",
        "multilingual_e5_large",
    ],
    "T10320_neural_networks": [
        "all_mpnet_base_v2",
        "qwen3_embedding_0_6b",
    ],
    "T11273_gnn": [
        "qwen3_embedding_0_6b",
        "snowflake_arctic_embed_l_v2",
    ],
}

DIMS = [5, 10, 20]
MCS = 10
BASE_ALIGN = "0p5"
NEW_ALIGN_FLOAT = 0.3
NEW_ALIGN_STR = "0p3"

def update_path_to_align03(path_value: str, dim: int) -> str:
    p = Path(str(path_value))
    new_name = f"d{dim}_align{NEW_ALIGN_STR}_mcs{MCS}"
    return str(p.parent / new_name)

def main():
    print("=" * 80)
    print("Preparing quick align=0.3 sensitivity test")
    print("=" * 80)

    if GRID.exists():
        shutil.copy2(GRID, BACKUP)
        print(f"Backed up current grid to: {BACKUP}")

    # Build a temporary all-dims grid [2,5,10,20,30] to select templates
    s = BUILD_SCRIPT.read_text()
    s = re.sub(r"UMAP_DIMS\s*=\s*\[[^\]]+\]", "UMAP_DIMS = [2, 5, 10, 20, 30]", s)
    TMP_BUILD.write_text(s)

    print("Building temporary full grid with UMAP_DIMS = [2, 5, 10, 20, 30] ...")
    try:
        subprocess.run(
            [PYTHON, str(TMP_BUILD)],
            cwd=PROJECT,
            check=True,
        )
    finally:
        TMP_BUILD.unlink(missing_ok=True)

    df = pd.read_csv(GRID)
    print(f"Full grid rows: {len(df)}")
    shutil.copy2(GRID, FULL_GRID)
    print(f"Saved full grid template to: {FULL_GRID}")

    if "run_output_dir" not in df.columns:
        raise RuntimeError("Column 'run_output_dir' not found in configs/experiment_grid.csv")

    selected = []
    missing = []

    for topic, models in TARGETS.items():
        for model in models:
            for dim in DIMS:
                wanted_name = f"d{dim}_align{BASE_ALIGN}_mcs{MCS}"

                hits = []
                for _, row in df.iterrows():
                    p = Path(str(row["run_output_dir"]))
                    parts = set(p.parts)
                    if topic in parts and model in parts and p.name == wanted_name:
                        hits.append(row)

                if not hits:
                    missing.append((topic, model, dim, wanted_name))
                    continue

                r = hits[0].copy()
                r["config_id"] = len(selected)

                # Update alignment columns if they exist
                for col in ["alignment_threshold", "align_threshold", "topic_alignment_threshold"]:
                    if col in r.index:
                        r[col] = NEW_ALIGN_FLOAT

                # Update run output dir
                r["run_output_dir"] = update_path_to_align03(r["run_output_dir"], dim)

                # Update run name / output name columns if they exist
                for col in ["run_name", "output_name", "output_subdir", "run_id"]:
                    if col in r.index and isinstance(r[col], str):
                        r[col] = re.sub(r"d\d+_align0p[57]_mcs\d+", f"d{dim}_align{NEW_ALIGN_STR}_mcs{MCS}", r[col])

                selected.append(r)

    if missing:
        print("\nWARNING: Missing templates:")
        for item in missing:
            print("  ", item)

    quick = pd.DataFrame(selected)
    if quick.empty:
        raise RuntimeError("No quick configs selected. Check topic/model names.")

    quick.to_csv(QUICK_GRID, index=False)
    quick.to_csv(GRID, index=False)

    print("\nQuick align=0.3 grid written to:")
    print(f"  {QUICK_GRID}")
    print("Also replaced active grid:")
    print(f"  {GRID}")
    print(f"\nSelected configs: {len(quick)}")
    print(quick[["config_id", "run_output_dir"]].to_string(index=False))

    print("\nNext step:")
    print("  sbatch slurm/run_align03_quick_internal3.slurm")
    print("\nAfter the test, you can restore the previous grid with:")
    print(f"  cp {BACKUP} configs/experiment_grid.csv")

if __name__ == "__main__":
    main()
