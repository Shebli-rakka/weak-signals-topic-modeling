from pathlib import Path
from collections import defaultdict
import pyarrow.parquet as pq
import pandas as pd

RUNS_DIR = Path("outputs/runs")
REPORT_DIR = Path("outputs/reports")
REPORT_DIR.mkdir(parents=True, exist_ok=True)

parquet_files = list(RUNS_DIR.rglob("*.parquet"))

print("Parquet files found:", len(parquet_files))
print()

by_filetype = defaultdict(set)
rows = []

for p in parquet_files:
    try:
        pf = pq.ParquetFile(p)
        cols = pf.schema_arrow.names
        filetype = p.name

        for c in cols:
            by_filetype[filetype].add(c)

        # column compressed sizes from parquet metadata
        sizes = defaultdict(lambda: {"compressed": 0, "uncompressed": 0})
        md = pf.metadata

        for rg_i in range(md.num_row_groups):
            rg = md.row_group(rg_i)
            for col_i in range(rg.num_columns):
                col = rg.column(col_i)
                name = col.path_in_schema
                sizes[name]["compressed"] += col.total_compressed_size or 0
                sizes[name]["uncompressed"] += col.total_uncompressed_size or 0

        for c in cols:
            rows.append({
                "file_path": str(p),
                "file_type": filetype,
                "column": c,
                "compressed_MB": sizes[c]["compressed"] / 1024**2,
                "uncompressed_MB": sizes[c]["uncompressed"] / 1024**2,
            })

    except Exception as e:
        print("[ERROR]", p, e)

print("============================================================")
print("UNIQUE COLUMNS BY FILE TYPE")
print("============================================================")

for filetype in sorted(by_filetype):
    print()
    print(f"### {filetype}")
    for c in sorted(by_filetype[filetype]):
        print(" -", c)

df = pd.DataFrame(rows)

if len(df) > 0:
    agg = (
        df.groupby(["file_type", "column"], as_index=False)
          [["compressed_MB", "uncompressed_MB"]]
          .sum()
          .sort_values(["compressed_MB"], ascending=False)
    )

    out_csv = REPORT_DIR / "output_columns_audit.csv"
    agg.to_csv(out_csv, index=False)

    print()
    print("============================================================")
    print("TOP HEAVIEST COLUMNS OVER ALL COMPLETED RUNS")
    print("============================================================")
    print(agg.head(50).to_string(index=False))

    print()
    print("============================================================")
    print("POSSIBLE TEXT/TITLE COLUMNS")
    print("============================================================")

    keywords = ["text", "title", "abstract", "content", "body", "concat", "clean"]
    mask = agg["column"].str.lower().apply(lambda x: any(k in x for k in keywords))
    suspicious = agg[mask].sort_values("compressed_MB", ascending=False)

    if len(suspicious) == 0:
        print("No obvious text/title columns found.")
    else:
        print(suspicious.to_string(index=False))

    print()
    print("CSV saved to:", out_csv)
