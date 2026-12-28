"""Dump the small derived tables whole and the schema of the large ones.

Reads data/derived/*.parquet only. Run from the repo root:
OMP_NUM_THREADS=1 nice -n 19 uv run --no-sync python <this> > a01_dump_tables.out
"""
import json
from pathlib import Path

import pandas as pd

pd.set_option("display.max_rows", 2000, "display.width", 250, "display.max_columns", 60,
              "display.max_colwidth", 60, "display.float_format", lambda v: f"{v:.6g}")
D = Path("data/derived")
for name in ["summary", "variance", "spectrum", "naming", "recovery", "pilot"]:
    t = pd.read_parquet(D / f"{name}.parquet")
    prov = json.loads((D / f"{name}.parquet.prov.json").read_text())
    print(f"\n===== {name}  rows={len(t)}  git_sha={prov['git_sha']} dirty={prov['dirty']} ts={prov['timestamp']} notes={json.dumps(prov.get('notes'))[:600]}")
    print(t.to_string())
for name in ["words", "runs", "design", "acquisition", "interaction", "loadings", "denoised", "neighbours"]:
    t = pd.read_parquet(D / f"{name}.parquet")
    prov = json.loads((D / f"{name}.parquet.prov.json").read_text())
    print(f"\n===== {name}  rows={len(t)}  git_sha={prov['git_sha']} dirty={prov['dirty']} ts={prov['timestamp']} notes={json.dumps(prov.get('notes'))[:1500]}")
    print(t.dtypes.to_string())
    print(t.head(6).to_string())
