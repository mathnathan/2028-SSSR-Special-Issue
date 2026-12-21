"""Scratch: do the sub-word norms add to dimension 1 once overall word difficulty is in the fit?

Run from the repo root with -I and the type-consistency CSV as the only argument.
"""
import sys
sys.path.insert(0, "probes/rq3_joint_check")
import numpy as np, pandas as pd
from chee_ladder import read_norms, summaries, held_out, FOUR, FACTOR, DERIVED

words = pd.read_parquet(DERIVED + "words.parquet"); core = words[words.role == "core"].set_index("word").sort_index()
norms = read_norms(sys.argv[1]).drop_duplicates("word").set_index("word"); core = core[core.index.isin(norms.index)]
ff = summaries(norms.loc[core.index], "ff").to_numpy(); four = core[FOUR].to_numpy(float)
fam, _ = pd.factorize(core.family.to_numpy())
L = pd.read_parquet(DERIVED + "loadings.parquet"); I = pd.read_parquet(DERIVED + "interaction.parquet")
for scale in ("level", "log2"):
    y = L[(L.scale == scale) & (L.side == "word") & (L.component == 1)].set_index("label").loading.loc[core.index].to_numpy(float)
    b = I[I.scale == scale].groupby("word").beta.first().loc[core.index].to_numpy(float)
    b = np.column_stack([b, b**2, b**3])
    rows = {"word difficulty (curved)": b, "word difficulty + four": np.column_stack([b, four]),
            "word difficulty + four + feedforward norms": np.column_stack([b, four, ff]),
            "word difficulty itself on four + feedforward norms": None}
    out = {k: held_out(y, x, fam) for k, x in rows.items() if x is not None}
    out["word difficulty itself on the four"] = held_out(b[:, 0], four, fam)
    out["word difficulty itself on four + feedforward norms"] = held_out(b[:, 0], np.column_stack([four, ff]), fam)
    print(scale, {k: round(v, 3) for k, v in out.items()})
