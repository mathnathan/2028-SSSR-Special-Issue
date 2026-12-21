"""Exploratory: which further word properties account for the word scores of each dimension?

Scratch. One run, straight-line fits, in-sample R-squared on 6,309 core words. The chance
floor for a handful of unrelated predictors is about .001 to .003 (joint_r2.out, step 3).
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "4"
import numpy as np, pandas as pd

D = "data/derived/"
W = pd.read_parquet(D + "words.parquet"); L = pd.read_parquet(D + "loadings.parquet")
I = pd.read_parquet(D + "interaction.parquet"); N = pd.read_parquet(D + "neighbours.parquet")
core = W[W.role == "core"].set_index("word").sort_index()
bg_fam = W[W.role == "background"].family.value_counts()
n0 = N[N.background_words == 0].set_index("word").loc[core.index]
n1 = N[N.background_words == 4174].set_index("word").loc[core.index]

def col(*a): return np.column_stack(a).astype(float)
def filled(s): return col(s.fillna(0), s.isna())

sets = {
    "four characteristics": core[["opc", "n_neighbours", "log_freq", "length"]].to_numpy(float),
    "sound form (phonemes, letters minus phonemes)": col(core.n_phonemes, core.length - core.n_phonemes),
    "presentations per pass (copies)": col(core.copies),
    "relatives among background words": col(np.log1p(core.family.map(bg_fam).fillna(0)), core.family.map(bg_fam).fillna(0) > 0,
                                             core.family.map(core.family.value_counts())),
    "trained neighbours without background words": col(*[np.log1p(n0[f"n_trained_{k}"]) for k in (1, 2, 3)]),
    "neighbours gained from background words": col(*[np.log1p(n1[f"n_trained_{k}"]) - np.log1p(n0[f"n_trained_{k}"]) for k in (1, 2, 3)],
                                                    (n0.n_trained_1 == 0) & (n1.n_trained_1 > 0)),
    "consistency among trained words, both sets": np.column_stack([filled(n0[f"opc_trained_{k}"]) for k in (1, 2, 3)]
                                                                  + [filled(n1[f"opc_trained_{k}"]) for k in (1, 2, 3)]),
}
def r2(y, x):
    x = x[:, x.std(0) > 0]; q, _ = np.linalg.qr(x - x.mean(0)); yc = y - y.mean(0)
    return np.square(q.T @ yc).sum(0) / np.square(yc).sum(0)

for scale in ("log2", "level"):
    y = L[(L.scale == scale) & (L.side == "word") & (L.component <= 3)].pivot(index="label", columns="component", values="loading").loc[core.index].to_numpy(float)
    beta = I[I.scale == scale].groupby("word").beta.first().loc[core.index].to_numpy(float)
    b = (beta - beta.mean()) / beta.std()
    s = dict(sets); s["overall word difficulty, straight line"] = col(b); s["overall word difficulty, curved (to 4th degree)"] = col(b, b**2, b**3, b**4)
    base = s["four characteristics"]
    rows = {k: np.concatenate([r2(y, x), r2(y, np.column_stack([base, x])) - r2(y, base)]) for k, x in s.items()}
    everything = np.column_stack(list(s.values()))
    rows["everything above"] = np.concatenate([r2(y, everything), r2(y, everything) - r2(y, base)])
    no_beta = np.column_stack([x for k, x in s.items() if "difficulty" not in k])
    rows["everything but word difficulty"] = np.concatenate([r2(y, no_beta), r2(y, no_beta) - r2(y, base)])
    print(f"\n{scale}: R-squared alone (dimensions 1-3), then gain over the four characteristics (dimensions 1-3)")
    print(pd.DataFrame(rows, index=["alone 1", "alone 2", "alone 3", "gain 1", "gain 2", "gain 3"]).T.round(3).to_string())
