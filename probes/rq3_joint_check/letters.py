"""Exploratory: do the particular letters and letter pairs in a word account for its word scores?

Scratch. R-squared with whole morphological families held out (5 folds, 3 divisions, median).
Ridge penalty chosen on the same folds from a short grid, so the letter-pair figures lean
slightly high; the planted check below bounds that.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "4"
import numpy as np, pandas as pd
from collections import Counter

D = "data/derived/"
W = pd.read_parquet(D + "words.parquet"); L = pd.read_parquet(D + "loadings.parquet")
core = W[W.role == "core"].set_index("word").sort_index()
words = list(core.index); n = len(words); fam, _ = pd.factorize(core.family.to_numpy())
four = core[["opc", "n_neighbours", "log_freq", "length"]].to_numpy(float)
abc = "abcdefghijklmnopqrstuvwxyz"
letters = np.array([[w.count(c) for c in abc] for w in words], float)
first = np.array([[w[0] == c for c in abc] for w in words], float)
pairs_of = [Counter(("^" + w + "$")[i:i + 2] for i in range(len(w) + 1)) for w in words]
keep = [p for p, c in Counter(p for d in pairs_of for p in d).items() if c >= 20]
pairs = np.array([[d.get(p, 0) for p in keep] for d in pairs_of], float)
print(f"{n} core words; 26 letter counts, 26 first letters, {len(keep)} letter pairs in 20 or more words (word edges included)")

def cv(y, x, lam, seed):
    fold = (np.random.default_rng(seed).permutation(fam.max() + 1) % 5)[fam]; sse = sst = 0.0
    for k in range(5):
        tr, te = fold != k, fold == k
        mu, sd = x[tr].mean(0), x[tr].std(0); sd[sd == 0] = 1
        a, b = (x[tr] - mu) / sd, (x[te] - mu) / sd; ym = y[tr].mean()
        coef = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ (y[tr] - ym))
        sse += np.square(y[te] - ym - b @ coef).sum(); sst += np.square(y[te] - ym).sum()
    return 1 - sse / sst

def best(y, x, grid=(0.0,)):
    return max(np.median([cv(y, x, lam, s) for s in (1, 2, 3)]) for lam in grid)

sets = {"four characteristics": (four, (0.0,)),
        "letters in the word (26 counts)": (letters, (0.0,)),
        "letters and first letter": (np.column_stack([letters, first]), (1.0,)),
        "letter pairs": (pairs, (30.0, 100.0, 300.0, 1000.0)),
        "four characteristics and letter pairs": (np.column_stack([four, pairs]), (30.0, 100.0, 300.0, 1000.0))}
rng = np.random.default_rng(7)
print("planted check: pure chance scores ->", {k: round(best(rng.standard_normal(n), x, g), 3) for k, (x, g) in sets.items()})
for scale in ("level", "log2"):
    y = L[(L.scale == scale) & (L.side == "word") & (L.component <= 3)].pivot(index="label", columns="component", values="loading").loc[core.index].to_numpy(float)
    print(f"\n{scale}: R-squared, families held out")
    print(pd.DataFrame({k: [best(y[:, j], x, g) for j in range(3)] for k, (x, g) in sets.items()}, index=["dimension 1", "dimension 2", "dimension 3"]).T.round(3).to_string())
