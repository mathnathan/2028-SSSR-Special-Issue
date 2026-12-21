"""The acquisition point has two ingredients: the first correct reading, and the time a word
was read wrongly after that. Which ingredient carries the learner-by-word pattern, how
reliable is each, and how well do the standard characteristics explain each?

Scratch (hard rule 2). Stated before the run: if the unexplained pattern lives in the later
misreadings, the characteristics will explain the first-correct effects clearly better than
the later-misreading effects (by .10 or more), with both reliable (.80 or more).
"""
import sys
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, "probes/rq3_joint_check")
from exhaustive_fit import held_out
from analytic_limits import interaction

OUT, D = "probes/rq3_joint_check/", "data/derived/"
acq = pd.read_parquet(D + "acquisition.parquet", columns=["config", "seed", "word", "acquisition_point", "first_correct", "flips"])
configs = ["e2d2", "e2d4", "e4d2", "e4d4", "e2d2b4174", "e2d4b4174", "e4d2b4174", "e4d4b4174"]
words = np.sort(acq.word.unique()); acq = acq.sort_values(["config", "seed", "word"])
n_l, n_w = 8, len(words); n_s = len(acq) // (n_l * n_w)
cube = lambda col: np.stack([acq.loc[acq.config == c, col].to_numpy(float).reshape(n_s, n_w) for c in configs])
a, f, flips = cube("acquisition_point"), cube("first_correct"), cube("flips")
later = a - f
print(f"later misreading (acquisition point minus first correct, in doublings): mean {later.mean():.3f}, sd {later.std():.3f}, zero in {np.mean(later == 0):.3%}; "
      f"r(first correct, later) over all records {np.corrcoef(f.ravel(), later.ravel())[0, 1]:.3f}; mean changes between right and wrong per word {flips.mean():.1f}")
rank = lambda x: np.apply_along_axis(rankdata, 2, x) / n_w
b = np.array([1 if "b4174" in c else -1 for c in configs]); e = np.array([1 if "e4" in c else -1 for c in configs]); d = np.array([1 if "d4" in c else -1 for c in configs])
C = np.array([b, e, d]) / np.sqrt(8); names = ["background words", "encoder layers", "decoder layers"]
table = pd.read_parquet(OUT + "predictors.parquet").loc[words]; meta = pd.read_csv(OUT + "predictors_blocks.csv")
fam, _ = pd.factorize(table.family.to_numpy()); X = table[meta.characteristic].to_numpy(float)[:, ~meta.block.str.startswith(("8", "9")).to_numpy()]
beta = lambda x: x.mean(1).mean(0) - x.mean()
rng = np.random.default_rng(1)

def reliability(x):
    rs = []
    for _ in range(20):
        o = np.array([rng.permutation(n_s) for _ in range(n_l)])
        h1 = C @ interaction(np.stack([x[i, o[i, : n_s // 2]].mean(0) for i in range(n_l)])); h2 = C @ interaction(np.stack([x[i, o[i, n_s // 2:]].mean(0) for i in range(n_l)]))
        rs.append([np.corrcoef(h1[k], h2[k])[0, 1] for k in range(3)])
    r = np.mean(rs, 0); return 2 * r / (1 + r)

for label, parts in (("RELATIVE (rank within run)", {"acquisition point": rank(a), "first correct reading": rank(f), "later misreading": rank(later)}),
                     ("LOG2 SCALE", {"acquisition point": a, "first correct reading": f, "later misreading": later})):
    print("\n" + label)
    eff = {k: C @ interaction(v.mean(1)) for k, v in parts.items()}
    rows = {}
    for k, v in parts.items():
        rel = reliability(v)
        for j, nm in enumerate(names):
            rows[f"{k} | {nm}"] = {"interaction SS in this contrast": float(np.square(eff[k][j]).sum()), "reliability": rel[j],
                                   "R2 flexible, standard characteristics": held_out(eff[k][j], X, fam, "boost", 2),
                                   "r with overall difficulty of the same part": float(np.corrcoef(eff[k][j], beta(v))[0, 1]),
                                   "r with acquisition-point effects": float(np.corrcoef(eff[k][j], eff["acquisition point"][j])[0, 1])}
    print(pd.DataFrame(rows).T.round(3).to_string())
    print("  r between first-correct effects and later-misreading effects: " + "; ".join(f"{nm} {np.corrcoef(eff['first correct reading'][j], eff['later misreading'][j])[0, 1]:+.2f}" for j, nm in enumerate(names)))
