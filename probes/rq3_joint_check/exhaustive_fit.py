"""How much of each dimension's word scores do all standard word characteristics explain together?

Scratch (hard rule 2). Reads predictors.parquet from exhaustive_build.py and the project's
derived tables. Runs in the scratch environment that holds scikit-learn:
  OMP_NUM_THREADS=4 nice -n 19 <scratch env>/bin/python -I probes/rq3_joint_check/exhaustive_fit.py
"""
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = "probes/rq3_joint_check/"
D = "data/derived/"
FACTOR = {1: "b4174", 2: "e4", 3: "d4"}
SEED = 20261220

PREDICTIONS = """
Stated before the run.
 E1 Positive control. The same characteristics and the same method must explain overall word
    difficulty well: held-out R-squared of .60 or more. (The four characteristics with the
    Chee norms gave .52 to .56.) Otherwise the predictor set is too weak to say anything.
 E2 Negative controls. Pure-chance scores, and real scores with family means dealt out at
    random, must give held-out R-squared of .02 or less under every model.
 E3 The claim under test: "the standard word characteristics leave most of the pattern
    unexplained". It is CONTRADICTED if, on the relative acquisition point, blocks 1 to 7
    (the field's standard characteristics) reach held-out R-squared of .50 or more on any
    dimension, under the straight-line or the flexible fit. Expected from earlier runs:
    about .15 to .25 on dimension 1, under .10 on dimensions 2 and 3.
 E4 If a single well-known characteristic had been overlooked, some single correlation
    would stand far above the rest (|r| of .40 or more). Expected: none above .30 on the
    relative acquisition point.
"""


def folds_by_family(fam, seed, k=5):
    return (np.random.default_rng(seed).permutation(fam.max() + 1) % k)[fam]


def ridge():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         RidgeCV(alphas=np.logspace(-1, 4.5, 12)))


def boost(seed):
    return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=20,
                                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.15,
                                         n_iter_no_change=25, random_state=seed)


def held_out(y, x, fam, model, repeats):
    scores = []
    for rep in range(repeats):
        fold = folds_by_family(fam, SEED + rep)
        sse = sst = 0.0
        for k in range(5):
            tr, te = fold != k, fold == k
            m = ridge() if model == "ridge" else boost(rep)
            m.fit(x[tr], y[tr])
            sse += np.square(y[te] - m.predict(x[te])).sum()
            sst += np.square(y[te] - y[tr].mean()).sum()
        scores.append(1 - sse / sst)
    return float(np.median(scores))


def main():
    pd.set_option("display.width", 230); pd.set_option("display.max_rows", 300); pd.set_option("display.max_colwidth", 70)
    print(PREDICTIONS)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"CONDITIONS commit {sha}; scikit-learn {sklearn.__version__}, numpy {np.__version__}, pandas {pd.__version__}; CPU, "
          f"threads {os.environ.get('OMP_NUM_THREADS')}; whole families held out, 5 folds; ridge 3 divisions, boosted trees 2; seed {SEED}")

    table = pd.read_parquet(OUT + "predictors.parquet")
    meta = pd.read_csv(OUT + "predictors_blocks.csv")
    words = table.index
    fam, _ = pd.factorize(table.family.to_numpy())
    child = table["yardstick: children's difficulty (d-ELP)"].to_numpy(float)
    X = table[meta.characteristic].to_numpy(float)
    block = meta.block.to_numpy()
    names = meta.characteristic.to_numpy()
    print(f"{X.shape[1]} characteristics, {len(words)} core words, {fam.max() + 1} families")
    print(meta.groupby("block").size().to_string())

    L = pd.read_parquet(D + "loadings.parquet"); I = pd.read_parquet(D + "interaction.parquet"); S = pd.read_parquet(D + "spectrum.parquet")
    targets, ceiling = {}, {}
    for scale, label in (("level", "relative"), ("log2", "acq. point")):
        for k in (1, 2, 3):
            lw = L[(L.scale == scale) & (L.side == "learner") & (L.component == k)].set_index("label").loading
            ww = L[(L.scale == scale) & (L.side == "word") & (L.component == k)].set_index("label").loading
            has = lw.index.str.contains(FACTOR[k])
            targets[f"{label} dim {k}"] = ww.loc[words].to_numpy(float) * np.sign(lw[has].mean() - lw[~has].mean())
            ceiling[f"{label} dim {k}"] = float(S[(S.scale == scale) & (S.component == k)].stability_word.iloc[0])
        targets[f"{label} word difficulty"] = I[I.scale == scale].groupby("word").beta.first().loc[words].to_numpy(float)
    rng = np.random.default_rng(5)
    y1 = targets["relative dim 1"]
    means = pd.Series(y1).groupby(fam).mean().to_numpy()
    targets["CONTROL pure chance"] = rng.standard_normal(len(words))
    targets["CONTROL family means dealt at random"] = means[rng.permutation(len(means))][fam] + (y1 - means[fam])
    dims = [t for t in targets if " dim " in t]

    # ---- single correlations
    def corr_all(y):
        out = np.full(X.shape[1], np.nan)
        for j in range(X.shape[1]):
            ok = np.isfinite(X[:, j])
            if ok.sum() > 100 and X[ok, j].std() > 0:
                out[j] = np.corrcoef(X[ok, j], y[ok])[0, 1]
        return out

    R = pd.DataFrame({t: corr_all(targets[t]) for t in targets}, index=names)
    canonical = ~np.isin(block, ["8 neighbours within each training set", "9 which letters and phonemes the word contains"])
    print("\nSINGLE CORRELATIONS (E4): how many characteristics reach each size, and the largest")
    summary = {}
    for t in targets:
        a = R[t].abs()
        summary[t] = {"largest |r|": a.max(), "which": a.idxmax(), "n with |r|>=.10": int((a >= .10).sum()),
                      "n with |r|>=.20": int((a >= .20).sum()), "n with |r|>=.30": int((a >= .30).sum()),
                      "largest among blocks 1-7": a[canonical].max()}
    print(pd.DataFrame(summary).T.to_string(float_format=lambda v: f"{v:.3f}"))
    floor = []
    Xi = np.where(np.isfinite(X), X, np.nanmedian(X, axis=0)); Xi = (Xi - Xi.mean(0)) / Xi.std(0)
    for _ in range(300):
        ys = means[rng.permutation(len(means))][fam] + (y1 - means[fam])
        floor.append(np.abs(Xi.T @ ((ys - ys.mean()) / ys.std()) / len(ys)).max())
    print(f"  chance floor for the LARGEST |r| among all {X.shape[1]} characteristics (families dealt at random, 300 times): "
          f"mean {np.mean(floor):.3f}, 95th percentile {np.quantile(floor, .95):.3f}")
    for t in dims:
        top = R[t].abs().sort_values(ascending=False).head(12)
        print(f"\n  twelve strongest for {t}: " + "; ".join(f"{n} {R.loc[n, t]:+.2f}" for n in top.index))
    print("\n  children's item difficulty (d-ELP), a yardstick and not a characteristic: r with each target: "
          + "; ".join(f"{t} {np.corrcoef(child[np.isfinite(child)], targets[t][np.isfinite(child)])[0, 1]:+.2f}" for t in targets))
    R.round(4).to_csv(OUT + "exhaustive_single_r.csv")

    # ---- held-out R-squared
    sets = {b: block == b for b in sorted(set(block))}
    sets["STANDARD: blocks 1 to 7"] = canonical
    sets["blocks 1 to 8 (adds neighbours within each training set)"] = block != "9 which letters and phonemes the word contains"
    sets["ALL: blocks 1 to 9"] = np.ones(len(block), bool)
    print("\nHELD-OUT R-SQUARED, straight-line fit (ridge; penalty chosen inside each training fold)")
    ridge_table = pd.DataFrame({t: {s: held_out(targets[t], X[:, m], fam, "ridge", 3) for s, m in sets.items()} for t in targets})
    ridge_table.loc["ceiling: agreement between halves"] = pd.Series(ceiling)
    print(ridge_table.T.round(3).T.to_string())
    print("\n  what each block adds to the standard set (R-squared lost when the block is left out), relative acquisition point")
    full = {t: ridge_table.loc["STANDARD: blocks 1 to 7", t] for t in dims[:3]}
    drop = {b: {t: full[t] - held_out(targets[t], X[:, canonical & (block != b)], fam, "ridge", 3) for t in dims[:3]}
            for b in sorted(set(block[canonical]))}
    print(pd.DataFrame(drop).T.round(3).to_string())

    print("\nHELD-OUT R-SQUARED, flexible fit (boosted trees: curves and interactions among characteristics)")
    big = {k: sets[k] for k in ("STANDARD: blocks 1 to 7", "blocks 1 to 8 (adds neighbours within each training set)", "ALL: blocks 1 to 9")}
    boost_table = pd.DataFrame({t: {s: held_out(targets[t], X[:, m], fam, "boost", 2) for s, m in big.items()} for t in targets})
    print(boost_table.round(3).to_string())

    knn = np.load(OUT + "knn_spelling_sound_k10.npy")
    print("\nWITH THE SIMILAR-WORDS PREDICTION ADDED (relative acquisition point; each word predicted from the ten most similar words outside its family)")
    rows = {}
    for j, t in enumerate(dims[:3]):
        rows[t] = {"similar words alone": held_out(targets[t], knn[:, [j]], fam, "ridge", 3),
                   "standard characteristics (boosted)": boost_table.loc["STANDARD: blocks 1 to 7", t],
                   "all characteristics + similar words (boosted)": held_out(targets[t], np.column_stack([X, knn[:, [j]]]), fam, "boost", 2),
                   "ceiling": ceiling[t]}
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
