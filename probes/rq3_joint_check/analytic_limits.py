"""Could the way the interaction is decomposed, scaled or measured be hiding its explanation?

Scratch (hard rule 2). Rebuilds the table of interaction effects from the per-run acquisition
points, then asks four things that do not depend on the principal components analysis.

Run: OMP_NUM_THREADS=4 nice -n 19 <scratch env>/bin/python -I probes/rq3_joint_check/analytic_limits.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, "probes/rq3_joint_check")
from exhaustive_fit import held_out

OUT = "probes/rq3_joint_check/"
D = "data/derived/"

PREDICTIONS = """
Stated before the run.
 S1 Instrument. The table of interaction effects rebuilt here from the per-run records must
    equal the project's (`interaction.parquet`) to rounding, on both measures. If not, stop.
 S2 Rotation. The learner side has exactly 7 degrees of freedom: three design factors, their
    three two-way combinations and one three-way. If the principal components analysis had
    mixed or hidden a learner contrast, the three main-effect contrasts would hold clearly
    less of the interaction sum of squares than the three retained dimensions do (.94 to .96).
 S3 Spread over dimensions. Predicting all 7 contrasts and adding up gives a figure that no
    rotation can change. If characteristics were spread across dimensions in a way that hid
    them, this total would be far above the weighted average of the per-dimension figures
    (about .25 on the relative acquisition point). Expected: about .25.
 S4 Extreme words. If a few words with very large scores dominated, the fit to ranked scores
    would differ from the fit to raw scores by more than .10.
 S5 Reliability on the R-squared scale. If the ceiling quoted so far (agreement between
    halves, a congruence coefficient) overstated what is explainable, the reliability of each
    contrast's word effects, from random halves of the runs, would be far below .90.
 S6 The measure. The acquisition point adds, to the first correct reading, the time a word
    was later read wrongly. If that later instability carried the pattern, word effects built
    from the first correct reading alone would correlate weakly (under .50) with those from
    the acquisition point.
"""


def interaction(cell):
    return cell - cell.mean(1, keepdims=True) - cell.mean(0, keepdims=True) + cell.mean()


def main():
    pd.set_option("display.width", 220)
    print(PREDICTIONS)
    acq = pd.read_parquet(D + "acquisition.parquet", columns=["config", "seed", "word", "acquisition_point", "first_correct"])
    configs = ["e2d2", "e2d4", "e4d2", "e4d4", "e2d2b4174", "e2d4b4174", "e4d2b4174", "e4d4b4174"]
    words = np.sort(acq.word.unique())
    acq = acq.sort_values(["config", "seed", "word"])
    n_l, n_w = len(configs), len(words)
    n_s = len(acq) // (n_l * n_w)

    def cube(col):
        out = np.empty((n_l, n_s, n_w))
        for i, c in enumerate(configs):
            out[i] = acq.loc[acq.config == c, col].to_numpy(float).reshape(n_s, n_w)
        return out

    a = cube("acquisition_point"); f = cube("first_correct")
    print(f"{n_l} learners x {n_s} runs x {n_w} words; first correct reading missing in {np.isnan(f).mean():.4%} of records")
    rank = lambda x: np.apply_along_axis(rankdata, 2, x) / n_w
    measures = {"relative (rank within run)": rank(a), "acquisition point (log2)": a}
    first = {"relative (rank within run)": rank(f), "acquisition point (log2)": f}

    I = pd.read_parquet(D + "interaction.parquet")
    for name, scale in (("relative (rank within run)", "level"), ("acquisition point (log2)", "log2")):
        ref = I[I.scale == scale].pivot(index="config", columns="word", values="h").loc[configs, words].to_numpy(float)
        mine = interaction(measures[name].mean(1))
        print(f"S1 {name}: largest difference from the project's table {np.abs(mine - ref).max():.2e} "
              f"(largest effect {np.abs(ref).max():.3f}); r = {np.corrcoef(mine.ravel(), ref.ravel())[0, 1]:.6f}")

    b = np.array([1 if "b4174" in c else -1 for c in configs]); e = np.array([1 if "e4" in c else -1 for c in configs]); d = np.array([1 if "d4" in c else -1 for c in configs])
    contrasts = {"background words": b, "encoder layers": e, "decoder layers": d, "background x encoder": b * e,
                 "background x decoder": b * d, "encoder x decoder": e * d, "all three": b * e * d}
    C = np.array(list(contrasts.values())) / np.sqrt(n_l)

    table = pd.read_parquet(OUT + "predictors.parquet").loc[words]
    meta = pd.read_csv(OUT + "predictors_blocks.csv")
    fam, _ = pd.factorize(table.family.to_numpy())
    standard = ~meta.block.str.startswith(("8", "9")).to_numpy()
    X = table[meta.characteristic].to_numpy(float)[:, standard]
    S = pd.read_parquet(D + "spectrum.parquet")
    rng = np.random.default_rng(20261220)

    for name, cubeA in measures.items():
        print("\n" + "=" * 100 + f"\n{name}\n" + "=" * 100)
        H = interaction(cubeA.mean(1))
        effects = C @ H
        share = np.square(effects).sum(1) / np.square(H).sum()
        rel = []
        for _ in range(20):
            order = np.array([rng.permutation(n_s) for _ in range(n_l)])
            h1 = C @ interaction(np.stack([cubeA[i, order[i, : n_s // 2]].mean(0) for i in range(n_l)]))
            h2 = C @ interaction(np.stack([cubeA[i, order[i, n_s // 2:]].mean(0) for i in range(n_l)]))
            rel.append([np.corrcoef(h1[k], h2[k])[0, 1] for k in range(7)])
        r_half = np.mean(rel, 0)
        reliability = 2 * r_half / (1 + r_half)
        Hf = interaction(first[name].mean(1)); ef = C @ Hf
        with_first = [np.corrcoef(effects[k], ef[k])[0, 1] for k in range(7)]
        kurt = [float(((x - x.mean()) ** 4).mean() / x.var() ** 2) for x in effects]
        top1 = [float(np.sort(np.square(x - x.mean()))[-n_w // 100:].sum() / np.square(x - x.mean()).sum()) for x in effects]
        out = pd.DataFrame({"share of interaction SS": share, "r between halves of runs": r_half, "reliability of full (S5)": reliability,
                            "r with first-correct effects (S6)": with_first, "kurtosis (normal = 3)": kurt, "SS held by top 1% of words": top1},
                           index=list(contrasts))
        scale = "level" if name.startswith("relative") else "log2"
        kept = S[(S.scale == scale) & (S.component <= 3)].variance_share.sum()
        print(out.round(3).to_string())
        print(f"S2 three main-effect contrasts hold {share[:3].sum():.3f}; the three retained dimensions hold {kept:.3f} of the systematic part "
              f"({np.square(np.linalg.svd(H, compute_uv=False)[:3]).sum() / np.square(H).sum():.3f} of the whole table)")
        print(f"   interaction built from the first correct reading alone: sum of squares {np.square(Hf).sum():.2f} against {np.square(H).sum():.2f}")

        ridge = np.array([held_out(effects[k], X, fam, "ridge", 2) for k in range(7)])
        boosted = np.array([held_out(effects[k], X, fam, "boost", 2) for k in range(7)])
        ranked = np.array([held_out(rankdata(effects[k]) / n_w, X, fam, "boost", 2) if k < 3 else np.nan for k in range(7)])
        fit = pd.DataFrame({"straight-line fit": ridge, "flexible fit": boosted, "flexible fit to ranked scores (S4)": ranked,
                            "reliability": reliability}, index=list(contrasts))
        print("\nheld-out R-squared of each contrast's word effects on the 172 standard characteristics")
        print(fit.round(3).to_string())
        print(f"S3 rotation-free total, share of the whole interaction explained: straight-line {np.sum(share * ridge):.3f}, "
              f"flexible {np.sum(share * boosted):.3f}; share of the reliable part (flexible): "
              f"{np.sum(share * boosted) / np.sum(share * reliability):.3f}")


if __name__ == "__main__":
    main()
