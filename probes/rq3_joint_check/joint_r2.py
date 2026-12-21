"""How much of the learner-by-word interaction do the four word characteristics explain together?

Scratch probe for a manuscript decision. Reads only `data/derived/*.parquet`; writes nothing
but its own stdout. No manuscript number may be taken from here (hard rule 2).

Run: nice -n 19 uv run --no-sync python probes/rq3_joint_check/joint_r2.py
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import json
import platform
import subprocess
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

DERIVED = Path("data/derived")
FEATS = ["opc", "n_neighbours", "log_freq", "length"]
SCALES = ["log2", "level"]
N_PERM = 1000
SEED = 20261220

PREDICTIONS = """
Stated before the run. Each line names the result that would contradict the figure.
 P1  log2, dimension 1, single r: opc .249, n_neighbours .248, log_freq .005, length .256 in
     absolute value. Contradicted by any |r| that differs from naming.parquet `alignment`
     by more than 1e-9 (same quantity) or from the quoted figure by more than .0005 (rounding).
 P2  log2 R-squared, all four: dim 1 .150, dim 2 .146, dim 3 .005; dim 1 without opc .089.
     level: dim 1 .068, dim 2 .013, dim 3 .017. Contradicted by a value outside +-.0005.
 P3  Planted signal: a response built to have R-squared .300 on the four characteristics
     must be read as .300 +- .02. Otherwise the instrument is wrong and nothing below counts.
 P4  Single-word permutation floor: mean R-squared near 4 / 6308 = .00063 (analytic value for
     four unrelated predictors). Far from that, the permutation is wrong.
 P5  The claim "mostly unexplained by the four characteristics" is contradicted if (a) the
     observed R-squared does not exceed the 95th percentile of the family floor, so even the
     .15 is chance; or (b) the rotation-free share or the cross-validated curved fit puts the
     explained share above one half; or (c) the ceiling (`stability_word`) is far below 1.
"""


def r2(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """R-squared of each column of `y` on the columns of `x`, intercept included."""
    q, _ = np.linalg.qr(x - x.mean(0))
    yc = y - y.mean(0)
    return np.square(q.T @ yc).sum(0) / np.square(yc).sum(0)


def family_block_perms(family: np.ndarray, rng: np.random.Generator, n: int) -> np.ndarray:
    """`n` orderings of the words in which whole families trade places.

    A family can only take the place of a family of the same size, so the blocks stay
    intact; the order of words inside a family is drawn at random as well.
    """
    codes, _ = pd.factorize(family)
    members = [np.flatnonzero(codes == c) for c in range(codes.max() + 1)]
    by_size: dict[int, list[np.ndarray]] = {}
    for m in members:
        by_size.setdefault(len(m), []).append(m)
    out = np.empty((n, len(family)), dtype=np.int64)
    for i in range(n):
        for size, fams in by_size.items():
            block = np.stack(fams)
            src = rng.permuted(block[rng.permutation(len(block))], axis=1)
            out[i, block.ravel()] = src.ravel()
        del size
    return out


def floor(stat, perms: np.ndarray) -> np.ndarray:
    return np.stack([stat(p) for p in perms])


def describe(obs: np.ndarray, null: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "observed": obs,
            "floor_mean": null.mean(0),
            "floor_p95": np.quantile(null, 0.95, axis=0),
            "floor_max": null.max(0),
            "p": (1 + (null >= obs).sum(0)) / (1 + len(null)),
        }
    )


def quadratic(x: np.ndarray) -> np.ndarray:
    cols = [x, x**2] + [(x[:, i] * x[:, j])[:, None] for i, j in combinations(range(x.shape[1]), 2)]
    return np.column_stack(cols)


def cv_r2(y: np.ndarray, x: np.ndarray, family: np.ndarray, rng, expand=None, folds=5) -> float:
    """Out-of-family R-squared: whole families held out, scaling learned on the training folds."""
    codes, _ = pd.factorize(family)
    fold_of_family = rng.permutation(codes.max() + 1) % folds
    fold = fold_of_family[codes]
    sse = sst = 0.0
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = x[tr].mean(0), x[tr].std(0)
        sd = np.where(sd == 0, 1.0, sd)
        ztr, zte = (x[tr] - mu) / sd, (x[te] - mu) / sd
        if expand is not None:
            ztr, zte = expand(ztr), expand(zte)
        a = np.column_stack([np.ones(tr.sum()), ztr])
        coef = np.linalg.lstsq(a, y[tr], rcond=None)[0]
        pred = np.column_stack([np.ones(te.sum()), zte]) @ coef
        sse += np.square(y[te] - pred).sum()
        sst += np.square(y[te] - y[tr].mean()).sum()
    return 1 - sse / sst


def cubic(x: np.ndarray) -> np.ndarray:
    """Every product of the columns up to the third degree: 34 terms for four columns."""
    k = x.shape[1]
    cols = [x[:, [i]] for i in range(k)]
    cols += [(x[:, i] * x[:, j])[:, None] for i in range(k) for j in range(i, k)]
    cols += [(x[:, i] * x[:, j] * x[:, m])[:, None] for i in range(k) for j in range(i, k) for m in range(j, k)]
    return np.column_stack(cols)


def decile_dummies(x: np.ndarray) -> np.ndarray:
    """Each column cut at its deciles and coded as indicators: an additive fit of any shape.

    The cuts use the characteristics only, never the word scores, so taking them from all
    words does not leak the held-out response.
    """
    out = []
    for j in range(x.shape[1]):
        edges = np.unique(np.quantile(x[:, j], np.linspace(0.1, 0.9, 9)))
        bins = np.searchsorted(edges, x[:, j], side="right")
        out.append(np.eye(len(edges) + 1)[bins][:, 1:])
    return np.column_stack(out)


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    print(PREDICTIONS)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--short"], capture_output=True, text=True).stdout
    print("CONDITIONS")
    print(" commit", sha, "| untracked or changed:", dirty.replace("\n", "; ") or "none")
    print(" python", platform.python_version(), "numpy", np.__version__, "pandas", pd.__version__)
    print(" threads 4, float64, CPU, seed", SEED, ", permutations", N_PERM)
    for t in ("loadings", "words", "naming", "spectrum", "interaction", "variance"):
        prov = json.loads((DERIVED / f"{t}.parquet.prov.json").read_text())
        print(f" {t}.parquet made at {prov['git_sha']} dirty={prov['dirty']} rows={prov['rows']}")

    words = pd.read_parquet(DERIVED / "words.parquet")
    core = words[words.role == "core"].set_index("word").sort_index()
    loadings = pd.read_parquet(DERIVED / "loadings.parquet")
    naming = pd.read_parquet(DERIVED / "naming.parquet")
    spectrum = pd.read_parquet(DERIVED / "spectrum.parquet")
    inter = pd.read_parquet(DERIVED / "interaction.parquet")
    variance = pd.read_parquet(DERIVED / "variance.parquet")

    x = core[FEATS].to_numpy(float)
    family = core["family"].to_numpy()
    n = len(core)
    print(f"\n core words {n}, families {pd.unique(family).size}, missing values {int(np.isnan(x).sum())}")

    rng = np.random.default_rng(SEED)
    word_perms = np.stack([rng.permutation(n) for _ in range(N_PERM)])
    fam_perms = family_block_perms(family, rng, N_PERM)
    moved = (fam_perms != np.arange(n)).mean()
    codes, _ = pd.factorize(family)
    kept = all(pd.unique(codes[p][codes == codes[0]]).size == 1 for p in fam_perms[:50])
    print(f" family permutation: {moved:.3f} of words moved per ordering; family 0 stays whole: {kept}")

    print("\nP3 PLANTED SIGNAL (instrument check)")
    z = (x - x.mean(0)) / x.std(0)
    signal = z @ np.array([0.5, -0.3, 0.2, 0.4])
    for target in (0.0, 0.05, 0.30):
        noise = rng.standard_normal(n)
        noise -= np.column_stack([np.ones(n), z]) @ np.linalg.lstsq(np.column_stack([np.ones(n), z]), noise, rcond=None)[0]
        y = np.sqrt(target) * signal / signal.std() + np.sqrt(1 - target) * noise / noise.std()
        y_free = np.sqrt(target) * signal / signal.std() + np.sqrt(1 - target) * rng.standard_normal(n)
        print(f"  built R2 {target:.2f}: read {r2(y[:, None], x)[0]:.4f} (exact construction), "
              f"{r2(y_free[:, None], x)[0]:.4f} (free noise), cross-validated {cv_r2(y_free, x, family, rng):.4f}")

    for scale in SCALES:
        print("\n" + "=" * 100 + f"\nSCALE {scale}\n" + "=" * 100)
        lw = loadings[(loadings.scale == scale) & (loadings.side == "word") & (loadings.component <= 3)]
        y = lw.pivot(index="label", columns="component", values="loading").loc[core.index].to_numpy(float)
        assert y.shape == (n, 3) and not np.isnan(y).any()

        print("\nSTEP 1  single correlations with dimension 1, against naming.parquet `alignment`")
        nm = naming[(naming.scale == scale) & (naming.side == "word") & (naming.component == 1)].set_index("feature")
        rows = []
        for j, f in enumerate(FEATS):
            r = np.corrcoef(x[:, j], y[:, 0])[0, 1]
            rows.append({"characteristic": f, "r": r, "abs_r": abs(r), "table_alignment": nm.loc[f, "alignment"],
                         "difference": abs(r) - nm.loc[f, "alignment"]})
        step1 = pd.DataFrame(rows)
        print(step1.to_string(index=False, float_format=lambda v: f"{v:.10f}"))
        worst = step1.difference.abs().max()
        print(f"  largest difference {worst:.2e}")
        if worst > 1e-9:
            print("  STOP: the single correlations do not reproduce the table. Nothing below is reported.")
            return

        print("\nSTEP 2  R-squared of the word scores on the four characteristics (6,309 core words)")
        obs_all, obs_noopc = r2(y, x), r2(y, x[:, 1:])
        sp = spectrum[(spectrum.scale == scale) & (spectrum.component <= 3)].set_index("component")
        print(pd.DataFrame({"all_four": obs_all, "without_opc": obs_noopc, "gain_from_opc": obs_all - obs_noopc,
                            "variance_share_of_dim": sp.variance_share.to_numpy(),
                            "STEP4_ceiling_stability_word": sp.stability_word.to_numpy()},
                           index=[1, 2, 3]).rename_axis("dimension").to_string())

        print("\nSTEP 3  chance floors for the all-four R-squared, 1,000 orderings each")
        print(" (a) whole families trade places, words kept at word level")
        print(describe(obs_all, floor(lambda p: r2(y[p], x), fam_perms)).set_axis([1, 2, 3]).to_string())
        print(" (b) single words permuted (analytic mean 4/6308 = %.5f)" % (4 / (n - 1)))
        print(describe(obs_all, floor(lambda p: r2(y[p], x), word_perms)).set_axis([1, 2, 3]).to_string())
        fam_codes, _ = pd.factorize(family)
        gy = pd.DataFrame(y).groupby(fam_codes).mean().to_numpy()
        gx = pd.DataFrame(x).groupby(fam_codes).mean().to_numpy()
        g_perms = np.stack([rng.permutation(len(gy)) for _ in range(N_PERM)])
        print(f" (c) the project's way (`naming.shuffle_test`): {len(gy)} family means, families shuffled")
        print(describe(r2(gy, gx), floor(lambda p: r2(gy[p], gx), g_perms)).set_axis([1, 2, 3]).to_string())
        print(" without opc, floor (a)")
        print(describe(obs_noopc, floor(lambda p: r2(y[p], x[:, 1:]), fam_perms)).set_axis([1, 2, 3]).to_string())

        print("\nSTEP 5  rotation-free: share of the whole interaction sum of squares in the span of the characteristics")
        h = inter[inter.scale == scale].pivot(index="config", columns="word", values="h")[core.index].to_numpy(float)
        v = variance[variance.scale == scale].set_index("statistic").value
        total = np.square(h).sum()
        print(f"  table of interaction effects {h.shape}; sum of squares {total:.4f} (variance.parquet {v.sum_squares_h:.4f}); "
              f"largest row mean {abs(h.mean(1)).max():.1e}, largest column mean {abs(h.mean(0)).max():.1e}")
        q_all, _ = np.linalg.qr(x - x.mean(0))
        q_opc = (x[:, 0] - x[:, 0].mean()) / np.linalg.norm(x[:, 0] - x[:, 0].mean())
        opc_table = naming[(naming.scale == scale) & (naming.side == "word") & (naming.feature == "opc")].projected_sum_squares.iloc[0]
        print(f"  instrument check, opc alone: {np.square(h @ q_opc).sum():.6f} against `projected_sum_squares` {opc_table:.6f}")

        def share(p, q=q_all):
            return np.array([np.square(h[:, p] @ q).sum() / total])

        ident = np.arange(n)
        proj = share(ident)[0] * total
        chance_in_span = v.sum_squares_null_mean * q_all.shape[1] / (n - 1)
        print(f"  in the span of all four: {proj:.4f} of {total:.4f} = {proj / total:.4f}")
        print(f"  chance part expected in a 4-dimensional span: {chance_in_span:.4f} "
              f"(sum_squares_null_mean {v.sum_squares_null_mean:.4f} x 4 / {n - 1}, assumes chance is spread evenly over words)")
        print(f"  share of the systematic sum of squares: ({proj:.4f} - {chance_in_span:.4f}) / "
              f"({total:.4f} - {v.sum_squares_null_mean:.4f}) = "
              f"{(proj - chance_in_span) / (total - v.sum_squares_null_mean):.4f}")
        q3, _ = np.linalg.qr(x[:, 1:] - x[:, 1:].mean(0))
        print(f"  without opc: {share(ident, q3)[0]:.4f}")
        print("  floor, whole families trade places")
        print(describe(share(ident), floor(share, fam_perms)).to_string(index=False))
        print("  floor, single words permuted")
        print(describe(share(ident), floor(share, word_perms)).to_string(index=False))
        u, s, vt = np.linalg.svd(h, full_matrices=False)
        h3 = (u[:, :3] * s[:3]) @ vt[:3]
        print(f"  the same share within the three kept dimensions only: {np.square(h3 @ q_all).sum() / np.square(h3).sum():.4f} "
              f"(they hold {np.square(h3).sum() / total:.4f} of the sum of squares); "
              f"per learner: " + " ".join(f"{a:.3f}" for a in np.square(h @ q_all).sum(1) / np.square(h).sum(1)))

        print("\nSTEP 6  dimension 1: does a straight-line fit understate? Whole families held out, 5 folds, 10 divisions")
        y1 = y[:, 0]
        dummies = decile_dummies(x)
        fits = {
            "straight lines (4 terms)": (x, None),
            "with squares and products (14 terms)": (x, quadratic),
            "all products to the third degree (34 terms, extra)": (x, cubic),
            f"each characteristic cut at its deciles ({dummies.shape[1]} terms, extra)": (dummies, None),
        }
        rows = {}
        for name, (design, expand) in fits.items():
            scores = [cv_r2(y1, design, family, np.random.default_rng(SEED + rep), expand) for rep in range(10)]
            zs = (design - design.mean(0)) / design.std(0)
            rows[name] = {"in_sample": r2(y1[:, None], expand(zs) if expand else design)[0],
                          "cv_median": np.median(scores), "cv_min": min(scores), "cv_max": max(scores)}
        print(pd.DataFrame(rows).T.to_string())

        print("\nSTEP 7  dimension 1 and overall word difficulty (`beta`)")
        beta = inter[inter.scale == scale].groupby("word").beta.first().loc[core.index].to_numpy(float)
        print(f"  beta: sd {beta.std():.4f}; r with dimension 1 {np.corrcoef(beta, y1)[0, 1]:.4f} "
              f"(spectrum.parquet align_beta {sp.align_beta.iloc[0]:.4f})")
        with_beta = np.column_stack([beta, x])
        print(pd.Series({
            "word difficulty alone": r2(y1[:, None], beta[:, None])[0],
            "four characteristics alone": obs_all[0],
            "word difficulty plus four characteristics": r2(y1[:, None], with_beta)[0],
            "four characteristics, of what word difficulty leaves":
                (r2(y1[:, None], with_beta)[0] - r2(y1[:, None], beta[:, None])[0]) / (1 - r2(y1[:, None], beta[:, None])[0]),
            "word difficulty itself on the four characteristics": r2(beta[:, None], x)[0],
        }).to_string())


if __name__ == "__main__":
    main()
