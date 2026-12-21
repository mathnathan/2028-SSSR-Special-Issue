"""Do published sub-word consistency norms account for the word scores of the three dimensions?

Scratch probe; nothing here may reach the manuscript (hard rule 2). The norms are Chee, Chow,
Yap & Goh (2020), Behavior Research Methods 52, 2535-2555, supplementary file converted to
CSV by LibreOffice. Their measures (paper, pp. 2536-2541): for each syllable, type consistency
= friends / (friends + enemies) of the opening consonants (O), vowel (N), closing consonants
(C), opening consonants plus vowel (ON) and rime (R), counted within the same syllable
position, spelling-to-sound (feedforward) and sound-to-spelling (feedback); the composite is
the mean over a word's syllables and is given for multisyllabic words only. 1 is fully
consistent, the opposite direction to the project's `opc`.

Run from the repo root:
  nice -n 19 uv run --no-sync python -I probes/rq3_joint_check/chee_ladder.py \
      "probes/rq3_joint_check/chee_norms/norms-Type Consistency.csv" \
      "probes/rq3_joint_check/chee_norms/norms-Token Consistency.csv"
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "4"

import subprocess
import sys

import numpy as np
import pandas as pd

DERIVED = "data/derived/"
UNITS = ["O", "N", "C", "ON", "R"]
UNIT_NAME = {"O": "opening consonants", "N": "vowel", "C": "closing consonants",
             "ON": "opening consonants + vowel", "R": "rime (vowel + closing consonants)"}
FOUR = ["opc", "n_neighbours", "log_freq", "length"]
FACTOR = {1: "b4174", 2: "e4", 3: "d4"}

PREDICTIONS = """
Stated before the run.
 C1 Positive control. More consistent words should be acquired earlier, so feedforward
    consistency must correlate NEGATIVELY with overall word difficulty, and negatively with
    the project's `opc` (a distance). A positive or null correlation means the merge or the
    reading of the file is wrong, and nothing below counts.
 C2 Chance. With whole families held out, pure-chance scores must give R-squared near or
    below zero for every predictor set used.
 H1 Worth pursuing if, on the relative acquisition point, adding the sub-word measures to
    the four characteristics raises held-out R-squared by 5 points or more on dimension 1
    (from about .07 to .12 or more), or lifts dimension 2 or 3 above .05. Not worth pursuing
    in this published form if the gain is under 2 points on every dimension.
 H2 If small units carry the pattern, the vowel or the rime should correlate with the word
    scores more strongly than the whole-word measure (`opc`: .10 with dimension 1 on the
    relative acquisition point, .25 on the acquisition point).
 H3 The learners were trained from print to sound only, so feedforward measures should do
    at least as well as feedback measures. Feedback clearly ahead would be a surprise.
"""


def read_norms(path: str) -> pd.DataFrame:
    raw = pd.read_csv(path, header=None, skiprows=3, keep_default_na=False, na_values=[""], dtype={0: str})
    names = ["word", "norm_length", "norm_phonemes", "norm_syllables"]
    for direction in ("ff", "fb"):
        for block in [f"s{i}" for i in range(1, 9)] + ["comp"]:
            names += [f"{direction}_{block}_{u}" for u in UNITS]
    assert raw.shape[1] == len(names), (raw.shape, len(names))
    raw.columns = names
    raw["word"] = raw["word"].str.lower()
    return raw


def summaries(norms: pd.DataFrame, direction: str) -> pd.DataFrame:
    """One value per word and unit: first syllable, mean over syllables, least consistent, last."""
    out = {}
    for u in UNITS:
        per_syll = norms[[f"{direction}_s{i}_{u}" for i in range(1, 9)]].to_numpy(float)
        out[f"{direction}_first_{u}"] = per_syll[:, 0]
        out[f"{direction}_mean_{u}"] = np.nanmean(per_syll, axis=1)
        out[f"{direction}_min_{u}"] = np.nanmin(per_syll, axis=1)
        last = (~np.isnan(per_syll)).sum(1) - 1
        out[f"{direction}_last_{u}"] = per_syll[np.arange(len(per_syll)), last]
    return pd.DataFrame(out, index=norms.index)


def cv_r2(y, x, fam, seed, lam=0.0, folds=5):
    fold = (np.random.default_rng(seed).permutation(fam.max() + 1) % folds)[fam]
    sse = sst = 0.0
    for k in range(folds):
        tr, te = fold != k, fold == k
        mu, sd = x[tr].mean(0), x[tr].std(0)
        sd[sd == 0] = 1
        a, b, ym = (x[tr] - mu) / sd, (x[te] - mu) / sd, y[tr].mean()
        coef = np.linalg.solve(a.T @ a + (lam + 1e-8) * np.eye(a.shape[1]), a.T @ (y[tr] - ym))
        sse += np.square(y[te] - ym - b @ coef).sum()
        sst += np.square(y[te] - ym).sum()
    return 1 - sse / sst


def held_out(y, x, fam):
    return float(np.median([cv_r2(y, x, fam, s) for s in (1, 2, 3, 4, 5)]))


def main(type_csv: str, token_csv: str) -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(PREDICTIONS)
    sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    print(f"CONDITIONS commit {sha}; numpy {np.__version__}, pandas {pd.__version__}; CPU, float64, 4 threads; "
          f"5 folds of whole families, 5 divisions, median\n norms: {type_csv}")

    words = pd.read_parquet(DERIVED + "words.parquet")
    core = words[words.role == "core"].set_index("word").sort_index()
    loadings = pd.read_parquet(DERIVED + "loadings.parquet")
    inter = pd.read_parquet(DERIVED + "interaction.parquet")
    norms = read_norms(type_csv)
    token = read_norms(token_csv)
    print(f"\nCOVERAGE norms file: {len(norms)} rows, {norms.word.nunique()} distinct words; "
          f"syllables 1..8 counts {norms.norm_syllables.value_counts().sort_index().to_dict()}")
    norms = norms.drop_duplicates("word").set_index("word")
    token = token.drop_duplicates("word").set_index("word")
    have = core.index.isin(norms.index)
    print(f" core words {len(core)}; in the norms {have.sum()} ({have.mean():.1%}); missing examples: "
          + " ".join(core.index[~have][:25]))
    miss, kept = core[~have], core[have]
    print(" missing vs kept, means: " + "; ".join(f"{c} {miss[c].mean():.2f} vs {kept[c].mean():.2f}" for c in FOUR))
    core = kept
    nm = norms.loc[core.index]
    print(f" letters agree with the project for {(nm.norm_length.to_numpy() == core.length.to_numpy()).mean():.1%} of words; "
          f"phoneme counts agree for {(nm.norm_phonemes.to_numpy() == core.n_phonemes.to_numpy()).mean():.1%} "
          f"(different pronunciation sources); syllables in the kept words: "
          f"{nm.norm_syllables.value_counts().sort_index().to_dict()}")
    comp_ok = np.allclose(summaries(nm, "ff")["ff_mean_R"][nm.norm_syllables > 1], nm.ff_comp_R[nm.norm_syllables > 1], equal_nan=True)
    print(f" my mean over syllables reproduces the file's composite for multisyllabic words: {comp_ok}")

    ff, fb = summaries(nm, "ff"), summaries(nm, "fb")
    ff_token = summaries(token.loc[core.index], "ff")
    print(f" type against token, feedforward mean rime: r = {np.corrcoef(ff.ff_mean_R, ff_token.ff_mean_R)[0, 1]:.3f}")
    fam, _ = pd.factorize(core.family.to_numpy())
    four = core[FOUR].to_numpy(float)
    mono = (nm.norm_syllables == 1).to_numpy()

    sets = {
        "four characteristics": four,
        "feedforward, first syllable (5)": ff.filter(like="_first_").to_numpy(),
        "feedforward, mean over syllables (5)": ff.filter(like="_mean_").to_numpy(),
        "feedforward, all summaries (20)": ff.to_numpy(),
        "feedback, all summaries (20)": fb.to_numpy(),
        "four + feedforward (24)": np.column_stack([four, ff.to_numpy()]),
        "four + feedback (24)": np.column_stack([four, fb.to_numpy()]),
        "four + feedforward + feedback (44)": np.column_stack([four, ff.to_numpy(), fb.to_numpy()]),
        "four + syllable count": np.column_stack([four, nm.norm_syllables.to_numpy(float)]),
    }
    rng = np.random.default_rng(11)
    noise = rng.standard_normal(len(core))
    print("\nC2 CHANCE: held-out R-squared for pure-chance scores: "
          + "; ".join(f"{k} {held_out(noise, x, fam):.3f}" for k, x in sets.items()))

    for scale, label in (("level", "RELATIVE ACQUISITION POINT (`level`)"), ("log2", "ACQUISITION POINT (`log2`)")):
        print("\n" + "=" * 110 + f"\n{label}\n" + "=" * 110)
        cols = []
        for k in (1, 2, 3):
            lw = loadings[(loadings.scale == scale) & (loadings.side == "learner") & (loadings.component == k)].set_index("label").loading
            ww = loadings[(loadings.scale == scale) & (loadings.side == "word") & (loadings.component == k)].set_index("label").loading
            has = lw.index.str.contains(FACTOR[k])
            cols.append(ww.loc[core.index].to_numpy(float) * np.sign(lw[has].mean() - lw[~has].mean()))
        y = np.column_stack(cols)
        beta = inter[inter.scale == scale].groupby("word").beta.first().loc[core.index].to_numpy(float)

        def r(a, b):
            return np.corrcoef(a, b)[0, 1]

        print("\nC1 POSITIVE CONTROL: feedforward consistency with overall word difficulty and with `opc`")
        print(pd.DataFrame({f"{s} {UNIT_NAME[u]}": {"r with word difficulty": r(ff[f"ff_{s}_{u}"], beta),
                                                     "r with opc": r(ff[f"ff_{s}_{u}"], core.opc)}
                            for s in ("first", "mean", "min") for u in ("N", "R")}).T.round(3).to_string())
        print(f"  for scale: opc with word difficulty r = {r(core.opc, beta):.3f}")

        print("\nSINGLE CORRELATIONS with the word scores. Positive score = relatively harder with background "
              "words (dim 1), four encoder layers (dim 2), four decoder layers (dim 3).\n"
              "Consistency is high when consistent, so a negative r means inconsistent words are relatively harder.")
        rows = {}
        for direction, table in (("feedforward", ff), ("feedback", fb)):
            for s in ("first", "mean", "min", "last"):
                for u in UNITS:
                    v = table[f"{direction[:1]}{'f' if direction == 'feedforward' else 'b'}_{s}_{u}"]
                    rows[f"{direction} {s:5s} {UNIT_NAME[u]}"] = [r(v, y[:, j]) for j in range(3)]
        rows["whole word: opc (a distance; sign reversed here)"] = [-r(core.opc, y[:, j]) for j in range(3)]
        single = pd.DataFrame(rows, index=["dim 1", "dim 2", "dim 3"]).T
        print(single.round(3).to_string())

        print("\nLADDER (H2): strongest |r| at each unit size, feedforward, any summary")
        ladder = {}
        for u in UNITS:
            sub = single[single.index.str.startswith("feedforward") & single.index.str.endswith(UNIT_NAME[u])].abs()
            ladder[UNIT_NAME[u]] = sub.max()
        ladder["whole word (opc, neighbours one letter away)"] = single.loc["whole word: opc (a distance; sign reversed here)"].abs()
        print(pd.DataFrame(ladder).T.round(3).to_string())

        print("\nHELD-OUT R-SQUARED (H1, H3), whole families held out")
        table = pd.DataFrame({k: [held_out(y[:, j], x, fam) for j in range(3)] for k, x in sets.items()},
                             index=["dim 1", "dim 2", "dim 3"]).T
        table.loc["GAIN of feedforward over the four"] = table.loc["four + feedforward (24)"] - table.loc["four characteristics"]
        table.loc["GAIN of feedback over the four"] = table.loc["four + feedback (24)"] - table.loc["four characteristics"]
        print(table.round(3).to_string())

        print(f"\nONE-SYLLABLE WORDS ONLY ({mono.sum()} words), where the units are cleanest")
        fam_m, _ = pd.factorize(core.family.to_numpy()[mono])
        first_ff, first_fb = ff.filter(like="_first_").to_numpy()[mono], fb.filter(like="_first_").to_numpy()[mono]
        mono_sets = {"four characteristics": four[mono], "feedforward units (5)": first_ff, "feedback units (5)": first_fb,
                     "four + feedforward (9)": np.column_stack([four[mono], first_ff]),
                     "four + feedforward + feedback (14)": np.column_stack([four[mono], first_ff, first_fb])}
        print(pd.DataFrame({k: [held_out(y[mono, j], x, fam_m) for j in range(3)] for k, x in mono_sets.items()},
                           index=["dim 1", "dim 2", "dim 3"]).T.round(3).to_string())
        print("  single r, one-syllable words, feedforward: "
              + "; ".join(f"{UNIT_NAME[u]} " + "/".join(f"{r(ff[f'ff_first_{u}'][mono], y[mono, j]):+.2f}" for j in range(3)) for u in UNITS))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
