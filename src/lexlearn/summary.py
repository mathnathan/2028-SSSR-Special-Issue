"""What the article reads off the stage tables (outline, Stages 4 and 5b).

The stage tables hold every cell, every loading and every test. A few numbers the article
reports are not a cell of any of them. This module computes those from the stage tables and
from nothing else, so that each has a row in a table with a sidecar:

* **How the cell means split** (:func:`variance_shares`): the share of their variance that
  is learner pace, word difficulty and interaction.
* **How large the interaction is beside one run's noise** (:func:`interaction_size`): its
  root mean square over cells, and the reliability one seed alone would give.
* **How a feature lines up with the leading components taken together**
  (:func:`space_cosine`). A single component can turn inside the plane it shares with a
  neighbour of similar size, and one feature is then split between two rows of the `naming`
  table. Its cosine with the whole space does not move when they turn.
* **Whether the learner side of that space is the design itself** (:func:`design_overlap`):
  the learners' loadings on the leading components against the options the design varies,
  judged against every other way of handing the options to the learners.
* **Which way the pre-specified link points** (:func:`contrast`): a direct look at `H-hat`,
  with no component in it. For each word, the learners at the upper level of an option
  against those at the lower, set beside the pre-specified word feature.
* **Whether that link follows what the learners trained on** (:func:`trained_shift`).
  Learners that read more train on more of each core word's spelling neighbours. For the
  words that gained neighbours, does the contrast between the two levels of exposure rise
  with the change in how consistent the trained neighbourhood is? This one is exploratory:
  no test of it was fixed in advance.

**Everything here is a description of `H-hat`, never of difficulty** (hard rule 8). Each
number is taken after the learner's own pace and the word's own difficulty are out.

**The leading components are as many as the design has options.** Eight learners leave
seven centred directions, and the retention rule keeps past the true rank
(`lexlearn.structure.retained_rank`). Set against all seven, any three options overlap in
full, so the space tested is the first `k` components for a design that varies `k` options.

numpy at import. pandas is imported inside the function that needs it. No torch.
"""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Final

import numpy as np

from lexlearn import LexlearnError
from lexlearn.naming import centred_unit
from lexlearn.schemas import SCALES
from lexlearn.words import CONFIRMATORY, FEATURES

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "EXPOSURE",
    "STATISTICS",
    "contrast",
    "design_overlap",
    "interaction_size",
    "space_cosine",
    "summarise",
    "trained_shift",
    "variance_shares",
]

#: Every statistic :func:`summarise` can write to the `summary` table.
#:
#: ============================  ======================================================
#: ``share_alpha``               share of the cell means' variance that is learner pace
#: ``share_beta``                the share that is word difficulty
#: ``share_h``                   the share that is `H-hat`. The three sum to 1
#: ``interaction_rms``           root mean square of the real interaction over the cells
#: ``reliability_one_seed``      the reliability one seed a learner would give
#: ``space_components``          `k`: how many leading components make the space
#: ``space_cosine_<feature>``    cosine of a word feature, or a learner option, with it
#: ``design_overlap``            how far the learner side of the space is the design: 0 to `k`
#: ``design_overlap_chance``     its mean over every ordering of the learners
#: ``design_overlap_next``       the largest value among the orderings that fall short of it
#: ``design_overlap_p``          the share of orderings that reach it
#: ``design_orderings``          how many orderings were tried
#: ``contrast_r_<option>``       correlation over words of the option's contrast with the
#:                               pre-specified feature
#: ``contrast_top_<option>``     the contrast's mean over the words in the feature's top quarter
#: ``shift_words_gained``        core words with more trained one-edit neighbours at the upper
#:                               level of exposure than at the lower
#: ``shift_words_first``         those among them with none at the lower level
#: ``shift_words_tested``        the rest: words that had a neighbour and gained more
#: ``shift_first``               the exposure contrast's mean over the first kind
#: ``shift_slope``               over the tested words, the slope of the exposure contrast on
#:                               the change in trained one-edit consistency
#: ``shift_slope_p``             its two-sided p against shuffles of that change over the words
#: ``shift_slope_held``          the same slope with the pool's consistency, the word's copies
#:                               and its length held fixed
#: ============================  ======================================================
#:
#: `<feature>` is each name in `lexlearn.words.FEATURES` and each option the design varies.
#: `<option>` is each option with exactly two levels. The space and design rows are written
#: only for a look that kept `k` components or more. The `shift` rows are written when the
#: design varies exposure at two levels and the `neighbours` table holds both.
STATISTICS: Final[tuple[str, ...]] = (
    "share_alpha",
    "share_beta",
    "share_h",
    "interaction_rms",
    "reliability_one_seed",
    "space_components",
    "space_cosine_<feature>",
    "design_overlap",
    "design_overlap_chance",
    "design_overlap_next",
    "design_overlap_p",
    "design_orderings",
    "contrast_r_<option>",
    "contrast_top_<option>",
    "shift_words_gained",
    "shift_words_first",
    "shift_words_tested",
    "shift_first",
    "shift_slope",
    "shift_slope_p",
    "shift_slope_held",
)

#: The learner option that changes what a learner trains on, and the key of the `neighbours`
#: table: how many background words a learner reads beyond the core.
EXPOSURE: Final[str] = "background_words"

#: With this many orderings of the learners or fewer, :func:`design_overlap` tries every
#: one. The same bound as `lexlearn.naming.shuffle_test`: eight learners have 40,320.
_ENUMERATE: Final[int] = 50_000

#: Orderings scored at a time. Bounds memory, changes no number.
_BLOCK: Final[int] = 4096

#: The share of words that counts as the top of a feature in :func:`contrast`.
_TOP: Final[float] = 0.25


def variance_shares(cell_mean: np.ndarray) -> dict[str, float]:
    """How the variance of an `(L, W)` table of cell means splits three ways.

    The four parts of a double-centred table stand at right angles, so their sums of squares
    add: the squared departures of the cells from the grand mean are `W` times the squared
    learner effects, plus `L` times the squared word effects, plus the sum of squares of `H-hat`.
    Each share is one of those over their sum.

    `share_h` is the share of `H-hat`, the noise that survives averaging included. Read it
    beside `reliability`, which says how much of `H-hat` is real.

    `ValueError` when every cell holds one value: nothing varies, and a share of nothing is
    not a number.
    """
    from lexlearn.variance import double_centre, sum_squares

    table = np.asarray(cell_mean, dtype=np.float64)
    parts = double_centre(table)
    n_learners, n_words = table.shape
    pieces = {
        "share_alpha": n_words * float(parts.alpha @ parts.alpha),
        "share_beta": n_learners * float(parts.beta @ parts.beta),
        "share_h": sum_squares(parts.h),
    }
    total = sum(pieces.values())
    if total <= 0.0:
        raise ValueError("the cell means do not vary, so their variance has no shares")
    return {name: value / total for name, value in pieces.items()}


def interaction_size(
    sum_squares_h: float, noise_sum_squares: float, n_learners: int, n_words: int, n_seeds: int
) -> dict[str, float]:
    """The typical size of the real interaction in one cell, and what one seed would show.

    * `interaction_rms`: `sqrt((sum_squares_h - noise_sum_squares) / (L * W))`, in the units of the
      look. The sum of squares of `H-hat` is the real interaction's plus the noise's, on average,
      so the difference estimates the real part. Floored at 0: with no real interaction the
      difference scatters around zero, and a size cannot be negative.
    * `reliability_one_seed`: the reliability of an `H-hat` built from one seed a learner.
      One seed carries `S` times the noise sum of squares of a mean of `S`, and the same real
      interaction: `real / (real + S * noise_sum_squares)`. This is the Spearman-Brown formula
      read backwards. Not floored, as `lexlearn.variance.reliability` is not.

    `noise_sum_squares` is the mean sum of squares of the seed-split nulls, `sum_squares_null_mean`
    in the `variance` table.
    """
    real = sum_squares_h - noise_sum_squares
    one_seed = real + n_seeds * noise_sum_squares
    if one_seed <= 0.0:
        raise ValueError(
            "the sum of squares is zero: an array of one repeated value has no reliability"
        )
    return {
        "interaction_rms": math.sqrt(max(real, 0.0) / (n_learners * n_words)),
        "reliability_one_seed": real / one_seed,
    }


def _basis(vectors: np.ndarray) -> np.ndarray:
    """Unit columns at right angles that span the columns of `vectors`, each centred first.

    `LexlearnError` when the columns do not stand apart: two options that only ever change
    together span one direction, and a space counted as two would overstate every overlap.
    """
    centred = np.asarray(vectors, dtype=np.float64)
    centred = centred - centred.mean(axis=0)
    q, r = np.linalg.qr(centred)
    scale = np.abs(np.diag(r))
    if centred.shape[1] > len(centred) - 1 or scale.min() <= 1e-9 * max(scale.max(), 1e-300):
        raise LexlearnError(
            f"{centred.shape[1]} columns over {len(centred)} units do not span "
            f"{centred.shape[1]} centred directions: one is constant, or a combination of others"
        )
    return q


def space_cosine(loadings: np.ndarray, feature: np.ndarray) -> float:
    """The cosine of a feature with the space the columns of `loadings` span. 0 to 1.

    `loadings` is `(units, k)`: the loadings of `k` components on one side. `feature` holds
    one value per unit, NaN where a unit has none, and is taken as a direction by
    `lexlearn.naming.centred_unit`. The result is the length of that direction's shadow on
    the space.

    For components as the SVD returns them, at right angles and of unit length, this is the
    root of the sum of the feature's squared alignments with each. It does not change when
    the components turn inside their space, which single alignments do.

    **Chance is not zero.** A direction unrelated to a space of `k` dimensions among `n`
    centred ones has a squared cosine of `k / n` on average: about 0.02 as a cosine for
    three components over 6,309 words, and 0.65 for three over eight learners. On the
    learner side read :func:`design_overlap`, which sets the value against its own chance.
    """
    return float(np.linalg.norm(_basis(loadings).T @ centred_unit(feature)))


def design_overlap(
    loadings: np.ndarray, options: np.ndarray, n_shuffles: int, seed: int
) -> dict[str, float]:
    """How far the learner side of the leading components is the design itself.

    `loadings` is `(L, k)`: the learners' loadings on the leading components. `options` is
    `(L, m)`: one column per option the design varies. Each spans a space of centred
    directions over the learners. The overlap is the sum of the squared canonical
    correlations between the two spaces: 0 when they stand at right angles, and `min(k, m)`
    when one holds the other. With options that are balanced against each other, as in a
    full crossing, it is the sum of each option's squared :func:`space_cosine`.

    **Judged against every ordering of the learners.** The options are handed to the
    learners in another order and the overlap is taken again. With 8 learners or fewer
    every ordering is tried, the true one among them, and `design_overlap_p` is the share
    that reaches the true value, to within rounding: exact, and never under the count of
    orderings that leave the design as it is. A full crossing of three two-level options has 48 of
    those among 40,320: the options can trade names and each can trade its levels. So its smallest
    possible p is 1 in 840. With more learners, `n_shuffles` random orderings are drawn from `seed`
    and the true order counts as one more.

    Returns `design_overlap`, `design_overlap_chance` (the mean over the orderings, which
    expects `k * m / (L - 1)`), `design_overlap_next` (the largest value among orderings
    that fall short of the true one, NaN when none does), `design_overlap_p` and
    `design_orderings`.

    **Why the space and not single components.** Tested one at a time, an option's
    alignment with a component of eight learners cannot have a p under 1 in 35, and the best
    of three options cannot go under 3 in 35. The space is also blind to how components
    turn inside it.
    """
    ours, theirs = _basis(loadings), _basis(options)
    if len(ours) != len(theirs):
        raise ValueError(f"{len(ours)} learners have loadings and {len(theirs)} have options")
    n_learners = len(ours)
    observed = float(np.sum((theirs.T @ ours) ** 2))
    exact = n_learners <= 8 and math.factorial(n_learners) <= _ENUMERATE
    if exact:
        orders = np.array(list(itertools.permutations(range(n_learners))))
    else:
        rng = np.random.default_rng([seed, 0xD351])
        orders = rng.permuted(np.tile(np.arange(n_learners), (n_shuffles, 1)), axis=1)
    dealt = np.concatenate(
        [
            np.sum(
                np.einsum("blm,lk->bmk", theirs[orders[start : start + _BLOCK]], ours) ** 2, (1, 2)
            )
            for start in range(0, len(orders), _BLOCK)
        ]
    )
    # The overlap is a sum of squared cosines, of order one whatever the data, so a tie is
    # judged on that scale: an overlap of exactly 0 would otherwise be split by rounding.
    reaches = dealt >= observed - 1e-12
    extra = 0.0 if exact else 1.0
    short = dealt[~reaches]
    return {
        "design_overlap": observed,
        "design_overlap_chance": float(dealt.mean()),
        "design_overlap_next": float(short.max()) if len(short) else float("nan"),
        "design_overlap_p": float((extra + reaches.sum()) / (extra + len(orders))),
        "design_orderings": float(len(orders)),
    }


def contrast(h: np.ndarray, option: np.ndarray, feature: np.ndarray) -> dict[str, float]:
    """Which way a link between a learner option and a word feature points, read off `H-hat`.

    `h` is `(L, W)`. `option` holds one value per learner and must take exactly two.
    `feature` holds one value per word, NaN where a word has none. For each word, the
    contrast is the mean of `h` over the learners at the option's upper level, minus the
    mean over those at its lower level: how much later the upper learners acquire that word
    than the lower ones, beyond what their pace and the word's difficulty give.

    * `r`: the Pearson correlation of the contrast with the feature, over the words that
      have a value. Positive means the upper learners are relatively later on words high on
      the feature.
    * `top`: the mean contrast over the words strictly above the feature's 75th percentile,
      in the units of `h`. Strictly above, because a feature with ties has no exact quarter:
      this keeps a quarter of the words or fewer.

    No component enters, so no sign convention does either. **A description, not a test**:
    the tests of a link are the rows of the `naming` table.

    `ValueError` when the option does not take exactly two values.
    """
    table = np.asarray(h, dtype=np.float64)
    levels = np.unique(np.asarray(option, dtype=np.float64))
    if len(levels) != 2:
        raise ValueError(f"a contrast needs an option with two levels, got {len(levels)}")
    upper = np.asarray(option, dtype=np.float64) == levels[1]
    difference = table[upper].mean(axis=0) - table[~upper].mean(axis=0)
    values = np.asarray(feature, dtype=np.float64)
    present = np.isfinite(values)
    top = present & (values > np.percentile(values[present], 100.0 * (1.0 - _TOP)))
    return {
        "r": float(np.corrcoef(difference[present], values[present])[0, 1]),
        "top": float(difference[top].mean()) if top.any() else float("nan"),
    }


def trained_shift(
    difference: np.ndarray,
    n_before: np.ndarray,
    n_after: np.ndarray,
    consistency_before: np.ndarray,
    consistency_after: np.ndarray,
    held: np.ndarray,
    n_shuffles: int,
    seed: int,
) -> dict[str, float]:
    """Does the exposure contrast follow the change in a word's trained neighbourhood?

    Every argument holds one value per core word. `difference` is the contrast of
    :func:`contrast` for exposure: `H-hat` averaged over the learners that read more, minus
    its average over those that read less. `n_before` and `n_after` count the word's
    one-edit spelling neighbours in the smaller and the larger training set, and the two
    `consistency` arrays hold the mean sound distance to those neighbours (`opc_trained_1`
    in the `neighbours` table: a distance, so higher is less consistent, and NaN with no
    neighbour). `held` is `(words, m)`: what the last slope holds fixed.

    Three kinds of word. One whose count did not move trained on the same one-edit
    neighbours at both levels. One that had none and gained some met its first. One that had
    some and gained more is **tested**: for it the change in consistency is a number, the
    larger set's consistency minus the smaller's, positive when the new neighbours sound
    less like the word than the old ones did.

    * `shift_first`: the mean contrast over the words that met their first neighbour.
      Negative means the learners that read more are relatively earlier on them.
    * `shift_slope`: over the tested words, the least-squares slope of the contrast on the
      change in consistency, in units of `H-hat` per unit of sound distance. Positive means
      a word whose added neighbours conflict more is acquired relatively later by the
      learners that trained on them.
    * `shift_slope_p`: the share of `n_shuffles` shuffles of the change over the tested
      words whose slope is at least as large in size, the true order counted as one more.
    * `shift_slope_held`: the same slope from a fit that also holds the columns of `held`.

    **What a slope near zero would mean.** Reading more also thins every core word's share
    of training. If that alone delayed inconsistent words, the delay would not depend on
    which neighbours a word happened to gain, and the slope would sit at zero.

    **Exploratory.** Nothing here was fixed in advance, and the tested words are not a
    random draw of the core: they are words short enough to have neighbours.

    `ValueError` when a count falls with more exposure: the training sets are nested, so
    that means the two were passed the wrong way round.
    """
    before, after = np.asarray(n_before), np.asarray(n_after)
    if np.any(after < before):
        raise ValueError("a word has fewer trained neighbours at the upper level of exposure")
    delta = np.asarray(difference, dtype=np.float64)
    gained = after > before
    first = gained & (before == 0)
    tested = gained & (before > 0)
    change = (np.asarray(consistency_after, float) - np.asarray(consistency_before, float))[tested]
    found = {
        "shift_words_gained": float(gained.sum()),
        "shift_words_first": float(first.sum()),
        "shift_words_tested": float(tested.sum()),
        "shift_first": float(delta[first].mean()) if first.any() else float("nan"),
        "shift_slope": float("nan"),
        "shift_slope_p": float("nan"),
        "shift_slope_held": float("nan"),
    }
    centred = change - change.mean() if tested.any() else change
    if tested.sum() < 3 or not float(centred @ centred) > 0.0:
        return found
    y = delta[tested] - delta[tested].mean()
    scale = float(centred @ centred)
    slope = float(centred @ y) / scale
    rng = np.random.default_rng([seed, 0x5F17])
    dealt = rng.permuted(np.tile(centred, (n_shuffles, 1)), axis=1) @ y / scale
    at_least = np.abs(dealt) >= abs(slope) - 1e-12 * abs(slope)
    design = np.column_stack([np.ones(int(tested.sum())), change, np.asarray(held, float)[tested]])
    found["shift_slope"] = slope
    found["shift_slope_p"] = float((1.0 + at_least.sum()) / (1.0 + n_shuffles))
    found["shift_slope_held"] = float(np.linalg.lstsq(design, delta[tested], rcond=None)[0][1])
    return found


def _wide(frame: pd.DataFrame, index: str, columns: str, values: str) -> pd.DataFrame:
    """A long table as one row per `index` and one column per `columns`."""
    return frame.pivot(index=index, columns=columns, values=values)


def summarise(
    interaction: pd.DataFrame,
    variance: pd.DataFrame,
    loadings: pd.DataFrame,
    words: pd.DataFrame,
    neighbours: pd.DataFrame,
    learner_features: pd.DataFrame,
    n_shuffles: int,
    seed: int,
) -> pd.DataFrame:
    """The `summary` table: every statistic of :data:`STATISTICS`, on every look.

    `interaction`, `variance` and `loadings` are the stage tables of those names, and
    `words` and `neighbours` the two tables of the `words` verb. `learner_features` is
    `lexlearn.design.learner_features`: one row per configuration and one column per option
    the design varies. Its column count is `k`, the number of leading components that make
    the space.

    One row per look and statistic, looks in the order of `lexlearn.schemas.SCALES`.

    * The shares, the size and the contrasts need no component and are written for every
      look the `interaction` table holds.
    * The space and design rows are written for a look whose `loadings` rows hold the first
      `k` components on both sides. A look that kept fewer has none: its leading space is
      not `k` real directions.
    * The contrast is taken against the pre-specified feature, `lexlearn.words.CONFIRMATORY`,
      for every option with exactly two levels.
    * The `shift` rows (:func:`trained_shift`) are written when exposure, :data:`EXPOSURE`,
      is such an option and the `neighbours` table holds both of its levels. The slope is
      held against the pool's consistency, the base-2 log of the word's copies and its
      length.

    `LexlearnError` when a table lacks a learner or a word that another holds.
    """
    import pandas as pd

    core = words[words["role"] == "core"].set_index("word")
    k = learner_features.shape[1]
    rows: list[tuple[str, str, float]] = []
    for scale in [name for name in SCALES if name in set(interaction["scale"])]:
        cells = interaction[interaction["scale"] == scale]
        means = _wide(cells, "config", "word", "cell_mean")
        h = _wide(cells, "config", "word", "h")
        missing = [name for name in h.index if name not in learner_features.index]
        missing += [word for word in h.columns if word not in core.index]
        if missing:
            raise LexlearnError(
                f"the interaction table on {scale} holds {len(missing)} learners or words "
                f"the config or the words table does not, first {missing[0]!r}"
            )
        options = learner_features.loc[h.index]
        features = core.loc[h.columns, list(FEATURES)].astype("float64")
        stats = variance[variance["scale"] == scale].set_index("statistic")["value"]

        found = dict(variance_shares(means.to_numpy()))
        found.update(
            interaction_size(
                float(stats["sum_squares_h"]),
                float(stats["sum_squares_null_mean"]),
                len(h.index),
                len(h.columns),
                int(stats["n_seeds"]),
            )
        )
        kept = loadings[(loadings["scale"] == scale) & (loadings["component"] <= k)]
        sides = {
            side: _wide(kept[kept["side"] == side], "label", "component", "loading")
            for side in ("word", "learner")
        }
        if k and all(frame.shape[1] == k for frame in sides.values()):
            word_space = sides["word"].loc[h.columns].to_numpy()
            learner_space = sides["learner"].loc[h.index].to_numpy()
            found["space_components"] = float(k)
            for feature in FEATURES:
                found[f"space_cosine_{feature}"] = space_cosine(
                    word_space, features[feature].to_numpy()
                )
            for option in options.columns:
                found[f"space_cosine_{option}"] = space_cosine(
                    learner_space, options[option].to_numpy()
                )
            found.update(design_overlap(learner_space, options.to_numpy(), n_shuffles, seed))
        for option in options.columns:
            if options[option].nunique() != 2:
                continue
            link = contrast(h.to_numpy(), options[option].to_numpy(), features[CONFIRMATORY])
            found[f"contrast_r_{option}"] = link["r"]
            found[f"contrast_top_{option}"] = link["top"]
        levels = sorted(options[EXPOSURE].unique()) if EXPOSURE in options.columns else []
        trained = {
            level: neighbours[neighbours[EXPOSURE] == level].set_index("word")
            for level in levels
            if (neighbours[EXPOSURE] == level).any()
        }
        if len(levels) == 2 and len(trained) == 2:
            upper = options[EXPOSURE].to_numpy() == levels[1]
            table = h.to_numpy()
            lower_set, upper_set = (trained[level].loc[h.columns] for level in levels)
            found.update(
                trained_shift(
                    table[upper].mean(axis=0) - table[~upper].mean(axis=0),
                    lower_set["n_trained_1"].to_numpy(),
                    upper_set["n_trained_1"].to_numpy(),
                    lower_set["opc_trained_1"].to_numpy(),
                    upper_set["opc_trained_1"].to_numpy(),
                    np.column_stack(
                        [
                            features[CONFIRMATORY].to_numpy(),
                            np.log2(core.loc[h.columns, "copies"].to_numpy(dtype=np.float64)),
                            features["length"].to_numpy(),
                        ]
                    ),
                    n_shuffles,
                    seed,
                )
            )
        rows += [(scale, statistic, value) for statistic, value in found.items()]
    return pd.DataFrame(
        {
            "scale": pd.array([row[0] for row in rows], dtype="string"),
            "statistic": pd.array([row[1] for row in rows], dtype="string"),
            "value": pd.array([row[2] for row in rows], dtype="float64"),
        }
    )
