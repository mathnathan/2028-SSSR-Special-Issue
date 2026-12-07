"""Stage 4, variance accounting: earning the interaction `H`.

The array is `values[l, w, s]`, one acquisition point per learner, core word and seed, and the
outline's model is `A = mu + alpha + beta + H + eps`. This module averages over seeds, double
centres the cell means into `H-hat`, and then measures how much of `H-hat` is noise. Stages 5a
and 5b start from the numbers made here, and judge against the nulls drawn here.

* **The seed-split null governs.** :func:`split_null` halves each learner's seeds and double
  centres half the difference of the two half-means. The signal cancels exactly. What is left
  has the noise covariance of `H-hat`, whatever that covariance is: unequal cell variances,
  run shifts, related words that fluctuate together within a run. The F test and the
  Marchenko-Pastur edge assume independent noise. They are computed here as references and
  decide nothing.
* **The null is exact in its mean, not in its tail.** Its mean sum of squares is the noise sum of
  squares of `H-hat`. Its spread is too narrow when `S` is small, so a 95th-percentile bar taken
  from it passes more than 5% of pure-noise arrays. :func:`split_nulls` gives the measured sizes.
* **The stack split is a check, not the null.** A learner's seeds train in stacks, a random
  split puts seeds of every stack in each half, and noise common to a stack then largely
  cancels. :func:`stack_split` sets one half of a learner's stacks against the other and
  keeps that noise whole. :func:`decompose` reports its sum of squares and the share of the random
  splits that reach it. If the seeds are exchangeable that share is an exact p-value.
* **The error term is run-adjusted.** A run shifts all of its words together. Row centring
  removes that shift from `H-hat`, so the noise that reaches `H-hat` is word by seed within
  learner: `ms_error`. The plain within-cell variance, `ms_pooled`, still holds the run
  shifts, and overstates that noise by the ratio of run variance to word variance.
* **Double centring is blind to scale.** It subtracts, so it removes only main effects that
  add. Nothing here picks a scale. :func:`decompose` runs on the scale the array carries, the
  caller runs it once per look, and :func:`tukey_share` flags main effects posing as an
  interaction: a product seen on the raw scale, or a sum seen through the log. The third
  look, `level`, is each run's order alone (:func:`to_scale`). It holds no learner effect and
  no run shift, and a change of one run's clock that keeps its order leaves it as it was.
* **No run is dropped, no cell is filled and no seed is counted twice.** :func:`load_array`
  refuses a run that has not ended, a seed listed twice, unequal seed counts and a hole. Runs
  with a word unread are the hard ones, and so are runs whose training blew up. Leaving them
  out deletes the high end of the noise and lowers the floor everything else is judged
  against. A copied seed lowers that floor too, and so does another seed in a failed run's
  place.

Sample variances use `ddof=1`, spelled at the call site. numpy at import. pandas and scipy are
imported inside the functions that need them. No torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from lexlearn import LexlearnError, schemas
from lexlearn.design import detection_threshold

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "STATISTICS",
    "AcquisitionArray",
    "Decomposition",
    "cell_means",
    "decompose",
    "double_centre",
    "fit_mixed_model",
    "load_array",
    "mean_squares",
    "mp_edge",
    "noise_matrix",
    "permutation_p",
    "reliability",
    "sigma_word",
    "split_differences",
    "split_null",
    "split_nulls",
    "stack_difference",
    "stack_split",
    "sum_squares",
    "to_scale",
    "tukey_share",
]

#: Every statistic :func:`decompose` writes to the `variance` table, in row order.
#:
#: ==============================  =========================================================
#: ``n_learners`` ...              `L`, `W`, `S`, and how many seed splits made the null
#: ``grand_mean``                  `mu`, on the array's scale
#: ``sum_squares_h``               sum of the squared entries of `H-hat`: interaction plus noise
#: ``sum_squares_null_mean``       the same of a seed-split null, averaged: the noise in `H-hat`
#: ``sum_squares_null_p95``        its 95th percentile over the splits. Too low a bar at small `S`
#: ``reliability``                 share of `sum_squares_h` that is true interaction. The headline
#: ``f_interaction``               classical interaction F on the run-adjusted error. Reference
#: ``f_p_value``                   its p-value. Assumes independent noise. Reference
#: ``ms_interaction``              `S * sum_squares_h / ((L - 1)(W - 1))`
#: ``ms_error``                    word by seed within learner: the noise that reaches `H-hat`
#: ``ms_pooled``                   within-cell variance. Holds run shifts, so it is too large
#: ``var_run``                     mean covariance of two words of a run. A run shift is one source
#: ``sigma_word``                  `sqrt(ms_error)`. The sigma of the seed budget
#: ``sigma_cell``                  `sqrt(ms_pooled)`. What a cell's seeds scatter by
#: ``d_star``                      detection threshold at this `S`, from `sigma_word`
#: ``mp_edge``                     Marchenko-Pastur edge, from `sigma_word`. Reference
#: ``tukey_share``                 share of `sum_squares_h` along `alpha x beta`: the scale flag
#: ``expected_noise_sum_squares``  `(L - 1)(W - 1) * ms_error / S`: the noise by formula
#: ``sum_squares_stack_split``     sum of squares of the stack split: a learner's stacks, halved
#: ``stack_split_p``               share of the seed splits that reach it. The stack check
#: ==============================  =========================================================
#:
#: `sum_squares_stack_split` and `stack_split_p` are the check that sharing a stack left nothing
#: in common (outline 4.2, :func:`stack_split`). Read the sum of squares beside
#: `sum_squares_null_mean`. Noise common to a stack, of variance `sc^2` in a cell, adds
#: `(L - 1)(W - 1) * sc^2 * (S - 2) / (2 (S - 1))` to the first over the second, and nothing when
#: there is none. The p is `(1 + c) / (1 + n_splits)`, with `c` the seed splits whose sum of squares
#: is at least the stack split's. It is one-sided, since a mark left by a stack adds to the sum of
#: squares, and exact: with exchangeable seeds the stack split is one more even split, as likely as
#: any drawn. A small p says the random splits understate the noise in `H-hat`. The outline sets the
#: bar on either scale (4.2, "The stack split"): a `stack_split_p` at or below 0.05 on `log2` or
#: `raw` is a mark, and the design then changes before the full array. A `level` p at or below 0.05
#: is a mark too: this is fixed here and awaits the owner's ruling. Each look sets its thresholds
#: from its own random splits, and the stack check is what guards them. Three looks give a
#: pure-noise array more chances to mark than two. Over 1,000 pure-noise arrays of 6 learners and
#: 400 words, at 4 and at 12 seeds, one look or more marked 0.10 to 0.12 of them, and `log2` or
#: `raw` 0.07 to 0.085. No test pins these rates. Nothing here acts on a mark: every threshold still
#: comes from the random splits.
#:
#: `tukey_share` has two signatures, and each needs the number from both scales. High on
#: `raw` and near 0 on `log2`: a product of the main effects, seen on the raw scale. Near 0
#: on `raw` and high on `log2`: a sum of the main effects, seen through the log. It is a
#: share of observed sum of squares, so read it against `reliability` on the same scale. It is null
#: on `level`, which has no learner effect and so no `alpha x beta` direction.
#:
#: `var_run` is not only the run shift. Related words that fluctuate together within a run
#: raise it with no run shift at all: see :func:`mean_squares`. On `level` every run's levels
#: have the same mean, so no run can be shifted. The estimate there is `-ms_error / W`,
#: floored at 0, and says nothing. `ms_pooled` is `ms_error * (W - 1) / W` there.
STATISTICS: Final[tuple[str, ...]] = (
    "n_learners",
    "n_words",
    "n_seeds",
    "n_splits",
    "grand_mean",
    "sum_squares_h",
    "sum_squares_null_mean",
    "sum_squares_null_p95",
    "reliability",
    "f_interaction",
    "f_p_value",
    "ms_interaction",
    "ms_error",
    "ms_pooled",
    "var_run",
    "sigma_word",
    "sigma_cell",
    "d_star",
    "mp_edge",
    "tukey_share",
    "expected_noise_sum_squares",
    "sum_squares_stack_split",
    "stack_split_p",
)

#: How many offending runs or cells an error names before it counts the rest.
_NAMED: Final[int] = 5

#: A mean square at or below this share of the mean squared value is rounding, and stands
#: for zero. A test for exactly `0.0` misses it: float arrays whose replicates differ by a
#: run shift alone, or not at all, leave an error mean square of `2e-32` to `4e-31` of the
#: mean squared value. This bar is a million times that. Noise, or an effect, above one
#: part in `1e12` of the values' size clears it.
_ROUNDING: Final[float] = 1e-24


@dataclass(frozen=True)
class AcquisitionArray:
    """The complete array `A` on one scale, with labels for its first two axes and the
    stack of every replicate.

    `values` is `(L, W, S)` float64: learners, core words, seeds. `configs` names the learners
    and `words` the words, in axis order. `scale` is one of the three looks, `"log2"`, `"raw"`
    or `"level"`.

    `stacks` is `(L, S)` whole numbers: for each learner and seed position, which of that
    learner's stacks the replicate trained in. A stack is the replicates of one learner that
    trained together as one stacked model (outline, Stage 1). A learner's stacks are numbered
    from 1 in order of each stack's lowest seed, so the first seed position is always in
    stack 1. The numbers say where a replicate really trained, and seeds of one stack need
    not be neighbours. :func:`stack_split` sets a learner's stacks against each other.

    The seed axis has no other labels on purpose. Seeds are replicates. Position 3 of one
    learner shares nothing with position 3 of another, so nothing may be read across
    learners along that axis. Stack 2 of one learner shares nothing with stack 2 of another
    either.
    """

    values: np.ndarray
    configs: tuple[str, ...]
    words: tuple[str, ...]
    scale: str
    stacks: np.ndarray

    def __post_init__(self) -> None:
        if self.scale not in schemas.SCALES:
            raise ValueError(f"unknown scale {self.scale!r}; the scales are {schemas.SCALES}")
        if self.values.ndim != 3 or self.values.shape[:2] != (len(self.configs), len(self.words)):
            raise ValueError(
                f"values of shape {self.values.shape} do not match {len(self.configs)} configs "
                f"and {len(self.words)} words"
            )
        placed = (len(self.configs), self.values.shape[2])
        stacks = np.asarray(self.stacks)
        if stacks.shape != placed or stacks.dtype.kind not in "iu":
            raise ValueError(
                f"stacks of shape {stacks.shape} and dtype {stacks.dtype} do not give a whole "
                f"number to each of {placed[0]} configs and {placed[1]} seeds"
            )
        for config, row in zip(self.configs, stacks, strict=True):
            numbers, first = np.unique(row, return_index=True)
            if numbers.tolist() != list(range(1, len(numbers) + 1)) or (np.diff(first) < 0).any():
                raise ValueError(
                    f"the stacks of {config} read {row.tolist()} along its seeds. A learner's "
                    "stacks are numbered from 1 in order of each stack's lowest seed, with "
                    "no number left out"
                )


@dataclass(frozen=True)
class Decomposition:
    """A two-way table split as `mu + alpha[l] + beta[w] + h[l, w]`.

    `alpha` is `(L,)`, `beta` is `(W,)` and `h` is `(L, W)`. `alpha`, `beta` and every row and
    column of `h` sum to zero, so the four parts are identified.
    """

    mu: float
    alpha: np.ndarray
    beta: np.ndarray
    h: np.ndarray


# --------------------------------------------------------------------------
# From the tables to the array
# --------------------------------------------------------------------------


def to_scale(log2_values: np.ndarray, scale: str) -> np.ndarray:
    """Stored acquisition points on the asked scale.

    Acquisition points are stored as log2 of examples seen. `"log2"` returns the input and `"raw"`
    returns `2.0 ** log2_values`, in examples.

    `"level"` returns the acquisition level (outline, Stage 2): within each run, a learner
    and a seed of `values[L, W, S]`, each word's rank among that run's acquisition points,
    divided by `W`. Points equal as floats share the mean of their ranks, so every run's
    levels sum to `(W + 1) / 2`. Higher still means acquired later. The level keeps only the
    order in which a run acquired its words, so in exact arithmetic any strictly increasing
    change of one run's clock leaves it the same, and `log2` and `raw` give the same levels.
    Floats fall short of that by a few `1 / W`: rounding can split two equal points a few
    ulps apart, and a change of clock can merge two such points. The level is ranked from the
    stored log2 points.

    Take the scale first and average afterwards. The mean of raw values is not two to the
    mean of their logs, so cell means, main effects and `H-hat` are rebuilt from the per-seed
    values on each scale. Converting a finished log2 table gives neither analysis. The level
    of cell means is not the mean of the runs' levels either, so `"level"` refuses anything
    but the 3-D array with `ValueError`.
    """
    if scale == "log2":
        return log2_values
    if scale == "raw":
        return 2.0**log2_values
    if scale == "level":
        from scipy.stats import rankdata

        if log2_values.ndim != 3:
            raise ValueError(
                f"the level ranks each run's own points, so it needs values[L, W, S], got an "
                f"array of shape {log2_values.shape}"
            )
        return rankdata(log2_values, axis=1, method="average") / log2_values.shape[1]
    raise ValueError(f"unknown scale {scale!r}; the scales are {schemas.SCALES}")


def _some(labels: list[str]) -> str:
    """The first few labels, and a count of the rest."""
    shown = ", ".join(labels[:_NAMED])
    return shown if len(labels) <= _NAMED else f"{shown} and {len(labels) - _NAMED} more"


def load_array(acquisition: pd.DataFrame, runs: pd.DataFrame, scale: str) -> AcquisitionArray:
    """Pivot the `acquisition` table into the array `A[L, W, S]` on one scale.

    Configurations are in order of first appearance in `runs`, words are sorted, and each
    configuration's seeds are in ascending order. A seed's position is its rank within its own
    configuration, so the seed numbers need not match across configurations.

    The array's `stacks` come from the `stack_id` column of `runs`, which `lexlearn acquire`
    takes from each run's own record. Nothing about the layout is assumed: a run sits in the
    stack its row names, whichever seeds its mates have. Within a configuration the stacks
    are numbered from 1 in order of each stack's lowest seed. Whether the layout can be
    split is not asked here. :func:`stack_split` asks it.

    The balanced analysis needs a complete array of finished runs. Each defect below is
    refused with a `LexlearnError`, checked in this order:

    1. **A run that has not ended.** One refusal names both kinds, the diverged runs
       first: their cure trains every run again, the capped ones among them. A run that
       **diverged** is one whose training loss or a weight stopped being a finite number
       (the `status` column), and nothing it recorded after that is an acquisition point.
       More training does not help it, and the seed is not at fault: retune the learning
       schedule for every learner and train every run again. A run that was **capped**
       stopped at the cap with a core word never read right, and that word holds a
       placeholder, not an acquisition point. Give it more training. Never drop either
       kind, and never put another seed in the place of one: runs with a word unread and
       runs that blow up are the hard, unlucky ones, and leaving them out deletes the high
       end of the noise.
    2. **A seed listed twice.** Two rows of `runs` with one configuration and seed are one
       replicate counted twice. The copy agrees with its twin, so the noise reads too low
       and reliability too high.
    3. **Unequal seed counts.** Every configuration needs the same `S`. Train the missing
       seeds. Dropping seeds to even the counts is the same survivorship in another form.
       :func:`fit_mixed_model` is the route for an array that cannot be balanced.
    4. **Tables that disagree.** A run in `acquisition` that `runs` does not list, or one
       that `acquisition` files under another configuration or seed than `runs` does.
       Cells are placed by `runs`, so the disagreement would otherwise pass unseen.
    5. **A missing or non-finite cell.** One hole poisons its row and column of `H-hat`.

    `lexlearn acquire` writes both tables from the design, where a configuration and seed
    name exactly one run. So refusals 2 and 4 mean the two tables were not written by one
    `lexlearn acquire`.
    """
    import pandas as pd

    if scale not in schemas.SCALES:
        raise ValueError(f"unknown scale {scale!r}; the scales are {schemas.SCALES}")
    if runs.empty or acquisition.empty:
        raise LexlearnError(
            "there are no finished runs to analyse. Train the design, then run `lexlearn acquire`"
        )

    status = runs["status"].astype(str).to_numpy()
    blown = status == "diverged"
    # A run is analysed only when both columns say it ended, so a table in which the two
    # disagree is refused with the rest.
    unended = (status != "ended") | ~runs["ended"].to_numpy(dtype=bool)
    diverged = runs.loc[blown, "run_id"].tolist()
    stuck = runs.loc[unended & ~blown, "run_id"].tolist()
    refused: list[str] = []
    if diverged:
        refused.append(
            f"{len(diverged)} of {len(runs)} runs diverged: {_some(diverged)}. In each the "
            "training loss or a weight stopped being a finite number, and nothing the run "
            "recorded after that is an acquisition point. More training cannot help and "
            "the seed is not at fault: the same seeds under the same schedule blow up "
            "again. Retune the learning schedule (`schedule`) for every learner and train "
            "every run again with `lexlearn train --force`. Never replace the seed and "
            "never drop the run: the runs that blow up are the hardest cases, and leaving "
            "them out deletes the high end of the noise"
        )
    if stuck:
        refused.append(
            f"{len(stuck)} of {len(runs)} runs have not ended: {_some(stuck)}. Each stopped "
            "at the cap with a core word never read right, and that word has no acquisition "
            "point. Give them more training: raise `extension.max_examples` and train those "
            "runs again. Never drop them. Runs with a word unread are the hard, unlucky "
            "ones, and leaving them out deletes the high end of the noise"
        )
    if refused:
        raise LexlearnError(". ".join(refused))

    repeated = runs.loc[runs.duplicated("run_id"), "run_id"].tolist()
    if repeated:
        raise LexlearnError(
            f"the runs table lists a run more than once: {_some(repeated)}. The table was "
            "merged by hand. Build it again with `lexlearn acquire`"
        )

    twice = runs.loc[runs.duplicated(["config", "seed"], keep=False)]
    if len(twice):
        by_seed = twice.groupby(["config", "seed"], sort=False)["run_id"].agg(list)
        named = _some(
            [
                f"{config} seed {seed} as {' and '.join(ids)}"
                for (config, seed), ids in by_seed.items()
            ]
        )
        raise LexlearnError(
            f"{len(twice)} rows of the runs table repeat a configuration and seed: {named}. "
            "A seed is one replicate. Counted twice, it agrees with itself, and the noise "
            "every result is judged against reads too low. Run `lexlearn acquire` again so "
            "both tables are rebuilt from the design"
        )

    configs = tuple(dict.fromkeys(runs["config"].tolist()))
    counts = runs["config"].value_counts(sort=False)
    if counts.nunique() != 1:
        listed = _some([f"{config}: {int(counts[config])}" for config in configs])
        raise LexlearnError(
            f"configurations have unequal seed counts ({listed}). The balanced analysis needs "
            "the same number of seeds for every configuration: train the missing seeds. Do "
            "not drop seeds to even the counts. `variance.fit_mixed_model` is the route for "
            "an array that cannot be balanced, and it is not written yet"
        )
    n_seeds = int(counts.iloc[0])

    learner_of_run = pd.Index(configs).get_indexer(runs["config"])
    ranks = runs.groupby("config", sort=False)["seed"].rank(method="first")
    seed_of_run = ranks.to_numpy(dtype=np.int64) - 1
    seed_labels = np.zeros((len(configs), n_seeds), dtype=np.int64)
    seed_labels[learner_of_run, seed_of_run] = runs["seed"].to_numpy(dtype=np.int64)
    # A learner's stacks are numbered as their ids first appear along its seeds, lowest seed
    # first: that is the order of each stack's lowest seed.
    stack_ids = runs["stack_id"].astype(str).to_numpy()
    stacks = np.zeros((len(configs), n_seeds), dtype=np.int64)
    for learner in range(len(configs)):
        mine = np.flatnonzero(learner_of_run == learner)
        number: dict[str, int] = {}
        for row in mine[np.argsort(seed_of_run[mine])]:
            stacks[learner, seed_of_run[row]] = number.setdefault(stack_ids[row], len(number) + 1)

    run = pd.Index(runs["run_id"]).get_indexer(acquisition["run_id"])
    if (run < 0).any():
        strangers = sorted(set(acquisition.loc[run < 0, "run_id"].tolist()))
        raise LexlearnError(
            f"the acquisition table holds {len(strangers)} runs that the runs table does "
            f"not: {_some(strangers)}. The two tables come from different sets of runs. Run "
            "`lexlearn acquire` again so both are written together"
        )
    # Cells are placed by `runs` alone, so a row that names another configuration or seed
    # for its run would land where `runs` says and never be noticed.
    listed_config = runs["config"].astype(str).to_numpy()[run]
    listed_seed = runs["seed"].to_numpy(dtype=np.int64)[run]
    elsewhere = (acquisition["config"].astype(str).to_numpy() != listed_config) | (
        acquisition["seed"].to_numpy(dtype=np.int64) != listed_seed
    )
    if elsewhere.any():
        moved = sorted(set(acquisition.loc[elsewhere, "run_id"].tolist()))
        raise LexlearnError(
            f"the acquisition table files {len(moved)} runs under another configuration or "
            f"seed than the runs table does: {_some(moved)}. The two tables come from "
            "different sets of runs. Run `lexlearn acquire` again so both are written together"
        )
    if bool(acquisition.duplicated(["run_id", "word"]).any()):
        raise ValueError("acquisition repeats a (run_id, word) pair: a cell has two values")

    words = tuple(sorted(set(acquisition["word"].tolist())))
    log2_values = np.full((len(configs), len(words), n_seeds), np.nan)
    log2_values[
        learner_of_run[run], pd.Index(words).get_indexer(acquisition["word"]), seed_of_run[run]
    ] = acquisition["acquisition_point"].to_numpy(dtype=np.float64)

    holes = np.argwhere(~np.isfinite(log2_values))
    if len(holes):
        named = _some(
            [
                f"{configs[learner]} seed {seed_labels[learner, seed]} word {words[word]!r}"
                for learner, word, seed in holes.tolist()
            ]
        )
        raise LexlearnError(
            f"{len(holes)} of {log2_values.size} cells have no finite acquisition point: {named}. "
            "Every run must hold every core word. Check that all runs were trained on the "
            "same words table, then run `lexlearn acquire` again. Do not fill a cell in and "
            "do not drop its word or its run"
        )
    return AcquisitionArray(
        values=to_scale(log2_values, scale),
        configs=configs,
        words=words,
        scale=scale,
        stacks=stacks,
    )


# --------------------------------------------------------------------------
# 4.1 The decomposition
# --------------------------------------------------------------------------


def _sizes(values: np.ndarray) -> tuple[int, int, int]:
    """`(L, W, S)`, refused unless there is an interaction to estimate and noise to measure."""
    if values.ndim != 3:
        raise ValueError(f"expected values[L, W, S], got an array of shape {values.shape}")
    n_learners, n_words, n_seeds = values.shape
    if min(n_learners, n_words, n_seeds) < 2:
        raise ValueError(
            "an interaction and its noise need at least two learners, two words and two "
            f"seeds, got {n_learners}, {n_words} and {n_seeds}"
        )
    return n_learners, n_words, n_seeds


def cell_means(values: np.ndarray) -> np.ndarray:
    """`A-bar[l, w]`: the mean over seeds of every cell. `(L, W, S)` in, `(L, W)` out.

    Each mean still carries its cell's average noise, of variance `sigma ** 2 / S` plus
    whatever the cell's runs shared.
    """
    if values.ndim != 3:
        raise ValueError(f"expected values[L, W, S], got an array of shape {values.shape}")
    return values.mean(axis=2)


def double_centre(matrix: np.ndarray) -> Decomposition:
    """Split a two-way table into grand mean, row effects, column effects and what is left.

    `mu` is the grand mean, `alpha` the row means minus `mu`, `beta` the column means minus
    `mu`, and `h = matrix - row mean - column mean + mu` (outline 4.1). No distribution is
    assumed. On a complete table of cell means, `h` is unbiased for the interaction.

    It is a subtraction, so it removes only effects that add. A product of a row effect and a
    column effect stays in `h`: see :func:`tukey_share`.

    **A main effect no bigger than rounding comes back as exact zeros.** When the rows of a
    table have the same mean, floats leave an `alpha` of about `1e-16` in some tables and
    exact zeros in others. On the `level` look every table is of that kind. So `alpha` or
    `beta` whose mean square is at or below `_ROUNDING` times the table's mean square is
    returned as zeros, and every later stage sees one answer: no main effect. `mu` and `h` are
    left as computed. An effect above one part in `1e12` of the values' size clears the bar.
    Every row mean carries its own seed noise, so on `log2` and `raw` a main effect clears it.

    `ValueError` on a non-finite entry. A NaN does not stay in its cell: it enters its row
    mean, its column mean and the grand mean. Skipping it with `nanmean` gives a table that
    looks like a decomposition, with one blank cell, and whose rows and columns do not sum
    to zero.
    """
    table = np.asarray(matrix, dtype=np.float64)
    if table.ndim != 2:
        raise ValueError(f"expected a two-way table, got an array of shape {table.shape}")
    if not np.isfinite(table).all():
        raise ValueError(
            f"{int((~np.isfinite(table)).sum())} entries of the table are not finite. A "
            "decomposition needs every cell: one hole poisons its row and its column"
        )
    mu = float(table.mean())
    row = table.mean(axis=1)
    column = table.mean(axis=0)
    alpha, beta = row - mu, column - mu
    # Mean squares by dot products. `np.square` would copy the table on every null drawn.
    floor = _ROUNDING * float(np.vdot(table, table)) / table.size
    if float(alpha @ alpha) / alpha.size <= floor:
        alpha = np.zeros_like(alpha)
    if float(beta @ beta) / beta.size <= floor:
        beta = np.zeros_like(beta)
    return Decomposition(
        mu=mu, alpha=alpha, beta=beta, h=table - row[:, None] - column[None, :] + mu
    )


def sum_squares(matrix: np.ndarray) -> float:
    """The sum of squared entries: the squared Frobenius norm, also known as the energy.

    A share of it is a share of variance. The squared singular values of a matrix add up to
    it, so the sum of squares of `H-hat` is the total that Stage 5a splits into components.
    Sums of squares add: `H-hat` expects that of `H` plus that of the noise, which is why the
    two can be separated. The interaction sum of squares of a two-way analysis of variance
    is `S` times that of `H-hat` (`ms_interaction`).
    """
    return float(np.sum(np.square(matrix)))


def noise_matrix(values: np.ndarray) -> np.ndarray:
    """`e[l, w, s]`: each replicate's deviation from its cell mean (outline 4.6). `(L, W, S)`.

    It recovers that run's noise draw up to the cell's average noise: `eps - eps-bar`. So
    every cell sums to zero over seeds, and its entries have variance `(S - 1) / S` times the
    noise variance, not the noise variance itself.

    It still holds the run shifts. They are part of a replicate's noise, and they are the
    part that row centring keeps out of `H-hat`.
    """
    return values - cell_means(values)[:, :, None]


# --------------------------------------------------------------------------
# 4.2 The exact noise null
# --------------------------------------------------------------------------


def _half_difference(values: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """`D[l, w]`: half the difference of two half-means of each learner's seeds. `(L, W)`.

    `signs` is `(L, S)`: +1 for the seeds of a learner's first half, -1 for those of its
    second and 0 for a seed left out, with `m = S // 2` of each sign in every row. `A1 - A2`
    is the signed sum over `m`, and `D` is half of that.

    With an odd `S` one seed is left out, so `D` averages over `2m` seeds, not `S`. It is
    multiplied by `sqrt(2m / S)` to bring its variance back to that of a cell mean.

    Every split goes through this one expression, a random one and the stack split alike. So
    a random split that repeats the stack split gives the same floats, and a count of the
    splits at least as large sees a tie as a tie.
    """
    n_seeds = values.shape[2]
    half = n_seeds // 2
    difference = (values @ signs[:, :, None])[:, :, 0] / (2 * half)
    if n_seeds % 2:
        difference *= math.sqrt(2 * half / n_seeds)
    return difference


def _split_difference(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random even split of each learner's seeds, as `D` before any centring. `(L, W)`.

    It draws from `rng` once: the shuffle of the signs.
    """
    n_learners, _, n_seeds = _sizes(values)
    half = n_seeds // 2
    # One row of signs per learner: +1 for the first half, -1 for the second, 0 for a seed
    # left out. Shuffling each row on its own is the learner's own split.
    signs = np.zeros((n_learners, n_seeds))
    signs[:, :half] = 1.0
    signs[:, half : 2 * half] = -1.0
    return _half_difference(values, rng.permuted(signs, axis=1))


def split_null(values: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One draw of the seed-split null: an `(L, W)` matrix with the noise of `H-hat` and no `H`.

    For each learner separately, shuffle its `S` seeds. With `m = S // 2`, average the first
    `m` into `A1[l]` and the next `m` into `A2[l]`, take `D = (A1 - A2) / 2`, and double
    centre `D` (outline 4.2).

    * **The signal cancels exactly.** Both halves hold the same `mu + alpha + beta + H`, so
      `D` is noise alone, however large `H` is.
    * **The noise has the covariance of `H-hat`'s.** `D[l]` is a signed sum of that learner's
      `S` noise vectors over `S`, and the cell mean is their plain sum over `S`. Signs do not
      change a covariance. So unequal cell variances, run shifts and words that fluctuate
      together within a run all arrive in the null as they arrive in `H-hat`, and the row
      centring removes the run shifts from both alike.
    * **Odd `S`.** One seed is left out, so `D` averages over `2m` seeds, not `S`. It is
      multiplied by `sqrt(2m / S)` to bring its variance back to that of `H-hat`.
    * **Each learner is split on its own**, because no run shares its randomness with a run
      of another learner (`config.derive_seed`). Seed 3 of one learner is not paired with
      seed 3 of another.

    Averaged over every possible split of one array, the sum of squares of this matrix is exactly
    `(L - 1)(W - 1) * ms_error / S`, with `ms_error` from :func:`mean_squares`. That identity
    is why reliability tracks `1 - 1 / F`.

    The null is built from the seeds and inherits whatever they contain. It needs them to be
    independent draws. A pattern that each seed carries on its own is noise it measures, and
    something a group of seeds shares is noise it misses. Seeds share only their stack, and
    :func:`stack_split` checks that (outline 4.4).
    """
    return double_centre(_split_difference(values, rng)).h


def split_nulls(values: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """`n_splits` draws of :func:`split_null` from `default_rng(seed)`, stacked `(n, L, W)`.

    The same seed gives the same draws. Stages 4, 5a and 5b each call this with
    `cfg.analysis.seed`, so the interaction sum of squares, every singular value and every feature
    are judged against the very same null matrices. Draw the nulls anew for one of them and
    its threshold does not belong with the others.

    **The tail of these draws is too thin when `S` is small.** Their mean sum of squares is exact.
    Their spread is not, for two reasons. All the splits of one array are centred on that
    array's own estimate of the noise, and the error of that estimate is not in them. And
    each seed's own squared length is the same in every split, so only the cross terms vary.
    Both shrink as `S` grows. Until then a 95th-percentile bar read from these draws passes a
    pure-noise array more often than 5%. In simulation with independent noise the sum of squares of
    `H-hat` cleared it in about 35% of arrays at `S = 2`, 12% at `S = 4`, 9% at `S = 6` and
    6% at `S = 24`. The slow tests in `tests/test_variance.py` pin these.

    With two seeds a learner has one split and its mirror image, so the draws barely differ
    and a percentile of them means nothing.

    :func:`split_differences` gives the same draws before they are double centred.
    """
    if n_splits < 1:
        raise ValueError(f"need at least one split, got {n_splits}")
    rng = np.random.default_rng(seed)
    return np.stack([split_null(values, rng) for _ in range(n_splits)])


def split_differences(values: np.ndarray, n_splits: int, seed: int) -> np.ndarray:
    """The draws of :func:`split_nulls` before they are double centred, stacked `(n, L, W)`.

    Entry `i` is the half-difference `D` of the `i`-th random split from `default_rng(seed)`,
    and double centring it gives entry `i` of `split_nulls(values, n_splits, seed)`: the two
    make the same draws in the same order.

    A row of `D` is one learner's own split and holds nothing of another learner. Double
    centring ends that, since taking the column means out mixes the learners. So a question
    put to one learner alone, as the pilot puts its stack check, is asked of these rows with
    only each row's own mean taken out.
    """
    if n_splits < 1:
        raise ValueError(f"need at least one split, got {n_splits}")
    rng = np.random.default_rng(seed)
    return np.stack([_split_difference(values, rng) for _ in range(n_splits)])


def _null_sum_squares(nulls: np.ndarray) -> np.ndarray:
    """The sum of squares of each null matrix. `(n, L, W)` in, `(n,)` out."""
    if nulls.ndim != 3:
        raise ValueError(f"expected nulls of shape (n, L, W), got {nulls.shape}")
    return np.sum(np.square(nulls), axis=(1, 2))


def permutation_p(null: np.ndarray, observed: np.ndarray | float) -> np.ndarray:
    """`(1 + #{null at least as large}) / (1 + n)`, counting over the first axis of `null`.

    The p-value of a statistic set against `n` draws of it. The observed value counts as one
    more draw. That is what makes the p exact when the observed value is as likely as any
    draw, and why it is never 0.

    A tie counts for the null, and so does a null within rounding of the observed value, one
    part in `1e12`. The last bit of a float would otherwise decide the count wherever a draw
    repeats the observed value: a seed split of few seeds repeats the stack split, and with
    two learners every alignment is 1.
    """
    at_least = null >= observed - 1e-12 * np.abs(observed)
    return (1.0 + at_least.sum(axis=0)) / (1.0 + len(null))


# --------------------------------------------------------------------------
# 4.2 The stack split: the check that sharing a stack left nothing in common
# --------------------------------------------------------------------------


def _stack_signs(stacks: np.ndarray, n_learners: int, n_seeds: int) -> np.ndarray:
    """The signs of the stack split, `(L, S)`: +1 for the seeds of the lower-numbered half of
    a learner's stacks and -1 for the seeds of the upper half.

    `LexlearnError` unless every learner holds an even number of stacks, all of one size.
    :func:`stack_split` gives the reasons.
    """
    labels = np.asarray(stacks)
    if labels.shape != (n_learners, n_seeds) or labels.dtype.kind not in "iu":
        raise ValueError(
            f"expected stacks[L, S] of whole numbers for {n_learners} learners and {n_seeds} "
            f"seeds, got {labels.dtype} of shape {labels.shape}"
        )
    signs = np.empty((n_learners, n_seeds))
    for learner, row in enumerate(labels):
        numbers, sizes = np.unique(row, return_counts=True)
        if len(numbers) % 2 or sizes.min() != sizes.max():
            if len(numbers) == 1:
                held = f"all {n_seeds} of its seeds in one stack"
            else:
                of = ", ".join(str(size) for size in sizes.tolist())
                held = f"its {n_seeds} seeds in {len(numbers)} stacks of {of}"
            raise LexlearnError(
                f"the stacks cannot be set against each other: learner {learner + 1} of "
                f"{n_learners} trained {held}. The stack split takes one half of a learner's "
                "stacks from the other half, so every learner needs an even number of "
                "stacks, all of one size. With one stack, what the stack left on its members "
                "is in every seed alike and cannot be told from H at all. Train every "
                "learner in an even number of stacks, `design.stacks`, and train the design "
                "again"
            )
        signs[learner] = np.where(row <= numbers[len(numbers) // 2 - 1], 1.0, -1.0)
    return signs


def stack_difference(values: np.ndarray, stacks: np.ndarray) -> np.ndarray:
    """The stack split before any centring: `D[l, w]`, one half of learner `l`'s stacks
    against the other. `(L, W)`.

    `stacks` is `(L, S)`: the stack of every replicate, numbered from 1 within its learner
    (:class:`AcquisitionArray`). Per learner, `D` is the mean over the seeds of the
    lower-numbered half of its stacks, minus the mean over the seeds of the upper half,
    halved. With two stacks that is stack 1 against stack 2.

    It is the `D` of :func:`split_null` for one chosen split, by the same arithmetic. A row
    holds one learner's own stacks and nothing of another learner. :func:`stack_split` says
    what it carries and which layouts are refused.
    """
    n_learners, _, n_seeds = _sizes(values)
    return _half_difference(values, _stack_signs(stacks, n_learners, n_seeds))


def stack_split(values: np.ndarray, stacks: np.ndarray) -> np.ndarray:
    """The one split that sets each learner's stacks against each other. `(L, W)`.

    :func:`stack_difference`, double centred exactly as :func:`split_null` centres a random
    split (outline 4.2, "The stack split").

    * **What a random split cannot see.** A stack deals its members' dropout masks from one
      generator (outline, Stage 1). Suppose a stack left something in common on its members:
      noise `c`, one draw per learner, word and stack, of variance `sc^2`, beside the seed
      noise of variance `sigma^2`. With two stacks of `S / 2` it reaches the cell mean, whose
      noise then has variance `sc^2 / 2 + sigma^2 / S`. A random even split puts seeds of
      both stacks in each half, so most of `c` cancels: its `D` has variance
      `sc^2 / (2 (S - 1)) + sigma^2 / S`. The nulls would read too low, and every threshold
      with them.
    * **This split keeps it whole.** One stack against the other has variance
      `sc^2 / 2 + sigma^2 / S`, exactly the noise variance of the cell mean. Under
      independent noise its sum of squares therefore expects
      `(L - 1)(W - 1) * sc^2 * (S - 2) / (2 (S - 1))` more than a random split's, and the
      same as a random split's when `sc` is 0.
    * **The test.** If a learner's seeds are exchangeable, this is one more even split, as
      likely as any that :func:`split_nulls` draws, so its sum of squares is one more draw of
      theirs and :func:`permutation_p` of the two is an exact p-value. A run shift and
      words that fluctuate together within a run are ordinary noise. They reach every split
      alike and do not trip it.
    * **Two seeds find nothing.** With one seed to a stack, every split of a learner is this
      one or its mirror image. The extra sum of squares above is 0 and no mark can show.

    `LexlearnError` unless every learner holds an even number of stacks, all of one size.
    The halves must be equal for `D` to carry the variance of a cell mean, as in
    :func:`split_null`, and a stack is not cut. With one stack there is nothing to set it
    against: what the stack left on its members is in every seed alike, and cannot be told
    from `H` at all.

    The slow tests in `tests/test_variance.py` pin the sum of squares formula and the size of the
    test, with and without run shifts and clustered words.
    """
    return double_centre(stack_difference(values, stacks)).h


# --------------------------------------------------------------------------
# 4.3 How much of H is real
# --------------------------------------------------------------------------


def reliability(h: np.ndarray, nulls: np.ndarray) -> float:
    """The share of the observed interaction variance that is true interaction (outline 4.3).

    `1 - mean(sum_squares(N)) / sum_squares(h)`, with `N` running over the seed-split nulls. The
    sum of squares of `H-hat` expects that of `H` plus that of the noise, and the mean over
    the nulls estimates the noise's.

    **Not clipped.** With no true interaction the estimate scatters around zero and is
    negative about half the time. A value near or below zero is the finding "mostly noise".
    Clipping it at zero would bias every average of it upward.
    """
    observed = sum_squares(h)
    if observed == 0.0:
        raise ValueError(
            "the interaction's sum of squares is zero, so its reliability is undefined"
        )
    return float(1.0 - _null_sum_squares(nulls).mean() / observed)


def mean_squares(values: np.ndarray) -> dict[str, float]:
    """The classical two-way analysis of variance, kept as the familiar reference.

    With `cell` the mean over seeds, `run` the mean over words of one run and `row` the mean
    of one learner:

    ==================  =======================================================  ===============
    key                 definition                                               expectation
    ==================  =======================================================  ===============
    ``ms_interaction``  `S * sum_squares(H-hat) / ((L - 1)(W - 1))`              see below
    ``ms_error``        `sum((values - cell - run + row) ** 2) / (L(W-1)(S-1))`  `v - c`
    ``ms_pooled``       `sum((values - cell) ** 2) / (L W (S-1))`                `v`
    ``ms_run``          `W * sum((run - row) ** 2) / (L (S-1))`                  `v + (W - 1) c`
    ``var_run``         `max((ms_run - ms_error) / W, 0)`                        `c`
    ``f``               `ms_interaction / ms_error`
    ``df_interaction``  `(L - 1)(W - 1)`
    ``df_error``        `L (W - 1)(S - 1)`
    ``p_value``         upper tail of `F(df_interaction, df_error)` at `f`
    ==================  =======================================================  ===============

    `v` is the mean variance of one acquisition point over seeds. `c` is the mean covariance
    between two words of one run. `ms_interaction` expects
    `(v - c) + S * sum_squares(H) / ((L - 1)(W - 1))`.

    **Under a run shift plus independent word noise** of variance `sigma^2`, `c` is the run
    variance and `v` is `sigma^2 + run variance`. Then `ms_error` expects `sigma^2`,
    `ms_pooled` expects `sigma^2 + run variance`, `ms_run` expects
    `sigma^2 + W * run variance` and `var_run` expects the run variance.

    * **`ms_error` is the run-adjusted error term**: word by seed within learner. It is the
      noise that reaches `H-hat`, because row centring removes a run's shift from both. That
      holds for any word covariance: `ms_error` expects the mean of the `W - 1` eigenvalues
      of the centred word covariance, and the noise sum of squares of `H-hat` expects `(L - 1) / S`
      times their sum.
    * **`ms_pooled` is not.** It is the plain within-cell variance and it keeps the run
      shifts, so it overstates the noise in `H-hat` by `run variance / sigma^2`. An F built
      on it is too small and finds too little.
    * **`var_run` is the mean covariance between two words of a run, and a run shift is one
      source of it.** Related words that fluctuate together within a run are another, and
      `var_run` cannot tell the two apart. With 30 words in clusters of 5 that correlate at
      0.6 and no run shift at all, it expects `0.083 sigma^2`, and `ms_error` expects
      `0.917 sigma^2`: `rho (k - 1) / (W - 1)`, and one minus that. So a positive `var_run`
      does not show that runs differ in speed, and `ms_error` is below `sigma^2` whenever
      words of a run go together.
    * **`p_value` assumes independent noise.** Related words that fluctuate together within a
      run leave fewer effective degrees of freedom than the F distribution is given. It is a
      reference. The seed-split null is the test.

    The three are tied by `W * ms_pooled = (W - 1) * ms_error + ms_run`. `var_run` is floored
    at zero, so it reads a little high when `c` is near zero, and reads zero when words of a
    run move against each other.

    `ValueError` when `ms_error` is rounding: the replicates then differ by a run shift at
    most. In floating point such an array does not give an error term of exactly zero. It
    gives about `1e-31` of the mean squared value, and on acquisition points near 14 an F of
    about `1e29`.
    """
    from scipy import stats

    n_learners, n_words, n_seeds = _sizes(values)
    cell = values.mean(axis=2)
    run = values.mean(axis=1)
    row = values.mean(axis=(1, 2))
    within = values - cell[:, :, None]
    run_shift = run - row[:, None]

    df_interaction = (n_learners - 1) * (n_words - 1)
    df_error = n_learners * (n_words - 1) * (n_seeds - 1)
    ms_interaction = n_seeds * sum_squares(double_centre(cell).h) / df_interaction
    ms_error = sum_squares(within - run_shift[:, None, :]) / df_error
    ms_pooled = sum_squares(within) / (n_learners * n_words * (n_seeds - 1))
    ms_run = n_words * sum_squares(run_shift) / (n_learners * (n_seeds - 1))
    if ms_error <= _ROUNDING * float(np.mean(np.square(values))):
        raise ValueError(
            "the replicates differ by nothing beyond a run shift, so there is no noise to "
            "set the interaction against"
        )
    f = ms_interaction / ms_error
    return {
        "ms_interaction": ms_interaction,
        "ms_error": ms_error,
        "ms_pooled": ms_pooled,
        "ms_run": ms_run,
        "var_run": max((ms_run - ms_error) / n_words, 0.0),
        "f": f,
        "df_interaction": float(df_interaction),
        "df_error": float(df_error),
        "p_value": float(stats.f.sf(f, df_interaction, df_error)),
    }


def sigma_word(values: np.ndarray) -> float:
    """`sqrt(ms_error)`: the word-level noise of one acquisition point, run shifts taken out.

    This is the `sigma` of the outline's seed budget and of `design.detection_threshold`. The
    standard deviation over a cell's seeds, `sqrt(ms_pooled)`, is larger: it also holds the
    run shifts that never reach `H-hat`.

    When related words fluctuate together within a run, their mean covariance is taken out
    along with the run shift, so this reads below the standard deviation of one word's own
    noise. It is still the noise that reaches `H-hat`: see :func:`mean_squares`.
    """
    return math.sqrt(mean_squares(values)["ms_error"])


def mp_edge(sigma: float, n_seeds: int, n_learners: int, n_words: int) -> float:
    """The Marchenko-Pastur edge: `(sigma / sqrt(S)) * (sqrt(L - 1) + sqrt(W - 1))`.

    Where the largest singular value of `H-hat` would sit, in the large-matrix limit, if `H`
    were zero and the noise independent with standard deviation `sigma` per acquisition point.
    Pass the run-adjusted `sigma`, :func:`sigma_word`.

    **A reference, never the threshold.** Words that fluctuate together within a run push
    noise singular values past this edge, and it then passes a component that is not there.
    The seed-split null decides.
    """
    if n_learners < 2 or n_words < 2 or n_seeds < 1 or sigma < 0:
        raise ValueError(
            "need sigma >= 0, at least one seed, two learners and two words, got "
            f"{sigma}, {n_seeds}, {n_learners} and {n_words}"
        )
    return sigma / math.sqrt(n_seeds) * (math.sqrt(n_learners - 1) + math.sqrt(n_words - 1))


# --------------------------------------------------------------------------
# 4.4 Structure that mimics interaction
# --------------------------------------------------------------------------


def tukey_share(decomposition: Decomposition) -> float:
    """The share of `sum_squares(h)` that lies along `alpha x beta`: Tukey's one degree of freedom.

    `(alpha @ h @ beta) ** 2 / (|alpha|^2 * |beta|^2) / sum_squares(h)`, between 0 and 1.

    It flags main effects posing as an interaction, and it has two signatures (outline 4.4).
    Each needs the number from both scales.

    * **High on the raw scale and near 0 on the log scale: a product.** Speed times
      difficulty has no interaction on the log scale. On the raw scale double centring
      cannot remove the product, and leaves a rank-one `h` lined up with both main effects.
      The raw component is a scale artifact until shown otherwise.
    * **Near 0 on the raw scale and high on the log scale: a sum seen through the log.** The
      log of `mu + alpha + beta` is not a sum. Its first leftover term is
      `-alpha * beta / mu^2`, which again lines up with both main effects. The log component
      is a scale artifact until shown otherwise.

    The second signature is "high", not "near 1". A product leaves exactly `alpha x beta` on
    the raw scale. A sum leaves it on the log scale only to first order: with no noise the
    log share measured 0.9998 for main effects of 1% and 2% of the mean, about 0.97 for 10%
    and 20%, and about 0.9 for 15% and 30%.

    **It is a share of the observed sum of squares, noise included, so read it against `reliability`
    on the same scale.** Noise does not lie along `alpha x beta`. It dilutes the share, and
    the gap below 1 falls as `1 / S`: a pure product read from few seeds can sit well under
    1. What the share can reach is about the reliability. A sum with no interaction, read on
    the log scale under noise, gave shares from 0.64 to 0.91 over 20 arrays, each within 0.05
    of that array's log-scale reliability: all of the reliable interaction was the artifact.
    Those arrays had 10 learners, 60 words and 48 seeds, main effects of 7.5% and 15% of the
    mean, and noise of 4%. A share far below the reliability says the scale holds
    interaction off `alpha x beta`.

    Near 0 on both scales, neither artifact shows above the noise. This number does not
    choose a scale. The tests in `tests/test_variance.py` pin both signatures.

    `ValueError` when a main effect or the interaction is zero everywhere, a float zero
    included. A table with no learner effect comes back from :func:`double_centre` with
    `alpha` as exact zeros. A table with no interaction still double centres to an `h` of
    rounding, and a `Decomposition` built by hand can hold a main effect of rounding. A share
    along rounding is a number that means nothing, so both are refused too.
    """
    alpha, beta, h = decomposition.alpha, decomposition.beta, decomposition.h
    # The mean square of each part. With `mu ** 2` they add up to the table's own.
    parts = (
        float(alpha @ alpha) / alpha.size,
        float(beta @ beta) / beta.size,
        sum_squares(h) / h.size,
    )
    if min(parts) <= _ROUNDING * (decomposition.mu**2 + sum(parts)):
        raise ValueError(
            "the share along alpha x beta is undefined when a main effect or the interaction "
            "is zero everywhere"
        )
    return float(alpha @ h @ beta) ** 2 / (
        float(alpha @ alpha) * float(beta @ beta) * sum_squares(h)
    )


# --------------------------------------------------------------------------
# The stage, as tables
# --------------------------------------------------------------------------


def decompose(
    array: AcquisitionArray, n_splits: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stage 4 on one scale: the `interaction` rows and the `variance` rows.

    `interaction` holds one row per cell: its mean, its standard deviation over seeds, both
    main effects and `H-hat`. `variance` holds every name in :data:`STATISTICS` once, in that
    order. Both carry `array.scale`. Call it once per look and stack the results: each look
    can put structure into `H-hat` that the others do not. On `level` there is no learner
    effect, so `alpha` is 0 in every row and `tukey_share` is null, the only null the table
    can hold: a null in any other row is refused with `ValueError`.

    The nulls are `split_nulls(array.values, n_splits, seed)`. Pass `cfg.analysis.seed`, as
    Stages 5a and 5b do, so all three judge against the same draws.

    `sum_squares_null_mean` and `expected_noise_sum_squares` estimate the same quantity two ways, by
    splitting and by formula, and agree up to the scatter of the splits. `d_star` and
    `mp_edge` are built from `sigma_word`, so both assume independent noise.

    `sum_squares_null_p95` is the plain percentile of the null sums of squares. At small `S` it is
    not a 5% bar: see :func:`split_nulls`.

    `sum_squares_stack_split` is the sum of squares of :func:`stack_split` on `array.stacks`, and
    `stack_split_p` is :func:`permutation_p` of it against the sums of squares of those same nulls.
    An array whose stacks cannot be set against each other is refused with the
    `LexlearnError` of :func:`stack_split`, before a null is drawn: the check is never left
    out and never written as a blank.
    """
    import pandas as pd

    values = array.values
    n_learners, n_words, n_seeds = _sizes(values)
    stack_sum_squares = sum_squares(stack_split(values, array.stacks))
    cell = cell_means(values)
    parts = double_centre(cell)
    nulls = split_nulls(values, n_splits, seed)
    null_sum_squares = _null_sum_squares(nulls)
    squares = mean_squares(values)
    sigma = math.sqrt(squares["ms_error"])

    interaction = pd.DataFrame(
        {
            "scale": pd.array([array.scale] * cell.size, dtype="string"),
            "config": pd.array(np.repeat(array.configs, n_words), dtype="string"),
            "word": pd.array(np.tile(array.words, n_learners), dtype="string"),
            "cell_mean": cell.ravel(),
            "cell_sd": values.std(axis=2, ddof=1).ravel(),
            "alpha": np.repeat(parts.alpha, n_words),
            "beta": np.tile(parts.beta, n_learners),
            "h": parts.h.ravel(),
        }
    )

    statistics = {
        "n_learners": n_learners,
        "n_words": n_words,
        "n_seeds": n_seeds,
        "n_splits": n_splits,
        "grand_mean": parts.mu,
        "sum_squares_h": sum_squares(parts.h),
        "sum_squares_null_mean": null_sum_squares.mean(),
        "sum_squares_null_p95": np.percentile(null_sum_squares, 95.0),
        "reliability": reliability(parts.h, nulls),
        "f_interaction": squares["f"],
        "f_p_value": squares["p_value"],
        "ms_interaction": squares["ms_interaction"],
        "ms_error": squares["ms_error"],
        "ms_pooled": squares["ms_pooled"],
        "var_run": squares["var_run"],
        "sigma_word": sigma,
        "sigma_cell": math.sqrt(squares["ms_pooled"]),
        "d_star": detection_threshold(sigma, n_seeds, n_learners, n_words),
        "mp_edge": mp_edge(sigma, n_seeds, n_learners, n_words),
        # No learner effect, as on `level`, leaves no alpha x beta direction to share along.
        "tukey_share": tukey_share(parts) if parts.alpha.any() else math.nan,
        "expected_noise_sum_squares": (n_learners - 1)
        * (n_words - 1)
        * squares["ms_error"]
        / n_seeds,
        "sum_squares_stack_split": stack_sum_squares,
        "stack_split_p": permutation_p(null_sum_squares, stack_sum_squares),
    }
    # `value` is nullable for `tukey_share` alone, so every other row is checked here.
    blank = [
        name for name, value in statistics.items() if name != "tukey_share" and math.isnan(value)
    ]
    if blank:
        raise ValueError(f"the statistics {blank} came out null; only `tukey_share` may")
    variance = pd.DataFrame(
        {
            "scale": pd.array([array.scale] * len(STATISTICS), dtype="string"),
            "statistic": pd.array(list(STATISTICS), dtype="string"),
            "value": np.array([statistics[name] for name in STATISTICS], dtype=np.float64),
        }
    )
    return schemas.validate(interaction, "interaction"), schemas.validate(variance, "variance")


# --------------------------------------------------------------------------
# 4.5 The mixed model, held in reserve
# --------------------------------------------------------------------------


def fit_mixed_model(array: AcquisitionArray) -> dict[str, float]:
    """The crossed mixed model of outline 4.5. **A stub: it raises `NotImplementedError`.**

    It is needed in three cases, and in none of them is the balanced analysis above enough:
    cells are missing, seed counts differ between configurations, or a reader wants variance
    components with intervals. :func:`load_array` refuses the first two, so an array that
    cannot be balanced has no other route.

    The model is `A = mu + learner + word + learner by word + run within learner + residual`,
    with every term but `mu` random. Fit it by REML, or as a Bayesian hierarchical model with
    proper, weakly informative priors on the variances. It must return the variance of each
    term by name.

    The check to write first: on a balanced array its estimates match the moment estimates
    of :func:`mean_squares`. The residual variance is `ms_error`, the run variance is
    `var_run`, and the learner-by-word variance is `(ms_interaction - ms_error) / S`.

    The trap is the run term. Leave it out and the run shifts land in the residual, which is
    the `ms_pooled` mistake again: the noise is overstated and the interaction understated.
    """
    raise NotImplementedError(
        "fit_mixed_model is held in reserve (outline 4.5) and is not written. A balanced, "
        "complete array goes through variance.decompose"
    )
