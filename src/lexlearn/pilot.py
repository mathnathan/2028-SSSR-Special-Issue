"""Stage 3, the pilot: the three jobs to finish before the full array is run.

The outline asks for a pilot first (Stage 3): the study's eight learners, the full core and
24 seeds per cell. This module reads that pilot's acquisition points, `values[L, W, S]`,
and answers three questions in order of importance. Then it turns the answers into a seed
budget.

1. **sigma.** How much one acquisition point moves from seed to seed. There are two numbers and
   they are not the same. :func:`sigma_cell` is what a cell's seeds scatter by. It holds the
   shift a run gives to all of its words. `variance.sigma_word` has that shift taken out. It
   is the noise that reaches `H-hat`, so it is the one that sets the seed budget. Passing
   `sigma_cell` to the budget buys seeds for noise that row centring already removed.
2. **Exchangeability.** The seed-split null is built from the seeds and inherits whatever they
   contain. It needs the seeds to be independent draws, not to be alike: a pattern that each
   seed carries on its own is ordinary noise, which the null measures (outline 4.4). What
   would break it is something a group of seeds shares, and by design seeds share one thing:
   the replicates of a learner train in an even number of stacks, and a stack deals its
   members' dropout masks from one generator. :func:`report` sets one half of a learner's
   stacks against the other
   (`variance.stack_split`) and asks whether that split holds a larger sum of squares than
   the random seed splits do. It is the check that sharing a stack left nothing in common, and the
   pilot is where a mark would first show.
3. **Checkpoint resolution.** An acquisition point is known only to within the checkpoint spacing.
   The rounding variance must be under 5% of `sigma_word ** 2` on the grid the full array
   will train on. :func:`thinning_check` measures how far acquisition points move on a grid
   half as dense, and the mean square of that move, `thinning_rms ** 2`, must be under 5% of
   `sigma_word ** 2` as well.

One trap gives a number and no error. **The 5% bar belongs to one grid, and a pilot can be
scored on another.** The rounding share of a scored grid is about a quarter of the share of
the grid half as dense, so a pilot scored more densely than the full array can pass while the
grid the full array trains on fails. The pilot rerun is scored on base.yaml's own grid, so
its `rounding_share` is the row that counts. :func:`report` writes both and
:data:`STATISTICS` says which is which.

The seed budget rests on formulas that assume independent noise. They size the array before
it is run. The seed-split null judges it afterwards.

numpy at import. pandas is imported inside the function that needs it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Final

import numpy as np

from lexlearn import LexlearnError, schemas
from lexlearn.acquisition import rounding_variance
from lexlearn.design import detection_threshold, seeds_to_detect, seeds_to_name
from lexlearn.variance import (
    AcquisitionArray,
    double_centre,
    mean_squares,
    permutation_p,
    split_differences,
    split_nulls,
    stack_difference,
    sum_squares,
)

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

    from lexlearn.config import RootConfig

__all__ = [
    "POOLED",
    "STATISTICS",
    "report",
    "sigma_cell",
    "thinning_check",
]

#: Every statistic :func:`report` can write to the `pilot` table.
#:
#: ===========================  ========================================================
#: ``n_learners`` ...           `L`, `W` and `S` of the pilot. Pooled row only
#: ``sigma_cell``               seed-to-seed standard deviation of an acquisition point in a cell
#: ``sigma_word``               the same with run shifts taken out. The sigma of the budget
#: ``var_run``                  mean covariance of two words of a run. A run shift is one source
#: ``cell_sd_p10`` ...          10th, 50th and 90th percentile of the cells' standard deviations
#: ``stack_sum_squares_ratio``  sum of squares of the stack split over the seed splits' mean
#: ``stack_split_p``            share of the seed splits that reach the stack split's sum of squares
#: ``rounding_variance``        `spacing ** 2 / 12` on the log2 scale, for the scored grid
#: ``rounding_share``           that over `sigma_word ** 2`: the share on the scored grid
#: ``rounding_share_thinned``   the same share on the thinned grid, half as dense
#: ``thinning_rms`` ...         how far acquisition points move from the scored grid to the thinned
#: ``thinning_share``           `thinning_rms ** 2` over `sigma_word ** 2`: the outline holds it
#:                              under 5%
#: ``d_star``                   detection threshold at the pilot's `S`, from `sigma_word`
#: ``seeds_to_detect_<d>``      seeds that bring `d*` down to `d` times `sigma_word`
#: ``seeds_to_name_<d>``        seeds that put such a component at 2.5 times `d*`
#: ===========================  ========================================================
#:
#: `<d>` stands for each size in `analysis.detectable`, written with `f"{d:g}"`. The resolution
#: statistics appear on the `log2` scale only, on the pooled row.
#:
#: **On `level`.** No run can be shifted, so `var_run` is 0 there and says nothing
#: (`variance.STATISTICS`). `sigma_cell`, `sigma_word`, the cell percentiles and `d_star` are
#: in shares of the core, not in log2 examples. The `seeds_to_*` rows depend on `d`, `L` and
#: `W` alone, so they repeat on every look.
#:
#: **Which grid a resolution row describes.** The scored grid is the one the runs were scored
#: on, `checkpoints.per_doubling` to a doubling. The thinned grid is every second checkpoint
#: of it. `rounding_variance` and `rounding_share` describe the scored grid,
#: `rounding_share_thinned` the thinned grid, and the five `thinning_*` rows the move from one
#: to the other. **The 5% bar applies to the grid the full array will train on.** Runs scored
#: on base.yaml's own grid, as the pilot rerun's are, hold `rounding_share` under 0.05. Runs
#: scored twice as densely as the full array would hold `rounding_share_thinned`:
#: `rounding_share` is about a quarter of it there and can pass while the full array's grid
#: fails.
#:
#: **How to read the two stack rows.** The stack split sets one half of a learner's stacks
#: against the other (`variance.stack_split`). With nothing left by a stack the ratio
#: scatters around 1 and the p is uniform. Noise common to a stack, of variance `sc^2` in a
#: cell beside seed noise of variance `sigma^2`, puts the ratio near
#: `(sc^2 / 2 + sigma^2 / S) / (sc^2 / (2 (S - 1)) + sigma^2 / S)` and makes the p small. The
#: p is one-sided and exact when a learner's seeds are exchangeable. A run shift and words
#: that fluctuate together within a run do not move it. What counts as a mark, on which look,
#: is in `variance.STATISTICS`.
#:
#: The pooled rows double centre the split, as `H-hat` is double centred, so they ask about
#: the noise that reaches `H-hat`. Their p is the `stack_split_p` of the `variance` table on
#: the same array. A learner's rows take that learner's own row of the split with only the
#: row's own mean out, against the same quantity from each seed split. One learner's mark is
#: then not thinned by the learners that have none. A mark that is the same for every
#: learner shows there too, where the pooled rows cannot see it: double centring takes it
#: out as a word effect, and it never reaches `H-hat`.
#:
#: **A learner's p is coarse when seeds are few.** One learner has `C(S, S / 2) / 2`
#: halvings of its seeds: 3 at 4 seeds, 10 at 6, 35 at 8, 462 at 12. Its own sum of squares takes
#: one value for each, and a random split repeats the stack split or beats it with a chance of at
#: least one over that count. So with nothing left by a stack, a learner's p is at or under 0.05
#: less often than 5% of the time, by the count alone. At 1,000 splits: never at 2, 4 or 6 seeds,
#: for 3.3% of learners at 8, 4.6% at 10, 4.9% at 12, and 5% from 16 on. At 99 splits the figure at
#: 8 seeds is 3.6%, and 24,000 simulated learners gave 3.6%. The test stays exact and loses power:
#: with 6 seeds or fewer a learner's own row can show nothing. The pooled rows are far finer, since
#: the learners' halvings multiply: six learners of 4 seeds have 23,328 patterns. A learner's p is
#: one of `L` values, so set the smallest against `0.05 / L`. With 2 seeds, one to a stack, every
#: split is the stack split: a learner's ratio is 1 to rounding and its p exactly 1, the pooled p
#: has no power either, and nothing can show. A slow test in `tests/test_pilot.py` pins the size at
#: 12 seeds and at 4.
#:
#: **Read the log2 rows first.** Both scales keep the size of the test, and the size on
#: `level` is not pinned by a test. But a mark that adds on the log2 scale is a factor on the
#: raw scale, where a cell's noise grows with the cell's size and a few large cells carry the
#: sum of squares. Over 300 arrays of 4 learners by 60 words by 12 seeds, with main effects of one
#: doubling and a stack effect a quarter of the word noise, the pooled p was at or under 0.05
#: in 89% of arrays on log2 and in 25% on raw. With main effects of a quarter doubling it was
#: 87% and 80%.
STATISTICS: Final[tuple[str, ...]] = (
    "n_learners",
    "n_words",
    "n_seeds",
    "sigma_cell",
    "sigma_word",
    "var_run",
    "cell_sd_p10",
    "cell_sd_p50",
    "cell_sd_p90",
    "stack_sum_squares_ratio",
    "stack_split_p",
    "rounding_variance",
    "rounding_share",
    "rounding_share_thinned",
    "thinning_rms",
    "thinning_max",
    "thinning_expected_rms",
    "thinning_ratio",
    "thinning_share",
    "d_star",
    "seeds_to_detect_<d>",
    "seeds_to_name_<d>",
)

#: The `config` label of a statistic pooled over the learners.
POOLED: Final[str] = "all"


# --------------------------------------------------------------------------
# Job 1: sigma
# --------------------------------------------------------------------------


def _array(values: np.ndarray) -> np.ndarray:
    """`values` as float64, refused unless it is `(L, W, S)` with at least two seeds."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 3 or array.shape[2] < 2:
        raise ValueError(
            f"expected values[L, W, S] with at least two seeds, got an array of shape {array.shape}"
        )
    return array


def sigma_cell(values: np.ndarray) -> float:
    """The seed-to-seed standard deviation of an acquisition point within a cell.

    The square root of the mean within-cell variance, `ddof=1`, over every cell of
    `values[L, W, S]`. Variances are averaged, not standard deviations: the mean of standard
    deviations is biased low and does not pool.

    **This is not the sigma of the seed budget.** A run shifts all of its words together, and
    that shift is in here: the square of this number expects `sigma ** 2 + run variance`. Row
    centring removes the shift from `H-hat`, so the noise that reaches `H-hat` is
    `variance.sigma_word`, which is smaller whenever runs differ in speed.
    """
    return math.sqrt(float(_array(values).var(axis=2, ddof=1).mean()))


def _learner_noise(block: np.ndarray) -> tuple[float, float]:
    """`(sigma_word, var_run)` of one learner's `(W, S)` block.

    The run-adjusted error of `variance.mean_squares`, for one learner alone. Averaged over
    learners, the squared `sigma_word` is the pooled `ms_error`. `var_run` is the mean
    covariance of two words of a run: a run shift is one source of it, and words that
    fluctuate together within a run are another.
    """
    n_words, n_seeds = block.shape
    within = block - block.mean(axis=1, keepdims=True)
    run_shift = within.mean(axis=0)
    ms_error = float(np.sum(np.square(within - run_shift))) / ((n_words - 1) * (n_seeds - 1))
    ms_run = n_words * float(np.sum(np.square(run_shift))) / (n_seeds - 1)
    return math.sqrt(ms_error), max((ms_run - ms_error) / n_words, 0.0)


# --------------------------------------------------------------------------
# Job 2: exchangeability, the stack check
# --------------------------------------------------------------------------


def _row_sum_squares(differences: np.ndarray) -> np.ndarray:
    """The sum of squares of each learner's row of a half-difference, the row's own mean taken out.

    Words are the last axis and are summed over: `(L, W)` gives `(L,)`, and a stack of draws
    `(n, L, W)` gives `(n, L)`. Nothing is taken out across learners, so each number is one
    learner's alone.
    """
    centred = differences - differences.mean(axis=-1, keepdims=True)
    return np.sum(np.square(centred), axis=-1)


def _stack_check(
    values: np.ndarray, observed: np.ndarray, n_splits: int, seed: int
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """The stack split set against the random seed splits, pooled and learner by learner.

    `observed` is `variance.stack_difference` of `values`: the stack split before any
    centring. Returns `(ratio, p, own ratios, own ps)`, the last two `(L,)`.

    * **Pooled.** The sum of squares of the double-centred stack split, over the mean sum of squares
      of `variance.split_nulls(values, n_splits, seed)`, and its `variance.permutation_p` against
      those sums of squares. This is the test of `variance.decompose`, on the same draws.
    * **A learner's own.** The sum of squares of that learner's row of the stack split, with only
      the row's own mean out, against the same quantity from each draw of
      `variance.split_differences(values, n_splits, seed)`: the same draws, before column
      centring mixes the learners. Each learner is split on its own, so its p is exact too.

    Both generators are made here from `seed`. Nothing is drawn from the caller's.
    """
    null_sum_squares = np.sum(np.square(split_nulls(values, n_splits, seed)), axis=(1, 2))
    pooled = sum_squares(double_centre(observed).h)
    own_null = _row_sum_squares(split_differences(values, n_splits, seed))
    own = _row_sum_squares(observed)
    return (
        pooled / float(null_sum_squares.mean()),
        float(permutation_p(null_sum_squares, pooled)),
        own / own_null.mean(axis=0),
        permutation_p(own_null, own),
    )


# --------------------------------------------------------------------------
# Job 3: checkpoint resolution
# --------------------------------------------------------------------------


def thinning_check(
    fine: pd.DataFrame, thinned: pd.DataFrame, per_doubling_thinned: float
) -> dict[str, float]:
    """How far acquisition points move when every second checkpoint is left out.

    `fine` is the `acquisition` table from the full grid and `thinned` the same runs reduced
    from every second checkpoint (`acquisition.collect(..., thin_factor=2)`).
    `per_doubling_thinned` is the density of the thinned grid: half of
    `checkpoints.per_doubling`. Acquisition points are compared on the log2 scale, where the grid
    is even.

    * ``thinning_rms``, ``thinning_max``: root mean square and largest size of the move.
    * ``thinning_expected_rms``: `(1 / per_doubling_thinned) / 4`. A curve with one clean
      flip moves by exactly a quarter of the coarse spacing, up or down.
    * ``thinning_ratio``: `thinning_rms / thinning_expected_rms`.

    A ratio near 1 means the coarser grid only rounds. A ratio well above 1 means words flip
    more than once between coarse checkpoints, as wavering words do. The ratio can sit a
    little under 1: a word already right at the first checkpoint does not move at all. The
    ratio is not the outline's bar. The bar is on the size of the move: `thinning_rms ** 2`
    under 5% of `sigma_word ** 2`.

    `LexlearnError` when the two tables do not hold the same runs and words.
    """
    keys = ["run_id", "word"]
    before = fine.set_index(keys)["acquisition_point"]
    after = thinned.set_index(keys)["acquisition_point"]
    if before.empty or len(before) != len(after) or not before.index.isin(after.index).all():
        raise LexlearnError(
            f"the full grid holds {len(before)} acquisition points and the thinned grid "
            f"{len(after)}, and they must be the same runs and words. The acquisition table "
            "is older than the runs on disk: run `lexlearn acquire` again, then the pilot"
        )
    moved = (after.reindex(before.index) - before).to_numpy(dtype=np.float64)
    expected = (1.0 / per_doubling_thinned) / 4.0
    rms = math.sqrt(float(np.mean(np.square(moved))))
    return {
        "thinning_rms": rms,
        "thinning_max": float(np.abs(moved).max()),
        "thinning_expected_rms": expected,
        "thinning_ratio": rms / expected,
    }


# --------------------------------------------------------------------------
# The stage, as a table
# --------------------------------------------------------------------------


def _cell_sd_percentiles(values: np.ndarray) -> dict[str, float]:
    """The 10th, 50th and 90th percentile of the cells' standard deviations, `ddof=1`."""
    low, middle, high = np.percentile(values.std(axis=2, ddof=1), [10.0, 50.0, 90.0])
    return {"cell_sd_p10": float(low), "cell_sd_p50": float(middle), "cell_sd_p90": float(high)}


def report(
    arrays: Mapping[str, AcquisitionArray],
    thinned: pd.DataFrame,
    acquisition: pd.DataFrame,
    cfg: RootConfig,
) -> pd.DataFrame:
    """The pilot's three jobs and the seed budget, as `pilot` rows.

    `arrays` maps a scale to the pilot's array on it. `acquisition` is the table those arrays
    were built from and `thinned` the same runs reduced from every second checkpoint. One
    row per scale, configuration and statistic, plus rows with `config == "all"` for what is
    pooled over the learners. :data:`STATISTICS` says what each name means.

    * **Per configuration and pooled:** `sigma_cell`, `sigma_word`, `var_run`, the cell
      standard deviation percentiles, and the two rows of the stack check,
      `stack_sum_squares_ratio` and `stack_split_p`.
    * **Pooled, `log2` only:** the rounding variance and its share of `sigma_word ** 2` on
      the grid the runs were scored on, `rounding_share_thinned` for the grid that thinning
      leaves, the four numbers of :func:`thinning_check`, and `thinning_share`, the mean
      square of the move over `sigma_word ** 2`. The grid is even on that scale
      alone.
    * **Pooled:** `d_star` at the pilot's `S`, and for each size `d` in
      `cfg.analysis.detectable` the seeds to detect and to name it.

    **The 5% bar applies to the grid the full array will train on.** `rounding_share` is for
    the grid these runs were scored on. `rounding_share_thinned` is for the grid half as
    dense: `R_coarse / (sigma_word ** 2 - R_fine + R_coarse)`, with `R_fine` the rounding
    variance of the scored grid and `R_coarse` four times that. The scored grid's rounding is
    part of `sigma_word ** 2`, so it comes out and the coarse grid's goes in. Runs scored on
    base.yaml's own grid hold `rounding_share` under 0.05, and runs scored twice as densely
    as the full array hold `rounding_share_thinned`.

    Measured on planted arrays of 4 learners by 180 words by 24 seeds, scored at 16 to a
    doubling. At a word noise of 0.12 log2, `rounding_share` read 0.022 and the same runs
    read at 8 to a doubling 0.083: a fail behind a pass. Over 40 arrays at each word noise
    from 0.06 to 0.40, the smallest being half the coarse spacing, the row stayed within
    about 1% of the share taken from the coarse readings themselves. `R_coarse` over
    `sigma_word ** 2` as it stands ran 6.6% high on average at 0.12. On grids of whole
    batches of 32 from `acquisition.checkpoint_steps`, reduced by `acquisition.reduce_run`,
    the row was within 0.4% of the share of runs scored at 8 to a doubling, over 5 arrays.

    **The sizes are in units of `sigma_word`.** The seed counts therefore depend on `d`, `L`
    and `W` alone, and are the same on every look. `sigma_word` is what turns a size in
    log2 examples into those units. The counts are for the pilot's own `L` and `W`, which are
    the full array's when the pilot runs on base.yaml. For another shape ask `lexlearn.design`.

    **The stack check.** Each learner's stacks are set against each other
    (`variance.stack_split`, on `array.stacks`) and the split is judged against
    `cfg.analysis.n_splits` random seed splits: by the sum of squares that reaches `H-hat` on the
    pooled row, and by each learner's own row on that learner's. With exchangeable seeds
    both p are exact, and a run shift or words that fluctuate together do not move them.

    **A learner's own p is coarse when seeds are few.** A learner of 8 seeds has 35 ways to
    halve them, and its p cannot be expected under one in that many. With nothing left by a
    stack it is at or under 0.05 for no learner at 6 seeds or fewer and for 3.3% of learners
    at 8, at 1,000 splits, where a test of full size gives 5%. From 12 seeds it is 4.9% or
    more. :data:`STATISTICS` has the count behind this, and says why the log2 rows are read
    first.

    An array whose stacks cannot be set against each other is refused with the
    `LexlearnError` of `variance.stack_split`, before anything else is worked out: a pilot
    that cannot make this check has not checked its seeds.

    The seed splits of the stack check are drawn from `cfg.analysis.seed`, as Stages 4 and 5
    draw theirs, so every look and every stage see the same splits.
    """
    import pandas as pd

    rows: list[tuple[str, str, str, float]] = []
    for scale, array in arrays.items():
        if POOLED in array.configs:
            raise LexlearnError(
                f"a learner configuration is named {POOLED!r}, the label the pilot table "
                "gives to its pooled rows. Rename the learner"
            )
        values = _array(array.values)
        n_learners, n_words, n_seeds = values.shape
        # Refused here when the stacks cannot be set against each other, before any draw.
        stack = stack_difference(values, array.stacks)

        learners: list[dict[str, float]] = []
        for index in range(n_learners):
            sigma_word_one, var_run_one = _learner_noise(values[index])
            learners.append(
                {
                    "sigma_cell": sigma_cell(values[index : index + 1]),
                    "sigma_word": sigma_word_one,
                    "var_run": var_run_one,
                    **_cell_sd_percentiles(values[index : index + 1]),
                }
            )

        squares = mean_squares(values)
        sigma = math.sqrt(squares["ms_error"])
        # After every refusal above, so each learner's seed splits hold noise to divide by.
        stack_ratio, stack_p, own_ratio, own_p = _stack_check(
            values, stack, cfg.analysis.n_splits, cfg.analysis.seed
        )
        for index, config in enumerate(array.configs):
            per_config = learners[index] | {
                "stack_sum_squares_ratio": float(own_ratio[index]),
                "stack_split_p": float(own_p[index]),
            }
            rows += [(scale, config, name, value) for name, value in per_config.items()]
        pooled = {
            "n_learners": float(n_learners),
            "n_words": float(n_words),
            "n_seeds": float(n_seeds),
            "sigma_cell": sigma_cell(values),
            "sigma_word": sigma,
            "var_run": squares["var_run"],
            **_cell_sd_percentiles(values),
            "stack_sum_squares_ratio": stack_ratio,
            "stack_split_p": stack_p,
        }
        if scale == "log2":
            fine = rounding_variance(cfg.checkpoints.per_doubling)
            # Half as dense is twice the spacing, so four times the rounding variance.
            coarse = 4.0 * fine
            pooled["rounding_variance"] = fine
            pooled["rounding_share"] = fine / squares["ms_error"]
            # `ms_error` holds the scored grid's rounding. Read on the thinned grid, the
            # same runs would hold the coarse rounding in its place.
            pooled["rounding_share_thinned"] = coarse / (squares["ms_error"] - fine + coarse)
            pooled.update(thinning_check(acquisition, thinned, cfg.checkpoints.per_doubling / 2))
            # The outline's bar on the move: its mean square under 5% of `sigma_word ** 2`.
            pooled["thinning_share"] = pooled["thinning_rms"] ** 2 / squares["ms_error"]
        pooled["d_star"] = detection_threshold(sigma, n_seeds, n_learners, n_words)
        for label, size in {f"{d:g}": d for d in cfg.analysis.detectable}.items():
            pooled[f"seeds_to_detect_{label}"] = float(
                seeds_to_detect(1.0, size, n_learners, n_words)
            )
            pooled[f"seeds_to_name_{label}"] = float(seeds_to_name(1.0, size, n_learners, n_words))
        rows += [(scale, POOLED, name, value) for name, value in pooled.items()]

    frame = pd.DataFrame(
        {
            "scale": pd.array([row[0] for row in rows], dtype="string"),
            "config": pd.array([row[1] for row in rows], dtype="string"),
            "statistic": pd.array([row[2] for row in rows], dtype="string"),
            "value": np.array([row[3] for row in rows], dtype=np.float64),
        }
    )
    return schemas.validate(frame, "pilot")
