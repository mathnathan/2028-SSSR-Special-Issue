"""`lexlearn.pilot`: each of the pilot's three jobs against an array with a known answer.

The pilot decides the seed budget, so nothing here is checked against itself. Each test names
its oracle: a hand computation, an analytic expectation, a reference written out in this file
with explicit loops, an invariant, or a signal planted with `lexlearn.synthetic`.

The stack check is tested with two controls, because a detector that only ever sees clean
nulls proves little. A run shift and clustered words must not trip it, and a mark planted on one
learner's stacks must show on that learner's rows and move no other learner's. Its size is held to
the exact rate of a permutation test, worked out in the test from the count of ways a learner's
seeds can be halved.

Monte Carlo tolerances are `Z` standard errors, written out from normal theory beside the
check that uses them. Counts of false alarms are held to a binomial bound, stated in the test.

The rate checks print what they measured. Run with `-rP` to read the numbers.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from lexlearn import LexlearnError, schemas
from lexlearn.acquisition import acquisition_point, checkpoint_steps, reduce_run, thin
from lexlearn.config import load_config
from lexlearn.pilot import (
    POOLED,
    STATISTICS,
    _stack_check,
    report,
    sigma_cell,
    thinning_check,
)
from lexlearn.synthetic import simulate, stack_labels
from lexlearn.variance import (
    AcquisitionArray,
    decompose,
    mean_squares,
    sigma_word,
    stack_difference,
    stack_split,
    to_scale,
)

Z = 4.0  # standard errors allowed. A correct module fails one such check in 16,000.


# --------------------------------------------------------------------------
# Builders
# --------------------------------------------------------------------------


def _names(prefix: str, count: int) -> tuple[str, ...]:
    return tuple(f"{prefix}{index:03d}" for index in range(count))


def _acquisition_frame(log2_values: np.ndarray, configs: tuple[str, ...], words: tuple[str, ...]):
    """An `acquisition` table holding `log2_values[L, W, S]`, one row per acquisition point."""
    import pandas as pd

    learner, word, seed = np.indices(log2_values.shape).reshape(3, -1)
    config = np.asarray(configs)[learner]
    frame = pd.DataFrame(
        {
            "run_id": pd.array(
                [f"{c}-s{s + 1:04d}" for c, s in zip(config, seed, strict=True)], dtype="string"
            ),
            "config": pd.array(config, dtype="string"),
            "seed": (seed + 1).astype(np.int32),
            "word": pd.array(np.asarray(words)[word], dtype="string"),
            "acquisition_point": log2_values.ravel().astype(np.float64),
            "first_correct": log2_values.ravel().astype(np.float64),
            "flips": np.ones(log2_values.size, dtype=np.int32),
            "forgotten": np.zeros(log2_values.size, dtype=bool),
        }
    )
    return schemas.validate(frame, "acquisition")


def _pilot_inputs(log2_values: np.ndarray, per_doubling: int, *, seed: int = 0):
    """`(arrays, thinned, acquisition, cfg)` for `report`, from log2-scale acquisition points.

    The thinned table moves every acquisition point by half the fine spacing, up or down at
    random. That is what one clean flip does on a grid half as dense, so the thinning ratio
    of these inputs is 1 by construction.
    """
    configs = _names("learner", log2_values.shape[0])
    words = _names("word", log2_values.shape[1])
    stacks = stack_labels(log2_values.shape[0], log2_values.shape[2])
    arrays = {
        "log2": AcquisitionArray(log2_values, configs, words, "log2", stacks),
        "raw": AcquisitionArray(2.0**log2_values, configs, words, "raw", stacks),
    }
    fine = _acquisition_frame(log2_values, configs, words)
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], size=log2_values.shape)
    thinned = _acquisition_frame(log2_values + sign / (2 * per_doubling), configs, words)
    cfg = load_config(
        overrides=[f"checkpoints.per_doubling={per_doubling}", "checkpoints.keep_weights=all"]
    )
    return arrays, thinned, fine, cfg


def _snapped(values: np.ndarray, per_doubling: int) -> np.ndarray:
    """Acquisition points as a grid of `per_doubling` to a doubling reports them.

    A word with one clean flip is placed at the middle of the checkpoint interval it flipped
    in. Checkpoints sit at whole multiples of the spacing, so every second one is a checkpoint
    of the grid half as dense.
    """
    spacing = 1.0 / per_doubling
    return (np.floor(values / spacing) + 0.5) * spacing


def _log2_report(fine: np.ndarray, coarse: np.ndarray, per_doubling: int):
    """`report` on the log2 scale alone, from the same runs as two grids read them.

    `fine` holds the acquisition points from the scored grid, `per_doubling` to a doubling, and
    `coarse` those from every second checkpoint of it.
    """
    configs = _names("learner", fine.shape[0])
    words = _names("word", fine.shape[1])
    stacks = stack_labels(fine.shape[0], fine.shape[2])
    arrays = {"log2": AcquisitionArray(fine, configs, words, "log2", stacks)}
    cfg = load_config(
        overrides=[f"checkpoints.per_doubling={per_doubling}", "checkpoints.keep_weights=all"]
    )
    thinned = _acquisition_frame(coarse, configs, words)
    return report(arrays, thinned, _acquisition_frame(fine, configs, words), cfg)


def _value(frame, scale: str, config: str, statistic: str) -> float:
    """The one value of a statistic in a `pilot` frame. Fails when it is absent or repeated."""
    rows = frame[
        (frame["scale"] == scale) & (frame["config"] == config) & (frame["statistic"] == statistic)
    ]
    assert len(rows) == 1, f"{len(rows)} rows for {(scale, config, statistic)}"
    return float(rows["value"].iloc[0])


# --------------------------------------------------------------------------
# Job 1: sigma
# --------------------------------------------------------------------------


def test_sigma_cell_by_hand() -> None:
    """Oracle: hand computation. Two cells of two seeds: `[0, 2]` has variance 2 with
    `ddof=1` and `[1, 1]` has variance 0. Their mean is 1, so sigma is 1. With `ddof=0` the
    answer would be `sqrt(0.5)`, and averaging standard deviations would give `sqrt(2) / 2`.
    """
    values = np.array([[[0.0, 2.0], [1.0, 1.0]]])
    assert sigma_cell(values) == pytest.approx(1.0, abs=1e-15)


def test_sigma_cell_holds_run_shifts_and_sigma_word_does_not() -> None:
    """Oracle: planted. `sigma_cell ** 2` is `sigma ** 2 + run_sd ** 2` and `sigma_word` is
    `sigma`.

    The paired control draws the same array without the run shift: there the two sigmas
    agree, so the gap is the run shift and nothing else. `sigma_word` must not move at all
    between the two, since a run shift is exactly what it takes out.
    """
    n_learners, n_words, n_seeds, sigma, run_sd = 24, 30, 24, 1.0, 0.8
    shifted = simulate(
        n_learners, n_words, n_seeds, rng=np.random.default_rng(11), sigma=sigma, run_sd=run_sd
    )
    plain = simulate(n_learners, n_words, n_seeds, rng=np.random.default_rng(11), sigma=sigma)

    # ms_error has L(W-1)(S-1) degrees of freedom, and a standard deviation has half the
    # relative error of its variance.
    df_error = n_learners * (n_words - 1) * (n_seeds - 1)
    se_word = sigma / math.sqrt(2 * df_error)
    assert abs(sigma_word(shifted.values) - sigma) < Z * se_word

    # The pooled variance is ((W-1) ms_error + ms_run) / W, and ms_run expects
    # sigma^2 + W run_sd^2 on L(S-1) degrees of freedom. Its error is almost all of the error.
    runs = n_learners * (n_seeds - 1)
    se_run_part = (sigma**2 + n_words * run_sd**2) * math.sqrt(2 / runs) / n_words
    se_error_part = sigma**2 * math.sqrt(2 / df_error)
    se_cell = math.hypot(se_run_part, se_error_part)
    observed = sigma_cell(shifted.values) ** 2
    print(f"sigma_cell^2: planted {sigma**2 + run_sd**2:.3f}, observed {observed:.3f}")
    assert abs(observed - (sigma**2 + run_sd**2)) < Z * se_cell
    # The claim can fail: without the run shift in it the answer would be sigma^2.
    assert observed - sigma**2 > Z * se_cell

    se_plain = sigma**2 * math.sqrt(2 / (n_learners * n_words * (n_seeds - 1)))
    assert abs(sigma_cell(plain.values) ** 2 - sigma**2) < Z * se_plain
    assert sigma_word(plain.values) == pytest.approx(sigma_word(shifted.values), rel=1e-9)


def test_sigma_cell_is_the_pooled_mean_square() -> None:
    """Oracle: differential. `variance.mean_squares` computes the within-cell variance by
    another route, as residuals from cell means over `L W (S - 1)`."""
    values = simulate(5, 17, 9, rng=np.random.default_rng(12), sigma=0.7, run_sd=0.4).values
    assert sigma_cell(values) ** 2 == pytest.approx(mean_squares(values)["ms_pooled"], rel=1e-12)


def test_sigma_cell_refuses_what_is_not_an_array() -> None:
    """Oracle: the contract. One seed has no seed-to-seed variance, and a `(W, S)` block is
    not an array."""
    with pytest.raises(ValueError, match="at least two seeds"):
        sigma_cell(np.zeros((3, 4, 1)))
    with pytest.raises(ValueError, match="at least two seeds"):
        sigma_cell(np.zeros((4, 6)))


# --------------------------------------------------------------------------
# Job 2: exchangeability, the stack split against the random seed splits
# --------------------------------------------------------------------------


def _stack_rows_by_loops(
    values: np.ndarray, stacks: np.ndarray, n_splits: int, seed: int
) -> tuple[float, float, np.ndarray, np.ndarray]:
    """The four numbers of the stack check, by another route than the module's.

    The stack split is taken learner by learner as a mean over the seeds of stack 1 less a
    mean over the seeds of stack 2, halved. The random splits are drawn as outline 4.2 draws
    them, one shuffled row of signs a learner from `default_rng(seed)`, and taken the same
    way: a mean over a learner's `+` seeds less a mean over its `-` seeds, halved. Centring
    is by plain means. A draw counts when its sum of squares is at least the observed one, with one
    part in `1e9` of slack: the two routes round differently, and a draw that repeats the
    stack split must still count.

    Two stacks of one size only. Returns `(ratio, p, own ratios, own ps)`.
    """
    n_learners, _, n_seeds = values.shape
    half = n_seeds // 2

    def halved(signs: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                (block[:, row > 0].mean(axis=1) - block[:, row < 0].mean(axis=1)) / 2.0
                for block, row in zip(values, signs, strict=True)
            ]
        )

    def pooled_and_own(difference: np.ndarray) -> tuple[float, np.ndarray]:
        rows = difference - difference.mean(axis=1, keepdims=True)
        both = rows - rows.mean(axis=0, keepdims=True)
        return float(np.sum(both**2)), np.sum(rows**2, axis=1)

    pooled, own = pooled_and_own(halved(np.where(stacks == 1, 1.0, -1.0)))
    rng = np.random.default_rng(seed)
    pooled_null, own_null = np.empty(n_splits), np.empty((n_splits, n_learners))
    for draw in range(n_splits):
        signs = np.zeros((n_learners, n_seeds))
        signs[:, :half] = 1.0
        signs[:, half:] = -1.0
        pooled_null[draw], own_null[draw] = pooled_and_own(halved(rng.permuted(signs, axis=1)))
    slack = 1.0 - 1e-9
    return (
        pooled / float(pooled_null.mean()),
        (1 + int(np.sum(pooled_null >= pooled * slack))) / (1 + n_splits),
        own / own_null.mean(axis=0),
        (1 + np.sum(own_null >= own * slack, axis=0)) / (1 + n_splits),
    )


def test_report_stack_rows_are_the_stack_check_and_touch_no_other_row(
    pilot, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracles: a reference written here (`_stack_rows_by_loops`), a differential against
    Stage 4, and a differential against the same report with the stack check stood in for.

    On both scales the pooled `stack_sum_squares_ratio` and `stack_split_p`, and each learner's
    two rows, are the reference's numbers. A ratio is compared to rounding. A p is a count
    and is compared exactly: at 8 seeds a learner has 35 halvings, so of 1,000 draws about
    29 repeat its stack split, and each of them must count as a tie.

    The pooled p is Stage 4's own: `variance.decompose` on the same array, with the same
    count of splits and the same seed, writes the same `stack_split_p`, and the ratio is its
    `sum_squares_stack_split` over its `sum_squares_null_mean`.

    No other row moves by a bit. The report is made again with `_stack_check` replaced by a
    stand-in that draws nothing and returns ones: every row but the stack rows is equal,
    bit for bit, so the splits of the stack check come from no generator the report uses.

    Catches: a learner's row taken from the double-centred split, in which the other
    learners are mixed; and the splits drawn from the report's own generator."""
    values, (arrays, thinned, fine, cfg), frame = pilot
    n_learners = values.shape[0]
    configs = arrays["log2"].configs
    for scale, array in arrays.items():
        ratio, p, own_ratio, own_p = _stack_rows_by_loops(
            array.values, array.stacks, cfg.analysis.n_splits, cfg.analysis.seed
        )
        assert _value(frame, scale, POOLED, "stack_sum_squares_ratio") == pytest.approx(
            ratio, rel=1e-9
        )
        assert _value(frame, scale, POOLED, "stack_split_p") == p
        for index, config in enumerate(configs):
            assert _value(frame, scale, config, "stack_sum_squares_ratio") == pytest.approx(
                own_ratio[index], rel=1e-9
            )
            assert _value(frame, scale, config, "stack_split_p") == own_p[index]
        assert len({float(x) for x in own_p}) == n_learners, "the learners share a p"
        assert own_p.min() > 20 / 1001, "no draw repeated a stack split, so no tie was counted"

        _, accounting = decompose(array, cfg.analysis.n_splits, cfg.analysis.seed)
        stage4 = dict(zip(accounting["statistic"], accounting["value"], strict=True))
        assert _value(frame, scale, POOLED, "stack_split_p") == stage4["stack_split_p"]
        assert _value(frame, scale, POOLED, "stack_sum_squares_ratio") == pytest.approx(
            stage4["sum_squares_stack_split"] / stage4["sum_squares_null_mean"], rel=1e-12
        )

    ones = (1.0, 1.0, np.ones(n_learners), np.ones(n_learners))
    monkeypatch.setattr("lexlearn.pilot._stack_check", lambda *arguments: ones)
    stood_in = report(arrays, thinned, fine, cfg)
    stack_rows = frame["statistic"].isin(["stack_sum_squares_ratio", "stack_split_p"])
    assert stack_rows.sum() == 2 * 2 * (n_learners + 1)
    assert set(stood_in.loc[stack_rows, "value"]) == {1.0}
    assert stood_in[~stack_rows].equals(frame[~stack_rows])
    assert not stood_in[stack_rows].equals(frame[stack_rows])


def test_report_finds_a_mark_left_on_one_learners_stacks_and_moves_no_other_learners_rows() -> None:
    """Oracle: planted, and an invariant that is exact. Four learners by 60 words by 12
    seeds, word noise 0.4. The second learner's two stacks are each given something of
    their own: one normal draw per word and stack, of standard deviation 0.4, added by hand
    to every seed of that stack. The other three learners are left as they were.

    * That learner's own ratio expects
      `(0.4^2 / 2 + 0.4^2 / 12) / (0.4^2 / 22 + 0.4^2 / 12)`, which is 4.5, and its p is
      under 0.01 on both scales. It cannot be the smallest p there is: a learner of 12 seeds
      has 462 halvings, so about two of 1,000 draws repeat its stack split and tie with it.
    * The mark reaches `H-hat`, so on the log2 scale, where it was added, the pooled p is
      under 0.01 as well. On the raw scale the mark is a factor on skewed values, and the
      pooled row is held to nothing here: it read 0.14 for this array.
    * Every row of the three other learners, the stack rows among them, is what it is
      without the mark, bit for bit. A learner's row of a split holds that learner alone,
      and the report draws nothing whose count depends on a value. Their p-values are
      therefore those of an array with no mark, whose size the slow test below pins.

    Catches: a learner's sum of squares taken after the column means are out, which leaks the
    marked learner into the others' rows."""
    values = simulate(4, 60, 12, rng=np.random.default_rng(65), sigma=0.4, mu=14.0).values
    left = np.random.default_rng(66).standard_normal((60, 2))
    marked = values.copy()
    marked[1] += 0.4 * left[:, stack_labels(1, 12)[0] - 1]

    plain, found = report(*_pilot_inputs(values, 16)), report(*_pilot_inputs(marked, 16))

    for scale in ("log2", "raw"):
        assert _value(found, scale, "learner001", "stack_split_p") < 0.01
        assert _value(plain, scale, "learner001", "stack_split_p") > 0.01
    assert _value(found, "log2", POOLED, "stack_split_p") < 0.01
    assert 3.0 < _value(found, "log2", "learner001", "stack_sum_squares_ratio") < 6.0
    assert _value(found, "log2", "learner001", "stack_split_p") > 1 / 1001
    others = plain["config"].isin(["learner000", "learner002", "learner003"])
    assert others.sum() > 0 and found[others].equals(plain[others])
    assert not found[~others].equals(plain[~others])


def test_a_mark_every_learner_shares_shows_in_each_learners_rows_and_not_in_the_pooled_ones() -> (
    None
):
    """Oracle: algebra, on a planted array. Every learner's two stacks are given the SAME
    two patterns over words. Then every row of the stack split holds the same vector, half
    the difference of the two patterns, on top of its noise.

    * Double centring takes a vector that every row shares out as a word effect. So the
      double-centred stack split is what it is without the mark, to rounding, and so is
      `H-hat`: such a mark never reaches the interaction.
    * A random split gives each learner's copy of the vector a weight of its own, between
      -1 and 1, so those do not cancel: the pooled null sums of squares rise, the pooled ratio
      falls and the pooled p does not get smaller. The pooled rows cannot see this mark.
    * A learner's own row keeps its own mean only, so the mark is in it whole: every
      learner's p is under 0.01 and every learner's ratio above 2.

    That is what the per-learner rows are for."""
    n_learners, n_words, n_seeds = 4, 60, 12
    values = simulate(
        n_learners, n_words, n_seeds, rng=np.random.default_rng(67), sigma=0.4, mu=14.0
    ).values
    stacks = stack_labels(n_learners, n_seeds)
    shared = 0.4 * np.random.default_rng(68).standard_normal((n_words, 2))
    marked = values + shared[:, stacks[0] - 1]

    before = _stack_check(values, stack_difference(values, stacks), 1000, 1)
    after = _stack_check(marked, stack_difference(marked, stacks), 1000, 1)

    np.testing.assert_allclose(
        stack_split(marked, stacks), stack_split(values, stacks), rtol=0, atol=1e-12
    )
    assert after[0] < 0.7 * before[0] and after[1] >= before[1]
    assert (after[3] < 0.01).all() and (after[2] > 2.0).all()
    assert (before[3] > 0.01).all()


@pytest.mark.parametrize(
    ("layout", "held"),
    [
        ([1, 1, 1, 1, 1, 1, 1, 1], "all 8 of its seeds in one stack"),
        ([1, 1, 2, 2, 3, 3, 4, 5], "its 8 seeds in 5 stacks of 2, 2, 2, 1, 1"),
        ([1, 1, 1, 1, 1, 2, 2, 2], "its 8 seeds in 2 stacks of 5, 3"),
    ],
)
def test_report_refuses_stacks_that_cannot_be_set_against_each_other(
    pilot, monkeypatch: pytest.MonkeyPatch, layout: list[int], held: str
) -> None:
    """Oracle: the stated contract, the raise site and the words. The pilot's own arrays,
    which report as they are, with the last learner's seeds in one stack, in an odd number
    of stacks, or in two of unequal size.

    A pilot that cannot set a learner's stacks against each other has not checked its
    seeds, so the report is refused whole: a `LexlearnError` from the one check of the
    layout (`variance._stack_signs`), naming the learner, what it holds and the setting
    that cures it. Nothing is worked out first: the first thing worked out for a learner,
    its noise (`_learner_noise`), is replaced by a stand-in that fails the test if it is
    called.

    Catches: a report that writes the two stack rows as nulls, or leaves them out, and
    goes on to give a seed budget."""
    _, (arrays, thinned, fine, cfg), _ = pilot
    stacks = arrays["log2"].stacks.copy()
    stacks[2] = layout
    unsplit = {
        scale: AcquisitionArray(array.values, array.configs, array.words, scale, stacks)
        for scale, array in arrays.items()
    }

    def no_noise(*arguments: object) -> None:
        raise AssertionError("a learner's noise was worked out before the layout was refused")

    monkeypatch.setattr("lexlearn.pilot._learner_noise", no_noise)
    with pytest.raises(LexlearnError, match="^the stacks cannot be set against each") as info:
        report(unsplit, thinned, fine, cfg)
    assert info.traceback[-1].name == "_stack_signs"
    message = str(info.value)
    assert f"learner 3 of 3 trained {held}. " in message
    assert "Train every learner in an even number of stacks, `design.stacks`" in message


def test_with_two_seeds_a_learners_own_stack_rows_can_show_nothing() -> None:
    """Oracle: a count, by hand. With one seed to a stack a learner has one split and its
    mirror image, and its row has the same sum of squares under both. So every draw ties with the
    stack split: the learner's p is exactly 1, whatever its stacks hold, and its ratio is 1
    to rounding. A stack effect five times the word noise is planted here, and neither
    number moves.

    Catches: a tie not counted for the null, which reads the smallest p there is."""
    sim = simulate(3, 20, 2, rng=np.random.default_rng(73), sigma=0.4, mu=14.0, stack_sd=2.0)

    _, _, own_ratio, own_p = _stack_check(
        sim.values, stack_difference(sim.values, sim.stacks), 200, 1
    )

    assert own_p.tolist() == [1.0, 1.0, 1.0]
    np.testing.assert_allclose(own_ratio, 1.0, rtol=0, atol=1e-12)


def _own_p_rate(n_halvings: int, n_splits: int) -> float:
    """The chance that one learner's own stack p is at or under 0.05 with nothing planted.

    A learner's seeds can be halved in `n_halvings` ways, each as likely as the stack split
    to hold the largest sum of squares. If the stack split's sum of squares ranks `r`-th from the
    top, a random draw is at least as large with chance `r / n_halvings`. With `n_splits` under 40,
    `(1 + c) / (1 + n_splits) <= 0.05` only when no draw is, so the chance is the mean over `r` of
    `(1 - r / n_halvings) ** n_splits`. With many halvings that is `1 / (1 + n_splits)`.
    """
    assert 19 <= n_splits < 39
    ranks = np.arange(1, n_halvings + 1)
    return float(np.mean((1.0 - ranks / n_halvings) ** n_splits))


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_seeds", "noise"),
    [
        pytest.param(12, {}, id="12 seeds, independent"),
        pytest.param(12, {"run_sd": 1.0}, id="12 seeds, run shifts"),
        pytest.param(12, {"cluster_size": 5, "cluster_rho": 0.6}, id="12 seeds, clustered words"),
        pytest.param(4, {}, id="4 seeds, independent"),
    ],
)
def test_a_learners_own_stack_p_has_its_size_when_no_stack_left_a_mark(
    n_seeds: int, noise: dict
) -> None:
    """The instrument's control for the per-learner rows. No stack effect is planted, so
    every p at or under 0.05 is a false alarm. Six learners by 30 words, 400 arrays, 19
    splits, through `_stack_check`, the function `report` takes its rows from.

    Oracle: the exact size of a permutation test over a finite set (`_own_p_rate`). A
    learner of 12 seeds has `C(12, 6) / 2 = 462` halvings, and the size is 0.0489. The share
    of the 2,400 learners must sit within `Z` binomial standard errors of it, 0.0044 each:
    between 0.031 and 0.067. A run shift and words that fluctuate together are ordinary
    noise and must leave it there.

    **Few seeds make the test coarse, not wrong.** A learner of 4 seeds has 3 halvings, so
    one draw in three ties with or beats its stack split whatever the data, and a p at or
    under 0.05 needs all 19 draws to miss: a chance of 0.00015. The share must be that, not
    0.05. So at 4 seeds a learner's own row can find nothing, which `STATISTICS` says.

    The pooled p of the same arrays is checked beside it, at its own size, 0.05, with the
    wider bound that 400 arrays give.

    Catches: a learner's observed sum of squares and its null sums of squares centred differently,
    which run shifts or the other learners then separate."""
    n_learners, n_words, n_splits, n_arrays = 6, 30, 19, 400
    rng = np.random.default_rng(72)
    stacks = stack_labels(n_learners, n_seeds)
    own, pooled = np.empty((n_arrays, n_learners)), np.empty(n_arrays)
    for i in range(n_arrays):
        values = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=0.7, **noise).values
        _, pooled[i], _, own[i] = _stack_check(
            values, stack_difference(values, stacks), n_splits, i + 1
        )

    expected = _own_p_rate(math.comb(n_seeds, n_seeds // 2) // 2, n_splits)
    assert expected == pytest.approx(0.0489 if n_seeds == 12 else 0.00015, rel=0.01)
    se = math.sqrt(expected * (1.0 - expected) / own.size)
    rate, pooled_rate = float((own <= 0.05).mean()), float((pooled <= 0.05).mean())
    print(
        f"\nno stack effect, {noise or 'independent noise'}, 6x30, S={n_seeds}, {n_arrays} "
        f"arrays, {n_splits} splits: own p <= 0.05 for {rate:.4f} of {own.size} learners, "
        f"exact size {expected:.5f}, binomial SE {se:.4f}; pooled p <= 0.05 in {pooled_rate:.4f}"
    )
    assert abs(rate - expected) < Z * se
    assert abs(pooled_rate - 0.05) < Z * math.sqrt(0.05 * 0.95 / n_arrays)


# --------------------------------------------------------------------------
# Job 3: checkpoint resolution
# --------------------------------------------------------------------------


def _frames_from_curves(correct: np.ndarray, log2_examples: np.ndarray):
    """`(fine, thinned)` acquisition tables for curves `(C, n)`, one word per curve."""
    words = _names("word", correct.shape[1])
    fine = acquisition_point(correct, log2_examples)
    coarse = acquisition_point(*thin(correct, log2_examples, 2))
    return (
        _acquisition_frame(fine[None, :, None], ("learner000",), words),
        _acquisition_frame(coarse[None, :, None], ("learner000",), words),
    )


def test_one_clean_flip_moves_by_a_quarter_of_the_coarse_spacing() -> None:
    """Oracle: analytic, on an even grid. A flip between fine checkpoints sits at the middle
    of a fine interval. On the grid half as dense it sits at the middle of a coarse one,
    half a fine spacing away. So every move is `(1 / per_doubling_thinned) / 4` in size, and
    the ratio is exactly 1."""
    per_doubling = 16
    grid = 10.0 + np.arange(61) / per_doubling
    flip_at = np.random.default_rng(51).integers(1, 59, size=300)
    correct = np.arange(61)[:, None] >= flip_at[None, :]
    out = thinning_check(*_frames_from_curves(correct, grid), per_doubling / 2)
    assert out["thinning_expected_rms"] == pytest.approx(1 / 32, rel=1e-15)
    assert out["thinning_rms"] == pytest.approx(1 / 32, rel=1e-12)
    assert out["thinning_max"] == pytest.approx(1 / 32, rel=1e-12)
    assert out["thinning_ratio"] == pytest.approx(1.0, rel=1e-12)


def test_unseen_flips_between_coarse_checkpoints_raise_the_ratio() -> None:
    """Oracle: hand computation. Each word is right at three isolated odd checkpoints before
    its final flip at an even one. The coarse grid keeps even checkpoints only, so it sees
    one clean flip. Each unseen visit takes one fine spacing off the fine acquisition point, so
    the move is `3 - 1/2` fine spacings where a clean flip gives `1/2`: a ratio of exactly 5.
    """
    per_doubling = 16
    grid = 10.0 + np.arange(41) / per_doubling
    final = np.array([20, 24, 30, 36])
    correct = np.arange(41)[:, None] >= final[None, :]
    for blip in (3, 9, 15):
        correct[blip, :] = True
    out = thinning_check(*_frames_from_curves(correct, grid), per_doubling / 2)
    assert out["thinning_ratio"] == pytest.approx(5.0, rel=1e-12)
    assert out["thinning_max"] == pytest.approx(2.5 / per_doubling, rel=1e-12)


def test_thinning_on_the_real_checkpoint_grid_is_near_one() -> None:
    """Oracle: planted single flips, through the real path. Checkpoints come from
    `checkpoint_steps`, whole batches and all, and both tables from `reduce_run`. Steps are
    whole batches, so the grid is only nearly even and the ratio is near 1, not exactly 1.
    15% is allowed."""
    import pandas as pd

    per_doubling, batch_size, n_checkpoints, n_words = 16, 32, 120, 200
    steps = checkpoint_steps(512, per_doubling, batch_size)
    checkpoints = np.array([next(steps) * batch_size for _ in range(n_checkpoints)])
    words = _names("word", n_words)
    flip_at = np.random.default_rng(52).integers(20, 110, size=n_words)
    correct = np.arange(n_checkpoints)[:, None] >= flip_at[None, :]
    trajectory = pd.DataFrame(
        {
            "run_id": pd.array(["tiny-s0001"] * correct.size, dtype="string"),
            "checkpoint": np.repeat(checkpoints, n_words).astype(np.int64),
            "word": pd.array(np.tile(words, n_checkpoints), dtype="string"),
            "correct": correct.ravel(),
        }
    )
    spec = {"run_id": "tiny-s0001", "config": "tiny", "seed": 1}
    fine = reduce_run(trajectory, spec, words)
    thinned = reduce_run(trajectory, spec, words, thin_factor=2)
    out = thinning_check(fine, thinned, per_doubling / 2)
    print(f"thinning ratio on the checkpoint_steps grid: {out['thinning_ratio']:.4f}")
    assert abs(out["thinning_ratio"] - 1.0) < 0.15


def test_a_word_right_from_the_start_does_not_move() -> None:
    """Oracle: hand computation. A word right at every checkpoint has the first checkpoint
    as its acquisition point on any grid. With one such word beside one clean flip the mean
    square halves, so the ratio is `1 / sqrt(2)`: under 1 is not an alarm."""
    grid = 10.0 + np.arange(21) / 16
    correct = np.ones((21, 2), dtype=bool)
    correct[:7, 1] = False
    out = thinning_check(*_frames_from_curves(correct, grid), 8)
    assert out["thinning_ratio"] == pytest.approx(1 / math.sqrt(2), rel=1e-12)


def test_thinning_check_refuses_tables_from_different_runs() -> None:
    """Oracle: the contract. The two tables must hold the same runs and words. A stale
    acquisition table would otherwise be compared row against the wrong row."""
    grid = 10.0 + np.arange(21) / 16
    correct = np.arange(21)[:, None] >= np.array([4, 9, 15])[None, :]
    fine, thinned = _frames_from_curves(correct, grid)
    with pytest.raises(LexlearnError, match="same runs and words"):
        thinning_check(fine, thinned.iloc[:-1], 8)
    renamed = thinned.assign(word=thinned["word"].str.replace("word000", "other"))
    with pytest.raises(LexlearnError, match="same runs and words"):
        thinning_check(fine, renamed, 8)
    with pytest.raises(LexlearnError, match="same runs and words"):
        thinning_check(fine.iloc[:0], thinned.iloc[:0], 8)
    # Row order is not identity: the same rows shuffled compare equal.
    shuffled = thinned.sample(frac=1.0, random_state=3)
    assert thinning_check(fine, shuffled, 8) == thinning_check(fine, thinned, 8)


# --------------------------------------------------------------------------
# The report
# --------------------------------------------------------------------------

#: The shape of the small pilot below. `(L - 1)(W - 1)` is 64, so the budget is whole numbers.
PILOT_SHAPE = (3, 33, 8)
PILOT_PER_DOUBLING = 16


@pytest.fixture(scope="module")
def pilot():
    """A small synthetic pilot on the log2 scale, its inputs and its report."""
    sim = simulate(
        *PILOT_SHAPE, rng=np.random.default_rng(61), sigma=0.4, run_sd=0.3, mu=14.0, alpha_sd=0.5
    )
    inputs = _pilot_inputs(sim.values, PILOT_PER_DOUBLING)
    return sim.values, inputs, report(*inputs)


def test_report_is_a_valid_pilot_table(pilot) -> None:
    """Oracle: the schema and its primary key. Every row is one statistic, named in
    `STATISTICS`, once per scale and configuration."""
    _, (arrays, _, _, cfg), frame = pilot
    schemas.validate(frame, "pilot")
    assert list(frame.columns) == list(schemas.column_names("pilot"))
    assert not frame.duplicated(list(schemas.PRIMARY_KEYS["pilot"])).any()

    sizes = [f"{d:g}" for d in cfg.analysis.detectable]
    known = {name.replace("<d>", size) for name in STATISTICS for size in sizes}
    assert set(frame["statistic"]) == known
    assert set(frame["scale"]) == set(arrays)
    assert set(frame["config"]) == {*arrays["log2"].configs, POOLED}
    assert not frame["value"].isna().any()


def test_report_puts_each_statistic_where_it_belongs(pilot) -> None:
    """Oracle: the contract. Resolution is reported on the log2 scale only, on the pooled
    row. The seed budget is pooled. Everything else is on every row."""
    _, (_, _, _, cfg), frame = pilot
    sizes = [f"{d:g}" for d in cfg.analysis.detectable]
    resolution = {
        "rounding_variance",
        "rounding_share",
        "rounding_share_thinned",
        "thinning_rms",
        "thinning_max",
        "thinning_expected_rms",
        "thinning_ratio",
        "thinning_share",
    }
    budget = {"n_learners", "n_words", "n_seeds", "d_star"}
    budget |= {f"seeds_to_{goal}_{size}" for goal in ("detect", "name") for size in sizes}
    shared = {
        "sigma_cell",
        "sigma_word",
        "var_run",
        "cell_sd_p10",
        "cell_sd_p50",
        "cell_sd_p90",
        "stack_sum_squares_ratio",
        "stack_split_p",
    }

    def names(scale: str, config: str) -> set[str]:
        rows = frame[(frame["scale"] == scale) & (frame["config"] == config)]
        return set(rows["statistic"])

    assert names("log2", POOLED) == shared | budget | resolution
    assert names("raw", POOLED) == shared | budget
    for scale in ("log2", "raw"):
        assert names(scale, "learner001") == shared


def _run_variance_by_loops(block: np.ndarray) -> float:
    """The moment estimate of one learner's run variance, from the textbook two-way sums.

    `block` is `(W, S)`. The run mean square is `W * sum_s (run mean - grand mean) ** 2` over
    `S - 1`. The error mean square is the sum of squared residuals from word and run means
    over `(W - 1)(S - 1)`. The first expects the second plus `W` run variances, so the
    estimate is their difference over `W`, and 0 when that is below zero.
    """
    n_words, n_seeds = block.shape
    grand = sum(float(x) for row in block for x in row) / (n_words * n_seeds)
    word_mean = [sum(float(x) for x in block[w]) / n_seeds for w in range(n_words)]
    run_mean = [sum(float(x) for x in block[:, s]) / n_words for s in range(n_seeds)]
    ss_run = n_words * sum((mean - grand) ** 2 for mean in run_mean)
    ss_error = sum(
        (float(block[w, s]) - word_mean[w] - run_mean[s] + grand) ** 2
        for w in range(n_words)
        for s in range(n_seeds)
    )
    ms_run, ms_error = ss_run / (n_seeds - 1), ss_error / ((n_words - 1) * (n_seeds - 1))
    return max((ms_run - ms_error) / n_words, 0.0)


def test_report_sigmas_match_their_definitions(pilot) -> None:
    """Oracles: differential, a reference written with loops, and invariant. The pooled
    `sigma_word` is the one Stage 4 will compute, `variance.sigma_word`. Each learner's is the
    same sum of squares for that learner alone, written out here, and their mean square is
    the pooled one. Each learner's `var_run` is the textbook estimate, by loops. The cell
    percentiles are numpy's on standard deviations with `ddof=1`: a learner's over its own
    `W` cells and the pooled ones over all `L * W`."""
    values, _, frame = pilot
    n_learners, n_words, n_seeds = values.shape
    for scale, array in (("log2", values), ("raw", 2.0**values)):
        squares = mean_squares(array)
        assert _value(frame, scale, POOLED, "sigma_word") == pytest.approx(
            sigma_word(array), rel=1e-12
        )
        assert _value(frame, scale, POOLED, "sigma_cell") ** 2 == pytest.approx(
            squares["ms_pooled"], rel=1e-12
        )
        assert _value(frame, scale, POOLED, "var_run") == pytest.approx(
            squares["var_run"], rel=1e-12
        )
        per_learner_word, per_learner_cell, per_learner_run = [], [], []
        for index in range(n_learners):
            config = f"learner{index:03d}"
            block = array[index]
            within = block - block.mean(axis=1, keepdims=True)
            adjusted = within - within.mean(axis=0, keepdims=True)
            reference = math.sqrt((adjusted**2).sum() / ((n_words - 1) * (n_seeds - 1)))
            assert _value(frame, scale, config, "sigma_word") == pytest.approx(reference, rel=1e-12)
            # The difference of two mean squares loses a few digits, so 1e-9 and not 1e-12.
            assert _value(frame, scale, config, "var_run") == pytest.approx(
                _run_variance_by_loops(block), rel=1e-9
            )
            cell_sd = block.std(axis=1, ddof=1)
            assert _value(frame, scale, config, "sigma_cell") == pytest.approx(
                math.sqrt((cell_sd**2).mean()), rel=1e-12
            )
            for p in (10, 50, 90):
                assert _value(frame, scale, config, f"cell_sd_p{p}") == pytest.approx(
                    np.percentile(cell_sd, p), rel=1e-12
                )
            per_learner_word.append(_value(frame, scale, config, "sigma_word") ** 2)
            per_learner_cell.append(_value(frame, scale, config, "sigma_cell") ** 2)
            per_learner_run.append(_value(frame, scale, config, "var_run"))
        assert np.mean(per_learner_word) == pytest.approx(squares["ms_error"], rel=1e-12)
        assert np.mean(per_learner_cell) == pytest.approx(squares["ms_pooled"], rel=1e-12)
        # Every learner here has a run shift well clear of zero, so no estimate was floored
        # and the pooled run variance is the mean of the learners'.
        assert min(per_learner_run) > 0.0
        assert np.mean(per_learner_run) == pytest.approx(squares["var_run"], rel=1e-9)
        all_sd = array.std(axis=2, ddof=1)
        for p in (10, 50, 90):
            assert _value(frame, scale, POOLED, f"cell_sd_p{p}") == pytest.approx(
                np.percentile(all_sd, p), rel=1e-12
            )
        # The pooled median is no learner's own: the learners differ in it here.
        medians = [np.percentile(block.std(axis=1, ddof=1), 50) for block in array]
        assert min(abs(np.percentile(all_sd, 50) - median) for median in medians) > 1e-6
    # The synthetic pilot has a run shift, so the two sigmas must differ, the cell one larger.
    assert _value(frame, "log2", POOLED, "sigma_cell") > _value(frame, "log2", POOLED, "sigma_word")


def test_report_run_variance_by_hand_and_never_below_zero() -> None:
    """Oracle: hand computation, on two learners of four words by four seeds.

    The first learner's block is a cyclic square, `(w + s) % 4`. Every run has the same mean,
    so there is no run shift at all and the run mean square is 0. Its residuals are the block
    less 1.5, with sum of squares 20 on `3 * 3` degrees of freedom: `ms_error = 20 / 9`. The
    moment estimate of the run variance is then `(0 - 20 / 9) / 4`, below zero, and a variance
    is reported as 0.

    The second learner is the same block with its last two runs 2 later. `ms_error` does not
    move. The run means sit 1 either side of their mean, so `ms_run = 4 * 4 / 3` and the run
    variance is `(16 / 3 - 20 / 9) / 4 = 7 / 9`.

    Pooled over the two, `ms_run = 4 * 4 / (2 * 3)` and the run variance is
    `(8 / 3 - 20 / 9) / 4 = 1 / 9`.
    """
    square = (np.arange(4)[:, None] + np.arange(4)[None, :]) % 4.0
    values = 12.0 + np.stack([square, square + np.array([0.0, 0.0, 2.0, 2.0])])

    frame = report(*_pilot_inputs(values, 16))

    assert _value(frame, "log2", "learner000", "var_run") == 0.0
    assert _value(frame, "log2", "learner001", "var_run") == pytest.approx(7 / 9, rel=1e-9)
    assert _value(frame, "log2", POOLED, "var_run") == pytest.approx(1 / 9, rel=1e-9)
    for config in ("learner000", "learner001"):
        assert _value(frame, "log2", config, "sigma_word") == pytest.approx(
            math.sqrt(20 / 9), rel=1e-12
        )


def test_report_seed_budget_by_hand(pilot) -> None:
    """Oracle: hand computation. With 3 learners and 33 words, `(L - 1)(W - 1)` is 64 and its
    square root 8. So a size of 1 sigma needs 8 seeds to detect and `6.25 * 8 = 50` to name;
    2 sigma needs `8 / 4 = 2` and `ceil(12.5) = 13`. At the pilot's own 8 seeds `d*` is
    `sigma_word * 64 ** 0.25 / sqrt(8)`, which is `sigma_word` itself.

    The sizes are in units of sigma, so the counts are the same on both scales although
    sigma differs between them by orders of magnitude.
    """
    _, _, frame = pilot
    expected = {
        "n_learners": 3,
        "n_words": 33,
        "n_seeds": 8,
        "seeds_to_detect_1": 8,
        "seeds_to_name_1": 50,
        "seeds_to_detect_2": 2,
        "seeds_to_name_2": 13,
    }
    for scale in ("log2", "raw"):
        for statistic, count in expected.items():
            assert _value(frame, scale, POOLED, statistic) == count
        assert _value(frame, scale, POOLED, "d_star") == pytest.approx(
            _value(frame, scale, POOLED, "sigma_word"), rel=1e-12
        )
    assert _value(frame, "raw", POOLED, "sigma_word") > 100 * _value(
        frame, "log2", POOLED, "sigma_word"
    )


def test_report_on_the_level_look(pilot) -> None:
    """Oracle: analytic, on the pilot fixture with its `level` look added. Every run's levels
    sum to `(W + 1) / 2`, so no run is shifted and `var_run` is 0 on every row of `level`,
    while the fixture's run shifts keep it above 0 on `log2`. The `seeds_to_*` rows depend on
    `d`, `L` and `W` alone, so they are the same on all three looks. The sigma rows are in
    shares of the core, so below 1. Every row has a value, the stack rows included, and
    level's pooled `stack_split_p` is Stage 4's own (a differential against
    `variance.decompose` on the same array, splits and seed)."""
    values, (arrays, thinned, fine, cfg), _ = pilot
    log2 = arrays["log2"]
    level = AcquisitionArray(
        to_scale(values, "level"), log2.configs, log2.words, "level", log2.stacks
    )

    frame = report({**arrays, "level": level}, thinned, fine, cfg)

    schemas.validate(frame, "pilot")
    assert not frame["value"].isna().any()
    _, accounting = decompose(level, cfg.analysis.n_splits, cfg.analysis.seed)
    stage4 = dict(zip(accounting["statistic"], accounting["value"], strict=True))
    assert _value(frame, "level", POOLED, "stack_split_p") == stage4["stack_split_p"]
    assert _value(frame, "log2", POOLED, "var_run") > 0.0, "precondition: runs are shifted"
    for config in (*log2.configs, POOLED):
        assert _value(frame, "level", config, "var_run") == 0.0
        assert 0.0 < _value(frame, "level", config, "sigma_word") < 1.0
    budget = frame[frame["statistic"].str.startswith("seeds_to_")]
    wide = budget.pivot(index="statistic", columns="scale", values="value")
    assert len(wide) == 2 * len(cfg.analysis.detectable)
    assert (wide["level"] == wide["log2"]).all() and (wide["raw"] == wide["log2"]).all()


def test_report_resolution_by_hand(pilot) -> None:
    """Oracle: hand computation. At 16 checkpoints per doubling the spacing is 1/16 and the
    rounding variance `(1/16) ** 2 / 12`. Its share is that over `sigma_word ** 2` on the
    log2 scale. The thinned grid has 8 per doubling, so a clean flip moves by `(1/8) / 4`,
    and the inputs were built to move by exactly that. Every point moves by `1/32`, so the
    move's share is `(1/32) ** 2` over `sigma_word ** 2`.

    The thinned grid's share swaps one rounding for the other. `sigma_word ** 2` holds the
    scored grid's rounding variance, so that comes out and `(1/8) ** 2 / 12` goes in, and the
    share is the coarse rounding variance over the result."""
    values, _, frame = pilot
    rounding = (1 / 16) ** 2 / 12
    coarse = (1 / 8) ** 2 / 12
    assert _value(frame, "log2", POOLED, "rounding_variance") == pytest.approx(rounding, rel=1e-12)
    assert _value(frame, "log2", POOLED, "rounding_share") == pytest.approx(
        rounding / sigma_word(values) ** 2, rel=1e-12
    )
    assert _value(frame, "log2", POOLED, "rounding_share_thinned") == pytest.approx(
        coarse / (sigma_word(values) ** 2 - rounding + coarse), rel=1e-12
    )
    assert _value(frame, "log2", POOLED, "thinning_expected_rms") == pytest.approx(1 / 32)
    assert _value(frame, "log2", POOLED, "thinning_ratio") == pytest.approx(1.0, rel=1e-9)
    assert _value(frame, "log2", POOLED, "thinning_max") == pytest.approx(1 / 32, rel=1e-9)
    assert _value(frame, "log2", POOLED, "thinning_share") == pytest.approx(
        (1 / 32) ** 2 / sigma_word(values) ** 2, rel=1e-9
    )


def test_the_thinned_share_is_the_share_the_coarse_grid_itself_reports() -> None:
    """Oracle: planted, with the answer read off the coarse grid. 4 learners by 180 words by
    24 seeds, word noise of 0.12 log2 beside a run shift of 0.20.

    The same latent acquisition points are read on a grid of 16 to a doubling and on a grid of 8.
    A pilot scored on the first. Its `rounding_share_thinned` must be the share the second
    grid has by its own account: the rounding variance of 8 to a doubling over that grid's own
    `sigma_word ** 2`, taken here from `variance.sigma_word` on the coarse readings.

    This is the case the row exists for. The scored grid's share passes the 5% bar and the
    share of the grid half as dense fails it.

    Tolerance 2.5%. Over 40 arrays of this size the row stayed within 0.9% of the coarse
    grid's own share. The coarse rounding variance over the scored grid's `sigma_word ** 2`
    forgets that the coarse grid's noise holds its own rounding. It ran 5.7% high or more on
    the same 40, and the last line shows that this array tells the two apart.
    """
    latent = simulate(
        4, 180, 24, rng=np.random.default_rng(64), sigma=0.12, run_sd=0.2, mu=14.0
    ).values
    fine, coarse = _snapped(latent, 16), _snapped(latent, 8)

    frame = _log2_report(fine, coarse, 16)

    rounding = (1 / 8) ** 2 / 12
    own = rounding / sigma_word(coarse) ** 2
    thinned_share = _value(frame, "log2", POOLED, "rounding_share_thinned")
    scored_share = _value(frame, "log2", POOLED, "rounding_share")
    print(
        f"rounding share: scored grid {scored_share:.4f}, thinned row {thinned_share:.4f}, "
        f"coarse grid's own {own:.4f}"
    )
    assert _value(frame, "log2", POOLED, "thinning_ratio") == pytest.approx(1.0, rel=1e-9)
    assert thinned_share == pytest.approx(own, rel=0.025)
    assert scored_share < 0.05 < thinned_share
    assert rounding / sigma_word(fine) ** 2 > 1.04 * own


def test_report_repeats_exactly(pilot) -> None:
    """Oracle: invariant. The seed splits of the stack check come from `cfg.analysis.seed`,
    so a second call gives the same table to the last bit."""
    _, inputs, frame = pilot
    assert report(*inputs).equals(frame)


def test_report_refuses_a_learner_named_like_the_pooled_row() -> None:
    """Oracle: the contract's row labels. A learner named `all` would share a primary key
    with the pooled rows."""
    values = simulate(2, 12, 4, rng=np.random.default_rng(63), sigma=0.3, mu=14.0).values
    arrays, thinned, fine, cfg = _pilot_inputs(values, 8)
    clash = {
        scale: AcquisitionArray(
            array.values, ("learner000", POOLED), array.words, scale, array.stacks
        )
        for scale, array in arrays.items()
    }
    with pytest.raises(LexlearnError, match="Rename the learner"):
        report(clash, thinned, fine, cfg)
