"""`lexlearn.acquisition`: curves of verdicts reduced to acquisition points (outline, Stage 2).

Every function here returns a plausible number when it is wrong: an acquisition point half a
checkpoint off, a run called ended one checkpoint early, a table with one run's rows under
another's id. So each test states where its expected value comes from, and each plants the
case its function exists to tell apart.
"""

from __future__ import annotations

import itertools
import json
import subprocess
from dataclasses import replace

import numpy as np
import pytest

from lexlearn import LexlearnError, paths, provenance, schemas
from lexlearn.acquisition import (
    acquisition_point,
    checkpoint_steps,
    collect,
    first_correct,
    flips,
    forgotten,
    has_ended,
    reduce_run,
    rounding_variance,
    thin,
)
from lexlearn.config import load_config

#: Four checkpoints one doubling apart: log2 of examples seen is 9, 10, 11, 12.
CHECKPOINTS: tuple[int, ...] = (512, 1024, 2048, 4096)

#: Floats here are sums of a few terms near 10. 1e-12 is hundreds of ulps and far below any
#: checkpoint spacing a test uses.
TOL = 1e-12


def _curve(marks: str) -> np.ndarray:
    """A curve from a string, one character per checkpoint: `"0011"` is wrong, wrong, right, right."""
    return np.array([mark == "1" for mark in marks])


def _curves(*marks: str) -> np.ndarray:
    """Several curves side by side: `(C, n)`, checkpoints first."""
    return np.stack([_curve(text) for text in marks], axis=1)


# --------------------------------------------------------------------------
# acquisition_point, first_correct
# --------------------------------------------------------------------------


def test_a_single_clean_flip_is_the_midpoint() -> None:
    """Oracle: hand computation. On an uneven grid the midpoint is of the two checkpoints the
    flip fell between, which a formula working in checkpoint numbers would get wrong."""
    even = np.array([9.0, 10.0, 11.0, 12.0])
    assert acquisition_point(_curve("0011"), even) == pytest.approx(10.5, abs=TOL)
    assert acquisition_point(_curve("0001"), even) == pytest.approx(11.5, abs=TOL)

    uneven = np.array([9.0, 9.5, 11.0, 14.0])
    assert acquisition_point(_curve("0011"), uneven) == pytest.approx(10.25, abs=TOL)
    assert first_correct(_curve("0011"), uneven) == 11.0


def test_flip_loss_flip_lands_between_the_flips() -> None:
    """Oracle: hand computation of the area above the curve.

    `010111` on 8..13: three half intervals above the curve, so 8 + 1.5 = 9.5. The flips sit at
    8.5 (gained), 9.5 (lost) and 10.5 (gained again), and 8.5 - 9.5 + 10.5 is the same number.
    `0110011` on 8..14: 0.5 + 0 + 0.5 + 1 + 0.5 + 0 above the curve, so 10.5.
    """
    short = acquisition_point(_curve("010111"), np.arange(8.0, 14.0))
    assert short == pytest.approx(9.5, abs=TOL)
    assert 8.5 < short < 10.5
    assert first_correct(_curve("010111"), np.arange(8.0, 14.0)) == 9.0

    long = acquisition_point(_curve("0110011"), np.arange(8.0, 15.0))
    assert long == pytest.approx(10.5, abs=TOL)
    assert 8.5 < long < 12.5


def test_never_and_always_sit_at_the_ends_of_the_grid() -> None:
    """Oracle: the formula's two limits. No area above an always-right curve; all of it above
    a never-right one. `first_correct` has no checkpoint to report for the second."""
    x = np.array([9.0, 9.5, 11.0, 14.0])
    both = _curves("1111", "0000")
    np.testing.assert_allclose(acquisition_point(both, x), [9.0, 14.0], rtol=0, atol=TOL)
    found = first_correct(both, x)
    assert found[0] == 9.0 and np.isnan(found[1])


def _area_above(curve: list[bool], x: list[float]) -> float:
    """Reference acquisition point in plain Python: trapezoids of wrongness, one interval each."""
    total = x[0]
    for j in range(len(x) - 1):
        wrong = (not curve[j]) + (not curve[j + 1])
        total += (x[j + 1] - x[j]) * wrong / 2
    return total


def test_acquisition_point_matches_a_loop_over_intervals() -> None:
    """Oracle: an independent reference written above, a Python loop over single curves.

    Random curves in a `(C, 3, 5)` block on an uneven grid, seed 20281009. It also pins the
    shape rule: checkpoints are axis 0 and the rest comes back untouched.
    """
    rng = np.random.default_rng(20281009)
    x = 8.0 + np.cumsum(rng.uniform(0.05, 0.5, size=17))
    correct = rng.random((17, 3, 5)) < 0.5

    got = acquisition_point(correct, x)

    assert got.shape == (3, 5)
    for i, j in itertools.product(range(3), range(5)):
        want = _area_above(correct[:, i, j].tolist(), x.tolist())
        assert got[i, j] == pytest.approx(want, abs=TOL)
    first = first_correct(correct, x)
    for i, j in itertools.product(range(3), range(5)):
        hits = [x[c] for c in range(17) if correct[c, i, j]]
        assert first[i, j] == hits[0]


def test_appending_correct_checkpoints_changes_nothing() -> None:
    """Oracle: an invariant, with its control.

    Extending a run in which the word stays correct adds no area above the curve, so run
    length drops out. The control is the same extension with the word wrong: that moves the
    point by half the first new interval plus all of the rest, here 0.3 / 2 + 0.7 + 1.1.
    """
    rng = np.random.default_rng(7)
    x = 9.0 + 0.25 * np.arange(12)
    correct = rng.random((12, 40)) < 0.5
    correct[-1] = True
    longer = np.concatenate([x, x[-1] + np.array([0.3, 1.0, 2.1])])
    base = acquisition_point(correct, x)

    kept = np.concatenate([correct, np.ones((3, 40), dtype=bool)])
    np.testing.assert_allclose(acquisition_point(kept, longer), base, rtol=0, atol=TOL)

    lost = np.concatenate([correct, np.zeros((3, 40), dtype=bool)])
    np.testing.assert_allclose(acquisition_point(lost, longer), base + 1.95, rtol=0, atol=TOL)


def test_a_curve_of_scores_or_a_bad_grid_is_refused() -> None:
    """Probabilities go through the formula and come out as a plausible number. So do raw
    example counts in the wrong order. Oracle: the raise site named by the message."""
    x = np.array([9.0, 10.0, 11.0])
    with pytest.raises(TypeError, match="must be bool"):
        acquisition_point(np.array([0.1, 0.6, 0.9]), x)
    with pytest.raises(TypeError, match="must be bool"):
        forgotten(np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        acquisition_point(_curve("011"), np.array([9.0, 11.0, 10.0]))
    with pytest.raises(ValueError, match="strictly increasing"):
        first_correct(_curve("011"), np.array([-np.inf, 10.0, 11.0]))
    with pytest.raises(ValueError, match="3 checkpoints"):
        acquisition_point(_curve("011"), np.array([9.0, 10.0]))


# --------------------------------------------------------------------------
# flips, forgotten
# --------------------------------------------------------------------------


def test_a_planted_forget_is_flagged_and_a_clean_curve_is_not() -> None:
    """Oracle: hand counts on six curves, compared exactly.

    The fourth curve is the trap: right at the start, then lost for good. One flip, and
    forgotten. `flips > 1` would miss it.
    """
    curves = _curves("00111", "01101", "01000", "11000", "00000", "11111")
    assert flips(curves).tolist() == [1, 3, 2, 1, 0, 0]
    assert forgotten(curves).tolist() == [False, True, True, True, False, False]
    assert forgotten(_curve("1")).tolist() is False and flips(_curve("1")).tolist() == 0


# --------------------------------------------------------------------------
# checkpoint_steps, rounding_variance
# --------------------------------------------------------------------------


def test_checkpoint_steps_hit_the_first_target_and_double_on_schedule() -> None:
    """Oracle: analytic, on the schema's default grid (512 examples first, 8 per doubling, batch 32).

    Sixteen steps times 2 ** (1 / 8) is 1.45 steps further on, so no two targets round to one
    step and entry `j` is target `j`. Rounding to a whole step keeps each entry within half a
    batch of its target. A whole doubling of 512 is a whole number of batches, so it is hit
    exactly. Rounding `2a` against twice rounded `a` differs by at most one step.
    """
    first, per_doubling, batch = 512, 8, 32
    steps = list(itertools.islice(checkpoint_steps(first, per_doubling, batch), 120))

    assert all(type(step) is int for step in steps)
    assert all(later > earlier for earlier, later in itertools.pairwise(steps))
    assert steps[0] * batch == first
    for j, step in enumerate(steps):
        assert abs(step * batch - first * 2 ** (j / per_doubling)) <= batch / 2
    for doubling in range(15):
        assert steps[doubling * per_doubling] * batch == first * 2**doubling
    for j in range(len(steps) - per_doubling):
        assert abs(steps[j + per_doubling] - 2 * steps[j]) <= 1


@pytest.mark.parametrize(
    ("first", "per_doubling", "batch", "expected"),
    [
        # Targets over 16: 4, 4.36, 4.76, 5.19, 5.66, 6.17, 6.73, 7.34, 8, 8.72, 9.51, 10.37,
        # 11.31, 12.34, 13.45, 14.67, 16. Seventeen targets, twelve distinct steps.
        (64, 8, 16, [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16]),
        # Targets over 32: 0.125, 0.18, 0.25, 0.35 round to no step; 0.5, 0.71, 1, 1.41 to
        # step 1; then 2, 2.83, 4, 5.66, 8, 11.31, 16.
        (4, 2, 32, [1, 2, 3, 4, 6, 8, 11, 16]),
        # 40 / 16 is 2.5 exactly: a half goes up, where Python's round() would give 2.
        (40, 1, 16, [3, 5, 10, 20]),
        # smoke.yaml's grid. Targets over 16: 4, 4.76, 5.66, 6.73, 8, 9.51, 11.31, 13.45, 16.
        (64, 4, 16, [4, 5, 6, 7, 8, 10, 11, 13, 16]),
    ],
)
def test_checkpoint_steps_round_and_skip_what_is_no_new_step(
    first: int, per_doubling: int, batch: int, expected: list[int]
) -> None:
    """Oracle: hand computation of `first * 2 ** (j / per_doubling) / batch`, listed beside
    each case, rounded to the nearest step, a step of 0 passed over, each step kept once."""
    steps = checkpoint_steps(first, per_doubling, batch)
    assert list(itertools.islice(steps, len(expected))) == expected


@pytest.mark.parametrize("bad", [(0, 8, 32), (512, 0, 32), (512, 8, 0), (512, -8, 32)])
def test_checkpoint_steps_refuse_what_would_never_advance(bad: tuple[int, int, int]) -> None:
    """With no examples to aim at, or a grid that shrinks, every target rounds to step 1 and
    an endless iterator would spin without yielding. Oracle: the raise."""
    with pytest.raises(ValueError, match="at least 1"):
        next(checkpoint_steps(*bad))


def test_rounding_variance_is_the_spacing_squared_over_twelve() -> None:
    """Oracle: analytic. Spacing 1 / 8 gives 1 / 768; halving the spacing quarters it."""
    assert rounding_variance(8) == pytest.approx(1 / 768, rel=1e-15)
    assert rounding_variance(1) == pytest.approx(1 / 12, rel=1e-15)
    assert rounding_variance(16) == pytest.approx(rounding_variance(8) / 4, rel=1e-15)


def test_rounding_error_of_a_clean_flip_has_the_stated_variance() -> None:
    """The outline's claim: an acquisition point's rounding error has variance spacing ** 2 / 12.

    Planted signal: 80,000 words whose true acquisition time is uniform on the log2 scale and
    whose curve is wrong before it and right after. Oracle: analytic, the variance of a uniform
    error one interval wide. With kurtosis 1.8 the standard error of the variance estimate is
    sqrt(0.8 / 80000) = 0.3% of it, so 2% is about six of them. Seed 20281009.
    """
    per_doubling = 4
    rng = np.random.default_rng(20281009)
    x = 9.0 + np.arange(6 * per_doubling + 1) / per_doubling
    truth = rng.uniform(x[2], x[-3], size=80_000)
    correct = x[:, None] >= truth[None, :]

    error = acquisition_point(correct, x) - truth

    spacing = 1 / per_doubling
    assert np.abs(error).max() <= spacing / 2 + TOL
    assert error.var(ddof=1) == pytest.approx(rounding_variance(per_doubling), rel=0.02)
    assert abs(error.mean()) < 6 * spacing / np.sqrt(12 * error.size)


# --------------------------------------------------------------------------
# thin
# --------------------------------------------------------------------------


@pytest.mark.parametrize("flip", range(1, 13))
def test_thinning_a_single_flip_moves_it_a_quarter_of_the_coarse_spacing(flip: int) -> None:
    """Oracle: hand algebra, for a flip in every interval of a 13-checkpoint grid.

    Fine spacing 1 / 8, coarse 1 / 4. The fine grid puts the flip at the middle of one fine
    interval. The coarse grid puts it at the middle of two. When the last wrong checkpoint is
    one the coarse grid keeps, that is 1 / 16 later. When it is one the coarse grid drops,
    1 / 16 earlier. Never anything else.
    """
    fine, coarse = 1 / 8, 1 / 4
    x = 9.0 + fine * np.arange(13)
    correct = np.arange(13) >= flip

    thinned, coarse_x = thin(correct, x, 2)
    shift = acquisition_point(thinned, coarse_x) - acquisition_point(correct, x)

    np.testing.assert_array_equal(coarse_x, x[[0, 2, 4, 6, 8, 10, 12]])
    np.testing.assert_array_equal(thinned, correct[[0, 2, 4, 6, 8, 10, 12]])
    assert abs(shift) == pytest.approx(coarse / 4, abs=TOL)
    last_wrong_is_kept = (flip - 1) % 2 == 0
    assert shift == pytest.approx(coarse / 4 if last_wrong_is_kept else -coarse / 4, abs=TOL)


def test_thin_keeps_every_nth_checkpoint_from_the_first() -> None:
    """Oracle: the index list written out. Six checkpoints by 2 keeps 0, 2, 4 and so stops
    one short of the end; by 1 it keeps all; by 0 there is no grid.

    The second curve is right at every checkpoint the coarse grid drops and wrong at every
    one it keeps, so thinned it reads as never correct: the trap in the docstring.

    The third is the case a run that trained past its plan leaves behind: a word first read
    at the last checkpoint, which the thinning cuts off. By hand its point is 13.5 on the
    full grid, the middle of the last interval, and 13.0 thinned, the last checkpoint kept:
    half a fine interval earlier, the size of a clean flip's move."""
    x = np.arange(9.0, 15.0)
    curves = _curves("000111", "010101", "000001")
    thinned, coarse_x = thin(curves, x, 2)
    assert coarse_x.tolist() == [9.0, 11.0, 13.0]
    assert thinned.tolist() == [[False] * 3, [False] * 3, [True, False, False]]
    assert acquisition_point(curves, x)[2] == pytest.approx(13.5, abs=TOL)
    assert acquisition_point(thinned, coarse_x)[2] == pytest.approx(13.0, abs=TOL)
    assert np.isnan(first_correct(thinned, coarse_x)[2])
    same, same_x = thin(curves, x, 1)
    np.testing.assert_array_equal(same, curves)
    np.testing.assert_array_equal(same_x, x)
    with pytest.raises(ValueError, match="at least 1"):
        thin(curves, x, 0)


# --------------------------------------------------------------------------
# has_ended
# --------------------------------------------------------------------------


def _verdict_rows(*rows: str) -> np.ndarray:
    """`(C, W)` verdicts, one string per checkpoint and one character per core word."""
    return np.stack([_curve(row) for row in rows], axis=0)


def test_a_run_ends_only_with_its_plan_trained_and_every_core_word_read() -> None:
    """Oracle: hand cases, each condition failing alone. With a plan of 1,000 examples, three
    perfect checkpoints at 999 examples seen are not an end and at 1,000 they are. With the
    plan trained, a word never read right keeps the run open, and it ends once that word is
    read. A training loop keeps its history in lists, so the last cases pass lists."""
    perfect = _verdict_rows("11", "11", "11")
    assert not has_ended(perfect, 999, 1000)
    assert has_ended(perfect, 1000, 1000)
    assert not has_ended(_verdict_rows("10", "10", "10"), 1000, 1000)
    assert has_ended(_verdict_rows("10", "10", "11"), 1000, 1000)
    assert has_ended([[True, True]] * 3, 1000, 1000)
    assert not has_ended([[True, False]] * 3, 1000, 1000)


def test_ending_at_the_edge_of_the_plan() -> None:
    """Oracle: hand cases at the boundary. The plan's length is met at exactly that many
    examples: one example under is not an end, the count itself is, and so is any count
    past it. However early the words were read, no count under the plan ends the run: one
    checkpoint with every word right, far short of the plan, does not."""
    read_early = _verdict_rows("11", "11", "11", "11")
    assert [has_ended(read_early, seen, 4096) for seen in (4095, 4096, 4097, 2**24)] == [
        False,
        True,
        True,
        True,
    ]
    assert not has_ended(_verdict_rows("11"), 64, 4096)
    assert has_ended(_verdict_rows("11"), 64, 64)


def test_a_word_read_once_counts_however_it_fared_after() -> None:
    """Oracle: hand cases. There is no stability window. A word right at one checkpoint and
    wrong at every other has been read, wherever that checkpoint lies: the first, the middle
    or the last. A word wrong at the latest checkpoint does not keep a run open, and two
    words never right at the same checkpoint have still both been read. Only a word with no
    right verdict at all does."""
    assert has_ended(_verdict_rows("11", "10", "10", "10"), 5000, 4096)
    assert has_ended(_verdict_rows("10", "11", "10", "10"), 5000, 4096)
    assert has_ended(_verdict_rows("10", "10", "10", "11"), 5000, 4096)
    assert has_ended(_verdict_rows("10", "01", "10", "00"), 5000, 4096)
    assert not has_ended(_verdict_rows("10", "10", "10", "10"), 5000, 4096)
    assert not has_ended(_verdict_rows("00", "00", "00", "00"), 5000, 4096)


def test_has_ended_refuses_what_is_not_one_runs_history() -> None:
    """Oracle: the raise. Scores in place of verdicts, a single curve where a row per
    checkpoint is wanted, a history with no core word, and a count that is not a count of
    examples each give a plausible answer if let through: a column of scores is truthy, and
    no core word at all reads as every word read."""
    with pytest.raises(TypeError, match="must be bool"):
        has_ended(np.full((3, 2), 0.9), 1000, 1000)
    with pytest.raises(ValueError, match=r"\(C, W\) with at least one core word"):
        has_ended(_curve("111"), 1000, 1000)
    with pytest.raises(ValueError, match=r"\(C, W\) with at least one core word"):
        has_ended(np.zeros((3, 0), dtype=bool), 1000, 1000)
    for seen, plan in ((0, 1000), (1000, 0), (-64, 1000)):
        with pytest.raises(ValueError, match="at least 1"):
            has_ended(_verdict_rows("11"), seen, plan)


# --------------------------------------------------------------------------
# configs/pilot.yaml beside configs/base.yaml
# --------------------------------------------------------------------------


@pytest.fixture
def pilot_config():
    """`configs/base.yaml` with `configs/pilot.yaml` on top: the first pilot, as its runs trained."""
    return load_config(paths.CONFIGS_DIR / "base.yaml", paths.CONFIGS_DIR / "pilot.yaml")


def _log2_grid(first_examples: int, per_doubling: int, batch_size: int, count: int) -> np.ndarray:
    """log2 of examples seen at the first `count` checkpoints of a grid."""
    steps = itertools.islice(checkpoint_steps(first_examples, per_doubling, batch_size), count)
    return np.log2(np.fromiter(steps, dtype=np.float64) * batch_size)


def test_the_holdout_window_spans_a_doubling_less_one_interval_on_both_grids(
    base_config, pilot_config
) -> None:
    """One window counts checkpoints: a run's holdout accuracy is the mean over its last
    `checkpoints.per_doubling` checkpoints. Oracle: the two grids themselves, read back from
    `2 ** 20` examples, at the batch size of the config's schedule. A window of `k`
    checkpoints spans `k - 1` intervals, so on any grid it spans one doubling less one of its
    own intervals: 127/128 on base.yaml's grid of 128, 15/16 on the first pilot's 16. A window
    fixed at 8 checkpoints would span 7/128 on the first.

    The plan and the cap are counted in examples and are the same in both configs, so how a
    run ends does not follow the grid.
    """
    assert pilot_config.schedule == base_config.schedule
    assert pilot_config.extension == base_config.extension
    for cfg, expected in ((base_config, 127 / 128), (pilot_config, 15 / 16)):
        per_doubling = cfg.checkpoints.per_doubling
        grid = _log2_grid(
            cfg.checkpoints.first_examples, per_doubling, cfg.schedule.batch_size, 12 * per_doubling
        )
        grid = grid[grid <= 20.0]
        assert 20.0 - grid[-1] < 1 / per_doubling, "the grid reaches 2 ** 20"
        # A step is a whole batch. At half a million examples that moves a checkpoint by under
        # 1e-4 on the log2 scale, so 1e-3 is slack for the grid and nothing else.
        assert grid[-1] - grid[-per_doubling] == pytest.approx(expected, abs=1e-3)


def test_thinning_a_grid_by_two_halves_its_density(base_config, pilot_config) -> None:
    """Oracle: the grids themselves, no randomness. Job 3 of the pilot thins the scored grid
    by two: on base.yaml's grid of 128, which the pilot rerun is scored on, every second
    checkpoint is a grid of 64 a doubling; on the first pilot's 16, a grid of 8.

    Checked past the first seven doublings. From there a step is under a thousandth of the
    examples seen, so whole batches move an interval by less than 1e-3 on the log2 scale.
    """
    for cfg in (base_config, pilot_config):
        per_doubling = cfg.checkpoints.per_doubling
        fine = _log2_grid(
            cfg.checkpoints.first_examples, per_doubling, cfg.schedule.batch_size, 12 * per_doubling
        )
        _, thinned = thin(np.zeros(fine.size, dtype=bool), fine, 2)
        late = 7 * per_doubling // 2
        assert thinned.size == fine.size // 2
        np.testing.assert_allclose(np.diff(thinned[late:]), 2 / per_doubling, atol=1e-3)


@pytest.mark.parametrize(("batch_size", "shared"), [(16, 120), (32, 1)])
def test_the_thinned_grid_need_not_be_the_coarse_grid_itself(batch_size: int, shared: int) -> None:
    """Oracle: the step lists, no randomness. Every second checkpoint of a grid of 16 to a
    doubling is as dense as a grid of 8 and need not be that grid.

    A target that rounds to a step already taken yields no checkpoint, so the entry number
    runs behind the target number from then on, and `thin` counts entries. With a batch of 16
    no early target collides and all 120 checkpoints are shared. With a batch of 32, the batch
    of base.yaml's schedule, one target of the first doubling is passed over: the
    thinned steps start 16, 18, 20, 22 where the coarse ones start 16, 17, 19, 21, and only
    the first checkpoint is shared. Past the uneven start the thinned grid sits half a coarse
    interval after the coarse one, entry for entry.
    """
    fine = _log2_grid(512, 16, batch_size, 240)
    _, thinned = thin(np.zeros(fine.size, dtype=bool), fine, 2)
    coarse = _log2_grid(512, 8, batch_size, 120)

    assert int(np.sum(thinned == coarse)) == shared
    if batch_size == 32:
        assert np.rint(2.0 ** thinned[:4] / 32).tolist() == [16, 18, 20, 22]
        assert np.rint(2.0 ** coarse[:4] / 32).tolist() == [16, 17, 19, 21]
        np.testing.assert_allclose(thinned[56:] - coarse[56:], 1 / 16, atol=1e-3)


# --------------------------------------------------------------------------
# reduce_run
# --------------------------------------------------------------------------


def _trajectory(run_id: str, curves: dict[str, str], checkpoints: tuple[int, ...] = CHECKPOINTS):
    """A `trajectory` frame in its schema from one string of 0s and 1s per word."""
    import pandas as pd

    rows = [
        (checkpoint, word, mark == "1")
        for word, marks in curves.items()
        for checkpoint, mark in zip(checkpoints, marks, strict=True)
    ]
    return pd.DataFrame(
        {
            "run_id": pd.array([run_id] * len(rows), dtype="string"),
            "checkpoint": pd.array([row[0] for row in rows], dtype="int64"),
            "word": pd.array([row[1] for row in rows], dtype="string"),
            "correct": pd.array([row[2] for row in rows], dtype="bool"),
        }
    )


SPEC = {"run_id": "tiny-s0003", "config": "tiny", "seed": 3}


def test_reduce_run_gives_one_hand_checked_row_per_core_word() -> None:
    """Oracle: hand computation on checkpoints 512, 1024, 2048, 4096 (log2 9 to 12).

    cat `0011`: one flip between 10 and 11, so 10.5. dog `1111`: 9. eel `0101`: three half
    intervals above the curve, 10.5, and it was lost once. The trajectory rows are shuffled
    and carry a holdout word, and the core words are asked for out of order: none of that may
    show in the result.
    """
    trajectory = _trajectory(
        "tiny-s0003", {"cat": "0011", "dog": "1111", "eel": "0101", "zzz": "0001"}
    )
    shuffled = trajectory.sample(frac=1.0, random_state=11).reset_index(drop=True)

    frame = reduce_run(shuffled, SPEC, ["eel", "cat", "dog"])

    schemas.validate(frame, "acquisition")
    assert list(frame.columns) == list(schemas.column_names("acquisition"))
    assert frame["word"].tolist() == ["eel", "cat", "dog"]
    assert frame["run_id"].tolist() == ["tiny-s0003"] * 3
    assert frame["config"].tolist() == ["tiny"] * 3 and frame["seed"].tolist() == [3] * 3
    np.testing.assert_allclose(frame["acquisition_point"], [10.5, 10.5, 9.0], rtol=0, atol=TOL)
    np.testing.assert_allclose(frame["first_correct"], [10.0, 11.0, 9.0], rtol=0, atol=TOL)
    assert frame["flips"].tolist() == [3, 1, 0]
    assert frame["forgotten"].tolist() == [True, False, False]


def test_reduce_run_on_a_thinned_grid() -> None:
    """Oracle: hand computation. On log2 8 to 12, `00011` flips between 10 and 11: 10.5. Every
    second checkpoint is 8, 10, 12 with verdicts `001`: 11.0. The shift is a quarter of the
    coarse spacing of 2."""
    trajectory = _trajectory("tiny-s0003", {"cat": "00011"}, (256, 512, 1024, 2048, 4096))
    fine = reduce_run(trajectory, SPEC, ["cat"])
    coarse = reduce_run(trajectory, SPEC, ["cat"], thin_factor=2)
    assert fine["acquisition_point"].tolist() == pytest.approx([10.5], abs=TOL)
    assert coarse["acquisition_point"].tolist() == pytest.approx([11.0], abs=TOL)
    assert coarse["first_correct"].tolist() == pytest.approx([12.0], abs=TOL)


def test_reduce_run_marks_a_word_never_correct() -> None:
    """Oracle: the formula's limit. A word never right sits at the last checkpoint, and it has
    no first correct checkpoint.

    That null is the one thing this row is allowed beyond what the `acquisition` schema
    declares: the check below lets `first_correct` hold it and holds every other column to
    the schema as written. Only a run that has not ended can produce such a row.
    """
    frame = reduce_run(_trajectory("tiny-s0003", {"eel": "0000", "cat": "0011"}), SPEC, ["eel"])
    assert frame["acquisition_point"].tolist() == pytest.approx([12.0], abs=TOL)
    assert frame["first_correct"].isna().tolist() == [True]
    assert frame["flips"].tolist() == [0] and frame["forgotten"].tolist() == [False]
    relaxed = [
        replace(spec, nullable=True) if spec.name == "first_correct" else spec
        for spec in schemas.SCHEMAS["acquisition"]
    ]
    schemas.validate(frame, relaxed)


def test_reduce_run_refuses_a_curve_with_a_gap() -> None:
    """A core word with a checkpoint missing would still reduce to a number. Oracle: the raise
    and the word it names, for a word short one verdict, a word absent, and a verdict given
    twice. The intact table is the control."""
    import pandas as pd

    trajectory = _trajectory("tiny-s0003", {"cat": "0011", "dog": "0111"})
    assert len(reduce_run(trajectory, SPEC, ["cat", "dog"])) == 2

    gap = trajectory[~((trajectory["word"] == "cat") & (trajectory["checkpoint"] == 2048))]
    with pytest.raises(LexlearnError, match=r"1 of 2 core words.*\['cat'\]"):
        reduce_run(gap, SPEC, ["cat", "dog"])
    with pytest.raises(LexlearnError, match=r"1 of 3 core words.*\['eel'\]"):
        reduce_run(trajectory, SPEC, ["cat", "dog", "eel"])
    twice = pd.concat([trajectory, trajectory.iloc[[5]]], ignore_index=True)
    with pytest.raises(LexlearnError, match=r"1 of 2 core words.*\['dog'\]"):
        reduce_run(twice, SPEC, ["cat", "dog"])


def test_reduce_run_refuses_another_runs_rows_and_a_zero_checkpoint() -> None:
    """One run's curves under another's id would count as a replicate that was never trained.
    A checkpoint of 0 examples has no log2. Oracle: the raise site named by the message."""
    with pytest.raises(LexlearnError, match="holds rows of"):
        reduce_run(_trajectory("tiny-s0004", {"cat": "0011"}), SPEC, ["cat"])
    with pytest.raises(LexlearnError, match="holds rows of no run"):
        reduce_run(_trajectory("tiny-s0003", {}), SPEC, ["cat"])
    with pytest.raises(LexlearnError, match="not a count of examples"):
        reduce_run(_trajectory("tiny-s0003", {"cat": "0011"}, (0, 512, 1024, 2048)), SPEC, ["cat"])


# --------------------------------------------------------------------------
# collect
# --------------------------------------------------------------------------


def _write_run(
    runs_dir,
    config: str,
    seed: int,
    curves: dict[str, str],
    *,
    checkpoints: tuple[int, ...] = CHECKPOINTS,
    record: bool = True,
    **over,
) -> str:
    """Write one run directory as `lexlearn.train` does: the trajectory, then `run.json`.

    `run.json` carries every key the contract lists. `over` replaces any of them. With
    `record=False` the run looks interrupted: a trajectory and no record.
    """
    run_id = f"{config}-s{seed:04d}"
    assert paths.run_dir(run_id).parent == runs_dir, "the runs_dir fixture is not in force"
    provenance.write_table(
        "trajectory",
        _trajectory(run_id, curves, checkpoints),
        stage="train",
        config_hash="0" * 64,
        inputs=[],
        path=paths.run_trajectory(run_id),
    )
    body = {
        "run_id": run_id,
        "config": config,
        "seed": seed,
        "stack_id": f"{config}-k01",
        "status": "ended",
        "ended": True,
        "examples_seen": checkpoints[-1],
        "n_checkpoints": len(checkpoints),
        "core_read_at": checkpoints[-2],
        "holdout_accuracy": 0.75,
        "n_forgotten": 0,
        "wall_seconds": 1.5,
        "config_hash": "0" * 64,
        "learner": {"name": config},
        "init_seed": 101,
        "order_seed": 202,
        "readout_rule": "log_odds",
        "n_training_words": len(curves),
        "n_core": len(curves),
        "n_holdout": 0,
        "parameters": 1000,
        "checkpoints": list(checkpoints),
        "loss": [1.0] * len(checkpoints),
        "weights": [],
        "bridge": {},
        "device": "cpu",
    } | over
    if record:
        paths.run_record(run_id).write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    return run_id


def _design(*runs: tuple[str, int]):
    """The three `design` columns `collect` reads, in their schema dtypes."""
    import pandas as pd

    return pd.DataFrame(
        {
            "run_id": pd.array([f"{config}-s{seed:04d}" for config, seed in runs], dtype="string"),
            "config": pd.array([config for config, _ in runs], dtype="string"),
            "seed": pd.array([seed for _, seed in runs], dtype="int32"),
        }
    )


def _words(core: list[str], holdout: list[str]):
    """The two `words` columns `collect` reads. One background word rides along."""
    import pandas as pd

    words = [*core, *holdout, "the"]
    roles = ["core"] * len(core) + ["holdout"] * len(holdout) + ["background"]
    return pd.DataFrame(
        {"word": pd.array(words, dtype="string"), "role": pd.array(roles, dtype="string")}
    )


def test_collect_reduces_every_run_in_design_order(runs_dir, tmp_path) -> None:
    """Oracle: hand computation on run directories this test writes, checkpoints log2 9 to 12.

    Four runs, two configurations by two seeds, core words cat and dog, holdout word zzz.
    `b-s0002` is capped: its record says not ended, and dog was never read right in it. Its
    record also carries a `core_read_at`, which no capped run has: planted, as a record
    written by another hand might hold one. The run keeps its rows in both tables and loses
    the `core_read_at`, which the `runs` schema defines as null for such a run. Its unread
    word sits at the last checkpoint with no first correct checkpoint. The design lists the
    runs out of sorted order and both tables must follow it.

    Acquisition points: `0011` 10.5, `0111` 9.5, `0001` 11.5, `1111` 9, `0101` 10.5, and `0000`
    is the last checkpoint, 12.
    """
    import pandas as pd

    _write_run(runs_dir, "a", 1, {"cat": "0011", "dog": "0111", "zzz": "0001"})
    _write_run(runs_dir, "a", 2, {"cat": "0001", "dog": "1111", "zzz": "0000"}, examples_seen=9)
    _write_run(runs_dir, "b", 1, {"cat": "0111", "dog": "0011", "zzz": "0000"}, wall_seconds=7.25)
    _write_run(
        runs_dir,
        "b",
        2,
        {"cat": "0101", "dog": "0000", "zzz": "0000"},
        status="capped",
        ended=False,
        core_read_at=1024,
        n_forgotten=1,
        holdout_accuracy=0.25,
    )
    design = _design(("b", 2), ("a", 1), ("b", 1), ("a", 2))

    acquisition, runs = collect(design, _words(["cat", "dog"], ["zzz"]))

    schemas.validate(acquisition, "acquisition")
    schemas.validate(runs, "runs")
    order = ["b-s0002", "a-s0001", "b-s0001", "a-s0002"]
    assert runs["run_id"].tolist() == order
    assert acquisition["run_id"].tolist() == [run_id for run_id in order for _ in range(2)]
    assert acquisition["word"].tolist() == ["cat", "dog"] * 4
    assert acquisition["config"].tolist() == ["b", "b", "a", "a", "b", "b", "a", "a"]
    assert acquisition["seed"].tolist() == [2, 2, 1, 1, 1, 1, 2, 2]
    np.testing.assert_allclose(
        acquisition["acquisition_point"],
        [10.5, 12.0, 10.5, 9.5, 9.5, 10.5, 11.5, 9.0],
        rtol=0,
        atol=TOL,
    )
    assert acquisition["first_correct"].isna().tolist() == [False, True] + [False] * 6
    np.testing.assert_allclose(
        acquisition["first_correct"].drop(index=1), [10, 11, 10, 10, 11, 12, 9], rtol=0, atol=TOL
    )
    assert acquisition["flips"].tolist() == [3, 0, 1, 1, 1, 1, 1, 0]
    assert acquisition["forgotten"].tolist() == [True] + [False] * 7

    assert runs["config"].tolist() == ["b", "a", "b", "a"]
    assert runs["seed"].tolist() == [2, 1, 1, 2]
    assert runs["ended"].tolist() == [False, True, True, True]
    assert runs["core_read_at"].isna().tolist() == [True, False, False, False]
    assert runs["core_read_at"].tolist()[1:] == [2048, 2048, 2048]
    assert runs["examples_seen"].tolist() == [4096, 4096, 4096, 9]
    assert runs["n_checkpoints"].tolist() == [4, 4, 4, 4]
    assert runs["holdout_accuracy"].tolist() == [0.25, 0.75, 0.75, 0.75]
    assert runs["n_forgotten"].tolist() == [1, 0, 0, 0]
    assert runs["wall_seconds"].tolist() == [1.5, 1.5, 7.25, 1.5]

    # The real path out of here: the CLI writes both tables and a later verb reads them back.
    for table, frame in (("acquisition", acquisition), ("runs", runs)):
        target = provenance.write_table(
            table, frame, stage="acquire", config_hash="0" * 64, path=tmp_path / f"{table}.parquet"
        )
        pd.testing.assert_frame_equal(provenance.read_table(table, target), frame)


def test_collect_keeps_a_diverged_run_and_says_how_every_run_stopped(runs_dir) -> None:
    """Oracle: hand computation on run directories this test writes, checkpoints log2 9 to
    12, and the record's own word for how the run stopped.

    Three runs of one configuration. One ended. One diverged: its training loss stopped
    being a finite number, its record says so and holds a null where the loss was not
    finite, and its last row of verdicts, scored after the failure, reads nothing. One was
    capped. The `runs` table must carry each run's `status` as its record gives it, with
    `ended` false and no `core_read_at` for the two that did not end. The diverged run is
    not dropped: it keeps its rows in both tables, reduced from the verdicts it recorded,
    `0110` to 10.0 and `0000` to the last checkpoint. Refusing it is `load_array`'s job.

    A record with no `status` is refused by name: the table cannot say how that run stopped.
    """
    _write_run(runs_dir, "a", 1, {"cat": "0011", "dog": "0111"})
    _write_run(
        runs_dir,
        "a",
        2,
        {"cat": "0110", "dog": "0000"},
        status="diverged",
        ended=False,
        core_read_at=None,
        loss=[2.0, 1.5, 1.25, None],
    )
    _write_run(
        runs_dir, "a", 3, {"cat": "0011", "dog": "0000"}, status="capped", ended=False,
        core_read_at=None,
    )  # fmt: skip
    design, words = _design(("a", 1), ("a", 2), ("a", 3)), _words(["cat", "dog"], [])

    acquisition, runs = collect(design, words)

    schemas.validate(acquisition, "acquisition")
    schemas.validate(runs, "runs")
    assert runs["run_id"].tolist() == ["a-s0001", "a-s0002", "a-s0003"]
    assert runs["status"].tolist() == ["ended", "diverged", "capped"]
    assert runs["ended"].tolist() == [True, False, False]
    assert runs["core_read_at"].isna().tolist() == [False, True, True]
    assert acquisition["run_id"].tolist() == ["a-s0001"] * 2 + ["a-s0002"] * 2 + ["a-s0003"] * 2
    np.testing.assert_allclose(
        acquisition["acquisition_point"], [10.5, 9.5, 10.0, 12.0, 10.5, 12.0], rtol=0, atol=TOL
    )

    record = json.loads(paths.run_record("a-s0002").read_text())
    del record["status"]
    paths.run_record("a-s0002").write_text(json.dumps(record))
    with pytest.raises(LexlearnError, match=r"run a-s0002: run\.json has no \['status'\]"):
        collect(design, words)


def test_collect_reports_every_unfinished_run_at_once(runs_dir) -> None:
    """Oracle: a count and a list fixed by what this test leaves unwritten.

    Eight runs designed. One is finished, one was interrupted (a trajectory and no
    `run.json`), six were never started. The error counts seven, names the first five in
    design order and counts the other two. The control: once all eight records exist the same
    call returns eight runs.
    """
    design = _design(*[(config, seed) for config in ("a", "b") for seed in (1, 2, 3, 4)])
    words = _words(["cat"], [])
    _write_run(runs_dir, "a", 1, {"cat": "0011"})
    _write_run(runs_dir, "a", 2, {"cat": "0011"}, record=False)

    with pytest.raises(LexlearnError) as caught:
        collect(design, words)

    message = str(caught.value)
    assert "7 of 8 runs have no run.json" in message
    assert "a-s0002, a-s0003, a-s0004, b-s0001, b-s0002 and 2 more" in message
    assert "a-s0001" not in message and "b-s0003" not in message

    for config, seed in [("a", 2), ("a", 3), ("a", 4), ("b", 1), ("b", 2), ("b", 3), ("b", 4)]:
        _write_run(runs_dir, config, seed, {"cat": "0011"})
    acquisition, runs = collect(design, words)
    assert len(runs) == 8 and len(acquisition) == 8

    paths.run_record("b-s0004").unlink()
    with pytest.raises(LexlearnError, match=r"1 of 8 runs have no run\.json.*: b-s0004\. Train"):
        collect(design, words)


def test_the_unfinished_error_names_the_folder_it_searched(
    runs_dir, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: a planted folder. The run is finished in one runs folder and `collect` is
    pointed at another, empty one. That is the slip of training through `just`, which reads
    `LEXLEARN_RUNS_DIR` from `.env`, and reading back with a bare `uv run`, which does not.

    The error must name the folder it searched, a path only this test knows, and the variable
    that moves it. The control: pointed back at the folder that holds the run, the same call
    returns it, so the run was never unfinished.
    """
    design, words = _design(("a", 1)), _words(["cat"], [])
    _write_run(runs_dir, "a", 1, {"cat": "0011"})
    elsewhere = tmp_path / "not-where-the-runs-are"
    elsewhere.mkdir()

    monkeypatch.setattr(paths, "RUNS_DIR", elsewhere)
    with pytest.raises(LexlearnError) as caught:
        collect(design, words)

    message = str(caught.value)
    assert "1 of 1 runs have no run.json" in message
    assert f"under {elsewhere}" in message
    assert str(runs_dir) not in message
    assert paths.ENV_RUNS_DIR in message

    monkeypatch.setattr(paths, "RUNS_DIR", runs_dir)
    assert collect(design, words)[1]["run_id"].tolist() == ["a-s0001"]


def test_collect_thins_the_curves_and_leaves_the_runs_alone(runs_dir) -> None:
    """Oracle: hand computation. On log2 8 to 12, cat `00011` is 10.5 and reads 11.0 from
    every second checkpoint; dog `01111` is 8.5 and reads 9.0. The `runs` table describes the
    training that happened, so it must not move."""
    import pandas as pd

    grid = (256, 512, 1024, 2048, 4096)
    _write_run(runs_dir, "a", 1, {"cat": "00011", "dog": "01111"}, checkpoints=grid)
    design, words = _design(("a", 1)), _words(["cat", "dog"], [])

    fine, runs_fine = collect(design, words)
    coarse, runs_coarse = collect(design, words, thin_factor=2)

    assert fine["acquisition_point"].tolist() == pytest.approx([10.5, 8.5], abs=TOL)
    assert coarse["acquisition_point"].tolist() == pytest.approx([11.0, 9.0], abs=TOL)
    pd.testing.assert_frame_equal(runs_fine, runs_coarse)
    assert runs_coarse["n_checkpoints"].tolist() == [5]


def test_collect_refuses_a_directory_that_holds_another_run(runs_dir) -> None:
    """A copied run directory would enter the array as a replicate nobody trained, and two
    equal replicates pull the noise estimate down. Oracle: the raise site, for a record of
    another seed, a trajectory of another run, and a record with a key missing. The intact
    directory is the control."""
    design, words = _design(("a", 1)), _words(["cat"], [])
    curves = {"cat": "0011"}

    _write_run(runs_dir, "a", 1, curves)
    assert len(collect(design, words)[1]) == 1

    record = json.loads(paths.run_record("a-s0001").read_text())
    paths.run_record("a-s0001").write_text(json.dumps(record | {"seed": 2}))
    with pytest.raises(LexlearnError, match="records seed 2 where the design has 1"):
        collect(design, words)

    _write_run(runs_dir, "a", 1, curves)
    provenance.write_table(
        "trajectory",
        _trajectory("a-s0002", curves),
        stage="train",
        config_hash="0" * 64,
        path=paths.run_trajectory("a-s0001"),
    )
    with pytest.raises(LexlearnError, match="holds rows of"):
        collect(design, words)

    _write_run(runs_dir, "a", 1, curves)
    record = json.loads(paths.run_record("a-s0001").read_text())
    del record["core_read_at"]
    paths.run_record("a-s0001").write_text(json.dumps(record))
    with pytest.raises(LexlearnError, match=r"run\.json has no \['core_read_at'\]"):
        collect(design, words)


def test_collect_refuses_tables_with_nothing_to_reduce(runs_dir) -> None:
    """No core words means no columns of `A`; no design rows means no runs. Oracle: the raise."""
    _write_run(runs_dir, "a", 1, {"cat": "0011"})
    with pytest.raises(LexlearnError, match="no core rows"):
        collect(_design(("a", 1)), _words([], ["cat"]))
    with pytest.raises(LexlearnError, match="no runs"):
        collect(_design(), _words(["cat"], []))


# --------------------------------------------------------------------------
# What the module may import
# --------------------------------------------------------------------------


def test_acquisition_imports_without_torch_bridge_or_pandas(python_executable: str) -> None:
    """Oracle: `sys.modules` of a fresh interpreter. In this process other tests have loaded
    pandas already, so only a subprocess can see what the module itself pulls in."""
    code = (
        "import sys; import lexlearn.acquisition;"
        "print(sorted({m.split('.')[0] for m in sys.modules}"
        " & {'torch', 'bridge', 'pandas', 'scipy', 'numpy'}))"
    )
    done = subprocess.run(
        [python_executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "['numpy']"
