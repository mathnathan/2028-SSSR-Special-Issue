"""`lexlearn.naming`: every claim of Stage 5b against an array with a known answer.

Each test names its oracle: a hand computation, an analytic result, a reference written out in
this file, an invariant, or a signal planted with `lexlearn.synthetic`.

A p-value is never asserted on one array. An unrelated feature passes a 5% test in about one
array in twenty by construction, so a test that needs one fixed seed to "not pass" passes or
fails by the choice of seed. Counts over several arrays are asserted instead, with the bound
taken from the binomial at the ceiling these tests set, 0.1 (`CEILING`).

The shuffle test, which asks whether a feature would line up with an axis by chance, has its
own section. Its three slow tests reproduce the simulations that decided its design: families
against single words, the best of all against the best-looking, and how few configurations
the learner side can do with.

Five slow tests record where Stage 5b does not do what a reader would assume, and do not hide
it:

* the projected sum of squares passes unrelated features more and more often as `H` grows
  (`test_projected_sum_squares_alone_passes_unrelated_features_once_h_is_strong`), and sooner on
  the learner side (`test_projected_sum_squares_passes_unrelated_learner_options_sooner`);
* the coefficient interval sits nearer zero than its own coefficient and seldom holds the
  planted value (`test_the_coefficient_interval_sits_nearer_zero_than_the_planted_value`);
* a test that assumes independent noise names a feature that follows the clusters of the
  noise, where the seed-split null does not
  (`test_the_seed_split_null_holds_where_an_independent_noise_test_does_not`);
* once a component is real and the noise has a shape, `alignment_p` passes unrelated
  features that vary where the noise is weak and misses true ones that vary where it is
  strong (`test_alignment_p_follows_the_shape_of_the_noise_once_a_component_is_real`).

Bounds that are measured and not derived say so. Run with `-rP` to read the numbers.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest

from lexlearn import LexlearnError, schemas
from lexlearn.design import detection_threshold
from lexlearn.naming import (
    CONFIRMATORY,
    SIDES,
    alignment,
    centred_unit,
    name,
    name_side,
    partial_alignment,
    projected_sum_squares,
    shuffle_test,
)
from lexlearn.structure import bootstrap_loadings, svd
from lexlearn.synthetic import rank_one, simulate, simulate_multiplicative, stack_labels
from lexlearn.variance import (
    AcquisitionArray,
    cell_means,
    double_centre,
    mean_squares,
    split_nulls,
    sum_squares,
)

#: The outline's own anchor shape (Stage 3): 20 learners by 200 words. Twelve seeds.
L, W, S = 20, 200, 12
N_SPLITS = 200

#: The ceiling these tests set on the false-name rate of an unrelated feature.
CEILING = 0.1


def _unit(n: int, rng: np.random.Generator) -> np.ndarray:
    """A random direction over `n` units: unit length, summing to zero."""
    draw = rng.standard_normal(n)
    draw -= draw.mean()
    return draw / np.linalg.norm(draw)


def _beside(direction: np.ndarray, cosine: float, rng: np.random.Generator) -> np.ndarray:
    """A centred unit vector whose cosine with `direction` is exactly `cosine`."""
    other = _unit(len(direction), rng)
    other -= (other @ direction) * direction
    other /= np.linalg.norm(other)
    return cosine * direction + math.sqrt(1.0 - cosine**2) * other


def _array(values: np.ndarray, scale: str = "log2") -> AcquisitionArray:
    """The values with plain labels: `c00`, `c01`, ... and `w000`, `w001`, ..."""
    n_learners, n_words, n_seeds = values.shape
    return AcquisitionArray(
        values=values,
        configs=tuple(f"c{i:02d}" for i in range(n_learners)),
        words=tuple(f"w{j:03d}" for j in range(n_words)),
        scale=scale,
        stacks=stack_labels(n_learners, n_seeds),
    )


def _frame(labels, **columns):
    """A feature frame indexed by the given labels."""
    import pandas as pd

    return pd.DataFrame(columns, index=list(labels))


def _planted_name(ratio: float, seed: int):
    """A 20 by 200 array with one component at `ratio * d*`, and two word features.

    `planted` has a cosine of exactly 0.7 with the true word axis. `unrelated` is a fresh
    normal draw. `ratio == 0` plants no interaction at all.
    """
    rng = np.random.default_rng(seed)
    planted = _unit(W, rng)
    axis = _beside(planted, 0.7, rng)
    size = ratio * detection_threshold(1.0, S, L, W)
    h = size * np.outer(_unit(L, rng), axis) if ratio > 0 else None
    unrelated = rng.standard_normal(W)
    array = _array(simulate(L, W, S, rng=rng, h=h).values)
    return array, _frame(array.words, planted=planted, unrelated=unrelated)


def _word_side(array: AcquisitionArray, features, *, n_bootstrap: int = 10, n_shuffles: int = 2000):
    """Stage 5b on the word side at rank one, indexed by feature.

    The defaults run the shuffle test at `name_side`'s own 2000 shuffles and draw 10 bootstrap
    loadings. A rate test that reads neither shuffle column passes `n_shuffles=1`, and
    `n_bootstrap=2` when it reads no coefficient interval either. The shuffles, the bootstrap
    and the seed-split nulls each draw from a generator of their own, so every other column is
    the same to the last bit.
    """
    rows = name_side(
        array,
        features,
        "word",
        rank=1,
        n_splits=N_SPLITS,
        n_bootstrap=n_bootstrap,
        seed=1,
        n_shuffles=n_shuffles,
    )
    return rows.set_index("feature")


@functools.cache
def _planted_word_side(ratio: float, seed: int, *, n_bootstrap: int, n_shuffles: int):
    """`_word_side` on `_planted_name(ratio, seed)`, computed once for each set of arguments.

    Two rate tests count over the same 100 arrays at `3 d*`, and the second is handed the rows
    the first computed. The key holds everything that reaches `name_side` and can differ
    between two calls: the array and its features through `ratio` and `seed`, and the two
    counts. It follows the order the keywords are written in, so the two tests write the call
    alike.

    The frame is shared between its callers: read it, never write to it.
    """
    return _word_side(*_planted_name(ratio, seed), n_bootstrap=n_bootstrap, n_shuffles=n_shuffles)


# --------------------------------------------------------------------------
# centred_unit: a feature as a direction
# --------------------------------------------------------------------------


def test_centred_unit_by_hand() -> None:
    """Oracle: hand computation. `(2, 4, 9)` has mean 5, so it centres to `(-3, -1, 4)`, of
    length `sqrt(26)`."""
    direction = centred_unit(np.array([2.0, 4.0, 9.0]))

    np.testing.assert_allclose(direction, np.array([-3.0, -1.0, 4.0]) / math.sqrt(26.0), rtol=1e-15)


def test_centred_unit_gives_a_missing_value_no_pull() -> None:
    """Oracle: hand computation. `(5, nan, 1, nan)` centres over its two values to
    `(2, 0, -2, 0)`, so the direction is `(1, 0, -1, 0) / sqrt(2)`. Filling the gaps with 0
    before centring would give a different vector, which is the mistake this guards."""
    feature = np.array([5.0, np.nan, 1.0, np.nan])

    direction = centred_unit(feature)

    np.testing.assert_allclose(direction, np.array([1.0, 0.0, -1.0, 0.0]) / math.sqrt(2.0))
    assert direction[1] == 0.0 and direction[3] == 0.0
    filled_first = centred_unit(np.nan_to_num(feature, nan=0.0))
    assert not np.allclose(filled_first, direction, atol=0.1)


def test_centred_unit_is_centred_and_ignores_shift_and_scale() -> None:
    """Oracle: invariants. The direction sums to zero and has length 1 with values missing,
    and `a * x + b` gives the same direction as `x`, flipped when `a` is negative."""
    rng = np.random.default_rng(1)
    feature = rng.normal(3.0, 2.0, size=40)
    feature[[4, 17, 30]] = np.nan

    direction = centred_unit(feature)

    assert direction.sum() == pytest.approx(0.0, abs=1e-14)
    assert np.linalg.norm(direction) == pytest.approx(1.0, abs=1e-14)
    np.testing.assert_allclose(centred_unit(7.0 * feature + 100.0), direction, atol=1e-12)
    np.testing.assert_allclose(centred_unit(-0.5 * feature - 3.0), -direction, atol=1e-12)


@pytest.mark.parametrize(
    "feature",
    [
        [3.0, 3.0, 3.0],
        [0.1] * 7,
        [np.nan, 2.0, np.nan],
        [5.0, np.nan, 5.0],
        [np.nan, np.nan],
    ],
    ids=["constant", "constant-in-floats", "one-value", "constant-around-a-gap", "all-missing"],
)
def test_centred_unit_refuses_a_constant(feature: list[float]) -> None:
    """Oracle: planted defects. A feature with fewer than two distinct values has no
    direction. Seven copies of 0.1 are the float trap: their mean is not 0.1, so centring
    leaves rounding noise that would pass for a direction. One changed entry is accepted."""
    with pytest.raises(ValueError, match="same for every unit"):
        centred_unit(np.array(feature))

    assert np.isfinite(centred_unit(np.array([*feature, 9.0, -9.0]))).all()


def test_centred_unit_wants_one_value_per_unit() -> None:
    """Oracle: a planted defect. A table of features is not one feature."""
    with pytest.raises(ValueError, match="one feature value per unit"):
        centred_unit(np.ones((3, 2)))


# --------------------------------------------------------------------------
# alignment and partial_alignment: one loading against one feature
# --------------------------------------------------------------------------


def test_alignment_is_the_absolute_correlation() -> None:
    """Oracle: numpy's Pearson correlation as the reference. With no value missing, the
    absolute cosine with the centred feature is the absolute correlation, whatever the sign
    of the loading and whatever the shift and scale of the feature."""
    rng = np.random.default_rng(2)
    loading = _unit(60, rng)
    feature = math.sqrt(60.0) * loading + rng.standard_normal(60)

    expected = abs(np.corrcoef(loading, feature)[0, 1])

    assert 0.2 < expected < 0.9
    assert alignment(loading, feature) == pytest.approx(expected, abs=1e-12)
    assert alignment(-loading, feature) == pytest.approx(expected, abs=1e-12)
    assert alignment(3.0 * loading, 10.0 - 4.0 * feature) == pytest.approx(expected, abs=1e-12)


def test_alignment_of_planted_directions() -> None:
    """Oracle: analytic. A loading with a cosine of exactly 0.7 to the feature aligns at 0.7,
    the feature itself at 1 and a direction at right angles to it at 0."""
    rng = np.random.default_rng(3)
    feature = _unit(50, rng)

    assert alignment(_beside(feature, 0.7, rng), feature) == pytest.approx(0.7, abs=1e-12)
    assert alignment(feature, feature) == pytest.approx(1.0, abs=1e-12)
    assert alignment(_beside(feature, 0.0, rng), feature) == pytest.approx(0.0, abs=1e-12)


def test_alignment_pays_for_a_missing_value() -> None:
    """Oracle: hand computation. The loading is `(1, 1, -1, -1) / 2` and the feature
    `(5, nan, 1, nan)`, whose direction is `(1, 0, -1, 0) / sqrt(2)`. Their product is
    `(1/2 + 1/2) / sqrt(2) = 1 / sqrt(2)`. On the two units with a value the loading follows
    the feature perfectly. The half of the loading that sits on units with no value is what
    keeps the alignment under 1."""
    loading = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
    feature = np.array([5.0, np.nan, 1.0, np.nan])

    assert alignment(loading, feature) == pytest.approx(1.0 / math.sqrt(2.0), abs=1e-15)


def test_alignment_refuses_what_has_no_direction() -> None:
    """Oracle: planted defects. A loading of another length, a loading of zeros and a
    constant feature are each refused."""
    with pytest.raises(ValueError, match="one value per unit"):
        alignment(np.ones(4), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="zeros"):
        alignment(np.zeros(3), np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="same for every unit"):
        alignment(np.array([1.0, 0.0, -1.0]), np.array([2.0, 2.0, 2.0]))


def test_partial_alignment_is_the_partial_correlation() -> None:
    """Oracle: the textbook formula for a partial correlation, from the three pairwise
    correlations: `(r_lf - r_lm * r_fm) / sqrt((1 - r_lm^2) * (1 - r_fm^2))`. The loading and
    the feature both lean on the main effect and on each other, so the three differ."""
    rng = np.random.default_rng(4)
    main = rng.standard_normal(80)
    shared = rng.standard_normal(80)
    loading = main + 0.8 * shared + 0.5 * rng.standard_normal(80)
    feature = 2.0 * main + 0.6 * shared + 0.5 * rng.standard_normal(80)

    r_lf = np.corrcoef(loading, feature)[0, 1]
    r_lm = np.corrcoef(loading, main)[0, 1]
    r_fm = np.corrcoef(feature, main)[0, 1]
    expected = abs(r_lf - r_lm * r_fm) / math.sqrt((1.0 - r_lm**2) * (1.0 - r_fm**2))

    assert partial_alignment(loading, feature, main) == pytest.approx(expected, abs=1e-12)
    assert expected < alignment(loading, feature) - 0.1


def test_partial_alignment_takes_out_exactly_the_shared_main_effect() -> None:
    """Oracle: hand computation on directions at right angles. With `m`, `a`, `b` unit
    vectors at right angles, the loading is `m + a / 2`. A feature `m + b` shares only the
    main effect with it: alignment `1 / (sqrt(1.25) * sqrt(2)) = 0.632`, and nothing beyond.
    A feature `m + a` shares the rest as well: its remainder `a` is the loading's remainder,
    so the partial alignment is 1. A main effect of zeros, as the learner side has on
    `level`, takes nothing out: the loading is centred, as every loading of `H-hat` is, so
    the partial alignment is the plain alignment."""
    draw = np.random.default_rng(5).standard_normal((30, 3))
    m, a, b = np.linalg.qr(draw - draw.mean(axis=0))[0].T
    loading = m + 0.5 * a

    assert alignment(loading, m + b) == pytest.approx(1.0 / math.sqrt(2.5), abs=1e-12)
    assert partial_alignment(loading, m + b, m) == pytest.approx(0.0, abs=1e-12)
    assert partial_alignment(loading, m + a, m) == pytest.approx(1.0, abs=1e-12)
    assert partial_alignment(loading, m + b, np.zeros(30)) == pytest.approx(
        alignment(loading, m + b), abs=1e-12
    )


def test_partial_alignment_is_zero_when_nothing_is_left() -> None:
    """Oracle: analytic, on planted exact dependence. A feature that is the main effect up to
    shift and scale has no remainder, and neither has a loading that is the main effect. With
    two units every centred vector is one direction. Each case must give exactly 0: the
    cosine of two remainders of rounding size would be any number between 0 and 1."""
    rng = np.random.default_rng(6)
    main = rng.standard_normal(25)
    loading = _unit(25, rng)
    feature = rng.standard_normal(25)

    assert partial_alignment(loading, 3.0 - 2.0 * main, main) == 0.0
    assert partial_alignment(main - main.mean(), feature, main) == 0.0
    assert (
        partial_alignment(np.array([1.0, -1.0]), np.array([4.0, 9.0]), np.array([0.3, -0.3])) == 0.0
    )
    assert partial_alignment(loading, feature, main) > 0.0


def test_partial_alignment_with_missing_values_against_a_regression() -> None:
    """Oracle: a reference written out here. The feature is regressed on the main effect, by
    least squares with an intercept, over the units that have a value, and its remainder is 0
    elsewhere. The loading is regressed over every unit. The result is the absolute cosine of
    the two remainders."""
    rng = np.random.default_rng(7)
    main = rng.standard_normal(40)
    loading = _unit(40, rng) + 0.05 * main
    feature = main + rng.standard_normal(40)
    feature[[3, 11, 29]] = np.nan
    present = np.isfinite(feature)

    def remainder(values: np.ndarray, effect: np.ndarray) -> np.ndarray:
        design = np.column_stack([np.ones(len(effect)), effect])
        return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]

    feature_rest = np.zeros(40)
    feature_rest[present] = remainder(feature[present], main[present])
    loading_rest = remainder(loading, main)
    expected = abs(loading_rest @ feature_rest) / (
        np.linalg.norm(loading_rest) * np.linalg.norm(feature_rest)
    )

    assert partial_alignment(loading, feature, main) == pytest.approx(expected, abs=1e-12)


# --------------------------------------------------------------------------
# projected_sum_squares: the interaction along a feature, with no SVD
# --------------------------------------------------------------------------


@pytest.mark.parametrize("side", SIDES)
def test_projected_sum_squares_equals_a_loop_of_squared_projections(side: str) -> None:
    """Oracle: a reference written out as a loop. On the word side every learner's row of `h`
    is projected on the feature direction, and the squares are summed. On the learner side
    every word's column is. One feature value is missing."""
    rng = np.random.default_rng(8)
    h = double_centre(rng.standard_normal((5, 9))).h
    feature = rng.standard_normal(9 if side == "word" else 5)
    feature[1] = np.nan
    direction = centred_unit(feature)

    lines = h if side == "word" else h.T
    expected = 0.0
    for line in lines:
        expected += float(sum(x * f for x, f in zip(line, direction, strict=True))) ** 2

    assert expected > 0.0
    assert projected_sum_squares(h, feature, side) == pytest.approx(expected, rel=1e-12)


def test_projected_sum_squares_of_a_rank_one_matrix() -> None:
    """Oracle: analytic. `h = d * u v^T` holds sum of squares `d^2`, all of it along `v` on the word
    side and along `u` on the learner side, none along a direction at right angles, and
    `0.49 d^2` along a direction with a cosine of 0.7 to `v`."""
    rng = np.random.default_rng(9)
    u, v = _unit(6, rng), _unit(11, rng)
    h = 3.0 * np.outer(u, v)

    assert projected_sum_squares(h, v, "word") == pytest.approx(9.0, rel=1e-12)
    assert projected_sum_squares(h, u, "learner") == pytest.approx(9.0, rel=1e-12)
    assert projected_sum_squares(h, _beside(v, 0.0, rng), "word") == pytest.approx(0.0, abs=1e-12)
    assert projected_sum_squares(h, _beside(v, 0.7, rng), "word") == pytest.approx(4.41, rel=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_projected_sum_squares_over_a_full_set_of_directions_add_up_to_the_whole(side: str) -> None:
    """Oracle: invariant. Over a full set of centred directions at right angles the projected
    sums of squares add up to the sum of squares of the matrix. One direction too few, and they fall
    short."""
    rng = np.random.default_rng(10)
    h = double_centre(rng.standard_normal((7, 12))).h
    n_units = 12 if side == "word" else 7
    draw = rng.standard_normal((n_units, n_units - 1))
    directions = np.linalg.qr(draw - draw.mean(axis=0))[0]

    parts = [projected_sum_squares(h, direction, side) for direction in directions.T]

    assert sum(parts) == pytest.approx(sum_squares(h), rel=1e-12)
    assert sum(parts[:-1]) < sum_squares(h) * (1.0 - 1e-6)


def test_projected_sum_squares_refuses_an_unknown_side() -> None:
    """Oracle: a planted defect. The sides are `word` and `learner`, and nothing else."""
    h = double_centre(np.random.default_rng(11).standard_normal((4, 6))).h

    with pytest.raises(ValueError, match="unknown side"):
        projected_sum_squares(h, np.arange(6.0), "words")


# --------------------------------------------------------------------------
# The shuffle test: would the feature line up by chance?
# --------------------------------------------------------------------------


def _all(rank: int, n_features: int) -> np.ndarray:
    """Every feature exploratory on every component."""
    return np.ones((rank, n_features), dtype=bool)


def test_shuffle_p_with_few_units_is_a_count_over_every_ordering() -> None:
    """Reference oracle: `itertools.permutations`, written out here. Five units have 120
    orderings, so every one is tried and the p-value is a count over 120, with no random
    draw: two seeds give the same value. The statistic is the absolute correlation."""
    import itertools

    loading = np.array([0.6, -0.1, -0.7, 0.3, -0.1])
    features = np.array([[2.0, 0.0], [0.5, 1.0], [-1.0, 0.2], [1.0, -1.0], [0.0, 3.0]])
    assert abs(loading.sum()) < 1e-12

    def aligned(vector: np.ndarray) -> np.ndarray:
        return np.abs([np.corrcoef(vector, column)[0, 1] for column in features.T])

    observed = aligned(loading)
    dealt = np.array([aligned(loading[list(order)]) for order in itertools.permutations(range(5))])
    by_hand = (dealt >= observed - 1e-12).mean(axis=0)
    best_by_hand = (dealt.max(axis=1, keepdims=True) >= observed - 1e-12).mean(axis=0)

    shuffle_p, best_p = shuffle_test(
        loading[:, None], features, None, _all(1, 2), n_shuffles=50, seed=1
    )
    again = shuffle_test(loading[:, None], features, None, _all(1, 2), n_shuffles=999, seed=7)
    assert np.allclose(shuffle_p[0], by_hand, atol=1e-12)
    assert np.allclose(best_p[0], best_by_hand, atol=1e-12)
    assert np.array_equal(again[0], shuffle_p) and np.array_equal(again[1], best_p)
    assert np.allclose(shuffle_p * 120, np.round(shuffle_p * 120), atol=1e-9)
    assert (best_p >= shuffle_p - 1e-12).all(), "the best of all can only raise a p-value"


def test_four_configurations_cannot_name_an_option_below_one_in_twenty_four() -> None:
    """Analytic oracle: four units have 24 orderings, so no p-value under 1/24 exists.
    Planted: an option that is the axis itself, the strongest tie there can be. Only the true
    ordering aligns that well, so it reads exactly 1/24, about 0.042. However strong the
    tie, four configurations can never name an option at 0.01."""
    loading = np.array([[0.5], [-0.1], [-0.6], [0.2]])
    shuffle_p, best_p = shuffle_test(
        loading, loading.copy(), None, _all(1, 1), n_shuffles=9, seed=1
    )
    assert math.isclose(shuffle_p[0, 0], 1 / 24) and math.isclose(best_p[0, 0], 1 / 24)
    assert shuffle_p[0, 0] > 0.01


def test_families_are_shuffled_as_wholes_on_their_means() -> None:
    """Invariant, with a hand-built contrast. Twelve words in four families of three. The
    test with family labels must equal the test of the four family means with no labels,
    whatever order the words come in.

    Planted: the loading and the feature are each one value per family plus a small wiggle
    inside it, and the family values line up almost exactly. Four families have 24
    orderings, so the family test can say no better than 1/24. Here it says 2/24, because
    the mirrored ordering lines up as well with the sign turned. Shuffling the twelve words
    singly gives a value under 0.01 for the same data: it takes twelve words that are four
    families for twelve separate facts."""
    family = np.repeat(np.arange(4), 3)
    wiggle = np.tile([-0.01, 0.0, 0.01], 4)
    loading = (np.array([0.9, -0.2, -0.8, 0.1])[family] + wiggle)[:, None]
    feature = (np.array([3.0, 0.5, -2.0, 1.0])[family] - 2 * wiggle)[:, None]
    labels = [f"family {i}" for i in family]

    grouped = shuffle_test(loading, feature, labels, _all(1, 1), n_shuffles=2000, seed=3)
    means_l = np.array([loading[family == g].mean() for g in range(4)])[:, None]
    means_f = np.array([feature[family == g].mean() for g in range(4)])[:, None]
    of_means = shuffle_test(means_l, means_f, None, _all(1, 1), n_shuffles=2000, seed=3)
    assert np.allclose(grouped[0], of_means[0]) and np.allclose(grouped[1], of_means[1])
    assert math.isclose(grouped[0][0, 0], 2 / 24)

    order = np.random.default_rng(4).permutation(12)
    moved = shuffle_test(
        loading[order], feature[order], [labels[i] for i in order], _all(1, 1), n_shuffles=9, seed=3
    )
    assert np.allclose(moved[0], grouped[0])

    singly = shuffle_test(loading, feature, None, _all(1, 1), n_shuffles=2000, seed=3)
    assert singly[0][0, 0] < 0.01 < grouped[0][0, 0]


def test_the_pre_specified_row_stands_alone_and_a_feature_inside_families_is_not_tested() -> None:
    """By construction. Three features over 40 words in 10 families. The first is marked
    pre-specified: its `best_p` is NaN and it stays out of the best the others are set
    against, so the second's `best_p` equals what a test of that feature alone gives. The
    third takes the same four values inside every family, so its family means are all
    equal: a shuffle of families cannot see it, and both of its p-values are NaN. A missing
    value is left out of its family's mean."""
    rng = np.random.default_rng(8)
    family = list(np.repeat(np.arange(10), 4))
    loading = rng.standard_normal((40, 1))
    loading -= loading.mean()
    features = rng.standard_normal((40, 3))
    features[:, 2] = np.tile([1.0, 2.0, 3.0, 4.0], 10)
    features[5, 1] = np.nan
    marked = np.array([[False, True, True]])

    shuffle_p, best_p = shuffle_test(loading, features, family, marked, n_shuffles=500, seed=2)
    assert np.isnan(best_p[0, 0]) and np.isfinite(shuffle_p[0, 0])
    assert np.isnan(shuffle_p[0, 2]) and np.isnan(best_p[0, 2])
    alone = shuffle_test(loading, features[:, 1:2], family, _all(1, 1), n_shuffles=500, seed=2)
    assert math.isclose(best_p[0, 1], alone[1][0, 0])
    assert math.isclose(best_p[0, 1], shuffle_p[0, 1])

    with pytest.raises(ValueError, match="one row per unit"):
        shuffle_test(loading, features[:3], family, marked, n_shuffles=50, seed=2)
    with pytest.raises(ValueError, match="group labels"):
        shuffle_test(loading, features, family[:5], marked, n_shuffles=50, seed=2)
    with pytest.raises(ValueError, match="`exploratory` must have shape"):
        shuffle_test(loading, features, family, marked[:, :2], n_shuffles=50, seed=2)


def _in_families(rng: np.random.Generator, family: np.ndarray, tie: float, k: int) -> np.ndarray:
    """`k` columns over the words: a family effect and a word effect, correlating at `tie`
    between two words of one family."""
    shared = rng.standard_normal((family.max() + 1, k))[family]
    return math.sqrt(tie) * shared + math.sqrt(1.0 - tie) * rng.standard_normal((len(family), k))


@pytest.mark.slow
def test_shuffling_single_words_names_what_is_not_there_and_families_do_not() -> None:
    """Monte Carlo, 200 arrays a cell. 1,000 words in families of 10 whose members correlate
    at 0.5, in the axis and in each of 12 features. Nothing is related to the axis.

    Measured at 400 arrays: single words 78%, families 6%. With no family structure both
    gave 5%. Bounds: families under 0.16, which is the ceiling of 0.1 with the
    binomial's slack at 200 arrays; single words over 0.6; the control under 0.16 both ways."""
    n_arrays, words, n_features = 200, 1000, 12
    family = np.repeat(np.arange(words // 10), 10)
    marked = _all(1, n_features)
    rates = {}
    for tie in (0.5, 0.0):
        singly = together = 0
        for i in range(n_arrays):
            rng = np.random.default_rng([4242, int(tie * 10), i])
            axis = _in_families(rng, family, tie, 1)
            features = _in_families(rng, family, tie, n_features)
            alone = shuffle_test(axis, features, None, marked, n_shuffles=199, seed=i + 1)
            grouped = shuffle_test(axis, features, list(family), marked, n_shuffles=199, seed=i + 1)
            singly += alone[1].min() < 0.05
            together += grouped[1].min() < 0.05
        rates[tie] = (singly / n_arrays, together / n_arrays)
    print(f"named, single words | families: tied 0.5 {rates[0.5]}, untied {rates[0.0]}")
    assert rates[0.5][0] > 0.6
    assert rates[0.5][1] < 0.16
    assert max(rates[0.0]) < 0.16


@pytest.mark.slow
def test_the_best_of_all_pays_for_looking_at_every_feature() -> None:
    """Monte Carlo, 200 arrays a cell. 1,000 words, 12 features correlated 0.3 with one
    another. Measured at 400 arrays: with nothing related, the best feature passed its own
    `shuffle_p` in 42% of arrays and `best_p` in 6%. A feature tied to the axis at 0.15 was
    the best one and passed `best_p` in 97%.

    Bounds: over 0.25 for the unguarded look, under 0.16 for `best_p`, and the planted
    feature named in over 0.85 of arrays."""
    n_arrays, words, n_features = 200, 1000, 12
    mix = np.linalg.cholesky(np.full((n_features, n_features), 0.3) + 0.7 * np.eye(n_features))
    found = {}
    for tie in (0.0, 0.15):
        own = best = planted = 0
        for i in range(n_arrays):
            rng = np.random.default_rng([4243, int(tie * 100), i])
            features = rng.standard_normal((words, n_features)) @ mix.T
            pull = (features[:, 3] - features[:, 3].mean()) / features[:, 3].std()
            axis = tie * pull + math.sqrt(1.0 - tie**2) * rng.standard_normal(words)
            axis -= axis.mean()
            shuffle_p, best_p = shuffle_test(
                axis[:, None], features, None, _all(1, n_features), n_shuffles=199, seed=i + 1
            )
            leader = int(np.argmax([alignment(axis, column) for column in features.T]))
            own += shuffle_p[0, leader] < 0.05
            best += best_p[0, leader] < 0.05
            planted += bool(best_p[0, leader] < 0.05 and leader == 3)
        found[tie] = (own / n_arrays, best / n_arrays, planted / n_arrays)
    print(f"own p | best of all | the planted one: nothing {found[0.0]}, planted {found[0.15]}")
    assert found[0.0][0] > 0.25
    assert found[0.0][1] < 0.16
    assert found[0.15][2] > 0.85


@pytest.mark.slow
def test_the_learner_side_is_bounded_by_the_number_of_configurations() -> None:
    """Monte Carlo, 300 arrays a cell, 4 options, loadings drawn directly.

    Measured (400 arrays, 2,000 for the false names): with nothing related, some option
    correlated 0.30 or more with the axis in 88% of arrays of 10 configurations, and
    `best_p` named one in 5%. An option correlated 0.8 with the axis was found in 38% of
    arrays of 6 configurations and 81% of 10.

    Bounds: the fixed bar over 0.7, `best_p` under 0.11, and the two detection rates inside
    0.25 to 0.52 and 0.70 to 0.90. Six configurations are few enough that every ordering is
    tried. Ten are not."""
    n_arrays = 300
    seen = {}
    for n_configs, tie in ((10, 0.0), (10, 0.8), (6, 0.8)):
        bar = named = right = 0
        for i in range(n_arrays):
            rng = np.random.default_rng([4244, n_configs, int(tie * 10), i])
            options = rng.standard_normal((n_configs, 4))
            pull = (options[:, 0] - options[:, 0].mean()) / options[:, 0].std()
            axis = tie * pull + math.sqrt(1.0 - tie**2) * rng.standard_normal(n_configs)
            axis = (axis - axis.mean())[:, None]
            _, best_p = shuffle_test(axis, options, None, _all(1, 4), n_shuffles=999, seed=i + 1)
            bar += max(alignment(axis[:, 0], column) for column in options.T) >= 0.30
            named += best_p.min() < 0.05
            right += bool(best_p.min() < 0.05 and best_p.argmin() == 0)
        seen[(n_configs, tie)] = (bar / n_arrays, named / n_arrays, right / n_arrays)
    print(f"0.30 bar | best of all | the right option: {seen}")
    assert seen[(10, 0.0)][0] > 0.7
    assert seen[(10, 0.0)][1] < 0.11
    assert 0.70 < seen[(10, 0.8)][2] < 0.90
    assert 0.25 < seen[(6, 0.8)][2] < 0.52


# --------------------------------------------------------------------------
# name_side against references written out here
# --------------------------------------------------------------------------


def _small_case(seed: int = 12) -> tuple[AcquisitionArray, dict[str, object]]:
    """A 6 by 15 array with two planted components, and three features for each side."""
    rng = np.random.default_rng(seed)
    h = rank_one(6, 15, 8.0, rng) + rank_one(6, 15, 5.0, rng)
    array = _array(simulate(6, 15, 6, rng=rng, h=h, run_sd=0.5).values)
    gappy = rng.standard_normal(15)
    gappy[[2, 9]] = np.nan
    features = {
        "word": _frame(array.words, a=rng.standard_normal(15), b=gappy, c=rng.integers(1, 9, 15)),
        "learner": _frame(array.configs, p=rng.standard_normal(6), q=np.arange(6.0) ** 2),
    }
    return array, features


@pytest.mark.parametrize("side", SIDES)
def test_statistics_and_p_values_match_a_loop_over_the_same_nulls(side: str) -> None:
    """Oracle: a reference written out as loops over the public pieces. The nulls are
    `variance.split_nulls(values, n_splits, seed)`, the draws Stages 4 and 5a use. For each
    null its own SVD gives the same-rank loading, and the p-value is one plus the count of
    nulls at least as large, over one plus their number. The run-level shift is on, so the
    nulls carry it too. A second seed draws other nulls and must move some p-value."""
    array, features = _small_case()
    frame = features[side]
    n_splits, seed, rank = 40, 5, 2

    rows = name_side(
        array, frame, side, rank=rank, n_splits=n_splits, n_bootstrap=10, seed=seed
    ).set_index(["component", "feature"])

    parts = double_centre(cell_means(array.values))
    u, _, v = svd(parts.h)
    loading, main = (v, parts.beta) if side == "word" else (u, parts.alpha)
    nulls = split_nulls(array.values, n_splits, seed)
    null_parts = [svd(null) for null in nulls]
    assert len(rows) == rank * frame.shape[1]
    for k in range(rank):
        for feature in frame.columns:
            column = frame[feature].to_numpy(dtype=np.float64)
            row = rows.loc[(k + 1, feature)]
            observed = alignment(loading[:, k], column)
            null_loadings = [(nv if side == "word" else nu)[:, k] for nu, _, nv in null_parts]
            as_good = sum(alignment(null, column) >= observed for null in null_loadings)
            along = projected_sum_squares(parts.h, column, side)
            as_much = sum(projected_sum_squares(null, column, side) >= along for null in nulls)

            assert row["alignment"] == pytest.approx(observed, abs=1e-12)
            assert row["alignment_p"] == pytest.approx((1 + as_good) / (1 + n_splits), abs=1e-12)
            assert row["alignment_beyond_main"] == pytest.approx(
                partial_alignment(loading[:, k], column, main), abs=1e-12
            )
            assert row["projected_sum_squares"] == pytest.approx(along, rel=1e-12)
            assert row["projected_sum_squares_p"] == pytest.approx(
                (1 + as_much) / (1 + n_splits), abs=1e-12
            )

    other = name_side(
        array, frame, side, rank=rank, n_splits=n_splits, n_bootstrap=10, seed=seed + 1
    ).set_index(["component", "feature"])
    moved = (other["alignment_p"] != rows["alignment_p"]) | (
        other["projected_sum_squares_p"] != rows["projected_sum_squares_p"]
    )
    assert moved.any()
    np.testing.assert_allclose(other["alignment"], rows["alignment"], rtol=0, atol=1e-12)


@pytest.mark.parametrize("side", SIDES)
def test_coefficients_match_a_regression_written_out(side: str) -> None:
    """Oracle: a reference regression written out here. Each feature is filled at its mean
    and standardised, the loading is multiplied by `sqrt(n)`, and least squares with an
    intercept gives the coefficients. The intercept is zero because both sides are centred.
    The interval is the 2.5th and 97.5th percentile of the same regression over the draws of
    `structure.bootstrap_loadings`."""
    array, features = _small_case(13)
    frame = features[side].iloc[:, :2]
    n_bootstrap, seed, rank = 30, 3, 2

    rows = name_side(
        array, frame, side, rank=rank, n_splits=10, n_bootstrap=n_bootstrap, seed=seed
    ).set_index(["component", "feature"])

    table = frame.to_numpy(dtype=np.float64)
    n_units = len(table)
    filled = np.where(np.isfinite(table), table, np.nanmean(table, axis=0))
    # Population standard deviation, ddof=0: unit mean square, to match `loading * sqrt(n)`.
    standardised = (filled - filled.mean(axis=0)) / filled.std(axis=0, ddof=0)
    design = np.column_stack([np.ones(n_units), standardised])

    def fit(vector: np.ndarray) -> np.ndarray:
        return np.linalg.lstsq(design, vector * math.sqrt(n_units), rcond=None)[0]

    u, _, v = svd(double_centre(cell_means(array.values)).h)
    index = 1 if side == "word" else 0
    boot = bootstrap_loadings(array.values, rank, n_bootstrap, seed)[index]
    for k in range(rank):
        solution = fit((v if side == "word" else u)[:, k])
        draws = np.array([fit(draw[:, k])[1:] for draw in boot])
        low, high = np.percentile(draws, [2.5, 97.5], axis=0)

        assert solution[0] == pytest.approx(0.0, abs=1e-12)
        for j, feature in enumerate(frame.columns):
            row = rows.loc[(k + 1, feature)]
            assert row["coefficient"] == pytest.approx(solution[1 + j], abs=1e-10)
            assert row["coefficient_lo"] == pytest.approx(low[j], abs=1e-10)
            assert row["coefficient_hi"] == pytest.approx(high[j], abs=1e-10)
            assert row["coefficient_lo"] < row["coefficient_hi"]
    assert rows["coefficient"].abs().max() > 0.05


def test_one_feature_alone_has_its_signed_alignment_as_coefficient() -> None:
    """Oracle: invariant. With one standardised feature and a standardised loading, the
    regression coefficient is their correlation. So its size is the `alignment` column and
    its sign is the sign of the loading's product with the feature."""
    array, features = _planted_name(3.0, 20)
    frame = features[["planted"]]

    row = _word_side(array, frame).loc["planted"]

    loading = svd(double_centre(cell_means(array.values)).h)[2][:, 0]
    signed = float(loading @ centred_unit(frame["planted"].to_numpy()))
    assert abs(signed) > 0.4
    assert row["coefficient"] == pytest.approx(signed, abs=1e-12)
    assert abs(row["coefficient"]) == pytest.approx(row["alignment"], abs=1e-12)


def test_a_feature_split_between_two_components_is_whole_in_their_plane() -> None:
    """Oracle: Pythagoras, on a planted mixture. Two components are planted at `8 d*` and
    `5 d*`, and the feature is the sum of their two word axes, so it lies in the retained
    plane and halfway between the axes. Each row then shows about `0.71` of it and neither
    names it. The root of the sum of the two squared alignments is the feature's cosine with
    the plane, near 1, and turning the two axes within the plane by any angle leaves it as it
    was. Some turn puts nearly all of the feature on one axis, which is what rotating before
    interpreting is for."""
    rng = np.random.default_rng(25)
    draw = rng.standard_normal((W, 2))
    word_axes = np.linalg.qr(draw - draw.mean(axis=0))[0]
    draw = rng.standard_normal((L, 2))
    learner_axes = np.linalg.qr(draw - draw.mean(axis=0))[0]
    sizes = np.array([8.0, 5.0]) * detection_threshold(1.0, S, L, W)
    array = _array(simulate(L, W, S, rng=rng, h=(learner_axes * sizes) @ word_axes.T).values)
    feature = word_axes.sum(axis=1)

    rows = name_side(
        array,
        _frame(array.words, between=feature),
        "word",
        rank=2,
        n_splits=20,
        n_bootstrap=10,
        seed=1,
    )

    split = rows["alignment"].to_numpy()
    whole = math.sqrt(float(np.sum(split**2)))
    assert split.max() < 0.85
    assert whole > 0.9
    v = svd(double_centre(cell_means(array.values)).h)[2][:, :2]
    on_first_axis = []
    for angle in np.linspace(0.0, math.pi, 37):
        turn = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
        turned = [alignment(axis, feature) for axis in (v @ turn).T]
        assert math.hypot(*turned) == pytest.approx(whole, abs=1e-12)
        on_first_axis.append(turned[0])
    assert max(on_first_axis) > whole - 0.01


def test_a_small_side_has_alignments_and_no_coefficients() -> None:
    """Oracle: the contract's boundary, exercised just outside and just inside. Three
    features need `3 + 2 = 5` units. With 4 learners the three coefficient fields are null
    and the alignment fields are not. With 5 learners the same call fits them."""
    fitted = {}
    for n_learners in (4, 5):
        rng = np.random.default_rng(21)
        values = simulate(n_learners, 30, 6, rng=rng, h=rank_one(n_learners, 30, 9.0, rng)).values
        array = _array(values)
        features = _frame(
            array.configs, **{name: rng.standard_normal(n_learners) for name in "abc"}
        )

        rows = name_side(array, features, "learner", rank=1, n_splits=30, n_bootstrap=10, seed=1)

        schemas.validate(rows, "naming")
        assert len(rows) == 3
        tested = ["alignment", "alignment_p", "alignment_beyond_main", "projected_sum_squares_p"]
        assert np.isfinite(rows[tested].to_numpy()).all()
        fitted[n_learners] = rows[["coefficient", "coefficient_lo", "coefficient_hi"]]

    assert fitted[4].isna().all().all()
    assert fitted[5].notna().all().all()


def test_features_that_cannot_be_told_apart_have_no_coefficients() -> None:
    """Oracle: a planted exact dependence. The third feature is the sum of the first two, so
    no regression can share the loading out among them, and a least-squares routine would
    still return numbers. The coefficient fields are null and each alignment still stands.
    Break the dependence in one word and the coefficients come back."""
    array, features = _planted_name(3.0, 22)
    tied = features.assign(both=features["planted"] + features["unrelated"])

    rows = _word_side(array, tied)

    assert rows[["coefficient", "coefficient_lo", "coefficient_hi"]].isna().all().all()
    assert np.isfinite(rows["alignment"].to_numpy()).all()
    assert rows.loc["planted", "alignment_p"] < 0.05

    loosened = tied.copy()
    loosened.iloc[0, 2] += 1.0
    assert _word_side(array, loosened)["coefficient"].notna().all()


def test_feature_rows_are_matched_by_label_not_by_position() -> None:
    """Oracle: invariant, with a planted failure beside it. Shuffling the rows of the feature
    frame changes nothing, because rows are matched to the array's words by label. Shuffling
    the values under the labels destroys the planted name. A word with no row is refused by
    name."""
    import pandas as pd

    array, features = _planted_name(3.0, 23)
    order = np.random.default_rng(0).permutation(W)

    straight = _word_side(array, features)
    shuffled_rows = _word_side(array, features.iloc[order])
    shuffled_values = _word_side(array, features.set_axis(features.index[order]))

    pd.testing.assert_frame_equal(shuffled_rows, straight)
    assert straight.loc["planted", "alignment"] > 0.45
    assert shuffled_values.loc["planted", "alignment"] < 0.25

    with pytest.raises(LexlearnError, match=r"no row for 2 of the array's 200 words: w000, w007"):
        _word_side(array, features.drop(index=["w000", "w007"]))
    with pytest.raises(LexlearnError, match="configuration"):
        name_side(array, features, "learner", rank=1, n_splits=10, n_bootstrap=10, seed=1)


def test_two_learners_give_finite_rows_and_no_false_precision() -> None:
    """Oracle: analytic. With two learners every centred vector is `(1, -1) / sqrt(2)` up to
    sign. So the learner loading aligns with any learner feature at exactly 1, every null
    does as well and the p-value is exactly 1, nothing is left beyond `alpha`, and no
    regression can be fitted. This is the shape of `configs/smoke.yaml`. Rounding in the last
    bit of a float would otherwise decide the p-value."""
    rng = np.random.default_rng(24)
    array = _array(simulate(2, 48, 4, rng=rng, h=rank_one(2, 48, 6.0, rng)).values)
    features = _frame(array.configs, decoder_layers=[1.0, 2.0])

    for seed in range(1, 6):
        rows = name_side(array, features, "learner", rank=1, n_splits=50, n_bootstrap=20, seed=seed)

        schemas.validate(rows, "naming")
        row = rows.iloc[0]
        assert row["alignment"] == pytest.approx(1.0, abs=1e-12)
        assert row["alignment_p"] == 1.0
        assert row["alignment_beyond_main"] == 0.0
        assert math.isnan(row["coefficient"])
        assert 0.0 < row["projected_sum_squares_p"] <= 1.0


def test_only_component_one_of_a_pre_specified_feature_is_confirmatory() -> None:
    """Oracle: the outline (5b), which pre-specifies one alignment test per feature: the
    feature against the first component. Three features at rank 3 give nine rows. With `b`
    pre-specified, exactly one row is marked: `b` on component 1. Its rows on components 2
    and 3 are exploratory, as is every row of `a` and `c`. With nothing pre-specified, no
    row is marked.

    A flag on every retained component would turn the one test into as many tests as the
    retention rule happened to keep."""
    array, features = _small_case()
    common = {"rank": 3, "n_splits": 10, "n_bootstrap": 10, "seed": 1}

    rows = name_side(array, features["word"], "word", confirmatory=("b",), **common)

    assert len(rows) == 9
    marked = rows.loc[rows["confirmatory"], ["component", "feature"]].to_numpy().tolist()
    assert marked == [[1, "b"]]
    assert rows.loc[rows["feature"] == "b", "component"].tolist() == [1, 2, 3]
    unmarked = name_side(array, features["word"], "word", **common)
    assert not unmarked["confirmatory"].any()


def test_name_side_refusals_and_the_empty_rank() -> None:
    """Oracle: planted defects, and the contract for rank zero. An unknown side, a rank past
    the number of components, a confirmatory name that is not a feature, a repeated column
    and a constant feature are each refused. Rank zero gives a valid frame with no rows."""
    array, features = _small_case()
    words = features["word"]
    common = {"n_splits": 10, "n_bootstrap": 10, "seed": 1}

    with pytest.raises(ValueError, match="unknown side"):
        name_side(array, words, "words", rank=1, **common)
    with pytest.raises(ValueError, match="rank must lie between 1 and 5"):
        name_side(array, words, "word", rank=6, **common)
    with pytest.raises(ValueError, match="confirmatory features"):
        name_side(array, words, "word", rank=1, confirmatory=("opc",), **common)
    with pytest.raises(ValueError, match="repeat a column"):
        name_side(array, words.rename(columns={"b": "a"}), "word", rank=1, **common)
    with pytest.raises(ValueError, match="same for every unit"):
        name_side(array, words.assign(flat=2.0), "word", rank=1, **common)

    empty = name_side(array, words, "word", rank=0, **common)
    schemas.validate(empty, "naming")
    assert len(empty) == 0
    assert tuple(empty.columns) == schemas.column_names("naming")


# --------------------------------------------------------------------------
# A planted name is found, and an unrelated feature is not
# --------------------------------------------------------------------------


def test_a_planted_name_is_found_and_an_unrelated_feature_is_not() -> None:
    """Oracle: a planted signal, counted over six arrays. `H = d * u v^T` at `3 d*`, with the
    planted feature at a cosine of 0.7 to `v` and an unrelated normal feature beside it.

    The planted feature must pass both tests at 0.05 in every array, and align near
    `0.7 * 0.85 = 0.60`, the product with the loading's own expected cosine.

    The unrelated feature is counted as named when both tests pass, and separately on
    `alignment_p` alone. At the ceiling of 0.1 a count of three or more in six
    has probability 0.016, so at most two are allowed. The projected sum of squares alone is not
    counted here: it passes unrelated features at this strength, which the slow test below
    measures.
    """
    planted_found, unrelated_aligned, unrelated_named, alignments = 0, 0, 0, []
    for seed in range(30, 36):
        array, features = _planted_name(3.0, seed)

        rows = _word_side(array, features)

        planted, unrelated = rows.loc["planted"], rows.loc["unrelated"]
        planted_found += planted["alignment_p"] < 0.05 and planted["projected_sum_squares_p"] < 0.05
        unrelated_aligned += unrelated["alignment_p"] < 0.05
        unrelated_named += (
            unrelated["alignment_p"] < 0.05 and unrelated["projected_sum_squares_p"] < 0.05
        )
        alignments.append(planted["alignment"])
        assert planted["alignment"] > 3.0 * unrelated["alignment"]

    print(f"planted found {planted_found}/6, alignments {np.round(alignments, 3).tolist()}")
    print(
        f"unrelated: alignment_p under 0.05 in {unrelated_aligned}/6, both in {unrelated_named}/6"
    )
    assert planted_found == 6
    assert 0.5 < float(np.median(alignments)) < 0.7
    assert unrelated_aligned <= 2
    assert unrelated_named <= 2


@pytest.mark.slow
def test_false_name_rate_of_an_unrelated_feature() -> None:
    """Oracle: planted signals, counted over 100 arrays at `3 d*`. The ceiling on the
    false-name rate of an unrelated feature is 0.1 (`CEILING`).

    The rate is asserted on `alignment_p`, and on both tests passing together. Measured over
    400 arrays these were 0.040 and 0.035. The planted feature, at a cosine of 0.7 to the
    axis, must be found by both tests in at least 95 arrays (measured: all of them).
    """
    aligned, named, found = 0, 0, 0
    for seed in range(1000, 1100):
        rows = _planted_word_side(3.0, seed, n_bootstrap=2, n_shuffles=1)
        planted, unrelated = rows.loc["planted"], rows.loc["unrelated"]
        aligned += unrelated["alignment_p"] < 0.05
        named += unrelated["alignment_p"] < 0.05 and unrelated["projected_sum_squares_p"] < 0.05
        found += planted["alignment_p"] < 0.05 and planted["projected_sum_squares_p"] < 0.05

    print(f"unrelated feature, 100 arrays at 3 d*: alignment_p under 0.05 in {aligned}")
    print(f"unrelated feature: both tests under 0.05 in {named}")
    print(f"planted feature: both tests under 0.05 in {found}")
    assert aligned <= 100 * CEILING
    assert named <= 100 * CEILING
    assert found >= 95


@pytest.mark.slow
def test_projected_sum_squares_alone_passes_unrelated_features_once_h_is_strong() -> None:
    """Oracle: planted signals, 100 arrays at each of three strengths. This records a
    property of the outline's second test, not a defect of the code.

    The projected sum of squares asks whether any interaction lies along the feature. A component of
    size `d` puts `d^2 * cos^2` along a direction at cosine `cos`, and an unrelated direction
    over 200 words has `cos^2` near `1 / 199`, not 0. So the rate at which an unrelated
    feature passes must rise with `d`, while the rate for `alignment_p`, which sets one
    direction against another, must not.

    Measured over 400 arrays: projected sum of squares 0.07 with no interaction, 0.16 at `3 d*` and
    0.39 at `6 d*`. `alignment_p` 0.07, 0.04 and 0.04. The bounds leave room around those.
    """
    rates = {}
    for ratio in (0.0, 3.0, 6.0):
        along, aligned = 0, 0
        for seed in range(1000, 1100):
            rows = _planted_word_side(ratio, seed, n_bootstrap=2, n_shuffles=1)
            unrelated = rows.loc["unrelated"]
            along += unrelated["projected_sum_squares_p"] < 0.05
            aligned += unrelated["alignment_p"] < 0.05
        rates[ratio] = (along / 100, aligned / 100)
        print(
            f"{ratio} d*: projected_sum_squares_p under 0.05 in {along}, alignment_p in {aligned}"
        )

    assert rates[0.0][0] <= 0.15
    assert rates[6.0][0] >= 0.25
    assert rates[6.0][0] >= rates[3.0][0] >= rates[0.0][0]
    assert rates[6.0][0] - rates[0.0][0] >= 0.15
    assert max(rate for _, rate in rates.values()) <= 0.12


@pytest.mark.slow
def test_projected_sum_squares_passes_unrelated_learner_options_sooner() -> None:
    """Oracle: planted signals on the learner side, 100 arrays at `3 d*`. The same property
    as the test above, on the short side of the array, where it is worse.

    An unrelated direction over 20 learners has `cos^2` near `1 / 19` with the learner axis,
    ten times the word side's `1 / 199`, so the component leaks ten times the sum of squares into
    it. The projected sum of squares must pass an unrelated option far more often than the 0.05 it
    is read at, and `alignment_p` must not. A planted option, at a cosine of 0.7 to the learner
    axis, must be found by both tests.

    Measured over 400 arrays: projected sum of squares 0.37, `alignment_p` 0.04, planted found 1.00.
    """
    along, aligned, found = 0, 0, 0
    for seed in range(5000, 5100):
        rng = np.random.default_rng(seed)
        planted = _unit(L, rng)
        axis = _beside(planted, 0.7, rng)
        h = 3.0 * detection_threshold(1.0, S, L, W) * np.outer(axis, _unit(W, rng))
        unrelated = rng.standard_normal(L)
        array = _array(simulate(L, W, S, rng=rng, h=h).values)
        rows = name_side(
            array,
            _frame(array.configs, planted=planted, unrelated=unrelated),
            "learner",
            rank=1,
            n_splits=N_SPLITS,
            n_bootstrap=10,
            seed=1,
        ).set_index("feature")
        along += rows.loc["unrelated", "projected_sum_squares_p"] < 0.05
        aligned += rows.loc["unrelated", "alignment_p"] < 0.05
        found += (
            rows.loc["planted", "alignment_p"] < 0.05
            and rows.loc["planted", "projected_sum_squares_p"] < 0.05
        )

    print(f"unrelated learner option, 100 arrays at 3 d*: projected_sum_squares_p in {along}")
    print(f"alignment_p in {aligned}. Planted option found by both tests in {found}")
    assert along >= 20
    assert aligned <= 100 * CEILING
    assert found >= 95


@pytest.mark.slow
def test_the_seed_split_null_holds_where_an_independent_noise_test_does_not() -> None:
    """Oracle: a planted noise structure and no interaction, with a reference test written
    out here. Words form clusters of 10 whose noise correlates at 0.6 within a run, as
    neighbouring words plausibly do, and the feature is constant within a cluster, as a
    neighbourhood measure roughly is.

    The reference assumes independent noise: `S * |H-hat f|^2 / ms_error` is then chi-square
    on `L - 1` degrees of freedom. Clustered noise puts more than its share of variance along
    any feature that follows the clusters, so the reference passes the feature in nearly
    every array. The seed-split nulls carry the same clusters, so `projected_sum_squares_p` and
    `alignment_p` must stay near their nominal rate. Measured over 100 arrays: 100, 8 and 5.
    """
    from scipy import stats

    cluster = np.arange(W) // 10
    by_reference, by_sum_squares, by_alignment = 0, 0, 0
    for seed in range(3000, 3100):
        rng = np.random.default_rng(seed)
        values = simulate(L, W, S, rng=rng, cluster_size=10, cluster_rho=0.6).values
        array = _array(values)
        follows = _frame(array.words, follows=rng.standard_normal(20)[cluster])
        row = _word_side(array, follows, n_bootstrap=2, n_shuffles=1).loc["follows"]
        statistic = S * row["projected_sum_squares"] / mean_squares(values)["ms_error"]
        by_reference += stats.chi2.sf(statistic, L - 1) < 0.05
        by_sum_squares += row["projected_sum_squares_p"] < 0.05
        by_alignment += row["alignment_p"] < 0.05

    print(f"feature that follows the noise clusters, no H, 100 arrays: chi-square {by_reference}")
    print(f"seed-split projected_sum_squares_p {by_sum_squares}, alignment_p {by_alignment}")
    assert by_reference >= 80
    assert by_sum_squares <= 15
    assert by_alignment <= 15


def _cluster_means(values: np.ndarray, cluster: np.ndarray) -> np.ndarray:
    """Each unit's value replaced by the mean of its cluster."""
    return (np.bincount(cluster, weights=values) / np.bincount(cluster))[cluster]


@pytest.mark.slow
def test_alignment_p_follows_the_shape_of_the_noise_once_a_component_is_real() -> None:
    """Oracle: planted signals in planted noise, counted over 100 arrays per cell. This
    records a limit of the outline's first test, not a defect of the code, and pins it so
    that it cannot go unnoticed.

    `alignment_p` sets the feature's cosine with a retained loading, which is a signal
    direction, against its cosine with the same-rank loading of each seed-split null, which
    is a noise direction. The two share a distribution only when the noise is equally strong
    in every direction. When it is not, a null loading lies where the noise is strong, and
    the p-value follows where the feature lies in the noise, not whether it names the axis.

    One real component on axes unrelated to the features, 20 by 200, 12 seeds.

    Word side. Clusters of 10 words whose noise correlates at 0.6 within a run, so the noise
    is strong among cluster means and weak within clusters. Three features:

    * `within`, unrelated to the axis: a contrast among the words of each cluster, so it
      varies where the noise is weak. At `3 d*` it must pass at 0.05 in at least 20 arrays:
      at the ceiling of 0.1, 20 or more in 100 has probability 0.002. At `6 d*`
      it must pass BOTH tests in at least 25 (probability 0.00001), since the projected
      sum of squares passes most features once `H` is strong. Requiring both does not protect.
    * `between`, unrelated to the axis: constant within clusters, so it varies where the
      noise is strong. At most 3 arrays.
    * `tied`, truly tied to the axis: constant within clusters, at a cosine of 0.7 with the
      cluster-constant part of the axis and 0.2 with the whole of it. Found in at most 15
      arrays at `3 d*` and at most 5 at `6 d*`: a stronger component does not help.

    Control, independent noise at `3 d*`, the same three features: `within` passes in at
    most 10, the ceiling, and `tied` is found in at least 60. The clusters moved both.

    The limit is on modest ties. When the axis itself is constant within clusters and the
    feature sits at a cosine of 0.7 to it, it must still be found in at least 50 of 60
    arrays at `3 d*` (measured over 200: 98%).

    Learner side, `3 d*`. Ten learners at noise sd 1.4 and ten at 0.7. An unrelated option
    that varies among the quiet learners only must pass in at least 40 arrays, the plain
    indicator of the noisy learners in at least 15, and one that varies among the noisy
    learners only in at most 8.

    Measured over 300 arrays per cell: `within` 35% at `3 d*` and 42% at `6 d*` (both tests
    24% and 41%), `between` 0%, `tied` 4% and 1% against 81% and 97% under independent noise.
    Learner side: 69% and 78% among the quiet, 37% and 40% for the indicator, 1% and 0%
    among the noisy. The `naming` module docstring quotes these."""
    cluster = np.arange(W) // 10
    clusters = {"cluster_size": 10, "cluster_rho": 0.6}
    counts: dict[str, dict[str, int]] = {}
    for label, noise, ratio in (
        ("clustered, 3 d*", clusters, 3.0),
        ("clustered, 6 d*", clusters, 6.0),
        ("independent, 3 d*", {}, 3.0),
    ):
        tally = dict.fromkeys(("within", "within_both", "between", "tied"), 0)
        tie = []
        for seed in range(6000, 6100):
            rng = np.random.default_rng(seed)
            axis = _unit(W, rng)
            part = _cluster_means(axis, cluster)
            part /= np.linalg.norm(part)
            other = _cluster_means(rng.standard_normal(W), cluster)
            other -= other.mean()
            other -= (other @ part) * part
            tied = 0.7 * part + math.sqrt(0.51) * other / np.linalg.norm(other)
            tie.append(abs(tied @ axis))
            draw = rng.standard_normal(W)
            features = {
                "within": draw - _cluster_means(draw, cluster),
                "between": _cluster_means(rng.standard_normal(W), cluster),
                "tied": tied,
            }
            h = ratio * detection_threshold(1.0, S, L, W) * np.outer(_unit(L, rng), axis)
            array = _array(simulate(L, W, S, rng=rng, h=h, **noise).values)
            rows = _word_side(array, _frame(array.words, **features), n_bootstrap=2, n_shuffles=1)
            passed = rows["alignment_p"] < 0.05
            sum_squares_passed = rows.loc["within", "projected_sum_squares_p"] < 0.05
            tally["within"] += passed["within"]
            tally["within_both"] += passed["within"] and sum_squares_passed
            tally["between"] += passed["between"]
            tally["tied"] += passed["tied"]
        counts[label] = tally
        print(f"word side, {label}, 100 arrays, alignment_p under 0.05: {tally}")
        print(f"  cosine of the tied feature with the whole axis, median {np.median(tie):.2f}")

    strong_tie_found = 0
    for seed in range(6200, 6260):
        rng = np.random.default_rng(seed)
        axis = _cluster_means(rng.standard_normal(W), cluster)
        axis -= axis.mean()
        axis /= np.linalg.norm(axis)
        other = _cluster_means(rng.standard_normal(W), cluster)
        other -= other.mean()
        other -= (other @ axis) * axis
        tied = 0.7 * axis + math.sqrt(0.51) * other / np.linalg.norm(other)
        h = 3.0 * detection_threshold(1.0, S, L, W) * np.outer(_unit(L, rng), axis)
        array = _array(simulate(L, W, S, rng=rng, h=h, **clusters).values)
        rows = _word_side(array, _frame(array.words, tied=tied), n_bootstrap=2, n_shuffles=1)
        strong_tie_found += rows.loc["tied", "alignment_p"] < 0.05
    print(f"word side, clustered, 3 d*, axis constant within clusters: {strong_tie_found}/60")

    quiet, noisy = np.arange(L) >= 10, np.arange(L) < 10
    sd = np.where(noisy, 1.4, 0.7)
    size = 3.0 * detection_threshold(math.sqrt(float(np.mean(sd**2))), S, L, W)
    on_learners = dict.fromkeys(("among_quiet", "among_noisy", "noisy_indicator"), 0)
    for seed in range(6100, 6200):
        rng = np.random.default_rng(seed)
        draw = rng.standard_normal(L)
        options = {
            "among_quiet": np.where(quiet, draw - draw[quiet].mean(), 0.0),
            "among_noisy": np.where(noisy, draw - draw[noisy].mean(), 0.0),
            "noisy_indicator": noisy.astype(np.float64),
        }
        h = size * np.outer(_unit(L, rng), _unit(W, rng))
        array = _array(h[:, :, None] + sd[:, None, None] * rng.standard_normal((L, W, S)))
        rows = name_side(
            array,
            _frame(array.configs, **options),
            "learner",
            rank=1,
            n_splits=N_SPLITS,
            n_bootstrap=2,
            seed=1,
        ).set_index("feature")
        for option in on_learners:
            on_learners[option] += rows.loc[option, "alignment_p"] < 0.05
    print(f"learner side, noise sd 1.4 and 0.7, 100 arrays at 3 d*: {on_learners}")

    assert counts["clustered, 3 d*"]["within"] >= 20
    assert counts["clustered, 6 d*"]["within_both"] >= 25
    assert max(counts[label]["between"] for label in counts if "clustered" in label) <= 3
    assert counts["clustered, 3 d*"]["tied"] <= 15
    assert counts["clustered, 6 d*"]["tied"] <= 5
    assert counts["independent, 3 d*"]["within"] <= 100 * CEILING
    assert counts["independent, 3 d*"]["tied"] >= 60
    assert strong_tie_found >= 50
    assert on_learners["among_quiet"] >= 40
    assert on_learners["noisy_indicator"] >= 15
    assert on_learners["among_noisy"] <= 8


# --------------------------------------------------------------------------
# Not difficulty in disguise
# --------------------------------------------------------------------------


def test_alignment_beyond_main_separates_a_name_from_difficulty_in_disguise() -> None:
    """Oracle: three planted cases, and what each must show.

    1. An additive array with a planted name, and beside it a feature that follows `beta`
       (correlation above 0.7) and not `v`. Difficulty is not in `H`, so that feature gets no
       credit: its alignment stays at chance. Chance over 200 words has a standard deviation
       of `1 / sqrt(199) = 0.07`, and 0.25 is 3.5 of them.
    2. The reverse trap. A pure speed-times-difficulty array on the raw scale leaves one
       component that is the word main effect itself. A feature equal to word difficulty plus
       noise aligns with it strongly and passes both tests.
    3. `alignment_beyond_main` is the column that tells 2 from a real name: it keeps the
       planted name of case 1 whole and brings the disguise of case 2 down to chance.

    Measured over 100 arrays: the disguise aligned at 0.81 to 0.90 and kept at most 0.17
    beyond the main effect. The planted name kept 0.52 or more in both.
    """
    rng = np.random.default_rng(40)
    genuine = _unit(W, rng)
    h = (
        3.0
        * detection_threshold(1.0, S, L, W)
        * np.outer(_unit(L, rng), _beside(genuine, 0.7, rng))
    )
    additive = simulate(L, W, S, rng=rng, h=h)
    follows_beta = additive.beta / additive.beta.std(ddof=1) + 0.6 * rng.standard_normal(W)
    array = _array(additive.values)
    on_additive = _word_side(array, _frame(array.words, genuine=genuine, follows_beta=follows_beta))

    product = simulate_multiplicative(L, W, S, rng=rng)
    difficulty = np.exp(product.beta)
    standardised = (difficulty - difficulty.mean()) / difficulty.std(ddof=1)
    disguise = standardised + 0.6 * rng.standard_normal(W)
    raw = _array(product.values, "raw")
    on_raw = _word_side(raw, _frame(raw.words, disguise=disguise)).loc["disguise"]

    beta_hat = double_centre(cell_means(additive.values)).beta
    assert abs(np.corrcoef(follows_beta, beta_hat)[0, 1]) > 0.7
    assert on_additive.loc["follows_beta", "alignment"] < 0.25

    assert on_raw["alignment"] > 0.7
    assert on_raw["alignment_p"] < 0.05
    assert on_raw["projected_sum_squares_p"] < 0.05

    name_kept = on_additive.loc["genuine", ["alignment", "alignment_beyond_main"]]
    assert name_kept.min() > 0.45
    assert on_raw["alignment_beyond_main"] < 0.25
    print(
        f"planted name: alignment {name_kept['alignment']:.3f}, beyond main "
        f"{name_kept['alignment_beyond_main']:.3f}. Disguise: alignment "
        f"{on_raw['alignment']:.3f}, beyond main {on_raw['alignment_beyond_main']:.3f}"
    )


# --------------------------------------------------------------------------
# name: the stage, as a table
# --------------------------------------------------------------------------


def _two_scales(seed: int = 50):
    """A 6 by 40 array on both scales with two planted components, and features for it.

    The word features carry the four columns of `lexlearn.words.FEATURES`, with gaps in
    `opc`, plus a column that is the same for every word. The learner features carry two
    options that vary and one that does not.
    """
    rng = np.random.default_rng(seed)
    h = rank_one(6, 40, 6.0, rng) + rank_one(6, 40, 4.0, rng)
    log2_values = simulate(6, 40, 8, rng=rng, h=h, sigma=0.5, mu=14.0).values
    arrays = {"log2": _array(log2_values), "raw": _array(2.0**log2_values, "raw")}
    opc = rng.gamma(2.0, 1.0, 40)
    opc[[5, 6, 31]] = np.nan
    words = _frame(
        arrays["log2"].words,
        opc=opc,
        n_neighbours=rng.integers(0, 12, 40).astype(np.int32),
        log_freq=rng.gamma(2.0, 1.0, 40),
        length=rng.integers(3, 9, 40).astype(np.int32),
        flat=np.full(40, 2.5),
    )
    learners = _frame(
        arrays["log2"].configs,
        encoder_layers=[2.0, 2.0, 2.0, 4.0, 4.0, 4.0],
        decoder_layers=[2.0, 4.0, 6.0, 2.0, 4.0, 6.0],
        d_model=np.full(6, 128.0),
    )
    return arrays, words, learners


def test_name_writes_a_valid_table_for_the_scales_that_retained_something() -> None:
    """Oracle: the `naming` schema, the primary key, and row counts worked out by hand. Rank
    2 on log2 and rank 1 on raw, with four word features and two learner options that vary:
    `2 * (4 + 2) + 1 * (4 + 2) = 18` rows. The two constant columns have none.

    The outline pre-specifies one test: neighbourhood consistency against `v1`. So each scale
    holds exactly one confirmatory row, `opc` on the word side on component 1, and the `opc`
    row of log2's second component is exploratory like every other.

    Each side's rows equal `name_side` called on its own, so the two entry points cannot
    drift apart."""
    import pandas as pd

    arrays, words, learners = _two_scales()
    common = {"n_splits": 40, "n_bootstrap": 20, "seed": 2}

    table = name(arrays, words, learners, {"log2": 2, "raw": 1}, **common)

    schemas.validate(table, "naming")
    assert len(table) == 18
    assert not table.duplicated(list(schemas.PRIMARY_KEYS["naming"])).any()
    assert table.groupby(["scale", "side"]).size().to_dict() == {
        ("log2", "learner"): 4,
        ("log2", "word"): 8,
        ("raw", "learner"): 2,
        ("raw", "word"): 4,
    }
    assert set(table["feature"]) == {
        "opc",
        "n_neighbours",
        "log_freq",
        "length",
        "encoder_layers",
        "decoder_layers",
    }
    marked = table.loc[table["confirmatory"], ["scale", "side", "component", "feature"]]
    assert marked.to_numpy().tolist() == [["log2", "word", 1, "opc"], ["raw", "word", 1, "opc"]]
    assert table.groupby("scale")["confirmatory"].sum().to_dict() == {"log2": 1, "raw": 1}
    second = table[(table["scale"] == "log2") & (table["component"] == 2)]
    assert "opc" in set(second["feature"]) and not second["confirmatory"].any()
    assert table["alignment"].between(0.0, 1.0).all()
    assert table["alignment_beyond_main"].between(0.0, 1.0).all()
    for column in ("alignment_p", "projected_sum_squares_p"):
        assert (table[column] >= 1.0 / 41.0 - 1e-12).all() and (table[column] <= 1.0).all()
    assert table.loc[table["side"] == "word", "coefficient"].notna().all()
    assert table.loc[table["side"] == "learner", "coefficient"].notna().all()

    varying = {"word": words.drop(columns="flat"), "learner": learners.drop(columns="d_model")}
    for scale, rank in (("log2", 2), ("raw", 1)):
        for side in SIDES:
            alone = name_side(
                arrays[scale],
                varying[side],
                side,
                rank=rank,
                confirmatory=CONFIRMATORY if side == "word" else (),
                **common,
            )
            both = table[(table["scale"] == scale) & (table["side"] == side)]
            pd.testing.assert_frame_equal(both.reset_index(drop=True), alone)

    one_scale = name(arrays, words, learners, {"log2": 0, "raw": 1}, **common)
    assert set(one_scale["scale"]) == {"raw"}
    assert len(one_scale) == 6

    # The shuffle test. The pre-specified row stands on its own `shuffle_p` and has no
    # `best_of_all_p`. Every other row has both, and the best of all can only be the larger.
    assert table["shuffle_p"].between(0.0, 1.0).all()
    assert table.loc[table["confirmatory"], "best_of_all_p"].isna().all()
    rest = table[~table["confirmatory"]]
    assert rest["best_of_all_p"].notna().all()
    assert (rest["best_of_all_p"] >= rest["shuffle_p"] - 1e-12).all()


def test_name_shuffles_words_by_the_families_it_is_given() -> None:
    """Oracle: `name_side` on the same array with the same families, and a planted contrast.

    The word side of `name` must equal `name_side` given the family of every word. Then the
    contrast: with the words paired off into families of two, the shuffle has half as many
    units to deal, so its p-values are another draw than the single-word ones. A word the
    mapping leaves out is a family of its own, so a mapping that names no word at all gives
    the single-word result back. The learner side has no families and does not move."""
    import pandas as pd

    arrays, words, learners = _two_scales()
    common = {"n_splits": 40, "n_bootstrap": 20, "seed": 2, "n_shuffles": 199}
    ranks = {"log2": 1, "raw": 0}
    pairs = {word: f"pair {i // 2}" for i, word in enumerate(arrays["log2"].words)}

    singly = name(arrays, words, learners, ranks, **common)
    paired = name(arrays, words, learners, ranks, word_families=pairs, **common)
    nobody = name(arrays, words, learners, ranks, word_families={}, **common)
    pd.testing.assert_frame_equal(nobody, singly)

    alone = name_side(
        arrays["log2"],
        words.drop(columns="flat"),
        "word",
        rank=1,
        confirmatory=CONFIRMATORY,
        groups=pairs,
        **common,
    )
    on_words = paired[paired["side"] == "word"].reset_index(drop=True)
    pd.testing.assert_frame_equal(on_words, alone)

    moved = (
        on_words["shuffle_p"].to_numpy() != singly[singly["side"] == "word"]["shuffle_p"].to_numpy()
    )
    assert moved.any(), "pairing the words changed no p-value, so the families were not used"
    other = [c for c in paired.columns if c not in ("shuffle_p", "best_of_all_p")]
    pd.testing.assert_frame_equal(paired[other], singly[other])
    learner_rows = paired["side"] == "learner"
    pd.testing.assert_frame_equal(paired[learner_rows], singly[learner_rows])


def test_name_is_empty_when_no_scale_retained_a_component() -> None:
    """Oracle: the contract. Stage 5b runs only when Stage 5a retained something. With rank
    zero on every scale the table has the schema's columns and dtypes and no rows, and the
    features are not even looked at: frames with no usable row still pass."""
    arrays, words, learners = _two_scales()

    table = name(
        arrays,
        words.iloc[:3],
        learners.iloc[:0],
        {"log2": 0, "raw": 0},
        n_splits=10,
        n_bootstrap=10,
        seed=1,
    )

    schemas.validate(table, "naming")
    assert len(table) == 0
    assert tuple(table.columns) == schemas.column_names("naming")


def test_name_never_skips_the_pre_specified_feature() -> None:
    """Oracle: planted defects. A constant exploratory feature is dropped without a word. The
    pre-specified one is not: with `opc` absent, or the same for every core word, the
    confirmatory test cannot be run, and a table without that row would look complete. A
    learner side with nothing that varies is not an error: it has no rows."""
    arrays, words, learners = _two_scales()
    ranks = {"log2": 1, "raw": 1}
    common = {"n_splits": 10, "n_bootstrap": 10, "seed": 1}

    with pytest.raises(LexlearnError, match="pre-specified feature"):
        name(arrays, words.drop(columns="opc"), learners, ranks, **common)
    with pytest.raises(LexlearnError, match="pre-specified feature"):
        name(arrays, words.assign(opc=1.5), learners, ranks, **common)

    word_only = name(arrays, words, learners[["d_model"]], ranks, **common)
    assert set(word_only["side"]) == {"word"}
    assert len(word_only) == 2 * 4


@pytest.mark.parametrize("fixture", ["base_config", "smoke_config"])
def test_name_takes_the_frames_the_cli_hands_it(
    fixture: str, request: pytest.FixtureRequest
) -> None:
    """Oracle: the `words` and `naming` schemas, and a row count worked out from the config.

    The frames are built the way the `name` verb builds them: the core rows of a table that
    satisfies the `words` schema, cut to `words.FEATURES`, and `design.learner_features` of
    the config itself, with the config's own split and bootstrap counts. With rank 1 on both
    scales the table holds two rows for each of the four word features and for each option
    the config varies. Two holdout rows of the words table are not in the array and must not
    matter. With two learners, as in `smoke.yaml`, the learner side can say nothing: p-value
    1 and no coefficient.
    """
    import pandas as pd

    from lexlearn import words as words_module
    from lexlearn.design import learner_features

    cfg = request.getfixturevalue(fixture)
    configs = tuple(learner.name for learner in cfg.learners)
    rng = np.random.default_rng(70)
    spellings = [f"w{j:03d}" for j in range(48)]
    h = rank_one(len(configs), 48, 5.0, rng)
    log2_values = simulate(len(configs), 48, 4, rng=rng, h=h, sigma=0.5, mu=14.0).values
    stacks = stack_labels(len(configs), 4)
    arrays = {
        "log2": AcquisitionArray(log2_values, configs, tuple(spellings), "log2", stacks),
        "raw": AcquisitionArray(2.0**log2_values, configs, tuple(spellings), "raw", stacks),
    }
    opc = rng.gamma(2.0, 1.0, 50)
    opc[[3, 20]] = np.nan
    table = pd.DataFrame(
        {
            "word": pd.array([*spellings, "held", "out"], dtype="string"),
            "role": pd.array(["core"] * 48 + ["holdout"] * 2, dtype="string"),
            "family": pd.array([*spellings, "held", "out"], dtype="string"),
            "length": rng.integers(3, 9, 50).astype(np.int32),
            "n_phonemes": rng.integers(2, 8, 50).astype(np.int32),
            "log_freq": rng.gamma(2.0, 1.0, 50),
            "opc": opc,
            "n_neighbours": rng.integers(0, 12, 50).astype(np.int32),
            "opc_2": rng.gamma(2.0, 1.0, 50),
            "n_neighbours_2": rng.integers(0, 40, 50).astype(np.int32),
            "opc_3": rng.gamma(2.0, 1.0, 50),
            "n_neighbours_3": rng.integers(0, 90, 50).astype(np.int32),
            "background_rank": pd.array([None] * 50, dtype="Int32"),
            "books": pd.array([None] * 50, dtype="Int32"),
            "copies": pd.array([1] * 50, dtype="int32"),
        }
    )
    schemas.validate(table, "words")
    core = table[table["role"] == "core"].set_index("word")
    options = learner_features(cfg)

    result = name(
        arrays,
        core[list(words_module.FEATURES)].astype("float64"),
        options,
        {"log2": 1, "raw": 1},
        n_splits=cfg.analysis.n_splits,
        n_bootstrap=cfg.analysis.n_bootstrap,
        seed=cfg.analysis.seed,
    )

    schemas.validate(result, "naming")
    assert options.shape[1] >= 1
    assert len(result) == 2 * (4 + options.shape[1])
    on_learners = result[result["side"] == "learner"]
    assert set(on_learners["feature"]) == set(options.columns)
    assert set(result.loc[result["side"] == "word", "feature"]) == set(words_module.FEATURES)
    assert result.loc[result["confirmatory"], "feature"].unique().tolist() == ["opc"]
    assert result.groupby("scale")["confirmatory"].sum().to_dict() == {"log2": 1, "raw": 1}
    assert result.loc[result["side"] == "word", "coefficient"].notna().all()
    if len(configs) == 2:
        assert (on_learners["alignment_p"] == 1.0).all()
        assert on_learners["coefficient"].isna().all()


def test_name_refuses_an_array_under_the_key_of_another_scale() -> None:
    """Oracle: a planted defect. The rank is looked up by the key, so an array filed under
    the other scale's key would be named at the other scale's rank."""
    arrays, words, learners = _two_scales()
    swapped = {"log2": arrays["raw"], "raw": arrays["log2"]}

    with pytest.raises(ValueError, match="scale"):
        name(swapped, words, learners, {"log2": 1, "raw": 1}, n_splits=10, n_bootstrap=10, seed=1)


@pytest.mark.parametrize("slowed", [True, False], ids=["slowed", "sped"])
def test_the_product_of_the_two_coefficient_signs_says_who_is_slowed_on_what(slowed: bool) -> None:
    """Oracle: a planted interaction whose meaning is known. `H = d * a b^T`, with `a` the
    direction of a learner option and `b` of a word feature, says that learners high on the
    option reach words high on the feature later than their main effects predict. `-H` says
    earlier. The array itself confirms which was planted: the mean of `H-hat` over those
    learners and those words is positive in the first case and negative in the second.

    A component's own sign is a convention, so neither coefficient's sign means anything
    alone. Their product must be positive when the learners are slowed and negative when not.
    """
    rng = np.random.default_rng(60)
    option, feature = _unit(L, rng), _unit(W, rng)
    size = 6.0 * detection_threshold(1.0, S, L, W) * (1.0 if slowed else -1.0)
    array = _array(simulate(L, W, S, rng=rng, h=size * np.outer(option, feature)).values)

    table = name(
        {"log2": array},
        _frame(array.words, opc=feature),
        _frame(array.configs, option=option),
        {"log2": 1},
        n_splits=20,
        n_bootstrap=10,
        seed=1,
    ).set_index("side")

    h_hat = double_centre(cell_means(array.values)).h
    assert (h_hat[np.ix_(option > 0, feature > 0)].mean() > 0) == slowed
    on_words, on_learners = table.loc["word", "coefficient"], table.loc["learner", "coefficient"]
    assert abs(on_words) > 0.8 and abs(on_learners) > 0.8
    assert (on_words * on_learners > 0) == slowed


def test_the_confirmatory_feature_is_the_word_pipelines_own() -> None:
    """Oracle: the other declaration of the same fact. `naming` spells the pre-specified
    feature itself so that it need not import the word pipeline. The two must agree, and the
    feature must be one of the word features the CLI passes in."""
    from lexlearn import words

    assert CONFIRMATORY == (words.CONFIRMATORY,)
    assert set(CONFIRMATORY) <= set(words.FEATURES)


# --------------------------------------------------------------------------
# The coefficient interval
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_coefficient_interval_sits_nearer_zero_than_the_planted_value() -> None:
    """Oracle: planted coefficients, over 60 arrays at `3 d*`. This records a property of the
    percentile interval the contract specifies, not a defect of the code.

    The word axis is `0.6 * f1 - 0.4 * f2` plus a remainder, with `f1` and `f2` at right
    angles, so the true standardised coefficients are 0.6 and -0.4 up to the component's
    sign. A bootstrap draw adds resampling noise to an estimate that is already attenuated,
    so the percentiles of the draws sit nearer zero than the coefficient, and further still
    from the planted value. Turned about the coefficient, `[2c - hi, 2c - lo]`, the same
    interval must hold the planted value most of the time.

    Measured over 100 arrays: the plain interval held its own coefficient in 62% of cases
    and the planted value in 4%. Turned, it held the planted value in 89%.
    """
    holds_own, holds_planted, turned_holds_planted, total = 0, 0, 0, 0
    for seed in range(4000, 4060):
        rng = np.random.default_rng(seed)
        f1 = _unit(W, rng)
        f2 = _beside(f1, 0.0, rng)
        rest = _unit(W, rng)
        rest -= (rest @ f1) * f1 + (rest @ f2) * f2
        axis = 0.6 * f1 - 0.4 * f2 + math.sqrt(0.48) * rest / np.linalg.norm(rest)
        h = 3.0 * detection_threshold(1.0, S, L, W) * np.outer(_unit(L, rng), axis)
        array = _array(simulate(L, W, S, rng=rng, h=h).values)

        rows = _word_side(array, _frame(array.words, f1=f1, f2=f2), n_bootstrap=200, n_shuffles=1)

        loading = svd(double_centre(cell_means(array.values)).h)[2][:, 0]
        sign = 1.0 if loading @ axis > 0 else -1.0
        for feature, planted in (("f1", 0.6), ("f2", -0.4)):
            row = rows.loc[feature]
            c, lo, hi = row["coefficient"], row["coefficient_lo"], row["coefficient_hi"]
            target = sign * planted
            total += 1
            holds_own += lo <= c <= hi
            holds_planted += lo <= target <= hi
            turned_holds_planted += 2.0 * c - hi <= target <= 2.0 * c - lo

    print(f"percentile interval, {total} coefficients at 3 d*: holds its own coefficient in")
    print(f"{holds_own}, the planted value in {holds_planted}. Turned: {turned_holds_planted}")
    assert holds_planted <= 0.3 * total
    assert turned_holds_planted >= 0.75 * total
    assert holds_own <= 0.9 * total
