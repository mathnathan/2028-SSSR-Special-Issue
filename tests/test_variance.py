"""`lexlearn.variance`: every formula of Stage 4 against an array with a known answer.

Stage 4 is where the interaction is earned, so nothing here is checked against itself. Each
test names its oracle: a hand computation, an analytic expectation, a reference written out in
this file with explicit loops, or a signal planted with `lexlearn.synthetic`.

Monte Carlo tolerances are `Z` standard errors. Each standard error is written out from normal
theory beside the check that uses it, never taken from the sample under test. The one
exception is said where it happens: when the sample is the splits of one fixed array, the
scatter of those splits is the error.

One slow test records a shortfall and does not hide it: a 95th-percentile bar read from the
seed-split null passes more than 5% of pure-noise arrays when seeds are few. Its bounds are
measured, and it says so.

The Monte Carlo checks print expected against observed. Run with `-rP` to read the numbers.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

import numpy as np
import pytest

from lexlearn import LexlearnError, schemas
from lexlearn.design import detection_threshold
from lexlearn.synthetic import (
    Synthetic,
    rank_one,
    simulate,
    simulate_multiplicative,
    stack_labels,
)
from lexlearn.variance import (
    STATISTICS,
    AcquisitionArray,
    Decomposition,
    cell_means,
    decompose,
    double_centre,
    fit_mixed_model,
    load_array,
    mean_squares,
    mp_edge,
    noise_matrix,
    permutation_p,
    reliability,
    sigma_word,
    split_differences,
    split_null,
    split_nulls,
    stack_difference,
    stack_split,
    sum_squares,
    to_scale,
    tukey_share,
)

Z = 4.0  # standard errors allowed. A correct module fails one such check in 16,000.

#: The shape every Monte Carlo check runs at in the fast tier, and the outline's own anchor
#: shape (Stage 3) in the slow tier. Fields: learners, words, arrays drawn.
SHAPES = [
    pytest.param(8, 30, 1000, id="8x30"),
    pytest.param(20, 200, 1000, id="20x200", marks=pytest.mark.slow),
]


def _planted(sim: Synthetic) -> np.ndarray:
    """The noiseless table an array was built on: `mu + alpha + beta + h`, shape `(L, W)`."""
    return sim.mu + sim.alpha[:, None] + sim.beta[None, :] + sim.h


def _reference_double_centre(matrix: np.ndarray) -> np.ndarray:
    """Double centring by explicit loops, so `double_centre` is never its own oracle."""
    n_rows, n_columns = matrix.shape
    grand = sum(matrix[i, j] for i in range(n_rows) for j in range(n_columns)) / matrix.size
    out = np.empty((n_rows, n_columns))
    for i in range(n_rows):
        row = sum(matrix[i, k] for k in range(n_columns)) / n_columns
        for j in range(n_columns):
            column = sum(matrix[k, j] for k in range(n_rows)) / n_rows
            out[i, j] = matrix[i, j] - row - column + grand
    return out


def _reference_mean_squares(values: np.ndarray) -> dict[str, float]:
    """`mean_squares` by explicit loops, so it is never its own oracle.

    The error term is the word by seed interaction within each learner: each learner's own
    word by seed table, double centred by loops and pooled. The p-value is the incomplete
    beta function, the F tail's closed form.

    `var_run` comes by another route than the module's, as what it means: the covariance
    over seeds of two words of one learner, `S - 1` below the line, averaged over every pair
    of words and every learner. It is not floored here, so a caller sees which side of zero
    it fell.
    """
    from scipy import special

    n_learners, n_words, n_seeds = values.shape
    ss_error = ss_within = ss_run = covariance = 0.0
    for learner in range(n_learners):
        table = values[learner]
        ss_error += float(np.sum(_reference_double_centre(table) ** 2))
        means = [sum(table[word]) / n_seeds for word in range(n_words)]
        for word in range(n_words):
            ss_within += sum((table[word, seed] - means[word]) ** 2 for seed in range(n_seeds))
        runs = [sum(table[:, seed]) / n_words for seed in range(n_seeds)]
        ss_run += sum((run - sum(runs) / n_seeds) ** 2 for run in runs)
        for first, second in itertools.combinations(range(n_words), 2):
            covariance += sum(
                (table[first, seed] - means[first]) * (table[second, seed] - means[second])
                for seed in range(n_seeds)
            ) / (n_seeds - 1)
    cells = np.array(
        [
            [sum(values[learner, word]) / n_seeds for word in range(n_words)]
            for learner in range(n_learners)
        ]
    )
    df_interaction = (n_learners - 1) * (n_words - 1)
    df_error = n_learners * (n_words - 1) * (n_seeds - 1)
    ms_interaction = n_seeds * float(np.sum(_reference_double_centre(cells) ** 2)) / df_interaction
    ms_error = ss_error / df_error
    f = ms_interaction / ms_error
    return {
        "ms_interaction": ms_interaction,
        "ms_error": ms_error,
        "ms_pooled": ss_within / (n_learners * n_words * (n_seeds - 1)),
        "ms_run": n_words * ss_run / (n_learners * (n_seeds - 1)),
        "var_run": covariance / (n_learners * n_words * (n_words - 1) / 2),
        "f": f,
        "df_interaction": df_interaction,
        "df_error": df_error,
        "p_value": special.betainc(
            df_error / 2, df_interaction / 2, df_error / (df_error + df_interaction * f)
        ),
    }


def _reference_tukey_share(cells: np.ndarray) -> float:
    """Tukey's one degree of freedom by its textbook route, in explicit loops.

    Regress the double-centred table on the products of its row and column effects, with no
    intercept. The share is the sum of squares the fit explains over the table's own.
    """
    n_rows, n_columns = cells.shape
    every = [(i, j) for i in range(n_rows) for j in range(n_columns)]
    grand = sum(cells[i, j] for i, j in every) / cells.size
    rows = [sum(cells[i, j] for j in range(n_columns)) / n_columns - grand for i in range(n_rows)]
    columns = [sum(cells[i, j] for i in range(n_rows)) / n_rows - grand for j in range(n_columns)]
    h = _reference_double_centre(cells)
    cross = sum(rows[i] * columns[j] * h[i, j] for i, j in every)
    slope = cross / sum((rows[i] * columns[j]) ** 2 for i, j in every)
    return float(slope * cross / sum(h[i, j] ** 2 for i, j in every))


def _reference_stack_split(values: np.ndarray, stacks: np.ndarray) -> np.ndarray:
    """The stack split by explicit loops, so `stack_split` is never its own oracle.

    Each seed's stack is looked up one seed at a time. Per learner and word: the plain mean
    over the seeds whose stack is in the lower-numbered half of that learner's stacks, minus
    the plain mean over its other seeds, halved. Then double centring by loops.
    """
    n_learners, n_words, n_seeds = values.shape
    difference = np.empty((n_learners, n_words))
    for learner in range(n_learners):
        numbers = sorted({int(number) for number in stacks[learner]})
        lower = set(numbers[: len(numbers) // 2])
        first = [seed for seed in range(n_seeds) if int(stacks[learner, seed]) in lower]
        second = [seed for seed in range(n_seeds) if int(stacks[learner, seed]) not in lower]
        for word in range(n_words):
            a1 = sum(values[learner, word, seed] for seed in first) / len(first)
            a2 = sum(values[learner, word, seed] for seed in second) / len(second)
            difference[learner, word] = (a1 - a2) / 2.0
    return _reference_double_centre(difference)


def _split_nulls_step_by_step(values: np.ndarray, n_splits: int, seed: int, centred: bool = True):
    """The seed-split nulls as outline 4.2 builds them, in one loop with nothing factored out.

    Per draw: one row of signs a learner, `+1` for a first half, `-1` for a second, shuffled
    row by row in one call to the generator; the signed sum over `2m`; the `sqrt(2m / S)` of
    an odd `S`; and the double centring written as the four terms. The expressions are the
    module's own, in its order, so the result must agree with it to the last bit.
    `centred=False` stops before the double centring.
    """
    rng = np.random.default_rng(seed)
    n_learners, _, n_seeds = values.shape
    half = n_seeds // 2
    draws = []
    for _ in range(n_splits):
        signs = np.zeros((n_learners, n_seeds))
        signs[:, :half] = 1.0
        signs[:, half : 2 * half] = -1.0
        signs = rng.permuted(signs, axis=1)
        difference = (values @ signs[:, :, None])[:, :, 0] / (2 * half)
        if n_seeds % 2:
            difference *= math.sqrt(2 * half / n_seeds)
        if centred:
            row, column, mu = difference.mean(axis=1), difference.mean(axis=0), difference.mean()
            difference = difference - row[:, None] - column[None, :] + float(mu)
        draws.append(difference)
    return np.stack(draws)


def _random_split_sum_squares_moments(
    n_learners: int, n_words: int, n_seeds: int, sigma: float, stack_sd: float
) -> tuple[float, float]:
    """Mean and standard deviation of the sum of squares of one seed-split null, from a planted
    stack effect: two stacks of `S / 2`, each adding noise of standard deviation `stack_sd`
    to its seeds, beside independent seed noise of standard deviation `sigma`.

    A learner's first half holds `X` of stack 1's seeds, and `X` is hypergeometric: the
    chance of `x` is `C(S/2, x)^2 / C(S, S/2)`. Given `X`, that learner's cells of `D` are
    independent normal with one variance, `v = stack_sd^2 (4X/S - 1)^2 / 2 + sigma^2 / S`,
    since the two stacks' effects meet in `D` with weight `(4X/S - 1) / 2` each way.

    Double centring is the projection `(I - J/L) x (I - J/W)`. With `m1` and `m2` the first
    two moments of `v`, the sum of squares has mean `(L - 1)(W - 1) m1`. Its variance is the mean of
    the variance given the `X` of every learner,
    `2 (W - 1) ((1 - 1/L)^2 L m2 + ((L - 1) / L) m1^2)`, plus the variance of the mean given
    them, `((1 - 1/L)(W - 1))^2 L (m2 - m1^2)`.
    """
    half = n_seeds // 2
    x = np.arange(half + 1)
    chance = np.array([math.comb(half, int(k)) ** 2 for k in x]) / math.comb(n_seeds, half)
    v = stack_sd**2 * (4 * x / n_seeds - 1) ** 2 / 2 + sigma**2 / n_seeds
    m1, m2 = float(chance @ v), float(chance @ v**2)
    within = (
        2
        * (n_words - 1)
        * ((1 - 1 / n_learners) ** 2 * n_learners * m2 + (n_learners - 1) / n_learners * m1**2)
    )
    between = ((1 - 1 / n_learners) * (n_words - 1)) ** 2 * n_learners * (m2 - m1**2)
    return (n_learners - 1) * (n_words - 1) * m1, math.sqrt(within + between)


def _report(label: str, expected: float, observed: float, se: float) -> float:
    """Print one expected-against-observed line. Returns the gap in standard errors."""
    z = (observed - expected) / se
    print(
        f"\n{label}: expected {expected:.6g}, observed {observed:.6g}, MC SE {se:.3g}, z {z:+.2f}"
    )
    return z


def _monte_carlo(
    n_arrays: int, seed: int, draw: Callable[[np.random.Generator], np.ndarray]
) -> dict[str, np.ndarray]:
    """Per array, for `n_arrays` arrays that hold no interaction: four numbers.

    `h_hat` is the sum of squares of the estimated interaction, which is then all noise: the true
    noise sum of squares of `H-hat`, measured. `null` is the sum of squares of one split null of the
    same array. `ms_error` and `ms_pooled` are the two error terms.

    One split per array, so the draws are independent and a standard error is the textbook
    one. With normal noise and an even `S` the two sums of squares of one array are independent too:
    one is built from sums over seeds and the other from balanced differences.
    """
    rng = np.random.default_rng(seed)
    out = {key: np.empty(n_arrays) for key in ("h_hat", "null", "ms_error", "ms_pooled")}
    for i in range(n_arrays):
        values = draw(rng)
        squares = mean_squares(values)
        out["h_hat"][i] = sum_squares(double_centre(cell_means(values)).h)
        out["null"][i] = sum_squares(split_null(values, rng))
        out["ms_error"][i] = squares["ms_error"]
        out["ms_pooled"][i] = squares["ms_pooled"]
    return out


def _noise_sum_squares_moments(
    n_learners: int, n_seeds: int, word_covariance: np.ndarray
) -> tuple[float, float]:
    """Mean and standard deviation of the noise sum of squares of `H-hat`, from a planted
    covariance.

    `word_covariance` is the `(W, W)` covariance of one run's noise over the words. The noise
    in `H-hat` is the seed average of that, double centred. Row centring leaves `L - 1`
    independent rows, each normal with covariance `Psi = C Sigma C / S`, where `C` centres the
    columns. The squared length of such a row has mean `tr(Psi)` and variance `2 tr(Psi^2)`.
    """
    n_words = len(word_covariance)
    centre = np.eye(n_words) - 1.0 / n_words
    psi = centre @ word_covariance @ centre / n_seeds
    mean = (n_learners - 1) * np.trace(psi)
    return float(mean), math.sqrt(2 * (n_learners - 1) * np.trace(psi @ psi))


# --------------------------------------------------------------------------
# 4.1 The decomposition
# --------------------------------------------------------------------------


def test_double_centre_by_hand() -> None:
    """Oracle: hand computation. The table `[[1, 2], [3, 6]]` has grand mean 3, row means 1.5
    and 4.5, column means 2 and 4, so `h[0, 0] = 1 - 1.5 - 2 + 3 = 0.5` and the rest follow
    from the zero sums."""
    parts = double_centre(np.array([[1.0, 2.0], [3.0, 6.0]]))

    assert parts.mu == 3.0
    np.testing.assert_array_equal(parts.alpha, [-1.5, 1.5])
    np.testing.assert_array_equal(parts.beta, [-1.0, 1.0])
    np.testing.assert_array_equal(parts.h, [[0.5, -0.5], [-0.5, 0.5]])


def test_double_centre_recovers_a_planted_noiseless_table() -> None:
    """Oracle: the planted parts. A noiseless table is `mu + alpha + beta + h` with every
    part centred, and that split is unique, so each part must come back. The two sides
    differ in size, so a transposed table cannot pass."""
    rng = np.random.default_rng(1)
    h = rank_one(5, 9, 4.0, rng)
    sim = simulate(5, 9, 1, rng=rng, sigma=0.0, h=h, mu=7.25, alpha_sd=2.0, beta_sd=0.5)

    parts = double_centre(cell_means(sim.values))

    assert parts.mu == pytest.approx(7.25, abs=1e-12)
    np.testing.assert_allclose(parts.alpha, sim.alpha, rtol=0, atol=1e-12)
    np.testing.assert_allclose(parts.beta, sim.beta, rtol=0, atol=1e-12)
    np.testing.assert_allclose(parts.h, h, rtol=0, atol=1e-12)
    assert parts.alpha.shape == (5,) and parts.beta.shape == (9,) and parts.h.shape == (5, 9)


@pytest.mark.parametrize(("n_rows", "n_columns"), [(2, 2), (4, 11), (11, 4)])
def test_double_centre_identities_hold_on_any_table(n_rows: int, n_columns: int) -> None:
    """Oracle: invariants, and a reference by loops. The parts rebuild the table, both main
    effects and every row and column of `h` sum to zero, and `h` equals the loop version."""
    table = np.random.default_rng(2).normal(5.0, 3.0, size=(n_rows, n_columns))

    parts = double_centre(table)

    rebuilt = parts.mu + parts.alpha[:, None] + parts.beta[None, :] + parts.h
    np.testing.assert_allclose(rebuilt, table, rtol=0, atol=1e-12)
    assert abs(parts.alpha.sum()) < 1e-12 and abs(parts.beta.sum()) < 1e-12
    assert np.abs(parts.h.sum(axis=0)).max() < 1e-12
    assert np.abs(parts.h.sum(axis=1)).max() < 1e-12
    np.testing.assert_allclose(parts.h, _reference_double_centre(table), rtol=0, atol=1e-12)


def test_double_centre_refuses_a_hole() -> None:
    """Oracle: a planted defect. One NaN or one infinity is refused, and the clean table is
    not. Without the refusal the NaN reaches every entry of `h` through the grand mean."""
    table = np.random.default_rng(3).normal(size=(4, 6))
    double_centre(table)

    for bad in (np.nan, np.inf):
        holed = table.copy()
        holed[2, 3] = bad
        with pytest.raises(ValueError, match="not finite"):
            double_centre(holed)
    with pytest.raises(ValueError, match="two-way"):
        double_centre(np.zeros((2, 3, 4)))


@pytest.mark.parametrize("side", ["alpha", "beta"])
@pytest.mark.parametrize("size", [1e-11, 3e-12, 1.5e-12, 7e-13, 3e-13, 1e-13, 0.0])
def test_double_centre_zeroes_a_main_effect_below_the_rounding_bar(side: str, size: float) -> None:
    """Oracle: analytic, the bar of `double_centre`'s docstring. A table of 14 with a zero-sum
    twist gets a main effect on one side whose root mean square is `size` times the values'.
    The bar is `_ROUNDING = 1e-24` of the table's mean square, one part in `1e12` of its size.
    So an effect at `1e-11`, `3e-12` or `1.5e-12` comes back as planted, to rounding, and one
    at `7e-13`, `3e-13` or `1e-13` as exact zeros. The two sizes nearest the bar put the
    effect's mean square at 2.25 and 0.49 times it, so a bar moved by more than about 2.3
    times in mean square, either way, fails one of them. At 0 the means of that side differ
    by rounding alone, asserted as a precondition, and come back as exact zeros. Both sides,
    since each has its own branch. `h` is left as computed: the table less its unsnapped row
    and column means, plus the grand mean."""
    twist = rank_one(6, 20, 3.0, np.random.default_rng(14))
    n = twist.shape[0] if side == "alpha" else twist.shape[1]
    effect = np.linspace(-1.0, 1.0, n)
    effect *= size * 14.0 / math.sqrt(float(np.mean(effect**2)))
    table = 14.0 + twist + (effect[:, None] if side == "alpha" else effect[None, :])

    parts = double_centre(table)
    found = getattr(parts, side)
    unsnapped = table - table.mean(axis=1)[:, None] - table.mean(axis=0)[None, :] + table.mean()
    np.testing.assert_allclose(parts.h, unsnapped, rtol=0, atol=1e-14)

    if size == 0.0:
        means = table.mean(axis=1 if side == "alpha" else 0) - table.mean()
        assert 0.0 < np.abs(means).max() < 1e-12, "the means must differ by rounding"
    if size > 1e-12:
        assert np.abs(found - effect).max() <= 1e-3 * np.abs(effect).max()
    else:
        assert (found == 0.0).all()


def test_sum_squares_is_the_squared_frobenius_norm() -> None:
    """Oracle: hand computation, `9 + 16 + 0 + 144 = 169`, and the identity that squared
    singular values sum to the same number (outline 5a)."""
    matrix = np.array([[3.0, 4.0], [0.0, 12.0]])

    assert sum_squares(matrix) == 169.0
    singular = np.linalg.svd(matrix, compute_uv=False)
    assert sum_squares(matrix) == pytest.approx(float(np.sum(singular**2)), rel=1e-12)


def test_to_scale_by_hand() -> None:
    """Oracle: hand computation. Stored values are log2 of examples, so 9 is 512 examples and
    10.5 is `1024 * sqrt(2)`. The log2 scale hands the input back. An unknown scale raises."""
    stored = np.array([[0.0, 9.0], [10.0, 10.5]])

    assert to_scale(stored, "log2") is stored
    np.testing.assert_allclose(
        to_scale(stored, "raw"), [[1.0, 512.0], [1024.0, 1024.0 * math.sqrt(2.0)]], rtol=1e-15
    )
    with pytest.raises(ValueError, match="unknown scale"):
        to_scale(stored, "ln")


def test_level_is_each_runs_rank_over_w_and_ignores_how_its_clock_runs() -> None:
    """Oracle: a hand computation, then the invariant that defines the level (outline,
    Stage 2): it "does not change when that run's training clock is stretched or squeezed".

    One learner, four words, two seeds. Seed 1 holds 3, 1, 3, 2: ranks 3.5, 1, 3.5, 2, the
    tie at its mean rank. Seed 2 holds 9, 9, 2, 9: ranks 3, 3, 1, 3. Each over `W = 4`.

    Then a 3 by 30 by 4 array in which every run gets its own stretch and shift, with `2 **`
    on top. The levels are an exact quantity, so they must come back bit for bit, with no
    tolerance. The `2 **` makes the change of clock bend, so rescaling each run to run from
    0 to 1 cannot pass. These draws hold no two points within rounding of each other, so the
    change of clock merges none; on real points a few can merge (`to_scale`). A 2-D table is
    refused: the level of cell means is not the mean of the runs' levels.

    Catches: ranks taken along the seeds, across learners or over the whole array; ties
    broken by order or by the lowest rank; a division by `W + 1`; a rescaling of each run;
    ranks that count down; the stored points handed back; a 2-D table let through."""
    tied = np.array([[[3.0, 9.0], [1.0, 9.0], [3.0, 2.0], [2.0, 9.0]]])
    by_hand = np.array([[[3.5, 3.0], [1.0, 3.0], [3.5, 1.0], [2.0, 3.0]]]) / 4.0
    np.testing.assert_array_equal(to_scale(tied, "level"), by_hand)

    rng = np.random.default_rng(7)
    values = simulate(3, 30, 4, rng=rng, sigma=0.3, run_sd=0.4, mu=14.0).values
    stretch = rng.uniform(0.5, 2.0, (3, 1, 4))
    reclocked = 2.0 ** (stretch * values + rng.normal(0.0, 3.0, (3, 1, 4)))
    np.testing.assert_array_equal(to_scale(reclocked, "level"), to_scale(values, "level"))

    with pytest.raises(ValueError, match=r"needs values\[L, W, S\]"):
        to_scale(cell_means(values), "level")


def test_cell_means_and_noise_rebuild_the_array() -> None:
    """Outline 4.6. Oracle: the planted noise. Each replicate's deviation from its cell mean
    is that run's noise draw minus the cell's average noise, exactly, and the planted table
    drops out. Cell means plus deviations give the array back."""
    rng = np.random.default_rng(4)
    sim = simulate(4, 7, 5, rng=rng, sigma=1.3, run_sd=0.9, h=rank_one(4, 7, 3.0, rng))
    noise = sim.values - _planted(sim)[:, :, None]

    deviations = noise_matrix(sim.values)

    assert deviations.shape == (4, 7, 5)
    expected = noise - noise.mean(axis=2, keepdims=True)
    np.testing.assert_allclose(deviations, expected, rtol=0, atol=1e-12)
    assert np.abs(deviations.sum(axis=2)).max() < 1e-12
    np.testing.assert_allclose(
        cell_means(sim.values)[:, :, None] + deviations, sim.values, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        cell_means(sim.values), _planted(sim) + noise.mean(axis=2), rtol=0, atol=1e-12
    )


# --------------------------------------------------------------------------
# 4.2 The seed-split null: what one draw is
# --------------------------------------------------------------------------


@pytest.mark.parametrize("n_seeds", [2, 6, 7])
@pytest.mark.parametrize("run_sd", [0.0, 2.0])
def test_the_signal_cancels_exactly(n_seeds: int, run_sd: float) -> None:
    """Outline 4.2. Oracle: algebra. With no word-level noise both halves hold the same
    table, so every null is zero to rounding, however large the planted `H`. A run shift is
    the same for every word of a run, so row centring removes it and the null stays zero.

    Controls: the planted `H` is really in `H-hat`, and a noisy array does give a null that
    is not zero."""
    rng = np.random.default_rng(5)
    h = rank_one(6, 11, 5.0, rng)
    sim = simulate(6, 11, n_seeds, rng=rng, sigma=0.0, run_sd=run_sd, h=h)

    nulls = split_nulls(sim.values, 50, seed=8)

    assert np.abs(nulls).max() <= 1e-12 * np.abs(sim.values).max()
    assert sum_squares(double_centre(cell_means(sim.values)).h) == pytest.approx(25.0, rel=1e-9)
    noisy = simulate(6, 11, n_seeds, rng=rng, sigma=0.1, run_sd=run_sd, h=h)
    assert np.abs(split_nulls(noisy.values, 50, seed=8)).max() > 1e-3


@pytest.mark.parametrize("n_seeds", [6, 7])
def test_each_learner_is_halved_on_its_own(n_seeds: int) -> None:
    """Oracle: a planted signal that shows which half every seed fell into.

    Seed `s` of every learner is the indicator of word `s`. Then `D[l, w]` is `+unit` when
    seed `w` fell in the learner's first half, `-unit` in its second, and 0 when it was left
    out, with `unit = sqrt(2m / S) / 2m`. Each row of `D` sums to zero, so double centring
    only subtracts column means, and adding back each column's largest entry recovers `D`.

    Exact counts: every learner has `m` seeds in each half, and an odd `S` leaves one out.
    Learners differ. One shared split would give a null of exactly zero and fail the counts.
    A missing factor of one half, or a missing `sqrt(2m / S)`, leaves no whole-number signs.
    """
    n_learners, half = 40, n_seeds // 2
    values = np.broadcast_to(np.eye(n_seeds), (n_learners, n_seeds, n_seeds)).copy()

    null = split_null(values, np.random.default_rng(11))

    unit = math.sqrt(2 * half / n_seeds) / (2 * half)
    recovered = (null - null.max(axis=0)) / unit + 1.0
    signs = np.rint(recovered)
    np.testing.assert_allclose(recovered, signs, rtol=0, atol=1e-9)
    assert set(np.unique(signs).tolist()) <= {-1.0, 0.0, 1.0}
    assert ((signs == 1.0).sum(axis=1) == half).all()
    assert ((signs == -1.0).sum(axis=1) == half).all()
    assert ((signs == 0.0).sum(axis=1) == n_seeds - 2 * half).all()
    assert len(np.unique(signs, axis=0)) > 1, "every learner got the same split"


def test_split_nulls_are_stacked_and_repeatable() -> None:
    """Oracle: the definition. `split_nulls` is `n` draws of `split_null` from
    `default_rng(seed)`, so the same seed gives bitwise the same nulls and another seed does
    not. Stages 5a and 5b rely on that to judge against the very draws Stage 4 used. Each
    null is double centred."""
    values = simulate(5, 9, 6, rng=np.random.default_rng(12), sigma=1.0, run_sd=1.0).values

    nulls = split_nulls(values, 7, seed=3)

    assert nulls.shape == (7, 5, 9)
    assert np.array_equal(nulls, split_nulls(values, 7, seed=3))
    assert not np.array_equal(nulls, split_nulls(values, 7, seed=4))
    rng = np.random.default_rng(3)
    assert np.array_equal(nulls, np.stack([split_null(values, rng) for _ in range(7)]))
    assert not np.array_equal(nulls[0], nulls[1])
    assert np.abs(nulls.sum(axis=1)).max() < 1e-12
    assert np.abs(nulls.sum(axis=2)).max() < 1e-12


@pytest.mark.parametrize("shape", [(6, 11, 2), (6, 11, 6), (6, 11, 7), (3, 5, 4), (8, 30, 24)])
def test_the_nulls_are_the_outlines_construction_to_the_last_bit(
    shape: tuple[int, int, int],
) -> None:
    """Oracle: a reference written here, `_split_nulls_step_by_step`: the construction of
    outline 4.2 in one loop, by the module's own expressions in the module's own order, so
    the comparison is exact and holds on any machine.

    Every threshold of Stages 4, 5a and 5b is read off these matrices. The module builds
    them in pieces, so that one piece can also serve the stack split and another the pilot.
    However the pieces are cut, the matrices of a seed must not move by a bit, for an even
    and an odd `S`, under run shifts and clustered words.

    `split_differences` gives the same draws before they are double centred: entry for
    entry the reference stopped one step early, and each entry double centred is the null.

    Catches: the signs drawn in another order, or twice a draw; and a null centred by
    another route than `double_centre`, which agrees to rounding and not to the bit."""
    values = simulate(
        *shape, rng=np.random.default_rng(22), sigma=1.3, run_sd=0.9, cluster_size=5,
        cluster_rho=0.6,
    ).values  # fmt: skip

    for seed in (1, 3):
        nulls = split_nulls(values, 9, seed)
        differences = split_differences(values, 9, seed)

        assert np.array_equal(nulls, _split_nulls_step_by_step(values, 9, seed))
        assert np.array_equal(
            differences, _split_nulls_step_by_step(values, 9, seed, centred=False)
        )
        assert np.array_equal(nulls, np.stack([double_centre(d).h for d in differences]))
        assert not np.array_equal(nulls, differences), "the differences came back centred"
    with pytest.raises(ValueError, match="at least one split"):
        split_differences(values, 0, seed=1)


def test_a_row_of_a_split_difference_is_one_learners_alone() -> None:
    """Oracle: an invariant, exact. A learner is split on its own, so before any centring
    its row of `D` is made of its own seeds and of nothing else: other values for the first
    learner move the first row of every draw and leave every other row bit for bit. Double
    centring ends that, since it takes column means over the learners: every row of every
    null moves. This is why the pilot asks a learner's own question of the differences."""
    values = simulate(5, 9, 6, rng=np.random.default_rng(23), sigma=1.0, run_sd=1.0).values
    other = values.copy()
    other[0] += np.random.default_rng(24).standard_normal(other[0].shape)

    mine, theirs = split_differences(values, 7, seed=3), split_differences(other, 7, seed=3)

    assert mine.shape == (7, 5, 9)
    assert np.array_equal(mine[:, 1:], theirs[:, 1:])
    assert (np.abs(mine[:, 0] - theirs[:, 0]).max(axis=1) > 1e-3).all()
    moved = np.abs(split_nulls(values, 7, seed=3) - split_nulls(other, 7, seed=3))
    assert (moved.max(axis=2) > 1e-6).all()


@pytest.mark.parametrize("n_seeds", [4, 3])
def test_mean_over_every_split_is_the_error_formula(n_seeds: int) -> None:
    """Oracle: exhaustive enumeration with a reference written here. No Monte Carlo error.

    The outline's construction (4.2) is rebuilt by loops for every way of giving each of 3
    learners a first and a second half: 6 ways per learner, 216 splits. The mean sum of squares over
    all of them equals `(L - 1)(W - 1) * ms_error / S` exactly, for an even and an odd `S`,
    on an array with a planted `H`, run shifts and clustered noise. This pins `ms_error` as
    the error term that matches the null, and is why reliability tracks `1 - 1 / F`.

    Control: the pooled error term does not satisfy the identity."""
    n_learners, n_words, half = 3, 5, n_seeds // 2
    rng = np.random.default_rng(21)
    h = rank_one(n_learners, n_words, 4.0, rng)
    values = simulate(
        n_learners, n_words, n_seeds, rng=rng, sigma=1.3, run_sd=2.0, h=h, cluster_size=2,
        cluster_rho=0.5,
    ).values  # fmt: skip
    scale = math.sqrt(2 * half / n_seeds)

    seeds = range(n_seeds)
    halves = [
        (first, second)
        for first in itertools.combinations(seeds, half)
        for second in itertools.combinations(sorted(set(seeds) - set(first)), half)
    ]
    assert len(halves) == 6
    split_sum_squares = []
    for choice in itertools.product(halves, repeat=n_learners):
        difference = np.empty((n_learners, n_words))
        for learner, (first, second) in enumerate(choice):
            a1 = values[learner][:, list(first)].mean(axis=1)
            a2 = values[learner][:, list(second)].mean(axis=1)
            difference[learner] = scale * (a1 - a2) / 2.0
        split_sum_squares.append(float(np.sum(_reference_double_centre(difference) ** 2)))

    squares = mean_squares(values)
    df = (n_learners - 1) * (n_words - 1)
    assert len(split_sum_squares) == 216
    assert np.mean(split_sum_squares) == pytest.approx(
        df * squares["ms_error"] / n_seeds, rel=1e-12
    )
    assert np.mean(split_sum_squares) < 0.5 * df * squares["ms_pooled"] / n_seeds


def test_too_few_seeds_or_splits_are_refused() -> None:
    """Oracle: the stated contract. One seed cannot be halved, and an array needs its three
    axes. Zero splits is no null."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="two seeds"):
        split_null(np.zeros((3, 4, 1)), rng)
    with pytest.raises(ValueError, match=r"values\[L, W, S\]"):
        split_null(np.zeros((3, 4)), rng)
    with pytest.raises(ValueError, match="at least one split"):
        split_nulls(np.zeros((3, 4, 2)), 0, seed=1)
    with pytest.raises(ValueError, match="two seeds"):
        mean_squares(np.zeros((3, 4, 1)))


@pytest.mark.parametrize("shape", [(1, 6, 4), (5, 1, 4)])
def test_one_learner_or_one_word_is_refused(shape: tuple[int, int, int]) -> None:
    """Oracle: the stated contract. One learner, or one word, has no interaction: double
    centring leaves nothing. The refusal names the sizes it got. Without it the null of such
    an array is a matrix of zeros, which reads as "no noise", and the mean squares divide by
    zero degrees of freedom."""
    values = np.random.default_rng(13).normal(size=shape)
    got = "got {}, {} and {}".format(*shape)

    with pytest.raises(ValueError, match=got):
        split_null(values, np.random.default_rng(0))
    with pytest.raises(ValueError, match=got):
        mean_squares(values)


@pytest.mark.parametrize("shape", [(3, 4), (3, 4, 5, 6)])
def test_cell_means_takes_three_axes_only(shape: tuple[int, ...]) -> None:
    """Oracle: the stated contract. Seeds are the third axis of three. Without the refusal
    a four-axis array is averaged over its third axis and comes back as an array, with no
    error. `noise_matrix` goes through the same check."""
    values = np.zeros(shape)

    with pytest.raises(ValueError, match=r"values\[L, W, S\]"):
        cell_means(values)
    with pytest.raises(ValueError, match=r"values\[L, W, S\]"):
        noise_matrix(values)


# --------------------------------------------------------------------------
# 4.2 The seed-split null: its sum of squares is the noise sum of squares of H-hat
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("n_learners", "n_words", "n_arrays"), SHAPES)
@pytest.mark.parametrize("n_seeds", [6, 7])
def test_null_sum_squares_is_the_formula_under_independent_noise(
    n_learners: int, n_words: int, n_arrays: int, n_seeds: int
) -> None:
    """Outline 4.1: "under independent noise, its expected noise sum of squares is
    `(L - 1)(W - 1) sigma^2 / S`". Oracle: that formula. The measured noise sum of squares of
    `H-hat` (arrays with no `H`) and the sum of squares of a split null must both average to it, for
    an even and an odd `S`.

    A sum of squares is `sigma^2 / S` times a chi-square on `df = (L - 1)(W - 1)` degrees of
    freedom, so the standard error of a mean over `n` arrays is `expected * sqrt(2 / (df n))`.
    `sigma` is not 1, so `sigma` in place of `sigma^2` cannot pass. The tolerance is under 5%
    of the expectation: an odd `S` without its `sqrt(2m / S)` is 17% high and fails.
    """
    sigma = 1.7
    draws = _monte_carlo(
        n_arrays,
        31,
        lambda rng: simulate(n_learners, n_words, n_seeds, rng=rng, sigma=sigma).values,
    )

    df = (n_learners - 1) * (n_words - 1)
    expected = df * sigma**2 / n_seeds
    se = expected * math.sqrt(2.0 / (df * n_arrays))
    label = f"independent noise, {n_learners}x{n_words}, S={n_seeds}, n={n_arrays}"
    assert Z * se < 0.05 * expected
    assert (
        abs(_report(f"{label}, H-hat noise sum of squares", expected, draws["h_hat"].mean(), se))
        < Z
    )
    assert (
        abs(_report(f"{label}, split-null sum of squares", expected, draws["null"].mean(), se)) < Z
    )


@pytest.mark.parametrize(("n_learners", "n_words", "n_arrays"), SHAPES)
def test_run_shifts_leave_the_null_right_and_inflate_the_pooled_error(
    n_learners: int, n_words: int, n_arrays: int
) -> None:
    """Outline 4.3: pooled within-cell variance "includes run shifts that row-centering
    removes" and "overstated the noise sum of squares by 70%". Run variance is `0.7 sigma^2` here.

    Oracles, all analytic. A run shift is the same for every word of a run, so it never
    reaches `H-hat`: the noise sum of squares of `H-hat` and of the split null both stay at
    `(L - 1)(W - 1) sigma^2 / S`. `ms_error` expects `sigma^2` and `ms_pooled` expects
    `sigma^2 + run variance`, 70% more.

    Standard errors. `ms_error` is `sigma^2` times a chi-square over its `L (W-1)(S-1)`
    degrees of freedom. `W * ms_pooled = (W - 1) * ms_error + ms_run`, and `ms_run` is
    `(W * run variance + sigma^2)` times a chi-square over its `L (S-1)`, independent of
    `ms_error`. The tolerance on a ratio of two means adds their relative standard errors.
    """
    sigma, n_seeds = 1.3, 6
    run_variance = 0.7 * sigma**2
    draws = _monte_carlo(
        n_arrays,
        41,
        lambda rng: (
            simulate(
                n_learners, n_words, n_seeds, rng=rng, sigma=sigma, run_sd=math.sqrt(run_variance)
            ).values
        ),
    )

    df = (n_learners - 1) * (n_words - 1)
    expected = df * sigma**2 / n_seeds
    se = expected * math.sqrt(2.0 / (df * n_arrays))
    label = f"run shifts, {n_learners}x{n_words}, S={n_seeds}, n={n_arrays}"
    assert (
        abs(_report(f"{label}, H-hat noise sum of squares", expected, draws["h_hat"].mean(), se))
        < Z
    )
    assert (
        abs(_report(f"{label}, split-null sum of squares", expected, draws["null"].mean(), se)) < Z
    )

    df_error = n_learners * (n_words - 1) * (n_seeds - 1)
    df_run = n_learners * (n_seeds - 1)
    se_error = sigma**2 * math.sqrt(2.0 / (df_error * n_arrays))
    ms_run = n_words * run_variance + sigma**2
    pooled = sigma**2 + run_variance
    se_pooled = (
        math.sqrt(((n_words - 1) * sigma**2) ** 2 * 2.0 / df_error + ms_run**2 * 2.0 / df_run)
        / n_words
        / math.sqrt(n_arrays)
    )
    assert abs(_report(f"{label}, ms_error", sigma**2, draws["ms_error"].mean(), se_error)) < Z
    assert abs(_report(f"{label}, ms_pooled", pooled, draws["ms_pooled"].mean(), se_pooled)) < Z

    measured = draws["h_hat"].mean()
    by_pooled = df * draws["ms_pooled"].mean() / n_seeds / measured - 1.0
    by_error = df * draws["ms_error"].mean() / n_seeds / measured - 1.0
    se_by_pooled = 1.7 * (se_pooled / pooled + se / expected)
    se_by_error = se_error / sigma**2 + se / expected
    assert abs(_report(f"{label}, pooled overstatement", 0.7, by_pooled, se_by_pooled)) < Z
    assert abs(by_error) < Z * se_by_error
    print(f"{label}, run-adjusted overstatement: {by_error:+.4f} (MC SE {se_by_error:.2g})")


@pytest.mark.parametrize(
    ("n_learners", "n_words", "cluster_size", "n_arrays"),
    [
        pytest.param(8, 30, 5, 1000, id="8x30"),
        pytest.param(20, 200, 10, 1000, id="20x200", marks=pytest.mark.slow),
    ],
)
def test_clustered_noise_reaches_the_null_as_it_reaches_h_hat(
    n_learners: int, n_words: int, cluster_size: int, n_arrays: int
) -> None:
    """Outline 4.2: the null "carries the same noise covariance as H-hat", correlation
    between related words within a run included. Words of a cluster correlate at 0.6 here.

    Oracle: analytic, from the planted covariance (`_noise_sum_squares_moments`). Its mean has the
    closed form `(L - 1) sigma^2 ((W - 1) - rho (k - 1)) / S` for clusters of `k`. The
    measured noise sum of squares of `H-hat` and the split-null sum of squares must both average to
    it, and to each other: the paired gap has `sqrt(2)` times the standard error, since the two sums
    of squares of one array are independent.

    Control: the independent-noise formula sits further from the truth than the tolerance, so
    this test can tell the two apart."""
    sigma, rho, n_seeds = 1.2, 0.6, 6
    draws = _monte_carlo(
        n_arrays,
        51,
        lambda rng: simulate(
            n_learners, n_words, n_seeds, rng=rng, sigma=sigma, cluster_size=cluster_size,
            cluster_rho=rho,
        ).values,
    )  # fmt: skip

    cluster = np.arange(n_words) // cluster_size
    covariance = sigma**2 * np.where(cluster[:, None] == cluster[None, :], rho, 0.0)
    np.fill_diagonal(covariance, sigma**2)
    expected, sd = _noise_sum_squares_moments(n_learners, n_seeds, covariance)
    closed_form = (n_learners - 1) * sigma**2 * ((n_words - 1) - rho * (cluster_size - 1)) / n_seeds
    assert expected == pytest.approx(closed_form, rel=1e-12)

    se = sd / math.sqrt(n_arrays)
    label = f"clustered noise, {n_learners}x{n_words}, S={n_seeds}, n={n_arrays}"
    assert (
        abs(_report(f"{label}, H-hat noise sum of squares", expected, draws["h_hat"].mean(), se))
        < Z
    )
    assert (
        abs(_report(f"{label}, split-null sum of squares", expected, draws["null"].mean(), se)) < Z
    )
    gap = float((draws["null"] - draws["h_hat"]).mean())
    assert abs(_report(f"{label}, null minus H-hat", 0.0, gap, math.sqrt(2.0) * se)) < Z

    independent = (n_learners - 1) * (n_words - 1) * sigma**2 / n_seeds
    print(f"{label}, independent-noise formula would say {independent:.6g}")
    assert independent - expected > Z * se


def test_unequal_cell_variances_reach_the_null_as_they_reach_h_hat() -> None:
    """Outline 4.2: the null carries "unequal cell variances" too. Each cell's noise gets its
    own standard deviation, between 0.5 and 2, fixed across arrays.

    Oracle: analytic. Double centring is a projection `P`, so with independent noise of
    variance `v[l, w] / S` the noise sum of squares has mean `sum(diag(P) * v) / S`, which is
    `(1 - 1/L)(1 - 1/W) * sum(v) / S`, and variance `2 * sum(P_ij^2 v_i v_j) / S^2`."""
    n_learners, n_words, n_seeds, n_arrays = 8, 30, 6, 1000
    spread = np.random.default_rng(60).uniform(0.5, 2.0, size=(n_learners, n_words))

    def draw(rng: np.random.Generator) -> np.ndarray:
        sim = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=1.0)
        table = _planted(sim)[:, :, None]
        return table + spread[:, :, None] * (sim.values - table)

    draws = _monte_carlo(n_arrays, 61, draw)

    variance = spread**2 / n_seeds
    expected = (1 - 1 / n_learners) * (1 - 1 / n_words) * variance.sum()
    rows = (np.eye(n_learners) - 1 / n_learners) ** 2
    columns = (np.eye(n_words) - 1 / n_words) ** 2
    se = math.sqrt(2.0 * np.sum(variance * (rows @ variance @ columns)) / n_arrays)
    label = f"unequal cell variances, {n_learners}x{n_words}, S={n_seeds}, n={n_arrays}"
    assert (
        abs(_report(f"{label}, H-hat noise sum of squares", expected, draws["h_hat"].mean(), se))
        < Z
    )
    assert (
        abs(_report(f"{label}, split-null sum of squares", expected, draws["null"].mean(), se)) < Z
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_seeds", "n_arrays", "low", "high"),
    [(2, 1000, 0.25, 0.45), (4, 1000, 0.08, 0.17), (6, 3000, 0.066, 0.115), (24, 1000, 0.03, 0.09)],
)
def test_a_percentile_bar_from_the_null_is_too_easy_at_few_seeds(
    n_seeds: int, n_arrays: int, low: float, high: float
) -> None:
    """Outline 4.2 says the splits give "null distributions for the interaction sum of squares". The
    mean of that distribution is exact (tests above). This measures its tail.

    Oracle: a planted null. No `H` and independent noise, so each time the sum of squares of `H-hat`
    clears the 95th percentile of its own array's null sums of squares is a false alarm, and a true
    5% bar gives 0.05 within binomial error. Control: the F test is exact for these arrays
    and must sit at 0.05 on the very same ones.

    The bounds are measured, not derived. They hold the figures in the `split_nulls`
    docstring to the code: about 35% at 2 seeds, 12% at 4, 9% at 6 and 6% at 24. Up to 6
    seeds the lower bound is at least `Z` standard errors above 0.05, so "too easy" is a
    finding and not noise. At 24 seeds the bar must be within reach of 5%.
    """
    n_learners, n_words, n_splits = 8, 30, 200
    rng = np.random.default_rng(111)
    cleared, rejected = np.empty(n_arrays, dtype=bool), np.empty(n_arrays, dtype=bool)
    for i in range(n_arrays):
        values = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=1.0).values
        null_sum_squares = np.sum(split_nulls(values, n_splits, seed=i + 1) ** 2, axis=(1, 2))
        cleared[i] = sum_squares(double_centre(cell_means(values)).h) > np.percentile(
            null_sum_squares, 95.0
        )
        rejected[i] = mean_squares(values)["p_value"] < 0.05

    se = math.sqrt(0.05 * 0.95 / n_arrays)
    rate, f_rate = float(cleared.mean()), float(rejected.mean())
    print(
        f"\nno H, {n_learners}x{n_words}, S={n_seeds}, n={n_arrays}, {n_splits} splits: `H-hat` "
        f"clears the null's 95th percentile in {rate:.4f} of arrays, F rejects in {f_rate:.4f}, "
        f"binomial SE at 5% {se:.4f}"
    )
    assert abs(f_rate - 0.05) < Z * se
    if n_seeds <= 6:
        assert low > 0.05 + Z * se
    assert low < rate < high


# --------------------------------------------------------------------------
# 4.2 The stack split: the check that sharing a stack left nothing in common
# --------------------------------------------------------------------------


def test_stack_split_by_hand() -> None:
    """Outline 4.2, "The stack split". Oracle: hand computation, whole numbers throughout.

    Two learners, two words, four seeds. The first learner's stacks hold seeds `1 1 2 2`,
    and the second's alternate: `1 2 1 2`.

    First learner. Word 0 reads `1 3 5 7`: stack 1 averages 2 and stack 2 averages 6, so
    `D = (2 - 6) / 2 = -2`. Word 1 reads `2 2 0 0`: `D = (2 - 0) / 2 = 1`. Second learner.
    Word 0 reads `4 0 8 0`: stack 1, the first and third seeds, averages 6 and stack 2
    averages 0, so `D = 3`. Word 1 reads `1 5 1 9`: `D = (1 - 7) / 2 = -3`.

    `D = [[-2, 1], [3, -3]]` has grand mean -0.25, row means -0.5 and 0 and column means 0.5
    and -1. Double centred it is `[[-2.25, 2.25], [2.25, -2.25]]`, of sum of squares
    `4 * 2.25 ** 2 = 20.25`.

    Catches: the second learner halved by the place of its seeds. Its row of `D` would then
    read `(2 - 4) / 2` and `(3 - 5) / 2`, and the matrix would be 0.75 in size."""
    values = np.array(
        [[[1.0, 3.0, 5.0, 7.0], [2.0, 2.0, 0.0, 0.0]], [[4.0, 0.0, 8.0, 0.0], [1.0, 5.0, 1.0, 9.0]]]
    )
    stacks = np.array([[1, 1, 2, 2], [1, 2, 1, 2]])

    np.testing.assert_array_equal(stack_difference(values, stacks), [[-2.0, 1.0], [3.0, -3.0]])
    split = stack_split(values, stacks)
    np.testing.assert_array_equal(split, [[-2.25, 2.25], [2.25, -2.25]])
    assert sum_squares(split) == 20.25


@pytest.mark.parametrize("layout", ["alternating", "dealt", "four stacks", "four stacks, dealt"])
def test_the_stack_split_goes_by_each_seeds_stack_and_not_by_its_place(layout: str) -> None:
    """Oracle: a reference by loops, `_reference_stack_split`, which looks up the stack of
    every seed one seed at a time.

    No learner's stacks are two runs of neighbouring seeds here. They alternate, or are
    dealt at random with another deal for each learner, in two stacks and in four. With
    four, stacks 1 and 2 stand against stacks 3 and 4. The array holds a planted `H`, run
    shifts and noise.

    Controls. The matrix differs from the one that halves the seeds by their place, by far
    more than the tolerance, so a split that ignored the labels fails. And moving the seeds
    about, values and labels together, leaves the matrix where it was to rounding: the place
    of a seed carries nothing.

    Catches: `stack_split` cutting every learner's seeds into a first and a second half."""
    n_learners, n_words, n_seeds = 5, 9, 8
    rng = np.random.default_rng(31)
    h = rank_one(n_learners, n_words, 4.0, rng)
    values = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=1.1, run_sd=0.6, h=h).values
    by_place = stack_labels(n_learners, n_seeds, 4 if layout.startswith("four") else 2)
    if layout == "alternating":
        stacks = np.tile(np.arange(n_seeds) % 2 + 1, (n_learners, 1))
    elif layout == "four stacks":
        stacks = np.tile(np.arange(n_seeds) % 4 + 1, (n_learners, 1))
    else:
        stacks = rng.permuted(by_place, axis=1)
    assert len({tuple(row) for row in stacks.tolist()}) == (n_learners if "dealt" in layout else 1)

    split = stack_split(values, stacks)

    size = np.abs(values).max()
    np.testing.assert_allclose(
        split, _reference_stack_split(values, stacks), rtol=0, atol=1e-12 * size
    )
    assert np.abs(split.sum(axis=0)).max() < 1e-12 * size
    assert np.abs(split.sum(axis=1)).max() < 1e-12 * size
    assert np.abs(split - stack_split(values, by_place)).max() > 1e-2
    order = rng.permutation(n_seeds)
    np.testing.assert_allclose(
        stack_split(values[:, :, order], stacks[:, order]), split, rtol=0, atol=1e-12 * size
    )


def test_the_signal_cancels_in_the_stack_split_and_a_stack_effect_does_not() -> None:
    """Oracle: algebra, on planted arrays. Both stacks hold the same `mu + alpha + beta + H`,
    and a run shift is one amount for every word of a run, so with no word noise the stack
    split is zero to rounding, however large `H` and the run shifts are.

    A stack effect is the one thing it must keep. With nothing else in the array the stack
    split is, entry for entry, the double centring of half the difference of the two
    stacks' planted effects. Those are read back off the array itself: with no word noise
    and no run shift, a cell's value less the cell's mean over all seeds is the stack's
    effect less the mean of the two."""
    rng = np.random.default_rng(32)
    h = rank_one(6, 11, 5.0, rng)
    quiet = simulate(6, 11, 6, rng=rng, sigma=0.0, run_sd=2.0, h=h)
    assert sum_squares(double_centre(cell_means(quiet.values)).h) == pytest.approx(25.0, rel=1e-9)

    assert (
        np.abs(stack_split(quiet.values, quiet.stacks)).max() <= 1e-12 * np.abs(quiet.values).max()
    )

    marked = simulate(6, 11, 6, rng=rng, sigma=0.0, h=h, stack_sd=0.8)
    left = marked.values - marked.values.mean(axis=2, keepdims=True)
    assert np.ptp(left[:, :, :3], axis=2).max() < 1e-12, "a stack adds one amount to its seeds"
    half_difference = (left[:, :, 0] - left[:, :, 3]) / 2.0
    assert np.abs(half_difference).min() > 1e-6
    np.testing.assert_allclose(
        stack_split(marked.values, marked.stacks),
        _reference_double_centre(half_difference),
        rtol=0,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    ("layout", "held"),
    [
        ([1, 1, 1, 1, 1, 1], "all 6 of its seeds in one stack"),
        ([1, 1, 2, 2, 3, 3], "its 6 seeds in 3 stacks of 2, 2, 2"),
        ([1, 1, 1, 1, 2, 2], "its 6 seeds in 2 stacks of 4, 2"),
    ],
)
def test_stacks_that_cannot_be_halved_are_refused_and_the_refusal_says_why(
    layout: list[int], held: str
) -> None:
    """Oracle: the stated contract, checked at the raise site and word by word.

    Three learners of six seeds. The first and the last sit in two stacks of three. The
    second sits in one stack, or in three stacks of two, or in two stacks of unequal size.
    None of those can be halved, so the split is refused by the one check that looks at the
    layout (`_stack_signs`), for `stack_split` and for `stack_difference` alike. The message
    names the learner and what it holds, says what a split needs, says why one stack cannot
    be told from `H`, and names the setting that cures it.

    Controls: the same values with every learner in two stacks of three are split, and so
    are two stacks of one seed. Labels that are not one whole number for each learner and
    seed are a caller's slip and not a layout, so they raise `ValueError`."""
    values = simulate(3, 7, 6, rng=np.random.default_rng(33), sigma=1.0).values
    stacks = stack_labels(3, 6)
    stack_split(values, stacks)
    stack_split(values[:, :, :2], stack_labels(3, 2))
    stacks[1] = layout

    for split in (stack_split, stack_difference):
        with pytest.raises(LexlearnError, match="^the stacks cannot be set against each") as info:
            split(values, stacks)
        assert info.traceback[-1].name == "_stack_signs"
        message = str(info.value)
        assert f"learner 2 of 3 trained {held}. " in message
        assert "every learner needs an even number of stacks, all of one size" in message
        assert "in every seed alike and cannot be told from H at all" in message
        assert "Train every learner in an even number of stacks, `design.stacks`" in message

    with pytest.raises(ValueError, match=r"expected stacks\[L, S\] of whole numbers"):
        stack_split(values, stack_labels(3, 4))
    with pytest.raises(ValueError, match=r"expected stacks\[L, S\] of whole numbers"):
        stack_split(values, stack_labels(3, 6).astype(np.float64))


def test_permutation_p_by_hand() -> None:
    """Oracle: hand computation. Against draws of 1, 2, 3 and 4, an observed 3 is reached by
    two of them: `p = (1 + 2) / (1 + 4)`. An observed 5 is reached by none, and `p` is
    `1 / 5`, never 0. An observed 0 is reached by all four: `p = 1`.

    A tie counts for the null, and so does a draw that falls short of the observed value by
    rounding alone, one part in `1e14` here. A draw short by one part in a million does not.
    Counting runs over the first axis, so a row of observed values gets a row of p-values:
    against the columns `1 2 3` and `10 20 30`, a 2 is reached twice and a 31 never."""
    null = np.array([1.0, 2.0, 3.0, 4.0])

    assert permutation_p(null, 3.0) == 0.6
    assert permutation_p(null, 5.0) == 0.2
    assert permutation_p(null, 0.0) == 1.0
    assert permutation_p(np.array([3.0 * (1.0 - 1e-14)]), 3.0) == 1.0
    assert permutation_p(np.array([3.0 * (1.0 - 1e-6)]), 3.0) == 0.5
    table = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
    np.testing.assert_array_equal(permutation_p(table, np.array([2.0, 31.0])), [0.75, 0.25])


def test_with_two_seeds_every_split_is_the_stack_split() -> None:
    """Oracle: a count, by hand. With one seed to a stack a learner has one split and its
    mirror image, so a random split is the stack split with each learner's row given a sign
    of its own. Three learners have 8 sign patterns. A pattern and its mirror image give one
    matrix up to sign, so 4 sums of squares are all a null of this array can take, and the stack
    split's is one of the four.

    That is why two seeds can show no mark, and it is also where rounding would bite: the
    draws that repeat the stack split must count as ties. They do, to the last bit, because
    both go through one expression: of 200 draws every one equals one of the four sums of squares
    exactly, and those that repeat the stack split's are counted in its p."""
    values = simulate(3, 9, 2, rng=np.random.default_rng(35), sigma=1.0, stack_sd=2.0).values
    stacks = stack_labels(3, 2)

    observed = sum_squares(stack_split(values, stacks))
    null_sum_squares = np.sum(split_nulls(values, 200, seed=1) ** 2, axis=(1, 2))

    taken = np.unique(null_sum_squares)
    assert len(taken) == 4 and observed in taken.tolist()
    repeats = int((null_sum_squares == observed).sum())
    assert 20 < repeats < 80, "about a quarter of the draws repeat the stack split"
    larger = int((null_sum_squares > observed).sum())
    assert permutation_p(null_sum_squares, observed) == (1 + repeats + larger) / 201


@pytest.mark.slow
@pytest.mark.parametrize(
    "noise",
    [
        pytest.param({}, id="independent"),
        pytest.param({"run_sd": 1.0}, id="run shifts"),
        pytest.param({"cluster_size": 5, "cluster_rho": 0.6}, id="clustered words"),
    ],
)
def test_the_stack_split_p_has_its_size_when_no_stack_left_a_mark(noise: dict) -> None:
    """Outline 4.2: "If its noise sum of squares lies inside their distribution, stacking has
    left no mark". This is the instrument's control. No stack effect is planted, so every p at or
    under 0.05 is a false alarm.

    Oracle: exactness. With exchangeable seeds the stack split is one more even split, so
    its sum of squares and the 19 drawn are 20 values in no special order, and its sum of squares is
    the largest of them with chance `1 / 20`. `p <= 0.05` is that event: `(1 + c) / 20` is at most
    0.05 only when `c = 0`. So the share of arrays is 0.05, within the binomial standard error of
    1,000 arrays, 0.0069: between 0.022 and 0.078 at `Z` of them.

    A run shift and words that fluctuate together within a run are ordinary noise. They
    leave the seeds as exchangeable as they were, so each must leave the share where it is.
    Every array holds a planted `H`, which cancels in every split.

    Measured at four times the arrays and 99 splits before the bound was set: 0.050, 0.049
    and 0.056 for the three kinds of noise.

    Catches: a stack split centred otherwise than the nulls it is set against, which run
    shifts then inflate; and a stack split that is not on the nulls' scale."""
    n_learners, n_words, n_seeds, n_splits, n_arrays = 6, 30, 8, 19, 1000
    rng = np.random.default_rng(34)
    h = rank_one(n_learners, n_words, 3.0, rng)
    alarm = np.empty(n_arrays, dtype=bool)
    for i in range(n_arrays):
        sim = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=0.7, h=h, **noise)
        null_sum_squares = np.sum(split_nulls(sim.values, n_splits, seed=i + 1) ** 2, axis=(1, 2))
        alarm[i] = (
            permutation_p(null_sum_squares, sum_squares(stack_split(sim.values, sim.stacks)))
            <= 0.05
        )

    se = math.sqrt(0.05 * 0.95 / n_arrays)
    rate = float(alarm.mean())
    print(
        f"\nno stack effect, {noise or 'independent noise'}, {n_learners}x{n_words}, "
        f"S={n_seeds}, n={n_arrays}, {n_splits} splits: stack_split_p <= 0.05 in {rate:.4f} "
        f"of arrays, exact size 0.0500, binomial SE {se:.4f}"
    )
    assert abs(rate - 0.05) < Z * se


@pytest.mark.slow
def test_a_planted_stack_effect_shows_in_the_stack_split_by_the_formula() -> None:
    """Outline 4.2: the stack split "keeps it whole", where in a random split noise common
    to a stack "would largely cancel". Oracle: analytic, from a planted stack effect of
    standard deviation `sc` beside seed noise of `sigma = 0.7`, in two stacks of `S / 2`.

    * The stack split's cells are independent normal with variance `sc^2 / 2 + sigma^2 / S`,
      so its sum of squares is that times a chi-square on `df = (L - 1)(W - 1)`: the standard error
      of a mean over `n` arrays is the expectation times `sqrt(2 / (df n))`.
    * A random split's sum of squares expects `df (sc^2 / (2 (S - 1)) + sigma^2 / S)`, with the
      standard deviation of `_random_split_sum_squares_moments`.
    * So the gap between the two expects `df sc^2 (S - 2) / (2 (S - 1))`. The two sums of squares
      of one array are not independent, and the standard error of their gap is at most the
      sum of the two standard errors. In every cell with more than two seeds the formula's
      gap is more than `Z` of those from zero, so a split that kept nothing would fail.

    Three sizes of `sc` at 4 and at 12 seeds. And `sc = 0.6` at 2 seeds, where every split
    is the stack split: the gap is 0 and no mark can show.

    The p. `p <= 0.05` is the stack split's sum of squares above all 19 drawn. Its share of arrays
    must rise with `sc`, reach 0.8 at 4 seeds and 0.99 at 12 for the largest, and stay at
    the size of the test, under 0.05 plus `Z` binomial standard errors, at 2 seeds.
    Measured over 1,000 arrays a cell before these bounds were set: 0.13, 0.47 and 0.93 at
    4 seeds and 0.56, 1.00 and 1.00 at 12.

    Catches: `simulate` adding its stack effect to one seed of a stack and not to all, and
    a stack split with the wrong factor of one half."""
    n_learners, n_words, sigma, n_splits, n_arrays = 6, 30, 0.7, 19, 300
    df = (n_learners - 1) * (n_words - 1)
    power: dict[tuple[int, float], float] = {}
    print(
        f"\nplanted stack effect, {n_learners}x{n_words}, sigma={sigma}, n={n_arrays} a "
        f"cell, {n_splits} splits\n   S  sc     gap: formula  observed  SE(sum)   p<=0.05"
    )
    cells = [(4, 0.15), (4, 0.3), (4, 0.6), (12, 0.15), (12, 0.3), (12, 0.6), (2, 0.6)]
    for n_seeds, stack_sd in cells:
        rng = np.random.default_rng([36, n_seeds, int(100 * stack_sd)])
        of_stack, of_random, found = np.empty(n_arrays), np.empty(n_arrays), np.empty(n_arrays)
        for i in range(n_arrays):
            sim = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=sigma, stack_sd=stack_sd)
            null_sum_squares = np.sum(
                split_nulls(sim.values, n_splits, seed=i + 1) ** 2, axis=(1, 2)
            )
            of_stack[i] = sum_squares(stack_split(sim.values, sim.stacks))
            of_random[i] = null_sum_squares[0]
            found[i] = permutation_p(null_sum_squares, of_stack[i]) <= 0.05

        whole = df * (stack_sd**2 / 2 + sigma**2 / n_seeds)
        se_whole = whole * math.sqrt(2.0 / (df * n_arrays))
        cancelled, sd = _random_split_sum_squares_moments(
            n_learners, n_words, n_seeds, sigma, stack_sd
        )
        se_cancelled = sd / math.sqrt(n_arrays)
        gap = df * stack_sd**2 * (n_seeds - 2) / (2 * (n_seeds - 1))
        assert whole - cancelled == pytest.approx(gap, rel=1e-12, abs=1e-12)
        assert cancelled == pytest.approx(
            df * (stack_sd**2 / (2 * (n_seeds - 1)) + sigma**2 / n_seeds), rel=1e-12
        )

        observed = float(of_stack.mean() - of_random.mean())
        power[(n_seeds, stack_sd)] = float(found.mean())
        print(
            f"  {n_seeds:>2d}  {stack_sd:<5} {gap:11.3f} {observed:9.3f} "
            f"{se_whole + se_cancelled:8.3f}   {power[(n_seeds, stack_sd)]:.3f}"
        )
        assert abs(of_stack.mean() - whole) < Z * se_whole
        assert abs(of_random.mean() - cancelled) < Z * se_cancelled
        assert abs(observed - gap) < Z * (se_whole + se_cancelled)
        if n_seeds > 2:
            assert gap > Z * (se_whole + se_cancelled)

    assert power[(4, 0.15)] < power[(4, 0.3)] < power[(4, 0.6)] and power[(4, 0.6)] > 0.8
    assert power[(12, 0.15)] < power[(12, 0.3)] <= power[(12, 0.6)] and power[(12, 0.6)] > 0.99
    assert power[(2, 0.6)] < 0.05 + Z * math.sqrt(0.05 * 0.95 / n_arrays)


# --------------------------------------------------------------------------
# 4.3 How much of H is real
# --------------------------------------------------------------------------


def test_reliability_by_hand_and_unclipped() -> None:
    """Oracle: hand computation. `h` has sum of squares 10 and the two nulls have 2 and 4, so
    reliability is `1 - 3 / 10`. With `h` halved its sum of squares is 2.5 and reliability is
    `1 - 3 / 2.5 = -0.2`: below zero, and reported as it is."""
    h = math.sqrt(2.5) * np.array([[1.0, -1.0], [-1.0, 1.0]])
    nulls = np.stack([np.full((2, 2), math.sqrt(0.5)), np.ones((2, 2))])

    assert sum_squares(h) == pytest.approx(10.0)
    assert reliability(h, nulls) == pytest.approx(0.7, abs=1e-12)
    assert reliability(h / 2.0, nulls) == pytest.approx(-0.2, abs=1e-12)
    with pytest.raises(ValueError, match="sum of squares is zero"):
        reliability(np.zeros((2, 2)), nulls)


def test_reliability_tracks_one_minus_one_over_f() -> None:
    """Outline 4.3: `rho-hat` is about `1 - 1 / F`, with `F` on the run-adjusted error term.

    Oracle: the split identity. Over every split of one array the mean null sum of squares is
    exactly `(L - 1)(W - 1) * ms_error / S`, so the two agree up to the scatter of the 400
    splits drawn. Here the sample is the splits of one fixed array, so their own scatter is
    the standard error. The array has a planted `H`, run shifts, clustered noise and an odd
    `S`: the identity needs none of them absent.

    Control: an F on the pooled error term misses by far more than the tolerance."""
    rng = np.random.default_rng(71)
    h = rank_one(8, 30, 6.0, rng)
    values = simulate(
        8, 30, 7, rng=rng, sigma=1.0, run_sd=1.5, h=h, cluster_size=5, cluster_rho=0.6
    ).values
    h_hat = double_centre(cell_means(values)).h
    squares = mean_squares(values)

    nulls = split_nulls(values, 400, seed=5)
    estimate = reliability(h_hat, nulls)

    null_sum_squares = np.sum(nulls**2, axis=(1, 2))
    se = float(null_sum_squares.std(ddof=1)) / math.sqrt(400) / sum_squares(h_hat)
    by_f = 1.0 - 1.0 / squares["f"]
    assert abs(_report("reliability against 1 - 1/F", by_f, estimate, se)) < Z
    by_pooled_f = 1.0 - squares["ms_pooled"] / squares["ms_interaction"]
    assert abs(estimate - by_pooled_f) > 10 * Z * se


@pytest.mark.parametrize("share", [0.0, 0.5, 0.8])
def test_reliability_recovers_the_planted_share(share: float) -> None:
    """Outline 4.3: reliability is "the share of observed interaction variance that is true
    interaction". Oracle: a planted `H` whose sum of squares is `share / (1 - share)` times the
    expected noise sum of squares `(L - 1)(W - 1) sigma^2 / S`, so the true share is `share`. With
    no `H` it is 0. Run shifts are on: they must not move it.

    Tolerance, for the mean over 40 arrays. `rho-hat = 1 - N / X`. `X`, the sum of squares of
    `H-hat`, has variance `2 df (sigma^2 / S)^2 + 4 sum_squares(H) sigma^2 / S`. `N`, the mean
    null sum of squares, scatters as `ms_error` does, plus the scatter of the 100 splits drawn,
    which a chi-square bounds. A ratio of independent parts adds their relative variances. The mean
    of `1 / X` sits above `1 / mean(X)` by the relative variance of `X`, which is allowed for.

    With no `H` some estimates must fall below zero: a clipped reliability fails here."""
    n_learners, n_words, n_seeds, sigma = 12, 40, 6, 1.0
    n_arrays, n_splits = 40, 100
    df = (n_learners - 1) * (n_words - 1)
    noise = df * sigma**2 / n_seeds
    signal = share / (1.0 - share) * noise

    rng = np.random.default_rng(81)
    estimates = np.empty(n_arrays)
    for i in range(n_arrays):
        h = rank_one(n_learners, n_words, math.sqrt(signal), rng) if signal else None
        values = simulate(
            n_learners, n_words, n_seeds, rng=rng, sigma=sigma, run_sd=0.8, h=h
        ).values
        h_hat = double_centre(cell_means(values)).h
        estimates[i] = reliability(h_hat, split_nulls(values, n_splits, seed=i + 1))

    observed_cv2 = (2 * df * (sigma**2 / n_seeds) ** 2 + 4 * signal * sigma**2 / n_seeds) / (
        signal + noise
    ) ** 2
    null_cv2 = 2.0 / (n_learners * (n_words - 1) * (n_seeds - 1)) + (2.0 / df) / n_splits
    se = (1.0 - share) * math.sqrt((observed_cv2 + null_cv2) / n_arrays)
    bias = (1.0 - share) * observed_cv2
    z = _report(f"reliability, planted share {share}", share, float(estimates.mean()), se)
    assert abs(estimates.mean() - share) < Z * se + bias, z
    if share == 0.0:
        assert (estimates < 0.0).any()


# --------------------------------------------------------------------------
# The classical reference: mean squares, F, sigma, the Marchenko-Pastur edge
# --------------------------------------------------------------------------


def test_mean_squares_by_hand() -> None:
    """Oracle: hand computation on a 2 by 2 by 2 array.

    Cell means are `[[2, 5], [5, 2]]`, so `H-hat` is `+-1.5` with sum of squares 9 and
    `ms_interaction = 2 * 9 / 1`. Deviations from cell means are `+-1, +-3, 0, +-2`: sum of
    squares 28 over 4 gives `ms_pooled = 7`. Run means deviate from their learner's mean by
    `+-2` and `+-1`: `ms_run = 2 * 10 / 2`. Taking those out leaves `+-1` in all eight
    entries: `ms_error = 8 / 2`. An F of 4.5 on 1 and 2 degrees of freedom is a squared t on
    2, whose two-sided tail is `1 - sqrt(4.5 / 6.5)`."""
    values = np.array([[[1.0, 3.0], [2.0, 8.0]], [[5.0, 5.0], [0.0, 4.0]]])

    squares = mean_squares(values)

    assert set(squares) == {
        "ms_interaction", "ms_error", "ms_pooled", "ms_run", "var_run", "f", "df_interaction",
        "df_error", "p_value",
    }  # fmt: skip
    assert squares["ms_interaction"] == pytest.approx(18.0, rel=1e-12)
    assert squares["ms_error"] == pytest.approx(4.0, rel=1e-12)
    assert squares["ms_pooled"] == pytest.approx(7.0, rel=1e-12)
    assert squares["ms_run"] == pytest.approx(10.0, rel=1e-12)
    assert squares["var_run"] == pytest.approx(3.0, rel=1e-12)
    assert squares["f"] == pytest.approx(4.5, rel=1e-12)
    assert squares["df_interaction"] == 1.0
    assert squares["df_error"] == 2.0
    assert squares["p_value"] == pytest.approx(1.0 - math.sqrt(4.5 / 6.5), rel=1e-9)
    assert sigma_word(values) == pytest.approx(2.0, rel=1e-12)


def test_mean_squares_match_a_reference_by_loops() -> None:
    """Oracle: a reference written here, `_reference_mean_squares`. The error term is the
    word by seed interaction within each learner, so it is each learner's own word by seed
    table, double centred by loops and pooled. The p-value comes from the incomplete beta
    function, the F tail's closed form. The three sizes differ, so a swapped axis cannot
    pass.

    `var_run` is checked as what it means. The reference averages the covariance of every
    pair of words of a learner, and never forms `ms_run - ms_error`. It is positive here, so
    the floor at zero plays no part.

    Also the identity `W * ms_pooled = (W - 1) * ms_error + ms_run`."""
    n_learners, n_words, n_seeds = 3, 4, 5
    rng = np.random.default_rng(91)
    h = rank_one(n_learners, n_words, 3.0, rng)
    values = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=1.1, run_sd=0.7, h=h).values
    reference = _reference_mean_squares(values)
    assert reference["var_run"] > 0.0, "a floored var_run would not test the covariance"

    squares = mean_squares(values)

    assert set(squares) == set(reference)
    for key, value in reference.items():
        assert squares[key] == pytest.approx(value, rel=1e-10), key
    assert n_words * squares["ms_pooled"] == pytest.approx(
        (n_words - 1) * squares["ms_error"] + squares["ms_run"], rel=1e-12
    )


def test_var_run_is_floored_at_zero() -> None:
    """Oracle: hand computation on a 2 by 2 by 2 array whose two words move against each
    other within every run: `(1, -1)` and `(-1, 1)` for one learner, twice that for the
    other.

    Every cell mean and every run mean is 0, so `ms_run = 0` and `ms_error = (4 + 16) / 2`.
    The covariance of the two words over seeds is `-2` for one learner and `-8` for the
    other, a mean of `-5`, which is also `(0 - 10) / 2`. A variance is not negative, so
    `var_run` reads exactly 0. Whole numbers throughout, so every comparison is exact."""
    values = np.array([[[1.0, -1.0], [-1.0, 1.0]], [[2.0, -2.0], [-2.0, 2.0]]])
    assert _reference_mean_squares(values)["var_run"] == -5.0

    squares = mean_squares(values)

    assert squares["ms_run"] == 0.0 and squares["ms_error"] == 10.0
    assert squares["var_run"] == 0.0


def test_var_run_reads_related_words_as_a_run_shift() -> None:
    """The limit of `var_run`. Oracle: analytic, from the planted covariance.

    `var_run` is the mean covariance between two words of one run. Words in clusters of `k`
    that correlate at `rho`, with no run shift at all, have mean covariance
    `rho (k - 1) / (W - 1) sigma^2`. `var_run` averages to that, and is positive in nearly
    every array. A number that read run shifts alone would average zero, which is more than
    ten tolerances away. `ms_error` averages to `sigma^2` less the same amount.

    Standard errors, per array. `ms_run` is `sigma^2 (1 + (k - 1) rho)` times a chi-square
    over its `L (S - 1)` degrees of freedom. `ms_error` is independent of it, because the
    all-ones direction is an eigenvector of this covariance, and has variance
    `2 tr(Psi^2) / (L (S - 1)(W - 1)^2)`, with `Psi` the centred covariance.

    Control: the same sizes without the clusters. `(ms_run - ms_error) / W` then averages
    zero, so the clusters are what `var_run` read."""
    n_learners, n_words, n_seeds, n_arrays = 8, 30, 6, 400
    sigma, k, rho = 1.2, 5, 0.6
    df_run = n_learners * (n_seeds - 1)

    def draw(seed: int, **clusters: float) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(seed)
        out = {key: np.empty(n_arrays) for key in ("var_run", "ms_run", "ms_error")}
        for i in range(n_arrays):
            values = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=sigma, **clusters).values
            squares = mean_squares(values)
            for key in out:
                out[key][i] = squares[key]
        return out

    cluster = np.arange(n_words) // k
    covariance = sigma**2 * np.where(cluster[:, None] == cluster[None, :], rho, 0.0)
    np.fill_diagonal(covariance, sigma**2)
    centre = np.eye(n_words) - 1.0 / n_words
    psi = centre @ covariance @ centre
    expected = rho * (k - 1) / (n_words - 1) * sigma**2
    assert expected == pytest.approx(
        (covariance.sum() - np.trace(covariance)) / (n_words * (n_words - 1)), rel=1e-12
    )
    var_ms_run = 2.0 * (sigma**2 * (1 + (k - 1) * rho)) ** 2 / df_run
    var_ms_error = 2.0 * np.trace(psi @ psi) / (df_run * (n_words - 1) ** 2)
    se = math.sqrt((var_ms_run + var_ms_error) / n_arrays) / n_words
    se_error = math.sqrt(var_ms_error / n_arrays)

    clustered = draw(95, cluster_size=k, cluster_rho=rho)
    label = f"clusters and no run shift, {n_learners}x{n_words}, S={n_seeds}, n={n_arrays}"
    assert abs(_report(f"{label}, var_run", expected, clustered["var_run"].mean(), se)) < Z
    assert expected > 10 * Z * se
    assert (clustered["var_run"] > 0.0).mean() > 0.99
    below_sigma = sigma**2 - expected
    z = _report(f"{label}, ms_error", below_sigma, clustered["ms_error"].mean(), se_error)
    assert abs(z) < Z

    plain = draw(96)
    unfloored = (plain["ms_run"] - plain["ms_error"]) / n_words
    se_plain = sigma**2 * math.sqrt(2.0 / df_run + 2.0 / (df_run * (n_words - 1)))
    se_plain /= n_words * math.sqrt(n_arrays)
    assert abs(_report("no clusters, (ms_run - ms_error) / W", 0.0, unfloored.mean(), se_plain)) < Z


def _run_shifts_only(rng: np.random.Generator) -> np.ndarray:
    """A float array `(4, 12, 6)` near 14 whose replicates differ by a run shift and nothing
    else: a table of cells plus one draw per run, shared by all of the run's words."""
    return 14.0 + rng.normal(size=(4, 12, 1)) + rng.normal(size=(4, 1, 6))


@pytest.mark.parametrize("defect", ["float run shifts", "exact run shifts", "no difference"])
def test_mean_squares_refuses_an_array_with_no_word_noise(defect: str) -> None:
    """Oracle: a planted defect. With no word noise there is nothing to set the interaction
    against, and an F on that error term divides by rounding.

    * Replicates that differ by a run shift only, in floats. The error term is then not
      exactly zero: it is rounding, about `1e-31` of the mean squared value.
    * The same in exact arithmetic: whole numbers, with 4 words and 4 seeds, so every mean
      is exact and the error term is exactly zero.
    * Replicates that do not differ at all, in floats.

    The control is the next test: real noise far below the run shifts is not refused."""
    rng = np.random.default_rng(97)
    if defect == "float run shifts":
        values = _run_shifts_only(rng)
    elif defect == "exact run shifts":
        whole = rng.integers(0, 8, size=(3, 4, 1)) + rng.integers(0, 8, size=(3, 1, 4))
        values = whole.astype(np.float64)
    else:
        values = np.repeat(_run_shifts_only(rng)[:, :, :1], 6, axis=2)

    with pytest.raises(ValueError, match="nothing beyond a run shift"):
        mean_squares(values)
    with pytest.raises(ValueError, match="nothing beyond a run shift"):
        sigma_word(values)


def test_word_noise_far_below_the_run_shifts_is_measured_not_refused() -> None:
    """Oracle: the planted variance. Word noise a millionth the size of the run shifts is
    real noise, not rounding. `ms_error` is its variance, `1e-12`, within the error of a
    chi-square on `L (W - 1)(S - 1) = 220` degrees of freedom, and the run shifts stay out
    of it. So the refusal above does not fire on small noise, only on none."""
    rng = np.random.default_rng(97)
    values = _run_shifts_only(rng)
    values = values + 1e-6 * rng.normal(size=values.shape)

    squares = mean_squares(values)

    se = 1e-12 * math.sqrt(2.0 / (4 * 11 * 5))
    assert abs(_report("ms_error of tiny word noise", 1e-12, squares["ms_error"], se)) < Z
    assert squares["ms_pooled"] > 0.1


def test_the_run_adjusted_f_is_calibrated_and_a_pooled_f_is_not() -> None:
    """Outline 4.3: the F "needs the run-adjusted error term".

    Oracle: the F distribution. With no `H`, independent normal word noise and any run
    shifts, the p-value is uniform: 5% of arrays fall under 0.05 and the mean p is one half.
    Binomial and uniform standard errors over 2,000 arrays.

    Control: the same F on the pooled within-cell variance rejects far too rarely, because
    its error term holds run shifts that `H-hat` does not.

    The run variance comes back too: `var_run` averages to the planted 0.7. `ms_run` is
    `(W * 0.7 + 1)` times a chi-square over its `L (S - 1)` degrees of freedom."""
    from scipy import stats

    n_learners, n_words, n_seeds, n_arrays = 5, 8, 4, 2000
    rng = np.random.default_rng(92)
    p_value, p_pooled, var_run = np.empty(n_arrays), np.empty(n_arrays), np.empty(n_arrays)
    for i in range(n_arrays):
        values = simulate(
            n_learners, n_words, n_seeds, rng=rng, sigma=1.0, run_sd=math.sqrt(0.7)
        ).values
        squares = mean_squares(values)
        p_value[i], var_run[i] = squares["p_value"], squares["var_run"]
        p_pooled[i] = stats.f.sf(
            squares["ms_interaction"] / squares["ms_pooled"],
            squares["df_interaction"],
            n_learners * n_words * (n_seeds - 1),
        )

    se_rate = math.sqrt(0.05 * 0.95 / n_arrays)
    rate, pooled_rate = float((p_value < 0.05).mean()), float((p_pooled < 0.05).mean())
    assert abs(_report("run-adjusted F, rejection rate at 5%", 0.05, rate, se_rate)) < Z
    assert abs(p_value.mean() - 0.5) < Z * math.sqrt(1.0 / 12.0 / n_arrays)
    print(f"pooled F, rejection rate at 5%: {pooled_rate:.4f}")
    assert pooled_rate < 0.05 - Z * se_rate

    ms_run = n_words * 0.7 + 1.0
    se_run = ms_run * math.sqrt(2.0 / (n_learners * (n_seeds - 1))) / n_words / math.sqrt(n_arrays)
    assert abs(_report("var_run", 0.7, float(var_run.mean()), se_run)) < Z


def test_the_f_p_value_is_wrong_under_clustered_noise() -> None:
    """Outline 4.3: the F's "p-value assumes independent noise".

    Oracle: a planted null. No `H`, and words of a cluster correlate at 0.6 within a run. A
    calibrated test rejects 5% of such arrays. The F rejects far more: related words leave
    fewer effective degrees of freedom than it is given. This is why it is a reference only.
    Binomial standard error over 1,000 arrays."""
    n_arrays = 1000
    rng = np.random.default_rng(94)
    p_value = np.empty(n_arrays)
    for i in range(n_arrays):
        values = simulate(8, 30, 6, rng=rng, sigma=1.0, cluster_size=5, cluster_rho=0.6).values
        p_value[i] = mean_squares(values)["p_value"]

    rate = float((p_value < 0.05).mean())
    se = math.sqrt(0.05 * 0.95 / n_arrays)
    print(f"\nF under clustered noise, no H: rejects at 5% in {rate:.4f} (binomial SE {se:.4f})")
    assert rate > 0.05 + Z * se


def test_sigma_word_is_the_word_noise_without_the_run_shifts() -> None:
    """Oracle: the planted `sigma`, 1.7, under run shifts of standard deviation 3. The square
    root of a chi-square over `df` has relative standard deviation `1 / sqrt(2 df)`, with
    `df = L (W - 1)(S - 1)`.

    Control: the plain standard deviation over a cell's seeds would report
    `sqrt(1.7^2 + 3^2)`, twice as much."""
    values = simulate(6, 40, 8, rng=np.random.default_rng(93), sigma=1.7, run_sd=3.0).values

    estimate = sigma_word(values)

    se = 1.7 / math.sqrt(2 * 6 * 39 * 7)
    assert abs(_report("sigma_word", 1.7, estimate, se)) < Z
    assert estimate == math.sqrt(mean_squares(values)["ms_error"])
    assert math.sqrt(mean_squares(values)["ms_pooled"]) > 3.0


def test_mp_edge_by_hand_and_against_d_star() -> None:
    """Oracle: hand computation, `(2 / sqrt(4)) * (sqrt(4) + sqrt(9)) = 5`. And algebra
    against `design.detection_threshold`, written by another hand: on a square array the edge
    is exactly `2 d*`, and by the inequality of the two means it is at least that on any."""
    assert mp_edge(2.0, 4, 5, 10) == pytest.approx(5.0, rel=1e-12)
    assert mp_edge(1.3, 7, 12, 12) == pytest.approx(
        2.0 * detection_threshold(1.3, 7, 12, 12), rel=1e-12
    )
    assert mp_edge(1.3, 7, 20, 200) > 2.0 * detection_threshold(1.3, 7, 20, 200)
    with pytest.raises(ValueError, match="two learners"):
        mp_edge(1.0, 4, 1, 10)


# --------------------------------------------------------------------------
# 4.4 Structure that mimics interaction
# --------------------------------------------------------------------------


def test_tukey_share_by_hand() -> None:
    """Oracle: hand computation. With unit vectors `a`, `b` along the main effects and `c`
    centred and uncorrelated with `b`, the table `3 a b^T + 4 a c^T` has sum of squares 25, of which
    9 lies along `alpha x beta`: a share of 0.36. The first term alone gives 1 and the second
    alone gives 0."""
    alpha = np.array([2.0, -2.0])
    beta = np.array([3.0, 0.0, -3.0])
    a = alpha / np.linalg.norm(alpha)
    b = beta / np.linalg.norm(beta)
    c = np.array([1.0, -2.0, 1.0]) / math.sqrt(6.0)
    assert abs(float(b @ c)) < 1e-15

    def share(h: np.ndarray) -> float:
        return tukey_share(Decomposition(mu=0.0, alpha=alpha, beta=beta, h=h))

    assert share(3.0 * np.outer(a, b) + 4.0 * np.outer(a, c)) == pytest.approx(0.36, rel=1e-12)
    assert share(3.0 * np.outer(a, b)) == pytest.approx(1.0, rel=1e-12)
    assert share(4.0 * np.outer(a, c)) == pytest.approx(0.0, abs=1e-12)
    with pytest.raises(ValueError, match="undefined"):
        share(np.zeros((2, 3)))


@pytest.mark.parametrize("flat", ["alpha", "beta"])
def test_tukey_share_needs_both_main_effects(flat: str) -> None:
    """Oracle: the stated contract. With one main effect zero everywhere there is no
    `alpha x beta` direction, so the share is undefined and says so. The interaction is not
    zero here, so only the main effect can be what is refused."""
    alpha = np.zeros(2) if flat == "alpha" else np.array([2.0, -2.0])
    beta = np.zeros(3) if flat == "beta" else np.array([3.0, 0.0, -3.0])
    h = np.array([[1.0, -2.0, 1.0], [-1.0, 2.0, -1.0]])

    with pytest.raises(ValueError, match="undefined"):
        tukey_share(Decomposition(mu=0.0, alpha=alpha, beta=beta, h=h))


@pytest.mark.parametrize("flat", ["alpha", "h"])
def test_tukey_share_refuses_a_part_that_is_only_rounding(flat: str) -> None:
    """Oracle: a planted defect, in floats. A table built with no interaction does not double
    centre to exact zeros: `h` comes back as rounding, near `1e-15` of the table's size. A
    share along that is a ratio of rounding errors, so it is refused like an exact zero.

    A table built with no learner effect has row means that differ by rounding too. There
    `double_centre` returns `alpha` as exact zeros, as it must for the `level` look, and the
    share is refused all the same. The precondition says the rows really differ by rounding,
    so the zeros are the snap's and not the table's. Built by hand with those rounding row
    means as its `alpha`, the decomposition is refused too: `tukey_share` holds the bar
    itself and does not lean on the snap.

    Control: the same table with the missing part put in gives the share of the reference
    by loops, and no error."""
    rng = np.random.default_rng(14)
    twist = rank_one(6, 20, 3.0, rng)
    if flat == "alpha":
        table = simulate(6, 20, 2, rng=rng, sigma=0.0, mu=14.0, alpha_sd=0.0, h=twist).values
        put_in = np.linspace(-1.0, 1.0, 6)[:, None, None]
    else:
        table = simulate(6, 20, 2, rng=rng, sigma=0.0, mu=14.0).values
        put_in = twist[:, :, None]
    cells = cell_means(table)
    parts = double_centre(cells)
    if flat == "alpha":
        rows = cells.mean(axis=1) - cells.mean()
        assert 0.0 < np.abs(rows).max() < 1e-12, "the rows must differ by rounding, not be equal"
        assert (parts.alpha == 0.0).all()
        by_hand = Decomposition(mu=parts.mu, alpha=rows, beta=parts.beta, h=parts.h)
        with pytest.raises(ValueError, match="undefined"):
            tukey_share(by_hand)
    else:
        assert 0.0 < np.abs(parts.h).max() < 1e-12, "the part must be rounding, not an exact zero"

    with pytest.raises(ValueError, match="undefined"):
        tukey_share(parts)
    whole = cell_means(table + put_in)
    assert tukey_share(double_centre(whole)) == pytest.approx(
        _reference_tukey_share(whole), rel=1e-9
    )


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_tukey_share_flags_a_product_on_the_raw_scale_only(seed: int) -> None:
    """Outline 4.4. Oracle: a planted pure product, `speed * difficulty * noise`, with no
    interaction at all. On the raw scale double centring leaves the centred product, which
    lies along `alpha x beta`: a share above 0.9. On the log scale the product is a sum,
    `H-hat` is noise, and one direction among `(L - 1)(W - 1) = 531` holds about `1 / 531`
    of it: a share below 0.1."""
    sim = simulate_multiplicative(10, 60, 48, rng=np.random.default_rng(seed))

    raw = tukey_share(double_centre(cell_means(sim.values)))
    log = tukey_share(double_centre(cell_means(np.log2(sim.values))))

    print(f"\nmultiplicative array, seed {seed}: tukey_share raw {raw:.4f}, log2 {log:.5f}")
    assert raw > 0.9
    assert log < 0.1


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_tukey_share_flags_a_sum_on_the_log_scale_only(seed: int) -> None:
    """Outline 4.4, the mirror artifact: "If the true process is additive, taking logs
    distorts it into a sum-inside-a-log that centering cannot fully remove".

    Oracle: a planted pure sum on the raw scale, `mean + learner + word + noise`, with no
    interaction at all. Main effects are 7.5% and 15% of the mean and the noise is 4%.

    Raw scale. `H-hat` is noise, and one direction among `(L - 1)(W - 1) = 531` holds about
    `1 / 531` of it: a share below 0.1. Its reliability is zero within `Z` standard errors:
    the noise sum of squares is a chi-square on 531 degrees of freedom, and the mean null sum of
    squares scatters as in `test_reliability_recovers_the_planted_share`.

    Log scale. The first term double centring cannot remove from `log(mean + a + b)` is
    `-a b / mean^2`, which lies along `alpha x beta`: a share above 0.5.

    The share is read against reliability on the same scale. On the log scale the artifact
    is all of the true interaction, so the two agree: within 0.15 here. Over 20 seeds the
    widest gap measured was 0.042."""
    n_learners, n_words, n_seeds, n_splits = 10, 60, 48, 100
    sim = simulate(
        n_learners, n_words, n_seeds, rng=np.random.default_rng(seed), sigma=150.0, mu=4000.0,
        alpha_sd=300.0, beta_sd=600.0,
    )  # fmt: skip
    assert sim.values.min() > 0.0, "an acquisition point is positive, or it has no log"

    def read(values: np.ndarray) -> tuple[float, float]:
        parts = double_centre(cell_means(values))
        return tukey_share(parts), reliability(parts.h, split_nulls(values, n_splits, seed=3))

    raw, raw_reliability = read(sim.values)
    log, log_reliability = read(np.log2(sim.values))

    print(
        f"\nadditive array, seed {seed}: tukey_share raw {raw:.4f}, log2 {log:.4f}; "
        f"reliability raw {raw_reliability:+.4f}, log2 {log_reliability:.4f}"
    )
    df = (n_learners - 1) * (n_words - 1)
    cv2 = 2.0 / df + 2.0 / (n_learners * (n_words - 1) * (n_seeds - 1)) + (2.0 / df) / n_splits
    assert raw < 0.1
    assert abs(raw_reliability) < Z * math.sqrt(cv2) + 2.0 / df
    assert log > 0.5
    assert abs(log - log_reliability) < 0.15


def test_a_sum_seen_through_the_log_is_high_but_not_one() -> None:
    """Oracle: analytic, to first order. `log(m + a + b)` is
    `log m + (a + b) / m - (a + b)^2 / (2 m^2) + ...`. The squares of `a` and of `b` are
    main effects. The cross term `-a b / m^2` is the first thing double centring cannot
    remove, and it is exactly `alpha x beta`. So with no noise and main effects of 1% and 2%
    of the mean the log share is 1 up to the next order: above 0.999.

    The later orders do not lie along `alpha x beta`, so the share falls as the effects
    grow. At 10% and 20% of the mean it is high and clearly under 1: between 0.9 and 0.995.
    Measured over 10 draws: 0.952 to 0.981. A product on the raw scale has no such gap: it
    reads 1 to rounding in `test_noise_dilutes_the_tukey_share`."""

    def log_share(alpha_sd: float, beta_sd: float) -> float:
        rng = np.random.default_rng(7)
        sim = simulate(10, 60, 2, rng=rng, sigma=0.0, mu=1.0, alpha_sd=alpha_sd, beta_sd=beta_sd)
        assert sim.values.min() > 0.0
        return tukey_share(double_centre(cell_means(np.log2(sim.values))))

    small, large = log_share(0.01, 0.02), log_share(0.10, 0.20)
    print(
        f"\nnoiseless sum, log2 tukey_share: effects 1% and 2% {small:.5f}, 10% and 20% {large:.4f}"
    )
    assert small > 0.999
    assert 0.9 < large < 0.995


def test_noise_dilutes_the_tukey_share() -> None:
    """Oracle: a planted product, with and without noise. The share is of the observed
    sum of squares, and noise does not lie along `alpha x beta`. So a noiseless product reads 1 to
    rounding, and the same speeds and difficulties under noise read lower the fewer the
    seeds. The generator draws them before the noise, so one seed fixes them at every `S`.

    This is why the raw-scale check above runs at 48 seeds: at 12, this array is a pure
    product and still reads under 0.9."""

    def raw_share(n_seeds: int, sigma_log: float) -> float:
        rng = np.random.default_rng(1)
        sim = simulate_multiplicative(10, 60, n_seeds, rng=rng, sigma_log=sigma_log)
        return tukey_share(double_centre(cell_means(sim.values)))

    assert raw_share(3, 0.0) == pytest.approx(1.0, abs=1e-12)
    few, some, many = raw_share(12, 0.1), raw_share(48, 0.1), raw_share(192, 0.1)
    print(f"\npure product, raw tukey_share at S = 12, 48, 192: {few:.4f}, {some:.4f}, {many:.4f}")
    assert few < 0.9 < some < many
    assert many > 0.99


# --------------------------------------------------------------------------
# From the tables to the array
# --------------------------------------------------------------------------

CONFIGS = ("zeta", "alpha", "mid")  # first appearance in `runs`, on purpose not sorted
WORDS = ("pear", "apple", "kiwi", "fig")  # as the rows hold them, on purpose not sorted
SEEDS = {"zeta": (3, 11), "alpha": (1, 2), "mid": (5, 40)}  # ascending, differing by config


def _stored() -> np.ndarray:
    """A log2 array `(3, 4, 2)` with a different value in every cell: eighths from 9 up, so
    two to each of them is exact. Axis 1 follows `WORDS` as given, not sorted."""
    return 9.0 + np.arange(24, dtype=np.float64).reshape(3, 4, 2) / 8.0


def _tables(stored: np.ndarray):
    """`acquisition` and `runs` frames holding `stored`, in their schemas, rows out of order.

    `runs` lists each configuration's largest seed first, so first appearance fixes the
    configuration order while the seeds arrive descending. `acquisition` is shuffled."""
    import pandas as pd

    runs, cells = [], []
    for position in (1, 0):
        for learner, config in enumerate(CONFIGS):
            seed = SEEDS[config][position]
            run_id = f"{config}-s{seed:04d}"
            runs.append(
                {
                    "run_id": run_id, "config": config, "seed": seed,
                    "stack_id": f"{config}-k{position + 1:02d}",
                    "status": "ended", "ended": True,
                    "examples_seen": 4096, "n_checkpoints": 20, "core_read_at": 2048,
                    "holdout_accuracy": 0.9, "n_forgotten": 0, "wall_seconds": 1.0,
                }
            )  # fmt: skip
            for word_index, word in enumerate(WORDS):
                acquisition_point = stored[learner, word_index, position]
                cells.append(
                    {
                        "run_id": run_id, "config": config, "seed": seed, "word": word,
                        "acquisition_point": acquisition_point, "first_correct": acquisition_point,
                        "flips": 1, "forgotten": False,
                    }
                )  # fmt: skip

    def typed(rows: list[dict], table: str):
        frame = pd.DataFrame(rows)
        frame = frame.astype({spec.name: spec.dtype for spec in schemas.SCHEMAS[table]})
        return schemas.validate(frame, table)

    acquisition = typed(cells, "acquisition").sample(frac=1.0, random_state=11)
    return acquisition.reset_index(drop=True), typed(runs, "runs")


def test_load_array_orders_the_axes_and_takes_both_scales() -> None:
    """Oracle: a planted array with a different value in every cell, read back cell by cell.
    Configurations come in order of first appearance in `runs`, words sorted, and each
    configuration's seeds ascending, whatever order the rows are in. Compared exactly: the
    values are stored, not computed, and the raw cells checked by hand are whole powers of
    two.

    Then the same tables with rows filtered and reversed, so the frames' index labels differ
    from row positions: a loader that reads positions from labels puts values in wrong cells.
    """
    stored = _stored()
    acquisition, runs = _tables(stored)
    arriving = tuple(dict.fromkeys(acquisition["word"].tolist()))
    assert arriving != tuple(sorted(arriving)), "the rows arrive sorted, so sorting is untested"
    assert runs.groupby("config")["seed"].apply(lambda seeds: seeds.is_monotonic_decreasing).all()

    log2 = load_array(acquisition, runs, "log2")
    raw = load_array(acquisition, runs, "raw")

    assert log2.configs == raw.configs == CONFIGS
    assert log2.words == raw.words == ("apple", "fig", "kiwi", "pear")
    assert (log2.scale, raw.scale) == ("log2", "raw")
    by_sorted_word = stored[:, [WORDS.index(word) for word in log2.words], :]
    assert log2.values.dtype == np.float64 and log2.values.shape == (3, 4, 2)
    np.testing.assert_array_equal(log2.values, by_sorted_word)
    np.testing.assert_array_equal(raw.values, 2.0**by_sorted_word)
    assert log2.values[0, 3, 0] == 9.0 and raw.values[0, 3, 0] == 512.0  # zeta, pear, seed 3
    assert log2.values[1, 3, 0] == 10.0 and raw.values[1, 3, 0] == 1024.0  # alpha, pear, seed 1
    assert log2.values[2, 1, 1] == 9.0 + 23 / 8  # mid, fig, seed 40

    without_kiwi = acquisition.loc[acquisition["word"] != "kiwi"]
    flipped = load_array(without_kiwi, runs.iloc[::-1], "log2")
    assert flipped.configs == ("mid", "alpha", "zeta")
    assert flipped.words == ("apple", "fig", "pear")
    np.testing.assert_array_equal(flipped.values, stored[::-1][:, [1, 3, 0], :])


def test_load_array_takes_each_runs_stack_from_the_runs_table() -> None:
    """Oracle: a planted layout, read back exactly, and a stack split known by hand.

    Three configurations of four seeds, written by hand, the rows of both tables shuffled.
    No layout here is two runs of neighbouring seeds with the first run named first:

    * `zeta`, seeds 3, 11, 12 and 20: the stacks alternate, and the stack that holds the
      lowest seed is the one named `k02`. Numbered by lowest seed: `1 2 1 2`.
    * `alpha`, seeds 1, 2, 3 and 4: `k01 k01 k02 k02`, the design's own layout: `1 1 2 2`.
    * `mid`, seeds 5, 40, 41 and 77: `k01 k02 k02 k01`: `1 2 2 1`.

    Every acquisition point is 9 in the stack that holds its configuration's lowest seed
    and 10 in the other. So one stack against the other is `(9 - 10) / 2` in every cell,
    exactly, when each run is put in the stack its own row names, on both scales' arrays. On
    `level` the two words tie in every run, so the split is 0 there, and the stacks are
    still checked.

    Catches: a loader that cuts a configuration's sorted seeds into a first and a second
    half, whatever the table says (it reads `zeta` and `mid` as `1 1 2 2`, and their halves
    then cancel to 0); and one that numbers the stacks by sorting their names (`zeta` comes
    out as `2 1 2 1`, and the split changes sign)."""
    import pandas as pd

    layout = {
        "zeta": {3: "zeta-k02", 11: "zeta-k01", 12: "zeta-k02", 20: "zeta-k01"},
        "alpha": {1: "alpha-k01", 2: "alpha-k01", 3: "alpha-k02", 4: "alpha-k02"},
        "mid": {5: "mid-k01", 40: "mid-k02", 41: "mid-k02", 77: "mid-k01"},
    }
    runs, cells = [], []
    for config, stack_of in layout.items():
        first = stack_of[min(stack_of)]
        for seed, stack_id in stack_of.items():
            run_id = f"{config}-s{seed:04d}"
            runs.append(
                {
                    "run_id": run_id, "config": config, "seed": seed, "stack_id": stack_id,
                    "status": "ended", "ended": True,
                    "examples_seen": 4096, "n_checkpoints": 20, "core_read_at": 2048,
                    "holdout_accuracy": 0.9, "n_forgotten": 0, "wall_seconds": 1.0,
                }
            )  # fmt: skip
            for word in ("pear", "apple"):
                point = 9.0 if stack_id == first else 10.0
                cells.append(
                    {
                        "run_id": run_id, "config": config, "seed": seed, "word": word,
                        "acquisition_point": point, "first_correct": point,
                        "flips": 1, "forgotten": False,
                    }
                )  # fmt: skip

    def typed(rows: list[dict], table: str):
        frame = pd.DataFrame(rows)
        frame = frame.astype({spec.name: spec.dtype for spec in schemas.SCHEMAS[table]})
        return schemas.validate(frame, table).sample(frac=1.0, random_state=5)

    acquisition, table = typed(cells, "acquisition"), typed(runs, "runs")
    seeds_as_listed = table.groupby("config", sort=False)["seed"].apply(list)
    assert not any(seeds == sorted(seeds) for seeds in seeds_as_listed), "rows arrive in order"

    expected = {"zeta": [1, 2, 1, 2], "alpha": [1, 1, 2, 2], "mid": [1, 2, 2, 1]}
    for scale in schemas.SCALES:
        array = load_array(acquisition, table, scale)
        assert array.stacks.shape == (3, 4) and array.stacks.dtype.kind == "i"
        assert {
            config: array.stacks[row].tolist() for row, config in enumerate(array.configs)
        } == expected
        apart = {"log2": -0.5, "raw": (2.0**9 - 2.0**10) / 2.0, "level": 0.0}[scale]
        np.testing.assert_array_equal(
            stack_difference(array.values, array.stacks), np.full((3, 2), apart)
        )


def test_load_array_refuses_a_run_that_has_not_ended() -> None:
    """Oracle: a planted defect. One run marked not ended is refused, by name, with the
    instruction to give it more training, the key that allows it, and not to drop it. Its
    cells are all finite, so nothing else would stop it. It is refused first: an array that
    also has a hole still gets this message."""
    acquisition, runs = _tables(_stored())
    runs.loc[runs["run_id"] == "alpha-s0002", "ended"] = False
    runs.loc[runs["run_id"] == "alpha-s0002", "status"] = "capped"  # as a capped run's row reads

    with pytest.raises(LexlearnError, match=r"1 of 6 runs have not ended: alpha-s0002") as info:
        load_array(acquisition, runs, "log2")
    assert "Give them more training" in str(info.value) and "Never drop" in str(info.value)
    assert "extension.max_examples" in str(info.value)

    holed = acquisition.drop(index=0)
    with pytest.raises(LexlearnError, match="have not ended"):
        load_array(holed, runs, "log2")


def test_load_array_names_a_diverged_run_first_and_says_to_retune_the_schedule() -> None:
    """Oracle: planted defects, and the words and the order of the one refusal.

    A run that diverged is one whose training loss or a weight stopped being a finite
    number. Its cells are all finite here, so nothing else would stop it. It is refused by
    name with its own instruction: retune the learning schedule for every learner, train
    every run again, never replace the seed, never drop the run. It is not told to raise
    the cap, which is the capped run's cure and does nothing for it.

    With a capped run in the same table the one refusal names both, each kind with its own
    runs and its own cure, and the diverged run comes first: its cure trains every run
    again, the capped one among them. The capped part is word for word what a table with
    no diverged run is told.

    The two columns that say how a run stopped can disagree in a table written by hand, and
    neither disagreement lets a run through: a row whose `status` is `diverged` is refused
    as diverged whatever `ended` says, and a row whose `status` is `capped` or whose
    `ended` is false is refused as not ended.

    Catches: every run that has not ended given the capped run's message, so that a
    diverged run is told to raise the cap."""
    acquisition, runs = _tables(_stored())
    load_array(acquisition, runs, "log2")
    blown = runs["run_id"] == "mid-s0040"
    runs.loc[blown, "ended"] = False
    runs.loc[blown, "status"] = "diverged"

    with pytest.raises(LexlearnError, match=r"^1 of 6 runs diverged: mid-s0040\. ") as info:
        load_array(acquisition, runs, "log2")
    alone = str(info.value)
    assert "stopped being a finite number" in alone
    assert "Retune the learning schedule (`schedule`) for every learner" in alone
    assert "train every run again with `lexlearn train --force`" in alone
    assert "Never replace the seed and never drop the run" in alone
    assert "have not ended" not in alone and "extension.max_examples" not in alone

    capped = runs["run_id"] == "alpha-s0002"
    runs.loc[capped, "ended"] = False
    runs.loc[capped, "status"] = "capped"
    with pytest.raises(LexlearnError) as info:
        load_array(acquisition, runs, "log2")
    both = str(info.value)
    runs.loc[blown, "ended"] = True
    runs.loc[blown, "status"] = "ended"
    with pytest.raises(LexlearnError) as info:
        load_array(acquisition, runs, "log2")
    only_capped = str(info.value)
    assert only_capped.startswith("1 of 6 runs have not ended: alpha-s0002. ")
    assert "diverged" not in only_capped and "Retune" not in only_capped
    assert both == f"{alone}. {only_capped}"

    for status, ended, refusal in [
        ("diverged", True, "1 of 6 runs diverged: zeta-s0003"),
        ("capped", True, "1 of 6 runs have not ended: zeta-s0003"),
        ("ended", False, "1 of 6 runs have not ended: zeta-s0003"),
    ]:
        _, torn = _tables(_stored())
        torn.loc[torn["run_id"] == "zeta-s0003", "ended"] = ended
        torn.loc[torn["run_id"] == "zeta-s0003", "status"] = status
        with pytest.raises(LexlearnError, match=f"^{refusal}"):
            load_array(acquisition, torn, "log2")


@pytest.mark.parametrize("defect", ["missing row", "nan", "infinite"])
def test_load_array_refuses_a_hole(defect: str) -> None:
    """Oracle: a planted defect. One cell of 24 is removed, or made NaN or infinite. The
    refusal counts it and names its configuration, seed and word. The clean tables load."""
    acquisition, runs = _tables(_stored())
    load_array(acquisition, runs, "log2")
    target = (acquisition["run_id"] == "mid-s0005") & (acquisition["word"] == "kiwi")
    assert int(target.sum()) == 1

    if defect == "missing row":
        acquisition = acquisition.loc[~target]
    else:
        acquisition.loc[target, "acquisition_point"] = np.nan if defect == "nan" else np.inf

    with pytest.raises(LexlearnError, match=r"1 of 24 cells .* mid seed 5 word 'kiwi'"):
        load_array(acquisition, runs, "log2")


def test_load_array_refuses_unequal_seed_counts() -> None:
    """Oracle: a planted defect. One whole run is taken out of both tables, so the array has
    no hole and one configuration has one seed fewer. The refusal gives the counts and says
    to train the missing seeds."""
    acquisition, runs = _tables(_stored())
    acquisition = acquisition.loc[acquisition["run_id"] != "mid-s0005"]
    runs = runs.loc[runs["run_id"] != "mid-s0005"]

    counts = r"unequal seed counts \(zeta: 2, alpha: 2, mid: 1\)"
    with pytest.raises(LexlearnError, match=counts) as info:
        load_array(acquisition, runs, "log2")
    assert "train the missing seeds" in str(info.value)


def test_load_array_refuses_tables_that_disagree_or_are_empty() -> None:
    """Oracle: planted defects. Acquisition points of a run the `runs` table does not list could
    not be checked for having ended, so they are refused and never skipped. So are empty
    tables, and a scale that does not exist."""
    acquisition, runs = _tables(_stored())

    stray = acquisition.loc[acquisition["run_id"] == "mid-s0040"].copy()
    stray["run_id"] = "mid-s0041"
    import pandas as pd

    with pytest.raises(LexlearnError, match="1 runs that the runs table does not: mid-s0041"):
        load_array(pd.concat([acquisition, stray], ignore_index=True), runs, "log2")
    with pytest.raises(LexlearnError, match="no finished runs"):
        load_array(acquisition.iloc[:0], runs.iloc[:0], "log2")
    with pytest.raises(ValueError, match="unknown scale"):
        load_array(acquisition, runs, "ln")


def test_load_array_refuses_a_seed_listed_twice() -> None:
    """Oracle: a planted defect. Run `mid-s0040` is relabelled as seed 5 in both tables, so
    configuration `mid` holds seed 5 under two run ids and seed 40 under none. Every count
    is still 2, every cell is finite and no run is a stranger, so nothing else stops it. The
    refusal names the seed and both runs. The clean tables load.

    A seed counted twice is one replicate posing as two. It agrees with itself, so the noise
    reads too low.

    Then the order of the checks: a third row for the same seed makes the counts unequal as
    well, and the answer is still this refusal. "Train the missing seeds" would be the wrong
    advice for a seed that is there twice."""
    import pandas as pd

    acquisition, runs = _tables(_stored())
    load_array(acquisition, runs, "log2")
    acquisition.loc[acquisition["run_id"] == "mid-s0040", "seed"] = 5
    runs.loc[runs["run_id"] == "mid-s0040", "seed"] = 5
    assert runs["config"].value_counts().tolist() == [2, 2, 2]

    named = "2 rows of the runs table repeat .* mid seed 5 as mid-s0040 and mid-s0005"
    with pytest.raises(LexlearnError, match=named) as info:
        load_array(acquisition, runs, "log2")
    assert "lexlearn acquire" in str(info.value)

    acquisition, runs = _tables(_stored())
    copied = runs.loc[runs["run_id"] == "mid-s0005"].assign(run_id="mid-copy")
    runs = pd.concat([runs, copied], ignore_index=True)
    assert runs["config"].value_counts().to_dict() == {"zeta": 2, "alpha": 2, "mid": 3}
    with pytest.raises(LexlearnError, match="mid seed 5 as mid-s0005 and mid-copy"):
        load_array(acquisition, runs, "log2")


@pytest.mark.parametrize(("column", "other"), [("config", "alpha"), ("seed", 41)])
def test_load_array_refuses_a_run_filed_elsewhere(column: str, other: str | int) -> None:
    """Oracle: a planted defect. The rows of run `mid-s0040` in `acquisition` are given
    another configuration, or another seed, than `runs` gives that run. Cells are placed by
    `runs` alone, so the array would come out as if nothing had happened: the control shows
    the clean tables load. The refusal names the run."""
    acquisition, runs = _tables(_stored())
    load_array(acquisition, runs, "log2")
    acquisition.loc[acquisition["run_id"] == "mid-s0040", column] = other

    named = "files 1 runs under another configuration or seed .*: mid-s0040"
    with pytest.raises(LexlearnError, match=named):
        load_array(acquisition, runs, "log2")


def test_load_array_refuses_a_cell_given_twice() -> None:
    """Oracle: a planted defect. One row of `acquisition` is repeated with another acquisition
    point, so a cell has two values. Without the refusal the later row overwrites the
    earlier one and the array loads."""
    import pandas as pd

    acquisition, runs = _tables(_stored())
    again = acquisition.iloc[[0]].assign(acquisition_point=99.0)

    with pytest.raises(ValueError, match=r"repeats a \(run_id, word\) pair"):
        load_array(pd.concat([acquisition, again], ignore_index=True), runs, "log2")


def test_an_array_must_match_its_labels() -> None:
    """Oracle: the stated contract. Labels that do not fit the first two axes, or a scale
    that does not exist, are refused when the array is built."""
    values, stacks = np.zeros((2, 3, 4)), stack_labels(2, 4)
    AcquisitionArray(
        values=values, configs=("a", "b"), words=("x", "y", "z"), scale="raw", stacks=stacks
    )
    with pytest.raises(ValueError, match="do not match"):
        AcquisitionArray(
            values=values, configs=("a", "b", "c"), words=("x", "y"), scale="raw", stacks=stacks
        )
    with pytest.raises(ValueError, match="unknown scale"):
        AcquisitionArray(
            values=values, configs=("a", "b"), words=("x", "y", "z"), scale="ln", stacks=stacks
        )


def test_an_arrays_stacks_must_fit_its_seeds_and_be_numbered_from_the_lowest_seed() -> None:
    """Oracle: the stated contract. `stacks` gives one whole number to each learner and
    seed, and a learner's stacks are numbered from 1 in order of each stack's lowest seed.
    So the first seed is always in stack 1, and stack `k + 1` first appears after stack `k`
    has. Stacks need not be neighbouring seeds, need not be of one size, and may be one:
    whether a layout can be split is asked by `stack_split`, not here.

    Refused when the array is built: another shape, numbers that are not whole, stacks
    numbered against the order of their lowest seeds, a number left out, and numbering from
    0. The refusal names the configuration and shows its row."""
    values = np.zeros((2, 3, 4))

    def build(stacks: np.ndarray) -> AcquisitionArray:
        return AcquisitionArray(
            values=values, configs=("a", "b"), words=("x", "y", "z"), scale="raw", stacks=stacks
        )

    for first, second in (
        ([1, 1, 2, 2], [1, 2, 1, 2]),
        ([1, 1, 1, 1], [1, 2, 3, 4]),
        ([1, 2, 2, 1], [1, 1, 1, 2]),
    ):
        assert build(np.array([first, second])).stacks.tolist() == [first, second]
    with pytest.raises(ValueError, match=r"stacks of shape \(2, 3\) .* 2 configs and 4 seeds"):
        build(np.ones((2, 3), dtype=np.int64))
    with pytest.raises(ValueError, match="dtype float64 do not give a whole number"):
        build(np.ones((2, 4)))
    with pytest.raises(ValueError, match=r"the stacks of b read \[2, 2, 1, 1\]"):
        build(np.array([[1, 1, 2, 2], [2, 2, 1, 1]]))
    with pytest.raises(ValueError, match=r"the stacks of a read \[1, 1, 3, 3\]"):
        build(np.array([[1, 1, 3, 3], [1, 1, 2, 2]]))
    with pytest.raises(ValueError, match=r"the stacks of a read \[0, 0, 1, 1\]"):
        build(np.array([[0, 0, 1, 1], [1, 1, 2, 2]]))


# --------------------------------------------------------------------------
# The stage, as tables
# --------------------------------------------------------------------------

N_SPLITS = 40


def _array(scale: str) -> AcquisitionArray:
    """A 4 by 12 by 6 array with a planted interaction, run shifts and labels."""
    rng = np.random.default_rng(101)
    h = rank_one(4, 12, 2.0, rng)
    sim = simulate(4, 12, 6, rng=rng, sigma=0.3, run_sd=0.4, h=h, mu=14.0)
    return AcquisitionArray(
        values=to_scale(sim.values, scale),
        configs=("e2d2", "e2d4", "e4d2", "e4d4"),
        words=tuple(f"w{index:02d}" for index in range(12)),
        scale=scale,
        stacks=sim.stacks,
    )


def test_statistics_are_the_contracted_names() -> None:
    """Oracle: the names, typed out by hand. A renamed statistic breaks every reader
    of the `variance` table."""
    assert STATISTICS == (
        "n_learners", "n_words", "n_seeds", "n_splits", "grand_mean", "sum_squares_h",
        "sum_squares_null_mean", "sum_squares_null_p95", "reliability", "f_interaction",
        "f_p_value", "ms_interaction", "ms_error", "ms_pooled", "var_run", "sigma_word",
        "sigma_cell", "d_star", "mp_edge", "tukey_share", "expected_noise_sum_squares",
        "sum_squares_stack_split", "stack_split_p",
    )  # fmt: skip
    assert len(set(STATISTICS)) == len(STATISTICS)


@pytest.mark.parametrize("scale", schemas.SCALES)
def test_decompose_writes_both_tables_to_their_schemas(scale: str) -> None:
    """Oracle: `lexlearn.schemas`. Both frames validate, in schema column order, carry the
    array's scale, repeat no primary key, and the variance rows are every statistic exactly
    once, in order."""
    interaction, variance = decompose(_array(scale), N_SPLITS, seed=3)

    schemas.validate(interaction, "interaction")
    schemas.validate(variance, "variance")
    assert tuple(interaction.columns) == schemas.column_names("interaction")
    assert tuple(variance.columns) == schemas.column_names("variance")
    assert tuple(variance["statistic"]) == STATISTICS
    assert set(interaction["scale"]) == {scale} and set(variance["scale"]) == {scale}
    assert len(interaction) == 4 * 12
    assert not interaction.duplicated(list(schemas.PRIMARY_KEYS["interaction"])).any()
    assert not variance.duplicated(list(schemas.PRIMARY_KEYS["variance"])).any()


@pytest.mark.parametrize("scale", schemas.SCALES)
def test_decompose_rows_are_the_decomposition(scale: str) -> None:
    """Oracle: a round trip, and a reference by loops. Pivoting the rows back by label gives
    the array's cell means and their double centring. `cell_sd` is the standard deviation
    with `S - 1` below the line. Every row rebuilds its cell mean from the four parts."""
    array = _array(scale)
    interaction, variance = decompose(array, N_SPLITS, seed=3)

    def pivot(column: str) -> np.ndarray:
        wide = interaction.pivot(index="config", columns="word", values=column)
        return wide.loc[list(array.configs), list(array.words)].to_numpy()

    cells = array.values.mean(axis=2)
    size = np.abs(cells).max()
    np.testing.assert_allclose(pivot("cell_mean"), cells, rtol=1e-12)
    np.testing.assert_allclose(
        pivot("h"), _reference_double_centre(cells), rtol=0, atol=1e-12 * size
    )
    deviations = array.values - cells[:, :, None]
    by_hand = np.sqrt((deviations**2).sum(axis=2) / (array.values.shape[2] - 1))
    np.testing.assert_allclose(pivot("cell_sd"), by_hand, rtol=1e-10)
    assert (interaction.groupby("config")["alpha"].nunique() == 1).all()
    assert (interaction.groupby("word")["beta"].nunique() == 1).all()

    grand = float(variance.set_index("statistic")["value"]["grand_mean"])
    rebuilt = grand + interaction["alpha"] + interaction["beta"] + interaction["h"]
    np.testing.assert_allclose(rebuilt, interaction["cell_mean"], rtol=0, atol=1e-12 * size)
    assert grand == pytest.approx(cells.mean(), rel=1e-12)


@pytest.mark.parametrize("scale", ["log2", "raw"])
def test_decompose_statistics_hang_together(scale: str) -> None:
    """Oracle: each statistic's definition, recomputed from the table's own rows, plus
    three outside checks. On the examples clock only: on `level` no run is shifted and there
    is no Tukey share, and
    `test_decompose_on_the_level_clock_has_no_learner_effect_and_no_run_shift` holds that
    look's own statistics.

    Every mean square, the F, its p-value, `var_run` and `tukey_share` are compared with
    references computed here from the array by explicit loops. A row that holds another
    row's number cannot pass: on this array the Tukey share, the p-value, `var_run` and
    `ms_run` are four different numbers, and the test says so first.

    The null statistics are those of `split_nulls` at the same seed, the draws Stages 5a and
    5b will use. And the mean null sum of squares meets the formula `expected_noise_sum_squares`
    within the scatter of the 40 splits drawn, which is the split identity: here the sample is the
    splits of one array, so their scatter is the error.

    Counts are exact. On the log2 scale the planted interaction is strong, so reliability
    must be high."""
    array = _array(scale)
    _, variance = decompose(array, N_SPLITS, seed=3)
    stat = {
        name: float(value)
        for name, value in zip(variance["statistic"], variance["value"], strict=True)
    }

    reference = _reference_mean_squares(array.values)
    share = _reference_tukey_share(array.values.mean(axis=2))
    assert abs(share - reference["p_value"]) > 1e-4, "a swap of the two rows could pass"
    assert reference["ms_run"] > 2.0 * reference["var_run"] > 0.0
    rows = {
        "ms_interaction": "ms_interaction", "ms_error": "ms_error", "ms_pooled": "ms_pooled",
        "f_interaction": "f", "f_p_value": "p_value", "var_run": "var_run",
    }  # fmt: skip
    for row, key in rows.items():
        assert stat[row] == pytest.approx(reference[key], rel=1e-8), row
    assert stat["tukey_share"] == pytest.approx(share, rel=1e-8)

    assert (stat["n_learners"], stat["n_words"], stat["n_seeds"]) == (4.0, 12.0, 6.0)
    assert stat["n_splits"] == float(N_SPLITS)
    df = 3 * 11
    assert stat["ms_interaction"] == pytest.approx(6 * stat["sum_squares_h"] / df, rel=1e-12)
    assert stat["f_interaction"] == pytest.approx(
        stat["ms_interaction"] / stat["ms_error"], rel=1e-12
    )
    assert stat["sigma_word"] ** 2 == pytest.approx(stat["ms_error"], rel=1e-12)
    assert stat["sigma_cell"] ** 2 == pytest.approx(stat["ms_pooled"], rel=1e-12)
    assert stat["expected_noise_sum_squares"] == pytest.approx(df * stat["ms_error"] / 6, rel=1e-12)
    assert stat["d_star"] == pytest.approx(
        detection_threshold(stat["sigma_word"], 6, 4, 12), rel=1e-12
    )
    assert stat["mp_edge"] == pytest.approx(
        stat["sigma_word"] / math.sqrt(6) * (math.sqrt(3) + math.sqrt(11)), rel=1e-12
    )
    assert stat["reliability"] == pytest.approx(
        1.0 - stat["sum_squares_null_mean"] / stat["sum_squares_h"], rel=1e-12
    )
    assert 0.0 <= stat["f_p_value"] <= 1.0 and 0.0 <= stat["tukey_share"] <= 1.0
    assert stat["ms_pooled"] > stat["ms_error"] and stat["var_run"] > 0.0

    null_sum_squares = np.sum(split_nulls(array.values, N_SPLITS, seed=3) ** 2, axis=(1, 2))
    assert stat["sum_squares_null_mean"] == pytest.approx(null_sum_squares.mean(), rel=1e-12)
    assert stat["sum_squares_null_p95"] == pytest.approx(
        np.percentile(null_sum_squares, 95.0), rel=1e-12
    )
    se = float(null_sum_squares.std(ddof=1)) / math.sqrt(N_SPLITS)
    assert abs(stat["sum_squares_null_mean"] - stat["expected_noise_sum_squares"]) < Z * se
    if scale == "log2":
        assert stat["reliability"] > 0.8


def _stat(variance) -> dict[str, float]:
    """A `variance` frame as a mapping from statistic to value."""
    return {
        name: float(value)
        for name, value in zip(variance["statistic"], variance["value"], strict=True)
    }


@pytest.mark.parametrize("scale", schemas.SCALES)
def test_decompose_stack_rows_are_the_stack_split_against_the_very_same_nulls(scale: str) -> None:
    """Oracle: a reference by loops, and a count made here over the draws every later stage
    uses, `split_nulls` at the same seed.

    `sum_squares_stack_split` is the sum of squares of `_reference_stack_split`.
    `stack_split_p` is `(1 + c) / (1 + n_splits)`, with `c` counted here one null at a
    time. It is a count, so it is compared exactly. The count over another seed's nulls is
    another number on this array, so a p taken from other draws than the stage's fails.

    Then, on the log2 scale, the same array with a stack effect planted, three times the
    word noise, from the same generator state. No null reaches the stack split, so the p is
    the smallest there is, `1 / (1 + n_splits)`. Without the planted effect the stack split
    sits among the nulls. The effect is planted where the array is additive. On raw it is a
    factor and the sums of squares are skewed, and on level a stack effect is not additive either:
    nothing is claimed of it on either.

    Catches: a p counted from the low side, which reads near 1 for a planted effect; and
    nulls drawn anew for this row."""
    array = _array(scale)
    stat = _stat(decompose(array, N_SPLITS, seed=3)[1])

    by_loops = _reference_stack_split(array.values, array.stacks)
    observed = float(np.sum(by_loops**2))
    assert stat["sum_squares_stack_split"] == pytest.approx(observed, rel=1e-10)

    def count(seed: int) -> int:
        nulls = split_nulls(array.values, N_SPLITS, seed)
        return sum(float(np.sum(null**2)) >= observed * (1 - 1e-9) for null in nulls)

    assert count(3) != count(4), "another seed's nulls give the same count: the test is blind"
    assert stat["stack_split_p"] == (1 + count(3)) / (1 + N_SPLITS)
    assert 1 < count(3) < N_SPLITS, "with nothing planted the stack split sits among the nulls"

    if scale == "log2":
        rng = np.random.default_rng(101)
        h = rank_one(4, 12, 2.0, rng)
        sim = simulate(4, 12, 6, rng=rng, sigma=0.3, run_sd=0.4, h=h, mu=14.0, stack_sd=0.9)
        marked = AcquisitionArray(sim.values, array.configs, array.words, scale, sim.stacks)
        found = _stat(decompose(marked, N_SPLITS, seed=3)[1])
        assert found["stack_split_p"] == 1 / (1 + N_SPLITS)
        assert found["sum_squares_stack_split"] > found["sum_squares_null_p95"]


def test_decompose_on_the_level_clock_has_no_learner_effect_and_no_run_shift() -> None:
    """Oracle: analytic, and the reference by loops. Every run's levels are its words' ranks
    over `W`, so they sum to `(W + 1) / 2` in every run. No learner's mean differs from
    another's and no run is shifted, though `_array` plants run shifts on the examples clock.

    So `alpha` is exactly 0 in every row and `var_run` is exactly 0. `W * ms_pooled` is
    `(W - 1) * ms_error` plus a run term of rounding size, so `ms_error` is
    `ms_pooled * 12 / 11`. `tukey_share`, a share along `alpha x beta`, is null, and it is the
    one null in the table. The mean squares and the F are the reference by loops, as on the
    other looks.

    Catches: levels ranked along the seeds (a run is then shifted and `var_run` is not 0); an
    `alpha` of rounding left as it came; a stage that asks `tukey_share` for a share it
    refuses, or that writes 0 for it."""
    array = _array("level")
    interaction, variance = decompose(array, N_SPLITS, seed=3)
    stat = _stat(variance)

    assert (interaction["alpha"] == 0.0).all()
    assert stat["var_run"] == 0.0
    assert stat["ms_error"] == pytest.approx(stat["ms_pooled"] * 12 / 11, rel=1e-12)
    assert math.isnan(stat["tukey_share"]) and int(variance["value"].isna().sum()) == 1
    reference = _reference_mean_squares(array.values)
    rows = {"ms_interaction": "ms_interaction", "ms_error": "ms_error", "f_interaction": "f"}
    for row, key in rows.items():
        assert stat[row] == pytest.approx(reference[key], rel=1e-8), row


@pytest.mark.parametrize("scale", ["log2", "level"])
def test_decompose_refuses_a_null_statistic_other_than_tukey_share(
    scale: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: the stated contract. The `value` column is nullable so that `tukey_share` can be
    null on `level`, and `decompose` itself refuses a null in any other row, on every look. A
    stand-in for the detection threshold that returns NaN must stop the stage, naming the
    row. Without the stand-in the same array decomposes."""
    array = _array(scale)
    decompose(array, N_SPLITS, seed=3)
    monkeypatch.setattr("lexlearn.variance.detection_threshold", lambda *_: math.nan)

    with pytest.raises(ValueError, match=r"\['d_star'\] came out null"):
        decompose(array, N_SPLITS, seed=3)


@pytest.mark.parametrize(
    ("layout", "held"),
    [
        ([1, 1, 1, 1, 1, 1], "all 6 of its seeds in one stack"),
        ([1, 1, 2, 2, 3, 3], "its 6 seeds in 3 stacks of 2, 2, 2"),
        ([1, 1, 1, 1, 2, 2], "its 6 seeds in 2 stacks of 4, 2"),
    ],
)
def test_decompose_refuses_stacks_that_cannot_be_set_against_each_other(
    layout: list[int], held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: the stated contract, the raise site and the words.

    The values of `_array`, which decompose as they are, under a layout that cannot be
    halved: every learner in one stack, in three, or in two of unequal size. The stage must
    stop with a `LexlearnError`, the kind a verb prints as one line, raised by the one check
    of the layout (`_stack_signs`). It must say what the learner holds, and name the setting
    that cures it. It must stop before a null is drawn: the draws are replaced by a stand-in
    that fails the test if it is called. Nothing is written as a blank and nothing left out.

    Catches: a stage that reports NaN for the two rows, or skips them, when it cannot split."""
    array = _array("log2")
    assert len(decompose(array, N_SPLITS, seed=3)[1]) == len(STATISTICS)
    stacks = np.tile(np.array(layout), (4, 1))
    unsplit = AcquisitionArray(array.values, array.configs, array.words, array.scale, stacks)

    def no_draw(*arguments: object, **options: object) -> None:
        raise AssertionError("a null was drawn before the layout was refused")

    monkeypatch.setattr("lexlearn.variance.split_nulls", no_draw)
    with pytest.raises(LexlearnError, match="^the stacks cannot be set against each") as info:
        decompose(unsplit, N_SPLITS, seed=3)
    assert info.traceback[-1].name == "_stack_signs"
    message = str(info.value)
    assert f"learner 1 of 4 trained {held}. " in message
    assert "cannot be told from H at all" in message
    assert "Train every learner in an even number of stacks, `design.stacks`" in message


def test_the_mixed_model_is_a_stub() -> None:
    """Oracle: the outline (4.5). Held in reserve: it must say so loudly and
    never return a number."""
    with pytest.raises(NotImplementedError, match="held in reserve"):
        fit_mixed_model(_array("log2"))
