"""`lexlearn.synthetic`: the arrays hold what was asked of them.

Every later test plants a signal with this module and then looks for it. If the planted noise
had the wrong size or the wrong shape, those tests would pass or fail for the wrong reason. So
the generator is checked first, against the model it claims to draw from.

Statistical tolerances are four standard errors at the size used. Each standard error comes
from normal theory, written out beside the helper that computes it, never from the sample
under test.
"""

from __future__ import annotations

import numpy as np
import pytest

from lexlearn.synthetic import (
    Synthetic,
    rank_one,
    simulate,
    simulate_multiplicative,
    stack_labels,
)

Z = 4.0  # standard errors allowed. A correct generator fails one such check in 16,000.


def _noise(sim: Synthetic) -> np.ndarray:
    """The array with every planted part taken out: what is left is the noise."""
    return (
        sim.values - sim.mu - sim.alpha[:, None, None] - sim.beta[None, :, None] - sim.h[:, :, None]
    )


def _double_centre(matrix: np.ndarray) -> np.ndarray:
    """Reference double centring, written here so no other lexlearn module is trusted."""
    rows = matrix.mean(axis=1, keepdims=True)
    columns = matrix.mean(axis=0, keepdims=True)
    return matrix - rows - columns + matrix.mean()


def _pair_mean(blocks: np.ndarray) -> np.ndarray:
    """Per block (axis 0), the mean product over distinct pairs of its members (axis 1).

    For members `a + e_j` with `a` shared by the block, its expectation is the variance of
    `a`: the covariance two members of a block share.
    """
    k = blocks.shape[1]
    total = blocks.sum(axis=1)
    return (total**2 - (blocks**2).sum(axis=1)) / (k * (k - 1))


def _pair_mean_se(shared: float, own: float, k: int, n_blocks: int) -> float:
    """Standard error of the mean of `_pair_mean` over independent blocks.

    A block is `a + e_j`, `a ~ N(0, shared)`, `e_j ~ N(0, own)`, `j = 1..k`. Its pair mean is
    `a^2 + 2 a mean(e) + mean over pairs of e_j e_j'`: three uncorrelated terms with variances
    `2 shared^2`, `4 shared own / k` and `2 own^2 / (k (k - 1))`.
    """
    variance = 2 * shared**2 + 4 * shared * own / k + 2 * own**2 / (k * (k - 1))
    return float(np.sqrt(variance / n_blocks))


def _mean_square_se(shared: float, own: float, k: int, n_blocks: int) -> float:
    """Standard error of the mean squared entry over the same blocks.

    A block's mean square is `a^2 + 2 a mean(e) + mean(e_j^2)`, with variances `2 shared^2`,
    `4 shared own / k` and `2 own^2 / k`. With `shared = 0` this is the textbook
    `own * sqrt(2 / N)`.
    """
    variance = 2 * shared**2 + 4 * shared * own / k + 2 * own**2 / k
    return float(np.sqrt(variance / n_blocks))


def _cell_variance_se(run: float, word: float, n_words: int, df_run: int) -> float:
    """Standard error of the within-cell variance (`ddof=1` over seeds) averaged over cells.

    `run` and `word` are the two variances, and `df_run = L (S - 1)`. The average is
    `((W - 1) ms_error + ms_run) / W`. `ms_error` is `word` times a chi-square over
    `df_run (W - 1)` degrees of freedom. `ms_run` is `W run + word` times an independent
    chi-square over `df_run`. Squaring `W run + word` gives three parts, not two: the run
    part `2 run^2`, the word part `2 word^2 / W` and the cross part `4 run word / W`, all
    over `df_run`.
    """
    variance = 2 * run**2 + 2 * word**2 / n_words + 4 * run * word / n_words
    return float(np.sqrt(variance / df_run))


# --------------------------------------------------------------------------
# rank_one
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_learners", "n_words", "d"), [(2, 2, 1.0), (5, 40, 0.3), (40, 5, 7.0), (20, 200, 2.5)]
)
def test_rank_one_has_zero_margins_and_one_singular_value(
    n_learners: int, n_words: int, d: float
) -> None:
    """Oracle: algebra. `d u v^T` with centred unit vectors has zero row and column sums and
    the singular values `(d, 0, 0, ...)`."""
    h = rank_one(n_learners, n_words, d, np.random.default_rng(3))

    assert h.shape == (n_learners, n_words)
    assert np.abs(h.sum(axis=0)).max() < 1e-12 * d
    assert np.abs(h.sum(axis=1)).max() < 1e-12 * d
    singular = np.linalg.svd(h, compute_uv=False)
    assert singular[0] == pytest.approx(d, rel=1e-12)
    assert np.all(singular[1:] < 1e-12 * d)


def test_rank_one_refuses_what_cannot_be_centred() -> None:
    """A single learner or word has no centred direction, and a singular value is not
    negative. Oracle: the stated contract."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="at least two"):
        rank_one(1, 10, 1.0, rng)
    with pytest.raises(ValueError, match="at least two"):
        rank_one(10, 1, 1.0, rng)
    with pytest.raises(ValueError, match="not negative"):
        rank_one(4, 4, -1.0, rng)


# --------------------------------------------------------------------------
# simulate: the planted parts
# --------------------------------------------------------------------------


def test_noiseless_array_is_the_sum_of_its_parts() -> None:
    """Oracle: the model identity. With no noise every seed's slice is exactly
    `mu + alpha + beta + h`, and the main effects sum to zero. The three sizes differ, so a
    transposed array cannot pass."""
    rng = np.random.default_rng(5)
    h = rank_one(6, 9, 4.0, rng)
    sim = simulate(6, 9, 4, rng=rng, sigma=0.0, h=h, mu=3.5, alpha_sd=2.0, beta_sd=0.5)

    assert sim.values.shape == (6, 9, 4)
    assert sim.values.dtype == np.float64
    assert sim.mu == 3.5
    assert abs(sim.alpha.sum()) < 1e-12
    assert abs(sim.beta.sum()) < 1e-12
    assert sim.alpha.std() > 0 and sim.beta.std() > 0, "a main effect of zero tests nothing"
    table = 3.5 + sim.alpha[:, None] + sim.beta[None, :] + h
    for seed in range(4):
        np.testing.assert_allclose(sim.values[:, :, seed], table, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(sim.h, h)


def test_no_h_means_a_zero_interaction() -> None:
    """Oracle: double centring a noiseless additive table leaves exactly nothing."""
    sim = simulate(5, 8, 2, rng=np.random.default_rng(6), sigma=0.0)

    assert sim.h.shape == (5, 8)
    assert not sim.h.any()
    assert np.abs(_double_centre(sim.values[:, :, 0])).max() < 1e-12


def test_h_must_be_an_interaction() -> None:
    """An `h` holding a main effect is refused, and so is a NaN or the wrong shape. Oracle: a
    planted defect of each kind, with the clean matrix passing. The learner effect is planted
    so that the columns still sum to zero, and the word effect so that the rows do: each of
    the two checks has to fire alone."""
    rng = np.random.default_rng(8)
    clean = rank_one(4, 6, 1.0, rng)

    simulate(4, 6, 2, rng=rng, h=clean)

    learner_effect = clean.copy()
    learner_effect[1] += 0.01
    learner_effect -= learner_effect.mean(axis=0, keepdims=True)
    assert np.abs(learner_effect.sum(axis=0)).max() < 1e-12
    with pytest.raises(ValueError, match="not an interaction"):
        simulate(4, 6, 2, rng=rng, h=learner_effect)

    word_effect = clean.copy()
    word_effect[:, 2] += 0.01
    word_effect -= word_effect.mean(axis=1, keepdims=True)
    assert np.abs(word_effect.sum(axis=1)).max() < 1e-12
    with pytest.raises(ValueError, match="not an interaction"):
        simulate(4, 6, 2, rng=rng, h=word_effect)

    for bad_entry in (np.nan, np.inf):
        hole = clean.copy()
        hole[0, 0] = bad_entry
        with pytest.raises(ValueError, match="finite"):
            simulate(4, 6, 2, rng=rng, h=hole)

    with pytest.raises(ValueError, match="shape"):
        simulate(6, 4, 2, rng=rng, h=clean)


def test_bad_sizes_and_noise_options_are_refused() -> None:
    """Oracle: the stated contract, one planted bad argument per call."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="at least one"):
        simulate(3, 0, 2, rng=rng)
    with pytest.raises(ValueError, match="standard deviations"):
        simulate(3, 4, 2, rng=rng, sigma=-1.0)
    with pytest.raises(ValueError, match="cluster_size"):
        simulate(3, 4, 2, rng=rng, cluster_size=0)
    with pytest.raises(ValueError, match="cluster_rho"):
        simulate(3, 4, 2, rng=rng, cluster_size=2, cluster_rho=1.5)
    with pytest.raises(ValueError, match="at least one"):
        simulate_multiplicative(3, 4, 0, rng=rng)
    with pytest.raises(ValueError, match="standard deviations"):
        simulate_multiplicative(3, 4, 2, rng=rng, sigma_log=-0.1)
    with pytest.raises(ValueError, match="standard deviations"):
        simulate(3, 4, 2, rng=rng, stack_sd=-0.1)
    with pytest.raises(ValueError, match="at least one learner, seed and stack"):
        simulate(3, 4, 2, rng=rng, n_stacks=0)


# --------------------------------------------------------------------------
# simulate: the noise
# --------------------------------------------------------------------------


def test_word_noise_has_the_variance_asked_for() -> None:
    """Oracle: analytic. The mean square of `N` draws from `N(0, sigma^2)` is `sigma^2` with
    standard error `sigma^2 sqrt(2 / N)`. `sigma = 0.7` so that a generator treating `sigma`
    as a variance (0.7 against 0.49) misses by over a hundred standard errors."""
    sigma = 0.7
    sim = simulate(30, 200, 20, rng=np.random.default_rng(1), sigma=sigma)
    noise = _noise(sim)

    se = _mean_square_se(0.0, sigma**2, 1, noise.size)
    assert se < 0.01 * sigma**2, "the check must resolve one percent"
    assert abs(np.mean(noise**2) - sigma**2) < Z * se
    assert abs(noise.mean()) < Z * sigma / np.sqrt(noise.size)


def test_run_shift_is_one_draw_per_run() -> None:
    """With no word noise the residual is the run shift alone. Oracle: the definition. It is
    constant over the words of a run (exact), differs between every two runs (exact count),
    and has variance `run_sd^2` (analytic standard error `run_sd^2 sqrt(2 / (L S))`)."""
    n_learners, n_words, n_seeds, run_sd = 40, 12, 250, 1.3
    sim = simulate(
        n_learners, n_words, n_seeds, rng=np.random.default_rng(2), sigma=0.0, run_sd=run_sd
    )
    noise = _noise(sim)

    assert np.ptp(noise, axis=1).max() < 1e-12, "a run shifts all its words by one amount"
    shifts = noise[:, 0, :]
    distinct = np.unique(np.round(shifts, 12)).size
    assert distinct == n_learners * n_seeds, "a shift shared by two runs is not a run shift"
    se = _mean_square_se(0.0, run_sd**2, 1, shifts.size)
    assert abs(np.mean(shifts**2) - run_sd**2) < Z * se
    assert sim.run_sd == run_sd


def test_run_shift_and_word_noise_add() -> None:
    """Both parts on at once. Oracle: analytic. Two words of one run share covariance
    `run_sd^2`, and an entry has variance `sigma^2 + run_sd^2`, the within-cell variance the
    docstring promises. Standard errors from `_pair_mean_se`, `_mean_square_se` and
    `_cell_variance_se`."""
    n_learners, n_words, n_seeds, sigma, run_sd = 40, 30, 250, 0.7, 0.5
    sim = simulate(
        n_learners, n_words, n_seeds, rng=np.random.default_rng(3), sigma=sigma, run_sd=run_sd
    )
    runs = _noise(sim).transpose(0, 2, 1).reshape(-1, n_words)  # one row per run

    shared = _pair_mean(runs).mean()
    se_shared = _pair_mean_se(run_sd**2, sigma**2, n_words, len(runs))
    assert se_shared < 0.05 * run_sd**2
    assert abs(shared - run_sd**2) < Z * se_shared

    total = np.mean(runs**2)
    se_total = _mean_square_se(run_sd**2, sigma**2, n_words, len(runs))
    assert abs(total - (sigma**2 + run_sd**2)) < Z * se_total

    # The same sum read the way the pilot reads it: variance over a cell's seeds.
    cell_variance = sim.values.var(axis=2, ddof=1).mean()
    se_cell = _cell_variance_se(run_sd**2, sigma**2, n_words, n_learners * (n_seeds - 1))
    assert abs(cell_variance - (sigma**2 + run_sd**2)) < Z * se_cell


@pytest.mark.parametrize("run_sd", [0.5, 0.0])
def test_cell_variance_standard_error_is_the_measured_spread(run_sd: float) -> None:
    """The oracle of the check above, checked. Oracle: the spread of the mean cell variance
    over 4,000 arrays, a measurement that uses no formula.

    With 4 words to a run the cross part between run shift and word noise is a third of the
    variance, so a formula without it is 18% short: 16 standard errors here. The standard
    deviation of `n` near-normal draws has relative standard error `1 / sqrt(2 n)`. The mean
    is checked too, against `sigma^2 + run_sd^2` with the same standard error.

    Control: with no run shift the cross part is zero and the formula is the textbook
    `sigma^2 sqrt(2 / (L W (S - 1)))`, which the same measurement must also meet."""
    n_learners, n_words, n_seeds, sigma, n_arrays = 20, 4, 8, 0.7, 4000
    rng = np.random.default_rng(17)
    means = np.array(
        [
            simulate(n_learners, n_words, n_seeds, rng=rng, sigma=sigma, run_sd=run_sd)
            .values.var(axis=2, ddof=1)
            .mean()
            for _ in range(n_arrays)
        ]
    )

    se = _cell_variance_se(run_sd**2, sigma**2, n_words, n_learners * (n_seeds - 1))
    spread = float(means.std(ddof=1))
    assert abs(spread - se) < Z * se / np.sqrt(2 * n_arrays)
    assert abs(means.mean() - (sigma**2 + run_sd**2)) < Z * se / np.sqrt(n_arrays)
    if run_sd == 0.0:
        textbook = sigma**2 * np.sqrt(2 / (n_learners * n_words * (n_seeds - 1)))
        assert se == pytest.approx(textbook, rel=1e-12)


def test_cluster_noise_correlates_within_a_cluster_and_nowhere_else() -> None:
    """Oracle: analytic, on the noise with the planted parts removed.

    * Two words of a cluster correlate at `cluster_rho` within a run.
    * The variance per entry is still `sigma^2`.
    * Sums of neighbouring clusters are uncorrelated, and so are the same cluster's sums in
      two seeds. A cluster draw shared across seeds would put `k^2 rho sigma^2 = 7.35` here.

    A cluster sum has variance `k sigma^2 (1 + (k - 1) rho)`, and the mean product of `n`
    independent pairs of sums has standard error that variance over `sqrt(n)`.
    """
    n_learners, n_words, n_seeds, sigma, k, rho = 30, 200, 20, 0.7, 5, 0.6
    sim = simulate(
        n_learners,
        n_words,
        n_seeds,
        rng=np.random.default_rng(4),
        sigma=sigma,
        cluster_size=k,
        cluster_rho=rho,
    )
    # (learner, cluster, word in cluster, seed): consecutive words share a cluster.
    noise = _noise(sim).reshape(n_learners, n_words // k, k, n_seeds)
    blocks = noise.transpose(0, 1, 3, 2).reshape(-1, k)  # one row per (learner, cluster, seed)
    shared, own = rho * sigma**2, (1 - rho) * sigma**2

    se_rho = _pair_mean_se(shared, own, k, len(blocks)) / sigma**2
    assert se_rho < 0.02, "the check must resolve a correlation to 0.02"
    assert abs(_pair_mean(blocks).mean() / sigma**2 - rho) < Z * se_rho

    se_variance = _mean_square_se(shared, own, k, len(blocks))
    assert abs(np.mean(blocks**2) - sigma**2) < Z * se_variance

    sums = noise.sum(axis=2)  # (learner, cluster, seed)
    sum_variance = k * sigma**2 * (1 + (k - 1) * rho)
    across_clusters = sums[:, 0::2, :] * sums[:, 1::2, :]
    assert abs(across_clusters.mean()) < Z * sum_variance / np.sqrt(across_clusters.size)
    across_seeds = sums[:, :, 0::2] * sums[:, :, 1::2]
    assert abs(across_seeds.mean()) < Z * sum_variance / np.sqrt(across_seeds.size)


def test_full_correlation_shows_cluster_membership_exactly() -> None:
    """At `cluster_rho = 1` a cluster's words share their noise outright, which marks who
    belongs to which cluster. Oracle: the definition, on 7 words in clusters of 3: words
    0 to 2, words 3 to 5, and a short last cluster holding word 6 alone."""
    sim = simulate(
        3, 7, 4, rng=np.random.default_rng(9), sigma=0.7, cluster_size=3, cluster_rho=1.0
    )
    noise = _noise(sim)

    for first, last in ((0, 2), (3, 5)):
        assert np.ptp(noise[:, first : last + 1, :], axis=1).max() < 1e-12
    for left, right in ((2, 3), (5, 6), (0, 6)):
        assert np.abs(noise[:, left, :] - noise[:, right, :]).min() > 1e-6


def test_cluster_options_alone_leave_the_noise_independent() -> None:
    """`cluster_size` without `cluster_rho`, or the reverse, changes nothing. Oracle: the
    array drawn with neither, from the same generator state, compared exactly."""
    plain = simulate(4, 12, 3, rng=np.random.default_rng(10))
    size_only = simulate(4, 12, 3, rng=np.random.default_rng(10), cluster_size=4)
    rho_only = simulate(4, 12, 3, rng=np.random.default_rng(10), cluster_rho=0.5)
    both = simulate(4, 12, 3, rng=np.random.default_rng(10), cluster_size=4, cluster_rho=0.5)

    np.testing.assert_array_equal(size_only.values, plain.values)
    np.testing.assert_array_equal(rho_only.values, plain.values)
    assert not np.array_equal(both.values, plain.values)


# --------------------------------------------------------------------------
# simulate: the stacks, and what a stack can be made to leave on its seeds
# --------------------------------------------------------------------------


def test_stack_labels_by_hand_and_as_the_design_cuts_them() -> None:
    """Oracle: hand computation, then the `design` table itself.

    Six seeds in two stacks read `1 1 1 2 2 2`, in three `1 1 2 2 3 3`, and every learner
    alike. When the count does not divide the seeds the sizes are as equal as can be: five
    seeds in two stacks read `1 1 1 2 2`, seven in three `1 1 1 2 2 3 3`. Fewer seeds than
    stacks, and every seed is a stack of its own: three seeds in four stacks read `1 2 3`,
    and one seed is stack 1.

    Reference: the `stack` column of `lexlearn.design.build_design` for 6 and for 24 seeds
    in 2, 3 and 6 stacks, read off one learner's rows in seed order. The two lay stacks out
    by one rule wherever the design allows the layout at all.

    Catches: stacks dealt by `seed % n_stacks`, which alternates them."""
    from lexlearn.config import load_config
    from lexlearn.design import build_design

    assert stack_labels(2, 6).tolist() == [[1, 1, 1, 2, 2, 2]] * 2
    assert stack_labels(3, 6, 3).tolist() == [[1, 1, 2, 2, 3, 3]] * 3
    assert stack_labels(1, 5).tolist() == [[1, 1, 1, 2, 2]]
    assert stack_labels(1, 7, 3).tolist() == [[1, 1, 1, 2, 2, 3, 3]]
    assert stack_labels(1, 3, 4).tolist() == [[1, 2, 3]]
    assert stack_labels(4, 1).tolist() == [[1]] * 4
    assert stack_labels(2, 6).dtype.kind == "i"
    with pytest.raises(ValueError, match="at least one learner, seed and stack"):
        stack_labels(2, 6, 0)
    with pytest.raises(ValueError, match="at least one learner, seed and stack"):
        stack_labels(0, 6)

    for seeds, stacks in [(6, 2), (6, 3), (24, 2), (24, 6)]:
        cfg = load_config(overrides=[f"design.seeds={seeds}", f"design.stacks={stacks}"])
        table = build_design(cfg)
        learner = table[table["config"] == table["config"].iloc[0]].sort_values("seed")
        assert stack_labels(1, seeds, stacks)[0].tolist() == learner["stack"].tolist()


def test_a_stack_effect_is_one_draw_per_learner_word_and_stack() -> None:
    """Oracle: the documented order of the draws, replayed here, and the definition.

    A call that plants a stack effect draws what the same call without one draws, and then
    one more block of normal draws, `(L, W, stacks)`. So from equal generator states the
    planted array is, bit for bit, the plain array plus `stack_sd` times that next block,
    each seed taking its own stack's entry. The plain call leaves its generator exactly
    where that block starts, so the block is drawn here from it.

    Then what the block is. A stack adds one amount to all of its seeds (exact: the block
    has one entry a stack), and two stacks of a cell get different amounts. The block is
    standard normal: its mean square is 1 with standard error `sqrt(2 / N)`, and its two
    stacks do not correlate, with standard error `1 / sqrt(L W)`. `stack_sd` multiplies it
    as a standard deviation, which the exact comparison holds: at 0.7, a generator that took
    it for a variance would add 0.49 of the block. Run shifts and clustered words are on,
    since the stack effect must come after both.

    The same holds with three stacks, and the result says which stack each seed is in.

    Catches: the stack effect drawn before the word noise, which moves every later draw; and
    one draw a learner and stack with no word in it, which is a run shift by another name."""
    n_learners, n_words, n_seeds, stack_sd = 40, 300, 6, 0.7
    options = {"sigma": 1.1, "run_sd": 0.4, "cluster_size": 5, "cluster_rho": 0.5}
    for n_stacks in (2, 3):
        rng = np.random.default_rng(15)
        plain = simulate(n_learners, n_words, n_seeds, rng=rng, n_stacks=n_stacks, **options)
        left = rng.standard_normal((n_learners, n_words, n_stacks))
        marked = simulate(
            n_learners, n_words, n_seeds, rng=np.random.default_rng(15), n_stacks=n_stacks,
            stack_sd=stack_sd, **options,
        )  # fmt: skip

        labels = stack_labels(n_learners, n_seeds, n_stacks)
        np.testing.assert_array_equal(marked.stacks, labels)
        np.testing.assert_array_equal(plain.stacks, labels)
        assert (marked.stack_sd, plain.stack_sd) == (stack_sd, 0.0)
        added = stack_sd * left[:, :, labels[0] - 1]
        np.testing.assert_array_equal(marked.values, plain.values + added)
        np.testing.assert_array_equal(marked.alpha, plain.alpha)

        assert np.abs(left[:, :, 0] - left[:, :, 1]).min() > 0.0, "two stacks share one draw"
        se = _mean_square_se(0.0, 1.0, 1, left.size)
        assert se < 0.01, "the check must resolve one percent"
        assert abs(np.mean(left**2) - 1.0) < Z * se
        assert abs(np.mean(left[:, :, 0] * left[:, :, 1])) < Z / np.sqrt(n_learners * n_words)


def test_planting_no_stack_effect_draws_nothing_and_moves_no_value() -> None:
    """Oracle: a reference written here, `alpha`, `beta`, run shifts, word noise and cluster
    noise drawn in the documented order by the same expressions, so the comparison is exact.

    With `stack_sd` left at 0 an array is, to the last bit, the array of the five draws
    above, whatever `n_stacks` is, and the generator is left in the state those draws leave
    it. A Monte Carlo loop hands one generator to call after call, so a draw made for a
    stack effect that is not planted would change every array of the loop but the first.

    Controls: with a stack effect planted the values do differ and the generator is further
    on, so the test can tell.

    Catches: the stack effect drawn whether or not it is used."""

    def by_hand(shape, rng, sigma=1.0, run_sd=0.0, mu=10.0, cluster_size=1, cluster_rho=0.0):
        n_learners, n_words, n_seeds = shape
        alpha = 1.0 * rng.standard_normal(n_learners)
        alpha -= alpha.mean()
        beta = 1.0 * rng.standard_normal(n_words)
        beta -= beta.mean()
        run_shift = rng.standard_normal((n_learners, 1, n_seeds))
        noise = rng.standard_normal((n_learners, n_words, n_seeds))
        if cluster_size > 1 and cluster_rho > 0.0:
            cluster = np.arange(n_words) // cluster_size
            shared = rng.standard_normal((n_learners, int(cluster[-1]) + 1, n_seeds))
            noise = (
                np.sqrt(cluster_rho) * shared[:, cluster, :] + np.sqrt(1.0 - cluster_rho) * noise
            )
        return (
            mu
            + alpha[:, None, None]
            + beta[None, :, None]
            + np.zeros((n_learners, n_words))[:, :, None]
            + run_sd * run_shift
            + sigma * noise
        )

    cases = [
        ((4, 6, 3), {}),
        ((4, 6, 1), {"sigma": 0.0}),
        ((6, 11, 7), {"sigma": 1.3, "run_sd": 0.9, "mu": 14.0}),
        ((5, 12, 6), {"sigma": 1.2, "cluster_size": 5, "cluster_rho": 0.6}),
        ((5, 12, 6), {"cluster_size": 5, "cluster_rho": 0.0}),
    ]
    for shape, options in cases:
        for stacks in ({}, {"n_stacks": 3}, {"n_stacks": 1, "stack_sd": 0.0}):
            mine, theirs = np.random.default_rng(16), np.random.default_rng(16)
            sim = simulate(*shape, rng=mine, **options, **stacks)
            np.testing.assert_array_equal(sim.values, by_hand(shape, theirs, **options))
            assert mine.bit_generator.state == theirs.bit_generator.state, (shape, options, stacks)

        mine, theirs = np.random.default_rng(16), np.random.default_rng(16)
        marked = simulate(*shape, rng=mine, stack_sd=0.5, **options)
        assert not np.array_equal(marked.values, by_hand(shape, theirs, **options))
        assert mine.bit_generator.state != theirs.bit_generator.state


# --------------------------------------------------------------------------
# simulate: repeatability and pairing
# --------------------------------------------------------------------------


def test_equal_generator_states_give_equal_arrays() -> None:
    """Oracle: determinism. Same seed, same array, bit for bit. Another seed, another array."""
    options = {"run_sd": 0.5, "cluster_size": 2, "cluster_rho": 0.3}
    first = simulate(4, 6, 3, rng=np.random.default_rng(11), **options)
    again = simulate(4, 6, 3, rng=np.random.default_rng(11), **options)
    other = simulate(4, 6, 3, rng=np.random.default_rng(12), **options)

    np.testing.assert_array_equal(first.values, again.values)
    assert not np.array_equal(first.values, other.values)

    product = simulate_multiplicative(4, 6, 3, rng=np.random.default_rng(11))
    product_again = simulate_multiplicative(4, 6, 3, rng=np.random.default_rng(11))
    np.testing.assert_array_equal(product.values, product_again.values)
    np.testing.assert_array_equal(product.stacks, stack_labels(4, 3))
    assert product.stack_sd == 0.0

    np.testing.assert_array_equal(
        rank_one(4, 6, 2.0, np.random.default_rng(11)),
        rank_one(4, 6, 2.0, np.random.default_rng(11)),
    )


def test_calls_differing_in_one_size_share_their_draws() -> None:
    """The pairing the docstring promises. Oracle: subtraction. From equal generator states,
    adding a run shift changes each run by one constant over its words and nothing else, and
    adding `h` changes the array by exactly `h`."""
    h = rank_one(5, 8, 3.0, np.random.default_rng(13))
    base = simulate(5, 8, 6, rng=np.random.default_rng(14), sigma=0.7)
    shifted = simulate(5, 8, 6, rng=np.random.default_rng(14), sigma=0.7, run_sd=0.8)
    planted = simulate(5, 8, 6, rng=np.random.default_rng(14), sigma=0.7, h=h)

    np.testing.assert_array_equal(shifted.alpha, base.alpha)
    np.testing.assert_array_equal(shifted.beta, base.beta)
    difference = shifted.values - base.values
    assert np.ptp(difference, axis=1).max() < 1e-12
    assert np.abs(difference[:, 0, :]).min() > 1e-6

    added = planted.values - base.values
    np.testing.assert_allclose(added, np.broadcast_to(h[:, :, None], added.shape), atol=1e-12)


# --------------------------------------------------------------------------
# simulate_multiplicative
# --------------------------------------------------------------------------


def test_multiplicative_truth_describes_the_natural_log() -> None:
    """Oracle: the definition. `log(values)` minus the stated `mu + alpha + beta` is noise of
    variance `sigma_log^2` (standard error `sigma_log^2 sqrt(2 / N)`). A truth stated on log2
    would leave the main effects in the residual and miss by far more."""
    sigma_log = 0.1
    sim = simulate_multiplicative(20, 200, 20, rng=np.random.default_rng(15), sigma_log=sigma_log)

    assert sim.values.shape == (20, 200, 20)
    assert np.all(sim.values > 0)
    assert sim.sigma == sigma_log and sim.run_sd == 0.0
    assert sim.h.shape == (20, 200) and not sim.h.any()
    assert abs(sim.alpha.sum()) < 1e-12 and abs(sim.beta.sum()) < 1e-12

    residual = np.log(sim.values) - sim.mu - sim.alpha[:, None, None] - sim.beta[None, :, None]
    se = _mean_square_se(0.0, sigma_log**2, 1, residual.size)
    assert abs(np.mean(residual**2) - sigma_log**2) < Z * se


def test_multiplicative_is_additive_on_the_log_scale_only() -> None:
    """The outline's scale artifact (4.4), planted and found.

    Log scale. Oracle: analytic. With no interaction the sum of squares of the double-centred cell
    means is `sigma^2 / S` times a chi-square on `(L - 1)(W - 1)` degrees of freedom: mean
    `(L - 1)(W - 1) sigma^2 / S`, standard error `sqrt(2 (L - 1)(W - 1)) sigma^2 / S`. Any
    interaction left on this scale would add to it.

    Raw scale. Oracle: algebra. Double centring a product `speed[l] * difficulty[w]` leaves
    `(speed - mean)(difficulty - mean)`: one component, whose vectors are the two main
    effects. So the leading component holds most of the variance and correlates with both.
    """
    n_learners, n_words, n_seeds, sigma_log = 20, 200, 20, 0.1
    sim = simulate_multiplicative(
        n_learners, n_words, n_seeds, rng=np.random.default_rng(16), sigma_log=sigma_log
    )
    df = (n_learners - 1) * (n_words - 1)

    log_cells = np.log(sim.values).mean(axis=2)
    log_sum_squares = float((_double_centre(log_cells) ** 2).sum())
    expected = df * sigma_log**2 / n_seeds
    se = np.sqrt(2 * df) * sigma_log**2 / n_seeds
    assert abs(log_sum_squares - expected) < Z * se

    raw_cells = sim.values.mean(axis=2)
    raw_h = _double_centre(raw_cells)
    u, singular, vt = np.linalg.svd(raw_h, full_matrices=False)
    share = singular[0] ** 2 / (singular**2).sum()
    alpha_raw = raw_cells.mean(axis=1) - raw_cells.mean()
    beta_raw = raw_cells.mean(axis=0) - raw_cells.mean()
    assert share > 0.8, f"leading share of raw interaction variance is {share:.3f}"
    assert abs(np.corrcoef(u[:, 0], alpha_raw)[0, 1]) > 0.99
    assert abs(np.corrcoef(vt[0], beta_raw)[0, 1]) > 0.99

    log_singular = np.linalg.svd(_double_centre(log_cells), compute_uv=False)
    log_share = log_singular[0] ** 2 / (log_singular**2).sum()
    assert log_share < 0.2, f"leading share of log interaction variance is {log_share:.3f}"
