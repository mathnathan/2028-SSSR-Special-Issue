"""`lexlearn.structure`: every claim of Stage 5a against an array with a known answer.

Each test names its oracle: a hand computation, an analytic result, a reference written out in
this file, an invariant, or a signal planted with `lexlearn.synthetic`.

Rates are never asserted on one array. The retention bar is a 95th percentile, so about one
pure-noise array in fifteen clears it, and a test that needs one fixed seed to "give rank 0"
passes or fails by the choice of seed. Counts over several arrays are asserted instead, with
the bound written down before the arrays were drawn. Two tests of table layout do need an
array where nothing is retained. They say so, and assert it first as their precondition.

Five tests record where Stage 5a does not do what the outline says or a reader would assume,
and do not hide it:

* the retention rule returns more than the true rank in a large share of arrays once one
  component is real (`test_the_rule_runs_past_the_true_rank_once_a_component_is_real`, slow);
* the residual after a correct fit does not match the null in sum of squares: it sits below it
  (`test_residual_check_flags_a_component_left_behind_and_passes_a_fit`);
* `cross_scale_learner` reads high for components that share nothing when learners are few
  or the other scale retained several
  (`test_cross_scale_learner_reads_high_by_chance_and_higher_with_the_other_rank`, slow);
* `cross_clock_word` does not read near chance for a component that is part pace
  (`test_pace_and_a_word_effect_on_one_learner_axis_split_along_beta`);
* on a raw row it misses a word effect that log2 and level hold
  (`test_cross_clock_word_misses_on_a_raw_row_what_log2_finds`).

Bounds that are measured and not derived say so. Run with `-rP` to read the numbers.
"""

from __future__ import annotations

import itertools
import json
import math

import numpy as np
import pytest

from lexlearn import schemas
from lexlearn.design import detection_threshold, expected_alignment
from lexlearn.structure import (
    RETENTION_PERCENTILE,
    analyse,
    bootstrap_loadings,
    debias,
    denoise,
    match_components,
    null_spectra,
    residual_check,
    retained_rank,
    shrink,
    split_half_stability,
    svd,
    varimax,
)
from lexlearn.synthetic import rank_one, simulate, simulate_multiplicative, stack_labels
from lexlearn.variance import (
    AcquisitionArray,
    cell_means,
    double_centre,
    mean_squares,
    mp_edge,
    reliability,
    sigma_word,
    split_nulls,
    sum_squares,
    to_scale,
)

Z = 4.0  # standard errors allowed. A correct module fails one such check in 16,000.

#: The outline's own anchor shape (Stage 3): 20 learners by 200 words.
L, W = 20, 200
N_SPLITS = 200


def _axes(n: int, r: int, rng: np.random.Generator) -> np.ndarray:
    """`r` random directions over `n` units: unit length, at right angles, each summing to 0."""
    draw = rng.standard_normal((n, r))
    return np.linalg.qr(draw - draw.mean(axis=0))[0]


def _planted(
    n_learners: int, n_words: int, sizes: list[float], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """An interaction with the given singular values, and its learner and word axes."""
    u = _axes(n_learners, len(sizes), rng)
    v = _axes(n_words, len(sizes), rng)
    return (u * np.asarray(sizes)) @ v.T, u, v


def _h_hat(values: np.ndarray) -> np.ndarray:
    """The estimated interaction of an array."""
    return double_centre(cell_means(values)).h


def _noise_sd(nulls: np.ndarray) -> float:
    """Noise per free entry of `H-hat`, by the contract's formula, written out here."""
    n_learners, n_words = nulls.shape[1:]
    mean_sum_squares = sum(float(np.sum(null**2)) for null in nulls) / len(nulls)
    return math.sqrt(mean_sum_squares / ((n_learners - 1) * (n_words - 1)))


def _first_column_rank(s: np.ndarray, null_s: np.ndarray) -> int:
    """The control rule: every component against the null's LARGEST singular value.

    It differs from `retained_rank` in one thing, the null column, so the two disagree only
    where that choice matters.
    """
    bar = np.percentile(null_s[:, 0], 95.0)
    k = 0
    while k < len(s) and s[k] > bar:
        k += 1
    return k


def _counts(ranks: list[int]) -> list[int]:
    """How many arrays gave rank 0, 1, 2, ..."""
    return np.bincount(np.asarray(ranks)).tolist()


# --------------------------------------------------------------------------
# svd: the components and the sign rule
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("n_rows", "n_columns"), [(6, 9), (9, 6), (2, 5)])
def test_svd_rebuilds_the_matrix_with_one_component_fewer(n_rows: int, n_columns: int) -> None:
    """Oracle: invariants, and numpy's own singular values as the reference. A double-centred
    matrix has `min(L, W) - 1` components. They rebuild it, the vectors have unit length and
    stand at right angles, and the component numpy returns beyond them is of rounding size."""
    h = double_centre(np.random.default_rng(1).normal(size=(n_rows, n_columns))).h
    rank_cap = min(n_rows, n_columns) - 1

    u, s, v = svd(h)

    assert u.shape == (n_rows, rank_cap) and s.shape == (rank_cap,)
    assert v.shape == (n_columns, rank_cap)
    np.testing.assert_allclose((u * s) @ v.T, h, rtol=0, atol=1e-12)
    np.testing.assert_allclose(u.T @ u, np.eye(rank_cap), rtol=0, atol=1e-12)
    np.testing.assert_allclose(v.T @ v, np.eye(rank_cap), rtol=0, atol=1e-12)
    reference = np.linalg.svd(h, compute_uv=False)
    np.testing.assert_allclose(s, reference[:rank_cap], rtol=1e-12)
    assert (np.diff(s) <= 0).all()
    assert reference[rank_cap] < 1e-12 * reference[0]


def test_svd_sign_rule_by_hand() -> None:
    """Oracle: hand computation. `h = 3 * u v^T` with `u = (1, -1) / sqrt(2)` and
    `v = (1, 1, -2) / sqrt(6)`. The entry of `v` largest in size is the last and it is
    negative, so the rule returns `-v` and, with it, `-u`. Their product is unchanged."""
    u_true = np.array([1.0, -1.0]) / math.sqrt(2.0)
    v_true = np.array([1.0, 1.0, -2.0]) / math.sqrt(6.0)

    u, s, v = svd(3.0 * np.outer(u_true, v_true))

    assert s == pytest.approx([3.0], abs=1e-12)
    np.testing.assert_allclose(v[:, 0], -v_true, rtol=0, atol=1e-12)
    np.testing.assert_allclose(u[:, 0], -u_true, rtol=0, atol=1e-12)


def test_svd_sign_rule_makes_a_matrix_and_its_negation_share_word_loadings() -> None:
    """Oracle: invariant. `-h` has the same components with one side flipped. The rule pins
    the word side, so both give the same `v`, with its largest entry positive, and `u`
    carries the whole difference."""
    h = double_centre(np.random.default_rng(2).normal(size=(7, 12))).h

    u, s, v = svd(h)
    u_neg, s_neg, v_neg = svd(-h)

    largest = v[np.abs(v).argmax(axis=0), np.arange(v.shape[1])]
    assert (largest > 0).all()
    np.testing.assert_allclose(s_neg, s, rtol=1e-12)
    np.testing.assert_allclose(v_neg, v, rtol=0, atol=1e-10)
    np.testing.assert_allclose(u_neg, -u, rtol=0, atol=1e-10)


def test_svd_refuses_a_matrix_that_is_not_double_centred() -> None:
    """Oracle: a planted defect. Cell means carry main effects, and dropping the last
    component of such a table would drop a real one. The double-centred table passes."""
    table = np.random.default_rng(3).normal(5.0, 2.0, size=(5, 8))
    svd(double_centre(table).h)

    with pytest.raises(ValueError, match="not double centred"):
        svd(table)
    with pytest.raises(ValueError, match="not double centred"):
        svd(table - table.mean(axis=1, keepdims=True))
    with pytest.raises(ValueError, match="expected an"):
        svd(np.zeros((1, 4)))


# --------------------------------------------------------------------------
# The null spectra and the retention rule
# --------------------------------------------------------------------------


def test_null_spectra_are_the_singular_values_of_each_null() -> None:
    """Oracle: a reference by loop. One call of numpy's SVD per null matrix, truncated to
    `min(L, W) - 1`."""
    sim = simulate(5, 9, 6, rng=np.random.default_rng(4))
    nulls = split_nulls(sim.values, 7, seed=1)

    spectra = null_spectra(nulls)

    assert spectra.shape == (7, 4)
    for null, row in zip(nulls, spectra, strict=True):
        np.testing.assert_allclose(row, np.linalg.svd(null, compute_uv=False)[:4], rtol=1e-12)
    with pytest.raises(ValueError, match="expected nulls"):
        null_spectra(nulls[0])


def test_retained_rank_by_hand() -> None:
    """Oracle: hand computation. Column `k` of the nulls runs from `10 k` to `10 k + 1` in
    101 even steps, so its 95th percentile is exactly `10 k + 0.95` and its 90th is
    `10 k + 0.90`. A value between the two fails, which pins the percentile at 95.

    The third case is the trap: component 3 clears its bar after component 2 failed, and is
    not counted."""
    null_s = np.arange(101)[:, None] / 100.0 + 10.0 * np.arange(3)[None, :]
    assert RETENTION_PERCENTILE == 95.0

    assert retained_rank(np.array([0.5, 10.5, 20.5]), null_s) == 0
    assert retained_rank(np.array([0.96, 10.5, 20.5]), null_s) == 1
    assert retained_rank(np.array([0.96, 10.5, 20.99]), null_s) == 1
    assert retained_rank(np.array([0.96, 10.96, 20.5]), null_s) == 2
    assert retained_rank(np.array([0.96, 10.96, 20.96]), null_s) == 3
    assert retained_rank(np.array([0.93, 10.96, 20.96]), null_s) == 0
    # At the bar is not above it.
    assert retained_rank(np.array([0.95, 10.96, 20.96]), null_s) == 0
    with pytest.raises(ValueError, match="expected s"):
        retained_rank(np.array([1.0, 2.0]), null_s)


@pytest.mark.parametrize("n_planted", [0, 1, 2])
def test_every_planted_component_is_found_and_points_the_right_way(n_planted: int) -> None:
    """Oracle: planted components at `3 d*` in independent noise, and the
    large-matrix cosine from `design.expected_alignment`.

    Ten arrays of 30 learners by 40 words, a shape where the limit puts both cosines above
    0.9. With nothing planted the rule returns 0 in at least 8 of the 10 (a 95th-percentile
    bar lets about one array in fifteen through). With one or two planted it returns at least
    that many in every array.

    It is not asserted to return exactly that many. It does so in about half of arrays with
    one component and in a fifth with two, which the slow test
    `test_the_rule_runs_past_the_true_rank_once_a_component_is_real` measures.

    Two components of equal size are fixed only up to rotation, so each true axis is compared
    with the plane of the leading estimated ones, not with one vector."""
    n_learners, n_words, n_seeds, n_arrays = 30, 40, 12, 10
    d = 3.0 * detection_threshold(1.0, n_seeds, n_learners, n_words)
    rng = np.random.default_rng(10 + n_planted)
    ranks: list[int] = []
    cos_u: list[float] = []
    cos_v: list[float] = []
    for i in range(n_arrays):
        h, u_true, v_true = _planted(n_learners, n_words, [d] * n_planted, rng)
        values = simulate(n_learners, n_words, n_seeds, rng=rng, h=h).values
        u, s, v = svd(_h_hat(values))
        ranks.append(retained_rank(s, null_spectra(split_nulls(values, N_SPLITS, seed=i + 1))))
        cos_u.extend(np.linalg.norm(u[:, :n_planted].T @ u_true, axis=0))
        cos_v.extend(np.linalg.norm(v[:, :n_planted].T @ v_true, axis=0))

    print(f"\nplanted {n_planted} at 3 d*, {n_learners}x{n_words}, S={n_seeds}: rank counts")
    print(f"  {_counts(ranks)} over {n_arrays} arrays")
    if n_planted == 0:
        assert sum(rank == 0 for rank in ranks) >= 8
        return
    assert min(ranks) >= n_planted
    limit_u, limit_v = expected_alignment(3.0, n_learners, n_words)
    print(
        f"  cosine with truth, median: learner {np.median(cos_u):.3f} (limit {limit_u:.3f}), "
        f"word {np.median(cos_v):.3f} (limit {limit_v:.3f}); smallest {min(cos_u + cos_v):.3f}"
    )
    assert limit_u > 0.9 and limit_v > 0.9
    assert np.median(cos_u) > 0.9 and np.median(cos_v) > 0.9
    assert abs(np.median(cos_u) - limit_u) < 0.03
    assert abs(np.median(cos_v) - limit_v) < 0.03


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_planted", "low", "high"), [(1, 0.26, 0.60), (2, 0.66, 0.94)], ids=["one", "two"]
)
def test_the_rule_runs_past_the_true_rank_once_a_component_is_real(
    n_planted: int, low: float, high: float
) -> None:
    """Planted rank 1 and 2 should give exactly 1 and 2. They do not, and
    this measures by how much, at 20 by 200 with 12 seeds and 200 arrays.

    Oracle: planted components at `3 d*` in independent noise, so every rank above the
    planted one is a false component.

    The discriminating comparison: the control rule sets every component against the null's
    largest singular value and is otherwise the same. After `k` real components, `s[k]` is the
    largest singular value of the noise left over, so the control compares like with like and
    the outline's rule compares it with something smaller. If that is the cause, the control
    goes over about as often as a plain 5% bar does and the outline's rule far more.

    The bounds on the outline's rule are measured, not derived: 0.39 to 0.50 with one
    component over four runs of 200 arrays, and 0.80 to 0.86 with two. The lower bound is at
    least `Z` standard errors above 10%, so "runs past" is a finding and not noise. Neither
    rule may miss a planted component.

    Last, the two tripwires the docstrings point to. A component kept past the truth shrinks
    to zero in most cases. And it does not replicate: in the first 20 arrays that ran past
    one real component, the extra component's split-half cosine on the word side is at the
    no-interaction floor (measured 0.05) while the real one beside it is near 0.55."""
    n_seeds, n_arrays = 12, 200
    d = 3.0 * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(20 + n_planted)
    rule: list[int] = []
    control: list[int] = []
    extra_weights: list[float] = []
    real_cosine: list[float] = []
    extra_cosine: list[float] = []
    for i in range(n_arrays):
        h, _, _ = _planted(L, W, [d] * n_planted, rng)
        values = simulate(L, W, n_seeds, rng=rng, h=h).values
        nulls = split_nulls(values, N_SPLITS, seed=i + 1)
        null_s = null_spectra(nulls)
        _, s, _ = svd(_h_hat(values))
        rule.append(retained_rank(s, null_s))
        control.append(_first_column_rank(s, null_s))
        extra_weights.extend(shrink(s[n_planted : rule[-1]], _noise_sd(nulls), L, W))
        if n_planted == 1 and rule[-1] > 1 and len(extra_cosine) < 20:
            _, word = split_half_stability(values, 2, 30, seed=i + 1)
            real_cosine.append(float(word[0]))
            extra_cosine.append(float(word[1]))

    over = float(np.mean(np.asarray(rule) > n_planted))
    control_over = float(np.mean(np.asarray(control) > n_planted))
    shrunk_to_zero = float(np.mean(np.asarray(extra_weights) == 0.0))
    print(
        f"\nplanted {n_planted} at 3 d*, {L}x{W}, S={n_seeds}, n={n_arrays}, {N_SPLITS} splits:\n"
        f"  outline rule: rank counts {_counts(rule)}, above the truth in {over:.3f}\n"
        f"  control rule: rank counts {_counts(control)}, above the truth in {control_over:.3f}\n"
        f"  components kept past the truth: {len(extra_weights)}, shrunk to zero "
        f"{shrunk_to_zero:.3f}"
    )
    assert min(rule) >= n_planted and min(control) >= n_planted
    assert low > 0.10 + Z * math.sqrt(0.10 * 0.90 / n_arrays)
    assert low < over < high
    assert control_over < 0.10
    assert shrunk_to_zero > 0.8
    if n_planted == 1:
        print(
            f"  split-half word cosine in {len(extra_cosine)} arrays that ran past: real "
            f"component median {np.median(real_cosine):.3f} (min {min(real_cosine):.3f}), "
            f"extra component median {np.median(extra_cosine):.3f} (max {max(extra_cosine):.3f})"
        )
        assert len(extra_cosine) == 20
        assert max(extra_cosine) < 0.2 < 0.4 < min(real_cosine)


@pytest.mark.slow
def test_no_interaction_gives_rank_zero_nine_times_in_ten() -> None:
    """The false alarm rate. 200 arrays of 20 by 200 with 12 seeds, no `H`,
    independent noise.

    Oracle: a planted null. Every retained component is a false alarm, and rank 0 is
    asserted in at least 90% of arrays.

    A one-sided bound alone would pass a bar set far too high. So the other side is checked
    too, by symmetry: `H-hat` with no `H` is one more draw of the noise, so its leading
    singular value must beat the MEDIAN of its own nulls in about half the arrays."""
    n_seeds, n_arrays = 12, 200
    rng = np.random.default_rng(2)
    ranks: list[int] = []
    beats_median: list[bool] = []
    for i in range(n_arrays):
        values = simulate(L, W, n_seeds, rng=rng).values
        null_s = null_spectra(split_nulls(values, N_SPLITS, seed=i + 1))
        _, s, _ = svd(_h_hat(values))
        ranks.append(retained_rank(s, null_s))
        beats_median.append(bool(s[0] > np.median(null_s[:, 0])))

    zero = float(np.mean(np.asarray(ranks) == 0))
    half = float(np.mean(beats_median))
    print(
        f"\nno H, {L}x{W}, S={n_seeds}, n={n_arrays}, {N_SPLITS} splits: rank 0 in {zero:.3f} "
        f"(counts {_counts(ranks)}); s1 above its null median in {half:.3f}"
    )
    assert zero >= 0.90
    assert abs(half - 0.5) < Z * math.sqrt(0.25 / n_arrays)


# --------------------------------------------------------------------------
# Outline 4.2: clustered noise
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_arrays", "min_rank_zero", "max_control_over"),
    [
        pytest.param(20, 17, 8, id="20"),
        pytest.param(200, 180, 52, marks=pytest.mark.slow, id="200"),
    ],
)
def test_clustered_noise_passes_the_mp_edge_and_not_the_seed_split_null(
    n_arrays: int, min_rank_zero: int, max_control_over: int
) -> None:
    """Outline 4.2: "with clustered noise and no true H, the
    Marchenko-Pastur edge passed one spurious component and the seed-split null passed none".
    Clusters of 10 words correlated at 0.6 within a run, 20 by 200, 6 seeds.

    Oracle: a planted null, so anything found is spurious. On the same arrays the leading
    singular value is past `variance.mp_edge` in every one, and the seed-split rule returns 0
    in at least 85% (fast) or 90% (slow) of them.

    Why the null does not fall for it: its bar moves with the noise. On clustered arrays the
    bar stands well above the edge, and on independent arrays it stands at the edge.

    Control: on independent noise of the same shape the leading singular value passes the
    edge in a minority of arrays (measured 16%: the edge is where the largest noise value
    centres, not a 95% bar). So "past the edge in every array" is the clustering."""
    n_seeds = 6
    rng = np.random.default_rng(3)
    past_edge: list[int] = []
    ranks: list[int] = []
    bar_over_edge: list[float] = []
    control_past, control_bar = 0, []
    for i in range(n_arrays):
        clustered = simulate(L, W, n_seeds, rng=rng, cluster_size=10, cluster_rho=0.6).values
        independent = simulate(L, W, n_seeds, rng=rng).values
        for values, is_clustered in ((clustered, True), (independent, False)):
            edge = mp_edge(sigma_word(values), n_seeds, L, W)
            null_s = null_spectra(split_nulls(values, N_SPLITS, seed=i + 1))
            _, s, _ = svd(_h_hat(values))
            bar = float(np.percentile(null_s[:, 0], 95.0)) / edge
            if is_clustered:
                past_edge.append(int(np.sum(s > edge)))
                ranks.append(retained_rank(s, null_s))
                bar_over_edge.append(bar)
            else:
                control_past += int(s[0] > edge)
                control_bar.append(bar)

    print(
        f"\nclustered noise (10, 0.6), no H, {L}x{W}, S={n_seeds}, n={n_arrays}: components "
        f"past the MP edge min/median/max {min(past_edge)}/{int(np.median(past_edge))}/"
        f"{max(past_edge)}; seed-split rank counts {_counts(ranks)}; bar over edge "
        f"{min(bar_over_edge):.3f} to {max(bar_over_edge):.3f}\n"
        f"independent control: s1 past the edge in {control_past} of {n_arrays}; bar over edge "
        f"{min(control_bar):.3f} to {max(control_bar):.3f}"
    )
    assert min(past_edge) >= 1
    assert sum(rank == 0 for rank in ranks) >= min_rank_zero
    assert min(bar_over_edge) > 1.15
    assert 0.95 < min(control_bar) and max(control_bar) < 1.08
    assert control_past <= max_control_over


# --------------------------------------------------------------------------
# Outline 4.4: the scale artifact
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("n_arrays", "min_log_zero"),
    [pytest.param(10, 8, id="10"), pytest.param(200, 180, marks=pytest.mark.slow, id="200")],
)
def test_a_product_shows_on_the_raw_scale_and_not_on_the_log(
    n_arrays: int, min_log_zero: int
) -> None:
    """Outline 4.4: a pure speed-times-difficulty process "creates a
    dominant rank-one interaction on the raw scale, aligned with alpha-hat and beta-hat",
    which "vanished on the log scale". 20 by 200, 6 seeds, `simulate_multiplicative` defaults.

    Oracle: the planted process has no interaction on the log scale and exactly one
    component, the product of the two main effects, on the raw scale. Alignment is computed
    here with `np.corrcoef`, not with the module.

    Asserted: on the raw scale the rule keeps at least one component in every array and its
    first is lined up with both main effects above 0.95. On the log scale it keeps none in
    at least 80% (fast) or 90% (slow) of arrays.

    Not asserted: that the raw scale keeps exactly one. It does in about half of arrays,
    which is the rule running past the true rank again. The share is printed."""
    n_seeds = 6
    rng = np.random.default_rng(4)
    raw_ranks: list[int] = []
    log_ranks: list[int] = []
    alignments: list[float] = []
    above_null: list[float] = []
    for i in range(n_arrays):
        raw = simulate_multiplicative(L, W, n_seeds, rng=rng).values
        for values, ranks in ((raw, raw_ranks), (np.log2(raw), log_ranks)):
            parts = double_centre(cell_means(values))
            u, s, v = svd(parts.h)
            null_s = null_spectra(split_nulls(values, N_SPLITS, seed=i + 1))
            ranks.append(retained_rank(s, null_s))
            if ranks is raw_ranks:
                alignments.append(abs(np.corrcoef(u[:, 0], parts.alpha)[0, 1]))
                alignments.append(abs(np.corrcoef(v[:, 0], parts.beta)[0, 1]))
                above_null.append(float(s[0] / null_s[:, 0].mean()))

    exactly_one = float(np.mean(np.asarray(raw_ranks) == 1))
    print(
        f"\nproduct, {L}x{W}, S={n_seeds}, n={n_arrays}: raw rank counts {_counts(raw_ranks)} "
        f"(exactly one in {exactly_one:.3f}); log2 rank counts {_counts(log_ranks)}; smallest "
        f"alignment with a main effect {min(alignments):.4f}; s1 over its null mean, median "
        f"{np.median(above_null):.2f}"
    )
    assert min(raw_ranks) >= 1
    assert min(alignments) > 0.95
    assert np.median(above_null) > 5.0
    assert sum(rank == 0 for rank in log_ranks) >= min_log_zero


def test_analyse_marks_the_raw_component_of_a_product_as_aligned() -> None:
    """Outline 4.4 through the tables. Oracle: the planted product, and `np.corrcoef` as the
    reference for both alignment columns.

    The raw scale's first component is retained with `align_alpha` and `align_beta` above
    0.95. On the log2 scale component 1 is not retained, so the raw rows have no partner
    and their `cross_scale_*` are null: the component does not survive the change of scale.

    The seed is one where the log2 scale retains nothing, as 18 of the seeds 1 to 20 are at
    this shape. That is the precondition of this test, not its claim, and it is asserted
    first."""
    sim = simulate_multiplicative(12, 60, 8, rng=np.random.default_rng(1))
    labels = (tuple(f"c{i}" for i in range(12)), tuple(f"w{i:02d}" for i in range(60)))
    arrays = {
        "raw": AcquisitionArray(sim.values, *labels, scale="raw", stacks=sim.stacks),
        "log2": AcquisitionArray(np.log2(sim.values), *labels, scale="log2", stacks=sim.stacks),
    }

    spectrum, _, _, report = analyse(arrays, n_splits=100, n_bootstrap=20, seed=1)

    assert report["log2"]["rank"] == 0, "precondition: pick a seed where log2 retains nothing"
    raw = spectrum[spectrum["scale"] == "raw"].reset_index(drop=True)
    assert bool(raw.loc[0, "retained"])
    parts = double_centre(cell_means(sim.values))
    u, _, v = svd(parts.h)
    assert raw.loc[0, "align_alpha"] == pytest.approx(
        abs(np.corrcoef(u[:, 0], parts.alpha)[0, 1]), abs=1e-12
    )
    assert raw.loc[0, "align_beta"] == pytest.approx(
        abs(np.corrcoef(v[:, 0], parts.beta)[0, 1]), abs=1e-12
    )
    assert raw.loc[0, "align_alpha"] > 0.95 and raw.loc[0, "align_beta"] > 0.95
    assert raw["cross_scale_learner"].isna().all() and raw["cross_scale_word"].isna().all()
    assert not spectrum.loc[spectrum["scale"] == "log2", "retained"].any()


def _paced(
    seed: int, shared: bool, pace: bool = True, looks: tuple[str, ...] = ("log2", "level")
) -> tuple[dict[str, AcquisitionArray], np.ndarray, np.ndarray]:
    """Pace and a word effect in one array of 8 learners, 120 words and 8 seeds, on `looks`,
    with the pace axis `u_p` and the word axis `v_h`.

    * **Pace,** unless `pace` is false. Each learner's clock runs at its own slope about the
      grand mean, the slopes along a learner axis `u_p`, about `8 d*` on log2. A run's
      order does not change, so the level holds none of it. The pace acts on the noisy
      points, so each run's noise keeps time with the run's own clock. `level` holds no pace
      only then (`structure.analyse`, its last caution). The tests assume it and do not
      check the other case.
    * **A word effect,** `5 d* u v_h^T`. Its learner axis `u` is `u_p` when `shared`, and
      otherwise at right angles to it. Word difficulty is three times the noise.

    The pace is written here, not in `lexlearn.synthetic`: a paced array is not additive, so
    the truth a `Synthetic` carries would not describe it."""
    n_learners, n_words, n_seeds = 8, 120, 8
    rng = np.random.default_rng(seed)
    d_star = detection_threshold(1.0, n_seeds, n_learners, n_words)
    u_p, u_h = _axes(n_learners, 2, rng).T
    v_h = _axes(n_words, 1, rng)[:, 0]
    h = 5.0 * d_star * np.outer(u_p if shared else u_h, v_h)
    sim = simulate(n_learners, n_words, n_seeds, rng=rng, mu=10.0, beta_sd=3.0, h=h)
    values = sim.values
    if pace:
        slope = 1.0 + 8.0 * d_star / (3.0 * math.sqrt(n_words)) * u_p
        values = sim.mu + slope[:, None, None] * (values - sim.mu)
    labels = (tuple(f"c{i}" for i in range(n_learners)), tuple(f"w{i:03d}" for i in range(n_words)))
    arrays = {
        scale: AcquisitionArray(to_scale(values, scale), *labels, scale, sim.stacks)
        for scale in looks
    }
    return arrays, u_p, v_h


def _axes_of(loadings, scale: str, side: str) -> np.ndarray:
    """One look's retained loadings on one side, `(units, components)`."""
    rows = loadings[(loadings["scale"] == scale) & (loadings["side"] == side)]
    return _matrix(rows, "loading", rows="label", columns="component")


def test_pace_shows_on_the_examples_clock_alone_and_a_word_effect_on_both() -> None:
    """Outline 4.4, "Pace", read off the spectrum table. Oracle: two planted signals in one
    array (`_paced`, its word effect's learner axis at right angles to the pace axis),
    analysed on `log2` and `level`.

    On log2 the component nearest `u_p` is not the one nearest `v_h`. Pace lines up with
    `beta`, `align_beta` above 0.9, so a level twin could match at most about
    `sqrt(1 - 0.9 ** 2) = 0.44` of it: `cross_clock_word` is under 0.5, where unrelated word
    axes read at least about `0.8 / sqrt(119) = 0.07`. The word effect has a match, above
    0.7. On level the word effect is component 1, at a cosine above 0.7 with `v_h`, and off
    `beta`, and no retained component is on `beta`. Level rows have no `align_alpha`, since
    no learner is faster on that clock, and no `cross_scale_*`, since the level clock has
    one scale. The test reads the word column only; the pairing test owns which column is
    which.

    Over arrays 2000 to 2099 built this way every bound held, the closest being 0.921 for
    pace `align_beta`, 0.304 for pace `cross_clock_word`, 0.856 for the word effect's and
    0.765 for its level cosine. This is array 2000.

    Catches: `align_alpha` raising on a zero effect; `cross_scale_*` on level set against
    log2; the level not taken; `cross_clock_*` set against the same clock."""
    arrays, u_p, v_h = _paced(2000, shared=False)

    spectrum, loadings, _, report = analyse(arrays, n_splits=100, n_bootstrap=20, seed=7)

    level = spectrum[spectrum["scale"] == "level"]
    assert level[["align_alpha", "cross_scale_learner", "cross_scale_word"]].isna().all().all()
    log2 = spectrum[spectrum["scale"] == "log2"].reset_index(drop=True)
    assert log2["align_alpha"].notna().all()
    assert report["level"]["rank"] >= 1, "precondition: the level clock keeps the word effect"

    pace = int(np.argmax(np.abs(_axes_of(loadings, "log2", "learner").T @ u_p)))
    word = int(np.argmax(np.abs(_axes_of(loadings, "log2", "word").T @ v_h)))
    kept = level[level["retained"]].reset_index(drop=True)
    level_word = abs(float(_axes_of(loadings, "level", "word")[:, 0] @ v_h))
    print(
        f"\nlog2 rank {report['log2']['rank']}, level rank {report['level']['rank']}. Pace: "
        f"align_beta {log2.loc[pace, 'align_beta']:.3f}, cross_clock_word "
        f"{log2.loc[pace, 'cross_clock_word']:.3f}. Word effect: cross_clock_word "
        f"{log2.loc[word, 'cross_clock_word']:.3f}; on level |cos| {level_word:.3f}, "
        f"align_beta {kept.loc[0, 'align_beta']:.3f}, largest {kept['align_beta'].max():.3f}"
    )
    assert pace != word
    assert log2.loc[pace, "align_beta"] > 0.9 and log2.loc[pace, "cross_clock_word"] < 0.5
    assert log2.loc[word, "cross_clock_word"] > 0.7
    assert level_word > 0.7 and kept.loc[0, "align_beta"] < 0.3
    assert kept["align_beta"].max() < 0.5


def _shared_axis_reading(seed: int) -> dict[str, float]:
    """`_paced(seed, shared=True)` through `analyse`, read for the shared-axis test."""
    arrays, u_p, v_h = _paced(seed, shared=True)
    spectrum, loadings, _, report = analyse(arrays, n_splits=100, n_bootstrap=20, seed=7)
    log2 = spectrum[spectrum["scale"] == "log2"].reset_index(drop=True)
    level = spectrum[(spectrum["scale"] == "level") & spectrum["retained"]].reset_index(drop=True)
    k = int(np.argmax(np.abs(_axes_of(loadings, "log2", "learner").T @ u_p)))
    beta = double_centre(cell_means(arrays["log2"].values)).beta
    beta /= np.linalg.norm(beta)

    def beyond_beta(x: np.ndarray) -> np.ndarray:
        rest = x - (x @ beta) * beta
        return rest / np.linalg.norm(rest)

    word = _axes_of(loadings, "log2", "word")[:, k]
    return {
        "level_rank": report["level"]["rank"],
        "align_beta": float(log2.loc[k, "align_beta"]),
        "cross_clock_word": float(log2.loc[k, "cross_clock_word"]),
        "beyond_beta": abs(float(beyond_beta(word) @ beyond_beta(v_h))),
        "level_word": abs(float(_axes_of(loadings, "level", "word")[:, 0] @ v_h)),
        "level_learner": abs(float(_axes_of(loadings, "level", "learner")[:, 0] @ u_p)),
        "level_beta": float(level["align_beta"].max()),
    }


def test_pace_and_a_word_effect_on_one_learner_axis_split_along_beta() -> None:
    """Outline 4.4, "Pace", when pace and a word effect share a learner axis. Oracle: the
    planted truth (`_paced(shared=True)`: pace along `beta` on `u_p`, the word effect along
    `v_h` on `u_p`).

    On log2 the SVD puts both in one component: `align_beta` between 0.6 and 0.95. Its
    `cross_clock_word` is above 0.3, far above the 0.07 that unrelated word axes read,
    although much of its loading is pace. So the column does not read "near chance" for a
    component that is part pace. The part beyond `beta` lines up with `v_h` above 0.8: what
    `level` matches is the word effect, and the part along `beta` is the pace. On level, component 1
    is the word effect, at a cosine above 0.7 with `v_h` and above 0.9 with `u_p`, and no retained
    component is on `beta`.

    Over arrays 3000 to 3099 the closest were 0.725 and 0.908 for `align_beta`, 0.432 for
    the column, 0.904 for the part beyond `beta`, 0.804
    and 0.983 for level component 1, and 0.156 for the largest level `align_beta`. This is
    array 3000.

    Catches: pace let onto the level, which then holds the same mixture."""
    read = _shared_axis_reading(3000)

    print("\n" + ", ".join(f"{name} {value:.3f}" for name, value in read.items()))
    assert read["level_rank"] >= 1, "precondition: the level clock keeps the word effect"
    assert 0.6 < read["align_beta"] < 0.95
    assert read["cross_clock_word"] > 0.3
    assert read["beyond_beta"] > 0.8
    assert read["level_word"] > 0.7 and read["level_learner"] > 0.9
    assert read["level_beta"] < 0.3


def _no_pace_reading(seed: int) -> dict[str, float]:
    """`_paced(seed, shared=False, pace=False)` on every look through `analyse`. On each
    examples-clock look, the retained component nearest `v_h`: its `|cos|` with `v_h`, and
    its `cross_clock_word`."""
    arrays, _, v_h = _paced(seed, shared=False, pace=False, looks=schemas.SCALES)
    spectrum, loadings, _, report = analyse(arrays, n_splits=100, n_bootstrap=20, seed=7)
    read = {f"{scale}_rank": float(report[scale]["rank"]) for scale in schemas.SCALES}
    if report["level"]["rank"]:
        read["level_word"] = abs(float(_axes_of(loadings, "level", "word")[:, 0] @ v_h))
    for scale in ("log2", "raw"):
        if not report[scale]["rank"]:
            continue
        cosines = np.abs(_axes_of(loadings, scale, "word").T @ v_h)
        k = int(np.argmax(cosines))
        row = spectrum[spectrum["scale"] == scale].reset_index(drop=True).loc[k]
        read[f"{scale}_cos"] = float(cosines[k])
        read[f"{scale}_column"] = float(row["cross_clock_word"])
    return read


def test_cross_clock_word_misses_on_a_raw_row_what_log2_finds() -> None:
    """The raw caution of `structure.analyse`, on a word effect that is on both clocks, with
    no pace. Oracles: the planted truth (`_paced(pace=False)` on `log2`, `raw` and `level`)
    for the level check, and a golden master for the bars, measured on this code over arrays
    6000 to 6499.

    Level component 1 lies at a cosine above 0.7 with `v_h`: level holds the word effect.
    On log2 the component nearest `v_h` has a `cross_clock_word` above 0.8. On raw the
    component nearest `v_h` lies below 0.6 from it and its `cross_clock_word` is below 0.5:
    raw weighs each word by about `2 ** (alpha + beta)`, so its word loadings are not the
    ones level holds.

    Over arrays 6000 to 6499 the closest were 0.771 for the level cosine, 0.865 for log2's
    column, and 0.460 and 0.411 for raw's cosine and column. The median column was 0.94 on
    log2 and 0.09 on raw. Raw retained nothing in 6 of the 500. This is array 6000.

    Catches: `raw` read as `log2`; `cross_clock_*` set against the same clock."""
    read = _no_pace_reading(6000)

    print("\n" + ", ".join(f"{name} {value:.3f}" for name, value in read.items()))
    assert read["raw_rank"] >= 1 and read["level_rank"] >= 1, "precondition: both keep one"
    assert read["level_word"] > 0.7
    assert read["log2_column"] > 0.8
    assert read["raw_cos"] < 0.6 and read["raw_column"] < 0.5


# --------------------------------------------------------------------------
# Outline 5a: why spectral
# --------------------------------------------------------------------------


@pytest.mark.slow
def test_the_spectrum_finds_a_rank_one_interaction_the_f_test_misses() -> None:
    """Outline 5a: "a rank-one H at 1.5 d* was detected 90% of the time
    spectrally versus 47% by the omnibus F". 200 arrays of 20 by 200 with 12 seeds.

    Oracle for the F side: analytic. With independent noise the interaction F is noncentral
    with `lambda = S d^2 / sigma^2 = 2.25 sqrt((L - 1)(W - 1))`, so its power at 5% is known
    (0.446 here) and the measured rate must sit within `Z` binomial standard errors of it.
    That validates the instrument the spectral rule is set against.

    Asserted: the spectral rate is above 0.75 and beats the F rate by
    at least 0.2. Both rates are printed."""
    from scipy import stats

    n_seeds, n_arrays = 12, 200
    d = 1.5 * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(5)
    spectral: list[bool] = []
    omnibus: list[bool] = []
    for i in range(n_arrays):
        values = simulate(L, W, n_seeds, rng=rng, h=rank_one(L, W, d, rng)).values
        _, s, _ = svd(_h_hat(values))
        null_s = null_spectra(split_nulls(values, N_SPLITS, seed=i + 1))
        spectral.append(retained_rank(s, null_s) >= 1)
        omnibus.append(mean_squares(values)["p_value"] < 0.05)

    df1, df2 = (L - 1) * (W - 1), L * (W - 1) * (n_seeds - 1)
    power = float(stats.ncf.sf(stats.f.ppf(0.95, df1, df2), df1, df2, 2.25 * math.sqrt(df1)))
    spectral_rate, f_rate = float(np.mean(spectral)), float(np.mean(omnibus))
    print(
        f"\nrank one at 1.5 d*, {L}x{W}, S={n_seeds}, n={n_arrays}, {N_SPLITS} splits: "
        f"spectral {spectral_rate:.3f}, omnibus F {f_rate:.3f} (analytic power {power:.3f})"
    )
    assert abs(f_rate - power) < Z * math.sqrt(power * (1.0 - power) / n_arrays)
    assert spectral_rate > 0.75
    assert spectral_rate - f_rate >= 0.2


# --------------------------------------------------------------------------
# Singular values corrected for noise
# --------------------------------------------------------------------------

SPIKES = [(20, 200), (200, 20), (30, 40), (8, 8)]


def _observed(ratio: float, noise_sd: float, n_learners: int, n_words: int) -> float:
    """Where the spiked model puts a component of true size `ratio * d*`, in the limit.

    With `t` the true size over `noise_sd * sqrt(n)`, the observed size on that scale is
    `sqrt((1 + t^2)(b + t^2)) / t`. Written from the forward formula, so `debias` is checked
    against the map it claims to invert."""
    short, long = sorted((n_learners - 1, n_words - 1))
    b = short / long
    t2 = ratio**2 * math.sqrt(b)
    return noise_sd * math.sqrt(long) * math.sqrt((1.0 + t2) * (b + t2) / t2)


@pytest.mark.parametrize(("n_learners", "n_words"), SPIKES)
@pytest.mark.parametrize("ratio", [1.05, 1.5, 3.0, 10.0])
def test_debias_inverts_the_spiked_model(n_learners: int, n_words: int, ratio: float) -> None:
    """Oracle: analytic round trip. A true size `ratio * d*` is pushed through the forward
    formula of the spiked model, and `debias` must hand the true size back. `d*` on the scale
    of one entry of `H-hat` is `design.detection_threshold` with one seed."""
    noise_sd = 0.37
    d = ratio * detection_threshold(noise_sd, 1, n_learners, n_words)
    observed = np.array([_observed(ratio, noise_sd, n_learners, n_words)])

    assert observed[0] > d
    assert debias(observed, noise_sd, n_learners, n_words)[0] == pytest.approx(d, rel=1e-9)


@pytest.mark.parametrize(("n_learners", "n_words"), SPIKES)
@pytest.mark.parametrize("ratio", [1.05, 1.5, 3.0, 10.0])
def test_shrink_is_the_true_size_times_both_cosines(
    n_learners: int, n_words: int, ratio: float
) -> None:
    """Oracle: analytic, from another module. The weight that brings `w * u-hat v-hat^T`
    nearest `d * u v^T` is `d * cos(u, u-hat) * cos(v, v-hat)`, and
    `design.expected_alignment` gives both cosines in the limit. The shrinker must equal
    their product with `d`, and so sit below the debiased size."""
    noise_sd = 0.37
    d = ratio * detection_threshold(noise_sd, 1, n_learners, n_words)
    observed = np.array([_observed(ratio, noise_sd, n_learners, n_words)])
    cos_u, cos_v = expected_alignment(ratio, n_learners, n_words)

    shrunk = shrink(observed, noise_sd, n_learners, n_words)[0]

    assert shrunk == pytest.approx(d * cos_u * cos_v, rel=1e-9)
    assert shrunk < debias(observed, noise_sd, n_learners, n_words)[0] < observed[0]


def test_at_the_edge_nothing_is_kept_and_far_above_it_nothing_is_lost() -> None:
    """Oracle: hand computation and limits. With `L - 1 = 4`, `W - 1 = 16` and noise 0.5,
    `b = 1/4`, the scale is `0.5 * 4 = 2` and the edge is `2 * (1 + 1/2) = 3`. At or below 3
    both corrections give 0. Just above it both are small and positive. A singular value a
    thousand times the noise comes back unchanged to one part in a hundred thousand."""
    s = np.array([0.0, 2.0, 3.0, 3.0001, 3.5, 2000.0])

    true_size = debias(s, 0.5, 5, 17)
    weight = shrink(s, 0.5, 5, 17)

    np.testing.assert_array_equal(true_size[:3], 0.0)
    np.testing.assert_array_equal(weight[:3], 0.0)
    assert 0.0 < weight[3] < 0.1
    # At the edge the true size is d* = noise * (4 * 16) ** 0.25, and it jumps there from 0.
    assert true_size[3] == pytest.approx(0.5 * 64.0**0.25, rel=1e-2)
    assert (weight[3:] < true_size[3:]).all() and (true_size[3:] < s[3:]).all()
    assert true_size[5] == pytest.approx(2000.0, rel=1e-5)
    assert weight[5] == pytest.approx(2000.0, rel=1e-5)
    # Transposing the array changes nothing: only the two side lengths matter.
    np.testing.assert_allclose(debias(s, 0.5, 17, 5), true_size, rtol=1e-15)
    np.testing.assert_allclose(shrink(s, 0.5, 17, 5), weight, rtol=1e-15)


def test_the_corrections_refuse_an_array_with_no_noise_or_no_interaction() -> None:
    """Oracle: planted defects. A noise level of zero, a negative one and NaN are refused,
    and so is a side with a single unit. Without the refusal zero noise divides by zero and
    returns NaN for a singular value of 0."""
    s = np.array([1.0, 0.0])
    for function in (debias, shrink):
        for bad in (0.0, -1.0, math.nan):
            with pytest.raises(ValueError, match="noise_sd must be positive"):
                function(s, bad, 5, 9)
        with pytest.raises(ValueError, match="two learners and two words"):
            function(s, 1.0, 1, 9)


def test_shrinking_beats_truncation_and_debias_recovers_the_planted_size() -> None:
    """Twenty arrays of 20 by 200 with 12 seeds, one component at `3 d*`.

    Oracle: the planted `H` and its size `d`.

    * `denoise` at rank 1 is nearer the planted `H` in Frobenius norm than the rank-1
      truncation at the observed singular value, in every array.
    * The observed singular value overstates `d` by more than 10% on average (the limit says
      19%). `debias` brings the average within 5% of `d`, and at least 16 of the 20 arrays
      within 10% (measured over 200 arrays: 96% within 10%).

    The mean ratio of 20 arrays has a standard error near 0.01, so 5% is five of them."""
    n_seeds, n_arrays = 12, 20
    d = 3.0 * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(6)
    plain: list[float] = []
    corrected: list[float] = []
    error_shrunk: list[float] = []
    error_truncated: list[float] = []
    for i in range(n_arrays):
        truth = rank_one(L, W, d, rng)
        values = simulate(L, W, n_seeds, rng=rng, h=truth).values
        h = _h_hat(values)
        noise_sd = _noise_sd(split_nulls(values, N_SPLITS, seed=i + 1))
        u, s, v = svd(h)
        plain.append(float(s[0] / d))
        corrected.append(float(debias(s, noise_sd, L, W)[0] / d))
        error_shrunk.append(sum_squares(denoise(h, 1, 0.0, noise_sd) - truth))
        error_truncated.append(sum_squares(s[0] * np.outer(u[:, 0], v[:, 0]) - truth))

    within = sum(abs(ratio - 1.0) < 0.10 for ratio in corrected)
    print(
        f"\none component at 3 d* (d = {d:.3f}), {L}x{W}, S={n_seeds}, n={n_arrays}:\n"
        f"  observed s1 / d: mean {np.mean(plain):.3f}; debias / d: mean {np.mean(corrected):.3f}, "
        f"range {min(corrected):.3f} to {max(corrected):.3f}, within 10% in {within} of {n_arrays}\n"
        f"  squared distance from the planted H (d^2 = {d * d:.1f}): shrunk mean "
        f"{np.mean(error_shrunk):.2f}, truncated mean {np.mean(error_truncated):.2f}"
    )
    assert all(a < b for a, b in zip(error_shrunk, error_truncated, strict=True))
    assert np.mean(plain) > 1.10
    assert abs(np.mean(corrected) - 1.0) < 0.05
    assert within >= 16


@pytest.mark.slow
@pytest.mark.parametrize(
    ("ratio", "clustered", "low", "high"),
    [
        pytest.param(3.0, False, 0.95, 1.02, id="3d*-independent"),
        pytest.param(3.0, True, 1.05, 1.20, id="3d*-clustered"),
        pytest.param(6.0, False, 0.98, 1.02, id="6d*-independent"),
        pytest.param(6.0, True, 0.97, 1.03, id="6d*-clustered"),
    ],
)
def test_the_shrinker_fits_independent_noise_and_leaves_too_much_under_clusters(
    ratio: float, clustered: bool, low: float, high: float
) -> None:
    """`shrink` assumes independent noise. This measures what that costs. Two hundred arrays
    of 20 by 200 with 12 seeds and one planted component.

    Oracle: the planted component. For the estimated axes, the weight that brings the rebuilt
    component nearest the planted `H` is `u-hat^T H v-hat`. A shrinker that fits the noise
    gives that weight, so the ratio of `shrink(s1)` to it has a median of 1.

    Under independent noise it does, at `3 d*` and at `6 d*`. With clusters of 10 words
    correlated at 0.6 it leaves the weight too large at `3 d*`: part of the clustered noise
    is read as signal. At `6 d*` the misfit is gone, so it is a matter of components near
    the bar.

    The bounds are measured. The one that carries the finding is the lower bound under
    clusters at `3 d*`, 1.05. With 200 arrays the median has a standard error near 0.013, so
    1.05 is about four of them above 1."""
    n_seeds, n_arrays = 12, 200
    d = ratio * detection_threshold(1.0, n_seeds, L, W)
    noise = {"cluster_size": 10, "cluster_rho": 0.6} if clustered else {}
    rng = np.random.default_rng(30)
    ratios: list[float] = []
    for i in range(n_arrays):
        truth = rank_one(L, W, d, rng)
        values = simulate(L, W, n_seeds, rng=rng, h=truth, **noise).values
        u, s, v = svd(_h_hat(values))
        best = float(u[:, 0] @ truth @ v[:, 0])
        # 50 splits and not N_SPLITS: the nulls give one number here, their mean sum of squares.
        # With 200 each of the four medians reads within 0.002 of what it reads with 50.
        noise_sd = _noise_sd(split_nulls(values, 50, seed=i + 1))
        ratios.append(float(shrink(s[:1], noise_sd, L, W)[0] / best))

    median = float(np.median(ratios))
    print(
        f"\none component at {ratio} d*, {'clustered (10, 0.6)' if clustered else 'independent'} "
        f"noise, {L}x{W}, S={n_seeds}, n={n_arrays}: shrink(s1) over the best weight, median "
        f"{median:.3f}, quartiles {np.percentile(ratios, 25):.3f} to {np.percentile(ratios, 75):.3f}"
    )
    assert low < median < high


# --------------------------------------------------------------------------
# The denoised interaction and what is left of it
# --------------------------------------------------------------------------


def test_denoise_at_rank_zero_shrinks_every_entry_by_the_reliability() -> None:
    """Oracle: hand computation (outline 4.6, `H-tilde = rho * H-hat`). A reliability below
    zero says "mostly noise", and the predictor of that is zero everywhere, not a table with
    its sign turned."""
    h = np.array([[1.0, -1.0], [-1.0, 1.0]])

    np.testing.assert_array_equal(denoise(h, 0, 0.4, 1.0), 0.4 * h)
    np.testing.assert_array_equal(denoise(h, 0, -0.3, 1.0), np.zeros((2, 2)))


def test_denoise_keeps_the_leading_components_at_their_shrunk_weight() -> None:
    """Oracle: a reference written out from numpy's SVD. At rank 2 the result is the two
    leading outer products, each weighted by `shrink` of its singular value. It has rank 2
    and stays double centred. A rank the matrix cannot have is refused."""
    rng = np.random.default_rng(7)
    h = double_centre(_planted(6, 15, [9.0, 6.0], rng)[0] + rng.normal(size=(6, 15))).h
    noise_sd = 0.9

    fitted = denoise(h, 2, 0.5, noise_sd)

    left, singular, right = np.linalg.svd(h)
    weights = shrink(singular[:2], noise_sd, 6, 15)
    reference = weights[0] * np.outer(left[:, 0], right[0]) + weights[1] * np.outer(
        left[:, 1], right[1]
    )
    assert (weights > 0).all() and (weights < singular[:2]).all()
    np.testing.assert_allclose(fitted, reference, rtol=0, atol=1e-12)
    assert np.linalg.matrix_rank(fitted) == 2
    assert np.abs(fitted.sum(axis=0)).max() < 1e-12 and np.abs(fitted.sum(axis=1)).max() < 1e-12
    for bad in (-1, 6):
        with pytest.raises(ValueError, match="rank must lie"):
            denoise(h, bad, 0.5, noise_sd)


def test_residual_check_by_hand() -> None:
    """Oracle: hand computation. The four nulls are 1, 2, 3 and 4 times one matrix of sum of squares
    1 whose largest singular value is 1, so their sums of squares are 1, 4, 9, 16 and their largest
    singular values 1, 2, 3, 4. A residual of 2.5 times that matrix has sum of squares 6.25 and
    largest singular value 2.5: two of the four nulls are at or below it on both counts."""
    unit = np.outer([1.0, -1.0], [1.0, 0.0, -1.0]) / 2.0
    nulls = np.stack([k * unit for k in (1.0, 2.0, 3.0, 4.0)])
    h = 4.5 * unit
    h_denoised = 2.0 * unit

    check = residual_check(h, h_denoised, nulls)

    assert set(check) == {
        "residual_sum_squares",
        "residual_sum_squares_percentile",
        "residual_top_singular_value",
        "residual_top_percentile",
    }
    assert check["residual_sum_squares"] == pytest.approx(6.25, rel=1e-12)
    assert check["residual_top_singular_value"] == pytest.approx(2.5, rel=1e-12)
    assert check["residual_sum_squares_percentile"] == 50.0
    assert check["residual_top_percentile"] == 50.0
    # A residual equal to a null counts that null as "at or below".
    assert residual_check(3.0 * unit, 0.0 * unit, nulls)["residual_top_percentile"] == 75.0


def test_residual_check_flags_a_component_left_behind_and_passes_a_fit() -> None:
    """Outline 5a: "the residual must match the seed-split null".
    Ten arrays of 20 by 200 with 12 seeds, one component planted at `6 d*`.

    Oracle: the planted component.

    * Left behind (denoised at rank 0): the residual's largest singular value is above every
      null's, in every array. The check can find what it is for.
    * Fitted (rank 1): the largest singular value falls among the nulls. Its percentile has a
      median between 5 and 90.

    The residual does NOT match the null in sum of squares, and this test holds that to the code. A
    fitted component takes about `(L + W - 2) / ((L - 1)(W - 1))` of the noise sum of squares with
    it, 5.8% here, and the null sums of squares of one array spread by about 2%. So the residual
    sum of squares over the mean null sum of squares averages near 0.94, and its percentile is low.
    The bounds on that ratio are the analytic share give or take 0.03, several times the standard
    error of a mean of ten."""
    n_seeds, n_arrays = 12, 10
    d = 6.0 * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(8)
    left_top: list[float] = []
    fit_top: list[float] = []
    fit_sum_squares: list[float] = []
    sum_squares_ratio: list[float] = []
    null_spread: list[float] = []
    for i in range(n_arrays):
        values = simulate(L, W, n_seeds, rng=rng, h=rank_one(L, W, d, rng)).values
        h = _h_hat(values)
        nulls = split_nulls(values, N_SPLITS, seed=i + 1)
        null_sum_squares = np.sum(nulls**2, axis=(1, 2))
        null_spread.append(float(null_sum_squares.std(ddof=1) / null_sum_squares.mean()))
        noise_sd = _noise_sd(nulls)
        left = residual_check(h, denoise(h, 0, reliability(h, nulls), noise_sd), nulls)
        fitted = residual_check(h, denoise(h, 1, 0.0, noise_sd), nulls)
        left_top.append(left["residual_top_percentile"])
        fit_top.append(fitted["residual_top_percentile"])
        fit_sum_squares.append(fitted["residual_sum_squares_percentile"])
        sum_squares_ratio.append(fitted["residual_sum_squares"] / float(null_sum_squares.mean()))

    taken = (L + W - 2) / ((L - 1) * (W - 1))
    print(
        f"\none component at 6 d*, {L}x{W}, S={n_seeds}, n={n_arrays}: left behind, top "
        f"percentile {min(left_top):.1f} to {max(left_top):.1f}; fitted, top percentile median "
        f"{np.median(fit_top):.1f} (range {min(fit_top):.1f} to {max(fit_top):.1f}), "
        f"sum of squares percentile median {np.median(fit_sum_squares):.1f} "
        f"(max {max(fit_sum_squares):.1f}), residual sum of squares over the nulls' mean "
        f"{np.mean(sum_squares_ratio):.4f} (1 - share = {1 - taken:.4f}); null sums of squares "
        f"spread by {min(null_spread):.4f} to {max(null_spread):.4f} of their mean"
    )
    assert min(left_top) == 100.0
    assert 5.0 < np.median(fit_top) < 90.0
    assert max(fit_top) - min(fit_top) > 50.0
    assert np.median(fit_sum_squares) < 25.0
    assert abs(np.mean(sum_squares_ratio) - (1.0 - taken)) < 0.03
    assert max(null_spread) < 0.6 * taken


# --------------------------------------------------------------------------
# Matching, rotation, replication
# --------------------------------------------------------------------------


def test_match_components_undoes_a_planted_permutation_and_sign_flip() -> None:
    """Oracle: the planted relabelling. Four loading vectors are shuffled,
    two are negated and a little noise is added. The order and signs that come back must be
    exactly the ones that undo it, and the realigned columns then agree with the originals."""
    rng = np.random.default_rng(9)
    reference = _axes(50, 4, rng)
    permutation = np.array([2, 0, 3, 1])
    flips = np.array([1.0, -1.0, -1.0, 1.0])
    other = reference[:, permutation] * flips + 0.01 * rng.normal(size=(50, 4))

    order, signs = match_components(reference, other)

    # other[:, j] holds reference[:, permutation[j]], so reference column k sits at argsort.
    np.testing.assert_array_equal(order, np.argsort(permutation))
    np.testing.assert_array_equal(signs, flips[np.argsort(permutation)])
    aligned = other[:, order] * signs
    assert (np.sum(aligned * reference, axis=0) > 0.99).all()


def test_match_components_pairs_one_to_one_and_refuses_unequal_shapes() -> None:
    """Oracle: hand computation. Reference columns are `e1` and `e2`. The other matrix has
    cosines 0.7 and 0.6 with `e1` and 0.6 and 0.1 with `e2`. Taking the best pair first gives
    `e1` the 0.7 and leaves `e2` the 0.1, total 0.8. The best assignment crosses them, 0.6
    and 0.6, total 1.2. The second column is negated, so its sign must come back as -1."""
    reference = np.eye(3)[:, :2]
    other = np.array([[0.7, -0.6], [0.6, -0.1], [math.sqrt(0.15), -math.sqrt(0.63)]])

    order, signs = match_components(reference, other)

    np.testing.assert_array_equal(order, [1, 0])
    np.testing.assert_array_equal(signs, [-1.0, 1.0])
    with pytest.raises(ValueError, match="one shape"):
        match_components(reference, other[:, :1])


def test_varimax_recovers_a_planted_simple_structure() -> None:
    """Oracle: a planted simple structure. Thirty units load on three axes,
    ten each and nowhere else, which is the shape varimax looks for. The copy handed in is
    that structure turned by a random rotation. What comes back must be the structure, up to
    the order and sign of its columns, and `rotation` must be the matrix that does it.

    Tolerance: the sweep stops when the criterion gains less than `1e-12` of itself. The
    criterion is flat at its top, so the loadings are settled to about the square root of
    that, `1e-6`."""
    rng = np.random.default_rng(10)
    simple = np.zeros((30, 3))
    for axis in range(3):
        simple[10 * axis : 10 * (axis + 1), axis] = rng.uniform(0.5, 1.5, size=10)
    simple /= np.linalg.norm(simple, axis=0)
    turn = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    mixed = simple @ turn
    # The mixed copy is not simple: every unit loads on every axis.
    assert np.abs(mixed).min() > 1e-3

    rotated, rotation = varimax(mixed)

    np.testing.assert_allclose(rotated, mixed @ rotation, rtol=0, atol=1e-12)
    np.testing.assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1e-12)
    order, signs = match_components(simple, rotated)
    np.testing.assert_allclose(rotated[:, order] * signs, simple, rtol=0, atol=1e-6)

    def spread(loadings: np.ndarray) -> float:
        return float(np.sum(np.var(loadings**2, axis=0)))

    assert spread(rotated) > 1.5 * spread(mixed)
    assert spread(rotated) == pytest.approx(spread(simple), rel=1e-10)


def test_varimax_leaves_a_single_axis_alone() -> None:
    """Oracle: the definition. One axis has nothing to rotate against, so it comes back as
    it went in, with the identity as its rotation (outline 5a: rank one fixes the axis up to
    sign)."""
    column = np.random.default_rng(11).normal(size=(9, 1))

    rotated, rotation = varimax(column)

    np.testing.assert_array_equal(rotated, column)
    np.testing.assert_array_equal(rotation, np.eye(1))
    with pytest.raises(ValueError, match="loading matrix"):
        varimax(column[:, 0])


@pytest.mark.parametrize(("ratio", "tolerance"), [(6.0, 0.04), (3.0, 0.08)], ids=["6d*", "3d*"])
def test_a_real_component_replicates_between_seed_halves_and_noise_does_not(
    ratio: float, tolerance: float
) -> None:
    """Outline 5a: retained loadings "must replicate between disjoint seed
    halves". 20 by 200 with 12 seeds, one planted component, 30 splits.

    Oracle: the planted component, and an analytic value. A half holds half the seeds, so
    the component sits at `ratio / sqrt(2)` thresholds there. Two halves have independent
    noise, so the cosine between them is the product of each one's cosine with the truth:
    `design.expected_alignment(ratio / sqrt(2), L, W)` squared. That is 0.98 for learners and
    0.85 for words at `6 d*`, and 0.89 and 0.55 at `3 d*`. The measured medians must be
    within the tolerance of that, which is about three times the scatter between arrays.

    The strong component is above 0.8 on both sides. The one at `3 d*`
    is not, on the word side, and is real all the same: 0.8 is no bar for a component near
    the threshold.

    Control: the same shape with nothing planted. Its leading "component" does not come
    back: the word cosine stays under 0.2 (measured 0.05)."""
    n_seeds = 12
    d = ratio * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(12)
    planted = simulate(L, W, n_seeds, rng=rng, h=rank_one(L, W, d, rng)).values
    empty = simulate(L, W, n_seeds, rng=rng).values

    learner, word = split_half_stability(planted, 1, 30, seed=1)
    noise_learner, noise_word = split_half_stability(empty, 1, 30, seed=1)

    limit_u, limit_v = (c * c for c in expected_alignment(ratio / math.sqrt(2.0), L, W))
    print(
        f"\nsplit-half cosine, {L}x{W}, S={n_seeds}, 30 splits: one component at {ratio} d* "
        f"learner {learner[0]:.3f} (limit {limit_u:.3f}), word {word[0]:.3f} (limit "
        f"{limit_v:.3f}); nothing planted learner {noise_learner[0]:.3f}, word {noise_word[0]:.3f}"
    )
    assert learner.shape == (1,) and word.shape == (1,)
    assert abs(learner[0] - limit_u) < tolerance and abs(word[0] - limit_v) < tolerance
    if ratio == 6.0:
        assert learner[0] > 0.8 and word[0] > 0.8
    else:
        assert learner[0] > 0.8 > word[0] > 0.4
    assert noise_word[0] < 0.2 and noise_learner[0] < 0.5


def test_split_half_stability_shapes_repeats_and_refusals() -> None:
    """Oracle: invariants. One cosine per asked component and side, each in `[0, 1]`. The
    same seed gives the same medians and another seed does not. Rank 0 asks for nothing and
    gets two empty arrays. A rank the array cannot have is refused, and so is an array with
    a single seed, which cannot be halved."""
    rng = np.random.default_rng(13)
    h, _, _ = _planted(6, 15, [8.0, 5.0], rng)
    values = simulate(6, 15, 7, rng=rng, h=h).values

    learner, word = split_half_stability(values, 2, 20, seed=3)

    assert learner.shape == (2,) and word.shape == (2,)
    assert ((learner >= 0) & (learner <= 1 + 1e-12)).all()
    assert ((word >= 0) & (word <= 1 + 1e-12)).all()
    again = split_half_stability(values, 2, 20, seed=3)
    np.testing.assert_array_equal(again[0], learner)
    np.testing.assert_array_equal(again[1], word)
    assert not np.array_equal(split_half_stability(values, 2, 20, seed=4)[1], word)
    none = split_half_stability(values, 0, 20, seed=3)
    assert none[0].shape == (0,) and none[1].shape == (0,)
    with pytest.raises(ValueError, match="rank must lie"):
        split_half_stability(values, 6, 20, seed=3)
    with pytest.raises(ValueError, match="at least two"):
        split_half_stability(values[:, :, :1], 1, 20, seed=3)
    with pytest.raises(ValueError, match="at least one split"):
        split_half_stability(values, 1, 0, seed=3)


def test_split_half_stability_by_hand_on_seeds_that_only_scale_their_run() -> None:
    """Oracle: hand computation, checked here by listing every split.

    `values[l, w, s] = c[s] * u[l] * v[w]`, with three seeds, `c = (1, 1, 4)` and learner
    loadings `u = (1, -1, 0) / sqrt(2)`. A half is one seed, so the `H-hat` of a half is
    `centred(a * u) v^T`, where `a[l]` is the `c` of the seed that learner `l` put in that
    half. The word cosine between the halves is exactly 1. The learner cosine takes one of
    three values, by what learners 1 and 2 drew for their first and second half:

    * both drew alike, 3 splits in 9: the cosine is 1;
    * just one of them drew the two seeds with `c = 1`, 4 in 9:
      `y = 5 sqrt(3) / (2 sqrt(21)) = 0.9449`;
    * one drew `(1, 4)` and the other `(4, 1)`, 2 in 9: `z = 33 / 42 = 0.7857`.

    So `y` holds every split from the 22nd to the 67th percentile, and the median over 200
    splits is `y` to rounding. Three defects would each give another number:

    * one halving shared by all learners makes both draw alike in every split, and gives 1;
    * the mean over splits is `(3 + 4 y + 2 z) / 9 = 0.928`;
    * with three seeds one is left out of both halves. Were it to join the second half, that
      half would be the mean of two seeds and the cosine would be 1 in 5 splits of 9.
    """
    c = np.array([1.0, 1.0, 4.0])
    u = np.array([1.0, -1.0, 0.0]) / math.sqrt(2.0)
    v = np.array([2.0, -1.0, 0.5, -1.5])
    values = c[None, None, :] * u[:, None, None] * v[None, :, None]
    y = 5.0 * math.sqrt(3.0) / (2.0 * math.sqrt(21.0))
    z = 33.0 / 42.0

    # Every way to give each of the three learners a first and a second seed: 6 ** 3.
    by_hand: list[float] = []
    for picks in itertools.product(itertools.permutations(range(3), 2), repeat=3):
        first = np.array([c[pick[0]] for pick in picks]) * u
        second = np.array([c[pick[1]] for pick in picks]) * u
        first, second = first - first.mean(), second - second.mean()
        by_hand.append(abs(first @ second) / (np.linalg.norm(first) * np.linalg.norm(second)))
    atoms, counts = np.unique(np.round(by_hand, 12), return_counts=True)
    np.testing.assert_allclose(atoms, [z, y, 1.0], rtol=0, atol=1e-12)
    assert counts.tolist() == [48, 96, 72]
    assert np.mean(by_hand) == pytest.approx((3.0 + 4.0 * y + 2.0 * z) / 9.0, abs=1e-12)
    assert np.mean(by_hand) < y - 0.01

    learner, word = split_half_stability(values, 1, 200, seed=1)

    assert word[0] == pytest.approx(1.0, abs=1e-12)
    assert learner[0] == pytest.approx(y, abs=1e-12)


def test_components_that_trade_places_between_halves_are_matched_first() -> None:
    """Oracle: hand construction. Two components whose order is certain to differ between
    the two halves of every split, while their axes do not move.

    `values[l, w, s] = (1 + g c[s]) u1[l] v1[w] + (1 - g c[s]) u2[l] v2[w]`, with `u1` on the
    first six learners and `u2` on the last six, four seeds, `c` summing to zero and
    `g = 0.001`. A seed makes one component a little larger and the other as much smaller.
    Because the two learner axes share no learner, each half's `H-hat` has word axes `v1`
    and `v2` whatever seeds each learner drew, to about `g ** 2`. Because `c` sums to zero,
    what a learner's first half adds to a component its second half takes away, so the
    component that leads in one half trails in the other.

    Matched, every cosine is 1 on both sides. Compared column `k` with column `k`, every
    cosine would be that of `v1` with `v2`, which is 0, and likewise for the learners.

    Control, by hand: with seeds 0 and 1 against seeds 2 and 3 for every learner, the leading
    word axis of one half is the second of the other."""
    rng = np.random.default_rng(18)
    u = np.zeros((12, 2))
    u[:6, 0] = _axes(6, 1, rng)[:, 0]
    u[6:, 1] = _axes(6, 1, rng)[:, 0]
    v = _axes(10, 2, rng)
    c = np.array([3.0, 1.0, -1.5, -2.5])
    sizes = 1.0 + 0.001 * np.stack([c, -c])
    values = np.einsum("ks,lk,wk->lws", sizes, u, v)

    _, _, first = svd(_h_hat(values[:, :, :2]))
    _, _, second = svd(_h_hat(values[:, :, 2:]))
    np.testing.assert_allclose(np.abs(first[:, :2].T @ second[:, :2]), [[0, 1], [1, 0]], atol=1e-4)

    learner, word = split_half_stability(values, 2, 100, seed=1)

    np.testing.assert_allclose(learner, 1.0, rtol=0, atol=1e-4)
    np.testing.assert_allclose(word, 1.0, rtol=0, atol=1e-4)


def test_components_are_matched_on_the_word_side() -> None:
    """Oracle: a reference simulated here, and the beta law of a chance cosine.

    With no interaction, the ten leading "components" of two seed halves are two unrelated
    sets of ten directions at right angles. Matching on the word side picks, among the ten by
    ten chance cosines over 200 words, the one-to-one pairing with the largest sum. That
    lifts the word cosines well above chance: the reference draws such sets at random and
    pairs them with scipy's assignment solver (median 0.12, against 0.05 for one chance
    cosine in 199 dimensions).

    The learner cosines are then read off a pairing that was chosen without looking at them,
    so they sit at chance for 19 dimensions: the square of a chance cosine in `d` dimensions
    is beta distributed with parameters `1 / 2` and `(d - 1) / 2`, whose median gives 0.16.

    Matching on the learner side would turn the two around: learner cosines near 0.41, the
    best pairing in 19 dimensions, and word cosines at their chance of 0.05."""
    from scipy import stats
    from scipy.optimize import linear_sum_assignment

    rank = 10
    values = simulate(L, W, 12, rng=np.random.default_rng(19)).values

    learner, word = split_half_stability(values, rank, 100, seed=1)

    rng = np.random.default_rng(20)
    paired: list[float] = []
    for _ in range(300):
        cosine = np.abs(_axes(W, rank, rng).T @ _axes(W, rank, rng))
        rows, columns = linear_sum_assignment(-cosine)
        paired.extend(cosine[rows, columns])
    best_word = float(np.median(paired))
    chance_word = math.sqrt(stats.beta.ppf(0.5, 0.5, (W - 2) / 2.0))
    chance_learner = math.sqrt(stats.beta.ppf(0.5, 0.5, (L - 2) / 2.0))
    print(
        f"\nno H, rank {rank} asked, {L}x{W}: word {word.round(3).tolist()} (best pairing "
        f"{best_word:.3f}, chance {chance_word:.3f}); learner median {np.median(learner):.3f} "
        f"(chance {chance_learner:.3f})"
    )
    assert best_word > 2.0 * chance_word
    np.testing.assert_allclose(word, best_word, rtol=0, atol=0.03)
    assert abs(float(np.median(learner)) - chance_learner) < 0.05


def test_bootstrap_loadings_are_lined_up_and_as_wide_as_the_real_error() -> None:
    """Outline 5b: "propagate seed variability into the loadings". 20 by 200 with 12 seeds,
    one component at `6 d*`, 100 draws.

    Oracles. Invariants: every draw is a unit vector on each side, and its word loadings
    have a positive cosine with the full-data ones (matched in sign, so no draw is a mirror
    image). A planted truth: the root mean square of the bootstrap standard deviations of
    the word loadings must be the size of their real error, within 30% (measured over 20
    arrays with random axes: 0.85 to 0.99 of it).

    The planted word axis is built to defeat the sign rule of `svd`: its two largest loadings
    tie, with opposite signs, so noise decides which one leads and the rule flips from draw
    to draw. Only the matching keeps the draws aligned. The test shows the trap is live: a
    fair share of the matched draws have a NEGATIVE largest loading, which is the rule
    overruled. With those draws left as the rule had them, the spread is several times the
    real error."""
    n_seeds, n_draws = 12, 100
    d = 6.0 * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(14)
    v_true = 0.3 * _axes(W, 1, rng)[:, 0]
    v_true[:2] = 0.6, -0.6
    v_true -= v_true.mean()
    v_true /= np.linalg.norm(v_true)
    truth = d * np.outer(_axes(L, 1, rng)[:, 0], v_true)
    values = simulate(L, W, n_seeds, rng=rng, h=truth).values

    u_boot, v_boot = bootstrap_loadings(values, 1, n_draws, seed=1)

    assert u_boot.shape == (n_draws, L, 1) and v_boot.shape == (n_draws, W, 1)
    np.testing.assert_allclose(np.linalg.norm(u_boot, axis=1), 1.0, rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(v_boot, axis=1), 1.0, rtol=1e-12)
    _, _, v_full = svd(_h_hat(values))
    draws = v_boot[:, :, 0]
    assert (draws @ v_full[:, 0] > 0).all()
    largest = draws[np.arange(n_draws), np.abs(draws).argmax(axis=1)]
    overruled = float(np.mean(largest < 0))

    sign = 1.0 if v_full[:, 0] @ v_true > 0 else -1.0
    real_error = math.sqrt(np.mean((v_full[:, 0] - sign * v_true) ** 2))
    spread = math.sqrt(np.mean(draws.std(axis=0, ddof=1) ** 2))
    by_the_rule = draws * np.where(largest < 0, -1.0, 1.0)[:, None]
    unmatched = math.sqrt(np.mean(by_the_rule.std(axis=0, ddof=1) ** 2))
    print(
        f"\nbootstrap, one component at 6 d*, {L}x{W}, S={n_seeds}, {n_draws} draws: word "
        f"loading sd {spread:.4f}, real error {real_error:.4f}, ratio {spread / real_error:.3f};"
        f" sign rule overruled in {overruled:.2f} of draws; spread with signs as the rule had "
        f"them, over the real error: {unmatched / real_error:.2f}"
    )
    assert 0.1 < overruled < 0.9
    assert 0.7 < spread / real_error < 1.3
    assert unmatched / real_error > 2.0

    again = bootstrap_loadings(values, 1, 5, seed=1)
    np.testing.assert_array_equal(again[1], v_boot[:5])
    with pytest.raises(ValueError, match="at least one bootstrap"):
        bootstrap_loadings(values, 1, 0, seed=1)


def test_bootstrap_resamples_each_learner_on_its_own() -> None:
    """Oracle: algebra. In the array `values[l, w, s] = c[s] * u[l] * v[w]` a seed only
    scales its run. Resampling a learner's seeds rescales that learner's row of `H-hat` and
    nothing else, so the word loadings of every draw are exactly `v`. If every learner drew
    the same seeds, all rows would be rescaled alike and the learner loadings would not move
    either. Drawn separately, the rows are rescaled by different amounts and the learner
    loadings do move.

    So: the word loadings have no spread, and the learner loadings have some. Seeds are
    replicates of one learner. Position 3 of one learner shares nothing with position 3 of
    another, and a bootstrap that resampled positions jointly would say they did."""
    rng = np.random.default_rng(15)
    u, v = _axes(6, 1, rng)[:, 0], _axes(9, 1, rng)[:, 0]
    c = 1.0 + 0.5 * np.where(np.arange(8) % 2, 1.0, -1.0)
    values = c[None, None, :] * u[:, None, None] * v[None, :, None]

    u_boot, v_boot = bootstrap_loadings(values, 1, 50, seed=1)

    np.testing.assert_allclose(np.abs(v_boot[:, :, 0] @ v), 1.0, rtol=0, atol=1e-12)
    assert v_boot[:, :, 0].std(axis=0, ddof=1).max() < 1e-12
    assert u_boot[:, :, 0].std(axis=0, ddof=1).max() > 0.01


@pytest.mark.slow
def test_bootstrap_spread_near_the_bar_is_close_for_words_and_wide_for_learners() -> None:
    """How far a bootstrap standard deviation can be read as the error of a loading. Forty
    arrays of 20 by 200 with 12 seeds, one component at `3 d*`, 200 draws each.

    Oracle: the planted axes. Per array and side, the root mean square of the bootstrap
    standard deviations is set over the root mean square of the real error of the full-data
    loadings. A ratio of 1 is a spread that can be read as the error.

    On the word side the median ratio is a little under 1 (measured 0.91). On the learner
    side it is over 1 (measured 1.3 to 1.5 in runs of 20 arrays): with 20 learners and a
    component this close to the bar, the spread overstates the error. The bounds are
    measured, and hold the figures in the `bootstrap_loadings` docstring to the code."""
    n_seeds, n_arrays, n_draws = 12, 40, 200
    d = 3.0 * detection_threshold(1.0, n_seeds, L, W)
    rng = np.random.default_rng(31)
    ratios: dict[str, list[float]] = {"learner": [], "word": []}
    for i in range(n_arrays):
        u_true, v_true = _axes(L, 1, rng)[:, 0], _axes(W, 1, rng)[:, 0]
        values = simulate(L, W, n_seeds, rng=rng, h=d * np.outer(u_true, v_true)).values
        u, _, v = svd(_h_hat(values))
        u_boot, v_boot = bootstrap_loadings(values, 1, n_draws, seed=i + 1)
        for side, estimate, true, boot in (
            ("learner", u[:, 0], u_true, u_boot[:, :, 0]),
            ("word", v[:, 0], v_true, v_boot[:, :, 0]),
        ):
            sign = 1.0 if estimate @ true > 0 else -1.0
            real_error = math.sqrt(np.mean((estimate - sign * true) ** 2))
            spread = math.sqrt(np.mean(boot.std(axis=0, ddof=1) ** 2))
            ratios[side].append(spread / real_error)

    word, learner = float(np.median(ratios["word"])), float(np.median(ratios["learner"]))
    print(
        f"\nbootstrap sd over real error, one component at 3 d*, {L}x{W}, S={n_seeds}, "
        f"n={n_arrays}, {n_draws} draws: word median {word:.3f} (range {min(ratios['word']):.3f}"
        f" to {max(ratios['word']):.3f}), learner median {learner:.3f} (range "
        f"{min(ratios['learner']):.3f} to {max(ratios['learner']):.3f})"
    )
    assert 0.82 < word < 1.0
    assert 1.1 < learner < 1.8


# --------------------------------------------------------------------------
# The stage, as tables
# --------------------------------------------------------------------------

CONFIGS = tuple(f"c{i:02d}" for i in range(12))
WORDS = tuple(f"w{i:02d}" for i in range(40))


def _two_scale_arrays(
    sizes: list[float], seed: int
) -> tuple[dict[str, AcquisitionArray], np.ndarray, np.ndarray, np.ndarray]:
    """A 12 by 40 by 10 array on both scales with components planted on the log2 scale.

    `sizes` are in units of `d*`. Everything is small beside the grand mean of 10: main
    effects 0.02, noise 0.01. `2 ** x` is then a straight line to within the noise, so both
    scales hold the same interaction and a component must show on both. Returns the arrays
    and the planted `H`, `u` and `v` on the log2 scale.
    """
    rng = np.random.default_rng(seed)
    sigma, n_seeds = 0.01, 10
    d_star = detection_threshold(sigma, n_seeds, len(CONFIGS), len(WORDS))
    h, u, v = _planted(len(CONFIGS), len(WORDS), [x * d_star for x in sizes], rng)
    values = simulate(
        len(CONFIGS), len(WORDS), n_seeds, rng=rng, sigma=sigma, h=h, alpha_sd=0.02, beta_sd=0.02
    ).values
    stacks = stack_labels(len(CONFIGS), n_seeds)
    arrays = {
        "log2": AcquisitionArray(values, CONFIGS, WORDS, scale="log2", stacks=stacks),
        "raw": AcquisitionArray(2.0**values, CONFIGS, WORDS, scale="raw", stacks=stacks),
    }
    return arrays, h, u, v


def _matrix(frame, value: str, rows: str = "config", columns: str = "word") -> np.ndarray:
    """A long table laid back out as its matrix, in label order."""
    return frame.pivot(index=rows, columns=columns, values=value).to_numpy(dtype=np.float64)


def test_analyse_writes_three_tables_that_agree_with_each_other() -> None:
    """Oracles: the three schemas, the planted components, references
    computed here from `variance` and numpy, and identities that tie the tables together.

    Two components are planted at 8 and 5 thresholds on the log2 scale, in an array small
    enough that both scales hold the same interaction. The retained rank is asserted to be
    at least 2, not exactly 2: the rule can run past it.

    The identities: `spectrum` holds every component and its singular values are numpy's;
    the bar is the 95th percentile of the very nulls Stage 4 draws; the retained flags are a
    prefix; the stability and `loading_sd` columns are the public functions on the stage's
    own split count, draw count and seed (`ddof=1`); the retained loadings with their
    `shrunk_value` rebuild `denoised`; the rotated loadings are one turn of the components
    that have weight, each word loading weighed by its `shrunk_value`, and rebuild
    `denoised` as well; the sign rule holds."""
    arrays, _, u_true, v_true = _two_scale_arrays([8.0, 5.0], seed=15)
    n_learners, n_words, n_components = len(CONFIGS), len(WORDS), len(CONFIGS) - 1

    spectrum, loadings, denoised, report = analyse(arrays, n_splits=100, n_bootstrap=40, seed=7)

    for table, frame in (("spectrum", spectrum), ("loadings", loadings), ("denoised", denoised)):
        schemas.validate(frame, table)
        assert list(frame.columns) == list(schemas.column_names(table))
        assert not frame.duplicated(list(schemas.PRIMARY_KEYS[table])).any()
    assert list(report) == ["log2", "raw"]
    json.dumps(report)

    for scale, array in arrays.items():
        rows = spectrum[spectrum["scale"] == scale].reset_index(drop=True)
        rank = report[scale]["rank"]
        parts = double_centre(cell_means(array.values))
        nulls = split_nulls(array.values, 100, seed=7)
        null_s = np.stack([np.linalg.svd(null, compute_uv=False)[:n_components] for null in nulls])
        singular = np.linalg.svd(parts.h, compute_uv=False)[:n_components]

        # spectrum: every component, numpy's singular values, the bar of Stage 4's own nulls
        assert rows["component"].tolist() == list(range(1, n_components + 1))
        np.testing.assert_allclose(rows["singular_value"], singular, rtol=1e-10)
        np.testing.assert_allclose(rows["null_mean"], null_s.mean(axis=0), rtol=1e-10)
        np.testing.assert_allclose(rows["null_p95"], np.percentile(null_s, 95, axis=0), rtol=1e-10)
        retained = rows["retained"].to_numpy()
        assert rank >= 2 and retained.sum() == rank and retained[:rank].all()
        assert (singular[:rank] > rows["null_p95"].to_numpy()[:rank]).all()
        if rank < n_components:
            assert singular[rank] <= rows["null_p95"][rank]

        # columns that are zero or null exactly when the component is not retained
        assert (rows.loc[~retained, ["shrunk_value", "variance_share"]] == 0.0).all().all()
        for column in ("stability_learner", "stability_word"):
            assert rows.loc[~retained, column].isna().all()
            assert rows.loc[retained, column].between(0.0, 1.0 + 1e-12).all()
        for column in ("cross_scale_learner", "cross_scale_word"):
            assert rows.loc[~retained, column].isna().all()
            assert rows.loc[retained, column].notna().all()

        # the two planted components: found on both scales, with the planted variance shares
        print(
            f"\n{scale}: rank {rank}; shares {rows.loc[:1, 'variance_share'].round(3).tolist()}"
            f" (planted 0.719, 0.281); stability word "
            f"{rows.loc[: rank - 1, 'stability_word'].round(3).tolist()}; shrunk "
            f"{rows.loc[: rank - 1, 'shrunk_value'].round(4).tolist()}"
        )
        assert (rows.loc[:1, ["cross_scale_learner", "cross_scale_word"]] > 0.95).all().all()
        assert (rows.loc[:1, ["stability_learner", "stability_word"]] > 0.8).all().all()
        assert (rows.loc[:1, "shrunk_value"] > 0.0).all()
        assert (rows["shrunk_value"] < rows["singular_value"]).all()
        np.testing.assert_allclose(
            rows.loc[:1, "variance_share"], [64.0 / 89.0, 25.0 / 89.0], rtol=0, atol=0.08
        )
        # both corrections use the noise level of the nulls, by the contract's formula
        noise_sd = _noise_sd(nulls)
        true_sum_squares = sum_squares(parts.h) - float(
            np.mean([sum_squares(null) for null in nulls])
        )
        np.testing.assert_allclose(
            rows["shrunk_value"][:rank], shrink(singular[:rank], noise_sd, n_learners, n_words)
        )
        np.testing.assert_allclose(
            rows["variance_share"][:rank],
            debias(singular[:rank], noise_sd, n_learners, n_words) ** 2 / true_sum_squares,
        )
        assert rows["align_alpha"].between(0.0, 1.0).all()
        assert rows["align_beta"].between(0.0, 1.0).all()

        # loadings: retained components only, unit length, signed by the rule
        side = loadings[loadings["scale"] == scale]
        assert len(side) == rank * (n_learners + n_words)
        assert sorted(side["component"].unique()) == list(range(1, rank + 1))
        u = _matrix(side[side["side"] == "learner"], "loading", "label", "component")
        v = _matrix(side[side["side"] == "word"], "loading", "label", "component")
        u_rot = _matrix(side[side["side"] == "learner"], "loading_rotated", "label", "component")
        v_rot = _matrix(side[side["side"] == "word"], "loading_rotated", "label", "component")
        assert u.shape == (n_learners, rank) and v.shape == (n_words, rank)
        np.testing.assert_allclose(np.linalg.norm(u, axis=0), 1.0, rtol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(v, axis=0), 1.0, rtol=1e-10)
        assert (v[np.abs(v).argmax(axis=0), np.arange(rank)] > 0).all()
        left, _, right = np.linalg.svd(parts.h, full_matrices=False)
        truncation = (left[:, :rank] * singular[:rank]) @ right[:rank]
        tolerance = 1e-9 * singular[0]
        np.testing.assert_allclose((u * singular[:rank]) @ v.T, truncation, rtol=0, atol=tolerance)
        assert (side["loading_sd"] > 0).all() and np.isfinite(side["loading_sd"]).all()

        # the planted axes lie in the plane of the first two loadings
        assert (np.linalg.norm(u[:, :2].T @ u_true, axis=0) > 0.9).all()
        assert (np.linalg.norm(v[:, :2].T @ v_true, axis=0) > 0.8).all()

        # stability and loading_sd: the public functions on the stage's own counts and seed
        cosines = split_half_stability(array.values, rank, 100, seed=7)
        np.testing.assert_array_equal(rows["stability_learner"].to_numpy()[:rank], cosines[0])
        np.testing.assert_array_equal(rows["stability_word"].to_numpy()[:rank], cosines[1])
        u_boot, v_boot = bootstrap_loadings(array.values, rank, 40, seed=7)
        for name, boot in (("learner", u_boot), ("word", v_boot)):
            spread = _matrix(side[side["side"] == name], "loading_sd", "label", "component")
            np.testing.assert_allclose(spread, np.std(boot, axis=0, ddof=1), rtol=1e-12)
            # 40 draws: dividing by 40 and not by 39 would read 1.3% low
            assert not np.allclose(spread, np.std(boot, axis=0, ddof=0), rtol=1e-3)

        # rotation: the components with weight turn among themselves, the others stay put
        shrunk = rows["shrunk_value"].to_numpy()[:rank]
        live = shrunk > 0
        assert live[:2].all()
        np.testing.assert_array_equal(u_rot[:, ~live], u[:, ~live])
        np.testing.assert_array_equal(v_rot[:, ~live], v[:, ~live])
        turn = u[:, live].T @ u_rot[:, live]
        np.testing.assert_allclose(turn.T @ turn, np.eye(live.sum()), rtol=0, atol=1e-10)
        np.testing.assert_allclose(u_rot[:, live], u[:, live] @ turn, rtol=0, atol=1e-10)
        weighted = (v[:, live] * shrunk[live]) @ turn
        lengths = np.linalg.norm(weighted, axis=0)
        np.testing.assert_allclose(v_rot[:, live], weighted / lengths, rtol=0, atol=1e-10)
        np.testing.assert_allclose(np.linalg.norm(v_rot, axis=0), 1.0, rtol=1e-10)
        # each rotated axis is the one nearest its own component, pointing its way: no other
        # one-to-one pairing of axes with components has a larger summed cosine
        cosine = v[:, live].T @ v_rot[:, live]
        assert (np.diag(cosine) > 0).all()
        pairings = itertools.permutations(range(live.sum()))
        best = max(sum(abs(cosine[k, j]) for k, j in enumerate(p)) for p in pairings)
        assert np.trace(np.abs(cosine)) == pytest.approx(best, abs=1e-12)

        # and the turn is varimax of the weighted word loadings: a real turn, which no further
        # turn of any two axes improves (within a quarter turn the criterion has one maximum)
        def criterion(loadings: np.ndarray) -> float:
            return float(np.sum(np.var(loadings**2, axis=0)))

        reached = criterion(weighted)
        assert reached > criterion(v[:, live] * shrunk[live]) * (1.0 + 1e-6)
        for i, j in itertools.combinations(range(live.sum()), 2):
            for angle in np.linspace(-math.pi / 4.0, math.pi / 4.0, 91):
                further = weighted.copy()
                further[:, i] = math.cos(angle) * weighted[:, i] - math.sin(angle) * weighted[:, j]
                further[:, j] = math.sin(angle) * weighted[:, i] + math.cos(angle) * weighted[:, j]
                assert criterion(further) <= reached * (1.0 + 1e-9)

        # denoised: every cell, double centred, and rebuilt from the other two tables
        cells = denoised[denoised["scale"] == scale]
        assert len(cells) == n_learners * n_words
        fitted = _matrix(cells, "h_denoised")
        np.testing.assert_allclose(fitted, (u * shrunk) @ v.T, rtol=0, atol=tolerance)
        assert np.abs(fitted.sum(axis=0)).max() < tolerance
        # the rotated pairs rebuild it too, each at the length its word axis was turned to
        rebuilt = (u_rot[:, live] * lengths) @ v_rot[:, live].T
        np.testing.assert_allclose(rebuilt, fitted, rtol=0, atol=tolerance)

        # report: the rank, and the residual numbers of this very fit
        assert set(report[scale]) == {
            "rank",
            "residual_sum_squares",
            "residual_sum_squares_percentile",
            "residual_top_singular_value",
            "residual_top_percentile",
        }
        assert report[scale]["residual_sum_squares"] == pytest.approx(
            sum_squares(parts.h - fitted), rel=1e-9
        )


def test_analyse_on_one_scale_has_nothing_to_compare_across() -> None:
    """Oracle: the contract. `cross_scale_*` is null when the other scale is absent, for
    retained components too, and `cross_clock_*` when the other clock is. Every other column
    is as it is with both scales."""
    arrays, _, _, _ = _two_scale_arrays([8.0, 5.0], seed=15)

    both, _, _, _ = analyse(arrays, n_splits=50, n_bootstrap=10, seed=7)
    alone, loadings, _, report = analyse({"log2": arrays["log2"]}, 50, 10, seed=7)

    assert list(report) == ["log2"] and report["log2"]["rank"] >= 2
    assert alone["cross_scale_learner"].isna().all() and alone["cross_scale_word"].isna().all()
    assert set(loadings["scale"]) == {"log2"}
    shared = [c for c in alone.columns if not c.startswith("cross_scale")]
    reference = both[both["scale"] == "log2"].reset_index(drop=True)
    for column in shared:
        np.testing.assert_array_equal(alone[column].to_numpy(), reference[column].to_numpy())


# --------------------------------------------------------------------------
# loading_rotated: which components turn, and what a noise component may do
# --------------------------------------------------------------------------

BIG_CONFIGS = tuple(f"c{i:02d}" for i in range(L))
BIG_WORDS = tuple(f"w{i:03d}" for i in range(W))


@pytest.fixture
def no_stability(monkeypatch: pytest.MonkeyPatch) -> None:
    """`analyse` with a stand-in for `split_half_stability`, for calls of `analyse` whose
    stability columns are not read.

    The real function halves the seeds `n_splits` times for every scale that retained a
    component, and it fills `stability_learner` and `stability_word` and nothing else. It
    draws from a generator of its own, so every other column, both other tables and the
    report are the same to the last bit without it. The stand-in has its signature and hands
    back NaN for each retained component, on both sides.

    A test must not read either column of a call made under this.
    `test_analyse_writes_three_tables_that_agree_with_each_other` checks both against the
    public function, and it fails on the NaN. A test that reads them in its control alone
    asks for this through `request` once the control is done.
    """
    from lexlearn import structure

    def not_computed(
        values: np.ndarray, rank: int, n_splits: int, seed: int
    ) -> tuple[np.ndarray, np.ndarray]:
        return np.full(rank, np.nan), np.full(rank, np.nan)

    monkeypatch.setattr(structure, "split_half_stability", not_computed)


def _rotation_scores(
    n_planted: int, clustered: bool, n_arrays: int, base: int
) -> tuple[np.ndarray, np.ndarray]:
    """How near the truth each kind of axis lies, in arrays whose rank ran past the truth.

    Arrays are 20 by 200 with 12 seeds, drawn from `default_rng(base + i)` for `i = 0, 1,
    ...`, and the first `n_arrays` whose retained rank is above `n_planted` are scored. One
    planted component sits at `3 d*` on random axes. Two sit at `4 d*` each, with word axes
    of simple structure: each lives on its own half of the words.

    Returns `(learner, word)`, each `(n_arrays, 3)`: the score of the table's plain loading,
    of its `loading_rotated`, and of a control computed here. The control is varimax of the
    same retained word loadings at unit length, every one of them, with the learner loadings
    scaled by singular value, turned alike and brought back to unit length.

    The score with one planted component is the absolute cosine of axis 1 with the planted
    axis. With two it is the worse of the two planted axes against its best axis.

    Neither stability column is read here, so the tests that call this ask for
    `no_stability`.
    """
    ratio = 3.0 if n_planted == 1 else 4.0
    noise = {"cluster_size": 10, "cluster_rho": 0.6} if clustered else {}
    d_star = detection_threshold(1.0, 12, L, W)
    scores: dict[str, list[list[float]]] = {"learner": [], "word": []}
    tried = 0
    while len(scores["word"]) < n_arrays:
        assert tried < 6 * n_arrays, "precondition: the rule runs past the truth often enough"
        rng = np.random.default_rng(base + tried)
        tried += 1
        u_true = _axes(L, n_planted, rng)
        if n_planted == 1:
            v_true = _axes(W, 1, rng)
        else:
            v_true = np.zeros((W, 2))
            v_true[: W // 2, 0] = _axes(W // 2, 1, rng)[:, 0]
            v_true[W // 2 :, 1] = _axes(W // 2, 1, rng)[:, 0]
        values = simulate(L, W, 12, rng=rng, h=ratio * d_star * u_true @ v_true.T, **noise).values
        array = AcquisitionArray(
            values, BIG_CONFIGS, BIG_WORDS, scale="log2", stacks=stack_labels(L, 12)
        )
        spectrum, loadings, _, report = analyse({"log2": array}, 50, 2, seed=1)
        rank = report["log2"]["rank"]
        if rank <= n_planted:
            continue
        on_learners, on_words = (loadings[loadings["side"] == side] for side in ("learner", "word"))
        u = _matrix(on_learners, "loading", "label", "component")
        v = _matrix(on_words, "loading", "label", "component")
        _, turn = varimax(v)
        order, signs = match_components(v, v @ turn)
        turn = turn[:, order] * signs
        u_control = (u * spectrum["singular_value"].to_numpy()[:rank]) @ turn
        axes = {
            "learner": (
                u,
                _matrix(on_learners, "loading_rotated", "label", "component"),
                u_control / np.linalg.norm(u_control, axis=0),
            ),
            "word": (v, _matrix(on_words, "loading_rotated", "label", "component"), v @ turn),
        }
        for side, truth in (("learner", u_true), ("word", v_true)):
            cosines = [np.abs(truth.T @ estimate) for estimate in axes[side]]
            scores[side].append(
                [float(c[0, 0] if n_planted == 1 else c.max(axis=1).min()) for c in cosines]
            )
    print(f"\n  {len(scores['word'])} arrays with rank above {n_planted}, of {tried} drawn")
    return np.asarray(scores["learner"]), np.asarray(scores["word"])


@pytest.mark.parametrize(
    ("clustered", "n_arrays"),
    [
        pytest.param(False, 4, id="independent-4"),
        pytest.param(True, 4, id="clustered-4"),
        pytest.param(False, 60, marks=pytest.mark.slow, id="independent-60"),
        pytest.param(True, 60, marks=pytest.mark.slow, id="clustered-60"),
    ],
)
def test_rotation_leaves_a_real_axis_alone_when_noise_is_kept_beside_it(
    clustered: bool, n_arrays: int, no_stability: None
) -> None:
    """Oracle: one planted component at `3 d*`, in arrays where the retention rule kept more
    than that one. Every extra component is noise, so the best a rotation can do with the
    real axis is leave it where it is.

    Asserted on both sides:

    * the median cosine of rotated axis 1 with the planted axis is within 0.03 of the plain
      loading's. Measured in the slow run of 60 arrays: equal to four decimals under
      independent noise. Under clusters of 10 words at 0.6, 0.816 against 0.814 for words
      and 0.945 against 0.950 for learners.
    * under independent noise the two agree within 0.01 in every array (measured 0.0001). A
      noise component there shrinks to a weight of zero and is left out of the turn.

    Not asserted under clusters: that every array holds. A clustered noise component can
    keep a weight, and in 8 of the 60 arrays the rotated word axis lay more than 0.03
    further from the planted one than the plain loading did. The worst lost 0.25. The
    `analyse` docstring says so.

    Control, so that the test can fail: varimax of the same loadings at unit length, noise
    components and all, moves the word axis more than 0.05 away from the planted one in at
    least a quarter of the arrays (measured: a median of 0.73 against 0.85 under
    independent noise, and 0.72 against 0.81 under clusters)."""
    learner, word = _rotation_scores(1, clustered, n_arrays, base=4300 if clustered else 4100)

    for side, scores in (("learner", learner), ("word", word)):
        plain, rotated, control = np.median(scores, axis=0)
        gap = scores[:, 1] - scores[:, 0]
        print(
            f"  {side}: cosine with the planted axis, median: loading {plain:.3f}, "
            f"loading_rotated {rotated:.3f}, unit-length control {control:.3f}; rotated minus "
            f"plain {gap.min():+.3f} to {gap.max():+.3f}"
        )
        assert abs(rotated - plain) < 0.03
        if not clustered:
            assert np.abs(gap).max() < 0.01
    assert np.mean(word[:, 2] - word[:, 0] < -0.05) >= 0.25


@pytest.mark.parametrize(
    ("clustered", "n_arrays"),
    [
        pytest.param(False, 4, id="independent-4"),
        pytest.param(True, 4, id="clustered-4"),
        pytest.param(False, 60, marks=pytest.mark.slow, id="independent-60"),
        pytest.param(True, 60, marks=pytest.mark.slow, id="clustered-60"),
    ],
)
def test_rotation_separates_two_components_with_simple_structure(
    clustered: bool, n_arrays: int, no_stability: None
) -> None:
    """Oracle: two planted components of equal size at `4 d*`, each word axis on its own half
    of the words, in arrays where the retention rule kept more than those two. The SVD mixes
    components of equal size, so the plain loadings sit a turn away from the planted axes.
    This is the case rotation is for, and the noise components kept beside them must not
    spoil it.

    The score is the worse of the two planted axes against its best axis. Asserted on both
    sides:

    * rotation never costs more than 0.01 against the plain loading, in any array (measured
      in the slow run of 60 arrays: 0.004 at worst);
    * it gains more than 0.03 in at least a quarter of the arrays (measured: a median gain
      of 0.06);
    * under independent noise the rotated axes reach what one component of that size allows:
      their median score is within 0.02 of `design.expected_alignment(4.0, L, W)`, 0.989 for
      learners and 0.910 for words (measured 0.987 and 0.906, against 0.906 and 0.839 for the
      plain loadings).

    Under clusters no limit is known, and the first two hold alone (measured: 0.980 and 0.896
    rotated, 0.915 and 0.835 plain)."""
    learner, word = _rotation_scores(2, clustered, n_arrays, base=4400 if clustered else 4200)

    limits = dict(zip(("learner", "word"), expected_alignment(4.0, L, W), strict=True))
    for side, scores in (("learner", learner), ("word", word)):
        plain, rotated, control = np.median(scores, axis=0)
        gain = scores[:, 1] - scores[:, 0]
        print(
            f"  {side}: worse planted axis against its best axis, median: loading {plain:.3f}, "
            f"loading_rotated {rotated:.3f} (limit {limits[side]:.3f}), unit-length control "
            f"{control:.3f}; rotated minus plain {gain.min():+.3f} to {gain.max():+.3f}"
        )
        assert gain.min() > -0.01
        assert np.mean(gain > 0.03) >= 0.25
        if not clustered:
            assert abs(rotated - limits[side]) < 0.02


def test_rotated_axes_do_not_depend_on_the_order_or_sign_varimax_returns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Oracle: invariant. `varimax` promises no order and no sign for its columns: its
    criterion is the same when two swap or one flips. `analyse` promises that rotated axis
    `k` is the one nearest component `k`, pointing its way. So the `loadings` table must not
    change when `varimax` hands its axes back in reverse order with every other one negated,
    which is the same rotation told another way.

    Preconditions, asserted: at least two components have weight, so something is turned, and
    the stand-in was called on them."""
    from lexlearn import structure

    arrays, _, _, _ = _two_scale_arrays([8.0, 5.0], seed=15)
    one_scale = {"log2": arrays["log2"]}
    spectrum, straight, _, _ = analyse(one_scale, 50, 5, seed=7)
    assert int((spectrum["shrunk_value"] > 0).sum()) >= 2

    turned: list[int] = []

    def told_another_way(loadings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rotated, rotation = varimax(loadings)
        turned.append(rotated.shape[1])
        flips = np.where(np.arange(rotated.shape[1]) % 2, 1.0, -1.0)
        return rotated[:, ::-1] * flips, rotation[:, ::-1] * flips

    monkeypatch.setattr(structure, "varimax", told_another_way)
    _, relabelled, _, _ = analyse(one_scale, 50, 5, seed=7)

    assert turned and max(turned) >= 2
    assert not np.allclose(straight["loading_rotated"], straight["loading"], atol=1e-3)
    for column in ("loading", "loading_rotated", "loading_sd"):
        np.testing.assert_allclose(relabelled[column], straight[column], rtol=0, atol=1e-12)


# --------------------------------------------------------------------------
# cross_scale_*: what it is set against, and what it reads by chance
# --------------------------------------------------------------------------


def _unrelated_arrays(
    n_learners: int,
    n_words: int,
    n_seeds: int,
    sizes: dict[str, list[float]],
    rng: np.random.Generator,
) -> dict[str, AcquisitionArray]:
    """Arrays that share nothing but their labels, one for each key of `sizes` and filed under
    it, drawn in that order.

    Each holds its own planted components on its own random axes, at the given multiples of
    `d*`, in its own noise. Every cosine between them is then chance.
    """
    configs = tuple(f"c{i:02d}" for i in range(n_learners))
    words = tuple(f"w{i:03d}" for i in range(n_words))
    d_star = detection_threshold(1.0, n_seeds, n_learners, n_words)
    arrays = {}
    for scale, multiples in sizes.items():
        h, _, _ = _planted(n_learners, n_words, [x * d_star for x in multiples], rng)
        values = simulate(n_learners, n_words, n_seeds, rng=rng, h=h).values
        arrays[scale] = AcquisitionArray(
            values, configs, words, scale=scale, stacks=stack_labels(n_learners, n_seeds)
        )
    return arrays


def test_cross_columns_are_set_against_the_retained_components_of_the_looks_they_name() -> None:
    """Oracle: a reference computed here from the `loadings` table, which holds retained
    components only. For every retained component of one look each column must be the
    largest absolute cosine with any retained loading of the looks it names, on both sides.
    `cross_scale_*` names the other scale of the same clock and `cross_clock_*` the scales
    of the other clock. The pairings are typed out below, not read from `schemas.CLOCKS`:
    `log2` against `raw` and then `level`, `raw` against `log2` and then `level`, and `level`
    against nothing and then `log2` and `raw` together. A component that is not retained has
    all four columns null.

    The three arrays share nothing, and `log2` holds three components where `raw` holds one,
    so most components have no partner. That is what makes the choice of what to compare
    with show: twelve learners leave eleven centred directions, and against all eleven
    components of the other scale, retained or not, no learner loading can read below
    `1 / sqrt(11) = 0.30`. The control computes that version too and finds it larger. A
    second control sets `log2` against `raw` and `level` together, as a column blind to the
    clocks would, and finds that larger on the word side too.

    Precondition, asserted: every look retains something, and fewer than all eleven."""
    arrays = _unrelated_arrays(
        12,
        40,
        10,
        {"log2": [9.0, 6.0, 6.0], "raw": [9.0], "level": [9.0, 6.0]},
        np.random.default_rng(21),
    )

    spectrum, loadings, _, report = analyse(arrays, 60, 5, seed=1)

    ranks = {scale: report[scale]["rank"] for scale in arrays}
    assert all(1 <= rank < 11 for rank in ranks.values()), ranks
    axes = {
        (scale, side): _axes_of(loadings, scale, side)
        for scale in arrays
        for side in ("learner", "word")
    }

    def best(scale: str, side: str, against: list[str]) -> np.ndarray:
        others = np.concatenate([axes[other, side] for other in against], axis=1)
        return np.abs(axes[scale, side].T @ others).max(axis=1)

    pairings = {
        "log2": (["raw"], ["level"]),
        "raw": (["log2"], ["level"]),
        "level": ([], ["log2", "raw"]),
    }
    for scale, (same_clock, other_clock) in pairings.items():
        rows = spectrum[(spectrum["scale"] == scale) & spectrum["retained"]]
        for side in ("learner", "word"):
            for column, against in (("cross_scale", same_clock), ("cross_clock", other_clock)):
                found = rows[f"{column}_{side}"].to_numpy()
                if not against:
                    assert np.isnan(found).all(), (scale, column)
                else:
                    expected = best(scale, side, against)
                    np.testing.assert_allclose(found, expected, rtol=0, atol=1e-12)
    cross = ["cross_scale_learner", "cross_scale_word", "cross_clock_learner", "cross_clock_word"]
    assert spectrum.loc[~spectrum["retained"], cross].isna().all().all()

    lifted = []
    for scale, other in (("log2", "raw"), ("raw", "log2")):
        rows = spectrum[(spectrum["scale"] == scale) & spectrum["retained"]]
        every = svd(_h_hat(arrays[other].values))[0]
        against_all = np.abs(axes[scale, "learner"].T @ every).max(axis=1)
        assert (against_all >= 1.0 / math.sqrt(11.0) - 1e-12).all()
        lifted.extend(against_all - rows["cross_scale_learner"].to_numpy())
    blind = best("log2", "word", ["raw", "level"]) - best("log2", "word", ["raw"])
    print(
        f"\nranks {ranks}; set against every component of the other scale, the learner column "
        f"would rise by {np.round(lifted, 3).tolist()}; set against both other looks, the "
        f"log2 word column would rise by {np.round(blind, 3).tolist()}"
    )
    assert max(lifted) > 0.05
    assert max(blind) > 0.01


def test_cross_scale_learner_has_a_floor_once_the_other_scale_spans_the_learners() -> None:
    """Oracle: analytic. Four learners leave three centred directions. Once the other scale
    retains three components, their learner loadings are a full set of axes for that space,
    and a unit vector cannot have every coordinate below `1 / sqrt(3) = 0.577` in size. So
    `cross_scale_learner` is at least that for components that share nothing with the other
    scale, while `cross_scale_word`, over 60 words, stays low.

    Ten pairs of unrelated arrays, 4 by 60 with 10 seeds: one component at `6 d*` under
    `log2`, three at 12, 9 and 7 `d*` under `raw`. Pairs where `raw` did not retain exactly
    three are set aside, and at least six must remain.

    The word column is the largest of three chance cosines in 59 dimensions, about 0.2. A
    median under 0.35 leaves room for the scatter of ten pairs."""
    floor = 1.0 / math.sqrt(3.0)
    rng = np.random.default_rng(22)
    on_learners: list[float] = []
    on_words: list[float] = []
    for _ in range(10):
        arrays = _unrelated_arrays(4, 60, 10, {"log2": [6.0], "raw": [12.0, 9.0, 7.0]}, rng)
        spectrum, _, _, report = analyse(arrays, 40, 2, seed=1)
        if report["raw"]["rank"] != 3 or report["log2"]["rank"] < 1:
            continue
        first = spectrum[(spectrum["scale"] == "log2") & (spectrum["component"] == 1)].iloc[0]
        on_learners.append(float(first["cross_scale_learner"]))
        on_words.append(float(first["cross_scale_word"]))

    print(
        f"\n4 learners, other scale spans them, {len(on_learners)} unrelated pairs: "
        f"cross_scale_learner {min(on_learners):.3f} to {max(on_learners):.3f} (floor "
        f"{floor:.3f}), cross_scale_word median {np.median(on_words):.3f}"
    )
    assert len(on_learners) >= 6
    assert min(on_learners) >= floor - 1e-12
    assert np.median(on_words) < 0.35


@pytest.mark.slow
@pytest.mark.parametrize(
    ("n_learners", "n_words", "n_seeds", "rise"),
    [
        pytest.param(4, 300, 24, Z, id="4-learners"),
        pytest.param(20, 200, 12, 2.0, id="20-learners"),
    ],
)
def test_cross_scale_learner_reads_high_by_chance_and_higher_with_the_other_rank(
    n_learners: int, n_words: int, n_seeds: int, rise: float, request: pytest.FixtureRequest
) -> None:
    """What `cross_scale_*` reads for components that share nothing. 150 pairs of unrelated
    arrays, each with one component at `3 d*` on its own random axes, filed as `log2` and
    `raw`. The figures in the `analyse` docstring are the ones this test prints.

    Oracle: analytic. Two unrelated directions in `d = L - 1` dimensions have an absolute
    cosine with mean `gamma(d / 2) / (sqrt(pi) * gamma((d + 1) / 2))` and mean square
    `1 / d`. The mean is 0.50 for 4 learners, where the cosine is uniform on 0 to 1, and 0.19
    for 20. Where the other scale retained exactly one component the column is one such
    cosine, so its mean over those pairs must sit within `Z` standard errors of that.

    Where the other scale retained more, the column is the largest of several and must read
    higher. The retention rule runs past the truth, so about half the pairs are of this kind.
    At 4 learners the rise is asked for at `Z` standard errors of the difference. At 20 it is
    smaller, from 0.19 to about 0.3, and two standard errors are asked for.

    The word column must stay low throughout, which is why it is the one to read when
    learners are few.

    Control: one array filed under both scales reads 1 on both sides. It runs with the real
    `split_half_stability`, and every retained component must come back with a cosine on
    both sides. With 4 learners it is the only place in this file where that function gets
    more than 12 seeds or 200 words.

    The 150 pairs read only the rank and the two `cross_scale_*` columns, so `no_stability`
    is asked for once the control is done."""
    from scipy import special

    d = n_learners - 1
    chance = float(special.gamma(d / 2) / (math.sqrt(math.pi) * special.gamma((d + 1) / 2)))
    spread = math.sqrt(1.0 / d - chance**2)
    sizes = {"log2": [3.0], "raw": [3.0]}
    rng = np.random.default_rng(23)
    log2 = _unrelated_arrays(n_learners, n_words, n_seeds, sizes, rng)["log2"]
    as_raw = AcquisitionArray(log2.values, log2.configs, log2.words, "raw", log2.stacks)
    same = {"log2": log2, "raw": as_raw}
    spectrum, _, _, _ = analyse(same, 50, 2, seed=1)
    first = spectrum[(spectrum["scale"] == "log2") & (spectrum["component"] == 1)].iloc[0]
    assert first["cross_scale_learner"] == pytest.approx(1.0, abs=1e-12)
    assert first["cross_scale_word"] == pytest.approx(1.0, abs=1e-12)
    for column in ("stability_learner", "stability_word"):
        assert spectrum.loc[spectrum["retained"], column].between(0.0, 1.0 + 1e-12).all()

    request.getfixturevalue("no_stability")
    by_rank: dict[int, list[float]] = {}
    on_words: list[float] = []
    for _ in range(150):
        arrays = _unrelated_arrays(n_learners, n_words, n_seeds, sizes, rng)
        spectrum, _, _, report = analyse(arrays, 50, 2, seed=1)
        if min(report[scale]["rank"] for scale in arrays) < 1:
            continue
        first = spectrum[(spectrum["scale"] == "log2") & (spectrum["component"] == 1)].iloc[0]
        by_rank.setdefault(min(report["raw"]["rank"], 4), []).append(first["cross_scale_learner"])
        on_words.append(float(first["cross_scale_word"]))

    one = np.asarray(by_rank[1])
    more = np.concatenate([np.asarray(values) for rank, values in by_rank.items() if rank > 1])
    print(f"\n{n_learners}x{n_words}, S={n_seeds}, unrelated pairs, cross_scale_learner:")
    for rank in sorted(by_rank):
        values = np.asarray(by_rank[rank])
        print(
            f"  other scale kept {rank}{' or more' if rank == 4 else ''} (n={len(values)}): mean "
            f"{values.mean():.3f}, median {np.median(values):.3f}, smallest {values.min():.3f}"
        )
    print(
        f"  chance mean for one against one {chance:.3f}; kept 2 or more (n={len(more)}): mean "
        f"{more.mean():.3f}; above 0.8 in {np.mean(np.concatenate([one, more]) > 0.8):.2f} of "
        f"all pairs; cross_scale_word median {np.median(on_words):.3f}, max {max(on_words):.3f}"
    )
    assert len(one) >= 40 and len(more) >= 40
    assert abs(one.mean() - chance) < Z * spread / math.sqrt(len(one))
    assert more.mean() - one.mean() > rise * spread * math.sqrt(1 / len(one) + 1 / len(more))
    assert np.median(on_words) < 0.15


def test_analyse_with_nothing_retained_shrinks_by_the_reliability() -> None:
    """Outline 4.6 and 5a: with no structure, `H-tilde = rho * H-hat`, and "real but
    high-dimensional" or "mostly noise" is still a result. Oracle: `variance.reliability` on
    the same nulls, computed here.

    The noise is clustered (10 words at 0.6), which sets the trap this test is for: the
    leading singular value is past the Marchenko-Pastur edge, so `shrink` alone would hand it
    a positive weight, and the seed-split null does not retain it. The table must follow the
    null: `shrunk_value` is 0 for a component that is not retained, whatever the shrinker
    says.

    Two preconditions, asserted first, which 18 of the seeds 16 to 35 meet: the rule retains
    nothing, and `shrink` is positive for at least one component. The loadings table is then
    empty with its columns and dtypes, every retained-only column is zero or null, and each
    denoised cell is `max(rho, 0)` times its `H-hat`."""
    sim = simulate(
        len(CONFIGS),
        len(WORDS),
        10,
        rng=np.random.default_rng(16),
        cluster_size=10,
        cluster_rho=0.6,
    )
    array = AcquisitionArray(sim.values, CONFIGS, WORDS, scale="log2", stacks=sim.stacks)

    spectrum, loadings, denoised, report = analyse({"log2": array}, 100, 20, seed=7)

    assert report["log2"]["rank"] == 0, "precondition: pick a seed where nothing is retained"
    nulls = split_nulls(sim.values, 100, seed=7)
    weights = shrink(spectrum["singular_value"].to_numpy(), _noise_sd(nulls), 12, 40)
    assert (weights > 0).any(), "precondition: the shrinker alone would keep a component"
    assert len(loadings) == 0
    schemas.validate(loadings, "loadings")
    assert not spectrum["retained"].any()
    assert (spectrum[["shrunk_value", "variance_share"]] == 0.0).all().all()
    nullable = ["stability_learner", "stability_word", "cross_scale_learner", "cross_scale_word"]
    assert spectrum[nullable].isna().all().all()

    h = _h_hat(sim.values)
    rho = reliability(h, nulls)
    np.testing.assert_allclose(_matrix(denoised, "h_denoised"), max(rho, 0.0) * h, atol=1e-12)
    assert report["log2"]["residual_sum_squares"] == pytest.approx(
        (1.0 - max(rho, 0.0)) ** 2 * sum_squares(h), rel=1e-9
    )


def test_analyse_refuses_arrays_that_do_not_belong_together() -> None:
    """Oracle: planted defects. Two scales over different words cannot be compared, and an
    array filed under the wrong scale would label every row wrongly. Neither is analysed, and
    an empty mapping is not either."""
    arrays, _, _, _ = _two_scale_arrays([8.0], seed=17)
    log2, raw = arrays["log2"], arrays["raw"]
    renamed = AcquisitionArray(
        raw.values, CONFIGS, tuple(reversed(WORDS)), scale="raw", stacks=raw.stacks
    )

    with pytest.raises(ValueError, match="same learners and words"):
        analyse({"log2": log2, "raw": renamed}, 20, 5, seed=1)
    with pytest.raises(ValueError, match="same learners and words"):
        analyse({"raw": log2}, 20, 5, seed=1)
    with pytest.raises(ValueError, match="empty"):
        analyse({}, 20, 5, seed=1)
