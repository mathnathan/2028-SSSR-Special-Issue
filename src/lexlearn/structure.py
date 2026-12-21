"""Stage 5a, structure in `H`: does the interaction have a few dimensions, and how many.

Stage 4 earns `H-hat` and measures how much of it is noise. This module splits `H-hat` into
singular components, `H-hat = sum_k s[k] * u[:, k] v[:, k]^T`, with `u` the learner loadings
and `v` the word loadings, and asks which components stand above the seed-split null. The
squared singular values sum to the sum of squares of `H-hat`, so Stage 4's total is this spectrum's
total. Stage 5b names a component only after this module retains it.

* **The seed-split null sets every bar.** Component `k` is judged against the `k`-th singular
  value of the null matrices from `variance.split_nulls`. The Marchenko-Pastur edge assumes
  independent noise. Words that fluctuate together within a run push noise past it.
* **Retention stops at the first failure.** A later component that clears its own bar after an
  earlier one failed is not retained.
* **The retained rank is a ceiling, not a count.** The rule finds every planted component in
  simulation, and it also runs past the true rank in 39% of arrays or more once one component
  is real. :func:`retained_rank` gives the numbers and the two columns that expose it.
* **A double-centred matrix has at most `min(L - 1, W - 1)` components.** numpy returns one
  more, with a singular value of rounding size. :func:`svd` drops it.
* **A component's sign is arbitrary.** :func:`svd` sets it once: the word loading largest in
  size is positive. Nothing else in the package flips a sign.
* **Above rank one, components are fixed only up to rotation.** Two components with close
  singular values can trade places or mix between seeds. Read `loading_rotated`. It turns
  only the components that have weight in the denoised interaction, each word loading
  weighed by its shrunk value, so a component kept past the true rank does not pull a real
  axis off its place. :func:`analyse` gives the numbers, and the limit under clustered
  noise.
* **The shrinker assumes independent noise.** Retention does not. :func:`shrink` says what
  that costs.
* **Each look is analysed on its own.** A component is trusted when it shows on both scales of
  the examples clock, which is what `cross_scale_*` reports, and on both clocks, which is what
  `cross_clock_*` reports. A raw component lined up with `alpha` or `beta` is a scale
  artifact, and an examples-clock component lined up with `beta` that `level` lacks is a
  learner's pace, each until shown otherwise (outline 4.4).
* **Chance is not zero in `cross_scale_learner`.** Over 4 learners two components that share
  nothing read 0.5 on average, and more when the other scale retained several. With few
  learners read `cross_scale_word`. :func:`analyse` gives the chance levels.

Every figure quoted in a docstring below was measured on `lexlearn.synthetic` arrays. The
tests in `tests/test_structure.py` hold them to the code, except those a docstring says no
test holds.

numpy at import. pandas and scipy are imported inside the functions that need them. No torch.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from lexlearn import schemas
from lexlearn.variance import (
    AcquisitionArray,
    Decomposition,
    cell_means,
    double_centre,
    reliability,
    split_nulls,
    sum_squares,
)

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "RETENTION_PERCENTILE",
    "analyse",
    "bootstrap_loadings",
    "debias",
    "denoise",
    "match_components",
    "null_spectra",
    "residual_check",
    "retained_rank",
    "shrink",
    "split_half_stability",
    "svd",
    "varimax",
]

#: The bar a singular value must clear: this percentile of the same-rank singular value over
#: the seed-split nulls (outline 5a). A constant, not a config key: a threshold a run can move
#: is a threshold a disappointing result can move.
RETENTION_PERCENTILE: Final[float] = 95.0

#: Varimax stops when a sweep raises its criterion by less than this share, or after this many
#: sweeps.
_VARIMAX_TOLERANCE: Final[float] = 1e-12
_VARIMAX_SWEEPS: Final[int] = 1000


# --------------------------------------------------------------------------
# The spectrum
# --------------------------------------------------------------------------


def svd(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The singular components of a double-centred matrix: `u (L, K)`, `s (K,)`, `v (W, K)`.

    `h = (u * s) @ v.T`, singular values largest first, `K = min(L - 1, W - 1)`. Columns of
    `u` are learner loadings and columns of `v` are word loadings, each of unit length.

    * **`K`, not `min(L, W)`.** Every row and column of `h` sums to zero, which costs one
      dimension on each side. numpy's thin SVD still returns `min(L, W)` components, the last
      with a singular value of rounding size and vectors that mean nothing. It is dropped
      here. `ValueError` when `h` is not double centred: on cell means the dropped component
      would be a real one.
    * **The sign rule, applied here and nowhere else.** A component and its negation are one
      shape. Each is flipped so the entry of `v` largest in size is positive, and `u` flips
      with it. The rule makes one fit repeatable. It does not make two fits comparable: when
      two entries are nearly as large, noise decides which one leads. Line two fits up with
      :func:`match_components`.
    """
    matrix = np.asarray(h, dtype=np.float64)
    if matrix.ndim != 2 or min(matrix.shape) < 2:
        raise ValueError(f"expected an (L, W) matrix with L, W >= 2, got shape {matrix.shape}")
    margin = max(np.abs(matrix.sum(axis=0)).max(), np.abs(matrix.sum(axis=1)).max())
    if margin > 1e-9 * max(matrix.shape) * np.abs(matrix).max():
        raise ValueError(
            "the matrix is not double centred: a row or a column does not sum to zero. Pass "
            "the interaction, `variance.double_centre(...).h`, not the cell means"
        )
    rank_cap = min(matrix.shape) - 1
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    u, s, v = u[:, :rank_cap], s[:rank_cap], vt[:rank_cap].T
    largest = v[np.abs(v).argmax(axis=0), np.arange(rank_cap)]
    signs = np.where(largest < 0, -1.0, 1.0)
    return u * signs, s, v * signs


def null_spectra(nulls: np.ndarray) -> np.ndarray:
    """The singular values of every null matrix. `(n, L, W)` in, `(n, K)` out.

    Column `k` is the null distribution of the `k`-th singular value: what that rank looks
    like when there is no interaction and the noise is the array's own.

    The columns are ranks, not directions. The leading vectors of two nulls point in
    unrelated directions, so column 0 says how large the largest noise component is, never
    where it lies.
    """
    if nulls.ndim != 3 or min(nulls.shape[1:]) < 2:
        raise ValueError(f"expected nulls of shape (n, L, W) with L, W >= 2, got {nulls.shape}")
    rank_cap = min(nulls.shape[1:]) - 1
    return np.linalg.svd(nulls, compute_uv=False)[:, :rank_cap]


def retained_rank(s: np.ndarray, null_s: np.ndarray) -> int:
    """How many leading components clear the seed-split null (outline 5a).

    Keep components in order while `s[k]` exceeds the :data:`RETENTION_PERCENTILE` of
    `null_s[:, k]`, and stop at the first that fails. Parallel analysis with an exact null.

    * **Stops at the first failure.** A component that clears its bar after an earlier one
      failed is not counted. Counting every component above its own bar would give a
      different and larger number.
    * **Zero is a finding.** High reliability with rank 0 is real interaction spread over many
      dimensions. Low reliability is mostly noise. Neither is a failed analysis.
    * **With no interaction it returns 0 in about 93% of arrays, not 95%.** The splits of one
      array are a little too alike, so the bar reads slightly low (`variance.split_nulls`).
    * **It runs past the true rank once a component is real.** After `k` real components,
      `s[k]` is the largest singular value of the noise that is left. The rule sets it against
      the null's `k + 1`-th largest, which is a smaller thing. With independent noise, 20
      learners, 200 words, 12 seeds and components at `3 d*`, it returned more than the truth
      in 39% to 50% of arrays with one real component (four runs of 200 arrays) and in 80% to
      86% with two. It never missed a planted component. Set against the null's largest
      singular value at every step, the same arrays went over in 3% or fewer.

    So read the count as an upper bound. A component kept past the true rank sits inside the
    noise spectrum and does not replicate. :func:`shrink` gave 0 to 93% or more of such
    components, and their split-half cosine on the word side was 0.05, the same as with no
    interaction at all, against 0.55 for the real component beside them. In the `spectrum`
    table that is `retained` True with `shrunk_value` 0 and a `stability_word` near its floor.
    """
    spectrum = np.asarray(s, dtype=np.float64)
    if null_s.ndim != 2 or spectrum.ndim != 1 or null_s.shape[1] != len(spectrum):
        raise ValueError(
            f"expected s of shape (K,) and null_s of shape (n, K), got {spectrum.shape} and "
            f"{null_s.shape}"
        )
    cleared = spectrum > np.percentile(null_s, RETENTION_PERCENTILE, axis=0)
    return len(spectrum) if cleared.all() else int(np.argmin(cleared))


# --------------------------------------------------------------------------
# Singular values corrected for noise
# --------------------------------------------------------------------------


def _noise_sd(nulls: np.ndarray, n_learners: int, n_words: int) -> float:
    """The noise level per entry of `H-hat`: `sqrt(mean null sum of squares / ((L - 1)(W - 1)))`.

    Double centring leaves `(L - 1)(W - 1)` free entries, and the mean null sum of squares is the
    noise sum of squares of `H-hat`, so this is the standard deviation of one free entry. Under
    independent noise it estimates `sigma / sqrt(S)`.
    """
    mean_sum_squares = float(np.sum(np.square(nulls), axis=(1, 2)).mean())
    return math.sqrt(mean_sum_squares / ((n_learners - 1) * (n_words - 1)))


def _spiked(
    s: np.ndarray, noise_sd: float, n_learners: int, n_words: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """The shared front half of :func:`debias` and :func:`shrink`.

    Returns `(y, c, above, b, unit)`. `unit = noise_sd * sqrt(n)` is the scale on which the
    noise spectrum ends at `1 + sqrt(b)`, with `n` the longer of `L - 1` and `W - 1` and `b`
    the shorter over the longer. `y = s / unit`, `c = y^2 - b - 1`, and `above` marks the
    singular values past the edge. Below the edge an observed value says nothing about a true
    one.
    """
    if n_learners < 2 or n_words < 2:
        raise ValueError(
            f"an interaction needs two learners and two words, got {n_learners} and {n_words}"
        )
    if not noise_sd > 0:
        raise ValueError(
            f"noise_sd must be positive, got {noise_sd}. With no noise there is nothing to "
            "correct for: the observed singular values are the true ones"
        )
    short, long = sorted((n_learners - 1, n_words - 1))
    b = short / long
    unit = noise_sd * math.sqrt(long)
    y = np.asarray(s, dtype=np.float64) / unit
    return y, y**2 - b - 1.0, y > 1.0 + math.sqrt(b), b, unit


def debias(s: np.ndarray, noise_sd: float, n_learners: int, n_words: int) -> np.ndarray:
    """The true singular values behind observed ones, under the spiked model.

    Noise inflates a singular value. A component of true size `d` in independent noise is
    observed, in the large-matrix limit, at a larger value that this function inverts. With
    `m = min(L - 1, W - 1)`, `n = max(L - 1, W - 1)`, `b = m / n` and
    `y = s / (noise_sd * sqrt(n))`::

        t2 = ((y^2 - b - 1) + sqrt((y^2 - b - 1)^2 - 4 b)) / 2     when y > 1 + sqrt(b)
        result = noise_sd * sqrt(n) * sqrt(t2)

    and 0 at or below the edge, where the observed value is what noise alone gives.

    `noise_sd` is the noise per entry of `H-hat`,
    `sqrt(mean null sum of squares / ((L - 1)(W - 1)))`, not the noise of one acquisition point.

    At `3 d*` in a 20 by 200 array the observed value overstates `d` by 19% and this lands
    within 1% in the median. One array still scatters: it was within 5% of `d` in two arrays
    of three and within 10% in 96%.

    **This is the size of the component, not the weight to rebuild `H` with.** The estimated
    vectors are off the true axes as well, and a component rebuilt at its full size carries
    that error at full size. :func:`shrink` is the weight. This one feeds `variance_share`.
    """
    _, c, above, b, unit = _spiked(s, noise_sd, n_learners, n_words)
    root = np.sqrt(np.maximum(c**2 - 4.0 * b, 0.0))
    return unit * np.sqrt(np.where(above, (c + root) / 2.0, 0.0))


def shrink(s: np.ndarray, noise_sd: float, n_learners: int, n_words: int) -> np.ndarray:
    """Singular values shrunk for noise: the weights of the denoised interaction.

    The shrinker of Gavish and Donoho (2017) for Frobenius loss, in the units of `s`. With
    `b` and `y` as in :func:`debias`::

        result = noise_sd * sqrt(n) * sqrt((y^2 - b - 1)^2 - 4 b) / y     when y > 1 + sqrt(b)

    and 0 at or below the edge. It equals the true size times the cosines of both estimated
    vectors with their true axes (`design.expected_alignment`), which is the weight that
    brings a rebuilt component nearest the true one.

    * **Smaller than :func:`debias`, on purpose.** It pays for the noise in the singular value
      and for the error in the singular vectors.
    * **It assumes independent noise.** Its edge is the Marchenko-Pastur edge. With clusters
      of 10 words correlated at 0.6 within a run, the seed-split bar stood at 1.3 times that
      edge. A component that clears the bar is then far past the edge, and the shrinker reads
      part of the clustered noise as signal: at `3 d*` it left the weight 10% too large in
      the median, where under independent noise it was right to within 1%. At `6 d*` it was
      right under both.
    * **A retained component can shrink to 0.** It cleared the bar of its own rank and still
      sits inside the noise spectrum. That is what a component kept past the true rank looks
      like (:func:`retained_rank`). Retention decides the rank. This only weights.
    """
    y, c, above, b, unit = _spiked(s, noise_sd, n_learners, n_words)
    root = np.sqrt(np.maximum(c**2 - 4.0 * b, 0.0))
    return unit * np.where(above, root / np.where(above, y, 1.0), 0.0)


def denoise(h: np.ndarray, rank: int, rho: float, noise_sd: float) -> np.ndarray:
    """The denoised interaction `H-tilde` (outline 4.6). `(L, W)` in and out.

    With `rank == 0` it is `rho * h`: every entry shrunk by the reliability, the best linear
    unbiased predictor when the interaction has no low-rank shape. `rho` is floored at 0,
    since a negative reliability says "mostly noise" and the predictor of that is zero.

    Otherwise it is the first `rank` components with their singular values put through
    :func:`shrink`. `rho` is then unused and `noise_sd` sets the shrinkage.

    The two branches answer different questions and do not meet: a rank-one fit of a matrix
    with no structure is not `rho * h`. The rank must come from :func:`retained_rank`.
    """
    matrix = np.asarray(h, dtype=np.float64)
    if rank == 0:
        return max(rho, 0.0) * matrix
    u, s, v = svd(matrix)
    if not 0 < rank <= len(s):
        raise ValueError(f"rank must lie between 0 and {len(s)}, got {rank}")
    weights = shrink(s[:rank], noise_sd, *matrix.shape)
    return (u[:, :rank] * weights) @ v[:, :rank].T


def residual_check(h: np.ndarray, h_denoised: np.ndarray, nulls: np.ndarray) -> dict[str, float]:
    """Where what denoising left behind falls among the seed-split nulls (outline 5a).

    The residual is `h - h_denoised`. Two statistics, each with the percentage of nulls at or
    below it:

    =================================== ====================================================
    ``residual_sum_squares``            sum of squares of the residual
    ``residual_sum_squares_percentile`` 0 to 100, among the null sums of squares
    ``residual_top_singular_value`` largest singular value of the residual
    ``residual_top_percentile``         0 to 100, among the largest null singular values
    =================================== ====================================================

    **High is the alarm. Low is expected.** A top percentile near 100 means a component was
    left behind. A sum of squares percentile near 100 means too little was removed.

    The residual does not match a null draw in sum of squares, and should not be asked to. A fitted
    component takes noise with it: about `(L + W - 2) / ((L - 1)(W - 1))` of the noise sum of
    squares each, 5.8% at 20 by 200. The null sums of squares of one array spread by about 2%, less
    than that. After a correct rank-one fit the sum of squares percentile had a median of 3, and the
    top percentile ran over most of the range, as a null draw's does. With rank 0 the residual is
    `(1 - rho) * h`, whose sum of squares is at or below the mean null sum of squares whatever `rho`
    is, so its percentile does not rise above the middle.
    """
    residual = np.asarray(h, dtype=np.float64) - h_denoised
    residual_sum_squares = sum_squares(residual)
    top = float(np.linalg.svd(residual, compute_uv=False)[0])
    null_sum_squares = np.sum(np.square(nulls), axis=(1, 2))
    null_top = np.linalg.svd(nulls, compute_uv=False)[:, 0]
    return {
        "residual_sum_squares": residual_sum_squares,
        "residual_sum_squares_percentile": float(
            100.0 * np.mean(null_sum_squares <= residual_sum_squares)
        ),
        "residual_top_singular_value": top,
        "residual_top_percentile": float(100.0 * np.mean(null_top <= top)),
    }


# --------------------------------------------------------------------------
# Do the loadings replicate
# --------------------------------------------------------------------------


def match_components(reference: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Line the columns of one loading matrix up with another's. Returns `(order, signs)`.

    Both are `(n, r)`: `r` loading vectors over the same `n` units. `other[:, order] * signs`
    is `other` with its columns reordered and flipped to match `reference` column by column.
    The pairing maximises the summed absolute cosine (an assignment problem), and each sign
    makes its cosine positive.

    Two fits of the same structure can disagree on order when singular values are close, and
    a sign is never more than a convention. Comparing column `k` with column `k` without this
    step reports instability that is only relabelling.

    The pairing is one to one. A poor match is still a match, so read the cosines afterwards.
    """
    from scipy.optimize import linear_sum_assignment

    if reference.ndim != 2 or reference.shape != other.shape:
        raise ValueError(
            f"expected two (n, r) loading matrices of one shape, got {reference.shape} and "
            f"{other.shape}"
        )
    cosine = (reference / np.linalg.norm(reference, axis=0)).T @ (
        other / np.linalg.norm(other, axis=0)
    )
    rows, order = linear_sum_assignment(-np.abs(cosine))
    return order, np.where(cosine[rows, order] < 0, -1.0, 1.0)


def _interaction(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """`H-hat` from a weighted mean over each learner's seeds. `weights` is `(L, S)`.

    Each row of weights sums to one. A plain mean is the weight `1 / S` everywhere, a half is
    `2 / S` on the seeds in it, and a bootstrap draw is its seed counts over `S`.
    """
    return double_centre(np.einsum("lws,ls->lw", values, weights)).h


def _check_rank(values: np.ndarray, rank: int) -> tuple[int, int, int]:
    """`(L, W, S)`, refused when the array or the asked rank cannot be analysed."""
    if values.ndim != 3 or min(values.shape) < 2:
        raise ValueError(
            "expected values[L, W, S] with at least two learners, words and seeds, got shape "
            f"{values.shape}"
        )
    n_learners, n_words, n_seeds = values.shape
    if not 0 <= rank <= min(n_learners, n_words) - 1:
        raise ValueError(f"rank must lie between 0 and {min(n_learners, n_words) - 1}, got {rank}")
    return n_learners, n_words, n_seeds


def split_half_stability(
    values: np.ndarray, rank: int, n_splits: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Do the leading components replicate between disjoint seed halves (outline 5a).

    For each of `n_splits` splits, every learner's seeds are halved at random, each half gives
    its own `H-hat` and SVD, the top `rank` components of the second half are matched to the
    first on the word side, and the absolute cosine of each matched pair is recorded on both
    sides. Returns the medians over splits, `(learner cosines, word cosines)`, each `(rank,)`.

    * **It understates stability.** A half has twice the noise variance of the whole array,
      so a component at `3 d*` for all the seeds sits at `2.1 d*` in a half. The cosine
      between two halves is the product of each half's cosine with the truth. In a 20 by 200
      array a real component at `3 d*` gave 0.89 for learners and 0.55 for words, and at
      `6 d*` gave 0.98 and 0.85, as `design.expected_alignment(ratio / sqrt(2), L, W)` squared
      says. So 0.55 on the word side is what a real component near `3 d*` looks like.
    * **The floor is not zero.** With no interaction at all the leading "component" gave 0.14
      for learners and 0.05 for words in that shape. Few learners make chance cosines large.

    An odd `S` leaves one seed of each learner out of both halves.
    """
    n_learners, _, n_seeds = _check_rank(values, rank)
    if n_splits < 1:
        raise ValueError(f"need at least one split, got {n_splits}")
    cosines = np.empty((2, n_splits, rank))
    half = n_seeds // 2
    marks = np.zeros((n_learners, n_seeds))
    marks[:, :half] = 1.0
    marks[:, half : 2 * half] = -1.0
    rng = np.random.default_rng(seed)
    for split in range(n_splits if rank else 0):
        shuffled = rng.permuted(marks, axis=1)
        u1, _, v1 = svd(_interaction(values, (shuffled > 0) / half))
        u2, _, v2 = svd(_interaction(values, (shuffled < 0) / half))
        order, _ = match_components(v1[:, :rank], v2[:, :rank])
        cosines[0, split] = np.abs(np.sum(u1[:, :rank] * u2[:, order], axis=0))
        cosines[1, split] = np.abs(np.sum(v1[:, :rank] * v2[:, order], axis=0))
    learner, word = np.median(cosines, axis=1)
    return learner, word


def bootstrap_loadings(
    values: np.ndarray, rank: int, n_bootstrap: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Seed variability carried into the loadings: `(u_boot (n, L, rank), v_boot (n, W, rank))`.

    Each draw resamples every learner's `S` seeds with replacement, each learner on its own,
    recomputes `H-hat` and its SVD, and lines its top `rank` components up with the full-data
    components in order and sign (matched on the word side). Slice `[:, :, k]` is then the
    bootstrap distribution of component `k`'s loadings.

    * **Match before summarising.** Without the matching a component whose sign flipped
      between draws would average to zero and look maximally uncertain.
    * **Spread, not centre.** A draw holds the array's own noise plus the noise of the
      resampling, so its loadings sit further from the truth than the full-data ones. Use the
      standard deviation across draws. The point estimate stays the full-data loading.
    * **Close on the word side, too wide on the learner side near the bar.** For one real
      component at `3 d*` in a 20 by 200 array, the root mean square of the standard
      deviations over the real error of the loadings had a median of 0.92 for words and 1.3
      for learners. A learner loading's interval near the bar is wider than it need be.
    """
    n_learners, n_words, n_seeds = _check_rank(values, rank)
    if n_bootstrap < 1:
        raise ValueError(f"need at least one bootstrap draw, got {n_bootstrap}")
    _, _, v_full = svd(double_centre(cell_means(values)).h)
    rng = np.random.default_rng(seed)
    equal = np.full(n_seeds, 1.0 / n_seeds)
    u_boot = np.empty((n_bootstrap, n_learners, rank))
    v_boot = np.empty((n_bootstrap, n_words, rank))
    for draw in range(n_bootstrap):
        counts = rng.multinomial(n_seeds, equal, size=n_learners)
        u, _, v = svd(_interaction(values, counts / n_seeds))
        order, signs = match_components(v_full[:, :rank], v[:, :rank])
        u_boot[draw] = u[:, order] * signs
        v_boot[draw] = v[:, order] * signs
    return u_boot, v_boot


def varimax(loadings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate `(n, r)` loadings toward simple structure. Returns `(rotated, rotation)`.

    `rotated = loadings @ rotation`, with `rotation` an `(r, r)` matrix whose columns have
    unit length and stand at right angles. It maximises the variance of the squared loadings
    within each column, summed over columns, so each rotated axis has a few large loadings and
    many near zero. For `r == 1` there is nothing to rotate against and `rotation` is the
    identity.

    * **Why rotate at all.** For `r > 1` the SVD fixes the retained space, not the axes in
      it: any rotation of them rebuilds `H` equally well (outline 5a). The SVD's own choice
      puts the most variance on axis one, which can mix two simple shapes into a sum and a
      difference. Naming an unrotated axis then names the mixture.
    * **No normalisation of rows** (no Kaiser weighting). The loadings are rotated as given.
    * **Columns come back in no promised order or sign.** The criterion does not change when
      columns swap or flip. Line a rotation up with something with :func:`match_components`.
    """
    matrix = np.asarray(loadings, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"expected an (n, r) loading matrix, got shape {matrix.shape}")
    n_rows, n_columns = matrix.shape
    rotation = np.eye(n_columns)
    if n_columns < 2:
        return matrix.copy(), rotation
    criterion = 0.0
    for _ in range(_VARIMAX_SWEEPS):
        rotated = matrix @ rotation
        gradient = matrix.T @ (rotated**3 - rotated * np.sum(rotated**2, axis=0) / n_rows)
        left, singular, right = np.linalg.svd(gradient)
        rotation = left @ right
        if singular.sum() <= criterion * (1.0 + _VARIMAX_TOLERANCE):
            break
        criterion = float(singular.sum())
    return matrix @ rotation, rotation


# --------------------------------------------------------------------------
# The stage, as tables
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Fit:
    """Stage 5a on one scale, before it is laid out as rows."""

    array: AcquisitionArray
    parts: Decomposition
    nulls: np.ndarray
    null_s: np.ndarray
    u: np.ndarray
    s: np.ndarray
    v: np.ndarray
    rank: int
    noise_sd: float
    rho: float


def _fit(array: AcquisitionArray, n_splits: int, seed: int) -> _Fit:
    """Decompose one scale, draw its nulls, and count the components that clear them."""
    values = array.values
    parts = double_centre(cell_means(values))
    nulls = split_nulls(values, n_splits, seed)
    null_s = null_spectra(nulls)
    u, s, v = svd(parts.h)
    return _Fit(
        array=array,
        parts=parts,
        nulls=nulls,
        null_s=null_s,
        u=u,
        s=s,
        v=v,
        rank=retained_rank(s, null_s),
        noise_sd=_noise_sd(nulls, len(array.configs), len(array.words)),
        rho=reliability(parts.h, nulls),
    )


def _abs_correlation(loadings: np.ndarray, effect: np.ndarray) -> np.ndarray:
    """Absolute Pearson correlation of each column of `loadings (n, K)` with `effect (n,)`.

    NaN in every place when the effect is the same for every unit, as `alpha` is on `level`:
    there is nothing to set a loading against.
    """
    centred = loadings - loadings.mean(axis=0)
    main = effect - effect.mean()
    scale = float(np.linalg.norm(main))
    if scale == 0.0:
        return np.full(loadings.shape[1], np.nan)
    return np.abs(main @ centred) / (scale * np.linalg.norm(centred, axis=0))


def _best_cosine(own: np.ndarray, others: list[np.ndarray]) -> np.ndarray:
    """For each column of `own`, the largest absolute cosine with any column in `others`.

    NaN in every place when `others` holds no column: nothing to compare with.
    """
    if not others:
        return np.full(own.shape[1], np.nan)
    return np.abs(own.T @ np.concatenate(others, axis=1)).max(axis=1)


def _rotated(u: np.ndarray, v: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The retained loadings turned toward simple structure: `(u_rotated, v_rotated)`.

    `u (L, r)` and `v (W, r)` are the retained loadings and `weights (r,)` their shrunk
    values. The components with a weight above zero are turned among themselves. Their word
    loadings, each scaled by its weight, go through :func:`varimax`, and the turned axes are
    brought back to unit length. The learner loadings take the same turn. Rotated axis `k` is
    the one nearest component `k`, pointing its way.

    * **A component with no weight is left out** and keeps its plain loading on both sides.
      So does a lone component with weight, which has nothing to turn against.
    * **The weights are the point.** At unit length a component kept past the true rank
      weighs as much as a real one, and varimax blends the two. :func:`analyse` gives the
      cost.
    * **What the turn keeps.** The learner axes keep unit length and stay at right angles.
      The word axes keep unit length only. Each turned pair, weighted by the length its word
      axis had before it was brought back to unit length, adds up with the others to the
      denoised interaction.
    """
    u_rotated, v_rotated = u.copy(), v.copy()
    live = np.flatnonzero(weights > 0)
    if len(live) > 1:
        weighted = v[:, live] * weights[live]
        turned, rotation = varimax(weighted)
        order, signs = match_components(v[:, live], turned)
        rotation = rotation[:, order] * signs
        turned = weighted @ rotation
        v_rotated[:, live] = turned / np.linalg.norm(turned, axis=0)
        u_rotated[:, live] = u[:, live] @ rotation
    return u_rotated, v_rotated


def analyse(
    arrays: Mapping[str, AcquisitionArray], n_splits: int, n_bootstrap: int, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Stage 5a on every look: `(spectrum, loadings, denoised, report)`.

    `arrays` maps a scale name to the array on that scale, over the same learners and words.
    The nulls are `variance.split_nulls(values, n_splits, seed)`. Pass `cfg.analysis.seed`, as
    Stages 4 and 5b do, so all three judge against the same draws.

    * `spectrum`: one row for **every** component of every scale, `K = min(L - 1, W - 1)` per
      scale, retained or not. `shrunk_value` and `variance_share` are 0 and the stability
      and cross columns null for a component that is not retained. `variance_share` is
      `debias(s) ** 2 / (sum_squares(H-hat) - mean null sum of squares)`. Its denominator is the
      estimate of the true interaction's sum of squares, which is not positive when reliability is
      at or below zero. A share is then meaningless, so read `reliability` first. `align_beta` is
      filled for every component, and so is `align_alpha`, except on `level`, where no learner's
      mean differs from another's and it is null.
    * `loadings`: rows for retained components only, both sides. Empty, with the right
      columns, when no scale retained anything. `loading_rotated` turns the retained
      components whose `shrunk_value` is above zero among themselves. Their word loadings,
      each scaled by its `shrunk_value`, go through :func:`varimax` and are brought back to
      unit length, and the learner loadings take the same turn. Rotated axis `k` is the one
      nearest component `k`, pointing its way. A component with `shrunk_value` 0 is left out
      of the turn and keeps its plain loading, as does a lone component with weight. Rotated
      learner axes stand at right angles. Rotated word axes need not. Each rotated pair,
      weighted by the length its word axis had before it was brought back to unit length,
      adds up with the others to `denoised`.
    * `denoised`: one row per cell, from :func:`denoise` at the retained rank.
    * `report`: per scale, `rank` and the four numbers of :func:`residual_check`.

    `cross_scale_*` is the largest absolute cosine between a retained component and any
    retained component of the other scale of its clock, on unrotated loadings: `log2` against
    `raw`. Null on `level`, the one scale of its clock, and when the other scale is not given
    or retained none. One array filed under both scales reads 1.

    `cross_clock_*` is the same against the scales of the other clock (`schemas.CLOCKS`):
    `level` for a `log2` or `raw` component, `log2` and `raw` together for a `level` one.
    Null when the other clock is not given or retained none.

    **The outline's rule for pace (4.4):** an examples-clock component aligned with `beta`
    that `level` lacks is pace until shown otherwise, and a component on both clocks is
    trusted. Five cautions:

    * **Read it beside `stability_word`.** Both clocks are read from the same runs, so a
      component that is mostly noise can match its twin on the other clock.
    * **Pace and a word effect on one learner axis share a component.** The SVD puts both in
      one. Its part beyond `beta` matches the word effect on `level`, so it reads on both
      clocks, and its part along `beta` is still pace until shown otherwise.
    * **It is a best single cosine.** When the other clock splits one direction over two of
      its components, the column reads less than the length of its projection onto both.
    * **Not on a `raw` row.** Raw weighs each word by about `2 ** (alpha + beta)`, so its
      word loadings are not the ones `level` holds. With a word effect on both clocks and no
      pace, the raw component nearest it read below 0.5 where log2 read above 0.8, in each
      of 500 arrays of 8 learners, 120 words and 8 seeds (the test reads one). A raw
      component's clock is read through its log2 twin: its `cross_scale_word`, then that
      log2 row.
    * **`level` holds none of a learner's pace only when a run's noise keeps time with the
      run's own clock.** Noise that keeps time with examples lets part of the pace onto
      `level`, as a level component on `beta`. The level clock also has an artifact of its
      own: a noisier learner's order is more scrambled, which puts structure on `level` that
      the examples clock lacks (outline 4.4).

    **Chance is not zero in `cross_scale_*`, and on the learner side it is high.** Two
    directions that share nothing have an absolute cosine that averages 0.50 over 4 learners
    and 0.19 over 20, about `0.8 / sqrt(L - 1)` once learners are many. The column takes the
    largest over the other scale's retained components, so it rises with that rank. In pairs
    of arrays that shared nothing, each with one component at `3 d*`:

    * 4 learners, 300 words, 24 seeds: `cross_scale_learner` had a mean of 0.48, 0.69 and
      0.83 when the other scale kept 1, 2 and 3 components, and was above 0.8 in a quarter
      of all pairs.
    * 20 learners, 200 words, 12 seeds: 0.17, 0.28, 0.30 and 0.31 for 1, 2, 3 and 4 or more.
    * Once the other scale keeps `L - 1` components its learner loadings span every centred
      direction, and the column cannot fall below `1 / sqrt(L - 1)`: 0.58 at 4 learners.
    * `cross_scale_word` had a median of 0.05 and 0.08 in the same pairs and never passed
      0.21.

    **With few learners, read the word column.** A high `cross_scale_learner` alone does not
    show that a component survives the change of scale. Between components that share
    nothing, `cross_clock_*` is a cosine of the same kind and has at least the same chance
    levels, more when the other clock retained several components. On a `level` row it
    takes the largest over the components of two scales, so it reads a little higher by
    chance.

    **`loading_rotated` weighs a component by what it adds to `denoised`.** The retention
    rule keeps noise components beside real ones, and at unit length varimax blends them in.
    Figures for 20 learners, 200 words and 12 seeds, over 60 arrays whose rank ran past the
    truth. Each is a median cosine with the planted axis, words then learners.

    * One real component at `3 d*`, independent noise: 0.85 and 0.98 for the plain loading,
      and the same for `loading_rotated` in every array to within 0.002. Varimax of the same
      loadings at unit length gave 0.73 and 0.92.
    * The same under clusters of 10 words correlated at 0.6: 0.81 and 0.95 plain, 0.82 and
      0.94 rotated, 0.72 and 0.87 at unit length. **The median holds and single arrays do
      not.** :func:`shrink` assumes independent noise, so a clustered noise component can
      keep a weight and be turned in with the real one. In 8 of the 60 arrays the rotated
      word axis lay more than 0.03 further from the planted axis than the plain loading did,
      and in 13 the learner axis. The worst lost 0.25 and 0.30. So where noise may be
      clustered, check a rotated axis against its plain loading.
    * Two real components of equal size at `4 d*`, each word axis on its own half of the
      words. The SVD mixes them, and this is the case rotation is for: 0.84 and 0.91 plain,
      0.91 and 0.99 rotated, which is what one component of that size allows
      (`design.expected_alignment`). Under clusters: 0.84 and 0.91 plain, 0.90 and 0.98
      rotated, and no array lost more than 0.005. At unit length 0.79 and 0.96 under
      independent noise, 0.78 and 0.93 under clusters.

    **Read `retained` beside `shrunk_value` and `stability_word`.** The rule runs past the
    true rank (:func:`retained_rank`). A retained component with `shrunk_value` 0 cleared the
    bar of its own rank from inside the noise spectrum. It adds nothing to `denoised`, and it
    still gets loadings rows, with `loading_rotated` equal to `loading`.
    """
    import pandas as pd

    if not arrays:
        raise ValueError("no array to analyse: `arrays` is empty")
    labels = {(array.configs, array.words) for array in arrays.values()}
    if len(labels) != 1 or any(scale != array.scale for scale, array in arrays.items()):
        raise ValueError(
            "every array must cover the same learners and words, under the key of its own scale"
        )
    fits = {scale: _fit(array, n_splits, seed) for scale, array in arrays.items()}

    spectrum: list[pd.DataFrame] = []
    loadings: list[pd.DataFrame] = []
    denoised: list[pd.DataFrame] = []
    report: dict[str, Any] = {}
    for scale, fit in fits.items():
        configs, words, values = fit.array.configs, fit.array.words, fit.array.values
        n_learners, n_words, rank, n_components = len(configs), len(words), fit.rank, len(fit.s)
        kept = slice(0, rank)
        retained = np.arange(n_components) < rank

        null_sum_squares = float(np.sum(np.square(fit.nulls), axis=(1, 2)).mean())
        debiased = debias(fit.s, fit.noise_sd, n_learners, n_words)
        shrunk = shrink(fit.s, fit.noise_sd, n_learners, n_words)
        stability = np.full((2, n_components), np.nan)
        stability[:, kept] = split_half_stability(values, rank, n_splits, seed)
        # Rows 0 and 1 against the other scale of this clock, rows 2 and 3 against the other clock.
        cross = np.full((4, n_components), np.nan)
        for row, same in ((0, True), (2, False)):
            others = [
                other
                for name, other in fits.items()
                if name != scale
                and other.rank > 0
                and (schemas.CLOCKS[name] == schemas.CLOCKS[scale]) == same
            ]
            cross[row, kept] = _best_cosine(fit.u[:, kept], [o.u[:, : o.rank] for o in others])
            cross[row + 1, kept] = _best_cosine(fit.v[:, kept], [o.v[:, : o.rank] for o in others])
        spectrum.append(
            pd.DataFrame(
                {
                    "scale": pd.array([scale] * n_components, dtype="string"),
                    "component": np.arange(1, n_components + 1, dtype=np.int32),
                    "singular_value": fit.s,
                    "null_mean": fit.null_s.mean(axis=0),
                    "null_p95": np.percentile(fit.null_s, RETENTION_PERCENTILE, axis=0),
                    "retained": retained,
                    "shrunk_value": np.where(retained, shrunk, 0.0),
                    "variance_share": np.where(
                        retained, debiased**2 / (sum_squares(fit.parts.h) - null_sum_squares), 0.0
                    ),
                    "stability_learner": stability[0],
                    "stability_word": stability[1],
                    "align_alpha": _abs_correlation(fit.u, fit.parts.alpha),
                    "align_beta": _abs_correlation(fit.v, fit.parts.beta),
                    "cross_scale_learner": cross[0],
                    "cross_scale_word": cross[1],
                    "cross_clock_learner": cross[2],
                    "cross_clock_word": cross[3],
                }
            )
        )

        if rank:
            u_rotated, v_rotated = _rotated(fit.u[:, kept], fit.v[:, kept], shrunk[kept])
            u_boot, v_boot = bootstrap_loadings(values, rank, n_bootstrap, seed)
            for side, names, plain, rotated, boot in (
                ("learner", configs, fit.u[:, kept], u_rotated, u_boot),
                ("word", words, fit.v[:, kept], v_rotated, v_boot),
            ):
                n_rows = rank * len(names)
                loadings.append(
                    pd.DataFrame(
                        {
                            "scale": pd.array([scale] * n_rows, dtype="string"),
                            "component": np.repeat(
                                np.arange(1, rank + 1, dtype=np.int32), len(names)
                            ),
                            "side": pd.array([side] * n_rows, dtype="string"),
                            "label": pd.array(np.tile(names, rank), dtype="string"),
                            "loading": plain.T.ravel(),
                            "loading_rotated": rotated.T.ravel(),
                            "loading_sd": boot.std(axis=0, ddof=1).T.ravel(),
                        }
                    )
                )

        h_denoised = denoise(fit.parts.h, rank, fit.rho, fit.noise_sd)
        denoised.append(
            pd.DataFrame(
                {
                    "scale": pd.array([scale] * h_denoised.size, dtype="string"),
                    "config": pd.array(np.repeat(configs, n_words), dtype="string"),
                    "word": pd.array(np.tile(words, n_learners), dtype="string"),
                    "h_denoised": h_denoised.ravel(),
                }
            )
        )
        report[scale] = {"rank": rank, **residual_check(fit.parts.h, h_denoised, fit.nulls)}

    return (
        schemas.validate(pd.concat(spectrum, ignore_index=True), "spectrum"),
        schemas.validate(
            pd.concat(loadings, ignore_index=True) if loadings else schemas.empty_frame("loadings"),
            "loadings",
        ),
        schemas.validate(pd.concat(denoised, ignore_index=True), "denoised"),
        report,
    )
