"""Stage 5b, naming the structure: what a retained axis of `H` means.

Stage 5a splits `H-hat` into components and retains the ones that stand above the seed-split
null. This module asks whether properties of the words, and of the learners, explain a retained
component's loadings. The word loadings `v[:, k]` are set against word features and the learner
loadings `u[:, k]` against the configuration options that vary. Together the two sides say
which learners are sensitive to which word property.

* **Run only when a component was retained.** :func:`name` writes no row for a scale with
  rank zero. The leading "component" of pure noise still has loadings, and they would get an
  alignment and a p-value like any other.
* **The seed-split null judges every feature.** The nulls are `variance.split_nulls` with the
  same `n_splits` and `seed` as Stages 4 and 5a, so a name is judged against the very matrices
  that set the retention bar. Their noise has the covariance of `H-hat`'s. Neighbouring words
  plausibly fluctuate together within a run, and a neighbourhood feature follows that same
  grouping. With clusters of 10 words correlated at 0.6, no interaction and a feature constant
  within clusters, a chi-square reference that assumes independent noise passed the feature
  in 100 arrays of 100. The seed-split null passed it in 8. That is with no interaction. Once
  a component is real, `alignment_p` is another matter: see below.
* **A second null asks the question a name needs.** The seed-split null asks whether an
  axis is noise. It does not ask whether a feature unrelated to the axis would line up with
  it anyway. :func:`shuffle_test` does: it deals the word families, or the learner
  configurations, out at random against the features. `shuffle_p` judges the pre-specified
  feature and `best_of_all_p` every other one, against the best that any of them reached by
  chance. Words are shuffled by family because words of one family share their features.
* **Two tests that answer two questions.** `alignment_p` asks whether component `k` points
  along the feature more than a noise component of the same rank does. `projected_sum_squares_p`
  asks whether `H-hat` holds a larger sum of squares along the feature than noise does, and needs no
  SVD. The second passes unrelated features once `H` is strong: :func:`projected_sum_squares` gives
  the rates. Read the two together.
* **`alignment_p` is calibrated only when noise is equally strong in every direction.** It
  sets a signal direction, the retained loading, against noise directions, the same-rank
  loadings of the nulls. Under equal independent noise an unrelated feature passed it at
  0.05 in 4% to 7% of arrays. Under noise with a shape a null loading lies where the noise
  is strong, and the p-value follows where the feature lies in the noise, not whether it
  names the axis. With one real component unrelated to the feature:

  * **A feature that varies where the noise is weak passes far too often.** With clusters of
    10 words correlated at 0.6, a contrast among the words of each cluster passed in 32% to
    46% of arrays. With ten learners at noise sd 1.4 and ten at 0.7, an option that varies
    among the quiet learners passed in 58% to 78%, and the plain indicator of the noisy
    learners in 32% to 42%.
  * **A feature that varies where the noise is strong almost never passes, even when it is
    truly tied to the axis.** A feature constant within clusters and unrelated to the axis
    passed in under 1%. One tied to the axis at a cosine of 0.2 was found in 3% to 5% of
    arrays at `3 d*` and in under 1% at `6 d*`, against 79% to 82% and 95% to 97% under
    independent noise. A stronger component does not help. A strong tie still shows: with
    the axis itself constant within clusters and the feature at a cosine of 0.7 to it, it
    was found in 98% of arrays at `3 d*`.
  * **Requiring both tests does not protect.** `projected_sum_squares_p` passes most features
    once `H` is strong, so the within-cluster contrast passed both tests in 17% to 26% of
    arrays at `3 d*` and in 38% to 46% at `6 d*`.

  * **A feature and an axis that are both constant within groups of words pass by sharing
    the grouping, with no noise shape needed.** Under independent noise, with the axis
    constant within clusters of 10 words, an unrelated feature that is also constant within
    those clusters passed in 49% of arrays at `3 d*` and 55% at `6 d*` (one run of 150
    arrays each). The nulls' loadings are free to point anywhere in `W - 1` directions,
    while the feature and the axis share the few directions the grouping leaves. The null
    asks whether the axis is noise. It does not ask whether the feature is exchangeable
    across words, and words of one family are not.

  Each range spans four runs of 100 to 300 arrays, at `3 d*` and at `6 d*`. A neighbourhood
  feature is roughly constant within neighbourhoods, and neighbours plausibly share noise.
  That is the second case: the confirmatory test can miss a true but modest tie, and a pass
  on a feature that varies within neighbourhoods proves little.
* **A name must not be difficulty in disguise.** Neighbourhood measures go with word
  difficulty, which is `beta` and is not in `H` at all. `alignment_beyond_main` is the
  alignment that is left once the main effect is taken out of both the loading and the
  feature. On the raw scale a product of main effects leaves a component that is the main
  effect itself, and any feature that goes with difficulty aligns with it and passes both
  tests.
* **A claim about `H`, never about difficulty.** "Frequent words are acquired earlier" is
  about `beta`. "Frequency separates the words learners disagree on" is about `H`. Every
  number here is of the second kind.
* **Only neighbourhood consistency is confirmatory, and only against component 1**
  (:data:`CONFIRMATORY`). The outline pre-specifies one test, its alignment with `v1`. The
  retention rule often keeps more than one component (`structure.retained_rank`), and a
  flag on each would turn that one test into several. Every other row is exploratory and
  is marked so, the feature's own rows on later components among them.
* **A coefficient's sign is half a statement.** A component's sign is a convention
  (`structure.svd`), and both sides flip together. What holds is the product: a positive word
  coefficient with a positive learner coefficient says that learners high on that option are
  slowed on words high on that feature.
* **Each look is named on its own.** A name counts when it holds on every look: on both
  scales, and on the level clock (outline 5b). On `level` the learner side has no main
  effect, so there `alignment_beyond_main` is the plain alignment.
* **Above rank one the axes are fixed only up to rotation.** The loadings named here are the
  unrotated ones, which can each mix two simple shapes, so one feature can be split between
  two rows. Two numbers do not depend on the rotation: the projected sum of squares, and the root of
  the sum of a feature's squared alignments over the retained components, which is its
  cosine with the retained space.

Every figure quoted here and in a docstring below was measured on `lexlearn.synthetic` arrays
of 20 learners, 200 words and 12 seeds. There are two exceptions. Learners that differ in
noise level, which that module does not draw, are built in the test that pins them. The
figures of `shuffle_test` were measured on loadings and features drawn directly.
The slow tests in `tests/test_naming.py` pin the main figures.

numpy at import. pandas is imported inside the functions that need it. No torch.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

import numpy as np

from lexlearn import LexlearnError, schemas
from lexlearn.structure import bootstrap_loadings, svd
from lexlearn.variance import (
    AcquisitionArray,
    Decomposition,
    cell_means,
    double_centre,
    permutation_p,
    split_nulls,
)

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "CONFIRMATORY",
    "SIDES",
    "alignment",
    "centred_unit",
    "name",
    "name_side",
    "partial_alignment",
    "projected_sum_squares",
    "shuffle_test",
]

#: The two sides of a component. `word` sets `v[:, k]` against word features, with `beta` as
#: the main effect. `learner` sets `u[:, k]` against configuration options, with `alpha`.
SIDES: Final[tuple[str, ...]] = ("word", "learner")

#: The pre-specified word feature (outline, 5b): neighbourhood consistency, the `opc` column
#: of the `words` table. The same name as `lexlearn.words.CONFIRMATORY`, spelled here so that
#: this module does not import the word pipeline.
CONFIRMATORY: Final[tuple[str, ...]] = ("opc",)

#: A remainder shorter than this share of the vector it came from is rounding, not direction.
_COLLAPSED: Final[float] = 1e-9

#: How many missing labels an error names before it counts the rest.
_NAMED: Final[int] = 5

#: With this many orderings of the units or fewer, a shuffle test tries every one of them
#: and its p-value is exact. Eight configurations have 40,320 orderings.
_ENUMERATE: Final[int] = 50_000

#: Shuffles scored at a time. Bounds the memory of a shuffle test, changes no number.
_SHUFFLE_BLOCK: Final[int] = 256


# --------------------------------------------------------------------------
# One loading against one feature
# --------------------------------------------------------------------------


def _is_constant(values: np.ndarray) -> bool:
    """True when the finite entries hold fewer than two distinct values.

    Compared exactly, on the values themselves. The mean of seven copies of 0.1 is not 0.1 in
    floats, so a test on the centred values would let a constant through as rounding noise.
    """
    held = values[np.isfinite(values)]
    return held.size == 0 or bool(held.min() == held.max())


def _centred(feature: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`(present, centred)`: which units hold a value, and those values minus their mean."""
    values = np.asarray(feature, dtype=np.float64)
    if values.ndim != 1:
        raise ValueError(f"expected one feature value per unit, got shape {values.shape}")
    if _is_constant(values):
        raise ValueError(
            "the feature is the same for every unit that has a value, so it has no direction "
            "to set a loading against"
        )
    present = np.isfinite(values)
    return present, values[present] - values[present].mean()


def centred_unit(feature: np.ndarray) -> np.ndarray:
    """A feature as a direction: centred, missing entries at zero, unit length.

    The mean of the finite entries is subtracted from them, every other entry is set to 0,
    and the result is scaled to length 1. It sums to zero, as every loading of a double-centred
    matrix does.

    * **A missing value pulls in no direction.** Zero is the mean after centring, so a unit
      with no value neither supports nor opposes the feature. Filling the gap before centring
      would move the mean and give the unit a pull.
    * **Missing values still cost.** The unit's loading stays in the loading's length, so the
      more of a component sits on units with no value, the lower every alignment with this
      feature can be.

    `ValueError` when the feature is constant over the units that have a value: a constant
    has no direction.
    """
    present, centred = _centred(feature)
    direction = np.zeros(present.shape)
    direction[present] = centred / np.linalg.norm(centred)
    return direction


def alignment(loading: np.ndarray, feature: np.ndarray) -> float:
    """The absolute cosine between a loading vector and `centred_unit(feature)`. 0 to 1.

    With no missing value it is the absolute Pearson correlation of the loading with the
    feature. Absolute, because a component and its negation are one shape.

    **It is attenuated near the bar.** An estimated loading is the true axis mixed with noise,
    and this is the feature's cosine with the true axis times the loading's cosine with it
    (`design.expected_alignment`). A feature correlated 0.7 with the word axis of a 20 by 200
    array aligned at 0.41 with the component at `1.5 d*`, 0.60 at `3 d*` and 0.67 at `6 d*`.
    So a modest value near the detection threshold understates the feature.
    """
    vector = np.asarray(loading, dtype=np.float64)
    direction = centred_unit(feature)
    if vector.shape != direction.shape:
        raise ValueError(
            f"the loading has shape {vector.shape} and the feature {direction.shape}: one "
            "value per unit is needed in each"
        )
    length = float(np.linalg.norm(vector))
    if length == 0.0:
        raise ValueError("a loading of zeros has no direction")
    return float(abs(vector @ direction) / length)


def _without(values: np.ndarray, main: np.ndarray) -> np.ndarray:
    """`values` centred, with its least-squares fit on the main effect taken out."""
    centred = values - values.mean()
    effect = main - main.mean()
    size = float(effect @ effect)
    return centred if size == 0.0 else centred - (centred @ effect) / size * effect


def partial_alignment(loading: np.ndarray, feature: np.ndarray, main: np.ndarray) -> float:
    """The alignment left once the main effect is taken out of both vectors. 0 to 1.

    `main` is `beta` for word loadings and `alpha` for learner loadings. The loading is
    regressed on it over every unit and the feature over the units that have a value. The
    result is the absolute cosine of the two remainders: with no missing value, the absolute
    partial correlation of loading and feature given the main effect.

    This is the outline's "not difficulty in disguise". Neighbourhood measures go with
    difficulty. A feature that aligns with a component only because both follow `beta` has a
    high :func:`alignment` and nothing here. On a pure speed-times-difficulty array read on
    the raw scale, a feature correlated 0.86 with word difficulty aligned at 0.86 with the one
    component and at 0.05 beyond the main effect (medians of 100 arrays, 200 words). A planted
    name on an additive array kept 0.60 in both.

    * **Zero when nothing is left.** A feature that is the main effect up to shift and scale
      has no remainder, and neither has a loading that is the main effect. The result is then
      0, not the cosine of two vectors of rounding error. With two units every centred vector
      is one direction, so this is always 0.
    * **Chance is not zero.** The remainder of a loading that is nearly the main effect is
      short and mostly noise, and it is set against the feature at full length all the same.
      Two unrelated directions over `n` units have an absolute cosine of about
      `0.8 / sqrt(n)` on average: 0.06 for 200 words and 0.19 for 20 learners.
    """
    vector = np.asarray(loading, dtype=np.float64)
    effect = np.asarray(main, dtype=np.float64)
    present, centred = _centred(feature)
    if not vector.shape == effect.shape == present.shape:
        raise ValueError(
            f"the loading, the feature and the main effect need one value per unit each, got "
            f"shapes {vector.shape}, {present.shape} and {effect.shape}"
        )
    rest = _without(vector, effect)
    beyond = np.zeros(present.shape)
    beyond[present] = _without(centred, effect[present])
    rest_length, beyond_length = float(np.linalg.norm(rest)), float(np.linalg.norm(beyond))
    loading_gone = rest_length <= _COLLAPSED * np.linalg.norm(vector)
    feature_gone = beyond_length <= _COLLAPSED * np.linalg.norm(centred)
    if loading_gone or feature_gone:
        return 0.0
    return float(abs(rest @ beyond) / (rest_length * beyond_length))


def _units_last(matrices: np.ndarray, side: str) -> np.ndarray:
    """`(..., L, W)` with the named side's units on the last axis."""
    if side == "word":
        return matrices
    if side == "learner":
        return np.swapaxes(matrices, -1, -2)
    raise ValueError(f"unknown side {side!r}; the sides are {SIDES}")


def projected_sum_squares(h: np.ndarray, feature: np.ndarray, side: str) -> float:
    """The sum of squares of `H-hat` along a feature. Needs no SVD.

    With `f = centred_unit(feature)`: `|h @ f| ** 2` when `side == "word"` and
    `|f @ h| ** 2` when `side == "learner"`. Each learner's row of `h` is projected on the
    word feature (or each word's column on the learner feature) and the squares are summed.
    Over a full set of centred directions at right angles the values sum to `sum_squares(h)`.

    It does not depend on which components were retained, or on how they were rotated.

    **Its p-value alone is not a test of a name.** Set against the same statistic of the
    seed-split nulls, it asks whether any interaction at all lies along the feature. A strong
    component adds to the sum of squares along every direction that does not stand at right angles
    to it, and a random feature never quite does. So the stronger `H` is, the more unrelated
    features pass. With 20 learners, 200 words, 12 seeds and one planted component, an unrelated
    feature passed at 0.05 in 7% of arrays with no interaction, 10% at `1.5 d*`, 16% at `3 d*`, 39%
    at `6 d*` and 66% at `12 d*` (400 arrays each). `alignment_p` sets the component's direction
    against a noise direction and does not move with the strength of `H`: it passed the same feature
    in 4% to 7% throughout, and both passed together in 2% to 5%. A feature correlated 0.7 with the
    planted axis passed both in 99% of arrays at `1.5 d*` and in every array above.

    **Those rates hold for equal independent noise, and only there.** Under noise with a
    shape `alignment_p` is not calibrated, and asking for both tests does not make up for
    it. With clusters of 10 words correlated at 0.6, an unrelated feature that varies within
    clusters, where the noise is weak, passed `alignment_p` in 32% to 46% of arrays and both
    tests in 17% to 46%. One that varies between clusters, where the noise is strong, almost
    never passed, even when truly tied to the axis at a cosine of 0.2 (3% to 5% at `3 d*`,
    against 79% to 82% under independent noise). The module docstring gives every case.

    **The short side leaks more.** An unrelated direction over 20 learners lies ten times
    nearer the learner axis, in squared cosine, than one over 200 words lies to the word
    axis. In the same arrays an unrelated learner option passed at 0.05 in 4% with no
    interaction, 12% at `1.5 d*`, 37% at `3 d*` and 65% at `6 d*`. `alignment_p` passed it in
    4% to 5% throughout, again under equal independent noise. With ten learners twice as
    noisy as the other ten it passed an unrelated option that varies among the quiet ones
    in 58% to 78% of arrays.
    """
    matrix = _units_last(np.asarray(h, dtype=np.float64), side)
    return float(np.sum(np.square(matrix @ centred_unit(feature))))


def _group_means(values: np.ndarray, index: np.ndarray, n_groups: int) -> np.ndarray:
    """Mean of each column of `values` within each group, over the entries that hold a value.

    `values` is `(units, columns)` with NaN for a missing entry, and `index` gives each unit's
    group. A group with no value in a column gets NaN there.
    """
    held = np.isfinite(values)
    totals = np.zeros((n_groups, values.shape[1]))
    counts = np.zeros((n_groups, values.shape[1]))
    np.add.at(totals, index, np.where(held, values, 0.0))
    np.add.at(counts, index, held)
    return np.where(counts > 0, totals / np.maximum(counts, 1), np.nan)


def shuffle_test(
    loading: np.ndarray,
    features: np.ndarray,
    groups: Sequence[Hashable] | None,
    exploratory: np.ndarray,
    *,
    n_shuffles: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Would a feature line up with an axis this well if its units were dealt out at random?

    `loading` is `(units, rank)`, one column per retained component. `features` is
    `(units, n_features)`, NaN where a unit has no value. Returns `(shuffle_p, best_p)`, both
    `(rank, n_features)`.

    The seed-split null asks whether an axis is noise. It cannot ask whether a feature that
    has nothing to do with the axis would still line up with it, and that is the question a
    name answers. This test asks it directly. The units are shuffled against the feature
    table, the alignment of every feature with the shuffled loading is taken, and
    `shuffle_p` is the share of shuffles in which a feature aligned at least as well as it
    really did.

    **Families are shuffled, never single words.** `groups` gives each unit a label, and
    units with one label move together: the loading and every feature are averaged within a
    group first, and the groups are shuffled. Words of one family share their features and
    plausibly their noise, so single words are not interchangeable and shuffling them makes
    chance look smaller than it is. With nothing related to the axis, 12 features, and both
    the axis and the features running in families of 10 whose members correlate at 0.5,
    shuffling single words named a feature in 78% of 400 arrays of 1,000 words. Shuffling
    the families named one in 6%. Families of 5 gave 40% against 4%, and families of 20
    gave 94% against 5%. `groups=None` shuffles the units themselves, which is right for
    learner configurations and wrong for words.

    **`best_p` is the bar for a feature nobody named in advance.** Looking at several
    features and keeping the best is itself a way of finding something. So each feature is
    also set against the best alignment *any* feature marked in `exploratory` reached in
    each shuffle. With 12 unrelated features, taking the best at its own `shuffle_p` named
    something in 42% of 400 arrays. `best_p` named something in 6%, and still found a
    feature correlated 0.4 with the axis in every array, and one correlated 0.15 in 98%.
    Adding a feature raises this bar for all of them. `exploratory` is `(rank, n_features)`;
    `best_p` is NaN where it is False, which is where a pre-specified test stands on its own
    `shuffle_p`.

    **Few units, few answers.** With 8 units or fewer every ordering is tried and the
    p-value is exact: no smaller value exists than one over the number of orderings, 1 in
    24 for four learner configurations. So four configurations can never name a learner
    option at 0.01, whatever the data. Above that, `n_shuffles` random orderings are drawn
    from `seed` and the count gets the usual one added to both sides.

    **The number of configurations, not of seeds, sets what the learner side can find.**
    With 4 options and nothing related, some option correlated 0.30 or more with the axis
    in 88% of arrays of 10 configurations: a fixed bar on a correlation is no test at this
    size. `best_p` named one in 5% (2,000 arrays). An option truly correlated 0.8 with the
    axis was found in 38% of arrays of 6 configurations, 81% of 10 and all but one in 400
    of 20. Those rates are for loadings known exactly, so real ones are lower.

    NaN in `shuffle_p` when a feature does not vary between groups: all of its variation is
    inside families, and a shuffle of families cannot see it.

    The figures above were measured on loadings and features drawn directly, 400 arrays
    a cell unless said, and are pinned by the slow tests of `tests/test_naming.py`.
    """
    vectors = np.asarray(loading, dtype=np.float64)
    table = np.asarray(features, dtype=np.float64)
    if vectors.ndim != 2 or table.ndim != 2 or len(vectors) != len(table):
        raise ValueError(
            f"the loadings have shape {vectors.shape} and the features {table.shape}: both "
            "need one row per unit"
        )
    marked = np.asarray(exploratory, dtype=bool)
    rank, n_features = vectors.shape[1], table.shape[1]
    if marked.shape != (rank, n_features):
        raise ValueError(f"`exploratory` must have shape {(rank, n_features)}, got {marked.shape}")
    if groups is None:
        index, n_groups = np.arange(len(vectors)), len(vectors)
    else:
        if len(groups) != len(vectors):
            raise ValueError(f"{len(groups)} group labels for {len(vectors)} units")
        place: dict[Hashable, int] = {}
        index = np.array([place.setdefault(label, len(place)) for label in groups])
        n_groups = len(place)
    grouped = _group_means(vectors, index, n_groups)
    grouped = grouped - grouped.mean(axis=0)
    by_group = _group_means(table, index, n_groups)
    testable = np.array([not _is_constant(column) for column in by_group.T])
    directions = np.zeros((n_groups, n_features))
    for j in np.flatnonzero(testable):
        directions[:, j] = centred_unit(by_group[:, j])
    observed = np.abs(grouped.T @ directions)

    exact = n_groups <= 8 and math.factorial(n_groups) <= _ENUMERATE
    if exact:
        orders = np.array(list(itertools.permutations(range(n_groups))))
    else:
        rng = np.random.default_rng([seed, 0x5F1E])
        orders = rng.permuted(np.tile(np.arange(n_groups), (n_shuffles, 1)), axis=1)
    at_least = np.zeros((rank, n_features))
    best_at_least = np.zeros((rank, n_features))
    slack = 1e-12 * np.abs(observed)
    for start in range(0, len(orders), _SHUFFLE_BLOCK):
        block = orders[start : start + _SHUFFLE_BLOCK]
        dealt = np.abs(np.einsum("bgk,gj->bkj", grouped[block], directions))
        at_least += (dealt >= observed - slack).sum(axis=0)
        best = np.where(marked & testable, dealt, -np.inf).max(axis=2, keepdims=True)
        best_at_least += (best >= observed - slack).sum(axis=0)
    # Every ordering tried: the count is the p-value, the true order among them. Random
    # draws: the true order is one more ordering, as likely as any drawn.
    extra = 0.0 if exact else 1.0
    shuffle_p = (extra + at_least) / (extra + len(orders))
    best_p = (extra + best_at_least) / (extra + len(orders))
    shuffle_p[:, ~testable] = np.nan
    best_p[~(marked & testable)] = np.nan
    return shuffle_p, best_p


# --------------------------------------------------------------------------
# One scale, both sides
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class _Fit:
    """One scale's interaction with its nulls and bootstrap draws, shared by both sides.

    Loadings are `(units, rank)`. Null and bootstrap loadings are `(draws, units, rank)`.
    """

    array: AcquisitionArray
    parts: Decomposition
    nulls: np.ndarray
    u: np.ndarray
    v: np.ndarray
    null_u: np.ndarray
    null_v: np.ndarray
    boot_u: np.ndarray
    boot_v: np.ndarray


def _fit(array: AcquisitionArray, rank: int, n_splits: int, n_bootstrap: int, seed: int) -> _Fit:
    """Decompose one scale and draw what its features are judged against."""
    values = array.values
    parts = double_centre(cell_means(values))
    u, _, v = svd(parts.h)
    if not 1 <= rank <= u.shape[1]:
        raise ValueError(f"rank must lie between 1 and {u.shape[1]}, got {rank}")
    nulls = split_nulls(values, n_splits, seed)
    # One null at a time, keeping `rank` vectors of each: the vectors of every null at once
    # would take as much memory again as the nulls, the largest thing here. A sign does not
    # change an absolute cosine, so the nulls need no sign rule.
    null_u = np.empty((n_splits, u.shape[0], rank))
    null_v = np.empty((n_splits, v.shape[0], rank))
    for draw, null in enumerate(nulls):
        left, _, right = np.linalg.svd(null, full_matrices=False)
        null_u[draw], null_v[draw] = left[:, :rank], right[:rank].T
    boot_u, boot_v = bootstrap_loadings(values, rank, n_bootstrap, seed)
    return _Fit(
        array=array,
        parts=parts,
        nulls=nulls,
        u=u[:, :rank],
        v=v[:, :rank],
        null_u=null_u,
        null_v=null_v,
        boot_u=boot_u,
        boot_v=boot_v,
    )


def _aligned(features: pd.DataFrame, labels: Sequence[str], side: str) -> pd.DataFrame:
    """The feature rows in the array's order. `LexlearnError` when a unit has no row."""
    absent = [label for label in labels if label not in features.index]
    if absent:
        shown = ", ".join(absent[:_NAMED])
        if len(absent) > _NAMED:
            shown += f" and {len(absent) - _NAMED} more"
        unit = "word" if side == "word" else "configuration"
        raise LexlearnError(
            f"the {side} features hold no row for {len(absent)} of the array's {len(labels)} "
            f"{unit}s: {shown}. The features and the array come from different {unit} sets. "
            "Build both from the same words table and the same config"
        )
    return features.reindex(list(labels))


def _varying(features: pd.DataFrame) -> pd.DataFrame:
    """The columns that take at least two values on these units."""
    values = features.to_numpy(dtype=np.float64, na_value=np.nan)
    return features.loc[:, [not _is_constant(column) for column in values.T]]


def _rows(
    fit: _Fit,
    features: pd.DataFrame,
    side: str,
    confirmatory: Sequence[str],
    groups: Sequence[Hashable] | None,
    n_shuffles: int,
    seed: int,
) -> pd.DataFrame:
    """The `naming` rows of one side. `features` is already in the array's order, and so is
    `groups`, the label of each unit for the shuffle test."""
    import pandas as pd

    names = [str(column) for column in features.columns]
    if len(set(names)) != len(names):
        raise ValueError(f"the {side} features repeat a column name: {names}")
    unknown = sorted(set(confirmatory) - set(names))
    if unknown:
        raise ValueError(
            f"confirmatory features {unknown} are not among the {side} features {names}. A "
            "pre-specified feature that is not tested would go unnoticed"
        )
    if not names:
        return schemas.empty_frame("naming")

    if side == "word":
        loading, null_loading, boot, main = fit.v, fit.null_v, fit.boot_v, fit.parts.beta
    else:
        loading, null_loading, boot, main = fit.u, fit.null_u, fit.boot_u, fit.parts.alpha
    table = features.to_numpy(dtype=np.float64, na_value=np.nan)
    n_units, n_features = table.shape
    rank = loading.shape[1]
    directions = np.stack([centred_unit(column) for column in table.T], axis=1)

    aligned = np.array(
        [[alignment(loading[:, k], column) for column in table.T] for k in range(rank)]
    )
    beyond = np.array(
        [
            [partial_alignment(loading[:, k], column, main) for column in table.T]
            for k in range(rank)
        ]
    )
    null_aligned = np.abs(np.einsum("nuk,uj->nkj", null_loading, directions))
    along = np.array([projected_sum_squares(fit.parts.h, column, side) for column in table.T])
    null_along = np.sum(np.square(_units_last(fit.nulls, side) @ directions), axis=1)

    # The loading times sqrt(n) has unit mean square, and so has a standardised feature, which
    # is sqrt(n) times its centred unit direction. The two factors cancel. No intercept: every
    # loading and every direction sums to zero.
    coefficient = np.full((3, rank, n_features), np.nan)
    if n_units >= n_features + 2 and np.linalg.matrix_rank(directions) == n_features:
        solve = np.linalg.pinv(directions)
        coefficient[0] = (solve @ loading).T
        coefficient[1:] = np.swapaxes(np.percentile(solve @ boot, [2.5, 97.5], axis=0), 1, 2)

    n_rows = rank * n_features
    component = np.repeat(np.arange(1, rank + 1, dtype=np.int32), n_features)
    # One pre-specified test per feature: against the first component, no other.
    pre_specified = np.tile(np.isin(names, list(confirmatory)), rank) & (component == 1)
    shuffle_p, best_p = shuffle_test(
        loading,
        table,
        groups,
        ~pre_specified.reshape(rank, n_features),
        n_shuffles=n_shuffles,
        seed=seed,
    )
    frame = pd.DataFrame(
        {
            "scale": pd.array([fit.array.scale] * n_rows, dtype="string"),
            "side": pd.array([side] * n_rows, dtype="string"),
            "component": component,
            "feature": pd.array(names * rank, dtype="string"),
            "confirmatory": pre_specified,
            "alignment": aligned.ravel(),
            "alignment_p": permutation_p(null_aligned, aligned).ravel(),
            "shuffle_p": shuffle_p.ravel(),
            "best_of_all_p": best_p.ravel(),
            "alignment_beyond_main": beyond.ravel(),
            "coefficient": coefficient[0].ravel(),
            "coefficient_lo": coefficient[1].ravel(),
            "coefficient_hi": coefficient[2].ravel(),
            "projected_sum_squares": np.tile(along, rank),
            "projected_sum_squares_p": np.tile(permutation_p(null_along, along), rank),
        }
    )
    return schemas.validate(frame, "naming")


def name_side(
    array: AcquisitionArray,
    features: pd.DataFrame,
    side: str,
    *,
    rank: int,
    n_splits: int,
    n_bootstrap: int,
    seed: int,
    confirmatory: Sequence[str] = (),
    groups: Mapping[str, Hashable] | None = None,
    n_shuffles: int = 2000,
) -> pd.DataFrame:
    """One side of Stage 5b on one scale: the `naming` rows of every feature and component.

    `features` holds one numeric column per feature, indexed by word when `side == "word"`
    and by configuration name when `side == "learner"`. Its rows are put in the array's
    order, so their order does not matter. `LexlearnError` when a unit of the array has no
    row. `rank` is the retained rank from Stage 5a, and 0 gives no rows.

    One row per component `k < rank` and feature, component first:

    * `alignment`: :func:`alignment` of the component's loading with the feature.
    * `alignment_p`: `(1 + c) / (1 + n_splits)`, with `c` the number of seed-split nulls whose
      `k`-th loading on this side aligns with the feature at least as well. Calibrated for
      equal independent noise only. Under clustered or unequal noise it passes unrelated
      features that vary where the noise is weak (32% to 78% of arrays) and misses true ones
      that vary where it is strong. The module docstring gives the measured rates.
    * `shuffle_p` and `best_of_all_p`: :func:`shuffle_test`. `groups` maps each unit to its
      group, and units of one group are shuffled together: pass each word's family on the
      word side. `None` shuffles the units themselves, as the learner side needs. A unit the
      mapping does not hold is its own group. `best_of_all_p` is null on a confirmatory row.
    * `alignment_beyond_main`: :func:`partial_alignment`, with `beta` or `alpha` taken out.
    * `projected_sum_squares` and `projected_sum_squares_p`: :func:`projected_sum_squares` of
      `H-hat`, and the same count over the nulls' projected sum of squares. A property of the
      feature, so it repeats on every component row.
    * `coefficient`: least squares of the loading on all the side's features together, both
      standardised, with a missing value at the feature's mean. With one feature it is the
      signed alignment. `coefficient_lo` and `coefficient_hi` are the 2.5th and 97.5th
      percentiles of the same fit over `structure.bootstrap_loadings`.
    * `confirmatory`: True for the features named in `confirmatory`, on component 1 only.
      The outline pre-specifies one test per such feature, against the first component. Its
      rows on later components are exploratory.

    The nulls are `variance.split_nulls(array.values, n_splits, seed)`. Pass
    `cfg.analysis.seed`, as Stages 4 and 5a do.

    * **The three coefficient fields are null when the fit cannot be made**: fewer than
      `features + 2` units, or features that are exact combinations of each other on these
      units. Learner options that only ever change together cannot be told apart, and a
      least-squares routine would still return numbers for them.
    * **The interval is not a confidence interval for the coefficient.** A bootstrap draw
      holds the array's own noise and the noise of the resampling, so its loadings sit
      further from the true axis and its coefficients nearer zero than the full-data ones,
      which are themselves attenuated near the bar. In a 20 by 200 array with 12 seeds and
      planted coefficients of 0.6 and -0.4, the interval held its own coefficient in 62% of
      cases at `3 d*` and the planted one in 4%. At `6 d*` it held them in 99% and 38%. The
      fault is its place, not its width: turned about the coefficient, `[2c - hi, 2c - lo]`,
      it held the planted value in 89% and 92%. The columns are the plain percentiles, as the
      schema says. Turn the interval before quoting it as a range for the effect.
    * **A constant feature is a `ValueError`.** :func:`name` drops such columns first.
    * **`rank` is taken on trust.** Asked for one component of pure noise, this returns rows
      for it.
    """
    if side not in SIDES:
        raise ValueError(f"unknown side {side!r}; the sides are {SIDES}")
    if rank == 0:
        return schemas.empty_frame("naming")
    labels = array.words if side == "word" else array.configs
    aligned = _aligned(features, labels, side)
    fit = _fit(array, rank, n_splits, n_bootstrap, seed)
    return _rows(fit, aligned, side, confirmatory, _labels(groups, labels), n_shuffles, seed)


def _labels(groups: Mapping[str, Hashable] | None, units: Sequence[str]) -> list[Hashable] | None:
    """Each unit's group, in the array's order. A unit with no entry is a group of its own:
    the tuple cannot collide with a family name, which is a string."""
    if groups is None:
        return None
    return [groups[unit] if unit in groups else ("alone", unit) for unit in units]


def name(
    arrays: Mapping[str, AcquisitionArray],
    word_features: pd.DataFrame,
    learner_features: pd.DataFrame,
    ranks: Mapping[str, int],
    *,
    n_splits: int,
    n_bootstrap: int,
    seed: int,
    word_families: Mapping[str, Hashable] | None = None,
    n_shuffles: int = 2000,
) -> pd.DataFrame:
    """Stage 5b on every look that retained a component: the `naming` table.

    `arrays` maps a scale to its array and `ranks` maps the same scales to the retained rank
    of Stage 5a. `word_features` is indexed by word, with the columns of
    `lexlearn.words.FEATURES`. `learner_features` is `design.learner_features(cfg)`, indexed
    by configuration name.

    A scale with rank zero gets no rows, and the result is an empty frame with the right
    columns when no scale retained anything. For every other scale the word side comes first,
    then the learner side, each as :func:`name_side` lays it out. On the word side
    :data:`CONFIRMATORY` is marked on component 1, so each such scale holds exactly one
    confirmatory row. No learner option is pre-specified.

    * **A feature that is constant on the array's units is skipped.** It has no direction,
      and so no rows. A feature with one value for every core word is not a failed test: it
      was never a test.
    * **The pre-specified feature is never skipped.** `LexlearnError` when it is absent or
      constant on the core words. A naming table with no confirmatory row would look
      complete.
    * **Both sides of a scale share one set of nulls and one set of bootstrap draws**, so a
      word row and a learner row of the same component describe the same resampled axes.
    * **Words are shuffled by family, configurations one by one.** `word_families` maps a
      word to its family, the `family` column of the `words` table, and feeds
      :func:`shuffle_test` on the word side. Left out, every word is its own family, which
      understates chance wherever related words share a feature. The learner side has no
      families.
    """
    import pandas as pd

    frames: list[pd.DataFrame] = []
    for scale, array in arrays.items():
        if scale != array.scale:
            raise ValueError(f"the array under {scale!r} is on the {array.scale!r} scale")
        rank = ranks[scale]
        if rank < 1:
            continue
        on_words = _varying(_aligned(word_features, array.words, "word"))
        on_learners = _varying(_aligned(learner_features, array.configs, "learner"))
        untested = [feature for feature in CONFIRMATORY if feature not in on_words.columns]
        if untested:
            raise LexlearnError(
                f"the pre-specified feature {untested} is missing from the word features or "
                "is the same for every core word, so the confirmatory test of Stage 5b "
                "cannot be run. Check that column of the words table"
            )
        fit = _fit(array, rank, n_splits, n_bootstrap, seed)
        families = _labels(word_families, array.words)
        frames.append(_rows(fit, on_words, "word", CONFIRMATORY, families, n_shuffles, seed))
        frames.append(_rows(fit, on_learners, "learner", (), None, n_shuffles, seed))
    filled = [frame for frame in frames if len(frame)]
    if not filled:
        return schemas.empty_frame("naming")
    return schemas.validate(pd.concat(filled, ignore_index=True), "naming")
