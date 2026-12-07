"""Recovery: Stages 5a and 5b run on arrays with a known answer, built from the study's own
noise.

`lexlearn.synthetic` makes arrays whose noise is drawn from a formula, and the tests hold the
analysis to them. This module asks the same question of the noise the study really has. It
strips the signal from the trained runs, lays a known interaction over what is left, runs
Stage 5a and Stage 5b exactly as the verbs do, and reports what came back beside what was
planted. Think of a recording studio: take the hiss of the real tape, remove the music, lay
down a tune you wrote, and ask the study's ear to name it.

* **The noise** (:func:`noise_runs`). A learner's `S` runs, each less its cell means, hold
  that learner's noise and no signal: the interaction is the same in every seed and cancels.
  They span `S - 1` directions over seeds. A random set of `n` unit directions at right
  angles to each other and to the all-ones direction turns them into `n` new runs. If the
  real runs are independent draws with one covariance over words, whatever its shape, the
  new runs are independent draws with that same covariance: run shifts, unequal word
  variances and words that move together all carry over. They are scaled so that a cell
  mean of the `n` new runs has the noise of a cell mean of the `S` real ones.
* **How many new runs.** The most that `S - 1` directions allow in stacks of equal size, as
  many stacks as the real array has: 44 from 48 seeds in four stacks. The stack split then
  runs on the test arrays as it does on the real one.
* **The plant** (:func:`planted_interaction`). Everything is planted on `log2`, the scale
  the outline's model is additive on: the real grand mean and main effects, a known
  interaction, and the noise. The other looks are taken from those values by
  `lexlearn.variance.to_scale`, as the study takes them.
* **The plants** (:data:`PLANTS`). Nothing, to count how often a component is found in
  noise alone. The real leading components at their debiased sizes, to see how many come
  back and how well. And the leading component rebuilt with a known alignment to the
  pre-specified feature, 0 among them, to see whether the confirmatory test passes by
  mistake or misses.
* **The same code, the same settings.** Each test array goes through
  `lexlearn.structure.analyse` and `lexlearn.naming.name` with the config's own number of
  splits, bootstrap draws and shuffles and its own seed.

What this cannot show. The mixing rounds the noise toward a bell curve, so noise with a
skew or with regimes is not carried in full. And every test array is built from the same
runs, so the arrays are not independent of each other: read the spreads as a little narrow.

Arrays are made from `numpy.random.default_rng([RECOVERY_SEED, plant, array])`, with `plant`
the plant's place in :data:`PLANTS`, so the same plants give the same arrays in any order
and on any number of workers.

numpy at import. pandas is imported inside the functions that need it. No torch.
"""

from __future__ import annotations

import math
import multiprocessing
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from lexlearn import LexlearnError, naming, structure
from lexlearn.synthetic import stack_labels
from lexlearn.variance import (
    AcquisitionArray,
    cell_means,
    double_centre,
    reliability,
    split_nulls,
    to_scale,
)
from lexlearn.words import CONFIRMATORY

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "PLANTS",
    "RECOVERY_SEED",
    "STATISTICS",
    "Plant",
    "array_record",
    "noise_runs",
    "planted_interaction",
    "prepare",
    "recover",
]

#: The first entry of every test array's random stream. A constant, not a config key: the
#: arrays are part of the check, and a check whose arrays a run can move can be rerun until
#: it pleases.
RECOVERY_SEED: Final[int] = 7

#: The bar every test in a test array is read at.
_BAR: Final[float] = 0.05


@dataclass(frozen=True)
class Plant:
    """One known answer: what is laid over the noise, and on how many test arrays.

    `components` is how many of the real leading components are planted, at their debiased
    sizes. `link` is the alignment given to the first of them with the pre-specified word
    feature: `None` leaves that component as the real one is.
    """

    name: str
    components: int
    link: float | None
    arrays: int


#: The plants, in the order that fixes each one's random stream.
#:
#: ================  ==================================================================
#: ``none``          no interaction: how often is a component found in noise alone
#: ``components_3``  the real components 1 to 3: what do the components after them look like
#: ``components_6``  the real components 1 to 6: how well does each come back
#: ``link_0``        component 1 with no link to the pre-specified feature: does the
#:                   confirmatory test pass by mistake
#: ``link_0.1``      the same with an alignment of 0.1: is a weak true link found
#: ``link_0.2``      the same with an alignment of 0.2
#: ================  ==================================================================
PLANTS: Final[tuple[Plant, ...]] = (
    Plant("none", 0, None, 200),
    Plant("components_3", 3, None, 100),
    Plant("components_6", 6, None, 100),
    Plant("link_0", 3, 0.0, 100),
    Plant("link_0.1", 3, 0.1, 100),
    Plant("link_0.2", 3, 0.2, 100),
)

#: Every statistic :func:`recover` can write to the `recovery` table. A rate is a share of
#: the plant's test arrays. A statistic of the whole array has `component` 0.
#:
#: ==========================  ==========================================================
#: ``arrays``                  how many test arrays the plant was run on
#: ``planted_rank``            how many components the planted interaction holds
#: ``retained_rate``           arrays in which the retention rule kept a component or more
#: ``over_retained_rate``      arrays in which it kept more than were planted
#: ``reliability_mean`` ...    mean, standard deviation, 5th and 95th percentile of reliability
#: ``noise_sum_squares_mean``  mean over arrays of the mean sum of squares of the seed-split nulls
#: ``link_planted``            the planted alignment of component 1 with the feature, on `log2`
#: ``link_tested``             arrays in which the look kept a component, so the test was run
#: ``link_median`` ...         5th percentile, median and 95th percentile of the alignment found
#: ``link_beyond_median``      median of that alignment once word difficulty is out of both
#: ``link_beyond_max``         the largest such value
#: ``link_null_rate``          arrays in which the alignment beat the seed-split nulls
#: ``link_shuffle_rate``       arrays in which it beat the shuffle of word families
#: ``link_sum_squares_rate``   arrays in which the projected sum of squares beat the nulls
#: ``link_all_rate``           arrays in which all three did
#: ``exploratory_rate``        arrays in which some other word feature passed the
#:                             best-of-all bar on component 1
#: ``exploratory_null_rate``   the same, with that feature's alignment also beating the nulls
#: ``singular_value_median``   per component: median singular value, with ``_p05`` and ``_p95``
#: ``stability_word_median``   per component: median split-half stability of its word loadings
#: ``recovery_median``         per planted component: median cosine of its planted word
#:                             loadings with the nearest component kept, with ``_p05``
#: ==========================  ==========================================================
#:
#: `stability_word_median` is written for the plants that leave component 1 as it is: the
#: link plants need only the test of the name and skip the bootstrap. The link statistics
#: are null on a look where no array kept a component.
STATISTICS: Final[tuple[str, ...]] = (
    "arrays",
    "planted_rank",
    "retained_rate",
    "over_retained_rate",
    "reliability_mean",
    "reliability_sd",
    "reliability_p05",
    "reliability_p95",
    "noise_sum_squares_mean",
    "link_planted",
    "link_tested",
    "link_p05",
    "link_median",
    "link_p95",
    "link_beyond_median",
    "link_beyond_max",
    "link_null_rate",
    "link_shuffle_rate",
    "link_sum_squares_rate",
    "link_all_rate",
    "exploratory_rate",
    "exploratory_null_rate",
    "singular_value_p05",
    "singular_value_median",
    "singular_value_p95",
    "stability_word_median",
    "recovery_p05",
    "recovery_median",
)


@dataclass(frozen=True)
class _Setup:
    """What every test array is built from, made once by :func:`prepare`."""

    real: AcquisitionArray
    base: np.ndarray
    u: np.ndarray
    v: np.ndarray
    sizes: np.ndarray
    beta: np.ndarray
    features: pd.DataFrame
    learner_features: pd.DataFrame
    families: Mapping[str, str]
    scales: tuple[str, ...]
    n_new: int
    n_stacks: int
    n_splits: int
    n_bootstrap: int
    n_shuffles: int
    seed: int


@dataclass(frozen=True)
class _Fit:
    """One look of one array: its decomposition, its nulls and its singular parts."""

    h: np.ndarray
    nulls: np.ndarray
    null_s: np.ndarray
    u: np.ndarray
    s: np.ndarray
    v: np.ndarray
    rank: int
    rho: float
    mu: float
    alpha: np.ndarray
    beta: np.ndarray


def _fit(array: AcquisitionArray, n_splits: int, seed: int) -> _Fit:
    """Stage 4 and the head of Stage 5a on one look, as `lexlearn.structure.analyse` does
    them: the same calls in the same order, so the same numbers."""
    parts = double_centre(cell_means(array.values))
    nulls = split_nulls(array.values, n_splits, seed)
    null_s = structure.null_spectra(nulls)
    u, s, v = structure.svd(parts.h)
    return _Fit(
        h=parts.h,
        nulls=nulls,
        null_s=null_s,
        u=u,
        s=s,
        v=v,
        rank=structure.retained_rank(s, null_s),
        rho=reliability(parts.h, nulls),
        mu=parts.mu,
        alpha=parts.alpha,
        beta=parts.beta,
    )


def _noise_sum_squares(nulls: np.ndarray) -> float:
    """The mean sum of squares of the null matrices: the noise sum of squares of `H-hat`."""
    return float(np.sum(np.square(nulls), axis=(1, 2)).mean())


def noise_runs(values: np.ndarray, n_new: int, rng: np.random.Generator) -> np.ndarray:
    """`n_new` runs of noise for each learner, made from the real runs. `(L, W, n_new)`.

    `values` is the real array `(L, W, S)` on `log2`. For each learner, every run less the
    cell means is that run's noise, and those `S` runs of noise sum to zero over seeds. A
    random `(S, n_new)` matrix with unit columns at right angles to each other and to the
    all-ones direction mixes them into `n_new` new runs.

    * **No signal comes through.** A cell's mean and everything shared by its seeds is
      removed before the mixing, and each mixing column sums to zero, so the result is the
      same whatever interaction the real array holds.
    * **The covariance over words comes through whole.** A mix of independent runs by unit
      weights at right angles gives independent runs with the covariance of the originals.
    * **Scaled by `sqrt(n_new / S)`**, so that a mean of the `n_new` new runs has the noise
      variance of a mean of the `S` real ones.

    Each learner is mixed on its own, with its own draw, as each is split on its own.

    `ValueError` unless `1 <= n_new <= S - 1`: the residuals of `S` runs hold no more
    than `S - 1` directions.
    """
    array = np.asarray(values, dtype=np.float64)
    n_learners, n_words, n_seeds = array.shape
    if not 1 <= n_new <= n_seeds - 1:
        raise ValueError(f"{n_seeds} seeds give 1 to {n_seeds - 1} new runs, not {n_new}")
    residual = array - array.mean(axis=2, keepdims=True)
    out = np.empty((n_learners, n_words, n_new))
    for learner in range(n_learners):
        mix = rng.standard_normal((n_seeds, n_new))
        mix -= mix.mean(axis=0, keepdims=True)
        q, _ = np.linalg.qr(mix)
        out[learner] = residual[learner] @ q
    return out * np.sqrt(n_new / n_seeds)


def _orthogonal_to(vector: np.ndarray, columns: Sequence[np.ndarray]) -> np.ndarray:
    """`vector` centred, with its least-squares fit on the centred columns out, unit length."""
    x = np.column_stack([naming.centred_unit(column) for column in columns])
    v = vector - vector.mean()
    v = v - x @ np.linalg.lstsq(x, v, rcond=None)[0]
    return v / np.linalg.norm(v)


def planted_interaction(plant: Plant, setup: _Setup) -> np.ndarray:
    """The interaction a plant lays over the noise, on `log2`. `(L, W)`.

    The real components come from the real array's own `H-hat`: learner loadings, word
    loadings, and the debiased size of each (`lexlearn.structure.debias`), which is the size
    with the lift that noise gives it taken off. A plant asks for the first
    `plant.components` of them, or for as many as the array has.

    With `plant.link` set, the first component's word loadings are rebuilt. Every tie they
    have with the word features and with the other planted components is taken out, and
    the pre-specified feature is put back in a known amount: `link` times the feature as a
    unit direction, plus `sqrt(1 - link ** 2)` times what was left. The alignment of the
    rebuilt loadings with the feature is then `link` exactly. With `link` 0 the component
    is real in size and in its learners, and has nothing to do with any feature.

    The other features still go with the rebuilt loadings as far as they go with the
    pre-specified one, and the other planted components keep their own ties to it. A
    feature with one value for every word has no direction and is left out.
    """
    count = min(plant.components, len(setup.sizes))
    u, v, sizes = setup.u, setup.v, setup.sizes
    if count == 0:
        return np.zeros_like(setup.base)
    if plant.link is None:
        return sum(sizes[k] * np.outer(u[:, k], v[:, k]) for k in range(count))
    feature = setup.features[CONFIRMATORY].to_numpy()
    others = [setup.features[name].to_numpy() for name in setup.features.columns]
    others = [column for column in others if np.ptp(column[np.isfinite(column)]) > 0]
    others += [v[:, k] for k in range(1, count)]
    remainder = _orthogonal_to(v[:, 0], others)
    link = float(plant.link)
    rebuilt = link * naming.centred_unit(feature) + np.sqrt(1 - link * link) * remainder
    return sizes[0] * np.outer(u[:, 0], rebuilt) + sum(
        sizes[k] * np.outer(u[:, k], v[:, k]) for k in range(1, count)
    )


def _truth(h: np.ndarray, setup: _Setup) -> tuple[int, np.ndarray, float]:
    """The planted interaction's own components: `(rank, word loadings (W, rank), link)`.

    `link` is the alignment of its first component with the pre-specified feature, NaN when
    nothing was planted.
    """
    _, sizes, vt = np.linalg.svd(h, full_matrices=False)
    rank = int((sizes > 1e-9 * max(sizes[0], 1e-300)).sum()) if sizes[0] > 0 else 0
    link = float("nan")
    if rank:
        link = float(naming.alignment(vt[0], setup.features[CONFIRMATORY].to_numpy()))
    return rank, vt[:rank].T, link


def _matched(planted: np.ndarray, found: np.ndarray) -> list[float]:
    """For each planted word axis, its largest absolute cosine with any axis found."""
    return np.abs(planted.T @ found).max(axis=1).tolist()


def prepare(
    real: AcquisitionArray,
    features: pd.DataFrame,
    learner_features: pd.DataFrame,
    families: Mapping[str, str],
    scales: Sequence[str],
    n_splits: int,
    n_bootstrap: int,
    n_shuffles: int,
    seed: int,
) -> _Setup:
    """Read off the real array what every test array is built from.

    `real` is the array on `log2`. `features` holds the word features, one row per core
    word, and `learner_features` the options the design varies, one row per configuration.
    `families` maps each word to its family for the shuffle test. The rest are the
    settings of Stages 5a and 5b, and each test array is analysed under them.

    The real array gives its grand mean and main effects, the loadings of its components
    and their debiased sizes. A component whose debiased size is 0 is not above the noise
    and plants nothing.

    `LexlearnError` when `real` is not on `log2`, or when its seeds are too few to make
    two new runs a stack.
    """
    if real.scale != "log2":
        raise LexlearnError(f"plants are made on log2, and the array given is on {real.scale}")
    n_learners, n_words, n_seeds = real.values.shape
    n_stacks = len(np.unique(real.stacks[0]))
    n_new = (n_seeds - 1) // n_stacks * n_stacks
    if n_new < 2 * n_stacks:
        raise LexlearnError(
            f"{n_seeds} seeds in {n_stacks} stacks leave {n_new} new runs: too few for two "
            "to a stack, and a stack of one cannot be split"
        )
    fit = _fit(real, n_splits, seed)
    noise_sd = math.sqrt(_noise_sum_squares(fit.nulls) / ((n_learners - 1) * (n_words - 1)))
    words = list(real.words)
    return _Setup(
        real=real,
        base=fit.mu + fit.alpha[:, None] + fit.beta[None, :],
        u=fit.u,
        v=fit.v,
        sizes=structure.debias(fit.s, noise_sd, n_learners, n_words),
        beta=fit.beta,
        features=features.loc[words].astype("float64"),
        learner_features=learner_features,
        families={word: str(families[word]) for word in words},
        scales=tuple(scales),
        n_new=n_new,
        n_stacks=n_stacks,
        n_splits=n_splits,
        n_bootstrap=n_bootstrap,
        n_shuffles=n_shuffles,
        seed=seed,
    )


def _arrays(log2_values: np.ndarray, setup: _Setup) -> dict[str, AcquisitionArray]:
    """One test array on every look, in stacks laid out as the design lays them."""
    stacks = stack_labels(len(setup.real.configs), setup.n_new, setup.n_stacks)
    return {
        scale: AcquisitionArray(
            values=to_scale(log2_values, scale),
            configs=setup.real.configs,
            words=setup.real.words,
            scale=scale,
            stacks=stacks,
        )
        for scale in setup.scales
    }


def array_record(plant_index: int, index: int, setup: _Setup) -> dict[str, Any]:
    """One test array of one plant, analysed: what Stages 5a and 5b found on every look.

    The array is the real grand mean and main effects, the plant's interaction and
    :func:`noise_runs` drawn from `default_rng([RECOVERY_SEED, plant_index, index])`.

    A plant that leaves component 1 as it is goes through `lexlearn.structure.analyse`
    whole, so its record holds each component's split-half stability. A link plant needs
    only the retained ranks and the test of the name, and skips the bootstrap behind the
    stabilities. Stage 5b runs whenever a look kept a component, as the `name` verb does.

    Returns the plant's name, the planted rank and link, and per look: the retained rank,
    the reliability, the noise sum of squares, every singular value, the cosine of each planted
    word axis with the nearest axis kept, the stabilities where they were made, and the
    rows of the naming table for component 1 on the word side.
    """
    plant = PLANTS[plant_index]
    rng = np.random.default_rng([RECOVERY_SEED, plant_index, index])
    h = planted_interaction(plant, setup)
    planted_rank, planted_v, link = _truth(h, setup)
    values = setup.base[:, :, None] + h[:, :, None]
    values = values + noise_runs(setup.real.values, setup.n_new, rng)
    arrays = _arrays(values, setup)
    record: dict[str, Any] = {
        "plant": plant.name,
        "index": index,
        "planted_rank": planted_rank,
        "link_planted": link,
        "looks": {},
    }
    stability: dict[str, list[float]] = {}
    if plant.link is None:
        spectrum, _, _, _ = structure.analyse(arrays, setup.n_splits, setup.n_bootstrap, setup.seed)
        for scale in arrays:
            rows = spectrum[spectrum["scale"] == scale].sort_values("component")
            stability[scale] = rows["stability_word"].astype(float).tolist()
    ranks: dict[str, int] = {}
    for scale, array in arrays.items():
        fit = _fit(array, setup.n_splits, setup.seed)
        ranks[scale] = fit.rank
        kept = fit.v[:, : max(1, min(fit.rank, planted_rank))]
        record["looks"][scale] = {
            "rank": fit.rank,
            "reliability": fit.rho,
            "noise_sum_squares": _noise_sum_squares(fit.nulls),
            "singular_values": fit.s.tolist(),
            "recovery": _matched(planted_v, kept) if planted_rank else [],
            "stability_word": stability.get(scale),
            "naming": [],
        }
    if any(ranks.values()):
        frame = naming.name(
            arrays,
            setup.features,
            setup.learner_features,
            ranks,
            n_splits=setup.n_splits,
            n_bootstrap=setup.n_bootstrap,
            seed=setup.seed,
            word_families=setup.families,
            n_shuffles=setup.n_shuffles,
        )
        first = frame[(frame["side"] == "word") & (frame["component"] == 1)]
        keep = [
            "feature",
            "confirmatory",
            "alignment",
            "alignment_p",
            "shuffle_p",
            "best_of_all_p",
            "alignment_beyond_main",
            "projected_sum_squares_p",
        ]
        for scale in arrays:
            rows = first[first["scale"] == scale]
            record["looks"][scale]["naming"] = rows[keep].to_dict("records")
    return record


def _quantile(values: Sequence[float], percent: float) -> float:
    """A percentile over the values that are numbers, NaN when there is none."""
    kept = np.asarray(values, dtype=np.float64)
    kept = kept[np.isfinite(kept)]
    return float(np.percentile(kept, percent)) if len(kept) else float("nan")


def _passes(row: Mapping[str, Any], *columns: str) -> bool:
    """Whether every named p-value of a naming row is at or under the bar."""
    return all(row[column] is not None and row[column] <= _BAR for column in columns)


def _look_rows(records: Sequence[Mapping[str, Any]], scale: str) -> list[tuple[int, str, float]]:
    """The `recovery` rows of one plant on one look: `(component, statistic, value)`."""
    looks = [record["looks"][scale] for record in records]
    n = len(looks)
    planted_rank = int(records[0]["planted_rank"])
    ranks = np.array([look["rank"] for look in looks])
    rho = np.array([look["reliability"] for look in looks])
    tested = [
        next(row for row in look["naming"] if row["confirmatory"])
        for look in looks
        if look["naming"]
    ]
    other = [
        [row for row in look["naming"] if not row["confirmatory"] and _passes(row, "best_of_all_p")]
        for look in looks
    ]
    alignment = [row["alignment"] for row in tested]
    beyond = [row["alignment_beyond_main"] for row in tested]
    rows: list[tuple[int, str, float]] = [
        (0, "arrays", float(n)),
        (0, "planted_rank", float(planted_rank)),
        (0, "retained_rate", float(np.mean(ranks > 0))),
        (0, "over_retained_rate", float(np.mean(ranks > planted_rank))),
        (0, "reliability_mean", float(rho.mean())),
        (0, "reliability_sd", float(rho.std(ddof=1)) if n > 1 else float("nan")),
        (0, "reliability_p05", _quantile(rho, 5)),
        (0, "reliability_p95", _quantile(rho, 95)),
        (
            0,
            "noise_sum_squares_mean",
            float(np.mean([look["noise_sum_squares"] for look in looks])),
        ),
        (0, "link_planted", float(records[0]["link_planted"])),
        (0, "link_tested", float(len(tested))),
        (0, "link_p05", _quantile(alignment, 5)),
        (0, "link_median", _quantile(alignment, 50)),
        (0, "link_p95", _quantile(alignment, 95)),
        (0, "link_beyond_median", _quantile(beyond, 50)),
        (0, "link_beyond_max", _quantile(beyond, 100)),
        (0, "link_null_rate", sum(_passes(row, "alignment_p") for row in tested) / n),
        (0, "link_shuffle_rate", sum(_passes(row, "shuffle_p") for row in tested) / n),
        (
            0,
            "link_sum_squares_rate",
            sum(_passes(row, "projected_sum_squares_p") for row in tested) / n,
        ),
        (
            0,
            "link_all_rate",
            sum(
                _passes(row, "alignment_p", "shuffle_p", "projected_sum_squares_p")
                for row in tested
            )
            / n,
        ),
        (0, "exploratory_rate", sum(bool(found) for found in other) / n),
        (
            0,
            "exploratory_null_rate",
            sum(any(_passes(row, "alignment_p") for row in found) for found in other) / n,
        ),
    ]
    sizes = np.array([look["singular_values"] for look in looks])
    for k in range(sizes.shape[1]):
        rows += [
            (k + 1, "singular_value_p05", _quantile(sizes[:, k], 5)),
            (k + 1, "singular_value_median", _quantile(sizes[:, k], 50)),
            (k + 1, "singular_value_p95", _quantile(sizes[:, k], 95)),
        ]
        if looks[0]["stability_word"] is not None:
            stable = [look["stability_word"][k] for look in looks]
            rows.append((k + 1, "stability_word_median", _quantile(stable, 50)))
        if k < planted_rank:
            found = [look["recovery"][k] for look in looks]
            rows += [
                (k + 1, "recovery_p05", _quantile(found, 5)),
                (k + 1, "recovery_median", _quantile(found, 50)),
            ]
    return rows


_INSTALLED: _Setup | None = None


def _install(setup: _Setup) -> None:
    """Hand a worker process the setup, once, when it starts."""
    global _INSTALLED  # noqa: PLW0603 - one setup per worker process, set once at its start
    _INSTALLED = setup


def _task(task: tuple[int, int]) -> dict[str, Any]:
    """One test array in a worker process."""
    if _INSTALLED is None:  # pragma: no cover - a worker always starts through `_install`
        raise RuntimeError("a recovery worker started without its setup")
    return array_record(task[0], task[1], _INSTALLED)


def recover(
    setup: _Setup,
    plants: Sequence[Plant] = PLANTS,
    workers: int = 1,
    arrays: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The `recovery` table: every plant on its test arrays, and what came back.

    `setup` is :func:`prepare` of the real array. `plants` must be entries of
    :data:`PLANTS`, since a plant's place there fixes its random stream. Each plant runs on
    `plant.arrays` test arrays, and the rows say what Stages 5a and 5b found over them:
    one row per plant, look, component and statistic of :data:`STATISTICS`, with
    `component` 0 for a statistic of the whole array.

    `arrays`, when given, runs every plant on that many test arrays and not on its own
    count: the first ones of the same streams. It is for a quick look and for the tests.
    The table's `arrays` rows say how many were run.

    `workers` test arrays are analysed at a time, each in its own process. The number
    changes no value: an array's noise comes from its own stream. Give each process one
    maths thread (`OMP_NUM_THREADS=1`), or the processes contend for the same cores.

    `progress`, when given, is called with one line as each plant finishes.

    Returns the table and notes for its sidecar: the new runs and stacks of a test array,
    the debiased sizes that were planted, and the seconds each plant took.
    """
    import pandas as pd

    notes: dict[str, Any] = {
        "new_runs": setup.n_new,
        "stacks": setup.n_stacks,
        "planted_sizes": [float(size) for size in setup.sizes],
        "workers": workers,
        "seconds": {},
    }
    rows: list[tuple[str, str, int, str, float]] = []
    pool = None
    if workers > 1:
        # Started afresh, never forked: a fork of a process whose maths library has
        # threads running can hang.
        pool = ProcessPoolExecutor(
            workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_install,
            initargs=(setup,),
        )
    try:
        for plant in plants:
            if plant not in PLANTS:
                raise ValueError(f"{plant.name!r} is not one of the plants in PLANTS")
            started = time.perf_counter()
            place = PLANTS.index(plant)
            count = plant.arrays if arrays is None else arrays
            tasks = [(place, index) for index in range(count)]
            if pool is None:
                records = [array_record(place, index, setup) for _, index in tasks]
            else:
                records = list(pool.map(_task, tasks, chunksize=1))
            for scale in setup.scales:
                rows += [
                    (plant.name, scale, component, statistic, value)
                    for component, statistic, value in _look_rows(records, scale)
                ]
            notes["seconds"][plant.name] = round(time.perf_counter() - started, 1)
            if progress is not None:
                progress(f"{plant.name}: {count} arrays in {notes['seconds'][plant.name]} s")
    finally:
        if pool is not None:
            pool.shutdown()
    frame = pd.DataFrame(
        {
            "plant": pd.array([row[0] for row in rows], dtype="string"),
            "scale": pd.array([row[1] for row in rows], dtype="string"),
            "component": pd.array([row[2] for row in rows], dtype="int32"),
            "statistic": pd.array([row[3] for row in rows], dtype="string"),
            "value": pd.array([row[4] for row in rows], dtype="float64"),
        }
    )
    return frame, notes
