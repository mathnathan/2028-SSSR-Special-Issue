"""The `simulations` step: the analysis run on data whose interaction is known (Supplement S5)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import pandas as pd

from study import dimensions, files, interaction, interpretation
from study.files import CHARACTERISTICS, MEASURES
from study.interpretation import CONFIRMATORY, centered_unit
from study.settings import Settings

_SEED = 7


@dataclass(frozen=True)
class Kind:
    """One kind of simulated data. `correlation` is that of OPC with the first dimension, and
    None leaves the dimensions as they were in the trained learners."""

    name: str
    n_dimensions: int
    correlation: float | None
    data_sets: int


def kinds(settings: Settings) -> list[Kind]:
    """The place of a kind in this list is part of its random seed."""
    n = settings.simulations
    return [
        Kind("no_interaction", 0, None, n.no_interaction),
        Kind("three_dimensions", 3, None, n.three_dimensions),
        Kind("six_dimensions", 6, None, n.six_dimensions),
        *(Kind(f"correlation_{r}", 3, r, n.each_correlation) for r in (0.0, 0.1, 0.2)),
    ]


@dataclass(frozen=True)
class Trained:
    """What the simulated data take from the trained learners."""

    settings: Settings
    main_effects: np.ndarray
    remainders: np.ndarray
    weights: np.ndarray
    sizes: np.ndarray
    scores: np.ndarray
    words: pd.DataFrame


def _prepare(settings: Settings) -> Trained:
    from study.acquisition import load_points

    points = load_points(settings)
    cell_means = points.mean(axis=2)
    effects = interaction.remove_means(cell_means)
    chance = interaction.chance_tables(points, settings)
    weights, sizes, scores = dimensions.decompose(effects.h)
    signs = np.sign(scores[np.abs(scores).argmax(axis=0), np.arange(scores.shape[1])])
    return Trained(
        settings=settings,
        main_effects=cell_means.mean() + effects.learner[:, None] + effects.word[None, :],
        remainders=points - cell_means[:, :, None],
        weights=weights * signs,
        sizes=dimensions.without_chance(sizes, chance),
        scores=scores * signs,
        words=files.core_table(settings),
    )


def new_remainders(remainders: np.ndarray, n_new: int, rng: np.random.Generator) -> np.ndarray:
    """New sets of remainders, each a random combination of the training runs'.

    The combinations are orthogonal to each other and to the mean over runs, which keeps the
    variance of a cell mean and the dependence among words as they were.
    """
    n_learners, n_words, n_runs = remainders.shape
    out = np.empty((n_learners, n_words, n_new))
    for learner in range(n_learners):
        mix = rng.standard_normal((n_runs, n_new))
        mix -= mix.mean(axis=0, keepdims=True)
        out[learner] = remainders[learner] @ np.linalg.qr(mix)[0]
    return out * np.sqrt(n_new / n_runs)


def _rebuilt_scores(trained: Trained, n: int, correlation: float) -> np.ndarray:
    """The first dimension's word scores, given this correlation with OPC and none with the
    other characteristics or the other dimensions."""
    opc = trained.words[CONFIRMATORY].to_numpy(dtype=np.float64)
    others = [trained.words[name].to_numpy(dtype=np.float64) for name in CHARACTERISTICS]
    others += [trained.scores[:, k] for k in range(1, n)]
    x = np.column_stack([centered_unit(column) for column in others])
    rest = trained.scores[:, 0] - trained.scores[:, 0].mean()
    rest = rest - x @ np.linalg.lstsq(x, rest, rcond=None)[0]
    rest /= np.linalg.norm(rest)
    return correlation * centered_unit(opc) + np.sqrt(1 - correlation**2) * rest


def built_in(kind: Kind, trained: Trained) -> np.ndarray:
    n = min(kind.n_dimensions, len(trained.sizes))
    scores = trained.scores[:, :n].copy()
    if kind.correlation is not None:
        scores[:, 0] = _rebuilt_scores(trained, n, kind.correlation)
    return (trained.weights[:, :n] * trained.sizes[:n]) @ scores.T


def _new_runs(settings: Settings) -> int:
    runs = settings.runs
    return (runs.per_learner - 1) // runs.groups * runs.groups


def _analyze(values: np.ndarray, truth: np.ndarray, kind: Kind, trained: Trained) -> dict:
    """What the analysis finds in one simulated data set. `truth` holds the word scores built in."""
    settings = trained.settings
    effects = interaction.remove_means(values.mean(axis=2))
    chance = interaction.chance_tables(values, settings)
    _, sizes, scores = dimensions.decompose(effects.h)
    n = dimensions.number_larger_than_chance(sizes, dimensions.chance_sizes(chance))
    found = {"larger_than_chance": n}
    if kind.correlation is None:
        between = np.full(len(sizes), np.nan)
        between[:n] = dimensions.agreement_between_halves(values, n, settings)[1]
        found |= {f"agreement_between_halves_{k + 1}": x for k, x in enumerate(between)}
    if truth.shape[1]:
        kept = scores[:, : max(1, min(n, truth.shape[1]))]
        matched = np.abs(truth.T @ kept).max(axis=1)
        found |= {f"agreement_with_built_in_{k + 1}": x for k, x in enumerate(matched)}
    if n:
        tests = interpretation.correlate_with_words(
            effects, chance, scores[:, :1], trained.words, settings
        )
        opc = tests[tests["confirmatory"]].iloc[0]
        p = opc[["p_chance_tables", "p_families", "p_shared_variance"]]
        found |= {
            "r_with_opc": abs(opc["r"]),
            "partial_r_with_opc": abs(opc["partial_r"]),
            "passes_every_test": bool((p <= 0.05).all()),
        }
    return found


_trained: Trained | None = None


def _install(trained: Trained) -> None:
    global _trained
    _trained = trained


def _one_data_set(task: tuple[int, int]) -> list[dict]:
    place, index = task
    kind = kinds(_trained.settings)[place]
    rng = np.random.default_rng([_SEED, place, index])
    h = built_in(kind, _trained)
    truth = np.linalg.svd(h, full_matrices=False)[2][: kind.n_dimensions].T
    if kind.n_dimensions:
        opc = _trained.words[CONFIRMATORY].to_numpy(dtype=np.float64)
        r = abs(interpretation.correlation(truth[:, 0], opc))
    else:
        r = np.nan
    points = (_trained.main_effects + h)[:, :, None] + new_remainders(
        _trained.remainders, _new_runs(_trained.settings), rng
    )
    label = {"kind": kind.name, "data_set": index + 1}
    return [
        {**label, "measure": measure, "r_with_opc_built_in": r}
        | _analyze(interaction.on_measure(points, measure), truth, kind, _trained)
        for measure in MEASURES
    ]


def _summary(kind: Kind, rows: pd.DataFrame) -> dict[str, float]:
    n = len(rows)
    out = {
        "data_sets": n,
        "share_with_a_dimension_larger_than_chance": (rows["larger_than_chance"] > 0).mean(),
        "share_with_more_than_built_in": (rows["larger_than_chance"] > kind.n_dimensions).mean(),
    }
    for name in rows.filter(like="agreement_").dropna(axis=1, how="all"):
        # Without a value the dimension was not larger than chance in that data set.
        out[f"{name}_median"] = rows[name].median()
    if kind.n_dimensions and rows["larger_than_chance"].any():
        out["r_with_opc_built_in"] = rows["r_with_opc_built_in"].iloc[0]
        for name in ("r_with_opc", "partial_r_with_opc"):
            out[f"{name}_median"] = rows[name].median()
        out["r_with_opc_5th_percentile"] = rows["r_with_opc"].quantile(0.05)
        out["r_with_opc_95th_percentile"] = rows["r_with_opc"].quantile(0.95)
        out["share_passing_every_test"] = rows["passes_every_test"].eq(True).sum() / n
    return out


def run(settings: Settings, workers: int, only: Sequence[str] = ()) -> None:
    trained = _prepare(settings)
    records, summaries = [], []
    context = get_context("spawn")
    with ProcessPoolExecutor(
        workers, mp_context=context, initializer=_install, initargs=(trained,)
    ) as pool:
        for place, kind in enumerate(kinds(settings)):
            if only and kind.name not in only:
                continue
            started = time.monotonic()
            tasks = [(place, index) for index in range(kind.data_sets)]
            rows = pd.DataFrame([row for one in pool.map(_one_data_set, tasks) for row in one])
            records.append(rows)
            for measure, mine in rows.groupby("measure", sort=False):
                found = _summary(kind, mine)
                summaries += [(kind.name, measure, name, value) for name, value in found.items()]
            minutes = (time.monotonic() - started) / 60
            print(f"  {kind.name}: {kind.data_sets} data sets, {minutes:.1f} min", flush=True)
    files.write_statistics(settings, "simulated_data_sets", pd.concat(records))
    columns = ["kind", "measure", "statistic", "value"]
    files.write_statistics(settings, "simulations", pd.DataFrame(summaries, columns=columns))
