"""The `interaction` step: how much of the learner-by-word interaction is systematic.

Arrays named `values` are `(learners, words, runs)`. The equations are those of Supplement S4.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from study import files
from study.settings import Settings


def on_measure(points: np.ndarray, measure: str) -> np.ndarray:
    """Acquisition points as they are, or as each word's place in its own run's order."""
    if measure == "acquisition_point":
        return points
    return stats.rankdata(points, axis=1, method="average") / points.shape[1]


@dataclass(frozen=True)
class Effects:
    """The effects of a two-way table: learners in rows, words in columns."""

    learner: np.ndarray
    word: np.ndarray
    h: np.ndarray


# Below this share of a table's mean square an effect is rounding error. On the relative
# acquisition point the learner effect is zero by construction and arithmetic leaves a trace.
_ROUNDING = 1e-24


def remove_means(table: np.ndarray) -> Effects:
    """Equation S2."""
    mean, row, column = table.mean(), table.mean(axis=1), table.mean(axis=0)
    learner, word = row - mean, column - mean
    floor = _ROUNDING * float(np.vdot(table, table)) / table.size
    if float(learner @ learner) / learner.size <= floor:
        learner = np.zeros_like(learner)
    return Effects(learner, word, table - row[:, None] - column[None, :] + mean)


def sum_squares(table: np.ndarray) -> float:
    return float(np.sum(np.square(table)))


def sum_squares_of(tables: np.ndarray) -> np.ndarray:
    return np.sum(np.square(tables), axis=(1, 2))


def halves(n_learners: int, n_runs: int) -> np.ndarray:
    """1 for the first half of each learner's runs and -1 for the second, to be shuffled."""
    half = n_runs // 2
    signs = np.zeros((n_learners, n_runs))
    signs[:, :half], signs[:, half : 2 * half] = 1.0, -1.0
    return signs


def half_difference(values: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Equation S3."""
    return (values @ signs[:, :, None])[:, :, 0] / (2 * (values.shape[2] // 2))


def split_differences(values: np.ndarray, settings: Settings) -> np.ndarray:
    """Half the difference between random halves of each learner's runs, one table a split.

    Every step starts from the same seed and so works with the same splits.
    """
    rng = np.random.default_rng(settings.analysis.seed)
    signs = halves(values.shape[0], values.shape[2])
    return np.stack(
        [
            half_difference(values, rng.permuted(signs, axis=1))
            for _ in range(settings.analysis.random_splits)
        ]
    )


def chance_tables(values: np.ndarray, settings: Settings) -> np.ndarray:
    """The interaction effects that chance alone produces, one table a split."""
    tables = split_differences(values, settings)
    for i, difference in enumerate(tables):
        tables[i] = remove_means(difference).h
    return tables


def share_at_least(chance: np.ndarray, observed: np.ndarray | float) -> np.ndarray:
    """The proportion of chance values as large as the observed one, which counts among them."""
    reached = chance >= observed - 1e-12 * np.abs(observed)
    return (1.0 + reached.sum(axis=0)) / (1.0 + len(chance))


def mean_squares(values: np.ndarray) -> dict[str, float]:
    """The analysis of variance of Supplement S4.6."""
    n_learners, n_words, n_runs = values.shape
    cell, run, learner = values.mean(axis=2), values.mean(axis=1), values.mean(axis=(1, 2))
    within = values - cell[:, :, None]
    run_effect = run - learner[:, None]
    df_interaction = (n_learners - 1) * (n_words - 1)
    df_residual = n_learners * (n_words - 1) * (n_runs - 1)
    ms_interaction = n_runs * sum_squares(remove_means(cell).h) / df_interaction
    ms_residual = sum_squares(within - run_effect[:, None, :]) / df_residual
    f = ms_interaction / ms_residual
    return {
        "ms_interaction": ms_interaction,
        "ms_residual": ms_residual,
        "ms_run": n_words * sum_squares(run_effect) / (n_learners * (n_runs - 1)),
        "f": f,
        "df_interaction": df_interaction,
        "df_residual": df_residual,
        "f_p": float(stats.f.sf(f, df_interaction, df_residual)),
    }


def variance_shares(cell_means: np.ndarray) -> dict[str, float]:
    effects = remove_means(cell_means)
    n_learners, n_words = cell_means.shape
    parts = {
        "share_learner": n_words * float(effects.learner @ effects.learner),
        "share_word": n_learners * float(effects.word @ effects.word),
        "share_interaction": sum_squares(effects.h),
    }
    total = sum(parts.values())
    return {name: value / total for name, value in parts.items()}


def size_and_single_run(h: np.ndarray, chance: float, n_runs: int) -> dict[str, float]:
    """The typical systematic effect, and the reliability that one run a learner would give."""
    systematic = sum_squares(h) - chance
    return {
        "interaction_effect_rms": math.sqrt(max(systematic, 0.0) / h.size),
        "reliability_one_run": systematic / (systematic + n_runs * chance),
    }


def _groups_apart(settings: Settings, n_learners: int) -> np.ndarray:
    """The split that keeps whole the runs that were trained together."""
    return halves(n_learners, settings.runs.per_learner)


def _row_sum_squares(differences: np.ndarray) -> np.ndarray:
    centered = differences - differences.mean(axis=-1, keepdims=True)
    return np.sum(np.square(centered), axis=-1)


def compare_groups(values: np.ndarray, settings: Settings) -> list[dict]:
    """Whether runs trained together are more alike than runs trained apart (Table S6)."""
    split = split_differences(values, settings)
    observed = half_difference(values, _groups_apart(settings, len(values)))
    own, own_chance = _row_sum_squares(observed), _row_sum_squares(split)
    rows = [
        {"learner": name, "ratio": ratio, "p": p}
        for name, ratio, p in zip(
            settings.learner_names,
            own / own_chance.mean(axis=0),
            share_at_least(own_chance, own),
            strict=True,
        )
    ]
    together = sum_squares(remove_means(observed).h)
    chance = np.array([sum_squares(remove_means(one).h) for one in split])
    p = float(share_at_least(chance, together))
    return [*rows, {"learner": "all", "ratio": together / float(chance.mean()), "p": p}]


def run(settings: Settings) -> None:
    from study.acquisition import load_measures

    core = files.words_of(files.word_list(settings), "core")
    names = settings.learner_names
    statistics, groups = [], []
    for measure, values in load_measures(settings).items():
        n_learners, n_words, n_runs = values.shape
        cell = values.mean(axis=2)
        effects = remove_means(cell)
        chance = sum_squares_of(chance_tables(values, settings))
        squares = mean_squares(values)
        found = {
            "grand_mean": float(cell.mean()),
            **variance_shares(cell),
            "sum_squares_interaction": sum_squares(effects.h),
            "sum_squares_chance_mean": float(chance.mean()),
            "sum_squares_chance_95th_percentile": float(np.percentile(chance, 95.0)),
            "reliability": 1.0 - float(chance.mean()) / sum_squares(effects.h),
            **squares,
            "sd_one_run_one_word": math.sqrt(squares["ms_residual"]),
            **size_and_single_run(effects.h, float(chance.mean()), n_runs),
        }
        half = values[:, :, : n_runs // 2]
        of_half = sum_squares(remove_means(half.mean(axis=2)).h)
        chance_half = sum_squares_of(chance_tables(half, settings)).mean()
        found["reliability_first_half_of_the_runs"] = 1.0 - float(chance_half) / of_half
        statistics += [(measure, name, value) for name, value in found.items()]
        groups += [{"measure": measure, **row} for row in compare_groups(values, settings)]
        for what, table in (("cell_means", cell), ("interaction_effects", effects.h)):
            wide = pd.DataFrame(table.T, index=pd.Index(core, name="word"), columns=names)
            files.write_statistics(settings, f"{what}_{measure}", wide, index=True)
    frame = pd.DataFrame(statistics, columns=["measure", "statistic", "value"])
    files.write_statistics(settings, "interaction", frame)
    files.write_statistics(settings, "groups_of_runs", pd.DataFrame(groups))


def load_table(settings: Settings, what: str, measure: str) -> np.ndarray:
    """`cell_means` or `interaction_effects`, as `(learners, words)`."""
    frame = files.read_statistics(settings, f"{what}_{measure}").set_index("word")
    return frame[settings.learner_names].to_numpy(dtype=np.float64).T


def load_statistics(settings: Settings, name: str) -> dict[str, dict[str, float]]:
    """A table of `measure, statistic, value` as `{measure: {statistic: value}}`."""
    frame = files.read_statistics(settings, name)
    return {
        measure: dict(zip(rows["statistic"], rows["value"], strict=True))
        for measure, rows in frame.groupby("measure", sort=False)
    }
