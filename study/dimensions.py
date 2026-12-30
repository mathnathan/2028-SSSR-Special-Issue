"""The `dimensions` step: the dimensions along which learners differ in which words are hard."""

from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from study import files, interaction
from study.settings import Settings

KEPT = 3


def decompose(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Learner weights, sizes, and word scores (Equation S5), one column a dimension.

    A table without row and column means has at most one dimension fewer than it has learners.
    """
    u, sizes, vt = np.linalg.svd(h, full_matrices=False)
    n = min(h.shape) - 1
    return u[:, :n], sizes[:n], vt[:n].T


def chance_sizes(chance: np.ndarray) -> np.ndarray:
    return np.linalg.svd(chance, compute_uv=False)[:, : min(chance.shape[1:]) - 1]


def number_larger_than_chance(sizes: np.ndarray, chance: np.ndarray) -> int:
    """How many dimensions, counted from the largest, exceed the 95th percentile (S6)."""
    larger = sizes > np.percentile(chance, 95.0, axis=0)
    return len(sizes) if larger.all() else int(np.argmin(larger))


def without_chance(sizes: np.ndarray, chance: np.ndarray) -> np.ndarray:
    """The sizes that, with this much chance variation added, are expected to give `sizes`.

    `chance` holds the chance tables. The correction is that of Gavish and Donoho (2017).
    """
    rows, columns = chance.shape[1] - 1, chance.shape[2] - 1
    sd = math.sqrt(float(interaction.sum_squares_of(chance).mean()) / (rows * columns))
    short, long = sorted((rows, columns))
    b, unit = short / long, sd * math.sqrt(long)
    y = sizes / unit
    c = y**2 - b - 1.0
    root = np.sqrt(np.maximum(c**2 - 4.0 * b, 0.0))
    return unit * np.sqrt(np.where(y > 1.0 + math.sqrt(b), (c + root) / 2.0, 0.0))


def agreement_between_halves(
    values: np.ndarray, n: int, settings: Settings
) -> tuple[np.ndarray, np.ndarray]:
    """Congruence of the first `n` dimensions found in two random halves of the runs.

    Returns the medians over random splits for the learner weights and for the word scores.
    """
    n_learners, _, n_runs = values.shape
    rng = np.random.default_rng(settings.analysis.seed)
    signs = interaction.halves(n_learners, n_runs)
    found = np.empty((2, settings.analysis.random_splits, n))
    for split in range(settings.analysis.random_splits if n else 0):
        shuffled = rng.permuted(signs, axis=1)
        (u1, _, v1), (u2, _, v2) = (
            decompose(
                interaction.remove_means(np.einsum("lws,ls->lw", values, chosen / (n_runs // 2))).h
            )
            for chosen in (shuffled > 0, shuffled < 0)
        )
        _, order = linear_sum_assignment(-np.abs(v1[:, :n].T @ v2[:, :n]))
        found[0, split] = np.abs(np.sum(u1[:, :n] * u2[:, order], axis=0))
        found[1, split] = np.abs(np.sum(v1[:, :n] * v2[:, order], axis=0))
    weights, scores = np.median(found, axis=1)
    return weights, scores


def _signs(weights: np.ndarray, factors: pd.DataFrame) -> np.ndarray:
    """The sign that makes each dimension's largest correlation with a design factor positive."""
    signs = np.ones(weights.shape[1])
    for k, column in enumerate(weights.T):
        r = [np.corrcoef(column, factors[name])[0, 1] for name in factors]
        signs[k] = 1.0 if max(r, key=abs) >= 0 else -1.0
    return signs


def _absolute_correlations(columns: np.ndarray, x: np.ndarray) -> np.ndarray:
    centered, x = columns - columns.mean(axis=0), x - x.mean()
    return np.abs(x @ centered) / (np.linalg.norm(x) * np.linalg.norm(centered, axis=0))


def contrast_codes(factors: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """The seven independent contrasts of eight learners that cross three factors.

    Returns their names and their codes, `(learners, contrasts)`, each of unit length.
    """
    upper = {name: np.where(factors[name] > factors[name].mean(), 1.0, -1.0) for name in factors}
    chosen = [names for n in range(1, len(upper) + 1) for names in itertools.combinations(upper, n)]
    codes = np.stack([np.prod([upper[name] for name in names], axis=0) for names in chosen], axis=1)
    return [" x ".join(names) for names in chosen], codes / math.sqrt(len(factors))


def divide_among_contrasts(
    h: np.ndarray, chance: np.ndarray, factors: pd.DataFrame
) -> pd.DataFrame:
    """The interaction divided among the seven contrasts of the design (Table S15)."""
    names, codes = contrast_codes(factors)
    squares = np.square(codes.T @ h).sum(axis=1)
    by_chance = np.square(np.einsum("lk,nlw->nkw", codes, chance)).sum(axis=2).mean(axis=0)
    systematic = squares - by_chance
    return pd.DataFrame(
        {
            "contrast": names,
            "share_of_sum_of_squares": squares / squares.sum(),
            "share_of_systematic_variance": systematic / systematic.sum(),
            "reliability": systematic / squares,
        }
    )


def run(settings: Settings) -> None:
    from study.acquisition import load_measures

    core = files.words_of(files.word_list(settings), "core")
    factors = settings.factors()
    found, scores_of, weight_tables, score_tables, contrasts = {}, {}, [], [], []
    for measure, values in load_measures(settings).items():
        effects = interaction.remove_means(values.mean(axis=2))
        chance = interaction.chance_tables(values, settings)
        by_chance = chance_sizes(chance)
        table = divide_among_contrasts(effects.h, chance, factors)
        table.insert(0, "measure", measure)
        contrasts.append(table)
        weights, sizes, scores = decompose(effects.h)
        signs = _signs(weights, factors)
        weights, scores = weights * signs, scores * signs
        n = number_larger_than_chance(sizes, by_chance)
        between = np.full((2, len(sizes)), np.nan)
        between[:, :n] = agreement_between_halves(values, n, settings)
        systematic = interaction.sum_squares(effects.h) - interaction.sum_squares_of(chance).mean()
        larger = np.arange(len(sizes)) < n
        corrected = np.square(without_chance(sizes, chance)) / systematic
        numbers = np.arange(1, len(sizes) + 1)
        found[measure] = pd.DataFrame(
            {
                "measure": measure,
                "dimension": numbers,
                "size": sizes,
                "chance_95th_percentile": np.percentile(by_chance, 95.0, axis=0),
                "larger_than_chance": larger,
                "share_of_systematic_variance": np.where(larger, corrected, 0.0),
                "agreement_of_word_scores": between[1],
                "agreement_of_learner_weights": between[0],
                "r_with_word_difficulty": _absolute_correlations(scores, effects.word),
            }
        )
        scores_of[measure] = scores
        for store, labels, table in (
            (weight_tables, ("learner", factors.index), weights),
            (score_tables, ("word", core), scores),
        ):
            frame = pd.DataFrame(table, columns=[f"dimension_{k}" for k in numbers])
            frame.insert(0, labels[0], labels[1])
            frame.insert(0, "measure", measure)
            store.append(frame)
    first, second = scores_of
    agreement = np.abs(scores_of[first].T @ scores_of[second])
    found[first]["agreement_with_other_measure"] = agreement.max(axis=1)
    found[second]["agreement_with_other_measure"] = agreement.max(axis=0)
    files.write_statistics(settings, "dimensions", pd.concat(found.values()))
    files.write_statistics(settings, "learner_weights", pd.concat(weight_tables))
    files.write_statistics(settings, "word_scores", pd.concat(score_tables))
    files.write_statistics(settings, "contrasts", pd.concat(contrasts))


def load_side(settings: Settings, name: str, measure: str) -> np.ndarray:
    """`learner_weights` or `word_scores`: one row a learner or word, one column a dimension."""
    frame = files.read_statistics(settings, name)
    rows = frame[frame["measure"] == measure]
    return rows.filter(like="dimension_").to_numpy(dtype=np.float64)


def load_dimensions(settings: Settings, measure: str) -> pd.DataFrame:
    frame = files.read_statistics(settings, "dimensions")
    return frame[frame["measure"] == measure].set_index("dimension")
