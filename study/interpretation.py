"""The `interpretation` step: what the dimensions have to do with learners and with words."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from study import dimensions, files, interaction
from study.files import CHARACTERISTICS
from study.settings import FACTORS, Settings
from study.words import neighbors

CONFIRMATORY = "opc"

# Each test draws from its own stream of random numbers. The second entries are arbitrary.
_FAMILIES, _NEIGHBORS = 24350, 24343


def centered_unit(x: np.ndarray) -> np.ndarray:
    """`x` with a mean of zero and unit length, and 0 where it has no value."""
    x = np.asarray(x, dtype=np.float64)
    present = np.isfinite(x)
    out = np.zeros(x.shape)
    centered = x[present] - x[present].mean()
    out[present] = centered / np.linalg.norm(centered)
    return out


def correlation(scores: np.ndarray, x: np.ndarray) -> float:
    return float(scores @ centered_unit(x) / np.linalg.norm(scores))


def partial_correlation(scores: np.ndarray, x: np.ndarray, difficulty: np.ndarray) -> float:
    """The correlation with word difficulty partialled out of both sides."""

    def rest(v: np.ndarray) -> np.ndarray:
        v, main = v - v.mean(), difficulty - difficulty.mean()
        return v - v @ main / (main @ main) * main

    a, b = rest(scores), rest(np.asarray(x, dtype=np.float64))
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def _family_means(values: np.ndarray, family: np.ndarray, n: int) -> np.ndarray:
    totals = np.zeros((n, values.shape[1]))
    np.add.at(totals, family, values)
    return totals / np.bincount(family, minlength=n)[:, None]


def permute_families(
    scores: np.ndarray,
    characteristics: np.ndarray,
    families: Sequence[str],
    exploratory: np.ndarray,
    settings: Settings,
) -> tuple[np.ndarray, np.ndarray]:
    """Correlations when whole morphological families exchange their word scores.

    `exploratory` is `(dimensions, characteristics)`. Returns two tables of that shape: p for
    each correlation against its own permutations, and p against the largest exploratory
    correlation of the same dimension in each permutation.
    """
    place: dict[str, int] = {}
    family = np.array([place.setdefault(label, len(place)) for label in families])
    n = len(place)
    grouped = _family_means(scores, family, n)
    grouped = grouped - grouped.mean(axis=0)
    by_family = _family_means(characteristics, family, n)
    directions = np.stack([centered_unit(column) for column in by_family.T], axis=1)
    observed = np.abs(grouped.T @ directions)
    just_below = observed - 1e-12 * np.abs(observed)
    rng = np.random.default_rng([settings.analysis.seed, _FAMILIES])
    repeats = settings.analysis.permutations
    orders = rng.permuted(np.tile(np.arange(n), (repeats, 1)), axis=1)
    own, largest = np.zeros(observed.shape), np.zeros(observed.shape)
    for start in range(0, repeats, 256):
        block = grouped[orders[start : start + 256]]
        permuted = np.abs(np.einsum("bgk,gj->bkj", block, directions))
        own += (permuted >= just_below).sum(axis=0)
        best = np.where(exploratory, permuted, -np.inf).max(axis=2, keepdims=True)
        largest += (best >= just_below).sum(axis=0)
    return (1.0 + own) / (1.0 + repeats), (1.0 + largest) / (1.0 + repeats)


def correlate_with_words(
    effects: interaction.Effects,
    chance: np.ndarray,
    scores: np.ndarray,
    words: pd.DataFrame,
    settings: Settings,
) -> pd.DataFrame:
    """Each dimension of `scores` against each word characteristic, with every test (S4.4).

    `chance` holds the chance tables and `scores` is `(words, dimensions)`.
    """
    names, n = list(CHARACTERISTICS), scores.shape[1]
    table = words[names].to_numpy(dtype=np.float64)
    directions = np.stack([centered_unit(column) for column in table.T], axis=1)
    r = np.array([[correlation(s, x) for x in table.T] for s in scores.T])
    partial = [[partial_correlation(s, x, effects.word) for x in table.T] for s in scores.T]
    by_chance = np.stack(
        [np.abs(np.linalg.svd(one, full_matrices=False)[2][:n] @ directions) for one in chance]
    )
    shared = np.sum(np.square(effects.h @ directions), axis=0)
    shared_by_chance = np.sum(np.square(chance @ directions), axis=1)
    confirmatory = np.zeros(r.shape, dtype=bool)
    confirmatory[0, names.index(CONFIRMATORY)] = True
    own, largest = permute_families(
        scores, table, words["morphological_family"], ~confirmatory, settings
    )
    return pd.DataFrame(
        {
            "dimension": np.repeat(np.arange(1, n + 1), len(names)),
            "characteristic": names * n,
            "confirmatory": confirmatory.ravel(),
            "r": r.ravel(),
            "p_chance_tables": interaction.share_at_least(by_chance, np.abs(r)).ravel(),
            "p_families": own.ravel(),
            "p_families_largest": np.where(confirmatory, np.nan, largest).ravel(),
            "partial_r": np.ravel(partial),
            "p_shared_variance": np.tile(interaction.share_at_least(shared_by_chance, shared), n),
        }
    )


def _orthonormal(columns: np.ndarray) -> np.ndarray:
    return np.linalg.qr(columns - columns.mean(axis=0))[0]


def multiple_correlation(scores: np.ndarray, x: np.ndarray) -> float:
    return float(np.linalg.norm(_orthonormal(scores).T @ centered_unit(x)))


def match_with_design(weights: np.ndarray, factors: np.ndarray) -> dict[str, float]:
    """The summed squared canonical correlations, over every assignment of learners (S4.5)."""
    ours, theirs = _orthonormal(weights), _orthonormal(factors)
    observed = float(np.sum((theirs.T @ ours) ** 2))
    orders = np.array(list(itertools.permutations(range(len(ours)))))
    assigned = np.sum(np.einsum("blm,lk->bmk", theirs[orders], ours) ** 2, axis=(1, 2))
    reached = assigned >= observed - 1e-12
    return {
        "design_match": observed,
        "design_match_mean_of_assignments": float(assigned.mean()),
        "design_match_best_other": float(assigned[~reached].max()),
        "design_match_assignments": len(orders),
        "design_match_assignments_reaching": int(reached.sum()),
        "design_match_p": float(reached.mean()),
    }


def exposure_contrast(h: np.ndarray, settings: Settings) -> np.ndarray:
    """Mean interaction effect with background words minus that without, for each word."""
    with_background = settings.factors()["background_words"].to_numpy() > 0
    return h[with_background].mean(axis=0) - h[~with_background].mean(axis=0)


def exposure_and_consistency(contrast: np.ndarray, opc: np.ndarray) -> dict[str, float]:
    top = opc > np.percentile(opc, 75.0)
    return {
        "contrast_r_with_opc": float(np.corrcoef(contrast, opc)[0, 1]),
        "contrast_least_consistent_quarter": float(contrast[top].mean()),
    }


def exposure_and_neighbors(
    contrast: np.ndarray, words: pd.DataFrame, trained: pd.DataFrame, settings: Settings
) -> dict[str, float]:
    """The analysis of Supplement S6.6: words whose neighbors the background words added to."""
    before, after = trained["neighbors_core_list"], trained["neighbors_full_list"]
    gained, had = (after > before).to_numpy(), (before > 0).to_numpy()
    first, more = gained & ~had, gained & had
    found = {
        "gained_neighbor": int(gained.sum()),
        "gained_first_neighbor": int(first.sum()),
        "contrast_first_neighbor": float(contrast[first].mean()) if first.any() else math.nan,
        "gained_more_neighbors": int(more.sum()),
    }
    change = (trained["opc_full_list"] - trained["opc_core_list"]).to_numpy()[more]
    y = contrast[more]
    if more.sum() < 5 or np.ptp(change) == 0:
        return found | dict.fromkeys(("slope", "slope_p", "slope_held_constant"), math.nan)
    x = change - change.mean()
    centered, scale = y - y.mean(), float(x @ x)
    slope = float(x @ centered) / scale
    rng = np.random.default_rng([settings.analysis.seed, _NEIGHBORS])
    repeats = settings.analysis.permutations
    permuted = rng.permuted(np.tile(x, (repeats, 1)), axis=1) @ centered / scale
    reached = np.abs(permuted) >= abs(slope) - 1e-12 * abs(slope)
    held = words[["opc", "appearances_in_one_pass", "length_letters"]].to_numpy(dtype=float)[more]
    held[:, 1] = np.log2(held[:, 1])
    predictors = np.column_stack([np.ones(len(y)), change, held])
    return found | {
        "slope": slope,
        "slope_p": float((1.0 + reached.sum()) / (1.0 + repeats)),
        "slope_held_constant": float(np.linalg.lstsq(predictors, y, rcond=None)[0][1]),
    }


def trained_neighbors(settings: Settings) -> pd.DataFrame:
    """Each core word's neighbors, and its OPC over them, in each of the two training lists."""
    words = files.word_list(settings)
    core = files.words_of(words, "core")
    lists = {
        "core_list": core,
        "full_list": [*core, *files.words_of(words, "background")],
    }
    spoken = files.pronunciations(words)
    out = pd.DataFrame({"word": core})
    for name, listed in lists.items():
        n, distance = neighbors(core, listed, spoken)
        out[f"neighbors_{name}"] = n[:, 0]
        out[f"opc_{name}"] = np.where(n[:, 0] > 0, distance[:, 0] / np.maximum(n[:, 0], 1), np.nan)
    return out


def run(settings: Settings) -> None:
    from study.acquisition import load_measures

    words = files.core_table(settings)
    factors = settings.factors()
    trained = trained_neighbors(settings)
    files.write_statistics(settings, "trained_neighbors", trained)
    of_words, of_learners, statistics = [], [], []
    for measure, values in load_measures(settings).items():
        larger = dimensions.load_dimensions(settings, measure)["larger_than_chance"]
        weights = dimensions.load_side(settings, "learner_weights", measure)
        scores = dimensions.load_side(settings, "word_scores", measure)
        n = max(dimensions.KEPT, int(larger.sum()))
        effects = interaction.remove_means(values.mean(axis=2))
        chance = interaction.chance_tables(values, settings)
        table = correlate_with_words(effects, chance, scores[:, :n], words, settings)
        table.insert(0, "measure", measure)
        of_words.append(table)
        for k in range(weights.shape[1]):
            for name in FACTORS:
                r = float(np.corrcoef(weights[:, k], factors[name])[0, 1])
                of_learners.append((measure, k + 1, name, r))
        contrast = exposure_contrast(
            interaction.load_table(settings, "interaction_effects", measure), settings
        )
        first = scores[:, : dimensions.KEPT]
        found = {
            **match_with_design(weights[:, : dimensions.KEPT], factors.to_numpy()),
            **{f"multiple_r_{c}": multiple_correlation(first, words[c]) for c in CHARACTERISTICS},
            **exposure_and_consistency(contrast, words["opc"].to_numpy(dtype=float)),
            **exposure_and_neighbors(contrast, words, trained, settings),
        }
        statistics += [(measure, name, value) for name, value in found.items()]
    columns = ["measure", "dimension", "factor", "r"]
    files.write_statistics(settings, "correlations_with_words", pd.concat(of_words))
    files.write_statistics(
        settings, "correlations_with_factors", pd.DataFrame(of_learners, columns=columns)
    )
    frame = pd.DataFrame(statistics, columns=["measure", "statistic", "value"])
    files.write_statistics(settings, "interpretation", frame)
