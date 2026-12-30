"""The `exploratory` step: how much of the interaction word characteristics explain (S7)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from study import dimensions, files, interaction
from study.acquisition import load_points
from study.characteristics import (
    GROUPS,
    UNITS,
    assemble,
    read_consistency_norms,
    summarize_syllables,
)
from study.dimensions import KEPT
from study.files import MEASURES
from study.settings import Settings

_SEED = 20261220
_FOLDS = 5
_SIMILAR = 10
_FEWEST_WORDS_FOR_A_CORRELATION = 100
MAIN = "relative_acquisition_point"


def _linear(_: int):
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True),
        StandardScaler(),
        RidgeCV(alphas=np.logspace(-1, 4.5, 12)),
    )


def _flexible(seed: int):
    return HistGradientBoostingRegressor(
        max_iter=600,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=20,
        l2_regularization=1.0,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=25,
        random_state=seed,
    )


def explained(
    y: np.ndarray, x: np.ndarray, family: np.ndarray, model: Callable, divisions: int
) -> float:
    """Variance explained in words of families that the model was not fitted to.

    The median over several divisions of the families into five parts.
    """
    found = []
    for division in range(divisions):
        order = np.random.default_rng(_SEED + division).permutation(family.max() + 1)
        part = (order % _FOLDS)[family]
        missed = total = 0.0
        for k in range(_FOLDS):
            fitted, held = part != k, part == k
            predicted = model(division).fit(x[fitted], y[fitted]).predict(x[held])
            missed += np.square(y[held] - predicted).sum()
            total += np.square(y[held] - y[fitted].mean()).sum()
        found.append(1 - missed / total)
    return float(np.median(found))


def linear(y: np.ndarray, x: np.ndarray, family: np.ndarray, divisions: int = 3) -> float:
    return explained(y, x, family, _linear, divisions)


def flexible(y: np.ndarray, x: np.ndarray, family: np.ndarray) -> float:
    return explained(y, x, family, _flexible, 2)


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    present = np.isfinite(x)
    if present.sum() <= _FEWEST_WORDS_FOR_A_CORRELATION or np.ptp(x[present]) == 0:
        return np.nan
    return float(np.corrcoef(x[present], y[present])[0, 1])


def _within_family_correlation(y: np.ndarray, family: np.ndarray) -> float:
    """The intraclass correlation over the families of two or more words."""
    size = np.bincount(family)[family]
    grouped = pd.Series(y[size > 1]).groupby(family[size > 1])
    n, means, sizes = int((size > 1).sum()), grouped.mean(), grouped.size()
    typical = (n - (sizes**2).sum() / n) / (len(sizes) - 1)
    between = (sizes * (means - y[size > 1].mean()) ** 2).sum() / (len(sizes) - 1)
    within = ((y[size > 1] - grouped.transform("mean")) ** 2).sum() / (n - len(sizes))
    return float((between - within) / (between + (typical - 1) * within))


def _most_similar(
    core: list[str], spoken: dict[str, tuple[str, ...]], family: np.ndarray
) -> np.ndarray:
    """For each word, the ten closest in spelling and sound that are not of its family."""
    symbols = sorted({phoneme for word in core for phoneme in spoken[word]})
    character = {phoneme: chr(0xE000 + i) for i, phoneme in enumerate(symbols)}
    sounds = ["".join(character[p] for p in spoken[word]) for word in core]
    apart = sum(
        process.cdist(x, x, scorer=Levenshtein.normalized_distance, dtype=np.float32)
        for x in (core, sounds)
    )
    apart[family[:, None] == family[None, :]] = np.inf
    return np.argsort(apart, axis=1, kind="stable")[:, :_SIMILAR]


def _exchange_families(y: np.ndarray, family: np.ndarray) -> np.ndarray:
    means = np.bincount(family, weights=y) / np.bincount(family)
    order = np.random.default_rng(3).permutation(len(means))
    return means[order][family] + (y - means[family])


class _Found(list):
    def add(self, analysis: str, target: str, statistic: str, value: float) -> None:
        self.append((analysis, target, statistic, value))


def _explain_dimensions(
    found: _Found, targets: dict, x: np.ndarray, about: pd.DataFrame, family: np.ndarray
) -> None:
    group = about["group"].to_numpy()
    for (measure, name), y in targets.items():
        analysis = f"variance explained, {measure}"
        with_all = linear(y, x, family)
        found.add(analysis, name, "linear", with_all)
        found.add(analysis, name, "flexible", flexible(y, x, family))
        if measure == MAIN and name.startswith("dimension"):
            for left_out in GROUPS:
                loss = with_all - linear(y, x[:, group != left_out], family)
                found.add("variance lost without a group", name, left_out, loss)
    noise = np.random.default_rng(5).standard_normal(len(x))
    analysis = "variance explained, random numbers"
    found.add(analysis, "random numbers", "linear", linear(noise, x, family))
    found.add(analysis, "random numbers", "flexible", flexible(noise, x, family))


def _parts_of_words(found: _Found, targets: dict, core: pd.DataFrame, settings: Settings) -> None:
    """The strongest correlation of each unit over four summaries of a word's syllables."""
    norms = read_consistency_norms(settings)
    covered = core.index.isin(norms.index)
    summaries = summarize_syllables(norms.loc[core.index[covered]], "f")
    found.add("consistency of parts of words", "all", "words", int(covered.sum()))
    for k in range(1, KEPT + 1):
        y = targets[MAIN, f"dimension {k}"][covered]
        for unit, name in UNITS.items():
            r = [np.corrcoef(v, y)[0, 1] for (_, u), v in summaries.items() if u == unit]
            found.add("consistency of parts of words", f"dimension {k}", name, max(r, key=abs))
        # OPC is a distance: its sign is turned so that high is consistent, as in the norms.
        whole = -np.corrcoef(core["opc"].to_numpy()[covered], y)[0, 1]
        found.add("consistency of parts of words", f"dimension {k}", "whole word", whole)


def _similar_words(
    found: _Found, targets: dict, core: list[str], family: np.ndarray, settings: Settings
) -> None:
    spoken = files.pronunciations(files.word_list(settings))
    similar = _most_similar(core, spoken, family)
    for k in range(1, KEPT + 1):
        y = targets[MAIN, f"dimension {k}"]
        name = f"dimension {k}"
        found.add("similar words", name, "within families", _within_family_correlation(y, family))
        r = np.corrcoef(y, y[similar].mean(axis=1))[0, 1]
        found.add("similar words", name, "ten most similar words", r)
    y = _exchange_families(targets[MAIN, "dimension 1"], family)
    r = np.corrcoef(y, y[similar].mean(axis=1))[0, 1]
    found.add("similar words", "dimension 1", "families exchanged at random", r)


def _all_contrasts(
    found: _Found, points: np.ndarray, x: np.ndarray, family: np.ndarray, settings: Settings
) -> None:
    values = interaction.on_measure(points, MAIN)
    effects, table = _contrast_effects(values, settings)
    shares = table["share_of_sum_of_squares"].to_numpy()
    r2 = []
    for name, y in zip(table.index, effects, strict=True):
        r2.append(flexible(y, x, family))
        found.add("contrasts of the design", name, "flexible", r2[-1])
        if " x " not in name:
            ranks = stats.rankdata(y) / len(y)
            found.add("contrasts of the design", name, "ranks", flexible(ranks, x, family))
    total = float(shares @ r2)
    found.add("contrasts of the design", "all", "share of the interaction explained", total)
    systematic = total / float(shares @ table["reliability"])
    found.add("contrasts of the design", "all", "share of its systematic part", systematic)


def _contrast_effects(values: np.ndarray, settings: Settings) -> tuple[np.ndarray, pd.DataFrame]:
    h = interaction.remove_means(values.mean(axis=2)).h
    chance = interaction.chance_tables(values, settings)
    factors = settings.factors()
    table = dimensions.divide_among_contrasts(h, chance, factors).set_index("contrast")
    return dimensions.contrast_codes(factors)[1].T @ h, table


def _two_parts(
    found: _Found, points: np.ndarray, x: np.ndarray, family: np.ndarray, settings: Settings
) -> None:
    """The first correct reading, and the later training during which the word was misread."""
    first = load_points(settings, "first_correct_reading")
    later = points - first
    analysis = "two parts of the acquisition point"
    found.add(analysis, "all", "mean later misreading", float(later.mean()))
    r = np.corrcoef(first.ravel(), later.ravel())[0, 1]
    found.add(analysis, "all", "r between the parts, all records", r)
    effects = {}
    for part, values in (("first correct reading", first), ("later misreading", later)):
        ranks = interaction.on_measure(values, MAIN)
        effects[part], table = _contrast_effects(ranks, settings)
        for i, name in enumerate(settings.factors()):
            reliability = table["reliability"].iloc[i]
            found.add(analysis, name, f"{part}, reliability", reliability)
            r2 = flexible(effects[part][i], x, family)
            found.add(analysis, name, f"{part}, flexible", r2)
    for i, name in enumerate(settings.factors()):
        r = np.corrcoef(*(one[i] for one in effects.values()))[0, 1]
        found.add(analysis, name, "r between the parts", r)


def run(settings: Settings) -> None:
    table, about = assemble(settings)
    core = files.core_table(settings)
    family = pd.factorize(core["morphological_family"])[0]
    points = load_points(settings)
    x = table.to_numpy(dtype=np.float64)

    targets = {}
    for measure in MEASURES:
        scores = dimensions.load_side(settings, "word_scores", measure)
        for k in range(KEPT):
            targets[measure, f"dimension {k + 1}"] = scores[:, k]
        cell_means = interaction.load_table(settings, "cell_means", measure)
        targets[measure, "word difficulty"] = interaction.remove_means(cell_means).word
    for (measure, name), y in targets.items():
        about[f"r_{measure}_{name}".replace(" ", "_")] = [_correlation(c, y) for c in x.T]
    files.write_statistics(settings, "characteristics", about)

    found = _Found()
    _explain_dimensions(found, targets, x, about, family)
    _parts_of_words(found, targets, core, settings)
    _similar_words(found, targets, list(core.index), family, settings)
    _all_contrasts(found, points, x, family, settings)
    _two_parts(found, points, x, family, settings)
    columns = ["analysis", "target", "statistic", "value"]
    files.write_statistics(settings, "exploratory", pd.DataFrame(found, columns=columns))
