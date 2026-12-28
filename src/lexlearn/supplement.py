"""The article's supplement: its printed tables, its figure of the dimensions and its data files.

Each printed table is a function that takes the derived tables and returns a frame of
print-ready text, with the article's own headings: what a reader sees is what the code wrote,
and no number is retyped on the way to the page. :data:`TABLES` names them. Nothing here
decides anything. A value comes from a stage table, or is a plain description of one (a mean,
a count, a correlation), except in two tables that no stage writes:

* :func:`definitions` sets the acquisition point beside four other ways of saying when a word
  was acquired. It reads every run's verdicts again (:func:`read_definitions`), which takes
  most of the time.
* :func:`contrasts` divides the interaction among the seven contrasts eight crossed learners
  allow, each with its own reliability from the same seed splits as every other result.

**Signs.** A dimension's sign is arbitrary. Every weight, score and correlation here is given
with the sign that makes the upper level of the dimension's best design factor positive
(:func:`orientation`), as in the article's figure of learner weights. So a positive score is a
word that is relatively harder for the learners with more of that factor.

The stage tables hold absolute correlations. Where a table here prints a signed one, it is
computed from the scores and its size is checked against the stage table, so the two cannot
part.

numpy at import. pandas and matplotlib are imported inside the functions that need them.
"""

from __future__ import annotations

import itertools
import math
import multiprocessing
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from lexlearn import LexlearnError, acquisition, figures, paths, provenance, variance
from lexlearn.summary import interaction_size
from lexlearn.words import BACKGROUND_SCREENS, FEATURES

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd
    from matplotlib.figure import Figure

    from lexlearn.config import RootConfig

__all__ = [
    "DEFINITIONS",
    "MEASURES",
    "TABLES",
    "after_last_misreading",
    "contrasts",
    "definitions",
    "learner_label",
    "learner_weights_and_sizes",
    "mean_of_first",
    "orientation",
    "read_definitions",
    "spectrum_figure",
    "start_of_three",
    "tables",
    "word_list",
    "word_scores",
]

#: The two looks the article reports, by its names for them.
MEASURES: Final[dict[str, str]] = figures.CLOCK_NAMES

#: The article's names for the design factors and the word characteristics.
_FACTORS: Final[dict[str, str]] = {
    "background_words": "Breadth of word exposure",
    "encoder_layers": "Encoder depth",
    "decoder_layers": "Decoder depth",
}
_CHARACTERISTICS: Final[dict[str, str]] = {
    "opc": "OPC",
    "n_neighbours": "Neighborhood density",
    "log_freq": "Frequency",
    "length": "Length",
}

#: Why a word of the d-ELP was not kept, in the order the conditions are applied.
_CORE_STEPS: Final[dict[str, str]] = {
    "not_alphabetic": "Not written in letters alone",
    "no_pronunciation": "No pronunciation in the model's dictionary",
    "unknown_phoneme": "A phoneme the model does not have",
    "too_long": "Too long for the model",
    "several_pronunciations": "More than one pronunciation in the dictionary",
    "no_frequency": "No frequency in SUBTLEX-US",
    "no_opc": "No orthographic neighbor, so that OPC is undefined",
}

#: Why a word form of the children's books was not kept, in the order of the screens.
_BACKGROUND_STEPS: Final[dict[str, str]] = {
    "not_in_pool": "Not in the model's dictionary",
    "several_pronunciations": "More than one pronunciation in the dictionary",
    "core_source_word": "Itself a word of the d-ELP",
    "form_of_core_source_word": "An inflected form of a d-ELP word",
    "not_lowercase_in_frequency_source": "Not written in lower case in SUBTLEX-US (mostly names)",
    "name_or_interjection": "Most often a name, an interjection, or a foreign word in the books",
    "not_in_morphology_source": "Not in the English Lexicon Project",
    "root_of_core_source_word": "Shares a root with a d-ELP word",
    "family_already_listed": "Shares its roots with a more frequent word already kept",
}

#: Components the article keeps: one for each way its learners differ.
_KEPT: Final[int] = 3


# --------------------------------------------------------------------------
# Numbers as they are printed
# --------------------------------------------------------------------------


def _count(value: float) -> str:
    return f"{int(round(value)):,}"


def _decimal(value: float, places: int = 2) -> str:
    """A number with a true minus sign, its leading zero kept."""
    text = f"{value:,.{places}f}"
    if float(text.replace(",", "")) == 0.0:
        text = text.lstrip("-")
    return text.replace("-", "\u2212")


def _share(value: float, places: int = 2) -> str:
    """A number that cannot pass 1 in size, printed without its leading zero."""
    return _decimal(value, places).replace("0.", ".", 1) if abs(value) < 1 else _decimal(value)


def _p(value: float) -> str:
    text = _share(value, 3)
    return "< .001" if text == ".000" else text


def _span(low: float, high: float, places: int = 2) -> str:
    return f"{_share(low, places)} to {_share(high, places)}"


def _frame(rows: Sequence[Sequence[str]], columns: Sequence[str]) -> pd.DataFrame:
    import pandas as pd

    return pd.DataFrame(list(rows), columns=list(columns), dtype="string")


def _statistics(table: pd.DataFrame, scale: str) -> dict[str, float]:
    mine = table[table["scale"] == scale]
    return dict(zip(mine["statistic"], mine["value"], strict=True))


def learner_label(name: str) -> str:
    """A configuration as the article writes it: `e2d2b4174` is `e2d2b`."""
    return name.split("b")[0] + ("b" if "b" in name else "")


# --------------------------------------------------------------------------
# S1. The learners, the words and the training
# --------------------------------------------------------------------------


def settings(cfg: RootConfig) -> pd.DataFrame:
    """The settings every learner shares. Refused when the learners differ in one of them."""

    def common(field: str) -> Any:
        values = {getattr(learner, field) for learner in cfg.learners}
        if len(values) != 1:
            raise LexlearnError(f"the learners differ in {field}, so it is no common setting")
        return values.pop()

    plan = cfg.schedule
    runs, groups = cfg.design.seeds, cfg.design.stacks
    rows = [
        ("Width of every layer (units)", _count(common("d_model"))),
        ("Attention heads in every layer", _count(common("nhead"))),
        ("Layers in the mixing component", _count(common("mixing_layers"))),
        ("Vectors in the embedding between print and sound", _count(common("d_embedding"))),
        ("Words read between two updates of the weights", _count(plan.batch_size)),
        ("Presentations in a training run", _count(plan.plan_examples)),
        ("Learning rate at the start", f"{plan.peak_rate:.4f}"),
        ("Learning rate at the end", f"{plan.floor_rate:.4f}"),
        ("Presentations over which the learning rate fell", _count(plan.decline_examples)),
        ("Training runs of each learner", _count(runs)),
        ("Groups in which a learner's runs were trained", f"{groups} groups of {runs // groups}"),
    ]
    return _frame(rows, ("Setting", "Value"))


def word_selection(notes: Mapping[str, Any]) -> pd.DataFrame:
    """The d-ELP words lost at each condition. `notes` are those of the `words` sidecar."""
    rows = [("Words in the d-ELP", _count(notes["n_source_words"]))]
    rows += [
        (f"Not kept: {label[0].lower()}{label[1:]}", _count(notes["dropped"][key]))
        for key, label in _CORE_STEPS.items()
        if notes["dropped"][key]
    ]
    rows += [
        ("Words kept", _count(notes["n_candidates"])),
        ("Withheld from training, drawn at random", _count(notes["roles"]["holdout"])),
        ("Core words", _count(notes["roles"]["core"])),
    ]
    left = notes["n_source_words"] - sum(notes["dropped"].values())
    if left != notes["n_candidates"]:
        raise LexlearnError(f"the words lost leave {left} and not {notes['n_candidates']}")
    return _frame(rows, ("Step", "Words"))


def background_selection(notes: Mapping[str, Any]) -> pd.DataFrame:
    """The children's-book words lost at each screen, from the same sidecar."""
    found = notes["background"]
    rows = [("Word forms in books for ages 7 to 9", _count(found["n_word_forms"]))]
    rows += [
        (
            f"Not kept: {_BACKGROUND_STEPS[key][0].lower()}{_BACKGROUND_STEPS[key][1:]}",
            _count(found["dropped"][key]),
        )
        for key in BACKGROUND_SCREENS
    ]
    rows.append(("Background words", _count(found["n_listed"])))
    left = found["n_word_forms"] - sum(found["dropped"].values())
    if left != found["n_listed"]:
        raise LexlearnError(f"the word forms lost leave {left} and not {found['n_listed']}")
    return _frame(rows, ("Step", "Word forms"))


def presentations(words: pd.DataFrame) -> pd.DataFrame:
    """How many training words appear once, twice and so on in one pass through the list."""
    trained = words[words["role"] != "holdout"]
    counts = trained.groupby(["copies", "role"]).size().unstack("role", fill_value=0)
    rows = []
    for copies, row in counts.iterrows():
        # A word appears `c` times when log2(f + 2) rounds to c.
        low, high = 2 ** (copies - 0.5) - 2, 2 ** (copies + 0.5) - 2
        band = f"Below {high:,.1f}" if low <= 0 else f"{low:,.1f} to {high:,.1f}"
        rows.append((str(copies), band, _count(row["core"]), _count(row["background"])))
    rows.append(
        (
            "Length of one pass",
            "",
            *(
                _count(trained.loc[trained["role"] == role, "copies"].sum())
                for role in ("core", "background")
            ),
        )
    )
    return _frame(
        rows,
        ("Appearances in one pass", "Frequency per million", "Core words", "Background words"),
    )


def characteristics(words: pd.DataFrame) -> pd.DataFrame:
    """The four characteristics of the core words: spread, and rank correlations."""
    core = words[words["role"] == "core"]
    ranks = core[list(FEATURES)].corr(method="spearman")
    rows = []
    for i, name in enumerate(FEATURES):
        x = core[name]
        places = 0 if name in ("n_neighbours", "length") else 2
        rows.append(
            (
                _CHARACTERISTICS[name],
                _decimal(x.mean()),
                _decimal(x.std()),
                *(_decimal(value, places) for value in (x.min(), x.median(), x.max())),
                *(
                    _share(ranks.loc[name, other]) if j < i else ""
                    for j, other in enumerate(FEATURES[:-1])
                ),
            )
        )
    return _frame(
        rows,
        ("Characteristic", "M", "SD", "Minimum", "Median", "Maximum")
        + tuple(f"ρ with {_CHARACTERISTICS[name]}" for name in FEATURES[:-1]),
    )


# --------------------------------------------------------------------------
# S2 and S3. The runs, the testing occasions and the acquisition point
# --------------------------------------------------------------------------


def groups_of_runs(pilot: pd.DataFrame, learners: Sequence[str]) -> pd.DataFrame:
    """Runs trained together against runs trained apart, for each learner and for all."""
    rows = []
    for name in (*learners, "all"):
        cells = [learner_label(name) if name != "all" else "All learners"]
        for scale in MEASURES:
            found = _statistics(pilot[pilot["config"] == name], scale)
            cells += [_decimal(found["stack_sum_squares_ratio"]), _share(found["stack_split_p"], 3)]
        rows.append(cells)
    columns = ["Learner"]
    for label in MEASURES.values():
        columns += [f"{label}: ratio", f"{label}: p"]
    return _frame(rows, columns)


def testing_occasions(cfg: RootConfig) -> pd.DataFrame:
    """How many testing occasions fall in each doubling of training, and how far apart."""
    grid, end = cfg.checkpoints, cfg.schedule.plan_examples
    size_ = cfg.schedule.batch_size
    steps = acquisition.checkpoint_steps(grid.first_examples, grid.per_doubling, size_)
    seen = np.array(list(itertools.takewhile(lambda n: n <= end, (s * size_ for s in steps))))
    rows, low = [], grid.first_examples
    while low < end:
        inside = (seen >= low) & (seen < 2 * low)
        if 2 * low >= end:
            inside |= seen == end
        gap = low / inside.sum()
        rows.append((f"{low:,} to {2 * low:,}", _count(inside.sum()), _count(gap)))
        low *= 2
    rows.append(("Whole training run", _count(len(seen)), ""))
    return _frame(
        rows, ("Presentations", "Testing occasions", "Mean presentations between occasions")
    )


def mean_of_first(correct: np.ndarray, x: np.ndarray, n: int = 3) -> np.ndarray:
    """The mean of the first `n` occasions on which each word was right, NaN with fewer."""
    order = np.cumsum(correct, axis=0)
    chosen = correct & (order <= n)
    total = (chosen * x[:, None]).sum(axis=0)
    return np.where(order[-1] >= n, total / n, np.nan)


def start_of_three(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The first of the first three occasions in a row on which each word was right."""
    if len(correct) < 3:
        return np.full(correct.shape[1], np.nan)
    row = correct[:-2] & correct[1:-1] & correct[2:]
    return np.where(row.any(axis=0), x[row.argmax(axis=0)], np.nan)


def after_last_misreading(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The first occasion from which each word was right to the end, NaN if wrong there."""
    wrong = ~correct
    last = np.where(wrong.any(axis=0), len(x) - 1 - wrong[::-1].argmax(axis=0), -1)
    return np.where(correct[-1], x[np.minimum(last + 1, len(x) - 1)], np.nan)


#: Each way of saying when a word was acquired, by the name it is printed under. The first is
#: the study's. Each takes `(correct, log2 presentations)` and gives one value a word.
DEFINITIONS: Final[dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]] = {
    "Amount of training during which it was misread": acquisition.acquisition_point,
    "First correct reading": acquisition.first_correct,
    "Mean of the first three correct readings": mean_of_first,
    "Start of the first three correct readings in a row": start_of_three,
    "First occasion after the last misreading": after_last_misreading,
}


def _run_points(task: tuple[str, tuple[str, ...]]) -> np.ndarray:
    """Every definition on one run, read from its trajectory. `(definitions, words)`."""
    run_id, core = task
    trajectory = provenance.read_table("trajectory", paths.run_trajectory(run_id))
    correct, x = acquisition.run_curves(trajectory, run_id, core)
    return np.stack([rule(correct, x) for rule in DEFINITIONS.values()])


def read_definitions(
    runs: pd.DataFrame, words: Sequence[str], workers: int = 1
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Every definition for every run and core word: `(definitions, L, W, S)`, and the learners.

    `words` must be in the order of `lexlearn.variance.load_array`, sorted, so that the first
    definition can be checked against the array the study analysed. `workers` runs are read at
    a time, each in its own process. The number changes no value.
    """
    core = tuple(str(word) for word in words)
    ordered = runs.sort_values(["config", "seed"], kind="stable")
    learners = tuple(dict.fromkeys(runs["config"]))
    tasks = [
        (str(run_id), core)
        for learner in learners
        for run_id in ordered.loc[ordered["config"] == learner, "run_id"]
    ]
    if workers > 1:
        # Started afresh, never forked: a fork of a process whose maths library has threads
        # running can hang.
        context = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            points = list(pool.map(_run_points, tasks))
    else:
        points = [_run_points(task) for task in tasks]
    stacked = np.stack(points)
    n_learners = len(learners)
    shaped = stacked.reshape(n_learners, -1, len(DEFINITIONS), len(core))
    return shaped.transpose(2, 0, 3, 1), learners


def _moved_by_a_lapse(rule: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> float:
    """How far one late misreading moves a word that had been read right for a long time.

    The word is read right from 2^16 presentations on. The misreading falls at one occasion,
    half a doubling before the end of training, on a grid of 128 occasions a doubling.
    """
    x = 9 + np.arange(15 * 128 + 1) / 128
    steady = (x >= 16)[:, None]
    lapsed = steady.copy()
    lapsed[-65] = False
    return float((rule(lapsed, x) - rule(steady, x))[0])


def definitions(points: np.ndarray, last: float, n_splits: int, seed: int) -> pd.DataFrame:
    """The definitions compared: gaps, agreement between runs, and what one late lapse does.

    `points` is :func:`read_definitions`' array. A missing value is filled with `last`, the end
    of training in doublings: a word not yet acquired by then is no earlier than that.
    Agreement is the reliability of the interaction, with every run and with one run a
    learner, on both measures, from the same splits as every other result.
    """
    rows = []
    for (name, rule), log2_values in zip(DEFINITIONS.items(), points, strict=True):
        missing = ~np.isfinite(log2_values)
        filled = np.where(missing, last, log2_values)
        cells = [
            name,
            _count(missing.sum()),
            _count(missing.any(axis=1).sum()),
        ]
        for scale in MEASURES:
            values = variance.to_scale(filled, scale)
            h = variance.double_centre(variance.cell_means(values)).h
            nulls = variance.split_nulls(values, n_splits, seed)
            found = interaction_size(
                variance.sum_squares(h),
                float(np.square(nulls).sum(axis=(1, 2)).mean()),
                *values.shape,
            )
            cells += [
                _share(variance.reliability(h, nulls), 3),
                _share(found["reliability_one_seed"]),
            ]
        rows.append((*cells, _decimal(_moved_by_a_lapse(rule), 3)))
    columns = [
        "Definition",
        "Missing values",
        "Runs with a missing value",
    ]
    for label in MEASURES.values():
        columns += [f"{label}: reliability", f"{label}: reliability, one run"]
    return _frame(rows, (*columns, "Shift from one late misreading (doublings)"))


def withheld_words(runs: pd.DataFrame) -> pd.DataFrame:
    """Accuracy on the withheld words over the last doubling of training, by learner."""
    rows = []
    for learner in dict.fromkeys(runs["config"]):
        x = runs.loc[runs["config"] == learner, "holdout_accuracy"]
        rows.append(
            (
                learner_label(learner),
                _share(x.mean(), 3),
                _share(x.std(), 3),
                _share(x.min(), 3),
                _share(x.max(), 3),
            )
        )
    return _frame(rows, ("Learner", "M", "SD", "Lowest run", "Highest run"))


# --------------------------------------------------------------------------
# S5. Simulated data
# --------------------------------------------------------------------------


def _recovered(recovery: pd.DataFrame, plant: str, scale: str) -> dict[tuple[str, int], float]:
    mine = recovery[(recovery["plant"] == plant) & (recovery["scale"] == scale)]
    keys = zip(mine["statistic"], mine["component"].astype(int), strict=True)
    return dict(zip(keys, mine["value"], strict=True))


def simulated_dimensions(recovery: pd.DataFrame) -> pd.DataFrame:
    """The dimensions of simulated data: how well each came back, and how well it agreed."""
    plants = (("components_3", "Three built in"), ("components_6", "Six built in"))
    found = {(p, s): _recovered(recovery, p, s) for p, _ in plants for s in MEASURES}
    n = max(k for (_, k) in found["components_3", "log2"])
    rows = []
    for k in range(1, n + 1):
        cells = [str(k)]
        for plant, _ in plants:
            for scale, statistic in (
                ("log2", "recovery_median"),
                ("log2", "stability_word_median"),
                ("level", "stability_word_median"),
            ):
                value = found[plant, scale].get((statistic, k), float("nan"))
                cells.append("" if math.isnan(value) else _share(value))
        rows.append(cells)
    columns = ["Dimension"]
    for _, label in plants:
        columns += [
            f"{label}: agreement with the built-in dimension",
            f"{label}: agreement between halves, acquisition point",
            f"{label}: agreement between halves, relative acquisition point",
        ]
    return _frame(rows, columns)


def simulated_correlation(recovery: pd.DataFrame) -> pd.DataFrame:
    """The confirmatory correlation found for each correlation built in."""
    rows = []
    for plant in ("link_0", "link_0.1", "link_0.2", "components_3"):
        built = _recovered(recovery, plant, "log2")[("link_planted", 0)]
        for scale, label in MEASURES.items():
            found = _recovered(recovery, plant, scale)
            rows.append(
                (
                    _share(built),
                    label,
                    _share(found["link_median", 0]),
                    _span(found["link_p05", 0], found["link_p95", 0]),
                    _share(found["link_beyond_median", 0]),
                    _share(found["link_all_rate", 0]),
                )
            )
    return _frame(
        rows,
        (
            "Correlation built in",
            "Measure",
            "Median correlation found",
            "5th to 95th percentile",
            "Median with word difficulty partialled out",
            "Share of data sets passing every test",
        ),
    )


# --------------------------------------------------------------------------
# S6. Full results
# --------------------------------------------------------------------------


def analysis_of_variance(arrays: Mapping[str, variance.AcquisitionArray]) -> pd.DataFrame:
    """The two-way analysis of variance, each training run's own mean taken from the residual."""
    rows = []
    for scale, label in MEASURES.items():
        values = arrays[scale].values
        n_learners, n_words, n_runs = values.shape
        parts = variance.double_centre(variance.cell_means(values))
        found = variance.mean_squares(values)
        lines = (
            ("Learner", n_words * n_runs * float(parts.alpha @ parts.alpha), n_learners - 1),
            ("Word", n_learners * n_runs * float(parts.beta @ parts.beta), n_words - 1),
            (
                "Learner × word",
                found["ms_interaction"] * found["df_interaction"],
                found["df_interaction"],
            ),
            (
                "Training run within learner",
                found["ms_run"] * n_learners * (n_runs - 1),
                n_learners * (n_runs - 1),
            ),
            ("Residual", found["ms_error"] * found["df_error"], found["df_error"]),
        )
        for name, squares, df in lines:
            # A rank keeps no difference in level between learners or runs, so those rows are
            # rounding on that measure and are printed as zero.
            if abs(squares) < 1e-6:
                squares = 0.0
            f = _decimal(found["f"]) if name == "Learner × word" else ""
            mean_square = squares / df
            places = 3 if mean_square >= 0.1 else 5
            rows.append(
                (
                    label,
                    name,
                    _count(df),
                    _decimal(squares, 1),
                    _decimal(mean_square, places) if squares else "0",
                    f,
                )
            )
    return _frame(rows, ("Measure", "Source", "df", "Sum of squares", "Mean square", "F"))


def dimensions(spectrum: pd.DataFrame) -> pd.DataFrame:
    """All the dimensions on both measures: size against chance, share and agreement."""
    rows = []
    for scale, label in MEASURES.items():
        for row in spectrum[spectrum["scale"] == scale].sort_values("component").itertuples():
            rows.append(
                (
                    label,
                    str(row.component),
                    _decimal(row.singular_value),
                    _decimal(row.null_p95),
                    _share(row.variance_share, 3),
                    _share(row.stability_word),
                    _share(row.stability_learner),
                    _share(row.align_beta),
                    _share(row.cross_clock_word),
                )
            )
    return _frame(
        rows,
        (
            "Measure",
            "Dimension",
            "Size",
            "95th percentile from chance",
            "Share of systematic interaction variance",
            "Agreement between halves: word scores",
            "Agreement between halves: learner weights",
            "Correlation of word scores with overall word difficulty",
            "Highest agreement of word scores with a dimension of the other measure",
        ),
    )


def orientation(loadings: pd.DataFrame, factors: pd.DataFrame, scale: str) -> dict[int, float]:
    """The sign, 1 or -1, that makes each kept dimension's best design factor positive.

    `factors` is `lexlearn.design.learner_features`. The best factor is the one whose
    correlation with the dimension's learner weights is largest in size.
    """
    side = loadings[(loadings["scale"] == scale) & (loadings["side"] == "learner")]
    signs = {}
    for k in range(1, _KEPT + 1):
        weights = side[side["component"] == k].set_index("label")["loading"]
        if not set(factors.index) <= set(weights.index):
            raise LexlearnError(f"the loadings table holds no component {k} on {scale}")
        w = weights.loc[factors.index].to_numpy()
        r = [float(np.corrcoef(w, factors[name].to_numpy())[0, 1]) for name in factors]
        signs[k] = 1.0 if max(r, key=abs) >= 0 else -1.0
    return signs


def _oriented(
    loadings: pd.DataFrame, factors: pd.DataFrame, scale: str, side: str, labels: Sequence[str]
) -> np.ndarray:
    """The kept dimensions' loadings on one side, signed. `(labels, dimensions)`."""
    signs = orientation(loadings, factors, scale)
    mine = loadings[(loadings["scale"] == scale) & (loadings["side"] == side)]
    wide = mine.pivot(index="label", columns="component", values="loading").loc[list(labels)]
    return np.column_stack([signs[k] * wide[k].to_numpy() for k in signs])


def learner_weights(loadings: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """The learner weights of the kept dimensions, and their correlations with the design."""
    weights = {s: _oriented(loadings, factors, s, "learner", factors.index) for s in MEASURES}
    rows = [
        (learner_label(name), *(_share(weights[s][i, k]) for s in MEASURES for k in range(_KEPT)))
        for i, name in enumerate(factors.index)
    ]
    for option, label in _FACTORS.items():
        x = factors[option].to_numpy()
        rows.append(
            (
                f"r with {label[0].lower()}{label[1:]}",
                *(
                    _share(float(np.corrcoef(weights[s][:, k], x)[0, 1]))
                    for s in MEASURES
                    for k in range(_KEPT)
                ),
            )
        )
    columns = [f"{label}: {k}" for label in MEASURES.values() for k in range(1, _KEPT + 1)]
    return _frame(rows, ("Learner", *columns))


def contrasts(
    arrays: Mapping[str, variance.AcquisitionArray],
    factors: pd.DataFrame,
    n_splits: int,
    seed: int,
) -> pd.DataFrame:
    """The interaction divided among the contrasts a crossed design of three factors allows.

    Each factor is coded -1 and 1, and a combination is the product of its factors. The seven
    contrasts are at right angles, so their sums of squares add to the interaction's. The
    reliability of each is 1 minus the mean sum of squares the same contrast has in the
    chance tables over the one it has here.

    `LexlearnError` unless the design crosses its factors in full, one learner to a cell: the
    contrasts would then overlap.
    """
    codes = {name: np.where(factors[name] > factors[name].mean(), 1.0, -1.0) for name in _FACTORS}
    named: list[tuple[str, np.ndarray]] = []
    for order in range(1, len(_FACTORS) + 1):
        for chosen in itertools.combinations(_FACTORS, order):
            label = " × ".join(_FACTORS[name] for name in chosen)
            label = label[0] + label[1:].lower()
            named.append((label, np.prod([codes[name] for name in chosen], axis=0)))
    c = np.column_stack([column for _, column in named]) / math.sqrt(len(factors))
    if not np.allclose(c.T @ c, np.eye(len(named))) or not np.allclose(c.sum(axis=0), 0):
        raise LexlearnError("the learners do not cross their options in full, one to a cell")
    found: list[list[str]] = [[label] for label, _ in named]
    for scale in MEASURES:
        array = arrays[scale]
        at = [array.configs.index(name) for name in factors.index]
        h = variance.double_centre(variance.cell_means(array.values)).h[at]
        nulls = variance.split_nulls(array.values, n_splits, seed)[:, at]
        squares = np.square(c.T @ h).sum(axis=1)
        chance = np.square(np.einsum("lk,nlw->nkw", c, nulls)).sum(axis=2).mean(axis=0)
        systematic = squares - chance
        for row, one, part, total in zip(
            found, systematic / squares, systematic, squares, strict=True
        ):
            row += [
                _share(total / squares.sum(), 3),
                _share(part / systematic.sum(), 3),
                _share(one),
            ]
    columns = ["Contrast"]
    for label in MEASURES.values():
        columns += [
            f"{label}: share of interaction sum of squares",
            f"{label}: share of systematic interaction variance",
            f"{label}: reliability",
        ]
    return _frame(found, columns)


def _partial(scores: np.ndarray, feature: np.ndarray, main: np.ndarray) -> float:
    """The correlation of two word vectors with overall word difficulty taken out of both."""
    x = np.column_stack([np.ones(len(main)), main])
    rest = [v - x @ np.linalg.lstsq(x, v, rcond=None)[0] for v in (scores, feature)]
    return float(np.corrcoef(*rest)[0, 1])


def word_side(
    loadings: pd.DataFrame,
    tests: pd.DataFrame,
    words: pd.DataFrame,
    interaction: pd.DataFrame,
    summary: pd.DataFrame,
    factors: pd.DataFrame,
) -> pd.DataFrame:
    """Each kept dimension's word scores against the four characteristics, with both tests.

    `tests` is the `naming` table. The confirmatory row is set against each permutation's own
    value, every other row against the largest value of the four characteristics in it. The
    last rows give each characteristic's multiple correlation with the three together.
    """
    core = words[words["role"] == "core"].sort_values("word")
    labels = core["word"].tolist()
    rows = []
    for scale, label in MEASURES.items():
        scores = _oriented(loadings, factors, scale, "word", labels)
        main = interaction[interaction["scale"] == scale].drop_duplicates("word")
        beta = main.set_index("word")["beta"].loc[labels].to_numpy()
        mine = tests[(tests["scale"] == scale) & (tests["side"] == "word")]
        mine = mine.set_index(["component", "feature"])
        for k in range(_KEPT):
            for name in FEATURES:
                x = core[name].to_numpy(dtype=np.float64)
                r, rest = float(np.corrcoef(scores[:, k], x)[0, 1]), _partial(scores[:, k], x, beta)
                stage = mine.loc[(k + 1, name)]
                if not np.allclose(
                    [abs(r), abs(rest)],
                    [stage["alignment"], stage["alignment_beyond_main"]],
                    atol=1e-9,
                ):
                    raise LexlearnError(
                        f"{name} on dimension {k + 1} of {scale} correlates {r} and {rest}, and "
                        "the naming table says otherwise: the tables come from different runs"
                    )
                p = stage["shuffle_p"] if stage["confirmatory"] else stage["best_of_all_p"]
                rows.append(
                    (
                        label,
                        str(k + 1),
                        _CHARACTERISTICS[name],
                        _share(r, 3),
                        _p(stage["alignment_p"]),
                        _p(p),
                        _share(rest, 3),
                    )
                )
        joint = _statistics(summary, scale)
        rows += [
            (
                label,
                "1 to 3 together",
                _CHARACTERISTICS[name],
                _share(joint[f"space_cosine_{name}"], 3),
                "",
                "",
                "",
            )
            for name in FEATURES
        ]
    return _frame(
        rows,
        (
            "Measure",
            "Dimension",
            "Characteristic",
            "r",
            "p, chance tables",
            "p, permuted families",
            "r with word difficulty partialled out",
        ),
    )


def exposure(summary: pd.DataFrame) -> pd.DataFrame:
    """The contrast for breadth of exposure, and what it does as a word gains neighbors."""
    look = {scale: _statistics(summary, scale) for scale in MEASURES}

    def line(label: str, key: str, form: Callable[[float], str]) -> tuple[str, ...]:
        return (label, *(form(look[scale][key]) for scale in MEASURES))

    def fine(value: float) -> str:
        return _decimal(value, 3)

    rows = [
        line(
            "Correlation of the contrast with OPC",
            "contrast_r_background_words",
            lambda v: _share(v, 3),
        ),
        line(
            "Mean contrast, least consistent quarter of words",
            "contrast_top_background_words",
            fine,
        ),
        line("Words that gained a neighbor", "shift_words_gained", _count),
        line("Words that gained their first neighbor", "shift_words_first", _count),
        line("Mean contrast, words that gained their first neighbor", "shift_first", fine),
        line("Words that had a neighbor and gained more", "shift_words_tested", _count),
        line("Slope of the contrast on the change in OPC", "shift_slope", fine),
        line("p, change in OPC permuted over words", "shift_slope_p", _p),
        line("Slope with OPC, presentations, and length held constant", "shift_slope_held", fine),
    ]
    return _frame(rows, ("Quantity", *MEASURES.values()))


def spectrum_figure(spectrum: pd.DataFrame) -> Figure:
    """Every dimension's size beside chance, and how well its word scores agreed, by measure."""
    plt = figures._pyplot()
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    figure, grid = plt.subplots(2, len(MEASURES), figsize=(6.5, 4.4), sharex=True, squeeze=False)
    for column, (scale, label) in enumerate(MEASURES.items()):
        mine = spectrum[spectrum["scale"] == scale].sort_values("component")
        k = mine["component"].to_numpy()
        top, bottom = grid[0][column], grid[1][column]
        top.plot(
            k, mine["singular_value"], "o-", color=figures._INK, ms=4, lw=0.8, label="Learners"
        )
        top.plot(
            k,
            mine["null_p95"],
            "s--",
            color=figures._TINT,
            mfc="white",
            ms=3.5,
            lw=0.8,
            label="Chance, 95th percentile",
        )
        top.set_yscale("log")
        top.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        top.yaxis.set_minor_formatter(NullFormatter())
        top.set_title(label, loc="left", fontsize=8)
        bottom.bar(
            k,
            mine["stability_word"],
            width=0.62,
            ec=figures._INK,
            lw=0.5,
            color=[figures._TINT if n <= _KEPT else "white" for n in k],
        )
        bottom.set_ylim(0, 1)
        bottom.set_xticks(k)
        bottom.set_xlabel("Dimension")
        if column == 0:
            top.set_ylabel("Size (log scale)")
            bottom.set_ylabel("Agreement of word\nscores between halves")
            top.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    return figure


# --------------------------------------------------------------------------
# The data files
# --------------------------------------------------------------------------


def word_list(words: pd.DataFrame) -> pd.DataFrame:
    """Every word of the study with its role, its appearances in a pass and its characteristics.

    A withheld word was never presented, so its appearances are 0, whatever its `copies`.
    """
    import pandas as pd

    names = {"core": "core", "background": "background", "holdout": "withheld"}
    return pd.DataFrame(
        {
            "word": words["word"],
            "role": words["role"].map(names),
            "morphological_family": words["family"],
            "appearances_in_one_pass": words["copies"].where(words["role"] != "holdout", 0),
            "opc": words["opc"].round(6),
            "neighborhood_density": words["n_neighbours"],
            "frequency_log10_per_million_plus_1": words["log_freq"].round(6),
            "length_letters": words["length"],
        }
    )


def word_scores(
    loadings: pd.DataFrame, interaction: pd.DataFrame, factors: pd.DataFrame
) -> pd.DataFrame:
    """The word scores of the kept dimensions on both measures, one row a core word.

    Scores have a mean of zero and unit length, as in the article: a learner's weight times
    the dimension's size times a word's score is that dimension's part of the interaction
    effect. Beside them, each word's overall difficulty: its mean over learners and runs.
    """
    import pandas as pd

    labels = sorted(interaction["word"].unique())
    # Eight decimals: a score is about 0.01 in size and a file is read by eye as well.
    out: dict[str, Any] = {"word": labels}
    for scale, label in MEASURES.items():
        stem = label.lower().replace(" ", "_")
        cells = interaction[interaction["scale"] == scale]
        out[f"{stem}_mean"] = cells.groupby("word")["cell_mean"].mean().loc[labels].to_numpy()
        scores = _oriented(loadings, factors, scale, "word", labels)
        for k in range(_KEPT):
            out[f"{stem}_dimension_{k + 1}"] = scores[:, k]
    return pd.DataFrame(out).round(8)


def learner_weights_and_sizes(
    loadings: pd.DataFrame, spectrum: pd.DataFrame, factors: pd.DataFrame
) -> pd.DataFrame:
    """The other half of `word_scores`: each kept dimension's size and eight learner weights."""
    import pandas as pd

    rows = []
    for scale, label in MEASURES.items():
        weights = _oriented(loadings, factors, scale, "learner", factors.index)
        sizes = spectrum[spectrum["scale"] == scale].set_index("component")["singular_value"]
        for k in range(_KEPT):
            mine = dict(zip(map(learner_label, factors.index), weights[:, k], strict=True))
            rows.append({"measure": label, "dimension": k + 1, "size": sizes[k + 1], **mine})
    return pd.DataFrame(rows).round(8)


# --------------------------------------------------------------------------
# All of them
# --------------------------------------------------------------------------

#: The printed tables, in the order the supplement gives them. Each is a file of this name.
TABLES: Final[tuple[str, ...]] = (
    "settings",
    "word_selection",
    "background_selection",
    "presentations",
    "characteristics",
    "groups_of_runs",
    "testing_occasions",
    "definitions",
    "withheld_words",
    "simulated_dimensions",
    "simulated_correlation",
    "analysis_of_variance",
    "dimensions",
    "learner_weights",
    "contrasts",
    "word_side",
    "exposure",
)


def tables(
    stage: Mapping[str, pd.DataFrame],
    notes: Mapping[str, Any],
    cfg: RootConfig,
    factors: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Every printed table but `definitions`, which needs the runs themselves.

    `stage` maps a derived table's name to its frame, `notes` are the notes of the `words`
    sidecar and `factors` is `lexlearn.design.learner_features`.

    `LexlearnError` when the design varies other options than the study's three.
    """
    if set(factors.columns) != set(_FACTORS):
        raise LexlearnError(
            f"the supplement describes learners that differ in {', '.join(_FACTORS)}. These "
            f"differ in {', '.join(factors.columns) or 'nothing'}"
        )
    arrays = {
        scale: variance.load_array(stage["acquisition"], stage["runs"], scale) for scale in MEASURES
    }
    return {
        "settings": settings(cfg),
        "word_selection": word_selection(notes),
        "background_selection": background_selection(notes),
        "presentations": presentations(stage["words"]),
        "characteristics": characteristics(stage["words"]),
        "groups_of_runs": groups_of_runs(stage["pilot"], list(factors.index)),
        "testing_occasions": testing_occasions(cfg),
        "withheld_words": withheld_words(stage["runs"]),
        "simulated_dimensions": simulated_dimensions(stage["recovery"]),
        "simulated_correlation": simulated_correlation(stage["recovery"]),
        "analysis_of_variance": analysis_of_variance(arrays),
        "dimensions": dimensions(stage["spectrum"]),
        "learner_weights": learner_weights(stage["loadings"], factors),
        "contrasts": contrasts(arrays, factors, cfg.analysis.n_splits, cfg.analysis.seed),
        "word_side": word_side(
            stage["loadings"],
            stage["naming"],
            stage["words"],
            stage["interaction"],
            stage["summary"],
            factors,
        ),
        "exposure": exposure(stage["summary"]),
    }
