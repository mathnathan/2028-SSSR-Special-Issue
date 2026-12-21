"""The article's figures, drawn from the tables the verbs wrote.

Three figures, each a function that takes tables and returns a matplotlib figure:

* :func:`method`: a diagram of the design and of one seed split. It draws no data.
* :func:`learners`: the learners' loadings on the leading components, on each clock, with
  the learners in one fixed order so that the design shows as a pattern of signs.
* :func:`consistency`: the exposure contrast against neighbourhood consistency and against
  the change in each word's trained neighbourhood, and each word feature's cosine with the
  leading components taken together.

**A figure draws, a table decides.** Every number the article quotes is a row of a table.
The only arithmetic here is the mean of a contrast over a bin of words, so that a cloud of
6,309 points can be seen as a line. The contrast is the one `lexlearn.summary.contrast`
describes, and the cosines are read from the `summary` table as written.

**Drawn to survive print.** One ink and its tints, so nothing depends on hue: series are
told apart by a filled or an open marker, a solid or a hatched bar.

matplotlib is in the `analysis` dependency group and is imported inside the functions, so
the package imports without it. numpy at import.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from lexlearn import LexlearnError
from lexlearn.summary import EXPOSURE
from lexlearn.words import CONFIRMATORY

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd
    from matplotlib.figure import Figure

__all__ = ["CLOCK_NAMES", "FORMATS", "consistency", "learners", "method", "save"]

#: The looks the figures show, and what the article calls each. `raw` is left out: it is
#: the examples clock on another scale, and the article reads that clock on `log2`.
CLOCK_NAMES: Final[dict[str, str]] = {
    "log2": "Acquisition point",
    "level": "Relative acquisition point",
}

#: File formats every figure is saved in: EPS for the journal, PNG to look at.
FORMATS: Final[tuple[str, ...]] = ("eps", "png")

#: How the article names each word feature and each learner option.
_NAMES: Final[dict[str, str]] = {
    "opc": "Consistency",
    "n_neighbours": "Density",
    "log_freq": "Frequency",
    "length": "Length",
    "background_words": "exposure",
    "encoder_layers": "encoder depth",
    "decoder_layers": "decoder depth",
}

_INK: Final[str] = "#222222"
_TINT: Final[str] = "#9a9a9a"
_PALE: Final[str] = "#dedede"

#: Words to a bin in the binned panels: eight bins, each an eighth of the words shown.
_BINS: Final[int] = 8


def _pyplot() -> Any:
    """matplotlib's pyplot on a backend that needs no display, with the article's type."""
    try:
        import matplotlib as mpl
    except ImportError as error:  # pragma: no cover - depends on the environment
        raise LexlearnError(
            "the figures need matplotlib, which is in the `analysis` dependency group: "
            "`just setup` installs it"
        ) from error
    mpl.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "font.size": 8,
            "axes.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "hatch.linewidth": 0.5,
            "ps.fonttype": 42,
            "pdf.fonttype": 42,
        }
    )
    return plt


def save(figure: Figure, folder: Path, stem: str, formats: Sequence[str] = FORMATS) -> list[Path]:
    """Write one figure to `folder` in every format asked for. Returns the paths written.

    A raster format is written at 600 dots an inch, the journal's bar for greyscale art.
    The folder is made if it is not there.
    """
    folder.mkdir(parents=True, exist_ok=True)
    paths = [folder / f"{stem}.{suffix}" for suffix in formats]
    for path in paths:
        figure.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
    return paths


# --------------------------------------------------------------------------
# Figure 1: the design and one seed split
# --------------------------------------------------------------------------


def _grid(axes: Any, x: float, y: float, shade: Sequence[Sequence[str]], cell: float) -> None:
    """A small table of shaded cells with its lower left corner at `(x, y)`."""
    from matplotlib.patches import Rectangle

    rows = len(shade)
    for i, row in enumerate(shade):
        for j, colour in enumerate(row):
            corner = (x + j * cell, y + (rows - 1 - i) * cell)
            axes.add_patch(Rectangle(corner, cell, cell, fc=colour, ec=_INK, lw=0.4))


def _arrow(axes: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
    axes.annotate(
        "", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": _INK}
    )


def method() -> Figure:
    """The design and the seed-split null as a diagram. No data is drawn.

    Top row: the array of learners by words by seeds, its mean over seeds, and the
    estimated interaction left when the learner and word effects are removed. Bottom row:
    one random split of each learner's seeds into two halves, the half of the difference of
    their means, in which everything the halves share cancels, and the null matrix it
    centres to. The shading of the small tables is for the eye only.
    """
    plt = _pyplot()
    figure, axes = plt.subplots(figsize=(7.0, 3.0))
    axes.set_xlim(0, 104)
    axes.set_ylim(0, 44)
    axes.axis("off")
    rng = np.random.default_rng(0)
    cell = 2.2

    def shades(kind: str) -> list[list[str]]:
        levels = {"data": (0.35, 0.9), "signal": (0.25, 0.95), "noise": (0.75, 0.95)}[kind]
        return [[str(round(rng.uniform(*levels), 2)) for _ in range(6)] for _ in range(4)]

    def label(x: float, y: float, text: str, **style: Any) -> None:
        axes.text(x, y, text, ha="center", va="center", color=_INK, **style)

    # Top row: the array, its seed means, the interaction.
    top = 27.0
    for layer in range(4, -1, -1):
        _grid(axes, 4 + 0.9 * layer, top + 0.9 * layer, shades("data"), cell)
    label(12.5, top - 2.6, "8 learners × 6,309 words × 48 seeds", size=7)
    label(12.5, top + 14.3, "Acquisition points, $A$", weight="bold")
    _arrow(axes, (23.5, top + 5), (37.5, top + 5))
    label(30.5, top + 7.3, "mean over\nseeds", size=7)
    _grid(axes, 39, top, shades("data"), cell)
    label(45.6, top + 14.3, "Cell means, $\\bar{A}$", weight="bold")
    label(45.6, top - 2.6, "signal + averaged noise", size=7)
    _arrow(axes, (53.5, top + 5), (71.5, top + 5))
    label(62.5, top + 7.8, "remove learner pace\nand word difficulty", size=7)
    _grid(axes, 73, top, shades("signal"), cell)
    label(79.6, top + 14.3, "Interaction, $\\hat{H}$", weight="bold")
    label(79.6, top - 2.6, "interaction + averaged noise", size=7)

    # Bottom row: one seed split.
    bottom = 3.5
    half = cell * 6 + 1.6
    for k, name in enumerate(("random half 1", "random half 2")):
        for layer in range(1, -1, -1):
            _grid(
                axes, 4 + k * half + 0.7 * layer, bottom + 0.7 * layer, shades("data"), cell * 0.55
            )
        label(4 + k * half + 4.2, bottom - 2.3, name, size=7)
    label(12.5, bottom + 9.6, "One split of each learner's seeds", weight="bold")
    _arrow(axes, (33.5, bottom + 3), (37.5, bottom + 3))
    _grid(axes, 39, bottom - 1.2, shades("noise"), cell)
    label(45.6, bottom + 11.4, "Half the difference\nof the half means", weight="bold")
    label(45.6, bottom - 3.8, "signal cancels, noise stays", size=7)
    _arrow(axes, (53.5, bottom + 3), (71.5, bottom + 3))
    label(62.5, bottom + 5.8, "remove learner pace\nand word difficulty", size=7)
    _grid(axes, 73, bottom - 1.2, shades("noise"), cell)
    label(79.6, bottom + 11.4, "Null matrix, $N$", weight="bold")
    label(79.6, bottom - 3.8, "noise alone; 1,000 splits", size=7)

    # The comparison that every threshold comes from.
    axes.annotate(
        "",
        xy=(97.5, bottom + 4.5),
        xytext=(97.5, top + 3.5),
        arrowprops={"arrowstyle": "<|-|>", "lw": 0.8, "color": _INK},
    )
    axes.plot([88.5, 97.5], [top + 3.5, top + 3.5], color=_INK, lw=0.8)
    axes.plot([88.5, 97.5], [bottom + 4.5, bottom + 4.5], color=_INK, lw=0.8)
    axes.text(99, (top + bottom) / 2 + 4, "compare", rotation=90, ha="left", va="center", size=7)
    return figure


# --------------------------------------------------------------------------
# Figure 2: the learner side of the leading components
# --------------------------------------------------------------------------


def learners(
    loadings: pd.DataFrame, naming: pd.DataFrame, learner_features: pd.DataFrame
) -> Figure:
    """The learners' loadings on the leading components, a panel a component and a clock.

    `loadings` and `naming` are the tables of those names. `learner_features` is
    `lexlearn.design.learner_features`: one row a configuration, in the design's order, one
    column an option. The components shown are the first `k`, as many as the options.

    The learners stand in the same order in every panel, the design's own, so a component
    that follows one option shows as that option's pattern of signs. Under each panel is
    the option the component lines up with best and that alignment, from the learner rows
    of the `naming` table.

    A component's sign is a convention. Each is drawn with the sign that makes its best
    option's upper level positive, so that one option reads the same way on both clocks.

    `LexlearnError` when no clock kept a component, or one lacks one of the first `k`.
    """
    plt = _pyplot()
    k = learner_features.shape[1]
    names = list(learner_features.index)
    clocks = [scale for scale in CLOCK_NAMES if scale in set(loadings["scale"])]
    if not clocks or not k:
        raise LexlearnError(
            "the loadings table holds no component on either clock, or the design varies no "
            "option: there is no learner side to draw"
        )
    figure, grid = plt.subplots(
        len(clocks), k, figsize=(7.0, 1.75 * len(clocks) + 0.5), sharey="row", squeeze=False
    )
    exposed = (
        learner_features[EXPOSURE].to_numpy() > learner_features[EXPOSURE].min()
        if EXPOSURE in learner_features.columns
        else np.zeros(len(names), dtype=bool)
    )
    for row, scale in enumerate(clocks):
        side = loadings[(loadings["scale"] == scale) & (loadings["side"] == "learner")]
        tested = naming[(naming["scale"] == scale) & (naming["side"] == "learner")]
        for column in range(k):
            axes = grid[row][column]
            component = side[side["component"] == column + 1].set_index("label")["loading"]
            if not set(names) <= set(component.index):
                raise LexlearnError(
                    f"the loadings table holds no component {column + 1} on {scale} for every "
                    "learner: the figure shows the first components, as many as the options"
                )
            values = component.loc[names].to_numpy()
            rows = tested[tested["component"] == column + 1].set_index("feature")["alignment"]
            best = rows.idxmax()
            option = learner_features[best].to_numpy()
            if np.corrcoef(values, option)[0, 1] < 0:
                values = -values
            bars = axes.bar(range(len(names)), values, width=0.72, color=_TINT, ec=_INK, lw=0.5)
            for bar, more in zip(bars, exposed, strict=True):
                if more:
                    bar.set_facecolor(_PALE)
                    bar.set_hatch("////")
            axes.axhline(0, color=_INK, lw=0.6)
            axes.set_xticks(range(len(names)))
            axes.set_xticklabels(
                [_short(name) for name in names] if row == len(clocks) - 1 else [],
                rotation=90,
                fontsize=6.5,
            )
            axes.tick_params(axis="x", length=0)
            axes.set_title(
                f"Component {column + 1}: {_NAMES.get(best, best)}, {rows[best]:.2f}".replace(
                    "0.", "."
                ),
                fontsize=8,
                loc="left",
            )
            if column == 0:
                axes.set_ylabel(f"{CLOCK_NAMES[scale]}\nlearner loading")
    if exposed.any():
        from matplotlib.patches import Patch

        figure.legend(
            handles=[
                Patch(fc=_TINT, ec=_INK, lw=0.5, label="core words only"),
                Patch(fc=_PALE, ec=_INK, lw=0.5, hatch="////", label="core and background words"),
            ],
            loc="lower center",
            ncol=2,
            frameon=False,
            bbox_to_anchor=(0.5, -0.04),
        )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return figure


def _short(name: str) -> str:
    """`e4d2b4174` as `E4 D2`: the depths, which with the bar's fill say which learner."""
    letters = name.split("b")[0]
    return letters.upper().replace("D", " D") if letters[:1] == "e" else name


# --------------------------------------------------------------------------
# Figure 3: the pre-specified link
# --------------------------------------------------------------------------


def _by_sign(x: np.ndarray) -> list[np.ndarray]:
    """The words in five groups by `x`: below zero in two halves, zero, above in two halves.

    For a change that is exactly zero for many words, as the change in a trained
    neighbourhood is. Equal bins of the ranks would cut that pile at places the order of
    the words decides.
    """
    order = np.argsort(x, kind="stable")
    below, above = order[x[order] < 0], order[x[order] > 0]
    groups = [*np.array_split(below, 2), np.flatnonzero(x == 0), *np.array_split(above, 2)]
    return [group for group in groups if len(group) > 1]


def _binned(
    x: np.ndarray, y: np.ndarray, groups: Sequence[np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`y` averaged within groups of the words: :data:`_BINS` equal bins of the words
    ordered by `x`, or the `groups` given.

    Returns each group's mean `x`, its mean `y` and the standard error of that mean. In
    equal bins, words are ranked with ties kept in their given order, so every bin holds
    the same number of words, to within one, however many share a value of `x`.
    """
    if groups is None:
        groups = np.array_split(np.argsort(x, kind="stable"), _BINS)
    centre = np.array([x[group].mean() for group in groups])
    mean = np.array([y[group].mean() for group in groups])
    error = np.array([y[group].std(ddof=1) / np.sqrt(len(group)) for group in groups])
    return centre, mean, error


def consistency(
    interaction: pd.DataFrame,
    words: pd.DataFrame,
    neighbours: pd.DataFrame,
    summary: pd.DataFrame,
    learner_features: pd.DataFrame,
    scale: str = "log2",
) -> Figure:
    """The pre-specified link in three panels.

    A. The exposure contrast of each core word (`lexlearn.summary.contrast`: `H-hat`
       averaged over the learners that read more, minus those that read less) against the
       word's neighbourhood consistency, as means over eight equal bins of the words, with
       one standard error either way. On `scale`, the examples clock by default.
    B. The same contrast against the change in the consistency of the word's trained
       one-edit neighbourhood, over the words `lexlearn.summary.trained_shift` tests: those
       that had a trained neighbour and gained more. Five groups: the words whose
       neighbourhood became more consistent, in two halves, those with no change, and
       those whose neighbourhood became less consistent, in two halves.
    C. The cosine of each word feature with the leading components taken together, on each
       clock, read from the `summary` table.

    The consistency measure is a distance, so in A and B further right is less consistent.

    `LexlearnError` when the design does not vary exposure at two levels, or the
    `neighbours` table lacks one of them.
    """
    plt = _pyplot()
    if EXPOSURE not in learner_features.columns or learner_features[EXPOSURE].nunique() != 2:
        raise LexlearnError(
            "the figure contrasts two levels of exposure, and the design has not two"
        )
    levels = sorted(learner_features[EXPOSURE].unique())
    cells = interaction[interaction["scale"] == scale]
    h = cells.pivot(index="config", columns="word", values="h").loc[learner_features.index]
    upper = learner_features[EXPOSURE].to_numpy() == levels[1]
    table = h.to_numpy()
    difference = table[upper].mean(axis=0) - table[~upper].mean(axis=0)
    core = words[words["role"] == "core"].set_index("word").loc[h.columns]
    feature = core[CONFIRMATORY].to_numpy(dtype=np.float64)
    trained = [neighbours[neighbours[EXPOSURE] == level].set_index("word") for level in levels]
    if any(frame.empty for frame in trained):
        raise LexlearnError("the neighbours table does not hold both levels of exposure")
    before, after = (frame.loc[h.columns] for frame in trained)
    tested = (after["n_trained_1"].to_numpy() > before["n_trained_1"].to_numpy()) & (
        before["n_trained_1"].to_numpy() > 0
    )
    change = (after["opc_trained_1"].to_numpy() - before["opc_trained_1"].to_numpy())[tested]
    unit = "doublings" if scale == "log2" else "share of words" if scale == "level" else "examples"

    figure, (left, middle, right) = plt.subplots(
        1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.05]}
    )
    panels = (
        (
            left,
            feature,
            difference,
            None,
            "Neighborhood consistency\n(sound distance to neighbors)",
        ),
        (
            middle,
            change,
            difference[tested],
            _by_sign(change),
            "Change in consistency of\nthe trained neighborhood",
        ),
    )
    for axes, x, y, groups, name in panels:
        centre, mean, error = _binned(x, y, groups)
        axes.axhline(0, color=_TINT, lw=0.6, ls=(0, (3, 2)))
        axes.errorbar(
            centre,
            mean,
            yerr=error,
            color=_INK,
            marker="o",
            ms=3.5,
            lw=0.9,
            capsize=1.5,
            elinewidth=0.6,
        )
        axes.set_xlabel(name)
    left.set_ylabel(f"Exposure contrast ({unit})")
    left.set_title("A", loc="left", weight="bold")
    middle.set_title("B", loc="left", weight="bold")

    stats = summary.pivot(index="statistic", columns="scale", values="value")
    shown = [name for name in ("length", "n_neighbours", CONFIRMATORY, "log_freq")]
    clocks = [name for name in CLOCK_NAMES if name in stats.columns]
    height = 0.8 / max(len(clocks), 1)
    for k, clock in enumerate(clocks):
        values = [float(stats.loc[f"space_cosine_{name}", clock]) for name in shown]
        places = np.arange(len(shown)) + (k - (len(clocks) - 1) / 2) * height
        right.barh(
            places,
            values,
            height=height * 0.92,
            color=_TINT if k == 0 else _PALE,
            ec=_INK,
            lw=0.5,
            hatch=None if k == 0 else "////",
            label=CLOCK_NAMES[clock],
        )
    right.set_yticks(np.arange(len(shown)))
    right.set_yticklabels([_NAMES[name] for name in shown])
    right.invert_yaxis()
    right.set_xlabel("Alignment with the three\ncomponents together")
    right.set_title("C", loc="left", weight="bold")
    handles, names = right.get_legend_handles_labels()
    figure.legend(
        handles,
        names,
        frameon=False,
        fontsize=7,
        ncol=2,
        loc="lower right",
        bbox_to_anchor=(1.0, -0.01),
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return figure


def make(
    tables: Mapping[str, pd.DataFrame], learner_features: pd.DataFrame, folder: Path
) -> list[Path]:
    """Draw the three figures from the tables and save each in every format of :data:`FORMATS`.

    `tables` maps a table's name to its frame and must hold `interaction`, `loadings`,
    `naming`, `words`, `neighbours` and `summary`. Returns the paths written, in figure
    order. The files are named `figure1_method`, `figure2_learners` and
    `figure3_consistency`.
    """
    plt = _pyplot()
    drawn = (
        ("figure1_method", method()),
        ("figure2_learners", learners(tables["loadings"], tables["naming"], learner_features)),
        (
            "figure3_consistency",
            consistency(
                tables["interaction"],
                tables["words"],
                tables["neighbours"],
                tables["summary"],
                learner_features,
            ),
        ),
    )
    paths: list[Path] = []
    for stem, figure in drawn:
        paths += save(figure, folder, stem)
        plt.close(figure)
    return paths
