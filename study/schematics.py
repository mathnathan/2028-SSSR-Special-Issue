"""The figures that show an idea and no data: Figures 1 to 3, S1, and S2."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

INK, TINT, PALE = "#222222", "#9a9a9a", "#dedede"
_DARK, _LIGHT = "#8c8c8c", "#d0d0d0"


def _blank(size: tuple[float, float], x: tuple, y: tuple, **options) -> tuple[plt.Figure, Any]:
    figure = plt.figure(figsize=size)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=x, ylim=y, **options)
    axes.axis("off")
    return figure, axes


# Figure 1


def _cells(axes: Any, x: float, y: float, shades: np.ndarray, size: float) -> None:
    for i, row in enumerate(shades[::-1]):
        for j, shade in enumerate(row):
            corner = (x + j * size, y + i * size)
            axes.add_patch(Rectangle(corner, size, size, fc=str(shade), ec=INK, lw=0.4))


def design() -> plt.Figure:
    figure, axes = plt.subplots(figsize=(7.0, 3.1))
    axes.set(xlim=(0, 104), ylim=(-3, 45))
    axes.axis("off")
    rng = np.random.default_rng(0)
    size = 2.2
    between = {"data": (0.35, 0.9), "effects": (0.25, 0.95), "chance": (0.75, 0.95)}

    def table(x: float, y: float, kind: str, size: float = size) -> None:
        _cells(axes, x, y, rng.uniform(*between[kind], (4, 6)).round(2), size)

    def text(x: float, y: float, words: str, **style) -> None:
        axes.text(x, y, words, ha="center", va="center", color=INK, **style)

    def title(x: float, y: float, words: str) -> None:
        text(x, y, words, weight="bold")

    def note(x: float, y: float, words: str) -> None:
        text(x, y, words, size=7)

    def arrow(x0: float, x1: float, y: float) -> None:
        look = {"arrowstyle": "-|>", "lw": 0.8, "color": INK}
        axes.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=look)

    top = 28.0
    for layer in range(4, -1, -1):
        table(4 + 0.9 * layer, top + 0.9 * layer, "data")
    note(12.5, top - 3.4, "8 learners × 6,309 words\n× 48 training runs")
    title(12.5, top + 14.3, "Acquisition points, $A$")
    arrow(23.5, 37.5, top + 5)
    note(30.5, top + 7.8, "mean over\ntraining runs")
    table(39, top, "data")
    title(45.6, top + 14.3, "Cell means, $\\bar{A}$")
    note(45.6, top - 3.4, "systematic effects\n+ averaged chance")
    arrow(53.5, 71.5, top + 5)
    note(62.5, top + 7.8, "remove learner\nand word means")
    table(73, top, "effects")
    title(79.6, top + 14.3, "Interaction effects, $\\hat{H}$")
    note(79.6, top - 3.4, "interaction\n+ averaged chance")

    bottom = 4.5
    for k in (0, 1):
        x = 4 + k * (6 * size + 1.6)
        for layer in (1, 0):
            table(x + 0.7 * layer, bottom + 0.7 * layer, "data", size * 0.55)
        note(x + 4.2, bottom - 2.3, f"random half {k + 1}")
    title(12.5, bottom + 11.4, "One random split of each\nlearner's training runs")
    arrow(33.5, 37.5, bottom + 3)
    table(39, bottom - 1.2, "chance")
    title(45.6, bottom + 11.4, "Half the difference\nbetween the halves")
    note(45.6, bottom - 4.6, "systematic effects cancel,\nchance stays")
    arrow(53.5, 71.5, bottom + 3)
    note(62.5, bottom + 5.8, "remove learner\nand word means")
    table(73, bottom - 1.2, "chance")
    title(79.6, bottom + 10.4, "Chance alone, $N$")
    note(79.6, bottom - 4.6, "repeated for\n1,000 random splits")

    ends = (97.5, bottom + 4.5), (97.5, top + 3.5)
    look = {"arrowstyle": "<|-|>", "lw": 0.8, "color": INK}
    axes.annotate("", xy=ends[0], xytext=ends[1], arrowprops=look)
    for x, y in ends:
        axes.plot([88.5, x], [y, y], color=INK, lw=0.8)
    middle = (top + bottom) / 2 + 4
    axes.text(99, middle, "compare", rotation=90, ha="left", va="center", size=7)
    return figure


# Figure 2, laid out on a page of 2048 by 1089 units with the origin at the top left

_STEADY = (972, 881, 790, 700, 609, 518)
_RATE_ALONE = tuple(518 + (y - 518) * 0.7 for y in _STEADY)
_CATCHES_UP = (*_RATE_ALONE[:3], 550, *_RATE_ALONE[4:])
_PLACES = (951, 869, 786, 704, 622, 539)
_PLACES_AFTER = (951, 869, 786, 622, 704, 539)


def measures() -> plt.Figure:
    # Drawn at 20.48 inches and brought to the width of a page when it is placed in the article.
    figure, axes = _blank((20.48, 10.89), (0, 2048), (1089, 0))
    points = 14.35

    def text(x: float, y: float, words: str, **style) -> None:
        look = {"ha": "center", "va": "center", "color": "black", "fontsize": points * 1.45}
        axes.text(x, y, words, **look | style)

    def line(x: Sequence[float], y: Sequence[float], style: str = "-", **look) -> None:
        axes.plot(x, y, style, **{"color": INK, "lw": 1.6} | look)

    def bar(top: float, stretches: Sequence[tuple[float, float, bool]]) -> None:
        for left, right, wrong in stretches:
            color = "#999999" if wrong else "white"
            size = right - left, 38
            axes.add_patch(Rectangle((left, top), *size, lw=1.6, ec=INK, fc=color))

    text(22, 24, "A", weight="bold", fontsize=points * 1.85)
    edges = (315, 951, 1172, 1283, 1476, 1531, 1697)
    bar(123, [(a, b, i % 2 == 0) for i, (a, b) in enumerate(zip(edges, edges[1:], strict=False))])
    bar(219, [(315, 1116, True), (1116, 1697, False)])
    text(294, 141, "One word in one\ntraining run", ha="right")
    text(294, 237, "Incorrect stretches\nplaced end to end", ha="right")
    text(951, 74, "first correct reading")
    line([951], [106], "v", ms=9)
    text(1351, 74, "later lapses")
    line([1345, 1234], [94, 121], lw=1.3)
    line([1358, 1497], [94, 121], lw=1.3)
    line([1116, 1116], [124, 256], "--", lw=1.8)
    line([1116], [273], "^", ms=9)
    text(1116, 302, "acquisition point", weight="bold")
    look = {"arrowstyle": "-|>", "color": INK, "lw": 1.6, "mutation_scale": 18}
    axes.annotate("", (1692, 338), (320, 338), arrowprops=look)
    text(1006, 363, "Training experience (logarithmic scale)")
    for y, color, words in ((156, "#999999", "read incorrectly"), (200, "white", "read correctly")):
        axes.add_patch(Rectangle((1731, y - 11), 41, 21, lw=1.6, ec=INK, fc=color))
        text(1796, y, words, ha="left")

    def panel(
        left: float,
        letter: str,
        title: str,
        steady: Sequence[float],
        slow: Sequence[float],
        nudge: Sequence[float] = (0,) * 6,
    ) -> None:
        text(left - 83, 454, letter, weight="bold", fontsize=points * 1.85)
        line([left, left], [494, 996], lw=1.8, color="black")
        text(left - 31, 745, title, rotation=90)
        for i in (0, 1, 2, 4, 5, 3):
            harder = i == 3
            look = {"color": INK, "lw": 4.4, "mfc": INK, "zorder": 3}
            if not harder:
                look = {"color": "#999999", "lw": 2.6, "mfc": "white", "zorder": 2}
            ends = [steady[i], slow[i]]
            line([left + 159, left + 415], ends, "-o", ms=11.5, mec=INK, mew=1.8, **look)
            weight = "bold" if harder else "normal"
            text(left + 140, ends[0], f"word {i + 1}", ha="right", weight=weight)
            text(left + 437, ends[1] + nudge[i], f"word {i + 1}", ha="left", weight=weight)
        text(left + 159, 1043, "Steady\nlearner")
        text(left + 415, 1043, "Slow at first,\nthen catches up")

    def bracket(x: float, top: float, bottom: float, words: str) -> None:
        line([x, x + 12, x + 12, x], [top, top, bottom, bottom])
        text(x + 28, (top + bottom) / 2, words, ha="left", style="italic")

    left = 108
    title = "Acquisition point  (later →)"
    panel(left, "B", title, _STEADY, _CATCHES_UP, (0, 0, 0, -1, 3, -5))
    line([left + 159, left + 415], [_STEADY[3], _RATE_ALONE[3]], "--", lw=1.8, zorder=1)
    line([left + 415], [_RATE_ALONE[3]], "o", ms=11.5, mfc="white", mew=1.8, zorder=4)
    text(left + 437, _RATE_ALONE[3], "word 4 from pace alone", ha="left", style="italic")
    text(left + 568, 549, "harder for\nthis learner", ha="left", style="italic")
    bracket(left + 556, _RATE_ALONE[2] - 12, _RATE_ALONE[0] + 12, "delayed by\nslow start")

    left = 1097
    panel(left, "C", "Relative acquisition point  (later →)", _PLACES, _PLACES_AFTER)
    text(left + 568, 622, "real difference\nremains", ha="left", style="italic")
    bracket(left + 556, _PLACES[2] - 12, _PLACES[0] + 12, "effect of pace\nremoved")
    return figure


# Figure 3. The table on the left is the sum of the two on the right.

_LEARNERS = ("E2 D2", "E2 D4", "E4 D2", "E4 D4") * 2
_BACKGROUND = np.repeat([-1.0, 1.0], 4)
_ENCODER = np.tile([-0.6, -0.6, 0.6, 0.6], 2)
_SCORES_1 = np.array([1.0, 0.9, 0.7, 0.6, 0.3, 0.1, -0.1, -0.3, -0.6, -0.7, -0.9, -1.0])
_SCORES_2 = np.array([-0.5, 0.7, -0.8, 0.4, 0.9, -0.6, 0.6, -0.9, 0.3, 0.8, -0.4, -0.5])


def _shaded(axes: Any, values: np.ndarray, limit: float) -> None:
    # With another interpolation an EPS file would hold a resampled picture and not the cells.
    axes.imshow(values, cmap="Greys", vmin=-limit, vmax=limit, aspect="auto", interpolation="none")
    rows, columns = values.shape
    for edge in np.arange(-0.5, columns):
        axes.axvline(edge, color=INK, lw=0.3)
    for edge in np.arange(-0.5, rows):
        axes.axhline(edge, color=INK, lw=0.3)
    axes.axhline(rows / 2 - 0.5, color=INK, lw=1.2)
    axes.set(xticks=[], yticks=[])
    axes.spines[:].set_visible(True)


def dimension() -> plt.Figure:
    pieces = (
        ("Dimension 1", "=", _BACKGROUND, _SCORES_1,
         "sets learners with background\nwords against those without"),
        ("Dimension 2", "+", _ENCODER, _SCORES_2,
         "sets four-layer encoders\nagainst two-layer encoders"),
    )  # fmt: skip
    table = sum(np.outer(weights, scores) for _, _, weights, scores, _ in pieces)
    limit = 1.25 * np.abs(table).max()
    figure = plt.figure(figsize=(7.0, 2.75))
    margins = {"left": 0.085, "right": 0.985, "top": 0.80, "bottom": 0.2}
    outer = figure.add_gridspec(1, 3, width_ratios=[1.0, 1.18, 1.18], wspace=0.34, **margins)
    rows = {"height_ratios": [0.34, 1.0], "hspace": 0.08}

    axes = figure.add_subplot(outer[0].subgridspec(2, 1, **rows)[1])
    _shaded(axes, table, limit)
    axes.set_yticks(range(len(_LEARNERS)), _LEARNERS, fontsize=6)
    axes.tick_params(axis="y", length=0, pad=2)
    axes.set_xlabel("twelve words", labelpad=3, fontsize=7)
    axes.set_title("Interaction effects", fontweight="bold", fontsize=8, pad=30)
    for y, words in ((0.75, "core words\nonly"), (0.25, "with back-\nground words")):
        place = {"transform": axes.transAxes, "ha": "center", "va": "center"}
        axes.text(-0.30, y, words, rotation=90, fontsize=6, **place)

    for cell, (title, sign, weights, scores, note) in zip(
        (outer[1], outer[2]), pieces, strict=True
    ):
        inner = cell.subgridspec(2, 2, width_ratios=[0.2, 1.0], wspace=0.06, **rows)
        axes = figure.add_subplot(inner[1, 1])
        _shaded(axes, np.outer(weights, scores), limit)
        axes.set_xlabel(note, labelpad=3, fontsize=7)
        bars = {"color": TINT, "edgecolor": INK, "lw": 0.4}

        beside = figure.add_subplot(inner[1, 0], sharey=axes)
        beside.barh(range(len(weights)), weights, height=0.72, **bars)
        beside.axvline(0, color=INK, lw=0.5)
        beside.set_xlim(-1.25, 1.25)
        beside.axis("off")

        above = figure.add_subplot(inner[0, 1], sharex=axes)
        above.bar(range(len(scores)), scores, width=0.72, **bars)
        above.axhline(0, color=INK, lw=0.5)
        above.set_ylim(-1.25, 1.25)
        above.axis("off")
        above.set_title(title, fontweight="bold", fontsize=8, pad=3)

        box, x = axes.get_position(), beside.get_position().x0
        middle = box.y0 + box.height / 2
        figure.text(x - 0.022, middle, sign, ha="center", va="center", fontsize=13)
        if sign == "=":
            small = {"fontsize": 6, "fontstyle": "italic"}
            place = x + 0.004, box.y0 - 0.035
            figure.text(*place, "learner\nweights", ha="center", va="top", **small)
            place = box.x1 + 0.004, above.get_position().y0 + 0.055
            figure.text(*place, "word\nscores", ha="left", va="center", **small)
    return figure


# Figure S1

_FEATURE_GROUPS = (
    ("place", 6),
    ("manner", 8),
    ("voicing", 1),
    ("vowel features", 14),
    ("stress", 2),
)
_FEATURES_OF_M = {0, 9, 14}


def pathway() -> plt.Figure:
    figure, axes = _blank((7.5, 3.75), (0, 122), (0, 61))
    font = 8.5
    middle, height = 42.5, 13.0
    title_at, note_at = middle + height / 2 + 1.6, middle - height / 2 - 1.5

    def box(x: float, y: float, w: float, h: float, fill="white", lw=1.0, ls="-") -> None:
        look = {"facecolor": fill, "edgecolor": INK, "linewidth": lw, "linestyle": ls}
        axes.add_patch(Rectangle((x, y), w, h, **look))

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        look = {"arrowstyle": "-|>", "mutation_scale": 9, "shrinkA": 0, "shrinkB": 0}
        axes.add_patch(FancyArrowPatch(start, end, linewidth=1.1, color=INK, **look))

    def title(x: float, words: str) -> None:
        axes.text(x, title_at, words, ha="center", va="bottom", fontsize=font, weight="bold")

    def note(x: float, y: float, words: str, ha="center", va="top") -> None:
        axes.text(x, y, words, ha=ha, va=va, fontsize=font - 0.5, style="italic")

    def tokens(x: float, y: float, labels: Sequence[str], w=3.6) -> float:
        for i, label in enumerate(labels):
            left = x + i * (w + 0.5)
            box(left, y, w, 4.2)
            axes.text(left + w / 2, y + 2.1, label, ha="center", va="center", fontsize=font)
        return x + len(labels) * (w + 0.5) - 0.5

    def component(x: float, w: float, name: str, solid: int, dashed: int, fill: str) -> None:
        box(x, middle - height / 2, w, height, fill=fill)
        title(x + w / 2, name)
        n, bar, gap = solid + dashed, 1.9, 0.95
        first = middle - (n * bar + (n - 1) * gap) / 2
        for i in range(n):
            look = {"fill": _DARK} if i < solid else {"ls": (0, (2.5, 1.8))}
            box(x + 2.0, first + i * (bar + gap), w - 4.0, bar, lw=0.8, **look)

    title(9.5, "Printed word")
    end = tokens(1.5, middle - 2.1, "mint")
    note(9.5, middle - 3.6, "one token\nper letter")
    arrow((end + 1.0, middle), (22.0, middle))
    component(22.0, 21.0, "Orthographic\nencoder", 2, 2, _LIGHT)
    note(32.5, note_at, "2 or 4 layers")
    arrow((43.0, middle), (47.5, middle))
    component(47.5, 13.0, "Mixing\nlayer", 1, 0, "white")
    note(54.0, note_at, "1 layer")
    arrow((60.5, middle), (65.0, middle))
    for i in range(4):
        box(65.0 + i * 2.3, middle - 5.0, 1.5, 10.0, fill=_DARK, lw=0.8)
    title(69.2, "Embedding\nof the word")
    note(69.2, note_at, "4 vectors,\nwhatever the\nword's length")
    arrow((73.9, middle), (78.5, middle))
    component(78.5, 21.0, "Phonological\ndecoder", 2, 2, _LIGHT)
    note(79.0, note_at, "2 or 4 layers", ha="left")
    arrow((99.5, middle), (104.0, middle))
    title(112.0, "Pronunciation")
    tokens(103.9, middle - 2.1, ("m", "ɪ", "n", "t"))
    note(112.0, middle - 3.6, "one phoneme\nat a time")
    end = tokens(78.5, 19.0, ("start", "m", "ɪ", "n"), w=5.6)
    note(end + 1.5, 21.1, "the preceding\nphonemes", ha="left", va="center")
    arrow((95.0, 23.5), (95.0, middle - height / 2))

    y, cell = 3.2, 1.6
    words = "Each phoneme is produced as a pattern of 31 articulatory features"
    axes.text(1.5, y + 7.4, words, ha="left", va="bottom", fontsize=font, weight="bold")
    axes.text(1.5, y + 4.4, "/m/ =", ha="left", va="center", fontsize=font)
    x, feature = 9.0, 0
    for name, n in _FEATURE_GROUPS:
        start = x
        for _ in range(n):
            fill = INK if feature in _FEATURES_OF_M else "white"
            box(x, y + 3.5, cell, cell * 1.15, fill=fill, lw=0.6)
            x, feature = x + cell, feature + 1
        axes.plot([start + 0.15, x - 0.15], [y + 2.7, y + 2.7], color=INK, linewidth=0.7)
        place = {"ha": "center", "va": "top"}
        axes.text((start + x) / 2, y + 2.1, name, fontsize=font - 1.5, **place)
        x += 1.6
    note(x, y + 4.4, "labial, nasal, voiced", ha="left", va="center")
    return figure


# Figure S2. A node is x, y, width, height, kind, and text.

_NODES = {
    "learner": (38, 57, 35, 14, "design", ""),
    "word": (89, 31, 13, 7, "design", "Word  $w$"),
    "weights": (15, 41, 20, 7, "chance", "Starting\nweights"),
    "order": (15, 31, 20, 7, "chance", "Order of\nthe words"),
    "dropout": (15, 21, 20, 7, "chance", "Dropout"),
    "run": (38, 31, 16, 9, "follows", "Training\nrun  $s$"),
    "point": (64, 31, 21, 10, "recorded", "Acquisition point\n$A_{\\theta ws}$"),
    "words met": (18.5, 9, 26, 7.5, "constant", "Different words in\neach training run"),
    "appearance": (43.5, 9, 19, 7.5, "constant", "How a word\nappears"),
    "testing": (64, 9, 17, 7.5, "constant", "Variation\nat testing"),
}
_ARROWS = (
    ("learner", "run"), ("weights", "run"), ("order", "run"), ("dropout", "run"),
    ("run", "point"), ("word", "point"), ("words met", "run"), ("appearance", "run"),
    ("testing", "point"),
)  # fmt: skip
_LOOKS = {
    "design": {"facecolor": "white", "edgecolor": INK, "linewidth": 1.1},
    "chance": {"facecolor": "white", "edgecolor": INK, "linewidth": 2.3},
    "follows": {"facecolor": "white", "edgecolor": INK, "linewidth": 1.0},
    "recorded": {"facecolor": _LIGHT, "edgecolor": INK, "linewidth": 1.0},
    "constant": {
        "facecolor": "white", "edgecolor": _DARK, "linewidth": 1.0, "linestyle": (0, (3, 2)),
    },
}  # fmt: skip
_KEY = (
    (0, "design", "set by the design"),
    (21.5, "chance", "drawn by chance"),
    (42, "follows", "follows from its arrows"),
    (68, "recorded", "recorded"),
    (83, "constant", "held constant"),
)


def _outline_toward(node: tuple, other: tuple) -> np.ndarray:
    """Where the line from one node's center to another's crosses the first one's outline."""
    x, y, w, h, kind, _ = node
    away = np.subtract(other[:2], (x, y)).astype(float)
    scaled = np.abs(away) / (w / 2, h / 2)
    return np.array((x, y)) + away / (scaled.max() if kind == "design" else np.hypot(*scaled))


def sources_of_chance() -> plt.Figure:
    width, height, font = 100, 67, 8.5
    size = (6.5, 6.5 * (height + 9) / (width + 1))
    limits = (-0.5, width + 0.5), (-8, height + 1)
    figure, axes = _blank(size, *limits, aspect="equal")

    def node(x: float, y: float, w: float, h: float, kind: str, text: str) -> None:
        shape = (
            Rectangle((x - w / 2, y - h / 2), w, h, zorder=3, **_LOOKS[kind])
            if kind == "design"
            else Ellipse((x, y), w, h, zorder=3, **_LOOKS[kind])
        )
        axes.add_patch(shape)
        color = "#555555" if kind == "constant" else INK
        place = {"ha": "center", "va": "center", "zorder": 4, "linespacing": 1.15}
        axes.text(x, y, text, fontsize=font, color=color, **place)

    def repeated(x0, y0, x1, y1, text: str, at: tuple[float, float], ha: str) -> None:
        look = {"facecolor": "none", "edgecolor": _DARK, "linewidth": 0.9, "zorder": 1}
        corners = "round,pad=0,rounding_size=1.5"
        axes.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=corners, **look))
        axes.text(*at, text, ha=ha, va="center", fontsize=font - 0.5, style="italic", color=INK)

    repeated(0, 0, 78.5, 66.5, "8 learners", (2, 64), "left")
    repeated(2, 2, 76.5, 47.5, "48 training runs of each learner", (74.5, 45.2), "right")
    repeated(51.5, 17, 100, 42.5, "6,309 core words", (98, 19.3), "right")
    for a, b in _ARROWS:
        constant = _NODES[a][4] == "constant"
        ends = _outline_toward(_NODES[a], _NODES[b]), _outline_toward(_NODES[b], _NODES[a])
        look = {
            "color": _DARK if constant else INK,
            "linestyle": (0, (3, 2)) if constant else "-",
            "linewidth": 1.1,
        }
        shape = {"arrowstyle": "-|>", "mutation_scale": 10, "shrinkA": 0, "shrinkB": 1}
        axes.add_patch(FancyArrowPatch(*ends, zorder=2, **shape, **look))
    for one in _NODES.values():
        node(*one)
    x, y, w, *_ = _NODES["learner"]
    place = {"ha": "center", "va": "center", "zorder": 4}
    axes.text(x, y + 4.3, "Learner  $\\theta$", fontsize=font, **place)
    line = {"color": _DARK, "linewidth": 0.7, "zorder": 4}
    axes.plot([x - w / 2 + 2, x + w / 2 - 2], [y + 2, y + 2], **line)
    for k, factor in enumerate(
        ("encoder depth", "decoder depth", "with or without background words")
    ):
        axes.text(x, y - 0.2 - 2.5 * k, factor, fontsize=font - 1, **place)
    for x, kind, text in _KEY:
        node(x + 2, -5, 3.4, 2.4, kind, "")
        axes.text(x + 4.4, -5, text, ha="left", va="center", fontsize=font - 1)
    return figure
