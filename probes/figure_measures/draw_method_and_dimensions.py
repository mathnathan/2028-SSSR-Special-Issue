"""Figure 1 redrawn in the article's words, and a schematic of what a dimension is.

Scratch. Figure 1's drawing is `lexlearn.figures.method` as it stands on the branch
`article-figure-names` (pull request 12), copied here with new labels only: "training
runs" for seeds, "learner and word means" for pace and difficulty, "chance" for noise.
When the wording is settled the labels go into that function.

Neither figure draws data. The small tables are shaded for the eye. In the dimensions
figure the table on the left IS the sum of the two tables on the right (asserted below),
so the picture is an honest picture of the arithmetic.

Run: uv run --no-sync python probes/figure_measures/draw_method_and_dimensions.py
Writes: data/derived/figures/figure1_method.{eps,png}, figure_dimensions.{eps,png}
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

INK, TINT, PALE = "#222222", "#9a9a9a", "#dedede"
FOLDER = Path(__file__).resolve().parents[2] / "data" / "derived" / "figures"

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


def _grid(axes: Any, x: float, y: float, shade: list[list[str]], cell: float) -> None:
    rows = len(shade)
    for i, row in enumerate(shade):
        for j, colour in enumerate(row):
            corner = (x + j * cell, y + (rows - 1 - i) * cell)
            axes.add_patch(Rectangle(corner, cell, cell, fc=colour, ec=INK, lw=0.4))


def _arrow(axes: Any, start: tuple[float, float], end: tuple[float, float]) -> None:
    axes.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "lw": 0.8, "color": INK})


def method() -> plt.Figure:
    figure, axes = plt.subplots(figsize=(7.0, 3.1))
    axes.set_xlim(0, 104)
    axes.set_ylim(-3, 45)
    axes.axis("off")
    rng = np.random.default_rng(0)
    cell = 2.2

    def shades(kind: str) -> list[list[str]]:
        levels = {"data": (0.35, 0.9), "signal": (0.25, 0.95), "noise": (0.75, 0.95)}[kind]
        return [[str(round(rng.uniform(*levels), 2)) for _ in range(6)] for _ in range(4)]

    def label(x: float, y: float, text: str, **style: Any) -> None:
        axes.text(x, y, text, ha="center", va="center", color=INK, **style)

    top = 28.0
    for layer in range(4, -1, -1):
        _grid(axes, 4 + 0.9 * layer, top + 0.9 * layer, shades("data"), cell)
    label(12.5, top - 3.4, "8 learners × 6,309 words\n× 48 training runs", size=7)
    label(12.5, top + 14.3, "Acquisition points, $A$", weight="bold")
    _arrow(axes, (23.5, top + 5), (37.5, top + 5))
    label(30.5, top + 7.8, "mean over\ntraining runs", size=7)
    _grid(axes, 39, top, shades("data"), cell)
    label(45.6, top + 14.3, "Cell means, $\\bar{A}$", weight="bold")
    label(45.6, top - 3.4, "systematic effects\n+ averaged chance", size=7)
    _arrow(axes, (53.5, top + 5), (71.5, top + 5))
    label(62.5, top + 7.8, "remove learner\nand word means", size=7)
    _grid(axes, 73, top, shades("signal"), cell)
    label(79.6, top + 14.3, "Interaction effects, $\\hat{H}$", weight="bold")
    label(79.6, top - 3.4, "interaction\n+ averaged chance", size=7)

    bottom = 4.5
    half = cell * 6 + 1.6
    for k, name in enumerate(("random half 1", "random half 2")):
        for layer in range(1, -1, -1):
            _grid(axes, 4 + k * half + 0.7 * layer, bottom + 0.7 * layer, shades("data"), cell * 0.55)
        label(4 + k * half + 4.2, bottom - 2.3, name, size=7)
    label(12.5, bottom + 11.4, "One random split of each\nlearner's training runs", weight="bold")
    _arrow(axes, (33.5, bottom + 3), (37.5, bottom + 3))
    _grid(axes, 39, bottom - 1.2, shades("noise"), cell)
    label(45.6, bottom + 11.4, "Half the difference\nbetween the halves", weight="bold")
    label(45.6, bottom - 4.6, "systematic effects cancel,\nchance stays", size=7)
    _arrow(axes, (53.5, bottom + 3), (71.5, bottom + 3))
    label(62.5, bottom + 5.8, "remove learner\nand word means", size=7)
    _grid(axes, 73, bottom - 1.2, shades("noise"), cell)
    label(79.6, bottom + 10.4, "Chance alone, $N$", weight="bold")
    label(79.6, bottom - 4.6, "repeated for\n1,000 random splits", size=7)

    axes.annotate(
        "",
        xy=(97.5, bottom + 4.5),
        xytext=(97.5, top + 3.5),
        arrowprops={"arrowstyle": "<|-|>", "lw": 0.8, "color": INK},
    )
    axes.plot([88.5, 97.5], [top + 3.5, top + 3.5], color=INK, lw=0.8)
    axes.plot([88.5, 97.5], [bottom + 4.5, bottom + 4.5], color=INK, lw=0.8)
    axes.text(99, (top + bottom) / 2 + 4, "compare", rotation=90, ha="left", va="center", size=7)
    return figure


# What a dimension is. Eight learners in the order of the learner-weights figure: four
# trained on the core words alone, then the same four with background words. Twelve words.
LEARNERS = ("E2 D2", "E2 D4", "E4 D2", "E4 D4") * 2
BACKGROUND = np.array([-1, -1, -1, -1, 1, 1, 1, 1], dtype=float)
ENCODER = np.array([-1, -1, 1, 1, -1, -1, 1, 1], dtype=float)
SCORES_1 = np.array([1.0, 0.9, 0.7, 0.6, 0.3, 0.1, -0.1, -0.3, -0.6, -0.7, -0.9, -1.0])
SCORES_2 = np.array([-0.5, 0.7, -0.8, 0.4, 0.9, -0.6, 0.6, -0.9, 0.3, 0.8, -0.4, -0.5])
SIZE_1, SIZE_2 = 1.0, 0.6


def dimensions() -> plt.Figure:
    first = SIZE_1 * np.outer(BACKGROUND, SCORES_1)
    second = SIZE_2 * np.outer(ENCODER, SCORES_2)
    table = first + second
    assert np.allclose(table.sum(axis=0), 0) and abs(BACKGROUND @ ENCODER) < 1e-12
    limit = np.abs(table).max()

    figure = plt.figure(figsize=(7.0, 2.75))
    outer = figure.add_gridspec(1, 3, width_ratios=[1.0, 1.18, 1.18], wspace=0.34, left=0.085, right=0.985, top=0.80, bottom=0.2)

    def draw_table(axes: Any, values: np.ndarray) -> None:
        # interpolation="none": a vector file then holds the 8 x 12 cells, not a resampled picture
        axes.imshow(values, cmap="Greys", vmin=-limit * 1.25, vmax=limit * 1.25, aspect="auto",
                    interpolation="none")
        rows, cols = values.shape
        for edge in np.arange(-0.5, cols, 1):
            axes.axvline(edge, color=INK, lw=0.3)
        for edge in np.arange(-0.5, rows, 1):
            axes.axhline(edge, color=INK, lw=0.3)
        axes.axhline(3.5, color=INK, lw=1.2)
        axes.set_xticks([])
        axes.set_yticks([])
        for side in ("top", "right", "left", "bottom"):
            axes.spines[side].set_visible(True)
            axes.spines[side].set_linewidth(0.6)

    # The table of interaction effects.
    inner = outer[0].subgridspec(2, 1, height_ratios=[0.34, 1.0], hspace=0.08)
    table_axes = figure.add_subplot(inner[1])
    draw_table(table_axes, table)
    table_axes.set_yticks(range(8), LEARNERS, fontsize=6)
    table_axes.tick_params(axis="y", length=0, pad=2)
    table_axes.set_xlabel("twelve words", labelpad=3, fontsize=7)
    table_axes.set_title("Interaction effects", fontweight="bold", fontsize=8, pad=30)
    table_axes.text(-0.30, 0.75, "core words\nonly", transform=table_axes.transAxes, ha="center", va="center", rotation=90, fontsize=6)
    table_axes.text(-0.30, 0.25, "with back-\nground words", transform=table_axes.transAxes, ha="center", va="center", rotation=90, fontsize=6)

    pieces = (
        (outer[1], first, BACKGROUND * SIZE_1, SCORES_1, "Dimension 1", "sets learners with background\nwords against those without", "="),
        (outer[2], second, ENCODER * SIZE_2, SCORES_2, "Dimension 2", "sets four-layer encoders\nagainst two-layer encoders", "+"),
    )
    for cell, values, weights, scores, title, note, sign in pieces:
        inner = cell.subgridspec(2, 2, height_ratios=[0.34, 1.0], width_ratios=[0.2, 1.0], hspace=0.08, wspace=0.06)
        piece = figure.add_subplot(inner[1, 1])
        draw_table(piece, values)
        piece.set_xlabel(note, labelpad=3, fontsize=7)

        left = figure.add_subplot(inner[1, 0], sharey=piece)
        left.barh(range(8), weights, color=TINT, edgecolor=INK, lw=0.4, height=0.72)
        left.axvline(0, color=INK, lw=0.5)
        left.set_xlim(-1.25, 1.25)
        left.axis("off")

        above = figure.add_subplot(inner[0, 1], sharex=piece)
        above.bar(range(12), scores, color=TINT, edgecolor=INK, lw=0.4, width=0.72)
        above.axhline(0, color=INK, lw=0.5)
        above.set_ylim(-1.25, 1.25)
        above.axis("off")
        above.set_title(title, fontweight="bold", fontsize=8, pad=3)

        box = piece.get_position()
        figure.text(left.get_position().x0 - 0.022, box.y0 + box.height / 2, sign, ha="center", va="center", fontsize=13)
        if title == "Dimension 1":
            figure.text(left.get_position().x0 + 0.004, box.y0 - 0.035, "learner\nweights", ha="center", va="top", fontsize=6, fontstyle="italic")
            figure.text(box.x1 + 0.004, above.get_position().y0 + 0.055, "word\nscores", ha="left", va="center", fontsize=6, fontstyle="italic")
    return figure


if __name__ == "__main__":
    FOLDER.mkdir(parents=True, exist_ok=True)
    for stem, picture in (("figure1_method", method()), ("figure_dimensions", dimensions())):
        for suffix in ("eps", "png"):
            path = FOLDER / f"{stem}.{suffix}"
            picture.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
            print(path)
