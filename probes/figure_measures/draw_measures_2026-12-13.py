"""A schematic of the article's two measures of acquisition. It draws no data.

Scratch: the design is tried here before it is added to `lexlearn.figures` (which lives on
the `article-verbs` line of branches, pull requests 10 to 12). Type, inks and file formats
are copied from that module so the picture sits beside the other three.

Panel A's acquisition point is not placed by hand: it is `lexlearn.acquisition.acquisition_point`
of the drawn record, so the picture cannot disagree with the definition.

Run: uv run --no-sync python probes/figure_measures/draw_measures.py
Writes: data/derived/figures/figure_measures.eps and .png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from lexlearn.acquisition import acquisition_point

INK, TINT, PALE = "#222222", "#9a9a9a", "#dedede"
FOLDER = Path(__file__).resolve().parents[2] / "data" / "derived" / "figures"
STEM = "figure_measures"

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

# Panel A: one word in one training run. Stretches read incorrectly, as (start, end).
START, END = 0.0, 10.0
WRONG = [(0.0, 4.6), (6.2, 7.0), (8.4, 8.8)]


def drawn_acquisition_point() -> float:
    grid = np.linspace(START, END, 2001)
    wrong = np.zeros(grid.shape, dtype=bool)
    for a, b in WRONG:
        wrong |= (grid >= a) & (grid < b)
    return float(acquisition_point(~wrong, grid))


def panel_record(axes: plt.Axes) -> None:
    point = drawn_acquisition_point()
    total_wrong = sum(b - a for a, b in WRONG)
    assert abs(point - (START + total_wrong)) < 0.01, (point, total_wrong)

    top, bottom, height = 1.25, 0.0, 0.5
    for y in (top, bottom):
        axes.add_patch(Rectangle((START, y), END - START, height, fc="white", ec=INK, lw=0.6))
    for a, b in WRONG:
        axes.add_patch(Rectangle((a, top), b - a, height, fc=TINT, ec=INK, lw=0.6))
    axes.add_patch(Rectangle((START, bottom), total_wrong, height, fc=TINT, ec=INK, lw=0.6))

    first = WRONG[0][1]
    axes.annotate(
        "first correct reading",
        xy=(first, top + height),
        xytext=(first, top + height + 0.42),
        ha="center",
        va="bottom",
        arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": INK},
    )
    lapses = (WRONG[1][0] + WRONG[2][1]) / 2
    axes.text(lapses, top + height + 0.42, "later lapses", ha="center", va="bottom")
    for a, b in WRONG[1:]:
        axes.annotate(
            "",
            xy=((a + b) / 2, top + height),
            xytext=(lapses, top + height + 0.40),
            arrowprops={"arrowstyle": "-", "lw": 0.5, "color": INK},
        )
    axes.plot([point, point], [bottom, top + height], color=INK, lw=0.8, ls=(0, (3, 2)))
    axes.annotate(
        "acquisition point",
        xy=(point, bottom),
        xytext=(point, bottom - 0.42),
        ha="center",
        va="top",
        fontweight="bold",
        arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": INK},
    )
    axes.text(START - 0.15, top + height / 2, "One word in one\ntraining run", ha="right", va="center")
    axes.text(
        START - 0.15, bottom + height / 2, "Incorrect stretches\nplaced end to end", ha="right", va="center"
    )
    axes.annotate(
        "",
        xy=(END, -1.05),
        xytext=(START, -1.05),
        arrowprops={"arrowstyle": "-|>", "lw": 0.6, "color": INK},
    )
    axes.text((START + END) / 2, -1.2, "Training experience (logarithmic scale)", ha="center", va="top")
    axes.legend(
        handles=[
            Patch(fc=TINT, ec=INK, lw=0.6, label="read incorrectly"),
            Patch(fc="white", ec=INK, lw=0.6, label="read correctly"),
        ],
        loc="center left",
        bbox_to_anchor=(1.0, 0.62),
        frameon=False,
        handlelength=1.4,
    )
    axes.set_xlim(START - 0.05, END + 0.05)
    axes.set_ylim(-1.6, 2.6)
    axes.axis("off")


# Panels B and C: six words for two learners. The second learner is slow at first and
# catches up: its delay shrinks from the first word acquired to the last. Word 4 is the one
# word that is also later for it in its own right, so it changes places with word 5.
STEADY = np.array([2.0, 3.4, 4.8, 6.2, 7.6, 9.0])
DELAY = 2.6 * (STEADY.max() - STEADY) / (STEADY.max() - STEADY.min())
CATCHES_UP = STEADY + DELAY
MOVED = 3
CATCHES_UP[MOVED] += 1.32
LEARNERS = ("Steady\nlearner", "Slow at first,\nthen catches up")


def relative(points: np.ndarray) -> np.ndarray:
    return (points.argsort().argsort() + 1) / points.size


def panel_pair(
    axes: plt.Axes, left: np.ndarray, right: np.ndarray, label: str, notes: dict[int, str] | None = None
) -> None:
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        moved = i == MOVED
        axes.plot(
            [0, 1],
            [a, b],
            color=INK if moved else TINT,
            lw=1.4 if moved else 0.9,
            marker="o",
            ms=4.5,
            mfc=INK if moved else "white",
            mec=INK,
            mew=0.7,
            zorder=3 if moved else 2,
        )
        axes.text(-0.07, a, f"word {i + 1}", ha="right", va="center")
    axes.set_xlim(-0.62, 1.75)
    axes.set_xticks([0, 1], LEARNERS)
    axes.tick_params(axis="x", length=0, pad=4)
    axes.set_yticks([])
    axes.set_ylabel(f"{label}  (later \u2192)")
    axes.spines["bottom"].set_visible(False)
    if notes:
        for i, note in notes.items():
            axes.text(1.09, right[i], note, ha="left", va="center", fontstyle="italic")


def draw() -> plt.Figure:
    figure = plt.figure(figsize=(6.8, 4.6))
    grid = figure.add_gridspec(2, 2, height_ratios=[1.0, 1.55], hspace=0.28, wspace=0.30)
    record = figure.add_subplot(grid[0, :])
    points = figure.add_subplot(grid[1, 0])
    ranks = figure.add_subplot(grid[1, 1])

    panel_record(record)
    panel_pair(points, STEADY, CATCHES_UP, "Acquisition point", {0: "delayed most", 5: "not delayed"})
    panel_pair(ranks, relative(STEADY), relative(CATCHES_UP), "Relative acquisition point")
    pad = 0.09
    ranks.set_ylim(relative(STEADY).min() - pad, 1 + pad)

    for axes, letter, x in ((record, "A", -0.215), (points, "B", -0.16), (ranks, "C", -0.16)):
        axes.text(x, 1.04, letter, transform=axes.transAxes, fontsize=10, fontweight="bold", va="bottom")
    return figure


if __name__ == "__main__":
    picture = draw()
    FOLDER.mkdir(parents=True, exist_ok=True)
    for suffix in ("eps", "png"):
        path = FOLDER / f"{STEM}.{suffix}"
        picture.savefig(path, dpi=600, bbox_inches="tight", pad_inches=0.03)
        print(path)
    print("acquisition point drawn at", round(drawn_acquisition_point(), 3))
    print("steady", STEADY, "catches up", CATCHES_UP.round(2))
    print("relative", relative(STEADY).round(3), relative(CATCHES_UP).round(3))
