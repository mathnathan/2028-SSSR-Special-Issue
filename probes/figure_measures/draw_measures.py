"""Redraw Figure 2, the two measures of acquisition, as a schematic with no data in it.

Panel A is as it was. Two learners differ in pace, and word 4 is also harder for the second of
them. A relative acquisition point is a rank, so word 4 passes word 5 in B and in C alike. What
the measure removes is the uneven delay of the other words, tilted lines in B and flat in C.
The earlier drawing left the reader to find that; this one says it, and marks where word 4
would have fallen from pace alone.

Coordinates are the pixels of the earlier picture (2048 by 1089), so the size is unchanged.

    uv run --no-project --with matplotlib python -I probes/figure_measures/draw_measures.py OUT.png
"""

from __future__ import annotations

import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

WIDTH, HEIGHT = 2048, 1089
INK, GREY = "#222222", "#999999"
SIZE = 7.0 * 2.05  # points at 100 pixels an inch

# Heights of the six words, from word 1 (acquired first) to word 6 (acquired last).
STEADY = (972, 881, 790, 700, 609, 518)
PACE_ALONE = tuple(518 + (y - 518) * 0.7 for y in STEADY)
CATCHES_UP = (*PACE_ALONE[:3], 550, *PACE_ALONE[4:])
PLACES = (951, 869, 786, 704, 622, 539)
PLACES_AFTER = (951, 869, 786, 622, 704, 539)


def main(out: str) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": SIZE * 1.45})
    figure = plt.figure(figsize=(WIDTH / 100, HEIGHT / 100), dpi=200)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    axes.axis("off")

    def text(x, y, words, **style):
        axes.text(x, y, words, **{"ha": "center", "va": "center", "color": "black", **style})

    def panel(x, y, letter):
        text(x, y, letter, weight="bold", fontsize=SIZE * 1.85)

    def bar(top, stretches):
        for left, right, wrong in stretches:
            axes.add_patch(Rectangle((left, top), right - left, 38, lw=1.6, ec=INK,
                                     fc=GREY if wrong else "white"))

    panel(22, 24, "A")
    bar(123, [(315, 951, 1), (951, 1172, 0), (1172, 1283, 1), (1283, 1476, 0),
              (1476, 1531, 1), (1531, 1697, 0)])
    bar(219, [(315, 1116, 1), (1116, 1697, 0)])
    text(294, 141, "One word in one\ntraining run", ha="right")
    text(294, 237, "Incorrect stretches\nplaced end to end", ha="right")
    text(951, 74, "first correct reading")
    axes.plot(951, 106, "v", color=INK, ms=9)
    text(1351, 74, "later lapses")
    axes.plot([1345, 1234], [94, 121], color=INK, lw=1.3)
    axes.plot([1358, 1497], [94, 121], color=INK, lw=1.3)
    axes.plot([1116, 1116], [124, 256], "--", color=INK, lw=1.8)
    axes.plot(1116, 273, "^", color=INK, ms=9)
    text(1116, 302, "acquisition point", weight="bold")
    axes.annotate("", (1692, 338), (320, 338),
                  arrowprops={"arrowstyle": "-|>", "color": INK, "lw": 1.6, "mutation_scale": 18})
    text(1006, 363, "Training experience (logarithmic scale)")
    for y, shade, words in ((156, GREY, "read incorrectly"), (200, "white", "read correctly")):
        axes.add_patch(Rectangle((1731, y - 11), 41, 21, lw=1.6, ec=INK, fc=shade))
        text(1796, y, words, ha="left")

    def lines(left, letter, title, first, second, nudge=(0,) * 6):
        panel(left - 83, 454, letter)
        axes.plot([left, left], [494, 996], color="black", lw=1.8)
        text(left - 31, 745, title, rotation=90)
        for word in (1, 2, 3, 5, 6, 4):
            y1, y2 = first[word - 1], second[word - 1]
            real = word == 4
            axes.plot([left + 159, left + 415], [y1, y2], "-o", color=INK if real else GREY,
                      lw=4.4 if real else 2.6, ms=11.5, mfc=INK if real else "white",
                      mec=INK, mew=1.8, zorder=3 if real else 2)
            weight = "bold" if real else "normal"
            text(left + 140, y1, f"word {word}", ha="right", weight=weight)
            text(left + 437, y2 + nudge[word - 1], f"word {word}", ha="left", weight=weight)
        text(left + 159, 1043, "Steady\nlearner")
        text(left + 415, 1043, "Slow at first,\nthen catches up")

    def bracket(x, top, bottom, words):
        axes.plot([x, x + 12, x + 12, x], [top, top, bottom, bottom], color=INK, lw=1.6)
        text(x + 28, (top + bottom) / 2, words, ha="left", style="italic")

    left = 108
    lines(left, "B", "Acquisition point  (later \u2192)", STEADY, CATCHES_UP, (0, 0, 0, -1, 3, -5))
    axes.plot([left + 159, left + 415], [STEADY[3], PACE_ALONE[3]], "--", color=INK, lw=1.8,
              zorder=1)
    axes.plot(left + 415, PACE_ALONE[3], "o", ms=11.5, mfc="white", mec=INK, mew=1.8, ls="",
              zorder=4)
    text(left + 437, PACE_ALONE[3], "word 4 from pace alone", ha="left", style="italic")
    text(left + 568, 549, "harder for\nthis learner", ha="left", style="italic")
    bracket(left + 556, PACE_ALONE[2] - 12, PACE_ALONE[0] + 12, "delayed by\nslow start")

    left = 1097
    lines(left, "C", "Relative acquisition point  (later \u2192)", PLACES, PLACES_AFTER)
    text(left + 568, 622, "real difference\nremains", ha="left", style="italic")
    bracket(left + 556, PLACES[2] - 12, PLACES[0] + 12, "effect of pace\nremoved")
    figure.savefig(out, dpi=200)


if __name__ == "__main__":
    main(sys.argv[1])
