"""Draw the schematic of the BRIDGE print-to-sound pathway for Supplement S1.

A drawing, not a result: it reads no table and no number in the article comes from it.
What it shows is recorded in `docs/bridge.md`, Part 1, for the BRIDGE commit the study used,
and the eight learners' settings are in `configs/base.yaml`. The example word's features are
copied from BRIDGE's feature table (`bridge/core/phonreps.csv`).

Run: uv run --no-sync python probes/figure_architecture/draw_architecture.py [output folder]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

INK = "#222222"
VARIED = "#d0d0d0"  # the two components whose depth differed between learners
LAYER = "#8c8c8c"
PLAIN = "#ffffff"
FONT = 8.5

#: Feature groups of BRIDGE's 31 articulatory features, as columns of the feature table.
GROUPS = [("place", 0, 6), ("manner", 6, 14), ("voicing", 14, 15), ("vowel features", 15, 29), ("stress", 29, 31)]
#: /m/ in the feature table: labial, nasal, voiced.
M_FEATURES = {0, 9, 14}


def box(ax, x, y, w, h, fill=PLAIN, lw=1.0, ls="-"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=fill, edgecolor=INK, linewidth=lw, linestyle=ls))


def arrow(ax, start, end, lw=1.1):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, linewidth=lw, color=INK, shrinkA=0, shrinkB=0))


def tokens(ax, x, y, labels, w=3.6, h=4.2, gap=0.5, italic=False):
    for i, label in enumerate(labels):
        left = x + i * (w + gap)
        box(ax, left, y, w, h)
        ax.text(left + w / 2, y + h / 2, label, ha="center", va="center", fontsize=FONT, style="italic" if italic else "normal")
    return x + len(labels) * (w + gap) - gap


def stack(ax, x, y, w, h, title, layers, fill=VARIED):
    """A component drawn as its layers. `layers` is "varied" (two solid, two dashed) or a count."""
    box(ax, x, y, w, h, fill=fill)
    ax.text(x + w / 2, y + h + 1.6, title, ha="center", va="bottom", fontsize=FONT, weight="bold")
    bar_h, pad = 1.9, 0.95
    count = 4 if layers == "varied" else layers
    first = y + (h - count * bar_h - (count - 1) * pad) / 2
    for i in range(count):
        optional = layers == "varied" and i >= 2
        box(ax, x + 2.0, first + i * (bar_h + pad), w - 4.0, bar_h, fill=PLAIN if optional else LAYER, lw=0.8, ls=(0, (2.5, 1.8)) if optional else "-")


def note(ax, x, y, text, ha="center"):
    ax.text(x, y, text, ha=ha, va="top", fontsize=FONT - 0.5, style="italic")


def draw(out: Path) -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": FONT, "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42})
    fig = plt.figure(figsize=(7.5, 3.75))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 122)
    ax.set_ylim(0, 61)
    ax.axis("off")
    mid, h = 42.5, 13.0  # centre line and height of the main row
    y0, top, below = mid - h / 2, mid + h / 2 + 1.6, mid - h / 2 - 1.5

    # The printed word
    ax.text(9.5, top, "Printed word", ha="center", va="bottom", fontsize=FONT, weight="bold")
    end = tokens(ax, 1.5, mid - 2.1, list("mint"))
    note(ax, 9.5, mid - 3.6, "one token\nper letter")
    arrow(ax, (end + 1.0, mid), (22.0, mid))

    # Orthographic encoder
    stack(ax, 22.0, y0, 21.0, h, "Orthographic\nencoder", "varied")
    note(ax, 32.5, below, "2 or 4 layers")
    arrow(ax, (43.0, mid), (47.5, mid))

    # Mixing layer
    stack(ax, 47.5, y0, 13.0, h, "Mixing\nlayer", 1, fill=PLAIN)
    note(ax, 54.0, below, "1 layer")
    arrow(ax, (60.5, mid), (65.0, mid))

    # The embedding of the word: four vectors
    for i in range(4):
        box(ax, 65.0 + i * 2.3, mid - 5.0, 1.5, 10.0, fill=LAYER, lw=0.8)
    ax.text(69.2, top, "Embedding\nof the word", ha="center", va="bottom", fontsize=FONT, weight="bold")
    note(ax, 69.2, below, "4 vectors,\nwhatever the\nword's length")
    arrow(ax, (73.9, mid), (78.5, mid))

    # Phonological decoder
    stack(ax, 78.5, y0, 21.0, h, "Phonological\ndecoder", "varied")
    note(ax, 79.0, below, "2 or 4 layers", ha="left")
    arrow(ax, (99.5, mid), (104.0, mid))

    # The pronunciation
    ax.text(112.0, top, "Pronunciation", ha="center", va="bottom", fontsize=FONT, weight="bold")
    tokens(ax, 103.9, mid - 2.1, ["m", "ɪ", "n", "t"])
    note(ax, 112.0, mid - 3.6, "one phoneme\nat a time")

    # What the decoder is given at each step: the phonemes before the one it is producing
    feed_y = 19.0
    feed_end = tokens(ax, 78.5, feed_y, ["start", "m", "ɪ", "n"], w=5.6)
    ax.text(feed_end + 1.5, feed_y + 2.1, "the preceding\nphonemes", ha="left", va="center", fontsize=FONT - 0.5, style="italic")
    arrow(ax, (95.0, feed_y + 4.5), (95.0, y0))

    # One phoneme as articulatory features
    fx, fy, cell = 1.5, 3.2, 1.6
    ax.text(fx, fy + 7.4, "Each phoneme is produced as a pattern of 31 articulatory features", ha="left", va="bottom", fontsize=FONT, weight="bold")
    ax.text(fx, fy + 4.4, "/m/ =", ha="left", va="center", fontsize=FONT)
    x = fx + 7.5
    for name, a, b in GROUPS:
        start = x
        for k in range(a, b):
            box(ax, x, fy + 3.5, cell, cell * 1.15, fill=INK if k in M_FEATURES else PLAIN, lw=0.6)
            x += cell
        ax.plot([start + 0.15, x - 0.15], [fy + 2.7, fy + 2.7], color=INK, linewidth=0.7)
        ax.text((start + x) / 2, fy + 2.1, name, ha="center", va="top", fontsize=FONT - 1.5)
        x += 1.6
    ax.text(x, fy + 4.4, "labial, nasal, voiced", ha="left", va="center", fontsize=FONT - 0.5, style="italic")

    out.mkdir(parents=True, exist_ok=True)
    for suffix, extra in ((".png", {"dpi": 600}), (".pdf", {}), (".eps", {})):
        fig.savefig(out / f"figureS1_architecture{suffix}", **extra)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/supplement"))
