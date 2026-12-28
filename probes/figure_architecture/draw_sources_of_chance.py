"""Draw Figure S2 of the supplement: where chance enters a training run.

A drawing, not a result: it reads no table and no number in the article comes from it. It is
the diagram of frame 4.2 of the essay on the BRIDGE website, redrawn for print with the symbols
of the article's Equation 1, where `s` is a training run.

Run: uv run --no-sync python probes/figure_architecture/draw_sources_of_chance.py [output folder]
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle

INK = "#222222"
GREY = "#8c8c8c"
SHADE = "#d0d0d0"
FONT = 8.5

W, H = 100, 67
#: name: (x, y, width, height, kind, text)
NODES = {
    "learner": (38, 57, 35, 14, "design", ""),
    "word": (89, 31, 13, 7, "design", "Word  " r"$w$"),
    "weights": (15, 41, 20, 7, "chance", "Starting\nweights"),
    "order": (15, 31, 20, 7, "chance", "Order of\nthe words"),
    "dropout": (15, 21, 20, 7, "chance", "Dropout"),
    "run": (38, 31, 16, 9, "follows", "Training\nrun  " r"$s$"),
    "point": (64, 31, 21, 10, "recorded", "Acquisition point\n" r"$A_{\theta ws}$"),
    "words_met": (18.5, 9, 26, 7.5, "constant", "Different words in\neach training run"),
    "appearance": (43.5, 9, 19, 7.5, "constant", "How a word\nappears"),
    "testing": (64, 9, 17, 7.5, "constant", "Variation\nat testing"),
}
EDGES = [
    ("learner", "run"), ("weights", "run"), ("order", "run"), ("dropout", "run"),
    ("run", "point"), ("word", "point"),
    ("words_met", "run"), ("appearance", "run"), ("testing", "point"),
]


def edge_point(node, toward):
    """Where the line from a node's centre to `toward` crosses the node's outline."""
    x, y, w, h, kind, _ = NODES[node]
    d = np.array(toward, float) - (x, y)
    if kind == "design":
        t = min(w / 2 / abs(d[0]) if d[0] else np.inf, h / 2 / abs(d[1]) if d[1] else np.inf)
    else:
        t = 1 / np.hypot(d[0] / (w / 2), d[1] / (h / 2))
    return np.array((x, y)) + d * t


def draw_node(ax, name):
    x, y, w, h, kind, text = NODES[name]
    look = {
        "design": dict(facecolor="white", edgecolor=INK, linewidth=1.1),
        "chance": dict(facecolor="white", edgecolor=INK, linewidth=2.3),
        "follows": dict(facecolor="white", edgecolor=INK, linewidth=1.0),
        "recorded": dict(facecolor=SHADE, edgecolor=INK, linewidth=1.0),
        "constant": dict(facecolor="white", edgecolor=GREY, linewidth=1.0, linestyle=(0, (3, 2))),
    }[kind]
    if kind == "design":
        ax.add_patch(Rectangle((x - w / 2, y - h / 2), w, h, zorder=3, **look))
    else:
        ax.add_patch(Ellipse((x, y), w, h, zorder=3, **look))
    ax.text(x, y, text, ha="center", va="center", fontsize=FONT, zorder=4, linespacing=1.15,
            color="#555555" if kind == "constant" else INK)


def draw_box(ax, x0, y0, x1, y1, text, at, ha="left"):
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle="round,pad=0,rounding_size=1.5",
                                facecolor="none", edgecolor=GREY, linewidth=0.9, zorder=1))
    ax.text(*at, text, ha=ha, va="center", fontsize=FONT - 0.5, style="italic", color=INK)


def key(ax):
    items = [
        (0, "design", "set by the design"), (21.5, "chance", "drawn by chance"),
        (42, "follows", "follows from its arrows"), (68, "recorded", "recorded"),
        (83, "constant", "held constant"),
    ]
    for x, kind, text in items:
        NODES["key"] = (x + 2, -5, 3.4, 2.4, kind, "")
        draw_node(ax, "key")
        ax.text(x + 4.4, -5, text, ha="left", va="center", fontsize=FONT - 1)
    del NODES["key"]


def main() -> None:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/supplement")
    plt.rcParams["mathtext.fontset"] = "dejavusans"
    fig, ax = plt.subplots(figsize=(6.5, 6.5 * (H + 9) / (W + 1)))
    ax.set_position([0, 0, 1, 1])
    ax.set(xlim=(-0.5, W + 0.5), ylim=(-8, H + 1), aspect="equal")
    ax.axis("off")
    draw_box(ax, 0, 0, 78.5, 66.5, "8 learners", (2, 64))
    draw_box(ax, 2, 2, 76.5, 47.5, "48 training runs of each learner", (74.5, 45.2), "right")
    draw_box(ax, 51.5, 17, 100, 42.5, "6,309 core words", (98, 19.3), "right")
    for a, b in EDGES:
        dashed = NODES[a][4] == "constant"
        start, end = edge_point(a, NODES[b][:2]), edge_point(b, NODES[a][:2])
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10, shrinkA=0,
                                     shrinkB=1, linewidth=1.1, zorder=2, color=GREY if dashed else INK,
                                     linestyle=(0, (3, 2)) if dashed else "-"))
    for name in NODES:
        draw_node(ax, name)
    x, y, w, *_ = NODES["learner"]
    ax.text(x, y + 4.3, "Learner  " r"$\theta$", ha="center", va="center", fontsize=FONT, zorder=4)
    ax.plot([x - w / 2 + 2, x + w / 2 - 2], [y + 2, y + 2], color=GREY, linewidth=0.7, zorder=4)
    for k, factor in enumerate(("encoder depth", "decoder depth", "with or without background words")):
        ax.text(x, y - 0.2 - 2.5 * k, factor, ha="center", va="center", fontsize=FONT - 1, zorder=4)
    key(ax)
    for suffix, extra in ((".png", {"dpi": 400}), (".pdf", {}), (".eps", {})):
        fig.savefig(out / f"figureS2_sources_of_chance{suffix}", **extra)


if __name__ == "__main__":
    main()
