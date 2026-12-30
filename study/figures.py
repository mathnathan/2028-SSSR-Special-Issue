"""The `figures` step: every figure of the article and its supplement."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import Any

import matplotlib as mpl
import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from study import dimensions, files, interaction, schematics
from study.dimensions import KEPT
from study.files import CHARACTERISTICS, MEASURES
from study.interpretation import exposure_contrast
from study.schematics import INK, PALE, TINT
from study.settings import FACTORS, Settings
from study.tables import best_factor, share

mpl.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

_STYLE = {
    # The font that matplotlib brings along, so that the figures look the same everywhere.
    "font.family": "DejaVu Sans",
    "font.size": 8,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "hatch.linewidth": 0.5,
    "mathtext.fontset": "dejavusans",
    "ps.fonttype": 42,
}
_BARS = {"core words only": (TINT, None), "core and background words": (PALE, "////")}


def learner_weights(settings: Settings) -> plt.Figure:
    """Figure 4."""
    figure, grid = plt.subplots(2, KEPT, figsize=(7.0, 4.0), sharey="row", squeeze=False)
    names = [f"E{one.encoder_layers} D{one.decoder_layers}" for one in settings.learners]
    looks = [list(_BARS.values())[one.background_words > 0] for one in settings.learners]
    for row, (measure, label) in enumerate(MEASURES.items()):
        weights = dimensions.load_side(settings, "learner_weights", measure)
        factor = best_factor(settings, measure)
        for k in range(KEPT):
            axes = grid[row][k]
            bars = axes.bar(range(len(names)), weights[:, k], width=0.72, ec=INK, lw=0.5)
            for bar, (color, hatch) in zip(bars, looks, strict=True):
                bar.set(facecolor=color, hatch=hatch)
            axes.axhline(0, color=INK, lw=0.6)
            shown = names if row == len(MEASURES) - 1 else []
            axes.set_xticks(range(len(names)), shown or [""] * len(names), rotation=90, size=6.5)
            axes.tick_params(axis="x", length=0)
            name, r = factor[k + 1]
            title = f"Dimension {k + 1}\n{FACTORS[name].lower()}, {share(r)}"
            axes.set_title(title, fontsize=8, loc="left")
            if k == 0:
                axes.set_ylabel(f"{label}\nlearner weight")
    handles = [
        Patch(fc=color, ec=INK, lw=0.5, hatch=hatch, label=label)
        for label, (color, hatch) in _BARS.items()
    ]
    figure.legend(
        handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04)
    )
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    return figure


def _groups_by_change(x: np.ndarray) -> list[np.ndarray]:
    """Five groups: x below zero in two halves, no change, and x above zero in two halves.

    Many words did not change, and groups of equal size would divide them arbitrarily.
    """
    order = np.argsort(x, kind="stable")
    below, above = order[x[order] < 0], order[x[order] > 0]
    groups = [*np.array_split(below, 2), np.flatnonzero(x == 0), *np.array_split(above, 2)]
    return [group for group in groups if len(group) > 1]


def _group_means(axes: Any, x: np.ndarray, y: np.ndarray, groups: Sequence[np.ndarray]) -> None:
    axes.axhline(0, color=TINT, lw=0.6, ls=(0, (3, 2)))
    axes.errorbar(
        [x[group].mean() for group in groups],
        [y[group].mean() for group in groups],
        yerr=[y[group].std(ddof=1) / np.sqrt(len(group)) for group in groups],
        color=INK,
        marker="o",
        ms=3.5,
        lw=0.9,
        capsize=1.5,
        elinewidth=0.6,
    )


def _harder_and_easier(axes: Any, x: float, side: str) -> None:
    for word, offset, at in (("harder", 2, "bottom"), ("easier", -3, "top")):
        axes.annotate(
            word,
            xy=(x, 0),
            xycoords=axes.get_yaxis_transform(),
            xytext=(0, offset),
            textcoords="offset points",
            ha=side,
            va=at,
            style="italic",
            fontsize=6.5,
        )


def consistency(settings: Settings) -> plt.Figure:
    """Figure 5."""
    measure = "acquisition_point"
    effects = interaction.load_table(settings, "interaction_effects", measure)
    contrast = exposure_contrast(effects, settings)
    opc = files.core_table(settings)["opc"].to_numpy()
    trained = files.read_statistics(settings, "trained_neighbors")
    before, after = trained["neighbors_core_list"], trained["neighbors_full_list"]
    more = ((before > 0) & (after > before)).to_numpy()
    change = (trained["opc_full_list"] - trained["opc_core_list"]).to_numpy()[more]

    figure, (left, middle, right) = plt.subplots(
        1, 3, figsize=(7.0, 2.3), gridspec_kw={"width_ratios": [1, 1, 1.05]}
    )
    _group_means(left, opc, contrast, np.array_split(np.argsort(opc, kind="stable"), 8))
    _group_means(middle, change, contrast[more], _groups_by_change(change))
    _harder_and_easier(left, 1.0, "right")
    _harder_and_easier(middle, 0.02, "left")
    left.set_xlabel("OPC\n(higher is less consistent)")
    left.set_ylabel("Effect of broader\nexposure on relative\ndifficulty (doublings)")
    middle.set_xlabel("Change in OPC with\nbackground words added")

    found = interaction.load_statistics(settings, "interpretation")
    order = ("length_letters", "neighborhood_density", "opc", "frequency_log10_per_million_plus_1")
    height = 0.4
    for i, (measure, label) in enumerate(MEASURES.items()):
        color, hatch = list(_BARS.values())[i]
        values = [found[measure][f"multiple_r_{name}"] for name in order]
        places = np.arange(len(order)) + (i - 0.5) * height
        look = {"color": color, "hatch": hatch, "ec": INK, "lw": 0.5}
        right.barh(places, values, height=height * 0.92, label=label, **look)
    names = [CHARACTERISTICS[name].replace("Neighborhood density", "Density") for name in order]
    right.set_yticks(range(len(order)), names)
    right.invert_yaxis()
    right.set_xlabel("Multiple correlation with\nthe three dimensions")
    for axes, letter in ((left, "A"), (middle, "B"), (right, "C")):
        axes.set_title(letter, loc="left", weight="bold")
    figure.legend(frameon=False, fontsize=7, ncol=2, loc="lower right", bbox_to_anchor=(1.0, -0.01))
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return figure


def all_dimensions(settings: Settings) -> plt.Figure:
    """Figure S3."""
    figure, grid = plt.subplots(2, 2, figsize=(6.5, 4.4), sharex=True)
    for column, (measure, label) in enumerate(MEASURES.items()):
        table = dimensions.load_dimensions(settings, measure)
        k = table.index.to_numpy()
        top, bottom = grid[:, column]
        top.plot(k, table["size"], "o-", color=INK, ms=4, lw=0.8, label="Learners")
        chance = {"color": TINT, "mfc": "white", "ms": 3.5, "lw": 0.8}
        limit = table["chance_95th_percentile"]
        top.plot(k, limit, "s--", label="Chance, 95th percentile", **chance)
        top.set_yscale("log")
        top.yaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
        top.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        top.yaxis.set_minor_formatter(NullFormatter())
        top.set_title(label, loc="left", fontsize=8)
        colors = [TINT if n <= KEPT else "white" for n in k]
        agreement = table["agreement_of_word_scores"]
        bottom.bar(k, agreement, width=0.62, ec=INK, lw=0.5, color=colors)
        bottom.set_ylim(0, 1)
        bottom.set_xticks(k)
        bottom.set_xlabel("Dimension")
        if column == 0:
            top.set_ylabel("Size (log scale)")
            bottom.set_ylabel("Agreement of word\nscores between halves")
            top.legend(frameon=False, fontsize=7)
    figure.tight_layout()
    return figure


# A schematic laid out on the whole of its page is saved with the margins it has. Figure 2 is
# drawn three times as wide as it is printed.
_TIGHT = {"bbox_inches": "tight", "pad_inches": 0.03}
FIGURES = {
    "figure_1_design": (lambda _: schematics.design(), _TIGHT),
    "figure_2_measures": (lambda _: schematics.measures(), {"dpi": 200}),
    "figure_3_dimension": (lambda _: schematics.dimension(), _TIGHT),
    "figure_4_learner_weights": (learner_weights, _TIGHT),
    "figure_5_consistency": (consistency, _TIGHT),
    "figure_S1_pathway": (lambda _: schematics.pathway(), {}),
    "figure_S2_sources_of_chance": (lambda _: schematics.sources_of_chance(), {}),
    "figure_S3_dimensions": (all_dimensions, _TIGHT),
}


def run(settings: Settings) -> None:
    folder = settings.folders.results / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    # Without a fixed date the same figure would be a different file every time it is drawn.
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    for name, (draw, options) in FIGURES.items():
        with plt.rc_context(_STYLE):
            figure = draw(settings)
            for suffix in ("eps", "png"):
                figure.savefig(folder / f"{name}.{suffix}", **{"dpi": 600} | options)
            plt.close(figure)
        print(f"  drew {name}")
