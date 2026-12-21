"""`lexlearn.figures`: each figure draws from tables of the right shape and saves.

Nothing here judges how a figure looks. The checks are the ones a table can make: the
binned means are the means of the words in each bin, a figure refuses tables it cannot
draw, and every file asked for is written and is not empty.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lexlearn import LexlearnError, figures  # noqa: E402


def _tables(n_words: int = 64):
    """Small tables with the columns the figures read: eight learners in a full crossing."""
    import itertools

    import pandas as pd

    rng = np.random.default_rng(2)
    crossing = list(itertools.product((2.0, 4.0), (2.0, 4.0), (0.0, 4174.0)))
    names = [f"e{int(e)}d{int(d)}" + ("b4174" if b else "") for e, d, b in crossing]
    options = pd.DataFrame(
        crossing, index=names, columns=["encoder_layers", "decoder_layers", "background_words"]
    )
    words = [f"w{i:02d}" for i in range(n_words)]
    opc = rng.uniform(0.5, 2.5, n_words)
    cells = [
        {"scale": scale, "config": name, "word": word, "h": float(rng.standard_normal())}
        for scale in ("log2", "level")
        for name in names
        for word in words
    ]
    loads, tests, stats = [], [], []
    for scale in ("log2", "level"):
        for k, option in enumerate(options.columns, start=1):
            unit = options[option] - options[option].mean()
            for name, value in (unit / np.linalg.norm(unit)).items():
                loads.append(
                    {
                        "scale": scale,
                        "component": k,
                        "side": "learner",
                        "label": name,
                        "loading": value,
                    }
                )
            for other in options.columns:
                tests.append(
                    {
                        "scale": scale,
                        "side": "learner",
                        "component": k,
                        "feature": other,
                        "alignment": 1.0 if other == option else 0.0,
                    }
                )
        for feature in ("opc", "n_neighbours", "log_freq", "length"):
            stats.append({"scale": scale, "statistic": f"space_cosine_{feature}", "value": 0.2})
    table = pd.DataFrame({"word": words, "role": "core", "opc": opc})
    near = pd.DataFrame(
        {"word": words, "n_trained_1": 1, "opc_trained_1": 1.0, "background_words": 0}
    )
    more = near.assign(
        background_words=4174,
        n_trained_1=2,
        opc_trained_1=1.0 + rng.normal(0, 0.3, n_words).round(1),
    )
    return {
        "interaction": pd.DataFrame(cells),
        "loadings": pd.DataFrame(loads),
        "naming": pd.DataFrame(tests),
        "words": table,
        "neighbours": pd.concat([near, more]),
        "summary": pd.DataFrame(stats),
    }, options


def test_binned_means_are_the_means_of_equal_bins_of_the_ordered_words() -> None:
    """Oracle: arithmetic by hand. Sixteen words with `x` 0 to 15 and `y` twice `x`, shuffled.
    Eight equal bins of the words in order of `x` hold the pairs (0, 1), (2, 3) and so on:
    means 0.5, 2.5, ... for `x` and twice that for `y`, each with a standard error of
    `sqrt(2) / sqrt(2) = 1` for `y` (two values 2 apart)."""
    order = np.random.default_rng(0).permutation(16)
    x = np.arange(16.0)[order]
    centre, mean, error = figures._binned(x, 2.0 * x)
    np.testing.assert_allclose(centre, np.arange(0.5, 16.0, 2.0))
    np.testing.assert_allclose(mean, 2.0 * centre)
    np.testing.assert_allclose(error, 1.0)


def test_groups_by_sign_keep_the_pile_at_zero_whole() -> None:
    """Oracle: counted by hand. Four values below zero, three at zero and four above give
    five groups of 2, 2, 3, 2 and 2 words, the zeros together."""
    x = np.array([-4.0, -3.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    groups = figures._by_sign(x)
    assert [len(group) for group in groups] == [2, 2, 3, 2, 2]
    assert set(x[groups[2]]) == {0.0}


def test_every_figure_is_drawn_and_saved_in_every_format(tmp_path) -> None:
    """The three figures from small tables: six files, none empty, named as documented."""
    tables, options = _tables()
    paths = figures.make(tables, options, tmp_path / "figures")
    stems = ("figure1_method", "figure2_learners", "figure3_consistency")
    assert [path.name for path in paths] == [f"{s}.{f}" for s in stems for f in figures.FORMATS]
    assert all(path.stat().st_size > 1000 for path in paths)


def test_a_design_without_two_levels_of_exposure_is_refused() -> None:
    """The third figure contrasts two levels of exposure. Oracle: the refusal's own words."""
    tables, options = _tables()
    with pytest.raises(LexlearnError, match="two levels of exposure"):
        figures.consistency(
            tables["interaction"],
            tables["words"],
            tables["neighbours"],
            tables["summary"],
            options.drop(columns="background_words"),
        )
