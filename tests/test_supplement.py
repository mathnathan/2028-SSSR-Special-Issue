"""`lexlearn.supplement`: the printed tables say what the stage tables hold.

The numbers themselves belong to the stages and are tested there. What can go wrong here is
the last step to the page: a value rounded or signed wrongly, a word counted under the wrong
heading, a contrast that overlaps another. Each oracle is a value worked by hand or a planted
answer.
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

from lexlearn import LexlearnError, supplement, variance
from lexlearn.config import load_config
from lexlearn.paths import CONFIGS_DIR


@pytest.fixture
def factors() -> pd.DataFrame:
    """The study's crossing: three factors at two levels, one learner to a cell."""
    crossing = list(itertools.product((0.0, 4174.0), (2.0, 4.0), (2.0, 4.0)))
    names = [f"e{int(e)}d{int(d)}" + ("b4174" if b else "") for b, e, d in crossing]
    return pd.DataFrame(
        [(e, d, b) for b, e, d in crossing],
        index=pd.Index(names, name="config"),
        columns=["encoder_layers", "decoder_layers", "background_words"],
    )


@pytest.mark.parametrize(
    ("form", "value", "printed"),
    [
        (supplement._share, 0.249, ".25"),
        (supplement._share, -0.083, "\u2212.08"),
        (supplement._share, 1.0, "1.00"),
        (supplement._share, -0.001, ".00"),
        (supplement._decimal, 10.05, "10.05"),
        (supplement._decimal, -0.25, "\u22120.25"),
        (supplement._p, 1 / 1001, ".001"),
        (supplement._p, 1 / 2001, "< .001"),
    ],
)
def test_numbers_are_printed_as_the_article_prints_them(form, value, printed) -> None:
    """Oracle: written by hand from the article's own tables."""
    assert form(value) == printed


def test_each_definition_on_curves_worked_by_hand() -> None:
    """Five words at six occasions, one doubling apart from 9.

    Word 0 is right from the third occasion on. Word 1 is right, lost, then right twice.
    Word 2 is wrong at the end. Word 3 is right throughout. Word 4 is never right.
    """
    curves = np.array(
        [[0, 0, 1, 1, 1, 1], [0, 1, 0, 0, 1, 1], [1, 1, 1, 1, 1, 0], [1] * 6, [0] * 6], dtype=bool
    ).T
    x = np.arange(9.0, 15.0)
    nan = np.nan
    expected = {
        "Amount of training during which it was misread": [10.5, 11.5, 9.5, 9.0, 14.0],
        "First correct reading": [11, 10, 9, 9, nan],
        "Mean of the first three correct readings": [12, (10 + 13 + 14) / 3, 10, 10, nan],
        "Start of the first three correct readings in a row": [11, nan, 9, 9, nan],
        "First occasion after the last misreading": [11, 13, nan, 9, nan],
    }
    assert set(expected) == set(supplement.DEFINITIONS)
    for name, rule in supplement.DEFINITIONS.items():
        np.testing.assert_allclose(rule(curves, x), expected[name], err_msg=name)


def test_one_late_misreading_moves_the_acquisition_point_by_one_occasion() -> None:
    """Oracle: the area one wrong occasion adds, its own width of 1/128 of a doubling, and
    the 7.5 doublings from 2^16 to the occasion after a misreading at 2^23.5."""
    moved = {
        name: supplement._moved_by_a_lapse(rule) for name, rule in supplement.DEFINITIONS.items()
    }
    assert list(moved.values()) == pytest.approx([1 / 128, 0, 0, 0, 7.5 + 1 / 128])


def test_presentations_put_every_trained_word_in_the_band_its_copies_came_from() -> None:
    """Oracle: `words.copies`, the rule itself, at the edges of each printed band."""
    from lexlearn.words import copies

    f = [0.1, 0.82, 0.84, 3.6, 3.7, 100.0]
    words = pd.DataFrame(
        {"copies": [copies(v) for v in f], "role": ["core"] * 4 + ["background", "holdout"]}
    )
    table = supplement.presentations(words)
    assert table["Core words"].tolist() == ["2", "2", "0", "6"]
    assert table["Background words"].tolist() == ["0", "0", "1", "3"]
    assert table["Frequency per million"].tolist()[:3] == ["Below 0.8", "0.8 to 3.7", "3.7 to 9.3"]


def test_testing_occasions_add_up_to_the_grid() -> None:
    """Oracle: `acquisition.checkpoint_steps` counted to the end of the plan, and the
    article's statement that a settled doubling holds 128."""
    table = supplement.testing_occasions(load_config(CONFIGS_DIR / "base.yaml"))
    counts = [int(n.replace(",", "")) for n in table["Testing occasions"]]
    assert sum(counts[:-1]) == counts[-1] == 1638
    assert counts[4:-2] == [128] * 10


def test_the_word_list_gives_a_withheld_word_no_appearances() -> None:
    words = pd.DataFrame(
        {
            "word": ["mint", "wug"],
            "role": ["core", "holdout"],
            "family": ["mint", "wug"],
            "copies": pd.array([3, 2], dtype="int32"),
            "opc": [1.375, 1.0],
            "n_neighbours": [32, 1],
            "log_freq": [0.8, 0.1],
            "length": [4, 3],
        }
    )
    table = supplement.word_list(words)
    assert table["role"].tolist() == ["core", "withheld"]
    assert table["appearances_in_one_pass"].tolist() == [3, 0]


def _array(h: np.ndarray, factors: pd.DataFrame, noise: float) -> dict:
    """The planted interaction under eight runs a learner, as both looks' arrays."""
    rng = np.random.default_rng(3)
    values = 16 + h[:, :, None] + noise * rng.standard_normal((*h.shape, 8))
    return {
        scale: variance.AcquisitionArray(
            values=values,
            configs=tuple(factors.index),
            words=tuple(f"w{i:03d}" for i in range(h.shape[1])),
            scale=scale,
            stacks=np.tile(np.repeat([1, 2], 4), (h.shape[0], 1)),
        )
        for scale in supplement.MEASURES
    }


def test_contrasts_find_the_planted_factor_and_its_share(factors: pd.DataFrame) -> None:
    """Exposure planted with twice the size of encoder depth, so four times its sum of squares.

    Oracle: the planted shares, .8 and .2, with nothing on the other five contrasts.
    """
    rng = np.random.default_rng(1)
    code = {name: np.sign(factors[name] - factors[name].mean()).to_numpy() for name in factors}
    word = rng.standard_normal((2, 400))
    word -= word.mean(axis=1, keepdims=True)
    word /= np.linalg.norm(word, axis=1, keepdims=True) / 20
    h = 2 * np.outer(code["background_words"], word[0]) + np.outer(code["encoder_layers"], word[1])
    table = supplement.contrasts(_array(h, factors, 0.05), factors, n_splits=50, seed=1)
    share = table["Acquisition point: share of systematic interaction variance"].astype(float)
    np.testing.assert_allclose(share, [0.8, 0.2, 0, 0, 0, 0, 0], atol=0.002)
    assert table["Contrast"].tolist()[3] == "Breadth of word exposure × encoder depth"


def test_contrasts_refuse_a_design_that_is_not_crossed(factors: pd.DataFrame) -> None:
    lopsided = factors.copy()
    lopsided.iloc[0] = lopsided.iloc[1]
    arrays = _array(np.zeros((8, 10)), factors, 1.0)
    with pytest.raises(LexlearnError, match="cross"):
        supplement.contrasts(arrays, lopsided, n_splits=5, seed=1)


def test_characteristics_describe_the_core_words_alone() -> None:
    """Oracle: worked by hand. The background word would move every figure."""
    words = pd.DataFrame(
        {
            "role": ["core", "core", "core", "background"],
            "opc": [1.0, 2.0, 3.0, 99.0],
            "n_neighbours": [2, 4, 9, 99],
            "log_freq": [1.0, 3.0, 2.0, 99.0],
            "length": [9, 6, 3, 99],
        }
    )
    table = supplement.characteristics(words).set_index("Characteristic")
    assert table.loc["OPC", ["M", "SD", "Median"]].tolist() == ["2.00", "1.00", "2.00"]
    assert table.loc["Neighborhood density", "Median"] == "4"
    assert table.loc["Neighborhood density", "ρ with OPC"] == "1.00"
    assert table.loc["Frequency", "ρ with OPC"] == ".50"
    assert table.loc["Length", "ρ with OPC"] == "−1.00"


def test_tables_refuse_learners_that_differ_in_other_ways(factors: pd.DataFrame) -> None:
    fewer = factors.drop(columns="background_words")
    with pytest.raises(LexlearnError, match="learners that differ in"):
        supplement.tables({}, {}, None, fewer)


def test_dimensions_are_signed_by_their_design_factor(factors: pd.DataFrame) -> None:
    """Weights planted as each factor's own contrast, two of them with the sign turned over.

    Oracle: every printed correlation with the matching factor is 1.00, and a word's score
    turns over with its dimension.
    """
    rows = []
    for scale in supplement.MEASURES:
        for k, name in enumerate(supplement._FACTORS, start=1):
            unit = factors[name] - factors[name].mean()
            unit = unit / np.linalg.norm(unit) * (1 if k == 1 else -1)
            rows += [(scale, k, "learner", label, value) for label, value in unit.items()]
            rows += [(scale, k, "word", word, value) for word, value in (("a", 0.6), ("b", -0.8))]
    loadings = pd.DataFrame(rows, columns=["scale", "component", "side", "label", "loading"])
    assert supplement.orientation(loadings, factors, "log2") == {1: 1.0, 2: -1.0, 3: -1.0}
    table = supplement.learner_weights(loadings, factors).set_index("Learner")
    assert "e2d2b" in table.index
    printed = table.loc[
        ["r with breadth of word exposure", "r with encoder depth", "r with decoder depth"]
    ].to_numpy()
    np.testing.assert_array_equal(np.diag(printed[:, :3]), ["1.00"] * 3)
    cells = pd.DataFrame(
        {
            "scale": ["log2", "log2", "level", "level"],
            "word": ["a", "b"] * 2,
            "cell_mean": [15.0, 17.0, 0.2, 0.9],
        }
    )
    scores = supplement.word_scores(loadings, cells, factors)
    assert scores["acquisition_point_dimension_1"].tolist() == [0.6, -0.8]
    assert scores["acquisition_point_dimension_2"].tolist() == [-0.6, 0.8]
    assert scores["relative_acquisition_point_mean"].tolist() == [0.2, 0.9]


def test_the_data_files_rebuild_the_interaction(factors: pd.DataFrame) -> None:
    """Weight times size times score, summed, must give back a planted table of three
    dimensions, whatever signs the decomposition came with. Oracle: the planted table."""
    rng = np.random.default_rng(5)
    unit = np.column_stack(
        [np.sign(factors[name] - factors[name].mean()) for name in supplement._FACTORS]
    )
    word = rng.standard_normal((40, 3))
    h = variance.double_centre((unit * [5.0, 3.0, 1.0]) @ word.T).h
    u, size, vt = np.linalg.svd(h, full_matrices=False)
    labels = [f"w{i:02d}" for i in range(40)]
    loadings = pd.DataFrame(
        [
            (scale, k + 1, side, label, float(value))
            for scale in supplement.MEASURES
            for k in range(3)
            for side, names, column in (
                ("learner", factors.index, u[:, k]),
                ("word", labels, vt[k]),
            )
            for label, value in zip(names, column, strict=True)
        ],
        columns=["scale", "component", "side", "label", "loading"],
    )
    spectrum = pd.DataFrame(
        [(s, k + 1, size[k]) for s in supplement.MEASURES for k in range(3)],
        columns=["scale", "component", "singular_value"],
    )
    cells = pd.DataFrame(
        [(s, w, 1.0) for s in supplement.MEASURES for w in labels],
        columns=["scale", "word", "cell_mean"],
    )
    scores = supplement.word_scores(loadings, cells, factors)
    weights = supplement.learner_weights_and_sizes(loadings, spectrum, factors)
    mine = weights[weights["measure"] == "Relative acquisition point"]
    names = [supplement.learner_label(name) for name in factors.index]
    v = scores[[f"relative_acquisition_point_dimension_{k}" for k in (1, 2, 3)]].to_numpy()
    rebuilt = mine[names].to_numpy().T @ np.diag(mine["size"]) @ v.T
    np.testing.assert_allclose(rebuilt, h, atol=1e-5)


def test_the_word_side_refuses_tables_of_different_runs(factors: pd.DataFrame) -> None:
    """The naming table says .5 where the scores give something else. It must not be printed."""
    rng = np.random.default_rng(0)
    words = pd.DataFrame({"word": [f"w{i}" for i in range(30)], "role": "core"})
    for name in supplement.FEATURES:
        words[name] = rng.standard_normal(30)
    labels = sorted(words["word"])
    rows, tests = [], []
    for scale in supplement.MEASURES:
        for k, name in enumerate(supplement._FACTORS, start=1):
            rows += [(scale, k, "learner", label, v) for label, v in factors[name].items()]
            rows += [(scale, k, "word", w, float(rng.standard_normal())) for w in labels]
            tests += [
                {
                    "scale": scale,
                    "side": "word",
                    "component": k,
                    "feature": f,
                    "confirmatory": False,
                    "alignment": 0.5,
                    "alignment_beyond_main": 0.5,
                    "alignment_p": 0.5,
                    "shuffle_p": 0.5,
                    "best_of_all_p": 0.5,
                }
                for f in supplement.FEATURES
            ]
    loadings = pd.DataFrame(rows, columns=["scale", "component", "side", "label", "loading"])
    interaction = pd.DataFrame(
        [(s, w, float(rng.standard_normal())) for s in supplement.MEASURES for w in labels],
        columns=["scale", "word", "beta"],
    )
    with pytest.raises(LexlearnError, match="different runs"):
        supplement.word_side(
            loadings, pd.DataFrame(tests), words, interaction, pd.DataFrame(), factors
        )
