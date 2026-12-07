"""`lexlearn.summary`: what the article reads off the stage tables.

Each function is held to a table small enough to work by hand, or to a design whose answer
follows from its symmetry. The last test builds the stage tables from an array with a planted
interaction and reads the planted answer back off the `summary` table.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from lexlearn import schemas, structure, summary, variance
from lexlearn.synthetic import stack_labels


def _crossing() -> np.ndarray:
    """A full crossing of three two-level options over eight learners. `(8, 3)`."""
    return np.array(list(itertools.product((2.0, 4.0), (2.0, 4.0), (0.0, 4174.0))))


def _unit(columns: np.ndarray) -> np.ndarray:
    """Columns centred and brought to unit length."""
    centred = columns - columns.mean(axis=0)
    return centred / np.linalg.norm(centred, axis=0)


def test_variance_shares_of_a_table_worked_by_hand() -> None:
    """Oracle: hand arithmetic. Two learners by three words, cell means 10, 12, 14 and
    12, 16, 20. The grand mean is 14, the learner effects are -2 and +2, the word effects
    -3, 0 and +3, and the interaction is +1, 0, -1 over -1, 0, +1. The squared departures
    from 14 sum to 64: 24 from the learners (3 words times 8), 36 from the words (2 learners
    times 18) and 4 from the interaction."""
    shares = summary.variance_shares(np.array([[10.0, 12.0, 14.0], [12.0, 16.0, 20.0]]))
    assert shares == pytest.approx(
        {"share_alpha": 24 / 64, "share_beta": 36 / 64, "share_h": 4 / 64}, abs=1e-12
    )
    with pytest.raises(ValueError, match="do not vary"):
        summary.variance_shares(np.full((2, 3), 7.0))


def test_interaction_size_undoes_the_spearman_brown_step() -> None:
    """Oracle: the Spearman-Brown formula. A reliability of 0.5 at one seed is
    `3 * 0.5 / (1 + 2 * 0.5) = 0.75` at three. So an `H-hat` of sum of squares 4 with noise sum of
    squares 1 at three seeds, a reliability of 0.75, must give 0.5 back. Its real sum of squares is
    3 over 2 by 6 cells: a root mean square of 0.5."""
    size = summary.interaction_size(4.0, 1.0, n_learners=2, n_words=6, n_seeds=3)
    assert size == pytest.approx({"interaction_rms": 0.5, "reliability_one_seed": 0.5}, abs=1e-12)
    floored = summary.interaction_size(1.0, 2.0, n_learners=2, n_words=6, n_seeds=3)
    assert floored["interaction_rms"] == 0.0 and floored["reliability_one_seed"] < 0.0


def test_space_cosine_is_the_length_of_the_shadow_and_ignores_a_turn() -> None:
    """Oracles: geometry by hand, and an invariant. Over four units, two components along
    (1, -1, 0, 0) and (0, 0, 1, -1). A feature (1, -1, 1, -1) lies in their space: 1. A
    feature (1, 1, -1, -1) stands at right angles to both: 0. A feature (2, 0, -1, -1) has
    length root 6 and a shadow of length root 2: 1 over root 3. Turning the two components
    inside their plane changes none of the three."""
    space = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]) / np.sqrt(2.0)
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    cases = {
        (1.0, -1.0, 1.0, -1.0): 1.0,
        (1.0, 1.0, -1.0, -1.0): 0.0,
        (2.0, 0.0, -1.0, -1.0): 3**-0.5,
    }
    for feature, expected in cases.items():
        assert summary.space_cosine(space, np.array(feature)) == pytest.approx(expected, abs=1e-12)
        assert summary.space_cosine(space @ turn, np.array(feature)) == pytest.approx(
            expected, abs=1e-12
        )


def test_design_overlap_of_a_full_crossing_with_itself_and_with_its_interactions() -> None:
    """Oracles: the symmetry of the design, and an expectation.

    Loadings that are the three options themselves overlap in full, 3. The orderings of
    eight learners that leave a full crossing of three two-level options as it is number
    48: the options trade names in 6 ways and each trades its levels in 2. So exactly 48 of
    the 40,320 orderings reach 3, and p is 1 in 840. Over all orderings a centred direction
    has a squared cosine of 3 / 7 with a space of three, so the mean overlap is 9 / 7.

    Loadings along the products of pairs of options stand at right angles to every option:
    the overlap is 0, every ordering reaches it, and p is 1."""
    options = _crossing()
    found = summary.design_overlap(_unit(options), options, n_shuffles=100, seed=1)
    assert found["design_overlap"] == pytest.approx(3.0, abs=1e-12)
    assert found["design_orderings"] == 40320
    assert found["design_overlap_p"] == pytest.approx(48 / 40320, abs=1e-15)
    assert found["design_overlap_chance"] == pytest.approx(9 / 7, abs=1e-9)
    assert found["design_overlap_next"] < 3.0 - 1e-6

    signs = np.sign(options - options.mean(axis=0))
    pairs = np.column_stack([signs[:, a] * signs[:, b] for a, b in ((0, 1), (0, 2), (1, 2))])
    apart = summary.design_overlap(_unit(pairs), options, n_shuffles=100, seed=1)
    assert apart["design_overlap"] == pytest.approx(0.0, abs=1e-12)
    assert apart["design_overlap_p"] == 1.0
    assert np.isnan(apart["design_overlap_next"])


def test_design_overlap_refuses_options_that_only_change_together() -> None:
    """Two options that are one direction span one direction, not two."""
    options = _crossing()
    twinned = np.column_stack([options[:, 0], 2.0 * options[:, 0], options[:, 2]])
    with pytest.raises(Exception, match="do not span"):
        summary.design_overlap(_unit(options), twinned, n_shuffles=100, seed=1)


def test_contrast_reads_a_planted_direction_and_its_top_quarter() -> None:
    """Oracle: built by hand. Four learners, the last two at the upper level, and eight
    words whose feature runs 1 to 8. `H-hat` is the feature, centred, with a plus sign for
    the upper learners and a minus sign for the lower. The contrast is then twice the
    centred feature: it correlates 1 with the feature, and over the two words above the
    75th percentile (6.25), which are 7 and 8, it averages 2 * (3 - 0.5) = 6. With the
    levels traded the correlation is -1. An option with three levels is refused."""
    feature = np.arange(1.0, 9.0)
    centred = feature - feature.mean()
    h = np.outer([-1.0, -1.0, 1.0, 1.0], centred)
    found = summary.contrast(h, np.array([0.0, 0.0, 5.0, 5.0]), feature)
    assert found == pytest.approx({"r": 1.0, "top": 6.0}, abs=1e-12)
    assert summary.contrast(h, np.array([5.0, 5.0, 0.0, 0.0]), feature)["r"] == pytest.approx(-1.0)
    with pytest.raises(ValueError, match="two levels"):
        summary.contrast(h, np.array([0.0, 1.0, 2.0, 2.0]), feature)


def test_trained_shift_reads_a_slope_built_by_hand() -> None:
    """Oracle: built by hand. Six words. Two keep their count of trained neighbours, one
    goes from none to two (its first), and three had one or more and gain more: the tested
    ones. Their consistency changes by 1, 2 and 3 and their contrast is 10, 12 and 14, a
    line of slope 2. The word that met its first neighbour has a contrast of -5. The held
    column is at right angles to the change, so the held slope is 2 as well.

    Three tested words have six orderings. The slope's size reaches 2 in two of them, the
    true order and its mirror, so the shuffles pass a third of the time: the p must lie
    within four binomial standard errors of 1/3 at 2,000 shuffles, 0.042.

    Fewer than three tested words give no slope, and a count that falls is refused."""
    before, after = np.array([0, 0, 1, 2, 3, 1]), np.array([0, 2, 1, 3, 5, 4])
    was = np.array([np.nan, np.nan, 1.0, 1.0, 1.0, 1.0])
    now = np.array([np.nan, 2.0, 1.0, 2.0, 3.0, 4.0])
    difference = np.array([0.0, -5.0, 0.0, 10.0, 12.0, 14.0])
    held = np.array([0.0, 0.0, 0.0, 1.0, -2.0, 1.0])[:, None]
    found = summary.trained_shift(difference, before, after, was, now, held, 2000, seed=1)
    counts = {"shift_words_gained": 4.0, "shift_words_first": 1.0, "shift_words_tested": 3.0}
    assert {name: found[name] for name in counts} == counts
    assert found["shift_first"] == -5.0
    assert found["shift_slope"] == pytest.approx(2.0, abs=1e-12)
    assert found["shift_slope_held"] == pytest.approx(2.0, abs=1e-9)
    assert abs(found["shift_slope_p"] - 1 / 3) < 0.042

    few = summary.trained_shift(
        difference[:5], before[:5], after[:5], was[:5], now[:5], held[:5], 50, 1
    )
    assert few["shift_words_tested"] == 2 and np.isnan(few["shift_slope"])
    with pytest.raises(ValueError, match="fewer trained neighbours"):
        summary.trained_shift(difference, after, before, was, now, held, 50, 1)


def test_summarise_reads_a_planted_answer_off_the_stage_tables() -> None:
    """A known answer through the real Stage 4 and Stage 5a.

    Eight learners in a full crossing, 150 words, 8 seeds. Three components are planted,
    one along each option, with word loadings at right angles and sizes far above the
    noise. The pre-specified feature is the word loading of the exposure component. So,
    by construction: the learner side of the leading space is the design (an overlap near
    3, at the smallest p eight learners allow), the feature lies in the word space (a
    cosine near 1), and learners at the upper level of exposure are later on words high
    on the feature (a correlation near +1), while the encoder's contrast, whose words are
    at right angles to the feature, shows nothing. Oracles for the bars: the planted
    truth, with room for noise of 0.05 a cell mean against components of size 6 and more.
    The three shares sum to 1 by the algebra of the decomposition."""
    import pandas as pd

    rng = np.random.default_rng(5)
    options = _crossing()
    names = [f"l{i}" for i in range(8)]
    words = [f"w{i:03d}" for i in range(150)]
    learner_side = _unit(options)
    word_side, _ = np.linalg.qr(rng.standard_normal((150, 3)) - 0.0)
    word_side = _unit(word_side)
    word_side, _ = np.linalg.qr(word_side)
    h = sum(
        size * np.outer(learner_side[:, k], word_side[:, k]) for k, size in enumerate((12, 9, 6))
    )
    h = h - h.mean(axis=0) - h.mean(axis=1, keepdims=True) + h.mean()
    values = 16.0 + rng.standard_normal(150)[None, :, None] + h[:, :, None]
    values = values + 0.15 * rng.standard_normal((8, 150, 8))
    array = variance.AcquisitionArray(
        values=values,
        configs=tuple(names),
        words=tuple(words),
        scale="log2",
        stacks=stack_labels(8, 8, 2),
    )
    interaction, accounting = variance.decompose(array, 20, 1)
    _, loadings, _, _ = structure.analyse({"log2": array}, 20, 10, 1)
    table = pd.DataFrame(
        {
            "word": words,
            "role": "core",
            "opc": word_side[:, 2],
            "n_neighbours": rng.standard_normal(150),
            "log_freq": rng.standard_normal(150),
            "length": rng.standard_normal(150),
        }
    )
    learners = pd.DataFrame(
        options, index=names, columns=["encoder_layers", "decoder_layers", "background_words"]
    )
    table["copies"] = 2
    same = pd.DataFrame({"word": words, "n_trained_1": 1, "opc_trained_1": 1.0})
    neighbours = pd.concat([same.assign(background_words=level) for level in (0, 4174)])
    frame = summary.summarise(
        interaction, accounting, loadings, table, neighbours, learners, 100, 1
    )
    schemas.validate(frame, "summary")
    assert not frame.duplicated(subset=list(schemas.PRIMARY_KEYS["summary"])).any()
    found = frame.set_index("statistic")["value"]
    assert found[["share_alpha", "share_beta", "share_h"]].sum() == pytest.approx(1.0, abs=1e-12)
    assert found["space_components"] == 3
    assert found["design_overlap"] > 2.95
    assert found["design_overlap_p"] == pytest.approx(48 / 40320)
    assert found["space_cosine_opc"] > 0.98
    assert found["space_cosine_background_words"] > 0.98
    assert found["contrast_r_background_words"] > 0.95
    assert abs(found["contrast_r_encoder_layers"]) < 0.2
    # No word gained a trained neighbour, so there is nothing to test and no slope.
    assert found["shift_words_gained"] == 0 and found["shift_words_tested"] == 0
    assert found[["shift_first", "shift_slope", "shift_slope_p", "shift_slope_held"]].isna().all()


def test_a_look_that_kept_too_few_components_gets_no_space_rows() -> None:
    """With no interaction planted nothing is kept, so the leading space is not three real
    directions and its rows are left out. The shares, the size and the contrasts need no
    component and are still written. Oracle: the statistic names, as literals."""
    import pandas as pd

    rng = np.random.default_rng(6)
    names, words = [f"l{i}" for i in range(8)], [f"w{i:02d}" for i in range(40)]
    values = 16.0 + rng.standard_normal(40)[None, :, None] + rng.standard_normal((8, 40, 6))
    array = variance.AcquisitionArray(
        values=values,
        configs=tuple(names),
        words=tuple(words),
        scale="log2",
        stacks=stack_labels(8, 6, 2),
    )
    interaction, accounting = variance.decompose(array, 20, 1)
    table = pd.DataFrame(
        {"word": words, "role": "core"} | {f: rng.standard_normal(40) for f in summary.FEATURES}
    )
    learners = pd.DataFrame(
        _crossing(), index=names, columns=["encoder_layers", "decoder_layers", "background_words"]
    )
    empty, none = schemas.empty_frame("loadings"), schemas.empty_frame("neighbours")
    frame = summary.summarise(interaction, accounting, empty, table, none, learners, 100, 1)
    assert sorted(frame["statistic"]) == sorted(
        ["share_alpha", "share_beta", "share_h", "interaction_rms", "reliability_one_seed"]
        + [f"contrast_{kind}_{option}" for kind in ("r", "top") for option in learners.columns]
    )
