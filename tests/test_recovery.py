"""`lexlearn.recovery`: the method run on arrays with a known answer, built from real noise.

Three things are held here. The noise it makes holds no signal and all of the variance it
should. A plant holds exactly what its docstring says. And the whole check, run on a small
array whose answer was planted, gives that answer back.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from lexlearn import LexlearnError, naming, recovery, schemas, variance
from lexlearn.synthetic import stack_labels

LEARNERS, WORDS, SEEDS = 4, 90, 10


def _real(seed: int = 3, strength: float = 1.0):
    """A small array with three planted components, its word features and learner options.

    Four learners leave three centred directions, and all three are planted, at sizes far
    above the noise. The first word feature is the first component's word loading plus
    noise, so the "real" array has a link for the plants to remove or to set.
    """
    import pandas as pd

    rng = np.random.default_rng(seed)
    u, _ = np.linalg.qr(rng.standard_normal((LEARNERS, 3)) - rng.standard_normal((1, 3)))
    u = u - u.mean(axis=0)
    u, _ = np.linalg.qr(u)
    v = rng.standard_normal((WORDS, 3))
    v, _ = np.linalg.qr(v - v.mean(axis=0))
    h = strength * sum(size * np.outer(u[:, k], v[:, k]) for k, size in enumerate((9, 6, 4)))
    values = 15.0 + rng.standard_normal(WORDS)[None, :, None] + h[:, :, None]
    values = values + 0.3 * rng.standard_normal((LEARNERS, WORDS, SEEDS))
    words = tuple(f"w{i:02d}" for i in range(WORDS))
    names = tuple(f"l{i}" for i in range(LEARNERS))
    array = variance.AcquisitionArray(
        values=values,
        configs=names,
        words=words,
        scale="log2",
        stacks=stack_labels(LEARNERS, SEEDS, 2),
    )
    features = pd.DataFrame(
        {
            "opc": v[:, 0] + 0.5 * rng.standard_normal(WORDS),
            "n_neighbours": rng.standard_normal(WORDS),
            "log_freq": rng.standard_normal(WORDS),
            "length": rng.standard_normal(WORDS),
        },
        index=pd.Index(words, name="word"),
    )
    options = pd.DataFrame(
        {"encoder_layers": [2.0, 2.0, 4.0, 4.0], "decoder_layers": [2.0, 4.0, 2.0, 4.0]},
        index=pd.Index(names, name="config"),
    )
    return array, features, options, {word: word for word in words}


def _setup(scales=("log2", "level"), **changes):
    array, features, options, families = _real(**changes)
    return recovery.prepare(
        array,
        features,
        options,
        families,
        scales,
        n_splits=20,
        n_bootstrap=10,
        n_shuffles=19,
        seed=1,
    )


def test_noise_runs_hold_no_signal_and_all_the_variance_they_should() -> None:
    """Two invariants and a refusal.

    No signal: anything a cell's seeds share is removed before the mixing, so adding an
    interaction of any size to every seed leaves the new runs as they were, to rounding.

    All the variance: with `S - 1` new runs the mixing columns span every direction the
    residuals have, so the new runs hold the residuals' whole sum of squares, times the
    scale `(S - 1) / S`. Fewer new runs hold a share of it and never more.

    More than `S - 1` new runs cannot be made."""
    rng = np.random.default_rng(0)
    noise = rng.standard_normal((3, 20, 8))
    signal = 50.0 * rng.standard_normal((3, 20, 1))
    plain = recovery.noise_runs(noise, 6, np.random.default_rng(1))
    lifted = recovery.noise_runs(noise + signal, 6, np.random.default_rng(1))
    np.testing.assert_allclose(lifted, plain, rtol=0, atol=1e-11)
    assert plain.shape == (3, 20, 6)

    residual = noise - noise.mean(axis=2, keepdims=True)
    full = recovery.noise_runs(noise, 7, np.random.default_rng(2))
    np.testing.assert_allclose(
        np.sum(full**2, axis=(1, 2)), np.sum(residual**2, axis=(1, 2)) * 7 / 8, rtol=1e-12
    )
    assert np.all(np.sum(plain**2, axis=(1, 2)) * 8 / 6 <= np.sum(residual**2, axis=(1, 2)))
    for bad in (0, 8):
        with pytest.raises(ValueError, match="new runs"):
            recovery.noise_runs(noise, bad, np.random.default_rng(3))


def test_a_plant_holds_what_it_says() -> None:
    """Oracles: the algebra of each plant.

    Nothing planted is a table of zeros. Planted components are the real ones at their
    debiased sizes, so the singular values of the plant are those sizes. A link plant
    rebuilds the first word loading as `link` times the feature's unit direction plus the
    rest, at right angles to every feature: read back as the first learner loading times
    the plant over the first size, its alignment with the feature is `link`, and with a
    link of 0 its alignment with every other feature is 0 as well."""
    setup = _setup()
    none, three, six, zero, weak, modest = recovery.PLANTS
    assert not recovery.planted_interaction(none, setup).any()
    for plant in (three, six):
        sizes = np.linalg.svd(recovery.planted_interaction(plant, setup), compute_uv=False)
        np.testing.assert_allclose(sizes[:3], setup.sizes[:3], rtol=1e-10)
    for plant in (zero, weak, modest):
        h = recovery.planted_interaction(plant, setup)
        rebuilt = setup.u[:, 0] @ h / setup.sizes[0]
        found = naming.alignment(rebuilt, setup.features["opc"].to_numpy())
        assert found == pytest.approx(plant.link, abs=1e-10)
    h = recovery.planted_interaction(zero, setup)
    rebuilt = setup.u[:, 0] @ h / setup.sizes[0]
    for feature in ("n_neighbours", "log_freq", "length"):
        assert naming.alignment(rebuilt, setup.features[feature].to_numpy()) < 1e-10


def test_prepare_counts_the_new_runs_and_refuses_what_it_cannot_plant() -> None:
    """Oracle: arithmetic. Ten seeds in two stacks leave nine directions, and the most
    that fits in two equal stacks is eight. An array on another look than log2 is
    refused, and so is one with too few seeds for two new runs a stack."""
    import pandas as pd

    setup = _setup()
    assert (setup.n_new, setup.n_stacks) == (8, 2)
    array, features, options, families = _real()
    raw = dataclasses.replace(array, scale="raw")
    with pytest.raises(LexlearnError, match="log2"):
        recovery.prepare(raw, features, options, families, ("log2",), 20, 10, 19, 1)
    few = dataclasses.replace(
        array, values=array.values[:, :, :4], stacks=stack_labels(LEARNERS, 4, 2)
    )
    with pytest.raises(LexlearnError, match="too few"):
        recovery.prepare(few, features, options, families, ("log2",), 20, 10, 19, 1)
    assert isinstance(setup.features, pd.DataFrame)


def test_recover_gives_back_the_planted_answer() -> None:
    """The whole check on a small array, six test arrays a plant. Oracle: what was planted.

    * Nothing planted: the test arrays hold the real array's noise and none of its
      interaction, so their reliability sits near 0 while the real array's is above 0.9.
      A bar of 0.3 leaves the mean of six such arrays ample room.
    * Three components planted at sizes far above the noise: each comes back at a cosine
      of 0.9 or more, and the reliability is near the real one.
    * A link of 0.2 planted: read back within 0.1, and the plant with no link reads lower.

    The table passes its schema, repeats no key, and says how many arrays were run."""
    setup = _setup()
    frame, notes = recovery.recover(setup, arrays=6)
    schemas.validate(frame, "recovery")
    assert not frame.duplicated(subset=list(schemas.PRIMARY_KEYS["recovery"])).any()
    assert notes["new_runs"] == 8 and set(notes["seconds"]) == {p.name for p in recovery.PLANTS}

    def value(plant: str, statistic: str, component: int = 0, scale: str = "log2") -> float:
        rows = frame[
            (frame["plant"] == plant)
            & (frame["scale"] == scale)
            & (frame["component"] == component)
            & (frame["statistic"] == statistic)
        ]
        assert len(rows) == 1, (plant, statistic, component, scale)
        return float(rows["value"].iloc[0])

    array = setup.real
    real_h = variance.double_centre(variance.cell_means(array.values)).h
    real_rho = variance.reliability(real_h, variance.split_nulls(array.values, 20, 1))
    assert real_rho > 0.9
    for plant in recovery.PLANTS:
        assert value(plant.name, "arrays") == 6
    assert value("none", "planted_rank") == 0
    assert value("none", "reliability_mean") < 0.3
    assert np.isnan(value("none", "link_planted"))
    assert value("components_3", "reliability_mean") > 0.85
    for component in (1, 2, 3):
        assert value("components_3", "recovery_median", component) > 0.9
        assert 0.0 <= value("components_3", "stability_word_median", component) <= 1.0
    assert abs(value("link_0.2", "link_median") - value("link_0.2", "link_planted")) < 0.1
    assert value("link_0", "link_planted") < value("link_0.2", "link_planted")
    assert value("link_0", "link_median") < value("link_0.2", "link_median")


def test_the_number_of_workers_changes_no_value() -> None:
    """Invariant: an array's noise comes from its own stream, so two processes give the
    table one gives. Two plants, two arrays each."""
    setup = _setup(scales=("log2",))
    plants = (recovery.PLANTS[0], recovery.PLANTS[3])
    alone, _ = recovery.recover(setup, plants=plants, arrays=2, workers=1)
    shared, _ = recovery.recover(setup, plants=plants, arrays=2, workers=2)
    assert alone.equals(shared)
    with pytest.raises(ValueError, match="not one of the plants"):
        recovery.recover(setup, plants=(recovery.Plant("made_up", 1, None, 1),), arrays=1)
