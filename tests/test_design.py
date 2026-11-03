"""`lexlearn.design`: the runs of the crossed array, their stacks, and the seed budget that
sizes it.

The run list fails quietly when it is wrong. A seed shared by two runs still trains, and the
seed-split null then understates the noise. A seed count off by a factor still produces a
design table that looks reasonable. So does a run cut out of every stack, or sitting in the
wrong one. So the enumeration is checked against hand counts, and the budget formulas against
the outline's own anchors, exact arithmetic and a simulation.
"""

from __future__ import annotations

import dataclasses
import math
import re
from fractions import Fraction

import numpy as np
import pytest

from lexlearn import LexlearnError, schemas
from lexlearn.config import RootConfig, derive_seed
from lexlearn.design import (
    NAMING_MULTIPLE,
    RunSpec,
    StackSpec,
    build_design,
    detection_threshold,
    expected_alignment,
    learner_features,
    make_run_id,
    run_specs,
    seeds_to_detect,
    seeds_to_name,
    stack_of,
    stack_specs,
)

#: Two learners that differ in every option, each value written out by hand.
LEARNER_A = {
    "name": "a",
    "d_model": 128,
    "nhead": 4,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "mixing_layers": 1,
    "d_embedding": 4,
    "background_words": 0,
}
LEARNER_B = {
    "name": "b.x",
    "d_model": 64,
    "nhead": 2,
    "encoder_layers": 3,
    "decoder_layers": 1,
    "mixing_layers": 2,
    "d_embedding": 8,
    "background_words": 50,
}

#: The learner side of Stage 5b, in the order `config.LearnerConfig` declares it.
ALL_FEATURES = [
    "d_model",
    "nhead",
    "encoder_layers",
    "decoder_layers",
    "mixing_layers",
    "d_embedding",
    "background_words",
]


def _config(*learners: dict, seeds: int = 3, stacks: int = 1) -> RootConfig:
    """A config of these learners. A background list is named, since `LEARNER_B` asks for
    background words and a config refuses that without one. No file is read through it.

    One stack per learner unless a test asks for more: a config refuses a seed count its
    stacks cannot split evenly, and the run tests below use odd counts."""
    return RootConfig.model_validate(
        {
            "words": {"background_source": "cyplex_7to9"},
            "learners": list(learners),
            "design": {"seeds": seeds, "stacks": stacks},
        }
    )


# --------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------


def test_run_id_form() -> None:
    """Oracle: the stated form, `<config>-s<seed>` with the seed padded to four digits."""
    assert make_run_id("e2d2", 7) == "e2d2-s0007"
    assert make_run_id("b.x", 24) == "b.x-s0024"
    assert make_run_id("e2d2", 12345) == "e2d2-s12345"


def test_runs_are_enumerated_config_first_then_seed() -> None:
    """Oracle: the six runs of two learners by three seeds, written out by hand."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=3)

    specs = run_specs(cfg)

    assert [spec.run_id for spec in specs] == [
        "a-s0001",
        "a-s0002",
        "a-s0003",
        "b.x-s0001",
        "b.x-s0002",
        "b.x-s0003",
    ]
    assert [spec.config for spec in specs] == ["a", "a", "a", "b.x", "b.x", "b.x"]
    assert [spec.config_idx for spec in specs] == [0, 0, 0, 1, 1, 1]
    assert [spec.seed for spec in specs] == [1, 2, 3, 1, 2, 3]
    assert all(spec.learner is cfg.learners[spec.config_idx] for spec in specs)


def test_run_spec_cannot_be_changed() -> None:
    """A run's seeds are fixed once enumerated. Oracle: the dataclass is frozen."""
    spec = run_specs(_config(LEARNER_A))[0]

    assert isinstance(spec, RunSpec)
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.init_seed = 1  # type: ignore[misc]


def test_design_has_one_valid_row_per_run(base_config, smoke_config) -> None:
    """Oracle: `L * S` counted from the config, the `design` schema, and the id form. Each id
    must read back as its own row's configuration and seed."""
    form = re.compile(r"^(?P<config>[a-z0-9][a-z0-9_.+]*)-s(?P<seed>\d{4,})$")
    for cfg in (base_config, smoke_config, _config(LEARNER_A, LEARNER_B, seeds=5)):
        design = build_design(cfg)

        assert len(design) == len(cfg.learners) * cfg.design.seeds
        schemas.validate(design, "design")
        assert list(design.columns) == list(schemas.column_names("design"))
        assert design["run_id"].is_unique
        for run_id, config, seed in zip(
            design["run_id"], design["config"], design["seed"], strict=True
        ):
            match = form.fullmatch(run_id)
            assert match is not None, run_id
            assert match["config"] == config
            assert int(match["seed"]) == seed
        assert sorted(set(design["seed"])) == list(range(1, cfg.design.seeds + 1))


def test_design_rows_follow_run_specs() -> None:
    """The table and the run list are one enumeration. Oracle: `run_specs`, row for row."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=4)

    design = build_design(cfg)

    specs = run_specs(cfg)
    assert list(design["run_id"]) == [spec.run_id for spec in specs]
    assert list(design["config_idx"]) == [spec.config_idx for spec in specs]
    assert list(design["init_seed"]) == [spec.init_seed for spec in specs]
    assert list(design["order_seed"]) == [spec.order_seed for spec in specs]


def test_design_repeats_each_learners_options() -> None:
    """Oracle: the hand-written option values above. The two learners differ in every option,
    so a row carrying the other learner's value cannot pass. The option columns are exactly
    the seven written above: capacity and exposure, and nothing else."""
    design = build_design(_config(LEARNER_A, LEARNER_B, seeds=3))

    bookkeeping = {"run_id", "config", "config_idx", "seed", "init_seed", "order_seed"}
    bookkeeping |= {"stack", "stack_position", "dropout_seed"}
    assert set(design.columns) - bookkeeping == set(LEARNER_A) - {"name"}
    for learner in (LEARNER_A, LEARNER_B):
        rows = design[design["config"] == learner["name"]]
        assert len(rows) == 3
        for option, value in learner.items():
            if option != "name":
                assert rows[option].tolist() == [value] * 3, option


def test_the_learning_schedule_is_no_column_and_no_learner_feature() -> None:
    """One schedule serves every learner, so it does not say which learner a run is. Oracle:
    a planted change. A config whose schedule differs in every key gives the same design
    table, cell for cell, and the same learner features, and no schedule key names a column.
    A design on disk therefore cannot tell one schedule from another. Telling them apart is
    the job of a run's fingerprint (`tests/test_train.py`)."""
    import pandas as pd

    from lexlearn.config import ScheduleConfig

    cfg = _config(LEARNER_A, LEARNER_B, seeds=3)
    other = ScheduleConfig(
        batch_size=64,
        warmup_updates=8,
        peak_rate=0.004,
        floor_rate=0.002,
        decline_examples=4096,
        plan_examples=8192,
        weight_decay=0.1,
    )
    assert not set(cfg.schedule.model_dump().items()) & set(other.model_dump().items())
    rescheduled = cfg.model_copy(update={"schedule": other})

    pd.testing.assert_frame_equal(build_design(rescheduled), build_design(cfg))
    pd.testing.assert_frame_equal(learner_features(rescheduled), learner_features(cfg))
    assert not set(ScheduleConfig.model_fields) & set(schemas.column_names("design"))


def test_an_option_without_a_column_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """A learner option the schema does not declare must not vanish from the table. Oracle: a
    planted gap, the schema with `d_embedding` taken out."""
    cfg = _config(LEARNER_A)
    build_design(cfg)

    thinned = tuple(spec for spec in schemas.SCHEMAS["design"] if spec.name != "d_embedding")
    monkeypatch.setitem(schemas.SCHEMAS, "design", thinned)

    with pytest.raises(ValueError, match="undeclared column 'd_embedding'"):
        build_design(cfg)


def test_seeds_come_from_their_own_streams() -> None:
    """Oracle: `config.derive_seed` on the stream the contract names for each column. Swapped
    streams, or the replicate index used as a seed, fail here."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6)

    for spec in run_specs(cfg):
        assert spec.init_seed == derive_seed(spec.config, "init", spec.seed)
        assert spec.order_seed == derive_seed(spec.config, "order", spec.seed)
        assert spec.init_seed != spec.seed and spec.order_seed != spec.seed


def test_no_seed_is_shared_anywhere_in_the_table(base_config) -> None:
    """No run's randomness is shared with another's: the seed-split null rests on it. Oracle:
    an exact count. `L * S` runs with two seeds each give `2 * L * S` distinct values."""
    design = build_design(base_config)

    seeds = design["init_seed"].tolist() + design["order_seed"].tolist()
    assert len(set(seeds)) == 2 * len(design)
    assert min(seeds) >= 1


def _plant_repeat(monkeypatch: pytest.MonkeyPatch, taker: tuple, giver: tuple) -> None:
    """Make the design derive, for `taker`, the seed that `giver` gets.

    Both are `(config, stream, index)`. Every other seed is the real one.
    """

    def planted(config: str, stream: str, index: int) -> int:
        asked = (config, stream, index)
        return derive_seed(*(giver if asked == taker else asked))

    monkeypatch.setattr("lexlearn.design.derive_seed", planted)


@pytest.mark.parametrize("stream", ["init", "order"])
@pytest.mark.parametrize(
    ("taker", "giver", "first", "second"),
    [
        (("b.x", 2), ("a", 3), "a-s0003", "b.x-s0002"),  # two learners
        (("a", 4), ("a", 1), "a-s0001", "a-s0004"),  # two replicates of one learner
    ],
)
def test_two_runs_on_one_seed_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    stream: str,
    taker: tuple,
    giver: tuple,
    first: str,
    second: str,
) -> None:
    """Two runs that share an init seed, or share an order seed, are not independent
    replicates, and the seed-split null would count them as two. Oracle: a planted repeat.
    One run is handed another run's seed on one stream. The error must name both runs, the
    stream and the value, in the design's order, and the table must be refused with the list.

    The control is the same config with nothing planted: it enumerates all eight runs.
    """
    cfg = _config(LEARNER_A, LEARNER_B, seeds=4)
    assert len(run_specs(cfg)) == 8
    shared = derive_seed(giver[0], stream, giver[1])

    _plant_repeat(monkeypatch, (taker[0], stream, taker[1]), (giver[0], stream, giver[1]))

    for function in (run_specs, build_design):
        with pytest.raises(LexlearnError) as caught:
            function(cfg)
        message = str(caught.value)
        assert f"runs {first} and {second} share {stream} seed {shared}" in message
        assert "Rename" in message
        other = "order" if stream == "init" else "init"
        assert f"{other} seed" not in message


def test_an_init_seed_equal_to_an_order_seed_is_not_a_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The two streams feed different draws, so a value met once on each is shared by nothing.
    Oracle: a planted cross-stream repeat, with the plant checked. One run's order seed is
    made equal to another run's init seed. The runs must still be enumerated, and the two
    equal values must be there to see, or the test would pass with nothing planted."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=4)
    _plant_repeat(monkeypatch, ("b.x", "order", 2), ("a", "init", 3))

    specs = {spec.run_id: spec for spec in run_specs(cfg)}

    assert len(specs) == 8
    assert specs["b.x-s0002"].order_seed == specs["a-s0003"].init_seed
    assert len(build_design(cfg)) == 8


def test_a_real_repeat_at_array_size_is_refused() -> None:
    """Seeds are 31-bit hashes, so repeats happen at the outline's anchor size, 20 learners by
    385 seeds: among 7,700 values the chance of one on a stream is 1.4%. Oracle: sha256 itself, nothing planted.
    Replicate 250 of a learner named `v000n12` and replicate 144 of one named `v000n18`
    derive the same init seed, which this test checks first. A design that holds both runs
    must be refused, and one that stops a replicate short of the pair must not."""
    assert derive_seed("v000n12", "init", 250) == derive_seed("v000n18", "init", 144) == 1761625299
    learners = ({**LEARNER_A, "name": "v000n12"}, {**LEARNER_B, "name": "v000n18"})

    assert len(run_specs(_config(*learners, seeds=249))) == 2 * 249
    with pytest.raises(
        LexlearnError, match=r"runs v000n12-s0250 and v000n18-s0144 share init seed 1761625299"
    ):
        run_specs(_config(*learners, seeds=250))


def test_two_calls_give_identical_frames(base_config) -> None:
    """Oracle: determinism. Nothing in the enumeration may depend on the process or the call."""
    import pandas as pd

    pd.testing.assert_frame_equal(build_design(base_config), build_design(base_config))
    assert run_specs(base_config) == run_specs(base_config)


def test_a_config_without_learners_is_refused() -> None:
    """Oracle: the stated contract. An empty array is an error, not an empty table."""
    empty = RootConfig()

    for function in (run_specs, build_design, learner_features):
        with pytest.raises(LexlearnError, match="no learners"):
            function(empty)


# --------------------------------------------------------------------------
# The stacks
# --------------------------------------------------------------------------

#: The dropout seeds of the two learners above, stacks 1 to 3, worked outside the package:
#: `printf '%s' a:dropout:1 | sha256sum` begins `d164723842cf947d`, and those eight bytes as
#: one whole number, modulo `2 ** 31 - 1`, plus 1, are the first value (`bc`). The same
#: steps give 1761625299 for the two init seeds that the real repeat above pins.
DROPOUT_A = [1704491249, 1949270892, 694570977]
DROPOUT_B = [1838513875, 1609462431, 1511554806]

#: The columns of the `design` table that say where a run sits.
STACK_COLUMNS = ["stack", "stack_position", "dropout_seed"]


def _members(stacks: list[StackSpec]) -> list[tuple[str, list[str]]]:
    """Each stack's id beside the run ids of its members, in the order given."""
    return [(stack.stack_id, [run.run_id for run in stack.members]) for stack in stacks]


def test_stacks_hold_consecutive_seeds_of_one_learner() -> None:
    """Oracle: every stack and its members, written out by hand, for two learners by six
    seeds cut into two stacks and into three. Learners come in `learners:` order, then
    stacks 1 to `K`, and stack `k` holds seeds `(k - 1) * S / K + 1` to `k * S / K`."""
    by_two = stack_specs(_config(LEARNER_A, LEARNER_B, seeds=6, stacks=2))

    assert _members(by_two) == [
        ("a-k01", ["a-s0001", "a-s0002", "a-s0003"]),
        ("a-k02", ["a-s0004", "a-s0005", "a-s0006"]),
        ("b.x-k01", ["b.x-s0001", "b.x-s0002", "b.x-s0003"]),
        ("b.x-k02", ["b.x-s0004", "b.x-s0005", "b.x-s0006"]),
    ]
    assert [(stack.config, stack.config_idx, stack.index) for stack in by_two] == [
        ("a", 0, 1),
        ("a", 0, 2),
        ("b.x", 1, 1),
        ("b.x", 1, 2),
    ]

    by_three = stack_specs(_config(LEARNER_A, LEARNER_B, seeds=6, stacks=3))

    assert _members(by_three) == [
        ("a-k01", ["a-s0001", "a-s0002"]),
        ("a-k02", ["a-s0003", "a-s0004"]),
        ("a-k03", ["a-s0005", "a-s0006"]),
        ("b.x-k01", ["b.x-s0001", "b.x-s0002"]),
        ("b.x-k02", ["b.x-s0003", "b.x-s0004"]),
        ("b.x-k03", ["b.x-s0005", "b.x-s0006"]),
    ]


@pytest.mark.parametrize(
    ("seeds", "stacks"), [(6, 1), (6, 2), (6, 3), (6, 6), (5, 1), (24, 2), (30, 5), (250, 2)]
)
def test_every_run_sits_in_exactly_one_stack(seeds: int, stacks: int) -> None:
    """Oracle: the partition, checked against `run_specs`. Read in order, the members of the
    stacks are the runs of the array: each run once, none left out, none moved. Every
    learner has `K` stacks, all of `S / K` runs, each of one learner, and stack `k` holds the
    seeds the rule names, worked here from `S` and `K` alone."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=seeds, stacks=stacks)

    cut = stack_specs(cfg)

    assert [run for stack in cut for run in stack.members] == run_specs(cfg)
    assert [(stack.config, stack.index) for stack in cut] == [
        (name, index) for name in ("a", "b.x") for index in range(1, stacks + 1)
    ]
    for stack in cut:
        assert isinstance(stack, StackSpec) and isinstance(stack.members, tuple)
        assert {run.config for run in stack.members} == {stack.config}
        first = (stack.index - 1) * seeds // stacks + 1
        last = stack.index * seeds // stacks
        assert last - first + 1 == seeds // stacks
        assert [run.seed for run in stack.members] == list(range(first, last + 1))


def test_the_shipped_designs_are_cut_into_whole_stacks(base_config, smoke_config) -> None:
    """Oracle: the two files read by eye. `configs/base.yaml` has eight learners by 48 seeds
    in four stacks, so thirty-two stacks of 12. `configs/smoke.yaml` has two learners by four
    seeds in two stacks, so four stacks of 2. In both, the stacks read in order are the
    runs."""
    for cfg, n_stacks, size in ((base_config, 32, 12), (smoke_config, 4, 2)):
        cut = stack_specs(cfg)

        assert [len(stack.members) for stack in cut] == [size] * n_stacks
        assert [run for stack in cut for run in stack.members] == run_specs(cfg)


def test_a_stack_cannot_be_changed() -> None:
    """A stack's members and its seed are fixed once enumerated. Oracle: the dataclass is
    frozen, and its members are a tuple."""
    stack = stack_specs(_config(LEARNER_A, seeds=4, stacks=2))[0]

    with pytest.raises(dataclasses.FrozenInstanceError):
        stack.dropout_seed = 1  # type: ignore[misc]
    with pytest.raises(TypeError):
        stack.members[0] = stack.members[1]  # type: ignore[index]


def test_each_stack_has_its_own_id_and_its_own_dropout_seed(base_config) -> None:
    """Oracle: an exact count, `config.derive_seed` on the stream and index the contract
    names, and two values worked by hand. `configs/base.yaml` has eight learners in four stacks
    each: thirty-two stacks, thirty-two ids, thirty-two dropout seeds, none met twice. Each seed is the
    `dropout` stream's at the stack's number within its learner, so a number that ran on
    over the whole design fails here, and so does the number itself used as a seed.

    The hand values are stacks 1 and 2 of `e2d2`, worked outside the package as
    `tests/test_config.py` sets out. And no stack id is a run id."""
    stacks = stack_specs(base_config)

    assert len(stacks) == 32
    assert len({stack.stack_id for stack in stacks}) == 32
    assert len({stack.dropout_seed for stack in stacks}) == 32
    for stack in stacks:
        assert stack.stack_id == f"{stack.config}-k{stack.index:02d}"
        assert stack.dropout_seed == derive_seed(stack.config, "dropout", stack.index)
        assert stack.index in (1, 2, 3, 4) and stack.dropout_seed != stack.index
    assert [(stack.stack_id, stack.dropout_seed) for stack in stacks[:2]] == [
        ("e2d2-k01", 1810526674),
        ("e2d2-k02", 1361202431),
    ]
    run_ids = {spec.run_id for spec in run_specs(base_config)}
    assert len(run_ids) == 384 and not run_ids & {stack.stack_id for stack in stacks}


@pytest.mark.parametrize(
    ("taker", "giver", "first", "second", "who"),
    [
        (("b.x", 2), ("a", 1), "a-k01", "b.x-k02", "Rename learner a or learner b.x and"),
        (("a", 3), ("a", 1), "a-k01", "a-k03", "Rename learner a and"),
    ],
    ids=["two learners", "two stacks of one learner"],
)
def test_two_stacks_on_one_dropout_seed_are_refused(
    monkeypatch: pytest.MonkeyPatch,
    taker: tuple,
    giver: tuple,
    first: str,
    second: str,
    who: str,
) -> None:
    """Two stacks that share a dropout seed would deal their masks from one random stream,
    and their runs would be counted as independent all the same. Oracle: a planted repeat.
    One stack is handed another stack's dropout seed. The error must name both stacks, the
    stream and the value, in the design's order, and the learner to rename. Every
    enumeration must refuse: the runs, the stacks and the table.

    The control is the same config with nothing planted: it enumerates all six stacks.
    """
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6, stacks=3)
    assert len(stack_specs(cfg)) == 6
    shared = derive_seed(giver[0], "dropout", giver[1])

    _plant_repeat(monkeypatch, (taker[0], "dropout", taker[1]), (giver[0], "dropout", giver[1]))

    for function in (run_specs, stack_specs, build_design):
        with pytest.raises(LexlearnError) as caught:
            function(cfg)
        message = str(caught.value)
        assert f"stacks {first} and {second} share dropout seed {shared}" in message
        assert who in message
        assert "init seed" not in message and "order seed" not in message


def test_a_dropout_seed_equal_to_a_runs_order_seed_is_not_a_repeat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stack's dropout seed goes to torch's generator and a run's order seed to a numpy
    generator of the run's own, so a value met once among each is shared by nothing.
    Oracle: a planted cross-stream repeat, with the plant checked. One stack's dropout seed
    is made equal to a run's order seed. The array must still be enumerated, and the two
    equal values must be there to see, or the test would pass with nothing planted."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6, stacks=3)
    _plant_repeat(monkeypatch, ("b.x", "dropout", 2), ("a", "order", 3))

    stacks = {stack.stack_id: stack for stack in stack_specs(cfg)}
    runs = {spec.run_id: spec for spec in run_specs(cfg)}

    assert len(stacks) == 6 and len(runs) == 12
    assert stacks["b.x-k02"].dropout_seed == runs["a-s0003"].order_seed
    assert len(build_design(cfg)) == 12


@pytest.mark.parametrize(
    ("taker", "giver", "stack", "run", "who"),
    [
        (("b.x", 2), ("a", 3), "b.x-k02", "a-s0003", "Rename learner a or learner b.x and"),
        (("a", 1), ("b.x", 5), "a-k01", "b.x-s0005", "Rename learner a or learner b.x and"),
        (("a", 3), ("a", 2), "a-k03", "a-s0002", "Rename learner a and"),
        (("a", 2), ("a", 3), "a-k02", "a-s0003", "Rename learner a and"),
    ],
    ids=[
        "a run of an earlier learner",
        "a run of a later learner",
        "a run in another stack of its learner",
        "one of its own members",
    ],
)
def test_a_dropout_seed_that_is_a_runs_init_seed_is_refused(
    monkeypatch: pytest.MonkeyPatch,
    taker: tuple,
    giver: tuple,
    stack: str,
    run: str,
    who: str,
) -> None:
    """A stack's dropout seed and a run's init seed both seed torch's one generator: building
    a model draws its starting weights from it, and a stack then deals every mask from it.
    Equal seeds would make one run's weights and one stack's masks two readings of one
    random stream. Oracle: a planted repeat across the two streams. One stack is handed a
    run's init seed for its dropout seed. The error must name the stack, the run and the
    value, and the learner to rename, in the array's order whichever of the two comes
    first. Every enumeration must refuse: the runs, the stacks and the table.

    The four cases are a run of an earlier learner, of a later learner, of another stack of
    the stack's own learner, and one of the stack's own members: of six seeds in three
    stacks, stack 2 holds seeds 3 and 4. The seed is refused wherever the run sits, because
    the generator is the process's and not the stack's.

    The control is the same config with nothing planted: it enumerates all six stacks.

    Catches: the refusal left out, and a refusal that looks only among the stack's own
    members."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6, stacks=3)
    assert len(stack_specs(cfg)) == 6 and len(run_specs(cfg)) == 12
    shared = derive_seed(giver[0], "init", giver[1])

    _plant_repeat(monkeypatch, (taker[0], "dropout", taker[1]), (giver[0], "init", giver[1]))

    for function in (run_specs, stack_specs, build_design):
        with pytest.raises(LexlearnError) as caught:
            function(cfg)
        message = str(caught.value)
        assert (
            f"the dropout seed of stack {stack} is the init seed of run {run}, {shared}" in message
        )
        assert who in message
        assert "share" not in message


def test_two_stacks_on_one_dropout_seed_are_refused_before_a_dropout_seed_on_an_init_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An array wrong in two ways is refused for the earlier fault, and which one that is
    belongs to the contract. Oracle: two planted repeats at once. Stacks 1 and 2 of learner
    `a` are both handed the init seed of run `a-s0005` for their dropout seed. Two stacks
    then share a dropout seed, and that seed is a run's init seed. The refusal must be the
    one for the two stacks, which names no run.

    The control is one of the two plants alone, which the test above shows is refused as a
    dropout seed on an init seed."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6, stacks=3)
    shared = derive_seed("a", "init", 5)

    def planted(config: str, stream: str, index: int) -> int:
        if (config, stream) == ("a", "dropout") and index in (1, 2):
            return shared
        return derive_seed(config, stream, index)

    monkeypatch.setattr("lexlearn.design.derive_seed", planted)

    with pytest.raises(LexlearnError) as caught:
        run_specs(cfg)
    message = str(caught.value)
    assert f"stacks a-k01 and a-k02 share dropout seed {shared}" in message
    assert "init seed" not in message


def test_stacks_are_refused_when_the_runs_are(monkeypatch: pytest.MonkeyPatch) -> None:
    """The stacks are cut from the run list, so what refuses the runs refuses the stacks.
    Oracle: the two refusals of `run_specs`, each planted: a config with no learners, and
    two runs handed one init seed."""
    with pytest.raises(LexlearnError, match="no learners"):
        stack_specs(RootConfig())

    cfg = _config(LEARNER_A, LEARNER_B, seeds=4, stacks=2)
    assert len(stack_specs(cfg)) == 4
    _plant_repeat(monkeypatch, ("b.x", "init", 2), ("a", "init", 3))
    with pytest.raises(LexlearnError, match="runs a-s0003 and b.x-s0002 share init seed"):
        stack_specs(cfg)


def test_stack_of_finds_the_stack_that_holds_a_run() -> None:
    """Oracle: hand cases, the first and the last run of every stack of two learners by six
    seeds in two stacks. A lookup that is off by one at a stack's edge fails on one of them,
    and so does one that goes by the learner alone."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6, stacks=2)
    runs = {spec.run_id: spec for spec in run_specs(cfg)}
    by_hand = {
        "a-s0001": "a-k01",
        "a-s0003": "a-k01",
        "a-s0004": "a-k02",
        "a-s0006": "a-k02",
        "b.x-s0001": "b.x-k01",
        "b.x-s0003": "b.x-k01",
        "b.x-s0004": "b.x-k02",
        "b.x-s0006": "b.x-k02",
    }

    for run_id, stack_id in by_hand.items():
        stack = stack_of(runs[run_id], cfg)

        assert stack.stack_id == stack_id
        assert runs[run_id] in stack.members
        assert stack in stack_specs(cfg)


def test_stack_of_refuses_a_run_that_is_not_in_the_design() -> None:
    """Oracle: the stated contract, with two planted strangers. Seed 7 of an array of eight
    seeds has no stack in an array of six. And a run that carries an id of this array under
    another init seed is not this array's run: handing back the stack of the array's own run
    would answer for a run nobody enumerated. The control is the array's own run."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=6, stacks=2)
    own = run_specs(cfg)[0]
    assert stack_of(own, cfg).stack_id == "a-k01"

    seventh = run_specs(_config(LEARNER_A, LEARNER_B, seeds=8, stacks=2))[6]
    assert seventh.run_id == "a-s0007"
    with pytest.raises(LexlearnError, match="run a-s0007 is not a run of the design"):
        stack_of(seventh, cfg)

    reseeded = dataclasses.replace(own, init_seed=own.init_seed + 1)
    with pytest.raises(LexlearnError, match="run a-s0001 is not a run of the design"):
        stack_of(reseeded, cfg)


def test_the_design_table_says_where_each_run_sits() -> None:
    """Oracle: the three columns written out by hand for two learners by six seeds in three
    stacks, with the dropout seeds worked outside the package (`DROPOUT_A`, `DROPOUT_B`).
    The table must still pass its schema, and the three columns carry the dtypes of the
    seed columns beside them."""
    design = build_design(_config(LEARNER_A, LEARNER_B, seeds=6, stacks=3))

    schemas.validate(design, "design")
    assert list(design.columns[-3:]) == STACK_COLUMNS
    assert design["stack"].tolist() == [1, 1, 2, 2, 3, 3] * 2
    assert design["stack_position"].tolist() == [1, 2] * 6
    assert design["dropout_seed"].tolist() == [
        seed for seeds in (DROPOUT_A, DROPOUT_B) for seed in seeds for _ in range(2)
    ]
    assert [str(design[column].dtype) for column in STACK_COLUMNS] == ["int32", "int32", "int64"]
    assert str(design["seed"].dtype) == "int32" and str(design["order_seed"].dtype) == "int64"


def test_one_stack_holds_every_run_of_its_learner() -> None:
    """`design.stacks: 1`. Oracle: by hand, two learners by five seeds. Each learner has one
    stack, its runs sit in it at places 1 to 5, and all five rows carry the one dropout seed
    of stack 1. An odd count is split evenly by one stack and by nothing else."""
    cfg = _config(LEARNER_A, LEARNER_B, seeds=5, stacks=1)

    assert _members(stack_specs(cfg)) == [
        ("a-k01", ["a-s0001", "a-s0002", "a-s0003", "a-s0004", "a-s0005"]),
        ("b.x-k01", ["b.x-s0001", "b.x-s0002", "b.x-s0003", "b.x-s0004", "b.x-s0005"]),
    ]
    design = build_design(cfg)
    schemas.validate(design, "design")
    assert design["stack"].tolist() == [1] * 10
    assert design["stack_position"].tolist() == [1, 2, 3, 4, 5] * 2
    assert design["dropout_seed"].tolist() == [DROPOUT_A[0]] * 5 + [DROPOUT_B[0]] * 5


def test_the_number_of_stacks_changes_no_run() -> None:
    """How the runs are stacked decides nothing about a run: not its id, its learner or
    either of its seeds. Oracle: equality across four layouts of one array, six seeds in 1,
    2, 3 and 6 stacks. The run list is the same list, and so is every column of the table
    but the three that say where a run sits. The control: those three do differ, so the
    layouts are not one layout under four names."""
    import pandas as pd

    layouts = {
        stacks: _config(LEARNER_A, LEARNER_B, seeds=6, stacks=stacks) for stacks in (1, 2, 3, 6)
    }
    reference = run_specs(layouts[1])
    kept = [name for name in schemas.column_names("design") if name not in STACK_COLUMNS]
    assert len(reference) == 12 and len(kept) == len(schemas.column_names("design")) - 3

    for cfg in layouts.values():
        assert run_specs(cfg) == reference
        pd.testing.assert_frame_equal(build_design(cfg)[kept], build_design(layouts[1])[kept])
    placed = [build_design(cfg)[STACK_COLUMNS].to_numpy().tolist() for cfg in layouts.values()]
    assert all(one != other for one, other in zip(placed, placed[1:], strict=False))


def test_the_seed_count_and_the_stack_count_both_place_a_run() -> None:
    """Oracle: by hand, replicate 13 of one learner in two stacks. Of 24 seeds, stack 2 holds
    13 to 24 and it is that stack's first run. Of 26, stack 1 holds 1 to 13 and it is that
    stack's last. Its id and its two seeds are the same in both arrays."""
    places, thirteenth = {}, {}
    for seeds in (24, 26):
        cfg = _config(LEARNER_A, seeds=seeds, stacks=2)
        design = build_design(cfg).set_index("run_id")
        places[seeds] = design.loc["a-s0013", ["stack", "stack_position"]].tolist()
        thirteenth[seeds] = run_specs(cfg)[12]
        assert stack_of(thirteenth[seeds], cfg).index == places[seeds][0]

    assert places == {24: [2, 1], 26: [1, 13]}
    assert thirteenth[24] == thirteenth[26] and thirteenth[24].run_id == "a-s0013"


# --------------------------------------------------------------------------
# Learner features
# --------------------------------------------------------------------------


def test_learner_features_on_base_cross_the_two_depths_with_exposure(base_config) -> None:
    """Oracle: `configs/base.yaml` read by eye. Eight learners cross encoder depth 2 or 4 with
    decoder depth 2 or 4, each on the core alone and on all 4,174 background words. The
    bottleneck and every other option are the same for all eight, so none is a feature.

    The crossing is full, so each option varies on its own: no two options are correlated
    at all, which is what lets one be told from another."""
    features = learner_features(base_config)

    assert list(features.columns) == ["encoder_layers", "decoder_layers", "background_words"]
    assert features.index.tolist() == [
        "e2d2",
        "e2d4",
        "e4d2",
        "e4d4",
        "e2d2b4174",
        "e2d4b4174",
        "e4d2b4174",
        "e4d4b4174",
    ]
    assert features.index.name == "config"
    assert features.to_numpy().tolist() == [
        [2.0, 2.0, 0.0],
        [2.0, 4.0, 0.0],
        [4.0, 2.0, 0.0],
        [4.0, 4.0, 0.0],
        [2.0, 2.0, 4174.0],
        [2.0, 4.0, 4174.0],
        [4.0, 2.0, 4174.0],
        [4.0, 4.0, 4174.0],
    ]
    assert set(map(str, features.dtypes)) == {"float64"}
    correlation = features.corr().to_numpy()
    assert np.abs(correlation[~np.eye(3, dtype=bool)]).max() < 1e-12


def test_learner_features_hold_every_varied_option_as_a_number() -> None:
    """Oracle: hand values, the options of the two learners above as floats. Every option
    varies here, so every feature must appear, each under the option's own name."""
    features = learner_features(_config(LEARNER_A, LEARNER_B))

    assert list(features.columns) == ALL_FEATURES
    assert features.index.tolist() == ["a", "b.x"]
    assert set(map(str, features.dtypes)) == {"float64"}
    assert features["d_model"].tolist() == [128.0, 64.0]
    assert features["d_embedding"].tolist() == [4.0, 8.0]
    assert features["background_words"].tolist() == [0.0, 50.0]


def test_an_option_nobody_varied_is_dropped() -> None:
    """Oracle: hand cases. Two learners that differ in the bottleneck alone keep that one
    column, and one learner alone keeps none."""
    other_width = {**LEARNER_A, "name": "a2", "d_embedding": 8}

    assert list(learner_features(_config(LEARNER_A, other_width)).columns) == ["d_embedding"]

    alone = learner_features(_config(LEARNER_A))
    assert alone.shape == (1, 0)
    assert alone.index.tolist() == ["a"]


# --------------------------------------------------------------------------
# The seed budget
# --------------------------------------------------------------------------


def test_detection_threshold_by_hand() -> None:
    """Oracle: hand computation of `(sigma / sqrt(S)) * ((L - 1)(W - 1)) ** 0.25`.
    `16 * 81 = 1296 = 6 ** 4`, so `L = 17`, `W = 82`, `S = 9`, `sigma = 2` gives `2 / 3 * 6`."""
    assert detection_threshold(2.0, 9, 17, 82) == pytest.approx(4.0, rel=1e-12)
    assert detection_threshold(1.0, 4, 2, 2) == pytest.approx(0.5, rel=1e-12)
    assert detection_threshold(0.0, 4, 20, 200) == 0.0


def test_seed_budget_matches_the_outline_anchors() -> None:
    """Oracle: the outline's own figures at `L = 20`, `W = 200`. `sqrt(19 * 199) = 61.49`, so
    detection needs 62 seeds at `d = sigma` and `61.49 / 4 = 15.4`, so 16, at `d = 2 sigma`.
    Naming is 6.25 times the bound, rounded up once: 385 and 97. The outline rounds 6.25 to
    "about 6x" and writes 370 and 95, so those are matched within 5%."""
    assert seeds_to_detect(1.0, 1.0, 20, 200) == 62
    assert seeds_to_detect(1.0, 2.0, 20, 200) == 16

    assert seeds_to_name(1.0, 1.0, 20, 200) == 385
    assert seeds_to_name(1.0, 2.0, 20, 200) == 97
    assert abs(seeds_to_name(1.0, 1.0, 20, 200) - 370) / 370 < 0.05
    assert abs(seeds_to_name(1.0, 2.0, 20, 200) - 95) / 95 < 0.05
    assert NAMING_MULTIPLE == 2.5


def test_only_the_ratio_of_d_to_sigma_matters() -> None:
    """Oracle: invariance. Changing the unit of the acquisition point changes no seed count."""
    for scale in (0.01, 0.37, 1.0, 12.0):
        assert seeds_to_detect(1.3 * scale, 0.9 * scale, 20, 200) == seeds_to_detect(
            1.3, 0.9, 20, 200
        )
        assert seeds_to_name(1.3 * scale, 0.9 * scale, 20, 200) == seeds_to_name(1.3, 0.9, 20, 200)


@pytest.mark.parametrize("sigma", [0.3, 1.0, 2.7])
@pytest.mark.parametrize("d", [0.2, 1.0, 3.1])
@pytest.mark.parametrize(("n_learners", "n_words"), [(2, 2), (4, 50), (20, 200), (60, 1000)])
def test_detection_threshold_inverts_seeds_to_detect(
    sigma: float, d: float, n_learners: int, n_words: int
) -> None:
    """Oracle: the definition of "smallest". At the returned `S` the threshold is at or below
    `d`, and with one seed fewer it is above. The float slack is 1e-9, relative."""
    seeds = seeds_to_detect(sigma, d, n_learners, n_words)

    assert seeds >= 1
    assert detection_threshold(sigma, seeds, n_learners, n_words) <= d * (1 + 1e-9)
    if seeds > 1:
        assert detection_threshold(sigma, seeds - 1, n_learners, n_words) > d


def test_a_whole_number_bound_does_not_cost_an_extra_seed() -> None:
    """Oracle: exact rational arithmetic. With `(L - 1)(W - 1)` a perfect square the bound is
    a fraction, so its true ceiling is known. In floats `(0.07 / 0.01) ** 2` is a hair above
    49, and a plain ceil answers 50. The count is an integer and must be exact."""
    assert seeds_to_detect(0.07, 0.01, 2, 2) == 49
    assert seeds_to_detect(0.05, 0.01, 2, 2) == 25
    assert seeds_to_detect(0.1, 0.01, 2, 2) == 100

    wrong = []
    for root, n_words in ((1, 2), (2, 5), (6, 37)):  # (L - 1)(W - 1) = root ** 2 at L = 2
        for i in range(1, 61):
            for j in range(1, 61):
                exact = math.ceil(Fraction(i, j) ** 2 * root)
                got = seeds_to_detect(i / 100, j / 100, 2, n_words)
                if got != exact:
                    wrong.append((i, j, root, got, exact))
    assert not wrong, wrong[:5]


def test_seeds_to_name_is_detection_of_a_smaller_component() -> None:
    """Oracle: the definition. Naming a component of size `d` is detecting one of size
    `d / multiple`, so at the returned `S` the component sits at `multiple` thresholds or
    more. And `multiple = 1` is detection itself."""
    for sigma, d, n_learners, n_words in (
        (1.0, 1.0, 20, 200),
        (0.4, 0.7, 4, 300),
        (2.0, 0.5, 12, 80),
    ):
        for multiple in (1.5, NAMING_MULTIPLE, 4.0):
            seeds = seeds_to_name(sigma, d, n_learners, n_words, multiple)
            assert seeds == seeds_to_detect(sigma, d / multiple, n_learners, n_words)
            threshold = detection_threshold(sigma, seeds, n_learners, n_words)
            assert d / threshold >= multiple * (1 - 1e-9)
        assert seeds_to_name(sigma, d, n_learners, n_words, 1.0) == seeds_to_detect(
            sigma, d, n_learners, n_words
        )


def test_budget_formulas_refuse_impossible_arguments() -> None:
    """Oracle: the stated contract, one planted bad argument per call."""
    with pytest.raises(ValueError, match="two learners and two words"):
        detection_threshold(1.0, 4, 1, 200)
    with pytest.raises(ValueError, match="two learners and two words"):
        seeds_to_detect(1.0, 1.0, 20, 1)
    with pytest.raises(ValueError, match="two learners and two words"):
        expected_alignment(2.5, 1, 200)
    with pytest.raises(ValueError, match="at least one seed"):
        detection_threshold(1.0, 0, 20, 200)
    with pytest.raises(ValueError, match="positive"):
        seeds_to_detect(1.0, 0.0, 20, 200)
    with pytest.raises(ValueError, match="positive"):
        seeds_to_detect(0.0, 1.0, 20, 200)
    with pytest.raises(ValueError, match="positive"):
        seeds_to_name(1.0, 1.0, 20, 200, multiple=0.0)
    with pytest.raises(ValueError, match="not below 0"):
        expected_alignment(-1.0, 20, 200)


# --------------------------------------------------------------------------
# Detection is not interpretation
# --------------------------------------------------------------------------


def test_expected_alignment_matches_the_outline_figure() -> None:
    """Oracle: the outline, "0.8 at 2.5 d*" for `L = 20`, `W = 200`, on the word side. Then
    both sides by hand: `b = 19 / 199 = 0.095477`, `t2 = 6.25 * sqrt(b) = 1.931214`, so the
    squared cosines are `1 - 0.279862 / 3.913974 = 0.928497` on the learners (the short side)
    and `1 - 2.026691 / 5.660802 = 0.641978` on the words."""
    learner, word = expected_alignment(2.5, 20, 200)

    assert word == pytest.approx(0.80, abs=0.01)
    assert learner == pytest.approx(math.sqrt(0.928497), abs=1e-5)
    assert word == pytest.approx(math.sqrt(0.641978), abs=1e-5)
    assert learner > word, "the long side is the worse estimated"


def test_expected_alignment_on_a_square_array_by_hand() -> None:
    """Oracle: hand algebra. With `L = W`, `b = 1` and `t2 = ratio ** 2`, and both formulas
    reduce to `1 - 1 / ratio ** 2`. At `ratio = 2` the cosine is `sqrt(3) / 2`."""
    learner, word = expected_alignment(2.0, 50, 50)

    assert learner == pytest.approx(math.sqrt(3) / 2, rel=1e-12)
    assert word == pytest.approx(math.sqrt(3) / 2, rel=1e-12)


def test_expected_alignment_shape() -> None:
    """Oracle: properties the limit must have. Nothing at or below the threshold; the two
    sides trade places when the array is turned; more signal aligns better; and a very strong
    component is recovered almost exactly."""
    for ratio in (0.0, 0.5, 1.0):
        assert expected_alignment(ratio, 20, 200) == (0.0, 0.0)

    learner, word = expected_alignment(2.5, 20, 200)
    assert expected_alignment(2.5, 200, 20) == (word, learner)

    ratios = (1.01, 1.5, 2.5, 4.0, 10.0)
    words = [expected_alignment(ratio, 20, 200)[1] for ratio in ratios]
    learners = [expected_alignment(ratio, 20, 200)[0] for ratio in ratios]
    assert words == sorted(words) and learners == sorted(learners)
    assert 0.0 < words[0] < 0.2, "just above the threshold the loadings barely align"
    assert min(expected_alignment(50.0, 20, 200)) > 0.99


def _simulated_alignment(
    n_learners: int, n_words: int, n_seeds: int, ratio: float, n_arrays: int, seed: int
) -> np.ndarray:
    """Mean absolute cosine between planted and estimated loadings: `(learner, word)`.

    Each array plants a rank-one interaction at `ratio * d*` in independent noise of
    `sigma = 1`. The estimate is the leading singular pair of the double-centred cell means,
    computed here so that no analysis module is trusted.
    """
    from lexlearn.synthetic import rank_one, simulate

    rng = np.random.default_rng(seed)
    d = ratio * detection_threshold(1.0, n_seeds, n_learners, n_words)
    cosines = np.empty((n_arrays, 2))
    for i in range(n_arrays):
        h = rank_one(n_learners, n_words, d, rng)
        true_u, _, true_vt = np.linalg.svd(h, full_matrices=False)
        cells = simulate(n_learners, n_words, n_seeds, rng=rng, sigma=1.0, h=h).values.mean(axis=2)
        centred = (
            cells
            - cells.mean(axis=1, keepdims=True)
            - cells.mean(axis=0, keepdims=True)
            + cells.mean()
        )
        u, _, vt = np.linalg.svd(centred, full_matrices=False)
        cosines[i] = abs(u[:, 0] @ true_u[:, 0]), abs(vt[0] @ true_vt[0])
    return cosines.mean(axis=0)


@pytest.mark.parametrize(("n_learners", "n_words", "n_seeds"), [(20, 200, 4), (4, 200, 24)])
def test_simulated_alignment_agrees_with_the_limit(
    n_learners: int, n_words: int, n_seeds: int
) -> None:
    """Oracle: a planted axis, recovered. Over 300 simulated arrays at `ratio = 2.5` the mean
    cosine on each side is within 0.05 of `expected_alignment`. The spread of one array's
    cosine is about 0.02 to 0.04, so the mean of 300 is known to about 0.002.

    The second shape is a small pilot's, four learners. Its word cosine at 2.5 thresholds is 0.65,
    not 0.80: the figure belongs to the shape, and the formula has to follow it."""
    simulated = _simulated_alignment(n_learners, n_words, n_seeds, 2.5, n_arrays=300, seed=1)
    expected = expected_alignment(2.5, n_learners, n_words)

    print(f"\n{n_learners} x {n_words}, S={n_seeds}: simulated {simulated}, limit {expected}")
    assert abs(simulated[0] - expected[0]) < 0.05
    assert abs(simulated[1] - expected[1]) < 0.05


def test_at_the_threshold_loadings_barely_align() -> None:
    """The outline's other figure: "cosine about 0.3 at d*" for `L = 20`, `W = 200`. Oracle:
    the simulation, since the limit formula says 0 there and a finite array does not. Over
    300 arrays the mean word cosine is known to about 0.01."""
    simulated = _simulated_alignment(20, 200, 4, 1.0, n_arrays=300, seed=1)

    print(f"\n20 x 200 at d*: simulated learner and word cosine {simulated}")
    assert 0.2 < simulated[1] < 0.35
    assert expected_alignment(1.0, 20, 200) == (0.0, 0.0)
