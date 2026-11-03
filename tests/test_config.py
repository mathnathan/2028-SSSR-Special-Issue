"""`lexlearn.config`: merge rules, validation, the hash and seed derivation.

Each property here fails silently when it is wrong, which is why it is a test and not a
comment. A concatenated list still trains. A per-process seed still produces a design table
that looks reasonable.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from lexlearn.config import (
    SEED_STREAMS,
    DesignConfig,
    ExtensionConfig,
    LearnerConfig,
    RootConfig,
    ScheduleConfig,
    apply_overrides,
    canonical_payload,
    config_hash,
    deep_merge,
    derive_seed,
    load_config,
    parse_override,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = REPO_ROOT / "configs"


def _learner(name: str, **over) -> dict:
    return {"name": name, **over}


# --------------------------------------------------------------------------
# Merging and overrides
# --------------------------------------------------------------------------


def test_lists_are_replaced_not_concatenated(tmp_path) -> None:
    """An overlay's `learners` replaces the base list. Oracle: the overlay's own length."""
    import yaml

    base = tmp_path / "base.yaml"
    overlay = tmp_path / "overlay.yaml"
    base.write_text(
        yaml.safe_dump(
            {"learners": [_learner("a"), _learner("b", d_model=64)], "design": {"seeds": 6}}
        )
    )
    overlay.write_text(yaml.safe_dump({"learners": [_learner("c", d_model=32, nhead=2)]}))

    cfg = load_config(base, overlay)

    assert [learner.name for learner in cfg.learners] == ["c"]
    assert cfg.design.seeds == 6, "a key the overlay does not mention must survive the merge"


def test_deep_merge_does_not_mutate_its_inputs() -> None:
    base = {"a": {"b": 1, "c": [1, 2]}, "d": 4}
    overlay = {"a": {"c": [9]}, "e": None}
    merged = deep_merge(base, overlay)
    assert merged == {"a": {"b": 1, "c": [9]}, "d": 4, "e": None}
    assert base == {"a": {"b": 1, "c": [1, 2]}, "d": 4}
    merged["a"]["c"].append(7)
    assert overlay["a"]["c"] == [9]


def test_override_parsing_types_like_yaml() -> None:
    assert parse_override("design.seeds=30") == (["design", "seeds"], 30)
    assert parse_override("readout.rule=euclidean") == (["readout", "rule"], "euclidean")
    assert parse_override("words.core_size=null") == (["words", "core_size"], None)
    assert parse_override("a.b=x=y") == (["a", "b"], "x=y"), "split on the first = only"
    for bad in ("design.seeds", "=3", "a..b=1"):
        with pytest.raises(ValueError):
            parse_override(bad)


def test_an_override_cannot_create_a_key() -> None:
    data = {"design": {"seeds": 4}}
    assert apply_overrides(data, ["design.seeds=8"]) == {"design": {"seeds": 8}}
    assert data == {"design": {"seeds": 4}}
    with pytest.raises(KeyError, match="design.seedz"):
        apply_overrides(data, ["design.seedz=8"])
    with pytest.raises(KeyError, match="nope"):
        apply_overrides(data, ["nope.seeds=8"])


@pytest.mark.parametrize("overlay", sorted(p.name for p in CONFIGS.glob("*.yaml")))
def test_every_shipped_config_loads_on_base(overlay: str) -> None:
    """Each file in `configs/` validates when stacked on `base.yaml`.

    An overlay is used by a long run, not by `--help`, so a typo'd key would otherwise show
    up late. `extra="forbid"` turns it into a failure here.
    """
    layers = [CONFIGS / "base.yaml"]
    if overlay != "base.yaml":
        layers.append(CONFIGS / overlay)
    cfg = load_config(*layers)
    assert cfg.learners, "a config with no learners describes no experiment"


def test_an_unknown_key_is_an_error(tmp_path) -> None:
    path = tmp_path / "typo.yaml"
    path.write_text("design:\n  seedz: 3\n")
    with pytest.raises(ValueError, match="seedz"):
        load_config(path)


def test_how_often_a_word_is_shown_is_not_a_learner_option(tmp_path) -> None:
    """Every learner trains on the same static list, where a word's copies come from its
    frequency. A learner that asks for its own weighting must be refused, not ignored."""
    path = tmp_path / "weighted.yaml"
    path.write_text("learners:\n  - {name: a, frequency_weighted: true}\n")
    with pytest.raises(ValueError, match="frequency_weighted"):
        load_config(path)


# --------------------------------------------------------------------------
# Validation of a learner
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"d_model": 130, "nhead": 4}, "not divisible"),
        ({"name": "has-hyphen"}, "must match"),
        ({"name": "Upper"}, "must match"),
    ],
)
def test_a_bad_learner_is_refused(fields: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        LearnerConfig(**{"name": "ok", **fields})


def test_how_a_learner_is_taught_is_not_an_option() -> None:
    """Every learner trains print to sound only, so a key for it is a typo, not a knob."""
    with pytest.raises(ValueError, match="pathway"):
        LearnerConfig(name="ok", pathway="p2p")
    assert not any("pathway" in field for field in LearnerConfig.model_fields)


@pytest.mark.parametrize("key", ["learning_rate", "batch_size", "weight_decay", "peak_rate"])
def test_the_learning_schedule_is_not_a_learner_option(key: str) -> None:
    """One schedule serves every learner (outline, Stage 0), so a learner that names a rate,
    a batch size or a weight decay of its own is refused, not ignored. Oracle: the raise,
    and the two field lists, which share no key. The control is the same learner without
    the key."""
    assert LearnerConfig(name="ok").name == "ok"
    with pytest.raises(ValueError, match=key):
        LearnerConfig(name="ok", **{key: 1})
    assert not set(ScheduleConfig.model_fields) & set(LearnerConfig.model_fields)


def test_two_learners_with_the_same_options_are_refused() -> None:
    """Identical configurations are replicates under two names, which would inflate `L`."""
    with pytest.raises(ValueError, match="same options"):
        RootConfig(learners=[LearnerConfig(name="a"), LearnerConfig(name="b")])
    with pytest.raises(ValueError, match="names repeat"):
        RootConfig(learners=[LearnerConfig(name="a"), LearnerConfig(name="a", d_model=64)])


def test_a_learner_cannot_ask_for_background_words_without_a_list() -> None:
    """Oracle: the rule, on its two sides. A learner that asks for background words needs
    `words.background_source`, or there is no list to take them from. The same learner with
    a source named loads, and so does a learner that asks for none with no source."""
    reader = {"name": "reader", "background_words": 600}
    with pytest.raises(ValueError, match=r"learners \['reader'\] ask for background words"):
        RootConfig.model_validate({"learners": [{"name": "plain"}, reader]})
    named = RootConfig.model_validate(
        {"words": {"background_source": "cyplex_7to9"}, "learners": [{"name": "plain"}, reader]}
    )
    assert [learner.background_words for learner in named.learners] == [0, 600]
    assert (
        RootConfig.model_validate({"learners": [{"name": "plain"}]}).words.background_source is None
    )


def test_the_shipped_configs_name_the_background_list_or_turn_it_off(
    base_config, smoke_config
) -> None:
    """Oracle: the two files as shipped. `base.yaml` names the three sources the list is
    built from, each a key of the external-data manifest. `smoke.yaml` turns the list off,
    so the smallest array needs no file but the two the core comes from."""
    from lexlearn import external

    words = base_config.words
    named = (words.background_source, words.morphology_source, words.spelling_source)
    assert named == ("cyplex_7to9", "elp", "varcon")
    assert set(named) <= set(external.load_manifest())
    assert smoke_config.words.background_source is None


def test_the_shipped_learners_cross_depth_with_exposure(base_config) -> None:
    """Oracle: the owner's table, written out by hand. The study's eight learners are encoder
    depth 2 or 4 by decoder depth 2 or 4, each on the core alone and on all 4,174 words of
    the background list, and every other option is the same for all eight. The first
    pilot's learners (`pilot.yaml`) are cells of the table under the same names and options,
    all but `e2d2w1`, which was that pilot's alone: what it measured carries over."""
    table = {
        "e2d2": (2, 2, 0),
        "e2d4": (2, 4, 0),
        "e4d2": (4, 2, 0),
        "e4d4": (4, 4, 0),
        "e2d2b4174": (2, 2, 4174),
        "e2d4b4174": (2, 4, 4174),
        "e4d2b4174": (4, 2, 4174),
        "e4d4b4174": (4, 4, 4174),
    }
    varied = ("encoder_layers", "decoder_layers", "background_words")
    shared = {"d_model": 128, "nhead": 4, "mixing_layers": 1, "d_embedding": 4}
    study = {learner.name: learner.options() for learner in base_config.learners}
    assert sorted(study) == sorted(table)
    for name, options in study.items():
        assert tuple(options[key] for key in varied) == table[name]
        assert {key: value for key, value in options.items() if key not in varied} == shared

    pilot = load_config(CONFIGS / "base.yaml", CONFIGS / "pilot.yaml")
    assert {learner.name for learner in pilot.learners} - set(study) == {"e2d2w1"}
    for learner in pilot.learners:
        if learner.name != "e2d2w1":
            assert learner.options() == study[learner.name]


def test_seeds_below_two_are_refused() -> None:
    with pytest.raises(ValueError):
        RootConfig(design={"seeds": 1})


def test_a_kept_grid_must_divide_the_scored_grid() -> None:
    """Oracle: the boundary, by hand. A number of kept checkpoints a doubling loads when it
    divides `per_doubling`, 1, 16 and 128 against 128, and is refused otherwise: 3, 48 and 0,
    each by a message that names both numbers. The three words still load beside it."""
    for keep in (1, 16, 128, "all", "final", "none"):
        cfg = RootConfig(checkpoints={"per_doubling": 128, "keep_weights": keep})
        assert cfg.checkpoints.keep_weights == keep
    for keep in (3, 48, 0):
        with pytest.raises(
            ValueError, match=f"keep_weights {keep} does not divide per_doubling 128"
        ):
            RootConfig(checkpoints={"per_doubling": 128, "keep_weights": keep})


def test_stacks_that_do_not_divide_the_seeds_are_refused() -> None:
    """The replicates of a learner are split evenly over its stacks, so the stack count must
    divide the seed count. Oracle: the boundary, by hand. Five seeds over two stacks are
    refused, and the message names both numbers, what would be left out and what to change.
    Six seeds split over 1, 2, 3 and 6 stacks and over no other count. An odd count loads
    under one stack. The defaults are 24 seeds in 2 stacks."""
    assert (DesignConfig().seeds, DesignConfig().stacks) == (24, 2)
    with pytest.raises(
        ValueError,
        match=(
            r"design: seeds 5 is not divisible by stacks 2\. .* 2 stacks of 2 would leave 1 "
            r"of the 5 out\. Set seeds to a multiple of 2, or stacks to a number that divides 5"
        ),
    ):
        DesignConfig(seeds=5, stacks=2)
    with pytest.raises(ValueError, match="seeds 5 is not divisible by stacks 2"):
        RootConfig(design={"seeds": 5})

    for stacks in (1, 2, 3, 6):
        assert DesignConfig(seeds=6, stacks=stacks).stacks == stacks
    for stacks in (4, 5, 7, 12):
        with pytest.raises(ValueError, match=f"seeds 6 is not divisible by stacks {stacks}"):
            DesignConfig(seeds=6, stacks=stacks)
    assert DesignConfig(seeds=5, stacks=1).seeds == 5
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        DesignConfig(seeds=6, stacks=0)


def test_the_shipped_configs_state_their_stacks(base_config, smoke_config) -> None:
    """Oracle: the three files, read by eye. `base.yaml` writes 48 seeds in 4 stacks, 12 to
    a stack. `smoke.yaml` writes its own two keys, 4 seeds in 2 stacks, so a change to
    `base.yaml` moves nothing in the smoke array. `pilot.yaml` writes its own two keys too,
    24 seeds in the 2 stacks of 12 its comment names, so the first pilot's runs still read.

    The key is written in `base.yaml` and not left to the default, so `--set` can reach it:
    an override cannot create a key. An odd seed count is refused through the loader until
    the stacks are set to divide it."""
    import yaml

    def written(name: str) -> dict:
        return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))["design"]

    assert written("base.yaml") == {"seeds": 48, "stacks": 4}
    assert written("smoke.yaml") == {"seeds": 4, "stacks": 2}
    assert written("pilot.yaml") == {"seeds": 24, "stacks": 2}
    pilot = load_config(CONFIGS / "base.yaml", CONFIGS / "pilot.yaml")
    for cfg, stacks, size in ((base_config, 4, 12), (smoke_config, 2, 2), (pilot, 2, 12)):
        assert cfg.design.stacks == stacks and cfg.design.seeds // cfg.design.stacks == size

    with pytest.raises(ValueError, match="seeds 25 is not divisible by stacks 4"):
        load_config(CONFIGS / "base.yaml", overrides=["design.seeds=25"])
    alone = load_config(CONFIGS / "base.yaml", overrides=["design.seeds=25", "design.stacks=1"])
    assert (alone.design.seeds, alone.design.stacks) == (25, 1)


# --------------------------------------------------------------------------
# The learning schedule
# --------------------------------------------------------------------------

#: `configs/base.yaml`'s schedule, read by eye: the outline's plan (Stage 0).
BASE_SCHEDULE = {
    "batch_size": 32,
    "warmup_updates": 0,
    "peak_rate": 0.0005,
    "floor_rate": 0.0001,
    "decline_examples": 2**23,
    "plan_examples": 2**24,
    "weight_decay": 0.0,
}

#: Every key of the schedule, each with a value other than `base.yaml`'s that loads beside
#: the others.
SCHEDULE_CHANGES = {
    "batch_size": 64,
    "warmup_updates": 8,
    "peak_rate": 0.001,
    "floor_rate": 0.0002,
    "decline_examples": 2**22,
    "plan_examples": 2**25,
    "weight_decay": 0.01,
}


def test_the_schedule_defaults_are_the_base_config(base_config) -> None:
    """Oracle: `configs/base.yaml`, read by eye and written out above. A config that names no
    schedule must train under the same one, so the model's defaults are the file's values,
    key for key."""
    assert base_config.schedule.model_dump() == BASE_SCHEDULE
    assert ScheduleConfig().model_dump() == BASE_SCHEDULE
    assert RootConfig().schedule == ScheduleConfig()


def test_the_smoke_config_keeps_a_constant_rate(base_config, smoke_config) -> None:
    """Oracle: `configs/smoke.yaml`, read by eye. Its floor equals its peak and it has no
    warm-up, which is a constant rate of 0.003 in batches of 16. The file states every key
    itself, read here from its text, so a change to `base.yaml`'s schedule moves nothing in
    the smoke array."""
    import yaml

    schedule = smoke_config.schedule
    assert schedule.peak_rate == schedule.floor_rate == 0.003
    assert (schedule.batch_size, schedule.warmup_updates, schedule.weight_decay) == (16, 0, 0.0)
    assert schedule != base_config.schedule
    written = yaml.safe_load((CONFIGS / "smoke.yaml").read_text(encoding="utf-8"))["schedule"]
    assert set(written) == set(ScheduleConfig.model_fields)


def test_a_floor_above_the_peak_is_refused() -> None:
    """Oracle: the boundary. A floor equal to the peak is a constant rate and loads. A floor
    above it would be a rate that rises after the peak, and is refused with both numbers."""
    constant = ScheduleConfig(peak_rate=0.003, floor_rate=0.003)
    assert constant.floor_rate == constant.peak_rate == 0.003
    with pytest.raises(ValueError, match=r"floor_rate 0\.0031 is above peak_rate 0\.003\."):
        ScheduleConfig(peak_rate=0.003, floor_rate=0.0031)


def test_a_decline_that_ends_inside_the_warm_up_is_refused() -> None:
    """Oracle: the boundary, by hand. Four warm-up updates of 16 words end at 64 examples. A
    decline that reaches the floor at 65 examples loads. One that reaches it at 64, where
    the warm-up ends, or sooner, leaves nothing to decline over and is refused with both
    numbers. With no warm-up the shortest decline loads."""
    assert ScheduleConfig(batch_size=16, warmup_updates=4, decline_examples=65)
    for inside in (64, 63, 1):
        with pytest.raises(
            ValueError,
            match=rf"decline_examples {inside} is not past the warm-up, which ends at 64 ",
        ):
            ScheduleConfig(batch_size=16, warmup_updates=4, decline_examples=inside)
    assert ScheduleConfig(warmup_updates=0, decline_examples=1).decline_examples == 1


def test_a_plan_that_ends_before_the_floor_is_reached_is_refused() -> None:
    """Oracle: the boundary, by hand. The rate reaches its floor at `decline_examples` and
    holds there to the end of the plan, so a plan as long as the decline loads: it ends as
    the floor is reached. A plan one example shorter would end while the rate is still
    falling, and is refused with both numbers. The default decline of 2 ** 23 refuses a plan
    given alone that is shorter than it."""
    level = ScheduleConfig(decline_examples=4096, plan_examples=4096)
    assert (level.decline_examples, level.plan_examples) == (4096, 4096)
    with pytest.raises(ValueError, match=r"plan_examples 4095 is under decline_examples 4096\."):
        ScheduleConfig(decline_examples=4096, plan_examples=4095)
    with pytest.raises(ValueError, match=r"plan_examples 16384 is under decline_examples 8388608"):
        ScheduleConfig(plan_examples=16384)


def test_a_cap_under_the_plan_is_refused() -> None:
    """Oracle: the boundary, through the loader. The cap bounds the training a run does
    past its plan, so a cap at the plan's length loads: it allows no training past the
    plan. A cap one example under it would stop every run before its plan was trained, and
    is refused with both numbers. So is a plan raised past the cap the file states."""
    base = CONFIGS / "base.yaml"
    level = load_config(base, overrides=["extension.max_examples=16777216"])
    assert level.extension.max_examples == level.schedule.plan_examples == 2**24
    with pytest.raises(
        ValueError,
        match=r"extension\.max_examples 16777215 is under schedule\.plan_examples 16777216",
    ):
        load_config(base, overrides=["extension.max_examples=16777215"])
    with pytest.raises(
        ValueError, match=r"max_examples 33554432 is under .*plan_examples 33554433"
    ):
        load_config(base, overrides=["schedule.plan_examples=33554433"])


def test_the_shipped_configs_state_the_plan_and_the_cap(base_config, smoke_config) -> None:
    """Oracle: the three files, read by eye. `base.yaml` holds the outline's plan: the rate
    falls over 2 ** 23 examples and holds at its floor to 2 ** 24, and the cap is one
    doubling more. `pilot.yaml` writes none of the three numbers, so the first pilot trained
    the plan of the full array. `smoke.yaml` writes its own: a plan of 2 ** 14, a decline of
    half that and a cap two doublings past the plan."""
    import yaml

    pilot_text = yaml.safe_load((CONFIGS / "pilot.yaml").read_text(encoding="utf-8"))
    pilot = load_config(CONFIGS / "base.yaml", CONFIGS / "pilot.yaml")
    assert "schedule" not in pilot_text and "extension" not in pilot_text
    for cfg in (base_config, pilot):
        assert (cfg.schedule.decline_examples, cfg.schedule.plan_examples) == (2**23, 2**24)
        assert cfg.extension.max_examples == 2**25
    smoke = smoke_config.schedule
    assert (smoke.decline_examples, smoke.plan_examples) == (2**13, 2**14)
    assert smoke_config.extension.max_examples == 2**16
    assert RootConfig().extension == ExtensionConfig() == base_config.extension


def test_the_cap_is_the_only_key_of_its_section(tmp_path) -> None:
    """Oracle: the section's own key list, and the raise, through the loader. How a run ends
    takes two numbers: the plan's length, a key of the schedule, and the cap, the one key of
    `extension`. A count of checkpoints a word must stay right through, a holdout plateau
    and a section named `convergence` are nothing the trainer reads, so a file that names
    one is stopped at load like any other unknown key."""
    assert set(ExtensionConfig.model_fields) == {"max_examples"}
    for text, named in (
        ("extension:\n  stable_checkpoints: 8\n", "stable_checkpoints"),
        ("extension:\n  plateau_checkpoints: 8\n", "plateau_checkpoints"),
        ("extension:\n  plateau_tolerance: 0.01\n", "plateau_tolerance"),
        ("convergence:\n  max_examples: 1024\n", "convergence"),
    ):
        path = tmp_path / "old.yaml"
        path.write_text(text)
        with pytest.raises(ValueError, match=named):
            load_config(CONFIGS / "base.yaml", path)


@pytest.mark.parametrize(
    ("key", "refused", "allowed"),
    [
        ("batch_size", 0, 1),
        ("warmup_updates", -1, 0),
        ("peak_rate", 0.0, 1e-4),
        ("floor_rate", 0.0, 1e-9),
        ("decline_examples", 0, 1),
        ("plan_examples", 0, 2**23),
        ("weight_decay", -0.1, 0.0),
    ],
)
def test_a_schedule_value_out_of_range_is_refused(key: str, refused, allowed) -> None:
    """Oracle: the boundary of each key. A batch holds at least one word, a rate is above
    zero, a count is not negative. The value at or past the bound is refused by name. The
    control is a value on the allowed side, which loads: for the counts the smallest there
    is, for the peak the lowest the default floor lets through, and for the plan the
    shortest the default decline lets through."""
    with pytest.raises(ValueError, match=key):
        ScheduleConfig(**{key: refused})
    assert getattr(ScheduleConfig(**{key: allowed}), key) == allowed


def test_an_unknown_schedule_key_is_refused(tmp_path) -> None:
    """The schedule has its own seven keys. `learning_rate` is BRIDGE's name for a rate and
    not one of them, so it is a typo, not a knob. Oracle: the raise, through the loader."""
    path = tmp_path / "typo.yaml"
    path.write_text("schedule:\n  learning_rate: 0.001\n")
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(path)


# --------------------------------------------------------------------------
# The hash
# --------------------------------------------------------------------------


def test_hash_ignores_device_and_tag_and_nothing_else(base_config) -> None:
    """Planted changes: two that must not move the hash, three that must."""
    reference = config_hash(base_config)
    same = base_config.model_copy(
        update={"device": "cpu", "run": base_config.run.model_copy(update={"tag": "other"})}
    )
    assert config_hash(same) == reference
    assert "device" not in canonical_payload(base_config)
    assert "run" not in canonical_payload(base_config)

    moved = [
        base_config.model_copy(
            update={"design": base_config.design.model_copy(update={"seeds": 26})}
        ),
        base_config.model_copy(
            update={"readout": base_config.readout.model_copy(update={"rule": "euclidean"})}
        ),
        base_config.model_copy(update={"learners": list(reversed(base_config.learners))}),
    ]
    for cfg in moved:
        assert config_hash(cfg) != reference


@pytest.mark.parametrize("key", sorted(SCHEDULE_CHANGES))
def test_every_schedule_key_moves_the_hash(key: str, base_config) -> None:
    """The schedule is hashed like every other section that decides a number. Oracle: a
    planted change of one key, the rest of the config as it was. The case list is checked
    against the schedule's own keys, so a key added later cannot go without a case."""
    assert set(SCHEDULE_CHANGES) == set(ScheduleConfig.model_fields)
    changed = ScheduleConfig(**{**BASE_SCHEDULE, key: SCHEDULE_CHANGES[key]})
    assert getattr(changed, key) != getattr(base_config.schedule, key)
    moved = base_config.model_copy(update={"schedule": changed})
    assert config_hash(moved) != config_hash(base_config)
    assert canonical_payload(moved)["schedule"][key] == SCHEDULE_CHANGES[key]


def test_hash_is_stable_across_processes(python_executable: str) -> None:
    code = (
        "from lexlearn.config import load_config, config_hash;"
        f"print(config_hash(load_config({str(CONFIGS / 'base.yaml')!r})))"
    )
    seen = {
        subprocess.run(
            [python_executable, "-c", code],
            capture_output=True,
            text=True,
            check=True,
            env=dict(os.environ, PYTHONHASHSEED=salt),
        ).stdout.strip()
        for salt in ("0", "12345")
    }
    assert len(seen) == 1 and len(seen.pop()) == 64


# --------------------------------------------------------------------------
# Seeds
# --------------------------------------------------------------------------


def test_seeds_are_in_range_and_never_zero() -> None:
    for stream in SEED_STREAMS:
        for index in range(200):
            assert 1 <= derive_seed("e2d2", stream, index) <= 2**31 - 1


def test_no_seed_is_shared_between_streams_configs_or_replicates() -> None:
    """No seed repeats among the four base learners over three streams and 100 indexes.

    Oracle: a fixed fact about these 1,200 hashes, which catches a derivation that ignores
    the configuration, the stream or the index. It is not a proof for every design. A seed
    has 31 bits, so a larger array can hold a repeat, and `design.run_specs` checks each
    design for one. A shared seed would make two runs alike for a reason that is not their
    configuration, which is exactly what the seed-split null assumes away.
    """
    seeds = [
        derive_seed(config, stream, index)
        for config in ("e2d2", "e2d4", "e4d2", "e4d4")
        for stream in SEED_STREAMS
        for index in range(1, 101)
    ]
    assert len(set(seeds)) == len(seeds)


def test_derive_seed_is_stable_across_processes(python_executable: str) -> None:
    """Catches an implementation built on `hash()`, which is salted per process."""
    code = (
        "import json;"
        "from lexlearn.config import derive_seed, SEED_STREAMS;"
        "print(json.dumps([derive_seed('e2d2', s, i) for s in SEED_STREAMS for i in range(5)]))"
    )
    outputs = [
        json.loads(
            subprocess.run(
                [python_executable, "-c", code],
                capture_output=True,
                text=True,
                check=True,
                env=dict(os.environ, PYTHONHASHSEED=salt),
            ).stdout
        )
        for salt in ("0", "12345")
    ]
    assert outputs[0] == outputs[1]
    assert outputs[0][0] == derive_seed("e2d2", "init", 0)


def test_a_run_has_two_random_streams_and_a_stack_has_one() -> None:
    """Oracle: the list. Starting weights and the order of training are random, one stream
    each for a run. The third stream is a stack's, for its dropout masks. Which words a run
    trains on is not random: it follows from the configuration, so there is no stream for
    it and asking for one is refused."""
    assert SEED_STREAMS == ("init", "order", "dropout")
    with pytest.raises(ValueError, match="unknown seed stream 'background'"):
        derive_seed("e2d2", "background", 0)


def test_each_stream_gives_its_own_seed_by_hand() -> None:
    """Oracle: sha256 worked outside the package, one value per stream. The text hashed is
    `<config>:<stream>:<index>`. `printf '%s' e2d2:dropout:1 | sha256sum` begins
    `87f2836cdc056af6`, and those eight bytes as one whole number, modulo `2 ** 31 - 1`,
    plus 1, are 1810526674 (`bc`). The same steps on `e2d2:init:1` and `e2d2:order:1` give
    the other two.

    On `dropout` the index is a stack's number within its learner, so stack 2 of `e2d2` is
    the text `e2d2:dropout:2`, which begins `ffd7a0d9d1730b47`."""
    assert int("87f2836cdc056af6", 16) % (2**31 - 1) + 1 == 1810526674
    assert [derive_seed("e2d2", stream, 1) for stream in SEED_STREAMS] == [
        1295109105,
        1114181510,
        1810526674,
    ]
    assert derive_seed("e2d2", "dropout", 2) == 1361202431


def test_derive_seed_refuses_bad_arguments() -> None:
    with pytest.raises(ValueError, match="unknown seed stream"):
        derive_seed("e2d2", "vocab", 1)
    with pytest.raises(ValueError, match="non-negative"):
        derive_seed("e2d2", "init", -1)
