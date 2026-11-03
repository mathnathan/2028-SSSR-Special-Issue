"""`lexlearn.train`: every run trained to the end of the plan, as a member of its stack
(outline, Stage 2). On the CPU, but for one card test, which is skipped where torch sees no
CUDA device.

The learner is `tiny_a` of `configs/smoke.yaml` and the words are forty short common ones,
written out below: 32 core and 8 held out, with 12 more as a background pool. No external
file is read.

**Every training here trains a stack**, because no run trains alone: `train_run` trains the
stack that holds its run. The tests train stacks of three sizes, and which size a test uses
follows from what it asks.

* **Two members**, the smoke config as shipped (four seeds in two stacks): the tests about
  what a member's numbers are. The first stack of `tiny_a` is trained once to the end of the
  smoke plan and shared by the tests that only read a run (`trained`). The tests that train
  it again and set the result against `trained`, the ones that set a member against a
  training loop written in this file, and the ones that spy on what reaches the optimizer
  all train stacks of two.
* **One member** (`_in_ones`: four seeds in four stacks): the tests about files, reuse,
  refusals, the cap and the ending rule on planted verdicts. A stack of one is the cheapest
  to train and its one scoring pass a checkpoint is the run's own. It is another rounding
  of a run than a larger stack is (`lexlearn.stack`), so no test here compares a number
  across the two, and no test about a member's numbers sits on a stack of one.
* **Three members** (`_in_threes`: six seeds in two stacks): the tests of `train_stack` in
  their own section, so that a stack's size is not the number of stacks. One such stack is
  trained once, part of the way through acquisition, and shared by the tests that only
  read a stack (`trained_stack`).

A test that writes trains into the `runs_dir` fixture, most under a plan of one update and a
low cap, which end a run within a second (`_capped`). Dropout is on in every training but
the ones set against a loop written here (`no_dropout`): a stack deals its masks its own
way, so with dropout on no loop outside it draws the same ones.

Each test carries its own mark. `smoke` is on the tests that need a learner trained until it
reads words right: the ones that ask for `trained` or `trained_stack`, and the one that
trains its own run part way through acquisition. `bridge` is on every test that builds a
BRIDGE object, those included. Most of the others train as well, a run of 64 updates or
fewer. The tests of the batch stream, the learning rate, the room for the weights, the guard
on a card's generator, the hand-back of a card's memory and what the module imports build
none and carry no mark, so the fast gate runs them.

Each docstring names its oracle. Many also name, under "Catches", faults in the trainer
that the test has been run against and fails on. Verdicts, checkpoints, counts, file names
and the bytes of a file are compared exactly. So is the training loss between two trainings
of one stack, as the trainer itself compares it: measured on this CPU, the same stack
trained three times in one process gave the same 33 losses to the bit, where its two
members differed in all 33. The loss of a member against a loop written here gets a
tolerance (`LOSS_TOL`), stated against the measured rounding. A learning rate worked out by
hand gets the rounding of float64 and no more (`RATE_REL`); against the tuning study's own
function it is compared exactly.

Every differential here compares trainings made in this one process, on the CPU at one
thread count. That is the only setting in which the same seeds give the same run: the device
and the thread count select the noise draw (`lexlearn.train.run_fingerprint`).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import math
import re
import subprocess
import time
import types
from pathlib import Path

import numpy as np
import pytest

from lexlearn import LexlearnError, paths

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Where runs go when no fixture has patched the directory. No test may train into it.
REAL_RUNS_DIR = paths.RUNS_DIR

#: Forty short common words. Every fifth is held out: 32 core and 8 holdout.
WORDS = (
    "cat dog sun cup map bed fish leg ship tree moon milk hand bird frog pig hat pen box bus "
    "red big run sit top net lip bag jam web man ten hot wet fun car day sea toy key"
).split()
HOLDOUT = sorted(WORDS[4::5])
CORE = sorted(set(WORDS) - set(HOLDOUT))

#: The background list, in rank order: `pond` is rank 1. Not alphabetical on purpose, and the
#: table writes these rows by spelling, so rank order is neither row order nor sorted order.
RANKED = "pond drum sand tent belt lamp wind rock gift nest fork desk".split()
BACKGROUND = sorted(RANKED)

#: What `words.background_source` is set to wherever a learner asks for background words.
#: No file is read through it here: these tests write their own `words` table.
WITH_A_LIST = {"words": {"background_source": "cyplex_7to9"}}

#: The keys of `run.json` that say where a run trained: its stack, its place there, its
#: mates and the stack's dropout seed.
STACK_KEYS = frozenset("stack_id stack_position stack_members dropout_seed".split())

#: Every key of `run.json`, as the docstring of `train_stack` lists them.
RECORD_KEYS = STACK_KEYS | frozenset(
    "run_id config seed status ended examples_seen n_checkpoints core_read_at "
    "holdout_accuracy n_forgotten wall_seconds fingerprint config_hash max_examples learner "
    "schedule init_seed order_seed "
    "readout_rule n_training_words pass_examples n_core n_holdout parameters checkpoints loss "
    "weights "
    "weights_dir bridge device threads deterministic compiled".split()
)

#: Allowance on a mean training loss, between a member of a stack and the same run in a
#: training loop written in this file, dropout off (`_reference_losses`). The two do the
#: same arithmetic in another order. Measured on this CPU, the largest gap at any checkpoint:
#: at one thread 4.5e-08 over 6 and over 8 updates in a stack of two and 8.9e-08 over 19
#: updates in a stack of three, and at two threads 7.5e-08 in all three. Another order of
#: words stood 2.6e-03 off at the first checkpoint and another member 3.3e-02. So 1e-6 is 11
#: times the rounding and 2,600 times under another run. It is good for 19 updates and no
#: further: training grows the rounding, to 5.4e-03 after 215 updates.
LOSS_TOL = 1e-6

#: The dropout seeds of stacks 1 and 2 of `tiny_a`, worked outside the package as
#: `tests/test_design.py` sets out: `printf '%s' tiny_a:dropout:1 | sha256sum` begins
#: `30e9b79a1a0b0e72`, and those eight bytes as one whole number, modulo `2 ** 31 - 1`, plus
#: 1, are the first value (`bc`). `tiny_a:dropout:2` begins `838d524c3fe9710e`.
TINY_A_DROPOUT = [2078178727, 1191450025]


# --------------------------------------------------------------------------
# Helpers and fixtures
# --------------------------------------------------------------------------


def _table(tokenizer, core, holdout, ranked=(), log_freq=None, copies=None):
    """A `words` table written by hand, valid against the schema.

    `ranked` is the background list in rank order. Its rows are written by spelling, so a
    reader that took the first rows, or the first by spelling, would take the wrong words.

    `n_phonemes` comes from BRIDGE's own pronunciation. The other features are plausible
    constants. Training reads none of them but `copies`: every word has 1, so a pass shows
    each word once, unless the `copies` argument maps it to another count. `log_freq` maps a
    word to the value it carries in place of the default.
    """
    import pandas as pd

    from lexlearn import bridge, schemas

    background = sorted(ranked)
    rank = {word: place for place, word in enumerate(ranked, start=1)}
    words = [*core, *holdout, *background]
    roles = ["core"] * len(core) + ["holdout"] * len(holdout) + ["background"] * len(background)
    frequency = {word: 1.0 + 0.1 * (i % 20) for i, word in enumerate(words)} | (log_freq or {})
    count = dict.fromkeys(words, 1) | (copies or {})
    frame = pd.DataFrame(
        {
            "word": pd.array(words, dtype="string"),
            "role": pd.array(roles, dtype="string"),
            "family": pd.array(words, dtype="string"),
            "length": pd.array([len(word) for word in words], dtype="int32"),
            "n_phonemes": pd.array(
                [len(bridge.pronunciation(tokenizer, word)) for word in words], dtype="int32"
            ),
            "log_freq": pd.array([frequency[word] for word in words], dtype="float64"),
            "opc": pd.array([1.0] * len(words), dtype="float64"),
            "n_neighbours": pd.array([3] * len(words), dtype="int32"),
            "opc_2": pd.array([2.0] * len(words), dtype="float64"),
            "n_neighbours_2": pd.array([9] * len(words), dtype="int32"),
            "opc_3": pd.array([3.0] * len(words), dtype="float64"),
            "n_neighbours_3": pd.array([27] * len(words), dtype="int32"),
            "background_rank": pd.array([rank.get(word) for word in words], dtype="Int32"),
            "books": pd.array(
                [400 - rank[word] if word in rank else None for word in words], dtype="Int32"
            ),
            "copies": pd.array([count[word] for word in words], dtype="int32"),
        }
    )
    return schemas.validate(frame, "words")


def _overlay(cfg, changes: dict):
    """`cfg` with `changes` merged over it and validated again. Lists are replaced."""
    from lexlearn.config import RootConfig, deep_merge

    return RootConfig.model_validate(deep_merge(cfg.model_dump(mode="json"), changes))


def _capped(cfg, max_examples: int):
    """`cfg` with a training cap low enough to end a run within a second.

    The config refuses a cap under the plan's length, so the plan is shortened too: to 16
    examples, one update of the smoke schedule, and the decline with it. The smoke rate is
    constant, so neither changes an update. A run under this config has trained its plan
    by its first checkpoint, so it trains on only while a core word has never been read
    right, and no further than the first checkpoint at or past `max_examples`. No real run
    this short has read its words, so it stops there as `capped`.

    Every cap gives the same plan, so two configs made here differ in the cap alone and a
    run has one fingerprint under both.
    """
    return _planned(cfg, 16, max_examples)


def _planned(cfg, plan_examples: int, max_examples: int):
    """`cfg` with a plan of `plan_examples` examples and a cap of `max_examples`.

    The decline is cut to one update, 16 examples, so that a plan of any length loads over
    it. The smoke rate is constant, so no update depends on either number.
    """
    schedule = {"decline_examples": 16, "plan_examples": plan_examples}
    return _overlay(cfg, {"schedule": schedule, "extension": {"max_examples": max_examples}})


def _in_ones(cfg, changes: dict | None = None):
    """`cfg` with each learner's four replicates in four stacks, then `changes` over it.

    Every stack then has one member, so training a run trains that run and no mate: one
    model built, one scoring pass a checkpoint, one directory written. It is the cheapest
    stack. Measured on this CPU, one call at a cap of 80 examples cost 0.09 s for a stack of
    one against 0.14 s for a stack of two, and 0.76 s against 1.16 s at a cap of 900.
    """
    return _overlay(_overlay(cfg, {"design": {"seeds": 4, "stacks": 4}}), changes or {})


def _train(spec, cfg, words, tokenizer, **options) -> dict:
    """Train one run, which trains its whole stack, and return its `run.json`. Refused unless
    a throwaway directory is in force."""
    from lexlearn import train

    assert paths.RUNS_DIR != REAL_RUNS_DIR, "no fixture has patched the runs directory"
    record = train.train_run(spec, cfg, words, tokenizer, **options)
    assert record == paths.run_record(spec.run_id)
    return json.loads(record.read_text(encoding="utf-8"))


def _trajectory(run_id: str):
    from lexlearn import provenance

    return provenance.read_table("trajectory", paths.run_trajectory(run_id))


def _verdicts(trajectory, words: list[str]) -> np.ndarray:
    """A trajectory as bool `(C, len(words))`: checkpoints rising, columns in the order asked."""
    table = trajectory.pivot(index="checkpoint", columns="word", values="correct")
    return table.sort_index().loc[:, words].to_numpy(dtype=bool)


def _files(folder: Path) -> dict[str, tuple[int, bytes]]:
    """Every file under `folder`, by its path inside it: when it was last written, and its
    bytes. Two of these are equal only when nothing was added, removed or written again."""
    return {
        path.relative_to(folder).as_posix(): (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _grid(cfg, batch_size: int, n: int) -> list[int]:
    """Examples seen at the first `n` checkpoints, from the grid itself and not from a run."""
    from lexlearn.acquisition import checkpoint_steps

    steps = checkpoint_steps(
        cfg.checkpoints.first_examples, cfg.checkpoints.per_doubling, batch_size
    )
    return [step * batch_size for step in itertools.islice(steps, n)]


def _scripted(curves: list[list[int]]):
    """A stand-in for the scoring pass: planted verdicts, one row per checkpoint, in order."""
    rows = iter(curves)

    def score(model, encoding, inventory, rule, batch_size):
        import torch

        row = next(rows, None)
        assert row is not None, "the run asked for more checkpoints than were planted"
        assert len(row) == encoding.phonological.dec_input_ids.shape[0]
        return torch.tensor(row, dtype=torch.bool)

    return score


@pytest.fixture(scope="module")
def tokenizer():
    """The one tokenizer of this module, built after the device is set to the CPU."""
    from lexlearn import bridge

    bridge.configure_bridge_device("cpu")
    return bridge.make_tokenizer()


@pytest.fixture(scope="module")
def words(tokenizer):
    """The `words` table of this module: 32 core, 8 holdout and 12 background words."""
    from lexlearn import bridge

    kept, dropped = bridge.screen_words(tokenizer, [*WORDS, *BACKGROUND])
    assert not dropped, f"BRIDGE cannot take {dropped}"
    assert (len(CORE), len(HOLDOUT), len(BACKGROUND)) == (32, 8, 12)
    assert RANKED != BACKGROUND and RANKED != BACKGROUND[::-1]
    return _table(tokenizer, CORE, HOLDOUT, RANKED)


@pytest.fixture(scope="module")
def trained(tmp_path_factory, tokenizer, words):
    """Seeds 1 and 2 of `tiny_a`, trained once to their end under the smoke config.

    The two are the first stack of the smoke design, `tiny_a-k01`, so they train together,
    in one call: the call for seed 1 trains both, and the call for seed 2 hands back the
    record that training left. `stack` is that stack, and `specs` its two members.

    Module scoped, so it cannot take the function-scoped `runs_dir` and `smoke_config`. It
    patches the runs directory the same way and loads the same two files. The patch ends
    with the fixture: a test that reads these runs from disk patches `trained.runs_dir` back
    in.
    """
    import lexlearn.paths
    from lexlearn import design
    from lexlearn.config import load_config

    cfg = load_config(REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml")
    stack = design.stack_specs(cfg)[0]
    specs = list(stack.members)
    assert [spec.run_id for spec in specs] == ["tiny_a-s0001", "tiny_a-s0002"]
    runs = tmp_path_factory.mktemp("runs")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lexlearn.paths, "RUNS_DIR", runs)
        patch.setattr(lexlearn.paths, "WEIGHTS_DIR", None)
        records = [_train(spec, cfg, words, tokenizer) for spec in specs]
        trajectories = [_trajectory(spec.run_id) for spec in specs]
    for record in records:
        print(
            f"{record['run_id']}: {record['status']}, {record['examples_seen']} examples seen, "
            f"last core word read at {record['core_read_at']}, holdout accuracy "
            f"{record['holdout_accuracy']:.3f}, {record['wall_seconds']:.1f} s"
        )
    return types.SimpleNamespace(
        cfg=cfg, stack=stack, specs=specs, records=records, trajectories=trajectories, runs_dir=runs
    )


def _copied(trained) -> list[dict]:
    """Lay a copy of `trained`'s finished stack into the runs directory in force and return
    its members' records, in order. Refused unless a throwaway directory is in force.

    Both members come, because a run stands or is trained again with its stack. Each folder
    is copied whole. The copy's record names the copy's own weights folder, as a run trained
    here would. The fixture's record names the fixture's folder, and nothing a test does to
    its copy may reach the runs the other tests read."""
    import shutil

    assert paths.RUNS_DIR != REAL_RUNS_DIR, "no fixture has patched the runs directory"
    records = []
    for spec, kept in zip(trained.specs, trained.records, strict=True):
        shutil.copytree(trained.runs_dir / spec.run_id, paths.run_dir(spec.run_id))
        record = dict(kept)
        record["weights_dir"] = str(paths.run_weights_dir(spec.run_id))
        text = json.dumps(record, indent=2, sort_keys=True) + "\n"
        paths.run_record(spec.run_id).write_text(text, encoding="utf-8")
        records.append(record)
    return records


@pytest.fixture
def no_dropout(monkeypatch):
    """Every model built during the test has its dropout switched off, and stays in train mode.

    `lexlearn.bridge.build_model` is wrapped. The model it hands back has probability 0 at
    every dropout site: the `Dropout` modules, and the attention weights inside every
    `MultiheadAttention`. The path is still the training path, with nothing drawn. The
    stacked model builds every member through it, and so does the loop written in this file
    (`_reference_losses`).
    """
    import torch

    from lexlearn import bridge

    build = bridge.build_model

    def build_without_dropout(learner, tokenizer, init_seed):
        model = build(learner, tokenizer, init_seed)
        modules = attentions = 0
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p, modules = 0.0, modules + 1
            elif isinstance(module, torch.nn.MultiheadAttention):
                module.dropout, attentions = 0.0, attentions + 1
        assert modules and attentions, "BRIDGE keeps its dropout somewhere else"
        return model

    monkeypatch.setattr(bridge, "build_model", build_without_dropout)


def _spy_on_stack_batches(monkeypatch) -> list[np.ndarray]:
    """Record, on the real path, the index of every update of a stack: `(M, B)` row numbers
    for `M` members, as `lexlearn.stack.cut` is handed them. The list fills as a stack trains.

    The stacked model looks `cut` up in its module at every update, so the stand-in set here
    is the function every later update calls."""
    from lexlearn import stack

    taken: list[np.ndarray] = []
    cut = stack.cut

    def spy_cut(encoding, index):
        taken.append(index.cpu().numpy().copy())
        return cut(encoding, index)

    monkeypatch.setattr(stack, "cut", spy_cut)
    return taken


# --------------------------------------------------------------------------
# What a finished run leaves behind
# --------------------------------------------------------------------------


@pytest.mark.smoke
@pytest.mark.bridge
def test_run_json_holds_every_key_and_says_what_the_run_was(trained, tokenizer) -> None:
    """Oracle: the documented key list, written out above, and the run's own spec and config.

    The parameter count is checked against a model built here from the same learner, and the
    thread count against torch's own in this process. Where the run trained is written out
    by hand: both are members of `tiny_a-k01`, at places 1 and 2, on the dropout seed worked
    outside the package."""
    import torch

    from lexlearn import bridge
    from lexlearn.config import config_hash

    counted = sum(
        parameter.numel()
        for parameter in bridge.build_model(trained.specs[0].learner, tokenizer, 1).parameters()
    )
    for place, (spec, record) in enumerate(zip(trained.specs, trained.records, strict=True), 1):
        assert set(record) == RECORD_KEYS
        text = (trained.runs_dir / spec.run_id / "run.json").read_text(encoding="utf-8")
        assert list(json.loads(text)) == sorted(RECORD_KEYS), "run.json is not key-sorted"
        assert (record["run_id"], record["config"], record["seed"]) == (
            spec.run_id,
            "tiny_a",
            spec.seed,
        )
        assert record["config_hash"] == config_hash(trained.cfg)
        assert record["learner"] == spec.learner.model_dump(mode="json")
        assert record["schedule"] == trained.cfg.schedule.model_dump(mode="json")
        assert (record["schedule"]["peak_rate"], record["schedule"]["batch_size"]) == (0.003, 16)
        assert (record["init_seed"], record["order_seed"]) == (spec.init_seed, spec.order_seed)
        assert record["readout_rule"] == "log_odds"
        assert (record["n_training_words"], record["n_core"], record["n_holdout"]) == (32, 32, 8)
        assert record["parameters"] == counted
        assert record["bridge"] == bridge.bridge_provenance(tokenizer)
        assert record["device"] == "cpu"
        assert type(record["threads"]) is int and record["threads"] == torch.get_num_threads()
        assert record["wall_seconds"] > 0
        assert (record["stack_id"], record["stack_position"]) == ("tiny_a-k01", place)
        assert record["stack_members"] == ["tiny_a-s0001", "tiny_a-s0002"]
        assert record["dropout_seed"] == TINY_A_DROPOUT[0]


@pytest.mark.bridge
def test_run_json_records_the_thread_count_torch_reports(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a planted token. torch is made to report 7 threads, a count this process does
    not run at, and `run.json` must then say 7. A record that held a constant, or the
    machine's core count, would not. The device and the thread count together select the
    noise draw, so a run that does not record both cannot be traced to its draw."""
    import torch

    from lexlearn import design

    assert torch.get_num_threads() != 7
    monkeypatch.setattr(torch, "get_num_threads", lambda: 7)
    cfg = _in_ones(_capped(smoke_config, 80))
    record = _train(design.run_specs(cfg)[0], cfg, words, tokenizer)
    assert (record["device"], record["threads"]) == ("cpu", 7)


@pytest.mark.smoke
@pytest.mark.bridge
def test_the_trajectory_holds_one_verdict_per_scored_word_per_checkpoint(trained) -> None:
    """Oracle: a count, `n_checkpoints * (32 + 8)`, and the scored order: the core words
    sorted, then the holdout words sorted. `read_table` has already checked the schema."""
    from lexlearn import provenance

    for spec, record, trajectory in zip(
        trained.specs, trained.records, trained.trajectories, strict=True
    ):
        assert len(trajectory) == record["n_checkpoints"] * 40
        assert set(trajectory["run_id"]) == {spec.run_id}
        assert sorted(set(trajectory["checkpoint"])) == record["checkpoints"]
        for _, rows in trajectory.groupby("checkpoint", sort=True):
            assert list(rows["word"]) == CORE + HOLDOUT
        sidecar = json.loads(
            provenance.sidecar_path(
                trained.runs_dir / spec.run_id / "trajectory.parquet"
            ).read_text(encoding="utf-8")
        )
        assert (sidecar["stage"], sidecar["table"], sidecar["rows"]) == (
            "train",
            "trajectory",
            len(trajectory),
        )
        assert sidecar["config_hash"] == record["config_hash"]


@pytest.mark.smoke
@pytest.mark.bridge
def test_checkpoints_follow_the_grid_and_strictly_increase(trained) -> None:
    """Oracle: `acquisition.checkpoint_steps` times the batch size, and its first five by
    hand. The smoke grid aims at 64, 76.1, 90.5, 107.6 and 128 examples, which are 4, 5, 6, 7
    and 8 steps of 16."""
    for record in trained.records:
        checkpoints = record["checkpoints"]
        assert checkpoints[:5] == [64, 80, 96, 112, 128]
        assert checkpoints == _grid(trained.cfg, 16, len(checkpoints))
        assert all(later > earlier for earlier, later in itertools.pairwise(checkpoints))
        assert record["n_checkpoints"] == len(checkpoints) == len(record["loss"])
        assert record["examples_seen"] == checkpoints[-1]


@pytest.mark.smoke
@pytest.mark.bridge
def test_training_lowers_the_loss(trained) -> None:
    """Oracle: an invariant. The mean loss before the first checkpoint is that of a learner
    which has seen 64 examples. By the last checkpoint every core word has been read right,
    so the loss there must be far lower. A loop that never stepped the optimizer would keep
    it flat."""
    for record in trained.records:
        loss = record["loss"]
        assert all(math.isfinite(value) and value > 0 for value in loss)
        assert loss[-1] < 0.25 * loss[0]


@pytest.mark.smoke
@pytest.mark.bridge
def test_a_run_ended_at_the_first_checkpoint_that_allowed_it(trained) -> None:
    """Oracle: the rule for how a run ends, applied by hand to the run's own trajectory.

    The smoke plan is 16,384 examples. A checkpoint allows the run to end when it is at or
    past that many and every core word has been right at it or at an earlier one. The run
    must end on the first such checkpoint and on no earlier one, whichever of the two
    conditions it met last. Holdout verdicts play no part.

    `core_read_at`, `holdout_accuracy` and `n_forgotten` are recomputed here from the
    trajectory: the latest of the core words' first right checkpoints, the share of holdout
    verdicts right over the last four checkpoints (the smoke grid has four to a doubling),
    and the core words that went from right to wrong at least once."""
    plan, cap = trained.cfg.schedule.plan_examples, trained.cfg.extension.max_examples
    assert (plan, trained.cfg.checkpoints.per_doubling) == (16384, 4)
    for record, trajectory in zip(trained.records, trained.trajectories, strict=True):
        core = _verdicts(trajectory, CORE)
        checkpoints = record["checkpoints"]
        read_so_far = np.logical_or.accumulate(core, axis=0).all(axis=1).tolist()
        allowed = [
            examples >= plan and read
            for examples, read in zip(checkpoints, read_so_far, strict=True)
        ]
        assert record["status"] == "ended" and record["ended"] is True
        assert allowed[-1] and not any(allowed[:-1]), "the run did not end on the first allowed"
        assert plan <= record["examples_seen"] <= cap

        first_right = [curve.index(True) for curve in core.T.tolist()]
        assert record["core_read_at"] == checkpoints[max(first_right)]

        holdout = _verdicts(trajectory, HOLDOUT)
        assert record["holdout_accuracy"] == holdout[-4:].sum() / (4 * 8)
        lost = sum(
            any(was and not now for was, now in itertools.pairwise(curve))
            for curve in core.T.tolist()
        )
        assert record["n_forgotten"] == lost


def _reference_losses(spec, tokenizer, rates: list[float], weight_decay: float) -> list[float]:
    """The first checkpoint losses of one run, from a training loop written here. Dropout off.

    A reference implementation on BRIDGE's model and torch alone: no stacked model, no
    `vmap`, no `lexlearn.stack.cut`, no scoring and no `train.rate`. It builds the learner
    by itself from the run's `init_seed`, draws the order of its batches from the run's
    `order_seed`, and takes one AdamW step of 16 for each entry of `rates`, at that
    learning rate, on the print-to-sound cross entropy over the 32 core words. The caller
    writes the rates out, one number a step: a list of one repeated number is AdamW at a
    constant rate. The steps run on the plain attention kernel, as a stack's do.

    **Dropout must be off** (`no_dropout`), and the loop refuses a model that has any. A
    stack deals its members' masks from one generator, in its own way, so with dropout on
    no loop that trains one model by itself draws the masks a member is dealt.

    On the smoke grid the first ten checkpoints fall after 4, 5, 6, 7, 8, 10, 11, 13, 16
    and 19 updates: 64, 80, 96, 112, 128, 160, 176, 208, 256 and 304 examples. So the losses
    are the mean of updates 1 to 4 and then of each stretch between two checkpoints, and
    `rates` must end on one.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from torch.nn.functional import cross_entropy

    from lexlearn import bridge

    ends = [4, 5, 6, 7, 8, 10, 11, 13, 16, 19]
    assert len(rates) in ends, "the loop must stop on a checkpoint of the smoke grid"
    encoding = tokenizer.encode(CORE, language_map=dict.fromkeys(CORE, "EN"))
    spelling, sounds = encoding.orthographic, encoding.phonological
    model = bridge.build_model(spec.learner, tokenizer, spec.init_seed)
    drops = [m.p for m in model.modules() if isinstance(m, torch.nn.Dropout)]
    drops += [m.dropout for m in model.modules() if isinstance(m, torch.nn.MultiheadAttention)]
    assert drops and not any(drops), "the loop written here is a reference only with dropout off"
    rng = np.random.default_rng(spec.order_seed)
    order = np.concatenate([rng.permutation(32) for _pass in range(len(rates) // 2 + 1)])
    optimizer = torch.optim.AdamW(model.parameters(), lr=rates[0], weight_decay=weight_decay)
    losses = []
    for step, rate in enumerate(rates):
        index = torch.from_numpy(order[16 * step : 16 * (step + 1)])
        for group in optimizer.param_groups:
            group["lr"] = rate
        model.train()
        optimizer.zero_grad()
        with sdpa_kernel([SDPBackend.MATH]):
            logits = model(
                task="o2p",
                orth_enc_input=spelling.enc_input_ids[index],
                orth_enc_pad_mask=spelling.enc_pad_mask[index],
                phon_dec_input=sounds.dec_input_ids[index],
                phon_dec_pad_mask=sounds.dec_pad_mask[index],
            )["phon"]
            loss = cross_entropy(logits, sounds.phon_targets[index], ignore_index=35)
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach()))
    stretches = itertools.pairwise([0, *ends[: ends.index(len(rates)) + 1]])
    return [sum(losses[since:upto]) / (upto - since) for since, upto in stretches]


def _furthest(losses: list[float], others: list[float]) -> float:
    """The largest gap between two loss histories, checkpoint by checkpoint."""
    return max(abs(one - other) for one, other in zip(losses, others, strict=True))


@pytest.mark.bridge
def test_the_first_steps_match_a_training_loop_written_here(
    runs_dir, smoke_config, words, tokenizer, no_dropout
) -> None:
    """Oracle: `_reference_losses`, a training loop written in this file, for each member of
    a stack of two. Dropout is off on both sides.

    This pins what no verdict shows this early, member by member: the member's own starting
    weights, the order of its own batches, and that its loss is a mean per checkpoint over
    its own updates. The smoke schedule has its floor at its peak and no warm-up, so the
    reference is AdamW at that one rate, 0.003, for all six steps: a constant schedule is a
    constant rate.

    The contrast shows the tolerance can tell two runs apart: the member at place 1 against
    the reference of the member at place 2 misses at the first checkpoint by far more.

    With dropout off this cannot pin the masks or train mode. Those are pinned with dropout
    on: the masks by `test_a_members_masks_are_dealt_from_its_stacks_dropout_seed`, the mode
    by `test_every_step_trains_on_training_words_only_in_train_mode`.

    Catches: every member's batches drawn from the first member's stream, and one mean of
    the loss over the whole stack in place of each member's own."""
    from lexlearn import design

    cfg = _capped(smoke_config, 96)
    schedule = cfg.schedule
    assert (schedule.peak_rate, schedule.floor_rate, schedule.warmup_updates) == (0.003, 0.003, 0)
    assert (schedule.batch_size, schedule.weight_decay) == (16, 0.0)
    members = design.stack_specs(cfg)[0].members
    assert len(members) == 2
    records = [_train(member, cfg, words, tokenizer) for member in members]
    references = [
        _reference_losses(member, tokenizer, [0.003] * 6, weight_decay=0.0) for member in members
    ]
    for record, reference in zip(records, references, strict=True):
        assert record["checkpoints"] == [64, 80, 96]
        assert record["loss"] == pytest.approx(reference, abs=LOSS_TOL), record["run_id"]
    assert abs(records[0]["loss"][0] - references[1][0]) > 100 * LOSS_TOL


@pytest.mark.bridge
def test_a_members_masks_are_dealt_from_its_stacks_dropout_seed(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a reference written here on the engine itself, exact, on the stack's dropout
    seed as worked outside the package (`TINY_A_DROPOUT`). Dropout is on.

    The first stack of `tiny_a` trains six updates through `train_run`. The same six are
    then taken here: `lexlearn.stack.Stacked` built from the two members' starting seeds and
    from the seed worked by hand, and stepped on each member's own batch stream at the smoke
    rate. Each member's three recorded losses must be the reference's to the bit: the mean
    of its first four updates, then one update each. The same seeds give the same masks
    only when nothing else has drawn from torch's generator, so this also says the trainer
    built its stacked model last and drew nothing beside it.

    This is what the loop written on BRIDGE's model cannot pin: that a member's masks come
    from its stack's own dropout seed and from no other seed of the design.

    The contrast: the same reference on the second stack's dropout seed gives other losses
    for both members, from the first checkpoint on.

    Catches: the stacked model seeded from a member's `order` seed, which seeds the order of
    its words and nothing else."""
    import torch

    from lexlearn import bridge, design, stack, train

    cfg = _capped(smoke_config, 96)
    spec = design.stack_specs(cfg)[0]
    assert (spec.stack_id, spec.dropout_seed) == ("tiny_a-k01", TINY_A_DROPOUT[0])
    records = [_train(member, cfg, words, tokenizer) for member in spec.members]
    assert [record["checkpoints"] for record in records] == [[64, 80, 96]] * 2
    taught = bridge.encode_words(tokenizer, CORE)

    def by_hand(dropout_seed: int) -> list[list[float]]:
        """Each member's three checkpoint losses, from six steps of the engine driven here."""
        streams = [
            train._batches(np.ones(32, dtype=np.int64), 16, np.random.default_rng(seed))
            for seed in (member.order_seed for member in spec.members)
        ]
        engine = stack.Stacked(
            spec.members[0].learner,
            [member.init_seed for member in spec.members],
            tokenizer,
            taught,
            dropout_seed,
            cfg.schedule,
        )
        steps = [
            engine.step(torch.from_numpy(np.stack([next(s) for s in streams])), 0.003).tolist()
            for _update in range(6)
        ]
        return [[sum(mine[:4]) / 4, mine[4], mine[5]] for mine in zip(*steps, strict=True)]

    assert [record["loss"] for record in records] == by_hand(TINY_A_DROPOUT[0])
    other = by_hand(TINY_A_DROPOUT[1])
    for record, mine in zip(records, other, strict=True):
        assert all(got != theirs for got, theirs in zip(record["loss"], mine, strict=True))


@pytest.mark.bridge
def test_the_learning_rate_and_weight_decay_reach_the_optimizer(
    runs_dir, smoke_config, words, tokenizer, no_dropout
) -> None:
    """Oracle: `_reference_losses` again, for each member of a stack of two, under a
    schedule that is nobody's default: a constant rate of 0.01 and a weight decay of 0.5,
    where BRIDGE's defaults are 0.001 and 0 and the smoke config's are 0.003 and 0. A
    schedule key that never reached AdamW would leave the stack on a default and its losses
    off the reference's. The contrasts are planted too: the reference without the decay,
    and the reference at the smoke rate, must each differ from the member by far more than
    the tolerance. Dropout is off on both sides."""
    from lexlearn import design

    cfg = _overlay(
        _capped(smoke_config, 96),
        {"schedule": {"peak_rate": 0.01, "floor_rate": 0.01, "weight_decay": 0.5}},
    )
    members = design.stack_specs(cfg)[0].members
    assert len(members) == 2
    for spec in members:
        record = _train(spec, cfg, words, tokenizer)
        assert record["checkpoints"] == [64, 80, 96]
        reference = _reference_losses(spec, tokenizer, [0.01] * 6, weight_decay=0.5)
        assert record["loss"] == pytest.approx(reference, abs=LOSS_TOL), spec.run_id
        undecayed = _reference_losses(spec, tokenizer, [0.01] * 6, weight_decay=0.0)
        slower = _reference_losses(spec, tokenizer, [0.003] * 6, weight_decay=0.5)
        assert abs(undecayed[2] - record["loss"][2]) > 100 * LOSS_TOL
        assert abs(slower[2] - record["loss"][2]) > 100 * LOSS_TOL


@pytest.mark.bridge
def test_every_update_runs_at_the_rate_of_the_schedule(
    runs_dir, smoke_config, words, tokenizer, no_dropout
) -> None:
    """Oracle: `_reference_losses` at eight learning rates worked out by hand, for each
    member of a stack of two, under a schedule that is nobody's default and does everything
    inside one short run. Dropout is off on both sides.

    Batches of 16, two warm-up updates, a peak of 0.01, a floor of 0.002 reached at 96
    examples. A plan of 128 examples, capped there, is eight updates and five checkpoints.
    The warm-up ends at 32 examples, so the decline is 64 long and the updates fall at 0, a
    quarter, a half and three quarters of it, where half a cosine stands at 1,
    `(2 + sqrt(2)) / 4`, a half and `(2 - sqrt(2)) / 4` of the way from the floor to the
    peak. The last two updates are at the floor.

    The contrasts show the comparison can fail, each a loop that ignores the schedule: one
    that keeps the rate of the first update, which is what an optimizer does when no other
    rate is written into it, and one that stays at the peak. Each must miss the member by
    far more than the tolerance.

    Catches: the rate worked out once, for the first update, and handed to every update."""
    from lexlearn import design

    cfg = _overlay(
        _capped(smoke_config, 128),
        {
            "schedule": {
                "batch_size": 16,
                "warmup_updates": 2,
                "peak_rate": 0.01,
                "floor_rate": 0.002,
                "decline_examples": 96,
                "plan_examples": 128,
                "weight_decay": 0.0,
            }
        },
    )
    by_hand = [
        0.005,  # warm-up, the first of two updates: half the peak
        0.01,  # warm-up, the last update: the peak
        0.01,  # 32 examples seen: the decline starts from the peak
        0.002 + 0.008 * (2 + math.sqrt(2)) / 4,  # 48: a quarter of the way down
        0.006,  # 64: half way, the mean of peak and floor
        0.002 + 0.008 * (2 - math.sqrt(2)) / 4,  # 80: three quarters
        0.002,  # 96: the floor is reached
        0.002,  # 112: and kept
    ]
    members = design.stack_specs(cfg)[0].members
    assert len(members) == 2
    for spec in members:
        record = _train(spec, cfg, words, tokenizer)
        assert record["checkpoints"] == [64, 80, 96, 112, 128]
        assert record["schedule"] == cfg.schedule.model_dump(mode="json")
        reference = _reference_losses(spec, tokenizer, by_hand, weight_decay=0.0)
        assert record["loss"] == pytest.approx(reference, abs=LOSS_TOL), spec.run_id
        stuck_at_the_first = _reference_losses(spec, tokenizer, [0.005] * 8, weight_decay=0.0)
        stuck_at_the_peak = _reference_losses(spec, tokenizer, [0.01] * 8, weight_decay=0.0)
        assert _furthest(stuck_at_the_first, record["loss"]) > 100 * LOSS_TOL
        assert _furthest(stuck_at_the_peak, record["loss"]) > 100 * LOSS_TOL


@pytest.mark.smoke
@pytest.mark.bridge
def test_the_final_weights_are_the_weights_that_were_scored(trained, tokenizer) -> None:
    """Oracle: a round trip. The smoke config keeps the final weights only. Loaded again and
    scored again on the same words, they must give the last checkpoint's verdicts exactly,
    holdout words included. Weights from any other moment of training would not."""
    from lexlearn import bridge, readout

    scored = bridge.encode_words(tokenizer, CORE + HOLDOUT)
    inventory = bridge.phoneme_inventory("cpu")
    for spec, record, trajectory in zip(
        trained.specs, trained.records, trained.trajectories, strict=True
    ):
        name = f"ckpt-{record['examples_seen']:010d}.pt"
        folder = trained.runs_dir / spec.run_id / "weights"
        assert record["weights"] == [name]
        assert [path.name for path in folder.iterdir()] == [name]
        model = bridge.load_weights(folder / name, "cpu")
        again = readout.score_words(model, scored, inventory, record["readout_rule"], 256)
        assert again.tolist() == _verdicts(trajectory, CORE + HOLDOUT)[-1].tolist()


@pytest.mark.smoke
@pytest.mark.bridge
def test_two_seeds_give_different_runs(trained) -> None:
    """Oracle: a planted difference. The two runs are the two members of one stack: one
    learner, one list of words, one schedule, one dropout generator. They differ in the seed,
    and with it in their place in the stack, and in nothing else. So they must differ: in
    both derived seeds, in the loss before the first checkpoint, and in at least one verdict
    over the checkpoints they share. Two members that came out alike would be one replicate
    counted twice."""
    first, second = trained.records
    assert first["init_seed"] != second["init_seed"]
    assert first["order_seed"] != second["order_seed"]
    assert abs(first["loss"][0] - second["loss"][0]) > 100 * LOSS_TOL
    shared = min(first["n_checkpoints"], second["n_checkpoints"])
    one, other = (_verdicts(t, CORE + HOLDOUT)[:shared] for t in trained.trajectories)
    assert (one != other).any()


@pytest.mark.smoke
@pytest.mark.bridge
def test_collect_reads_what_train_wrote(trained, words, monkeypatch) -> None:
    """Oracle: `lexlearn.acquisition.collect`, the reader these files are written for, and
    two invariants of a run that has ended: no core word lacks a first correct checkpoint,
    and every acquisition point lies on the run's own grid, first checkpoint to last."""
    import lexlearn.paths
    from lexlearn import acquisition, design, schemas

    monkeypatch.setattr(lexlearn.paths, "RUNS_DIR", trained.runs_dir)
    rows = design.build_design(trained.cfg)
    rows = rows[rows["run_id"].isin([spec.run_id for spec in trained.specs])]
    points, runs = acquisition.collect(rows, words)
    schemas.validate(points, "acquisition")
    schemas.validate(runs, "runs")

    assert len(points) == 2 * 32
    assert not points["first_correct"].isna().any()
    assert runs["ended"].tolist() == [True, True]
    assert runs["core_read_at"].tolist() == [r["core_read_at"] for r in trained.records]
    assert runs["examples_seen"].tolist() == [r["examples_seen"] for r in trained.records]
    for record in trained.records:
        mine = points.loc[points["run_id"] == record["run_id"], "acquisition_point"]
        assert mine.between(math.log2(64), math.log2(record["examples_seen"])).all()


# --------------------------------------------------------------------------
# The same seed, a finished run, another configuration, an interrupted run
# --------------------------------------------------------------------------


@pytest.mark.smoke
@pytest.mark.bridge
def test_the_same_seed_gives_the_same_run_and_force_replaces_it(
    trained, runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a differential against `trained`, the same stack trained earlier in another
    directory. Same seeds and the same stack, so for each of its two members the same
    checkpoints, the same verdict at every checkpoint and the same loss, to the bit.
    `test_two_seeds_give_different_runs` is the contrast that shows this comparison can
    fail.

    Equal verdicts at the first checkpoint alone would show nothing: there every verdict is
    False for every seed. So the whole trajectory is compared.

    The run is trained with `force` over a finished one: a copy of `trained`'s stack, laid
    into this test's directory with a marker beside each member. `force` on the first member
    must remove both markers, because it trains the whole stack, and train from the
    beginning to each run's end. That pass keeps every checkpoint's weights, so it must also
    leave one file per checkpoint, the one a run ended at included.

    Then the markers are planted again. A second pass with `force` is capped at 900
    examples, which the grid passes at 1024, its 17th checkpoint, so each member must stop
    there as `capped`, give the first 17 checkpoints of the same run a third time, and leave
    its one file where the first pass left one per checkpoint. This early no verdict is
    right in either seed, so the loss is what tells the same run from another."""
    spec = trained.specs[0]
    _copied(trained)
    markers = [paths.run_dir(member.run_id) / "marker" for member in trained.specs]
    for marker in markers:
        marker.write_text("left by an earlier run")

    kept = _overlay(smoke_config, {"checkpoints": {"keep_weights": "all"}})
    _train(spec, kept, words, tokenizer, force=True)
    assert not any(marker.exists() for marker in markers), "force left a finished run's files"
    for member, reference, then in zip(
        trained.specs, trained.records, trained.trajectories, strict=True
    ):
        record = json.loads(paths.run_record(member.run_id).read_text(encoding="utf-8"))
        expected = _verdicts(then, CORE + HOLDOUT)
        assert record["checkpoints"] == reference["checkpoints"]
        got = _verdicts(_trajectory(member.run_id), CORE + HOLDOUT)
        assert got.shape == expected.shape and (got == expected).all()
        assert record["loss"] == reference["loss"], member.run_id
        assert record["core_read_at"] == reference["core_read_at"]
        on_disk = sorted(path.name for path in paths.run_weights_dir(member.run_id).iterdir())
        assert on_disk == record["weights"]
        assert record["weights"] == [
            f"ckpt-{examples:010d}.pt" for examples in record["checkpoints"]
        ]
    for marker in markers:
        marker.write_text("left by an earlier run")

    _train(spec, _capped(smoke_config, 900), words, tokenizer, force=True)
    assert not any(marker.exists() for marker in markers), "force left a finished run's files"
    for member, reference, then in zip(
        trained.specs, trained.records, trained.trajectories, strict=True
    ):
        again = json.loads(paths.run_record(member.run_id).read_text(encoding="utf-8"))
        expected = _verdicts(then, CORE + HOLDOUT)[:17]
        assert (again["status"], again["n_checkpoints"]) == ("capped", 17)
        assert again["checkpoints"] == reference["checkpoints"][:17]
        got = _verdicts(_trajectory(member.run_id), CORE + HOLDOUT)
        assert got.shape == expected.shape and (got == expected).all()
        assert again["loss"] == reference["loss"][:17], member.run_id
        on_disk = sorted(path.name for path in paths.run_weights_dir(member.run_id).iterdir())
        assert on_disk == again["weights"] == ["ckpt-0000001024.pt"]


@pytest.mark.bridge
def test_a_finished_run_is_not_trained_again(runs_dir, smoke_config, words, tokenizer) -> None:
    """Oracle: file modification times, and a planted marker. A second call must return the
    same `run.json` and touch nothing: every file keeps its time and the marker stays. The
    marker is what a retraining would remove, as the `force` test shows."""
    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 200))
    spec = design.run_specs(cfg)[0]
    first = _train(spec, cfg, words, tokenizer)
    folder = paths.run_dir(spec.run_id)
    (folder / "marker").write_text("planted")
    files = sorted(path for path in folder.rglob("*") if path.is_file())
    assert {path.name for path in files} >= {"run.json", "trajectory.parquet", "marker"}
    before = {path: path.stat().st_mtime_ns for path in files}

    assert train.train_run(spec, cfg, words, tokenizer) == paths.run_record(spec.run_id)
    second = json.loads(paths.run_record(spec.run_id).read_text(encoding="utf-8"))

    assert sorted(path for path in folder.rglob("*") if path.is_file()) == files
    assert {path: path.stat().st_mtime_ns for path in files} == before
    assert second == first


@pytest.mark.bridge
def test_a_finished_run_is_known_before_any_word_is_encoded(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a count on the real path, read by a spy on `encode_words`.

    A finished run is known by its record and its fingerprint, and neither needs a word
    encoded. The first call trains, so it encodes the training words and the scored words.
    The second call, on the run that is then finished, must encode nothing: a `train` over
    an array that is mostly trained would otherwise put every word through BRIDGE's
    tokenizer once for each run already on disk. The contrast is the same call with
    `force`, which trains again and so encodes both lists again."""
    from lexlearn import design, train

    encoded, _, _ = _spy_on_batches(monkeypatch)
    cfg = _in_ones(_capped(smoke_config, 80))
    spec = design.run_specs(cfg)[0]
    _train(spec, cfg, words, tokenizer)
    assert encoded == [CORE, CORE + HOLDOUT]

    assert train.train_run(spec, cfg, words, tokenizer) == paths.run_record(spec.run_id)
    assert encoded == [CORE, CORE + HOLDOUT], "the words of a finished run were encoded again"

    _train(spec, cfg, words, tokenizer, force=True)
    assert encoded == [CORE, CORE + HOLDOUT] * 2


def _generators() -> tuple:
    """The state of the three generators a BRIDGE model reseeds when it is built: torch's,
    numpy's global one and Python's `random`. Two of these are equal only when no number was
    drawn from any of them and none was seeded in between."""
    import random

    import torch

    kind, keys, *rest = np.random.get_state()
    return torch.get_rng_state().tolist(), (kind, keys.tolist(), *rest), random.getstate()


@pytest.mark.bridge
def test_a_call_that_trains_nothing_builds_no_model_and_moves_no_generator(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a count on the real path, read by a spy on `build_model`, and the state of
    the three generators before and after each call.

    Building a model reseeds torch, numpy and `random` for the whole process. A call that
    trains nothing must build none and leave all three where they stood. Three such calls:
    a finished run handed back, a run finished under other settings and refused, and a run
    owed training whose words BRIDGE cannot take. The last gets as far as the encodings, so
    it also says that nothing is built before the words are known to encode.

    The control is the run that is owed training, on a table it can train on: one model
    built, from that run's own starting seed, and all three generators moved. Each of the
    two runs is a stack of its own here, so one run owed training is one model."""
    from lexlearn import bridge, design, train

    cfg = _in_ones(_capped(smoke_config, 80))
    done, owed = design.run_specs(cfg)[:2]
    _train(done, cfg, words, tokenizer)
    built: list[int] = []
    build = bridge.build_model

    def spy_build(learner, tokenizer, init_seed):
        built.append(init_seed)
        return build(learner, tokenizer, init_seed)

    monkeypatch.setattr(bridge, "build_model", spy_build)
    other_settings = _overlay(cfg, {"schedule": {"plan_examples": 32}})
    unreadable = _table(tokenizer, ["cat", "dog"], ["bed"])
    unreadable["word"] = unreadable["word"].replace({"dog": "qwertyuiopzz"})
    before = _generators()

    assert train.train_run(done, cfg, words, tokenizer) == paths.run_record(done.run_id)
    assert built == [] and _generators() == before, "a finished run built a model"
    with pytest.raises(LexlearnError, match="other settings"):
        train.train_run(done, other_settings, words, tokenizer)
    assert built == [] and _generators() == before, "a refused run built a model"
    with pytest.raises(LexlearnError, match="qwertyuiopzz"):
        train.train_run(owed, cfg, unreadable, tokenizer)
    assert built == [] and _generators() == before, "a model was built before the words encoded"

    _train(owed, cfg, words, tokenizer)
    assert built == [owed.init_seed]
    assert all(now != then for now, then in zip(_generators(), before, strict=True))


@pytest.mark.smoke
@pytest.mark.bridge
def test_a_finished_run_is_reused_only_for_what_it_was(
    trained, runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a planted marker that only a retraining removes, and the record of `trained`.

    The finished run is a copy of `trained`'s first, laid into this test's own directory
    with its mate and with a marker beside each. The same call under the same config must
    hand that record back whole, its wall time included: a call that trained would have
    written its own.

    A setting training never reads leaves a finished run finished: the label, an analysis
    setting, which weights are kept, and the cap. Each of these changes the config hash and
    none changes the fingerprint. A setting that decides the run's numbers makes it another
    run: refused, and left untouched. Two are tried. `schedule.plan_examples`, with the
    decline shortened to fit under it. And `design.seeds`, which training does read: at 12
    seeds in the same two stacks the run sits in a stack of six, where it would be dealt
    other masks. With `force` the run is trained again and recorded under the new
    fingerprint.

    The plan of that training is 96 examples and its scoring pass is planted, every verdict
    right, so both members end at the third checkpoint, 96 examples. That leaves an ended
    run this process trained in this directory, which the copy is not, and the same four
    settings must leave it finished too. The planted scoring stays in place and holds no
    seventh row, so a call that trained again would fail inside the training, before the
    markers are looked at."""
    from lexlearn import design, readout, train
    from lexlearn.config import config_hash

    cfg = smoke_config
    spec = design.run_specs(cfg)[0]
    assert spec == trained.specs[0] and cfg == trained.cfg
    copied = _copied(trained)[0]
    markers = [paths.run_dir(member.run_id) / "marker" for member in trained.specs]
    for marker in markers:
        marker.write_text("planted")
    first = _train(spec, cfg, words, tokenizer)
    assert all(marker.exists() for marker in markers), (
        "the copy of a finished run was trained again"
    )
    assert first == copied
    assert first["ended"], "the reuse rule for an ended run needs an ended run"

    harmless = (
        {"run": {"tag": "another label"}},
        {"analysis": {"n_splits": 77}},
        {"checkpoints": {"keep_weights": "none"}},
        {"extension": {"max_examples": cfg.extension.max_examples * 4}},
    )

    def left_finished(base, what: str) -> None:
        for change in harmless:
            other = _overlay(base, change)
            assert train.train_run(spec, other, words, tokenizer) == paths.run_record(spec.run_id)
            assert all(marker.exists() for marker in markers), f"{change} retrained {what}"

    left_finished(cfg, "a finished run")
    assert config_hash(_overlay(cfg, harmless[1])) != config_hash(cfg)

    changed = _overlay(cfg, {"schedule": {"decline_examples": 96, "plan_examples": 96}})
    more_seeds = _overlay(cfg, {"design": {"seeds": 12}})
    assert design.run_specs(more_seeds)[0] == spec, "more seeds changed the run's own seeds"
    for other in (changed, more_seeds):
        with pytest.raises(LexlearnError, match="other settings"):
            train.train_run(spec, other, words, tokenizer)
        assert all(marker.exists() for marker in markers), "a refused call removed a finished run"
        kept = json.loads(paths.run_record(spec.run_id).read_text(encoding="utf-8"))
        assert kept["fingerprint"] == first["fingerprint"]

    monkeypatch.setattr(readout, "score_words", _scripted([[1] * 40] * 6))
    forced = _train(spec, changed, words, tokenizer, force=True)
    assert not any(marker.exists() for marker in markers)
    assert (forced["status"], forced["checkpoints"]) == ("ended", [64, 80, 96])
    assert forced["fingerprint"] != first["fingerprint"]
    assert forced["fingerprint"] == train.expected_fingerprint(spec, changed, words)

    for marker in markers:
        marker.write_text("planted")
    left_finished(changed, "a run this test trained")


@pytest.mark.smoke
@pytest.mark.bridge
def test_a_capped_run_gets_more_training_when_the_cap_is_raised(
    trained, runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a planted marker, and a differential against the same seeds trained under the
    smoke plan.

    Under a plan of one update, a run capped at 900 examples is kept as it is under the same
    cap or a lower one. Raise the cap past the 1024 examples it saw and the same call trains
    it again from the start, with no `force`, in its stack: its mate was capped beside it
    and is owed the same. The plan is long past, so each run trains on only while a core
    word has never been read right: it must now end, at the checkpoint where its own last
    core word is first read. `trained` holds the same stack under the smoke plan, which
    changes no update, and its records say where those checkpoints are, another for each
    member. Up to there each run must agree with its record in `trained` checkpoint for
    checkpoint, verdict for verdict and loss for loss, to the bit. That is the outline's
    "give it more training" for a run with a word unread."""
    from lexlearn import design, train

    capped = _capped(smoke_config, 900)
    spec = design.run_specs(capped)[0]
    short = _train(spec, capped, words, tokenizer)
    assert (short["status"], short["max_examples"]) == ("capped", 900)
    marker = paths.run_dir(spec.run_id) / "marker"
    marker.write_text("planted")

    for same_or_lower in (capped, _capped(smoke_config, 500)):
        train.train_run(spec, same_or_lower, words, tokenizer)
        assert marker.exists(), "a capped run was retrained without a higher cap"

    raised = _capped(smoke_config, smoke_config.extension.max_examples)
    longer = _train(spec, raised, words, tokenizer)
    assert not marker.exists(), "raising the cap did not retrain the capped run"
    assert longer["fingerprint"] == short["fingerprint"], "the cap must not enter the fingerprint"
    ends = []
    for member, reference, then in zip(
        trained.specs, trained.records, trained.trajectories, strict=True
    ):
        longer = json.loads(paths.run_record(member.run_id).read_text(encoding="utf-8"))
        read = reference["checkpoints"].index(reference["core_read_at"]) + 1
        assert read > short["n_checkpoints"], "the reference had read every word inside the low cap"
        assert (longer["status"], longer["core_read_at"]) == ("ended", reference["core_read_at"])
        assert longer["examples_seen"] == reference["core_read_at"]
        assert longer["checkpoints"] == reference["checkpoints"][:read]
        assert longer["loss"] == reference["loss"][:read], member.run_id
        got = _verdicts(_trajectory(member.run_id), CORE + HOLDOUT)
        expected = _verdicts(then, CORE + HOLDOUT)[:read]
        assert got.shape == expected.shape and (got == expected).all()
        ends.append(longer["examples_seen"])
    assert len(set(ends)) == 2, "both members end together: one cannot be told from its mate"


@pytest.mark.bridge
def test_a_cap_raise_the_run_has_already_passed_does_not_retrain_it(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: the grid, by hand, and a planted marker that only a retraining removes.

    The grid runs 176, 208, 256. A cap of 200 stops the run at 208 examples, the first
    checkpoint at or past it. Under a cap of 205, or of exactly 208, a rerun would stop at
    that same checkpoint, so the run on disk already is that run: it must be kept, marker
    and record untouched. A cap of 209 lets training reach 256, so the run is owed more and
    is trained again from the start. The reuse rule compares the new cap with the examples
    the run saw, not with the cap it stopped under."""
    from lexlearn import design

    capped = _in_ones(_capped(smoke_config, 200))
    spec = design.run_specs(capped)[0]
    first = _train(spec, capped, words, tokenizer)
    assert (first["status"], first["examples_seen"], first["max_examples"]) == ("capped", 208, 200)
    marker = paths.run_dir(spec.run_id) / "marker"
    marker.write_text("planted")

    for cap in (205, 208):
        kept = _train(spec, _in_ones(_capped(smoke_config, cap)), words, tokenizer)
        assert marker.exists(), f"a cap of {cap} retrained a run that had seen 208 examples"
        assert kept == first

    longer = _train(spec, _in_ones(_capped(smoke_config, 209)), words, tokenizer)
    assert not marker.exists(), "a cap past the examples seen did not retrain the capped run"
    assert (longer["status"], longer["examples_seen"], longer["max_examples"]) == (
        "capped",
        256,
        209,
    )
    assert longer["checkpoints"][:-1] == first["checkpoints"]


@pytest.mark.smoke
@pytest.mark.bridge
def test_an_interrupted_run_is_trained_again_from_the_start(
    trained, runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a differential against `trained`, the same stack trained without an
    interruption.

    The training is killed for real, inside the first member's fourth scoring pass, with
    every checkpoint's weights kept. That is the stack's seventh pass: its two members are
    scored in turn. What is left must read as unfinished, for both members: three weight
    files each, no trajectory and no `run.json`. A stray file is planted beside the first
    member's. The next call must clear all of it and give the uninterrupted runs exactly,
    which a resume from the leftovers would not: for each member its checkpoints, its
    verdicts and its losses, to the bit."""
    from lexlearn import design, readout, train

    cfg = _overlay(smoke_config, {"checkpoints": {"keep_weights": "all"}})
    spec = design.run_specs(cfg)[0]
    assert design.stack_of(spec, cfg) == trained.stack
    real, calls = readout.score_words, itertools.count(1)

    def killed_at_the_seventh(*arguments):
        if next(calls) == 7:
            raise RuntimeError("killed")
        return real(*arguments)

    with monkeypatch.context() as patch:
        patch.setattr(readout, "score_words", killed_at_the_seventh)
        with pytest.raises(RuntimeError, match="killed"):
            train.train_run(spec, cfg, words, tokenizer)

    for member in trained.specs:
        folder = paths.run_dir(member.run_id)
        left = sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())
        assert left == [f"weights/ckpt-{examples:010d}.pt" for examples in (64, 80, 96)]
        assert not paths.run_record(member.run_id).exists()
    (paths.run_dir(spec.run_id) / "weights" / "ckpt-0000000001.pt").write_bytes(b"stale")

    _train(spec, cfg, words, tokenizer)

    for member, reference, then in zip(
        trained.specs, trained.records, trained.trajectories, strict=True
    ):
        record = json.loads(paths.run_record(member.run_id).read_text(encoding="utf-8"))
        assert record["status"] == "ended"
        assert record["checkpoints"] == reference["checkpoints"]
        got = _verdicts(_trajectory(member.run_id), CORE + HOLDOUT)
        assert (got == _verdicts(then, CORE + HOLDOUT)).all()
        assert record["loss"] == reference["loss"], member.run_id
        on_disk = sorted(path.name for path in paths.run_weights_dir(member.run_id).iterdir())
        assert on_disk == record["weights"]
        assert record["weights"] == [
            f"ckpt-{examples:010d}.pt" for examples in record["checkpoints"]
        ]


@pytest.mark.bridge
def test_a_run_that_dies_writing_its_trajectory_leaves_no_record(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a constructed failure. `run.json` means the run is complete, so it must be
    written after the trajectory. The write of the trajectory is made to fail: the run's
    directory must then hold no `run.json`, and the next call must train the run."""
    from lexlearn import design, provenance, train

    cfg = _in_ones(_capped(smoke_config, 200))
    spec = design.run_specs(cfg)[0]

    def disk_full(*arguments, **options):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(provenance, "write_table", disk_full)
        with pytest.raises(OSError, match="disk full"):
            train.train_run(spec, cfg, words, tokenizer)
    assert paths.run_dir(spec.run_id).is_dir()
    assert not paths.run_record(spec.run_id).exists()

    record = _train(spec, cfg, words, tokenizer)
    assert (record["status"], record["examples_seen"]) == ("capped", 208)
    assert len(_trajectory(spec.run_id)) == record["n_checkpoints"] * 40


@pytest.mark.bridge
def test_a_run_that_dies_saving_its_final_weights_leaves_no_record(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a constructed failure. `run.json` names the weights a run kept, so under
    `keep_weights: final` that one file must be on disk before the record is. The save is
    made to fail: the run's directory must then hold no `run.json`, and the next call must
    train the run and leave the file its record names."""
    from lexlearn import bridge, design, train

    cfg = _in_ones(_capped(smoke_config, 200))
    assert cfg.checkpoints.keep_weights == "final"
    spec = design.run_specs(cfg)[0]

    def disk_full(*arguments):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(bridge, "save_weights", disk_full)
        with pytest.raises(OSError, match="disk full"):
            train.train_run(spec, cfg, words, tokenizer)
    assert paths.run_dir(spec.run_id).is_dir()
    assert not paths.run_record(spec.run_id).exists()

    record = _train(spec, cfg, words, tokenizer)
    assert record["weights"] == ["ckpt-0000000208.pt"]
    assert [path.name for path in paths.run_weights_dir(spec.run_id).iterdir()] == record["weights"]


@pytest.mark.bridge
def test_no_run_trains_with_deterministic_algorithms_off(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a constructed failure, and the files on disk before and after it.

    Torch's switch is turned off, as in a process that never called
    `lexlearn.bridge.configure_bridge_device`. `train_run` must refuse, naming that
    function, before it touches the run's folder: the leftovers of an interrupted run are
    still there, byte for byte and with their times. With the switch back on the same call
    trains, and the record says the switch was on.

    Catches: a trainer that trains whatever the switch says, so that the runs of one design
    could be trained two ways.
    """
    import torch

    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 200))
    spec = design.run_specs(cfg)[0]
    folder = paths.run_dir(spec.run_id)
    folder.mkdir(parents=True)
    (folder / "left by an interrupted run").write_text("planted")
    before = _files(folder)

    assert torch.are_deterministic_algorithms_enabled(), "the tokenizer fixture configures"
    torch.use_deterministic_algorithms(False)
    try:
        with pytest.raises(LexlearnError, match="configure_bridge_device"):
            train.train_run(spec, cfg, words, tokenizer)
        assert _files(folder) == before
    finally:
        torch.use_deterministic_algorithms(True)

    record = _train(spec, cfg, words, tokenizer)
    assert record["deterministic"] is True
    assert not (folder / "left by an interrupted run").exists()


# --------------------------------------------------------------------------
# The cap, and which weights are kept
# --------------------------------------------------------------------------


@pytest.mark.smoke
@pytest.mark.bridge
def test_a_capped_run_is_recorded_as_not_ended_and_kept(
    trained, runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: the grid, by hand, and a differential against the same seed under the smoke
    plan and cap.

    The cap is 900 examples. The grid passes 864 and then 1024, so the run stops at 1024,
    its 17th checkpoint: the first at or past the cap. Some core word is still unread that
    early, so the run is `capped`. A cap changes nothing before it: the 17 checkpoints must
    equal the first 17 of the same seed trained to its end in the same stack, verdicts and
    losses, to the bit.

    `acquisition.collect` must keep the run and mark it, never drop it."""
    from lexlearn import acquisition, design

    cfg = _capped(smoke_config, 900)
    spec = design.run_specs(cfg)[0]
    record = _train(spec, cfg, words, tokenizer)

    assert (record["status"], record["ended"], record["core_read_at"]) == (
        "capped",
        False,
        None,
    )
    assert record["checkpoints"][-2:] == [864, 1024]
    assert (record["examples_seen"], record["n_checkpoints"]) == (1024, 17)
    assert record["weights"] == ["ckpt-0000001024.pt"]
    got = _verdicts(_trajectory(spec.run_id), CORE + HOLDOUT)
    assert (got == _verdicts(trained.trajectories[0], CORE + HOLDOUT)[:17]).all()
    assert record["loss"] == trained.records[0]["loss"][:17]

    rows = design.build_design(cfg)
    points, runs = acquisition.collect(rows[rows["run_id"] == spec.run_id], words)
    assert runs["ended"].tolist() == [False]
    assert runs["core_read_at"].isna().all()
    assert len(points) == 32
    never = ~got[:, :32].any(axis=0)
    assert never.any(), "this cap was chosen so that some core word is never right"
    assert points.loc[never, "first_correct"].isna().all()
    assert (points.loc[never, "acquisition_point"] == math.log2(1024)).all()


@pytest.mark.smoke
@pytest.mark.bridge
def test_every_checkpoint_keeps_the_weights_it_was_scored_with(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a round trip per checkpoint. With `keep_weights: all` each checkpoint's file,
    loaded and scored again, must give that checkpoint's row of the trajectory. The cap of
    3000 ends the run at 3440 examples, part way through acquisition, so the rows differ from
    one another and a file saved at the wrong moment would not match its row."""
    from lexlearn import bridge, design, readout

    cfg = _in_ones(_capped(smoke_config, 3000), {"checkpoints": {"keep_weights": "all"}})
    spec = design.run_specs(cfg)[0]
    record = _train(spec, cfg, words, tokenizer)
    got = _verdicts(_trajectory(spec.run_id), CORE + HOLDOUT)

    assert record["examples_seen"] == 3440
    assert record["weights"] == [f"ckpt-{examples:010d}.pt" for examples in record["checkpoints"]]
    assert len({tuple(row) for row in got.tolist()}) > 1, "every checkpoint has the same verdicts"
    scored = bridge.encode_words(tokenizer, CORE + HOLDOUT)
    inventory = bridge.phoneme_inventory("cpu")
    for row, name in zip(got.tolist(), record["weights"], strict=True):
        model = bridge.load_weights(paths.run_weights_dir(spec.run_id) / name, "cpu")
        assert readout.score_words(model, scored, inventory, "log_odds", 256).tolist() == row


@pytest.mark.bridge
@pytest.mark.parametrize(("cap", "examples_seen"), [(3000, 3440), (2500, 2896)])
def test_a_number_keeps_the_weights_of_a_coarser_grid_and_of_the_last_checkpoint(
    runs_dir, smoke_config, words, tokenizer, cap, examples_seen
) -> None:
    """Oracle: the smoke grid by hand, and a round trip per kept file.

    The smoke grid scores 4 times a doubling from 64 examples, one checkpoint a step from 4
    steps of 16 on, so its checkpoints are entries 0, 1, 2 ... of the grid and the grid of 2
    a doubling is entries 0, 2, 4 ... `keep_weights: 2` must keep every second checkpoint
    from the first, and the last. A cap of 3000 ends the run at 3440 examples, entry 23,
    off the coarser grid: one file more for the last. A cap of 2500 ends it at 2896, entry
    22, on it: the last is kept once. Each kept file, loaded and scored again, must give its
    checkpoint's row of the trajectory, so a file saved at the wrong moment is caught too."""
    from lexlearn import bridge, design, readout

    cfg = _in_ones(_capped(smoke_config, cap), {"checkpoints": {"keep_weights": 2}})
    spec = design.run_specs(cfg)[0]
    record = _train(spec, cfg, words, tokenizer)
    checkpoints = record["checkpoints"]

    assert record["examples_seen"] == examples_seen == checkpoints[-1]
    assert checkpoints == _grid(cfg, cfg.schedule.batch_size, len(checkpoints))
    expected = checkpoints[::2] + ([] if len(checkpoints) % 2 else checkpoints[-1:])
    assert record["weights"] == [f"ckpt-{examples:010d}.pt" for examples in expected]
    assert sorted(p.name for p in paths.run_weights_dir(spec.run_id).iterdir()) == record["weights"]
    rows = dict(
        zip(checkpoints, _verdicts(_trajectory(spec.run_id), CORE + HOLDOUT).tolist(), strict=True)
    )
    scored = bridge.encode_words(tokenizer, CORE + HOLDOUT)
    inventory = bridge.phoneme_inventory("cpu")
    for examples, name in zip(expected, record["weights"], strict=True):
        model = bridge.load_weights(paths.run_weights_dir(spec.run_id) / name, "cpu")
        got = readout.score_words(model, scored, inventory, "log_odds", 256).tolist()
        assert got == rows[examples]


@pytest.mark.bridge
def test_weights_kept_on_another_drive_are_written_there_and_cleared_with_the_run(
    runs_dir, smoke_config, words, tokenizer, tmp_path, monkeypatch
) -> None:
    """Oracle: the two directory listings, and a planted stale file.

    With `paths.WEIGHTS_DIR` set, a run's weights go to `<that folder>/<run_id>/` and its own
    directory holds the record and the trajectory and no weights. `run.json` names the folder.
    Planted: a file left there by an earlier, longer attempt. Training the run again must
    remove it, or it would sit among this attempt's checkpoints as one of them. The control
    is a second run trained with the setting off, whose weights sit inside its directory."""
    import lexlearn.paths
    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 200), {"checkpoints": {"keep_weights": "all"}})
    spec, control = design.run_specs(cfg)[:2]
    drive = tmp_path / "drive"
    drive.mkdir()

    inside = _train(control, cfg, words, tokenizer)
    assert inside["weights_dir"] == str(runs_dir / control.run_id / "weights")
    assert (
        sorted(p.name for p in (runs_dir / control.run_id / "weights").iterdir())
        == inside["weights"]
    )

    monkeypatch.setattr(lexlearn.paths, "WEIGHTS_DIR", drive)
    assert paths.run_weights_dir(spec.run_id) == drive / spec.run_id
    (drive / spec.run_id).mkdir()
    (drive / spec.run_id / "ckpt-9999999999.pt").write_bytes(b"left by a longer attempt")

    record = _train(spec, cfg, words, tokenizer)
    assert record["weights_dir"] == str(drive / spec.run_id)
    assert sorted(p.name for p in (drive / spec.run_id).iterdir()) == record["weights"]
    assert len(record["weights"]) == record["n_checkpoints"] > 1
    in_run = sorted(p.name for p in paths.run_dir(spec.run_id).iterdir())
    assert in_run == ["run.json", "trajectory.parquet", "trajectory.parquet.prov.json"]

    again = train.train_run(spec, cfg, words, tokenizer, force=True)
    assert json.loads(again.read_text())["weights"] == record["weights"]
    assert sorted(p.name for p in (drive / spec.run_id).iterdir()) == record["weights"]


def test_room_for_the_weights_is_worked_out_before_training_and_a_missing_drive_is_refused(
    runs_dir, smoke_config, tmp_path, monkeypatch
) -> None:
    """Oracle: arithmetic on the smoke grid, and two constructed refusals.

    The smoke grid scores at 64 examples and then 4 times a doubling, so a cap of 256
    examples is reached at the 9th checkpoint: 9 files a run under `all`, 5 under `2` (every
    second checkpoint, the last among them), 1 under `final`, 0 under `none`. With 1,000
    weights a learner that is 4,000 bytes a file.

    Refused: a drive with one byte too little free space, by the two numbers and the
    variable to set. And `LEXLEARN_WEIGHTS_DIR` naming a folder that is not there, which is
    what an unplugged drive looks like. That folder must not be created."""
    import shutil

    import lexlearn.paths
    from lexlearn import design, train

    cfg = _capped(smoke_config, 256)
    specs = design.run_specs(cfg)[:3]
    sizes = {spec.config: 1000 for spec in specs}
    grid = _grid(cfg, cfg.schedule.batch_size, 12)
    assert grid.index(256) == 8, "the cap is not the 9th checkpoint of the smoke grid"

    def need(keep: str | int) -> int:
        return train.weights_room(
            specs, _overlay(cfg, {"checkpoints": {"keep_weights": keep}}), sizes
        )[0]

    assert need("all") == 3 * 9 * 4000
    assert need("final") == 3 * 1 * 4000
    assert need("none") == 0
    # Every second checkpoint, entries 0 to 8, the last among them; at a cap of 208 the run
    # stops at entry 7, off that grid, and keeps entries 0 to 6 and the last.
    assert need(2) == 3 * 5 * 4000
    assert grid.index(208) == 7
    assert (
        train.weights_room(
            specs, _overlay(_capped(smoke_config, 208), {"checkpoints": {"keep_weights": 2}}), sizes
        )[0]
        == 3 * 5 * 4000
    )
    _, free, where = train.weights_room(specs, cfg, sizes)
    assert where == runs_dir and free == shutil.disk_usage(runs_dir).free

    usage = shutil.disk_usage(runs_dir)
    tight = type(usage)(usage.total, usage.total - 3 * 9 * 4000 + 1, 3 * 9 * 4000 - 1)
    kept = _overlay(cfg, {"checkpoints": {"keep_weights": "all"}})
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda path: tight)
        with pytest.raises(LexlearnError, match="3 runs still to train keep up to .* GB free"):
            train.weights_room(specs, kept, sizes)
        patch.setattr(shutil, "disk_usage", lambda path: type(usage)(usage.total, 0, 3 * 9 * 4000))
        assert train.weights_room(specs, kept, sizes)[0] == 3 * 9 * 4000

    unplugged = tmp_path / "not" / "mounted"
    monkeypatch.setattr(lexlearn.paths, "WEIGHTS_DIR", unplugged)
    with pytest.raises(LexlearnError, match="LEXLEARN_WEIGHTS_DIR names .* which is not there"):
        train.weights_room(specs, kept, sizes)
    assert not unplugged.exists()
    present = tmp_path / "drive"
    present.mkdir()
    monkeypatch.setattr(lexlearn.paths, "WEIGHTS_DIR", present)
    assert train.weights_room(specs, kept, sizes)[2] == present


@pytest.mark.bridge
def test_no_weights_are_kept_when_none_are_asked_for(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: the directory listing. `keep_weights: none` leaves the trajectory, its sidecar
    and `run.json`, and nothing else."""
    from lexlearn import design

    cfg = _in_ones(_capped(smoke_config, 200), {"checkpoints": {"keep_weights": "none"}})
    spec = design.run_specs(cfg)[0]
    record = _train(spec, cfg, words, tokenizer)
    assert record["weights"] == []
    assert sorted(path.name for path in paths.run_dir(spec.run_id).iterdir()) == [
        "run.json",
        "trajectory.parquet",
        "trajectory.parquet.prov.json",
    ]


# --------------------------------------------------------------------------
# How a run ends, and the bookkeeping, on planted verdicts
# --------------------------------------------------------------------------

#: Examples seen at the first nine checkpoints of the smoke grid, by hand: it aims at 64
#: examples and then four checkpoints to a doubling, in steps of 16.
GRID = [64, 80, 96, 112, 128, 160, 176, 208, 256]

#: Verdicts by checkpoint for three core words (`cat`, `dog`, `sun`) and two holdout words
#: (`bed`, `map`). `cat` is first right at checkpoint 1 and the other two at checkpoint 2,
#: `cat` is lost at 3, and from 4 on every core word stays right. Holdout verdicts right, of
#: two: 0, 0, 1, 1, 2, 1, 1.
PLANTED = [
    [0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0],
    [1, 1, 1, 1, 0],
    [0, 1, 1, 1, 0],
    [1, 1, 1, 1, 1],
    [1, 1, 1, 0, 1],
    [1, 1, 1, 0, 1],
]


def _planted_run(cfg, tokenizer, monkeypatch, rows: list[list[int]]) -> tuple[dict, list]:
    """Train seed 1 of `tiny_a` on `cat`, `dog`, `sun` with `bed` and `map` held out, the
    scoring pass replaced by `rows`. Returns the record and the trajectory's rows, in the
    order planted. The training steps are real.

    `cfg` puts the run in a stack of its own (`_in_ones`), so the stack is scored once a
    checkpoint and row `j` is the run's verdicts at checkpoint `j`. How the members of a
    larger stack each stop on their own verdicts has its tests in the stack's section."""
    from lexlearn import design, readout

    spec = design.run_specs(cfg)[0]
    assert design.stack_of(spec, cfg).members == (spec,)
    table = _table(tokenizer, ["cat", "dog", "sun"], ["bed", "map"])
    monkeypatch.setattr(readout, "score_words", _scripted(rows))
    record = _train(spec, cfg, table, tokenizer)
    got = _verdicts(_trajectory(spec.run_id), ["cat", "dog", "sun", "bed", "map"])
    return record, got.astype(int).tolist()


@pytest.mark.bridge
@pytest.mark.parametrize(
    ("plan", "stops_after", "forgotten", "holdout_accuracy"),
    [(64, 3, 0, 1 / 6), (128, 5, 1, 4 / 8), (129, 6, 1, 5 / 8)],
    ids=["plan_long_past", "plan_on_a_checkpoint", "plan_just_past_a_checkpoint"],
)
def test_a_run_stops_when_the_planted_curves_say_so(
    plan: int,
    stops_after: int,
    forgotten: int,
    holdout_accuracy: float,
    runs_dir,
    smoke_config,
    tokenizer,
    monkeypatch,
) -> None:
    """Oracle: hand computation on `PLANTED`, which stands in for the scoring pass. The
    training steps are real.

    Every core word has been read by checkpoint 2. A plan of 64 examples is trained at the
    first checkpoint, so the run goes on only for its unread words and ends at checkpoint 2,
    after 3 checkpoints. A plan of 128 is checkpoint 4 itself, so the run ends there, after
    5. A plan of 129 is first reached at checkpoint 5, 160 examples, so the run ends after 6.

    Whatever the plan, `core_read_at` is checkpoint 2, where the last core word was first
    read. It is not checkpoint 4, from which every core word stays right. A run that goes
    past checkpoint 3 has forgotten one core word: the holdout word that was lost at
    checkpoint 5 does not count. Holdout accuracy is the share of holdout verdicts right
    over the last four checkpoints, or over all three of the shortest run: 1 of 6, 4 of 8
    and 5 of 8. The last checkpoint alone would give 1 of 2, 2 of 2 and 1 of 2."""
    cfg = _in_ones(_planned(smoke_config, plan, 256))
    record, got = _planted_run(cfg, tokenizer, monkeypatch, PLANTED)

    grid = _grid(cfg, 16, stops_after)
    assert grid == GRID[:stops_after]
    assert (record["status"], record["ended"]) == ("ended", True)
    assert record["checkpoints"] == grid
    assert record["core_read_at"] == grid[2]
    assert record["n_forgotten"] == forgotten
    assert record["holdout_accuracy"] == holdout_accuracy
    assert (record["n_core"], record["n_holdout"], record["n_training_words"]) == (3, 2, 3)
    assert got == PLANTED[:stops_after]


@pytest.mark.bridge
@pytest.mark.parametrize(("plan", "last"), [(200, 208), (208, 208), (209, 256)])
def test_a_run_that_read_every_word_early_trains_to_the_plans_length(
    plan: int, last: int, runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: the grid, by hand, in `GRID`. Every planted verdict is right from the first
    checkpoint on, so every core word has been read at 64 examples. The run must not end
    there, nor at any checkpoint under the plan's length: it ends at the first checkpoint at
    or past it. A plan of 200 or of exactly 208 ends it at 208, and a plan of 209 at 256.
    `core_read_at` stays 64, so the record says how much room the plan left."""
    cfg = _in_ones(_planned(smoke_config, plan, 1024))
    record, _ = _planted_run(cfg, tokenizer, monkeypatch, [[1] * 5] * 9)

    assert record["checkpoints"] == GRID[: GRID.index(last) + 1]
    assert (record["status"], record["ended"], record["examples_seen"]) == ("ended", True, last)
    assert (record["core_read_at"], record["n_forgotten"]) == (64, 0)
    assert record["schedule"]["plan_examples"] == plan


@pytest.mark.bridge
def test_a_word_unread_at_the_plans_length_keeps_the_run_training_until_it_is_read(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: hand computation on planted verdicts. The plan is 96 examples, checkpoint 2.
    `cat` and `dog` are right throughout. `sun` is wrong at checkpoints 0 to 4 and right
    from checkpoint 5, 160 examples, on. At the plan's length a core word has never been
    read right, so the run must train on, and it must end at the very checkpoint where that
    word is first read: six checkpoints, not three, and not all nine that are planted."""
    rows = [[1, 1, int(at >= 5), 0, 0] for at in range(9)]
    cfg = _in_ones(_planned(smoke_config, 96, 1024))
    record, got = _planted_run(cfg, tokenizer, monkeypatch, rows)

    assert record["checkpoints"] == GRID[:6]
    assert (record["status"], record["ended"]) == ("ended", True)
    assert record["core_read_at"] == record["examples_seen"] == 160
    assert record["examples_seen"] > record["schedule"]["plan_examples"] == 96
    assert got == rows[:6]


@pytest.mark.bridge
def test_a_word_never_read_caps_the_run_and_a_raised_cap_trains_it_again(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: hand computation on planted verdicts, and a planted marker that only a
    retraining removes.

    The plan is 96 examples and the cap 200. `sun` is never read right, so the run trains
    past its plan and stops at 208, the first checkpoint at or past the cap. It must be
    recorded as `capped` and not as ended, with no `core_read_at`: the word has no
    acquisition point.

    A capped run is owed training once the cap is raised. Under the same cap the call
    returns the record and scores nothing: the scoring pass planted for it holds no row.
    Under a cap of 300 the run trains again from the start. This time `sun` is planted
    right at checkpoint 8, 256 examples, so the run ends there. The cap is no part of the
    fingerprint, so the two records carry the same one."""
    from lexlearn import design, readout, train

    never = [[1, 1, 0, 0, 0]] * 9
    capped = _in_ones(_planned(smoke_config, 96, 200))
    first, got = _planted_run(capped, tokenizer, monkeypatch, never)
    assert first["checkpoints"] == GRID[:8]
    assert (first["status"], first["ended"], first["core_read_at"]) == ("capped", False, None)
    assert (first["examples_seen"], first["max_examples"]) == (208, 200)
    assert got == never[:8]

    spec = design.run_specs(capped)[0]
    table = _table(tokenizer, ["cat", "dog", "sun"], ["bed", "map"])
    marker = paths.run_dir(spec.run_id) / "marker"
    marker.write_text("planted")
    monkeypatch.setattr(readout, "score_words", _scripted([]))
    assert train.train_run(spec, capped, table, tokenizer) == paths.run_record(spec.run_id)
    assert marker.exists(), "a capped run was retrained without a higher cap"

    raised = _in_ones(_planned(smoke_config, 96, 300))
    late = [[1, 1, int(at >= 8), 0, 0] for at in range(9)]
    second, got = _planted_run(raised, tokenizer, monkeypatch, late)
    assert not marker.exists(), "raising the cap did not retrain the capped run"
    assert second["checkpoints"] == GRID
    assert (second["status"], second["ended"], second["core_read_at"]) == ("ended", True, 256)
    assert second["fingerprint"] == first["fingerprint"]
    assert got == late


@pytest.mark.bridge
def test_a_word_read_once_and_wrong_ever_after_counts_as_read(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: hand computation on planted verdicts. `sun` is right at checkpoint 1, 80
    examples, and wrong at every other checkpoint. There is no stability window: the word
    has been read, so it has an acquisition point, and the run must end at its plan's
    length, 128 examples, with `sun` wrong at that checkpoint. `core_read_at` is 80, and
    the word counts once among the forgotten. A rule that wanted the word right at the end
    would train on to the cap of 256 and record a capped run."""
    rows = [[1, 1, int(at == 1), 0, 0] for at in range(9)]
    cfg = _in_ones(_planned(smoke_config, 128, 256))
    record, got = _planted_run(cfg, tokenizer, monkeypatch, rows)

    assert record["checkpoints"] == GRID[:5]
    assert (record["status"], record["ended"]) == ("ended", True)
    assert (record["core_read_at"], record["n_forgotten"]) == (80, 1)
    assert got == rows[:5] and got[-1][2] == 0


@pytest.mark.bridge
@pytest.mark.parametrize(
    ("holdout", "accuracy"),
    [([0] * 9, 0.0), ([1, 0] * 4 + [1], 4 / 6)],
    ids=["wrong_throughout", "never_settles"],
)
def test_holdout_verdicts_do_not_keep_a_run_from_ending(
    holdout: list[int], accuracy: float, runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: hand computation on planted verdicts. Every core word is right from the first
    checkpoint and the plan is 96 examples, so the run must end at checkpoint 2 whatever the
    holdout words do. Two holdout histories are planted, both words alike at a checkpoint:
    wrong at every checkpoint, and right and wrong by turns, which never settles. Holdout
    accuracy is reported, 0 and 4 of 6, and gates nothing. A run held back by either
    history would train on to the cap of 256."""
    rows = [[1, 1, 1, verdict, verdict] for verdict in holdout]
    cfg = _in_ones(_planned(smoke_config, 96, 256))
    record, got = _planted_run(cfg, tokenizer, monkeypatch, rows)

    assert record["checkpoints"] == GRID[:3]
    assert (record["status"], record["ended"], record["core_read_at"]) == ("ended", True, 64)
    assert record["holdout_accuracy"] == accuracy
    assert got == rows[:3]


@pytest.mark.bridge
@pytest.mark.parametrize(("per_doubling", "right", "counted"), [(4, 3, 8), (2, 3, 4)])
def test_holdout_accuracy_is_the_mean_over_the_last_doubling(
    per_doubling: int, right: int, counted: int, runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: hand computation on planted verdicts. The run has six checkpoints and its
    two holdout words are right 2, 2, 0, 0, 1 and 2 times, in that order.

    The last doubling is the last `checkpoints.per_doubling` checkpoints. On the smoke grid
    of four to a doubling those are checkpoints 2 to 5: 3 verdicts right of 8. On a grid of
    two to a doubling they are checkpoints 4 and 5: 3 of 4. Every other reading gives
    another number: the last checkpoint alone 2 of 2, all six 7 of 12, and the two right
    checkpoints at the start must not count under either grid. The share is one division,
    so it is compared exactly."""
    holdout = [[1, 1], [1, 1], [0, 0], [0, 0], [1, 0], [1, 1]]
    rows = [[1, 1, 1, *pair] for pair in holdout]
    gridded = _overlay(smoke_config, {"checkpoints": {"per_doubling": per_doubling}})
    plan = _grid(gridded, 16, 6)[-1]
    cfg = _in_ones(_planned(gridded, plan, plan))
    record, got = _planted_run(cfg, tokenizer, monkeypatch, rows)

    assert (record["status"], record["n_checkpoints"], record["examples_seen"]) == (
        "ended",
        6,
        plan,
    )
    assert got == rows
    assert record["holdout_accuracy"] == right / counted
    assert record["holdout_accuracy"] not in (2 / 2, 7 / 12)


@pytest.mark.bridge
@pytest.mark.parametrize(("cap", "last"), [(200, 208), (208, 208), (209, 256)])
def test_a_run_that_never_learns_stops_at_the_cap(
    cap: int, last: int, runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: the grid, by hand, in `GRID`. With every planted verdict wrong the run must
    stop as `capped` at the first checkpoint at or past the cap. A cap of 200 or of exactly
    208 stops it at 208, and a cap of 209 lets it reach 256. No checkpoint under the cap may
    end the run."""
    cfg = _in_ones(_capped(smoke_config, cap))
    record, _ = _planted_run(cfg, tokenizer, monkeypatch, [[0] * 5] * 9)

    assert record["checkpoints"] == GRID[: GRID.index(last) + 1]
    assert (record["status"], record["ended"], record["core_read_at"]) == (
        "capped",
        False,
        None,
    )
    assert (record["holdout_accuracy"], record["n_forgotten"]) == (0.0, 0)


@pytest.mark.bridge
def test_ending_on_the_cap_itself_counts_as_ended(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: the order of the two stopping rules. The plan and the cap are both 80
    examples and every planted verdict is right, so at the second checkpoint the run has
    trained its plan, has read every core word and has reached the cap, all at once. It
    has ended, and is not capped."""
    cfg = _in_ones(_planned(smoke_config, 80, 80))
    record, _ = _planted_run(cfg, tokenizer, monkeypatch, [[1] * 5] * 2)

    assert record["checkpoints"] == [64, 80]
    assert (record["status"], record["core_read_at"], record["n_forgotten"]) == ("ended", 64, 0)


# --------------------------------------------------------------------------
# What reaches the optimizer
# --------------------------------------------------------------------------


def _spy_on_batches(monkeypatch) -> tuple[list[list[str]], list[np.ndarray], list[bool]]:
    """Record, on the real path, the words encoded, each update's indices and the model's mode.

    Returns three lists that fill as a stack trains: the word list of every `encode_words`
    call, the `(M, B)` index of every update as `lexlearn.stack.cut` is handed it
    (`_spy_on_stack_batches`), and at every update whether the module the stacked model runs
    its members through was in train mode when the update began. The mode is read by a
    wrapper around `Stacked.step`.
    """
    from lexlearn import bridge, stack

    encoded: list[list[str]] = []
    training: list[bool] = []
    encode, step = bridge.encode_words, stack.Stacked.step

    def spy_encode(tokenizer, words):
        encoded.append(list(words))
        return encode(tokenizer, words)

    def spy_step(self, index, lr):
        training.append(self._base.training)
        return step(self, index, lr)

    monkeypatch.setattr(bridge, "encode_words", spy_encode)
    monkeypatch.setattr(stack.Stacked, "step", spy_step)
    return encoded, _spy_on_stack_batches(monkeypatch), training


@pytest.mark.bridge
def test_every_step_trains_on_training_words_only_in_train_mode(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: counts on the real path, read by a spy on the batches as they are cut, for
    each member of a stack of two.

    A cap of 1024 examples is 64 updates of 16 words a member and exactly 32 passes over the
    32 core words. Uniform exposure must then show every member every word exactly once in
    every pass, in a fresh order each pass, in full batches. The two members must not be
    shown the words in one order: each has its own stream. The words encoded for training
    are the core alone, encoded once for both.

    The stacked model must be in train mode at every one of the 64 updates. 60 of them come
    after a scoring pass, and a model scored in place is left in eval mode, with dropout
    off for every update after it.

    Catches: a member scored through the module that trains and left in eval mode. On this
    torch that fault does not reach the count: the first update in eval mode raises, because
    the encoder's eval-mode fast path has no batching rule under `vmap`. The count is what
    stands guard where a later torch gives it one. Also catches every member's batches
    drawn from the first member's stream."""
    from lexlearn import design

    encoded, taken, training = _spy_on_batches(monkeypatch)
    cfg = _capped(smoke_config, 1024)
    record = _train(design.run_specs(cfg)[0], cfg, words, tokenizer)

    assert encoded == [CORE, CORE + HOLDOUT]
    assert len(taken) == 64 and all(index.shape == (2, 16) for index in taken)
    orders = []
    for place in (0, 1):
        passes = np.concatenate([index[place] for index in taken]).reshape(32, 32)
        assert (np.sort(passes, axis=1) == np.arange(32)).all(), "a pass missed or repeated a word"
        assert len({tuple(row) for row in passes.tolist()}) == 32, "two passes share an order"
        orders.append(passes.tolist())
    assert orders[0] != orders[1], "both members were shown the words in one order"
    assert record["n_checkpoints"] == 17
    assert training == [True] * 64


@pytest.mark.bridge
def test_copies_and_background_words_reach_the_batches(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: exact counts, read by a spy on the batches as they are cut, for each member
    of a stack of two.

    One core word, `cat`, is planted with 5 copies and every other training word has 1. The
    learner takes 5 background words, so it trains on 37 words and one pass is
    `36 + 5 = 41` examples. A cap of 1024 examples is 24 whole passes and 40 examples of a
    25th. In every whole pass `cat` must be shown exactly 5 times and every other word
    exactly once: nothing about how often a word is shown is drawn at random.

    The background words must be the first five of the list, trained and never scored."""
    from lexlearn import design, train

    learner = smoke_config.learners[0].model_dump(mode="json") | {
        "name": "tiny_reader",
        "background_words": 5,
    }
    cfg = _overlay(_capped(smoke_config, 1024), WITH_A_LIST | {"learners": [learner]})
    spec = design.run_specs(cfg)[0]
    table = _table(tokenizer, CORE, HOLDOUT, RANKED, copies={"cat": 5})
    encoded, taken, _ = _spy_on_batches(monkeypatch)
    record = _train(spec, cfg, table, tokenizer)

    taught = train.training_words(spec, table)
    assert encoded == [taught, CORE + HOLDOUT]
    assert record["n_training_words"] == len(taught) == 37
    assert record["pass_examples"] == 41
    assert taught[32:] == RANKED[:5]
    assert set(_trajectory(spec.run_id)["word"]) == set(CORE + HOLDOUT)

    assert all(index.shape == (2, 16) for index in taken)
    expected = np.ones(37, dtype=np.int64)
    expected[taught.index("cat")] = 5
    for place in (0, 1):
        shown = np.concatenate([index[place] for index in taken])
        assert shown.size == 1024 == 24 * 41 + 40
        passes = shown[: 24 * 41].reshape(24, 41)
        for one_pass in passes:
            assert (np.bincount(one_pass, minlength=37) == expected).all()
        assert len({tuple(row) for row in passes.tolist()}) == 24, "two passes share an order"


# --------------------------------------------------------------------------
# training_words and the batch stream, without training
# --------------------------------------------------------------------------


def _background_specs(smoke_config, name: str, background_words: int):
    """Every seed of one configuration that asks for `background_words` extra words."""
    from lexlearn import design

    learner = smoke_config.learners[0].model_dump(mode="json") | {
        "name": name,
        "background_words": background_words,
    }
    return design.run_specs(_overlay(smoke_config, WITH_A_LIST | {"learners": [learner]}))


@pytest.mark.bridge
def test_training_words_are_the_core_alone_without_background(smoke_config, words) -> None:
    """Oracle: the word lists of this module. No background asked for: the sorted core, and
    never a holdout or a background word, whatever order the table is in."""
    from lexlearn import design, train

    spec = design.run_specs(smoke_config)[0]
    assert spec.learner.background_words == 0
    assert train.training_words(spec, words) == CORE
    assert train.training_words(spec, words.sample(frac=1.0, random_state=3)) == CORE


@pytest.mark.bridge
def test_background_words_are_the_top_of_the_list_for_every_learner(smoke_config, words) -> None:
    """Oracle: the list of this module, written out in rank order as `RANKED`.

    A learner that asks for 5 trains on the sorted core and then the five words of rank 1
    to 5, in rank order. The table writes its background rows by spelling, and the first
    five by spelling are other words, so a reader of row order or of spelling fails. Every
    seed of the configuration gets the same list, the row order of the table changes
    nothing, and no holdout word is in it.

    Then the two properties the list exists for. A configuration that differs in its name
    alone trains on the same words. And the sets are nested: asking for 3, 5 and 12 gives
    lists that each begin with the one before."""
    from lexlearn import train

    assert RANKED[:5] != BACKGROUND[:5] and set(RANKED[:5]) != set(BACKGROUND[:5])
    specs = _background_specs(smoke_config, "with_background", 5)
    assert len(specs) == 4
    lists = [train.training_words(spec, words) for spec in specs]
    assert all(one == lists[0] for one in lists)
    assert lists[0] == CORE + RANKED[:5]
    assert not set(lists[0]) & set(HOLDOUT)
    assert train.training_words(specs[0], words.sample(frac=1.0, random_state=3)) == lists[0]

    other = _background_specs(smoke_config, "another_configuration", 5)[0]
    assert train.training_words(other, words) == lists[0]

    sized = {
        n: train.training_words(_background_specs(smoke_config, f"wants_{n}", n)[0], words)
        for n in (0, 3, 5, 12)
    }
    assert [len(sized[n]) for n in (0, 3, 5, 12)] == [32, 35, 37, 44]
    assert sized[0] == CORE and sized[12] == CORE + RANKED
    assert sized[3] == sized[5][:35] and sized[5] == sized[12][:37]


@pytest.mark.bridge
def test_a_list_that_is_too_short_or_badly_ranked_is_refused(smoke_config, words) -> None:
    """Oracle: the boundary, then three planted faults in the ranks.

    The list holds 12 words. Asking for all 12 returns all 12, and asking for 13 raises. A
    table with no core words raises too.

    The ranks must be 1 to 12, each once, or "the first N" names no set of words. Planted:
    a rank repeated, a rank past the end, and a rank missing. Each is refused. The control
    is the same learner on the untouched table, which is served. A learner that asks for no
    background words never reads the ranks, so the same faulty tables serve it."""
    import pandas as pd

    from lexlearn import train

    everything = train.training_words(_background_specs(smoke_config, "wants_12", 12)[0], words)
    assert everything == CORE + RANKED
    with pytest.raises(LexlearnError, match="13 background words .* lists 12"):
        train.training_words(_background_specs(smoke_config, "wants_13", 13)[0], words)
    with pytest.raises(LexlearnError, match="no core rows"):
        train.training_words(
            _background_specs(smoke_config, "wants_1", 1)[0], words[words["role"] != "core"]
        )

    wants_two = _background_specs(smoke_config, "wants_2", 2)[0]
    wants_none = _background_specs(smoke_config, "wants_0", 0)[0]
    assert train.training_words(wants_two, words) == CORE + RANKED[:2]
    faults = {
        "a rank repeated": _with_value(words, RANKED[1], "background_rank", 1),
        "a rank past the end": _with_value(words, RANKED[11], "background_rank", 13),
        "a rank missing": _with_value(words, RANKED[4], "background_rank", pd.NA),
    }
    for what, table in faults.items():
        with pytest.raises(LexlearnError, match="do not carry the ranks 1 to 12"):
            train.training_words(wants_two, table)
        assert train.training_words(wants_none, table) == CORE, what


@pytest.mark.parametrize(("n_words", "batch_size"), [(10, 4), (3, 8), (32, 16), (7, 7)])
def test_batches_are_full_and_visit_every_word_once_per_pass_when_each_has_one_copy(
    n_words: int, batch_size: int
) -> None:
    """Oracle: an invariant. Laid end to end, the batches are a run of passes, each a
    permutation of all the words. Every batch is full even when a pass does not divide into
    batches (10 by 4), or is shorter than one batch (3 by 8)."""
    from lexlearn.train import _batches

    passes = 6 * batch_size
    stream = _batches(np.ones(n_words, dtype=np.int64), batch_size, np.random.default_rng(5))
    batches = list(itertools.islice(stream, passes * n_words // batch_size))
    assert all(batch.shape == (batch_size,) for batch in batches)
    laid = np.concatenate(batches).reshape(passes, n_words)
    assert (np.sort(laid, axis=1) == np.arange(n_words)).all()
    assert len({tuple(row) for row in laid.tolist()}) > 1, "every pass has the same order"


@pytest.mark.parametrize("batch_size", [4, 7, 16])
def test_a_pass_shows_each_word_exactly_as_often_as_it_has_copies(batch_size: int) -> None:
    """Oracle: an invariant, exact. Four words with 1, 2, 3 and 8 copies make a pass of 14
    examples. Laid end to end and cut into passes, every pass must hold word 0 once, word 1
    twice, word 2 three times and word 3 eight times, whatever the batch size, and a batch
    of 4 or 7 does not divide a pass of 14 evenly into the same words each time. A stream
    that drew words by chance would match these counts in almost no pass."""
    from lexlearn.train import _batches

    copies = np.array([1, 2, 3, 8], dtype=np.int64)
    n_passes = 4 * batch_size
    stream = _batches(copies, batch_size, np.random.default_rng(3))
    batches = list(itertools.islice(stream, n_passes * 14 // batch_size))
    assert all(batch.shape == (batch_size,) for batch in batches)
    laid = np.concatenate(batches).reshape(n_passes, 14)
    for one_pass in laid:
        assert np.bincount(one_pass, minlength=4).tolist() == [1, 2, 3, 8]
    assert len({tuple(row) for row in laid.tolist()}) > 1, "every pass has the same order"


def test_the_batch_stream_follows_its_seed() -> None:
    """Oracle: a planted difference. The same seed gives the same batches and another seed
    gives other batches."""
    from lexlearn.train import _batches

    def head(seed: int) -> list[list[int]]:
        stream = _batches(np.ones(32, dtype=np.int64), 16, np.random.default_rng(seed))
        return [batch.tolist() for batch in itertools.islice(stream, 10)]

    assert head(11) == head(11)
    assert head(11) != head(12)


@pytest.mark.bridge
def test_training_copies_come_from_the_table_in_training_order(tokenizer) -> None:
    """Oracle: hand values and constructed failures. `cat` is given 5 copies and `dog` 2 in
    a table whose rows are in another order than the training words, so a reader that took
    the column as it lies would hand the counts to the wrong words. A word the table does
    not hold is refused by name, and so is a count of 0, which would drop a word from every
    pass without a sound."""
    from lexlearn import train

    table = _table(tokenizer, CORE, HOLDOUT, RANKED, copies={"cat": 5, "dog": 2})
    training = ["dog", "cat", RANKED[0]]
    assert train.training_copies(table, training).tolist() == [2, 5, 1]
    assert train.training_copies(table.sample(frac=1.0, random_state=1), training).tolist() == [
        2,
        5,
        1,
    ]
    with pytest.raises(LexlearnError, match="zebra"):
        train.training_copies(table, ["cat", "zebra"])
    with pytest.raises(LexlearnError, match="fewer than 1 copy"):
        train.training_copies(_with_value(table, "dog", "copies", 0), training)


# --------------------------------------------------------------------------
# The learning rate, without training
# --------------------------------------------------------------------------

#: A schedule whose numbers are easy by hand. Four warm-up updates of 16 words end at 64
#: examples, and the floor is reached at 192 examples seen, so the decline is 128 long.
BY_HAND = {
    "batch_size": 16,
    "warmup_updates": 4,
    "peak_rate": 0.008,
    "floor_rate": 0.002,
    "decline_examples": 192,
}

#: Allowance on a rate worked out two ways in float64, as a share of the rate. A double
#: carries 2.2e-16, so 1e-12 covers the rounding of a few operations and nothing else.
RATE_REL = 1e-12

#: Schedules to set against the tuning study's function, each as batch size, warm-up
#: updates, peak, floor and decline: `configs/base.yaml`'s own, three with a warm-up at
#: batches of 32, 128 and 512, and one whose numbers divide nothing evenly.
TUNED = {
    "base": (32, 0, 0.0005, 0.0001, 2**23),
    "warm_32": (32, 64, 0.001, 0.0001, 2**21),
    "warm_128": (128, 256, 0.002, 0.0001, 2**22),
    "warm_512": (512, 64, 0.004, 0.0001, 2**23),
    "odd": (7, 3, 0.003, 0.0007, 1000),
}


def _schedule(**keys):
    """A validated `ScheduleConfig` of these keys."""
    from lexlearn.config import ScheduleConfig

    return ScheduleConfig(**keys)


def _tuning_rate(
    peak_lr: float,
    warmup_examples: int,
    batch_size: int,
    decay_examples: int,
    floor_lr: float,
    examples: int,
) -> float:
    """The tuning study's learning rate under a cosine decline to a floor, from its definition.

    The study counted its warm-up in examples and let the rate reach `floor_lr` when
    `decay_examples` examples had been seen. Written out here in the study's own arithmetic.
    It shares no code with `lexlearn.train.rate`.
    """
    if warmup_examples > 0 and examples < warmup_examples:
        return peak_lr * min(1.0, (examples + batch_size) / warmup_examples)
    progress = min(1.0, (examples - warmup_examples) / max(decay_examples - warmup_examples, 1))
    return floor_lr + (peak_lr - floor_lr) * 0.5 * (1.0 + math.cos(math.pi * progress))


def test_the_rate_by_hand_through_warm_up_decline_and_floor() -> None:
    """Oracle: hand computation on `BY_HAND`, at every kind of moment.

    Warm-up: the first update is at a quarter of the peak and each of the four adds as much,
    so the fourth, taken after 48 examples, is at the peak. Decline: 128 examples long, from
    64 to 192. It starts at the peak. At 96 it is a quarter of the way along half a cosine,
    where the rate is `floor + (peak - floor) * (2 + sqrt(2)) / 4`. At 128 it is half way,
    at the mean of peak and floor. Floor: reached at 192 examples and kept.

    The quarter point tells half a cosine from a straight line, which gives the same mean
    half way and `floor + 0.75 * (peak - floor)` at the quarter. The half-way point and the
    floor tell where the decline ends: one counted from the end of the warm-up, so 192
    examples long and ending at 256, would be a third of the way along at 128 and two
    thirds at 192.

    The peak at the last warm-up update and the floor are exact: nothing is added to them."""
    from lexlearn.train import rate

    schedule = _schedule(**BY_HAND)
    peak, floor = 0.008, 0.002
    by_hand = {
        0: peak / 4,
        16: peak / 2,
        32: 3 * peak / 4,
        48: peak,
        64: peak,
        96: floor + (peak - floor) * (2 + math.sqrt(2)) / 4,
        128: (peak + floor) / 2,
        160: floor + (peak - floor) * (2 - math.sqrt(2)) / 4,
        192: floor,
        208: floor,
        2**24: floor,
    }
    rates = {examples: rate(schedule, examples) for examples in by_hand}
    assert rates == pytest.approx(by_hand, rel=RATE_REL)
    assert rate(schedule, 48) == peak
    assert rate(schedule, 192) == floor and rate(schedule, 2**24) == floor
    straight_line = floor + 0.75 * (peak - floor)
    assert abs(rate(schedule, 96) - straight_line) > 0.1 * (peak - floor)


@pytest.mark.parametrize("name", sorted(TUNED))
def test_the_rate_is_the_tuning_studys_at_every_update(name: str) -> None:
    """Oracle: a reference implementation, the tuning study's schedule function as written
    out in `_tuning_rate`. The study's warm-up in examples is `warmup_updates * batch_size`
    here, and its decay length is `decline_examples`. That is all the mapping there is, so a
    tuned number goes into the config as it stands.

    Compared exactly, with no tolerance: the two do the same float arithmetic, so not one
    update may differ, and a count is asserted, not a distance. Every update is compared up
    to 256 past the floor, which for `base.yaml`'s schedule is 262,400 of them. Then every
    count of examples within 40 of the two seams, whole batches or not, where an off-by-one
    would show."""
    from lexlearn.train import rate

    batch_size, warmup_updates, peak, floor, decline = TUNED[name]
    schedule = _schedule(
        batch_size=batch_size,
        warmup_updates=warmup_updates,
        peak_rate=peak,
        floor_rate=floor,
        decline_examples=decline,
    )
    warm = warmup_updates * batch_size
    updates = range(0, decline + 256 * batch_size, batch_size)
    seams = [*range(max(warm - 40, 0), warm + 40), *range(decline - 40, decline + 40)]
    differing = sum(
        rate(schedule, examples) != _tuning_rate(peak, warm, batch_size, decline, floor, examples)
        for examples in [*updates, *seams]
    )
    assert differing == 0
    assert len(updates) == -(-decline // batch_size) + 256
    if name == "base":
        assert schedule == _schedule() and len(updates) == 262_400


def test_a_constant_schedule_returns_the_peak_itself() -> None:
    """Oracle: identity, bit for bit. With the floor at the peak and no warm-up the rate is
    `peak_rate` at every count of examples: the same double, compared through its hex form
    and never within a tolerance. A constant schedule must hand the optimizer the float a
    constant-rate loop would, or a run under it is another run in its last bits.

    0.003 is the smoke config's rate and has no exact double, so arithmetic can move it. The
    control at the end shows the comparison can tell: the same decline written as a weighted
    mean, `peak * w + floor * (1 - w)`, does not give 0.003 back at every point of it. The
    peak is exact past a warm-up too, where the rate first has to climb to it."""
    from lexlearn.train import rate

    peak = 0.003
    grid = [*range(0, 4096, 16), *range(5, 4096, 97), 131072, 131073, 2**24, 2**40]
    constant = _schedule(peak_rate=peak, floor_rate=peak, warmup_updates=0, decline_examples=4096)
    assert {rate(constant, examples).hex() for examples in grid} == {peak.hex()}
    warmed = _schedule(
        batch_size=16, peak_rate=peak, floor_rate=peak, warmup_updates=8, decline_examples=4096
    )
    assert {rate(warmed, examples).hex() for examples in grid if examples >= 128} == {peak.hex()}
    assert rate(warmed, 0) == pytest.approx(peak / 8, rel=RATE_REL)

    weights = [0.5 * (1.0 + math.cos(math.pi * step / 1000)) for step in range(1001)]
    weighted_mean = {(peak * weight + peak * (1.0 - weight)).hex() for weight in weights}
    assert weighted_mean != {peak.hex()}, "this peak cannot tell exact from nearly exact"


def test_the_rate_climbs_then_falls_and_stays_between_floor_and_peak() -> None:
    """Oracle: invariants of the shape, at every update of every `TUNED` schedule that has a
    warm-up, over twice the length of its decline. Through the warm-up each update's rate
    is above the one before, and the last is the peak. From there no rate is above the one
    before, and the last is the floor. No rate is above the peak, and none from the peak on
    is under the floor.

    The peak and the floor are met exactly. The two orderings are allowed `RATE_REL`: the
    first rate of the decline is `floor + (peak - floor)` in floats, which can land one
    rounding step off the peak."""
    from lexlearn.train import rate

    slack = 1.0 + RATE_REL
    for name in ("warm_32", "warm_128", "warm_512", "odd"):
        batch_size, warmup_updates, peak, floor, decline = TUNED[name]
        schedule = _schedule(
            batch_size=batch_size,
            warmup_updates=warmup_updates,
            peak_rate=peak,
            floor_rate=floor,
            decline_examples=decline,
        )
        rates = [rate(schedule, examples) for examples in range(0, 2 * decline, batch_size)]
        climb, fall = rates[:warmup_updates], rates[warmup_updates - 1 :]
        assert all(later > earlier for earlier, later in itertools.pairwise(climb)), name
        assert all(later <= earlier * slack for earlier, later in itertools.pairwise(fall)), name
        assert climb[-1] == peak and fall[-1] == floor, name
        assert max(rates) <= peak * slack and min(fall) >= floor, name


def test_the_rate_refuses_a_negative_count() -> None:
    """Oracle: the raise. No update is taken before training starts, and with no warm-up a
    negative count would otherwise be read as a point on a warm-up of no length."""
    from lexlearn.train import rate

    assert rate(_schedule(), 0) == pytest.approx(0.0005, rel=RATE_REL)
    with pytest.raises(ValueError, match="cannot be negative, got -1"):
        rate(_schedule(), -1)


# --------------------------------------------------------------------------
# The fingerprint: which settings make a finished run another run
# --------------------------------------------------------------------------

#: Every learner option, each with a value other than `tiny_a`'s.
LEARNER_CHANGES = {
    "d_model": 64,
    "nhead": 4,
    "encoder_layers": 2,
    "decoder_layers": 2,
    "mixing_layers": 2,
    "d_embedding": 4,
    "background_words": 6,
}

#: Every key of the learning schedule, each with a value other than the smoke config's that
#: loads beside the others: a decline no longer than the smoke plan, a plan no longer than
#: the smoke cap.
SCHEDULE_CHANGES = {
    "batch_size": 32,
    "warmup_updates": 4,
    "peak_rate": 0.004,
    "floor_rate": 0.001,
    "decline_examples": 4096,
    "plan_examples": 32768,
    "weight_decay": 0.1,
}

#: One change per config key that decides a run's numbers and is no key of the schedule:
#: the grid and the rule.
DECIDING_CHANGES = {
    "first_examples": {"checkpoints": {"first_examples": 128}},
    "per_doubling": {"checkpoints": {"per_doubling": 8}},
    "readout_rule": {"readout": {"rule": "euclidean"}},
}

#: Changes that leave every number of a run as it was. Neither `design.seeds` nor
#: `design.stacks` is among them: they place a run in its stack.
HARMLESS_CHANGES = {
    "device": {"device": "auto"},
    "tag": {"run": {"tag": "another label"}},
    "n_splits": {"analysis": {"n_splits": 77}},
    "analysis_seed": {"analysis": {"seed": 9}},
    "keep_weights": {"checkpoints": {"keep_weights": "none"}},
    "max_examples": {"extension": {"max_examples": 4 * 65536}},
    "readout_batch_size": {"readout": {"batch_size": 77}},
    "words_seed": {"words": {"seed": 5}},
}


def _fingerprint_inputs(smoke_config, words) -> dict:
    """The seven arguments of `run_fingerprint`, for seed 1 of a learner with 5 background words.

    The word lists are written out from this module's own, and the stack is the design's own
    for that run, a stack of two. So a test can change one argument and leave the other six
    exactly as they were.
    """
    from lexlearn import design, train

    learner = smoke_config.learners[0].model_dump(mode="json") | {
        "name": "tiny_printed",
        "background_words": 5,
    }
    cfg = _overlay(smoke_config, WITH_A_LIST | {"learners": [learner]})
    spec = design.run_specs(cfg)[0]
    training = train.training_words(spec, words)
    assert training == CORE + RANKED[:5]
    return {
        "spec": spec,
        "cfg": cfg,
        "words": words,
        "training": training,
        "core": list(CORE),
        "holdout": list(HOLDOUT),
        "trained_in": design.stack_of(spec, cfg),
    }


def _as_member(inputs: dict, changed) -> dict:
    """`inputs` for the run `changed`, which takes the place of `inputs["spec"]` in its stack.

    A run's fingerprint is taken as a member of a stack, so a run changed alone would be no
    member of the stack it is hashed in. Here the stack holds the changed run where the
    other stood: the same run ids in the same order, the same place and the same dropout
    seed. Whatever moves the fingerprint is then the change to the run itself.
    """
    stack, spec = inputs["trained_in"], inputs["spec"]
    assert changed.run_id == spec.run_id
    members = tuple(changed if member == spec else member for member in stack.members)
    return inputs | {"spec": changed, "trained_in": dataclasses.replace(stack, members=members)}


def _with_value(words, word: str, column: str, value):
    """A copy of the `words` table with one cell changed. The new value must be a new one."""
    import pandas as pd

    changed = words.copy()
    row = changed["word"] == word
    before = changed.loc[row, column].iloc[0]
    assert row.sum() == 1 and (pd.isna(value) != pd.isna(before) or before != value)
    changed.loc[row, column] = value
    return changed


@pytest.mark.bridge
@pytest.mark.parametrize("option", sorted(LEARNER_CHANGES))
def test_every_learner_option_moves_the_fingerprint(option: str, smoke_config, words) -> None:
    """Oracle: a planted change. One option of the learner changes and nothing else: the
    seeds, the config and the three word lists stay. A fingerprint that left the option out
    would reuse a run trained by another learner. The case list is checked against the
    learner's own options, so an option added later cannot go without a case."""
    from lexlearn import train
    from lexlearn.config import LearnerConfig

    inputs = _fingerprint_inputs(smoke_config, words)
    spec = inputs["spec"]
    assert set(LEARNER_CHANGES) == set(spec.learner.options())
    changed = LearnerConfig.model_validate(
        spec.learner.model_dump(mode="json") | {option: LEARNER_CHANGES[option]}
    )
    assert getattr(changed, option) != getattr(spec.learner, option)
    other = _as_member(inputs, dataclasses.replace(spec, learner=changed))
    assert train.run_fingerprint(**other) != train.run_fingerprint(**inputs)


@pytest.mark.bridge
@pytest.mark.parametrize("key", sorted(SCHEDULE_CHANGES))
def test_every_schedule_key_moves_the_fingerprint(key: str, smoke_config, words) -> None:
    """Oracle: a planted change. One key of the learning schedule changes and nothing else:
    the learner, the seeds, the grid and the three word lists stay. A fingerprint that left
    the key out would reuse a run trained at another pace, and `acquire` and `pilot` would
    read it as a run of this config. The case list is checked against the schedule's own
    keys, so a key added later cannot go without a case.

    Every key counts, `decline_examples` included, though under the smoke config's constant
    rate no update depends on it: the fingerprint is of the settings a run was given.
    `plan_examples` is one of the keys, so a run trained to another length is another run."""
    from lexlearn import train
    from lexlearn.config import ScheduleConfig

    inputs = _fingerprint_inputs(smoke_config, words)
    assert set(SCHEDULE_CHANGES) == set(ScheduleConfig.model_fields)
    cfg = _overlay(inputs["cfg"], {"schedule": {key: SCHEDULE_CHANGES[key]}})
    assert getattr(cfg.schedule, key) != getattr(inputs["cfg"].schedule, key)
    assert cfg.learners == inputs["cfg"].learners
    assert train.run_fingerprint(**(inputs | {"cfg": cfg})) != train.run_fingerprint(**inputs)


@pytest.mark.bridge
@pytest.mark.parametrize("which", ["init_seed", "order_seed"])
def test_each_seed_moves_the_fingerprint(which: str, smoke_config, words) -> None:
    """Oracle: a planted change. One of the run's two seeds moves by 1 and nothing else
    changes. The starting weights and the order of training both decide a run."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    spec = inputs["spec"]
    other = _as_member(inputs, dataclasses.replace(spec, **{which: getattr(spec, which) + 1}))
    assert train.run_fingerprint(**other) != train.run_fingerprint(**inputs)


@pytest.mark.bridge
@pytest.mark.parametrize("key", sorted(DECIDING_CHANGES))
def test_the_grid_and_the_rule_move_the_fingerprint(key: str, smoke_config, words) -> None:
    """Oracle: a planted change. One config key changes: where checkpoints fall, or how a
    position is read. Each decides the verdicts or the checkpoint a run stops at, so each
    must make a finished run another run. The third thing that decides where a run stops,
    the plan's length, is a key of the schedule and has its own test below."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    cfg = _overlay(inputs["cfg"], DECIDING_CHANGES[key])
    assert cfg != inputs["cfg"]
    assert train.run_fingerprint(**(inputs | {"cfg": cfg})) != train.run_fingerprint(**inputs)


@pytest.mark.bridge
@pytest.mark.parametrize("which", ["training", "core", "holdout"])
def test_each_word_list_moves_the_fingerprint(which: str, smoke_config, words) -> None:
    """Oracle: planted changes. One list loses its last word, then has it swapped for
    another, and the other two lists stay. Every word of this table has one copy, so the
    training words can only enter under their own key and not through their copies. The
    training list is swapped for a word the table holds, the sixth background word, because
    a training word is looked up there; the scored lists take a word of no list."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    reference = train.run_fingerprint(**inputs)
    shorter = inputs[which][:-1]
    stranger = RANKED[5] if which == "training" else "zebra"
    assert stranger not in inputs[which]
    assert train.run_fingerprint(**(inputs | {which: shorter})) != reference
    assert train.run_fingerprint(**(inputs | {which: [*shorter, stranger]})) != reference


@pytest.mark.bridge
def test_copies_move_the_fingerprint_only_of_a_run_that_trains_the_word(
    smoke_config, words
) -> None:
    """Oracle: planted changes of one cell of the table, each with its contrast.

    A training word's `copies` sets how often a pass shows it, so changing it must move the
    fingerprint, for a core word and for a background word the learner takes. A holdout
    word and a background word past the learner's five are never trained on, so theirs must
    not. `log_freq` and `opc` are never read by training, and the row order of the table
    means nothing."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    taken, untaken = RANKED[4], RANKED[5]
    assert taken == inputs["training"][-1] and untaken not in inputs["training"]

    def moved(table) -> bool:
        return train.run_fingerprint(**(inputs | {"words": table})) != train.run_fingerprint(
            **inputs
        )

    assert moved(_with_value(words, CORE[0], "copies", 3))
    assert moved(_with_value(words, taken, "copies", 3))
    assert not moved(_with_value(words, HOLDOUT[0], "copies", 3))
    assert not moved(_with_value(words, untaken, "copies", 3))
    assert not moved(_with_value(words, CORE[0], "log_freq", 2.5))
    assert not moved(_with_value(words, CORE[0], "opc", 9.0))
    assert not moved(words.sample(frac=1.0, random_state=3))


@pytest.mark.bridge
def test_the_bridge_commit_moves_the_fingerprint(smoke_config, words, monkeypatch) -> None:
    """Oracle: a planted commit. The lockfile is made to resolve BRIDGE to forty zeros,
    which is no commit. A run trained under another BRIDGE is another learner."""
    from lexlearn import provenance, train

    inputs = _fingerprint_inputs(smoke_config, words)
    reference = train.run_fingerprint(**inputs)
    assert provenance.bridge_commit() != "0" * 40
    monkeypatch.setattr(provenance, "bridge_commit", lambda *arguments: "0" * 40)
    assert train.run_fingerprint(**inputs) != reference


@pytest.mark.bridge
@pytest.mark.parametrize("key", sorted(HARMLESS_CHANGES))
def test_a_setting_that_decides_no_number_leaves_the_fingerprint(
    key: str, smoke_config, words
) -> None:
    """Oracle: a planted change that must not show. The config really differs, and the
    fingerprint must not. This is what lets learners and analysis settings change without
    retraining an array, and what lets a higher cap reach only the runs that were capped.
    The tests above are the contrast: the same comparison does move when a deciding setting
    changes."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    cfg = _overlay(inputs["cfg"], HARMLESS_CHANGES[key])
    assert cfg != inputs["cfg"]
    assert train.run_fingerprint(**(inputs | {"cfg": cfg})) == train.run_fingerprint(**inputs)


@pytest.mark.bridge
def test_the_plans_length_moves_the_fingerprint_and_the_cap_does_not(smoke_config, words) -> None:
    """Oracle: two planted changes, each of one key, shown by the configs' own dumps.

    The plan's length decides the checkpoint a run ends at, so a run trained to another
    length is another run: doubling `schedule.plan_examples` must move the fingerprint. The
    cap decides nothing for a run that ended, and a run that did not is trained again by the
    cap rule itself (`train._finished`): doubling `extension.max_examples` must leave the
    fingerprint where it was, or raising the cap for one capped run would orphan every
    finished run of the array."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    cfg = inputs["cfg"]
    reference = train.run_fingerprint(**inputs)
    assert (cfg.schedule.plan_examples, cfg.extension.max_examples) == (16384, 65536)

    longer = _overlay(cfg, {"schedule": {"plan_examples": 32768}})
    higher = _overlay(cfg, {"extension": {"max_examples": 131072}})
    before = cfg.model_dump(mode="json")
    assert longer.model_dump(mode="json") == before | {
        "schedule": before["schedule"] | {"plan_examples": 32768}
    }
    assert higher.model_dump(mode="json") == before | {"extension": {"max_examples": 131072}}

    assert train.run_fingerprint(**(inputs | {"cfg": longer})) != reference
    assert train.run_fingerprint(**(inputs | {"cfg": higher})) == reference


@pytest.mark.bridge
def test_another_learner_in_the_array_leaves_the_fingerprint(smoke_config, words) -> None:
    """Oracle: a planted change that must not show. A second, wider learner joins the config.
    The first learner's spec is the same spec, seeds included, and its fingerprint must be
    the same too: growing the array retrains nothing."""
    from lexlearn import design, train

    inputs = _fingerprint_inputs(smoke_config, words)
    learners = [learner.model_dump(mode="json") for learner in inputs["cfg"].learners]
    added = learners[0] | {"name": "added", "d_model": 64}
    grown = _overlay(inputs["cfg"], {"learners": [*learners, added]})
    assert design.run_specs(grown)[0] == inputs["spec"] and len(grown.learners) == 2
    assert design.stack_of(inputs["spec"], grown) == inputs["trained_in"]
    assert train.run_fingerprint(**(inputs | {"cfg": grown})) == train.run_fingerprint(**inputs)
    assert train.expected_fingerprint(inputs["spec"], grown, words) == train.run_fingerprint(
        **inputs
    )


@pytest.mark.bridge
@pytest.mark.parametrize("part", ["members", "position", "dropout_seed"])
def test_each_part_of_the_stack_moves_the_fingerprint(part: str, smoke_config, words) -> None:
    """Oracle: planted changes of one thing, with the other two shown unchanged.

    A run's fingerprint holds three things about the stack it trains in, because each
    selects the dropout masks the run is dealt: who the members are, in order; the run's
    own place among them; and the stack's dropout seed. Each is changed alone.

    * The members: the mate gives way to a run of another id, and then a third member
      joins. The run keeps its place and the stack its seed.
    * The place: the two members trade run ids and places. The run ids in stack order are
      then the very list they were, and so is the dropout seed. The fingerprint holds no
      run id of its own, so the run, with its learner and its two seeds, is the same run
      at place 2.
    * The dropout seed: one more.

    The controls must not move it: the same stack built again, and the mate on other seeds
    under its own id. No number of a run depends on a mate's seeds.

    Catches: each of the three entries left out of the hash, in turn."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    spec, stack = inputs["spec"], inputs["trained_in"]
    reference = train.run_fingerprint(**inputs)
    mate = stack.members[1]
    assert stack.members == (spec, mate)

    def hashed(run, trained_in) -> str:
        return train.run_fingerprint(**(inputs | {"spec": run, "trained_in": trained_in}))

    assert hashed(spec, dataclasses.replace(stack)) == reference
    reseeded = dataclasses.replace(
        mate, init_seed=mate.init_seed + 1, order_seed=mate.order_seed + 1
    )
    assert hashed(spec, dataclasses.replace(stack, members=(spec, reseeded))) == reference

    if part == "members":
        renamed = dataclasses.replace(mate, run_id="tiny_printed-s0099")
        third = dataclasses.replace(mate, run_id="tiny_printed-s0003")
        changed = [
            (spec, dataclasses.replace(stack, members=(spec, renamed))),
            (spec, dataclasses.replace(stack, members=(spec, mate, third))),
        ]
    elif part == "position":
        moved = dataclasses.replace(spec, run_id=mate.run_id)
        stand_in = dataclasses.replace(mate, run_id=spec.run_id)
        traded = dataclasses.replace(stack, members=(stand_in, moved))
        assert [run.run_id for run in traded.members] == [run.run_id for run in stack.members]
        assert traded.members.index(moved) == 1 and traded.dropout_seed == stack.dropout_seed
        changed = [(moved, traded)]
    else:
        changed = [(spec, dataclasses.replace(stack, dropout_seed=stack.dropout_seed + 1))]
    for run, trained_in in changed:
        assert hashed(run, trained_in) != reference


@pytest.mark.bridge
def test_the_device_the_thread_count_and_the_cap_leave_the_fingerprint(
    smoke_config, words, monkeypatch
) -> None:
    """Oracle: planted changes that must not show, beside one that must.

    A fingerprint is of what a run was asked to be, and three things that do select its
    noise draw or its length are left out on purpose: the device, the CPU thread count, and
    the cap on training past the plan. The config's device goes from the CPU to `auto`,
    torch is made to report 7 threads, and the cap is doubled, one at a time and then all
    together. The fingerprint must stay. `run.json` records the device and the thread count
    beside it, and the cap rule trains a capped run again (`train._finished`).

    The contrast is the stack's dropout seed, one more: the same comparison then moves.
    And a run that is no member of the stack it is hashed in has no fingerprint there:
    `ValueError`, naming the run and the stack."""
    import torch

    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    cfg, stack = inputs["cfg"], inputs["trained_in"]
    reference = train.run_fingerprint(**inputs)
    on_auto = _overlay(cfg, {"device": "auto"})
    higher = _overlay(cfg, {"extension": {"max_examples": 2 * cfg.extension.max_examples}})
    both = _overlay(on_auto, {"extension": {"max_examples": 2 * cfg.extension.max_examples}})
    assert (cfg.device, on_auto.device) == ("cpu", "auto")
    assert train.run_fingerprint(**(inputs | {"cfg": on_auto})) == reference
    assert train.run_fingerprint(**(inputs | {"cfg": higher})) == reference

    assert torch.get_num_threads() != 7
    with monkeypatch.context() as patch:
        patch.setattr(torch, "get_num_threads", lambda: 7)
        assert train.run_fingerprint(**inputs) == reference
        assert train.run_fingerprint(**(inputs | {"cfg": both})) == reference

    reseeded = dataclasses.replace(stack, dropout_seed=stack.dropout_seed + 1)
    assert train.run_fingerprint(**(inputs | {"trained_in": reseeded})) != reference
    stranger = dataclasses.replace(inputs["spec"], init_seed=inputs["spec"].init_seed + 1)
    with pytest.raises(ValueError, match=f"run {stranger.run_id} is no member of stack"):
        train.run_fingerprint(**(inputs | {"spec": stranger}))


@pytest.mark.bridge
def test_the_seeds_and_the_stacks_of_the_design_make_every_run_another_run(
    smoke_config, words
) -> None:
    """Oracle: planted changes of one config key, on every run of the smoke design, and by
    hand which stacks each change leaves whole.

    The smoke design is four seeds of two learners in two stacks: eight runs in four stacks
    of two. Under each of three changes every one of the eight must carry another
    fingerprint, though its own two seeds are what they were:

    * six seeds, so stacks of three: seeds 1 and 2 gain a mate, seed 3 moves from the head
      of the second stack to the tail of the first, and seed 4 heads a stack of two new
      mates;
    * one stack, so a stack of four: every run has other mates;
    * four stacks, so stacks of one: every run loses its mate.

    The contrast, which is also the limit of the claim: eight seeds in four stacks leave
    stacks 1 and 2 of each learner holding the runs they held, at the same places, on the
    same dropout seeds. The eight runs keep their fingerprints, so adding whole stacks
    retrains nothing. A fingerprint is of the stack a run trains in, not of the two numbers.

    Catches: the promise that the number of seeds is a setting training never reads, under
    which more seeds would leave a finished run standing for a run in another stack."""
    from lexlearn import design, train

    cfg = smoke_config
    assert (cfg.design.seeds, cfg.design.stacks) == (4, 2)
    runs = design.run_specs(cfg)
    assert len(runs) == 8
    reference = {spec.run_id: train.expected_fingerprint(spec, cfg, words) for spec in runs}
    assert len(set(reference.values())) == 8

    def under(change: dict) -> dict:
        other = _overlay(cfg, {"design": change})
        kept = {spec.run_id: spec for spec in design.run_specs(other)}
        assert all(kept[spec.run_id] == spec for spec in runs), "the change moved a run's seeds"
        return {spec.run_id: train.expected_fingerprint(spec, other, words) for spec in runs}

    for change in ({"seeds": 6}, {"stacks": 1}, {"stacks": 4}):
        moved = under(change)
        assert all(moved[run_id] != reference[run_id] for run_id in reference), change
    assert under({"seeds": 8, "stacks": 4}) == reference


@pytest.mark.smoke
@pytest.mark.bridge
def test_expected_fingerprint_is_the_one_a_trained_run_carries(trained, words) -> None:
    """Oracle: a round trip on the real path, and `run_fingerprint` on lists written by hand.

    `train_run` wrote each run's fingerprint into its `run.json`. Given the same spec, config
    and table and nothing else, `expected_fingerprint` must return that value: it is how a
    caller tells that a run on disk was trained under the settings in hand, without training
    anything. Both must equal `run_fingerprint` on this module's lists and on the stack the
    two trained in: the core as the training words, the core, the holdout, `tiny_a-k01`. The
    two seeds must differ from each other, or the equalities would show nothing."""
    from lexlearn import train

    for spec, record in zip(trained.specs, trained.records, strict=True):
        by_hand = train.run_fingerprint(
            spec, trained.cfg, words, CORE, CORE, HOLDOUT, trained.stack
        )
        assert train.expected_fingerprint(spec, trained.cfg, words) == record["fingerprint"]
        assert record["fingerprint"] == by_hand
        assert len(by_hand) == 64 and set(by_hand) <= set("0123456789abcdef")
    assert trained.records[0]["fingerprint"] != trained.records[1]["fingerprint"]


@pytest.mark.bridge
def test_expected_fingerprint_reads_the_word_lists_off_the_table(smoke_config, words) -> None:
    """Oracle: `run_fingerprint` on lists written by hand, then planted changes of the table.

    For a learner that takes 5 background words the training list is the sorted core and
    then the first five of the list, and the scored lists are the sorted rows of each role.
    The row order of the table must change nothing. Each role must count: a core word moved
    to the holdout, a holdout row dropped, and the fifth and sixth background words trading
    ranks must each move the value. Two words trading ranks inside the five changes the
    order they are trained in and so moves it too; two trading ranks past the five does
    not."""
    from lexlearn import train

    inputs = _fingerprint_inputs(smoke_config, words)
    spec, cfg = inputs["spec"], inputs["cfg"]
    reference = train.run_fingerprint(**inputs)
    assert train.expected_fingerprint(spec, cfg, words) == reference
    assert train.expected_fingerprint(spec, cfg, words.sample(frac=1.0, random_state=3)) == (
        reference
    )

    def traded(first: int, second: int):
        """The table with the words of these two ranks trading places in the list."""
        once = _with_value(words, RANKED[first - 1], "background_rank", second)
        return _with_value(once, RANKED[second - 1], "background_rank", first)

    assert inputs["training"][-1] == RANKED[4]
    changed = {
        "a core word moved to the holdout": _with_value(words, CORE[0], "role", "holdout"),
        "a holdout row dropped": words[words["word"] != HOLDOUT[0]],
        "ranks 5 and 6 traded": traded(5, 6),
        "ranks 1 and 2 traded": traded(1, 2),
    }
    for what, table in changed.items():
        assert train.expected_fingerprint(spec, cfg, table) != reference, what
    assert train.expected_fingerprint(spec, cfg, traded(7, 12)) == reference


@pytest.mark.bridge
def test_the_readout_rule_and_batch_size_reach_every_scoring_pass(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a spy on the real path, with planted tokens. The config asks for the
    `euclidean` rule, which is not the default, and a scoring batch size of 77, which is
    nobody's. Every scoring pass must be handed exactly those, and `run.json` must name the
    rule that scored. On a run this small the two rules can give the same verdicts, so no
    comparison of verdicts could show which rule a run was scored under."""
    from lexlearn import design, readout

    cfg = _in_ones(_capped(smoke_config, 200), {"readout": {"rule": "euclidean", "batch_size": 77}})
    spec = design.run_specs(cfg)[0]
    real, seen = readout.score_words, []

    def spy(model, encoding, inventory, rule, batch_size):
        seen.append((rule, batch_size))
        return real(model, encoding, inventory, rule, batch_size)

    monkeypatch.setattr(readout, "score_words", spy)
    record = _train(spec, cfg, words, tokenizer)

    assert record["n_checkpoints"] == 8
    assert seen == [("euclidean", 77)] * 8
    assert record["readout_rule"] == "euclidean"


@pytest.mark.bridge
def test_a_changed_readout_rule_refuses_the_finished_run_and_says_to_train_again(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a constructed failure, and the record left on disk. A run finished under
    `log_odds` is asked for under `euclidean`. Nothing rescores saved weights under another
    rule, so the call must refuse, say that the rule means training again, and leave the
    finished run as it was."""
    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 80))
    spec = design.run_specs(cfg)[0]
    first = _train(spec, cfg, words, tokenizer)
    assert first["readout_rule"] == "log_odds"

    other_rule = _overlay(cfg, {"readout": {"rule": "euclidean"}})
    with pytest.raises(LexlearnError, match="readout rule means training again"):
        train.train_run(spec, other_rule, words, tokenizer)
    assert json.loads(paths.run_record(spec.run_id).read_text(encoding="utf-8")) == first


@pytest.mark.bridge
def test_a_changed_schedule_refuses_the_finished_run_and_force_records_the_new_one(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a constructed failure, and the record on disk before and after.

    A run finished at a constant rate of 0.003 is asked for at 0.004. It learned at another
    pace, so it is not the run asked for: the call must refuse it as trained under other
    settings, name the learning schedule among what may have changed, and leave the record
    as it was. With `force` the run is trained again, and `run.json` then holds the schedule
    it was trained under, the new one. The losses show it was: every step after the first
    follows an update at the other rate."""
    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 80))
    spec = design.run_specs(cfg)[0]
    first = _train(spec, cfg, words, tokenizer)
    assert first["schedule"] == cfg.schedule.model_dump(mode="json")
    assert (first["schedule"]["peak_rate"], first["schedule"]["floor_rate"]) == (0.003, 0.003)

    faster = _overlay(cfg, {"schedule": {"peak_rate": 0.004, "floor_rate": 0.004}})
    with pytest.raises(LexlearnError, match="other settings .* the learning schedule"):
        train.train_run(spec, faster, words, tokenizer)
    assert json.loads(paths.run_record(spec.run_id).read_text(encoding="utf-8")) == first

    forced = _train(spec, faster, words, tokenizer, force=True)
    assert forced["schedule"] == first["schedule"] | {"peak_rate": 0.004, "floor_rate": 0.004}
    assert forced["fingerprint"] != first["fingerprint"]
    assert forced["checkpoints"] == first["checkpoints"] == [64, 80]
    assert _furthest(forced["loss"], first["loss"]) > 100 * LOSS_TOL


# --------------------------------------------------------------------------
# Before the first update and after the last checkpoint, for the members of a stack
# --------------------------------------------------------------------------


def _in_threes(cfg, changes: dict | None = None):
    """`cfg` with six replicates of each learner in two stacks, then `changes` over it.

    A stack then has three members and a learner two stacks. With the smoke config's own four
    seeds in two stacks both counts are 2, and a trainer that took one for the other would
    pass every test.
    """
    return _overlay(_overlay(cfg, {"design": {"seeds": 6, "stacks": 2}}), changes or {})


@pytest.mark.bridge
def test_the_replicates_of_one_learner_are_prepared_in_one_call(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: the word lists of this module, `train.expected_fingerprint`, and the files on
    disk before and after.

    The three members of a stack go to `_prepare` in one call. Seed 1 is finished. Seed 2
    was interrupted: its directory holds one checkpoint's weights and no record. Seed 3 has
    no directory. They train on the same words, so each list must be encoded once, not once
    a member. Each must get its own fingerprint, the one the public function gives it from
    the design, and the three must differ. The finished member must be reported as finished
    and the other two as not. And the call must change nothing on disk: every file as it
    was, bytes and time, the interrupted member's leftovers among them, and no directory
    made for seed 3.

    Before that, the stack with all three members finished: nothing is owed, so the call
    returns None and encodes nothing. After it, the three again with `force`: no member is
    finished then, and still nothing on disk has moved.

    Emptying is the caller's. Last, the test does what a caller does with the answer and
    starts over each member that is not finished: the leftovers go, seed 3 gets a
    directory, both are empty, and the finished member is exactly as it was."""
    import shutil

    from lexlearn import design, train
    from lexlearn.config import config_hash

    cfg = _in_threes(_capped(smoke_config, 80))
    stack = design.stack_specs(cfg)[0]
    specs = list(stack.members)
    done, cut_short, fresh = (spec.run_id for spec in specs)
    assert {spec.config for spec in specs} == {"tiny_a"} and len(specs) == 3
    record = _train(specs[0], cfg, words, tokenizer)

    encoded, _, _ = _spy_on_batches(monkeypatch)
    everything = _files(runs_dir)
    assert train._prepare(stack, cfg, words, tokenizer, force=False) is None
    assert encoded == []
    assert _files(runs_dir) == everything

    for run_id in (cut_short, fresh):
        shutil.rmtree(paths.run_dir(run_id))
    stray = paths.run_dir(cut_short) / "weights" / "ckpt-0000000064.pt"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"left by a run that was interrupted")
    before = _files(runs_dir)
    assert set(before) == {
        f"{done}/run.json",
        f"{done}/trajectory.parquet",
        f"{done}/trajectory.parquet.prov.json",
        f"{done}/weights/ckpt-0000000080.pt",
        f"{cut_short}/weights/ckpt-0000000064.pt",
    }

    ready = train._prepare(stack, cfg, words, tokenizer, force=False)
    assert encoded == [CORE, CORE + HOLDOUT], "the lists were not encoded once for the three runs"
    assert (ready.core, ready.holdout, ready.training) == (CORE, HOLDOUT, CORE)
    assert ready.copies.dtype == np.int64 and ready.copies.tolist() == [1] * 32
    assert ready.taught.phonological.dec_input_ids.shape[0] == 32
    assert ready.scored.phonological.dec_input_ids.shape[0] == 40
    assert ready.config_hash == config_hash(cfg)
    assert ready.fingerprints == {
        spec.run_id: train.expected_fingerprint(spec, cfg, words) for spec in specs
    }
    assert len(set(ready.fingerprints.values())) == 3
    assert ready.fingerprints[done] == record["fingerprint"]
    assert ready.finished == {done: True, cut_short: False, fresh: False}
    assert _files(runs_dir) == before, "preparing the stack changed a file"
    assert not paths.run_dir(fresh).exists(), "preparing the stack made a directory"

    forced = train._prepare(stack, cfg, words, tokenizer, force=True)
    assert forced.finished == {done: False, cut_short: False, fresh: False}
    assert forced.fingerprints == ready.fingerprints
    assert _files(runs_dir) == before, "preparing the stack under force changed a file"
    assert not paths.run_dir(fresh).exists()

    for spec in specs:
        if not ready.finished[spec.run_id]:
            train._start_over(spec.run_id)
    for run_id in (cut_short, fresh):
        assert paths.run_dir(run_id).is_dir() and not list(paths.run_dir(run_id).iterdir())
    del before[f"{cut_short}/weights/ckpt-0000000064.pt"]
    assert _files(runs_dir) == before, "starting its mates over touched a finished run"


@pytest.mark.bridge
def test_preparing_runs_builds_no_model_and_moves_no_generator(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a count on the real path, read by a spy on `build_model`, and the state of
    the three generators before and after the call.

    A stack of two, neither member with a directory, is prepared: the lists are made and
    the words encoded. That must build no model and draw no number. The caller builds its
    stacked model after this returns, and what that seeds must be the first thing that
    touches a generator.

    The controls: a model built after the call is counted, and one number drawn after the
    call is seen."""
    import torch

    from lexlearn import bridge, design, train

    stack = design.stack_specs(smoke_config)[0]
    specs = stack.members
    assert len(specs) == 2
    built: list[int] = []
    build = bridge.build_model

    def spy_build(learner, tokenizer, init_seed):
        built.append(init_seed)
        return build(learner, tokenizer, init_seed)

    monkeypatch.setattr(bridge, "build_model", spy_build)
    before = _generators()

    ready = train._prepare(stack, smoke_config, words, tokenizer, force=False)
    assert ready is not None and ready.finished == {spec.run_id: False for spec in specs}
    assert built == [], "preparing the stack built a model"
    assert _generators() == before, "preparing the stack drew from a generator"

    torch.rand(1)
    assert _generators()[0] != before[0]
    bridge.build_model(specs[0].learner, tokenizer, specs[0].init_seed)
    assert built == [specs[0].init_seed]


@pytest.mark.bridge
def test_no_run_loses_a_file_when_another_run_of_the_call_is_refused(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: the files on disk before and after, a planted marker among them.

    A stack of two goes to `_prepare`. Its first member was interrupted: a marker and no
    record, so it is owed training. Its second is finished. Every member of a call is
    judged, and a refusal can come from any of them, so a call refused for its second
    member must leave the first member's marker where it was.

    Two refusals are constructed. Under a plan of another length the second member was
    trained under other settings. And with `force`, under the settings it was trained with,
    a table BRIDGE cannot take stops the call at the encodings. Each must leave both
    directories exactly as they were.

    The control is the same stack with nothing wrong. The call returns and says which
    member is owed training, and the marker is still there: preparing removes nothing even
    then. The marker goes when the caller starts that member over, and the finished one is
    left alone."""
    import shutil

    from lexlearn import design, train

    cfg = _capped(smoke_config, 80)
    stack = design.stack_specs(cfg)[0]
    owed, done = stack.members
    _train(done, cfg, words, tokenizer)
    shutil.rmtree(paths.run_dir(owed.run_id))
    marker = paths.run_dir(owed.run_id) / "marker"
    marker.parent.mkdir()
    marker.write_text("left by a run that was interrupted")
    before = _files(runs_dir)
    assert len(before) == 5

    other_settings = _overlay(cfg, {"schedule": {"plan_examples": 32}})
    with pytest.raises(LexlearnError, match=f"run {done.run_id} is finished.* other settings"):
        train._prepare(
            design.stack_specs(other_settings)[0], other_settings, words, tokenizer, force=False
        )
    assert _files(runs_dir) == before

    unreadable = _table(tokenizer, ["cat", "dog"], ["bed"])
    unreadable["word"] = unreadable["word"].replace({"dog": "qwertyuiopzz"})
    with pytest.raises(LexlearnError, match="qwertyuiopzz"):
        train._prepare(stack, cfg, unreadable, tokenizer, force=True)
    assert _files(runs_dir) == before

    ready = train._prepare(stack, cfg, words, tokenizer, force=False)
    assert ready.finished == {owed.run_id: False, done.run_id: True}
    assert _files(runs_dir) == before, "preparing the stack removed a file"

    train._start_over(owed.run_id)
    assert not marker.exists()
    del before[f"{owed.run_id}/marker"]
    assert _files(runs_dir) == before


def _foreign_stacks(cfg) -> dict:
    """Stacks the design under `cfg` does not hold, each made from its first stack of three
    by one change, and named for the change. Each is given with the field the refusal must
    name."""
    from lexlearn import design

    stacks = design.stack_specs(cfg)
    own, second = stacks[0], stacks[1]
    other_learner = next(stack for stack in stacks if stack.config != own.config)
    first, middle, last = own.members
    reordered = dataclasses.replace(middle, order_seed=middle.order_seed + 1)
    return {
        "two of its three members": (dataclasses.replace(own, members=(first, middle)), "members"),
        "its members in another order": (
            dataclasses.replace(own, members=(last, middle, first)),
            "members",
        ),
        "a member of the next stack in a mate's place": (
            dataclasses.replace(own, members=(first, middle, second.members[0])),
            "members",
        ),
        "a member of another learner in a mate's place": (
            dataclasses.replace(own, members=(first, middle, other_learner.members[2])),
            "members",
        ),
        "a member on another order seed": (
            dataclasses.replace(own, members=(first, reordered, last)),
            "members",
        ),
        "another dropout seed": (
            dataclasses.replace(own, dropout_seed=own.dropout_seed + 1),
            "dropout_seed",
        ),
        "an id the design does not hold": (dataclasses.replace(own, stack_id="tiny_a-k09"), None),
    }


@pytest.mark.bridge
def test_a_stack_the_design_does_not_hold_is_refused(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: constructed refusals, each a stack the design does not hold, and the files on
    disk before and after. The control is the design's own stack, which trains.

    A member's fingerprint and record say which stack it trained in, and the design says
    where every run sits. So `train_stack` trains a stack only as the design lays it out.
    Seven stacks are made from the first stack of `tiny_a`, six seeds in two stacks of
    three, each by one change: two of its three members; its members in another order; a
    member of the next stack in a mate's place; a member of another learner in a mate's
    place; a member on another order seed; the stack on another dropout seed; and an id the
    design does not hold. Each would deal its members other masks than the design gives
    them, or train a run that is not the design's, under records that read like any other.

    Each must be refused, by `_prepare` and by `train_stack`, with `ValueError` naming the
    stack and the field that is not the design's. Nothing may be built for it and nothing
    written: a marker left in every member's directory by an interrupted training stays, and
    no model is built. A whole stack of another design, the same six runs in one stack of
    six, is refused under this config in the same way.

    Runs of two learners in one stack are the fault this refusal took over from the rule
    that runs prepared together must be replicates of one learner: such a stack trains
    every member on the first member's words.

    Catches: a trainer that trains whatever stack it is handed."""
    from lexlearn import bridge, design, train

    cfg = _in_threes(_capped(smoke_config, 80))
    own = design.stack_specs(cfg)[0]
    assert [member.run_id for member in own.members] == [
        "tiny_a-s0001",
        "tiny_a-s0002",
        "tiny_a-s0003",
    ]
    foreign = _foreign_stacks(cfg)
    in_one = _overlay(cfg, {"design": {"stacks": 1}})
    foreign["the stack of another design"] = (design.stack_specs(in_one)[0], "members")
    assert len(foreign) == 8 and all(stack != own for stack, _ in foreign.values())

    markers = [paths.run_dir(member.run_id) / "marker" for member in own.members]
    for marker in markers:
        marker.parent.mkdir()
        marker.write_text("left by a member that was interrupted")
    before = _files(runs_dir)
    built: list[int] = []
    build = bridge.build_model

    def spy_build(learner, tokenizer, init_seed):
        built.append(init_seed)
        return build(learner, tokenizer, init_seed)

    monkeypatch.setattr(bridge, "build_model", spy_build)
    for what, (stack, field) in foreign.items():
        named = "holds no stack of that id" if field is None else f"its `{field}` is not"
        message = (
            f"stack {stack.stack_id} is not a stack of the design this config gives: .*{named}"
        )
        with pytest.raises(ValueError, match=message):
            train._prepare(stack, cfg, words, tokenizer, force=False)
        for force in (False, True):
            with pytest.raises(ValueError, match=message):
                train.train_stack(stack, cfg, words, tokenizer, force=force)
        assert _files(runs_dir) == before, what
        assert built == [], what

    records = _train_stack(own, cfg, words, tokenizer)
    assert [record["stack_members"] for record in records] == [
        [member.run_id for member in own.members]
    ] * 3
    assert built == [member.init_seed for member in own.members]
    assert not any(marker.exists() for marker in markers)


@pytest.mark.bridge
def test_closing_a_run_writes_its_own_files_and_touches_no_other_run(
    runs_dir, smoke_config, tokenizer
) -> None:
    """Oracle: hand computation on `PLANTED` for the record, a round trip for the weights,
    and for the rest the files on disk, a planted clock and torch's own generator state.

    The two members of a stack of `tiny_a` are prepared together on three core and two
    holdout words and started over, as their caller does it. Each is closed here on a
    history written by hand. No training step is taken: the models are the starting weights.

    The first closes as ended on the first six rows of `PLANTED`. By hand, as in the
    scripted run above: the last core word was first read at checkpoint 2, one core word
    was forgotten, and holdout accuracy over the last four checkpoints is 5 of 8, where the
    last checkpoint alone has 1 of 2. Its record must hold those, its own seeds and its own
    fingerprint. The smoke config keeps the final weights, so the one file must be the
    model it was handed, named for the last checkpoint.

    Then what a close must not do. Its mate is still training and has a checkpoint on disk:
    closing the first run must leave the mate's directory exactly as it was. The clock it
    was handed started 1,000 s before the call, so `wall_seconds` must be 1,000 and a
    little: the caller's clock, not one of its own. Nothing in this test takes a minute,
    which bounds it above. And torch's generator must stand where it stood: dropout masks
    are dealt from it, and a run that closes while others train must not move their draws.

    Then the mate closes, as capped after two checkpoints, with two core words never read.
    The first run's files must be exactly as it left them, bytes and times, and the mate's
    record must hold its own fingerprint, `ended` false and no `core_read_at`."""
    import torch

    from lexlearn import bridge, design, train

    cfg = smoke_config
    assert cfg.checkpoints.keep_weights == "final"
    stack = design.stack_specs(cfg)[0]
    first, mate = stack.members
    table = _table(tokenizer, ["cat", "dog", "sun"], ["bed", "map"])
    ready = train._prepare(stack, cfg, table, tokenizer, force=False)
    for spec in (first, mate):
        train._start_over(spec.run_id)
    grid = _grid(cfg, 16, 6)
    correct = np.array(PLANTED[:6], dtype=bool)
    losses = [2.0, 1.5, 1.25, 1.0, 0.75, 0.5]
    still_training = paths.run_weights_dir(mate.run_id) / "ckpt-0000000064.pt"
    still_training.parent.mkdir()
    still_training.write_bytes(b"a checkpoint of the mate")
    others = _files(paths.run_dir(mate.run_id))

    model = bridge.build_model(first.learner, tokenizer, first.init_seed)
    generator = torch.get_rng_state()
    returned = train._close(
        first,
        cfg,
        ready,
        model=model,
        tokenizer=tokenizer,
        status="ended",
        checkpoints=grid,
        losses=losses,
        correct=correct,
        weights=[],
        started=time.perf_counter() - 1000.0,
        trained_in=stack,
        compiled=False,
    )
    assert torch.equal(torch.get_rng_state(), generator), "closing a run drew from the generator"
    assert _files(paths.run_dir(mate.run_id)) == others, "closing a run touched its mate"

    assert returned == paths.run_record(first.run_id)
    record = json.loads(returned.read_text(encoding="utf-8"))
    assert set(record) == RECORD_KEYS
    assert (record["run_id"], record["seed"]) == (first.run_id, 1)
    assert (record["init_seed"], record["order_seed"]) == (first.init_seed, first.order_seed)
    assert record["fingerprint"] == train.expected_fingerprint(first, cfg, table)
    assert (record["status"], record["ended"], record["core_read_at"]) == (
        "ended",
        True,
        grid[2],
    )
    assert (record["examples_seen"], record["n_checkpoints"]) == (grid[5], 6)
    assert (record["n_forgotten"], record["holdout_accuracy"]) == (1, 5 / 8)
    assert (record["checkpoints"], record["loss"]) == (grid, losses)
    assert (record["n_core"], record["n_holdout"], record["n_training_words"]) == (3, 2, 3)
    assert 1000.0 <= record["wall_seconds"] < 1060.0
    name = f"ckpt-{grid[5]:010d}.pt"
    assert record["weights"] == [name]
    assert sorted(_files(paths.run_dir(first.run_id))) == [
        "run.json",
        "trajectory.parquet",
        "trajectory.parquet.prov.json",
        f"weights/{name}",
    ]
    got = _verdicts(_trajectory(first.run_id), ["cat", "dog", "sun", "bed", "map"])
    assert got.tolist() == correct.tolist()
    saved = bridge.load_weights(paths.run_weights_dir(first.run_id) / name, "cpu")
    assert saved.model_config.seed == first.init_seed
    kept, handed = saved.state_dict(), model.state_dict()
    assert list(kept) == list(handed)
    assert all(torch.equal(kept[key], handed[key]) for key in handed)

    mine = _files(paths.run_dir(first.run_id))
    train._close(
        mate,
        cfg,
        ready,
        model=bridge.build_model(mate.learner, tokenizer, mate.init_seed),
        tokenizer=tokenizer,
        status="capped",
        checkpoints=grid[:2],
        losses=losses[:2],
        correct=correct[:2],
        weights=[],
        started=time.perf_counter(),
        trained_in=stack,
        compiled=False,
    )
    assert _files(paths.run_dir(first.run_id)) == mine, "a mate's close touched a closed run"
    capped = json.loads(paths.run_record(mate.run_id).read_text(encoding="utf-8"))
    assert (capped["run_id"], capped["status"], capped["ended"], capped["core_read_at"]) == (
        mate.run_id,
        "capped",
        False,
        None,
    )
    assert capped["fingerprint"] == train.expected_fingerprint(mate, cfg, table)
    assert capped["fingerprint"] != record["fingerprint"]
    assert (capped["examples_seen"], capped["weights"]) == (grid[1], [f"ckpt-{grid[1]:010d}.pt"])
    assert (capped["n_forgotten"], capped["holdout_accuracy"]) == (0, 0.0)
    assert sorted(path.name for path in paths.run_weights_dir(mate.run_id).iterdir()) == [
        "ckpt-0000000064.pt",
        f"ckpt-{grid[1]:010d}.pt",
    ]
    assert still_training.read_bytes() == b"a checkpoint of the mate"


@pytest.mark.bridge
def test_closing_a_run_that_was_not_prepared_writes_nothing(
    runs_dir, smoke_config, tokenizer
) -> None:
    """Oracle: the raise, and the files on disk before and after.

    Seeds 1 and 2 of `tiny_a`, one stack, are prepared and started over, and seed 3 is
    handed to `_close` with what they were prepared with and with its own stack, the next
    one. It has no fingerprint there, so its record cannot be written, and the call must
    find that out before its first write: `KeyError` naming the run, no file anywhere under
    the runs directory, and no directory for seed 3. A close that saved the weights and
    wrote the trajectory first would leave a directory that reads as an interrupted run of
    a seed nobody trained.

    The control is seed 2 closed on the same history: a run that was prepared gets its four
    files, so it was the missing fingerprint that stopped the other."""
    from lexlearn import bridge, design, train

    cfg = smoke_config
    assert cfg.checkpoints.keep_weights == "final"
    stack, next_stack = design.stack_specs(cfg)[:2]
    (first, mate), stranger = stack.members, next_stack.members[0]
    table = _table(tokenizer, ["cat", "dog", "sun"], ["bed", "map"])
    ready = train._prepare(stack, cfg, table, tokenizer, force=False)
    for spec in (first, mate):
        train._start_over(spec.run_id)
    grid = _grid(cfg, 16, 2)
    history = {
        "tokenizer": tokenizer,
        "status": "capped",
        "checkpoints": grid,
        "losses": [2.0, 1.5],
        "correct": np.array(PLANTED[:2], dtype=bool),
        "weights": [],
        "started": time.perf_counter(),
        "compiled": False,
    }

    model = bridge.build_model(stranger.learner, tokenizer, stranger.init_seed)
    with pytest.raises(KeyError, match=stranger.run_id):
        train._close(stranger, cfg, ready, model=model, trained_in=next_stack, **history)
    assert sorted(_files(runs_dir)) == [], "a run that was not prepared was written to"
    assert not paths.run_dir(stranger.run_id).exists()

    model = bridge.build_model(mate.learner, tokenizer, mate.init_seed)
    written = train._close(mate, cfg, ready, model=model, trained_in=stack, **history)
    assert written == paths.run_record(mate.run_id)
    assert sorted(_files(runs_dir)) == [
        f"{mate.run_id}/run.json",
        f"{mate.run_id}/trajectory.parquet",
        f"{mate.run_id}/trajectory.parquet.prov.json",
        f"{mate.run_id}/weights/ckpt-{grid[1]:010d}.pt",
    ]


# --------------------------------------------------------------------------
# The members of one stack, trained together
# --------------------------------------------------------------------------

#: Three core words and two holdout words, the table of the scripted runs above.
FEW_CORE, FEW_HOLDOUT = ["cat", "dog", "sun"], ["bed", "map"]

#: Planted verdicts for the members of a stack on those five words, nine checkpoints each.
#: Two members that have read every core word by the third checkpoint, 96 examples, each on
#: a pattern of its own so that one member's rows in another's table would show. Then the
#: same member three ways: it reads `sun` at the second checkpoint, at the sixth (160
#: examples), or never.
READS_AT_ONCE = [[1, 1, 1, 0, 0]] * 9
READS_BY_THE_THIRD = [[int(at >= 1), 1, int(at >= 2), 1, 0] for at in range(9)]
READS_BY_THE_SECOND = [[1, 1, int(at >= 1), 0, 1] for at in range(9)]
READS_AT_THE_SIXTH = [[1, 1, int(at >= 5), 0, 1] for at in range(9)]
NEVER_READS = [[1, 1, 0, 0, 1]] * 9


def _train_stack(spec, cfg, words, tokenizer, **options) -> list[dict]:
    """Train one stack and return its members' `run.json`, in member order. Refused unless a
    throwaway directory is in force."""
    from lexlearn import train

    assert paths.RUNS_DIR != REAL_RUNS_DIR, "no fixture has patched the runs directory"
    records = train.train_stack(spec, cfg, words, tokenizer, **options)
    assert records == [paths.run_record(member.run_id) for member in spec.members]
    return [json.loads(record.read_text(encoding="utf-8")) for record in records]


def _scripted_members(curves: dict[int, list[list[int]]]):
    """A stand-in for the scoring pass of a stack: planted verdicts for each member, one row
    per checkpoint, in order.

    `curves` maps a member's `init_seed` to its rows. Whose turn it is comes from the model
    handed in: its configuration carries the member's own starting seed, as the weights file
    saved from it does. Returns the stand-in and a list that fills with the starting seed of
    each model scored, in order. A member scored more often than it has rows fails here, and
    so does a model that is no member's.
    """
    rows = {seed: iter(planted) for seed, planted in curves.items()}
    scored: list[int] = []

    def score(model, encoding, inventory, rule, batch_size):
        import torch

        seed = model.model_config.seed
        assert seed in rows, f"a model of starting seed {seed} is no member of this stack"
        row = next(rows[seed], None)
        assert row is not None, f"the member of starting seed {seed} was scored past its rows"
        assert len(row) == encoding.phonological.dec_input_ids.shape[0]
        scored.append(seed)
        return torch.tensor(row, dtype=torch.bool)

    return score, scored


def _but(record: dict, *keys: str) -> dict:
    """`record` without `keys`."""
    return {key: value for key, value in record.items() if key not in keys}


def _contents(folder: Path) -> dict[str, object]:
    """What a run's directory holds, by file name, in a form two trainings of one run share.

    `run.json` is read and loses `wall_seconds`, and the trajectory's sidecar is read and
    loses its `timestamp`: the two entries that say when and not what. Every other file is
    its bytes, the trajectory table and every weights file among them. Measured on this CPU:
    a stack trained twice wrote the same bytes to all of them."""
    held: dict[str, object] = {}
    for name, (_, data) in _files(folder).items():
        if name == "run.json":
            held[name] = _but(json.loads(data), "wall_seconds")
        elif name.endswith(".prov.json"):
            held[name] = _but(json.loads(data), "timestamp")
        else:
            held[name] = data
    return held


@pytest.fixture(scope="module")
def trained_stack(tmp_path_factory, tokenizer, words):
    """The first stack of `tiny_a`, three members, trained once: dropout on, every
    checkpoint's weights kept, capped at 3,000 examples.

    The cap stops the stack at 3,440 examples, its 24th checkpoint and 215th update, part
    way through acquisition: each member then reads some of the 40 words right and some
    wrong. Module scoped, so it patches the runs directory itself, as `trained` does.
    """
    import lexlearn.paths
    from lexlearn import design
    from lexlearn.config import load_config

    smoke = load_config(REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml")
    cfg = _in_threes(_capped(smoke, 3000), {"checkpoints": {"keep_weights": "all"}})
    spec = design.stack_specs(cfg)[0]
    assert [member.run_id for member in spec.members] == [
        "tiny_a-s0001",
        "tiny_a-s0002",
        "tiny_a-s0003",
    ]
    runs = tmp_path_factory.mktemp("stack_runs")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lexlearn.paths, "RUNS_DIR", runs)
        patch.setattr(lexlearn.paths, "WEIGHTS_DIR", None)
        records = _train_stack(spec, cfg, words, tokenizer)
        trajectories = [_trajectory(member.run_id) for member in spec.members]
    for record in records:
        print(
            f"{record['run_id']}: {record['status']}, {record['examples_seen']} examples seen, "
            f"place {record['stack_position']} of {record['stack_id']}, "
            f"{record['wall_seconds']:.1f} s"
        )
    return types.SimpleNamespace(
        cfg=cfg, spec=spec, records=records, trajectories=trajectories, runs_dir=runs
    )


@pytest.mark.smoke
@pytest.mark.bridge
def test_every_members_saved_weights_give_its_own_verdicts_and_name_its_own_seed(
    trained_stack, tokenizer
) -> None:
    """Oracle: a round trip per member per checkpoint, and the design's own seeds.

    Every checkpoint's weights are kept. Each of a member's 24 files, loaded by
    `bridge.load_weights` and scored again on the same words, must give that member's row of
    its own trajectory at that checkpoint, holdout words included. And each file must name
    its own member's starting seed: the file is how a saved learner is told from its mates.

    The comparison can fail where a learner has begun to read. A member's first rows are
    all wrong, as any learner's are, and a file there is told from a mate's only by the seed
    it names. Its last rows hold words read right: they differ from its first, and at the
    last checkpoint no two members agree, so there a file saved from a mate's weights would
    not match.

    Catches: every member handed out under the first member's configuration, so that every
    file names the first member's starting seed."""
    from lexlearn import bridge, readout

    scored = bridge.encode_words(tokenizer, CORE + HOLDOUT)
    inventory = bridge.phoneme_inventory("cpu")
    members = trained_stack.spec.members
    assert len({member.init_seed for member in members}) == 3
    last = []
    for member, record, trajectory in zip(
        members, trained_stack.records, trained_stack.trajectories, strict=True
    ):
        got = _verdicts(trajectory, CORE + HOLDOUT)
        folder = trained_stack.runs_dir / member.run_id / "weights"
        assert (record["status"], record["examples_seen"], record["n_checkpoints"]) == (
            "capped",
            3440,
            24,
        )
        assert record["weights"] == [
            f"ckpt-{examples:010d}.pt" for examples in record["checkpoints"]
        ]
        assert sorted(path.name for path in folder.iterdir()) == record["weights"]
        assert len({tuple(row) for row in got.tolist()}) > 1, (
            "every checkpoint has the same verdicts"
        )
        for row, name in zip(got.tolist(), record["weights"], strict=True):
            model = bridge.load_weights(folder / name, "cpu")
            assert model.model_config.seed == member.init_seed, f"{member.run_id}/{name}"
            again = readout.score_words(model, scored, inventory, record["readout_rule"], 256)
            assert again.tolist() == row, f"{member.run_id}/{name}"
        last.append(tuple(got[-1].tolist()))
    assert len(set(last)) == 3, "two members end on the same verdicts: a mate's file would pass"


@pytest.mark.smoke
@pytest.mark.bridge
def test_a_stack_trained_twice_leaves_identical_files(
    trained_stack, runs_dir, words, tokenizer
) -> None:
    """Oracle: a differential against `trained_stack`, the same stack trained earlier in
    this process in another directory. Exact, byte for byte. This is the pilot's check that
    training repeats (outline 4.2), on the CPU.

    Same seeds, so every member must leave the same 27 files: its record, its trajectory
    and sidecar, and 24 weights files. The record is compared key by key, without its wall
    time and without `weights_dir`, which names the directory. The trajectory and every
    weights file are compared as bytes, and the sidecar without its timestamp. Nothing gets
    a tolerance: dropout is on, and a run that repeats does so to the last bit.

    The contrast shows the comparison can fail: two members of the one stack have other
    losses and another trajectory.

    Catches: a member's batches drawn from a generator that was given no seed."""
    records = _train_stack(trained_stack.spec, trained_stack.cfg, words, tokenizer)
    held = []
    for member, record, then in zip(
        trained_stack.spec.members, records, trained_stack.records, strict=True
    ):
        mine = _contents(paths.run_dir(member.run_id))
        theirs = _contents(trained_stack.runs_dir / member.run_id)
        assert sorted(mine) == sorted(theirs) and len(mine) == 3 + 24
        assert record["loss"] == then["loss"], member.run_id
        assert _but(record, "wall_seconds", "weights_dir") == _but(
            then, "wall_seconds", "weights_dir"
        )
        assert record["weights_dir"] == str(runs_dir / member.run_id / "weights")
        for name in mine:
            if name != "run.json":
                assert mine[name] == theirs[name], f"{member.run_id}/{name}"
        held.append(mine)
    assert held[0]["trajectory.parquet"] != held[1]["trajectory.parquet"]
    assert records[0]["loss"] != records[1]["loss"]


@pytest.mark.bridge
def test_six_seeds_in_two_stacks_of_three_and_every_record_says_where_its_run_trained(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: the stacks written out by hand, two dropout seeds worked outside the package
    (`TINY_A_DROPOUT`), and the `design` table of the same config.

    Six seeds of `tiny_a` in two stacks are two stacks of three: seeds 1 to 3 and 4 to 6.
    The two counts differ, which they do not in the smoke config. Each stack is trained
    through `train_stack`, capped at 80 examples. Every member's record must hold the keys
    of a run's record, the four that say where it trained among them, key-sorted, and name
    its stack's id, its own place from 1, its three mates in order and its stack's dropout
    seed. The `design` table
    must say the same of each run in its three columns, and each record must carry its own
    run's two seeds and fingerprint.

    Every update must have trained three members: each index handed to the stacked model
    is three rows of 16, over the five updates of each stack.

    Last, a second call for each stack trains nothing and leaves every file as it was.

    Catches: the two counts swapped where the design cuts a learner's runs into stacks,
    which gives three stacks of two."""
    from lexlearn import design, train

    cfg = _in_threes(_capped(smoke_config, 80))
    assert (cfg.design.seeds, cfg.design.stacks) == (6, 2)
    taken = _spy_on_stack_batches(monkeypatch)
    specs = [spec for spec in design.stack_specs(cfg) if spec.config == "tiny_a"]
    records = {
        record["run_id"]: record
        for spec in specs
        for record in _train_stack(spec, cfg, words, tokenizer)
    }

    mates = {
        "tiny_a-k01": ["tiny_a-s0001", "tiny_a-s0002", "tiny_a-s0003"],
        "tiny_a-k02": ["tiny_a-s0004", "tiny_a-s0005", "tiny_a-s0006"],
    }
    dropout = dict(zip(mates, TINY_A_DROPOUT, strict=True))
    by_hand = {
        run_id: (stack_id, place)
        for stack_id, run_ids in mates.items()
        for place, run_id in enumerate(run_ids, start=1)
    }
    assert sorted(records) == sorted(by_hand)
    for run_id, (stack_id, place) in by_hand.items():
        record = records[run_id]
        assert set(record) == RECORD_KEYS and STACK_KEYS < RECORD_KEYS
        text = paths.run_record(run_id).read_text(encoding="utf-8")
        assert list(json.loads(text)) == sorted(RECORD_KEYS), "not key-sorted"
        assert (record["stack_id"], record["stack_position"]) == (stack_id, place), run_id
        assert record["stack_members"] == mates[stack_id], run_id
        assert record["dropout_seed"] == dropout[stack_id], run_id
        assert type(record["stack_position"]) is int and type(record["dropout_seed"]) is int
        assert (record["status"], record["checkpoints"]) == ("capped", [64, 80])

    rows = design.build_design(cfg).set_index("run_id")
    runs = {spec.run_id: spec for spec in design.run_specs(cfg)}
    for run_id, record in records.items():
        row, run = rows.loc[run_id], runs[run_id]
        assert record["stack_id"] == f"tiny_a-k{int(row['stack']):02d}"
        assert record["stack_position"] == int(row["stack_position"])
        assert record["dropout_seed"] == int(row["dropout_seed"])
        assert (record["seed"], record["init_seed"], record["order_seed"]) == (
            run.seed,
            run.init_seed,
            run.order_seed,
        )
        assert record["fingerprint"] == train.expected_fingerprint(run, cfg, words)
    assert len({record["fingerprint"] for record in records.values()}) == 6

    assert [index.shape for index in taken] == [(3, 16)] * (2 * 5)

    before = _files(runs_dir)
    for spec in specs:
        assert train.train_stack(spec, cfg, words, tokenizer) == [
            paths.run_record(member.run_id) for member in spec.members
        ]
    assert _files(runs_dir) == before, "a stack whose records all stand was written to"
    assert len(taken) == 2 * 5, "a stack whose records all stand took an update"


@pytest.mark.bridge
@pytest.mark.parametrize(
    ("slow", "cap", "status", "stops_after", "core_read_at"),
    [
        (READS_AT_THE_SIXTH, 1024, "ended", 6, 160),
        (NEVER_READS, 200, "capped", 8, None),
        (NEVER_READS, 96, "capped", 3, None),
    ],
    ids=["a_mate_reads_late", "a_mate_never_reads", "the_cap_is_the_plans_length"],
)
def test_each_member_stops_on_its_own_verdicts_and_is_never_scored_again(
    slow: list,
    cap: int,
    status: str,
    stops_after: int,
    core_read_at: int | None,
    runs_dir,
    smoke_config,
    tokenizer,
    monkeypatch,
) -> None:
    """Oracle: hand computation on planted verdicts, one script a member, and the grid by
    hand in `GRID`. The training steps are real, with dropout on.

    Three members, a plan of 96 examples, the third checkpoint. The members at places 1 and
    3 have read every core word by then, each on its own pattern. The member at place 2 has
    `sun` unread at the plan's length. In the first case it reads it at the sixth
    checkpoint, 160 examples. In the second it never does, under a cap of 200, which the
    grid passes at 208. In the third it never does and the cap is the plan's length itself.

    Each member must stop on its own verdicts. The two quick ones end at 96 with three
    checkpoints, whatever their mate does and even when the stack then stops at the cap:
    their status is `ended`. That holds in the third case too, where they end at the very
    checkpoint that caps their mate. The slow one trains on alone, to six checkpoints and
    `ended`, or to eight and `capped`, or is capped beside them at three. Its record must
    hold where its own last word was read, and theirs where theirs was: 64 and 96 examples.

    A closed member is never scored again. The script has nine rows for every member, so a
    trainer that went on scoring would not be stopped by it: the order of the scoring passes
    is what is asserted, every member for three checkpoints and then the slow one alone.
    Nor is it saved again: every checkpoint's weights are kept, and a quick member has
    three files. And its record is on disk while its mate still trains: at the slow
    member's fourth scoring pass both mates' `run.json` exist and its own does not. Within
    the third checkpoint each member's record is written straight after its own scoring
    pass, before the next member is scored.

    The stack goes on taking updates of all three members until the slow one stops, since
    the stacked model cannot stop one member: every index has three rows.

    Catches: a member kept open, scored and recorded, until every mate has read its words;
    and the cap asked before the member's own verdicts, so that a member that ends at the
    checkpoint of the cap is recorded as capped."""
    from lexlearn import design, readout

    cfg = _in_threes(_planned(smoke_config, 96, cap), {"checkpoints": {"keep_weights": "all"}})
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: slow, third: READS_BY_THE_THIRD}
    score, scored = _scripted_members(planted)
    on_disk = []

    def watched(model, *arguments):
        on_disk.append([paths.run_record(member.run_id).exists() for member in spec.members])
        return score(model, *arguments)

    monkeypatch.setattr(readout, "score_words", watched)
    taken = _spy_on_stack_batches(monkeypatch)
    records = _train_stack(spec, cfg, table, tokenizer)

    assert scored == [first, second, third] * 3 + [second] * (stops_after - 3)
    capped_beside_them = stops_after == 3
    assert on_disk[:6] == [[False, False, False]] * 6
    assert on_disk[6:9] == [
        [False, False, False],
        [True, False, False],
        [True, capped_beside_them, False],
    ]
    assert on_disk[9:] == [[True, False, True]] * (stops_after - 3)

    quick_one, slow_one, quick_two = records
    assert (quick_one["status"], quick_one["checkpoints"]) == ("ended", GRID[:3])
    assert (quick_two["status"], quick_two["checkpoints"]) == ("ended", GRID[:3])
    assert (quick_one["core_read_at"], quick_two["core_read_at"]) == (64, 96)
    assert (slow_one["status"], slow_one["ended"]) == (status, status == "ended")
    assert slow_one["checkpoints"] == GRID[:stops_after]
    assert slow_one["core_read_at"] == core_read_at
    for member, record in zip(spec.members, records, strict=True):
        ends = record["n_checkpoints"]
        assert record["examples_seen"] == GRID[ends - 1] and len(record["loss"]) == ends
        got = _verdicts(_trajectory(member.run_id), FEW_CORE + FEW_HOLDOUT)
        assert got.astype(int).tolist() == planted[member.init_seed][:ends]
        kept = sorted(path.name for path in paths.run_weights_dir(member.run_id).iterdir())
        assert kept == record["weights"] == [f"ckpt-{at:010d}.pt" for at in GRID[:ends]]

    assert [index.shape for index in taken] == [(3, 16)] * (GRID[stops_after - 1] // 16)


@pytest.mark.bridge
@pytest.mark.parametrize("keep", ["all", "final"])
def test_a_passengers_files_are_what_they_would_be_with_no_slower_mate(
    keep: str, runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a differential with one thing varied, exact, byte for byte. The same stack is
    trained twice in one directory, the second time with `force`. Dropout is on and the
    training steps are real; the verdicts are planted.

    The first time no member is slow: all three have read their words by the plan's length,
    96 examples, and the stack stops there, after 6 updates. The second time the member at
    place 2 has `sun` unread until the seventh checkpoint, 176 examples, so the stack takes
    11 updates and its mates ride along for the last 5, closed.

    The mates' directories must then hold what they held the first time: the same file
    names; the record equal in every key but its wall time; the trajectory, and every
    weights file, equal as bytes; the sidecar equal but for its timestamp. Under
    `keep_weights: final` that one file is the test: weights saved when the stack stopped
    would be named for 176 examples and would be other weights. Under `all` a passenger
    saved again would have more files.

    The controls. The slow member's own record did change, from three checkpoints to seven.
    And the passengers did train on: each of the 11 indices has three rows, and row `m` of
    every one is the next batch of member `m`'s own stream, the 5 after its close included.
    The streams are drawn here again from each member's order seed.

    Catches: a passenger that is still scored after its close, with the later rows let into
    its record."""
    from lexlearn import design, readout, train

    cfg = _in_threes(_planned(smoke_config, 96, 1024), {"checkpoints": {"keep_weights": keep}})
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    first, second, third = (member.init_seed for member in spec.members)
    quick = {first: READS_AT_ONCE, third: READS_BY_THE_THIRD}
    late = [[1, 1, int(at >= 6), 0, 1] for at in range(9)]
    taken = _spy_on_stack_batches(monkeypatch)

    def train_with(slow_rows: list, **options) -> tuple[list[dict], list[dict], list]:
        """Train the stack with the member at place 2 on `slow_rows`. Returns the records,
        what each member's directory holds, and the indices of the updates taken."""
        score, _ = _scripted_members(quick | {second: slow_rows})
        monkeypatch.setattr(readout, "score_words", score)
        taken.clear()
        records = _train_stack(spec, cfg, table, tokenizer, **options)
        held = [_contents(paths.run_dir(member.run_id)) for member in spec.members]
        return records, held, list(taken)

    alone, held_alone, updates_alone = train_with(READS_BY_THE_SECOND)
    ridden, held_ridden, updates_ridden = train_with(late, force=True)

    assert [record["checkpoints"] for record in alone] == [GRID[:3]] * 3
    assert (len(updates_alone), len(updates_ridden)) == (6, 11)
    assert (ridden[1]["checkpoints"], ridden[1]["core_read_at"]) == (GRID[:7], 176)
    for place in (0, 2):
        files = 3 + (3 if keep == "all" else 1)
        assert sorted(held_ridden[place]) == sorted(held_alone[place])
        assert len(held_alone[place]) == files
        assert held_ridden[place] == held_alone[place], spec.members[place].run_id
        assert ridden[place]["weights"][-1] == "ckpt-0000000096.pt"
    assert held_ridden[1] != held_alone[1]

    assert all(index.shape == (3, 16) for index in updates_ridden)
    copies = np.ones(3, dtype=np.int64)
    for place, member in enumerate(spec.members):
        stream = train._batches(copies, 16, np.random.default_rng(member.order_seed))
        own = [next(stream).tolist() for _ in range(11)]
        assert [index[place].tolist() for index in updates_ridden] == own, member.run_id
    assert updates_ridden[0][0].tolist() != updates_ridden[0][1].tolist()


def _spy_on_retrace(monkeypatch) -> list[tuple[int, int, float]]:
    """Record every call of the retrace check on the real path: the member's position, the
    examples seen at the checkpoint, and the loss it was handed. A call that returns passed."""
    from lexlearn import train

    seen: list[tuple[int, int, float]] = []
    retrace = train._retrace

    def spy(spec, position, record, examples, loss, device, compiled):
        seen.append((position, examples, loss))
        return retrace(spec, position, record, examples, loss, device, compiled)

    monkeypatch.setattr(train, "_retrace", spy)
    return seen


@pytest.mark.bridge
def test_a_member_trained_again_gets_its_first_record_and_its_mates_are_not_touched(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a differential against the same stack's first training, exact, the files on
    disk with their times, and a spy on the retrace check. Dropout is on and the training
    steps are real; the verdicts are planted.

    Three members under a plan of 96 examples. The members at places 1 and 3 end there. The
    one at place 2 reads its last word at 160 examples and ends there. Every checkpoint's
    weights are kept.

    First the record of the member at place 3 is deleted, and the rest of its directory
    left, with a stale weights file planted beside the others: what an interrupted member
    leaves. The stack is trained again. It must train as the stack of three it was, from its
    first update, for the 6 updates that member needs, with the two standing members riding
    along. The new record must be the first one in every key but its wall time, the losses
    among them, and the directory must hold the bytes it held. Had the member trained in
    any other stack, its dropout masks and so its losses would be others.

    Its mates stand: every file of theirs keeps its bytes and its time, they are never
    scored, and the retrace check ran for each of them at each of the three checkpoints and
    was handed the very loss their record holds.

    Then the whole directory of the slow member, at place 2, is removed. This time the
    stack trains 10 updates. The two quick members stand and are checked at their three
    checkpoints. At the three after those their records hold nothing: the check is called
    and has nothing to compare. The slow member's new record and files are the first ones.

    Catches: the stack shrunk to the members owed training, so that the one missing member
    trains alone."""
    import shutil

    from lexlearn import design, readout

    cfg = _in_threes(_planned(smoke_config, 96, 1024), {"checkpoints": {"keep_weights": "all"}})
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: READS_AT_THE_SIXTH, third: READS_BY_THE_THIRD}

    def train_with(curves: dict) -> tuple[list[dict], list[int]]:
        score, scored = _scripted_members(curves)
        monkeypatch.setattr(readout, "score_words", score)
        return _train_stack(spec, cfg, table, tokenizer), scored

    records, _ = train_with(planted)
    assert [record["examples_seen"] for record in records] == [96, 160, 96]
    held = [_contents(paths.run_dir(run_id)) for run_id in ids]
    retraced = _spy_on_retrace(monkeypatch)
    taken = _spy_on_stack_batches(monkeypatch)

    def others(owed: str) -> dict:
        """Every file under the runs directory that is not the member's owed training."""
        return {name: file for name, file in _files(runs_dir).items() if not name.startswith(owed)}

    paths.run_record(ids[2]).unlink()
    stale = paths.run_weights_dir(ids[2]) / "ckpt-9999999999.pt"
    stale.write_bytes(b"left by a longer attempt")
    before = others(ids[2])
    again, scored = train_with({first: [], second: [], third: READS_BY_THE_THIRD})
    assert not stale.exists(), "the leftovers of the member owed training were not cleared"
    assert again[2]["loss"] == records[2]["loss"]
    assert _but(again[2], "wall_seconds") == _but(records[2], "wall_seconds")
    assert _contents(paths.run_dir(ids[2])) == held[2]
    assert others(ids[2]) == before, "training a member again touched a mate's files"
    assert scored == [third] * 3 and len(taken) == 6
    assert retraced == [
        (place, examples, records[place]["loss"][at])
        for at, examples in enumerate(GRID[:3])
        for place in (0, 1)
    ]

    shutil.rmtree(paths.run_dir(ids[1]))
    before = others(ids[1])
    retraced.clear()
    taken.clear()
    again, scored = train_with({first: [], second: READS_AT_THE_SIXTH, third: []})
    assert again[1]["loss"] == records[1]["loss"]
    assert _but(again[1], "wall_seconds") == _but(records[1], "wall_seconds")
    assert _contents(paths.run_dir(ids[1])) == held[1]
    assert others(ids[1]) == before, "training a member again touched a mate's files"
    assert scored == [second] * 6 and len(taken) == 10
    assert [(place, examples) for place, examples, _ in retraced] == [
        (place, examples) for examples in GRID[:6] for place in (0, 2)
    ]
    assert retraced[:6] == [
        (place, examples, records[place]["loss"][at])
        for at, examples in enumerate(GRID[:3])
        for place in (0, 2)
    ]


def _rewrite(run_id: str, changes: dict) -> dict:
    """Write `changes` over a run's `run.json`, in the form the trainer writes it. Returns
    the record as it was."""
    record = paths.run_record(run_id)
    was = json.loads(record.read_text(encoding="utf-8"))
    record.write_text(json.dumps(was | changes, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return was


@pytest.mark.bridge
def test_a_recorded_loss_altered_in_its_last_digit_is_refused(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a planted difference, the smallest a float64 can carry, and the files on disk
    before and after. Dropout is on and the training steps are real; the verdicts are
    planted.

    A stack of three is trained, with every checkpoint's weights kept. The directory of the
    member at place 3 is then removed, so the stack is owed training and its two mates ride
    along under the retrace check.

    One recorded loss of the member at place 1 is moved to the next float64 above it, at its
    first checkpoint. The call must stop with an error that names the stack, the member,
    its place and the checkpoint, holds both losses in full, says that the device, the
    thread count, the deterministic setting, compiling and the build of torch are those of
    the record, and says that
    `force` trains the whole stack again. The stack is not among the conditions: a record
    made in another stack is refused by its fingerprint before any update. Nothing on disk
    has changed: no file has other
    bytes or another time and none is new. The directory of the member owed training is
    there again and holds no file.

    The same record is then also made to say it was trained at six more threads and with
    deterministic algorithms off. The error must name those two as what changed, and not
    the device.

    Then the first record is put back, and a loss of the member at place 2 is moved at its
    SECOND checkpoint, 80 examples. The error names that member and that checkpoint. By
    then the stack has passed one checkpoint: the member owed training has that
    checkpoint's weights and no record, and no file of a standing member has changed.

    The controls. With `force` the same call trains every member again, the standing ones
    too: a marker planted in each member's directory is gone, and the records are the first
    training's, the moved loss replaced. And the test above is the same call with nothing
    moved, which passes the check.

    Catches: a stack that trains its missing member without checking the standing ones."""
    import shutil

    import torch

    from lexlearn import design, readout, train

    cfg = _in_threes(_planned(smoke_config, 96, 1024), {"checkpoints": {"keep_weights": "all"}})
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: READS_AT_THE_SIXTH, third: READS_BY_THE_THIRD}

    def script() -> None:
        monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])

    script()
    records = _train_stack(spec, cfg, table, tokenizer)
    shutil.rmtree(paths.run_dir(ids[2]))

    true = records[0]["loss"][0]
    moved = math.nextafter(true, math.inf)
    assert moved != true and repr(moved) != repr(true)
    _rewrite(ids[0], {"loss": [moved, *records[0]["loss"][1:]]})
    before = _files(runs_dir)
    script()
    with pytest.raises(LexlearnError) as caught:
        train.train_stack(spec, cfg, table, tokenizer)
    message = str(caught.value)
    assert f"stack tiny_a-k01: member {ids[0]}, at place 1 of 3, does not retrace" in message
    assert "at the checkpoint of 64 examples" in message
    assert f"a mean training loss of {moved!r} there and this training gave {true!r}" in message
    assert "compiling and the build of torch that the record names are the present ones" in (
        message
    )
    assert "stack_id was" not in message and "dropout_seed was" not in message
    assert "with force" in message
    assert _files(runs_dir) == before, "a refused stack changed a file"
    assert paths.run_dir(ids[2]).is_dir() and not list(paths.run_dir(ids[2]).iterdir())

    threads = torch.get_num_threads()
    _rewrite(ids[0], {"threads": threads + 6, "deterministic": False})
    script()
    with pytest.raises(LexlearnError) as caught:
        train.train_stack(spec, cfg, table, tokenizer)
    message = str(caught.value)
    assert f"threads was {threads + 6} and is {threads}; deterministic was False and is True" in (
        message
    )
    assert "device was" not in message and "are the present ones" not in message

    _rewrite(ids[0], records[0])
    later = math.nextafter(records[1]["loss"][1], 0.0)
    _rewrite(ids[1], {"loss": [records[1]["loss"][0], later, *records[1]["loss"][2:]]})
    standing = {
        name: file for name, file in _files(runs_dir).items() if not name.startswith(ids[2])
    }
    script()
    with pytest.raises(LexlearnError) as caught:
        train.train_stack(spec, cfg, table, tokenizer)
    message = str(caught.value)
    assert f"member {ids[1]}, at place 2 of 3, does not retrace" in message
    assert "at the checkpoint of 80 examples" in message
    after = _files(runs_dir)
    assert {name: file for name, file in after.items() if not name.startswith(ids[2])} == standing
    assert sorted(name for name in after if name.startswith(ids[2])) == [
        f"{ids[2]}/weights/ckpt-0000000064.pt"
    ]

    markers = [paths.run_dir(run_id) / "marker" for run_id in ids]
    for marker in markers:
        marker.write_text("planted")
    script()
    forced = _train_stack(spec, cfg, table, tokenizer, force=True)
    assert not any(marker.exists() for marker in markers), "force left a member's files"
    assert [_but(record, "wall_seconds") for record in forced] == [
        _but(record, "wall_seconds") for record in records
    ]
    assert forced[1]["loss"][1] != later


@pytest.mark.bridge
def test_a_run_trained_in_another_stack_is_refused_as_another_run(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: constructed refusals on the real path, the files on disk before and after,
    and the control under the design the runs were trained in. Dropout is on.

    The four seeds of `tiny_a` are trained in two stacks of two, capped at 80 examples. The
    same four seeds are then asked for under designs that lay them out in other stacks: one
    stack of four, and four stacks of one. The runs' own two seeds are what they were, so
    only the stack tells the run asked for from the run on disk. In the stack of four a run
    would be dealt other masks: every run has other mates there, and seeds 3 and 4 have
    another place and another dropout seed as well.

    Each run must be refused as trained under other settings, three ways: by `_finished`,
    asked with the fingerprint the other design gives the run, in a message that names the
    stack among what may have changed; by `train_run`; and by `train_stack` on the other
    design's own stack. No file changes. With `force` the run is trained in the stack asked
    for, and its record then names that stack and carries its fingerprint.

    The control: under the design they were trained in, `_finished` says each run stands.

    Catches: a fingerprint that leaves the stack out, under which a record made in one stack
    stands for the same seeds in another, and a member trained beside it would have had
    another draw of the masks than the record says."""
    from lexlearn import design, train

    cfg = _capped(smoke_config, 80)
    specs = [spec for spec in design.run_specs(cfg) if spec.config == "tiny_a"]
    assert [spec.seed for spec in specs] == [1, 2, 3, 4]
    for spec in specs:
        _train(spec, cfg, words, tokenizer)
    before = _files(runs_dir)
    cap = cfg.extension.max_examples
    for spec in specs:
        assert train._finished(spec, train.expected_fingerprint(spec, cfg, words), cap) is True

    in_one_stack = _overlay(cfg, {"design": {"stacks": 1}})
    for other in (in_one_stack, _in_ones(cfg)):
        assert [spec for spec in design.run_specs(other) if spec.config == "tiny_a"] == specs
        for spec in specs:
            asked = train.expected_fingerprint(spec, other, words)
            refusal = (
                f"run {spec.run_id} is finished.* other settings .* the stack the run trains in"
            )
            with pytest.raises(LexlearnError, match=refusal):
                train._finished(spec, asked, cap)
            with pytest.raises(LexlearnError, match="other settings"):
                train.train_run(spec, other, words, tokenizer)
        with pytest.raises(LexlearnError, match="other settings"):
            train.train_stack(design.stack_specs(other)[0], other, words, tokenizer)
        assert _files(runs_dir) == before, "a refused call changed a file"

    forced = _train(specs[2], in_one_stack, words, tokenizer, force=True)
    assert (forced["stack_id"], forced["stack_position"]) == ("tiny_a-k01", 3)
    assert forced["stack_members"] == [spec.run_id for spec in specs]
    assert forced["dropout_seed"] == TINY_A_DROPOUT[0]
    assert forced["fingerprint"] == train.expected_fingerprint(specs[2], in_one_stack, words)


@pytest.mark.bridge
def test_train_run_on_one_member_trains_its_whole_stack_once(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: the stack written out by hand, a count of updates read by a spy on the
    batches, and the files on disk.

    Six seeds of `tiny_a` in two stacks: seeds 1 to 3 are `tiny_a-k01`. `train_run` is
    called once, for the member in the middle, seed 2, capped at 80 examples. No run trains
    alone, so that one call must train the whole stack. The record handed back is seed 2's.
    All three members have their record, each naming the three in order and its own place.
    Each of the five updates trained three members, by an index of three rows. Seeds 4 to
    6, the other stack, have no directory.

    Then two mates are asked for, seed 3 and seed 1. Each call must hand back that mate's
    record, which the first call left, and train nothing: no further update is taken, and
    no file under the runs directory has other bytes or another time.

    Catches: `train_run` training its one run as a stack of its own."""
    from lexlearn import design, train

    cfg = _in_threes(_capped(smoke_config, 80))
    first, middle, last = design.run_specs(cfg)[:3]
    ids = ["tiny_a-s0001", "tiny_a-s0002", "tiny_a-s0003"]
    assert [spec.run_id for spec in (first, middle, last)] == ids
    taken = _spy_on_stack_batches(monkeypatch)

    record = _train(middle, cfg, words, tokenizer)
    assert (record["run_id"], record["stack_id"], record["stack_position"]) == (
        ids[1],
        "tiny_a-k01",
        2,
    )
    assert [index.shape for index in taken] == [(3, 16)] * 5
    assert sorted(path.name for path in runs_dir.iterdir()) == ids
    for place, run_id in enumerate(ids, start=1):
        mine = json.loads(paths.run_record(run_id).read_text(encoding="utf-8"))
        assert (mine["stack_members"], mine["stack_position"]) == (ids, place), run_id
        assert (mine["status"], mine["checkpoints"]) == ("capped", [64, 80]), run_id

    before = _files(runs_dir)
    for mate in (last, first):
        assert train.train_run(mate, cfg, words, tokenizer) == paths.run_record(mate.run_id)
    assert len(taken) == 5, "a call for a mate took an update"
    assert _files(runs_dir) == before, "a call for a mate wrote a file"


@pytest.mark.bridge
def test_a_capped_member_gets_more_training_in_its_whole_stack_when_the_cap_is_raised(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: hand computation on planted verdicts, a differential against the member's own
    capped record, exact, and the files on disk with their times. Dropout is on and the
    training steps are real; the verdicts are planted.

    Three members under a plan of 96 examples and a cap of 200. The member at place 2 never
    reads `sun`, so it stops at 208 examples as `capped`, and its mates ended at 96. Under
    the same cap a second call trains nothing: every record stands, and the scoring pass
    planted for it would fail on any model.

    The cap is then raised to 1,024, and the same call, with no `force`, gives the capped
    member more training. It cannot train alone. The whole stack trains again from its first
    update, the two mates riding along under the retrace check at every one of the nine
    checkpoints, and none of their files is touched. This time `sun` is planted right at
    the ninth checkpoint, 256 examples, so the member ends there. Its first eight losses
    must be the eight of its capped record, bit for bit: the longer training retraced the
    shorter one and then went on. The cap is no part of the fingerprint, so the two records
    carry the same one, and each says the cap it ran under.

    Catches: the stack shrunk to the members owed training, so that the capped member
    trains alone, on other masks."""
    from lexlearn import design, readout, train

    capped = _in_threes(_planned(smoke_config, 96, 200))
    spec = design.stack_specs(capped)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    quick = {first: READS_AT_ONCE, third: READS_BY_THE_THIRD}

    score, _ = _scripted_members(quick | {second: NEVER_READS})
    monkeypatch.setattr(readout, "score_words", score)
    short = _train_stack(spec, capped, table, tokenizer)
    assert [(record["status"], record["examples_seen"]) for record in short] == [
        ("ended", 96),
        ("capped", 208),
        ("ended", 96),
    ]
    before = _files(runs_dir)
    monkeypatch.setattr(readout, "score_words", _scripted_members({})[0])
    assert train.train_stack(spec, capped, table, tokenizer) == [
        paths.run_record(run_id) for run_id in ids
    ]
    assert _files(runs_dir) == before, "a capped member was trained again without a higher cap"

    raised = _in_threes(_planned(smoke_config, 96, 1024))
    assert design.stack_specs(raised)[0] == spec
    retraced = _spy_on_retrace(monkeypatch)
    late = [[1, 1, int(at >= 8), 0, 1] for at in range(9)]
    score, scored = _scripted_members({first: [], second: late, third: []})
    monkeypatch.setattr(readout, "score_words", score)
    longer = _train_stack(spec, raised, table, tokenizer)

    assert scored == [second] * 9
    assert (longer[1]["status"], longer[1]["checkpoints"]) == ("ended", GRID)
    assert longer[1]["loss"][:8] == short[1]["loss"]
    assert longer[1]["core_read_at"] == 256
    assert longer[1]["fingerprint"] == short[1]["fingerprint"]
    assert (short[1]["max_examples"], longer[1]["max_examples"]) == (200, 1024)
    after = _files(runs_dir)
    for run_id in (ids[0], ids[2]):
        mine = {name: file for name, file in after.items() if name.startswith(run_id)}
        assert mine == {name: file for name, file in before.items() if name.startswith(run_id)}
    assert [(place, examples) for place, examples, _ in retraced] == [
        (place, examples) for examples in GRID for place in (0, 2)
    ]
    assert [longer[0], longer[2]] == [short[0], short[2]]


# --------------------------------------------------------------------------
# A member whose training fails
# --------------------------------------------------------------------------

#: The weight a planted failure writes not-a-number into. The print-to-sound pass reads it
#: for every word, so the member's next loss is not finite whatever its batch holds.
POISONED = "global_embedding"


def _blow_up(monkeypatch, init_seed: int, update: int, what: str = "the weights") -> None:
    """Make one member's training fail, on the real path, in every stack built from here on.

    The member is the one of starting seed `init_seed`. `update` counts the updates of its
    stack from 1. What fails is one of two things.

    * `"the weights"`: when update `update` has been taken, every entry of the member's row
      of one weight (`POISONED`) is set to not-a-number. The loss that update was taken
      from was finite, so the member's flag (`Stacked.bad`) is still off. Update
      `update + 1` is the first with a loss that is not finite, and it sets the flag.
    * `"the loss"`: the loss update `update` is taken from is made infinite for the member,
      where the stacked model works its members' losses out (`stack.member_losses`):
      infinity is added to it. A constant added to a loss changes no gradient, so the
      update moves every weight as it would have. The flag is set and the weights stay
      finite.

    The stacked model is replaced by a subclass of itself that counts its own updates, so a
    stack trained again fails at the same update. The trainer looks `Stacked` up in its
    module at every call, and the stacked model looks `member_losses` up in its own at
    every update, so the stand-ins set here are what they call.
    """
    import torch

    from lexlearn import stack

    assert what in {"the weights", "the loss"}
    real_losses = stack.member_losses
    in_flight = {"victim": None, "update": 0}  # of the stacked model whose update is running

    class Failing(stack.Stacked):
        def __init__(self, learner, init_seeds, *arguments, **options) -> None:
            super().__init__(learner, init_seeds, *arguments, **options)
            seeds = list(init_seeds)
            self.victim = seeds.index(init_seed) if init_seed in seeds else None
            self.taken = 0

        def step(self, index, lr):
            self.taken += 1
            in_flight.update(victim=self.victim, update=self.taken)
            loss = super().step(index, lr)
            if what == "the weights" and self.victim is not None and self.taken == update:
                with torch.no_grad():
                    self.params[POISONED][self.victim].fill_(float("nan"))
            return loss

    def member_losses(logits, targets, pad):
        loss = real_losses(logits, targets, pad)
        if what == "the loss" and in_flight["victim"] is not None and in_flight["update"] == update:
            added = torch.zeros_like(loss)
            added[in_flight["victim"]] = float("inf")
            loss = loss + added
        return loss

    monkeypatch.setattr(stack, "Stacked", Failing)
    monkeypatch.setattr(stack, "member_losses", member_losses)


def _spy_on_diverged(monkeypatch) -> list[list[bool]]:
    """Record, on the real path, what the trainer was told at each checkpoint about whose
    training had failed (`train._diverged`): one list a checkpoint, one answer a member."""
    from lexlearn import train

    told: list[list[bool]] = []
    diverged = train._diverged

    def spy(engine):
        told.append(diverged(engine))
        return told[-1]

    monkeypatch.setattr(train, "_diverged", spy)
    return told


def _strict(text: str) -> dict:
    """`text` read as JSON by a reader that takes nothing but JSON. Python's own reader
    also takes the bare tokens `NaN`, `Infinity` and `-Infinity`, which are not JSON: here
    each of them is an error."""

    def refuse(token: str):
        raise ValueError(f"the bare token {token} is not JSON")

    return json.loads(text, parse_constant=refuse)


def _finite(path: Path) -> bool:
    """Whether every weight of the saved model at `path` is a finite number."""
    import torch

    from lexlearn import bridge

    model = bridge.load_weights(path, "cpu")
    return all(bool(torch.isfinite(weight).all()) for weight in model.parameters())


@pytest.mark.smoke
@pytest.mark.bridge
def test_a_member_whose_training_blows_up_closes_as_diverged_and_no_mate_is_moved(
    trained_stack, runs_dir, words, tokenizer, monkeypatch, caplog
) -> None:
    """Oracle: a differential against `trained_stack`, the same stack trained clean earlier
    in this process in another directory, exact, byte for byte, and the grid by hand.
    Dropout is on, and every update and every scoring pass is real.

    The stack of three is trained again, and this time the training of the member at place
    2 fails part way: when update 160 has been taken, its row of one weight is set to
    not-a-number (`_blow_up`). Update 161 is the first with a loss that is not finite. The
    next checkpoint is the 23rd, at update 181 and 2,896 examples. By then the member has
    begun to read: trained clean, it reads a word right at its 21st checkpoint, two at its
    22nd and four at its 23rd.

    That member must close there, as `diverged`: not ended, with no `core_read_at`, 23
    checkpoints, 23 losses and 23 weights files. Up to its 22nd checkpoint its training was
    the clean one, so its first 22 losses, its first 22 rows of verdicts and its first 22
    weights files must be the clean stack's, exactly. Its 23rd loss is the mean over a
    stretch that holds a loss that is not finite, and is recorded as null. Its 23rd row was
    scored on weights that are not numbers and reads no word right, where the clean
    training reads four, and the file saved there holds weights that are not finite: both
    are kept as they came.

    Each mate must leave what it leaves in the clean stack: 27 files, the record equal in
    every key but its wall time and its folder, the trajectory and all 24 weights files
    equal as bytes, the sidecar equal but for its timestamp. Each trains on to the cap,
    one checkpoint past the failed member's close, and is `capped` at 3,440 examples.

    The trainer says so as it happens: one warning, naming the member.

    The comparison can fail: the failed member's own files are not the clean stack's.

    Catches: the failure never asked about, so that the member trains on to the cap and is
    recorded as capped; and the failure of one member read as the failure of all, so that
    its mates close as diverged beside it."""
    import logging

    spec, cfg = trained_stack.spec, trained_stack.cfg
    ids = [member.run_id for member in spec.members]
    _blow_up(monkeypatch, spec.members[1].init_seed, 160)
    with caplog.at_level(logging.WARNING, logger="lexlearn.train"):
        records = _train_stack(spec, cfg, words, tokenizer)
    failed, clean = records[1], trained_stack.records[1]

    assert (failed["status"], failed["ended"], failed["core_read_at"]) == ("diverged", False, None)
    assert (failed["examples_seen"], failed["n_checkpoints"]) == (181 * 16, 23)
    assert clean["checkpoints"][22] == 2896 and clean["checkpoints"][21] < 160 * 16
    assert failed["checkpoints"] == clean["checkpoints"][:23]
    assert failed["loss"][:22] == clean["loss"][:22]
    assert all(type(loss) is float and math.isfinite(loss) for loss in failed["loss"][:22])
    assert failed["loss"][22] is None and len(failed["loss"]) == 23
    got = _verdicts(_trajectory(ids[1]), CORE + HOLDOUT)
    then = _verdicts(trained_stack.trajectories[1], CORE + HOLDOUT)
    assert got.shape == (23, 40) and got[:22].tolist() == then[:22].tolist()
    assert then.sum(axis=1).tolist()[20:23] == [1, 2, 4]
    assert not got[22].any(), "weights that are not numbers read a word right"
    assert failed["weights"] == clean["weights"][:23]
    mine, theirs = paths.run_weights_dir(ids[1]), trained_stack.runs_dir / ids[1] / "weights"
    assert sorted(path.name for path in mine.iterdir()) == failed["weights"]
    for name in failed["weights"][:22]:
        assert (mine / name).read_bytes() == (theirs / name).read_bytes(), name
    assert _finite(theirs / failed["weights"][22]) and not _finite(mine / failed["weights"][22])
    assert math.isfinite(failed["holdout_accuracy"]) and type(failed["n_forgotten"]) is int

    for place in (0, 2):
        record, was = records[place], trained_stack.records[place]
        held = _contents(paths.run_dir(ids[place]))
        clean_files = _contents(trained_stack.runs_dir / ids[place])
        assert (record["status"], record["examples_seen"]) == ("capped", 3440), ids[place]
        assert sorted(held) == sorted(clean_files) and len(held) == 3 + 24
        assert _but(record, "wall_seconds", "weights_dir") == _but(
            was, "wall_seconds", "weights_dir"
        )
        for name in held:
            if name != "run.json":
                assert held[name] == clean_files[name], f"{ids[place]}/{name}"
    assert _contents(paths.run_dir(ids[1])) != _contents(trained_stack.runs_dir / ids[1])

    said = [entry.getMessage() for entry in caplog.records if entry.name == "lexlearn.train"]
    assert len(said) == 1 and said[0].startswith(f"{ids[1]}: diverged. By 2896 examples")


def _says_ended(record: dict, rows: list[list[int]]) -> bool:
    """Whether planted verdicts `rows` say a run had ended at its record's last checkpoint,
    by the ending rule itself and not by the trainer: its plan trained and every core word
    read. The core words are the first three columns of the planted rows."""
    from lexlearn import acquisition

    core = np.array(rows[: record["n_checkpoints"]], dtype=bool)[:, : len(FEW_CORE)]
    plan = record["schedule"]["plan_examples"]
    return acquisition.has_ended(core, record["examples_seen"], plan)


@pytest.mark.bridge
@pytest.mark.parametrize(
    ("what", "update", "loss_is_null", "weights_stay_finite"),
    [
        ("the weights", 9, True, False),
        ("the loss", 9, True, True),
        ("the weights", 10, False, False),
    ],
    ids=["the_loss_and_the_weights", "the_loss_alone", "the_weights_alone"],
)
def test_a_member_is_diverged_by_its_loss_or_by_its_weights_whatever_its_verdicts_say(
    what: str,
    update: int,
    loss_is_null: bool,
    weights_stay_finite: bool,
    runs_dir,
    smoke_config,
    tokenizer,
    monkeypatch,
) -> None:
    """Oracle: a differential against the same stack trained clean, exact, with one thing
    varied, and the grid by hand in `GRID`. Dropout is on and the updates are real; the
    verdicts are planted.

    Three members under a plan of 160 examples, the sixth checkpoint, which update 10
    reaches. Every member has read its core words by the third checkpoint, so trained clean
    all three end at 160. The stack is then trained again with `force`, and the training of
    the member at place 2 fails one of three ways (`_blow_up`), each of which has gone
    wrong by that sixth checkpoint and by no earlier one:

    * the loss and the weights: its weights are not numbers once update 9 is taken, so the
      loss of update 10 is not finite. The flag is set and the weights are not finite;
    * the loss alone: the loss of update 9 is infinite and its weights stay finite. The
      flag alone says so. Its final weights are then the clean training's, byte for byte;
    * the weights alone: its weights are not numbers once update 10 is taken, the last
      update before the checkpoint. No loss was anything but finite, so the flag is off
      and its sixth loss is the clean training's. Only the weights say so. This is the
      order a real blow-up was measured to take in 6 of 48 (`train._diverged`).

    In every case its planted verdicts say it has ended: at 160 examples the plan is
    trained and every core word was read. It must close there as `diverged` all the same,
    with no `core_read_at`, and the trainer must have been told of no failure at the five
    checkpoints before and of that member's alone at the sixth. Its last loss is null where
    a loss failed and the clean one where only the weights did. Its five losses before are
    the clean training's.

    Its mates end at 160 and leave what they left in the clean training, byte for byte.

    Catches: the ending rule asked before the failure, so that a member whose verdicts say
    it ended is recorded as `ended` on weights that mean nothing (all three); a failure read
    off the weights alone (the second); a failure read off the flag alone (the third)."""
    from lexlearn import design, readout

    cfg = _in_threes(_planned(smoke_config, 160, 1024))
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: READS_BY_THE_SECOND, third: READS_BY_THE_THIRD}

    def train_once(**options) -> tuple[list[dict], list[dict]]:
        monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])
        records = _train_stack(spec, cfg, table, tokenizer, **options)
        return records, [_contents(paths.run_dir(run_id)) for run_id in ids]

    clean, held_clean = train_once()
    assert [(record["status"], record["checkpoints"]) for record in clean] == [
        ("ended", GRID[:6])
    ] * 3
    _blow_up(monkeypatch, second, update, what)
    told = _spy_on_diverged(monkeypatch)
    records, held = train_once(force=True)

    failed = records[1]
    assert (failed["status"], failed["ended"], failed["core_read_at"]) == ("diverged", False, None)
    assert failed["checkpoints"] == GRID[:6] and failed["examples_seen"] == 160
    assert told == [[False, False, False]] * 5 + [[False, True, False]]
    assert failed["loss"][:5] == clean[1]["loss"][:5]
    assert failed["loss"][5] == (None if loss_is_null else clean[1]["loss"][5])
    assert _says_ended(failed, planted[second]), "its verdicts do not say it ended"
    last = paths.run_weights_dir(ids[1]) / "ckpt-0000000160.pt"
    assert failed["weights"] == [last.name] and _finite(last) is weights_stay_finite
    if weights_stay_finite:
        assert held[1][f"weights/{last.name}"] == held_clean[1][f"weights/{last.name}"]
    for place in (0, 2):
        assert records[place]["status"] == "ended"
        assert held[place] == held_clean[place], ids[place]


@pytest.mark.bridge
def test_a_member_that_ended_before_its_training_failed_keeps_its_record(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a differential against the same stack trained clean, exact, byte for byte,
    and a spy on what the trainer was told. Dropout is on and the updates are real; the
    verdicts are planted.

    Three members under a plan of 96 examples. The members at places 1 and 3 end there,
    after update 6. The member at place 2 reads its last word at 160 examples, so the stack
    takes 10 updates and its mates ride along for the last 4, closed. Trained clean, that
    is the record of each.

    The stack is trained again with `force`, and this time the weights of the member at
    place 3 are set to not-a-number once update 7 is taken: after its close, while it rides
    as a passenger. The trainer is told so at each of the three checkpoints that follow.
    The member's record must still be the `ended` one, and its directory must hold what it
    held: a passenger is not looked at. Its mates, the one still training included, leave
    what they left too.

    Catches: a closed member's failure looked at, and its record written again as
    diverged."""
    from lexlearn import design, readout

    cfg = _in_threes(_planned(smoke_config, 96, 1024), {"checkpoints": {"keep_weights": "all"}})
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: READS_AT_THE_SIXTH, third: READS_BY_THE_THIRD}

    def train_once(**options) -> tuple[list[dict], list[dict]]:
        monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])
        records = _train_stack(spec, cfg, table, tokenizer, **options)
        return records, [_contents(paths.run_dir(run_id)) for run_id in ids]

    clean, held_clean = train_once()
    assert [(record["status"], record["examples_seen"]) for record in clean] == [
        ("ended", 96),
        ("ended", 160),
        ("ended", 96),
    ]
    _blow_up(monkeypatch, third, 7)
    told = _spy_on_diverged(monkeypatch)
    records, held = train_once(force=True)

    assert told == [[False, False, False]] * 3 + [[False, False, True]] * 3
    assert (records[2]["status"], records[2]["ended"], records[2]["core_read_at"]) == (
        "ended",
        True,
        96,
    )
    for place, run_id in enumerate(ids):
        assert _but(records[place], "wall_seconds") == _but(clean[place], "wall_seconds"), run_id
        assert held[place] == held_clean[place], run_id
    assert all(_finite(path) for path in sorted(paths.run_weights_dir(ids[2]).iterdir()))


@pytest.mark.bridge
def test_a_diverged_record_stands_under_a_second_call_and_under_any_cap(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: the files on disk with their times, a count of updates read by a spy on the
    batches, and a contrast with one word of the record changed. Dropout is on and the
    updates are real; the verdicts are planted.

    Three members under a plan of 96 examples and a cap of 200. The training of the member
    at place 2 fails within the first four updates, so it closes as `diverged` at the first
    checkpoint, 64 examples. It had `sun` unread. Its mates end at 96.

    More training cannot help that member: the same seeds blow up again at the same update.
    So its record stands. A second call under the same cap trains nothing, though that cap
    already lies past the 64 examples the member saw, and so does a call under a cap of
    1,024: no update is taken, no model is scored, and no file under the runs directory has
    other bytes or another time. `_finished` says the record stands under every cap, and
    the preflight, which tries the device on the stacks owed training, finds none.

    The contrast shows the cap is what the answer turns on. The same record with its status
    rewritten as `capped` is owed training under the higher cap, and stands under the one
    it stopped at.

    Catches: a diverged record counted as owed training once the cap passes the examples it
    saw, like a capped one, so that every call trains its whole stack again."""
    from lexlearn import design, readout, train

    cfg = _in_threes(_planned(smoke_config, 96, 200))
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: NEVER_READS, third: READS_BY_THE_THIRD}
    monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])
    _blow_up(monkeypatch, second, 2)
    records = _train_stack(spec, cfg, table, tokenizer)
    assert [(record["status"], record["examples_seen"]) for record in records] == [
        ("ended", 96),
        ("diverged", 64),
        ("ended", 96),
    ]

    raised = _in_threes(_planned(smoke_config, 96, 1024))
    assert design.stack_specs(raised)[0] == spec
    before = _files(runs_dir)
    taken = _spy_on_stack_batches(monkeypatch)
    score, scored = _scripted_members(planted)
    monkeypatch.setattr(readout, "score_words", score)
    for under in (cfg, raised):
        assert train.train_stack(spec, under, table, tokenizer) == [
            paths.run_record(run_id) for run_id in ids
        ]
        assert taken == [], "a stack whose records all stand took an update"
        assert scored == [], "a stack whose records all stand scored a member"
        assert _files(runs_dir) == before, "a diverged member's stack was trained again"
        assert train.preflight([spec], under, table, tokenizer) == []

    fingerprint = records[1]["fingerprint"]
    for cap in (200, 1024, 2**40):
        assert train._finished(spec.members[1], fingerprint, cap) is True
    _rewrite(ids[1], {"status": "capped"})
    assert train._finished(spec.members[1], fingerprint, 64) is True
    assert train._finished(spec.members[1], fingerprint, 1024) is False


@pytest.mark.bridge
def test_a_diverged_run_goes_from_the_trainer_to_the_refusal_of_the_array(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: the three hops on the real path, each read from what the hop before it wrote:
    the trainer's `run.json` and trajectory, the two tables `acquisition.collect` makes of
    them, and the refusal of `variance.load_array`. Dropout is on and the updates are
    real; the verdicts are planted.

    One member of three diverges at the first checkpoint and its mates end at 96 examples.
    Nothing here is written by hand. `collect` must read all three run directories and
    give the `runs` table the word each record holds for how the run stopped, with the
    diverged run's `ended` false and its `core_read_at` null, and keep its rows in the
    `acquisition` table, one a core word. The array must then be refused in the diverged
    run's name, with the instruction to retune the schedule, and not to raise the cap.

    Catches: a status the trainer writes that the tables do not carry, so that the
    refusal cannot tell a run that failed from a run that needs more training."""
    from lexlearn import acquisition, design, readout, schemas, variance

    cfg = _in_threes(_planned(smoke_config, 96, 1024))
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_ONCE, second: NEVER_READS, third: READS_BY_THE_THIRD}
    monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])
    _blow_up(monkeypatch, second, 2)
    _train_stack(spec, cfg, table, tokenizer)

    rows = design.build_design(cfg)
    reduced, runs = acquisition.collect(rows[rows["run_id"].isin(ids)], table)
    schemas.validate(runs, "runs")
    assert runs["run_id"].tolist() == ids
    assert runs["status"].tolist() == ["ended", "diverged", "ended"]
    assert runs["ended"].tolist() == [True, False, True]
    assert runs["core_read_at"].isna().tolist() == [False, True, False]
    assert runs["examples_seen"].tolist() == [96, 64, 96]
    assert reduced["run_id"].tolist() == [run_id for run_id in ids for _ in FEW_CORE]

    with pytest.raises(LexlearnError, match=f"^1 of 3 runs diverged: {ids[1]}\\. ") as caught:
        variance.load_array(reduced, runs, "log2")
    assert "Retune the learning schedule" in str(caught.value)
    assert "extension.max_examples" not in str(caught.value)


@pytest.mark.bridge
def test_each_runs_stack_goes_from_the_trainer_to_the_array_as_the_design_has_it(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: the `design` table and the layout written out by hand, against three hops on
    the real path, each read from what the hop before it wrote: the trainer's `run.json`,
    the `runs` table `acquisition.collect` makes of the records, and the `stacks` of the
    array `variance.load_array` builds. Dropout is on and the updates are real; the verdicts
    are planted.

    Six seeds of `tiny_a` in two stacks of three, so the members of a stack are not as many
    as the stacks. Both stacks train. The members of the first read every core word at the
    first checkpoint, and those of the second read `cat` at the second and `sun` at the
    third, so all six end at 96 examples and the two stacks differ by known amounts.

    * Every run's `stack_id` in the `runs` table is the id its own record holds, and that is
      the design's: `tiny_a-k01` for seeds 1 to 3 and `tiny_a-k02` for seeds 4 to 6, which
      is the design's `stack` column put in the id's form.
    * The array's `stacks` are that column seed by seed, `1 1 1 2 2 2`, with the rows of
      both tables shuffled first.
    * One stack against the other is then known by hand. A word read at once has the point
      `log2(64) = 6`. `cat` in the second stack flips between 64 and 80 examples, and `sun`
      between 80 and 96, each landing midway on the log2 scale. So half the difference of
      the stack means is `(6 - log2(80)) / 4` for `cat`, 0 for `dog` and
      `(12 - log2(80) - log2(96)) / 4` for `sun`.

    Catches: a record that names another stack than the one its run trained in, and a
    `runs` table whose stack is not read from the run's own record."""
    from lexlearn import acquisition, design, readout, schemas, variance

    cfg = _in_threes(_planned(smoke_config, 96, 1024))
    first, second = (spec for spec in design.stack_specs(cfg) if spec.config == "tiny_a")
    assert len(first.members) == len(second.members) == 3
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    planted = {member.init_seed: READS_AT_ONCE for member in first.members}
    planted |= {member.init_seed: READS_BY_THE_THIRD for member in second.members}
    monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])
    records = _train_stack(first, cfg, table, tokenizer) + _train_stack(
        second, cfg, table, tokenizer
    )
    assert [record["status"] for record in records] == ["ended"] * 6

    by_hand = ["tiny_a-k01"] * 3 + ["tiny_a-k02"] * 3
    rows = design.build_design(cfg)
    rows = rows[rows["config"] == "tiny_a"]
    assert rows["seed"].tolist() == [1, 2, 3, 4, 5, 6]
    assert [f"tiny_a-k{stack:02d}" for stack in rows["stack"]] == by_hand
    reduced, runs = acquisition.collect(rows, table)
    schemas.validate(runs, "runs")
    assert runs["stack_id"].tolist() == by_hand == [record["stack_id"] for record in records]

    array = variance.load_array(
        reduced.sample(frac=1.0, random_state=3), runs.sample(frac=1.0, random_state=4), "log2"
    )
    assert array.words == ("cat", "dog", "sun")
    assert array.stacks.tolist() == [rows["stack"].tolist()] == [[1, 1, 1, 2, 2, 2]]
    in_first = array.stacks[0] == 1
    apart = (
        array.values[0][:, in_first].mean(axis=1) - array.values[0][:, ~in_first].mean(axis=1)
    ) / 2
    eighty, ninety_six = math.log2(80), math.log2(96)
    np.testing.assert_allclose(
        apart, [(6 - eighty) / 4, 0.0, (12 - eighty - ninety_six) / 4], rtol=0, atol=1e-12
    )


@pytest.mark.bridge
def test_force_trains_a_diverged_members_stack_again_and_gives_the_same_record(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a differential against the same stack's first training, exact, byte for
    byte, the design's own seeds, and a count of updates read by a spy on the batches.
    Dropout is on and the updates are real; the verdicts are planted.

    Three members under a plan of 96 examples, every checkpoint's weights kept. The member
    at place 1 reads its last word at 160 examples and the one at place 3 ends at 96. The
    training of the member at place 2 fails once update 9 is taken, so it closes as
    `diverged` at the sixth checkpoint, 160 examples, on five finite losses and a null.

    `force` is what trains a diverged member again, and it trains the whole stack: all
    three members take the 10 updates, by an index of three rows, and a marker planted in
    each member's directory is gone. The failure is planted the same way, at the same
    update. Every member must then leave what it left the first time, the diverged member
    too: the same record in every key but its wall time, and the same bytes in every file.
    So it is the same run that failed, under its own two seeds, which the record and every
    weights file still name. A failure that follows from the seeds and the schedule comes
    back; nothing here is a second draw.

    Catches: a member whose training failed trained again on another seed, in the place of
    the run that failed."""
    from lexlearn import bridge, design, readout

    cfg = _in_threes(_planned(smoke_config, 96, 1024), {"checkpoints": {"keep_weights": "all"}})
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_THE_SIXTH, second: NEVER_READS, third: READS_BY_THE_THIRD}
    _blow_up(monkeypatch, second, 9)

    def train_once(**options) -> tuple[list[dict], list[dict]]:
        monkeypatch.setattr(readout, "score_words", _scripted_members(planted)[0])
        records = _train_stack(spec, cfg, table, tokenizer, **options)
        return records, [_contents(paths.run_dir(run_id)) for run_id in ids]

    records, held = train_once()
    assert [(record["status"], record["checkpoints"]) for record in records] == [
        ("ended", GRID[:6]),
        ("diverged", GRID[:6]),
        ("ended", GRID[:3]),
    ]
    assert records[1]["loss"][5] is None and None not in records[1]["loss"][:5]

    markers = [paths.run_dir(run_id) / "marker" for run_id in ids]
    for marker in markers:
        marker.write_text("planted")
    taken = _spy_on_stack_batches(monkeypatch)
    forced, held_forced = train_once(force=True)

    assert not any(marker.exists() for marker in markers), "force left a member's files"
    assert [index.shape for index in taken] == [(3, 16)] * 10
    for place, member in enumerate(spec.members):
        assert forced[place]["loss"] == records[place]["loss"], member.run_id
        assert _but(forced[place], "wall_seconds") == _but(records[place], "wall_seconds")
        assert held_forced[place] == held[place], member.run_id
        assert (forced[place]["init_seed"], forced[place]["order_seed"]) == (
            member.init_seed,
            member.order_seed,
        )
        for name in forced[place]["weights"]:
            saved = bridge.load_weights(paths.run_weights_dir(member.run_id) / name, "cpu")
            assert saved.model_config.seed == member.init_seed, f"{member.run_id}/{name}"
    assert forced[1]["status"] == "diverged"


@pytest.mark.bridge
def test_a_diverged_member_that_stands_retraces_and_its_finite_losses_are_held_to_the_bit(
    runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a differential against the same stack's first training, exact; planted
    differences, the smallest a float64 can carry and the largest a loss can; a spy on the
    retrace check; and the files on disk. Dropout is on and the updates are real; the
    verdicts are planted.

    Three members under a plan of 96 examples. The member at place 1 reads its last word
    at 160 examples and ends there. The training of the member at place 2 fails once update
    9 is taken, so it closes as `diverged` at 160 as well, on five finite losses and a null.
    The member at place 3 ends at 96.

    **It retraces.** The directory of the member at place 1 is removed, and the stack trains
    again with the failure planted the same way. The diverged member stands and rides along
    under the retrace check at all six of its checkpoints. At the first five the check is
    handed the very losses its record holds. At the sixth it is handed a loss that is not
    a number, where the record holds null, and passes: the member trained again leaves its
    first record, and no standing file is touched.

    **A finite loss altered in its last digit is refused.** The diverged member's first
    loss is moved to the next float64 above it and the mate's directory removed again. The
    call stops, naming the diverged member, its place, the checkpoint of 64 examples and
    both losses.

    **A null is repeated by nothing finite.** The record is put back and the stack trained
    without the failure, so that the member's sixth loss is a finite number. The call
    stops at the checkpoint of 160 examples and says the record holds null there.

    Then the rule on its own, on a record written here with a number at one checkpoint and
    a null at the next. A null is repeated by not-a-number and by either infinity, and
    refuses a finite loss. A number is repeated by itself, and refuses not-a-number and
    infinity. A checkpoint the record does not list has nothing to compare.

    Catches: a record that holds a null taken as retraced without a look at its finite
    losses; the two losses compared as floats, under which not-a-number equals nothing and
    a diverged member can never stand beside a mate that trains; and a null taken to equal
    any loss."""
    import shutil

    import torch

    from lexlearn import design, readout, stack, train

    cfg = _in_threes(_planned(smoke_config, 96, 1024))
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    planted = {first: READS_AT_THE_SIXTH, second: NEVER_READS, third: READS_BY_THE_THIRD}
    clean_stack, clean_losses = stack.Stacked, stack.member_losses

    def script(curves: dict) -> None:
        monkeypatch.setattr(readout, "score_words", _scripted_members(curves)[0])

    _blow_up(monkeypatch, second, 9)
    script(planted)
    records = _train_stack(spec, cfg, table, tokenizer)
    assert [(record["status"], record["examples_seen"]) for record in records] == [
        ("ended", 160),
        ("diverged", 160),
        ("ended", 96),
    ]
    finite, null = records[1]["loss"][:5], records[1]["loss"][5]
    assert null is None and all(type(loss) is float and math.isfinite(loss) for loss in finite)

    def standing() -> dict:
        """Every file of the two members whose records stand."""
        return {
            name: file for name, file in _files(runs_dir).items() if not name.startswith(ids[0])
        }

    shutil.rmtree(paths.run_dir(ids[0]))
    before = standing()
    retraced = _spy_on_retrace(monkeypatch)
    script({first: READS_AT_THE_SIXTH, second: [], third: []})
    again = _train_stack(spec, cfg, table, tokenizer)
    assert _but(again[0], "wall_seconds") == _but(records[0], "wall_seconds")
    assert standing() == before, "training a mate again touched a standing member's files"
    assert [(place, examples) for place, examples, _ in retraced] == [
        (place, examples) for examples in GRID[:6] for place in (1, 2)
    ]
    handed = [loss for place, _, loss in retraced if place == 1]
    assert handed[:5] == finite and math.isnan(handed[5])

    moved = math.nextafter(finite[0], math.inf)
    assert moved != finite[0]
    _rewrite(ids[1], {"loss": [moved, *finite[1:], None]})
    shutil.rmtree(paths.run_dir(ids[0]))
    before = standing()
    script({first: READS_AT_THE_SIXTH, second: [], third: []})
    with pytest.raises(LexlearnError) as caught:
        train.train_stack(spec, cfg, table, tokenizer)
    message = str(caught.value)
    assert f"stack tiny_a-k01: member {ids[1]}, at place 2 of 3, does not retrace" in message
    assert "at the checkpoint of 64 examples" in message
    assert f"a mean training loss of {moved!r} there and this training gave {finite[0]!r}" in (
        message
    )
    assert standing() == before, "a refused stack changed a standing member's file"

    _rewrite(ids[1], records[1])
    monkeypatch.setattr(stack, "Stacked", clean_stack)
    monkeypatch.setattr(stack, "member_losses", clean_losses)
    script({first: READS_AT_THE_SIXTH, second: [], third: []})
    with pytest.raises(LexlearnError) as caught:
        train.train_stack(spec, cfg, table, tokenizer)
    message = str(caught.value)
    assert f"member {ids[1]}, at place 2 of 3, does not retrace" in message
    assert "at the checkpoint of 160 examples" in message
    assert "a mean training loss of null, which stands for a loss that is not finite, there" in (
        message
    )
    gave = float(re.search(r"this training gave (\S+)\. ", message).group(1))
    assert math.isfinite(gave)
    assert not paths.run_record(ids[0]).exists()

    record = {
        "checkpoints": [64, 80],
        "loss": [1.5, None],
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic": True,
        "compiled": False,
    }
    device = torch.device("cpu")
    for examples, loss in [
        (64, 1.5),
        (80, math.nan),
        (80, math.inf),
        (80, -math.inf),
        (96, 7.0),
        (96, math.nan),
    ]:
        train._retrace(spec, 1, record, examples, loss, device, False)
    for examples, loss in [(64, math.nan), (64, math.inf), (64, 1.25), (80, 1.5), (80, 0.0)]:
        with pytest.raises(LexlearnError, match=f"at the checkpoint of {examples} examples"):
            train._retrace(spec, 1, record, examples, loss, device, False)


@pytest.mark.bridge
@pytest.mark.parametrize("what", ["the weights", "the loss"])
def test_the_record_of_a_diverged_run_is_json_to_a_strict_reader(
    what: str, runs_dir, smoke_config, tokenizer, monkeypatch
) -> None:
    """Oracle: a reader of JSON that takes nothing else (`_strict`), on the bytes of the
    file, and the raise. Dropout is on and the updates are real; the verdicts are planted.

    The training of one member of three fails within the first four updates, by weights
    that are not numbers, which make its mean loss not-a-number, or by a loss that is
    infinite, which makes the mean infinite. Python writes either as a bare token, `NaN`
    or `Infinity`, that is not JSON, and reads it back without complaint, so Python's own
    reader cannot show the fault.

    The member's `run.json` must be read by the strict reader, to the record the trainer
    handed back: every key of a run's record, key-sorted, `status` `diverged`, `ended`
    false, `core_read_at` null, and one loss, null. No bare token is in the file. Its
    mates' records hold a number for every loss.

    The writer itself must refuse a float that is not finite wherever it sits in a record,
    before it writes anything: no file and no part of one is left.

    Catches: a loss that is not finite written as Python spells it."""
    from lexlearn import design, readout, train

    cfg = _in_threes(_planned(smoke_config, 96, 1024))
    spec = design.stack_specs(cfg)[0]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ids = [member.run_id for member in spec.members]
    first, second, third = (member.init_seed for member in spec.members)
    score, _ = _scripted_members(
        {first: READS_AT_ONCE, second: NEVER_READS, third: READS_BY_THE_THIRD}
    )
    monkeypatch.setattr(readout, "score_words", score)
    _blow_up(monkeypatch, second, 2, what)
    records = _train_stack(spec, cfg, table, tokenizer)

    text = paths.run_record(ids[1]).read_text(encoding="utf-8")
    read = _strict(text)
    assert read == records[1] and list(read) == sorted(RECORD_KEYS)
    assert (read["status"], read["ended"], read["core_read_at"]) == ("diverged", False, None)
    assert (read["checkpoints"], read["loss"]) == ([64], [None])
    assert not re.search(r"\b(NaN|Infinity)\b", text)
    for place in (0, 2):
        mate = _strict(paths.run_record(ids[place]).read_text(encoding="utf-8"))
        assert mate["status"] == "ended" and len(mate["loss"]) == 3
        assert all(type(loss) is float and math.isfinite(loss) for loss in mate["loss"])

    stranger = "tiny_a-s0009"
    paths.run_dir(stranger).mkdir()
    for value in (math.nan, math.inf, -math.inf):
        with pytest.raises(ValueError, match="not JSON compliant"):
            train._write_record(stranger, {"run_id": stranger, "holdout_accuracy": value})
    assert list(paths.run_dir(stranger).iterdir()) == []
    assert train._as_recorded(1.5) == 1.5 and type(train._as_recorded(1.5)) is float
    assert [train._as_recorded(value) for value in (math.nan, math.inf, -math.inf)] == [None] * 3


@pytest.mark.bridge
def test_closing_a_run_under_a_stack_writes_where_it_sat_and_refuses_a_stack_it_is_not_in(
    runs_dir, smoke_config, tokenizer
) -> None:
    """Oracle: the stacks written out by hand, the raise, and the files on disk.

    Three replicates of `tiny_a` are prepared and started over, and closed here on a history
    written by hand. No training step is taken.

    The run at place 2 of stack 1 is first handed to `_close` under stack 2, which holds
    seeds 4 to 6. Its record would name a stack it did not train in, so the call must find
    that out before its first write: `ValueError` naming the run and the stack, and no file
    anywhere under the runs directory.

    Closed under its own stack, the record holds every key of a run's record, and the four
    that say where it trained are the stack's id, the run's place from 1, its mates in order
    and the stack's dropout seed, worked outside the package. No run closes under no stack:
    `trained_in` is asked of every close.

    Catches: the run's place looked up after the trajectory is written, so that a refused
    close leaves files behind."""
    from lexlearn import bridge, design, train

    cfg = _in_threes(smoke_config)
    own, other = design.stack_specs(cfg)[:2]
    assert (own.stack_id, other.stack_id) == ("tiny_a-k01", "tiny_a-k02")
    run = own.members[1]
    table = _table(tokenizer, FEW_CORE, FEW_HOLDOUT)
    ready = train._prepare(own, cfg, table, tokenizer, force=False)
    for member in own.members:
        train._start_over(member.run_id)
    history = {
        "tokenizer": tokenizer,
        "status": "capped",
        "checkpoints": _grid(cfg, 16, 2),
        "losses": [2.0, 1.5],
        "correct": np.array(PLANTED[:2], dtype=bool),
        "weights": [],
        "started": time.perf_counter(),
        "compiled": False,
    }

    model = bridge.build_model(run.learner, tokenizer, run.init_seed)
    with pytest.raises(ValueError, match="run tiny_a-s0002 is no member of stack tiny_a-k02"):
        train._close(run, cfg, ready, model=model, trained_in=other, **history)
    assert _files(runs_dir) == {}, "a close that was refused wrote a file"

    written = train._close(run, cfg, ready, model=model, trained_in=own, **history)
    record = json.loads(written.read_text(encoding="utf-8"))
    assert set(record) == RECORD_KEYS
    assert (record["stack_id"], record["stack_position"]) == ("tiny_a-k01", 2)
    assert record["stack_members"] == ["tiny_a-s0001", "tiny_a-s0002", "tiny_a-s0003"]
    assert record["dropout_seed"] == TINY_A_DROPOUT[0]

    with pytest.raises(TypeError, match="trained_in"):
        train._close(run, cfg, ready, model=model, **history)


@pytest.mark.bridge
@pytest.mark.parametrize("stray", ["a model built", "one number drawn", "the same seed again"])
def test_whatever_moves_torchs_generator_at_a_checkpoint_stops_the_stack(
    stray: str, runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a planted fault on the real path, and the control without it.

    Every dropout mask of every member is dealt from torch's one generator. Inside the
    stack's fourth scoring pass, its first at the checkpoint of 80 examples, something else
    touches that generator, in one of three ways: a model is built, which seeds it from
    that model's starting seed; one number is drawn from it; or it is seeded again from the
    stack's own dropout seed, which puts it back at the start of a stream it had moved
    along. Each would change every member's masks from then on and raise nothing. The call
    must stop at the end of that checkpoint, naming the stack, the generator and the
    checkpoint. The cap is 96 examples, so no member has closed, and none has a record.

    The control is the same call with nothing stray: it trains the stack to its cap.

    Catches: a trainer with no guard on the generator."""
    import torch

    from lexlearn import bridge, design, readout, train

    cfg = _in_threes(_capped(smoke_config, 96))
    spec = design.stack_specs(cfg)[0]
    real, calls = readout.score_words, itertools.count(1)

    def scoring_beside_a_stray(*arguments):
        if next(calls) == 4:
            if stray == "a model built":
                bridge.build_model(spec.members[0].learner, tokenizer, spec.members[0].init_seed)
            elif stray == "one number drawn":
                torch.rand(1)
            else:
                torch.manual_seed(spec.dropout_seed)
        return real(*arguments)

    with monkeypatch.context() as patch:
        patch.setattr(readout, "score_words", scoring_beside_a_stray)
        with pytest.raises(
            LexlearnError,
            match="stack tiny_a-k01: torch's generator moved during the checkpoint at 80 examples",
        ):
            train.train_stack(spec, cfg, words, tokenizer)
    assert next(calls) == 7, "the stack did not stop at the end of the checkpoint it was moved in"
    assert not any(paths.run_record(member.run_id).exists() for member in spec.members)

    records = _train_stack(spec, cfg, words, tokenizer)
    assert [(record["status"], record["examples_seen"]) for record in records] == [
        ("capped", 96)
    ] * 3


@pytest.mark.bridge
def test_one_number_drawn_before_the_first_update_stops_the_stack(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a planted fault on the real path, and the control without it.

    The stacked model seeds torch from the stack's dropout seed as the last thing its
    constructor does, and the masks are dealt from there. Between the constructor and the
    first update the trainer empties the directories of the members owed training. Here
    that step also draws one number from torch's generator. Every mask of every member
    would then be another, from the first update on. The call must stop before any update
    is taken, saying when the generator moved.

    The control is the same call with nothing drawn: it trains the stack.

    Catches: a guard that starts at the first checkpoint and not at the stack's
    construction, and a trainer with no guard."""
    import torch

    from lexlearn import design, stack, train

    cfg = _in_threes(_capped(smoke_config, 80))
    spec = design.stack_specs(cfg)[0]
    start_over, step = train._start_over, stack.Stacked.step
    stepped = []

    def emptied_and_drew(run_id):
        folder = start_over(run_id)
        torch.rand(1)
        return folder

    def counted(self, index, lr):
        stepped.append(lr)
        return step(self, index, lr)

    monkeypatch.setattr(stack.Stacked, "step", counted)
    with monkeypatch.context() as patch:
        patch.setattr(train, "_start_over", emptied_and_drew)
        with pytest.raises(
            LexlearnError,
            match="torch's generator moved between the stack's construction and its first update",
        ):
            train.train_stack(spec, cfg, words, tokenizer)
    assert stepped == [], "an update was taken on a generator that had moved"
    assert _files(runs_dir) == {}

    records = _train_stack(spec, cfg, words, tokenizer)
    assert len(stepped) == 5 and [record["examples_seen"] for record in records] == [80] * 3


def test_on_a_card_the_guard_reads_the_cards_generator_as_well(monkeypatch) -> None:
    """Oracle: planted states, read through a stand-in for `torch.cuda.get_rng_state`. No
    card is used, so this pins which generators the guard reads on a CUDA device and what
    it says of each, and nothing about a card.

    On the CPU the guard reads torch's own generator and never asks for a card's. On a
    CUDA device it reads both, the card's by that device. With neither moved it raises
    nothing. With the card's state changed and torch's own left alone it raises, naming the
    card's generator, how many of its bytes moved and when. With one number drawn from
    torch's own generator it raises on a CUDA device too, naming that one.

    Catches: a guard that never reads the card's generator, and a trainer with no guard."""
    import torch

    from lexlearn import train

    card_state = [torch.arange(8, dtype=torch.uint8)]
    asked = []

    def planted(device):
        asked.append(device)
        return card_state[0].clone()

    monkeypatch.setattr(torch.cuda, "get_rng_state", planted)
    cpu, card = torch.device("cpu"), torch.device("cuda:0")
    assert list(train._generator_states(cpu)) == ["torch's generator"]
    assert asked == []

    then = train._generator_states(card)
    assert list(then) == ["torch's generator", "torch.cuda's generator on cuda:0"]
    assert asked == [card]
    assert torch.equal(then["torch's generator"], torch.get_rng_state())
    train._refuse_a_moved_generator(then, card, "tiny_a-k01", "in this test")

    card_state[0] = card_state[0].flip(0)
    with pytest.raises(
        LexlearnError,
        match=r"stack tiny_a-k01: torch\.cuda's generator on cuda:0 moved in this test\. "
        "8 of the 8 bytes",
    ):
        train._refuse_a_moved_generator(then, card, "tiny_a-k01", "in this test")

    then = train._generator_states(card)
    torch.rand(1)
    with pytest.raises(LexlearnError, match="stack tiny_a-k01: torch's generator moved in"):
        train._refuse_a_moved_generator(then, card, "tiny_a-k01", "in this test")


@pytest.mark.bridge
def test_a_member_in_a_stack_is_the_run_trained_alone_to_rounding_and_not_to_the_bit(
    runs_dir, smoke_config, words, tokenizer, no_dropout, monkeypatch
) -> None:
    """Oracle: a reference implementation, `_reference_losses`: the same run trained alone,
    one model by itself, in a loop written in this file on BRIDGE's model and torch.
    Dropout is off in both, because with it on the two are different draws of the masks and
    only statistics could compare them.

    With dropout off both do the same arithmetic on the same numbers in another order: the
    stack runs every member through one batched pass, and the loop runs one model. So what
    is compared, for each of three members over 19 updates and 10 checkpoints (a cap of 300
    examples):

    * exactly: the batches, row for row, at every update, against the member's own order of
      words as drawn here from its `order` seed; and the checkpoints;
    * within `LOSS_TOL`: the mean training loss at each checkpoint. Measured on this CPU at
      one thread, a member's loss stood at most 8.9e-08 from the loop's. Another order of
      words moved the first loss by 2.6e-03, so the allowance is 11 times the rounding and
      2,600 times under another run. It is for a run this short: one member was 5.4e-03
      from its loop after 215 updates;
    * not at all: the weights and, past these checkpoints, the verdicts. AdamW turns a gap
      of rounding into a step of full size.

    And the two are not the same bits: of the 30 losses some differ. One checkpoint's loss
    can coincide, as 9 of the 30 did when measured, and all 30 coinciding would mean the
    stack had not trained its members its own way.

    The contrast shows the tolerance can tell runs apart: the member at place 1 against the
    loop of place 2 misses at the first checkpoint by far more.

    Catches: every member's batches drawn from the first member's stream."""
    from lexlearn import design

    cfg = _in_threes(_capped(smoke_config, 300))
    spec = design.stack_specs(cfg)[0]
    together = _spy_on_stack_batches(monkeypatch)
    stacked = _train_stack(spec, cfg, words, tokenizer)
    assert len(together) == 19 and all(index.shape == (3, 16) for index in together)

    alone = []
    for place, member in enumerate(spec.members):
        rng = np.random.default_rng(member.order_seed)
        order = np.concatenate([rng.permutation(32) for _pass in range(10)])[: 19 * 16]
        assert [index[place].tolist() for index in together] == order.reshape(19, 16).tolist(), (
            f"{member.run_id} was cut other batches in its stack than its order seed gives"
        )
        alone.append(_reference_losses(member, tokenizer, [0.003] * 19, weight_decay=0.0))

    for mine, theirs in zip(stacked, alone, strict=True):
        assert mine["checkpoints"] == [64, 80, 96, 112, 128, 160, 176, 208, 256, 304]
        assert mine["loss"] == pytest.approx(theirs, abs=LOSS_TOL), mine["run_id"]
        assert mine["loss"][-1] < 0.5 * mine["loss"][0], "nineteen updates did not lower the loss"
    assert [record["loss"] for record in stacked] != alone
    assert abs(stacked[0]["loss"][0] - alone[1][0]) > 100 * LOSS_TOL


@pytest.mark.bridge
def test_a_stack_that_cannot_be_trained_costs_no_member_a_file(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: constructed failures, and the files on disk before and after.

    Every member of the stack was interrupted: a marker in its directory and no record, so
    each is owed training and its directory is the trainer's to empty. Two calls that
    cannot train must each leave every marker where it was. One is refused before anything
    is built, by a word BRIDGE cannot take. The other fails in the stacked model itself,
    the last thing built: its construction is made to raise, as it would on a card with no
    room for the stack. The directories are emptied only once nothing can stop the stack
    from starting.

    The control is the same stack on the table it can train on, with nothing in its way: it
    trains, and the markers go.

    Catches: the directories emptied before the stacked model is built."""
    from lexlearn import design, stack, train

    cfg = _in_threes(_capped(smoke_config, 80))
    spec = design.stack_specs(cfg)[0]
    markers = [paths.run_dir(member.run_id) / "marker" for member in spec.members]
    for marker in markers:
        marker.parent.mkdir()
        marker.write_text("left by a member that was interrupted")
    before = _files(runs_dir)
    assert len(before) == 3

    unreadable = _table(tokenizer, ["cat", "dog"], ["bed"])
    unreadable["word"] = unreadable["word"].replace({"dog": "qwertyuiopzz"})
    with pytest.raises(LexlearnError, match="qwertyuiopzz"):
        train.train_stack(spec, cfg, unreadable, tokenizer)
    assert _files(runs_dir) == before

    def no_room(*arguments, **options):
        raise RuntimeError("out of memory")

    with monkeypatch.context() as patch:
        patch.setattr(stack, "Stacked", no_room)
        with pytest.raises(RuntimeError, match="out of memory"):
            train.train_stack(spec, cfg, words, tokenizer)
    assert _files(runs_dir) == before

    records = _train_stack(spec, cfg, words, tokenizer)
    assert [record["examples_seen"] for record in records] == [80] * 3
    assert not any(marker.exists() for marker in markers)


# --------------------------------------------------------------------------
# A queue of stacks: the device tried first, and its memory handed back
# --------------------------------------------------------------------------


def _note_stacks(monkeypatch) -> list[types.SimpleNamespace]:
    """Record, on the real path, every stacked model that is built, and keep none of them.

    The list fills with one entry a model: the learner's name, the members' starting seeds
    and the dropout seed it was built with, the `compile` it was asked for, the losses of
    each update it took, as lists read off the device, and weak references to the model
    itself (`engine`) and to the first of its stacked weight tensors (`weights`). A weak
    reference does not keep its object, so `entry.engine()` is None once nothing else holds
    the model: that is how a test here asks whether a stack is gone.

    `lexlearn.train` looks `Stacked` up in its module at every build, so the stand-in set
    here is what it builds.
    """
    import weakref

    from lexlearn import stack

    built: list[types.SimpleNamespace] = []

    class Noted(stack.Stacked):
        def __init__(
            self, learner, init_seeds, tokenizer, taught, dropout_seed, schedule, *, compile
        ) -> None:
            super().__init__(
                learner, init_seeds, tokenizer, taught, dropout_seed, schedule, compile=compile
            )
            self._entry = types.SimpleNamespace(
                learner=learner.name,
                init_seeds=list(init_seeds),
                dropout_seed=dropout_seed,
                compile=compile,
                losses=[],
                engine=weakref.ref(self),
                weights=weakref.ref(self.params[next(iter(self.params))]),
            )
            built.append(self._entry)

        def step(self, index, lr):
            loss = super().step(index, lr)
            self._entry.losses.append(loss.tolist())
            return loss

    monkeypatch.setattr(stack, "Stacked", Noted)
    return built


def _alive(built: list[types.SimpleNamespace]) -> list[str]:
    """Which of the stacked models in `built` are still alive, or have a weight tensor that
    is: the learner of each."""
    return [
        entry.learner
        for entry in built
        if entry.engine() is not None or entry.weights() is not None
    ]


def _settings() -> dict[str, object]:
    """The settings of the process that a stack's numbers or its training depend on, and
    that a trial of the device could leave changed: torch's four attention switches, the
    deterministic switch, the CPU thread count and whether gradients are on."""
    import torch

    cuda = torch.backends.cuda
    return {
        "attention switches": (
            cuda.flash_sdp_enabled(),
            cuda.mem_efficient_sdp_enabled(),
            cuda.math_sdp_enabled(),
            cuda.cudnn_sdp_enabled(),
        ),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "threads": torch.get_num_threads(),
        "gradients": torch.is_grad_enabled(),
    }


@pytest.mark.bridge
def test_the_preflight_tries_one_stack_of_each_learner_as_it_will_train(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: the design by hand, a member's own batches drawn here from its `order` seed,
    and a differential against the stack's real training, exact.

    Two learners, six seeds each in two stacks of three: four stacks. With no run on disk
    the preflight must build two stacked models and no more, the first stack of `tiny_a`
    and the first of `tiny_b`, each from its own members' starting seeds in order and its
    own dropout seed. Each takes three updates on an index of three rows of 16, and row
    `m` of each index is the next batch of member `m`'s own stream. One member of each is
    scored, the one at the first place, on the 40 core and holdout words in batches of
    `readout.batch_size`.

    "As it will train" is then asked of the trainer itself. The first stack of `tiny_a` is
    trained, and the three losses each member had in the trial must be its first three
    losses in the training, bit for bit: the trial took the stack's own first updates.

    With that stack finished, the preflight tries the learner's other stack, the first one
    owed training. With both finished it passes `tiny_a` over. Under `force` every stack
    will be built, so it tries the first again. And with nothing owed it builds nothing.

    Catches: every stack tried and not one a learner; a finished stack tried; a trial of
    one update; a trial on another dropout seed than the stack's; and a trial at half the
    learning rate of the stack's own updates.
    """
    from lexlearn import design, readout, train

    cfg = _in_threes(_capped(smoke_config, 80))
    stacks = design.stack_specs(cfg)
    assert [spec.stack_id for spec in stacks] == [
        "tiny_a-k01",
        "tiny_a-k02",
        "tiny_b-k01",
        "tiny_b-k02",
    ]
    first_of = {"tiny_a": stacks[0], "tiny_b": stacks[2]}
    built = _note_stacks(monkeypatch)
    taken = _spy_on_stack_batches(monkeypatch)
    scored: list[tuple[int, int, int]] = []
    real = readout.score_words

    def spy_score(model, encoding, inventory, rule, batch_size):
        rows = encoding.phonological.dec_input_ids.shape[0]
        scored.append((model.model_config.seed, rows, batch_size))
        return real(model, encoding, inventory, rule, batch_size)

    monkeypatch.setattr(readout, "score_words", spy_score)

    assert train.preflight(stacks, cfg, words, tokenizer) == ["tiny_a", "tiny_b"]
    assert [(entry.learner, entry.init_seeds, entry.dropout_seed) for entry in built] == [
        (name, [member.init_seed for member in spec.members], spec.dropout_seed)
        for name, spec in first_of.items()
    ]
    assert built[0].dropout_seed == TINY_A_DROPOUT[0]
    assert [index.shape for index in taken] == [(3, 16)] * (2 * 3)
    for place, member in enumerate(first_of["tiny_a"].members):
        rng = np.random.default_rng(member.order_seed)
        order = np.concatenate([rng.permutation(32) for _pass in range(2)])[: 3 * 16]
        assert [index[place].tolist() for index in taken[:3]] == order.reshape(3, 16).tolist(), (
            f"{member.run_id} was not cut the first batches of its own stream"
        )
    assert scored == [
        (spec.members[0].init_seed, len(CORE) + len(HOLDOUT), cfg.readout.batch_size)
        for spec in first_of.values()
    ]
    assert not list(runs_dir.iterdir())

    trial = built[0].losses
    assert len(trial) == 3 and len({tuple(losses) for losses in trial}) == 3
    _train_stack(stacks[0], cfg, words, tokenizer)
    training = built[2]
    assert (training.init_seeds, training.dropout_seed) == (
        built[0].init_seeds,
        built[0].dropout_seed,
    )
    assert training.losses[:3] == trial and len(training.losses) == 5

    del built[:]
    assert train.preflight(stacks, cfg, words, tokenizer) == ["tiny_a", "tiny_b"]
    assert [entry.dropout_seed for entry in built] == [
        stacks[1].dropout_seed,
        stacks[2].dropout_seed,
    ]
    assert built[0].dropout_seed == TINY_A_DROPOUT[1]

    _train_stack(stacks[1], cfg, words, tokenizer)
    del built[:]
    assert train.preflight(stacks, cfg, words, tokenizer) == ["tiny_b"]
    assert [entry.learner for entry in built] == ["tiny_b"]
    assert train.preflight(stacks, cfg, words, tokenizer, force=True) == ["tiny_a", "tiny_b"]
    assert [entry.dropout_seed for entry in built[1:]] == [
        stacks[0].dropout_seed,
        stacks[2].dropout_seed,
    ]

    for spec in stacks[2:]:
        _train_stack(spec, cfg, words, tokenizer)
    del built[:]
    assert train.preflight(stacks, cfg, words, tokenizer) == [] and built == []


@pytest.mark.bridge
def test_the_preflight_leaves_no_trace_and_the_stack_trained_after_it_is_the_same_stack(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: a differential with one thing varied, exact, byte for byte, and the files on
    disk. The same stack is trained twice in this process, once with nothing before it and
    once straight after a preflight of the whole design.

    The stack is the first of `tiny_a`, three members, dropout on, capped at 300 examples
    with every checkpoint's weights kept: 19 updates, 10 checkpoints, 13 files a member.
    Its first training is read and removed, so the preflight starts from an empty runs
    folder. After the preflight that folder must still be empty: no file and no folder.
    Then the stack is trained again, and every member must leave the files it left the
    first time: the record but for its wall time, the trajectory and every weights file as
    bytes.

    The preflight does move torch's generator: it builds models and draws masks, and the
    state is read here before and after to show it. That cannot reach the stack, which
    seeds the generator itself when it is built, and the identical files say so. Measured
    with the preflight made to reseed the generator and draw from it: no file differed.

    What can reach the stack is a setting of the process left changed. Measured, with the
    preflight made to leave each behind: one more CPU thread changed every weights file
    and two to six of a member's ten losses, so the files above catch it. An attention
    switch left off changed no file of this learner. So the settings are compared too,
    as they stood when the preflight returned: the four attention switches, the
    deterministic switch, the thread count and whether gradients are on.

    Second, over runs that exist: one stack finished and one member of another
    interrupted, with a marker in its folder. A preflight, plain and then with `force`,
    must leave every file as it was, with the time it had.

    Catches: a preflight that leaves the thread count changed, by the files; one that
    leaves an attention switch off, by the settings; one that leaves the deterministic
    switch off, which the trainer refuses; and one that starts a member's folder over.
    """
    import shutil

    from lexlearn import design, train

    cfg = _in_threes(_capped(smoke_config, 300), {"checkpoints": {"keep_weights": "all"}})
    stacks = design.stack_specs(cfg)
    spec = stacks[0]

    alone = _train_stack(spec, cfg, words, tokenizer)
    held = {member.run_id: _contents(paths.run_dir(member.run_id)) for member in spec.members}
    assert all(len(files) == 3 + 10 for files in held.values())
    for member in spec.members:
        shutil.rmtree(paths.run_dir(member.run_id))
    assert not list(runs_dir.iterdir())

    settings, generators = _settings(), _generators()
    assert train.preflight(stacks, cfg, words, tokenizer) == ["tiny_a", "tiny_b"]
    left = _settings()
    assert not list(runs_dir.rglob("*")), "the preflight left a file or a folder"
    assert _generators()[0] != generators[0], "the preflight drew nothing: it tried no stack"

    after = _train_stack(spec, cfg, words, tokenizer)
    for member, mine, theirs in zip(spec.members, after, alone, strict=True):
        assert mine["loss"] == theirs["loss"], member.run_id
        assert _contents(paths.run_dir(member.run_id)) == held[member.run_id], member.run_id
    assert after[0]["loss"] != after[1]["loss"]
    assert left == settings, "the preflight left a setting of the process changed"

    interrupted = paths.run_dir(stacks[2].members[1].run_id) / "marker"
    interrupted.parent.mkdir()
    interrupted.write_text("left by a member that was interrupted")
    before = _files(runs_dir)
    assert train.preflight(stacks, cfg, words, tokenizer) == ["tiny_a", "tiny_b"]
    assert train.preflight(stacks, cfg, words, tokenizer, force=True) == ["tiny_a", "tiny_b"]
    assert _files(runs_dir) == before and _settings() == settings
    assert sorted(path.name for path in runs_dir.iterdir()) == sorted(
        [member.run_id for member in spec.members] + [interrupted.parent.name]
    )


@pytest.mark.bridge
def test_nothing_of_a_stack_is_alive_after_its_training_or_after_the_preflight(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: weak references to each stacked model and to one of its stacked weight
    tensors, taken as it is built, with Python's collector switched off.

    On a card the next stack needs the memory of the one before, so nothing may hold a
    stack once it has trained or been tried. A weak reference is dead when its object is
    gone. With the collector off, an object goes only when the last reference to it does,
    so a dead reference here means that nothing held the stack: not a module, not a list,
    not a frame, not a cycle.

    Asked three times. When `train_stack` has returned: its one stacked model and that
    model's weights are gone. When the preflight has returned: the two it built are gone.
    And while a stack trains they are alive, read inside its scoring pass, which shows the
    question can be answered either way.

    Catches: a stacked model kept in a module-level list, by the trainer or by the trial;
    and the engine's module keeping a note of the stack that owns the dropout stream, which
    is what kept a stack alive in the trainer this engine was built from.
    """
    import gc

    from lexlearn import design, readout, train

    cfg = _in_threes(_capped(smoke_config, 80))
    stacks = design.stack_specs(cfg)
    built = _note_stacks(monkeypatch)
    real, during = readout.score_words, []

    def scoring(*arguments):
        during.append(_alive(built))
        return real(*arguments)

    monkeypatch.setattr(readout, "score_words", scoring)
    gc.collect()
    gc.disable()
    try:
        train.train_stack(stacks[0], cfg, words, tokenizer)
        after_training = _alive(built)
        tried = train.preflight(stacks[1:], cfg, words, tokenizer)
        after_preflight = _alive(built)
    finally:
        gc.enable()

    assert [entry.learner for entry in built] == ["tiny_a", "tiny_a", "tiny_b"]
    assert tried == ["tiny_a", "tiny_b"]
    assert during[0] == ["tiny_a"], "the references were dead while the stack trained"
    assert after_training == [], "train_stack returned and its stack is still alive"
    assert after_preflight == [], "the preflight returned and a stack it tried is still alive"


@pytest.mark.bridge
@pytest.mark.parametrize(
    ("part", "says"),
    [
        ("build", "while the stack was being built"),
        ("update", "in one of the 3 updates it was asked to take"),
        ("scoring", "while one member was scored beside the stack"),
    ],
    ids=["build", "update", "scoring"],
)
def test_a_stack_the_device_cannot_hold_is_refused_and_costs_no_run_a_file(
    part: str, says: str, runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: a constructed failure in each of the three parts of a trial, the files on
    disk before and after, and weak references to the stack that did not fit.

    Torch's own out-of-memory error is raised for `tiny_b`, the second learner, and
    `tiny_a` is left alone: when the stacked model has been built, inside its second
    update, or in its scoring pass. The error is raised with no name bound to it, as torch
    raises its own. Every member of both learners' first stacks was interrupted: a marker
    in its folder and no record.

    The preflight must raise `LexlearnError`, not torch's error, with nothing chained to
    it. The message names the device and the learner, says which part ran out and what
    torch said, gives the three members a stack holds and the two settings that decide
    that with their values, and says why the device is tried first. Only when the scoring
    pass ran out does it name `readout.batch_size`, the setting that changes no number.

    Nothing was written or removed: every marker is where it was, with the time it had.
    The stack that did not fit is gone while the refusal is still in hand, and so is the
    stack of `tiny_a`, which was tried first and fitted. The collector is off, so nothing
    but the trial's own return let go of them. The settings of the process are as they
    were, the attention switches among them, which the error left through.

    The control: with nothing planted the same call tries both learners.

    Catches: torch's error passed on as it is; the refusal raised `from` the error, which
    keeps the stack alive for as long as the refusal is held; the error kept in a
    module-level list; and a preflight that starts a member's folder over.
    """
    import gc

    import torch

    from lexlearn import design, readout, stack, train

    cfg = _in_threes(_capped(smoke_config, 80))
    stacks = design.stack_specs(cfg)
    small = stacks[2].members[0].init_seed
    markers = [
        paths.run_dir(member.run_id) / "marker"
        for spec in (stacks[0], stacks[2])
        for member in spec.members
    ]
    for marker in markers:
        marker.parent.mkdir()
        marker.write_text("left by a member that was interrupted")
    before, settings = _files(runs_dir), _settings()
    built = _note_stacks(monkeypatch)
    noted, cut, score = stack.Stacked, stack.cut, readout.score_words
    updates = itertools.count(1)

    class NoRoomOnceBuilt(noted):
        def __init__(self, learner, *arguments, **options) -> None:
            super().__init__(learner, *arguments, **options)
            if learner.name == "tiny_b":
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB.")

    def no_room_in_an_update(encoding, index):
        if built[-1].learner == "tiny_b" and next(updates) == 2:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB.")
        return cut(encoding, index)

    def no_room_to_score(model, *arguments):
        if model.model_config.seed == small:
            raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB.")
        return score(model, *arguments)

    with monkeypatch.context() as patch:
        if part == "build":
            patch.setattr(stack, "Stacked", NoRoomOnceBuilt)
        elif part == "update":
            patch.setattr(stack, "cut", no_room_in_an_update)
        else:
            patch.setattr(readout, "score_words", no_room_to_score)
        gc.collect()
        gc.disable()
        try:
            with pytest.raises(
                LexlearnError, match="cpu cannot hold a stack of learner tiny_b"
            ) as refusal:
                train.preflight(stacks, cfg, words, tokenizer)
            alive = _alive(built)
        finally:
            gc.enable()

    message = str(refusal.value)
    assert f"torch ran out of memory {says} (CUDA out of memory. Tried to allocate 2.00 GiB)" in (
        message
    )
    assert "A stack holds 3 members, design.seeds (6) divided by design.stacks (2)" in message
    assert "voids every run already trained" in message
    assert ("readout.batch_size (256)" in message) == (part == "scoring")
    assert refusal.value.__cause__ is None and refusal.value.__context__ is None
    assert [entry.learner for entry in built] == ["tiny_a", "tiny_b"]
    assert len(built[1].losses) == {"build": 0, "update": 1, "scoring": 3}[part]
    assert alive == [], "a stack the preflight tried is alive while its refusal is held"
    assert _files(runs_dir) == before and _settings() == settings

    del built[:]
    assert train.preflight(stacks, cfg, words, tokenizer) == ["tiny_a", "tiny_b"]
    assert _files(runs_dir) == before


def test_on_a_card_a_collection_and_then_the_cache_hand_a_stacks_memory_back(monkeypatch) -> None:
    """Oracle: a stand-in for `torch.cuda.empty_cache`, and a planted cycle. No card is
    used, so this pins what `reclaim` does on a CUDA device and in what order, and nothing
    about a card.

    On the CPU `reclaim` does nothing: the cache is not emptied and no collection runs, so
    an object that only a cycle holds is still alive after it. On a CUDA device the cache
    is emptied once, and by then the collection has run: the planted cycle, a list that
    holds itself, is already gone when the stand-in is called. The order matters on a
    card, where a block goes back only when no live tensor sits in it.

    Catches: the cache emptied before the collection, or with no collection; and the
    collection run on the CPU, where it costs every stack and frees nothing.
    """
    import gc
    import weakref

    import torch

    from lexlearn import train

    class Held(list):
        """A list a weak reference can point at."""

    def cycle():
        ring = Held()
        ring.append(ring)
        return weakref.ref(ring)

    emptied: list[bool] = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: emptied.append(planted() is None))
    gc.collect()
    gc.disable()
    try:
        planted = cycle()
        assert planted() is not None, "the cycle went without a collection"
        train.reclaim(torch.device("cpu"))
        assert emptied == [] and planted() is not None
        train.reclaim(torch.device("cuda:0"))
        assert emptied == [True], "the cache was emptied before the cycle was collected"
        assert planted() is None
    finally:
        gc.enable()


# --------------------------------------------------------------------------
# Refusals, and what the module may import
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_a_table_the_run_cannot_train_on_costs_nothing(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: constructed failures, and the files left on disk.

    No holdout words, no core words, and a core word BRIDGE has no pronunciation for each
    raise `LexlearnError` before anything is written. So does a run the design does not
    hold, here one of a learner the config does not list: no stack holds it, so there is
    nothing to train it in. And a finished run survives a forced call that fails on its
    words: nothing is removed until the words are known to encode."""
    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 200))
    spec = design.run_specs(cfg)[0]
    unreadable = _table(tokenizer, ["cat", "dog"], ["bed"])
    unreadable["word"] = unreadable["word"].replace({"dog": "qwertyuiopzz"})

    cases = [
        (words[words["role"] != "holdout"], "no holdout rows"),
        (words[words["role"] != "core"], "no core rows"),
        (unreadable, "qwertyuiopzz"),
    ]
    for table, message in cases:
        with pytest.raises(LexlearnError, match=message):
            train.train_run(spec, cfg, table, tokenizer)
        assert not paths.run_dir(spec.run_id).exists()

    stranger = _background_specs(smoke_config, "not_in_the_config", 0)[0]
    with pytest.raises(LexlearnError, match=f"run {stranger.run_id} is not a run of the design"):
        train.train_run(stranger, cfg, words, tokenizer)
    assert not list(runs_dir.iterdir())

    finished = _train(spec, cfg, words, tokenizer)
    with pytest.raises(LexlearnError, match="qwertyuiopzz"):
        train.train_run(spec, cfg, unreadable, tokenizer, force=True)
    assert json.loads(paths.run_record(spec.run_id).read_text(encoding="utf-8")) == finished
    assert paths.run_trajectory(spec.run_id).is_file()


@pytest.mark.bridge
def test_a_call_wrong_in_two_ways_is_refused_for_the_earlier_fault(
    runs_dir, smoke_config, words, tokenizer
) -> None:
    """Oracle: constructed failures, each wrong in two ways at once, against the order the
    checks come in: the run's stack in the design, the word lists, the holdout, the copies,
    the run on disk, and last the words BRIDGE must take. Which refusal a caller meets is
    part of the
    contract. So is that none of them costs a file: every call here is made over a finished
    run, which must be left exactly as it was.

    Six pairs, each of two neighbours in that order or of a fault and a later one. The last
    is the one that says where the run on disk is judged: before a word is encoded. The
    control for it is the same call with `force`, which never reads the record and so does
    reach the word BRIDGE cannot take. The other faults are each shown to raise alone by the
    tests above."""
    from lexlearn import design, train

    cfg = _in_ones(_capped(smoke_config, 80))
    spec = design.run_specs(cfg)[0]
    _train(spec, cfg, words, tokenizer)
    before = _files(runs_dir)
    assert len(before) == 4

    other_settings = _overlay(cfg, {"schedule": {"plan_examples": 32}})
    stranger = _background_specs(smoke_config, "not_in_the_config", 0)[0]
    no_holdout = words[words["role"] != "holdout"]
    no_copies = _with_value(words, CORE[0], "copies", 0)
    unreadable = _table(tokenizer, ["cat", "dog"], ["bed"])
    unreadable["word"] = unreadable["word"].replace({"dog": "qwertyuiopzz"})

    pairs = [
        (stranger, cfg, no_holdout, LexlearnError, "is not a run of the design"),
        (spec, cfg, words[words["role"] == "background"], LexlearnError, "no core rows"),
        (spec, cfg, no_copies[no_copies["role"] != "holdout"], LexlearnError, "no holdout rows"),
        (spec, other_settings, no_holdout, LexlearnError, "no holdout rows"),
        (spec, other_settings, no_copies, LexlearnError, "fewer than 1 copy"),
        (spec, other_settings, unreadable, LexlearnError, "other settings"),
    ]
    for run, config, table, error, message in pairs:
        with pytest.raises(error, match=message):
            train.train_run(run, config, table, tokenizer)
        assert _files(runs_dir) == before, message

    with pytest.raises(LexlearnError, match="qwertyuiopzz"):
        train.train_run(spec, other_settings, unreadable, tokenizer, force=True)
    assert _files(runs_dir) == before


# --------------------------------------------------------------------------
# Compiled on the card, and nowhere else
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_a_stack_is_built_compiled_exactly_on_a_card_and_its_record_says_what_it_did(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: the outline's rule written out (4.2: on the card every stack trains compiled,
    and nothing is compiled anywhere else), and the stacked models as they are built
    (`_note_stacks`).

    The rule: `_compiles_on` says yes for `cuda`, `cuda:0` and `cuda:1`, and no for the CPU.

    On the CPU, where this file trains: the preflight and the training of the first stack
    of the smoke design each build their stacked model with `compile` false, and both
    members' records say `compiled` false.

    Then the answer is planted. `_compiles_on` is made to say yes on the CPU, and the
    stacked model is a stand-in that is handed `compile` and builds a plain stack all the
    same, so nothing compiles here. The preflight and the training, under `force`, must
    each hand it `compile=True`, the answer. And each record must still say `compiled`
    false: what the stacked model did, not what it was asked.

    Catches: a trainer that never compiles, a preflight that tries the stack plain, and a
    record that says what was asked."""
    import torch

    from lexlearn import design, stack, train

    assert train._compiles_on(torch.device("cpu")) is False
    for name in ("cuda", "cuda:0", "cuda:1"):
        assert train._compiles_on(torch.device(name)) is True, name

    real = stack.Stacked
    cfg = _capped(smoke_config, 80)
    spec = design.stack_specs(cfg)[0]
    with monkeypatch.context() as patch:
        built = _note_stacks(patch)
        assert train.preflight([spec], cfg, words, tokenizer) == ["tiny_a"]
        records = _train_stack(spec, cfg, words, tokenizer)
    assert [(entry.learner, entry.compile) for entry in built] == [("tiny_a", False)] * 2
    assert [record["compiled"] for record in records] == [False, False]

    asked: list[bool] = []

    class AskedToCompile(real):
        def __init__(self, *arguments, compile) -> None:
            asked.append(compile)
            super().__init__(*arguments, compile=False)

    monkeypatch.setattr(train, "_compiles_on", lambda device: True)
    monkeypatch.setattr(stack, "Stacked", AskedToCompile)
    assert train.preflight([spec], cfg, words, tokenizer, force=True) == ["tiny_a"]
    records = _train_stack(spec, cfg, words, tokenizer, force=True)
    assert asked == [True, True]
    assert [record["compiled"] for record in records] == [False, False]


@pytest.mark.bridge
def test_compiling_is_not_in_the_fingerprint_and_a_compiled_record_stands(
    runs_dir, smoke_config, words, tokenizer, monkeypatch
) -> None:
    """Oracle: planted changes that must not show, and the stacked models built
    (`_note_stacks`). A compiled run and a plain run from the same seeds are two draws from
    one distribution (outline 4.2): not the same run, and not another design. So compiling
    stays out of the fingerprint, as the device does.

    `expected_fingerprint` of every run of the smoke design is the same whether
    `_compiles_on` says yes or no. A stack is then trained on the CPU, and its records are
    made to say `compiled` true, as a card's would. Asked again, as on the CPU and with
    `_compiles_on` made to say yes, the stack's records stand both times: nothing is built
    and no file changes.

    Catches: compiling put into the fingerprint, and a record refused for how it was
    compiled."""
    from lexlearn import design, train

    cfg = _capped(smoke_config, 80)
    runs = design.run_specs(cfg)
    plain = [train.expected_fingerprint(run, cfg, words) for run in runs]
    with monkeypatch.context() as patch:
        patch.setattr(train, "_compiles_on", lambda device: True)
        assert [train.expected_fingerprint(run, cfg, words) for run in runs] == plain

    spec = design.stack_specs(cfg)[0]
    records = _train_stack(spec, cfg, words, tokenizer)
    assert [record["compiled"] for record in records] == [False, False]
    for member in spec.members:
        _rewrite(member.run_id, {"compiled": True})
    before = _files(runs_dir)
    built = _note_stacks(monkeypatch)
    again = _train_stack(spec, cfg, words, tokenizer)
    monkeypatch.setattr(train, "_compiles_on", lambda device: True)
    once_more = _train_stack(spec, cfg, words, tokenizer)
    assert [record["compiled"] for record in again + once_more] == [True] * 4
    assert built == [], "a stack whose records stand was built"
    assert _files(runs_dir) == before


@pytest.mark.bridge
def test_a_failed_retrace_names_compiling_the_device_and_the_build_of_torch(
    smoke_config,
) -> None:
    """Oracle: planted records, one condition changed at a time, and the error's text.

    A standing member whose loss does not come out as recorded is refused (`_retrace`), and
    the refusal must say what can cause it. Every message names the conditions a stack
    repeats under: the device, the CPU thread count, the deterministic switch, compiling,
    and the build of torch, CUDA and the compiler of compiled kernels. Then it says which
    of those the record holds that are not the present ones:

    * a record made compiled, retraced plain: "compiled was True and is False";
    * a record made on `cuda:0`: "device was 'cuda:0' and is 'cpu'";
    * a record made under another build of torch: "torch was '2.12.0+cu126' and is" the
      present build;
    * a record that matches in all of them: it says so, and that what differs is something
      the record does not name.

    Catches: a refusal that leaves compiling or the build of torch out."""
    import torch

    from lexlearn import design, train

    spec = design.stack_specs(smoke_config)[0]
    cpu = torch.device("cpu")
    same = {
        "checkpoints": [64],
        "loss": [1.5],
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "deterministic": True,
        "compiled": False,
        "bridge": {"torch_version": torch.__version__},
    }
    causes = (
        "A stack repeats only on the same device, at the same CPU thread count, with "
        "deterministic algorithms on, compiled or plain as before, and under the same build "
        "of torch, CUDA and the compiler of compiled kernels."
    )

    def refusal(record: dict, compiled: bool = False) -> str:
        train._retrace(spec, 0, record, 64, 1.5, cpu, compiled)
        with pytest.raises(LexlearnError) as caught:
            train._retrace(spec, 0, record, 64, 1.25, cpu, compiled)
        message = " ".join(str(caught.value).split())
        assert causes in message
        return message

    message = refusal(same)
    assert "compiling and the build of torch that the record names are the present ones" in (
        message
    )
    assert " was " not in message

    message = refusal(same | {"compiled": True})
    assert "these are not the present ones: compiled was True and is False." in message
    message = refusal(same, compiled=True)
    assert "compiled was False and is True." in message
    message = refusal(same | {"device": "cuda:0"})
    assert "these are not the present ones: device was 'cuda:0' and is 'cpu'." in message
    message = refusal(same | {"bridge": {"torch_version": "2.12.0+cu126"}})
    assert f"torch was '2.12.0+cu126' and is '{torch.__version__}'." in message
    message = refusal(same | {"device": "cuda:0", "compiled": True})
    assert "device was 'cuda:0' and is 'cpu'; compiled was True and is False." in message


@pytest.mark.bridge
def test_on_the_card_a_stack_trains_compiled_and_its_records_say_so(
    runs_dir, smoke_config, words, card, monkeypatch
) -> None:
    """Oracle: the outline's rule (4.2: on the card every stack trains compiled), and the
    stacked models as they are built (`_note_stacks`). A card test: skipped where torch sees
    no CUDA device.

    The first stack of the smoke design, two members, is tried by the preflight and then
    trained on the card to a cap of 80 examples. Both stacked models must be built with
    `compile` true, and both records must say `compiled` true, on the card, with
    deterministic algorithms on.

    Catches: a trainer that never compiles on the card."""
    from lexlearn import design, train

    cfg = _capped(smoke_config, 80)
    spec = design.stack_specs(cfg)[0]
    built = _note_stacks(monkeypatch)
    assert train.preflight([spec], cfg, words, card.tokenizer) == ["tiny_a"]
    records = _train_stack(spec, cfg, words, card.tokenizer)
    assert [(entry.learner, entry.compile) for entry in built] == [("tiny_a", True)] * 2
    assert [
        (record["compiled"], record["device"], record["deterministic"], record["status"])
        for record in records
    ] == [(True, str(card.device), True, "capped")] * 2


def test_train_imports_without_torch_bridge_or_pandas(python_executable: str) -> None:
    """Oracle: `sys.modules` of a fresh interpreter. In this process torch and BRIDGE are
    loaded already, so only a subprocess can see what the module itself pulls in."""
    code = (
        "import sys; import lexlearn.train;"
        "print(sorted({m.split('.')[0] for m in sys.modules}"
        " & {'torch', 'bridge', 'pandas', 'scipy', 'numpy'}))"
    )
    done = subprocess.run(
        [python_executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "['numpy']"
