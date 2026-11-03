"""`lexlearn.stack`: the replicates of one learner, trained as one stacked model. On the CPU,
but for the card tests of the last section, which are skipped where torch sees no CUDA device.

The learner is `tiny_a` of `configs/smoke.yaml` and the words are the 32 written out below,
of two to seven phonemes, so two batches can hold very different amounts of padding. No
external file is read and no words table is built. The engine takes an encoding and row
numbers, and these tests draw each member's rows from `lexlearn.train._batches`, one stream
a member, as `lexlearn.train.train_stack` draws them.

The reference in many of these tests is **a run alone**: one model by itself on BRIDGE's
own training pipeline, in a loop written in this file. Nothing in `src/lexlearn` trains a
run that way. It is what a member of a stack must be equal to, and so it lives here.

A stack here has 2 to 4 members: the first replicates of `tiny_a`, each with the two seeds
`lexlearn.design` gives it, under the dropout seed the design gives their stack.

One stack of three is trained once, part of the way to reading its words, and shared by the
tests that only read a stack (`trained`). Every other test builds its own.

Each test carries its own mark. `bridge` is on every test that builds a BRIDGE object. The
tests of the loss by hand and of what the module imports build none and carry no mark, so
the fast gate runs them.

Each docstring names its oracle and, under "Catches", faults in the engine that the test
fails on. Each of those is a fault the test has been run against.

Weights, row numbers, masks, seeds, flags and verdicts are compared exactly. A loss gets a
tolerance only where it is set against BRIDGE's own arithmetic, which adds the same numbers
in another order (`LOSS_TOL`). Dropout is on, as BRIDGE builds a model, unless a test asks
for `no_dropout`: two computations of one thing can agree only when nothing is drawn.

Every differential here compares computations made in this one process, on the CPU at one
thread count, or, in a card test, on the card.
"""

from __future__ import annotations

import itertools
import math
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Thirty-two words. Sixteen have two or three phonemes, eight have three or four, and the
#: last eight have four to seven. With the end mark a word fills 3 to 8 of the 8 sound
#: positions, so a batch of the shortest holds far more padding than a batch of the longest.
WORDS = (
    "at go me sea day toy key cat dog sun cup map bed leg pig hat "
    "fish ship tree moon milk hand bird frog "
    "garden window rabbit yellow elephant umbrella dinosaur butterfly"
).split()

#: Allowance on one training loss set against BRIDGE's own. Measured on this CPU with
#: dropout off, at 1 thread and at 2, over 20 updates of 4 members: a stacked member's loss
#: stood at most 1.8e-07 from the same run trained alone. That run stood up to 1.8e-07 from
#: itself with the rows of a batch reversed, and 1.2e-07 from itself at the other thread
#: count. Another starting seed moved the first loss by 4e-02 and another order of words by
#: 3e-03. So 1e-6 is five times the rounding and three thousand times under another run.
#:
#: The allowance is for a run that short, because rounding compounds through the updates.
#: Three sweeps of 24 replicates over 100 updates (two schedules, 1 thread and 2) set the
#: member in its stack, the run with the rows of each batch reversed and the run on torch's
#: default kernel against the run alone: 216 comparisons in which only the rounding differs.
#: 10 of them passed 1e-6, none in the first 20 updates and the first at update 44. So the
#: 20 updates of the longest test that uses it are part of the tolerance.
LOSS_TOL = 1e-6

#: Updates the shared stack takes. At 250 its three members each read between a third and
#: two thirds of the words right, and no two of them the same words.
TRAINED_UPDATES = 250


# --------------------------------------------------------------------------
# Helpers and fixtures
# --------------------------------------------------------------------------


def _overlay(cfg, changes: dict):
    """`cfg` with `changes` merged over it and validated again. Lists are replaced."""
    from lexlearn.config import RootConfig, deep_merge

    return RootConfig.model_validate(deep_merge(cfg.model_dump(mode="json"), changes))


def _stack_of(cfg, members: int):
    """The stack of `tiny_a` that holds its first `members` replicates: a `StackSpec`.

    The design is `cfg`'s with `members` seeds in one stack, so the stack's runs are
    replicates 1 to `members`, each with the seeds the design gives it.
    """
    from lexlearn import design

    spec = design.stack_specs(_overlay(cfg, {"design": {"seeds": members, "stacks": 1}}))[0]
    assert spec.config == "tiny_a"
    assert [run.seed for run in spec.members] == list(range(1, members + 1))
    return spec


def _engine(
    spec, tokenizer, taught, schedule, *, init_seeds=None, dropout_seed=None, compile=False
):
    """The stack of `spec`, built as a caller builds it. The seed keywords plant other seeds,
    and `compile` builds it compiled."""
    from lexlearn import stack

    return stack.Stacked(
        spec.members[0].learner,
        [run.init_seed for run in spec.members] if init_seeds is None else init_seeds,
        tokenizer,
        taught,
        spec.dropout_seed if dropout_seed is None else dropout_seed,
        schedule,
        compile=compile,
    )


def _streams(order_seeds, batch_size: int) -> list:
    """One batch stream a member, each from its own generator, as `train_stack` draws them.

    Every word has one copy, so a pass shows each of the 32 words once.
    """
    from lexlearn import train

    copies = np.ones(len(WORDS), dtype=np.int64)
    return [train._batches(copies, batch_size, np.random.default_rng(seed)) for seed in order_seeds]


def _index(streams):
    """The next batch of every member: `(M, B)` row numbers for `M` members, row `m` from the
    stream of the member at position `m`."""
    import torch

    return torch.from_numpy(np.stack([next(stream) for stream in streams]))


def _rows(engine, position: int) -> dict:
    """A copy of one member's rows of the stacked weights, by tensor name."""
    return {name: tensor[position].detach().clone() for name, tensor in engine.params.items()}


def _unequal(one: dict, other: dict) -> int:
    """How many entries differ, bit for bit, between two sets of tensors of the same names."""
    assert one.keys() == other.keys()
    return sum(int((one[name] != other[name]).sum()) for name in one)


def _entries(tensors: dict) -> int:
    return sum(tensor.numel() for tensor in tensors.values())


def _pipeline(model, schedule, folder):
    """BRIDGE's training pipeline for one model alone: the optimizer, forward pass and loss
    a run alone would train on."""
    from bridge import TrainingConfig, TrainingPipeline

    from lexlearn import train

    return TrainingPipeline(
        model,
        TrainingConfig(
            learning_rate=train.rate(schedule, 0),
            weight_decay=schedule.weight_decay,
            training_pathway="o2p",
            model_artifacts_dir=str(folder),
        ),
    )


def _bridge_loss(pipeline, taught, rows):
    """BRIDGE's own loss for one batch of one model alone, with its graph, on the plain kernel.

    The batch is cut with `lexlearn.bridge.take` and goes through the pipeline's `forward`
    and `compute_loss`, as a step on BRIDGE's pipeline does. The plain attention kernel is
    the one thing added: the stack is held to it, and it changes the rounding.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from lexlearn import bridge

    batch = bridge.take(taught, torch.as_tensor(rows))
    pipeline.model.train()
    with sdpa_kernel([SDPBackend.MATH]):
        logits = pipeline.forward(batch.orthographic, batch.phonological)
        return pipeline.compute_loss(logits, batch.orthographic, batch.phonological)["loss"]


def _plain_losses(run, tokenizer, taught, schedule, updates: int, folder, **seeds) -> list[float]:
    """The losses of one run trained alone, by a loop written here on BRIDGE's pipeline.

    A reference implementation with no stack in it: the model from `bridge.build_model` on
    the run's init seed, its batches from `train._batches` on its order seed, BRIDGE's
    pipeline for the forward pass, the loss and the optimizer, and the rate of
    `train.rate` written into the optimizer before every update. `seeds` plants another
    `init_seed` or `order_seed`.
    """
    from lexlearn import bridge, train

    init_seed = seeds.get("init_seed", run.init_seed)
    order_seed = seeds.get("order_seed", run.order_seed)
    model = bridge.build_model(run.learner, tokenizer, init_seed)
    pipeline = _pipeline(model, schedule, folder)
    (stream,) = _streams([order_seed], schedule.batch_size)
    losses = []
    for update in range(updates):
        for group in pipeline.optimizer.param_groups:
            group["lr"] = train.rate(schedule, update * schedule.batch_size)
        pipeline.optimizer.zero_grad()
        loss = _bridge_loss(pipeline, taught, next(stream))
        loss.backward()
        pipeline.optimizer.step()
        losses.append(float(loss.detach()))
    return losses


@pytest.fixture(scope="module")
def tokenizer():
    """The one tokenizer of this module, built after the device is set to the CPU."""
    from lexlearn import bridge

    bridge.configure_bridge_device("cpu")
    return bridge.make_tokenizer()


@pytest.fixture(scope="module")
def taught(tokenizer):
    """The encoding every batch of this module is cut from: the 32 words, in the order above."""
    from lexlearn import bridge

    kept, dropped = bridge.screen_words(tokenizer, WORDS)
    assert not dropped, f"BRIDGE cannot take {dropped}"
    encoding = bridge.encode_words(tokenizer, WORDS)
    filled = (~encoding.phonological.dec_pad_mask).sum(dim=1)
    assert (int(filled.min()), int(filled.max())) == (3, 8)
    assert encoding.phonological.dec_input_ids.shape == (32, 8)
    return encoding


@pytest.fixture
def no_dropout(monkeypatch):
    """Every model built during the test has its dropout switched off, and stays in train mode.

    `lexlearn.bridge.build_model` is wrapped. The model it hands back has probability 0 at
    every dropout site: the `Dropout` modules, and the attention weights inside every
    `MultiheadAttention`. The path is still the training path, with nothing drawn.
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


@pytest.fixture(scope="module")
def trained(tokenizer, taught):
    """A stack of three, trained once for `TRAINED_UPDATES` updates with dropout on.

    Module scoped, so it cannot take the function-scoped `smoke_config` and loads the same
    two files. No test steps it: the tests that ask for it read its weights, its record of
    losses and the members it hands back.
    """
    import torch

    from lexlearn.config import load_config

    cfg = load_config(REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml")
    spec = _stack_of(cfg, 3)
    engine = _engine(spec, tokenizer, taught, cfg.schedule)
    streams = _streams([run.order_seed for run in spec.members], cfg.schedule.batch_size)
    losses = torch.stack(
        [engine.step(_index(streams), cfg.schedule.peak_rate) for _ in range(TRAINED_UPDATES)]
    )
    return types.SimpleNamespace(cfg=cfg, spec=spec, engine=engine, losses=losses)


# --------------------------------------------------------------------------
# A member starts as the run alone starts, and is cut its own batches
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_every_member_starts_from_the_weights_of_its_own_seed(
    smoke_config, tokenizer, taught
) -> None:
    """Oracle: a reference implementation, the run alone. `bridge.build_model` on a member's
    own init seed is how one model is built by itself, and the same seed gives the same
    weights bit for bit.

    Each of the four members must hold those weights exactly, in its rows of the stacked
    tensors and in the model the stack hands back: 0 entries differ, over all 97 tensors.
    The one buffer BRIDGE's model has, the phoneme feature matrix, is the same for every
    seed, which is why the members can share the base module's.

    The control: a member against the model of the NEXT member's seed must differ in most
    entries. A few are equal for every seed, the biases and norms that start at 0 and 1.

    Catches: two members' seeds swapped where the stack builds its models, and one member
    built from another seed than its own."""
    import torch

    from lexlearn import bridge

    spec = _stack_of(smoke_config, 4)
    alone = [
        bridge.build_model(run.learner, tokenizer, run.init_seed).state_dict()
        for run in spec.members
    ]
    buffers = dict(bridge.build_model(spec.members[3].learner, tokenizer, 1).named_buffers())
    engine = _engine(spec, tokenizer, taught, smoke_config.schedule)

    assert list(engine.params) == list(alone[0]) and len(alone[0]) == 97
    assert all(tensor.shape[0] == 4 for tensor in engine.params.values())
    assert list(buffers) == ["phon_feature_matrix"]
    for position in range(4):
        rows, handed = _rows(engine, position), engine.member(position)
        assert _unequal(rows, alone[position]) == 0
        assert _unequal(dict(handed.state_dict()), alone[position]) == 0
        assert _unequal(dict(handed.named_buffers()), buffers) == 0
        after = alone[(position + 1) % 4]
        assert _unequal(rows, after) > 0.5 * _entries(rows)
    assert not any(torch.isnan(tensor).any() for tensor in engine.params.values())


@pytest.mark.bridge
def test_the_cut_gives_every_member_the_batch_take_gives_it_alone(smoke_config, taught) -> None:
    """Oracle: a reference implementation, `lexlearn.bridge.take`, which cuts the batch of
    a run alone and refuses a stack of them.

    Three members each draw eight batches of 16 from their own stream. Row `m` of each of
    the five tensors `cut` returns must be, bit for bit, the field of the same name in
    `take(encoding, index[m])`: the letters and their mask, the decoder inputs and their
    mask, the targets. Shapes and dtypes are compared too. The decoder inputs are row ids
    and the targets are feature bits, and a swap of the two would show as another shape.

    The control: the members' batches differ, so one member's rows for another would show.

    Catches: `cut` handing member 0 the rows of member 1."""
    import torch

    from lexlearn import bridge, stack

    spec = _stack_of(smoke_config, 3)
    streams = _streams([run.order_seed for run in spec.members], 16)
    with pytest.raises(ValueError, match="2-dimensional"):
        bridge.take(taught, _index(_streams([1, 2], 16)))
    for _ in range(8):
        index = _index(streams)
        assert index.shape == (3, 16) and index.dtype == torch.int64
        letters, letter_pad, sounds, sound_pad, targets = stack.cut(taught, index)
        assert (sounds.shape, targets.shape) == ((3, 16, 8), (3, 16, 8, 35))
        for position in range(3):
            batch = bridge.take(taught, index[position])
            pairs = [
                (letters, batch.orthographic.enc_input_ids),
                (letter_pad, batch.orthographic.enc_pad_mask),
                (sounds, batch.phonological.dec_input_ids),
                (sound_pad, batch.phonological.dec_pad_mask),
                (targets, batch.phonological.phon_targets),
            ]
            for mine, theirs in pairs:
                assert mine[position].dtype == theirs.dtype
                assert torch.equal(mine[position], theirs)
        assert not torch.equal(letters[0], letters[1])
        assert not torch.equal(sounds[1], sounds[2])


# --------------------------------------------------------------------------
# A member's loss is BRIDGE's loss on its own batch
# --------------------------------------------------------------------------


def test_member_losses_by_hand_are_each_members_own_mean() -> None:
    """Oracle: analytic. The loss of a cell is `-log` of the share its target's logit holds.

    Two members, two rows each, three positions, 35 features. Member 0's logits are all
    zero, so each of its cells costs `log 2` whatever the target. It has 5 valid positions.
    Member 1's are 0 for "off" and `log 3` for "on", so a cell whose target is on costs
    `log(4 / 3)` and one whose target is off costs `log 4`. It has one valid position, with
    10 features on and 25 off. Padded positions hold 35 in every column.

    So member 0's loss is `log 2` and member 1's is `(10 log(4/3) + 25 log 4) / 35`, each
    from its own cells and its own count. float32 carries seven digits, so they must agree
    to 1e-6 of their size.

    Catches: one mean over the stack, which gives both members
    `(175 log 2 + 10 log(4/3) + 25 log 4) / 210`, and each member's sum over the stack's
    mean count."""
    import torch

    from lexlearn import stack

    pad = 35
    logits = torch.zeros(2, 2, 2, 3, 35)
    logits[1, :, 1] = math.log(3.0)
    targets = torch.full((2, 2, 3, 35), pad, dtype=torch.int64)
    generator = torch.Generator().manual_seed(3)
    targets[0, 0] = torch.randint(0, 2, (3, 35), generator=generator)
    targets[0, 1, :2] = torch.randint(0, 2, (2, 35), generator=generator)
    targets[1, 0, 0, :10], targets[1, 0, 0, 10:] = 1, 0

    losses = stack.member_losses(logits, targets, pad)
    own = (10 * math.log(4 / 3) + 25 * math.log(4)) / 35
    assert losses.shape == (2,)
    assert losses.tolist() == pytest.approx([math.log(2), own], rel=1e-6)
    pooled = (175 * math.log(2) + 35 * own) / 210
    assert abs(pooled - math.log(2)) > 0.01 and abs(pooled - own) > 0.01


@pytest.mark.bridge
def test_a_members_loss_is_bridges_loss_on_its_own_batch(
    smoke_config, tokenizer, taught, no_dropout, tmp_path
) -> None:
    """Oracle: a reference implementation, BRIDGE's own `forward` and `compute_loss` on a
    model built alone, for a batch cut alone by `bridge.take`. Dropout is off on both sides.

    Three members at their starting weights. Member 0's batch is the 16 words with the
    fewest phonemes, member 1's the 16 with the most, member 2's a mix: 1,995, 3,185 and
    2,345 target cells that are not padding. Each member's loss from one step of the stack
    must be BRIDGE's for that member alone, within `LOSS_TOL`. Measured: the two stood
    1.2e-07 apart at most, and BRIDGE stood 1.8e-07 from itself with the batch rows
    reversed.

    The contrast is worked out here: one mean over the three members' cells is over a
    hundred tolerances from every member's own loss.

    Catches: one mean over the stack, and each member's sum over the stack's mean count."""
    import torch

    from lexlearn import bridge

    spec = _stack_of(smoke_config, 3)
    schedule = smoke_config.schedule
    filled = (~taught.phonological.dec_pad_mask).sum(dim=1)
    by_length = torch.argsort(filled, stable=True)
    mixed = torch.randperm(32, generator=torch.Generator().manual_seed(4))[:16]
    index = torch.stack([by_length[:16], by_length[-16:], mixed])
    cells = [int((taught.phonological.phon_targets[rows] != 35).sum()) for rows in index]
    assert cells == [1995, 3185, 2345]

    alone = []
    for run, rows in zip(spec.members, index, strict=True):
        model = bridge.build_model(run.learner, tokenizer, run.init_seed)
        loss = _bridge_loss(_pipeline(model, schedule, tmp_path), taught, rows)
        alone.append(float(loss.detach()))
    engine = _engine(spec, tokenizer, taught, schedule)
    losses = engine.step(index, schedule.peak_rate)

    assert losses.shape == (3,) and not losses.requires_grad
    assert losses.tolist() == pytest.approx(alone, abs=LOSS_TOL)
    pooled = sum(count * loss for count, loss in zip(cells, alone, strict=True)) / sum(cells)
    assert all(abs(pooled - loss) > 100 * LOSS_TOL for loss in alone)


# --------------------------------------------------------------------------
# Nothing of one member reaches another
# --------------------------------------------------------------------------


def _train_four(
    spec, tokenizer, taught, schedule, updates: int, *, compile=False, **planted
) -> types.SimpleNamespace:
    """Train the stack of `spec` for `updates` updates and return what it ended with.

    `planted` changes the member at position 2 and nothing else: `order_seed` gives it
    another batch stream, `init_seed` other starting weights, and `poison=True` sets one of
    its weights to not-a-number before the first update. `compile` builds the stack
    compiled. Each batch goes to the stack's own device.
    """
    import torch

    init_seeds = [run.init_seed for run in spec.members]
    order_seeds = [run.order_seed for run in spec.members]
    init_seeds[2] = planted.get("init_seed", init_seeds[2])
    order_seeds[2] = planted.get("order_seed", order_seeds[2])
    engine = _engine(spec, tokenizer, taught, schedule, init_seeds=init_seeds, compile=compile)
    if planted.get("poison"):
        with torch.no_grad():
            engine.params["global_embedding"][2].view(-1)[0] = float("nan")
    streams = _streams(order_seeds, schedule.batch_size)
    rates = [0.004 - 0.0001 * update for update in range(updates)]
    losses = torch.stack([engine.step(_index(streams).to(engine.device), rate) for rate in rates])
    return types.SimpleNamespace(
        engine=engine,
        streams=streams,
        losses=losses,
        rows=[_rows(engine, position) for position in range(4)],
        moved=[name for name, tensor in engine.params.items() if tensor.grad is not None],
    )


@pytest.mark.bridge
def test_a_members_mates_do_not_move_by_one_bit_when_it_changes(
    smoke_config, tokenizer, taught
) -> None:
    """Oracle: an invariant, held exactly. Nothing a member computes from changes when a
    mate changes, so nothing of it may change: the same kernels see the same numbers in its
    rows. Dropout is on, as in training, and the schedule has a weight decay and a rate that
    falls, so every part of the update is in play.

    Four members, 16 updates. Against that run, three more in which the member at position
    2 alone is changed: it draws another batch stream; it is another replicate, weights and
    stream both; one of its weights is not-a-number before the first update. In each, every
    weight and every one of the 16 losses of the members at positions 0, 1 and 3 must be
    bit for bit the first run's.

    The control: the changed member itself differs, in over half the entries training
    moved. With the weight that is not a number, all 16 of its losses are not a number.

    Catches: a pooled loss, one mean over the stack handed to every member, and each
    member's sum over the stack's mean count."""
    import torch

    from lexlearn.config import derive_seed

    spec = _stack_of(smoke_config, 4)
    schedule = _overlay(smoke_config, {"schedule": {"weight_decay": 0.1}}).schedule
    mates = [0, 1, 3]

    def train(**planted):
        return _train_four(spec, tokenizer, taught, schedule, 16, **planted)

    first = train()
    assert len(first.moved) == 49, "print to sound reaches 49 of the 97 tensors"
    assert bool(torch.isfinite(first.losses).all())
    changes = {
        "another batch stream": {"order_seed": derive_seed("tiny_a", "order", 9)},
        "another replicate": {
            "init_seed": derive_seed("tiny_a", "init", 9),
            "order_seed": derive_seed("tiny_a", "order", 9),
        },
        "a weight that is not a number": {"poison": True},
    }
    for label, planted in changes.items():
        other = train(**planted)
        for position in mates:
            assert _unequal(first.rows[position], other.rows[position]) == 0, label
        assert torch.equal(first.losses[:, mates], other.losses[:, mates]), label
        mine = {name: first.rows[2][name] for name in first.moved}
        theirs = {name: other.rows[2][name] for name in first.moved}
        assert _unequal(mine, theirs) > 0.5 * _entries(mine), label
        if "poison" in planted:
            assert bool(torch.isnan(other.losses[:, 2]).all())
        else:
            assert not torch.equal(first.losses[:, 2], other.losses[:, 2]), label


@pytest.mark.bridge
def test_one_members_loss_has_no_gradient_in_another_members_weights(
    smoke_config, tokenizer, taught
) -> None:
    """Oracle: an invariant of the structure, exact on any device. Autograd has no path from
    one member's loss to another member's rows, so the gradient of ONE member's loss must be
    exactly zero in every other member's rows of every tensor, with dropout on.

    The control: in its own rows that gradient holds nonzero entries, tens of thousands.

    Catches: a pooled loss, whose every term carries every member's weights."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from lexlearn import stack

    spec = _stack_of(smoke_config, 3)
    engine = _engine(spec, tokenizer, taught, smoke_config.schedule)
    index = _index(_streams([run.order_seed for run in spec.members], 16))
    tensors = list(engine.params.values())
    with sdpa_kernel([SDPBackend.MATH]):
        losses = engine._losses(engine.params, *stack.cut(taught, index))
        for position in range(3):
            gradients = torch.autograd.grad(
                losses[position], tensors, retain_graph=True, allow_unused=True
            )
            nonzero = sum(
                (gradient != 0).flatten(1).sum(dim=1)
                for gradient in gradients
                if gradient is not None
            )
            mates = [mate for mate in range(3) if mate != position]
            assert nonzero[mates].tolist() == [0, 0]
            assert int(nonzero[position]) > 10_000


@pytest.mark.bridge
def test_a_loss_that_is_not_finite_sets_that_members_flag_and_no_other(
    smoke_config, tokenizer, taught
) -> None:
    """Oracle: a constructed failure, and the flags read after it.

    One weight of the member at position 2 is not-a-number before the first update. After
    four updates its flag must be set and no other member's, its sum of losses must be
    not-a-number, and its mates' sums must be the float64 sums of their own four losses.

    Then the flag must stay. Member 2's rows are overwritten with member 0's, so its next
    loss is a finite number again, and the flag must still be set: a member that once lost
    its way is not one whose record can be trusted.

    Then the other loss that is not finite, an infinite one. In a second stack the two
    halves of the output bias of the member at position 1 are set to 3e38 and -3e38, just
    under the largest float32, 3.4e38. Every weight is finite, and the two logits of a
    feature stand 6e38 apart, past what float32 holds, so that member's loss is infinite.
    Its flag must be set and no other member's.

    Catches: a flag that follows the last loss only, one flag for the whole stack, and a
    flag that not-a-number sets and infinity does not."""
    import torch

    spec = _stack_of(smoke_config, 4)
    ran = _train_four(spec, tokenizer, taught, smoke_config.schedule, 4, poison=True)
    engine = ran.engine

    assert engine.bad.dtype == torch.bool and engine.bad.tolist() == [False, False, True, False]
    assert engine.loss_sum.dtype == torch.float64 and engine.loss_sum.shape == (4,)
    assert torch.isnan(engine.loss_sum).tolist() == [False, False, True, False]
    sums = ran.losses.double().sum(dim=0)
    assert engine.loss_sum[[0, 1, 3]].tolist() == pytest.approx(sums[[0, 1, 3]].tolist(), rel=1e-12)

    with torch.no_grad():
        for tensor in engine.params.values():
            tensor[2].copy_(tensor[0])
    again = engine.step(_index(ran.streams), 0.003)
    assert bool(torch.isfinite(again).all()), "the repaired member's loss is a number again"
    assert engine.bad.tolist() == [False, False, True, False]

    overflowing = _engine(spec, tokenizer, taught, smoke_config.schedule)
    with torch.no_grad():
        bias = overflowing.params["linear_phonology_decoder.bias"][1]
        bias[:35], bias[35:] = 3e38, -3e38
    losses = overflowing.step(_index(ran.streams), 0.003)
    assert torch.isinf(losses).tolist() == [False, True, False, False]
    assert all(bool(torch.isfinite(tensor).all()) for tensor in overflowing.params.values())
    assert overflowing.bad.tolist() == [False, True, False, False]


# --------------------------------------------------------------------------
# One optimizer over the stack, against one for each member
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_the_stacked_optimizer_moves_each_member_as_its_own_would(
    smoke_config, tokenizer, taught, no_dropout, tmp_path
) -> None:
    """Oracle: a reference implementation, one optimizer for each member: the AdamW that
    BRIDGE's training pipeline builds for a model alone. Exact.

    Dropout is off, so a gradient can be taken twice with the same bits. Before each of six
    updates the test takes the gradient of the stack's summed loss itself. The stack then
    takes its step. Each member's own optimizer is handed that member's rows of the
    gradient and steps at the same rate. After every update every weight of every member
    must be bit for bit the stack's row: AdamW works entry by entry, so nothing about a
    mate's gradient may show. The schedule is nobody's default: a weight decay of 0.5, and a
    rate that changes at every update.

    Also exact: the tensors the stack's step leaves a gradient in are the 49 a plain BRIDGE
    backward pass leaves one in. Print to sound never reaches the other 48, and AdamW skips
    a tensor with no gradient, weight decay included. A stack that handed those a gradient
    of zeros would decay weights that a run alone leaves untouched.

    Catches: one entry of one member's gradient times 1.001 between the backward pass and
    one update. The fault is at one update because AdamW is blind to a factor held at every
    update: with it the six updates come out bit for bit the same. Also a backward pass
    from the mean of the losses, gradients never cleared, a rate never written, the weight
    decay left out, and a step on torch's default attention kernel."""
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from lexlearn import bridge, stack

    spec = _stack_of(smoke_config, 3)
    schedule = _overlay(smoke_config, {"schedule": {"weight_decay": 0.5}}).schedule
    rates = [0.004, 0.001, 0.0025, 0.003, 0.0005, 0.002]
    alone = []
    for run in spec.members:
        model = bridge.build_model(run.learner, tokenizer, run.init_seed)
        alone.append((model, _pipeline(model, schedule, tmp_path).optimizer))
    reached = bridge.build_model(spec.members[0].learner, tokenizer, spec.members[0].init_seed)
    _bridge_loss(_pipeline(reached, schedule, tmp_path), taught, range(16)).backward()
    plain = [name for name, weight in reached.named_parameters() if weight.grad is not None]

    engine = _engine(spec, tokenizer, taught, schedule)
    streams = _streams([run.order_seed for run in spec.members], schedule.batch_size)
    names, tensors = list(engine.params), list(engine.params.values())
    start = [_rows(engine, position) for position in range(3)]
    for rate in rates:
        index = _index(streams)
        with sdpa_kernel([SDPBackend.MATH]):
            summed = engine._losses(engine.params, *stack.cut(taught, index)).sum()
            gradients = torch.autograd.grad(summed, tensors, allow_unused=True)
        engine.step(index, rate)
        assert [name for name in names if engine.params[name].grad is not None] == plain
        for position, (model, optimizer) in enumerate(alone):
            for group in optimizer.param_groups:
                group["lr"] = rate
            weights = dict(model.named_parameters())
            assert list(weights) == names
            for name, gradient in zip(names, gradients, strict=True):
                weights[name].grad = None if gradient is None else gradient[position].clone()
            optimizer.step()
            assert _unequal(_rows(engine, position), dict(model.state_dict())) == 0

    assert len(plain) == 49 and len(names) == 97
    for position in range(3):
        end = _rows(engine, position)
        for name in names:
            moved = int((end[name] != start[position][name]).sum())
            assert (moved > 0) == (name in plain), f"{name} of member {position}"


# --------------------------------------------------------------------------
# A member in a stack against the same run trained alone
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_a_stacked_member_is_the_run_trained_alone_to_rounding(
    smoke_config, tokenizer, taught, no_dropout, tmp_path
) -> None:
    """Oracle: `_plain_losses`, a loop that trains one run alone, written in this file on
    BRIDGE's own pipeline. Dropout is off on both sides and both run on the plain
    attention kernel, so the two do the same arithmetic in another order.

    Four members, 20 updates of 16, under a schedule that is nobody's default and does
    everything inside the run: four warm-up updates to a peak of 0.004, a decline to 0.001
    at 256 examples, a weight decay of 0.1. At every update each member's loss must be
    within `LOSS_TOL` of the loss of its own run alone.

    The loss is compared and the weights are not. AdamW divides a gradient by its own size,
    so a gap of rounding in a small gradient becomes a step of full size. Measured after
    these 20 updates: a member's weights stood up to 3.4e-04 from its run alone, and that
    run stood up to 2.6e-04 from itself with the rows of its batches reversed, while the
    losses of both stayed within 1.2e-07.

    The contrasts show the comparison can fail: member 0 against the run alone from
    another starting seed, and against it on another order of words, must each miss at the
    first update by far more than the tolerance.

    Catches: a member built from another seed than its own, two members' seeds or batches
    swapped, a rate that never reaches the optimizer, and the weight decay left out."""
    from lexlearn import train
    from lexlearn.config import derive_seed

    spec = _stack_of(smoke_config, 4)
    cfg = _overlay(
        smoke_config,
        {
            "schedule": {
                "batch_size": 16,
                "warmup_updates": 4,
                "peak_rate": 0.004,
                "floor_rate": 0.001,
                "decline_examples": 256,
                "weight_decay": 0.1,
            }
        },
    )
    schedule, updates = cfg.schedule, 20
    rates = [train.rate(schedule, update * 16) for update in range(updates)]
    assert (rates[0], rates[3], rates[16], rates[19]) == (0.001, 0.004, 0.001, 0.001)

    alone = [
        _plain_losses(run, tokenizer, taught, schedule, updates, tmp_path) for run in spec.members
    ]
    first = spec.members[0]
    other_start = _plain_losses(
        first, tokenizer, taught, schedule, 1, tmp_path, init_seed=derive_seed("tiny_a", "init", 9)
    )
    other_order = _plain_losses(
        first,
        tokenizer,
        taught,
        schedule,
        1,
        tmp_path,
        order_seed=derive_seed("tiny_a", "order", 9),
    )
    engine = _engine(spec, tokenizer, taught, schedule)
    streams = _streams([run.order_seed for run in spec.members], 16)
    stacked = [engine.step(_index(streams), rate).tolist() for rate in rates]

    for position in range(4):
        mine = [losses[position] for losses in stacked]
        assert mine == pytest.approx(alone[position], abs=LOSS_TOL), f"member {position}"
        assert mine[-1] < 0.5 * mine[0], "twenty updates did not lower the loss"
    assert abs(other_start[0] - stacked[0][0]) > 100 * LOSS_TOL
    assert abs(other_order[0] - stacked[0][0]) > 100 * LOSS_TOL


# --------------------------------------------------------------------------
# The attention kernel of a step
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_a_step_runs_on_the_plain_kernel_and_leaves_the_switches_as_it_found_them(
    smoke_config, tokenizer, taught, monkeypatch
) -> None:
    """Oracle: torch's own attention switches, read before a step, inside it and after it.

    The plain kernel is a switch for the whole process. Before the first step all four of
    torch's switches must be on, as a fresh process has them: nothing that ran earlier in
    this one has left one off. Inside a step the plain kernel must be the only one on. The
    switches are read by a spy on `member_losses`, which a step calls between its forward
    pass and its backward pass. After the steps every switch must stand where it stood
    before. Left off, they would put every scoring pass that follows in the process on the
    plain kernel, where `readout.score_words` runs on torch's default.

    Three steps: the first shows the switches inside a step, and the next two that a step
    finds them as the step before left them.

    Catches: a step that switches the other kernels off and never back on, and a step on
    torch's default kernel."""
    from torch.backends import cuda as switches

    from lexlearn import stack

    def read() -> tuple[bool, bool, bool, bool]:
        return (
            switches.flash_sdp_enabled(),
            switches.mem_efficient_sdp_enabled(),
            switches.cudnn_sdp_enabled(),
            switches.math_sdp_enabled(),
        )

    inside = []
    losses_of = stack.member_losses

    def spy(*arguments):
        inside.append(read())
        return losses_of(*arguments)

    monkeypatch.setattr(stack, "member_losses", spy)
    spec = _stack_of(smoke_config, 2)
    engine = _engine(spec, tokenizer, taught, smoke_config.schedule)
    streams = _streams([run.order_seed for run in spec.members], 16)
    before = read()
    for _ in range(3):
        engine.step(_index(streams), smoke_config.schedule.peak_rate)
    assert before == (True, True, True, True)
    assert inside == [(False, False, False, True)] * 3
    assert read() == before


# --------------------------------------------------------------------------
# Dropout masks
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_the_masks_come_from_the_stacks_dropout_seed(smoke_config, tokenizer, taught) -> None:
    """Oracle: torch's own generator state, compared exactly, and a differential.

    Building a model seeds torch from that model's starting seed. So when a stack is built
    the generator must be left where `torch.manual_seed(dropout_seed)` leaves it, byte for
    byte, and not where the last member's build left it.

    Then what that buys. The same stack built twice gives the same first losses bit for
    bit. Built under another dropout seed, with the same members on the same batches, it
    gives every member another first loss: the masks are all that changed.

    Catches: torch seeded before the members are built, or not at all, so that the masks
    follow from the last member's starting seed."""
    import torch

    spec = _stack_of(smoke_config, 3)
    schedule = smoke_config.schedule
    order_seeds = [run.order_seed for run in spec.members]

    def first_losses(**planted):
        engine = _engine(spec, tokenizer, taught, schedule, **planted)
        state = torch.get_rng_state()
        return engine.step(_index(_streams(order_seeds, 16)), schedule.peak_rate), state

    losses, state = first_losses()
    again, _ = first_losses()
    other, other_state = first_losses(dropout_seed=spec.dropout_seed + 1)
    torch.manual_seed(spec.dropout_seed)
    assert torch.equal(state, torch.get_rng_state())
    assert spec.dropout_seed not in [run.init_seed for run in spec.members]
    assert not torch.equal(state, other_state)
    assert torch.equal(losses, again)
    assert bool((losses != other).all())


@pytest.mark.bridge
def test_every_update_draws_fresh_masks(smoke_config, tokenizer, taught) -> None:
    """Oracle: a differential with one thing varied, and torch's own generator state. Exact.

    A stack of three takes the same batches four times at a rate of zero. The weights stay
    where they are, bit for bit, so only the masks can tell one update's loss from the
    next. Each member's four losses must be four different numbers, and every update must
    leave the generator in a state it was never in before: the stream the masks come from
    moves on and is never rewound. A run alone draws fresh masks at every update, and so
    must a member. Four updates, so a stream that came back after two or three of them
    would show, as one rewound at every update does.

    Catches: a step that seeds torch from the stack's dropout seed again, so that every
    update draws the masks of the first."""
    import torch

    spec = _stack_of(smoke_config, 3)
    engine = _engine(spec, tokenizer, taught, smoke_config.schedule)
    index = _index(_streams([run.order_seed for run in spec.members], 16))
    start = [_rows(engine, position) for position in range(3)]
    states, losses = [torch.get_rng_state()], []
    for _ in range(4):
        losses.append(engine.step(index, 0.0))
        states.append(torch.get_rng_state())

    for position in range(3):
        assert _unequal(_rows(engine, position), start[position]) == 0
        assert len({float(update[position]) for update in losses}) == 4
    for one, other in itertools.combinations(states, 2):
        assert not torch.equal(one, other)


@pytest.mark.bridge
def test_no_two_members_are_dealt_the_same_dropout_masks(
    smoke_config, tokenizer, taught, tmp_path
) -> None:
    """Oracle: an invariant, read through `step` itself, the path training takes, beside a
    control that is independent by construction.

    After 60 updates every member of a stack of four is given member 0's weights. Every
    step after that hands all four the same batch at a learning rate of zero, which moves
    no weight. The members stay clones, so only its masks can tell one member's loss from
    a mate's. 400 such steps are taken.

    * Exact: the 400 steps leave every weight as it was.
    * Exact: in no step do two members have the same loss. One mask dealt to two members
      would make that pair equal at every step.
    * Exact: no member has the same loss at two steps running. A generator rewound between
      steps would deal it the same masks each time.
    * Over the steps, the correlation between two members' losses is within 4.5 standard
      errors of zero for each of the six pairs, `4.5 / sqrt(400)`. Independent masks give
      0, one shared mask 1, and a mask shared at some sites something between.
    * The control: the same weights in one plain BRIDGE model, the same batch, four passes
      a draw, each drawing its own masks after the one before. Those four are independent
      by construction, and their correlations must sit inside the same bound for their 200
      draws. That is what this instrument reads when nothing is shared.
    * A member gets the amount of noise a run alone gets: the stack's losses and the plain
      model's agree in mean and in spread within 4 standard errors.
    * One kind of dropout site at a time, 20 steps each: the attention weights with the
      `Dropout` modules off, then the modules with the attention weights whole. A mask
      shared at one kind makes all four losses equal at every such step, where with every
      site on it only raises a correlation. With both kinds off the four losses are one
      number: the masks are all that tells the clones apart.

    The numbers, each measured on this stack. 60 updates take the loss from 0.77 to 0.19,
    so the masks are read on weights that training has shaped: a member's loss then moves
    by 0.9% of itself with its masks, and by 0.3% at the starting weights. 400 steps put
    the bound on a correlation at 0.225, under half of what one mask for all members at
    one kind of site gave: 0.53 at the modules, 0.56 at the attention weights. By the
    normal curve, independent draws break a bound about once in 10,000 samples: that is
    where twelve correlations stand at 4.5 standard errors, and two comparisons at 4. 200
    control draws are 800 plain passes, enough that a stack dropping a tenth less than
    BRIDGE stood 5.9 standard errors from the control's mean. One mask for all members at
    a kind shows at every step of that kind alone, so 20 steps of each are there because
    they are cheap, a tenth of the 400.

    The generator's seed is the stack's, so the same draws come on every run. A torch that
    dealt another sample would put a chance tie on one of the two lines that ask for
    unequal losses about once in 100 samples, by arithmetic from the spread of the losses,
    118,000 float32 steps.

    Catches: the stack run in two halves inside `step` with the generator rewound between
    them, so that two members are dealt the masks of the other two; `step` seeding torch
    again at every update; `vmap` told to draw one mask for all members
    (`randomness="same"`); one mask for all members at the attention weights alone, or at
    the `Dropout` modules alone; and a stack whose attention weights are never dropped."""
    import torch

    spec = _stack_of(smoke_config, 4)
    schedule = smoke_config.schedule
    engine = _engine(spec, tokenizer, taught, schedule)
    streams = _streams([run.order_seed for run in spec.members], schedule.batch_size)
    for _ in range(60):
        engine.step(_index(streams), schedule.peak_rate)
    with torch.no_grad():
        for tensor in engine.params.values():
            tensor.copy_(tensor[0:1].expand_as(tensor).clone())
    clones = [_rows(engine, position) for position in range(4)]
    rows = torch.from_numpy(np.random.default_rng(7).permutation(32)[:16])
    index = rows.expand(4, -1)

    together = torch.stack([engine.step(index, 0.0) for _ in range(400)]).double().numpy()
    assert all(_unequal(clones[position], _rows(engine, position)) == 0 for position in range(4))
    assert all(len(set(step)) == 4 for step in together.tolist())
    assert bool((together[1:] != together[:-1]).all())
    pairs = np.triu_indices(4, 1)
    assert np.abs(np.corrcoef(together.T)[pairs]).max() <= 4.5 / math.sqrt(400)

    pipeline = _pipeline(engine.member(0), schedule, tmp_path)
    with torch.no_grad():
        alone = [
            [float(_bridge_loss(pipeline, taught, rows)) for _ in range(4)] for _ in range(200)
        ]
    alone = np.asarray(alone)
    assert alone.std() > 0, "the plain model drew no mask"
    assert np.abs(np.corrcoef(alone.T)[pairs]).max() <= 4.5 / math.sqrt(200)

    mine, theirs = together.reshape(-1), alone.reshape(-1)
    error = math.sqrt(mine.var(ddof=1) / mine.size + theirs.var(ddof=1) / theirs.size)
    assert abs(mine.mean() - theirs.mean()) <= 4 * error
    spread = math.log(mine.std(ddof=1) / theirs.std(ddof=1))
    assert abs(spread) <= 4 * math.sqrt(0.5 / (mine.size - 1) + 0.5 / (theirs.size - 1))

    modules = [
        (module, "p", module.p)
        for module in engine._base.modules()
        if isinstance(module, torch.nn.Dropout)
    ]
    attentions = [
        (module, "dropout", module.dropout)
        for module in engine._base.modules()
        if isinstance(module, torch.nn.MultiheadAttention) and module.dropout
    ]
    assert modules and attentions, "BRIDGE keeps its dropout somewhere else"

    def distinct(off: list, steps: int) -> set[int]:
        """How many different losses the four members have at a step, over `steps` steps
        with the sites in `off` switched off and every other site as BRIDGE built it."""
        for module, name, built in modules + attentions:
            setattr(module, name, built)
        for module, name, _ in off:
            setattr(module, name, 0.0)
        return {len(set(engine.step(index, 0.0).tolist())) for _ in range(steps)}

    assert distinct(modules, 20) == {4}, "the attention weights alone"
    assert distinct(attentions, 20) == {4}, "the Dropout modules alone"
    assert distinct(modules + attentions, 1) == {1}, "nothing drawn, and the clones differ"


# --------------------------------------------------------------------------
# The base module, and the member handed back
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_the_base_modules_own_weights_are_never_read(trained) -> None:
    """Oracle: a planted token. Every weight of the base module is not-a-number, so a
    forward pass that read one of them would give a loss that is not a number.

    The token must be in place: all 97 tensors of the base hold nothing but not-a-number,
    and none of them is trained. And it must never have been read: every loss of every
    member over the 250 updates is finite, and so is every weight the members end with.

    Catches: one tensor left out of the weights handed to the forward pass, so that the
    base's own is used; and a base whose weights were never overwritten."""
    import torch

    base = list(trained.engine._base.parameters())
    assert len(base) == 97
    assert all(bool(torch.isnan(weight).all()) for weight in base)
    assert not any(weight.requires_grad for weight in base)
    assert trained.losses.shape == (TRAINED_UPDATES, 3)
    assert bool(torch.isfinite(trained.losses).all())
    assert all(bool(torch.isfinite(tensor).all()) for tensor in trained.engine.params.values())
    assert trained.engine.bad.tolist() == [False, False, False]
    assert float(trained.losses[-25:].mean()) < 0.25 * float(trained.losses[:25].mean())


@pytest.mark.bridge
def test_the_member_handed_back_is_that_member_and_scores_as_its_rows_do(
    trained, tokenizer, taught, tmp_path
) -> None:
    """Oracle: a reference implementation, and a round trip. For each member a model is
    built afresh from that member's init seed and loaded with its rows of the stacked
    weights. The model the stack hands back must hold the same weights bit for bit, carry
    the same configuration, starting seed included, and give exactly the same verdict on
    every one of the 32 words under `readout.score_words`. It comes back in eval mode, and
    every weight of it asks for a gradient, as a weight of a model from `bridge.build_model`
    does: the copy it is made from was taken before the base's weights were overwritten.

    The comparison can fail: after 250 updates each member reads some words right and some
    wrong, and no two members agree on all 32, so another member's rows would show.

    Then the purpose of the configuration: the member at position 1 is saved by
    `bridge.save_weights` and loaded again. The file must name position 1's starting seed,
    not the first member's, and score the same.

    Catches: every member handed back with the first member's configuration, `member(p)`
    handing back the rows of position 0, a member handed back in train mode, and a member
    copied from the base after its weights were overwritten, whose weights ask for no
    gradient."""
    from lexlearn import bridge, readout

    inventory = bridge.phoneme_inventory("cpu")
    verdicts = []
    for position, run in enumerate(trained.spec.members):
        rows = _rows(trained.engine, position)
        fresh = bridge.build_model(run.learner, tokenizer, run.init_seed)
        fresh.load_state_dict(rows)
        handed = trained.engine.member(position)

        assert handed.training is False
        assert all(weight.requires_grad for weight in handed.parameters())
        assert _unequal(dict(handed.state_dict()), rows) == 0
        assert handed.model_config.seed == run.init_seed
        assert handed.model_config == fresh.model_config
        expected = readout.score_words(fresh, taught, inventory, "log_odds", 256)
        verdicts.append(readout.score_words(handed, taught, inventory, "log_odds", 256))
        assert verdicts[-1].tolist() == expected.tolist()
        assert 0 < int(expected.sum()) < 32

    for one, other in itertools.combinations(verdicts, 2):
        assert one.tolist() != other.tolist()
    seeds = [run.init_seed for run in trained.spec.members]
    assert len(set(seeds)) == 3

    saved = bridge.save_weights(trained.engine.member(1), tmp_path / "member.pt")
    loaded = bridge.load_weights(saved, "cpu")
    assert loaded.model_config.seed == seeds[1] != seeds[0]
    again = readout.score_words(loaded, taught, inventory, "log_odds", 256)
    assert again.tolist() == verdicts[1].tolist()


@pytest.mark.bridge
def test_handing_a_member_out_takes_nothing_from_the_stack(
    smoke_config, tokenizer, taught, tmp_path
) -> None:
    """Oracle: a differential against a stack that hands nothing out, and torch's own
    generator state. Exact.

    Two stacks of two, the same in everything, take the same six updates with dropout on.
    One of them hands a member out after every update, has it scored and saved, and
    overwrites the copy's weights with zeros and the seed in its configuration with 0. Its
    losses and its weights must be bit for bit the other stack's. So the copy is a copy,
    scoring leaves the stack in train mode, and none of it draws from the generator the
    masks come from: torch's generator state is read before and after each hand-out and
    must not move by a byte.

    The member handed out after each update holds the stack's rows as they stand then, not
    as they stood at an earlier hand-out. A member handed out earlier keeps what it held:
    later updates do not reach it. And a member handed out at the end still carries its own
    starting seed: its configuration is a copy as its weights are.

    Catches: a hand-out that reseeds torch, as building the copy with
    `bridge.build_model` would; a member that shares its tensors with the stack; a
    hand-out that leaves the base module in eval mode; a member handed back with the rows
    it held the first time it was asked for; and a member whose configuration is the
    stack's own object, so that a change to one copy's reaches the next."""
    import torch

    from lexlearn import bridge, readout

    spec = _stack_of(smoke_config, 2)
    schedule = smoke_config.schedule
    inventory = bridge.phoneme_inventory("cpu")
    ends = []
    for hands_out in (False, True):
        engine = _engine(spec, tokenizer, taught, schedule)
        streams = _streams([run.order_seed for run in spec.members], schedule.batch_size)
        losses, kept = [], None
        for update in range(6):
            losses.append(engine.step(_index(streams), schedule.peak_rate))
            if not hands_out:
                continue
            before = torch.get_rng_state()
            member = engine.member(update % 2)
            assert _unequal(dict(member.state_dict()), _rows(engine, update % 2)) == 0
            readout.score_words(member, taught, inventory, "log_odds", 256)
            bridge.save_weights(member, tmp_path / "member.pt")
            assert torch.equal(torch.get_rng_state(), before)
            assert engine._base.training is True
            if update == 0:
                kept = (member, {k: v.clone() for k, v in member.state_dict().items()})
                continue
            with torch.no_grad():
                for weight in member.parameters():
                    weight.zero_()
            member.model_config.seed = 0
        if kept is not None:
            assert _unequal(dict(kept[0].state_dict()), kept[1]) == 0
            assert _unequal(kept[1], _rows(engine, 0)) > 0
            handed = [engine.member(position).model_config.seed for position in range(2)]
            assert handed == [run.init_seed for run in spec.members]
        ends.append((torch.stack(losses), [_rows(engine, position) for position in range(2)]))

    (quiet_losses, quiet_rows), (busy_losses, busy_rows) = ends
    assert torch.equal(quiet_losses, busy_losses)
    assert _unequal(quiet_rows[0], busy_rows[0]) == 0 and _unequal(quiet_rows[1], busy_rows[1]) == 0


# --------------------------------------------------------------------------
# Refusals, and what the module may import
# --------------------------------------------------------------------------


@pytest.mark.bridge
def test_two_members_on_one_starting_seed_are_refused(
    smoke_config, tokenizer, taught, monkeypatch
) -> None:
    """Oracle: a constructed failure. Two members built from one seed start from the same
    weights: one replicate counted twice. The stack must refuse them with a `ValueError`
    that names the seeds, before it builds any model or reseeds torch.

    Catches: a stack that builds them without a word."""
    import torch

    from lexlearn import bridge

    def never(*arguments):
        raise AssertionError("a model was built for a stack that must be refused")

    monkeypatch.setattr(bridge, "build_model", never)
    spec = _stack_of(smoke_config, 3)
    seeds = [spec.members[0].init_seed, spec.members[1].init_seed, spec.members[0].init_seed]
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match=f"share a starting seed.*{seeds[0]}"):
        _engine(spec, tokenizer, taught, smoke_config.schedule, init_seeds=seeds)
    assert torch.equal(torch.get_rng_state(), before)


# --------------------------------------------------------------------------
# Compiled, and on the card
# --------------------------------------------------------------------------

#: Allowance on a loss of a compiled stack set against the plain stack's, on the card, with
#: dropout off, from the same weights and the same batch. Measured there over 160 losses
#: (40 batches of 16 at the starting weights, four members of `tiny_a`): the compiled loss
#: stood at most 1.8e-07 from the plain one. The plain stack stood at most 1.2e-07 from
#: itself with the rows of each batch reversed, which changes nothing but the order of the
#: sums: that is the floor of rounding. A float32 step at a loss of 0.8 is 6.0e-08, so both
#: are one to three such steps. 3e-07 is 2.5 times the floor. Another starting seed moves a
#: first loss by about 1e-02.
COMPILED_LOSS_TOL = 3e-7


def _compiled_frames() -> int:
    """How many frames torch has compiled in this process, by its own count. Each compile
    and each recompile of a function adds one. Measured on the card: +1 at a compiled
    stack's first update, whether torch's compile cache was empty or full."""
    from torch._dynamo.utils import counters

    return counters["frames"]["ok"]


def _on_card(card):
    """The 32 words of this module encoded on the card, by the card's tokenizer."""
    from lexlearn import bridge

    return bridge.encode_words(card.tokenizer, WORDS)


@pytest.mark.bridge
def test_compile_wraps_the_loss_function_last_and_draws_nothing(
    smoke_config, tokenizer, taught
) -> None:
    """Oracle: torch's own mark on what `torch.compile` hands back, which names the
    function it wraps (`_torchdynamo_orig_callable`), and torch's generator set against
    `torch.manual_seed` of the stack's dropout seed. No update is taken, so nothing is
    compiled, and this runs on the CPU.

    A stack built with `compile=True` must say so (`compiled` true) and hold, as the loss
    function every update calls, what `torch.compile` made of the very function a plain
    stack holds: the same code. A plain stack says `compiled` false and holds that function
    itself, with no mark. After either constructor torch's generator stands where
    `torch.manual_seed(dropout_seed)` puts it: wrapping draws nothing, so the stream the
    masks come from starts at the stack's seed both ways. `compile` is keyword only: handed
    in seventh place it is refused.

    Catches: `compile` ignored, and a stack compiled that was not asked to be."""
    import torch

    from lexlearn import stack

    spec = _stack_of(smoke_config, 2)
    schedule = smoke_config.schedule
    torch.manual_seed(spec.dropout_seed)
    seeded = torch.get_rng_state()
    plain = _engine(spec, tokenizer, taught, schedule)
    assert torch.equal(torch.get_rng_state(), seeded)
    compiled = _engine(spec, tokenizer, taught, schedule, compile=True)
    assert torch.equal(torch.get_rng_state(), seeded)

    assert (plain.compiled, compiled.compiled) == (False, True)
    assert not hasattr(plain._losses, "_torchdynamo_orig_callable")
    wrapped = compiled._losses._torchdynamo_orig_callable
    assert wrapped is not compiled._losses
    assert wrapped.__code__ is plain._losses.__code__
    seeds = [run.init_seed for run in spec.members]
    with pytest.raises(TypeError, match="positional"):
        stack.Stacked(
            spec.members[0].learner, seeds, tokenizer, taught, spec.dropout_seed, schedule, True
        )


@pytest.mark.bridge
def test_on_the_card_a_compiled_stack_compiles_at_its_first_update_and_never_again(
    smoke_config, card
) -> None:
    """Oracle: torch's own count of the frames it has compiled, read around every update
    (`_compiled_frames`). A card test: skipped where torch sees no CUDA device.

    A compiled stack of three takes 12 updates on batches of 16 rows. The count must grow
    at the first update and at none of the eleven after it: every update has the shapes of
    the first, so the code made at the first serves them all.

    The control shows that the count sees a recompile: one more update on batches of 8
    rows, a shape no stack trains on, must grow it by one. Measured on the card: +1 at the
    first update, +0 over 29 more, +1 for batches of 8 rows.

    Catches: the loss function wrapped again at every update, so that every update
    compiles."""
    spec = _stack_of(smoke_config, 3)
    schedule = smoke_config.schedule
    engine = _engine(spec, card.tokenizer, _on_card(card), schedule, compile=True)
    assert engine.compiled and engine.device == card.device
    streams = _streams([run.order_seed for run in spec.members], schedule.batch_size)
    counts = [_compiled_frames()]
    for _ in range(12):
        engine.step(_index(streams).to(card.device), schedule.peak_rate)
        counts.append(_compiled_frames())
    grown = np.diff(counts).tolist()
    assert grown[0] >= 1, "the first update compiled nothing"
    assert grown[1:] == [0] * 11, f"compiled again after the first update: {grown}"

    engine.step(_index(streams)[:, :8].to(card.device), schedule.peak_rate)
    assert _compiled_frames() == counts[-1] + 1


@pytest.mark.bridge
def test_on_the_card_a_compiled_stack_built_twice_repeats_to_the_bit(smoke_config, card) -> None:
    """Oracle: a differential, the same compiled stack trained twice in this process, held
    exactly. A card test: skipped where torch sees no CUDA device.

    Three members take 60 updates with dropout on, at the schedule's rate. Built again from
    the same seeds and trained on the same batches, the stack must give the same 180 losses
    and every weight, bit for bit. Torch's deterministic algorithms are on, as the card
    fixture leaves them. Under them the outline measured a compiled stack repeat across
    processes and across two compilations (4.2), and without them not.

    The control: built on another dropout seed, the stack is dealt other masks. Every one of
    its first three losses differs, and so do over half the entries its training moved. So
    the comparison sees a stack that is another draw.

    Catches: torch's deterministic algorithms left off."""
    import torch

    spec = _stack_of(smoke_config, 3)
    schedule = smoke_config.schedule
    taught = _on_card(card)

    def train(dropout_seed=None) -> types.SimpleNamespace:
        engine = _engine(
            spec, card.tokenizer, taught, schedule, dropout_seed=dropout_seed, compile=True
        )
        streams = _streams([run.order_seed for run in spec.members], schedule.batch_size)
        losses = torch.stack(
            [engine.step(_index(streams).to(card.device), schedule.peak_rate) for _ in range(60)]
        )
        return types.SimpleNamespace(
            losses=losses,
            weights={name: tensor.detach().clone() for name, tensor in engine.params.items()},
            moved=[name for name, tensor in engine.params.items() if tensor.grad is not None],
        )

    first, again = train(), train()
    assert first.losses.shape == (60, 3) and bool(torch.isfinite(first.losses).all())
    assert torch.equal(first.losses, again.losses)
    assert _unequal(first.weights, again.weights) == 0

    other = train(dropout_seed=spec.dropout_seed + 1)
    assert bool((other.losses[0] != first.losses[0]).all())
    mine = {name: first.weights[name] for name in first.moved}
    theirs = {name: other.weights[name] for name in first.moved}
    assert _unequal(mine, theirs) > 0.5 * _entries(mine)


@pytest.mark.bridge
def test_on_the_card_a_compiled_members_mates_do_not_move_by_one_bit_when_it_changes(
    smoke_config, card
) -> None:
    """Oracle: an invariant, held exactly: the plain stack's test above, compiled. A card
    test: skipped where torch sees no CUDA device.

    Four members, 16 updates, dropout on, a weight decay of 0.1 and a rate that falls.
    Against that training, one in which the member at position 2 alone draws another batch
    stream. Every weight and every one of the 16 losses of the members at positions 0, 1
    and 3 must be bit for bit the first training's: the compiled kernels add no number of
    one member to a number of another.

    The control: the changed member itself differs, in over half the entries training
    moved and in its losses. Measured on the card: its mates in 0 of 94,323 entries each,
    the changed member in 46,899 of its 51,334 trained ones. With a pooled loss planted,
    every mate differed in about 46,900.

    Catches: a pooled loss, one mean over the stack handed to every member."""
    import torch

    from lexlearn.config import derive_seed

    spec = _stack_of(smoke_config, 4)
    schedule = _overlay(smoke_config, {"schedule": {"weight_decay": 0.1}}).schedule
    taught = _on_card(card)
    mates = [0, 1, 3]

    first = _train_four(spec, card.tokenizer, taught, schedule, 16, compile=True)
    other = _train_four(
        spec,
        card.tokenizer,
        taught,
        schedule,
        16,
        compile=True,
        order_seed=derive_seed("tiny_a", "order", 9),
    )
    assert first.engine.compiled and len(first.moved) == 49
    assert bool(torch.isfinite(first.losses).all())
    for position in mates:
        assert _unequal(first.rows[position], other.rows[position]) == 0, position
    assert torch.equal(first.losses[:, mates], other.losses[:, mates])
    mine = {name: first.rows[2][name] for name in first.moved}
    theirs = {name: other.rows[2][name] for name in first.moved}
    assert _unequal(mine, theirs) > 0.5 * _entries(mine)
    assert not torch.equal(first.losses[:, 2], other.losses[:, 2])


@pytest.mark.bridge
def test_on_the_card_compiled_losses_are_the_plain_stacks_to_rounding(
    smoke_config, card, no_dropout
) -> None:
    """Oracle: a reference implementation, the plain stack, from the same weights and the
    same batch, within `COMPILED_LOSS_TOL`. A card test: skipped where torch sees no CUDA
    device.

    Dropout is off on both sides: a compiled stack deals its masks in another way than a
    plain one, so with dropout on the two would be two draws. Four members at their
    starting weights take one update each on one batch, the plain stack first. The
    compiled stack must compile at that update, and each member's loss must lie within the
    allowance of its loss in the plain stack.

    The compiled stack must also leave torch's matrix products in full float32: TF32 off
    and float32 matmul precision "highest", as the outline has it (4.2: no TF32). Such a
    switch is process-wide, so a compiled stack that threw it would change every product
    that comes after it, the plain stack's included, and the comparison above could not
    see it once an earlier test had built a compiled stack.

    The contrast shows the allowance tells runs apart: the compiled stack built with
    another starting seed for the member at position 0 misses that member's plain loss by
    over a hundred allowances, while its mates still agree. Measured on the card for
    scale: TF32 moved these losses by 9.0e-06, and bfloat16 autocast by 1.7e-04.

    Catches: a compiled loss run in bfloat16 (autocast), a compiled stack that switches TF32
    on, and a pooled loss (the contrast's mates move)."""
    import torch

    from lexlearn.config import derive_seed

    spec = _stack_of(smoke_config, 4)
    schedule = smoke_config.schedule
    taught = _on_card(card)
    seeds = [run.init_seed for run in spec.members]
    index = _index(_streams([run.order_seed for run in spec.members], 16)).to(card.device)

    plain = _engine(spec, card.tokenizer, taught, schedule).step(index, schedule.peak_rate)
    plain = plain.tolist()
    before = _compiled_frames()
    engine = _engine(spec, card.tokenizer, taught, schedule, compile=True)
    compiled = engine.step(index, schedule.peak_rate).tolist()
    assert engine.compiled and _compiled_frames() > before
    assert compiled == pytest.approx(plain, abs=COMPILED_LOSS_TOL)
    assert not torch.backends.cuda.matmul.allow_tf32
    assert torch.get_float32_matmul_precision() == "highest"

    other = [derive_seed("tiny_a", "init", 9), *seeds[1:]]
    swapped = _engine(spec, card.tokenizer, taught, schedule, init_seeds=other, compile=True)
    missed = swapped.step(index, schedule.peak_rate).tolist()
    assert abs(missed[0] - plain[0]) > 100 * COMPILED_LOSS_TOL
    assert missed[1:] == pytest.approx(plain[1:], abs=COMPILED_LOSS_TOL)


def test_stack_imports_without_torch_bridge_or_numpy(python_executable: str) -> None:
    """Oracle: `sys.modules` of a fresh interpreter. In this process torch and BRIDGE are
    loaded already, so only a subprocess can see what the module itself pulls in.

    Catches: torch imported at the top of the module."""
    code = (
        "import sys; import lexlearn.stack;"
        "print(sorted({m.split('.')[0] for m in sys.modules}"
        " & {'torch', 'bridge', 'pandas', 'scipy', 'numpy'}))"
    )
    done = subprocess.run(
        [python_executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"
