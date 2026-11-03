"""Stage 2, training: every run trained to the end of the plan, as a member of its stack.

A run is one learner configuration under one seed. No run trains alone. The replicates of
one learner train several at a time, as one stacked model (`lexlearn.stack`), and a
**stack** is the replicates the design puts in one such model
(`lexlearn.design.stack_specs`). A **member** is one of them: a whole run, with its own
starting weights, its own order of words, its own updates and its own directory.

This module trains a stack. It scores every core and holdout word for each member at each
checkpoint, and ends each member by the outline's rule (Stage 2, "How a run ends"): at the
first checkpoint at or past the plan's length at which every core word has been read right
at one checkpoint or more. What it leaves behind is each run's directory: the right-or-wrong
curves that `lexlearn.acquisition` turns into acquisition points, the saved weights (in
`lexlearn.paths.run_weights_dir`: beside the run, or under `$LEXLEARN_WEIGHTS_DIR`), and
`run.json`.

**Print to sound only.** Every run trains BRIDGE's `o2p` pathway and no other. There is no
pathway argument anywhere in this module.

BRIDGE gives a model and no loop. The loop is here: which words form a batch, the learning
rate of each update, when a member is scored, and when it stops. The forward pass stays
BRIDGE's own, and the loss is BRIDGE's loss, worked out member by member (`lexlearn.stack`).

**One trainer, two ways in.** :func:`train_stack` trains the members of one stack together.
:func:`train_run` is the way in for one run: it trains the stack of the design that holds
the run (`lexlearn.design.stack_of`) and hands back that run's record. Either way a run's
numbers are the same, because they follow from the run's own two seeds and from its stack.
The traps of a stack are listed under :func:`train_stack`.

**Stacks train one after another, and the device is tried first.** A queue of stacks, as
`lexlearn train` runs one, trains them one at a time in one process. Before the first of
them :func:`preflight` builds one stack of each learner, takes a few updates and scores one
member, so that a learner whose stack the device cannot hold is found before anything
trains. After each stack :func:`reclaim` hands its memory back to the device.

**One learning schedule for every run.** The batch size, the learning rate, the weight
decay and the plan's length come from the `schedule` section of the config and never from
the learner (outline, Stage 0). :func:`rate` gives the rate of each update from the examples
seen before it.

The traps. Each one gives a run that looks finished.

* **One plan for every run, and no run dropped.** A run trains `schedule.plan_examples`
  examples and ends there, however early it read its words. It trains on past the plan, at
  the floor rate, only while a core word has never been read right. That stretch is the
  extension, and `extension.max_examples` caps it as a guard against a run that never ends.
  A run that reaches the cap with a word unread is recorded as `capped`, with `ended` false,
  and the analysis refuses it. Give it more training. Never drop it: the runs with a word
  unread are the hard ones.
* **A run whose training fails is recorded as failed, and kept.** Training has failed when
  a run's loss, or one of its weights, has stopped being a finite number. The run is
  closed at that checkpoint as `diverged`, with `ended` false, and the analysis refuses
  it. It is never dropped and never trained under another seed: the runs that blow up are
  the hardest cases, and a seed put in their place would hide them. No cap gives it more
  training either, because the same seeds under the same schedule blow up again at the
  same update. The fault is the learning schedule's: retune it for every learner and train
  every run again.
* **A run is atomic.** `run.json` is written last and its presence means the run is
  complete. A directory without one was interrupted, and its run is trained again from the
  start, in its whole stack. There is no resume.
* **A finished run is reused only for what it was.** :func:`run_fingerprint` hashes the
  settings that decide a run's numbers and nothing else, so adding a learner or changing an
  analysis setting leaves every finished run finished. A capped run is trained again, from
  the start, once the cap is raised past the examples it saw: that is how a run with a word
  unread gets more training. A diverged run is not: its record stands until `force`, or
  until the schedule changes and with it the fingerprint.
* **A run's stack is part of what the run is.** Dropout masks are dealt stack by stack, and
  which masks a run gets follows from its stack's dropout seed, from how many members the
  stack has and from the run's place among them. So the fingerprint holds all three.
  `design.seeds` and `design.stacks` lay the stacks out, and so they are settings a run
  depends on: change either so that a run sits in another stack, and it is another run,
  refused until it is trained again. Adding seeds by adding whole stacks leaves the earlier
  stacks, and so their runs, as they were.
* **The device and the CPU thread count select the noise draw, and so does compiling.**
  None of the three is in the fingerprint, and each changes a run's verdicts the way another
  dropout draw would. The distribution of acquisition points did not move when measured
  (:func:`run_fingerprint` has the numbers), so runs from several machines can share an
  array. A run trained again retraces the earlier one only on the same device, at the same
  thread count, compiled or plain as before. `run.json` records all three.
* **On the card every stack trains compiled.** :func:`train_stack` builds the stacked model
  with `compile` true exactly when the device is a CUDA device (:func:`_compiles_on`), and
  there is no config key for it (outline 4.2). The preflight tries each stack the same way,
  compiling included. Compiled under torch's deterministic algorithms a stack repeats to the
  last bit and an update is about 2.5 times faster. A compiled run and a plain run from the
  same seeds are two draws from one distribution, not the same run.
* **Examples, not epochs.** A checkpoint counts examples seen, `step * batch_size`.
  Configurations differ in how many words they train on, so an epoch is not the same amount
  of experience for two of them.
* **The rate is worked out for every update.** An optimizer keeps a rate until another is
  written into it. `Stacked.step` writes the rate it is handed before it steps, and the
  loop hands it :func:`rate` of the examples seen before that update. A loop that worked
  the rate out once would train every update at the first update's rate: the peak for
  good, or under a warm-up a fraction of it.
* **Building a model reseeds the process.** `Model.__init__` seeds torch from the
  starting-weight seed. The stacked model builds every member and then seeds torch from the
  stack's `dropout` seed, or the masks would follow from the last member's starting
  weights. It is the last BRIDGE object built before the first update: a model built after
  it would move the generator the masks are dealt from.
* **Scoring never touches the model that trains.** A member is scored through a copy, in
  eval mode (`Stacked.member`). So the stacked model is in train mode at every update, with
  dropout on, and a scoring pass draws nothing from the generator behind the masks.
* **Batches are index tensors into one encoding.** The words are encoded once, and the
  batches of an update are cut from that encoding by one `(M, B)` index, a row a member
  (`lexlearn.stack.cut`). BRIDGE's own step methods take contiguous slices of a dataset,
  which cannot express a shuffle of a list that holds a word several times.
* **How often a word is shown is fixed, never drawn.** One pass shows each training word
  `copies` times (the column of the `words` table), in a fresh order. After any number of
  whole passes every learner on the same words has met each word exactly as often.
* **Holdout words are never trained.** They are scored at every checkpoint and nothing else.
  Background words are trained and never scored: they are extra exposure, not columns of `A`.
  Which ones a run trains on is fixed by one number, the learner's `background_words`.

The measured facts in these docstrings were taken at BRIDGE commit `32b66a45`, torch 2.13.0,
on the CPU at 2 threads and on one CUDA device, unless the fact says otherwise. "A tiny
learner" is `tiny_a` of `configs/smoke.yaml` on 32 core words. "The base core" is the 6,309
core words that `configs/base.yaml` selects.

torch, pandas and BRIDGE are imported inside functions, so this module imports in a bare
interpreter.
"""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import json
import logging
import math
import os
import shutil
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from lexlearn import (
    LexlearnError,
    acquisition,
    bridge,
    design,
    paths,
    provenance,
    readout,
    stack,
)
from lexlearn.config import config_hash

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd
    import torch
    from bridge import BridgeEncoding, BridgeTokenizer, Model

    from lexlearn.config import RootConfig, ScheduleConfig
    from lexlearn.design import RunSpec, StackSpec

__all__ = [
    "expected_fingerprint",
    "preflight",
    "rate",
    "reclaim",
    "run_fingerprint",
    "train_run",
    "train_stack",
    "training_copies",
    "training_list",
    "training_words",
    "weights_room",
]

_LOG = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Which words a run trains on, and in what order
# --------------------------------------------------------------------------


def _role(words: pd.DataFrame, role: str) -> list[str]:
    """The words of one role, sorted, so nothing downstream depends on the table's row order."""
    return sorted(str(word) for word in words.loc[words["role"] == role, "word"])


def training_words(spec: RunSpec, words: pd.DataFrame) -> list[str]:
    """The words this run trains on: the core, then the top of the background list.

    The core words come first, sorted. A learner with `background_words: N` then takes the
    `N` background rows of lowest `background_rank`, in rank order. Rank 1 is the word in
    the most children's books (`lexlearn.words.background_list`).

    **How many is the whole of it.** Every configuration with the same `background_words`
    trains on the same words, and a larger set holds every smaller one. So one number says
    which words a learner had, and it is a column of `lexlearn.design.learner_features`.
    Every seed of a configuration trains on the same words too: replicates differ in
    nothing but the seed, which is the exchangeability the seed-split null rests on.

    Why a list and not a draw per learner. A draw makes a learner its options plus a set of
    words nobody named. Measured on a tiny learner: two arms with the same options and the
    same seeds, each trained on its own 7 background words of 15, sharing 4, 24 seeds per
    arm. The word-by-word shift between the arms had a sign-flip p of 0.0001, the floor of
    9,999 flips, with no shift of the mean (p = 0.16). Its spread over words was 0.16 log2
    examples against a seed-to-seed spread of 0.32, and its pattern held between disjoint
    halves of the seeds (r = 0.85). By inference, not by measurement: in an array such a
    shift would sit in the learner-by-word interaction, replicate over seeds, and have no
    learner option to explain it.

    Holdout words are never returned. `LexlearnError` when the table has no core words, when
    the list holds fewer words than the learner asks for, or when the ranks of the
    background rows are not 1 to their count, each once.
    """
    return training_list(words, spec.learner.background_words, f"learner {spec.config!r}")


def training_list(words: pd.DataFrame, wanted: int, asker: str = "a learner") -> list[str]:
    """The training words of any learner with `wanted` background words. The rule itself.

    :func:`training_words` is this function with the size read off a run. It is separate so
    that the words a size stands for can be listed with no run in hand, as the `neighbours`
    table needs. `asker` names who wants them in an error.
    """
    core = _role(words, "core")
    if not core:
        raise LexlearnError("the words table has no core rows, so there is nothing to train on")
    if wanted == 0:
        return core
    listed = words.loc[words["role"] == "background", ["word", "background_rank"]]
    if wanted > len(listed):
        raise LexlearnError(
            f"{asker} asks for {wanted} background words and the words table "
            f"lists {len(listed)}. Lower the learner's `background_words`, or set "
            "`words.background_source` and build the words table again"
        )
    ranks = listed["background_rank"]
    if ranks.isna().any() or sorted(int(rank) for rank in ranks) != list(range(1, len(listed) + 1)):
        raise LexlearnError(
            "the background rows of the words table do not carry the ranks 1 to "
            f"{len(listed)}, each once, so its first {wanted} words are not defined. Build "
            "the table again with `lexlearn words`"
        )
    top = listed.sort_values("background_rank").head(wanted)
    return core + [str(word) for word in top["word"]]


def training_copies(words: pd.DataFrame, training: Sequence[str]) -> np.ndarray:
    """How many times each of `training` appears in one pass: the table's `copies`, int64.

    Aligned with `training`. The counts come from the `words` table and from nowhere else,
    so two runs on the same words show each word equally often whatever their learner or
    seed. `LexlearnError` when a word is missing from the table or has a count under 1.
    """
    column = words.set_index("word")["copies"]
    missing = [word for word in training if word not in column.index]
    if missing:
        raise LexlearnError(
            f"{len(missing)} training words are not in the words table, first {missing[:3]}"
        )
    counts = column.loc[list(training)].to_numpy(dtype=np.int64)
    if counts.size and counts.min() < 1:
        raise LexlearnError(
            "a training word has fewer than 1 copy in the words table, so a pass would skip "
            "it. Build the table again with `lexlearn words`"
        )
    return counts


def _batches(copies: np.ndarray, batch_size: int, rng: np.random.Generator) -> Iterator[np.ndarray]:
    """An endless stream of batches, each `batch_size` indices into the training words.

    `copies[i]` is how many times word `i` appears in the list. Every pass is a fresh
    shuffle of the whole list, repeats included, and the passes are laid end to end before
    they are cut. So one pass shows word `i` exactly `copies[i]` times, no word is ever
    skipped, and every batch is full: a short tail joins the head of the next pass. A batch
    can hold one word twice, within a pass when the word has several copies and across the
    seam of two passes.

    The order is the only thing drawn at random, and it comes from `rng` alone.
    """
    entries = np.repeat(np.arange(copies.size, dtype=np.int64), copies)
    queue = np.empty(0, dtype=np.int64)
    while True:
        while queue.size < batch_size:
            queue = np.concatenate([queue, rng.permutation(entries)])
        yield queue[:batch_size]
        queue = queue[batch_size:]


# --------------------------------------------------------------------------
# The learning rate
# --------------------------------------------------------------------------


def rate(schedule: ScheduleConfig, examples: int) -> float:
    """The learning rate of the update taken after `examples` examples have been seen.

    A function of the examples seen and of nothing else: not of the learner, the seed or
    how long the run goes on. The first update of a run is the one at `examples = 0`.

    With `warm = warmup_updates * batch_size`, the examples the warm-up covers:

    * **Warm-up**, below `warm`: `peak_rate * (examples + batch_size) / warm`. A straight
      line from `peak_rate / warmup_updates` at the first update to the peak at the last
      update of the warm-up, and never above the peak.
    * **Decline**, from `warm` on: `floor_rate + (peak_rate - floor_rate) * 0.5 *
      (1 + cos(pi * progress))`, where `progress` is `(examples - warm) /
      (decline_examples - warm)`, held at 1 once it gets there. Half a cosine from the peak
      down to the floor.
    * **Floor**, from `decline_examples` on: `floor_rate`, for as long as the run trains:
      to the end of the plan, and through any training past it.

    So `decline_examples` is the count of examples seen at which the floor is reached,
    warm-up included. It is not the length of the decline alone.

    Where `floor_rate` equals `peak_rate` there is nothing to decline, and past the warm-up
    the peak is returned as it is, untouched by arithmetic. A constant schedule therefore
    hands the optimizer the very same float at every update.

    `ValueError` when `examples` is negative.
    """
    if examples < 0:
        raise ValueError(f"examples seen cannot be negative, got {examples}")
    warm = schedule.warmup_updates * schedule.batch_size
    if examples < warm:
        return schedule.peak_rate * min(1.0, (examples + schedule.batch_size) / warm)
    if schedule.floor_rate == schedule.peak_rate:
        return schedule.peak_rate
    progress = min(1.0, (examples - warm) / (schedule.decline_examples - warm))
    fall = schedule.peak_rate - schedule.floor_rate
    return schedule.floor_rate + fall * 0.5 * (1.0 + math.cos(math.pi * progress))


# --------------------------------------------------------------------------
# The run's directory
# --------------------------------------------------------------------------


def run_fingerprint(
    spec: RunSpec,
    cfg: RootConfig,
    words: pd.DataFrame,
    training: Sequence[str],
    core: Sequence[str],
    holdout: Sequence[str],
    trained_in: StackSpec,
) -> str:
    """One hash of the settings that decide a run's numbers. 64 hex.

    It covers the learner's options, every key of the learning schedule, the run's two
    seeds, the stack the run trains in, the checkpoint grid, the readout rule, the words
    trained on with how many copies of each, the words scored, and the BRIDGE commit. The
    plan's length is a key of the schedule (`schedule.plan_examples`), so a run trained to
    another length is another run. A schedule key counts whatever the others are:
    `decline_examples` moves the hash even where the floor equals the peak and no update
    depends on it.

    **The stack is part of the run.** `trained_in` is the stack the run trains in as a
    member, and three entries say where that is:

    * `stack`: a digest of the run ids of the stack's members, in stack order. It holds how
      many members the stack has, `M`;
    * `stack_position`: the run's place among them, from 1, as the `design` table counts it;
    * `dropout_seed`: the seed of the generator that deals the stack's dropout masks.

    Which masks a run is dealt follows from the seed, from `M` and from the run's place
    (`lexlearn.stack`). So the same seeds in another stack, at another place or under
    another dropout seed are another draw of the noise, and another run. A mate's own seeds
    are not hashed: no number of this run depends on them. `ValueError` when the run is no
    member of `trained_in`.

    So `design.seeds` and `design.stacks` are not left out. Together they cut a learner's
    replicates into stacks (`lexlearn.design.stack_specs`), and a change of either that
    gives a run other mates, another place or another dropout seed makes it another run.
    From 4 seeds in 2 stacks, 6 seeds or 1 stack does that to every run. 8 seeds in 4
    stacks does not: stacks 1 and 2 hold the runs they held, at the same places, on the
    same dropout seeds.

    It leaves out what a run's numbers do not depend on: the other learners, every analysis
    setting, `checkpoints.keep_weights`, `readout.batch_size` (three batch sizes moved 0 of
    102,600 verdicts) and `extension.max_examples`. The cap is left out on purpose. A run
    that ended under one cap is the same run under a higher one, and a run that did not is
    trained again once the cap is raised past the examples it saw (:func:`train_stack`).

    **It also leaves out the device, the CPU thread count and compiling, and those do change
    a run.** They select the noise draw. Two runs with one fingerprint agree verdict for
    verdict only on the same device, at the same thread count, and both compiled or both
    plain. There a stack repeats to the last bit: one trained twice on the CPU left the
    same bytes in every file. A compiled stack deals its dropout masks in another way than
    a plain one (`lexlearn.stack`), so the same seeds compiled and plain are two draws. The
    size of the change was measured on a tiny learner with each run trained by itself on
    BRIDGE's training pipeline, not in a stack, starting weights bitwise equal in every
    pair:

    * the same device and thread count twice, 8 seeds: 0 of 9,360 verdicts differ on the CPU
      and 0 of 9,520 on CUDA;
    * 1 CPU thread against 2, 24 seeds: 184 of 28,280 verdicts differ, in 22 of the runs;
    * the CPU against CUDA, 24 seeds: 949 of 27,640 verdicts differ, in all 24 runs.

    The distribution of acquisition points did not move. Per run, the mean acquisition point on CUDA
    minus on the CPU was -0.007 log2 examples with a standard error of 0.008 over 96 paired
    seeds, and another dropout draw on the CPU gave -0.003 with 0.010. One thread minus two
    was 0.000 with 0.004 over 24. So runs from several machines can share an array, and no
    run can be recomputed verdict for verdict on another machine. `run.json` records both,
    as `device` and `threads`.

    Compiling was measured on the study's card (outline 4.2), with a stack of eight seeds of
    the small learner trained to 2^21 examples: over four pairs of runs from the same seeds,
    compiled minus plain was -0.005 doublings with a standard error of 0.014, and the
    variance of an acquisition point across the eight seeds was 0.117 to 0.157 in four
    compiled runs and 0.128 to 0.141 in five plain ones. `run.json` records it as
    `compiled`.
    """

    def digest(items: Sequence[str]) -> str:
        return hashlib.sha256("\n".join(items).encode("utf-8")).hexdigest()

    if spec not in trained_in.members:
        raise ValueError(
            f"run {spec.run_id} is no member of stack {trained_in.stack_id}, whose members "
            f"are {[member.run_id for member in trained_in.members]}. Its fingerprint would "
            "name a stack it does not train in"
        )
    body: dict[str, Any] = {
        "learner": spec.learner.options(),
        "schedule": cfg.schedule.model_dump(mode="json"),
        "init_seed": spec.init_seed,
        "order_seed": spec.order_seed,
        "stack": digest([member.run_id for member in trained_in.members]),
        "stack_position": trained_in.members.index(spec) + 1,
        "dropout_seed": trained_in.dropout_seed,
        "first_examples": cfg.checkpoints.first_examples,
        "per_doubling": cfg.checkpoints.per_doubling,
        "readout_rule": cfg.readout.rule,
        "training": digest(training),
        "copies": digest([str(count) for count in training_copies(words, training)]),
        "core": digest(core),
        "holdout": digest(holdout),
        "bridge_sha": provenance.bridge_commit(),
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def expected_fingerprint(spec: RunSpec, cfg: RootConfig, words: pd.DataFrame) -> str:
    """The fingerprint a run of `spec` carries under `cfg` and the `words` table. 64 hex.

    It works the run's training, core and holdout words out of the table, finds the stack
    of the design that holds the run (`lexlearn.design.stack_of`), and hands them to
    :func:`run_fingerprint`. :func:`train_stack` gives each member the fingerprint of the
    same function on the same lists and on the stack it trains, which it has checked is the
    design's. So a run on disk was trained under these settings, in the stack this config
    puts it in, when the `fingerprint` in its `run.json` equals this value. Nothing is
    trained and no BRIDGE object is built.

    `LexlearnError` as :func:`training_words` raises it, and when no stack of the design
    holds the run.
    """
    return run_fingerprint(
        spec,
        cfg,
        words,
        training_words(spec, words),
        _role(words, "core"),
        _role(words, "holdout"),
        design.stack_of(spec, cfg),
    )


def _finished(spec: RunSpec, fingerprint: str, max_examples: int) -> bool:
    """Whether the run on disk can stand for the run asked for.

    False when it has no `run.json`. `LexlearnError` when it has one with another
    fingerprint: its numbers answer a different question, and training over it would destroy
    them without being asked to. A run trained in another stack is such a run. False for a
    capped run when the cap now lies past the examples the run saw: it is owed more
    training. True otherwise: for a run that ended, for a capped run under a cap it has
    already passed, and for a diverged run under any cap.

    The cap is compared with `examples_seen`, not with the cap the run stopped under. A
    capped run stops at the first checkpoint at or past its cap, so it has usually seen more
    than the cap. A higher cap that is still no more than that count would stop the run at
    the very same checkpoint, and training it again would only repeat it.

    **A diverged record stands under every cap.** Its loss or one of its weights stopped
    being a finite number (:func:`train_stack`), and more examples do not mend that.
    Training repeats: on the device and at the thread count of the record, compiled or plain
    as it was, the same seeds under the same schedule take the same updates and blow up at
    the same one. Called owed training, a diverged run would train its whole stack again on
    every call, to the same record. Two things train it again. `force`, under which this
    function is not asked. And another learning schedule, which is another fingerprint: the
    refusal above, whose message names `force`. On another device or thread count, or
    compiled where it was plain, the same seeds are another draw of the noise
    (:func:`run_fingerprint`). A member that came through there would be a run put in the
    place of the one that failed, which is what is never done.

    A record's `compiled` is not read here, nor its `device`: neither is in the fingerprint,
    so a run trained compiled on the card stands for the same run asked for on the CPU.
    """
    record = paths.run_record(spec.run_id)
    if not record.is_file():
        return False
    body = json.loads(record.read_text(encoding="utf-8"))
    then = body.get("fingerprint")
    if then != fingerprint:
        raise LexlearnError(
            f"run {spec.run_id} is finished, and was trained under other settings "
            f"(fingerprint {str(then)[:12]} then, {fingerprint[:12]} now: the learner, the "
            "learning schedule, the words, the checkpoint grid, the readout or the stack "
            "the run trains in changed, and design.seeds and design.stacks lay out the "
            f"stacks). Delete {record.parent} to train it under these, or train with force. "
            "A changed readout rule means training again too: nothing rescores saved "
            "weights under another rule"
        )
    if body["status"] == "diverged":
        return True
    if not body["ended"] and max_examples > int(body["examples_seen"]):
        return False
    return True


def _start_over(run_id: str) -> Path:
    """The run's directory, empty. Whatever an earlier attempt left in it is removed.

    `run.json` goes first. If the removal is itself interrupted, what is left has no record
    and so still reads as a run that did not finish.

    The run's saved weights go too, wherever they are kept (`paths.run_weights_dir`). An
    earlier attempt that ran longer would otherwise leave later checkpoints behind, and they
    would sit beside this attempt's as if they were its own.
    """
    directory = paths.run_dir(run_id)
    directory.mkdir(parents=True, exist_ok=True)
    paths.run_record(run_id).unlink(missing_ok=True)
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():
            shutil.rmtree(entry)
        else:
            entry.unlink()
    kept = paths.run_weights_dir(run_id)
    if kept.is_dir():
        shutil.rmtree(kept)
    return directory


def weights_room(
    specs: Sequence[RunSpec], cfg: RootConfig, parameters: dict[str, int]
) -> tuple[int, int, Path]:
    """Can the saved weights of these runs fit? Returns `(needed, free, where)`, in bytes.

    `needed` is what the runs keep if every one trains to `extension.max_examples`: one
    file per scored checkpoint under `keep_weights: all`, one per checkpoint of the coarser
    grid and one for the last under a number (:func:`_saves`), one per run under `final`,
    nothing under `none`. A file is four bytes a weight. `parameters` maps a learner's name to its
    count of weights. A run that ends at its plan keeps less, so this is the most it can be.

    **Runs are counted, not stacks, and only those that will write.** Weights are saved
    member by member, each to its own folder. `specs` are the runs with no record yet: for
    a queue of stacks, the members of its stacks that have none. A member whose record
    stands is never saved again, also when its stack trains again for a mate that is owed
    training: it rides along (:func:`train_stack`). So a stack whose members all have their
    record adds nothing to `needed`, and an empty `specs` needs no room at all.

    `free` is the space left on the drive that holds `where`: `paths.WEIGHTS_DIR` when
    `$LEXLEARN_WEIGHTS_DIR` is set, else the runs folder.

    `LexlearnError` when `$LEXLEARN_WEIGHTS_DIR` names a folder that is not there. It is
    never created here: an unmounted drive leaves an empty mount point, and a folder made on
    it would fill the system disk instead. And `LexlearnError` when `needed` is more than
    `free`: a disk that fills up stops every run that is writing to it, hours in.
    """
    where = paths.WEIGHTS_DIR
    if where is not None and not where.is_dir():
        raise LexlearnError(
            f"{paths.ENV_WEIGHTS_DIR} names {where}, which is not there. Is the drive "
            "mounted? The folder is never created for you, so that weights cannot land on "
            "another disk by accident. Make it once on the drive itself"
        )
    if where is None:
        where = paths.RUNS_DIR
        where.mkdir(parents=True, exist_ok=True)
    keep, saves = cfg.checkpoints.keep_weights, _saves(cfg)
    kept = 0
    if keep != "none":
        for step in acquisition.checkpoint_steps(
            cfg.checkpoints.first_examples, cfg.checkpoints.per_doubling, cfg.schedule.batch_size
        ):
            kept += saves(step)
            if step * cfg.schedule.batch_size >= cfg.extension.max_examples:
                break
        kept += not saves(step)  # the last, written when the member closes
    needed = sum(kept * 4 * parameters[spec.config] for spec in specs)
    free = shutil.disk_usage(where).free
    if needed > free:
        raise LexlearnError(
            f"the {len(specs)} runs still to train keep up to {needed / 1e9:.0f} GB of weights "
            f"and {where} has {free / 1e9:.0f} GB free. Point {paths.ENV_WEIGHTS_DIR} at a "
            "larger drive, or keep fewer of them with `checkpoints.keep_weights`"
        )
    return needed, free, where


def _saves(cfg: RootConfig) -> Callable[[int], bool]:
    """Whether the weights scored at a step are saved as they are scored. One call a step.

    `all` saves at every checkpoint. A number `N` saves at the checkpoints of the grid of `N`
    a doubling. The scored grid holds every one of them: `N` divides `per_doubling`, so both
    grids aim at the same examples there and round them alike
    (:func:`lexlearn.acquisition.checkpoint_steps`). `final` and `none` save nothing as they
    go. The one file of `final` is written when the member closes (:func:`_close`), and so is
    the last checkpoint under a number when the coarser grid does not hold it.
    """
    keep = cfg.checkpoints.keep_weights
    if keep == "all":
        return lambda step: True
    if not isinstance(keep, int):
        return lambda step: False
    on_grid = set()
    for step in acquisition.checkpoint_steps(
        cfg.checkpoints.first_examples, keep, cfg.schedule.batch_size
    ):
        on_grid.add(step)
        if step * cfg.schedule.batch_size >= cfg.extension.max_examples:
            break  # no run is scored past the first checkpoint at or past the cap
    return on_grid.__contains__


def _weights_file(run_id: str, examples: int) -> Path:
    """Where the weights scored at `examples` go. Zero padded, so names sort in training order."""
    return paths.run_weights_dir(run_id) / f"ckpt-{examples:010d}.pt"


def _as_recorded(loss: float) -> float | None:
    """A mean training loss as `run.json` holds it: the float itself, or None when it is
    not finite.

    JSON has no number that is not finite. Python's writer spells one as a bare `NaN` or
    `Infinity`, which no strict reader of JSON takes, so one such entry would make the
    whole record unreadable outside Python. None is written as `null`. It stands for
    not-a-number and for either infinity alike: the record says that the mean was not a
    finite number, and not which kind it was.

    The record is written through this function (:func:`_close`), and a training is set
    against a record through it (:func:`_retrace`), so the two cannot come to differ.
    """
    return loss if math.isfinite(loss) else None


def _write_record(run_id: str, body: dict[str, Any]) -> Path:
    """Write `run.json`, key-sorted, in one move. Half a record must never exist.

    The file is JSON as any reader takes it. `ValueError` when `body` holds a float that is
    not finite, raised before anything is written: Python would spell it as a token that
    is not JSON.
    """
    record = paths.run_record(run_id)
    text = json.dumps(body, indent=2, sort_keys=True, allow_nan=False) + "\n"
    temporary = record.with_name(record.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, record)
    return record


# --------------------------------------------------------------------------
# Before the first update and after the last checkpoint
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class _Prepared:
    """What :func:`_prepare` hands the loop: one stack's words, and where each member stands.

    The members of a stack are replicates of one learner. They train on the same words and
    are scored on the same words, so everything here but the last two fields is theirs in
    common.

    * `core` and `holdout`: the scored words, each list sorted. A run is scored on the core
      then the holdout, so a row of verdicts is `core + holdout` long.
    * `training`: the words trained on (:func:`training_words`). `copies` is how often one
      pass shows each of them (:func:`training_copies`), aligned with it.
    * `taught` and `scored`: `training` and `core + holdout` as BRIDGE encodes them, one row
      a word (`lexlearn.bridge.encode_words`). Each list is encoded once, however many
      members there are.
    * `config_hash`: `lexlearn.config.config_hash` of the config, for the trajectory's
      sidecar and for `run.json`.
    * `fingerprints`: each member's own :func:`run_fingerprint` in this stack, by run id.
    * `finished`: by run id, whether the run on disk stands for the run asked for
      (:func:`_finished`). False for every member under `force`. The directory of a member
      that stands is left alone. The directory of every other member is the caller's to
      empty (:func:`_start_over`).

    Compared by identity (`eq=False`): it holds an array and tensors.
    """

    core: list[str]
    holdout: list[str]
    training: list[str]
    copies: np.ndarray
    taught: BridgeEncoding
    scored: BridgeEncoding
    config_hash: str
    fingerprints: dict[str, str]
    finished: dict[str, bool]


def _refuse_a_stack_the_design_does_not_hold(spec: StackSpec, cfg: RootConfig) -> None:
    """`ValueError` unless `spec` is, field for field, a stack of the design `cfg` gives.

    The design's stacks are `lexlearn.design.stack_specs(cfg)`. A stack is one of them when
    its id, its learner, its members in order, each with its own two seeds, and its dropout
    seed are all the design's. The error names the first field that is not, or says that
    the design holds no stack of that id.

    Why it is asked. A member's fingerprint and its record say which stack it trained in,
    and the `design` table says where every run sits. Training some of a stack's members,
    the members in another order, or the stack on another dropout seed would deal every
    member other masks than the design gives it, under a record that reads like any other.
    """
    held = {known.stack_id: known for known in design.stack_specs(cfg)}.get(spec.stack_id)
    if held == spec:
        return
    if held is None:
        how = "the design holds no stack of that id"
    else:
        differs = next(
            field.name
            for field in dataclasses.fields(spec)
            if getattr(spec, field.name) != getattr(held, field.name)
        )
        how = f"its `{differs}` is not what the design gives that stack"
        if differs == "members":
            how += (
                f" (here {[member.run_id for member in spec.members]}, in the design "
                f"{[member.run_id for member in held.members]}, each with its own learner "
                "and seeds)"
            )
    raise ValueError(
        f"stack {spec.stack_id} is not a stack of the design this config gives: {how}. A "
        "run's fingerprint and record say which stack it trained in, so a stack is trained "
        "only as the design lays it out. Take the stack and the config from one call of "
        "lexlearn.design.stack_specs"
    )


def _prepare(
    spec: StackSpec,
    cfg: RootConfig,
    words: pd.DataFrame,
    tokenizer: BridgeTokenizer,
    *,
    force: bool,
) -> _Prepared | None:
    """What comes before the first update of one stack.

    The members of `spec` are replicates of one learner. They train on the same words, so
    the lists, the copies and the two encodings are made once for all of them. Each member
    has its own fingerprint and its own answer to whether it is finished.

    Returns None when every member is finished and `force` is off. Nothing was encoded then.

    **It reads, refuses and encodes, and changes nothing.** No directory is made and no
    file is written or removed, whether the call returns or raises: a refused call costs no
    run a file. The caller empties the directory of each member that is not finished
    (:func:`_start_over`), once nothing can refuse the stack any more. No model is built,
    and no number is drawn from torch's, numpy's or Python's generator, so the caller's own
    seeding is the first thing to touch them.

    **The order is the contract.** Each stage below can refuse, and a call wrong in two
    ways is refused for the earlier of the two.

    1. Torch's deterministic algorithms are on: `LexlearnError` otherwise. Every run of the
       study trains with them (outline 4.2), so that the same seeds give the same run, and
       `lexlearn.bridge.configure_bridge_device` is what switches them on.
    2. The stack is one the design holds: `ValueError` otherwise
       (:func:`_refuse_a_stack_the_design_does_not_hold`). A stack of the design holds
       replicates of one learner of the config, so nothing more is asked of its members.
    3. The word lists. `LexlearnError` as :func:`training_words` raises it, then when the
       table has no holdout words.
    4. Every member's fingerprint in this stack and then, unless `force`, whether each
       member is finished. `LexlearnError` as :func:`training_copies` and :func:`_finished`
       raise it: a training word with no copy, a run finished under other settings or in
       another stack.
    5. The copies and the two encodings, made only when some member is owed training.
       `LexlearnError` when BRIDGE cannot take a word.
    """
    import torch

    if not torch.are_deterministic_algorithms_enabled():
        raise LexlearnError(
            "torch's deterministic algorithms are off, and every run of the study trains "
            "with them on: without them the same seeds do not give the same run (outline "
            "4.2). Call lexlearn.bridge.configure_bridge_device before building or training "
            "anything. It switches them on"
        )
    _refuse_a_stack_the_design_does_not_hold(spec, cfg)
    members = spec.members
    core, holdout = _role(words, "core"), _role(words, "holdout")
    training = training_words(members[0], words)
    if not holdout:
        raise LexlearnError(
            "the words table has no holdout rows. Every run's record reports holdout "
            "accuracy, and with no holdout word there is none to report"
        )
    hashed = config_hash(cfg)
    fingerprints = {
        member.run_id: run_fingerprint(member, cfg, words, training, core, holdout, spec)
        for member in members
    }
    finished = {
        member.run_id: not force
        and _finished(member, fingerprints[member.run_id], cfg.extension.max_examples)
        for member in members
    }
    if all(finished.values()):
        return None
    copies = training_copies(words, training)
    taught = bridge.encode_words(tokenizer, training)
    scored = bridge.encode_words(tokenizer, core + holdout)
    return _Prepared(
        core=core,
        holdout=holdout,
        training=training,
        copies=copies,
        taught=taught,
        scored=scored,
        config_hash=hashed,
        fingerprints=fingerprints,
        finished=finished,
    )


def _close(
    spec: RunSpec,
    cfg: RootConfig,
    ready: _Prepared,
    *,
    model: Model,
    tokenizer: BridgeTokenizer,
    status: str,
    checkpoints: list[int],
    losses: list[float],
    correct: np.ndarray,
    weights: list[str],
    started: float,
    trained_in: StackSpec,
    compiled: bool,
) -> Path:
    """What comes after a member's last checkpoint: its files, in order. Returns `run.json`.

    `spec` is one of the runs `ready` was prepared for: `KeyError` otherwise, raised before
    anything is written. `model` holds the weights scored at the last checkpoint. `status`
    is how the run stopped: `ended`; `capped` when it reached the cap with a core word
    never read right; or `diverged` when its loss or one of its weights stopped being a
    finite number. Only an `ended` run has a `core_read_at`.
    `checkpoints`, `losses` and `correct` are its history, one entry per checkpoint: the
    examples seen, the mean training loss since the checkpoint before, and the verdicts,
    bool `(C, len(core) + len(holdout))` with the core's columns first. A loss that is not
    finite is written as null (:func:`_as_recorded`). `weights` names the files kept so
    far: one per checkpoint under `keep_weights: all`, one per checkpoint of the coarser grid
    under a number, none otherwise. `started` is the
    caller's `time.perf_counter()` from before it prepared the stack, and `wall_seconds`
    counts from there.

    `trained_in` is the stack the run trained in as a member. The record's four keys that
    say where the run sat are read off it and off the run's place among its members.
    `ValueError` when the run is no member of the stack, raised before anything is written.
    `compiled` is whether that stack trained compiled (`Stacked.compiled`): `model` is a
    plain copy of the member and cannot say.

    Three writes, in this order, each under the run's own id:

    1. Under `keep_weights: final`, the weights of `model`. Under a number, the same when the
       coarser grid does not hold the last checkpoint, so the last is always kept.
    2. The trajectory and its sidecar.
    3. `run.json`, in one move.

    `run.json` means the run is complete, so it comes last. A call that dies before it
    leaves a directory that reads as interrupted, and no record names a table or a weights
    file that is not there.

    Nothing is read from or written to another run's directory, and nothing is drawn from
    torch's generator: closing one run leaves every other run, and the dropout stream, as
    they were.

    The keys of the record are listed under :func:`train_stack`.
    """
    import pandas as pd
    import torch

    fingerprint = ready.fingerprints[spec.run_id]  # a run that was not prepared stops here
    if spec not in trained_in.members:
        raise ValueError(
            f"run {spec.run_id} is no member of stack {trained_in.stack_id}, whose members "
            f"are {[member.run_id for member in trained_in.members]}. Its record would "
            "name a stack it did not train in"
        )
    core, holdout = ready.core, ready.holdout
    examples = checkpoints[-1]
    kept = list(weights)
    last = _weights_file(spec.run_id, examples)
    if cfg.checkpoints.keep_weights not in ("all", "none") and last.name not in kept:
        kept.append(bridge.save_weights(model, last).name)

    core_correct = correct[:, : len(core)]
    core_read_at = None
    if status == "ended":
        # Each word's first right checkpoint. The latest of them is where the last was read.
        core_read_at = checkpoints[int(core_correct.argmax(axis=0).max())]
    last_doubling = correct[-cfg.checkpoints.per_doubling :, len(core) :]
    n_scored = len(core) + len(holdout)
    trajectory = pd.DataFrame(
        {
            "run_id": pd.array([spec.run_id] * correct.size, dtype="string"),
            "checkpoint": np.repeat(np.asarray(checkpoints, dtype=np.int64), n_scored),
            "word": pd.array((core + holdout) * len(checkpoints), dtype="string"),
            "correct": correct.reshape(-1),
        }
    )
    provenance.write_table(
        "trajectory",
        trajectory,
        stage="train",
        config_hash=ready.config_hash,
        inputs=[],
        path=paths.run_trajectory(spec.run_id),
    )
    return _write_record(
        spec.run_id,
        {
            "run_id": spec.run_id,
            "config": spec.config,
            "seed": spec.seed,
            "status": status,
            "ended": status == "ended",
            "examples_seen": examples,
            "n_checkpoints": len(checkpoints),
            "core_read_at": core_read_at,
            "holdout_accuracy": float(last_doubling.mean()),
            "n_forgotten": int(acquisition.forgotten(core_correct).sum()),
            "wall_seconds": time.perf_counter() - started,
            "fingerprint": fingerprint,
            "config_hash": ready.config_hash,
            "max_examples": cfg.extension.max_examples,
            "learner": spec.learner.model_dump(mode="json"),
            "schedule": cfg.schedule.model_dump(mode="json"),
            "init_seed": spec.init_seed,
            "order_seed": spec.order_seed,
            "stack_id": trained_in.stack_id,
            "stack_position": trained_in.members.index(spec) + 1,
            "stack_members": [member.run_id for member in trained_in.members],
            "dropout_seed": trained_in.dropout_seed,
            "readout_rule": cfg.readout.rule,
            "n_training_words": len(ready.training),
            "pass_examples": int(ready.copies.sum()),
            "n_core": len(core),
            "n_holdout": len(holdout),
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "checkpoints": checkpoints,
            "loss": [_as_recorded(loss) for loss in losses],
            "weights": kept,
            "weights_dir": str(paths.run_weights_dir(spec.run_id)),
            "bridge": bridge.bridge_provenance(tokenizer),
            "device": str(model.device),
            "threads": torch.get_num_threads(),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "compiled": compiled,
        },
    )


# --------------------------------------------------------------------------
# The stack
# --------------------------------------------------------------------------


@dataclasses.dataclass(slots=True)
class _History:
    """What an open member's record is made from: one entry per checkpoint so far.

    `losses` are the member's own mean training losses, `verdicts` its own rows of right and
    wrong over the scored words, and `weights` the names of the files kept for it. A member
    has one of these from the first update until it closes and none after, so a member that
    rides on as a passenger has nowhere to be recorded.
    """

    losses: list[float] = dataclasses.field(default_factory=list)
    verdicts: list[np.ndarray] = dataclasses.field(default_factory=list)
    weights: list[str] = dataclasses.field(default_factory=list)


def _compiles_on(device: torch.device) -> bool:
    """Whether a stack on `device` trains compiled: true on a CUDA device, false anywhere else.

    The outline's rule (4.2): every run of the study trains compiled on the card, with
    torch's deterministic algorithms on. There it repeats to the last bit, makes an update
    about 2.5 times faster, and leaves the distribution of acquisition points as it was. No
    config key changes the answer. :func:`train_stack` and the preflight's trial both ask it
    of the device the tokenizer was built on, which is the device BRIDGE builds every model
    on, and hand the answer to `lexlearn.stack.Stacked` as `compile`.
    """
    return device.type == "cuda"


def _generator_states(device: torch.device) -> dict[str, torch.Tensor]:
    """The state of each torch generator a stack on `device` depends on, by what it is called.

    Torch's own generator, always. On a CUDA device that device's generator as well: a
    number drawn on the card moves the card's generator and leaves the other where it was.
    Each state is a copy. Two readings are equal only when no number was drawn from the
    generator and nothing seeded it in between: a generator seeded again with the seed it
    already had is back at the start of its stream, and its state says so.
    """
    import torch

    states = {"torch's generator": torch.get_rng_state()}
    if device.type == "cuda":
        states[f"torch.cuda's generator on {device}"] = torch.cuda.get_rng_state(device)
    return states


def _refuse_a_moved_generator(
    then: dict[str, torch.Tensor], device: torch.device, stack_id: str, when: str
) -> None:
    """`LexlearnError` when a generator is not in the state `then` holds for it.

    `then` is an earlier reading of :func:`_generator_states` on `device`, and `when` says
    what happened between that reading and this call. The error names the stack, the
    generator, how many bytes of its state moved and when.

    The dropout masks of every member of a stack are dealt from torch's one generator
    (`lexlearn.stack`). Whatever else draws from it, or seeds it, changes the masks of every
    member from that point on. Nothing raises on its own account: the stack trains on, to
    records that no second training would give.
    """
    for name, now in _generator_states(device).items():
        moved = int((then[name] != now).sum())
        if moved:
            raise LexlearnError(
                f"stack {stack_id}: {name} moved {when}. {moved} of the {now.numel()} bytes "
                "of its state are not what they were. Every dropout mask of every member is "
                "dealt from it, so nothing but the stack's own updates may draw a number "
                "from it or seed it while the stack trains: from here on every member would "
                "be dealt other masks, and the stack trained again would not give these "
                "records. Building or loading a model seeds it (lexlearn.bridge.build_model, "
                "load_weights), and so does torch.manual_seed. A member that closed before "
                "this keeps its record: it was made from updates taken before the generator "
                "moved. Find what moved it, then train the stack again"
            )


def _diverged(engine: stack.Stacked) -> list[bool]:
    """For each member of a stack, in order, whether its training has left the finite numbers.

    A member has diverged when either of two things holds at the call:

    * its flag is set: some update so far was taken from a loss of that member that was
      not finite (`Stacked.bad`, which the stacked model sets and never clears);
    * one of its weights is not finite.

    **Why the weights are read as well.** The flag is of the loss an update was taken
    from, not of the weights the update leaves behind. A backward pass can overflow where
    the loss did not. That update leaves weights that are not finite under a flag that is
    still off, and the flag turns one update later, at the next loss. Measured on a tiny
    learner at constant learning rates of 40,000 to 1e20, where its training blows up: in
    6 of 48 blow-ups the weights went one update before the loss, and in the other 42 the
    two went at the same update. And through this trainer at a rate of 60,000: two
    members of three closed as `diverged` at the checkpoint of their sixth update, on
    three finite losses, with some 11,000 of their 94,323 weights not finite and their
    flags still off. Their first loss that was not finite came with the seventh update.
    By inference, not by measurement: read by its flag alone, such a member is scored at
    that checkpoint on weights that mean nothing, and where the checkpoint is one that
    ends it, it closes as `ended` on them.

    **Why the flag is read as well.** It is the stacked model's own record of a loss that
    was not finite, and such a loss need not reach the weights. A sum of finite terms can
    overflow to infinity while every gradient stays finite. That order was not seen in
    the 48, where every loss that failed was not-a-number.

    One reading of the device, and nothing drawn from torch's generator.
    """
    import torch

    failed = engine.bad.clone()
    for weights in engine.params.values():
        failed |= ~torch.isfinite(weights).reshape(len(failed), -1).all(dim=1)
    return failed.tolist()


def _retrace(
    spec: StackSpec,
    position: int,
    record: dict[str, Any],
    examples: int,
    loss: float,
    device: torch.device,
    compiled: bool,
) -> None:
    """Refuse a stack in which a member whose record stands does not repeat that record.

    `record` is the `run.json` of the member at `position` (`m`, from 0), `examples` the
    examples seen at the checkpoint just reached, and `loss` the member's mean training
    loss since the checkpoint before, from this training. Where the record lists that
    checkpoint, its `loss` entry there must be the entry this training would write
    (:func:`_as_recorded`): this very float64 where the mean is finite, and null where it
    is not. JSON hands a float64 back exactly, so two finite losses are compared with no
    allowance. Where the record does not list the checkpoint the member closed earlier,
    and there is nothing to compare.

    **An entry that is not finite.** A diverged member's record can end on a null: the mean
    over the stretch in which its loss stopped being finite. A float that is not a number
    equals nothing, itself included, so compared as floats such a member could never
    retrace. Compared as written it can, and no looser than any other entry. A null is
    repeated by a mean that is not finite and by no finite one. A recorded number is
    repeated by the same float64 and by no mean that is not finite. The one thing the
    comparison does not see is what the record does not hold: whether a mean that was not
    finite was not-a-number or an infinity. Every entry before a null is a finite float,
    held to the last bit like any member's.

    Why it is asked. When some members of a stack have records and others are owed training,
    the whole stack trains again from its start and the recorded members ride along. If the
    recorded members' losses come out as recorded, this is the same training as the one
    their records came from, and the members it trains belong beside them. If not, it is
    another draw of the noise, as another device, CPU thread count or way of compiling
    gives. Members trained in it would have had two draws where their mates had one.

    A standing record is of this stack: its fingerprint, which holds the stack, the
    member's place and the dropout seed, was matched before the first update
    (:func:`_finished`). So the stack is not compared again here. What the fingerprint
    leaves out is.

    **What a mismatch can come from.** A stack repeats to the last bit only under the
    conditions of the training it repeats: the same device, the same CPU thread count,
    deterministic algorithms on, compiled or plain as before, and the same build of torch
    and of the libraries below it. A compiled stack and a plain one deal their dropout masks
    in different ways, and another build of torch or of the compiler it drives makes other
    kernels. `device` and `compiled` are those of the stack that trains now.

    `LexlearnError` on a loss that differs. It names the stack, the member and the
    checkpoint, both losses, the conditions a stack repeats under, and each one the record
    names that is not the present one: `device`, `threads`, `deterministic`, `compiled`,
    and the build of torch (`torch_version` of the record's `bridge`).
    """
    import torch

    if examples not in record["checkpoints"]:
        return
    then = record["loss"][record["checkpoints"].index(examples)]
    if then == _as_recorded(loss):
        return
    held = "null, which stands for a loss that is not finite," if then is None else repr(then)
    recorded = {
        "device": record.get("device"),
        "threads": record.get("threads"),
        "deterministic": record.get("deterministic"),
        "compiled": record.get("compiled"),
        "torch": (record.get("bridge") or {}).get("torch_version"),
    }
    present = {
        "device": str(device),
        "threads": torch.get_num_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "compiled": compiled,
        "torch": str(torch.__version__),  # a str, as the record holds it
    }
    changed = [
        f"{key} was {recorded[key]!r} and is {now!r}"
        for key, now in present.items()
        if recorded[key] != now
    ]
    conditions = (
        f"Of the conditions the record names, these are not the present ones: {'; '.join(changed)}"
        if changed
        else "The device, the thread count, the deterministic setting, compiling and the "
        "build of torch that the record names are the present ones, so what differs is "
        "something the record does not name, such as the card itself or a library below torch"
    )
    member = spec.members[position]
    raise LexlearnError(
        f"stack {spec.stack_id}: member {member.run_id}, at place {position + 1} of "
        f"{len(spec.members)}, does not retrace its record at the checkpoint of {examples} "
        f"examples. Its run.json holds a mean training loss of {held} there and this "
        f"training gave {loss!r}. A member whose record stands rides along from the first "
        "update while its mates train, and its losses must come out as recorded, bit for "
        "bit. Otherwise this is another draw of the stack than the one its record came "
        "from, and the members it trains would not belong beside it. A stack repeats only "
        "on the same device, at the same CPU thread count, with deterministic algorithms "
        "on, compiled or plain as before, and under the same build of torch, CUDA and the "
        f"compiler of compiled kernels. {conditions}. Train the stack with force to train "
        "every member again: that replaces every member's files, this record included"
    )


def train_stack(
    spec: StackSpec,
    cfg: RootConfig,
    words: pd.DataFrame,
    tokenizer: BridgeTokenizer,
    *,
    force: bool = False,
) -> list[Path]:
    """Train the members of one stack together. Returns each member's `run.json`, in order.

    `spec` is one stack of the design (`lexlearn.design.StackSpec`): the replicates of one
    learner that train as one stacked model (`lexlearn.stack.Stacked`). A **member** is one
    of them: a whole run, with its own starting weights, its own order of words, its own
    updates and its own record. `M` is how many members the stack has and `m` a member's
    position in it, from 0. `words` is the `words` table and `tokenizer` the process's one
    tokenizer, built after the device was configured. The members train on
    :func:`training_words`, and each is scored on the core words then the holdout words,
    each list sorted.

    **A stack whose records all stand is not trained again.** A member's record stands when
    its `run.json` exists with the fingerprint the member has in this stack
    (:func:`run_fingerprint`). With every record standing the call returns at once. A
    record with another fingerprint raises `LexlearnError`: that run was trained under
    other settings, or in another stack. A changed `readout.rule` is another fingerprint,
    so it means training again: nothing rescores saved weights under another rule.

    **Every update** is one batch of `schedule.batch_size` words a member, taken by AdamW
    at `schedule.weight_decay` and at the learning rate :func:`rate` gives for the examples
    seen before it. The rate is the same for every member and is written into the optimizer
    before each update.

    **A member leaves a run's directory behind** (:func:`_close`): the trajectory, the
    weights and `run.json`. Weights are saved per `checkpoints.keep_weights`, as
    `ckpt-<examples>.pt` in `lexlearn.paths.run_weights_dir`: `all` at every checkpoint, a
    number `N` at the checkpoints of the grid of `N` a doubling and at the member's last,
    `final` at the member's last one only,
    `none` nowhere. The trajectory is written when the member closes and
    `run.json` after it, so `run.json` never describes a table that is not there.

    `run.json` is key-sorted and holds:

    * what the run was: `run_id`, `config`, `seed`, `learner` (the whole `LearnerConfig`),
      `schedule` (the whole `ScheduleConfig` it trained under, the plan's length in it),
      `init_seed`, `order_seed`, `fingerprint`, `config_hash`, `max_examples` (the cap it
      ran under), `readout_rule`, `n_training_words`, `pass_examples` (the examples in one
      pass of the list, copies included), `n_core`, `n_holdout`, `parameters`, `bridge`
      (`lexlearn.bridge.bridge_provenance`), `device`, `threads` (torch's CPU thread count,
      which with the device selects the noise draw), `deterministic` (whether torch's
      deterministic algorithms were on when the run closed, which they must be to train),
      `compiled` (whether its stack trained compiled, as every stack on a card does: the
      stacked model's own `compiled`);
    * where it trained: `stack_id` (the stack's id, `<config>-k<index>`), `stack_position`
      (the member's place among the stack's members, from 1, as the `design` table counts
      it: `m + 1`), `stack_members` (the run ids of every member, in stack order) and
      `dropout_seed` (the seed of the generator that dealt the stack's dropout masks).
      Which masks the member was dealt follows from the seed, from how many members the
      stack has and from the member's place among them (`lexlearn.stack`);
    * how it stopped: `status` (`ended`, `capped` or `diverged`), `ended`, `examples_seen`,
      `n_checkpoints`, `core_read_at`, `holdout_accuracy`, `n_forgotten`, `wall_seconds`;
    * its history, one entry per checkpoint: `checkpoints` (examples seen), `loss`, and
      `weights` (the names of the files kept), with `weights_dir`, the folder they are in.

    `core_read_at` is the examples seen at the checkpoint where the run's last core word
    was first read right, and null for a run that has not ended. The plan's length less
    this is the room the plan left the run. A run that trained past its plan has it at its
    last checkpoint. It is not a checkpoint at which every core word was right together: a
    word read earlier may be wrong there. `n_forgotten` counts core words that went from
    correct to wrong at least once. `holdout_accuracy` is the share of holdout words right
    over the run's last doubling: the mean over its last `checkpoints.per_doubling`
    checkpoints, or over all of them in a shorter run. In the rehearsal one checkpoint of
    500 holdout words swung by 0.025 from the one before (outline, Stage 2), so a single
    checkpoint is not what is reported. `loss` is the mean training loss between
    checkpoints, taken with dropout on, so it is not the loss of the weights that were
    scored. A mean that is not finite is written as null, so that the file is JSON to any
    reader (:func:`_as_recorded`). Only a diverged run holds one, as its last entry.
    `parameters` counts every weight BRIDGE built, the two stacks of layers print to sound
    never reaches included.

    **What the members share, and what they do not.** One list of training words, one count
    of copies and two encodings, because they are replicates of one learner. One checkpoint
    grid and one learning rate at every update, because both are functions of the examples
    seen. One clock: `wall_seconds` counts from the start of the call to the member's own
    close. Everything a member is measured by is its own: row `m` of every weight, the
    batches of its own stream, its own loss, its own verdicts and its own ending. No
    member's record holds a number that another member's weights, batches, losses or
    verdicts went into.

    **The order is the contract.**

    1. :func:`_prepare`, for the whole stack. It reads, refuses and encodes, and changes
       nothing on disk. A stack the design does not hold is refused there. When every
       member's record stands and `force` is off, the paths are returned and nothing is
       built.
    2. The records of the members that stand are read, the phoneme inventory is made, and
       each member gets its own batch stream: :func:`_batches` on a numpy generator of its
       own, seeded from that member's `order` seed. The seed does nothing else.
    3. The stacked model is built, **last**. Its constructor builds every member from its
       own `init` seed and then seeds torch from the stack's `dropout` seed. On a CUDA
       device it is built compiled (:func:`_compiles_on`), and its first update compiles.
    4. The state of torch's generator is read.
    5. Only now is anything removed: the directory of every member that is owed training
       is emptied (:func:`_start_over`). Nothing before this can refuse the call any more.
       The directory of a member whose record stands is never touched.
    6. The generator is checked against the reading of 4, and the first update is taken.
    7. Updates run to each step of `lexlearn.acquisition.checkpoint_steps`. One update is
       `Stacked.step` on an `(M, B)` index whose row `m` is the next batch of member `m`'s
       own stream, at the rate :func:`rate` gives for the examples seen before it.
    8. At a checkpoint, in this order: the generator is read; each member's mean training
       loss since the checkpoint before is taken from the stack's running sums; each
       member is asked whether its training has diverged (:func:`_diverged`); every
       member that stands is checked against its record (:func:`_retrace`); then each open
       member in turn is handed out as a plain model, scored by teacher forcing on each
       word's own sounds (`lexlearn.readout.score_words`), saved as :func:`_saves` says,
       and closed if it has diverged or if its own verdicts say so; last, the generator is
       checked against its reading.
    9. The stack stops after the checkpoint at which its last open member closes.

    **A member closes on its own verdicts.** After each scoring
    `lexlearn.acquisition.has_ended` is asked of that member's own core verdicts and the
    examples seen: have they reached `schedule.plan_examples`, and has every core word been
    read right at one checkpoint or more. The member closes as `ended` at its first
    checkpoint where the answer is yes. So a member ends at the first checkpoint at or past
    the plan's length, and one with a core word still unread there trains on, at the floor
    rate, to the checkpoint where its last word is first read. Failing that it closes as
    `capped` at the first checkpoint at or past `extension.max_examples`, so a capped run
    can pass the cap by less than one checkpoint spacing. The config refuses a cap under
    the plan's length, so a capped run always holds a core word it never read right.
    Holdout verdicts are recorded and decide nothing. Closing writes the member's files,
    and nothing writes to them again.

    **A closed member rides on as a passenger.** The stacked model cannot stop one member:
    a member whose gradient was zeroed would still be moved by AdamW's running means. So a
    closed member takes every later update, drawing batches from its own stream, and is
    never scored, saved or recorded again. Its record is the one it would have with no
    slower mate. Every member trains one plan, so they normally all end at the same
    checkpoint, and a passenger exists only while a mate has a core word it has never read
    right.

    **More training trains the whole stack again, and must retrace.** A member is owed
    training when it has no record, or when its record is `capped` and the cap now lies
    past the examples it saw (:func:`_finished`). A cap at or under that count would stop
    the member at the same checkpoint, so it is owed nothing. A `diverged` record is owed
    nothing under any cap: it stands. When some members are owed training and the records
    of others stand, every member trains again from the first update, the standing ones as
    passengers from the start, with none of their files touched. A stack cannot be trained
    in part: the size of a stack and a member's place in it select every member's masks.
    At each checkpoint a standing member's record lists, that member's mean training loss
    must equal the record's, bit for bit, and a loss the record holds as null must again
    be one that is not finite (:func:`_retrace`). The check comes first at a checkpoint,
    so a member that closes there closes only after every standing record has been
    repeated that far. It covers the checkpoints the stack reaches, which are those up to
    the close of the last member owed training. It can hold only on the device and at the
    CPU thread count the records were made with, compiled or plain as they were, and under
    the same build of torch: elsewhere the same seeds are another draw of the noise, with
    other verdicts and the same distribution of acquisition points (:func:`run_fingerprint`).
    A mismatch raises `LexlearnError` naming those conditions and saying which of them
    changed. By then the directories of the members owed training are empty, and no
    standing member has lost a file.

    `force` trains every member again and replaces every member's files, saved weights
    included. No record stands under it, so nothing is retraced.

    **Nothing else may touch torch's generator.** Every member's dropout masks are dealt
    from torch's one generator, from the moment the stacked model is built. A model built
    or loaded after that seeds the generator again, and one stray draw moves it: either
    changes the masks of every member, and neither raises. So the generator's state is read
    when the stacked model has been built and must be unchanged just before the first
    update, and every checkpoint must leave it exactly as it found it: handing a member
    out, scoring, saving and closing draw nothing. On a CUDA device the card's own
    generator is read beside it. A change raises `LexlearnError`
    (:func:`_refuse_a_moved_generator`). Compiling, at the first update, draws nothing from
    torch's own generator: measured on the card, 0 of its 5,056 bytes moved.

    **A member whose training fails closes as `diverged`.** At every checkpoint each
    member is asked whether its loss or one of its weights has stopped being a finite
    number (:func:`_diverged`). An open member for which the answer is yes is scored and
    saved at that checkpoint like any open member, and closed there with `status:
    "diverged"` whatever its verdicts say: verdicts read off such weights decide nothing,
    an end among them. It is asked before the ending rule and before the cap. So the
    member closes at the first checkpoint at or after the update that failed, and then
    rides on as a passenger like any closed member.

    What a diverged record holds. `ended` is false and `core_read_at` null. Its history
    runs to the checkpoint at which it closed, that one included: the trajectory holds
    the scoring made there, and the weights scored there are saved as `keep_weights`
    asks. Those last verdicts, those weights, and the `holdout_accuracy` and
    `n_forgotten` that count the verdicts in, come from a training that had already
    failed. They are kept as they came and mean nothing. Its `loss` entries are finite
    up to the last. The last is null when a loss in the stretch before the close was not
    finite, and a finite number when the weights went first, at the last update before
    the checkpoint.

    The member is never dropped and its seed is never replaced: the runs that blow up
    are the hardest cases, and another seed in their place would hide them. Its mates
    are not moved by it. Measured on a stack of three tiny learners: with one member's
    weights set to not-a-number part way, each mate left the bytes it leaves when the
    stack trains clean. A member that had closed before its training failed keeps its
    record: a passenger is not looked at. No cap trains a diverged member again
    (:func:`_finished`), and the analysis refuses it (`lexlearn.variance.load_array`).
    The fault is the learning schedule's: retune it for every learner and train every
    run again.

    `LexlearnError` and `ValueError` as :func:`_prepare` raises them, before anything is
    built or removed: among them a words table with no core or no holdout words, and a word
    BRIDGE cannot take.
    """
    import torch

    started = time.perf_counter()
    members = spec.members
    ready = _prepare(spec, cfg, words, tokenizer, force=force)
    records = [paths.run_record(member.run_id) for member in members]
    if ready is None:
        return records
    schedule, n_core = cfg.schedule, len(ready.core)
    standing = {
        m: json.loads(paths.run_record(member.run_id).read_text(encoding="utf-8"))
        for m, member in enumerate(members)
        if ready.finished[member.run_id]
    }
    inventory = bridge.phoneme_inventory(tokenizer.device)
    streams = [
        _batches(ready.copies, schedule.batch_size, np.random.default_rng(member.order_seed))
        for member in members
    ]
    # Last: the constructor seeds torch from the dropout seed, and a model built after it
    # would seed torch again, from its own starting seed.
    engine = stack.Stacked(
        members[0].learner,
        [member.init_seed for member in members],
        tokenizer,
        ready.taught,
        spec.dropout_seed,
        schedule,
        compile=_compiles_on(tokenizer.device),
    )
    dealt = _generator_states(engine.device)
    # Only now is anything removed: a stack that cannot be built has cost no member a file.
    history: dict[int, _History] = {}
    for m, member in enumerate(members):
        if m not in standing:
            _start_over(member.run_id)
            history[m] = _History()
    _refuse_a_moved_generator(
        dealt, engine.device, spec.stack_id, "between the stack's construction and its first update"
    )

    checkpoints: list[int] = []
    saves = _saves(cfg)
    step = 0
    for target in acquisition.checkpoint_steps(
        cfg.checkpoints.first_examples, cfg.checkpoints.per_doubling, schedule.batch_size
    ):
        since = step
        while step < target:
            index = torch.from_numpy(np.stack([next(stream) for stream in streams]))
            engine.step(index.to(engine.device), rate(schedule, step * schedule.batch_size))
            step += 1
        dealt = _generator_states(engine.device)
        examples = step * schedule.batch_size
        checkpoints.append(examples)
        sums = engine.loss_sum.tolist()
        engine.loss_sum.zero_()
        means = [total / (step - since) for total in sums]
        failed = _diverged(engine)
        for m, record in standing.items():
            _retrace(spec, m, record, examples, means[m], engine.device, engine.compiled)
        for m in list(history):  # the open members: a member that closes leaves the dict
            member, mine = members[m], history[m]
            model = engine.member(m)
            mine.losses.append(means[m])
            mine.verdicts.append(
                readout.score_words(
                    model, ready.scored, inventory, cfg.readout.rule, cfg.readout.batch_size
                ).numpy()
            )
            if saves(step):
                mine.weights.append(
                    bridge.save_weights(model, _weights_file(member.run_id, examples)).name
                )
            correct = np.stack(mine.verdicts)
            _LOG.info(
                "%s: %d examples, loss %.4f, core right %d of %d, holdout accuracy %.3f",
                member.run_id,
                examples,
                mine.losses[-1],
                int(correct[-1, :n_core].sum()),
                n_core,
                correct[-1, n_core:].mean(),
            )
            if failed[m]:  # asked first: verdicts scored on such weights decide nothing
                status = "diverged"
                _LOG.warning(
                    "%s: diverged. By %d examples its loss or one of its weights had stopped "
                    "being a finite number. Its record closes here as diverged and it "
                    "rides on in its stack. The cure is the learning schedule, retuned for "
                    "every learner, never another seed",
                    member.run_id,
                    examples,
                )
            elif acquisition.has_ended(correct[:, :n_core], examples, schedule.plan_examples):
                status = "ended"
            elif examples >= cfg.extension.max_examples:
                status = "capped"
            else:
                continue
            _close(
                member,
                cfg,
                ready,
                model=model,
                tokenizer=tokenizer,
                status=status,
                checkpoints=list(checkpoints),
                losses=mine.losses,
                correct=correct,
                weights=mine.weights,
                started=started,
                trained_in=spec,
                compiled=engine.compiled,
            )
            del history[m]  # from here on it rides: stepped, never scored, saved or recorded
        _refuse_a_moved_generator(
            dealt, engine.device, spec.stack_id, f"during the checkpoint at {examples} examples"
        )
        if not history:
            break
    return records


# --------------------------------------------------------------------------
# A queue of stacks: the device tried first, and its memory handed back
# --------------------------------------------------------------------------

#: The updates a stack takes when the device is tried (:func:`preflight`). One would not
#: do, because the first update is not the heaviest. AdamW makes its two running means of
#: every weight it trains inside its first step, when that update's forward and backward
#: passes are over, so the second update is the first whose passes run with them in place.
#: Measured on the CPU from torch's own record of allocations, for a stack of three tiny
#: learners: the live tensor bytes peaked 26% higher in the second update than in the
#: first, and at the same count to the byte in the second, third, fourth and fifth. So two
#: updates reach the full load of an update. The third repeats it once: one update of
#: margin for a card's allocator, which hands memory out in blocks and was not measured.
_PREFLIGHT_UPDATES: Final[int] = 3


def reclaim(device: torch.device) -> None:
    """Hand the memory of a stack that is gone back to a CUDA `device`, for the stack built next.

    For the caller of :func:`train_stack` in a queue, once that call has returned.
    :func:`preflight` calls it itself after each stack it tries. On a CUDA device it takes
    two steps, in this order:

    1. Python's collector runs, so that whatever only a cycle of references still holds is
       dropped.
    2. Torch's allocator gives the blocks it has cached back to the card
       (`torch.cuda.empty_cache`). Torch keeps the memory of a freed tensor for its own
       next allocation, so until then the card counts a stack that is gone as memory in
       use, against this process and against any other on the card. A block goes back
       only when no live tensor sits in it, which is why the collection comes first.

    **On the CPU it does nothing.** There is no cache to empty there, and a stack that
    trained is gone without a collection (below). One collection cost 0.15 s when
    measured, in a process with torch and pandas loaded: more than building a stack of two
    tiny learners, stepping it three times and scoring a member.

    **A stack that trained to its end dies with the call that built it.** The stacked
    model is held by that call and by nothing else: no module here keeps a note of one.
    Measured on the CPU with the collector switched off, on a stack of three: at the
    return of `train_stack` the stacked model, its stacked weights, its optimizer, its
    base module and every member it had handed out were already gone, and the collection
    that followed found 418 objects with no tensor, module or optimizer among them.

    **A stack that stopped on an error may need the collection.** An error holds the
    frames it passed through. Where one of those frames holds the error in turn, by a name
    bound to it, the stack in that frame is alive until a collection. Measured on the
    CPU: a stacked model whose constructor raised such an error was alive when the call
    that had caught it returned, and gone after one collection, which found 3,014
    objects. On a card torch's own frames are in that chain, and they were not measured.

    **What the two steps were measured to give, on the study's card**, with the trainer
    this engine was built from and not with this engine: a stack of 32 members of the
    largest learner held 4.5 GiB of the card through torch's allocator while it trained.
    With nothing pointing at it and both steps run, torch held 0.16 GiB, against 0.03 GiB
    in a process that had built no stack. A stack of 32 members of another learner,
    trained next in that process, ended after 500 updates on the bits it has when trained
    first: 0 of 57,153,120 weights and 0 of 16,000 losses differed.

    **Compiled stacks go too.** Measured on the card with this engine, compiled: thirteen
    stacks of four tiny learners, built one after another in one process, each stepped and
    then dropped with both steps run. After each one the stacked model, a stacked weight
    and its base module were gone, and torch held the 64 MiB it held before the first, the
    workspaces of the deterministic switch. The thirteenth gave the first's bits over 20
    updates.

    Neither step draws a number from torch's generator or changes a setting of the process.
    """
    import torch

    if device.type != "cuda":
        return
    gc.collect()
    torch.cuda.empty_cache()


def _trial(
    spec: StackSpec, ready: _Prepared, cfg: RootConfig, tokenizer: BridgeTokenizer
) -> tuple[str, str] | None:
    """Put one stack on the device as it will train, and say whether the device held it.

    The stack is built by the very call :func:`train_stack` makes: the same learner, the
    members' own starting seeds in stack order, the training encoding of `ready`, the
    stack's dropout seed, the config's schedule, and compiled on a CUDA device
    (:func:`_compiles_on`), so its first update compiles. It then takes `_PREFLIGHT_UPDATES`
    updates, each on the next batch of every member's own stream at the rate :func:`rate`
    gives, so they are the first updates the stack takes when it trains. Last, the member
    at the first place is handed out and scored on the core and holdout words of `ready`,
    in batches of `readout.batch_size`, with the stacked model still in place: what a
    checkpoint adds to an update's load.

    Returns None when all of it ran. When torch ran out of memory, returns which of the
    three parts it was in (`"build"`, `"update"` or `"scoring"`) and what torch said, on
    one line. The caller's refusal is made from the two. The error itself is not passed on
    and not kept: an error holds the frames it passed through, and those hold the stack.
    Measured on the CPU, a stacked model whose constructor raised stayed alive for as long
    as an error raised in its place, `from` it or `from None`, was held.

    Nothing is written and nothing is kept: every object made here dies with the call.
    """
    import torch

    members, schedule = spec.members, cfg.schedule
    part = "build"
    try:
        streams = [
            _batches(ready.copies, schedule.batch_size, np.random.default_rng(member.order_seed))
            for member in members
        ]
        engine = stack.Stacked(
            members[0].learner,
            [member.init_seed for member in members],
            tokenizer,
            ready.taught,
            spec.dropout_seed,
            schedule,
            compile=_compiles_on(tokenizer.device),
        )
        part = "update"
        for update in range(_PREFLIGHT_UPDATES):
            index = torch.from_numpy(np.stack([next(stream) for stream in streams]))
            engine.step(index.to(engine.device), rate(schedule, update * schedule.batch_size))
        part = "scoring"
        readout.score_words(
            engine.member(0),
            ready.scored,
            bridge.phoneme_inventory(tokenizer.device),
            cfg.readout.rule,
            cfg.readout.batch_size,
        )
    except torch.OutOfMemoryError as error:
        return part, " ".join(str(error).split()).rstrip(".")
    return None


def preflight(
    stacks: Sequence[StackSpec],
    cfg: RootConfig,
    words: pd.DataFrame,
    tokenizer: BridgeTokenizer,
    *,
    force: bool = False,
) -> list[str]:
    """Try the device on one stack of each learner, before any stack of a queue trains.

    `stacks` are the stacks about to be trained, in the order they will train, and `force`
    is the `force` they will be trained with. For each learner among them, the first of
    its stacks that is owed training is put on the device as it will train
    (:func:`_trial`): built, stepped `_PREFLIGHT_UPDATES` times, one member scored, and
    dropped. Returns the names of the learners tried, in the order of `stacks`.

    A stack whose records all stand is not built when its turn comes
    (:func:`train_stack`), so it is not tried either. A learner with no stack owed
    training is passed over, and a queue with nothing to train tries nothing.

    **Why it is asked first.** Every member of a stack sits on the device at once, so
    whether a learner fits is decided by how many members its stacks hold: `design.seeds`
    divided by `design.stacks`. More stacks a learner make smaller stacks. But that count
    cannot be changed once a run exists. A run's dropout masks follow from the size of its
    stack (:func:`run_fingerprint`), so a smaller stack is another stack, and every run
    trained before the change is void. The limit must therefore be found before the first
    run of any learner trains, and not hours later, when the queue reaches the learner that
    does not fit. The stacks of one learner are all one size and train on one list of
    words, so one of them answers for the rest.

    **What the answer covers.** An update of the whole stack and a scoring pass beside it,
    on this device as it stands, other processes on it included. Every later update has
    the shapes of these, since a batch keeps the width of the whole encoding. On a card the
    stack is compiled, as it will train, so compiling is tried too, and a compile with
    torch's compile cache empty holds more memory than one that finds it full. Measured on
    a stack of four tiny learners: torch's allocations peaked at 140 MiB in a first update
    that compiled cold and at 78 MiB in one that compiled warm, the 64 MiB of the
    deterministic switch's workspaces in both. A stack trained after the preflight compiles
    warm, so the trial asks for the most. It also pays for the cold compile of each
    learner, 25 to 65 s on the card. It does not cover the room the saved weights take on
    disk (:func:`weights_room`), nor a process that comes to the device afterwards.

    **It is a check of a card.** The refusal is made from `torch.OutOfMemoryError`, which
    a CUDA device raises. On the CPU torch answers a request for memory it cannot serve
    with a plain `RuntimeError`, which is passed on as it is. So on the CPU a trial runs
    and no stack is refused for its size.

    **It writes nothing and removes nothing.** No directory is made and no file is
    touched, whether the call returns or raises, and each stack tried is gone from the
    device before the next is built (:func:`reclaim`).

    **It moves torch's generator, and no stack depends on where it leaves it.** A trial
    builds models, which seeds the generator, and draws dropout masks from it. A stack
    trained afterwards builds each member from that member's own seed and then seeds the
    generator from its own dropout seed (`lexlearn.stack.Stacked`), so nothing it draws
    follows from what stood there before. Measured on the CPU, a stack of three tiny
    learners with dropout on: 2,497 of the 5,056 bytes of the generator's state moved
    across a preflight, and the stack trained straight after it left every file it leaves
    with no preflight before it, byte for byte, weights included.

    **The settings of the process a stack depends on are left as they were**: torch's
    four attention switches, which an update sets and puts back, also when it ends on an
    error, the deterministic switch and the CPU thread count. These would matter. Measured
    by leaving each changed on purpose: one more CPU thread changed every weights file of
    the stack trained next, and an attention switch left off changed none of its files,
    so nothing downstream would have shown it.

    `LexlearnError` when torch runs out of memory in a trial. It names the learner and the
    device, says how many members a stack holds and that `design.seeds` and
    `design.stacks` decide it, and says why that is settled before the first run. The
    stack that did not fit is gone from the device by then, and nothing was written.

    `LexlearnError` and `ValueError` as :func:`_prepare` raises them for a stack that is
    looked at: among them torch's deterministic algorithms switched off, a stack the
    design does not hold, and a run finished under other settings.
    """
    tried: list[str] = []
    for spec in stacks:
        if spec.config in tried:
            continue
        ready = _prepare(spec, cfg, words, tokenizer, force=force)
        if ready is None:
            continue
        ran_out = _trial(spec, ready, cfg, tokenizer)
        reclaim(tokenizer.device)
        if ran_out is not None:
            part, said = ran_out
            where = {
                "build": "while the stack was being built",
                "update": f"in one of the {_PREFLIGHT_UPDATES} updates it was asked to take",
                "scoring": "while one member was scored beside the stack",
            }[part]
            first = ""
            if part == "scoring":
                first = (
                    f" The updates ran, so lower readout.batch_size ({cfg.readout.batch_size}) "
                    "first: it is the words one scoring pass holds at once and changes no "
                    "number. If the stack still does not fit, it is too large."
                )
            raise LexlearnError(
                f"{tokenizer.device} cannot hold a stack of learner {spec.config}: torch ran "
                f"out of memory {where} ({said}). A stack holds {len(spec.members)} members, "
                f"design.seeds ({cfg.design.seeds}) divided by design.stacks "
                f"({cfg.design.stacks}), all on the device at once, and whatever else is "
                f"using the device counts too, another shard of this design among it.{first} "
                "More stacks a learner make smaller stacks: raise design.stacks to a larger "
                "divisor of design.seeds, or lower design.seeds, and write the design again. "
                "That is why the device is tried before the first run: a run's dropout masks "
                "follow from the size of its stack, so a smaller stack is another stack and "
                "the change voids every run already trained. Nothing was written or removed"
            )
        tried.append(spec.config)
    return tried


# --------------------------------------------------------------------------
# One run
# --------------------------------------------------------------------------


def train_run(
    spec: RunSpec,
    cfg: RootConfig,
    words: pd.DataFrame,
    tokenizer: BridgeTokenizer,
    *,
    force: bool = False,
) -> Path:
    """Train one run, in its stack, and return the path of its `run.json`.

    No run trains alone. The call finds the stack of the design that holds the run
    (`lexlearn.design.stack_of`), trains that whole stack (:func:`train_stack`), and
    returns this run's record. So one call leaves a record for every member of the stack,
    and a call for one of its mates afterwards finds every record standing and trains
    nothing.

    `force` is the stack's as well: it trains every member again and replaces every
    member's files, the mates' with this run's.

    Everything else is :func:`train_stack`'s: what is refused and in what order, how each
    update is taken, how a member ends, and what its directory holds.

    `LexlearnError` when no stack of the design under `cfg` holds the run. That is asked
    first, before anything :func:`train_stack` asks.
    """
    trained_in = design.stack_of(spec, cfg)
    records = train_stack(trained_in, cfg, words, tokenizer, force=force)
    return records[trained_in.members.index(spec)]
