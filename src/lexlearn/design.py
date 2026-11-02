"""The crossed array and its seed budget (outline, Stages 1 and 3).

Stage 1 fixes the learner configurations and Stage 3 crosses them with `S` seeds. One run is
one configuration under one seed. This module is the only place that enumerates runs: the
`design` table, the training launcher and the analysis all take them from :func:`run_specs`,
so they cannot disagree about which runs exist or which seeds each one got.

It is also the only place that lays the runs out in stacks (outline, Stage 1, "Replicates").
A stack is the replicates of one learner that train together, as one stacked model.
:func:`stack_specs` splits each learner's replicates evenly over `design.stacks` stacks and
gives every stack the seed of its dropout generator. The `design` table records where each
run sits.

The seed budget is the other half. `S` is the power knob, since the noise in a cell mean falls
as `sigma / sqrt(S)`. The formulas here turn a pilot `sigma` and the smallest interaction worth
finding into a seed count. **They assume independent noise.** They size the array before it is
run. The seed-split null judges it afterwards, and the two need not agree when related words
fluctuate together within a run.

Detection is not interpretation. A component at the detection threshold can be found, but its
estimated loadings barely point along the true axis. Size `S` with :func:`seeds_to_name`, not
:func:`seeds_to_detect`.

No torch. pandas is imported inside the functions that return frames.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from lexlearn import LexlearnError, schemas
from lexlearn.config import LearnerConfig, RootConfig, derive_seed

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "NAMING_MULTIPLE",
    "RunSpec",
    "StackSpec",
    "build_design",
    "detection_threshold",
    "expected_alignment",
    "learner_features",
    "make_run_id",
    "run_specs",
    "seeds_to_detect",
    "seeds_to_name",
    "stack_of",
    "stack_specs",
]

#: How far above the detection threshold a component must sit before its loadings can be
#: named (outline, Stage 3). At 2.5 the word loadings of a 20 by 200 array reach a cosine of
#: about 0.8 with the true axis.
NAMING_MULTIPLE: Final[float] = 2.5


# --------------------------------------------------------------------------
# The runs
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RunSpec:
    """One training run: one learner configuration under one seed.

    `seed` is the replicate index, 1 to `S`. It seeds no generator. `init_seed` (the starting
    weights) and `order_seed` (the order of training examples, and nothing else) do, each
    derived from the configuration's name and the replicate index on its own stream. Handing
    `seed` itself to a generator would give replicate 3 of every configuration the same
    draws, and the seed-split null rests on no run sharing its randomness with another. A
    hash can still land two runs on one value, so :func:`run_specs` refuses an array in
    which it did. A run's dropout masks come from neither seed: they are dealt by its stack
    (:class:`StackSpec`).
    """

    run_id: str
    config: str
    config_idx: int
    seed: int
    learner: LearnerConfig
    init_seed: int
    order_seed: int


@dataclass(frozen=True, slots=True)
class StackSpec:
    """One stack: the replicates of one learner configuration that train as one stacked model.

    `index` is the stack's number within its configuration, 1 to `design.stacks`. It seeds
    no generator. `dropout_seed` does: it is for the one generator that deals dropout masks
    to the members of the stack, and it is derived from the configuration's name and `index`
    on a stream of its own. Handing `index` itself to a generator would give stack 1 of
    every configuration the same draws. A hash can still land two stacks on one value, or a
    stack on the `init_seed` of a run, which seeds the same generator. :func:`run_specs`
    refuses an array in which it did either.

    `members` are the stack's runs, in seed order. Each keeps its own `init_seed` and
    `order_seed`. `stack_id` is `<config>-k<index>`, the index zero padded to two digits:
    `e2d2-k01`. The `k` stands where a run id has its `s`, so no stack id is a run id.
    """

    stack_id: str
    config: str
    config_idx: int
    index: int
    members: tuple[RunSpec, ...]
    dropout_seed: int


def make_run_id(config: str, seed: int) -> str:
    """`<config>-s<seed>`, the seed zero padded to four digits: `e2d2-s0007`.

    The hyphen is the separator, which is why a learner name may not hold one.
    """
    return f"{config}-s{seed:04d}"


def _learners(cfg: RootConfig) -> list[LearnerConfig]:
    """The config's learners, refusing an empty list.

    An empty list would otherwise write an empty design table and train nothing, without a
    word of complaint.
    """
    if not cfg.learners:
        raise LexlearnError(
            "the config lists no learners, so there is no array to run. Add at least one "
            "entry under `learners:`, or check that an overlay did not replace the list"
        )
    return cfg.learners


def _rename(first: str, second: str) -> str:
    """The end of a refusal of a shared seed: which learner to rename, and when."""
    who = f"learner {first}"
    if second != first:
        who += f" or learner {second}"
    return (
        f"Seeds come from the learner's name. Rename {who} and build the design again, "
        "before any of its runs is trained: a renamed learner gets new seeds and new run ids"
    )


def _refuse_shared_seeds(specs: list[RunSpec], stacks: list[StackSpec]) -> None:
    """Refuse an array in which two runs share an init seed, or share an order seed, in
    which two stacks share a dropout seed, or in which a stack's dropout seed is a run's
    init seed.

    A seed is a 31-bit hash of the learner's name, the stream and the replicate index, so two
    runs can land on one value. With 20 learners by 385 seeds a stream holds 7700 values, and
    the chance that two of them are equal is 1.4%: 7700 * 7699 / 2 pairs over `2 ** 31 - 1`
    values. Two such runs take their starting weights, or their order of training examples,
    from one random stream, and the seed-split null would still count them as independent
    replicates.

    A dropout seed is the same hash with the stack's number for an index, so two stacks can
    land on one value too. That is far rarer, since a design holds few stacks: 20 learners in
    2 stacks each are 40 values and 780 pairs, under one chance in a million. Two such stacks
    would deal their dropout masks from one random stream, and the null would still count
    their runs as independent replicates.

    A dropout seed and an init seed go to the same generator. Building a model seeds torch's
    one generator from the run's init seed and draws the starting weights from it
    (`lexlearn.bridge.build_model`). A stack seeds that generator again from its dropout
    seed, and every mask of every member is dealt from it (`lexlearn.stack.Stacked`). Equal
    seeds would make one run's starting weights and one stack's masks two readings of one
    random stream, whichever stack the run sits in. So a dropout seed equal to any init seed
    of the array is refused. Those 40 stacks against those 7700 runs are 308,000 pairs: one
    chance in 7,000.

    **Which equal seeds share a generator, and which do not.** Three generators are seeded
    when a stack trains (`lexlearn.train.train_stack`). An init seed and a dropout seed both
    go to torch's one generator. An order seed goes to a numpy generator made for that one
    member, which draws the order of its training examples and nothing else. So:

    * init against init, order against order, dropout against dropout: one seed, one kind
      of generator, the same numbers twice. Refused, as above.
    * dropout against init: both seed torch's generator. Refused, as above.
    * order against init, of one run or of two, and order against dropout: not a repeat,
      and not refused. The two seeds go to generators of two kinds, torch's and numpy's,
      which make unrelated numbers of one seed, and no number of the one stream is ever
      drawn where the other's are used.
    """
    streams = (
        ("init", "starting weights", lambda spec: spec.init_seed),
        ("order", "order of training examples", lambda spec: spec.order_seed),
    )
    for stream, drawn, seed_of in streams:
        owner: dict[int, RunSpec] = {}
        for spec in specs:
            first = owner.setdefault(seed_of(spec), spec)
            if first is spec:
                continue
            raise LexlearnError(
                f"runs {first.run_id} and {spec.run_id} share {stream} seed {seed_of(spec)}, "
                f"so their {drawn} would come from one random stream and they would not be "
                f"independent replicates. {_rename(first.config, spec.config)}"
            )
    holder: dict[int, StackSpec] = {}
    for stack in stacks:
        earlier = holder.setdefault(stack.dropout_seed, stack)
        if earlier is stack:
            continue
        raise LexlearnError(
            f"stacks {earlier.stack_id} and {stack.stack_id} share dropout seed "
            f"{stack.dropout_seed}, so their dropout masks would come from one random stream "
            "and their runs would not be independent replicates. "
            f"{_rename(earlier.config, stack.config)}"
        )
    started = {spec.init_seed: spec for spec in specs}
    for stack in stacks:
        run = started.get(stack.dropout_seed)
        if run is None:
            continue
        # The learners in the array's order, as the two refusals above name theirs.
        first, second = sorted((stack, run), key=lambda held: held.config_idx)
        raise LexlearnError(
            f"the dropout seed of stack {stack.stack_id} is the init seed of run {run.run_id}, "
            f"{stack.dropout_seed}. Both seed torch's one generator, so the stack's dropout "
            "masks and the run's starting weights would come from one random stream. "
            f"{_rename(first.config, second.config)}"
        )


def _stacks(specs: list[RunSpec], cfg: RootConfig) -> list[StackSpec]:
    """The runs of `cfg` cut into stacks, nothing checked. :func:`stack_specs` has the rule."""
    seeds, size = cfg.design.seeds, cfg.design.seeds // cfg.design.stacks
    stacks: list[StackSpec] = []
    for config_idx, learner in enumerate(cfg.learners):
        runs = specs[config_idx * seeds : (config_idx + 1) * seeds]
        for index in range(1, cfg.design.stacks + 1):
            stacks.append(
                StackSpec(
                    stack_id=f"{learner.name}-k{index:02d}",
                    config=learner.name,
                    config_idx=config_idx,
                    index=index,
                    members=tuple(runs[(index - 1) * size : index * size]),
                    dropout_seed=derive_seed(learner.name, "dropout", index),
                )
            )
    return stacks


def run_specs(cfg: RootConfig) -> list[RunSpec]:
    """Every run of the array: configurations in `learners:` order, then seeds 1 to `S`.

    `LexlearnError` when the config lists no learners, and when two runs share an init seed
    or share an order seed. A shared seed is rare and not impossible: seeds are hashes, and at
    20 learners by 385 seeds the chance of one is 1.4% on each stream. The error names the two
    runs and the learner to rename.

    Also when two stacks of the array share a dropout seed (:func:`stack_specs`), which is
    rarer still, and when a stack's dropout seed is some run's init seed: both seed torch's
    one generator. The error then names the two stacks, or the stack and the run. So an
    array that repeats a seed is refused here, whichever of its seeds the caller goes on to
    use.
    """
    specs = [
        RunSpec(
            run_id=make_run_id(learner.name, seed),
            config=learner.name,
            config_idx=config_idx,
            seed=seed,
            learner=learner,
            init_seed=derive_seed(learner.name, "init", seed),
            order_seed=derive_seed(learner.name, "order", seed),
        )
        for config_idx, learner in enumerate(_learners(cfg))
        for seed in range(1, cfg.design.seeds + 1)
    ]
    _refuse_shared_seeds(specs, _stacks(specs, cfg))
    return specs


def stack_specs(cfg: RootConfig) -> list[StackSpec]:
    """Every stack of the array: configurations in `learners:` order, then stacks 1 to `K`.

    `K` is `design.stacks`. A configuration's `S` runs are cut in seed order into `K` stacks
    of `S / K`: stack `k` holds seeds `(k - 1) * S / K + 1` to `k * S / K`. So every run sits
    in exactly one stack, a stack holds runs of one configuration only, and all stacks are
    one size. With 24 seeds in 2 stacks, stack 1 holds seeds 1 to 12 and stack 2 holds 13
    to 24.

    **Both numbers place a run.** Seed 13 opens stack 2 at 24 seeds and closes stack 1 at
    26. `design.stacks: 1` puts all of a configuration's runs in its one stack.

    Built on :func:`run_specs`, so it refuses what that refuses: no learners, a seed shared
    by two runs or by two stacks, or a dropout seed that is a run's init seed.
    """
    return _stacks(run_specs(cfg), cfg)


def stack_of(spec: RunSpec, cfg: RootConfig) -> StackSpec:
    """The stack of the array that holds `spec`.

    `LexlearnError` when none does. A run is held only as the array's own run: the same id,
    learner and seeds. A run enumerated under another config can carry an id this array
    also has and still be another run.
    """
    for stack in stack_specs(cfg):
        if spec in stack.members:
            return stack
    raise LexlearnError(
        f"run {spec.run_id} is not a run of the design this config gives: no stack holds a "
        "run with its id, learner and seeds. Take the run and its stack from one config"
    )


def build_design(cfg: RootConfig) -> pd.DataFrame:
    """The `design` table: one row per run, in :func:`run_specs` order.

    Each row repeats every option of its learner, so the table alone says which learner a
    run was. A learner option with no column in the schema fails validation here. An option
    that could vary without being recorded could not be related to anything afterwards. The
    learning schedule is not an option and has no column: it is the same for every run.

    Each row also says where its run sits (:func:`stack_specs`): `stack` is the stack's
    number within the configuration, `stack_position` the run's place among the stack's
    members, both from 1, and `dropout_seed` the stack's seed, the same on every row of a
    stack.

    Refuses what :func:`run_specs` refuses: no learners, two runs on one seed, two stacks
    on one dropout seed, or a dropout seed that is a run's init seed.
    """
    import pandas as pd

    rows = [
        {
            "run_id": spec.run_id,
            "config": spec.config,
            "config_idx": spec.config_idx,
            "seed": spec.seed,
            **spec.learner.options(),
            "init_seed": spec.init_seed,
            "order_seed": spec.order_seed,
            "stack": stack.index,
            "stack_position": position,
            "dropout_seed": stack.dropout_seed,
        }
        for stack in stack_specs(cfg)
        for position, spec in enumerate(stack.members, start=1)
    ]
    frame = pd.DataFrame.from_records(rows)
    dtypes = {spec.name: spec.dtype for spec in schemas.SCHEMAS["design"]}
    frame = frame.astype({name: dtypes[name] for name in frame.columns if name in dtypes})
    return schemas.validate(frame, "design")[list(schemas.column_names("design"))]


def learner_features(cfg: RootConfig) -> pd.DataFrame:
    """The learner side of Stage 5b: one row per configuration, one column per varied option.

    Indexed by configuration name, in `learners:` order. Every column is float64: the
    options as they are, each a number. The learning schedule is the same for every learner
    and so is no option and no column.

    **A column that does not vary across the learners is dropped.** An option nobody varied
    cannot name anything, and a constant cannot be centred. One learner alone leaves no
    columns at all.
    """
    import pandas as pd

    learners = _learners(cfg)
    rows = [
        {option: float(value) for option, value in learner.options().items()}
        for learner in learners
    ]
    frame = pd.DataFrame(
        rows, index=pd.Index([learner.name for learner in learners], name="config"), dtype="float64"
    )
    return frame.loc[:, frame.nunique() > 1]


# --------------------------------------------------------------------------
# The seed budget
# --------------------------------------------------------------------------


def _sides(n_learners: int, n_words: int) -> tuple[int, int]:
    """`(L - 1, W - 1)`: what double centring leaves of each side of the array."""
    if n_learners < 2 or n_words < 2:
        raise ValueError(
            "an interaction needs at least two learners and two words, got "
            f"{n_learners} and {n_words}"
        )
    return n_learners - 1, n_words - 1


def detection_threshold(sigma: float, n_seeds: int, n_learners: int, n_words: int) -> float:
    """`d*`: the singular value a rank-one interaction must exceed to be detectable.

    `d* = (sigma / sqrt(S)) * ((L - 1) * (W - 1)) ** 0.25`, in the units of `sigma`. At or
    below it, in the large-matrix limit, the leading singular value of the estimated
    interaction sits at the edge of the noise spectrum and its vectors carry nothing of the
    true axis.

    `sigma` is the word-level noise that reaches the estimated interaction: the run-adjusted
    one, `lexlearn.variance.sigma_word`. The plain standard deviation over a cell's seeds
    also holds the run shifts that row centring removes, so passing it overstates `d*`.
    """
    rows, columns = _sides(n_learners, n_words)
    if sigma < 0 or n_seeds < 1:
        raise ValueError(f"need sigma >= 0 and at least one seed, got {sigma} and {n_seeds}")
    return sigma / math.sqrt(n_seeds) * (rows * columns) ** 0.25


def seeds_to_detect(sigma: float, d: float, n_learners: int, n_words: int) -> int:
    """The smallest `S` that brings `d*` down to `d`.

    The smallest integer `S >= sigma ** 2 * sqrt((L - 1) * (W - 1)) / d ** 2`. `d` and `sigma`
    share a unit, so only their ratio matters. Outline anchors at `L = 20`, `W = 200`:
    `d = sigma` needs 62 seeds and `d = 2 * sigma` needs 16.

    This is the count for finding a component, not for reading its loadings: see
    :func:`seeds_to_name`. The answer can be 1, and the design still needs 2 seeds or there is
    nothing to split.
    """
    rows, columns = _sides(n_learners, n_words)
    if sigma <= 0 or d <= 0:
        raise ValueError(f"sigma and d must be positive, got {sigma} and {d}")
    bound = (sigma / d) ** 2 * math.sqrt(rows * columns)
    # In floats a whole-number bound can land a hair above itself, and a plain ceil would
    # then add a seed. The shave is far below any difference in sigma that is worth one.
    return math.ceil(bound * (1.0 - 1e-12))


def seeds_to_name(
    sigma: float, d: float, n_learners: int, n_words: int, multiple: float = NAMING_MULTIPLE
) -> int:
    """The smallest `S` that puts a component of size `d` at `multiple` times `d*`.

    The same as :func:`seeds_to_detect` for a component of size `d / multiple`: `multiple ** 2`
    times the bound, rounded up once. At 2.5 that is 6.25 times as many seeds. The outline
    rounds this to "about 6x", so it quotes 370 and 95 where this returns 385 and 97
    (`L = 20`, `W = 200`, `d = sigma` and `d = 2 * sigma`).
    """
    if multiple <= 0:
        raise ValueError(f"multiple must be positive, got {multiple}")
    return seeds_to_detect(sigma, d / multiple, n_learners, n_words)


def expected_alignment(ratio: float, n_learners: int, n_words: int) -> tuple[float, float]:
    """How well estimated loadings point along the true axis: `(learner cosine, word cosine)`.

    For a rank-one interaction with singular value `ratio * d*` in independent noise, the
    cosine between the estimated and the true loading vector, in the large-matrix limit
    (Benaych-Georges and Nadakuditi, 2012). With `m = min(L - 1, W - 1)`,
    `n = max(L - 1, W - 1)`, `b = m / n` and `t2 = ratio ** 2 * sqrt(b)`, the squared cosines
    are::

        short side, m:  1 - b * (1 + t2) / (t2 * (t2 + b))
        long side, n:   1 - (b + t2) / (t2 * (t2 + 1))

    each floored at 0. The words are the long side whenever `W > L`, and the long side is
    always the worse estimated: at `ratio = 2.5`, `L = 20`, `W = 200` the word cosine is
    0.80, the outline's figure, while the learner cosine is 0.96.

    **The figure belongs to the shape.** The same 2.5 thresholds give a word cosine of 0.65
    with 4 learners and 200 words, because fewer learners make `b` smaller. Ask this function
    for the array in hand before trusting :data:`NAMING_MULTIPLE` to buy a cosine of 0.8.

    **A limit, not a finite-matrix value.** At `ratio <= 1` both cosines are 0 here. A finite
    array gives more: simulated at `L = 20`, `W = 200` and `ratio = 1`, the word cosine
    averages about 0.27, the outline's "about 0.3". Above the threshold the simulation and
    the limit agree closely. Both are pinned by tests in `tests/test_design.py`.
    """
    rows, columns = _sides(n_learners, n_words)
    if ratio < 0:
        raise ValueError(f"ratio is a singular value over d*, not below 0: {ratio}")
    if ratio <= 1.0:
        return 0.0, 0.0
    short, long = sorted((rows, columns))
    b = short / long
    t2 = ratio**2 * math.sqrt(b)
    short_cosine = math.sqrt(max(0.0, 1.0 - b * (1.0 + t2) / (t2 * (t2 + b))))
    long_cosine = math.sqrt(max(0.0, 1.0 - (b + t2) / (t2 * (t2 + 1.0))))
    return (short_cosine, long_cosine) if rows <= columns else (long_cosine, short_cosine)
