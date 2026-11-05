"""Configuration: load, deep-merge, validate, hash, derive seeds.

Every verb takes exactly one :class:`RootConfig`, built by deep-merging plain YAML layers and
applying dotted `--set` overrides. pydantic with ``extra="forbid"``, so a typo'd key is a startup
error.

* **Merge.** Later overlay wins; mappings merge recursively; **lists are REPLACED, not
  concatenated**. Otherwise `pilot.yaml` would train the base learners as well as its own.
* **`config_hash`.** sha256 over key-sorted canonical JSON of a projection that drops
  :data:`CONFIG_HASH_EXCLUDE`, so CPU against GPU does not invalidate every sidecar.
* **`derive_seed`.** sha256, never Python `hash()`, which is salted per process.

The shape this file makes explicit is the outline's crossed array: `learners` are the `L`
configurations (theta), `design.seeds` is `S`, and the core words of the `words` table are `W`.
A configuration is a combination of options. **The seed is not a configuration**: replicates of a
configuration differ in nothing else, which is the exchangeability the seed-split null rests on.
**Nor is the learning schedule**: `schedule` is one section, the same for every learner.

No BRIDGE import here: config is the lowest layer.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from lexlearn.paths import CONFIGS_DIR
from lexlearn.schemas import SCALES

__all__ = [
    "CONFIG_HASH_EXCLUDE",
    "DEFAULT_CONFIG_PATH",
    "SEED_STREAMS",
    "AnalysisConfig",
    "CheckpointConfig",
    "DesignConfig",
    "ExtensionConfig",
    "LearnerConfig",
    "ReadoutConfig",
    "RootConfig",
    "RunConfig",
    "ScheduleConfig",
    "WordsConfig",
    "apply_overrides",
    "canonical_payload",
    "config_hash",
    "deep_merge",
    "derive_seed",
    "load_config",
    "parse_override",
]

#: The base layer. Every entry point starts here and stacks overlays on top.
DEFAULT_CONFIG_PATH: Path = CONFIGS_DIR / "base.yaml"

#: Dotted key prefixes excluded from :func:`config_hash`. An exclusion set, not an allowlist: a
#: newly added science knob is hashed unless excluded on purpose.
CONFIG_HASH_EXCLUDE: frozenset[str] = frozenset({"device", "run"})

#: The independent random streams. Two belong to one run, and their index is the replicate.
#: `init` seeds the starting weights; `order` seeds the order of training examples and
#: nothing else. Which words a run trains on is not random: it is fixed by the run's
#: configuration.
#:
#: The third, `dropout`, belongs to one stack and not to a run (`DesignConfig.stacks`). Its
#: index is the stack's number within the learner, from 1. It is the seed for the one
#: generator that deals dropout masks to the members of that stack. With a run's own two
#: seeds, that is all the randomness there is in training it.
SEED_STREAMS: tuple[str, ...] = ("init", "order", "dropout")

_NAME = re.compile(r"^[a-z0-9][a-z0-9_.+]*$")


class _Section(BaseModel):
    """`extra="forbid"` makes a config typo loud; `frozen=True` stops a verb mutating the
    object whose hash it already wrote into a sidecar."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class RunConfig(_Section):
    """A label for the invocation. Not hashed and not part of any run id."""

    tag: str = "base"


class WordsConfig(_Section):
    """Stage 1, the word sets. Which words are the columns of `A`, and which are held out.

    Candidates are the words of `core_source` that BRIDGE pronounces one way only, that
    `frequency_source` has a frequency for and, under `require_opc`, that have a one-edit
    spelling neighbour. From a seeded shuffle of them the first
    `holdout_size` become the **holdout** set and the next `core_size` the **core**; `None`
    takes every candidate left. The holdout comes from the same pool as the core so that
    holdout accuracy says something about words like the core's.

    **Background** words are extra training words, in one ranked list built from
    `background_source`: words that children's books use and the core source does not, the
    word in the most books first. A configuration's `background_words` takes that many from
    the top, so the training sets are nested and two learners with the same number train on
    the same words. `None` builds no list, and then no learner may ask for background words.
    `morphology_source` says which words are of one family and is read only to build the
    list (`lexlearn.words.background_list`). `spelling_source` says which spellings Britain
    prefers. No word is dropped for being one: `lexlearn.words.build_words` counts them.

    `require_opc` keeps a word out of the candidates, so out of holdout and core alike, when
    it has no one-edit spelling neighbour, so
    the pre-specified naming feature is defined on every column of `A`. It costs long words:
    under half of five-syllable d-ELP words have a neighbour.

    The selection rule that spreads the features and keeps them uncorrelated is an open item
    in the outline. This is the plain version: a seeded sample, with the feature correlations
    reported so the spread can be judged.
    """

    core_source: str = "delp_word_level"
    frequency_source: str = "subtlex_us"
    background_source: str | None = None
    morphology_source: str = "elp"
    spelling_source: str = "varcon"
    core_size: int | None = Field(default=None, ge=2)
    holdout_size: int = Field(default=500, ge=1)
    require_opc: bool = True
    seed: int = Field(default=1, ge=1)


class LearnerConfig(_Section):
    """One learner configuration: the outline's theta, one combination of Stage 0 options.

    ==================  ==========================================  ========================
    Outline option      Fields                                      Mirrors
    ==================  ==========================================  ========================
    Capacity            `d_model`, `nhead`, `encoder_layers`,       learning capacity
                        `decoder_layers`, `mixing_layers`,
                        `d_embedding`
    Exposure            `background_words`                          print experience
    ==================  ==========================================  ========================

    **Every learner trains print to sound (BRIDGE's `o2p`) and nothing else.** How a learner
    is taught is not an option here and there is no key for it.

    **The learning schedule is not an option either.** The batch size, the learning rate,
    how it changes over training and the weight decay are the same for every learner:
    :class:`ScheduleConfig`, the `schedule` section of the config. A learner that names one
    of them is refused like any other unknown key.

    **Presentation order is not an option either.** The training list is reshuffled at
    random before every pass, from the run's `order` seed. Order is part of what a seed is.

    **How often a word is shown is not an option.** Every learner trains on the same static
    list, in which a word appears `copies` times (`lexlearn.words.copies` of its frequency).

    `encoder_layers` is the depth of the spelling encoder, `decoder_layers` of the sound
    decoder and `mixing_layers` of the stack between them. BRIDGE also builds a sound encoder
    and a spelling decoder that print-to-sound never reaches; they are built at depth 1.

    `background_words` is how much the learner has read beyond the core: it trains on the
    core and the first that many words of the background list (`words.background_source`).
    Zero is a learner that has met the core alone.

    `d_embedding` is how many vectors the printed word is squeezed into before the decoder
    sees it. BRIDGE's own default is 1. At 1 the decoder is handed one vector, the same at
    every position, so it cannot look back at particular letters. That learner still learns
    the core: on the base shape, one seed each, widths 1, 2, 4 and 8 had 78%, 79%, 84% and
    85% of the core words right after 2**19 examples, and width 1 started about one
    doubling late. Widths 4 and 8 ran together throughout.

    `name` enters every run id and directory name, so it is restricted to lower-case letters,
    digits, `_`, `.` and `+`. No hyphen: the run id is `<name>-s<seed>`.
    """

    name: str
    d_model: int = Field(default=128, ge=2)
    nhead: int = Field(default=4, ge=1)
    encoder_layers: int = Field(default=2, ge=1)
    decoder_layers: int = Field(default=2, ge=1)
    mixing_layers: int = Field(default=1, ge=1)
    d_embedding: int = Field(default=4, ge=1)
    background_words: int = Field(default=0, ge=0)

    @field_validator("name")
    @classmethod
    def _name_is_path_safe(cls, value: str) -> str:
        if not _NAME.fullmatch(value):
            raise ValueError(
                f"learner name {value!r} must match {_NAME.pattern}: it becomes part of a "
                "run id and a directory name"
            )
        return value

    @model_validator(mode="after")
    def _heads_divide_width(self) -> LearnerConfig:
        if self.d_model % self.nhead != 0:
            raise ValueError(
                f"learner {self.name!r}: d_model {self.d_model} is not divisible by nhead "
                f"{self.nhead}. BRIDGE would raise at model construction"
            )
        return self

    def options(self) -> dict[str, Any]:
        """Every option but the name: what makes two configurations the same learner."""
        return self.model_dump(mode="json", exclude={"name"})


class ScheduleConfig(_Section):
    """Stage 0, the plan: how fast a learner learns, when it slows down, and how long it trains.

    **One schedule for every learner.** It is not a learner option (outline, Stage 0). A
    tuning study sets it once, before the pilot, so learners differ in capacity and exposure
    and never in how fast or how long they are taught.

    `batch_size` is how many words a learner reads between two updates of its weights. One
    update is that many examples, and all training in the study is counted in examples.

    The learning rate is how far one update moves the weights. It follows from the examples
    seen so far and from nothing else (`lexlearn.train.rate`):

    * `warmup_updates` is how many updates the rate takes to climb to its peak, in a
      straight line that starts at `peak_rate / warmup_updates`. 0 is no warm-up: the first
      update is at the peak.
    * `peak_rate` is the highest rate, reached on the last update of the warm-up.
    * `floor_rate` is the lowest. From the peak the rate falls along half a cosine: slowly
      at first, fastest half way down, slowly again into the floor. The learner then keeps
      the floor for as long as it trains. It is above zero, so a run that needs more
      training is still learning.
    * `decline_examples` is the count of examples seen at which the rate reaches the floor.
      It counts from the start of training, warm-up included: a moment in a run, not the
      length of the fall.

    `plan_examples` is the plan's length: the examples every run trains. A run ends at the
    first checkpoint at or past it. It trains on from there, at the floor, only while a core
    word has never been read right (`lexlearn.acquisition.has_ended`), and no further than
    `extension.max_examples`. One length for every run, because the acquisition point of a
    word that still wavers late in training moves with where its run ends (outline, Stage 2,
    "How a run ends").

    `weight_decay` is how hard AdamW pulls every weight back toward zero at each update. 0
    is no pull.

    **A schedule under which a run's training fails is the wrong schedule for every
    learner.** A run whose loss or a weight stops being a finite number is recorded as
    `diverged` (`lexlearn.train.train_stack`). The cure is here and not in the run: the
    schedule is retuned for every learner and every run is trained again. No seed is
    replaced and no run is dropped.

    A floor equal to the peak with no warm-up is a constant rate, and `decline_examples`
    then changes no update. Refused: a floor above the peak, a decline that ends inside the
    warm-up, `decline_examples <= warmup_updates * batch_size`, and a plan that ends before
    the floor is reached, `plan_examples < decline_examples`.

    Every key is part of a run's fingerprint (`lexlearn.train.run_fingerprint`): a run
    trained under another schedule, or to another length, is another run.

    The defaults are the outline's plan (Stage 0), as in `configs/base.yaml`: the rate falls
    over 2 ** 23 examples and holds at its floor to 2 ** 24.
    """

    batch_size: int = Field(default=32, ge=1)
    warmup_updates: int = Field(default=0, ge=0)
    peak_rate: float = Field(default=5e-4, gt=0)
    floor_rate: float = Field(default=1e-4, gt=0)
    decline_examples: int = Field(default=2**23, ge=1)
    plan_examples: int = Field(default=2**24, ge=1)
    weight_decay: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def _floor_is_not_above_the_peak(self) -> ScheduleConfig:
        if self.floor_rate > self.peak_rate:
            raise ValueError(
                f"schedule: floor_rate {self.floor_rate} is above peak_rate {self.peak_rate}. "
                "The rate falls from the peak to the floor and never rises again. Set the "
                "two equal for a constant rate"
            )
        return self

    @model_validator(mode="after")
    def _decline_ends_after_the_warm_up(self) -> ScheduleConfig:
        warm = self.warmup_updates * self.batch_size
        if self.decline_examples <= warm:
            raise ValueError(
                f"schedule: decline_examples {self.decline_examples} is not past the "
                f"warm-up, which ends at {warm} examples ({self.warmup_updates} updates of "
                f"{self.batch_size}). decline_examples counts examples from the start of "
                "training, warm-up included, so it must be the larger"
            )
        return self

    @model_validator(mode="after")
    def _the_plan_reaches_the_floor(self) -> ScheduleConfig:
        if self.plan_examples < self.decline_examples:
            raise ValueError(
                f"schedule: plan_examples {self.plan_examples} is under decline_examples "
                f"{self.decline_examples}. The plan is the whole of a run's training: the "
                "rate falls to its floor over decline_examples and holds there to "
                "plan_examples, so the plan cannot end before the floor is reached. Set the "
                "two equal for a plan that ends as the floor is reached"
            )
        return self


class DesignConfig(_Section):
    """Stage 3. `seeds` is `S`, the replicates of every cell. `stacks` is how they are grouped.

    `S` is the power knob: the noise in a cell mean falls as `sigma / sqrt(S)`. It is set from
    the pilot's `sigma` and the smallest interaction worth naming
    (`lexlearn.design.seeds_to_name`), never guessed. At least 2, or nothing separates the
    interaction from noise. An even count splits into equal halves; with an odd count each
    seed-split leaves one seed out.

    `stacks` is how many stacks the replicates of each learner are split over. A stack is
    the replicates of one learner that train together, as one stacked model. Each keeps its
    own starting weights and its own word order, and one random generator, seeded per stack,
    deals each of them its own dropout masks (outline, Stage 1, "Replicates"). The split is
    even, so `stacks` must divide `seeds`: 24 seeds over 2 stacks is 12 in each.

    An even number, so that sharing a stack can never pass for a property of the learner.
    With every learner in an even number of stacks of one size, one half of its stacks can be
    set against the other, which is the outline's check that stacking left no mark (4.2). 1
    puts all of a learner's replicates in one stack and gives up that comparison, and so does any odd count: such a design loads and
    trains, and the pilot and Stage 4 then refuse its array
    (`lexlearn.variance.stack_split`).

    **Both numbers are settings a run depends on.** Together they say which stack a run
    sits in, with which mates and at which place, and a run's stack is part of its
    fingerprint (`lexlearn.train.run_fingerprint`): it selects the run's dropout masks.
    Changing either so that a run sits in another stack makes it another run, which is
    refused until it is trained again. So settle both before the first run trains. Adding
    whole stacks of the same size, 24 seeds in 2 stacks to 48 in 4, leaves the earlier
    stacks and their runs as they were.
    """

    seeds: int = Field(default=24, ge=2)
    stacks: int = Field(default=2, ge=1)

    @model_validator(mode="after")
    def _stacks_divide_the_seeds(self) -> DesignConfig:
        size, left = divmod(self.seeds, self.stacks)
        if left:
            raise ValueError(
                f"design: seeds {self.seeds} is not divisible by stacks {self.stacks}. The "
                "replicates of every learner are split evenly over its stacks, and "
                f"{self.stacks} stacks of {size} would leave {left} of the {self.seeds} out. "
                f"Set seeds to a multiple of {self.stacks}, or stacks to a number that "
                f"divides {self.seeds}"
            )
        return self


class CheckpointConfig(_Section):
    """When a run is scored. Log-spaced, so resolution is constant on the log scale.

    Checkpoint `j` falls at about `first_examples * 2 ** (j / per_doubling)` examples, rounded
    to a whole number of batches. The spacing on the log2 scale is `1 / per_doubling`, and an
    acquisition point is known only to within it: rounding variance is about `spacing ** 2 / 12`.
    The pilot checks that this is under 5% of the run-adjusted seed variance
    (`sigma_word ** 2`) on the grid the full array will train on, and that thinning the grid
    by two moves acquisition points by a mean square (`thinning_rms ** 2`) under 5% of it too.
    The pilot rerun is scored on this grid itself, so the rounding row that counts is the
    scored grid's, `rounding_share`.

    `keep_weights` says which scored checkpoints keep their weights on disk: `all`, `final`
    (the last one only), `none`, or a number `N` of checkpoints a doubling: the checkpoints of
    the grid of `N` a doubling, and the last one. `N` must divide `per_doubling`, and the
    scored grid then holds every checkpoint of the coarser one. Scoring happens during
    training either way, so weights are needed only to read a save again later, under another
    readout or aloud. They are not what a stretch of training is looked at closely with: a
    stack repeats bit for bit on the same card and build, so it is trained again from the
    start and scored as densely as wanted. `all`, the schema's default, keeps one file per
    checkpoint per run. base.yaml keeps 16 a doubling and the last.
    """

    first_examples: int = Field(default=512, ge=1)
    per_doubling: int = Field(default=8, ge=1)
    keep_weights: Literal["all", "final", "none"] | int = "all"

    @model_validator(mode="after")
    def _kept_grid_lies_on_the_scored_grid(self) -> CheckpointConfig:
        keep = self.keep_weights
        if isinstance(keep, int) and (keep < 1 or self.per_doubling % keep):
            raise ValueError(
                f"checkpoints: keep_weights {keep} does not divide per_doubling "
                f"{self.per_doubling}. A number keeps the weights of that many checkpoints a "
                "doubling, and only a grid whose density divides the scored one lies on it. "
                f"Use a divisor of {self.per_doubling}, or all, final or none"
            )
        return self


class ExtensionConfig(_Section):
    """Stage 2. How far past its plan a run may train. A guard, never a training budget.

    Every run trains the plan and ends at `schedule.plan_examples`. A run that has a core
    word it has never read right trains on past the plan, at the floor rate, until that word
    is read (outline, Stage 2, "How a run ends"). That stretch is the extension.

    `max_examples` caps it: a run stops at the first checkpoint at or past that many
    examples, whatever it has read, so a broken run cannot train for ever. A run that
    reaches the cap with a core word still unread is recorded as `capped`, and **the
    analysis refuses it**: an unread word has no acquisition point. Raise the cap and train
    the run again. Never drop it: runs with a word unread are the hard, unlucky ones, and
    dropping them deletes the high end of the noise.

    The cap is no part of a run's fingerprint (`lexlearn.train.run_fingerprint`): a run that
    ended under one cap is the same run under a higher one.

    The default is 2 ** 25, one doubling past the plan of 2 ** 24. In the rehearsal of that
    plan, 56 runs, the slowest read its last core word at 2 ** 23.75 examples, a quarter
    doubling inside the plan, so no run needed any of it.

    Refused, on the whole config: a cap under `schedule.plan_examples`. It would stop every
    run before its plan was trained.
    """

    max_examples: int = Field(default=2**25, ge=1)


class ReadoutConfig(_Section):
    """Stage 2. How an output position is read as a phoneme.

    The decoder emits 35 feature probabilities per position, not a phoneme label. A position
    is read as the nearest row of BRIDGE's phoneme table, the end mark included, and it is
    right when that row is the target and no other row ties it.

    `rule` picks what "nearest" means. `log_odds` takes the most probable row: the largest sum
    of log odds over the features the row owns. It does not change when every output is made
    sharper or flatter. `euclidean` takes the row at the smallest distance from the
    probabilities, and can change under that.

    **The paper uses `log_odds`** (outline, Stage 2). Learners differ in capacity and in how
    long they train, and both change how sharp their outputs are. A verdict that moved with
    sharpness would put that difference into the interaction. `euclidean` stays implemented
    so that saved weights can be read under it for comparison.

    The rule decides every verdict and so when a run ends, so changing it means training the
    runs again. Nothing rescores saved weights, and base.yaml's cover 16 of every 128
    scored checkpoints.
    """

    rule: Literal["log_odds", "euclidean"] = "log_odds"
    batch_size: int = Field(default=1024, ge=1)


class AnalysisConfig(_Section):
    """Stages 4 and 5. The seed-split null and what is done on each look.

    Every threshold in these stages comes from the seed-split null: `n_splits` random halvings
    of each learner's seeds. `n_bootstrap` seed bootstraps carry seed variability into the
    loadings before anything is regressed on them. `n_shuffles` is how many times word
    families, or learner configurations, are dealt out at random when a name is tested
    (`lexlearn.naming.shuffle_test`); with 8 units or fewer every ordering is tried and this
    number is not used. `seed` makes all three repeatable.

    `scales` lists the looks at the acquisition point that get analysed. All three by default:
    double centring is blind to scale, so `log2` and `raw` can each put structure into the
    interaction that the other does not, and a learner's pace puts structure on those two that
    `level`, the learner's own clock, does not hold.

    `detectable` lists the interaction sizes, in units of `sigma`, that the pilot sizes `S`
    for. The 95th-percentile bar is not a key: a threshold a run can move is a threshold a
    disappointing result can move.
    """

    scales: list[str] = Field(default_factory=lambda: list(SCALES))
    n_splits: int = Field(default=1000, ge=10)
    n_bootstrap: int = Field(default=500, ge=10)
    n_shuffles: int = Field(default=2000, ge=19)
    seed: int = Field(default=1, ge=1)
    detectable: list[float] = Field(default_factory=lambda: [1.0, 2.0])

    @field_validator("scales")
    @classmethod
    def _scales_are_known(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(SCALES))
        if unknown or not value or len(set(value)) != len(value):
            raise ValueError(f"scales must be a non-empty subset of {list(SCALES)}, got {value}")
        return value

    @field_validator("detectable")
    @classmethod
    def _detectable_is_positive(cls, value: list[float]) -> list[float]:
        if not value or any(size <= 0 for size in value):
            raise ValueError(f"detectable sizes must be positive, got {value}")
        return value


class RootConfig(_Section):
    """The complete configuration for one pipeline invocation."""

    device: str = "auto"
    run: RunConfig = Field(default_factory=RunConfig)
    words: WordsConfig = Field(default_factory=WordsConfig)
    learners: list[LearnerConfig] = Field(default_factory=list)
    schedule: ScheduleConfig = Field(default_factory=ScheduleConfig)
    design: DesignConfig = Field(default_factory=DesignConfig)
    checkpoints: CheckpointConfig = Field(default_factory=CheckpointConfig)
    extension: ExtensionConfig = Field(default_factory=ExtensionConfig)
    readout: ReadoutConfig = Field(default_factory=ReadoutConfig)
    analysis: AnalysisConfig = Field(default_factory=AnalysisConfig)

    @model_validator(mode="after")
    def _background_words_have_a_list(self) -> RootConfig:
        asking = [learner.name for learner in self.learners if learner.background_words > 0]
        if asking and self.words.background_source is None:
            raise ValueError(
                f"learners {asking} ask for background words and words.background_source is "
                "not set, so there is no list to take them from"
            )
        return self

    @model_validator(mode="after")
    def _the_cap_is_not_under_the_plan(self) -> RootConfig:
        cap, plan = self.extension.max_examples, self.schedule.plan_examples
        if cap < plan:
            raise ValueError(
                f"extension.max_examples {cap} is under schedule.plan_examples {plan}. The "
                "cap bounds the training a run does past its plan, so it cannot stop a run "
                "before the plan is trained. Raise the cap to the plan's length or past it"
            )
        return self

    @model_validator(mode="after")
    def _learners_are_distinct(self) -> RootConfig:
        names = [learner.name for learner in self.learners]
        repeated = sorted({name for name in names if names.count(name) > 1})
        if repeated:
            raise ValueError(f"learner names repeat: {repeated}")
        seen: dict[str, str] = {}
        for learner in self.learners:
            key = json.dumps(learner.options(), sort_keys=True)
            if key in seen:
                raise ValueError(
                    f"learners {seen[key]!r} and {learner.name!r} have the same options. Two "
                    "identical configurations are replicates: raise design.seeds instead"
                )
            seen[key] = learner.name
        return self


# --------------------------------------------------------------------------
# Loading and merging
# --------------------------------------------------------------------------


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """Recursively merge `overlay` onto `base`, returning a new dict.

    Two mappings at the same key merge recursively; anything else is replaced, **including
    lists**. An explicit `None` in `overlay` sets `None`; there is no deletion syntax. Neither
    argument is mutated.
    """
    merged: dict[str, Any] = {key: _copy(value) for key, value in base.items()}
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = _copy(value)
    return merged


def _copy(value: Any) -> Any:
    """Copy plain YAML data, so a merge result shares nothing with its inputs."""
    if isinstance(value, Mapping):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy(item) for item in value]
    return value


def parse_override(item: str) -> tuple[list[str], Any]:
    """Parse `a.b.c=value` into `(["a", "b", "c"], value)`.

    Split on the FIRST `=` only. The value goes through the YAML parser so `--set` and the
    YAML files agree on typing. `ValueError` on no `=` or an empty key part.
    """
    key, separator, raw = item.partition("=")
    parts = key.strip().split(".")
    if not separator or not all(parts):
        raise ValueError(f"override {item!r} is not of the form dotted.key=value")
    return parts, yaml.safe_load(raw)


def apply_overrides(data: Mapping[str, Any], overrides: Sequence[str]) -> dict[str, Any]:
    """Apply `--set` overrides left to right, returning a new dict.

    `KeyError` when a key path does not exist: an override must not create keys, and the error
    is clearer here than from `extra="forbid"`.
    """
    result = _copy(data)
    for item in overrides:
        parts, value = parse_override(item)
        node = result
        for depth, part in enumerate(parts[:-1]):
            if not isinstance(node, dict) or part not in node:
                raise KeyError(f"override {item!r}: no key {'.'.join(parts[: depth + 1])!r}")
            node = node[part]
        if not isinstance(node, dict) or parts[-1] not in node:
            raise KeyError(f"override {item!r}: no key {'.'.join(parts)!r}")
        node[parts[-1]] = value
    return result


def load_config(*paths: str | Path, overrides: Sequence[str] | None = None) -> RootConfig:
    """Load, merge, override and validate. Lowest layer first.

    With no paths, loads :data:`DEFAULT_CONFIG_PATH` alone. Overlays are written to stack on
    `base.yaml` and are not complete on their own. An empty file counts as `{}`.

    Overrides address the merged YAML, so a key must appear in one of the files to be set.
    """
    layers = [Path(path) for path in paths] or [DEFAULT_CONFIG_PATH]
    merged: dict[str, Any] = {}
    for path in layers:
        loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        if loaded is None:
            continue
        if not isinstance(loaded, dict):
            raise ValueError(f"{path} must hold a mapping at the top level")
        merged = deep_merge(merged, loaded)
    return RootConfig.model_validate(apply_overrides(merged, overrides or ()))


# --------------------------------------------------------------------------
# Hashing and seeds
# --------------------------------------------------------------------------


def canonical_payload(cfg: RootConfig) -> dict[str, Any]:
    """`cfg.model_dump(mode="json")` without the :data:`CONFIG_HASH_EXCLUDE` keys.

    Exposed so a provenance mismatch can be diagnosed by diffing two payloads rather than two
    hex strings.
    """
    payload = cfg.model_dump(mode="json")
    for dotted in CONFIG_HASH_EXCLUDE:
        node = payload
        *parents, leaf = dotted.split(".")
        for part in parents:
            node = node.get(part, {})
        node.pop(leaf, None)
    return payload


def config_hash(cfg: RootConfig) -> str:
    """sha256 of the canonical payload, as 64 lowercase hex.

    Key-sorted, so reordering a YAML file changes nothing. List ORDER is significant: a
    reordered `learners` list is a different `config_idx` for every run.
    """
    text = json.dumps(
        canonical_payload(cfg), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def derive_seed(config: str, stream: str, index: int) -> int:
    """One seed for one stream of one run or stack, the same in every process. In `[1, 2**31 - 1]`.

    `config` is the learner's name and `stream` one of :data:`SEED_STREAMS`. On `init` and
    `order`, `index` is the replicate (`design.seeds` counts them from 1), and the seed is
    one run's. On `dropout`, `index` is the stack's number within the learner
    (`design.stacks` counts them from 1), and the seed is one stack's: it is for the
    generator that deals dropout masks to the members of that stack.

    Keyed on the configuration's **name**, so a seed depends on nothing else in the config.
    Adding learners, seeds or stacks changes no existing seed. It can still change which
    stack a run sits in, and with that the run (`lexlearn.design.stack_specs`).

    **Two runs can land on one seed.** A seed is a sha256 folded to 31 bits, and `n` runs
    make `n * (n - 1) / 2` pairs over `2 ** 31 - 1` values: a 1.3% chance of a repeat on one
    stream at 7,400 runs (20 learners by 370 seeds). A repeat is rare, and
    `lexlearn.design.run_specs` checks every design for one and refuses it. That check, not
    this function, is what lets the seed-split null halve each learner's seeds separately:
    the null rests on no run sharing its randomness with another. Two stacks can land on one
    dropout seed in the same way, and a stack's dropout seed on a run's `init` seed, which
    seeds the same generator. The same check refuses both.

    The floor of 1 keeps a 0 in a seed column recognisable as a bug.
    """
    if stream not in SEED_STREAMS:
        raise ValueError(f"unknown seed stream {stream!r}; known streams are {SEED_STREAMS}")
    if index < 0:
        raise ValueError(f"seed index must be non-negative, got {index}")
    digest = hashlib.sha256(f"{config}:{stream}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1) + 1
