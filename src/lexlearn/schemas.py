"""The schema source of truth for every table the pipeline writes.

One :class:`ColumnSpec` per column. Each description states the unit and the direction of the
quantity where it has one, because those are where a wrong number looks like a right one.

Tables are parquet. `dtype` strings are pandas dtype names: `"string"` is the nullable
`StringDtype`, not `object`; nullable integers use the capitalised spelling (`"Int32"`,
`"Int64"`).

Six columns join everything and carry one dtype everywhere (:data:`JOIN_KEYS`): `word`,
`config` (a learner configuration, the outline's theta), `seed` (a replicate, 1-based),
`run_id` (one configuration under one seed), `checkpoint` (cumulative examples seen) and
`scale` (`"log2"`, `"raw"` or `"level"`, the three looks at an acquisition point).

Stdlib-only at import: :func:`validate` compares dtype strings and needs no pandas of its own.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "CLOCKS",
    "JOIN_KEYS",
    "PRIMARY_KEYS",
    "SCALES",
    "SCHEMAS",
    "ColumnSpec",
    "column_names",
    "empty_frame",
    "validate",
]

#: Every look at the acquisition point that an analysis runs on, and the clock it reads
#: (outline 4.4). `log2` is the acquisition point as stored and `raw` is `2 ** log2`, in
#: examples: the two scales of the examples clock. `level` is the acquisition level (outline,
#: Stage 2), read on the learner's own clock: the word's rank among its run's acquisition
#: points, over `W`. A rank is the same whichever scale it is read from, so the level clock
#: has one scale. No look is the right one: a component is trusted when it shows on both
#: scales and on both clocks.
CLOCKS: dict[str, str] = {"log2": "examples", "raw": "examples", "level": "level"}
SCALES: tuple[str, ...] = tuple(CLOCKS)

#: Join column -> the dtype it carries in every table that declares it. A `word` column spelled
#: `"string"` in one table and `"object"` in another merges to an empty frame without raising.
JOIN_KEYS: dict[str, str] = {
    "word": "string",
    "config": "string",
    "seed": "int32",
    "run_id": "string",
    "checkpoint": "int64",
    "scale": "string",
}


@dataclass(frozen=True)
class ColumnSpec:
    """One column of one table.

    `nullable` defaults False: a null in a derived quantity is almost always a join that
    silently missed.
    """

    name: str
    dtype: str
    description: str
    nullable: bool = False
    unit: str = ""


def _c(
    name: str, dtype: str, description: str, *, nullable: bool = False, unit: str = ""
) -> ColumnSpec:
    """Terse constructor. Keeps the tables below readable."""
    return ColumnSpec(name=name, dtype=dtype, description=description, nullable=nullable, unit=unit)


_WORD = _c("word", "string", "Spelling, lowercased. The word join key.")
_CONFIG = _c("config", "string", "Learner configuration name: the outline's theta.")
_SEED = _c("seed", "int32", "Replicate index within the configuration, 1-based.")
_RUN_ID = _c("run_id", "string", "One configuration under one seed: `<config>-s<seed>`.")
_SCALE = _c(
    "scale",
    "string",
    "`log2`, `raw` or `level`: which look at the acquisition point this row is on.",
)
_COMPONENT = _c(
    "component",
    "int32",
    "Rank of the singular component, 1-based, largest singular value first.",
)


# --------------------------------------------------------------------------
# Stage 1: words and the design
# --------------------------------------------------------------------------

WORDS: tuple[ColumnSpec, ...] = (
    _WORD,
    _c(
        "role",
        "string",
        "`core`: trained by every learner and a column of `A`. `background`: an extra "
        "training word, one of a ranked list; a configuration with `background_words: N` "
        "trains on the first N. `holdout`: trained by no learner, scored only to report how "
        "well a learner reads words it never trained on. The three are disjoint.",
    ),
    _c(
        "family",
        "string",
        "The word's family: its roots under the English Lexicon Project's parse, joined by "
        "`+`. `walked` is `walk` and `backpack` is `back+pack`. Words with the same value "
        "are one family, the unit the naming stage shuffles.",
    ),
    _c("length", "int32", "Number of letters.", unit="letters"),
    _c(
        "n_phonemes",
        "int32",
        "Number of phonemes in the pronunciation BRIDGE trains on (its first listed variant). "
        "The decoder has `n_phonemes + 1` positions: the last is the end mark.",
        unit="phonemes",
    ),
    _c(
        "log_freq",
        "float64",
        "log10(SUBTLEX-US frequency per million + 1). A word with no frequency is not in the "
        "table; the +1 keeps rare words near 0.",
        unit="log10 per million",
    ),
    _c(
        "opc",
        "float64",
        "Neighbourhood consistency as corpus OPC: the mean sound distance from the word to its "
        "one-edit spelling neighbours. A DISTANCE, so higher means LESS consistent. Null when "
        "the word has no neighbour; never 0 for that, since 0 means every neighbour is a "
        "homophone. The pre-specified naming feature (outline 5b).",
        nullable=True,
        unit="phoneme edits",
    ),
    _c(
        "n_neighbours",
        "int32",
        "Neighbourhood density: how many spellings in the pool sit exactly one edit away.",
        unit="words",
    ),
    _c(
        "opc_2",
        "float64",
        "The same mean sound distance as `opc`, over the pool words exactly 2 spelling edits "
        "away. Higher means less consistent. On its own scale: two changed letters go with "
        "about two changed sounds, so compare it within this column only. Null when no word "
        "is 2 edits away.",
        nullable=True,
        unit="phoneme edits",
    ),
    _c(
        "n_neighbours_2",
        "int32",
        "How many spellings in the pool sit exactly 2 edits away.",
        unit="words",
    ),
    _c(
        "opc_3",
        "float64",
        "The same, over the pool words exactly 3 edits away. For a short word that ring "
        "holds most short words and says little about the word itself.",
        nullable=True,
        unit="phoneme edits",
    ),
    _c(
        "n_neighbours_3",
        "int32",
        "How many spellings in the pool sit exactly 3 edits away.",
        unit="words",
    ),
    _c(
        "background_rank",
        "Int32",
        "Place in the background list, 1 first: the word in the most children's books. The "
        "ranks of the background rows are 1 to their count with none skipped. Null for a "
        "core or holdout word.",
        nullable=True,
    ),
    _c(
        "books",
        "Int32",
        "How many of the 400 children's books for ages 7 to 9 the word is in: what the rank "
        "is taken from. Null for a core or holdout word.",
        nullable=True,
        unit="books",
    ),
    _c(
        "copies",
        "int32",
        "How many times the word appears in one pass of the static training list: "
        "round(log2(frequency per million + 2)), so the rarest word appears once and each "
        "doubling of frequency adds one. The same for every learner and seed.",
        unit="copies",
    ),
)


def _ring(k: int) -> tuple[ColumnSpec, ColumnSpec]:
    """The two `neighbours` columns of the ring at exactly `k` spelling edits."""
    edits = "edit" if k == 1 else "edits"
    return (
        _c(
            f"n_trained_{k}",
            "int32",
            f"How many words of the training set sit exactly {k} spelling {edits} from this "
            "word. The word itself is never counted.",
            unit="words",
        ),
        _c(
            f"opc_trained_{k}",
            "float64",
            f"Mean sound distance from this word to those words: the consistency a learner "
            f"with this training set met {k} {edits} out. Higher means less consistent. Null "
            "when it trained on no such word.",
            nullable=True,
            unit="phoneme edits",
        ),
    )


NEIGHBOURS: tuple[ColumnSpec, ...] = (
    _c(
        "background_words",
        "int32",
        "Which training set the row is about: the core and the first this many words of the "
        "background list. 0 is the core alone. Every learner with this `background_words` "
        "trained on exactly these words.",
        unit="words",
    ),
    _WORD,
    *_ring(1),
    *_ring(2),
    *_ring(3),
)

DESIGN: tuple[ColumnSpec, ...] = (
    _RUN_ID,
    _CONFIG,
    _c("config_idx", "int32", "Position of the configuration in `learners:`, 0-based."),
    _SEED,
    _c("d_model", "int32", "Model width."),
    _c("nhead", "int32", "Attention heads. BRIDGE requires `d_model % nhead == 0`."),
    _c("encoder_layers", "int32", "Depth of the spelling encoder."),
    _c("decoder_layers", "int32", "Depth of the sound decoder."),
    _c("mixing_layers", "int32", "Depth of the stack between the encoder and the decoder."),
    _c(
        "d_embedding",
        "int32",
        "Number of global summary rows the encoder's output is squeezed through: a bottleneck "
        "width. At 1 the decoder has nothing to align to.",
    ),
    _c(
        "background_words",
        "int32",
        "Extra training words beyond the core: the first this many of the background list. "
        "Two configurations with the same number train on the same words.",
        unit="words",
    ),
    _c(
        "init_seed",
        "int64",
        "Seed of the model's starting weights, derived by sha256 from (config, seed).",
    ),
    _c(
        "order_seed",
        "int64",
        "Seed of the order of training examples, derived the same way on its own stream. "
        "It seeds nothing else: dropout has the stack's seed, `dropout_seed`.",
    ),
    _c(
        "stack",
        "int32",
        "Which stack of its configuration the run sits in, 1-based. A stack is the replicates "
        "of one configuration that train together as one stacked model. `design.stacks` is "
        "how many each configuration has, and a stack holds consecutive seeds.",
    ),
    _c(
        "stack_position",
        "int32",
        "The run's place among the members of its stack, 1-based, in seed order.",
    ),
    _c(
        "dropout_seed",
        "int64",
        "Seed for the generator that deals dropout masks to the members of the run's stack, "
        "derived by sha256 from (config, stack) on its own stream. The same on every row of a "
        "stack.",
    ),
)


# --------------------------------------------------------------------------
# Stage 2: what each run did
# --------------------------------------------------------------------------

TRAJECTORY: tuple[ColumnSpec, ...] = (
    _RUN_ID,
    _c(
        "checkpoint",
        "int64",
        "Cumulative training examples seen when the learner was scored. Examples, never "
        "epochs: configurations differ in training-set size.",
        unit="examples",
    ),
    _WORD,
    _c(
        "correct",
        "bool",
        "Every decoder position, the end mark included, decodes to its target phoneme under "
        "the readout rule. Scored by teacher forcing on the word's own sounds.",
    ),
)

RUNS: tuple[ColumnSpec, ...] = (
    _RUN_ID,
    _CONFIG,
    _SEED,
    _c(
        "stack_id",
        "string",
        "The stack the run trained in, as its own record names it: `<config>-k<index>`, the "
        "index two digits from 01. A stack is the replicates of one "
        "configuration that trained together as one stacked model. It is read from "
        "`run.json` and not worked out from the design: the analysis sets a learner's "
        "stacks against each other (`lexlearn.variance.stack_split`), so it must know where "
        "each run really trained.",
    ),
    _c(
        "status",
        "string",
        "How the run stopped, one of three words. `ended`: it trained its plan and every "
        "core word had been read right at one checkpoint or more (outline, Stage 2). "
        "`capped`: it reached the training cap with a core word never read right, and needs "
        "more training. `diverged`: its training loss or one of its weights stopped being a "
        "finite number, so what it recorded from then on means nothing; more training does "
        "not help, and the cure is the learning schedule, retuned for every learner. Only "
        "an `ended` run is analysed. No run is dropped, and no seed is replaced.",
    ),
    _c(
        "ended",
        "bool",
        "The run ended: `status` is `ended`. False is a run that was capped or that "
        "diverged. It is never dropped and never analysed.",
    ),
    _c("examples_seen", "int64", "Examples seen when training stopped.", unit="examples"),
    _c("n_checkpoints", "int32", "How many times the run was scored."),
    _c(
        "core_read_at",
        "Int64",
        "Examples seen at the checkpoint where the run's last core word was first read right. "
        "The plan's length less this is the room the plan left the run. Null when the run has "
        "not ended.",
        nullable=True,
        unit="examples",
    ),
    _c(
        "holdout_accuracy",
        "float64",
        "Share of holdout words read correctly over the run's last doubling: the mean over its "
        "last `checkpoints.per_doubling` checkpoints. Reported, and no part of how a run ends.",
    ),
    _c(
        "n_forgotten",
        "int32",
        "Core words that went from correct to wrong at least once: catastrophic forgetting.",
        unit="words",
    ),
    _c("wall_seconds", "float64", "Wall-clock time of the run.", unit="seconds"),
)

ACQUISITION: tuple[ColumnSpec, ...] = (
    _RUN_ID,
    _CONFIG,
    _SEED,
    _WORD,
    _c(
        "acquisition_point",
        "float64",
        "The acquisition point `A`: the mean of the word's right-or-wrong curve, "
        "in log2 of examples seen. It is the first checkpoint plus the area above the curve, "
        "so a word that flips back and forth lands between its flips. Higher means acquired "
        "later. The `raw` scale is `2 ** acquisition_point`.",
        unit="log2 examples",
    ),
    _c(
        "first_correct",
        "float64",
        "log2 of examples seen at the first checkpoint where the word was correct. Kept beside "
        "the acquisition point so the two can be compared. Null when the word was never correct, "
        "which only a run that has not ended can hold.",
        nullable=True,
        unit="log2 examples",
    ),
    _c("flips", "int32", "How many times the curve changed between wrong and correct."),
    _c(
        "forgotten",
        "bool",
        "The word went from correct to wrong at least once, so its acquisition point is ambiguous.",
    ),
)


# --------------------------------------------------------------------------
# Stage 3: the pilot. Long form: one statistic per row.
# --------------------------------------------------------------------------

PILOT: tuple[ColumnSpec, ...] = (
    _SCALE,
    _c("config", "string", "Learner configuration, or `all` for a statistic pooled over them."),
    _c("statistic", "string", "Name of the statistic. `lexlearn.pilot.STATISTICS` lists them."),
    _c("value", "float64", "Its value. Null when it could not be computed.", nullable=True),
)


# --------------------------------------------------------------------------
# Stage 4: variance accounting
# --------------------------------------------------------------------------

INTERACTION: tuple[ColumnSpec, ...] = (
    _SCALE,
    _CONFIG,
    _WORD,
    _c("cell_mean", "float64", "Mean acquisition point of the cell over its seeds."),
    _c(
        "cell_sd",
        "float64",
        "Standard deviation over the cell's seeds, `ddof=1`. Includes run-level shifts, so it "
        "overstates the noise that reaches `h`.",
    ),
    _c(
        "alpha",
        "float64",
        "Learner main effect. Constant across the words of a learner. 0 on `level`, where "
        "every run's levels have the same mean.",
    ),
    _c("beta", "float64", "Word main effect. Word difficulty is the grand mean plus this."),
    _c(
        "h",
        "float64",
        "The estimated interaction: the cell mean with the grand mean and both main effects "
        "removed. Every row and every column sums to zero. It still holds the cell's average "
        "noise, of known size.",
    ),
)

VARIANCE: tuple[ColumnSpec, ...] = (
    _SCALE,
    _c("statistic", "string", "Name of the statistic. `lexlearn.variance.STATISTICS` lists them."),
    _c(
        "value",
        "float64",
        "Its value. Null only for `tukey_share` when there is no learner effect, as on "
        "`level`, and so no `alpha x beta` direction.",
        nullable=True,
    ),
)


# --------------------------------------------------------------------------
# Stage 5a: structure in the interaction
# --------------------------------------------------------------------------

SPECTRUM: tuple[ColumnSpec, ...] = (
    _SCALE,
    _COMPONENT,
    _c("singular_value", "float64", "Singular value of the estimated interaction."),
    _c("null_mean", "float64", "Mean of the same-rank singular value over the seed-split nulls."),
    _c(
        "null_p95",
        "float64",
        "95th percentile of the same-rank singular value over the seed-split nulls: the bar.",
    ),
    _c(
        "retained",
        "bool",
        "The component clears its bar and so does every component before it. Retention stops "
        "at the first failure.",
    ),
    _c(
        "shrunk_value",
        "float64",
        "The singular value as it enters the denoised interaction: shrunk for noise in the "
        "value and in its vectors. Zero for a component that is not retained.",
    ),
    _c(
        "variance_share",
        "float64",
        "The component's share of the true interaction variance: its singular value corrected "
        "for noise, squared, over the observed sum of squares less the mean of the nulls'. Zero "
        "for a component that is not retained.",
    ),
    _c(
        "stability_learner",
        "float64",
        "Median absolute cosine between the component's learner loadings in two disjoint seed "
        "halves. Null for a component that is not retained.",
        nullable=True,
    ),
    _c(
        "stability_word",
        "float64",
        "The same for the word loadings.",
        nullable=True,
    ),
    _c(
        "align_alpha",
        "float64",
        "Absolute correlation of the learner loadings with the learner main effect. Near 1 on "
        "the raw scale, together with `align_beta`, marks a scale artifact. Null on `level`, "
        "where every learner's mean level is the same.",
        nullable=True,
    ),
    _c(
        "align_beta",
        "float64",
        "Absolute correlation of the word loadings with the word main effect.",
    ),
    _c(
        "cross_scale_learner",
        "float64",
        "Absolute cosine between the component's learner loadings and its best match among "
        "the retained components of the other scale on the same clock: `log2` against `raw`. "
        "Null for a component that is not retained, when the other scale retained none or "
        "was not analysed, and on `level`, the one scale of its clock. "
        "Unrelated components do not read 0. By chance it is about 0.5 at 4 learners and 0.19 "
        "at 20 when the other scale retained one component, and it rises with the other "
        "scale's retained rank: about 0.7 and 0.8 at 4 learners for ranks 2 and 3. With few "
        "learners read `cross_scale_word`.",
        nullable=True,
    ),
    _c(
        "cross_scale_word",
        "float64",
        "The same for the word loadings. By chance it is about 0.8 / sqrt(W - 1): 0.08 at 100 "
        "words and 0.06 at 200. With few learners this is the column that tells a shared "
        "component from an unrelated one.",
        nullable=True,
    ),
    _c(
        "cross_clock_learner",
        "float64",
        "As `cross_scale_learner`, against the retained components of the other clock: "
        "`level` for a `log2` or `raw` component, `log2` and `raw` together for a `level` one. "
        "Null when that clock retained none or was not analysed. Chance is high here too: "
        "once one scale of the other clock keeps `L - 1` components it cannot read below "
        "`1 / sqrt(L - 1)`. With few learners read `cross_clock_word`.",
        nullable=True,
    ),
    _c(
        "cross_clock_word",
        "float64",
        "As `cross_clock_learner`, for the word loadings. By chance at least about "
        "0.8 / sqrt(W - 1), more when the other clock retained several components, and a "
        "little more on a `level` row, which is set against two scales. Read this beside "
        "`stability_word`, and not on a `raw` row: `structure.analyse` gives its limits.",
        nullable=True,
    ),
)

LOADINGS: tuple[ColumnSpec, ...] = (
    _SCALE,
    _COMPONENT,
    _c("side", "string", "`learner` or `word`: which set of loadings this row belongs to."),
    _c("label", "string", "The configuration name or the word the loading belongs to."),
    _c(
        "loading",
        "float64",
        "Entry of the unit-length singular vector. The sign of a component is arbitrary: it is "
        "set once, so the largest word loading in size is positive.",
    ),
    _c(
        "loading_rotated",
        "float64",
        "The loading after varimax rotation of the retained components. The word loadings "
        "are scaled by their shrunk singular values before the rotation and brought back to "
        "unit length after it, so an axis that is mostly noise weighs little. The learner "
        "loadings take the same rotation. A component whose shrunk value is zero keeps its "
        "plain loading, and so does one that is alone in having a value above zero. Under "
        "clustered noise the rotated axis can sit further from the true one than the plain "
        "loading in single arrays: read both.",
    ),
    _c(
        "loading_sd",
        "float64",
        "Standard deviation of the loading over seed bootstraps, after matching sign.",
    ),
)

DENOISED: tuple[ColumnSpec, ...] = (
    _SCALE,
    _CONFIG,
    _WORD,
    _c(
        "h_denoised",
        "float64",
        "The denoised interaction. With no retained component it is `h` shrunk by its "
        "reliability. Otherwise it is the retained components with shrunk singular values.",
    ),
)


# --------------------------------------------------------------------------
# Stage 5b: naming the structure
# --------------------------------------------------------------------------

NAMING: tuple[ColumnSpec, ...] = (
    _SCALE,
    _c("side", "string", "`word` for a word feature, `learner` for a configuration option."),
    _COMPONENT,
    _c("feature", "string", "The word feature or configuration option tested."),
    _c(
        "confirmatory",
        "bool",
        "True only for the pre-specified feature, neighbourhood consistency, on component 1: "
        "the outline's one confirmatory test. Every other row is exploratory, the same "
        "feature on a later component included. There is one such row on every look that "
        "retained a component, and the test counts only when it passes on every look. A look "
        "that retained none has no row, so the test does not pass there.",
    ),
    _c(
        "alignment",
        "float64",
        "Absolute cosine between the centred feature and the component's loadings.",
    ),
    _c(
        "alignment_p",
        "float64",
        "Share of seed-split nulls whose same-rank component aligns with the feature at least "
        "as well. A calibrated p-value only when noise is equally strong in every direction. "
        "With words that fluctuate in clusters, or learners of unequal noise, an unrelated "
        "feature passed 0.05 in anything from under 1% to 78% of arrays, by where the feature "
        "sits in the noise. Requiring `projected_sum_squares_p` as well still passed an "
        "unrelated within-cluster feature in 17% to 46%. And with independent noise, when the "
        "axis and an unrelated feature are both constant within groups of words, it passed in "
        "about half. `lexlearn.naming` gives every measured case.",
    ),
    _c(
        "shuffle_p",
        "float64",
        "Share of shuffles in which the feature aligned with the component at least as well "
        "as it really does. Word families are shuffled as wholes, learner configurations one "
        "by one, and both vectors are averaged within a family first. This is the test of a "
        "name: it asks whether the feature would line up by chance. Null when the feature "
        "does not vary between families.",
        nullable=True,
    ),
    _c(
        "best_of_all_p",
        "float64",
        "The same share, counted against the best alignment any exploratory feature of this "
        "side reached in each shuffle. The bar for a feature nobody named in advance: it "
        "pays for however many features were looked at. Null on a confirmatory row, which "
        "stands on `shuffle_p`.",
        nullable=True,
    ),
    _c(
        "alignment_beyond_main",
        "float64",
        "The alignment after the matching main effect is removed from both the loading and "
        "the feature, a partial correlation: what the axis carries beyond word difficulty or "
        "learner speed. On `level` the learner side has no main effect to remove, so there it "
        "equals `alignment`.",
    ),
    _c(
        "coefficient",
        "float64",
        "Coefficient of the standardised feature in the regression of the loadings on all "
        "features of that side together. Null when the side has too few units to fit it.",
        nullable=True,
    ),
    _c(
        "coefficient_lo",
        "float64",
        "2.5th percentile of the coefficient over seed bootstraps.",
        nullable=True,
    ),
    _c(
        "coefficient_hi",
        "float64",
        "97.5th percentile of the coefficient over seed bootstraps.",
        nullable=True,
    ),
    _c(
        "projected_sum_squares",
        "float64",
        "Sum of squares of the estimated interaction along the centred feature. A property of "
        "the feature, so it repeats on every component row.",
    ),
    _c(
        "projected_sum_squares_p",
        "float64",
        "Share of seed-split nulls with at least that sum of squares along the feature.",
    ),
)


# --------------------------------------------------------------------------
# What the article reads off the stage tables, and the method on a known answer
# --------------------------------------------------------------------------

SUMMARY: tuple[ColumnSpec, ...] = (
    _SCALE,
    _c("statistic", "string", "Name of the statistic. `lexlearn.summary.STATISTICS` lists them."),
    _c(
        "value",
        "float64",
        "Its value. Null only where the statistic has none: `design_overlap_next` when every "
        "ordering reaches the true overlap, `contrast_top_<option>` when no word lies above "
        "the feature's 75th percentile, `shift_first` when no word met its first neighbour, "
        "and the three `shift_slope` rows when fewer than three words can be tested.",
        nullable=True,
    ),
)

RECOVERY: tuple[ColumnSpec, ...] = (
    _c(
        "plant",
        "string",
        "The known answer laid over the noise. `lexlearn.recovery.PLANTS` lists them.",
    ),
    _c(
        "scale",
        "string",
        "`log2`, `raw` or `level`: the look the test arrays were analysed on. Every plant is "
        "made on `log2`, and the other looks are taken from those values.",
    ),
    _c(
        "component",
        "int32",
        "Rank of the singular component the statistic is about, 1-based, or 0 for a statistic "
        "of the whole array.",
    ),
    _c("statistic", "string", "Name of the statistic. `lexlearn.recovery.STATISTICS` lists them."),
    _c(
        "value",
        "float64",
        "Its value over the plant's test arrays. Null where it does not exist: the link "
        "statistics on a look where no array kept a component, the planted link when "
        "nothing was planted, a spread over one array, and the stability of a component no "
        "array kept.",
        nullable=True,
    ),
)


# --------------------------------------------------------------------------
# Registry
# --------------------------------------------------------------------------

#: Table name -> column specification.
SCHEMAS: dict[str, tuple[ColumnSpec, ...]] = {
    "words": WORDS,
    "neighbours": NEIGHBOURS,
    "design": DESIGN,
    "trajectory": TRAJECTORY,
    "runs": RUNS,
    "acquisition": ACQUISITION,
    "pilot": PILOT,
    "interaction": INTERACTION,
    "variance": VARIANCE,
    "spectrum": SPECTRUM,
    "loadings": LOADINGS,
    "denoised": DENOISED,
    "naming": NAMING,
    "summary": SUMMARY,
    "recovery": RECOVERY,
}

#: Table name -> the columns that jointly identify a row.
PRIMARY_KEYS: dict[str, tuple[str, ...]] = {
    "words": ("word",),
    "neighbours": ("background_words", "word"),
    "design": ("run_id",),
    "trajectory": ("run_id", "checkpoint", "word"),
    "runs": ("run_id",),
    "acquisition": ("run_id", "word"),
    "pilot": ("scale", "config", "statistic"),
    "interaction": ("scale", "config", "word"),
    "variance": ("scale", "statistic"),
    "spectrum": ("scale", "component"),
    "loadings": ("scale", "component", "side", "label"),
    "denoised": ("scale", "config", "word"),
    "naming": ("scale", "side", "component", "feature"),
    "summary": ("scale", "statistic"),
    "recovery": ("plant", "scale", "component", "statistic"),
}


def column_names(table: str) -> tuple[str, ...]:
    """The table's columns, in schema order. The order every writer must produce."""
    return tuple(spec.name for spec in SCHEMAS[table])


def empty_frame(table: str) -> Any:
    """A frame with the table's columns and dtypes and no rows.

    What a verb writes when its stage has nothing to report, for instance `naming` when no
    component was retained. A bare `pd.DataFrame(columns=...)` would carry `object` dtypes and
    fail :func:`validate`.
    """
    import pandas as pd

    return pd.DataFrame({spec.name: pd.array([], dtype=spec.dtype) for spec in SCHEMAS[table]})


def validate(df: Any, columns: str | Sequence[ColumnSpec]) -> Any:
    """Check column presence, dtypes and nulls. Returns `df` unchanged.

    `columns` is a :data:`SCHEMAS` key or a sequence of :class:`ColumnSpec`. An undeclared
    column is an error: a table grew a field nobody documented. So is a null in a column that
    is not declared nullable.
    """
    specs = SCHEMAS[columns] if isinstance(columns, str) else tuple(columns)
    dtypes = {str(name): str(dtype) for name, dtype in df.dtypes.items()}
    problems: list[str] = []
    for spec in specs:
        actual = dtypes.pop(spec.name, None)
        if actual is None:
            problems.append(f"missing column {spec.name!r}")
        elif actual != spec.dtype:
            problems.append(f"{spec.name}: dtype {actual!r}, expected {spec.dtype!r}")
        elif not spec.nullable and bool(df[spec.name].isna().any()):
            problems.append(f"{spec.name}: holds nulls but is not nullable")
    problems += [f"undeclared column {name!r}" for name in dtypes]
    if problems:
        raise ValueError("schema validation failed: " + "; ".join(problems))
    return df
