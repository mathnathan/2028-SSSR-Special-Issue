"""Stage 2, acquisition: from right-or-wrong curves to acquisition points.

A run scores every word at each checkpoint, right or wrong. This module turns one word's curve
of verdicts into one number, its acquisition point, which is the entry `A[l, w, s]` of the
outline's array. It also says when checkpoints fall, when a run has ended, and what a
coarser checkpoint grid would have reported.

* **Verdicts, not scores.** A curve is `bool`. A curve of probabilities goes through the same
  formula and comes out as a plausible number, so anything that is not `bool` is refused.
* **Examples, not epochs, on the log2 scale.** A checkpoint counts examples seen. An acquisition
  point is stored as log2 of that count, the scale on which the checkpoint grid is even. The
  raw scale, `2 ** acquisition_point`, and the acquisition level, a word's rank among its
  run's acquisition points over `W`, are taken later, by `lexlearn.variance.to_scale`.
* **Known only to within the spacing.** No acquisition point is finer than the grid it was read
  from. :func:`rounding_variance` is the size of that error and :func:`thin` is how the pilot
  checks it.
* **A run that has not ended is kept.** It stopped at the cap with a core word never read
  right (`capped`), or its training failed, so that its loss or a weight stopped being a
  finite number (`diverged`). :func:`collect` gives it rows in both tables and marks it,
  by `status` and by `ended`. Refusing it is the job of `lexlearn.variance.load_array`.
  Dropping it is nobody's: the runs with a word unread and the runs that blow up are the
  hard ones.

numpy and pandas only. No torch and no BRIDGE, so every function runs on arrays a test can
write by hand.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from lexlearn import LexlearnError, paths, provenance, schemas

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "acquisition_point",
    "checkpoint_steps",
    "collect",
    "first_correct",
    "flips",
    "forgotten",
    "has_ended",
    "reduce_run",
    "rounding_variance",
    "run_curves",
    "thin",
]

#: How many unfinished run ids an error names before it counts the rest.
_NAMED: Final[int] = 5

#: The `run.json` keys :func:`collect` reads: every `runs` column is a key of the same name.
#: `lexlearn.train` writes more.
_RECORD_KEYS: Final[tuple[str, ...]] = schemas.column_names("runs")


# --------------------------------------------------------------------------
# When a run is scored
# --------------------------------------------------------------------------


def checkpoint_steps(first_examples: int, per_doubling: int, batch_size: int) -> Iterator[int]:
    """The optimizer steps at which a run is scored: endless and strictly increasing.

    Entry `j` aims at `first_examples * 2 ** (j / per_doubling)` examples. Its step count is
    that over `batch_size`, rounded to the nearest whole step with a half going up. Examples
    seen at a checkpoint are `step * batch_size`.

    Steps are whole batches, so the grid is only as even as a batch is small beside the
    examples seen. A target under half a batch rounds to no step at all, and early targets
    can round to the same step. Neither yields a new checkpoint, so every step is at least 1
    and the entry number then runs behind `j`. Nothing downstream assumes an even grid:
    :func:`acquisition_point` takes the spacing from the checkpoints themselves.
    """
    if min(first_examples, per_doubling, batch_size) < 1:
        raise ValueError(
            "first_examples, per_doubling and batch_size must each be at least 1, got "
            f"{first_examples}, {per_doubling}, {batch_size}"
        )
    last = 0  # step 0 is never above it, so the first step yielded is at least 1
    for j in itertools.count():
        target = first_examples * 2.0 ** (j / per_doubling)
        step = math.floor(target / batch_size + 0.5)
        if step > last:
            last = step
            yield step


def rounding_variance(per_doubling: int) -> float:
    """Variance of the rounding error in an acquisition point, on the log2 scale.

    Checkpoints sit `1 / per_doubling` apart in log2 examples. A clean flip is placed at the
    middle of the interval it happened in, so the error is uniform over one interval:
    `spacing ** 2 / 12`. The pilot asks that this be under 5% of the seed variance.

    This is the spacing the config asks for. Steps are whole batches, so the first intervals
    of a run are uneven, and wider than this wherever one batch is a large share of the
    examples seen.
    """
    return (1 / per_doubling) ** 2 / 12


# --------------------------------------------------------------------------
# One curve, one number
# --------------------------------------------------------------------------


def _verdicts(correct: np.ndarray) -> np.ndarray:
    """`correct` as an array, refused unless it is `bool` with checkpoints along axis 0."""
    curves = np.asarray(correct)
    if curves.dtype != np.bool_:
        raise TypeError(
            f"a curve holds right-or-wrong verdicts and must be bool, got {curves.dtype}. "
            "Scores are turned into verdicts by the readout, never here"
        )
    if curves.ndim < 1 or curves.shape[0] < 1:
        raise ValueError("a curve needs at least one checkpoint along its first axis")
    return curves


def _grid(curves: np.ndarray, log2_examples: np.ndarray) -> np.ndarray:
    """`log2_examples` as float64, refused unless it is one finite, rising value per checkpoint."""
    x = np.asarray(log2_examples, dtype=np.float64)
    if x.shape != curves.shape[:1]:
        raise ValueError(
            f"log2_examples has shape {x.shape} but the curves hold {curves.shape[0]} checkpoints"
        )
    if not np.isfinite(x).all() or not (np.diff(x) > 0).all():
        raise ValueError("log2_examples must be finite and strictly increasing")
    return x


def acquisition_point(correct: np.ndarray, log2_examples: np.ndarray) -> np.ndarray:
    """The mean acquisition point of each curve: the first checkpoint plus the area above the curve.

    `D = x[0] + sum_j (x[j+1] - x[j]) * (1 - (y[j] + y[j+1]) / 2)`, with `y` the verdicts as 0
    and 1 and `x` the checkpoints. Read the curve as the share acquired so far, joined by
    straight lines: `D` is the mean of that distribution. `correct` is `(C, ...)`, checkpoints
    first, and the result has the trailing shape.

    One clean flip between two checkpoints gives their midpoint. A word that flips, is lost
    and flips again lands between its flips. A word always correct gets `x[0]` and a word
    never correct gets `x[-1]`: those two are the ends of the grid, not measurements.

    Appending checkpoints at which the word stays correct adds nothing to the sum, so a word
    that has settled keeps its point however long its run goes on. A word that still wavers
    does not: each later wrong checkpoint moves its point later by that checkpoint's width.
    That is why every run trains one plan of one length (`schedule.plan_examples`). A word
    never correct moves with the last checkpoint, which is why a run that holds one has not
    ended.
    """
    curves = _verdicts(correct)
    x = _grid(curves, log2_examples)
    y = curves.astype(np.float64)
    width = np.diff(x).reshape((-1,) + (1,) * (curves.ndim - 1))
    return np.asarray(x[0] + (width * (1.0 - (y[:-1] + y[1:]) / 2.0)).sum(axis=0))


def first_correct(correct: np.ndarray, log2_examples: np.ndarray) -> np.ndarray:
    """`x` at the first checkpoint where the word was correct, NaN when it never was.

    Kept beside the acquisition point so the two can be compared. It forgets every later loss, so
    it reads early for a word that was right once and then lost.
    """
    curves = _verdicts(correct)
    x = _grid(curves, log2_examples)
    return np.where(curves.any(axis=0), x[curves.argmax(axis=0)], np.nan)


def flips(correct: np.ndarray) -> np.ndarray:
    """How many times each curve changed between wrong and correct.

    One is a clean acquisition when the curve starts wrong. Zero says only that nothing
    changed: the word was right throughout or wrong throughout.
    """
    curves = _verdicts(correct)
    return (curves[1:] != curves[:-1]).sum(axis=0)


def forgotten(correct: np.ndarray) -> np.ndarray:
    """Whether each curve went from correct to wrong at least once.

    This is the outline's catastrophic forgetting, and it makes the acquisition point ambiguous.
    It is not `flips > 1`: a word right at the first checkpoint and then lost has one flip.
    """
    curves = _verdicts(correct)
    return (curves[:-1] & ~curves[1:]).any(axis=0)


def thin(
    correct: np.ndarray, log2_examples: np.ndarray, factor: int
) -> tuple[np.ndarray, np.ndarray]:
    """Checkpoints `0, factor, 2 * factor, ...`: what a grid that much coarser would hold.

    Returns the thinned `(correct, log2_examples)`. At `factor = 2` on an even grid, a curve
    with one clean flip moves by exactly a quarter of the coarse spacing, up or down: the
    middle of two fine intervals against the middle of one.

    The thinned grid can stop short of the last checkpoint. A word that was right only at
    checkpoints the thinning leaves out then reads as never correct: its point is the last
    checkpoint kept. Nothing rules that out. A run that trained past its plan ends at the
    very checkpoint where its last core word was first read (:func:`has_ended`), and at
    `factor = 2` that checkpoint is cut off whenever the run holds an even number of
    checkpoints. The word's point then moves by half a fine interval, the size of a clean
    flip's move.

    The result is as dense as a grid built with `per_doubling / factor` and need not be that
    grid. :func:`checkpoint_steps` passes over a target that rounds to a step already taken,
    and this keeps every `factor`-th entry, not every `factor`-th target. From 512 examples
    with a batch of 32, every second checkpoint of a grid of 16 to a doubling sits half a
    coarse interval after the checkpoints of a grid of 8.
    """
    curves = _verdicts(correct)
    x = _grid(curves, log2_examples)
    if factor < 1:
        raise ValueError(f"thinning factor must be at least 1, got {factor}")
    return curves[::factor], x[::factor]


# --------------------------------------------------------------------------
# When a run ends
# --------------------------------------------------------------------------


def has_ended(core_correct: np.ndarray, examples_seen: int, plan_examples: int) -> bool:
    """Whether a run has ended: its plan is trained and every core word has been read right.

    Both must hold at the latest checkpoint (outline, Stage 2, "How a run ends"):

    1. `examples_seen`, the examples seen at that checkpoint, is at least `plan_examples`,
       the plan's length (`schedule.plan_examples`);
    2. every core word was correct at one checkpoint or more of the run so far.

    `core_correct` is `(C, W)`: one row per checkpoint so far, the latest last, and one
    column per core word.

    * **Never before the plan's length**, however early the words were read. A word that
      still wavers late in training has an acquisition point that moves with where its run
      ends, so every run trains the same length.
    * **No stability window.** A word read right once and wrong at every checkpoint since
      counts as read. It has an acquisition point (:func:`acquisition_point`), and an end
      asks for nothing more.
    * **No holdout.** Holdout verdicts are not an argument: holdout accuracy is reported
      and gates nothing.

    Past the plan's length the first condition holds for good, so a run trains on only
    while some core word has never been read right, and ends at the checkpoint where the
    last one is. What stops a run that never gets there is the caller's cap
    (`extension.max_examples`), not this function.

    The answer follows from one run's own verdicts and its own count of examples. Runs
    that train side by side are each asked on their own.

    `TypeError` when the verdicts are not `bool`. `ValueError` when they are not `(C, W)`
    with a core word, or when a count is under 1.
    """
    core = _verdicts(core_correct)
    if core.ndim != 2 or core.shape[1] < 1:
        raise ValueError(
            f"core_correct must be (C, W) with at least one core word, got {core.shape}"
        )
    if min(examples_seen, plan_examples) < 1:
        raise ValueError(
            "examples_seen and plan_examples must each be at least 1, got "
            f"{examples_seen} and {plan_examples}"
        )
    return examples_seen >= plan_examples and bool(core.any(axis=0).all())


# --------------------------------------------------------------------------
# Runs on disk to tables
# --------------------------------------------------------------------------


def _frame(table: str, columns: Mapping[str, Any]) -> pd.DataFrame:
    """A frame in `table`'s schema: its columns in order, each cast to its declared dtype."""
    import pandas as pd

    return pd.DataFrame(
        {
            spec.name: pd.array(columns[spec.name], dtype=spec.dtype)
            for spec in schemas.SCHEMAS[table]
        }
    )


def run_curves(
    trajectory: pd.DataFrame, run_id: str, core_words: Sequence[str]
) -> tuple[np.ndarray, np.ndarray]:
    """One run's verdicts as `(correct, log2_examples)`: `(C, W)` bools and `C` checkpoints.

    Columns come in the order of `core_words`. Holdout words in the trajectory are ignored:
    they are scored to report holdout accuracy and are no column of `A`.

    `LexlearnError` when the table holds another run's rows, or when a core word does not
    have exactly one verdict at every checkpoint. A curve with a gap would still reduce to a
    number.
    """
    import pandas as pd

    core = [str(word) for word in core_words]
    held = sorted(trajectory["run_id"].unique())
    if held != [run_id]:
        raise LexlearnError(
            f"run {run_id}: its trajectory holds rows of {held or 'no run'}, where this run "
            "alone was expected. The directory was copied or mixed up: delete it and train "
            "the run again"
        )
    checkpoints = np.unique(trajectory["checkpoint"].to_numpy(dtype=np.int64))
    if checkpoints[0] < 1:
        raise LexlearnError(
            f"run {run_id}: checkpoint {checkpoints[0]} is not a count of examples seen. "
            "A checkpoint must be at least 1 for its log2 to exist"
        )

    rows = trajectory[trajectory["word"].isin(core)]
    at = np.searchsorted(checkpoints, rows["checkpoint"].to_numpy(dtype=np.int64))
    of = pd.Index(core).get_indexer(rows["word"])
    verdicts = np.zeros((checkpoints.size, len(core)), dtype=np.int64)
    np.add.at(verdicts, (at, of), 1)
    broken = [core[i] for i in np.flatnonzero((verdicts != 1).any(axis=0))]
    if broken:
        raise LexlearnError(
            f"run {run_id}: {len(broken)} of {len(core)} core words lack exactly one verdict "
            f"at each of its {checkpoints.size} checkpoints, first {broken[:_NAMED]}. The "
            "trajectory was scored on other words than the words table holds: train the run "
            "again"
        )
    correct = np.zeros(verdicts.shape, dtype=bool)
    correct[at, of] = rows["correct"].to_numpy(dtype=bool)
    return correct, np.log2(checkpoints)


def reduce_run(
    trajectory: pd.DataFrame,
    spec_row: Mapping[str, Any],
    core_words: Sequence[str],
    *,
    thin_factor: int = 1,
) -> pd.DataFrame:
    """One run's `trajectory` table reduced to its `acquisition` rows, one per core word.

    `run_id`, `config` and `seed` come from `spec_row`, a row of the `design` table. Rows come
    back in the order of `core_words`. The verdicts are read by :func:`run_curves`, which
    refuses a trajectory with a gap. `thin_factor` above 1 reduces every `thin_factor`-th
    checkpoint only (:func:`thin`).

    A word never correct gets the last checkpoint as its acquisition point and NaN as its
    `first_correct`. On the grid a run was scored on, only a run that has not ended can
    hold one.
    """
    run_id = str(spec_row["run_id"])
    core = [str(word) for word in core_words]
    correct, x = thin(*run_curves(trajectory, run_id, core), thin_factor)

    return _frame(
        "acquisition",
        {
            "run_id": [run_id] * len(core),
            "config": [str(spec_row["config"])] * len(core),
            "seed": np.full(len(core), int(spec_row["seed"])),
            "word": core,
            "acquisition_point": acquisition_point(correct, x),
            "first_correct": first_correct(correct, x),
            "flips": flips(correct),
            "forgotten": forgotten(correct),
        },
    )


def _read_record(spec: Mapping[str, Any]) -> dict[str, Any]:
    """A run's `run.json`, refused unless it is the record of the run the design names."""
    run_id = spec["run_id"]
    record = json.loads(paths.run_record(run_id).read_text(encoding="utf-8"))
    absent = [key for key in _RECORD_KEYS if key not in record]
    if absent:
        raise LexlearnError(f"run {run_id}: run.json has no {absent}. Train the run again")
    for key in ("run_id", "config", "seed"):
        if record[key] != spec[key]:
            raise LexlearnError(
                f"run {run_id}: run.json records {key} {record[key]!r} where the design has "
                f"{spec[key]!r}. The directory holds another run: delete it and train again"
            )
    return record


def collect(
    design: pd.DataFrame, words: pd.DataFrame, *, thin_factor: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every run of the design reduced: the `acquisition` table and the `runs` table.

    For each row of `design`, in order, reads the run's `run.json` and its trajectory from the
    run's directory. Only `run_id`, `config` and `seed` are read from the design. Core words
    are the `core` rows of `words`, in table order. `thin_factor` goes to :func:`reduce_run`
    and changes `acquisition` only.

    Every column of `runs` comes from the run's own record, `stack_id` among them: the stack
    a run trained in is what its record says, not what the design would have it be. The
    analysis sets a learner's stacks against each other (`lexlearn.variance.stack_split`).

    `run.json` is written last, so a run without one is not finished. Every such run is
    reported in one `LexlearnError`: how many, the first few ids, and the folder that was
    searched, `lexlearn.paths.RUNS_DIR`. Runs trained into one folder and read back from
    another look exactly like runs never trained, and the folder is the only thing that tells
    the two apart.

    A run recorded as not ended still gets its rows in both tables, with its `status`,
    `ended` False and `core_read_at` null, and `lexlearn.variance.load_array` refuses it.
    There are two kinds, and `status` tells them apart:

    * `capped`: it stopped at the cap with a core word never read right, and that word has
      only a lower bound for an acquisition point. Raise the cap and train it again.
    * `diverged`: its training loss or one of its weights stopped being a finite number.
      Its rows are reduced from the verdicts it recorded, the last of them scored after
      the failure, and none is an acquisition point to analyse. More training does not
      help: the learning schedule is retuned for every learner and every run trained
      again.

    Never drop either, and never put another seed in its place.
    """
    import pandas as pd

    core = [str(word) for word in words.loc[words["role"] == "core", "word"]]
    if not core:
        raise LexlearnError("the words table has no core rows, so the array has no columns")
    specs = [
        {"run_id": str(run_id), "config": str(config), "seed": int(seed)}
        for run_id, config, seed in zip(
            design["run_id"], design["config"], design["seed"], strict=True
        )
    ]
    if not specs:
        raise LexlearnError("the design table has no runs")
    unfinished = [s["run_id"] for s in specs if not paths.run_record(s["run_id"]).is_file()]
    if unfinished:
        rest = len(unfinished) - _NAMED
        raise LexlearnError(
            f"{len(unfinished)} of {len(specs)} runs have no run.json under {paths.RUNS_DIR} "
            f"and so are not finished: {', '.join(unfinished[:_NAMED])}"
            + (f" and {rest} more" if rest > 0 else "")
            + ". Train them with `lexlearn train` first. If they are trained and sit in "
            f"another folder, export {paths.ENV_RUNS_DIR} to name it: `just` reads that "
            "variable from .env and a bare `uv run lexlearn` does not"
        )

    frames: list[pd.DataFrame] = []
    runs: dict[str, list[Any]] = {name: [] for name in _RECORD_KEYS}
    for spec in specs:
        record = _read_record(spec)
        trajectory = provenance.read_table("trajectory", paths.run_trajectory(spec["run_id"]))
        frames.append(reduce_run(trajectory, spec, core, thin_factor=thin_factor))
        for name in runs:
            runs[name].append(record[name])
        if not record["ended"]:
            # The schema's meaning of the column: null unless the run has ended.
            runs["core_read_at"][-1] = None
    return pd.concat(frames, ignore_index=True), _frame("runs", runs)
