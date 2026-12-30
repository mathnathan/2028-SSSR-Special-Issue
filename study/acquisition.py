"""The `acquisition` step: when each run acquired each word, from the testing records."""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from study import StudyError, files, interaction
from study.files import MEASURES
from study.settings import Settings, run_name

# In every function here `correct` is `(occasions, words)` and `x` is log2 of the presentations
# by each occasion.


def acquisition_point(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The amount of training during which each word was read incorrectly, in doublings."""
    y = correct.astype(np.float64)
    return x[0] + (np.diff(x)[:, None] * (1.0 - (y[:-1] + y[1:]) / 2.0)).sum(axis=0)


def first_correct(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    return np.where(correct.any(axis=0), x[correct.argmax(axis=0)], np.nan)


def mean_of_first_three(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    count = np.cumsum(correct, axis=0)
    total = ((correct & (count <= 3)) * x[:, None]).sum(axis=0)
    return np.where(count[-1] >= 3, total / 3, np.nan)


def first_three_in_a_row(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    row = correct[:-2] & correct[1:-1] & correct[2:]
    return np.where(row.any(axis=0), x[row.argmax(axis=0)], np.nan)


def after_last_misreading(correct: np.ndarray, x: np.ndarray) -> np.ndarray:
    wrong = ~correct
    last = np.where(wrong.any(axis=0), len(x) - 1 - wrong[::-1].argmax(axis=0), -1)
    return np.where(correct[-1], x[np.minimum(last + 1, len(x) - 1)], np.nan)


DEFINITIONS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "Amount of training during which it was misread": acquisition_point,
    "First correct reading": first_correct,
    "Mean of the first three correct readings": mean_of_first_three,
    "Start of the first three correct readings in a row": first_three_in_a_row,
    "First occasion after the last misreading": after_last_misreading,
}


def _one_run(task: tuple[Path, int, int]) -> dict[str, np.ndarray]:
    path, n_core, per_doubling = task
    presentations, _, scores = files.read_record(path)
    correct, x = scores[:, :n_core], np.log2(presentations)
    return {
        "definitions": np.stack([rule(correct, x) for rule in DEFINITIONS.values()]),
        "every_second_occasion": acquisition_point(correct[::2], x[::2]),
        "changes": (correct[1:] != correct[:-1]).sum(axis=0),
        "misread_later": (correct[:-1] & ~correct[1:]).any(axis=0),
        "presentations": presentations[-1],
        "occasions": len(presentations),
        "last_core_word_first_read": presentations[correct.argmax(axis=0).max()],
        "withheld_accuracy": scores[-per_doubling:, n_core:].mean(),
    }


def _shift_from_one_late_misreading(rule: Callable) -> float:
    """For a word read correctly from 2**16 presentations on but for one occasion at 2**23.5."""
    x = 9 + np.arange(15 * 128 + 1) / 128
    steady = (x >= 16)[:, None]
    lapsed = steady.copy()
    lapsed[-65] = False
    return float((rule(lapsed, x) - rule(steady, x))[0])


def _compare_definitions(points: np.ndarray, settings: Settings) -> pd.DataFrame:
    """`points` is `(definitions, learners, words, runs)`."""
    last = math.log2(settings.training.presentations)
    rows = []
    for (name, rule), values in zip(DEFINITIONS.items(), points, strict=True):
        missing = ~np.isfinite(values)
        filled = np.where(missing, last, values)
        row = {
            "definition": name,
            "missing_values": int(missing.sum()),
            "runs_with_a_missing_value": int(missing.any(axis=1).sum()),
        }
        for measure in MEASURES:
            table = interaction.on_measure(filled, measure)
            h = interaction.remove_means(table.mean(axis=2)).h
            chance = interaction.sum_squares_of(interaction.chance_tables(table, settings)).mean()
            size = interaction.size_and_single_run(h, chance, table.shape[2])
            row[f"{measure}_reliability"] = 1.0 - chance / interaction.sum_squares(h)
            row[f"{measure}_reliability_one_run"] = size["reliability_one_run"]
        row["shift_from_one_late_misreading"] = _shift_from_one_late_misreading(rule)
        rows.append(row)
    return pd.DataFrame(rows)


def run(settings: Settings, workers: int) -> None:
    words = files.word_list(settings)
    core = files.words_of(words, "core")
    names, n_runs = settings.learner_names, settings.runs.per_learner
    folder = settings.folders.testing_records
    tasks = [
        (folder / f"{run_name(name, n)}.npz", len(core), settings.testing.per_doubling)
        for name in names
        for n in range(1, n_runs + 1)
    ]
    absent = [path.name for path, *_ in tasks if not path.is_file()]
    if absent:
        raise StudyError(f"{len(absent)} testing records are not in {folder}, first {absent[0]}")
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        found = list(pool.map(_one_run, tasks, chunksize=4))

    shape = (len(names), n_runs, len(core))
    points = np.stack([one["definitions"] for one in found], axis=1).reshape(-1, *shape)
    held = {
        "acquisition_point": points[0],
        "first_correct_reading": points[1],
        "changes": np.stack([one["changes"] for one in found]).reshape(shape),
        "misread_later": np.stack([one["misread_later"] for one in found]).reshape(shape),
    }
    out = settings.folders.results / "acquisition_points"
    out.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        frame = pd.DataFrame(
            {
                "run": np.repeat(np.arange(1, n_runs + 1, dtype=np.int16), len(core)),
                "word": pd.Categorical(np.tile(core, n_runs)),
                **{column: values[i].ravel() for column, values in held.items()},
            }
        )
        frame.to_parquet(out / f"{name}.parquet", index=False, compression="zstd")
    print(f"  wrote {len(names)} files of acquisition points")

    runs = pd.DataFrame(
        {
            "run": [path.stem for path, *_ in tasks],
            "learner": np.repeat(names, n_runs),
            "run_number": np.tile(np.arange(1, n_runs + 1), len(names)),
            **{
                key: [one[key] for one in found]
                for key in (
                    "presentations",
                    "occasions",
                    "last_core_word_first_read",
                    "withheld_accuracy",
                )
            },
        }
    )
    files.write_statistics(settings, "training_runs", runs)

    moved = np.stack([one["every_second_occasion"] for one in found]).reshape(shape) - points[0]
    residual = interaction.mean_squares(points[0].transpose(0, 2, 1))["ms_residual"]
    changes = held["changes"]
    rows = {
        "acquisition_points": points[0].size,
        "never_read_correctly": int(np.isnan(points[1]).sum()),
        "never_misread_later": int((~held["misread_later"]).sum()),
        "share_misread_later": float(held["misread_later"].mean()),
        "changes_median": float(np.median(changes)),
        "changes_5th_percentile": float(np.percentile(changes, 5)),
        "changes_95th_percentile": float(np.percentile(changes, 95)),
        "every_second_occasion_rms_shift": math.sqrt(float(np.mean(np.square(moved)))),
        "every_second_occasion_share_of_variance": float(np.mean(np.square(moved))) / residual,
    }
    frame = pd.DataFrame({"statistic": list(rows), "value": list(rows.values())})
    files.write_statistics(settings, "testing_records", frame)
    comparison = _compare_definitions(points.transpose(0, 1, 3, 2), settings)
    files.write_statistics(settings, "definitions", comparison)


def load_points(settings: Settings, column: str = "acquisition_point") -> np.ndarray:
    """One column of the acquisition points, as `(learners, words, runs)`."""
    n_core = len(files.words_of(files.word_list(settings), "core"))
    tables = []
    for name in settings.learner_names:
        path = settings.folders.results / "acquisition_points" / f"{name}.parquet"
        if not path.is_file():
            raise StudyError(f"{path} is not there: run `python -m study acquisition` first")
        values = pd.read_parquet(path, columns=[column])[column].to_numpy(dtype=np.float64)
        tables.append(values.reshape(settings.runs.per_learner, n_core).T)
    return np.stack(tables)


def load_measures(settings: Settings) -> dict[str, np.ndarray]:
    points = load_points(settings)
    return {measure: interaction.on_measure(points, measure) for measure in MEASURES}
