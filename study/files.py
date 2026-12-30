"""Reading and writing the study's tables and testing records."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from study import StudyError
from study.settings import Settings

CHARACTERISTICS = {
    "opc": "OPC",
    "neighborhood_density": "Neighborhood density",
    "frequency_log10_per_million_plus_1": "Frequency",
    "length_letters": "Length",
}

MEASURES = {
    "acquisition_point": "Acquisition point",
    "relative_acquisition_point": "Relative acquisition point",
}


def read_csv(path: Path, **options) -> pd.DataFrame:
    """A table as it was written: every digit kept, and `null` or `nan` read as words."""
    if not path.is_file():
        raise StudyError(f"{path} is not there. The README gives the order of the steps")
    return pd.read_csv(
        path, float_precision="round_trip", keep_default_na=False, na_values=[""], **options
    )


def write_csv(frame: pd.DataFrame, path: Path, index: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=index)
    print(f"  wrote {_shown(path)}")


def _shown(path: Path) -> str:
    from study.settings import ROOT

    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def statistics_folder(settings: Settings) -> Path:
    return settings.folders.results / "statistics"


def read_statistics(settings: Settings, name: str) -> pd.DataFrame:
    return read_csv(statistics_folder(settings) / f"{name}.csv")


def write_statistics(settings: Settings, name: str, frame: pd.DataFrame, index=False) -> None:
    write_csv(frame, statistics_folder(settings) / f"{name}.csv", index)


def word_list(settings: Settings) -> pd.DataFrame:
    """The words by role. Background words are in the order in which they were chosen.

    The order matters: a training list is shuffled from it, so another order gives other runs.
    """
    words = read_csv(settings.folders.word_list)
    sample = settings.word_sample
    if sample is None:
        return words
    fits = words["length_letters"].between(sample.shortest, sample.longest)
    rng = np.random.default_rng(sample.seed)
    parts = []
    for role in ("core", "background", "withheld"):
        rows = np.flatnonzero((words["role"] == role) & fits)
        chosen = np.sort(rng.choice(rows, getattr(sample, role), replace=False))
        parts.append(words.iloc[chosen])
    return pd.concat(parts, ignore_index=True)


def pronunciations(words: pd.DataFrame) -> dict[str, tuple[str, ...]]:
    """The phonemes of each word of the list, without the marks of stress."""
    return {
        word: tuple(phoneme.rstrip("012") for phoneme in phonemes.split())
        for word, phonemes in zip(words["word"], words["phonemes"], strict=True)
    }


def words_of(words: pd.DataFrame, role: str) -> list[str]:
    return words.loc[words["role"] == role, "word"].tolist()


def core_table(settings: Settings) -> pd.DataFrame:
    words = word_list(settings)
    return words[words["role"] == "core"].set_index("word")


def write_record(
    path: Path, presentations: np.ndarray, loss: np.ndarray, correct: np.ndarray
) -> None:
    """One run's testing record. `correct` is `(occasions, words)`: core words, then withheld."""
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        presentations=np.asarray(presentations, dtype=np.int64),
        loss=np.asarray(loss, dtype=np.float64),
        correct=np.packbits(correct.T, axis=1),
    )


def read_record(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`(presentations, loss, correct)`, as :func:`write_record` took them."""
    if not path.is_file():
        raise StudyError(f"the testing record {path} is not there")
    with np.load(path) as held:
        presentations, loss, packed = held["presentations"], held["loss"], held["correct"]
    correct = np.unpackbits(packed, axis=1, count=len(presentations)).astype(bool).T
    return presentations, loss, correct
