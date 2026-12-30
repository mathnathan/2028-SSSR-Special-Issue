"""When the learners were tested, and what words they were trained on."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator

import numpy as np

from study import StudyError, files
from study.settings import Learner, Settings


def testing_occasions(first: int, per_doubling: int, words_per_update: int) -> Iterator[int]:
    """Numbers of presentations, evenly spaced in doublings and rounded to a whole update."""
    last = 0
    for j in itertools.count():
        update = math.floor(first * 2.0 ** (j / per_doubling) / words_per_update + 0.5)
        if update > last:
            last = update
            yield update * words_per_update


def training_list(settings: Settings, learner: Learner) -> tuple[list[str], np.ndarray]:
    """The learner's words, and how often each appears in one pass."""
    words = files.word_list(settings)
    core = words[words["role"] == "core"]
    background = words[words["role"] == "background"].head(learner.background_words)
    if len(background) < learner.background_words:
        raise StudyError(f"{learner.name} needs {learner.background_words} background words")
    return (
        [*core["word"], *background["word"]],
        np.concatenate([core["appearances_in_one_pass"], background["appearances_in_one_pass"]]),
    )
