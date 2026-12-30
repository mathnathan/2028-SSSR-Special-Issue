"""The settings files, and the design of learners, runs, and random starting values they define."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from study import StudyError

ROOT = Path(__file__).resolve().parents[1]

FACTORS = {
    "background_words": "Breadth of word exposure",
    "encoder_layers": "Encoder depth",
    "decoder_layers": "Decoder depth",
}


@dataclass(frozen=True)
class Folders:
    word_list: Path
    word_selection: Path
    training_runs: Path | None
    testing_records: Path
    trained: Path
    outside: Path
    results: Path


@dataclass(frozen=True)
class Learner:
    name: str
    encoder_layers: int
    decoder_layers: int
    background_words: int
    seed_key: str


@dataclass(frozen=True)
class Runs:
    per_learner: int
    groups: int


@dataclass(frozen=True)
class Network:
    width: int
    attention_heads: int
    mixing_layers: int
    embedding_vectors: int


@dataclass(frozen=True)
class Training:
    presentations: int
    most_presentations: int
    words_per_update: int
    learning_rate_start: float
    learning_rate_end: float
    learning_rate_falls_over: int
    weight_decay: float
    weights_kept_per_doubling: int


@dataclass(frozen=True)
class Testing:
    first: int
    per_doubling: int
    words_at_once: int


@dataclass(frozen=True)
class Analysis:
    random_splits: int
    permutations: int
    seed: int


@dataclass(frozen=True)
class Simulations:
    no_interaction: int
    three_dimensions: int
    six_dimensions: int
    each_correlation: int


@dataclass(frozen=True)
class WordSelection:
    withheld: int
    seed: int


@dataclass(frozen=True)
class WordSample:
    core: int
    background: int
    withheld: int
    shortest: int
    longest: int
    seed: int


@dataclass(frozen=True)
class Run:
    name: str
    number: int
    starting_weights_seed: int
    word_order_seed: int


@dataclass(frozen=True)
class Group:
    """Runs of one learner that are trained together, and share the seed of their dropout."""

    learner: Learner
    number: int
    runs: tuple[Run, ...]
    dropout_seed: int


@dataclass(frozen=True)
class Settings:
    folders: Folders
    device: str
    learners: tuple[Learner, ...]
    runs: Runs
    network: Network
    training: Training
    testing: Testing
    analysis: Analysis
    simulations: Simulations
    word_selection: WordSelection
    word_sample: WordSample | None = None

    @property
    def learner_names(self) -> list[str]:
        return [learner.name for learner in self.learners]

    def factors(self) -> pd.DataFrame:
        """The three design factors, one row a learner."""
        rows = [[getattr(learner, name) for name in FACTORS] for learner in self.learners]
        return pd.DataFrame(rows, index=self.learner_names, columns=list(FACTORS), dtype=float)

    def groups(self) -> list[Group]:
        size = self.runs.per_learner // self.runs.groups
        found = []
        for learner in self.learners:
            key = learner.seed_key
            runs = [
                Run(
                    name=run_name(learner.name, n),
                    number=n,
                    starting_weights_seed=derive_seed(key, "init", n),
                    word_order_seed=derive_seed(key, "order", n),
                )
                for n in range(1, self.runs.per_learner + 1)
            ]
            for g in range(1, self.runs.groups + 1):
                members = tuple(runs[(g - 1) * size : g * size])
                found.append(Group(learner, g, members, derive_seed(key, "dropout", g)))
        return found


def run_name(learner: str, number: int) -> str:
    return f"{learner}_run{number:02d}"


def derive_seed(key: str, stream: str, index: int) -> int:
    """A starting value for one stream of random numbers: `init`, `order`, or `dropout`."""
    digest = hashlib.sha256(f"{key}:{stream}:{index}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31 - 1) + 1


def _section(kind: type, values: Any, where: str) -> Any:
    known = {field.name for field in fields(kind)}
    if not isinstance(values, dict) or set(values) != known:
        wrong = sorted(known ^ set(values or ()))
        raise StudyError(f"settings, {where}: these keys are missing or unknown: {wrong}")
    return kind(**values)


def load(path: str | Path) -> Settings:
    path = Path(path)
    if not path.is_file():
        raise StudyError(f"there is no settings file {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    folders = {k: None if v is None else ROOT / v for k, v in raw["folders"].items()}
    kinds = {
        "runs": Runs,
        "network": Network,
        "training": Training,
        "testing": Testing,
        "analysis": Analysis,
        "simulations": Simulations,
        "word_selection": WordSelection,
    }
    if "word_sample" in raw:
        kinds["word_sample"] = WordSample
    settings = Settings(
        folders=_section(Folders, folders, "folders"),
        device=raw["device"],
        learners=tuple(_section(Learner, one, "learners") for one in raw["learners"]),
        **{name: _section(kind, raw[name], name) for name, kind in kinds.items()},
    )
    if settings.runs.per_learner % settings.runs.groups or settings.runs.groups % 2:
        raise StudyError("settings, runs: groups must be even and must divide per_learner")
    kept = settings.training.weights_kept_per_doubling
    if kept and settings.testing.per_doubling % kept:
        raise StudyError("settings: weights_kept_per_doubling must divide testing.per_doubling")
    return settings
