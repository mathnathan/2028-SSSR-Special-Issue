"""The one place that knows the repository layout.

Nothing else in `lexlearn` builds a path out of string literals.

* :data:`REPO_ROOT` derives from ``__file__``, never from the CWD. Correct only for the editable
  ``src/`` install `uv sync` produces.
* ``$LEXLEARN_RUNS_DIR`` and ``$LEXLEARN_WEIGHTS_DIR`` are read ONCE, at import. A test that
  monkeypatches either must ``importlib.reload(lexlearn.paths)`` afterwards or the patch does
  nothing.

Every derived table is one flat parquet under ``data/derived/``, named for its key in
:data:`lexlearn.schemas.SCHEMAS`. The one exception is ``trajectory``, which is written once per
training run inside that run's directory. A test asserts the two registries agree.

Stdlib-only, so a hook or a bare interpreter can import it.
"""

from __future__ import annotations

import os
from pathlib import Path

__all__ = [
    "CONFIGS_DIR",
    "DATA_DIR",
    "DERIVED_DIR",
    "ENV_RUNS_DIR",
    "ENV_WEIGHTS_DIR",
    "EXTERNAL_DIR",
    "EXTERNAL_MANIFEST",
    "FIGURES_DIR",
    "LOCKFILE",
    "PER_RUN_TABLES",
    "REPO_ROOT",
    "RUNS_DIR",
    "SUPPLEMENT_DIR",
    "TABLE_PATHS",
    "WEIGHTS_DIR",
    "run_dir",
    "run_record",
    "run_trajectory",
    "run_weights_dir",
    "table_path",
]

ENV_RUNS_DIR = "LEXLEARN_RUNS_DIR"
ENV_WEIGHTS_DIR = "LEXLEARN_WEIGHTS_DIR"


def _env_dir(name: str, default: Path | None) -> Path | None:
    """Directory named by env var `name`, else `default`. `~` expanded, never resolved.

    Resolving would record a symlink's physical target in every sidecar. Empty or
    whitespace-only is treated as unset. Always export an absolute path.
    """
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else default


REPO_ROOT: Path = Path(__file__).resolve().parents[2]

#: `lexlearn.provenance.bridge_commit()` parses the resolved BRIDGE sha out of this.
LOCKFILE: Path = REPO_ROOT / "uv.lock"

CONFIGS_DIR: Path = REPO_ROOT / "configs"

DATA_DIR: Path = REPO_ROOT / "data"

#: Never committed. `MANIFEST.toml` is the single registry of external sources.
EXTERNAL_DIR: Path = DATA_DIR / "external"
EXTERNAL_MANIFEST: Path = EXTERNAL_DIR / "MANIFEST.toml"

#: Every derived parquet, flat. One table is one file, so a verb either wrote its output or it
#: did not; a directory of shards makes "half written" a state.
DERIVED_DIR: Path = DATA_DIR / "derived"

#: One directory per training run. Gitignored. Relocatable via `$LEXLEARN_RUNS_DIR`.
RUNS_DIR: Path = _env_dir(ENV_RUNS_DIR, REPO_ROOT / "runs") or REPO_ROOT / "runs"

#: Where saved weights go when they are kept apart from the runs, on a larger drive:
#: `$LEXLEARN_WEIGHTS_DIR`. `None` keeps each run's weights inside its own directory.
#:
#: The weights are the bulk of a run: 1.7 to 2.6 GB under base.yaml's 16 a doubling (240
#: files), 12 to 18 GB if all 1,638 of its scored checkpoints were kept. Nothing but a later
#: re-reading of a save needs them. A run's record and trajectory are a few MB and
#: every analysis reads them. Keeping the two apart lets the small files stay on a fast disk
#: and the analysis go on when the large drive is unplugged.
#:
#: **The directory must already exist.** `lexlearn train` refuses to start when it does
#: not, and never creates it: a drive that is not mounted leaves an empty mount point behind,
#: and creating the directory there would put the weights on the system disk.
WEIGHTS_DIR: Path | None = _env_dir(ENV_WEIGHTS_DIR, None)

#: Table name -> its path, in pipeline order. Stage numbers are the outline's.
#:
#: ==============  =====  ==========================================================
#: table           stage  one row is
#: ==============  =====  ==========================================================
#: ``words``       1      a word, with its role (core, background, holdout) and features
#: ``neighbours``  1      a scored word under one training set: the neighbours trained on
#: ``design``      1, 3   a training run: one configuration under one seed
#: ``runs``        2      a finished run: did it end, when, did it forget
#: ``acquisition`` 2      one acquisition point: a run by a core word. This is `A`
#: ``pilot``       3      one pilot statistic: sigma, exchangeability, resolution, seed budget
#: ``interaction`` 4      one cell of the decomposition, on one scale
#: ``variance``    4      one variance-accounting statistic, on one scale
#: ``spectrum``    5a     one singular value of the interaction against its null
#: ``loadings``    5a     one learner or word loading on a retained component
#: ``denoised``    5a     one cell of the denoised interaction
#: ``naming``      5b     one feature tested against one retained component
#: ``summary``     4, 5b  one statistic the article reads off the stage tables
#: ``recovery``    5a, 5b one statistic of the method run on arrays with a known answer
#: ==============  =====  ==========================================================
TABLE_PATHS: dict[str, Path] = {
    name: DERIVED_DIR / f"{name}.parquet"
    for name in (
        "words",
        "neighbours",
        "design",
        "runs",
        "acquisition",
        "pilot",
        "interaction",
        "variance",
        "spectrum",
        "loadings",
        "denoised",
        "naming",
        "summary",
        "recovery",
    )
}

#: Where `lexlearn figures` saves the article's figures. Under `data/derived/`, since each is
#: drawn from the tables there and can be drawn again.
FIGURES_DIR: Path = DERIVED_DIR / "figures"

#: Where `lexlearn supplement` writes the supplement's printed tables, its figure and its
#: data files, each beside a sidecar. CSV and not parquet: they are text for a reader.
SUPPLEMENT_DIR: Path = DERIVED_DIR / "supplement"

#: Tables written once per run, inside the run's own directory, never under `data/derived/`.
PER_RUN_TABLES: tuple[str, ...] = ("trajectory",)


def table_path(name: str) -> Path:
    """Look one derived table up in :data:`TABLE_PATHS`. Not created, not checked.

    `KeyError` on an unknown name, listing the known ones. A verb that invents a filename is a
    verb whose output nothing else can join to.
    """
    try:
        return TABLE_PATHS[name]
    except KeyError:
        known = ", ".join(TABLE_PATHS)
        raise KeyError(f"unknown table {name!r}; known tables are {known}") from None


def run_dir(run_id: str) -> Path:
    """`RUNS_DIR / run_id`. Not created: a typo'd `run_id` must fail a read."""
    if not run_id or "/" in run_id or run_id in {".", ".."}:
        raise ValueError(f"not a run id: {run_id!r}")
    return RUNS_DIR / run_id


def run_record(run_id: str) -> Path:
    """`run.json`: what the run was and how it ended. **Its presence means the run is complete.**

    Written last, so an interrupted run has none and is trained again from the start.
    """
    return run_dir(run_id) / "run.json"


def run_trajectory(run_id: str) -> Path:
    """The run's `trajectory` table: one row per (checkpoint, word)."""
    return run_dir(run_id) / "trajectory.parquet"


def run_weights_dir(run_id: str) -> Path:
    """Where the run's saved weights go, one file per kept checkpoint.

    `WEIGHTS_DIR / run_id` when `$LEXLEARN_WEIGHTS_DIR` is set, and the `weights` folder
    inside the run's own directory when it is not. Weights are found again only under the
    setting they were written under, so `run.json` records the folder as `weights_dir`.
    """
    if WEIGHTS_DIR is not None:
        return WEIGHTS_DIR / run_dir(run_id).name
    return run_dir(run_id) / "weights"
