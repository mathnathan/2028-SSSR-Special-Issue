"""Provenance: one `.prov.json` beside every derived table, and the only table reader and writer.

Sidecar payload::

    {
      "stage":        "decompose",
      "table":        "interaction",
      "rows":         4000,
      "git_sha":      "40 hex, or unknown",
      "dirty":        false,          # true: the tree held a change or a file not in git_sha
      "config_hash":  "64 hex",       # lexlearn.config.config_hash
      "input_hashes": {"<repo-relative path>": "64 hex", ...},
      "bridge_sha":   "40 hex",       # parsed out of uv.lock
      "lexlearn_version": "0.1.0",
      "timestamp":    "2026-10-09T14:03:11+00:00",
      "notes":        {...}           # free-form, small: counts a reader needs beside the table
    }

Input paths are stored repo-relative with forward slashes where they sit inside the repository,
so a sidecar written here checks out in a co-author's clone. Hashing is over BYTES, never a
parsed frame.

:func:`write_table` and :func:`read_table` are the only way a table reaches or leaves disk.
Both validate against :mod:`lexlearn.schemas`, so a table that drifted from its schema fails at
the boundary rather than three verbs later.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from lexlearn import __version__, schemas
from lexlearn.paths import LOCKFILE, PER_RUN_TABLES, REPO_ROOT, table_path

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import pandas as pd

__all__ = [
    "BRIDGE_SHA_RE",
    "SIDECAR_SUFFIX",
    "bridge_commit",
    "git_dirty",
    "git_sha",
    "read_table",
    "sha256_file",
    "sidecar_path",
    "write_sidecar",
    "write_table",
]

#: Appended to the full filename, extension included.
SIDECAR_SUFFIX = ".prov.json"

#: Matches the 40-hex BRIDGE commit inside `uv.lock`. uv records a git dependency as a URL with
#: a `#<sha>` fragment. Anchored on the repository name so it cannot match another package.
BRIDGE_SHA_RE = re.compile(r"BRIDGE[^\"'\s]*#(?P<sha>[0-9a-f]{40})\b")


def sidecar_path(artifact_path: str | Path) -> Path:
    """`Path(str(artifact_path) + SIDECAR_SUFFIX)`.

    `Path.with_suffix` is WRONG here: it would replace `.parquet`, not append.
    """
    return Path(str(artifact_path) + SIDECAR_SUFFIX)


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """64-hex sha256 of a file's raw bytes, read in chunks so a large file stays off the heap."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _git(*args: str) -> str | None:
    """Output of `git -C REPO_ROOT <args>`, or None when git or the checkout is missing.

    The explicit `-C` matters: resolving from the process CWD finds the wrong repository.
    """
    try:
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout


def git_sha() -> str:
    """Commit sha of HEAD, or the literal `"unknown"` outside a git checkout.

    A sentinel rather than an exception: recording provenance must not break a valid run.
    """
    out = _git("rev-parse", "HEAD")
    return out.strip() if out and out.strip() else "unknown"


def git_dirty() -> bool:
    """Whether the working tree differs from HEAD. False outside a git checkout.

    A changed tracked file counts, and so does a file git has never seen: a sidecar that
    says `dirty: false` names a commit, and a new module is not in that commit.

    IGNORED FILES DO NOT COUNT. Every table and every run directory a verb writes is ignored
    (`.gitignore`), so a fresh clone that has run the whole pipeline is still clean.

    `--untracked-files=normal` is spelled out because a user's own git settings can set
    `status.showUntrackedFiles=no`, which would hide a new module again.
    """
    out = _git("status", "--porcelain", "--untracked-files=normal")
    return bool(out and out.strip())


def bridge_commit(lockfile: str | Path | None = None) -> str:
    """The 40-hex BRIDGE commit `uv.lock` resolved (default `paths.LOCKFILE`).

    `uv.lock`, not `pyproject.toml`: the latter declares `branch = "main"`, which records
    intent, not a revision. `ValueError` on no match, or on matches that disagree.
    """
    text = Path(lockfile or LOCKFILE).read_text(encoding="utf-8")
    found = {match.group("sha") for match in BRIDGE_SHA_RE.finditer(text)}
    if len(found) != 1:
        raise ValueError(
            f"expected one BRIDGE commit in {lockfile or LOCKFILE}, found {sorted(found)}"
        )
    return found.pop()


def _portable(path: Path) -> str:
    """Repo-relative with forward slashes when inside the repository, else absolute."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def write_sidecar(
    artifact_path: str | Path,
    *,
    stage: str,
    config_hash: str,
    inputs: Sequence[str | Path] = (),
    table: str = "",
    rows: int | None = None,
    notes: Mapping[str, Any] | None = None,
) -> Path:
    """Write the `.prov.json` for an artifact that is already on disk.

    `inputs` must be complete, the config files included: an unlisted input is a change
    nothing can detect. `config_hash` is passed in, not recomputed, so the recorded hash is
    the one the verb ran under. Written atomically, key-sorted, with a trailing newline.
    """
    payload = {
        "stage": stage,
        "table": table,
        "rows": rows,
        "git_sha": git_sha(),
        "dirty": git_dirty(),
        "config_hash": config_hash,
        "input_hashes": {_portable(Path(p)): sha256_file(p) for p in inputs},
        "bridge_sha": bridge_commit(),
        "lexlearn_version": __version__,
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "notes": dict(notes or {}),
    }
    target = sidecar_path(artifact_path)
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, target)
    return target


def write_table(
    table: str,
    frame: pd.DataFrame,
    *,
    stage: str,
    config_hash: str,
    inputs: Sequence[str | Path] = (),
    notes: Mapping[str, Any] | None = None,
    path: str | Path | None = None,
) -> Path:
    """Validate `frame` as `table`, write it as parquet, then write its sidecar.

    Columns are reordered to the schema's order. `ValueError` when the frame fails its schema
    or repeats a primary key: a duplicated row silently doubles its weight in every mean taken
    over the table. `path` is required for a per-run table and optional otherwise.
    """
    if path is None:
        if table in PER_RUN_TABLES:
            raise ValueError(f"{table!r} is written once per run; pass its path")
        path = table_path(table)
    target = Path(path)
    ordered = schemas.validate(frame, table)[list(schemas.column_names(table))]
    key = list(schemas.PRIMARY_KEYS[table])
    if bool(ordered.duplicated(subset=key).any()):
        raise ValueError(f"{table}: primary key {key} is not unique")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    ordered.to_parquet(temporary, index=False)
    os.replace(temporary, target)
    write_sidecar(
        target,
        stage=stage,
        config_hash=config_hash,
        inputs=inputs,
        table=table,
        rows=len(ordered),
        notes=notes,
    )
    return target


def read_table(table: str, path: str | Path | None = None) -> pd.DataFrame:
    """Read a table and check it against its schema.

    `FileNotFoundError` asks whether the verb that writes the table has run, since a missing
    input almost always means an earlier verb has not.
    """
    import pandas as pd

    if path is None:
        if table in PER_RUN_TABLES:
            raise ValueError(f"{table!r} is written once per run; pass its path")
        path = table_path(table)
    target = Path(path)
    if not target.is_file():
        raise FileNotFoundError(f"{target} does not exist. Has the verb that writes it run?")
    frame = pd.read_parquet(target)
    for spec in schemas.SCHEMAS[table]:
        if spec.name in frame.columns and str(frame[spec.name].dtype) != spec.dtype:
            frame[spec.name] = frame[spec.name].astype(spec.dtype)
    return schemas.validate(frame, table)
