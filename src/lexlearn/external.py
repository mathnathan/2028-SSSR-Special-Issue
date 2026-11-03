"""The registry of external data files (outline, Stage 1).

The study reads files it did not make: the d-ELP word list the core words are drawn from, the
SUBTLEX-US frequencies, and a few more. `data/external/MANIFEST.toml` registers each one with
its licence, the date it was fetched and the sha256 of its primary file. This module reads
that registry and hands out a file only after its checksum matches.

**A config names a source, never a path.** `words.core_source: delp_word_level` goes through
:func:`source_file`, so a verb cannot read a file the manifest does not describe.

**A path that exists is not the registered file.** A file fetched again from a site that has
changed sits at the same path with different rows. Only the checksum tells the two apart,
which is why :func:`source_file` hashes the file on every call.

None of the files is committed. Several forbid redistribution.

Stdlib only.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from lexlearn import LexlearnError, paths
from lexlearn.provenance import sha256_file

__all__ = ["FIELDS", "STATES", "Source", "load_manifest", "source_file", "status"]

#: The field contract: every `[sources.<name>]` table carries all of these and no other. The
#: header of `MANIFEST.toml` says what each one means.
FIELDS: Final[tuple[str, ...]] = (
    "tier",
    "url",
    "doi",
    "version",
    "retrieved",
    "license",
    "redistributable",
    "sha256",
    "path",
    "citation_key",
    "required_for",
    "contact",
    "n_items",
    "unit_of_observation",
    "population",
    "collection_method",
    "known_limitations",
    "fields_used",
)

#: What :func:`status` can say about a source, in the order the checks run.
STATES: Final[tuple[str, ...]] = ("not obtained", "file missing", "checksum mismatch", "in hand")

#: The type TOML must give each field a :class:`Source` keeps.
_TYPES: Final[dict[str, type]] = {
    "tier": int,
    "path": str,
    "sha256": str,
    "retrieved": str,
    "license": str,
    "redistributable": bool,
    "fields_used": list,
}


@dataclass(frozen=True, slots=True)
class Source:
    """One registered source: the part of its manifest entry the code acts on.

    `path` is the primary file, absolute, or `None` when the entry registers no file.
    `retrieved` is the date the file was fetched, and the empty string means the source is
    not obtained. `sha256` is the checksum of the primary file as fetched.

    `tier` is 1 for an open file, 2 for one behind an account or a request, 3 for one under
    a data-use agreement. `fields_used` lists the columns the project reads from the file.
    """

    name: str
    tier: int
    path: Path | None
    sha256: str
    retrieved: str
    license: str
    redistributable: bool
    fields_used: tuple[str, ...]


def load_manifest(manifest: Path | None = None) -> dict[str, Source]:
    """Every source in the manifest, by name, in file order.

    `manifest` defaults to `paths.EXTERNAL_MANIFEST`. A `path` in the file is relative to the
    directory the manifest sits in, which for the real one is `data/external/`.

    Raises `LexlearnError` when the manifest is absent or is not TOML, and when an entry
    breaks the field contract: a field of :data:`FIELDS` missing, a field nobody declared,
    or a value of the wrong type. A registry with a hole in it is fixed before anything
    reads a file through it.

    Nothing is hashed here, so a source this returns may still be absent from the disk.
    """
    manifest = Path(manifest) if manifest is not None else paths.EXTERNAL_MANIFEST
    try:
        with open(manifest, "rb") as handle:
            document = tomllib.load(handle)
    except FileNotFoundError:
        raise LexlearnError(f"no external-data manifest at {manifest}") from None
    except tomllib.TOMLDecodeError as error:
        raise LexlearnError(f"{manifest} is not valid TOML: {error}") from None
    base = manifest.absolute().parent
    return {
        name: _source(name, entry, base, manifest)
        for name, entry in document.get("sources", {}).items()
    }


def _source(name: str, entry: dict[str, Any], base: Path, manifest: Path) -> Source:
    """One entry as a :class:`Source`, after the field contract is checked."""
    problems = [f"missing field {field!r}" for field in FIELDS if field not in entry]
    problems += [f"undeclared field {field!r}" for field in entry if field not in FIELDS]
    problems += [
        f"{field} must be a TOML {kind.__name__}"
        for field, kind in _TYPES.items()
        if field in entry and type(entry[field]) is not kind
    ]
    if problems:
        raise LexlearnError(f"{manifest}: [sources.{name}] breaks the field contract: {problems}")
    return Source(
        name=name,
        tier=entry["tier"],
        path=base / entry["path"] if entry["path"] else None,
        sha256=entry["sha256"],
        retrieved=entry["retrieved"],
        license=entry["license"],
        redistributable=entry["redistributable"],
        fields_used=tuple(entry["fields_used"]),
    )


def _state(source: Source) -> tuple[str, str]:
    """The source's state, one of :data:`STATES`, and the sha256 found when a file was hashed."""
    if not source.retrieved:
        return "not obtained", ""
    if source.path is None or not source.path.is_file():
        return "file missing", ""
    found = sha256_file(source.path)
    return ("in hand" if found == source.sha256 else "checksum mismatch"), found


def source_file(name: str, manifest: Path | None = None) -> Path:
    """The primary file of source `name`, after its checksum has matched the manifest.

    This is the only way a file under `data/external/` reaches the pipeline. The whole file
    is hashed on every call. That is cheap beside anything done with the file afterwards.

    Raises `LexlearnError`, each with its own message, when

    * no source is called `name`,
    * the source is not obtained (`retrieved` is empty),
    * the source is registered as obtained and its file is absent, or
    * the file's sha256 differs from the manifest's. A moved checksum means a different file
      than the one registered. Editing the manifest to match makes the error go away and
      leaves every number computed from the old file without a source.
    """
    sources = load_manifest(manifest)
    if name not in sources:
        raise LexlearnError(
            f"no external source is called {name!r}. The manifest registers: "
            f"{', '.join(sources) or 'none'}"
        )
    source = sources[name]
    state, found = _state(source)
    if state == "not obtained":
        raise LexlearnError(
            f"external source {name!r} is not obtained: its `retrieved` date is empty. "
            "data/external/README.md says how to get it"
        )
    if state == "file missing":
        where = source.path if source.path is not None else "no `path` is registered"
        raise LexlearnError(
            f"external source {name!r} is registered as obtained on {source.retrieved} and "
            f"its file is absent: {where}"
        )
    if state == "checksum mismatch":
        raise LexlearnError(
            f"external source {name!r}: {source.path} has sha256 {found} and the manifest "
            f"registers {source.sha256}. A moved checksum means this is a different file "
            "than the one registered. Restore the registered file, or register this one "
            "on purpose with its own date and checksum"
        )
    assert source.path is not None  # "in hand" is reached only through a file that exists
    return source.path


def status(manifest: Path | None = None) -> list[dict[str, str]]:
    """One row per source, in file order: `name`, `tier`, `state` and `path`, all strings.

    `state` is one of :data:`STATES`. `"in hand"` means the file is there and its checksum
    matches. `"file missing"` means the manifest calls the source obtained and no file is at
    its path. `path` is the empty string when the entry registers none.

    Never raises for a file that is absent or has changed: this is the report that says so.
    It hashes every file that is present, so it reads every byte under `data/external/` that
    the manifest registers.
    """
    return [
        {
            "name": source.name,
            "tier": str(source.tier),
            "state": _state(source)[0],
            "path": str(source.path) if source.path is not None else "",
        }
        for source in load_manifest(manifest).values()
    ]
