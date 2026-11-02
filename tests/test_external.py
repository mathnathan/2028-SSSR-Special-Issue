"""`lexlearn.external`, the registry of external data files.

Most tests write their own manifest and files under `tmp_path` and need nothing on disk.
Each docstring names its oracle: `hashlib` over bytes the test wrote, the header of the real
`MANIFEST.toml` (an independent statement of the field contract), or a planted defect.

The one test that touches the real files carries the `data` mark and skips a source whose
file is not on this machine. It hashes each file and parses none.
"""

from __future__ import annotations

import hashlib
import json
import re
import tomllib
from pathlib import Path

import pytest

from lexlearn import LexlearnError, external, paths

#: What `required_for` may hold: the uses the research outline has for a source.
USES = {
    "stage1_core_words",
    "stage1_background_words",
    "stage5b_word_features",
    "check_of_corpus_opc",
    "discussion_test_in_children",
}

CONTENT = b"word\tcount\ncat\t7\n"


def _entry(**changes: object) -> dict[str, object]:
    """A complete, valid entry for a source that is not obtained."""
    entry: dict[str, object] = {
        "tier": 1,
        "url": "https://example.org",
        "doi": "",
        "version": "",
        "retrieved": "",
        "license": "unconfirmed",
        "redistributable": False,
        "sha256": "",
        "path": "",
        "citation_key": "key",
        "required_for": [],
        "contact": "nobody",
        "n_items": 0,
        "unit_of_observation": "one word",
        "population": "words",
        "collection_method": "written by a test",
        "known_limitations": "none",
        "fields_used": [],
    }
    entry.update(changes)
    return entry


def _write_manifest(directory: Path, sources: dict[str, dict[str, object]]) -> Path:
    """Write `sources` as a manifest in `directory`. JSON scalars and lists are valid TOML."""
    lines = ["[manifest]", "schema_version = 2", ""]
    for name, entry in sources.items():
        lines.append(f"[sources.{name}]")
        lines += [f"{field} = {json.dumps(value)}" for field, value in entry.items()]
        lines.append("")
    manifest = directory / "MANIFEST.toml"
    manifest.write_text("\n".join(lines), encoding="utf-8")
    return manifest


def _in_hand(directory: Path, relative: str = "public/list.txt") -> dict[str, object]:
    """Write `CONTENT` at `relative` and return an entry that registers it correctly."""
    target = directory / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(CONTENT)
    return _entry(
        retrieved="2026-10-04",
        path=relative,
        sha256=hashlib.sha256(CONTENT).hexdigest(),
        fields_used=["word", "count"],
    )


@pytest.fixture
def four_states(tmp_path: Path) -> Path:
    """A manifest with one source in each state: in hand, not obtained, missing, changed."""
    changed = _in_hand(tmp_path, "public/changed.txt")
    changed["sha256"] = hashlib.sha256(CONTENT + b"x").hexdigest()
    return _write_manifest(
        tmp_path,
        {
            "good": _in_hand(tmp_path),
            "planned": _entry(tier=2),
            "gone": _entry(retrieved="2026-10-04", path="public/gone.txt", sha256="0" * 64, tier=3),
            "changed": changed,
        },
    )


# --------------------------------------------------------------------------
# The real manifest
# --------------------------------------------------------------------------


def test_the_header_the_code_and_every_entry_state_one_field_contract() -> None:
    """Oracle: the manifest's own header, read as text, against `FIELDS` and each entry.

    Three statements of one contract. A field added to one and not the others fails here.
    The header and the code agree on the order too; an entry may list its fields in any.
    """
    text = paths.EXTERNAL_MANIFEST.read_text(encoding="utf-8")
    header = text.split("[manifest]")[0]
    declared = tuple(re.findall(r"^#   ([a-z_0-9]+) {2,}\S", header, flags=re.MULTILINE))
    assert declared == external.FIELDS

    entries = tomllib.loads(text)["sources"]
    assert entries, "the manifest registers no source"
    for name, entry in entries.items():
        assert set(entry) == set(external.FIELDS), name
    assert list(external.load_manifest()) == list(entries)


def test_every_real_entry_is_either_obtained_in_full_or_not_at_all() -> None:
    """Oracle: the header's rule that an empty `retrieved`, `sha256` and `path` go together.

    An obtained source has a date, a 64-hex checksum and a file under `data/external/`. A
    source that is not obtained has none of the three. `required_for` holds outline uses only.
    """
    entries = tomllib.loads(paths.EXTERNAL_MANIFEST.read_text(encoding="utf-8"))["sources"]
    for name, source in external.load_manifest().items():
        if source.retrieved:
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", source.retrieved), name
            assert re.fullmatch(r"[0-9a-f]{64}", source.sha256), name
            assert source.path is not None and source.path.is_absolute(), name
            assert paths.EXTERNAL_DIR in source.path.parents, name
        else:
            assert (source.sha256, source.path) == ("", None), name
        assert set(entries[name]["required_for"]) <= USES, name
        assert source.tier in (1, 2, 3), name


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------


def test_a_path_is_resolved_against_the_manifest_directory(tmp_path: Path) -> None:
    """Oracle: hand construction. The entry says `public/list.txt`; the manifest sits in
    `tmp_path`; so the source's path is `tmp_path / "public/list.txt"`, and an empty path is
    `None`."""
    manifest = _write_manifest(tmp_path, {"good": _in_hand(tmp_path), "planned": _entry(tier=2)})
    sources = external.load_manifest(manifest)

    assert list(sources) == ["good", "planned"]
    good = sources["good"]
    assert good.path == tmp_path / "public" / "list.txt"
    assert good.path.is_absolute()
    assert (good.name, good.tier, good.retrieved) == ("good", 1, "2026-10-04")
    assert good.sha256 == hashlib.sha256(CONTENT).hexdigest()
    assert (good.license, good.redistributable) == ("unconfirmed", False)
    assert good.fields_used == ("word", "count")
    assert sources["planned"].path is None
    assert sources["planned"].tier == 2


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"sha256": None}, "missing field 'sha256'"),
        ({"path": None}, "missing field 'path'"),
        ({"fields_used": None}, "missing field 'fields_used'"),
        ({"colour": "blue"}, "undeclared field 'colour'"),
        ({"tier": "1"}, "tier must be a TOML int"),
        ({"redistributable": "no"}, "redistributable must be a TOML bool"),
        ({"tier": True}, "tier must be a TOML int"),
    ],
)
def test_an_entry_that_breaks_the_field_contract_is_refused(
    tmp_path: Path, change: dict[str, object], message: str
) -> None:
    """Planted defects, one per case: a field removed, a field invented, a value of the
    wrong type. The control is the same entry unchanged, which loads."""
    entry = _entry()
    assert external.load_manifest(_write_manifest(tmp_path, {"a": entry}))["a"].tier == 1

    for field, value in change.items():
        if value is None:
            del entry[field]
        else:
            entry[field] = value
    with pytest.raises(LexlearnError, match=re.escape(message)):
        external.load_manifest(_write_manifest(tmp_path, {"a": entry}))


def test_an_absent_or_unreadable_manifest_is_refused(tmp_path: Path) -> None:
    """Planted: a path with no file, then a file that is not TOML."""
    with pytest.raises(LexlearnError, match="no external-data manifest"):
        external.load_manifest(tmp_path / "MANIFEST.toml")
    broken = tmp_path / "MANIFEST.toml"
    broken.write_text("[sources.a\ntier = 1\n", encoding="utf-8")
    with pytest.raises(LexlearnError, match="not valid TOML"):
        external.load_manifest(broken)


# --------------------------------------------------------------------------
# Verifying
# --------------------------------------------------------------------------


def test_a_registered_file_is_returned_once_its_checksum_matches(four_states: Path) -> None:
    """Oracle: `hashlib.sha256` over the bytes the test wrote, computed without the package."""
    path = external.source_file("good", four_states)
    assert path == four_states.parent / "public" / "list.txt"
    assert path.read_bytes() == CONTENT


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("nowhere", "no external source is called 'nowhere'"),
        ("planned", "is not obtained"),
        ("gone", "its file is absent"),
        ("changed", "A moved checksum means this is a different file"),
    ],
)
def test_source_file_raises_each_of_its_four_errors(
    four_states: Path, name: str, message: str
) -> None:
    """Planted: one source per failure. Each message is matched, so a case cannot pass
    because another check fired first."""
    with pytest.raises(LexlearnError, match=re.escape(message)):
        external.source_file(name, four_states)


def test_a_source_marked_obtained_with_no_path_is_a_missing_file(tmp_path: Path) -> None:
    """Planted: `retrieved` set and `path` empty. The registry says the file is in hand and
    names none, which must not read as verified."""
    manifest = _write_manifest(tmp_path, {"a": _entry(retrieved="2026-10-04", sha256="0" * 64)})
    with pytest.raises(LexlearnError, match="no `path` is registered"):
        external.source_file("a", manifest)
    assert external.status(manifest)[0]["state"] == "file missing"


def test_a_one_byte_change_is_caught_and_undoing_it_verifies_again(tmp_path: Path) -> None:
    """Planted signal: one byte flipped, length unchanged. Control: the file verifies before
    the change and after it is undone, so the error is the change and nothing else."""
    manifest = _write_manifest(tmp_path, {"good": _in_hand(tmp_path)})
    target = external.source_file("good", manifest)

    flipped = bytearray(CONTENT)
    flipped[5] ^= 0x01
    assert len(flipped) == len(CONTENT) and bytes(flipped) != CONTENT
    target.write_bytes(bytes(flipped))
    with pytest.raises(LexlearnError, match="moved checksum") as caught:
        external.source_file("good", manifest)
    assert hashlib.sha256(bytes(flipped)).hexdigest() in str(caught.value)
    assert external.status(manifest)[0]["state"] == "checksum mismatch"

    target.write_bytes(CONTENT)
    assert external.source_file("good", manifest) == target
    assert external.status(manifest)[0]["state"] == "in hand"


def test_status_reports_each_state_in_file_order_and_never_raises(four_states: Path) -> None:
    """Oracle: hand construction of the four rows. Every value is a string."""
    base = four_states.parent
    assert external.status(four_states) == [
        {"name": "good", "tier": "1", "state": "in hand", "path": str(base / "public/list.txt")},
        {"name": "planned", "tier": "2", "state": "not obtained", "path": ""},
        {
            "name": "gone",
            "tier": "3",
            "state": "file missing",
            "path": str(base / "public/gone.txt"),
        },
        {
            "name": "changed",
            "tier": "1",
            "state": "checksum mismatch",
            "path": str(base / "public/changed.txt"),
        },
    ]
    assert {row["state"] for row in external.status(four_states)} == set(external.STATES)


def test_the_data_verb_reports_each_state_and_refuses_an_empty_manifest(
    four_states: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`lexlearn data` prints one row per source, and says so when there is none to print.

    Oracle: manifests written here, so each right answer is known. The four-state manifest
    holds a missing file and a moved checksum, and the verb must print all four rows and
    then exit 1. A manifest with one source that is not obtained prints one row and exits 0.
    A manifest with no source is a one-line refusal that names the cause. The middle case is
    the control: a verb that exited 1 on every manifest would pass the other two.
    """
    from typer.testing import CliRunner

    from lexlearn.cli import app

    def data(manifest: Path) -> tuple[int, list[str], BaseException | None]:
        monkeypatch.setattr(paths, "EXTERNAL_MANIFEST", manifest)
        result = CliRunner().invoke(app, ["data"])
        rows = [line for line in result.output.splitlines() if line.strip()]
        return result.exit_code, rows, result.exception

    code, rows, _ = data(four_states)
    assert code == 1
    assert [row.split()[0] for row in rows] == ["good", "planned", "gone", "changed"]
    assert "in hand" in rows[0] and "checksum mismatch" in rows[3]

    one = tmp_path / "one"
    one.mkdir()
    code, rows, _ = data(_write_manifest(one, {"planned": _entry()}))
    assert code == 0 and len(rows) == 1 and "not obtained" in rows[0]

    none = tmp_path / "none"
    none.mkdir()
    code, rows, error = data(_write_manifest(none, {}))
    assert code == 1 and isinstance(error, SystemExit), f"a traceback: {error!r}"
    assert len(rows) == 1 and rows[0].startswith("lexlearn: ")
    assert "registers no source" in rows[0]


# --------------------------------------------------------------------------
# The real files
# --------------------------------------------------------------------------


def _registered_as_obtained() -> list[str]:
    """Names the real manifest calls obtained. Empty when it cannot be read: the tests of
    the real manifest above then fail and say why."""
    try:
        return [name for name, source in external.load_manifest().items() if source.retrieved]
    except LexlearnError:
        return []


@pytest.mark.data
@pytest.mark.parametrize("name", _registered_as_obtained())
def test_a_source_in_hand_verifies(name: str) -> None:
    """Oracle: the sha256 the manifest recorded when the file was fetched.

    Fails when the file on disk is not the one registered. Skips when the file is not on
    this machine. The file is hashed, never parsed.
    """
    source = external.load_manifest()[name]
    if source.path is None or not source.path.is_file():
        pytest.skip(f"{name}: {source.path} is not on this machine")
    assert external.source_file(name) == source.path
