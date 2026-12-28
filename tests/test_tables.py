"""The table registry, `validate`, and the provenance reader and writer.

`SCHEMAS`, `PRIMARY_KEYS` and `paths.TABLE_PATHS` are three hand-maintained statements about
one set of tables. Nothing but this module makes them agree.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from lexlearn import paths, provenance, schemas
from lexlearn.provenance import (
    BRIDGE_SHA_RE,
    bridge_commit,
    git_dirty,
    git_sha,
    read_table,
    sha256_file,
    sidecar_path,
    write_table,
)

#: Every table the pipeline writes, spelled as a literal so that adding one to `SCHEMAS`
#: without deciding where it lives and what a row of it is fails here.
TABLES: tuple[str, ...] = (
    "words",
    "neighbours",
    "design",
    "trajectory",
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


def _frame(table: str, n: int = 3):
    """A frame that satisfies `table`'s schema, with a distinct primary key on every row."""
    import pandas as pd

    key = set(schemas.PRIMARY_KEYS[table])
    data = {}
    for spec in schemas.SCHEMAS[table]:
        if spec.dtype == "string":
            values = [f"{spec.name}{i if spec.name in key else 0}" for i in range(n)]
        elif spec.dtype == "bool":
            values = [True] * n
        elif spec.dtype.lower().startswith("int"):
            values = list(range(1, n + 1)) if spec.name in key else [1] * n
        else:
            values = [0.5] * n
        data[spec.name] = pd.array(values, dtype=spec.dtype)
    return pd.DataFrame(data)


def test_package_imports_cleanly(python_executable: str) -> None:
    """`import lexlearn` pulls in nothing heavy, so `lexlearn --help` stays fast.

    Run in a subprocess: by now other tests have imported torch, so an in-process check would
    measure the test session, not the package.
    """
    code = (
        "import sys; import lexlearn, lexlearn.paths, lexlearn.schemas;"
        "print(sorted({m.split('.')[0] for m in sys.modules}"
        " & {'torch', 'bridge', 'pandas', 'scipy', 'numpy', 'matplotlib'}))"
    )
    done = subprocess.run(
        [python_executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.strip() == "[]"


def test_the_three_registries_name_the_same_tables() -> None:
    assert set(schemas.SCHEMAS) == set(TABLES)
    assert set(schemas.PRIMARY_KEYS) == set(TABLES)
    assert set(paths.TABLE_PATHS) | set(paths.PER_RUN_TABLES) == set(TABLES)
    assert not set(paths.TABLE_PATHS) & set(paths.PER_RUN_TABLES)
    for name, path in paths.TABLE_PATHS.items():
        assert path == paths.DERIVED_DIR / f"{name}.parquet"


@pytest.mark.parametrize("table", TABLES)
def test_primary_key_names_declared_non_nullable_columns(table: str) -> None:
    """A nullable key column lets duplicate rows through, since nulls never compare equal."""
    declared = {spec.name: spec for spec in schemas.SCHEMAS[table]}
    assert len(declared) == len(schemas.SCHEMAS[table]), "a column is declared twice"
    for column in schemas.PRIMARY_KEYS[table]:
        assert column in declared, f"{table}: key column {column!r} is not declared"
        assert not declared[column].nullable, f"{table}: key column {column!r} is nullable"


@pytest.mark.parametrize("table", TABLES)
def test_join_keys_carry_one_dtype_everywhere(table: str) -> None:
    for spec in schemas.SCHEMAS[table]:
        if spec.name in schemas.JOIN_KEYS:
            assert spec.dtype == schemas.JOIN_KEYS[spec.name], f"{table}.{spec.name}"


def test_paths_refuse_what_they_cannot_place() -> None:
    with pytest.raises(KeyError, match="known tables"):
        paths.table_path("trajectory")
    for bad in ("", "a/b", ".."):
        with pytest.raises(ValueError):
            paths.run_dir(bad)
    assert paths.run_record("e2d2-s0001") == paths.RUNS_DIR / "e2d2-s0001" / "run.json"


def test_weights_sit_in_the_run_folder_unless_another_drive_is_named(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: the two layouts, written out. Unset, a run's weights are the `weights` folder
    of its own directory. With `paths.WEIGHTS_DIR` set they are `<that folder>/<run_id>`,
    and nothing about the run's record or trajectory moves. A run id that is not one is
    refused in both layouts."""
    monkeypatch.setattr(paths, "WEIGHTS_DIR", None)
    assert paths.run_weights_dir("e2d2-s0001") == paths.RUNS_DIR / "e2d2-s0001" / "weights"
    monkeypatch.setattr(paths, "WEIGHTS_DIR", tmp_path)
    assert paths.run_weights_dir("e2d2-s0001") == tmp_path / "e2d2-s0001"
    assert paths.run_record("e2d2-s0001") == paths.RUNS_DIR / "e2d2-s0001" / "run.json"
    assert paths.run_trajectory("e2d2-s0001").parent == paths.RUNS_DIR / "e2d2-s0001"
    for bad in ("", "a/b", ".."):
        with pytest.raises(ValueError):
            paths.run_weights_dir(bad)


@pytest.mark.parametrize("table", TABLES)
def test_validate_finds_each_planted_defect(table: str) -> None:
    """A conforming frame passes; a missing, extra, mistyped or null-holding column is named.

    Without the planted defects the passing case is unreadable: a `validate` that returned
    its argument unconditionally would pass it too.
    """
    import pandas as pd

    frame = _frame(table)
    assert schemas.validate(frame, table) is frame

    victim = schemas.SCHEMAS[table][-1]
    with pytest.raises(ValueError, match=f"missing column '{victim.name}'"):
        schemas.validate(frame.drop(columns=[victim.name]), table)
    with pytest.raises(ValueError, match="undeclared column 'smuggled'"):
        schemas.validate(frame.assign(smuggled=1), table)
    with pytest.raises(ValueError, match=f"{victim.name}: dtype"):
        schemas.validate(frame.astype({victim.name: "object"}), table)

    # A null needs a dtype that can hold one, or the dtype check fires first.
    strict = next(
        s for s in schemas.SCHEMAS[table] if not s.nullable and s.dtype in {"string", "float64"}
    )
    holed = frame.copy()
    holed[strict.name] = pd.array([None, *holed[strict.name][1:]], dtype=strict.dtype)
    with pytest.raises(ValueError, match=f"{strict.name}: holds nulls"):
        schemas.validate(holed, table)


@pytest.mark.parametrize("table", TABLES)
def test_an_empty_frame_is_a_valid_table(table: str) -> None:
    """A stage with nothing to report still writes a table that passes its schema."""
    frame = schemas.empty_frame(table)
    assert len(frame) == 0 and list(frame.columns) == list(schemas.column_names(table))
    assert schemas.validate(frame, table) is frame


def test_table_round_trip_with_sidecar(tmp_path) -> None:
    """Write then read gives the frame back, and the sidecar records what was asked of it."""
    import pandas as pd

    frame = _frame("acquisition")
    shuffled = frame[list(reversed(frame.columns))]
    source = tmp_path / "input.txt"
    source.write_text("input\n")
    target = write_table(
        "acquisition",
        shuffled,
        stage="acquire",
        config_hash="c" * 64,
        inputs=[source],
        notes={"runs": 3},
        path=tmp_path / "acquisition.parquet",
    )

    back = read_table("acquisition", target)
    pd.testing.assert_frame_equal(back, frame)
    assert list(back.columns) == list(schemas.column_names("acquisition"))

    record = json.loads(sidecar_path(target).read_text())
    assert sidecar_path(target).name == "acquisition.parquet.prov.json"
    assert record["stage"] == "acquire" and record["table"] == "acquisition"
    assert record["rows"] == 3 and record["notes"] == {"runs": 3}
    assert record["config_hash"] == "c" * 64
    assert list(record["input_hashes"].values()) == [sha256_file(source)]
    assert BRIDGE_SHA_RE.pattern and len(record["bridge_sha"]) == 40


def test_write_table_refuses_a_repeated_key_and_a_bad_frame(tmp_path) -> None:
    import pandas as pd

    frame = _frame("runs")
    doubled = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="primary key"):
        write_table("runs", doubled, stage="t", config_hash="c", path=tmp_path / "runs.parquet")
    with pytest.raises(ValueError, match="missing column"):
        write_table(
            "runs",
            frame.drop(columns=["ended"]),
            stage="t",
            config_hash="c",
            path=tmp_path / "runs.parquet",
        )
    assert not (tmp_path / "runs.parquet").exists(), "a refused table must leave no file"
    with pytest.raises(ValueError, match="once per run"):
        write_table("trajectory", _frame("trajectory"), stage="t", config_hash="c")
    with pytest.raises(FileNotFoundError, match="verb that writes it"):
        read_table("runs", tmp_path / "absent.parquet")


def test_bridge_commit_reads_one_sha_and_refuses_ambiguity(tmp_path) -> None:
    assert len(bridge_commit()) == 40
    sha_a, sha_b = "a" * 40, "b" * 40
    lock = tmp_path / "uv.lock"
    lock.write_text(
        f'source = {{ git = "https://github.com/emelex-ai/BRIDGE?branch=main#{sha_a}" }}\n'
    )
    assert bridge_commit(lock) == sha_a
    lock.write_text(lock.read_text() + f'x = "https://github.com/emelex-ai/BRIDGE#{sha_b}"\n')
    with pytest.raises(ValueError, match="expected one BRIDGE commit"):
        bridge_commit(lock)
    lock.write_text("nothing here\n")
    with pytest.raises(ValueError, match="expected one BRIDGE commit"):
        bridge_commit(lock)


def _scratch_git(repo: Path, *args: str) -> None:
    """Run git in a throwaway repository, with a fixed identity and no signing."""
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
    subprocess.run(
        ["git", "-C", str(repo), *identity, "-c", "commit.gpgsign=false", *args],
        check=True,
        capture_output=True,
    )


@pytest.fixture
def scratch_repo(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway git repository standing in for the checkout: one committed module.

    Its `.gitignore` ignores what the real one ignores of a verb's output. `provenance` runs
    git in `REPO_ROOT`, looked up at call time, so patching the attribute is enough.
    """
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "module.py").write_text("VALUE = 1\n")
    (repo / ".gitignore").write_text("data/derived/*\nruns/*\n__pycache__/\n")
    _scratch_git(repo, "init", "--quiet")
    _scratch_git(repo, "add", ".")
    _scratch_git(repo, "commit", "--quiet", "-m", "one module")
    monkeypatch.setattr(provenance, "REPO_ROOT", repo)
    return repo


def test_git_dirty_counts_a_file_git_has_never_seen_and_not_an_ignored_one(
    scratch_repo: Path,
) -> None:
    """A new source file makes the tree dirty. The tables and runs a verb writes do not.

    Oracle: a throwaway repository whose state the test sets one step at a time, so the
    right answer at each step is known. A sidecar that says `dirty: false` names a commit,
    and that commit must hold the code that ran: a module git has never seen is not in it.
    The first and last steps are the controls: a `git_dirty` that always said True, or
    always False, fails one of them.
    """
    assert len(git_sha()) == 40, "the fixture is not a git checkout"
    assert git_dirty() is False, "a tree straight after its commit is clean"

    (scratch_repo / "data" / "derived").mkdir(parents=True)
    (scratch_repo / "data" / "derived" / "words.parquet").write_bytes(b"a table")
    (scratch_repo / "runs" / "e2d2-s0001").mkdir(parents=True)
    (scratch_repo / "runs" / "e2d2-s0001" / "run.json").write_text("{}\n")
    assert git_dirty() is False, "ignored outputs must leave a clean tree clean"

    extra = scratch_repo / "src" / "extra.py"
    extra.write_text("NEW = 1\n")
    assert git_dirty() is True, "a module git has never seen is not in the commit"

    # A user-level git setting can hide untracked files from `git status`. It must not hide
    # them from the sidecar.
    _scratch_git(scratch_repo, "config", "status.showUntrackedFiles", "no")
    assert git_dirty() is True, "status.showUntrackedFiles=no hid an untracked module"

    extra.unlink()
    assert git_dirty() is False
    (scratch_repo / "src" / "module.py").write_text("VALUE = 2\n")
    assert git_dirty() is True, "an edit to a tracked file is the plain case"


def test_sha256_file_matches_hashlib(tmp_path) -> None:
    import hashlib

    payload = b"lexlearn" * 300_000
    path = Path(tmp_path / "blob.bin")
    path.write_bytes(payload)
    assert sha256_file(path, chunk_size=4096) == hashlib.sha256(payload).hexdigest()
