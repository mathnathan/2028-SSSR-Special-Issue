"""The CLI: its verb list, its refusals, and one walk through every verb on tiny learners.

The verbs are wiring only, so there is little to test in them one by one. What can go wrong
is the wiring itself: a verb reading a table another verb did not write, a column renamed on
one side, a frame that fails its own schema. The walk at the end runs the real verbs in
pipeline order on real, tiny training runs and then checks what landed on disk.

The refusals are tested without training. A verb must not run on a tree git calls dirty, and
`acquire` and `pilot` must not read runs trained under another config than the one on the
command line. For the second, the tests write run directories by hand: every core word gets
one clean flip on a known grid, and `run.json` carries the fingerprint of the config the
"runs" were made for.

`train` queues stacks, and its own tests ask what it queues: which stacks a shard, a named
run and `--force` select, that each trains once and whole, that the device is tried before
any folder is touched, and what the verb exits with. They train a design of six small
stacks for four updates each, with a stand-in for the scoring pass, and read what happened
off a watch on the real path (`_watch`).
"""

from __future__ import annotations

import copy
import itertools
import json
import re
import subprocess
import types
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The verbs, in pipeline order, then the four that serve the article.
#: `docs/architecture.md` section 2 lists the same thirteen.
VERBS = (
    "data",
    "words",
    "design",
    "train",
    "acquire",
    "pilot",
    "decompose",
    "structure",
    "name",
    "summarise",
    "recover",
    "figures",
    "supplement",
)

#: Three learners, four seeds: the smallest array on which every stage has something to do.
#: Two learners would leave the interaction with a single dimension and nothing to rank, and
#: four seeds make two stacks of two, the fewest with which the pilot's stack check can see
#: anything: with one seed to a stack every split is the stack split.
LEARNERS = [
    {"name": "tiny_a", "d_model": 32, "nhead": 2, "encoder_layers": 1, "decoder_layers": 1},
    {"name": "tiny_b", "d_model": 32, "nhead": 2, "encoder_layers": 1, "decoder_layers": 2},
    {"name": "tiny_c", "d_model": 32, "nhead": 2, "encoder_layers": 2, "decoder_layers": 1},
]

WORDS = (
    "cat dog sun cup map bed fish leg ship tree moon milk hand bird frog pig hat pen box bus "
    "red big run sit top net lip bag jam web man ten hot wet fun car day sea toy key"
).split()


def test_help_lists_every_verb_and_loads_nothing_heavy(python_executable: str) -> None:
    """`--help` names the thirteen verbs and imports neither torch nor pandas.

    Oracle: the literal verb list above. Run in a subprocess, since this session has already
    imported both.
    """
    import subprocess

    code = (
        "import sys\n"
        "from typer.testing import CliRunner\n"
        "from lexlearn.cli import app\n"
        "out = CliRunner().invoke(app, ['--help'])\n"
        "print(out.exit_code); print(out.output)\n"
        "print('HEAVY', sorted({m.split('.')[0] for m in sys.modules} & {'torch', 'pandas'}))\n"
    )
    done = subprocess.run(
        [python_executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert done.stdout.splitlines()[0] == "0"
    for verb in VERBS:
        assert f" {verb} " in done.stdout, f"--help does not list {verb!r}"
    assert "HEAVY []" in done.stdout


def test_the_verb_list_matches_the_architecture_doc() -> None:
    """Oracle: the verb table in `docs/architecture.md`, read as text."""
    from lexlearn.cli import app

    registered = [command.name for command in app.registered_commands]
    assert registered == list(VERBS)
    text = (REPO_ROOT / "docs" / "architecture.md").read_text(encoding="utf-8")
    for verb in VERBS:
        assert f"| `{verb}` |" in text, f"docs/architecture.md has no row for the {verb!r} verb"


@pytest.fixture
def workspace(tmp_path, runs_dir, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every derived table redirected into a throwaway directory, beside throwaway runs."""
    import lexlearn.paths

    derived = tmp_path / "derived"
    derived.mkdir()
    for name in lexlearn.paths.TABLE_PATHS:
        monkeypatch.setitem(lexlearn.paths.TABLE_PATHS, name, derived / f"{name}.parquet")
    return derived


def _invoke(*args: str):
    """Run the CLI in this process. `--allow-dirty` first: the gate has its own test below,
    and no other test may depend on the state of the developer's tree."""
    from typer.testing import CliRunner

    from lexlearn.cli import app

    return CliRunner().invoke(app, ["--allow-dirty", *args])


def _write_neighbours(words, digest: str) -> None:
    """A `neighbours` table for hand-written words: the core alone, with no trained
    neighbour anywhere. `summarise` reads the table, and no learner of these tests reads
    beyond the core."""
    import pandas as pd

    from lexlearn.provenance import write_table

    scored = words.loc[words["role"] != "background", "word"]
    frame = pd.DataFrame(
        {"background_words": pd.array([0] * len(scored), dtype="int32"), "word": scored.array}
    )
    for ring in (1, 2, 3):
        frame[f"n_trained_{ring}"] = pd.array([0] * len(scored), dtype="int32")
        frame[f"opc_trained_{ring}"] = pd.array([np.nan] * len(scored), dtype="float64")
    write_table("neighbours", frame, stage="test", config_hash=digest)


def _one_line_refusal(result) -> str:
    """The message of a refused verb, after checking it is a refusal and not a crash.

    A crash also exits 1 under the test runner, so the exit code alone cannot tell the two
    apart. A refusal ends in `SystemExit` and prints a single `lexlearn:` line.
    """
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), f"a traceback: {result.exception!r}"
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0].startswith("lexlearn: "), result.output
    return lines[0]


# --------------------------------------------------------------------------
# Expected failures are one line
# --------------------------------------------------------------------------


def test_the_default_config_does_not_depend_on_the_working_directory(
    workspace: Path, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`design` with no `--config`, run from another directory, uses `configs/base.yaml`.

    Oracle: the design that `load_config()` with no arguments gives, built here. A default
    spelled relative to the working directory would not be found from `tmp_path`.
    """
    from lexlearn import design
    from lexlearn.cli import DEFAULT_CONFIG
    from lexlearn.config import DEFAULT_CONFIG_PATH, load_config
    from lexlearn.provenance import read_table

    assert DEFAULT_CONFIG == DEFAULT_CONFIG_PATH and DEFAULT_CONFIG.is_absolute()
    monkeypatch.chdir(tmp_path)
    result = _invoke("design")
    assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
    assert read_table("design").equals(design.build_design(load_config()))


def test_a_missing_file_is_one_line_and_not_a_traceback(workspace: Path, tmp_path) -> None:
    """A table no verb has written yet, and a config path that does not exist.

    Oracle: both are planted. `acquire` runs before `design` ever has, so `design.parquet` is
    absent; then `design` is given a config file that is not there. Each message must name
    the missing file.
    """
    base = str(REPO_ROOT / "configs" / "base.yaml")
    message = _one_line_refusal(_invoke("--config", base, "acquire"))
    assert "design.parquet" in message
    absent = tmp_path / "no_such_layer.yaml"
    message = _one_line_refusal(_invoke("--config", base, "--config", str(absent), "design"))
    assert absent.name in message
    assert not (workspace / "design.parquet").exists()


# --------------------------------------------------------------------------
# The dirty-tree gate
# --------------------------------------------------------------------------


def test_a_dirty_tree_is_refused_unless_allowed(
    workspace: Path, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clean tree: the verb runs. One new file: refused. With `--allow-dirty`: runs, and the
    sidecar says `dirty: true`.

    Oracle: a throwaway git repository standing in for the checkout, so git itself decides
    what is dirty and the test only sets the state. The planted change is a file git has
    never seen, the case that a sidecar must not call clean: the commit it names does not
    hold that file. The derived tables go to `workspace`, outside the repository.
    """
    from typer.testing import CliRunner

    import lexlearn.provenance
    from lexlearn.cli import app

    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "module.py").write_text("VALUE = 1\n")

    def git(*args: str) -> None:
        identity = ["-c", "user.name=test", "-c", "user.email=test@example.invalid"]
        subprocess.run(
            ["git", "-C", str(repo), *identity, "-c", "commit.gpgsign=false", *args],
            check=True,
            capture_output=True,
        )

    git("init", "--quiet")
    git("add", ".")
    git("commit", "--quiet", "-m", "one module")
    monkeypatch.setattr(lexlearn.provenance, "REPO_ROOT", repo)

    runner = CliRunner()
    config = ["--config", str(REPO_ROOT / "configs" / "base.yaml")]
    sidecar = Path(str(workspace / "design.parquet") + ".prov.json")

    clean = runner.invoke(app, [*config, "design"])
    assert clean.exit_code == 0, f"{clean.output}\n{clean.exception!r}"
    assert json.loads(sidecar.read_text())["dirty"] is False
    sidecar.unlink()
    (workspace / "design.parquet").unlink()

    (repo / "src" / "extra.py").write_text("NEW = 1\n")
    message = _one_line_refusal(runner.invoke(app, [*config, "design"]))
    assert "--allow-dirty" in message
    assert not (workspace / "design.parquet").exists(), "a refused verb must write nothing"

    allowed = runner.invoke(app, ["--allow-dirty", *config, "design"])
    assert allowed.exit_code == 0, f"{allowed.output}\n{allowed.exception!r}"
    assert json.loads(sidecar.read_text())["dirty"] is True


# --------------------------------------------------------------------------
# acquire and pilot refuse a config the runs were not trained under
# --------------------------------------------------------------------------

#: Learners of the hand-written runs. Only the names and options matter: nothing is trained.
PAPER_LEARNERS = [
    {"name": "paper_a", "d_model": 32, "nhead": 2, "encoder_layers": 1, "decoder_layers": 1},
    {"name": "paper_b", "d_model": 32, "nhead": 2, "encoder_layers": 1, "decoder_layers": 2},
    {"name": "paper_c", "d_model": 32, "nhead": 2, "encoder_layers": 2, "decoder_layers": 1},
]
PAPER_SEEDS, PAPER_CORE, PAPER_HOLDOUT, PAPER_CHECKPOINTS = 6, 24, 6, 96


@pytest.fixture
def paper_runs(workspace: Path, tmp_path) -> dict:
    """Finished runs written by hand under `base.yaml` plus `dense.yaml`, and their tables.

    `base.yaml` here scores 8 times per doubling. `dense.yaml` raises that to 16 and changes
    nothing else that a run depends on.
    The runs are "trained" under both layers and one override,
    `--set design.seeds=6`: each core word has one clean flip on the grid of 16, at a
    checkpoint drawn from `default_rng(11)`, and `run.json` carries the config hash and the
    fingerprint of that config. The config files are written here so the tests do not move
    when a shipped overlay does.

    The config leaves `design.stacks` at its default, so the six seeds of a learner sit in
    two stacks of three, and each run's fingerprint says which.

    Returns the command-line options of that config (`options`), the same without
    `dense.yaml` (`base_only`), the two layer paths, the config itself, and for each run the
    grid position of every core word's flip.
    """
    import pandas as pd
    import yaml

    from lexlearn import acquisition, design, paths, train
    from lexlearn.config import config_hash, load_config
    from lexlearn.provenance import write_table

    configs = tmp_path / "configs"
    configs.mkdir()
    base, dense = configs / "base.yaml", configs / "dense.yaml"
    base.write_text(
        yaml.safe_dump(
            {
                "learners": PAPER_LEARNERS,
                "design": {"seeds": PAPER_SEEDS - 2},
                "checkpoints": {"first_examples": 512, "per_doubling": 8},
                "readout": {"rule": "log_odds"},
                "analysis": {"n_splits": 20, "n_bootstrap": 10},
            }
        )
    )
    dense.write_text(yaml.safe_dump({"checkpoints": {"per_doubling": 16}}))
    # A decoy that sorts before `dense.yaml`: the layer the runs were made with must be found
    # by its hash, not by being the only other file in the folder.
    (configs / "coarse.yaml").write_text(yaml.safe_dump({"checkpoints": {"per_doubling": 4}}))
    seeds = f"design.seeds={PAPER_SEEDS}"
    cfg = load_config(base, dense, overrides=[seeds])
    digest = config_hash(cfg)

    rng = np.random.default_rng(11)
    names = [f"w{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(PAPER_CORE + PAPER_HOLDOUT)]
    core, holdout = sorted(names[:PAPER_CORE]), sorted(names[PAPER_CORE:])
    words = pd.DataFrame(
        {
            "word": pd.array(core + holdout, dtype="string"),
            "role": pd.array(["core"] * PAPER_CORE + ["holdout"] * PAPER_HOLDOUT, dtype="string"),
            "family": pd.array(core + holdout, dtype="string"),
            "length": pd.array([3] * len(names), dtype="int32"),
            "n_phonemes": pd.array([3] * len(names), dtype="int32"),
            "log_freq": pd.array(rng.uniform(0.5, 3.0, len(names)), dtype="float64"),
            "opc": pd.array(rng.uniform(0.5, 2.5, len(names)), dtype="float64"),
            "n_neighbours": pd.array(rng.integers(1, 20, len(names)), dtype="int32"),
            "opc_2": pd.array([2.0] * len(names), dtype="float64"),
            "n_neighbours_2": pd.array([9] * len(names), dtype="int32"),
            "opc_3": pd.array([3.0] * len(names), dtype="float64"),
            "n_neighbours_3": pd.array([27] * len(names), dtype="int32"),
            "background_rank": pd.array([None] * len(names), dtype="Int32"),
            "books": pd.array([None] * len(names), dtype="Int32"),
            "copies": pd.array([1] * len(names), dtype="int32"),
        }
    )
    write_table("words", words, stage="test", config_hash=digest)

    flips: dict[str, np.ndarray] = {}
    grids: dict[str, np.ndarray] = {}
    batch = cfg.schedule.batch_size
    for spec in design.run_specs(cfg):
        steps = itertools.islice(
            acquisition.checkpoint_steps(
                cfg.checkpoints.first_examples, cfg.checkpoints.per_doubling, batch
            ),
            PAPER_CHECKPOINTS,
        )
        examples = np.asarray(list(steps), dtype=np.int64) * batch
        # Wrong before checkpoint `at`, right from it on. Never the first or the last few.
        at = rng.integers(2, PAPER_CHECKPOINTS - 12, size=PAPER_CORE)
        correct = np.arange(PAPER_CHECKPOINTS)[:, None] >= at[None, :]
        scored = np.concatenate(
            [correct, np.zeros((PAPER_CHECKPOINTS, PAPER_HOLDOUT), dtype=bool)], axis=1
        )
        trajectory = pd.DataFrame(
            {
                "run_id": pd.array([spec.run_id] * scored.size, dtype="string"),
                "checkpoint": np.repeat(examples, len(names)),
                "word": pd.array((core + holdout) * PAPER_CHECKPOINTS, dtype="string"),
                "correct": scored.reshape(-1),
            }
        )
        write_table(
            "trajectory",
            trajectory,
            stage="test",
            config_hash=digest,
            path=paths.run_trajectory(spec.run_id),
        )
        record = {
            "run_id": spec.run_id,
            "config": spec.config,
            "seed": spec.seed,
            "stack_id": design.stack_of(spec, cfg).stack_id,
            "status": "ended",
            "ended": True,
            "examples_seen": int(examples[-1]),
            "n_checkpoints": PAPER_CHECKPOINTS,
            "core_read_at": int(examples[at.max()]),
            "holdout_accuracy": 0.0,
            "n_forgotten": 0,
            "wall_seconds": 1.0,
            "config_hash": digest,
            "fingerprint": train.expected_fingerprint(spec, cfg, words),
            "learner": spec.learner.model_dump(mode="json"),
            "init_seed": spec.init_seed,
            "order_seed": spec.order_seed,
            "readout_rule": cfg.readout.rule,
            "max_examples": cfg.extension.max_examples,
            "checkpoints": [int(value) for value in examples],
        }
        paths.run_record(spec.run_id).write_text(json.dumps(record, indent=2, sort_keys=True))
        flips[spec.run_id], grids[spec.run_id] = at, np.log2(examples)

    options = ["--config", str(base), "--config", str(dense), "--set", seeds]
    made = _invoke(*options, "design")
    assert made.exit_code == 0, f"{made.output}\n{made.exception!r}"
    return {
        "options": options,
        "base_only": ["--config", str(base), "--set", seeds],
        "base": base,
        "dense": dense,
        "cfg": cfg,
        "core": core,
        "flips": flips,
        "grids": grids,
        "first_run": design.run_specs(cfg)[0].run_id,
    }


def test_acquire_and_pilot_run_under_the_config_the_runs_were_trained_with(
    workspace: Path, paper_runs: dict
) -> None:
    """The passing case: the same layers the runs were made under. Both verbs exit 0.

    Oracles. Each acquisition point is the midpoint of the two checkpoints its word flipped
    between, computed here from the planted flip positions: the area above a curve with one
    clean flip is exactly that. Each sidecar carries the hash of the config that was given.
    Without this case the two refusal tests below would pass on a check that refused
    everything.
    """
    from lexlearn.config import config_hash
    from lexlearn.provenance import read_table, sidecar_path

    for verb in ("acquire", "pilot"):
        result = _invoke(*paper_runs["options"], verb)
        assert result.exit_code == 0, f"{verb} failed:\n{result.output}\n{result.exception!r}"

    acquisition = read_table("acquisition")
    assert len(acquisition) == len(PAPER_LEARNERS) * PAPER_SEEDS * PAPER_CORE
    for run_id, block in acquisition.groupby("run_id"):
        at, x = paper_runs["flips"][run_id], paper_runs["grids"][run_id]
        midpoint = (x[at - 1] + x[at]) / 2.0
        found = block.set_index("word")["acquisition_point"].loc[paper_runs["core"]].to_numpy()
        np.testing.assert_allclose(found, midpoint, rtol=0.0, atol=1e-12)
    assert len(read_table("pilot")) > 0
    for table in ("acquisition", "runs", "pilot"):
        record = json.loads(sidecar_path(workspace / f"{table}.parquet").read_text())
        assert record["config_hash"] == config_hash(paper_runs["cfg"]), table


def test_a_diverged_run_reaches_the_runs_table_and_every_verb_that_reads_the_array_refuses_it(
    workspace: Path, paper_runs: dict
) -> None:
    """Oracle: a planted record, the table `acquire` writes from it, and the one line each
    later verb prints.

    One run's record is rewritten as the trainer writes a diverged one: `status`
    `diverged`, `ended` false, no `core_read_at`. Its fingerprint is the config's, so the
    check on the config passes it like any finished run. `acquire` must exit 0 and keep the
    run: its row of the `runs` table says `diverged`, every other row `ended`, and the
    line the verb prints and both sidecars count one run not ended and one diverged.

    `pilot`, `decompose`, `structure` and `name` read the array, and the array refuses the
    run. Each must stop in one line that names the run as diverged and says to retune the
    learning schedule and train every run again, and none may tell it to raise the cap.

    Catches: a diverged run counted with the capped ones, so that the verbs say to give it
    more training.
    """
    from lexlearn import paths
    from lexlearn.provenance import read_table, sidecar_path

    victim = paper_runs["first_run"]
    record = json.loads(paths.run_record(victim).read_text())
    record |= {"status": "diverged", "ended": False, "core_read_at": None}
    paths.run_record(victim).write_text(json.dumps(record, indent=2, sort_keys=True))

    written = _invoke(*paper_runs["options"], "acquire")
    assert written.exit_code == 0, f"{written.output}\n{written.exception!r}"
    runs = read_table("runs").set_index("run_id")
    total = len(PAPER_LEARNERS) * PAPER_SEEDS
    assert len(runs) == total
    assert runs["status"].to_dict() == {
        run_id: "diverged" if run_id == victim else "ended" for run_id in runs.index
    }
    assert not runs.loc[victim, "ended"] and runs["ended"].sum() == total - 1
    assert "'runs_not_ended': 1, 'runs_diverged': 1" in written.output
    for table in ("acquisition", "runs"):
        notes = json.loads(sidecar_path(workspace / f"{table}.parquet").read_text())["notes"]
        assert (notes["runs_not_ended"], notes["runs_diverged"]) == (1, 1), table

    for verb in ("pilot", "decompose", "structure", "name"):
        message = _one_line_refusal(_invoke(*paper_runs["options"], verb))
        assert message.startswith(f"lexlearn: 1 of {total} runs diverged: {victim}. "), verb
        assert "Retune the learning schedule (`schedule`) for every learner" in message, verb
        assert "extension.max_examples" not in message and "have not ended" not in message, verb


def test_stacks_that_cannot_be_split_stop_pilot_and_decompose_in_one_line(
    workspace: Path, paper_runs: dict
) -> None:
    """Oracle: one planted change to the table `acquire` wrote, and the one line each verb
    prints.

    The paper runs are six seeds a learner in two stacks of three, and `pilot` and
    `decompose` run on them (the test above, and the control here). Then the `runs` table
    is written again with every run of a learner in that learner's first stack, as a design
    of `stacks: 1` would have trained them. Nothing else moves: the design, the records and
    their fingerprints are the config's, so the check on the config has nothing to say.

    Both verbs must stop in one line that says the stacks cannot be set against each other,
    what the first learner holds, and which setting cures it. Neither may write its table.

    Catches: a refusal the verb does not print as one line, and a stage that goes on
    without the stack check."""
    from lexlearn.config import config_hash
    from lexlearn.provenance import read_table, write_table

    for verb in ("acquire", "decompose"):
        result = _invoke(*paper_runs["options"], verb)
        assert result.exit_code == 0, f"{verb} failed:\n{result.output}\n{result.exception!r}"
    (workspace / "variance.parquet").unlink()

    runs = read_table("runs")
    assert runs["stack_id"].nunique() == 2 * len(PAPER_LEARNERS)
    runs["stack_id"] = (runs["config"] + "-k01").astype("string")
    write_table("runs", runs, stage="test", config_hash=config_hash(paper_runs["cfg"]))

    for verb, written in (("pilot", "pilot"), ("decompose", "variance")):
        message = _one_line_refusal(_invoke(*paper_runs["options"], verb))
        assert message.startswith(
            "lexlearn: the stacks cannot be set against each other: learner 1 of 3 trained "
            f"all {PAPER_SEEDS} of its seeds in one stack. "
        ), verb
        assert "Train every learner in an even number of stacks, `design.stacks`" in message, verb
        assert not (workspace / f"{written}.parquet").exists(), "a refused verb wrote its table"


def test_summarise_and_recover_read_the_stage_tables_and_write_their_own(
    workspace: Path, paper_runs: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two verbs that serve the article, wired end to end on the hand-written runs.

    `acquire`, `decompose`, `structure` and `name` write what they and `figures` read. `recover` is held to
    one test array a plant here, through the library's own argument for that: its full
    count is some 700 analyses.

    Oracles. Each table passes its own schema and has the rows its module says it writes:
    the three shares of every look sum to 1, by the algebra of the decomposition, and
    `recovery` holds every plant on every look with `arrays` equal to the one that was
    run. Each sidecar names the tables the verb read, so a verb that read another table
    than it lists, or listed one it did not read, fails here.
    """
    import functools

    from lexlearn import recovery, schemas
    from lexlearn.config import config_hash
    from lexlearn.provenance import read_table, sidecar_path

    _write_neighbours(read_table("words"), config_hash(paper_runs["cfg"]))
    monkeypatch.setattr(recovery, "recover", functools.partial(recovery.recover, arrays=1))
    for verb in ("acquire", "decompose", "structure", "name", "summarise", "recover"):
        result = _invoke(*paper_runs["options"], verb)
        assert result.exit_code == 0, f"{verb} failed:\n{result.output}\n{result.exception!r}"

    summary = schemas.validate(read_table("summary"), "summary")
    looks = paper_runs["cfg"].analysis.scales
    assert sorted(summary["scale"].unique()) == sorted(looks)
    shares = summary[summary["statistic"].isin(["share_alpha", "share_beta", "share_h"])]
    np.testing.assert_allclose(shares.groupby("scale")["value"].sum(), 1.0, rtol=0, atol=1e-12)

    found = schemas.validate(read_table("recovery"), "recovery")
    assert sorted(found["plant"].unique()) == sorted(plant.name for plant in recovery.PLANTS)
    assert sorted(found["scale"].unique()) == sorted(looks)
    assert (found.loc[found["statistic"] == "arrays", "value"] == 1.0).all()

    # `figures` reads the same tables. These runs hold no component for every learner and
    # no second level of exposure, so it must refuse in one line, not draw an empty figure.
    pytest.importorskip("matplotlib")
    refusal = _one_line_refusal(_invoke(*paper_runs["options"], "figures"))
    assert "component" in refusal or "exposure" in refusal
    # `supplement` also reads the pilot, which has not run here.
    refusal = _one_line_refusal(_invoke(*paper_runs["options"], "supplement"))
    assert "pilot.parquet does not exist" in refusal

    read = {
        "summary": {"interaction", "variance", "loadings", "words", "neighbours"},
        "recovery": {"acquisition", "runs", "words"},
    }
    for table, tables in read.items():
        record = json.loads(sidecar_path(workspace / f"{table}.parquet").read_text())
        named = {Path(name).name for name in record["input_hashes"]}
        listed = {name for name in named if name.endswith(".parquet")}
        assert listed == {f"{name}.parquet" for name in tables}, (table, listed)


@pytest.mark.parametrize("verb", ["acquire", "pilot"])
def test_runs_trained_under_another_config_are_refused(
    workspace: Path, paper_runs: dict, verb: str
) -> None:
    """The overlay left off: runs made at 16 checkpoints per doubling, a verb told 8.

    Oracle: the planted mismatch. The runs carry the fingerprint of `base.yaml` plus
    `dense.yaml` and the verb is given `base.yaml` alone, which gives the same design and
    another grid. The message must name the first run of the design and must say that the
    runs were probably trained with `dense.yaml` on top. That layer has to be found by its
    hash, with the caller's `--set` applied: `coarse.yaml` sits beside it as a decoy, and
    without the override no stack gives the recorded hash.

    An overlay too many is the same slip the other way: `coarse.yaml` added on top of the
    right layers. The message must name the stack without it.

    A stray `--set` over the right layers is refused too. No stack of layers explains it, so
    the message must say an override is the likely difference and must not name layers.

    For `pilot` the tables it reads are in place, written under the right config, so the
    refusal is the verb's own and not a missing input.
    """
    base, dense = paper_runs["base"], paper_runs["dense"]
    if verb == "pilot":
        written = _invoke(*paper_runs["options"], "acquire")
        assert written.exit_code == 0, f"{written.output}\n{written.exception!r}"
    output = workspace / ("acquisition.parquet" if verb == "acquire" else "pilot.parquet")
    assert not output.exists()

    message = _one_line_refusal(_invoke(*paper_runs["base_only"], verb))
    assert paper_runs["first_run"] in message
    assert f"`--config {base} --config {dense}`" in message
    assert "probably" in message
    assert not output.exists(), "a refused verb must write nothing"

    coarse = str(base.with_name("coarse.yaml"))
    message = _one_line_refusal(_invoke(*paper_runs["options"], "--config", coarse, verb))
    assert f"`--config {base} --config {dense}`" in message and "probably" in message
    assert not output.exists()

    stray = _invoke(*paper_runs["options"], "--set", "readout.rule=euclidean", verb)
    message = _one_line_refusal(stray)
    assert paper_runs["first_run"] in message
    assert "--set override" in message and "probably" not in message
    assert not output.exists()


@pytest.mark.smoke
@pytest.mark.bridge
def test_train_refuses_before_any_run_when_the_list_is_too_short(
    workspace: Path, runs_dir, tmp_path
) -> None:
    """A learner the words table cannot serve stops `train` before the first run.

    Planted: two learners, the second asking for 3 background words, over a words table
    that lists none. The first learner could train. It must not: its runs come first, and a
    shard that trained them for hours before meeting the second would have wasted them. So
    the refusal is one line that names the learner and both counts, and the runs folder is
    left empty. The control is the same command with the second learner asking for none:
    it gets past the check and trains, each run stopping at its cap of 64 examples. The plan
    is cut to one update, since a cap under the plan's length does not load."""
    import pandas as pd
    import yaml

    from lexlearn.config import config_hash, load_config
    from lexlearn.provenance import write_table

    def overlay(background_words: int) -> list[str]:
        path = tmp_path / f"asks_{background_words}.yaml"
        tiny = {"d_model": 32, "nhead": 2}
        path.write_text(
            yaml.safe_dump(
                {
                    "words": {"background_source": "cyplex_7to9"},
                    "learners": [
                        {"name": "plain", **tiny, "decoder_layers": 1},
                        {
                            "name": "reader",
                            **tiny,
                            "decoder_layers": 2,
                            "background_words": background_words,
                        },
                    ],
                    "design": {"seeds": 2},
                    "schedule": {"decline_examples": 16, "plan_examples": 16},
                    "extension": {"max_examples": 64},
                }
            )
        )
        layers = [REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml", path]
        return [arg for layer in layers for arg in ("--config", str(layer))]

    holdout = sorted(WORDS[4::5])
    core = sorted(set(WORDS) - set(holdout))
    ordered = [*core, *holdout]
    words = pd.DataFrame(
        {
            "word": pd.array(ordered, dtype="string"),
            "role": pd.array(["core"] * len(core) + ["holdout"] * len(holdout), dtype="string"),
            "family": pd.array(ordered, dtype="string"),
            "length": pd.array([len(word) for word in ordered], dtype="int32"),
            "n_phonemes": pd.array([3] * len(ordered), dtype="int32"),
            "log_freq": pd.array([1.0] * len(ordered), dtype="float64"),
            "opc": pd.array([1.0] * len(ordered), dtype="float64"),
            "n_neighbours": pd.array([3] * len(ordered), dtype="int32"),
            "opc_2": pd.array([2.0] * len(ordered), dtype="float64"),
            "n_neighbours_2": pd.array([9] * len(ordered), dtype="int32"),
            "opc_3": pd.array([3.0] * len(ordered), dtype="float64"),
            "n_neighbours_3": pd.array([27] * len(ordered), dtype="int32"),
            "background_rank": pd.array([None] * len(ordered), dtype="Int32"),
            "books": pd.array([None] * len(ordered), dtype="Int32"),
            "copies": pd.array([1] * len(ordered), dtype="int32"),
        }
    )
    cfg = load_config(*overlay(3)[1::2])
    write_table("words", words, stage="test", config_hash=config_hash(cfg))

    message = _one_line_refusal(_invoke(*overlay(3), "train"))
    assert "learner 'reader' asks for 3 background words" in message
    assert "lists 0" in message
    assert not list(runs_dir.iterdir())

    control = _invoke(*overlay(0), "train")
    assert "asks for" not in control.output
    # Two learners by the overlay's two seeds. `smoke.yaml` says four, so the count shows
    # that the `design:` section of the third layer reached the verb.
    assert len(list(runs_dir.iterdir())) == 2 * 2


@pytest.mark.data
@pytest.mark.bridge
def test_the_words_verb_writes_the_words_and_what_each_training_set_holds(
    workspace: Path, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The verb on the registered files, under the smoke config with the list turned on and
    one learner that takes 600 background words.

    Oracle: the config's own sizes. Two tables are written. `words` holds the 48 core and 16
    holdout words of the smoke config and the whole list. `neighbours` holds one block of the
    64 scored words for each training set the learners ask for, 0 and 600, and its sidecar
    names the sizes. A size the list cannot serve stops the verb before either table exists.

    Oracle for the inputs: the manifest's own checksums. Each sidecar holds the three config
    layers and the five registered files the tables were built from. Then the smoke config
    as shipped, which builds no list: the sidecar holds its two layers, the d-ELP file, the
    frequency file and the spelling list, and neither the book file nor the lexicon. The
    spelling list is read for every table, to count the spellings Britain prefers.

    The verb runs three times on two settings of `words:`. The refused size and the size of
    600 are one setting under two lists of learners, so the words are built once for both
    and once more for the smoke config as shipped. Oracle: the count at the end, three calls
    served by two builds."""
    import yaml

    import lexlearn.words
    from lexlearn import external
    from lexlearn.provenance import read_table, sidecar_path

    registered = ("delp_word_level", "subtlex_us", "cyplex_7to9", "elp", "varcon")
    checksum = {}
    for name in registered:
        source = external.load_manifest()[name]
        if source.path is None or not source.path.is_file():
            pytest.skip(f"{name} is not on this machine")
        checksum[name] = source.sha256
    assert len(set(checksum.values())) == len(registered)

    def recorded(table: str) -> list[str]:
        record = json.loads(sidecar_path(workspace / f"{table}.parquet").read_text())
        return sorted(record["input_hashes"].values())

    def layers(background_words: int) -> list[str]:
        path = tmp_path / f"reader_{background_words}.yaml"
        tiny = {"d_model": 32, "nhead": 2}
        path.write_text(
            yaml.safe_dump(
                {
                    "words": {"background_source": "cyplex_7to9"},
                    "learners": [
                        {"name": "plain", **tiny},
                        {"name": "reader", **tiny, "background_words": background_words},
                    ],
                }
            )
        )
        files = [REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml", path]
        return [arg for file in files for arg in ("--config", str(file))]

    # One build for each setting of `words:`. The verb builds the words before it reads a
    # learner, so the refused size and the size of 600 share a build. Every call is handed
    # copies, never the kept frame: what one verb does to its table cannot reach the next.
    # The key is `cfg.words` alone, so the build is handed `cfg.words` alone: a `build_words`
    # that came to read the learners, or any other section, fails on the first verb.
    build = lexlearn.words.build_words
    built: dict[str, tuple] = {}
    calls: list[str] = []

    def build_once(cfg, tokenizer) -> tuple:
        key = cfg.words.model_dump_json()
        calls.append(key)
        if key not in built:
            built[key] = build(types.SimpleNamespace(words=cfg.words), tokenizer)
        frame, report = built[key]
        return frame.copy(), copy.deepcopy(report)

    monkeypatch.setattr(lexlearn.words, "build_words", build_once)

    message = _one_line_refusal(_invoke(*layers(5000), "words"))
    assert "asks for 5000 background words" in message and "lists 4174" in message
    assert not (workspace / "words.parquet").exists()
    assert not (workspace / "neighbours.parquet").exists()

    result = _invoke(*layers(600), "words")
    assert result.exit_code == 0, result.output
    words, neighbours = read_table("words"), read_table("neighbours")
    assert words["role"].value_counts().to_dict() == {"background": 4174, "core": 48, "holdout": 16}
    assert sorted(neighbours["background_words"].unique()) == [0, 600]
    assert len(neighbours) == 2 * 64
    scored = set(words.loc[words["role"] != "background", "word"])
    assert set(neighbours["word"]) == scored
    record = json.loads(sidecar_path(workspace / "neighbours.parquet").read_text())
    assert record["notes"] == {"background_words": [0, 600]} and record["stage"] == "words"
    for table in ("words", "neighbours"):
        assert len(recorded(table)) == 3 + len(registered), table
        assert set(checksum.values()) <= set(recorded(table)), table

    shipped = [REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml"]
    result = _invoke(*(arg for file in shipped for arg in ("--config", str(file))), "words")
    assert result.exit_code == 0, result.output
    assert read_table("words")["role"].value_counts().to_dict() == {"core": 48, "holdout": 16}
    read = {checksum[name] for name in ("delp_word_level", "subtlex_us", "varcon")}
    unread = {checksum[name] for name in ("cyplex_7to9", "elp")}
    for table in ("words", "neighbours"):
        assert len(recorded(table)) == 2 + len(read), table
        assert read <= set(recorded(table)) and not unread & set(recorded(table)), table

    # Every verb reaches the wrapper, and the first two share a build.
    assert (len(calls), len(built)) == (3, 2)


@pytest.mark.bridge
def test_train_refuses_a_weights_drive_that_is_not_there(
    workspace: Path, runs_dir, tmp_path, monkeypatch
) -> None:
    """A constructed failure: `LEXLEARN_WEIGHTS_DIR` names a folder that does not exist,
    which is what an unplugged drive looks like. `train` must stop with one line that names
    the variable, before any run, and must not create the folder. Left alone, the weights
    would be written under the empty mount point, on the system disk."""
    import pandas as pd
    import yaml

    import lexlearn.paths
    from lexlearn.config import config_hash, load_config
    from lexlearn.provenance import write_table

    overlay = tmp_path / "one.yaml"
    overlay.write_text(yaml.safe_dump({"design": {"seeds": 2}}))
    files = [REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml", overlay]
    options = [arg for file in files for arg in ("--config", str(file))]
    holdout = sorted(WORDS[4::5])
    core = sorted(set(WORDS) - set(holdout))
    ordered = [*core, *holdout]
    words = pd.DataFrame(
        {
            "word": pd.array(ordered, dtype="string"),
            "role": pd.array(["core"] * len(core) + ["holdout"] * len(holdout), dtype="string"),
            "family": pd.array(ordered, dtype="string"),
            "length": pd.array([len(word) for word in ordered], dtype="int32"),
            "n_phonemes": pd.array([3] * len(ordered), dtype="int32"),
            "log_freq": pd.array([1.0] * len(ordered), dtype="float64"),
            "opc": pd.array([1.0] * len(ordered), dtype="float64"),
            "n_neighbours": pd.array([3] * len(ordered), dtype="int32"),
            "opc_2": pd.array([2.0] * len(ordered), dtype="float64"),
            "n_neighbours_2": pd.array([9] * len(ordered), dtype="int32"),
            "opc_3": pd.array([3.0] * len(ordered), dtype="float64"),
            "n_neighbours_3": pd.array([27] * len(ordered), dtype="int32"),
            "background_rank": pd.array([None] * len(ordered), dtype="Int32"),
            "books": pd.array([None] * len(ordered), dtype="Int32"),
            "copies": pd.array([1] * len(ordered), dtype="int32"),
        }
    )
    write_table("words", words, stage="test", config_hash=config_hash(load_config(*files)))

    unplugged = tmp_path / "media" / "drive" / "weights"
    monkeypatch.setattr(lexlearn.paths, "WEIGHTS_DIR", unplugged)
    message = _one_line_refusal(_invoke(*options, "train"))
    assert "LEXLEARN_WEIGHTS_DIR" in message and str(unplugged) in message
    assert not unplugged.exists() and not list(runs_dir.iterdir())


def test_runs_scored_on_another_words_table_are_refused(workspace: Path, paper_runs: dict) -> None:
    """The right config over a words table the runs were not scored on.

    Oracle: one planted change. A holdout word is renamed in `words.parquet` after the runs
    were made, so the config hash in every `run.json` still matches and the fingerprint does
    not. The message must point at the words table and must not guess at config layers.
    """
    from lexlearn.config import config_hash
    from lexlearn.provenance import read_table, write_table

    words = read_table("words")
    renamed = words["word"].where(words["role"] != "holdout", words["word"] + "x")
    assert (renamed != words["word"]).sum() == PAPER_HOLDOUT
    words["word"] = renamed.astype("string")
    write_table("words", words, stage="test", config_hash=config_hash(paper_runs["cfg"]))

    message = _one_line_refusal(_invoke(*paper_runs["options"], "acquire"))
    assert paper_runs["first_run"] in message
    assert "words table" in message and "same config hash" in message
    assert "probably" not in message
    assert not (workspace / "acquisition.parquet").exists()


def test_a_design_table_from_another_config_is_refused(
    workspace: Path, paper_runs: dict, tmp_path
) -> None:
    """`design.parquet` must be the design the config gives: same runs, same options.

    Oracle: two planted differences from the design on disk. Leaving the seeds override off
    changes the row count, 18 runs against 12. A changed bottleneck keeps the count and
    changes one column, and the message must name that column.
    """
    import yaml

    layers = ["--config", str(paper_runs["base"]), "--config", str(paper_runs["dense"])]
    fewer = _one_line_refusal(_invoke(*layers, "acquire"))
    runs = len(PAPER_LEARNERS) * PAPER_SEEDS
    assert f"holds {runs} runs" in fewer
    assert f"gives {len(PAPER_LEARNERS) * (PAPER_SEEDS - 2)}" in fewer

    narrower = tmp_path / "configs" / "narrower.yaml"
    narrower.write_text(
        yaml.safe_dump({"learners": [{**entry, "d_embedding": 2} for entry in PAPER_LEARNERS]})
    )
    other = _one_line_refusal(_invoke(*paper_runs["options"], "--config", str(narrower), "pilot"))
    assert "d_embedding" in other and "design" in other
    assert not (workspace / "acquisition.parquet").exists()


def test_runs_trained_under_another_schedule_are_refused(
    workspace: Path, paper_runs: dict, tmp_path
) -> None:
    """The right learners and seeds, under a learning schedule the runs were not trained at.

    Oracle: one planted change, a layer on top that sets another peak rate. The schedule is
    no column of the design, so `design.parquet` is still the design this config gives and
    that check has nothing to say. The fingerprint in each `run.json` is what refuses the
    runs. The message must name the first run and say they were trained under other
    settings, and must find the layers without the stray one by the recorded config hash.
    The layer sits in a folder of its own, so the search finds the right stack by leaving a
    layer out and not by adding one."""
    import yaml

    base, dense = paper_runs["base"], paper_runs["dense"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    faster = elsewhere / "faster.yaml"
    faster.write_text(yaml.safe_dump({"schedule": {"peak_rate": 0.002}}))

    message = _one_line_refusal(_invoke(*paper_runs["options"], "--config", str(faster), "acquire"))
    assert "is not the design" not in message
    assert paper_runs["first_run"] in message and "trained under other settings" in message
    assert f"`--config {base} --config {dense}`" in message and "probably" in message
    assert not (workspace / "acquisition.parquet").exists()


def test_runs_trained_in_another_stack_are_refused(
    workspace: Path, paper_runs: dict, tmp_path
) -> None:
    """The right learners, seeds and schedule, under a design that puts the runs in other stacks.

    Oracle: one planted change, a layer on top that sets `design.stacks` to 3. The runs were
    made as six seeds in two stacks of three, and their fingerprints say so. Three stacks of
    two hold the same 18 runs on the same seeds, and deal each of them other dropout masks,
    so a run made in a stack of three is not the run this config asks for.

    Two refusals, in the order a user meets them. With the design table still the one the
    runs were made under, `acquire` refuses the table: it is not the design this config
    gives, and the column it names is the first that says where a run sits. The table is
    then written again under the new layers, as the message says to. Now the design check
    has nothing to say, and the fingerprint in each `run.json` is what refuses: all 18 runs,
    the first named, as trained under other settings. The layers without the stray one give
    the recorded config hash, so the message must name them as the probable ones. The layer
    sits in a folder of its own, so they are found by leaving a layer out.

    The control: the design written back under the layers the runs were made with, and
    `acquire` accepts them.

    Catches: a fingerprint that leaves the stack out. `acquire` would then read runs made in
    stacks of three as the runs of a design in stacks of two.
    """
    import yaml

    base, dense = paper_runs["base"], paper_runs["dense"]
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    in_threes = elsewhere / "three_stacks.yaml"
    in_threes.write_text(yaml.safe_dump({"design": {"stacks": 3}}))
    restacked = [*paper_runs["options"], "--config", str(in_threes)]

    message = _one_line_refusal(_invoke(*restacked, "acquire"))
    assert "is not the design this config gives" in message and "has stack " in message

    written = _invoke(*restacked, "design")
    assert written.exit_code == 0, f"{written.output}\n{written.exception!r}"
    message = _one_line_refusal(_invoke(*restacked, "acquire"))
    assert "is not the design" not in message
    runs = len(PAPER_LEARNERS) * PAPER_SEEDS
    assert f"{runs} of {runs} finished runs were trained under other settings" in message
    assert paper_runs["first_run"] in message
    assert f"`--config {base} --config {dense}`" in message and "probably" in message
    assert not (workspace / "acquisition.parquet").exists()

    back = _invoke(*paper_runs["options"], "design")
    assert back.exit_code == 0, f"{back.output}\n{back.exception!r}"
    accepted = _invoke(*paper_runs["options"], "acquire")
    assert accepted.exit_code == 0, f"{accepted.output}\n{accepted.exception!r}"


def test_design_says_how_many_stacks_the_design_holds(workspace: Path, tmp_path) -> None:
    """Oracle: arithmetic by hand on configs written here. Three learners by six seeds are
    18 runs. In two stacks a learner that is 6 stacks of 3, in three stacks 9 stacks of 2,
    and in one stack 3 stacks of 6. The verb's one line must say each, since the stacks are
    what training trains and what every run's fingerprint holds."""
    import yaml

    said = {}
    for stacks in (2, 3, 1):
        layer = tmp_path / f"in_{stacks}.yaml"
        design = {"seeds": 6, "stacks": stacks}
        layer.write_text(yaml.safe_dump({"learners": PAPER_LEARNERS, "design": design}))
        result = _invoke("--config", str(layer), "design")
        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        said[stacks] = result.output
    assert "3 configurations x 6 seeds = 18 runs, in 6 stacks of 3" in said[2]
    assert "3 configurations x 6 seeds = 18 runs, in 9 stacks of 2" in said[3]
    assert "3 configurations x 6 seeds = 18 runs, in 3 stacks of 6" in said[1]


# --------------------------------------------------------------------------
# train queues stacks
# --------------------------------------------------------------------------

#: The stacks of the design the queue tests train, in design order, written out: two
#: learners, six seeds each in three stacks of two.
QUEUE_STACKS = ["tiny_a-k01", "tiny_a-k02", "tiny_a-k03", "tiny_b-k01", "tiny_b-k02", "tiny_b-k03"]

#: The two members of each of those stacks, written out: stack `k` holds seeds `2k - 1` and
#: `2k` of its learner.
QUEUE_MEMBERS = {
    "tiny_a-k01": ["tiny_a-s0001", "tiny_a-s0002"],
    "tiny_a-k02": ["tiny_a-s0003", "tiny_a-s0004"],
    "tiny_a-k03": ["tiny_a-s0005", "tiny_a-s0006"],
    "tiny_b-k01": ["tiny_b-s0001", "tiny_b-s0002"],
    "tiny_b-k02": ["tiny_b-s0003", "tiny_b-s0004"],
    "tiny_b-k03": ["tiny_b-s0005", "tiny_b-s0006"],
}


def _watch(monkeypatch: pytest.MonkeyPatch) -> types.SimpleNamespace:
    """Record, on the real path, what the `train` verb trains and what it only tries.

    `trained` fills with one entry for each call of `train.train_stack`: the stack's id and
    how many stacked models were built inside the call. That count is 1 when the stack
    trained and 0 when every member's record stood, so a stack trained twice shows as two
    entries with a 1. `tried` fills with the learner of every stacked model built outside
    such a call, which is the work of `train.preflight`. `emptied` fills with the run id of
    every member whose folder was started over: once for each time that member trained.

    `handed_back` fills with one entry for each call of `train.reclaim`, which gives a
    stack's memory back to the device: how many of the stacked models built so far were
    still alive at that moment, by weak references taken as each was built. A queue that
    lets go of every stack before it hands the memory back shows a 0 for each stack tried
    and each stack trained.

    The verb looks `train_stack` and `reclaim` up in their module at every call, and the
    trainer looks `Stacked`, `reclaim` and `_start_over` up in theirs, so the stand-ins set
    here are what they call.
    """
    import weakref

    from lexlearn import stack, train

    watch = types.SimpleNamespace(trained=[], tried=[], emptied=[], handed_back=[])
    real_train_stack, real_start_over, real_reclaim = (
        train.train_stack,
        train._start_over,
        train.reclaim,
    )
    in_flight: list[list[str]] = []  # the models built inside the call of train_stack in flight
    models: list[weakref.ref] = []

    class Watched(stack.Stacked):
        def __init__(self, learner, *arguments, **options) -> None:
            (in_flight[-1] if in_flight else watch.tried).append(learner.name)
            super().__init__(learner, *arguments, **options)
            models.append(weakref.ref(self))

    def train_stack(spec, *arguments, **options):
        in_flight.append([])
        try:
            records = real_train_stack(spec, *arguments, **options)
        finally:
            built = in_flight.pop()
        watch.trained.append((spec.stack_id, len(built)))
        return records

    def start_over(run_id):
        watch.emptied.append(run_id)
        return real_start_over(run_id)

    def reclaim(device):
        watch.handed_back.append(sum(model() is not None for model in models))
        return real_reclaim(device)

    monkeypatch.setattr(stack, "Stacked", Watched)
    monkeypatch.setattr(train, "train_stack", train_stack)
    monkeypatch.setattr(train, "_start_over", start_over)
    monkeypatch.setattr(train, "reclaim", reclaim)
    return watch


def _snapshot(folder: Path) -> dict[str, tuple[int, bytes]]:
    """Every file under `folder`, by its path inside it: when it was last written, and its
    bytes. Two of these are equal only when nothing was added, removed or written again."""
    return {
        path.relative_to(folder).as_posix(): (path.stat().st_mtime_ns, path.read_bytes())
        for path in sorted(folder.rglob("*"))
        if path.is_file()
    }


def _stopped_at_the_end(result) -> str:
    """The one `lexlearn:` line of a `train` that printed its progress and then stopped.

    `train` says where the runs go before it tries the device or trains, so its refusals at
    those points come after other lines and `_one_line_refusal` does not fit them. Checked
    here: exit 1, by `SystemExit` and not by a crash, and exactly one `lexlearn:` line, the
    last.
    """
    assert result.exit_code == 1, result.output
    assert isinstance(result.exception, SystemExit), f"a traceback: {result.exception!r}"
    lines = [line for line in result.output.splitlines() if line.strip()]
    assert [line.startswith("lexlearn: ") for line in lines] == [False] * (len(lines) - 1) + [True]
    return lines[-1]


def _stack_lines(result) -> list[str]:
    """The lines of `train` that say which stack is training, in order."""
    return [line for line in result.output.splitlines() if line.startswith("stack ")]


def _member_lines(result) -> dict[str, str]:
    """How `train` said each member stopped: the status on the line that opens with its run id."""
    said = (re.match(r"(\w+-s\d{4})  (\w+) ", line) for line in result.output.splitlines())
    return {line.group(1): line.group(2) for line in said if line}


def _forget(watch: types.SimpleNamespace) -> None:
    """Empty the lists of a watch, so that the next command's entries stand alone."""
    for seen in (watch.trained, watch.tried, watch.emptied, watch.handed_back):
        seen.clear()


@pytest.fixture
def queue(workspace: Path, runs_dir, tmp_path, monkeypatch: pytest.MonkeyPatch):
    """Six small stacks for `train` to queue, the words they train on, and a watch on the verb.

    The design is `QUEUE_STACKS`: `tiny_a` and `tiny_b`, six seeds each in three stacks of
    two. A learner has more stacks than a stack has members, so the two counts cannot pass
    for one another. The plan is one update and the cap 64 examples, the first checkpoint:
    a stack takes four updates and is scored once.

    The scoring pass is a stand-in. It reads every word right, so every member ends at that
    checkpoint and the verb exits 0. A member whose starting seed a test puts in `unread`
    reads no word, and is capped there. The updates are real, with dropout on.

    `options` are the command-line options of the config, `cfg` the config, `watch` the
    record of what the verb trained and tried (`_watch`), and `runs_dir` where the runs go.
    """
    import pandas as pd
    import torch
    import yaml

    from lexlearn import readout
    from lexlearn.config import config_hash, load_config
    from lexlearn.provenance import write_table

    overlay = tmp_path / "queue.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "learners": [{**learner, "d_embedding": 2} for learner in LEARNERS[:2]],
                "design": {"seeds": 6, "stacks": 3},
                "schedule": {"decline_examples": 16, "plan_examples": 16},
                "extension": {"max_examples": 64},
            }
        )
    )
    layers = [REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml", overlay]
    cfg = load_config(*layers)
    holdout = sorted(WORDS[4::5])
    core = sorted(set(WORDS) - set(holdout))
    ordered = [*core, *holdout]
    words = pd.DataFrame(
        {
            "word": pd.array(ordered, dtype="string"),
            "role": pd.array(["core"] * len(core) + ["holdout"] * len(holdout), dtype="string"),
            "family": pd.array(ordered, dtype="string"),
            "length": pd.array([len(word) for word in ordered], dtype="int32"),
            "n_phonemes": pd.array([3] * len(ordered), dtype="int32"),
            "log_freq": pd.array([1.0] * len(ordered), dtype="float64"),
            "opc": pd.array([1.0] * len(ordered), dtype="float64"),
            "n_neighbours": pd.array([3] * len(ordered), dtype="int32"),
            "opc_2": pd.array([2.0] * len(ordered), dtype="float64"),
            "n_neighbours_2": pd.array([9] * len(ordered), dtype="int32"),
            "opc_3": pd.array([3.0] * len(ordered), dtype="float64"),
            "n_neighbours_3": pd.array([27] * len(ordered), dtype="int32"),
            "background_rank": pd.array([None] * len(ordered), dtype="Int32"),
            "books": pd.array([None] * len(ordered), dtype="Int32"),
            "copies": pd.array([1] * len(ordered), dtype="int32"),
        }
    )
    write_table("words", words, stage="test", config_hash=config_hash(cfg))

    unread: set[int] = set()

    def reads(model, encoding, inventory, rule, batch_size):
        right = model.model_config.seed not in unread
        return torch.full((encoding.phonological.dec_input_ids.shape[0],), right, dtype=torch.bool)

    monkeypatch.setattr(readout, "score_words", reads)
    return types.SimpleNamespace(
        options=[arg for layer in layers for arg in ("--config", str(layer))],
        cfg=cfg,
        watch=_watch(monkeypatch),
        unread=unread,
        runs_dir=runs_dir,
    )


@pytest.mark.bridge
def test_two_shards_train_every_stack_once_and_split_none(queue) -> None:
    """Oracle: the six stacks dealt out by hand, a count of trainings by stack on the real
    path, and the folders on disk.

    A stack's position in the design, from 0, modulo 2: shard 0/2 is `tiny_a-k01`,
    `tiny_a-k03` and `tiny_b-k02`, and shard 1/2 the other three. The two commands are run
    one after the other. Each must train exactly its own three stacks, each once, in
    design order, and say so. After the first, the runs folder holds the two members of
    each of its three stacks and no member of any other stack: no stack is split. After
    the second it holds all twelve runs, and every record names the stack written out here
    for it.

    Each shard first tries the device on one stack of each learner it holds, which is both.
    It hands memory back to the device five times, after each of the two stacks it tried
    and each of the three it trained, and each time no stacked model is alive.

    Run a second time, shard 0/2 trains nothing: its three stacks are asked for, no model
    is built for any, no file is written, and the verb says no stack is owed training.

    Catches: `--shard` counting runs. Seeds 1, 3 and 5 of a learner sit in its three
    stacks, so shard 0/2 would train all six stacks, and two processes, one a shard, would
    train one stack at the same time into the same folders. Also a verb that does not hand
    a trained stack's memory back, and a trainer or a trial that keeps its stacked model
    in a module-level list.
    """
    shards = {
        "0/2": ["tiny_a-k01", "tiny_a-k03", "tiny_b-k02"],
        "1/2": ["tiny_a-k02", "tiny_b-k01", "tiny_b-k03"],
    }
    watch, on_disk = queue.watch, []
    for shard, mine in shards.items():
        _forget(watch)
        result = _invoke(*queue.options, "train", "--shard", shard)
        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        assert watch.trained == [(stack_id, 1) for stack_id in mine]
        assert watch.tried == ["tiny_a", "tiny_b"]
        assert watch.handed_back == [0] * (2 + 3), "a stack was alive when its memory went back"
        assert f"--shard {shard}: 3 of the 6 stacks selected, none split: {', '.join(mine)}" in (
            result.output
        )
        assert _stack_lines(result) == [
            f"stack {number} of 3: {stack_id}" for number, stack_id in enumerate(mine, start=1)
        ]
        assert watch.emptied == [run_id for stack_id in mine for run_id in QUEUE_MEMBERS[stack_id]]
        on_disk.append(sorted(path.name for path in queue.runs_dir.iterdir()))
    first = sorted(run_id for stack_id in shards["0/2"] for run_id in QUEUE_MEMBERS[stack_id])
    assert on_disk[0] == first and len(first) == 6
    assert on_disk[1] == sorted(run_id for runs in QUEUE_MEMBERS.values() for run_id in runs)
    for stack_id, runs in QUEUE_MEMBERS.items():
        for run_id in runs:
            record = json.loads((queue.runs_dir / run_id / "run.json").read_text())
            assert (record["stack_id"], record["stack_members"]) == (stack_id, runs), run_id

    before = _snapshot(queue.runs_dir)
    _forget(watch)
    again = _invoke(*queue.options, "train", "--shard", "0/2")
    assert again.exit_code == 0, f"{again.output}\n{again.exception!r}"
    assert watch.trained == [(stack_id, 0) for stack_id in shards["0/2"]] and watch.tried == []
    assert "no stack here is owed training" in again.output
    assert _snapshot(queue.runs_dir) == before


@pytest.mark.bridge
def test_a_named_run_brings_its_whole_stack_and_no_other(queue) -> None:
    """Oracle: the stacks written out by hand, a count of trainings by stack on the real
    path, and the folders on disk.

    `--run-id tiny_a-s0004` names the second member of `tiny_a-k02`. A stack cannot be
    trained in part, so the verb must train that stack whole, once, and no other: both
    members have their folder and record, seed 3 with seed 4, and nothing else exists. The
    verb must say which stack the name made and which mate came with it.

    Two names in one stack, both members of `tiny_b-k01`, are one stack trained once, with
    no mate left to mention. Two names in two stacks under `--shard 1/2` show the order of
    the two options: the names select `tiny_a-k01` and `tiny_b-k03`, and the shard then
    takes the second of those two, so position counts among the selected stacks. The
    device is tried for `tiny_b` alone: a shard tries the learners of its own stacks.

    An id the design does not hold is refused in one line, as it was, before anything
    trains.

    Catches: the stack of a named run trained once for each name; the stack cut down to
    the named runs, which the trainer refuses as no stack of the design; and the device
    tried on the stacks of every shard.
    """
    watch = queue.watch

    def trained_by(*arguments: str):
        _forget(watch)
        result = _invoke(*queue.options, "train", *arguments)
        assert result.exit_code == 0, f"{result.output}\n{result.exception!r}"
        return result

    result = trained_by("--run-id", "tiny_a-s0004")
    assert watch.trained == [("tiny_a-k02", 1)]
    assert sorted(path.name for path in queue.runs_dir.iterdir()) == QUEUE_MEMBERS["tiny_a-k02"]
    assert (
        "--run-id: a stack trains whole, so the stacks that hold the named runs train: "
        "tiny_a-k02. Their members that were not named train too: tiny_a-s0003"
    ) in result.output
    assert _stack_lines(result) == ["stack 1 of 1: tiny_a-k02"]
    record = json.loads((queue.runs_dir / "tiny_a-s0003" / "run.json").read_text())
    assert record["stack_members"] == QUEUE_MEMBERS["tiny_a-k02"]

    result = trained_by("--run-id", "tiny_b-s0002", "--run-id", "tiny_b-s0001")
    assert watch.trained == [("tiny_b-k01", 1)]
    assert "train: tiny_b-k01. Every member of them was named" in result.output

    result = trained_by("--run-id", "tiny_b-s0006", "--run-id", "tiny_a-s0001", "--shard", "1/2")
    assert watch.trained == [("tiny_b-k03", 1)] and watch.tried == ["tiny_b"]
    assert "train: tiny_a-k01, tiny_b-k03. Their members that were not named" in result.output
    assert "--shard 1/2: 1 of the 2 stacks selected, none split: tiny_b-k03" in result.output
    assert sorted(path.name for path in queue.runs_dir.iterdir()) == sorted(
        QUEUE_MEMBERS["tiny_a-k02"] + QUEUE_MEMBERS["tiny_b-k01"] + QUEUE_MEMBERS["tiny_b-k03"]
    )

    _forget(watch)
    before = _snapshot(queue.runs_dir)
    message = _one_line_refusal(_invoke(*queue.options, "train", "--run-id", "tiny_a-s0007"))
    assert "not in the design: ['tiny_a-s0007']" in message
    assert watch.trained == [] and _snapshot(queue.runs_dir) == before


@pytest.mark.bridge
def test_force_trains_every_selected_stack_once(queue) -> None:
    """Oracle: a count of trainings by stack and by member on the real path, and the times
    of the files on disk.

    Shard 0/2 of the design, three stacks, is trained to its end. The same command with
    `--force` must then train each of the three stacks again, once: one stacked model
    built for each, every one of the six members' folders started over exactly once, and
    every record written anew. The device is tried again first, since every stack will be
    built.

    The control is the same command without `--force`, run last: it builds nothing and
    writes nothing.

    Catches: `--force` handed to the trainer once for each member, which trains a stack of
    two twice and writes every member's files twice; and a device tried as if nothing were
    forced, which over finished stacks tries nothing.
    """
    watch = queue.watch
    mine = ["tiny_a-k01", "tiny_a-k03", "tiny_b-k02"]
    members = [run_id for stack_id in mine for run_id in QUEUE_MEMBERS[stack_id]]
    first = _invoke(*queue.options, "train", "--shard", "0/2")
    assert first.exit_code == 0, f"{first.output}\n{first.exception!r}"
    then = _snapshot(queue.runs_dir)

    _forget(watch)
    forced = _invoke(*queue.options, "train", "--shard", "0/2", "--force")
    assert forced.exit_code == 0, f"{forced.output}\n{forced.exception!r}"
    assert watch.trained == [(stack_id, 1) for stack_id in mine]
    assert watch.emptied == members, "a member's folder was not started over exactly once"
    assert watch.tried == ["tiny_a", "tiny_b"]
    now = _snapshot(queue.runs_dir)
    assert sorted(now) == sorted(then)
    for run_id in members:
        assert now[f"{run_id}/run.json"][0] > then[f"{run_id}/run.json"][0], run_id

    _forget(watch)
    plain = _invoke(*queue.options, "train", "--shard", "0/2")
    assert plain.exit_code == 0, f"{plain.output}\n{plain.exception!r}"
    assert watch.trained == [(stack_id, 0) for stack_id in mine]
    assert (watch.tried, watch.emptied) == ([], []) and _snapshot(queue.runs_dir) == now


@pytest.mark.bridge
def test_a_learner_the_device_cannot_hold_stops_train_before_any_folder_is_touched(
    queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: a constructed failure, and the files on disk before and after.

    The stacked model of `tiny_b` cannot be built: a stand-in raises torch's own
    out-of-memory error for that learner and builds `tiny_a` as it is. `tiny_a` comes first
    in the queue and fits. It must not train: a learner that does not fit is cured by a
    smaller stack, which voids every run trained before it, so the verb has to find that
    out before the first run of any learner. Both members of `tiny_a-k01` were interrupted
    here, each leaving a marker in its folder and no record, so their folders are the
    trainer's to empty. After the refusal both markers are where they were, with the times
    they had, and no other folder exists.

    The refusal is the verb's own, one `lexlearn:` line and exit 1, not torch's error with
    a traceback. It names the learner, how many members a stack holds, and the two
    settings that decide that, with their values.

    The control is the same command with nothing in its way: all six stacks train, and
    the markers go.

    Catches: the device tried when a learner's turn comes, after earlier stacks have
    trained; and torch's error passed on as it is.
    """
    import torch

    from lexlearn import stack

    watched = stack.Stacked

    class NoRoomForTinyB(watched):
        def __init__(self, learner, *arguments, **options) -> None:
            if learner.name == "tiny_b":
                raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB.")
            super().__init__(learner, *arguments, **options)

    markers = [queue.runs_dir / run_id / "marker" for run_id in QUEUE_MEMBERS["tiny_a-k01"]]
    for marker in markers:
        marker.parent.mkdir()
        marker.write_text("left by a member that was interrupted")
    before = _snapshot(queue.runs_dir)

    with monkeypatch.context() as patch:
        patch.setattr(stack, "Stacked", NoRoomForTinyB)
        message = _stopped_at_the_end(_invoke(*queue.options, "train"))
    assert "cpu cannot hold a stack of learner tiny_b" in message
    assert "torch ran out of memory while the stack was being built" in message
    assert "Tried to allocate 2.00 GiB" in message
    assert "A stack holds 2 members, design.seeds (6) divided by design.stacks (3)" in message
    assert "voids every run already trained" in message
    assert queue.watch.trained == [] and queue.watch.emptied == []
    assert queue.watch.tried == ["tiny_a"], "the learner that fits was not tried first"
    assert _snapshot(queue.runs_dir) == before
    assert sorted(path.name for path in queue.runs_dir.iterdir()) == QUEUE_MEMBERS["tiny_a-k01"]

    control = _invoke(*queue.options, "train")
    assert control.exit_code == 0, f"{control.output}\n{control.exception!r}"
    assert queue.watch.trained == [(stack_id, 1) for stack_id in QUEUE_STACKS]
    assert not any(marker.exists() for marker in markers)


@pytest.mark.bridge
def test_a_capped_member_is_named_and_train_exits_1_until_it_has_ended(queue) -> None:
    """Oracle: planted verdicts, the lines the verb prints, and its exit code.

    One member of the first stack, `tiny_a-s0002`, reads no word, so it reaches the cap of
    64 examples with core words unread and is recorded as capped. Its mate and the ten
    other runs read every word and end. The verb must go on and train all six stacks, say
    of each member how it stopped, and then exit 1 with one line that counts and names the
    capped run and no other: it is owed training.

    The same command again trains nothing, since under the same cap no run is owed any,
    and still exits 1 naming that run: the exit code says what the records say, not what
    this call trained.

    With the cap raised to 256 examples the member is owed training, and this time it
    reads its words. Its whole stack trains again, the mate riding along with its folder
    untouched, the device is tried for its learner alone, and the verb exits 0.

    Catches: a verb that exits 0 whatever the records say.
    """
    from lexlearn import design

    slow = next(spec for spec in design.run_specs(queue.cfg) if spec.run_id == "tiny_a-s0002")
    queue.unread.add(slow.init_seed)
    watch = queue.watch

    first = _invoke(*queue.options, "train")
    message = _stopped_at_the_end(first)
    assert "1 runs reached extension.max_examples" in message
    assert "first ['tiny_a-s0002']" in message and "Never drop them" in message
    assert watch.trained == [(stack_id, 1) for stack_id in QUEUE_STACKS]
    runs = [run_id for stack_id in QUEUE_STACKS for run_id in QUEUE_MEMBERS[stack_id]]
    stopped = {run_id: "capped" if run_id == "tiny_a-s0002" else "ended" for run_id in runs}
    assert _member_lines(first) == stopped

    _forget(watch)
    again = _invoke(*queue.options, "train")
    assert "first ['tiny_a-s0002']" in _stopped_at_the_end(again)
    assert watch.trained == [(stack_id, 0) for stack_id in QUEUE_STACKS]
    assert _member_lines(again) == stopped and watch.tried == []

    queue.unread.clear()
    _forget(watch)
    raised = _invoke(*queue.options, "--set", "extension.max_examples=256", "train")
    assert raised.exit_code == 0, f"{raised.output}\n{raised.exception!r}"
    assert watch.trained == [("tiny_a-k01", 1)] + [(stack_id, 0) for stack_id in QUEUE_STACKS[1:]]
    assert watch.tried == ["tiny_a"], "a learner with no stack owed training was tried"
    assert watch.emptied == ["tiny_a-s0002"], "the mate whose record stood was started over"
    assert _member_lines(raised) == dict.fromkeys(runs, "ended")


def _fail_training(monkeypatch: pytest.MonkeyPatch, init_seed: int, update: int) -> None:
    """Make one member's training fail, on the real path, in every stack built from here on.

    The member is the one of starting seed `init_seed`. When update `update` of its stack,
    counted from 1, has been taken, every entry of its row of one weight is set to
    not-a-number. The print-to-sound pass reads that weight for every word, so the
    member's next loss is not finite, which sets its flag in the stacked model.

    The stacked model is replaced by a subclass of whatever stands for it at the call, the
    watch's own stand-in included (`_watch`). The trainer looks it up in its module each
    time it builds one, so every stack built from here on is one of these.
    """
    import torch

    from lexlearn import stack

    class Failing(stack.Stacked):
        def __init__(self, learner, init_seeds, *arguments, **options) -> None:
            super().__init__(learner, init_seeds, *arguments, **options)
            seeds = list(init_seeds)
            self.victim = seeds.index(init_seed) if init_seed in seeds else None
            self.taken = 0

        def step(self, index, lr):
            loss = super().step(index, lr)
            self.taken += 1
            if self.victim is not None and self.taken == update:
                with torch.no_grad():
                    self.params["global_embedding"][self.victim].fill_(float("nan"))
            return loss

    monkeypatch.setattr(stack, "Stacked", Failing)


@pytest.mark.bridge
def test_a_diverged_member_is_told_from_a_capped_one_and_no_cap_trains_it_again(
    queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: a planted failure, planted verdicts, the lines the verb prints, its exit
    code, and a count of trainings by stack on the real path.

    Two members of the twelve do not end, each in its own way. The training of
    `tiny_a-s0002` fails after its first update: its loss stops being a finite number, so
    it is `diverged`, though the scoring pass planted here reads every word right for it.
    `tiny_b-s0003` reads no word and reaches the cap of 64 examples: it is `capped`.

    The verb must train all six stacks, say of each member how it stopped, in columns that
    still line up under the longest of the three words, and exit 1 with one line that tells
    the two apart. The diverged run comes first, with its own cure: retune the learning
    schedule for every learner and train every run again with `--force`. The capped run
    follows with the cap's. Each is named once, under its own kind.

    The same command again trains nothing and says the same.

    With the cap raised to 256 examples the capped member is owed training, and this time
    it reads its words: its stack trains again and it ends. No cap gives the diverged
    member more training. Its stack is not built, its learner is not tried, and the verb
    still exits 1, naming it alone.

    `--force` is what trains it again. With the failure gone, as under a schedule that
    holds, its whole stack trains and both members end.

    Catches: one word for both, so that a diverged run is told to raise the cap; and a
    status column too narrow for the word.
    """
    from lexlearn import design, stack

    specs = {spec.run_id: spec for spec in design.run_specs(queue.cfg)}
    watched = stack.Stacked
    _fail_training(monkeypatch, specs["tiny_a-s0002"].init_seed, 1)
    queue.unread.add(specs["tiny_b-s0003"].init_seed)
    watch = queue.watch
    runs = [run_id for stack_id in QUEUE_STACKS for run_id in QUEUE_MEMBERS[stack_id]]
    stopped = dict.fromkeys(runs, "ended") | {"tiny_a-s0002": "diverged", "tiny_b-s0003": "capped"}

    first = _invoke(*queue.options, "train")
    message = _stopped_at_the_end(first)
    assert message.startswith("lexlearn: 1 runs diverged, first ['tiny_a-s0002']: ")
    assert "Retune the learning schedule (`schedule`) for every learner" in message
    assert "train every run again with --force" in message
    capped = "1 runs reached extension.max_examples with a core word never read right, first "
    assert message.count(capped + "['tiny_b-s0003']") == 1
    assert message.index("runs diverged") < message.index("runs reached extension.max_examples")
    assert (message.count("tiny_a-s0002"), message.count("tiny_b-s0003")) == (1, 1)
    assert watch.trained == [(stack_id, 1) for stack_id in QUEUE_STACKS]
    assert _member_lines(first) == stopped
    lines = [line for line in first.output.splitlines() if re.match(r"\w+-s\d{4}  ", line)]
    assert len(lines) == 12
    assert len({line.index(" examples") for line in lines}) == 1, "the columns do not line up"

    _forget(watch)
    again = _invoke(*queue.options, "train")
    assert _stopped_at_the_end(again) == message
    assert watch.trained == [(stack_id, 0) for stack_id in QUEUE_STACKS]
    assert _member_lines(again) == stopped and watch.tried == []

    queue.unread.clear()
    _forget(watch)
    raised = _invoke(*queue.options, "--set", "extension.max_examples=256", "train")
    message = _stopped_at_the_end(raised)
    assert message.startswith("lexlearn: 1 runs diverged, first ['tiny_a-s0002']: ")
    assert "extension.max_examples" not in message and "tiny_b" not in message
    assert watch.trained == [(stack_id, int(stack_id == "tiny_b-k02")) for stack_id in QUEUE_STACKS]
    assert watch.tried == ["tiny_b"], "the learner of the diverged member was tried"
    assert watch.emptied == ["tiny_b-s0003"]
    assert _member_lines(raised) == stopped | {"tiny_b-s0003": "ended"}

    monkeypatch.setattr(stack, "Stacked", watched)
    _forget(watch)
    forced = _invoke(*queue.options, "train", "--run-id", "tiny_a-s0002", "--force")
    assert forced.exit_code == 0, f"{forced.output}\n{forced.exception!r}"
    assert watch.trained == [("tiny_a-k01", 1)]
    assert watch.emptied == QUEUE_MEMBERS["tiny_a-k01"]
    assert _member_lines(forced) == dict.fromkeys(QUEUE_MEMBERS["tiny_a-k01"], "ended")


@pytest.mark.bridge
def test_a_stack_whose_members_are_all_finished_needs_no_room_for_weights(
    queue, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Oracle: a drive with no free byte, planted, against what the verb must still do.

    The room the saved weights need is counted for the members that have no record yet. On
    a drive with nothing free, `train --run-id tiny_b-s0003` is refused in one line for the
    two members of `tiny_b-k02`, before anything trains. With room, that stack trains. On
    the full drive again the same command must pass: both members have their record, so
    the verb counts no run, needs no room, and exits 0 having trained nothing.

    Then one member's folder is removed. Its stack must train again whole, the mate riding
    along, but only the member with no record will write weights: the full drive refuses
    the command for one run, not two.

    Catches: room counted for every member of every selected stack, which would refuse a
    finished design on a full drive; and a stack with one member owed training counted
    whole.
    """
    import shutil

    command = [*queue.options, "train", "--run-id", "tiny_b-s0003"]
    usage = shutil.disk_usage(queue.runs_dir)
    full = type(usage)(usage.total, usage.total, 0)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda path: full)
        message = _one_line_refusal(_invoke(*command))
    assert "the 2 runs still to train keep up to" in message
    assert queue.watch.trained == [] and not list(queue.runs_dir.iterdir())

    trained = _invoke(*command)
    assert trained.exit_code == 0, f"{trained.output}\n{trained.exception!r}"
    assert "for the 2 runs with no record yet" in trained.output

    _forget(queue.watch)
    with monkeypatch.context() as patch:
        patch.setattr(shutil, "disk_usage", lambda path: full)
        finished = _invoke(*command)
        assert finished.exit_code == 0, f"{finished.output}\n{finished.exception!r}"
        assert "up to 0.0 GB for the 0 runs with no record yet, 0 GB free" in finished.output
        assert queue.watch.trained == [("tiny_b-k02", 0)]

        shutil.rmtree(queue.runs_dir / "tiny_b-s0004")
        message = _one_line_refusal(_invoke(*command))
    assert "the 1 runs still to train keep up to" in message


# --------------------------------------------------------------------------
# The walk
# --------------------------------------------------------------------------


@pytest.mark.smoke
@pytest.mark.bridge
def test_every_verb_runs_in_order_on_tiny_learners(
    workspace: Path, runs_dir, tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The whole pipeline, design to the summary, through the real CLI on real tiny runs.

    The `words` verb needs the external word files, so the words table is written by hand
    here, from the first 20 of `WORDS`; every later verb is the real one. Oracles: each table
    on disk passes its schema (the reader checks it), the row counts follow from the array's
    shape (3 learners, 4 seeds, 16 core words, three looks), every interaction row and column
    sums to zero, and every sidecar names the config hash of the config that was used.

    It is also the passing case of the config check on runs the trainer itself wrote:
    `acquire` and `pilot` accept them only if the fingerprint in each `run.json` is the one
    this config gives.

    And it is `train` queueing the stacks of a whole design with their real scoring pass.
    Oracle: the design's six stacks written out, against a watch on the real path
    (`_watch`). The verb must try the device on one stack of each of the three learners,
    then train the six stacks in design order, each once, and start every one of the
    twelve runs' folders exactly once. After each stack tried and each stack trained it
    hands the memory back to the device, nine times, with no stacked model alive.

    Every verb is given `--allow-dirty`, so the walk does not depend on the state of the
    developer's tree. The gate has its own test above.

    The walk's overlay states its own plan, half the length of `smoke.yaml`'s. Its 16 short
    words are read sooner than the words the smoke plan was measured on: on the CPU at one
    thread the slowest of these twelve runs first read its last core word at 4,864
    examples, so a plan of 2 ** 13 leaves it the three quarters of a doubling that the smoke
    plan leaves its own slowest run, for half the training. A run that needs longer trains
    on to its last word, under `smoke.yaml`'s cap, and every run must have ended.

    Nothing here is a scientific check. Twelve runs of a toy learner say nothing about
    structure, and the stage outputs are read for shape only.
    """
    import pandas as pd
    import yaml

    from lexlearn import bridge, schemas
    from lexlearn.config import config_hash, load_config
    from lexlearn.provenance import read_table, sidecar_path, write_table

    overlay = tmp_path / "walk.yaml"
    overlay.write_text(
        yaml.safe_dump(
            {
                "learners": [{**learner, "d_embedding": 2} for learner in LEARNERS],
                "design": {"seeds": 4},
                "schedule": {"decline_examples": 4096, "plan_examples": 8192},
            }
        )
    )
    layers = [REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml", overlay]
    cfg = load_config(*layers)
    digest = config_hash(cfg)
    assert (cfg.schedule.plan_examples, cfg.extension.max_examples) == (2**13, 2**16)

    bridge.configure_bridge_device("cpu")
    tokenizer = bridge.make_tokenizer()
    chosen = WORDS[:20]
    holdout = sorted(chosen[4::5])
    core = sorted(set(chosen) - set(holdout))
    ordered = [*core, *holdout]
    rng = np.random.default_rng(5)
    words = pd.DataFrame(
        {
            "word": pd.array(ordered, dtype="string"),
            "role": pd.array(["core"] * len(core) + ["holdout"] * len(holdout), dtype="string"),
            "family": pd.array(ordered, dtype="string"),
            "length": pd.array([len(word) for word in ordered], dtype="int32"),
            "n_phonemes": pd.array(
                [len(bridge.pronunciation(tokenizer, word)) for word in ordered], dtype="int32"
            ),
            "log_freq": pd.array(rng.uniform(0.5, 3.0, len(ordered)), dtype="float64"),
            "opc": pd.array(rng.uniform(0.5, 2.5, len(ordered)), dtype="float64"),
            "n_neighbours": pd.array(rng.integers(1, 20, len(ordered)), dtype="int32"),
            "opc_2": pd.array([2.0] * len(ordered), dtype="float64"),
            "n_neighbours_2": pd.array([9] * len(ordered), dtype="int32"),
            "opc_3": pd.array([3.0] * len(ordered), dtype="float64"),
            "n_neighbours_3": pd.array([27] * len(ordered), dtype="int32"),
            "background_rank": pd.array([None] * len(ordered), dtype="Int32"),
            "books": pd.array([None] * len(ordered), dtype="Int32"),
            "copies": pd.array([1] * len(ordered), dtype="int32"),
        }
    )
    write_table("words", words, stage="test", config_hash=digest)
    _write_neighbours(words, digest)

    options = [arg for layer in layers for arg in ("--config", str(layer))]
    watch = _watch(monkeypatch)
    said: dict[str, str] = {}
    for verb in VERBS[2:-2]:
        result = _invoke(*options, verb)
        assert result.exit_code == 0, f"{verb} failed:\n{result.output}\n{result.exception!r}"
        said[verb] = result.output
    # `recover` makes its test arrays in stacks of two runs or more, and four seeds in two
    # stacks leave one new run a stack. It must say so in one line. Its passing case is on
    # the hand-written runs, above.
    assert "too few" in _one_line_refusal(_invoke(*options, "recover"))
    # `train` opens by saying where the runs go, so a runs folder set in `.env` and missed
    # by a bare `uv run` shows at once.
    assert str(runs_dir) in said["train"].splitlines()[0]
    six = ["tiny_a-k01", "tiny_a-k02", "tiny_b-k01", "tiny_b-k02", "tiny_c-k01", "tiny_c-k02"]
    assert watch.tried == ["tiny_a", "tiny_b", "tiny_c"]
    assert watch.trained == [(stack_id, 1) for stack_id in six]
    assert sorted(watch.emptied) == sorted(path.name for path in runs_dir.iterdir())
    assert len(watch.emptied) == len(LEARNERS) * 4
    assert watch.handed_back == [0] * (3 + 6)

    n_learners, n_seeds, n_core = len(LEARNERS), 4, len(core)
    assert len(read_table("design")) == n_learners * n_seeds
    runs = read_table("runs")
    assert len(runs) == n_learners * n_seeds and runs["ended"].all()
    assert (runs["examples_seen"] >= cfg.schedule.plan_examples).all()
    assert (runs["core_read_at"] <= runs["examples_seen"]).all()
    acquisition = read_table("acquisition")
    assert len(acquisition) == n_learners * n_seeds * n_core
    assert np.isfinite(acquisition["acquisition_point"]).all()

    interaction = read_table("interaction")
    assert len(interaction) == len(schemas.SCALES) * n_learners * n_core
    for scale, block in interaction.groupby("scale"):
        h = block.pivot(index="config", columns="word", values="h").to_numpy()
        size = np.abs(h).max()
        assert np.abs(h.sum(axis=0)).max() <= 1e-9 * max(size, 1.0), scale
        assert np.abs(h.sum(axis=1)).max() <= 1e-9 * max(size, 1.0), scale

    variance = read_table("variance")
    assert set(variance["scale"]) == set(schemas.SCALES)
    assert variance.groupby("scale")["statistic"].nunique().nunique() == 1
    spectrum = read_table("spectrum")
    assert spectrum.groupby("scale").size().tolist() == [n_learners - 1] * len(schemas.SCALES)
    assert len(read_table("denoised")) == len(interaction)
    pilot = read_table("pilot")
    assert {"all", *(learner["name"] for learner in LEARNERS)} == set(pilot["config"])

    ranks = spectrum.groupby("scale")["retained"].sum()
    loadings, naming = read_table("loadings"), read_table("naming")
    assert len(loadings) == int(ranks.sum()) * (n_learners + n_core)
    assert set(naming["scale"]) == {scale for scale, rank in ranks.items() if rank > 0}

    summary = read_table("summary")
    assert set(summary["scale"]) == set(schemas.SCALES)

    written = ("design", "runs", "acquisition", "pilot", "interaction", "variance", "naming")
    for table in (*written, "summary"):
        record = json.loads(sidecar_path(workspace / f"{table}.parquet").read_text())
        assert record["config_hash"] == digest, table
        assert record["table"] == table
