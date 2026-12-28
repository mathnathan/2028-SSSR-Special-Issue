"""Typer CLI: ``data, words, design, train, acquire, pilot, decompose, structure, name,
summarise, recover, figures, supplement``.

One verb per step of the outline, in that order, then four that serve the article:
``summarise`` reads the stage tables, ``recover`` runs Stages 5a and 5b on arrays with a
known answer, ``figures`` draws the article's figures from the tables, and ``supplement``
writes the supplement's printed tables, its figure and its data files.
``docs/architecture.md`` has the table this file must match.

Global options precede the verb
(``uv run --no-sync lexlearn --config configs/base.yaml design``).
Every body is **wiring only**: load config, read tables, call into ``lexlearn.*``, write tables
with their ``.prov.json`` sidecars. No science in this file. The science lives in the library so
it is testable without a process boundary, and so that no number reaching the manuscript is
produced anywhere a sidecar is not also written.

Two refusals live here because only a verb can make them. Every verb but ``data`` refuses
a tree git calls dirty unless ``--allow-dirty`` is given (:func:`_setup`). And ``acquire`` and
``pilot`` do not read runs that were trained under another config than the one on the command
line (:func:`_check_runs`): the config is where the checkpoint grid comes from, so a wrong one
gives wrong resolution numbers and no error.

Heavy imports (torch, pandas, BRIDGE) happen inside the verbs, so ``--help`` stays fast.

No ``from __future__ import annotations`` in this module: Typer resolves parameter annotations
at runtime to build the click parameters.
"""

import dataclasses
import functools
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any

import typer

from lexlearn import LexlearnError
from lexlearn.paths import CONFIGS_DIR

#: Applied when the caller passes no ``--config``. Absolute, so a verb run from another
#: directory finds it. Taken from `lexlearn.paths`, which is stdlib only: importing
#: `lexlearn.config` here would load pydantic and yaml for ``--help``.
DEFAULT_CONFIG = CONFIGS_DIR / "base.yaml"


@dataclasses.dataclass(frozen=True, slots=True)
class CommonOptions:
    """Global options parsed by the root callback and stashed on ``ctx.obj``.

    Overlays apply in order, later wins, and **lists are replaced, not concatenated**.
    """

    config: tuple[Path, ...]
    overrides: tuple[str, ...]
    allow_dirty: bool


app = typer.Typer(
    name="lexlearn",
    help="Make the learner-by-word interaction observable, then test its structure.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_show_locals=False,
)


@app.callback()
def main_callback(
    ctx: typer.Context,
    config: Annotated[
        list[Path] | None,
        typer.Option("--config", "-c", help="Config layer. Repeatable; later layers win."),
    ] = None,
    overrides: Annotated[
        list[str] | None,
        typer.Option("--set", help="Dotted override, e.g. --set design.seeds=30. Repeatable."),
    ] = None,
    allow_dirty: Annotated[
        bool,
        typer.Option(
            "--allow-dirty", help="Run on a tree with uncommitted changes or untracked files."
        ),
    ] = False,
) -> None:
    """Pack the global flags onto ``ctx.obj``. No config file is read here, so ``--help``
    works when the config tree is absent or malformed."""
    ctx.obj = CommonOptions(
        config=tuple(config) if config else (DEFAULT_CONFIG,),
        overrides=tuple(overrides or ()),
        allow_dirty=allow_dirty,
    )


def _verb(function: Callable[..., None]) -> Callable[..., None]:
    """Print an expected failure as one line and exit 1, without a traceback.

    Two kinds are expected. A `LexlearnError` is the library saying what is wrong. A
    `FileNotFoundError` is a config path that does not exist or a table no verb has written
    yet (`provenance.read_table` names the table).
    """

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> None:
        try:
            function(*args, **kwargs)
        except (LexlearnError, FileNotFoundError) as error:
            typer.secho(f"lexlearn: {error}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from error

    return wrapper


def _setup(ctx: typer.Context) -> tuple[Any, str, list[Path]]:
    """Load the config and refuse a dirty tree. Returns `(cfg, config_hash, config_paths)`.

    A table whose sidecar cannot name a clean commit cannot be traced back to the code that
    made it. Dirty means git sees a changed file or a file it has never been given
    (`provenance.git_dirty`). `--allow-dirty` lets development proceed; the sidecar then
    records `dirty: true`.
    """
    from lexlearn.config import config_hash, load_config
    from lexlearn.provenance import git_dirty

    options: CommonOptions = ctx.obj
    if git_dirty() and not options.allow_dirty:
        raise LexlearnError(
            "the working tree has uncommitted changes or files git has never seen. Commit "
            "them, or pass --allow-dirty before the verb (the sidecar will then say so)"
        )
    cfg = load_config(*options.config, overrides=options.overrides)
    return cfg, config_hash(cfg), list(options.config)


def _arrays(cfg: Any) -> tuple[dict[str, Any], list[Path]]:
    """The acquisition array on every configured look, and the files it was read from."""
    from lexlearn import variance
    from lexlearn.paths import table_path
    from lexlearn.provenance import read_table

    acquisition = read_table("acquisition")
    runs = read_table("runs")
    arrays = {scale: variance.load_array(acquisition, runs, scale) for scale in cfg.analysis.scales}
    return arrays, [table_path("acquisition"), table_path("runs")]


def _probable_layers(recorded: str, options: CommonOptions) -> str:
    """Which config layers give the config hash a run recorded, as a clause for an error.

    Tries the two slips that happen with layers: an overlay left off (the caller's layers
    plus one `.yaml` from beside them) and an overlay too many (the caller's layers less
    one). The caller's `--set` overrides are applied to each. A stack that does not load is
    passed over. The answer is a guess from the hash and is worded as one.
    """
    import yaml

    from lexlearn.config import config_hash, load_config

    given = list(options.config)
    beside = sorted({path for layer in given for path in layer.parent.glob("*.yaml")} - set(given))
    stacks = [[*given, extra] for extra in beside]
    stacks += [given[:at] + given[at + 1 :] for at in range(len(given)) if len(given) > 1]
    for stack in stacks:
        try:
            found = config_hash(load_config(*stack, overrides=options.overrides))
        except (OSError, KeyError, ValueError, yaml.YAMLError):
            continue
        if found == recorded:
            layers = " ".join(f"--config {path}" for path in stack)
            return (
                f"Its run.json records the config hash that `{layers}` gives, so the runs "
                "were probably trained with those layers"
            )
    return (
        "Its run.json records a config hash that these layers do not give, with one overlay "
        "from beside them added or with one left out. A --set override or an edited file "
        "is the likely difference"
    )


def _check_runs(cfg: Any, options: CommonOptions, design_table: Any, words_table: Any) -> None:
    """Refuse to read runs that were not trained under this config.

    `train` lists its stacks from the config. `acquire` and `pilot` read `design.parquet` and
    the run directories, and take the checkpoint grid from the config. Nothing else ties the
    two together. Without a check, a verb given `configs/base.yaml` alone over the first
    pilot's runs, scored at 16 a doubling, exits 0, reports a thinning ratio of 8.0 where
    the true one is 1.0, and stamps a config hash in its sidecar that no run was trained
    under. Two checks close that:

    * `design.parquet` must equal `design.build_design(cfg)`, row for row.
    * every finished run's `fingerprint` in `run.json` must equal
      `train.expected_fingerprint` for this config and this words table.

    A run with no `run.json` is passed over here: `acquisition.collect` reports those, all
    at once. A run with one is finished here however it stopped, ended, capped or
    diverged: its fingerprint is checked like any other, and its status is the business of
    `variance.load_array`. Changing an analysis setting, a label or the device changes no
    fingerprint, so those stay free to vary between verbs.
    """
    import json

    from lexlearn import design as design_module
    from lexlearn import paths
    from lexlearn import train as train_module
    from lexlearn.config import config_hash

    expected = design_module.build_design(cfg)
    if not design_table.equals(expected):
        if len(design_table) != len(expected):
            how = f"it holds {len(design_table)} runs and this config gives {len(expected)}"
        else:
            column = next(c for c in expected.columns if not design_table[c].equals(expected[c]))
            row = int((design_table[column].to_numpy() != expected[column].to_numpy()).argmax())
            how = (
                f"row {row + 1} has {column} {design_table[column][row]!r} there and "
                f"{expected[column][row]!r} under this config"
            )
        raise LexlearnError(
            f"{paths.table_path('design')} is not the design this config gives: {how}. "
            "Pass the config layers the design was written with, or write it again with "
            "`lexlearn design` under these"
        )

    mismatched: list[tuple[str, str, str, str]] = []
    finished = 0
    for spec in design_module.run_specs(cfg):
        record = paths.run_record(spec.run_id)
        if not record.is_file():
            continue
        finished += 1
        body = json.loads(record.read_text(encoding="utf-8"))
        now = train_module.expected_fingerprint(spec, cfg, words_table)
        if body.get("fingerprint") != now:
            then = str(body.get("fingerprint"))
            mismatched.append((spec.run_id, then, now, str(body.get("config_hash"))))
    if mismatched:
        run_id, then, now, recorded = mismatched[0]
        if recorded == config_hash(cfg):
            why = (
                "Its run.json records this same config hash, so the words table, the BRIDGE "
                "commit or the trainer is what changed since it was trained"
            )
        else:
            why = _probable_layers(recorded, options)
        raise LexlearnError(
            f"{len(mismatched)} of {finished} finished runs were trained under other settings "
            f"than this config and words table ask for. The first is {run_id} "
            f"(fingerprint {then[:12]} in run.json, {now[:12]} now). {why}. Pass the config "
            "the runs were trained with, or train them again under this one with "
            f"`lexlearn train --force`. Runs are read from {paths.RUNS_DIR}"
        )


# --------------------------------------------------------------------------
# Data and Stage 1
# --------------------------------------------------------------------------


@app.command(name="data")
@_verb
def data() -> None:
    """Check every external dataset against data/external/MANIFEST.toml.

    Prints one line per source: in hand, not obtained, file missing, or checksum mismatch.
    Exits 1 on a missing file or a moved checksum, and when the manifest registers no source
    at all. Reads no config and writes nothing.
    """
    from lexlearn import external, paths

    rows = external.status()
    if not rows:
        raise LexlearnError(
            f"{paths.EXTERNAL_MANIFEST} registers no source, so there is nothing to check. "
            "Each dataset is a [sources.<name>] table in that file"
        )
    width = max(len(row["name"]) for row in rows)
    for row in rows:
        typer.echo(f"{row['name']:<{width}}  tier {row['tier']}  {row['state']:<17}  {row['path']}")
    if any(row["state"] in {"file missing", "checksum mismatch"} for row in rows):
        raise typer.Exit(code=1)


@app.command(name="words")
@_verb
def words(ctx: typer.Context) -> None:
    """Stage 1. Build the word sets and their features into words.parquet.

    Core words are the columns of A, holdout words are scored and never trained, and
    background words are one ranked list of extra training words. Needs the core, frequency
    and spelling sources in hand, and the book and morphology sources too when the config
    names a background source.

    Also writes neighbours.parquet: around each scored word, the neighbours each training
    set holds. One training set per `background_words` the config's learners ask for, so
    run this again after adding a learner with a new size.
    """
    from lexlearn import bridge, external
    from lexlearn import train as train_module
    from lexlearn import words as words_module
    from lexlearn.provenance import write_table

    cfg, digest, config_paths = _setup(ctx)
    bridge.configure_bridge_device("cpu")
    tokenizer = bridge.make_tokenizer()
    frame, report = words_module.build_words(cfg, tokenizer)
    # Both tables are built before either is written: a size the list cannot serve stops here.
    sizes = sorted({0, *(learner.background_words for learner in cfg.learners)})
    training = {size: train_module.training_list(frame, size) for size in sizes}
    neighbours = words_module.trained_neighbours(frame, tokenizer, training)
    sources = [cfg.words.core_source, cfg.words.frequency_source, cfg.words.spelling_source]
    if cfg.words.background_source is not None:
        sources += [cfg.words.background_source, cfg.words.morphology_source]
    inputs = [*config_paths, *(external.source_file(name) for name in sources)]
    path = write_table(
        "words", frame, stage="words", config_hash=digest, inputs=inputs, notes=report
    )
    typer.echo(f"wrote {path}: {report['roles']}")
    path = write_table(
        "neighbours",
        neighbours,
        stage="words",
        config_hash=digest,
        inputs=inputs,
        notes={"background_words": sizes},
    )
    typer.echo(f"wrote {path}: training sets with {sizes} background words")


@app.command(name="design")
@_verb
def design(ctx: typer.Context) -> None:
    """Stages 1 and 3. Write design.parquet: one row per run, configurations by seeds."""
    from lexlearn import design as design_module
    from lexlearn.provenance import write_table

    cfg, digest, config_paths = _setup(ctx)
    frame = design_module.build_design(cfg)
    path = write_table("design", frame, stage="design", config_hash=digest, inputs=config_paths)
    stacks = len(cfg.learners) * cfg.design.stacks
    typer.echo(
        f"wrote {path}: {len(cfg.learners)} configurations x {cfg.design.seeds} seeds "
        f"= {len(frame)} runs, in {stacks} stacks of {cfg.design.seeds // cfg.design.stacks}"
    )


# --------------------------------------------------------------------------
# Stage 2
# --------------------------------------------------------------------------


@app.command(name="train")
@_verb
def train(
    ctx: typer.Context,
    run_id: Annotated[
        list[str] | None,
        typer.Option(
            "--run-id",
            help="Train only the stacks that hold these runs, each stack whole. Repeatable. "
            "Default: every stack of the design.",
        ),
    ] = None,
    shard: Annotated[
        str | None,
        typer.Option(
            "--shard",
            help="K/N: train the stacks whose position among those selected, modulo N, is K. "
            "Shards are of stacks: no stack is split.",
        ),
    ] = None,
    force: Annotated[
        bool,
        typer.Option(
            "--force", help="Train every selected stack again, replacing every member's files."
        ),
    ] = False,
) -> None:
    """Stage 2. Train the design's stacks to the end of the plan, scoring at every checkpoint.

    A stack is the replicates of one learner that train together, as one stacked model.
    Each of them is a member: a whole run, with its own folder. The stack is the unit here.
    Stacks are trained whole, one after another in this process, in the order of the
    design. A stack cannot be trained in part. So `--run-id` selects every stack that holds
    a named run, with the mates nobody named, and `--shard K/N` deals out stacks: stack
    number i of those selected goes to shard i modulo N. No stack is in two shards, so
    several processes may train different shards at once and never meet in a folder;
    `scripts/launch/local_pool.sh` does that.

    A stack whose members all have their record is skipped, so the same command resumes
    after an interruption. A stack with a member that stopped at the cap is trained again
    when the cap has been raised. A member whose training diverged, so that its loss or a
    weight stopped being a finite number, is trained again by no cap: only by `--force`.

    Two things are settled before the first stack trains. The verb works out how much room
    the saved weights need and refuses to start when the drive they go to is missing or too
    small (`LEXLEARN_WEIGHTS_DIR`, else the runs folder). And it tries the device: one stack
    of each learner is built, takes its first updates and has one member scored. A learner
    whose stack the device cannot hold stops the verb there, before any folder is touched.
    The cure is a smaller stack, `design.seeds` over `design.stacks`, and a smaller stack
    voids every run already trained.

    Exits 1 when any member has not ended, and the last line says which of two things it
    is. A member that diverged: the learning schedule is retuned for every learner and
    every run trained again, and no seed is replaced. A member that reached the training
    cap with a core word it never read right: it needs a higher cap. Neither is removed.
    """
    import json
    import logging

    from lexlearn import bridge, paths
    from lexlearn import design as design_module
    from lexlearn import train as train_module
    from lexlearn.provenance import read_table

    cfg, _, _ = _setup(ctx)
    stacks = design_module.stack_specs(cfg)
    in_design = len(stacks)
    notes: list[str] = []
    if run_id:
        named = set(run_id)
        unknown = sorted(named - {member.run_id for spec in stacks for member in spec.members})
        if unknown:
            raise LexlearnError(f"not in the design: {unknown[:5]}")
        # A stack cannot be trained in part: a named run brings its whole stack.
        stacks = [spec for spec in stacks if named & {member.run_id for member in spec.members}]
        mates = [
            member.run_id
            for spec in stacks
            for member in spec.members
            if member.run_id not in named
        ]
        notes.append(
            "--run-id: a stack trains whole, so the stacks that hold the named runs train: "
            + ", ".join(spec.stack_id for spec in stacks)
            + (
                f". Their members that were not named train too: {', '.join(mates)}"
                if mates
                else ". Every member of them was named"
            )
        )
    selected = stacks
    if shard:
        try:
            k, n = (int(part) for part in shard.split("/"))
        except ValueError:
            raise LexlearnError(f"--shard must look like K/N, got {shard!r}") from None
        if not 0 <= k < n:
            raise LexlearnError(f"--shard K/N needs 0 <= K < N, got {shard!r}")
        # Stacks are dealt out, never runs: two shards that shared a stack would both train
        # it, at once, into the same folders.
        stacks = [spec for position, spec in enumerate(selected) if position % n == k]
        notes.append(
            f"--shard {k}/{n}: {len(stacks)} of the {len(selected)} stacks selected, none split"
            + (f": {', '.join(spec.stack_id for spec in stacks)}" if stacks else "")
        )

    # One line per checkpoint, with the time: a shard's log then shows how far each run is.
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    logging.getLogger("lexlearn.train").setLevel(logging.INFO)

    words_table = read_table("words")
    # Every stack's word list is worked out before the first one trains, so a learner the
    # words table cannot serve stops the shard now and not hours in. The members of a stack
    # are replicates of one learner, so the first speaks for all.
    for spec in stacks:
        train_module.training_words(spec.members[0], words_table)
    device = bridge.configure_bridge_device(cfg.device)
    tokenizer = bridge.make_tokenizer()
    # Room for the weights is checked for every member of the selected stacks that has no
    # record yet, not for this shard's share: the shards write to one drive. A member whose
    # record stands is never saved again, so a stack that is finished needs no room. A
    # drive that is missing or too small stops the verb here, before the first stack, with
    # one line.
    waiting = [
        member
        for spec in selected
        for member in spec.members
        if not paths.run_record(member.run_id).is_file()
    ]
    sizes = {
        learner.name: sum(p.numel() for p in bridge.build_model(learner, tokenizer, 1).parameters())
        for learner in {spec.config: spec.learner for spec in waiting}.values()
    }
    needed, free, where = train_module.weights_room(waiting, cfg, sizes)
    typer.echo(
        f"{len(stacks)} of the design's {in_design} stacks on {device}, "
        f"{cfg.design.seeds // cfg.design.stacks} runs to a stack, each run in its own folder "
        f"under {paths.RUNS_DIR}"
    )
    for note in notes:
        typer.echo(note)
    typer.echo(
        f"weights go under {where}: up to {needed / 1e9:.1f} GB for the {len(waiting)} runs "
        f"with no record yet, {free / 1e9:.0f} GB free"
    )
    # The device is tried on one stack of each learner before any folder is touched. A
    # learner that does not fit must be found now: the cure is a smaller stack, and a
    # smaller stack voids every run trained before it.
    tried = train_module.preflight(stacks, cfg, words_table, tokenizer, force=force)
    if tried:
        typer.echo(f"tried {device} on one stack of each learner owed training: {', '.join(tried)}")
    else:
        typer.echo("no stack here is owed training, so the device was not tried")

    diverged: list[str] = []
    capped: list[str] = []
    for number, spec in enumerate(stacks, start=1):
        typer.echo(f"stack {number} of {len(stacks)}: {spec.stack_id}")
        records = train_module.train_stack(spec, cfg, words_table, tokenizer, force=force)
        # Nothing holds the stack once the call has returned. Its memory goes back to the
        # device before the next stack is built.
        train_module.reclaim(device)
        for member, path in zip(spec.members, records, strict=True):
            record = json.loads(path.read_text(encoding="utf-8"))
            # Eight wide: `diverged`, the longest word a status can be.
            typer.echo(
                f"{member.run_id}  {record['status']:<8}  {record['examples_seen']:>10} examples  "
                f"holdout {record['holdout_accuracy']:.3f}  {record['wall_seconds']:.0f} s"
            )
            if record["status"] == "diverged":
                diverged.append(member.run_id)
            elif not record["ended"]:
                capped.append(member.run_id)
    # The two are told apart because the cures are opposite: no cap helps a diverged run,
    # and a capped run needs nothing but a cap.
    stopped: list[str] = []
    if diverged:
        stopped.append(
            f"{len(diverged)} runs diverged, first {diverged[:5]}: their training loss or a "
            "weight stopped being a finite number. No cap gives them more training and no "
            "seed is replaced: the same seeds under this schedule blow up again. Retune the "
            "learning schedule (`schedule`) for every learner and train every run again "
            "with --force. Never drop them"
        )
    if capped:
        stopped.append(
            f"{len(capped)} runs reached extension.max_examples with a core word never read "
            f"right, first {capped[:5]}. Raise the cap past the examples they saw and run "
            "train again: they are then trained further, each in its whole stack. Never drop "
            "them"
        )
    if stopped:
        raise LexlearnError(". ".join(stopped))


@app.command(name="acquire")
@_verb
def acquire(ctx: typer.Context) -> None:
    """Stage 2. Reduce every run's curves to acquisition points: acquisition.parquet, runs.parquet.

    acquisition.parquet is the array A in long form. runs.parquet says, for each run, how
    it stopped (ended, capped or diverged), when its last core word was first read right,
    and how many core words it forgot along the way.

    A run that has not ended keeps its rows in both tables and is counted in the line
    this verb prints, the diverged ones apart. The verbs that read the array refuse it.

    Refuses a config the runs were not trained under: pass the same --config layers that
    `design` and `train` were given.
    """
    from lexlearn import acquisition
    from lexlearn.paths import table_path
    from lexlearn.provenance import read_table, write_table

    cfg, digest, config_paths = _setup(ctx)
    design_table = read_table("design")
    words_table = read_table("words")
    _check_runs(cfg, ctx.obj, design_table, words_table)
    frame, runs = acquisition.collect(design_table, words_table)
    inputs = [*config_paths, table_path("design"), table_path("words")]
    notes = {
        "runs": len(runs),
        "runs_not_ended": int((~runs["ended"]).sum()),
        "runs_diverged": int((runs["status"] == "diverged").sum()),
        "cells_forgotten": int(frame["forgotten"].sum()),
    }
    write_table(
        "acquisition", frame, stage="acquire", config_hash=digest, inputs=inputs, notes=notes
    )
    write_table("runs", runs, stage="acquire", config_hash=digest, inputs=inputs, notes=notes)
    typer.echo(f"wrote acquisition ({len(frame)} acquisition points) and runs: {notes}")


# --------------------------------------------------------------------------
# Stage 3
# --------------------------------------------------------------------------


@app.command(name="pilot")
@_verb
def pilot(ctx: typer.Context) -> None:
    """Stage 3. The pilot's three jobs and the seed budget: pilot.parquet.

    Estimates sigma, checks that seeds are exchangeable, checks checkpoint resolution by
    thinning the grid by two, and reports the seeds needed to detect and to name an
    interaction of each size in analysis.detectable.

    The checkpoint spacing comes from the config, so this verb refuses a config the runs
    were not trained under: pass the same --config layers that `train` was given.
    """
    from lexlearn import acquisition
    from lexlearn import pilot as pilot_module
    from lexlearn.paths import table_path
    from lexlearn.provenance import read_table, write_table

    cfg, digest, config_paths = _setup(ctx)
    design_table = read_table("design")
    words_table = read_table("words")
    _check_runs(cfg, ctx.obj, design_table, words_table)
    arrays, array_inputs = _arrays(cfg)
    thinned, _ = acquisition.collect(design_table, words_table, thin_factor=2)
    frame = pilot_module.report(arrays, thinned, read_table("acquisition"), cfg)
    inputs = [*config_paths, *array_inputs, table_path("design"), table_path("words")]
    path = write_table("pilot", frame, stage="pilot", config_hash=digest, inputs=inputs)
    pooled = frame[(frame["config"] == "all") & (frame["scale"] == "log2")]
    typer.echo(f"wrote {path}")
    typer.echo(pooled[["statistic", "value"]].to_string(index=False))


# --------------------------------------------------------------------------
# Stages 4, 5a and 5b
# --------------------------------------------------------------------------


@app.command(name="decompose")
@_verb
def decompose(ctx: typer.Context) -> None:
    """Stage 4. Earn H: interaction.parquet and variance.parquet, on every look.

    Double-centres the cell means, builds the seed-split null, and reports how much of the
    interaction is real against it.
    """
    import pandas as pd

    from lexlearn import variance
    from lexlearn.provenance import write_table

    cfg, digest, config_paths = _setup(ctx)
    arrays, array_inputs = _arrays(cfg)
    parts = [
        variance.decompose(array, cfg.analysis.n_splits, cfg.analysis.seed)
        for array in arrays.values()
    ]
    interaction = pd.concat([part[0] for part in parts], ignore_index=True)
    accounting = pd.concat([part[1] for part in parts], ignore_index=True)
    inputs = [*config_paths, *array_inputs]
    write_table("interaction", interaction, stage="decompose", config_hash=digest, inputs=inputs)
    write_table("variance", accounting, stage="decompose", config_hash=digest, inputs=inputs)
    headline = accounting[accounting["statistic"].isin(["reliability", "f_interaction"])]
    typer.echo(headline.to_string(index=False))


@app.command(name="structure")
@_verb
def structure(ctx: typer.Context) -> None:
    """Stage 5a. Test H for low-rank structure: spectrum, loadings and denoised tables.

    Keeps components in order while each clears the 95th percentile of its seed-split null.
    Every outcome is reportable, rank zero included.
    """
    from lexlearn import structure as structure_module
    from lexlearn.provenance import write_table

    cfg, digest, config_paths = _setup(ctx)
    arrays, array_inputs = _arrays(cfg)
    spectrum, loadings, denoised, report = structure_module.analyse(
        arrays, cfg.analysis.n_splits, cfg.analysis.n_bootstrap, cfg.analysis.seed
    )
    inputs = [*config_paths, *array_inputs]
    common = {"stage": "structure", "config_hash": digest, "inputs": inputs, "notes": report}
    write_table("spectrum", spectrum, **common)
    write_table("loadings", loadings, **common)
    write_table("denoised", denoised, **common)
    ranks = spectrum.groupby("scale")["retained"].sum().to_dict()
    typer.echo(f"retained components by scale: {ranks}")


@app.command(name="name")
@_verb
def name(ctx: typer.Context) -> None:
    """Stage 5b. Name the retained components: naming.parquet, empty when none was retained.

    Neighbourhood consistency against component 1 is the one pre-specified test. Every other
    word feature, every other component and every configuration option is exploratory.
    """
    from lexlearn import design as design_module
    from lexlearn import naming
    from lexlearn import words as words_module
    from lexlearn.paths import table_path
    from lexlearn.provenance import read_table, write_table

    cfg, digest, config_paths = _setup(ctx)
    arrays, array_inputs = _arrays(cfg)
    spectrum = read_table("spectrum")
    ranks = {
        scale: int(spectrum.loc[spectrum["scale"] == scale, "retained"].sum()) for scale in arrays
    }
    words_table = read_table("words")
    core = words_table[words_table["role"] == "core"].set_index("word")
    frame = naming.name(
        arrays,
        core[list(words_module.FEATURES)].astype("float64"),
        design_module.learner_features(cfg),
        ranks,
        n_splits=cfg.analysis.n_splits,
        n_bootstrap=cfg.analysis.n_bootstrap,
        seed=cfg.analysis.seed,
        word_families={str(word): str(family) for word, family in core["family"].items()},
        n_shuffles=cfg.analysis.n_shuffles,
    )
    inputs = [*config_paths, *array_inputs, table_path("spectrum"), table_path("words")]
    path = write_table(
        "naming", frame, stage="name", config_hash=digest, inputs=inputs, notes={"ranks": ranks}
    )
    if not any(ranks.values()):
        typer.echo(f"no component was retained on any scale, so there is nothing to name. {path}")
    else:
        typer.echo(f"wrote {path}: {len(frame)} rows, ranks {ranks}")


# --------------------------------------------------------------------------
# For the article: what it reads off the tables, and the method on a known answer
# --------------------------------------------------------------------------


@app.command(name="summarise")
@_verb
def summarise(ctx: typer.Context) -> None:
    """What the article reads off the stage tables: summary.parquet, on every look.

    How the cell means split into pace, difficulty and interaction; how large the
    interaction is beside one run's noise; how each word feature lines up with the leading
    components taken together; whether their learner side is the design itself; which way
    the pre-specified link points; and whether it follows the change in each word's trained
    neighbourhood. Reads the tables of `decompose`, `structure` and `words`, and trains
    nothing.
    """
    from lexlearn import design as design_module
    from lexlearn import summary
    from lexlearn.paths import table_path
    from lexlearn.provenance import read_table, write_table

    cfg, digest, config_paths = _setup(ctx)
    tables = ("interaction", "variance", "loadings", "words", "neighbours")
    frame = summary.summarise(
        *(read_table(table) for table in tables),
        design_module.learner_features(cfg),
        n_shuffles=cfg.analysis.n_shuffles,
        seed=cfg.analysis.seed,
    )
    inputs = [*config_paths, *(table_path(table) for table in tables)]
    path = write_table("summary", frame, stage="summarise", config_hash=digest, inputs=inputs)
    typer.echo(f"wrote {path}: {len(frame)} rows")


@app.command(name="recover")
@_verb
def recover(
    ctx: typer.Context,
    workers: Annotated[
        int,
        typer.Option(
            "--workers",
            min=1,
            help="Test arrays analysed at a time, each in its own process. Changes no number.",
        ),
    ] = 1,
) -> None:
    """The method on a known answer: recovery.parquet.

    Strips the signal from the trained runs, lays a known interaction over the noise that
    is left, and runs Stages 5a and 5b on the result, under this config's own settings.
    Six plants on 100 or 200 test arrays each: with the study's array that is some ten
    hours of one processor. Give each worker one maths thread (OMP_NUM_THREADS=1).
    """
    import os

    from lexlearn import design as design_module
    from lexlearn import recovery, variance
    from lexlearn import words as words_module
    from lexlearn.paths import table_path
    from lexlearn.provenance import read_table, write_table

    cfg, digest, config_paths = _setup(ctx)
    words_table = read_table("words")
    core = words_table[words_table["role"] == "core"].set_index("word")
    real = variance.load_array(read_table("acquisition"), read_table("runs"), "log2")
    setup = recovery.prepare(
        real,
        core[list(words_module.FEATURES)],
        design_module.learner_features(cfg),
        {str(word): str(family) for word, family in core["family"].items()},
        cfg.analysis.scales,
        n_splits=cfg.analysis.n_splits,
        n_bootstrap=cfg.analysis.n_bootstrap,
        n_shuffles=cfg.analysis.n_shuffles,
        seed=cfg.analysis.seed,
    )
    frame, notes = recovery.recover(setup, workers=workers, progress=typer.echo)
    notes["threads"] = os.environ.get("OMP_NUM_THREADS", "not set")
    inputs = [*config_paths, table_path("acquisition"), table_path("runs"), table_path("words")]
    path = write_table(
        "recovery", frame, stage="recover", config_hash=digest, inputs=inputs, notes=notes
    )
    typer.echo(f"wrote {path}: {len(frame)} rows")


@app.command(name="figures")
@_verb
def figures(ctx: typer.Context) -> None:
    """The article's figures, drawn from the tables: data/derived/figures/.

    Figure 1 is a diagram of the design and of one seed split. Figure 2 shows the learners'
    loadings on the leading components, and Figure 3 the pre-specified link. Each is saved
    as EPS and as PNG. Needs matplotlib, which is in the `analysis` dependency group.
    """
    from lexlearn import design as design_module
    from lexlearn import figures as figures_module
    from lexlearn.paths import FIGURES_DIR
    from lexlearn.provenance import read_table

    cfg, _, _ = _setup(ctx)
    names = ("interaction", "loadings", "naming", "words", "neighbours", "summary")
    paths = figures_module.make(
        {name: read_table(name) for name in names},
        design_module.learner_features(cfg),
        FIGURES_DIR,
    )
    for path in paths:
        typer.echo(f"wrote {path}")


@app.command(name="supplement")
@_verb
def supplement(
    ctx: typer.Context,
    reread: Annotated[
        bool,
        typer.Option(
            "--definitions/--no-definitions",
            help="Read every run again to compare definitions of the acquisition point. "
            "Without it that table is left as it is on disk.",
        ),
    ] = True,
    workers: Annotated[
        int,
        typer.Option("--workers", min=1, help="Runs read at a time. Changes no number."),
    ] = 1,
) -> None:
    """The article's supplement: data/derived/supplement/, each file beside its sidecar.

    One CSV for each printed table, holding print-ready text under the article's headings,
    the figure of all the dimensions, and the data files the article offers: the word
    list, and the word scores, learner weights and sizes of the three dimensions. Needs matplotlib, which is in the
    `analysis` dependency group.
    """
    import json
    import math

    import numpy as np

    from lexlearn import design as design_module
    from lexlearn import figures as figures_module
    from lexlearn import supplement as supplement_module
    from lexlearn import variance
    from lexlearn.paths import SUPPLEMENT_DIR, table_path
    from lexlearn.provenance import read_table, sidecar_path, write_sidecar

    cfg, digest, config_paths = _setup(ctx)
    names = (
        "acquisition",
        "interaction",
        "loadings",
        "naming",
        "pilot",
        "recovery",
        "runs",
        "spectrum",
        "summary",
        "words",
    )
    stage = {name: read_table(name) for name in names}
    notes = json.loads(sidecar_path(table_path("words")).read_text(encoding="utf-8"))["notes"]
    factors = design_module.learner_features(cfg)
    inputs = [
        *config_paths,
        *(table_path(name) for name in names),
        sidecar_path(table_path("words")),
    ]
    SUPPLEMENT_DIR.mkdir(parents=True, exist_ok=True)

    def keep(path: Path, rows: int | None = None) -> None:
        write_sidecar(
            path, stage="supplement", config_hash=digest, inputs=inputs, table=path.stem, rows=rows
        )
        typer.echo(f"wrote {path}")

    frames = supplement_module.tables(stage, notes, cfg, factors)
    if reread:
        design_table = read_table("design")
        _check_runs(cfg, ctx.obj, design_table, stage["words"])
        array = variance.load_array(stage["acquisition"], stage["runs"], "log2")
        points, learners = supplement_module.read_definitions(stage["runs"], array.words, workers)
        if learners != array.configs or not np.array_equal(points[0], array.values):
            raise LexlearnError(
                "the acquisition points read from the runs are not those of the acquisition "
                "table. Run `lexlearn acquire` again"
            )
        frames["definitions"] = supplement_module.definitions(
            points,
            math.log2(cfg.schedule.plan_examples),
            cfg.analysis.n_splits,
            cfg.analysis.seed,
        )
    frames["word_list"] = supplement_module.word_list(stage["words"])
    frames["word_scores"] = supplement_module.word_scores(
        stage["loadings"], stage["interaction"], factors
    )
    frames["learner_weights_and_sizes"] = supplement_module.learner_weights_and_sizes(
        stage["loadings"], stage["spectrum"], factors
    )
    for name, frame in frames.items():
        path = SUPPLEMENT_DIR / f"{name}.csv"
        frame.to_csv(path, index=False)
        keep(path, len(frame))
    figure = supplement_module.spectrum_figure(stage["spectrum"])
    for path in figures_module.save(figure, SUPPLEMENT_DIR, "figure_dimensions"):
        keep(path)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
