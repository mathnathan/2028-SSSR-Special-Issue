# `scripts/`

Committed, few, operational. One file: `launch/local_pool.sh`.

**The pipeline entry point is the CLI, not this directory.**

```bash
uv run --no-sync lexlearn --help
```

Every step of the outline is a CLI verb. There are no stage scripts, no figure scripts and no
table scripts. Anything that computes a scientific quantity lives in `src/lexlearn/`, where it is
tested without a process boundary. Throwaway measurement goes in `probes/`, which is gitignored.
This directory is the third thing: glue that runs one verb many times.

## `launch/local_pool.sh`

Trains every stack of the design, several processes at a time. A stack is the replicates of one
learner that train together, as one stacked model. `design.parquet` has one row per run and says
which stack each run sits in.

```bash
C="-c configs/base.yaml"
uv run --no-sync lexlearn $C words          # the word sets
uv run --no-sync lexlearn $C design         # the runs
bash scripts/launch/local_pool.sh -j 1 $C --cpus 0,6     # or: just train -j 1 $C
```

**Arguments after `--` go to `lexlearn`, before the verb.** That is how a shard gets a global
option the pool does not know: `just train -j 1 $C -- --allow-dirty`.

**Shards of stacks, never of runs.** Process `K` of `N` runs `lexlearn train --shard K/N`: the
stacks whose position in the design is `K` modulo `N`, one after another. No stack is in two
shards, so no two processes train the same stack or write the same folder. One process per shard
and not per stack: each pays once for importing torch and for trying the device.

**The device is tried first.** Before a process trains anything it builds one stack of each
learner it holds, takes a few updates and scores one member. A learner whose stack the card
cannot hold stops the process there, with one line that names the learner, `design.seeds` and
`design.stacks`. It is asked first because the cure is a smaller stack, and a smaller stack voids
every run already trained.

**Resumable.** A stack whose runs all have their `runs/<run_id>/run.json` is skipped, so Ctrl-C
and re-run the identical command line to continue. A run cut off part-way has no `run.json`. Its
whole stack then trains again from the first update, since a stack cannot be trained in part, and
the runs of it that had finished keep their files. To retrain one run, delete its directory.

**A failed shard has several possible causes, and its log says which.** The pool prints the
last line of each failed shard's log and exits 1.

- **A diverged run.** A run whose training loss or a weight stops being a finite number is
  recorded as `diverged` and makes its shard exit 1. The last line of the log names it before
  any capped run. No cap helps it and no seed is put in its place: the learning schedule is
  retuned for every learner and every run trained again. The pool cannot do that over the
  runs already there: `train` refuses a run trained under another schedule unless it is given
  `--force`, which is an option of the verb, and the pool passes its extra arguments before
  the verb. Run `lexlearn ... train --force --shard K/N` yourself, or point
  `LEXLEARN_RUNS_DIR` at an empty folder.
- **A capped run.** A run that reaches `extension.max_examples` with a core word it never
  read right makes its shard exit 1. Raise the cap past the examples the run saw and train
  again. Never drop the run: the runs with a word unread are the hard ones, and removing them
  shrinks the very noise floor the analysis depends on.
- **A device too small for a stack.** The line names the learner, how many members a stack
  holds, and `design.seeds` and `design.stacks`, which decide that. Nothing was trained.
- **A dirty tree.** `train` refuses to run when git sees an uncommitted change or a file it has
  never been given. Commit, or pass `-- --allow-dirty`.
- **A usage error.** A config path that does not exist, an unknown option, or a config other
  than the one the finished runs were trained under.
- **A crash.** The traceback is in the shard's log.

**Polite by default.** Every process runs at the lowest priority with two math threads. Pin the
pool with `--cpus` when the machine is also a desktop. Measure wall clock before raising `-j`:
the processes share one GPU, and each holds a whole stack on it.

Logs go to `runs/_logs/`, one file per shard. `LEXLEARN_RUNS_DIR` moves the runs and the logs
with them. `LEXLEARN_WEIGHTS_DIR` sends only the saved weights elsewhere, to a larger drive. `just train`
reads both from `.env`. A bare `uv run` does not, so export `LEXLEARN_RUNS_DIR` in the shell
before `acquire` and `pilot`, or they look for the runs in `<repo>/runs`.

**`uv run --no-sync`, always.** A bare `uv run` first syncs the environment without the torch
extra that `just setup` chose, and so replaces the installed torch build.
