# `lexlearn`

**Make the learner-by-word interaction in word reading observable, then test its structure.**

Research code for the article "Which Words Are Hard for Whom? Using Artificial Learners to
Investigate Individual Differences in Word Reading" (Crock, Gutierrez, Rueckl, Steacy & Compton),
written for the 2028 SSSR special issue. One Python package, `lexlearn`, under `src/`, wrapping
[BRIDGE](https://github.com/emelex-ai/BRIDGE): a transformer that learns to pronounce printed
words.

The research plan is [`LexLearn Research Outline.md`](LexLearn%20Research%20Outline.md). It is
the source of truth; this repository carries it out.

## The question

Some words are hard for every reader. Others are hard only for some readers. That second part is
the **learner-by-word interaction**. With one observation per reader and word it cannot be told
apart from noise.

A simulated learner can be trained again under a new random seed. So each learner configuration
is trained many times, and the spread across seeds measures the noise directly. The interaction
is then estimated against a known noise floor, tested for low-rank structure, and named only if
structure exists.

## The stages

| Stage | What it settles | Verbs |
|---|---|---|
| 1 | Learner configurations and word sets | `words`, `design` |
| 2 | When a word is correct, acquired; when a run ends | `train`, `acquire` |
| 3 | The pilot: noise, exchangeable seeds, checkpoint resolution, the seed budget | `pilot` |
| 4 | Earning the interaction: decomposition, seed-split null, reliability | `decompose` |
| 5a | Structure in the interaction: rank, stability, denoising | `structure` |
| 5b | Naming the structure, only if it exists | `name` |
| 4, 5b | What the article reads off those tables | `summarise` |
| 5a, 5b | The method run on arrays with a known answer | `recover` |
| | The article's figures, drawn from the tables | `figures` |
| | The supplement's tables, its figure and its data files | `supplement` |

## Run it

```bash
uv tool install rust-just     # once per machine; the task runner
just setup                    # pin 3.12, sync deps with the CUDA 13 torch build, install hooks
just check                    # ruff plus the fast test tier
just test                     # everything: BRIDGE pins, a training smoke test, Monte Carlo checks
```

`just setup` pulls the **CUDA 13** torch build for the RTX 5080, about 2.78 GB of wheels. On a
machine without a GPU, `uv sync --group dev --extra cpu` instead.

**After setup, always `uv run --no-sync`**, or `export UV_NO_SYNC=1` once in the shell. A bare
`uv run` syncs first, without the torch extra, and replaces the torch build that setup installed.

The study, start to finish (the pilot rerun's runs are the first half of the full array):

```bash
C="--config configs/base.yaml"
uv run --no-sync lexlearn data                 # are the external datasets in hand and unchanged
uv run --no-sync lexlearn $C words             # the word sets, and the neighbours each training set holds
uv run --no-sync lexlearn $C design            # one row per run: configurations by seeds
just train -j 1 -c configs/base.yaml     # one stack at a time; resumable
uv run --no-sync lexlearn $C acquire           # acquisition points
uv run --no-sync lexlearn $C pilot             # sigma, exchangeability, resolution, seeds needed
```

Then `decompose`, `structure` and `name`, which write the stage tables. Four more verbs
serve the article:

```bash
uv run --no-sync lexlearn $C summarise                       # seconds: reads the stage tables
OMP_NUM_THREADS=1 uv run --no-sync lexlearn $C recover --workers 6   # about two hours
uv run --no-sync lexlearn $C figures                         # the figures, to data/derived/figures/
OMP_NUM_THREADS=1 uv run --no-sync lexlearn $C supplement --workers 6  # about eight minutes
```

`summarise` writes the few numbers the article reports that are no cell of a stage table.
`recover` strips the signal from the trained runs, lays a known interaction over the noise
that is left, and runs Stages 5a and 5b on the result: the method tested where the answer
is known. `figures` draws the article's three figures from the tables. `supplement` writes the
supplement's tables, its figure and its data files to `data/derived/supplement/`; most of its
time goes to reading every run again for one table, which `--no-definitions` skips. Global options
precede the verb.
Nothing runs outside `uv run --no-sync`, and nothing computes outside `src/lexlearn/`. Every
table is a `.parquet` beside a `.prov.json` sidecar recording the git commit, config hash, input
hashes and BRIDGE commit.

What the walk depends on:

- **One config for the whole walk.** `acquire` and `pilot` refuse runs that were trained under
  other `--config` layers than the ones they are given, and name the layers the runs were
  probably trained with.
- **Every run trains in a stack.** The replicates of a learner train several together, as one
  stacked model, `design.stacks` stacks to a learner. Each is still a whole run with its own
  folder. `design.seeds` and `design.stacks` say which stack a run sits in, and that is part
  of what the run is: change either after training and the runs it moves must be trained again.
  `train` queues whole stacks: `--run-id` brings the whole stack of a named run, and
  `--shard K/N` deals out stacks, never runs. Before the first stack it tries the device on
  one stack of each learner, and stops there if one does not fit. Keep `design.stacks` even:
  `pilot` and `decompose` set one half of a learner's stacks against the other, to check that
  sharing a stack left nothing in common, and refuse an array whose stacks cannot be halved.
- **A run that fails is kept, and the cure is the schedule.** A run whose training loss or a
  weight stops being a finite number is recorded as `diverged`. `train` exits 1 and names it
  apart from a run that only reached the cap, and the verbs that read the array refuse it. It
  is never dropped, no cap gives it more training, and no seed is put in its place: retune
  the learning schedule (`schedule`) for every learner and train every run again with
  `--force`.
- **A clean tree, or `--allow-dirty`.** Every verb but `data` refuses to run when git sees an
  uncommitted change or a file it has never been given, because the sidecar could not name the
  code that ran. `--allow-dirty` before the verb lets it run and the sidecar says `dirty: true`.
  For training: `just train -j 1 -c configs/base.yaml -- --allow-dirty`.
- **Saved weights can live on another drive.** `LEXLEARN_WEIGHTS_DIR` in `.env` names a
  folder that must already exist, and each run's weights go to `<that folder>/<run_id>/`.
  `train` refuses to start when the folder is missing or too small for the runs still to
  train, and prints where the weights go.
- **`LEXLEARN_RUNS_DIR` set in `.env` is loaded by `just` recipes and not by a bare `uv run`.**
  Export it in the shell too, or `train` writes the runs in one folder and `acquire` looks in
  another (`.env.example`).

## Where things are written down

- [`LexLearn Research Outline.md`](LexLearn%20Research%20Outline.md): the plan. Read this first.
- [`docs/architecture.md`](docs/architecture.md): which file serves which stage, every table,
  every symbol's name in code, and the choices still open.
- [`docs/bridge.md`](docs/bridge.md): what BRIDGE is and the facts about it the pipeline
  relies on.
- [`data/README.md`](data/README.md): the external datasets and how they are handled.
- [`probes/README.md`](probes/README.md): the scratch floor, and the questions still needing a
  measurement.

## License

Code is **BSD 3-Clause** (see [`LICENSE`](LICENSE)).

**The license covers code only.** It does not cover any dataset this project uses or anything
built from one. At least one source is noncommercial-only and asks for leave before derived
material is shared. Read [`data/DATA_LICENSES.md`](data/DATA_LICENSES.md) before sharing
anything from `data/`.
