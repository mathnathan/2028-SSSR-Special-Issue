# `lexlearn`

**Make the learner-by-word interaction in word reading observable, then test its structure.**

2028 SSSR Special Issue. Seed-replicated BRIDGE learners give several observations of every
learner-by-word cell, so the interaction `H` in `A = mu + alpha + beta + H + eps` is estimated
against a measured noise floor.

**`LexLearn Research Outline.md` is the only source of truth for the science.** When code, a doc
or this file disagrees with it, the outline wins and the other is fixed. Stage numbers below are
its numbers.

## Writing

**Everything written in this repo is written for a reading researcher, in the field's own
words. Ideas are developed intuitively, each arriving as the answer to a question the reader
already has, and every sentence earns its place in the story the piece is telling.**
`.claude/rules/writing.md` is the guide and is read before anything is written. It holds the
five rules, the table that carries each part of the analysis into the reader's statistical
terms, and the list of words never written. It governs chat, the manuscript, documents,
artifacts, commit messages, comments and docstrings.

In this repo the guide outranks every more general instruction about style, a user's own
instructions for all their projects included. A fixed word count for replies and a limit of
one idea to a sentence both give way to it.

The names used below and in the code (`H`, `seed`, `config`, `scale`, `naming`) are
identifiers. They say where a thing lives. In prose the reader's words carry the meaning, and
an identifier follows in code type only where it is needed to find the thing.

`.claude/hooks/writing_check.py` puts the five rules and the paper's register in front of every turn, and checks each
reply and each prose file for the words never written and for an em dash. It warns and never
blocks. The paper and its supplement also follow the guide's section "The manuscript".

## The stages, and where each lives

| Stage | What it settles | Module | Verb | Table |
|---|---|---|---|---|
| 0 | The learner: BRIDGE, read by nearest phoneme | `bridge.py` | | |
| 1 | Learner configurations and word sets | `config.py`, `words.py`, `design.py` | `words`, `design` | `words`, `neighbours`, `design` |
| 2 | Correct, acquired, ended, resolved | `readout.py`, `stack.py`, `train.py`, `acquisition.py` | `train`, `acquire` | `trajectory`, `runs`, `acquisition` |
| 3 | The pilot, then the seed budget `S` | `design.py`, `pilot.py` | `pilot` | `pilot` |
| 4 | Earning `H`: decomposition, seed-split null, reliability | `variance.py` | `decompose` | `interaction`, `variance` |
| 5a | Structure in `H`: rank, stability, denoising | `structure.py` | `structure` | `spectrum`, `loadings`, `denoised` |
| 5b | Naming the structure, only if it exists | `naming.py` | `name` | `naming` |
| 4, 5b | What the article reads off the stage tables | `summary.py` | `summarise` | `summary` |
| 5a, 5b | The method run on arrays with a known answer | `recovery.py` | `recover` | `recovery` |
| | The article's figures, drawn from the tables | `figures.py` | `figures` | |
| | The supplement's tables, its figure and its data files | `supplement.py` | `supplement` | |

`synthetic.py` makes arrays with a known answer. Every claim in Stages 3 to 5 is tested against
it before it is read off real runs. `recovery.py` makes them from the trained runs' own noise. `external.py` and `uv run --no-sync lexlearn data` check the
downloaded datasets against `data/external/MANIFEST.toml`.

## Orientation

`docs/architecture.md` is the map. `docs/bridge.md` holds the BRIDGE facts the pipeline relies on.

The spine: **config -> CLI verb -> a function in `src/lexlearn/` -> a `.parquet` plus a
`.prov.json` sidecar.** Nothing computes outside `src/lexlearn/`. Six keys join everything:
`word`, `config` (a learner configuration), `seed` (a replicate), `run_id` (one configuration
under one seed), `checkpoint` (**examples seen, not epochs**) and `scale` (`log2`, `raw` or
`level`).

## Commands

Every command is in the README, under "Run it". `just --list` is authoritative for the `just`
targets. Global options precede the verb; nothing runs outside `uv run --no-sync`.

**Use `uv run --no-sync`, or `export UV_NO_SYNC=1` after setup.** A bare `uv run` syncs without
the torch extra and replaces the CUDA torch build that `just setup` installed.

Every verb but `data` refuses a tree git calls dirty, untracked files included; `--allow-dirty`
before the verb lets it run and the sidecar records it. `acquire` and `pilot` refuse runs trained
under another config than the one they are given.

## Changes

**Nothing goes out of date.** A change updates, in the same commit, every file that describes
what it changed. Search by the name of every file, key, function and number whose meaning
moved, not only by what was edited. Each fact has one home: a setting's value in
`configs/base.yaml`, a ruling in the outline, a command in the README. Elsewhere, name the key
or link to the home; do not copy the value. At the end of each turn
`.claude/hooks/drift_check.py` lists the lines that name what changed, and each is checked
before the turn ends.

**Commit without asking; the owner approves pull requests.** Commit each finished change once
lint and the fast tests pass, on a branch, never on `main`, and commit before running a verb so
its sidecar is clean. Open a pull request into `main` when a unit of work is done. Merge with a
merge commit, never a squash: every table's sidecar names the commit it was made at.

## Hard rules

1. **Measure before deciding.** Reading source gives a hypothesis; running it gives a result. A
   claim about behaviour names the script, its output and its conditions, or is stated as a
   hypothesis.
2. **`probes/` is scratch and is never committed.** Nothing there may be imported by
   `src/lexlearn/`, and no manuscript number may come from one. A probe decides how to build
   something; a verb produces the number and writes its sidecar.
3. **The pilot comes before the full array.** It estimates `sigma`, checks that seeds are
   exchangeable, and checks checkpoint resolution. It then gives the least `S` may be: enough
   to name a component, about 2.5 times the detection threshold, never guessed. `S` itself is
   that floor or what the card trains in the time given to the study, whichever is larger.
4. **Never drop a run.** Every run trains the same plan (outline, Stage 2; `schedule` in
   `configs/base.yaml`): the learning rate falls, then holds at its floor to the run's end.
   A run trains on only while a core word has never been read right. The analysis refuses an
   array with a hole or a run that has not ended. A run whose training fails, so that its loss or a weight stops
   being a finite number, is recorded as `diverged` and never replaced by another seed: the learning
   schedule is retuned for every learner and every run is trained again.
5. **Only the seed differs between replicates.** A run's starting weights and word order come
   from its own two seeds (`config.derive_seed`: sha256 of configuration, stream and index,
   folded to 31 bits). Dropout is drawn per stack: the replicates of a learner train as
   stacked models, `design.stacks` of them a learner, each stack on one generator seeded
   from a third stream, `dropout`. A run's masks are independent of every other run's; which
   masks it gets follows from the stack's seed, the stack's size and the run's place in it,
   all in the design table. `design.run_specs` refuses a design in which two runs or two
   stacks would share a seed. No run shares a weight, a batch, an update or a mask with
   another. That sharing a stack left nothing in common is checked, not assumed: the pilot
   and Stage 4 set one half of a learner's stacks against the other (`variance.stack_split`) and
   refuse an array whose stacks cannot be halved.
6. **The seed-split null governs every threshold.** Marchenko-Pastur and the F test assume
   independent noise and are references only. **A name needs a second test**, a shuffle of
   word families or of configurations (`naming.shuffle_test`): the seed-split null asks
   whether an axis is noise, not whether a feature lines up with it by chance. A feature
   nobody named in advance must beat the best of all of them.
7. **Both scales and both measures, always.** Double centring is blind to scale, and `raw` and
   `log2` can each put structure into `H` that the other lacks. A learner's pace puts
   structure on the acquisition point (`log2`, `raw`) that the acquisition level, `level` (each
   word's rank among its run's acquisition points, over `W`), cannot hold. The acquisition
   level has one scale. Trust a component that shows on both scales (`cross_scale_*`) and on
   both measures (`cross_clock_*`). A raw component aligned with `alpha` or `beta` is a scale
   artifact, and an acquisition-point component aligned with `beta` that `level` lacks is pace,
   each until shown otherwise.
8. **A claim about `H` is not a claim about difficulty.** "Frequent words are easier" is about
   `beta`. "Frequency separates the words learners disagree on" is about `H`. Naming is always
   the second kind, and must hold beyond `beta`.
9. **Scoring is teacher forcing on the word's own sounds, read as the most probable
   phoneme** (`readout.rule: log_odds`). One batched forward pass per checkpoint. Never
   `Model.generate`. Never one word decoded against another word's sounds.
10. **Direction.** An acquisition point is a cost: higher means acquired later. Corpus OPC is a
    distance: higher means less consistent. Nothing is negated anywhere.
11. **BRIDGE.** Call `bridge.configure_bridge_device()` before building any BRIDGE object.
    It also switches torch's deterministic algorithms on, and no run trains without them. On
    the card every stack trains compiled (`torch.compile`, outline 4.2).
    Decoder inputs are row ids in a 91-row table; outputs and targets are feature columns.
    Both are plain ints, so confusing them gives a number, not an error.
12. **Words.** The measure is the "acquisition point": the point in training at which a learner
    knows a word. No other name for it, in code, docs, artifacts or messages. Never `onset`,
    which means something else to reading researchers. Word features are things a learner can
    be sensitive to through its training words. A human rating is a yardstick, never a feature.

Two functions are stubs on purpose, each with a docstring saying what it must do:
`variance.fit_mixed_model` (outline 4.5, held in reserve) and `words.matched_sets` (the causal
follow-up of 5b). Everything else is implemented and tested.
