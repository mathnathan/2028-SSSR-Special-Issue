# Architecture

The map: which file serves which part of the research outline, what every table holds, and what
every symbol is called in code.

**`LexLearn Research Outline.md` is the source of truth for the science.** This file only says
where each piece of it lives. Where the two disagree, the outline wins.

---

## 1. The shape, in one paragraph

One Python package, `lexlearn`, wraps [BRIDGE](https://github.com/emelex-ai/BRIDGE), a
transformer that learns to pronounce printed words. A **learner** is one BRIDGE configuration.
Each learner is trained many times, changing only the random seed. Every run trains the same
plan, of one length, and is scored on a common set of **core words** at log-spaced checkpoints.
That gives an **acquisition point** for every learner, word and seed: how much training it took
to learn each word. The package then splits the acquisition points into how slow the learner
is, how hard the word is, and the learner-by-word **interaction**, and uses the seeds to say how
much of that interaction is real.

---

## 2. Outline stage to module to verb to table

```
configs/*.yaml -> a `lexlearn` verb -> a function in src/lexlearn/ -> .parquet + .prov.json
   (settings)       (thin wiring)        (all the science)            (result + receipt)
```

| Stage | Verb | Module | Reads | Writes |
|---|---|---|---|---|
| | `data` | `external.py` | `data/external/MANIFEST.toml` | nothing: a status report |
| 1 Words | `words` | `words.py` | d-ELP word file, SUBTLEX-US, BRIDGE's lexicon, the VarCon spelling list; for the background list, the children's-book file and the English Lexicon Project export | `words`, `neighbours` |
| 1, 3 Array | `design` | `design.py` | config | `design` |
| 2 Outcome | `train` | `train.py`, `stack.py`, `readout.py`, `bridge.py` | `words`, config | `runs/<run_id>/`: `run.json`, `trajectory`, weights |
| 2 Outcome | `acquire` | `acquisition.py` | `design`, `words`, every run directory | `acquisition`, `runs` |
| 3 Pilot | `pilot` | `pilot.py` | `design`, `words`, `acquisition`, `runs`, run directories | `pilot` |
| 4 Earning `H` | `decompose` | `variance.py` | `acquisition`, `runs` | `interaction`, `variance` |
| 5a Structure | `structure` | `structure.py` | `acquisition`, `runs` | `spectrum`, `loadings`, `denoised` |
| 5b Naming | `name` | `naming.py` | `acquisition`, `runs`, `spectrum`, `words` | `naming` |
| 4, 5b For the article | `summarise` | `summary.py` | `interaction`, `variance`, `loadings`, `words`, `neighbours` | `summary` |
| 5a, 5b On a known answer | `recover` | `recovery.py` | `acquisition`, `runs`, `words` | `recovery` |
| Figures | `figures` | `figures.py` | `interaction`, `loadings`, `naming`, `words`, `neighbours`, `summary` | `data/derived/figures/`: each figure as EPS and PNG, no table |
| Supplement | `supplement` | `supplement.py` | `acquisition`, `runs`, `pilot`, `spectrum`, `loadings`, `naming`, `interaction`, `summary`, `recovery`, `words` and its sidecar; for one table, `design` and every run directory | `data/derived/supplement/`: each printed table as CSV, one figure, three data files |

Run them in that order; the commands are in the README, under [Run it](../README.md#run-it).
The pilot is this pipeline on `configs/base.yaml` alone, and its runs are the first half of
the full array (outline, Stage 3).

Five things hold for that walk.

- **`uv run --no-sync`.** A bare `uv run` syncs first, without the torch extra, and replaces the
  torch build that `just setup` installed.
- **One config.** `train` lists its stacks from the config. `acquire` and `pilot` read the run
  directories, and refuse them unless `design.parquet` is the design the config gives and every
  `run.json` carries the fingerprint the config gives (`train.expected_fingerprint`). The
  fingerprint holds the stack a run trained in, so `design.seeds` and `design.stacks` are
  part of that config: settle both before the first run trains.
- **A clean tree, or `--allow-dirty`.** Every verb but `data` refuses to run when git sees an
  uncommitted change or a file it has never been given (`provenance.git_dirty`). With
  `--allow-dirty` before the verb it runs and the sidecar says `dirty: true`.
  `just train ... -- --allow-dirty` passes the flag to every shard.
- **One runs folder.** `LEXLEARN_RUNS_DIR` in `.env` is loaded by `just` recipes and not by a
  bare `uv run`. Export it in the shell as well. `train` prints the folder it writes to.
- **Weights can sit on another drive.** A run's record and trajectory are a few MB and every
  analysis reads them. Its saved weights are about 2 GB and only a re-reading of a save needs
  them. `LEXLEARN_WEIGHTS_DIR` names an existing folder for them (`paths.run_weights_dir`).
  `train` adds up the room they need before the first run and refuses a drive that is missing
  or too small (`train.weights_room`).

`decompose`, `structure` and `name` each rebuild the seed-split null from the same seed, so all
three judge against the very same draws.

**Four verbs serve the article and change no stage table.** `figures` draws the article's
figures from the tables and computes nothing the article quotes: its only arithmetic is the
mean of a contrast over a bin of words (`figures.py`). `supplement` writes the
supplement's tables as print-ready text, so that no number is retyped on the way to the page.
Two of them no stage writes: the acquisition point beside four other definitions, read from
every run again, and the interaction divided among the design's seven contrasts
(`supplement.py`). The other two write tables. `summarise` reads the stage tables
and writes the numbers the article reports that are no cell of one (`summary.STATISTICS`): how
the cell means split into pace, difficulty and interaction, how large the interaction is beside
one run's noise, how each word feature lines up with the leading components taken together,
whether their learner side is the design itself, which way the pre-specified link points, and
whether that link follows the change in each word's trained neighbourhood between the two
levels of exposure (exploratory).
The leading components are as many as the design has options. `recover` is the method on a
known answer (`recovery.py`). It strips the signal from the trained runs, mixes each
learner's runs of noise into new ones with the same covariance over words, lays a plant
over them on `log2` (`recovery.PLANTS`) and runs `structure.analyse` and `naming.name` on
every test array under the config's own settings. Its rows say what came back beside what
was planted. It takes `--workers`, which changes no number.

**The stack check.** `decompose` and `pilot` also set each learner's stacks against each other,
one half against the other half (`variance.stack_split`), and judge that one split against the
same random splits. A random split puts seeds of every stack in each half, so noise common to a
stack largely cancels in it. The stack split keeps that noise whole. With exchangeable seeds it
is one more even split, so the share of random splits with at least its sum of squares is an exact
p-value (`variance.permutation_p`). `decompose` writes `sum_squares_stack_split` and `stack_split_p`
to the `variance` table. `pilot` writes `stack_sum_squares_ratio` and `stack_split_p`, pooled and
for each learner from its own row. Both refuse an array whose stacks cannot be halved: every
learner needs an even number of stacks, all of one size, as `configs/base.yaml` gives. The
check is all there is: every threshold still comes from the random splits.

**Every run trains in a stack.** A stack is a group of replicates of one learner that train
together, as one stacked model: every weight is held once for each of them, and one pass through
the model trains them all (`stack.py`). Each replicate in it is a **member**, and is still a
whole run: its own starting weights, its own order of words, its own updates, its own dropout
masks and its own folder under `runs/`. Stacking is for speed, and no number passes from one
member to another. No run trains alone: `train.train_run` trains the stack that holds its run,
and `train.train_stack` trains a stack named outright. The design splits each learner's
replicates evenly over `design.stacks` stacks (`design.stack_specs`), and the `design` table
says where every run sits. One thing about a run does depend on its stack: its dropout masks
are dealt by the stack's one generator, and which masks it gets follows from the stack's
dropout seed, from how many members the stack has and from the run's place among them. So a
run's stack is part of its fingerprint, and a run trained in another stack is another run.

**On the card every stack trains compiled.** The stacked model's loss function goes through
`torch.compile` when the device is a CUDA device, and never on the CPU, with no config key
(`train._compiles_on`, `stack.Stacked`'s `compile`). Torch's deterministic algorithms are on
in every process that trains (`bridge.configure_bridge_device`), and under them a compiled
stack repeats to the last bit, as a plain one does. Compiling makes an update about 2.5 times
faster and leaves the distribution of acquisition points as it was (outline 4.2). It deals
the dropout masks in another way, so a compiled run and a plain run from the same seeds are
two draws from one distribution, not the same run. `run.json` says which (`compiled`), beside
the device and the CPU thread count. None of the three is in the fingerprint.

**The `train` verb queues stacks.** It trains the design's stacks one at a time, in one process,
in design order. A stack cannot be trained in part, so `--run-id` selects the whole stack of each
named run, and `--shard K/N` deals out stacks, never runs: no stack is ever in two processes.
Before the first stack the verb tries the device. One stack of each learner is built, takes a
few updates and has one member scored (`train.preflight`). A learner that does not fit stops the
verb there, before anything trains, because the cure is a smaller stack and a smaller stack voids
every run already trained. After each stack its memory is handed back to the card
(`train.reclaim`).

Three files serve every stage. `config.py` is the schema of the YAML and derives every seed.
`schemas.py` declares every column of every table. `provenance.py` is the only reader and writer
of tables and writes the sidecars. `synthetic.py` makes arrays with a known answer, which is how
Stages 3 to 5 are tested before a real run exists. `recovery.py` asks the same of the
noise the trained runs really have.

---

## 3. The tables

All under `data/derived/`, except `trajectory`, which sits in each run's own directory.
`src/lexlearn/schemas.py` describes every column.

| Table | One row is | Key |
|---|---|---|
| `words` | a word: its role (core, background, holdout), its family, its features, a background word's rank, and its `copies`, the times it appears in one pass of training | `word` |
| `neighbours` | a scored word under one training set: how many trained words sit 1, 2 and 3 letter edits away, and how consistent they are | `background_words, word` |
| `design` | a planned run: one configuration under one seed, with the learner's options, the run's two seeds, and where it sits: its `stack`, its place in that stack and the stack's dropout seed | `run_id` |
| `trajectory` | was this word read correctly at this checkpoint of this run | `run_id, checkpoint, word` |
| `runs` | a finished run: the stack it trained in (`stack_id`, from its own record), how it stopped (`status`: ended, capped or diverged), when its last core word was first read right, holdout accuracy, words forgotten | `run_id` |
| `acquisition` | one acquisition point. This is `A`, in long form | `run_id, word` |
| `pilot` | one pilot statistic | `scale, config, statistic` |
| `interaction` | one cell: its mean, both main effects, the interaction | `scale, config, word` |
| `variance` | one variance-accounting statistic | `scale, statistic` |
| `spectrum` | one singular value of the interaction against its null | `scale, component` |
| `loadings` | one learner or word loading on a retained component | `scale, component, side, label` |
| `denoised` | one cell of the denoised interaction | `scale, config, word` |
| `naming` | one feature tested against one retained component | `scale, side, component, feature` |
| `summary` | one statistic the article reads off the stage tables | `scale, statistic` |
| `recovery` | one statistic of the method run on arrays with a known answer: a plant on one look, for the whole array (`component` 0) or one component | `plant, scale, component, statistic` |

Six columns join them: `word`, `config`, `seed`, `run_id`, `checkpoint`, `scale`.
`checkpoint` counts **examples seen, never epochs**: configurations differ in how many words
they train on, so an epoch is not the same amount of training for two of them.

---

## 4. Symbols and their names in code

| Outline | In code | Meaning |
|---|---|---|
| theta, `L` | `config`, `cfg.learners` | a learner configuration, and how many |
| `w`, `W` | `word`, the `core` rows of `words` | a core word, and how many |
| `s`, `S` | `seed`, `cfg.design.seeds` | a replicate, and how many per cell |
| | `stack`, `cfg.design.stacks` | a stack: the replicates of one learner that train together as one stacked model, and how many stacks each learner has |
| `M` | `len(StackSpec.members)`, the first axis of `Stacked.params` | the members of a stack, and how many: `S` divided by the learner's stacks |
| `m` | `stack_position - 1`, a row of `Stacked.params` | a member's position in its stack, from 0. The `design` table and `run.json` count it from 1 |
| `A` | `acquisition.acquisition_point`, `values[L, W, S]` | the acquisition point of a learner, word and seed |
| mu, alpha, beta | `Decomposition.mu`, `.alpha`, `.beta` | grand mean, learner effect, word effect |
| `H`, `H-hat` | `Decomposition.h`, `interaction.h` | the interaction, and its estimate |
| epsilon | `variance.noise_matrix` | what a replicate adds to its cell mean |
| `N` | `variance.split_nulls` | a seed-split null matrix: `H-hat`'s noise with the signal cancelled |
| `D` | `variance.split_differences`, `variance.stack_difference` | a split before it is double centred: half the difference of two half-means of a learner's seeds. A row is one learner's alone |
| | `variance.stack_split`, `AcquisitionArray.stacks` | the one split that sets a learner's stacks against each other, and which stack each replicate trained in, numbered from 1 by each stack's lowest seed |
| sigma | `sigma_word` | word-level noise within a run, run shifts removed |
| | `sigma_cell` | seed-to-seed spread within a cell, run shifts included |
| | `variance.sum_squares` | the sum of a matrix's squared entries. A share of it is a share of variance |
| rho-hat | `variance` statistic `reliability` | share of the interaction variance that is real |
| `d`, `d*` | `design.detection_threshold` | a component's singular value, and the smallest detectable |
| `r` | sum of `spectrum.retained` | effective rank: components that clear their null |
| `u_k`, `v_k` | `loadings` with `side` learner, word | learner and word loadings of component `k` |
| `H-tilde` | `denoised.h_denoised` | the denoised interaction |

**Scales and measures.** A stored acquisition point is in log2 of examples seen. The `raw` scale
is `2 ** acquisition_point`. Both are the acquisition point. The `level` look is the acquisition
level: each word's rank among its run's acquisition points, over `W`, with ties at the mean
rank. A rank is the same whether it is read from log2 or from raw, so the acquisition level has
one scale. `schemas.CLOCKS` names the measure of each look. The article has its own name for
each measure: `figures.CLOCK_NAMES` holds it for each look the article shows.
Every analysis table carries a `scale` column and holds every look analysed, except that
`loadings` and `naming` hold only the looks that retained a component. In `recovery` the
`scale` is the look a test array was analysed on: every plant is made on `log2`. In `spectrum`,
`cross_scale_*` sets `log2` against `raw`, and `cross_clock_*` sets each measure against the
other.

**Direction.** An acquisition point is a cost: higher is later. `opc`, the neighbourhood consistency
feature, is a distance: higher is less consistent. Nothing is negated.

---

## 5. Choices the outline leaves to the repo

Each is one place in code. **Open** means the outline lists it under "Open items" and the value
is a placeholder until a pilot or a probe settles it.

| Choice | Where | State |
|---|---|---|
| A position is read as the most probable phoneme row, the end mark included; a tie is wrong | `readout.py`, `readout.rule` | Fixed by the outline: `log_odds`. Its verdicts do not move when a learner's outputs get sharper or flatter. `euclidean` is kept for comparison |
| A word is correct when every position is, so length must match too | `readout.words_correct` | Fixed by the outline |
| Scoring is teacher forcing on the word's own sounds, one batched pass | `readout.score_words` | Fixed. Its verdict equals reading aloud with the decoded phoneme fed back |
| The acquisition point is the mean of the word's right-or-wrong curve: first checkpoint plus the area above the curve, on log2 examples | `acquisition.acquisition_point` | Fixed by the outline (Stage 2) |
| `raw` is `2 ** log2`, one quantity seen two ways | `variance.to_scale` | Fixed here |
| `level` is each run's rank over `W`, ties at the mean rank | `variance.to_scale` | The rank over `W` is fixed by the outline (Stage 2). Ties at the mean rank are fixed here, so every run's levels sum to `(W + 1) / 2` and `alpha` stays zero |
| How a run ends: at the first checkpoint at or past the plan's length at which every core word has been read right at one checkpoint or more. Past the plan a run trains on, at the floor rate, only while a core word has never been read right. No stability window, and holdout accuracy gates nothing | `acquisition.has_ended`, `schedule.plan_examples` | Fixed by the outline: the plan is 2^24 examples |
| The cap on training past the plan, so a broken run cannot train for ever. A run that reaches it with a core word unread is recorded as capped, and is trained again when the cap is raised | `extension.max_examples` | Fixed here: 2^25, one doubling past the plan. The rehearsal's slowest run read its last core word at 2^23.75 |
| A run whose training fails: its loss, or one of its weights, stops being a finite number. It is closed at that checkpoint as `diverged`, kept, and refused by the analysis. No cap trains it again and no seed is put in its place: the learning schedule is retuned for every learner and every run trained again | `train.train_stack`, the `status` column of `runs`, `variance.load_array` | Fixed by the owner's ruling. A loss that is not finite is written to `run.json` as null |
| Checkpoint grid: log-spaced, `per_doubling` per doubling | `acquisition.checkpoint_steps`, `checkpoints.*` | Fixed by the owner's ruling (outline, Stage 2): the sparsest grid whose own noise a dense-checkpoint test put under 5% of `sigma_word ** 2`, confirmed by the pilot rerun |
| Learner configurations | `learners:` in the config | Fixed by the owner's ruling. Encoder depth 2 or 4 by decoder depth 2 or 4, each at both levels of exposure. Width, heads, the mixing layer and the bottleneck `d_embedding` (4) are the same for all eight |
| How many configurations | `learners:` | Fixed by the owner's ruling: eight. The number of configurations, not of seeds, sets what the learner side of naming can find (`naming.shuffle_test`) |
| The learning schedule: the batch size, the weight decay, a learning rate that climbs in a straight line to a peak, falls along half a cosine to a floor and stays there, and the plan's length. The rate is a function of examples seen. One for every learner. Not a learner option | `schedule.*`, `train.rate` | Fixed by the outline (Stage 0): 32 words to an update, no warm-up, no weight decay, a rate that falls from 0.0005 to 0.0001 over 2^23 examples and holds there to 2^24 |
| Core and holdout words | `words.build_words`, `words.*` | Fixed by the owner's ruling (outline, Stage 1): a seeded draw of `words.holdout_size` holdout words, the other candidates the core; `words` reports the feature correlations |
| Background words: one list, ranked by how many children's books for ages 7 to 9 a word is in. A learner with `background_words: N` trains on the core and the first `N` | `words.background_list`, `words.background_source` | Fixed here. Nine screens, each stated with its reason in the docstring. None asks how a word is spelled |
| How often a word is shown: `copies` times per pass, `round(log2(f + 2))` of its frequency per million `f`. A count, never a draw. Not a learner option | `words.copies`, the `copies` column of `words`, `train.training_copies` | Fixed by the outline |
| Which learners read how much | `background_words` on each learner | Fixed by the owner's ruling: every depth reads none of the background list and all of it. A name ending in `b4174` has read it |
| Word features; neighbourhood consistency is corpus OPC | `words.FEATURES`, `words.corpus_opc` | Fixed by the owner's ruling (outline, 5b): the set is closed |
| Neighbourhoods at 1, 2 and 3 letter edits, counted apart; over the whole lexicon and over each training set | `words.neighbour_shells`, `words.trained_neighbours` | Recorded. Only the published 1-edit pair is a naming feature |
| A name must pass a shuffle of word families; an exploratory feature must beat the best of all of them | `naming.shuffle_test`, `analysis.n_shuffles` | Fixed by the outline |
| What a word family is | the `family` column of `words`, from `words.roots` | Fixed by the outline (5b): words that share their roots. 2,851 of the core's 4,189 families are one word, so words that only look alike (mint, hint) are still shuffled apart |
| `S` | `design.seeds`, at least the floor `design.seeds_to_name` gives | Fixed by the owner's ruling (outline, Stage 3) |
| Stacks: the replicates of each learner are split evenly over an even number of stacks, so that one half of them can be set against the other (outline 4.2). A stack holds consecutive seeds of one learner: with 12 to a stack, seeds 1 to 12, then 13 to 24, and so on | `design.stacks`, `design.stack_specs` | An even count is fixed by the outline. Which seeds share a stack is fixed here. `stacks: 1`, or any odd count, gives the comparison up: such a design still trains, and `pilot` and `decompose` then refuse its array. A run's stack is part of its fingerprint, so a change of `design.seeds` or `design.stacks` that moves a run to another stack means training it again |
| The stack check: the sum of squares of the stack split against the sums of squares of the random seed splits, one-sided, as a permutation p. Pooled, the split is double centred as `H-hat` is. In the pilot each learner is also asked alone, from its own row with only the row's mean out | `variance.stack_split`, `variance.permutation_p`, `pilot.report` | Fixed by the outline (4.2) for `log2` and `raw`: a pooled `stack_split_p` at or below 0.05 on either scale is a mark, and the design then changes before the full array, to more and smaller stacks for each learner. That a `level` p counts as a mark too is fixed here and awaits the owner's ruling. Where a run trained is read from its record, not from the design. No code acts on a mark: every threshold here still comes from the random splits |
| Compiled training: on a CUDA device every stack trains compiled, with deterministic algorithms on. On the CPU nothing is compiled | `train._compiles_on`, `stack.Stacked`'s `compile`, `compiled` in `run.json` | Fixed by the outline (4.2). No config key |
| Seeds: sha256 of (configuration, stream, index), folded to 31 bits. Three streams. `init` and `order` belong to a run, and their index is the replicate. `dropout` belongs to a stack, and its index is the stack's number within its learner: one seed for the generator that deals dropout masks to the stack's members. An `order` seed seeds the order of a run's words and nothing else. A repeat is rare, and a design that holds one is refused. So is a design in which a stack's dropout seed is some run's `init` seed: both seed torch's one generator | `config.derive_seed`, `config.SEED_STREAMS`, `design.run_specs` | Fixed here |
| Presentation order: the training list, each word repeated `copies` times, reshuffled at random before every pass from the run's `order` seed. Not a learner option | `train.py` | Fixed by the outline |
| The null halves each learner's seeds separately; an odd `S` leaves one seed out and rescales | `variance.split_null` | Fixed here |
| Retention bar: 95th percentile of the same-rank null singular value | `structure.RETENTION_PERCENTILE` | Fixed by the outline; a constant, not a key |
| Shrinkage for the denoised interaction | `structure.shrink` | Gavish and Donoho, the outline's example |
| Which weights are kept | `checkpoints.keep_weights` | A grid coarser than the scored one, and the last checkpoint, so any save on that grid can be read again later. A closer look at a stretch of training trains its stack again: stacks repeat bit for bit on the same card and build. The saves cover only that coarser grid, so a changed `readout.rule` means training again |

Two functions are stubs, each with a docstring that says what it must do:
`variance.fit_mixed_model` (outline 4.5, held in reserve) and `words.matched_sets` (the causal
follow-up of 5b).

---

## 6. Where the outline's rules bend, measured on arrays with a known answer

The outline's rules are implemented as written. Simulation shows five places where a rule does
not do what a reader would assume. Each is stated in the docstring named and pinned by a test.
None is settled: each needs the owner's ruling.

| Outline rule | What the simulations show | Stated and pinned in |
|---|---|---|
| The seed-split null gives exact thresholds (4.2) | Its mean sum of squares is exact. Its 95th percentile is too easy with few seeds: pure noise clears it 12% of the time at 4 seeds, 9% at 6, 6% at 24 | `variance.split_nulls` |
| Keep component `k` while it clears the `k`-th null value (5a) | Once one component is real the rule keeps too many: past the true rank in 39% to 50% of arrays with one planted, 80% or more with two | `structure.retained_rank` |
| The residual must match the null (5a) | After a correct fit the residual sum of squares sits below the nulls, since each fitted component takes some noise with it. "Must not exceed" is what holds | `structure.residual_check` |
| Test a name by alignment against the seed-split nulls (5b) | The shuffle test of the outline's "chance alignment" is the remedy. This row is why. Calibrated only for an axis and noise with no shape. With clustered noise, or a feature and an axis that are both constant within groups of words, an unrelated feature passes in a third to a half of arrays or more | `naming` module docstring |
| Test a name by projected sum of squares against the same nulls (5b) | It asks whether any interaction lies along the feature. Once `H` is strong most features pass: 16% of unrelated ones at three times the detection threshold, rising with strength | `naming.projected_sum_squares` |

One more limit sits in the repo's own choices. The background list is ranked by books that
children in the United Kingdom read. A spelling Britain prefers is listed when it passes the
screens, as it is in the core: 13 of the listed words are such spellings (`defence`, `cosy`),
and 8 of the core's (`grey`, `theatre`). British words spelled alike in both countries stay
too (`trousers`, `cupboard`). And d-ELP tested no child on any word of the list.

**The training words are one static list.** The core comes first: the d-ELP candidates left
after the holdout draw. The background list follows, each word a family the core does not
have. A learner's training set is the core and the top `N` of the
background, so the sets are nested and two learners with the same `N` train on the same words.
That is the design's answer to a measured problem: when each learner drew its own background
words, two learners that differed only in the draw differed word by word in acquisition points
(`train.training_words`). The holdout words (`words.holdout_size`) are d-ELP words no learner
trains on.

**A word is in the list `copies` times.** `copies` is a column of the `words` table:
`round(log2(f + 2))` of the word's frequency per million `f` (`words.copies`). The rarest core
word has 1 copy, the commonest 15, and the median word 3. Training shows each of a learner's
words exactly `copies` times per pass, in a fresh order drawn from the run's `order` seed
(`train.training_copies`). So how often a word is met is the same for every learner and seed,
and only the order is random. One pass over the core is 22,009 examples.

---

## 7. Tests, probes, and what counts as a result

**Tests** (`tests/`) check the analysis against arrays with a known answer and check BRIDGE
against pinned facts. Four markers keep the fast gate fast: `bridge` (needs BRIDGE objects),
`smoke` (trains tiny learners until they read words), `slow` (a Monte Carlo check of a claim in
the outline) and `data` (needs the external files). `just check` runs none of the four;
`just test` runs all.

**Probes** (`probes/`) are throwaway measurement and are never committed. A probe decides how to
build something. A verb produces the number that reaches the manuscript and writes its sidecar.
Nothing in `probes/` may be imported by `src/lexlearn/`. `probes/README.md` lists the questions
the outline still needs a probe for.

**External data** (`data/external/`) is never committed either. `MANIFEST.toml` registers every
source with its checksum; `uv run --no-sync lexlearn data` checks what is on disk against it.
