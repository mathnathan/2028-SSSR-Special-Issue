---
name: interaction-protocol
description: >-
  Earning, structuring and naming the learner-by-word interaction H (outline Stages 3 to 5b).
  The traps: the seed-split null governs, the error term is run-adjusted, both scales and both
  measures always, never drop a seed, retention stops at the first failure, and a claim about H
  is not a claim about difficulty. Load before writing or changing variance.py, structure.py,
  naming.py, pilot.py, acquisition.py, design.py, synthetic.py, summary.py or recovery.py.
paths:
  - "src/lexlearn/variance.py"
  - "src/lexlearn/structure.py"
  - "src/lexlearn/naming.py"
  - "src/lexlearn/pilot.py"
  - "src/lexlearn/acquisition.py"
  - "src/lexlearn/design.py"
  - "src/lexlearn/synthetic.py"
  - "src/lexlearn/summary.py"
  - "src/lexlearn/recovery.py"
---

# Interaction protocol

`LexLearn Research Outline.md` is the authority. This is the short warning you get while editing
the analysis. Arrays are `values[L, W, S]`: learners, core words, seeds.

## Test against a known answer first

Every change to these modules is checked on `lexlearn.synthetic` before it touches a real table.
Plant the thing and find it; then plant nothing and find nothing. The outline's own simulation
claims are tests in `tests/` (marked `slow`): if one stops reproducing, do not loosen the test.
Find out why.

## The seven traps

1. **The seed-split null governs.** Halve each learner's seeds at random, double-centre half the
   difference of the two half-means. The signal cancels exactly and what is left has the noise
   of `H-hat`: unequal cell variances, run shifts, words that fluctuate together.
   Marchenko-Pastur and the F test assume independent noise. They are printed as references and
   decide nothing. With clustered noise and no true `H`, Marchenko-Pastur passes a spurious
   component and the seed-split null passes none.
2. **The error term is run-adjusted.** A run shifts all its words together. Row centring removes
   that shift from `H-hat`, so the noise that reaches `H-hat` is word by seed within learner
   (`ms_error`, `sigma_word`), not the plain within-cell variance (`ms_pooled`, `sigma_cell`).
   The pooled one overstates the noise by the ratio of run variance to word variance.
3. **Both scales, always.** Double centring subtracts, so it removes only effects that add. A
   speed-times-difficulty process leaves a rank-one "interaction" on the raw scale, aligned with
   `alpha` and `beta`, that vanishes on the log scale. The mirror artifact exists for an additive
   process seen through a log. Neither scale is the right one. Report both; trust a component
   that shows on both (`cross_scale_*`); treat a raw component with high `align_alpha` and
   `align_beta` as a scale artifact until shown otherwise. `cross_scale_learner` is not near 0
   for unrelated components: about 0.5 by chance at 4 learners, more when the other scale
   retained several. With few learners read `cross_scale_word`.
   **Both measures too.** `level` (each word's rank among its run's acquisition points, over
   `W`) is the acquisition level and has one scale. A learner's pace puts structure on the
   acquisition point that `level` cannot hold. Trust a component on both measures
   (`cross_clock_*`); an acquisition-point component aligned with `beta` that `level` lacks is
   pace until shown otherwise. Read `cross_clock_word` beside `stability_word`, and read a raw
   component's `cross_clock_*` through its log2 twin (`structure.analyse` gives the limits).
4. **Never drop a seed or a run.** A run with a core word never read right trains on, up to
   the cap; a diverged run means the schedule is retuned and every run trained again.
   `variance.load_array` refuses a hole, a run that has not ended, unequal seed counts, a seed
   listed twice and tables that disagree about a run. Do not soften that: slow seeds are the hard, unlucky ones, and dropping them shrinks the noise floor
   and biases cell means toward easy outcomes.
5. **Seeds must be independent draws, and the null cannot check that.** The null is built
   from the same seeds and inherits whatever they contain. A pattern each seed carries on its
   own is ordinary noise, and the null measures it. Something a group of seeds shares breaks
   it, and by design seeds share only their stack: the stack split (`variance.stack_split`)
   is the check (outline 4.4).
6. **Retention stops at the first failure.** Keep component `k` while its singular value clears
   the 95th percentile of the `k`-th null singular value. A later component that clears its own
   bar after an earlier one failed is not retained. The percentile is a constant in
   `structure.py`, not a config key. Rank zero with high reliability is a finding: real but
   high-dimensional. Low reliability is a finding too.
7. **A claim about `H` is not a claim about difficulty.** `beta` is word difficulty. `H` has had
   both main effects removed. "Frequent words are easier" is about `beta`. "Frequency separates
   the words learners disagree on" is about `H`. Naming is always the second kind, and
   `alignment_beyond_main` is what shows a name is not difficulty in disguise.

## Smaller things that fail silently

- **A component's sign is arbitrary.** `structure.svd` sets it once: the word loading largest in
  size is positive. Nowhere else flips a sign. For rank above one, components are identified
  only up to rotation: interpret `loading_rotated`. The rotation weighs each retained component
  by its shrunk singular value, and a component whose shrunk value is zero keeps its plain
  loading: the retention rule can run past the true rank, and a noise axis must not turn the
  real one.
- **A double-centred matrix has rank at most `min(L-1, W-1)`.** Reporting one more component is
  a real and easy mistake.
- **`ddof=1`, spelled at the call site.** numpy defaults to 0.
- **Detection is not naming.** At the detection threshold `d*` the estimated loadings barely
  align with the true axis. `S` is sized with `design.seeds_to_name` (about 2.5 times `d*`).
- **Only neighbourhood consistency (`opc`) against component 1 is confirmatory.** That is the
  outline's one pre-specified test. Every other row in `naming` is exploratory and is labelled
  so, `opc` on a later component included.
- **A name needs the shuffle test as well.** The seed-split null asks whether an axis is
  noise. `naming.shuffle_test` asks whether the feature would line up by chance. Shuffle word
  families, never single words: with families of 10 correlated at 0.5, single words named an
  unrelated feature in 78% of arrays and families in 6%. Read `shuffle_p` on the confirmatory
  row and `best_of_all_p` on every other.
- **The learner side is bounded by `L`.** With 8 configurations or fewer every ordering is
  tried, and no p-value under one over their number exists: 1 in 24 for four. More seeds do
  not help. Vary each option on its own.
- **Stage 5b runs only when a component was retained.** With rank zero there is nothing to name
  and `naming` is written empty.
- **Thresholded checkpoints.** An acquisition point is known to within the checkpoint spacing. The
  pilot confirms rounding variance is under 5% of `sigma_word ** 2` on the grid the full array
  will train on. The pilot is scored on that grid, so that row is `rounding_share`;
  `rounding_share_thinned` is the grid half as dense. Halving the grid must also move
  acquisition points by a mean square, `thinning_rms ** 2`, under 5% of `sigma_word ** 2`.
  Words waver, so `thinning_ratio` sits well above 1, and it is not the bar.
- **Words: "acquisition point", and no other name for it. Never `onset`.**
