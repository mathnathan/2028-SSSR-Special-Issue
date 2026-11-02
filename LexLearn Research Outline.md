# LexLearn Research Outline

Oct 8, 2026 · @Nathan Crock

## Core claim

Seed-replicated simulated learners make the learner-by-word interaction H observable, which single-observation designs cannot do.

With one observation per learner-word cell, H and noise are confounded, so every reported interaction mixes the two in unknown proportion. Replicating each cell across random seeds measures the noise directly, so H is estimated against a known noise floor.

The paper earns H first (Stage 4), then tests whether it has low-rank structure (Stage 5a), and names that structure only if it exists (Stage 5b).

## Model and notation

Each observation is one learner's acquisition point for one word under one seed, decomposed additively:

```latex
A_{\theta w s} = \mu + \alpha_\theta + \beta_w + H_{\theta w} + \varepsilon_{\theta w s}
```

- θ = 1…L learner configurations (Stage 1), w = 1…W core words (Stage 1), s = 1…S seeds.
- A\_θws is the acquisition point (Stage 2). Word difficulty is the mean acquisition point, μ + β\_w.
- α, β, and every row and column of H sum to zero. H is the learner-specific, path-dependent part of difficulty.
- ε holds run-level shifts shared by all words in one training run, plus word-level noise with variance σ² that may correlate across related words (Stage 4).
- One observation per cell identifies only H + ε. Replication over seeds identifies the noise, which separates the two.

## Stage 0: Model introduction and credibility

BRIDGE is a transformer model of word naming that learns to pronounce printed words from exposure. Stage 1 varies its configuration options to create different learners.

**What it is.** A connectionist learner in the triangle-model tradition (Seidenberg and McClelland, 1989), implemented as a transformer. An orthographic encoder reads the letters, a mixing stack condenses them into a small global embedding, and a phonological decoder produces the pronunciation one phoneme at a time, seeing the printed word only through that embedding. BRIDGE also contains a phonological encoder, an orthographic decoder, and cross-attention joining the two encoders; the print-to-sound pathway used here never reaches them, so they are built but not trained. It learns spelling-sound regularities from data; no rules are programmed.

**Input and output.**

- Orthography enters through a letter-level tokenizer: each letter is one token, so words of any length share one representation.
- Phonology is a sequence of articulatory feature vectors, one per phoneme, coding properties such as voicing, place, and manner of articulation \[feature set per primer\].
- BRIDGE can take either modality as input or output. This study trains one pathway only: print in, sound out (o2p).
- The decoder outputs feature vectors, not phoneme labels, so each output is read as its nearest phoneme in articulatory feature space. Stage 2 builds word correctness and acquisition on this.

**Configuration options.** These are the knobs Stage 1 turns; each mirrors a source of variation among children \[confirm the option list against the primer\].

| Option | What it sets | Why vary it |
| --- | --- | --- |
| Capacity | Model depth: layers in the letter encoder and in the sound decoder | Mirrors individual differences in learning capacity |
| Exposure | Training vocabulary | Mirrors differences in print experience |

The training pathway is not a configuration either: every learner trains print to sound (o2p) only.

The learning schedule is not a configuration either: the learning rate, how it changes over training, and the batch size are the same for every learner, set once by a tuning study before the pilot. The plan: 32 words to an update, no weight decay and no warm-up, a rate that starts at 0.0005 and falls along half a cosine to 0.0001 over 2^23 examples, then holds there to the end of the run at 2^24 (Stage 2).

How often a word is presented is not a configuration either: every learner trains on one static list in which a word's number of copies is fixed by its frequency (Stage 1).

Presentation order is not a configuration either: the training list is reshuffled at random before every pass, so order is set by the seed.

The seed is not a configuration: it sets initialization and data order, and replicates of a configuration differ only in it. Dropout is drawn independently for every replicate (Stage 1). Every source of difference between two runs, chosen or not, is listed in 4.2.

**Credibility.** The companion paper \[cite\] (co-authored, same journal) validates BRIDGE against human data, including TOWRE word-acquisition order, while studying reading strategies. This paper cites that work rather than re-arguing it, and scopes its claims to BRIDGE learners.

## Stage 1: Learner configurations and word sets

Stage 1 is the experiment itself: which Stage 0 options vary across the L learners, what stays fixed, and which words every learner sees.

**Configurations.** Each θ is one combination of Stage 0 options, chosen to span the learner differences that could make difficulty path-dependent. Options not varied are held fixed, as are the core words and checkpoint grid. Within a configuration only the seed varies, which makes seeds exchangeable replicates of a cell, the assumption Stage 4 rests on.

The study's eight learners:

| Option | Levels | Why |
| --- | --- | --- |
| Encoder depth | 2 or 4 layers | Capacity on the print side |
| Decoder depth | 2 or 4 layers | Capacity on the sound side |
| Exposure | The core alone, or the core and all 4,174 background words | Print experience. It moves the core's trained neighbourhoods (5b). The two levels are 4,189 and 8,363 word families, the 27th and 79th percentile of children at the end of grade 2 |

Every shape reads at both levels, so the three options cross in full and no two only ever change together. Width (128), attention heads (4), the mixing layer (one) and the bottleneck between print and sound (4 vectors) are the same for all eight.

**Replicates.** The replicates of a configuration are trained several at a time, as one stack: every weight is held once per replicate, and each replicate has its own starting weights, its own word order and its own updates. Nothing passes from one replicate to another during training. One thing has a shared source: a stack has one random generator for dropout, seeded per stack, which deals every replicate its own independent masks. So that sharing a stack can never pass for a property of the learner, the replicates of each configuration are split evenly over two stacks, and Stage 4 sets the two stacks against each other (4.2). A run's record ends at that run's own end (Stage 2), whatever the rest of its stack is doing. A run whose training fails is never replaced by another seed: the schedule is retuned for every learner and all are trained again.

**Words.**

- Core set: a common core of words, drawn from the d-ELP, that every learner trains on and is tested on. The core words are the columns of A, so A is complete: no missing cells, and the analysis stays simple.
- Chosen for interpretability: the core spans the word features that could explain interaction structure (neighborhood consistency, frequency, length, regularity), so that if Stage 5a finds structure, Stage 5b has the variation to name it. Keep those features as uncorrelated as the vocabulary allows; correlated features cannot be told apart.
- Holdout set: a clean set of words disjoint from all training words, used to report how well a learner reads words it never trained on (Stage 2).
- Background words: extra training words that are never columns of A. They are one list, ranked by how many children's books each word appears in, with no word or word family shared with the core. A learner that has read more trains on the core and a longer stretch from the top of that list, so the training sets are nested and two learners with the same amount of reading train on the same words.
- Frequency: all learners train on one static list, the core words followed by the background words in rank order, in which a word appears round(log2(f + 2)) times, f being its frequency per million words in SUBTLEX-US. The rarest word appears once and each doubling of frequency adds a copy. The logarithm follows Seidenberg and McClelland (1989) \[check the citation\]. The count is fixed, not drawn: one pass shows every word exactly as often as it has copies, so after any number of passes every learner on the same words has met each word equally often, and no word can be missed.

## Stage 2: Acquisition outcome

Stage 2 defines how learning is read out: when a word is correct, when it is acquired, when a run ends, and how finely checkpoints must be spaced.

- Correct decoding: at a checkpoint, a word is correct when every output position decodes, by nearest phoneme (Stage 0), to its target: a 1:1 match, same length and every phoneme right. Nearest means most probable: a position is read as the phoneme whose features are jointly most probable under the output, and a tie counts as wrong. This reading does not change when every output is made sharper or flatter, so learners that differ only in how confident their outputs are cannot differ in a verdict.
- Teacher forcing: every checkpoint is scored as the learner is trained, with the decoder given the word's own true preceding phonemes, all positions in one pass. Two reasons. The outcome of the study is the acquisition point, and a word counts as correct only when every phoneme is right. Once one phoneme is wrong the word is already wrong, so feeding the learner's own wrong phoneme back into the decoder changes nothing the study measures. And free generation has no fixed end: it runs until the learner produces an end mark, if it ever does, whereas a teacher-forced pass scores exactly the word's own positions.
- Acquisition: the word's acquisition point, the point in training at which the learner knows the word. It is the mean of the word's whole right-or-wrong curve, in doublings of examples seen: the first checkpoint, plus the area above the curve from there to the end of the run. A word that changes verdict once lands midway between its last wrong checkpoint and its first right one, and every later wrong checkpoint moves the point later by its own width. There is no stability window: a word has a point once it has been read right at one checkpoint. This is A\_θws. Word difficulty is its mean over learners and seeds, μ + β\_w. The measure was set against five other readings of the same records in a rehearsal of 56 full-length runs (7 learners by 8 seeds). It was one of two that gave every core word a point in every run. It repeated best across seeds on both clocks: 0.89 and 0.85, against 0.83 and 0.73 for the mean of the first three right checkpoints. And one late wrong checkpoint moved it by a sixteenth of a doubling, where it deleted a point that was required to stay right. It measures when a word is settled, not when it is first read.
- Acquisition level: the same moment on the learner's own clock. It is the share of the core words a run had already acquired when it acquired this one: the word's rank among that run's acquisition points, divided by W. It uses only the order in which a run acquires its words, so it does not change when that run's training clock is stretched or squeezed. It is computed afterwards from the same checkpoint records; nothing in training changes. Stage 4 analyzes H on both clocks (4.4).
- How a run ends: every run trains the same plan. The learning rate falls over 2^23 examples and then holds at its floor to 2^24, where the run ends. A run trains on at the floor past that point only while some core word has never been read right, so A has no holes. Never drop a run with a word still unread: such runs are not a random sample, they are the hard, unlucky ones, so dropping them is survivorship bias that deletes the high end of the noise distribution, biases cell means toward easy outcomes and shrinks the very noise floor the method depends on. One length for all, because a word that is still wavering at the end of a run has a point that depends on where the run ends: between 2^23 and 2^24 it moved for about 9 words a run in the rehearsal. Holdout accuracy is reported over the last doubling and gates nothing. In the rehearsal it had stopped rising at the floor, but on 500 words it swings by 0.025 from one checkpoint to the next, more than any plateau test of single checkpoints can allow. A rule that asks every core word to stay right through a stability window cannot be met: 0 of 88 rehearsal runs passed it, because at the floor about 1.5 settled words a run are still wrong at a single checkpoint in every doubling.
- Checkpoint resolution: an acquisition point is known only to within the checkpoint spacing Δ, which adds rounding error of variance about Δ²/12. Space checkpoints so that this is a small fraction of the seed variance σ² (under 5%, say), and confirm on a pilot that halving Δ leaves acquisition points unchanged beyond rounding. Because the analysis also uses log acquisition points (4.4), log-spaced checkpoints keep the resolution constant on that scale. The study scores 128 checkpoints a doubling: the sparsest grid at which a dense-checkpoint test on the pilot's own stacks put the grid's own noise under 5% of σ². That noise is larger than Δ²/12, because a word that wavers moves its point with every checkpoint it is wrong at. The pilot rerun confirms it on the study's own learners.

## Stage 3: Simulation design

Run the full crossed array, L configurations × W words × S seeds, with the detection threshold setting the least that S may be.

S is the power knob, since noise in each cell mean scales as σ/√S. Under independent noise, a rank-one component of H with singular value d is detectable only above d\*. Solve for S from the smallest d of interest and a pilot estimate of σ:

```latex
d^{*} = \frac{\sigma}{\sqrt{S}}\big[(L-1)(W-1)\big]^{1/4}
\quad\Longrightarrow\quad
S \ge \frac{\sigma^{2}\sqrt{(L-1)(W-1)}}{d^{2}}
```

Detection is not interpretation. Near d\*, estimated loadings align weakly with the true axis (quick simulation, L = 20, W = 200: cosine about 0.3 at d\*, 0.8 at 2.5 d\*). Size S for the d you need to name, then confirm on pilot runs against the seed-split null (Stage 4).

That S is a floor, not a target. A further seed only lowers the noise in each cell mean, so the pilot fixes the least S that will show the effects above the noise, and the study then runs the larger of that floor and what the hardware trains in the time given to it. The time given is one day on one GPU, and the aim is a reliability of the learner-by-word pattern of 0.95 on every look (log2, raw and level), because the acquisition point is the study's central observation.

The pilot is then run again on the study's own eight learners and checkpoint grid, at 24 seeds. Its runs are the full array's first 24 seeds, so none of its card time is lost. It is sized to name the first component only: the method is tried on it, and fixed, before more seeds train.

L is the power knob for the learner side. Stage 5b relates learner loadings to configuration options across only L configurations, and more seeds cannot add to that. In simulation with four options and loadings known exactly, an option correlated 0.8 with the axis was found in 38% of arrays at L = 6, 81% at L = 10, and nearly always at L = 20. Vary each option on its own, so that no two options only ever change together.

## Stage 4: Variance accounting (centerpiece)

This stage earns H: it estimates the interaction, measures how much of it is noise, and rules out structure that only mimics interaction.

### 4.1 Decomposition

Average over seeds, then double-center the cell means; row and column means give α̂ and β̂. No distributional model is needed.

```latex
\hat H_{\theta w} = \bar A_{\theta w} - \bar A_{\theta\cdot} - \bar A_{\cdot w} + \bar A_{\cdot\cdot}
```

Ĥ is unbiased for H. Under independent noise, its expected noise energy is (L−1)(W−1)σ²/S.

### 4.2 Noise: where it comes from, and the exact null from seed splits

The method rests on one promise: two runs of the same cell differ only through randomness the design put there. This section names every source of run-to-run difference that was considered, says which are absent, which were measured and which are drawn on purpose, and then builds the null from the last kind.

**Sources considered and set aside.** None of these adds noise in this study. Each is named so that its absence is a stated fact and not an assumption.

| Source | Status | Why |
| --- | --- | --- |
| Which examples a learner sees, as distinct from their order | Absent | Every learner trains on one static list in which each word has a fixed number of copies (Stage 1), and every pass shows the whole list. Nothing is subsampled, resampled or scheduled. Only the order is drawn. |
| Augmentation or random preprocessing | Absent | A word's letters and its phoneme features are a fixed encoding. Nothing perturbs an input. |
| Random elements in the architecture other than dropout | Absent | Dropout is the only random operation in a training step. BRIDGE has no stochastic depth and no sampling layer. Its sampling code belongs to free generation, which this study never calls (Stage 2). |
| Sampled targets or negatives | Absent | The loss is the cross entropy of every articulatory feature at every phoneme position of every word in the batch. No target is sampled. |
| Randomness inside the optimizer | Absent | AdamW is a fixed function of the gradients it is given. No gradient noise, no weight averaging, no sampled penalty. Weight decay is zero. |
| Randomness in scoring | Absent | A checkpoint is scored with dropout off and read by the most probable phoneme (Stage 2): a fixed function of the weights. |
| Reduced precision | Absent | Training and scoring run in 32-bit floating point throughout, with no half precision and no TF32. Lower precision would not be a new source; it would amplify the rounding sources below. |
| More than one GPU | Absent | One card, one stack at a time. Nothing is summed across devices. |
| A kernel chosen by timing it | Present, harmless | The model has no convolution and cuDNN benchmarking is off. Compiled training does pick kernel settings by timing them: two compilations chose different settings for 18 to 23 of 62 kernels. With deterministic algorithms on (below), both gave the same weights to the last bit. |
| Memory errors, hardware random numbers, scheduling | Dismissed | The machine's memory is not error-correcting. Such errors are rare enough to ignore, and because a run repeats exactly, a suspect run can be trained again and compared bit for bit. Every generator is a seeded pseudo-random one. The operating system decides when a step runs, not what it computes: runs repeated bit for bit under different loads and priorities. |

**Two sources that are present and bounded.**

- Batched arithmetic. The replicates of a configuration train as one stack (Stage 1), and a stacked kernel adds its terms in another order than the same kernel run once per replicate. That changes rounding and nothing else. On a tiny test learner on the CPU, with dropout off, a replicate trained in a stack tracked the same run trained alone to within rounding (largest gap in the loss 1.8e-07 over 20 updates). With dropout on, over 24 seeds of that learner, stacked and unstacked runs differed in acquisition point by −0.001 and +0.004 doublings on average (stacks of 4 and of 24), with standard errors of 0.018 and 0.015. Every run of the study trains in a stack of the same size, so no replicate is treated differently, and the stack split below tests whether a stack leaves anything in common.
- The machine itself. "Repeats exactly" is a statement about one card, one build of the libraries and one count of CPU threads. Each run records all three. On another machine the same seeds give another draw from the same distribution, not the same numbers.

**The order of additions on the GPU, measured.** Floating-point addition depends on the order of its terms, some GPU kernels do not fix that order, and training amplifies a difference in the last bit into a different run. It is the one hardware source large enough to matter, so it was measured on the study's card (13 October 2026), with all three seeds frozen: the same starting weights, the same word order, the same dropout seed.

*Magnitude.* One cell was trained again and again: the small learner, eight seeds in one stack, to 2^21 examples, by which 99% of its core words had been read right at three checkpoints. Three ways of training it were compared.

- Plain training (no `torch.compile`), default settings, twice. The two runs gave the same verdict for every word at every checkpoint: 0 of 9,690,624 verdicts differed. In separate tests the weights matched to the last bit after 2,000 updates, for the small learner and for the largest pilot learner, in stacks of 12 and of 24. As plain training runs on this card, the card adds no noise at all.
- Compiled training (`torch.compile`), default settings, four times. The runs disagreed. Two of them differed on 5.0% of their verdicts. Across the four, an acquisition point had a variance of 0.039 squared doublings (a standard deviation of 0.20 doublings), against 0.141 across seeds (0.38 doublings). That is 28% of the seed noise, with a 95% interval over words of 27% to 29%. The share grows with how late a word is learned, from 10% for the earliest words to 57% for the latest, because a difference in the last bit needs time to grow. It is far more than rounding, and less than a fresh draw of the dropout masks, which redraws about three quarters of the seed noise.
- Compiled training with PyTorch's deterministic algorithms switched on, twice. The two runs agreed on every verdict: 0 of 9,690,624 differed. Weights matched to the last bit after 2,000 updates, even across two separate compilations. The switch pins the arithmetic without changing the learner: a run with it on sits as far from a run with it off (0.037 to 0.040 squared doublings) as two runs with it off sit from each other (0.037 to 0.041).

Compiling changed neither the mean nor the spread of acquisition points. Over four pairs of runs with the same seeds, compiled minus plain was −0.005 doublings, with a standard error of 0.014. Across the eight seeds, the variance of an acquisition point was 0.117 to 0.157 in four compiled runs with different dropout seeds and 0.128 to 0.141 in five plain ones. A compiled run is still a different draw from a plain run with the same seeds, so every run of the study, the pilot included, is trained one way.

*Cost.* Milliseconds per update for a stack of 12 at batch 32, alone on the card. Each figure is the median of 12 blocks of 200 updates over two processes, with the settings interleaved.

| Training | Switch off | Switch on | Cost of the switch |
| --- | --- | --- | --- |
| Small learner, plain | 22.3 | 23.0 | 3.1% |
| Small learner, compiled | 8.7 | 9.0 | 3.5% |
| Largest pilot learner, plain | 39.3 | 41.0 | 4.2% |
| Largest pilot learner, compiled | 15.4 | 15.9 | 3.2% |

The switch costs 3 to 4% of an update, about the spread between two processes under one setting. Under it plain training gives the same bits as without it.

*Stance.* The rule was set before the measurement. A hardware source worth a few percent of the seed noise may be left in and counted as noise. One worth a meaningful share is removed if the price is modest. Left in, this source would be worth about a quarter of the seed noise in compiled training, and removing it costs 3 to 4%. So the study trains with deterministic algorithms on. A frozen seed then means the same run, verdict for verdict, and the only randomness in ε is the three sources below.

Compiling makes an update about 2.5 times faster at this stack size, repeats exactly under the switch, and leaves the distribution of acquisition points as it was. So every run of the study trains compiled on the card, with the switch on, and each run's record says whether it was compiled. A compiled run and a plain run from the same seeds are two draws from one distribution, not the same run.

Conditions: an RTX 5080, torch 2.13.0 with CUDA 13.0, 32-bit floats, BRIDGE at commit 32b66a45. The switch is `torch.use_deterministic_algorithms(True)` with `CUBLAS_WORKSPACE_CONFIG=:4096:8`, set before anything is built. The magnitude runs used the stacked trainer of the overnight rehearsal; the cost and the bit-for-bit tests used the study's own stacked engine.

**The three sources drawn on purpose.** What remains is the randomness the design chooses. It comes from three seeds, and ε is the sum of what they do to an acquisition point.

- Starting weights. A replicate's weights are initialized from its own seed.
- Word order. Before every pass the static list is shuffled from the replicate's own generator. Order is the only thing drawn about the data.
- Dropout. At each of the learner's dropout sites (24 in the small learner), one activation in ten is silenced at random on every update. A stack has one generator for this, seeded per stack, which deals every replicate its own masks (Stage 1). The masks of two replicates in a stack are independent: at fixed weights and one shared batch, the correlation between two replicates' losses over 20,000 mask draws was −0.0007, with a standard error of 0.0013.

Every seed is a hash of the configuration's name, the kind of seed and an index, so no two runs share one, and a design in which two would is refused. The analysis never separates the three sources. σ² is their joint variance within a cell, and averaging over S seeds averages over all three at once. Measured in the cell above: redrawing the dropout masks alone, with starting weights and word order held, moved an acquisition point with 73% of the variance that redrawing all three does (0.099 against 0.136 squared doublings, ten pairs of plain runs). Dropout is the largest of the three.

**The seed-split null.** For each learner on its own, shuffle its S seeds, average the first S/2 into Ā¹ and the other S/2 into Ā², and take D = (Ā¹ − Ā²)/2. Stack the learners' rows of D and double-center. The result is one null matrix N: one draw of the noise that sits in Ĥ, with no H in it.

- The signal cancels exactly. Both halves hold the same μ + α + β + H, so D is noise alone, however large H is.
- The remainder carries the noise covariance of Ĥ: unequal cell variances, run-level shifts, and correlation between related words within a run all arrive in N as they arrive in Ĥ.
- The halves must be equal, because only equal halves give N the variance of Ĥ. With a seeds on one side and b on the other, a cell of D has noise variance σ²(1/a + 1/b)/4. That equals σ²/S, the noise variance of a cell mean, only when a = b = S/2. Two seeds against the other 22 would give a null 3.3 times too noisy at S = 24, and a bar read from it would hide real structure. When S is odd, one seed sits out and D is rescaled to compensate.
- Every seed is used evenly. A shuffle puts each seed in either half with equal chance, so every even split is equally likely and no seed weighs more than another.
- Each learner is split on its own, because seed 3 of one learner shares nothing with seed 3 of another.
- How many splits exist. One learner's S seeds can be cut into two equal halves in C(S, S/2)/2 ways: 3 for S = 4, 35 for S = 8, 462 for S = 12, and 1,352,078 for S = 24. This is not the number of pairs of seeds, C(S, 2), which is 276 at S = 24. The learners are split independently, so eight learners at 24 seeds have about 1.4 × 10^51 distinct null matrices. They cannot be listed, and need not be. The study draws 1,000 at random and uses the same 1,000 for the interaction energy (4.3), for every singular value (5a) and for every feature (5b), so every threshold is judged against the same noise.
- A limit. The draws are not independent of each other, since all are cut from the same S seeds. Their mean energy is exact, but with few seeds their spread is too narrow: in simulation, a 95th-percentile bar read from them passed pure noise in about 12% of arrays at S = 4, 9% at S = 6 and 6% at S = 24.

**The null's spectrum.** Take the singular values of every null matrix. Over the 1,000 draws, the k-th singular value forms a histogram: what the k-th largest component of a matrix of this design looks like when it holds nothing but the study's own noise. Ĥ's k-th singular value is judged against the k-th histogram (5a), and the squared singular values of one draw sum to that draw's energy (4.3).

**The stack split.** One split is special. Each configuration's seeds sit in two stacks (Stage 1), and a random split puts seeds of both stacks in each half, so noise common to a stack would largely cancel and go unseen. The stack split, one stack against the other, keeps it whole: its remainder carries the noise of the seed means in full, whatever a stack may have added. It is computed beside the random splits, on both scales, and judged by its p-value: the share of the random splits whose energy is at least its own, the stack split counted among them. With exchangeable seeds this p is exact. If it is above 0.05 on both scales, stacking has left no mark and the random splits govern. If it is 0.05 or below on either scale, stacking has left a mark, and the design changes before the full array: more and smaller stacks for each learner, so that the splits that keep every stack whole are many enough to serve as the null. The pilot (Stage 3) is where such a mark would first show.

**This null governs.** Independent-noise formulas are references only. Related words such as orthographic neighbors plausibly co-fluctuate within a run, which an independent-noise threshold reads as structure. In a check with clustered noise and no true H, the Marchenko-Pastur edge passed one spurious component and the seed-split null passed none.

### 4.3 How much of H is real

The headline number is the reliability of H, the share of observed interaction energy that is true interaction:

```latex
\hat\rho = 1 - \frac{\operatorname{mean}\lVert N\rVert_F^{2}}{\lVert \hat H\rVert_F^{2}} \approx 1 - \frac{1}{F}
```

N is a seed-split null matrix. F is the classical two-way interaction F, kept as the familiar reference; it needs the run-adjusted error term (word × seed within learner), and its p-value assumes independent noise. Pooled within-cell variance includes run shifts that row-centering removes from Ĥ; with moderate run effects it overstated the noise energy by 70% in simulation.

### 4.4 Structure that mimics interaction

- Scale: acquisition points are positive and skewed. Double-centering is a subtraction, so it cleanly removes only main effects that combined by addition; it is blind to the scale of the data. A purely multiplicative speed times difficulty process therefore creates a dominant rank-one "interaction" on the raw scale, aligned with alpha-hat and beta-hat (Tukey non-additivity). In simulation it sat about 7.5 times above the null, its loadings correlated 1.00 with the main effects, and it vanished on the log scale, since the log turns the product back into a sum that centering absorbs. But the symmetry is exact and must be stated plainly in the manuscript: neither scale is superior. If the true process is additive, taking logs distorts it into a sum-inside-a-log that centering cannot fully remove, fabricating spurious structure in H the mirror image of the raw-scale artifact. Each scale can inject structure into the leftover interaction matrix that the other does not; they are two different looks at the same data, and the correct scale is itself an empirical question. Analyze both and report both, treat a component as trustworthy when it is invariant across the scale choice, and treat any component aligned with alpha-hat or beta-hat (raw) as a scale artifact until shown otherwise.
- Pace: a larger model or a larger training vocabulary takes longer to learn. A lag that is the same for every word is harmless: on the log scale it adds one constant to all of a learner's acquisition points, and row-centering removes it. A lag that differs across words is not. A learner that starts late and then catches up delays its early words more than its late ones, and that leaves a component in H that is aligned with beta-hat and is a property of the learner's learning curve, not of any particular word. The acquisition level (Stage 2) is immune to this, because it keeps only the order in which a run acquires words. It has its own weakness: a noisier learner has a more scrambled order, which in simulation inflated the interaction by 10 to 15% with nothing planted. Each clock catches what the other misses, so analyze H on both the examples clock (acquisition points) and the level clock (acquisition levels), treat a component as trustworthy when it appears on both, and treat a component that appears on the examples clock alone and is aligned with beta-hat as pace until shown otherwise. In a depth pilot (four learners, three seeds) the effect of a deeper encoder repeated across seeds at 0.56 on the examples clock and at 0.25 on the level clock, and on the examples clock it correlated −0.76 with how late a word is acquired on average; the effect of a deeper decoder was the same on both, 0.16 and 0.15.
- Holes: none by construction, since a run ends only when every core word has been read right (Stage 2).
- Exchangeability: nothing but the seed changes between replicates (Stage 1). This is the one assumption the seed-split null cannot rescue, because the null is built from the same seeds and inherits whatever they contain. What it needs is that the seeds are independent draws, not that they are alike. Seeds may fall into distinct regimes, such as a good basin and a bad one, or each run may carry a pattern over words of its own. As long as each seed lands where it does independently of the others, that is ordinary noise: a cell mean of S seeds still has error variance sigma-squared over S, with the regime inside sigma, and the seed-split null still measures it. In simulation, a two-regime pattern drawn for each seed on its own, taking 30% of the noise variance, left the null's mean energy at 0.99 of the true error energy (standard error 0.01; 400 arrays of 4 learners by 400 words by 24 seeds). The pilot found such patterns in every learner: a run's departures over words replicate across disjoint halves of the words, at an agreement of 0.73 to 0.996 against about 0.4 by chance, and take 1 to 10% of the seed noise. They need no correction. What breaks the null is a regime that a group of seeds shares. The effective number of replicates then falls toward the number of groups, the sigma-squared-over-S scaling is too optimistic, and reliability and detection thresholds read overconfident: with the same pattern shared by the 12 seeds of a stack, the null read the noise five times too low. By design the only thing seeds share is the stack they train in, a process and a dropout generator. The stack split (4.2) is the check that this sharing left nothing in common, and it caught the shared pattern in 95% of those simulated arrays.

### 4.5 Mixed model, held in reserve

If cells are missing, seed counts are unequal, or reviewers want variance components with intervals, fit the crossed model (learner, word, learner × word, run within learner, residual) by REML or as a Bayesian hierarchical model with proper, weakly informative priors on the variances. In the balanced case its variance estimates match the moment estimates above.

### 4.6 H and e as explicit objects

Both exist as matrices: the noise is recovered from the replicates, and H is estimated with known error.

- e: each replicate's deviation from its cell mean, A\_θws − Ā\_θw, recovers that run's noise draw up to the cell's average noise ē\_θw.
- H: Ĥ = H + ē (ē double-centered), so the only noise left with H is that seed average, of known size σ²/S per cell (4.3).
- Denoised H: H̃ = ρ̂·Ĥ entrywise (the mixed model's best linear unbiased predictor) if 5a finds no structure, or the shrunken low-rank estimate from 5a if it does.
- Exactness: the separation is exact except for ē, which is known in size, testable by seed splits, and shrinks as 1/S.

## Stage 5a: Structure in H

Test whether H has low-rank structure, and how many dimensions, before naming anything.

- SVD: Ĥ = Σ σ\_k u\_k v\_kᵀ, with u\_k learner loadings and v\_k word loadings. The squared singular values sum to ‖Ĥ‖²\_F, so 4.3 is the total of this spectrum and 5a splits it into components.
- Retention: keep components in order while σ\_k exceeds the 95th percentile of the k-th singular value across seed-split nulls, stopping at the first that fails (parallel analysis with an exact null). Report the effective rank r and each component's share of the true interaction energy. The Marchenko-Pastur edge (σ̂/√S)(√(L−1) + √(W−1)), with σ̂ from the run-adjusted error term, is the analytic reference.
- Why spectral: an omnibus F spreads a low-rank signal over (L−1)(W−1) degrees of freedom. In simulation, a rank-one H at 1.5 d\* was detected 90% of the time spectrally versus 47% by the omnibus F.
- Stability: retained u\_k and v\_k must replicate between disjoint seed halves.
- Denoised H: if r ≥ 1, H̃ keeps the retained components with singular values shrunk for noise (e.g., Gavish and Donoho, 2017), and the residual Ĥ − H̃ must match the seed-split null. After 5a, H̃ and the residual are separate, explicit matrices.
- Identification: r = 1 fixes the axis up to sign; for r > 1, components are defined only up to rotation, so rotate (e.g., varimax) before interpreting.
- NMF: Ĥ is signed by construction, so NMF does not apply to it directly; at most it is a secondary parts-based view of the uncentered cell means.
- Each outcome is reportable: real but high-dimensional interaction (high ρ̂, r = 0) and mostly-noise interaction (low ρ̂) are findings too.

## Stage 5b: Naming the structure

Run only if r ≥ 1: a retained axis gets a name when word and learner properties explain its loadings.

- Word side: regress v\_k on word features, e.g. neighborhood consistency, neighborhood density, frequency, length, regularity \[feature set per primer\]. Learner side: relate u\_k to configuration parameters. Together they say which learners are sensitive to which word property.
- Neighborhoods: consistency and density are measured over the words one letter edit away, as published, and recorded again at two and three edits, because many long words have one neighbor or none at one edit. Each is taken twice: over the whole lexicon, and over the words a learner actually trained on. The second differs by learner whenever training vocabularies differ, so it is the word property the exposure option moves.
- Confirmatory: neighborhood consistency is pre-specified. Test it by its alignment with v₁ and by the energy of Ĥ projected onto the centered feature vector, against the same statistic on seed-split nulls. Other features are exploratory.
- Chance alignment: the seed-split null asks whether an axis is noise. It does not ask whether an unrelated feature would line up with the axis anyway, so a name must also pass a shuffle test. Word families (words that share their roots) are dealt out at random against the feature table, and the share of deals that align at least as well is the p-value. Families, not single words, because words of one family share their features: in simulation, shuffling single words named an unrelated feature in 78% of arrays, shuffling families in 6%. The learner side is tested the same way by shuffling configurations.
- Exploratory features are judged against the best of all of them: in each shuffle the bar is the largest alignment any exploratory feature reached. Taking the best-looking of 12 unrelated features at its own p-value named something in 42% of arrays; against the best of all, 6%. Every feature added raises the bar for the others.
- Not difficulty in disguise: neighborhood measures correlate with difficulty, so the axis must carry information beyond β̂, survive the log-scale analysis, and appear on the level clock (4.4).
- Uncertainty: propagate seed variability into the loadings (split halves or seed bootstrap) before regressing; near threshold, loadings are attenuated and feature effects understated.
- Causal follow-up: manipulate the candidate feature directly, e.g. word sets differing in neighborhood consistency with other features matched. A predicted shift in the loadings upgrades the name from correlational to causal within the model.

## Discussion

The claim is conditional: H is observable for BRIDGE learners, and the method transfers to learners with comparable statistical-learning dynamics to the degree BRIDGE captures them.

- Credibility rests on the companion paper \[cite\]; this paper does not re-validate the model.
- Value: the simulation turns H into a sharp, falsifiable prediction (rank, axis, named feature) that is cheap to test in children. The model sharpens hypotheses; it is not evidence about children.
- Test in children: one observation per child-word cell cannot separate H from noise, but the simulation's word axis crossed with a child covariate (standing in for configuration parameters) is a single-degree-of-freedom interaction contrast, testable Tukey-style with the remaining interaction as error.
- Limitations: one model family, a sampled rather than exhaustive configuration space, and the scale choices of 4.4 and the run-length choice of Stage 2.

## Paper scaffold

The paper follows the stages, with Section 6, earning H, as the centerpiece.

| Paper section | Outline source | Narrative beat |
| --- | --- | --- |
| 1. Introduction | Core claim | Path dependence matters for instruction, but H has been confounded with noise; seed replication makes it observable. |
| 2. The learner | Stage 0 | What BRIDGE is: letter tokens and articulatory feature vectors, nearest-phoneme readout, configuration options; fidelity via the companion paper. |
| 3. The experiment | Stage 1 | Configurations varied and why; a common core of words makes A complete; holdout set. |
| 4. How the learners learned | Stage 2 | Correct decoding under teacher forcing and why, acquisition point, how a run ends, checkpoint resolution. |
| 5. Design | Stage 3 | Crossed L × W × S array, with S no lower than the detection threshold asks. |
| 6. Earning H | Stage 4 | Where the noise comes from, decomposition, exact seed-split null, reliability ρ̂, explicit H̃ and e, scale artifact ruled out. |
| 7. Structure of H | Stage 5a | Effective rank, stable components, denoised H̃; every outcome reportable. |
| 8. What the structure means | Stage 5b | Confirmatory neighborhood test, learner side, causal follow-up. |
| 9. Discussion | Discussion | Conditional scope, model as hypothesis-sharpener, test in children. |

## Open items

Pull these from the primer, the repo, and the companion paper before drafting.

- [ ] Companion paper citation and the one-sentence division of labor
- [ ] Notation aligned with the primer (α\_θ, β\_w used here)
- [ ] BRIDGE option list and articulatory feature set, checked against the primer
- [x] Configuration table: options varied, levels, rationale (Stage 1); what the seed controls (Stage 0)
- [ ] Core and holdout word lists from the d-ELP, with feature coverage
- [x] Phoneme-distance metric and decision rule: the most probable phoneme (Stage 2)
- [x] How a run ends: one plan for every run, 2^23 examples of decline and a floor held to 2^24 (Stage 2)
- [x] Checkpoint spacing: 128 a doubling (Stage 2); the pilot rerun confirms it
- [x] Acquisition point: the mean of the word's whole right-or-wrong curve, with no stability window. Every core word has one: no gaps in A (Stage 2)
- [ ] Pilot runs: estimate σ, then fix L, W, and the floor on S from the detection threshold; S is that floor or what the hardware trains in the time given, whichever is larger
- [x] Noise audit: every source of run-to-run difference named, and the GPU's arithmetic measured (4.2)
- [x] Deterministic training: on (4.2)
- [x] Compiled training: on the card, with deterministic algorithms on (4.2)
- [ ] Neighborhood consistency definition and the rest of the feature set
- [ ] Validation datasets cited in the companion paper (TOWRE and others)
- [ ] Target journal and length limits

## Handoff to the coding agent (DELETE before drafting the manuscript)

These are implementation instructions for refactoring the repo around this experimental design, not part of the paper. Remove this whole section once the refactor is done.

**Do the pilot before the full array.** Do not launch the full L x W x S run until a pilot has fixed sigma. The pilot: a handful of learner configurations, the full core word set, and 20 to 30 seeds per cell. It has three jobs, in order of importance:

1. Estimate sigma, the seed-to-seed standard deviation of the acquisition point within a single cell. This is the one number that sets the seed budget; everything downstream depends on it.
2. Check exchangeability of the seeds. The null needs the seeds to be independent draws (4.4), and by design the one thing seeds share is the stack they train in. Train each pilot configuration in two stacks and compare the stack split with the random seed splits (4.2): the pilot is where a mark left by stacking would first show.
3. Validate checkpoint resolution. Confirm the rounding variance Delta-squared over 12 is under \~5% of sigma-squared, and that halving Delta leaves acquisition points unchanged beyond rounding. Use log-spaced checkpoints so resolution is constant on the log scale.

**Then size S for naming, not detection.** From the pilot sigma and the smallest interaction singular value d you want to name, detection needs S >= sigma-squared \* sqrt((L-1)(W-1)) / d-squared. Naming the structure (accurate loading vectors) needs the component at roughly 2.5 d\*, i.e. about 2.5-squared \~ 6x the detection seed count. Size S to the naming requirement. As a rough anchor, L\~20, W\~200, d\~sigma gives detection S\~62 and naming S\~370 per cell; d\~2 sigma gives \~16 and \~95. Report the chosen S and the d it resolves.

**Every run trains the same plan.** The rate falls over 2^23 examples and holds at its floor to 2^24, where the run ends. A run trains on at the floor only while a core word has never been read right. Never drop such a run (survivorship bias on the noise floor); give it more training instead. Record every checkpoint's verdicts in run history, and count the words that were read right and later wrong.

**Train compiled, with deterministic algorithms on (4.2).** Set `torch.use_deterministic_algorithms(True)` and `CUBLAS_WORKSPACE_CONFIG=:4096:8` before anything is built, in every process that trains or scores. On the card, compile the update (`torch.compile`). Write both settings into each run's record. Keep one check in the pilot: a stack trained twice leaves identical records.

**Analysis runs on both raw and log acquisition points.** Double-centering is scale-blind; raw and log can each fabricate structure in H (multiplicative main effects on raw, additive-distorted-by-log on log). Trust components invariant across the scale choice. The seed-split null governs all thresholds; independent-noise formulas (Marchenko-Pastur) are references only.
