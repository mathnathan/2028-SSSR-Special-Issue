# What explains the learner-by-word interaction? A record of the exploratory analysis of 20 December 2026

This document records one day's exploratory analysis, so that any part of it can be reported
later without the conversation that produced it. It began with a doubt about the third research
question: spelling–sound consistency accounts for 6% of the first dimension, and a reader may
fairly ask why that deserves a place in the paper. The analysis that followed changed the
question from "does consistency explain the interaction?" to "what does?".

**Status of every number here.** All of it is exploratory. The numbers come from scratch scripts
in `probes/rq3_joint_check/`, which the project's rules keep out of the manuscript. Before any
figure is printed it must be produced by the project's own analysis, and section 11 says what
that would take. Each script wrote its predictions into its output before it computed anything,
and section 12 lists every file.

**Conditions common to all runs.** The eight learners, 6,309 core words and 48 training runs of
the final array. Analysis tables made at commit `3cce0f0` from a clean tree, the word table at
`2a1aaee`. Scripts run at commit `7ce518b` on one processor with four threads, in double
precision. "Held out" always means that whole morphological families were held out, in five
folds, so that no word was predicted from a relative.

---

## 1. The short version

The interaction is small, highly reliable, and organised by the three ways the learners differ.
That much the paper already says. The new result is about the word side of each dimension, the
score that says how far a word is relatively harder for one kind of learner than another.

1. **Consistency is a small part of the answer.** It correlates .25 with the first dimension on
   the acquisition point, which is 6% of the variance.
2. **Nothing else in common use does much better.** We assembled 256 word characteristics, 172
   of them the standard ones of reading research. Under a fit that allows curved relations and
   combinations, the 172 account for 82% of overall word difficulty. They account for 30%, 17%
   and 19% of the three dimensions on the relative acquisition point. No single characteristic
   correlates above .25 with any dimension there.
3. **The unexplained part is not an accident.** Morphological relatives stand alike on every
   dimension (intraclass correlations of .51, .45 and .45), and a word's score can be predicted
   from the ten words most like it in spelling and sound (r of .48, .38 and .40). The learners
   know nothing of meaning, so this resemblance can only come from letters and sounds.
4. **The analysis is not hiding the explanation.** The three design factors hold 94% of the
   interaction, the same as the three retained dimensions. A total that no rotation can change
   gives the same answer, .24.
5. **The measure blends two things that behave differently.** The acquisition point adds the
   first correct reading of a word to the time the word was later read wrongly. For the effect
   of background words, the standard characteristics explain 48% of the pattern in first correct
   reading and 10% of the pattern in later misreading.

The sentence this supports: *the word characteristics that account for four fifths of overall
word difficulty account for between a sixth and a third of the learner-by-word interaction, and
the interaction is nonetheless lawful in spelling and sound.*

---

## 2. Facts about the array that the rest relies on

| | Dimension 1 | Dimension 2 | Dimension 3 |
|---|---|---|---|
| **Relative acquisition point** (`level`) | | | |
| Design factor it follows (correlation with learner weights) | background words (1.00) | encoder layers (.96) | decoder layers (.96) |
| Share of interaction variance | 58% | 26% | 13% |
| Agreement of word scores between halves of the runs | .98 | .95 | .90 |
| **Acquisition point** (`log2`) | | | |
| Design factors it follows | background words (.81) and encoder layers (.58) | encoder layers (.78) and background words (.58) | decoder layers (.95) |
| Share of interaction variance | 55% | 34% | 9% |
| Agreement of word scores between halves | .98 | .97 | .92 |
| Correlation of word scores with overall word difficulty | .64 | .44 | .07 |

Two consequences matter throughout.

**The relative acquisition point is the cleaner measure for this question.** On the acquisition
point, the first two dimensions divide two design factors between them, and their word scores
overlap heavily with overall word difficulty. On the relative acquisition point each dimension
follows one design factor and overall word difficulty plays no part (correlations under .03).
A learner that speeds up or slows down keeps its words in the same order, so the relative
measure is also untouched by a learner's overall rate of acquisition or by the learning
schedule.

**Sign convention.** In sections 5 to 9, word scores are oriented so that a positive score means
the word is relatively harder for learners trained with background words (dimension 1), with
four encoder layers (dimension 2), or with four decoder layers (dimension 3).

---

## 3. Where the question started: consistency and the four characteristics

The paper's confirmatory test is the correlation between spelling–sound consistency (OPC, the
mean sound distance from a word to its spelling neighbors) and the word scores of the first
dimension. On the acquisition point it is .249, or 6% of the variance. Three weaknesses were
already known from the review of 14 December (`SSR_review.html`, items RESULTS-14, RESULTS-32
and RESULTS-23).

- With overall word difficulty removed, .122 remains, but a dimension built with no relation to
  consistency gives .15 after the same step. The partial correlation cannot be interpreted.
- On the relative acquisition point the correlation is .10, and the test there passes whether
  or not a relation was built in, so its p values are uninformative.
- No exploratory characteristic passes both tests for the same dimension on both measures.

The first step today was to ask how much the paper's four characteristics (consistency,
number of neighbors, frequency, length) explain together.

| R² on the four characteristics | Dimension 1 | Dimension 2 | Dimension 3 |
|---|---|---|---|
| Acquisition point | .150 | .146 | .005 |
| Acquisition point, without consistency | .089 | .138 | .003 |
| Relative acquisition point | .068 | .013 | .017 |
| Relative acquisition point, without consistency | .059 | .012 | .014 |
| Chance, families permuted 1,000 times: mean (95th percentile) | .001 (.002 to .003) | .001 (.002) | .001 (.002) |

Three checks on these figures:

- **Instrument.** Single correlations matched the project's table to sixteen decimal places.
  A response built to have R² of .30 was read as .30.
- **Rotation.** Across the whole table of interaction effects, the four characteristics hold
  13.0% of the sum of squares on the acquisition point and 4.4% on the relative acquisition
  point.
- **Curved relations.** With families held out, dimension 1 on the acquisition point rises
  from .149 (straight lines) to .188 (squares and products) and .202 (all products to the
  third degree). On the relative acquisition point it rises from .067 to .088.

**Overall word difficulty on the acquisition point.** Difficulty alone explains 41% of the
first dimension's word scores there. Adding the four characteristics raises that to 45%. This
is a matter of scale: learners differ in how steeply acquisition slows as words get harder. On
the relative acquisition point difficulty explains nothing (.0001).

Source: `joint_r2.py`, `joint_r2.out`.

---

## 4. The exhaustive check: 256 word characteristics

To say with confidence that the common word characteristics leave most of the pattern
unexplained, we assembled every standard characteristic we hold or could compute.

### 4.1 What was assembled

| Group | Count | What it holds |
|---|---|---|
| 1 Length | 7 | letters, phonemes, syllables, letters minus phonemes |
| 2 Frequency and exposure | 31 | SUBTLEX-US, HAL, Kucera–Francis, subtitle and Wikipedia counts, contextual diversity, children's-book frequency for ages 7 to 9 and 10 to 12, the educator's word frequency guide overall and for each school grade, presentations per pass of training |
| 3 Orthographic similarity and letter patterns | 22 | neighborhood size, mean distance to the 20 closest words (OLD20) and their frequency, spread, bigram frequency three ways, trigram frequency, positional letter probability, doubled letters, vowel letters |
| 4 Phonological similarity and sound patterns | 30 | phonological neighbors, PLD20 and its frequency, fourteen first-phoneme classes, phonotactic probability, stress position and typicality, consonant clusters |
| 5 Spelling–sound consistency | 50 | OPC at three widths, every unit and summary of the Chee norms in both directions, the d-ELP consistency columns, spelling-to-pronunciation transparency, phonographic neighbors |
| 6 Morphology | 4 | number of morphemes, family size, two measures of orthography-to-meaning consistency |
| 7 Meaning and people's ratings | 28 | age of acquisition (two sources), concreteness, imageability, familiarity, prevalence, valence, arousal, semantic diversity and neighborhood, number of meanings, word associations, part of speech |
| 8 Neighbors within each training set | 19 | the project's counts of trained neighbors and their consistency, with and without background words, and the change between them |
| 9 Letters and phonemes the word contains | 65 | one count for each letter and each phoneme |

Groups 1 to 7 are the **172 standard characteristics**. Sources: the d-ELP word-level file (84
columns; it covers all 6,309 core words), the English Lexicon Project (12; 95% of words), the
Chee norms (41; 97.7%), the project's own tables (31) and measures computed from our spellings
and pronunciations (88). Imageability and familiarity are the thinnest, at about 2,350 words.

**Not obtained:** the vowel unpredictability measures of Siegelman, Kearns and Rueckl (2020),
the English Sublexical Toolkit (Wiley et al., 2024), and uniqueness point.

### 4.2 The result

R² with whole families held out. The straight-line fit is ridge regression with its penalty
chosen inside each training fold. The flexible fit is gradient-boosted regression trees, which
allow curved relations and combinations of characteristics.

| Relative acquisition point | Dimension 1 | Dimension 2 | Dimension 3 | Overall word difficulty |
|---|---|---|---|---|
| 172 standard characteristics, straight-line fit | .21 | .06 | .07 | .73 |
| 172 standard characteristics, flexible fit | **.30** | **.17** | **.19** | **.82** |
| Adding neighbors within each training set (191), flexible | .31 | .16 | .19 | .82 |
| All 256, flexible | .33 | .18 | .23 | .83 |
| All 256 with the similar-words prediction of section 6, flexible | .34 | .21 | .23 | |
| Scores made of chance, any model | .00 | .00 | .00 | |
| Agreement between halves (the ceiling) | .98 | .95 | .90 | |

| Acquisition point | Dimension 1 | Dimension 2 | Dimension 3 | Overall word difficulty |
|---|---|---|---|---|
| 172 standard characteristics, straight-line fit | .37 | .25 | .07 | .70 |
| 172 standard characteristics, flexible fit | .43 | .35 | .14 | .77 |
| All 256, flexible | .44 | .36 | .17 | .78 |

The acquisition-point figures for dimensions 1 and 2 owe much to overall word difficulty
(section 3 and section 8).

### 4.3 The three checks set beforehand

- **The claim could have failed.** It would have, had the standard characteristics reached .50
  on any dimension of the relative acquisition point. The highest is .30.
- **The predictors are strong where structure is known.** They explain 82% of overall word
  difficulty, above the .60 required.
- **No single characteristic was overlooked.** One would have shown as a correlation of .40 or
  more.

| Largest single correlation | Value | Which characteristic | Characteristics with r of .10 or more / .20 or more |
|---|---|---|---|
| Relative, dimension 1 | .25 | contextual diversity (frequency measures fill the top twelve, all .22 to .25) | 93 / 25 |
| Relative, dimension 2 | .15 | mean trigram frequency | 2 / 0 |
| Relative, dimension 3 | .16 | the vowel of *boy*; rime consistency is next at .15 | 17 / 0 |
| Overall word difficulty | .67 | PLD20 | 152 / 100 |
| Chance, largest among 256 (families permuted 300 times) | .06 mean, .07 at the 95th percentile | | |

On dimension 1 the frequency correlations are positive: more frequent words are relatively
harder for learners trained with background words, and rarer words relatively easier.

### 4.4 What each group contributes

R² of each group alone (straight-line fit, relative acquisition point), and what the standard
set loses when the group is left out.

| Group | Alone: dim 1 / 2 / 3 | Lost when left out: dim 1 / 2 / 3 | Alone, on overall word difficulty |
|---|---|---|---|
| 1 Length | .06 / .01 / .01 | .007 / .001 / .006 | .38 |
| 2 Frequency and exposure | .07 / .01 / .00 | .006 / −.001 / −.002 | .23 |
| 3 Orthographic similarity | .06 / .03 / .03 | .009 / .009 / .008 | .56 |
| 4 Phonological similarity | .07 / .03 / .03 | .013 / .009 / .018 | .59 |
| 5 Spelling–sound consistency | .11 / .03 / .05 | **.050 / .017 / .025** | .63 |
| 6 Morphology | .05 / .00 / .01 | .007 / −.001 / .000 | .31 |
| 7 Meaning and people's ratings | .06 / .01 / .00 | −.004 / −.005 / −.003 | .21 |
| 8 Neighbors within each training set | .10 / .01 / .02 | | .55 |
| 9 Letters and phonemes present | .15 / .05 / .11 | | .56 |

Spelling–sound consistency adds the most of any group on all three dimensions. Meaning and
people's ratings add nothing once the rest is in, which is as it should be for learners that
know no meanings.

**A yardstick, not a characteristic.** Children's item difficulty in the d-ELP correlates .50
with the learners' overall word difficulty, and −.15, .00 and +.07 with the three dimensions of
the relative acquisition point. This was not pursued; the comparison with children is planned
elsewhere.

Sources: `exhaustive_build.py`, `exhaustive_fit.py`, `exhaustive_fit.out`,
`exhaustive_single_r.csv` (every single correlation), `predictors_blocks.csv` (every
characteristic with its group, source and coverage).

---

## 5. Sub-word consistency: the Chee norms and the question of unit size

Chee, Chow, Yap and Goh (2020) give spelling-to-sound and sound-to-spelling consistency for
37,677 words. Each syllable is scored for five units: the opening consonants, the vowel, the
closing consonants, the opening consonants with the vowel, and the rime. A composite is the
mean over a word's syllables. Consistency is the share of a unit's similarly spelled words that
share its pronunciation, so 1 is fully consistent, the opposite direction to OPC.

The file covers 6,165 of the 6,309 core words (2,211 of one syllable). Two controls passed
first: more consistent words were acquired earlier overall (r = −.48 for the mean rime), and
scores made of chance gave R² of zero.

**Correlation by unit size.** The strongest spelling-to-sound correlation at each unit, over
four summaries (first syllable, mean, least consistent, last syllable).

| Unit | Relative: dim 1 / 2 / 3 | Acquisition point: dim 1 / 2 / 3 |
|---|---|---|
| Closing consonants | .05 / .03 / .02 | .11 / .08 / .01 |
| Opening consonants | .09 / .04 / .06 | .21 / .26 / .02 |
| Vowel | **.19** / .09 / .05 | .38 / .22 / .05 |
| Opening consonants and vowel | .15 / .03 / .04 | .32 / .20 / .03 |
| Rime | .11 / .04 / **.15** | .38 / .26 / .11 |
| Whole word (OPC, neighbors one letter away) | .11 / .02 / .06 | .25 / .09 / .05 |

On the relative acquisition point the vowel is the strongest unit for the first dimension, and
the correlation falls as the unit grows toward the whole word. In one-syllable words the vowel
reaches .25. Words with inconsistent vowels are relatively harder for learners trained with
background words. For the third dimension the rime leads, and inconsistent rimes are relatively
harder with four decoder layers.

Widening the whole-word measure goes the wrong way: OPC over neighbors one, two and three
letter changes away correlates .10, .07 and .02 with the first dimension on the relative
acquisition point.

**How much the norms add** (straight-line fit, families held out):

| Relative acquisition point | Dimension 1 | Dimension 2 | Dimension 3 |
|---|---|---|---|
| The four characteristics | .067 | .011 | .015 |
| Adding spelling-to-sound norms | .104 | .028 | .041 |
| Adding sound-to-spelling norms instead | .094 | .020 | .036 |
| Adding both | .130 | .032 | .051 |

The gain I had set as worth pursuing was five points from the spelling-to-sound norms; they
gave under four. Spelling-to-sound did better than sound-to-spelling, as expected for learners
trained from print to sound only.

**A result about the word main effect.** On the acquisition point the norms appear to add 11
points on the first dimension, but with overall word difficulty in the fit they add under two
(.473 to .491). What they explain well is overall word difficulty itself, which rises from .37
with the four characteristics to .52 with the norms (.40 to .56 on the relative measure). That
is a statement about item difficulty, not about the interaction.

**The catch with any published norm.** These values describe English at large, so a word has
the same value for every learner. The first dimension contrasts learners whose training words
differ. The matching predictor is the change in a unit's supporting and conflicting words when
the 4,174 background words are added. The norms file gives values only, not each word's parsed
units, so that count would have to be built from our own 10,983 words. It has not been built.

Sources: `chee_ladder.py`, `chee_ladder.out`, `chee_beyond_difficulty.out`. The norms are in
`chee_norms/` (sha256 of the supplement `27d9272a…`, converted to text by LibreOffice).

---

## 6. The unexplained part is lawful

The worry was that the unexplained part might be an accident of the simulation with nothing in
it for reading research. If so, a word's score on a dimension would say nothing about the scores
of similar words. Two predictions that use other words only:

| | Agreement among morphological relatives (intraclass r) | r with the mean score of the ten most similar words outside the family | R² of that prediction |
|---|---|---|---|
| Relative, dimension 1 | .51 | .48 | .23 |
| Relative, dimension 2 | .45 | .38 | .14 |
| Relative, dimension 3 | .45 | .40 | .16 |
| Relative, overall word difficulty | .66 | .74 | .55 |
| Acquisition point, dimensions 1 / 2 / 3 | .60 / .43 / .38 | .51 / .53 / .34 | .26 / .28 / .12 |
| Control: family means dealt out at random | | .02 | .00 |

Similarity was the sum of two edit distances, one over letters and one over phonemes, each
divided by length. Five or thirty similar words gave the same result within .02. Sound
similarity alone did slightly better than spelling alone (.43, .34, .38 against .38, .32, .32).

**What it shows.** Relatives such as *teach* and *teacher* can resemble each other, for these
learners, only through shared letters and sounds. About half of the variance in word scores is
common to a family. On the second and third dimensions, ten similar words predict more than
the four characteristics and the Chee norms together did. The structure lies in spelling and
sound; what is missing is a description of it.

Source: `lawful.py`, `lawful.out`.

---

## 7. Impressions from the words at each end

Forty words from each end of each dimension on the relative acquisition point. These are
impressions and were not tested as such.

| Dimension | Relatively harder | Relatively easier |
|---|---|---|
| 1, with background words | *bowl, touch, door, son, ton, host, palace, private, ringed, winged, taller, caller*: vowel spellings with competing pronunciations | *spindle, telescope, metric, pebbles, delicious, spectrum*: rarer, longer words with regular spellings |
| 2, with four encoder layers | *dwell, woke, zip, yoke, yarn, velvet, weasel, dwarf*: uncommon opening letters | *worst, word, worth, work, war, warn, bone, stone, clone*: vowels whose sound depends on the letters around them |
| 3, with four decoder layers | *error, terror, mirror, author, shiver, differ*: a vowel followed by r | *rotation, mutation, location, inn, inner, inform, under*: nasal consonants and *-tion* |

A direct test of "particular letters" gave little: the letter pairs a word contains, with the
four characteristics, reach .14, .07 and .06 (families held out).

Sources: `extreme_words.out`, `letters.py`, `letters.out`.

---

## 8. Could the analysis be hiding the explanation?

Six checks, none of which uses the principal components analysis. The table of interaction
effects was rebuilt from the per-run records and equalled the project's table exactly.

| Concern | Result on the relative acquisition point |
|---|---|
| A learner contrast was mixed or hidden | The learner side has seven degrees of freedom: three design factors, three two-way combinations, one three-way. The three factors hold 55%, 25% and 14% of the interaction sum of squares, 94% together, the same as the three retained dimensions. The combinations hold 1.6%, 1.4%, 2.4% and 0.8%, with reliabilities of .57, .50, .71 and .14. |
| Characteristics are spread across dimensions | Predicting all seven contrasts and adding up gives a total no rotation can change: .14 for the straight-line fit and .24 for the flexible fit, which is 25% of the reliable part. |
| A few extreme words dominate | Word effects are heavy-tailed (the top 1% of words hold 15% of the sum of squares), but fitting ranked scores gives .34, .19 and .18 against .30, .19 and .18. |
| The ceiling is overstated | Reliability of each contrast's word effects from random halves of the runs, stepped up to the full 48: .99, .97 and .95. |
| A relation is curved | Covered by the flexible fit of section 4. |

With eight learners, any characteristic of a learner is some weighting of the seven contrasts,
so no learner characteristic can be missing. Only the choice of weighting is open, and it
cannot change the total.

**The scale effect, seen directly.** On the acquisition point the encoder contrast is 59%
explained by the standard characteristics, but its word effects correlate −.75 with overall
word difficulty. On the relative acquisition point it is 19%.

**Dull explanations and what excludes each.**

| Explanation | Status |
|---|---|
| Chance | Excluded by reliabilities of .95 to .99. |
| A learner's overall rate of acquisition, or the learning schedule | Cannot matter on the relative acquisition point, which depends only on the order of words within a run. |
| Scale | Real, confined to the acquisition point. |
| Thinner practice when background words are added | Falls on every core word alike. Its trace is the correlation with frequency (.24). |
| A pattern arbitrary to each word | Contradicted by section 6. |
| A pattern true only of these networks | **Open.** Breadth of exposure has a counterpart in children; two layers against four does not. Only the comparison with children can settle it. |

**Three limits no analysis of these data can remove.**

- **One list of background words.** The first dimension is the effect of adding these
  particular 4,174 words. In the terms of generalizability theory, the list is a facet with
  one condition, so some of the pattern belongs to this list.
- **Two levels of each factor.** Each dimension rests on four learners against four.
- **Unmeasured characteristics.** A relation with something not measured is invisible to any
  fit.

Source: `analytic_limits.py`, `analytic_limits.out`.

---

## 9. The acquisition point has two ingredients, and they tell different stories

The acquisition point is the first testing occasion at which a word was read correctly, plus
the time the word was read wrongly after that. The second part is large. The later misreading
averages 1.38 doublings of training (SD 1.12), and a word changed between right and wrong about
100 times in a training run. Across all records the two parts correlate .18.

We computed the interaction separately for each part and repeated the analysis. R² is for the
172 standard characteristics under the flexible fit, families held out.

| Relative measure | Acquisition point | First correct reading | Later misreading |
|---|---|---|---|
| **Background words** | | | |
| R² | .30 | **.48** | **.10** |
| Reliability | .99 | .94 | .96 |
| Correlation of word effects with those of the acquisition point | | .57 | .70 |
| **Encoder layers** | | | |
| R² | .19 | .22 | .33 |
| Reliability | .97 | .96 | .97 |
| Correlation with acquisition-point effects | | .46 | .40 |
| **Decoder layers** | | | |
| R² | .18 | .22 | .19 |
| Reliability | .95 | .91 | .91 |
| Correlation with acquisition-point effects | | .45 | .45 |

| Correlation between first-correct effects and later-misreading effects | Background words | Encoder layers | Decoder layers |
|---|---|---|---|
| Relative measure | +.06 | −.31 | −.34 |
| Examples scale (log2) | −.18 | −.28 | −.47 |

On the examples scale the same split gives, for background words, .23 (acquisition point), .19
(first correct) and .09 (later misreading); for encoder layers .59, .54 and .27; for decoder
layers .21, .24 and .08.

**What follows.**

- **Both ingredients carry a reliable learner-by-word interaction**, with reliabilities of .91
  or more.
- **The two patterns are different.** The words a learner first reads relatively early are not
  the words it then reads relatively steadily, and for the two depth factors the patterns
  partly oppose.
- **For background words, the unexplained part lies mostly in later misreading.** The standard
  characteristics explain about half of the pattern in first correct reading and a tenth of
  the pattern in later misreading, and the acquisition point follows the later part more
  closely.
- **The split was predicted for all three factors and held for one.** For encoder layers the
  characteristics explain later misreading better than first correct reading.

**How to read it.** Word characteristics were developed to explain how a word comes to be read.
For the effect of broader exposure they explain a good share of that. They say little about
which words a learner goes on misreading after it can read them. That second phenomenon may be
more particular to these networks than to children: a network trained without pause keeps
adjusting to every new word, and a word once read correctly can be disturbed by what is
learned next. Whether children show a counterpart, in the unstable reading of words recently
learned, is a question for data on children.

**What was saved limits how far this can go.** Each testing occasion recorded only whether the
whole word was right. Which phoneme was misread was not kept. Network weights were kept at 16
testing occasions and the last one in each run, which would allow coarse rescoring; full detail
would mean training again.

Source: `measure_parts.py`, `measure_parts.out`.

---

## 10. What could go into the paper

Everything below is draft text for the paper's reader, with provisional numbers. Use all, some
or none.

### 10.1 The third research question, reframed

> Third, we asked what characteristics of words account for these dimensions. We tested one
> prediction made in advance, that spelling–sound consistency would be related to the first
> dimension, and then asked how much of each dimension the word characteristics in common use
> in reading research account for together (research question 3).

### 10.2 Results

> As predicted, consistency was related to the first dimension (r = .25 on the acquisition
> point). The association was small, accounting for 6% of the variance in that dimension's
> word scores. To learn whether other characteristics did better, we assembled 172 word
> characteristics in common use, covering length, frequency, orthographic and phonological
> similarity, spelling–sound consistency at the level of the word and of its parts, morphology
> and meaning. Together they accounted for 82% of the variance in overall word difficulty.
> They accounted for 30%, 17% and 19% of the variance in the three dimensions of the relative
> acquisition point, and no single characteristic correlated above .25 with any of them. The
> characteristics that explain which words are hard therefore explain much less of which words
> are hard for which learner.

> The part left unexplained was not arbitrary. Words from the same morphological family stood
> alike on each dimension (intraclass correlations of .51, .45 and .45), and a word's standing
> could be predicted from the ten words most similar to it in spelling and sound (r = .48, .38
> and .40). Because the learners had no access to meaning, this resemblance can only reflect
> shared letters and sounds.

Optional, on unit size:

> Among measures of consistency, the vowel was the unit most closely related to the first
> dimension (r = .19, against .11 for the whole word), and the rime the unit most closely
> related to the third (r = .15, against .06).

### 10.3 Discussion points

1. **The contrast is the finding.** The same predictors are adequate for the word main effect
   and inadequate for the interaction. The interaction is a different kind of thing from item
   difficulty, not a smaller copy of it.
2. **It bears out the order of the analysis.** Explanatory models begin from predictors chosen
   in advance. Here the interaction was estimated first, and the chosen predictor accounts for
   6% of its first dimension. A model that began with consistency would have found a small
   effect and missed that most of a reliable pattern lay elsewhere.
3. **The pattern is lawful and undescribed.** Family resemblance and prediction from similar
   words place it in spelling and sound. The measures in common use are evidently not the
   right summaries of it.
4. **Smaller units look more promising than whole words.** The vowel leads for the effect of
   exposure. Measures of consistency computed over English at large give each word one value
   for all learners; a learner-by-word pattern calls for measures computed within each
   learner's own experience of print.
5. **The acquisition point combines initial learning with later stability.** The two carry
   different interactions. Characteristics explain half of the first for the effect of
   exposure and a tenth of the second.
6. **Some of the pattern may belong to the networks.** Later misreading in particular, and the
   two depth factors generally, have no settled counterpart in children. The comparison with
   children is the test.

### 10.4 Limitations

> Three features of the design limit how far the unexplained variance can be interpreted. The
> learners differed in one list of background words, so the first dimension reflects the
> effect of adding those particular words. Each design factor had two levels. And the
> acquisition point combines the first correct reading of a word with later misreadings of it,
> which exploratory analysis suggests carry different learner-by-word patterns.

### 10.5 Wording to avoid

- "About a tenth" for the share explained. That was the straight-line figure for the four
  characteristics. With all standard characteristics and the flexible fit it is a sixth to a
  third.
- Any claim that the neighbor analysis supplies the mechanism. The check of 13 December found
  those shifts real but not creditable to training on the neighbor.
- Any claim from the acquisition point's first two dimensions that does not allow for overall
  word difficulty.

---

## 11. What each number needs before it is printed

No figure here may go into the manuscript from these scripts. The homes below are proposals
from reading the code and have not been built.

| Result | What the project's analysis would need |
|---|---|
| Joint R² of the four characteristics, with its family permutation | A row for the characteristics together in the `naming` table (the `name` verb already holds each one singly with the family permutation), carried into `summary` by `summarise`. |
| The 172 characteristics | The d-ELP word-level file is registered. The Chee norms are not: they would need an entry in `data/external/MANIFEST.toml` and a licence check (the supplement inherits the article's terms). The computed measures would need a home in `words.py`. The flexible fit needs scikit-learn, which the project's environment does not have. |
| Family resemblance and prediction from similar words | New functions, tested first on simulated data with a known answer. |
| The seven design contrasts | A factorial partition of the table of interaction effects; small, and checkable against the present dimensions. |
| First correct reading as a measure | The `acquisition` table already holds `first_correct` for every run and word. The decomposition, the split-half comparison and the dimensions would be run on it as a further measure. |

Checks still owed on the exploratory figures themselves: one random seed throughout; two or
three divisions into folds; the flexible fit stops early on a random tenth of each training
fold, which may include relatives of training words (this affects only when it stops, since
the test folds hold whole families out); people's ratings are missing for many words.

---

## 12. Reproduction

All files are in `probes/rq3_joint_check/` and are not committed.

| Script | Output | Section |
|---|---|---|
| `joint_r2.py` | `joint_r2.out` | 3 |
| `candidates.py` | `candidates.out` | early look at further characteristics, superseded by section 4 |
| (inline) | `extreme_words.out` | 7 |
| `letters.py` | `letters.out` | 7 |
| `chee_ladder.py` | `chee_ladder.out` | 5 |
| `chee_beyond_difficulty.py` | `chee_beyond_difficulty.out` | 5 |
| `lawful.py` | `lawful.out`, `knn_spelling_sound_k10.npy` | 6 |
| `exhaustive_build.py` | `exhaustive_build.out`, `predictors.parquet`, `predictors_blocks.csv` | 4 |
| `exhaustive_fit.py` | `exhaustive_fit.out`, `exhaustive_single_r.csv` | 4 |
| `analytic_limits.py` | `analytic_limits.out` | 8 |
| `measure_parts.py` | `measure_parts.out` | 9 |

**Two environments.** `joint_r2.py`, `candidates.py`, `letters.py`, `lawful.py` and
`exhaustive_build.py` run in the project's environment, from the repo root:

```
nice -n 19 uv run --no-sync python probes/rq3_joint_check/<script>.py
```

`chee_ladder.py` takes the two converted norms files as arguments and is run with `-I`.
`exhaustive_fit.py`, `analytic_limits.py` and `measure_parts.py` need scikit-learn and ran in
a separate scratch environment (scikit-learn 1.10.0, numpy 2.5.5, pandas 3.1.2), so that the
project's environment was not changed. That environment lived in a temporary folder and may be
gone. To rebuild it anywhere outside the repo:

```
uv venv <folder> --python 3.12
uv pip install --python <folder>/bin/python scikit-learn pandas pyarrow numpy scipy rapidfuzz
OMP_NUM_THREADS=4 nice -n 19 <folder>/bin/python -I probes/rq3_joint_check/exhaustive_fit.py
```

**Order.** `lawful.py` and `exhaustive_build.py` must run before `exhaustive_fit.py`.
`exhaustive_build.py` needs the converted norms in `chee_norms/`.

**Inputs.** `data/derived/` tables `words`, `neighbours`, `loadings`, `spectrum`, `naming`,
`interaction`, `variance`, `acquisition`; `data/external/public/delp_word_level/` and
`ELP.csv`; the Chee supplement.

---

## 13. References for the measures

- Chee, Q. W., Chow, K. J., Yap, M. J., & Goh, W. D. (2020). Consistency norms for 37,677
  English words. *Behavior Research Methods, 52*, 2535–2555.
  https://doi.org/10.3758/s13428-020-01391-7
- Siegelman, N., Kearns, D. M., & Rueckl, J. G. (2020). Using information-theoretic measures
  to characterize the structure of the writing system: The case of orthographic-phonological
  regularities in English. *Behavior Research Methods, 52*, 1292–1312.
  https://doi.org/10.3758/s13428-019-01317-y (not used; a candidate)
- Wiley, R. W., Singh, S., Baig, Y., Key, K., & Purcell, J. J. (2024). The English Sublexical
  Toolkit: Methods for indexing sound–spelling consistency. *Behavior Research Methods, 56*,
  6826–6861. https://doi.org/10.3758/s13428-024-02395-3 (not used; a candidate)
- A 2023 study in *Behavior Research Methods* (https://doi.org/10.3758/s13428-023-02094-5)
  reports that a composite of consistency across several unit sizes predicted reading aloud
  best. A search summary attributed it to Lim, O'Brien and Onnis; the authors and details were
  not checked against the paper.
- Schmalz, Rueckl and Siegelman (2026), the source of OPC, as cited in `words.corpus_opc`.
- The d-ELP word-level file and its variable dictionary
  (`data/external/public/delp_word_level/`), which give the source of each of its columns.
