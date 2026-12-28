# The supplement map (Phase 3)

Written for: Nathan, and any co-author who wants to see what the supplement will hold.

**Built, 28 December 2026.** The text is `paper/supplement/supplement.md`, and
`paper/supplement/build.py` turns it into a PDF and a Word file. The verb `lexlearn supplement`
writes every table but two: Tables S18 and S19 come from
`probes/rq3_joint_check`, the exception stated in the paper's data availability statement.
The table numbers below are those of the supplement as built.

**Status.** Approved by the owner on 21 December 2026, with the answers in section 7. The changes
in section 8 have been made to the local paper. Line numbers are those of `paper/manuscript.md`
at commit `18c25bd`, before the changes.

**Working assumption (owner, 21 December).** The full supplements will be produced before
submission. So no pointer in the paper is weakened or removed for want of the trained runs. The
last column of each contents table says only what an item is made from, so the build can be
ordered.

---

## 1. The recommendation in brief

1. **One supplement document with seven numbered sections, S1 to S7**, with its own tables
   (Table S1 onward), figures (Figure S1 onward) and reference list, uploaded as a PDF marked
   "for review". **The data files are not part of it.** The word list, the word scores, the
   code, the training records and the derived tables go in the repository named in the data
   availability statement. Section 9 gives the publisher's rules behind this.
2. **Appendix A moves into the supplement as S4.** An appendix counts toward the 5,000 words and
   a supplement does not. This removes 353 counted words (8,823 to 8,470) and loses nothing,
   since every pointer to it becomes a pointer to S4.
3. **The sections are renumbered in the order a reader meets them.** Today the paper first cites
   them in the order S1, S3, S2, S5, S6, S4.
4. **The supplement is built to hold the full account of the method**, so that Phase 4 can keep
   a short account in the body. The Method is about 3,100 of the 8,823 counted words, the
   largest part of the paper. Section 6 below lists what each supplement can receive.

## 2. The seven sections

| New | Title, in the paper's terms | Was | Why here |
|---|---|---|---|
| S1 | The learners, the words, and the training | S1 | First cited in Artificial Learners |
| S2 | How training runs of one learner differ | S3 | First cited at the end of Words and Training |
| S3 | The acquisition point and the testing occasions | S2 | First cited in Outcome Measures |
| S4 | Statistical details | Appendix A | First cited in Analytic Approach |
| S5 | Checks on simulated data | S5 | First cited in The Dimensions of the Interaction |
| S6 | Full results on both measures | S4 | First cited in Results (RQ3) |
| S7 | Exploratory analyses of word characteristics | S6 | First cited in Results (RQ3), after S6 |

The present titles use terms the paper has since dropped: "checkpoint grid", "stack split",
"spectra", "patterns", "exploratory features", "recovery checks", "test arrays". The new titles
use the paper's own words.

## 3. Every pointer in the paper, and where it will lead

| Line | Section | What the sentence promises | Now | Becomes | Met by |
|---|---|---|---|---|---|
| 62 | Artificial Learners | The architecture is shown | Figure S1, S1 | same | S1.1, Figure S1 (done) |
| 66 | Words and Training | How 6,809 words were retained | S1 | same | S1.2, Table S2 |
| 70 | Words and Training | Every learner received 2²⁴ presentations | Table 1; S1 | same | S1.4, Tables S1 and S4 |
| 70 | Words and Training | Runs differed only in starting weights, word order and dropout | S3 | S2 | S2.1, S2.2 |
| 76 | Outcome Measures | Why the first four doublings hold fewer than 128 testing occasions | S2 | S3 | S3.3, Table S7 |
| 82 | Outcome Measures | Every word had an acquisition point in every run, none dropped | S2 | S3 | S3.4 |
| 90 | Analytic Approach | How the interaction effects are computed | Appendix A | S4 | S4.1 |
| 94 | Split-Half Comparison | Chance alone remains, in the same amount | Figure 1; Appendix A | Figure 1; S4 | S4.2 |
| 110 | Dimensions | The two conditions for keeping a dimension | Appendix A | S4 | S4.3 |
| 110 | Dimensions | The rule was confirmed on simulated data | S5 | same | S5.2, S5.3 |
| 114 | Interpreting a Dimension | The correlation with word difficulty partialled out | Appendix A | S4 | S4.4 |
| 114 | Interpreting a Dimension | Further exploratory analyses of a broad set | S6 | **drop the pointer here** | Line 142 carries it |
| 130 | Results, RQ2 | The sum of squared canonical correlations | Appendix A | S4 | S4.5 |
| 136 | Results, RQ3 | Values of this size arose with no relation to consistency | S5 | same | S5.4 |
| 142 | Results, RQ3 | Length, density and frequency relate more strongly than OPC | Figure 5C; S4 | Figure 5C; S6 | S6.4 |
| 142 | Results, RQ3 | The 172 characteristics | S6 | S7 | S7.2 |
| 184 | Data availability | The exception for the exploratory analyses | S6 | S7 | S7.1 |
| 317 | Table 1 note | All other settings were the same | S1 | same | Table S1 |
| 338 | Table 2 note | Runs trained together were no more alike | S3 | S2 | S2.3, Table S6 |
| 429 | Table 3 note | The confirmatory test | Appendix A | S4 | S4.4 |
| 429 | Table 3 note | Simulated data with no relation to consistency | S5 | same | S5.4 |
| 188–198 | Supplemental Material | The list of six titles | S1–S6 | seven new titles | section 2 above |

**One pointer changes for the sake of order.** Line 114 cites the exploratory supplement before
the full results are cited at line 142. Dropping the parenthetical at line 114 fixes the order,
and the sentence itself can stay. Phase 4 moves text, so the order is checked again at the end.

**Two results the Discussion relies on without a pointer.** The "Several qualifications"
paragraph (line 164) draws on the exploratory analysis of vowels and rimes and on the
comparison of first correct reading with later misreading. S7.5 and S7.8 must hold both.

**One promise outside any pointer.** Line 172 says "the simulation supplies a set of word scores
for each dimension." A reader will look for that file. It goes in the repository (S6, data
file).

## 4. Sources outside the paper

| Source | Where it appears | What it needs |
|---|---|---|
| The study's repository | Data availability (line 184), still "[repository DOI; anonymized link for review]" | A DOI for the final copy and a masked link for review |
| BRIDGE, on GitHub | Reference list, Crock (2026), cited at line 48 | Masking in the review copy: the journal is double-blind and the entry names an author |
| d-ELP, SUBTLEX-US, CYP-LEX | Method and data availability, each with its citation | Nothing more in the paper |
| English Lexicon Project | Method (line 68), cited | A mention in the data availability sentence, since the background words were built with it |
| The model's pronunciation dictionary of 115,552 words | Method (line 72), no source named | Its source named in S1.2 |
| VarCon spelling list; the Chee et al. (2020) consistency norms | Not in the paper; used for S1 and S7 | An entry in the supplement's own reference list |

No blog, website or "available on request" remains in the paper. The two sentences that pointed
to a comparison with children were removed on 21 December.

## 5. What each section holds

"From" names what the item is made from. A file name means the facts are in the repo now. A
table name in code type means the pipeline table that holds the numbers and the verb that
writes it.

### S1. The learners, the words, and the training

| Part | Holds | From |
|---|---|---|
| S1.1 The architecture | Figure S1 and its caption. A plain account of the letter tokens, the encoder, the mixing layer, the embedding of four vectors, the decoder, and the 31 articulatory features. How an output is read as a phoneme. | Done: `paper/supplement/`. Text from `docs/bridge.md` |
| Table S1 | The settings common to all eight learners: width, attention heads, the mixing layer, dropout rate, words per update, the learning rate and how it fell over training. | `configs/base.yaml`, `docs/bridge.md` |
| S1.2 The words | The count of words lost at each step from 9,961 to 6,809, the random draw of 500 withheld words, and the source of the pronunciation dictionary (Table S2). | `words` (verb `words`) |
| S1.3 The background words | How the 4,174 were chosen from CYP-LEX and how morphological families kept each one new. The number of families at each level of exposure (4,189 and 8,363), with the steps of the selection (Table S3). No comparison with children's vocabularies (owner, 21 December). | `configs/base.yaml`, outline Stage 1, `words` |
| S1.4 Frequency in training | The rule round(log₂(f + 2)), the number of words at each number of appearances (Table S4), the length of one pass, and the passes each learner made. | `words`, `design` |
| S1.5 The four word characteristics | Definitions, how much the words vary on each, and how closely they are related, with what each means for the results (Table S5). | `words`, `neighbours` |
| Data file, in the repository | The word list as a table, one row a word: the word, its role (core, withheld or background), its number of appearances in one pass, and the four characteristics as we computed them. S1.2 points to it and prints no list. | `words` |

### S2. How training runs of one learner differ

| Part | Holds | From |
|---|---|---|
| S2.1 The three sources of chance | Figure S2, the diagram of what influences an acquisition point, redrawn from the owner's essay by `probes/figure_architecture/draw_sources_of_chance.py`. Starting weights, the order of the words, and dropout, each explained plainly. Jay asked what dropout is; this is its home. | Outline 4.2 |
| S2.2 Sources held constant | Different words in each training run, how a word appears, and variation at testing: why each was held constant and what varying it would show. Then the nuisances, in prose. A run repeats exactly when trained again. No table (owner, 28 December). | Outline 4.2 |
| S2.3 Runs trained together | The 48 runs of a learner were trained in four groups of 12. The check that runs trained together were no more alike than runs trained apart, on both measures (Table S6). | `variance`, `pilot` (verbs `decompose`, `pilot`) |

### S3. The acquisition point and the testing occasions

| Part | Holds | From |
|---|---|---|
| S3.1 Scoring a word | Every phoneme must be correct. Teacher forcing and why it changes nothing the study measures. | Outline Stage 2 |
| S3.2 The definition, with a worked example | The acquisition point for a word with one lapse and with several. The relative acquisition point and how ties are ranked. | Outline Stage 2, `docs/architecture.md` |
| S3.3 The testing occasions | The spacing rule, the number of occasions in each doubling (Table S7), and the check that halving their number moved the acquisition points little. | `configs/base.yaml`, `pilot` |
| S3.4 Completeness | All 384 runs finished. Every core word was read correctly at least once in every run. How often a word was read correctly and later incorrectly. | `runs`, `acquisition` (verb `acquire`) |
| S3.5 Other definitions compared | The other definitions considered, and how each fared on completeness, on agreement between runs, and on sensitivity to one late lapse (Table S8). | The study's own 384 runs, read again by the verb `supplement` |
| S3.6 Reading of the withheld words | Accuracy on the 500 withheld words for each learner (Table S9). | `runs` |

### S4. Statistical details (Appendix A, moved whole, then extended)

| Part | Holds | From |
|---|---|---|
| S4.1 The interaction effects | Equation A1 and its text. | Appendix A |
| S4.2 The chance tables | Equation A2, the expected sum of squares from chance alone, and the reliability with one run and with 48. | Appendix A, Table 2 note |
| S4.3 Keeping a dimension | Equation A3 and the congruence coefficient. **The value that counts as close agreement**, which the paper does not state. How the share of systematic interaction variance is corrected for chance. | Appendix A, Table 3 note, `structure.py` |
| S4.4 The confirmatory test | Equation A4. **What the permutation of morphological families reassigns and why families are kept whole.** The stricter standard for the three exploratory characteristics. | Appendix A, `naming.py` |
| S4.5 Dimensions and design factors | **How the match between learner weights and a design factor is computed**, the sum of squared canonical correlations, and the 40,320 reassignments. | Appendix A, `summary.py` |
| S4.6 The F test | The test with each run's mean removed, and why the split-half comparison is preferred. | Body, line 100 |
| S4.7 Why 48 training runs | The reliability aimed for and how the number followed. | Outline Stage 3, `pilot` |

The three items in bold are the ones Nathan's comment of 22 November said the paper leaves
unstated and "need somewhere".

### S5. Checks on simulated data

| Part | Holds | From |
|---|---|---|
| S5.1 Why the checks were made | The analysis is new to this kind of data, so it was first tried where the answer was known, as one would with a new item response model. This answers Jay's "why is this important?". | Nathan's reply of 14 December |
| S5.2 How the data were simulated | The chance variation of the trained runs themselves, with a known interaction added. What this cannot show. | `recovery.py` |
| S5.3 Dimensions | How often a dimension was reported where none existed, and whether the built-in dimensions were kept and no others (Table S10). | `recovery` (verb `recover`) |
| S5.4 The confirmatory correlation | The correlations that arose when the first dimension had no relation to consistency, beside .12 and .10 (Table S11). | `recovery` |

### S6. Full results on both measures

| Part | Holds | From |
|---|---|---|
| S6.1 Division of the variance | Table 2 in full, with the F tests (Table S12), and the size of an interaction effect in practical terms. | `variance`, `summary` |
| S6.2 All seven dimensions | Size, the 95th percentile from chance, share, and agreement between halves, for each measure (Table S13, Figure S3). | `spectrum` (verb `structure`) |
| S6.3 The learner side | The eight learner weights on each kept dimension, and their correlations with all three design factors (Table S14). The interaction divided among the design's seven contrasts (Table S15). Agreement of the word scores across the two measures. | `loadings`, `summary` |
| S6.4 The word side | Each dimension's word scores against each of the four characteristics, with both tests, with and without word difficulty partialled out (Table S16). The numbers behind Figure 5C. | `naming` (verb `name`) |
| S6.5 The contrast for breadth of exposure | Its relation to OPC on each measure, and the size for the least consistent quarter of words. The numbers behind Figure 5A. | `summary` |
| S6.6 The neighbor analysis | The counts of words that gained neighbors, the slopes, and the checks with OPC, frequency of presentation and length held constant, on both measures (Table S17). | `summary`, `neighbours` |
| Data file, in the repository | The word scores of the 6,309 core words on each dimension and measure, and the eight learner weights. This is the file that line 172 offers. | `loadings` |

### S7. Exploratory analyses of word characteristics

| Part | Holds | From |
|---|---|---|
| S7.1 Status | These analyses were not planned, and their numbers come from the scripts supplied with the supplement, not from the tables behind the other statistics. | `SUMMARY.md`, opening |
| S7.2 The 172 characteristics | The seven groups, the number in each, and their sources (Table S18). | `SUMMARY.md` 4.1 |
| S7.3 How they were fitted | A straight-line fit and a flexible one, with whole morphological families held out. | `SUMMARY.md` 4.2 |
| S7.4 What they explain | Overall word difficulty beside each dimension (Table S19), the three checks set beforehand, what each group adds, and the largest single correlations. | `SUMMARY.md` 4.2 to 4.4 |
| S7.5 Consistency of parts of words | Vowels and rimes beside whole-word OPC (Treiman et al., 1995; Chee et al., 2020). | `SUMMARY.md` 5 |
| S7.6 The unexplained part is not arbitrary | Resemblance among morphological relatives, and prediction from the ten most similar words. | `SUMMARY.md` 6 |
| S7.7 Could the analysis hide the explanation? | The three design factors hold as much as the three dimensions, and a total that no rotation changes gives the same answer. | `SUMMARY.md` 8 |
| S7.8 Two parts of the acquisition point | First correct reading and later misreading, examined apart. | `SUMMARY.md` 9 |
| S7.9 Checks still owed | One random seed, one division into folds, missing ratings. | `SUMMARY.md` 11 |

**Kept out of S7, by the owner's ruling.** The summary of 20 December sets children's item
difficulty beside the dimensions (its section 4.4, "A yardstick") and says in several places
that a comparison with children would settle a point. None of that goes into the supplement.

## 6. What each supplement can receive from the body

These are the places where the body now gives detail that the supplement will also hold. They
are capacity, not cuts. Phase 4 decides sentence by sentence, keeps co-authors' sentences whole,
and shows every cut for approval first. Word counts are estimates.

| Lines | What the body gives now | Could go to | About |
|---|---|---|---|
| Appendix A | The whole appendix | S4 | 353 |
| 68 | How the background words were built from families | S1.3 | 80 |
| 70 | The lengths of one pass and the 22% | S1.4 | 40 |
| 72 | Where the measures were computed and their correlations | S1.5 | 50 |
| 76 | The spacing of testing occasions | S3.3 | 150 |
| 82 | The withheld words and completeness | S3.4, S3.6 | 70 |
| 100, 120 | The F test, given in the Method and again in Results | S4.6 | 90 |
| 114 | The two tests of a correlation and the stricter standard | S4.4 | 80 |
| 126 | The four dimensions that were not kept | S6.2 | 60 |
| 130 | The reassignment of learners to cells | S4.5 | 60 |
| 140 | The counts and slopes of the neighbor analysis | S6.6 | 60 |
| | **Total** | | **about 1,100** |

The count is 3,823 over the limit. The supplement can take about 1,100 of that. The other
2,700 or so must come from the prose itself, and that is Phase 4's work.

### What the proposed cut to 5,000 words adds to this list

The cut (Phase 4, `probes/manuscript/phase4/edits.py`) is still a proposal. If the owner accepts
it, each supplement also receives the passages whose reason there says "Moved to Supplement".
S1: what the layers of each component do, the three conditions a word had to meet, the count of
words at each step of selection, and the correlations among the word characteristics. S3: the
first and last testing occasions with the two worked examples, how each phoneme is scored
(teacher forcing), the case in which the acquisition point equals the first correct reading, the
case of a constant difference between learners, and the note on morphological relatives of the
withheld words. S4: Equation 2 with its symbols, the account of the F test, the decomposition in
full (singular value decomposition), how weights and scores combine, and why 48 training runs
were chosen. S5: how often the first condition for retention alone reports a dimension that is
not there. S6: the seven contrasts, how the joint match was computed and the reassignment test,
the third dimension across the two measures, the characteristics held constant in the neighbor
analysis, and the stricter test for the exploratory characteristics. S7: the share explained for
each dimension, the largest single correlation, the two components of the acquisition point, and
the sentence on why the resemblance among words reflects letters and sounds. The withheld-word
accuracy stays in the body, in one sentence of Words and Training.

## 7. The owner's answers (21 December 2026)

| Question | Answer |
|---|---|
| Move Appendix A to S4? | Yes. Done. |
| One document or several files? | One document for S1 to S7, with the data files in the repository. See section 9. |
| May the word-level files be shared? | Yes. Don, the rightsholder of the d-ELP file, approves. The terms ask for leave in writing, so a short note from Don should be kept with the submission records. |
| Print the word list in the supplement? | No. It is a data file in the repository, and S1.2 points to it. |
| Set the two levels of exposure beside children's vocabularies? | No. It was a weak reason, it supports no conclusion, and its reference has already left the paper. |
| Drop the pointer at line 114? | Yes. Done. |

**Why the word list is a file of our own and not a pointer to the d-ELP.** The d-ELP lists
9,961 words. The study used 6,809 of them, chosen by three conditions that need two other
sources and the model's dictionary, and then drew 500 of those at random to withhold. A reader
with the d-ELP alone cannot tell which words were core and which were withheld. The file gives
the word, its role and the values we computed. It copies none of the d-ELP's own measures, which
stay at d-elp.org.

**Still open.**
- Masking for review: Figure S1, the BRIDGE reference and the repository link each identify an
  author. The journal asks that the manuscript hold "no clues" to identity. The publisher's
  pages do not say whether supplemental files must be masked too, so we mask them.
- The terms of the Chee et al. (2020) norms used in S7 have not been checked.
- The third scale (presentations instead of doublings) stays out of S6 unless a reviewer asks.
- The English Lexicon Project is not yet named in the data availability sentence.

## 8. Changes made to the local paper (21 December 2026)

1. The six titles under "Supplemental Material" became the seven in section 2.
2. Appendix A left the paper. Its text is in section S4 of `paper/supplement/supplement.md`,
   whole, with Equations A1 to A4 renamed S1 to S4. "(Appendix A)" became "(Supplement S4)" in
   five sentences and one table note.
3. Old S3 became S2, old S2 became S3, old S4 became S6, and old S6 became S7.
4. The parenthetical at line 114 was dropped. First mentions now run S1 to S7 in order.
5. The title page's rule for the word count no longer says "appendix".
6. A heading "Tables" now stands where the appendix was.

The count by the paper's rule went from 8,823 to 8,468. It is 3,468 over the limit.

## 9. The publisher's rules for supplemental material

Read on 21 December 2026 from the publisher's author pages and the Society's instructions.

| Question | What the pages say |
|---|---|
| One file or several? | Several are allowed. No limit on their number is stated. |
| Formats | Those that Figshare takes, among them .pdf, .docx, .csv, .xlsx, .txt, .eps, .png, .tiff and .zip. |
| Size | "There are no size limits for your files." |
| Editing | "The material/s will not be checked or modified by Taylor & Francis." No proofs are sent. What we upload is what readers get. |
| Review | Each file is marked "for review" or "not for review" at upload. Files marked for review go to the reviewers with the paper. |
| Hosting | Figshare, under a Creative Commons licence, with a DOI for each file at publication. |
| Data | "Research Data should not be treated as supplementary material." Data go in a recognized repository with a lasting identifier, named in the data availability statement. |
| Appendices | Allowed in the paper, after the references. Ours is now S4. |
| A caution | Extensive additional analyses "should be included in the body of your article and subject to peer review." This is why S7 is marked for review and why the paper states its main exploratory results in the body. |

Not stated on the pages read: whether supplemental files must be masked for review, how to
name the files, how to mention them in the text, and which Creative Commons licence applies.
The journal's own page on the publisher's site refused automated reading, so Nathan should
check it in a browser before submission.

## Sources

- `paper/manuscript.md` at `18c25bd`: every pointer and line number.
- `LexLearn Research Outline.md`, Stages 1 to 4; `configs/base.yaml`; `docs/bridge.md`;
  `docs/architecture.md`: what each section would draw on.
- `src/lexlearn/recovery.py`, `summary.py`, `figures.py`: what the pipeline's tables hold.
- `probes/rq3_joint_check/SUMMARY.md`: the contents of S7.
- `data/DATA_LICENSES.md`: the terms in questions 3 and 6.
- `tasks/inputs/comments_2026-12-21_parsed.json`: the co-authors' comments named above.
- `SSR_guide.html`: what counts toward the word limit.
- Taylor & Francis Author Services, "Enhancing your article with supplemental material",
  the article submission checklist, and "Writing a data availability statement"; Society for
  the Scientific Study of Reading, instructions for authors (triplesr.org/node/66). All read
  21 December 2026 through a helper that reported the pages with short quotations.
