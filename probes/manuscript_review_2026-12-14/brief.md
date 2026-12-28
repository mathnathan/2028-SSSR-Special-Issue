# Brief for section editors: SSR 2028 manuscript, pass of 13 December 2026

You are one of five editors working in parallel on a manuscript for *Scientific Studies of
Reading*. The lead editor stitches your output into one review page for the first author,
Nathan Crock, who will work through it item by item. You do not edit the manuscript. You
write one JSON file (format at the end).

## Files (read these first, in this order)

1. `/home/nathan/Code/2028-SSR-Special-Issue/.claude/rules/writing.md`: the writing guide.
   It governs every sentence you write, both your instructions to Nathan and every
   replacement text. Read all of it.
2. `/tmp/claude-1000/s/003509429840/scratchpad/v3/numbered.txt`: the whole manuscript, one
   paragraph per block, each with an id such as `[P053]`. Read the WHOLE manuscript before
   working on your section, because your section must hand on to the next and must not
   repeat what another section owns.
3. `/tmp/claude-1000/s/003509429840/scratchpad/v3/comments.txt`: the co-authors' open
   comments, with the paragraph each is attached to.
4. This brief.

Do not open the .docx. Do not run training, verbs or anything heavy. Do not write anywhere
except your one output file. Do not use git.

## The reader, and the job

The reader is a reading researcher who analyses item-level data: fluent in analysis of
variance, regression, crossed random effects, item response models, reliability and factor
analysis; has never met matrix analysis or machine learning. Two co-authors (Jay Rueckl, a
computational modeller of reading, and Nuria Gutierrez) wrote that they were lost in places.
Many hands edited this text at different times, so it repeats itself and sometimes
disagrees with itself.

The job is a paper that reads as one story: each idea arrives as the answer to a question
the reader already has, each section picks up where the last one stopped, and nothing is
said twice unless the repetition is a deliberate signpost.

## The story the paper tells (keep every edit in step with it)

1. English is quasi-regular, so words differ in difficulty and so do children.
2. Some words are hard for some children only. Theory expects this: what a child knows
   about a word depends on that child's experience with similar words.
3. The obstacle: each child reads each word once, so a child-by-word interaction cannot be
   told apart from chance.
4. Artificial learners remove the obstacle: the same learner can be trained again from
   scratch, as often as needed.
5. So we trained 8 learners 48 times each on the same 6,309 words, and asked three
   questions: is the learner-by-word interaction more than chance (RQ1), does it have a
   small number of dimensions (RQ2), and is spelling-sound consistency related to the
   leading dimension (RQ3)?
6. Answers: it is small (1.7% of variance) but highly reliable (.97); three dimensions
   carry it, one for each way the learners differed; consistency is related to it, modestly,
   and the direction is that words with inconsistent neighbourhoods become relatively
   harder for learners trained on more different words, because the added words are
   themselves neighbours.
7. What it means for children: the same word can be differently hard for different
   learners for reasons that can be named, and the patterns give testable contrasts.

## Rulings already made (do not reopen; apply them)

| Thing | Write | Never write |
|---|---|---|
| The unit that was repeated | a training run; "the 48 training runs of each learner" | seed (as a unit), replicate (noun), "(seeds)" |
| Why repeating matters | "independent replications of the same learner" (the argument; use sparingly) | |
| The random number that fixes a run | "random seed", at most once, in Words and Training | |
| The two outcome measures | the acquisition point; the relative acquisition point | the old names for them that ended in the word c-l-o-c-k; "acquisition level" |
| Comparing random halves of a learner's runs | the split-half comparison; "split-half" as the adjective | "seed-split" |
| What the split halves give | the distribution expected from chance alone (a null distribution) | "threshold" without saying of what |
| epsilon, sigma, "noise" | random variability across training runs; chance variation | |
| alpha | the learner's overall rate of acquisition (the learner main effect) | pace |
| beta | overall word difficulty (the word main effect) | |
| H | the learner-by-word interaction; "interaction effects" for its cells | |
| singular value decomposition | a principal components analysis of the table of interaction effects (name SVD once, in the Method, as the computation behind it) | |
| component, word pattern, learner pattern | a dimension; each word's score on it; each learner's weight on it | "component" in Results and Discussion, "pattern" |
| singular value | the variance a dimension accounts for | |
| cosine between halves | agreement between the two halves (Tucker's congruence coefficient) | "replication" as a column head |
| alignment (one characteristic, one dimension) | correlation | alignment |
| naming | interpreting a dimension | naming (it means reading aloud here) |
| word feature | word characteristic | feature (it means a phonological feature here) |
| the third learner factor | breadth of word exposure: the number of different words trained on, with the total amount of training held equal | "amount of" exposure; print exposure; "how much print" |
| one showing of one word in training | a presentation | example, exposure (as a count) |
| the 6,309 / 4,174 / 500 words | core words / background words / withheld words | holdout |
| words sharing roots | morphological family; "permutation of morphological families" for the test | word family, family-shuffle |
| the consistency measure | spelling-sound consistency for the idea; OPC (orthography-phonology consistency; Schmalz et al., 2026) for our measure, defined in Words and Training | "neighborhood consistency", "orthographic neighborhood consistency" |
| configuration | learner (or "learner configuration" on first use in the Method) | |
| stack | leave it out of the main text | |
| vocabulary | do not use for the learners' training words | |

Words never to appear in anything you write, even when describing the old text: the word
c-l-o-c-k, the word e-n-e-r-g-y, "onset" (except for a syllable's opening consonants),
"tipping point". A hook rejects files that contain them. Refer to old wording by paragraph
id and a few neutral words instead of quoting it when it contains one of these.

Never use an em dash. Use US spelling in replacement text (the manuscript is in US English).

## Facts you may rely on (measured today from the tables the 384 runs used)

- d-ELP has 9,961 words. Removed in order: 28 not in the model's pronunciation dictionary,
  1,771 with more than one pronunciation (among them the, and, to, a, of, was), 16 with no
  SUBTLEX-US frequency, 1,337 with no orthographic neighbour. Left: 6,809. 500 drawn at
  random and withheld. Core: 6,309.
- Background words: 4,174, from CYP-LEX (books for ages 7 to 9, United Kingdom). None
  shares a morphological family with any d-ELP word; no two share a family.
- Core words fall in 4,189 morphological families; 3,458 core words share a family with
  another core word. Of the 500 withheld words, 286 have a family member among the core.
- A word appears round(log2(f + 2)) times in one pass, f = frequency per million; 1 to 15
  times, median 3 for core words. One pass = 22,009 presentations (core alone) or 28,268
  (with background). Every run: exactly 2^24 = 16,777,216 presentations. So about 762
  passes against 594, and each core word was met about 22% less often by learners with
  background words.
- Retained d-ELP words are shorter than the d-ELP as a whole: mean 6.4 letters against 7.0;
  90% of words of 4 letters or fewer retained, 35% of words of 11 or more.
- Core-word correlations (Spearman): length with density -.81; OPC with density .20, with
  frequency .07, with length -.18.
- The relative acquisition point is a rank divided by the number of core words, so every
  training run has the same mean and the learner main effect is zero by construction.
- F test: df 44,156 and 2,371,808. The error term is word-by-run within learner, that is,
  with each run's own mean removed; it is not the plain within-cell variance.
- "About 19%": the root-mean-square interaction effect is 0.247 doublings, and 2^0.247 is
  1.19. The Results say 19%; any other figure for this quantity elsewhere is a slip.

Do not introduce any number that is not in the manuscript or in this list. If you doubt a
number, say so in the item; a separate editor is checking every number against the tables.

## Who owns what (so that cuts do not collide)

A fact or an argument has one home. Elsewhere it is cut, or kept as a signpost of one
clause. A signpost is welcome where it helps the reader keep their place.

| Content | Home | Elsewhere |
|---|---|---|
| Why one observation per child and word cannot separate interaction from chance | Introduction, second paragraph | one clause in "Item-Level Research"; nothing in "Role of AI" beyond what its three roles need |
| What replication buys | Introduction + "Role of AI" (the journal requires an explicit AI section) | Discussion "A Laboratory for Measurement" keeps only what is new there |
| The three research questions | The Present Study (state each once; fold the hypothesis into its question) | Results headings carry RQ labels |
| Why consistency was chosen | The Present Study (two sentences; Nuria asked for this) | not re-argued in Results |
| What the learners were and how they differed | Simulated Learners | Words and Training only says what the background words were |
| Word selection, repetitions, total training, word characteristics, OPC definition | Words and Training (just rewritten; treat as settled, small fixes only) | Human Data keeps only the children's data and ethics |
| Definition of the two measures | Outcome section (with Figure 2) | "Two Measures of Acquisition" owns WHY there are two |
| The analysis | Analytic Approach (the lead editor is rewriting this; do not rewrite it) | |
| Findings, each with at most one sentence of orientation | Results | |
| What the findings mean | Discussion | Results paragraphs that end in interpretation hand it to the Discussion |
| Limits | Limitations | |

The lead editor is rewriting P046 to P058 (Analytic Approach) and Appendix A, and redrawing
Figure 1. In the new Analytic Approach the reader will have met, in this order: the
decomposition as a two-way analysis of variance with replication; the split-half
comparison and reliability; why there are two measures; dimensions as a principal
components analysis of the table of interaction effects, each dimension giving every
learner a weight and every word a score; how many dimensions were kept (larger than chance
in the split halves, and in agreement across halves); and how a dimension was interpreted
(its learner weights against the three design factors, its word scores against word
characteristics, with a permutation of morphological families). Write your section so that
it uses those ideas by those names.

## What to produce

For your paragraphs, find and fix, in this order of importance:

1. Errors: a wrong number, a claim the design contradicts, a broken sentence, a dangling
   reference.
2. Edits that did not land: old terms from the table above, leftovers of deleted sections.
3. Open comments from co-authors on your paragraphs: for each, say what to change, give the
   replacement text, and draft a one- or two-sentence reply Nathan can post.
4. Passages a reading researcher would stop at: rewrite them so the idea is motivated
   before it is stated.
5. Repetition: within your section and against the rest of the paper. Say what to cut and
   where the surviving copy lives.

Then give a clean revised version of your whole section with every item applied, so Nathan
can read it straight through. It must connect to the sections before and after it.

Be prescriptive: where it is, what is wrong, exactly what to do. Prefer cutting to adding.
Do not pad, praise or hedge. Do not chase the word limit directly; cut because something is
said twice or does no work.

## Output format

Write ONE file, valid JSON, UTF-8, at the path given in your assignment:

```json
{
  "section": "short name of your section",
  "summary": "three to six sentences for Nathan: the state of this section and the main moves you propose",
  "items": [
    {
      "id": "INTRO-01",
      "paragraph": "P015",
      "where": "Abstract, Results, second sentence",
      "kind": "error | leftover | comment | clarity | cut",
      "priority": "must | should | consider",
      "now": "the present wording, quoted exactly, as short as will let him find it (or null)",
      "problem": "what is wrong, in one to three sentences",
      "do": "the instruction, prescriptive",
      "replacement": "the replacement text, complete and ready to paste (or null for a pure cut)",
      "comment_ids": [5],
      "reply": "a reply he can post to the co-author (only for kind = comment; else null)"
    }
  ],
  "revised": [
    {"paragraph": "P013", "heading": null, "text": "the revised paragraph, or the empty string if the paragraph is deleted"}
  ],
  "handoffs": ["anything another section must change for yours to work, one string each"],
  "words_before": 0,
  "words_after": 0
}
```

`revised` lists every paragraph of your section in order, including unchanged ones (copy
them through) and headings (put the heading text in `heading` and leave `text` empty). New
paragraphs get the id of the paragraph they follow plus a letter, such as `P028a`.
Check that the file parses (`python3 -I -c "import json,sys; json.load(open(sys.argv[1]))" <path>`)
before you finish. Your final message to the lead editor: the path, the number of items,
and anything you could not settle.
