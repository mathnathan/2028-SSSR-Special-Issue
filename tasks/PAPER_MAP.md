# Next draft of the SSSR paper: the map

Temporary working notes. This branch (`wip-paper-draft`, worktree `~/Code/2028-SSSR-wip`) holds
task lists, probes and scratch, and is pushed so nothing is lost again. It never merges into
`main`. Permanent changes (harness, code, docs) go through pull requests into `main` from their
own branches off `main`.

Started 2026-12-21 on the Mac (no GPU).

## The desktop is back (28 December 2026)

The RTX 5080 workstation can be reached again, and nothing on it was lost: the 384 trained runs,
every table made from them, the original writing guide and the outputs of the exploratory analyses.
Where a line below says something is lost, this section holds instead.

- **The approved paper** is the Google Drive file `SSR_2028_manuscript_final.docx`
  (ID 1-UJuSIh3_L0Xs4vBtb9ayzTBY18SvKCJ), read and approved by the co-authors. The copy in
  `paper/drafts/` is that file as downloaded on 28 December. `paper/manuscript.md` has the same
  text: the authors' last edits (affiliations, one accent, one word of the abstract, three labels
  of Table 2) are carried into it, and it counts 5,000 words.
- **The paper's numbers agree with the tables.** `probes/manuscript/check_numbers.py` rebuilds
  57 phrases of the Word file from the tables, and finds all 57. With a 25% error planted in the
  tables it finds none.
- **Originals that replace rebuilt files:** `SSR_review.html`, the six review files in
  `probes/manuscript_review_2026-12-14/out/`, with its audit and its copy of Figure 1, and the
  outputs beside the scripts in `probes/rq3_joint_check/`.
- **Laptop files that stay:** the submission guide `SSR_guide.html`, which is fuller than the
  desktop's (kept as `tasks/inputs/SSR_guide_2026-12-12_desktop.html`), and `draw_measures.py`,
  which draws the approved Figure 2 (the desktop's is `draw_measures_2026-12-13.py`).
- **Left on the desktop:** the Chee et al. (2020) norms and `predictors.parquet`, which holds
  values copied from them. Their terms have not been checked.
- **The writing guide:** pull request 15 brings in the original with the rulings of 21 December
  and replaces pull request 13.

**The supplement is written and built** in `paper/supplement/`, from `tasks/SUPPLEMENT_MAP.md`:
seven sections, 19 tables and three figures. The verb `lexlearn supplement` writes its computed
tables.

## Why this exists

Work done on another machine (the RTX 5080 workstation) was never committed and is out of reach
for this deadline. Treat it as lost. The owner will merge with it when it comes back, so every
rebuilt or inferred piece is logged in the rebuild ledger below.

## Objective

The next draft of the paper: the variance story completed; every table, figure and citation in
order; a supplement that holds everything the paper promises; the body at or under 5,000 words,
counted the way the paper's word limit is measured. All in the paper's existing plain, clear
voice, and keeping the concerns raised by the co-authors.

## Standing decisions

- **The paper is edited locally only.** The source is a Google Doc. We work on a local copy. The
  Google Doc is changed only at the very end, together, from an explicit diff.
- **Co-authors' concerns live in the doc's comments**, mostly resolved, often with the owner's
  replies. Resolved comments count. Get them through the Google Drive connector (to be
  connected) and a .docx export; check which one actually carries resolved comments.
- **Branches:** pull requests into `main` for anything permanent; never push to `main` directly.
  Probes, tasks and temp work go on `wip-paper-draft`, committed and pushed. On this branch
  only, `probes/` is committed (the owner's override of hard rule 2, to avoid losing them).
- **Run outputs are lost too.** `runs/` and `data/derived/` were only on the other machine;
  none exist on this Mac (checked 2026-12-21). Retraining on the laptop is not possible.
- **How to handle a figure, cheapest first:**
  1. Only the caption changed: it is doc text, keep the original image.
  2. Text drawn inside the image changed: read the data back from the image and redraw. Read-back
     values are approximate and never become a number in the paper.
  3. The data or analysis changed: rebuild the code, test it on `synthetic.py` arrays, and wait
     for real runs (the other machine, or a rented GPU if the deadline forces it).
  The paper's numbers stay as stated: they came from real runs.
- **Rebuilding code:** infer it from the paper and context clues; ask the owner when clues run
  out.

## Phases (in order)

### Phase 0: Rebuild the starting state
- [ ] 0.1 Writing-rules harness. Built 2026-12-21; waiting for the owner to merge.
      - [x] Instructions received (`tasks/inputs/harness-setup-instructions.md`). No committed
            guide or check exists on any branch on GitHub (checked).
      - [x] Pull request 13 (`writing-guide-rebuilt`): the guide as recorded, the owner's style
            rules in `.claude/rules/style.md` (repo only, his ruling), and the check. The check
            warns and never blocks, catches the em dash, and is registered. Measured live.
      - [x] Pull request 14 (`retire-four-words`): the four retired words reworded in prose on
            `main`, 27 lines in six files. Five outline passages are for the owner to read.
      - [ ] Owner merges 13 and 14.
      - [x] Submission guide rebuilt: `SSR_guide.html` on this branch, 46 rules, each marked
            with its source. Limit: 5,000 words (editor). Published count leaves out the
            abstract, references, tables and footnotes. Our strict reading counts captions
            and appendices until the editor says otherwise.
      - [ ] Owner compares rules 1 to 6 with the publisher's page in a browser (it refused
            automated reading), and settles the open questions at the end of the guide.
      - [ ] New sessions should start in `~/Code/2028-SSSR-Special-Issue` and accept the trust
            dialog once, so the repo's hooks, rules and permissions load.
- [x] 0.2 Latest paper. Exported from the Google Doc on 2026-12-21.
      - Source: `paper/source/SSR_2028_manuscript_2026-12-21.docx`. Never edited.
      - Working copy: `paper/manuscript.md` (pandoc 3.9). All edits happen here.
      - Counter: `python3 -I probes/manuscript/word_count.py`. It follows the rule on the
        paper's own title page: main text, appendix and figure captions count; abstract,
        references and tables do not.
      - **Starting count, 2026-12-21: 8,326 counted (main text 7,771, Appendix A 253, figure
        captions 302). Limit 5,000. Over by 3,326.** The title page still says 7,496, which
        is stale. The abstract has 267 words against a limit of 200.
      - The Word export carries one comment only (the owner's open note of 15 December on
        the cut). Resolved comments are not in it. The comments as of 14 December are in
        `probes/manuscript_review_2026-12-14/comments.txt`. Later ones need the Google Doc:
        the owner signs in with `/mcp`, claude.ai Google Drive, account nathan@emelex.ai.
- [x] 0.3 `SUMMARY.md` read (`probes/rq3_joint_check/SUMMARY.md`). What it asks the paper to
      carry is listed under Phase 1.
- [ ] 0.4 Gaps: each figure, table or number in the paper that this repo cannot yet produce;
      sort each figure into case 1, 2 or 3 above. First findings, from reading the paper:
      - The text cites five figures (1 design, 2 measures, 3 the two sides of a dimension,
        4 learner weights, and the consistency figure). The caption list has four, and
        numbers them differently. Display copies of all five are in
        `tasks/inputs/figures-display-copies/`.
      - Results for research question 3, Table 2, Table 3, Appendix A and the captions still
        use the earlier vocabulary (alignment, component, pattern, planted, null matrix,
        examples) where the rest of the paper says correlation, dimension, word scores.
      - One retired word is still in the paper, in the sentence after Equation 2.
      - "Discussion" is bold text, not a heading. One heading is empty.
      - Many works cited in the text are missing from the reference list. Detail in Phase 2.

### Phase 1: The variance story

What `SUMMARY.md` gives (all exploratory, from probe scripts, tables on the desktop):

- Consistency: r = .25 with the first dimension on the acquisition point, 6% of the variance.
- The paper's four characteristics together: R-squared .15, .15, .01 (acquisition point) and
  .07, .01, .02 (relative acquisition point).
- 172 standard word characteristics, flexible fit, families held out: 82% of overall word
  difficulty; 30%, 17% and 19% of the three dimensions on the relative acquisition point.
  No single characteristic above r = .25.
- A total that no rotation changes: 24% of the interaction on the relative measure.
- The rest is lawful: morphological relatives agree (.51, .45, .45); the ten most similar
  words predict a word's score (r = .48, .38, .40).
- Unit size: the vowel leads for dimension 1 (.19 against .11 for the whole word).
- The acquisition point has two parts, first correct reading and later misreading, and
  they carry different interactions (for background words, 48% against 10% explained).
- Draft sentences for the research question, results, discussion and limitations are in
  its section 10. Wording to avoid is in 10.5.

**The fork to settle first.** Hard rule 2 says no manuscript number may come from a probe,
and the summary's own section 11 says the same. The tables these numbers came from are on
the desktop, so no verb can produce them now. The owner decides how the paper may carry
them: labelled as exploratory with the scripts in the supplement, or held until the desktop
is back.

- [x] Owner settles the fork above. **Ruling, 2026-12-21:** the desktop analysis cannot be
      reached before the deadline, so the paper carries these results as exploratory comments
      that surround the study, not as formal claims. Open with the prediction about OPC, then
      "this led to a broader question", then the directions it opens. New text replaces
      existing text. Don's text is the scaffolding. The neighbor analysis stays as Don wrote
      it, as a potential mechanism, with no stronger claim; a follow-up paper will test it.
- [x] Draft written: `paper/drafts/phase1_new_text.md`, blocks A to H, each marked with the
      lines it replaces. Counted text 1,366 to 1,345 words. Round numbers in the main text,
      exact ones for a new Supplement S6.
- [x] **Ruling on register, 2026-12-21.** The first drafts read as robotic because the reply
      rules (one idea per sentence, about 150 words) were applied to the paper. The paper is
      connected prose in Don's register. The rule, with a model passage, is in
      `.claude/rules/style.md` under "The manuscript" (pull request 13, commit `7e49605`), and
      the prompt reminder now carries it. Every phase after this one follows it.
- [x] Draft rewritten in that register (third version). Counted text 1,366 to 1,541 words,
      175 more. `paper/drafts/phase1_old_vs_new.html` shows the paper and the draft side by
      side. Phase 4 must recover the 175 as well as the 3,326.
- [x] Owner approved the draft (2026-12-21, "I accept"). All eight blocks are applied to
      `paper/manuscript.md`. Count by the paper's rule: 8,501, over the limit by 3,501.
- [x] The body now tells one story with one set of terms. What still uses the earlier terms
      is all outside the body and belongs to Phase 2: Appendix A (line 276), Tables 2 and 3
      and their notes (lines 321 to 339), and the figure captions (lines 408 to 424).
- [ ] Find every place the 6% consistency result appears (abstract, research question 3,
      Interpreting a Dimension, Results, Discussion, Limitations, Conclusion, Table 3).
- [ ] Reframe: the characteristics that explain four fifths of overall word difficulty
      explain a sixth to a third of the interaction. Then the open questions: is a
      word-level acquisition point fine enough, or do we need letter-sound units within
      specific words? Is the definition of the acquisition point itself in question?
- [ ] Confident and honest, in few words. The full analysis goes to the supplement.
- [ ] Done when the numbers are the same everywhere, each traces to a named source, and
      the research questions, results and discussion tell one story.

### Phase 2: Tables, figures, citations
- [ ] Every table and figure is complete, referred to, and supports the section referring to it.
- [ ] Places where pointing to a table or figure would make the text clearer.
- [ ] Every reference cited, every citation in the references, formatted in the journal's style.

**Inventory taken 2026-12-21, after Phase 1 (read only, nothing changed yet).**

Citations (28 references, 40 distinct citations):

- Cited but missing from the list (14): Gollob 1968; Harm & Seidenberg 1999; Kearns et al.
  2016; Kellenberger et al. 2024; Rueckl & Seidenberg 2011; Seidenberg 2005; Seidenberg 2017;
  Seidenberg et al. 2020; Steacy et al. 2021a; Steacy et al. 2021b; Tucker 1951; Venezky
  1999; Ziegler & Goswami 2005. Don pasted six of these in full in a comment of 6 December
  (Ziegler, Venezky, Seidenberg 2005 and 2017, Rueckl, Seidenberg et al. 2020), in
  `tasks/inputs/comments_2026-12-21_parsed.json`.
- Year mismatch: the data statement cites Compton et al. 2025; the list and the text have 2026.
- In the list but never cited: Biemiller & Slonim 2001.
- Format: two author lists cut with an ellipsis (Compton 2026; Steacy 2022); three entries
  still underlined from accepted suggestions (Perfetti 2007; Share 1995; Steacy 2020); two
  with a doubled period (Compton 2026; Petscher 2020); two DOIs in doubled brackets.
- Placeholders: "[link]" (line 170), "[repository DOI; anonymized link for review]" (186),
  "[Companion paper.]" in the reference list (258).

Figures (the text means five, the caption list has four):

| The text cites | What it is | Caption list now | Image |
|---|---|---|---|
| Figure 1 | Design and the split-half comparison | Figure 1, earlier terms | in the Word file |
| Figure 2 | The two measures | Figure 2 | in the Word file |
| Figure 3 | The two sides of a dimension | no caption | display copy only |
| Figure 4 | Learner weights | captioned as Figure 3, earlier terms | in the Word file, earlier labels |
| Figure 4A to 4C | Consistency | captioned as Figure 4, earlier terms | in the Word file, earlier labels |

- The consistency figure must become Figure 5 in the text and the caption list.
- A stray second copy of the Figure 2 image sits at the end of the file.

Earlier terms outside the body: Appendix A (line 276), Tables 2 and 3 with their notes (321 to
339), every figure caption (408 to 424). The review of 14 December holds revised wording for
Tables 2 and 3, their notes, and the captions of Figures 3 and 4
(`probes/manuscript_review_2026-12-14/out/results.json`, paragraphs P153 to P189).

**Done 2026-12-21 (commit `5487df6` and the one after):**

- [x] Step 1. Five figures, numbered in the order the text cites them. The consistency figure
      is Figure 5 in the text and the captions. A caption is written for Figure 3. The stray
      second copy of the Figure 2 image is gone.
- [x] Step 2. Tables 2 and 3, their notes, Appendix A and all five captions use the paper's
      terms (from the review's wording where it had some). Table 1's column reads "Total
      presentations". The word the guide never writes is gone from the sentence after
      Equation 2. A few leftover terms in the Discussion are fixed. The empty heading is
      removed and "Discussion" is a heading at the level of Method and Results.
- [x] Step 3. Mentions checked against content. Added: Figure 1 at the first statement of the
      crossed design (it was first cited after Figure 2); Table 1 where the training totals are
      given; Table 2 where the typical effect and single-run reliability are given; Table 3
      where the correlations with the design factors are given; Figures 2B and 2C where the
      two cases are explained; Appendix A at the split-half comparison and the retention rule.
- [x] Step 4. References. Every citation has an entry and every entry is cited (39, plus the
      "[Companion paper.]" placeholder). Thirteen entries added, each checked against a
      publisher, Crossref, PubMed or ERIC record; two cut-short author lists completed; DOIs
      added; link residue removed; Biemiller & Slonim (2001) removed as uncited; the list
      sorted. In the text, Rueckl & Seidenberg is now 2009 (the book's year; 2011 is the
      e-book) and Compton et al. is 2026 throughout.

For the co-authors to confirm (none blocks the next phase):

| Who | What |
|---|---|
| Jay | Rueckl & Seidenberg (2009): last page 133 or 134. Don gave 101 to 133; one source gives 134. |
| Laura | Steacy et al. 2021a is taken to be the Child Development paper and 2021b the Learning Disability Quarterly paper. They are the only two first-author papers of 2021. Strict APA 7 would write "Steacy, Edwards, et al. (2021)" and "Steacy, Petscher, et al. (2021)" because the author lists differ. |
| Don | Compton et al. (2026): the forms "Patton-Terry, N." and "Cooper Borkenhagen, M. J." (the publisher's index has the second as "Borkenhagen, M. J. C."). |
| Nathan | Kim et al. (2026) is cited for item response models, but it uses mixed-effects location scale models of naming times. Reword the sentence or cite another source. |
| Nathan | What "[Companion paper.]" should be; the "[link]" in the Discussion; the repository DOI. |
- [x] Step 5. No figure needs redrawing from data. See the table below.

Figure files after this pass (`paper/media/`):

| Figure | File | Labels | In the Google Doc now? |
|---|---|---|---|
| 1 | `image2.png` (2,048 px wide) | current | yes |
| 2 | `figure2_measures.png` (4,096 px) | current | **no, the Doc has the earlier drawing** |
| 3 | `figure3_dimensions.png` (2,576 px) | current | **no, must be added** |
| 4 | `figure4_learner_weights.png` (2,505 px) | current | **no, the Doc has the earlier labels** |
| 5 | `figure5_consistency.png` (2,637 px) | current | **no, the Doc has the earlier labels** |

At 6.5 inches wide these are 315 to 630 dots per inch: enough for the journal's 300 for
greyscale, short of its 1,200 for line art. Vector files need the drawing scripts on the
desktop, or a rebuild, and can wait for acceptance.

Cost in words: the paper's own rule counts the appendix and the captions. Appendix A went from
253 to 353 words (symbols that were never defined are now defined) and the captions from 302
to 513 (a fifth caption, and fuller ones). The count is 8,829. Phase 3 decides whether the
appendix moves to the supplement.

Noticed for later phases:

- The Method reports the F test's result, and the Results report it again (Nuria's concern
  that findings belong in Results). A Phase 4 cut.
- Supplements are first cited in the order S1, S3, S2. Phase 3.
- Table 1 names learners "e2d2b"; the figures label them "E2 D2" with hatching. Harmless,
  but one style would be cleaner.

**Owner's rulings, 2026-12-21 (after Phase 2):**

- The companion paper is no longer referenced. Done: the "[Companion paper.]" entry is out of
  the reference list.
- No text points to the analysis that relates BRIDGE to children. Done: two sentences
  removed, one in The Role of Artificial Intelligence ("BRIDGE's correspondence to children's
  word reading is evaluated in Supplement 1") and one in A Laboratory for Measurement
  ("BRIDGE's correspondence to human readers rests on [link]"). The sentence in Limitations
  that proposes a test with children is future work, not that analysis, and stays.
  **Phase 3 must leave any such comparison out of the supplements.**
- An architecture figure, in the paper or a supplement. Done as Figure S1 of Supplement S1:
  `paper/supplement/figureS1_architecture.{png,pdf,eps}` with its caption in
  S1.1 of `paper/supplement/supplement.md`, drawn by
  `probes/figure_architecture/draw_architecture.py`. The Method points to it. Facts come from
  `docs/bridge.md` (BRIDGE at the commit the study used), not from the BRIDGE repository's
  main branch, which has since changed (position coding and the output reader). The website
  could not be read (it is drawn by script). Moving the figure into the paper would make it
  Figure 1, shift the other five, and add its caption (about 130 words) to the count.

### Phase 3: The supplement map
- [x] List every pointer to an appendix, blog, supplement, "available online" or outside source.
- [x] Design the supplement's sections: everything promised, plus what moves out of the body to
      save words (probably the appendix).
- [x] Output: a map of what moves where. Nothing cut yet. **`tasks/SUPPLEMENT_MAP.md`**, written
      21 December against the paper at `18c25bd`. **Approved by the owner on 21 December and
      applied to the local paper**: appendix to Supplement S4
      (`paper/supplement/supplement.md`), supplements renumbered S1 to S7 in order of
      first mention, new titles, one pointer dropped. Count now 8,468 (3,468 over).

Owner's ruling of 21 December: the full supplements will be produced before submission, so the
map weakens no pointer for want of the trained runs.

What the map proposes (none of it applied to the paper yet):
- One supplement document, seven sections in the order a reader meets them: S1 learners, words
  and training; S2 how training runs differ (was S3); S3 the acquisition point and testing
  occasions (was S2); S4 statistical details (was Appendix A); S5 checks on simulated data;
  S6 full results on both measures (was S4); S7 exploratory analyses (was S6).
- Appendix A moves to S4: 353 counted words fewer (8,823 to 8,470).
- The pointer at line 114 to the exploratory supplement is dropped, so first citations run in
  number order.
- The supplement can receive about 1,100 words from the body, the appendix included. About
  2,700 more must come from the prose in Phase 4.
- Seven questions for the owner, in the map's section 7: the appendix; one document or several;
  leave from the d-ELP rightsholder to share word-level files (line 172 offers the word scores);
  whether S1 sets the two levels of exposure beside children's vocabularies; masking for review;
  the terms of the Chee norms; the third scale.
- Kept out of S7: the summary's comparison of the dimensions with children's item difficulty.

Owner's answers (21 December): move the appendix, yes. Don approves sharing the word-level files
built from the d-ELP (keep a note from Don in writing). The word list is a data file in the
repository, not printed in the supplement. Children's vocabularies stay out of S1. The form is
one supplement document (PDF, marked for review) plus data files in the repository, because the
publisher says research data are not supplemental material. The publisher's rules are in
section 9 of the supplement map.

Still open from Phase 3: masking the supplement for review; the terms of the Chee norms; naming
the English Lexicon Project in the data availability sentence; Nathan to read the journal's own
instructions page on the publisher's site in a browser (it refuses automated reading).

### Phase 4: Cut to 5,000 words
- [x] Count per the harness rule: 8,468 before the cut (`probes/manuscript/word_count.py`).
- [x] A proposed cut is written as 115 edits, each with its reason
      (`probes/manuscript/phase4/edits.py`). `build.py` beside it applies them to a copy and
      never writes `paper/manuscript.md`. With every edit accepted the count is 4,997 and the
      abstract is 199 words. By section: Introduction 947, Method 1,458, Results 1,206,
      Discussion 1,174, figure captions 212.
- [x] This is the second version. The first (137 edits, commit `ff41144`) met the limit, but it
      cut the sentences that say what the results mean. The second takes more from the Method
      and the captions and gives the words to interpretation, transitions and co-authors' points.
- [x] The owner reads the cut as suggestions in a Google Doc of their own, private to them:
      "SSR_2028_manuscript (proposed cut to 5,000 words, SECOND VERSION, 21 Dec)", made from
      `paper/drafts/phase4_proposed_cut.docx` by `to_docx.py`. Each suggestion carries a comment
      with its reason. The official document is untouched. The copy of the first version is
      renamed SUPERSEDED.
- [x] The owner accepted the edits (21 December 2026). They are in `paper/manuscript.md`, with
      the inline symbols as equations. The count was 4,995, and is 5,000 after the
      final pass; the title page says so. `build.py`
      reads the text from before the cut, which is `paper/manuscript.md` at commit `cfb3a17`.
- [ ] Nothing promised is lost; no co-author's point is dropped without the owner's say-so.
      The 11 edits marked "Judgment cut" remove content and not repetition. The first two to
      restore if words come free, both Don's: the last sentence of the Conclusion, on
      predictions for children, and the end of the dyslexia paragraph.

What the cut changes beyond length, for the phases after it:

- All five figures stay, with their numbers.
- The sections Two Measures of Acquisition and A Laboratory for Measurement are gone. The reason
  for two measures follows the definition of the second measure in Outcome Measures; a
  laboratory and not a stand-in for children opens Implications for Research With Children.
- Kim et al. (2026) and Tukey (1949) are no longer cited, and their reference entries are struck.
- Three corrections come with it, for the owner to confirm: the caption of Figure 2 (settled on
  21 December with the new drawing, below), the reason for the blend on the acquisition point (the two
  design factors account for similar variance, not the two dimensions), and BRIDGE described as
  built on the transformer, the architecture behind current language technologies.
- The passages a supplement must now carry are listed at the end of `tasks/SUPPLEMENT_MAP.md`.
- Two ways to buy words back, neither used: ask the editor whether figure captions count
  toward the 5,000 (212 words), and put the definitions of the word characteristics in a table.

### End: carry the changes to the Google Doc, together, from a diff.

- [x] Dry run. The official document is a Word file in Drive, which the Drive connector cannot
      edit. `probes/manuscript/final/official_docx.py` writes every difference between it and
      `paper/manuscript.md` into a copy of it, `paper/drafts/official_with_changes.docx`, as
      tracked changes by Nathan Crock. Checked: rejecting all gives the official file back,
      accepting all gives the manuscript, 22 equation objects, the tables keep their frames. The
      test copy in Drive is "DRY RUN 2 SSR_2028_manuscript (test copy, not the official file)".
- [x] Figure 2 redrawn and accepted by the owner (21 December). It says that words 1 to 3 are
      delayed by the slow start and that this is gone in panel C, while the real difference on
      word 4 remains. `probes/figure_measures/draw_measures.py` draws it. It is in the
      manuscript and in `official_with_changes.docx`.
- [x] Figure 5, accepted by the owner (21 December): a new y-axis label, "Effect of broader exposure on relative difficulty
      (doublings)", with "harder" and "easier" at the zero lines. Made by
      `probes/figure_measures/relabel_figure5.py` from `figure5_consistency_old_label.png`,
      since the tables behind it are lost. It is in the manuscript, with a matching caption, and
      in `official_with_changes.docx`. The owner did not want another test copy in Drive, so
      DRY RUN 2 there has the earlier Figures 2 and 5.
- [ ] Before the real step: download the official file again and compare it with
      `paper/source/`. If it changed, run the tool on the new copy.
- [x] The official document is not overwritten (owner, 21 December). Uploading a new version
      would remove every resolved comment from it (Google's help page on Office editing, answer
      9276408), a copy made in Google Docs does not keep them, and the Word file holds only the
      open one. So `SSR_2028_manuscript.docx` stays as it is, as the record of the comments.
- [x] The finished version is a new file in the owner's Drive, `SSR_2028_manuscript_final.docx`
      (ID 1Xk3cwL492tsdkVwyWvSAcFYfTWSyiJRk), the same bytes as
      `paper/drafts/official_with_changes.docx`, private until the owner shares it. From here on
      it is the current text: read it again before changing `paper/manuscript.md`.
- [x] The owner accepted every suggestion in that file (21 December, late evening). Its text then
      equalled `paper/manuscript.md`, with 22 equation objects and nothing left of the struck ones.
- [x] Final pass on the live file. `probes/manuscript/final/last_pass.py` puts the corrections into
      a copy of it, `paper/drafts/SSR_2028_manuscript_final.docx`, and `paper/manuscript.md` has the
      same ones: the two Steacy et al. (2021) papers cited as APA has it for different co-authors,
      the article number of Schmalz et al., one sentence in the note of Table 2, italics,
      apostrophes, page breaks, indents, spacing. The count is exactly 5,000. All 30 references
      with a DOI agree with Crossref; the seven without one were not checked again.
- [x] That corrected file is in Drive as `SSR_2028_manuscript_final_v2.docx`
      (ID 1-UJuSIh3_L0Xs4vBtb9ayzTBY18SvKCJ), private, with no pending suggestions. It is the
      current text and the one to share; `SSR_2028_manuscript_final.docx` is superseded.
- [ ] For the authors: the DOI placeholder in the data availability statement; affiliations are
      not numbered in order of appearance; "Gutierrez" on the title page, "Gutierrez" with an
      accent in the references; the wording on AI use.
- [ ] The owner shares the v2 file with the co-authors and asking them
      to stop editing the old one.
- [ ] After accepting: look for leftover pieces of the five display equations that were struck
      (Equation 2 and A1 to A4). Google does not mark their subscripts when it saves to Word.
- [ ] The title page says Claude Code ran Opus 5.5. Fable 5.2 and Opus 5.6 also edited the text:
      the owner decides the wording.

- [ ] **Changes to the official document appear under the owner's name, Nathan Crock**, and the
      reasoning comments stay out of it. The private review copy keeps the label "Claude", which
      `AUTHOR` in `probes/manuscript/phase4/build.py` sets. Test on a private copy that the name
      shows correctly before the official document is touched.
- [ ] **Every symbol in the prose that comes from an equation is an equation object** in the
      official document, not italic text with subscripts (owner, 21 December 2026). In the Word
      file of 21 December the displayed equations are objects and the inline symbols are not.
      - The sentence after Equation 1: A_{\theta ws}, w, \theta, s, \mu, \alpha_{\theta},
        \beta_{w}, H_{\theta w}, \varepsilon_{\theta ws}.
      - Words and Training: round(log_2(f + 2)), the f that follows it, and 2^{24}, which is
        already an object in Table 1 but not in the text.
      - The same rule for every symbol in the supplements, S4 above all.
      - Statistics reported in the text (r, p, F, \rho, SE) stay italic or plain text, as APA
        style has them, unless the owner says otherwise.
      How: when the accepted edits go into `paper/manuscript.md`, write these symbols as `$...$`,
      which pandoc turns into Word equation objects. Before the final edit, test on a private
      copy that the objects survive the route into the official document; if they do not, they
      are entered there by hand. Last check: count the objects against this list.

## Across every phase

No invented words or jargon; everything plain for a reading researcher; one clear story from
start to finish. The research outline still governs the science.

## Reference material from the review of 14 December

The owner's ruling (2026-12-21): the rebuilt review is a reliable pointer to the work done so
far. Use it as context and look things up in it as needed. It describes the paper as it stood on
14 December. The Google Doc has moved on since, so the Doc is the current text.

- `SSR_review.html`: the review page, 17 sections. It holds the story of the paper, the
  agreed vocabulary, the decisions left to the owner, and a pass over every section.
- `probes/manuscript_review_2026-12-14/out/*.json`: the same review as data. Six files: intro,
  method, analytic, results, discussion, audit. Each has `items` (what was wrong and what to
  do) and `revised` (the rewritten paragraphs). Item bodies are mostly missing; the revised
  text is complete.
- `probes/manuscript_review_2026-12-14/comments.txt`: the 23 co-authors' comments as of
  14 December, with the paragraph each sits on.
- `tasks/inputs/figures-display-copies/`: seven figure pictures at viewing size. Two carry old
  labels, and Figure 1 is cut from a screenshot. Not submission quality.

### The co-authors' concerns to protect when cutting

From `comments.txt`. A cut must not undo the answer to any of these.

| Who | Concern |
|---|---|
| Jay Rueckl | The analysis lost him: what the components are, what analysis finds them, and why they are read as learner properties (comments 15, 22). He asks for a plain account of the strategy before the detail. |
| Jay Rueckl | Use "orthographic-phonological consistency". In this literature an orthographic neighborhood is defined by spelling alone (comment 4). |
| Jay Rueckl | Define a term before using it: checkpoints, pace, threshold (comments 6, 17, 18). Drop what a reader does not need (comment 10). Give Method a heading at the level of Results (comment 13). |
| Jay Rueckl, Nuria Gutierrez | The two measures are the acquisition point and the relative acquisition point. Both need describing (comments 8, 16, 20). |
| Nuria Gutierrez | Findings belong in Results, not Method (comments 7, 12). Give a stronger reason in the Introduction for choosing consistency as the main predictor (comment 5). Explain the F statistic, perhaps in a footnote (comment 19). |
| Donald Compton | The abstract is probably too long (comment 1). |
| Laura Steacy | Say what "it" refers to: the interaction variance (comment 3). |
| Nathan Crock | The 3,993 needs calculating again (comment 0). The note on completed training runs goes to Supplement 2 (comment 11). |

### The fuller comment history, pasted from the Doc's panel on 2026-12-21

`tasks/inputs/comments_2026-12-21_from_doc_panel.txt` is the owner's paste (first comment of
each thread, some replies, untidy). `comments_2026-12-21_parsed.json` is the same sorted into
280 threads: 55 comments and 225 suggested edits. The Drive connector reads the paper's text
but returns no comments, because the paper is a Word file edited in Google Docs.

**The owner's ruling (2026-12-21):** the rewrite largely follows Don's rewrites and edit
history. His style is well respected in the field. The rewrite must also meet every
co-author's concern below.

What each co-author keeps asking for:

| Who | The pattern in their comments |
|---|---|
| Jay Rueckl (24 comments) | Define every term before using it. Give the plain strategy before the detail. Use the field's terms with the field's meanings (consistency, neighborhood, naming, word family). Keep each claim to the characteristics we studied. Drop what a reader does not need. OPC is one definition of consistency among many, and not the most common. |
| Nuria Gutierrez (12 comments, 22 edits) | Plain, familiar terms. Findings in Results, definitions in Method. A stronger reason in the Introduction for choosing consistency. A figure or an example for an important idea. |
| Laura Steacy (4 comments, 8 edits) | Frame the abstract in language most readers know. Avoid words that imply meaning (vocabulary). Say what a pronoun refers to. Gloss the two depth factors as orthographic and phonological processing. |
| Donald Compton (7 comments, 72 edits) | Ground every term for the journal's readers. Frame findings in developmental theory. After a result, say what it suggests ("Although the magnitude was modest, these findings suggest"; "Of particular theoretical interest"; "From a developmental perspective"). Procedural detail is of less concern to these readers and can go to the supplement. |

Where Don's hand is in the passages Phase 1 touches (from his accepted edits):

- Results, research question 3: the interpretive sentences that close paragraphs 1 to 5
  (working copy lines 138, 140, 142, 144, 146).
- Discussion: the opening paragraph (150), Learner Differences (154, 156), and by its style
  the consistency section (162 to 166).
- The abstract's conclusion (32), the Introduction's first two paragraphs (38, 40), and the
  Conclusion (182).

## Waiting on the owner

- [x] Writing-rules harness instructions (arrived 2026-12-21)
- [x] Rebuilt probe scripts (arrived 2026-12-21, in `probes/`, never run here)
- [x] The paper as .docx (arrived 2026-12-21)
- [x] `SUMMARY.md` of the 20 December analysis (arrived 2026-12-21)
- [x] Google Drive connected (nathan@emelex.ai). It reads the paper but returns no comments,
      so the owner pasted the comment panel by hand (2026-12-21)
- [x] The ruling on exploratory numbers (given 2026-12-21, see Phase 1)
- [x] Approval of the Phase 1 draft (given 2026-12-21)
- [x] The word-count rule: 5,000 (editor), counted as in `SSR_guide.html` rules 1 to 3
- [ ] Merge pull requests 15 and 14, and close 13, which 15 replaces
- [ ] The open questions at the end of `SSR_guide.html` (what the 5,000 counts; any other
      rule from the editor or the call; keywords; the AI statement)

## Rebuild ledger

What was rebuilt or inferred here rather than recovered, for the merge with the other machine.

| Date | What | Rebuilt from | Confidence | Where |
|---|---|---|---|---|
| 2026-12-21 | `.claude/rules/writing.md` | Outline recorded in the harness instructions, copied as given | Outline certain; body text missing | PR 13 |
| 2026-12-21 | `.claude/hooks/writing_check.py` | New script from the recorded behaviour; events, file types and blocking are a proposal | Behaviour likely; code is new | PR 13 |
| 2026-12-21 | `probes/rq3_joint_check/` (10 scripts), `probes/figure_measures/relabel_data_figures.py`, `probes/manuscript_review_2026-12-14/` (4 files) | Session logs; `front.py` and `make_analytic.py` lack five later small edits | Word for word, but never run here | this branch |
| 2026-12-21 | `.claude/rules/style.md` | Summaries of the owner's user-level rules, 1 and 3 November | Summary only | PR 13 |
| 2026-12-21 | `SSR_guide.html` | The journal's instructions on the Society's site, publisher pages, the editor's limit. Not the 26 rules of the desktop's page | New page, sources marked | this branch |
| 2026-12-21 | Prose rewording of the four retired words | The guide's word list; the outline's names for the two measures | Desktop may have reworded differently: expect conflicts | PR 14 |

## Known to be on the desktop only

From the harness instructions, section 10. None of it is rebuilt.

- Branch `writing-guide-for-reading-researchers` at `7ce518b9`: the real guide and check.
- `SSR_guide.html` (26 submission rules) and `SSR_review.html` (148 review items).
- `probes/figure_measures/draw_measures.py` and `draw_method_and_dimensions.py`, which drew the
  new Figures 1 and 2 and the dimensions schematic, and the figures they wrote.
- `probes/manuscript/ms_numbers.py`.
- The outputs of `probes/rq3_joint_check/`, the Chee norms and `predictors.parquet`.
- Claude's project memory on the desktop and `~/.claude/CLAUDE.md`.
