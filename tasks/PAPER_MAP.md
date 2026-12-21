# Next draft of the SSSR paper: the map

Temporary working notes. This branch (`wip-paper-draft`, worktree `~/Code/2028-SSSR-wip`) holds
task lists, probes and scratch, and is pushed so nothing is lost again. It never merges into
`main`. Permanent changes (harness, code, docs) go through pull requests into `main` from their
own branches off `main`.

Started 2026-12-21 on the Mac (no GPU).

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
- [ ] 0.2 Latest paper: local copy, starting word count recorded.
- [ ] 0.3 `summary.md`: list every claim and number it asks the paper to carry, including X, the
      share of the interaction that all word features tested together explain.
- [ ] 0.4 Gaps: each figure, table or number in the paper that this repo cannot yet produce;
      sort each figure into case 1, 2 or 3 above.

### Phase 1: The variance story
- [ ] Find every place the 6% OPC result appears (abstract, research questions, results,
      discussion, conclusion).
- [ ] Reframe it: across every word-level feature tested, only X% of the interaction is
      explained. That raises questions about A: is a word-level acquisition point fine enough,
      or do we need letter-sound pairs within specific words? Is the definition of acquisition
      point itself in question?
- [ ] Confident and honest, without explaining the analysis in detail (few words).
- [ ] Done when X is the same everywhere, traces to a table or command, and the research
      questions, results and discussion tell one story.

### Phase 2: Tables, figures, citations
- [ ] Every table and figure is complete, referred to, and supports the section referring to it.
- [ ] Places where pointing to a table or figure would make the text clearer.
- [ ] Every reference cited, every citation in the references, formatted in the journal's style.

### Phase 3: The supplement map
- [ ] List every pointer to an appendix, blog, supplement, "available online" or outside source.
- [ ] Design the supplement's sections: everything promised, plus what moves out of the body to
      save words (probably the appendix).
- [ ] Output: a map of what moves where. Nothing cut yet.

### Phase 4: Cut to 5,000 words
- [ ] Count per the harness rule.
- [ ] Make the Phase 3 moves first, then trim line by line.
- [ ] Nothing promised is lost; no co-author's point is dropped without the owner's say-so.

### End: carry the changes to the Google Doc, together, from a diff.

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

## Waiting on the owner

- [x] Writing-rules harness instructions (arrived 2026-12-21)
- [x] Rebuilt probe scripts (arrived 2026-12-21, in `probes/`, never run here)
- [ ] The paper: Google Drive connector signed in, and a .docx upload
- [ ] `SUMMARY.md` of the 20 December analysis (`probes/rq3_joint_check/`). Not on this Mac yet.
- [x] The word-count rule: 5,000 (editor), counted as in `SSR_guide.html` rules 1 to 3
- [ ] Merge pull requests 13 and 14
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
