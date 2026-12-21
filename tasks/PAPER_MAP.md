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
- [ ] 0.1 Writing-rules harness: install into `.claude/` (pull request). Confirm the exact
      word-count rule is in it; if not, ask the owner.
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

## Waiting on the owner

- [ ] Writing-rules harness instructions
- [ ] The paper: Google Drive connector signed in, and a .docx upload
- [ ] `summary.md`

## Rebuild ledger

What was rebuilt or inferred here rather than recovered, for the merge with the other machine.

| Date | What | Rebuilt from | Confidence | Where |
|---|---|---|---|---|
