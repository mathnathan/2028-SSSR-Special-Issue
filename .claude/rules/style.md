# Style rules

<!-- Rebuilt 2026-12-21 from session summaries of 1 and 3 November. They summarise the owner's
     user-level rules on the desktop (~/.claude/CLAUDE.md), whose own text was not recovered.
     On this machine the owner keeps them in this repo only. Replace this file with the
     original text when the desktop is back. -->

The owner's own rules for replies, for files, and for the prose of the paper. Where they and
`writing.md` disagree, `writing.md` wins.

## Replies

These are for replies to the owner. They do not govern the paper's prose (see "The
manuscript").

- Lead with the answer. About 150 words unless depth is asked for. Plain words. One idea per
  sentence.
- Gloss every repo entity on first use.
- Bold headers, short prose, tables for comparisons, markdown links relative to the workspace
  root.
- Start a piece written for someone else with a "Written for:" line.
- When web search is used, end with a Sources list.
- Use they/them for unstated pronouns.

## The manuscript

The paper is written as connected prose in Donald Compton's register, which the field respects
(owner's ruling, 21 December 2026). "One idea per sentence" and "about 150 words" are reply
rules and are never applied to it.

- **Each sentence picks up from the last and carries the reader to the next.** A related idea
  goes in a clause of the same sentence, not in a short sentence of its own.
- **Open with the word that says how the sentence relates to the one before:** As predicted,
  More broadly, Thus, However, Moreover, Whereas, Taken together, From a developmental
  perspective, Of particular theoretical interest.
- **A result, then what it suggests.** Report the finding, then say what it means for the
  reader, often in the same sentence: "Although the magnitude of the association was modest,
  these findings suggest that".
- **The verb carries the caution:** suggest, appear, may, are consistent with. An exploratory
  result is called exploratory where it is reported.
- **Few colons, semicolons and parentheticals.** A statistic may sit in parentheses. An idea
  may not.
- **Never flatten a co-author's sentence into a shorter one.** Keep it, or cut a whole
  sentence whose idea is said elsewhere.
- **`writing.md` still holds.** Its fifth rule removes a sentence that repeats another. It
  never removes the words that connect.

The model, from the abstract:

> As predicted, spelling–sound consistency was correlated with the primary dimension, although
> modestly (*r* = .25), and broader word exposure made inconsistent words relatively more
> difficult to acquire. More broadly, exploratory analyses suggested that the word
> characteristics that explain most of overall word difficulty explain only about a quarter of
> this interaction, pointing to structure that current word-level measures do not yet capture.

The same content written to the reply rules, which the owner rejected as robotic:

> Spelling–sound consistency was modestly correlated with the primary dimension (*r* = .25),
> and broader word exposure made inconsistent words relatively harder. In exploratory analyses,
> standard word characteristics explained most of overall word difficulty but only about a
> quarter of the interaction.

What changed between them: the opening ties the result to the prediction, "although modestly"
qualifies inside the sentence, "More broadly" joins the second finding to the first, and the
closing clause says what the finding points to.

## Never written

- An em dash. `.claude/hooks/writing_check.py` warns of one.
- leverage, utilize, surface (as a verb), non-trivial, orthogonal, robust, in terms of, it is
  worth noting.
- Any name for the acquisition point but that one (`.claude/CLAUDE.md`, hard rule 12).

## Working

- Ask at real forks. Prefer designs that are principled but simple.
- Finalized estimates only: do not ask the owner to choose on numbers that will change. Defer
  to the run that measures them.
- Measurement: a claim names a script, its output and its conditions. Predictions are written
  first. Plants validate instruments. A subagent's conclusions are hypotheses.
- Housekeeping: do it and say so in a line.
