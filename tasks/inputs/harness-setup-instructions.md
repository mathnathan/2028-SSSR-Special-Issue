# Restore the writing harness in the SSSR repo

Written for: the Claude Code session in the clean clone of `mathnathan/2028-SSSR-Special-Issue`, and for Nathan, who decides the open points.

Prepared 2026-12-21 from the session logs kept on Anthropic's side and from the repository on GitHub.

## 1. What was recovered, in one view

The writing guide and its checking hook were not recovered word for word. They were written in Claude Code sessions that ran only on the home desktop, and those sessions did not upload their transcripts. What the logs do hold is two summaries that a later session wrote about the guide, plus Nathan's own messages about how to write. This file rebuilds the harness from those.

| File | State | Source |
|---|---|---|
| `.claude/rules/writing.md` | Rebuilt as an outline. Original text not recovered. | Two carried-over summaries in the session of 17 to 20 December. |
| `.claude/hooks/writing_check.py` | Behaviour recorded. Code not recovered. | The same two summaries, and the session's own word checks. |
| `.claude/settings.json` | On GitHub, without the entry for the writing hook. | GitHub `main`, read 2026-12-21. |
| `.claude/CLAUDE.md` | On GitHub. The desktop copy may differ. | GitHub `main`, read 2026-12-21. |
| `.claude/hooks/drift_check.py`, `.claude/skills/*` | On GitHub, whole. | GitHub `main`. |
| User-level rules, `~/.claude/CLAUDE.md` on the desktop | Summary of its rules only. | Summaries from 1 and 3 November. |

The originals are not lost. On 20 December the desktop's working tree was on branch `writing-guide-for-reading-researchers` at commit `7ce518b9d85d520bb42cbef2c3fbb247bc60cf4a`, with nothing uncommitted except four untracked files. GitHub has no such branch and no such commit. When the desktop has power again, one push of that branch brings back the real files, and they replace everything rebuilt here.

## 2. Before you write anything

1. Run `git fetch --all`, then `git log --all --oneline -- .claude/rules/writing.md .claude/hooks/writing_check.py`. If either file exists on any branch, use that version and stop. A committed version is always better than this rebuild.
2. Keep every harness file that `main` already has. Do not overwrite `.claude/CLAUDE.md`, `.claude/settings.json`, `.claude/hooks/drift_check.py` or the two skills. Merge into them.
3. Work on a new branch with a name that cannot collide with the desktop's branch, for example `writing-guide-rebuilt`. The repo's own rule is to commit on a branch and never on `main`.
4. Add no rule that this file does not record. Where this file says "not recorded", ask Nathan and do not fill the gap yourself.
5. When the desktop's branch is pushed later, prefer its files over these and delete the rebuilt ones.

## 3. `.claude/rules/writing.md`

State: rebuilt outline. Every line below is recorded in the two summaries. The body text under each rule is not recorded, so there is none here.

```markdown
# Writing guide

<!-- Rebuilt 2026-12-21 from two session summaries. The original text was not recovered.
     Replace this file with the original when the desktop's branch is pushed. -->

This guide outranks the global style rules in this repo.

Every sentence is written for a reading researcher: in chat, in HTML and in files.

## The five rules

1. Write for a reading researcher.
2. Use the field's words. Never coin one.
3. Carry analysis in statistical terms. Mathematics is a bridge.
4. Develop ideas intuitively.
5. Every sentence earns its place.

## Words never written

clock, energy, onset, tipping point

## Terms of art to respect

naming (= reading aloud), decoding, onset, vocabulary, word family, print exposure,
orthographic neighborhood, consistency, feature
```

Notes on this file, for Nathan to confirm:

- The summaries record the five rules in two wordings. The fuller one reads: "write for a reading researcher; use the field's words, never coin one; carry analysis in statistical terms, mathematics as a bridge; develop ideas intuitively; every sentence earns its place". The shorter one drops "use" and "carry".
- "onset" stands in both lists in the summaries. My reading, not a recorded rule: a term of art keeps the meaning reading researchers give it, so it is never borrowed for something else. The project file on GitHub supports this for "onset" (hard rule 12: never "onset", "which means something else to reading researchers"). The session of 13 December applied the same idea to "naming" (it means reading aloud) and "feature" (it means a phonological feature).
- The four words never written match terms the repo retired: the old names of the two measures ended in "clock", "energy" stood for a sum of squares (pull request 11), and "onset" was the old name of the acquisition point.
- On 13 December a session described the reader this way in a brief to its helpers. It had read the guide first, so this may follow the guide's own text, but that is not confirmed: "The reader is a reading researcher who analyses item-level data: fluent in analysis of variance, regression, crossed random effects, item response models, reliability and factor analysis; has never met matrix analysis or machine learning."

## 4. `.claude/hooks/writing_check.py`

State: code not recovered. Write a new script that does what the logs record, and show it to Nathan before you register it.

Recorded behaviour:

- It "checks every reply and every prose file" for the words never written: "clock", "energy", "onset", "tipping point".
- In Markdown, text in code type is exempt. Whether HTML has an exemption is not recorded. The session avoided the four words in HTML entirely.
- A summary written on 18 December says that "hook reminders of the five writing rules" arrived as system notices. So a hook in this harness also reminds the session of the five rules.

The sessions' own checks used these patterns, without regard to case: `\bclocks?\b`, `\benergy\b`, `\bonsets?\b`, `tipping point`. They also counted the em dash character, which comes from the user-level rule in section 7. Whether the hook itself checks the em dash is not recorded.

Not recorded: which hook events it runs on, which file types count as prose, and whether it blocks the turn or only warns.

Suggested build, as a proposal for Nathan and not a recovered design: follow the input and output conventions of `.claude/hooks/drift_check.py`, which already runs as a Stop hook in this repo. Check the last reply at Stop, and check a prose file after each Write or Edit of it. Keep the word list in one place so the guide and the hook cannot disagree.

One thing to raise with Nathan before the hook goes live: `.claude/CLAUDE.md` on `main` still uses "clocks" in plain prose (hard rule 7, "Both scales and both clocks, always"). The desktop's branch may have reworded it. Do not reword it unasked.

## 5. `.claude/settings.json`

State: `main` holds the file below. The desktop's copy must also have registered the writing hook, but that entry is not recorded.

```json
{
  "permissions": {
    "allow": [
      "Bash(uv *)",
      "Bash(just *)",
      "Bash(gh *)",
      "Bash(git status)",
      "Bash(git diff *)",
      "Bash(git log *)",
      "Bash(git add *)",
      "Bash(git commit *)",
      "Read(src/**)",
      "Read(tests/**)",
      "Edit(src/**)",
      "Edit(tests/**)",
      "Edit(configs/**)",
      "Edit(docs/**)",
      "Edit(scripts/**)"
    ],
    "ask": [
      "Bash(git push *)",
      "Bash(git tag *)"
    ],
    "deny": [
      "Read(.env)",
      "Read(data/external/restricted/**)",
      "Bash(git push --force*)",
      "Bash(git push origin main*)",
      "Bash(git reset --hard*)"
    ]
  },
  "hooks": {
    "Stop": [
      {
        "hooks": [
          {
            "type": "command",
            "command": "python3 \"$CLAUDE_PROJECT_DIR\"/.claude/hooks/drift_check.py",
            "timeout": 30,
            "statusMessage": "Checking docs against this turn's changes"
          }
        ]
      }
    ]
  }
}
```

Add the entry for `writing_check.py` beside the existing one once Nathan has approved the script. Change nothing else in this file.

## 6. The "Written for:" line

State: recorded as a rule in two wordings. Its home file is not certain.

- 3 November, listed under the rules from `~/.claude/CLAUDE.md` and memory: "Start a piece written for someone else with a "Written for:" line."
- 13 December, listed with the repo's rules: "when producing something for another audience start the handover message with "Written for: …"."

In the session of 17 to 20 December, each reply that handed over text for a reader opened with this line. Direct answers to Nathan's questions did not. Examples, word for word:

- "Written for: the paper's readers."
- "Written for: the paper's readers, with Jay and his peers in mind."
- "Written for: the paper's readers, a reading researcher meeting the testing schedule for the first time."
- "Written for: you as first author, as a reference to return to."
- "Written for: the SSR coding agent, which knows the repo and its rules but has seen none of this conversation."

## 7. User-level rules from the desktop

State: summary only. These lived in `~/.claude/CLAUDE.md` and in Claude's memory on the desktop, outside the repo, so a clean clone does not have them. The file's own text is not recorded. Ask Nathan where he wants them on this machine before you write outside the repo.

As summarised on 1 November:

- Lead with the answer; about 150 words; plain words; one idea per sentence.
- Gloss every repo entity on first use.
- NEVER an em dash.
- Avoid: leverage, utilize, surface (as a verb), non-trivial, orthogonal, robust, in terms of, it is worth noting.
- Bold headers, short prose, tables for comparisons, markdown links relative to the workspace root.
- The measure is the "acquisition point". Never use "onset".
- Use they/them for unstated pronouns.
- Ask at real forks. "Principled but simple" designs.
- "Finalized estimates only": do not ask him to choose on numbers that will change; defer to the run that measures them.
- Measurement rules: claims name a script, its output and its conditions; predictions are written first; plants validate instruments; a subagent's conclusions are hypotheses.
- Housekeeping: do it and say so in a line.

Added in the summary of 3 November:

- "about 150 words unless depth is asked for".
- Start a piece written for someone else with a "Written for:" line.
- When web search is used, end with a Sources list.

## 8. Nathan's own words on writing for reading researchers

These are his messages, copied from the logs with their spelling. They are the evidence to check the outline in section 3 against. They are not rules by themselves.

- 3 November, asking for a report: "Be 1005 sure that the report is straight forward. Communicate plainly where possible using ASD-STE100. Also, do not usre jargon without defining it. Before jumping into complex topics always gently open with a few foundational related concepts to bring the author along."
- 3 November: "What is "reliability" in this work? Give it to me in lay speak, in reading research speak, in statistical speak, and in numerical/computational speak."
- 12 or 13 December: "Jay says the first paragraph was hard to understand... Give it a rewrite so it is more clear for reading researchers."
- 13 December: "IF things look really unclear or do not fit our new job of ensuring the text is intuitive, smooth, and easy to follow, then provide a rewrite that is aware of the entire narrative and text."
- 13 December: "You stitch together all of the feedback so that the paper reads like a nice story. It should bring the reader along and all sections should connect and be smooth and intuitive for reading researchers. Remember for all rewrites, we must tell a clean story."
- 13 December, on the analysis: "Maybe we should cast this analysis in a different lens while "teaching" SVD but anchoring it to the familiar?"
- 13 December: "Also, find opportunitity to REMOVE content. Look for duplicative information. If we're restating things, or over explaining things."
- 18 December: "Please rewrite it so that it is intuitive and clear, e.g. less colons, semil-colons, parentheticals, etc. Those add cognitive load to follow. Just say it plainly and straight."
- 18 December: "It is too verbose. Keep it closer to the original and report the F-statistic more directly"

## 9. What could not be recovered

- The body text of `.claude/rules/writing.md`: the explanation, examples and any word lists under each of the five rules.
- The code of `.claude/hooks/writing_check.py`, its hook events and its entry in `.claude/settings.json`.
- Whatever else the commits on `writing-guide-for-reading-researchers` changed. The logs name the branch and its last commit, not its diff.
- The text of `~/.claude/CLAUDE.md` on the desktop.
- Two memory notes the logs name but never open: `communication-style` and `onset-is-a-reserved-word`.

All of these sit on the desktop's disk and return with it.

## 10. Everything on the desktop that GitHub does not have

This is the full list the logs support, for work after the desktop's last push to GitHub (commit `49bee7cc`, 13 December 00:38 UTC, which is the evening of 12 December in Eastern time). Pull requests 9 to 12 were merged on GitHub on 21 December, so `main` now holds everything pushed up to that commit.

Committed on the desktop, never pushed:

- Branch `writing-guide-for-reading-researchers`, last seen at `7ce518b9`. It holds at least the guide and the hook.

Untracked in the repo root:

- `SSR_2028_manuscript.docx` and `SSR_2028_manuscript (1).docx`, exports of the Google Doc.
- `SSR_guide.html`: 26 numbered rules for this submission, rewritten 12 December. Not in the logs.
- `SSR_review.html`: the review page of 14 December, 148 items. Built by scripts; the page itself is not in the logs.

Ignored by git, under `probes/`:

- `probes/rq3_joint_check/`: the exploratory analysis of 20 December. Its ten scripts are rebuilt word for word in `repo-files-since-2026-12-13/` beside this file, and its `SUMMARY.md` is already in this folder. Its outputs, the Chee norms and `predictors.parquet` are not in the logs. The scripts rebuild the outputs.
- `probes/figure_measures/`: `relabel_data_figures.py` is rebuilt word for word. `draw_measures.py` and `draw_method_and_dimensions.py`, which drew the new Figures 1, 2 and the dimensions schematic, are not in the logs. The figures they wrote to `data/derived/figures/` are on the desktop only, though Nathan pasted Figure 2 into the manuscript.
- `probes/manuscript_review_2026-12-14/`: `build_page.py` and `page_template.html` are rebuilt word for word. `front.py` and `make_analytic.py` are rebuilt as first written; five later small edits to them are recorded but not applied. `make_analytic.py` holds the rewritten Analytic Approach and Appendix A. The helpers' outputs, the audit scripts and `brief.md` are not rebuilt.
- `probes/manuscript/ms_numbers.py`: named in the logs, not in them.

Outside the repo:

- Claude's project memory for this repo, under `~/.claude/projects/` on the desktop. The logs name more than twenty-five notes. Several from October and November can be rebuilt whole from the logs if they are wanted.
- `~/.claude/CLAUDE.md`, as in section 7.
