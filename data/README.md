# Data

**The hard rule, first: nothing under `data/external/` is ever committed.** Not a sample, not a
small subset for testing, not a derived CSV that holds source rows. `.gitignore` enforces it, the
`check-added-large-files` hook stops any file over 50 MB, and `DATA_LICENSES.md` says why: several
sources forbid redistribution.

**State: seven of the nine registered sources are in hand.** `external/MANIFEST.toml` (the
registry: each source's licence, fetch date and checksum) is the status of record.
`uv run --no-sync lexlearn data`, or `just data`, checks the disk against it. Five sources feed the pipeline.
The d-ELP word-level file gives the candidate core words (outline, Stage 1), and its `MorphSp`
column gives their word families. SUBTLEX-US gives
word frequency, and with it how many times a word appears in one pass of training. VarCon says
which spellings Britain prefers: such words are counted, never dropped. Two more build the
background list, the extra words some learners train on: CYP-LEX gives the words of children's
books, and the English Lexicon Project says which background words are one family. `external/README.md`
says what every source is for and how to get it.

## The three tiers

Tiers describe **access restriction on the source**, not file size and not importance.

| Tier | Meaning | Lives in | Sources |
|---|---|---|---|
| **1** | Openly downloadable. No account, no registration, no agreement. | `external/public/` | SUBTLEX-US, both d-ELP files, the OPC paper's word lists, CYP-LEX, VarCon, Lim et al. BiPDP |
| **2** | Openly available but gated: an account, a registration form, or a request to an author. Redistribution generally not permitted. | `external/public/` | ELP, Edwards et al. |
| **3** | **Restricted.** Application, IRB determination, or data use agreement. May contain human-subjects data. | **outside the repository**, via `$LEXLEARN_RESTRICTED_DATA` | none at present |

Tiers 1 and 2 share a directory because they get the same treatment in the working tree:
downloaded, git-ignored, checksummed. They differ in `MANIFEST.toml` and `DATA_LICENSES.md`, which
is where the distinction has consequences.

**A tier is not a handling rule.** The d-ELP child-level file is tier 1 and describes children.
Keep it out of git, print no row, and report nothing that singles out a child, a teacher or a
school.

**Tier 3 never lives inside the repository, not even git-ignored.** A git-ignored file inside a
repository is one `git add -f`, one `rsync`, or one archive of the whole directory away from
leaving the machine.

## The `$LEXLEARN_RESTRICTED_DATA` pattern

Tier-3 data is stored outside the repository; `data/external/restricted/` is a symlink to it.

```bash
# One-time, on each machine that has the restricted data:
export LEXLEARN_RESTRICTED_DATA="$HOME/secure/sssr-restricted"     # put this in your shell profile
mkdir -p "$LEXLEARN_RESTRICTED_DATA"

# Point the repo at it (the .gitkeep and the symlink are mutually exclusive; remove one):
ln -sfn "$LEXLEARN_RESTRICTED_DATA" data/external/restricted
```

No code reads `$LEXLEARN_RESTRICTED_DATA`: it is a shell convention, and the symlink is what the
repository sees. No source is tier 3 at present, so the variable can stay unset.
`src/lexlearn/paths.py` does honour `$LEXLEARN_RUNS_DIR`, so training output can live on a
different disk than the repository.

**Do not** put restricted data on a synced folder (Dropbox, Drive, iCloud) without checking the
data use agreement. Several agreements name specific storage conditions.

## Derived tables are git-ignored

Every table a verb writes goes under `data/derived/`, except each run's `trajectory`, which sits
in the run's own folder. `.gitignore` ignores all of it at
present. Each can be made again from the external files, the configs and `runs/`. There is a
second reason: the core word list is built from the d-ELP word-level file, whose licence
(CC-BY-NC-ND-4.0) asks for the rightsholders' leave before anything built from it is shared.
