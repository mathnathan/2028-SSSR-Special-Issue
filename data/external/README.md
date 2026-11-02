# Acquiring the external datasets

**Nothing here downloads anything.** These are instructions to follow by hand. Read
`../DATA_LICENSES.md` before downloading anything and `../README.md` for the tier policy.

**Status: seven sources are in hand and two are not obtained.** `MANIFEST.toml` (the registry
beside this file) is the status of record. Stages are those of `LexLearn Research Outline.md`.

| § | Manifest key | Tier | State | What it is for |
|---|---|---|---|---|
| 1 | `delp_word_level` | 1 | in hand | The candidate core words and their word families (Stage 1) |
| 2 | `subtlex_us` | 1 | in hand | Word frequency: the filter on candidates and a word's copies in training (Stage 1), and a word feature (Stage 5b) |
| 3 | `opc` | 1 | in hand | Only a check on `lexlearn.words.corpus_opc`, the in-house neighbourhood consistency |
| 4 | `delp_item_level` | 1 | in hand | What a later test in children would use (Discussion). No code reads it |
| 5 | `elp` | 2 | in hand | The background list: which words are real, and which are one family (Stage 1) |
| 6 | `edwards2023_sfv` | 2 | not obtained | Nothing in the outline. No code reads it |
| 7 | `lim2023_bipdp` | 1 | not obtained | Nothing in the outline. No code reads it |
| 8 | `cyplex_7to9` | 1 | in hand | The background list: the words of children's books, and their order (Stage 1) |
| 9 | `varcon` | 1 | in hand | Which words of the study are spellings Britain prefers: counted, never dropped (Stage 1) |

## 0. The procedure for every source

Acquire by the source's own route (below) and **do not rename the file**. Place tier 1 and 2 under
`public/<source_name>/`, tier 3 under `$LEXLEARN_RESTRICTED_DATA/<source_name>/`. Two files of
tier 1 and 2 sit elsewhere: `elp` is `public/ELP.csv`, and `cyplex_7to9` is under `public/cyplex/`.
`sha256sum` the file, then fill `retrieved`, `sha256`, `path`, `version` (which names the original file) and the
datasheet fields in `MANIFEST.toml` under `[sources.<name>]`. Run `uv run --no-sync lexlearn data`, or
`just data`. It prints each source as `in hand`, `not obtained`, `file missing` or
`checksum mismatch`, and exits 1 on the last two. Commit **only** `MANIFEST.toml` (and
`../DATA_LICENSES.md` if the terms differ from what is recorded), **never the data**.

---

## 1. d-ELP word-level file (tier 1): the candidate core words

One row per word, in hand. The core and holdout sets are drawn from its words:
`lexlearn.words.read_core_candidates` reads `word_lowercase`, and `lexlearn.words.read_roots`
reads `MorphSp` beside it, for the core's word families and the roots no background word may share. Go to **d-elp.org**,
open the **Information and Downloads** tab and take the word-level database
(`full_item_level_database.csv`), its variable dictionary and the information sheet. The site is a
Shiny app, so the links need a browser session. Put them in `public/delp_word_level/`.
CC-BY-NC-ND-4.0; do not redistribute, and get the rightsholders' leave before sharing anything
built from the file.
**Gotcha:** the site's filename says "item level" and one row is a word. This is **not** the
child-level file of §4. The file holds one difficulty per word, with no grade-stratified
parameters, and the pipeline reads no difficulty from it. It also carries word properties gathered
from other sources. Cite those to their own sources.

## 2. SUBTLEX-US (tier 1): word frequency

In hand. A d-ELP word is a candidate only when it has a frequency here (Stage 1). The frequency
feature of Stage 5b is `log_freq = log10(SUBTLWF + 1)`, and a word appears in one pass of
training `copies = round(log2(SUBTLWF + 2))` times. Download from Brysbaert and New's
distribution page (the `url` in the manifest), or the OSF mirror linked from it, and put it in
`public/subtlex_us/`. The page states no terms of use; cite Brysbaert and New (2009) and link, do
not mirror. In hand: the zipped text version with all 74,286 words, `subtlexus2.zip`, and
`SUBTLEXus74286wordstextversion.txt` unpacked from it. It has no part-of-speech columns. The page
also offers a version with them, so record which is on disk in `version`.
**Gotcha:** this file helps decide which words are in the study, not only describe them. A word
absent from it has no frequency, which is not a frequency of 0. `Word` is capitalised in 12,571
rows, so match on the lower-cased form. `fields_used` records the columns read: `Word`,
`FREQcount` and `SUBTLWF`, the frequency per million.

## 3. OPC: the paper's word lists (tier 1): in hand, a check only

**No per-word OPC file is published.** The paper prints language means. Corpus OPC, the
neighbourhood consistency feature of Stage 5b, is computed in house by
`lexlearn.words.corpus_opc`, and these lists exist to check that function against the paper. No
run reads them. **`https://osf.io/fmxy8`** holds two files, both in `public/opc/`:
`QuantDepth_AllMonosyllablicWords.xlsx` (one sheet per language, a spelling and a transcription
per row; English has 8,027 rows) and `QuanDepth_Supplements.pdf`. A plain download, no account.
**OSF components are mutable**: the spreadsheet in hand was last modified 2024-11-22. No licence
statement on the component, so treat it as all-rights-reserved and do not redistribute.
**Gotchas:** every word is one syllable. Transcriptions are British, one character per sound, with
digits standing for some letters and sounds. Excel turned *true* and *false* into booleans. Our
values reproduce the paper's Table 6 for seven of eight languages; German misses by 0.034.

## 4. d-ELP child-level file (tier 1): in hand, read by no code

**What it is:** child by word response data from the developmental English Lexicon Project: which
children read which words correctly. **Not** the word-level file of §1, but the responses under
it. The manifest key is `delp_item_level`.

**What it is for:** the test in children of the outline's Discussion, which crosses the
simulation's word axis with a child covariate. That test needs a child-by-word table, and no
substitute for this file exists. The columns it needs are `student_id`, `word` and `score`.

**How to get it:** go to **d-elp.org**, open the **Information and Downloads** tab and take the
full child item response data, the full sample demographics and the demographic variable
dictionary. The site is a Shiny app, so the links need a browser session. Put them in
`public/delp_item_level/`.

**What is in it:** 639,870 rows for 1,907 children and 9,961 words, of which 631,322 carry a
score. The d-ELP team publishes it de-identified: children, teachers and schools are numeric
codes. Each row repeats the child's demographics, test scores and special-education flags.

**Handling:** CC-BY-NC-ND-4.0. Keep the files out of git, print no row, and report nothing that
singles out a child, a teacher or a school.

## 5. ELP: English Lexicon Project (tier 2): in hand, for the background list

**elexicon.wustl.edu**, free account, web query interface. Restrict the query to the fields a use
needs and record them in `fields_used`; do not dump everything. Contact for questions or bulk
access: **`elp@artsci.wustl.edu`**. Do not redistribute; direct others to make their own extract.
In hand: `public/ELP.csv`, directly under `public/`. It holds word properties only, with no
lexical decision or naming time. ELP's measures come from adults and must not stand in for d-ELP
difficulty.
`lexlearn.words.read_roots` reads two columns: `word` and `MorphSp`, the parse of a word into
roots, prefixes and suffixes. A background word must be a lower-case entry, and two words with
the same roots are one family.
**Gotcha:** an export cannot be made again from the file alone, so record the exact query (field
list and restrictions) in `collection_method`. The query behind the export in hand was not
recorded: only its checksum identifies it, and the background list depends on it.

## 6. Edwards et al. (2023): item-level Set for Variability (tier 2), read by nothing

Not obtained. Resolve DOI **`10.3758/s13428-023-02205-2`** (*Behavior Research Methods*) and
download the supplementary materials (`.xlsx`/`.csv` under "Electronic supplementary material").
Put them in a new folder, `public/edwards2023_sfv/`. The manifest notes that the d-ELP word-level
file carries these transparency ratings among its word properties.
**Gotcha:** the supplement inherits the article's terms. Check open access (CC-BY) against
subscription and record which in `license`. The paper reports several related item-level measures:
name one column in `fields_used` before computing any correlation with it.

## 7. Lim, O'Brien & Onnis (2023): BiPDP (tier 1), supplementary only

Not obtained, and nothing in the outline uses it. Materials at OSF **`https://osf.io/wdzqc`**,
code at **`https://github.com/alfred-lim/BiPDP`** (record the commit SHA as `version`). Put them
in a new folder, `public/lim2023_bipdp/`.
**Gotcha:** check the two licences **separately**. An OSF component and its companion code
repository routinely carry different terms. Record both.

## 8. CYP-LEX: words of children's books (tier 1): in hand, for the background list

Korochkina, Marelli, Brysbaert and Rastle (2024). **`https://osf.io/tnu8k`**, a plain download,
no account, CC-BY-4.0. Take `main_cyplex79.csv` (ages 7 to 9, the file the pipeline reads),
`main_cyplex1012.csv`, `CYPLEX_all_age_bands.csv` and `README_main.txt`, and put them in
`public/cyplex/`. `lexlearn.words.read_book_words` reads six columns of the first: `Word`,
`Lemma`, `Count`, `CD_book_count_raw` (how many of the 400 books the form is in) and the
part-of-speech pair `AllPoS` and `AllPoSFreq`.
**Gotchas:** the books are British, so spellings are British where the two countries differ.
The background list keeps such a spelling when it passes the screens (`defence`, `cosy`).
Every form is in lower case, names included. The file has a byte-order mark and CRLF line ends. `true`, `false` and the empty string are
among its forms, so read `Word` as text. A form with two tags has tag counts that read as a
decimal number (`19.319` is 19 and 319).

## 9. VarCon: spelling variants (tier 1): in hand, to count British spellings

Kevin Atkinson's list of spellings that differ between American, British, Canadian and
Australian English, part of SCOWL. Take `varcon/varcon.txt` and `varcon/README` from
**`github.com/en-wl/wordlist`** and put them in `public/varcon/`. Free to use and redistribute
with its copyright notice, which is in the README.
`lexlearn.words.read_british_spellings` reads it: a spelling counts as British when a line
marks it preferred in Britain and gives America another spelling. No word is dropped for being
one. `lexlearn.words.build_words` counts them in each role: 8 core words, 13 background words
and 1 holdout word under `configs/base.yaml`. So every `words` table needs this file, with or
without a background list.
**Gotchas:** the file is Latin-1, not UTF-8. It is a tagged text file, not a table. It knows
spellings only: a British word spelled alike in both countries is not in it.

---

## 10. What is *not* an external dataset

- **The pronunciation dictionary** ships inside BRIDGE and is reached through
  `tokenizer.phoneme_tokenizer.pronunciation_dict`. There is nothing to download. BRIDGE trains on
  the first listed pronunciation of a word and reaches no other. Work on the other variants needs
  a variant-aware source: CMUdict's numbered variants plus a curated heteronym list. That would be
  a new tier-1 manifest entry, and nothing in the outline asks for one.
- **`phonreps.csv`** (86 phonemes by 31 binary features) also ships inside BRIDGE.
- **The word sets** are derived, not acquired: `uv run --no-sync lexlearn --config configs/base.yaml words`
  screens the d-ELP words against BRIDGE's dictionary, builds the background list from the
  children's-book file, and writes the `words` table under `data/derived/`.
