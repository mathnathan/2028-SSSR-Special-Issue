# Data licences

> ## The repository's code licence does not cover any data.
>
> `LICENSE` at the repository root is **BSD-3-Clause and applies to code only**: the `lexlearn`
> package, the scripts, the configs and the documentation. It **must not** be read as covering,
> granting, or implying any right to any dataset described in this file.
>
> Every external dataset carries its own terms, set by its own rightsholder, and several prohibit
> redistribution. **Nothing under `data/external/` is committed**, and nothing in it may be
> redistributed without checking the relevant section below and, where indicated, obtaining
> written permission.
>
> No derived table is committed either (`README.md`). The `words` table holds words drawn from the
> d-ELP word-level file, a frequency computed from SUBTLEX-US, and a background list built from
> CYP-LEX with the English Lexicon Project's parses: check §1, §2, §5 and §8 before sharing it.

**Status: seven of the nine sources are in hand.** `external/MANIFEST.toml` is the status of
record. For a source not obtained, terms are recorded from public sources and **must be re-checked
against the actual distribution at download time**. Where a licence could not be confirmed, that
is stated rather than guessed. Sections carry the same numbers as `external/README.md`.

---

## 1. d-ELP, word-level file (`delp_word_level`, tier 1)

- **Rightsholder:** Donald L. Compton and colleagues, Florida Center for Reading Research.
- **Terms:** CC-BY-NC-ND-4.0, stated on d-elp.org for everything on the site (read 2026-10-04).
  Non-commercial use with attribution. Material built from the file may be made and may not be
  shared. An open download from the site's Information and Downloads tab.
- **Redistributable:** no. Direct others to d-elp.org. A co-author of this manuscript is the
  rightsholder; that does not relax the terms for third parties reading this repository. A core
  word list published with the paper is built from the file and needs the rightsholders' written
  leave.
- **Use here:** supplies the candidate core words (outline, Stage 1) and, through `MorphSp`, their
  word families and the roots no background word may share.
- **Citation key:** `compton2025delp`. The file also carries word properties gathered from other
  sources; cite those to their own sources.

## 2. SUBTLEX-US (`subtlex_us`, tier 1)

- **Rightsholder:** Marc Brysbaert and Boris New; the authors' pages / OSF mirrors.
- **Terms:** **UNCONFIRMED**. The download page states no terms of use (read 2026-10-04). Cite
  Brysbaert and New (2009).
- **Redistributable:** no. Link to the source rather than mirroring it.
- **Use here:** word frequency. It filters the candidate words (Stage 1), sets how many times a
  word appears in one pass of training, and is a word feature in Stage 5b. So it helps decide
  which words are in the study.
- **Citation key:** `brysbaert2009subtlex`

## 3. OPC, the paper's word lists (`opc`, tier 1)

- **Rightsholder:** Xenia Schmalz, Jay G. Rueckl, Noam Siegelman. Distributed at `osf.io/fmxy8`.
- **What it is:** word lists for eight languages and a supplement. No per-word OPC values.
- **Terms:** **UNCONFIRMED**. No explicit licence on the OSF component (read 2026-10-04). Treat as
  all-rights-reserved: read locally, confirm with the authors before any other reuse. If a licence
  is later found, update this section and `MANIFEST.toml` together.
- **Redistributable:** no, by the conservative reading above. Jay Rueckl is a co-author; the
  unconfirmed status should be resolved rather than assumed away because of the overlap.
- **Use here:** only a check on `lexlearn.words.corpus_opc`; no run depends on it.
- **Citation key:** `schmalz2026opc`

## 4. d-ELP, child-level file (`delp_item_level`, tier 1)

- **Rightsholder:** Donald L. Compton and colleagues, Florida Center for Reading Research.
- **Terms:** CC-BY-NC-ND-4.0, stated on d-elp.org for everything on the site (read 2026-10-04). An
  open download, de-identified by the d-ELP team: children, teachers and schools are numeric codes.
  Each row carries a child's demographics, test scores and special-education flags, so keep the
  files out of git, print no row and report nothing that singles out a child, a teacher or a
  school.
- **Redistributable:** no. Direct others to d-elp.org.
- **Use here:** none in code. It is what a later test in children would use (outline, Discussion).
- **Citation key:** `compton2025delp`

## 5. ELP, the English Lexicon Project (`elp`, tier 2)

- **Rightsholder:** Washington University in St. Louis; `elp@artsci.wustl.edu`. Free account
  required at elexicon.wustl.edu.
- **Terms:** free for research use under the site's terms; registration constitutes acceptance.
  Bulk redistribution is not permitted; the site expects users to obtain their own extracts.
- **Redistributable:** no.
- **Use here:** the background list (outline, Stage 1). A word is listed only when it is an
  entry of the export, and the export's parse of a word into roots says which words are one
  family. The list therefore holds words chosen with this file; the file's rows are not in it.
- **Citation key:** `balota2007elp`

## 6. Edwards et al., Set for Variability item measures (`edwards2023_sfv`, tier 2)

- **Rightsholder:** the authors, via the journal's supplementary materials to
  `10.3758/s13428-023-02205-2` (*Behavior Research Methods*).
- **Terms:** **UNCONFIRMED**. Publisher's supplementary-material terms. Springer supplements are
  typically covered by the article's licence. **Check whether the article is open access (CC-BY)
  or subscription.**
- **Redistributable:** no unless the article is confirmed CC-BY.
- **Use here:** none. Not obtained, and nothing in the outline reads it.
- **Citation key:** `edwards2023sfv`

## 7. Lim, O'Brien & Onnis (2023), BiPDP materials (`lim2023_bipdp`, tier 1)

- **Rightsholder:** Alfred Lim and colleagues. OSF `osf.io/wdzqc`; code at
  github.com/alfred-lim/BiPDP.
- **Terms:** **UNCONFIRMED**. Check the OSF component and the GitHub repository **separately**:
  commonly CC-BY for materials and MIT for code. Record both in `MANIFEST.toml`.
- **Redistributable:** per whichever licence each carries.
- **Use here:** none. Not obtained, and nothing in the outline reads it.
- **Citation key:** `lim2023bipdp`

## 8. CYP-LEX, the Children and Young People's Books Lexicon (`cyplex_7to9`, tier 1)

- **Rightsholder:** Maria Korochkina, Marco Marelli, Marc Brysbaert and Kathleen Rastle.
  Distributed at `osf.io/tnu8k`.
- **Terms:** CC-BY-4.0, stated on the OSF project (read 2026-10-10). Use and sharing are allowed
  with attribution.
- **Redistributable:** yes, with attribution. It is still not committed: nothing under
  `data/external/` is.
- **Use here:** the background list (outline, Stage 1). Its words are word forms of the file for
  ages 7 to 9, ranked by the number of the 400 books each is in.
- **Citation key:** `korochkina2024cyplex`

## 9. VarCon, spelling variants (`varcon`, tier 1)

- **Rightsholder:** Kevin Atkinson and Benjamin Titze. Part of the SCOWL word lists,
  `wordlist.aspell.net`.
- **Terms:** permission to use, copy, modify, distribute and sell for any purpose without fee,
  provided the copyright notice and the permission notice are kept. The notice is in the README
  beside the file.
- **Redistributable:** yes, with the notice.
- **Use here:** says which words of the study are spellings Britain prefers. They are counted
  in every role and none is left out for it.
- **Citation key:** `atkinson2020varcon`
