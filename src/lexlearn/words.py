"""The word sets and their features (outline, Stage 1; the features serve Stage 5b).

Every row of the `words` table has one of three roles, and the three are disjoint.

* **Core** words are trained by every learner and tested at every checkpoint. They are the
  columns of `A`, so `A` has no missing cell.
* **Background** words are extra training words, held in one ranked list. A configuration
  with `background_words: N` trains on the core and the first `N` of the list. They are
  never columns of `A`.
* **Holdout** words are trained by no learner. Accuracy on them is reported for every run.

Core and holdout come from one seeded shuffle of the **candidates**: the d-ELP words that
BRIDGE can take and pronounces one way only, that SUBTLEX-US has a frequency for and,
under `words.require_opc`, that have a one-edit spelling neighbour. The holdout is cut from the same
shuffle so that holdout accuracy says something about words like the core's.

**The background is one list, not a draw.** It holds words that books for children aged 7
to 9 use and that d-ELP does not, ranked by how many of those books a word is in, with one
word per word family and no family shared with a d-ELP word. So two learners with the same
`background_words` train on the same words, a larger set holds every smaller one, and each
background word adds one word family to what a learner has met. :func:`background_list`
has the screens.

**Common words are met more often, by a fixed count.** Every row has `copies`, the number of
times the word appears in one pass of training: :func:`copies` of its frequency. The core rows
and the background rows, each repeated `copies` times, are the one static list every learner
trains on a prefix of. Nothing about how often a word is shown is left to chance.

Four features describe a word (:data:`FEATURES`). `opc`, neighbourhood consistency, is the one
pre-specified naming feature of Stage 5b (:data:`CONFIRMATORY`). **It is a distance: higher
means less consistent.** Nothing in the package negates it, and a stray flip would turn a
confirmed prediction into its refutation.

**The pool is part of the measure.** `opc` and `n_neighbours` are computed over every word
BRIDGE can take, 115,552 of them, and not over the words of the study. A word's neighbours
are whichever pool words sit one edit from it, so computing over the candidates alone would
change every value. So would another screen: with the 7,916 dictionary keys that are not
plain lower-case words left in (`aaron's`, `able-bodied`), 25 more d-ELP words have a
neighbour.

**The selection is the plain version: a seeded sample with no balancing.** The outline asks
for features "as uncorrelated as the vocabulary allows". :func:`feature_correlations` is the
number that says how far that holds for the core in hand.

Counts in this module were measured at BRIDGE commit `32b66a45` on the files the manifest
registers, under `configs/base.yaml`.

Every external file is reached through `lexlearn.external`, which verifies its checksum.
pandas, numpy and rapidfuzz are imported inside the functions that need them.
"""

from __future__ import annotations

import csv
import math
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

from lexlearn import LexlearnError, bridge, external, schemas

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import numpy as np
    import pandas as pd
    from bridge import BridgeTokenizer

    from lexlearn.config import RootConfig, WordsConfig

__all__ = [
    "BACKGROUND_SCREENS",
    "CONFIRMATORY",
    "DROP_REASONS",
    "FEATURES",
    "MAX_EDITS",
    "ROLES",
    "BookWord",
    "background_list",
    "build_words",
    "copies",
    "corpus_opc",
    "feature_correlations",
    "matched_sets",
    "neighbour_shells",
    "read_book_words",
    "read_british_spellings",
    "read_core_candidates",
    "read_frequencies",
    "read_lowercase_words",
    "read_roots",
    "roots",
    "strip_stress",
    "trained_neighbours",
]

#: How far a neighbourhood reaches, in spelling edits. Words 1, 2 and 3 edits away are
#: counted apart, never pooled: the published measure is the first, and the other two are
#: there because many words have few neighbours one edit away.
MAX_EDITS: Final[int] = 3

#: The roles, in the order the table's rows are written: the core, then the background list
#: by rank, then the holdout. The first two blocks are the one ordered list that every
#: learner's training words are a prefix of.
ROLES: Final[tuple[str, ...]] = ("core", "background", "holdout")

#: The word features Stage 5b regresses loadings on, each a column of the `words` table:
#: neighbourhood consistency, neighbourhood density, frequency and length. Every one is
#: something a learner can be sensitive to through the words it trains on.
FEATURES: Final[tuple[str, ...]] = ("opc", "n_neighbours", "log_freq", "length")

#: The one pre-specified feature (outline, 5b). Every other feature is exploratory.
CONFIRMATORY: Final[str] = "opc"

#: Why a word of the core source is not a candidate. The first failure is the one counted.
#: The first four are the screens of `bridge.screen_words`. `several_pronunciations` drops a
#: word whose dictionary entry lists more than one pronunciation: BRIDGE trains the first
#: only, so the word's right answer would be an accident of the order they were written in.
#: `no_opc` applies only under `words.require_opc`.
DROP_REASONS: Final[tuple[str, ...]] = (
    "not_alphabetic",
    "no_pronunciation",
    "unknown_phoneme",
    "too_long",
    "several_pronunciations",
    "no_frequency",
    "no_opc",
)

#: Why a word form of the background source is not in the background list. The first
#: failure is the one counted, and the order is the order the screens run in.
#: :func:`background_list` gives the reason for each.
BACKGROUND_SCREENS: Final[tuple[str, ...]] = (
    "not_in_pool",
    "several_pronunciations",
    "core_source_word",
    "form_of_core_source_word",
    "not_lowercase_in_frequency_source",
    "name_or_interjection",
    "not_in_morphology_source",
    "root_of_core_source_word",
    "family_already_listed",
)

#: Part-of-speech tags of the background source that mark something other than a word to
#: learn: proper nouns, interjections, foreign words, symbols and list markers.
_NOT_A_WORD_TAGS: Final[frozenset[str]] = frozenset({"NNP", "NNPS", "UH", "FW", "SYM", "LS"})

#: A root in the English Lexicon Project's parse of a word: whatever sits in braces.
_ROOT: Final[re.Pattern[str]] = re.compile(r"\{([^}]*)\}")


# --------------------------------------------------------------------------
# Sounds and neighbourhood consistency
# --------------------------------------------------------------------------


def strip_stress(phones: Sequence[str]) -> list[str]:
    """`["R", "EH1", "D"] -> ["R", "EH", "D"]`: drop the stress digit that ends a vowel.

    BRIDGE's phonemes are 19 vowels at 3 stress levels, 28 consonants and the silence symbol
    `_`. Only vowels carry a digit, so the 86 phonemes strip to 48 symbols. Two
    pronunciations that differ only in stress are then the same sounds, which is the
    comparison :func:`corpus_opc` is given.

    Returns a new list. The input is not changed.
    """
    return [phone.rstrip("012") for phone in phones]


def corpus_opc(
    spellings: Sequence[str],
    pronunciations: Sequence[Sequence[str]],
) -> tuple[list[int], list[int]]:
    """Corpus OPC for every item: its count of spelling neighbours and their summed sound distance.

    OPC is orthography-phonology consistency as Schmalz, Rueckl and Siegelman (2026) define it:
    the mean sound distance from a word to its spelling neighbours. Item `i` scores
    `sum_dist[i] / n_neighbours[i]` and has **no value** when it has no neighbour. Integers are
    returned so that two runs compare exactly and so that the caller, not this function, decides
    what a missing value becomes. Never write 0 for it: 0 means every neighbour is a homophone.

    **A distance, so higher means less consistent**, the same direction as difficulty. Nothing
    here or downstream negates it. *pint* must score above *mint*: 1.750 against 1.375 over the
    whole BRIDGE lexicon with stress removed.

    **The definition, fixed.** A neighbour is an item whose spelling is at Levenshtein distance
    exactly 1: one character substituted, inserted or deleted. So *mints* is a neighbour of
    *mint*, and *form* is not a neighbour of *from*, because a swap is two edits. Sound distance
    is Levenshtein distance over phoneme **symbols** with unit costs. Items that share a spelling
    are never each other's neighbours, and each counts separately as a neighbour of other items.

    **Spellings and sounds are compared as given.** Lowercase the spellings and strip the stress
    digits before the call if that is the measure wanted. This function does neither.

    **The pool is part of the measure.** Every item passed in is a candidate neighbour, so adding
    words changes existing values. Against the paper's own English list the BRIDGE one-syllable
    pool agrees at a rank correlation of 0.70 word by word, and most of that scatter is the pool.

    Validated on the paper's word lists: its worked example (*mint* = 1.2) exactly, and the
    language means of its Table 6 within 0.03 for seven of eight languages. German misses by
    0.034 under every reading tried, cause unknown. The limits are severe for long words, which
    often have no neighbour at all.

    Neighbours are found with a deletion index and every candidate pair is then confirmed by an
    exact distance, so the index can cost time but never correctness.
    """
    from rapidfuzz.distance import Levenshtein

    if len(spellings) != len(pronunciations):
        raise ValueError(
            f"{len(spellings)} spellings against {len(pronunciations)} pronunciations: "
            "one pronunciation per spelling, in the same order."
        )
    # Two spellings one edit apart share a key: the shorter one itself, or both with the differing
    # character deleted. Sharing a key is necessary, not sufficient, hence the exact check below.
    index: dict[str, list[int]] = {}
    for i, spelling in enumerate(spellings):
        keys = {spelling}
        keys.update(spelling[:j] + spelling[j + 1 :] for j in range(len(spelling)))
        for key in keys:
            index.setdefault(key, []).append(i)
    pairs: set[tuple[int, int]] = set()
    for bucket in index.values():
        for a, i in enumerate(bucket):
            for j in bucket[a + 1 :]:
                if Levenshtein.distance(spellings[i], spellings[j], score_cutoff=1) == 1:
                    pairs.add((i, j))
    phones = [tuple(p) for p in pronunciations]
    n_neighbours = [0] * len(spellings)
    sum_dist = [0] * len(spellings)
    for i, j in pairs:
        distance = Levenshtein.distance(phones[i], phones[j])
        n_neighbours[i] += 1
        n_neighbours[j] += 1
        sum_dist[i] += distance
        sum_dist[j] += distance
    return n_neighbours, sum_dist


def neighbour_shells(
    query_spellings: Sequence[str],
    query_sounds: Sequence[Sequence[str]],
    item_spellings: Sequence[str],
    item_sounds: Sequence[Sequence[str]],
) -> tuple[np.ndarray, np.ndarray]:
    """For each query word, the items exactly 1, 2 and 3 spelling edits away.

    Returns `(n, sum_dist)`, two int64 arrays of shape `(queries, MAX_EDITS)`. Column `k - 1`
    is about the items whose spelling is at Levenshtein distance exactly `k` from the query's:
    `n` counts them and `sum_dist` adds up their sound distance to the query. The mean sound
    distance at `k` edits is `sum_dist / n`, with **no value** where `n` is 0.

    Column 0 is :func:`corpus_opc`: the same neighbours, the same distances. The two are
    kept apart because that function is the one validated against the paper. Columns 1 and 2
    widen the ring. They are rings, not discs: a word two edits away is counted at 2 and not
    again at 3, so the three can be added up or read one at a time.

    **A wider ring means something else for a short word.** Every word of three letters is
    within three edits of every other, so at 3 edits a short word's "neighbours" are most of
    the short words in the list and their mean sound distance says little about that word.
    For a long word the same ring holds its relatives. Read each column against word length.

    **And a larger sound distance is expected further out.** One changed letter goes with
    about one changed sound, two with about two. So the three means are on three scales and
    are compared within a column, never across.

    Queries need not be items. An item with the query's own spelling is at distance 0 and is
    never a neighbour, which is how a word is kept out of its own neighbourhood. Spellings
    and sounds are compared as given: lower-case the first and strip stress from the second
    before the call, as for :func:`corpus_opc`.

    Every query is compared with every item, in blocks, so the cost is queries times items.
    `ValueError` when a list of spellings and its list of sounds differ in length.
    """
    import numpy as np
    from rapidfuzz import process
    from rapidfuzz.distance import Levenshtein

    if len(query_spellings) != len(query_sounds) or len(item_spellings) != len(item_sounds):
        raise ValueError(
            f"{len(query_spellings)} query spellings against {len(query_sounds)} sounds, and "
            f"{len(item_spellings)} item spellings against {len(item_sounds)}: one "
            "pronunciation per spelling, in the same order."
        )
    n = np.zeros((len(query_spellings), MAX_EDITS), dtype=np.int64)
    sum_dist = np.zeros_like(n)
    if not len(query_spellings) or not len(item_spellings):
        return n, sum_dist
    # One character per phoneme symbol, so the same routine measures both distances.
    symbols = sorted({phone for sounds in (*query_sounds, *item_sounds) for phone in sounds})
    letter = {phone: chr(0xE000 + i) for i, phone in enumerate(symbols)}
    spoken_queries = ["".join(letter[phone] for phone in sounds) for sounds in query_sounds]
    spoken_items = ["".join(letter[phone] for phone in sounds) for sounds in item_sounds]
    block = max(1, 24_000_000 // len(item_spellings))
    for start in range(0, len(query_spellings), block):
        rows = slice(start, start + block)
        edits = process.cdist(
            query_spellings[rows],
            item_spellings,
            scorer=Levenshtein.distance,
            score_cutoff=MAX_EDITS,
            dtype=np.uint8,
        )
        # Sound distances only for the items some query of the block has in reach.
        near = np.flatnonzero(((edits >= 1) & (edits <= MAX_EDITS)).any(axis=0))
        if not near.size:
            continue
        apart = process.cdist(
            spoken_queries[rows],
            [spoken_items[i] for i in near],
            scorer=Levenshtein.distance,
            dtype=np.uint8,
        ).astype(np.int64)
        reach = edits[:, near]
        for k in range(1, MAX_EDITS + 1):
            ring = reach == k
            n[rows, k - 1] = ring.sum(axis=1)
            sum_dist[rows, k - 1] = (apart * ring).sum(axis=1)
    return n, sum_dist


# --------------------------------------------------------------------------
# The external files
# --------------------------------------------------------------------------


def copies(per_million: float) -> int:
    """How many times a word appears in one pass of training: `round(log2(per_million + 2))`.

    `per_million` is the word's frequency per million words (:func:`read_frequencies`). The
    rarest word appears once, since `log2(0 + 2)` is 1, and each doubling of frequency adds
    one copy. Under
    `configs/base.yaml` the core words get 1 to 15 copies with a median of 3: `argot`, at
    0.02 per million, gets 1, and `i`, at 39,971, gets 15.

    Why a logarithm. Shown in proportion to raw frequency, the commonest core word would be
    met 2 million times for each showing of the rarest, and a learner trained on the core
    alone would be shown 2,079 of its 6,309 words fewer than 100 times in a run's 2^24
    (16.8 million) examples. The logarithm is the
    compression Seidenberg and McClelland (1989) used for the same purpose.

    Why a count and not a chance. A word drawn at random with some probability can go
    unseen for a long time, and two learners would differ in how often each word came up.
    A count is the same for every learner and every seed.

    Raises `ValueError` for a negative frequency.
    """
    if per_million < 0:
        raise ValueError(f"a frequency per million cannot be negative, got {per_million}")
    return round(math.log2(per_million + 2.0))


def _read_subtlex(path: Path) -> dict[str, tuple[str, float]]:
    """Lower-cased word -> (the word as the file writes it, its frequency per million).

    The one pass over the SUBTLEX-US file that :func:`read_frequencies` and
    :func:`read_lowercase_words` share. Their docstrings say how the file is read.
    """
    best: dict[str, tuple[int, str, float]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE)
        _require_columns(reader, ("Word", "FREQcount", "SUBTLWF"), path)
        for row in reader:
            key = row["Word"].lower()
            count = int(row["FREQcount"])
            if key not in best or count > best[key][0]:
                best[key] = (count, row["Word"], float(row["SUBTLWF"]))
    return {word: (written, per_million) for word, (_, written, per_million) in best.items()}


def read_frequencies(path: Path) -> dict[str, float]:
    """SUBTLEX-US frequency per million for every word, keyed on the lower-cased word.

    `path` is the SUBTLEX-US text file: tab separated, one word form per row, read here for
    its columns `Word`, `FREQcount` (the raw count) and `SUBTLWF` (the count per million
    words). Get the path from `external.source_file`.

    **Keys are lower case, the file is not.** `Word` is capitalised when the form is more
    often capitalised in the subtitles, so a lookup by the spelling as printed misses 12,571
    of the 74,286 rows. When two rows fall on one key the row with the higher `FREQcount`
    is kept, and the first of them on a tie.

    A word that is absent has no frequency, which is not a frequency of 0. Absence is what
    keeps a word out of the candidates.

    Read with quoting off: the file quotes nothing, and a stray quote mark read as a quote
    would swallow every row up to the next one. Raises `LexlearnError` when a column is
    missing, which means another file was registered under the source's name.
    """
    return {word: per_million for word, (_, per_million) in _read_subtlex(path).items()}


def read_lowercase_words(path: Path) -> set[str]:
    """The words the SUBTLEX-US file writes in lower case.

    `path` is the same file :func:`read_frequencies` reads, and the same row stands for a
    word: the one with the higher `FREQcount` when two fall on one lower-cased key.

    The file capitalises a form that the subtitles capitalise more often than not. A word it
    writes in lower case is therefore mostly not a name and mostly not said alone, and it
    has a frequency. :func:`background_list` asks for exactly that. The test is blunt: it
    keeps out `Harry` and `Ruby`, and also `Congratulations` and `Parliament`. 61,715 of the
    74,286 words are written in lower case.
    """
    return {word for word, (written, _) in _read_subtlex(path).items() if written == word}


def read_core_candidates(path: Path) -> list[str]:
    """The words of the d-ELP word-level file, in file order, each one once.

    `path` is the file registered as `delp_word_level`, a comma separated table with one row
    per word. Only its column `word_lowercase` is read. Get the path from
    `external.source_file`.

    These are words children were tested on, not yet words of the study. Of the 9,961, one
    (`short-lived`) is not a plain alphabetic word and 27 have no entry in BRIDGE's
    dictionary. :func:`build_words` screens them.

    Raises `LexlearnError` when the column is missing.
    """
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader, ("word_lowercase",), path)
        return list(dict.fromkeys(row["word_lowercase"] for row in reader))


@dataclass(frozen=True, slots=True)
class BookWord:
    """One word form of the children's-book file: how often it is met, and in how many books.

    `lemma` is the file's main lemma for the form, lower-cased, or the empty string when the
    file gives none. `tag` is the part of speech the form most often carries in the books, a
    Penn Treebank tag such as `NN` or `VBD`.
    """

    word: str
    lemma: str
    count: int
    books: int
    tag: str


def read_book_words(path: Path) -> list[BookWord]:
    """Every word form of a CYP-LEX age-band file, in file order, each form once.

    `path` is the file registered as `cyplex_7to9`: comma separated, one word form per row,
    counted over the 400 books of the band for ages 7 to 9. It is read for `Word`, `Lemma`,
    `Count` (times the form is met), `CD_book_count_raw` (books it is in) and the pair
    `AllPoS` and `AllPoSFreq`, which list the form's part-of-speech tags and how often it
    carries each, joined by dots. Get the path from `external.source_file`.

    **Forms are kept as written, and the file writes every form in lower case.** A name is
    there as `harry`, tagged a common noun, and `t` and `s` are there cut loose from
    contractions. Screening is :func:`background_list`'s work. A form listed twice keeps the
    row with the larger count; the file in hand repeats only the empty string. Its 52,851
    rows hold 52,850 forms and 11,162,653 tokens.

    The books are the ones children in the United Kingdom read, so spellings are British
    where the two countries differ.

    The file opens with a byte-order mark and ends its lines with CRLF, and both are
    handled. Counts are whole numbers: a row holding anything else raises `ValueError`.
    Raises `LexlearnError` when a column is missing.
    """
    columns = ("Word", "Lemma", "Count", "CD_book_count_raw", "AllPoS", "AllPoSFreq")
    best: dict[str, BookWord] = {}
    with open(path, newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader, columns, path)
        for row in reader:
            tags = row["AllPoS"].split(".")
            times = row["AllPoSFreq"].split(".")
            # The first of the commonest tags, or none when the two lists do not pair up.
            paired = len(tags) == len(times) and all(part.isdigit() for part in times)
            tag = tags[max(range(len(tags)), key=lambda i: int(times[i]))] if paired else ""
            entry = BookWord(
                word=row["Word"],
                lemma=row["Lemma"].lower(),
                count=int(row["Count"]),
                books=int(row["CD_book_count_raw"]),
                tag=tag,
            )
            if entry.word not in best or entry.count > best[entry.word].count:
                best[entry.word] = entry
    return list(best.values())


def roots(parse: str, word: str) -> tuple[str, ...]:
    """The roots of `word` under the English Lexicon Project's parse of it. Its word family.

    The parse writes each root in braces, a prefix as `<un<` and a suffix as `>ly>`:
    `{walk}>ed>` has the root `walk`, `<un<{happy}` has `happy`, and `{back}{pack}` has the
    two roots `back` and `pack`. Inside a root `--` joins parts that do not stand alone,
    and it is removed: `{caut--ious}>ly>` has the root `cautious`. Roots are lower-cased.
    A parse with no braces (`NA`) leaves the word as its own root.

    Two words are of one family when they have the same roots. The parse does not undo an
    irregular form: `went`, `mice` and `sold` are each their own root.
    """
    found = tuple(part.replace("--", "").lower() for part in _ROOT.findall(parse))
    return found or (word,)


def read_roots(path: Path, word_column: str) -> dict[str, tuple[str, ...]]:
    """Word -> its :func:`roots`, for every lower-case word of a file with a `MorphSp` column.

    Two registered files carry the English Lexicon Project's parse in a column called
    `MorphSp`: the project's own export (`elp`, words in the column `word`) and the d-ELP
    word-level file (`delp_word_level`, words in `word_lowercase`). `word_column` says which
    column holds the word. Get the path from `external.source_file`.

    A word written with a capital is left out: the export lists `Adlai` and `Agrippa`, and
    38,143 of its 40,481 entries are lower case. A word listed twice keeps its first row.
    Raises `LexlearnError` when a column is missing.
    """
    parsed: dict[str, tuple[str, ...]] = {}
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        _require_columns(reader, (word_column, "MorphSp"), path)
        for row in reader:
            word = row[word_column]
            if word == word.lower() and word not in parsed:
                parsed[word] = roots(row["MorphSp"], word)
    return parsed


def read_british_spellings(path: Path) -> set[str]:
    """The spellings that American dictionaries spell another way, from the VarCon list.

    `path` is the file registered as `varcon`. It gives one line per word and sense, with
    every spelling tagged by where it is used: `A Cv: defense / B C: defence`. `A` is
    American, and `B` and `Z` are the two British conventions. A bare tag is the preferred
    spelling. A mark after it makes it an equal variant (`.`), a variant (`v`), a
    seldom-used one (`V`), a doubtful one (`-`) or a wrong one (`x`). Text after `|` names
    the sense, and a number among the tags is a column number.

    A spelling is returned when some line gives it a bare `B` or `Z`, gives it neither `A`
    nor `A.`, and gives one of those to another spelling. So `defence`, `cosy`, `mould` and
    `amongst` are returned, and `axe` is not (`A: ax / A. B: axe`).

    **One sense is enough.** `draught` is the British spelling of `draft` for a current of
    air, and VarCon also lists it as the name of a game, spelled alike in both countries.
    It is returned. So are about fifty ordinary words whose other sense America spells
    another way: `blonde`, `jibe`, `caulk`, `mum`, `spelt`.

    **No word is dropped for being in this set.** The core holds words children were tested
    on, British-preferred spellings among them (`grey`, `theatre`), and the background list
    follows the same rule. :func:`build_words` counts the set's words in each role and puts
    the counts in its report.

    On 20 British spellings and their 20 American twins planted by hand (`colour` and
    `color`, `tyre` and `tire`, `storey` and `story`), the rule returned all 20 of the
    first and none of the second. 15,972 spellings are returned in all.

    The file is Latin-1, not UTF-8. Lines starting with `#` head a cluster and are skipped.
    Raises `LexlearnError` when no line of the file parses, which means another file was
    registered under the source's name.
    """
    american = {"A", "A."}
    british: set[str] = set()
    parsed = 0
    with open(path, encoding="latin-1") as handle:
        for raw in handle:
            line = raw.split("|", 1)[0].strip()
            if not line or line.startswith("#"):
                continue
            entries: list[tuple[set[str], str]] = []
            for part in line.split(" / "):
                tags, separator, spelling = part.partition(":")
                if separator:
                    entries.append((set(tags.split()), spelling.strip()))
            if not entries:
                continue
            parsed += 1
            preferred = {spelling for tags, spelling in entries if tags & american}
            british.update(
                spelling
                for tags, spelling in entries
                if tags & {"B", "Z"} and not tags & american and preferred - {spelling}
            )
    if not parsed:
        raise LexlearnError(
            f"{path} holds no line of the form `A: color / B: colour`: is this the file "
            "the manifest registers?"
        )
    return british


def _require_columns(reader: csv.DictReader[str], columns: Sequence[str], path: Path) -> None:
    """Raise `LexlearnError` naming the columns of `columns` the file's header lacks."""
    missing = [column for column in columns if column not in (reader.fieldnames or ())]
    if missing:
        raise LexlearnError(
            f"{path} has no column {missing}. Its header starts "
            f"{list(reader.fieldnames or ())[:5]}: is this the file the manifest registers?"
        )


# --------------------------------------------------------------------------
# The words table
# --------------------------------------------------------------------------


def _pool(tokenizer: BridgeTokenizer) -> tuple[list[str], list[int], list[int], list[int]]:
    """Every word BRIDGE can take, with its phoneme count and its two neighbourhood counts.

    Returns `(words, n_phonemes, n_neighbours, sum_dist)`, aligned, words sorted. The last
    two are :func:`corpus_opc` over the whole pool, with sounds compared after
    :func:`strip_stress`. A word's sounds are the first listed pronunciation, the one BRIDGE
    trains on.
    """
    words, _ = bridge.screen_words(tokenizer, bridge.lexicon_words(tokenizer))
    sounds = [bridge.pronunciation(tokenizer, word) or [] for word in words]
    n_neighbours, sum_dist = corpus_opc(words, [strip_stress(phones) for phones in sounds])
    return words, [len(phones) for phones in sounds], n_neighbours, sum_dist


def _sounds(tokenizer: BridgeTokenizer, words: Sequence[str]) -> list[list[str]]:
    """Each word's first listed pronunciation with stress removed: the sounds neighbourhoods
    are measured in. A word BRIDGE has no entry for has no sounds."""
    return [strip_stress(bridge.pronunciation(tokenizer, word) or []) for word in words]


def background_list(
    spec: WordsConfig,
    tokenizer: BridgeTokenizer,
    pool: Collection[str],
    source_words: Sequence[str],
) -> tuple[list[BookWord], dict[str, Any]]:
    """The background list in rank order, and a report of how the screens thinned it.

    The list answers one question: which words, beyond the ones d-ELP tested, has a child
    of 7 to 9 met in print? It starts from every word form of `spec.background_source`, the
    children's-book file, and a form is dropped at the first of these it fails. The names
    are those of :data:`BACKGROUND_SCREENS`, and `source_words` are the words of
    `spec.core_source`, whatever role each got.

    1. `not_in_pool`: BRIDGE cannot take it. `pool` holds the words it can: lower-case
       letters only, in the dictionary, of a length the model accepts.
    2. `several_pronunciations`: the dictionary lists more than one. No such word is
       trained anywhere in the study.
    3. `core_source_word`: it is one of `source_words`.
    4. `form_of_core_source_word`: the book file gives it the lemma of a source word, or a
       lemma that is a source word or one of its roots. This is the screen that sees an
       irregular form: `sold`, `knelt`, `swam`.
    5. `not_lowercase_in_frequency_source`: `spec.frequency_source` does not write it in
       lower case, so it is mostly a name there or is absent
       (:func:`read_lowercase_words`). A word that passes has a frequency. This is the
       screen that sees a name: the book file writes `harry` and tags it a common noun.
    6. `name_or_interjection`: in the books its commonest part of speech is a proper noun,
       an interjection, a foreign word, a symbol or a list marker. `eh`, `gosh`, `blah`.
    7. `not_in_morphology_source`: `spec.morphology_source`, the English Lexicon Project,
       does not list it in lower case. That list is 38,143 words of American English, so
       `t` and `ing` go, and so do `centre` and `armour`.
    8. `root_of_core_source_word`: one of its :func:`roots` is a source word or a root of
       one. `cautiously` goes because d-ELP has `cautious`.
    9. `family_already_listed`: another form with the same roots is commoner in the books.
       One word stands for a family: the form met most often, then the one in more books,
       then the first by spelling.

    **Rank.** By the number of books the chosen form is in, most first. Ties go to the
    family met more often over all its surviving forms, then to the earlier spelling. Books
    rather than tokens, because a token count puts the heroes of one long series first.

    What the screens give, and what each is for:

    * **No word or family is shared with the core source.** Screens 3, 4 and 8. So `N`
      background words are `N` word families beyond the core's, which is the unit children's
      vocabulary is counted in.
    * **No word appears twice, and no two are forms of each other.** Screen 9.
    * **Each is a word children's books use**, and the rank says in how many.
    * **Each is an ordinary word that American word lists hold in lower case.** Screens 1
      and 5 to 7. A spelling Britain prefers is kept when it passes them, as it is in the
      core: `defence`, `cosy`.

    Measured on the registered files: 52,850 forms give a list of 4,174. Every screen drops
    forms that passed the ones before it, from 89 at screen 6 to 14,759 at screen 1. Rank
    600 is in 22 of the 400 books, rank 1,200 in 11, rank 1,800 in 7 and rank 2,500 in 4.
    The last 726 words are each in one book. 13 of the listed words are spellings Britain
    prefers (:func:`read_british_spellings`).

    What it does not give. The books are British, so the rank is that of children in the
    United Kingdom and British words spelled alike in both countries stay (`trousers`,
    `cupboard`, `bloke`). d-ELP tested no child on these words. And the list is not polite:
    `bum` and `ass` are words children's books use.

    Returns `(listed, report)`. `listed` holds one :class:`BookWord` per family, in rank
    order: rank 1 first. `report` holds plain numbers for a sidecar: `source`,
    `n_word_forms`, `dropped` (forms lost, by screen) and `n_listed`. Forms lost and words
    listed sum to the forms read.

    Every file is verified on the way in. Raises `LexlearnError` as `external.source_file`
    and the readers do.
    """
    if spec.background_source is None:
        raise LexlearnError("words.background_source is not set, so there is no list to build")
    forms = read_book_words(external.source_file(spec.background_source))
    lowercase = read_lowercase_words(external.source_file(spec.frequency_source))
    parsed = read_roots(external.source_file(spec.morphology_source), "word")
    source_roots = read_roots(external.source_file(spec.core_source), "word_lowercase")

    source = set(source_words)
    taken_roots = source | {root for word in source for root in source_roots.get(word, (word,))}
    taken_lemmas = taken_roots | {form.lemma for form in forms if form.word in source}
    taken_lemmas.discard("")

    dropped = dict.fromkeys(BACKGROUND_SCREENS, 0)
    families: dict[tuple[str, ...], list[BookWord]] = {}
    for form in forms:
        word = form.word
        if word not in pool:
            dropped["not_in_pool"] += 1
        elif bridge.pronunciation_count(tokenizer, word) != 1:
            dropped["several_pronunciations"] += 1
        elif word in source:
            dropped["core_source_word"] += 1
        elif form.lemma in taken_lemmas:
            dropped["form_of_core_source_word"] += 1
        elif word not in lowercase:
            dropped["not_lowercase_in_frequency_source"] += 1
        elif form.tag in _NOT_A_WORD_TAGS:
            dropped["name_or_interjection"] += 1
        elif word not in parsed:
            dropped["not_in_morphology_source"] += 1
        elif any(root in taken_roots for root in parsed[word]):
            dropped["root_of_core_source_word"] += 1
        else:
            families.setdefault(parsed[word], []).append(form)

    ranked: list[tuple[int, int, str, BookWord]] = []
    for members in families.values():
        chosen = min(members, key=lambda form: (-form.count, -form.books, form.word))
        ranked.append((-chosen.books, -sum(form.count for form in members), chosen.word, chosen))
        dropped["family_already_listed"] += len(members) - 1
    listed = [chosen for *_, chosen in sorted(ranked, key=lambda entry: entry[:3])]
    report: dict[str, Any] = {
        "source": spec.background_source,
        "n_word_forms": len(forms),
        "dropped": dropped,
        "n_listed": len(listed),
    }
    return listed, report


def build_words(cfg: RootConfig, tokenizer: BridgeTokenizer) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The `words` table for `cfg.words`, and a report of how the words were chosen.

    1. **Pool.** Every key of BRIDGE's dictionary that passes `bridge.screen_words`.
       :func:`corpus_opc` over the whole pool gives each word `n_neighbours` and, when it has
       a neighbour, `opc = sum_dist / n_neighbours`.
    2. **Candidates.** Words of `cfg.words.core_source` that are in the pool, list exactly
       one pronunciation, and have a frequency in `cfg.words.frequency_source`. Under
       `require_opc`, also an `opc` value.
    3. **Holdout and core.** The sorted candidates are shuffled with
       `numpy.random.default_rng(cfg.words.seed)`. The first `holdout_size` are the holdout.
       The next `core_size` are the core, or all the rest when `core_size` is `None`.
    4. **Background.** Every word of :func:`background_list`, with its rank, when
       `cfg.words.background_source` is set. None otherwise.

    **No word with several pronunciations is trained or scored.** Such words stay in the pool
    that neighbourhoods are counted over, with their first pronunciation: they are still
    spellings a neighbour can sit one edit from.

    Rows are written role by role in the order of :data:`ROLES`: the core by word, the
    background by rank, the holdout by word. The core and background rows are thus the one
    ordered list, and a learner with `background_words: N` trains on its first
    `core + N` words. `log_freq = log10(frequency per million + 1)`. `background_rank` and
    `books` are null outside the background.

    **The static list.** `copies` is :func:`copies` of the word's frequency per million:
    how many times the word appears in one pass of training. Read in row order with each
    word repeated `copies` times, the core and background rows are the list every learner
    trains on a prefix of. A holdout word has a count too and is never trained.

    **Three rings of neighbours.** `opc` and `n_neighbours` are the published measure, over
    the pool words one edit away. `opc_2`, `n_neighbours_2`, `opc_3` and `n_neighbours_3`
    are the same two numbers over the words exactly two and exactly three edits away
    (:func:`neighbour_shells`). They are recorded and are not among :data:`FEATURES`: every
    feature added to the naming stage raises the bar the others must clear.

    **A family for every word.** `family` joins the word's :func:`roots` with `+`. A core or
    holdout word takes them from the parse the core source carries, a background word from
    the morphology source, so the core source must have a `MorphSp` column.

    The report holds plain numbers, ready for a sidecar: `n_pool`, `n_source_words`,
    `dropped` (source words lost, by the first of :data:`DROP_REASONS` each fails),
    `n_candidates`, `roles` (rows per role), `core_opc_share` (the share of core words with
    an `opc` value), `core_families` (the number of families among the core words: a learner
    with `N` background words has met `core_families + N`), `entries` (the copies summed
    over each role: one pass over the core is `entries["core"]` examples),
    `british_preferred` (how many words of each role :func:`read_british_spellings` returns:
    kept, and counted here), `feature_correlations` (those of the core, `None` where
    undefined) and `background`: the report of :func:`background_list`, or `None` without a
    background source.

    Things to know before changing a setting.

    * Raising `core_size` adds words to the core and moves none out, because the core is a
      prefix of one shuffle. Changing `holdout_size` or `seed` moves everything.
    * A candidate left over when `core_size` is set gets no role. It is not background
      either: no word of the core source ever is.
    * The background list does not depend on `core_size`, `holdout_size`, `require_opc` or
      `seed`. It leaves out every word of the core source, whatever role that word got.
    * Of the 9,961 source words, 9,933 are in the pool. 1,771 of those list several
      pronunciations and are left out, the commonest words of English among them (`the`,
      `and`, `to`, `a`, `of`, `was`). 16 more have no frequency.
    * `require_opc` then costs 1,337 words with no one-edit neighbour, most of them long,
      and leaves 6,809 candidates: a holdout of 500 and a core of 6,309, which is 4,189
      word families. Without it the confirmatory feature is missing on about a sixth of the
      core.

    Raises `LexlearnError` when the candidates cannot fill the holdout and the core. Every
    external file is verified on the way in.
    """
    import numpy as np
    import pandas as pd

    spec = cfg.words
    frequencies = read_frequencies(external.source_file(spec.frequency_source))
    source_words = read_core_candidates(external.source_file(spec.core_source))

    pool, n_phonemes, n_neighbours, sum_dist = _pool(tokenizer)
    row_of = {word: i for i, word in enumerate(pool)}

    in_pool, screened = bridge.screen_words(tokenizer, source_words)
    dropped = dict.fromkeys(DROP_REASONS, 0)
    for reason in screened.values():
        dropped[reason] += 1
    candidates: list[str] = []
    for word in in_pool:
        if bridge.pronunciation_count(tokenizer, word) != 1:
            dropped["several_pronunciations"] += 1
        elif word not in frequencies:
            dropped["no_frequency"] += 1
        elif spec.require_opc and n_neighbours[row_of[word]] == 0:
            dropped["no_opc"] += 1
        else:
            candidates.append(word)
    candidates.sort()

    n_core = len(candidates) - spec.holdout_size if spec.core_size is None else spec.core_size
    if len(candidates) < spec.holdout_size + max(n_core, 2):
        asked = "every word left" if spec.core_size is None else f"{spec.core_size}"
        raise LexlearnError(
            f"{len(candidates)} candidate words cannot fill a holdout of {spec.holdout_size} "
            f"and a core of {asked} (at least 2). Source {spec.core_source!r} gave "
            f"{len(source_words)} words and lost {dropped}. Lower words.holdout_size or "
            "words.core_size"
        )
    rng = np.random.default_rng(spec.seed)
    shuffled = [candidates[i] for i in rng.permutation(len(candidates))]
    holdout = sorted(shuffled[: spec.holdout_size])
    core = sorted(shuffled[spec.holdout_size : spec.holdout_size + n_core])

    listed: list[BookWord] = []
    background: dict[str, Any] | None = None
    family_of = read_roots(external.source_file(spec.core_source), "word_lowercase")
    if spec.background_source is not None:
        listed, background = background_list(spec, tokenizer, row_of, source_words)
        parsed = read_roots(external.source_file(spec.morphology_source), "word")
        family_of = family_of | {form.word: parsed[form.word] for form in listed}

    ordered = [*core, *(form.word for form in listed), *holdout]
    role_sizes = dict(zip(ROLES, (len(core), len(listed), len(holdout)), strict=True))
    rows = [row_of[word] for word in ordered]
    rank_of = {form.word: rank for rank, form in enumerate(listed, start=1)}
    books_of = {form.word: form.books for form in listed}
    pool_sounds = _sounds(tokenizer, pool)
    n_ring, sum_ring = neighbour_shells(ordered, [pool_sounds[i] for i in rows], pool, pool_sounds)
    ring = np.where(n_ring > 0, sum_ring / np.maximum(n_ring, 1), math.nan)
    frame = pd.DataFrame(
        {
            "word": pd.array(ordered, dtype="string"),
            "role": pd.array(
                [role for role, size in role_sizes.items() for _ in range(size)], dtype="string"
            ),
            "family": pd.array(
                ["+".join(family_of.get(word, (word,))) for word in ordered], dtype="string"
            ),
            "length": pd.array([len(word) for word in ordered], dtype="int32"),
            "n_phonemes": pd.array([n_phonemes[i] for i in rows], dtype="int32"),
            "log_freq": pd.array(
                [math.log10(frequencies[word] + 1.0) for word in ordered], dtype="float64"
            ),
            "opc": pd.array(
                [sum_dist[i] / n_neighbours[i] if n_neighbours[i] else math.nan for i in rows],
                dtype="float64",
            ),
            "n_neighbours": pd.array([n_neighbours[i] for i in rows], dtype="int32"),
            "opc_2": pd.array(ring[:, 1], dtype="float64"),
            "n_neighbours_2": pd.array(n_ring[:, 1], dtype="int32"),
            "opc_3": pd.array(ring[:, 2], dtype="float64"),
            "n_neighbours_3": pd.array(n_ring[:, 2], dtype="int32"),
            "background_rank": pd.array([rank_of.get(word) for word in ordered], dtype="Int32"),
            "books": pd.array([books_of.get(word) for word in ordered], dtype="Int32"),
            "copies": pd.array([copies(frequencies[word]) for word in ordered], dtype="int32"),
        }
    )
    schemas.validate(frame, "words")
    british = read_british_spellings(external.source_file(spec.spelling_source))

    correlations = feature_correlations(frame)
    report: dict[str, Any] = {
        "n_pool": len(pool),
        "n_source_words": len(source_words),
        "dropped": dropped,
        "n_candidates": len(candidates),
        "roles": role_sizes,
        "core_opc_share": float(frame.loc[frame["role"] == "core", "opc"].notna().mean()),
        "core_families": int(frame.loc[frame["role"] == "core", "family"].nunique()),
        "entries": {role: int(frame.loc[frame["role"] == role, "copies"].sum()) for role in ROLES},
        "british_preferred": {
            role: int(frame.loc[frame["role"] == role, "word"].isin(british).sum())
            for role in ROLES
        },
        "feature_correlations": {
            a: {
                b: None if math.isnan(correlations.loc[a, b]) else float(correlations.loc[a, b])
                for b in FEATURES
            }
            for a in FEATURES
        },
        "background": background,
    }
    return frame, report


def trained_neighbours(
    words: pd.DataFrame,
    tokenizer: BridgeTokenizer,
    training: Mapping[int, Sequence[str]],
) -> pd.DataFrame:
    """The `neighbours` table: around each scored word, what a learner actually trained on.

    `words` is the `words` table. `training` maps a number of background words to the words
    trained on at that size, as `lexlearn.train.training_list` gives them. One row per size
    and scored word (the core, then the holdout, each by word), sizes rising. Each row holds
    :func:`neighbour_shells` of the word against that training set: how many trained words
    sit 1, 2 and 3 spelling edits away, and their mean sound distance.

    **Why this is not the `words` table over again.** `opc` there is taken over every word
    BRIDGE can take, 115,552 of them, as the published measure is. A learner trains on a few
    thousand. Under `configs/base.yaml` the median core word has 5 neighbours one edit away
    in that pool and 1 in the core-only training set, and 2,516 of the 6,309 core words have
    none there at all. Over the 3,793 words that have both, the two versions of `opc` agree
    at a rank correlation of 0.60. So the pool measure describes the language, and this
    table describes what a learner met.

    **It is the word property the exposure axis moves.** Background words are neighbours of
    core words: with all 4,174 of them, 1,784 core words have a one-edit neighbour in
    training that the core-only learner never saw, and 261 have their first. A learner-by-word
    difference that follows `background_words` has this table as its most direct candidate
    reading.

    A scored word is never its own neighbour: an item with the same spelling is at distance
    0. Holdout words are scored and never trained, so their rows say how much of their
    neighbourhood a learner trained on without having met the word.

    `LexlearnError` when a training set holds a word BRIDGE has no pronunciation for.
    """
    import numpy as np
    import pandas as pd

    scored = [
        str(word)
        for role in ("core", "holdout")
        for word in sorted(words.loc[words["role"] == role, "word"])
    ]
    scored_sounds = _sounds(tokenizer, scored)
    blocks: list[pd.DataFrame] = []
    for size in sorted(training):
        items = [str(word) for word in training[size]]
        item_sounds = _sounds(tokenizer, items)
        silent = [word for word, sounds in zip(items, item_sounds, strict=True) if not sounds]
        if silent:
            raise LexlearnError(
                f"the training set with {size} background words holds words BRIDGE has no "
                f"pronunciation for: {silent[:5]}"
            )
        n, total = neighbour_shells(scored, scored_sounds, items, item_sounds)
        mean = np.where(n > 0, total / np.maximum(n, 1), math.nan)
        block: dict[str, Any] = {
            "background_words": pd.array([size] * len(scored), dtype="int32"),
            "word": pd.array(scored, dtype="string"),
        }
        for k in range(1, MAX_EDITS + 1):
            block[f"n_trained_{k}"] = pd.array(n[:, k - 1], dtype="int32")
            block[f"opc_trained_{k}"] = pd.array(mean[:, k - 1], dtype="float64")
        blocks.append(pd.DataFrame(block))
    if not blocks:
        return schemas.empty_frame("neighbours")
    return schemas.validate(pd.concat(blocks, ignore_index=True), "neighbours")


def feature_correlations(words: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlations among :data:`FEATURES` over the core rows, as a square frame.

    The outline asks that the core's features be "as uncorrelated as the vocabulary allows",
    because two features that move together cannot be told apart when a loading is regressed
    on both. This is the number that says how far that holds. A pair near 1 or -1 means
    Stage 5b cannot credit one of the two over the other. On the base core `length` and
    `n_neighbours` sit at -0.81, so there density and length can barely be told apart.
    `opc` stays within 0.21 of zero against the other three. Five values of `words.seed`
    moved no entry by more than 0.014.

    Rank correlations, since counts and frequencies are skewed.
    Pairwise complete: a pair involving `opc` uses only the words that have a value, so its
    entries can rest on fewer words than the others. An entry is NaN when a feature does not
    vary on the rows used.

    Rows of any other role are ignored. Their features say nothing about the columns of `A`.
    """
    core = words.loc[words["role"] == "core", list(FEATURES)].astype("float64")
    return core.corr(method="spearman")


def matched_sets(words: pd.DataFrame, feature: str, *, n_per_set: int, seed: int) -> pd.DataFrame:
    """Two word sets that differ in `feature` and are matched on every other feature. A stub.

    The causal follow-up of Stage 5b. **It is run only after 5a has found structure and 5b
    has named it.** Until a retained axis carries a feature's name there is nothing to
    manipulate, and sets built beforehand are a guess at the answer.

    When implemented it must return one row per chosen word: `word`, `level` (`"low"` or
    `"high"` on `feature`), and `pair`, the index of the match the word belongs to. Each
    level holds `n_per_set` words, drawn from the core rows with a generator seeded by
    `seed`. The two words of a pair lie far apart on `feature` and close on every other
    feature of :data:`FEATURES`.

    Traps for the implementer. Match word to word, not set to set: equal set means leave the
    other features free to line up with `feature` inside the sets. A word with no `opc`
    cannot sit in either level when `opc` is the feature. And a learner trained on the two
    sets meets other neighbours than the pool holds, so the consistency it experiences is
    that of its training words, while `opc` is measured over the whole pool.
    """
    raise NotImplementedError(
        "matched_sets is the causal follow-up of Stage 5b. It is written once 5a has found "
        "structure and 5b has named it"
    )
