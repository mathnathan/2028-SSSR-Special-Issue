"""`lexlearn.words`: neighbourhood consistency, the two file readers and the word sets.

Corpus OPC is the mean sound distance from a word to the words one edit away in spelling. Its
tests come first and use three oracles, named:

- **Analytic.** The paper's worked example, by hand: in a lexicon where *mint* has *mints*,
  *tint*, *mist*, *hint* and *pint* as neighbours it scores 6 / 5 = 1.2.
- **Reference implementation.** A deliberately naive full scan with a plain dynamic-programming
  distance, sharing no code with the fast path, on a seeded random lexicon.
- **Invariant.** *pint* scores above *mint*. The measure is a distance, so it rises with
  inconsistency, and a flipped sign would read as a refutation.

Counts are integers and are compared exactly. The only tolerances in this file are on rank
correlations and one logarithm, each stated where it is used.

The readers are tested on small files the test writes. `build_words` and `background_list`
are tested twice. First on a registry the test writes, with planted words whose fate is
known: those tests need BRIDGE only and carry the `bridge` mark. Then on the registered
files: those carry `data` as well and skip when a file is not on this machine.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import re
import subprocess
from pathlib import Path

import pytest

from lexlearn import LexlearnError, external, schemas
from lexlearn.words import (
    BACKGROUND_SCREENS,
    CONFIRMATORY,
    DROP_REASONS,
    FEATURES,
    MAX_EDITS,
    ROLES,
    BookWord,
    background_list,
    build_words,
    copies,
    corpus_opc,
    feature_correlations,
    neighbour_shells,
    read_book_words,
    read_british_spellings,
    read_core_candidates,
    read_frequencies,
    read_lowercase_words,
    read_roots,
    roots,
    strip_stress,
    trained_neighbours,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

#: The paper's six-word lexicon. The vowel of *pint* is one symbol, different from *mint*'s.
TOY: dict[str, tuple[str, ...]] = {
    "mint": ("m", "I", "n", "t"),
    "mints": ("m", "I", "n", "t", "s"),
    "tint": ("t", "I", "n", "t"),
    "mist": ("m", "I", "s", "t"),
    "hint": ("h", "I", "n", "t"),
    "pint": ("p", "aI", "n", "t"),
}


def _score(lexicon: dict[str, tuple[str, ...]]) -> dict[str, tuple[int, int]]:
    words = list(lexicon)
    n, s = corpus_opc(words, [lexicon[w] for w in words])
    return {w: (n[i], s[i]) for i, w in enumerate(words)}


def _naive_distance(a: tuple[str, ...] | str, b: tuple[str, ...] | str) -> int:
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def _naive_opc(
    spellings: list[str], pronunciations: list[tuple[str, ...]]
) -> tuple[list[int], list[int]]:
    n = [0] * len(spellings)
    s = [0] * len(spellings)
    for i, a in enumerate(spellings):
        for j, b in enumerate(spellings):
            if i != j and _naive_distance(a, b) == 1:
                n[i] += 1
                s[i] += _naive_distance(pronunciations[i], pronunciations[j])
    return n, s


# --------------------------------------------------------------------------
# corpus_opc
# --------------------------------------------------------------------------


def test_the_papers_worked_example_is_exact() -> None:
    """*mint* has five neighbours at sound distances 1, 1, 1, 1 and 2: 6 / 5 = 1.2."""
    scored = _score(TOY)
    assert scored["mint"] == (5, 6)
    assert scored == {
        "mint": (5, 6),
        "mints": (1, 1),
        "tint": (3, 4),
        "mist": (1, 1),
        "hint": (3, 4),
        "pint": (3, 6),
    }


def test_pint_scores_above_mint() -> None:
    """The sign check. A distance rises with inconsistency and nothing negates it."""
    scored = _score(TOY)
    opc = {w: s / n for w, (n, s) in scored.items()}
    assert opc["pint"] > opc["mint"]


def test_a_word_with_no_neighbour_has_a_count_of_zero_and_no_value() -> None:
    """Zero neighbours is reported as zero neighbours, never as an OPC of 0."""
    assert _score({"cat": ("k", "a", "t"), "dog": ("d", "o", "g")}) == {
        "cat": (0, 0),
        "dog": (0, 0),
    }


def test_a_swap_is_two_edits_and_not_a_neighbour() -> None:
    """By hand: *form* to *from* takes two substitutions, so neither has a neighbour."""
    scored = _score({"form": ("f", "o", "m"), "from": ("f", "r", "o", "m")})
    assert scored == {"form": (0, 0), "from": (0, 0)}


def test_insertions_and_deletions_at_either_end_are_neighbours() -> None:
    """By hand: *at* gains a letter in front for *bat* and behind for *ate*."""
    scored = _score({"at": ("a", "t"), "bat": ("b", "a", "t"), "ate": ("e", "I", "t")})
    assert scored["at"] == (2, 3)  # bat is one sound away, ate is two
    assert scored["bat"] == (1, 1)
    assert scored["ate"] == (1, 2)


def test_case_and_digits_are_ordinary_characters() -> None:
    """Spellings are compared as given. Normalising them is the caller's decision."""
    n, _ = corpus_opc(["Cat", "cat", "a1", "a2"], [("k",), ("k",), ("x",), ("y",)])
    assert n == [1, 1, 1, 1]


def test_items_sharing_a_spelling_are_not_neighbours_but_each_counts_for_others() -> None:
    """By hand: the two *bow*s differ by no edit; *how* is one edit from each of them."""
    n, s = corpus_opc(["bow", "bow", "how"], [("b", "oU"), ("b", "aU"), ("h", "aU")])
    assert n == [1, 1, 2]
    assert s == [2, 1, 3]


def test_unequal_inputs_raise() -> None:
    """Planted: two spellings against one pronunciation."""
    with pytest.raises(ValueError, match="one pronunciation per spelling"):
        corpus_opc(["cat", "dog"], [("k", "a", "t")])


def test_the_fast_path_equals_a_naive_full_scan() -> None:
    """Reference oracle: 300 seeded random items over a small alphabet, so neighbours abound.

    Repeated spellings are left in on purpose. The comparison is then shown able to fail by
    planting one changed pronunciation.
    """
    rng = random.Random(20261004)
    spellings = ["".join(rng.choice("abc") for _ in range(rng.randint(1, 5))) for _ in range(300)]
    sounds = [tuple(rng.choice("xyz") for _ in range(rng.randint(1, 4))) for _ in range(300)]
    assert len(set(spellings)) < len(spellings)
    expected = _naive_opc(spellings, sounds)
    assert sum(expected[0]) > 1000
    assert corpus_opc(spellings, sounds) == expected

    target = next(i for i, n in enumerate(expected[0]) if n > 0)
    planted = list(sounds)
    planted[target] = (*sounds[target], "q", "q", "q", "q", "q")
    assert corpus_opc(spellings, planted) != expected


# --------------------------------------------------------------------------
# strip_stress
# --------------------------------------------------------------------------


def test_strip_stress_drops_the_digit_of_a_vowel_and_nothing_else() -> None:
    """By hand. Each stress level goes; consonants and the silence symbol stay as they are."""
    assert strip_stress(["R", "EH1", "D"]) == ["R", "EH", "D"]
    assert strip_stress(("AH0", "B", "AW1", "T", "IY2", "_")) == ["AH", "B", "AW", "T", "IY", "_"]
    assert strip_stress([]) == []

    given = ["K", "AE1", "T"]
    assert strip_stress(given) is not given
    assert given == ["K", "AE1", "T"]


def test_two_readings_that_differ_only_in_stress_become_one() -> None:
    """Invariant, and why the function exists: *record* the noun and a restressed copy are
    the same sounds once stripped, while a real change of vowel still shows."""
    noun = ["R", "EH1", "K", "ER0", "D"]
    restressed = ["R", "EH0", "K", "ER1", "D"]
    verb = ["R", "IH0", "K", "AO1", "R", "D"]
    assert noun != restressed
    assert strip_stress(noun) == strip_stress(restressed)
    assert strip_stress(noun) != strip_stress(verb)


# --------------------------------------------------------------------------
# neighbour_shells: the same measure at 1, 2 and 3 edits
# --------------------------------------------------------------------------


def _naive_shells(
    query_spellings: list[str],
    query_sounds: list[tuple[str, ...]],
    item_spellings: list[str],
    item_sounds: list[tuple[str, ...]],
) -> tuple[list[list[int]], list[list[int]]]:
    """A full scan with the plain distance of this file: counts and summed sound distances
    at exactly 1, 2 and 3 spelling edits."""
    n = [[0] * MAX_EDITS for _ in query_spellings]
    s = [[0] * MAX_EDITS for _ in query_spellings]
    for i, a in enumerate(query_spellings):
        for j, b in enumerate(item_spellings):
            edits = _naive_distance(a, b)
            if 1 <= edits <= MAX_EDITS:
                n[i][edits - 1] += 1
                s[i][edits - 1] += _naive_distance(query_sounds[i], item_sounds[j])
    return n, s


def test_three_rings_are_counted_apart_on_a_lexicon_worked_by_hand() -> None:
    """By hand, from *mint*. One edit away: *hint* (m to h) and *mints* (an s added). Two:
    *mast* (i to a, n to s) and *tin* (m to t, the last t dropped). Three: *hits* and *past*,
    three letters changed in each. *mint* itself and *elephants* are in no ring.

    The sounds are written so that they do not simply follow the letters: *hint* and *tin*
    are given another vowel, so they stand 2 and 3 sounds from *mint*, not 1 and 2. A reader
    that counted spelling edits in place of sound distance would give 2, 4 and 6 for the
    sums, not 3, 5 and 6. A word two edits away is counted at 2 and not again at 3."""
    lexicon = {
        "mint": "m i n t",
        "hint": "h I n t",
        "mints": "m i n t s",
        "mast": "m a s t",
        "tin": "t I n",
        "hits": "h i t z",
        "past": "p a s t",
        "elephants": "e l e f a n t s",
    }
    words = list(lexicon)
    sounds = [tuple(lexicon[w].split()) for w in words]
    assert [_naive_distance("mint", w) for w in words] == [0, 1, 1, 2, 2, 3, 3, 7]
    assert [_naive_distance(sounds[0], x) for x in sounds][:7] == [0, 2, 1, 2, 3, 3, 3]

    n, total = neighbour_shells(["mint"], [sounds[0]], words, sounds)
    assert n.tolist() == [[2, 2, 2]]
    assert total.tolist() == [[2 + 1, 2 + 3, 3 + 3]]
    assert n.dtype == total.dtype and str(n.dtype) == "int64"


def test_the_rings_equal_a_naive_full_scan_and_the_first_is_corpus_opc() -> None:
    """Reference oracle: the naive scan above, on a seeded random lexicon over five letters,
    so that words are close and every ring is well filled. Differential oracle: the first
    ring is `corpus_opc`, the function checked against the paper. Counts are exact."""
    rng = random.Random(3)
    spellings = sorted(
        {"".join(rng.choice("abcde") for _ in range(rng.randint(1, 6))) for _ in range(260)}
    )
    sounds = [
        tuple(rng.choice(["P", "T", "K", "AA", "IY", "S"]) for _ in range(rng.randint(1, 6)))
        for _ in spellings
    ]
    n, total = neighbour_shells(spellings, sounds, spellings, sounds)
    naive_n, naive_total = _naive_shells(spellings, sounds, spellings, sounds)
    assert n.tolist() == naive_n and total.tolist() == naive_total
    assert min(n.sum(axis=0)) > 500, "a ring is nearly empty, so it was hardly tested"

    first_n, first_total = corpus_opc(spellings, sounds)
    assert n[:, 0].tolist() == first_n and total[:, 0].tolist() == first_total


def test_a_query_need_not_be_an_item_and_is_never_its_own_neighbour() -> None:
    """By hand. *cat* asked against a list that holds *cat*: the item with its own spelling is
    at distance 0 and is left out. Asked against a list without it, the counts are the same.
    *zzzzzzzz* has no item in reach. And empty lists give zeros, not an error."""
    items = ["cat", "bat", "cab", "dog"]
    sounds = [("k", "a", "t"), ("b", "a", "t"), ("k", "a", "b"), ("d", "o", "g")]
    with_itself = neighbour_shells(["cat"], [sounds[0]], items, sounds)
    without = neighbour_shells(["cat"], [sounds[0]], items[1:], sounds[1:])
    assert with_itself[0].tolist() == without[0].tolist() == [[2, 0, 1]]
    assert with_itself[1].tolist() == without[1].tolist() == [[2, 0, 3]]

    far = neighbour_shells(["zzzzzzzz"], [("z",)], items, sounds)
    assert far[0].tolist() == far[1].tolist() == [[0, 0, 0]]
    assert neighbour_shells([], [], items, sounds)[0].shape == (0, MAX_EDITS)
    assert neighbour_shells(["cat"], [sounds[0]], [], [])[0].tolist() == [[0, 0, 0]]
    with pytest.raises(ValueError, match="one pronunciation per spelling"):
        neighbour_shells(["cat"], [], items, sounds)


# --------------------------------------------------------------------------
# The readers
# --------------------------------------------------------------------------

_SUBTLEX_HEADER = "Word\tFREQcount\tCDcount\tFREQlow\tCdlow\tSUBTLWF\tLg10WF\tSUBTLCD\tLg10CD"


def _subtlex(path: Path, rows: list[tuple[str, int, float]]) -> Path:
    """Write rows of (Word, FREQcount, SUBTLWF) in the layout of the SUBTLEX-US text file:
    nine tab-separated columns, CRLF line ends, nothing quoted."""
    lines = [_SUBTLEX_HEADER]
    lines += [
        f"{word}\t{count}\t1\t1\t1\t{per_million}\t1.0\t0.01\t0.3"
        for word, count, per_million in rows
    ]
    path.write_bytes(("\r\n".join(lines) + "\r\n").encode("ascii"))
    return path


def test_read_frequencies_keys_on_lower_case_and_keeps_the_higher_count(tmp_path: Path) -> None:
    """By hand, on a file the test writes.

    `Polish` (100) and `polish` (300) fall on one key: the second row wins. `Mark` (500) and
    `mark` (200) fall on one key: the first row wins, so the rule is the count and not the
    position. `Bill` and `bill` tie at 50: the first is kept.
    """
    path = _subtlex(
        tmp_path / "subtlex.txt",
        [
            ("the", 1501908, 29449.18),
            ("Polish", 100, 1.96),
            ("polish", 300, 5.88),
            ("Mark", 500, 9.8),
            ("mark", 200, 3.92),
            ("Bill", 50, 0.98),
            ("bill", 50, 1.5),
            ("I", 2038529, 39971.16),
        ],
    )
    assert read_frequencies(path) == {
        "the": 29449.18,
        "polish": 5.88,
        "mark": 9.8,
        "bill": 0.98,
        "i": 39971.16,
    }


def test_read_frequencies_reads_a_quote_mark_as_a_character(tmp_path: Path) -> None:
    """Planted signal: a `Word` that starts with a double quote, then two ordinary rows.

    Control, in the test: the csv module with quoting left on swallows the rows after the
    quote, so `zoo` is lost. With quoting off every row survives.
    """
    path = _subtlex(tmp_path / "subtlex.txt", [("cat", 9, 0.18), ('"em', 5, 0.1), ("zoo", 7, 0.14)])

    with open(path, newline="", encoding="utf-8") as handle:
        quoting_on = [row["Word"] for row in csv.DictReader(handle, delimiter="\t")]
    assert "zoo" not in quoting_on

    assert read_frequencies(path) == {"cat": 0.18, '"em': 0.1, "zoo": 0.14}


def test_read_frequencies_refuses_a_file_without_its_columns(tmp_path: Path) -> None:
    """Planted: a tab-separated file with no `SUBTLWF` column."""
    path = tmp_path / "other.txt"
    path.write_text("Word\tFREQcount\nthe\t10\n", encoding="utf-8")
    with pytest.raises(LexlearnError, match="SUBTLWF"):
        read_frequencies(path)


def test_read_core_candidates_keeps_file_order_and_each_word_once(tmp_path: Path) -> None:
    """By hand, on a file the test writes in the d-ELP layout: every field quoted, comma
    separated. `bat` comes before `ant` and stays there; its second row is dropped."""
    path = tmp_path / "delp.csv"
    path.write_text(
        '"word_lowercase","word","difficulty"\n'
        '"bat","bat","0.1"\n'
        '"ant","Ant","-1.2"\n'
        '"bat","Bat","0.3"\n'
        '"short-lived","short-lived","2.0"\n'
        '"cow","cow","-0.5"\n',
        encoding="utf-8",
    )
    assert read_core_candidates(path) == ["bat", "ant", "short-lived", "cow"]


def test_read_core_candidates_refuses_a_file_without_its_column(tmp_path: Path) -> None:
    """Planted: a table whose word column has another name."""
    path = tmp_path / "other.csv"
    path.write_text('"word","difficulty"\n"bat","0.1"\n', encoding="utf-8")
    with pytest.raises(LexlearnError, match="word_lowercase"):
        read_core_candidates(path)


def test_read_lowercase_words_keeps_the_words_the_file_writes_in_lower_case(
    tmp_path: Path,
) -> None:
    """By hand, on a file the test writes. `the` is written in lower case. `Mark` (500)
    beats `mark` (200), so the word is a name there and is left out. `Polish` (100) loses to
    `polish` (300), so that one stays. `I` is capitalised and alone on its key."""
    path = _subtlex(
        tmp_path / "subtlex.txt",
        [
            ("the", 1501908, 29449.18),
            ("Polish", 100, 1.96),
            ("polish", 300, 5.88),
            ("Mark", 500, 9.8),
            ("mark", 200, 3.92),
            ("I", 2038529, 39971.16),
        ],
    )
    assert read_lowercase_words(path) == {"the", "polish"}
    assert read_lowercase_words(path) < set(read_frequencies(path))


_BOOK_HEADER = "Word,Count,Zipf_freq,Lemma,CD_book_count_raw,AllPoS,AllPoSFreq,CPWD_raw"


def _book_file(path: Path, rows: list[tuple[str, str, int, int, str, str]]) -> Path:
    """Write rows of (Word, Lemma, Count, books, AllPoS, AllPoSFreq) in the layout of a
    CYP-LEX age-band file: a byte-order mark, comma separated, CRLF line ends, and columns
    this project does not read on either side of the ones it does."""
    lines = [_BOOK_HEADER]
    lines += [
        f"{word},{count},4.5,{lemma},{books},{tags},{times},7"
        for word, lemma, count, books, tags, times in rows
    ]
    path.write_bytes(b"\xef\xbb\xbf" + ("\r\n".join(lines) + "\r\n").encode("utf-8"))
    return path


def test_read_book_words_reads_the_layout_and_picks_the_commonest_tag(tmp_path: Path) -> None:
    """By hand, on a file the test writes in the CYP-LEX layout.

    The byte-order mark must not end up in the first column's name, and the CRLF must not
    end up in the last value read. `stepping` carries two tags, 19 times `JJ` and 319 times
    `VBG`: the pair is written `19.319`, which a reader that took it for a number would get
    wrong. `tie` carries two tags equally often and keeps the first. `Harry` stays
    capitalised and its lemma is lower-cased. `frog` is listed twice and keeps the row with
    the larger count, at its first place in the file. `odd` has three tags and two counts,
    so it has no tag."""
    path = _book_file(
        tmp_path / "books.csv",
        [
            ("stepping", "step", 338, 162, "JJ.VBG", "19.319"),
            ("frog", "frog", 2, 1, "NN", "2"),
            ("Harry", "Harry", 900, 12, "NNP", "900"),
            ("tie", "tie", 8, 3, "NN.VB", "4.4"),
            ("frog", "frog", 10, 6, "NN.VB", "9.1"),
            ("odd", "odd", 5, 2, "JJ.NN.RB", "3.2"),
        ],
    )
    assert read_book_words(path) == [
        BookWord(word="stepping", lemma="step", count=338, books=162, tag="VBG"),
        BookWord(word="frog", lemma="frog", count=10, books=6, tag="NN"),
        BookWord(word="Harry", lemma="harry", count=900, books=12, tag="NNP"),
        BookWord(word="tie", lemma="tie", count=8, books=3, tag="NN"),
        BookWord(word="odd", lemma="odd", count=5, books=2, tag=""),
    ]


def test_read_book_words_refuses_a_missing_column_and_a_count_that_is_no_integer(
    tmp_path: Path,
) -> None:
    """Planted: a file with no `Lemma` column, and a file whose count is `3.5`. A count is
    exact, so a reader that rounded it would hide a file that is not the one registered."""
    other = tmp_path / "other.csv"
    other.write_text("Word,Count,CD_book_count_raw,AllPoS,AllPoSFreq\ncat,3,1,NN,3\n")
    with pytest.raises(LexlearnError, match="Lemma"):
        read_book_words(other)
    with pytest.raises(ValueError, match=r"3\.5"):
        read_book_words(_book_file(tmp_path / "bad.csv", [("cat", "cat", "3.5", 1, "NN", "3")]))


@pytest.mark.parametrize(
    ("parse", "expected"),
    [
        ("{walk}>ed>", ("walk",)),
        ("<un<{happy}", ("happy",)),
        ("{back}{pack}", ("back", "pack")),
        ("{caut--ious}>ly>", ("cautious",)),
        ("{able}>ity>>s>", ("able",)),
        ("{Went}", ("went",)),
        ("NA", ("word",)),
        ("", ("word",)),
    ],
)
def test_roots_are_what_sits_in_braces(parse: str, expected: tuple[str, ...]) -> None:
    """By hand, on the parses the English Lexicon Project gives these shapes of word: a
    suffix, a prefix, a compound, a root joined with `--`, two suffixes, a capital, and no
    parse at all, which leaves the word as its own root."""
    assert roots(parse, "word") == expected


def test_read_roots_keeps_lower_case_words_and_the_first_row_of_each(tmp_path: Path) -> None:
    """By hand, on a file the test writes with an unnamed first column, as the project's
    export has. `Adlai` is capitalised and left out. `walked` is listed twice and keeps its
    first parse. `agar` has no parse and is its own root. The word column is the one asked
    for: read by `other`, the same file gives other keys."""
    path = tmp_path / "lexicon.csv"
    path.write_text(
        '"","word","other","MorphSp"\n'
        '"1","walked","x","{walk}>ed>"\n'
        '"2","Adlai","y","NA"\n'
        '"3","agar","z","NA"\n'
        '"4","walked","w","{wrong}"\n'
        '"5","backpack","v","{back}{pack}"\n',
        encoding="utf-8",
    )
    assert read_roots(path, "word") == {
        "walked": ("walk",),
        "agar": ("agar",),
        "backpack": ("back", "pack"),
    }
    assert set(read_roots(path, "other")) == {"x", "y", "z", "w", "v"}
    with pytest.raises(LexlearnError, match="word_lowercase"):
        read_roots(path, "word_lowercase")


#: A file in VarCon's layout, one case per cluster. The comment on each line is the case.
_VARCON = """\
# defense <verified> (level 35)
A Cv: defense / B C: defence
A Cv: defenses / B C: defences

# ax (level 40)
A: ax / A. B: axe

# chaperon (level 50)
A Bv: chaperon / Av B: chaperone

# gray (level 20)
A Cv: gray / AV B C: grey

# organize (level 20)
A Z: organize / B: organise

# prize (level 20)
A B: prize | reward
A C: prize / B: prise | otherwise

# draft (level 20)
A C: draft / B: draught | current of air
A B: draught | (-) british: game of checkers

# program (level 10)
A C D 1: program / B Dv 2: programme | <N>

# bloke (level 50)
B: bloke

# glamour (level 35)
A B: glamour / AV: glamor

# na\xefvet\xe9 (level 60)
A B: naivete / Av Bv: na\xefvet\xe9
"""


def test_read_british_spellings_returns_what_america_spells_another_way(tmp_path: Path) -> None:
    """By hand, on a file the test writes in VarCon's layout, one case per cluster.

    Returned: `defence` and `defences` (preferred British, American spells it `defense`),
    `chaperone` and `grey` (preferred British, only a variant in America), `organise`
    (America takes the `Z` spelling), `prise` (British in one sense of two), `draught`
    (British in one sense, though the other is spelled alike in both: one sense is enough)
    and `programme` (a column number sits among its tags).

    Not returned: every American spelling, `axe` (an equal American variant, `A.`), `prize`,
    `bloke` (British, and America has no other spelling for it), `glamour` (preferred in
    both; `glamor` is the American variant) and the accented word, which shows the file is
    read as Latin-1: read as UTF-8 it would not decode at all."""
    path = tmp_path / "varcon.txt"
    path.write_bytes(_VARCON.encode("latin-1"))
    assert read_british_spellings(path) == {
        "defence",
        "defences",
        "chaperone",
        "grey",
        "organise",
        "prise",
        "draught",
        "programme",
    }
    with pytest.raises(UnicodeDecodeError):
        path.read_text(encoding="utf-8")

    empty = tmp_path / "empty.txt"
    empty.write_text("# a heading and nothing else\n\nno colon on this line\n", encoding="latin-1")
    with pytest.raises(LexlearnError, match="holds no line of the form"):
        read_british_spellings(empty)


# --------------------------------------------------------------------------
# copies: how often a word is shown in one pass
# --------------------------------------------------------------------------


def test_copies_is_the_rounded_log2_of_the_frequency_plus_two() -> None:
    """Analytic oracle: `round(log2(f + 2))`, worked by hand at points where the logarithm
    is whole or far from a half.

    log2(0 + 2) = 1, log2(2 + 2) = 2, log2(6 + 2) = 3 and log2(14 + 2) = 4, so 0, 2, 6 and
    14 per million give 1, 2, 3 and 4 copies. 0.02 is the rarest core word of the base
    config: log2(2.02) = 1.01, one copy. 39,971 is among its commonest: log2(39,973) =
    15.29, fifteen.

    The boundary. One copy becomes two where log2(f + 2) = 1.5, at f = 2 ** 1.5 - 2 =
    0.828. So 0.82 gives 1 and 0.84 gives 2: a floor in place of the rounding would give 1
    for both, and a ceiling 2 for both.

    A negative frequency is a mistake upstream and raises. Invariants, on 400 seeded
    frequencies drawn evenly on the log scale from 0.001 to 100,000 with the hand points
    among them: no count is under 1, and a higher frequency never has fewer copies."""
    assert [copies(f) for f in (0, 0.02, 2, 6, 14, 39971)] == [1, 1, 2, 3, 4, 15]
    assert 0.82 < 2**1.5 - 2 < 0.84
    assert (copies(0.82), copies(0.84)) == (1, 2)
    assert type(copies(6.0)) is int

    for negative in (-0.01, -3.0):
        with pytest.raises(ValueError, match="cannot be negative"):
            copies(negative)

    rng = random.Random(20261011)
    sample = sorted(
        [0.0, 0.02, 0.82, 0.84, 2.0, 6.0, 14.0, 39971.0]
        + [10 ** rng.uniform(-3, 5) for _ in range(400)]
    )
    counts = [copies(f) for f in sample]
    assert min(counts) == 1 and max(counts) == copies(sample[-1]) >= 15
    assert all(lower <= higher for lower, higher in zip(counts, counts[1:], strict=False))
    assert set(counts) == set(range(1, max(counts) + 1)), "the sample skips a count"


# --------------------------------------------------------------------------
# feature_correlations
# --------------------------------------------------------------------------


def _small_words():
    """Twelve core rows with ties and two missing `opc` values, then four holdout rows built
    to pull every correlation toward +1 if they were counted."""
    import pandas as pd

    core = {
        "opc": [1.0, 1.5, None, 2.0, 0.5, 1.5, 3.0, None, 1.25, 0.0, 2.5, 1.0],
        "n_neighbours": [3, 1, 0, 7, 12, 1, 2, 0, 5, 9, 1, 4],
        "log_freq": [2.1, 0.4, 0.9, 1.7, 3.2, 0.4, 0.2, 1.1, 2.6, 2.9, 0.7, 1.3],
        "length": [3, 7, 9, 4, 3, 6, 8, 10, 4, 3, 7, 5],
    }
    extra = {
        "opc": [10.0, 20.0, 30.0, 40.0],
        "n_neighbours": [100, 200, 300, 400],
        "log_freq": [10.0, 20.0, 30.0, 40.0],
        "length": [20, 21, 22, 23],
    }
    n_core, n_extra = len(core["length"]), len(extra["length"])
    return pd.DataFrame(
        {
            "word": pd.array([f"w{i}" for i in range(n_core + n_extra)], dtype="string"),
            "role": pd.array(["core"] * n_core + ["holdout"] * n_extra, dtype="string"),
            "family": pd.array([f"w{i}" for i in range(n_core + n_extra)], dtype="string"),
            "length": pd.array(core["length"] + extra["length"], dtype="int32"),
            "n_phonemes": pd.array(core["length"] + extra["length"], dtype="int32"),
            "log_freq": pd.array(core["log_freq"] + extra["log_freq"], dtype="float64"),
            "opc": pd.array(
                [math.nan if value is None else value for value in core["opc"] + extra["opc"]],
                dtype="float64",
            ),
            "n_neighbours": pd.array(core["n_neighbours"] + extra["n_neighbours"], dtype="int32"),
            "opc_2": pd.array([2.0] * (n_core + n_extra), dtype="float64"),
            "n_neighbours_2": pd.array([9] * (n_core + n_extra), dtype="int32"),
            "opc_3": pd.array([3.0] * (n_core + n_extra), dtype="float64"),
            "n_neighbours_3": pd.array([27] * (n_core + n_extra), dtype="int32"),
            "background_rank": pd.array([None] * (n_core + n_extra), dtype="Int32"),
            "books": pd.array([None] * (n_core + n_extra), dtype="Int32"),
            "copies": pd.array([1] * (n_core + n_extra), dtype="int32"),
        }
    )


def test_feature_correlations_match_scipy_on_the_core_rows_pair_by_pair() -> None:
    """Reference oracle: `scipy.stats.spearmanr` on the core rows where both features have a
    value, one pair at a time.

    Tolerance 1e-12: both sides are float64 rank correlations of twelve numbers, so they can
    differ only in rounding. Then the planted rows: counting the four holdout rows moves the
    `opc` and `log_freq` entry by more than 0.3, which is what the check would miss if roles
    were ignored.
    """
    from scipy.stats import spearmanr

    words = schemas.validate(_small_words(), "words")
    got = feature_correlations(words)
    assert tuple(got.index) == FEATURES
    assert tuple(got.columns) == FEATURES

    core = words[words["role"] == "core"]
    for a in FEATURES:
        for b in FEATURES:
            both = core[[a, b]].astype("float64").dropna()
            expected = 1.0 if a == b else float(spearmanr(both[a], both[b]).statistic)
            assert abs(got.loc[a, b] - expected) < 1e-12, (a, b)
    assert len(core[["opc", "length"]].dropna()) == 10  # the pair rests on fewer words

    everything = words[list(FEATURES)].astype("float64").corr(method="spearman")
    assert abs(everything.loc["opc", "log_freq"] - got.loc["opc", "log_freq"]) > 0.3


def test_the_confirmatory_feature_is_one_of_the_features() -> None:
    """Invariant: every feature, the pre-specified one included, is a numeric column of the
    `words` table, so Stage 5b can read it."""
    numeric = {spec.name for spec in schemas.SCHEMAS["words"] if spec.dtype in ("int32", "float64")}
    assert CONFIRMATORY in FEATURES
    assert set(FEATURES) <= numeric
    assert len(set(FEATURES)) == len(FEATURES)


# --------------------------------------------------------------------------
# BRIDGE's lexicon as the pool
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tokenizer():
    """The one tokenizer of this module, built after the device is set to the CPU."""
    from lexlearn import bridge

    bridge.configure_bridge_device("cpu")
    return bridge.make_tokenizer()


@pytest.fixture(scope="module")
def pool(tokenizer):
    """`_pool(tokenizer)`, computed once for the module: `(words, n_phonemes, n_neighbours,
    sum_dist)` over every word BRIDGE can take. About two seconds.

    The `planted` and `built` fixtures hand this one pool to every build they make, so no
    test may change it. Its sha256 is taken before the first test and after the last, and
    a difference is an error at teardown."""
    from lexlearn.words import _pool

    value = _pool(tokenizer)
    before = hashlib.sha256(repr(value).encode("utf-8")).hexdigest()
    yield value
    after = hashlib.sha256(repr(value).encode("utf-8")).hexdigest()
    assert after == before, "a test changed the pool this module shares"


def _with_words(cfg, **changes):
    """`cfg` with fields of its `words` section replaced."""
    return cfg.model_copy(update={"words": cfg.words.model_copy(update=changes)})


def _words_of(frame, role: str) -> set[str]:
    """The words that hold `role` in a `words` table."""
    return set(frame.loc[frame["role"] == role, "word"])


@pytest.mark.bridge
def test_bridges_phonemes_strip_to_one_symbol_per_vowel(tokenizer) -> None:
    """Oracle: BRIDGE's phoneme table. Each vowel is listed at three stress levels and every
    other phoneme once, so stripping leaves a third of the digit-bearing names plus the rest."""
    names = list(tokenizer.phoneme_tokenizer.phoneme_table.phonemes)
    with_digit = [name for name in names if any(character.isdigit() for character in name)]
    plain = [name for name in names if name not in with_digit]
    assert with_digit and len(with_digit) % 3 == 0

    stripped = strip_stress(names)
    assert not any(character.isdigit() for name in stripped for character in name)
    assert len(set(stripped)) == len(with_digit) // 3 + len(plain)
    assert strip_stress(plain) == plain


@pytest.mark.bridge
def test_the_pool_is_bridges_screened_lexicon_and_pint_scores_above_mint(tokenizer, pool) -> None:
    """Oracles: `bridge.screen_words` for membership, and for the two values the figures of
    the validated measurement this function was moved from (*mint* 1.375, *pint* 1.750).

    The pool size is a pin, measured at BRIDGE `32b66a45`: 123,472 English keys less 7,916
    that are not plain words, 2 with an unknown phoneme and 2 too long. When BRIDGE's
    dictionary moves, this fails first and every `opc` value has moved with it.
    """
    from lexlearn import bridge

    words, n_phonemes, n_neighbours, sum_dist = pool
    assert len(words) == len(n_phonemes) == len(n_neighbours) == len(sum_dist) == 115_552
    assert words == sorted(set(words))
    kept, dropped = bridge.screen_words(tokenizer, words)
    assert kept == words and not dropped
    present = set(words)
    for planted in ("cattail", "antidisestablishmentarianism", "aaron's", "able-bodied", ""):
        assert planted not in present

    row = {word: i for i, word in enumerate(words)}
    mint, pint, cat = row["mint"], row["pint"], row["cat"]
    assert n_phonemes[cat] == 3
    # 1.375 is 11 / 8 and 1.750 is 7 / 4, checked in integers.
    assert sum_dist[mint] * 8 == n_neighbours[mint] * 11
    assert sum_dist[pint] * 4 == n_neighbours[pint] * 7
    assert sum_dist[pint] * n_neighbours[mint] > sum_dist[mint] * n_neighbours[pint]


@pytest.mark.bridge
@pytest.mark.parametrize("word", ["upon", "echo"])
def test_pool_sounds_are_compared_with_stress_removed(tokenizer, pool, word: str) -> None:
    """Reference oracle: a naive scan of the pool for the word's one-edit neighbours, with
    the plain dynamic-programming distance over sounds from `bridge.pronunciation`.

    *mint* and *pint* cannot tell whether stress was removed: their neighbours carry their
    stress. These two words can. The scan is run both ways and must disagree, and the pool
    must match the stripped one.
    """
    from lexlearn import bridge

    words, _, n_neighbours, sum_dist = pool
    near = [
        other
        for other in words
        if abs(len(other) - len(word)) <= 1 and _naive_distance(word, other) == 1
    ]

    def scan(strip: bool) -> int:
        def sounds(spelling: str) -> tuple[str, ...]:
            phones = bridge.pronunciation(tokenizer, spelling)
            return tuple(strip_stress(phones) if strip else phones)

        return sum(_naive_distance(sounds(word), sounds(other)) for other in near)

    assert near
    assert scan(strip=True) != scan(strip=False)
    row = words.index(word)
    assert (n_neighbours[row], sum_dist[row]) == (len(near), scan(strip=True))


# --------------------------------------------------------------------------
# build_words, on a registry the test writes
# --------------------------------------------------------------------------

#: Ordinary short words. Each is in BRIDGE's dictionary and has spelling neighbours.
ORDINARY = (
    "bat", "bed", "big", "cap", "cat", "dig", "dog", "fun", "hat", "hen", "hint", "hop",
    "map", "mint", "pen", "pig", "pint", "red", "run", "sun", "tap", "ten", "tint", "tip",
)  # fmt: skip

#: A common word with no one-edit spelling neighbour among BRIDGE's words.
LONELY = "beautiful"

#: Source words that must not become candidates, with the first screen each fails. All but
#: `zebra` are also given a frequency, so a drop counted as `no_frequency` is a miscount.
PLANTED = {
    "short-lived": "not_alphabetic",
    "qwertyuiopzz": "no_pronunciation",
    "cattail": "unknown_phoneme",
    "supercalifragilisticexpealidoshus": "too_long",
    "lives": "several_pronunciations",
    "zebra": "no_frequency",
}

#: Pool words with a frequency that the core source does not list. Sorted.
SPARE = (
    "bird", "boat", "corn", "desk", "fish", "frog", "gold", "lake", "milk", "moon", "star", "tree",
)  # fmt: skip

#: The planted children's-book file: (form, lemma, count, books, tags, tag counts), then the
#: screen that must stop the form, or `None` for a form that must be listed. Each form is
#: built to fail one screen and pass every later one, so a count in the wrong place shows.
BOOK_FORMS: tuple[tuple[tuple[str, str, int, int, str, str], str | None], ...] = (
    # BRIDGE cannot take it: a capital, no dictionary entry, a British spelling it lacks.
    (("Harry", "Harry", 900, 12, "NNP", "900"), "not_in_pool"),
    (("qwertyuiopzz", "qwertyuiopzz", 3, 1, "NN", "3"), "not_in_pool"),
    (("colour", "colour", 50, 9, "NN", "50"), "not_in_pool"),
    (("", "", 7, 1, "NN", "7"), "not_in_pool"),
    # `lives` is a source word too. The earlier screen is the one counted.
    (("wind", "wind", 80, 9, "NN.VB", "60.20"), "several_pronunciations"),
    (("lives", "life", 70, 9, "NNS.VBZ", "40.30"), "several_pronunciations"),
    # `beautiful` is a source word that `require_opc` keeps out of the core. Still a source word.
    (("cat", "cat", 90, 9, "NN", "90"), "core_source_word"),
    (("beautiful", "beautiful", 60, 9, "JJ", "60"), "core_source_word"),
    # Its lemma is a source word (`pig`, `run`), a root of one (`beauty`, of `beautiful`),
    # or the lemma the book file gives a source word (`life`, of `lives`).
    (("pigs", "pig", 20, 8, "NNS", "20"), "form_of_core_source_word"),
    (("ran", "run", 30, 9, "VBD", "30"), "form_of_core_source_word"),
    (("beauties", "beauty", 4, 2, "NNS", "4"), "form_of_core_source_word"),
    (("life", "life", 40, 9, "NN", "40"), "form_of_core_source_word"),
    # The frequency file writes `Lake`, and has no `newt` at all.
    (("lake", "lake", 15, 5, "NN", "15"), "not_lowercase_in_frequency_source"),
    (("newt", "newt", 6, 3, "NN", "6"), "not_lowercase_in_frequency_source"),
    # The commonest tag decides: `fig` is mostly a name here, `plum` mostly is not.
    (("gosh", "gosh", 25, 7, "UH", "25"), "name_or_interjection"),
    (("fig", "fig", 10, 4, "NN.NNP", "2.8"), "name_or_interjection"),
    (("plum", "plum", 12, 5, "NNP.NN", "3.9"), None),
    # The lexicon has no `kiwi`, and lists `Elk` with a capital.
    (("kiwi", "kiwi", 5, 2, "NN", "5"), "not_in_morphology_source"),
    (("elk", "elk", 5, 2, "NN", "5"), "not_in_morphology_source"),
    # Spellings Britain prefers (`defence`, `mould`) and an equal American variant (`axe`).
    # No screen asks how a word is spelled, so all three are listed.
    (("defence", "defence", 18, 8, "NN", "18"), None),
    (("mould", "mould", 9, 4, "NN", "9"), None),
    (("axe", "axe", 2, 4, "NN", "2"), None),
    # A root that is a source word (`sun`), and one that is a root of a source word (`beauty`).
    (("sunny", "sunny", 14, 6, "JJ", "14"), "root_of_core_source_word"),
    (("beautify", "beautify", 2, 1, "VB", "2"), "root_of_core_source_word"),
    # One word per family: the commoner form, then the one in more books, then by spelling.
    (("frog", "frog", 10, 6, "NN", "10"), None),
    (("frogs", "frog", 4, 3, "NNS", "4"), "family_already_listed"),
    (("boat", "boat", 5, 3, "NN", "5"), "family_already_listed"),
    (("boats", "boat", 5, 4, "NNS", "5"), None),
    (("star", "star", 5, 2, "NN", "5"), None),
    (("stars", "star", 5, 2, "NNS", "5"), "family_already_listed"),
    (("moon", "moon", 9, 6, "NN", "9"), None),
    (("tree", "tree", 9, 6, "NN", "9"), None),
    (("desk", "desk", 3, 9, "NN", "3"), None),
    (("yam", "yam", 1, 1, "NN", "1"), None),
    # Two rows repeat a form with a smaller count. They must change nothing.
    (("frog", "frog", 2, 1, "NN", "2"), "a repeated row"),
    (("", "", 1, 1, "NN", "1"), "a repeated row"),
)

#: The list those forms give, in rank order, with the books each word is in. By hand: books
#: first (`desk`, in 9, leads though it is met 3 times; `defence`, in 8, is next), then how
#: often the family is met over all its forms, then spelling. In 6 books: `frog` 14 (10 and
#: the 4 of `frogs`), then `moon` and `tree` at 9 by spelling. In 4 books: `boats` 10 (its 5
#: and the 5 of `boat`), `mould` 9, `axe` 2. `mould` is met more often than the form `boats`
#: alone, so a tie broken on the chosen form's count would put it first.
LISTED = (
    "desk", "defence", "frog", "moon", "tree", "plum", "boats", "mould", "axe", "star", "yam",
)  # fmt: skip
LISTED_BOOKS = (9, 8, 6, 6, 6, 5, 4, 4, 4, 2, 1)

#: The planted lexicon in the layout of the English Lexicon Project's export: word, parse.
LEXICON = {
    "pigs": "{pig}>s>", "ran": "{ran}", "beauties": "{beauty}>s>", "life": "{life}",
    "gosh": "{gosh}", "fig": "{fig}", "plum": "{plum}", "Elk": "{elk}", "lake": "{lake}",
    "defence": "{defence}", "mould": "{mould}", "axe": "{axe}", "sunny": "{sun}>y>",
    "beautify": "{beauty}>ify>", "frog": "{frog}", "frogs": "{frog}>s>", "boat": "{boat}",
    "boats": "{boat}>s>", "star": "{star}", "stars": "{star}>s>", "moon": "{moon}",
    "tree": "{tree}", "desk": "{desk}", "yam": "NA", "wind": "{wind}", "cat": "{cat}",
}  # fmt: skip

_PLANTED_SPELLINGS = """\
# defense <verified> (level 35)
A Cv: defense / B C: defence

# mold (level 35)
A: mold / B: mould | <N>

# ax (level 40)
A: ax / A. B: axe
"""


@pytest.fixture
def planted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, smoke_config, pool):
    """A registry of small files written by the test, and a configuration that reads it.

    The core source lists its words in reverse order and repeats one row. Each word's parse
    is itself in braces, but `beautiful`, which is `{beauty}>ful>`. The frequency file
    capitalises `Red` and `Lake` and holds entries BRIDGE cannot take. A second core source,
    `planted_threes`, lists only the three-letter words, so `length` does not vary on it.

    Two more files serve the background list: `planted_books` (:data:`BOOK_FORMS`) and
    `planted_lexicon` (:data:`LEXICON`). `planted_spellings` is read by every build, to
    count the spellings Britain prefers: it gives `defence` and `mould`, and not `axe`. The
    configuration returned names no background source, so it builds a core and a holdout
    only. The `listed` fixture turns the list on.

    The pool is the real one, from the real `_pool`, computed once for the module and handed
    back on every build. These tests are about which words are chosen, and scoring the pool
    again for each would cost two seconds a build.
    """
    import lexlearn.paths
    import lexlearn.words

    monkeypatch.setattr(lexlearn.words, "_pool", lambda _tokenizer: pool)

    listed = sorted([*ORDINARY, LONELY, *PLANTED], reverse=True)
    parse = {word: f"{{{word}}}" for word in listed} | {LONELY: "{beauty}>ful>"}
    core = tmp_path / "core.csv"
    core.write_text(
        '"word_lowercase","word","MorphSp"\n'
        + "".join(f'"{w}","{w}","{parse[w]}"\n' for w in [*listed, "cat"]),
        encoding="utf-8",
    )
    threes = tmp_path / "threes.csv"
    threes.write_text(
        '"word_lowercase","MorphSp"\n'
        + "".join(f'"{w}","{{{w}}}"\n' for w in ORDINARY if len(w) == 3),
        encoding="utf-8",
    )
    rows = [
        ("Red" if word == "red" else word, 100 + i, 1.0 + i)
        for i, word in enumerate([*ORDINARY, LONELY])
    ]
    rows += [(word, 40, 0.5) for word in SPARE if word != "lake"]
    rows += [("Lake", 50, 2.5), ("cattail", 3, 0.06), ("qwertyuiopzz", 2, 0.04)]
    rows += [
        (word, 1, 0.02) for word in PLANTED if word not in ("zebra", "cattail", "qwertyuiopzz")
    ]
    # Every book form but `newt` gets a frequency, so only the screen planted for it stops it.
    # `axe` gets 6 per million where the rest get 0.75, so one listed word has several copies.
    known = {word.lower() for word, _, _ in rows}
    forms = dict.fromkeys(form[0] for form, _ in BOOK_FORMS if form[0])
    rows += [
        (word, 30, 6.0 if word == "axe" else 0.75)
        for word in forms
        if word.lower() not in known and word != "newt"
    ]
    frequency = _subtlex(tmp_path / "frequency.txt", rows)
    books = _book_file(tmp_path / "books.csv", [form for form, _ in BOOK_FORMS])
    lexicon = tmp_path / "lexicon.csv"
    lexicon.write_text(
        '"","word","Length","MorphSp"\n'
        + "".join(f'"{i}","{w}","{len(w)}","{m}"\n' for i, (w, m) in enumerate(LEXICON.items(), 1)),
        encoding="utf-8",
    )
    spellings = tmp_path / "spellings.txt"
    spellings.write_bytes(_PLANTED_SPELLINGS.encode("latin-1"))

    blank: dict[str, object] = dict.fromkeys(external.FIELDS, "")
    blank.update(tier=1, redistributable=False, required_for=[], n_items=0, fields_used=[])
    lines: list[str] = []
    registered = {
        "planted_core": core,
        "planted_threes": threes,
        "planted_frequency": frequency,
        "planted_books": books,
        "planted_lexicon": lexicon,
        "planted_spellings": spellings,
    }
    for name, path in registered.items():
        entry = blank | {
            "retrieved": "2026-10-09",
            "path": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        lines.append(f"[sources.{name}]")
        lines += [f"{field} = {json.dumps(value)}" for field, value in entry.items()]
    manifest = tmp_path / "MANIFEST.toml"
    manifest.write_text("\n".join(lines) + "\n", encoding="utf-8")
    monkeypatch.setattr(lexlearn.paths, "EXTERNAL_MANIFEST", manifest)

    return _with_words(
        smoke_config,
        core_source="planted_core",
        frequency_source="planted_frequency",
        background_source=None,
        morphology_source="planted_lexicon",
        spelling_source="planted_spellings",
        core_size=None,
        holdout_size=5,
        require_opc=False,
        seed=7,
    )


@pytest.fixture
def listed(planted):
    """The planted configuration with its background list turned on."""
    return _with_words(planted, background_source="planted_books")


@pytest.mark.bridge
def test_build_words_follows_the_selection_rule_on_a_planted_registry(
    planted, tokenizer, pool
) -> None:
    """Planted signals and a reference oracle, with no external file.

    Every word of `PLANTED` is lost to the reason planted for it and to no other. The roles
    are then the contract's rule written out again here from the same seed: sort the
    candidates, permute once, holdout first, core next. The source file is in reverse order,
    so a rule that shuffled file order fails. Sets and counts are compared exactly. No
    background source is named, so there is no background row and no background report.
    """
    import numpy as np

    from lexlearn import bridge

    frame, report = build_words(planted, tokenizer)
    schemas.validate(frame, "words")

    assert report["n_source_words"] == len(ORDINARY) + 1 + len(PLANTED)
    assert report["dropped"] == {
        **dict.fromkeys(DROP_REASONS, 0),
        **dict.fromkeys(PLANTED.values(), 1),
    }
    assert report["n_candidates"] == 25
    assert report["n_pool"] == len(pool[0])
    assert report["roles"] == {"core": 20, "background": 0, "holdout": 5}
    assert tuple(report["roles"]) == ROLES
    assert report["background"] is None

    candidates = sorted([*ORDINARY, LONELY])
    rng = np.random.default_rng(7)
    order = rng.permutation(len(candidates))
    holdout = {candidates[i] for i in order[:5]}
    core = {candidates[i] for i in order[5:]}
    assert _words_of(frame, "holdout") == holdout
    assert _words_of(frame, "core") == core
    assert list(frame["word"]) == [*sorted(core), *sorted(holdout)]
    assert frame["background_rank"].isna().all() and frame["books"].isna().all()

    lonely = frame[frame["word"] == LONELY].iloc[0]
    assert lonely["n_neighbours"] == 0 and math.isnan(lonely["opc"])
    assert report["core_opc_share"] == (19 / 20 if LONELY in core else 1.0)
    # `beautiful` has more letters than sounds, so the two counts cannot stand in for each other.
    sounds = bridge.pronunciation(tokenizer, LONELY)
    assert len(sounds) != len(LONELY)
    assert (lonely["length"], lonely["n_phonemes"]) == (len(LONELY), len(sounds))
    # 1.0 + i per million for the i-th ordinary word, so `bat` has 1 and log10(1 + 1).
    assert abs(frame.loc[frame["word"] == "bat", "log_freq"].iloc[0] - math.log10(2.0)) < 1e-12
    # The frequency file writes `Red`, the 18th ordinary word: 18.0 per million, log10(19).
    assert ORDINARY.index("red") == 17
    assert abs(frame.loc[frame["word"] == "red", "log_freq"].iloc[0] - math.log10(19.0)) < 1e-12

    other, _ = build_words(_with_words(planted, seed=8), tokenizer)
    assert _words_of(other, "holdout") != holdout


@pytest.mark.bridge
def test_the_background_list_drops_each_planted_form_at_its_own_screen(
    listed, tokenizer, pool
) -> None:
    """Planted signals, each with the screen that must stop it, and a ranking worked by hand.

    `BOOK_FORMS` plants 34 forms. Each is built to fail one screen and pass every later
    one, so the count per screen is the count of forms planted for it, and a screen run out
    of order or skipped moves a count. Two more rows repeat a form with a smaller count and
    must change nothing.

    The eleven survivors are ranked by hand in `LISTED`: books first, then how often the
    family is met, then spelling. `desk` leads on books though it is the rarest but one.
    `boats` stands for its family because it is in more books than `boat` at the same
    count, and `star` because it is spelled first at the same count and books.

    No screen asks how a word is spelled. `defence` and `mould` are spellings Britain
    prefers, as the planted spelling file says. Both pass every screen, so both are listed,
    each as a family of its own: `defence` second, in 8 books, and `mould` between `boats`
    and `axe`, in 4 books like them and met 9 times against 10 and 2. The list does not
    read the spelling file at all: told of a spelling source the registry does not hold, it
    is the same list.

    The forms that are lost must be lost and accounted for: lost and listed sum to the
    forms read."""
    from lexlearn import bridge

    source_words = read_core_candidates(external.source_file("planted_core"))
    found, report = background_list(listed.words, tokenizer, set(pool[0]), source_words)

    planted_for = [screen for _, screen in BOOK_FORMS if screen != "a repeated row"]
    assert len(planted_for) == 34
    assert report["dropped"] == {screen: planted_for.count(screen) for screen in BACKGROUND_SCREENS}
    assert all(count > 0 for count in report["dropped"].values()), "a screen has no planted form"
    assert tuple(report["dropped"]) == BACKGROUND_SCREENS
    assert report["n_word_forms"] == 34 and report["n_listed"] == 11
    assert sum(report["dropped"].values()) + report["n_listed"] == report["n_word_forms"]
    assert report["source"] == "planted_books"

    assert tuple(form.word for form in found) == LISTED
    assert tuple(form.books for form in found) == LISTED_BOOKS
    assert {form.word for form in found} == {
        form[0] for form, screen in BOOK_FORMS if screen is None
    }
    # The controls behind three of the planted fates, read from BRIDGE itself.
    assert bridge.pronunciation(tokenizer, "colour") is None
    assert bridge.pronunciation_count(tokenizer, "wind") > 1
    assert bridge.pronunciation_count(tokenizer, "defence") == 1 and "defence" in pool[0]
    # The two spellings Britain prefers are in the planted spelling file and on the list.
    british = read_british_spellings(external.source_file("planted_spellings"))
    assert british == {"defence", "mould"} and british < set(LISTED)
    assert (LISTED.index("defence"), LISTED.index("mould")) == (1, 7)
    unread = listed.words.model_copy(update={"spelling_source": "nowhere"})
    assert background_list(unread, tokenizer, set(pool[0]), source_words) == (found, report)

    with pytest.raises(LexlearnError, match="background_source is not set"):
        background_list(
            listed.words.model_copy(update={"background_source": None}),
            tokenizer,
            set(pool[0]),
            source_words,
        )


@pytest.mark.bridge
def test_build_words_writes_the_list_between_the_core_and_the_holdout(
    planted, listed, tokenizer
) -> None:
    """Oracle: the hand-ranked `LISTED`, and the build without a list as the control.

    The table is the core by word, then the list by rank, then the holdout by word. The
    list rows carry ranks 1 to 11 and their books, and no other row carries either. Turning
    the list on must leave the core and the holdout word for word as they were, and the
    correlations of the core with them.

    Three entries of the report are counts per role: `roles`, `entries` and
    `british_preferred`. Their core and holdout counts must not move when the list is
    turned on, and their background counts are 0 without it. With it, by hand: 11 words;
    13 entries, since `axe` is planted at 6 per million and has 3 copies (log2(8) = 3)
    and the other ten are planted at 0.5 or 0.75, under the 0.83 that earns a second; and
    2 spellings Britain prefers, `defence` and `mould`. `axe` is an equal American variant
    and is not counted. No core or holdout word is in the planted spelling file.

    `core_families` counts families, not words: each planted core word is its own root, so
    it equals the size of the core here. The registered files, where 6,309 core words are
    4,189 families, are what tell the two apart."""
    without, plain = build_words(planted, tokenizer)
    frame, report = build_words(listed, tokenizer)
    schemas.validate(frame, "words")

    core, holdout = sorted(_words_of(without, "core")), sorted(_words_of(without, "holdout"))
    assert list(frame["word"]) == [*core, *LISTED, *holdout]
    assert list(frame["role"]) == ["core"] * 20 + ["background"] * 11 + ["holdout"] * 5
    assert report["roles"] == {"core": 20, "background": 11, "holdout": 5}

    background = frame[frame["role"] == "background"]
    assert list(background["background_rank"]) == list(range(1, 12))
    assert tuple(background["books"]) == LISTED_BOOKS
    others = frame[frame["role"] != "background"]
    assert others["background_rank"].isna().all() and others["books"].isna().all()
    assert frame["word"].is_unique
    # `plum` is planted at 0.75 per million: log10(1.75), within 1e-12.
    assert abs(frame.loc[frame["word"] == "plum", "log_freq"].iloc[0] - math.log10(1.75)) < 1e-12

    assert report["feature_correlations"] == plain["feature_correlations"]
    assert report["background"]["n_listed"] == 11
    assert report["core_families"] == plain["core_families"] == 20
    per_role = ("roles", "entries", "british_preferred")
    rest = [key for key in plain if key not in (*per_role, "background")]
    assert {key: report[key] for key in rest} == {key: plain[key] for key in rest}
    for key in per_role:
        assert tuple(report[key]) == tuple(plain[key]) == ROLES, key
        assert plain[key]["background"] == 0, key
        for role in ("core", "holdout"):
            assert report[key][role] == plain[key][role], (key, role)
    assert report["entries"]["background"] == 13
    assert LISTED[8] == "axe" and list(background["copies"]) == [1] * 8 + [3] + [1] * 2
    assert report["british_preferred"] == {"core": 0, "background": 2, "holdout": 0}

    # A family is the word's roots. `beautiful` takes `beauty` from the core source's parse,
    # `boats` takes `boat` from the lexicon, and `yam`, which the lexicon does not parse, is
    # its own. Every other planted word is its own root.
    family = dict(zip(frame["word"], frame["family"], strict=True))
    assert family[LONELY] == "beauty" and family["boats"] == "boat" and family["yam"] == "yam"
    assert all(family[word] == word for word in ORDINARY)


@pytest.mark.bridge
def test_the_wider_rings_and_the_trained_neighbours_equal_a_naive_scan(
    listed, tokenizer, pool
) -> None:
    """Reference oracle: the naive scan of this file, over the real pool for three words of
    the table and over each training set for every scored word.

    The words table carries the pool rings at 2 and 3 edits beside the published one. The
    `neighbours` table carries all three rings over what a learner trained on. Planted:
    `frog` is on the background list at rank 3 and sits two edits from the scored word
    `dog`. The two words ranked above it are no nearer than three edits. So `dog` has one
    more trained neighbour at 2 edits with three background words than with two or none,
    and its count at 1 edit never moves."""
    from lexlearn import bridge
    from lexlearn.train import training_list

    frame, _ = build_words(listed, tokenizer)
    pool_words = pool[0]
    sounds = {
        word: tuple(strip_stress(bridge.pronunciation(tokenizer, word)))
        for word in {*pool_words, *frame["word"]}
    }
    for word in ("dog", "mint", "desk"):
        # A word further off in length than the widest ring cannot be in any ring.
        near = [w for w in pool_words if abs(len(w) - len(word)) <= MAX_EDITS]
        n, total = _naive_shells([word], [sounds[word]], near, [sounds[w] for w in near])
        row = frame[frame["word"] == word].iloc[0]
        assert (row["n_neighbours"], row["n_neighbours_2"], row["n_neighbours_3"]) == tuple(n[0])
        assert row["opc"] == total[0][0] / n[0][0]
        assert row["opc_2"] == total[0][1] / n[0][1] and row["opc_3"] == total[0][2] / n[0][2]

    training = {size: training_list(frame, size) for size in (0, 2, 3, 11)}
    table = trained_neighbours(frame, tokenizer, training)
    schemas.validate(table, "neighbours")
    scored = [*sorted(_words_of(frame, "core")), *sorted(_words_of(frame, "holdout"))]
    assert list(table["background_words"]) == [s for s in (0, 2, 3, 11) for _ in scored]
    assert list(table["word"]) == scored * 4
    for size, block in table.groupby("background_words"):
        items = training[size]
        n, total = _naive_shells(
            scored, [sounds[w] for w in scored], items, [sounds[w] for w in items]
        )
        for k in range(MAX_EDITS):
            assert list(block[f"n_trained_{k + 1}"]) == [row[k] for row in n], (size, k)
            mean = [t[k] / c[k] if c[k] else math.nan for c, t in zip(n, total, strict=True)]
            got = list(block[f"opc_trained_{k + 1}"])
            assert all(
                (math.isnan(a) and math.isnan(b)) or a == b for a, b in zip(got, mean, strict=True)
            ), (size, k)

    assert LISTED[2] == "frog" and _naive_distance("dog", "frog") == 2
    assert [_naive_distance("dog", word) for word in LISTED[:2]] == [3, 6]  # desk, defence
    dog = table[table["word"] == "dog"].set_index("background_words")
    assert dog.loc[3, "n_trained_2"] == dog.loc[2, "n_trained_2"] + 1
    assert dog.loc[2, "n_trained_2"] == dog.loc[0, "n_trained_2"]
    assert dog["n_trained_1"].nunique() == 1


@pytest.mark.bridge
def test_the_list_holds_no_source_word_whatever_role_the_word_got(listed, tokenizer) -> None:
    """Planted: `beautiful` has no neighbour, so `require_opc` keeps it out of the core and
    the holdout. It is in the book file, and it must not turn up as background: no word of
    the core source is ever background. The list is the same eleven words under either
    setting, and under either seed."""
    loose, _ = build_words(listed, tokenizer)
    strict, report = build_words(_with_words(listed, require_opc=True), tokenizer)
    reseeded, _ = build_words(_with_words(listed, seed=8), tokenizer)

    assert report["dropped"]["no_opc"] == 1
    assert LONELY in set(loose["word"]) and LONELY not in set(strict["word"])
    for frame in (loose, strict, reseeded):
        assert tuple(frame.loc[frame["role"] == "background", "word"]) == LISTED
    assert _words_of(reseeded, "holdout") != _words_of(loose, "holdout")


@pytest.mark.bridge
def test_two_builds_with_the_list_in_one_process_are_the_same(listed, tokenizer) -> None:
    """Invariant: nothing a build leaves behind changes the next one. The planted registry
    with its background list, built twice in this process: equal tables, equal reports. The
    registered files repeat a build without the list in this process and with it in another
    process."""
    import pandas as pd

    frame, report = build_words(listed, tokenizer)
    again, report_again = build_words(listed, tokenizer)
    pd.testing.assert_frame_equal(frame, again)
    assert report == report_again
    assert report["roles"]["background"] == 11


@pytest.mark.bridge
def test_a_larger_planted_core_keeps_the_smaller_one_up_to_every_word_left(
    planted, tokenizer
) -> None:
    """Invariant: the core is a prefix of one shuffle, so growing it moves no word out and
    leaves the holdout alone, all the way to no `core_size`, where the core is every
    candidate the holdout left. 25 planted candidates and a holdout of 5: cores of 8, 14
    and 20."""
    small, _ = build_words(_with_words(planted, core_size=8), tokenizer)
    large, _ = build_words(_with_words(planted, core_size=14), tokenizer)
    whole, whole_report = build_words(planted, tokenizer)
    assert planted.words.core_size is None

    sizes = [len(_words_of(frame, "core")) for frame in (small, large, whole)]
    assert sizes == [8, 14, 20]
    assert _words_of(small, "core") < _words_of(large, "core") < _words_of(whole, "core")
    assert _words_of(small, "holdout") == _words_of(large, "holdout") == _words_of(whole, "holdout")
    assert whole_report["roles"] == {
        "core": whole_report["n_candidates"] - 5,
        "background": 0,
        "holdout": 5,
    }


@pytest.mark.bridge
def test_the_copies_column_is_copies_of_the_planted_frequency_row_by_row(listed, tokenizer) -> None:
    """Reference oracle: `copies` of the word's frequency per million, read here from the
    planted frequency file with `read_frequencies`, one row at a time. Then the same counts
    by hand. Counts are whole numbers and are compared exactly.

    By hand. The i-th ordinary word is planted at 1 + i per million, so it has
    `round(log2(3 + i))` copies. A count of k holds while `2 ** (k - 0.5) <= f + 2 <
    2 ** (k + 0.5)`: f + 2 from 3 to 5 gives 2 copies (three words), 6 to 11 gives 3 (six),
    12 to 22 gives 4 (eleven) and 23 to 26 gives 5 (four). `beautiful`, at 25 per million,
    has 5 as well. `red` is the 18th, written `Red` in the file: 18 per million, 4 copies.
    On the list, `axe` is planted at 6 per million and has 3 copies. The other ten listed
    words are at 0.5 or 0.75, under the 0.83 that earns a second, and have 1.

    `entries` is the copies summed per role. The 25 candidates are the core and the holdout
    between them, whichever role each drew: 3 * 2 + 6 * 3 + 11 * 4 + 5 * 5 = 93. The list
    is 10 + 3 = 13."""
    frequencies = read_frequencies(external.source_file("planted_frequency"))
    frame, report = build_words(listed, tokenizer)

    assert list(frame["copies"]) == [copies(frequencies[word]) for word in frame["word"]]
    assert str(frame["copies"].dtype) == "int32"
    count = dict(zip(frame["word"], frame["copies"], strict=True))
    assert [count[word] for word in ORDINARY] == [2] * 3 + [3] * 6 + [4] * 11 + [5] * 4
    assert count[LONELY] == 5 and count["red"] == 4
    assert {frequencies[word] for word in LISTED} == {0.5, 0.75, 6.0}
    assert LISTED[8] == "axe" and frequencies["axe"] == 6.0
    assert [count[word] for word in LISTED] == [1] * 8 + [3] + [1] * 2

    assert tuple(report["entries"]) == ROLES
    for role in ROLES:
        assert report["entries"][role] == int(frame.loc[frame["role"] == role, "copies"].sum())
    assert report["entries"]["core"] + report["entries"]["holdout"] == 93
    assert report["entries"]["background"] == 13


@pytest.mark.bridge
def test_the_spelling_file_is_read_with_or_without_a_list(planted, tokenizer) -> None:
    """Planted: a spelling source the registry does not hold, under the configuration that
    builds no background list. The build must refuse it, because the spellings Britain
    prefers are counted in every table, list or no list.

    The control is the morphology source named wrongly the same way. That file is read only
    to build the list, so without a list the build goes through and its report counts no
    such spelling: the planted core and holdout hold none."""
    assert planted.words.background_source is None
    with pytest.raises(LexlearnError, match="no external source is called 'nowhere'"):
        build_words(_with_words(planted, spelling_source="nowhere"), tokenizer)

    _, report = build_words(_with_words(planted, morphology_source="nowhere"), tokenizer)
    assert report["british_preferred"] == dict.fromkeys(ROLES, 0)
    assert report["entries"]["background"] == 0


@pytest.mark.bridge
def test_an_undefined_correlation_is_reported_as_none(planted, tokenizer) -> None:
    """Planted: a core of three-letter words only, so `length` is constant and every
    correlation with it is undefined. The report says `None` there and a number elsewhere,
    and stays strict JSON."""
    _, report = build_words(_with_words(planted, core_source="planted_threes"), tokenizer)

    correlations = report["feature_correlations"]
    assert correlations["length"] == dict.fromkeys(FEATURES, None)
    others = [feature for feature in FEATURES if feature != "length"]
    for a in others:
        assert correlations[a]["length"] is None
        assert all(isinstance(correlations[a][b], float) for b in others)
    assert json.loads(json.dumps(report, allow_nan=False)) == report


@pytest.mark.bridge
def test_the_table_and_its_report_survive_the_trip_to_disk(listed, tokenizer, tmp_path) -> None:
    """Round-trip oracle: what `write_table` stores, `read_table` gives back unchanged.

    The table is built with its background list, so the two columns that are null outside
    the list make the trip with both nulls and numbers in them. The report goes into the
    sidecar as notes, so it must be strict JSON: plain numbers and no NaN. A numpy integer
    or a NaN correlation left in it would fail here.
    """
    import pandas as pd

    from lexlearn import provenance

    frame, report = build_words(listed, tokenizer)
    assert json.loads(json.dumps(report, allow_nan=False)) == report

    path = provenance.write_table(
        "words",
        frame,
        stage="words",
        config_hash="0" * 64,
        notes=report,
        path=tmp_path / "words.parquet",
    )
    back = provenance.read_table("words", path)
    pd.testing.assert_frame_equal(back, frame)
    assert str(back["background_rank"].dtype) == "Int32"
    assert int(back["background_rank"].isna().sum()) == 25 and back["background_rank"].max() == 11
    assert str(back["copies"].dtype) == "int32" and back["copies"].nunique() > 1
    sidecar = json.loads(provenance.sidecar_path(path).read_text(encoding="utf-8"))
    assert sidecar["notes"] == report
    assert sidecar["rows"] == len(frame) == 36


@pytest.mark.bridge
def test_require_opc_moves_a_word_with_no_neighbour_out_of_the_candidates(
    planted, tokenizer
) -> None:
    """Planted: `beautiful` has no neighbour. Under `require_opc` it is counted as `no_opc`
    and holds neither core nor holdout, and every row that is left has a value."""
    frame, report = build_words(_with_words(planted, require_opc=True), tokenizer)

    assert report["dropped"]["no_opc"] == 1
    assert report["n_candidates"] == 24
    assert report["core_opc_share"] == 1.0
    assert _words_of(frame, "core") | _words_of(frame, "holdout") == set(ORDINARY)
    assert frame["opc"].notna().all()


@pytest.mark.bridge
@pytest.mark.parametrize(
    ("changes", "message"),
    [
        (
            {"holdout_size": 24},
            "25 candidate words cannot fill a holdout of 24 and a core of every",
        ),
        ({"core_size": 21}, "25 candidate words cannot fill a holdout of 5 and a core of 21"),
        ({"core_source": "nowhere"}, "no external source is called 'nowhere'"),
        ({"background_source": "nowhere"}, "no external source is called 'nowhere'"),
        ({"morphology_source": "nowhere"}, "no external source is called 'nowhere'"),
        ({"spelling_source": "nowhere"}, "no external source is called 'nowhere'"),
        ({"morphology_source": "planted_threes"}, "has no column ['word']"),
        ({"spelling_source": "planted_threes"}, "holds no line of the form"),
    ],
)
def test_too_few_words_or_a_wrong_file_is_an_error_that_says_which(
    listed, tokenizer, changes: dict[str, object], message: str
) -> None:
    """Planted, one word past each limit: a holdout that leaves one core word and a core one
    larger than the 20 words left. Then each source named wrongly: one the registry does not
    hold, and a registered file of another kind. The control is `listed` itself, which
    builds."""
    with pytest.raises(LexlearnError, match=re.escape(message)):
        build_words(_with_words(listed, **changes), tokenizer)


@pytest.mark.bridge
def test_the_boundary_size_just_inside_the_limit_builds(planted, tokenizer) -> None:
    """The other side of the first limit above: a holdout that leaves two core words."""
    _, report = build_words(_with_words(planted, holdout_size=23), tokenizer)
    assert report["roles"] == {"core": 2, "background": 0, "holdout": 23}


@pytest.mark.bridge
@pytest.mark.parametrize(
    "name", ["frequency.txt", "core.csv", "books.csv", "lexicon.csv", "spellings.txt"]
)
def test_build_words_refuses_a_file_that_changed_after_it_was_registered(
    listed, tokenizer, tmp_path: Path, name: str
) -> None:
    """Planted: one byte appended to a file after the registry recorded its checksum. The
    control is the same registry untouched, which the tests above build from."""
    with open(tmp_path / name, "ab") as handle:
        handle.write(b"\n")
    with pytest.raises(LexlearnError, match="moved checksum"):
        build_words(listed, tokenizer)


# --------------------------------------------------------------------------
# build_words, on the registered files
# --------------------------------------------------------------------------


def _file_of(name: str) -> Path:
    """The verified file of a source, or a skip when it is not on this machine.

    A file that is present with the wrong checksum is not skipped: `source_file` raises and
    the test fails.
    """
    source = external.load_manifest()[name]
    if source.path is None or not source.path.is_file():
        pytest.skip(f"{name}: {source.path} is not on this machine")
    return external.source_file(name)


def _digest(frame) -> str:
    """sha256 of the table as CSV text: every value, in order."""
    return hashlib.sha256(frame.to_csv(index=False).encode("utf-8")).hexdigest()


def _report_digest(report: dict) -> str:
    """sha256 of the report as JSON text with its keys sorted: every value in it."""
    return hashlib.sha256(json.dumps(report, sort_keys=True).encode("utf-8")).hexdigest()


#: The five registered files `build_words` reads when it builds a background list.
REGISTERED = ("subtlex_us", "delp_word_level", "cyplex_7to9", "elp", "varcon")

#: British spellings and their American twins, written out by hand: the planted signal for
#: the spelling list as registered.
BRITISH = (
    "colour centre defence cosy mould draught tyre kerb storey cheque programme plough "
    "pyjamas travelled organise realise analyse jewellery grey theatre"
).split()
AMERICAN = (
    "color center defense cozy mold draft tire curb story check program plow "
    "pajamas traveled organize realize analyze jewelry gray theater"
).split()


#: The spellings Britain prefers that hold a role under `configs/base.yaml`, role by role.
#: Measured on the registered files with `read_british_spellings`, then written out here.
BRITISH_PREFERRED: dict[str, tuple[str, ...]] = {
    "core": ("analyses", "blonde", "caesar", "grey", "moustache", "mum", "theatre", "travelled"),
    "background": (
        "amongst", "apprise", "chaperone", "cosy", "defence", "diarrhoea", "draught", "lustre",
        "mould", "phoney", "sheikh", "sulphate", "sulphur",
    ),
    "holdout": ("worshipped",),
}  # fmt: skip


def _own_roots(text: str, word: str) -> tuple[str, ...]:
    """The roots of a parse, read with a regular expression of the tests' own: whatever sits
    in braces, or the word itself when nothing does. Shares no code with `words.roots`."""
    found = tuple(part.replace("--", "").lower() for part in re.findall(r"{(.*?)}", text))
    return found or (word,)


def _own_parses(sources: dict[str, Path]) -> tuple[dict[str, str], dict[str, str], set[str]]:
    """Word -> parse for the d-ELP file and for the English Lexicon Project export, each
    read with the csv module alone. Then every d-ELP word and every root of one."""
    with open(sources["delp_word_level"], newline="", encoding="utf-8") as handle:
        delp = {row["word_lowercase"]: row["MorphSp"] for row in csv.DictReader(handle)}
    with open(sources["elp"], newline="", encoding="utf-8") as handle:
        lexicon = {row["word"]: row["MorphSp"] for row in csv.DictReader(handle)}
    taken = set(delp) | {root for word, text in delp.items() for root in _own_roots(text, word)}
    return delp, lexicon, taken


@pytest.fixture(scope="module")
def sources() -> dict[str, Path]:
    """The registered files `build_words` reads, verified. Skips when one is absent."""
    return {name: _file_of(name) for name in REGISTERED}


def _with_the_list(cfg):
    """`cfg` with the registered background list turned on, as `configs/base.yaml` has it."""
    return _with_words(cfg, background_source="cyplex_7to9")


@pytest.fixture(scope="module")
def built(tokenizer, sources, pool):
    """`build_words`, remembered per `words` section so tests share the builds they have in
    common. Each build is handed the module's pool, as on the planted registry: scoring it
    again costs about two seconds a build.

    Two builds of the registered files score the pool themselves, and each must equal a
    build made here: the direct build of the twice-the-same test, which does not come
    through this fixture, and the child process of the hash-seed test."""
    import lexlearn.words

    cache: dict = {}

    def build(cfg):
        if cfg.words not in cache:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(lexlearn.words, "_pool", lambda _tokenizer: pool)
                cache[cfg.words] = build_words(cfg, tokenizer)
        return cache[cfg.words]

    return build


@pytest.mark.data
def test_the_real_frequency_file_has_one_key_per_row() -> None:
    """Oracle: the published size of the list, 74,286 word forms, and its first row as
    printed in the file (`the`, 29449.18 per million). No two rows share a lower-cased
    word, so no key is lost."""
    frequencies = read_frequencies(_file_of("subtlex_us"))
    assert len(frequencies) == 74_286
    assert frequencies["the"] == 29449.18
    assert all(key == key.lower() for key in frequencies)
    assert min(frequencies.values()) > 0


@pytest.mark.data
def test_the_real_core_source_has_one_row_per_word() -> None:
    """Oracle: the published size of the d-ELP word list, 9,961 words. The one word that is
    not plain letters is planted by the file itself."""
    candidates = read_core_candidates(_file_of("delp_word_level"))
    assert len(candidates) == len(set(candidates)) == 9_961
    assert "short-lived" in candidates
    assert candidates[0] == "a"


@pytest.mark.data
def test_the_registered_readers_give_the_counts_of_the_files(sources) -> None:
    """Oracles: the published size of each file, and a row of each as printed in it.

    The children's-book file is described as 400 books; `minutes` is its form in the most
    of them among the words that reach the list. The lexicon has 40,481 entries, and its
    parse of `cautiously` is the documented example. Every d-ELP word has a parse.
    """
    forms = read_book_words(sources["cyplex_7to9"])
    by_word = {form.word: form for form in forms}
    assert len(forms) == len(by_word) == 52_850
    # The file's 11,162,653 tokens, less the 2 of the row that lists the empty string again.
    assert sum(form.count for form in forms) == 11_162_651
    assert max(form.books for form in forms) == 400
    assert by_word["minutes"] == BookWord("minutes", "minute", 2529, 329, "NNS")
    assert by_word["stepping"].tag == "VBG"  # written `JJ.VBG` with counts `19.319`

    lexicon = read_roots(sources["elp"], "word")
    assert len(lexicon) == 38_143
    assert lexicon["cautiously"] == ("cautious",) and lexicon["backpack"] == ("back", "pack")
    assert lexicon["went"] == ("went",)  # the parse does not undo an irregular form
    delp = read_roots(sources["delp_word_level"], "word_lowercase")
    assert len(delp) == 9_961 and delp["abilities"] == ("able",)

    lowercase = read_lowercase_words(sources["subtlex_us"])
    assert len(lowercase) == 61_715
    assert "minutes" in lowercase and not {"harry", "congratulations"} & lowercase


@pytest.mark.data
def test_the_registered_spelling_list_finds_planted_british_spellings(sources) -> None:
    """Planted by hand: 20 British spellings and their 20 American twins. Every one of the
    first must be returned and none of the second. A detector that returned everything, or
    nothing, fails one half. The size is a pin of the registered file."""
    british = read_british_spellings(sources["varcon"])
    assert [word for word in BRITISH if word not in british] == []
    assert [word for word in AMERICAN if word in british] == []
    assert len(british) == 15_972
    assert "axe" not in british  # an equal American variant


@pytest.mark.data
@pytest.mark.bridge
def test_build_words_gives_disjoint_roles_of_the_asked_sizes_twice_the_same(
    smoke_config, tokenizer, built, pool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Invariants of the contract, on the smoke configuration with the background list on.

    Role sizes are the configuration's, and the list is as long as the registered files
    make it. No word has two roles. Rows are the core by word, the list by rank, the
    holdout by word.

    Two builds give equal tables and equal reports. The repeat in this process is the smoke
    table without its list: the first build is handed the module's pool, the second scores
    the pool itself. The table with its list is built again in another process, by the
    hash-seed test below, and the list is built twice in one process on the planted
    registry.

    What the second build scores is kept and compared with the module's pool: one call of
    the real `_pool`, another object, and equal on every word BRIDGE can take. The two
    tables show 64 of those words. A build that left something behind for the next scoring
    shows on all of them.
    """
    import pandas as pd

    import lexlearn.words

    cfg = _with_the_list(smoke_config)
    frame, report = built(cfg)
    plain, plain_report = built(smoke_config)
    scored: list[tuple] = []
    score = lexlearn.words._pool

    def keep(tokenizer):
        scored.append(score(tokenizer))
        return scored[-1]

    monkeypatch.setattr(lexlearn.words, "_pool", keep)
    again, report_again = build_words(smoke_config, tokenizer)

    schemas.validate(frame, "words")
    pd.testing.assert_frame_equal(plain, again)
    assert plain_report == report_again
    assert len(scored) == 1 and scored[0] is not pool
    assert scored[0] == pool
    assert frame["word"].is_unique
    sizes = {"core": cfg.words.core_size, "background": 4174, "holdout": cfg.words.holdout_size}
    assert sizes == {"core": 48, "background": 4174, "holdout": 16}
    assert frame["role"].value_counts().to_dict() == sizes
    assert report["roles"] == sizes
    assert list(frame["role"]) == [role for role in ROLES for _ in range(sizes[role])]
    for role in ("core", "holdout"):
        spelled = list(frame.loc[frame["role"] == role, "word"])
        assert spelled == sorted(spelled)
    assert list(frame.loc[frame["role"] == "background", "background_rank"]) == list(range(1, 4175))


@pytest.mark.data
@pytest.mark.bridge
def test_every_column_of_the_words_table_can_be_recomputed(
    smoke_config, tokenizer, built, sources, pool
) -> None:
    """Reference oracle: each column recomputed in the test from its source.

    Length from the spelling, phoneme count from `bridge.pronunciation`, frequency from the
    SUBTLEX-US file, the two neighbourhood columns from the pool, and a background word's
    books from the children's-book file, read here with the csv module alone. Core and
    holdout words are d-ELP words; background words are not. `log_freq` is compared within
    1e-12: the same float64 logarithm on both sides.
    """
    import pandas as pd

    from lexlearn import bridge

    frequencies = read_frequencies(sources["subtlex_us"])
    delp = set(read_core_candidates(sources["delp_word_level"]))
    with open(sources["cyplex_7to9"], newline="", encoding="utf-8-sig") as handle:
        books = {row["Word"]: int(row["CD_book_count_raw"]) for row in csv.DictReader(handle)}
    frame, _ = built(_with_the_list(smoke_config))
    pool_words, _, n_neighbours, sum_dist = pool
    row = {word: i for i, word in enumerate(pool_words)}

    for record in frame.itertuples():
        word, i = record.word, row[record.word]
        if record.role == "background":
            assert record.books == books[word]
        else:
            assert record.books is pd.NA and record.background_rank is pd.NA
        assert record.length == len(word)
        assert record.n_phonemes == len(bridge.pronunciation(tokenizer, word))
        assert abs(record.log_freq - math.log10(frequencies[word] + 1.0)) < 1e-12
        assert record.n_neighbours == n_neighbours[i]
        if n_neighbours[i] == 0:
            assert math.isnan(record.opc)
        else:
            assert record.opc == sum_dist[i] / n_neighbours[i]
        assert (word in delp) == (record.role != "background")
    # The smoke sample must hold both kinds of word, or the two branches above are untested.
    assert (frame["n_neighbours"] == 0).any() and (frame["n_neighbours"] > 0).any()


@pytest.mark.data
@pytest.mark.bridge
def test_no_word_with_several_pronunciations_is_trained_or_scored(
    base_config, tokenizer, built
) -> None:
    """Oracle: BRIDGE's dictionary, read directly, on the real word files.

    BRIDGE trains the first listed pronunciation only, so a word that lists several is left
    out of every role. Planted by the language itself: `the`, `read` and `was` are d-ELP
    words with a frequency and several pronunciations, and must be absent. The count of
    d-ELP words lost this way, 1,771, is pinned from the registered files at BRIDGE
    `32b66a45`: a change means the word file or the dictionary changed. The background list
    is built here too, since it has its own screen: `whiskers` and `peculiar` are each in
    over a hundred of the children's books, list two pronunciations, and must be absent.
    """
    frame, report = built(base_config)
    entries = tokenizer.phoneme_tokenizer.pronunciation_dict
    several = [word for word in frame["word"] if len(entries[word]["en"]) != 1]
    assert several == [], f"{len(several)} words list several pronunciations: {several[:5]}"
    planted = ("the", "read", "was", "whiskers", "peculiar")
    assert not set(planted) & set(frame["word"])
    assert all(len(entries[word]["en"]) > 1 for word in planted)
    assert report["dropped"]["several_pronunciations"] == 1771
    assert report["background"]["dropped"]["several_pronunciations"] == 4440
    assert report["roles"] == {"core": 6309, "background": 4174, "holdout": 500}
    # No `core_size` under `configs/base.yaml`: the core is every candidate the holdout left.
    assert base_config.words.core_size is None
    assert report["n_candidates"] - 500 == 6309


@pytest.mark.data
@pytest.mark.bridge
def test_the_registered_background_list_is_clean_and_ranked(base_config, built, sources) -> None:
    """The four things the list is for, each checked against a file read in this test.

    Pins, from the registered files at BRIDGE `32b66a45`: the forms lost at each screen,
    the length of the list, the words at ranks 1, 600, 1,200 and 1,800 with their books,
    and the core's 4,189 word families. A change means a file, the dictionary or a screen
    changed.

    Invariants, with oracles that share no code with the builder:

    * no word is a d-ELP word, and no root of a listed word is a d-ELP word or a root of
      one. Roots are parsed here with a regular expression of the tests' own;
    * no two listed words share their roots, so each is a family of its own;
    * the books a word is in never rise along the list;
    * every word is written in lower case in the frequency file.

    Planted by the language: `sold` and `knelt`, irregular forms of d-ELP words that the
    parse leaves whole, must be absent. Their presence in the book file is asserted, or
    their absence from the list would mean nothing."""
    frame, report = built(base_config)
    background = frame[frame["role"] == "background"]
    listed = list(background["word"])

    assert report["background"] == {
        "source": "cyplex_7to9",
        "n_word_forms": 52_850,
        "dropped": {
            "not_in_pool": 14_759,
            "several_pronunciations": 4_440,
            "core_source_word": 8_063,
            "form_of_core_source_word": 5_220,
            "not_lowercase_in_frequency_source": 6_377,
            "name_or_interjection": 89,
            "not_in_morphology_source": 3_992,
            "root_of_core_source_word": 4_027,
            "family_already_listed": 1_709,
        },
        "n_listed": 4_174,
    }
    assert tuple(report["background"]["dropped"]) == BACKGROUND_SCREENS
    assert report["core_families"] == 4_189
    assert sum(report["background"]["dropped"].values()) + 4_174 == 52_850
    assert listed[:8] == [
        "minutes", "trousers", "cupboard", "nudged", "shuffled", "tummy", "clambered", "snoring",
    ]  # fmt: skip
    at = {
        rank: (listed[rank - 1], int(background["books"].iloc[rank - 1]))
        for rank in (1, 600, 1200, 1800)
    }
    assert at == {
        1: ("minutes", 329),
        600: ("cauliflower", 22),
        1200: ("hypothesis", 11),
        1800: ("paltry", 7),
    }

    delp, lexicon, delp_roots = _own_parses(sources)
    families = [_own_roots(lexicon[word], word) for word in listed]

    assert len(delp) == 9_961 and not set(listed) & set(delp)
    assert [
        word for word, family in zip(listed, families, strict=True) if set(family) & delp_roots
    ] == []
    assert len(set(families)) == len(listed) == len(set(listed))
    books = list(background["books"])
    assert all(earlier >= later for earlier, later in zip(books, books[1:], strict=False))
    assert set(listed) <= read_lowercase_words(sources["subtlex_us"])

    in_books = {form.word for form in read_book_words(sources["cyplex_7to9"])}
    for word in ("sold", "knelt"):
        assert word in in_books and word not in delp and word not in listed, word
    core = set(frame.loc[frame["role"] == "core", "word"])
    assert len({_own_roots(delp[word], word) for word in core}) == 4_189 and len(core) == 6_309


@pytest.mark.data
@pytest.mark.bridge
def test_a_spelling_britain_prefers_is_listed_unless_another_screen_stops_it(
    base_config, tokenizer, built, sources, pool
) -> None:
    """Reference oracle: the first seven screens written out again in this test, from files
    read here, for the forms Britain spells its own way. Counts are exact.

    No screen asks how a word is spelled. 28 forms of the book file are spellings Britain
    prefers and pass the first seven screens. They meet the last two like any other form:
    13 are listed, each a family of its own, 13 have a root that is a d-ELP word or a root
    of one, and 2 are of a family another form stands for. Those 28 are why the list holds
    4,174 words and loses 4,027 and 1,709 forms at the last two screens, where a list
    without them would hold 4,161 and lose 4,014 and 1,707.

    Planted by the language, a word for each fate. Each is a form of the book file, which
    is asserted, or its place would mean nothing.

    * Listed, each with its rank and its books: `amongst`, `defence`, `cosy`, `mould`,
      `draught` and `sulphur`.
    * `travellers` is not listed: its root `travel` is a d-ELP word.
    * `draughts` is not listed: `draught` stands for the family, met 45 times against 13.
    * `centre` is not listed: BRIDGE takes it, and the American word list does not hold it.
    * `colour` is not listed: BRIDGE's dictionary does not hold it."""
    frame, _ = built(base_config)
    background = frame[frame["role"] == "background"]
    listed = list(background["word"])
    delp, lexicon, delp_roots = _own_parses(sources)
    forms = {form.word: form for form in read_book_words(sources["cyplex_7to9"])}
    entries = tokenizer.phoneme_tokenizer.pronunciation_dict
    british = read_british_spellings(sources["varcon"])
    lowercase = read_lowercase_words(sources["subtlex_us"])
    can_take = set(pool[0])

    lemmas = delp_roots | {form.lemma for form in forms.values() if form.word in delp}
    lemmas.discard("")
    not_a_word = {"NNP", "NNPS", "UH", "FW", "SYM", "LS"}
    reach = sorted(
        word
        for word, form in forms.items()
        if word in british
        and word in can_take
        and len(entries[word]["en"]) == 1
        and word not in delp
        and form.lemma not in lemmas
        and word in lowercase
        and form.tag not in not_a_word
        and word in lexicon
    )
    family = {word: _own_roots(lexicon[word], word) for word in (*reach, *listed)}
    stands_for = {family[word]: word for word in listed}
    on_list = [word for word in reach if word in stands_for.values()]
    by_root = [word for word in reach if word not in on_list and set(family[word]) & delp_roots]
    by_family = [word for word in reach if word not in on_list and word not in by_root]
    assert len(reach) == 28
    assert (len(on_list), len(by_root), len(by_family)) == (13, 13, 2)
    assert on_list == list(BRITISH_PREFERRED["background"])
    assert on_list == sorted(word for word in listed if word in british)
    assert {word: stands_for[family[word]] for word in by_family} == {
        "draughts": "draught",
        "revellers": "revel",
    }
    assert "travellers" in by_root and family["travellers"] == ("travel",) and "travel" in delp
    assert (forms["draught"].count, forms["draughts"].count) == (45, 13)

    kept = {
        "amongst": (35, 80),
        "defence": (45, 74),
        "cosy": (47, 74),
        "mould": (194, 42),
        "draught": (390, 29),
        "sulphur": (854, 16),
    }
    for word, (rank, in_how_many) in kept.items():
        assert word in on_list and listed[rank - 1] == word, word
        assert forms[word].books == int(background["books"].iloc[rank - 1]) == in_how_many, word

    for word in ("centre", "colour"):
        assert word in british and word in forms and word not in listed, word
    assert "centre" in can_take and len(entries["centre"]["en"]) == 1
    assert "centre" not in lexicon
    assert "colour" not in entries and "colour" not in can_take


@pytest.mark.data
@pytest.mark.bridge
def test_the_spellings_britain_prefers_are_counted_role_by_role(
    base_config, built, sources
) -> None:
    """Oracle: the words themselves, written out in `BRITISH_PREFERRED` and looked up here
    in the registered spelling list, whose reader is checked against planted twins above.

    No word is dropped for its spelling, in any role. The report counts the spellings
    Britain prefers: 8 in the core, 13 on the background list and 1 in the holdout. Each
    count must be the named words and no others. A count taken over the wrong role, or over
    every word, gives other numbers: the three roles hold 8, 13 and 1 and no two agree."""
    frame, report = built(base_config)
    british = read_british_spellings(sources["varcon"])

    assert report["british_preferred"] == {"core": 8, "background": 13, "holdout": 1}
    assert tuple(report["british_preferred"]) == ROLES
    for role in ROLES:
        found = sorted(word for word in _words_of(frame, role) if word in british)
        assert found == list(BRITISH_PREFERRED[role]), role
        assert len(found) == report["british_preferred"][role]
    assert not {"gray", "theater", "mustache", "traveled", "worshiped"} & british


@pytest.mark.data
@pytest.mark.bridge
def test_the_registered_copies_are_copies_of_the_frequency_file_row_by_row(
    base_config, built, sources
) -> None:
    """Reference oracle: `copies` of the word's frequency per million, read here from the
    SUBTLEX-US file with `read_frequencies`, for every row of the table. The frequency is
    taken from the file and not back from `log_freq`. Counts are compared exactly.

    Pins, from the registered files under `configs/base.yaml`: the entries per role and
    the core's words by number of copies. The pins check each other: the histogram's words
    sum to the core's 6,309 and its copies to the core's 22,009 entries. So one pass over
    the core is 22,009 examples, 3.5 for a word on average.

    By hand at the two ends: `argot`, the rarest core word at 0.02 per million, has 1 copy,
    and `i`, at 39,971.16, has 15. No core word has 14."""
    frame, report = built(base_config)
    frequencies = read_frequencies(sources["subtlex_us"])

    assert list(frame["copies"]) == [copies(frequencies[word]) for word in frame["word"]]
    assert report["entries"] == {"core": 22_009, "background": 6_259, "holdout": 1_659}
    for role in ROLES:
        assert report["entries"][role] == int(frame.loc[frame["role"] == role, "copies"].sum())

    core = frame[frame["role"] == "core"].set_index("word")
    histogram = {int(k): int(n) for k, n in core["copies"].value_counts().sort_index().items()}
    assert histogram == {
        1: 695, 2: 1747, 3: 1342, 4: 981, 5: 623, 6: 388, 7: 208, 8: 142, 9: 83, 10: 52,
        11: 19, 12: 22, 13: 5, 15: 2,
    }  # fmt: skip
    assert sum(histogram.values()) == 6_309
    assert sum(k * n for k, n in histogram.items()) == 22_009
    assert core["copies"].median() == 3.0

    rarest = min(core.index, key=lambda word: (frequencies[word], word))
    assert (rarest, frequencies[rarest], int(core.loc[rarest, "copies"])) == ("argot", 0.02, 1)
    assert (frequencies["i"], int(core.loc["i", "copies"])) == (39971.16, 15)


@pytest.mark.data
@pytest.mark.bridge
def test_what_a_learner_trains_on_is_thinner_than_the_pool_and_grows_with_the_list(
    base_config, tokenizer, built
) -> None:
    """Pins from the registered files at BRIDGE `32b66a45`, with their invariants. These are
    the figures the docstrings of `build_words` and `trained_neighbours` quote.

    The pool rings. The published ring, one edit out, leaves 1,351 of the 6,309 core words
    resting on a single neighbour. Taking the second ring with it, 6,185 have at least two.
    The first ring of the words table must be the one the rings function gives.

    The trained rings. Over the core alone the median core word has one trained neighbour at
    one edit, and 2,516 have none. The pool's `opc` and the trained one agree at a rank
    correlation of 0.601 over the 3,793 words that have both. The list adds neighbours and
    never takes one away: with 600, 1,200 and 1,800 background words, 601, 949 and 1,245
    core words have gained a one-edit neighbour, 71, 117 and 162 of them their first.

    The gains are those of this list, where a spelling Britain prefers is listed like any
    other word: `amongst`, `defence`, `cosy`, `mould` and `draught` sit in its first 600
    and `sulphur` and `chaperone` in its first 1,200, so each prefix holds other words than
    a list without them would. The figures over the core alone do not depend on the list."""
    from scipy.stats import spearmanr

    from lexlearn.train import training_list

    frame, _ = built(base_config)
    core = frame[frame["role"] == "core"].set_index("word")
    assert len(core) == 6_309 and core["family"].nunique() == 4_189
    assert int((core["n_neighbours"] == 1).sum()) == 1_351
    assert int((core["n_neighbours"] >= 2).sum()) == 4_958
    assert int(((core["n_neighbours"] + core["n_neighbours_2"]) >= 2).sum()) == 6_185
    assert (core["n_neighbours_2"] == 0).sum() == core["opc_2"].isna().sum() == 153
    assert (core["n_neighbours_3"] == 0).sum() == core["opc_3"].isna().sum() == 24
    medians = [core[c].median() for c in ("n_neighbours", "n_neighbours_2", "n_neighbours_3")]
    assert medians == [5.0, 58.0, 643.0]

    sizes = (0, 600, 1200, 1800)
    table = trained_neighbours(frame, tokenizer, {n: training_list(frame, n) for n in sizes})
    schemas.validate(table, "neighbours")
    assert len(table) == 4 * (6_309 + 500)
    at = {n: table[table["background_words"] == n].set_index("word").loc[core.index] for n in sizes}
    alone = at[0]
    assert alone["n_trained_1"].median() == 1.0
    assert int((alone["n_trained_1"] == 0).sum()) == 2_516
    assert (alone["n_trained_1"] <= core["n_neighbours"]).all(), "trained on more than the pool has"
    both = alone["opc_trained_1"].notna()
    rho = spearmanr(core.loc[both, "opc"], alone.loc[both, "opc_trained_1"]).statistic
    assert int(both.sum()) == 3_793 and abs(rho - 0.6013) < 5e-4

    gained = {n: int((at[n]["n_trained_1"] > alone["n_trained_1"]).sum()) for n in sizes[1:]}
    first = {
        n: int(((alone["n_trained_1"] == 0) & (at[n]["n_trained_1"] > 0)).sum()) for n in sizes[1:]
    }
    assert gained == {600: 601, 1200: 949, 1800: 1_245}
    assert first == {600: 71, 1200: 117, 1800: 162}
    for smaller, larger in zip(sizes, sizes[1:], strict=False):
        for k in (1, 2, 3):
            column = f"n_trained_{k}"
            assert (at[larger][column] >= at[smaller][column]).all(), (larger, k)


@pytest.mark.data
@pytest.mark.bridge
def test_require_opc_keeps_out_exactly_the_words_with_no_neighbour(smoke_config, built) -> None:
    """Invariant: the report accounts for every source word, with and without the rule.

    Source words less every drop is the candidate count. Turning `require_opc` on removes
    exactly the `no_opc` words, and then every core and holdout word has a value.
    """
    loose_frame, loose = built(smoke_config)
    strict_frame, strict = built(_with_words(smoke_config, require_opc=True))
    assert not smoke_config.words.require_opc

    for report in (loose, strict):
        assert tuple(report["dropped"]) == DROP_REASONS
        assert report["n_source_words"] - sum(report["dropped"].values()) == report["n_candidates"]
        assert report["n_source_words"] == 9_961
        assert report["dropped"]["not_alphabetic"] == 1  # `short-lived`
    assert loose["dropped"]["no_opc"] == 0
    assert strict["dropped"]["no_opc"] == loose["n_candidates"] - strict["n_candidates"] > 0

    assert strict_frame["opc"].notna().all()
    assert (strict_frame["n_neighbours"] > 0).all()
    assert strict["core_opc_share"] == 1.0
    core = loose_frame[loose_frame["role"] == "core"]
    assert loose["core_opc_share"] == core["opc"].notna().mean()


@pytest.mark.data
@pytest.mark.bridge
def test_a_larger_core_keeps_every_word_of_the_smaller_one(
    smoke_config, tokenizer, built, pool
) -> None:
    """Invariant: the core is a prefix of one shuffle, so growing it moves no word out and
    leaves the holdout alone. With no `core_size` the core is every candidate the holdout
    left, which is the setting of `configs/base.yaml`. The report's correlations are those
    of the returned core.

    The build with no `core_size` gives a role to all 8,146 candidates of these files, more
    of them than any other table of this module. Only its roles and its candidate count are
    read here, so it is handed the module's pool and its rings are left at zero: counting
    the rings of 8,146 rows is most of what that build costs. The planted registry shows the
    same nesting with its rings."""
    import numpy as np

    import lexlearn.words

    def no_rings(queries, *_others):
        empty = np.zeros((len(queries), MAX_EDITS), dtype=np.int64)
        return empty, empty

    small, _ = built(smoke_config)
    large, report = built(_with_words(smoke_config, core_size=96))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lexlearn.words, "_pool", lambda _tokenizer: pool)
        patch.setattr(lexlearn.words, "neighbour_shells", no_rings)
        whole, whole_report = build_words(_with_words(smoke_config, core_size=None), tokenizer)
    assert smoke_config.words.background_source is None

    assert len(_words_of(large, "core")) == 96
    assert _words_of(small, "core") < _words_of(large, "core") < _words_of(whole, "core")
    assert _words_of(small, "holdout") == _words_of(large, "holdout") == _words_of(whole, "holdout")
    assert whole_report["roles"] == {
        "core": whole_report["n_candidates"] - 16,
        "background": 0,
        "holdout": 16,
    }
    assert whole_report["n_candidates"] == 8146

    expected = feature_correlations(large)
    for a in FEATURES:
        for b in FEATURES:
            value = report["feature_correlations"][a][b]
            assert value is not None and value == float(expected.loc[a, b])


@pytest.mark.data
@pytest.mark.bridge
def test_another_process_with_another_hash_seed_builds_the_same_table(
    smoke_config, built, python_executable
) -> None:
    """Differential oracle: a fresh interpreter under a fixed `PYTHONHASHSEED`.

    Python salts string hashes per process, so a word list that passed through the order of
    a set would differ from one process to the next while two builds in one process agree.
    The child's hash seed is fixed and differs from this process's. The digest covers every
    value of the table, the background list and its ranks included: the list is built
    through sets and dictionaries of words, which is where a hash order would get in.

    The child prints a second digest, of its report. No test builds this table twice in
    this process, so the two processes are where that report is compared.
    """
    frame, report = built(_with_the_list(smoke_config))
    script = (
        "import hashlib, json, sys\n"
        "from lexlearn import bridge, words\n"
        "from lexlearn.config import load_config\n"
        "bridge.configure_bridge_device('cpu')\n"
        "cfg = load_config(*sys.argv[1:], overrides=['words.background_source=cyplex_7to9'])\n"
        "frame, report = words.build_words(cfg, bridge.make_tokenizer())\n"
        "print(hashlib.sha256(frame.to_csv(index=False).encode('utf-8')).hexdigest())\n"
        "print(hashlib.sha256(json.dumps(report, sort_keys=True).encode('utf-8')).hexdigest())\n"
    )
    configs = [str(REPO_ROOT / "configs" / name) for name in ("base.yaml", "smoke.yaml")]
    hash_seed = "2" if os.environ.get("PYTHONHASHSEED") == "1" else "1"
    done = subprocess.run(
        [python_executable, "-c", script, *configs],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": hash_seed},
    )
    assert done.returncode == 0, done.stderr[-2000:]
    table, numbers = done.stdout.strip().splitlines()[-2:]
    assert table == _digest(frame)
    assert numbers == _report_digest(report)
