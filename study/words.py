"""The `words` step: the three word lists, chosen again from the sources they were chosen from.

It needs BRIDGE, for its pronunciation dictionary, and the files described in
`data/outside/README.md`. Neither is part of this repository.
Every other step reads the finished list, `data/word_list.csv`. The functions that find a word's
neighbors are used by other steps too.
"""

from __future__ import annotations

import csv
import functools
import json
import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

from study import StudyError, files
from study.settings import Settings

OUTSIDE = {
    "d_elp": "full_item_level_database.csv",
    "frequency": "SUBTLEXus74286wordstextversion.txt",
    "childrens_books": "main_cyplex79.csv",
    "word_parts": "ELP.csv",
    "spelling": "varcon.txt",
}

LONGEST_NEIGHBOR = 3
_LONGEST_SPELLING, _LONGEST_PRONUNCIATION = 27, 28

# Penn Treebank tags of names, interjections, foreign words, symbols, and list markers.
_NOT_A_WORD = {"NNP", "NNPS", "UH", "FW", "SYM", "LS"}
_ROOT = re.compile(r"\{([^}]*)\}")

Pronunciation = tuple[str, ...]


def outside_file(settings: Settings, name: str) -> Path:
    path = settings.folders.outside / name
    if not path.is_file():
        raise StudyError(f"this step needs {path}. data/outside/README.md says where to get it")
    return path


@functools.cache
def load_dictionary() -> dict[str, list[list[str]]]:
    """BRIDGE's English dictionary: each word, in lower case, with its pronunciations."""
    from bridge import PhonemeTokenizer

    entries = PhonemeTokenizer().pronunciation_dict
    return {word: entry["en"] for word, entry in entries.items() if "en" in entry}


@functools.cache
def _known_phonemes() -> frozenset[str]:
    from bridge import load_phoneme_table

    return frozenset(load_phoneme_table().row_index)


def pronunciations(words: Iterable[str]) -> dict[str, Pronunciation]:
    """Each word's phonemes in BRIDGE's dictionary, without the marks of stress."""
    dictionary = load_dictionary()
    return {word: tuple(p.rstrip("012") for p in dictionary[word][0]) for word in words}


def neighbors(
    words: Sequence[str], among: Sequence[str], spoken: dict[str, Pronunciation]
) -> tuple[np.ndarray, np.ndarray]:
    """How many of `among` lie 1, 2, and 3 letters from each word, and how far their sounds do.

    Distances are Levenshtein distances. Both results are `(words, 3)`: the number of words at
    that distance in letters, and the sum of their distances in phonemes.
    """
    symbols = sorted({phoneme for word in {*words, *among} for phoneme in spoken[word]})
    # One character a phoneme, from the part of Unicode kept free for private use.
    character = {phoneme: chr(0xE000 + i) for i, phoneme in enumerate(symbols)}
    sounds = {word: "".join(character[p] for p in spoken[word]) for word in {*words, *among}}
    number = np.zeros((len(words), LONGEST_NEIGHBOR), dtype=np.int64)
    total = np.zeros_like(number)
    block = max(1, 24_000_000 // len(among))
    for start in range(0, len(words), block):
        rows = slice(start, start + block)
        letters = process.cdist(
            words[rows],
            among,
            scorer=Levenshtein.distance,
            score_cutoff=LONGEST_NEIGHBOR,
            dtype=np.uint8,
        )
        near = np.flatnonzero(((letters >= 1) & (letters <= LONGEST_NEIGHBOR)).any(axis=0))
        if not near.size:
            continue
        apart = process.cdist(
            [sounds[word] for word in words[rows]],
            [sounds[among[i]] for i in near],
            scorer=Levenshtein.distance,
            dtype=np.uint8,
        ).astype(np.int64)
        for distance in range(1, LONGEST_NEIGHBOR + 1):
            at = letters[:, near] == distance
            number[rows, distance - 1] = at.sum(axis=1)
            total[rows, distance - 1] = (apart * at).sum(axis=1)
    return number, total


def why_unusable(word: str) -> str | None:
    """Why the learners could not be trained on a word, or None if they could."""
    if not (word.isascii() and word.isalpha() and word == word.lower()):
        return "not_alphabetic"
    entry = load_dictionary().get(word)
    if entry is None:
        return "no_pronunciation"
    if any(phoneme not in _known_phonemes() for phoneme in entry[0]):
        return "unknown_phoneme"
    if len(word) > _LONGEST_SPELLING or len(entry[0]) > _LONGEST_PRONUNCIATION:
        return "too_long"
    return None


def usable_dictionary() -> list[str]:
    return [word for word in sorted(load_dictionary()) if why_unusable(word) is None]


def _rows(path: Path, columns: Sequence[str], **options) -> Iterable[dict[str, str]]:
    with open(path, newline="", encoding=options.pop("encoding", "utf-8")) as handle:
        reader = csv.DictReader(handle, **options)
        missing = [c for c in columns if c not in (reader.fieldnames or ())]
        if missing:
            raise StudyError(f"{path} has no column {missing}: it is not the file that was used")
        yield from reader


def read_frequencies(path: Path) -> dict[str, tuple[str, float]]:
    """For each word in lower case, how its commonest form is written and its frequency."""
    best: dict[str, tuple[int, str, float]] = {}
    columns = ("Word", "FREQcount", "SUBTLWF")
    for row in _rows(path, columns, delimiter="\t", quoting=csv.QUOTE_NONE):
        key, count = row["Word"].lower(), int(row["FREQcount"])
        if key not in best or count > best[key][0]:
            best[key] = (count, row["Word"], float(row["SUBTLWF"]))
    return {word: (written, frequency) for word, (_, written, frequency) in best.items()}


@dataclass(frozen=True)
class BookWord:
    word: str
    lemma: str
    count: int
    books: int
    tag: str


def _commonest_tag(tags: str, times: str) -> str:
    names, counts = tags.split("."), times.split(".")
    if len(names) != len(counts) or not all(n.isdigit() for n in counts):
        return ""
    return names[max(range(len(names)), key=lambda i: int(counts[i]))]


def read_book_words(path: Path) -> list[BookWord]:
    best: dict[str, BookWord] = {}
    columns = ("Word", "Lemma", "Count", "CD_book_count_raw", "AllPoS", "AllPoSFreq")
    for row in _rows(path, columns, encoding="utf-8-sig"):
        entry = BookWord(
            word=row["Word"],
            lemma=row["Lemma"].lower(),
            count=int(row["Count"]),
            books=int(row["CD_book_count_raw"]),
            tag=_commonest_tag(row["AllPoS"], row["AllPoSFreq"]),
        )
        if entry.word not in best or entry.count > best[entry.word].count:
            best[entry.word] = entry
    return list(best.values())


def read_roots(path: Path, word_column: str) -> dict[str, tuple[str, ...]]:
    """The roots of each word. Words that share all their roots are one morphological family."""
    parsed: dict[str, tuple[str, ...]] = {}
    for row in _rows(path, (word_column, "MorphSp")):
        word = row[word_column]
        if word == word.lower() and word not in parsed:
            found = tuple(r.replace("--", "").lower() for r in _ROOT.findall(row["MorphSp"]))
            parsed[word] = found or (word,)
    return parsed


def read_british_spellings(path: Path) -> set[str]:
    """Spellings preferred in Britain where the American spelling is another."""
    british: set[str] = set()
    for raw in path.read_text(encoding="latin-1").splitlines():
        line = raw.split("|", 1)[0].strip()
        if not line or line.startswith("#"):
            continue
        entries = []
        for part in line.split(" / "):
            tags, separator, spelling = part.partition(":")
            if separator:
                entries.append((set(tags.split()), spelling.strip()))
        american = {spelling for tags, spelling in entries if tags & {"A", "A."}}
        british |= {
            spelling
            for tags, spelling in entries
            if tags & {"B", "Z"} and not tags & {"A", "A."} and american - {spelling}
        }
    return british


def appearances(per_million: float) -> int:
    """How often a word appears in one pass through a training list."""
    return round(math.log2(per_million + 2.0))


def _background(
    settings: Settings,
    usable: set[str],
    d_elp: Sequence[str],
    family_of: dict[str, tuple[str, ...]],
    frequencies: dict[str, tuple[str, float]],
    word_parts: dict[str, tuple[str, ...]],
) -> tuple[list[str], dict]:
    """One word from each family of the children's books that has no relative in the d-ELP."""
    forms = read_book_words(outside_file(settings, OUTSIDE["childrens_books"]))
    dictionary, source = load_dictionary(), set(d_elp)
    taken_roots = source | {root for word in d_elp for root in family_of.get(word, (word,))}
    taken_lemmas = taken_roots | {form.lemma for form in forms if form.word in source}
    taken_lemmas.discard("")
    not_kept: dict[str, int] = {}
    families: dict[tuple[str, ...], list[BookWord]] = {}
    for form in forms:
        word = form.word
        if word not in usable:
            reason = "not_in_pool"
        elif len(dictionary[word]) != 1:
            reason = "several_pronunciations"
        elif word in source:
            reason = "core_source_word"
        elif form.lemma in taken_lemmas:
            reason = "form_of_core_source_word"
        elif frequencies.get(word, ("", 0.0))[0] != word:
            reason = "not_lowercase_in_frequency_source"
        elif form.tag in _NOT_A_WORD:
            reason = "name_or_interjection"
        elif word not in word_parts:
            reason = "not_in_morphology_source"
        elif any(root in taken_roots for root in word_parts[word]):
            reason = "root_of_core_source_word"
        else:
            families.setdefault(word_parts[word], []).append(form)
            continue
        not_kept[reason] = not_kept.get(reason, 0) + 1
    ranked = []
    for members in families.values():
        chosen = min(members, key=lambda form: (-form.count, -form.books, form.word))
        ranked.append((-chosen.books, -sum(form.count for form in members), chosen.word))
    not_kept["family_already_listed"] = sum(len(members) - 1 for members in families.values())
    chosen = [word for *_, word in sorted(ranked)]
    report = {"word_forms": len(forms), "not_kept": not_kept, "kept": len(chosen)}
    return chosen, report


def build(settings: Settings) -> tuple[pd.DataFrame, dict]:
    frequencies = read_frequencies(outside_file(settings, OUTSIDE["frequency"]))
    source = outside_file(settings, OUTSIDE["d_elp"])
    d_elp = list(dict.fromkeys(row["word_lowercase"] for row in _rows(source, ["word_lowercase"])))
    family_of = read_roots(source, "word_lowercase")
    word_parts = read_roots(outside_file(settings, OUTSIDE["word_parts"]), "word")
    dictionary = load_dictionary()
    pool = usable_dictionary()
    spoken = pronunciations(pool)

    reasons = (
        "not_alphabetic",
        "no_pronunciation",
        "unknown_phoneme",
        "too_long",
        "several_pronunciations",
        "no_frequency",
        "no_opc",
    )
    not_kept = dict.fromkeys(reasons, 0)
    candidates = []
    for word in d_elp:
        reason = why_unusable(word)
        if reason is None and len(dictionary[word]) != 1:
            reason = "several_pronunciations"
        if reason is None and word not in frequencies:
            reason = "no_frequency"
        if reason is None:
            candidates.append(word)
        else:
            not_kept[reason] += 1
    number, _ = neighbors(candidates, pool, spoken)
    not_kept["no_opc"] = int((number[:, 0] == 0).sum())
    kept = sorted(word for word, n in zip(candidates, number[:, 0], strict=True) if n)

    choice = settings.word_selection
    order = np.random.default_rng(choice.seed).permutation(len(kept))
    shuffled = [kept[i] for i in order]
    withheld, core = sorted(shuffled[: choice.withheld]), sorted(shuffled[choice.withheld :])
    background, report = _background(settings, set(pool), d_elp, family_of, frequencies, word_parts)
    family_of = family_of | {word: word_parts[word] for word in background}

    roles = {"core": core, "background": background, "withheld": withheld}
    listed = [word for words in roles.values() for word in words]
    number, total = neighbors(listed, pool, spoken)
    nearest = np.maximum(number[:, 0], 1)
    per_million = [frequencies[word][1] for word in listed]
    in_role = [role for role, words in roles.items() for _ in words]
    table = pd.DataFrame(
        {
            "word": listed,
            "role": in_role,
            "order_within_role": [i for words in roles.values() for i in range(1, len(words) + 1)],
            "morphological_family": ["+".join(family_of.get(word, (word,))) for word in listed],
            "appearances_in_one_pass": [
                0 if role == "withheld" else appearances(f)
                for role, f in zip(in_role, per_million, strict=True)
            ],
            "opc": np.where(number[:, 0] > 0, total[:, 0] / nearest, np.nan),
            "neighborhood_density": number[:, 0],
            "frequency_log10_per_million_plus_1": [math.log10(f + 1.0) for f in per_million],
            "length_letters": [len(word) for word in listed],
            "phonemes": [" ".join(dictionary[word][0]) for word in listed],
        }
    )
    british = read_british_spellings(outside_file(settings, OUTSIDE["spelling"]))
    counts = {
        "dictionary_words": len(pool),
        "d_elp_words": len(d_elp),
        "not_kept": not_kept,
        "words_kept": len(kept),
        "withheld": len(withheld),
        "core": len(core),
        "background": report,
        "british_spellings": {role: len(british & set(words)) for role, words in roles.items()},
    }
    return table, counts


def run(settings: Settings) -> None:
    table, counts = build(settings)
    folder = settings.folders.results / "word_list"
    files.write_csv(table, folder / "word_list.csv")
    (folder / "word_selection.json").write_text(json.dumps(counts, indent=2, sort_keys=True))
    shipped = files.read_csv(settings.folders.word_list)
    differ = [
        name
        for name in shipped
        if len(shipped) != len(table)
        or not shipped[name].equals(table[name].astype(shipped[name].dtype))
    ]
    same_counts = json.loads(settings.folders.word_selection.read_text()) == counts
    if differ or not same_counts:
        raise StudyError(
            f"the list differs from the one the learners were trained on, in {differ or 'its counts'}. "
            "The outside files are probably not the versions that were used"
        )
    print(f"  the same {len(table):,} words, in every column, as data/word_list.csv")
