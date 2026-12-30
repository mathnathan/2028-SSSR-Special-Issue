"""The 172 word characteristics of Supplement S7, for every core word.

Some are computed here from the spellings and pronunciations of the study's words. The others
come from files that are not part of this repository (`data/outside/README.md`). The order in
which the characteristics are added is kept in the fits of `study/exploratory.py`, and another
order would change the flexible fits slightly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from study import files
from study.settings import Settings
from study.words import (
    OUTSIDE,
    neighbors,
    outside_file,
    pronunciations,
    usable_dictionary,
)

CONSISTENCY_NORMS = "chee_type_consistency.csv"
UNITS = {
    "O": "opening consonants",
    "N": "vowel",
    "C": "closing consonants",
    "ON": "opening consonants and vowel",
    "R": "rime",
}

LENGTH = "Length"
FREQUENCY = "Frequency and exposure"
ORTHOGRAPHIC = "Orthographic similarity and letter patterns"
PHONOLOGICAL = "Phonological similarity and sound patterns"
CONSISTENCY = "Spelling–sound consistency"
MORPHOLOGY = "Morphology"
MEANING = "Meaning and ratings by people"
GROUPS = (LENGTH, FREQUENCY, ORTHOGRAPHIC, PHONOLOGICAL, CONSISTENCY, MORPHOLOGY, MEANING)

_D_ELP_GROUPS = {
    MEANING: (
        "Prevalence_Brys", "Fam_Glasgow", "AoA_Kuper", "AoA_LWV", "Conc_Brys", "Imageability",
        "Nmeanings_Websters", "Valence_Warr", "Valence_NRC", "Arousal_Warr", "Arousal_NRC",
        "Emot_Assoc_Positive", "Emot_Assoc_Joy", "Sem_Diversity", "Sem_N",
    ),
    MORPHOLOGY: ("NMorph", "Siegelman_OSC", "Marelli_OSC"),
    LENGTH: ("NPhon", "NSyll"),
    ORTHOGRAPHIC: (
        "Ortho_N", "OLD20", "OLD20F", "Orth_Spread", "BG_Sum", "BG_Mean",
        "BG_Frequency_By_Position",
    ),
}  # fmt: skip
_D_ELP_CONSISTENCY = (
    "Phonographic_N", "Phonographic_N_Freq", "spell2pron", "Consistency_Token_FF_O",
    "Consistency_Token_FF_R", "Consistency_Token_FB_O", "Consistency_Token_FB_R",
)  # fmt: skip
_D_ELP_FREQUENCY = (
    "Log_Freq_HAL", "Freq_SUBTLEXUS", "sub_unigram_freq", "wiki_unigram_freq", "CD_SUBTLEXUS",
)  # fmt: skip
_D_ELP_LOGGED = {
    "tasa_d", "tasa_f", *(f"tasa_gr{i}" for i in range(1, 14)), "sub_unigram_freq",
    "wiki_unigram_freq", "cyplex_7_9_raw_freq", "cyplex_10_12_raw_freq", "Ortho_N", "Phono_N",
    "Phonographic_N", "BG_Sum", "BG_Mean", "BG_Frequency_By_Position", "Nmeanings_Websters",
    "Sem_N",
}  # fmt: skip
_ELP = {
    "Freq_KF": (FREQUENCY, True),
    "OG_N": (ORTHOGRAPHIC, True),
    "OG_N_H": (ORTHOGRAPHIC, True),
    "Phono_N_H": (PHONOLOGICAL, True),
    "Semantic_Neighborhood_Density": (MEANING, False),
    "Semantic_Neighbors": (MEANING, True),
    "Body_Object_Interaction": (MEANING, False),
    "Emotional_Dominance": (MEANING, False),
    "Assoc_Freq_R1": (MEANING, True),
    "Assoc_Types_R1": (MEANING, True),
    "Assoc_Freq_R123": (MEANING, True),
    "Assoc_Types_R123": (MEANING, True),
}
_LEAST_WORDS_OF_A_PART_OF_SPEECH = 60


class Collected:
    def __init__(self, words: Sequence[str]) -> None:
        self.words = list(words)
        self.columns: dict[str, np.ndarray] = {}
        self.about: list[dict[str, str]] = []

    def add(self, name: str, values, group: str, source: str, logged: bool = False) -> None:
        values = np.asarray(values, dtype=float)
        if logged:
            values = np.log1p(np.maximum(values, 0))
        if not np.nanstd(values) > 0:
            return
        self.columns[name] = values
        self.about.append({"characteristic": name, "group": group, "source": source})


def _from_word_list(found: Collected, core: pd.DataFrame, settings: Settings) -> None:
    source = "this study"
    letters, phonemes = core["length_letters"], core["phonemes"].str.split().str.len()
    found.add("letters", letters, LENGTH, source)
    found.add("phonemes", phonemes, LENGTH, source)
    found.add("letters minus phonemes", letters - phonemes, LENGTH, source)
    found.add("frequency", core["frequency_log10_per_million_plus_1"], FREQUENCY, source)
    found.add("appearances in one pass", core["appearances_in_one_pass"], FREQUENCY, source)
    pool = usable_dictionary()
    number, total = neighbors(found.words, pool, pronunciations(pool))
    with np.errstate(invalid="ignore"):
        opc = total / number
    for k in (1, 2, 3):
        away = f"{k} letter{'s' * (k > 1)} away"
        found.add(f"OPC, neighbors {away}", opc[:, k - 1], CONSISTENCY, source)
        found.add(f"neighbors {away} (log)", number[:, k - 1], ORTHOGRAPHIC, source, logged=True)
    family = core["morphological_family"]
    found.add("size of the family", family.map(family.value_counts()), MORPHOLOGY, source)


def _from_d_elp(found: Collected, settings: Settings) -> None:
    path = outside_file(settings, OUTSIDE["d_elp"])
    table = pd.read_csv(path, na_values=["NA", ""], low_memory=False)
    table = table.drop_duplicates("word_lowercase").set_index("word_lowercase")
    table = table.reindex(found.words)
    group_of = {
        column: FREQUENCY
        for column in table
        if column.startswith(("tasa", "cyplex")) or column in _D_ELP_FREQUENCY
    }
    group_of |= {column: group for group, columns in _D_ELP_GROUPS.items() for column in columns}
    first_phoneme = [column for column in table if column.startswith("First_Phon_")]
    group_of |= dict.fromkeys(("Phono_N", "PLD20", "PLD20F", *first_phoneme), PHONOLOGICAL)
    group_of |= dict.fromkeys(_D_ELP_CONSISTENCY, CONSISTENCY)
    for column, group in group_of.items():
        logged = column in _D_ELP_LOGGED
        name = f"{column}{' (log)' if logged else ''}"
        values = pd.to_numeric(table[column], errors="coerce")
        found.add(name, values, group, "d-ELP", logged)
    part = table["DPoS_Brys"].fillna("missing")
    for name, count in part.value_counts().items():
        if count >= _LEAST_WORDS_OF_A_PART_OF_SPEECH and name != "missing":
            found.add(f"part of speech: {name}", part == name, MEANING, "d-ELP")


def _from_elp(found: Collected, settings: Settings) -> None:
    path = outside_file(settings, OUTSIDE["word_parts"])
    table = pd.read_csv(path, na_values=["NA", ""], thousands=",", low_memory=False)
    table = table.drop_duplicates("word").set_index("word").reindex(found.words)
    for column, (group, logged) in _ELP.items():
        plain = table[column].astype(str).str.replace(",", "")
        values = pd.to_numeric(plain, errors="coerce")
        found.add(f"{column}{' (log)' if logged else ''}", values, group, "ELP", logged)


def read_consistency_norms(settings: Settings) -> pd.DataFrame:
    """The type consistency norms, one row a word. The file has three rows of headings."""
    path = outside_file(settings, CONSISTENCY_NORMS)
    table = pd.read_csv(
        path, header=None, skiprows=3, keep_default_na=False, na_values=[""], dtype={0: str}
    )
    places = [*(f"syllable{i}" for i in range(1, 9)), "composite"]
    table.columns = ["word", "letters", "phonemes", "syllables"] + [
        f"{direction}_{place}_{unit}" for direction in "fb" for place in places for unit in UNITS
    ]
    table["word"] = table["word"].str.lower()
    return table.drop_duplicates("word").set_index("word")


def summarize_syllables(norms: pd.DataFrame, direction: str) -> dict[tuple[str, str], np.ndarray]:
    """`{(summary, unit): values}`. Direction `f` is spelling to sound and `b` the reverse."""
    out = {}
    for unit in UNITS:
        columns = [f"{direction}_syllable{i}_{unit}" for i in range(1, 9)]
        values = norms[columns].to_numpy(dtype=float)
        covered = ~np.isnan(values)
        n = covered.sum(axis=1)
        total = np.where(covered, values, 0.0).sum(axis=1)
        least = np.where(covered, values, np.inf).min(axis=1)
        out["first syllable", unit] = values[:, 0]
        out["mean", unit] = np.where(n > 0, total / np.maximum(n, 1), np.nan)
        out["least consistent", unit] = np.where(n > 0, least, np.nan)
        out["last syllable", unit] = values[np.arange(len(values)), n - 1]
    return out


def _from_consistency_norms(found: Collected, settings: Settings) -> None:
    norms = read_consistency_norms(settings).reindex(found.words)
    source = "Chee et al. (2020)"
    for direction, name in (("f", "spelling to sound"), ("b", "sound to spelling")):
        for (summary, unit), values in summarize_syllables(norms, direction).items():
            found.add(f"{name}, {UNITS[unit]}, {summary}", values, CONSISTENCY, source)
    found.add("syllables (norms)", norms["syllables"], LENGTH, source)


def _strip(phoneme: str) -> str:
    return phoneme.rstrip("012")


def _is_vowel(phoneme: str) -> bool:
    return phoneme[-1] in "012"


def _probabilities_by_position(
    sequences: dict[str, Sequence[str]], weight: dict[str, float], words: Sequence[str]
) -> np.ndarray:
    """For each word the mean and the least probability, given their position, of its symbols
    and of its pairs of symbols, after Vitevitch and Luce (2004)."""
    one, one_total, two, two_total = Counter(), Counter(), Counter(), Counter()
    for word, symbols in sequences.items():
        for i, symbol in enumerate(symbols):
            one[i, symbol] += weight[word]
            one_total[i] += weight[word]
        for i in range(len(symbols) - 1):
            two[i, symbols[i], symbols[i + 1]] += weight[word]
            two_total[i] += weight[word]
    rows = []
    for word in words:
        s = sequences[word]
        single = [one[i, x] / one_total[i] for i, x in enumerate(s)]
        pairs = [two[i, s[i], s[i + 1]] / two_total[i] for i in range(len(s) - 1)] or [np.nan]
        rows.append((np.mean(single), np.mean(pairs), np.min(single), np.min(pairs)))
    return np.log(np.array(rows) + 1e-6)


def _longest_cluster(phonemes: Sequence[str]) -> int:
    longest = run = 0
    for phoneme in phonemes:
        run = 0 if _is_vowel(phoneme) else run + 1
        longest = max(longest, run)
    return longest


def _from_spellings_and_sounds(found: Collected, listed: pd.DataFrame) -> None:
    source, words = "computed from the study's words", found.words
    spoken = {
        word: phonemes.split()
        for word, phonemes in zip(listed["word"], listed["phonemes"], strict=True)
    }
    frequency = listed["frequency_log10_per_million_plus_1"]
    weight = dict(zip(listed["word"], 1.0 + frequency, strict=True))

    plain = {word: [_strip(p) for p in phonemes] for word, phonemes in spoken.items()}
    by_sound = _probabilities_by_position(plain, weight, words)
    by_letter = _probabilities_by_position({w: list(w) for w in spoken}, weight, words)
    for values, group, one, two in (
        (by_sound, PHONOLOGICAL, "phoneme", "phoneme pair"),
        (by_letter, ORTHOGRAPHIC, "letter", "letter pair"),
    ):
        for j, name in enumerate(
            (f"mean probability, {one}", f"mean probability, {two}",
             f"least probable {one}", f"least probable {two}")
        ):  # fmt: skip
            found.add(f"{name} (log)", values[:, j], group, source)

    def triples(word: str) -> list[str]:
        marked = f"^{word}$"
        return [marked[i : i + 3] for i in range(len(word))]

    count = Counter(t for word in spoken for t in set(triples(word)))
    logs = [np.log([count[t] for t in triples(word)]) for word in words]
    pairs = [list(zip(w, w[1:], strict=False)) for w in words]
    sounds = [spoken[word] for word in words]
    add = found.add
    add("mean frequency of letter triples (log)", [x.mean() for x in logs], ORTHOGRAPHIC, source)
    add("least frequent letter triple (log)", [x.min() for x in logs], ORTHOGRAPHIC, source)
    add("has a doubled letter", [any(a == b for a, b in p) for p in pairs], ORTHOGRAPHIC, source)
    add("vowel letters", [sum(c in "aeiouy" for c in w) for w in words], ORTHOGRAPHIC, source)
    adjacent = [sum(a in "aeiou" and b in "aeiou" for a, b in p) for p in pairs]
    add("adjacent vowel letters", adjacent, ORTHOGRAPHIC, source)
    final_e = [w.endswith("e") and not _is_vowel(s[-1]) for w, s in zip(words, sounds, strict=True)]
    add("final e after a consonant", final_e, ORTHOGRAPHIC, source)

    vowels = [[p for p in s if _is_vowel(p)] for s in sounds]
    syllables = np.array([len(v) for v in vowels])
    primary = np.array([next((i for i, p in enumerate(v) if p.endswith("1")), -1) for v in vowels])
    patterns, of_length = Counter(zip(syllables, primary, strict=True)), Counter(syllables)
    typical = [patterns[n, i] / of_length[n] for n, i in zip(syllables, primary, strict=True)]
    add("syllables", syllables, LENGTH, source)
    add("primary stress on the first syllable", primary == 0, PHONOLOGICAL, source)
    place = np.where(syllables > 0, primary / np.maximum(syllables, 1), np.nan)
    add("place of primary stress, share of syllables", place, PHONOLOGICAL, source)
    secondary = [any(p.endswith("2") for p in s) for s in sounds]
    add("has secondary stress", secondary, PHONOLOGICAL, source)
    add("typicality of stress for the number of syllables", typical, PHONOLOGICAL, source)
    unstressed = [sum(p.endswith("0") for p in s) for s in sounds]
    add("unstressed vowels", unstressed, PHONOLOGICAL, source)
    cluster = [_longest_cluster(s) for s in sounds]
    add("longest consonant cluster", cluster, PHONOLOGICAL, source)
    add("begins with a vowel sound", [_is_vowel(s[0]) for s in sounds], PHONOLOGICAL, source)
    add("ends with a vowel sound", [_is_vowel(s[-1]) for s in sounds], PHONOLOGICAL, source)


def assemble(settings: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The characteristics, one column each over the core words, and what each of them is."""
    listed = files.word_list(settings)
    core = listed[listed["role"] == "core"].set_index("word")
    found = Collected(core.index)
    _from_word_list(found, core, settings)
    _from_d_elp(found, settings)
    _from_elp(found, settings)
    _from_consistency_norms(found, settings)
    _from_spellings_and_sounds(found, listed)
    table = pd.DataFrame(found.columns, index=core.index)
    about = pd.DataFrame(found.about)
    about["words_with_a_value"] = table.notna().sum().to_numpy()
    return table, about
