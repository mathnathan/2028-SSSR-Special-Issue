"""Assemble every standard word characteristic we hold or can compute, for the 6,309 core words.

Scratch (hard rule 2). Writes probes/rq3_joint_check/predictors.parquet (one row per core
word, one column per characteristic) and predictors_blocks.csv (column -> block, source).

Sources: the project's words and neighbours tables; the d-ELP word-level file (the field's
own compilation: occurrence, meaning, orthography, phonology, spelling-sound); the English
Lexicon Project; Chee et al. (2020) consistency norms; and measures computed here from the
spellings and BRIDGE pronunciations of the study's 10,983 words.

Run: nice -n 19 uv run --no-sync python probes/rq3_joint_check/exhaustive_build.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "4"
import sys
from collections import Counter

import numpy as np
import pandas as pd

sys.path.insert(0, "probes/rq3_joint_check")
from chee_ladder import read_norms, summaries
from lexlearn import bridge

OUT = "probes/rq3_joint_check/"
D = "data/derived/"
X = "data/external/public/"
blocks: dict[str, tuple[str, str]] = {}
cols: dict[str, np.ndarray] = {}

W = pd.read_parquet(D + "words.parquet")
core = W[W.role == "core"].set_index("word").sort_index()
words = list(core.index)


def add(name, values, block, source):
    values = np.asarray(values, dtype=float)
    assert values.shape == (len(words),), (name, values.shape)
    if np.nanstd(values) == 0 or np.isnan(values).all():
        return
    cols[name] = values
    blocks[name] = (block, source)


LENGTH, FREQ, ORTH, PHON, CONS, MORPH, MEAN, TRAIN, IDENT = (
    "1 length", "2 frequency and exposure", "3 orthographic similarity and letter patterns",
    "4 phonological similarity and sound patterns", "5 spelling-sound consistency",
    "6 morphology", "7 meaning and people's ratings", "8 neighbours within each training set",
    "9 which letters and phonemes the word contains")

# --- the project's own tables
add("length", core.length, LENGTH, "project")
add("n_phonemes", core.n_phonemes, LENGTH, "project")
add("letters_minus_phonemes", core.length - core.n_phonemes, LENGTH, "project")
add("log_freq (SUBTLEX-US, project)", core.log_freq, FREQ, "project")
add("copies per pass", core.copies, FREQ, "project")
for k, suffix in ((1, ""), (2, "_2"), (3, "_3")):
    add(f"opc{suffix}", core[f"opc{suffix}"], CONS, "project")
    add(f"log n_neighbours{suffix}", np.log1p(core[f"n_neighbours{suffix}"]), ORTH, "project")
N = pd.read_parquet(D + "neighbours.parquet")
n0 = N[N.background_words == 0].set_index("word").loc[words]
n1 = N[N.background_words == 4174].set_index("word").loc[words]
for k in (1, 2, 3):
    add(f"trained neighbours at {k}, no background", np.log1p(n0[f"n_trained_{k}"]), TRAIN, "project")
    add(f"trained neighbours at {k}, with background", np.log1p(n1[f"n_trained_{k}"]), TRAIN, "project")
    add(f"neighbours gained at {k}", np.log1p(n1[f"n_trained_{k}"]) - np.log1p(n0[f"n_trained_{k}"]), TRAIN, "project")
    add(f"opc among trained at {k}, no background", n0[f"opc_trained_{k}"], TRAIN, "project")
    add(f"opc among trained at {k}, with background", n1[f"opc_trained_{k}"], TRAIN, "project")
    add(f"change in opc among trained at {k}", n1[f"opc_trained_{k}"] - n0[f"opc_trained_{k}"], TRAIN, "project")
add("first neighbour arrives with background", (n0.n_trained_1 == 0) & (n1.n_trained_1 > 0), TRAIN, "project")
bg_fam = W[W.role == "background"].family.value_counts()
add("family size among core words", core.family.map(core.family.value_counts()), MORPH, "project")
add("log relatives among background words", np.log1p(core.family.map(bg_fam).fillna(0)), TRAIN, "project")

# --- d-ELP word-level compilation
delp = pd.read_csv(X + "delp_word_level/full_item_level_database.csv", na_values=["NA", ""], low_memory=False)
delp = delp.drop_duplicates("word_lowercase").set_index("word_lowercase")
print(f"d-ELP rows {len(delp)}; core words found {core.index.isin(delp.index).mean():.1%}")
dl = delp.reindex(words)
group = {}
for c in dl.columns:
    if c.startswith("tasa") or c in ("Log_Freq_HAL", "Freq_SUBTLEXUS", "sub_unigram_freq", "wiki_unigram_freq", "CD_SUBTLEXUS") or c.startswith("cyplex"):
        group[c] = FREQ
for c in ("Prevalence_Brys", "Fam_Glasgow", "AoA_Kuper", "AoA_LWV", "Conc_Brys", "Imageability", "Nmeanings_Websters", "Valence_Warr",
          "Valence_NRC", "Arousal_Warr", "Arousal_NRC", "Emot_Assoc_Positive", "Emot_Assoc_Joy", "Sem_Diversity", "Sem_N"):
    group[c] = MEAN
group.update({"NMorph": MORPH, "Siegelman_OSC": MORPH, "Marelli_OSC": MORPH, "Length": None, "NPhon": LENGTH, "NSyll": LENGTH})
for c in ("Ortho_N", "OLD20", "OLD20F", "Orth_Spread", "BG_Sum", "BG_Mean", "BG_Frequency_By_Position"):
    group[c] = ORTH
for c in ("Phono_N", "PLD20", "PLD20F") + tuple(c for c in dl.columns if c.startswith("First_Phon_")):
    group[c] = PHON
for c in ("Phonographic_N", "Phonographic_N_Freq", "spell2pron", "Consistency_Token_FF_O", "Consistency_Token_FF_R",
          "Consistency_Token_FB_O", "Consistency_Token_FB_R"):
    group[c] = CONS
LOGGED = {"tasa_d", "tasa_f", "sub_unigram_freq", "wiki_unigram_freq", "cyplex_7_9_raw_freq", "cyplex_10_12_raw_freq",
          "Ortho_N", "Phono_N", "Phonographic_N", "BG_Sum", "BG_Mean", "BG_Frequency_By_Position", "Nmeanings_Websters", "Sem_N"} \
         | {f"tasa_gr{i}" for i in range(1, 14)}
for c, b in group.items():
    if b is None:
        continue
    v = pd.to_numeric(dl[c], errors="coerce")
    add(f"{c} (d-ELP{', log' if c in LOGGED else ''})", np.log1p(v.clip(lower=0)) if c in LOGGED else v, b, "d-ELP")
pos = dl["DPoS_Brys"].fillna("missing")
for p, count in pos.value_counts().items():
    if count >= 60 and p != "missing":
        add(f"part of speech: {p}", pos == p, MEAN, "d-ELP")
yard = dl[["difficulty", "grade_eq"]].apply(pd.to_numeric, errors="coerce")

# --- English Lexicon Project, the variables d-ELP does not carry
elp = pd.read_csv(X + "ELP.csv", na_values=["NA", ""], thousands=",", low_memory=False).drop_duplicates("word").set_index("word").reindex(words)
print(f"ELP: core words found {elp.Length.notna().mean():.1%}")
for c, b, logged in (("Freq_KF", FREQ, True), ("OG_N", ORTH, True), ("OG_N_H", ORTH, True), ("Phono_N_H", PHON, True),
                     ("Semantic_Neighborhood_Density", MEAN, False), ("Semantic_Neighbors", MEAN, True),
                     ("Body_Object_Interaction", MEAN, False), ("Emotional_Dominance", MEAN, False),
                     ("Assoc_Freq_R1", MEAN, True), ("Assoc_Types_R1", MEAN, True), ("Assoc_Freq_R123", MEAN, True), ("Assoc_Types_R123", MEAN, True)):
    v = pd.to_numeric(elp[c].astype(str).str.replace(",", ""), errors="coerce")
    add(f"{c} (ELP{', log' if logged else ''})", np.log1p(v.clip(lower=0)) if logged else v, b, "ELP")

# --- Chee et al. (2020), every unit and summary
norms = read_norms(OUT + "chee_norms/norms-Type Consistency.csv").drop_duplicates("word").set_index("word").reindex(words)
for direction, label in (("ff", "spelling-to-sound"), ("fb", "sound-to-spelling")):
    s = summaries(norms, direction)
    for c in s.columns:
        add(f"Chee {label} {c.split('_', 1)[1]}", s[c], CONS, "Chee et al. 2020")
add("NSyll (Chee)", norms.norm_syllables, LENGTH, "Chee et al. 2020")

# --- computed here from spellings and BRIDGE pronunciations of the study's 10,983 words
tok = bridge.make_tokenizer()
pool = W.set_index("word")
pron = {w: (bridge.pronunciation(tok, w) or []) for w in pool.index}
weight = {w: 1.0 + max(float(f), 0.0) for w, f in pool.log_freq.fillna(0).items()}
strip = lambda p: p.rstrip("012")
vowel = lambda p: p[-1] in "012"


def positional_tables(sequences):
    seg, seg_tot, bi, bi_tot = Counter(), Counter(), Counter(), Counter()
    for w, s in sequences.items():
        for i, a in enumerate(s):
            seg[i, a] += weight[w]; seg_tot[i] += weight[w]
        for i in range(len(s) - 1):
            bi[i, s[i], s[i + 1]] += weight[w]; bi_tot[i] += weight[w]
    return seg, seg_tot, bi, bi_tot


def positional_scores(s, tables):
    seg, seg_tot, bi, bi_tot = tables
    a = [seg[i, x] / seg_tot[i] for i, x in enumerate(s)]
    b = [bi[i, s[i], s[i + 1]] / bi_tot[i] for i in range(len(s) - 1)] or [np.nan]
    return np.mean(a), np.mean(b), np.min(a), np.nanmin(b)


phon_tables = positional_tables({w: [strip(p) for p in s] for w, s in pron.items()})
letter_tables = positional_tables({w: list(w) for w in pool.index})
ph = np.array([positional_scores([strip(p) for p in pron[w]], phon_tables) for w in words])
le = np.array([positional_scores(list(w), letter_tables) for w in words])
for j, nm in enumerate(("mean positional phoneme probability", "mean positional biphone probability",
                        "least probable phoneme", "least probable biphone")):
    add(f"phonotactic: {nm}", np.log(ph[:, j] + 1e-6), PHON, "computed (Vitevitch & Luce style)")
for j, nm in enumerate(("mean positional letter probability", "mean positional bigram probability",
                        "least probable letter", "least probable bigram")):
    add(f"letters: {nm}", np.log(le[:, j] + 1e-6), ORTH, "computed")
tri = Counter(t for w in pool.index for t in {("^" + w + "$")[i:i + 3] for i in range(len(w))})
add("letters: mean log trigram frequency", [np.mean([np.log(tri[("^" + w + "$")[i:i + 3]]) for i in range(len(w))]) for w in words], ORTH, "computed")
add("letters: least frequent trigram (log)", [np.min([np.log(tri[("^" + w + "$")[i:i + 3]]) for i in range(len(w))]) for w in words], ORTH, "computed")
add("letters: doubled letter", [any(a == b for a, b in zip(w, w[1:])) for w in words], ORTH, "computed")
add("letters: vowel letters", [sum(c in "aeiouy" for c in w) for w in words], ORTH, "computed")
add("letters: adjacent vowel letters", [sum(a in "aeiou" and b in "aeiou" for a, b in zip(w, w[1:])) for w in words], ORTH, "computed")
add("letters: final e after a consonant sound", [w.endswith("e") and bool(pron[w]) and not vowel(pron[w][-1]) for w in words], ORTH, "computed")

syll = np.array([sum(vowel(p) for p in pron[w]) for w in words])
primary = np.array([next((i for i, p in enumerate([p for p in pron[w] if vowel(p)]) if p.endswith("1")), -1) for w in words])
add("syllables (vowel count)", syll, LENGTH, "computed")
add("stress: primary on first syllable", primary == 0, PHON, "computed")
add("stress: position of primary, as share of syllables", np.where(syll > 0, primary / np.maximum(syll, 1), np.nan), PHON, "computed")
add("stress: has secondary stress", [any(p.endswith("2") for p in pron[w]) for w in words], PHON, "computed")
pattern = Counter(zip(syll, primary))
add("stress: typicality for its syllable count", [pattern[s, p] / sum(v for (s2, _), v in pattern.items() if s2 == s) for s, p in zip(syll, primary)], PHON, "computed")
add("sounds: unstressed vowels", [sum(p.endswith("0") for p in pron[w]) for w in words], PHON, "computed")


def longest_cluster(s):
    best = run = 0
    for p in s:
        run = 0 if vowel(p) else run + 1
        best = max(best, run)
    return best


add("sounds: longest consonant cluster", [longest_cluster(pron[w]) for w in words], PHON, "computed")
add("sounds: begins with a vowel", [bool(pron[w]) and vowel(pron[w][0]) for w in words], PHON, "computed")
add("sounds: ends with a vowel", [bool(pron[w]) and vowel(pron[w][-1]) for w in words], PHON, "computed")

for c in "abcdefghijklmnopqrstuvwxyz":
    add(f"letter {c}", [w.count(c) for w in words], IDENT, "computed")
for p in sorted({strip(x) for s in pron.values() for x in s}):
    add(f"phoneme {p}", [sum(strip(x) == p for x in pron[w]) for w in words], IDENT, "computed")

table = pd.DataFrame(cols, index=pd.Index(words, name="word"))
table["family"] = core.family.to_numpy()
table["yardstick: children's difficulty (d-ELP)"] = yard.difficulty.to_numpy()
table.to_parquet(OUT + "predictors.parquet")
meta = pd.DataFrame([(c, b, s, int(np.isfinite(cols[c]).sum())) for c, (b, s) in blocks.items()], columns=["characteristic", "block", "source", "n_words"])
meta.to_csv(OUT + "predictors_blocks.csv", index=False)
print(f"\n{len(cols)} characteristics for {len(words)} core words")
print(meta.groupby("block").agg(characteristics=("characteristic", "size"), median_coverage=("n_words", "median"), least_coverage=("n_words", "min")).to_string())
print("\nby source:", meta.source.value_counts().to_dict())
print("\nleast covered:", meta.sort_values("n_words").head(12)[["characteristic", "n_words"]].to_string(index=False))
