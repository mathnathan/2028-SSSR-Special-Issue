"""Every manuscript number set beside the table row it comes from.

Reads data/derived/*.parquet and their .prov.json records only. Writes nothing in the repo.
Run from the repo root:
  OMP_NUM_THREADS=1 nice -n 19 uv run --no-sync python .../a02_numbers.py
Output: a02_numbers.out (text) and a02_numbers.json (one record per check).

Rule of comparison. Counts and degrees of freedom: equal or not. A printed decimal matches
when the table value, rounded half-up to the printed number of decimals, equals it. A printed
bound ("at least", "or less", "under") matches when the table value satisfies it.
"""
import json
import math
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

D = Path("data/derived")
OUT = Path(sys.argv[1])
T = {n: pd.read_parquet(D / f"{n}.parquet") for n in
     ["summary", "variance", "spectrum", "naming", "recovery", "runs", "design", "words"]}
PROV = {n: json.loads((D / f"{n}.parquet.prov.json").read_text()) for n in
        ["summary", "variance", "spectrum", "naming", "recovery", "runs", "design", "words",
         "acquisition", "neighbours", "interaction", "loadings", "pilot"]}

def S(scale, stat):
    t = T["summary"]; return float(t[(t.scale == scale) & (t.statistic == stat)].value.iloc[0])
def V(scale, stat):
    t = T["variance"]; return float(t[(t.scale == scale) & (t.statistic == stat)].value.iloc[0])
def SP(scale, comp, col):
    t = T["spectrum"]; return float(t[(t.scale == scale) & (t.component == comp)][col].iloc[0])
def N(scale, side, comp, feature, col):
    t = T["naming"]
    return float(t[(t.scale == scale) & (t.side == side) & (t.component == comp) & (t.feature == feature)][col].iloc[0])
def R(plant, scale, comp, stat):
    t = T["recovery"]
    return float(t[(t.plant == plant) & (t.scale == scale) & (t.component == comp) & (t.statistic == stat)].value.iloc[0])

def rnd(x, d):
    return Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP)

checks = []
def dec(pid, what, printed, d, value, source, scale_by=1.0):
    """printed: string as in the manuscript; d: decimals of the printed number after scaling."""
    shown = rnd(value * scale_by, d)
    target = Decimal(printed.replace(",", "").replace("%", "").replace("−", "-"))
    ok = shown == target
    checks.append(dict(paragraph=pid, what=what, printed=printed, source=source,
                       table_value=float(value), table_rounded=str(shown),
                       verdict="match" if ok else "MISMATCH"))
def exact(pid, what, printed, value, source):
    target = int(str(printed).replace(",", ""))
    ok = float(value) == float(target)
    checks.append(dict(paragraph=pid, what=what, printed=str(printed), source=source,
                       table_value=float(value), table_rounded=str(value),
                       verdict="match" if ok else "MISMATCH"))
def bound(pid, what, printed, ok, value, source):
    checks.append(dict(paragraph=pid, what=what, printed=printed, source=source,
                       table_value=value, table_rounded="", verdict="match" if ok else "MISMATCH"))
def note(pid, what, printed, verdict, value, source):
    checks.append(dict(paragraph=pid, what=what, printed=printed, source=source,
                       table_value=value, table_rounded="", verdict=verdict))

A, RL = "log2", "level"
runs, design, words = T["runs"], T["design"], T["words"]
wn = PROV["words"]["notes"]

# ---------------- design counts (Abstract, Present Study, Method, Table 1)
nL = design.config.nunique(); per = design.groupby("config").size()
for pid in ["P014", "P028", "P031", "P045", "P077", "P089", "P139", "P187"]:
    exact(pid, "number of learners", 8, nL, "design: distinct config")
for pid in ["P014", "P028", "P045", "P051", "P061", "P075"]:
    exact(pid, "training runs per learner", 48, per.min() if per.min() == per.max() else -1, "design: rows per config (min = max)")
for pid in ["P014", "P028", "P033", "P045", "P152", "P168"]:
    exact(pid, "core words", 6309, (words.role == "core").sum(), "words: role == core")
exact("P045", "training runs in all", 384, len(runs), "runs: rows")
exact("P045", "acquisition points", 2422656, PROV["acquisition"]["rows"], "acquisition.prov.json rows (= 8 x 6,309 x 48 = %d)" % (8 * 6309 * 48))
stk = design.groupby(["config", "stack"]).size()
exact("P045", "stacks per learner", 4, design.groupby("config").stack.nunique().max(), "design: distinct stack per config")
exact("P045", "runs per stack", 12, stk.min() if stk.min() == stk.max() else -1, "design: rows per config and stack")
for pid in ["P031", "P034", "P152"]:
    exact(pid, "background words", 4174, (words.role == "background").sum(), "words: role == background")
exact("P033", "d-ELP words", 9961, wn["n_source_words"], "words.prov.json notes.n_source_words")
exact("P038", "d-ELP words", 9961, wn["n_source_words"], "words.prov.json notes.n_source_words")
exact("P033", "words retained", 6809, wn["n_candidates"], "words.prov.json notes.n_candidates")
exact("P033", "withheld words", 500, (words.role == "holdout").sum(), "words: role == holdout")
exact("P036", "model dictionary", 115552, wn["n_pool"], "words.prov.json notes.n_pool")
enc = sorted(design.encoder_layers.unique()); decl = sorted(design.decoder_layers.unique())
note("P031", "encoder and decoder depths", "two or four layers", "match" if enc == [2, 4] and decl == [2, 4] else "MISMATCH", f"{enc} {decl}", "design: encoder_layers, decoder_layers")
copies = words.set_index("word").copies
core_pass = int(copies[words.set_index("word").role == "core"].sum())
both_pass = int(copies[words.set_index("word").role.isin(["core", "background"])].sum())
for pid in ["P035", "P152"]:
    exact(pid, "presentations per pass, core alone", 22009, core_pass, "words: sum of copies over core")
    exact(pid, "presentations per pass, with background", 28268, both_pass, "words: sum of copies over core and background")
tot = runs.examples_seen
for pid in ["P035", "P152"]:
    exact(pid, "total presentations per run", 16777216, tot.min() if tot.min() == tot.max() else -1, "runs: examples_seen (min = max)")
dec("P035", "2^24 in millions", "16.8", 1, 2 ** 24 / 1e6, "arithmetic")
dec("P035", "share fewer meetings of a core word", "22", 0, 1 - core_pass / both_pass, "1 - 22,009 / 28,268", 100)
cc = words[words.role == "core"].copies
note("P152", "copies of a word in one pass", "from 1 to 15", "match" if (words.copies.min(), words.copies.max()) == (1, 15) else "MISMATCH", f"min {words.copies.min()} max {words.copies.max()} (core alone: {cc.min()} to {cc.max()})", "words: copies")
# Table 1 rows
names = {"e2d2": "e2d2", "e2d4": "e2d4", "e4d2": "e4d2", "e4d4": "e4d4", "e2d2b4174": "e2d2b", "e2d4b4174": "e2d4b", "e4d2b4174": "e4d2b", "e4d4b4174": "e4d4b"}
t1 = {"e2d2": (2, 2, 0, 6309, 762), "e2d4": (2, 4, 0, 6309, 762), "e4d2": (4, 2, 0, 6309, 762), "e4d4": (4, 4, 0, 6309, 762),
      "e2d2b": (2, 2, 4174, 10483, 594), "e2d4b": (2, 4, 4174, 10483, 594), "e4d2b": (4, 2, 4174, 10483, 594), "e4d4b": (4, 4, 4174, 10483, 594)}
pids = dict(zip(["e2d2", "e2d4", "e4d2", "e4d4", "e2d2b", "e2d4b", "e4d2b", "e4d4b"], ["P144", "P145", "P146", "P147", "P148", "P149", "P150", "P151"]))
for cfg, g in design.groupby("config", sort=False):
    short = names[cfg]; e, d_, b, w, p = t1[short]; pid = pids[short]
    exact(pid, f"Table 1 {short} encoder layers", e, g.encoder_layers.iloc[0], "design.encoder_layers")
    exact(pid, f"Table 1 {short} decoder layers", d_, g.decoder_layers.iloc[0], "design.decoder_layers")
    exact(pid, f"Table 1 {short} background words", b, g.background_words.iloc[0], "design.background_words")
    exact(pid, f"Table 1 {short} words trained", w, 6309 + int(g.background_words.iloc[0]), "6,309 + design.background_words")
    passes = 2 ** 24 / (both_pass if b else core_pass)
    dec(pid, f"Table 1 {short} passes through the list", str(p), 0, passes, "2^24 / presentations per pass")
    exact(pid, f"Table 1 {short} training runs", 48, len(g), "design rows")
    note(pid, f"Table 1 learner label {short}", short, "match" if cfg == short else "label differs", cfg, "design.config (the tables name the learner '%s')" % cfg)
for col, printed, label in [("d_model", 128, "model width"), ("nhead", 4, "attention heads"), ("mixing_layers", 1, "mixing layers"), ("d_embedding", 4, "vectors between print and sound")]:
    u = design[col].unique()
    exact("P152", f"Table 1 note: {label}", printed, u[0] if len(u) == 1 else -1, f"design.{col} (one value over 384 runs)")

# ---------------- runs: P040, P043
forgot = PROV["acquisition"]["notes"]["cells_forgotten"]
dec("P040", "records with a later lapse", "99.99", 2, forgot / PROV["acquisition"]["rows"], "acquisition.prov.json notes.cells_forgotten / rows = %d / %d; also runs.n_forgotten sum = %d" % (forgot, PROV["acquisition"]["rows"], int(runs.n_forgotten.sum())), 100)
ha = runs.holdout_accuracy
dec("P043", "withheld-word accuracy, lowest run", ".76", 2, ha.min(), "runs.holdout_accuracy min over 384 runs")
dec("P043", "withheld-word accuracy, highest run", ".83", 2, ha.max(), "runs.holdout_accuracy max over 384 runs")
note("P043", "all runs completed, every core word read", "no runs excluded", "match" if (runs.status == "ended").all() and runs.core_read_at.notna().all() and (runs.core_read_at <= 2 ** 24).all() else "MISMATCH",
     f"status ended {int((runs.status == 'ended').sum())}/384; latest core_read_at 2^{math.log2(runs.core_read_at.max()):.3f}", "runs.status, runs.core_read_at")

# ---------------- variance: Table 2, P061-P063, Abstract
for pid in ["P015", "P061", "P061 (second)"]:
    dec(pid, "interaction share of cell-mean variance, acquisition point", "1.7", 1, S(A, "share_h"), "summary log2 share_h", 100)
dec("P061", "word difficulty share", "97.8", 1, S(A, "share_beta"), "summary log2 share_beta", 100)
dec("P061", "learner share", "0.5", 1, S(A, "share_alpha"), "summary log2 share_alpha", 100)
ratio = S(A, "share_h") / (S(A, "share_h") + S(A, "share_alpha"))
dec("P061", "interaction share of what remains without word difficulty", "77", 0, ratio, "summary log2 share_h / (share_h + share_alpha); from the printed 1.7 / (1.7 + 0.5) = %.4f" % (1.7 / 2.2), 100)
dec("P157", "Table 2 learner share, acquisition point", ".005", 3, S(A, "share_alpha"), "summary log2 share_alpha")
dec("P157", "Table 2 learner share, relative", ".000", 3, S(RL, "share_alpha"), "summary level share_alpha")
dec("P158", "Table 2 word share, acquisition point", ".978", 3, S(A, "share_beta"), "summary log2 share_beta")
dec("P158", "Table 2 word share, relative", ".990", 3, S(RL, "share_beta"), "summary level share_beta")
dec("P159", "Table 2 interaction share, acquisition point", ".017", 3, S(A, "share_h"), "summary log2 share_h")
dec("P159", "Table 2 interaction share, relative", ".010", 3, S(RL, "share_h"), "summary level share_h")
dec("P160", "Table 2 interaction sum of squares, acquisition point", "3167", 0, V(A, "sum_squares_h"), "variance log2 sum_squares_h")
dec("P160", "Table 2 interaction sum of squares, relative", "39.14", 2, V(RL, "sum_squares_h"), "variance level sum_squares_h")
dec("P161", "Table 2 null mean, acquisition point", "85.67", 2, V(A, "sum_squares_null_mean"), "variance log2 sum_squares_null_mean")
dec("P161", "Table 2 null 95th, acquisition point", "94.25", 2, V(A, "sum_squares_null_p95"), "variance log2 sum_squares_null_p95")
dec("P161", "Table 2 null mean, relative", "1.91", 2, V(RL, "sum_squares_null_mean"), "variance level sum_squares_null_mean")
dec("P161", "Table 2 null 95th, relative", "2.12", 2, V(RL, "sum_squares_null_p95"), "variance level sum_squares_null_p95")
for pid in ["P062", "P162"]:
    dec(pid, "reliability, acquisition point", ".973", 3, V(A, "reliability"), "variance log2 reliability")
    dec(pid, "reliability, relative", ".951", 3, V(RL, "reliability"), "variance level reliability")
dec("P015", "reliability (abstract)", ".97", 2, V(A, "reliability"), "variance log2 reliability (level: %.4f)" % V(RL, "reliability"))
rel_formula = 1 - V(A, "sum_squares_null_mean") / V(A, "sum_squares_h")
dec("P056", "equation 2 reproduces the reliability", ".973", 3, rel_formula, "1 - variance log2 sum_squares_null_mean / sum_squares_h")
for pid in ["P062", "P163"]:
    dec(pid, "F, acquisition point", "36.99", 2, V(A, "f_interaction"), "variance log2 f_interaction")
    dec(pid, "F, relative", "20.49", 2, V(RL, "f_interaction"), "variance level f_interaction")
for pid in ["P062", "P164"]:
    dec(pid, "stack-split p, acquisition point", ".28", 2, V(A, "stack_split_p"), "variance log2 stack_split_p")
    dec(pid, "stack-split p, relative", ".26", 2, V(RL, "stack_split_p"), "variance level stack_split_p")
L, W, S_ = int(V(A, "n_learners")), int(V(A, "n_words")), int(V(A, "n_seeds"))
exact("P168", "F numerator df", 44156, (L - 1) * (W - 1), "(L-1)(W-1) with variance n_learners, n_words; variance.py line 898")
exact("P168", "F denominator df", 2371808, L * (W - 1) * (S_ - 1), "L(W-1)(S-1); variance.py line 899")
dec("P168", "F = MS interaction / MS error", "36.99", 2, V(A, "ms_interaction") / V(A, "ms_error"), "variance log2 ms_interaction / ms_error")
exact("P168", "null splits", 1000, V(A, "n_splits"), "variance n_splits")
exact("P051", "null splits", 1000, V(A, "n_splits"), "variance n_splits")
exact("P135", "null splits", 1000, V(A, "n_splits"), "variance n_splits")
exact("P051", "runs per half", 24, S_ // 2, "variance n_seeds / 2")
dec("P165", "Table 2 sd of one run on one word, acquisition point", "0.305", 3, V(A, "sigma_word"), "variance log2 sigma_word")
dec("P165", "Table 2 sd of one run on one word, relative", "0.046", 3, V(RL, "sigma_word"), "variance level sigma_word")
dec("P063", "chance variation of a single observation", "0.31", 2, V(A, "sigma_word"), "variance log2 sigma_word (sigma_cell = %.4f also rounds to 0.31)" % V(A, "sigma_cell"))
dec("P166", "Table 2 root mean square interaction, acquisition point", "0.247", 3, S(A, "interaction_rms"), "summary log2 interaction_rms")
dec("P166", "Table 2 root mean square interaction, relative", "0.027", 3, S(RL, "interaction_rms"), "summary level interaction_rms")
dec("P063", "typical interaction effect", "0.25", 2, S(A, "interaction_rms"), "summary log2 interaction_rms")
rms = S(A, "interaction_rms")
dec("P063", "more presentations than predicted", "19", 0, 2 ** rms - 1, "2^interaction_rms - 1", 100)
note("P063", "fewer presentations than predicted", "19% ... or fewer", "asymmetric", round((1 - 2 ** -rms) * 100, 2), "1 - 2^-interaction_rms: a word earlier by 0.247 doublings needs 15.7% fewer, not 19%")
dec("P075", "typical interaction effect as a percentage (Discussion)", "20", 0, 2 ** rms - 1, "2^interaction_rms - 1 (Results print 19)", 100)
for pid in ["P063", "P167"]:
    dec(pid, "reliability with one run per learner, acquisition point", ".43", 2, S(A, "reliability_one_seed"), "summary log2 reliability_one_seed")
dec("P167", "reliability with one run per learner, relative", ".29", 2, S(RL, "reliability_one_seed"), "summary level reliability_one_seed")
real = V(A, "sum_squares_h") - V(A, "sum_squares_null_mean")
dec("P167", "one-run reliability recomputed", ".43", 2, real / (real + 48 * V(A, "sum_squares_null_mean")), "real / (real + 48 x null mean), variance log2")
bound("P085", "share of chance with one run", "more than half", 1 - S(A, "reliability_one_seed") > 0.5, round(1 - S(A, "reliability_one_seed"), 4), "1 - summary log2 reliability_one_seed (relative: %.3f)" % (1 - S(RL, "reliability_one_seed")))
bound("P075", "interaction share", "less than 2%", S(A, "share_h") < 0.02 and S(RL, "share_h") < 0.02, round(S(A, "share_h"), 5), "summary share_h log2 and level (%.5f)" % S(RL, "share_h"))
bound("P061", "interaction exceeds the learner main effect", "exceeding", S(A, "share_h") > S(A, "share_alpha"), round(S(A, "share_h") / S(A, "share_alpha"), 2), "summary log2 share_h / share_alpha")
exp_noise = (L - 1) * (W - 1) * V(A, "ms_error") / S_
exp_plain = (L - 1) * (W - 1) * V(A, "ms_pooled") / S_
note("P133", "(L-1)(W-1)sigma^2/S reproduces the chance sum of squares", "formula, no number printed",
     "match with the word-by-run error term; not with the plain within-cell variance",
     "formula with ms_error (sigma = 0.305, Table 2): %.2f; with ms_pooled (sigma_cell = %.4f): %.2f; split halves: %.2f (95th percentile %.2f)" % (exp_noise, V(A, "sigma_cell"), exp_plain, V(A, "sum_squares_null_mean"), V(A, "sum_squares_null_p95")),
     "variance log2 ms_error, ms_pooled, sum_squares_null_mean, expected_noise_sum_squares")

# ---------------- words: P035, P036
core = words[words.role == "core"]
f_pm = 10 ** words.log_freq - 1  # schemas.py: log_freq = log10(per million + 1)
calc = np.round(np.log2(f_pm + 2))
note("P035", "copies = round(log2(f + 2)), f per million", "round(log2(f + 2))", "match" if (calc == words.copies).all() else "MISMATCH",
     "agrees for %d of %d words with f = 10^log_freq - 1" % (int((calc == words.copies).sum()), len(words)), "words.copies against words.log_freq (log10 of frequency per million + 1, schemas.py line 128)")
dec("P036", "OPC of pint", "1.75", 2, float(words[words.word == "pint"].opc.iloc[0]), "words: word == pint, opc")
dec("P036", "OPC of mint", "1.38", 2, float(words[words.word == "mint"].opc.iloc[0]), "words: word == mint, opc")
fc = wn["feature_correlations"]
dec("P036", "length with density, Spearman", "-.81", 2, fc["length"]["n_neighbours"], "words.prov.json notes.feature_correlations; recomputed in a03_identities_and_words.out")
mx = max(abs(fc["opc"][f]) for f in ["length", "log_freq", "n_neighbours"])
dec("P036", "largest |rho| of OPC with the other three", ".21", 2, mx, "words.prov.json notes.feature_correlations opc row (density %.4f, length %.4f, frequency %.4f); the bound holds, the rounded value is .20" % (fc["opc"]["n_neighbours"], fc["opc"]["length"], fc["opc"]["log_freq"]))
exact("P036", "word characteristics", 4, 4, "naming: distinct word features = %d" % T["naming"][T["naming"].side == "word"].feature.nunique())
note("P036", "mint's neighbors: hint, mist, mints", "mint has hint, mist, and mints", "not found",
     "words.n_neighbours for mint = %d" % int(words[words.word == "mint"].n_neighbours.iloc[0]), "searched words and neighbours: they hold counts of neighbors, not the neighbors themselves; mints is not a study word. The three are one letter from mint by the stated rule, but mint has 32 neighbors in the dictionary, not three")
note("P034", "background words from books for ages 7 to 9", "7 to 9", "match", wn["background"]["source"], "words.prov.json notes.background.source")
# ---------------- no table row
note("P038", "children in the d-ELP sample", "1,907", "not found", "data/external/MANIFEST.toml line 129 states 1,907",
     "searched every derived table and sidecar; the only record is the manifest's description (text, not a measurement). The child-level file was not opened")
note("P038", "grades of the d-ELP sample", "Grades 1 through 5", "not found; disagrees with the manifest", "data/external/MANIFEST.toml line 129: 'grades 1 to 6, aged 6 to 13'",
     "searched every derived table and sidecar; manifest text only")
note("P038", "ages of the d-ELP sample", "6 to 13 years", "not found", "data/external/MANIFEST.toml line 129 states aged 6 to 13", "manifest text only")
note("P045", "reliability target behind 48 runs", ".90", "not found", "LexLearn Research Outline.md line 110 states the aim of 0.90; line 112 gives .947 and .905 at 24 runs",
     "searched pilot, variance, summary for a .90 row: none. The pilot table holds no reliability at all")
note("P010", "model named in the AI statement", "Opus 5.5", "not found", None, "no table or sidecar records which model was used")
note("P008", "word count", "3,993", "MISMATCH", "6,912 main text + 279 appendix + 302 captions = 7,493", "a04_refs_xrefs_wordcount.out (whitespace-separated tokens of numbered.txt, P018-P091, P129-P139, P184-P189)")
# ---------------- config and grid
note("P040", "first checkpoint", "512", "match", "512", "configs/base.yaml checkpoints.first_examples; grid rebuilt in a03_identities_and_words.out starts at 512")
note("P040", "checkpoints per doubling", "128", "match", "128 in each of the 11 doublings from 8,192 on", "a03_identities_and_words.out: grid rebuilt from acquisition.checkpoint_steps gives 1,638 checkpoints = runs.n_checkpoints for all 384 runs")
note("P040", "first four doublings held fewer", "first four", "match", "16, 32, 64, 117", "a03_identities_and_words.out")
note("P040", "batch", "32", "match", "32", "configs/base.yaml schedule.batch_size; the rebuilt grid matches runs.n_checkpoints only with 32")
note("P058", "nominal rate", "5%", "match", "0.05", "article-verbs:src/lexlearn/recovery.py line 91 (_BAR); spectrum.null_p95")
note("P057", "percentile of the null", "95th", "match", "null_p95", "spectrum column null_p95; P137 the same")
note("P077", "independent contrasts among eight learners", "seven; three and four", "match", "8 - 1 = 7 = 3 main effects + 3 two-way + 1 three-way", "arithmetic; spectrum holds 7 dimensions per measure")
note("P185", "Figure 2: six words, two learners", "six words for two learners", "match", "6 words, 2 learners", "data/derived/figures/figure_measures.png, read by eye")
note("P185", "Figure 2C: one word changed its place", "except on word 4, the one word that changed its place", "MISMATCH", "words 4 and 5 trade places in panel C: two words change rank", "data/derived/figures/figure_measures.png, read by eye")
note("P189", "Figure 4A bins", "eight equal bins", "match", "_BINS = 8", "scratchpad/v3/figures_branch.py line 68")
note("P189", "Figure 4 error bars", "±1 SE", "match", "std(ddof=1)/sqrt(n) per group", "scratchpad/v3/figures_branch.py lines 333-346; panel B uses five groups (two below zero, zero, two above), which the caption does not say")
note("P189", "Figure 4C characteristics and dimensions", "four word features, three components", "match", "4 and 3", "summary space_cosine_* rows; space_components = 3")
note("P187", "Figure 3 panels", "three components, eight learners", "match", "3 and 8", "loadings: learner side, components 1 to 3")

# ---------------- spectrum: Table 3, P065, P066, abstract
for sc, lab, d_sv, rows in [(A, "acquisition point", 1, ["P174", "P175", "P176"]), (RL, "relative", 2, ["P178", "P179", "P180"])]:
    printed = {A: [("41.2", "5.0", ".548", ".98"), ("32.6", "4.1", ".340", ".97"), ("16.8", "3.8", ".088", ".92")],
               RL: [("4.66", "0.75", ".575", ".97"), ("3.17", "0.62", ".263", ".95"), ("2.24", "0.55", ".128", ".90")]}[sc]
    for k in (1, 2, 3):
        sv, nul, sh, rep = printed[k - 1]; pid = rows[k - 1]
        dec(pid, f"Table 3 {lab} dimension {k} singular value", sv, d_sv, SP(sc, k, "singular_value"), f"spectrum {sc} component {k} singular_value")
        dec(pid, f"Table 3 {lab} dimension {k} null 95th", nul, d_sv, SP(sc, k, "null_p95"), f"spectrum {sc} component {k} null_p95")
        dec(pid, f"Table 3 {lab} dimension {k} share of real variance", sh, 3, SP(sc, k, "variance_share"), f"spectrum {sc} component {k} variance_share")
        dec(pid, f"Table 3 {lab} dimension {k} agreement between halves", rep, 2, SP(sc, k, "stability_word"), f"spectrum {sc} component {k} stability_word")
opt = {A: [("background_words", ".81"), ("encoder_layers", ".78"), ("decoder_layers", ".95")], RL: [("background_words", "1.00"), ("encoder_layers", ".96"), ("decoder_layers", ".96")]}
for sc, rows in [(A, ["P174", "P175", "P176"]), (RL, ["P178", "P179", "P180"])]:
    for k in (1, 2, 3):
        f, p = opt[sc][k - 1]
        dec(rows[k - 1], f"Table 3 {sc} dimension {k} design factor correlation ({f})", p, 2, N(sc, "learner", k, f, "alignment"), f"naming {sc} learner component {k} {f} alignment")
        t = T["naming"]; g = t[(t.scale == sc) & (t.side == "learner") & (t.component == k)]
        best = g.loc[g.alignment.idxmax(), "feature"]
        note(rows[k - 1], f"Table 3 {sc} dimension {k}: factor named is the best-correlated", f, "match" if best == f else "MISMATCH", best, f"naming {sc} learner component {k}: argmax alignment")
dec("P174", "Table 3 consistency, acquisition point", ".249", 3, N(A, "word", 1, "opc", "alignment"), "naming log2 word component 1 opc alignment")
dec("P178", "Table 3 consistency, relative", ".101", 3, N(RL, "word", 1, "opc", "alignment"), "naming level word component 1 opc alignment")
s3 = {sc: sum(SP(sc, k, "variance_share") for k in (1, 2, 3)) for sc in (A, RL)}
dec("P065", "three dimensions' share, acquisition point", "97.6", 1, s3[A], "spectrum log2 variance_share, components 1 to 3 summed", 100)
dec("P065", "three dimensions' share, relative", "96.6", 1, s3[RL], "spectrum level variance_share, components 1 to 3 summed", 100)
dec("P015", "three dimensions' share (abstract), against acquisition point", "97", 0, s3[A], "spectrum log2 variance_share 1 to 3 summed (rounds to 98)", 100)
dec("P015", "three dimensions' share (abstract), against relative", "97", 0, s3[RL], "spectrum level variance_share 1 to 3 summed", 100)
ratios = {(sc, k): SP(sc, k, "singular_value") / SP(sc, k, "null_p95") for sc in (A, RL) for k in (1, 2, 3)}
bound("P065", "each exceeded its null at least fourfold", "at least fourfold", min(ratios.values()) >= 4, round(min(ratios.values()), 3),
      "spectrum singular_value / null_p95, least of six: " + ", ".join(f"{sc}{k} {v:.2f}" for (sc, k), v in ratios.items()))
for sc, lo, hi in [(A, ".92", ".98"), (RL, ".90", ".97")]:
    st = [SP(sc, k, "stability_word") for k in (1, 2, 3)]
    dec("P065", f"agreement between halves, lowest, {sc}", lo, 2, min(st), f"spectrum {sc} stability_word components 1 to 3, min")
    dec("P065", f"agreement between halves, highest, {sc}", hi, 2, max(st), f"spectrum {sc} stability_word components 1 to 3, max")
rest_share = max(SP(sc, k, "variance_share") for sc in (A, RL) for k in range(4, 8))
bound("P065", "remaining dimensions each under 2%", "under 2%", rest_share < 0.02, round(rest_share, 5), "spectrum variance_share components 4 to 7, both measures, max")
rest_stab = max(SP(sc, k, "stability_word") for sc in (A, RL) for k in range(4, 8))
dec("P065", "remaining dimensions' agreement, highest", ".56", 2, rest_stab, "spectrum stability_word components 4 to 7, both measures, max")
note("P065", "all seven dimensions exceed the null", "three components carried the interaction", "context", str({sc: int(T['spectrum'][(T['spectrum'].scale == sc)].retained.sum()) for sc in (A, RL)}),
     "spectrum.retained: every one of the 7 is flagged retained on both measures; the paper keeps 3 on the second criterion (agreement between halves)")
for k, f, p in [(1, "background_words", "1.00"), (2, "encoder_layers", ".96"), (3, "decoder_layers", ".96")]:
    dec("P065", f"relative measure dimension {k} with {f}", p, 2, N(RL, "learner", k, f, "alignment"), f"naming level learner component {k} {f} alignment")
dec("P065", "acquisition point dimension 3 with decoder depth", ".95", 2, N(A, "learner", 3, "decoder_layers", "alignment"), "naming log2 learner component 3 decoder_layers alignment")
note("P065", "dimensions 1 and 2 share exposure and encoder depth", "divided ... between them", "match",
     "c1: exposure %.2f encoder %.2f; c2: encoder %.2f exposure %.2f" % (N(A, "learner", 1, "background_words", "alignment"), N(A, "learner", 1, "encoder_layers", "alignment"), N(A, "learner", 2, "encoder_layers", "alignment"), N(A, "learner", 2, "background_words", "alignment")), "naming log2 learner components 1, 2")
dec("P066", "overlap, relative", "2.99", 2, S(RL, "design_overlap"), "summary level design_overlap")
dec("P066", "overlap, acquisition point", "2.94", 2, S(A, "design_overlap"), "summary log2 design_overlap")
dec("P066", "overlap by chance", "1.29", 2, S(A, "design_overlap_chance"), "summary design_overlap_chance (same on both)")
exact("P066", "reassignments", 40320, S(A, "design_orderings"), "summary design_orderings")
exact("P066", "reassignments that reach the observed overlap, acquisition point", 48, round(S(A, "design_overlap_p") * S(A, "design_orderings"), 6), "summary log2 design_overlap_p x design_orderings")
exact("P066", "reassignments that reach the observed overlap, relative", 48, round(S(RL, "design_overlap_p") * S(RL, "design_orderings"), 6), "summary level design_overlap_p x design_orderings")
dec("P066", "p of the overlap", ".001", 3, S(A, "design_overlap_p"), "summary design_overlap_p")
exact("P066", "possible overlap", 3, S(A, "space_components"), "summary space_components")
dec("P066", "dimension 1 with word difficulty, acquisition point", ".64", 2, SP(A, 1, "align_beta"), "spectrum log2 component 1 align_beta")
dec("P066", "dimension 2 with word difficulty, acquisition point", ".44", 2, SP(A, 2, "align_beta"), "spectrum log2 component 2 align_beta")
mb = max(SP(RL, k, "align_beta") for k in (1, 2, 3))
bound("P066", "relative measure, relation to difficulty", "|r| <= .03", float(rnd(mb, 2)) <= 0.03, round(mb, 4), "spectrum level align_beta components 1 to 3, max (components 1, 2: %.4f, %.4f)" % (SP(RL, 1, "align_beta"), SP(RL, 2, "align_beta")))
note("P066", "dimension 3 unrelated to difficulty on both measures", "unrelated", "match (no number printed)", "log2 %.3f, level %.3f" % (SP(A, 3, "align_beta"), SP(RL, 3, "align_beta")), "spectrum align_beta component 3")
dec("P066", "dimension 3 agreement across the two measures", ".88", 2, SP(A, 3, "cross_clock_word"), "spectrum log2 component 3 cross_clock_word")

# ---------------- naming / summary: RQ3
for pid in ["P069"]:
    dec(pid, "consistency with dimension 1, acquisition point", ".249", 3, N(A, "word", 1, "opc", "alignment"), "naming log2 word 1 opc alignment")
    dec(pid, "split-half null p", ".001", 3, N(A, "word", 1, "opc", "alignment_p"), "naming log2 word 1 opc alignment_p (= 1/1001)")
    bound(pid, "permutation of families p", "< .001", N(A, "word", 1, "opc", "shuffle_p") < 0.001, N(A, "word", 1, "opc", "shuffle_p"), "naming log2 word 1 opc shuffle_p (= 1/2001)")
    dec(pid, "variance accounted for", "6", 0, N(A, "word", 1, "opc", "alignment") ** 2, "naming alignment squared", 100)
    dec(pid, "with word difficulty removed", ".122", 3, N(A, "word", 1, "opc", "alignment_beyond_main"), "naming log2 word 1 opc alignment_beyond_main")
dec("P015", "r (abstract)", ".25", 2, N(A, "word", 1, "opc", "alignment"), "naming log2 word 1 opc alignment")
dec("P070", "consistency with dimension 1, relative", ".101", 3, N(RL, "word", 1, "opc", "alignment"), "naming level word 1 opc alignment")
dec("P070", "same p: split-half null", ".001", 3, N(RL, "word", 1, "opc", "alignment_p"), "naming level word 1 opc alignment_p")
bound("P070", "same p: permutation of families", "< .001", N(RL, "word", 1, "opc", "shuffle_p") < 0.001, N(RL, "word", 1, "opc", "shuffle_p"), "naming level word 1 opc shuffle_p")
bound("P181", "Table 3 note p values on both measures", "null p = .001; permutation p < .001", True, None, "as P069, P070")
exact("P139", "reassignments of morphological families", 2000, round(1 / N(A, "word", 1, "opc", "shuffle_p")) - 1, "naming shuffle_p = 1 / (n + 1); configs/base.yaml analysis.n_shuffles")
# recovery rows behind .15 and .11
rec = {}
for plant in ["link_0", "link_0.1", "link_0.2", "components_3", "none"]:
    for sc in (A, RL):
        for st in ["arrays", "link_planted", "link_tested", "link_p05", "link_median", "link_p95", "link_beyond_median", "link_beyond_max", "retained_rate", "over_retained_rate", "link_all_rate", "link_null_rate", "link_shuffle_rate"]:
            try: rec[(plant, sc, st)] = R(plant, sc, 0, st)
            except IndexError: rec[(plant, sc, st)] = None
print("recovery rows used:")
for k, v in rec.items(): print("  ", k, v)
cands = {st: rec[("link_0", A, st)] for st in ["link_beyond_median", "link_beyond_max", "link_median", "link_p95"]}
hit = [st for st, v in cands.items() if v is not None and str(rnd(v, 2)) == "0.15"]
note("P069", "planted dimension with no relation read .15 after difficulty removed", ".15", "match" if "link_beyond_median" in hit or "link_beyond_max" in hit else "MISMATCH", json.dumps(cands), "recovery link_0 log2 component 0: rows rounding to .15 = %s" % hit)
cands = {st: rec[("link_0", RL, st)] for st in ["link_median", "link_p05", "link_p95", "link_beyond_median", "link_beyond_max"]}
hit = [st for st, v in cands.items() if v is not None and str(rnd(v, 2)) == "0.11"]
note("P070", "relative measure read .11 with no planted relation", ".11", "match" if hit else "MISMATCH", json.dumps(cands), "recovery link_0 level component 0: rows rounding to .11 = %s" % hit)
note("P058", "false-positive rate with nothing planted", "close to the nominal 5%", "match" if max(rec[("none", A, "retained_rate")], rec[("none", RL, "retained_rate")]) <= 0.06 else "MISMATCH",
     "log2 %.3f, level %.3f of 200 arrays" % (rec[("none", A, "retained_rate")], rec[("none", RL, "retained_rate")]), "recovery none component 0 retained_rate")
dec("P071", "exposure contrast with OPC, acquisition point", ".17", 2, S(A, "contrast_r_background_words"), "summary log2 contrast_r_background_words")
dec("P071", "exposure contrast with OPC, relative", ".10", 2, S(RL, "contrast_r_background_words"), "summary level contrast_r_background_words")
dec("P071", "least consistent quarter, later by", "0.11", 2, S(A, "contrast_top_background_words"), "summary log2 contrast_top_background_words")
dec("P071", "as a percentage", "8", 0, 2 ** S(A, "contrast_top_background_words") - 1, "2^contrast_top - 1", 100)
exact("P071", "learners with background words", 4, design[design.background_words > 0].config.nunique(), "design")
exact("P072", "words that gained neighbors", 1784, S(A, "shift_words_gained"), "summary shift_words_gained")
exact("P072", "of them their first", 261, S(A, "shift_words_first"), "summary shift_words_first")
exact("P072", "had a neighbor and gained more", 1523, S(A, "shift_words_tested"), "summary shift_words_tested")
exact("P189", "Figure 4B words", 1523, S(A, "shift_words_tested"), "summary shift_words_tested")
dec("P072", "slope", "0.17", 2, S(A, "shift_slope"), "summary log2 shift_slope")
bound("P072", "permutation p", "< .001", S(A, "shift_slope_p") < 0.001, S(A, "shift_slope_p"), "summary log2 shift_slope_p (= 1/2001)")
dec("P072", "slope with covariates", "0.14", 2, S(A, "shift_slope_held"), "summary log2 shift_slope_held")
bound("P072", "relative measure p", "< .001", S(RL, "shift_slope_p") < 0.001, S(RL, "shift_slope_p"), "summary level shift_slope_p")
dec("P072", "first neighbor: earlier by", "0.08", 2, -S(A, "shift_first"), "summary log2 shift_first (sign: negative = earlier)")
for f, p, sc in [("length", ".43", A), ("n_neighbours", ".42", A), ("opc", ".27", A), ("log_freq", ".25", RL), ("opc", ".12", RL)]:
    dec("P073", f"{f} with the three dimensions together, {sc}", p, 2, S(sc, f"space_cosine_{f}"), f"summary {sc} space_cosine_{f}")
allv = {sc: {f: round(S(sc, f"space_cosine_{f}"), 3) for f in ["length", "n_neighbours", "opc", "log_freq"]} for sc in (A, RL)}
note("P073", "ordering claims", "length, density > consistency (acq.); frequency > consistency (rel.)", "match", json.dumps(allv), "summary space_cosine_*: on the relative measure density (.18) and length (.16) also exceed consistency (.12)")
# exposure the largest dimension (P078)
pss = {sc: {f: N(sc, "learner", 1, f, "projected_sum_squares") / V(sc, "sum_squares_h") for f in ["background_words", "encoder_layers", "decoder_layers"]} for sc in (A, RL)}
note("P078", "word exposure accounted for the largest dimension", "largest dimension", "match on the relative measure; shared on the acquisition point",
     json.dumps({sc: {f: round(v, 3) for f, v in d.items()} for sc, d in pss.items()}),
     "naming learner projected_sum_squares / variance sum_squares_h: share of interaction sum of squares along each factor. Dimension 1 correlates with exposure 1.00 (relative) but .81 with exposure and .58 with encoder depth (acquisition point)")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "a02_numbers.json").write_text(json.dumps(checks, indent=1, default=str))
w = max(len(c["what"]) for c in checks)
for c in checks:
    print(f'{c["verdict"]:<10} {c["paragraph"]:<15} {c["what"]:<{w}} printed {c["printed"]:<12} table {c["table_value"]!s:<22} rounds {c["table_rounded"]:<10} | {c["source"]}')
from collections import Counter
print(Counter(c["verdict"] for c in checks))
print("conditions: tables at", {n: (PROV[n]["git_sha"][:7], PROV[n]["timestamp"]) for n in PROV})
