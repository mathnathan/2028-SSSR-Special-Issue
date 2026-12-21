"""Is the word side of each dimension lawful: do words alike in spelling and sound have like scores?

Scratch. Each word's score is predicted from the scores of its K most similar core words
OUTSIDE its own morphological family (so the prediction never sees the word or a relative).
Benchmarks: overall word difficulty (known to be lawful), and scores dealt out at random.

Predictions, stated before the run:
 L1 Overall word difficulty must be well predicted from similar words (r well above .4), or
    the instrument cannot see lawfulness and nothing below counts.
 L2 Scores dealt out at random across families must give r near 0.
 L3 If a dimension's word scores are an accident with no relation to how a word is spelled
    or sounds, r stays near 0 for it. If they are lawful but missed by our characteristics,
    r squared lands well above the .10 to .13 that the characteristics and norms reach.

Run: nice -n 19 uv run --no-sync python probes/rq3_joint_check/lawful.py
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ[v] = "4"
import numpy as np, pandas as pd
from rapidfuzz.distance import Levenshtein
from rapidfuzz.process import cdist
from lexlearn import bridge
from lexlearn.words import strip_stress

D = "data/derived/"
W = pd.read_parquet(D + "words.parquet"); core = W[W.role == "core"].set_index("word").sort_index()
L = pd.read_parquet(D + "loadings.parquet"); I = pd.read_parquet(D + "interaction.parquet")
words = list(core.index); n = len(words); fam, _ = pd.factorize(core.family.to_numpy())
tok = bridge.make_tokenizer()
sounds = [strip_stress(bridge.pronunciation(tok, w) or []) for w in words]
symbols = {p: chr(0x4E00 + i) for i, p in enumerate(sorted({p for s in sounds for p in s}))}
sound_str = ["".join(symbols[p] for p in s) for s in sounds]
print(f"{n} core words, {len(symbols)} phoneme symbols, example: {words[100]} -> {sounds[100]}")

d_spell = cdist(words, words, scorer=Levenshtein.normalized_distance, workers=4, dtype=np.float32)
d_sound = cdist(sound_str, sound_str, scorer=Levenshtein.normalized_distance, workers=4, dtype=np.float32)
same_family = fam[:, None] == fam[None, :]
dist = {"spelling": d_spell, "sound": d_sound, "spelling and sound": d_spell + d_sound}
for d in dist.values(): d[same_family] = np.inf
nearest = {k: np.argsort(d, axis=1, kind="stable")[:, :30] for k, d in dist.items()}
print("mean distance to the 10th most similar word outside the family:",
      {k: round(float(np.take_along_axis(d, nearest[k][:, 9:10], 1).mean()), 3) for k, d in dist.items()})
print("examples of the 6 most similar words (spelling and sound):",
      {w: [words[j] for j in nearest["spelling and sound"][words.index(w), :6]] for w in ("bowl", "error", "yarn", "telescope")})

def knn(y, idx, k): return y[idx[:, :k]].mean(1)
def r(a, b): return float(np.corrcoef(a, b)[0, 1])
def icc(y):
    s = pd.DataFrame({"y": y, "f": fam}); g = s.groupby("f").y
    size = g.transform("size"); m = s[size > 1]
    k0 = (len(m) - (m.groupby("f").size() ** 2).sum() / len(m)) / (m.f.nunique() - 1)
    msb = (m.groupby("f").size() * (m.groupby("f").y.mean() - m.y.mean()) ** 2).sum() / (m.f.nunique() - 1)
    msw = ((m.y - m.groupby("f").y.transform("mean")) ** 2).sum() / (len(m) - m.f.nunique())
    return (msb - msw) / (msb + (k0 - 1) * msw)

rng = np.random.default_rng(3)
def shuffled(y):
    order = rng.permutation(fam.max() + 1); means = pd.Series(y).groupby(fam).mean().to_numpy()
    return means[order][fam] + (y - means[fam])

targets = {}
for scale, name in (("level", "relative"), ("log2", "acq. point")):
    for k in (1, 2, 3):
        targets[f"{name} dim {k}"] = L[(L.scale == scale) & (L.side == "word") & (L.component == k)].set_index("label").loading.loc[core.index].to_numpy(float)
    targets[f"{name} overall word difficulty"] = I[I.scale == scale].groupby("word").beta.first().loc[core.index].to_numpy(float)
targets["CONTROL family means dealt out at random (relative dim 1)"] = shuffled(targets["relative dim 1"])
rows = {}
for name, y in targets.items():
    row = {"family ICC": icc(y)}
    for kind, idx in nearest.items():
        for k in (5, 10, 30):
            row[f"r {kind} K={k}"] = r(y, knn(y, idx, k))
    best = knn(y, nearest["spelling and sound"], 10)
    slope = np.polyfit(best, y, 1); row["R2 best (spelling and sound, K=10)"] = 1 - np.square(y - np.polyval(slope, best)).sum() / np.square(y - y.mean()).sum()
    rows[name] = row
out = pd.DataFrame(rows).T
pd.set_option("display.width", 250)
print(out[["family ICC", "r spelling K=10", "r sound K=10", "r spelling and sound K=5", "r spelling and sound K=10", "r spelling and sound K=30", "R2 best (spelling and sound, K=10)"]].round(3).to_string())
np.save("probes/rq3_joint_check/knn_spelling_sound_k10.npy", np.column_stack([knn(targets[f"relative dim {k}"], nearest["spelling and sound"], 10) for k in (1, 2, 3)]))
