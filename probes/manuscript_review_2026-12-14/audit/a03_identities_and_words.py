"""Two identities recomputed from the loadings and words tables, and the Method's word and
checkpoint facts.

Reads data/derived/{loadings,words,naming,summary,interaction,neighbours,acquisition,runs,recovery,spectrum}.parquet.
Run from the repo root with OMP_NUM_THREADS=1 nice -n 19 uv run --no-sync python <this>.

Predictions stated before running (falsifiable):
 (a) naming.alignment (src/lexlearn/naming.py lines 214-238) is |cosine| of the word scores
     with the centred characteristic; no core word lacks a value, so it must equal |Pearson r|
     to rounding. Refuted if |r| from numpy.corrcoef differs from naming.alignment by > 1e-9.
 (b) summary.space_cosine (article-verbs:src/lexlearn/summary.py lines 214-231) is the length
     of the centred unit characteristic's projection on the span of the three word-score
     vectors, which is the multiple correlation R of the characteristic regressed on the three
     score vectors. Refuted if sqrt(R^2) from an ordinary least-squares fit with intercept
     differs from the summary row by > 1e-9.
 Control for the comparator: the same code must report a difference when the fourth
 dimension is put in place of the third (a planted change).
"""
import itertools, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats

D = Path("data/derived")
load = pd.read_parquet(D / "loadings.parquet"); words = pd.read_parquet(D / "words.parquet")
naming = pd.read_parquet(D / "naming.parquet"); summary = pd.read_parquet(D / "summary.parquet")
core = words[words.role == "core"].set_index("word")
FEATS = ["opc", "n_neighbours", "log_freq", "length"]
print("core words", len(core), "missing values per characteristic", core[FEATS].isna().sum().to_dict())

print("\n== (a) correlation of one characteristic with one dimension's word scores")
worst = 0.0
for sc in ["log2", "level"]:
    wl = load[(load.scale == sc) & (load.side == "word")].pivot(index="label", columns="component", values="loading").loc[core.index]
    for k in (1, 2, 3):
        for f in FEATS:
            r = np.corrcoef(wl[k].to_numpy(), core[f].to_numpy(float))[0, 1]
            tab = float(naming[(naming.scale == sc) & (naming.side == "word") & (naming.component == k) & (naming.feature == f)].alignment.iloc[0])
            worst = max(worst, abs(abs(r) - tab))
            if f == "opc" or k == 1:
                print(f"  {sc:5s} dim {k} {f:13s} Pearson r = {r:+.6f}  |r| = {abs(r):.6f}  naming.alignment = {tab:.6f}  diff = {abs(abs(r)-tab):.2e}")
print("  largest |(|r|) - naming.alignment| over 2 measures x 3 dimensions x 4 characteristics:", f"{worst:.3e}")

print("\n== (b) multiple correlation of a characteristic with the three dimensions' word scores")
worst = 0.0
for sc in ["log2", "level"]:
    wl = load[(load.scale == sc) & (load.side == "word")].pivot(index="label", columns="component", values="loading").loc[core.index]
    X = np.column_stack([np.ones(len(core)), wl[[1, 2, 3]].to_numpy()])
    Xp = np.column_stack([np.ones(len(core)), wl[[1, 2, 4]].to_numpy()])  # planted change
    for f in FEATS:
        y = core[f].to_numpy(float)
        def R(Xm):
            fit = Xm @ np.linalg.lstsq(Xm, y, rcond=None)[0]
            return math.sqrt(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        rr = R(X); tab = float(summary[(summary.scale == sc) & (summary.statistic == f"space_cosine_{f}")].value.iloc[0])
        rss = math.sqrt(sum(np.corrcoef(wl[k].to_numpy(), y)[0, 1] ** 2 for k in (1, 2, 3)))
        worst = max(worst, abs(rr - tab))
        print(f"  {sc:5s} {f:13s} multiple R = {rr:.6f}  root sum of squared r = {rss:.6f}  summary.space_cosine = {tab:.6f}  diff = {abs(rr-tab):.2e}   control (dim 4 for dim 3): R = {R(Xp):.6f}")
print("  largest |R - summary.space_cosine|:", f"{worst:.3e}")

print("\n== P036 word facts")
for w in ["pint", "mint", "hint", "mist", "mints"]:
    row = words[words.word == w]
    print(f"  {w}:", "not in the words table" if row.empty else row[["role", "opc", "n_neighbours", "length", "copies"]].to_dict("records")[0])
print("  Spearman among core words:")
for a, b in itertools.combinations(["length", "n_neighbours", "opc", "log_freq"], 2):
    print(f"    {a:13s} {b:13s} Spearman {stats.spearmanr(core[a], core[b]).statistic:+.4f}   Pearson {np.corrcoef(core[a].astype(float), core[b].astype(float))[0,1]:+.4f}")
print("  core copies: min", core.copies.min(), "median", core.copies.median(), "max", core.copies.max(), "| all trained words min", words.copies.min(), "max", words.copies.max())
print("  core families", core.family.nunique())

print("\n== P040 checkpoint grid (acquisition.checkpoint_steps, src/lexlearn/acquisition.py lines 69-93; configs/base.yaml checkpoints, schedule.batch_size)")
first, per, batch, plan = 512, 128, 32, 2 ** 24
steps, last, j = [], 0, 0
while True:
    step = math.floor(first * 2.0 ** (j / per) / batch + 0.5); j += 1
    if step > last:
        last = step; steps.append(step * batch)
        if step * batch >= plan: break
ex = np.array(steps)
runs = pd.read_parquet(D / "runs.parquet")
print("  checkpoints to the first at or past 2^24:", len(ex), "| runs.n_checkpoints distinct values:", sorted(runs.n_checkpoints.unique()), "| first", ex[0], "last", ex[-1])
for d in range(9, 24):
    n = int(((ex > 2 ** d) & (ex <= 2 ** (d + 1))).sum())
    print(f"    doubling {2**d:>9,} to {2**(d+1):>10,}: {n} checkpoints")

print("\n== P040 / P043 from the acquisition and runs tables")
acq = pd.read_parquet(D / "acquisition.parquet", columns=["forgotten", "flips", "first_correct", "acquisition_point"])
print("  records", len(acq), "forgotten", int(acq.forgotten.sum()), "share", f"{acq.forgotten.mean():.6f}", "| never lapsed", int((~acq.forgotten).sum()))
print("  first_correct null:", int(acq.first_correct.isna().sum()), "| acquisition_point null:", int(acq.acquisition_point.isna().sum()))
print("  acquisition point >= first correct in", f"{(acq.acquisition_point >= acq.first_correct - 1e-12).mean():.6f}", "of records")
ha = runs.holdout_accuracy
print("  withheld-word accuracy over 384 runs: min %.4f p05 %.4f median %.4f p95 %.4f max %.4f" % (ha.min(), ha.quantile(.05), ha.median(), ha.quantile(.95), ha.max()))
print("  by learner (mean of 48 runs):", runs.groupby("config").holdout_accuracy.mean().round(4).to_dict())
print("  by learner means, range: %.4f to %.4f" % (runs.groupby("config").holdout_accuracy.mean().min(), runs.groupby("config").holdout_accuracy.mean().max()))
print("  status:", runs.status.value_counts().to_dict(), "| latest core_read_at as log2:", round(math.log2(runs.core_read_at.max()), 3))

print("\n== P042 relative acquisition point: mean per run equal by construction")
inter = pd.read_parquet(D / "interaction.parquet")
lv = inter[inter.scale == "level"]
print("  level alpha: max |alpha| =", f"{lv.alpha.abs().max():.3e}", "| grand mean of cell means", f"{lv.cell_mean.mean():.6f}", "| (W+1)/(2W) =", f"{(6309+1)/(2*6309):.6f}")

print("\n== P071 least consistent quarter: how many words")
h = inter[inter.scale == "log2"].pivot(index="config", columns="word", values="h")
opc = core.loc[h.columns, "opc"].to_numpy(float)
top = opc > np.percentile(opc, 75)
up = np.array([c.endswith("b4174") for c in h.index])
diff = h.to_numpy()[up].mean(0) - h.to_numpy()[~up].mean(0)
print("  words strictly above the 75th percentile of OPC:", int(top.sum()), "of", len(opc), f"({top.mean():.4f}) | mean contrast {diff[top].mean():.6f} | r {np.corrcoef(diff, opc)[0,1]:.6f}")
print("  75th percentile of OPC =", np.percentile(opc, 75), "| words at or above it:", int((opc >= np.percentile(opc, 75)).sum()))

print("\n== P058 / S5 recovery: the dimensions built in, and how many exceed the null")
rec = pd.read_parquet(D / "recovery.parquet")
for plant in ["none", "components_3", "components_6"]:
    for sc in ["log2", "level"]:
        g = rec[(rec.plant == plant) & (rec.scale == sc)]
        whole = g[g.component == 0].set_index("statistic").value
        line = f"  {plant:13s} {sc:5s} arrays {whole['arrays']:.0f} retained_rate {whole['retained_rate']:.3f} over_retained_rate {whole['over_retained_rate']:.3f}"
        rm = g[g.statistic == "recovery_median"].set_index("component").value.round(3).to_dict()
        sm = g[g.statistic == "stability_word_median"].set_index("component").value.round(3).to_dict()
        print(line, "| recovery_median", rm, "| stability_word_median", sm)
sp = pd.read_parquet(D / "spectrum.parquet")
print("  real array, singular value / null 95th, dimensions 1 to 7:")
for sc in ["log2", "level"]:
    g = sp[sp.scale == sc]
    print("   ", sc, (g.singular_value / g.null_p95).round(2).tolist(), "retained", g.retained.tolist())
