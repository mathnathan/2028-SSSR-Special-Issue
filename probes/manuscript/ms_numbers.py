"""Every number the manuscript quotes, read from the verbs' tables (log2 and level looks).
Usage: python ms_numbers.py <derived dir>.  No randomness; reads only."""
import sys, json, numpy as np, pandas as pd
D = sys.argv[1].rstrip("/") + "/"
def T(name): return pd.read_parquet(D + name + ".parquet")
def prov(name): r = json.load(open(D + name + ".parquet.prov.json")); return f"{name}: {r['git_sha'][:7]}{' DIRTY' if r['dirty'] else ''}"
print("SIDECARS:", "; ".join(prov(n) for n in ("words", "design", "acquisition", "runs", "pilot", "interaction", "variance", "spectrum", "loadings", "naming", "summary")))
LOOKS = ("log2", "level")
w = T("words"); core = w[w.role == "core"]
print(f"\nWORDS: core {len(core)}, holdout {(w.role=='holdout').sum()}, background {(w.role=='background').sum()}; core families {core.family.nunique()}; "
      f"families with background {pd.concat([core, w[w.role=='background']]).family.nunique()}; copies min/median/max {core.copies.min()}/{core.copies.median():.0f}/{core.copies.max()}; one pass over the core {core.copies.sum()} examples")
sp = core[["opc", "n_neighbours", "log_freq", "length"]].corr(method="spearman")
print("  Spearman: length~density %.2f; freq~length %.2f; freq~density %.2f; opc~density %.2f; opc~length %.2f; opc~freq %.2f" % (sp.loc["length", "n_neighbours"], sp.loc["log_freq", "length"], sp.loc["log_freq", "n_neighbours"], sp.loc["opc", "n_neighbours"], sp.loc["opc", "length"], sp.loc["opc", "log_freq"]))
r = T("runs")
print(f"\nRUNS: {len(r)} runs, status {r.status.value_counts().to_dict()}; examples seen {sorted(r.examples_seen.unique())} = 2^{np.log2(r.examples_seen.max()):.0f}; checkpoints {sorted(r.n_checkpoints.unique())}; last core word first read at 2^{np.log2(float(r.core_read_at.max())):.2f} at the latest")
print(f"  holdout accuracy over runs: min {r.holdout_accuracy.min():.3f} max {r.holdout_accuracy.max():.3f}; learner means {r.groupby('config').holdout_accuracy.mean().min():.3f} to {r.groupby('config').holdout_accuracy.mean().max():.3f}")
print(f"  card hours (one wall per stack): {r.groupby('stack_id').wall_seconds.max().sum()/3600:.1f}; stacks {r.stack_id.nunique()} of {sorted(r.groupby('stack_id').size().unique())}")
a = T("acquisition")
print(f"  records read right and later wrong: {a.forgotten.mean():.4%} of {len(a):,}; verdict changes per record median {a.flips.median():.0f} (5th {np.percentile(a.flips,5):.0f}, 95th {np.percentile(a.flips,95):.0f}); never right {int(a.first_correct.isna().sum())}")
v = T("variance").pivot(index="statistic", columns="scale", values="value")
s = T("summary").pivot(index="statistic", columns="scale", values="value")
p = T("pilot"); pa = p[p.config == "all"].pivot(index="statistic", columns="scale", values="value")
print("\nRQ1 (variance, summary, pilot tables)")
for k in LOOKS:
    print(f"  {k}: grand mean {v.loc['grand_mean',k]:.3f}; shares alpha {s.loc['share_alpha',k]:.4f} beta {s.loc['share_beta',k]:.4f} H {s.loc['share_h',k]:.4f}; sum of squares H {v.loc['sum_squares_h',k]:.5g}; null mean {v.loc['sum_squares_null_mean',k]:.4g} (formula {v.loc['expected_noise_sum_squares',k]:.4g}), null p95 {v.loc['sum_squares_null_p95',k]:.4g}; "
          f"reliability {v.loc['reliability',k]:.4f}; F {v.loc['f_interaction',k]:.2f}; stack split p {v.loc['stack_split_p',k]:.3f}; sigma_word {v.loc['sigma_word',k]:.4f}; rms H {s.loc['interaction_rms',k]:.4f}; one-seed reliability {s.loc['reliability_one_seed',k]:.3f}")
print(f"  df: interaction {(8-1)*(6309-1):,}, error {8*(6309-1)*(48-1):,}; 2^rms = {2**s.loc['interaction_rms','log2']:.3f}; grand mean in examples 2^{v.loc['grand_mean','log2']:.2f} = {2**v.loc['grand_mean','log2']:,.0f}")
print(f"  grid: halving moved points by a mean square of {pa.loc['thinning_share','log2']:.2%} of sigma^2")
sc = T("spectrum")
print("\nRQ2 (spectrum, naming, summary tables)")
for k in LOOKS:
    d = sc[sc.scale == k].sort_values("component")
    print(f"  {k}: " + "; ".join(f"c{int(c.component)} sv {c.singular_value:.4g} (null95 {c.null_p95:.3g}, x{c.singular_value/c.null_p95:.2f}) share {c.variance_share:.3f} stab_w {c.stability_word:.3f} stab_l {c.stability_learner:.3f} beta {c.align_beta:.2f} clock_w {c.cross_clock_word:.2f}" for c in d.itertuples() if c.component <= 3))
    print(f"      top-3 share {d.variance_share[:3].sum():.4f}; later components: max share {d.variance_share[3:].max():.4f}, word stability {d.stability_word[3:].min():.2f} to {d.stability_word[3:].max():.2f}")
n = T("naming")
for k in LOOKS:
    d = n[(n.scale == k) & (n.side == "learner") & (n.component <= 3)]
    best = d.loc[d.groupby("component").alignment.idxmax()]
    print(f"  {k} learner side: " + "; ".join(f"c{int(b.component)} {b.feature} {b.alignment:.4f} (p {b.shuffle_p:.4f})" for b in best.itertuples()))
    print(f"      all: " + "; ".join(f"c{int(b.component)}~{b.feature[:3]} {b.alignment:.2f}" for b in d.sort_values(['component','feature']).itertuples()))
    print(f"      design overlap {s.loc['design_overlap',k]:.3f} of 3; chance {s.loc['design_overlap_chance',k]:.3f}; next {s.loc['design_overlap_next',k]:.3f}; p {s.loc['design_overlap_p',k]:.6f} = 1/{1/s.loc['design_overlap_p',k]:.0f}; orderings {s.loc['design_orderings',k]:.0f}")
print("\nRQ3 (naming, summary tables)")
for k in LOOKS:
    c = n[(n.scale == k) & n.confirmatory].iloc[0]
    print(f"  {k}: alignment {c.alignment:.4f} (squared {c.alignment**2:.3f}); null p {c.alignment_p:.5f}; shuffle p {c.shuffle_p:.5f}; sum of squares p {c.projected_sum_squares_p:.5f}; beyond difficulty {c.alignment_beyond_main:.4f}")
    print(f"      exposure contrast: r {s.loc['contrast_r_background_words',k]:.3f}; top quarter {s.loc['contrast_top_background_words',k]:.4f}" + (f" = {2**s.loc['contrast_top_background_words',k]-1:.1%} more examples" if k == "log2" else "") + f"; encoder r {s.loc['contrast_r_encoder_layers',k]:.3f}; decoder r {s.loc['contrast_r_decoder_layers',k]:.3f}")
    print(f"      space cosines: " + ", ".join(f"{f} {s.loc['space_cosine_'+f,k]:.3f}" for f in ("opc", "n_neighbours", "log_freq", "length")))
    if "shift_slope" in s.index:
        print(f"      trained shift: gained {s.loc['shift_words_gained',k]:.0f}, first {s.loc['shift_words_first',k]:.0f}, tested {s.loc['shift_words_tested',k]:.0f}; slope {s.loc['shift_slope',k]:.4f} (p {s.loc['shift_slope_p',k]:.5f}); held {s.loc['shift_slope_held',k]:.4f}; first-neighbour words {s.loc['shift_first',k]:.4f}")
    e = n[(n.scale == k) & (n.side == "word") & (~n.confirmatory) & (n.component <= 3)]
    ok = e[(e.alignment_p <= .05) & (e.best_of_all_p <= .05)]
    print(f"      exploratory rows passing null and best-of-all on {k}: " + (", ".join(f"{x.feature} c{int(x.component)} ({x.alignment:.2f})" for x in ok.itertuples()) or "none"))
both = None
for k in LOOKS:
    e = n[(n.scale == k) & (n.side == "word") & (~n.confirmatory) & (n.component <= 3)]
    ok = set((x.feature, int(x.component)) for x in e[(e.alignment_p <= .05) & (e.best_of_all_p <= .05)].itertuples())
    both = ok if both is None else both & ok
print("  exploratory (feature, component) passing both tests on both clocks:", sorted(both) or "none")
try:
    rec = T("recovery"); print("\nRECOVERY", prov("recovery"))
    def R(pl, st, comp=0, k="log2"):
        x = rec[(rec.plant == pl) & (rec.scale == k) & (rec.component == comp) & (rec.statistic == st)].value
        return float(x.iloc[0]) if len(x) else float("nan")
    for k in LOOKS:
        print(f"  {k}: none: arrays {R('none','arrays',0,k):.0f}, a component kept in {R('none','retained_rate',0,k):.1%}; reliability mean {R('none','reliability_mean',0,k):+.4f} sd {R('none','reliability_sd',0,k):.4f}")
        print(f"      components_3: stability of components 4-7: " + ", ".join(f"{R('components_3','stability_word_median',c,k):.3f}" for c in (4,5,6,7)) + "; of 1-3: " + ", ".join(f"{R('components_3','stability_word_median',c,k):.3f}" for c in (1,2,3)) + f"; over-retained {R('components_3','over_retained_rate',0,k):.0%}")
        print(f"      components_6: recovery medians: " + ", ".join(f"{R('components_6','recovery_median',c,k):.3f}" for c in range(1,7)) + f"; reliability 5th-95th {R('components_6','reliability_p05',0,k):.3f}-{R('components_6','reliability_p95',0,k):.3f}")
        for pl in ("link_0", "link_0.1", "link_0.2", "components_3"):
            print(f"      {pl}: planted {R(pl,'link_planted',0,k):.3f}; found median {R(pl,'link_median',0,k):.3f} [{R(pl,'link_p05',0,k):.3f}, {R(pl,'link_p95',0,k):.3f}]; beyond {R(pl,'link_beyond_median',0,k):.3f} (max {R(pl,'link_beyond_max',0,k):.3f}); pass: null {R(pl,'link_null_rate',0,k):.0%} shuffle {R(pl,'link_shuffle_rate',0,k):.0%} sum of squares {R(pl,'link_sum_squares_rate',0,k):.0%} all {R(pl,'link_all_rate',0,k):.0%}; exploratory {R(pl,'exploratory_rate',0,k):.0%} (with null {R(pl,'exploratory_null_rate',0,k):.0%})")
except FileNotFoundError:
    print("\nRECOVERY: table not written yet")
