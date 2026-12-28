"""Every pipeline number in the approved manuscript, rebuilt from the tables and looked for in it.

    python check_numbers.py <manuscript.docx> <derived dir> [--plant]

Each phrase below is written with the value computed from the tables, rounded as the paper
rounds it, and then searched for in the Word file's text. A number that is wrong in either
place leaves its phrase missing. `--plant` multiplies every table value by 1.25 first: a phrase
still found then is one this check could not have caught.

Not covered: the exploratory analyses of Supplement S7, whose numbers come from
probes/rq3_joint_check/, and the figures. Reads only; needs pandoc.
"""

import re
import subprocess
import sys

import numpy as np
import pandas as pd

DOC, D = sys.argv[1], sys.argv[2].rstrip("/") + "/"
K = 1.25 if "--plant" in sys.argv else 1.0
raw = subprocess.run(["pandoc", "--wrap=none", "-t", "plain", DOC], capture_output=True, text=True, check=True).stdout
text = re.sub(r"[\s|+]+", " ", re.sub(r"[-=]{3,}", " ", raw))


def T(name):
    return pd.read_parquet(D + name + ".parquet")


def wide(name):
    return T(name).pivot(index="statistic", columns="scale", values="value")


def p(x, n):  # APA: no leading zero for a quantity that cannot pass 1
    s = f"{x * K:.{n}f}"
    return s[1:] if s.startswith("0.") else s


def f(x, n=2):
    return f"{x * K:,.{n}f}"


v, s, spec, nam, runs, words, neigh = wide("variance"), wide("summary"), T("spectrum"), T("naming"), T("runs"), T("words"), T("neighbours")
acq = T("acquisition")
core = words[words.role == "core"]
A, R = "log2", "level"
sp = {k: spec[spec.scale == k].sort_values("component").reset_index(drop=True) for k in (A, R)}
conf = {k: nam[(nam.scale == k) & nam.confirmatory].iloc[0] for k in (A, R)}
side = nam[(nam.side == "learner") & (nam.component <= 3)]
best = side.loc[side.groupby(["scale", "component"]).alignment.idxmax()].set_index(["scale", "component"])
two = lambda stat, n, fn=p, t=v: f"{fn(t.loc[stat, A], n)} {fn(t.loc[stat, R], n)}"
rms, one = s.loc["interaction_rms", A], s.loc["reliability_one_seed"]
bg = int((words.role == "background").sum())
base, full = int(core.copies.sum()), int(words[words.role != "holdout"].copies.sum())
rho = core[["length", "n_neighbours"]].corr(method="spearman").iloc[0, 1]

phrases = {
    "Method: words": [f"{len(words[words.role != 'background']) * K:,.0f} words of the d-ELP", f"supplemented with {bg * K:,.0f} background", f"{len(core) * K:,.0f} are the core words"],
    "Method: withheld words": [f"accuracy of {p(runs.holdout_accuracy.min(), 2)} to {p(runs.holdout_accuracy.max(), 2)}"],
    "Method: exposure": [f"about {(1 - base / full) * 100 * K:.0f}% less often", f"gives {base * K:,.0f} presentations", f"and {full * K:,.0f} with the background"],
    "Method: lapses": [f"{acq.forgotten.mean() * 100 * K:.2f}% of cases"],
    "Method: OPC of pint and mint": [f"has an OPC of {f(core.set_index('word').opc['pint'])}", f"has one of {f(core.set_index('word').opc['mint'])}"],
    "Table 1: passes": [f"{2**24 / base * K:.0f} 48", f"{2**24 / full * K:.0f} 48"],
    "RQ1: shares": [f"accounted for {s.loc['share_beta', A] * 100 * K:.1f}% of the variance in mean", f"rate of acquisition for {s.loc['share_alpha', A] * 100 * K:.1f}%", f"interaction for {s.loc['share_h', A] * 100 * K:.1f}%", f"share of {s.loc['share_h', R] * 100 * K:.1f}%"],
    "RQ1: reliability": [f"was {p(v.loc['reliability', A], 3)} for the acquisition point and {p(v.loc['reliability', R], 3)}"],
    "RQ1: practical size": [f"was {f(rms)} doublings", f"about {(2 ** (rms * K) - 1) * 100:.0f}% more", f"about {(1 - 2 ** (-rms * K)) * 100:.0f}% fewer", f"only {p(one[A], 2)} for the acquisition point and {p(one[R], 2)}"],
    "Table 2: shares": [f"(learner main effect) {p(s.loc['share_alpha', A], 3)}", f"(word main effect) {two('share_beta', 3, t=s)}", f"Learner-by-word interaction {two('share_h', 3, t=s)}"],
    "Table 2: sums of squares": [f"Interaction sum of squares {f(v.loc['sum_squares_h', A], 0)} {f(v.loc['sum_squares_h', R])}", "(95th percentile) " + " ".join(f"{f(v.loc['sum_squares_null_mean', k])} ({f(v.loc['sum_squares_null_p95', k])})" for k in (A, R))],
    "Table 2: the rest": [f"Reliability of the interaction {two('reliability', 3)}", f"(conventional test) {two('f_interaction', 2, f)}", f"apart, p {two('stack_split_p', 2)}", f"on one word {two('sigma_word', 3, f)}", f"interaction effect {two('interaction_rms', 3, f, s)}", f"run per learner {two('reliability_one_seed', 2, t=s)}"],
    "RQ2: three dimensions": [f"accounted for {sp[A].variance_share[:3].sum() * 100 * K:.1f}% of the systematic", f"and {sp[R].variance_share[:3].sum() * 100 * K:.1f}% for the relative", f"coefficients of {p(min(sp[k].stability_word[:3].min() for k in sp), 2)} to {p(max(sp[k].stability_word[:3].max() for k in sp), 2)}", f"halves ({p(max(sp[k].stability_word[3:].max() for k in sp), 2)} or less)"],
    "RQ2: design factors": [f"({f(s.loc['design_overlap', A])} and {f(s.loc['design_overlap', R])} on an index", f"( r = {p(sp[A].align_beta[0], 2)} and {p(sp[A].align_beta[1], 2)})"],
    "Table 3": [
        f"{c} {f(sp[k].singular_value[c - 1], n)} ({f(sp[k].null_p95[c - 1], n)}) {p(sp[k].variance_share[c - 1], 3)} {p(sp[k].stability_word[c - 1], 2)} "
        + {"background_words": "Breadth of exposure", "encoder_layers": "Encoder depth", "decoder_layers": "Decoder depth"}[best.feature[k, c]]
        + f" ({p(best.alignment[k, c], 2)})"
        for k, n in ((A, 1), (R, 2)) for c in (1, 2, 3)
    ],
    "RQ3: consistency": [f"first dimension was {p(conf[A].alignment, 2)}", f"accounted for {conf[A].alignment ** 2 * 100 * K:.0f}% of the variance in those", f"partialled out ({p(conf[A].alignment_beyond_main, 2)})", f"relative acquisition point ({p(conf[R].alignment, 2)})", f"(.81) {p(conf[A].alignment, 3)}", f"(1.00) {p(conf[R].alignment, 3)}"],
    "RQ3: breadth of exposure": [f"(r = {p(s.loc['contrast_r_background_words', A], 2)} and {p(s.loc['contrast_r_background_words', R], 2)}", f"amounted to {f(s.loc['contrast_top_background_words', A])} doublings, or about {(2 ** (s.loc['contrast_top_background_words', A] * K) - 1) * 100:.0f}% more"],
    "RQ3: neighbors": [f"The {s.loc['shift_words_first', A] * K:.0f} core words", f"by {f(-s.loc['shift_first', A])} doublings", f"Among the {s.loc['shift_words_tested', A] * K:,.0f} words", f"({f(s.loc['shift_slope', A])} doublings per unit"],
    "RQ3: length and density": [f"(ρ = −{p(-rho, 2)})"],
}
#: Statements that carry no value to rebuild: each must be true of the tables.
rules = {
    "384 runs, all ended, every core word read at least once": len(runs) == 384 and (runs.status == "ended").all() and acq.first_correct.notna().all(),
    "each kept dimension at least four times its 95th percentile": all((sp[k].singular_value[:3] / sp[k].null_p95[:3] >= 4).all() for k in sp),
    "the four others are larger than chance": all((sp[k].singular_value[3:] > sp[k].null_p95[3:]).all() for k in sp),
    "|r| with word difficulty at most .03, relative": sp[R].align_beta[:3].round(2).max() <= 0.03,
    "OPC p = .001 (chance) and p < .001 (families)": round(conf[A].alignment_p, 3) == 0.001 and conf[A].shuffle_p < 0.001,
    "neighbor slope p < .001 on both measures, same sign": (s.loc["shift_slope_p", [A, R]] < 0.001).all() and (s.loc["shift_slope", [A, R]] > 0).all(),
    "length, density above OPC (acquisition point); frequency above OPC (relative)": min(s.loc["space_cosine_length", A], s.loc["space_cosine_n_neighbours", A]) > s.loc["space_cosine_opc", A] and s.loc["space_cosine_log_freq", R] > s.loc["space_cosine_opc", R],
}

found = missing = 0
for where, items in phrases.items():
    for phrase in items:
        ok = phrase in text
        found, missing = found + ok, missing + (not ok)
        if ok == (K != 1):
            print(f"{'STILL FOUND' if ok else 'MISSING'}  {where}: {phrase!r}")
print(f"{found} phrases found, {missing} missing, of {found + missing}")
if K == 1:
    for rule, ok in rules.items():
        print("TRUE " if ok else "FALSE", rule)
