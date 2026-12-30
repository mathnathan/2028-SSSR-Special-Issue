"""The `numbers` step: every number in the text of the article and its supplements, computed again.

The numbers in the numbered tables are the business of `study/tables.py` and are not repeated.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd

from study import StudyError, files, interaction
from study.dimensions import KEPT, load_dimensions
from study.files import MEASURES
from study.schedule import training_list
from study.settings import Settings
from study.tables import count, decimal, p_value, share

RAW, RELATIVE = MEASURES
Form = Callable[[float], str]


def _share(places: int = 2) -> Form:
    return lambda value: share(value, places)


def _decimal(places: int = 2) -> Form:
    return lambda value: decimal(value, places)


def _percent(places: int = 0) -> Form:
    return lambda value: f"{100 * value:.{places}f}%"


def _million(places: int) -> Form:
    return lambda value: f"{value / 1e6:.{places}f} million"


def _in_words(words: str, low: float, high: float) -> Form:
    """For a number that the paper gives in words: they hold from `low` to `high`."""
    return lambda value: words if low <= value <= high else decimal(value, 3)


def _yes(value: float) -> str:
    return "yes" if value else "no"


class Numbers(list):
    def add(self, where: str, statement: str, paper: str, value: float, form: Form) -> None:
        shown = form(value)
        self.append((where, statement, paper, shown, float(value), paper == shown))


def _words_and_training(add: Callable, settings: Settings) -> None:
    words = files.word_list(settings)
    core = words[words["role"] == "core"].set_index("word")
    role = words["role"].value_counts()
    family = {name: set(rows["morphological_family"]) for name, rows in words.groupby("role")}
    text = "Method"
    add(text, "words taken from the d-ELP", "6,809", role["core"] + role["withheld"], count)
    add(text, "withheld words", "500", role["withheld"], count)
    add(text, "core words", "6,309", role["core"], count)
    add(text, "background words", "4,174", role["background"], count)
    add(text, "OPC of pint", "1.75", core.loc["pint", "opc"], _decimal())
    add(text, "OPC of mint", "1.38", core.loc["mint", "opc"], _decimal())
    one_pass = {
        bool(learner.background_words): int(training_list(settings, learner)[1].sum())
        for learner in settings.learners
    }
    total = settings.training.presentations
    where = "Method; Note to Table 1; Supplement S1.4"
    add(where, "presentations per training run", "16,777,216", total, count)
    add(where, "presentations in one pass, core words alone", "22,009", one_pass[False], count)
    add(
        where,
        "presentations in one pass, with background words",
        "28,268",
        one_pass[True],
        count,
    )
    add(where, "passes, core words alone", "762", total / one_pass[False], count)
    add(where, "passes, with background words", "594", total / one_pass[True], count)
    less = 1 - one_pass[False] / one_pass[True]
    add(where, "each core word met less often with background words", "22%", less, _percent())
    trained = words[words["role"] != "withheld"]["appearances_in_one_pass"]
    add(where, "fewest appearances in the list", "1", trained.min(), count)
    add(where, "most appearances in the list", "15", trained.max(), count)

    weights = files.read_csv(settings.folders.training_runs)
    where = "Supplement S1.1"
    add(
        where,
        "fewest connection weights",
        "1.79 million",
        weights["connection_weights"].min(),
        _million(2),
    )
    add(
        where,
        "most connection weights",
        "2.71 million",
        weights["connection_weights"].max(),
        _million(2),
    )
    add(
        where,
        "weights never trained",
        "0.63 million",
        weights["connection_weights_never_trained"].max(),
        _million(2),
    )

    n_families = len(family["core"])
    where = "Supplement S1.3"
    add(where, "morphological families, core words", "4,189", n_families, count)
    both = len(family["core"] | family["background"])
    add(where, "morphological families, with background words", "8,363", both, count)
    shared = len(family["core"] & family["background"])
    add("Method", "background words that share a family with a core word", "0", shared, count)

    selection = pd.read_json(settings.folders.word_selection, typ="series")
    where = "Method; Supplements S1.2 and S1.5"
    add(where, "words in the dictionary", "115,552", selection["dictionary_words"], count)
    add(where, "words of the d-ELP", "9,961", selection["d_elp_words"], count)
    british = selection["british_spellings"]
    for name, paper in (("background", "13"), ("core", "8"), ("withheld", "1")):
        add("Supplement S1.3", f"British spellings, {name} words", paper, british[name], count)

    where = "Supplement S1.5"
    add(where, "mean OPC", "1.39", core["opc"].mean(), _decimal())
    add(where, "standard deviation of OPC", "0.50", core["opc"].std(), _decimal())
    rho = core[list(files.CHARACTERISTICS)].corr(method="spearman")
    for a, b, paper in (
        ("length_letters", "neighborhood_density", "−.81"),
        ("opc", "neighborhood_density", ".20"),
        ("opc", "frequency_log10_per_million_plus_1", ".07"),
        ("opc", "length_letters", "−.18"),
    ):
        names = f"{files.CHARACTERISTICS[a]} and {files.CHARACTERISTICS[b]}"
        add(where, f"rank correlation, {names}", paper, rho.loc[a, b], _share())


def _records(add: Callable, settings: Settings) -> None:
    runs = files.read_statistics(settings, "training_runs")
    found = files.read_statistics(settings, "testing_records").set_index("statistic")["value"]
    withheld = runs["withheld_accuracy"]
    where = "Method; Supplement S3.6"
    add(where, "withheld words read correctly, lowest run", ".76", withheld.min(), _share())
    add(where, "withheld words read correctly, highest run", ".83", withheld.max(), _share())
    words = files.word_list(settings)
    core_families = set(words.loc[words["role"] == "core", "morphological_family"])
    related = words.loc[words["role"] == "withheld", "morphological_family"].isin(core_families)
    add("Supplement S3.6", "withheld words with a core relative", "286", related.sum(), count)

    misread = found["share_misread_later"]
    add("Method", "words later read incorrectly at least once", "99.99%", misread, _percent(2))
    where = "Supplement S3.3"
    spacing = 2 ** (1 / settings.testing.per_doubling) - 1
    form = _in_words("about half a percent", 0.004, 0.006)
    add(where, "training between testing occasions", "about half a percent", spacing, form)
    shift = found["every_second_occasion_rms_shift"]
    add(where, "shift with every second occasion, doublings", "0.05", shift, _decimal())
    part = found["every_second_occasion_share_of_variance"]
    add(where, "its mean square beside the variance among runs", "3.1%", part, _percent(1))
    where = "Supplement S3.4"
    add(where, "training runs", "384", len(runs), count)
    last = runs["last_core_word_first_read"].max()
    add(where, "last first correct reading, presentations", "14.3 million", last, _million(1))
    add(where, "words never read correctly", "0", found["never_read_correctly"], count)
    add(where, "acquisition points", "2,422,656", found["acquisition_points"], count)
    add(where, "words never misread later", "141", found["never_misread_later"], count)
    add(where, "median changes", "91", found["changes_median"], count)
    add(where, "changes, 5th percentile", "21", found["changes_5th_percentile"], count)
    add(where, "changes, 95th percentile", "227", found["changes_95th_percentile"], count)

    table = files.read_statistics(settings, "definitions").set_index("definition")
    after, ours = table.iloc[-1], table.iloc[0]
    first = table[table.index.str.contains("first (?:correct|three)", case=False)]
    late = "shift_from_one_late_misreading"
    all_runs, one_run = "acquisition_point_reliability", "acquisition_point_reliability_one_run"
    where = "Supplement S3.5"
    add(where, "definitions compared", "5", len(table), count)
    add(where, "no value, after the last misreading", "190", after["missing_values"], count)
    missing = after["runs_with_a_missing_value"]
    add(where, "runs with such a word", "116", missing, count)
    add(where, "shift, after the last misreading", "7.5", after[late], _decimal(1))
    add(where, "shift, the article's definition", ".008", ours[late], _share(3))
    add(where, "lowest reliability", ".83", table[all_runs].min(), _share())
    add(where, "highest reliability", ".97", table[all_runs].max(), _share())
    add(where, "one run, the article's definition", ".43", ours[one_run], _share())
    add(where, "one run, first readings, lowest", ".22", first[one_run].min(), _share())
    add(where, "one run, first readings, highest", ".28", first[one_run].max(), _share())
    add(where, "one run, after the last misreading", ".09", after[one_run], _share())


def _reliability(add: Callable, settings: Settings) -> None:
    found = interaction.load_statistics(settings, "interaction")
    raw, relative = found[RAW], found[RELATIVE]
    where = "Abstract; Results, RQ1"
    add(where, "variance, word difficulty", "97.8%", raw["share_word"], _percent(1))
    add(where, "variance, rate of acquisition", "0.5%", raw["share_learner"], _percent(1))
    add(where, "variance, interaction", "1.7%", raw["share_interaction"], _percent(1))
    share_relative = relative["share_interaction"]
    add(where, "variance, interaction, relative", "1.0%", share_relative, _percent(1))
    where = "Results, RQ1; Supplement S4.7"
    add("Abstract", "reliability of the interaction", ".97", raw["reliability"], _share())
    add(where, "reliability", ".973", raw["reliability"], _share(3))
    add(where, "reliability, relative", ".951", relative["reliability"], _share(3))
    first = "reliability_first_half_of_the_runs"
    add("Supplement S4.7", "reliability, first 24 runs", ".947", raw[first], _share(3))
    add("Supplement S4.7", "the same, relative", ".905", relative[first], _share(3))
    where = "Results, RQ1; Discussion"
    typical = raw["interaction_effect_rms"]
    add(where, "typical interaction effect, doublings", "0.25", typical, _decimal())
    add(where, "more presentations", "19%", 2**typical - 1, _percent())
    add(where, "fewer presentations", "16%", 1 - 2**-typical, _percent())
    add(where, "reliability with one run", ".43", raw["reliability_one_run"], _share())
    add(where, "the same, relative", ".29", relative["reliability_one_run"], _share())
    larger = raw["sd_one_run_one_word"] > typical
    add(where, "chance in one run is larger than the typical effect", "yes", larger, _yes)

    where = "Supplement S6.1"
    for name, one, paper in (("", raw, "36.99"), (", relative", relative, "20.49")):
        add(where, f"F{name}", paper, one["f"], _decimal())
        add(where, f"F{name}, its p", "< .001", one["f_p"], p_value)
        add(where, f"F{name}, first df", "44,156", one["df_interaction"], count)
        add(where, f"F{name}, second df", "2,371,808", one["df_residual"], count)

    groups = files.read_statistics(settings, "groups_of_runs")
    together = groups[groups["learner"] == "all"].set_index("measure")
    alone = groups[groups["learner"] != "all"]
    where = "Supplement S2.3"
    for measure, paper in ((RAW, "28%"), (RELATIVE, "26%")):
        row, label = together.loc[measure], MEASURES[measure].lower()
        add(
            where,
            f"groups apart against random halves, {label}",
            "1.03",
            row["ratio"],
            _decimal(),
        )
        add(where, f"random divisions reaching it, {label}", paper, row["p"], _percent())
    add(where, "comparisons for single learners", "16", len(alone), count)
    add(where, "of these, below .05", "1", (alone["p"] < 0.05).sum(), count)
    lowest = alone.loc[alone["p"].idxmin()]
    add(where, "the lowest p", ".045", lowest["p"], p_value)
    here = lowest["learner"] == "e4d4b" and lowest["measure"] == RELATIVE
    add(where, "it is that of e4d4b, relative acquisition point", "yes", here, _yes)


def _dimensions(add: Callable, settings: Settings) -> None:
    tables = {measure: load_dimensions(settings, measure) for measure in MEASURES}
    both = pd.concat(tables)
    rank = both.index.get_level_values(1)
    kept, others = both[rank <= KEPT], both[rank > KEPT]
    agreement = "agreement_of_word_scores"
    systematic = {
        m: one["share_of_systematic_variance"].loc[:KEPT].sum() for m, one in tables.items()
    }
    where = "Results, RQ2; Supplement S4.3"
    ratio = (kept["size"] / kept["chance_95th_percentile"]).min()
    add(where, "each kept is four times its chance percentile", "yes", ratio >= 4, _yes)
    add(where, "agreement between halves, kept, lowest", ".90", kept[agreement].min(), _share())
    add(where, "agreement between halves, kept, highest", ".98", kept[agreement].max(), _share())
    add(
        where,
        "agreement between halves, others, highest",
        ".56",
        others[agreement].max(),
        _share(),
    )
    add(
        where,
        "the others are larger than chance",
        "yes",
        others["larger_than_chance"].all(),
        _yes,
    )
    add(where, "systematic variance of the three", "97.6%", systematic[RAW], _percent(1))
    add(where, "the same, relative", "96.6%", systematic[RELATIVE], _percent(1))
    for value in systematic.values():
        form = _in_words("about 97%", 0.96, 0.98)
        add("Abstract", "systematic variance of the three", "about 97%", value, form)
    factors = files.read_statistics(settings, "correlations_with_factors")
    r = factors.set_index(["measure", "dimension", "factor"])["r"]
    for measure, k, factor, paper in (
        (RELATIVE, 1, "background_words", "1.00"),
        (RELATIVE, 2, "encoder_layers", ".96"),
        (RELATIVE, 3, "decoder_layers", ".96"),
        (RAW, 1, "background_words", ".81"),
        (RAW, 2, "encoder_layers", ".78"),
        (RAW, 3, "decoder_layers", ".95"),
    ):
        name = f"{MEASURES[measure]}: dimension {k} and {factor}"
        add("Results, RQ2", name, paper, r[measure, k, factor], _share())
    difficulty = "r_with_word_difficulty"
    raw, relative = tables[RAW], tables[RELATIVE]
    where = "Results, RQ2"
    add(where, "|r| with word difficulty, dimension 1", ".64", raw.loc[1, difficulty], _share())
    add(where, "|r| with word difficulty, dimension 2", ".44", raw.loc[2, difficulty], _share())
    largest = relative.loc[:KEPT, difficulty].max()
    add(where, "the largest, relative acquisition point", ".03", largest, _share())
    for k, paper in ((3, ".88"), (1, ".64"), (2, ".57")):
        value = raw.loc[k, "agreement_with_other_measure"]
        add("Supplement S6.2", f"dimension {k} on the two measures", paper, value, _share())

    found = interaction.load_statistics(settings, "interpretation")
    where = "Results, RQ2; Supplement S6.3"
    for measure, match, best in ((RAW, "2.94", "2.38"), (RELATIVE, "2.99", "2.28")):
        one, label = found[measure], MEASURES[measure].lower()
        add(where, f"match with the design, {label}", match, one["design_match"], _decimal())
        other = one["design_match_best_other"]
        add(where, f"best of the other assignments, {label}", best, other, _decimal())
        mean = one["design_match_mean_of_assignments"]
        add(where, f"mean of all assignments, {label}", "1.29", mean, _decimal())
        reaching = one["design_match_assignments_reaching"]
        add(where, f"assignments reaching it, {label}", "48", reaching, count)
        add(where, f"p, {label}", ".001", one["design_match_p"], p_value)
        add(where, f"assignments, {label}", "40,320", one["design_match_assignments"], count)
    table = files.read_statistics(settings, "contrasts").set_index(["measure", "contrast"])
    single = ["background_words", "encoder_layers", "decoder_layers"]
    where = "Supplement S6.3"
    for measure, total, reliability in ((RAW, "95%", ".81"), (RELATIVE, "94%", ".71")):
        one, label = table.loc[measure], MEASURES[measure].lower()
        three = one.loc[single, "share_of_sum_of_squares"].sum()
        add(where, f"the three factors' contrasts, {label}", total, three, _percent())
        value = one.loc["encoder_layers x decoder_layers", "reliability"]
        add(where, f"reliability, encoder by decoder, {label}", reliability, value, _share())


def _consistency(add: Callable, settings: Settings) -> None:
    tests = files.read_statistics(settings, "correlations_with_words")
    ours = tests[tests["confirmatory"]].set_index("measure")
    raw, relative = ours.loc[RAW], ours.loc[RELATIVE]
    where = "Abstract; Results, RQ3"
    add(where, "OPC and dimension 1", ".25", raw["r"], _share())
    add(where, "variance accounted for", "6%", raw["r"] ** 2, _percent())
    add(where, "p, chance tables", ".001", raw["p_chance_tables"], p_value)
    add(where, "p, permuted families", "< .001", raw["p_families"], p_value)
    add(where, "word difficulty partialled out", ".12", raw["partial_r"], _share())
    add(where, "relative acquisition point", ".10", relative["r"], _share())

    # Supplement S6.4: a characteristic that nobody named beforehand must do better than the
    # largest of all such correlations in each permutation.
    rest = tests[~tests["confirmatory"] & (tests["dimension"] <= KEPT)]
    passed = rest[(rest["p_chance_tables"] <= 0.05) & (rest["p_families_largest"] <= 0.05)]
    pairs = [
        set(zip(p["dimension"], p["characteristic"], strict=True))
        for _, p in passed.groupby("measure")
    ]
    twice = len(set.intersection(*pairs)) if len(pairs) == len(MEASURES) else 0
    add(
        "Supplement S6.4",
        "exploratory correlations passing on both measures",
        "0",
        twice,
        count,
    )

    found = interaction.load_statistics(settings, "interpretation")
    raw, relative = found[RAW], found[RELATIVE]
    where = "Results, RQ3; Supplements S6.5 and S6.6"
    add(where, "exposure contrast and OPC", ".17", raw["contrast_r_with_opc"], _share())
    add(where, "the same, relative", ".10", relative["contrast_r_with_opc"], _share())
    quarter = raw["contrast_least_consistent_quarter"]
    add(where, "least consistent quarter, doublings", "0.11", quarter, _decimal())
    add(where, "the same in presentations", "8%", 2**quarter - 1, _percent())
    add(where, "words that gained a neighbor", "1,784", raw["gained_neighbor"], count)
    add(where, "words that gained their first", "261", raw["gained_first_neighbor"], count)
    earlier = -raw["contrast_first_neighbor"]
    add(where, "how much earlier these were, doublings", "0.08", earlier, _decimal())
    add(where, "words that gained more", "1,523", raw["gained_more_neighbors"], count)
    add(where, "slope on the change in OPC", "0.17", raw["slope"], _decimal())
    add(where, "p of the slope", "< .001", raw["slope_p"], p_value)
    add(where, "p of the slope, relative", "< .001", relative["slope_p"], p_value)
    same = min(relative["slope"], raw["slope_held_constant"], relative["slope_held_constant"]) > 0
    add(where, "positive on both measures, and with three held constant", "yes", same, _yes)
    density, opc = raw["multiple_r_neighborhood_density"], raw["multiple_r_opc"]
    closer = min(raw["multiple_r_length_letters"], density) > opc
    add("Results, RQ3", "length and density closer than OPC", "yes", closer, _yes)
    closer = relative["multiple_r_frequency_log10_per_million_plus_1"] > relative["multiple_r_opc"]
    add("Results, RQ3", "frequency closer than OPC, relative", "yes", closer, _yes)


def _simulated(add: Callable, settings: Settings) -> None:
    table = files.read_statistics(settings, "simulations")
    value = table.set_index(["kind", "measure", "statistic"])["value"]

    def over(kind: str, statistic: str, which: range, measures=(RAW, RELATIVE)) -> list[float]:
        return [value[kind, m, f"{statistic}_{k}_median"] for m in measures for k in which]

    where = "Supplement S5.2"
    kinds = table["kind"].drop_duplicates()
    add(where, "kinds of data", "6", len(kinds), count)
    for kind in kinds:
        paper = "200" if kind == "no_interaction" else "100"
        add(where, f"data sets, {kind}", paper, value[kind, RAW, "data_sets"], count)
    where = "Supplement S5.3"
    none, larger = "no_interaction", "share_with_a_dimension_larger_than_chance"
    add(where, "a dimension where there is none", "3.5%", value[none, RAW, larger], _percent(1))
    add(where, "the same, relative", "4.5%", value[none, RELATIVE, larger], _percent(1))
    three, halves = "three_dimensions", "agreement_between_halves"
    recovered = min(over(three, "agreement_with_built_in", range(1, 4), (RAW,)))
    add(where, "agreement with the three built in, lowest", ".98", recovered, _share())
    more = min(value[three, m, "share_with_more_than_built_in"] for m in MEASURES)
    add(where, "data sets with an additional dimension", "100%", more, _percent())
    extra = max(over(three, halves, range(4, 8)))
    add(where, "agreement of additional dimensions, highest", ".15", extra, _share())
    built_in = min(over(three, halves, range(1, 4)))
    add(where, "agreement of the three built in, lowest", ".90", built_in, _share())
    small = over("six_dimensions", halves, range(4, 7))
    add(where, "fourth to sixth built in, lowest", ".32", min(small), _share())
    add(where, "fourth to sixth built in, highest", ".54", max(small), _share())
    trained = [load_dimensions(settings, m) for m in MEASURES]
    theirs = pd.concat([one.loc[4:6, "agreement_of_word_scores"] for one in trained])
    add(where, "fourth to sixth, trained learners, lowest", ".29", theirs.min(), _share())
    add(where, "fourth to sixth, trained learners, highest", ".56", theirs.max(), _share())
    left = max(1 - one["share_of_systematic_variance"].loc[:KEPT].sum() for one in trained)
    add(where, "the last four hold less than 4% together", "yes", left < 0.04, _yes)
    where, unrelated = "Supplement S5.4", "correlation_0.0"
    high = value[unrelated, RAW, "r_with_opc_95th_percentile"]
    add(where, "no correlation built in, 95th percentile", ".01", high, _share())
    partial = value[unrelated, RAW, "partial_r_with_opc_median"]
    add(where, "the same, word difficulty partialled out", ".15", partial, _share())
    ranks = value[unrelated, RELATIVE, "r_with_opc_median"]
    add(where, "the same, relative acquisition point", ".11", ranks, _share())
    passing = value[unrelated, RELATIVE, "share_passing_every_test"]
    add(where, "the last passed every test", "100%", passing, _percent())


def _exploratory(add: Callable, settings: Settings) -> None:
    table = files.read_statistics(settings, "exploratory")
    found = table.set_index(["analysis", "target", "statistic"])["value"]
    about = files.read_statistics(settings, "characteristics").set_index("characteristic")
    dimension = [f"dimension {k}" for k in range(1, KEPT + 1)]
    where = "Results, RQ3; Supplement S7"
    add(where, "word characteristics", "172", len(about), count)
    form = _in_words("about 2,350", 2300, 2400)
    for name in ("Imageability", "Fam_Glasgow"):
        rated = about.loc[name, "words_with_a_value"]
        add("Supplement S7.2", f"words with a value of {name}", "about 2,350", rated, form)
    main, difficulty = f"variance explained, {RELATIVE}", "word difficulty"
    where = "Supplement S7.4"
    of_difficulty = found[main, difficulty, "flexible"]
    add(where, "explained, word difficulty", ".82", of_difficulty, _share())
    form = _in_words("about four fifths", 0.77, 0.83)
    add("Results, RQ3", "explained, word difficulty", "about four fifths", of_difficulty, form)
    for name, paper in zip(dimension, (".30", ".16", ".19"), strict=True):
        add(where, f"explained, {name}", paper, found[main, name, "flexible"], _share())
    lowest = min(found[main, difficulty, method] for method in ("linear", "flexible"))
    add("Supplement S7.3", "word difficulty, at least .60", "yes", lowest >= 0.6, _yes)
    random = "variance explained, random numbers"
    nothing = max(found[random, "random numbers", method] for method in ("linear", "flexible"))
    add("Supplement S7.3", "random numbers, nothing explained", "yes", nothing <= 0, _yes)
    for name, paper in zip([*dimension, difficulty], (".25", ".14", ".15", ".67"), strict=True):
        r = about[f"r_{RELATIVE}_{name}".replace(" ", "_")].abs()
        add(
            where,
            f"largest single correlation, {name} ({r.idxmax()})",
            paper,
            r.max(),
            _share(),
        )
    lost = table[table["analysis"] == "variance lost without a group"]
    for name, paper in zip(dimension, (".050", ".017", ".025"), strict=True):
        rows = lost[lost["target"] == name].set_index("statistic")["value"]
        add(where, f"lost without {rows.idxmax()}, {name}", paper, rows.max(), _share(3))
        meaning = rows["Meaning and ratings by people"] <= 0
        add(where, f"ratings of meaning not missed, {name}", "yes", meaning, _yes)

    where, parts = "Supplement S7.5", "consistency of parts of words"
    add(where, "words with norms", "6,165", found[parts, "all", "words"], count)
    for name, unit, paper in (
        ("dimension 1", "vowel", ".19"),
        ("dimension 1", "whole word", ".11"),
        ("dimension 3", "rime", ".15"),
        ("dimension 3", "whole word", ".06"),
    ):
        add(where, f"|r|, {name}, {unit}", paper, abs(found[parts, name, unit]), _share())
    where, similar = "Results, RQ3; Supplement S7.6", "similar words"
    for name, families, closest in zip(
        dimension, (".51", ".45", ".45"), (".48", ".38", ".40"), strict=True
    ):
        value = found[similar, name, "within families"]
        add(where, f"intraclass correlation, {name}", families, value, _share())
        value = found[similar, name, "ten most similar words"]
        add(where, f"r with the ten most similar words, {name}", closest, value, _share())
    value = found[similar, "dimension 1", "families exchanged at random"]
    add(where, "the same, families exchanged", ".02", value, _share())

    where, design = "Supplement S7.7", "contrasts of the design"
    total = found[design, "all", "share of the interaction explained"]
    add(where, "share of the interaction explained", ".24", total, _share())
    systematic = found[design, "all", "share of its systematic part"]
    form, words = _in_words("about a quarter", 0.22, 0.28), "about a quarter"
    add("Abstract; Results, RQ3", "of the systematic interaction", words, systematic, form)
    factors = list(settings.factors())
    for name, values, ranks in zip(
        factors, (".30", ".18", ".18"), (".34", ".19", ".18"), strict=True
    ):
        add(where, f"explained, {name}", values, found[design, name, "flexible"], _share())
        add(where, f"explained, {name}, ranks", ranks, found[design, name, "ranks"], _share())

    where, two = "Supplement S7.8", "two parts of the acquisition point"
    value = found[two, "all", "mean later misreading"]
    add(where, "later misreading, doublings", "1.4", value, _decimal(1))
    value = found[two, "all", "r between the parts, all records"]
    add(where, "r between the parts, all records", ".18", value, _share())
    both = [f"{part}, reliability" for part in ("first correct reading", "later misreading")]
    lowest = min(found[two, name, one] for name in factors for one in both)
    add(where, "reliability, lowest", ".91", lowest, _share())
    for name, paper in zip(factors, (".06", "−.31", "−.34"), strict=True):
        add(
            where,
            f"r between the parts, {name}",
            paper,
            found[two, name, "r between the parts"],
            _share(),
        )
    for name, part, paper in (
        ("background_words", "first correct reading", ".48"),
        ("background_words", "later misreading", ".10"),
        ("encoder_layers", "later misreading", ".33"),
        ("encoder_layers", "first correct reading", ".22"),
    ):
        value = found[two, name, f"{part}, flexible"]
        add(where, f"explained, {part}, {name}", paper, value, _share())


def run(settings: Settings) -> None:
    if settings.word_sample is not None:
        raise StudyError("the paper's numbers belong to settings/study.yaml, not to these settings")
    numbers = Numbers()
    for part in (
        _words_and_training, _records, _reliability, _dimensions, _consistency, _simulated,
        _exploratory,
    ):  # fmt: skip
        part(numbers.add, settings)
    columns = ["where", "statement", "in_the_paper", "computed", "unrounded", "agrees"]
    table = pd.DataFrame(numbers, columns=columns)
    files.write_csv(table, settings.folders.results / "numbers.csv")
    wrong = table[~table["agrees"]]
    print(f"  {len(table) - len(wrong)} of {len(table)} numbers agree with the paper")
    if len(wrong):
        print(wrong.to_string(index=False))
