"""The `tables` step: every table of the article and its supplement, as it is printed.

Nothing is estimated here. Each function reads what the earlier steps wrote and puts it into
the form of the printed table.
"""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from study import dimensions, files, interaction
from study.characteristics import GROUPS
from study.dimensions import KEPT
from study.files import CHARACTERISTICS, MEASURES
from study.settings import FACTORS, Settings
from study.schedule import testing_occasions as occasions_of
from study.schedule import training_list

_NOT_KEPT = {
    "not_alphabetic": "not written in letters alone",
    "no_pronunciation": "no pronunciation in the model's dictionary",
    "unknown_phoneme": "a phoneme the model does not have",
    "too_long": "too long for the model",
    "several_pronunciations": "more than one pronunciation in the dictionary",
    "no_frequency": "no frequency in SUBTLEX-US",
    "no_opc": "no orthographic neighbor, so that OPC is undefined",
}
_BACKGROUND_NOT_KEPT = {
    "not_in_pool": "not in the model's dictionary",
    "several_pronunciations": "more than one pronunciation in the dictionary",
    "core_source_word": "itself a word of the d-ELP",
    "form_of_core_source_word": "an inflected form of a d-ELP word",
    "not_lowercase_in_frequency_source": "not written in lower case in SUBTLEX-US (mostly names)",
    "name_or_interjection": "most often a name, an interjection, or a foreign word in the books",
    "not_in_morphology_source": "not in the English Lexicon Project",
    "root_of_core_source_word": "shares a root with a d-ELP word",
    "family_already_listed": "shares its roots with a more frequent word already kept",
}
_EXAMPLES = {
    "Length": "Letters, phonemes, syllables",
    "Frequency and exposure": "Frequency in films and television, in adult and children’s books, "
    "and by school grade; number of films and programs in which a word occurs",
    "Orthographic similarity and letter patterns": "Neighborhood density, mean distance to the 20 "
    "closest words in spelling, frequency of two-letter and three-letter sequences",
    "Phonological similarity and sound patterns": "Phonological neighbors, mean distance to the "
    "20 closest words in sound, first phoneme, position of stress, consonant clusters",
    "Spelling–sound consistency": "OPC; consistency of the opening consonants, vowel, closing "
    "consonants, and rime, in both directions",
    "Morphology": "Number of morphemes, size of the morphological family, consistency between "
    "spelling and meaning",
    "Meaning and ratings by people": "Age of acquisition, concreteness, imageability, "
    "familiarity, number of meanings",
}


def count(value: float) -> str:
    return f"{int(round(value)):,}"


def decimal(value: float, places: int = 2) -> str:
    text = f"{value:,.{places}f}"
    if float(text.replace(",", "")) == 0.0:
        text = text.lstrip("-")
    return text.replace("-", "−")


def share(value: float, places: int = 2) -> str:
    """A number that cannot be larger than 1, without its leading zero."""
    return decimal(value, places).replace("0.", ".", 1) if abs(value) < 1 else decimal(value)


def p_value(value: float) -> str:
    text = share(value, 3)
    return "< .001" if text == ".000" else text


def _lower_first(text: str) -> str:
    return text[0].lower() + text[1:]


def _both(names: Sequence[str]) -> list[str]:
    return [f"{label}: {name}" for label in MEASURES.values() for name in names]


Table = tuple[Sequence[str], list[Sequence[str]]]


def learners(settings: Settings) -> Table:
    rows = []
    for learner in settings.learners:
        words, appearances = training_list(settings, learner)
        rows.append(
            (
                learner.name,
                str(learner.encoder_layers),
                str(learner.decoder_layers),
                count(learner.background_words),
                count(len(words)),
                count(settings.training.presentations),
                count(settings.training.presentations / appearances.sum()),
                str(settings.runs.per_learner),
            )
        )
    return (
        "Learner", "Encoder layers", "Decoder layers", "Background words", "Words trained",
        "Total presentations", "Passes through the list", "Training runs",
    ), rows  # fmt: skip


def division_of_variance(settings: Settings) -> Table:
    found = interaction.load_statistics(settings, "interaction")
    groups = files.read_statistics(settings, "groups_of_runs").set_index(["measure", "learner"])
    raw = "acquisition_point"

    def line(label, form) -> tuple[str, ...]:
        return (label, *(form(measure, found[measure]) for measure in MEASURES))

    return ("Quantity", *MEASURES.values()), [
        line("Overall rate of acquisition (learner main effect), share of variance",
             lambda _, s: share(s["share_learner"], 3)),
        line("Overall word difficulty (word main effect), share of variance",
             lambda _, s: share(s["share_word"], 3)),
        line("Learner-by-word interaction, share of variance",
             lambda _, s: share(s["share_interaction"], 3)),
        line("Interaction sum of squares",
             lambda m, s: decimal(s["sum_squares_interaction"], 0 if m == raw else 2)),
        line("Sum of squares from chance, mean (95th percentile)",
             lambda _, s: f"{decimal(s['sum_squares_chance_mean'])} "
             f"({decimal(s['sum_squares_chance_95th_percentile'])})"),
        line("Reliability of the interaction", lambda _, s: share(s["reliability"], 3)),
        line("F for the interaction (conventional test)", lambda _, s: decimal(s["f"])),
        line("Runs trained together against runs trained apart, p",
             lambda m, _: share(groups.loc[(m, "all"), "p"])),
        line("Standard deviation of one training run on one word",
             lambda _, s: decimal(s["sd_one_run_one_word"], 3)),
        line("Root-mean-square interaction effect",
             lambda _, s: decimal(s["interaction_effect_rms"], 3)),
        line("Reliability of the interaction; one training run per learner",
             lambda _, s: share(s["reliability_one_run"])),
    ]  # fmt: skip


def best_factor(settings: Settings, measure: str) -> dict[int, tuple[str, float]]:
    """For each dimension the design factor that its learner weights follow most closely."""
    table = files.read_statistics(settings, "correlations_with_factors")
    table = table[table["measure"] == measure].assign(size=lambda t: t["r"].abs())
    best = table.loc[table.groupby("dimension")["size"].idxmax()]
    return {row.dimension: (row.factor, row.size) for row in best.itertuples(name="Best")}


def three_dimensions(settings: Settings) -> Table:
    tests = files.read_statistics(settings, "correlations_with_words")
    rows = []
    for measure, label in MEASURES.items():
        places = 1 if measure == "acquisition_point" else 2
        factor = best_factor(settings, measure)
        confirmatory = tests[(tests["measure"] == measure) & tests["confirmatory"]]
        for k, row in dimensions.load_dimensions(settings, measure).iloc[:KEPT].iterrows():
            name, r = factor[k]
            size = decimal(row["size"], places)
            rows.append(
                (
                    label,
                    str(k),
                    f"{size} ({decimal(row['chance_95th_percentile'], places)})",
                    share(row["share_of_systematic_variance"], 3),
                    share(row["agreement_of_word_scores"]),
                    f"{FACTORS[name].replace('word ', '')} ({share(r)})",
                    share(abs(confirmatory["r"].iloc[0]), 3) if k == 1 else "",
                )
            )
    return (
        "Measure", "Dimension", "Size (95th percentile from chance alone)",
        "Share of systematic interaction variance", "Agreement between halves",
        "Design factor (r with learner weights)", "r of word scores with OPC",
    ), rows  # fmt: skip


def common_settings(settings: Settings) -> Table:
    network, training, runs = settings.network, settings.training, settings.runs
    together = runs.per_learner // runs.groups
    return ("Setting", "Value"), [
        ("Width of every layer (units)", count(network.width)),
        ("Attention heads in every layer", count(network.attention_heads)),
        ("Layers in the mixing component", count(network.mixing_layers)),
        ("Vectors in the embedding between print and sound", count(network.embedding_vectors)),
        ("Words read between two updates of the weights", count(training.words_per_update)),
        ("Presentations in a training run", count(training.presentations)),
        ("Learning rate at the start", f"{training.learning_rate_start:.4f}"),
        ("Learning rate at the end", f"{training.learning_rate_end:.4f}"),
        ("Presentations over which the learning rate fell",
         count(training.learning_rate_falls_over)),
        ("Training runs of each learner", count(runs.per_learner)),
        ("Groups in which a learner's runs were trained", f"{runs.groups} groups of {together}"),
    ]  # fmt: skip


def _selection(settings: Settings) -> dict:
    return json.loads(settings.folders.word_selection.read_text(encoding="utf-8"))


def word_selection(settings: Settings) -> Table:
    found = _selection(settings)
    lost = [
        (f"Not kept: {label}", count(found["not_kept"][reason]))
        for reason, label in _NOT_KEPT.items()
        if found["not_kept"][reason]
    ]
    return ("Step", "Words"), [
        ("Words in the d-ELP", count(found["d_elp_words"])),
        *lost,
        ("Words kept", count(found["words_kept"])),
        ("Withheld from training, drawn at random", count(found["withheld"])),
        ("Core words", count(found["core"])),
    ]


def background_selection(settings: Settings) -> Table:
    found = _selection(settings)["background"]
    return ("Step", "Word forms"), [
        ("Word forms in books for ages 7 to 9", count(found["word_forms"])),
        *(
            (f"Not kept: {label}", count(found["not_kept"][reason]))
            for reason, label in _BACKGROUND_NOT_KEPT.items()
        ),
        ("Background words", count(found["kept"])),
    ]


def presentations(settings: Settings) -> Table:
    words = files.word_list(settings)
    trained = words[words["role"] != "withheld"]
    by_role = trained.groupby(["appearances_in_one_pass", "role"]).size().unstack(fill_value=0)
    rows = []
    for n, row in by_role.iterrows():
        low, high = 2 ** (n - 0.5) - 2, 2 ** (n + 0.5) - 2
        frequency = f"Below {high:,.1f}" if low <= 0 else f"{low:,.1f} to {high:,.1f}"
        rows.append((str(n), frequency, count(row["core"]), count(row["background"])))
    one_pass = trained.groupby("role")["appearances_in_one_pass"].sum()
    rows.append(("Length of one pass", "", count(one_pass["core"]), count(one_pass["background"])))
    return (
        "Appearances in one pass", "Frequency per million", "Core words", "Background words",
    ), rows  # fmt: skip


def characteristics(settings: Settings) -> Table:
    core, names = files.core_table(settings), list(CHARACTERISTICS)
    ranks = core[names].corr(method="spearman")
    rows = []
    for i, name in enumerate(names):
        x = core[name]
        places = 0 if name in ("neighborhood_density", "length_letters") else 2
        rho = [share(ranks.loc[name, names[j]]) if j < i else "" for j in range(len(names) - 1)]
        row = (decimal(x.mean()), decimal(x.std()), decimal(x.median(), places), *rho)
        rows.append((CHARACTERISTICS[name], *row))
    columns = [f"ρ with {CHARACTERISTICS[name]}" for name in names[:-1]]
    return ("Characteristic", "M", "SD", "Median", *columns), rows


def groups_of_runs(settings: Settings) -> Table:
    table = files.read_statistics(settings, "groups_of_runs").set_index(["measure", "learner"])
    rows = []
    for name in (*settings.learner_names, "all"):
        cells = ["All learners" if name == "all" else name]
        for measure in MEASURES:
            ratio, p = table.loc[(measure, name), ["ratio", "p"]]
            cells += [decimal(ratio), share(p, 3)]
        rows.append(cells)
    return ("Learner", *_both(("ratio", "p"))), rows


def testing_occasions(settings: Settings) -> Table:
    testing, training = settings.testing, settings.training
    end = training.presentations
    every = occasions_of(testing.first, testing.per_doubling, training.words_per_update)
    seen = np.array(list(itertools.takewhile(lambda n: n <= end, every)))
    rows, low = [], testing.first
    while low < end:
        inside = (seen >= low) & (seen < 2 * low)
        if 2 * low >= end:
            inside |= seen == end
        rows.append((f"{low:,} to {2 * low:,}", count(inside.sum()), count(low / inside.sum())))
        low *= 2
    rows.append(("Whole training run", count(len(seen)), ""))
    return ("Presentations", "Testing occasions", "Mean presentations between occasions"), rows


def definitions(settings: Settings) -> Table:
    rows = []
    for _, row in files.read_statistics(settings, "definitions").iterrows():
        cells = [
            row["definition"],
            count(row["missing_values"]),
            count(row["runs_with_a_missing_value"]),
        ]
        for measure in MEASURES:
            one_run = row[f"{measure}_reliability_one_run"]
            cells += [share(row[f"{measure}_reliability"], 3), share(one_run)]
        rows.append((*cells, decimal(row["shift_from_one_late_misreading"], 3)))
    return (
        "Definition", "Missing values", "Runs with a missing value",
        *_both(("reliability", "reliability, one run")),
        "Shift from one late misreading (doublings)",
    ), rows  # fmt: skip


def withheld_words(settings: Settings) -> Table:
    runs = files.read_statistics(settings, "training_runs")
    rows = []
    for name, x in runs.groupby("learner", sort=False)["withheld_accuracy"]:
        rows.append((name, *(share(value, 3) for value in (x.mean(), x.std(), x.min(), x.max()))))
    return ("Learner", "M", "SD", "Lowest run", "Highest run"), rows


def _simulated(settings: Settings, kind: str, measure: str) -> dict[str, float]:
    table = files.read_statistics(settings, "simulations")
    mine = table[(table["kind"] == kind) & (table["measure"] == measure)]
    return dict(zip(mine["statistic"], mine["value"], strict=True))


def simulated_dimensions(settings: Settings) -> Table:
    kinds = {"three_dimensions": "Three built in", "six_dimensions": "Six built in"}
    raw, relative = MEASURES
    wanted = (
        (raw, "agreement_with_built_in", "agreement with the built-in dimension"),
        (raw, "agreement_between_halves", "agreement between halves, acquisition point"),
        (relative, "agreement_between_halves",
         "agreement between halves, relative acquisition point"),
    )  # fmt: skip
    found = {(kind, m): _simulated(settings, kind, m) for kind in kinds for m in MEASURES}
    rows = []
    for k in range(1, len(settings.learners)):
        cells = [str(k)]
        for kind in kinds:
            for measure, statistic, _ in wanted:
                value = found[kind, measure].get(f"{statistic}_{k}_median", math.nan)
                cells.append("" if math.isnan(value) else share(value))
        rows.append(cells)
    return ("Dimension", *(f"{k}: {label}" for k in kinds.values() for *_, label in wanted)), rows


def simulated_correlation(settings: Settings) -> Table:
    rows = []
    for kind in ("correlation_0.0", "correlation_0.1", "correlation_0.2", "three_dimensions"):
        for measure, label in MEASURES.items():
            found = _simulated(settings, kind, measure)

            def of(name: str, found=found) -> str:
                return share(found.get(name, math.nan))

            low, high = of("r_with_opc_5th_percentile"), of("r_with_opc_95th_percentile")
            rows.append(
                (
                    of("r_with_opc_built_in"),
                    label,
                    of("r_with_opc_median"),
                    f"{low} to {high}",
                    of("partial_r_with_opc_median"),
                    of("share_passing_every_test"),
                )
            )
    return (
        "Correlation built in", "Measure", "Median correlation found", "5th to 95th percentile",
        "Median with word difficulty partialled out", "Share of data sets passing every test",
    ), rows  # fmt: skip


def analysis_of_variance(settings: Settings) -> Table:
    found = interaction.load_statistics(settings, "interaction")
    n_runs = settings.runs.per_learner
    rows = []
    for measure, label in MEASURES.items():
        s = found[measure]
        cells = interaction.load_table(settings, "cell_means", measure)
        n_learners, n_words = cells.shape
        main = interaction.remove_means(cells)
        df_runs = n_learners * (n_runs - 1)
        lines = (
            ("Learner", n_words * n_runs * float(main.learner @ main.learner), n_learners - 1),
            ("Word", n_learners * n_runs * float(main.word @ main.word), n_words - 1),
            ("Learner × word", s["ms_interaction"] * s["df_interaction"], s["df_interaction"]),
            ("Training run within learner", s["ms_run"] * df_runs, df_runs),
            ("Residual", s["ms_residual"] * s["df_residual"], s["df_residual"]),
        )
        for name, squares, df in lines:
            # Ranks have the same mean in every run, so that two of these sums are exactly zero.
            squares = 0.0 if abs(squares) < 1e-6 else squares
            mean_square = squares / df
            places = 3 if mean_square >= 0.1 else 5
            rows.append(
                (
                    label,
                    name,
                    count(df),
                    decimal(squares, 1),
                    decimal(mean_square, places) if squares else "0",
                    decimal(s["f"]) if name == "Learner × word" else "",
                )
            )
    return ("Measure", "Source", "df", "Sum of squares", "Mean square", "F"), rows


def all_dimensions(settings: Settings) -> Table:
    rows = []
    for measure, label in MEASURES.items():
        for k, row in dimensions.load_dimensions(settings, measure).iterrows():
            rows.append(
                (
                    label,
                    str(k),
                    decimal(row["size"]),
                    decimal(row["chance_95th_percentile"]),
                    share(row["share_of_systematic_variance"], 3),
                    share(row["agreement_of_word_scores"]),
                    share(row["agreement_of_learner_weights"]),
                    share(row["r_with_word_difficulty"]),
                    share(row["agreement_with_other_measure"]),
                )
            )
    return (
        "Measure", "Dimension", "Size", "95th percentile from chance",
        "Share of systematic interaction variance", "Agreement between halves: word scores",
        "Agreement between halves: learner weights",
        "Correlation of word scores with overall word difficulty",
        "Highest agreement of word scores with a dimension of the other measure",
    ), rows  # fmt: skip


def learner_weights(settings: Settings) -> Table:
    weights = np.hstack(
        [dimensions.load_side(settings, "learner_weights", m)[:, :KEPT] for m in MEASURES]
    )
    rows = [
        (name, *map(share, row)) for name, row in zip(settings.learner_names, weights, strict=True)
    ]
    table = files.read_statistics(settings, "correlations_with_factors")
    r = table.set_index(["factor", "measure", "dimension"])["r"]
    for factor, label in FACTORS.items():
        cells = [share(r[factor, m, k]) for m in MEASURES for k in range(1, KEPT + 1)]
        rows.append((f"r with {_lower_first(label)}", *cells))
    return ("Learner", *_both([str(k) for k in range(1, KEPT + 1)])), rows


def contrasts(settings: Settings) -> Table:
    table = files.read_statistics(settings, "contrasts").set_index(["measure", "contrast"])
    names = list(dict.fromkeys(table.index.get_level_values("contrast")))
    rows = []
    for name in names:
        label = " × ".join(FACTORS[factor] for factor in name.split(" x "))
        cells = [label[0] + label[1:].lower()]
        for measure in MEASURES:
            row = table.loc[(measure, name)]
            cells += [
                share(row["share_of_sum_of_squares"], 3),
                share(row["share_of_systematic_variance"], 3),
                share(row["reliability"]),
            ]
        rows.append(cells)
    columns = (
        "share of interaction sum of squares", "share of systematic interaction variance",
        "reliability",
    )  # fmt: skip
    return ("Contrast", *_both(columns)), rows


def correlations_with_words(settings: Settings) -> Table:
    tests = files.read_statistics(settings, "correlations_with_words")
    joint = interaction.load_statistics(settings, "interpretation")
    rows = []
    for measure, label in MEASURES.items():
        kept = tests[(tests["measure"] == measure) & (tests["dimension"] <= KEPT)]
        for row in kept.itertuples():
            p = row.p_families if row.confirmatory else row.p_families_largest
            rows.append(
                (
                    label,
                    str(row.dimension),
                    CHARACTERISTICS[row.characteristic],
                    share(row.r, 3),
                    p_value(row.p_chance_tables),
                    p_value(p),
                    share(row.partial_r, 3),
                )
            )
        for name, shown in CHARACTERISTICS.items():
            r = share(joint[measure][f"multiple_r_{name}"], 3)
            rows.append((label, "1 to 3 together", shown, r, "", "", ""))
    return (
        "Measure", "Dimension", "Characteristic", "r", "p, chance tables",
        "p, permuted families", "r with word difficulty partialled out",
    ), rows  # fmt: skip


def exposure(settings: Settings) -> Table:
    found = interaction.load_statistics(settings, "interpretation")

    def fine(value: float) -> str:
        return decimal(value, 3)

    lines = (
        ("Correlation of the contrast with OPC", "contrast_r_with_opc", lambda v: share(v, 3)),
        ("Mean contrast, least consistent quarter of words",
         "contrast_least_consistent_quarter", fine),
        ("Words that gained a neighbor", "gained_neighbor", count),
        ("Words that gained their first neighbor", "gained_first_neighbor", count),
        ("Mean contrast, words that gained their first neighbor", "contrast_first_neighbor", fine),
        ("Words that had a neighbor and gained more", "gained_more_neighbors", count),
        ("Slope of the contrast on the change in OPC", "slope", fine),
        ("p, change in OPC permuted over words", "slope_p", p_value),
        ("Slope with OPC, presentations, and length held constant", "slope_held_constant", fine),
    )  # fmt: skip
    rows = [(label, *(form(found[m][key]) for m in MEASURES)) for label, key, form in lines]
    return ("Quantity", *MEASURES.values()), rows


def characteristic_groups(settings: Settings) -> Table:
    number = files.read_statistics(settings, "characteristics")["group"].value_counts()
    rows = [(group, count(number[group]), _EXAMPLES[group]) for group in GROUPS]
    return ("Group", "Number", "Examples"), [*rows, ("Total", count(number.sum()), "")]


def variance_explained(settings: Settings) -> Table:
    table = files.read_statistics(settings, "exploratory")
    r2 = table.set_index(["analysis", "target", "statistic"])["value"]
    targets = [*(f"dimension {k}" for k in range(1, KEPT + 1)), "word difficulty"]
    rows = [
        (
            MEASURES[measure],
            method.capitalize(),
            *(share(r2[f"variance explained, {measure}", target, method]) for target in targets),
        )
        for measure in reversed(MEASURES)
        for method in ("linear", "flexible")
    ]
    names = [f"Dimension {k}" for k in range(1, KEPT + 1)]
    return ("Measure", "Method", *names, "Overall word difficulty"), rows


ARTICLE = {
    "table_1_learners": learners,
    "table_2_division_of_variance": division_of_variance,
    "table_3_dimensions": three_dimensions,
}
SUPPLEMENT = {
    "table_S1_settings": common_settings,
    "table_S2_word_selection": word_selection,
    "table_S3_background_selection": background_selection,
    "table_S4_presentations": presentations,
    "table_S5_characteristics": characteristics,
    "table_S6_groups_of_runs": groups_of_runs,
    "table_S7_testing_occasions": testing_occasions,
    "table_S8_definitions": definitions,
    "table_S9_withheld_words": withheld_words,
    "table_S10_simulated_dimensions": simulated_dimensions,
    "table_S11_simulated_correlation": simulated_correlation,
    "table_S12_analysis_of_variance": analysis_of_variance,
    "table_S13_dimensions": all_dimensions,
    "table_S14_learner_weights": learner_weights,
    "table_S15_contrasts": contrasts,
    "table_S16_correlations_with_words": correlations_with_words,
    "table_S17_exposure": exposure,
}
EXPLORATORY = {
    "table_S18_characteristic_groups": characteristic_groups,
    "table_S19_variance_explained": variance_explained,
}


def word_scores(settings: Settings) -> pd.DataFrame:
    """The file of word scores that Supplement S6.7 describes."""
    core = files.words_of(files.word_list(settings), "core")
    out = pd.DataFrame({"word": core})
    for measure in MEASURES:
        out[f"{measure}_mean"] = interaction.load_table(settings, "cell_means", measure).mean(
            axis=0
        )
        scores = dimensions.load_side(settings, "word_scores", measure)
        for k in range(KEPT):
            out[f"{measure}_dimension_{k + 1}"] = scores[:, k]
    return out.round(8)


def learner_weights_and_sizes(settings: Settings) -> pd.DataFrame:
    """The file of learner weights that Supplement S6.7 describes."""
    rows = []
    for measure, label in MEASURES.items():
        weights = dimensions.load_side(settings, "learner_weights", measure)
        sizes = dimensions.load_dimensions(settings, measure)["size"]
        for k in range(1, KEPT + 1):
            mine = dict(zip(settings.learner_names, weights[:, k - 1], strict=True))
            rows.append({"measure": label, "dimension": k, "size": sizes[k], **mine})
    return pd.DataFrame(rows).round(8)


def run(settings: Settings) -> None:
    folder = settings.folders.results
    wanted = ARTICLE | SUPPLEMENT
    if (files.statistics_folder(settings) / "exploratory.csv").is_file():
        wanted |= EXPLORATORY
    else:
        print("  Tables S18 and S19 are left out: they need the `exploratory` step")
    for name, make in wanted.items():
        columns, rows = make(settings)
        table = pd.DataFrame(list(rows), columns=list(columns))
        files.write_csv(table, folder / "tables" / f"{name}.csv")
    files.write_csv(word_scores(settings), folder / "word_scores.csv")
    files.write_csv(learner_weights_and_sizes(settings), folder / "learner_weights_and_sizes.csv")
