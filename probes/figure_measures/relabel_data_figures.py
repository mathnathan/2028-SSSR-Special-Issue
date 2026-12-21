"""Redraw the two results figures with the manuscript's present wording on every label.

Scratch, for the first author's review of 14 December 2026. The drawing code is
`src/lexlearn/figures.py` as it stands on the branch `article-figure-names` (not merged
when this was written), read with `git show` and run unchanged except for the label
strings listed in `SWAPS`. Every plotted value is read from the tables in `data/derived/`,
so the bars and points are those of `figure2_learners` and `figure3_consistency`.

The files this writes are for reading beside the draft. Before submission the same label
changes belong in `lexlearn.figures`, so that the `figures` verb writes them with a sidecar.

Run from the repo root: uv run --no-sync python probes/figure_measures/relabel_data_figures.py
"""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DERIVED = ROOT / "data" / "derived"
BRANCH = "article-figure-names"

SWAPS = (
    ('"opc": "Consistency"', '"opc": "OPC"'),
    ('"background_words": "exposure"', '"background_words": "breadth of word exposure"'),
    ('f"Component {column + 1}: {_NAMES.get(best, best)}, {rows[best]:.2f}"',
     'f"Dimension {column + 1}\\n{_NAMES.get(best, best)}, {rows[best]:.2f}"'),
    ('f"{CLOCK_NAMES[scale]}\\nlearner loading"', 'f"{CLOCK_NAMES[scale]}\\nlearner weight"'),
    ('"Neighborhood consistency\\n(sound distance to neighbors)"',
     '"OPC\\n(higher is less consistent)"'),
    ('"Change in consistency of\\nthe trained neighborhood"',
     '"Change in OPC with\\nbackground words added"'),
    ('f"Exposure contrast ({unit})"',
     'f"Interaction effect, with minus\\nwithout background words ({unit})"'),
    ('"Alignment with the three\\ncomponents together"',
     '"Multiple correlation with\\nthe three dimensions"'),
)


def branch_module() -> types.ModuleType:
    source = subprocess.run(
        ["git", "show", f"{BRANCH}:src/lexlearn/figures.py"],
        cwd=ROOT, check=True, capture_output=True, text=True,
    ).stdout
    for old, new in SWAPS:
        if source.count(old) != 1:
            raise SystemExit(f"label not found exactly once on {BRANCH}: {old}")
        source = source.replace(old, new)
    # `lexlearn.summary` lives on the same unmerged branch; the figure code takes one name from it.
    stub = types.ModuleType("lexlearn.summary")
    stub.EXPOSURE = "background_words"
    sys.modules["lexlearn.summary"] = stub
    module = types.ModuleType("figures_relabelled")
    sys.modules[module.__name__] = module
    exec(compile(source, f"{BRANCH}:src/lexlearn/figures.py", "exec"), module.__dict__)
    return module


def learner_features() -> pd.DataFrame:
    design = pd.read_parquet(DERIVED / "design.parquet").drop_duplicates("config")
    options = ["encoder_layers", "decoder_layers", "background_words"]
    return design.sort_values("config_idx").set_index("config")[options].astype("float64")


def main() -> None:
    figures = branch_module()
    table = {name: pd.read_parquet(DERIVED / f"{name}.parquet")
             for name in ("loadings", "naming", "interaction", "words", "neighbours", "summary")}
    features = learner_features()
    drawn = (
        ("figure4_learner_weights",
         figures.learners(table["loadings"], table["naming"], features)),
        ("figure5_opc",
         figures.consistency(table["interaction"], table["words"], table["neighbours"],
                             table["summary"], features)),
    )
    for stem, figure in drawn:
        for path in figures.save(figure, DERIVED / "figures", stem):
            print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
