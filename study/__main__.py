from __future__ import annotations

import argparse
import os
import sys
import time
import warnings
from collections.abc import Callable
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec

from study import StudyError
from study.settings import ROOT, Settings, load

STEPS = {
    "words": "choose the words again and compare them (needs BRIDGE and outside files)",
    "train": "train the learners and write their testing records (needs BRIDGE)",
    "acquisition": "find when each word was acquired in each training run",
    "interaction": "divide the variance and find the reliability of the interaction (RQ1)",
    "dimensions": "find the dimensions of the interaction (RQ2)",
    "interpretation": "relate the dimensions to the learners and to the words (RQ2, RQ3)",
    "simulations": "run the analysis on simulated data (Supplement S5)",
    "exploratory": "relate the dimensions to 172 characteristics (S7; needs BRIDGE, outside files)",
    "tables": "write every table of the article and its supplements",
    "figures": "draw every figure",
    "numbers": "compute every number in the text and compare it with the paper",
}
ANALYSIS = list(STEPS)[2:]
WITH_WORKERS = {"acquisition", "simulations"}


def _parse() -> argparse.Namespace:
    width = max(map(len, STEPS))
    listed = "\n".join(f"  {name:<{width}}  {what}" for name, what in STEPS.items())
    parser = argparse.ArgumentParser(
        prog="python -m study",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"steps, in order:\n{listed}\n  {'all':<{width}}  acquisition and all that follow it",
    )
    parser.add_argument("step", choices=[*STEPS, "all"], metavar="step")
    parser.add_argument("--settings", default=str(ROOT / "settings" / "study.yaml"))
    parser.add_argument(
        "--workers",
        type=int,
        default=min(4, os.cpu_count() or 1),
        help="processes used by acquisition and simulations (default: %(default)s)",
    )
    train = parser.add_argument_group("train only")
    train.add_argument("--learner", action="append", help="a learner's name; may be repeated")
    train.add_argument(
        "--group", action="append", type=int, help="a group of runs, from 1; may be repeated"
    )
    train.add_argument("--until", type=int, help="stop after this many presentations")
    train.add_argument("--device", help="cpu, cuda, or cuda:N, in place of the settings' choice")
    return parser.parse_args()


def _reason_to_skip(step: str, settings: Settings) -> str | None:
    """Why `all` passes over a step, or None if it can run."""
    if settings.word_sample is not None:
        return "it applies to the study's own words" if step in {"exploratory", "numbers"} else None
    if step == "exploratory":
        from study.characteristics import CONSISTENCY_NORMS
        from study.words import OUTSIDE

        needed = (OUTSIDE["d_elp"], OUTSIDE["word_parts"], CONSISTENCY_NORMS)
        if not all((settings.folders.outside / name).is_file() for name in needed):
            return "its outside files are not here, and the results already in the folder stay"
        if find_spec("bridge") is None:
            return "BRIDGE is not installed, and the results already in the folder stay"
    return None


def _run(step: str, settings: Settings, args: argparse.Namespace) -> None:
    if step in {"words", "train", "exploratory"} and find_spec("bridge") is None:
        raise StudyError(f"{step} needs BRIDGE: pip install -r requirements-training.txt")
    if step == "train":
        from study.training import train

        if args.device:
            settings = replace(settings, device=args.device)
        train(settings, args.learner, args.group, args.until)
        return
    run: Callable = import_module(f"study.{step}").run
    run(settings, args.workers) if step in WITH_WORKERS else run(settings)


def main() -> None:
    args = _parse()
    # PyTorch announces that it will not use a fast path, which has no bearing on the results.
    warnings.filterwarnings("ignore", message=".*nested.tensor.*", category=UserWarning)
    settings = load(args.settings)
    for step in ANALYSIS if args.step == "all" else [args.step]:
        reason = _reason_to_skip(step, settings) if args.step == "all" else None
        if reason:
            print(f"{step}: left out, because {reason}")
            continue
        print(step, flush=True)
        started = time.perf_counter()
        _run(step, settings, args)
        print(f"  {time.perf_counter() - started:.0f} s", flush=True)


if __name__ == "__main__":
    try:
        main()
    except StudyError as problem:
        sys.exit(f"stopped: {problem}")
