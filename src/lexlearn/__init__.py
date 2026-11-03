"""`lexlearn`: make the learner-by-word interaction observable, then test its structure.

Seed-replicated BRIDGE learners give several observations of every learner-by-word cell, so the
interaction `H` in `A = mu + alpha + beta + H + eps` is estimated against a measured noise floor.
`LexLearn Research Outline.md` at the repository root is the source of truth for the science;
`docs/architecture.md` maps each of its stages to a module here.

Stdlib-only and side-effect-free: `conftest.py` and a bare interpreter import this before the
scientific stack exists. Never import torch, pandas or BRIDGE here.
"""

from __future__ import annotations

from importlib import metadata as _metadata

__all__ = ["LexlearnError", "__version__"]

try:
    __version__ = _metadata.version("lexlearn")
except _metadata.PackageNotFoundError:  # pragma: no cover - source tree, not installed
    # Recorded in every provenance sidecar, so the sentinel must be unmistakable.
    __version__ = "0.0.0+unknown"


class LexlearnError(Exception):
    """An expected `lexlearn` failure with a message meant for the person at the terminal.

    Raised for states the pipeline refuses to analyse: a run that hit the training cap with a
    core word it never read right, a hole in the acquisition array, an external file whose
    checksum moved. The CLI catches it at the boundary and prints the message without a
    traceback.
    """
