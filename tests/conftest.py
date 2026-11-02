"""Shared fixtures for the ``lexlearn`` test suite.

One rule governs this file: **top-level imports are stdlib plus pytest only.** Heavy
dependencies (torch, bridge, pandas, scipy) are imported inside fixtures and test bodies so
that collection never fails in a bare checkout.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def python_executable() -> str:
    """The running interpreter, for subprocess checks of cross-process behaviour."""
    return sys.executable


@pytest.fixture
def runs_dir(tmp_path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A throwaway runs directory, patched in for the length of one test.

    `lexlearn.paths.RUNS_DIR` is read from the environment once, at import, so setting the
    variable here would do nothing. The module attribute is patched instead: `run_dir` and its
    siblings look it up at call time.
    """
    import lexlearn.paths

    target = tmp_path / "runs"
    target.mkdir()
    monkeypatch.setattr(lexlearn.paths, "RUNS_DIR", target)
    # A developer's `.env` may send weights to another drive. No test may write there.
    monkeypatch.setattr(lexlearn.paths, "WEIGHTS_DIR", None)
    return target


@pytest.fixture
def base_config():
    """`configs/base.yaml` alone, validated."""
    from lexlearn.config import load_config

    return load_config(REPO_ROOT / "configs" / "base.yaml")


@pytest.fixture
def smoke_config():
    """`configs/base.yaml` with `configs/smoke.yaml` on top: the tiny end-to-end array."""
    from lexlearn.config import load_config

    return load_config(REPO_ROOT / "configs" / "base.yaml", REPO_ROOT / "configs" / "smoke.yaml")


@pytest.fixture
def card():
    """The study's card, with BRIDGE pointed at it for one test, and a tokenizer built there.

    A test that trains on the card asks for this, and is skipped when torch sees no CUDA
    device. Where the card is hidden (`CUDA_VISIBLE_DEVICES` empty), every card test skips. Otherwise
    BRIDGE's device is set to the card (`lexlearn.bridge.configure_bridge_device`, which
    also switches torch's deterministic algorithms on), and the fixture hands over the
    device and a tokenizer made after it. When the test is done BRIDGE's device is put back
    where it was, so a test after it that builds a model builds it where it did before.
    """
    import torch

    if not torch.cuda.is_available():
        pytest.skip("a card test, and torch sees no CUDA device")
    from bridge.utils import device_manager

    from lexlearn import bridge

    was = device_manager.device
    device = bridge.configure_bridge_device("cuda")
    try:
        yield types.SimpleNamespace(device=device, tokenizer=bridge.make_tokenizer())
    finally:
        device_manager.set_device(was)
