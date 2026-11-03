# Environment, gates and the training launcher. The PIPELINE is not here. It is
# `uv run --no-sync lexlearn --help`, one verb per step of the outline, because the
# --config parsing and the clean-tree check live in the CLI callback.
#
#   uv tool install rust-just     # once per machine
#   just setup && just check
#
# Every recipe after the sync in `setup` runs `uv run --no-sync`. A bare `uv run`
# syncs first, without the torch extra chosen in `setup`, and so replaces the
# installed torch build with the default one.

set shell := ["bash", "-uc"]
set dotenv-load := true

[doc("List every recipe.")]
default:
    @just --list --unsorted

# This is the training workstation: `--extra cu13` pulls the CUDA 13 torch build
# (~2.78 GB with the nvidia-* wheels) for the RTX 5080. Use `--extra cpu` instead
# on a machine without a GPU; uv refuses to install both.
[doc("Bootstrap: pin 3.12, sync deps (CUDA 13 torch), install hooks.")]
setup:
    uv python pin 3.12
    uv sync --group dev --group analysis --extra cu13
    uv run --no-sync pre-commit install

[doc("Lint, format-check and the fast test tier. The pre-push gate.")]
check:
    uv run --no-sync ruff check .
    uv run --no-sync ruff format --check .
    uv run --no-sync pytest -m "not bridge and not smoke and not slow and not data"

[doc("The whole suite: BRIDGE pins, the training smoke test, the Monte Carlo checks.")]
test:
    uv run --no-sync pytest

[doc("Check every external dataset against data/external/MANIFEST.toml.")]
data:
    uv run --no-sync lexlearn data

# Resumable: a stack whose runs all have their record is skipped. One process per shard,
# and a shard is whole stacks of the design: no stack is in two shards, so no two processes
# train the same stack.
# Arguments after `--` reach `lexlearn` before the verb: `just train -j 2 -- --allow-dirty`.
[doc("Train every stack of the design. Args go to scripts/launch/local_pool.sh.")]
train *args:
    bash scripts/launch/local_pool.sh {{ args }}

# From uv.lock, not pyproject: pyproject states the intent, the lockfile records
# what resolved. This is the commit that goes into every .prov.json sidecar.
[doc("Print the BRIDGE commit that uv.lock resolved.")]
bridge-sha:
    #!/usr/bin/env bash
    set -uo pipefail
    if [ ! -f uv.lock ]; then
        echo "uv.lock not found. Run 'just setup' first" >&2
        exit 1
    fi
    sha=$(grep -oE 'emelex-ai/BRIDGE[^"]*#[0-9a-f]{40}' uv.lock | grep -oE '[0-9a-f]{40}' | sed -n 1p)
    if [ -z "$sha" ]; then
        echo "no BRIDGE commit in uv.lock. Is [tool.uv.sources] bridge still a git source?" >&2
        exit 1
    fi
    echo "$sha"
