#!/usr/bin/env bash
#
# local_pool.sh: train every stack of the design, N processes at a time.
#
#     uv run --no-sync lexlearn --config configs/base.yaml words
#     uv run --no-sync lexlearn --config configs/base.yaml design
#     bash scripts/launch/local_pool.sh -j 1 -c configs/base.yaml
#
# A stack is the replicates of one learner that train together, as one stacked model. Each
# process takes one shard of the design's stacks (`lexlearn train --shard K/N`) and trains them
# one after another. Shards are of stacks, never of runs: stack number i of the design goes to
# shard i modulo N. So no stack is in two shards, and no two processes of the pool train the
# same stack or write the same folder. A process whose shard holds no stack trains nothing and
# exits clean.
#
# A stack whose runs all have their run.json is skipped, so Ctrl-C and re-run the identical
# command line to continue. A run cut off part-way has no run.json, and its whole stack starts
# again from the first update: a stack cannot be trained in part. The runs of that stack that
# had finished keep their files.
#
# One process per shard, and not one per stack: a process pays once for importing torch and
# for trying the device. Before it trains anything it builds one stack of each learner it
# holds, takes a few updates and scores one member, so a learner the card cannot hold is found
# at the start.
#
# Arguments after `--` go to `lexlearn` itself, before the verb. That is how a shard is given
# a global option the pool does not know:
#
#     bash scripts/launch/local_pool.sh -j 1 -c configs/base.yaml -- --allow-dirty
#
# The pool exits 1 when any shard does, and prints the last line of each failed shard's log.
# A shard fails for one of several reasons, and that line says which:
#
#   * a run reached the training cap with a core word it never read right. Raise
#     extension.max_examples and train again. Never drop the run.
#   * a run diverged: its loss or a weight stopped being a finite number. Retune
#     `schedule` for every learner and train every run again with `train --force`.
#     Never drop the run.
#   * the device cannot hold a stack of some learner. The line names the learner and the two
#     settings that size a stack, design.seeds and design.stacks. Nothing was trained.
#   * git calls the tree dirty. Commit, or pass `-- --allow-dirty`.
#   * the command line is wrong: a config path that does not exist, an unknown option, or
#     a config other than the one the finished runs were trained under.
#   * a crash. The traceback is in the log.
#
# `uv run --no-sync`: a bare `uv run` syncs the environment first, without the torch extra
# that `just setup` chose, and so replaces the installed torch build.

set -euo pipefail

cd -- "$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

JOBS=1
CONFIG_ARGS=()
EXTRA_ARGS=()
CPUS=""

# Logs sit beside the runs. lexlearn.paths expands a leading `~` in LEXLEARN_RUNS_DIR, and a
# value read from .env reaches this script with the `~` still in it, so expand it the same way.
RUNS_ROOT="${LEXLEARN_RUNS_DIR:-runs}"
case "${RUNS_ROOT}" in
    "~" | "~/"*) RUNS_ROOT="${HOME}${RUNS_ROOT#"~"}" ;;
esac
LOG_DIR="${RUNS_ROOT}/_logs"

usage() {
    cat <<'USAGE'
Usage: bash scripts/launch/local_pool.sh [-j N] [-c CONFIG]... [--cpus LIST] [-- ARGS...]

  -j, --jobs N       Processes to run at once, each on its own shard of the design's
                     stacks (default 1). No stack is in two shards.
  -c, --config PATH  Config layer for every process; repeatable, in order.
      --cpus LIST    Pin the pool to these cores (taskset syntax, e.g. 3-5,9-11).
  -h, --help         This text.
  -- ARGS...         Passed to `lexlearn` before the verb, e.g. -- --allow-dirty.

Each process runs at the lowest priority. Logs go to $LEXLEARN_RUNS_DIR/_logs, default
runs/_logs, one file per shard. Exit 1 if any shard failed, 130 on interrupt. A failed
shard's last log line is printed: a diverged or capped run, a device too small for a
stack, a dirty tree, a usage error or a crash.
USAGE
}

die() {
    printf 'local_pool.sh: %s\n' "$*" >&2
    exit 1
}

log() {
    printf '[%s] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

while (($# > 0)); do
    case "$1" in
        -j | --jobs) JOBS="${2:?--jobs needs a value}"; shift 2 ;;
        -c | --config) CONFIG_ARGS+=(--config "${2:?--config needs a value}"); shift 2 ;;
        --cpus) CPUS="${2:?--cpus needs a value}"; shift 2 ;;
        -h | --help) usage; exit 0 ;;
        --) shift; EXTRA_ARGS=("$@"); break ;;
        *) die "unknown argument '$1' (try --help)" ;;
    esac
done

[[ "${JOBS}" =~ ^[1-9][0-9]*$ ]] || die "--jobs must be a positive integer"

PREFIX=(nice -n 19)
[[ -n "${CPUS}" ]] && PREFIX+=(taskset -c "${CPUS}")

mkdir -p -- "${LOG_DIR}"

# Job control, so every `&` job is its own process group and Ctrl-C can kill the whole group.
# Killing the job pid alone leaves the `uv run` beneath it holding the GPU.
set -m

interrupt() {
    trap - INT TERM
    log "interrupted; re-run the same command line to resume"
    for pid in $(jobs -rp); do kill -- "-${pid}" 2>/dev/null || true; done
    wait 2>/dev/null || true
    exit 130
}
trap interrupt INT TERM

# Two math threads per process: these models are small and more threads only fight each other.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"

MARKER="=== launch $(date -u '+%Y-%m-%dT%H:%M:%SZ') pid $$ ==="
PIDS=()
for ((k = 0; k < JOBS; k++)); do
    shard_log="${LOG_DIR}/shard-${k}-of-${JOBS}.log"
    log "shard ${k}/${JOBS} -> ${shard_log}"
    # Logs append across launches. The marker lets a failure be read from this launch alone.
    printf '%s\n' "${MARKER}" >>"${shard_log}"
    # Global options precede the verb: --config and everything after `--` are parsed by the
    # root callback.
    "${PREFIX[@]}" uv run --no-sync --quiet lexlearn "${CONFIG_ARGS[@]}" "${EXTRA_ARGS[@]}" \
        train --shard "${k}/${JOBS}" >>"${shard_log}" 2>&1 &
    PIDS+=("$!")
done

FAILED=0
for ((k = 0; k < JOBS; k++)); do
    if ! wait "${PIDS[k]}"; then
        FAILED=$((FAILED + 1))
        shard_log="${LOG_DIR}/shard-${k}-of-${JOBS}.log"
        # The last line of this launch holding a letter or a digit: an error box ends in a
        # border line, and a shard that died without a word must not borrow an older reason.
        reason="$(awk -v marker="${MARKER}" '
            $0 == marker { last = ""; next }
            /[[:alnum:]]/ { last = $0 }
            END { print last }' "${shard_log}")"
        log "shard ${k}/${JOBS} failed: ${reason:-it wrote nothing; it was killed or crashed}"
    fi
done

log "finished: $((JOBS - FAILED)) shards clean, ${FAILED} failed"
if ((FAILED > 0)); then
    die "each failed shard's log in ${LOG_DIR} says why. Fix the cause, then re-run the same" \
        "command line: finished stacks are skipped"
fi
