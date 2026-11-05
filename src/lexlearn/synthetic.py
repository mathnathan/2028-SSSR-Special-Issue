"""Arrays with a known answer: how every claim in Stages 3 to 5 is checked before runs exist.

Each array follows the outline's model, `A[l, w, s] = mu + alpha[l] + beta[w] + H[l, w] +
eps[l, w, s]`, with every part planted and returned beside the values. A method earns trust on
real acquisition points only after it finds what was planted here, and finds nothing when nothing
was planted.

The noise has the two parts the outline names: a shift shared by every word of one run, and
word-level noise that may correlate between related words within a run. Formulas that assume
independent noise go wrong on exactly these two, so both are options.

A third part is one the design must be able to rule out: something a stack leaves in common
on its members (outline 4.2, "The stack split"). An array says which stack each seed sits in,
and `stack_sd` plants such a mark, so the check for it can be shown to find one.

Nothing here is data. A number from this module says whether a method works. It never says
anything about a learner.

numpy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["Synthetic", "rank_one", "simulate", "simulate_multiplicative", "stack_labels"]


@dataclass(frozen=True)
class Synthetic:
    """A simulated array and the truth it was built from.

    `values` is `(L, W, S)`: learners, words, seeds. `mu`, `alpha` of shape `(L,)`, `beta` of
    shape `(W,)` and `h` of shape `(L, W)` are the planted parts. `alpha`, `beta` and every
    row and column of `h` sum to zero. `sigma` is the standard deviation of the word-level
    noise and `run_sd` that of the run-level shift.

    `stacks` is `(L, S)`: which stack of its learner each seed sits in, from 1, as
    :func:`stack_labels` lays them out. `stack_sd` is the standard deviation of what a stack
    adds to all of its seeds alike, 0 when nothing was planted.

    The truth describes the scale the array is additive on. For
    :func:`simulate_multiplicative` that is the natural log of `values`, not `values`.
    """

    values: np.ndarray
    mu: float
    alpha: np.ndarray
    beta: np.ndarray
    h: np.ndarray
    sigma: float
    run_sd: float
    stacks: np.ndarray
    stack_sd: float


def _check_counts(n_learners: int, n_words: int, n_seeds: int) -> None:
    """An array needs at least one learner, one word and one seed."""
    if min(n_learners, n_words, n_seeds) < 1:
        raise ValueError(
            f"need at least one learner, word and seed, got {n_learners}, {n_words}, {n_seeds}"
        )


def stack_labels(n_learners: int, n_seeds: int, n_stacks: int = 2) -> np.ndarray:
    """Which stack each seed of each learner sits in, numbered from 1. `(L, S)` whole numbers.

    The layout of the design (`lexlearn.design.stack_specs`): a learner's seeds are cut in
    seed order into `n_stacks` stacks of consecutive seeds, the same way for every learner.
    With 6 seeds in 2 stacks every row reads `1 1 1 2 2 2`. The design's count is any even
    number (`design.stacks`), and `lexlearn.variance.stack_split` sets the lower half of a
    learner's stacks against the upper half.

    **When `n_stacks` does not divide `n_seeds`** the sizes are as equal as can be: seed
    position `s`, from 0, sits in stack `s * n_stacks // n_seeds + 1`. Five seeds in two
    stacks read `1 1 1 2 2`. With fewer seeds than stacks every seed is a stack of its own.
    The design never does this, since it refuses a stack count that does not divide its
    seeds, and `stack_split` refuses such an array: stacks of unequal size cannot be set
    against each other.
    """
    if min(n_learners, n_seeds, n_stacks) < 1:
        raise ValueError(
            f"need at least one learner, seed and stack, got {n_learners}, {n_seeds}, {n_stacks}"
        )
    held = min(n_stacks, n_seeds)
    return np.tile(np.arange(n_seeds) * held // n_seeds + 1, (n_learners, 1))


def _centred_unit(n: int, rng: np.random.Generator) -> np.ndarray:
    """A random direction of length 1 whose entries sum to zero."""
    vector = rng.standard_normal(n)
    vector -= vector.mean()
    return vector / np.linalg.norm(vector)


def rank_one(n_learners: int, n_words: int, d: float, rng: np.random.Generator) -> np.ndarray:
    """A planted interaction `d * u v^T` of shape `(L, W)` whose only singular value is `d`.

    `u` and `v` are random, of unit length, and each sums to zero. So every row and column of
    the result sums to zero, as a true interaction's must, and double centring leaves it
    untouched. `u` is drawn before `v`.

    The planted `u` and `v` are the leading singular vectors of the result, up to a shared
    sign. Compare a recovered loading with them by the absolute cosine.
    """
    if n_learners < 2 or n_words < 2:
        raise ValueError(
            f"a centred direction needs at least two entries, got {n_learners} learners and "
            f"{n_words} words"
        )
    if d < 0:
        raise ValueError(f"a singular value is not negative, got {d}")
    u = _centred_unit(n_learners, rng)
    v = _centred_unit(n_words, rng)
    return d * np.outer(u, v)


def simulate(
    n_learners: int,
    n_words: int,
    n_seeds: int,
    *,
    rng: np.random.Generator,
    sigma: float = 1.0,
    run_sd: float = 0.0,
    h: np.ndarray | None = None,
    mu: float = 10.0,
    alpha_sd: float = 1.0,
    beta_sd: float = 1.0,
    cluster_size: int = 1,
    cluster_rho: float = 0.0,
    n_stacks: int = 2,
    stack_sd: float = 0.0,
) -> Synthetic:
    """An additive array: `values = mu + alpha + beta + h + run shift + word noise`, and a
    stack effect when one is asked for.

    `alpha` and `beta` are normal draws with the given standard deviations, centred to sum to
    zero. `h=None` plants no interaction. A given `h` must be `(L, W)` with every row and
    column summing to zero. Otherwise part of it is a main effect, and the "truth" would not
    be what double centring recovers.

    The noise has two parts.

    * **Run shift.** `run_sd * N(0, 1)`, one draw per (learner, seed), added to every word of
      that run. Row centring removes it from the estimated interaction, but it stays in the
      within-cell variance: a cell's seeds vary by `sigma ** 2 + run_sd ** 2`.
    * **Word noise.** Variance `sigma ** 2` per entry. With `cluster_size > 1` consecutive
      words form clusters (the last may be short), and within one run two words of a cluster
      correlate at `cluster_rho`: the noise is `sqrt(rho) * c + sqrt(1 - rho) * e`, with `c`
      drawn once per (learner, cluster, seed). Words of different clusters stay independent,
      and so do any two runs. The variance per entry does not move with `cluster_rho`.

    A third part is off unless asked for.

    * **Stack effect.** `stack_sd * N(0, 1)`, one draw per (learner, word, stack), added to
      every seed of that stack. The seeds sit in `n_stacks` stacks of consecutive seeds
      (:func:`stack_labels`), and the result says which in `stacks`. It is what the design
      must be able to rule out: two seeds of one stack then share something that two seeds
      of different stacks do not, so the seeds are not exchangeable. A cell mean over two
      stacks of `S / 2` carries `stack_sd ** 2 / 2` of it, where a random halving of the
      seeds carries only `stack_sd ** 2 / (2 * (S - 1))`.

    Draws leave `rng` in a fixed order: `alpha`, `beta`, run shifts, word noise, cluster
    noise, stack effects. The last two are drawn only when they are used, so a call that
    plants no stack effect draws what it would without the option and leaves `rng` where it
    would. Two calls from equal generator states that differ only in `sigma`, `run_sd`,
    `mu`, `h` or `stack_sd` share every underlying draw they both make, so they make a
    paired comparison.
    """
    _check_counts(n_learners, n_words, n_seeds)
    if min(sigma, run_sd, alpha_sd, beta_sd, stack_sd) < 0:
        raise ValueError(
            "sigma, run_sd, alpha_sd, beta_sd and stack_sd are standard deviations, not below 0"
        )
    if cluster_size < 1:
        raise ValueError(f"cluster_size must be at least 1, got {cluster_size}")
    if not 0.0 <= cluster_rho <= 1.0:
        raise ValueError(
            f"cluster_rho is a correlation shared by a cluster, in [0, 1]: {cluster_rho}"
        )

    if h is None:
        interaction = np.zeros((n_learners, n_words))
    else:
        interaction = np.array(h, dtype=np.float64)
        if interaction.shape != (n_learners, n_words):
            raise ValueError(f"h has shape {interaction.shape}, expected {(n_learners, n_words)}")
        if not np.isfinite(interaction).all():
            raise ValueError("h is not an interaction: every entry must be finite")
        margin = max(np.abs(interaction.sum(axis=0)).max(), np.abs(interaction.sum(axis=1)).max())
        if margin > 1e-9 * np.abs(interaction).max():
            raise ValueError(
                "h is not an interaction: every row and every column must sum to zero. Double "
                "centre it first, or build it with rank_one"
            )

    alpha = alpha_sd * rng.standard_normal(n_learners)
    alpha -= alpha.mean()
    beta = beta_sd * rng.standard_normal(n_words)
    beta -= beta.mean()
    run_shift = rng.standard_normal((n_learners, 1, n_seeds))
    noise = rng.standard_normal((n_learners, n_words, n_seeds))
    if cluster_size > 1 and cluster_rho > 0.0:
        cluster = np.arange(n_words) // cluster_size
        shared = rng.standard_normal((n_learners, int(cluster[-1]) + 1, n_seeds))
        noise = np.sqrt(cluster_rho) * shared[:, cluster, :] + np.sqrt(1.0 - cluster_rho) * noise

    values = (
        mu
        + alpha[:, None, None]
        + beta[None, :, None]
        + interaction[:, :, None]
        + run_sd * run_shift
        + sigma * noise
    )
    stacks = stack_labels(n_learners, n_seeds, n_stacks)
    if stack_sd > 0.0:
        left = rng.standard_normal((n_learners, n_words, int(stacks.max())))
        values = values + stack_sd * left[:, :, stacks[0] - 1]
    return Synthetic(
        values=values,
        mu=float(mu),
        alpha=alpha,
        beta=beta,
        h=interaction,
        sigma=float(sigma),
        run_sd=float(run_sd),
        stacks=stacks,
        stack_sd=float(stack_sd),
    )


def simulate_multiplicative(
    n_learners: int,
    n_words: int,
    n_seeds: int,
    *,
    rng: np.random.Generator,
    sigma_log: float = 0.1,
    speed_sd: float = 0.3,
    difficulty_sd: float = 0.5,
) -> Synthetic:
    """A pure product: `values = speed[l] * difficulty[w] * exp(sigma_log * N(0, 1))`.

    `speed` is `exp(speed_sd * N(0, 1))` per learner and `difficulty` is
    `exp(difficulty_sd * N(0, 1))` per word. Nothing interacts: a slow learner is slow by the
    same factor on every word.

    On the log scale the product is a sum, so the array is additive with no interaction. On
    the raw scale double centring cannot remove a product. What it leaves is a rank-one
    "interaction" lined up with both main effects (outline 4.4, Tukey non-additivity). An
    analysis must find one component on `values` and none on their log.

    The truth in the result describes `np.log(values)`, the natural log: `mu`, `alpha` and
    `beta` are the centred log speeds and log difficulties, `h` is zeros, `sigma` is
    `sigma_log` and `run_sd` is 0. On log2 each of `mu`, `alpha`, `beta` and `sigma` is
    divided by `ln 2`.

    The seeds sit in two stacks (:func:`stack_labels`) and no stack effect is planted.
    """
    _check_counts(n_learners, n_words, n_seeds)
    if min(sigma_log, speed_sd, difficulty_sd) < 0:
        raise ValueError(
            "sigma_log, speed_sd and difficulty_sd are standard deviations, not below 0"
        )
    log_speed = speed_sd * rng.standard_normal(n_learners)
    log_difficulty = difficulty_sd * rng.standard_normal(n_words)
    noise = rng.standard_normal((n_learners, n_words, n_seeds))
    log_values = log_speed[:, None, None] + log_difficulty[None, :, None] + sigma_log * noise
    return Synthetic(
        values=np.exp(log_values),
        mu=float(log_speed.mean() + log_difficulty.mean()),
        alpha=log_speed - log_speed.mean(),
        beta=log_difficulty - log_difficulty.mean(),
        h=np.zeros((n_learners, n_words)),
        sigma=float(sigma_log),
        run_sd=0.0,
        stacks=stack_labels(n_learners, n_seeds),
        stack_sd=0.0,
    )
