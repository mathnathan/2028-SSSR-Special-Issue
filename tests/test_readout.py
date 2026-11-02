"""`lexlearn.readout`: a position read as its nearest phoneme (outline Stage 2, correct decoding).

Two tiers. The fast tests need torch only. They use a table written by hand, or one drawn at
random with the real table's awkward cases planted in it, so the algebra is checked without
BRIDGE. The tests marked `bridge` repeat what depends on BRIDGE's own table and then run the
readout on a real tiny model on the CPU.

Each docstring names its oracle. Verdicts, indices and counts are compared exactly. Only
scores get a tolerance, and it is stated against their size.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

#: Features at one output position.
WIDTH = 35

#: Columns BRIDGE gives these features (pinned in tests/test_bridge.py).
LABIAL, STOP, VOICE, END = 0, 6, 14, 32

#: A table small enough to score by hand. `P`, `B` and `[EOS]` carry BRIDGE's own columns.
#: `V` is made up: a vowel-like row that shares no feature with `P`.
HAND: dict[str, tuple[int, ...]] = {
    "_": (),
    "P": (LABIAL, STOP),
    "B": (LABIAL, STOP, VOICE),
    "V": (20, 22),
    "[EOS]": (END,),
}

#: Eighteen short words in one fixed order. The tiny model of the `bridge` tests is taught
#: the twelve in `TAUGHT` and never sees the other six.
WORDS = [
    "cat",
    "pig",
    "dog",
    "sun",
    "cup",
    "map",
    "bed",
    "fish",
    "leg",
    "ship",
    "tree",
    "moon",
    "milk",
    "hand",
    "bird",
    "strength",
    "a",
    "frog",
]
UNTAUGHT = {"pig", "cup", "leg", "moon", "bird", "frog"}
TAUGHT = [word for word in WORDS if word not in UNTAUGHT]


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _hand_rows():
    """The `HAND` table as a float `(5, 35)` tensor, rows in dict order."""
    import torch

    rows = torch.zeros(len(HAND), WIDTH)
    for k, columns in enumerate(HAND.values()):
        rows[k, list(columns)] = 1.0
    return rows


def _k(name: str) -> int:
    return list(HAND).index(name)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _random_table(rng: np.random.Generator) -> np.ndarray:
    """About 87 distinct rows of 35 bits, float32, shaped like the real table's hard cases.

    The row with no bit on is in it, and every drawn row comes with a copy that has one more
    bit on. So there are pairs one bit apart and rows that sit inside other rows, as P sits
    inside B.
    """
    base = rng.random((43, WIDTH)) < 0.14
    grown = base.copy()
    for row in grown:
        row[rng.choice(np.flatnonzero(~row))] = True
    table = np.unique(np.vstack([np.zeros((1, WIDTH), dtype=bool), base, grown]), axis=0)
    return table.astype(np.float32)


def _side_of(rows: np.ndarray, which: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Log odds of magnitude `size` with every feature on the side of row `which`."""
    return np.where(rows[which] == 1, size, -size)


def _sizes(rng: np.random.Generator, count: int) -> dict[str, np.ndarray]:
    """Three regimes of how far each output sits from one half, as sizes of log odds."""
    shape = (count, WIDTH)
    return {
        "wide": rng.uniform(1e-3, 20.0, shape),
        "near one half": rng.uniform(1e-6, 1e-3, shape),
        "mixed": np.where(
            rng.random(shape) < 0.3, rng.uniform(1e-6, 1e-4, shape), rng.uniform(1.0, 40.0, shape)
        ),
    }


def _read(z: np.ndarray, target: np.ndarray, rows: np.ndarray, rule: str) -> np.ndarray:
    """`positions_correct` for `n` outputs `z (n, 35)` whose targets are rows `target (n,)`."""
    import torch

    from lexlearn import readout

    table = torch.from_numpy(np.asarray(rows, dtype=np.float32))
    targets = table[torch.as_tensor(np.asarray(target))].long()[None]
    valid = torch.ones(targets.shape[:2], dtype=torch.bool)
    right = readout.positions_correct(torch.as_tensor(z)[None], targets, valid, table, rule)
    return right[0].numpy()


def _by_hand(z, targets, valid, rows, rule: str) -> tuple[np.ndarray, np.ndarray]:
    """The readout as plain loops in numpy float64. The reference the module is held to.

    For each valid position: find the target's row by its bits, score every row one at a
    time, and call the position right when the target beats each other row strictly. The log
    odds rule adds up the owned log odds. The Euclidean rule takes the squared distance from
    the probabilities directly, with no expansion. Returns `(positions (B, T), words (B,))`.
    """
    z = z.double().numpy()
    bits, ok, table = targets.numpy(), valid.numpy(), rows.double().numpy()
    positions = np.zeros(ok.shape, dtype=bool)
    for b, t in zip(*np.nonzero(ok), strict=True):
        (own,) = [k for k in range(len(table)) if (table[k] == bits[b, t]).all()]
        if rule == "log_odds":
            score = [sum(float(z[b, t, i]) for i in np.flatnonzero(row)) for row in table]
        else:
            p = 1.0 / (1.0 + np.exp(-z[b, t]))
            score = [-float(((p - row) ** 2).sum()) for row in table]
        positions[b, t] = all(score[own] > score[k] for k in range(len(table)) if k != own)
    words = np.array([positions[b][ok[b]].all() for b in range(len(ok))])
    return positions, words


def _check_target_side_is_right(rows: np.ndarray, rule: str, seed: int) -> None:
    """Every feature on the target's side, every row as the target, three regimes."""
    rng = np.random.default_rng(seed)
    count = 20 * len(rows)
    target = np.arange(count) % len(rows)
    for regime, size in _sizes(rng, count).items():
        z = _side_of(rows, target, size).astype(np.float32)
        right = _read(z, target, rows, rule)
        assert right.all(), f"{regime}: {int((~right).sum())} of {count} read wrong"


def _check_rival_side_is_wrong(rows: np.ndarray, rule: str, seed: int) -> int:
    """Every feature on the side of a row one bit from the target. Returns the pair count."""
    rng = np.random.default_rng(seed)
    pairs = [
        (t, r)
        for t in range(len(rows))
        for r in range(len(rows))
        if np.abs(rows[t] - rows[r]).sum() == 1
    ]
    target = np.array([t for t, _ in pairs])
    rival = np.array([r for _, r in pairs])
    for regime, size in _sizes(rng, len(pairs)).items():
        z = _side_of(rows, rival, size).astype(np.float32)
        assert not _read(z, target, rows, rule).any(), regime
        assert _read(z, rival, rows, rule).all(), regime
    return len(pairs)


# --------------------------------------------------------------------------
# Log odds
# --------------------------------------------------------------------------


def test_rules_are_the_ones_the_config_accepts():
    """Oracle: `ReadoutConfig.rule`. A rule in one list and not the other could not be run."""
    import typing

    from lexlearn import readout
    from lexlearn.config import ReadoutConfig

    assert readout.RULES == typing.get_args(ReadoutConfig.model_fields["rule"].annotation)
    assert readout.RULES == ("log_odds", "euclidean")


def test_log_odds_is_on_minus_off():
    """Oracle: hand computation on planted logits.

    Index 1 of axis 1 is "on". On 5.0 against off 1.5 is +3.5, and off 2.0 against on 0.0 is
    -2.0. Reversed, the two signs would swap. A tensor with the pair on another axis raises.
    """
    import torch

    from lexlearn import readout

    logits = torch.zeros(2, 2, 3, WIDTH)
    logits[0, 1, 2, VOICE] = 5.0
    logits[0, 0, 2, VOICE] = 1.5
    logits[1, 0, 0, 3] = 2.0

    z = readout.log_odds(logits)

    assert tuple(z.shape) == (2, 3, WIDTH)
    assert float(z[0, 2, VOICE]) == 3.5
    assert float(z[1, 0, 3]) == -2.0
    assert int(torch.count_nonzero(z)) == 2

    with pytest.raises(ValueError, match="axis 1"):
        readout.log_odds(logits.transpose(1, 2))
    with pytest.raises(ValueError, match="axis 1"):
        readout.log_odds(logits[:, 1])


# --------------------------------------------------------------------------
# Row scores
# --------------------------------------------------------------------------


def test_row_scores_on_a_table_scored_by_hand():
    """Oracle: hand computation.

    The output is P said clearly with voice leaning on: probability 0.9 on labial and stop,
    0.6 on voice, 0.1 on the other 32. With `a = log 9` and `b = log 1.5`:

    =======  ============  =========
    row      log odds      euclidean
    =======  ============  =========
    `_`      0             0
    `P`      2a            1.6
    `B`      2a + b        1.8
    `V`      -2a           -1.6
    `[EOS]`  -a            -0.8
    =======  ============  =========

    And `|p|^2 = 2.30`, so the squared distance to P is `2.30 - 1.6 = 0.70`, which is
    `2 * 0.01 + 0.36 + 32 * 0.01` counted feature by feature. Tolerance 1e-12 on scores of
    size 1 to 5: float64 rounding and nothing else.
    """
    import torch

    from lexlearn import readout

    p = torch.full((WIDTH,), 0.1, dtype=torch.float64)
    p[[LABIAL, STOP]] = 0.9
    p[VOICE] = 0.6
    z = torch.log(p / (1 - p))
    a, b = math.log(9.0), math.log(1.5)

    by_log_odds = readout.row_scores(z, _hand_rows(), "log_odds")
    by_distance = readout.row_scores(z, _hand_rows(), "euclidean")

    assert by_log_odds.dtype == by_distance.dtype == torch.float64
    assert tuple(by_log_odds.shape) == tuple(by_distance.shape) == (len(HAND),)
    assert by_log_odds.tolist() == pytest.approx([0.0, 2 * a, 2 * a + b, -2 * a, -a], abs=1e-12)
    assert by_distance.tolist() == pytest.approx([0.0, 1.6, 1.8, -1.6, -0.8], abs=1e-12)
    assert float((p**2).sum() - by_distance[_k("P")]) == pytest.approx(0.70, abs=1e-12)


def test_row_scores_agree_with_a_brute_force_reference():
    """Oracle: a reference written here as loops, from the definitions and not the shortcuts.

    For 300 random outputs and every row of a random table:

    * the log probability of the row under independent features, summed term by term from the
      probabilities, equals the `log_odds` score plus the term every row shares;
    * the squared distance from the probabilities, summed feature by feature, equals `|p|^2`
      minus the `euclidean` score;
    * the most probable row and the nearest row are the rows the scores put first.

    Log odds are capped at 12 so that `log(1 - p)` can still be taken from `p`. Tolerance is
    1e-9 of the largest log probability (its error comes from that `log(1 - p)`) and 1e-12 of
    35, the largest distance there can be. The two rules must also pick different rows on
    some outputs, or this test could not tell one from the other.
    """
    import torch

    from lexlearn import readout

    rng = np.random.default_rng(20261009)
    rows = _random_table(rng)
    z = np.clip(rng.normal(0.0, 3.0, (300, WIDTH)), -12.0, 12.0)
    p = 1.0 / (1.0 + np.exp(-z))

    log_probability = np.empty((len(z), len(rows)))
    distance = np.empty((len(z), len(rows)))
    for n in range(len(z)):
        for k, row in enumerate(rows):
            on = row == 1
            log_probability[n, k] = np.log(p[n, on]).sum() + np.log(1.0 - p[n, ~on]).sum()
            distance[n, k] = ((p[n] - row) ** 2).sum()

    table = torch.from_numpy(rows)
    by_log_odds = readout.row_scores(torch.from_numpy(z), table, "log_odds").numpy()
    by_distance = readout.row_scores(torch.from_numpy(z), table, "euclidean").numpy()

    shared = np.log(1.0 - p).sum(axis=1, keepdims=True)
    scale = np.abs(log_probability).max()
    assert np.abs(by_log_odds + shared - log_probability).max() < 1e-9 * scale
    assert np.abs((p**2).sum(axis=1, keepdims=True) - by_distance - distance).max() < 1e-12 * WIDTH

    assert (by_log_odds.argmax(axis=1) == log_probability.argmax(axis=1)).all()
    assert (by_distance.argmax(axis=1) == distance.argmin(axis=1)).all()
    assert (by_distance.argmax(axis=1) != log_probability.argmax(axis=1)).any()


def test_row_scores_keep_leading_axes_and_refuse_an_unknown_rule():
    """Oracle: the same scores computed one output at a time.

    `(2, 3, 35)` gives `(2, 3, K)`, each entry equal to the score of that output alone. A rule
    that is not in `RULES` raises: a misspelt rule must not fall through to the other one.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    z = torch.from_numpy(np.random.default_rng(3).normal(0.0, 3.0, (2, 3, WIDTH)))
    for rule in readout.RULES:
        scores = readout.row_scores(z, rows, rule)
        assert tuple(scores.shape) == (2, 3, len(HAND))
        for b in range(2):
            for t in range(3):
                alone = readout.row_scores(z[b, t], rows, rule)
                assert scores[b, t].tolist() == pytest.approx(alone.tolist(), abs=1e-12)

    for rule in ("l2", "Log_Odds", ""):
        with pytest.raises(ValueError, match="unknown readout rule"):
            readout.row_scores(z, rows, rule)


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_scores_are_summed_in_float64(rule):
    """Oracle: hand computation, with the float32 sum as the control that fails.

    P is said clearly (log odds of 40 on labial and stop, -40 elsewhere) and voice sits a
    hair on the off side, at -1e-08. P beats B by 1e-08 under the log odds rule and by 5e-09
    under the Euclidean one, so P is right.

    In float32 neither gap exists: `80 - 1e-08` is 80, and the sigmoid of -1e-08 is exactly
    one half. The control shows both, so the planted case can tell float64 from float32.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    logits = torch.zeros(1, 2, 1, WIDTH, dtype=torch.float32)
    off, on = logits[0, 0, 0], logits[0, 1, 0]  # views: writing to them writes the logits
    off[:] = 40.0
    off[[LABIAL, STOP]] = 0.0
    on[[LABIAL, STOP]] = 40.0
    off[VOICE] = 1e-8
    z = readout.log_odds(logits)
    assert z.dtype == torch.float32
    assert float(z[0, 0, VOICE]) == pytest.approx(-1e-8, rel=1e-6)

    in_float32 = z[0, 0] @ rows.T
    assert float(in_float32[_k("P")]) == float(in_float32[_k("B")]) == 80.0
    assert float(torch.sigmoid(z[0, 0, VOICE])) == 0.5

    scores = readout.row_scores(z[0, 0], rows, rule)
    assert scores.dtype == torch.float64
    assert float(scores[_k("P")]) > float(scores[_k("B")])
    assert _read(z[0].numpy(), [_k("P")], rows.numpy(), rule).tolist() == [True]
    assert _read(z[0].numpy(), [_k("B")], rows.numpy(), rule).tolist() == [False]


def test_logits_rank_rows_where_stored_probabilities_cannot():
    """Oracle: hand computation, with stored float32 probabilities as the control that fails.

    Log odds of 20 on labial, stop and one of V's features, -20 elsewhere. No row owns all
    three. From the logits P scores 40, B and `_` and V score 20, 0 and 0: P is the most
    probable row.

    Stored as float32 probabilities the three are exactly 1.0 (the sigmoid is 1.0 from 17
    upward in float32, and not in float64). Every row lacks one of them, so every row's log
    probability holds a `log(0)` and all five are minus infinity. The ranking is gone.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    z = torch.full((WIDTH,), -20.0, dtype=torch.float32)
    z[[LABIAL, STOP, HAND["V"][0]]] = 20.0

    seventeen = torch.tensor(17.0)
    assert float(torch.sigmoid(seventeen)) == 1.0
    assert float(torch.sigmoid(seventeen.double())) < 1.0

    stored = torch.sigmoid(z)
    terms = torch.where(rows == 1, torch.log(stored), torch.log(1 - stored))
    assert torch.isneginf(terms.sum(dim=-1)).all()

    scores = readout.row_scores(z, rows, "log_odds")
    assert scores.tolist() == [0.0, 40.0, 20.0, 0.0, -20.0]
    for rule in readout.RULES:
        assert _read(z[None].numpy(), [_k("P")], rows.numpy(), rule).tolist() == [True]


# --------------------------------------------------------------------------
# Which row a target is
# --------------------------------------------------------------------------


def _word(names: list[str], width: int):
    """Targets `(width, 35)` and valid `(width,)` for one word: its rows, then padding of 35."""
    import torch

    rows = _hand_rows()
    targets = torch.full((width, WIDTH), 35, dtype=torch.int64)
    valid = torch.zeros(width, dtype=torch.bool)
    for t, name in enumerate(names):
        targets[t] = rows[_k(name)].long()
        valid[t] = True
    return targets, valid


def test_target_index_reads_each_target_from_its_bits():
    """Oracle: the rows the targets were built from, and a reordered table.

    A word `P B V [EOS]` then two padded positions gives `1 2 3 4 -1 -1`. With the table's
    rows reversed the same targets give `3 2 1 0 -1 -1`: the answer is an index into the rows
    passed in and follows them, so it cannot have come from any other numbering.
    """
    import torch

    from lexlearn import readout

    targets, valid = _word(["P", "B", "V", "[EOS]"], 6)
    rows = _hand_rows()

    index = readout.target_index(targets[None], valid[None], rows)
    assert index.dtype == torch.int64
    assert index.tolist() == [[1, 2, 3, 4, -1, -1]]
    assert readout.target_index(targets[None], valid[None], rows.flip(0)).tolist() == [
        [3, 2, 1, 0, -1, -1]
    ]


def test_target_index_refuses_a_target_that_is_no_candidate():
    """Oracle: a planted target, and where the error says it is.

    Column 31 is `[BOS]`, which no candidate row owns. Planted at word 1, position 2, it
    raises `LexlearnError` naming `(1, 2)` and column 31. The same bits at a position that is
    not valid raise nothing: what sits in padding is never looked at.
    """
    import torch

    from lexlearn import LexlearnError, readout

    first = _word(["P", "V", "[EOS]"], 4)
    second = _word(["B", "V", "V", "[EOS]"], 4)
    targets, valid = torch.stack([first[0], second[0]]), torch.stack([first[1], second[1]])
    rows = _hand_rows()
    start_mark = torch.zeros(WIDTH, dtype=torch.int64)
    start_mark[31] = 1

    in_padding = targets.clone()
    in_padding[0, 3] = start_mark
    assert readout.target_index(in_padding, valid, rows).tolist() == [[1, 3, 4, -1], [2, 3, 3, 4]]

    targets[1, 2] = start_mark
    with pytest.raises(LexlearnError, match=r"\(1, 2\).*\[31\].*matches 0 row"):
        readout.target_index(targets, valid, rows)


def test_target_index_refuses_a_table_that_repeats_a_row():
    """Oracle: a planted duplicate of P.

    A target equal to two rows could be read as either. A word that holds a P raises. A word
    with no P reads as before, each index following the table that was passed in.
    """
    import torch

    from lexlearn import LexlearnError, readout

    rows = _hand_rows()
    doubled = torch.cat([rows, rows[[_k("P")]]])

    targets, valid = _word(["V", "[EOS]"], 3)
    assert readout.target_index(targets[None], valid[None], doubled).tolist() == [[3, 4, -1]]

    targets, valid = _word(["P", "[EOS]"], 3)
    with pytest.raises(LexlearnError, match="matches 2 row"):
        readout.target_index(targets[None], valid[None], doubled)


def test_the_pad_mask_passed_unflipped_raises():
    """Oracle: a planted mistake. `valid` is `~dec_pad_mask`, and the mask itself is the trap.

    Passed as it is, the mask marks padding as the word. Padding holds 35 in every column and
    matches no row, so the call raises where it could have returned a verdict.
    """
    from lexlearn import LexlearnError, readout

    targets, valid = _word(["P", "[EOS]"], 4)
    pad_mask = ~valid
    with pytest.raises(LexlearnError, match="matches 0 row"):
        readout.target_index(targets[None], pad_mask[None], _hand_rows())


# --------------------------------------------------------------------------
# Right or wrong, one position
# --------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_every_feature_on_the_target_side_is_right(rule):
    """Oracle: logic. Fact (a) of the readout contract.

    With every feature on the target's side of one half, each log odds the target owns is
    positive and each it does not own is negative. Any other row either lacks an owned
    feature or adds an unowned one, so it scores strictly less. This holds for any table of
    distinct rows, so it is tried on a random one with every row as the target, in three
    regimes of how far the outputs sit from one half.

    The mixed regime puts log odds of 1e-06 beside log odds of 40. A sum in float32 loses the
    small ones and ties, so this also fails if the scores are not float64.
    """
    rows = _random_table(np.random.default_rng(11))
    assert not rows[0].any(), "the row with no feature on is planted"
    _check_target_side_is_right(rows, rule, seed=12)


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_every_feature_on_a_rival_side_is_wrong(rule):
    """Oracle: logic, and the counterpart that shows the test above can fail.

    Take a target and a rival one bit away. Put every feature on the rival's side. By fact
    (a) the rival is then strictly first, so the target cannot be: the position is wrong for
    the target and right for the rival, however slightly the one feature leans.
    """
    rows = _random_table(np.random.default_rng(11))
    assert _check_rival_side_is_wrong(rows, rule, seed=13) >= 80


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_p_with_voice_raised_reads_as_b(rule):
    """Oracle: hand computation. Fact (b) of the readout contract.

    B owns labial, stop and voice. P owns labial and stop. With P said at 0.9 and 0.1 and
    voice raised to 0.6, B leads P by `log 1.5` in log odds and by `2 * 0.6 - 1 = 0.2` in the
    Euclidean score. So a P target is wrong and a B target is right. With voice at 0.4 the
    gaps change sign and the verdicts swap: the control.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    gap = {"log_odds": math.log(1.5), "euclidean": 0.2}[rule]
    for voice, p_right in ((0.6, False), (0.4, True)):
        z = np.full((1, WIDTH), _logit(0.1))
        z[0, [LABIAL, STOP]] = _logit(0.9)
        z[0, VOICE] = _logit(voice)

        scores = readout.row_scores(torch.from_numpy(z[0]), rows, rule)
        lead = float(scores[_k("B")] - scores[_k("P")])
        assert lead == pytest.approx(-gap if p_right else gap, abs=1e-12)
        assert int(scores.argmax()) == (_k("P") if p_right else _k("B"))

        assert _read(z, [_k("P")], rows.numpy(), rule).tolist() == [p_right]
        assert _read(z, [_k("B")], rows.numpy(), rule).tolist() == [not p_right]


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_an_exact_tie_is_wrong(rule):
    """Oracle: hand computation. Fact (c) of the readout contract.

    Log odds of 40 on labial and stop, -40 elsewhere, and voice at exactly 0, one half. P and
    B then score the same to the last bit: 80 and 80 in log odds, 2 and 2 in the Euclidean
    score, where 40 is past the point at which the float64 sigmoid is exactly 1. Neither is
    strictly first, so the position is wrong for a P target and wrong for a B target.

    A plain argmax breaks the tie by table order and would call one of them right. The test
    shows the equal scores first, so the verdicts are known to come from a tie.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    z = np.full((1, WIDTH), -40.0)
    z[0, [LABIAL, STOP]] = 40.0
    z[0, VOICE] = 0.0

    scores = readout.row_scores(torch.from_numpy(z[0]), rows, rule)
    assert float(scores[_k("P")]) == float(scores[_k("B")]) == float(scores.max())
    assert int(scores.argmax()) in (_k("P"), _k("B"))

    assert _read(z, [_k("P")], rows.numpy(), rule).tolist() == [False]
    assert _read(z, [_k("B")], rows.numpy(), rule).tolist() == [False]


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_an_output_of_all_zeros_reads_nothing_right(rule):
    """Oracle: hand computation. Every row scores exactly 0, so every row ties.

    Equal logits everywhere is what a dead output layer gives. All log odds are 0 and all
    probabilities one half, so each row scores 0 under both rules. No target is strictly
    first, whichever row it is.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    z = np.zeros((len(HAND), WIDTH))

    assert readout.row_scores(torch.from_numpy(z), rows, rule).abs().max() == 0.0
    assert not _read(z, np.arange(len(HAND)), rows.numpy(), rule).any()


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_an_output_that_is_not_a_number_is_wrong(rule):
    """Oracle: a planted NaN beside a clean output.

    Three positions all target P and all say P clearly. One feature of the middle one is NaN.
    That position is wrong, no error is raised, and its neighbours are untouched.
    """
    rows = _hand_rows().numpy()
    z = _side_of(rows, np.full(3, _k("P")), np.full((3, WIDTH), 9.0))
    z[1, VOICE] = np.nan

    assert _read(z, np.full(3, _k("P")), rows, rule).tolist() == [True, False, True]


def test_sharpening_changes_no_log_odds_verdict_and_some_euclidean_ones():
    """Oracle: an invariant, with the other rule as the control that breaks it. Fact (d).

    Log odds scores are linear in the log odds, so multiplying every one by 0.5, 2 or 5 can
    reorder no rows: no verdict may change, out of 20,000. The Euclidean score passes through
    a sigmoid first and is not linear, so some of its verdicts must change. If none did, this
    test could not see a change at all.

    Outputs are drawn near a target row with about six features on the wrong side, each by
    less than it would have been on the right side. About six in ten then read right, so both
    verdicts are well represented before any scaling.
    """
    rng = np.random.default_rng(20261004)
    rows = _random_table(rng)
    count = 20_000
    target = rng.integers(0, len(rows), count)
    z = _side_of(rows, target, rng.exponential(2.5, (count, WIDTH)))
    wrong_side = rng.random((count, WIDTH)) < 6.0 / WIDTH
    z = np.where(wrong_side, -z * rng.random((count, WIDTH)), z)

    plain = {rule: _read(z, target, rows, rule) for rule in ("log_odds", "euclidean")}
    for verdicts in plain.values():
        assert 0.2 < verdicts.mean() < 0.8

    for factor in (0.5, 2.0, 5.0):
        scaled = {rule: _read(z * factor, target, rows, rule) for rule in plain}
        assert int((scaled["log_odds"] != plain["log_odds"]).sum()) == 0, factor
        assert int((scaled["euclidean"] != plain["euclidean"]).sum()) > 0, factor


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_a_padded_position_is_never_right(rule):
    """Oracle: a planted output that would pass if padding were compared.

    A padded position has no target, and inside the module its index is stood in for by row
    0, the silence row. Every log odds at that position is set to -40, which is silence said
    clearly. Read as a target it would be right. It is padding, so it must be False, while
    the two real positions before it are True.
    """
    import torch

    from lexlearn import readout

    rows = _hand_rows()
    targets, valid = _word(["P", "[EOS]"], 3)
    z = torch.full((1, 3, WIDTH), -40.0, dtype=torch.float64)
    z[0, 0, [LABIAL, STOP]] = 40.0
    z[0, 1, END] = 40.0

    as_padding = readout.positions_correct(z, targets[None], valid[None], rows, rule)
    assert as_padding.dtype == torch.bool
    assert as_padding.tolist() == [[True, True, False]]

    silence, all_valid = _word(["P", "[EOS]", "_"], 3)
    as_silence = readout.positions_correct(z, silence[None], all_valid[None], rows, rule)
    assert as_silence.tolist() == [[True, True, True]]


# --------------------------------------------------------------------------
# Right or wrong, one word
# --------------------------------------------------------------------------


def _planted_words(names: list[list[str]], spoil: dict[int, tuple[int, str]]):
    """A batch of words over `HAND`, each said clearly, with planted mistakes.

    `names[b]` lists word `b`'s rows, the end mark included. `spoil[b] = (t, name)` makes
    position `t` of word `b` say `name` instead of its target. Returns `(z, targets, valid)`
    with `z` float32 `(B, T, 35)`; padded positions of `z` are NaN.
    """
    import torch

    rows = _hand_rows().numpy()
    width = max(len(word) for word in names)
    z = np.full((len(names), width, WIDTH), np.nan, dtype=np.float32)
    targets, valid = [], []
    for b, word in enumerate(names):
        said = list(word)
        if b in spoil:
            said[spoil[b][0]] = spoil[b][1]
        for t, name in enumerate(said):
            z[b, t] = np.where(rows[_k(name)] == 1, 9.0, -9.0)
        word_targets, word_valid = _word(word, width)
        targets.append(word_targets)
        valid.append(word_valid)
    return torch.from_numpy(z), torch.stack(targets), torch.stack(valid)


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_a_word_is_right_when_every_position_is_and_it_stops_in_time(rule):
    """Oracle: planted mistakes, each one position in a word otherwise said clearly.

    * `P V [EOS]`, clean: right.
    * `B [EOS]`, shorter, so padded: right. Its padding holds NaN and is never read.
    * `P V [EOS]` with the P said as B: wrong. One phoneme off.
    * `P V [EOS]` with a V where the end mark belongs: wrong. Every phoneme is right and the
      word runs on, so the length is not the target's.
    * `P [EOS]`, clean and padded: right.
    * no valid position at all: wrong. Nothing was read, so nothing was read right.
    """
    import torch

    from lexlearn import readout

    words = [["P", "V", "[EOS]"], ["B", "[EOS]"], ["P", "V", "[EOS]"], ["P", "V", "[EOS]"]]
    words += [["P", "[EOS]"], []]
    z, targets, valid = _planted_words(words, {2: (0, "B"), 3: (2, "V")})
    rows = _hand_rows()

    positions = readout.positions_correct(z, targets, valid, rows, rule)
    assert positions.tolist() == [
        [True, True, True],
        [True, True, False],
        [False, True, True],
        [True, True, False],
        [True, True, False],
        [False, False, False],
    ]

    right = readout.words_correct(z, targets, valid, rows, rule)
    assert right.dtype == torch.bool
    assert right.tolist() == [True, True, False, False, True, False]


# --------------------------------------------------------------------------
# Scoring a set of words: how the model is called
# --------------------------------------------------------------------------


class _PlantedModel:
    """Stands in for a BRIDGE model. It hands back planted logits and records each call.

    It does not compute a verdict: `score_words` has to read the logits itself. `generate`
    fails the test if it is ever reached.
    """

    def __init__(self, logits) -> None:
        self.logits = logits
        self.training = True
        self.cursor = 0
        self.calls: list[dict] = []

    def eval(self):
        self.training = False
        return self

    def generate(self, *args, **kwargs):
        raise AssertionError("score_words must never call Model.generate")

    def __call__(self, **kwargs):
        import torch

        size = kwargs["phon_dec_input"].shape[0]
        self.calls.append(
            {
                "kwargs": kwargs,
                "start": self.cursor,
                "size": size,
                "grad": torch.is_grad_enabled(),
                "training": self.training,
            }
        )
        self.cursor += size
        return {"phon": self.logits[self.cursor - size : self.cursor]}


def _planted_set():
    """Seven words with a planted pattern of verdicts, as a model, an encoding and a table."""
    import torch

    from lexlearn.bridge import Inventory

    words = [["P", "[EOS]"], ["B", "V", "[EOS]"], ["V", "[EOS]"], ["P", "B", "V", "[EOS]"]]
    words += [["B", "[EOS]"], ["V", "V", "[EOS]"], ["P", "V", "[EOS]"]]
    spoil = {1: (1, "P"), 4: (1, "V"), 5: (0, "B")}
    planted = [b not in spoil for b in range(len(words))]

    z, targets, valid = _planted_words(words, spoil)
    z = torch.nan_to_num(z, nan=0.0)
    logits = torch.stack([-z / 2, z / 2], dim=1)  # (n, 2, T, 35): off, then on

    marks = torch.arange(len(words))[:, None]
    encoding = types.SimpleNamespace(
        orthographic=types.SimpleNamespace(
            enc_input_ids=100 + marks.expand(-1, 5).clone(),
            enc_pad_mask=torch.zeros(len(words), 5, dtype=torch.bool),
        ),
        phonological=types.SimpleNamespace(
            dec_input_ids=200 + marks.expand(-1, valid.shape[1]).clone(),
            dec_pad_mask=~valid,
            phon_targets=targets,
        ),
    )
    inventory = Inventory(names=tuple(HAND), rows=_hand_rows())
    return logits, encoding, inventory, planted


@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
@pytest.mark.parametrize("batch_size", [1, 3, 7, 100])
def test_score_words_finds_the_planted_verdicts_in_order(rule, batch_size):
    """Oracle: a planted signal. Words 1, 4 and 5 of seven each have one position said wrong.

    The stand-in model returns logits and nothing else, so the verdicts are the readout's
    own. The pattern is uneven, so words returned in another order would not match it. It
    must come back the same for every batch size, with one call per batch.
    """
    import torch

    from lexlearn import readout

    logits, encoding, inventory, planted = _planted_set()
    model = _PlantedModel(logits)

    right = readout.score_words(model, encoding, inventory, rule, batch_size)

    assert right.dtype == torch.bool
    assert right.device.type == "cpu"
    assert right.tolist() == planted == [True, False, True, True, False, False, True]
    assert [call["size"] for call in model.calls] == [
        min(batch_size, 7 - start) for start in range(0, 7, batch_size)
    ]


def test_score_words_teacher_forces_each_word_on_its_own_sounds():
    """Oracle: the record of every call the stand-in model received.

    Each call must be print to sound (`task="o2p"`) with exactly the four input tensors, in
    eval mode and with gradients off. The spelling rows and the sound rows of a call must be
    the same rows of the encoding, in order: a word is decoded against its own sounds and no
    other word's. `generate` raises if reached. Afterwards gradients are back on and the model
    is still in eval mode.
    """
    import torch

    from lexlearn import readout

    logits, encoding, inventory, _ = _planted_set()
    model = _PlantedModel(logits)
    assert model.training and torch.is_grad_enabled()

    readout.score_words(model, encoding, inventory, "log_odds", 3)

    assert [call["start"] for call in model.calls] == [0, 3, 6]
    spelling, sounds = encoding.orthographic, encoding.phonological
    for call in model.calls:
        kwargs = call["kwargs"]
        rows = slice(call["start"], call["start"] + call["size"])
        assert set(kwargs) == {
            "task",
            "orth_enc_input",
            "orth_enc_pad_mask",
            "phon_dec_input",
            "phon_dec_pad_mask",
        }
        assert kwargs["task"] == "o2p"
        assert torch.equal(kwargs["orth_enc_input"], spelling.enc_input_ids[rows])
        assert torch.equal(kwargs["orth_enc_pad_mask"], spelling.enc_pad_mask[rows])
        assert torch.equal(kwargs["phon_dec_input"], sounds.dec_input_ids[rows])
        assert torch.equal(kwargs["phon_dec_pad_mask"], sounds.dec_pad_mask[rows])
        assert call["grad"] is False
        assert call["training"] is False

    assert torch.is_grad_enabled()
    assert model.training is False


def test_score_words_refuses_a_batch_size_below_one_and_an_unknown_rule():
    """Oracle: the two programming errors, each raised before any verdict is returned."""
    from lexlearn import readout

    logits, encoding, inventory, _ = _planted_set()
    for batch_size in (0, -4):
        with pytest.raises(ValueError, match="batch_size"):
            readout.score_words(_PlantedModel(logits), encoding, inventory, "log_odds", batch_size)
    with pytest.raises(ValueError, match="unknown readout rule"):
        readout.score_words(_PlantedModel(logits), encoding, inventory, "nearest", 3)


def test_importing_readout_loads_neither_torch_nor_bridge(python_executable):
    """Oracle: `sys.modules` of a fresh interpreter, with a planted import as the control.

    The module imports torch inside its functions and nothing from BRIDGE. The control
    imports torch outright in the same kind of process and must be seen.
    """
    import subprocess

    def loaded(statement: str) -> list[str]:
        code = f"import sys; {statement}; print(*sorted({{'torch', 'bridge'}} & set(sys.modules)))"
        done = subprocess.run(
            [python_executable, "-c", code], capture_output=True, text=True, check=True
        )
        return done.stdout.split()

    assert loaded("import lexlearn.readout") == []
    assert loaded("import lexlearn.readout, torch") == ["torch"]


# --------------------------------------------------------------------------
# On BRIDGE's own table and a real tiny model. CPU.
# --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tokenizer():
    """The one tokenizer of this module, built after the device is set to the CPU."""
    from lexlearn import bridge

    bridge.configure_bridge_device("cpu")
    return bridge.make_tokenizer()


def _forward(model, encoding):
    """Print-to-sound logits `(B, 2, T, 35)`, teacher forced on each word's own sounds."""
    import torch

    with torch.no_grad():
        return model(
            task="o2p",
            orth_enc_input=encoding.orthographic.enc_input_ids,
            orth_enc_pad_mask=encoding.orthographic.enc_pad_mask,
            phon_dec_input=encoding.phonological.dec_input_ids,
            phon_dec_pad_mask=encoding.phonological.dec_pad_mask,
        )["phon"]


@pytest.fixture(scope="module")
def taught(tokenizer):
    """A tiny model that reads some of `WORDS` right and some wrong: `(model, encoding)`.

    An untaught model reads no word right, and a comparison of nothing but False could not
    fail. So the model is given 300 full-batch steps on the twelve `TAUGHT` words, with
    BRIDGE's own loss (cross entropy over the two logits, padding ignored: pinned in
    tests/test_bridge_contract.py). The six other words are never shown. This is a planted
    signal, not a training run: about two seconds on the CPU.
    """
    import torch

    from lexlearn import bridge
    from lexlearn.config import LearnerConfig

    learner = LearnerConfig(
        name="tiny",
        d_model=32,
        nhead=2,
        encoder_layers=1,
        decoder_layers=1,
        mixing_layers=1,
        d_embedding=2,
    )
    encoding = bridge.encode_words(tokenizer, WORDS)
    lesson = bridge.take(encoding, torch.tensor([WORDS.index(word) for word in TAUGHT]))
    model = bridge.build_model(learner, tokenizer, 7)
    torch.manual_seed(7)  # building the model reseeded the process: this is the dropout stream
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    for _ in range(300):
        model.train()
        optimizer.zero_grad()
        logits = model(
            task="o2p",
            orth_enc_input=lesson.orthographic.enc_input_ids,
            orth_enc_pad_mask=lesson.orthographic.enc_pad_mask,
            phon_dec_input=lesson.phonological.dec_input_ids,
            phon_dec_pad_mask=lesson.phonological.dec_pad_mask,
        )["phon"]
        loss = torch.nn.functional.cross_entropy(
            logits, lesson.phonological.phon_targets, ignore_index=35
        )
        loss.backward()
        optimizer.step()
    return model.eval(), encoding


@pytest.mark.bridge
@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_on_bridge_s_table_the_target_side_is_right_and_a_rival_side_wrong(tokenizer, rule):
    """Oracle: logic, as in the two fast tests, here on BRIDGE's 86 phonemes and the end mark.

    Every one of the 87 rows is the target in turn, silence and the end mark included. Then
    every pair of rows one bit apart is tried from the rival's side. P and B are one such
    pair, and so are silence and the end mark.
    """
    from lexlearn import bridge

    inventory = bridge.phoneme_inventory("cpu")
    rows = inventory.rows.numpy()
    assert rows.shape == (87, WIDTH)

    _check_target_side_is_right(rows, rule, seed=21)
    assert _check_rival_side_is_wrong(rows, rule, seed=22) >= 4

    one_bit_apart = {
        (inventory.names[t], inventory.names[r])
        for t in range(87)
        for r in range(87)
        if np.abs(rows[t] - rows[r]).sum() == 1
    }
    assert {("P", "B"), ("B", "P"), ("_", "[EOS]"), ("[EOS]", "_")} <= one_bit_apart


@pytest.mark.bridge
@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_on_bridge_s_table_one_wrong_feature_is_wrong_only_when_a_row_owns_it(tokenizer, rule):
    """Oracle: BRIDGE's table, and the brute-force loop over its rows.

    Two outputs, each a phoneme said at 0.9 and 0.1 with one feature it does not own raised
    to 0.6. Feature by feature both are wrong.

    * P with voice raised. P plus voice is B, so the position reads as B: wrong for P.
    * K with labial raised. No row is K plus labial, so K is still nearest: right for K.

    The nearest row is the phoneme said, and a feature on the wrong side costs the position
    only when it turns the pattern into another row's.
    """
    import torch

    from lexlearn import bridge

    inventory = bridge.phoneme_inventory("cpu")
    rows = inventory.rows.numpy()
    p, b, k = (inventory.names.index(name) for name in ("P", "B", "K"))
    (voice,) = np.flatnonzero(rows[b] != rows[p])
    assert rows[p, LABIAL] == 1 and rows[k, LABIAL] == 0
    with_labial = rows[k].copy()
    with_labial[LABIAL] = 1
    assert not (rows == with_labial).all(axis=1).any()

    z = np.where(rows[[p, k]] == 1, _logit(0.9), _logit(0.1))
    z[0, voice] = _logit(0.6)
    z[1, LABIAL] = _logit(0.6)
    assert ((z > 0) != (rows[[p, k]] == 1)).sum(axis=1).tolist() == [1, 1]

    assert _read(z, [p, k], rows, rule).tolist() == [False, True]
    assert _read(z, [b, k], rows, rule).tolist() == [True, True]

    rows_as_targets = inventory.rows[[p, k]].long()[None]
    by_hand, _ = _by_hand(
        torch.from_numpy(z)[None],
        rows_as_targets,
        torch.ones(1, 2, dtype=torch.bool),
        inventory.rows,
        rule,
    )
    assert by_hand.tolist() == [[False, True]]


@pytest.mark.bridge
def test_target_index_names_each_phoneme_of_real_words(tokenizer):
    """Oracle: each word's pronunciation in BRIDGE's dictionary.

    Read through `target_index`, the valid positions of a word name its phonemes in order and
    then the end mark. Every padded position is -1, and there are padded positions to check.
    The unflipped pad mask raises on real encodings too.
    """
    from lexlearn import LexlearnError, bridge, readout

    inventory = bridge.phoneme_inventory("cpu")
    sounds = bridge.encode_words(tokenizer, WORDS).phonological
    valid = ~sounds.dec_pad_mask

    index = readout.target_index(sounds.phon_targets, valid, inventory.rows)

    assert int((~valid).sum()) > 0
    assert bool((index[~valid] == -1).all())
    assert bool((index[valid] >= 0).all())
    for b, word in enumerate(WORDS):
        expected = [*bridge.pronunciation(tokenizer, word), "[EOS]"]
        assert int(valid[b].sum()) == len(expected)
        assert [inventory.names[k] for k in index[b][valid[b]].tolist()] == expected

    with pytest.raises(LexlearnError, match="matches 0 row"):
        readout.target_index(sounds.phon_targets, sounds.dec_pad_mask, inventory.rows)


@pytest.mark.bridge
@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_score_words_equals_the_readout_applied_by_hand(tokenizer, taught, rule):
    """Oracle: one forward pass made here, read by the loop reference `_by_hand`. Fact (f).

    The pass is BRIDGE's own print to sound on all eighteen words. The log odds are taken
    here as `on - off`, the target of each position is found by its bits, and each row is
    scored in a loop. `positions_correct`, `words_correct` and `score_words` must give the
    same verdicts, bit for bit.

    The verdicts must be a real mix, or equality would say nothing: most taught words right
    and most untaught words wrong. The model was fitted with "on" as class 1, so the same pass
    read with on and off exchanged must read no word right: the log odds have the right sign.

    `score_words` is called on a model in train mode and must leave it in eval mode.
    """
    import torch

    from lexlearn import bridge, readout

    model, encoding = taught
    inventory = bridge.phoneme_inventory("cpu")
    sounds = encoding.phonological
    targets, valid = sounds.phon_targets, ~sounds.dec_pad_mask

    logits = _forward(model, encoding)
    assert tuple(logits.shape) == (len(WORDS), 2, valid.shape[1], WIDTH)
    z = logits[:, 1] - logits[:, 0]
    positions, words = _by_hand(z, targets, valid, inventory.rows, rule)

    is_taught = np.array([word in TAUGHT for word in WORDS])
    assert int(words[is_taught].sum()) >= 9, "the fit did not take: too few taught words right"
    assert int(words[~is_taught].sum()) <= 2, "untaught words read right: no mix to compare"

    assert torch.equal(readout.log_odds(logits), z)
    by_position = readout.positions_correct(z, targets, valid, inventory.rows, rule)
    assert by_position.numpy().tolist() == positions.tolist()
    by_word = readout.words_correct(z, targets, valid, inventory.rows, rule)
    assert by_word.numpy().tolist() == words.tolist()

    model.train()
    scored = readout.score_words(model, encoding, inventory, rule, len(WORDS))
    assert model.training is False
    assert scored.dtype == torch.bool
    assert scored.numpy().tolist() == words.tolist()

    exchanged = readout.words_correct(-z, targets, valid, inventory.rows, rule)
    assert not bool(exchanged.any())


@pytest.mark.bridge
@pytest.mark.parametrize("rule", ["log_odds", "euclidean"])
def test_batch_size_changes_no_verdict(tokenizer, taught, rule):
    """Oracle: an invariant, read against a noise floor measured here.

    Batch mates change the arithmetic of a forward pass and so move every score a little.
    The test first measures both sides: how far scoring one word at a time moves a score
    from scoring all eighteen together, and the smallest gap between a target's score and
    its best rival. The gap must be at least 100 times the move, or equal verdicts would be
    luck. (Measured on the CPU at BRIDGE `32b66a45`, torch 2.13.0: moves up to 2e-05, gaps
    from 0.2 up.) Then every batch size must give the verdicts of the single batch.
    """
    import torch

    from lexlearn import bridge, readout

    model, encoding = taught
    inventory = bridge.phoneme_inventory("cpu")
    sounds = encoding.phonological
    targets, valid = sounds.phon_targets, ~sounds.dec_pad_mask
    count = len(WORDS)

    together = readout.row_scores(readout.log_odds(_forward(model, encoding)), inventory.rows, rule)
    one_at_a_time = torch.cat(
        [
            readout.row_scores(
                readout.log_odds(_forward(model, bridge.take(encoding, torch.tensor([b])))),
                inventory.rows,
                rule,
            )
            for b in range(count)
        ]
    )
    move = float((one_at_a_time - together)[valid].abs().max())
    at = readout.target_index(targets, valid, inventory.rows).clamp(min=0).unsqueeze(-1)
    own = together.gather(-1, at).squeeze(-1)
    best_other = together.scatter(-1, at, float("-inf")).amax(dim=-1)
    gap = float((own - best_other)[valid].abs().min())
    assert move < gap / 100, f"scores move by {move:.2e} and the smallest gap is {gap:.2e}"

    single = readout.score_words(model, encoding, inventory, rule, count)
    assert 0 < int(single.sum()) < count
    for batch_size in (1, 3, 5, 7, count - 1, 1000):
        batched = readout.score_words(model, encoding, inventory, rule, batch_size)
        assert batched.tolist() == single.tolist(), batch_size
