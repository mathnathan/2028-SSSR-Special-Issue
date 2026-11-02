"""Stage 2, correct decoding: a position read as its nearest phoneme.

BRIDGE's decoder does not emit a phoneme label. At each position it emits 35 features, and for
each feature two logits: off and on. The outline (Stage 0, used by Stage 2) reads a position
as the nearest phoneme in feature space and calls a word correct when every position reads as
its target: same length, every phoneme right. This module is that rule, and its verdicts are
the right-or-wrong curves that `lexlearn.acquisition` turns into acquisition points.

The candidates are the rows of `lexlearn.bridge.phoneme_inventory`: the 86 phonemes and the
end mark. "Nearest" has two meanings here and `readout.rule` in the config picks one. The
paper uses `log_odds` (outline, Stage 2), because its verdicts do not move with how sharp a
learner's outputs are. `euclidean` is kept for comparison.

* `log_odds`: the most probable row. A row's score is the sum of the log odds of the features
  it owns. Making every output sharper or flatter by one factor changes no verdict.
* `euclidean`: the row at the smallest distance from the 35 feature probabilities. The same
  sharpening can change its verdict.

The traps. Each one gives a verdict and no error.

* **Logits, not probabilities.** Everything starts from the log odds `on - off`. A stored
  float32 probability is exactly 1.0 from a log odds of 17 upward, and the ranking of rows is
  gone with it.
* **float64.** Scores are summed in float64. In float32 a feature that sits just on one side
  of one half is lost beside a confident one, and two rows tie that should not.
* **A tie is wrong.** The target must score strictly above every other row. Batch mates and
  padding move a logit by a few parts in ten million, the rounding of float32, so a tie
  broken by position in the table would be decided by that rounding.
* **Padding is never compared.** A padded target holds 35 in every column. It is no phoneme.
* **A target is read from its bits.** The row id in the decoder input beside it lives in
  another numbering (`lexlearn.bridge`, "Two id spaces").
* **Teacher forcing on the word's own sounds.** One pass, print to sound, against the word's
  own true prefix. Never `Model.generate`, and never one word against another word's sounds.

torch is imported inside functions, so this module imports in a bare interpreter. It imports
nothing from BRIDGE: the model and the encoding arrive as arguments.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from lexlearn import LexlearnError

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import torch
    from bridge import BridgeEncoding, Model

    from lexlearn.bridge import Inventory

__all__ = [
    "RULES",
    "log_odds",
    "positions_correct",
    "row_scores",
    "score_words",
    "target_index",
    "words_correct",
]

#: What "nearest" can mean. The same names `ReadoutConfig.rule` accepts.
RULES: Final[tuple[str, ...]] = ("log_odds", "euclidean")


def log_odds(logits: torch.Tensor) -> torch.Tensor:
    """The log odds that each feature is on: `(B, 2, T, 35)` to `(B, T, 35)`.

    BRIDGE's print-to-sound head gives two logits per feature on axis 1. Index 1 is "on" and
    index 0 is "off", so the log odds are `logits[:, 1] - logits[:, 0]`. Positive means the
    feature is more likely on than off, and zero means exactly one half.

    Taken the other way round the result has the same shape and reads every feature as its
    opposite. A tensor with the pair on another axis raises `ValueError`.
    """
    if logits.ndim != 4 or logits.shape[1] != 2:
        raise ValueError(
            f"logits must be (B, 2, T, features) with off and on along axis 1, "
            f"got {tuple(logits.shape)}"
        )
    return logits[:, 1] - logits[:, 0]


def row_scores(z: torch.Tensor, rows: torch.Tensor, rule: str) -> torch.Tensor:
    """How near each candidate row is to an output: `(..., 35)` and `(K, 35)` to `(..., K)`.

    `z` holds log odds and `rows` the candidates' bits. Higher is nearer. The result is
    float64 on `z`'s device, whatever the inputs were.

    * `"log_odds"`: the sum of `z` over the features the row owns, `z @ rows.T`. With
      independent features the log probability of a row is this sum plus `sum log(1 - p)`,
      which is the same for every row. So the top row is the most probable phoneme. Scores
      are linear in `z`: multiplying every `z` by one positive number reorders nothing.
    * `"euclidean"`: with `p = sigmoid(z)`, `2 * p @ row - row.sum()`. The squared distance
      from `p` to a row is `|p|^2` minus this score, so the top row is the nearest one.

    Scores of different rules are on different scales. Compare rows within a rule only.

    The row with no feature on, the silence symbol `_`, scores 0 under both rules whatever
    the output. It is the top row whenever every other row scores below 0.

    Two limits of the arithmetic. A float64 sum keeps about 16 digits, so a term below about
    2e-16 of the sum it joins is lost and the two rows it separates tie. And `sigmoid` in
    float64 is exactly 1.0 from about 37 upward: beyond that the Euclidean rule sees a
    feature as fully on, and the log odds rule still ranks by how far beyond.

    `ValueError` for a rule that is not in :data:`RULES`.
    """
    owned = rows.to(z.device).double()
    z = z.double()
    if rule == "log_odds":
        return z @ owned.T
    if rule == "euclidean":
        return 2.0 * (z.sigmoid() @ owned.T) - owned.sum(dim=-1)
    raise ValueError(f"unknown readout rule {rule!r}; the rules are {RULES}")


def target_index(targets: torch.Tensor, valid: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Which candidate row each target is: `(B, T, 35)` to int64 `(B, T)`, -1 where not valid.

    `targets` is `encoding.phonological.phon_targets`: 0 and 1 at a valid position and 35 in
    every column of a padded one. `valid` is `~encoding.phonological.dec_pad_mask`, True at
    the positions that belong to the word. A word of `P` phonemes has `P + 1` of them, and the
    last is the end mark, column 32 alone.

    The index is found by matching all of a target's bits against `rows`. It is an index into
    `rows` and nothing else: not a row id of BRIDGE's table, and never taken from the decoder
    input.

    Raises `LexlearnError` when a valid target matches no row, or more than one. No row means
    the word holds something that is not a candidate, or `valid` was passed the wrong way
    round: the pad mask itself marks padding as valid, and padding matches nothing. More than
    one means `rows` repeats a row, and then no position could ever be read as it.
    """
    equal = (targets.unsqueeze(-2) == rows.to(targets)).all(dim=-1)
    matches = equal.sum(dim=-1)
    unreadable = valid & (matches != 1)
    if bool(unreadable.any()):
        first = tuple(unreadable.nonzero()[0].tolist())
        on = targets[first].nonzero().flatten().tolist()
        raise LexlearnError(
            f"{int(unreadable.sum())} valid target position(s) do not match exactly one of the "
            f"{rows.shape[0]} candidate rows. The first is at {first} (word, position): its "
            f"nonzero columns are {on} and it matches {int(matches[first])} row(s). Check that "
            "the words passed `bridge.screen_words`, that `valid` is `~dec_pad_mask`, and that "
            "the rows come from `bridge.phoneme_inventory`"
        )
    return equal.byte().argmax(dim=-1).masked_fill(~valid, -1)


def positions_correct(
    z: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, rows: torch.Tensor, rule: str
) -> torch.Tensor:
    """Is each position read as its target? Bool `(B, T)`, False wherever `valid` is False.

    A position is right when its target's row scores **strictly** above every other row
    (:func:`row_scores`). A tie is wrong, and so is an output that is not a number.

    This is more lenient than asking every feature to sit on the target's side of one half.
    That stricter state always passes here. An output with one feature on the wrong side
    passes too when no other row comes nearer, and fails when the changed pattern is another
    row's: P with voice raised is read as B.

    What is at a padded position is never looked at: its target is not a phoneme and its
    verdict is False.
    """
    scores = row_scores(z, rows, rule)
    at = target_index(targets, valid, rows).clamp(min=0).unsqueeze(-1)
    own = scores.gather(-1, at).squeeze(-1)
    best_other = scores.scatter(-1, at, float("-inf")).amax(dim=-1)
    return valid & (own > best_other)


def words_correct(
    z: torch.Tensor, targets: torch.Tensor, valid: torch.Tensor, rows: torch.Tensor, rule: str
) -> torch.Tensor:
    """Is each word read right? Bool `(B,)`: every valid position correct.

    The last valid position is the end mark, so a right word stopped where it should. That
    makes the verdict the outline's 1:1 match: same length and every phoneme right. One wrong
    position, anywhere, makes the word wrong.

    A row with no valid position is False. An empty check would otherwise pass, and a word
    nothing was asked of would count as read.
    """
    right = positions_correct(z, targets, valid, rows, rule)
    return (right | ~valid).all(dim=-1) & valid.any(dim=-1)


def score_words(
    model: Model, encoding: BridgeEncoding, inventory: Inventory, rule: str, batch_size: int
) -> torch.Tensor:
    """Right or wrong for every word of `encoding`: bool `(n,)` on the CPU, in encoding order.

    Teacher forcing on each word's own sounds. One forward pass per batch on BRIDGE's
    print-to-sound pathway (`o2p`): the decoder is given the word's true phonemes up to each
    position and its `P + 1` outputs are read by :func:`words_correct`. Nothing is fed back
    and nothing decides when to stop.

    The model is put in eval mode and **left there**, and the pass runs without gradients.
    A training loop must call `model.train()` again before its next step.

    `batch_size` is throughput only. Batches keep the encoding's full width, so batch mates
    are the one thing that differs, and they move a logit by rounding alone.

    `Model.generate` is never used: it feeds back a thresholded feature vector that need not
    be any phoneme. And a word is never decoded against another word's sounds.
    """
    import torch

    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    spelling, sounds = encoding.orthographic, encoding.phonological
    verdicts: list[torch.Tensor] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, sounds.dec_input_ids.shape[0], batch_size):
            batch = slice(start, start + batch_size)
            logits = model(
                task="o2p",
                orth_enc_input=spelling.enc_input_ids[batch],
                orth_enc_pad_mask=spelling.enc_pad_mask[batch],
                phon_dec_input=sounds.dec_input_ids[batch],
                phon_dec_pad_mask=sounds.dec_pad_mask[batch],
            )["phon"]
            verdicts.append(
                words_correct(
                    log_odds(logits),
                    sounds.phon_targets[batch],
                    ~sounds.dec_pad_mask[batch],
                    inventory.rows,
                    rule,
                ).cpu()
            )
    return torch.cat(verdicts)
