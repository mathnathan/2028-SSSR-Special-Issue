"""Stage 2, training: the replicates of one learner, trained as one stacked model.

A stack is the replicates of one learner configuration that train together
(`lexlearn.design.stack_specs`), and a **member** is one of them: a whole run, with its own
starting weights and its own order of words. This module is the engine and nothing else. It
builds the members, takes one update of all of them at a time, and hands any one of them
back as a plain BRIDGE model. It knows no words table, no checkpoint grid and no file. Which
words form a batch, the learning rate of an update, when a member is scored and when it
stops are the caller's.

**BRIDGE's model is not changed.** Each member is built alone by
`lexlearn.bridge.build_model`, from its own starting seed and from nothing else. The
members' weights are then stacked along a new first axis: `params[name]` is `(M, ...)` and
row `m` is member `m`'s tensor. `M` is how many members the stack has: the design's `S`
replicates of a learner divided by its `K` stacks (`lexlearn.design.stack_specs`). `m` is a
member's position in the stack, 0 to `M - 1`, and not its seed: with 24 seeds in 2 stacks,
position 0 of the second stack is seed 13. One forward pass and one backward pass run every
member through `torch.func.vmap` over `torch.func.functional_call`, each on its own row of
weights and its own batch, and one AdamW holds the stacked tensors. Stacking is for speed
alone: the members of a stack cost one pass through the model's kernels, where trained
apart they cost one each.

**What a member shares with its mates.** No weight, no batch, no loss, no gradient and no
update. Member `m`'s loss is a function of row `m` and of batch `m` alone, so the gradient
of the summed loss holds, in row `m`, the gradient of member `m`'s own loss. AdamW works
entry by entry, so a stacked tensor moves as `M` separate ones would. What the members do
share is the generator behind their dropout masks, the learning rate of the step, and the
clock. The masks themselves are not shared. `vmap` draws every member its own entries of
that one stream, so the masks are independent between members. Which entries a member gets
depends on the stack's dropout seed, on how many members the stack has and on the member's
place in it. Measured on a tiny learner: two more members in the stack moved a member's
first loss by 1.7e-03 and the other place in a stack of two by 1.4e-03, where another
dropout seed moved it by 3.8e-03. With dropout off none of the three moved it by one bit.
That holds from two members to sixteen, where neither the size nor the place moved one bit
of a member's losses or weights over 20 updates. A stack of one member is the exception: it
does not do the arithmetic of a larger stack bit for bit. With dropout off its first
gradient stood 1.5e-07 of its largest entry from the same member's in a stack of two, where
reversing the rows of its batch moved it 2.0e-07.

The traps. Without its guard each of the first four gives a number and no error.

* **Building a model reseeds torch.** `Model.__init__` seeds torch from the starting-weight
  seed, so after the last member is built the generator sits where that member's seed left
  it. :class:`Stacked` seeds it from the stack's dropout seed as the last thing its
  constructor does. A model built afterwards, by `build_model` or `load_weights`, rewinds
  the stream the masks come from.
* **The base module's own weights are never read.** The forward pass runs through one
  member's module, the base, with a row of the stacked weights passed in beside it. A tensor
  missing from what is passed in would be read from the base instead, the same for every
  member. So the base's own weights are set to not-a-number: a path that read one would
  give a loss that is not a number.
* **A member's loss is over its own cells.** BRIDGE's loss is a mean over the target cells
  that are not padding. One mean over the stack would divide every member's loss by a count
  that its mates' batches set. :func:`member_losses` divides each member's sum by its own
  count. Measured on a tiny learner at its starting weights, for three members with 1,995,
  3,185 and 2,345 cells: one mean over the stack stood 5e-03 to 4e-02 from their own losses.
* **The sum of the losses, not their mean, is what the backward pass starts from.** Row `m`
  of the gradient is then the gradient of member `m`'s own loss, at its own scale, as if
  the member were the only model there. A mean would shrink every gradient by `M`, and
  AdamW is not blind to scale: its `eps` is added to the gradient's size as it stands.
* **Two id spaces.** :func:`cut` hands back the decoder inputs as row ids and the targets as
  feature columns (`lexlearn.bridge`, "Two id spaces"). The padding a loss must skip is the
  feature-space one, column 35, read off the model's own vocabulary. Row 90 is padding in
  the other space. Handed that, the loss raises, because 35 is then read as a class.
* **The plain attention kernel, on every device.** For a masked attention call on CUDA
  torch picks a fused kernel whose backward pass fails under `vmap` ("LSE is not correctly
  aligned"). Every step therefore runs inside `sdpa_kernel([SDPBackend.MATH])`: matmul,
  softmax, dropout, matmul. The CPU is held to it as well, so a stack does the same
  arithmetic wherever it trains. With dropout on, as a stack trains, the switch changed no
  bit there: after 50 updates of a stack of three on torch's default kernel, 0 of its
  282,969 weights differed. With dropout off, as the tests compare, it is not inert. Torch
  then takes a fused kernel of its own on the CPU
  (`_scaled_dot_product_flash_attention_for_cpu`), and one update on it left 2,895 of a
  member's 94,323 weights with other bits.
* **Nothing is read off the device during a step.** A loss read in Python makes the card
  wait for the step to finish. The losses stay where they are: `loss_sum` adds them up and
  `bad` remembers a loss that was not finite, until the caller reads them.
* **Every member takes every step.** There is no way to stop one. A member whose rows of
  the gradient were zeroed would still be moved by AdamW's running mean of its past
  gradients.
* **The member handed back is a copy.** :meth:`Stacked.member` copies one member's rows
  into a plain BRIDGE model that carries that member's own configuration, so the weights
  file saved from it names its own starting seed. It is in eval mode: a pass through it
  draws no dropout mask, so it takes nothing from the generator the stack's masks come from.

**Compiled, on the card.** A stack built with `compile=True` runs its loss function through
`torch.compile`: the forward pass of every member and their losses become kernels made for
these shapes. The backward pass and AdamW are as before. Whether to compile is the caller's
choice (`lexlearn.train` compiles on a CUDA device and nowhere else). Measured on the study's
card with torch's deterministic algorithms on, on stacks of four tiny learners unless said:

* the first update compiles, and no later update does. A batch of another shape would
  compile again, and no update of a stack has one;
* the losses are the plain stack's to rounding. With dropout off, from the same weights and
  batches, 160 losses stood at most 1.8e-07 from the plain ones, where the plain stack stood
  1.2e-07 from itself with each batch's rows reversed;
* the members stay apart. With one member on another batch stream, its mates' weights and
  losses did not move by one bit over 16 updates, with dropout on;
* a compiled stack repeats to the last bit: built twice in one process, after twelve
  compiled stacks were built and dropped before it, and, for stacks of 12 of the pilot's
  learners over 2,000 updates, across processes and across two compilations that chose
  other kernel settings. Without the deterministic switch it does not repeat.

A compiled stack deals its masks in another way than a plain one, so from the same seeds the
two are different draws of the dropout noise. Compiling makes an update of a stack of 12
about 2.5 times faster for the pilot's learners. The first update pays for it: 25 to 65 s
with torch's compile cache empty, 4 to 6 s when an earlier process filled it, and about 2 s
for a later stack of the same learner in one process.

The measured facts in these docstrings were taken at BRIDGE commit `32b66a45`, torch 2.13.0,
on the CPU at one thread, and the compiled ones on an RTX 5080 with CUDA 13.0. "A tiny
learner" is `tiny_a` of `configs/smoke.yaml` on 32 words of two to seven phonemes, in batches
of 16. The failure of the fused kernel under `vmap` was seen on one CUDA device.

torch and BRIDGE are imported inside functions, so this module imports in a bare interpreter.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING

from lexlearn import bridge

if TYPE_CHECKING:  # pragma: no cover - annotations only
    import torch
    from bridge import BridgeEncoding, BridgeTokenizer, Model

    from lexlearn.config import LearnerConfig, ScheduleConfig

__all__ = ["Stacked", "cut", "member_losses"]


def cut(
    encoding: BridgeEncoding, index: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every member's batch at once: five tensors, each `(M, B, ...)`.

    `index` is `(M, B)` row numbers into `encoding`, and row `m` is member `m`'s batch. Row
    `m` of each tensor returned is what `lexlearn.bridge.take(encoding, index[m])` holds in
    the field of the same name. `take` itself refuses a 2-D index: a BRIDGE encoding is one
    batch of sequences, never a stack of batches.

    In order: the letters and their padding mask (`enc_input_ids`, `enc_pad_mask`), the
    decoder inputs and their padding mask (`dec_input_ids`, `dec_pad_mask`), and the targets
    (`phon_targets`). The decoder inputs are **row ids** and the targets are **feature
    bits**, `(M, B, T)` and `(M, B, T, 35)`.

    The tensors keep the width of the whole encoding, as a batch cut by `take` does.
    """
    spelling, sounds = encoding.orthographic, encoding.phonological
    return (
        spelling.enc_input_ids[index],
        spelling.enc_pad_mask[index],
        sounds.dec_input_ids[index],
        sounds.dec_pad_mask[index],
        sounds.phon_targets[index],
    )


def member_losses(logits: torch.Tensor, targets: torch.Tensor, pad: int) -> torch.Tensor:
    """BRIDGE's print-to-sound loss, one for each member: `(M,)`.

    `logits` is `(M, B, 2, T, 35)` and `targets` is `(M, B, T, 35)`: feature bits, with
    `pad` in every column of a padded position. `pad` is the padding id of the **feature**
    space, 35.

    For one batch BRIDGE takes `cross_entropy(logits, targets, ignore_index=pad)`: the mean
    over the cells whose target is not padding. Here the same cells are summed member by
    member and each sum is divided by that member's own count of cells. So a member's loss
    is the loss BRIDGE gives its batch alone, to rounding, and it holds no term and no count
    from another member's batch.
    """
    from torch.nn.functional import cross_entropy

    members = logits.shape[0]
    cells = cross_entropy(
        logits.flatten(0, 1), targets.flatten(0, 1), ignore_index=pad, reduction="none"
    )
    return cells.view(members, -1).sum(dim=1) / (targets != pad).view(members, -1).sum(dim=1)


class Stacked:
    """The members of one stack, as one stacked model that trains them together.

    `learner` is the configuration every member is a replicate of. `init_seeds` are the
    members' starting-weight seeds, in stack order: position `m` is the member built from
    `init_seeds[m]`. `tokenizer` is the process's one tokenizer, built after the device was
    configured. `taught` is the encoding of the learner's training words, the one
    :meth:`step` cuts every batch from. `dropout_seed` is the stack's own
    (`lexlearn.design.StackSpec`). Of `schedule` the constructor reads `weight_decay` and
    `peak_rate`.

    What it holds:

    * `params`: the stacked weights. `params[name]` is `(M, ...)` and row `m` is member
      `m`'s tensor, bit for bit the tensor `lexlearn.bridge.build_model` gave it until the
      first step moves it. The names are those of the model's `named_parameters`.
    * `optimizer`: one `torch.optim.AdamW` over those tensors, built as BRIDGE's training
      pipeline builds its own: a learning rate, `schedule.weight_decay`, and torch's
      defaults for the rest. It is built at `schedule.peak_rate` and no update runs at a
      rate the constructor chose: :meth:`step` writes the rate it is handed first.
    * `loss_sum`: `(M,)` float64 on the device, the sum of each member's losses since it
      was last zeroed. The caller reads it at a checkpoint and zeroes it in place.
    * `bad`: `(M,)` bool on the device. `bad[m]` turns True at the first step where member
      `m`'s loss is not finite, and stays True. It is of the loss a step was taken from
      and says nothing of the weights the step leaves behind: measured on a tiny learner
      at learning rates that blow it up, in 6 of 48 blow-ups the weights stopped being
      finite one step before the flag turned. The trainer reads both at a checkpoint
      (`lexlearn.train`).
    * `device`: where the stack lives, the device BRIDGE was configured for.
    * `compiled`: whether the loss function runs through `torch.compile`, as `compile` asked.

    Torch's generator is seeded from `dropout_seed` when the constructor returns, so the
    stack must be the last BRIDGE object built before it trains.

    **`compile`**, keyword only. When true, the loss function every update calls is wrapped
    as `torch.compile(losses, dynamic=False, isolate_recompiles=True)`, after everything else
    the constructor does. `dynamic=False` makes kernels for the shapes of the first update
    and for no other. `isolate_recompiles=True` gives this stack its own compiled code, so a
    stack built later in the process compiles for itself. Wrapping compiles nothing and draws
    nothing from torch's generators: compiling waits for the first update, and the stream
    the masks come from still starts at `dropout_seed`. Measured on the card: the first
    update, compile included, moved 0 bytes of torch's own generator. The masks themselves
    are drawn another way when compiled, so a compiled stack and a plain one from the same
    seeds are two draws of the dropout noise.

    `ValueError` when two members share a starting seed: they would be one run twice.
    """

    def __init__(
        self,
        learner: LearnerConfig,
        init_seeds: Sequence[int],
        tokenizer: BridgeTokenizer,
        taught: BridgeEncoding,
        dropout_seed: int,
        schedule: ScheduleConfig,
        *,
        compile: bool = False,
    ) -> None:
        import torch
        from torch.func import functional_call, stack_module_state, vmap

        init_seeds = list(init_seeds)
        if len(set(init_seeds)) != len(init_seeds):
            raise ValueError(
                f"two members of a stack share a starting seed, in {init_seeds}. They would "
                "start from the same weights and be one replicate counted twice"
            )
        models = [bridge.build_model(learner, tokenizer, seed) for seed in init_seeds]
        # The model's one buffer, the phoneme feature matrix, is the same for every seed and
        # is never trained, so the stacked copy is dropped and the base's own serves them all.
        self.params, _ = stack_module_state(models)
        self._configs = [model.model_config for model in models]
        base = self._base = models[0]
        self._blank = copy.deepcopy(base).eval()  # a member is handed back in a copy of this
        with torch.no_grad():
            for weight in base.parameters():  # never read: a path that did would show
                weight.requires_grad_(False).fill_(float("nan"))
        self._taught = taught
        self.device = base.device
        self.optimizer = torch.optim.AdamW(
            list(self.params.values()),
            lr=schedule.peak_rate,
            weight_decay=schedule.weight_decay,
        )
        self.loss_sum = torch.zeros(len(models), dtype=torch.float64, device=self.device)
        self.bad = torch.zeros(len(models), dtype=torch.bool, device=self.device)
        pad = base.model_config.vocab.phon_pad_id  # the feature space's, never row 90

        def logits_of(weights, letters, letter_pad, sounds, sound_pad):
            """One member's logits: the base module run on that member's row of weights."""
            return functional_call(
                base,
                weights,
                args=("o2p",),
                kwargs={
                    "orth_enc_input": letters,
                    "orth_enc_pad_mask": letter_pad,
                    "phon_dec_input": sounds,
                    "phon_dec_pad_mask": sound_pad,
                },
            )["phon"]

        # "different": every member draws its own dropout masks. "same" would hand all of
        # them one mask, and the default refuses to draw at all.
        every_member = vmap(logits_of, randomness="different")

        def losses(weights, letters, letter_pad, sounds, sound_pad, targets):
            logits = every_member(weights, letters, letter_pad, sounds, sound_pad)
            return member_losses(logits, targets, pad)

        self._losses = losses
        torch.manual_seed(dropout_seed)  # building each member reseeded the process
        self.compiled = compile
        if compile:  # after the seed: wrapping draws nothing, and compiling waits for an update
            self._losses = torch.compile(losses, dynamic=False, isolate_recompiles=True)

    def step(self, index: torch.Tensor, lr: float) -> torch.Tensor:
        """One update of every member. Returns their `M` losses, still on the device.

        `index` is `(M, B)` row numbers into the training encoding, on the stack's device:
        row `m` is the batch member `m` drew from its own stream. `lr` is the learning rate
        of this update, the same for every member.

        The losses are the ones the update was taken from, with dropout on, so they are not
        the losses of the weights the step leaves behind. They are added to `loss_sum`, and
        a member whose loss is not finite has its `bad` flag set. Nothing is read off the
        device.

        The base module is in train mode at every step: nothing scores through it, since
        :meth:`member` hands back a copy.

        On a compiled stack the first call compiles the loss function for the shapes of
        `index` and of the training encoding, and every later call runs what it made. An
        `index` of another shape compiles again.
        """
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel

        for group in self.optimizer.param_groups:  # it keeps a rate until another is written
            group["lr"] = lr
        self.optimizer.zero_grad()
        with sdpa_kernel([SDPBackend.MATH]):
            loss = self._losses(self.params, *cut(self._taught, index))
            loss.sum().backward()  # row m of each gradient comes from member m's loss alone
            self.optimizer.step()
        loss = loss.detach()
        self.loss_sum += loss
        self.bad |= ~torch.isfinite(loss)
        return loss

    def member(self, position: int) -> Model:
        """The member at `position` as a plain BRIDGE model, in eval mode. A copy.

        It holds that member's rows of `params` as they stand at the call, and the member's
        own `model_config`, starting seed included. So `lexlearn.readout.score_words` scores it
        and `lexlearn.bridge.save_weights` saves it as they do any BRIDGE model, and the
        file names this member's starting seed, not the first member's.

        Nothing done to the copy reaches the stack, and no later step reaches the copy.
        Making it draws nothing from torch's generator.
        """
        import torch

        model = copy.deepcopy(self._blank)
        model.model_config = copy.deepcopy(self._configs[position])
        with torch.no_grad():
            for name, weight in model.named_parameters():
                weight.copy_(self.params[name][position])
        return model
