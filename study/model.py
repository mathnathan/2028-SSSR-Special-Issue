"""Building a BRIDGE learner, and scoring what it reads."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence

import torch
from torch.func import functional_call

from bridge import (
    BridgeEncoding,
    BridgeTokenizer,
    Model,
    ModelConfig,
    VocabSpec,
    load_phoneme_table,
)
from bridge.utils import device_manager
from study import StudyError
from study.settings import Learner, Network


def prepare_device(name: str) -> torch.device:
    """Choose the processor and fix the order of its arithmetic, so that a run can be repeated.

    Call it before anything of BRIDGE is built.
    """
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name != "cpu" and not torch.cuda.is_available():
        raise StudyError(f"device {name}: PyTorch finds no graphics card here. Use cpu or auto")
    # PyTorch refuses deterministic matrix products on a graphics card without this variable.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    return device_manager.set_device(name)


def build(learner: Learner, network: Network, tokenizer: BridgeTokenizer, seed: int) -> Model:
    return Model(
        ModelConfig(
            vocab=VocabSpec.from_tokenizer(tokenizer),
            seed=seed,
            d_model=network.width,
            nhead=network.attention_heads,
            d_embedding=network.embedding_vectors,
            num_orth_enc_layers=learner.encoder_layers,
            num_mixing_enc_layers=network.mixing_layers,
            num_phon_dec_layers=learner.decoder_layers,
            num_phon_enc_layers=1,
            num_orth_dec_layers=1,
        )
    )


def encode(tokenizer: BridgeTokenizer, words: Sequence[str]) -> BridgeEncoding:
    """The words as the network receives them, one row a word."""
    # Without the language, BRIDGE marks a word's spelling as of no language in particular.
    encoded = tokenizer.encode(list(words), language_map=dict.fromkeys(words, "EN"))
    if encoded is None:
        raise StudyError("a word has no pronunciation in the dictionary of BRIDGE")
    return encoded


def print_to_sound(
    network: Model,
    letters: torch.Tensor,
    letter_pad: torch.Tensor,
    sounds: torch.Tensor,
    sound_pad: torch.Tensor,
    weights: Mapping[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """The network's output for each word, given its letters and its own preceding phonemes.

    The result is `(words, 2, positions, features)`: the evidence against and for each feature.
    `weights`, where given, are used in place of the network's own.
    """
    inputs = {
        "orth_enc_input": letters,
        "orth_enc_pad_mask": letter_pad,
        "phon_dec_input": sounds,
        "phon_dec_pad_mask": sound_pad,
    }
    if weights is None:
        return network("o2p", **inputs)["phon"]
    return functional_call(network, weights, ("o2p",), inputs)["phon"]


def count_weights(network: Model, words: BridgeEncoding) -> tuple[int, int]:
    """The network's connection weights, and how many of them training never reaches.

    BRIDGE can also learn from sound to print. The layers for that are built and never used.
    """
    spelling, sound = words.orthographic, words.phonological
    out = print_to_sound(
        network,
        spelling.enc_input_ids,
        spelling.enc_pad_mask,
        sound.dec_input_ids,
        sound.dec_pad_mask,
    )
    out.sum().backward()
    sizes = [(p.numel(), p.grad is None) for p in network.parameters()]
    return sum(n for n, _ in sizes), sum(n for n, unused in sizes if unused)


def possible_outputs(device: torch.device) -> torch.Tensor:
    """The features of every phoneme and of the end of the word, one row each."""
    table = load_phoneme_table(device)
    rows = [table.row_index[name] for name in (*table.phonemes, "[EOS]")]
    return table.multihot[rows, :-1]


def _correct(
    logits: torch.Tensor, targets: torch.Tensor, pad: torch.Tensor, outputs: torch.Tensor
) -> torch.Tensor:
    # The log odds of each feature, summed over the features a phoneme has, rank the phonemes by
    # their joint probability: what is left out is the same for every phoneme.
    log_odds = (logits[:, 1] - logits[:, 0]).double()
    rows = outputs.double()
    scores = log_odds @ rows.T
    own = (targets.unsqueeze(-2) == rows.to(targets)).all(dim=-1)
    at = own.byte().argmax(dim=-1, keepdim=True)
    best_other = scores.scatter(-1, at, float("-inf")).amax(dim=-1)
    right = scores.gather(-1, at).squeeze(-1) > best_other
    return (right | pad).all(dim=-1)


def read_correctly(
    model: Model, words: BridgeEncoding, outputs: torch.Tensor, at_once: int
) -> torch.Tensor:
    """For each word, whether every phoneme was right, given the correct preceding phonemes."""
    spelling, sound = words.orthographic, words.phonological
    found = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(sound.dec_input_ids), at_once):
            part = slice(start, start + at_once)
            logits = print_to_sound(
                model,
                spelling.enc_input_ids[part],
                spelling.enc_pad_mask[part],
                sound.dec_input_ids[part],
                sound.dec_pad_mask[part],
            )
            pad = sound.dec_pad_mask[part]
            found.append(_correct(logits, sound.targets[part], pad, outputs).cpu())
    return torch.cat(found)
