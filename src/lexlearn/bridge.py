"""The single seam between `lexlearn` and BRIDGE (outline, Stage 0).

BRIDGE is the learner: a transformer that reads a word's letters and produces its sounds, one
phoneme at a time, each phoneme as a vector of articulatory features. Every import of BRIDGE
that runs is in this module. `readout.py`, `stack.py`, `train.py` and `words.py` name
BRIDGE's types in their annotations and import nothing of it when they run: they reach
BRIDGE through the functions here and through the objects those hand back. This module owns
the device, the tokenizer, which words BRIDGE can take, their encodings, the mapping from a
learner configuration to a model, the phonemes a position can be read as, and saved weights.

**Print to sound only.** Every model built here is trained and scored on BRIDGE's `o2p`
pathway and no other. There is no pathway argument anywhere in this module.

**The device comes first.** Tokenizers and models read BRIDGE's device once, when they are
built. Call :func:`configure_bridge_device` before building anything. A later call changes
nothing for the objects that already exist.

**Deterministic arithmetic comes with it.** The same call switches on torch's deterministic
algorithms (outline 4.2). With them a run repeats to the last bit on one machine, and
`lexlearn.train` refuses to train without them.

**Two id spaces, and mixing them gives a number, not an error.**

* Decoder **inputs** are *row ids*: which phoneme, a row of BRIDGE's 91-row phoneme table.
  `[PAD]` is row 90, `[EOS]` is row 87, `[UNK]` is row 88, and row 35 is a real phoneme
  (`UH1`).
* Model **outputs and targets** are *feature columns*: which articulatory feature. The space
  is 36 wide. Columns 0 to 30 are the features, then `[BOS]` 31, `[EOS]` 32, `[UNK]` 33,
  `[SPC]` 34, `[PAD]` 35. The decoder emits the first 35 and never predicts `[PAD]`.

So 35 means "padding" in a target and "a vowel" in a decoder input. Read a target from its
bits, never from the row id beside it.

The facts stated in this module were measured at BRIDGE commit `32b66a45`, torch 2.13.0, on
CPU. `tests/test_bridge.py` holds the ones the pipeline depends on.

torch and BRIDGE are imported inside functions, so this module imports in a bare interpreter.
"""

from __future__ import annotations

import dataclasses
import os
import re
from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Final

from lexlearn import LexlearnError, provenance

if TYPE_CHECKING:  # pragma: no cover - annotations only
    from pathlib import Path

    import torch
    from bridge import (
        BridgeEncoding,
        BridgeTokenizer,
        EncodingComponent,
        Model,
        ModelConfig,
        VocabSpec,
    )

    from lexlearn.config import LearnerConfig

__all__ = [
    "ARTICULATORY",
    "MAX_LETTERS",
    "MAX_PHONEMES",
    "OUTPUT_COLUMNS",
    "Inventory",
    "bridge_provenance",
    "build_model",
    "configure_bridge_device",
    "encode_words",
    "lexicon_words",
    "load_weights",
    "make_tokenizer",
    "model_config_for",
    "phoneme_inventory",
    "pronunciation",
    "pronunciation_count",
    "save_weights",
    "screen_words",
    "take",
]

#: Width of the decoder's output at one position: 31 articulatory features, then one column
#: each for `[BOS]`, `[EOS]`, `[UNK]` and `[SPC]`. `[PAD]` is column 35 and is never emitted.
OUTPUT_COLUMNS: Final[int] = 35

#: The articulatory features are columns `[..., :31]` of an output or a target.
ARTICULATORY: Final[int] = 31

#: Longest spelling BRIDGE can read. Its position table holds 30 slots and a word of `n`
#: letters takes `n + 3`: a language token, a start mark and an end mark. 27 letters forward
#: and 28 raise inside the forward pass, not at encoding.
MAX_LETTERS: Final[int] = 27

#: Longest pronunciation kept. BRIDGE encodes a word of `n` phonemes into `n + 2` sound
#: positions, and its position table holds 30. The decoder itself uses `n + 1`, the last
#: being the end mark. The longest pronunciation that passes the other screens has 20.
MAX_PHONEMES: Final[int] = 28

_DEVICE_SPEC = re.compile(r"auto|cpu|cuda(:\d+)?")

#: What CUDA's matrix library must find in `CUBLAS_WORKSPACE_CONFIG` before it adds in a fixed
#: order. torch names two values that do, this one and `:16:8`, which trades speed for a
#: smaller buffer.
_CUBLAS_WORKSPACE: Final[str] = ":4096:8"


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Inventory:
    """The phonemes one output position can be read as, each as its row of 35 bits.

    `names[k]` is the phoneme whose bits are `rows[k]`. `rows` is `(K, 35)`, float, every
    entry 0 or 1, and no two rows are equal.

    The index `k` is a third numbering, private to this object. It is not a row id of
    BRIDGE's table: `[EOS]` sits at `k = 86` here and at row 87 there.

    Compared by identity (`eq=False`): comparing two tensors field by field is ambiguous.
    """

    names: tuple[str, ...]
    rows: torch.Tensor


# --------------------------------------------------------------------------
# Device, tokenizer, provenance
# --------------------------------------------------------------------------


def configure_bridge_device(spec: str = "auto") -> torch.device:
    """Point BRIDGE's device at `spec` and return the device it settled on.

    `spec` is `"auto"`, `"cpu"`, `"cuda"` or `"cuda:N"`. `"auto"` takes CUDA when it is
    available and the CPU otherwise. A bare `"cuda"` comes back with its index filled in.

    **Run this before any BRIDGE object is built.** Tokenizers and models read the device
    once, in their constructors. Called too late it moves nothing, and the run goes ahead on
    the CPU.

    **It also switches torch's deterministic algorithms on**, for the whole process (outline
    4.2). An operation that has no deterministic form then raises where it would have run.
    For CUDA's matrix library the switch needs `CUBLAS_WORKSPACE_CONFIG` in the environment
    before the library starts, so it is set here to `:4096:8` unless the environment already
    holds a value. Measured on the study's card: with the switch on, two trainings of one
    stack agreed on all 9,690,624 verdicts, plain and compiled alike. Compiled training
    without it differed on 5% of them, and an acquisition point then varied between two
    trainings of the same seeds with 28% of its variance across seeds. On an update the
    switch costs 3 to 4%.

    Only `"auto"` may fall back. BRIDGE on its own answers a request for an absent CUDA with
    the CPU and a log line. Here an accelerator named outright and not present raises
    `LexlearnError`, and so does a spec of any other form. A refused call leaves the device
    where it was and the switch as it was.
    """
    import torch
    from bridge.utils import device_manager  # the instance, re-exported by the package

    if not _DEVICE_SPEC.fullmatch(spec):
        raise LexlearnError(f"device {spec!r} is not one of auto, cpu, cuda or cuda:N")
    if spec == "auto":
        spec = "cuda" if torch.cuda.is_available() else "cpu"
    wanted = torch.device(spec)
    if wanted.type == "cuda":
        present = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if (wanted.index or 0) >= present:
            raise LexlearnError(
                f"device {spec!r} was asked for and this machine offers {present} CUDA "
                "device(s). Ask for 'auto' or 'cpu', or fix the CUDA setup: BRIDGE would "
                "have fallen back to the CPU without stopping"
            )
    device = device_manager.set_device(wanted)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", _CUBLAS_WORKSPACE)
    torch.use_deterministic_algorithms(True)
    return device


def make_tokenizer() -> BridgeTokenizer:
    """The process's one `BridgeTokenizer`. Build it once and pass it down.

    It lands on whatever device BRIDGE holds at this moment and stays there, so
    :func:`configure_bridge_device` must already have run. Nothing else in the package
    constructs one.
    """
    from bridge import BridgeTokenizer

    return BridgeTokenizer()


def bridge_provenance(tokenizer: BridgeTokenizer) -> dict[str, str]:
    """The BRIDGE-side facts a run records, every value a string.

    * `bridge_sha`: the commit `uv.lock` resolved. `bridge_version` is a fixed `0.1.0` and
      identifies nothing on its own.
    * `device` and `cuda_available`: together they tell a CPU run chosen from a CPU run by
      accident.
    * `phon_table_fingerprint`: BRIDGE's digest of its phoneme table. Two runs whose
      fingerprints differ do not mean the same thing by a phoneme id.
    """
    import bridge
    import torch

    return {
        "bridge_sha": provenance.bridge_commit(),
        "bridge_version": bridge.__version__,
        "torch_version": torch.__version__,
        "device": str(tokenizer.device),
        "cuda_available": str(torch.cuda.is_available()),
        "phon_table_fingerprint": str(
            bridge.VocabSpec.from_tokenizer(tokenizer).phon_table_fingerprint
        ),
    }


# --------------------------------------------------------------------------
# Words BRIDGE can take
# --------------------------------------------------------------------------


def lexicon_words(tokenizer: BridgeTokenizer) -> list[str]:
    """Every key of BRIDGE's pronunciation dictionary that has an English entry, sorted.

    Keys are lower case. Having an entry is not being a word: the keys include the empty
    string, digits and punctuation (`aaron's`, `able-bodied`). Pass the list through
    :func:`screen_words` before anything trains on it.
    """
    entries = tokenizer.phoneme_tokenizer.pronunciation_dict
    return sorted(word for word, entry in entries.items() if "en" in entry)


def pronunciation(tokenizer: BridgeTokenizer, word: str) -> list[str] | None:
    """The pronunciation BRIDGE trains `word` on, or `None` when it has no English entry.

    ARPAbet symbols with stress digits, e.g. `["K", "AE1", "T"]`. It is the **first** listed
    variant and BRIDGE reaches no other: `read` is `R EH1 D`, and `R IY1 D` is never trained.

    The lookup is by exact key and keys are lower case, so `"Cat"` has no entry. The list is
    a copy: the dictionary behind it is shared by the whole process.
    """
    entry = tokenizer.phoneme_tokenizer.pronunciation_dict.get(word)
    if entry is None or "en" not in entry:
        return None
    return list(entry["en"][0])


def pronunciation_count(tokenizer: BridgeTokenizer, word: str) -> int:
    """How many English pronunciations BRIDGE's dictionary lists for `word`. 0 when it has none.

    BRIDGE trains and scores the first only (:func:`pronunciation`). A word that lists more
    than one has a right answer that depends on which variant was written first: `read` has
    two, `the` three, `was` four. Most extra variants are a reduced vowel (`accept`), a few
    are another word altogether (`read`, `tear`). The study leaves every such word out
    (`lexlearn.words.build_words`).
    """
    entry = tokenizer.phoneme_tokenizer.pronunciation_dict.get(word)
    if entry is None or "en" not in entry:
        return 0
    return len(entry["en"])


def screen_words(
    tokenizer: BridgeTokenizer, words: Iterable[str]
) -> tuple[list[str], dict[str, str]]:
    """Split `words` into those BRIDGE can take and those it cannot, with the reason.

    Returns `(kept, {dropped_word: reason})`, `kept` in input order. The first screen a word
    fails is its reason:

    1. `"not_alphabetic"`: not ASCII letters only, or not lower case. A key with a digit or a
       hyphen is not a word of the study. An upper-case letter is a different input to the
       spelling encoder, and it also costs the word its `EN` token.
    2. `"no_pronunciation"`: no English entry in BRIDGE's dictionary.
    3. `"unknown_phoneme"`: a phoneme that is missing from BRIDGE's phoneme table. BRIDGE
       encodes it as the `[UNK]` row, 88, and says nothing, so the word would train under a
       pronunciation that is not its own. `cattail` and `cattails` are the two English
       entries this catches: their `EY` has no stress digit and the table holds only `EY0`,
       `EY1` and `EY2`.
    4. `"too_long"`: more than :data:`MAX_LETTERS` letters or :data:`MAX_PHONEMES` phonemes.
       BRIDGE raises for such a word in the forward pass, not before.

    BRIDGE reports only the second at encoding time, by returning nothing. The other three
    encode without complaint, which is why every word list goes through here. The screens
    read the dictionary and the table, not an encoding. Of BRIDGE's 123,472 English keys
    115,556 are alphabetic, and 115,552 of those pass the screens: `cattail`, `cattails`
    and two words that are too long do not. All 115,552 then encode as the screens say: no
    `[UNK]` row, the `EN` token first, at most 30 positions, one decoder position per
    phoneme plus the end mark.
    """
    table = tokenizer.phoneme_tokenizer.phoneme_table
    unknown = table.row_index["[UNK]"]
    kept: list[str] = []
    dropped: dict[str, str] = {}
    for word in words:
        if not (word.isascii() and word.isalpha() and word == word.lower()):
            dropped[word] = "not_alphabetic"
            continue
        phonemes = pronunciation(tokenizer, word)
        if phonemes is None:
            dropped[word] = "no_pronunciation"
        elif any(table.row_of(phoneme) == unknown for phoneme in phonemes):
            dropped[word] = "unknown_phoneme"
        elif len(word) > MAX_LETTERS or len(phonemes) > MAX_PHONEMES:
            dropped[word] = "too_long"
        else:
            kept.append(word)
    return kept, dropped


def encode_words(tokenizer: BridgeTokenizer, words: Sequence[str]) -> BridgeEncoding:
    """Encode `words` as BRIDGE encodes its training words, one row per word, in order.

    The result has two parts. `orthographic.enc_input_ids` is `(n, letters + 3)`: the `EN`
    token, a start mark, the letters, an end mark. `phonological.dec_input_ids` is
    `(n, phonemes + 1)` **row ids**, and `phonological.phon_targets` is
    `(n, phonemes + 1, 35)` **feature bits**: the next phoneme at each position and the end
    mark at the last. Widths are those of the longest word. `dec_pad_mask` is True where a
    position is padding, and a padded target holds 35 in every column.

    **Always encode through here.** A bare `tokenizer.encode(words)` puts the "no language"
    token first where training puts `EN`, and a lower-case `"en"` in the language map
    becomes `[UNK]`. Both encode without a word of warning.

    Raises `LexlearnError`, naming the words, when any word fails :func:`screen_words` or
    BRIDGE returns no encoding.
    """
    words = list(words)
    if not words:
        raise ValueError("no words to encode")
    _, dropped = screen_words(tokenizer, words)
    if dropped:
        raise LexlearnError(f"BRIDGE cannot take {len(dropped)} word(s): {_listed(dropped)}")
    encoding = tokenizer.encode(words, language_map={word: "EN" for word in words})
    if encoding is None:
        raise LexlearnError(
            f"BRIDGE returned no encoding for {len(words)} word(s) that passed every screen, "
            f"starting {words[:5]}. Its dictionary and `screen_words` disagree"
        )
    return encoding


def _listed(dropped: dict[str, str], limit: int = 10) -> str:
    """`word (reason), ...` for the first `limit` entries, then how many were left out."""
    shown = ", ".join(f"{word!r} ({reason})" for word, reason in list(dropped.items())[:limit])
    more = len(dropped) - limit
    return f"{shown} and {more} more" if more > 0 else shown


def take(encoding: BridgeEncoding, index: torch.Tensor) -> BridgeEncoding:
    """Rows `index` of every tensor in `encoding`, as a new encoding. The parent is untouched.

    `index` is a 1-D integer tensor of row numbers. Its order is the order of the result and
    a row may repeat. This is how one batch is cut from words encoded once. Training cuts
    the batches of every member of a stack at once, with `lexlearn.stack.cut`, which hands
    back these same rows as bare tensors.

    The result keeps the parent's width: it is padded to the longest word of the parent, not
    of the rows taken. Padding is masked, but it is not free of effect, and the effect
    depends on the mode.

    * **Eval mode: rounding.** In one measurement on a small CPU model the extra padding
      moved valid logits by up to 3.6e-07, the size of float32 rounding. The same batch run
      twice differed by exactly 0.
    * **Train mode: another dropout draw.** The padded width changes which dropout mask is
      drawn. The same eight words under one torch seed, narrow and wide, gave losses 0.34%
      to 1.4% apart at three random models, the size of a new dropout seed (0.37% to
      0.95%). The mean loss did not shift over 300 seeds. So the longest word of the
      training set is part of what selects a run's noise, and nothing more.
    """
    from bridge import BridgeEncoding

    return BridgeEncoding(
        orthographic=_rows(encoding.orthographic, index),
        phonological=_rows(encoding.phonological, index),
    )


def _rows(component: EncodingComponent, index: torch.Tensor) -> EncodingComponent:
    """Rows `index` of each tensor field. The spelling side has no targets: `None` stays."""
    picked: dict[str, torch.Tensor | None] = {}
    for field in dataclasses.fields(component):
        tensor = getattr(component, field.name)
        picked[field.name] = None if tensor is None else tensor[index]
    return dataclasses.replace(component, **picked)


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def model_config_for(learner: LearnerConfig, vocab: VocabSpec, seed: int) -> ModelConfig:
    """BRIDGE's `ModelConfig` for one learner configuration and one starting seed.

    Print to sound runs through three stacks, and each takes its depth from the learner:

    ==================  =======================  =========================
    Learner field       BRIDGE field             Stack
    ==================  =======================  =========================
    `encoder_layers`    `num_orth_enc_layers`    spelling encoder
    `mixing_layers`     `num_mixing_enc_layers`  the stack between the two
    `decoder_layers`    `num_phon_dec_layers`    sound decoder
    ==================  =======================  =========================

    BRIDGE also builds a sound encoder and a spelling decoder whatever it is asked to do.
    Print to sound never reaches them and they receive no gradient, so both are built at
    depth 1. They still count toward the parameter total and are saved with the weights.

    `ModelConfig` refuses unknown keys, so every field is named here and nothing is splatted.
    """
    from bridge import ModelConfig

    return ModelConfig(
        d_model=learner.d_model,
        nhead=learner.nhead,
        d_embedding=learner.d_embedding,
        num_orth_enc_layers=learner.encoder_layers,
        num_mixing_enc_layers=learner.mixing_layers,
        num_phon_dec_layers=learner.decoder_layers,
        num_phon_enc_layers=1,
        num_orth_dec_layers=1,
        seed=seed,
        vocab=vocab,
    )


def build_model(learner: LearnerConfig, tokenizer: BridgeTokenizer, init_seed: int) -> Model:
    """One learner with its starting weights drawn from `init_seed`, in train mode.

    The model lands on the configured device. The same seed gives the same weights bit for
    bit.

    **Building a model reseeds the whole process.** `Model.__init__` seeds `random`, numpy's
    global generator and torch from `init_seed`. Whatever the caller draws next, the order of
    training examples or dropout, follows from the starting-weight seed unless the caller
    reseeds its own streams after this returns.
    """
    from bridge import Model, VocabSpec

    return Model(model_config_for(learner, VocabSpec.from_tokenizer(tokenizer), init_seed))


def phoneme_inventory(device: torch.device | str) -> Inventory:
    """The candidates a position can be read as: BRIDGE's 86 phonemes, then the end mark.

    Names are in table order with `"[EOS]"` last, so `K = 87`. Each row is the first 35
    columns of that phoneme's row in BRIDGE's table, a fresh tensor on `device`. The end mark
    has exactly column 32 on. It is a candidate because reading a word right includes
    stopping in the right place.

    `[BOS]`, `[UNK]`, `[SPC]` and `[PAD]` are not candidates: no target is ever one of them
    once a word has passed :func:`screen_words`.

    One candidate, the silence symbol `_`, has no feature on at all.
    """
    from bridge import load_phoneme_table

    table = load_phoneme_table(device)
    names = (*table.phonemes, "[EOS]")
    rows = table.multihot[[table.row_index[name] for name in names], :OUTPUT_COLUMNS]
    return Inventory(names=names, rows=rows)


# --------------------------------------------------------------------------
# Saved weights
# --------------------------------------------------------------------------


def save_weights(model: Model, path: Path) -> Path:
    """Write the model's configuration and weights to `path` and return it.

    Parent directories are created. The file holds `model_config` and `model_state_dict` and
    nothing else. No optimizer state: nothing reads it, and with it the file is 2.1 to 2.5
    times as large (measured at `tiny_a`, `e2d2` and `e4d4`). The configuration carries the
    phoneme-table fingerprint :func:`load_weights` checks.
    """
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_config": model.model_config, "model_state_dict": model.state_dict()}, path)
    return path


def load_weights(path: Path, device: torch.device | str) -> Model:
    """Rebuild the model saved at `path`, on `device`, in eval mode.

    Eval mode matters: in train mode dropout makes two scorings of one save disagree.

    Raises `LexlearnError` when the save was made against a phoneme table other than the
    current one. Every weight would still load, and the ids would not mean what they meant
    in training. BRIDGE only warns.

    Two traps. The file is a pickle that holds Python objects, so loading it can run code:
    load only files this repository wrote. And rebuilding goes through `Model.__init__`,
    which reseeds `random`, numpy and torch from the saved starting seed, exactly as
    :func:`build_model` does.
    """
    import torch
    from bridge import Model, load_phoneme_table

    saved = torch.load(path, map_location=device, weights_only=False)
    config = saved["model_config"]
    then, now = config.vocab.phon_table_fingerprint, load_phoneme_table().fingerprint
    if then != now:
        raise LexlearnError(
            f"{path} was trained against phoneme table {then} and BRIDGE's table is now "
            f"{now}. Its phoneme ids do not mean what they did: score it under the "
            "BRIDGE commit it was trained with"
        )
    model = Model(config)
    model.load_state_dict(saved["model_state_dict"])
    return model.to(device).eval()
