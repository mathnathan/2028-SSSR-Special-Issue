"""`lexlearn.bridge`, the seam to BRIDGE, checked against BRIDGE itself. CPU only.

Every test here builds real BRIDGE objects, so the whole module carries the `bridge` mark. Run
it after every BRIDGE bump: a failure means a fact the pipeline depends on has moved.

Each docstring names its oracle. Where BRIDGE can answer, BRIDGE is the oracle: its phoneme
table, its dictionary file on disk, its own encoding, its forward pass, its gradients.
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.bridge

#: Words the screens must drop, with the reason each must get. The first four are the known
#: cases in BRIDGE's own dictionary; the rest cover each clause of the alphabetic screen.
PLANTED: dict[str, str] = {
    "cattail": "unknown_phoneme",
    "cattails": "unknown_phoneme",
    "supercalifragilisticexpealidoshus": "too_long",
    "antidisestablishmentarianism": "too_long",
    "qwertyuiopzz": "no_pronunciation",
    "Cat": "not_alphabetic",
    "able-bodied": "not_alphabetic",
    "a42128": "not_alphabetic",
    "café": "not_alphabetic",
    "": "not_alphabetic",
}

FIELDS = ("enc_input_ids", "enc_pad_mask", "dec_input_ids", "dec_pad_mask", "targets")


@pytest.fixture(scope="module")
def tokenizer():
    """The one tokenizer of this module, built after the device is set to the CPU."""
    from lexlearn import bridge

    bridge.configure_bridge_device("cpu")
    return bridge.make_tokenizer()


@pytest.fixture(autouse=True)
def _device_back_on_cpu():
    """Leave BRIDGE's device on the CPU after every test, whatever the test did to it."""
    yield
    from bridge.utils import device_manager

    device_manager.set_device("cpu")


def _learner(**changes):
    """A learner small enough to build in milliseconds."""
    from lexlearn.config import LearnerConfig

    options = {
        "name": "tiny",
        "d_model": 32,
        "nhead": 2,
        "encoder_layers": 1,
        "decoder_layers": 1,
        "mixing_layers": 1,
        "d_embedding": 2,
    }
    return LearnerConfig(**{**options, **changes})


def _o2p(model, encoding):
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


def _tensors(encoding) -> dict:
    """Every field of both components, by name. The spelling side's targets are `None`."""
    return {
        f"{side}.{name}": getattr(getattr(encoding, side), name)
        for side in ("orthographic", "phonological")
        for name in FIELDS
    }


def _parameters(model) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


# --------------------------------------------------------------------------
# Constants and the two id spaces
# --------------------------------------------------------------------------


def test_constants_are_the_numbers_bridge_holds(tokenizer):
    """Oracle: BRIDGE's phoneme table and a built model.

    Each constant is restated by an object BRIDGE made. A change to the feature scheme or to
    the position tables fails here and not as a shifted slice somewhere downstream.
    """
    from bridge import load_phoneme_table

    from lexlearn import bridge

    table = load_phoneme_table("cpu")
    model = bridge.build_model(_learner(), tokenizer, 1).eval()
    logits = _o2p(model, bridge.encode_words(tokenizer, ["cat", "strength"]))

    assert table.base_dim == bridge.ARTICULATORY == 31
    assert table.vocab_size - 1 == bridge.OUTPUT_COLUMNS == 35
    assert model.max_orth_seq_len == bridge.MAX_LETTERS + 3
    assert model.max_phon_seq_len == bridge.MAX_PHONEMES + 2
    # strength has 7 phonemes: 8 decoder positions, the last being the end mark.
    assert tuple(logits.shape) == (2, 2, 8, bridge.OUTPUT_COLUMNS)


def test_thirty_five_is_padding_in_a_target_and_a_vowel_in_an_input(tokenizer):
    """Oracle: BRIDGE's table and its encoding of `book` beside the longer `strength`.

    The two id spaces, shown on one batch. Row 35 is the phoneme `UH1`, so `book` carries 35
    as a valid decoder input. Its padded positions carry row 90 as input and 35 in every
    target column. A pad id taken from the wrong space is a legal number in the other.
    """
    from lexlearn import bridge

    table = tokenizer.phoneme_tokenizer.phoneme_table
    assert table.phonemes[35] == "UH1"
    assert bridge.pronunciation(tokenizer, "book") == ["B", "UH1", "K"]

    sounds = bridge.encode_words(tokenizer, ["book", "strength"]).phonological
    rows = [table.row_index[name] for name in ("[BOS]", "B", "UH1", "K")]
    pad = table.row_index["[PAD]"]
    assert pad == 90
    assert sounds.dec_input_ids[0].tolist() == [*rows, pad, pad, pad, pad]
    assert sounds.dec_pad_mask[0].tolist() == [False] * 4 + [True] * 4
    # A valid input position holds 35 and means UH1.
    assert sounds.dec_input_ids[0, 2].item() == 35
    # A padded target position holds 35 in every column and means "ignore".
    assert bool((sounds.phon_targets[0, 4:] == 35).all())
    assert set(sounds.phon_targets[0, :4].unique().tolist()) == {0, 1}


# --------------------------------------------------------------------------
# Device
# --------------------------------------------------------------------------


def test_cpu_is_cpu_and_a_tokenizer_built_after_lands_there(tokenizer):
    """Oracle: the device the tokenizer reports and the device of a tensor it emits."""
    import torch

    from lexlearn import bridge

    assert bridge.configure_bridge_device("cpu") == torch.device("cpu")
    assert tokenizer.device == torch.device("cpu")
    assert bridge.encode_words(tokenizer, ["cat"]).device == torch.device("cpu")


def test_auto_takes_the_cpu_when_there_is_no_cuda(monkeypatch):
    """Oracle: planted absence. With CUDA reported absent, `auto` must settle on the CPU."""
    import torch

    from lexlearn import bridge

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert bridge.configure_bridge_device("auto") == torch.device("cpu")
    assert bridge.configure_bridge_device() == torch.device("cpu")


def test_auto_takes_cuda_when_it_is_there(monkeypatch):
    """Oracle: planted presence. One CUDA device is reported, so `auto` must return `cuda:0`.

    torch's three CUDA queries are patched, so no GPU is touched and the test means the same
    on a machine without one. A bare `cuda` comes back with its index filled in.
    """
    import torch

    from lexlearn import bridge

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    assert bridge.configure_bridge_device("auto") == torch.device("cuda", 0)
    assert bridge.configure_bridge_device("cuda") == torch.device("cuda", 0)
    assert bridge.configure_bridge_device("cuda:0") == torch.device("cuda", 0)


@pytest.fixture
def switch_off():
    """Torch's deterministic algorithms off and no cuBLAS setting in the environment, as in a
    process that has configured nothing. Both are put back afterwards."""
    import os

    import torch

    was = torch.are_deterministic_algorithms_enabled()
    held = os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    torch.use_deterministic_algorithms(False)
    yield
    torch.use_deterministic_algorithms(was)
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    if held is not None:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = held


def test_configuring_the_device_switches_deterministic_algorithms_on(switch_off):
    """Oracle: torch's own report of the switch and the process environment, read around
    each call.

    A refused call changes neither. One accepted call leaves the switch on and the cuBLAS
    setting at `:4096:8`. A setting already in the environment is kept: `:16:8` is the
    other value torch accepts.

    Catches: a `configure_bridge_device` that sets the device and leaves the arithmetic as
    it found it, and one that overwrites the caller's cuBLAS setting.
    """
    import os

    import torch

    from lexlearn import LexlearnError, bridge

    def state():
        setting = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
        return torch.are_deterministic_algorithms_enabled(), setting

    assert state() == (False, None)
    with pytest.raises(LexlearnError):
        bridge.configure_bridge_device("tpu")
    assert state() == (False, None)

    bridge.configure_bridge_device("cpu")
    assert state() == (True, ":4096:8")

    torch.use_deterministic_algorithms(False)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    bridge.configure_bridge_device("cpu")
    assert state() == (True, ":16:8")


def test_a_named_accelerator_that_is_absent_raises(monkeypatch):
    """Oracle: planted absence, with BRIDGE's own answer as the control.

    The control shows what the guard is for: asked for `cuda` with none present, BRIDGE
    returns the CPU and carries on. The same request through the seam must raise.
    """
    import torch
    from bridge.utils import device_manager

    from lexlearn import LexlearnError, bridge

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert device_manager.set_device("cuda") == torch.device("cpu")

    for spec in ("cuda", "cuda:0"):
        with pytest.raises(LexlearnError, match="0 CUDA"):
            bridge.configure_bridge_device(spec)


def test_a_cuda_index_past_the_last_device_raises_and_moves_nothing(monkeypatch):
    """Oracle: planted machine with one CUDA device, with BRIDGE's own answer as the control.

    BRIDGE accepts `cuda:7` on such a machine. The seam must refuse it, and the refusal must
    leave the device on `cuda:0`, where the call before it put it. Starting from `cuda:0`
    is what tells "unchanged" from "fell back to the CPU".
    """
    import torch
    from bridge.utils import device_manager

    from lexlearn import LexlearnError, bridge

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert device_manager.set_device("cuda:7") == torch.device("cuda", 7)

    assert bridge.configure_bridge_device("cuda") == torch.device("cuda", 0)
    with pytest.raises(LexlearnError, match="cuda:7"):
        bridge.configure_bridge_device("cuda:7")
    assert device_manager.device == torch.device("cuda", 0)


def test_a_tokenizer_built_before_the_device_moves_stays_where_it_was(tokenizer, monkeypatch):
    """Oracle: the tokenizer's own device and the device of what it emits, after a late call.

    This is why the device is configured first. The tokenizer read the device when it was
    built. A later call returns `cuda:0` and the tokenizer goes on emitting CPU tensors.
    CUDA is planted by patching torch's queries, so no GPU is touched.
    """
    import torch

    from lexlearn import bridge

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    assert bridge.configure_bridge_device("cuda") == torch.device("cuda", 0)
    assert tokenizer.device == torch.device("cpu")
    assert bridge.encode_words(tokenizer, ["cat"]).device == torch.device("cpu")


@pytest.mark.parametrize("spec", ["gpu", "mps", "cuda:x", "CUDA", " cpu", ""])
def test_a_spec_of_any_other_form_raises(spec):
    """Oracle: the contract's list of forms. Anything else is a typo in a config file."""
    import torch
    from bridge.utils import device_manager

    from lexlearn import LexlearnError, bridge

    bridge.configure_bridge_device("cpu")
    with pytest.raises(LexlearnError, match="auto, cpu, cuda"):
        bridge.configure_bridge_device(spec)
    assert device_manager.device == torch.device("cpu")


# --------------------------------------------------------------------------
# Dictionary, pronunciation, screens
# --------------------------------------------------------------------------


def test_lexicon_words_are_the_english_keys_on_disk(tokenizer):
    """Oracle: BRIDGE's bundled `en.json`, read from disk without the tokenizer.

    Junk keys are part of the answer: the list is what BRIDGE holds, not what is a word.
    A key with only a Spanish entry is not in it.
    """
    import bridge as upstream

    from lexlearn import bridge

    path = Path(upstream.__file__).parent / "core" / "pronunciation_lexicons" / "en.json"
    on_disk = {key.lower() for key in json.loads(path.read_text(encoding="utf-8"))}
    words = bridge.lexicon_words(tokenizer)

    assert words == sorted(on_disk)
    assert {"cat", "", "able-bodied", "a42128"} <= set(words)

    entries = tokenizer.phoneme_tokenizer.pronunciation_dict
    spanish_only = next(word for word, entry in entries.items() if "en" not in entry)
    assert spanish_only not in on_disk
    assert spanish_only not in set(words)
    assert bridge.pronunciation(tokenizer, spanish_only) is None


def test_pronunciation_is_the_variant_bridge_encodes(tokenizer):
    """Oracle: BRIDGE's own encoding of each word, read as row ids between the two marks.

    `read` lists two variants, so "the first" is a real choice and the test can fail on it.
    """
    from lexlearn import bridge

    table = tokenizer.phoneme_tokenizer.phoneme_table
    for word in ("cat", "read", "strength", "a", "banana"):
        phonemes = bridge.pronunciation(tokenizer, word)
        encoded = tokenizer.encode([word], language_map={word: "EN"})
        assert encoded.phonological.enc_input_ids[0].tolist() == [
            table.row_index["[BOS]"],
            *(table.row_index[phoneme] for phoneme in phonemes),
            table.row_index["[EOS]"],
        ]

    entry = tokenizer.phoneme_tokenizer.pronunciation_dict["read"]["en"]
    assert entry == [["R", "EH1", "D"], ["R", "IY1", "D"]]
    assert bridge.pronunciation(tokenizer, "read") == ["R", "EH1", "D"]
    # A copy, never the shared list: a caller that edits its result must not edit BRIDGE.
    assert bridge.pronunciation(tokenizer, "read") is not entry[0]
    assert bridge.pronunciation(tokenizer, "qwertyuiopzz") is None
    assert bridge.pronunciation(tokenizer, "Cat") is None


def test_screens_find_every_planted_case_and_keep_the_clean_words(tokenizer):
    """Oracle: planted words with known defects, among clean words that must survive.

    A screen that returned the planted words as clean is broken. One that found nothing on a
    clean list would prove nothing until it had found these.
    """
    from lexlearn import bridge

    words = ["cat", *PLANTED, "dog", "strength"]
    kept, dropped = bridge.screen_words(tokenizer, words)

    assert kept == ["cat", "dog", "strength"]
    assert dropped == PLANTED
    # A generator is enough: the screen takes any iterable.
    assert bridge.screen_words(tokenizer, iter(words)) == (kept, dropped)


def test_the_first_screen_a_word_fails_is_its_reason(tokenizer, tmp_path):
    """Oracle: words planted to fail two screens at once, through BRIDGE's dictionary override.

    The bundled dictionary has no word that is both too long and holds an unknown phoneme,
    so one is planted with `custom_cmudict_path`, BRIDGE's supported way to add entries.
    """
    from bridge import BridgeTokenizer

    from lexlearn import bridge

    long_and_unknown = "e" * 30
    override = tmp_path / "override.json"
    override.write_text(json.dumps({long_and_unknown: {"en": [["EY"]]}}), encoding="utf-8")
    planted = BridgeTokenizer(custom_cmudict_path=str(override))

    _, dropped = bridge.screen_words(
        planted, ["Cattail", "Qwertyuiopzz", "q" * 30, long_and_unknown]
    )
    assert dropped == {
        "Cattail": "not_alphabetic",  # also an unknown phoneme once lower-cased
        "Qwertyuiopzz": "not_alphabetic",  # also no pronunciation
        "q" * 30: "no_pronunciation",  # also too long
        long_and_unknown: "unknown_phoneme",  # also too long
    }


def test_length_caps_sit_exactly_at_bridge_s_position_table(tokenizer, tmp_path):
    """Oracle: BRIDGE's forward pass, at the value just inside and just outside each cap.

    The bundled dictionary has no word at either boundary (its longest clean word has 22
    letters and 20 phonemes), so four are planted through the dictionary override. The two
    the screen keeps must forward through a real model. The 28-letter word the screen drops
    must encode without complaint and then raise in BRIDGE's forward, which is the failure
    the screen exists to prevent.
    """
    from bridge import BridgeTokenizer

    from lexlearn import LexlearnError, bridge

    letters_in, letters_out = "a" * bridge.MAX_LETTERS, "b" * (bridge.MAX_LETTERS + 1)
    override = tmp_path / "override.json"
    override.write_text(
        json.dumps(
            {
                letters_in: {"en": [["AE1", "T"]]},
                letters_out: {"en": [["AE1", "T"]]},
                "soundsin": {"en": [["K"] * bridge.MAX_PHONEMES]},
                "soundsout": {"en": [["K"] * (bridge.MAX_PHONEMES + 1)]},
            }
        ),
        encoding="utf-8",
    )
    planted = BridgeTokenizer(custom_cmudict_path=str(override))

    kept, dropped = bridge.screen_words(planted, [letters_in, letters_out, "soundsin", "soundsout"])
    assert kept == [letters_in, "soundsin"]
    assert dropped == {letters_out: "too_long", "soundsout": "too_long"}

    model = bridge.build_model(_learner(), planted, 1).eval()
    inside = bridge.encode_words(planted, kept)
    assert inside.orthographic.enc_input_ids.shape[1] == 30
    assert inside.phonological.enc_input_ids.shape[1] == 30
    assert tuple(_o2p(model, inside).shape) == (2, 2, bridge.MAX_PHONEMES + 1, 35)

    with pytest.raises(LexlearnError, match="too_long"):
        bridge.encode_words(planted, [letters_out])
    raw = planted.encode([letters_out], language_map={letters_out: "EN"})
    assert raw is not None and raw.orthographic.enc_input_ids.shape[1] == 31
    with pytest.raises(ValueError, match="30-slot position table"):
        _o2p(model, raw)


def test_the_screens_agree_with_what_bridge_encodes(tokenizer):
    """Oracle: BRIDGE's encoding of every 60th dictionary key that the screens keep.

    The screens read the dictionary and the phoneme table, not an encoding. This checks them
    against the real thing on about 1,900 words: no kept word carries the `[UNK]` row, each
    starts with the `EN` token, each fits the 30 positions, and each has one decoder position
    per phoneme plus the end mark. The planted `cattail` shows the comparison can fail: its
    raw encoding does carry row 88.
    """
    from lexlearn import bridge

    table = tokenizer.phoneme_tokenizer.phoneme_table
    unknown = table.row_index["[UNK]"]
    assert unknown == 88
    raw = tokenizer.encode(["cattail"], language_map={"cattail": "EN"})
    assert unknown in raw.phonological.enc_input_ids[0].tolist()

    sample = bridge.lexicon_words(tokenizer)[::60]
    kept, dropped = bridge.screen_words(tokenizer, sample)
    assert len(kept) > 1500 and len(dropped) > 50
    assert len(kept) + len(dropped) == len(sample)

    encoding = bridge.encode_words(tokenizer, kept)
    sounds = encoding.phonological
    assert not bool((sounds.enc_input_ids == unknown).any())
    english = tokenizer.char_tokenizer.char_2_idx["EN"]
    assert bool((encoding.orthographic.enc_input_ids[:, 0] == english).all())
    assert encoding.orthographic.enc_input_ids.shape[1] <= 30
    assert sounds.enc_input_ids.shape[1] <= 30
    valid = (~sounds.dec_pad_mask).sum(dim=1).tolist()
    assert valid == [len(bridge.pronunciation(tokenizer, word)) + 1 for word in kept]


# --------------------------------------------------------------------------
# Encoding
# --------------------------------------------------------------------------


def test_encode_words_puts_the_english_token_first(tokenizer):
    """Oracle: BRIDGE's character vocabulary, with a bare `tokenizer.encode` as the control.

    The control is the trap: the bare call puts the "no language" token first, and a
    lower-case code becomes `[UNK]`. Neither raises. Training uses `EN`.
    """
    from lexlearn import bridge

    ids = tokenizer.char_tokenizer.char_2_idx
    encoding = bridge.encode_words(tokenizer, ["cat", "strength", "a"])
    assert encoding.orthographic.enc_input_ids[0, 0].item() == ids["EN"]
    assert encoding.orthographic.enc_input_ids[:, 0].tolist() == [ids["EN"]] * 3

    bare = tokenizer.encode(["cat"])
    lower = tokenizer.encode(["cat"], language_map={"cat": "en"})
    assert bare.orthographic.enc_input_ids[0, 0].item() == ids["--"] != ids["EN"]
    assert lower.orthographic.enc_input_ids[0, 0].item() == ids["[UNK]"] != ids["EN"]


def test_encode_words_lays_cat_out_as_computed_by_hand(tokenizer):
    """Oracle: a hand computation from BRIDGE's character vocabulary and phoneme table.

    Spelling: `EN`, start mark, c, a, t, end mark. Decoder inputs are row ids: start mark, K,
    AE1, T. Targets are feature bits, shifted by one: the bits of K, AE1, T, then the end
    mark alone in column 32. `cat` sits beside a longer word so its padding is checked too.
    """
    import torch

    from lexlearn import bridge

    ids = tokenizer.char_tokenizer.char_2_idx
    table = tokenizer.phoneme_tokenizer.phoneme_table
    encoding = bridge.encode_words(tokenizer, ["cat", "strength"])
    spelling, sounds = encoding.orthographic, encoding.phonological

    assert len(encoding) == 2
    assert spelling.targets is None
    assert spelling.enc_input_ids[0].tolist() == [
        *(ids[token] for token in ("EN", "[BOS]", "c", "a", "t", "[EOS]")),
        *[ids["[PAD]"]] * 5,
    ]
    rows = [table.row_index[name] for name in ("[BOS]", "K", "AE1", "T")]
    pad = table.row_index["[PAD]"]
    assert sounds.dec_input_ids[0].tolist() == [*rows, *[pad] * 4]
    assert sounds.dec_pad_mask[0].tolist() == [False] * 4 + [True] * 4

    targets = sounds.phon_targets
    assert tuple(targets.shape) == (2, 8, 35) and targets.dtype == torch.int64
    for position, name in enumerate(("K", "AE1", "T", "[EOS]")):
        bits = table.multihot[table.row_index[name], :35].long()
        assert torch.equal(targets[0, position], bits)
    assert torch.nonzero(targets[0, 3]).flatten().tolist() == [32]
    assert bool((targets[0, 4:] == 35).all())


@pytest.mark.parametrize(
    ("word", "reason"),
    [
        ("qwertyuiopzz", "no_pronunciation"),
        ("Cat", "not_alphabetic"),
        ("cattail", "unknown_phoneme"),
        ("supercalifragilisticexpealidoshus", "too_long"),
    ],
)
def test_encode_words_refuses_a_word_the_screens_drop(tokenizer, word, reason):
    """Oracle: planted words. The error must name the word and say why.

    BRIDGE alone returns `None` for the first and encodes the other three without complaint:
    `Cat` under the "no language" token, `cattail` with the `[UNK]` row, the last one too
    long to forward.
    """
    from lexlearn import LexlearnError, bridge

    with pytest.raises(LexlearnError) as raised:
        bridge.encode_words(tokenizer, ["cat", word, "dog"])
    assert repr(word) in str(raised.value)
    assert reason in str(raised.value)
    assert "'dog'" not in str(raised.value)


def test_encode_words_counts_the_words_it_does_not_list(tokenizer):
    """Oracle: a count done by hand. Twelve bad words: ten are named and two are counted."""
    from lexlearn import LexlearnError, bridge

    bad = [f"Word{letter}" for letter in "abcdefghijkl"]
    with pytest.raises(LexlearnError) as raised:
        bridge.encode_words(tokenizer, ["cat", *bad])
    message = str(raised.value)
    assert "12 word(s)" in message
    assert sum(repr(word) in message for word in bad) == 10
    assert message.endswith("and 2 more")


def test_encode_words_raises_when_bridge_returns_nothing(tokenizer):
    """Oracle: the contract, on a planted `None`.

    BRIDGE's `encode` answers `None` for a word it cannot pronounce. The screens stop such a
    word first, so the `None` is planted through a stand-in that keeps the real dictionary
    and table. The seam must raise and name the words, never hand the `None` on.
    """
    from lexlearn import LexlearnError, bridge

    class Silent:
        phoneme_tokenizer = tokenizer.phoneme_tokenizer

        def encode(self, words, language_map):
            return None

    assert bridge.screen_words(Silent(), ["cat", "dog"]) == (["cat", "dog"], {})
    with pytest.raises(LexlearnError, match="no encoding.*'cat', 'dog'"):
        bridge.encode_words(Silent(), ["cat", "dog"])


def test_encode_words_of_nothing_is_a_programming_error(tokenizer):
    """Oracle: the contract. An empty batch is a bug in the caller, so `ValueError`."""
    from lexlearn import bridge

    with pytest.raises(ValueError, match="no words"):
        bridge.encode_words(tokenizer, [])


# --------------------------------------------------------------------------
# take
# --------------------------------------------------------------------------


def test_take_equals_a_fresh_encoding_of_the_same_words(tokenizer):
    """Oracle: BRIDGE's own encoding of the subset, as an independent reference.

    The four words share a length, so the subset encodes to the same width and every tensor
    must match exactly. The index reorders and repeats a row.
    """
    import torch

    from lexlearn import bridge

    words = ["cat", "dog", "bat", "hat"]
    parent = bridge.encode_words(tokenizer, words)
    index = torch.tensor([2, 0, 2])
    taken = _tensors(bridge.take(parent, index))
    fresh = _tensors(bridge.encode_words(tokenizer, ["bat", "cat", "bat"]))

    assert taken["orthographic.targets"] is None and fresh["orthographic.targets"] is None
    for name, tensor in fresh.items():
        if tensor is not None:
            assert taken[name].dtype == tensor.dtype, name
            assert torch.equal(taken[name], tensor), name
    assert not torch.equal(
        taken["orthographic.enc_input_ids"][0], parent.orthographic.enc_input_ids[0]
    )


def test_take_keeps_the_parent_width_and_fills_it_with_padding(tokenizer):
    """Oracle: BRIDGE's encoding of the subset, plus the meaning of each pad value.

    Taken from a parent that holds a longer word, the rows are wider than a fresh encoding.
    The shared columns must match the fresh encoding exactly. The extra ones must be
    padding: mask True, and 35 in every target column.
    """
    import torch

    from lexlearn import bridge

    parent = bridge.encode_words(tokenizer, ["cat", "strength", "a"])
    taken = _tensors(bridge.take(parent, torch.tensor([2, 0])))
    fresh = _tensors(bridge.encode_words(tokenizer, ["a", "cat"]))

    for name, tensor in fresh.items():
        if tensor is None:
            continue
        width = tensor.shape[1]
        assert taken[name].shape[1] == _tensors(parent)[name].shape[1] > width, name
        assert torch.equal(taken[name][:, :width], tensor), name
        extra = taken[name][:, width:]
        if name.endswith("pad_mask"):
            assert bool(extra.all()), name
        elif name.endswith("targets"):
            assert bool((extra == 35).all()), name


def test_take_round_trips_through_a_permutation(tokenizer):
    """Oracle: an invariant. A permutation followed by its inverse gives the parent back.

    Also: the parent is not changed by being taken from.
    """
    import numpy as np
    import torch

    from lexlearn import bridge

    words = ["cat", "strength", "a", "banana", "dog", "spelling"]
    parent = bridge.encode_words(tokenizer, words)
    before = {name: None if t is None else t.clone() for name, t in _tensors(parent).items()}

    order = np.random.default_rng(7).permutation(len(words))
    inverse = np.argsort(order)
    assert not np.array_equal(order, np.arange(len(words)))
    shuffled = bridge.take(parent, torch.from_numpy(order))
    restored = _tensors(bridge.take(shuffled, torch.from_numpy(inverse)))

    assert len(shuffled) == len(words)
    assert not torch.equal(shuffled.phonological.dec_input_ids, parent.phonological.dec_input_ids)
    for name, tensor in before.items():
        if tensor is None:
            assert restored[name] is None, name
        else:
            assert torch.equal(restored[name], tensor), name
            assert torch.equal(_tensors(parent)[name], tensor), name


def test_extra_padding_is_rounding_in_eval_mode_and_a_new_dropout_draw_in_train_mode(tokenizer):
    """Oracle: the loss of the same eight words, narrow and wide, with two controls.

    The words are encoded alone, and taken from a parent that also holds a long word. The
    taken rows carry more padding and differ in nothing else. In eval mode the two losses
    must agree to float32 rounding: the allowance is 1e-06 of the loss, where at most 8e-08
    was measured. In train mode under one torch seed they must not: the padded width changes
    which dropout mask is drawn. Measured over 20 seeds, the gap had a median of 5e-03 of
    the loss and was never under 1e-03.

    The controls. The narrow encoding run twice under one seed must give exactly the same
    loss, so the gap belongs to the padding and not to anything loose between two runs. And
    a new dropout seed on the narrow encoding must move the loss by about as much as the
    padding does, within a factor of 4: that is all the padding amounts to.
    """
    import statistics

    import torch
    from torch.nn.functional import cross_entropy

    from lexlearn import bridge

    words = ["cat", "dog", "sun", "cup", "map", "bed", "fish", "leg"]
    narrow = bridge.encode_words(tokenizer, words)
    parent = bridge.encode_words(tokenizer, [*words, "responsibility"])
    wide = bridge.take(parent, torch.arange(len(words)))
    assert narrow.orthographic.enc_input_ids.shape[1] == 7
    assert wide.orthographic.enc_input_ids.shape[1] == 17
    assert wide.phonological.dec_input_ids.shape[1] > narrow.phonological.dec_input_ids.shape[1]
    model = bridge.build_model(_learner(), tokenizer, init_seed=1)

    def loss(encoding, seed: int) -> float:
        torch.manual_seed(seed)
        logits = _o2p(model, encoding)
        return float(cross_entropy(logits, encoding.phonological.phon_targets, ignore_index=35))

    model.eval()
    assert abs(loss(wide, 0) - loss(narrow, 0)) < 1e-6 * loss(narrow, 0)

    model.train()
    padding, reseed = [], []
    for seed in range(20):
        alone = loss(narrow, seed)
        assert loss(narrow, seed) == alone
        padding.append(abs(loss(wide, seed) - alone) / alone)
        reseed.append(abs(loss(narrow, seed + 1000) - alone) / alone)
    assert min(padding) > 1e-6
    assert statistics.median(padding) > 1e-3
    assert 0.25 < statistics.median(padding) / statistics.median(reseed) < 4


# --------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------


def test_each_depth_reaches_its_own_stack(tokenizer):
    """Oracle: the layers BRIDGE built, counted on the model.

    The three depths are all different, so a swap of any two fields fails. The two stacks
    print to sound never reaches hold one layer each whatever the learner asks for.
    """
    from bridge import VocabSpec

    from lexlearn import bridge

    learner = _learner(encoder_layers=3, decoder_layers=2, mixing_layers=4, d_embedding=5)
    vocab = VocabSpec.from_tokenizer(tokenizer)
    config = bridge.model_config_for(learner, vocab, 11)

    assert config.num_orth_enc_layers == 3
    assert config.num_phon_dec_layers == 2
    assert config.num_mixing_enc_layers == 4
    assert config.num_phon_enc_layers == 1
    assert config.num_orth_dec_layers == 1
    assert (config.d_model, config.nhead, config.d_embedding, config.seed) == (32, 2, 5, 11)
    assert config.vocab == vocab

    model = bridge.build_model(learner, tokenizer, 11)
    assert model.model_config == config
    assert len(model.orthography_encoder.transformer_encoder.layers) == 3
    assert len(model.phonology_decoder.transformer_decoder.layers) == 2
    assert len(model.transformer_mixer.transformer_encoder.layers) == 4
    assert len(model.phonology_encoder.transformer_encoder.layers) == 1
    assert len(model.orthography_decoder.transformer_decoder.layers) == 1
    assert tuple(model.global_embedding.shape) == (1, 5, 32)


def test_parameter_count_grows_by_one_layer_per_step_of_depth(tokenizer):
    """Oracle: the analytic size of one transformer layer at width `d`, feed-forward `4 d`.

    An encoder layer is self-attention `4 d^2 + 4 d`, feed-forward `8 d^2 + 5 d` and two
    norms `4 d`: `12 d^2 + 13 d`. A decoder layer adds cross-attention and a third norm:
    `16 d^2 + 19 d`. At `d = 32` that is 12,704 and 16,992.
    """
    from lexlearn import bridge

    d = 32
    encoder_layer, decoder_layer = 12 * d * d + 13 * d, 16 * d * d + 19 * d
    assert (encoder_layer, decoder_layer) == (12_704, 16_992)

    def count(**depths) -> int:
        return _parameters(bridge.build_model(_learner(**depths), tokenizer, 1))

    base = count()
    assert count(encoder_layers=2) - base == encoder_layer
    assert count(encoder_layers=3) - base == 2 * encoder_layer
    assert count(mixing_layers=2) - base == encoder_layer
    assert count(decoder_layers=2) - base == decoder_layer


def test_print_to_sound_trains_the_three_stacks_and_not_the_other_two(tokenizer):
    """Oracle: the gradients after one print-to-sound backward pass.

    This is why the sound encoder and the spelling decoder are built at depth 1: no gradient
    reaches either. The loss is BRIDGE's own form, cross-entropy over the two-way axis with
    the pad column ignored.
    """
    import torch

    from lexlearn import bridge

    model = bridge.build_model(_learner(), tokenizer, 1)
    encoding = bridge.encode_words(tokenizer, ["cat", "strength", "a"])
    logits = model(
        task="o2p",
        orth_enc_input=encoding.orthographic.enc_input_ids,
        orth_enc_pad_mask=encoding.orthographic.enc_pad_mask,
        phon_dec_input=encoding.phonological.dec_input_ids,
        phon_dec_pad_mask=encoding.phonological.dec_pad_mask,
    )["phon"]
    loss = torch.nn.functional.cross_entropy(
        logits, encoding.phonological.phon_targets, ignore_index=35
    )
    loss.backward()

    trained = {name.split(".")[0] for name, p in model.named_parameters() if p.grad is not None}
    untouched = {name.split(".")[0] for name, p in model.named_parameters() if p.grad is None}
    assert {"orthography_encoder", "transformer_mixer", "phonology_decoder"} <= trained
    assert {"phonology_encoder", "orthography_decoder"} <= untouched
    assert not trained & untouched


def test_build_model_is_fixed_by_its_seed_and_reseeds_the_process(tokenizer):
    """Oracle: bitwise equality, with another seed as the control, and torch's own seed.

    Two builds under different process seeds must agree when their starting seed agrees.
    After the build torch reports the starting seed as its own, which is the trap: the
    caller's next random draw follows from it unless the caller reseeds.
    """
    import torch

    from lexlearn import bridge

    torch.manual_seed(4242)
    first = bridge.build_model(_learner(), tokenizer, 7)
    assert torch.initial_seed() == 7
    torch.manual_seed(999)
    again = bridge.build_model(_learner(), tokenizer, 7)
    other = bridge.build_model(_learner(), tokenizer, 8)
    assert torch.initial_seed() == 8

    pairs = list(zip(first.parameters(), again.parameters(), strict=True))
    assert all(torch.equal(a, b) for a, b in pairs)
    controls = zip(first.parameters(), other.parameters(), strict=True)
    assert sum(not torch.equal(a, b) for a, b in controls) > 10
    assert first.training
    assert first.device == torch.device("cpu")


# --------------------------------------------------------------------------
# Inventory
# --------------------------------------------------------------------------


def test_inventory_is_the_86_phonemes_then_the_end_mark(tokenizer):
    """Oracle: BRIDGE's phoneme table.

    Names are the table's phonemes in table order, then `[EOS]`. Rows are 0 or 1, all
    different, and none uses the `[BOS]`, `[UNK]` or `[SPC]` column. The end mark has
    column 32 on and nothing else.
    """
    import torch
    from bridge import load_phoneme_table

    from lexlearn import bridge

    table = load_phoneme_table("cpu")
    inventory = bridge.phoneme_inventory("cpu")

    assert len(inventory.names) == 87
    assert list(inventory.names[:86]) == table.phonemes
    assert inventory.names[86] == "[EOS]"
    assert tuple(inventory.rows.shape) == (87, bridge.OUTPUT_COLUMNS)
    assert inventory.rows.is_floating_point()
    assert inventory.rows.device == torch.device("cpu")
    assert set(inventory.rows.unique().tolist()) == {0.0, 1.0}
    assert len({tuple(row.tolist()) for row in inventory.rows}) == 87

    assert torch.nonzero(inventory.rows[86]).flatten().tolist() == [32]
    assert torch.equal(inventory.rows[:86, : bridge.ARTICULATORY], table.phonetic_features)
    assert float(inventory.rows[:86, bridge.ARTICULATORY :].sum()) == 0.0
    assert float(inventory.rows[:, [31, 33, 34]].sum()) == 0.0

    with pytest.raises(dataclasses.FrozenInstanceError):
        inventory.names = ()


def test_b_is_p_with_voice(tokenizer):
    """Oracle: the feature table by column. B and P differ in the voice column alone.

    The readout's worked example rests on this pair: P with voice raised must read as B.
    """
    import torch

    from lexlearn import bridge

    inventory = bridge.phoneme_inventory("cpu")
    p = inventory.rows[inventory.names.index("P")]
    b = inventory.rows[inventory.names.index("B")]
    assert torch.nonzero(p).flatten().tolist() == [0, 6]  # labial, stop
    assert torch.nonzero(b).flatten().tolist() == [0, 6, 14]  # labial, stop, voice


def test_every_valid_target_is_exactly_one_inventory_row(tokenizer):
    """Oracle: each word's pronunciation, position by position.

    Every valid target position must equal one inventory row and no other, and that row's
    name must be the phoneme the pronunciation lists there, with `[EOS]` at the last valid
    position. Padded positions hold 35 and must match no row at all.
    """
    from lexlearn import bridge

    words = ["cat", "strength", "a", "read", "banana", "book", "thought", "judge"]
    inventory = bridge.phoneme_inventory("cpu")
    sounds = bridge.encode_words(tokenizer, words).phonological
    targets, valid = sounds.phon_targets, ~sounds.dec_pad_mask

    # (B, T, K): does target position (b, t) equal inventory row k on all 35 bits?
    equal = (targets[:, :, None, :] == inventory.rows.long()[None, None, :, :]).all(dim=3)
    matches = equal.sum(dim=2)
    assert bool((matches[valid] == 1).all())
    assert bool((matches[~valid] == 0).all())
    assert int((~valid).sum()) > 0

    read = equal.long().argmax(dim=2)
    for b, word in enumerate(words):
        expected = [*bridge.pronunciation(tokenizer, word), "[EOS]"]
        assert int(valid[b].sum()) == len(expected)
        assert [inventory.names[k] for k in read[b, : len(expected)].tolist()] == expected


# --------------------------------------------------------------------------
# Saved weights
# --------------------------------------------------------------------------


def test_weights_round_trip_gives_bitwise_equal_outputs(tokenizer, tmp_path):
    """Oracle: bitwise equality of logits on a batch, with the starting weights as the control.

    The weights are moved off their starting values before the save. Without that the test
    proves nothing: the saved configuration carries the starting seed, so a reload that
    ignored the weights would rebuild the very same model. The control is that rebuilt
    model, same learner and same seed, and it must give different logits.

    The save holds the configuration and the weights and nothing else. The reload is in eval
    mode and on the device asked for.
    """
    import torch

    from lexlearn import bridge

    encoding = bridge.encode_words(tokenizer, ["cat", "strength", "a", "banana"])
    model = bridge.build_model(_learner(decoder_layers=2), tokenizer, 5).eval()
    generator = torch.Generator().manual_seed(123)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    reference = _o2p(model, encoding)

    target = tmp_path / "run" / "weights" / "ckpt-0000000512.pt"
    assert bridge.save_weights(model, target) == target
    assert target.is_file()
    saved = torch.load(target, map_location="cpu", weights_only=False)
    assert set(saved) == {"model_config", "model_state_dict"}

    loaded = bridge.load_weights(target, "cpu")
    assert not loaded.training
    assert loaded.device == torch.device("cpu")
    assert loaded.model_config == model.model_config
    assert torch.equal(_o2p(loaded, encoding), reference)

    starting = bridge.build_model(_learner(decoder_layers=2), tokenizer, 5).eval()
    assert not torch.equal(_o2p(starting, encoding), reference)


def test_a_save_made_against_another_phoneme_table_is_refused(tokenizer, tmp_path):
    """Oracle: a planted fingerprint. The same file loads before the plant and raises after.

    BRIDGE only warns here and loads the weights anyway, under ids that do not mean what
    they meant in training.
    """
    import torch

    from lexlearn import LexlearnError, bridge

    target = bridge.save_weights(bridge.build_model(_learner(), tokenizer, 5), tmp_path / "w.pt")
    assert not bridge.load_weights(target, "cpu").training

    saved = torch.load(target, map_location="cpu", weights_only=False)
    vocab = saved["model_config"].vocab.model_copy(
        update={"phon_table_fingerprint": "deadbeefdeadbeef"}
    )
    saved["model_config"] = saved["model_config"].model_copy(update={"vocab": vocab})
    torch.save(saved, target)

    with pytest.raises(LexlearnError, match="deadbeefdeadbeef"):
        bridge.load_weights(target, "cpu")


# --------------------------------------------------------------------------
# Provenance
# --------------------------------------------------------------------------


def test_provenance_names_the_bridge_that_is_installed(tokenizer):
    """Oracle: the installed wheel's own record of its commit, and BRIDGE's phoneme table.

    `bridge_sha` is read from `uv.lock`. The wheel's `direct_url.json` is written by the
    installer and says which commit is in `.venv`. If the two differ, the environment is
    out of step with the lock and every sidecar would name code that did not run.
    """
    import importlib.metadata

    import torch
    from bridge import load_phoneme_table

    from lexlearn import bridge

    record = bridge.bridge_provenance(tokenizer)
    assert set(record) == {
        "bridge_sha",
        "bridge_version",
        "torch_version",
        "device",
        "cuda_available",
        "phon_table_fingerprint",
    }
    assert all(isinstance(value, str) for value in record.values())
    assert record["phon_table_fingerprint"] == load_phoneme_table("cpu").fingerprint
    assert record["device"] == "cpu"
    assert record["cuda_available"] == str(torch.cuda.is_available())
    assert record["torch_version"] == torch.__version__
    assert record["bridge_version"] == importlib.metadata.version("bridge")

    text = importlib.metadata.distribution("bridge").read_text("direct_url.json")
    commit = json.loads(text or "{}").get("vcs_info", {}).get("commit_id")
    if commit is None:
        pytest.skip("BRIDGE was not installed from git, so the wheel records no commit")
    assert record["bridge_sha"] == commit


# --------------------------------------------------------------------------
# Import cost
# --------------------------------------------------------------------------


def test_importing_the_seam_loads_neither_torch_nor_bridge(python_executable):
    """Oracle: `sys.modules` of a fresh interpreter, with a planted import as the control.

    The seam imports torch and BRIDGE inside its functions, so the CLI can start and print
    its help without either. The control imports torch outright in the same kind of process
    and must be seen, or the check could not tell.
    """
    import subprocess

    def loaded(statement: str) -> list[str]:
        code = f"import sys; {statement}; print(*sorted({{'torch', 'bridge'}} & set(sys.modules)))"
        done = subprocess.run(
            [python_executable, "-c", code], capture_output=True, text=True, check=True
        )
        return done.stdout.split()

    assert loaded("import lexlearn.bridge") == []
    assert loaded("import lexlearn.bridge, torch") == ["torch"]


def test_pronunciation_count_is_the_number_of_listed_variants(tokenizer) -> None:
    """Oracle: BRIDGE's own dictionary, read directly. `read` lists two pronunciations and
    `the` three, `cat` one, and a string with no entry none. The count is what
    `lexlearn.words.build_words` uses to leave every word with several pronunciations out."""
    from lexlearn import bridge

    entries = tokenizer.phoneme_tokenizer.pronunciation_dict
    for word, expected in (("cat", 1), ("read", 2), ("the", 3)):
        assert len(entries[word]["en"]) == expected, "BRIDGE's dictionary changed under the test"
        assert bridge.pronunciation_count(tokenizer, word) == expected
    assert bridge.pronunciation_count(tokenizer, "qwertyuiopzz") == 0
    assert bridge.pronunciation_count(tokenizer, "Cat") == 0, "keys are lower case"
