"""BRIDGE facts the pipeline relies on, pinned so a BRIDGE bump fails here and not in a result.

`docs/bridge.md` states each fact. This file runs it against the installed package. Nothing here
imports `lexlearn`: these tests pin BRIDGE itself, and `tests/test_bridge.py` tests our wrapper.

**If a test fails after a bump, find out why before touching the test.** Each docstring names
the `lexlearn` module that relies on the fact. That module is what to re-read, because the
failure means one of its assumptions moved.

Every test runs on CPU: a module fixture points BRIDGE's device singleton at `cpu` and puts the
previous device back afterwards. Exact quantities (ids, masks, shapes, counts, names) are
compared exactly. Floats get one tolerance, :data:`REL_TOL`.

Measured at BRIDGE commit `32b66a459500c2decc55bd308502f848021f3526`, torch 2.13.0, CPU,
float32, 2 threads.
"""

from __future__ import annotations

import csv
import inspect
import pickle
import random
import string
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import torch
    from bridge import BridgeDataset, BridgeEncoding, BridgeTokenizer, Model

pytestmark = pytest.mark.bridge

#: The one float tolerance in this file, relative to the size of the reference.
#:
#: The floor, measured: a loss computed twice on the same eight words in a different batch order
#: differs by at most 1.6e-07 of its size. The effect under test, extra padding, moved it by at
#: most 4.3e-07 (50 cases: two model shapes, five seeds and batches of 4, 8 and 16 at random
#: weights, then 20 batches on a model trained 600 steps). Planted real differences, one word
#: swapped or the language token changed, moved it by 6.2e-04 or more. 1e-05 sits 20 times
#: above the largest noise and 60 times below the smallest signal.
REL_TOL = 1e-5

#: `VocabSpec.from_tokenizer(BridgeTokenizer())`, every field. The three `phon_*_id` values are
#: feature columns, not rows of the phoneme table.
VOCAB_SPEC = {
    "orth_vocab_size": 109,
    "phon_vocab_size": 36,
    "orth_pad_id": 2,
    "orth_bos_id": 0,
    "orth_eos_id": 1,
    "phon_pad_id": 35,
    "phon_bos_id": 31,
    "phon_eos_id": 32,
    "phon_table_fingerprint": "4c4a9c388f46bc35",
}

#: The five bookkeeping tokens in each id space. Rows index the 91-row phoneme table and are
#: what the decoder takes in. Columns index the 36 features and are what it puts out.
SPECIAL_ROWS = {"[BOS]": 86, "[EOS]": 87, "[UNK]": 88, "[SPC]": 89, "[PAD]": 90}
SPECIAL_COLUMNS = {"[BOS]": 31, "[EOS]": 32, "[UNK]": 33, "[SPC]": 34, "[PAD]": 35}

#: The 31 articulatory features in column order, grouped as `docs/bridge.md` lists them. The
#: csv is a flat header; the group names are ours.
FEATURE_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("place", ("labial", "dental", "alveolar", "palatal", "velar", "glottal")),
    ("manner", ("stop", "fricative", "affricate", "nasal", "liquid", "glide", "rhotic", "tap")),
    ("voicing", ("voice",)),
    ("backness", ("front", "center", "back")),
    ("height", ("close", "close-mid", "mid", "open-mid", "near-open", "open")),
    ("quality", ("tense", "retroflex", "round")),
    ("offglide", ("post_y", "post_w")),
    ("stress", ("primary", "secondary")),
)

#: `ModelConfig` and `TrainingConfig`, every field name.
MODEL_CONFIG_FIELDS = {
    "num_phon_enc_layers",
    "num_orth_enc_layers",
    "num_mixing_enc_layers",
    "num_phon_dec_layers",
    "num_orth_dec_layers",
    "d_model",
    "nhead",
    "d_embedding",
    "seed",
    "vocab",
}
TRAINING_CONFIG_FIELDS = {
    "learning_rate",
    "training_pathway",
    "model_artifacts_dir",
    "weight_decay",
    "checkpoint_path",
}

#: Top-level parts of `Model` that a print-to-sound backward pass reaches, and those it does not.
REACHED_ON_O2P = {
    "global_embedding",
    "orthography_embedding",
    "orth_position_embedding",
    "phonology_embedding",
    "phon_position_embedding",
    "orthography_encoder",
    "transformer_mixer",
    "phonology_decoder",
    "linear_phonology_decoder",
}
UNREACHED_ON_O2P = {
    "phonology_encoder",
    "orthography_decoder",
    "linear_orthography_decoder",
    "gp_multihead_attention",
    "gp_layer_norm",
    "pg_multihead_attention",
    "pg_layer_norm",
    "reduce",
    "reduce_layer_norm",
}

#: Real words of mixed length. The two long ones widen the encoding of the whole set, so a batch
#: of short words drawn from it carries padding that the same words encoded alone do not.
WORDS: tuple[str, ...] = (
    "a", "an", "at", "cat", "dog", "bat", "hat", "cot", "car", "scat", "rat", "mat",
    "pat", "sat", "fat", "vat", "tap", "top", "strength", "elephant", "thought", "school",
    "understanding", "responsibility",
)  # fmt: skip

#: Eight short words of :data:`WORDS`, by position: neither sorted nor contiguous, which a
#: `BridgeDataset` slice cannot express and an index tensor can.
BATCH: tuple[int, ...] = (3, 5, 0, 9, 12, 16, 7, 1)


# --------------------------------------------------------------------------------------
# Fixtures and helpers
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module", autouse=True)
def _cpu() -> Iterator[None]:
    """Point BRIDGE's device singleton at CPU for this module, then put it back.

    It must happen before any BRIDGE object is built: each reads the singleton in its own
    constructor.
    """
    from bridge.utils import device_manager

    previous = device_manager.device
    device_manager.set_device("cpu")
    yield
    device_manager.set_device(previous)


@pytest.fixture(scope="module")
def tok(_cpu: None) -> BridgeTokenizer:
    """One tokenizer for the module. Building one parses the pronunciation lexicon."""
    from bridge import BridgeTokenizer

    return BridgeTokenizer()


def _encode(tok: BridgeTokenizer, words: Sequence[str]) -> BridgeEncoding:
    """Encode words as English, the way the pipeline does: the map is always passed."""
    encoding = tok.encode(list(words), language_map={word: "EN" for word in words})
    assert encoding is not None, f"no pronunciation for one of {list(words)}"
    return encoding


def _take(encoding: BridgeEncoding, rows: Sequence[int]) -> BridgeEncoding:
    """Rows `rows` of every tensor of an encoding, as a new encoding.

    The same operation as `lexlearn.bridge.take`, written out here so that this file depends
    on BRIDGE alone.
    """
    import torch
    from bridge import BridgeEncoding, EncodingComponent

    index = torch.tensor(list(rows))

    def part(component: EncodingComponent) -> EncodingComponent:
        return EncodingComponent(
            enc_input_ids=component.enc_input_ids[index],
            enc_pad_mask=component.enc_pad_mask[index],
            dec_input_ids=component.dec_input_ids[index],
            dec_pad_mask=component.dec_pad_mask[index],
            targets=None if component.targets is None else component.targets[index],
        )

    return BridgeEncoding(
        orthographic=part(encoding.orthographic), phonological=part(encoding.phonological)
    )


def _model(tok: BridgeTokenizer, seed: int | None = 1, **options: Any) -> Model:
    """A small `Model` built straight from BRIDGE: width 64, two heads, BRIDGE's depths."""
    from bridge import Model, ModelConfig, VocabSpec

    settings: dict[str, Any] = {
        "vocab": VocabSpec.from_tokenizer(tok),
        "seed": seed,
        "d_model": 64,
        "nhead": 2,
    }
    settings.update(options)
    return Model(ModelConfig(**settings))


def _o2p(model: Model, encoding: BridgeEncoding) -> torch.Tensor:
    """One print-to-sound forward pass without gradients: the `(B, 2, T, 35)` logits."""
    import torch

    with torch.no_grad():
        return model(
            task="o2p",
            orth_enc_input=encoding.orthographic.enc_input_ids,
            orth_enc_pad_mask=encoding.orthographic.enc_pad_mask,
            phon_dec_input=encoding.phonological.dec_input_ids,
            phon_dec_pad_mask=encoding.phonological.dec_pad_mask,
        )["phon"]


def _dataset(
    tmp_path: Path, tok: BridgeTokenizer, words: Sequence[str], name: str
) -> BridgeDataset:
    """A `BridgeDataset` over `words`, from a csv with the `word_raw` header BRIDGE expects."""
    from bridge import BridgeDataset, DatasetConfig

    path = tmp_path / f"{name}.csv"
    path.write_text("word_raw\n" + "\n".join(words) + "\n", encoding="utf-8")
    return BridgeDataset(DatasetConfig(dataset_filepath=str(path)), tokenizer=tok)


def _scaled_deviation(values: torch.Tensor, reference: torch.Tensor) -> float:
    """Largest absolute difference over the largest size of the reference.

    Not an elementwise relative error, which blows up wherever both values are near zero.
    """
    return float((values - reference).abs().max() / reference.abs().max())


def _phonreps_csv() -> tuple[list[str], list[list[str]]]:
    """The header and data rows of BRIDGE's feature table, read with the csv module alone."""
    import bridge

    path = Path(bridge.__file__).parent / "core" / "phonreps.csv"
    with path.open(encoding="utf-8", newline="") as handle:
        header, *rows = list(csv.reader(handle))
    return header, rows


# --------------------------------------------------------------------------------------
# Vocabulary: letters in, feature columns out
# --------------------------------------------------------------------------------------


def test_vocabulary_spec_and_letter_ids(tok: BridgeTokenizer) -> None:
    """The vocabulary sizes, the bookkeeping ids and the letter ids are as documented.

    Relied on by `lexlearn.bridge` (`model_config_for` passes the spec, `bridge_provenance`
    records the fingerprint, `encode_words` expects language token 7).

    Oracle: a pinned baseline for the spec, and a hand derivation for the letters. The letter
    vocabulary is 6 specials, then 3 language tokens, then `string.printable`, so a character
    sits at `9 + string.printable.index(character)`.
    """
    from bridge import VocabSpec

    assert VocabSpec.from_tokenizer(tok).model_dump() == VOCAB_SPEC

    letters = tok.char_tokenizer.char_2_idx
    assert len(letters) == 6 + 3 + len(string.printable) == 109
    assert (letters["[UNK]"], letters["--"], letters["EN"]) == (3, 6, 7)

    by_hand = [7, 0, *(9 + string.printable.index(character) for character in "cat"), 1]
    assert by_hand == [7, 0, 21, 19, 38, 1]
    assert _encode(tok, ["cat"]).orthographic.enc_input_ids[0].tolist() == by_hand


def test_feature_columns_are_the_documented_thirty_one() -> None:
    """The 31 articulatory features come in the order and groups `docs/bridge.md` lists.

    Relied on by `lexlearn.bridge` (`ARTICULATORY = 31`, `OUTPUT_COLUMNS = 35`) and by the
    paper's description of the learner's output.

    Oracle: a pinned baseline, the feature list as written in the document.
    """
    from bridge import load_phoneme_table

    header, rows = _phonreps_csv()
    documented = [name for _group, names in FEATURE_GROUPS for name in names]
    assert len(documented) == 31
    assert header == ["phone", *(f"#{name}" for name in documented)]
    assert len(rows) == 86

    table = load_phoneme_table()
    assert table.base_dim == 31
    assert {token: table.feature_of(token) for token in SPECIAL_COLUMNS} == SPECIAL_COLUMNS


def test_phoneme_table_has_two_id_spaces() -> None:
    """Rows say which phoneme, columns say which feature, and the same int can be either.

    The table is `(91, 36)`: 86 phonemes then 5 bookkeeping rows, and 31 features then 5
    bookkeeping columns. `[PAD]` is row 90 and column 35, while row 35 is the vowel `UH1`.
    `row_of` and `feature_of` both return a plain `int`, so a mix-up gives a number.

    Relied on by `lexlearn.bridge.phoneme_inventory` (86 real rows plus the `[EOS]` row, cut to
    35 columns) and `lexlearn.readout.target_index` (every candidate row is distinct).

    Oracle: an independent reading of `phonreps.csv` with the csv module, compared bit for bit.
    """
    import torch
    from bridge import load_phoneme_table

    table = load_phoneme_table()
    assert tuple(table.multihot.shape) == (91, 36)
    assert tuple(table.phonetic_features.shape) == (86, 31)
    assert {token: table.row_index[token] for token in SPECIAL_ROWS} == SPECIAL_ROWS
    assert type(table.row_of("K")) is int and type(table.feature_of("[PAD]")) is int

    _header, rows = _phonreps_csv()
    assert list(table.row_index)[:86] == [row[0] for row in rows], "row order is csv order"
    from_csv = torch.tensor([[int(bit) for bit in row[1:]] for row in rows])
    assert torch.equal(table.multihot[:86, :31].long(), from_csv)

    assert list(table.row_index)[35] == "UH1", "row 35 is a real phoneme, not padding"
    assert not bool(table.multihot[:86, 31:].any()), "no phoneme owns a bookkeeping column"
    for token, row in SPECIAL_ROWS.items():
        assert table.features_of(row).tolist() == [SPECIAL_COLUMNS[token]]

    candidates = torch.cat([table.multihot[:86, :35], table.multihot[87:88, :35]])
    assert len({tuple(row.tolist()) for row in candidates}) == 87, "every candidate is distinct"
    featureless = [row[0] for row in rows if not bool(table.multihot[table.row_of(row[0])].any())]
    assert featureless == ["_"], "silence is the one phoneme with no feature on"


# --------------------------------------------------------------------------------------
# Encodings, targets and the forward pass
# --------------------------------------------------------------------------------------


def test_encoding_components_are_frozen_rows_of_ids_and_masks(tok: BridgeTokenizer) -> None:
    """An encoding is two frozen components of five tensors, padded to the longest word.

    Relied on by `lexlearn.bridge.take`, which rebuilds both components from indexed tensors.

    Oracle: an invariant. Indexing every tensor with the same rows must give the encoding of
    those words, apart from the padding width.
    """
    import dataclasses

    import torch
    from bridge import EncodingComponent

    names = [field.name for field in dataclasses.fields(EncodingComponent)]
    assert names == ["enc_input_ids", "enc_pad_mask", "dec_input_ids", "dec_pad_mask", "targets"]
    assert EncodingComponent.__dataclass_params__.frozen

    full = _encode(tok, WORDS)
    assert len(full) == len(WORDS)
    assert full.orthographic.targets is None, "only the sound side carries targets"
    assert full.phonological.phon_targets is full.phonological.targets
    for component in (full.orthographic, full.phonological):
        assert component.enc_input_ids.dtype == torch.int64
        assert component.dec_input_ids.dtype == torch.int64
        assert component.enc_pad_mask.dtype == torch.bool
        assert component.dec_pad_mask.dtype == torch.bool

    picked = _take(full, BATCH)
    alone = _encode(tok, [WORDS[row] for row in BATCH])
    letters = alone.orthographic.enc_input_ids.shape[1]
    sounds = alone.phonological.dec_input_ids.shape[1]
    assert picked.orthographic.enc_input_ids.shape[1] > letters, "the set is wider than the batch"
    assert picked.phonological.dec_input_ids.shape[1] > sounds
    assert torch.equal(
        picked.orthographic.enc_input_ids[:, :letters], alone.orthographic.enc_input_ids
    )
    assert torch.equal(
        picked.phonological.dec_input_ids[:, :sounds], alone.phonological.dec_input_ids
    )
    assert torch.equal(picked.phonological.targets[:, :sounds], alone.phonological.targets)
    assert bool(picked.orthographic.enc_pad_mask[:, letters:].all()), "the extra width is padding"
    assert bool(picked.phonological.dec_pad_mask[:, sounds:].all())


def test_a_word_of_p_phonemes_has_p_plus_one_decoder_positions(tok: BridgeTokenizer) -> None:
    """Decoder width is `P + 1`, letter-encoder width is `C + 3`, and inputs are row ids.

    The decoder input is `[BOS]` then the phonemes, as rows of the 91-row table. The letter
    encoder input is the language token, `[BOS]`, the letters, `[EOS]`.

    Relied on by `lexlearn.readout.words_correct` (a word has `P + 1` positions to get right)
    and `lexlearn.bridge` (`MAX_LETTERS`, `MAX_PHONEMES`).

    Oracle: an independent count. `P` is the length of the word's first lexicon entry and `C`
    is `len(word)`; neither comes from the encoding.
    """
    from bridge import load_phoneme_table

    table = load_phoneme_table()
    lexicon = tok.phoneme_tokenizer.pronunciation_dict
    for word in ("a", "cat", "strength"):
        phonemes = lexicon[word]["en"][0]
        encoding = _encode(tok, [word])
        assert encoding.orthographic.enc_input_ids.shape[1] == len(word) + 3
        assert encoding.phonological.enc_input_ids.shape[1] == len(phonemes) + 2
        assert int((~encoding.phonological.dec_pad_mask).sum()) == len(phonemes) + 1
        rows = [table.row_index[phoneme] for phoneme in phonemes]
        assert encoding.phonological.dec_input_ids[0].tolist() == [SPECIAL_ROWS["[BOS]"], *rows]

    mixed = _encode(tok, ["a", "strength"])
    assert (~mixed.phonological.dec_pad_mask).sum(dim=1).tolist() == [2, 8]
    assert mixed.phonological.dec_input_ids[0, 2:].unique().tolist() == [SPECIAL_ROWS["[PAD]"]]


def test_targets_are_binary_with_thirty_five_at_padding(tok: BridgeTokenizer) -> None:
    """Targets are `(B, T, 35)` int64: 0 or 1 where valid, 35 in every column where padded.

    The same batch pads its decoder input with row 90. The 35 here is a feature column.

    Relied on by `lexlearn.readout.target_index`, which reads `valid = ~dec_pad_mask` and must
    never compare a padded position.

    Oracle: an invariant, checked separately on the valid and the padded positions.
    """
    import torch

    phonological = _encode(tok, WORDS).phonological
    targets, valid = phonological.targets, ~phonological.dec_pad_mask
    assert targets.dtype == torch.int64
    assert tuple(targets.shape) == (len(WORDS), phonological.dec_input_ids.shape[1], 35)
    assert bool((~valid).any()), "the word set must contain padding for this test to bite"
    assert set(targets[valid].unique().tolist()) == {0, 1}
    assert targets[~valid].unique().tolist() == [SPECIAL_COLUMNS["[PAD]"]]
    assert phonological.dec_input_ids[~valid].unique().tolist() == [SPECIAL_ROWS["[PAD]"]]


def test_each_target_is_the_next_phoneme_and_the_last_is_the_end_mark(
    tok: BridgeTokenizer,
) -> None:
    """Position `t` is scored against phoneme `t + 1`; the last valid one against `[EOS]` alone.

    The end-mark target has exactly column 32 on, and no earlier position has it on. So a word
    read right at every valid position has every phoneme right and the right length.

    Relied on by `lexlearn.readout.words_correct` and by `lexlearn.bridge.phoneme_inventory`,
    whose `[EOS]` row must equal this target.

    Oracle: the phoneme table. Each valid target must equal the first 35 bits of the table row
    that the encoder input names one step later, which ties the two id spaces together.
    """
    import torch
    from bridge import load_phoneme_table

    bits = load_phoneme_table().multihot[:, :35].long()
    phonological = _encode(tok, WORDS).phonological
    valid = ~phonological.dec_pad_mask
    for row in range(len(WORDS)):
        count = int(valid[row].sum())
        following = phonological.enc_input_ids[row, 1 : count + 1]
        assert torch.equal(phonological.targets[row, :count], bits[following])

        last = phonological.targets[row, count - 1]
        assert torch.nonzero(last).flatten().tolist() == [SPECIAL_COLUMNS["[EOS]"]]
        assert not bool(phonological.targets[row, : count - 1, SPECIAL_COLUMNS["[EOS]"]].any())


def test_o2p_forward_returns_two_logits_per_feature_column(tok: BridgeTokenizer) -> None:
    """`model(task="o2p", ...)` returns `{"phon": (B, 2, T, 35)}` float32, `T` the decoder width.

    The head is `Linear(d_model, 70)`: two logits for each of 35 columns. `[PAD]`, column 35,
    is not predicted.

    Relied on by `lexlearn.readout.log_odds` and `lexlearn.readout.score_words`.

    Oracle: the shapes follow from the encoding, which is built independently of the model.
    """
    import torch

    model = _model(tok).eval()
    encoding = _encode(tok, ["cat", "elephant"])
    with torch.no_grad():
        out = model(
            task="o2p",
            orth_enc_input=encoding.orthographic.enc_input_ids,
            orth_enc_pad_mask=encoding.orthographic.enc_pad_mask,
            phon_dec_input=encoding.phonological.dec_input_ids,
            phon_dec_pad_mask=encoding.phonological.dec_pad_mask,
        )
    assert set(out) == {"phon"}
    assert tuple(out["phon"].shape) == (2, 2, encoding.phonological.dec_input_ids.shape[1], 35)
    assert out["phon"].dtype == torch.float32
    assert model.linear_phonology_decoder.out_features == 2 * 35

    with pytest.raises(ValueError, match="Invalid pathway"):
        model(task="O2P")


def test_d_embedding_above_one_constructs_and_forwards(tok: BridgeTokenizer) -> None:
    """`d_embedding` of 1, 2, 4 and 8 all build, and it is the number of vectors print becomes.

    The decoder reads the printed word only through `model.embed_o(...)`, which is
    `(B, d_embedding, d_model)` whatever the word's length.

    Relied on by `lexlearn.bridge.model_config_for` (`LearnerConfig.d_embedding` defaults to 4).

    Oracle: the shape is stated by the configuration, not read back from the model.
    """
    import torch

    encoding = _encode(tok, ["cat", "bat", "hat", "elephant"])
    for width in (1, 2, 4, 8):
        model = _model(tok, seed=5, d_embedding=width).eval()
        with torch.no_grad():
            memory = model.embed_o(
                encoding.orthographic.enc_input_ids, encoding.orthographic.enc_pad_mask
            )
        assert tuple(memory.shape) == (4, width, 64)
        expected = (4, 2, encoding.phonological.dec_input_ids.shape[1], 35)
        assert tuple(_o2p(model, encoding).shape) == expected


def test_valid_logits_do_not_depend_on_padding_or_batch_mates(tok: BridgeTokenizer) -> None:
    """In eval mode, a word scored alone and the same word inside a wide batch give the same
    logits. In train mode dropout makes any two passes differ, so this says nothing there.

    Relied on by `lexlearn.readout.score_words`, whose verdicts must not change with batch
    size, and by `lexlearn.stack.cut`, whose batches keep the width of the whole encoded set.

    Oracle: a differential. The same model reads `cat` alone, 4 positions wide, and as one row
    of 24 words, 15 positions wide. Tolerance :data:`REL_TOL` of the largest logit. Measured
    here: 4.0e-07 at 1, 2 and 4 threads, and at most 3.4e-07 over 20 batches on a model
    trained 600 steps. Planted control: the row for `bat`, a word of the same length, differs
    by 0.34 of the largest logit. Without it "no difference" could mean "cannot see one".
    """
    model = _model(tok, seed=1, d_embedding=4).eval()
    wide = _o2p(model, _encode(tok, WORDS))
    alone = _o2p(model, _encode(tok, ["cat"]))
    positions = alone.shape[2]
    assert wide.shape[2] > positions

    cat, bat = WORDS.index("cat"), WORDS.index("bat")
    assert _scaled_deviation(wide[cat : cat + 1, :, :positions], alone) < REL_TOL
    assert _scaled_deviation(wide[bat : bat + 1, :, :positions], alone) > 1000 * REL_TOL


# --------------------------------------------------------------------------------------
# Training: what the pipeline object gives, and what it leaves to the caller
# --------------------------------------------------------------------------------------


def test_training_pipeline_gives_forward_loss_and_optimizer_and_no_loop(
    tok: BridgeTokenizer, tmp_path: Path
) -> None:
    """`TrainingPipeline(model, training_config)` holds an AdamW and exposes the step's parts.

    It runs no loop: no epochs, no batching, no shuffling. Its public names are pinned as one
    set, so a new method upstream fails here and gets read before anyone assumes it away.

    Relied on by `lexlearn.stack`, which does the pipeline's three pieces itself, to the
    pipeline's pattern, for every member of a stack at once, and by `tests/test_stack.py`,
    which sets each piece against the pipeline's own on one model alone. Which words form a
    batch is `lexlearn.train`'s.

    Oracle: the signatures and the public names, as a pinned baseline; the optimizer settings
    against the values passed in.
    """
    import torch
    from bridge import TrainingConfig, TrainingPipeline

    def parameters(function: Any) -> list[str]:
        return list(inspect.signature(function).parameters)

    assert parameters(TrainingPipeline.__init__) == ["self", "model", "training_config"]
    assert parameters(TrainingPipeline.forward) == ["self", "orthography", "phonology"]
    assert parameters(TrainingPipeline.compute_loss) == [
        "self",
        "logits",
        "orthography",
        "phonology",
    ]
    assert {name for name in vars(TrainingPipeline) if not name.startswith("_")} == {
        "compute_loss",
        "compute_metrics",
        "device",
        "evaluate",
        "forward",
        "load_model",
        "phon_reps",
        "save_checkpoint",
        "single_step",
        "train_steps",
    }

    model = _model(tok)
    config = TrainingConfig(
        learning_rate=3e-4,
        weight_decay=0.01,
        training_pathway="o2p",
        model_artifacts_dir=str(tmp_path / "run"),
    )
    pipeline = TrainingPipeline(model, config)
    assert type(pipeline.optimizer) is torch.optim.AdamW
    (group,) = pipeline.optimizer.param_groups
    assert (group["lr"], group["weight_decay"]) == (3e-4, 0.01)
    assert len(group["params"]) == len(list(model.parameters()))


def test_loss_is_per_feature_binary_cross_entropy_with_class_one_on(
    tok: BridgeTokenizer, tmp_path: Path
) -> None:
    """`compute_loss` is the mean binary cross-entropy over valid positions and 35 columns.

    With `z = logits[:, 1] - logits[:, 0]`, each term is `softplus(-z)` where the target bit is
    1 and `softplus(z)` where it is 0. Padded positions add nothing.

    Relied on by `lexlearn.readout.log_odds` (index 1 of the two logits is "feature on") and
    `lexlearn.stack.member_losses` (the loss every member minimises and `lexlearn.train`
    records).

    Oracle: an independent reference written here in float64. Tolerance :data:`REL_TOL`;
    measured difference 7e-08 of the loss. Planted control: the same formula with the two
    classes swapped lands 16% away, so the test can tell which class means "on".
    """
    import torch
    from bridge import TrainingConfig, TrainingPipeline
    from torch.nn.functional import softplus

    model = _model(tok).eval()
    pipeline = TrainingPipeline(model, TrainingConfig(model_artifacts_dir=str(tmp_path)))
    batch = _encode(tok, ["cat", "elephant"])
    with torch.no_grad():
        logits = pipeline.forward(batch.orthographic, batch.phonological)
        losses = pipeline.compute_loss(logits, batch.orthographic, batch.phonological)
    assert set(logits) == {"phon"}
    assert set(losses) == {"loss", "phon_loss"}
    assert losses["loss"].ndim == 0

    z = (logits["phon"][:, 1] - logits["phon"][:, 0]).double()
    targets, valid = batch.phonological.phon_targets, ~batch.phonological.dec_pad_mask
    by_hand = torch.where(targets == 1, softplus(-z), softplus(z))[valid].mean()
    swapped = torch.where(targets == 1, softplus(z), softplus(-z))[valid].mean()
    assert float(losses["loss"]) == pytest.approx(float(by_hand), rel=REL_TOL)
    assert abs(float(swapped) - float(by_hand)) > 1000 * REL_TOL * float(by_hand)


def test_forward_and_compute_loss_leave_the_mode_alone(
    tok: BridgeTokenizer, tmp_path: Path
) -> None:
    """Neither `forward` nor `compute_loss` calls `model.train()` or `model.eval()`.

    Relied on by `lexlearn.stack`: nothing in a forward pass sets the mode, so a module that
    was scored in eval mode would go on training without dropout. The stack never scores
    through the module it trains (`Stacked.member` hands back a copy), and the loops on the
    pipeline in `tests/test_stack.py` call `model.train()` before every step.

    Oracle: the mode flag, and its effect. In eval mode two passes over one batch agree
    exactly. In train mode dropout draws differ from pass to pass, so they do not.
    """
    import torch
    from bridge import TrainingConfig, TrainingPipeline

    model = _model(tok)
    pipeline = TrainingPipeline(model, TrainingConfig(model_artifacts_dir=str(tmp_path)))
    batch = _encode(tok, ["cat", "elephant"])

    def loss() -> float:
        logits = pipeline.forward(batch.orthographic, batch.phonological)
        losses = pipeline.compute_loss(logits, batch.orthographic, batch.phonological)
        return losses["loss"].item()

    model.eval()
    first, second = loss(), loss()
    assert model.training is False
    assert first == second

    model.train()
    torch.manual_seed(5)
    first, second = loss(), loss()
    assert model.training is True
    assert first != second


def test_index_selected_batch_scores_like_the_dataset_path(
    tok: BridgeTokenizer, tmp_path: Path
) -> None:
    """`forward` plus `compute_loss` on indexed rows equals `evaluate` through a `BridgeDataset`.

    The indexed batch keeps the width of the whole 24-word encoding, 15 decoder positions. The
    dataset encodes the same eight words alone, 5 positions. Only the padding differs.

    Relied on by `lexlearn.stack.cut`, whose batches are index tensors into one encoding, the
    rows `lexlearn.bridge.take` cuts for one model, and never `BridgeDataset` slices.

    Oracle: a differential against BRIDGE's own dataset path. Tolerance :data:`REL_TOL` of the
    loss, set against the measured floor described there. Measured here: 2.3e-07, the same at
    1, 2 and 4 threads. Two controls run alongside. The same words in reverse order, which
    cannot matter, must also agree (1.5e-07). One word swapped for another, which must matter,
    has to move the loss by more than ten times the tolerance (it moves it by 8.1e-03).
    """
    import torch
    from bridge import TrainingConfig, TrainingPipeline

    model = _model(tok, seed=1, d_embedding=4)
    pipeline = TrainingPipeline(model, TrainingConfig(model_artifacts_dir=str(tmp_path)))
    full = _encode(tok, WORDS)

    def indexed(rows: Sequence[int]) -> float:
        batch = _take(full, rows)
        model.eval()
        with torch.no_grad():
            logits = pipeline.forward(batch.orthographic, batch.phonological)
            losses = pipeline.compute_loss(logits, batch.orthographic, batch.phonological)
        return float(losses["loss"])

    def through_dataset(words: Sequence[str], name: str) -> float:
        dataset = _dataset(tmp_path, tok, words, name)
        assert dataset.words == list(words)
        report = pipeline.evaluate(dataset, slice(0, len(words)), calculate_metrics=False)
        return float(report["loss"])

    words = [WORDS[row] for row in BATCH]
    reference = through_dataset(words, "batch")
    assert indexed(BATCH) == pytest.approx(reference, rel=REL_TOL)
    assert through_dataset(words[::-1], "reversed") == pytest.approx(reference, rel=REL_TOL)

    swapped = (WORDS.index("dog"), *BATCH[1:])
    assert WORDS[BATCH[0]] == "cat"
    assert abs(indexed(swapped) - reference) > 10 * REL_TOL * reference


def test_o2p_trains_three_stacks_and_never_reaches_the_rest(
    tok: BridgeTokenizer, tmp_path: Path
) -> None:
    """A print-to-sound step reaches the letter encoder, the mixing stack and the sound decoder.

    The sound encoder, the letter decoder and both cross-attention blocks get no gradient at
    all, yet they are built, saved and counted as parameters.

    Relied on by `lexlearn.bridge.model_config_for`, which builds the two unreached stacks at
    depth 1 and maps `encoder_layers`, `mixing_layers` and `decoder_layers` onto the reached.

    Oracle: gradient presence after a real backward pass, read per top-level part of the model.
    """
    from bridge import TrainingConfig, TrainingPipeline

    model = _model(tok)
    pipeline = TrainingPipeline(model, TrainingConfig(model_artifacts_dir=str(tmp_path)))
    batch = _encode(tok, ["cat", "elephant"])
    model.train()
    logits = pipeline.forward(batch.orthographic, batch.phonological)
    pipeline.compute_loss(logits, batch.orthographic, batch.phonological)["loss"].backward()

    reached = {name.split(".")[0] for name, p in model.named_parameters() if p.grad is not None}
    unreached = {name.split(".")[0] for name, p in model.named_parameters() if p.grad is None}
    assert reached == REACHED_ON_O2P
    assert unreached == UNREACHED_ON_O2P


# --------------------------------------------------------------------------------------
# Configuration: what can vary, and what is fixed upstream
# --------------------------------------------------------------------------------------


def test_config_models_have_the_documented_fields_and_reject_others(tok: BridgeTokenizer) -> None:
    """`ModelConfig` has ten fields, `TrainingConfig` five, and an unknown key is an error.

    Relied on by `lexlearn.bridge.model_config_for`, which names every field it passes.
    `TrainingConfig` is built in `tests/test_stack.py` alone, for the pipeline a member of a
    stack is set against.

    Oracle: the field names as a pinned baseline, and a planted bogus key that must be refused.
    """
    from bridge import ModelConfig, TrainingConfig, VocabSpec
    from pydantic import ValidationError

    assert set(ModelConfig.model_fields) == MODEL_CONFIG_FIELDS
    required = {name for name, field in ModelConfig.model_fields.items() if field.is_required()}
    assert required == {"vocab"}
    assert set(TrainingConfig.model_fields) == TRAINING_CONFIG_FIELDS
    assert TrainingConfig().training_pathway == "o2p"

    spec = VocabSpec.from_tokenizer(tok)
    cases: tuple[tuple[Any, dict[str, Any]], ...] = (
        (ModelConfig, {"vocab": spec}),
        (TrainingConfig, {}),
        (VocabSpec, spec.model_dump()),
    )
    for model, arguments in cases:
        model(**arguments)
        with pytest.raises(ValidationError, match="extra_forbidden"):
            model(**arguments, bogus_key=1)


def test_model_config_does_not_check_that_heads_divide_width(tok: BridgeTokenizer) -> None:
    """`ModelConfig(d_model=10, nhead=4)` validates; the failure comes later, from torch.

    `ModelConfig` declares a check that `nhead` divides `d_model`, but it runs while `nhead`
    is still unset, so it never fires. Building the `Model` then stops on a bare
    `AssertionError` from `nn.MultiheadAttention`, which names neither field.

    Relied on by `lexlearn.config.LearnerConfig`, whose own check is therefore the only one
    that tells the person at the terminal which learner is wrong.

    Oracle: the planted bad pair, run through both steps. Control: a good pair builds.
    """
    from bridge import Model, ModelConfig, VocabSpec

    spec = VocabSpec.from_tokenizer(tok)
    Model(ModelConfig(vocab=spec, d_model=12, nhead=4))

    config = ModelConfig(vocab=spec, d_model=10, nhead=4)
    with pytest.raises(AssertionError, match="divisible by num_heads"):
        Model(config)


def test_layer_shape_is_fixed_upstream(tok: BridgeTokenizer) -> None:
    """Feed-forward width is `4 * d_model`, dropout is 0.1, and position tables hold 30 slots.

    None of the three has a configuration field, so no learner can vary them.

    Relied on by `lexlearn.config.LearnerConfig`, which offers no such option, and by the
    paper's list of what is held fixed.

    Oracle: the built layers, read at two widths so a constant cannot pass for a multiple.
    """
    import torch
    from bridge import ModelConfig

    assert not {"dim_feedforward", "dropout"} & set(ModelConfig.model_fields)
    for d_model, nhead in ((64, 2), (128, 4)):
        model = _model(tok, d_model=d_model, nhead=nhead)
        encoder_layer = model.orthography_encoder.transformer_encoder.layers[0]
        decoder_layer = model.phonology_decoder.transformer_decoder.layers[0]
        assert encoder_layer.linear1.out_features == 4 * d_model
        assert decoder_layer.linear1.out_features == 4 * d_model
        assert encoder_layer.norm_first is False and decoder_layer.norm_first is False
        dropouts = [module.p for module in model.modules() if isinstance(module, torch.nn.Dropout)]
        assert dropouts and set(dropouts) == {0.1}
        assert model.orth_position_embedding.num_embeddings == 30
        assert model.phon_position_embedding.num_embeddings == 30


def test_position_tables_cap_the_width_of_an_encoding(tok: BridgeTokenizer) -> None:
    """Thirty positions forward, thirty-one raise, for the letters and for the sounds.

    The letter encoder spends 3 positions on bookkeeping and the sound decoder 1, so
    print-to-sound takes at most 27 letters and 29 phonemes. The tokenizer does not check: the
    error comes from the model, at the first forward pass.

    Relied on by `lexlearn.bridge.screen_words` (`MAX_LETTERS = 27`, `MAX_PHONEMES = 28`).

    Oracle: the boundary itself, run just inside and just outside on planted id tensors, then
    on a real 28-letter word.
    """
    import torch
    from bridge import load_phoneme_table

    model = _model(tok).eval()
    letter = tok.char_tokenizer.char_2_idx["a"]
    phoneme = load_phoneme_table().row_of("K")

    def forward(letter_width: int, sound_width: int) -> torch.Tensor:
        letters = torch.full((1, letter_width), letter)
        sounds = torch.full((1, sound_width), phoneme)
        with torch.no_grad():
            return model(
                task="o2p",
                orth_enc_input=letters,
                orth_enc_pad_mask=torch.zeros_like(letters, dtype=torch.bool),
                phon_dec_input=sounds,
                phon_dec_pad_mask=torch.zeros_like(sounds, dtype=torch.bool),
            )["phon"]

    assert tuple(forward(30, 30).shape) == (1, 2, 30, 35)
    with pytest.raises(ValueError, match="position table"):
        forward(31, 30)
    with pytest.raises(ValueError, match="position table"):
        forward(30, 31)

    long_word = "antidisestablishmentarianism"
    encoding = _encode(tok, [long_word])
    assert encoding.orthographic.enc_input_ids.shape[1] == len(long_word) + 3 == 31
    with pytest.raises(ValueError, match="position table"):
        _o2p(model, encoding)


# --------------------------------------------------------------------------------------
# Seeds and device
# --------------------------------------------------------------------------------------


def test_seed_zero_is_honoured(tok: BridgeTokenizer) -> None:
    """`ModelConfig(seed=0)` seeds the weights like any other seed.

    Relied on by `lexlearn.bridge.build_model`: the starting weights of a run are a function of
    `init_seed` alone, whatever the process did before.

    Oracle: two seed-0 models built under different process seeds must be bitwise equal in
    every parameter. Two controls: seed 1 must differ, and a model with no seed must follow the
    process seed.
    """
    import torch

    def weights(seed: int | None, process_seed: int) -> list[torch.Tensor]:
        torch.manual_seed(process_seed)
        return [parameter.detach().clone() for parameter in _model(tok, seed=seed).parameters()]

    def same(left: list[torch.Tensor], right: list[torch.Tensor]) -> bool:
        return all(torch.equal(a, b) for a, b in zip(left, right, strict=True))

    assert same(weights(0, 111), weights(0, 999))
    assert not same(weights(0, 111), weights(1, 111))
    assert not same(weights(None, 111), weights(None, 999))


def test_model_construction_reseeds_the_whole_process(tok: BridgeTokenizer) -> None:
    """Building a `Model` with a seed reseeds `random`, numpy and torch for the process.

    Relied on by `lexlearn.stack.Stacked`, which seeds torch for dropout only after the last
    member of its stack is built, and by `lexlearn.bridge.load_weights`, which builds one
    from a saved config.

    Oracle: after construction the next `random` and numpy draws equal those of a fresh seed,
    and `torch.initial_seed()` is the model seed. Control: `seed=None` leaves all three alone.
    """
    import torch

    def draws() -> tuple[float, float]:
        return random.random(), float(np.random.rand())

    for seed in (7, 0):
        random.seed(4242)
        np.random.seed(4242)
        torch.manual_seed(4242)
        _model(tok, seed=seed)
        after = draws()
        assert torch.initial_seed() == seed
        random.seed(seed)
        np.random.seed(seed)
        assert after == draws()

    random.seed(4242)
    np.random.seed(4242)
    torch.manual_seed(4242)
    _model(tok, seed=None)
    after = draws()
    assert torch.initial_seed() == 4242
    random.seed(4242)
    np.random.seed(4242)
    assert after == draws()


def test_device_is_read_when_an_object_is_built(tok: BridgeTokenizer) -> None:
    """A tokenizer keeps the device the singleton held at its construction.

    `set_device` returns the device it settled on, and reaches only objects built afterwards.
    `load_phoneme_table` defaults to the literal `"cpu"`, not to the singleton.

    Relied on by `lexlearn.bridge.configure_bridge_device` (must run first), `make_tokenizer`
    and `phoneme_inventory` (must pass the device).

    Oracle: `cpu` and `cpu:0` are the same hardware and compare unequal, so the snapshot shows
    without a GPU. A tokenizer built before the switch must keep `cpu`; one built after must
    carry `cpu:0`.
    """
    import torch
    from bridge import BridgeTokenizer, load_phoneme_table
    from bridge.utils import device_manager

    assert tok.device == torch.device("cpu")
    try:
        settled = device_manager.set_device("cpu:0")
        late = BridgeTokenizer()
    finally:
        device_manager.set_device("cpu")

    assert settled == torch.device("cpu:0")
    assert late.device == torch.device("cpu:0")
    assert late.char_tokenizer.device == late.phoneme_tokenizer.device == torch.device("cpu:0")
    assert tok.device == tok.char_tokenizer.device == torch.device("cpu")
    assert late.device != tok.device
    assert inspect.signature(load_phoneme_table).parameters["device"].default == "cpu"


def test_asking_for_cuda_without_one_falls_back_to_cpu_quietly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`set_device("cuda")` on a machine without CUDA returns `cpu` and raises nothing.

    BRIDGE logs a warning and carries on, so a run asked onto the GPU would train on the CPU
    with nothing but a log line to say so.

    Relied on by `lexlearn.bridge.configure_bridge_device`, which compares the returned device
    with the one asked for and raises when an accelerator named outright is missing.

    Oracle: a planted machine without CUDA (`torch.cuda.is_available` patched to False). The
    request must come back as `cpu`. Control: a device string torch cannot parse does raise.
    """
    import torch
    from bridge.utils import device_manager

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    try:
        assert device_manager.set_device("cuda") == torch.device("cpu")
        assert device_manager.set_device("cuda:0") == torch.device("cpu")
        with pytest.raises(RuntimeError):
            device_manager.set_device("not-a-device")
    finally:
        device_manager.set_device("cpu")


# --------------------------------------------------------------------------------------
# Words: what BRIDGE substitutes without an error
# --------------------------------------------------------------------------------------


def test_lexicon_shape_size_and_the_words_a_screen_must_drop(tok: BridgeTokenizer) -> None:
    """The lexicon is `{word: {"en": [variant, ...]}}`, lower-case keys, 123,472 English entries.

    7,916 of them are not plain lower-case ASCII words, the empty string among them. Of the
    115,556 that are, two carry a phoneme the table lacks and two are too long to forward.

    Relied on by `lexlearn.bridge.lexicon_words` and `screen_words`, and by
    `lexlearn.words.build_words`: the pool is part of the neighbourhood measure, so a lexicon
    that grows or shrinks moves every value.

    Oracle: a pinned baseline of counts, and the four words by name.
    """
    from bridge import load_phoneme_table

    table = load_phoneme_table()
    lexicon = tok.phoneme_tokenizer.pronunciation_dict
    assert lexicon["cat"]["en"] == [["K", "AE1", "T"]]
    assert "" in lexicon, "junk keys are present; callers screen"

    english = [word for word, entry in lexicon.items() if "en" in entry]
    assert len(english) == 123_472
    assert all(word == word.lower() for word in english)
    plain = sorted(word for word in english if word.isascii() and word.isalpha())
    assert len(plain) == 115_556

    unknown = SPECIAL_ROWS["[UNK]"]
    first = {word: lexicon[word]["en"][0] for word in plain}
    assert [w for w in plain if any(table.row_of(p) == unknown for p in first[w])] == [
        "cattail",
        "cattails",
    ]
    assert [w for w in plain if len(w) > 27 or len(first[w]) > 28] == [
        "antidisestablishmentarianism",
        "supercalifragilisticexpealidoshus",
    ]


def test_only_the_first_pronunciation_is_encoded(tok: BridgeTokenizer) -> None:
    """`read` lists two pronunciations and encodes as the first, `R EH1 D`.

    Relied on by `lexlearn.bridge.pronunciation` and `lexlearn.words.build_words`: a word's
    sounds, for training, scoring and the neighbourhood measure alike, are variant 0.

    Oracle: the lexicon entry, read directly. The encoding must equal the rows of the first
    variant and differ from the rows of the second.
    """
    from bridge import load_phoneme_table

    table = load_phoneme_table()
    variants = tok.phoneme_tokenizer.pronunciation_dict["read"]["en"]
    assert variants == [["R", "EH1", "D"], ["R", "IY1", "D"]]

    encoded = _encode(tok, ["read"]).phonological.dec_input_ids[0, 1:].tolist()
    assert encoded == [table.row_index[phoneme] for phoneme in variants[0]]
    assert encoded != [table.row_index[phoneme] for phoneme in variants[1]]


def test_missing_phoneme_falls_back_to_the_unk_row(tok: BridgeTokenizer) -> None:
    """`row_of` returns row 88 for a phoneme the table lacks, with no error and no warning.

    `cattail` is listed with a bare `EY`, and the table has only `EY0`, `EY1`, `EY2`. The word
    encodes anyway, with `[UNK]` standing where a vowel should be.

    Relied on by `lexlearn.bridge.screen_words` (reason `unknown_phoneme`).

    Oracle: the table. Control: `EY1` is a real row and `cat` encodes with no row 88.
    """
    from bridge import load_phoneme_table

    table = load_phoneme_table()
    unknown = SPECIAL_ROWS["[UNK]"]
    assert table.row_of("EY") == unknown
    assert table.row_of("EY1") < 86

    assert unknown in _encode(tok, ["cattail"]).phonological.enc_input_ids[0].tolist()
    assert unknown not in _encode(tok, ["cat"]).phonological.enc_input_ids[0].tolist()


def test_language_code_must_be_passed_and_upper_case(tok: BridgeTokenizer) -> None:
    """The language token is 7 for `"EN"`, 3 (`[UNK]`) for `"en"`, and 6 (`--`) with no map.

    All three encode without an error, and they differ in that one token only. The letter side
    looks a word up in the map by its lower-cased spelling, so a key with a capital misses.

    Relied on by `lexlearn.bridge.encode_words`, which always passes `{word: "EN"}`, and by
    `screen_words`, which keeps lower-case words only.

    Oracle: the letter vocabulary, where the three ids are read off by name.
    """
    letters = tok.char_tokenizer.char_2_idx
    upper = tok.encode(["cat"], language_map={"cat": "EN"})
    lower = tok.encode(["cat"], language_map={"cat": "en"})
    bare = tok.encode(["cat"])

    assert int(upper.orthographic.enc_input_ids[0, 0]) == letters["EN"] == 7
    assert int(lower.orthographic.enc_input_ids[0, 0]) == letters["[UNK]"] == 3
    assert int(bare.orthographic.enc_input_ids[0, 0]) == letters["--"] == 6
    for other in (lower, bare):
        assert upper.orthographic.enc_input_ids[0, 1:].equal(
            other.orthographic.enc_input_ids[0, 1:]
        )
        assert upper.phonological.dec_input_ids.equal(other.phonological.dec_input_ids)

    capital = tok.encode(["Cat"], language_map={"Cat": "EN"})
    assert int(capital.orthographic.enc_input_ids[0, 0]) == letters["--"]

    with pytest.raises(ValueError, match="Invalid languages"):
        tok.encode(["cat"], language_map={"cat": "FR"})


def test_one_word_without_an_entry_makes_encode_return_none(tok: BridgeTokenizer) -> None:
    """`encode` returns `None` for the whole call when any word has no lexicon entry.

    Relied on by `lexlearn.bridge.encode_words`, which turns the `None` into an error naming
    the words, and by `screen_words` (reason `no_pronunciation`).

    Oracle: a planted non-word. Control: the same call without it returns an encoding.
    """
    planted = "qwertyuiopzz"
    assert planted not in tok.phoneme_tokenizer.pronunciation_dict

    def encode(words: list[str]) -> BridgeEncoding | None:
        return tok.encode(words, language_map={word: "EN" for word in words})

    assert encode([planted]) is None
    assert encode(["cat", planted, "dog"]) is None
    assert encode(["cat", "dog"]) is not None


# --------------------------------------------------------------------------------------
# Weights on disk
# --------------------------------------------------------------------------------------


def test_saved_weights_need_weights_only_false_and_round_trip(
    tok: BridgeTokenizer, tmp_path: Path
) -> None:
    """A bundle of `model_config` and `model_state_dict` loads only with `weights_only=False`.

    The config is a pydantic object, which the safe loader refuses. Loaded the other way, the
    rebuilt model gives bitwise-equal logits, and the config carries the table's fingerprint.

    Relied on by `lexlearn.bridge.save_weights` and `load_weights`.

    Oracle: a round trip. The weights are nudged off their seeded start before saving, and the
    rebuilt model is checked to differ before `load_state_dict`, so the equality afterwards is
    the load's doing and not the seed's.
    """
    import torch
    from bridge import Model

    model = _model(tok, seed=3, d_embedding=4).eval()
    torch.manual_seed(17)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))

    path = tmp_path / "weights.pt"
    torch.save({"model_config": model.model_config, "model_state_dict": model.state_dict()}, path)
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)

    bundle = torch.load(path, map_location="cpu", weights_only=False)
    fingerprint = bundle["model_config"].vocab.phon_table_fingerprint
    assert fingerprint == model.phon_table_fingerprint == VOCAB_SPEC["phon_table_fingerprint"]
    assert "phon_feature_matrix" not in bundle["model_state_dict"]

    encoding = _encode(tok, ["cat", "elephant"])
    saved = _o2p(model, encoding)
    rebuilt = Model(bundle["model_config"]).eval()
    assert not torch.equal(_o2p(rebuilt, encoding), saved)
    rebuilt.load_state_dict(bundle["model_state_dict"])
    assert torch.equal(_o2p(rebuilt, encoding), saved)
