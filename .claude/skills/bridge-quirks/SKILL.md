---
name: bridge-quirks
description: >-
  BRIDGE traps that give a number instead of an error: the two phoneme id spaces, the device
  read at construction, the process-wide reseed, the training loop BRIDGE does not have, and the
  quiet substitutions in language codes, pronunciations and unknown phonemes. Load before
  touching bridge, readout, stack, train or words.
paths:
  - "src/lexlearn/bridge.py"
  - "src/lexlearn/readout.py"
  - "src/lexlearn/stack.py"
  - "src/lexlearn/train.py"
  - "src/lexlearn/words.py"
---

# BRIDGE quirks

The short warning. `docs/bridge.md` holds the full facts and how each was measured.
`tests/test_bridge_contract.py` (marked `bridge`) pins them against the installed package.

Everything here was measured at BRIDGE commit `32b66a459500c2decc55bd308502f848021f3526`
(`just bridge-sha`). The pin moves, so after a bump run
`uv run --no-sync pytest tests/test_bridge_contract.py`. **If a pin fails, find out why before touching the
test.** Its docstring names the `lexlearn` module whose assumption just moved.

## Two phoneme id spaces

| | Row space | Feature space |
|---|---|---|
| Size | 91 rows | 36 columns |
| `[BOS]` `[EOS]` `[UNK]` `[SPC]` `[PAD]` | 86, 87, 88, 89, 90 | 31, 32, 33, 34, 35 |
| Used for | decoder **inputs** (`dec_input_ids`) | model **outputs** and **targets** |
| Reached by | `table.row_of`, `table.row_index` | `table.feature_of`, `VocabSpec.phon_*_id` |

Both lookups return a plain `int`. **Row 35 is the vowel `UH1`; column 35 is padding.** A pad id
used in the wrong space gives a wrong number, never an exception. Work out which phoneme a
target is from the target's **bits**, never from decoder-input row ids.

## Traps, and what each forces

| Trap | What it forces |
|---|---|
| Every BRIDGE object reads the device once, in its constructor | `configure_bridge_device()` first, then one tokenizer, passed down |
| `set_device("cuda")` without CUDA returns `cpu` and only logs | compare the returned device with the one asked for, and raise |
| `load_phoneme_table()` defaults to the literal `"cpu"` | pass the device |
| `Model.__init__` reseeds `random`, numpy and torch process-wide; seed 0 counts | seed your own streams **after** `build_model`; `load_weights` reseeds too |
| `TrainingPipeline` gives `optimizer`, `forward`, `compute_loss` and no loop | epochs, batches, order, checkpoints and stopping are ours |
| `forward` and `compute_loss` do not set the mode; scoring leaves eval mode | score through a copy (`Stacked.member`), so the model that trains never leaves train mode |
| Its own step methods take a `BridgeDataset` and contiguous slices | batches are cut from one encoding by one `(M, B)` index (`stack.cut`) |
| `o2p` never reaches the sound encoder, the letter decoder or the cross-attention blocks | build both stacks at depth 1; their gradients are `None`, so never assert every gradient exists |
| Config models refuse unknown keys, but `ModelConfig` does not check `nhead` divides `d_model` | name each field you pass; keep the check in `LearnerConfig` |

## Words: quiet substitutions

| BRIDGE does this without raising | What it forces |
|---|---|
| Language token is 7 for `"EN"`, 3 (`[UNK]`) for `"en"`, 6 (`--`) with no map | always `encode(words, language_map={w: "EN" for w in words})` |
| The map is read by the lower-cased word | lower-case words only |
| Only the first listed pronunciation is ever encoded (`read` is `R EH1 D`) | a word's sounds are variant 0, in training, scoring and neighbourhoods alike |
| An unknown phoneme becomes row 88 (`cattail`, `cattails`) | screen out any word that hits row 88 |
| `encode` returns `None` for the whole call if one word has no entry | screen first, then name the missing word in the error |
| The lexicon keeps junk keys: `""`, punctuation names | screen to plain lower-case ASCII words |

**Length.** The model has 30 positions. Letters use `C + 3`, sounds `P + 1`. The caps are 27
letters and 28 phonemes. The tokenizer encodes any length and the `ValueError` comes at the
forward pass. A batch drawn with `take` keeps the width of the whole encoded set, so one long
word breaks every batch from that set.

## Scoring

- `model(task="o2p", ...)["phon"]` is `(B, 2, T, 35)`. Index 1 on axis 1 is "feature on". Work
  from `logits[:, 1] - logits[:, 0]`, never from stored probabilities.
- A word of `P` phonemes has `P + 1` valid positions, `~dec_pad_mask`. The last one's target has
  exactly column 32 (`[EOS]`) on. Targets hold 35 in every column of a padded position: never
  compare one.
- One teacher-forced pass on the word's own sounds. **Never `Model.generate`**: it feeds back a
  thresholded vector that need not be a phoneme. Never one word against another word's sounds.
- The silence row `_` has no feature on, so its `log_odds` score is 0 whatever the output.
- In eval mode, padding and batch mates move valid logits by under 1e-06 of their size. (In
  train mode dropout makes two passes of one batch differ far more.) That is rounding, but
  it can flip a near tie, so compare scores with a strict inequality and count a tie as wrong.

## Weights on disk

`torch.load(path, map_location=device, weights_only=False)`. The bundle holds a pydantic config,
so the safe loader raises, and so such a file can run code: load only our own. Save no optimizer
state. BRIDGE only warns when `phon_table_fingerprint` differs from the current table;
`load_weights` must raise.
