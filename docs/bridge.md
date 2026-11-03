# BRIDGE: the learner, and what the pipeline relies on

[BRIDGE](https://github.com/emelex-ai/BRIDGE) is a transformer model of word naming. Every
learner in this study is one BRIDGE model. Part 1 is the factual base for the paper's section
"The learner" (outline Stage 0). Part 2 lists the library behaviours `src/lexlearn/` depends on.

**Measured at** commit `32b66a459500c2decc55bd308502f848021f3526` (`just bridge-sha`), package
`0.1.0`, torch 2.13.0, CPU, float32, on 2026-10-09. Every fact was run against the installed
package unless its line says "by source" (read, not run) or "not run here".
`tests/test_bridge_contract.py` (marked `bridge`) pins the Part 2 behaviours the code depends on.

## Part 1. The learner

### What it is

A learner is one `bridge.Model`: a transformer in the triangle-model tradition that learns the
regularities between spelling and sound from examples. No rule is programmed. This study trains
and scores one pathway, `o2p`: print in, sound out. A word takes four steps.

1. **Letter encoder.** The letters are embedded and read by a transformer encoder.
2. **Mixing stack.** A second encoder reads the letters beside a learned **global embedding**
   and keeps only the global rows: `d_embedding` vectors of width `d_model`.
3. **Sound decoder.** A transformer decoder produces the pronunciation one phoneme at a time. It
   sees the printed word only through those `d_embedding` vectors, whatever the word's length.
4. **Output head.** A linear layer turns each decoder position into 35 yes-or-no answers.

BRIDGE has four more pathways (`p2o`, `op2op`, `p2p`, `o2o`). For them it builds a sound
encoder, a letter decoder and two cross-attention blocks joining the two encoders. **`o2p` never
reaches any of these**: after a print-to-sound step their gradients are `None`. Of the 1.79 to
2.71 million parameters at the four depth shapes in `configs/base.yaml`, 626,285 are built, saved and
never trained. "Encoders joined by cross-attention in both directions" describes `op2op`.

### Input: letter tokens

One token per character. The vocabulary has 109 entries: 6 bookkeeping tokens, 3 language tokens
(`--`, `EN`, `ES`) and the 100 printable ASCII characters. Upper and lower case are different
tokens. A word of `C` letters enters as `C + 3` tokens: language, `[BOS]` (start), the letters,
`[EOS]` (end). `cat` is `[7, 0, 21, 19, 38, 1]`. Position is a learned table of 30 slots.

### Output: feature columns, not phoneme labels

A phoneme is a row of BRIDGE's feature table, `bridge/core/phonreps.csv`: 86 phonemes by 31
binary articulatory features. The csv is a flat list. The group names below are ours. The coding
is BRIDGE's own and not always textbook: `AE` has `front` and `back` both on, `EH` has
`open-mid` and `open`.

| Group | Columns | Features |
|---|---|---|
| Place (6) | 0 to 5 | labial, dental, alveolar, palatal, velar, glottal |
| Manner (8) | 6 to 13 | stop, fricative, affricate, nasal, liquid, glide, rhotic, tap |
| Voicing (1) | 14 | voice |
| Vowel backness (3) | 15 to 17 | front, center, back |
| Vowel height (6) | 18 to 23 | close, close-mid, mid, open-mid, near-open, open |
| Quality (3) | 24 to 26 | tense, retroflex, round |
| Offglide (2) | 27, 28 | post_y (on for AY, EY, OY), post_w (on for AW, OW) |
| Stress (2) | 29, 30 | primary, secondary |

The 86 phonemes are 19 vowels at three stress levels (57 rows), 28 consonants and silence (`_`).
**Stress is a feature**: `AE1` is `AE0` plus `primary`, so reading a word right includes its
stress. A phoneme has 0 to 7 features on, and the 86 patterns are all distinct. Silence is the
one row with nothing on. No English word's first pronunciation uses it.

Four more columns do bookkeeping: 31 `[BOS]`, 32 `[EOS]` (the end mark), 33 `[UNK]` (unknown),
34 `[SPC]` (space). A 36th, 35 `[PAD]` (padding), is in the table but the decoder does not emit
it. So each decoder position gives **35 separate yes-or-no answers**, two logits apiece. It is
not a choice among 86 phonemes, and nothing forces the 35 answers to describe a real one. That
is why the pipeline reads each position as its nearest phoneme. The candidates are the 86
phoneme rows and the `[EOS]` row, each cut to 35 columns (`lexlearn.bridge.phoneme_inventory`).
The rule for "nearest" belongs to `lexlearn.readout`, not to BRIDGE.

### What a learner configuration can vary

| Outline option | `LearnerConfig` field | Where it lands in BRIDGE |
|---|---|---|
| Capacity | `d_model`, `nhead` | `ModelConfig`, same names: layer width, attention heads |
| Capacity | `d_embedding` | `ModelConfig`, same name: vectors the word is squeezed into |
| Capacity | `encoder_layers`, `mixing_layers`, `decoder_layers` | `num_orth_enc_layers`, `num_mixing_enc_layers`, `num_phon_dec_layers` |
| Exposure | `background_words` | nowhere: word choice, order and how often a word is shown are ours |

`ModelConfig` has ten fields: those six, `num_phon_enc_layers` and `num_orth_dec_layers` (the
two stacks `o2p` never reaches, built at depth 1), `seed` and `vocab`. The seed is not an
option. It is the replicate.

**The learning schedule is not a learner option.** It is one section of the config,
`schedule`, the same for every learner (`lexlearn.config.ScheduleConfig`).

| `schedule` key | Where it lands in BRIDGE |
|---|---|
| `weight_decay` | nowhere in BRIDGE's own objects: `lexlearn.stack` hands it to an AdamW it builds the way `TrainingPipeline` builds its own (2.4) |
| `peak_rate`, `floor_rate`, `warmup_updates`, `decline_examples` | nowhere: every update's rate is worked out by `lexlearn.train.rate` and written into that optimizer by `lexlearn.stack` (2.4) |
| `batch_size` | nowhere: batches are ours |
| `plan_examples` | nowhere: a run's length is lexlearn's (`lexlearn.acquisition.has_ended`) |

**Fixed upstream, with no field to change them:** feed-forward width `4 * d_model`, dropout 0.1
in every layer, ReLU, normalisation after each sublayer, learned position tables of 30 slots for
letters and for sounds, and AdamW with betas (0.9, 0.999).

## Part 2. What `src/lexlearn/` relies on

### 2.1 Two phoneme id spaces

A phoneme has a **row id** (*which phoneme*) and **feature columns** (*what it is like*): a name
tag and a description. The decoder takes name tags in and gives descriptions out.

| | Row space | Feature space |
|---|---|---|
| Size | 91: 86 phonemes, then 5 bookkeeping rows | 36: 31 features, then 5 bookkeeping columns |
| `[BOS]` `[EOS]` `[UNK]` `[SPC]` `[PAD]` | 86, 87, 88, 89, 90 | 31, 32, 33, 34, 35 |
| Used for | decoder **inputs** | model **outputs** and **targets** |
| Reached by | `table.row_of(name)`, `table.row_index` | `table.feature_of(token)`, `VocabSpec.phon_*_id` |

`table` is `bridge.load_phoneme_table(device)`, and `table.multihot` is the `(91, 36)` matrix
linking the two. Both lookups return a plain `int`, so a mix-up gives a number, not an error.
**Row 35 is the vowel `UH1`. Column 35 is padding.** `cat` (`K AE1 T`) has decoder input rows
`[86, 66, 20, 77]`. Its targets, as columns on, are `[4, 6]`, `[14, 15, 17, 22, 29]`, `[2, 6]`,
`[32]`: `K`, `AE1`, `T`, then the end mark.

### 2.2 Encodings and batches

`tokenizer.encode(words, language_map={w: "EN" for w in words})` returns a `BridgeEncoding` with
two frozen `EncodingComponent`s, `.orthographic` and `.phonological`. Each holds
`enc_input_ids`, `enc_pad_mask`, `dec_input_ids`, `dec_pad_mask` and `targets`: int64 ids and
bool masks where `True` means padded, all padded to the longest word in the call.

| Tensor | Shape | Holds |
|---|---|---|
| `orthographic.enc_input_ids` | `(B, C_max + 3)` | language, `[BOS]`, letters, `[EOS]`; pad id 2 |
| `phonological.dec_input_ids` | `(B, P_max + 1)` | **rows**: `[BOS]`, then the phonemes; pad row 90 |
| `phonological.targets` | `(B, P_max + 1, 35)` | **columns**: 0 or 1; 35 all across a padded position |

`orthographic.targets` is `None`. A batch is rows of these tensors: index each with the same
index and build a new `BridgeEncoding` (`lexlearn.bridge.take`). It keeps the width of the whole
encoded set, so it carries more padding than the same words encoded alone.

**In eval mode the extra padding changes nothing beyond float32 rounding.** Over 50 cases, at
random and at trained weights, the loss moved by at most 4.3e-07 of its size and valid-position
logits by 4.5e-07 of the largest. A new batch order, which cannot matter, moved the loss
1.6e-07. One swapped word: 6.2e-04 or more. Scoring runs in eval mode, so padding can reach a
verdict only through that rounding.

**In train mode the padded width changes which dropout mask is drawn.** Eight words under one
torch seed, encoded alone (7 and 4 wide) and taken from a set holding `responsibility` (17 and
15 wide), at three random models:

| Compared, train mode | Loss gap, as a share of the loss |
|---|---|
| narrow against wide, same torch seed | 0.39%, 0.34%, 1.4% |
| the same encoding twice, same torch seed | exactly 0 |
| the same encoding, another dropout seed | 0.62%, 0.37%, 0.95% |

The same three models in eval mode: 0, 0 and 8.3e-08. So in training the extra padding acts as a
new dropout seed. It does not bias the loss: over 300 dropout seeds the mean of wide minus
narrow stayed within 1.2 standard errors of zero at each of four models. The longest training
word is therefore part of what selects a run's noise. No stored number changes, because the
training word list is in the run's fingerprint (`lexlearn.train.run_fingerprint`).

### 2.3 Forward pass, targets and the end mark

```python
logits = model(task="o2p",
               orth_enc_input=o.enc_input_ids, orth_enc_pad_mask=o.enc_pad_mask,
               phon_dec_input=p.dec_input_ids, phon_dec_pad_mask=p.dec_pad_mask)["phon"]
```

`logits` is `(B, 2, T, 35)` float32 with `T = P_max + 1`. Index 1 on the second axis is "feature
on", so `logits[:, 1] - logits[:, 0]` is the log odds that each feature is on.

This is **teacher forcing** on the word's own sounds: position `t` is given the true phonemes
before it and is scored against phoneme `t + 1`. A word of `P` phonemes has `P + 1` valid
positions, `~dec_pad_mask`. The last is scored against the end mark: its target has exactly
column 32 on, and no earlier target has it. Right at every valid position therefore means every
phoneme right and the right length. Padded positions add nothing to the loss, which is
`cross_entropy(logits, targets, ignore_index=35)`: the mean binary cross-entropy over valid
positions and 35 columns, checked against a float64 reference to 7e-08 of its size.

Scoring never calls `Model.generate`, which feeds each thresholded output back in as the next
input. That vector need not be a phoneme: 32 of 32 were not at random weights, and 1 of 80 was
not after 600 training steps on 48 words.

### 2.4 Training: three pieces and no loop

`TrainingPipeline(model, training_config)` gives three things:

- `.optimizer`: AdamW over every parameter, `learning_rate` and `weight_decay` from the config.
  One parameter group.
- `.forward(orthography, phonology)`: the forward pass above. Returns `{"phon": logits}`.
- `.compute_loss(logits, orthography, phonology)`: `{"loss", "phon_loss"}`. `loss` is the scalar.

Epochs, batches, order, checkpoints and stopping are the caller's. Neither `forward` nor
`compute_loss` sets train or eval mode, so a loop on the pipeline must call `model.train()`
before each step. The pipeline's own `single_step`, `train_steps` and `evaluate` take a
`BridgeDataset` and contiguous slices, which cannot express an index tensor. `compute_metrics`
is not used: correctness here is `lexlearn.readout`.

**`lexlearn` trains through none of the three, and to their pattern.** The pipeline holds one
model, and every run here trains as a member of a stack: the replicates of one learner as one
stacked model (`lexlearn.stack`, with the loop in `lexlearn.train`). So the stack does each
piece itself. Its forward pass is `Model.forward` on the `o2p` task, run for every member at
once through `torch.func`. Its loss is the cross entropy above, taken member by member over
each member's own cells. Its optimizer is one AdamW over the stacked weights, built as the
pipeline builds its own: a learning rate, the config's weight decay, torch's defaults for the
rest. Scoring goes through a copy of a member in eval mode, so the module that trains never
leaves train mode. `tests/test_stack.py` sets each piece against the pipeline's own on one
model alone, which is what the facts above are pinned for.

**The learning rate is the caller's too.** By source, BRIDGE builds the optimizer at one rate
and never changes it: none of its 29 modules names a scheduler, a warm-up or `param_groups`.
An optimizer keeps its rate until another is written into it, so the stack writes the rate of
each update into the group's `lr` before the step, and `lexlearn.train.rate` works it out. A
loop that leaves this out trains every update at the rate of the first.

`TrainingConfig` has five fields: `learning_rate`, `weight_decay`, `training_pathway` (default
`"o2p"`), `model_artifacts_dir`, `checkpoint_path`. `ModelConfig`, `TrainingConfig` and
`VocabSpec` refuse an unknown key. `ModelConfig` does **not** check that `nhead` divides
`d_model`: its validator never fires, the bad pair validates, and `Model(...)` then stops on a
bare `AssertionError` from torch. `lexlearn.config.LearnerConfig` holds the only readable check.

### 2.5 Seeds

`Model.__init__` reseeds `random`, numpy and torch for the whole process from `ModelConfig.seed`
unless it is `None`. Seed 0 counts. So the starting weights depend on the seed alone. And any
stream seeded before the model is built is overwritten: `lexlearn.stack` builds every member of
a stack first and only then seeds torch for dropout, from the stack's own seed, and nothing
is built after it until training is over. Rebuilding a model from saved weights reseeds too.

### 2.6 Device

`bridge.utils.device_manager` is one process-wide object. `set_device(spec)` repoints it and
returns the device it settled on. Run on CPU only (`cpu` against `cpu:0`); no GPU was used here.

- **Each BRIDGE object reads it once, in its own constructor.** A tokenizer built before a
  `set_device` call keeps its old device. So `lexlearn.bridge.configure_bridge_device()` runs
  before anything is built.
- A request for CUDA with none available returns `cpu` and only logs a warning.
- `load_phoneme_table()` defaults to the literal `"cpu"`, not to the singleton. Pass the device.
- The singleton starts from the environment variable `BRIDGE_DEVICE` when `bridge` is imported.
  A value torch cannot parse, the empty string included, makes the import raise. Leave it unset.

### 2.7 Words: what BRIDGE lets through

The lexicon is `tokenizer.phoneme_tokenizer.pronunciation_dict`: `{word: {"en": [variant, ...]}}`
with lower-case keys and ARPAbet symbols carrying stress digits. It has 123,472 English keys.

| What BRIDGE does | Measured | What it forces |
|---|---|---|
| Keeps junk keys | 7,916 keys are not plain lower-case ASCII words; `""` is one | screen first; 115,556 remain |
| Encodes the first variant only | 9,242 entries list several; `read` is always `R EH1 D` | a word's sounds are variant 0 |
| Maps an unknown phoneme to row 88 | `cattail`, `cattails` list a bare `EY`; no other plain word | drop a word that hits row 88 |
| Returns `None` for the whole call | when any one word has no entry | screen first, name the word |
| Accepts any language code case | token 7 for `"EN"`, 3 (`[UNK]`) for `"en"`, 6 (`--`) with no map or a capitalised key; the loss moves 0.3% to 2% at random weights | always pass `{word: "EN"}`, lower-case words |
| Encodes any length | the model raises `ValueError` past 30 positions, at the forward pass | cap before encoding |

**Length caps.** Letters need `C + 3` of 30 positions: at most 27. The sound decoder needs
`P + 1`, so `o2p` could take 29 phonemes; `lexlearn.bridge.MAX_PHONEMES` is 28, the sound
encoder's limit, and costs no word. Two plain words are over a cap: `antidisestablishmentarianism`
and `supercalifragilisticexpealidoshus`. One long word breaks every batch drawn from its set.

### 2.8 Weights on disk

`lexlearn.bridge.save_weights` writes `{"model_config": ..., "model_state_dict": ...}`.

- **`weights_only=False` is required to load it.** The config is a pydantic object and the safe
  loader raises `UnpicklingError`. Such a file can run code when loaded: load only our own.
- **Pass `map_location`.** By torch's documentation a tensor otherwise returns to the device it
  was saved from, which fails on a machine without that device. Not run here.
- A model rebuilt from the file gives bitwise-equal logits.
- `model_config.vocab.phon_table_fingerprint` (`4c4a9c388f46bc35`) is a digest of the feature
  table. By source, BRIDGE's own loader only warns when it differs. `load_weights` raises.
- AdamW state is not saved. With it the file is 2.3 times as large at the `e2d2` shape.
