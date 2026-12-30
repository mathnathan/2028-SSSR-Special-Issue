# Data and code for a study of the learner-by-word interaction in artificial readers

Some words are hard for nearly every child, and others are hard only for some. The second kind is difficult to study, because a child learns to read a word only once, and one learning history cannot show which part of it was chance. The study therefore used artificial learners. Eight versions of [BRIDGE](https://anonymous.4open.science/r/BRIDGE-SSR-2028/versions/32b66a4/README.md), a neural network model of word reading, each learned the same 6,309 words in 48 separate training runs, so that what belongs to a learner could be told apart from what differs from one run to the next.

This repository holds the complete record of those 384 training runs and the code that turns them into every table, figure, and number in the article and its supplements. It also holds the code that trained the learners. The model itself is a separate library with its own repository, linked above, and only the training needs it. A reader can enter at three depths:

1. **Look.** The folder `results/` already contains everything the code produces.
2. **Repeat the analysis.** One command computes `results/` again from the testing records. It needs an ordinary computer and between half an hour and an hour.
3. **Repeat the training.** The learners can be trained again from their original random starting values, on a graphics card or on an ordinary processor. All of them together took about 72 hours on one graphics card, so there is also a small demonstration that trains on any computer in minutes.

## Installation

The code runs under Python 3.12. From the folder that holds this file:

```
python3.12 -m venv .venv
source .venv/bin/activate            # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

This is all that the analysis needs. Training the learners also needs BRIDGE and PyTorch, which a second command installs:

```
pip install -r requirements-training.txt
```

It fetches the version of BRIDGE that the study used (`32b66a4`) from the anonymous copy linked above. If the command cannot reach that copy, download it from its page in a browser and install it with `pip install <the downloaded folder>/versions/32b66a4`, after `pip install torch==2.13.0`. On Linux the command installs the version of PyTorch that can use an NVIDIA graphics card, a large download.

## Repeating the analysis

```
python -m study all
```

This runs the following steps in order. Each can also be run by its own name, for example `python -m study interaction`, once those above it have been run.

| Step | What it does | Where it is reported | Time |
|---|---|---|---|
| `acquisition` | Finds the acquisition point of every word in every training run | Method; S3 | 1 min |
| `interaction` | Divides the variance and finds the reliability of the learner-by-word interaction, using random halves of the runs | RQ1; S2.3, S6.1 | 5 s |
| `dimensions` | Finds the dimensions of the interaction and decides which to keep | RQ2; S6.2 | 10 s |
| `interpretation` | Relates the dimensions to the ways the learners differed and to the characteristics of the words | RQ2, RQ3; S6.3 to S6.6 | 10 s |
| `simulations` | Runs the whole analysis on 700 simulated data sets whose true structure is known | S5 | 20 to 30 min |
| `exploratory` | Relates the dimensions to 172 word characteristics. **Needs BRIDGE and files from other sources** | RQ3; S7 | 6 min |
| `tables` | Writes Tables 1 to 3 and S1 to S19 | | 1 s |
| `figures` | Draws Figures 1 to 5 and S1 to S3 | | 30 s |
| `numbers` | Computes every number in the text and sets it beside the one in the paper | | 5 s |

The times are from a desktop computer with 12 processor cores. `--workers 8` uses more of them for `acquisition` and `simulations`, and each worker needs about 1 GB of memory.

The `exploratory` step reads published word norms, which are to be had from their owners, and the pronunciation dictionary of BRIDGE. Without them `all` leaves that step out and says so, and the later steps use the results of it that are already in `results/statistics/`. [`data/outside/README.md`](data/outside/README.md) says where each file can be obtained.

To check a repetition, compare the new `results/` with the one that came with the repository. The random starting values are fixed, so the tables should be the same. The unrounded statistics behind them can differ in their last digits (by less than 10⁻¹² between two of our own installations), which no table shows. The last step makes the same check from the other side: `results/numbers.csv` lists 218 statements from the article and supplements, each with the number in the paper, the number computed, and whether the two agree.

## Repeating the training

These commands need the second installation above.

### A demonstration for any computer

```
python -m study train --settings settings/demonstration.yaml
python -m study all --settings settings/demonstration.yaml
```

The demonstration has the design of the study, eight learners that differ in encoder depth, decoder depth, and breadth of word exposure, but the networks are small, there are only 60 core words, and each learner is trained 8 times. It takes between 10 and 20 minutes to train on a processor without a graphics card and about a minute to analyze, and it writes about 300 MB. Its results have no scientific meaning. It is there to show every step at work, from the first presentation of a word to the last figure. (`exploratory` and `numbers` are left out, because they concern the words of the study itself.)

Everything it writes goes to `demonstration/`:

- `progress/`: a table for each training run with the loss and the number of words read correctly on each testing occasion. It grows while the learner is being trained.
- `testing_records/`: which words were read correctly on each occasion, in the same form as the study's own records in `data/testing_records/`.
- `weights/`: the connection weights of the network, at each doubling of training and at the end.
- `results/`: the statistics, tables, and figures.

### The learners of the study

```
python -m study train
```

This trains all 384 runs, in 32 groups of 12, exactly as it was done for the study. Smaller parts can be asked for:

```
python -m study train --learner e2d2 --group 1                           # 12 runs of one learner, about 2 hours on our card
python -m study train --learner e2d2 --group 1 --until 262144            # only their first 262,144 presentations
python -m study train --learner e2d2 --group 1 --until 512 --device cpu  # about a minute on a processor
```

The last of these is for a computer without a graphics card. It goes no further than the first testing occasion, when no word is yet read correctly, but it trains the study's own networks and writes their records and weights. Beyond that point the full networks are slow on a processor, because all 6,809 words are tested on every occasion, and the demonstration above is the better way to watch learning happen.

A graphics card is used when there is one, and `--device` overrides the choice. The new records, progress tables, and final weights go to `trained/study/`, so the study's own records in `data/` are never overwritten. When a group is finished, its new records are compared with the study's over the testing occasions that both have, and the agreement is printed. A group that is already trained is passed over, so that an interrupted training can be taken up again at the group where it stopped.

On the graphics card used for the study (NVIDIA GeForce RTX 5080, PyTorch 2.13.0), training again gave the same record. We repeated the first 65,536 presentations of 12 runs of `e4d4b`, and all 50,168,712 readings and all 7,368 losses were identical to those in `data/testing_records/`. Another processor adds numbers in another order, and small differences grow in the course of training. A run made elsewhere is then a further training run of the same learner and not a copy of ours, which is the kind of difference the study was designed to measure.

To analyze newly trained learners in place of ours, change `testing_records` in `settings/study.yaml` to `trained/study/testing_records`.

### The choice of words

`python -m study words` chooses the core, withheld, and background words again from the published databases, by the rules of Supplements S1.2 and S1.3, and compares them with `data/word_list.csv`. It needs BRIDGE, for its pronunciation dictionary, and the files described in `data/outside/README.md`. No other step depends on it.

## What is in each folder

| Folder or file | Contents |
|---|---|
| `data/testing_records/` | One file a training run: for every testing occasion, whether each word was read correctly |
| `data/word_list.csv` | The 10,983 words, their role in the study, and their characteristics |
| `data/word_selection.json` | How many words each rule of selection removed |
| `data/training_runs.csv` | The 384 runs: their random starting values, their number of connection weights, and the computer they ran on |
| `settings/` | The settings of the study and of the demonstration |
| `study/` | The code, one file a step |
| `results/tables/`, `results/figures/` | Every table (CSV) and figure (EPS and PNG), named by its number in the paper |
| `results/numbers.csv` | Every number in the text, computed again |
| `results/word_scores.csv` | Each core word's score on each dimension (Supplement S6.7) |
| `results/learner_weights_and_sizes.csv` | Each learner's weight on each dimension, and the size of the dimension |
| `results/statistics/` | The unrounded statistics from which the tables, figures, and numbers are taken |
| `results/acquisition_points/` | The acquisition point of every core word in every training run, one Parquet file a learner |

### Names of learners and runs

A learner's name gives its design: `e4d2b` has four encoder layers, two decoder layers, and training that included the background words. `e4d2b_run07` is its seventh training run.

### The testing records

Each file in `data/testing_records/` is a compressed NumPy archive with three arrays:

- `presentations`: the number of word presentations by each of the 1,638 testing occasions.
- `loss`: the mean training loss since the occasion before.
- `correct`: whether each word was read correctly, packed eight occasions to a byte. The rows are the 6,309 core words and then the 500 withheld words, each in the order of `data/word_list.csv`.

They are read like this:

```python
from pathlib import Path
from study.files import read_record

presentations, loss, correct = read_record(Path("data/testing_records/e2d2_run01.npz"))
correct.shape   # (1638, 6809): testing occasions by words
```

### The word list

| Column | Meaning |
|---|---|
| `word` | The word |
| `role` | `core` (trained and analyzed), `background` (trained in half of the learners, never tested), or `withheld` (tested, never trained) |
| `order_within_role` | Its place among the words of its role |
| `morphological_family` | The roots of the word. Words with the same roots are one family |
| `appearances_in_one_pass` | How often it appears in one pass through the training list |
| `opc` | Orthography–phonology consistency: the mean distance in phonemes to its orthographic neighbors. **Higher means less consistent** |
| `neighborhood_density` | The number of its orthographic neighbors |
| `frequency_log10_per_million_plus_1` | Base-10 logarithm of one plus its frequency per million in SUBTLEX-US |
| `length_letters` | Its number of letters |
| `phonemes` | Its pronunciation in the model's dictionary, with stress marked by 0, 1, or 2 |

### The acquisition points

| Column | Meaning |
|---|---|
| `run`, `word` | The training run (1 to 48) and the word |
| `acquisition_point` | The amount of training during which the word was misread, in doublings of the number of presentations. **Higher means acquired later** |
| `first_correct_reading` | When the word was first read correctly, in the same units |
| `changes` | How often the word changed between correct and incorrect |
| `misread_later` | Whether it was misread after its first correct reading |

The relative acquisition point is computed from `acquisition_point` where it is needed: it is the word's rank within its training run divided by 6,309.

## Sources and license

The code is under the MIT license (`LICENSE`).

The word list rests on the work of other research groups, whose terms continue to apply to what was taken from them. Anyone who uses the list should cite them.

| Source | What was taken from it |
|---|---|
| The developmental English Lexicon Project, d-ELP (Compton et al., 2026) | The 6,809 core and withheld words, and their morphological families. Used with the written permission of its first author |
| SUBTLEX-US (Brysbaert & New, 2009) | The frequency of every word, from which the number of its appearances in one pass follows |
| The English Lexicon Project, ELP (Balota et al., 2007) | The morphological families of the background words |
| CYP-LEX (Korochkina et al., 2024), CC BY 4.0 | The background words |
| VarCon (Atkinson & Titze, 2020) | The count of British spellings |
| The Carnegie Mellon Pronouncing Dictionary, through BRIDGE | The pronunciations |

The exploratory analyses also used characteristics from the d-ELP, the ELP, and the consistency norms of Chee et al. (2020). [`data/outside/README.md`](data/outside/README.md) describes each file.

### References

Atkinson, K., & Titze, B. (2020). *VarCon: Variant conversion info* (Version 2020.12.07) [Data set]. https://wordlist.aspell.net/varcon-readme/

Balota, D. A., Yap, M. J., Hutchison, K. A., Cortese, M. J., Kessler, B., Loftis, B., Neely, J. H., Nelson, D. L., Simpson, G. B., & Treiman, R. (2007). The English Lexicon Project. *Behavior Research Methods, 39*(3), 445–459. https://doi.org/10.3758/BF03193014

Brysbaert, M., & New, B. (2009). Moving beyond Kučera and Francis: A critical evaluation of current word frequency norms and the introduction of a new and improved word frequency measure for American English. *Behavior Research Methods, 41*(4), 977–990. https://doi.org/10.3758/BRM.41.4.977

Carnegie Mellon University. (n.d.). *The CMU Pronouncing Dictionary* [Data set]. http://www.speech.cs.cmu.edu/cgi-bin/cmudict

Chee, Q. W., Chow, K. J., Yap, M. J., & Goh, W. D. (2020). Consistency norms for 37,677 English words. *Behavior Research Methods, 52*, 2535–2555. https://doi.org/10.3758/s13428-020-01391-7

Compton, D. L., Rueckl, J. G., Steacy, L. M., Siegelman, N., Edwards, A. A., Petscher, Y., Patton-Terry, N., Cooper Borkenhagen, M. J., & Starke, C. (2026). The developmental English Lexicon Project (d-ELP): Continuous word reading difficulty estimates of the 9,961 most frequently printed English words for US children. *Behavior Research Methods, 58*(12), Article 342. https://doi.org/10.3758/s13428-026-03222-7

Korochkina, M., Marelli, M., Brysbaert, M., & Rastle, K. (2024). The Children and Young People's Books Lexicon (CYP-LEX): A large-scale lexical database of books read by children and young people in the United Kingdom. *Quarterly Journal of Experimental Psychology, 77*(12), 2418–2438. https://doi.org/10.1177/17470218241229694
