"""The `train` step: trains learners from print to sound and records what they read."""

from __future__ import annotations

import copy
import itertools
import math
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torch.func import stack_module_state, vmap
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import cross_entropy

from bridge import BridgeEncoding, BridgeTokenizer, Model
from study import StudyError, files, model
from study.schedule import testing_occasions, training_list
from study.settings import Group, Network, Settings, Training


def learning_rate(training: Training, presentations: int) -> float:
    start, end = training.learning_rate_start, training.learning_rate_end
    if start == end:
        return start
    progress = min(1.0, presentations / training.learning_rate_falls_over)
    return end + (start - end) * 0.5 * (1.0 + math.cos(math.pi * progress))


def _presentations(appearances: np.ndarray, size: int, seed: int) -> Iterator[np.ndarray]:
    """Batches of word numbers from one reshuffled pass after another."""
    rng = np.random.default_rng(seed)
    one_pass = np.repeat(np.arange(appearances.size, dtype=np.int64), appearances)
    waiting = np.empty(0, dtype=np.int64)
    while True:
        while waiting.size < size:
            waiting = np.concatenate([waiting, rng.permutation(one_pass)])
        yield waiting[:size]
        waiting = waiting[size:]


class TrainedTogether:
    """Runs of one learner that are updated in one pass of arithmetic and share nothing else.

    Every run has its own weights, words, dropout, and update. Training them side by side is
    several times faster than training them one after another.
    """

    def __init__(
        self,
        group: Group,
        network: Network,
        training: Training,
        tokenizer: BridgeTokenizer,
        taught: BridgeEncoding,
    ) -> None:
        seeds = [run.starting_weights_seed for run in group.runs]
        models = [model.build(group.learner, network, tokenizer, seed) for seed in seeds]
        self.weights, _ = stack_module_state(models)
        base = models[0]
        self._blank = copy.deepcopy(base).eval()
        self.device = base.device
        self._taught = taught
        self._optimizer = torch.optim.AdamW(
            list(self.weights.values()),
            lr=training.learning_rate_start,
            weight_decay=training.weight_decay,
        )
        self.loss_sum = torch.zeros(len(models), dtype=torch.float64, device=self.device)
        pad = base.model_config.vocab.phon_pad_id
        each = vmap(
            lambda weights, *inputs: model.print_to_sound(base, *inputs, weights),
            randomness="different",
        )

        def losses(weights, letters, letter_pad, sounds, sound_pad, targets):
            logits = each(weights, letters, letter_pad, sounds, sound_pad)
            n = logits.shape[0]
            cells = cross_entropy(
                logits.flatten(0, 1), targets.flatten(0, 1), ignore_index=pad, reduction="none"
            )
            return cells.view(n, -1).sum(1) / (targets != pad).view(n, -1).sum(1)

        self._losses = losses
        if self.device.type == "cuda":
            self._losses = torch.compile(losses, dynamic=False, isolate_recompiles=True)
        # Building a model sets this same generator, so the dropout's seed must come after.
        torch.manual_seed(group.dropout_seed)

    def update(self, words: np.ndarray, rate: float) -> None:
        """One update of every run. `words` is `(runs, words per update)`."""
        index = torch.from_numpy(words).to(self.device)
        spelling, sound = self._taught.orthographic, self._taught.phonological
        for options in self._optimizer.param_groups:
            options["lr"] = rate
        self._optimizer.zero_grad()
        # The faster attention kernels are not deterministic.
        with sdpa_kernel([SDPBackend.MATH]):
            loss = self._losses(
                self.weights,
                spelling.enc_input_ids[index],
                spelling.enc_pad_mask[index],
                sound.dec_input_ids[index],
                sound.dec_pad_mask[index],
                sound.targets[index],
            )
            loss.sum().backward()
            self._optimizer.step()
        self.loss_sum += loss.detach()

    def mean_losses(self, updates: int) -> list[float]:
        """Each run's mean loss over the last `updates` updates, after which the count restarts."""
        means = [total / updates for total in self.loss_sum.tolist()]
        self.loss_sum.zero_()
        return means

    def one(self, position: int) -> Model:
        """A copy of one run's network as it stands."""
        found = copy.deepcopy(self._blank)
        with torch.no_grad():
            for name, weight in found.named_parameters():
                weight.copy_(self.weights[name][position])
        return found


def _record_path(folder: Path, run: str) -> Path:
    return folder / "testing_records" / f"{run}.npz"


def records_folder(settings: Settings) -> Path:
    return settings.folders.trained / "testing_records"


def _finished(settings: Settings, group: Group, n_core: int, until: int | None) -> bool:
    for run in group.runs:
        path = _record_path(settings.folders.trained, run.name)
        if not path.is_file():
            return False
        presentations, _, correct = files.read_record(path)
        done = presentations[-1] >= (until or settings.training.presentations)
        if not done or (until is None and not correct[:, :n_core].any(axis=0).all()):
            return False
    return True


def _save_weights(folder: Path, run: str, network: Model, presentations: int) -> None:
    path = folder / "weights" / run / f"{presentations:08d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(network.state_dict(), path)


def _train_group(settings: Settings, group: Group, until: int | None) -> None:
    training, testing = settings.training, settings.testing
    folder = settings.folders.trained
    tokenizer = BridgeTokenizer()
    outputs = model.possible_outputs(tokenizer.device)
    first = model.build(group.learner, settings.network, tokenizer, 1)
    n_weights, n_unused = model.count_weights(first, model.encode(tokenizer, ["mint"]))
    print(f"    {n_weights:,} connection weights, {n_unused:,} of them never trained")
    words = files.word_list(settings)
    core, withheld = files.words_of(words, "core"), files.words_of(words, "withheld")
    listed, appearances = training_list(settings, group.learner)
    tested = model.encode(tokenizer, [*core, *withheld])
    size = training.words_per_update
    streams = [_presentations(appearances, size, run.word_order_seed) for run in group.runs]
    together = TrainedTogether(
        group, settings.network, training, tokenizer, model.encode(tokenizer, listed)
    )
    kept = training.weights_kept_per_doubling
    occasions = testing_occasions(testing.first, kept or 1, size)
    limit = training.most_presentations
    weights_at = set(itertools.takewhile(lambda n: n <= limit, occasions)) if kept else set()

    open_runs = dict(enumerate(group.runs))
    seen: list[int] = []
    losses: dict[int, list[float]] = {m: [] for m in open_runs}
    scores: dict[int, list[np.ndarray]] = {m: [] for m in open_runs}
    read_once = np.zeros((len(group.runs), len(core)), dtype=bool)
    for run in group.runs:
        progress = folder / "progress" / f"{run.name}.csv"
        progress.parent.mkdir(parents=True, exist_ok=True)
        progress.write_text("presentations,loss,core_words_correct,withheld_words_correct\n")
    started, done, shown = time.perf_counter(), 0, 0
    for occasion in testing_occasions(testing.first, testing.per_doubling, size):
        before = done
        while done < occasion:
            batch = np.stack([next(stream) for stream in streams])
            together.update(batch, learning_rate(training, done))
            done += size
        seen.append(done)
        means = together.mean_losses((done - before) // size)
        for m, run in list(open_runs.items()):
            if not math.isfinite(means[m]):
                raise StudyError(f"{run.name}: the loss was no longer a number at {done}")
            network = together.one(m)
            correct = model.read_correctly(network, tested, outputs, testing.words_at_once).numpy()
            losses[m].append(means[m])
            scores[m].append(correct)
            n_core, n_withheld = correct[: len(core)].sum(), correct[len(core) :].sum()
            with open(folder / "progress" / f"{run.name}.csv", "a", encoding="utf-8") as handle:
                handle.write(f"{done},{means[m]!r},{n_core},{n_withheld}\n")
            read_once[m] |= correct[: len(core)]
            ends = done >= (until or limit) or (
                done >= training.presentations and read_once[m].all()
            )
            if done in weights_at or ends:
                _save_weights(folder, run.name, network, done)
            if ends:
                path = _record_path(folder, run.name)
                files.write_record(path, seen, losses[m], np.stack(scores[m]))
                del open_runs[m]
        if done >= 2 * shown or not open_runs:
            shown = done
            share = np.mean([rows[-1][: len(core)].mean() for rows in scores.values()])
            minutes = (time.perf_counter() - started) / 60
            print(
                f"    {done:>10,} presentations: {share:6.1%} of core words read correctly, "
                f"{minutes:.1f} min",
                flush=True,
            )
        if not open_runs:
            return


def _compare(settings: Settings, group: Group) -> None:
    """Set the new records beside those of the study, over the testing occasions both have."""
    theirs = settings.folders.testing_records
    if theirs == records_folder(settings):
        return
    paths = [(theirs / f"{run.name}.npz", run.name) for run in group.runs]
    if not all(path.is_file() for path, _ in paths):
        return
    same = total = same_loss = n_loss = 0
    for path, name in paths:
        ours = files.read_record(_record_path(settings.folders.trained, name))
        study = files.read_record(path)
        n = min(len(ours[0]), len(study[0]))
        same += int((ours[2][:n] == study[2][:n]).sum())
        total += ours[2][:n].size
        same_loss += int((ours[1][:n] == study[1][:n]).sum())
        n_loss += n
    print(
        f"    beside the study's records: {same / total:.4%} of {total:,} scores and "
        f"{same_loss / n_loss:.1%} of {n_loss:,} losses are identical"
    )


def train(
    settings: Settings,
    learners: list[str] | None,
    groups: list[int] | None,
    until: int | None,
) -> None:
    unknown = sorted(set(learners or ()) - set(settings.learner_names))
    if unknown:
        raise StudyError(f"no learner is named {unknown}: they are {settings.learner_names}")
    chosen = [
        group
        for group in settings.groups()
        if (not learners or group.learner.name in learners)
        and (not groups or group.number in groups)
    ]
    device = model.prepare_device(settings.device)
    n_core = len(files.words_of(files.word_list(settings), "core"))
    print(f"  {len(chosen)} groups of {len(chosen[0].runs)} runs on {device}")
    for group in chosen:
        title = f"  {group.learner.name}, group {group.number}"
        if _finished(settings, group, n_core, until):
            print(f"{title}: already trained")
            continue
        print(title, flush=True)
        _train_group(settings, group, until)
        _compare(settings, group)
        if device.type == "cuda":
            torch.cuda.empty_cache()
