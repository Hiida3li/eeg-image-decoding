"""Self-supervised pretraining of the Transformer encoder on unlabeled EEG.

Masked patch modeling, as BERT hides words (Devlin et al., 2019) and LaBraM
hides EEG patches (Jiang et al., 2024): a share of each trial's time patches
is hidden, their tokens are replaced with one learned mask token, and the
Transformer must reconstruct the hidden patches' standardized EEG from the
visible ones, through a linear decoder. The loss is the mean squared error
over the hidden patches only.

Pretraining reads the training partitions of several participants and never
an image, an image embedding or the test partition. It leaves out the
concepts that the contrastive runs hold out for validation, chosen with the
same seed, and `check_concepts` more, on which reconstruction is measured
after every epoch.

The trunk, every weight but the standardization and the projection head, is
saved for a contrastive run to start from (`ContrastiveConfig.pretrained`).
"""

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import torch
from pydantic import Field, model_validator
from torch import Tensor, nn

from eegdec.config import ConfigError, FrozenConfig
from eegdec.contrastive import (
    TRUNK_FILE,
    TRUNK_SETTINGS,
    hold_out_concepts,
    input_statistics,
)
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.encoders import TransformerEncoder

FloatArray = npt.NDArray[np.float32]

REPORT = "pretrain.json"  # the losses of every epoch, beside the trunk
CHECK_BATCH = 1024  # trials per forward pass when measuring the check loss


class PretrainConfig(FrozenConfig):
    """Participants, masking, Transformer, optimizer and concepts left out."""

    seed: int
    # The contrastive configs' held-out concepts, chosen with the same seed
    # and count, so pretraining never sees them.
    validation_concepts: int = Field(ge=2)
    subjects: tuple[int, ...] = Field(min_length=1)
    # More concepts left out, to measure reconstruction on unseen EEG.
    check_concepts: int = Field(ge=1)
    mask_ratio: float = Field(gt=0, lt=1)
    patch: int = Field(ge=1)
    width: int = Field(ge=1)
    depth: int = Field(ge=1)
    heads: int = Field(ge=1)
    dropout: float = Field(ge=0, lt=1)
    batch_size: int = Field(ge=2)
    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)

    @model_validator(mode="after")
    def _subjects_differ(self) -> Self:
        if len(set(self.subjects)) != len(self.subjects):
            raise ValueError(f"subjects repeat: {list(self.subjects)}")
        return self


@dataclass(frozen=True)
class PretrainingData:
    """Standardized single trials (trials x channels x times) of every participant.

    `fit` holds the trials pretraining learns from, `check` those of the
    check concepts. Neither holds a trial of a validation concept.
    """

    fit: FloatArray
    check: FloatArray
    validation_concepts: tuple[str, ...]
    check_concepts: tuple[str, ...]


def pretraining_data(
    splits: Sequence[EEGSplit], config: PretrainConfig
) -> PretrainingData:
    """Every participant's trials, without the validation concepts.

    All participants saw the same training images, so the concepts held out
    for validation, and the check concepts after them, are the same for each.
    Each participant's EEG is standardized with the statistics of its own
    fitting trials, as a contrastive run standardizes its own.
    """
    first = splits[0]
    for split in splits[1:]:
        if split.image_ids != first.image_ids:
            raise ValueError("the participants' training partitions differ in images")
    validation = hold_out_concepts(
        first.image_ids,
        first.concepts,
        n_concepts=config.validation_concepts,
        seed=config.seed,
    )
    rest = validation.fit_rows
    check = hold_out_concepts(
        [first.image_ids[row] for row in rest],
        [first.concepts[row] for row in rest],
        n_concepts=config.check_concepts,
        seed=config.seed,
    )
    fit_rows = rest[check.fit_rows]
    checked = set(check.concepts)
    check_rows = np.array(
        [row for row in rest if first.concepts[row] in checked], dtype=np.intp
    )
    fit: list[FloatArray] = []
    held: list[FloatArray] = []
    for split in splits:
        mean, scale = input_statistics(split.eeg[fit_rows])
        for rows, trials in ((fit_rows, fit), (check_rows, held)):
            standardized = (split.eeg[rows] - mean.numpy()) / scale.numpy()
            trials.append(standardized.reshape(-1, *split.eeg.shape[2:]))
    return PretrainingData(
        fit=np.concatenate(fit).astype(np.float32),
        check=np.concatenate(held).astype(np.float32),
        validation_concepts=validation.concepts,
        check_concepts=check.concepts,
    )


def hidden_tokens(
    trials: int, tokens: int, n_hidden: int, generator: torch.Generator
) -> Tensor:
    """A mask (trials x tokens) hiding `n_hidden` random tokens of each trial."""
    order = torch.rand(trials, tokens, generator=generator).argsort(dim=1)
    return order.argsort(dim=1) < n_hidden


class MaskedPatchModel(nn.Module):
    """A Transformer encoder, a mask token and a linear decoder of patches.

    The EEG it receives is already standardized, so the encoder's own
    standardization stays at mean 0 and scale 1; a contrastive run computes
    its own. The encoder's projection head is not used.
    """

    def __init__(self, channels: int, times: int, config: PretrainConfig) -> None:
        """Layers for standardized EEG of `channels` x `times`."""
        super().__init__()
        self.encoder = TransformerEncoder(
            torch.zeros(channels, times),
            torch.ones(channels, times),
            dim=1,
            dropout=config.dropout,
            patch=config.patch,
            width=config.width,
            depth=config.depth,
            heads=config.heads,
        )
        self.mask_token = nn.Parameter(torch.randn(config.width) * 0.02)
        self.decoder = nn.Linear(config.width, channels * config.patch)

    def reconstruct(self, eeg: Tensor, hidden: Tensor) -> Tensor:
        """Every patch as decoded (trials x tokens x values), hidden ones masked."""
        tokens = self.encoder.embed(self.encoder.patches(eeg))
        tokens = torch.where(hidden[..., None], self.mask_token, tokens)
        decoded: Tensor = self.decoder(self.encoder.encode(tokens))
        return decoded

    def forward(self, eeg: Tensor, hidden: Tensor) -> Tensor:
        """The mean squared error of the hidden patches' reconstruction."""
        error = self.reconstruct(eeg, hidden) - self.encoder.patches(eeg)
        return error[hidden].pow(2).mean()


def check_losses(
    model: MaskedPatchModel, eeg: FloatArray, hidden: Tensor, *, device: torch.device
) -> tuple[float, float]:
    """The reconstruction loss on `eeg`, and the loss of predicting zero.

    Both are means over the same hidden patches. Zero is the mean of the
    standardized EEG, so its loss is close to 1, and a model that has learned
    nothing about EEG does no better.
    """
    was_training = model.training
    model.eval()
    total = zero = 0.0
    with torch.no_grad():
        for start in range(0, len(eeg), CHECK_BATCH):
            batch = torch.from_numpy(eeg[start : start + CHECK_BATCH]).to(device)
            mask = hidden[start : start + CHECK_BATCH].to(device)
            share = len(batch) / len(eeg)
            total += float(model(batch, mask)) * share
            zero += float(model.encoder.patches(batch)[mask].pow(2).mean()) * share
    model.train(was_training)
    return total, zero


def pretrain_masked(
    splits: Sequence[EEGSplit],
    config: PretrainConfig,
    *,
    run_dir: Path,
    device: torch.device,
    log: Callable[[str], None],
) -> dict[str, Any]:
    """Pretrain a Transformer trunk on the training partitions in `splits`.

    The run folder receives `trunk.pt`, which a contrastive run starts from,
    and `pretrain.json`, the losses of every epoch; both are written once, at
    the end. A folder that already holds a trunk is refused, so a trunk that
    runs were trained from is never replaced. Returns the report.
    """
    if len(splits) != len(config.subjects):
        raise ValueError(f"{len(splits)} splits for {len(config.subjects)} subjects")
    trunk_path = run_dir / TRUNK_FILE
    if trunk_path.exists():
        raise ConfigError(
            [
                f"error: {run_dir} already holds a pretrained trunk; "
                "delete it to pretrain again"
            ]
        )
    data = pretraining_data(splits, config)
    if len(data.fit) < config.batch_size:
        raise ValueError(f"{len(data.fit)} trials cannot fill a batch")
    channels, times = data.fit.shape[1:]
    torch.manual_seed(config.seed)
    model = MaskedPatchModel(channels, times, config)
    n_tokens = model.encoder.n_tokens
    n_hidden = round(config.mask_ratio * n_tokens)
    if not 0 < n_hidden < n_tokens:
        raise ConfigError(
            [
                f"error: mask_ratio {config.mask_ratio} hides {n_hidden} of "
                f"{n_tokens} patches; at least one must be hidden and one seen"
            ]
        )
    model = model.to(device)
    matrices = [p for p in model.parameters() if p.ndim >= 2]
    others = [p for p in model.parameters() if p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": matrices, "weight_decay": config.weight_decay},
            {"params": others, "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )
    # The check trials keep one mask for all epochs, so their losses compare.
    check_hidden = hidden_tokens(
        len(data.check),
        n_tokens,
        n_hidden,
        torch.Generator().manual_seed(config.seed),
    )
    fit = torch.from_numpy(data.fit).to(device)
    history: list[dict[str, Any]] = []
    zero_loss = 0.0
    for epoch in range(config.epochs):
        started = time.perf_counter()
        rng = np.random.default_rng([config.seed, epoch])
        torch.manual_seed(int(rng.integers(2**62)))
        masks = torch.Generator().manual_seed(int(rng.integers(2**62)))
        model.train()
        order = rng.permutation(len(fit))
        losses = []
        for start in range(0, len(order) - config.batch_size + 1, config.batch_size):
            rows = torch.from_numpy(order[start : start + config.batch_size])
            hidden = hidden_tokens(len(rows), n_tokens, n_hidden, masks)
            value = model(fit[rows.to(device)], hidden.to(device))
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
            losses.append(value.detach())
        check_loss, zero_loss = check_losses(
            model, data.check, check_hidden, device=device
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": float(torch.stack(losses).mean()),
            "check_loss": check_loss,
            "seconds": time.perf_counter() - started,
        }
        history.append(record)
        log(
            f"epoch {epoch + 1}/{config.epochs}: loss {record['train_loss']:.3f}, "
            f"check loss {check_loss:.3f} against {zero_loss:.3f} for zero, "
            f"{record['seconds']:.0f} s"
        )
    report = {
        "config": config.model_dump(mode="json"),
        "fit_trials": len(data.fit),
        "check_trials": len(data.check),
        "patches": n_tokens,
        "hidden_patches": n_hidden,
        "zero_loss": zero_loss,
        "validation_concepts": list(data.validation_concepts),
        "check_concepts": list(data.check_concepts),
        "epochs": history,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / REPORT).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    state = {
        "weights": {name: t.cpu() for name, t in model.encoder.trunk().items()},
        "settings": {name: getattr(config, name) for name in TRUNK_SETTINGS},
        "unseen_concepts": sorted(data.validation_concepts + data.check_concepts),
        "config": report["config"],
    }
    partial = trunk_path.with_suffix(".partial")
    torch.save(state, partial)
    partial.replace(trunk_path)
    return report
