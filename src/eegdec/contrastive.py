"""A contrastive EEG encoder: EEG trials mapped into CLIP's image space.

The encoder turns one EEG trial into a unit vector, and training pulls it
toward the CLIP embedding of the image that was on screen while pushing it
away from the other images of the batch: the symmetric InfoNCE loss of CLIP
(Radford et al., 2021), with EEG in place of text. Decoding is then retrieval:
the image whose embedding is closest to the EEG vector.

The test partition shows 200 concepts that never occur in training, so the
decoder must generalize to unseen concepts. Validation therefore holds out
whole concepts of the training partition and scores retrieval the way the test
does: 200-way, one image per concept, from EEG averaged over repetitions.

Training saves a checkpoint after every epoch and resumes from it, so a run
that is stopped or preempted loses at most one epoch. Each epoch draws its
shuffling and dropout from its own seed, so a resumed run follows the same
path as one that was never interrupted.

A finished run is then scored on the test partition by `evaluate_run`, with
the encoder that validation chose and nothing tuned on the test.
`repetition_curve_run` describes the same encoder further: its test accuracy
against the number of repetitions averaged per query.

A Transformer run can start from a trunk pretrained on unlabeled EEG by
`eegdec.pretrain` (`ContrastiveConfig.pretrained`); only its starting
weights change.
"""

import json
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from pydantic import Field, model_validator
from torch import Tensor, nn

from eegdec.config import ConfigError, FrozenConfig
from eegdec.data.manifest import sha256_file
from eegdec.data.splits import hash_key, select
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.encoders import TransformerEncoder, TSConvEncoder

FloatArray = npt.NDArray[np.float32]
IndexArray = npt.NDArray[np.intp]

INITIAL_TEMPERATURE = 0.07  # CLIP's starting value
MAX_LOGIT_SCALE = 100.0  # CLIP never scales cosine similarities beyond this
TEST_REPORT = "test.json"  # written into the run folder by `evaluate_run`
CURVE_REPORT = "repetitions.json"  # written by `repetition_curve_run`
TRUNK_FILE = "trunk.pt"  # written by `eegdec.pretrain`, read by `read_trunk`
# Repetitions averaged per query on the repetition curve; the partition's own
# count is always added, so the curve ends at the full average.
REPETITION_COUNTS = (1, 2, 5, 10, 20, 40, 80)


class MLPEncoder(nn.Module):
    """Standardized, flattened EEG; one hidden layer; a unit vector out.

    `mean` and `scale` (channels x times) standardize every channel and time
    point. They are buffers, so they are saved with the weights and a loaded
    encoder needs nothing else.
    """

    mean: Tensor
    scale: Tensor

    def __init__(
        self, mean: Tensor, scale: Tensor, *, hidden: int, dim: int, dropout: float
    ) -> None:
        """Layers for EEG shaped like `mean`, giving `dim`-dimensional vectors."""
        super().__init__()
        if mean.shape != scale.shape or mean.ndim != 2:
            raise ValueError(
                f"mean {tuple(mean.shape)} and scale {tuple(scale.shape)} must "
                "both be channels x times"
            )
        self.register_buffer("mean", mean.detach().clone().float())
        self.register_buffer("scale", scale.detach().clone().float())
        self.layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(mean.numel(), hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
        )

    def forward(self, eeg: Tensor) -> Tensor:
        """Unit vectors (trials x dim) for EEG trials (trials x channels x times)."""
        features: Tensor = self.layers((eeg - self.mean) / self.scale)
        return F.normalize(features, dim=-1)


def input_statistics(eeg: FloatArray) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation of every channel and time point.

    `eeg` is images x repetitions x channels x times, the fitting images only,
    so no held-out trial shapes the standardization. A constant input gets
    scale 1 instead of a division by zero.
    """
    mean = eeg.mean(axis=(0, 1), dtype=np.float64)
    std = eeg.std(axis=(0, 1), dtype=np.float64)
    scale = np.where(std > 0, std, 1.0)
    return torch.from_numpy(mean).float(), torch.from_numpy(scale).float()


class ContrastiveLoss(nn.Module):
    """Symmetric InfoNCE between paired unit vectors, with a learned temperature.

    Row i of the EEG vectors belongs to row i of the image vectors. The logits
    are cosine similarities times a learned scale, 1/temperature: each EEG
    vector must pick its image among the batch's images, and each image its
    EEG vector, and the loss averages the two cross-entropies. As in CLIP, the
    scale starts at 1/0.07, is learned as a logarithm, and is kept between 1
    and 100 by `clamp_` after every optimizer update.
    """

    def __init__(self, initial_temperature: float = INITIAL_TEMPERATURE) -> None:
        """A loss whose temperature starts at `initial_temperature`."""
        super().__init__()
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / initial_temperature)))

    def forward(self, eeg_vectors: Tensor, image_vectors: Tensor) -> Tensor:
        """The mean of the EEG-to-image and image-to-EEG cross-entropies."""
        if eeg_vectors.shape != image_vectors.shape:
            raise ValueError(
                f"{tuple(eeg_vectors.shape)} EEG vectors for "
                f"{tuple(image_vectors.shape)} image vectors"
            )
        logits = self.log_scale.exp() * eeg_vectors @ image_vectors.T
        targets = torch.arange(len(logits), device=logits.device)
        eeg_to_image = F.cross_entropy(logits, targets)
        image_to_eeg = F.cross_entropy(logits.T, targets)
        return (eeg_to_image + image_to_eeg) / 2

    def clamp_(self) -> None:
        """Keep the scale within [1, 100]; call after each optimizer update."""
        with torch.no_grad():
            self.log_scale.clamp_(0.0, math.log(MAX_LOGIT_SCALE))

    def temperature(self) -> float:
        """The current temperature, 1/scale."""
        return float(torch.exp(-self.log_scale.detach()))


def top_k_accuracy(
    queries: Tensor, candidates: Tensor, ks: Sequence[int] = (1, 5)
) -> dict[int, float]:
    """Share of queries whose own candidate ranks among the k most similar.

    Query i belongs to candidate i. A candidate that ties with the right one
    counts as ranking above it, so an encoder that maps everything to one
    vector scores zero rather than perfectly.
    """
    ranks = retrieval_ranks(queries, candidates)
    return {k: float((ranks < k).float().mean()) for k in ks}


def retrieval_ranks(queries: Tensor, candidates: Tensor) -> Tensor:
    """Each query's rank of its own candidate, 0 being the best.

    Query i belongs to candidate i. The rank counts the other candidates that
    score at least as high, so ties count against the right one.
    """
    if queries.shape != candidates.shape:
        raise ValueError(
            f"{tuple(queries.shape)} queries for {tuple(candidates.shape)} candidates"
        )
    similarity = queries @ candidates.T
    right = similarity.diagonal()
    return (similarity >= right[:, None]).sum(dim=1) - 1


@dataclass(frozen=True)
class ConceptHoldout:
    """Rows of the training partition for fitting and for validation.

    `concepts` are the held-out concepts in sorted order. Every image of
    every other concept is for fitting. `draws[d, c]` is the row of the d-th
    image of held-out concept `concepts[c]`, images ranked by their hash keys,
    so each draw is one 200-way retrieval problem like the test.
    """

    concepts: tuple[str, ...]
    fit_rows: IndexArray
    draws: IndexArray  # draws x held-out concepts


def hold_out_concepts(
    image_ids: Sequence[str], concepts: Sequence[str], *, n_concepts: int, seed: int
) -> ConceptHoldout:
    """Hold out `n_concepts` whole concepts for validation.

    `image_ids[i]` and `concepts[i]` describe row i. Concepts are chosen by
    their hash keys, as in `eegdec.data.splits`. There are as many draws as
    the fewest images of a held-out concept.
    """
    if len(image_ids) != len(concepts):
        raise ValueError(
            f"{len(image_ids)} image ids but {len(concepts)} concepts; "
            "both must describe the same rows"
        )
    rows_of: dict[str, list[int]] = {}
    for row, concept in enumerate(concepts):
        rows_of.setdefault(concept, []).append(row)
    if not 0 < n_concepts < len(rows_of):
        raise ValueError(
            f"cannot hold out {n_concepts} of {len(rows_of)} concepts and still "
            "fit on the rest"
        )
    held_out = sorted(select(list(rows_of), n_concepts, seed=seed))
    ranked = [
        sorted(rows_of[c], key=lambda row: (hash_key(seed, image_ids[row]), row))
        for c in held_out
    ]
    n_draws = min(len(rows) for rows in ranked)
    draws = np.array([[rows[d] for rows in ranked] for d in range(n_draws)])
    excluded = set(held_out)
    fit_rows = [row for row, concept in enumerate(concepts) if concept not in excluded]
    return ConceptHoldout(
        concepts=tuple(held_out),
        fit_rows=np.array(fit_rows, dtype=np.intp),
        draws=draws.astype(np.intp),
    )


def trial_batches(
    rows: IndexArray,
    n_repetitions: int,
    batch_size: int,
    rng: np.random.Generator,
) -> list[tuple[IndexArray, IndexArray]]:
    """One epoch of (row, repetition) batches over every trial of `rows`.

    The epoch has one round per repetition; each round shows every image once,
    in a fresh order, with a repetition not yet used for it. An image thus
    never appears twice in a batch, where its own other trial would count as a
    wrong answer. Each round drops its last incomplete batch, so every update
    sees the same number of candidates.
    """
    if batch_size < 2:
        raise ValueError(f"batch_size must be at least 2, got {batch_size}")
    if len(rows) < batch_size:
        raise ValueError(f"{len(rows)} images cannot fill a batch of {batch_size}")
    repetition_order = rng.permuted(
        np.tile(np.arange(n_repetitions), (len(rows), 1)), axis=1
    )
    batches = []
    for round_ in range(n_repetitions):
        order = rng.permutation(len(rows))
        for start in range(0, len(order) - batch_size + 1, batch_size):
            chosen = order[start : start + batch_size]
            batches.append(
                (
                    rows[chosen].astype(np.intp),
                    repetition_order[chosen, round_].astype(np.intp),
                )
            )
    return batches


def validation_accuracy(
    encoder: nn.Module,
    eeg: FloatArray,
    image_vectors: FloatArray,
    draws: IndexArray,
    *,
    device: torch.device,
    ks: Sequence[int] = (1, 5),
) -> dict[int, float]:
    """Top-k retrieval among held-out concepts, averaged over the draws.

    `eeg` is images x repetitions x channels x times and `image_vectors` the
    unit CLIP vectors of the same rows. Each query is an image's EEG averaged
    over its repetitions, as the test averages its 80.
    """
    was_training = encoder.training
    encoder.eval()
    totals = dict.fromkeys(ks, 0.0)
    with torch.no_grad():
        for rows in draws:
            averaged = torch.from_numpy(eeg[rows].mean(axis=1)).to(device)
            queries = encoder(averaged)
            candidates = torch.from_numpy(image_vectors[rows]).to(device)
            for k, accuracy in top_k_accuracy(queries, candidates, ks).items():
                totals[k] += accuracy
    encoder.train(was_training)
    return {k: total / len(draws) for k, total in totals.items()}


def retrieval_accuracy(
    encoder: nn.Module,
    eeg: FloatArray,
    image_vectors: FloatArray,
    *,
    device: torch.device,
    ks: Sequence[int] = (1, 5),
) -> dict[int, float]:
    """Top-k retrieval among every image of `eeg`, from all its repetitions.

    This is the published THINGS-EEG2 test: the test partition holds one image
    of each of its 200 concepts, and each query is an image's EEG averaged
    over all 80 repetitions.
    """
    every_image = np.arange(len(eeg), dtype=np.intp)[None, :]
    return validation_accuracy(
        encoder, eeg, image_vectors, every_image, device=device, ks=ks
    )


def repetition_groups(
    n_images: int, n_repetitions: int, size: int, rng: np.random.Generator
) -> IndexArray:
    """Disjoint groups of `size` repetitions per image: groups x images x size.

    Each image's repetitions are shuffled on their own and cut into
    `n_repetitions // size` groups; repetitions left over are not used. Each
    group lists its repetitions in ascending order, so a group of all
    repetitions averages them in the stored order.
    """
    if not 1 <= size <= n_repetitions:
        raise ValueError(f"cannot group {n_repetitions} repetitions by {size}")
    order = rng.permuted(np.tile(np.arange(n_repetitions), (n_images, 1)), axis=1)
    n_groups = n_repetitions // size
    groups = np.sort(order[:, : n_groups * size].reshape(n_images, n_groups, size))
    return groups.transpose(1, 0, 2).astype(np.intp)


def repetition_curve(
    encoder: nn.Module,
    eeg: FloatArray,
    image_vectors: FloatArray,
    *,
    counts: Sequence[int],
    rng: np.random.Generator,
    device: torch.device,
) -> list[dict[str, float]]:
    """Retrieval among every image of `eeg`, by repetitions averaged per query.

    For each count, every disjoint group of that many repetitions is scored
    as one retrieval problem; a point is the mean over the groups, with their
    standard deviation. The groups of one count share their images, so they
    are not independent samples.
    """
    was_training = encoder.training
    encoder.eval()
    candidates = torch.from_numpy(image_vectors).to(device)
    images = np.arange(len(eeg))[:, None]
    curve = []
    with torch.no_grad():
        for size in counts:
            scores: dict[int, list[float]] = {1: [], 5: []}
            for group in repetition_groups(len(eeg), eeg.shape[1], size, rng):
                averaged = torch.from_numpy(eeg[images, group].mean(axis=1))
                queries = encoder(averaged.to(device))
                for k, value in top_k_accuracy(queries, candidates).items():
                    scores[k].append(value)
            curve.append(
                {
                    "repetitions": size,
                    "groups": len(scores[1]),
                    "top1": float(np.mean(scores[1])),
                    "top5": float(np.mean(scores[5])),
                    "top1_sd": float(np.std(scores[1])),
                    "top5_sd": float(np.std(scores[5])),
                }
            )
    encoder.train(was_training)
    return curve


TSCONV_SETTINGS = frozenset({"filters", "temporal_kernel", "pool", "pool_stride"})
# The Transformer's shape, which a pretrained trunk must share.
TRUNK_SETTINGS = ("patch", "width", "depth", "heads")
TRANSFORMER_SETTINGS = frozenset({*TRUNK_SETTINGS, "pretrained"})
# The settings that belong to one encoder only.
ENCODER_SETTINGS = {"tsconv": TSCONV_SETTINGS, "transformer": TRANSFORMER_SETTINGS}


class ContrastiveConfig(FrozenConfig):
    """Encoder, optimizer and the concepts held out for validation.

    Settings left at their defaults are not recorded with a run, so adding a
    setting with a default never changes the record of an earlier run.
    """

    seed: int
    validation_concepts: int = Field(ge=2)
    # The MLP's hidden width; the other encoders have no such setting.
    hidden: int | None = Field(default=None, ge=1)
    dropout: float = Field(ge=0, lt=1)
    batch_size: int = Field(ge=2)
    epochs: int = Field(ge=1)
    learning_rate: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    # A control: train every fitting image against another image's vector.
    shuffle_targets: bool = False
    encoder: Literal["mlp", "tsconv", "transformer"] = "mlp"
    # The temporal-spatial convolution (`eegdec.encoders.TSConvEncoder`):
    # NICE's 40 filters, and its kernels of 25 and 51 samples with stride 5 at
    # 250 Hz, rescaled to about the same durations at 100 Hz: 100 ms, 200 ms
    # and 20 ms. On 100 time points that leaves 36, so 1,440 features, as in
    # NICE.
    filters: int = Field(default=40, ge=1)
    temporal_kernel: int = Field(default=10, ge=1)
    pool: int = Field(default=20, ge=1)
    pool_stride: int = Field(default=2, ge=1)
    # The Transformer (`eegdec.encoders.TransformerEncoder`): patches of 10
    # time points (100 ms) over all channels, 4 pre-norm layers of width 128
    # with 4 attention heads.
    patch: int = Field(default=10, ge=1)
    width: int = Field(default=128, ge=1)
    depth: int = Field(default=4, ge=1)
    heads: int = Field(default=4, ge=1)
    # The name of a pretraining config (configs/pretrain/<name>.yaml) whose
    # trunk the Transformer starts from; None starts from random weights.
    pretrained: str | None = Field(default=None, pattern=r"^[A-Za-z0-9_-]+$")

    @model_validator(mode="after")
    def _settings_fit_the_encoder(self) -> Self:
        if self.encoder == "mlp" and self.hidden is None:
            raise ValueError("the mlp encoder needs hidden")
        if self.encoder != "mlp" and self.hidden is not None:
            raise ValueError(f"hidden is a setting of the mlp, not of {self.encoder}")
        fields = type(self).model_fields
        for owner, names in ENCODER_SETTINGS.items():
            stray = sorted(
                name for name in names if getattr(self, name) != fields[name].default
            )
            if self.encoder != owner and stray:
                raise ValueError(
                    f"{', '.join(stray)}: settings of {owner}, not of {self.encoder}"
                )
        return self


@dataclass(frozen=True)
class TrainingResult:
    """The epoch records of a run and the best of them by validation top-1."""

    history: list[dict[str, Any]]
    best: dict[str, Any]
    validation_concepts: tuple[str, ...]
    n_fit_images: int


def shuffle_fit_targets(
    image_vectors: FloatArray, fit_rows: IndexArray, seed: int
) -> FloatArray:
    """The vectors with the fitting rows' vectors permuted among themselves.

    The EEG of a fitting image is then paired with another image's vector, the
    same one for all its repetitions, so an encoder can still memorize the
    pairs but can learn nothing true about images. Its validation, scored
    against the real vectors, should fall to chance; if it does not, the
    validation leaks. Rows outside `fit_rows` keep their own vectors.
    """
    shuffled = image_vectors.copy()
    rng = np.random.default_rng([seed, 1])
    shuffled[fit_rows] = image_vectors[rng.permutation(fit_rows)]
    return shuffled


def make_optimizer(
    encoder: nn.Module, loss: ContrastiveLoss, config: ContrastiveConfig
) -> torch.optim.AdamW:
    """AdamW with weight decay on the weight matrices only.

    Biases and the temperature are not decayed, as in CLIP's training
    (OpenCLIP excludes biases, gains and the logit scale).
    """
    matrices = [p for p in encoder.parameters() if p.ndim >= 2]
    others = [p for p in encoder.parameters() if p.ndim < 2]
    return torch.optim.AdamW(
        [
            {"params": matrices, "weight_decay": config.weight_decay},
            {"params": [*others, *loss.parameters()], "weight_decay": 0.0},
        ],
        lr=config.learning_rate,
    )


@dataclass(frozen=True)
class Trunk:
    """A pretrained Transformer trunk and the concepts it never saw."""

    weights: dict[str, Tensor]
    settings: dict[str, int]  # the TRUNK_SETTINGS it was pretrained with
    unseen_concepts: frozenset[str]
    sha256: str


def read_trunk(path: Path) -> Trunk:
    """The trunk that `eegdec.pretrain` wrote to `path`."""
    if not path.is_file():
        raise ConfigError(
            [
                f"error: no pretrained trunk at {path}; pretrain it with "
                "`eegdec train pretrain`"
            ]
        )
    state = torch.load(path, map_location="cpu", weights_only=True)
    return Trunk(
        weights=state["weights"],
        settings=state["settings"],
        unseen_concepts=frozenset(state["unseen_concepts"]),
        sha256=sha256_file(path),
    )


def start_from_trunk(
    encoder: nn.Module,
    trunk: Trunk,
    config: ContrastiveConfig,
    held_out: Sequence[str],
) -> None:
    """Load a pretrained trunk into a freshly built Transformer.

    The trunk must have the config's shape, and its pretraining must never
    have seen a concept that this run holds out for validation; otherwise
    validation would score EEG the encoder had already learned from.
    """
    # The config's validator allows `pretrained` for the Transformer only.
    assert isinstance(encoder, TransformerEncoder)
    wanted = {name: getattr(config, name) for name in TRUNK_SETTINGS}
    if trunk.settings != wanted:
        raise ConfigError(
            [f"error: the trunk was pretrained as {trunk.settings}, not as {wanted}"]
        )
    seen = sorted(set(held_out) - trunk.unseen_concepts)
    if seen:
        raise ConfigError(
            [
                f"error: the trunk was pretrained on {len(seen)} of the concepts "
                "held out for validation; pretrain with the same seed and "
                "validation_concepts"
            ]
        )
    encoder.load_trunk(trunk.weights)


def train_contrastive(
    split: EEGSplit,
    image_vectors: FloatArray,
    config: ContrastiveConfig,
    *,
    run_dir: Path,
    device: torch.device,
    log: Callable[[str], None],
    after_checkpoint: Callable[[], None] | None = None,
    trunk_path: Path | None = None,
) -> TrainingResult:
    """Train the config's encoder on one participant's training partition.

    `image_vectors` holds the unit CLIP vector of every row of `split`. The
    run folder receives `last.pt` (everything needed to resume), `best.pt`
    (the encoder of the best epoch by validation top-1) and `history.json`.
    `after_checkpoint` runs once both are written, for example to commit a
    Modal Volume. A folder that already holds a run with the same settings is
    resumed; one with other settings is an error.

    A config with `pretrained` starts from the trunk at `trunk_path`, and the
    run records the trunk's SHA-256, so it never resumes from another trunk.
    """
    if len(image_vectors) != len(split.image_ids):
        raise ValueError(
            f"{len(image_vectors)} image vectors for {len(split.image_ids)} images"
        )
    if (config.pretrained is None) != (trunk_path is None):
        raise ValueError("a trunk_path is needed exactly when the config is pretrained")
    trunk = None if trunk_path is None else read_trunk(trunk_path)
    holdout = hold_out_concepts(
        split.image_ids,
        split.concepts,
        n_concepts=config.validation_concepts,
        seed=config.seed,
    )
    mean, scale = input_statistics(split.eeg[holdout.fit_rows])
    torch.manual_seed(config.seed)
    encoder = build_encoder(config, mean, scale, dim=image_vectors.shape[1])
    if trunk is not None:
        start_from_trunk(encoder, trunk, config, holdout.concepts)
        log(f"starting from the pretrained trunk {trunk_path}")
    encoder = encoder.to(device)
    trunk_sha256 = None if trunk is None else trunk.sha256
    loss = ContrastiveLoss().to(device)
    optimizer = make_optimizer(encoder, loss, config)
    settings = _settings(config)
    history: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None

    run_dir.mkdir(parents=True, exist_ok=True)
    last_path = run_dir / "last.pt"
    if last_path.is_file():
        state = torch.load(last_path, map_location=device, weights_only=True)
        if state["config"] != settings:
            raise ConfigError(
                [
                    f"error: {run_dir} holds a run with other settings; delete it "
                    "or give the changed config a new name"
                ]
            )
        if state.get("trunk") != trunk_sha256:
            raise ConfigError(
                [
                    f"error: {run_dir} was trained from another pretrained trunk; "
                    "delete it to train from this one"
                ]
            )
        encoder.load_state_dict(state["encoder"])
        loss.load_state_dict(state["loss"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best = state["best"]
        log(f"resuming after epoch {len(history)} of {config.epochs}")

    fit_vectors = image_vectors
    if config.shuffle_targets:
        fit_vectors = shuffle_fit_targets(image_vectors, holdout.fit_rows, config.seed)
    eeg = torch.from_numpy(split.eeg).to(device)
    targets = torch.from_numpy(fit_vectors).to(device)
    n_repetitions = split.eeg.shape[1]
    for epoch in range(len(history), config.epochs):
        started = time.perf_counter()
        rng = np.random.default_rng([config.seed, epoch])
        torch.manual_seed(int(rng.integers(2**62)))
        encoder.train()
        losses = []
        for rows, repetitions in trial_batches(
            holdout.fit_rows, n_repetitions, config.batch_size, rng
        ):
            row_index = torch.from_numpy(rows).to(device)
            repetition_index = torch.from_numpy(repetitions).to(device)
            value = loss(encoder(eeg[row_index, repetition_index]), targets[row_index])
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            optimizer.step()
            loss.clamp_()
            losses.append(value.detach())
        scores = validation_accuracy(
            encoder, split.eeg, image_vectors, holdout.draws, device=device
        )
        record = {
            "epoch": epoch + 1,
            "train_loss": float(torch.stack(losses).mean()),
            "top1": scores[1],
            "top5": scores[5],
            "temperature": loss.temperature(),
            "seconds": time.perf_counter() - started,
        }
        history.append(record)
        if best is None or record["top1"] > best["top1"]:
            best = record
            _save(
                {"encoder": encoder.state_dict(), "record": record, "config": settings},
                run_dir / "best.pt",
            )
        _save(
            {
                "encoder": encoder.state_dict(),
                "loss": loss.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "best": best,
                "config": settings,
                "trunk": trunk_sha256,
            },
            last_path,
        )
        _write_history(run_dir, settings, holdout, history, best, trunk_sha256)
        if after_checkpoint is not None:
            after_checkpoint()
        log(
            f"epoch {epoch + 1}/{config.epochs}: loss {record['train_loss']:.3f}, "
            f"validation top-1 {record['top1']:.1%}, top-5 {record['top5']:.1%}, "
            f"temperature {record['temperature']:.4f}, {record['seconds']:.0f} s"
        )
    assert best is not None
    return TrainingResult(
        history=history,
        best=best,
        validation_concepts=holdout.concepts,
        n_fit_images=len(holdout.fit_rows),
    )


def evaluate_run(
    run_dir: Path,
    split: EEGSplit,
    image_vectors: FloatArray,
    config: ContrastiveConfig,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Score a finished run's best encoder on `split` and write `test.json`.

    The run must have trained all its epochs with `config`'s settings. Only
    `best.pt` is read, the encoder that validation chose; the last epoch's
    encoder is never scored. Returns the report that `test.json` holds.
    """
    _check_vectors(split, image_vectors)
    encoder, checkpoint = load_best_encoder(
        run_dir, config, dim=image_vectors.shape[1], device=device
    )
    scores = retrieval_accuracy(encoder, split.eeg, image_vectors, device=device)
    n_way, n_repetitions = split.eeg.shape[:2]
    report = {
        "config": _settings(config),
        "checkpoint": checkpoint,
        "test": {
            "n_way": n_way,
            "repetitions_averaged": n_repetitions,
            "top1": scores[1],
            "top5": scores[5],
            "chance_top1": 1 / n_way,
            "chance_top5": 5 / n_way,
        },
    }
    (run_dir / TEST_REPORT).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def repetition_curve_run(
    run_dir: Path,
    split: EEGSplit,
    image_vectors: FloatArray,
    config: ContrastiveConfig,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Describe a finished run's best encoder on `split` and write `repetitions.json`.

    The curve scores the encoder with 1, 2, 5, ... repetitions averaged per
    query, up to all of them (`REPETITION_COUNTS`), and the report keeps each
    image's rank with all repetitions averaged, for paired comparisons between
    runs. Its last point repeats the test score; nothing is chosen on it.
    """
    _check_vectors(split, image_vectors)
    encoder, checkpoint = load_best_encoder(
        run_dir, config, dim=image_vectors.shape[1], device=device
    )
    n_way, n_repetitions = split.eeg.shape[:2]
    counts = sorted(
        {c for c in REPETITION_COUNTS if c < n_repetitions} | {n_repetitions}
    )
    curve = repetition_curve(
        encoder,
        split.eeg,
        image_vectors,
        counts=counts,
        rng=np.random.default_rng([config.seed, 2]),
        device=device,
    )
    encoder.eval()
    with torch.no_grad():
        queries = encoder(torch.from_numpy(split.eeg.mean(axis=1)).to(device))
        ranks = retrieval_ranks(queries, torch.from_numpy(image_vectors).to(device))
    report = {
        "config": _settings(config),
        "checkpoint": checkpoint,
        "n_way": n_way,
        "chance_top1": 1 / n_way,
        "chance_top5": 5 / n_way,
        "curve": curve,
        "image_ids": list(split.image_ids),
        "ranks": [int(rank) for rank in ranks.cpu()],
    }
    (run_dir / CURVE_REPORT).write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    return report


def build_encoder(
    config: ContrastiveConfig, mean: Tensor, scale: Tensor, *, dim: int
) -> nn.Module:
    """The encoder a config describes, for EEG shaped like `mean`."""
    if config.encoder == "tsconv":
        return TSConvEncoder(
            mean,
            scale,
            dim=dim,
            dropout=config.dropout,
            filters=config.filters,
            temporal_kernel=config.temporal_kernel,
            pool=config.pool,
            pool_stride=config.pool_stride,
        )
    if config.encoder == "transformer":
        return TransformerEncoder(
            mean,
            scale,
            dim=dim,
            dropout=config.dropout,
            patch=config.patch,
            width=config.width,
            depth=config.depth,
            heads=config.heads,
        )
    assert config.hidden is not None  # the config's validator ensures it
    return MLPEncoder(
        mean, scale, hidden=config.hidden, dim=dim, dropout=config.dropout
    )


def load_best_encoder(
    run_dir: Path, config: ContrastiveConfig, *, dim: int, device: torch.device
) -> tuple[nn.Module, dict[str, Any]]:
    """A finished run's best encoder, and a record of its checkpoint.

    The run must have trained all its epochs with `config`'s settings. Only
    `best.pt`, the encoder that validation chose, is read.
    """
    history_path = run_dir / "history.json"
    best_path = run_dir / "best.pt"
    if not (history_path.is_file() and best_path.is_file()):
        raise ConfigError(
            [
                f"error: no trained run in {run_dir}; "
                "train it with `eegdec train contrastive`"
            ]
        )
    state = torch.load(best_path, map_location=device, weights_only=True)
    if state["config"] != _settings(config):
        raise ConfigError(
            [
                f"error: {run_dir} holds a run with other settings; score it "
                "with the config it was trained with"
            ]
        )
    done = len(json.loads(history_path.read_text(encoding="utf-8"))["epochs"])
    if done < config.epochs:
        raise ConfigError(
            [
                f"error: the run in {run_dir} stopped after epoch {done} of "
                f"{config.epochs}; finish it with `eegdec train contrastive`"
            ]
        )
    weights = state["encoder"]
    encoder = build_encoder(config, weights["mean"], weights["scale"], dim=dim)
    encoder.load_state_dict(weights)
    record = state["record"]
    checkpoint = {
        "file": best_path.name,
        "sha256": sha256_file(best_path),
        "epoch": record["epoch"],
        "validation_top1": record["top1"],
        "validation_top5": record["top5"],
    }
    return encoder.to(device).eval(), checkpoint


def _check_vectors(split: EEGSplit, image_vectors: FloatArray) -> None:
    if len(image_vectors) != len(split.image_ids):
        raise ValueError(
            f"{len(image_vectors)} image vectors for {len(split.image_ids)} images"
        )


def _settings(config: ContrastiveConfig) -> dict[str, Any]:
    """The settings a run records, leaving out those at their defaults.

    A run written before a setting existed thus still resumes.
    """
    return config.model_dump(mode="json", exclude_defaults=True)


def _save(state: dict[str, Any], path: Path) -> None:
    """Write a checkpoint whole or not at all."""
    partial = path.with_suffix(".partial")
    torch.save(state, partial)
    partial.replace(path)


def _write_history(
    run_dir: Path,
    settings: dict[str, Any],
    holdout: ConceptHoldout,
    history: list[dict[str, Any]],
    best: dict[str, Any],
    trunk_sha256: str | None,
) -> None:
    n_way = len(holdout.concepts)
    report: dict[str, Any] = {
        "config": settings,
        "validation": {
            "n_way": n_way,
            "draws": len(holdout.draws),
            "chance_top1": 1 / n_way,
            "chance_top5": 5 / n_way,
            "concepts": list(holdout.concepts),
        },
        "n_fit_images": len(holdout.fit_rows),
        "best": best,
        "epochs": history,
    }
    if trunk_sha256 is not None:
        report["pretrained_trunk_sha256"] = trunk_sha256
    (run_dir / "history.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
