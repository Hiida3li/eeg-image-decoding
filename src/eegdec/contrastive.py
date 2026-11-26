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
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from torch import Tensor, nn

from eegdec.data.splits import hash_key, select

FloatArray = npt.NDArray[np.float32]
IndexArray = npt.NDArray[np.intp]

INITIAL_TEMPERATURE = 0.07  # CLIP's starting value
MAX_LOGIT_SCALE = 100.0  # CLIP never scales cosine similarities beyond this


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
    if queries.shape != candidates.shape:
        raise ValueError(
            f"{tuple(queries.shape)} queries for {tuple(candidates.shape)} candidates"
        )
    similarity = queries @ candidates.T
    right = similarity.diagonal()
    # Rank 0 is best: the number of other candidates scoring at least as high.
    ranks = (similarity >= right[:, None]).sum(dim=1) - 1
    return {k: float((ranks < k).float().mean()) for k in ks}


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
