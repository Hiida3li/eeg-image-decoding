"""Encoders across participants: transfer and pooled training.

Every other result in this project trains and tests an encoder on one
participant. Two questions go across participants:

- Transfer: does an encoder trained on one participant decode another's test
  EEG? It is scored as it was trained, and again after its input
  standardization is replaced by the other participant's own: the mean and
  spread of their training EEG at every channel and time point. That uses no
  image and no pairing, only unlabeled EEG of the new participant.
- Pooling: does training one encoder on several participants' trials help
  any of them? The participants saw the same training images, so one
  participant's trials join another's as further repetitions of the same
  images, after each participant's EEG is standardized by its own statistics.
  An image then still never appears twice in a batch.

All statistics come from the images a run fits on, never from its validation
concepts or from the test partition.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import torch
from torch import Tensor, nn

from eegdec.contrastive import hold_out_concepts, input_statistics
from eegdec.data.things_eeg2 import EEGSplit
from eegdec.reconstruct import decode, identification

FloatArray = npt.NDArray[np.float32]
Statistics = tuple[Tensor, Tensor]  # mean and scale, each channels x times


def subject_name(subject: int) -> str:
    """A participant's folder name: 8 gives "sub-08"."""
    return f"sub-{subject:02d}"


def pooled_name(subjects: Sequence[int]) -> str:
    """The run folder of an encoder trained on several participants."""
    return "_".join(subject_name(subject) for subject in sorted(subjects))


def fit_statistics(split: EEGSplit, *, n_concepts: int, seed: int) -> Statistics:
    """Mean and spread of a participant's training EEG, per channel and time.

    Only the images a run with these settings fits on are read, as when an
    encoder is trained, so no validation trial shapes the standardization.
    """
    holdout = hold_out_concepts(
        split.image_ids, split.concepts, n_concepts=n_concepts, seed=seed
    )
    return input_statistics(split.eeg[holdout.fit_rows])


def standardize(eeg: FloatArray, statistics: Statistics) -> FloatArray:
    """EEG with every channel and time point shifted and scaled."""
    mean, scale = statistics
    standardized: FloatArray = ((eeg - mean.numpy()) / scale.numpy()).astype(np.float32)
    return standardized


def use_statistics(encoder: nn.Module, statistics: Statistics) -> None:
    """Replace an encoder's input standardization, in place."""
    mean, scale = statistics
    with torch.no_grad():
        encoder.get_buffer("mean").copy_(mean)
        encoder.get_buffer("scale").copy_(scale)


def pool(splits: Sequence[EEGSplit], statistics: Sequence[Statistics]) -> EEGSplit:
    """One training partition from participants who saw the same images.

    Each participant's EEG is standardized by its own statistics, and its
    trials become further repetitions of the same rows: with two participants
    of 4 repetitions each, every image has 8.
    """
    if len(splits) < 2 or len(splits) != len(statistics):
        raise ValueError(
            f"{len(splits)} participants and {len(statistics)} sets of statistics; "
            "pooling needs at least two participants and one set for each"
        )
    first = splits[0]
    for split in splits[1:]:
        same = (
            split.image_ids == first.image_ids
            and split.concepts == first.concepts
            and split.channels == first.channels
            and np.array_equal(split.times_s, first.times_s)
        )
        if not same:
            raise ValueError(
                "participants must share images, channels and times, in the "
                "same order, to be pooled"
            )
    eeg = np.concatenate(
        [
            standardize(split.eeg, own)
            for split, own in zip(splits, statistics, strict=True)
        ],
        axis=1,
    )
    return EEGSplit(
        eeg=eeg,
        image_ids=first.image_ids,
        concepts=first.concepts,
        channels=first.channels,
        times_s=first.times_s,
    )


def transfer_scores(
    encoder: nn.Module,
    split: EEGSplit,
    image_vectors: FloatArray,
    own: Statistics,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Score one participant's encoder on another participant's test EEG.

    `as_trained` leaves the encoder as it is; `own_statistics` first replaces
    its input standardization by `own`, the test participant's statistics.
    The encoder is changed in place. Each score identifies every test image
    from its EEG averaged over all repetitions.
    """
    as_trained = identification(
        decode(encoder, split.eeg, device=device), image_vectors
    )
    use_statistics(encoder, own)
    adapted = identification(decode(encoder, split.eeg, device=device), image_vectors)
    return {"as_trained": as_trained, "own_statistics": adapted}


def pooled_scores(
    encoder: nn.Module,
    split: EEGSplit,
    image_vectors: FloatArray,
    own: Statistics,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Score a pooled encoder on one participant's test EEG.

    The test EEG is standardized by `own`, the participant's training
    statistics, exactly as their training EEG was before it was pooled.
    """
    decoded = decode(encoder, standardize(split.eeg, own), device=device)
    return identification(decoded, image_vectors)


def write_report(path: Path, report: dict[str, Any]) -> Path:
    """Write a report as JSON, creating its folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path
