"""Evoked responses and how their reliability grows with averaging.

These summaries check that the data carry a stimulus-locked response before
any decoding: the evoked response should peak over posterior channels about
100 ms after image onset, and image-specific responses should become more
reliable as more repetitions are averaged, which is why decoders average
repetitions. All functions take EEG shaped images x repetitions x channels x
times and are pure.
"""

from collections.abc import Sequence
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.floating[Any]]


class Evoked(NamedTuple):
    """Mean response over images and repetitions, with its standard error."""

    mean: npt.NDArray[np.float64]  # channels x times
    sem: npt.NDArray[np.float64]  # standard error across images


def evoked_response(eeg: FloatArray) -> Evoked:
    """Average over repetitions, then over images.

    The standard error is taken across the per-image averages, because images
    are the independent samples; repetitions of one image are not.
    """
    per_image = eeg.mean(axis=1, dtype=np.float64)
    n_images = per_image.shape[0]
    if n_images < 2:
        raise ValueError("the standard error needs at least 2 images")
    return Evoked(
        mean=per_image.mean(axis=0),
        sem=per_image.std(axis=0, ddof=1) / np.sqrt(n_images),
    )


def peak_latency(
    times_s: FloatArray, signal: FloatArray, window_s: tuple[float, float]
) -> float:
    """Time of the largest absolute deflection of `signal` inside the window.

    The absolute value is used because the polarity of an evoked component
    depends on the reference and on whitening.
    """
    inside = (times_s >= window_s[0]) & (times_s <= window_s[1])
    if not inside.any():
        raise ValueError(f"no time points inside the window {window_s} s")
    index = int(np.argmax(np.abs(np.where(inside, signal, 0.0))))
    return float(times_s[index])


def split_half_reliability(
    eeg: FloatArray,
    n_averaged: Sequence[int],
    *,
    seed: int,
    n_splits: int = 10,
) -> npt.NDArray[np.float64]:
    """Reliability of image-specific responses when averaging k repetitions.

    For each split, the repetitions are shuffled and divided into two disjoint
    halves. For each k in `n_averaged`, the first k repetitions of each half
    are averaged per image, and the two averages are correlated across images,
    separately for every channel and time point. The result is the mean
    correlation, averaged over splits: one value per k.

    Shuffles come from a generator seeded with `seed` alone, so results never
    depend on global random state.
    """
    n_repetitions = eeg.shape[1]
    too_many = [k for k in n_averaged if k < 1 or 2 * k > n_repetitions]
    if too_many:
        raise ValueError(
            f"cannot average {too_many} repetitions in each of two disjoint "
            f"halves of {n_repetitions} repetitions"
        )
    rng = np.random.default_rng(seed)
    reliability = np.zeros((n_splits, len(n_averaged)))
    for split in range(n_splits):
        order = rng.permutation(n_repetitions)
        first, second = order[: n_repetitions // 2], order[n_repetitions // 2 :]
        for column, k in enumerate(n_averaged):
            a = eeg[:, first[:k]].mean(axis=1, dtype=np.float64)
            b = eeg[:, second[:k]].mean(axis=1, dtype=np.float64)
            reliability[split, column] = _mean_correlation_across_images(a, b)
    result: npt.NDArray[np.float64] = reliability.mean(axis=0)
    return result


def _mean_correlation_across_images(
    a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]
) -> float:
    """Pearson correlation across images (axis 0), averaged over features."""
    a = a - a.mean(axis=0)
    b = b - b.mean(axis=0)
    numerator = (a * b).sum(axis=0)
    denominator = np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0))
    valid = denominator > 0
    if not valid.any():
        raise ValueError("every feature is constant across images")
    return float((numerator[valid] / denominator[valid]).mean())
