"""Features for the NumPy baselines: repetition averaging, windows and PCA.

Every transform that learns statistics (standardization, PCA) learns them from
fitting examples alone and is then applied unchanged to other examples, so
nothing about validation examples leaks into the model.
"""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import numpy.typing as npt

FeatureKind = Literal["raw", "windows", "pca"]
FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]


def pseudo_trials(eeg: npt.ArrayLike, k: int) -> tuple[FloatArray, IndexArray]:
    """Average each image's repetitions in groups of `k`.

    `eeg` is images x repetitions x channels x times. Consecutive groups of `k`
    repetitions are averaged into one example each; the official preprocessing
    already shuffled the order of repetitions, so consecutive groups are random
    groups. Returns the examples and, for each, the index of its image, which
    keeps every example of one image together when data are split.
    """
    data = np.asarray(eeg, dtype=np.float64)
    if data.ndim != 4:
        raise ValueError(
            f"expected images x repetitions x channels x times, got shape {data.shape}"
        )
    n_images, n_repetitions = data.shape[:2]
    if k < 1 or n_repetitions % k:
        raise ValueError(f"k must divide the {n_repetitions} repetitions, got {k}")
    groups = n_repetitions // k
    averaged = data.reshape(n_images, groups, k, *data.shape[2:]).mean(axis=2)
    examples = averaged.reshape(n_images * groups, *data.shape[2:])
    return examples, np.repeat(np.arange(n_images), groups)


def window_means(signals: FloatArray, samples_per_window: int) -> FloatArray:
    """Average consecutive, non-overlapping windows of time points.

    `signals` is examples x channels x times; the window must divide the
    number of time points, so no samples are dropped at the end.
    """
    n_times = signals.shape[-1]
    if samples_per_window < 1 or n_times % samples_per_window:
        raise ValueError(
            f"samples_per_window must divide the {n_times} time points, "
            f"got {samples_per_window}"
        )
    shape = (*signals.shape[:-1], n_times // samples_per_window, samples_per_window)
    means: FloatArray = signals.reshape(shape).mean(axis=-1)
    return means


@dataclass(frozen=True)
class Standardizer:
    """Per-feature mean and scale learned from the fitting examples."""

    mean: FloatArray
    scale: FloatArray

    @classmethod
    def fit(cls, features: FloatArray) -> Self:
        """Learn the mean and standard deviation of every feature."""
        scale = features.std(axis=0)
        # A constant feature carries no information; a scale of 1 maps it to 0
        # instead of dividing by zero.
        return cls(mean=features.mean(axis=0), scale=np.where(scale > 0, scale, 1.0))

    def transform(self, features: FloatArray) -> FloatArray:
        """Center and scale with the fitted statistics."""
        standardized: FloatArray = (features - self.mean) / self.scale
        return standardized


@dataclass(frozen=True)
class PCA:
    """Principal components of the fitting examples, by singular value decomposition."""

    mean: FloatArray  # features
    components: FloatArray  # components x features, orthonormal rows
    explained_variance: FloatArray  # components, in decreasing order

    @classmethod
    def fit(cls, features: FloatArray, n_components: int) -> Self:
        """Keep the `n_components` directions of largest variance."""
        n_examples, n_features = features.shape
        if not 1 <= n_components <= min(n_examples, n_features):
            raise ValueError(
                f"n_components must be between 1 and {min(n_examples, n_features)}, "
                f"got {n_components}"
            )
        mean = features.mean(axis=0)
        _, singular_values, vt = np.linalg.svd(features - mean, full_matrices=False)
        components = vt[:n_components]
        # The sign of each component is arbitrary and may differ between linear
        # algebra libraries; making its largest loading positive fixes it.
        largest = np.argmax(np.abs(components), axis=1)
        signs = np.sign(components[np.arange(n_components), largest])
        return cls(
            mean=mean,
            components=components * signs[:, None],
            explained_variance=singular_values[:n_components] ** 2 / (n_examples - 1),
        )

    def transform(self, features: FloatArray) -> FloatArray:
        """Coordinates of each example along the components."""
        projected: FloatArray = (features - self.mean) @ self.components.T
        return projected

    def inverse_transform(self, projected: FloatArray) -> FloatArray:
        """Examples rebuilt from their coordinates."""
        rebuilt: FloatArray = projected @ self.components + self.mean
        return rebuilt


@dataclass(frozen=True)
class FeaturePipeline:
    """Signals to feature vectors, with every statistic from the fitting examples.

    raw: the flattened signal; windows: flattened window means; pca: the
    flattened signal projected on its principal components. Features are
    standardized before PCA, so no channel or time point dominates by scale.
    """

    kind: FeatureKind
    samples_per_window: int
    standardizer: Standardizer
    pca: PCA | None

    @classmethod
    def fit(
        cls,
        signals: FloatArray,
        *,
        kind: FeatureKind,
        samples_per_window: int = 5,
        n_components: int | None = None,
    ) -> Self:
        """Learn the pipeline's statistics from the fitting examples."""
        if (kind == "pca") != (n_components is not None):
            raise ValueError("n_components is required for pca and only for pca")
        flat = _flatten(signals, kind, samples_per_window)
        standardizer = Standardizer.fit(flat)
        pca = None
        if n_components is not None:
            pca = PCA.fit(standardizer.transform(flat), n_components)
        return cls(
            kind=kind,
            samples_per_window=samples_per_window,
            standardizer=standardizer,
            pca=pca,
        )

    def transform(self, signals: FloatArray) -> FloatArray:
        """Feature vectors for any examples, fitting or validation."""
        features = self.standardizer.transform(
            _flatten(signals, self.kind, self.samples_per_window)
        )
        return features if self.pca is None else self.pca.transform(features)


def _flatten(
    signals: FloatArray, kind: FeatureKind, samples_per_window: int
) -> FloatArray:
    if signals.ndim != 3:
        raise ValueError(
            f"expected examples x channels x times, got shape {signals.shape}"
        )
    if kind == "windows":
        signals = window_means(signals, samples_per_window)
    return signals.reshape(signals.shape[0], -1)
