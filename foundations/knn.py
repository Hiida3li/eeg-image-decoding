"""k-nearest-neighbor classification in plain NumPy.

Rows are examples and columns are features. Distances between all pairs come
from matrix products rather than loops; for squared L2 distance,
|a - b|^2 = |a|^2 + |b|^2 - 2 a.b.

Before any distance is computed, the mean pattern of the fitting examples is
subtracted from every example. L2 distances do not change, but correlation
distances do: a response shared by all examples (here, the 5 Hz response to
the image stream) would otherwise make every pair look alike (Guggenmos et al.,
2018, NeuroImage 173:434). The mean comes from the fitting examples only, so
nothing about the queries leaks into the model.
"""

from dataclasses import dataclass
from typing import Literal, Self

import numpy as np
import numpy.typing as npt

Distance = Literal["l2", "correlation"]
FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]


def squared_l2(queries: FloatArray, references: FloatArray) -> FloatArray:
    """Squared Euclidean distance between every query and every reference."""
    query_norms = np.sum(queries**2, axis=1)[:, None]
    reference_norms = np.sum(references**2, axis=1)[None, :]
    distances = query_norms + reference_norms - 2.0 * queries @ references.T
    # Rounding can leave tiny negative values where the true distance is 0.
    return np.maximum(distances, 0.0)


def correlation_distance(queries: FloatArray, references: FloatArray) -> FloatArray:
    """One minus the Pearson correlation across features, for every pair."""
    return 1.0 - _standardize_rows(queries) @ _standardize_rows(references).T


@dataclass(frozen=True)
class KNearestNeighbors:
    """Fitting examples kept for voting, centered on their mean pattern."""

    k: int
    distance: Distance
    mean_pattern: FloatArray
    references: FloatArray
    labels: IndexArray

    @classmethod
    def fit(
        cls,
        features: npt.ArrayLike,
        labels: npt.ArrayLike,
        *,
        k: int,
        distance: Distance,
    ) -> Self:
        """Store the fitting examples; `labels` are concept indices from 0."""
        x = _as_matrix(features)
        y = np.asarray(labels, dtype=np.intp)
        if y.shape != (x.shape[0],):
            raise ValueError(f"{x.shape[0]} examples but labels of shape {y.shape}")
        if y.size and y.min() < 0:
            raise ValueError("labels must be non-negative")
        if not 1 <= k <= x.shape[0]:
            raise ValueError(f"k must be between 1 and {x.shape[0]}, got {k}")
        mean_pattern = x.mean(axis=0)
        return cls(
            k=k,
            distance=distance,
            mean_pattern=mean_pattern,
            references=x - mean_pattern,
            labels=y,
        )

    def distances(self, queries: npt.ArrayLike) -> FloatArray:
        """Distance from every query to every fitting example."""
        x = _as_matrix(queries)
        if x.shape[1] != self.references.shape[1]:
            raise ValueError(
                f"queries have {x.shape[1]} features, "
                f"the fitting examples {self.references.shape[1]}"
            )
        centered = x - self.mean_pattern
        if self.distance == "l2":
            return squared_l2(centered, self.references)
        return correlation_distance(centered, self.references)

    def predict(self, queries: npt.ArrayLike) -> IndexArray:
        """Majority label of the k nearest fitting examples.

        A tie goes to the tied label whose example is nearest. Equal distances
        are ordered by fitting row, so predictions are deterministic.
        """
        nearest = np.argsort(self.distances(queries), axis=1, kind="stable")
        neighbor_labels = self.labels[nearest[:, : self.k]]
        rows = np.arange(neighbor_labels.shape[0])[:, None]
        votes = np.zeros((neighbor_labels.shape[0], self.labels.max() + 1))
        np.add.at(votes, (rows, neighbor_labels), 1)
        # Walking the neighbors from nearest, the first one whose label has the
        # most votes decides.
        is_winner = votes[rows, neighbor_labels] == votes.max(axis=1, keepdims=True)
        first_winner = np.argmax(is_winner, axis=1)
        return neighbor_labels[np.arange(neighbor_labels.shape[0]), first_winner]


def _as_matrix(values: npt.ArrayLike) -> FloatArray:
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError(f"expected examples x features, got shape {matrix.shape}")
    return matrix


def _standardize_rows(x: FloatArray) -> FloatArray:
    centered = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError(
            "correlation distance is undefined for an example with no variance"
        )
    standardized: FloatArray = centered / norms
    return standardized
