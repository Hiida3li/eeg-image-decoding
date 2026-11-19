"""Tests for the NumPy k-nearest-neighbor classifier."""

import numpy as np
import numpy.typing as npt
import pytest

from foundations.knn import (
    Distance,
    KNearestNeighbors,
    correlation_distance,
    squared_l2,
)

FloatArray = npt.NDArray[np.float64]


def clustered(
    seed: int, n_per_class: int, shared: float = 0.0
) -> tuple[FloatArray, npt.NDArray[np.intp]]:
    """Three classes of 20 features around random centers, plus a shared pattern.

    The shared pattern is the same for every example, like the response to the
    image stream that every EEG epoch contains; `shared` sets its size.
    """
    centers = np.random.default_rng(100).standard_normal((3, 20))
    pattern = np.random.default_rng(101).standard_normal(20)
    labels = np.repeat(np.arange(3), n_per_class)
    noise = 0.5 * np.random.default_rng(seed).standard_normal((labels.size, 20))
    return centers[labels] + noise + shared * pattern, labels


def test_squared_l2_matches_a_loop() -> None:
    rng = np.random.default_rng(0)
    queries, references = rng.standard_normal((5, 7)), rng.standard_normal((4, 7))
    expected = np.array([[np.sum((q - r) ** 2) for r in references] for q in queries])
    np.testing.assert_allclose(squared_l2(queries, references), expected)
    # Rounding must never make a distance negative.
    to_self = squared_l2(references, references)
    assert np.all(to_self >= 0)
    np.testing.assert_allclose(to_self.diagonal(), 0, atol=1e-12)


def test_correlation_distance_matches_a_loop() -> None:
    rng = np.random.default_rng(1)
    queries, references = rng.standard_normal((5, 7)), rng.standard_normal((4, 7))
    expected = np.array(
        [[1 - np.corrcoef(q, r)[0, 1] for r in references] for q in queries]
    )
    np.testing.assert_allclose(correlation_distance(queries, references), expected)


def test_correlation_distance_rejects_constant_examples() -> None:
    with pytest.raises(ValueError, match="no variance"):
        correlation_distance(np.ones((1, 4)), np.eye(4))


@pytest.mark.parametrize("distance", ["l2", "correlation"])
def test_separated_classes_are_recognized(distance: Distance) -> None:
    features, labels = clustered(seed=0, n_per_class=10)
    queries, truth = clustered(seed=1, n_per_class=10)
    model = KNearestNeighbors.fit(features, labels, k=5, distance=distance)
    assert np.mean(model.predict(queries) == truth) > 0.9


def test_more_neighbors_can_outvote_the_nearest() -> None:
    # On a line: the example nearest to 0 has label 0, the next two label 1.
    features = [[-1.0], [1.05], [1.1], [-5.0]]
    labels = [0, 1, 1, 0]
    one = KNearestNeighbors.fit(features, labels, k=1, distance="l2")
    three = KNearestNeighbors.fit(features, labels, k=3, distance="l2")
    assert one.predict([[0.0]]).tolist() == [0]
    assert three.predict([[0.0]]).tolist() == [1]


@pytest.mark.parametrize(("near", "far"), [(0, 1), (1, 0)])
def test_a_tie_goes_to_the_nearest_label(near: int, far: int) -> None:
    features = [[1.0, 0.0], [3.0, 0.0], [-10.0, 0.0]]
    model = KNearestNeighbors.fit(features, [near, far, 2], k=2, distance="l2")
    assert model.predict([[0.0, 0.0]]).tolist() == [near]


def test_equal_distances_are_ordered_by_fitting_row() -> None:
    model = KNearestNeighbors.fit(
        [[1.0, 0.0], [-1.0, 0.0], [5.0, 5.0]], [1, 0, 1], k=1, distance="l2"
    )
    assert model.predict([[0.0, 0.0]]).tolist() == [1]


def test_a_shared_pattern_does_not_change_correlation_neighbors() -> None:
    features, labels = clustered(seed=0, n_per_class=10)
    queries, truth = clustered(seed=1, n_per_class=10)
    shared_features, _ = clustered(seed=0, n_per_class=10, shared=20.0)
    shared_queries, _ = clustered(seed=1, n_per_class=10, shared=20.0)

    plain = KNearestNeighbors.fit(features, labels, k=5, distance="correlation")
    shared = KNearestNeighbors.fit(shared_features, labels, k=5, distance="correlation")
    np.testing.assert_array_equal(
        shared.predict(shared_queries), plain.predict(queries)
    )
    assert np.mean(shared.predict(shared_queries) == truth) > 0.9


@pytest.mark.parametrize("distance", ["l2", "correlation"])
def test_a_prediction_does_not_depend_on_the_other_queries(
    distance: Distance,
) -> None:
    features, labels = clustered(seed=0, n_per_class=10, shared=5.0)
    queries, _ = clustered(seed=1, n_per_class=10, shared=5.0)
    model = KNearestNeighbors.fit(features, labels, k=5, distance=distance)
    one_at_a_time = [model.predict(queries[i : i + 1])[0] for i in range(30)]
    assert model.predict(queries).tolist() == one_at_a_time
    np.testing.assert_allclose(
        model.distances(queries[:1]), model.distances(queries)[:1]
    )


def test_the_mean_pattern_comes_from_the_fitting_examples() -> None:
    features, labels = clustered(seed=0, n_per_class=10)
    model = KNearestNeighbors.fit(features, labels, k=1, distance="l2")
    np.testing.assert_allclose(model.mean_pattern, features.mean(axis=0))
    np.testing.assert_allclose(model.references.mean(axis=0), 0, atol=1e-12)


@pytest.mark.parametrize(
    ("features", "labels", "k", "message"),
    [
        ([[0.0], [1.0]], [0, 1], 3, "k must be between 1 and 2, got 3"),
        ([[0.0], [1.0]], [0, 1], 0, "k must be between 1 and 2, got 0"),
        ([[0.0], [1.0]], [0], 1, r"2 examples but labels of shape \(1,\)"),
        ([[0.0], [1.0]], [0, -1], 1, "labels must be non-negative"),
        ([0.0, 1.0], [0, 1], 1, r"expected examples x features, got shape \(2,\)"),
    ],
)
def test_fit_rejects_bad_input(
    features: list[float], labels: list[int], k: int, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        KNearestNeighbors.fit(features, labels, k=k, distance="l2")


def test_queries_need_the_fitting_feature_count() -> None:
    model = KNearestNeighbors.fit([[0.0, 1.0]], [0], k=1, distance="l2")
    with pytest.raises(ValueError, match="queries have 3 features"):
        model.predict([[0.0, 1.0, 2.0]])
