"""Tests for repetition averaging, window means, standardization and PCA."""

import numpy as np
import numpy.typing as npt
import pytest

from foundations.features import (
    PCA,
    FeatureKind,
    FeaturePipeline,
    Standardizer,
    pseudo_trials,
    window_means,
)

FloatArray = npt.NDArray[np.float64]


def eeg(seed: int = 0) -> FloatArray:
    """6 images x 4 repetitions x 3 channels x 10 time points."""
    return np.random.default_rng(seed).standard_normal((6, 4, 3, 10))


def signals(seed: int, n: int = 30) -> FloatArray:
    """`n` examples x 3 channels x 10 time points with unequal channel scales."""
    scale = np.array([1.0, 5.0, 0.2])[:, None]
    return scale * np.random.default_rng(seed).standard_normal((n, 3, 10)) + 2.0


@pytest.mark.parametrize("k", [1, 2, 4])
def test_pseudo_trials_average_groups_of_repetitions(k: int) -> None:
    data = eeg()
    examples, images = pseudo_trials(data, k)
    groups = 4 // k
    assert examples.shape == (6 * groups, 3, 10)
    np.testing.assert_array_equal(images, np.repeat(np.arange(6), groups))
    for image in range(6):
        for group in range(groups):
            expected = data[image, group * k : (group + 1) * k].mean(axis=0)
            np.testing.assert_allclose(examples[image * groups + group], expected)


@pytest.mark.parametrize("k", [0, 3, 5])
def test_pseudo_trials_need_a_divisor_of_the_repetitions(k: int) -> None:
    with pytest.raises(ValueError, match=f"k must divide the 4 repetitions, got {k}"):
        pseudo_trials(eeg(), k)


def test_pseudo_trials_need_four_dimensions() -> None:
    with pytest.raises(ValueError, match=r"got shape \(4, 3, 10\)"):
        pseudo_trials(eeg()[0], 1)


def test_window_means_average_consecutive_time_points() -> None:
    data = signals(0)
    means = window_means(data, 5)
    assert means.shape == (30, 3, 2)
    np.testing.assert_allclose(means[..., 0], data[..., :5].mean(axis=-1))
    np.testing.assert_allclose(means[..., 1], data[..., 5:].mean(axis=-1))
    np.testing.assert_array_equal(window_means(data, 1), data)


def test_window_means_need_a_divisor_of_the_time_points() -> None:
    with pytest.raises(ValueError, match="must divide the 10 time points, got 3"):
        window_means(signals(0), 3)


def test_standardizer_uses_the_fitting_statistics() -> None:
    fit = signals(0).reshape(30, -1)
    other = signals(1).reshape(30, -1)
    standardizer = Standardizer.fit(fit)
    np.testing.assert_allclose(standardizer.transform(fit).mean(axis=0), 0, atol=1e-12)
    np.testing.assert_allclose(standardizer.transform(fit).std(axis=0), 1)
    np.testing.assert_allclose(
        standardizer.transform(other), (other - fit.mean(0)) / fit.std(0)
    )


def test_a_constant_feature_maps_to_zero() -> None:
    fit = np.column_stack([np.arange(5.0), np.full(5, 3.0)])
    transformed = Standardizer.fit(fit).transform(fit)
    np.testing.assert_array_equal(transformed[:, 1], 0)


def test_pca_with_all_components_rebuilds_the_data() -> None:
    data = signals(0).reshape(30, -1)
    pca = PCA.fit(data, n_components=30)
    np.testing.assert_allclose(pca.inverse_transform(pca.transform(data)), data)
    np.testing.assert_allclose(
        pca.components @ pca.components.T, np.eye(30), atol=1e-10
    )


def test_pca_orders_components_by_variance() -> None:
    data = signals(0).reshape(30, -1)
    pca = PCA.fit(data, n_components=10)
    assert np.all(np.diff(pca.explained_variance) <= 0)
    projected = pca.transform(data)
    np.testing.assert_allclose(projected.var(axis=0, ddof=1), pca.explained_variance)
    total = PCA.fit(data, n_components=30).explained_variance.sum()
    np.testing.assert_allclose(total, data.var(axis=0, ddof=1).sum())


def test_pca_signs_are_fixed() -> None:
    data = signals(0).reshape(30, -1)
    pca = PCA.fit(data, n_components=5)
    largest = np.argmax(np.abs(pca.components), axis=1)
    assert np.all(pca.components[np.arange(5), largest] > 0)
    flipped = PCA.fit(-data, n_components=5)
    np.testing.assert_allclose(np.abs(flipped.components), np.abs(pca.components))


def test_pca_rejects_too_many_components() -> None:
    with pytest.raises(ValueError, match="between 1 and 30, got 31"):
        PCA.fit(signals(0).reshape(30, -1), n_components=31)


@pytest.mark.parametrize(
    ("kind", "n_components", "width"),
    [("raw", None, 30), ("windows", None, 6), ("pca", 4, 4)],
)
def test_pipeline_learns_only_from_fitting_examples(
    kind: FeatureKind, n_components: int | None, width: int
) -> None:
    fit, validation = signals(0), signals(1, n=8)
    pipeline = FeaturePipeline.fit(
        fit, kind=kind, samples_per_window=5, n_components=n_components
    )
    features = pipeline.transform(validation)
    assert features.shape == (8, width)
    # Each example's features depend on that example alone.
    one_at_a_time = np.vstack(
        [pipeline.transform(validation[i : i + 1]) for i in range(8)]
    )
    np.testing.assert_allclose(features, one_at_a_time)
    # Fitting examples come out centered: the statistics are theirs.
    np.testing.assert_allclose(pipeline.transform(fit).mean(axis=0), 0, atol=1e-10)


def test_pipeline_standardizes_before_pca() -> None:
    fit = signals(0)
    pipeline = FeaturePipeline.fit(fit, kind="pca", n_components=3)
    assert pipeline.pca is not None
    standardized = pipeline.standardizer.transform(fit.reshape(30, -1))
    np.testing.assert_allclose(standardized.std(axis=0), 1)
    np.testing.assert_allclose(
        pipeline.transform(fit), pipeline.pca.transform(standardized)
    )


@pytest.mark.parametrize(
    ("kind", "n_components"), [("pca", None), ("raw", 3), ("windows", 3)]
)
def test_pipeline_takes_components_only_for_pca(
    kind: FeatureKind, n_components: int | None
) -> None:
    with pytest.raises(ValueError, match="n_components is required for pca"):
        FeaturePipeline.fit(signals(0), kind=kind, n_components=n_components)


def test_pipeline_needs_three_dimensions() -> None:
    with pytest.raises(ValueError, match=r"got shape \(30, 30\)"):
        FeaturePipeline.fit(signals(0).reshape(30, -1), kind="raw")
