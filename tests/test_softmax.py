"""Tests for the NumPy softmax classifier and the numerical gradient check."""

import numpy as np
import numpy.typing as npt
import pytest

from foundations.gradcheck import numerical_gradient, relative_error
from foundations.softmax import (
    SGD,
    SoftmaxClassifier,
    log_softmax,
    loss_and_gradients,
)

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]


def clustered(seed: int, n_per_class: int) -> tuple[FloatArray, IndexArray]:
    """Three classes of 20 features around random centers."""
    centers = np.random.default_rng(100).standard_normal((3, 20))
    labels = np.repeat(np.arange(3), n_per_class)
    noise = 0.5 * np.random.default_rng(seed).standard_normal((labels.size, 20))
    return centers[labels] + noise, labels


def small_problem() -> tuple[FloatArray, FloatArray, FloatArray, IndexArray]:
    """Random weights, bias, features and labels: 10 examples, 7 features, 4 classes."""
    rng = np.random.default_rng(0)
    return (
        rng.standard_normal((7, 4)),
        rng.standard_normal(4),
        rng.standard_normal((10, 7)),
        rng.integers(0, 4, size=10).astype(np.intp),
    )


def test_numerical_gradient_of_a_known_function() -> None:
    x = np.array([[1.0, -2.0], [0.5, 3.0]])
    before = x.copy()
    gradient = numerical_gradient(lambda v: float(np.sum(v**3)), x)
    np.testing.assert_allclose(gradient, 3 * before**2, rtol=1e-8)
    np.testing.assert_array_equal(x, before)


def test_relative_error() -> None:
    assert relative_error(np.array([1.0, 0.0]), np.array([1.0, 0.0])) == 0
    assert relative_error(np.array([1.0]), np.array([3.0])) == pytest.approx(0.5)


def test_log_softmax_is_a_stable_log_probability() -> None:
    scores = np.array([[1.0, 2.0, 3.0], [1000.0, 1001.0, 1002.0]])
    probabilities = np.exp(log_softmax(scores))
    np.testing.assert_allclose(probabilities.sum(axis=1), 1.0)
    # Adding a constant to a row does not change its probabilities.
    np.testing.assert_allclose(probabilities[0], probabilities[1])


def test_analytic_gradients_match_numerical_ones() -> None:
    weights, bias, features, labels = small_problem()

    def loss_at(_: FloatArray) -> float:
        return loss_and_gradients(weights, bias, features, labels, reg=0.3)[0]

    _, d_weights, d_bias = loss_and_gradients(weights, bias, features, labels, 0.3)
    assert relative_error(d_weights, numerical_gradient(loss_at, weights)) < 1e-7
    assert relative_error(d_bias, numerical_gradient(loss_at, bias)) < 1e-7


def test_loss_starts_at_log_of_the_class_count() -> None:
    _, _, features, labels = small_problem()
    loss, _, _ = loss_and_gradients(np.zeros((7, 4)), np.zeros(4), features, labels, 1)
    assert loss == pytest.approx(np.log(4))


def test_huge_scores_give_a_finite_loss_and_gradient() -> None:
    weights, bias, features, labels = small_problem()
    loss, d_weights, d_bias = loss_and_gradients(
        weights, bias, 1000 * features, labels, reg=0.0
    )
    assert np.isfinite(loss)
    assert np.all(np.isfinite(d_weights))
    assert np.all(np.isfinite(d_bias))


def test_l2_penalizes_the_weights_but_not_the_bias() -> None:
    weights, bias, features, labels = small_problem()
    loss_0, d_weights_0, d_bias_0 = loss_and_gradients(
        weights, bias, features, labels, 0.0
    )
    loss_1, d_weights_1, d_bias_1 = loss_and_gradients(
        weights, bias, features, labels, 2.0
    )
    assert loss_1 - loss_0 == pytest.approx(np.sum(weights**2))
    np.testing.assert_allclose(d_weights_1 - d_weights_0, 2.0 * weights)
    np.testing.assert_array_equal(d_bias_1, d_bias_0)


def test_momentum_updates_match_a_hand_computation() -> None:
    _, _, features, labels = small_problem()
    sgd = SGD(learning_rate=0.5, momentum=0.9, batch_size=10, epochs=2)
    model = SoftmaxClassifier.fit(
        features, labels, reg=0.1, sgd=sgd, seed=0, n_classes=4, init_scale=0.0
    )
    # One batch holds all 10 examples, so each epoch is one update from zero.
    weights, bias = np.zeros((7, 4)), np.zeros(4)
    velocity_w, velocity_b = np.zeros((7, 4)), np.zeros(4)
    for _ in range(2):
        _, d_weights, d_bias = loss_and_gradients(weights, bias, features, labels, 0.1)
        velocity_w = 0.9 * velocity_w - 0.5 * d_weights
        velocity_b = 0.9 * velocity_b - 0.5 * d_bias
        weights, bias = weights + velocity_w, bias + velocity_b
    np.testing.assert_allclose(model.weights, weights, rtol=1e-12)
    np.testing.assert_allclose(model.bias, bias, rtol=1e-12)


def test_the_seed_fixes_the_whole_run() -> None:
    features, labels = clustered(seed=0, n_per_class=10)
    sgd = SGD(learning_rate=0.1, batch_size=8, epochs=3)
    first = SoftmaxClassifier.fit(features, labels, reg=0.01, sgd=sgd, seed=4)
    again = SoftmaxClassifier.fit(features, labels, reg=0.01, sgd=sgd, seed=4)
    np.testing.assert_array_equal(first.weights, again.weights)
    assert first.losses == again.losses


def test_batches_are_shuffled_by_the_seed() -> None:
    # Starting from zero weights, only the order of examples can differ.
    features, labels = clustered(seed=0, n_per_class=10)
    sgd = SGD(learning_rate=0.1, batch_size=8, epochs=1)
    runs = [
        SoftmaxClassifier.fit(
            features, labels, reg=0.01, sgd=sgd, seed=seed, init_scale=0.0
        )
        for seed in (0, 1)
    ]
    assert not np.allclose(runs[0].weights, runs[1].weights)


def test_separated_classes_are_learned() -> None:
    features, labels = clustered(seed=0, n_per_class=20)
    queries, truth = clustered(seed=1, n_per_class=20)
    model = SoftmaxClassifier.fit(
        features,
        labels,
        reg=0.01,
        sgd=SGD(learning_rate=0.05, batch_size=16, epochs=30),
        seed=0,
    )
    assert np.mean(model.predict(queries) == truth) > 0.9
    assert model.losses[-1] < 0.5 * model.losses[0]


def test_strong_l2_keeps_the_weights_small() -> None:
    features, labels = clustered(seed=0, n_per_class=20)
    sgd = SGD(learning_rate=0.05, batch_size=16, epochs=30)
    norms = [
        np.linalg.norm(
            SoftmaxClassifier.fit(features, labels, reg=reg, sgd=sgd, seed=0).weights
        )
        for reg in (0.0, 1.0)
    ]
    assert norms[1] < 0.5 * norms[0]


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"learning_rate": 0.0}, "learning_rate must be positive"),
        ({"learning_rate": 0.1, "momentum": 1.0}, r"momentum must be in \[0, 1\)"),
        ({"learning_rate": 0.1, "batch_size": 0}, "batch_size must be at least 1"),
        ({"learning_rate": 0.1, "epochs": -1}, "epochs must not be negative"),
    ],
)
def test_sgd_rejects_settings_that_cannot_train(
    settings: dict[str, float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        SGD(**settings)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("labels", "kwargs", "message"),
    [
        ([0, 1], {}, r"3 examples but labels of shape \(2,\)"),
        ([0, -1, 1], {}, "labels must be non-negative"),
        ([0, 1, 2], {"n_classes": 2}, "label 2 does not fit 2 classes"),
        ([0, 1, 2], {"reg": -1.0}, "reg must not be negative"),
    ],
)
def test_fit_rejects_bad_input(
    labels: list[int], kwargs: dict[str, float], message: str
) -> None:
    arguments: dict[str, float] = {"reg": 0.0} | kwargs
    with pytest.raises(ValueError, match=message):
        SoftmaxClassifier.fit(
            np.eye(3),
            labels,
            sgd=SGD(learning_rate=0.1),
            seed=0,
            **arguments,  # type: ignore[arg-type]
        )


def test_scores_need_the_fitting_feature_count() -> None:
    model = SoftmaxClassifier(weights=np.zeros((3, 2)), bias=np.zeros(2))
    with pytest.raises(ValueError, match=r"expected examples x 3 features"):
        model.predict(np.zeros((1, 4)))
