"""Tests for the NumPy two-layer network and its hand-written backpropagation."""

import numpy as np
import numpy.typing as npt
import pytest

from foundations.gradcheck import numerical_gradient, relative_error
from foundations.mlp import (
    Parameters,
    TwoLayerNetwork,
    initial_parameters,
    loss_and_gradients,
)
from foundations.softmax import SGD, SoftmaxClassifier

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]
NAMES = ("w1", "b1", "w2", "b2")


def small_problem() -> tuple[Parameters, FloatArray, IndexArray]:
    """Random parameters, 12 examples of 6 features, 5 hidden units, 3 classes."""
    rng = np.random.default_rng(0)
    features = rng.standard_normal((12, 6))
    labels = rng.integers(0, 3, size=12).astype(np.intp)
    params = Parameters(
        w1=rng.standard_normal((6, 5)),
        b1=0.1 * rng.standard_normal(5),
        w2=rng.standard_normal((5, 3)),
        b2=rng.standard_normal(3),
    )
    return params, features, labels


def xor(seed: int, n: int) -> tuple[FloatArray, IndexArray]:
    """Points in the square [-1, 1]^2; the label says whether x and y differ in sign."""
    points = np.random.default_rng(seed).uniform(-1, 1, size=(n, 2))
    return points, ((points[:, 0] > 0) ^ (points[:, 1] > 0)).astype(np.intp)


def test_analytic_gradients_match_numerical_ones() -> None:
    params, features, labels = small_problem()
    # Near a ReLU's kink the numerical gradient straddles two slopes, so the
    # check is only meaningful if no hidden unit sits close to zero.
    assert np.abs(features @ params.w1 + params.b1).min() > 1e-4

    def loss_at(_: FloatArray) -> float:
        return loss_and_gradients(params, features, labels, reg=0.2)[0]

    _, gradients = loss_and_gradients(params, features, labels, reg=0.2)
    for name in NAMES:
        numerical = numerical_gradient(loss_at, getattr(params, name))
        assert relative_error(getattr(gradients, name), numerical) < 1e-6, name


def test_inactive_units_pass_no_gradient() -> None:
    params, features, labels = small_problem()
    # Push unit 0 below zero for every example: it then learns nothing.
    b1 = params.b1.copy()
    b1[0] = -100.0
    _, gradients = loss_and_gradients(
        Parameters(w1=params.w1, b1=b1, w2=params.w2, b2=params.b2),
        features,
        labels,
        reg=0.0,
    )
    np.testing.assert_array_equal(gradients.w1[:, 0], 0)
    assert gradients.b1[0] == 0
    np.testing.assert_array_equal(gradients.w2[0], 0)


def test_he_initialization_and_a_neutral_start() -> None:
    rng = np.random.default_rng(1)
    params = initial_parameters(400, 300, 10, rng)
    assert params.w1.std() == pytest.approx(np.sqrt(2 / 400), rel=0.02)
    np.testing.assert_array_equal(params.b1, 0)
    np.testing.assert_array_equal(params.b2, 0)
    features = np.random.default_rng(2).standard_normal((50, 400))
    labels = np.random.default_rng(3).integers(0, 10, size=50).astype(np.intp)
    loss, _ = loss_and_gradients(params, features, labels, reg=0.0)
    assert loss == pytest.approx(np.log(10), abs=0.01)


def test_l2_penalizes_the_weights_but_not_the_biases() -> None:
    params, features, labels = small_problem()
    loss_0, plain = loss_and_gradients(params, features, labels, 0.0)
    loss_1, penalized = loss_and_gradients(params, features, labels, 2.0)
    squared = np.sum(params.w1**2) + np.sum(params.w2**2)
    assert loss_1 - loss_0 == pytest.approx(squared)
    np.testing.assert_allclose(penalized.w1 - plain.w1, 2.0 * params.w1)
    np.testing.assert_allclose(penalized.w2 - plain.w2, 2.0 * params.w2)
    np.testing.assert_array_equal(penalized.b1, plain.b1)
    np.testing.assert_array_equal(penalized.b2, plain.b2)


def test_momentum_updates_match_a_hand_computation() -> None:
    params, features, labels = small_problem()
    sgd = SGD(learning_rate=0.1, momentum=0.9, batch_size=12, epochs=2)
    model = TwoLayerNetwork.fit(
        features, labels, hidden=5, reg=0.1, sgd=sgd, seed=0, initial=params
    )
    # One batch holds all 12 examples, so each epoch is one update.
    current = {name: getattr(params, name).copy() for name in NAMES}
    velocity = {name: np.zeros_like(value) for name, value in current.items()}
    for _ in range(2):
        _, gradients = loss_and_gradients(Parameters(**current), features, labels, 0.1)
        for name in NAMES:
            velocity[name] = 0.9 * velocity[name] - 0.1 * getattr(gradients, name)
            current[name] = current[name] + velocity[name]
    for name in NAMES:
        np.testing.assert_allclose(getattr(model.params, name), current[name])


def test_fitting_does_not_change_the_initial_parameters() -> None:
    params, features, labels = small_problem()
    before = {name: getattr(params, name).copy() for name in NAMES}
    TwoLayerNetwork.fit(
        features,
        labels,
        hidden=5,
        reg=0.1,
        sgd=SGD(learning_rate=0.1, batch_size=4, epochs=2),
        seed=0,
        initial=params,
    )
    for name in NAMES:
        np.testing.assert_array_equal(getattr(params, name), before[name])


def test_the_seed_fixes_the_whole_run() -> None:
    features, labels = xor(0, 100)
    sgd = SGD(learning_rate=0.1, batch_size=16, epochs=3)
    first = TwoLayerNetwork.fit(features, labels, hidden=8, reg=0.0, sgd=sgd, seed=5)
    again = TwoLayerNetwork.fit(features, labels, hidden=8, reg=0.0, sgd=sgd, seed=5)
    other = TwoLayerNetwork.fit(features, labels, hidden=8, reg=0.0, sgd=sgd, seed=6)
    np.testing.assert_array_equal(first.params.w1, again.params.w1)
    assert first.losses == again.losses
    assert not np.allclose(first.params.w1, other.params.w1)


def test_the_hidden_layer_learns_what_a_linear_model_cannot() -> None:
    features, labels = xor(0, 200)
    queries, truth = xor(1, 200)
    sgd = SGD(learning_rate=0.1, batch_size=32, epochs=100)
    network = TwoLayerNetwork.fit(
        features, labels, hidden=16, reg=1e-4, sgd=sgd, seed=0
    )
    linear = SoftmaxClassifier.fit(features, labels, reg=1e-4, sgd=sgd, seed=0)
    assert np.mean(network.predict(queries) == truth) > 0.9
    assert np.mean(linear.predict(queries) == truth) < 0.7
    assert network.losses[-1] < 0.25 * network.losses[0]


@pytest.mark.parametrize(
    ("labels", "kwargs", "message"),
    [
        ([0, 1], {}, r"3 examples but labels of shape \(2,\)"),
        ([0, -1, 1], {}, "labels must be non-negative"),
        ([0, 1, 2], {"hidden": 0}, "hidden must be at least 1, got 0"),
        ([0, 1, 2], {"reg": -1.0}, "reg must not be negative"),
        ([0, 1, 2], {"n_classes": 2}, "label 2 does not fit 2 classes"),
    ],
)
def test_fit_rejects_bad_input(
    labels: list[int], kwargs: dict[str, float], message: str
) -> None:
    arguments: dict[str, float] = {"hidden": 4, "reg": 0.0} | kwargs
    with pytest.raises(ValueError, match=message):
        TwoLayerNetwork.fit(
            np.eye(3),
            labels,
            sgd=SGD(learning_rate=0.1),
            seed=0,
            **arguments,  # type: ignore[arg-type]
        )


def test_scores_need_the_fitting_feature_count() -> None:
    params, _, _ = small_problem()
    with pytest.raises(ValueError, match=r"expected examples x 6 features"):
        TwoLayerNetwork(params=params).predict(np.zeros((1, 4)))
