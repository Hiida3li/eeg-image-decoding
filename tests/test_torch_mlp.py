"""Tests that the PyTorch two-layer network matches the NumPy one."""

import numpy as np
import numpy.typing as npt
import pytest
import torch

from foundations.gradcheck import relative_error
from foundations.mlp import Parameters, TwoLayerNetwork, loss_and_gradients
from foundations.softmax import SGD
from foundations.torch_mlp import TorchTwoLayerNetwork, TwoLayerModule, penalized_loss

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


def test_the_layers_hold_the_numpy_parameters() -> None:
    params, _, _ = small_problem()
    module = TwoLayerModule(params)
    # nn.Linear stores outputs x inputs.
    assert module.hidden.weight.shape == (5, 6)
    assert module.output.weight.shape == (3, 5)
    assert module.hidden.weight.dtype == torch.float64
    copy = module.to_parameters()
    for name in NAMES:
        np.testing.assert_array_equal(getattr(copy, name), getattr(params, name))


def test_autograd_matches_the_hand_written_gradients() -> None:
    params, features, labels = small_problem()
    loss, gradients = loss_and_gradients(params, features, labels, reg=0.2)
    module = TwoLayerModule(params)
    torch_loss = penalized_loss(
        module,
        torch.from_numpy(features),
        torch.from_numpy(labels.astype(np.int64)),
        reg=0.2,
    )
    torch.autograd.backward(torch_loss)
    assert torch_loss.detach().item() == pytest.approx(loss, rel=1e-12)
    layers = {"w1": module.hidden.weight, "b1": module.hidden.bias}
    layers |= {"w2": module.output.weight, "b2": module.output.bias}
    for name, tensor in layers.items():
        assert tensor.grad is not None
        autograd = tensor.grad.numpy()
        if autograd.ndim == 2:
            autograd = autograd.T  # back to the NumPy layout, inputs x outputs
        assert relative_error(autograd, getattr(gradients, name)) < 1e-12, name


def test_training_follows_the_numpy_path() -> None:
    features, labels = xor(0, 200)
    sgd = SGD(learning_rate=0.1, momentum=0.9, batch_size=32, epochs=100)
    reference = TwoLayerNetwork.fit(
        features, labels, hidden=16, reg=1e-4, sgd=sgd, seed=0
    )
    rebuilt = TorchTwoLayerNetwork.fit(
        features, labels, hidden=16, reg=1e-4, sgd=sgd, seed=0
    )
    for name in NAMES:
        np.testing.assert_allclose(
            getattr(rebuilt.params, name),
            getattr(reference.params, name),
            rtol=1e-10,
            atol=1e-12,
        )
    np.testing.assert_allclose(rebuilt.losses, reference.losses, rtol=1e-10)
    np.testing.assert_array_equal(
        rebuilt.predict(features), reference.predict(features)
    )
    # The run is long enough to have learned XOR, so the paths are not trivial.
    assert np.mean(rebuilt.predict(features) == labels) > 0.9


def test_fitting_does_not_change_the_initial_parameters() -> None:
    params, features, labels = small_problem()
    before = {name: getattr(params, name).copy() for name in NAMES}
    TorchTwoLayerNetwork.fit(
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
def test_fit_rejects_the_same_bad_input(
    labels: list[int], kwargs: dict[str, float], message: str
) -> None:
    arguments: dict[str, float] = {"hidden": 4, "reg": 0.0} | kwargs
    with pytest.raises(ValueError, match=message):
        TorchTwoLayerNetwork.fit(
            np.eye(3),
            labels,
            sgd=SGD(learning_rate=0.1),
            seed=0,
            **arguments,  # type: ignore[arg-type]
        )


def test_scores_need_the_fitting_feature_count() -> None:
    params, _, _ = small_problem()
    network = TorchTwoLayerNetwork(module=TwoLayerModule(params))
    with pytest.raises(ValueError, match=r"expected examples x 6 features"):
        network.predict(np.zeros((1, 4)))
