"""Linear softmax classifier trained by minibatch SGD with momentum, in NumPy.

Scores are s = XW + b, one row per example and one column per class. The loss
is the mean cross-entropy of softmax(s) plus (reg / 2) |W|^2. The bias is not
penalized: it only shifts each class's scores and cannot overfit the features.
The gradients, derived by hand, are

    p = softmax(s),   dL/ds = (p - onehot(y)) / n,
    dL/dW = X^T dL/ds + reg W,   dL/db = sum of dL/ds over examples.

SGD with momentum keeps a velocity v for each parameter and updates
v <- momentum v - learning_rate g, then parameter <- parameter + v
(the form used in CS231n).
"""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]


def log_softmax(scores: FloatArray) -> FloatArray:
    """Row-wise log of the softmax, stable for very large scores.

    Subtracting each row's maximum first leaves the result unchanged but keeps
    every exponent at or below zero, so nothing overflows.
    """
    shifted = scores - scores.max(axis=1, keepdims=True)
    log_probabilities: FloatArray = shifted - np.log(
        np.sum(np.exp(shifted), axis=1, keepdims=True)
    )
    return log_probabilities


def loss_and_gradients(
    weights: FloatArray,
    bias: FloatArray,
    features: FloatArray,
    labels: IndexArray,
    reg: float,
) -> tuple[float, FloatArray, FloatArray]:
    """Regularized cross-entropy loss and its gradients for W and b."""
    n = features.shape[0]
    rows = np.arange(n)
    log_probabilities = log_softmax(features @ weights + bias)
    loss = -np.mean(log_probabilities[rows, labels]) + 0.5 * reg * np.sum(weights**2)
    d_scores = np.exp(log_probabilities)
    d_scores[rows, labels] -= 1.0
    d_scores /= n
    d_weights = features.T @ d_scores + reg * weights
    d_bias = d_scores.sum(axis=0)
    return float(loss), d_weights, d_bias


@dataclass(frozen=True)
class SGD:
    """Settings of minibatch stochastic gradient descent with momentum."""

    learning_rate: float
    momentum: float = 0.9
    batch_size: int = 64
    epochs: int = 20

    def __post_init__(self) -> None:
        """Reject settings that cannot train."""
        if self.learning_rate <= 0:
            raise ValueError(
                f"learning_rate must be positive, got {self.learning_rate}"
            )
        if not 0 <= self.momentum < 1:
            raise ValueError(f"momentum must be in [0, 1), got {self.momentum}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {self.batch_size}")
        if self.epochs < 0:
            raise ValueError(f"epochs must not be negative, got {self.epochs}")


@dataclass(frozen=True)
class SoftmaxClassifier:
    """Trained weights, bias and the loss on the fitting data after each epoch."""

    weights: FloatArray  # features x classes
    bias: FloatArray  # classes
    losses: tuple[float, ...] = field(default=())

    @classmethod
    def fit(
        cls,
        features: npt.ArrayLike,
        labels: npt.ArrayLike,
        *,
        reg: float,
        sgd: SGD,
        seed: int,
        n_classes: int | None = None,
        init_scale: float = 1e-3,
    ) -> Self:
        """Train on `features` with `labels` numbered from 0.

        Weights start as small Gaussian values (`init_scale` sets their size)
        and the bias at zero. One generator, created from `seed`, draws the
        initial weights and then the order of examples in every epoch, so a
        seed fixes the whole run without touching global random state.
        """
        x = np.asarray(features, dtype=np.float64)
        y = np.asarray(labels, dtype=np.intp)
        if x.ndim != 2:
            raise ValueError(f"expected examples x features, got shape {x.shape}")
        if y.shape != (x.shape[0],):
            raise ValueError(f"{x.shape[0]} examples but labels of shape {y.shape}")
        if y.size == 0 or y.min() < 0:
            raise ValueError("labels must be non-negative, with at least one example")
        if reg < 0:
            raise ValueError(f"reg must not be negative, got {reg}")
        classes = int(y.max()) + 1 if n_classes is None else n_classes
        if classes <= y.max():
            raise ValueError(f"label {y.max()} does not fit {classes} classes")

        rng = np.random.default_rng(seed)
        weights = init_scale * rng.standard_normal((x.shape[1], classes))
        bias = np.zeros(classes)
        weights_velocity = np.zeros_like(weights)
        bias_velocity = np.zeros_like(bias)
        losses = []
        for _ in range(sgd.epochs):
            order = rng.permutation(x.shape[0])
            for start in range(0, x.shape[0], sgd.batch_size):
                batch = order[start : start + sgd.batch_size]
                _, d_weights, d_bias = loss_and_gradients(
                    weights, bias, x[batch], y[batch], reg
                )
                weights_velocity = (
                    sgd.momentum * weights_velocity - sgd.learning_rate * d_weights
                )
                bias_velocity = (
                    sgd.momentum * bias_velocity - sgd.learning_rate * d_bias
                )
                weights = weights + weights_velocity
                bias = bias + bias_velocity
            losses.append(loss_and_gradients(weights, bias, x, y, reg)[0])
        return cls(weights=weights, bias=bias, losses=tuple(losses))

    def scores(self, features: npt.ArrayLike) -> FloatArray:
        """Class scores XW + b for every example."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.weights.shape[0]:
            raise ValueError(
                f"expected examples x {self.weights.shape[0]} features, "
                f"got shape {x.shape}"
            )
        scores: FloatArray = x @ self.weights + self.bias
        return scores

    def predict(self, features: npt.ArrayLike) -> IndexArray:
        """The class with the highest score for every example."""
        return np.argmax(self.scores(features), axis=1)
