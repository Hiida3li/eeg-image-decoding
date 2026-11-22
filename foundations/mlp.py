"""Two-layer neural network with hand-written backpropagation, in NumPy.

Forward pass, for examples X (rows) and labels y:

    z = X W1 + b1,   h = max(z, 0),   s = h W2 + b2,
    L = mean cross-entropy of softmax(s) + (reg / 2) (|W1|^2 + |W2|^2).

Backward pass, by the chain rule from the loss down to the inputs:

    dL/ds  = (softmax(s) - onehot(y)) / n
    dL/dW2 = h^T dL/ds + reg W2,     dL/db2 = sum of dL/ds over examples
    dL/dh  = dL/ds W2^T
    dL/dz  = dL/dh where z > 0, else 0   (a ReLU passes gradient only where active)
    dL/dW1 = X^T dL/dz + reg W1,     dL/db1 = sum of dL/dz over examples

Biases are not penalized, as in the softmax classifier.
"""

from dataclasses import dataclass, field, fields
from typing import Self

import numpy as np
import numpy.typing as npt

from foundations.softmax import SGD, log_softmax

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]


@dataclass(frozen=True)
class Parameters:
    """Weights and biases of both layers; also used for their gradients."""

    w1: FloatArray  # features x hidden
    b1: FloatArray  # hidden
    w2: FloatArray  # hidden x classes
    b2: FloatArray  # classes


def initial_parameters(
    n_features: int,
    hidden: int,
    n_classes: int,
    rng: np.random.Generator,
    *,
    output_scale: float = 1e-3,
) -> Parameters:
    """He-initialized first layer and a near-zero output layer.

    W1 ~ N(0, 2 / n_features) keeps the scale of the hidden units stable
    through the ReLU, which zeroes half of its inputs (He et al., 2015). The
    output layer starts near zero, so every class starts equally likely and the
    starting loss is log(n_classes), a quick check that training starts sanely.
    """
    return Parameters(
        w1=np.sqrt(2.0 / n_features) * rng.standard_normal((n_features, hidden)),
        b1=np.zeros(hidden),
        w2=output_scale * rng.standard_normal((hidden, n_classes)),
        b2=np.zeros(n_classes),
    )


def loss_and_gradients(
    params: Parameters, features: FloatArray, labels: IndexArray, reg: float
) -> tuple[float, Parameters]:
    """Regularized cross-entropy loss and the gradient of every parameter."""
    n = features.shape[0]
    rows = np.arange(n)
    pre_activation = features @ params.w1 + params.b1
    hidden = np.maximum(pre_activation, 0.0)
    log_probabilities = log_softmax(hidden @ params.w2 + params.b2)
    penalty = 0.5 * reg * (np.sum(params.w1**2) + np.sum(params.w2**2))
    loss = -np.mean(log_probabilities[rows, labels]) + penalty

    d_scores = np.exp(log_probabilities)
    d_scores[rows, labels] -= 1.0
    d_scores /= n
    d_hidden = d_scores @ params.w2.T
    d_pre_activation = d_hidden * (pre_activation > 0)
    gradients = Parameters(
        w1=features.T @ d_pre_activation + reg * params.w1,
        b1=d_pre_activation.sum(axis=0),
        w2=hidden.T @ d_scores + reg * params.w2,
        b2=d_scores.sum(axis=0),
    )
    return float(loss), gradients


def checked_inputs(
    features: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    hidden: int,
    reg: float,
    n_classes: int | None,
) -> tuple[FloatArray, IndexArray, int]:
    """Examples and labels as arrays, and the number of classes.

    Both the NumPy and the PyTorch network check their training inputs here,
    so the two reject the same mistakes with the same messages.
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(labels, dtype=np.intp)
    if x.ndim != 2:
        raise ValueError(f"expected examples x features, got shape {x.shape}")
    if y.shape != (x.shape[0],):
        raise ValueError(f"{x.shape[0]} examples but labels of shape {y.shape}")
    if y.size == 0 or y.min() < 0:
        raise ValueError("labels must be non-negative, with at least one example")
    if hidden < 1:
        raise ValueError(f"hidden must be at least 1, got {hidden}")
    if reg < 0:
        raise ValueError(f"reg must not be negative, got {reg}")
    classes = int(y.max()) + 1 if n_classes is None else n_classes
    if classes <= y.max():
        raise ValueError(f"label {y.max()} does not fit {classes} classes")
    return x, y, classes


@dataclass(frozen=True)
class TwoLayerNetwork:
    """Trained parameters and the loss on the fitting data after each epoch."""

    params: Parameters
    losses: tuple[float, ...] = field(default=())

    @classmethod
    def fit(
        cls,
        features: npt.ArrayLike,
        labels: npt.ArrayLike,
        *,
        hidden: int,
        reg: float,
        sgd: SGD,
        seed: int,
        n_classes: int | None = None,
        initial: Parameters | None = None,
    ) -> Self:
        """Train with minibatch SGD and momentum; `labels` are numbered from 0.

        One generator, created from `seed`, draws the initial parameters (unless
        `initial` is given) and then the order of examples in every epoch.
        """
        x, y, classes = checked_inputs(
            features, labels, hidden=hidden, reg=reg, n_classes=n_classes
        )
        rng = np.random.default_rng(seed)
        # Every update builds new arrays, so `initial` itself is never changed.
        params = (
            initial_parameters(x.shape[1], hidden, classes, rng)
            if initial is None
            else initial
        )
        names = [f.name for f in fields(Parameters)]
        velocity = {name: np.zeros_like(getattr(params, name)) for name in names}
        losses = []
        for _ in range(sgd.epochs):
            order = rng.permutation(x.shape[0])
            for start in range(0, x.shape[0], sgd.batch_size):
                batch = order[start : start + sgd.batch_size]
                _, gradients = loss_and_gradients(params, x[batch], y[batch], reg)
                for name in names:
                    scaled_gradient = sgd.learning_rate * getattr(gradients, name)
                    velocity[name] = sgd.momentum * velocity[name] - scaled_gradient
                params = Parameters(
                    **{name: getattr(params, name) + velocity[name] for name in names}
                )
            losses.append(loss_and_gradients(params, x, y, reg)[0])
        return cls(params=params, losses=tuple(losses))

    def scores(self, features: npt.ArrayLike) -> FloatArray:
        """Class scores for every example."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.params.w1.shape[0]:
            raise ValueError(
                f"expected examples x {self.params.w1.shape[0]} features, "
                f"got shape {x.shape}"
            )
        hidden = np.maximum(x @ self.params.w1 + self.params.b1, 0.0)
        scores: FloatArray = hidden @ self.params.w2 + self.params.b2
        return scores

    def predict(self, features: npt.ArrayLike) -> IndexArray:
        """The class with the highest score for every example."""
        return np.argmax(self.scores(features), axis=1)
