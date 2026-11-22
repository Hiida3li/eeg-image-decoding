"""The two-layer network of `foundations.mlp`, rebuilt in PyTorch.

Autograd replaces the hand-written backward pass and `torch.optim.SGD` the
hand-written update. The layers, the loss and the order of examples are the
same, so in float64 on the CPU, from the same starting weights, both versions
follow the same path up to rounding, and the NumPy version checks this one.

`torch.optim.SGD` keeps a buffer b <- momentum b + g and moves p <- p - lr b.
With v = -lr b this is v <- momentum v - lr g and p <- p + v, the update of
the NumPy version (the form used in CS231n).
"""

from dataclasses import dataclass, field
from typing import Self

import numpy as np
import numpy.typing as npt
import torch
import torch.nn.functional as F  # noqa: N812 - the usual PyTorch alias
from torch import Tensor, nn

from foundations.mlp import Parameters, checked_inputs, initial_parameters
from foundations.softmax import SGD

FloatArray = npt.NDArray[np.float64]
IndexArray = npt.NDArray[np.intp]


class TwoLayerModule(nn.Module):
    """Affine, ReLU, affine; the softmax belongs to the loss."""

    def __init__(self, params: Parameters) -> None:
        """Layers holding a float64 copy of `params`."""
        super().__init__()
        n_features, hidden = params.w1.shape
        n_classes = params.w2.shape[1]
        # Built on the meta device and then given empty CPU storage, the layers
        # draw no random numbers for weights that are overwritten next.
        self.hidden = nn.Linear(
            n_features, hidden, dtype=torch.float64, device="meta"
        ).to_empty(device="cpu")
        self.output = nn.Linear(
            hidden, n_classes, dtype=torch.float64, device="meta"
        ).to_empty(device="cpu")
        with torch.no_grad():
            # nn.Linear stores its weight as outputs x inputs, the transpose
            # of the NumPy layout.
            self.hidden.weight.copy_(torch.from_numpy(params.w1.T))
            self.hidden.bias.copy_(torch.from_numpy(params.b1))
            self.output.weight.copy_(torch.from_numpy(params.w2.T))
            self.output.bias.copy_(torch.from_numpy(params.b2))

    def forward(self, features: Tensor) -> Tensor:
        """Class scores for every example."""
        scores: Tensor = self.output(torch.relu(self.hidden(features)))
        return scores

    def to_parameters(self) -> Parameters:
        """A NumPy copy of the weights, in the layout of `foundations.mlp`."""
        return Parameters(
            w1=self.hidden.weight.detach().numpy().T.copy(),
            b1=self.hidden.bias.detach().numpy().copy(),
            w2=self.output.weight.detach().numpy().T.copy(),
            b2=self.output.bias.detach().numpy().copy(),
        )


def penalized_loss(
    module: TwoLayerModule, features: Tensor, labels: Tensor, reg: float
) -> Tensor:
    """Mean cross-entropy plus (reg / 2) times the squared weights, not biases."""
    squared = module.hidden.weight.square().sum() + module.output.weight.square().sum()
    return F.cross_entropy(module(features), labels) + 0.5 * reg * squared


@dataclass(frozen=True)
class TorchTwoLayerNetwork:
    """Trained layers and the loss on the fitting data after each epoch."""

    module: TwoLayerModule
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
        """Train like `foundations.mlp.TwoLayerNetwork.fit`, with the same arguments.

        The same NumPy generator, created from `seed`, draws the initial
        parameters (unless `initial` is given) and the order of examples, so
        both versions see the examples in the same order.
        """
        x, y, classes = checked_inputs(
            features, labels, hidden=hidden, reg=reg, n_classes=n_classes
        )
        rng = np.random.default_rng(seed)
        start = (
            initial_parameters(x.shape[1], hidden, classes, rng)
            if initial is None
            else initial
        )
        module = TwoLayerModule(start)
        optimizer = torch.optim.SGD(
            module.parameters(), lr=sgd.learning_rate, momentum=sgd.momentum
        )
        x_all = torch.from_numpy(x)
        y_all = torch.from_numpy(y.astype(np.int64))
        losses = []
        for _ in range(sgd.epochs):
            order = torch.from_numpy(rng.permutation(x.shape[0]))
            for first in range(0, x.shape[0], sgd.batch_size):
                batch = order[first : first + sgd.batch_size]
                optimizer.zero_grad()
                loss = penalized_loss(module, x_all[batch], y_all[batch], reg)
                # The typed form of loss.backward(), which strict mypy rejects.
                torch.autograd.backward(loss)
                optimizer.step()
            with torch.no_grad():
                losses.append(float(penalized_loss(module, x_all, y_all, reg)))
        return cls(module=module, losses=tuple(losses))

    @property
    def params(self) -> Parameters:
        """The trained weights as NumPy arrays."""
        return self.module.to_parameters()

    def scores(self, features: npt.ArrayLike) -> FloatArray:
        """Class scores for every example."""
        x = np.asarray(features, dtype=np.float64)
        n_features = self.module.hidden.in_features
        if x.ndim != 2 or x.shape[1] != n_features:
            raise ValueError(
                f"expected examples x {n_features} features, got shape {x.shape}"
            )
        with torch.no_grad():
            scores: FloatArray = self.module(torch.from_numpy(x)).numpy()
        return scores

    def predict(self, features: npt.ArrayLike) -> IndexArray:
        """The class with the highest score for every example."""
        return np.argmax(self.scores(features), axis=1)
