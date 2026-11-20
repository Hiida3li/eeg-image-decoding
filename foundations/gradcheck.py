"""Numerical gradients by central differences, to check hand-written ones.

Each entry of the gradient is estimated as (f(x + h) - f(x - h)) / 2h, which
is accurate to order h^2. Compared with an analytic gradient by relative
error, agreement below about 1e-7 in float64 means the derivation is right.
"""

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


def numerical_gradient(
    f: Callable[[FloatArray], float], x: FloatArray, *, h: float = 1e-5
) -> FloatArray:
    """Gradient of the scalar function `f` at `x`, one entry at a time.

    `x` is changed in place while each entry is probed and restored afterwards,
    so `f` may read it directly.
    """
    gradient = np.zeros_like(x)
    for index in np.ndindex(x.shape):
        original = x[index]
        x[index] = original + h
        above = f(x)
        x[index] = original - h
        below = f(x)
        x[index] = original
        gradient[index] = (above - below) / (2 * h)
    return gradient


def relative_error(a: FloatArray, b: FloatArray) -> float:
    """Largest elementwise |a - b| / (|a| + |b|), safe where both are zero."""
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-12)))
