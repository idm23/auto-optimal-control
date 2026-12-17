"""What the models are trained on: standardized features, conditions and targets."""

from collections.abc import Callable
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import ArrayLike, NDArray
from torch import nn

if TYPE_CHECKING:
    from torch.nn.modules.container import Sequential

    from auto_optimal_control.embedding import EndpointIndex, ExtremalSet

#: A rescaling of the invariant coordinates, as :func:`train_quasimetric` returns it.
Scale = Callable[[ArrayLike], NDArray[np.float64]]


class NetworkOptions(TypedDict, total=False):
    """The width and depth of a model's networks (:class:`ExtremalJEPA`, :class:`Quasimetric`)."""

    dim: int
    width: int
    depth: int


def mlp(n_in: int, n_out: int, width: int, depth: int) -> "Sequential":
    """A fully connected network with SiLU activations.

    Parameters
    ----------
    n_in : int
        Number of inputs.
    n_out : int
        Number of outputs.
    width : int
        Units per hidden layer.
    depth : int
        Number of hidden layers.

    Returns
    -------
    Sequential
        The network.
    """
    layers, n = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(n, width), nn.SiLU()]
        n = width
    layers.append(nn.Linear(n, n_out))
    return nn.Sequential(*layers)


class Standardize:
    """Affine maps to zero mean and unit variance per column, and back."""

    def __init__(self, a: NDArray[np.float64]) -> None:
        a = np.asarray(a, dtype=float)
        self.mean = a.mean(axis=0)
        self.std = np.maximum(a.std(axis=0), 1e-12)

    def __call__(self, a: NDArray[np.float64]) -> NDArray[np.float64]:
        """Standardize rows."""
        return (np.asarray(a, dtype=float) - self.mean) / self.std

    def inverse(self, z: NDArray[np.float32]) -> NDArray[np.float64]:
        """Undo the standardization.

        Parameters
        ----------
        z : NDArray[np.float32]
            Standardized rows.

        Returns
        -------
        NDArray[np.float64]
            The rows in their own units.
        """
        return np.asarray(z, dtype=float) * self.std + self.mean


def training_data(
    extremals: "ExtremalSet", index: "EndpointIndex",
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(C, Y)``: conditions (endpoint features of ``index``) and targets ``(lam0, log t_f)``.

    ``lam0`` is divided by its norm: on ``H = 0`` its scale follows from its
    direction (:meth:`~auto_optimal_control.generation.ExtremalGenerator.on_level_set`).

    Parameters
    ----------
    extremals : ExtremalSet
        The extremals to learn from.
    index : EndpointIndex
        Gives the endpoint features.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The conditions and the targets, a row per extremal.
    """
    c = index.features(extremals.x0, extremals.xf)
    lam = extremals.lam0 / np.linalg.norm(extremals.lam0, axis=1, keepdims=True)
    y = np.hstack([lam, np.log(extremals.tf - extremals.t0)[:, None]])
    return c, y


def costates_of(y: ArrayLike) -> tuple[NDArray[np.float64], float]:
    """``(lam0 direction, t_f - t0)`` from a target row.

    Parameters
    ----------
    y : ArrayLike
        The target row.

    Returns
    -------
    tuple[NDArray[np.float64], float]
        The unit costate direction and the duration.
    """
    y = np.asarray(y, dtype=float)
    return y[:-1], float(np.exp(y[-1]))
