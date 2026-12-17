"""What the generator makes, and its options."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, TypedDict

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import ShootingError

if TYPE_CHECKING:
    pass

FAILURES = (ShootingError, RuntimeError, ValueError, FloatingPointError, np.linalg.LinAlgError)


class RejectedError(Exception):
    """A draw that does not give a valid extremal; ``reason`` says why."""

    def __init__(self, reason: str, detail: str = "") -> None:
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason


@dataclass(frozen=True)
class Checks:
    """What :meth:`ExtremalGenerator.check` finds of an extremal."""

    violation: float
    multiplier_min: float
    pi_min: float
    bound_violation: float
    hamiltonian: float


@dataclass
class Extremal:
    """One exact extremal from ``x0`` at ``t0`` to ``xf`` at ``tf``.

    ``arcs`` are its :class:`~auto_optimal_control.shooting.MultiArcShooting`
    entries (``("enter", c)`` and ``("exit", c)`` in time order) and ``values``
    per arc, in the order entered, ``(t_in, t_out, pi)``. ``junction_residual``
    is the largest junction condition (and ``H(t0)`` when the final time is
    free) left after the projection, ``cost`` the running cost, and
    ``checks`` what :meth:`ExtremalGenerator.check` found (None when it was stored
    without them), ``anchored`` the limit it was anchored on (None if that arc closed
    or it was not anchored) and ``truncated`` why it was truncated (False if not).
    """

    x0: NDArray[np.float64]
    lam0: NDArray[np.float64]
    t0: float
    tf: float
    xf: NDArray[np.float64]
    lamf: NDArray[np.float64]
    arcs: tuple[tuple[str, int], ...]
    values: tuple[tuple[float, ...], ...]
    cost: float
    junction_residual: float
    checks: Checks | None = None
    anchored: str | None = None
    truncated: str | bool = False

    @property
    def structure(self) -> tuple[tuple[str, int], ...]:
        """The arcs as a hashable tuple of ``(event, constraint)``."""
        return tuple((e, int(c)) for e, c in self.arcs)


#: An arc of a generated structure: ``(limit, t_in, t_out, pi)`` (``t_out`` NaN while open).
Arc = tuple[int, float, float, float]


class GeneratorOptions(TypedDict, total=False):
    """The keyword options of :class:`ExtremalGenerator` (its constructor's)."""

    rtol: float
    atol: float
    n_points: int
    tol: float
    max_rounds: int | None
    max_newton: int
    truncate: bool
    vary_start: str
    start_scale: float


def null_space(a: NDArray[np.float64], rtol: float = 1e-10) -> NDArray[np.float64]:
    """An orthonormal basis of a matrix's null space.

    Parameters
    ----------
    a : NDArray[np.float64]
        The matrix.
    rtol : float, default 1e-10
        Singular values below this fraction of the largest count as zero.

    Returns
    -------
    NDArray[np.float64]
        The basis, a column per vector.
    """
    _u, s, vt = np.linalg.svd(a)
    rank = int(np.sum(s > rtol * max(s[0], 1e-300))) if len(s) else 0
    return vt[rank:].T
