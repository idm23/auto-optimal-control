"""Evaluating a shooting problem where the propagation may fail, or the time run out."""

import time
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.records import (
    EdgeReachedError,
    ShootingError,
    ShootingSolution,
    SolveScope,
)

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import Shooting


def check_deadline() -> None:
    """Raise when the solve's deadline (:class:`SolveScope`) has passed.

    Raises
    ------
    ShootingError
        If it has.
    """
    if SolveScope.deadline is not None and time.perf_counter() > SolveScope.deadline:
        raise ShootingError("past the solve's deadline", "deadline")


def count_failure(shoot: "Shooting", exc: Exception) -> None:
    """Count a failed evaluation by its class (see :class:`ShootingError`).

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    exc : Exception
        The evaluation's exception.
    """
    failure = exc.failure if isinstance(exc, ShootingError | EdgeReachedError) else "other"
    shoot.failures[failure] = shoot.failures.get(failure, 0) + 1
    if SolveScope.sink is not None:
        SolveScope.sink[failure] = SolveScope.sink.get(failure, 0) + 1


def safe_evaluation(shoot: "Shooting", v: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``(R, J)`` at ``v``, or a large residual where the propagation fails.

    A large residual makes MINPACK step back without stopping it.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]]
        The residual and its Jacobian.
    """
    try:
        return shoot.residual_jacobian(v)
    except (ShootingError, RuntimeError, ValueError) as exc:
        shoot._failed(exc)
        # A large residual makes MINPACK step back without stopping it.
        m = len(v)
        return np.full(m, 1e6), np.eye(m)


def try_evaluation(
    shoot: "Shooting", v: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """``(R, J)`` at ``v``, or ``None`` where the propagation fails.

    For Newton-type iterations of our own. :meth:`_safe`'s stand-in (a large
    residual with the identity for its Jacobian) steers MINPACK back, but read as
    a Jacobian it gives the step ``-R``: every unknown, the junction times among
    them, moved by ``1e6``.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]] | None
        The residual and its Jacobian, or ``None``.
    """
    try:
        return shoot.residual_jacobian(v)
    except (ShootingError, RuntimeError, ValueError) as exc:
        shoot._failed(exc)
        return None


def safe_residual(shoot: "Shooting", v: NDArray[np.float64]) -> NDArray[np.float64]:
    """``R`` at ``v``, or a large residual where the propagation fails.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    NDArray[np.float64]
        The residual.
    """
    try:
        return shoot.residual(v)
    except (ShootingError, RuntimeError, ValueError) as exc:
        shoot._failed(exc)
        return np.full(len(v), 1e6)


def chord_result(
    shoot: "Shooting", v: NDArray[np.float64], err: float, nfev: int, tol: float = 0.0,
) -> ShootingSolution:
    """:meth:`solve_chord`'s result at ``v`` (``max_violation`` is not computed).

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    err : float
        The residual's norm.
    nfev : int
        Number of evaluations so far.
    tol : float, default 0.0
        The residual's norm at convergence.

    Returns
    -------
    ShootingSolution
        The result.
    """
    x0, lam0, nu, tf = shoot.unpack(v)
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=err, success=err < tol, nfev=nfev, result=None,
                            max_violation=0.0)


def failed_start(shoot: "Shooting", v: NDArray[np.float64], nfev: int) -> ShootingSolution:
    """The result of an iteration whose starting point cannot be propagated. Its
    residual is :meth:`_safe`'s stand-in, as before.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    nfev : int
        Number of evaluations so far.

    Returns
    -------
    ShootingSolution
        The result, a failure.
    """
    x0, lam0, nu, tf = shoot.unpack(v)
    return ShootingSolution(v=v, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=float(np.linalg.norm(np.full(len(v), 1e6))), success=False, nfev=nfev,
                            result=None,
                            max_violation=0.0)
