"""Solves by MINPACK, from one guess or from random ones."""

import time
from typing import TYPE_CHECKING

import numpy as np
from numpy.random import Generator
from numpy.typing import ArrayLike

from auto_optimal_control.arcs.records import (
    HybrBudget,
    LmBudget,
    RootBudget,
    Sampler,
    ShootingError,
    ShootingSolution,
)

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import Shooting


def solve_root(
    shoot: "Shooting",
    guess: ArrayLike,
    method: str = "hybr",
    tol: float = 1e-10,
    budget: RootBudget | None = None,
) -> ShootingSolution:
    """Solve ``R(v) = 0`` from ``guess`` with ``scipy.optimize.root``.

    ``method`` is ``"hybr"`` (Powell hybrid, the default) or ``"lm"``
    (Levenberg-Marquardt), and both use the exact Jacobian; ``budget`` is the
    method's stopping rules (its defaults when None). Unknowns whose
    propagation fails are reported to the solver as a large residual,
    so a poor guess fails the solve without raising. ``success`` means
    ``||R|| < tol``.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    guess : ArrayLike
        The starting point.
    method : str, default 'hybr'
        ``"hybr"`` or ``"lm"``.
    tol : float, default 1e-10
        The residual's norm at convergence.
    budget : RootBudget | None, default None
        The method's stopping rules.

    Returns
    -------
    ShootingSolution
        The result, with ``success`` when the residual is below ``tol``.
    """
    try:
        from scipy.optimize import root
    except ImportError as exc:      # pragma: no cover
        raise ImportError("SingleShooting.solve needs SciPy: "
                          "pip install auto-optimal-control[shooting]") from exc
    b = budget if budget is not None else HybrBudget() if method == "hybr" else LmBudget()
    if isinstance(b, HybrBudget) != (method == "hybr"):
        raise ValueError(f"a {type(b).__name__} does not fit method {method!r}")
    # SciPy's options for the method, built for the call.
    options = ({"xtol": b.xtol, "maxfev": b.maxfev} if isinstance(b, HybrBudget)
               else {"xtol": b.xtol, "ftol": b.ftol, "maxiter": b.maxiter})
    if shoot.fast_residuals:
        sol = root(shoot.safe_residual, np.asarray(guess, dtype=float),
                   jac=lambda v: shoot.safe_evaluation(v)[1], method=method, options=options)
        err = float(np.linalg.norm(shoot.safe_residual(sol.x)))
    else:
        sol = root(shoot.safe_evaluation, np.asarray(guess, dtype=float), jac=True, method=method,
                   options=options)
        err = float(np.linalg.norm(shoot.safe_evaluation(sol.x)[0]))
    x0, lam0, nu, tf = shoot.unpack(sol.x)
    violation = 0.0
    if err < tol:
        try:
            violation = shoot.max_violation(sol.x)
        except (ShootingError, RuntimeError, ValueError):
            err = violation = float("inf")      # the solution does not propagate again
    return ShootingSolution(v=sol.x, x0=x0, lam0=lam0.copy(), nu=nu.copy(), t0=shoot.t0, tf=tf,
                            residual_norm=err, success=err < tol,
                            nfev=int(getattr(sol, "nfev", 0)), result=sol,
                            max_violation=violation)


def multistart(
    shoot: "Shooting",
    sample: Sampler,
    n_tries: int = 50,
    seed: int | Generator = 0,
    deadline: float | None = None,
    method: str = "hybr",
    tol: float = 1e-10,
    budget: RootBudget | None = None,
) -> tuple[ShootingSolution | None, int]:
    """Solve from random guesses ``sample(rng) -> v`` until one succeeds.

    ``seed`` is an int or a ``numpy.random.Generator`` (to continue one
    stream across calls); ``method``, ``tol`` and ``budget`` go to :meth:`solve`.
    Returns ``(solution, tries)``. The solution is the first success, or else the
    smallest residual found (None if no draw gave a guess). A ``sample`` that raises
    :class:`ShootingError` (for example in :meth:`guess_multipliers`)
    skips that draw. No draw starts after ``deadline`` (a
    ``time.perf_counter()`` value), when one is given.

    Parameters
    ----------
    shoot : Shooting
        The shooting problem.
    sample : Sampler
        Draws a guess.
    n_tries : int, default 50
        The most draws.
    seed : int | Generator, default 0
        Seed of the draws, or their generator.
    deadline : float | None, default None
        Time after which no draw starts.
    method : str, default 'hybr'
        ``"hybr"`` or ``"lm"``.
    tol : float, default 1e-10
        The residual's norm at convergence.
    budget : RootBudget | None, default None
        The method's stopping rules.

    Returns
    -------
    tuple[ShootingSolution | None, int]
        The solution and the number of draws.
    """
    rng = np.random.default_rng(seed)
    best, tries = None, 0
    for tries in range(1, n_tries + 1):
        if deadline is not None and tries > 1 and time.perf_counter() > deadline:
            tries -= 1
            break
        try:
            guess = sample(rng)
        except (ShootingError, RuntimeError, ValueError, np.linalg.LinAlgError):
            continue
        sol = shoot.solve(guess, method=method, tol=tol, budget=budget)
        if best is None or sol.residual_norm < best.residual_norm:
            best = sol
        if sol.success:
            break
    return best, tries
