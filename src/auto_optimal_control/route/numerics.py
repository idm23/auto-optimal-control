"""Small numerical tools of the routes: interpolation, damped Newton, random draws."""

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.records import HybrBudget, LmBudget, RootBudget, Sampler
from auto_optimal_control.route.constants import FAILURES

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.route.results import Equations


def hermite(
    s0: float, v0: NDArray[np.float64], t0: NDArray[np.float64], s1: float, v1: NDArray[np.float64],
    t1: NDArray[np.float64], s: float,
) -> NDArray[np.float64]:
    """The cubic Hermite through ``(s0, v0)`` and ``(s1, v1)`` with tangents ``t0``, ``t1``,
    at ``s`` (beyond ``s1``: an extrapolation, with error O(h^4)).

    Parameters
    ----------
    s0 : float
        The first point.
    v0 : NDArray[np.float64]
        The value there.
    t0 : NDArray[np.float64]
        The tangent there.
    s1 : float
        The second point.
    v1 : NDArray[np.float64]
        The value there.
    t1 : NDArray[np.float64]
        The tangent there.
    s : float
        Where the cubic is evaluated.

    Returns
    -------
    NDArray[np.float64]
        The value.
    """
    hh = s1 - s0
    tau = (s - s0) / hh
    h00, h10 = 2 * tau ** 3 - 3 * tau ** 2 + 1, tau ** 3 - 2 * tau ** 2 + tau
    h01, h11 = -2 * tau ** 3 + 3 * tau ** 2, tau ** 3 - tau ** 2
    return h00 * v0 + h10 * hh * t0 + h01 * v1 + h11 * hh * t1


def parabola_vertex(t: NDArray[np.float64], g: NDArray[np.float64]) -> float:
    """The time of the vertex of the parabola through three samples ``(t, g)`` (the middle
    one the largest), kept between the outer two.

    Parameters
    ----------
    t : NDArray[np.float64]
        The three times.
    g : NDArray[np.float64]
        The three values.

    Returns
    -------
    float
        The time.
    """
    (t0, t1, t2), (g0, g1, g2) = (float(x) for x in t), (float(x) for x in g)
    den = (t1 - t0) * (g1 - g2) - (t1 - t2) * (g1 - g0)
    if den == 0.0:
        return t1
    num = (t1 - t0) ** 2 * (g1 - g2) - (t1 - t2) ** 2 * (g1 - g0)
    return float(np.clip(t1 - 0.5 * num / den, t0, t2))


def damped_newton(
    system: Callable[[NDArray[np.float64], bool], "Equations"],
    guess: ArrayLike,
    tol: float,
    steps: int = 10,
    accept: float = 0.0,
) -> NDArray[np.float64] | None:
    """Damped Newton on ``system(v, with_jacobian)``: the root, or None.

    The step length is tried on residuals alone, and the Jacobian found where it lands.
    A caller that only needs a guess can pass ``accept``: the residual at which a stalled
    iteration still counts, since the noise of a loose integration can sit above ``tol``.

    Parameters
    ----------
    system : Callable[[NDArray[np.float64], bool], Equations]
        The equations, with their Jacobian on request.
    guess : ArrayLike
        The starting point.
    tol : float
        The residual's norm at convergence.
    steps : int, default 10
        The most steps.
    accept : float, default 0.0
        Residual at which a stalled iteration still counts.

    Returns
    -------
    NDArray[np.float64] | None
        The root, or ``None``.
    """
    v = np.asarray(guess, dtype=float)
    try:
        res = system(v, False)
    except FAILURES:
        return None
    best = float(np.linalg.norm(res))
    for _ in range(steps):
        if best < tol:
            return v
        try:
            _, jac = system(v, True)
            delta = np.linalg.lstsq(jac, res, rcond=None)[0]
        except (*FAILURES, np.linalg.LinAlgError):
            return None
        for scale in (1.0, 0.5, 0.25, 0.125, 0.0625):
            w = v - scale * delta
            try:
                rw = system(w, False)
            except FAILURES:
                continue
            if np.linalg.norm(rw) < best:
                v, res, best = w, rw, float(np.linalg.norm(rw))
                break
        else:
            return v if best < accept else None
    return v if best < max(tol, accept) else None


def draw_from(
    spec: tuple[ArrayLike, ArrayLike] | Sampler, rng: "Generator",
) -> float | NDArray[np.float64]:
    """One sample of a distribution: a function of ``rng``, or ``(low, high)``.

    Parameters
    ----------
    spec : tuple[ArrayLike, ArrayLike] | Sampler
        The distribution.
    rng : Generator
        Generator of the random draws.

    Returns
    -------
    float | NDArray[np.float64]
        The sample.
    """
    if callable(spec):
        return spec(rng)
    lo, hi = (np.asarray(b, dtype=float) for b in spec)
    return rng.uniform(lo, hi)


def scaled_tolerance(tol: float, v: NDArray[np.float64]) -> float:
    """``tol`` relative to the size of the unknowns (absolute while they are below 1):
    costates in the thousands cannot be resolved to 1e-10 absolutely.

    Parameters
    ----------
    tol : float
        The residual's norm at convergence.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The tolerance.
    """
    return tol * max(1.0, float(np.abs(np.asarray(v, dtype=float)).max(initial=0.0)))


def root_budget(method: str, n: int) -> RootBudget:
    """MINPACK's stopping rules with an evaluation budget.

    Parameters
    ----------
    method : str
        ``"hybr"`` or ``"lm"``.
    n : int
        Number of unknowns.

    Returns
    -------
    RootBudget
        The stopping rules.
    """
    if method == "lm":
        return LmBudget(maxiter=int(n))
    return HybrBudget(maxfev=int(n))
