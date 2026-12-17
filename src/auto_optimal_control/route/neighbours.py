"""Starting from a neighbour's answer."""

import time
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES, NEIGHBOUR_PATH_TOL
from auto_optimal_control.route.numerics import hermite, root_budget, scaled_tolerance
from auto_optimal_control.route.results import HomotopyResult, HomotopySuccess, Step

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.homotopy import Homotopy


def neighbour_state(
    self: "Homotopy", start: HomotopyResult | None, le: float, scale: NDArray[np.float64],
) -> tuple[MultiArcShooting | SingleShooting, NDArray[np.float64], NDArray[np.float64]] | None:
    """Rule R102: ``(shoot, v, off0)``, the route's start at a neighbour's answer, or None.

    ``start`` is an exact answer of this problem at other parameters. Where each
    limit's ``g`` differs between them by a constant (the limits' values moved, and
    nothing else), this problem at offsets ``off0 = g_here - g_there`` is the
    neighbour's, so its answer solves the route's shooting there; it is polished by
    Newton. Offsets must not be negative (the neighbour's limits are looser).

    Parameters
    ----------
    start : HomotopyResult | None
        The neighbour's answer.
    le : float
        Log10 of the weight the route moves.
    scale : NDArray[np.float64]
        Scale of each limit.

    Returns
    -------
    tuple[MultiArcShooting | SingleShooting, NDArray[np.float64], NDArray[np.float64]] | None
        The shooting problem, the unknowns and the offsets; or ``None``.
    """
    if not isinstance(start, HomotopySuccess):
        return None
    k = self.kr
    n_own = len(self.params)
    here = np.asarray(self.params, dtype=float).copy()
    there = np.asarray(start.params, dtype=float)[:n_own]
    if there.shape != here.shape:
        return None
    zero = np.zeros(self.nc)
    p_here = np.asarray(self.regularized_params(self._eps_at(le), zero, zero), dtype=float)
    try:
        self.params = there
        p_there = np.asarray(self.regularized_params(self._eps_at(le), zero, zero), dtype=float)
    finally:
        self.params = here
    try:
        tr = start.shooting.trajectory(start.solution.v, 7)
    except FAILURES:
        return None
    diffs = np.array([np.asarray(k.constraint(t, z, p_here), dtype=float)
                      - np.asarray(k.constraint(t, z, p_there), dtype=float)
                      for t, z in zip(tr.t, tr.z, strict=True)])
    off0 = diffs.mean(axis=0)
    if np.max(np.abs(diffs - off0)) > 1e-9 * max(1.0, float(np.max(scale))):
        return None                    # not the limits' values alone
    if np.min(off0) < -1e-12 * float(np.max(scale)):
        return None                    # the neighbour's limits are not all looser
    off0 = np.maximum(off0, 0.0)
    try:
        entries = self._entries(start.shooting)
        shoot = self._smoothed(list(entries), self._eps_at(le), off0)
        r = shoot.solve_newton(np.asarray(start.solution.v, dtype=float),
                               tol=scaled_tolerance(1e-10, start.solution.v), max_iterations=12)
    except FAILURES:
        return None
    if not r.success:
        return None
    return shoot, np.asarray(r.v, dtype=float), off0


def from_neighbour(
    self: "Homotopy", start: HomotopyResult | None, params: ArrayLike, tol: float, min_step: float | None = None,
) -> HomotopySuccess | None:
    """The exact extremal at ``params`` continued from ``start``, an exact
    :class:`HomotopyResult` of this problem at other parameters, or None.

    The parameters move on the segment from ``start.params``' own (the problem's
    part of them) to ``params``, the structure ``start.arcs`` held. Each step is an
    exact solve from the last answer, its length halved on failure down to
    ``min_step`` and grown after a success. The end is judged by :meth:`_verdict`.
    A neighbour on a ladder (a thrust above, the same transfer without J2) is
    within a few steps; one whose structure differs fails, and the solve goes on
    from the costate draws.

    Parameters
    ----------
    start : HomotopyResult | None
        The neighbour's answer.
    params : ArrayLike
        Parameter values of the stated problem.
    tol : float
        The residual's norm at convergence.
    min_step : float | None, default None
        The least step, as a part of the segment.

    Returns
    -------
    HomotopySuccess | None
        The extremal, or ``None``.
    """
    if min_step is None:
        min_step = self.neighbour_min_step
    if not isinstance(start, HomotopySuccess):
        return None
    n_own = len(self.problem.params)
    p0 = np.asarray(start.params, dtype=float)[:n_own]
    p1 = np.asarray(params, dtype=float).reshape(-1)
    if p0.shape != p1.shape:
        return None
    kx = self.exact_kernels
    arcs = list(start.arcs or ())
    v = np.asarray(start.solution.v, dtype=float).copy()
    method = "lm" if kx.N_SWITCHING else "hybr"
    sigma, ds, steps = 0.0, 1.0, 0
    prev: tuple[float, NDArray[np.float64]] | None = None
    began = time.perf_counter()

    def shooting_at(s: float) -> MultiArcShooting | SingleShooting:
        self.params = (1 - s) * p0 + s * p1
        px = self.exact_params()
        if arcs:
            return self._multi_arc(kx, px, arcs, max_nfev=self.attempt_nfev,
                                   rtol=self.options.rtol, atol=self.options.atol)
        return SingleShooting(kx, px, rtol=self.options.rtol, atol=self.options.atol)

    # Rule R100: the exact tangent in the parameters at an answer of one arc. The
    # kernels' parameters are affine in the problem's, so their rate is constant.
    exact = getattr(self, "neighbour_tangents", False) and not arcs
    dq = np.zeros(0)
    if exact:
        self.params = p0
        q0 = np.asarray(self.exact_params(), dtype=float)
        self.params = p1
        dq = np.asarray(self.exact_params(), dtype=float) - q0

    def tangent_at(s: float, w: NDArray[np.float64]) -> NDArray[np.float64] | None:
        try:
            _, j_, r_p = shooting_at(s).parameter_jacobian(w)
            t_ = -np.linalg.solve(j_, r_p @ dq)
        except (np.linalg.LinAlgError, *FAILURES):
            return None
        return t_ if np.all(np.isfinite(t_)) else None

    # The first tangent only when the first guess fails: most neighbours are one step
    # from the last answer, and a tangent costs an integration with Phi and Psi.
    tan: NDArray[np.float64] | None = None
    tan_prev: NDArray[np.float64] | None = None
    # The solution's shooting and answer at the last parameters reached.
    last: tuple[MultiArcShooting | SingleShooting, ShootingSolution] | None = None

    try:
        while sigma < 1.0:
            if self._solve_end is not None and time.perf_counter() > self._solve_end:
                return None
            s = min(1.0, sigma + ds)
            # The secant through the last two answers predicts the next one: down a
            # ladder of thrust the revolutions, and with them the final time and the
            # costates, grow by much more than Newton's radius at one step.
            # A guess, or R100's exact one ("exact" with None: its tangent is still
            # to be taken).
            guesses: list[NDArray[np.float64] | tuple[str, NDArray[np.float64] | None]] = (
                [v] if prev is None else [v + (v - prev[1]) * (s - sigma) / (sigma - prev[0])])
            if exact:
                # R100: the cubic Hermite through the last two answers and their exact
                # tangents (O(h^4)), or the Euler step from the first (O(h^2)); the
                # tangent at the start is taken (lazily) after the last answer fails.
                if prev is not None and tan_prev is not None and tan is not None:
                    guesses.insert(0, ("exact", hermite(prev[0], prev[1], tan_prev, sigma,
                                                         v, tan, s)))
                elif tan is not None:
                    guesses.insert(0, ("exact", v + (s - sigma) * tan))
                else:
                    guesses.append(("exact", None))
            if prev is not None and kx.N_SWITCHING:
                # A switch pair born or dying inside the step bends the path: the
                # secant through answers with other switching misleads, the last
                # answer does not (Observation O15).
                guesses.append(v)
            # On the way, the route's tolerance: a nearly singular burn holds a fuel
            # transfer's residual at a few 1e-9 (Observation O15); the end is exact.
            step_tol = tol if s == 1.0 else max(tol, NEIGHBOUR_PATH_TOL)
            last = None
            for guess in guesses:
                if isinstance(guess, tuple):
                    w = guess[1]
                    if w is None:              # the Euler step, its tangent now
                        tan = tangent_at(sigma, v)
                        if tan is None:
                            continue
                        w = v + (s - sigma) * tan
                    self.diagnostics.fired("R100")
                else:
                    w = guess
                try:
                    sh = shooting_at(s)
                    sol = sh.solve(w, method=method, tol=scaled_tolerance(step_tol, w),
                                   budget=root_budget(method, self.attempt_evaluations))
                except FAILURES:
                    continue
                if sol.success:
                    last = (sh, sol)
                    break
            if last is not None:
                sol = last[1]
                prev = (sigma, v)
                sigma, v, steps = s, sol.v, steps + 1
                if exact:
                    tan_prev, tan = tan, (tangent_at(sigma, v) if sigma < 1.0 else None)
                self._detail(f"from the neighbour: {sigma:.4f} after {steps} steps, "
                             f"{time.perf_counter() - began:.1f} s")
                ds = min(2 * ds, 1.0)
                continue
            # Half the step tried, not of ds: a doubled ds clipped at the end would
            # halve to the same end, and the same failing solve would run again.
            ds = (s - sigma) / 2
            if ds < min_step:
                self._say(f"from the neighbour: stalled at {sigma:.3f}")
                return None
        self.params = p1
        if last is None:
            return None
        sh, sol = last
        if not self._accept(sh, sol, scaled_tolerance(tol, v)):
            return None
        cost = self.objective(sh, sol.v)
    except FAILURES:
        return None
    finally:
        self.params = p1
    self._say(f"from the neighbour in {steps} steps")
    return HomotopySuccess(
        solution=sol,
        shooting=sh,
        arcs=tuple(arcs),
        objective=cost, params=sh.params,
        steps=[Step(1.0, np.nan, np.zeros(0), sol.residual_norm)],
        tries=0,
        message=f"exact from a neighbour in {steps} steps",
    )
