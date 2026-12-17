"""The problem at one point of a route: its parameters, its shooting and its cost."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ArcEntry, Tolerances
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.kernels.sampled import running_cost
from auto_optimal_control.route import junctions
from auto_optimal_control.route.constants import FAILURES, PATH_JACOBIAN_RTOL

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.kernels.library import Kernels
    from auto_optimal_control.route.solver import Solving


def shooting(
    solver: "Solving", kernels: "Kernels", params: ArrayLike, arcs: Sequence[ArcEntry], tolerances: Tolerances,
    *, open_end: bool = True, order1_touches: bool | None = None,
) -> MultiArcShooting | SingleShooting:
    """The shooting problem of a structure as the solver's settings have it solved.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    kernels : Kernels
        The compiled kernels.
    params : ArrayLike
        Parameter values of the kernels.
    arcs : Sequence[ArcEntry]
        The structure's arcs; without any, the shooting is single.
    tolerances : Tolerances
        Tolerances of the integration.
    open_end : bool, default True
        Allow an arc ridden to the end of the motion.
    order1_touches : bool | None, default None
        Allow touches of first-order limits; ``None`` for the shooting's default.

    Returns
    -------
    MultiArcShooting | SingleShooting
        The shooting problem.
    """
    if not arcs:
        return SingleShooting(kernels, params, rtol=tolerances.rtol, atol=tolerances.atol)
    on = solver.settings
    shoot = MultiArcShooting(kernels, params, arcs, max_nfev=on.attempt_nfev, open_end=open_end,
                             order1_touches=order1_touches, rtol=tolerances.rtol, atol=tolerances.atol)
    if on.held_interior:
        shoot.held_interior = int(on.held_interior)     # rule R78 (Lemma HE)
    if (on.handover_ties or on.cycle_ties or on.degenerate_points) and solver.memory.ties:
        shoot.tied = junctions.tied_events(solver.memory.ties, shoot)
    if kernels.system.riding is not None and on.riding_nfev:
        shoot.boundary_max_nfev = int(on.riding_nfev)
        if on.riding_stm_nfev:
            shoot.boundary_stm_max_nfev = int(on.riding_stm_nfev)
    return shoot


def exact_shooting(
    solver: "Solving", arcs: Sequence[ArcEntry], params: ArrayLike | None = None, *, open_end: bool = True,
) -> MultiArcShooting | SingleShooting:
    """The exact problem's shooting for a structure, at the solver's parameters by default.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    arcs : Sequence[ArcEntry]
        The structure's arcs.
    params : ArrayLike | None, default None
        Values of the problem's own parameters, when others than the solver's.
    open_end : bool, default True
        Allow an arc ridden to the end of the motion.

    Returns
    -------
    MultiArcShooting | SingleShooting
        The shooting problem.
    """
    own = solver.params if params is None else np.asarray(params, dtype=float)
    return shooting(solver, solver.family.exact_kernels, solver.family.exact_params(own), arcs, solver.options,
                    open_end=open_end)


def smoothed(
    solver: "Solving", arcs: Sequence[ArcEntry], eps: float | None, off: NDArray[np.float64],
) -> MultiArcShooting | SingleShooting:
    """Shooting on the regularized kernels with exact arcs ``arcs`` and penalties off.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    arcs : Sequence[ArcEntry]
        The structure's arcs.
    eps : float | None
        The smoothing weight, ``None`` without one.
    off : NDArray[np.float64]
        Offset of each limit.

    Returns
    -------
    MultiArcShooting | SingleShooting
        The shooting problem.
    """
    p = solver.family.regularized_params(solver.params, eps, np.zeros(solver.family.nc), off)
    opts = solver.settings.path_options
    if solver.settings.path_rtol:
        # Rule R74 (Lemma TB): the route's solves stop at a residual of 1e-6 and its
        # monitors judge at 1e-6 of a scale, so integrating to path_rtol (1e-10) keeps
        # two orders below both; the exact solve keeps its own tolerance.
        opts = Tolerances(rtol=float(solver.settings.path_rtol), atol=float(solver.settings.path_rtol))
    shoot = shooting(solver, solver.family.kr, p, arcs, opts,
                     order1_touches=True if solver.settings.collapsed_touches else None)
    shoot.jacobian_rtol = PATH_JACOBIAN_RTOL
    shoot.tangent_rtol = solver.settings.tangent_rtol
    shoot.fast_residuals = True
    shoot.tangent_junctions = solver.family.kr.system.riding is not None
    shoot.natural_monotonicity = solver.settings.natural_monotonicity
    shoot.theta_abort = 12.0 if solver.settings.hopeless_newton else None
    return shoot


def weight_moved(
    solver: "Solving", sol: "ShootingSolution", le_from: float, le_to: float, tol: float = 1e-10,
) -> "tuple[ShootingSolution, float] | None":
    """Rule R24: the unconstrained solution ``sol`` at secondary weight ``10^le_from``
    carried to ``10^le_to`` by Newton steps along ``log w`` (halved on failure):
    ``(sol, le_to)``, or None. Off the limits the path is smooth in ``w``.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    sol : ShootingSolution
        The solution.
    le_from : float
        Log10 of the weight ``sol`` was solved at.
    le_to : float
        Log10 of the weight wanted.
    tol : float, default 1e-10
        The residual's norm at convergence.

    Returns
    -------
    tuple[ShootingSolution, float] | None
        The solution and its weight, or ``None``.
    """
    le, v, ds, r = le_from, np.asarray(sol.v, dtype=float), le_to - le_from, sol
    while abs(le_to - le) > 1e-12:
        if abs(ds) < 1e-3:
            return None
        nxt = le_to if abs(ds) >= abs(le_to - le) else le + ds
        shoot = smoothed(solver, [], solver.family.eps_at(nxt), np.zeros(solver.family.nc))
        try:
            attempt = shoot.solve_newton(v, tol=tol, max_iterations=12)
        except FAILURES:
            attempt = None
        if attempt is None or not attempt.success:
            ds *= 0.5
            continue
        le, v, r = nxt, attempt.v, attempt
    return r, le_to


def regularized_cost(solver: "Solving", shoot: SingleShooting, v: NDArray[np.float64]) -> float:
    """The cost of a regularized solution, its penalties and smoothing included.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    shoot : SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The cost.
    """
    x0, lam0, _, tf = shoot.unpack(v)
    r = shoot.kernels.propagate(shoot.t0, np.concatenate([x0, lam0]), tf, shoot.params,
                                cost=True, rtol=solver.options.rtol, atol=solver.options.atol)
    xf = r.z[:shoot.kernels.N_STATES]
    return running_cost([r]) + float(solver.family.terminal_cost(tf, list(xf), list(solver.params)))


def objective(solver: "Solving", shooting: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> float:
    """``phi(t_f, x(t_f)) + int L`` of the exact problem at ``v``.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    shooting : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The cost.
    """
    if isinstance(shooting, MultiArcShooting):
        at = shooting.evaluate(v, record=True)
        running = running_cost(s.flow for s in at.segments)
        tf, xf = at.segments[-1].t_end, at.z_end[:shooting.kernels.N_STATES]
    else:
        x0, lam0, _, tf = shooting.unpack(v)
        r = shooting.kernels.propagate(shooting.t0, np.concatenate([x0, lam0]), tf,
                                       shooting.params, cost=True, rtol=solver.options.rtol, atol=solver.options.atol)
        running, xf = running_cost([r]), r.z[:shooting.kernels.N_STATES]
    return running + float(solver.family.terminal_cost(tf, list(xf), list(solver.params)))
