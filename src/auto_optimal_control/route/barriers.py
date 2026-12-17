"""The barrier route (rule R104)."""

import time
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.pontryagin import BARRIER_POWER
from auto_optimal_control.route import exact_candidates, path_problem, reading
from auto_optimal_control.route.constants import BARRIER_CLEARANCE, BARRIER_NODES, BARRIER_RAMP, BARRIER_START, FAILURES
from auto_optimal_control.route.results import BarrierState, Step

if TYPE_CHECKING:
    from numpy.random import Generator

    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.route.solver import Solver


def barrier_route(
    solver: "Solver",
    sol: "ShootingSolution",
    eps0: float | None,
    s_max: float,
    steps: list[Step],
    tol: float,
    n_jitter: int,
    rng: "Generator",
) -> "tuple[float, MultiArcShooting, ShootingSolution] | None":
    """The barrier route (rule R104, Lemma IP): from the unconstrained regularized
    solution ``sol`` at ``eps0``, the interior-penalty problem (:func:`barrier`) is
    followed while the limits tighten to their true values, then while the barrier
    weights and ``eps`` fall together; from each solution at the true limits the
    structure is read where the margins are small, and its candidates are solved
    exactly. Returns ``(J, shoot, sol)`` or None.

    1. **Start.** Each limit's offset starts ``BARRIER_CLEARANCE`` of its scale
       above the unconstrained solution's peak, so that solution is strictly
       interior, and its barrier weight is brought up, over ``BARRIER_RAMP``
       decades, until the barrier's cost there is ``BARRIER_START`` of the cost
       (or as far as it goes).
    2. **Tighten.** The offsets fall to zero with the barrier weights held.
    3. **Sharpen.** The barrier weights fall, and ``eps`` with them, by up to
       ``s_max`` decades.

    Each phase steps adaptively (grown by half after a success, halved after a
    failure, with a secant predictor); a step whose solution crosses a limit has
    left the barrier problem's domain and counts as a failure. The route has
    ``barrier_seconds``.

    Parameters
    ----------
    solver : Solver
        The solver.
    sol : ShootingSolution
        The solution.
    eps0 : float | None
        The smoothing weight ``sol`` was solved at.
    s_max : float
        Decades the smoothing weight falls.
    steps : list[Step]
        The route's log, which this adds to.
    tol : float
        The residual's norm at convergence.
    n_jitter : int
        How many times each candidate is retried with perturbed times.
    rng : Generator
        Generator of the random draws.

    Returns
    -------
    tuple[float, MultiArcShooting, ShootingSolution] | None
        The cost, the shooting problem and the solution; or ``None``.
    """
    started = time.perf_counter()
    kb = solver.family.barrier_kernels
    deadline = time.perf_counter() + solver.settings.barrier_seconds
    solver.log.say(f"barrier: kernels in {time.perf_counter() - started:.1f} s")
    started = time.perf_counter()
    le0 = float(np.log10(eps0)) if solver.family.bang_bang else 0.0
    zero = np.zeros(solver.family.nc)
    shoot0 = SingleShooting(solver.family.kr, solver.family.regularized_params(solver.params,
        eps0 if solver.family.bang_bang else None, zero), rtol=solver.options.rtol, atol=solver.options.atol)
    x0, lam0, _, tf = shoot0.unpack(sol.v)
    tr = solver.family.kr.trajectory(shoot0.t0, np.concatenate([x0, lam0]), tf, shoot0.params,
                                     n_points=2001, rtol=solver.options.rtol, atol=solver.options.atol)
    t, g = tr.t, tr.g
    scale = np.maximum(np.maximum(g.max(axis=0) - g.min(axis=0), np.abs(g.max(axis=0))),
                       1e-12)
    off0 = np.maximum(g.max(axis=0) + BARRIER_CLEARANCE * scale, 0.0)
    cost = abs(path_problem.regularized_cost(solver, shoot0, sol.v)) or 1.0
    b = np.array([np.trapezoid((off0[c] - g[:, c]) ** (-float(BARRIER_POWER)), t)
                  for c in range(solver.family.nc)])
    delta_ref = cost / np.maximum(b, 1e-300)
    path_tol = max(tol, 1e-6)

    def params_at(le: float, ld: float, s: float) -> NDArray[np.float64]:
        eps = 10.0 ** le if solver.family.bang_bang else None
        return solver.family.regularized_params(solver.params, eps, delta_ref * 10.0 ** ld, off0 * (1.0 - s))

    def shooting_at(point: tuple[float, float, float]) -> MultiArcShooting:
        # Multiple shooting: forward in time a barrier pushes its costates toward the
        # limit (Lemma IP's remark), so a sweep from t0 alone runs into it unless its
        # costates are nearly exact; nodes bound how far each sweep runs.
        return MultiArcShooting(kb, params_at(*point), (), nodes=BARRIER_NODES, max_nfev=solver.settings.attempt_nfev,
                                rtol=solver.options.rtol, atol=solver.options.atol)

    def solve_at(
        point: tuple[float, float, float], guesses: Sequence[NDArray[np.float64]],
    ) -> "tuple[MultiArcShooting, ShootingSolution] | None":
        sh = shooting_at(point)
        for guess in guesses:
            try:
                r = sh.solve(guess, tol=path_tol)
            except FAILURES as e:
                solver.log.detail(f"    barrier at {point}: {type(e).__name__}: {e}")
                continue
            if not r.success:
                solver.log.detail(f"    barrier at {point}: residual {r.residual_norm:.3g}, "
                                  f"failures {sh.failures}")
                continue
            crossed = sh.constraint_violation(r.v)
            if (crossed > 0).any():
                solver.log.detail(f"    barrier at {point}: crosses by {crossed}")
                continue
            return sh, r
        return None

    # The unconstrained answer, with the node values its trajectory takes.
    lo = float(np.log10(BARRIER_START)) - BARRIER_RAMP
    ms = shooting_at((le0, lo, 0.0))
    duration0 = tr.t[0]
    times = [duration0 + j / BARRIER_NODES * (tf - duration0) for j in range(1, BARRIER_NODES)]
    z_nodes = np.array([[np.interp(tj, tr.t, tr.z[:, i])
                         for i in range(tr.z.shape[1])] for tj in times])
    v_start = ms.with_nodes(ms.pack_arcs(sol.v, []), z_nodes)
    state = BarrierState(v_start)
    hits = []

    def attempt(sh: MultiArcShooting, r: "ShootingSolution", point: tuple[float, float, float]) -> bool:
        le, ld, _s = point
        eps = 10.0 ** le if solver.family.bang_bang else np.nan
        step = Step(le0 - le, eps, delta_ref * 10.0 ** ld, r.residual_norm)
        steps.append(step)
        read = reading.read(solver, sh, r.v, barrier_scale=scale)
        accepted, tried, _ = exact_candidates.attempt(solver, read, r.v[:sh.n_base], n_jitter, rng, tol)
        step.candidates = tried
        on = [kb.CONSTRAINT_NAMES[c] for c, sp_ in enumerate(read.violated) if sp_]
        solver.log.say(f"  barrier {time.perf_counter() - started:5.1f} s: eps = {eps:.3g}  "
                       f"delta x {10.0 ** ld:.3g}  limits on: "
                       f"{', '.join(on) or 'none'}  candidates tried: {tried}, "
                       f"accepted: {len(accepted)}")
        if accepted:
            step.accepted = True
            hits.extend(accepted)
        return bool(accepted)

    def walk(
        path: Callable[[float], tuple[float, float, float]],
        ds: float,
        ds_min: float,
        on_step: "Callable[[MultiArcShooting, ShootingSolution, tuple[float, float, float]], bool] | None" = None,
    ) -> bool:
        """Follow ``path(sigma)`` from 0 to 1: True at its end (or when ``on_step``
        says so), False when a step falls below ``ds_min`` or time runs out."""
        sigma, state.prev = 0.0, None
        while sigma < 1.0:
            if time.perf_counter() > deadline:
                return False
            d = min(ds, 1.0 - sigma)
            v, prev = state.v, state.prev
            guesses = [v]
            if prev is not None:
                guesses.insert(0, v + (v - prev[0]) * d / prev[1])
            got = solve_at(path(sigma + d), guesses)
            if got is None:
                ds = d / 2
                if ds < ds_min:
                    return False
                continue
            sh, r = got
            state.prev, state.v = (v, d), r.v
            sigma += d
            ds = min(d * 1.5, 0.5)
            if on_step is not None and on_step(sh, r, path(sigma)):
                return True
        return True

    # 1. Start: the barrier problem at the loose offsets, from the unconstrained
    # answer, with the barrier weights brought up from where they hardly act.
    got = solve_at((le0, lo, 0.0), [state.v])
    if got is None:
        solver.log.say("barrier: no solve at the start")
        return None
    state.v = got[1].v
    reached = [lo]

    def ramped(sh_: MultiArcShooting, r_: "ShootingSolution", point: tuple[float, float, float]) -> bool:
        reached[0] = point[1]
        return False

    walk(lambda s_: (le0, lo + s_ * BARRIER_RAMP, 0.0), 0.25, 1e-3, ramped)
    ld0 = reached[0]
    solver.log.say(f"barrier {time.perf_counter() - started:.1f} s: offsets from "
                   f"{np.round(off0 / scale, 3)} of their scales, "
                   f"delta {10.0 ** ld0:.3g} of the cost there")
    # 2. Tighten the limits to their true values.
    if not walk(lambda s_: (le0, ld0, s_), 0.25, 1e-4):
        solver.log.say("barrier: the offsets stalled")
        return None
    point = (le0, ld0, 1.0)
    sh = shooting_at(point)
    r = sh.solve(state.v, tol=path_tol)
    if r.success and attempt(sh, r, point):
        return min(hits, key=lambda a: a[0])
    # 3. Sharpen: the barrier weights fall, and eps with them.
    dec = float(s_max)
    walk(lambda s_: (le0 - s_ * dec if solver.family.bang_bang else le0, ld0 - s_ * dec, 1.0),
         0.5 / dec, 1e-3 / dec, attempt)
    if hits:
        return min(hits, key=lambda a: a[0])
    return None
