"""Path solves of one structure, and steps in an arc's width near its birth or death."""

from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, path_problem, structures, tangents
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import RouteState
from auto_optimal_control.route.numerics import root_budget

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.route.solver import Limits, Solver


def solve_structure(
    solver: "Solver",
    arcs: Sequence[tuple[str, int]],
    values: Sequence[Sequence[float | NDArray[np.float64]]],
    base: NDArray[np.float64],
    le: float,
    off: NDArray[np.float64],
    path_tol: float,
    state: RouteState | None = None,
) -> "tuple[MultiArcShooting | SingleShooting, ShootingSolution]":
    """The path problem at ``(le, off)`` with structure ``(arcs, values)``, solved
    from ``base``: ``(shoot, sol)``. ``state.solves`` counts the solves.

    Parameters
    ----------
    solver : Solver
        The solver.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    values : Sequence[Sequence[float | NDArray[np.float64]]]
        The values of each arc.
    base : NDArray[np.float64]
        The unknowns without arcs.
    le : float
        Log10 of the weight the route moves.
    off : NDArray[np.float64]
        Offset of each limit.
    path_tol : float
        The residual's norm at convergence.
    state : RouteState | None, default None
        The route's state.

    Returns
    -------
    tuple[MultiArcShooting | SingleShooting, ShootingSolution]
        The shooting problem and the result.
    """
    entries, values = structures.mas_entries(solver, arcs, values)
    sh = path_problem.smoothed(solver, entries, solver.family.eps_at(le), off)
    guess = sh.pack_arcs(base, values) if arcs else np.asarray(base, dtype=float)
    if state is not None:
        state.solves += 1
    if isinstance(sh, MultiArcShooting) and sh.structure.rides_an_end:
        # On an arc that reaches a fixed end on the limit, the terminal row and the
        # riding say the same thing: rank-deficient, which needs the damped solver.
        return sh, sh.solve_damped(guess, tol=path_tol, max_steps=40, max_seconds=30.0)
    budget = root_budget("hybr", solver.settings.path_evaluations)
    if solver.family.kr.system.riding is not None:
        # Limits ridden at run time make every evaluation dear: a cheap attempt
        # first, and only a step that gets close earns the slower solve.
        reject = solver.memory.reject_theta
        carried = solver.memory.carried
        key = (repr(entries), len(guess))
        # Rule R61 (Lemma AC): the last Jacobian of this structure starts the chord.
        j0 = carried.get(key) if solver.settings.carry_jacobian else None
        r = sh.solve_chord(guess, tol=path_tol, reject_theta=reject, jacobian=j0)
        if solver.settings.carry_jacobian and r.jacobian is not None and r.success:
            carried.clear()
            carried[key] = r.jacobian
        if r.too_far:
            return sh, r               # Rule R37: a shorter step, not a slower solve
        if (not r.success and r.residual_norm >= 1e5 and solver.settings.edge_exits and arcs
                and isinstance(sh, MultiArcShooting)):
            # The seed did not propagate. If an arc rides past the edge of the
            # holdable set, its exit is pulled in to the edge (Lemma I).
            pulled = sh.pull_in_exits(guess)
            if pulled is not None:
                solver.diagnostics.fired("R8")
                solver.log.detail("    exits pulled in to the edge of the holdable set")
                guess = pulled
                if state is not None:
                    state.solves += 1
                r = sh.solve_chord(guess, tol=path_tol)
        reach = max(solver.settings.path_fallback, float(solver.settings.path_newton_reach)
                    if solver.settings.path_newton else 0.0)
        if r.success or not r.residual_norm < reach:
            return sh, r
        if solver.settings.path_newton:
            # Rule R90 (Lemma AC): the chord failed on its carried Jacobian's
            # contraction; Newton with a fresh Jacobian at each iterate and a line
            # search on ||R|| takes a few Jacobians where MINPACK's Broyden updates
            # take a hundred evaluations or more. MINPACK follows if it fails.
            if state is not None:
                state.solves += 1
            nr = sh.solve_line_newton(guess, tol=path_tol)
            if nr.success:
                solver.diagnostics.fired("R90")
                return sh, nr
        if not r.residual_norm < solver.settings.path_fallback:
            return sh, r               # MINPACK only near the answer, as before
    r = sh.solve(guess, tol=path_tol, budget=budget)
    if (not r.success and r.residual_norm < 1e-2 and arcs and sh.tangent_junctions):
        # A control at its bound at a junction jumps there: H continuity, not tangency.
        if state is not None:
            state.solves += 1
        sh.tangent_junctions = False
        alt = sh.solve(guess, tol=path_tol, budget=budget)
        if alt.success:
            return sh, alt
        sh.tangent_junctions = True
    return sh, r


def width_step(
    solver: "Solver", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], frac: float,
    point: Callable[[float], tuple[float, NDArray[np.float64]]], factor: float, tol: float,
    iterations: int = 10, guess: tuple[NDArray[np.float64], float] | None = None, arc: int | None = None,
) -> tuple[NDArray[np.float64], float, int, float, float] | None:
    """Rule R2: a step in a young arc's width, with the route's parameter solved for.

    Near a birth (or death) of an order-1 arc its width moves like the square root
    of the route's parameter (Lemma E), so steps in the parameter stall while steps
    in the width are regular. The narrowest finite order-1 arc's width is set to
    ``factor`` times its current value and the system ``[Phi(v; s), w - w_target]``
    is solved for ``(v, s)``, with ``point(s) = (le, off)`` the route's line.
    ``guess`` is a predicted ``(v, s)`` to start from, ``arc`` the arc's index.
    Returns ``(v, s, arc, w, w_target)`` or None.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    frac : float
        Where the route is, on the leg.
    point : Callable[[float], tuple[float, NDArray[np.float64]]]
        The weight and the offsets at a point of the leg.
    factor : float
        How much the width grows or shrinks.
    tol : float
        The residual's norm at convergence.
    iterations : int, default 10
        The most Newton steps.
    guess : tuple[NDArray[np.float64], float] | None, default None
        The unknowns and the point on the leg to start from.
    arc : int | None, default None
        Index of the arc (default: the narrowest).

    Returns
    -------
    tuple[NDArray[np.float64], float, int, float, float] | None
        The unknowns, the point on the leg, the arc's index, its width and its new width; or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting):
        return None
    duration = shoot.unpack(v)[3] - shoot.t0
    best: tuple[int, float, slice] | None = None
    st = shoot.structure
    for i, ((kind, _c, q), sl) in enumerate(zip(shoot.arcs, shoot.layout.slices, strict=True)):
        if kind != "boundary" or q != 1 or i in st.started or i in st.open:
            continue
        if arc is not None and i != arc:
            continue
        w = float(v[sl.start + 1] - v[sl.start])
        if 0 < w < 0.05 * duration and (best is None or w < best[1]):
            best = (i, w, sl)
    if best is None:
        return None
    i, w, sl = best
    target = factor * w
    p_saved = shoot.params.copy()

    def params(sv: float) -> NDArray[np.float64]:
        le, off = point(sv)
        family = solver.family
        return family.regularized_params(solver.params, family.eps_at(le), np.zeros(family.nc), off)

    # The route's line: point(s) is linear in s, so its direction is the difference
    # of two points.
    (le_a, off_a), (le_b, off_b) = point(0.0), point(1.0)
    dle, doff = le_b - le_a, np.asarray(off_b, dtype=float) - np.asarray(off_a, dtype=float)

    def resid(
        x: NDArray[np.float64], jac: bool,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64] | None, NDArray[np.float64] | None]:
        shoot.params = params(float(x[-1]))
        col = None
        if jac:
            at = shoot.linearize(x[:-1])
            res, jac_full = at.residual, at.jacobian
            try:
                # dR/ds exact (Lemmas WS and OF, or PM).
                col = tangents.route_rows(solver, shoot, x[:-1], dle, doff, at)
            except ValueError:
                col = None
        else:
            res, jac_full = shoot.residual(x[:-1]), None
        row = x[sl.start + 1] - x[sl.start] - target
        return np.append(res, row), jac_full, col

    if guess is not None:
        x = np.append(np.asarray(guess[0], dtype=float), float(guess[1]))
    else:
        x = np.append(np.asarray(v, dtype=float), frac)
    mid = 0.5 * (x[sl.start] + x[sl.start + 1])
    x[sl.start], x[sl.start + 1] = mid - 0.5 * target, mid + 0.5 * target
    try:
        for _ in range(iterations):
            res, jac_full, col = resid(x, True)
            err = float(np.linalg.norm(res))
            if not np.isfinite(err):
                return None
            if err < tol:
                break
            if col is None:
                return None            # no exact dR/ds (Lemmas WS, OF and PM): no step
            n = len(x) - 1
            a = np.zeros((n + 1, n + 1))
            a[:n, :n] = jac_full
            a[:n, n] = col
            a[n, sl.start + 1], a[n, sl.start] = 1.0, -1.0
            dx = np.linalg.lstsq(a, -res, rcond=None)[0]
            step = 1.0
            for _ in range(6):
                try:
                    r_t = resid(x + step * dx, False)[0]
                    if np.linalg.norm(r_t) < (1 - 0.25 * step) * err:
                        break
                except FAILURES:
                    pass
                step *= 0.5
            else:
                return None
            x = x + step * dx
        else:
            return None
    except FAILURES:
        return None
    finally:
        shoot.params = p_saved
    solver.diagnostics.fired("R2")
    solver.log.detail(f"    width step: arc {i} from {w:.3e} to {target:.3e}, route parameter "
                      f"{frac:.6f} -> {x[-1]:.6f}")
    return x[:-1], float(x[-1]), i, w, target


def order2_death(
    limits: "Limits",
    shoot0: MultiArcShooting | SingleShooting,
    v0: NDArray[np.float64],
    shoot1: MultiArcShooting | SingleShooting,
    v1: NDArray[np.float64],
) -> tuple[int, float] | None:
    """Rule R50: ``(arc index, theta)`` for the order-2 arc of ``v0``'s structure whose
    width is positive at ``v0`` and has crossed zero at ``v1`` (the same structure, one
    step on), earliest first; ``theta`` is the secant's zero in the step (Lemma E'':
    the width is linear in the route parameter). None if no arc died.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot0 : MultiArcShooting | SingleShooting
        The shooting problem before the step.
    v0 : NDArray[np.float64]
        Its solution.
    shoot1 : MultiArcShooting | SingleShooting
        The shooting problem after it.
    v1 : NDArray[np.float64]
        Its solution.

    Returns
    -------
    tuple[int, float] | None
        The arc's index and the part of the step, or ``None``.
    """
    if not (isinstance(shoot0, MultiArcShooting) and isinstance(shoot1, MultiArcShooting)):
        return None
    a0, val0 = arc_values.arcs_of(shoot0, v0)
    a1, val1 = arc_values.arcs_of(shoot1, v1)
    if a0 != a1:
        return None
    duration = shoot1.unpack(v1)[3] - shoot1.t0
    best = None
    for i, ((kind, c), x0, x1) in enumerate(zip(a0, val0, val1, strict=True)):
        if kind != "boundary" or limits.CONSTRAINT_ORDERS[c] < 2:
            continue
        if i in shoot0.structure.open or i in shoot0.structure.started:
            continue
        w0, w1 = float(x0[1] - x0[0]), float(x1[1] - x1[0])
        if not (w0 > 1e-6 * duration and w1 < 1e-6 * duration):
            continue
        th = w0 / (w0 - w1)
        if 0.0 < th < 1.0 and (best is None or th < best[1]):
            best = (i, th)
    return best


def death_points(
    limits: "Limits",
    shoot: MultiArcShooting | SingleShooting,
    v1: NDArray[np.float64],
    v0: NDArray[np.float64],
    s1: float,
    s0: float,
    s_fail: float,
) -> list[tuple[int, float]]:
    """Rule R17: ``[(arc index, s*)]`` for finite order-1 arcs that shrink from ``v1``
    (at ``s1``) to ``v0`` (at ``s0``) and, by a secant in ``w^2``, die before
    ``s_fail``, the step that failed; earliest death first.

    By Lemma E an arc's width obeys ``s - s* = kappa w^2 + O(w^3)`` near its birth
    or death, with the branch smooth in ``w``: so ``w^2`` is C^1 in ``s`` with a
    nonzero slope, and the secant through two points of the path finds ``s*`` to
    ``O(ds^2)``. Past ``s*`` the arc is gone; the step without it is solved and
    judged as any other.

    Parameters
    ----------
    limits : Limits
        The names and orders of the path constraints.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v1 : NDArray[np.float64]
        The solution at ``s1``.
    v0 : NDArray[np.float64]
        The solution at ``s0``.
    s1 : float
        The earlier point of the leg.
    s0 : float
        The last accepted point.
    s_fail : float
        Where the failed step aimed.

    Returns
    -------
    list[tuple[int, float]]
        The arc's index and the point of its death, earliest first.
    """
    if not isinstance(shoot, MultiArcShooting) or not s0 > s1:
        return []
    a0, val0 = arc_values.arcs_of(shoot, v0)
    a1, val1 = arc_values.arcs_of(shoot, v1)
    if a0 != a1:
        return []
    duration = shoot.unpack(v0)[3] - shoot.t0
    out = []
    for i, ((kind, c), x0, x1) in enumerate(zip(a0, val0, val1, strict=True)):
        if kind != "boundary" or limits.CONSTRAINT_ORDERS[c] != 1 or len(x0) < 2:
            continue
        if i in shoot.structure.open or i in shoot.structure.started:
            continue                   # an arc run out to an end has no death
        w0, w1 = float(x0[1] - x0[0]), float(x1[1] - x1[0])
        if not (w1 > w0 > 0 and w0 < 0.05 * duration):
            continue
        s_star = s0 + (s0 - s1) * w0 ** 2 / (w1 ** 2 - w0 ** 2)
        if s0 < s_star < s_fail:
            out.append((i, s_star))
    return sorted(out, key=lambda e: e[1])


def width_moves(
    solver: "Solver",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    frac: float,
    point: Callable[[float], tuple[float, NDArray[np.float64]]],
    tol: float,
) -> Iterator[tuple[NDArray[np.float64], float, int | None]]:
    """Rule R2's moves at a stall, from Lemma E's normal form ``s = s* + kappa w^2``.

    A step to half the young arc's width tells which side of the event the route is
    on. If ``s`` moves forward the arc is dying: ``w^2`` is linear in ``s``, so the
    death is at ``s* = s_half + (s_half - s) / 3``; the moves are the structure
    without the arc just past ``s*``, then the half step. If ``s`` moves back the
    arc is being born: ``kappa`` and ``s*`` from the two points predict ``s`` at
    ``1.5 w``, and ``v`` is predicted linearly in ``w`` (the branch is smooth in
    ``w``). Yields ``(v, s, dropped arc or None)``, best first.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    frac : float
        Where the route is, on the leg.
    point : Callable[[float], tuple[float, NDArray[np.float64]]]
        The weight and the offsets at a point of the leg.
    tol : float
        The residual's norm at convergence.

    Yields
    ------
    tuple[NDArray[np.float64], float, int | None]
        The unknowns, the point on the leg and the arc dropped (``None`` if none is).
    """
    half = width_step(solver, shoot, v, frac, point, 0.5, tol)
    if half is None:
        return
    v_h, s_h, i, w0, w_h = half
    if s_h > frac:
        s_star = s_h + (s_h - frac) * w_h ** 2 / (w0 ** 2 - w_h ** 2)
        beyond = s_star + 0.25 * (s_star - frac)
        if s_star < 1.0:
            solver.diagnostics.fired("R2 death")
            solver.log.detail(f"    width steps: arc {i} dies at s = {s_star:.6f}; past it without")
            yield v, min(beyond, 1.0), i
        yield v_h, s_h, None
        return
    kappa = (frac - s_h) / (w0 ** 2 - w_h ** 2)
    if not kappa > 0:
        return
    s_star = frac - kappa * w0 ** 2
    w_t = 1.5 * w0
    s_t = s_star + kappa * w_t ** 2
    v_t = v + (v - v_h) * (w_t - w0) / (w0 - w_h)
    grown = width_step(solver, shoot, v, frac, point, 1.5, tol, guess=(v_t, float(s_t)), arc=i)
    if grown is not None and frac < grown[1] <= 1.0:
        solver.diagnostics.fired("R2 birth")
        yield grown[0], grown[1], None
