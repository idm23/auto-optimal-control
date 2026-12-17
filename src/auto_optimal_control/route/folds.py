"""Folds of the route (Lemma X), and turning back on the other branch."""

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.junctions import control_matrix
from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import ShootingError
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, junctions, tangents
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Fold, RouteState, Settle, SolveStructure
from auto_optimal_control.route.results import arc_id

if TYPE_CHECKING:
    from auto_optimal_control.arcs.records import ShootingSolution
    from auto_optimal_control.route.solver import AtParameters, Solver


def turn_back(
    solver: "Solver", fold: Fold, frac: float, f: float, le0: float, off_start: NDArray[np.float64], target_le: float,
    target_off: NDArray[np.float64], solve_structure: SolveStructure, settle: Settle, state: RouteState,
) -> bool:
    """Rule R44: put the route on the other order's branch of a fold, at a point the
    route has already passed (the side of Lemma X's fold where both orders are
    valid). The seed moves along that branch's tangent from where it was solved.
    True if a solution of that order, in order, is settled there.

    Parameters
    ----------
    solver : Solver
        The solver.
    fold : Fold
        The fold.
    frac : float
        Where the last accepted step ended, on the leg.
    f : float
        Where the failed step aimed.
    le0 : float
        The weight at the leg's start.
    off_start : NDArray[np.float64]
        The offsets there.
    target_le : float
        The weight at its end.
    target_off : NDArray[np.float64]
        The offsets there.
    solve_structure : SolveStructure
        Solves a structure at a point of the route.
    settle : Settle
        Settles a solution there.
    state : RouteState
        The route's state.

    Returns
    -------
    bool
        Whether the route is on the other branch.
    """
    sh_b, v_b, tangent = fold.shoot, fold.v, fold.tangent
    for f_back in (frac, frac + 0.5 * (f - frac), frac + 0.75 * (f - frac)):
        le_b = le0 + f_back * (target_le - le0)
        off_b = off_start + f_back * (np.asarray(target_off, dtype=float) - off_start)
        seed = v_b + (f_back - f) * tangent
        arcs_b, vals_b = arc_values.arcs_of(sh_b, seed)
        try:
            sh, r = solve_structure(arcs_b, vals_b, seed[:sh_b.n_base], le_b, off_b)
        except FAILURES:
            continue
        if not (r.success and isinstance(sh, MultiArcShooting)
                and sh.in_order(r.v, junctions.coincide(solver))):
            continue
        state.backward = True       # no second fold test inside this settle
        try:
            done = settle(sh, r, le_b, off_b, changed=True)
        finally:
            state.backward = False
        if done is None:
            continue
        solver.log.detail(f"    R44: the other order's branch at {f_back:.6f} of the leg "
                          f"(the fold at {f:.6f}); following it back")
        state.shoot, state.v, state.le, state.off = done[0], done[1].v, le_b, off_b
        return True
    solver.log.detail("    R44: the other order's branch could not be taken")
    return False


def fold_rates(
    solver: "AtParameters", shoot: MultiArcShooting, v: NDArray[np.float64], le: float, off: NDArray[np.float64],
    direction: tuple[float, NDArray[np.float64]], first: int, second: int,
) -> tuple[float, float, NDArray[np.float64], float]:
    """Lemma X's quantities for one order: the gap ``t(second) - t(first)`` between two
    events (given as indices in ``shoot.events``), its rate along the route's
    ``direction`` = (d le, d off) per unit step, from the branch's tangent
    ``-J^-1 dR/ds``, the tangent itself, and J's condition after row and column
    equilibration.

    Parameters
    ----------
    solver : AtParameters
        The problem and the values of its parameters.
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    le : float
        Log10 of the weight the route moves.
    off : NDArray[np.float64]
        Offset of each limit.
    direction : tuple[float, NDArray[np.float64]]
        The rates of the weight and of the offsets along the route.
    first : int
        Index of the event that comes first.
    second : int
        Index of the other one.

    Returns
    -------
    tuple[float, float, NDArray[np.float64], float]
        The gap, its rate, the tangent and the condition.
    """
    v = np.asarray(v, dtype=float)
    dle, doff = direction
    at = shoot.linearize(v)
    jac = at.jacobian
    try:
        # dR/ds exact (Lemmas WS and OF, or PM), from this evaluation.
        r_s = tangents.route_rows(solver, shoot, v, dle, np.asarray(doff, dtype=float), at)
    except ValueError as exc:
        # No exact dR/ds (Lemma PM does not cover the structure): no rates either.
        raise ShootingError(f"no exact route derivative: {exc}", "other") from exc
    rows = 1.0 / np.maximum(np.abs(jac).max(axis=1), 1e-300)
    a = jac * rows[:, None]
    cols = 1.0 / np.maximum(np.abs(a).max(axis=0), 1e-300)
    sv = np.linalg.svd(a * cols[None, :], compute_uv=False)
    tangent = -np.linalg.solve(jac, r_s)
    times = shoot.event_times(v)
    gap = float(times[second] - times[first])
    rate = float(tangent[shoot.layout.event_column(second)] - tangent[shoot.layout.event_column(first)])
    return gap, rate, tangent, float(sv[0] / max(sv[-1], 1e-300))


def fold_hypotheses(
    shoot: MultiArcShooting, v: NDArray[np.float64], t_star: float, window: float,
) -> tuple[bool, str]:
    """Whether Lemma X's hypotheses hold at ``t_star``: every arc within ``window`` of it
    rides with its control interior to the box, and the control gradients of the
    limits active there are independent (Lemma B's rank). ``(ok, why)``.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    t_star : float
        Time of the crossing.
    window : float
        How near it arcs are checked.

    Returns
    -------
    tuple[bool, str]
        Whether they hold, and why not.
    """
    k, p = shoot.kernels, shoot.params
    g = control_matrix(shoot)
    if g is None:
        return False, "no constant control matrix"
    segs = shoot.evaluate(v, record=True).segments
    active = set()
    for kind, aid, ta, tb, za, _flags, rr in segs:
        if not (min(ta, tb) <= t_star + window and max(ta, tb) >= t_star - window):
            continue
        for tt, zz in ((ta, za), (tb, rr.z)):
            u = np.asarray(k.control(tt, zz, p) if kind is None
                           else k.boundary_control(arc_id(aid), tt, zz, p), dtype=float)
            lo, hi = (np.asarray(x, dtype=float) for x in k.control_bounds(tt, zz, p))
            if np.any(np.minimum(u - lo, hi - u) <= 1e-9 * np.maximum(hi - lo, 1.0)):
                return False, "a control at its bound at the junction (a corner)"
        if kind == "boundary":
            c_id = arc_id(aid)
            active |= set(k.arc_constraints(c_id)) if c_id >= k.N_CONSTRAINTS else {c_id}
    z_star = next((s.z_start for s in segs if min(s.t_start, s.t_end) <= t_star <= max(s.t_start, s.t_end)), None)
    if z_star is None or not active:
        return True, ""
    grads = []
    for c in sorted(active):
        q = k.CONSTRAINT_ORDERS[c]
        n_x = np.asarray(k.tangency_gradient(c, t_star, z_star, p)[1])
        g_u = g.T @ n_x[q - 1][:k.N_STATES]
        grads.append(g_u / max(np.linalg.norm(g_u), 1e-300))
    sv = np.linalg.svd(np.array(grads), compute_uv=False)
    if len(grads) > g.shape[1] or sv[-1] < 1e-6:
        return False, "the active limits' control gradients are dependent (Lemma B)"
    return True, ""


def fold_check(
    solver: "Solver", history: "Sequence[tuple[MultiArcShooting | SingleShooting, ShootingSolution]]",
    shoot: MultiArcShooting | SingleShooting, sol: "ShootingSolution", le: float, off: NDArray[np.float64],
    direction: tuple[float, NDArray[np.float64]] | None,
) -> Fold | None:
    """Rule R44: whether the crossed solution ``sol`` and an earlier one in ``history``
    (this settle's solutions, same point) are the two orders of one pair of events,
    both crossed, at a fold of Lemma X. Returns the other order's branch to turn back
    on, or None.

    Parameters
    ----------
    solver : Solver
        The solver.
    history : Sequence[tuple[MultiArcShooting | SingleShooting, ShootingSolution]]
        The settle's solutions so far.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    sol : ShootingSolution
        The solution.
    le : float
        Log10 of the weight the route moves.
    off : NDArray[np.float64]
        Offset of each limit.
    direction : tuple[float, NDArray[np.float64]] | None
        The rates of the weight and of the offsets along the route.

    Returns
    -------
    Fold | None
        The fold, or ``None``.
    """
    if direction is None or not isinstance(shoot, MultiArcShooting):
        return None
    mine = junctions.event_labels(shoot)
    times = shoot.event_times(sol.v)
    by_time = [mine[j] for j in sorted(range(len(mine)), key=lambda j_: times[j_])]
    for sh_o, sol_o in reversed(history):
        if not isinstance(sh_o, MultiArcShooting):
            continue                   # no events
        theirs = junctions.event_labels(sh_o)
        if theirs != by_time:
            continue                   # not the order this solution's times ask for
        diff = [j for j in range(len(mine)) if mine[j] != theirs[j]]
        if not (len(diff) == 2 and diff[1] == diff[0] + 1
                and mine[diff[0]] == theirs[diff[1]] and mine[diff[0]][1] != mine[diff[1]][1]):
            return None
        j = diff[0]
        if sh_o.in_order(sol_o.v, junctions.coincide(solver)):
            return None                # the earlier order was not crossed: E5's reorder
        try:
            g_a, a_a, _t_a, c_a = fold_rates(solver, sh_o, sol_o.v, le, off, direction, j, j + 1)
            g_b, a_b, t_b, c_b = fold_rates(solver, shoot, sol.v, le, off, direction, j + 1, j)
        except FAILURES:
            return None
        # Common coordinate: the gap t(theirs[j+1]) - t(theirs[j]); valid >= 0 for the
        # earlier order (A), <= 0 for this one (B).
        if max(c_a, c_b) > solver.settings.fold_condition:
            solver.log.detail(f"    fold test: Jacobian condition {max(c_a, c_b):.1e} (not regular)")
            return None
        t_star = 0.5 * (shoot.event_times(sol.v)[j] + sh_o.event_times(sol_o.v)[j])
        duration = shoot.unpack(sol.v)[3] - shoot.t0
        ok, why = fold_hypotheses(shoot, sol.v, t_star, abs(g_a) + abs(g_b) + 1e-6 * duration)
        if ok:
            ok, why = fold_hypotheses(sh_o, sol_o.v, t_star, abs(g_a) + abs(g_b) + 1e-6 * duration)
        names = [solver.family.kr.CONSTRAINT_NAMES[c] for _, c in theirs[j:j + 2]]
        if not ok:
            solver.log.detail(f"    fold test at {names}: {why}")
            return None
        solver.log.detail(f"    fold test at {[e for e, _ in theirs[j:j + 2]]} {names}: gap rates "
                          f"{a_a:+.2e} and {a_b:+.2e}" + (": a fold (Lemma X)" if a_a * a_b < 0 else ""))
        if a_a * a_b >= 0:
            return None
        return Fold(shoot=shoot, v=np.asarray(sol.v, dtype=float), tangent=t_b,
                    gap=g_b, rate=a_b, key=(tuple(names), round(float(t_star), 3)))
    return None
