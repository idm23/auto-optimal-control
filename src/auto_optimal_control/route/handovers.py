"""Rule R39's hand-overs: two junctions tied to one instant, and what decides a tie."""

from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import arc_values, junctions, path_problem, structures, tangents
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Leg

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import Solver, Ties


def swapped_pairs(
    ties: "Ties", orders: Sequence[Sequence[tuple[str, int]]],
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Rule R98: when the last three event orders of a settle alternate (the latest
    equal to the one two rounds before, unlike the one between) and differ only by
    adjacent events of different limits (neither a touch) trading places, those
    pairs, not tied yet; else [].

    Parameters
    ----------
    ties : Ties
        The pairs of junctions tied to one instant.
    orders : Sequence[Sequence[tuple[str, int]]]
        The event orders of the settle's solutions.

    Returns
    -------
    list[tuple[tuple[str, int], tuple[str, int]]]
        The pairs.
    """
    if len(orders) < 3:
        return []
    ell, m = orders[-1], orders[-2]
    if orders[-3] != ell or ell == m or len(ell) != len(m):
        return []
    pairs, j = [], 0
    while j < len(ell):
        if ell[j] == m[j]:
            j += 1
            continue
        if (j + 1 < len(ell) and ell[j] == m[j + 1] and ell[j + 1] == m[j]
                and ell[j][1] != ell[j + 1][1] and "touch" not in (ell[j][0], ell[j + 1][0])):
            pairs.append((ell[j], ell[j + 1]))
            j += 2
            continue
        return []
    return [p for p in pairs if p not in ties]


def tie_locked(
    solver: "Solver", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], tol: float = 1e-5,
) -> bool:
    """Rule R39: tie the closest adjacent pair of junctions of different limits
    (neither a touch) that lie within ``tol`` of T, untied so far. True if one was.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    tol : float, default 1e-05
        How near the two must be, as a part of the duration.

    Returns
    -------
    bool
        Whether a pair was tied.
    """
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return False
    times = shoot.event_times(v)
    labels = junctions.event_labels(shoot)
    duration = shoot.unpack(v)[3] - shoot.t0
    best = None
    for j in range(len(times) - 1):
        a, b = labels[j], labels[j + 1]
        gap = abs(times[j + 1] - times[j])
        if (a[1] != b[1] and "touch" not in (a[0], b[0]) and (a, b) not in solver.memory.ties
                and gap <= tol * duration and (best is None or gap < best[0])):
            best = (gap, a, b)
    if best is None:
        return False
    _, a, b = best
    solver.memory.ties.add((a, b))
    solver.diagnostics.fired("R39")
    n = solver.family.kr.CONSTRAINT_NAMES
    solver.log.detail(f"    {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} locked together at a "
                      f"failed step: one junction")
    return True


def tie_group(ties: "Ties", a: tuple[str, int], b: tuple[str, int]) -> None:
    """Rule R101: junctions ``a`` and ``b`` are one instant, and so is every junction
    already tied to either (the group, both ways): R39's rows hold for each adjacent
    pair of the group, whatever the order its members are listed in.

    Parameters
    ----------
    ties : Ties
        The pairs of junctions tied to one instant.
    a : tuple[str, int]
        Kind and limit of one junction.
    b : tuple[str, int]
        Kind and limit of the other.
    """
    group = {a, b}
    for x, y in ties:
        if x in group or y in group:
            group.update((x, y))
    for x in group:
        for y in group:
            if x != y:
                ties.add((x, y))


def crossing_evidence(solver: "Solver", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> None:
    """Rule R101: what a converged solve says about the order of its junctions.

    A solution of a structure that lists ``a`` before ``b`` and puts ``b`` before ``a``
    is evidence against that order; one of a structure listing ``b`` first and putting
    it after ``a`` is evidence against the other. With both, neither order is
    consistent: each order's solution puts the junctions the other way, so they are
    one instant, and are tied (with the junctions already tied to either). The
    evidence of every solve is kept, across the steps of a leg, so a junction crossing
    a tied group back and forth is caught as one crossing a single junction is.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    """
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return
    labels = junctions.event_labels(shoot)
    times = shoot.event_times(np.asarray(v, dtype=float))
    _x0, _lam0, _nu, tf = shoot.unpack(np.asarray(v, dtype=float))
    duration = tf - shoot.t0
    seen = solver.memory.crossed

    def members(label: tuple[str, int]) -> set[tuple[str, int]]:
        return {label} | {y for x, y in solver.memory.ties if x == label}

    for j in range(len(labels) - 1):
        a, b = labels[j], labels[j + 1]
        if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in solver.memory.ties:
            continue
        if not times[j + 1] < times[j] - 1e-9 * duration:
            continue
        for x in members(a):
            for y in members(b):
                seen.add((x, y))
        against = [(x, y) for x in members(a) for y in members(b) if (y, x) in seen]
        if against:
            tie_group(solver.memory.ties, a, b)
            solver.diagnostics.fired("R101")
            n = solver.family.kr.CONSTRAINT_NAMES
            solver.log.detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]}: each order's "
                              "solution puts them the other way: one instant (tied)")


def degenerate_point(
    solver: "Solver",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    s: float,
    leg: Leg,
    ds: float,
    tol: float,
) -> tuple[float, str] | None:
    """Rule R101: at a meeting of two junctions, the structure beyond it from the
    first-order conditions there, not from trial and repair.

    Adjacent junctions of different limits (neither a touch, not tied) whose gap the
    exact tangent closes within the next step meet at ``s*``, found exactly
    (:func:`junctions.land_on_meeting`). There both orders are solutions (the gap has zero
    width), and each has its own exact tangent. If the current order's gap opens again,
    the junctions only touch in time: nothing is done. If the swapped order's opens,
    it is the continuation (Lemma E5), and the step ends just past ``s*`` for the settle
    to take it. If neither opens, each order's solution would put the junctions the
    other way: they are one instant, and are tied (R39's rows). Returns ``(cap, what)``
    with ``what`` in ("swap", "tie"), or None. A meeting is decided once.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    s : float
        Where the route is, on the leg.
    leg : Leg
        The leg's two ends.
    ds : float
        Length of the next step.
    tol : float
        The residual's norm at convergence.

    Returns
    -------
    tuple[float, str] | None
        How long the next step may be and what was done, or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return None
    le0, off0, le1, off1 = leg
    dle = le1 - le0
    doff = np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float)
    v = np.asarray(v, dtype=float)
    t = tangents.exact_tangent(solver, shoot, v, dle, doff)
    if t is None:
        return None
    labels = junctions.event_labels(shoot)
    _x0, _lam0, _nu, tf = shoot.unpack(v)
    duration = tf - shoot.t0
    done = solver.memory.meetings_decided
    best = None
    for j in range(len(labels) - 1):
        a, b = labels[j], labels[j + 1]
        if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in solver.memory.ties:
            continue
        gap, rate = junctions.gap_rate(shoot, v, t, j, j + 1)
        if gap > 0 and rate < 0 and gap / -rate <= ds and (best is None or gap / -rate < best[0]):
            best = (gap / -rate, j)
    if best is None:
        return None
    j = best[1]
    a, b = labels[j], labels[j + 1]
    landed = junctions.land_on_meeting(solver, shoot, v, s, leg, j, j + 1, t, ds, tol)
    if landed is None:
        return None
    v_star, s_star = landed
    key = (a, b, round(s_star, 6))
    if key in done:
        return None
    done.add(key)
    import copy
    here = copy.copy(shoot)
    here.params = tangents.params_at(solver, leg, s_star)
    t_here = tangents.exact_tangent(solver, here, v_star, dle, doff)
    if t_here is None:
        return None
    _, r_here = junctions.gap_rate(here, v_star, t_here, j, j + 1)
    cap = (s_star - s) + 1e-6 * duration / max(abs(r_here), 1e-12)
    if r_here >= 0:
        return None                    # the gap opens again: the junctions only touch
    # The swapped order: the same arcs with the two junctions a hair the other way.
    t_star = shoot.event_times(v_star)[j]
    arcs, values = arc_values.arcs_of(here, v_star)
    eta = 1e-9 * max(duration, 1.0)
    values = [list(val) for val in values]
    for label, shift in ((a, eta), (b, -eta)):
        kind, c = label
        col = 0 if kind == "in" else 1
        cands = [i for i, (k_, c_) in enumerate(arcs) if c_ == c and k_ == "boundary"
                 and np.isfinite(values[i][col])]
        if not cands:
            return None
        i = min(cands, key=lambda i_: abs(values[i_][col] - t_star))
        values[i][col] = t_star + shift
    values = [tuple(val) for val in values]
    try:
        entries, vals = structures.mas_entries(solver, arcs, values)
        swapped = path_problem.smoothed(solver, entries, solver.family.eps_at(le0 + s_star * dle),
                                        np.asarray(off0, dtype=float) + s_star * doff)
        v_sw = swapped.pack_arcs(v_star[:here.n_base], vals)
    except FAILURES:
        return None
    if not isinstance(swapped, MultiArcShooting):
        return None                    # (its arcs make it one)
    ib_sw = junctions.event_near(swapped, v_sw, b, t_star)
    ia_sw = junctions.event_near(swapped, v_sw, a, t_star)
    t_sw = tangents.exact_tangent(solver, swapped, v_sw, dle, doff)
    opens = False
    if t_sw is not None and ia_sw is not None and ib_sw is not None and ib_sw < ia_sw:
        _, r_sw = junctions.gap_rate(swapped, v_sw, t_sw, ib_sw, ia_sw)
        opens = r_sw > 0
    n = solver.family.kr.CONSTRAINT_NAMES
    solver.diagnostics.fired("R101")
    if opens:
        solver.log.detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} meet at s = "
                          f"{s_star:.6f}; the swapped order opens: it continues")
        return cap, "swap"
    tie_group(solver.memory.ties, a, b)
    solver.log.detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} meet at s = "
                      f"{s_star:.6f}; neither order opens: one instant (tied)")
    return cap, "tie"


def tie_crossing(solver: "Solver", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> bool:
    """Rule R39: tie the two junctions that cross most in ``v`` (of different limits,
    neither a touch). True if a new tie was made.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    bool
        Whether a new tie was made.
    """
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return False
    times = shoot.event_times(v)
    labels = junctions.event_labels(shoot)
    if len(times) < 2:
        return False
    j = int(np.argmax([a - b for a, b in pairwise(times)]))
    a, b = labels[j], labels[j + 1]
    if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in solver.memory.ties:
        return False
    solver.memory.ties.add((a, b))
    solver.diagnostics.fired("R39")
    n = solver.family.kr.CONSTRAINT_NAMES
    solver.log.detail(f"    {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} hand over: one junction")
    return True
