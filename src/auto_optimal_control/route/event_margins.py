"""How far a solution is from the next event, and how fast it approaches."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.junctions import rate_of
from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Columns, KernelsAt
from auto_optimal_control.arcs.segments import Front, free_arc, propagate_segment
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import sampling, tangents
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.numerics import parabola_vertex

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import Configured, Solver, Solving


def birth_fraction(
    solver: "Configured",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    overshoot: Mapping[int, float] | None,
    scale: NDArray[np.float64],
    target: float = 2e-4,
    exact: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None,
    span: float | None = None,
) -> float | None:
    """Rule R16: the fraction of an overshooting step at which the first limit's
    peak excess reaches ``target`` (relative to ``scale``), by a secant between the
    consistent solution ``v`` and the overshooting one, or None.

    Before a birth the structure is fixed, and the peak excess is a C^1 function of
    the route parameter with derivative the explicit one at the peak (Lemma N), so
    the secant puts the step within O(ds^2) of the birth. Only the step length
    changes; the step is solved and judged as any other.

    With ``exact`` (:func:`event_margins.margin_rates` at ``v``, R95) and the step's ``span`` in the
    route parameter, the margin's exact rate at the start joins the two values: the
    quadratic through the start's value and slope and the end's value, within O(ds^3).

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    overshoot : Mapping[int, float] | None
        Peak excess of each limit that the step violated.
    scale : NDArray[np.float64]
        Scale of each limit.
    target : float, default 0.0002
        Peak excess to land at, relative to the scale.
    exact : tuple[NDArray[np.float64], NDArray[np.float64]] | None, default None
        The margins at ``v`` and their exact rates.
    span : float | None, default None
        Length of the step.

    Returns
    -------
    float | None
        The fraction, or ``None``.
    """
    if not overshoot:
        return None
    try:
        samples = sampling.free_samples(solver, shoot, v)
    except FAILURES:
        return None
    best = None
    for c, p1 in overshoot.items():
        vals = [g[:, c] for t, g, active in samples if c not in active]
        if not vals:
            continue
        p0 = float(max(np.max(x) for x in vals)) / scale[c]
        if not p1 > target > p0:
            continue
        theta = (target - p0) / (p1 - p0)
        if exact is not None and span and np.isfinite(exact[1][c]):
            # q(theta) = p0 + b theta + a theta^2 with q'(0) = b, q(1) = p1.
            b = float(exact[1][c]) * span / scale[c]
            a = p1 - p0 - b
            roots = np.roots([a, b, p0 - target]) if abs(a) > 1e-14 else (
                [(target - p0) / b] if b else [])
            inside = [float(r.real) for r in np.atleast_1d(roots)
                      if abs(complex(r).imag) < 1e-12 and 0.0 < r.real < 1.0]
            if inside:
                theta = min(inside)
        best = theta if best is None else min(best, theta)
    return None if best is None else float(np.clip(best, 0.05, 0.9))


def split_fraction(
    solver: "Solver", shoot0: MultiArcShooting | SingleShooting, v0: NDArray[np.float64],
    shoot1: MultiArcShooting | SingleShooting, v1: NDArray[np.float64], too_far: float = 1e-3, target: float = 0.1,
) -> float | None:
    """Rule R25: the fraction of a step at which an order-1 arc's density first
    reaches zero inside the arc, or None.

    The step ends at ``(shoot1, v1)``, where the density ``eta`` of some arc is
    negative enough that ``mu`` rises by more than ``too_far`` (relative to
    ``max(1, |mu|)``, the scale of ``exact_solves.verdict``'s check) along the arc; it started
    at ``(shoot0, v0)``, where an arc of the same limit covered that time with
    ``eta > 0`` there. So the event (V4's E3, a split) is inside the step.

    At a fixed time ``t*`` the density is a C^1 function of the route parameter
    while the structure is fixed (V2), so the secant on ``eta(t*)`` between the
    two ends places the step where ``eta(t*) = target * eta_1(t*)``: just past
    the zero, to O(ds^2), with a small rise for Rule R5 to split. Only the
    step length changes; the step is solved and judged as any other.

    Parameters
    ----------
    solver : Solver
        The solver.
    shoot0 : MultiArcShooting | SingleShooting
        The shooting problem where the step started.
    v0 : NDArray[np.float64]
        Its solution.
    shoot1 : MultiArcShooting | SingleShooting
        The shooting problem where it ended.
    v1 : NDArray[np.float64]
        Its solution.
    too_far : float, default 0.001
        Relative rise of the multiplier above which the event is located.
    target : float, default 0.1
        Part of the density at the step's end to land at.

    Returns
    -------
    float | None
        The fraction, or ``None``.
    """
    try:
        new = sampling.densities(solver.family.kr, shoot1, v1)
    except FAILURES:
        return None
    worst = None
    for c, t, eta, rise, mu_max in new:
        if len(eta) == 0 or rise <= too_far * max(1.0, mu_max):
            continue
        j = int(np.argmin(eta))
        if worst is None or rise > worst[0]:
            worst = (rise, c, float(t[j]), float(eta[j]))
    if worst is None:
        return None
    _, c, t_star, eta1 = worst
    if not eta1 < 0.0:
        return None
    try:
        old = sampling.densities(solver.family.kr, shoot0, v0)
    except FAILURES:
        return None
    for c0, t, eta, _, _ in old:
        if c0 != c or len(t) < 2 or not (t[0] <= t_star <= t[-1]):
            continue
        eta0 = float(np.interp(t_star, t, eta))
        if not eta0 > 0.0:
            return None                # the step starts past the event: R5 splits
        memo = solver.memory.split_memo
        solver.memory.split_memo = (c, t_star, eta1)
        if (solver.settings.density_jumps and memo is not None and memo[0] == c
                and abs(memo[1] - t_star) < 1e-3 * (shoot1.unpack(v1)[3] - shoot1.t0)
                and eta1 < 0.5 * memo[2]):
            # Rule R54: the last location put the step where eta(t*) is a tenth of its
            # end value, if eta(t*) is continuous in s. It is not smaller by half: eta
            # jumps at t* where a held-set change sweeps through it (Lemma P), at the
            # base. No shorter step reaches the zero; R5 splits from here.
            solver.diagnostics.fired("R54")
            solver.memory.split_memo = None
            solver.log.detail(f"    {solver.family.kr.CONSTRAINT_NAMES[c]}: density at t = {t_star:.5f} "
                              f"jumps at the base ({memo[2]:.2e}, then {eta1:.2e}): no location")
            return None
        theta = (eta0 - target * eta1) / (eta0 - eta1)
        solver.log.detail(f"    {solver.family.kr.CONSTRAINT_NAMES[c]}: density at t = {t_star:.5f} "
                          f"falls from {eta0:.2e} to {eta1:.2e} over the step")
        return float(np.clip(theta, 0.05, 0.9))
    return None


def margins(
    solver: "Configured", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64],
    arcs: Sequence[tuple[str, int]] = (),
) -> NDArray[np.float64]:
    """Per limit, its largest ``g`` off its arcs (``-inf`` where it has no such
    samples, or is in the structure ``arcs``): the margin to a birth (R64).

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    arcs : Sequence[tuple[str, int]], default ()
        Structure whose limits are left out.

    Returns
    -------
    NDArray[np.float64]
        One margin per limit.
    """
    out = np.full(solver.family.nc, -np.inf)
    own = {c for _, c in arcs}
    for _t, g, active in sampling.free_samples(solver, shoot, v):
        for c in range(solver.family.nc):
            if c in active or c in own or not len(g):
                continue
            out[c] = max(out[c], float(g[:, c].max()))
    return out


def margin_rates(
    solver: "Solving",
    shoot: MultiArcShooting | SingleShooting,
    v: NDArray[np.float64],
    arcs: Sequence[tuple[str, int]],
    tangent: NDArray[np.float64],
    dle: float,
    doff: NDArray[np.float64],
    n_points: int = 801,
) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
    """Per limit, its margin (its largest ``g`` off its arcs, as :func:`event_margins.margins`) and
    the margin's exact rate along the route, ``(m, rate)``; ``rate`` is NaN where it
    cannot be had, and None is returned where nothing can.

    ``tangent`` is ``dv/ds`` (R95's), on a leg that moves ``log10 w`` by ``dle`` and
    the offsets by ``doff`` per unit ``s``. At the peak time ``t*`` the margin's rate
    is ``g_x(z*) dx*/ds - doff_c`` (the envelope theorem: ``dg/dt = 0`` there, so the
    peak's own motion drops out). ``dx*/ds`` is the sensitivity at ``t*``, integrated
    from its segment's start: ``D* (t - ln 10 dle P v)``, the weight's part by Lemma WS
    (scaling the multipliers and ``w`` together leaves the states' flow unchanged), the
    offsets' by Lemma OF (they do not move the flow). One evaluation with the
    Jacobian, and one more integration of the segments that hold a peak, up to it.

    Parameters
    ----------
    solver : Solving
        The solve in progress.
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    arcs : Sequence[tuple[str, int]]
        The structure's arcs.
    tangent : NDArray[np.float64]
        The unknowns' rate along the route.
    dle : float
        The weight's rate, in decades.
    doff : NDArray[np.float64]
        The offsets' rates.
    n_points : int, default 801
        Number of samples.

    Returns
    -------
    tuple[NDArray[np.float64], NDArray[np.float64]] | None
        The margins and their rates, or ``None``.
    """
    if not isinstance(shoot, MultiArcShooting) or tangent is None:
        return None
    if dle and not solver.family.weight_scales:
        return None
    k, p = shoot.kernels, shoot.params
    n = k.N_STATES
    v = np.asarray(v, dtype=float)
    doff = np.asarray(doff, dtype=float)
    direction = np.asarray(tangent, dtype=float)
    if dle:
        direction = direction - np.log(10.0) * dle * (tangents.costate_mask(shoot) * v)
    # The evaluation with the Jacobian: R95's own at this solution when it is the last.
    key = shoot.memo_key(v)
    last = solver.memory.linearization
    at = last[1] if last is not None and last[0] == key else shoot.linearize(v)
    segs, starts = at.evaluation.segments, at.starts
    if len(starts) != len(segs):
        return None
    columns = Columns(len(v))
    own = {c for _, c in arcs}
    duration = segs[-1].t_end - shoot.t0
    tiny = 1e-12 * max(duration, 1.0)
    # The peak of each limit off its arcs, on the samples the checks take (memoized).
    peaks = {}
    for ts, g, active in sampling.free_samples(solver, shoot, v, n_points):
        for c in range(solver.family.nc):
            if c in active or c in own or not len(g):
                continue
            i = int(np.argmax(g[:, c]))
            if c not in peaks or g[i, c] > peaks[c][0]:
                where = 0 if i == 0 else 2 if i == len(ts) - 1 else 1
                t_hat = float(ts[i])
                if where == 1:
                    t_hat = parabola_vertex(ts[i - 1:i + 2], g[i - 1:i + 2, c])
                peaks[c] = (float(g[i, c]), t_hat, where, set(active))
    # Each peak's segment of the evaluation: the one that holds its time and rides
    # its samples' limits (at an end, the one that ends or starts there).
    def held(kind: str | None, aid: int | None) -> set[int]:
        return set(k.arc_constraints(aid)) if kind == "boundary" and aid is not None else set()

    for c, (gmax, t_hat, where, active) in list(peaks.items()):
        found = None
        for j, (kind, aid, ta, tb, *_rest) in enumerate(segs):
            if kind not in (None, "boundary") or held(kind, aid) != active:
                continue
            if ((where == 0 and abs(ta - t_hat) <= tiny) or (where == 2 and abs(tb - t_hat) <= tiny)
                    or (where == 1 and ta - tiny <= t_hat <= tb + tiny)):
                found = j
                break
        if found is None and where != 1:
            # An end sample short of its event: the sample itself, inside a segment.
            for j, (kind, aid, ta, tb, *_rest) in enumerate(segs):
                if (kind in (None, "boundary") and held(kind, aid) == active
                        and ta - tiny <= t_hat <= tb + tiny):
                    found, where = j, 3
                    break
        if found is None:
            del peaks[c]
        else:
            peaks[c] = (gmax, found, t_hat, where)
    m = np.full(solver.family.nc, -np.inf)
    rate = np.full(solver.family.nc, np.nan)
    by_segment = {}
    for c, (gmax, j, t_star, where) in peaks.items():
        m[c] = gmax
        by_segment.setdefault(j, []).append((where, t_star, c))
    n_vec = len(v)
    for j, items in by_segment.items():
        kind, aid, ta, tb, za, flags, _ = segs[j]
        d, dt, dt_end = starts[j]
        # A peak inside the segment is a stationary point of g (the envelope theorem):
        # its time is held. A peak at the segment's start or end is at an event and
        # moves with it: the sensitivity there is the moving end's (dt/dv of the end).
        cur = Front(ta, dt, np.asarray(za, dtype=float), d)
        order = {0: 0, 2: 2}                 # the start first, the end last, by time
        for where, t_star, c in sorted(items, key=lambda it: (order.get(it[0], 1), it[1])):
            if (where in (1, 3) and t_star > cur.t) or (where == 2 and cur.dt is not dt_end):
                t_to, d_to = (tb, dt_end) if where == 2 else (t_star, np.zeros(n_vec))
                try:
                    _, cur = propagate_segment(shoot, kind, aid, cur, t_to, d_to, columns, held=flags)
                except FAILURES:
                    break
            gx = np.asarray(k.tangency_first(c, cur.t, cur.z, p)[1], dtype=float)[0]
            rate[c] = float(gx @ (cur.d[:n] @ direction)) - doff[c]
            if where == 1:
                # From the vertex to the peak by one exact Newton step on dg/dt = 0
                # (the generated rates): the value to second order, and the rate
                # moved by delta d(dg/dt)/ds, with d(dg/dt)/ds = (dg/dt)_z D direction.
                # The weight's part holds too: dg/dt is unchanged when the costates
                # and w scale together (Lemma WS), which cancels its own w-dependence.
                try:
                    m[c], delta, gdz = peak_value(shoot, kind, aid, c, cur.t, cur.z, flags)
                    rate[c] += delta * float(gdz @ (cur.d @ direction))
                except FAILURES:
                    pass
    return m, rate


def peak_value(
    shoot: KernelsAt, kind: str | None, aid: int | None, c: int, t: float,
    z: NDArray[np.float64], flags: Mapping[int, int] | None,
) -> tuple[float, float, NDArray[np.float64]]:
    """``(g_c at its peak near (t, z), delta, d(dg/dt)/dz)``: one Newton step on
    ``gd = dg/dt = 0``, ``delta = -gd / gdd``, and the value to second order,
    ``g + gd delta / 2``, with ``gdd = d^2g/dt^2`` along the segment's flow, exact
    from the generated rates (no step where the curvature is not negative).

    Parameters
    ----------
    shoot : KernelsAt
        The kernels and the parameters.
    kind : str | None
        Kind of the segment's arc, ``None`` if free.
    aid : int | None
        The arc's id.
    c : int
        Index of the limit.
    t : float
        Time near the peak.
    z : NDArray[np.float64]
        States and costates there.
    flags : Mapping[int, int] | None
        The bound each held control is at.

    Returns
    -------
    tuple[float, float, NDArray[np.float64]]
        The value, the step to the peak and the gradient of ``dg/dt``.
    """
    k, p = shoot.kernels, shoot.params
    arc = aid if kind == "boundary" else None
    gd, gt, gz = rate_of(shoot, c, arc, t, z, flags or {}, grad=True)
    if arc is None:
        f = (k.rhs_arc(t, z, p, free_arc(shoot, t, z, flags or {})) if k.N_MODES
             else k.rhs(t, z, p))
    else:
        f = k.boundary_rhs(arc, t, z, p)
    gdd = float(gt + np.asarray(gz, dtype=float) @ np.asarray(f, dtype=float))
    g = float(np.atleast_1d(k.constraint(t, z, p))[c])
    delta = -gd / gdd if gdd < 0.0 else 0.0
    return g + 0.5 * gd * delta, delta, np.asarray(gz, dtype=float)
