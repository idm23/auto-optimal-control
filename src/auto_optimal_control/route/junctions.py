"""The order of junctions: crossings, meetings and ties."""

from collections.abc import Sequence
from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.records import Tolerances
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Leg

if TYPE_CHECKING:
    from auto_optimal_control.homotopy import Homotopy


def event_labels(shoot: MultiArcShooting) -> list[tuple[str, int]]:
    """Each event of ``shoot`` as ``(kind, limit)``: ``("out", c)``, ``("in", c)``...

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.

    Returns
    -------
    list[tuple[str, int]]
        One label per event.
    """
    return [(ev, shoot.arcs[i][1]) for ev, i in shoot.events]


def swapped_pairs(
    self: "Homotopy", orders: Sequence[Sequence[tuple[str, int]]],
) -> list[tuple[tuple[str, int], tuple[str, int]]]:
    """Rule R98: when the last three event orders of a settle alternate (the latest
    equal to the one two rounds before, unlike the one between) and differ only by
    adjacent events of different limits (neither a touch) trading places, those
    pairs, not tied yet; else [].

    Parameters
    ----------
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
    return [p for p in pairs if p not in self._ties]


def tied_events(self: "Homotopy", shoot: MultiArcShooting) -> set[int]:
    """Rule R39: the indices of ``shoot``'s events tied to the next one.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.

    Returns
    -------
    set[int]
        The indices.
    """
    labels = self._event_labels(shoot)
    return {j for j in range(len(labels) - 1)
            if (labels[j], labels[j + 1]) in self._ties and labels[j][0] != "touch"}


def tie_locked(
    self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64], tol: float = 1e-5,
) -> bool:
    """Rule R39: tie the closest adjacent pair of junctions of different limits
    (neither a touch) that lie within ``tol`` of T, untied so far. True if one was.

    Parameters
    ----------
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
    labels = self._event_labels(shoot)
    duration = shoot.unpack(v)[3] - shoot.t0
    best = None
    for j in range(len(times) - 1):
        a, b = labels[j], labels[j + 1]
        gap = abs(times[j + 1] - times[j])
        if (a[1] != b[1] and "touch" not in (a[0], b[0]) and (a, b) not in self._ties
                and gap <= tol * duration and (best is None or gap < best[0])):
            best = (gap, a, b)
    if best is None:
        return False
    _, a, b = best
    self._ties.add((a, b))
    self.diagnostics.fired("R39")
    n = self.kr.CONSTRAINT_NAMES
    self._detail(f"    {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} locked together at a "
                 f"failed step: one junction")
    return True


def event_time_gradient(self: "Homotopy", shoot: MultiArcShooting, j: int) -> NDArray[np.float64]:
    """The gradient of event ``j``'s time in ``shoot``'s unknowns: one unit entry (the
    junction times are unknowns).

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    j : int
        Index of the event.

    Returns
    -------
    NDArray[np.float64]
        The gradient.
    """
    ev, i = shoot.events[j]
    sl = shoot._arc_slices[i]
    at = (0 if i in shoot._started else 1) if ev == "out" else 0
    e = np.zeros(shoot.n_unknowns)
    e[sl.start + at] = 1.0
    return e


def event_near(
    self: "Homotopy", shoot: MultiArcShooting, v: NDArray[np.float64], label: tuple[str, int], t_star: float,
) -> int | None:
    """The index of the event of ``shoot`` labelled ``label`` nearest ``t_star`` (a
    limit can have several arcs), or None.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    label : tuple[str, int]
        The event's kind and limit.
    t_star : float
        The time.

    Returns
    -------
    int | None
        The index, or ``None``.
    """
    labels = self._event_labels(shoot)
    times = shoot.event_times(v)
    hits = [j for j, lab in enumerate(labels) if lab == label]
    return min(hits, key=lambda j: abs(times[j] - t_star)) if hits else None


def gap_rate(
    self: "Homotopy", shoot: MultiArcShooting, v: NDArray[np.float64], tangent: NDArray[np.float64], ia: int, ib: int,
) -> tuple[float, float]:
    """``(t(ib) - t(ia), its rate along tangent)``: the times are unknowns, so the rate
    is the tangent's own difference.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    tangent : NDArray[np.float64]
        The unknowns' rate along the route.
    ia : int
        Index of the first event.
    ib : int
        Index of the second.

    Returns
    -------
    tuple[float, float]
        The gap and its rate.
    """
    times = np.array(shoot.event_times(v))
    moved = np.array(shoot.event_times(np.asarray(v, dtype=float) + tangent))
    return (float(times[ib] - times[ia]),
            float((moved[ib] - times[ib]) - (moved[ia] - times[ia])))


def land_on_meeting(
    self: "Homotopy",
    shoot: MultiArcShooting,
    v: NDArray[np.float64],
    s: float,
    leg: Leg,
    ia: int,
    ib: int,
    tangent: NDArray[np.float64],
    ds: float,
    tol: float,
    iterations: int=8,
) -> tuple[NDArray[np.float64], float] | None:
    """Rule R101: the route's point where junctions ``ia`` and ``ib`` (adjacent, ``ia``
    first) of ``shoot`` meet, ``(v*, s*)`` with ``t(ib) = t(ia)`` and ``R(v*; s*) = 0``:
    Newton on ``[R; t(ib) - t(ia)]`` in ``(v, s)``, with ``J`` and ``dR/ds`` exact (Lemmas
    WS, OF and PM), from the exact tangent's prediction of the meeting. None if it does
    not converge within ``ds`` of ``s``.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    s : float
        Where the route is, on the leg.
    leg : Leg
        The leg's two ends.
    ia : int
        Index of the first event.
    ib : int
        Index of the second.
    tangent : NDArray[np.float64]
        The unknowns' rate along the route.
    ds : float
        Length of the next step.
    tol : float
        The residual's norm at convergence.
    iterations : int, default 8
        The most Newton steps.

    Returns
    -------
    tuple[NDArray[np.float64], float] | None
        The unknowns and the point on the leg, or ``None``.
    """
    le0, off0, le1, off1 = leg
    dle = le1 - le0
    doff = np.asarray(off1, dtype=float) - np.asarray(off0, dtype=float)
    gap, rate = self._gap_rate(shoot, v, tangent, ia, ib)
    if not (gap > 0 and rate < 0):
        return None
    x = np.append(np.asarray(v, dtype=float) + (gap / -rate) * tangent, s + gap / -rate)
    n = len(v)
    row = self._event_time_gradient(shoot, ib) - self._event_time_gradient(shoot, ia)
    p_saved = shoot.params.copy()
    try:
        for _ in range(iterations):
            shoot.params = self._params_at(leg, x[-1])
            res, jac, segs = shoot._evaluate(x[:-1], jac=True)
            times = np.array(shoot.event_times(x[:-1]))
            f = np.append(res, times[ib] - times[ia])
            if float(np.linalg.norm(f)) < tol:
                break
            col = self._route_rows(shoot, x[:-1], dle, doff, res, jac,
                                   np.asarray(segs[-1][-1].z, dtype=float))
            a = np.zeros((n + 1, n + 1))
            a[:n, :n], a[:n, n], a[n, :n] = jac, col, row
            x = x + np.linalg.solve(a, -f)
        else:
            return None
    except FAILURES:
        return None
    finally:
        shoot.params = p_saved
    if not (s < x[-1] <= s + ds):
        return None
    return x[:-1], float(x[-1])


def tie_group(self: "Homotopy", a: tuple[str, int], b: tuple[str, int]) -> None:
    """Rule R101: junctions ``a`` and ``b`` are one instant, and so is every junction
    already tied to either (the group, both ways): R39's rows hold for each adjacent
    pair of the group, whatever the order its members are listed in.

    Parameters
    ----------
    a : tuple[str, int]
        Kind and limit of one junction.
    b : tuple[str, int]
        Kind and limit of the other.
    """
    group = {a, b}
    for x, y in self._ties:
        if x in group or y in group:
            group.update((x, y))
    for x in group:
        for y in group:
            if x != y:
                self._ties.add((x, y))


def crossing_evidence(self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> None:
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
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.
    """
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return
    labels = self._event_labels(shoot)
    times = shoot.event_times(np.asarray(v, dtype=float))
    _x0, _lam0, _nu, tf = shoot.unpack(np.asarray(v, dtype=float))
    duration = tf - shoot.t0
    seen = self.__dict__.setdefault("_crossed", set())

    def members(label: tuple[str, int]) -> set[tuple[str, int]]:
        return {label} | {y for x, y in self._ties if x == label}

    for j in range(len(labels) - 1):
        a, b = labels[j], labels[j + 1]
        if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in self._ties:
            continue
        if not times[j + 1] < times[j] - 1e-9 * duration:
            continue
        for x in members(a):
            for y in members(b):
                seen.add((x, y))
        against = [(x, y) for x in members(a) for y in members(b) if (y, x) in seen]
        if against:
            self._tie_group(a, b)
            self.diagnostics.fired("R101")
            n = self.kr.CONSTRAINT_NAMES
            self._detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]}: each order's "
                         "solution puts them the other way: one instant (tied)")


def degenerate_point(
    self: "Homotopy",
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
    (:meth:`_land_on_meeting`). There both orders are solutions (the gap has zero
    width), and each has its own exact tangent. If the current order's gap opens again,
    the junctions only touch in time: nothing is done. If the swapped order's opens,
    it is the continuation (Lemma E5), and the step ends just past ``s*`` for the settle
    to take it. If neither opens, each order's solution would put the junctions the
    other way: they are one instant, and are tied (R39's rows). Returns ``(cap, what)``
    with ``what`` in ("swap", "tie"), or None. A meeting is decided once.

    Parameters
    ----------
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
    t = self._exact_tangent(shoot, v, dle, doff)
    if t is None:
        return None
    labels = self._event_labels(shoot)
    _x0, _lam0, _nu, tf = shoot.unpack(v)
    duration = tf - shoot.t0
    done = self.__dict__.setdefault("_meetings_decided", set())
    best = None
    for j in range(len(labels) - 1):
        a, b = labels[j], labels[j + 1]
        if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in self._ties:
            continue
        gap, rate = self._gap_rate(shoot, v, t, j, j + 1)
        if gap > 0 and rate < 0 and gap / -rate <= ds and (best is None or gap / -rate < best[0]):
            best = (gap / -rate, j)
    if best is None:
        return None
    j = best[1]
    a, b = labels[j], labels[j + 1]
    landed = self._land_on_meeting(shoot, v, s, leg, j, j + 1, t, ds, tol)
    if landed is None:
        return None
    v_star, s_star = landed
    key = (a, b, round(s_star, 6))
    if key in done:
        return None
    done.add(key)
    import copy
    here = copy.copy(shoot)
    here.params = self._params_at(leg, s_star)
    t_here = self._exact_tangent(here, v_star, dle, doff)
    if t_here is None:
        return None
    _, r_here = self._gap_rate(here, v_star, t_here, j, j + 1)
    cap = (s_star - s) + 1e-6 * duration / max(abs(r_here), 1e-12)
    if r_here >= 0:
        return None                    # the gap opens again: the junctions only touch
    # The swapped order: the same arcs with the two junctions a hair the other way.
    t_star = shoot.event_times(v_star)[j]
    arcs, values = self._arcs_of(here, v_star)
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
        entries, vals = self._mas_entries(arcs, values)
        swapped = self._smoothed(entries, self._eps_at(le0 + s_star * dle),
                                 np.asarray(off0, dtype=float) + s_star * doff)
        v_sw = swapped.pack_arcs(v_star[:here.n_base], vals)
    except FAILURES:
        return None
    if not isinstance(swapped, MultiArcShooting):
        return None                    # (its arcs make it one)
    ib_sw = self._event_near(swapped, v_sw, b, t_star)
    ia_sw = self._event_near(swapped, v_sw, a, t_star)
    t_sw = self._exact_tangent(swapped, v_sw, dle, doff)
    opens = False
    if t_sw is not None and ia_sw is not None and ib_sw is not None and ib_sw < ia_sw:
        _, r_sw = self._gap_rate(swapped, v_sw, t_sw, ib_sw, ia_sw)
        opens = r_sw > 0
    n = self.kr.CONSTRAINT_NAMES
    self.diagnostics.fired("R101")
    if opens:
        self._detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} meet at s = "
                     f"{s_star:.6f}; the swapped order opens: it continues")
        return cap, "swap"
    self._tie_group(a, b)
    self._detail(f"    R101: {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} meet at s = "
                 f"{s_star:.6f}; neither order opens: one instant (tied)")
    return cap, "tie"


def tie_crossing(self: "Homotopy", shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> bool:
    """Rule R39: tie the two junctions that cross most in ``v`` (of different limits,
    neither a touch). True if a new tie was made.

    Parameters
    ----------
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
    labels = self._event_labels(shoot)
    if len(times) < 2:
        return False
    j = int(np.argmax([a - b for a, b in pairwise(times)]))
    a, b = labels[j], labels[j + 1]
    if a[1] == b[1] or "touch" in (a[0], b[0]) or (a, b) in self._ties:
        return False
    self._ties.add((a, b))
    self.diagnostics.fired("R39")
    n = self.kr.CONSTRAINT_NAMES
    self._detail(f"    {a[0]}:{n[a[1]]} and {b[0]}:{n[b[1]]} hand over: one junction")
    return True


def coincide(self: "Homotopy") -> float:
    """The tolerance (of T) below which junctions of different limits coincide, in
    either order: Rule R38's ``coincide_tol`` when it is on, and never less than the
    integration's ``rtol``. Two junctions crossed by ``d`` leave a segment of width
    ``-d`` integrated backward, which moves the motion by ``O(d |f|)``: below
    ``rtol T`` that is inside the integration's own error, so no order of the two
    can be told from the other (by symmetry, rate arcs of a rest-to-rest motion
    enter and leave at one instant, and their computed times differ by rounding).

    Returns
    -------
    float
        The tolerance.
    """
    options: Tolerances | None = getattr(self, "options", None)     # a stub may have none
    floor = 0.0 if options is None else float(options.rtol)
    if getattr(self, "coincident_junctions", False):
        return max(float(self.coincide_tol), floor)
    return floor


def event_column(shoot: MultiArcShooting, j: int) -> int:
    """The column of ``v`` that holds event ``j``'s time.

    Parameters
    ----------
    shoot : MultiArcShooting
        The shooting problem.
    j : int
        Index of the event.

    Returns
    -------
    int
        The column.
    """
    ev, i = shoot.events[j]
    sl = shoot._arc_slices[i]
    return sl.start + ((0 if i in shoot._started else 1) if ev == "out" else 0)


def order_crossing(shoot: MultiArcShooting | SingleShooting, v: NDArray[np.float64]) -> float:
    """Rule R30: how far ``v``'s junctions have crossed, as a fraction of T: the
    largest step back between consecutive event times (the order monitor of V1,
    negated); 0 when they are in order.

    Parameters
    ----------
    shoot : MultiArcShooting | SingleShooting
        The shooting problem.
    v : NDArray[np.float64]
        The unknowns.

    Returns
    -------
    float
        The fraction.
    """
    if not isinstance(shoot, MultiArcShooting) or not shoot.arcs:
        return 0.0
    times = [shoot.t0, *shoot.event_times(v), shoot.unpack(v)[3]]
    back = max(a - b for a, b in pairwise(times))
    return max(back, 0.0) / (times[-1] - times[0])
