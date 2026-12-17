"""The order of junctions: crossings, meetings and ties."""

from itertools import pairwise
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from auto_optimal_control.arcs.multi_arc import MultiArcShooting
from auto_optimal_control.arcs.single import SingleShooting
from auto_optimal_control.route import tangents
from auto_optimal_control.route.constants import FAILURES
from auto_optimal_control.route.contexts import Leg

if TYPE_CHECKING:
    from auto_optimal_control.route.solver import AtParameters, Configured, Ties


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
    return shoot.structure.labels


def event_time_gradient(shoot: MultiArcShooting, j: int) -> NDArray[np.float64]:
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
    e = np.zeros(shoot.n_unknowns)
    e[shoot.layout.event_column(j)] = 1.0
    return e


def event_near(
    shoot: MultiArcShooting, v: NDArray[np.float64], label: tuple[str, int], t_star: float,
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
    labels = event_labels(shoot)
    times = shoot.event_times(v)
    hits = [j for j, lab in enumerate(labels) if lab == label]
    return min(hits, key=lambda j: abs(times[j] - t_star)) if hits else None


def gap_rate(
    shoot: MultiArcShooting, v: NDArray[np.float64], tangent: NDArray[np.float64], ia: int, ib: int,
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
    solver: "AtParameters",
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
    solver : AtParameters
        The problem and the values of its parameters.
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
    gap, rate = gap_rate(shoot, v, tangent, ia, ib)
    if not (gap > 0 and rate < 0):
        return None
    x = np.append(np.asarray(v, dtype=float) + (gap / -rate) * tangent, s + gap / -rate)
    n = len(v)
    row = event_time_gradient(shoot, ib) - event_time_gradient(shoot, ia)
    p_saved = shoot.params.copy()
    try:
        for _ in range(iterations):
            shoot.params = tangents.params_at(solver, leg, x[-1])
            at = shoot.linearize(x[:-1])
            times = np.array(shoot.event_times(x[:-1]))
            f = np.append(at.residual, times[ib] - times[ia])
            if float(np.linalg.norm(f)) < tol:
                break
            col = tangents.route_rows(solver, shoot, x[:-1], dle, doff, at)
            a = np.zeros((n + 1, n + 1))
            a[:n, :n], a[:n, n], a[n, :n] = at.jacobian, col, row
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


def coincide(solver: "Configured") -> float:
    """The tolerance (of T) below which junctions of different limits coincide, in
    either order: Rule R38's ``coincide_tol`` when it is on, and never less than the
    integration's ``rtol``. Two junctions crossed by ``d`` leave a segment of width
    ``-d`` integrated backward, which moves the motion by ``O(d |f|)``: below
    ``rtol T`` that is inside the integration's own error, so no order of the two
    can be told from the other (by symmetry, rate arcs of a rest-to-rest motion
    enter and leave at one instant, and their computed times differ by rounding).

    Parameters
    ----------
    solver : Configured
        The problem, its settings and its tolerances.

    Returns
    -------
    float
        The tolerance.
    """
    floor = float(solver.options.rtol)
    if solver.settings.coincident_junctions:
        return max(float(solver.settings.coincide_tol), floor)
    return floor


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


def tied_events(ties: "Ties", shoot: MultiArcShooting) -> set[int]:
    """Rule R39: the indices of ``shoot``'s events tied to the next one.

    Parameters
    ----------
    ties : Ties
        The pairs of junctions tied to one instant.
    shoot : MultiArcShooting
        The shooting problem.

    Returns
    -------
    set[int]
        The indices.
    """
    labels = event_labels(shoot)
    return {j for j in range(len(labels) - 1)
            if (labels[j], labels[j + 1]) in ties and labels[j][0] != "touch"}
